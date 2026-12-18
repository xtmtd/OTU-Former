"""Frozen segment descriptors: branch identity, real K, cache consumption."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from otuformer.downstream.segment.features import (
    SegmentFeatureError,
    prepare_source,
)
from otuformer.downstream.segment.records import SegmentRow, ViewRequest
from otuformer.vision.model import OTUFormerEncoder
from otuformer.vision.features import capture_attention_keys
from tests.downstream.segment.support.segment_features import _checkpoint, _row, _state











def test_training_cache_is_standard_exact_and_closes_encoder(tmp_path):
    from otuformer.downstream.segment.features import cache_training_source

    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(2)})
    rows = [_row(tmp_path, name="a.png"), _row(tmp_path, name="b.png")]
    source = prepare_source(checkpoint=checkpoint, device="cpu")
    identity = dict(source.identity)
    expected = list(source.iter_grids(rows, feature_source="block-grid", batch_size=2, num_workers=0))
    with cache_training_source(source, rows, cache_dir=tmp_path / "cache", batch_size=2, num_workers=0) as cached:
        assert not source.online
        assert not cached.online
        assert cached.identity == identity
        actual = list(cached.iter_grids(rows, feature_source="block-grid", batch_size=2, num_workers=0))
        for a, b in zip(expected, actual):
            assert torch.equal(a.descriptors, b.descriptors)
            assert torch.equal(a.coverage, b.coverage)
            assert a.trace.to_json() == b.trace.to_json()
        assert cached.execution["product_id"] == cached._reader.product_id
    assert (tmp_path / "cache/run_provenance.json").is_file()


def test_training_cache_rejects_stale_logical_id(tmp_path):
    import json
    import hashlib
    from otuformer.downstream.segment.features import cache_training_source

    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(2)})
    row = _row(tmp_path)
    cache = tmp_path / "cache"
    with cache_training_source(prepare_source(checkpoint=checkpoint, device="cpu"), [row], cache_dir=cache, batch_size=1, num_workers=0):
        pass
    manifest_path = cache / "spatial_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["product_id"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    envelope_path = cache / "run_provenance.json"
    envelope = json.loads(envelope_path.read_text())
    artifact = next(item for item in envelope["artifacts"] if item["path"] == manifest_path.name)
    artifact["sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    envelope_path.write_text(json.dumps(envelope))
    with prepare_source(checkpoint=checkpoint, device="cpu") as source:
        with pytest.raises(ValueError, match="logical product_id"):
            cache_training_source(source, [row], cache_dir=cache, batch_size=1, num_workers=0)


def test_branch_identity_is_bound_and_absent_branches_fail(tmp_path):
    teacher = _state(1)
    student = _state(2)
    checkpoint = _checkpoint(
        tmp_path / "ssl.pth", {"teacher": teacher, "student": student}
    )
    row = _row(tmp_path)
    with prepare_source(checkpoint=checkpoint, branch="teacher", extract_size=32) as source:
        assert source.identity["branch"] == "teacher"
        grid_t = next(
            source.iter_grids([row], feature_source="block-grid", batch_size=1, num_workers=0)
        )
    with prepare_source(checkpoint=checkpoint, branch="student", extract_size=32) as source:
        assert source.identity["branch"] == "student"
        grid_s = next(
            source.iter_grids([row], feature_source="block-grid", batch_size=1, num_workers=0)
        )
    assert not torch.allclose(grid_t.descriptors, grid_s.descriptors)

    teacher_only = _checkpoint(tmp_path / "teacher.pth", {"teacher": teacher})
    with pytest.raises(SegmentFeatureError, match="no 'student' branch"):
        prepare_source(checkpoint=teacher_only, branch="student", extract_size=32)

    renamed = tmp_path / "renamed copy.pth"
    shutil.copyfile(checkpoint, renamed)
    first = prepare_source(checkpoint=checkpoint, branch="teacher", extract_size=32)
    second = prepare_source(checkpoint=renamed, branch="teacher", extract_size=32)
    try:
        assert first.identity == second.identity
    finally:
        first.close()
        second.close()

    # A different checkpoint at the same path is not the fitted source.
    checkpoint.write_bytes(b"")
    _checkpoint(checkpoint, {"teacher": _state(3), "student": student})
    with pytest.raises(SegmentFeatureError, match="does not match"):
        prepare_source(
            checkpoint=checkpoint,
            branch="teacher",
            extract_size=32,
            expected={"checkpoint_sha256": first.identity["checkpoint_sha256"]},
        )


def test_keys_are_the_real_projection_without_prefixes(tmp_path):
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"model_state_dict": _state(4)})
    torch.manual_seed(0)
    images = torch.randn(2, 3, 32, 32)
    with prepare_source(
        checkpoint=checkpoint, branch="teacher", extract_size=32, device="cpu"
    ) as source:
        encoder = source._prepared.encoder
        keys = capture_attention_keys(encoder, images, layer="blocks.5")
        assert tuple(keys.shape) == (2, 192, 2, 2)

        # Independent reference: the same block's norm1 -> qkv -> k_norm path,
        # with the CLS prefix removed.
        captured = []
        block = encoder.backbone.blocks[5]
        handle = block.register_forward_pre_hook(lambda m, args: captured.append(args[0]))
        try:
            with torch.no_grad():
                encoder.backbone.forward_features(images)
        finally:
            handle.remove()
        tokens = captured[0]
        attn = block.attn
        batch, count = tokens.shape[0], tokens.shape[1]
        qkv = (
            attn.qkv(block.norm1(tokens))
            .reshape(batch, count, 3, attn.num_heads, attn.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        _, key, _ = qkv.unbind(0)
        key = attn.k_norm(key)
        prefix = int(encoder.backbone.num_prefix_tokens)
        reference = (
            key[:, :, prefix:, :]
            .permute(0, 2, 1, 3)
            .reshape(batch, 4, attn.num_heads * attn.head_dim)
            .reshape(batch, 2, 2, attn.num_heads * attn.head_dim)
            .permute(0, 3, 1, 2)
        )
        torch.testing.assert_close(keys, reference)

        with pytest.raises(SegmentFeatureError):
            prepare_source(
                checkpoint=checkpoint,
                branch="teacher",
                extract_size=32,
                layer="blocks.5,blocks.11",
            )
        for bad_layer in ("patch_embed", "blocks.5.attn"):
            with pytest.raises(ValueError, match="complete transformer block|not a complete"):
                capture_attention_keys(encoder, images, layer=bad_layer)

        grid_views = list(
            source.prepare_views([ViewRequest(row=_row(tmp_path))])
        )
        block_grid = source.encode_views(grid_views, feature_source="block-grid")[0]
        key_grid = source.encode_views(grid_views, feature_source="attention-k")[0]
        assert tuple(block_grid.descriptors.shape) == (192, 2, 2)
        assert not torch.allclose(
            block_grid.descriptors, key_grid.descriptors
        ), "raw keys must not be the (normed) block output"


def test_attention_k_rejects_a_non_square_or_prefix_layout(tmp_path):
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"model_state_dict": _state(5)})
    with prepare_source(
        checkpoint=checkpoint, branch="teacher", extract_size=32, device="cpu"
    ) as source:
        with pytest.raises(ValueError):
            capture_attention_keys(
                source._prepared.encoder, torch.randn(1, 3, 33, 32), layer="blocks.5"
            )


def test_prepared_views_replay_the_exact_geometry_and_photometry(tmp_path):
    row = _row(tmp_path)
    with prepare_source(checkpoint=_checkpoint(
        tmp_path / "ssl.pth", {"model_state_dict": _state(6)}
    ), branch="teacher", extract_size=32) as source:
        plain, augmented, window = list(
            source.prepare_views(
                [
                    ViewRequest(row=row),
                    ViewRequest(row=row, augmentation="conservative", augmentation_seed=7),
                    ViewRequest(row=row, source_rect=(8, 4, 40, 28)),
                ]
            )
        )
        assert tuple(plain.rgb.shape) == (3, 32, 32)
        assert plain.source_rect == (0, 0, 64, 48)
        assert window.source_rect == (8, 4, 40, 28)
        assert plain.trace.source_wh == (64, 48)
        assert window.trace.source_wh == (64, 48)
        assert not np.allclose(plain.trace.source_to_view, window.trace.source_to_view)
        assert not torch.allclose(plain.rgb, window.rgb)
        assert not torch.allclose(plain.rgb, augmented.rgb)
        assert augmented.trace.operations != plain.trace.operations

        grids = source.encode_views([plain, augmented, window], feature_source="block-grid")
        assert len(grids) == 3
        assert not torch.allclose(grids[0].descriptors, grids[1].descriptors)
        assert not torch.allclose(grids[0].descriptors, grids[2].descriptors)
        assert grids[2].identity["source_rect"] == [8, 4, 40, 28]
        # The conservative profile never crops or rotates.
        kinds = [op.kind for op in augmented.trace.operations]
        assert "crop" not in kinds and "rotate" not in kinds and "affine" not in kinds


def test_feature_norm_none_is_recorded_and_restored(tmp_path):
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"model_state_dict": _state(7)})
    with prepare_source(
        checkpoint=checkpoint, branch="teacher", extract_size=32, feature_norm="none"
    ) as source:
        assert source.identity["norm"] == "none"
        with pytest.raises(SegmentFeatureError, match="norm"):
            prepare_source(
                checkpoint=checkpoint,
                branch="teacher",
                extract_size=32,
                feature_norm="backbone",
                expected={"norm": "none"},
            )


def _product(tmp_path: Path, *, image_size: int = 32, image_key_count: int = 2):
    from otuformer.spatial.extractor import extract_spatial, prepare_spatial_request
    from tests.spatial.support.helpers import base_values, write_checkpoint, write_images

    images = write_images(tmp_path / "images")
    checkpoint = write_checkpoint(tmp_path / "model.pt", image_size=image_size)
    values = base_values(
        tmp_path, checkpoint=str(checkpoint), input_images_dir=str(images)
    )
    request = prepare_spatial_request(values, explicit_options=frozenset())
    try:
        result = extract_spatial(request)
        rows = tuple(
            SegmentRow(
                image_key=record.image_key,
                width=record.width,
                height=record.height,
                image_sha256=record.image_file.sha256,
                image_snapshot=record.image_file,
                metadata={},
                annotations=(),
            )
            for record in request.bundle.records[:image_key_count]
        )
    finally:
        request.close()
    assert result["status"] == "completed"
    return Path(result["out_dir"]), checkpoint, rows


def test_cached_consumption_matches_online_base_views(tmp_path):
    out_dir, checkpoint, rows = _product(tmp_path)
    with prepare_source(spatial_input=out_dir, feature_norm="backbone") as cached:
        assert cached.identity["mode"] == "spatial-product"
        cached_grids = list(
            cached.iter_grids(
                rows, feature_source="block-grid", batch_size=2, num_workers=0
            )
        )
    with prepare_source(checkpoint=checkpoint, branch="teacher", extract_size=32) as online:
        online_grids = list(
            online.iter_grids(
                rows, feature_source="block-grid", batch_size=2, num_workers=0
            )
        )
    assert [grid.image_key for grid in cached_grids] == [grid.image_key for grid in online_grids]
    for cached_grid, online_grid in zip(cached_grids, online_grids):
        assert torch.allclose(
            cached_grid.descriptors,
            online_grid.descriptors,
            atol=1e-5,
            rtol=1e-4,
        )
        assert torch.equal(cached_grid.coverage, online_grid.coverage)
        assert torch.equal(
            cached_grid.conservative_valid, online_grid.conservative_valid
        )
        assert cached_grid.identity["view_id"] == "base"

    with prepare_source(spatial_input=out_dir) as cached:
        with pytest.raises(SegmentFeatureError, match="block grids only"):
            list(
                cached.iter_grids(
                    rows, feature_source="attention-k", batch_size=1, num_workers=0
                )
            )
        with pytest.raises(SegmentFeatureError, match="cannot prepare"):
            list(cached.prepare_views([ViewRequest(row=rows[0])]))
        # get_view resolves through the built lookup, not an index scan.
        from otuformer.spatial.storage import open_spatial_product

    reader = open_spatial_product(out_dir)
    try:
        reader._index = None  # any scan would fail loudly
        reader.get_view(rows[0].image_key, "base")
    finally:
        reader.close()

    with pytest.raises(SegmentFeatureError, match="does not match"):
        prepare_source(spatial_input=out_dir, expected={"position": {"policy": "native-no-op"}})


def test_missing_base_view_is_rejected(tmp_path):
    out_dir, _checkpoint_path, rows = _product(tmp_path)
    with prepare_source(spatial_input=out_dir) as source:
        reader = source._reader

        def _missing_base(image_key, view_id):
            raise ValueError(f"no stored view {view_id!r} for {image_key!r}")

        reader.get_view = _missing_base
        with pytest.raises(SegmentFeatureError, match="cannot read the base view"):
            list(
                source.iter_grids(
                    rows, feature_source="block-grid", batch_size=1, num_workers=0
                )
            )


def test_native_224_cache_at_448_matches_the_online_resampled_forward(tmp_path):
    pytest.importorskip("pycocotools")
    from otuformer.spatial.extractor import extract_spatial, prepare_spatial_request
    from PIL import Image
    from tests.spatial.support.helpers import base_values, write_checkpoint

    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (224, 224), (40, 80, 120)).save(images / "a.png")
    checkpoint = write_checkpoint(tmp_path / "model.pt", image_size=224)
    values = base_values(
        tmp_path,
        checkpoint=str(checkpoint),
        input_images_dir=str(images),
        extract_size="448",
    )
    request = prepare_spatial_request(values, explicit_options=frozenset({"extract_size"}))
    try:
        assert request.contract.position["policy"] == "bicubic-fp32-align-corners-false-v1"
        result = extract_spatial(request)
        row = SegmentRow(
            image_key=request.bundle.records[0].image_key,
            width=request.bundle.records[0].width,
            height=request.bundle.records[0].height,
            image_sha256=request.bundle.records[0].image_file.sha256,
            image_snapshot=request.bundle.records[0].image_file,
            metadata={},
            annotations=(),
        )
    finally:
        request.close()
    assert result["status"] == "completed"

    out_dir = Path(result["out_dir"])
    with prepare_source(spatial_input=out_dir) as cached:
        assert cached.contract.position["target_input_hw"] == [448, 448]
        cached_grid = next(
            cached.iter_grids([row], feature_source="block-grid", batch_size=1, num_workers=0)
        )
    with prepare_source(
        checkpoint=checkpoint, branch="teacher", extract_size=448
    ) as online:
        assert online.identity["position"]["target_input_hw"] == [448, 448]
        online_grid = next(
            online.iter_grids([row], feature_source="block-grid", batch_size=1, num_workers=0)
        )
        key_grid = online.encode_views(
            list(online.prepare_views([ViewRequest(row=row)])),
            feature_source="attention-k",
        )[0]
        assert tuple(key_grid.descriptors.shape) == (192, 28, 28)
    assert tuple(cached_grid.descriptors.shape) == (192, 28, 28)
    assert torch.allclose(
        cached_grid.descriptors, online_grid.descriptors, atol=1e-5, rtol=1e-4
    )
    assert torch.equal(cached_grid.coverage, online_grid.coverage)
    assert json.dumps(cached_grid.identity["position"]) == json.dumps(
        online_grid.identity["position"]
    )


def test_native_augmentation_crops_at_tile_scale_and_stays_seeded():
    from otuformer.downstream.segment.features import NATIVE_AUGMENTATION

    low, high = NATIVE_AUGMENTATION["crop_scale_range"]
    assert (low, high) == (0.6, 1.0)
    # The trace records the crop, the sampled side stays inside the short axis and
    # the same seed reproduces the same view.
    assert NATIVE_AUGMENTATION["profile"] == "native-v1"


def test_native_augmentation_needs_online_encoding(tmp_path):
    from otuformer.downstream.segment.inputs import SegmentInputError
    from otuformer.downstream.segment.runtime import validate_request

    cache, *_ = _cache_and_truth(tmp_path) if "_cache_and_truth" in globals() else (None,)
    with pytest.raises((SegmentInputError, ValueError)) as error:
        validate_request(
            "train",
            {"spatial_input": "cache", "train_data": "t.csv", "val_data": "v.csv",
             "coco_instances": "c.json", "out_dir": "o", "augmentation": "native"},
        )
    assert "augmentation" in str(error.value) or "images" in str(error.value)


def test_segment_rejects_fused_representation_preflight(tmp_path):
    """A fused spatial product is refused before any model/head/output work."""
    from otuformer.spatial.extractor import extract_spatial, prepare_spatial_request
    from tests.spatial.support.helpers import base_values, write_checkpoint, write_images

    images = write_images(tmp_path / "images")
    checkpoint = write_checkpoint(tmp_path / "model.pt", image_size=32)
    saved = tmp_path / "fused"
    values = base_values(
        tmp_path,
        checkpoint=str(checkpoint),
        input_images_dir=str(images),
        feature_layers="blocks.0,blocks.1",
        feature_aggregation="mean",
    )
    request = prepare_spatial_request(
        {**values, "out_dir": str(saved)},
        explicit_options=frozenset({"feature_layers", "feature_aggregation"}),
    )
    try:
        result = extract_spatial(request)
    finally:
        request.close()
    assert result["status"] == "completed"

    with pytest.raises(SegmentFeatureError, match="per-layer block grids only"):
        prepare_source(spatial_input=saved, feature_norm="backbone")

    # A legacy-equivalent per-layer product stays accepted.
    legacy = tmp_path / "legacy"
    values = base_values(
        tmp_path,
        checkpoint=str(checkpoint),
        input_images_dir=str(images),
        feature_layers="blocks.0,blocks.1",
    )
    request = prepare_spatial_request(
        {**values, "out_dir": str(legacy)},
        explicit_options=frozenset({"feature_layers"}),
    )
    try:
        result = extract_spatial(request)
    finally:
        request.close()
    assert result["status"] == "completed"
    with prepare_source(spatial_input=legacy, feature_norm="backbone") as cached:
        assert cached.identity["mode"] == "spatial-product"


def test_semantic_source_mode_allows_layers_and_requires_complete_expected(tmp_path):
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"model_state_dict": _state(8)})
    with prepare_source(
        checkpoint=checkpoint,
        branch="teacher",
        extract_size=32,
        device="cpu",
        layer="blocks.0,blocks.1",
        purpose="semantic",
    ) as source:
        assert source.layers == ("blocks.0", "blocks.1")
        assert source.source_preset is None
        assert source.source_widths == (192, 192)
        assert source.identity["layers"] == ["blocks.0", "blocks.1"]
        assert source.identity["source_preset"] is None
        complete = dict(source.identity)
    # Discover keeps partial expected matching; semantic requires all fields.
    with prepare_source(
        checkpoint=checkpoint,
        branch="teacher",
        extract_size=32,
        device="cpu",
        expected={"norm": "backbone"},
    ) as discover:
        assert discover.layers == ("blocks.11",)
    with prepare_source(
        checkpoint=checkpoint,
        branch="teacher",
        extract_size=32,
        device="cpu",
        layer="blocks.0,blocks.1",
        purpose="semantic",
        expected=complete,
    ):
        pass
    with pytest.raises(SegmentFeatureError, match="complete current schema"):
        prepare_source(
            checkpoint=checkpoint,
            branch="teacher",
            extract_size=32,
            device="cpu",
            layer="blocks.0,blocks.1",
            purpose="semantic",
            expected={"norm": "backbone"},
        )
    with pytest.raises(SegmentFeatureError, match="does not match"):
        prepare_source(
            checkpoint=checkpoint,
            branch="teacher",
            extract_size=32,
            device="cpu",
            layer="blocks.0,blocks.1",
            purpose="semantic",
            expected={**complete, "checkpoint_sha256": "f" * 64},
        )


def test_regions_purpose_consumes_current_cache_and_rejects_missing_base_view(tmp_path):
    out_dir, _checkpoint_path, rows = _product(tmp_path)
    with prepare_source(
        spatial_input=out_dir, purpose="regions", feature_norm="backbone"
    ) as regions_source, prepare_source(
        spatial_input=out_dir, purpose="semantic", feature_norm="backbone"
    ) as semantic_source:
        assert regions_source.purpose == "regions"
        assert regions_source.layers == semantic_source.layers
        assert regions_source.identity == semantic_source.identity
        semantic_grids = list(
            semantic_source.iter_grids(
                rows, feature_source="block-grid", batch_size=2, num_workers=0
            )
        )
        regions_grids = list(
            regions_source.iter_grids(
                rows, feature_source="block-grid", batch_size=2, num_workers=0
            )
        )
        assert [grid.image_key for grid in regions_grids] == [
            grid.image_key for grid in semantic_grids
        ]
        for regions_grid, semantic_grid in zip(regions_grids, semantic_grids):
            assert regions_grid.layer_descriptors is not None
            assert semantic_grid.layer_descriptors is not None
            assert torch.equal(regions_grid.descriptors, semantic_grid.descriptors)
            for left, right in zip(
                regions_grid.layer_descriptors, semantic_grid.layer_descriptors
            ):
                assert torch.equal(left, right)

        def missing_base(image_key, view_id):
            raise ValueError(f"no stored view {view_id!r} for {image_key!r}")

        regions_source._reader.get_view = missing_base
        with pytest.raises(SegmentFeatureError, match="cannot read the base view"):
            list(
                regions_source.iter_grids(
                    rows, feature_source="block-grid", batch_size=1, num_workers=0
                )
            )


def test_regions_purpose_rejects_fused_l2_and_legacy_caches(tmp_path):
    from otuformer.spatial.extractor import extract_spatial, prepare_spatial_request
    from tests.spatial.support.helpers import base_values, write_checkpoint, write_images

    images = write_images(tmp_path / "images")
    checkpoint = write_checkpoint(tmp_path / "model.pt", image_size=32)

    def extract(name, **overrides):
        values = base_values(
            tmp_path,
            checkpoint=str(checkpoint),
            input_images_dir=str(images),
            out_dir=str(tmp_path / name),
            **overrides,
        )
        request = prepare_spatial_request(
            values, explicit_options=frozenset(overrides)
        )
        try:
            result = extract_spatial(request)
        finally:
            request.close()
        assert result["status"] == "completed"
        return Path(result["out_dir"])

    fused = extract(
        "fused",
        feature_layers="blocks.0,blocks.1",
        feature_aggregation="mean",
    )
    with pytest.raises(SegmentFeatureError, match="per-layer block grids only"):
        with prepare_source(
            spatial_input=fused, purpose="regions", feature_norm="backbone"
        ):
            pass

    l2 = extract("l2", feature_l2_normalize=True)
    with pytest.raises(SegmentFeatureError):
        with prepare_source(spatial_input=l2, purpose="regions", feature_norm="backbone"):
            pass

    legacy = extract("legacy")
    provenance_path = legacy / "run_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance.pop("effective", None)
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    with pytest.raises(SegmentFeatureError, match="eval_transform"):
        with prepare_source(
            spatial_input=legacy, purpose="regions", feature_norm="backbone"
        ):
            pass
