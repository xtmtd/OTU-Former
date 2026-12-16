"""Multi-source segment features, encoder-only caches and source eligibility."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from otuformer.downstream.segment.features import (
    SegmentFeatureError,
    cache_training_source,
    prepare_source,
)
from otuformer.downstream.segment.model_io import validate_segment_feature
from otuformer.downstream.segment.records import (
    SegmentGrid,
    SegmentRow,
    ViewRequest,
    segment_grid_inputs,
)
from otuformer.vision.model import OTUFormerEncoder

MODEL = "vit_tiny_patch16_224"
SIZE = 32


def _write_images(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name in ("a.png", "b.png"):
        Image.new("RGB", (48, 40), (30, 60, 90)).save(root / name)
    return root


def _write_checkpoint(path: Path, seed: int = 1, reg_tokens: int | None = None) -> Path:
    torch.manual_seed(seed)
    model = OTUFormerEncoder(
        model_name=MODEL,
        out_dim=8,
        return_patch_tokens=True,
        img_size=SIZE,
        pretrained=False,
        reg_tokens=reg_tokens,
    )
    config = {"model_name": MODEL, "out_dim": 8, "image_size": SIZE}
    if reg_tokens is not None:
        config["register_tokens"] = int(reg_tokens)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": config}, path)
    return path


def _product_values(tmp_path: Path, checkpoint: Path, images: Path, **overrides) -> dict:
    values = {
        "output_kind": "spatial",
        "checkpoint": str(checkpoint),
        "onnx_path": None,
        "input_images_dir": str(images),
        "out_dir": str(tmp_path / "out"),
        "model_name": MODEL,
        "extract_size": "auto",
        "eval_transform": "whole-specimen-pad",
        "use_student": False,
        "feature_layers": None,
        "feature_norm": "backbone",
        "feature_l2_normalize": False,
        "spatial_layout": "per-image",
        "spatial_eval": False,
        "spatial_eval_sample_size": 100,
        "spatial_input": None,
        "label_csv": None,
        "coco_instances": None,
        "coco_keypoints": None,
        "coco_panoptic": None,
        "panoptic_masks_dir": None,
        "dump_model_structure": False,
        "batch_size": 2,
        "num_workers": 0,
        "device": "cpu",
        "seed": 42,
        "overwrite": False,
    }
    values.update(overrides)
    return values


def _extract_product(
    root: Path,
    *,
    reg_tokens: int | None = None,
    feature_layers: str | None = None,
    feature_aggregation: str | None = None,
    seed: int = 1,
):
    from otuformer.spatial.extractor import extract_spatial, prepare_spatial_request

    root.mkdir(parents=True, exist_ok=True)
    images = _write_images(root / "images")
    checkpoint = _write_checkpoint(root / "model.pth", seed=seed, reg_tokens=reg_tokens)
    saved = root / "product"
    values = _product_values(root, checkpoint, images, out_dir=str(saved))
    explicit = set()
    if feature_layers is not None:
        values["feature_layers"] = feature_layers
        explicit.add("feature_layers")
    if feature_aggregation is not None:
        values["feature_aggregation"] = feature_aggregation
        explicit.add("feature_aggregation")
    request = prepare_spatial_request(values, explicit_options=frozenset(explicit))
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
            for record in request.bundle.records
        )
    finally:
        request.close()
    assert result["status"] == "completed"
    return saved, checkpoint, rows


@pytest.fixture(scope="module")
def standard(tmp_path_factory):
    return _extract_product(tmp_path_factory.mktemp("standard"))


@pytest.fixture(scope="module")
def earlier(tmp_path_factory):
    return _extract_product(
        tmp_path_factory.mktemp("earlier"), feature_layers="blocks.0,blocks.1"
    )


@pytest.fixture(scope="module")
def registered(tmp_path_factory):
    return _extract_product(tmp_path_factory.mktemp("registered"), reg_tokens=4)


@pytest.fixture(scope="module")
def fused(tmp_path_factory):
    return _extract_product(
        tmp_path_factory.mktemp("fused"),
        feature_layers="blocks.0,blocks.1",
        feature_aggregation="mean",
    )


def _copy_product(path: Path, destination: Path) -> Path:
    shutil.copytree(path, destination)
    return destination


def _edit_provenance(product: Path, edit) -> None:
    path = product / "run_provenance.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    edit(record)
    path.write_text(json.dumps(record), encoding="utf-8")


def _reseal_manifest(product: Path, edit) -> None:
    import hashlib

    manifest_path = product / "spatial_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    edit(manifest)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    _edit_provenance(
        product,
        lambda record: [
            artifact.update({"sha256": digest})
            for artifact in record["artifacts"]
            if artifact["path"] == manifest_path.name
        ],
    )


def _row_from_image(path: Path, name: str = "a.png") -> SegmentRow:
    from otuformer.data.provenance import snapshot_bytes

    data, snapshot = snapshot_bytes(path)
    _ = data
    width, height = Image.open(path).size
    return SegmentRow(
        image_key=name,
        width=width,
        height=height,
        image_sha256=snapshot.sha256,
        image_snapshot=snapshot,
        metadata={},
        annotations=(),
    )


def _semantic_online(checkpoint: Path, **kwargs):
    return prepare_source(
        checkpoint=checkpoint,
        branch="teacher",
        extract_size=SIZE,
        feature_norm="backbone",
        device="cpu",
        purpose="semantic",
        **kwargs,
    )


def test_multilayer_one_forward_order_and_gradient(tmp_path, standard):
    _product, checkpoint, rows = standard
    row = rows[0]
    with _semantic_online(
        checkpoint, layer="blocks.11,blocks.2"
    ) as source:
        assert source.layers == ("blocks.11", "blocks.2")
        assert source.source_preset is None
        assert source.layer == "blocks.11"
        assert source.source_widths == (192, 192)
        validate_segment_feature(source.identity)
        assert source.identity["source_preset"] is None
        assert source.identity["layers"] == ["blocks.11", "blocks.2"]

        calls = {2: 0, 11: 0}
        handles = []
        for index in calls:
            block = source._prepared.encoder.backbone.blocks[index]
            handles.append(
                block.register_forward_hook(
                    lambda _module, _inputs, _output, index=index: calls.__setitem__(
                        index, calls[index] + 1
                    )
                )
            )
        try:
            grids = list(
                source.iter_grids(
                    [row], feature_source="block-grid", batch_size=1, num_workers=0
                )
            )
        finally:
            for handle in handles:
                handle.remove()
        assert calls == {2: 1, 11: 1}
        grid = grids[0]
        assert grid.layer_descriptors is not None
        assert len(grid.layer_descriptors) == 2
        assert grid.descriptors is grid.layer_descriptors[0]
        assert tuple(grid.layer_descriptors[0].shape) == (192, 2, 2)
        assert tuple(grid.layer_descriptors[1].shape) == (192, 2, 2)
        assert tuple(segment_grid_inputs(grid)) == grid.layer_descriptors

        # Source order is preserved; each tensor is the requested block output.
        with _semantic_online(checkpoint, layer="blocks.11") as first_source:
            first = next(
                first_source.iter_grids(
                    [row], feature_source="block-grid", batch_size=1, num_workers=0
                )
            )
        with _semantic_online(checkpoint, layer="blocks.2") as second_source:
            second = next(
                second_source.iter_grids(
                    [row], feature_source="block-grid", batch_size=1, num_workers=0
                )
            )
        torch.testing.assert_close(grid.layer_descriptors[0], first.descriptors)
        torch.testing.assert_close(grid.layer_descriptors[1], second.descriptors)

        # Trainable path keeps the graph; segment_grid_inputs never detaches.
        block = source._prepared.encoder.backbone.blocks[11]
        for parameter in block.parameters():
            parameter.requires_grad_(True)
        views = list(source.prepare_views([ViewRequest(row=row)]))
        grid = source.encode_views(
            views,
            feature_source="block-grid",
            requires_grad=True,
            keep_device=True,
        )[0]
        trainable = grid.layer_descriptors[0]
        assert trainable.requires_grad
        moved = segment_grid_inputs(grid, device=torch.device("cpu"))
        assert moved[0] is trainable
        assert moved[0].requires_grad
        loss = (trainable**2).sum()
        loss.backward()
        assert any(
            parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
            for parameter in block.parameters()
        )

    with pytest.raises(SegmentFeatureError):
        prepare_source(
            checkpoint=checkpoint,
            layer_preset="last",
            layer="blocks.11",
            purpose="semantic",
            device="cpu",
        )
    with pytest.raises(SegmentFeatureError):
        prepare_source(
            checkpoint=checkpoint,
            layer_preset="last",
            purpose="discover",
            device="cpu",
        )
    # Discover keeps the singleton restriction; semantic accepts multiple.
    with pytest.raises(SegmentFeatureError):
        prepare_source(
            checkpoint=checkpoint,
            layer="blocks.2,blocks.11",
            purpose="discover",
            device="cpu",
        )


def test_online_cached_sources_match(tmp_path, standard):
    _product, checkpoint, rows = standard
    cache_dir = tmp_path / "cache"
    with _semantic_online(checkpoint, layer="blocks.2,blocks.11") as source:
        logical_identity = dict(source.identity)
        online = list(
            source.iter_grids(
                rows, feature_source="block-grid", batch_size=2, num_workers=0
            )
        )
        with cache_training_source(
            source,
            rows,
            cache_dir=cache_dir,
            batch_size=2,
            num_workers=0,
        ) as cached:
            assert not source.online and not cached.online
            assert cached.identity == logical_identity
            assert cached.identity["mode"] == "checkpoint"
            assert cached.identity["product_id"] is None
            assert cached.execution["product_id"] == cached._reader.product_id
            assert cached.layers == ("blocks.2", "blocks.11")
            assert cached.source_preset is None
            cached_grids = list(
                cached.iter_grids(
                    rows, feature_source="block-grid", batch_size=2, num_workers=0
                )
            )
    assert len(cached_grids) == len(online) == 2
    for online_grid, cached_grid in zip(online, cached_grids):
        online_inputs = segment_grid_inputs(online_grid)
        cached_inputs = segment_grid_inputs(cached_grid)
        assert len(online_inputs) == len(cached_inputs) == 2
        assert online_grid.layer_descriptors is not None
        assert cached_grid.layer_descriptors is not None
        for expected, actual in zip(online_inputs, cached_inputs):
            torch.testing.assert_close(expected, actual)
        torch.testing.assert_close(cached_grid.descriptors, online_inputs[0])
        assert torch.equal(cached_grid.coverage, online_grid.coverage)
        assert torch.equal(cached_grid.conservative_valid, online_grid.conservative_valid)
        assert cached_grid.trace.to_json() == online_grid.trace.to_json()
    envelope = json.loads((cache_dir / "run_provenance.json").read_text())
    assert envelope["effective"]["eval_transform"] == "whole-specimen-pad"
    from otuformer.spatial.storage import open_spatial_product

    reader = open_spatial_product(cache_dir)
    try:
        assert reader.contract.aggregation == "per-layer"
        assert list(reader.contract.representation_paths) == [
            "blocks.2",
            "blocks.11",
        ]
    finally:
        reader.close()

    # Explicit spatial input records its own mode/product provenance.
    with prepare_source(
        spatial_input=cache_dir,
        feature_norm="backbone",
        layer="blocks.2,blocks.11",
        purpose="semantic",
    ) as explicit:
        assert explicit.identity["mode"] == "spatial-product"
        assert explicit.identity["product_id"] == explicit._reader.product_id
        assert explicit.layers == ("blocks.2", "blocks.11")
        assert explicit.identity["layers"] == ["blocks.2", "blocks.11"]
        # Compatibility excludes only mode/product_id.
        stored = dict(explicit.identity)
        logical = dict(logical_identity)
        stored.pop("mode"), stored.pop("product_id")
        logical.pop("mode"), logical.pop("product_id")
        assert stored == logical
        grids = list(
            explicit.iter_grids(
                rows, feature_source="block-grid", batch_size=2, num_workers=0
            )
        )
        for expected, actual in zip(cached_grids, grids):
            for left, right in zip(
                segment_grid_inputs(expected), segment_grid_inputs(actual)
            ):
                torch.testing.assert_close(left, right)

    # Semantic expected must be complete; a matching complete identity works
    # for both online and cached compatibility.
    with prepare_source(
        checkpoint=checkpoint,
        branch="teacher",
        extract_size=SIZE,
        feature_norm="backbone",
        device="cpu",
        layer="blocks.2,blocks.11",
        purpose="semantic",
        expected=logical_identity,
    ):
        pass
    with prepare_source(
        spatial_input=cache_dir,
        feature_norm="backbone",
        layer="blocks.2,blocks.11",
        purpose="semantic",
        expected=logical_identity,
    ):
        pass
    with pytest.raises(SegmentFeatureError):
        prepare_source(
            checkpoint=checkpoint,
            branch="teacher",
            extract_size=SIZE,
            device="cpu",
            layer="blocks.2,blocks.11",
            purpose="semantic",
            expected={"norm": "backbone"},
        )
    # Default omitted selectors canonicalize to the explicit `last` preset.
    with _semantic_online(checkpoint) as omitted:
        assert omitted.identity["source_preset"] == "last"
        assert omitted.identity["layers"] == ["blocks.11"]
    with _semantic_online(checkpoint, layer="blocks.11") as explicit_source:
        assert explicit_source.identity["source_preset"] is None
        assert explicit_source.identity["layers"] == ["blocks.11"]
        assert explicit_source.identity != omitted.identity


def test_cache_view_matrix_whole_specimen_pad(tmp_path, standard):
    product, checkpoint, rows = standard
    copy = _copy_product(product, tmp_path / "whole")
    with prepare_source(
        spatial_input=copy,
        feature_norm="backbone",
        purpose="semantic",
        layer="blocks.11",
    ) as source:
        assert source.identity["eval_transform"] == "whole-specimen-pad"
        grid = next(
            source.iter_grids(
                rows[:1], feature_source="block-grid", batch_size=1, num_workers=0
            )
        )
        assert tuple(grid.descriptors.shape) == (192, 2, 2)
    # Resume/inference with a complete expected identity also accepts it.
    with prepare_source(
        spatial_input=copy,
        feature_norm="backbone",
        purpose="semantic",
        layer="blocks.11",
        expected=source.identity,
    ):
        pass


def test_cache_view_matrix_other_transform(tmp_path, standard):
    product, _checkpoint, _rows = standard
    copy = _copy_product(product, tmp_path / "crop")
    _edit_provenance(
        copy,
        lambda record: record["effective"].__setitem__("eval_transform", "center-crop"),
    )
    for purpose in ("semantic",):
        with pytest.raises(
            SegmentFeatureError,
            match=(
                "semantic fusion requires eval_transform=whole-specimen-pad; "
                "product records center-crop; re-extract features"
            ),
        ):
            prepare_source(
                spatial_input=copy,
                feature_norm="backbone",
                purpose=purpose,
                layer="blocks.11",
            )


def test_cache_view_matrix_missing_transform(tmp_path, standard):
    product, _checkpoint, _rows = standard
    for name, edit in (
        ("missing_effective", lambda record: record.pop("effective", None)),
        (
            "missing_field",
            lambda record: record["effective"].pop("eval_transform", None),
        ),
        (
            "unverifiable",
            lambda record: record["effective"].__setitem__("eval_transform", None),
        ),
    ):
        copy = _copy_product(product, tmp_path / name)
        _edit_provenance(copy, edit)
        with pytest.raises(
            SegmentFeatureError,
            match=(
                "semantic fusion requires recorded "
                "eval_transform=whole-specimen-pad; product metadata is missing; "
                "re-extract features"
            ),
        ):
            prepare_source(
                spatial_input=copy,
                feature_norm="backbone",
                purpose="semantic",
                layer="blocks.11",
            )


def test_fused_current_rejected_before_view_gate(tmp_path, fused):
    product, _checkpoint, _rows = fused
    for name, edit in (
        ("whole", lambda record: None),
        (
            "other",
            lambda record: record["effective"].__setitem__(
                "eval_transform", "center-crop"
            ),
        ),
        ("missing", lambda record: record.pop("effective", None)),
    ):
        copy = _copy_product(product, tmp_path / name)
        _edit_provenance(copy, edit)
        with pytest.raises(
            SegmentFeatureError,
            match=(
                "segmentation consumes per-layer block grids only; "
                "fused spatial products are unsupported"
            ),
        ):
            prepare_source(
                spatial_input=copy,
                feature_norm="backbone",
                purpose="semantic",
                layer="blocks.11",
            )


def test_cache_depth_probe_registers_and_rng(tmp_path, standard, registered, earlier):
    # Standard product: native construction, no RNG advance.
    product, _checkpoint, _rows = standard
    states = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    with prepare_source(
        spatial_input=product,
        feature_norm="backbone",
        purpose="semantic",
        layer_preset="last",
    ) as source:
        assert source.layers == ("blocks.11",)
        assert source.identity["register_tokens"] == 0
        assert source.identity["added_register_tokens"] == 0
        assert source.identity["source_preset"] == "last"
    assert random.getstate() == states[0]
    assert all(
        np.array_equal(left, right) if isinstance(left, np.ndarray) else left == right
        for left, right in zip(np.random.get_state(), states[1])
    )
    assert torch.equal(torch.get_rng_state(), states[2])

    # Added-register product: constructed with four registers, still no RNG change.
    product, _checkpoint, _rows = registered
    states = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    with prepare_source(
        spatial_input=product,
        feature_norm="backbone",
        purpose="semantic",
        layer_preset="last",
    ) as source:
        assert source.identity["register_tokens"] == 4
        assert source.identity["added_register_tokens"] == 4
        assert source.identity["prefix_tokens"] == 5
        assert source.identity["layers"] == ["blocks.11"]
    assert random.getstate() == states[0]
    assert all(
        np.array_equal(left, right) if isinstance(left, np.ndarray) else left == right
        for left, right in zip(np.random.get_state(), states[1])
    )
    assert torch.equal(torch.get_rng_state(), states[2])

    # Register metadata mismatching the architecture fails clearly.
    mismatch = _copy_product(product, tmp_path / "mismatch")
    _reseal_manifest(
        mismatch,
        lambda manifest: manifest["feature_contract"]["model_identity"].__setitem__(
            "register_tokens", 0
        ),
    )
    with pytest.raises(SegmentFeatureError, match="register"):
        prepare_source(
            spatial_input=mismatch,
            feature_norm="backbone",
            purpose="semantic",
            layer="blocks.11",
        )

    # Earlier-only cache cannot be relabeled `last` or resolve missing layers.
    earlier_product, _checkpoint, _rows = earlier
    with pytest.raises(SegmentFeatureError, match="blocks.11"):
        prepare_source(
            spatial_input=earlier_product,
            feature_norm="backbone",
            purpose="semantic",
            layer_preset="last",
        )
    with pytest.raises(SegmentFeatureError, match="blocks.11"):
        prepare_source(
            spatial_input=earlier_product,
            feature_norm="backbone",
            purpose="semantic",
            layer="blocks.11",
        )
    with prepare_source(
        spatial_input=earlier_product,
        feature_norm="backbone",
        purpose="semantic",
        layer="blocks.1,blocks.0",
    ) as source:
        assert source.layers == ("blocks.1", "blocks.0")
        assert source.source_preset is None


def test_incompatible_normalization_cache_fails(tmp_path, standard):
    product, _checkpoint, _rows = standard
    cases = [
        (
            "mean",
            lambda manifest: manifest["feature_contract"]["normalization"].__setitem__(
                "mean", [0.5, 0.5, 0.5]
            ),
        ),
        (
            "std",
            lambda manifest: manifest["feature_contract"]["normalization"].__setitem__(
                "std", [0.5, 0.5, 0.5]
            ),
        ),
        (
            "l2",
            lambda manifest: manifest["feature_contract"].__setitem__("l2", True),
        ),
    ]
    for name, edit in cases:
        copy = _copy_product(product, tmp_path / name)
        _reseal_manifest(copy, edit)
        with pytest.raises((SegmentFeatureError, ValueError)):
            prepare_source(
                spatial_input=copy,
                feature_norm="backbone",
                purpose="semantic",
                layer="blocks.11",
            )


def test_missing_wrong_identity_and_lossy_cache_fail(tmp_path, standard, fused, earlier):
    product, checkpoint, rows = standard
    with prepare_source(
        spatial_input=product,
        feature_norm="backbone",
        purpose="semantic",
        layer="blocks.11",
    ) as source:
        complete = dict(source.identity)
    # Missing selected source.
    with pytest.raises(SegmentFeatureError):
        prepare_source(
            spatial_input=product,
            feature_norm="backbone",
            purpose="semantic",
            layer="blocks.2",
        )
    # Wrong identity fields against a complete expected schema.
    for field, value in (
        ("checkpoint_sha256", "b" * 64),
        ("model_name", "vit_small_patch16_224"),
        ("branch", "student"),
        ("source_preset", "last"),
    ):
        wrong = {**complete, field: value}
        with pytest.raises(SegmentFeatureError):
            prepare_source(
                spatial_input=product,
                feature_norm="backbone",
                purpose="semantic",
                layer="blocks.11",
                expected=wrong,
            )
    # Lossy current fused product is refused before any source/model work.
    fused_product, _checkpoint, _rows = fused
    with pytest.raises(
        SegmentFeatureError,
        match="segmentation consumes per-layer block grids only; fused spatial products are unsupported",
    ):
        prepare_source(
            spatial_input=fused_product,
            feature_norm="backbone",
            purpose="semantic",
        )
    # Earlier-only product has no last-block cache to masquerade as `last`.
    earlier_product, _checkpoint, _rows = earlier
    with pytest.raises(SegmentFeatureError):
        prepare_source(
            spatial_input=earlier_product,
            feature_norm="backbone",
            purpose="semantic",
        )
    _ = (checkpoint, rows)
