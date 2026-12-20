"""Exemplar runtime orchestration, binding and original-coordinate outputs."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from otuformer.downstream.segment.exemplar import runtime as runtime_module
from otuformer.downstream.segment.exemplar.inputs import (
    ExemplarInputError,
    build_exemplar_binding,
    resolve_exemplar_request,
)
from otuformer.downstream.segment.exemplar.matching import (
    ExemplarMaskResult,
    InvalidReferenceError,
)
from otuformer.downstream.segment.exemplar.runtime import (
    ExemplarPredictionRecord,
    run_exemplar,
)
from tests.downstream.segment.exemplar.support import (
    build_reference_manifest,
    rows_for_paths,
    write_calibration_fixture,
    write_target_images,
)
from tests.downstream.segment.support.segment_features import _checkpoint, _state


class FakePort:
    def __init__(self, *, reuse=None):
        self.calls = []
        self.events = []
        self._reuse = dict(reuse or {})

    def preflight(self, request, binding):
        self.events.append("preflight")
        self.calls.append(("preflight", request, binding))

    def bind_resolved(self, resolution):
        self.events.append("bind_resolved")
        self.calls.append(("bind_resolved", resolution))

    def reuse_completed(self, key):
        self.events.append(("reuse", key))
        self.calls.append(("reuse", key))
        return self._reuse.get(key)

    def record_completed(self, key, record):
        self.events.append(("record", key))
        self.calls.append(("record", key, record))

    def invalidate_evaluation(self):
        self.events.append("invalidate")
        self.calls.append(("invalidate",))

    def publish(self, complete):
        self.events.append(("publish", complete))
        self.calls.append(("publish", complete))


def _fixture(
    tmp_path: Path,
    *,
    size=32,
    keys=("ref-a",),
    supports=("mask",),
    feature_view="raw",
    conditions=None,
    extra=None,
    species_condition="same-species",
    target_species=None,
    calibration=None,
    **overrides,
):
    images = tmp_path / "images"
    targets, _paths = write_target_images(
        images,
        keys=("t1.png", "t2.png"),
        species=target_species,
        selection_name="targets.csv",
    )
    if conditions is None:
        conditions = [
            {
                "support_type": supports[0],
                "reference_mode": "multi-shot",
                "fusion_mode": "prototype",
            }
        ]
    manifest_path, payload = build_reference_manifest(
        tmp_path / "manifest",
        keys=keys,
        supports=supports,
        species=("spA",) * len(keys),
        species_condition=species_condition,
        conditions=conditions,
        extra=extra,
    )
    checkpoint = _checkpoint(
        tmp_path / "ssl.pth", {"teacher": _state(3, size=size)}, size=size
    )
    values = {
        "out_dir": tmp_path / "out",
        "checkpoint": checkpoint,
        "input_images_dir": images,
        "input_data": targets,
        "reference_manifest": manifest_path,
        "support_type": supports[0],
        "feature_view": feature_view,
    }
    if calibration is not None:
        values.update(calibration)
    values.update(overrides)
    request = resolve_exemplar_request(values)
    return request, {
        "images": images,
        "checkpoint": checkpoint,
        "manifest": manifest_path,
        "payload": payload,
        "targets": targets,
    }


def test_raw_checkpoint_runtime_binding_and_full_support(tmp_path, monkeypatch):
    request, _ = _fixture(tmp_path)
    port = FakePort()
    import otuformer.downstream.segment.exemplar.inputs as inputs_module

    real_builder = inputs_module.build_exemplar_binding
    built = []

    def wrapped_builder(req, keys, *, implementation_identity):
        binding = real_builder(req, keys, implementation_identity=implementation_identity)
        built.append((req, list(keys), binding))
        return binding

    monkeypatch.setattr(inputs_module, "build_exemplar_binding", wrapped_builder)
    outcome = run_exemplar(request, recovery=port)
    assert outcome.status == "complete"
    assert len(built) == 1
    built_request, built_keys, built_binding = built[0]
    assert built_keys == ["t1.png", "t2.png"]
    assert built_request is request
    preflight = [call for call in port.calls if call[0] == "preflight"]
    assert len(preflight) == 1
    assert preflight[0][2] is built_binding
    assert built_binding["operation"] == "exemplar"
    assert built_binding["requested_keys"] == ["t1.png", "t2.png"]
    assert built_binding["source_roles"]["references"] == ["ref-a"]
    assert built_binding["ids"] == ["ref-a", "t1.png", "t2.png"]
    # Invalidation happens before row reuse/records; publication follows.
    assert port.events[0] == "preflight"
    assert port.events[1] == "invalidate"
    assert port.events[-1] == ("publish", True)
    assert outcome.record["operation"] == "exemplar"
    assert outcome.record["requested_keys"] == ["t1.png", "t2.png"]
    assert outcome.record["processed_keys"] == ["t1.png", "t2.png"]
    assert outcome.record["reused_keys"] == []
    assert outcome.record["rank_selection"] is None
    assert outcome.record["basis"]["source"] == "none"
    assert outcome.record["excluded_calibration_image_ids"] == []
    assert len(outcome.record["predictions"]) == 2
    records = [call[2] for call in port.calls if call[0] == "record"]
    assert [record.image_key for record in records] == ["t1.png", "t2.png"]
    for record, summary in zip(records, outcome.record["predictions"]):
        assert isinstance(record, ExemplarPredictionRecord)
        assert record.width == 16 and record.height == 16
        assert record.labels.shape == (16, 16)
        assert record.support.shape == (16, 16)
        assert bool(record.support.all())
        assert summary["support_full"] is True
        if record.status == "not_found":
            assert not record.labels.any()
            assert record.score is None and record.score_basis is None
    # Reference image is never a target; targets require no alpha/COCO support.
    assert "ref-a" not in outcome.record["requested_keys"]


def test_reused_completed_rows_are_not_recomputed(tmp_path):
    request, _ = _fixture(tmp_path)
    reused_record = ExemplarPredictionRecord(
        image_key="t1.png",
        width=16,
        height=16,
        labels=np.zeros((16, 16), dtype=np.uint8),
        support=np.ones((16, 16), dtype=bool),
        status="not_found",
        score=None,
        score_basis=None,
        diagnostics={"reused": True},
    )
    port = FakePort(reuse={"t1.png": reused_record})
    outcome = run_exemplar(request, recovery=port)
    assert outcome.record["reused_keys"] == ["t1.png"]
    assert outcome.record["processed_keys"] == ["t2.png"]
    recorded = [call[1] for call in port.calls if call[0] == "record"]
    assert recorded == ["t2.png"]
    reuse_keys = [call[1] for call in port.calls if call[0] == "reuse"]
    assert reuse_keys == ["t1.png", "t2.png"]
    assert port.events[-1] == ("publish", True)


def test_not_found_result_has_full_support(tmp_path, monkeypatch):
    request, _ = _fixture(tmp_path)

    def empty_match(references, target, *, feature_view, fusion_mode):
        return ExemplarMaskResult(
            final_mask=torch.zeros((2, 2), dtype=torch.bool),
            candidate_support=torch.ones((2, 2), dtype=torch.bool),
            forward_support=torch.ones((2, 2), dtype=torch.bool),
            backward_support=torch.ones((2, 2), dtype=torch.bool),
            cluster_labels=None,
            cluster_scores={},
            seed_cluster=None,
            accepted_clusters=(),
            score=None,
            score_basis=None,
            status="not_found",
            fallback=False,
            fallback_reason=None,
            feature_view=feature_view,
            fusion_mode=fusion_mode,
            method={"name": "test", "official": True, "extension": False},
            reference_ids=tuple(sample.reference_id for sample in references),
            removed_invalid_references=(),
            diagnostics={},
        )

    monkeypatch.setattr(runtime_module, "match_target", empty_match)
    port = FakePort()
    outcome = run_exemplar(request, recovery=port)
    records = [call[2] for call in port.calls if call[0] == "record"]
    assert len(records) == 2
    for record in records:
        assert record.status == "not_found"
        assert record.score is None and record.score_basis is None
        assert record.labels.shape == (16, 16)
        assert not record.labels.any()
        assert bool(record.support.all())
        assert record.support.shape == record.labels.shape
    assert all(summary["status"] == "not_found" for summary in outcome.record["predictions"])
    assert all(summary["support_full"] is True for summary in outcome.record["predictions"])


def test_invalid_box_reference_removal_and_single_failure(tmp_path):
    # Multi-reference input drops one invalid adapted reference and continues.
    request, _ = _fixture(
        tmp_path,
        keys=("ref-a", "ref-b"),
        supports=("box",),
        conditions=[
            {"support_type": "box", "reference_mode": "multi-shot", "fusion_mode": "prototype"}
        ],
        extra={"ref-b": {"box_xyxy": [20.0, 20.0, 25.0, 25.0]}},
    )
    port = FakePort()
    outcome = run_exemplar(request, recovery=port)
    assert outcome.record["reference_ids"] == ["ref-a"]
    assert len(outcome.record["removed_invalid_references"]) == 1
    removed = outcome.record["removed_invalid_references"][0]
    assert removed["reference_id"] == "ref-b"
    assert removed["status"] == "invalid_reference"
    assert "zero area" in removed["reason"]
    records = [call[2] for call in port.calls if call[0] == "record"]
    assert all(record.diagnostics["reference_ids"] == ["ref-a"] for record in records)
    assert all(
        record.diagnostics["removed_invalid_references"][0]["reference_id"] == "ref-b"
        for record in records
    )

    # A single invalid reference fails before preflight/output activation.
    single_request, _ = _fixture(
        tmp_path / "single",
        keys=("ref-a",),
        supports=("box",),
        conditions=[
            {"support_type": "box", "reference_mode": "multi-shot", "fusion_mode": "prototype"}
        ],
        extra={"ref-a": {"box_xyxy": [20.0, 20.0, 25.0, 25.0]}},
    )
    port2 = FakePort()
    with pytest.raises(InvalidReferenceError) as exc:
        run_exemplar(single_request, recovery=port2)
    assert exc.value.code == "invalid_reference"
    assert [call[0] for call in port2.calls] == ["preflight", "invalidate"]


def test_debiased_checkpoint_builds_basis_freezes_rank_and_saves_artifact(tmp_path):
    save = tmp_path / "saved-basis.npz"
    request, _ = _fixture(
        tmp_path,
        size=96,
        feature_view="debiased",
        save_basis=save,
    )
    port = FakePort()
    outcome = run_exemplar(request, recovery=port)
    assert outcome.status == "complete"
    assert save.is_file()
    with np.load(save, allow_pickle=False) as payload:
        assert set(payload.files) == {"vectors", "singular_values", "metadata"}
    assert outcome.record["basis"]["source"] == "checkpoint"
    assert outcome.record["basis"]["saved"] == str(save)
    assert outcome.record["basis"]["candidates"] == [24]
    rank = outcome.record["rank_selection"]
    assert rank is not None
    assert rank["calibration_mode"] == "single-reference-fallback"
    assert rank["rank"] == 24
    assert rank["provenance"]["calibrated"] is False
    assert rank["excluded_image_ids"] == ["ref-a"]
    preflight = [call for call in port.calls if call[0] == "preflight"][0]
    assert preflight[1].rank_selection is None
    resolved = [call for call in port.calls if call[0] == "bind_resolved"]
    assert len(resolved) == 1
    resolution = resolved[0][1]
    assert resolution["rank_selection"]["rank"] == 24
    assert resolution["basis"]["source"] == "checkpoint"
    for record in [call[2] for call in port.calls if call[0] == "record"]:
        assert record.diagnostics["rank_selection"]["rank"] == 24
        assert record.diagnostics["feature_view"] == "debiased"


def test_preflight_failure_happens_before_encoder_or_basis_output(tmp_path, monkeypatch):
    save = tmp_path / "never-basis.npz"
    request, _ = _fixture(
        tmp_path,
        size=96,
        feature_view="debiased",
        save_basis=save,
    )
    activated = []
    real_prepare = runtime_module.prepare_source

    def tracking_prepare(*args, **kwargs):
        activated.append(True)
        return real_prepare(*args, **kwargs)

    monkeypatch.setattr(runtime_module, "prepare_source", tracking_prepare)

    class FailingPort(FakePort):
        def preflight(self, request, binding):
            self.events.append("preflight-failed")
            raise ValueError("foreign journal state")

    port = FailingPort()
    with pytest.raises(ValueError, match="foreign journal"):
        run_exemplar(request, recovery=port)
    assert activated == []
    assert not save.exists()
    assert not [call for call in port.calls if call[0] in ("preflight", "reuse", "record", "publish")]
    assert port.events == ["preflight-failed"]


def test_debiased_multi_reference_removes_invalid_support_before_calibration(tmp_path):
    request, _ = _fixture(
        tmp_path,
        size=96,
        keys=("ref-a", "ref-b"),
        supports=("box",),
        feature_view="debiased",
        conditions=[
            {"support_type": "box", "reference_mode": "multi-shot", "fusion_mode": "prototype"}
        ],
        extra={"ref-b": {"box_xyxy": [20.0, 20.0, 25.0, 25.0]}},
    )
    port = FakePort()
    outcome = run_exemplar(request, recovery=port)
    assert outcome.status == "complete"
    assert outcome.record["reference_ids"] == ["ref-a"]
    assert len(outcome.record["removed_invalid_references"]) == 1
    assert outcome.record["removed_invalid_references"][0]["reference_id"] == "ref-b"
    assert outcome.record["rank_selection"]["calibration_mode"] == "single-reference-fallback"
    resolution = [call for call in port.calls if call[0] == "bind_resolved"][0][1]
    assert resolution["reference_ids"] == ["ref-a"]
    assert resolution["removed_invalid_references"][0]["reference_id"] == "ref-b"
    records = [call[2] for call in port.calls if call[0] == "record"]
    assert records and all(record.diagnostics["reference_ids"] == ["ref-a"] for record in records)


def test_calibration_omits_condition_invalid_mask_support_per_condition(tmp_path):
    import numpy as np
    from PIL import Image

    request, info = _fixture(
        tmp_path,
        size=96,
        keys=("ref-a", "ref-b"),
        supports=("mask", "box"),
        feature_view="debiased",
        conditions=[
            {"support_type": "box", "reference_mode": "multi-shot", "fusion_mode": "prototype"},
            {"support_type": "mask", "reference_mode": "one-shot", "fusion_mode": "prototype"},
        ],
        support_type="box",
        reference_mode="multi-shot",
        fusion_mode="prototype",
    )
    # ref-b's mask has no foreground pixels: its box request support is valid,
    # but the declared mask calibration condition must omit that support.
    bad_mask = info["manifest"].parent / "masks" / "ref-b.png"
    Image.fromarray(np.zeros((16, 16), dtype=np.uint8), mode="L").save(bad_mask)
    port = FakePort()
    outcome = run_exemplar(request, recovery=port)
    assert outcome.status == "complete"
    rank = outcome.record["rank_selection"]
    assert rank["rank"] == 24
    assert rank["calibration_mode"] == "leave-one-reference-out"
    omissions = rank["provenance"]["omitted_conditions"]
    assert any(item["condition"]["support_type"] == "mask" for item in omissions)
    assert any(
        item["condition"]["support_type"] == "mask"
        and "valid mask support" in item["reason"]
        for item in omissions
    )
    # Only the box condition remains in the valid fold set.
    assert all(
        item["condition"]["support_type"] == "box"
        for item in rank["provenance"]["folds"]
    )


def test_debiased_validation_pair_is_bound_and_calibration_images_not_targets(tmp_path):
    images = tmp_path / "images"
    targets, _ = write_target_images(images, keys=("t1.png", "t2.png"))
    selection, coco = write_calibration_fixture(
        images, keys=("cal1.png", "cal2.png"), prefix="cal"
    )
    manifest_path, _ = build_reference_manifest(
        tmp_path / "manifest",
        keys=("ref-a",),
        species=("spA",),
        conditions=[
            {"support_type": "mask", "reference_mode": "multi-shot", "fusion_mode": "prototype"}
        ],
    )
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(4, size=96)}, size=96)
    request = resolve_exemplar_request(
        {
            "out_dir": tmp_path / "out",
            "checkpoint": checkpoint,
            "input_images_dir": images,
            "input_data": targets,
            "reference_manifest": manifest_path,
            "support_type": "mask",
            "feature_view": "debiased",
            "calibration_data": selection,
            "calibration_coco_instances": coco,
        }
    )
    assert request.validation_selection is not None
    port = FakePort()
    outcome = run_exemplar(request, recovery=port)
    assert outcome.record["requested_keys"] == ["t1.png", "t2.png"]
    assert outcome.record["processed_keys"] == ["t1.png", "t2.png"]
    assert "cal1.png" not in outcome.record["requested_keys"]
    rank = outcome.record["rank_selection"]
    assert rank["calibration_mode"] == "validation"
    assert rank["rank"] == 24
    assert "cal1.png" in rank["excluded_image_ids"]
    assert "cal2.png" in rank["excluded_image_ids"]
    assert "ref-a" in rank["excluded_image_ids"]
    assert rank["provenance"]["fold_count"] == 2
    assert all(item["held_out_image_id"] in ("cal1.png", "cal2.png") for item in rank["provenance"]["folds"])


def test_spatial_cache_debiased_compatible_basis_runs(tmp_path):
    from otuformer.downstream.segment.exemplar.positional import (
        SpatialFeatureModule,
        build_positional_basis,
        write_basis,
    )
    from otuformer.downstream.segment.features import (
        cache_training_source,
        prepare_source,
    )
    from otuformer.vision.spatial_fusion import resolve_spatial_fusion

    request, info = _fixture(
        tmp_path,
        size=96,
        feature_view="debiased",
        save_basis=tmp_path / "basis.npz",
    )
    # Build the compatible basis artifact from the same checkpoint/recipe.
    source = prepare_source(
        checkpoint=request.checkpoint,
        purpose="regions",
        extract_size=96,
        device="cpu",
        layer_preset="last",
    )
    recipe = resolve_spatial_fusion(
        tuple(source.layers),
        tuple(int(value) for value in source.source_widths),
        kind="single-stage",
        aggregation=None,
    )
    basis = build_positional_basis(
        SpatialFeatureModule(source, recipe), image_size=source.network_size
    )
    write_basis(tmp_path / "basis.npz", basis)
    source.close()

    images = info["images"]
    reference_image = info["manifest"].parent / "images" / "ref-a.png"
    row_paths = {
        "ref-a": reference_image,
        "t1.png": images / "t1.png",
        "t2.png": images / "t2.png",
    }
    rows = rows_for_paths(row_paths)
    cache = tmp_path / "spatial-cache"
    cache_source = prepare_source(
        checkpoint=request.checkpoint,
        purpose="semantic",
        extract_size=96,
        device="cpu",
    )
    cached = cache_training_source(
        cache_source, rows, cache_dir=cache, batch_size=1, num_workers=0, purpose="semantic"
    )
    cached.close()

    spatial_request = resolve_exemplar_request(
        {
            "out_dir": tmp_path / "out-spatial",
            "spatial_input": cache,
            "input_data": info["targets"],
            "reference_manifest": info["manifest"],
            "support_type": "mask",
            "feature_view": "debiased",
            "basis_artifact": tmp_path / "basis.npz",
        }
    )
    port = FakePort()
    outcome = run_exemplar(spatial_request, recovery=port)
    assert outcome.record["basis"]["source"] == "artifact"
    assert outcome.record["rank_selection"]["rank"] == 24
    assert outcome.record["processed_keys"] == ["t1.png", "t2.png"]
    assert len(outcome.record["predictions"]) == 2


def test_spatial_cache_raw_runtime_and_incompatible_basis_rejected(tmp_path):
    from otuformer.downstream.segment.features import (
        cache_training_source,
        prepare_source,
    )

    images = tmp_path / "images"
    targets, paths = write_target_images(images, keys=("t1.png", "t2.png"))
    manifest_path, payload = build_reference_manifest(
        tmp_path / "manifest",
        keys=("ref-a",),
        supports=("mask",),
        species=("spA",),
        conditions=[
            {"support_type": "mask", "reference_mode": "multi-shot", "fusion_mode": "prototype"}
        ],
    )
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(5, size=32)}, size=32)
    reference_image = tmp_path / "manifest" / "images" / "ref-a.png"
    row_paths = {"ref-a": reference_image, **paths}
    rows = rows_for_paths(row_paths)
    cache = tmp_path / "spatial-cache"
    source = prepare_source(
        checkpoint=checkpoint,
        purpose="semantic",
        extract_size=32,
        device="cpu",
    )
    cached = cache_training_source(
        source, rows, cache_dir=cache, batch_size=2, num_workers=0, purpose="semantic"
    )
    cached.close()

    request = resolve_exemplar_request(
        {
            "out_dir": tmp_path / "out",
            "spatial_input": cache,
            "input_data": targets,
            "reference_manifest": manifest_path,
            "support_type": "mask",
            "feature_view": "raw",
        }
    )
    port = FakePort()
    outcome = run_exemplar(request, recovery=port)
    assert outcome.status == "complete"
    assert outcome.record["processed_keys"] == ["t1.png", "t2.png"]
    assert outcome.record["basis"]["source"] == "none"
    assert len(outcome.record["predictions"]) == 2

    # Malformed and incompatible basis artifacts fail before preflight.
    bad_basis = tmp_path / "bad-basis.npz"
    bad_basis.write_bytes(b"not a basis")
    bad_request = resolve_exemplar_request(
        {
            "out_dir": tmp_path / "out2",
            "spatial_input": cache,
            "input_data": targets,
            "reference_manifest": manifest_path,
            "support_type": "mask",
            "feature_view": "debiased",
            "basis_artifact": bad_basis,
        }
    )
    port_bad = FakePort()
    with pytest.raises(ExemplarInputError) as exc:
        run_exemplar(bad_request, recovery=port_bad)
    assert exc.value.code == "invalid_basis_artifact"
    assert [call[0] for call in port_bad.calls] == ["preflight", "invalidate"]

    # A valid but incompatible basis (different input/grid contract).
    _other_request, _ = _fixture(
        tmp_path / "other",
        size=96,
        feature_view="debiased",
        save_basis=tmp_path / "other-basis.npz",
    )
    other_port = FakePort()
    run_exemplar(_other_request, recovery=other_port)
    incompatible_request = resolve_exemplar_request(
        {
            "out_dir": tmp_path / "out3",
            "spatial_input": cache,
            "input_data": targets,
            "reference_manifest": manifest_path,
            "support_type": "mask",
            "feature_view": "debiased",
            "basis_artifact": tmp_path / "other-basis.npz",
        }
    )
    port_incompatible = FakePort()
    with pytest.raises(ExemplarInputError) as exc:
        run_exemplar(incompatible_request, recovery=port_incompatible)
    assert exc.value.code == "invalid_basis_artifact"
    assert [call[0] for call in port_incompatible.calls] == ["preflight", "invalidate"]


def test_nested_target_path_collision_fails_before_encoder_or_writes(tmp_path, monkeypatch):
    for order, keys in enumerate(
        (("foo.jpg", "foo.png/bar.jpg"), ("foo.png/bar.jpg", "foo.jpg"))
    ):
        case = tmp_path / f"case-{order}"
        images = case / "images"
        targets, _ = write_target_images(images, keys=keys, selection_name="targets.csv")
        manifest_path, _ = build_reference_manifest(case / "manifest", keys=("ref-a",))
        checkpoint = _checkpoint(
            case / "ssl.pth", {"teacher": _state(3, size=32)}, size=32
        )
        request = resolve_exemplar_request(
            {
                "out_dir": case / "out",
                "checkpoint": checkpoint,
                "input_images_dir": images,
                "input_data": targets,
                "reference_manifest": manifest_path,
                "support_type": "mask",
                "save_support": "png",
            }
        )
        encoder_calls = []

        def forbidden_prepare(*args, **kwargs):
            encoder_calls.append(1)
            raise AssertionError("encoder must not activate for colliding target names")

        monkeypatch.setattr(runtime_module, "prepare_source", forbidden_prepare)
        port = FakePort()
        with pytest.raises(ExemplarInputError, match="collision"):
            run_exemplar(request, recovery=port)
        assert encoder_calls == []
        assert port.events == []
        assert not (case / "out").exists() or not (case / "out" / "labels").exists()


def test_runtime_rechecks_reference_asset_protection_before_side_effects(tmp_path, monkeypatch):
    request, info = _fixture(
        tmp_path, feature_view="debiased", save_basis=tmp_path / "safe-basis.npz"
    )
    manifest_path = info["manifest"]
    payload = info["payload"]
    mask_path = (manifest_path.parent / payload["references"][0]["mask"]).resolve()
    image_path = (manifest_path.parent / payload["references"][0]["image"]).resolve()
    mask_bytes = mask_path.read_bytes()
    image_bytes = image_path.read_bytes()
    encoder_calls = []

    def forbidden_prepare(*args, **kwargs):
        encoder_calls.append(1)
        raise AssertionError("encoder must not activate for unsafe input aliasing")

    monkeypatch.setattr(runtime_module, "prepare_source", forbidden_prepare)
    out = Path(request.out_dir)

    port = FakePort()
    with pytest.raises(ExemplarInputError, match="collides|save-basis|input"):
        run_exemplar(replace(request, save_basis=mask_path), recovery=port)
    assert encoder_calls == [] and port.events == []
    assert mask_path.read_bytes() == mask_bytes
    assert not out.exists()

    # Bypassing the resolver also cannot clear a directory holding reference assets.
    manifest_root = manifest_path.parent
    port2 = FakePort()
    with pytest.raises(ExemplarInputError, match="overwrite|clear|holds the input"):
        run_exemplar(
            replace(request, out_dir=manifest_root, overwrite=True),
            recovery=port2,
        )
    assert encoder_calls == [] and port2.events == []
    assert mask_path.read_bytes() == mask_bytes and image_path.read_bytes() == image_bytes
    assert manifest_path.is_file()
    assert not (manifest_root / ".batch-resume").exists()
    assert not (manifest_root / "logs").exists()
