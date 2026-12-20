"""Exemplar recovery adapter, shared journal binding and product publication."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import numpy as np

from otuformer.downstream.batch_resume import BatchJournal, atomic_bytes
from otuformer.downstream.segment.exemplar.artifacts import open_exemplar_product
from otuformer.downstream.segment.exemplar.inputs import (
    ExemplarInputError,
    build_exemplar_binding,
    resolve_exemplar_request,
)
from otuformer.downstream.segment.exemplar.matching import InvalidReferenceError
from otuformer.downstream.segment.exemplar.recovery import (
    EVALUATION_FILES,
    ExemplarRecovery,
    invalidate_attached_evaluation,
    preflight_resume,
    prepare_resume,
    publish_exemplar,
    reuse_completed,
)
from otuformer.downstream.segment.exemplar import runtime as runtime_module
from otuformer.downstream.segment.exemplar.runtime import (
    IMPLEMENTATION_IDENTITY,
    ExemplarPredictionRecord,
    run_exemplar,
)
from tests.downstream.segment.exemplar.support import (
    build_reference_manifest,
    write_target_images,
)
from tests.downstream.segment.support.segment_features import _checkpoint, _state


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(
    tmp_path: Path,
    *,
    export_components=True,
    counts_reference=None,
    supports=("mask",),
    extra=None,
    checkpoint_size=32,
    conditions=None,
):
    images = tmp_path / "images"
    targets, paths = write_target_images(images, keys=("t1.png", "t2.png"))
    manifest_path, payload = build_reference_manifest(
        tmp_path / "manifest",
        keys=("ref-a",),
        supports=supports,
        extra=extra,
        conditions=conditions,
    )
    checkpoint = _checkpoint(
        tmp_path / "ssl.pth",
        {"teacher": _state(7, size=checkpoint_size)},
        size=checkpoint_size,
    )
    values = {
        "out_dir": tmp_path / "out",
        "checkpoint": checkpoint,
        "input_images_dir": images,
        "input_data": targets,
        "reference_manifest": manifest_path,
        "support_type": supports[0],
        "export_components": export_components,
    }
    if counts_reference is not None:
        from tests.downstream.segment.support.fixtures import (
            annotation,
            coco_source,
            image_entry,
            polygon,
            write_csv,
            write_json,
        )

        truth_selection = write_csv(
            tmp_path / "truth.csv",
            ["image", "annotation_status", counts_reference],
            [["t1.png", "complete", "2"], ["t2.png", "complete", "1"]],
        )
        truth_coco = write_json(
            tmp_path / "truth.coco.json",
            coco_source(
                [image_entry(1, "t1.png", 16, 16), image_entry(2, "t2.png", 16, 16)],
                [
                    annotation(1, 1, 1, [polygon(2, 2, 12, 12)], bbox=(2, 2, 10, 10), area=100.0),
                    annotation(2, 2, 1, [polygon(2, 2, 12, 12)], bbox=(2, 2, 10, 10), area=100.0),
                ],
                categories=[{"id": 1, "name": "Head"}],
            ),
        )
        values["truth_data"] = truth_selection
        values["coco_instances"] = truth_coco
        values["counts_reference"] = counts_reference
        values["counts_reference_semantics"] = "candidate-components"
    request = resolve_exemplar_request(values)
    reference_image = tmp_path / "manifest" / "images" / "ref-a.png"
    observed = {
        "ref-a": _sha(reference_image),
        "t1.png": _sha(paths["t1.png"]),
        "t2.png": _sha(paths["t2.png"]),
    }
    binding = build_exemplar_binding(
        request,
        ("t1.png", "t2.png"),
        implementation_identity=IMPLEMENTATION_IDENTITY,
    )
    return request, binding, observed


def test_concrete_adapter_publishes_complete_product_and_journal(tmp_path):
    request, binding, observed = _fixture(
        tmp_path, export_components=True, counts_reference="candidate_count"
    )
    port = ExemplarRecovery()
    try:
        outcome = run_exemplar(request, recovery=port)
    finally:
        port.close()
    assert outcome.status == "complete"
    root = Path(request.out_dir)
    product = open_exemplar_product(root)
    assert product.requested_keys == ("t1.png", "t2.png")
    assert product.manifest["task_type"] == "exemplar"
    assert product.manifest["schema_version"] == "otuformer.segment.exemplar.v1"
    assert product.manifest["artifact_version"] == 1
    assert product.manifest["component_export"] == {"enabled": True, "connectivity": 8}
    assert product.manifest["counts_declaration"] == {
        "column": "candidate_count",
        "semantics": "candidate-components",
    }
    assert product.manifest["condition"] == {
        "support_type": "mask",
        "reference_mode": "multi-shot",
        "fusion_mode": "prototype",
    }
    assert product.manifest["method"]["official"] is True
    assert product.manifest["feature_view"] == "raw"
    assert product.manifest["provenance"]["binding"]["binding_sha256"]
    for key in ("t1.png", "t2.png"):
        record = product.records[key]
        assert record.mask_path.startswith("predictions/labels/")
        assert record.support_path.startswith("predictions/support/")
        assert bool(record.prediction.support.all())
    journal = BatchJournal.open(
        root, operation="exemplar", binding=binding, resume=True
    )
    assert journal.manifest["operation"] == "exemplar"
    assert journal.manifest["binding"] == binding
    receipt = journal.require_publication()
    assert "manifest.json" in receipt["files"]
    assert "predictions/predictions.jsonl" in receipt["files"]
    assert "predictions/labels/t1.png" in receipt["files"]
    for key in ("ref-a", "t1.png", "t2.png"):
        assert journal.source_digest(key) == observed[key]
    assert journal.unit_record("exemplar", "t1.png") is not None
    assert set(journal.unit_record("exemplar", "t1.png")["files"]) == {
        "predictions/labels/t1.png",
        "predictions/support/t1.png",
    }
    assert journal.unit_record("exemplar", "t2.png") is not None


def test_resolved_identity_is_persisted_and_changed_rank_or_basis_rejected(tmp_path):
    request, binding, observed = _fixture(tmp_path)
    resolution = {
        "feature_identity": {"checkpoint_sha256": "a" * 64},
        "feature_recipe": {"kind": "single-stage", "aggregation": "per-layer"},
        "method": {
            "name": "insid3-style-prototype-averaging",
            "official": True,
            "extension": False,
        },
        "excluded_calibration_image_ids": [],
        "rank_selection": {
            "rank": 24,
            "calibration_mode": "validation",
            "candidate_scores": {"24": 0.5},
        },
        "basis": {
            "source": "checkpoint",
            "artifact": None,
            "schema_version": "otuformer.exemplar.positional-basis.v1",
            "candidates": [24],
            "numerical_rank": 30,
        },
        "removed_invalid_references": [],
        "reference_ids": ["ref-a"],
    }
    port = ExemplarRecovery()
    port.preflight(request, binding)
    port.bind_sources(observed)
    port.bind_resolved(resolution)
    journal = BatchJournal.open(
        Path(request.out_dir), operation="exemplar", binding=binding, resume=True
    )
    stored = journal.read_unit("exemplar-resolution", "t1.png")
    assert stored is not None
    assert stored["resolution"]["rank_selection"]["rank"] == 24
    port.publish(False)

    resume_request = replace(request, resume=True)
    port2 = ExemplarRecovery()
    port2.preflight(resume_request, binding)
    port2.bind_sources(observed)
    port2.bind_resolved(resolution)
    changed_rank = json.loads(json.dumps(resolution))
    changed_rank["rank_selection"]["rank"] = 12
    with pytest.raises(ValueError, match="resolved exemplar identity differs.*rank_selection"):
        port2.bind_resolved(changed_rank)
    changed_basis = json.loads(json.dumps(resolution))
    changed_basis["basis"]["candidates"] = [12]
    with pytest.raises(ValueError, match="resolved exemplar identity differs.*basis"):
        port2.bind_resolved(changed_basis)
    port2.publish(False)

    # A partial state with completed rows but no resolved identity fails preflight.
    missing_request, missing_binding, missing_observed = _fixture(tmp_path / "missing")
    port3 = ExemplarRecovery()
    port3.preflight(missing_request, missing_binding)
    port3.bind_sources(missing_observed)
    journal3 = port3.state.journal
    journal3.commit_unit(
        "exemplar",
        "t1.png",
        {
            "schema_version": "otuformer.exemplar.recovery-unit.v1",
            "stage": "exemplar",
            "source_key": "t1.png",
            "source_sha256": missing_observed["t1.png"],
            "row": {},
        },
        files=(),
    )
    port3.publish(False)
    with pytest.raises(ValueError, match="no resolved identity|missing its resolved identity|completed rows"):
        preflight_resume(replace(missing_request, resume=True), missing_binding)


def test_enabled_crop_masked_overlay_exports_are_published(tmp_path):
    request, binding, observed = _fixture(tmp_path)
    request = replace(
        request,
        save_object_crops="separate",
        save_masked_image="color",
        save_overlay="color",
        megaregion_distance_px=5.0,
    )
    # Rebuild the binding with the updated export settings.
    binding = build_exemplar_binding(
        request,
        ("t1.png", "t2.png"),
        implementation_identity=IMPLEMENTATION_IDENTITY,
    )
    port = ExemplarRecovery()
    try:
        outcome = run_exemplar(request, recovery=port)
    finally:
        port.close()
    assert outcome.status == "complete"
    root = Path(request.out_dir)
    product = open_exemplar_product(root)
    assert any((root / "predictions/masked").glob("*.png"))
    for record in product.records.values():
        assert (root / "predictions/masked" / f"{Path(record.mask_path).stem}.png").is_file()
        assert (root / "predictions/overlay" / f"{Path(record.mask_path).stem}.png").is_file()
        if record.components:
            for component in record.components:
                assert (
                    root
                    / "predictions/crops"
                    / f"{Path(record.mask_path).stem}-{component.component_id}.png"
                ).is_file()
    journal = BatchJournal.open(
        root, operation="exemplar", binding=binding, resume=True
    )
    receipt = journal.require_publication()
    assert any(name.startswith("predictions/masked/") for name in receipt["files"])
    assert any(name.startswith("predictions/overlay/") for name in receipt["files"])
    if any((root / "predictions/crops").glob("*.png")):
        assert any(name.startswith("predictions/crops/") for name in receipt["files"])


def test_independent_crop_overlay_exports_without_component_json(tmp_path):
    request, binding, observed = _fixture(tmp_path, export_components=False)
    request = replace(
        request,
        save_object_crops="separate",
        save_overlay="color",
    )
    binding = build_exemplar_binding(
        request,
        ("t1.png", "t2.png"),
        implementation_identity=IMPLEMENTATION_IDENTITY,
    )
    port = ExemplarRecovery()
    port.preflight(request, binding)
    port.bind_sources(observed)
    resolution = {
        "feature_identity": {"checkpoint_sha256": "a" * 64},
        "feature_recipe": {"kind": "single-stage", "aggregation": "per-layer"},
        "method": {
            "name": "insid3-style-prototype-averaging",
            "official": True,
            "extension": False,
        },
        "excluded_calibration_image_ids": [],
        "rank_selection": None,
        "basis": {
            "source": "none",
            "artifact": None,
            "schema_version": None,
            "candidates": [],
            "numerical_rank": None,
        },
        "removed_invalid_references": [],
        "reference_ids": ["ref-a"],
    }
    port.bind_resolved(resolution)
    labels = np.zeros((16, 16), dtype=np.uint8)
    labels[2:5, 2:5] = 1
    labels[8:11, 8:11] = 1
    found = ExemplarPredictionRecord(
        image_key="t1.png",
        width=16,
        height=16,
        labels=labels,
        support=np.ones((16, 16), dtype=bool),
        status="found",
        score=0.8,
        score_basis="max-accepted-cluster-combined",
        diagnostics={"feature_view": "raw", "fusion_mode": "prototype"},
    )
    empty = ExemplarPredictionRecord(
        image_key="t2.png",
        width=16,
        height=16,
        labels=np.zeros((16, 16), dtype=np.uint8),
        support=np.ones((16, 16), dtype=bool),
        status="not_found",
        score=None,
        score_basis=None,
        diagnostics={},
    )
    port.record_completed("t1.png", found)
    port.record_completed("t2.png", empty)
    port.publish(True)
    port.close()
    root = Path(request.out_dir)
    product = open_exemplar_product(root)
    assert product.manifest["component_export"] == {"enabled": False, "connectivity": 8}
    assert product.records["t1.png"].components == ()
    assert product.records["t2.png"].components == ()
    assert (root / "predictions/overlay/t1.png").is_file()
    assert (root / "predictions/overlay/t2.png").is_file()
    assert (root / "predictions/crops/t1-component-0001.png").is_file()
    assert (root / "predictions/crops/t1-component-0002.png").is_file()
    journal = BatchJournal.open(root, operation="exemplar", binding=binding, resume=True)
    receipt = journal.require_publication()
    assert "predictions/overlay/t1.png" in receipt["files"]
    assert "predictions/crops/t1-component-0001.png" in receipt["files"]


def test_deleted_declared_export_fails_product_read_and_resume_reuse(tmp_path):
    request, binding, observed = _fixture(tmp_path, export_components=False)
    request = replace(
        request,
        save_object_crops="separate",
        save_masked_image="binary",
        save_overlay="color",
    )
    binding = build_exemplar_binding(
        request,
        ("t1.png", "t2.png"),
        implementation_identity=IMPLEMENTATION_IDENTITY,
    )
    port = ExemplarRecovery()
    port.preflight(request, binding)
    port.bind_sources(observed)
    resolution = {
        "feature_identity": {"checkpoint_sha256": "a" * 64},
        "feature_recipe": {"kind": "single-stage", "aggregation": "per-layer"},
        "method": {
            "name": "insid3-style-prototype-averaging",
            "official": True,
            "extension": False,
        },
        "excluded_calibration_image_ids": [],
        "rank_selection": None,
        "basis": {
            "source": "none",
            "artifact": None,
            "schema_version": None,
            "candidates": [],
            "numerical_rank": None,
        },
        "removed_invalid_references": [],
        "reference_ids": ["ref-a"],
    }
    port.bind_resolved(resolution)
    labels = np.zeros((16, 16), dtype=np.uint8)
    labels[2:5, 2:5] = 1
    labels[8:11, 8:11] = 1
    found = ExemplarPredictionRecord(
        image_key="t1.png",
        width=16,
        height=16,
        labels=labels,
        support=np.ones((16, 16), dtype=bool),
        status="found",
        score=0.8,
        score_basis="max-accepted-cluster-combined",
        diagnostics={"feature_view": "raw", "fusion_mode": "prototype"},
    )
    empty = ExemplarPredictionRecord(
        image_key="t2.png",
        width=16,
        height=16,
        labels=np.zeros((16, 16), dtype=np.uint8),
        support=np.ones((16, 16), dtype=bool),
        status="not_found",
        score=None,
        score_basis=None,
        diagnostics={},
    )
    port.record_completed("t1.png", found)
    port.record_completed("t2.png", empty)
    port.publish(True)
    port.close()
    root = Path(request.out_dir)
    open_exemplar_product(root)
    crop = root / "predictions/crops/t1-component-0001.png"
    assert crop.is_file()
    crop.unlink()
    with pytest.raises(ValueError, match="missing|declared|export"):
        open_exemplar_product(root)
    resume_state = prepare_resume(replace(request, resume=True), binding, observed)
    try:
        assert reuse_completed(resume_state, "t1.png") is False
    finally:
        publish_exemplar(resume_state, root, complete=False)

    # Deleting an overlay export has the same validation failure.
    request2, binding2, observed2 = _fixture(tmp_path / "overlay", export_components=False)
    request2 = replace(request2, save_overlay="color")
    binding2 = build_exemplar_binding(
        request2,
        ("t1.png", "t2.png"),
        implementation_identity=IMPLEMENTATION_IDENTITY,
    )
    port2 = ExemplarRecovery()
    port2.preflight(request2, binding2)
    port2.bind_sources(observed2)
    port2.bind_resolved(resolution)
    port2.record_completed("t1.png", found)
    port2.record_completed("t2.png", empty)
    port2.publish(True)
    port2.close()
    root2 = Path(request2.out_dir)
    (root2 / "predictions/overlay/t1.png").unlink()
    with pytest.raises(ValueError, match="missing|declared|export"):
        open_exemplar_product(root2)


def test_shared_batchjournal_unit_and_publication_path_allowlists(tmp_path):
    request, binding, observed = _fixture(tmp_path)
    root = Path(request.out_dir)
    root.mkdir(parents=True)
    journal = BatchJournal.open(root, operation="exemplar", binding=binding, resume=False)
    for key, digest in observed.items():
        journal.bind_source(key, digest)
    label = root / "predictions" / "labels" / "t1.png"
    support = root / "predictions" / "support" / "t1.png"
    atomic_bytes(label, b"label")
    atomic_bytes(support, b"support")
    value = {"schema_version": "otuformer.exemplar.recovery-unit.v1", "stage": "exemplar"}
    journal.commit_unit("exemplar", "t1.png", value, files=[label, support])
    journal.validate()
    manifest = root / "manifest.json"
    atomic_bytes(manifest, b"{}")
    with pytest.raises(ValueError, match="unexpected recovery payload path"):
        journal.commit_unit("exemplar", "t1.png", value, files=[manifest])
    outside = root / "outside.txt"
    atomic_bytes(outside, b"x")
    with pytest.raises(ValueError, match="unexpected recovery payload path"):
        journal.commit_unit("exemplar", "t1.png", value, files=[outside])
    summary = root / "evaluation" / "summary.json"
    metrics = root / "evaluation" / "metrics.csv"
    atomic_bytes(summary, b'{"status":"complete"}')
    atomic_bytes(metrics, b"a,b\n")
    journal.commit_publication(
        record=manifest,
        files=[manifest, label, support, summary, metrics],
    )
    receipt = journal.require_publication()
    assert "manifest.json" in receipt["files"]
    assert "evaluation/summary.json" in receipt["files"]


def test_resume_reuses_verified_rows_and_changed_sources_or_binding_fail_early(
    tmp_path, monkeypatch
):
    request, binding, observed = _fixture(tmp_path)
    port = ExemplarRecovery()
    first = run_exemplar(request, recovery=port)
    port.close()
    assert first.status == "complete"
    product_before = open_exemplar_product(Path(request.out_dir))

    resume_request = replace(request, resume=True)
    reused_calls = []
    original_match = runtime_module.match_target

    def counting_match(*args, **kwargs):
        reused_calls.append(1)
        return original_match(*args, **kwargs)

    monkeypatch.setattr(runtime_module, "match_target", counting_match)
    port2 = ExemplarRecovery()
    try:
        second = run_exemplar(resume_request, recovery=port2)
    finally:
        port2.close()
    assert second.status == "complete"
    assert second.record["reused_keys"] == ["t1.png", "t2.png"]
    assert second.record["processed_keys"] == []
    assert reused_calls == []
    product_after = open_exemplar_product(Path(request.out_dir))
    assert product_after.requested_keys == product_before.requested_keys

    # Changed source bytes fail in prepare_resume before encoder activation.
    target_path = tmp_path / "images" / "t1.png"
    original_bytes = target_path.read_bytes()
    from PIL import Image

    Image.new("RGB", (16, 16), (1, 2, 3)).save(target_path)
    monkeypatch.setattr(runtime_module, "prepare_source", lambda *a, **k: (_ for _ in ()).throw(AssertionError("encoder activated")))
    port3 = ExemplarRecovery()
    with pytest.raises(ValueError, match="source bytes changed"):
        run_exemplar(resume_request, recovery=port3)
    port3.close()
    target_path.write_bytes(original_bytes)

    # Changed request binding fails at preflight before journal/encoder activation.
    changed_request = replace(request, resume=True, boundary_tolerance_px=3)
    with pytest.raises(ValueError, match="binding"):
        preflight_resume(changed_request, build_exemplar_binding(
            changed_request, ("t1.png", "t2.png"),
            implementation_identity=IMPLEMENTATION_IDENTITY,
        ))

    # Missing/malformed existing journal state fails in preflight before output activation.
    broken_root = tmp_path / "broken-out"
    (broken_root / ".batch-resume").mkdir(parents=True)
    (broken_root / ".batch-resume" / "manifest.json").write_text("not json")
    broken_request = replace(request, out_dir=broken_root, resume=True)
    with pytest.raises(ValueError, match="malformed|missing"):
        preflight_resume(broken_request, binding)

    # --resume and --overwrite are mutually exclusive.
    with pytest.raises(ValueError, match="resume"):
        preflight_resume(replace(request, resume=True, overwrite=True), binding)


def test_one_active_writer_fails_before_output_activation_and_lock_releases(tmp_path):
    request, binding, observed = _fixture(tmp_path)
    port = ExemplarRecovery()
    state = prepare_resume(request, binding, observed)
    with pytest.raises(ValueError, match="busy"):
        prepare_resume(request, binding, observed)
    publish_exemplar(state, state.product_root, complete=False)
    # Lock released: resuming the same partial journal can now proceed.
    resumed = prepare_resume(replace(request, resume=True), binding, observed)
    publish_exemplar(resumed, resumed.product_root, complete=False)


def test_completed_reuse_requires_authenticated_metadata_and_payload_reread(tmp_path):
    request, binding, observed = _fixture(tmp_path)
    port = ExemplarRecovery()
    run_exemplar(request, recovery=port)
    port.close()
    root = Path(request.out_dir)
    resume_request = replace(request, resume=True)
    state = prepare_resume(resume_request, binding, observed)
    assert reuse_completed(state, "t1.png") is True
    label_path = root / "predictions" / "labels" / "t1.png"
    original_label = label_path.read_bytes()
    label_path.write_bytes(b"corrupt")
    assert reuse_completed(state, "t1.png") is False
    label_path.write_bytes(original_label)

    # Malformed authenticated unit metadata fails explicitly.
    unit_path = state.journal._record_path("exemplar", "t2.png")
    record = json.loads(unit_path.read_text())
    record["value"] = {"schema_version": "otuformer.exemplar.recovery-unit.v1"}
    from otuformer.downstream.batch_resume import json_bytes

    content = {key: value for key, value in record.items() if key != "content_sha256"}
    record["content_sha256"] = hashlib.sha256(json_bytes(content)).hexdigest()
    unit_path.write_text(json_bytes(record).decode())
    with pytest.raises(ValueError, match="malformed"):
        reuse_completed(state, "t2.png")
    publish_exemplar(state, state.product_root, complete=False)


def test_invalid_reference_is_input_failure_without_target_product_row(tmp_path):
    request, binding, observed = _fixture(
        tmp_path,
        supports=("box",),
        extra={"ref-a": {"box_xyxy": [20.0, 20.0, 25.0, 25.0]}},
        conditions=[
            {
                "support_type": "box",
                "reference_mode": "multi-shot",
                "fusion_mode": "prototype",
            }
        ],
    )
    port = ExemplarRecovery()
    with pytest.raises(InvalidReferenceError) as exc:
        run_exemplar(request, recovery=port)
    port.close()
    assert exc.value.code == "invalid_reference"
    root = Path(request.out_dir)
    assert not (root / "manifest.json").exists()
    assert not (root / "predictions" / "predictions.jsonl").exists()
    assert not (root / ".batch-resume" / "final.json").exists()
    # The partial journal remains resumable without any target rows recorded.
    journal = BatchJournal.open(root, operation="exemplar", binding=binding, resume=True)
    assert journal.unit_record("exemplar", "t1.png") is None
    assert journal.unit_record("exemplar", "t2.png") is None


def test_evaluation_invalidation_and_publish_rejects_incomplete_evaluation(tmp_path):
    request, binding, observed = _fixture(tmp_path)
    port = ExemplarRecovery()
    run_exemplar(request, recovery=port)
    port.close()
    root = Path(request.out_dir)
    evaluation = root / "evaluation"
    evaluation.mkdir()
    for name in EVALUATION_FILES:
        if name == "summary.json":
            atomic_bytes(evaluation / name, b'{"status":"complete"}')
        else:
            atomic_bytes(evaluation / name, b"data\n")
    atomic_bytes(evaluation / "user-note.txt", b"keep")

    resume_request = replace(request, resume=True)
    state = prepare_resume(resume_request, binding, observed)
    invalidate_attached_evaluation(state)
    summary = json.loads((evaluation / "summary.json").read_text())
    assert summary["status"] == "incomplete"
    assert not (evaluation / "metrics.csv").exists()
    assert (evaluation / "user-note.txt").exists()
    publish_exemplar(state, root, complete=False)

    # A fresh complete state with no attached evaluation publishes normally.
    fresh_request, fresh_binding, fresh_observed = _fixture(tmp_path / "fresh")
    port2 = ExemplarRecovery()
    try:
        run_exemplar(fresh_request, recovery=port2)
    finally:
        port2.close()
    assert (Path(fresh_request.out_dir) / ".batch-resume" / "final.json").exists()
    with pytest.raises(ValueError):
        open_exemplar_product(Path(fresh_request.out_dir) / "missing")

    # Resuming with an attached evaluation that cannot become complete leaves
    # the publication receipt absent and the run resumable.
    eval_root = Path(request.out_dir)
    evaluation2 = eval_root / "evaluation"
    evaluation2.mkdir(exist_ok=True)
    atomic_bytes(evaluation2 / "summary.json", b'{"status":"incomplete"}')
    resume_port = ExemplarRecovery()
    try:
        with pytest.raises(ValueError, match="incomplete attached evaluation"):
            run_exemplar(resume_request, recovery=resume_port)
    finally:
        resume_port.close()
    assert not (eval_root / ".batch-resume" / "final.json").exists()
    assert json.loads((evaluation2 / "summary.json").read_text())["status"] == "incomplete"
    # The partial journal remains resumable.
    BatchJournal.open(eval_root, operation="exemplar", binding=binding, resume=True)
