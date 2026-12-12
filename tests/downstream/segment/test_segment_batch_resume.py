"""Recovery of source-space numeric predictions and their exports."""
import numpy as np
import pytest

from otuformer.downstream.batch_resume import BatchJournal
from otuformer.downstream.segment.artifacts import PredictionWriter
from otuformer.downstream.segment.records import ClassSchema, ImagePrediction


def test_discover_resume_keeps_success_and_repairs_only_missing_numeric(tmp_path, monkeypatch):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from otuformer.downstream.segment.runtime import run_discover
    from otuformer.downstream.segment import discovery
    cache, coco, train, val = _cache_and_truth(tmp_path)
    request = {"out_dir": tmp_path / "output", "spatial_input": cache, "feature_source": "block-grid", "seed": 1,
               "batch_size": 2, "num_workers": 0, "cpus": 1, "max_candidates": 1}
    first = run_discover(request)
    assert first.exit_code == 0, first.record
    original = discovery.discover
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(discovery, "discover", counted)
    second = run_discover({**request, "resume": True, "batch_size": 1})
    assert second.exit_code == 0, second.record
    assert calls == []
    mask = next((request["out_dir"] / "labels").glob("*.png"))
    mask.unlink()
    repaired = run_discover({**request, "resume": True})
    assert repaired.exit_code == 0, repaired.record
    assert calls == [1]


def test_semantic_resume_uses_saved_predictions(tmp_path, monkeypatch):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from tests.downstream.segment.support.segment_runtime import _train_request
    from otuformer.downstream.segment import runtime
    from otuformer.downstream.segment.runtime import run_train, run_predict
    cache, coco, train, val = _cache_and_truth(tmp_path)
    trained = run_train(_train_request(tmp_path, cache, coco, train, val, arch="linear"))
    assert trained.exit_code == 0
    request = {"out_dir": tmp_path / "pred", "head": tmp_path / "fit/head.pth", "spatial_input": cache,
               "refine_boundaries": "none", "cpus": 1, "batch_size": 1}
    first = run_predict(request)
    assert first.exit_code == 0, first.record
    def forbidden(*args, **kwargs):
        raise AssertionError("healthy saved predictions must skip inference")
    from otuformer.downstream.segment import prediction as prediction_module
    monkeypatch.setattr(prediction_module, "predict_semantic", forbidden)
    resumed = run_predict({**request, "resume": True})
    assert resumed.exit_code == 0, resumed.record


def test_discover_missing_source_first_binding_retries_only_restored_image(tmp_path, monkeypatch):
    from PIL import Image
    from otuformer.downstream.segment.runtime import run_discover
    from otuformer.downstream.segment import discovery
    from tests.spatial.support.helpers import write_checkpoint
    images = tmp_path / "images"; images.mkdir()
    Image.new("RGB", (32, 32), (20, 40, 60)).save(images / "a.png")
    selection = tmp_path / "input.csv"; selection.write_text("image\na.png\nb.png\n")
    checkpoint = write_checkpoint(tmp_path / "model.pt", image_size=32)
    request = {"out_dir": tmp_path / "out", "checkpoint": checkpoint, "input_images_dir": images,
               "input_data": selection, "extract_size": "32", "cpus": 1, "num_workers": 0, "batch_size": 1}
    first = run_discover(request)
    assert first.exit_code == 1, first.record
    manifest = BatchJournal._load(request["out_dir"] / ".batch-resume/manifest.json")
    journal = BatchJournal.open(request["out_dir"], operation="discover", binding=manifest["binding"], resume=True)
    assert journal.source_digest("a.png") is not None
    assert journal.source_digest("b.png") is None
    assert (request["out_dir"] / "retry.csv").is_file()
    Image.new("RGB", (32, 32), (60, 40, 20)).save(images / "b.png")
    original = discovery.discover; calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(discovery, "discover", counted)
    resumed = run_discover({**request, "resume": True})
    assert resumed.exit_code == 0, resumed.record
    assert calls == [1]
    assert journal.source_digest("b.png") is not None
    assert not (request["out_dir"] / "retry.csv").exists()
    assert "retry.csv" not in journal.require_publication()["files"]
    before = {p: p.read_bytes() for p in request["out_dir"].rglob("*") if p.is_file()}
    Image.new("RGB", (32, 32), (0, 0, 0)).save(images / "a.png")
    import pytest
    with pytest.raises(ValueError, match="source bytes changed"):
        run_discover({**request, "resume": True})
    assert before == {p: p.read_bytes() for p in request["out_dir"].rglob("*") if p.is_file()}


def test_export_generation_retires_vanished_object_only(tmp_path):
    from tests.downstream.segment.support.segment_crop_sheet import _fixture
    from otuformer.downstream.segment.recovery import reuse
    prediction, rgb = _fixture()
    schema = ClassSchema.build(("body",), (1,))
    journal = BatchJournal.open(tmp_path, operation="predict", binding={"ids": [prediction.image_key]}, resume=False)
    journal.bind_source(prediction.image_key, "a" * 64)
    writer = PredictionWriter(tmp_path, task="semantic", schema=schema, provenance={}, requested_keys=(prediction.image_key,))
    writer.add(prediction, rgb=rgb, save_object_crops="separate", save_overlay="color", journal=journal)
    old = journal.read_unit("segment-exports", prediction.image_key)
    old_paths = {item["path"] for item in old["exports"]["crops"]}
    unrelated = tmp_path / "crops/untracked.txt"
    unrelated.write_text("keep")
    one = prediction.objects[:1]
    from otuformer.data.masks import quiet_pycocotools_decode
    from pycocotools import mask as mu
    rle = dict(one[0].mask_rle);rle["counts"] = rle["counts"].encode() if isinstance(rle["counts"], str) else rle["counts"]
    with quiet_pycocotools_decode():
        labels = mu.decode(rle).astype(np.int32)
    repaired = ImagePrediction(prediction.image_key, labels, prediction.support, one)
    other = PredictionWriter(tmp_path, task="semantic", schema=schema, provenance={}, requested_keys=(prediction.image_key,))
    other.add(repaired, rgb=rgb, save_object_crops="separate", save_overlay="color", journal=journal)
    current = journal.read_unit("segment-exports", prediction.image_key)
    assert old["generation"] != current["generation"]
    assert len(current["exports"]["crops"]) == 1
    for path in old_paths - {item["path"] for item in current["exports"]["crops"]}:
        from pathlib import Path
        assert not Path(path).exists()
    assert unrelated.read_text() == "keep"


def test_discovery_dynamic_keys_recover_from_source_bound_alias(tmp_path, monkeypatch):
    from dataclasses import replace
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from otuformer.downstream.segment.runtime import run_discover
    from otuformer.downstream.segment import discovery
    from otuformer.downstream.segment.artifacts import open_predictions
    cache, coco, train, val = _cache_and_truth(tmp_path)
    request = {"out_dir": tmp_path / "dynamic", "spatial_input": cache,
               "feature_source": "block-grid", "cpus": 1, "max_candidates": 1}
    original = discovery.discover
    def dynamic(grid, **kwargs):
        value = original(grid, **kwargs)
        return replace(value, image_key="dynamic/" + value.image_key)
    monkeypatch.setattr(discovery, "discover", dynamic)
    first = run_discover(request)
    assert first.exit_code == 1, first.record
    first_keys = open_predictions(request["out_dir"]).keys
    assert all(key.startswith("dynamic/") for key in first_keys)
    def forbidden(*args, **kwargs):
        raise AssertionError("source-backed aliases must be recovered")
    monkeypatch.setattr(discovery, "discover", forbidden)
    second = run_discover({**request, "resume": True})
    assert second.exit_code == 1, second.record
    assert open_predictions(request["out_dir"]).keys == first_keys


def test_joint_discovery_rejects_changed_external_void_before_writes(tmp_path):
    from PIL import Image
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from otuformer.downstream.segment.runtime import run_discover
    import pytest
    cache, coco, train, val = _cache_and_truth(tmp_path)
    void = tmp_path / "void.png"
    Image.fromarray(np.zeros((40, 48), np.uint8)).save(void)
    val.write_text("image,annotation_status,void_mask\nb.png,complete,void.png\n")
    request = {"out_dir": tmp_path / "void-run", "spatial_input": cache, "truth_data": val,
               "coco_instances": coco, "categories": ("Head",), "annotations_complete": True,
               "feature_source": "block-grid", "cpus": 1, "max_candidates": 1}
    first = run_discover(request)
    assert first.exit_code == 0, first.record
    before = {p: p.read_bytes() for p in request["out_dir"].rglob("*") if p.is_file()}
    changed = np.zeros((40, 48), np.uint8); changed[:, :12] = 255
    Image.fromarray(changed).save(void)
    with pytest.raises(ValueError, match="binding"):
        run_discover({**request, "resume": True})
    assert before == {p: p.read_bytes() for p in request["out_dir"].rglob("*") if p.is_file()}


def test_joint_discovery_evaluation_interruption_keeps_completed_inference(tmp_path, monkeypatch):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from otuformer.downstream.segment.runtime import run_discover
    from otuformer.downstream.segment import evaluation, discovery
    cache, coco, train, val = _cache_and_truth(tmp_path)
    request = {"out_dir": tmp_path / "joint", "spatial_input": cache, "truth_data": val,
               "coco_instances": coco, "categories": ("Head",), "annotations_complete": True,
               "feature_source": "block-grid", "cpus": 1, "batch_size": 1, "max_candidates": 1}
    original = evaluation.evaluate_product
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt()
    monkeypatch.setattr(evaluation, "evaluate_product", interrupted)
    first = run_discover(request)
    assert first.exit_code == 130
    assert (request["out_dir"] / "predictions/prediction_manifest.json").is_file()
    assert not (request["out_dir"] / ".batch-resume/final.json").exists()
    monkeypatch.setattr(evaluation, "evaluate_product", original)
    def forbidden(*args, **kwargs):
        raise AssertionError("completed inference must survive evaluation interruption")
    monkeypatch.setattr(discovery, "discover", forbidden)
    result = run_discover({**request, "resume": True})
    assert result.exit_code == 0, result.record
    assert (request["out_dir"] / ".batch-resume/final.json").is_file()


def test_completed_joint_report_is_revoked_before_interrupted_reevaluation(tmp_path, monkeypatch):
    import json
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from otuformer.downstream.segment.runtime import run_discover
    from otuformer.downstream.segment import evaluation
    cache, coco, train, val = _cache_and_truth(tmp_path)
    request = {"out_dir": tmp_path / "complete-joint", "spatial_input": cache, "truth_data": val,
               "coco_instances": coco, "categories": ("Head",), "annotations_complete": True,
               "feature_source": "block-grid", "cpus": 1, "max_candidates": 1}
    first = run_discover(request)
    assert first.exit_code == 0, first.record
    report = request["out_dir"] / "evaluation"
    assert json.loads((report / "summary.json").read_text())["status"] == "complete"
    assert (report / "metrics.csv").is_file()
    unrelated = report / "notes.txt"; unrelated.write_text("keep")
    original = evaluation.evaluate_product
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt()
    monkeypatch.setattr(evaluation, "evaluate_product", interrupted)
    outcome = run_discover({**request, "resume": True})
    assert outcome.exit_code == 130
    assert json.loads((report / "summary.json").read_text())["status"] != "complete"
    assert not (report / "metrics.csv").exists()
    assert not (report / "run_provenance.json").exists()
    assert unrelated.read_text() == "keep"
    monkeypatch.setattr(evaluation, "evaluate_product", original)
    resumed = run_discover({**request, "resume": True})
    assert resumed.exit_code == 0, resumed.record
    assert json.loads((report / "summary.json").read_text())["status"] == "complete"


@pytest.mark.parametrize("changed", [False, True])
def test_lost_source_binding_cross_checks_consumed_numeric_source(tmp_path, monkeypatch, changed):
    import pytest
    from PIL import Image
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from otuformer.downstream.segment.runtime import run_discover
    from otuformer.downstream.segment import discovery
    cache, coco, train, val = _cache_and_truth(tmp_path)
    request = {"out_dir": tmp_path / "lost-binding", "checkpoint": tmp_path / "model.pt",
               "input_images_dir": tmp_path / "images", "extract_size": "32",
               "feature_source": "block-grid", "cpus": 1, "num_workers": 0, "max_candidates": 1}
    first = run_discover(request)
    assert first.exit_code == 0, first.record
    manifest = BatchJournal._load(request["out_dir"] / ".batch-resume/manifest.json")
    journal = BatchJournal.open(request["out_dir"], operation="discover", binding=manifest["binding"], resume=True)
    original = journal.source_digest("a.png")
    journal._source_path("a.png").unlink()
    if changed:
        Image.new("RGB", (48, 40), (240, 100, 0)).save(tmp_path / "images/a.png")
    before = {p: p.read_bytes() for p in request["out_dir"].rglob("*") if p.is_file()}
    def forbidden(*args, **kwargs):
        raise AssertionError("source validation/recovery must not infer healthy images")
    monkeypatch.setattr(discovery, "discover", forbidden)
    if changed:
        with pytest.raises(ValueError, match="source"):
            run_discover({**request, "resume": True})
        assert before == {p: p.read_bytes() for p in request["out_dir"].rglob("*") if p.is_file()}
    else:
        resumed = run_discover({**request, "resume": True})
        assert resumed.exit_code == 0, resumed.record
        assert journal.source_digest("a.png") == original
        assert journal.read_unit("segment-numeric", "a.png")["source_sha256"] == original


@pytest.mark.parametrize("scenario", ["unchanged", "changed", "missing_receipt", "changed_manifest"])
def test_lost_private_records_respect_published_source(tmp_path, scenario):
    from PIL import Image
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from otuformer.downstream.segment.runtime import run_discover

    _cache_and_truth(tmp_path)
    out = tmp_path / "lost-both"
    request = dict(out_dir=out, checkpoint=tmp_path / "model.pt", input_images_dir=tmp_path / "images",
                   extract_size="32", cpus=1, num_workers=0, max_candidates=1)
    assert run_discover(request).exit_code == 0
    manifest = BatchJournal._load(out / ".batch-resume/manifest.json")
    journal = BatchJournal.open(out, operation="discover", binding=manifest["binding"], resume=True)
    digest = journal.source_digest("a.png")
    journal._source_path("a.png").unlink()
    journal.invalidate_unit("segment-numeric", "a.png")
    if scenario == "missing_receipt":
        journal.invalidate_publication()
    if scenario == "changed_manifest":
        record = out / "prediction_manifest.json"
        record.write_bytes(record.read_bytes() + b"\n")
    if scenario != "unchanged":
        if scenario == "changed":
            Image.new("RGB", (48, 40), (245, 120, 10)).save(tmp_path / "images/a.png")
        before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
        with pytest.raises(ValueError, match="source|publication record"):
            run_discover({**request, "resume": True})
        assert before == {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    else:
        assert run_discover({**request, "resume": True}).exit_code == 0
        assert journal.source_digest("a.png") == digest


def test_numeric_without_consumed_source_evidence_cannot_rebind(tmp_path):
    from otuformer.downstream.segment.recovery import verify_source
    journal = BatchJournal.open(tmp_path, operation="discover", binding={"requested_keys": ["a.png"]}, resume=False)
    journal.commit_unit("segment-numeric", "a.png", {"image_key": "a.png"}, files=[])
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="source identity cannot be verified"):
        verify_source(journal, "a.png", "a" * 64)
    assert journal.source_digest("a.png") is None
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("dynamic", [False, True])
def test_discovery_first_image_repair_preserves_complete_objects_csv(tmp_path, monkeypatch, dynamic):
    import csv
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from tests.downstream.segment.support.segment_artifacts import _object
    from otuformer.downstream.segment.runtime import run_discover
    from otuformer.downstream.segment import discovery
    cache, coco, train, val = _cache_and_truth(tmp_path)
    calls = []
    def deterministic(grid, **kwargs):
        calls.append(grid.image_key)
        mask = np.zeros((40, 48), bool); mask[3:10, 4:12] = True
        key = f"dynamic/{grid.image_key}" if dynamic else grid.image_key
        return ImagePrediction(key, mask.astype(np.int32), np.ones_like(mask), (_object(mask, 1, "o1"),))
    monkeypatch.setattr(discovery, "discover", deterministic)
    request = {"out_dir": tmp_path / "ordered", "spatial_input": cache, "cpus": 1, "batch_size": 1}
    first = run_discover(request)
    assert first.exit_code == int(dynamic), first.record
    out = request["out_dir"]
    path = out / "objects.csv"
    before = path.read_bytes()
    inventory = BatchJournal._load(out / "prediction_manifest.json")["requested_keys"]
    keys = ["dynamic/a.png", "dynamic/b.png"] if dynamic else ["a.png", "b.png"]
    with path.open() as handle:
        assert [r["image_key"] for r in csv.DictReader(handle)] == keys
    (out / "labels" / keys[0]).unlink()
    calls.clear()
    resumed = run_discover({**request, "resume": True})
    assert resumed.exit_code == int(dynamic), resumed.record
    assert calls == ["a.png"]
    assert path.read_bytes() == before
    assert BatchJournal._load(out / "prediction_manifest.json")["requested_keys"] == inventory


@pytest.mark.parametrize("joint", [False, True])
def test_segment_receipt_ignores_user_files_but_checks_managed_outputs(tmp_path, joint):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from otuformer.downstream.segment.runtime import run_discover
    cache, coco, train, val = _cache_and_truth(tmp_path)
    request = {"out_dir": tmp_path / "managed-receipt", "spatial_input": cache, "cpus": 1, "max_candidates": 1}
    if joint:
        request.update(truth_data=val, coco_instances=coco, categories=("Head",), annotations_complete=True)
    first = run_discover(request)
    assert first.exit_code == 0, first.record
    notes = request["out_dir"] / "operator-notes.txt"; notes.write_text("original notes")
    product_dir = request["out_dir"] / "predictions" if joint else request["out_dir"]
    extra = product_dir / "labels/unmanaged.txt"; extra.write_text("unmanaged")
    evaluation_notes = request["out_dir"] / "evaluation/notes.txt" if joint else None
    if evaluation_notes:
        evaluation_notes.write_text("evaluation note")
    resumed = run_discover({**request, "resume": True})
    assert resumed.exit_code == 0, resumed.record
    manifest = BatchJournal._load(request["out_dir"] / ".batch-resume/manifest.json")
    journal = BatchJournal.open(request["out_dir"], operation="discover", binding=manifest["binding"], resume=True)
    receipt = journal.require_publication()
    assert "operator-notes.txt" not in receipt["files"]
    assert journal.relative_path(extra) not in receipt["files"]
    if evaluation_notes:
        assert journal.relative_path(evaluation_notes) not in receipt["files"]
        evaluation_notes.write_text("updated evaluation note")
    notes.write_text("updated notes"); extra.write_text("updated unmanaged")
    journal.require_publication()
    # A real numeric artifact remains covered by the receipt.
    next((product_dir / "labels").glob("*.png")).write_bytes(b"corrupt mask")
    with pytest.raises(ValueError, match="publication"):
        journal.require_publication()


@pytest.mark.parametrize("damage", ["numeric", "metrics", "summary", "coco_map"])
def test_damage_before_final_receipt_refuses_publication(tmp_path, monkeypatch, damage):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from otuformer.downstream.segment import recovery
    from otuformer.downstream.segment.runtime import run_discover

    cache, coco, _, val = _cache_and_truth(tmp_path)
    out = tmp_path / "last-stage"
    request = dict(out_dir=out, spatial_input=cache, cpus=1, max_candidates=1)
    if damage != "numeric":
        request.update(truth_data=val, coco_instances=coco, categories=("Head",), annotations_complete=True)
    publish = recovery.publish

    def damage_then_publish(journal, product_dir, *, complete):
        assert complete
        if damage == "numeric":
            next((product_dir / "labels").glob("*.png")).write_bytes(b"broken mask")
        else:
            filename = {"metrics": "metrics.csv", "summary": "summary.json", "coco_map": "coco_id_map.json"}[damage]
            (out / "evaluation" / filename).unlink()
        return publish(journal, product_dir, complete=complete)

    monkeypatch.setattr(recovery, "publish", damage_then_publish)
    result = run_discover(request)
    assert result.exit_code != 0
    assert not (out / ".batch-resume/final.json").exists()
    monkeypatch.setattr(recovery, "publish", publish)
    assert run_discover({**request, "resume": True}).exit_code == 0


def test_numeric_commit_survives_interruption_during_exports(tmp_path, monkeypatch):
    from otuformer.downstream.segment import artifacts
    from otuformer.downstream.segment.recovery import reuse
    schema = ClassSchema.build(("body",), (1,))
    journal = BatchJournal.open(tmp_path, operation="predict", binding={"ids": ["a.png"]}, resume=False)
    journal.bind_source("a.png", "a" * 64)
    writer = PredictionWriter(tmp_path, task="semantic", schema=schema, provenance={}, requested_keys=("a.png",))
    prediction = ImagePrediction("a.png", np.zeros((3, 4), np.int32), np.ones((3, 4), bool))
    original = artifacts._exports
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt()
    monkeypatch.setattr(artifacts, "_exports", interrupted)
    import pytest
    with pytest.raises(KeyboardInterrupt):
        writer.add(prediction, journal=journal, save_masked_image="binary")
    assert journal.read_unit("segment-numeric", "a.png") is not None
    assert journal.read_unit("segment-exports", "a.png") is None
    monkeypatch.setattr(artifacts, "_exports", original)
    assert reuse(writer, journal, "a.png", rgb=None, export_options={"save_object_crops": "none", "megaregion_distance_px": 5., "save_masked_image": "binary", "save_overlay": "none"})
    assert (tmp_path / "masked/a.png").is_file()


def test_image_numeric_survives_export_failure_and_saved_registration(tmp_path, monkeypatch):
    schema = ClassSchema.build(("body",), (1,))
    journal = BatchJournal.open(tmp_path, operation="predict", binding={"ids": ["a.png"]}, resume=False)
    journal.bind_source("a.png", "a" * 64)
    writer = PredictionWriter(tmp_path, task="semantic", schema=schema, provenance={}, requested_keys=("a.png",), images={})
    prediction = ImagePrediction(image_key="a.png", labels=np.zeros((3, 4), dtype=np.int32), support=np.ones((3, 4), dtype=bool), objects=(), diagnostics={})
    writer.add(prediction, journal=journal)
    numeric = journal.read_unit("segment-numeric", "a.png")
    assert numeric is not None
    assert journal.read_unit("segment-exports", "a.png")["generation"] == [numeric[k] for k in ("mask_sha256", "support_sha256", "regions_sha256")]
    restored = PredictionWriter(tmp_path, task="semantic", schema=schema, provenance={}, requested_keys=("a.png",), images={})
    restored.add_saved("a.png", numeric=numeric, exports=journal.read_unit("segment-exports", "a.png"))
    restored.finalize(status="complete", failures={})
    assert restored.rows["a.png"]["region_count"] == 0
