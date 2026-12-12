"""Regressions for final-worktree audit findings, using isolated fixtures only."""
import numpy as np

from otuformer.downstream.segment.evaluation import per_object_coverage
from otuformer.downstream.segment.records import ClassSchema


def test_object_coverage_requires_matching_class():
    schema = ClassSchema.build(("A", "B"), (7, 8))
    annotation = {"id": 1, "category_id": 7, "segmentation": [[0,0,2,0,2,2,0,2]]}
    labels = np.full((2, 2), 2, np.int32)
    support = np.ones_like(labels, bool)
    rows = per_object_coverage([annotation], labels, support, schema=schema, width=2, height=2)
    assert rows[0]["coverage"] == 0
    labels[0] = 1
    rows = per_object_coverage([annotation], labels, support, schema=schema, width=2, height=2)
    assert rows[0]["coverage"] == 0.5


def test_resume_at_target_epoch_republishes_without_updates(tmp_path):
    from pathlib import Path
    import torch
    from tests.downstream.segment.support.segment_head import _training_fixture, _FakeSource
    from otuformer.downstream.segment.inputs import load_supervision
    from otuformer.downstream.segment.head import fit_head

    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    settings = {"learning_rate": 0.01, "max_epochs": 1, "seed": 11, "save_every_epochs": 1}
    original = fit_head(_FakeSource(), train, val, out_dir=tmp_path / "fit", settings=settings)
    before = torch.load(original["head"], weights_only=True)
    resumed = fit_head(_FakeSource(), train, val, out_dir=tmp_path / "fit", settings=settings,
                       resume=Path(original["latest"]))
    after = torch.load(resumed["head"], weights_only=True)
    assert resumed["history"] == original["history"]
    assert resumed["updates"] == original["updates"]
    assert resumed["best_epoch"] == original["best_epoch"]
    for key, value in before["head"].items():
        torch.testing.assert_close(after["head"][key], value, rtol=0, atol=0)


def test_completed_resume_branch_publishes_recoverable_latest(tmp_path):
    from pathlib import Path
    from tests.downstream.segment.support.segment_head import _training_fixture, _FakeSource
    from otuformer.downstream.segment.inputs import load_supervision
    from otuformer.downstream.segment.head import fit_head

    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    settings = {"learning_rate": 0.01, "max_epochs": 1, "seed": 11, "save_every_epochs": 1}
    original = fit_head(_FakeSource(), train, val, out_dir=tmp_path / "source", settings=settings)
    branch = fit_head(_FakeSource(), train, val, out_dir=tmp_path / "branch", settings=settings,
                      resume=Path(original["latest"]))
    assert Path(branch["latest"]).is_file()
    assert Path(branch["history_csv"]).is_file()
    assert (tmp_path / "branch/run_marker.json").is_file()
    import torch
    numbered = torch.load(tmp_path / "branch/head_epoch_0001.pth", weights_only=True)
    latest = torch.load(branch["latest"], weights_only=True)
    assert numbered["epoch"] == latest["epoch"] == 1
    assert numbered["run_id"] == latest["run_id"]
    assert branch["history"] == original["history"]
    resumed = fit_head(_FakeSource(), train, val, out_dir=tmp_path / "branch",
                       settings={**settings, "max_epochs": 2}, resume=Path(branch["latest"]))
    assert len(resumed["history"]) == 2
    assert resumed["updates"] > branch["updates"]


def test_complete_publication_refuses_missing_or_failed_rows(tmp_path):
    import pytest
    from otuformer.downstream.segment.artifacts import MANIFEST, PredictionWriter, open_predictions
    from otuformer.downstream.segment.records import ImagePrediction

    writer = PredictionWriter(tmp_path, task="semantic", schema=ClassSchema.build(("A",), (7,)),
                              provenance={}, requested_keys=("a.jpg", "b.jpg"))
    def prediction(key):
        return ImagePrediction(key, np.zeros((2, 2), np.int32), np.ones((2, 2), bool), ())

    writer.add(prediction("a.jpg"))
    with pytest.raises(ValueError, match="b.jpg"):
        writer.finalize(status="complete")
    writer.add(prediction("b.jpg"))
    with pytest.raises(ValueError, match="b.jpg"):
        writer.finalize(status="complete", failures={"b.jpg": ("failed",)})
    assert not (tmp_path / MANIFEST).exists()
    manifest = writer.finalize(status="complete")
    product = open_predictions(tmp_path)
    assert [product.read(k).image_key for k in manifest["requested_keys"]] == ["a.jpg", "b.jpg"]


def test_resuming_early_stopped_snapshot_performs_no_updates(tmp_path, monkeypatch):
    from pathlib import Path
    from tests.downstream.segment.support.segment_head import _FakeSource, _training_fixture
    from otuformer.downstream.segment.head import fit_head
    from otuformer.downstream.segment.inputs import load_supervision

    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    settings = {"learning_rate": 0.01, "max_epochs": 5, "early_stopping_patience": 1}
    metrics = dict(foreground_miou=0.5, foreground_mdice=0.5, foreground_boundary_iou=0.5)
    monkeypatch.setattr("otuformer.downstream.segment.head._validate", lambda *a, **kw: metrics)
    run = fit_head(_FakeSource(), train, val, out_dir=tmp_path / "source", settings=settings)
    assert len(run["history"]) == 2
    for name in ("source", "branch"):
        resumed = fit_head(_FakeSource(), train, val, out_dir=tmp_path / name, settings=settings,
                           resume=Path(run["latest"]))
        assert resumed["updates"] == run["updates"]
        assert resumed["history"] == run["history"]
        assert Path(resumed["latest"]).is_file()
        assert (tmp_path / name / "head_epoch_0002.pth").is_file()


def test_crop_namespaces_depend_on_export_mode():
    import pytest
    from otuformer.downstream.segment.artifacts import validate_artifact_names

    keys = ["a.jpg", "a-megaregion-0001.jpg"]
    validate_artifact_names(keys)
    validate_artifact_names(keys, save_object_crops="separate")
    with pytest.raises(ValueError, match="collision"):
        validate_artifact_names(keys, save_object_crops="megacrops")
    for second in ["a-class1-0001.png/b.jpg", "a-candidate-0001.png/b.jpg"]:
        validate_artifact_names(["a.jpg", second])
        with pytest.raises(ValueError, match="collision"):
            validate_artifact_names(["a.jpg", second], save_object_crops="separate")


def test_known_batch_keys_are_not_rescanned_per_publication(tmp_path, monkeypatch):
    from otuformer.downstream.segment import artifacts
    from otuformer.downstream.segment.records import ImagePrediction
    original = artifacts.validate_artifact_names
    calls = []

    def record(keys, **kwargs):
        keys = tuple(keys)
        calls.append(keys)
        return original(keys, **kwargs)

    monkeypatch.setattr(artifacts, "validate_artifact_names", record)
    keys = tuple(f"image{i}.jpg" for i in range(10))
    writer = artifacts.PredictionWriter(tmp_path, task="semantic", schema=ClassSchema.build(("A",), (7,)),
                                       provenance={}, requested_keys=keys)
    for key in keys:
        writer.add(ImagePrediction(key, np.zeros((2,2), np.int32), np.ones((2,2), bool), ()))
    assert len(calls) == 1


def test_runtime_crop_collision_preflight_precedes_cleanup(tmp_path):
    from types import SimpleNamespace
    import pytest
    from otuformer.downstream.segment.runtime import _preflight_prediction

    marker = tmp_path / "keep.txt"
    marker.write_text("keep")
    inventory = SimpleNamespace(requested_keys=("a.jpg", "a-class1-0001.png/b.jpg"), rows=())
    with pytest.raises(ValueError, match="collision"):
        _preflight_prediction({"save_object_crops": "separate", "out_dir": tmp_path, "overwrite": True}, inventory, None)
    assert marker.read_text() == "keep"


def test_incomplete_report_lists_all_unsupported_and_missing_images(tmp_path):
    from dataclasses import replace
    import csv
    import json
    from tests.downstream.segment.support.segment_evaluation import _fixture, SCHEMA
    from otuformer.downstream.segment.artifacts import PredictionWriter, open_predictions
    from otuformer.downstream.segment.records import ImagePrediction
    from otuformer.downstream.segment.evaluation import evaluate_product

    truth = _fixture(tmp_path / "truth")
    truth = replace(truth, rows=tuple(replace(truth.rows[0], image_key=key) for key in ("a.png", "b.png", "c.png")))
    writer = PredictionWriter(tmp_path / "product", task="semantic", schema=SCHEMA, provenance={})
    for key in ("a.png", "b.png"):
        support = np.ones((8,8), bool)
        support[0,0] = False
        writer.add(ImagePrediction(key, np.zeros((8,8), np.int32), support, ()))
    writer.finalize(status="partial", failures={"c.png": ("failed",)})
    out = tmp_path / "eval"
    result = evaluate_product(open_predictions(tmp_path / "product"), truth, out_dir=out)
    assert result["status"] == "incomplete"
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["coverage"]) == {"a.png", "b.png", "c.png"}
    assert summary["coverage_incomplete_images"] == 2
    assert summary["covered_images"] == 0
    assert summary["missing"] == ["c.png"]
    with (out / "per_image.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["status"] for r in rows] == ["coverage_incomplete", "coverage_incomplete", "missing"]
    assert [r["missing_pixels"] for r in rows[:2]] == ["1", "1"]
    assert not (out / "metrics.csv").exists()


def test_full_request_coverage_counts_missing_prediction_pixels(tmp_path):
    from dataclasses import replace
    import csv
    import json
    from tests.downstream.segment.support.segment_evaluation import _fixture, SCHEMA
    from otuformer.downstream.segment.artifacts import PredictionWriter, open_predictions
    from otuformer.downstream.segment.records import ImagePrediction
    from otuformer.downstream.segment.evaluation import evaluate_product

    truth = _fixture(tmp_path / "truth")
    truth = replace(truth, rows=tuple(replace(truth.rows[0], image_key=key) for key in ("full.png", "gap.png", "missing.png")))
    writer = PredictionWriter(tmp_path / "product", task="semantic", schema=SCHEMA, provenance={})
    for key in ("full.png", "gap.png"):
        support = np.ones((8,8), bool)
        if key == "gap.png":
            support[0,0] = False
        writer.add(ImagePrediction(key, np.zeros((8,8), np.int32), support, ()))
    writer.finalize(status="partial", failures={"missing.png": ("failed",)})
    out = tmp_path / "eval"
    result = evaluate_product(open_predictions(tmp_path / "product"), truth, out_dir=out)
    assert result["missing_pixels"] == 65
    assert result["eligible_pixels"] == 192 and result["supported_pixels"] == 127
    summary = json.loads((out / "summary.json").read_text())
    assert summary["missing_pixels"] == 65 and summary["covered_images"] == 1
    assert summary["coverage_incomplete_images"] == 1
    with (out / "per_image.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["status"] for r in rows] == ["available", "coverage_incomplete", "missing"]
    assert [int(r["eligible_pixels"]) for r in rows] == [64,64,64]
    assert [int(r["missing_pixels"]) for r in rows] == [0,1,64]


def test_case_aliases_rejected_before_publication(tmp_path):
    import pytest
    from otuformer.downstream.segment.artifacts import validate_artifact_names, PredictionWriter
    from otuformer.downstream.segment.records import ImagePrediction

    for keys, mode in [(("Beetle.jpg", "beetle.png"), "none"),
                       (("Caf\u00e9.jpg", "Cafe\u0301.png"), "none"),
                       (("A.jpg", "a-class1-0001.PNG/b.jpg"), "separate"),
                       (("A.jpg", "a-MEGAREGION-0001.jpg"), "megacrops")]:
        with pytest.raises(ValueError, match="collision"):
            validate_artifact_names(keys, save_object_crops=mode)
    writer = PredictionWriter(tmp_path, task="semantic", schema=ClassSchema.build(("A",), (7,)), provenance={})
    labels = np.zeros((2,2), np.int32)
    writer.add(ImagePrediction("Beetle.jpg", labels, np.ones_like(labels, bool), ()))
    with pytest.raises(ValueError, match="collision"):
        writer.add(ImagePrediction("beetle.png", labels, np.ones_like(labels, bool), ()))


def test_dynamic_keys_join_manifest_and_complete_product_roundtrips(tmp_path):
    from otuformer.downstream.segment.artifacts import PredictionWriter, open_predictions
    from otuformer.downstream.segment.records import ImagePrediction

    writer = PredictionWriter(tmp_path, task="semantic", schema=ClassSchema.build(("A",), (7,)),
                              provenance={}, requested_keys=("a.jpg",))
    labels = np.zeros((2,2), np.int32)
    for key in ("a.jpg", "b.jpg"):
        writer.add(ImagePrediction(key, labels, np.ones_like(labels, bool), ()))
    manifest = writer.finalize(status="complete")
    assert manifest["requested_keys"] == ["a.jpg", "b.jpg"]
    product = open_predictions(tmp_path)
    assert product.keys == ("a.jpg", "b.jpg")
    for key in product.keys:
        np.testing.assert_array_equal(product.read(key).labels, labels)
