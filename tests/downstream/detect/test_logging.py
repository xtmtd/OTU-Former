"""Task 10 detection logging, history tables and offline-evaluate isolation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from otuformer.downstream.detect.recovery import open_detection_predictions

from tests.downstream.detect.cli_helpers import (
    dataset, evaluate_args, invoke, predict_args, train_args,
)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("detect-logging")
    data = dataset(root)
    fit = root / "fit"
    result = invoke(train_args(data, fit, extra=["--max-epochs", "1"]))
    assert result.exit_code == 0, result.output
    product = root / "pred"
    result = invoke(predict_args(data, fit / "head.pth", product, extra=[
        "--save-overlay", "color", "--output-bbox-format", "xyxy",
    ]))
    assert result.exit_code == 0, result.output
    return data, fit, product


def test_train_logs_csv_history_and_curves(trained):
    _data, fit, _product = trained
    marker = json.loads((fit / "training_pair.json").read_text())
    assert marker["status"] == "complete"
    assert (fit / "head.pth").is_file() and (fit / "head_latest.pth").is_file()
    assert (fit / "head_epoch_0001.pth").is_file()
    assert not (fit / "history.json").exists()
    csv_path = fit / "logs" / "epoch_metrics.detect.csv"
    header = csv_path.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header == [
        "epoch", "optimizer_update", "loss", "vfl", "l1", "giou",
        "proposal_loss", "one_to_one_loss", "one_to_many_loss",
        "auxiliary_loss", "denoising_loss", "val_ap", "val_ap50",
        "head_lr", "backbone_lr", "best_epoch", "elapsed_seconds",
        "total_epochs", "selected_epoch", "monitor", "monitor_value",
        "best_value",
    ]
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert len(rows) == 1
    assert float(rows[0]["loss"]) > 0
    assert rows[0]["backbone_lr"] == ""
    curves = fit / "logs" / "training_curves_detect.pdf"
    assert curves.read_bytes().startswith(b"%PDF")
    log = (fit / "logs" / "downstream-detect-train.log").read_text(encoding="utf-8")
    for token in (
        "Command: otuformer downstream detect train",
        "Requested settings:", "Effective settings:",
        "Resolved device: cpu", "[Stage] execution started",
        "[Info] Detect train: started", "[Info] Detect train: epoch_complete",
        "[Info] Detect train: selected_best", "[Info] Detect train: finished status=completed",
        "[Stage] completed", "[Saved]",
    ):
        assert token in log
    assert "[Error]" not in log
    assert "Training history:" not in log
    assert log.count("[Info] Detect train: selected_best") == 1
    assert "\r" not in log and "\x1b" not in log


def test_predict_logs_summary_and_products(trained):
    _data, _fit, product = trained
    loaded = open_detection_predictions(product)
    assert loaded["manifest"]["status"] == "complete"
    assert loaded["manifest"]["request"]["output_bbox_format"] == "xyxy"
    assert loaded["manifest"]["request"]["scale_count"] == 1
    assert list(loaded["predictions"]) == ["c.png", "e.png"]
    header = (product / "detections.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == "image_key,detection_id,category_id,category,score,bbox_x,bbox_y,bbox_width,bbox_height,clipped"
    overlay = list((product / "overlay").glob("*.png"))
    assert sorted(path.name for path in overlay) == ["c.png", "e.png"]
    log = (product / "logs" / "downstream-detect-predict.log").read_text(encoding="utf-8")
    assert "Resolved device: cpu" in log
    assert "[Summary] requested=2 success=2 empty=" in log
    assert "[Saved]" in log and "[Stage] completed" in log
    assert "\r" not in log and "\x1b" not in log


def test_offline_evaluate_has_no_encoder_or_device(monkeypatch, tmp_path, trained):
    _data, _fit, product = trained
    data = _data
    import otuformer.downstream.detect.features as features
    import otuformer.downstream.detect.model as model
    import otuformer.vision.spatial_source as spatial_source

    def forbidden(*args, **kwargs):
        raise AssertionError("offline evaluation must not construct an encoder/model")

    monkeypatch.setattr(spatial_source, "prepare_spatial_source", forbidden)
    monkeypatch.setattr(model, "build_detector", forbidden)
    monkeypatch.setattr(features, "prepare_detection_features", forbidden)
    out_dir = tmp_path / "eval"
    result = invoke(evaluate_args(data, product, out_dir))
    assert result.exit_code == 0, result.output
    evaluation = json.loads((out_dir / "evaluation.json").read_text())
    assert evaluation["status"] == "complete"
    for name in (
        "metrics.csv", "per_class.csv", "per_image.csv", "pr_curve.csv",
        "ap_by_iou.csv", "threshold_metrics.csv", "errors.csv",
        "confusion.csv", "confusion_normalized.csv", "confusion.pdf",
        "pr_curve.pdf", "ap_by_iou.pdf", "ap_per_class.pdf",
        "threshold_curves.pdf",
    ):
        assert (out_dir / name).is_file(), name
    log = (out_dir / "logs" / "downstream-detect-evaluate.log").read_text(encoding="utf-8")
    assert "downstream detect evaluate" in log
    assert "[Metrics] Detect evaluate: AP=" in log
    assert "[Stage] completed" in log
    assert "device" not in log
    assert "checkpoint" not in log
    assert "\r" not in log and "\x1b" not in log


def test_predict_resume_reuses_healthy_numeric_without_inference(monkeypatch, trained):
    data, fit, product = trained
    import otuformer.downstream.detect.features as features
    import otuformer.downstream.detect.prediction as prediction
    import otuformer.downstream.detect as detect_pkg

    def forbidden(*args, **kwargs):
        raise AssertionError("healthy numeric resume must not run inference")

    monkeypatch.setattr(prediction, "predict_detection", forbidden)
    monkeypatch.setattr(prediction, "predict_detection_batch", forbidden)
    monkeypatch.setattr(prediction, "iter_predict_detection_batch", forbidden)
    monkeypatch.setattr(features, "prepare_detection_features", forbidden)
    args = predict_args(data, fit / "head.pth", product, extra=[
        "--save-overlay", "color", "--output-bbox-format", "xyxy", "--resume",
    ])
    result = invoke(args)
    assert result.exit_code == 0, result.output
    log = (product / "logs" / "downstream-detect-predict.log").read_text(encoding="utf-8")
    assert "[Resume]" in log
    assert "[Error]" not in log
    loaded = open_detection_predictions(product)
    assert loaded["manifest"]["status"] == "complete"


def test_explicit_predict_num_workers_reaches_feature_preparation(monkeypatch, trained, tmp_path):
    data, fit, _product = trained
    import otuformer.downstream.detect.features as features

    seen = []
    original = features.prepare_detection_features

    def spy(*args, **kwargs):
        seen.append(kwargs.get("num_workers"))
        return original(*args, **kwargs)

    monkeypatch.setattr(features, "prepare_detection_features", spy)
    out = tmp_path / "workers"
    result = invoke(predict_args(
        data, fit / "head.pth", out, extra=["--num-workers", "2"],
    ))
    assert result.exit_code == 0, result.output
    assert seen and all(value == 2 for value in seen)


def test_predict_exports_full_coco_and_source_named_inspection_files(trained, tmp_path):
    data, fit, _product = trained
    product = tmp_path / "exports"
    result = invoke(predict_args(data, fit / "head.pth", product, extra=[
        "--save-overlay", "color-fill",
        "--save-object-crops", "separate",
        "--save-masked-image", "binary",
    ]))
    assert result.exit_code == 0, result.output
    loaded = open_detection_predictions(product)
    assert loaded["manifest"]["status"] == "complete"
    listed = {entry["path"] for entry in loaded["manifest"]["files"]}
    assert "coco_instances.json" in listed
    document = json.loads((product / "coco_instances.json").read_text())
    assert set(document) == {"info", "images", "annotations", "categories"}
    assert [image["file_name"] for image in document["images"]] == ["c.png", "e.png"]
    assert (product / "overlay" / "c.png").is_file()
    assert (product / "masked" / "c.png").is_file()
    crops = sorted((product / "crops").glob("*/*.png"))
    assert crops and any(path.parent.name.startswith("0001-c") for path in crops)
    assert all("-Head.png" in path.name or "-Pronotum.png" in path.name for path in crops)
    log = (product / "logs" / "downstream-detect-predict.log").read_text(encoding="utf-8")
    assert "[Saved]" in log
    assert "coco_instances.json" in log
    assert "predictions/" not in log.split("[Saved]", 1)[1]


def test_train_curve_generated_once_after_completed_fit(tmp_path, monkeypatch):
    from otuformer.downstream.detect import runtime

    data = dataset(tmp_path / "data")
    fit = tmp_path / "fit"
    calls = []
    original = runtime._training_curves

    def spy(path, history):
        rows = list(csv.DictReader((fit / "logs" / "epoch_metrics.detect.csv").open()))
        calls.append((len(rows), path.exists()))
        return original(path, history)

    monkeypatch.setattr(runtime, "_training_curves", spy)
    result = invoke(train_args(data, fit, extra=["--max-epochs", "2"]))
    assert result.exit_code == 0, result.output
    assert calls == [(2, False)]
    assert (fit / "logs" / "training_curves_detect.pdf").read_bytes().startswith(b"%PDF")


def test_train_curve_failure_keeps_pair_and_resume_regenerates(tmp_path, monkeypatch):
    from otuformer.downstream.detect import runtime

    data = dataset(tmp_path / "data")
    fit = tmp_path / "fit"
    original = runtime._training_curves

    def fail(path, history):
        raise RuntimeError("injected curve failure")

    monkeypatch.setattr(runtime, "_training_curves", fail)
    result = invoke(train_args(data, fit, extra=["--max-epochs", "1"]))
    assert result.exit_code == 2
    assert json.loads((fit / "training_pair.json").read_text())["status"] == "complete"
    assert len((fit / "logs" / "epoch_metrics.detect.csv").read_text().splitlines()) == 2
    assert not (fit / "logs" / "training_curves_detect.pdf").exists()
    log = (fit / "logs" / "downstream-detect-train.log").read_text(encoding="utf-8")
    assert "training curve plotting failed; numeric epoch CSV retained" in log
    assert "[Stage] completed" not in log
    monkeypatch.setattr(runtime, "_training_curves", original)
    result = invoke(train_args(data, fit, extra=["--max-epochs", "1"]) + [
        "--resume", str(fit / "head_latest.pth"),
    ])
    assert result.exit_code == 0, result.output
    assert (fit / "logs" / "training_curves_detect.pdf").read_bytes().startswith(b"%PDF")


def test_predict_runtime_uses_batched_prediction_with_configured_batch_size(
    monkeypatch, trained, tmp_path,
):
    data, fit, _product = trained
    import otuformer.downstream.detect.prediction as prediction

    calls = []
    original = prediction.iter_predict_detection_batch

    def spy(model, source, rows, *, settings):
        calls.append(([row.image_key for row in rows], settings["batch_size"]))
        return original(model, source, rows, settings=settings)

    monkeypatch.setattr(prediction, "iter_predict_detection_batch", spy)
    out = tmp_path / "batched"
    result = invoke(predict_args(
        data, fit / "head.pth", out,
        extra=["--batch-size", "2", "--num-workers", "0"],
    ))
    assert result.exit_code == 0, result.output
    assert calls and calls[0][0] == ["c.png", "e.png"]
    assert calls[0][1] == 2
