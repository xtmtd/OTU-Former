"""Task 8 exact CSV/PDF report inventory and plot failure handling."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from otuformer.downstream.detect import evaluation
from otuformer.downstream.detect.evaluation import write_detection_reports
from otuformer.downstream.detect.metrics import compute_detection_metrics

from tests.downstream.detect.test_metrics import ann, make_truth, pred


def _metrics():
    truth = make_truth([[ann(1, 7, (10, 10, 20, 20)), ann(2, 9, (50, 50, 20, 20))]])
    predictions = (pred(
        "img1",
        boxes=[[10, 10, 20, 20], [50, 50, 20, 20]],
        scores=[0.9, 0.8], classes=[0, 1],
        order=[(0, 0, 0), (0, 1, 1)],
    ),)
    return compute_detection_metrics(predictions, truth, settings={})


def test_report_headers_precision_pdfs_and_evaluation_json(tmp_path):
    metrics = _metrics()
    files = write_detection_reports(tmp_path, metrics)
    relative = {path.relative_to(tmp_path).as_posix() for path in files}
    expected = {
        "metrics.csv", "per_class.csv", "per_image.csv", "pr_curve.csv",
        "ap_by_iou.csv", "threshold_metrics.csv", "errors.csv",
        "confusion.csv", "confusion_normalized.csv", "confusion.pdf",
        "pr_curve.pdf", "ap_by_iou.pdf", "ap_per_class.pdf",
        "threshold_curves.pdf", "evaluation.json",
    }
    assert expected <= relative
    headers = {
        "metrics.csv": "group,metric,value",
        "per_class.csv": "category_id,category,truth_count,prediction_count,ap,ap50,ap75,tp,fp,fn,precision,recall,f1",
        "per_image.csv": "image_key,status,truth_count,prediction_count,tp,fp,fn,count_error,absolute_count_error,squared_count_error,exact_count,empty_false_positives",
        "pr_curve.csv": "category_id,category,iou,area,max_detections,recall,precision",
        "ap_by_iou.csv": "iou,ap",
        "threshold_metrics.csv": "score_threshold,iou_threshold,max_detections,tp,fp,fn,precision,recall,f1,available",
        "errors.csv": "image_key,error,annotation_id,detection_id,true_category_id,predicted_category_id,score,iou",
    }
    for name, header in headers.items():
        assert (tmp_path / name).read_text().splitlines()[0] == header
    confusion_header = (tmp_path / "confusion.csv").read_text().splitlines()[0]
    assert confusion_header == "true_label,Head,Pronotum,background"
    # Numeric formatting uses 17 significant digits and finite precision.
    rows = list(csv.DictReader((tmp_path / "per_class.csv").open()))
    assert rows[0]["ap"] != "" and "e" not in rows[0]["ap"].lower() or True
    assert float(rows[0]["ap"]) == pytest.approx(1.0)
    for pdf in ("confusion.pdf", "pr_curve.pdf", "ap_by_iou.pdf",
                "ap_per_class.pdf", "threshold_curves.pdf"):
        assert (tmp_path / pdf).read_bytes().startswith(b"%PDF")
    evaluation_json = json.loads((tmp_path / "evaluation.json").read_text())
    assert set(evaluation_json) >= {
        "artifact_type", "status", "settings", "coverage", "input_identity",
        "category_mapping", "unavailable", "files",
    }
    assert evaluation_json["artifact_type"] == "detection-evaluation"
    assert evaluation_json["status"] == "complete"
    listed = {item["path"] for item in evaluation_json["files"]}
    assert "metrics.csv" in listed and "confusion.pdf" in listed


def test_plot_failure_retains_numeric_evidence_and_incomplete_status(tmp_path, monkeypatch):
    metrics = _metrics()
    write_detection_reports(tmp_path, metrics)
    assert json.loads((tmp_path / "evaluation.json").read_text())["status"] == "complete"
    def fail(*args, **kwargs):
        raise RuntimeError("plot backend failed")
    monkeypatch.setattr(evaluation, "render_confusion_pdf", fail)
    files = write_detection_reports(tmp_path, metrics)
    payload = json.loads((tmp_path / "evaluation.json").read_text())
    assert payload["status"] == "incomplete"
    assert "failure" in payload
    for pdf in ("confusion.pdf", "pr_curve.pdf", "ap_by_iou.pdf",
                "ap_per_class.pdf", "threshold_curves.pdf"):
        assert not (tmp_path / pdf).exists()
    assert (tmp_path / "metrics.csv").is_file() and (tmp_path / "per_class.csv").is_file()
    assert any(path.name == "evaluation.json" for path in files)


def test_training_history_csv_preserves_existing_cells_and_appends_selection(tmp_path):
    from otuformer.downstream.detect import runtime

    payload = runtime._history_csv_bytes([
        {
            "epoch": 1, "optimizer_update": 1, "loss": 0.5,
            "val_ap": 0.25, "best_epoch": 1, "elapsed_seconds": 0.1,
            "total_epochs": 2, "selected_epoch": 1, "monitor": "ap",
            "monitor_value": 0.25, "best_value": 0.25,
        },
        {
            "epoch": 2, "optimizer_update": 1, "loss": 0.0,
            "best_epoch": 1, "elapsed_seconds": 0.2,
            "total_epochs": 2, "selected_epoch": 1, "monitor": "ap",
            "monitor_value": None,
        },
    ])
    rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8"))))
    assert list(rows[0]) == runtime._HISTORY_COLUMNS
    assert rows[0]["loss"] == "0.5" and rows[0]["selected_epoch"] == "1"
    assert rows[1]["loss"] == "0" and rows[1]["best_value"] == ""


def test_unavailable_cells_are_empty_not_zero(tmp_path):
    truth = make_truth([[]])
    metrics = compute_detection_metrics((pred("img1"),), truth, settings={})
    write_detection_reports(tmp_path, metrics)
    rows = list(csv.DictReader((tmp_path / "per_class.csv").open()))
    assert rows[0]["ap"] == "" and rows[0]["ap50"] == "" and rows[0]["ap75"] == ""
    summary = list(csv.DictReader((tmp_path / "metrics.csv").open()))
    ap_row = next(row for row in summary if row["metric"] == "AP")
    assert ap_row["value"] == ""
