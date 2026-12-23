"""Task 8 product evaluation and encoder-free offline path tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from otuformer.downstream.detect.artifacts import DetectionProductWriter
from otuformer.downstream.detect.evaluation import evaluate_detection_product
from otuformer.downstream.detect.metrics import compute_detection_metrics
from otuformer.downstream.detect.records import (
    CategoryMap, DetectionPrediction, DetectionRow, DetectionSelection,
)
from otuformer.downstream.detect.recovery import open_detection_predictions

from tests.downstream.detect.test_metrics import ann, make_truth, pred


def _truth_for_rows(rows):
    annotations = tuple(
        {"id": i + 1, "category_id": 7, "bbox": [10.0, 10.0, 20.0, 20.0],
         "iscrowd": 0, "ignore": 0, "segmentation": []}
        for i in range(len(rows))
    )
    categories = CategoryMap(("Head",), (7,))
    return DetectionSelection(tuple(rows), categories, {"fold": "test"})


def _rows():
    return (
        DetectionRow(
            image_key="img1", image_ref="img1.jpg", path=None, width=100, height=100,
            image_sha256="1" * 64, image_snapshot=None, coco_image_id=11,
            annotations=(ann(1, 7, (10, 10, 20, 20)),), identity={},
        ),
    )


def test_product_evaluator_uses_injected_reader(tmp_path):
    rows = _rows()
    truth = _truth_for_rows(rows)
    product = tmp_path / "product"
    writer = DetectionProductWriter(
        product,
        binding={"requested_keys": ["img1"]},
        rows=rows,
        categories=CategoryMap(("Head",), (7,)),
        request={"min_score": 0.001, "max_detections": 100, "scale_count": 1,
                 "query_capacity": 10},
        model_sha256="a" * 64,
    )
    hit = pred("img1", [[10, 10, 20, 20]], [1.0], [0], order=[(0, 0, 0)])
    writer.write_numeric(hit)
    writer.finalize("complete", [])
    calls = []
    def injected(root):
        calls.append(Path(root))
        return {
            "manifest": {
                "categories": truth.categories.to_json(),
                "model_identity": {"model_sha256": "a" * 64},
                "request": {"min_score": 0.001, "max_detections": 100},
                "requested_keys": ["img1"],
                "status": "complete",
            },
            "predictions": {"img1": hit},
        }
    out_dir = tmp_path / "eval"
    result = evaluate_detection_product(
        product, truth, out_dir=out_dir,
        settings={"max_dets": [1, 10, 100], "prediction_cap": 100},
        product_reader=injected,
    )
    assert calls == [product]
    assert result.metrics["official"]["AP"] == pytest.approx(1.0)
    assert result.metrics["status"] == "complete"
    evaluation = json.loads((out_dir / "evaluation.json").read_text())
    assert set(evaluation) >= {
        "artifact_type", "status", "settings", "coverage",
        "input_identity", "category_mapping", "unavailable", "files",
    }
    assert evaluation["artifact_type"] == "detection-evaluation"
    assert all((out_dir / item["path"]).is_file() for item in evaluation["files"])

    # The real Task 9 product reader is also accepted unchanged.
    out2 = tmp_path / "eval-real"
    result2 = evaluate_detection_product(
        product, truth, out_dir=out2,
        settings={"max_dets": [1, 10, 100], "prediction_cap": 100},
        product_reader=open_detection_predictions,
    )
    assert result2.metrics["official"]["AP"] == pytest.approx(1.0)


def test_evaluate_is_encoder_free(tmp_path, monkeypatch):
    import otuformer.downstream.detect.model as model_module
    def fail(*args, **kwargs):
        raise AssertionError("offline evaluation must not construct an encoder")
    monkeypatch.setattr(model_module, "build_detector", fail)
    truth = make_truth([[ann(1, 7, (10, 10, 20, 20))]])
    hit = pred("img1", [[10, 10, 20, 20]], [1.0], [0])
    def reader(root):
        return {
            "manifest": {
                "categories": truth.categories.to_json(),
                "model_identity": {"semantic_sha256": "b" * 64},
                "request": {"min_score": 0.0, "max_detections": 100},
                "requested_keys": ["img1"], "status": "complete",
            },
            "predictions": {"img1": hit},
        }
    result = evaluate_detection_product(
        tmp_path / "product", truth, out_dir=tmp_path / "eval",
        settings={"max_dets": [1, 10, 100], "prediction_cap": 100},
        product_reader=reader,
    )
    assert result.metrics["official"]["AP"] == pytest.approx(1.0)
    assert result.metrics["status"] == "complete"
