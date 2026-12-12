"""Selection keeps the trained schema and all negative truth pixels."""
from dataclasses import replace
import csv
import json

import numpy as np
import pytest

from otuformer.downstream.segment.records import ClassSchema, ImagePrediction
from otuformer.downstream.segment.regions import extract_regions
from otuformer.downstream.segment.artifacts import PredictionWriter, open_predictions
from otuformer.downstream.segment.evaluation import evaluate_product
from tests.downstream.segment.support.segment_evaluation import _fixture

SCHEMA = ClassSchema.build(("A", "B", "C"), (7, 8, 9))


def test_category_resolution_and_prediction_filter_preserve_ids():
    from otuformer.downstream.segment.prediction import select_prediction_categories
    from otuformer.downstream.segment.records import category_ids

    assert category_ids(SCHEMA, ("C", "A", "A")) == (1, 3)
    with pytest.raises(ValueError, match="unknown"):
        category_ids(SCHEMA, ("missing",))
    labels = np.array([[1, 2, 3, 0]], np.int32)
    support = np.ones_like(labels, bool)
    pred = ImagePrediction("a.png", labels, support, extract_regions(labels, support))
    filtered = select_prediction_categories(pred, SCHEMA, ("C", "A"))
    np.testing.assert_array_equal(filtered.labels, [[1, 0, 3, 0]])
    np.testing.assert_array_equal(pred.labels, [[1, 2, 3, 0]])
    assert filtered.support is support
    assert [obj.class_id for obj in filtered.objects] == [1, 3]
    assert filtered.diagnostics["retained_categories"] == ["A", "C"]


@pytest.mark.parametrize("filtered", [False, True])
def test_selected_evaluation_keeps_cross_class_errors(tmp_path, filtered):
    truth = _fixture(tmp_path / "truth")
    row = truth.rows[0]
    annotations = (
        {**row.annotations[0], "category_id": 7, "segmentation": [[0,0,2,0,2,8,0,8]], "bbox": [0,0,2,8], "area": 16},
        {**row.annotations[0], "id": 2, "category_id": 8, "segmentation": [[2,0,4,0,4,8,2,8]], "bbox": [2,0,2,8], "area": 16},
        {**row.annotations[0], "id": 3, "category_id": 9, "segmentation": [[4,0,6,0,6,8,4,8]], "bbox": [4,0,2,8], "area": 16},
    )
    truth = replace(truth, schema=SCHEMA, rows=(replace(row, annotations=annotations),))
    labels = np.zeros((8, 8), np.int32)
    labels[:, 0] = 1  # A correct: 8
    labels[:, 1] = 2  # A -> B: FN=8 (do not ignore)
    labels[:, 2] = 1  # B -> A: FP=8 (do not ignore)
    labels[:, 3] = 2
    labels[:, 4:6] = 3
    support = np.ones_like(labels, bool)
    prediction = ImagePrediction("a.png", labels, support, extract_regions(labels, support))
    if filtered:
        from otuformer.downstream.segment.prediction import select_prediction_categories
        prediction = select_prediction_categories(prediction, SCHEMA, ("A",))
    writer = PredictionWriter(tmp_path / "product", task="semantic", schema=SCHEMA,
                              provenance={"retained_categories": ["A"]} if filtered else {})
    writer.add(prediction)
    writer.finalize(status="complete")
    product = open_predictions(tmp_path / "product")
    out = tmp_path / "eval"
    result = evaluate_product(product, truth, out_dir=out, categories=("A",))
    assert result["metrics"]["foreground_miou"] == pytest.approx(1/3)
    image = result["per_image"][0]
    assert image["false_negative"] == 8 and image["false_positive"] == 8
    assert image["truth_foreground"] == image["prediction_foreground"] == 16
    with (out / "per_class.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["class_name"] for row in rows] == ["background", "A"]
    assert float(rows[1]["iou"]) == pytest.approx(1/3)
    assert product.schema.names == ("A", "B", "C")
    assert json.loads((out / "run_provenance.json").read_text())["report_categories"] == ["A"]
    assert (out / "confusion_matrix.csv").read_text().splitlines()[0].endswith("background,A,B,C")
    with (out / "per_object_coverage.csv").open() as stream:
        coverage_rows = list(csv.DictReader(stream))
    assert {r["class_id"] for r in coverage_rows} == {"1"}
    assert float(coverage_rows[0]["coverage"]) == 0.5
    all_result = evaluate_product(product, truth, out_dir=tmp_path / "eval-all")
    reordered = evaluate_product(product, truth, out_dir=tmp_path / "eval-explicit-all", categories=("C", "A", "B", "A"))
    assert all_result["metrics"] == reordered["metrics"]
    assert all_result["per_class"] == reordered["per_class"]
    with (out / "per_image_boundaries.csv").open() as stream:
        assert {r["class_id"] for r in csv.DictReader(stream)} == {"1"}
    coco = json.loads((out / "run_provenance.json").read_text())["coco"]
    assert coco["report_categories"] == ["A"]


def test_runtime_category_preflight_and_cli_forwarding(tmp_path, monkeypatch):
    from otuformer.downstream.segment.runtime import run_train, run_predict, run_evaluate
    from tests.downstream.segment.support.segment_runtime import _train_request
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from typer.testing import CliRunner
    from otuformer.cli import downstream_segment as cli

    cache, coco, train, val = _cache_and_truth(tmp_path)
    run_train(_train_request(tmp_path, cache, coco, train, val))
    request = {"out_dir": tmp_path / "pred", "head": tmp_path / "fit/head.pth", "spatial_input": cache,
               "categories": ("Head",), "cpus": 1, "refine_boundaries": "none"}
    run_predict(request)
    product = open_predictions(tmp_path / "pred")
    assert product.schema.names == ("Head",)
    assert product.manifest["provenance"]["retained_categories"] == ["Head"]
    sentinel = tmp_path / "pred/keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(ValueError, match="unknown"):
        run_predict({**request, "overwrite": True, "categories": ("bad",)})
    assert sentinel.read_text() == "keep"
    eval_request = {"out_dir": tmp_path / "eval", "predictions": tmp_path / "pred", "truth_data": val,
                    "coco_instances": coco, "annotations_complete": True, "categories": ("Head",), "cpus": 1}
    assert run_evaluate(eval_request).status == "complete"
    marker = tmp_path / "eval/keep.txt"
    marker.write_text("keep")
    with pytest.raises(ValueError, match="unknown"):
        run_evaluate({**eval_request, "overwrite": True, "categories": ("bad",)})
    assert marker.read_text() == "keep"
    captured = []
    monkeypatch.setattr(cli, "_run", lambda operation, request, ctx, **kw: captured.append(request))
    result = CliRunner().invoke(cli.app, ["semantic", "predict", "--head", "head.pth", "--spatial-input", "cache",
                                          "--out-dir", str(tmp_path / "cli"), "--categories", "A", "--categories", "C"])
    assert result.exit_code == 0, result.output
    assert captured[0]["categories"] == ("A", "C")
