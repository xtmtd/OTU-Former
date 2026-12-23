"""Task 8 official COCO and diagnostic detection metric tests."""

from __future__ import annotations

import numpy as np
import pytest

from otuformer.downstream.detect.metrics import compute_detection_metrics
from otuformer.downstream.detect.records import (
    CategoryMap, DetectionPrediction, DetectionRow, DetectionSelection,
)


def make_truth(annotations_by_row, *, width=100, height=100, categories=None):
    categories = categories or CategoryMap(("Head", "Pronotum"), (7, 9))
    rows = []
    for index, annotations in enumerate(annotations_by_row, start=1):
        rows.append(DetectionRow(
            image_key=f"img{index}", image_ref=f"img{index}.jpg", path=None,
            width=width, height=height, image_sha256=str(index) * 64,
            image_snapshot=None, coco_image_id=index, annotations=tuple(annotations),
            identity={},
        ))
    return DetectionSelection(tuple(rows), categories, {"fold": "test"})


def ann(annotation_id, category_id, bbox, *, iscrowd=0, ignore=0):
    return {
        "id": annotation_id, "category_id": category_id, "bbox": list(bbox),
        "area": bbox[2] * bbox[3], "iscrowd": iscrowd, "ignore": ignore,
        "segmentation": [],
    }


def pred(key, boxes=None, scores=None, classes=None, order=None, clipped=None):
    count = 0 if boxes is None else len(boxes)
    if boxes is None:
        boxes = []
    if scores is None:
        scores = [1.0] * count
    if classes is None:
        classes = [0] * count
    if order is None:
        order = [(0, i, classes[i]) for i in range(count)]
    if clipped is None:
        clipped = [False] * count
    return DetectionPrediction(
        image_key=key,
        boxes_xywh=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        scores=np.asarray(scores, dtype=np.float32),
        class_indices=np.asarray(classes, dtype=np.int64),
        order=tuple(order),
        clipped=np.asarray(clipped, dtype=bool),
    )


def test_perfect_empty_and_missing_are_distinct():
    truth = make_truth([[ann(1, 7, (10, 10, 20, 20))]])
    perfect = compute_detection_metrics(
        (pred("img1", [[10, 10, 20, 20]], [1.0], [0]),),
        truth, settings={},
    )
    assert perfect["official"]["AP"] == pytest.approx(1.0)
    assert perfect["official"]["AP50"] == pytest.approx(1.0)
    # Zero detections with eligible truth is measured AP=0, not unavailable.
    zero = compute_detection_metrics((pred("img1"),), truth, settings={})
    assert zero["official"]["AP"] == pytest.approx(0.0)
    assert zero["per_class"][0]["ap"] == pytest.approx(0.0)
    assert zero["per_class"][0]["truth_count"] == 1
    # Truth-empty class/area groups are unavailable, never zero.
    empty_truth = make_truth([[]])
    empty = compute_detection_metrics((pred("img1"),), empty_truth, settings={})
    assert empty["official"]["AP"] is None
    assert empty["per_class"][0]["ap"] is None
    assert empty["per_class"][0]["truth_count"] == 0
    assert any("official.AP" in key for key in empty["unavailable"])
    # Missing requested image fails coverage (also caught from truth rows).
    two_truth = make_truth([[ann(1, 7, (10, 10, 20, 20))], []])
    with pytest.raises(ValueError, match="missing requested image"):
        compute_detection_metrics((pred("img1"),), two_truth, settings={})
    with pytest.raises(ValueError, match="ordered truth image keys"):
        compute_detection_metrics(
            (pred("img1"),), two_truth, settings={"requested_keys": ["img1"]}
        )


def test_confusion_wrong_class_and_ignore():
    truth = make_truth([
        [ann(1, 7, (10, 10, 20, 20)), ann(2, 9, (50, 50, 20, 20))],
        [ann(3, 7, (0, 0, 10, 10)), ann(4, 9, (70, 70, 20, 20))],
    ], categories=CategoryMap(("Head", "Pronotum"), (7, 9)))
    predictions = (
        # img1: correct Head, wrong-class (Pronotum GT predicted Head),
        # unmatched prediction, and prediction suppressed by ignore rectangle.
        pred("img1",
             boxes=[[10, 10, 20, 20], [50, 50, 20, 20], [80, 10, 5, 5], [1, 1, 5, 5]],
             scores=[0.9, 0.8, 0.7, 0.6],
             classes=[0, 0, 1, 0],
             order=[(0, 0, 0), (0, 1, 0), (0, 2, 1), (0, 3, 0)]),
        # img2: Head GT missed, Pronotum GT correct.
        pred("img2", boxes=[[70, 70, 20, 20]], scores=[0.9], classes=[1],
             order=[(0, 0, 1)]),
    )
    truth = make_truth([
        [ann(1, 7, (10, 10, 20, 20)), ann(2, 9, (50, 50, 20, 20)),
         ann(10, 9, (0, 0, 10, 10), iscrowd=1)],
        [ann(3, 7, (0, 0, 10, 10)), ann(4, 9, (70, 70, 20, 20))],
    ], categories=CategoryMap(("Head", "Pronotum"), (7, 9)))
    metrics = compute_detection_metrics(
        predictions, truth,
        settings={"score_threshold": 0.5, "iou_threshold": 0.5},
    )
    # Rows true (Head, Pronotum, background), columns pred (Head, Pronotum, background)
    assert metrics["confusion"]["labels"] == ["Head", "Pronotum", "background"]
    assert metrics["confusion"]["matrix"] == [
        [1, 0, 1],
        [1, 1, 0],
        [0, 1, 0],
    ]
    errors = {(item["image_key"], item["error"], item.get("annotation_id")): item for item in metrics["errors"]}
    assert ("img1", "wrong_class", 2) in errors
    assert errors[("img1", "wrong_class", 2)]["predicted_category_id"] == 7
    assert ("img1", "unmatched_prediction", "") in errors
    # Crowd-overlap detection is suppressed, not counted as FP/error.
    assert sum(1 for item in metrics["errors"] if item["image_key"] == "img1" and item["error"] == "unmatched_prediction") == 1
    assert metrics["operating"]["tp"] == 2
    assert metrics["operating"]["fp"] == 2
    assert metrics["operating"]["fn"] == 2


def test_count_and_threshold_sweep():
    truth = make_truth([[ann(1, 7, (10, 10, 20, 20)), ann(2, 7, (50, 50, 20, 20))], []])
    predictions = (
        pred("img1", [[10, 10, 20, 20]], [0.2], [0]),  # exact floor inclusive
        pred("img2", [[5, 5, 5, 5]], [0.9], [0]),
    )
    metrics = compute_detection_metrics(
        predictions, truth,
        settings={
            "score_threshold": 0.5, "persistence_floor": 0.2,
            "diagnostic_max_detections": 10, "prediction_cap": 100,
        },
    )
    # Counts are at operating threshold 0.5: img1 prediction 0 vs truth2, img2 1 vs truth0.
    image1, image2 = metrics["per_image"]
    assert image1["count_error"] == -2 and image1["absolute_count_error"] == 2
    assert image1["squared_count_error"] == 4 and image1["exact_count"] == 0
    assert image2["count_error"] == 1 and image2["empty_false_positives"] == 1
    assert metrics["counts"]["count_mae"] == pytest.approx(1.5)
    assert metrics["counts"]["count_rmse"] == pytest.approx(np.sqrt((4 + 1) / 2))
    assert metrics["counts"]["count_bias"] == pytest.approx(-0.5)
    assert metrics["counts"]["exact_count_accuracy"] == pytest.approx(0.0)
    sweep = metrics["threshold_metrics"]
    assert len(sweep) == 101 and sweep[0]["score_threshold"] == 0.0 and sweep[-1]["score_threshold"] == 1.0
    assert sweep[0]["available"] is False and sweep[0]["tp"] is None
    assert sweep[20]["available"] is True and sweep[19]["available"] is False
    assert sweep[20]["tp"] == 1  # inclusive 0.2 threshold
    assert sweep[20]["fp"] == 1


def test_coco_bbox_area_boundaries():
    truth = make_truth([
        [ann(1, 7, (10, 10, 30, 30))],  # bbox area 900 -> small
        [ann(2, 7, (10, 10, 40, 40))],  # area 1600 -> medium
        [ann(3, 7, (0, 0, 100, 100))],  # area 10000 -> large
    ])
    predictions = tuple(
        pred(f"img{i}", [box], [1.0], [0])
        for i, box in enumerate([(10, 10, 30, 30), (10, 10, 40, 40), (0, 0, 100, 100)], start=1)
    )
    metrics = compute_detection_metrics(predictions, truth, settings={})
    assert metrics["official"]["AP_small"] == pytest.approx(1.0)
    assert metrics["official"]["AP_medium"] == pytest.approx(1.0)
    assert metrics["official"]["AP_large"] == pytest.approx(1.0)
    # Segmentation/annotation area is not used for bbox area buckets.
    truth2 = make_truth([[{**ann(1, 7, (10, 10, 20, 20)), "area": 50000.0}]])
    p = pred("img1", [[10, 10, 20, 20]], [1.0], [0])
    m = compute_detection_metrics((p,), truth2, settings={})
    assert m["official"]["AP_small"] == pytest.approx(1.0)
    assert m["official"]["AP_large"] is None


def test_coco_crowd_ignore_and_maxdets():
    # Crowd GT suppresses overlapping unmatched detections; positive remains AP1.
    truth = make_truth([
        [ann(1, 7, (10, 10, 20, 20)),
         ann(2, 7, (50, 50, 30, 30), iscrowd=1)],
    ])
    preds = (pred("img1",
                  boxes=[[10, 10, 20, 20], [50, 50, 30, 30]],
                  scores=[0.95, 0.9], classes=[0, 0],
                  order=[(0, 0, 0), (0, 1, 0)]),)
    metrics = compute_detection_metrics(preds, truth, settings={})
    assert metrics["official"]["AP"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="ascending"):
        compute_detection_metrics(preds, truth, settings={"max_dets": [10, 1, 100]})
    with pytest.raises(ValueError, match="positive"):
        compute_detection_metrics(preds, truth, settings={"max_dets": [0, 10, 100]})
    with pytest.raises(ValueError, match="prediction cap"):
        compute_detection_metrics(preds, truth, settings={"max_dets": [1, 10, 100], "prediction_cap": 50})
    assert set(metrics["official"]) == {
        "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
        "AR_1", "AR_10", "AR_100", "AR_small", "AR_medium", "AR_large",
    }
    nonstandard = compute_detection_metrics(
        preds, truth, settings={"max_dets": [1, 10, 50], "prediction_cap": 50}
    )
    assert nonstandard["settings"]["official_nonstandard_max_dets"] is True
    assert nonstandard["settings"]["max_dets"] == (1, 10, 50)
    assert nonstandard["official"]["AP"] == pytest.approx(1.0)
    assert set(nonstandard["official"]) == {
        "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
        "AR_1", "AR_10", "AR_50", "AR_small", "AR_medium", "AR_large",
    }
    assert nonstandard["official"]["AR_1"] == pytest.approx(1.0)
    assert nonstandard["official"]["AR_10"] == pytest.approx(1.0)
    assert nonstandard["official"]["AR_50"] == pytest.approx(1.0)
    assert "AR_100" not in nonstandard["official"]
    custom_limits = compute_detection_metrics(
        preds, truth, settings={"max_dets": [5, 10, 50], "prediction_cap": 50}
    )
    assert set(custom_limits["official"]) == {
        "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
        "AR_5", "AR_10", "AR_50", "AR_small", "AR_medium", "AR_large",
    }


def test_diagnostic_f1_piecewise_available_zero_and_unavailable():
    truth = make_truth([[ann(1, 7, (10, 10, 20, 20))]])
    wrong = pred("img1", [[80, 80, 10, 10]], [0.9], [0], order=[(0, 0, 0)])
    failed = compute_detection_metrics(
        (wrong,), truth, settings={"score_threshold": 0.5, "persistence_floor": 0.2}
    )
    assert failed["operating"]["precision"] == 0.0
    assert failed["operating"]["recall"] == 0.0
    assert failed["operating"]["f1"] == 0.0
    assert failed["per_class"][0]["precision"] == 0.0
    assert failed["per_class"][0]["recall"] == 0.0
    assert failed["per_class"][0]["f1"] == 0.0
    assert failed["per_class"][1]["precision"] is None
    assert failed["per_class"][1]["recall"] is None
    assert failed["per_class"][1]["f1"] is None
    assert failed["threshold_metrics"][50]["f1"] == 0.0
    assert failed["threshold_metrics"][10]["f1"] is None  # below persistence floor
    perfect = pred("img1", [[10, 10, 20, 20]], [0.9], [0], order=[(0, 0, 0)])
    good = compute_detection_metrics(
        (perfect,), truth, settings={"score_threshold": 0.5, "persistence_floor": 0.2}
    )
    assert good["operating"]["precision"] == 1.0
    assert good["operating"]["recall"] == 1.0
    assert good["operating"]["f1"] == 1.0
    assert good["per_class"][0]["f1"] == 1.0
    assert good["threshold_metrics"][50]["f1"] == 1.0


def test_report_ap_matches_coco_tensors():
    truth = make_truth([
        [ann(1, 7, (10, 10, 20, 20))],
        [ann(2, 9, (20, 20, 30, 30))],
    ])
    preds = (
        pred("img1", [[10, 10, 20, 20]], [1.0], [0],
             order=[(0, 0, 0)]),
        pred("img2", [[20, 20, 30, 30]], [1.0], [1],
             order=[(0, 0, 1)]),
    )
    metrics = compute_detection_metrics(preds, truth, settings={})
    ap_values = [row["ap"] for row in metrics["per_class"]]
    ap50_values = [row["ap50"] for row in metrics["per_class"]]
    assert all(value == pytest.approx(1.0) for value in ap_values)
    assert metrics["official"]["AP"] == pytest.approx(np.mean(ap_values))
    assert metrics["official"]["AP50"] == pytest.approx(np.mean(ap50_values))
    # AP at IoU 0.50 matches AP50.
    first_iou = metrics["ap_by_iou"][0]
    assert first_iou["iou"] == pytest.approx(0.5)
    assert first_iou["ap"] == pytest.approx(metrics["official"]["AP50"])
    # PR rows contain class and macro over available classes.
    assert any(row["category"] == "macro" for row in metrics["pr_curve"])
    assert {row["category"] for row in metrics["pr_curve"]} >= {"Head", "Pronotum", "macro"}


def test_equal_iou_multiple_truth_boxes_uses_smallest_id():
    truth = make_truth([[
        ann(9, 7, (10, 10, 20, 20)),
        ann(3, 7, (10, 10, 20, 20)),
    ]])
    prediction = pred("img1", [[10, 10, 20, 20]], [1.0], [0], order=[(0, 0, 0)])
    metrics = compute_detection_metrics((prediction,), truth, settings={})
    assert metrics["official"]["AP"] == pytest.approx(0.505, abs=1e-3)
    unmatched = [
        row for row in metrics["errors"]
        if row["error"] == "unmatched_truth"
    ]
    assert [row["annotation_id"] for row in unmatched] == [9]
