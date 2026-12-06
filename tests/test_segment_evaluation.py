"""Offline evaluation: coverage gate, pixel/boundary metrics and COCO AP."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from otuformer.downstream.segment.artifacts import PredictionWriter, open_predictions
from otuformer.downstream.segment.evaluation import (
    boundary_statistics,
    evaluate_product,
)
from otuformer.downstream.segment.inputs import load_supervision
from otuformer.downstream.segment.records import ClassSchema, ImagePrediction, MaskObject

from segment_fixtures import (
    annotation,
    coco_source,
    image_entry,
    polygon,
    write_csv,
    write_image,
    write_json,
    write_void,
)

SCHEMA = ClassSchema.build(("Head",), (7,))


def _fixture(tmp_path, *, annotation_id=1, size=(8, 8), void=False):
    root = tmp_path / "images"
    write_image(root / "a.png", size=size)
    coco = write_json(
        tmp_path / "coco.json",
        coco_source(
            [image_entry(1, "a.png", *size)],
            [
                annotation(
                    annotation_id,
                    1,
                    7,
                    [polygon(0, 0, 4, 8)],
                    bbox=(0, 0, 4, 8),
                    area=32.0,
                )
            ],
        ),
    )
    rows = [["a.png", "", "complete", "false"]]
    header = ["image", "void_mask", "annotation_status", "confirmed_empty"]
    if void:
        write_void(tmp_path / "void" / "a.png", size[0], size[1], (0, 0, 3, 3))
        rows = [["a.png", "void/a.png", "complete", "false"]]
    else:
        rows = [["a.png", "", "complete", "false"]]
    selection = write_csv(tmp_path / "truth.csv", header, rows)
    return load_supervision(
        selection, coco_instances=coco, image_root=root, categories=("Head",)
    )


def _mask_object(mask: np.ndarray) -> MaskObject:
    from pycocotools import mask as mask_utils

    packed = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rows, cols = np.nonzero(mask)
    return MaskObject(
        object_id="class1-0001",
        class_id=1,
        mask_rle={
            "size": [int(mask.shape[0]), int(mask.shape[1])],
            "counts": packed["counts"].decode("ascii"),
        },
        bbox_xywh=(
            int(cols.min()),
            int(rows.min()),
            int(cols.max() - cols.min() + 1),
            int(rows.max() - rows.min() + 1),
        ),
        area=int(mask.sum()),
        score=1.0,
        score_basis="mean-class-probability",
    )


def _product(tmp_path, labels, support=None, *, schema=SCHEMA, objects=()):
    if not objects and np.any(labels > 0):
        objects = (_mask_object(labels > 0),)
    writer = PredictionWriter(
        tmp_path / "predictions",
        task="semantic",
        schema=schema,
        provenance={"connectivity": 8},
        requested_keys=["a.png"],
    )
    writer.add(
        ImagePrediction(
            image_key="a.png",
            labels=labels,
            support=np.ones_like(labels, dtype=bool) if support is None else support,
            objects=tuple(objects),
        )
    )
    writer.finalize(status="complete")
    return open_predictions(tmp_path / "predictions")


def test_boundary_protocol_reference():
    truth = np.zeros((5, 5), dtype=np.int32)
    truth[0, 0] = 1
    eligible = np.ones((5, 5), dtype=bool)
    stats = boundary_statistics(
        truth, truth.copy(), eligible, class_count=2, tolerance=1
    )
    assert stats[1]["truth"] == 1
    assert stats[1]["predicted"] == 1
    assert stats[1]["truth_hits"] == 1
    assert stats[1]["predicted_hits"] == 1
    # Diagonal contact is not an axial neighbour.
    diagonal = np.zeros((2, 2), dtype=np.int32)
    diagonal[0, 0] = 1
    diagonal[1, 1] = 1
    stats = boundary_statistics(
        diagonal, diagonal.copy(), np.ones((2, 2), dtype=bool), class_count=2, tolerance=1
    )
    assert stats[1]["truth"] == 2


def test_perfect_prediction_scores_one_and_writes_reports(tmp_path):
    pytest.importorskip("pycocotools")
    truth = _fixture(tmp_path)
    labels = np.zeros((8, 8), dtype=np.int32)
    labels[:, :4] = 1
    product = _product(tmp_path, labels, objects=[_mask_object(labels == 1)])
    result = evaluate_product(product, truth, out_dir=tmp_path / "evaluation")
    assert result["status"] == "complete"
    assert result["metrics"]["foreground_miou"] == 1.0
    assert result["metrics"]["foreground_mdice"] == 1.0
    assert result["per_image"][0]["region_count"] == 1
    per_class = {row["class_id"]: row for row in result["per_class"]}
    assert per_class[1]["boundary_f1"] == 1.0
    for name in (
        "metrics.csv",
        "per_class.csv",
        "per_image.csv",
        "per_object_coverage.csv",
        "confusion_matrix.csv",
        "confusion_matrix_normalized.csv",
        "confusion.pdf",
        "summary.json",
        "coco_metrics.csv",
    ):
        assert (tmp_path / "evaluation" / name).is_file(), name
    coverage = result["per_image"][0]
    assert coverage["prediction_foreground"] == 32


def test_per_object_coverage_is_per_instance_not_pooled(tmp_path):
    pytest.importorskip("pycocotools")
    root = tmp_path / "images"
    write_image(root / "a.png", size=(12, 6))
    coco = write_json(
        tmp_path / "coco.json",
        coco_source(
            [image_entry(1, "a.png", 12, 6)],
            [
                annotation(1, 1, 7, [polygon(0, 0, 4, 6)], bbox=(0, 0, 4, 6), area=24.0),
                annotation(2, 1, 7, [polygon(8, 0, 12, 6)], bbox=(8, 0, 4, 6), area=24.0),
            ],
        ),
    )
    truth = load_supervision(
        write_csv(tmp_path / "truth.csv", ["image", "annotation_status"], [["a.png", "complete"]]),
        coco_instances=coco,
        image_root=root,
        categories=("Head",),
    )
    labels = np.zeros((6, 12), dtype=np.int32)
    labels[:, :4] = 1  # only the large left insect is predicted
    product = _product(tmp_path, labels)
    result = evaluate_product(product, truth, out_dir=tmp_path / "evaluation")
    coverages = {
        row["annotation_id"]: float(row["coverage"])
        for row in _read_coverage(tmp_path / "evaluation" / "per_object_coverage.csv")
    }
    assert coverages["1"] == pytest.approx(1.0)
    assert coverages["2"] == pytest.approx(0.0)
    assert result["status"] == "complete"


def _read_coverage(path: Path) -> list[dict]:
    import csv

    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_missing_output_support_makes_coverage_incomplete(tmp_path):
    pytest.importorskip("pycocotools")
    truth = _fixture(tmp_path)
    labels = np.zeros((8, 8), dtype=np.int32)
    labels[:, :4] = 1
    support = np.ones((8, 8), dtype=bool)
    support[0, 2] = False
    labels[0, 2] = 0  # storage fill outside support
    product = _product(tmp_path, labels, support)
    result = evaluate_product(product, truth, out_dir=tmp_path / "evaluation")
    assert result["status"] == "incomplete"
    assert result["missing_pixels"] == 1
    assert not (tmp_path / "evaluation" / "metrics.csv").exists()


def test_missing_truth_image_reports_incomplete_without_aggregates(tmp_path):
    pytest.importorskip("pycocotools")
    truth = _fixture(tmp_path)
    writer = PredictionWriter(
        tmp_path / "predictions",
        task="semantic",
        schema=SCHEMA,
        provenance={},
        requested_keys=["a.png"],
    )
    writer.finalize(status="partial", failures={"a.png": ("image_decode_failed",)})
    product = open_predictions(tmp_path / "predictions")
    result = evaluate_product(product, truth, out_dir=tmp_path / "evaluation")
    assert result["status"] == "incomplete"
    summary = json.loads((tmp_path / "evaluation" / "summary.json").read_text())
    assert summary["formal_metrics"].startswith("not reported")


def test_custom_void_makes_formal_ap_inapplicable(tmp_path):
    pytest.importorskip("pycocotools")
    truth = _fixture(tmp_path, void=True)
    labels = np.zeros((8, 8), dtype=np.int32)
    labels[:, :4] = 1
    product = _product(tmp_path, labels, objects=[_mask_object(labels == 1)])
    result = evaluate_product(product, truth, out_dir=tmp_path / "evaluation")
    assert result["status"] == "complete"
    assert result["coco"] == "N/A"
    rows = _read_coverage(tmp_path / "evaluation" / "coco_metrics.csv")
    assert rows and rows[0]["value"] == "N/A"


def test_coco_ap_remaps_zero_valued_annotation_ids(tmp_path):
    pytest.importorskip("pycocotools")
    truth = _fixture(tmp_path, annotation_id=0)
    labels = np.zeros((8, 8), dtype=np.int32)
    labels[:, :4] = 1
    product = _product(tmp_path, labels, objects=[_mask_object(labels == 1)])
    result = evaluate_product(product, truth, out_dir=tmp_path / "evaluation")
    assert result["coco"] == "reported"
    rows = {row["metric"]: row["value"] for row in _read_coverage(tmp_path / "evaluation" / "coco_metrics.csv")}
    assert float(rows["AP_segm"]) == pytest.approx(1.0, abs=1e-6)
    id_map = json.loads((tmp_path / "evaluation" / "coco_id_map.json").read_text())
    assert id_map["annotations"][0]["source_annotation_id"] == 0
    assert id_map["annotations"][0]["annotation_id"] == 1


def test_count_reference_is_only_used_with_matching_semantics(tmp_path):
    pytest.importorskip("pycocotools")
    root = tmp_path / "images"
    write_image(root / "a.png", size=(8, 8))
    coco = write_json(
        tmp_path / "coco.json",
        coco_source(
            [image_entry(1, "a.png", 8, 8)],
            [annotation(1, 1, 7, [polygon(0, 0, 4, 8)], bbox=(0, 0, 4, 8), area=32.0)],
        ),
    )
    selection = write_csv(
        tmp_path / "truth.csv",
        ["image", "annotation_status", "placed_count"],
        [["a.png", "complete", "1"]],
    )
    truth = load_supervision(
        selection, coco_instances=coco, image_root=root, categories=("Head",)
    )
    labels = np.zeros((8, 8), dtype=np.int32)
    labels[:, :4] = 1
    product = _product(tmp_path, labels)
    result = evaluate_product(
        product, truth, out_dir=tmp_path / "evaluation", counts_reference="placed_count"
    )
    assert result["counts"]["count_samples"] == 1
    assert result["counts"]["count_mae"] == 0.0
    assert result["counts"]["count_exact_rate"] == 1.0


def test_surface_metrics_reference_and_shift():
    from otuformer.downstream.segment.evaluation import surface_statistics

    truth = np.zeros((16, 16), dtype=np.int32)
    truth[4:12, 4:12] = 1
    eligible = np.ones((16, 16), dtype=bool)
    perfect = surface_statistics(truth, truth.copy(), eligible, class_count=2, band_px=2)
    assert perfect[1]["intersection"] == perfect[1]["union"] > 0
    assert perfect[1]["hd95_px"] == 0.0

    shifted = np.zeros_like(truth)
    shifted[4:12, 6:14] = 1  # two pixels to the right
    moved = surface_statistics(truth, shifted, eligible, class_count=2, band_px=1)
    assert moved[1]["intersection"] < moved[1]["union"]
    assert moved[1]["hd95_px"] == pytest.approx(2.0)

    empty = surface_statistics(truth, np.zeros_like(truth), eligible, class_count=2, band_px=2)
    assert empty[1]["hd95_px"] is None
    assert empty[1]["intersection"] == 0


def test_boundary_iou_hd95_and_error_decomposition_are_published(tmp_path):
    pytest.importorskip("pycocotools")
    truth = _fixture(tmp_path)
    labels = np.zeros((8, 8), dtype=np.int32)
    labels[:, 1:5] = 1  # the annotated half shifted by one pixel: FN == FP
    product = _product(tmp_path, labels)
    result = evaluate_product(product, truth, out_dir=tmp_path / "evaluation")
    assert result["status"] == "complete"

    def rows(name):
        return _read_coverage(tmp_path / "evaluation" / name)

    metrics = {row["metric"]: row["value"] for row in rows("metrics.csv")}
    assert float(metrics["foreground_false_negative"]) == 8.0
    assert float(metrics["foreground_false_positive"]) == 8.0
    assert float(metrics["foreground_fn_share"]) == 0.5
    assert 0.0 < float(metrics["foreground_boundary_iou"]) < 1.0
    assert float(metrics["foreground_hd95_median_px"]) > 0.0
    assert int(metrics["boundary_iou_band_px"]) >= 1

    per_class = next(
        row for row in rows("per_class.csv") if row["class_id"] == "1"
    )
    assert float(per_class["false_negative"]) == 8.0
    assert 0.0 < float(per_class["boundary_iou"]) < 1.0
    assert float(per_class["hd95_px"]) > 0.0
    background = next(
        row for row in rows("per_class.csv") if row["class_id"] == "0"
    )
    assert background["false_negative"] == "" and background["boundary_iou"] == ""

    per_image = rows("per_image.csv")[0]
    assert float(per_image["fn_share"]) == 0.5
    assert float(per_image["boundary_iou"]) < 1.0

    summary = json.loads((tmp_path / "evaluation" / "summary.json").read_text())
    assert summary["metrics"]["foreground_fn_share"] == 0.5
    assert 0.0 < summary["metrics"]["foreground_boundary_iou"] < 1.0


def test_perfect_prediction_reports_unit_boundary_iou_and_zero_hd95(tmp_path):
    pytest.importorskip("pycocotools")
    truth = _fixture(tmp_path)
    labels = np.zeros((8, 8), dtype=np.int32)
    labels[:, :4] = 1
    product = _product(tmp_path, labels)
    evaluate_product(product, truth, out_dir=tmp_path / "evaluation")
    metrics = {
        row["metric"]: row["value"]
        for row in _read_coverage(tmp_path / "evaluation" / "metrics.csv")
    }
    assert float(metrics["foreground_boundary_iou"]) == pytest.approx(1.0)
    assert float(metrics["foreground_hd95_median_px"]) == pytest.approx(0.0)
    assert float(metrics["foreground_false_negative"]) == 0.0
    assert float(metrics["foreground_false_positive"]) == 0.0
    assert metrics["foreground_fn_share"] == ""
