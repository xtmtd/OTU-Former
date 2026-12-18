"""Region truth scopes, metric availability, Gate A tables and offline evaluation."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from otuformer.downstream.segment.artifacts import PredictionWriter, open_predictions
from otuformer.downstream.segment.records import (
    ClassSchema,
    ImagePrediction,
    RunOutcome,
)
from otuformer.downstream.segment.region_discovery.artifacts import (
    build_cluster_objects,
    cluster_class_schema,
)
from otuformer.downstream.segment.region_discovery.evaluation import (
    clustering_scores,
    evaluate_regions,
    load_region_truth,
    matched_scores,
)
from otuformer.downstream.segment.region_discovery.inputs import resolve_region_request
from otuformer.downstream.segment.region_discovery.runtime import run_regions
from tests.downstream.segment.support.fixtures import (
    annotation,
    coco_source,
    image_entry,
    rle_mask,
    write_csv,
    write_json,
    write_void,
)


def _product(
    tmp_path: Path,
    name: str,
    predictions,
    *,
    mode: str = "cross-image",
    k: int = 2,
    provenance_extra=None,
):
    root = tmp_path / name
    schema = cluster_class_schema(mode, k)
    keys = tuple(key for key, _labels, _support in predictions)
    images = {}
    for key, labels, support in predictions:
        labels = np.asarray(labels)
        images[key] = {
            "width": int(labels.shape[1]),
            "height": int(labels.shape[0]),
            "image_sha256": hashlib.sha256(key.encode()).hexdigest(),
        }
    provenance = {"mode": mode}
    if provenance_extra:
        provenance.update(provenance_extra)
    writer = PredictionWriter(
        root,
        task="regions",
        schema=schema,
        provenance=provenance,
        requested_keys=keys,
        images=images,
    )
    for key, labels, support in predictions:
        labels = np.asarray(labels, dtype=np.int32)
        support = np.asarray(support, dtype=bool)
        scores = {
            int(value): 1.0
            for value in np.unique(labels[support])
            if int(value) > 0
        }
        objects = build_cluster_objects(labels, support, scores)
        writer.add(
            ImagePrediction(
                key,
                labels,
                support,
                objects=objects,
                diagnostics={},
            )
        )
    writer.finalize(status="complete")
    return root


def _truth(
    tmp_path: Path,
    name: str,
    specs,
    *,
    categories=None,
):
    images = []
    annotations = []
    rows = []
    next_id = 1
    for image_index, spec in enumerate(specs, 1):
        key = spec["key"]
        width, height = int(spec["width"]), int(spec["height"])
        images.append(image_entry(image_index, key, width, height))
        for item in spec.get("annotations", ()):
            category_id, box = item[0], item[1]
            extra = item[2] if len(item) > 2 else {}
            x0, y0, x1, y1 = box
            annotations.append(
                annotation(
                    next_id,
                    image_index,
                    category_id,
                    rle_mask(width, height, box),
                    bbox=(x0, y0, x1 - x0, y1 - y0),
                    area=float((x1 - x0) * (y1 - y0)),
                    iscrowd=int(extra.get("iscrowd", 0)),
                )
            )
            next_id += 1
        rows.append(
            [
                key,
                spec.get("annotation_status", ""),
                spec.get("confirmed_empty", ""),
                spec.get("void_mask", ""),
            ]
        )
    coco = write_json(
        tmp_path / f"{name}-coco.json",
        coco_source(images, annotations, categories=categories),
    )
    truth_csv = write_csv(
        tmp_path / f"{name}-truth.csv",
        ["image", "annotation_status", "confirmed_empty", "void_mask"],
        rows,
    )
    return truth_csv, coco


def _evaluate(
    tmp_path: Path,
    name: str,
    product: Path,
    truth: Path,
    coco: Path,
    *,
    categories=("Head",),
    assume=True,
    in_reference_keys=frozenset(),
):
    out = tmp_path / name
    outcome = evaluate_regions(
        predictions_root=product,
        truth_data=truth,
        coco_instances=coco,
        categories=categories,
        assume_annotations_complete=assume,
        input_bbox_format="xywh",
        out_dir=out,
        in_reference_keys=in_reference_keys,
    )
    return outcome, out


def _read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader), reader.fieldnames


def _metric_rows(out: Path):
    rows, _ = _read_csv(out / "metrics.csv")
    return {(row["scope"], row["metric"]): row for row in rows}, rows


def test_complete_partition_writes_exact_gate_a_tables_and_metrics(tmp_path):
    labels = np.zeros((4, 4), dtype=np.int32)
    labels[:, :2] = 1
    labels[:, 2:] = 2
    support = np.ones((4, 4), dtype=bool)
    product = _product(tmp_path, "product", [("a.png", labels, support)], mode="cross-image", k=2)
    truth, coco = _truth(
        tmp_path,
        "truth",
        [
            {
                "key": "a.png",
                "width": 4,
                "height": 4,
                "annotation_status": "complete",
                "annotations": [(7, (0, 0, 2, 4))],
            }
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    outcome, out = _evaluate(
        tmp_path,
        "eval",
        product,
        truth,
        coco,
        in_reference_keys=frozenset({"a.png"}),
    )
    assert isinstance(outcome, RunOutcome)
    assert outcome.status == "complete" and outcome.exit_code == 0
    expected_keys = {
        "format",
        "status",
        "reason",
        "truth_data",
        "coco_instances",
        "categories",
        "assume_annotations_complete",
        "row_scopes",
        "prediction_manifest_sha256",
        "prediction_task",
        "prediction_mode",
        "in_reference_keys",
        "support_rule_version",
        "metric_status",
        "coverage",
    }
    provenance = json.loads((out / "evaluation_provenance.json").read_text())
    assert set(provenance) == expected_keys
    assert provenance["format"] == "segment-region-evaluation"
    assert provenance["status"] == "complete"
    assert provenance["reason"] == ""
    assert provenance["truth_data"] == {
        "path": str(truth),
        "sha256": hashlib.sha256(truth.read_bytes()).hexdigest(),
    }
    assert provenance["coco_instances"] == {
        "path": str(coco),
        "sha256": hashlib.sha256(coco.read_bytes()).hexdigest(),
    }
    assert provenance["categories"] == ["Head"]
    assert provenance["assume_annotations_complete"] is True
    assert provenance["row_scopes"] == {"a.png": "complete"}
    assert provenance["prediction_manifest_sha256"] == hashlib.sha256(
        (product / "prediction_manifest.json").read_bytes()
    ).hexdigest()
    assert provenance["prediction_task"] == "regions"
    assert provenance["prediction_mode"] == "cross-image"
    assert provenance["in_reference_keys"] == ["a.png"]
    assert provenance["support_rule_version"] == "segment-prediction-support-v1"
    assert provenance["metric_status"] == {
        "pooled": {"status": "complete", "reason": ""},
        "macro": {"status": "complete", "reason": ""},
    }
    assert provenance["coverage"] == {
        "requested_images": 1,
        "eligible_pixels": 16,
        "covered_pixels": 16,
        "missing_pixels": 0,
    }

    metric_csv, metric_header = _read_csv(out / "metrics.csv")
    assert metric_header == [
        "scope",
        "metric",
        "value",
        "valid_images",
        "eligible_pixels",
        "status",
        "reason",
    ]
    assert len(metric_csv) == 12
    assert [(row["scope"], row["metric"]) for row in metric_csv] == [
        (scope, metric)
        for scope in ("pooled", "macro")
        for metric in ("nmi", "ari", "ami", "purity", "matched_miou", "matched_mdice")
    ]
    metrics, _ = _metric_rows(out)
    for scope in ("pooled", "macro"):
        for metric in ("nmi", "ari", "ami", "purity", "matched_miou", "matched_mdice"):
            row = metrics[(scope, metric)]
            assert row["status"] == "ok"
            assert row["reason"] == ""
            assert float(row["value"]) == pytest.approx(1.0)
            assert int(row["valid_images"]) == 1
            assert int(row["eligible_pixels"]) == 16

    per_image, image_header = _read_csv(out / "per_image.csv")
    assert image_header == [
        "image_key",
        "status",
        "truth_scope",
        "eligible_pixels",
        "covered_pixels",
        "missing_pixels",
        "truth_class_count",
        "predicted_label_count",
        "nmi",
        "ari",
        "ami",
        "purity",
        "matched_miou",
        "matched_mdice",
        "reason",
    ]
    assert len(per_image) == 1
    row = per_image[0]
    assert row["image_key"] == "a.png"
    assert row["status"] == "ok"
    assert row["truth_scope"] == "complete"
    assert (int(row["eligible_pixels"]), int(row["covered_pixels"]), int(row["missing_pixels"])) == (16, 16, 0)
    assert (int(row["truth_class_count"]), int(row["predicted_label_count"])) == (2, 2)
    assert row["reason"] == ""
    for column in ("nmi", "ari", "ami", "purity", "matched_miou", "matched_mdice"):
        assert float(row[column]) == pytest.approx(1.0)

    per_class, class_header = _read_csv(out / "per_class.csv")
    assert class_header == [
        "truth_class",
        "support_pixels",
        "valid_images",
        "complete_images",
        "annotated_only_images",
    ]
    assert per_class == [
        {
            "truth_class": "Head",
            "support_pixels": "8",
            "valid_images": "1",
            "complete_images": "1",
            "annotated_only_images": "0",
        },
        {
            "truth_class": "background",
            "support_pixels": "8",
            "valid_images": "1",
            "complete_images": "1",
            "annotated_only_images": "0",
        },
    ]
    selection = load_region_truth(
        truth,
        coco,
        categories=("Head",),
        assume_annotations_complete=True,
    )
    assert selection.categories == ("Head",)
    assert selection.rows[0].scope == "complete"
    assert int(selection.rows[0].eligible.sum()) == 16
    assert selection.rows[0].labels[0, 0] == 1 and selection.rows[0].labels[0, 2] == 0


def test_partial_status_stays_annotated_only_despite_global_attestation(tmp_path):
    labels = np.zeros((4, 4), dtype=np.int32)
    labels[:2, :2] = 1
    labels[2:, :2] = 2
    support = np.ones((4, 4), dtype=bool)
    product = _product(tmp_path, "product", [("a.png", labels, support)], k=2)
    truth, coco = _truth(
        tmp_path,
        "truth",
        [
            {
                "key": "a.png",
                "width": 4,
                "height": 4,
                "annotation_status": "partial",
                "annotations": [(7, (0, 0, 2, 4))],
            }
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    outcome, out = _evaluate(tmp_path, "eval", product, truth, coco, assume=True)
    assert outcome.status == "complete"
    per_image, _ = _read_csv(out / "per_image.csv")
    row = per_image[0]
    assert row["truth_scope"] == "annotated_only"
    assert (int(row["eligible_pixels"]), int(row["covered_pixels"]), int(row["missing_pixels"])) == (8, 8, 0)
    assert (int(row["truth_class_count"]), int(row["predicted_label_count"])) == (1, 2)
    assert row["status"] == "ok"
    assert row["reason"] == "single_truth_class"
    assert float(row["purity"]) == pytest.approx(1.0)
    assert float(row["matched_miou"]) == pytest.approx(0.25)
    assert float(row["matched_mdice"]) == pytest.approx(1.0 / 3.0)
    for column in ("nmi", "ari", "ami"):
        assert row[column] == ""
    metrics, _ = _metric_rows(out)
    for scope in ("pooled", "macro"):
        assert metrics[(scope, "nmi")]["status"] == "unavailable"
        assert metrics[(scope, "nmi")]["reason"] == (
            "single_truth_class" if scope == "pooled" else "no_defined_images"
        )
        assert metrics[(scope, "purity")]["status"] == "ok"
        assert float(metrics[(scope, "purity")]["value"]) == pytest.approx(1.0)
        assert float(metrics[(scope, "matched_miou")]["value"]) == pytest.approx(0.25)
        assert float(metrics[(scope, "matched_mdice")]["value"]) == pytest.approx(1.0 / 3.0)
    per_class, _ = _read_csv(out / "per_class.csv")
    assert per_class == [
        {
            "truth_class": "Head",
            "support_pixels": "8",
            "valid_images": "1",
            "complete_images": "0",
            "annotated_only_images": "1",
        }
    ]
    provenance = json.loads((out / "evaluation_provenance.json").read_text())
    assert provenance["row_scopes"] == {"a.png": "annotated_only"}
    assert provenance["assume_annotations_complete"] is True
    assert provenance["metric_status"]["pooled"]["status"] == "partial"


def test_unknown_empty_row_has_none_scope_and_unavailable_metrics(tmp_path):
    product = _product(
        tmp_path,
        "product",
        [("a.png", np.ones((2, 2), np.int32), np.ones((2, 2), bool))],
        k=1,
    )
    truth, coco = _truth(
        tmp_path,
        "truth",
        [
            {
                "key": "a.png",
                "width": 2,
                "height": 2,
                "annotation_status": "unknown",
                "annotations": [],
            }
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    outcome, out = _evaluate(tmp_path, "eval", product, truth, coco, assume=False)
    assert outcome.status == "complete"
    row = _read_csv(out / "per_image.csv")[0][0]
    assert row["truth_scope"] == "none"
    assert row["status"] == "unavailable"
    assert row["reason"] == "no_valid_pixels"
    assert int(row["eligible_pixels"]) == 0
    provenance = json.loads((out / "evaluation_provenance.json").read_text())
    assert provenance["row_scopes"] == {"a.png": "none"}
    metrics, _ = _metric_rows(out)
    assert metrics[("pooled", "nmi")]["reason"] == "no_valid_pixels"
    assert metrics[("macro", "nmi")]["reason"] == "no_defined_images"


def test_confirmed_empty_complete_row_reports_background_and_availability(tmp_path):
    labels = np.zeros((4, 4), dtype=np.int32)
    labels[:2, :] = 1
    labels[2:, :] = 2
    product = _product(tmp_path, "product", [("a.png", labels, np.ones((4, 4), bool))], k=2)
    truth, coco = _truth(
        tmp_path,
        "truth",
        [
            {
                "key": "a.png",
                "width": 4,
                "height": 4,
                "annotation_status": "complete",
                "confirmed_empty": "true",
                "annotations": [],
            }
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    outcome, out = _evaluate(tmp_path, "eval", product, truth, coco)
    assert outcome.status == "complete"
    row = _read_csv(out / "per_image.csv")[0][0]
    assert row["truth_scope"] == "empty_complete"
    assert int(row["eligible_pixels"]) == 16
    assert (int(row["truth_class_count"]), int(row["predicted_label_count"])) == (1, 2)
    assert row["reason"] == "single_truth_class"
    assert float(row["purity"]) == pytest.approx(1.0)
    assert float(row["matched_miou"]) == pytest.approx(0.25)
    assert float(row["matched_mdice"]) == pytest.approx(1.0 / 3.0)
    assert row["nmi"] == "" and row["ari"] == "" and row["ami"] == ""
    per_class, _ = _read_csv(out / "per_class.csv")
    assert per_class == [
        {
            "truth_class": "Head",
            "support_pixels": "0",
            "valid_images": "0",
            "complete_images": "0",
            "annotated_only_images": "0",
        },
        {
            "truth_class": "background",
            "support_pixels": "16",
            "valid_images": "1",
            "complete_images": "1",
            "annotated_only_images": "0",
        },
    ]
    metrics, _ = _metric_rows(out)
    assert metrics[("pooled", "nmi")]["status"] == "unavailable"
    assert metrics[("pooled", "nmi")]["reason"] == "single_truth_class"
    assert metrics[("pooled", "purity")]["status"] == "ok"
    assert float(metrics[("pooled", "purity")]["value"]) == pytest.approx(1.0)
    assert metrics[("macro", "nmi")]["status"] == "unavailable"
    assert metrics[("macro", "nmi")]["reason"] == "no_defined_images"


def test_confirmed_empty_validation_rejects_unconfirmed_and_contradictory(tmp_path):
    product = _product(
        tmp_path,
        "product",
        [("a.png", np.zeros((2, 2), np.int32), np.ones((2, 2), bool))],
        k=1,
    )
    truth, coco = _truth(
        tmp_path,
        "unconfirmed",
        [
            {
                "key": "a.png",
                "width": 2,
                "height": 2,
                "annotation_status": "complete",
                "confirmed_empty": "false",
                "annotations": [],
            }
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    with pytest.raises(ValueError, match="confirmed_empty"):
        _evaluate(tmp_path, "eval1", product, truth, coco)
    truth, coco = _truth(
        tmp_path,
        "contradictory",
        [
            {
                "key": "a.png",
                "width": 2,
                "height": 2,
                "annotation_status": "complete",
                "confirmed_empty": "true",
                "annotations": [(7, (0, 0, 2, 2))],
            }
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    with pytest.raises(ValueError, match="confirmed empty"):
        _evaluate(tmp_path, "eval2", product, truth, coco)


def test_void_crowd_and_conflict_pixels_are_excluded_from_truth_support(tmp_path):
    write_void(tmp_path / "void.png", 6, 6, (5, 5, 6, 6))
    product = _product(
        tmp_path,
        "product",
        [("a.png", np.zeros((6, 6), np.int32), np.ones((6, 6), bool))],
        k=1,
    )
    truth, coco = _truth(
        tmp_path,
        "truth",
        [
            {
                "key": "a.png",
                "width": 6,
                "height": 6,
                "annotation_status": "complete",
                "void_mask": "void.png",
                "annotations": [
                    (7, (0, 0, 5, 5)),
                    (9, (4, 0, 6, 5)),
                    (7, (0, 5, 5, 6), {"iscrowd": 1}),
                ],
            }
        ],
    )
    outcome, out = _evaluate(
        tmp_path, "eval", product, truth, coco, categories=("Head",)
    )
    assert outcome.status == "complete"
    row = _read_csv(out / "per_image.csv")[0][0]
    assert row["truth_scope"] == "complete"
    assert int(row["eligible_pixels"]) == 25
    assert int(row["truth_class_count"]) == 2
    assert int(row["predicted_label_count"]) == 1
    assert row["reason"] == "single_predicted_label"
    assert float(row["purity"]) == pytest.approx(0.8)
    assert float(row["matched_miou"]) == pytest.approx(0.4)
    assert float(row["matched_mdice"]) == pytest.approx(4.0 / 9.0)
    assert row["nmi"] == "" and row["ari"] == "" and row["ami"] == ""
    per_class, _ = _read_csv(out / "per_class.csv")
    assert [(item["truth_class"], int(item["support_pixels"])) for item in per_class] == [
        ("Head", 20),
        ("background", 5),
    ]
    provenance = json.loads((out / "evaluation_provenance.json").read_text())
    assert provenance["coverage"] == {
        "requested_images": 1,
        "eligible_pixels": 25,
        "covered_pixels": 25,
        "missing_pixels": 0,
    }


def test_missing_prediction_and_coverage_gap_are_partial_without_shrinking(tmp_path):
    labels = np.zeros((4, 4), dtype=np.int32)
    labels[:2, :] = 1
    labels[2:, :] = 2
    support = np.ones((4, 4), dtype=bool)
    support[0, 0] = False
    labels[0, 0] = 0
    # Product is complete for its own requested key a.png; truth adds missing b.png.
    product = _product(tmp_path, "product", [("a.png", labels, support)], k=2)
    truth, coco = _truth(
        tmp_path,
        "truth",
        [
            {
                "key": "a.png",
                "width": 4,
                "height": 4,
                "annotation_status": "complete",
                "annotations": [(7, (0, 0, 4, 2))],
            },
            {
                "key": "b.png",
                "width": 4,
                "height": 4,
                "annotation_status": "complete",
                "annotations": [(7, (0, 0, 4, 2))],
            },
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    outcome, out = _evaluate(tmp_path, "eval", product, truth, coco)
    assert outcome.status == "partial" and outcome.exit_code == 1
    rows, _ = _read_csv(out / "per_image.csv")
    assert [row["status"] for row in rows] == ["incomplete_coverage", "missing_prediction"]
    assert rows[0]["reason"] == "incomplete_coverage"
    assert (int(rows[0]["covered_pixels"]), int(rows[0]["missing_pixels"])) == (15, 1)
    assert rows[1]["reason"] == "missing_prediction"
    assert (int(rows[1]["covered_pixels"]), int(rows[1]["missing_pixels"])) == (0, 16)
    for row in rows:
        assert int(row["eligible_pixels"]) == 16
        for column in ("nmi", "ari", "ami", "purity", "matched_miou", "matched_mdice"):
            assert row[column] == ""
    metrics_rows, _ = _read_csv(out / "metrics.csv")
    assert len(metrics_rows) == 12
    for row in metrics_rows:
        assert row["status"] == "incomplete"
        assert row["reason"] == "missing_prediction"  # priority over coverage
        assert row["value"] == ""
        assert int(row["eligible_pixels"]) == 32  # denominator not shrunk
    provenance = json.loads((out / "evaluation_provenance.json").read_text())
    assert provenance["status"] == "partial"
    assert provenance["reason"] == "missing_prediction"
    assert provenance["coverage"] == {
        "requested_images": 2,
        "eligible_pixels": 32,
        "covered_pixels": 15,
        "missing_pixels": 17,
    }
    assert provenance["metric_status"] == {
        "pooled": {"status": "incomplete", "reason": "missing_prediction"},
        "macro": {"status": "incomplete", "reason": "missing_prediction"},
    }


def test_complete_coverage_gap_alone_has_incomplete_metrics_reason(tmp_path):
    labels = np.ones((2, 2), dtype=np.int32)
    support = np.ones((2, 2), dtype=bool)
    support[0, 0] = False
    labels[0, 0] = 0
    product = _product(tmp_path, "product", [("a.png", labels, support)], k=1)
    truth, coco = _truth(
        tmp_path,
        "truth",
        [
            {
                "key": "a.png",
                "width": 2,
                "height": 2,
                "annotation_status": "complete",
                "annotations": [(7, (0, 0, 2, 2))],
            }
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    outcome, out = _evaluate(tmp_path, "eval", product, truth, coco)
    assert outcome.status == "partial" and outcome.exit_code == 1
    metrics_rows, _ = _read_csv(out / "metrics.csv")
    assert {row["status"] for row in metrics_rows} == {"incomplete"}
    assert {row["reason"] for row in metrics_rows} == {"incomplete_coverage"}
    row = _read_csv(out / "per_image.csv")[0][0]
    assert row["status"] == "incomplete_coverage"
    assert int(row["eligible_pixels"]) == 4
    assert int(row["covered_pixels"]) == 3
    assert int(row["missing_pixels"]) == 1


def test_metric_decision_table_n0_one_pixel_and_priority_codes(tmp_path):
    # N == 0: a full-image void leaves no valid truth pixels.
    write_void(tmp_path / "all-void.png", 2, 2, (0, 0, 2, 2))
    product_zero = _product(
        tmp_path,
        "zero-product",
        [("a.png", np.ones((2, 2), np.int32), np.ones((2, 2), bool))],
        k=1,
    )
    truth_zero, coco_zero = _truth(
        tmp_path,
        "zero-truth",
        [
            {
                "key": "a.png",
                "width": 2,
                "height": 2,
                "annotation_status": "complete",
                "void_mask": "all-void.png",
                "annotations": [(7, (0, 0, 2, 2))],
            }
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    outcome, out = _evaluate(tmp_path, "zero-eval", product_zero, truth_zero, coco_zero)
    assert outcome.status == "complete" and outcome.exit_code == 0
    row = _read_csv(out / "per_image.csv")[0][0]
    assert row["status"] == "unavailable"
    assert row["reason"] == "no_valid_pixels"
    assert int(row["eligible_pixels"]) == 0
    metrics, _ = _metric_rows(out)
    for metric in ("nmi", "ari", "ami", "purity", "matched_miou", "matched_mdice"):
        assert metrics[("pooled", metric)]["status"] == "unavailable"
        assert metrics[("pooled", metric)]["reason"] == "no_valid_pixels"
        assert metrics[("macro", metric)]["status"] == "unavailable"
        assert metrics[("macro", metric)]["reason"] == "no_defined_images"
        assert metrics[("macro", metric)]["valid_images"] == "0"

    # N == 1: clustering unavailable (few_pixels), purity and matched defined.
    product_one = _product(
        tmp_path,
        "one-product",
        [("a.png", np.ones((1, 1), np.int32), np.ones((1, 1), bool))],
        k=1,
    )
    truth_one, coco_one = _truth(
        tmp_path,
        "one-truth",
        [
            {
                "key": "a.png",
                "width": 1,
                "height": 1,
                "annotation_status": "complete",
                "annotations": [(7, (0, 0, 1, 1))],
            }
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    outcome, out = _evaluate(tmp_path, "one-eval", product_one, truth_one, coco_one)
    assert outcome.status == "complete"
    row = _read_csv(out / "per_image.csv")[0][0]
    assert row["status"] == "ok"
    assert row["reason"] == "few_pixels"
    assert row["truth_class_count"] == "1" and row["predicted_label_count"] == "1"
    assert row["nmi"] == "" and row["ari"] == "" and row["ami"] == ""
    assert float(row["purity"]) == pytest.approx(1.0)
    assert float(row["matched_miou"]) == pytest.approx(1.0)
    assert float(row["matched_mdice"]) == pytest.approx(1.0)
    metrics, _ = _metric_rows(out)
    assert metrics[("pooled", "nmi")]["reason"] == "few_pixels"
    assert metrics[("pooled", "purity")]["status"] == "ok"
    assert metrics[("macro", "nmi")]["reason"] == "no_defined_images"
    assert float(metrics[("macro", "purity")]["value"]) == pytest.approx(1.0)


def test_predicted_label_and_truth_class_availability_variants(tmp_path):
    # single_predicted_label with two truth classes.
    labels = np.ones((4, 4), dtype=np.int32)
    product = _product(tmp_path, "pred-product", [("a.png", labels, np.ones((4, 4), bool))], k=1)
    truth, coco = _truth(
        tmp_path,
        "pred-truth",
        [
            {
                "key": "a.png",
                "width": 4,
                "height": 4,
                "annotation_status": "complete",
                "annotations": [(7, (0, 0, 2, 4))],
            }
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    outcome, out = _evaluate(tmp_path, "pred-eval", product, truth, coco)
    assert outcome.status == "complete"
    row = _read_csv(out / "per_image.csv")[0][0]
    assert row["truth_class_count"] == "2" and row["predicted_label_count"] == "1"
    assert row["reason"] == "single_predicted_label"
    assert float(row["purity"]) == pytest.approx(0.5)
    assert float(row["matched_miou"]) == pytest.approx(0.25)
    assert float(row["matched_mdice"]) == pytest.approx(1.0 / 3.0)
    metrics, _ = _metric_rows(out)
    assert metrics[("pooled", "nmi")]["reason"] == "single_predicted_label"

    # Both T < 2 and P < 2: reason contains both codes in priority order.
    labels_zero = np.zeros((4, 4), dtype=np.int32)
    product_both = _product(
        tmp_path, "both-product", [("a.png", labels_zero, np.ones((4, 4), bool))], k=1
    )
    truth_empty, coco_empty = _truth(
        tmp_path,
        "both-truth",
        [
            {
                "key": "a.png",
                "width": 4,
                "height": 4,
                "annotation_status": "complete",
                "confirmed_empty": "true",
                "annotations": [],
            }
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    outcome, out = _evaluate(tmp_path, "both-eval", product_both, truth_empty, coco_empty)
    assert outcome.status == "complete"
    row = _read_csv(out / "per_image.csv")[0][0]
    assert row["reason"] == "single_truth_class;single_predicted_label"
    assert row["truth_scope"] == "empty_complete"
    assert float(row["purity"]) == pytest.approx(1.0)
    assert float(row["matched_miou"]) == pytest.approx(1.0)
    metrics, _ = _metric_rows(out)
    assert metrics[("pooled", "nmi")]["reason"] == "single_truth_class"
    assert metrics[("macro", "nmi")]["reason"] == "no_defined_images"


def test_pooled_local_uses_composite_labels_while_cross_uses_prototype_ids(tmp_path):
    labels = np.ones((2, 2), dtype=np.int32)
    support = np.ones((2, 2), dtype=bool)
    cross = _product(
        tmp_path, "cross-product", [("a.png", labels, support), ("b.png", labels, support)], k=1
    )
    truth, coco = _truth(
        tmp_path,
        "truth",
        [
            {
                "key": "a.png",
                "width": 2,
                "height": 2,
                "annotation_status": "complete",
                "annotations": [(7, (0, 0, 2, 1))],
            },
            {
                "key": "b.png",
                "width": 2,
                "height": 2,
                "annotation_status": "complete",
                "annotations": [(7, (0, 0, 2, 1))],
            },
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    cross_outcome, cross_out = _evaluate(tmp_path, "cross-eval", cross, truth, coco)
    assert cross_outcome.status == "complete"
    cross_metrics, _ = _metric_rows(cross_out)
    assert cross_metrics[("pooled", "nmi")]["status"] == "unavailable"
    assert cross_metrics[("pooled", "nmi")]["reason"] == "single_predicted_label"
    cross_prov = json.loads((cross_out / "evaluation_provenance.json").read_text())
    assert cross_prov["prediction_mode"] == "cross-image"

    local = _product(
        tmp_path,
        "local-product",
        [("a.png", labels, support), ("b.png", labels, support)],
        mode="single-image",
        k=1,
    )
    local_outcome, local_out = _evaluate(tmp_path, "local-eval", local, truth, coco)
    assert local_outcome.status == "complete"
    local_metrics, _ = _metric_rows(local_out)
    assert local_metrics[("pooled", "nmi")]["status"] == "ok"
    assert local_metrics[("pooled", "nmi")]["value"] != ""
    assert float(local_metrics[("pooled", "purity")]["value"]) == pytest.approx(0.5)
    local_prov = json.loads((local_out / "evaluation_provenance.json").read_text())
    assert local_prov["prediction_mode"] == "single-image"


def test_hungarian_unmatched_slots_and_pooled_matched_denominator(tmp_path):
    # Image A: truth T=2, predicted P=8; each matched pair area 2/8 => IoU .25, Dice .4.
    labels_a = np.array(
        [[1, 5], [1, 5], [2, 6], [2, 6]],
        dtype=np.int32,
    )
    # Create a 4x4 grid with four 2-pixel clusters on each truth half.
    labels_a = np.zeros((4, 4), dtype=np.int32)
    left_pairs = [1, 2, 3, 4]
    right_pairs = [5, 6, 7, 8]
    for row in range(4):
        labels_a[row, 0] = labels_a[row, 1] = left_pairs[row]
        labels_a[row, 2] = labels_a[row, 3] = right_pairs[row]
    support_a = np.ones((4, 4), dtype=bool)
    labels_b = np.ones((4, 4), dtype=np.int32)
    product = _product(
        tmp_path,
        "product",
        [("a.png", labels_a, support_a), ("b.png", labels_b, support_a)],
        k=8,
    )
    truth, coco = _truth(
        tmp_path,
        "truth",
        [
            {
                "key": "a.png",
                "width": 4,
                "height": 4,
                "annotation_status": "complete",
                "annotations": [(7, (0, 0, 2, 4))],
            },
            {
                "key": "b.png",
                "width": 4,
                "height": 4,
                "annotation_status": "complete",
                "annotations": [(7, (0, 0, 4, 4))],
            },
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    outcome, out = _evaluate(tmp_path, "eval", product, truth, coco)
    assert outcome.status == "complete"
    rows, _ = _read_csv(out / "per_image.csv")
    first, second = rows
    assert (first["truth_class_count"], first["predicted_label_count"]) == ("2", "8")
    assert float(first["matched_miou"]) == pytest.approx(0.0625)
    assert float(first["matched_mdice"]) == pytest.approx(0.1)
    assert (second["truth_class_count"], second["predicted_label_count"]) == ("1", "1")
    assert second["reason"] == "single_truth_class;single_predicted_label"
    assert float(second["matched_miou"]) == pytest.approx(1.0)
    assert float(second["matched_mdice"]) == pytest.approx(1.0)
    metrics, _ = _metric_rows(out)
    assert float(metrics[("pooled", "matched_miou")]["value"]) == pytest.approx(1.5 / 9.0)
    assert float(metrics[("pooled", "matched_mdice")]["value"]) == pytest.approx(1.8 / 9.0)
    assert float(metrics[("macro", "matched_miou")]["value"]) == pytest.approx((0.0625 + 1.0) / 2.0)
    direct = matched_scores(
        np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]),
        np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8]),
    )
    assert direct["matched_denominator"] == 8
    assert direct["matched_iou_sum"] == pytest.approx(0.5)
    assert clustering_scores(np.array([0, 1, 0, 1]), np.array([1, 1, 2, 2]))["nmi"] is not None


def test_macro_averages_exclude_unavailable_images_and_report_contributors(tmp_path):
    labels_a = np.ones((1, 1), dtype=np.int32)
    labels_b = np.zeros((2, 2), dtype=np.int32)
    labels_b[0, :] = 1
    labels_b[1, :] = 2
    product = _product(
        tmp_path,
        "product",
        [("a.png", labels_a, np.ones((1, 1), bool)), ("b.png", labels_b, np.ones((2, 2), bool))],
        k=2,
    )
    truth, coco = _truth(
        tmp_path,
        "truth",
        [
            {
                "key": "a.png",
                "width": 1,
                "height": 1,
                "annotation_status": "complete",
                "annotations": [(7, (0, 0, 1, 1))],
            },
            {
                "key": "b.png",
                "width": 2,
                "height": 2,
                "annotation_status": "complete",
                "annotations": [(7, (0, 0, 2, 1))],
            },
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    outcome, out = _evaluate(tmp_path, "eval", product, truth, coco)
    assert outcome.status == "complete"
    rows = _read_csv(out / "per_image.csv")[0]
    assert rows[0]["reason"] == "few_pixels"
    assert rows[1]["status"] == "ok"
    metrics, _ = _metric_rows(out)
    # Clustering macro excludes the one-pixel image; purity/matched include both.
    for metric in ("nmi", "ari", "ami"):
        assert metrics[("macro", metric)]["valid_images"] == "1"
        assert int(metrics[("macro", metric)]["eligible_pixels"]) == 4
        assert float(metrics[("macro", metric)]["value"]) == pytest.approx(1.0)
    for metric in ("purity", "matched_miou", "matched_mdice"):
        assert metrics[("macro", metric)]["valid_images"] == "2"
        assert int(metrics[("macro", metric)]["eligible_pixels"]) == 5
        assert float(metrics[("macro", metric)]["value"]) == pytest.approx(1.0)
    # Both images are perfect; the pooled image-stratified denominator is 1 + 2 = 3
    # and the matched pair sums are 1 + 2 = 3.
    assert float(metrics[("pooled", "matched_miou")]["value"]) == pytest.approx(1.0)
    provenance = json.loads((out / "evaluation_provenance.json").read_text())
    assert provenance["coverage"] == {
        "requested_images": 2,
        "eligible_pixels": 5,
        "covered_pixels": 5,
        "missing_pixels": 0,
    }


def test_selected_category_mapping_uses_coco_ids_and_requested_order(tmp_path):
    labels = np.zeros((4, 4), dtype=np.int32)
    labels[:, :2] = 1
    labels[:, 2:] = 2
    product = _product(tmp_path, "product", [("a.png", labels, np.ones((4, 4), bool))], k=2)
    truth, coco = _truth(
        tmp_path,
        "truth",
        [
            {
                "key": "a.png",
                "width": 4,
                "height": 4,
                "annotation_status": "complete",
                "annotations": [(7, (0, 0, 2, 4)), (9, (2, 0, 4, 4))],
            }
        ],
    )
    choice = load_region_truth(
        truth,
        coco,
        categories=("Pronotum", "Head"),
        assume_annotations_complete=True,
    )
    assert choice.categories == ("Pronotum", "Head")
    assert choice.rows[0].labels[0, 2] == 1  # Pronotum annotation id 9 maps first
    assert choice.rows[0].labels[0, 0] == 2  # Head annotation id 7 maps second
    with pytest.raises(ValueError, match="multiple categories"):
        load_region_truth(truth, coco, categories=())


def test_partial_product_is_rejected_and_unconfirmed_empty_truth_rejected(tmp_path):
    product = _product(
        tmp_path,
        "product",
        [("a.png", np.ones((2, 2), np.int32), np.ones((2, 2), bool))],
        k=1,
    )
    truth, coco = _truth(
        tmp_path,
        "truth",
        [
            {
                "key": "a.png",
                "width": 2,
                "height": 2,
                "annotation_status": "complete",
                "annotations": [(7, (0, 0, 2, 2))],
            }
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    # Construct a partial prediction product with a failed requested row.
    partial_root = tmp_path / "partial-product"
    schema = cluster_class_schema("cross-image", 1)
    writer = PredictionWriter(
        partial_root,
        task="regions",
        schema=schema,
        provenance={"mode": "cross-image"},
        requested_keys=("a.png", "b.png"),
        images={
            "a.png": {"width": 2, "height": 2, "image_sha256": "a" * 64},
            "b.png": {"width": 2, "height": 2, "image_sha256": "b" * 64},
        },
    )
    writer.add(
        ImagePrediction(
            "a.png",
            np.ones((2, 2), np.int32),
            np.ones((2, 2), bool),
            objects=build_cluster_objects(
                np.ones((2, 2), np.int32), np.ones((2, 2), bool), {1: 0.5}
            ),
        )
    )
    writer.finalize(status="partial", failures={"b.png": ("image_decode_failed",)})
    with pytest.raises(ValueError, match="partial"):
        evaluate_regions(
            predictions_root=partial_root,
            truth_data=truth,
            coco_instances=coco,
            categories=("Head",),
            assume_annotations_complete=True,
            out_dir=tmp_path / "partial-eval",
        )
    assert not (tmp_path / "partial-eval").exists()


def test_offline_runtime_evaluation_without_checkpoint_and_reference_overlap(tmp_path):
    labels = np.zeros((4, 4), dtype=np.int32)
    labels[:, :2] = 1
    labels[:, 2:] = 2
    product = _product(
        tmp_path,
        "product",
        [("a.png", labels, np.ones((4, 4), bool))],
        k=2,
        provenance_extra={"reference_overlap": {"in_reference": ["a.png"]}},
    )
    truth, coco = _truth(
        tmp_path,
        "truth",
        [
            {
                "key": "a.png",
                "width": 4,
                "height": 4,
                "annotation_status": "complete",
                "annotations": [(7, (0, 0, 2, 4))],
            }
        ],
        categories=[{"id": 7, "name": "Head"}],
    )
    values = {
        "out_dir": tmp_path / "offline-eval",
        "predictions": product,
        "truth_data": truth,
        "coco_instances": coco,
        "categories": ("Head",),
        "assume_annotations_complete": True,
        "cpus": 1,
    }
    request = resolve_region_request(values, frozenset(values))
    outcome = run_regions(request, explicit_options=frozenset(values))
    assert outcome.status == "complete" and outcome.exit_code == 0
    root = tmp_path / "offline-eval"
    assert (root / "metrics.csv").is_file()
    assert (root / "per_image.csv").is_file()
    assert (root / "per_class.csv").is_file()
    provenance = json.loads((root / "evaluation_provenance.json").read_text())
    assert provenance["format"] == "segment-region-evaluation"
    assert provenance["prediction_mode"] == "cross-image"
    assert provenance["in_reference_keys"] == ["a.png"]
    assert provenance["row_scopes"] == {"a.png": "complete"}
    assert provenance["status"] == "complete"
    assert not (root / "prediction_manifest.json").exists()
