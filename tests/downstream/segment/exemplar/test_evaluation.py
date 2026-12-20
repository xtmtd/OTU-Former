"""Exemplar evaluation adapter: shared metrics, reports and count semantics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from otuformer.downstream.segment.evaluation import (
    boundary_statistics,
    per_object_coverage,
    surface_statistics,
)
from otuformer.downstream.segment.exemplar.artifacts import open_exemplar_product
from otuformer.downstream.segment.exemplar.runtime import ExemplarPredictionRecord
from otuformer.downstream.segment.exemplar.evaluation import (
    EVALUATION_FILES,
    EVALUATION_OPTIONAL_FILES,
    evaluate_exemplar_product,
    load_exemplar_truth,
)
from otuformer.downstream.segment.metrics import band_width, pixel_confusion, summarize_confusion
from tests.downstream.segment.exemplar.support import build_reference_manifest
from tests.downstream.segment.exemplar.test_artifacts import _manifest, _record
from tests.downstream.segment.support.fixtures import (
    annotation,
    coco_source,
    image_entry,
    polygon,
    write_csv,
    write_json,
)


def _mask_from_polygon(box: tuple[int, int, int, int], shape=(16, 16)) -> np.ndarray:
    x0, y0, x1, y1 = box
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def _truth_fixture(tmp_path: Path, product):
    images = [
        image_entry(index, key, 16, 16)
        for index, key in enumerate(("t1.png", "t2.png", "t3.png", "t4.png"), 1)
    ]
    annotations = [
        annotation(1, 1, 1, [polygon(1, 1, 8, 8)], bbox=(1, 1, 7, 7), area=49.0),
        annotation(2, 1, 1, [polygon(5, 5, 12, 12)], bbox=(5, 5, 7, 7), area=49.0),
        annotation(3, 2, 1, [polygon(2, 2, 10, 10)], bbox=(2, 2, 8, 8), area=64.0),
        annotation(4, 4, 1, [polygon(2, 2, 10, 10)], bbox=(2, 2, 8, 8), area=64.0),
    ]
    coco = write_json(
        tmp_path / "truth.coco.json",
        coco_source(images, annotations, categories=[{"id": 1, "name": "Head"}]),
    )
    selection = write_csv(
        tmp_path / "truth.csv",
        ["image", "annotation_status", "confirmed_empty", "candidate_count"],
        [
            ["t1.png", "complete", "false", "2"],
            ["t2.png", "complete", "false", "0"],
            ["t3.png", "complete", "true", "0"],
            ["t4.png", "partial", "false", "1"],
        ],
    )
    truth = load_exemplar_truth(
        selection,
        coco,
        categories=("Head",),
        published_images={
            key: {"width": 16, "height": 16, "image_sha256": ""}
            for key in ("t1.png", "t2.png", "t3.png", "t4.png")
        },
    )
    return truth, selection, coco


def _controlled_product(tmp_path: Path):
    t1_mask = _mask_from_polygon((1, 1, 8, 8)) | _mask_from_polygon((5, 5, 12, 12))
    t4_mask = _mask_from_polygon((2, 2, 10, 10))
    t4_labels = t4_mask.astype(np.uint8)
    t4_labels[15, 15] = 1
    clusters_t1 = [
        {"cluster_id": 0, "score": 0.75, "mask": t1_mask}
    ]
    clusters_t4 = [
        {"cluster_id": 1, "score": 0.4, "mask": t4_mask}
    ]
    records = [
        _record("t1.png", labels=t1_mask.astype(np.uint8), score=0.75, clusters=clusters_t1),
        _record(
            "t2.png",
            labels=np.zeros((16, 16), dtype=np.uint8),
            status="not_found",
            score=None,
            score_basis=None,
        ),
        _record(
            "t3.png",
            labels=np.zeros((16, 16), dtype=np.uint8),
            status="not_found",
            score=None,
            score_basis=None,
        ),
        _record("t4.png", labels=t4_labels, score=0.4, clusters=clusters_t4),
    ]
    from otuformer.downstream.segment.exemplar.artifacts import write_exemplar_product

    root = tmp_path / "product"
    product = write_exemplar_product(root, _manifest(), records)
    return product


def test_evaluation_matches_shared_metrics_and_writes_fixed_inventory(tmp_path):
    product = _controlled_product(tmp_path)
    truth, _sel, _coco = _truth_fixture(tmp_path, product)
    out = tmp_path / "evaluation"
    evaluation = evaluate_exemplar_product(
        product,
        truth,
        counts_reference="candidate_count",
        counts_reference_semantics="candidate-components",
        out_dir=out,
    )
    assert evaluation.status == "complete"
    for name in EVALUATION_FILES:
        assert (out / name).is_file(), name
    assert (out / "per_class.csv").is_file()
    assert (out / "confusion_matrix.csv").is_file()
    assert (out / "confusion_matrix_normalized.csv").is_file()

    # Independent shared metric accumulation over truth eligible pixels.
    total = np.zeros((2, 2), dtype=np.int64)
    boundary_totals = {"truth": 0, "predicted": 0, "truth_hits": 0, "predicted_hits": 0}
    surface_intersection = 0
    surface_union = 0
    truth_by_key = {row.image_key: row for row in truth.rows}
    for key in ("t1.png", "t2.png", "t3.png", "t4.png"):
        row = truth_by_key[key]
        record = product.records[key]
        predicted = np.where(record.prediction.support, record.prediction.labels, 0).astype(np.uint8)
        counts = pixel_confusion(row.labels, predicted, row.eligible, class_count=2)
        total += counts
        stats = boundary_statistics(
            row.labels,
            predicted,
            row.eligible,
            class_count=2,
            tolerance=max(1, int(np.floor(0.0025 * np.hypot(16, 16) + 0.5))),
        )[1]
        for name in boundary_totals:
            boundary_totals[name] += int(stats[name])
        surface = surface_statistics(
            row.labels,
            predicted,
            row.eligible,
            class_count=2,
            band_px=band_width(16, 16),
        )[1]
        surface_intersection += int(surface["intersection"])
        surface_union += int(surface["union"])
    expected_summary = summarize_confusion(total, foreground_ids=(1,))
    assert evaluation.metrics["foreground_miou"] == pytest.approx(expected_summary["foreground_miou"])
    assert evaluation.metrics["foreground_mdice"] == pytest.approx(expected_summary["foreground_mdice"])
    assert evaluation.metrics["pixel_accuracy"] == pytest.approx(expected_summary["pixel_accuracy"])
    assert evaluation.metrics["foreground_boundary_iou"] == pytest.approx(
        surface_intersection / surface_union
    )
    assert evaluation.metrics["truth_images"] == 4
    assert evaluation.metrics["prediction_images"] == 4
    assert evaluation.metrics["confirmed_empty_images"] == 1
    assert evaluation.metrics["truth_concept_instances"] == 4
    assert evaluation.metrics["exported_candidate_components"] == 3
    assert evaluation.metrics["component_export_enabled"] is True
    assert evaluation.metrics["eligible_pixels"] == 832

    # Per-image eligibility and status follow truth rows; not_found is scored as
    # an empty prediction with full support, not incomplete coverage.
    rows = {row["image_key"]: row for row in evaluation.per_image}
    assert rows["t2.png"]["prediction_status"] == "not_found"
    assert rows["t2.png"]["status"] == "success"
    assert rows["t2.png"]["foreground_miou"] == 0.0
    assert rows["t3.png"]["truth_empty"] is True
    assert rows["t3.png"]["prediction_empty"] is True
    assert rows["t3.png"]["foreground_miou"] is None
    assert rows["t4.png"]["annotation_status"] == "partial"
    assert rows["t4.png"]["truth_scope"] == "annotated_only"
    assert rows["t4.png"]["eligible_pixels"] == 64
    assert rows["t4.png"]["foreground_miou"] == pytest.approx(1.0)
    assert rows["t1.png"]["truth_concept_instance_count"] == 2
    assert rows["t4.png"]["component_count"] == 2
    assert "positive_images" not in evaluation.summary
    assert "negative_images" not in evaluation.summary
    assert "unknown_images" not in evaluation.summary

    # Primary overlap metric is truth concept union; shared per-object coverage
    # remains diagnostic and includes component attribution.
    t1_annotations = tuple(
        annotation
        for annotation in truth_by_key["t1.png"].annotations
        if int(annotation.get("category_id")) == 1
    )
    t1_predicted = product.records["t1.png"].prediction.labels.astype(np.uint8)
    expected_coverage = per_object_coverage(
        t1_annotations,
        t1_predicted,
        np.ones((16, 16), dtype=bool),
        schema=truth.schema,
        width=16,
        height=16,
    )
    coverage_rows = [
        row
        for row in _read_csv(out / "per_object_coverage.csv")
        if row["image_key"] == "t1.png"
    ]
    assert [row["annotation_id"] for row in coverage_rows] == [
        str(item["annotation_id"]) for item in expected_coverage
    ]
    assert [float(row["coverage"]) for row in coverage_rows] == pytest.approx(
        [item["coverage"] for item in expected_coverage]
    )
    assert all(row["component_coverage"] != "" for row in coverage_rows)

    provenance = json.loads((out / "evaluation_provenance.json").read_text())
    assert provenance["format"] == "otuformer.exemplar.evaluation.v1"
    assert provenance["status"] == "complete"
    assert provenance["prediction_manifest_sha256"] == product.manifest_sha256
    assert provenance["counts_declaration"] == {
        "column": "candidate_count",
        "semantics": "candidate-components",
    }
    assert provenance["counts_reference"] == "candidate_count"
    assert provenance["counts_reference_semantics"] == "candidate-components"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "complete"
    assert summary["condition"] == {
        "support_type": "mask",
        "reference_mode": "multi-shot",
        "fusion_mode": "prototype",
    }
    assert summary["feature_view"] == "raw"
    assert summary["method"]["official"] is True
    assert summary["method"]["extension"] is False
    assert summary["counts"]["count_samples"] == 4
    assert evaluation.metrics["count_mae"] == pytest.approx(0.5)
    assert evaluation.metrics["count_exact_rate"] == pytest.approx(0.5)
    metrics_csv = {row["metric"]: row["value"] for row in _read_csv(out / "metrics.csv")}
    assert metrics_csv["truth_images"] == "4"
    assert metrics_csv["prediction_images"] == "4"
    assert metrics_csv["confirmed_empty_images"] == "1"
    assert metrics_csv["count_kind"] == "candidate_components"
    assert _read_csv(out / "per_image_boundaries.csv")


def _read_csv(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_count_reference_only_accepts_candidate_component_semantics(tmp_path):
    product = _controlled_product(tmp_path)
    truth, _sel, _coco = _truth_fixture(tmp_path, product)
    out = tmp_path / "eval"
    with pytest.raises(ValueError, match="candidate-components"):
        evaluate_exemplar_product(
            product,
            truth,
            counts_reference="candidate_count",
            counts_reference_semantics="instances",
            out_dir=out,
        )
    with pytest.raises(ValueError, match="candidate-components"):
        evaluate_exemplar_product(
            product,
            truth,
            counts_reference="candidate_count",
            counts_reference_semantics=None,
            out_dir=out,
        )
    with pytest.raises(ValueError, match="requires counts_reference"):
        evaluate_exemplar_product(
            product,
            truth,
            counts_reference=None,
            counts_reference_semantics="candidate-components",
            out_dir=out,
        )
    with pytest.raises(ValueError, match="no count reference column"):
        evaluate_exemplar_product(
            product,
            truth,
            counts_reference="placed_count",
            counts_reference_semantics="candidate-components",
            out_dir=out,
        )
    disabled_root = tmp_path / "disabled"
    # Rebuilding with component export disabled changes manifest; keep same rows
    # but row components would be invalid, so use a fresh not_found-only product.
    from otuformer.downstream.segment.exemplar.artifacts import write_exemplar_product

    product_disabled = write_exemplar_product(
        disabled_root,
        _manifest(
            component_export={"enabled": False, "connectivity": 8},
            counts_declaration=None,
        ),
        [
            _record(
                "t1.png",
                labels=np.zeros((16, 16), dtype=np.uint8),
                status="not_found",
                score=None,
                score_basis=None,
            )
        ],
        export_components=False,
    )
    truth_only, _, _ = _truth_fixture(tmp_path / "only", product_disabled)
    # only t1 truth selection
    selection = write_csv(
        tmp_path / "only" / "one.csv",
        ["image", "annotation_status", "candidate_count"],
        [["t1.png", "complete", "2"]],
    )
    truth_one = load_exemplar_truth(
        selection,
        tmp_path / "only" / "truth.coco.json",
        categories=("Head",),
    )
    with pytest.raises(ValueError, match="component export"):
        evaluate_exemplar_product(
            product_disabled,
            truth_one,
            counts_reference="candidate_count",
            counts_reference_semantics="candidate-components",
            out_dir=tmp_path / "disabled-eval",
        )


def _one_shot_truth(tmp_path: Path):
    images = [image_entry(1, "t1.png", 16, 16), image_entry(2, "t2.png", 16, 16)]
    annotations = [
        annotation(1, 1, 1, [polygon(2, 2, 12, 12)], bbox=(2, 2, 10, 10), area=100.0),
        annotation(2, 2, 1, [polygon(2, 2, 12, 12)], bbox=(2, 2, 10, 10), area=100.0),
    ]
    coco = write_json(
        tmp_path / "oneshot.coco.json",
        coco_source(images, annotations, categories=[{"id": 1, "name": "Head"}]),
    )
    selection = write_csv(
        tmp_path / "oneshot.csv",
        ["image", "annotation_status", "candidate_count"],
        [["t1.png", "complete", "1"], ["t2.png", "complete", "1"]],
    )
    return load_exemplar_truth(selection, coco, categories=("Head",))


def _one_shot_product(tmp_path: Path):
    from otuformer.downstream.segment.exemplar.artifacts import write_exemplar_product
    from otuformer.downstream.segment.exemplar.runtime import ExemplarPredictionRecord

    truth_mask = _mask_from_polygon((2, 2, 12, 12))
    wrong_mask = np.zeros((16, 16), dtype=bool)
    wrong_mask[15, 15] = True
    manifest = _manifest(
        condition={
            "support_type": "mask",
            "reference_mode": "one-shot",
            "fusion_mode": "prototype",
        },
        references=[
            {
                "image_key": "ref-a.png",
                "annotation_id": "1",
                "image_sha256": "b" * 64,
                "mask_sha256": "c" * 64,
                "box_xyxy": [1, 1, 8, 8],
                "point_xy": [4, 4],
                "species": "spA",
            },
            {
                "image_key": "ref-b.png",
                "annotation_id": "2",
                "image_sha256": "b" * 64,
                "mask_sha256": "c" * 64,
                "box_xyxy": [1, 1, 8, 8],
                "point_xy": [4, 4],
                "species": "spA",
            },
        ],
    )
    records = []
    for key in ("t1.png", "t2.png"):
        labels = truth_mask.astype(np.uint8)
        record = ExemplarPredictionRecord(
            image_key=key,
            width=16,
            height=16,
            labels=labels,
            support=np.ones((16, 16), dtype=bool),
            status="found",
            score=0.8,
            score_basis="max-accepted-cluster-combined",
            diagnostics={"feature_view": "raw", "fusion_mode": "prototype"},
            component_clusters=(),
        )
        # Persist per-reference masks through the additive record field.
        from dataclasses import replace

        record = replace(
            record,
            reference_masks=(
                {
                    "reference_id": "ref-a.png",
                    "status": "found",
                    "score": 0.8,
                    "score_basis": "max-accepted-cluster-combined",
                    "mask": truth_mask,
                },
                {
                    "reference_id": "ref-b.png",
                    "status": "found",
                    "score": 0.3,
                    "score_basis": "max-accepted-cluster-combined",
                    "mask": wrong_mask,
                },
            ),
        )
        records.append(record)
    return write_exemplar_product(tmp_path / "oneshot-product", manifest, records), records


def test_one_shot_evaluation_reports_reference_macro_mean_and_distribution(tmp_path):
    product, _records = _one_shot_product(tmp_path)
    truth = _one_shot_truth(tmp_path)
    evaluation = evaluate_exemplar_product(
        product,
        truth,
        counts_reference=None,
        counts_reference_semantics=None,
        out_dir=tmp_path / "oneshot-eval",
    )
    assert evaluation.status == "complete"
    summary = evaluation.summary
    reference_level = summary["reference_level"]
    assert reference_level["mode"] == "one-shot"
    assert reference_level["reference_ids"] == ["ref-a.png", "ref-b.png"]
    per_reference = {item["reference_id"]: item for item in reference_level["per_reference"]}
    assert per_reference["ref-a.png"]["metrics"]["foreground_miou"] == pytest.approx(1.0)
    assert per_reference["ref-b.png"]["metrics"]["foreground_miou"] == pytest.approx(0.0)
    ref_a_confusion = per_reference["ref-a.png"]["confusion_matrix"]
    ref_b_confusion = per_reference["ref-b.png"]["confusion_matrix"]
    assert ref_a_confusion != ref_b_confusion
    assert ref_a_confusion["concept"] == {"false_negative": 0, "true_positive": 200}
    assert ref_a_confusion["background"] == {"true_negative": 312, "false_positive": 0}
    assert ref_b_confusion["concept"] == {"false_negative": 200, "true_positive": 0}
    assert ref_b_confusion["background"] == {"true_negative": 310, "false_positive": 2}
    assert per_reference["ref-a.png"]["per_class"]["precision"] == pytest.approx(1.0)
    assert per_reference["ref-b.png"]["per_class"]["precision"] == pytest.approx(0.0)
    assert per_reference["ref-b.png"]["per_class"]["recall"] == pytest.approx(0.0)
    # Aggregate optional confusion/per-class files are omitted for one-shot;
    # per-reference diagnostics live in summary reference_level instead.
    for optional in (
        "per_class.csv",
        "confusion_matrix.csv",
        "confusion_matrix_normalized.csv",
        "confusion.pdf",
    ):
        assert not (tmp_path / "oneshot-eval" / optional).exists()
    macro_iou = reference_level["macro_mean"]["foreground_miou"]
    assert macro_iou == pytest.approx(0.5)
    distribution = reference_level["distribution"]["foreground_miou"]
    assert distribution["min"] == pytest.approx(0.0)
    assert distribution["max"] == pytest.approx(1.0)
    assert distribution["median"] == pytest.approx(0.5)
    assert evaluation.metrics["foreground_miou"] == pytest.approx(0.5)
    assert evaluation.metrics["reference_count"] == 2
    assert evaluation.metrics["reference_macro_mean_foreground_miou"] == pytest.approx(0.5)
    assert evaluation.evaluation_provenance["reference_level"]["mode"] == "one-shot"
    metrics_csv = {row["metric"]: row["value"] for row in _read_csv(tmp_path / "oneshot-eval" / "metrics.csv")}
    assert float(metrics_csv["reference_macro_mean_foreground_miou"]) == pytest.approx(0.5)
    assert float(metrics_csv["reference_foreground_miou_min"]) == pytest.approx(0.0)
    assert float(metrics_csv["reference_foreground_miou_max"]) == pytest.approx(1.0)
    # Reader rejects one-shot rows missing the declared reference results.
    bad_root = tmp_path / "bad-oneshot"
    from otuformer.downstream.segment.exemplar.artifacts import write_exemplar_product

    bad_manifest = _manifest(
        condition={
            "support_type": "mask",
            "reference_mode": "one-shot",
            "fusion_mode": "prototype",
        },
        references=[
            {"image_key": "ref-a.png", "annotation_id": "1", "image_sha256": "b" * 64, "mask_sha256": "c" * 64, "box_xyxy": [1, 1, 8, 8], "point_xy": [4, 4], "species": "spA"}
        ],
    )
    record = ExemplarPredictionRecord(
        image_key="t1.png",
        width=16,
        height=16,
        labels=_mask_from_polygon((2, 2, 12, 12)).astype(np.uint8),
        support=np.ones((16, 16), dtype=bool),
        status="found",
        score=0.8,
        score_basis="max-accepted-cluster-combined",
        diagnostics={},
    )
    try:
        write_exemplar_product(bad_root, bad_manifest, [record])
    except ValueError:
        pass
    else:
        with pytest.raises(ValueError, match="reference results"):
            open_exemplar_product(bad_root)


def test_missing_or_partial_prediction_support_reports_incomplete(tmp_path):
    from otuformer.downstream.segment.exemplar.artifacts import write_exemplar_product

    product = _controlled_product(tmp_path)
    truth, _sel, _coco = _truth_fixture(tmp_path, product)
    # Partial support: one truth-eligible pixel is unsupported in the product.
    # Rebuild via direct artifact writing with support gap but labels 0 there.
    root = tmp_path / "partial-support"
    truth_t1 = _mask_from_polygon((1, 1, 8, 8)) | _mask_from_polygon((5, 5, 12, 12))
    support = np.ones((16, 16), dtype=bool)
    support[1, 1] = False
    labels = truth_t1.astype(np.uint8).copy()
    labels[1, 1] = 0
    from tests.downstream.segment.exemplar.test_artifacts import _record

    support_manifest = _manifest(counts_declaration=None)
    support_manifest["output_settings"]["save_support"] = "png"
    partial = write_exemplar_product(
        root,
        support_manifest,
        [
            _record("t1.png", labels=labels, support=support),
            _record(
                "t2.png",
                labels=np.zeros((16, 16), dtype=np.uint8),
                status="not_found",
                score=None,
                score_basis=None,
            ),
            _record(
                "t3.png",
                labels=np.zeros((16, 16), dtype=np.uint8),
                status="not_found",
                score=None,
                score_basis=None,
            ),
            _record(
                "t4.png",
                labels=np.zeros((16, 16), dtype=np.uint8),
                status="not_found",
                score=None,
                score_basis=None,
            ),
        ],
    )
    partial = open_exemplar_product(root)
    out = tmp_path / "incomplete-eval"
    evaluation = evaluate_exemplar_product(
        partial,
        truth,
        counts_reference=None,
        counts_reference_semantics=None,
        out_dir=out,
    )
    assert evaluation.status == "incomplete"
    assert evaluation.summary["status"] == "incomplete"
    assert evaluation.metrics == {}
    rows = {row["image_key"]: row for row in evaluation.per_image}
    assert rows["t1.png"]["status"] == "coverage_incomplete"
    assert rows["t1.png"]["missing_pixels"] == 1
    assert rows["t1.png"]["eligible_pixels"] == int(truth.rows[0].eligible.sum())
    assert evaluation.evaluation_provenance["status"] == "incomplete"
    assert evaluation.run_provenance["status"] == "incomplete"
    assert (out / "summary.json").is_file()
    assert not (out / "metrics.csv").exists()
    assert not (out / "per_object_coverage.csv").exists()
    # Missing prediction rows also belong to the incomplete inventory.
    missing_root = tmp_path / "missing-row"
    missing_truth = write_csv(
        tmp_path / "missing.csv",
        ["image", "annotation_status"],
        [["t1.png", "complete"], ["t2.png", "complete"]],
    )
    truth_missing = load_exemplar_truth(
        missing_truth,
        tmp_path / "truth.coco.json",
        categories=("Head",),
    )
    missing_product = write_exemplar_product(
        missing_root,
        _manifest(counts_declaration=None),
        [_record("t1.png", labels=truth_t1.astype(np.uint8))],
    )
    missing = evaluate_exemplar_product(
        missing_product,
        truth_missing,
        counts_reference=None,
        counts_reference_semantics=None,
        out_dir=tmp_path / "missing-eval",
    )
    assert missing.status == "incomplete"
    assert missing.summary["missing"] == ["t2.png"]
    missing_rows = {row["image_key"]: row for row in missing.per_image}
    assert missing_rows["t2.png"]["status"] == "missing"
    assert missing_rows["t2.png"]["eligible_pixels"] > 0
    assert missing_rows["t2.png"]["supported_pixels"] == 0


def test_crop_and_megaregion_counts_from_product_exports() -> None:
    from types import SimpleNamespace

    from otuformer.downstream.segment.exemplar.evaluation import _crop_export_metrics

    record = SimpleNamespace(
        exports={
            "crops": [
                {
                    "component_id": "component-0001",
                    "megaregion_id": "megaregion-0001",
                    "path": "crops/a-megaregion-0001.png",
                    "offset_x": 0,
                    "offset_y": 0,
                    "sheet_bbox_xywh": [0, 0, 2, 2],
                },
                {
                    "component_id": "component-0002",
                    "megaregion_id": "megaregion-0001",
                    "path": "crops/a-megaregion-0001.png",
                    "offset_x": 0,
                    "offset_y": 0,
                    "sheet_bbox_xywh": [1, 1, 2, 2],
                },
                {
                    "component_id": "component-0003",
                    "megaregion_id": "megaregion-0002",
                    "path": "crops/a-megaregion-0002.png",
                    "offset_x": 20,
                    "offset_y": 20,
                    "sheet_bbox_xywh": [0, 0, 2, 2],
                },
            ]
        },
        components=(),
    )
    assert _crop_export_metrics(
        record, {"output_settings": {"megaregion_distance_px": 5.0}}
    ) == (2, 2, 5.0)
