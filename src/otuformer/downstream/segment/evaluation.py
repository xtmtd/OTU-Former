"""Offline semantic/discovery evaluation from published products.

Only the explicit truth list is evaluated; every truth image must have a
successful prediction, and a truth-valid pixel without prediction support makes
formal coverage incomplete instead of shrinking the denominator. Pixel metrics
are accumulated across the split, boundaries follow the documented inner-edge
protocol, and official COCO AP runs on the published scored regions.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .artifacts import PredictionProduct, PRODUCT_FORMAT, open_predictions
from .metrics import (
    band_width,
    boundary_band,
    boundary_surface,
    hd95,
    pixel_confusion,
    preflight_dense_metrics,
    summarize_confusion,
)
from .records import ClassSchema, SegmentSelection, category_ids
from .regions import extract_regions, group_regions

__all__ = [
    "boundary_statistics",
    "evaluate_product",
    "per_object_coverage",
]

_SUPPORTED_PRODUCT_TASKS = ("semantic", "discovery")

# Identity/coverage, pixel overlap, foreground errors, boundaries, then counts.
_CSV_ATTRIBUTE_ORDER = {
    "metrics.csv": """
        class_count connectivity truth_images prediction_images eligible_pixels
        foreground_miou foreground_mdice pixel_accuracy
        foreground_false_negative foreground_false_positive foreground_fn_share
        boundary_tolerance_px boundary_iou_band_px foreground_boundary_iou
        foreground_boundary_iou_median foreground_boundary_images
        foreground_hd95_median_px foreground_hd95_images
        count_kind count_reference count_samples count_mae count_mean_signed_error
        count_exact_rate confirmed_empty_images confirmed_empty_foreground_rate
    """.split(),
    "per_image.csv": """
        image_key status width height eligible_pixels truth_foreground prediction_foreground
        foreground_miou foreground_mdice pixel_accuracy false_negative false_positive fn_share
        boundary_tolerance_px boundary_truth boundary_predicted boundary_truth_hits
        boundary_predicted_hits boundary_precision boundary_recall boundary_f1
        boundary_iou_band_px boundary_iou hd95_px
        region_count candidate_count megaregion_count megaregion_distance_px count_kind
        count_reference truth_empty prediction_empty confirmed_empty
    """.split(),
    "per_class.csv": """
        class_id class_name support predicted iou dice precision recall
        false_negative false_positive boundary_precision boundary_recall boundary_f1
        boundary_iou hd95_px hd95_images
    """.split(),
}


def _write_csv(path: Path, columns: list[str], rows: list[Mapping[str, Any]]) -> None:
    order = _CSV_ATTRIBUTE_ORDER.get(path.name, [])
    if path.name == "metrics.csv":
        rank = {name: index for index, name in enumerate(order)}
        rows = sorted(rows, key=lambda row: rank.get(str(row["metric"]), len(rank)))
    elif order:
        columns = [name for name in order if name in columns] + [name for name in columns if name not in order]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    path.write_text(buffer.getvalue(), encoding="utf-8")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(dict(payload), sort_keys=True, allow_nan=False), encoding="utf-8"
    )


def _grid_neighbours(mask: np.ndarray) -> list[np.ndarray]:
    up = np.zeros_like(mask)
    down = np.zeros_like(mask)
    left = np.zeros_like(mask)
    right = np.zeros_like(mask)
    up[1:, :] = mask[:-1, :]
    down[:-1, :] = mask[1:, :]
    left[:, 1:] = mask[:, :-1]
    right[:, :-1] = mask[:, 1:]
    return [up, down, left, right]


def _inner_boundary(labels: np.ndarray, eligible: np.ndarray, class_id: int) -> np.ndarray:
    inside = eligible & (labels == class_id)
    outside = eligible & (labels != class_id)
    boundary = np.zeros_like(inside)
    for neighbour in _grid_neighbours(outside):
        boundary |= inside & neighbour
    return boundary


def _distance(mask: np.ndarray) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt

    return distance_transform_edt(~mask)


def _tolerance(width: int, height: int, explicit: int | None) -> int:
    if explicit is not None:
        if int(explicit) <= 0:
            raise ValueError("boundary_tolerance_px must be positive")
        return int(explicit)
    import math

    return max(1, int(np.floor(0.0025 * math.hypot(width, height) + 0.5)))


def boundary_statistics(
    truth: np.ndarray,
    predicted: np.ndarray,
    eligible: np.ndarray,
    *,
    class_count: int,
    tolerance: int,
) -> dict[int, dict[str, int]]:
    """Per-class inner-boundary hits/eligibles for one image."""
    truth = np.asarray(truth)
    predicted = np.asarray(predicted)
    eligible = np.asarray(eligible)
    void = ~eligible
    void_distance = _distance(void) if void.any() else None
    stats: dict[int, dict[str, int]] = {}
    for class_id in range(1, class_count):
        truth_boundary = _inner_boundary(truth, eligible, class_id)
        predicted_boundary = _inner_boundary(predicted, np.ones_like(eligible), class_id)
        if void_distance is not None:
            keep = void_distance > tolerance
            truth_boundary &= keep
            predicted_boundary &= keep
        truth_hits = int(
            (truth_boundary & (_distance(predicted_boundary) <= tolerance)).sum()
        ) if predicted_boundary.any() else 0
        predicted_hits = int(
            (predicted_boundary & (_distance(truth_boundary) <= tolerance)).sum()
        ) if truth_boundary.any() else 0
        stats[class_id] = {
            "truth": int(truth_boundary.sum()),
            "predicted": int(predicted_boundary.sum()),
            "truth_hits": truth_hits,
            "predicted_hits": predicted_hits,
        }
    return stats


def _boundary_summary(
    totals: Mapping[int, Mapping[str, int]], class_count: int, tolerance: int
) -> dict[int, dict[str, Any]]:
    summary: dict[int, dict[str, Any]] = {}
    for class_id in range(1, class_count):
        entry = totals.get(class_id, {})
        truth = int(entry.get("truth", 0))
        predicted = int(entry.get("predicted", 0))
        truth_hits = int(entry.get("truth_hits", 0))
        predicted_hits = int(entry.get("predicted_hits", 0))
        recall = truth_hits / truth if truth else None
        precision = predicted_hits / predicted if predicted else None
        if truth == 0 and predicted == 0:
            f1 = None
        elif truth == 0 or predicted == 0:
            f1 = 0.0
        elif truth_hits == 0:
            f1 = 0.0
        else:
            f1 = float(
                2 * (precision or 0.0) * (recall or 0.0)
                / max(1e-12, (precision or 0.0) + (recall or 0.0))
            )
        summary[class_id] = {
            "tolerance_px": int(tolerance),
            "boundary_truth": truth,
            "boundary_predicted": predicted,
            "boundary_matched": predicted_hits,
            "boundary_truth_matched": truth_hits,
            "boundary_precision": precision,
            "boundary_recall": recall,
            "boundary_f1": f1,
        }
    return summary


def _boundary_band(mask: np.ndarray, width: int) -> np.ndarray:
    """Shared Boundary IoU band helper (see segment.metrics)."""
    return boundary_band(mask, width)


def _band_width(width: int, height: int) -> int:
    """Shared Boundary IoU band width (see segment.metrics)."""
    return band_width(width, height)


def _hd95(truth_band: np.ndarray, predicted_band: np.ndarray) -> float | None:
    """Shared HD95 helper (see segment.metrics)."""
    return hd95(truth_band, predicted_band)


def surface_statistics(
    truth: np.ndarray,
    predicted: np.ndarray,
    eligible: np.ndarray,
    *,
    class_count: int,
    band_px: int,
) -> dict[int, dict[str, Any]]:
    """Shared per-class Boundary IoU/HD95 helper (see segment.metrics)."""
    return boundary_surface(
        truth, predicted, eligible, class_count=class_count, band_px=band_px
    )


def _mask_for(annotation: Mapping[str, Any], width: int, height: int) -> np.ndarray:
    from ...data.masks import decode_instance_mask

    return decode_instance_mask(dict(annotation), width, height).astype(bool)


def per_object_coverage(
    truth_annotations: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]],
    labels: np.ndarray,
    support: np.ndarray,
    *,
    schema: ClassSchema,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """Per-truth-instance coverage by the matching-class predicted union."""
    labels = np.asarray(labels)
    support = np.asarray(support)
    rows: list[dict[str, Any]] = []
    for annotation in truth_annotations:
        class_id = _class_for(annotation, schema)
        if class_id is None:
            continue
        visible = _mask_for(annotation, width, height)
        area = int(visible.sum())
        if area == 0:
            rows.append(
                {
                    "annotation_id": annotation.get("id"),
                    "class_id": class_id,
                    "visible_area": 0,
                    "coverage": None,
                    "reason": "zero_visible_area",
                }
            )
            continue
        rows.append(
            {
                "annotation_id": annotation.get("id"),
                "class_id": class_id,
                "visible_area": area,
                "coverage": float((visible & support & (labels == class_id)).sum()) / area,
                "reason": "",
            }
        )
    return rows


def _class_for(annotation: Mapping[str, Any], schema: ClassSchema) -> int | None:
    try:
        return schema.source_ids.index(int(annotation.get("category_id"))) + 1
    except ValueError:
        return None


def preflight_evaluation(
    product: PredictionProduct, truth: SegmentSelection, *, connectivity: int | None = None,
    boundary_tolerance_px: int | None = None, counts_reference: str | None = None,
    categories: tuple[str, ...] = (),
) -> dict[str, dict[str, int]]:
    """Verify inputs and collect all support gaps before replacing a report."""
    category_ids(product.schema, categories)
    preflight_dense_metrics(product.schema.class_count)
    if product.schema.names != truth.schema.names and not (
        product.task == "discovery" and len(product.schema.names) == len(truth.schema.names) == 1
    ):
        raise ValueError("prediction and truth class names disagree")
    if connectivity is not None and connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    coverage_counts = {}
    available = set(product.keys)
    for row in truth.rows:
        _tolerance(row.width, row.height, boundary_tolerance_px)
        if counts_reference:
            text = (row.metadata.get(counts_reference) or "").strip()
            if text and (not np.isfinite(float(text)) or float(text) < 0):
                raise ValueError("count references must be finite and nonnegative")
        from .targets import build_truth

        eligible = np.asarray(build_truth(row, truth.schema).eligible)
        eligible_pixels = int(eligible.sum())
        supported_pixels = 0
        if row.image_key in available:
            prediction = product.read(row.image_key)
            if prediction.labels.shape != (row.height, row.width):
                raise ValueError("prediction and truth image dimensions disagree")
            supported_pixels = int((eligible & prediction.support).sum())
        coverage_counts[row.image_key] = {
            "eligible": eligible_pixels,
            "supported": supported_pixels,
            "missing": eligible_pixels - supported_pixels,
        }
    return coverage_counts


def evaluate_product(
    product: PredictionProduct | Path,
    truth: SegmentSelection,
    *,
    connectivity: int | None = None,
    boundary_tolerance_px: int | None = None,
    out_dir: Path,
    counts_reference: str | None = None,
    categories: tuple[str, ...] = (),
) -> Mapping[str, Any]:
    """Evaluate a finalized prediction product against the explicit truth list."""
    if isinstance(product, Path):
        product = open_predictions(product)
    if not isinstance(product, PredictionProduct):
        raise ValueError("evaluate_product needs an opened prediction product")
    coverage_counts = preflight_evaluation(product, truth, connectivity=connectivity,
                                        boundary_tolerance_px=boundary_tolerance_px, counts_reference=counts_reference,
                                        categories=categories)
    selected_ids = category_ids(product.schema, categories)
    selected_names = [product.schema.name_for(i) for i in selected_ids]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reconciled = False
    if product.schema.names != truth.schema.names:
        # Discovery is class-agnostic: its single foreground channel maps onto
        # the single verified reference class. Semantic products must match names.
        if (
            product.task == "discovery"
            and len(product.schema.names) == 1
            and len(truth.schema.names) == 1
        ):
            reconciled = True
        else:
            raise ValueError(
                "prediction and truth class names disagree; reconcile them "
                "explicitly by name before scoring"
            )
    preflight_dense_metrics(product.schema.class_count)
    truth_keys = [row.image_key for row in truth.rows]
    available = set(product.keys)
    missing = [key for key in truth_keys if key not in available]
    resolved_connectivity = connectivity
    if resolved_connectivity is None:
        stored = (product.manifest.get("provenance") or {}).get("connectivity")
        resolved_connectivity = 8 if stored is None else int(stored)
    if resolved_connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    has_custom_void = any(row.void_snapshot is not None for row in truth.rows)
    provenance = {
        "product": {
            "format": PRODUCT_FORMAT,
            "task": product.task,
            "status": product.status,
            "class_map": dict(product.schema.to_json()),
        },
        "truth": dict(truth.identity),
        "report_categories": selected_names,
        "prediction_retained_categories": (product.manifest.get("provenance") or {}).get("retained_categories", list(product.schema.names)),
        "pixel_accuracy_scope": "full_schema",
        "count_reference_scope": selected_names,
        "connectivity": resolved_connectivity,
        "boundary_tolerance_px": boundary_tolerance_px,
        "counts_reference": counts_reference,
        "images": truth_keys,
    }
    removed = sorted(set(selected_names) - set(provenance["prediction_retained_categories"]))
    provenance["report_categories_removed_by_prediction"] = removed
    if removed:
        print(f"[Warning] Report includes categories removed by prediction: {removed}; metrics describe the filtered product, not the original model for these classes.")
    _write_json(out_dir / "run_provenance.json", provenance)
    if missing or any(entry["missing"] for entry in coverage_counts.values()):
        _write_incomplete(out_dir, product, truth_keys, missing, resolved_connectivity, coverage=coverage_counts)
        return {
            "status": "incomplete",
            "reason": "prediction_coverage_missing" if any(coverage_counts[key]["missing"] for key in available if key in coverage_counts) else "prediction_missing",
            "missing": missing,
            "eligible_pixels": sum(entry["eligible"] for entry in coverage_counts.values()),
            "supported_pixels": sum(entry["supported"] for entry in coverage_counts.values()),
            "missing_pixels": sum(entry["missing"] for entry in coverage_counts.values()),
            "coverage": coverage_counts,
            "requested": len(truth_keys),
            "available": len(truth_keys) - len(missing),
        }

    class_count = product.schema.class_count
    everything = np.zeros((class_count, class_count), dtype=np.int64)
    boundary_totals: dict[int, dict[str, int]] = {}
    surface_totals: dict[int, dict[str, int]] = {}
    surface_medians: dict[int, list[float]] = {}
    foreground_boundary_ious: list[float] = []
    hd95_values: list[float] = []
    per_image: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    count_pairs: list[tuple[float, float]] = []
    per_image_boundaries: list[dict[str, Any]] = []
    from ...utils.progress import progress

    for row in progress(truth.rows, desc="Segment evaluate", unit="image"):
        prediction = product.read(row.image_key)
        labels = np.asarray(prediction.labels)
        support = np.asarray(prediction.support)
        from .targets import build_truth

        semantic_truth = build_truth(row, truth.schema)
        eligible = np.asarray(semantic_truth.eligible)
        if labels.shape != eligible.shape:
            raise ValueError(
                f"prediction {labels.shape} and truth {eligible.shape} disagree"
            )
        predicted = np.where(support, labels, 0)
        counts = pixel_confusion(
            semantic_truth.labels, predicted, eligible, class_count=class_count
        )
        everything += counts
        selected_predicted = np.where(np.isin(predicted, selected_ids), predicted, 0)
        selected_truth = np.where(np.isin(semantic_truth.labels, selected_ids), semantic_truth.labels, 0)
        tolerance = _tolerance(
            row.width, row.height, boundary_tolerance_px
        )
        stats = boundary_statistics(
            semantic_truth.labels,
            predicted,
            eligible,
            class_count=class_count,
            tolerance=tolerance,
        )
        stats = {key: value for key, value in stats.items() if key in selected_ids}
        for class_id, entry in stats.items():
            bucket = boundary_totals.setdefault(
                class_id,
                {"truth": 0, "predicted": 0, "truth_hits": 0, "predicted_hits": 0},
            )
            for key in bucket:
                bucket[key] += int(entry[key])
        foreground_boundaries = {name: sum(int(entry[name]) for entry in stats.values())
                                 for name in ("truth", "predicted", "truth_hits", "predicted_hits")}
        band_px = _band_width(row.width, row.height)
        surfaces = surface_statistics(
            semantic_truth.labels, predicted, eligible, class_count=class_count, band_px=band_px
        )
        surfaces = {key: value for key, value in surfaces.items() if key in selected_ids}
        for class_id, entry in surfaces.items():
            bucket = surface_totals.setdefault(class_id, {"intersection": 0, "union": 0})
            bucket["intersection"] += int(entry["intersection"])
            bucket["union"] += int(entry["union"])
            if entry["hd95_px"] is not None:
                surface_medians.setdefault(class_id, []).append(float(entry["hd95_px"]))
        image_intersection = sum(int(entry["intersection"]) for entry in surfaces.values())
        image_union = sum(int(entry["union"]) for entry in surfaces.values())
        image_boundary_iou = (
            image_intersection / image_union if image_union else None
        )
        if image_boundary_iou is not None:
            foreground_boundary_ious.append(image_boundary_iou)
        defined = [float(entry["hd95_px"]) for entry in surfaces.values() if entry["hd95_px"] is not None]
        image_hd95 = max(defined) if defined else None
        if image_hd95 is not None:
            hd95_values.append(image_hd95)
        rest_ids = tuple(i for i in range(class_count) if i not in selected_ids)
        false_negative = int(counts[np.ix_(selected_ids, rest_ids)].sum())
        false_positive = int(counts[np.ix_(rest_ids, selected_ids)].sum())
        error_pixels = false_negative + false_positive
        for class_id, entry in stats.items():
            per_image_boundaries.append({"image_key": row.image_key, "class_id": class_id,
                                         "boundary_tolerance_px": tolerance, **entry})
        summary = summarize_confusion(counts, foreground_ids=selected_ids)
        # Annotation -> channel mapping uses the verified truth schema; the
        # product schema supplies only the output channel order (same names).
        coverage = per_object_coverage(
            row.annotations,
            predicted,
            support,
            schema=truth.schema,
            width=row.width,
            height=row.height,
        )
        for item in coverage:
            if item["class_id"] not in selected_ids:
                continue
            coverage_rows.append({"image_key": row.image_key, **item})
        regions = extract_regions(
            selected_predicted, support, probabilities=None, connectivity=resolved_connectivity
        )
        distance_px = float(product.index[row.image_key].get(
            "megaregion_distance_px", (product.manifest.get("provenance") or {}).get("megaregion_distance_px", 5.0)
        ))
        megaregion_count = len(group_regions(
            prediction.objects if product.task == "discovery" else regions,
            distance_px=distance_px,
        ))
        reference = None
        if counts_reference:
            text = (row.metadata.get(counts_reference) or "").strip()
            if text:
                reference = float(text)
        candidate_count = len(prediction.objects) if product.task == "discovery" else None
        predicted_count = candidate_count if product.task == "discovery" else len(regions)
        if reference is not None:
            count_pairs.append((float(predicted_count), reference))
        per_image.append(
            {
                "image_key": row.image_key,
                "status": "success",
                "width": row.width,
                "height": row.height,
                "foreground_miou": summary["foreground_miou"],
                "foreground_mdice": summary["foreground_mdice"],
                "pixel_accuracy": summary["pixel_accuracy"],
                "eligible_pixels": int(eligible.sum()),
                "prediction_foreground": int(((selected_predicted > 0) & support).sum()),
                "truth_foreground": int(
                    ((selected_truth > 0) & eligible).sum()
                ),
                "region_count": len(regions),
                "candidate_count": candidate_count,
                "megaregion_count": megaregion_count,
                "megaregion_distance_px": distance_px,
                "count_kind": "candidate_count" if product.task == "discovery" else "region_count",
                "boundary_tolerance_px": tolerance,
                **{f"boundary_{name}": value for name, value in foreground_boundaries.items()},
                "boundary_iou": image_boundary_iou,
                "boundary_iou_band_px": band_px,
                "hd95_px": image_hd95,
                "false_negative": false_negative,
                "false_positive": false_positive,
                "fn_share": false_negative / error_pixels if error_pixels else None,
                "truth_empty": not bool(((selected_truth > 0) & eligible).any()),
                "prediction_empty": not bool(((selected_predicted > 0) & support).any()),
                "confirmed_empty": str(row.metadata.get("confirmed_empty", "")).strip().lower() in ("1", "true", "yes", "y", "t"),
                "count_reference": reference,
            }
        )

    summary = summarize_confusion(everything, foreground_ids=selected_ids)
    class_names = ["background", *product.schema.names]
    per_class_rows = []
    boundaries = _boundary_summary(
        boundary_totals,
        class_count,
        _tolerance(1, 1, boundary_tolerance_px) if boundary_tolerance_px else 1,
    )
    for entry in summary["per_class"]:
        class_id = entry["class_id"]
        if class_id and class_id not in selected_ids:
            continue
        boundary = boundaries.get(class_id, {})
        surface = surface_totals.get(class_id, {})
        surface_union = int(surface.get("union", 0))
        hd95 = surface_medians.get(class_id, [])
        per_class_rows.append(
            {
                "class_id": class_id,
                "class_name": class_names[class_id],
                "support": entry["support"],
                "predicted": entry["predicted"],
                "iou": entry["iou"],
                "dice": entry["dice"],
                "precision": entry["precision"],
                "recall": entry["recall"],
                "false_negative": int(everything[class_id, rest_ids].sum()) if class_id else None,
                "false_positive": int(everything[rest_ids, class_id].sum()) if class_id else None,
                "boundary_precision": boundary.get("boundary_precision"),
                "boundary_recall": boundary.get("boundary_recall"),
                "boundary_f1": boundary.get("boundary_f1"),
                "boundary_iou": (
                    int(surface.get("intersection", 0)) / surface_union
                    if surface_union
                    else None
                ),
                "hd95_px": float(np.median(hd95)) if hd95 else None,
                "hd95_images": len(hd95),
            }
        )
    counts_metrics: dict[str, Any] = {"count_reference": counts_reference or "N/A"}
    if count_pairs:
        predicted_values = np.array([pair[0] for pair in count_pairs])
        reference_values = np.array([pair[1] for pair in count_pairs])
        errors = predicted_values - reference_values
        counts_metrics.update(
            {
                "count_samples": int(len(count_pairs)),
                "count_mae": float(np.abs(errors).mean()),
                "count_mean_signed_error": float(errors.mean()),
                "count_exact_rate": float((errors == 0).mean()),
            }
        )
    else:
        counts_metrics["reason"] = "no matching count reference in the truth selection"
    _write_csv(
        out_dir / "per_class.csv",
        list(per_class_rows[0].keys()),
        per_class_rows,
    )
    _write_csv(
        out_dir / "per_image.csv",
        list(per_image[0].keys()),
        per_image,
    )
    _write_csv(out_dir / "per_image_boundaries.csv",
               ["image_key", "class_id", "boundary_tolerance_px", "truth", "predicted", "truth_hits", "predicted_hits"],
               per_image_boundaries)
    _write_csv(
        out_dir / "per_object_coverage.csv",
        ["image_key", "annotation_id", "class_id", "visible_area", "coverage", "reason"],
        coverage_rows,
    )
    pooled_boundary_intersection = sum(
        int(entry.get("intersection", 0)) for entry in surface_totals.values()
    )
    pooled_boundary_union = sum(
        int(entry.get("union", 0)) for entry in surface_totals.values()
    )
    foreground_false_negative = int(everything[np.ix_(selected_ids, rest_ids)].sum())
    foreground_false_positive = int(everything[np.ix_(rest_ids, selected_ids)].sum())
    foreground_errors = foreground_false_negative + foreground_false_positive
    boundary_metrics = {
        "foreground_boundary_iou": (
            pooled_boundary_intersection / pooled_boundary_union
            if pooled_boundary_union
            else None
        ),
        "foreground_boundary_iou_median": (
            float(np.median(foreground_boundary_ious)) if foreground_boundary_ious else None
        ),
        "foreground_boundary_images": len(foreground_boundary_ious),
        "foreground_hd95_median_px": float(np.median(hd95_values)) if hd95_values else None,
        "foreground_hd95_images": len(hd95_values),
        "foreground_false_negative": foreground_false_negative,
        "foreground_false_positive": foreground_false_positive,
        "foreground_fn_share": (
            foreground_false_negative / foreground_errors if foreground_errors else None
        ),
    }
    band_median = int(np.median([int(row["boundary_iou_band_px"]) for row in per_image])) if per_image else None
    _write_csv(
        out_dir / "metrics.csv",
        ["metric", "value"],
        [
            {"metric": "foreground_miou", "value": summary["foreground_miou"]},
            {"metric": "foreground_mdice", "value": summary["foreground_mdice"]},
            {"metric": "foreground_boundary_iou", "value": boundary_metrics["foreground_boundary_iou"]},
            {"metric": "foreground_boundary_iou_median", "value": boundary_metrics["foreground_boundary_iou_median"]},
            {"metric": "foreground_boundary_images", "value": boundary_metrics["foreground_boundary_images"]},
            {"metric": "foreground_hd95_median_px", "value": boundary_metrics["foreground_hd95_median_px"]},
            {"metric": "foreground_hd95_images", "value": boundary_metrics["foreground_hd95_images"]},
            {"metric": "foreground_false_negative", "value": boundary_metrics["foreground_false_negative"]},
            {"metric": "foreground_false_positive", "value": boundary_metrics["foreground_false_positive"]},
            {"metric": "foreground_fn_share", "value": boundary_metrics["foreground_fn_share"]},
            {"metric": "pixel_accuracy", "value": summary["pixel_accuracy"]},
            {"metric": "eligible_pixels", "value": summary["eligible_pixels"]},
            {"metric": "class_count", "value": summary["class_count"]},
            {"metric": "connectivity", "value": resolved_connectivity},
            {"metric": "boundary_tolerance_px", "value": boundary_tolerance_px},
            {"metric": "boundary_iou_band_px", "value": band_median},
            {"metric": "truth_images", "value": len(truth_keys)},
            {"metric": "prediction_images", "value": len(product.keys)},
            {"metric": "confirmed_empty_images", "value": sum(row["confirmed_empty"] for row in per_image)},
            {"metric": "confirmed_empty_foreground_rate", "value": (
                sum(row["confirmed_empty"] and not row["prediction_empty"] for row in per_image)
                / sum(row["confirmed_empty"] for row in per_image)
                if any(row["confirmed_empty"] for row in per_image) else None)},
            {"metric": "count_kind", "value": "candidate_count" if product.task == "discovery" else "region_count"},
            {"metric": "count_reference", "value": counts_reference},
            {"metric": "count_samples", "value": len(count_pairs)},
            {"metric": "count_mae", "value": counts_metrics.get("count_mae")},
            {
                "metric": "count_mean_signed_error",
                "value": counts_metrics.get("count_mean_signed_error"),
            },
            {"metric": "count_exact_rate", "value": counts_metrics.get("count_exact_rate")},
        ],
    )
    matrix = np.asarray(summary["counts"], dtype=np.float64)
    rows_with_truth = matrix.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        normalized = np.where(
            rows_with_truth[:, None] > 0,
            matrix / rows_with_truth[:, None],
            np.nan,
        )
    _write_csv(
        out_dir / "confusion_matrix.csv",
        ["truth\\prediction", *class_names],
        [
            {
                "truth\\prediction": class_names[index],
                **{class_names[column]: int(matrix[index, column]) for column in range(class_count)},
            }
            for index in range(class_count)
        ],
    )
    _write_csv(
        out_dir / "confusion_matrix_normalized.csv",
        ["truth\\prediction", *class_names],
        [
            {
                "truth\\prediction": class_names[index],
                **{
                    class_names[column]: (
                        None if np.isnan(normalized[index, column]) else float(normalized[index, column])
                    )
                    for column in range(class_count)
                },
            }
            for index in range(class_count)
        ],
    )
    from ...utils.confusion import render_confusion_matrix

    render_confusion_matrix(
        out_dir / "confusion.pdf",
        class_names,
        normalized,
        title="Row-normalized confusion matrix (known truth)",
        bounded=True,
    )
    coco = _coco_metrics(product, truth, out_dir, has_custom_void=has_custom_void, selected_ids=selected_ids)
    _write_csv(
        out_dir / "coco_metrics.csv",
        ["metric", "value", "reason"],
        coco["rows"],
    )
    _write_json(
        out_dir / "summary.json",
        {
            "status": "complete",
            "metrics": {
                "foreground_miou": summary["foreground_miou"],
                "foreground_mdice": summary["foreground_mdice"],
                "pixel_accuracy": summary["pixel_accuracy"],
                **boundary_metrics,
                **{key: value for key, value in counts_metrics.items() if key.startswith("count_")},
            },
            "report_categories": selected_names,
            "pixel_accuracy_scope": "full_schema",
            "counts": counts_metrics,
            "coco": {"status": coco["status"], "reason": coco.get("reason")},
            "connectivity": resolved_connectivity,
            "images": truth_keys,
        },
    )
    return {
        "status": "complete",
        "metrics": summary,
        "per_class": per_class_rows,
        "per_image": per_image,
        "counts": counts_metrics,
        "boundaries": boundaries,
        "coco": coco["status"],
    }


def _write_incomplete(
    out_dir: Path,
    product: PredictionProduct,
    truth_keys: list[str],
    missing: list[str],
    connectivity: int,
    *,
    coverage: Mapping[str, Any] | None = None,
) -> None:
    coverage = dict(coverage or {})
    rows = [
        {
            "image_key": key,
            "status": "missing" if key in missing else "coverage_incomplete" if coverage.get(key, {}).get("missing", 0) else "available",
            "eligible_pixels": coverage.get(key, {}).get("eligible"),
            "supported_pixels": coverage.get(key, {}).get("supported"),
            "missing_pixels": coverage.get(key, {}).get("missing"),
        }
        for key in truth_keys
    ]
    _write_csv(out_dir / "per_image.csv", ["image_key", "status", "eligible_pixels", "supported_pixels", "missing_pixels"], rows)
    _write_json(
        out_dir / "summary.json",
        {
            "status": "incomplete",
            "missing": missing,
            "requested": len(truth_keys),
            "available": len(truth_keys) - len(missing),
            "connectivity": connectivity,
            "coverage": coverage,
            "coverage_incomplete_images": sum(key not in missing and entry["missing"] > 0 for key, entry in coverage.items()),
            "covered_images": sum(key not in missing and entry["missing"] == 0 for key, entry in coverage.items()),
            "eligible_pixels": sum(entry["eligible"] for entry in coverage.values()),
            "supported_pixels": sum(entry["supported"] for entry in coverage.values()),
            "missing_pixels": sum(entry["missing"] for entry in coverage.values()),
            "formal_metrics": "not reported for a reduced subset",
        },
    )


def _coco_metrics(
    product: PredictionProduct,
    truth: SegmentSelection,
    out_dir: Path,
    *,
    has_custom_void: bool,
    selected_ids: tuple[int, ...],
) -> dict[str, Any]:
    if has_custom_void:
        return {
            "status": "N/A",
            "reason": "custom void makes instance truth unknown; official AP is inapplicable",
            "rows": [
                {"metric": "AP_segm", "value": "N/A", "reason": "custom void"},
            ],
        }
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except Exception:  # noqa: BLE001 - optional dependency
        return {
            "status": "N/A",
            "reason": "pycocotools is not installed",
            "rows": [{"metric": "AP_segm", "value": "N/A", "reason": "missing dependency"}],
        }
    image_ids = {row.image_key: index + 1 for index, row in enumerate(truth.rows)}
    # Category ids must come from the evaluated COCO source (the verified truth
    # schema), not from whatever ids the product's source once used.
    category_ids = {
        class_id: int(source_id)
        for class_id, source_id in enumerate(truth.schema.source_ids, start=1)
        if class_id in selected_ids
    }
    ground_truth = {
        "images": [
            {
                "id": image_ids[row.image_key],
                "file_name": row.image_key,
                "width": int(row.width),
                "height": int(row.height),
            }
            for row in truth.rows
        ],
        "categories": [
            {"id": category, "name": product.schema.name_for(class_id)}
            for class_id, category in category_ids.items()
        ],
        "annotations": [],
    }
    id_map: list[dict[str, Any]] = []
    next_id = 1
    for row in truth.rows:
        for annotation in row.annotations:
            class_id = _class_for(annotation, truth.schema)
            if class_id not in category_ids:
                continue
            if "segmentation" not in annotation:
                continue
            id_map.append(
                {
                    "source_annotation_id": annotation.get("id"),
                    "image_key": row.image_key,
                    "annotation_id": next_id,
                }
            )
            ground_truth["annotations"].append(
                {
                    "id": next_id,
                    "image_id": image_ids[row.image_key],
                    "category_id": category_ids[class_id],
                    "segmentation": annotation["segmentation"],
                    "area": float(annotation.get("area") or 0.0),
                    "bbox": list(annotation.get("bbox") or [0, 0, 0, 0]),
                    "iscrowd": int(annotation.get("iscrowd") or 0),
                }
            )
            next_id += 1
    import contextlib
    import io as _io
    import tempfile

    handler = tempfile.NamedTemporaryFile(
        "w", suffix=".json", delete=False, encoding="utf-8"
    )
    try:
        json.dump(ground_truth, handler)
        handler.close()
        with contextlib.redirect_stdout(_io.StringIO()):
            dataset = COCO(handler.name)
            detections = []
            for row in truth.rows:
                prediction = product.read(row.image_key)
                for obj in prediction.objects:
                    class_id = int(obj.class_id)
                    if class_id not in category_ids:
                        continue
                    detections.append(
                        {
                            "image_id": image_ids[row.image_key],
                            "category_id": category_ids[class_id],
                            "segmentation": dict(obj.mask_rle),
                            "score": float(obj.score),
                        }
                    )
            if detections:
                result = dataset.loadRes(detections)
            else:
                # pycocotools' loadRes indexes the first detection, so an empty
                # COCO result object is built directly instead of crashing.
                result = COCO()
                result.dataset = {
                    "images": dataset.dataset["images"],
                    "categories": dataset.dataset["categories"],
                    "annotations": [],
                }
                result.createIndex()
            evaluator = COCOeval(dataset, result, iouType="segm")
            evaluator.params.maxDets = [1, 10, 100]
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
            ap = float(evaluator.stats[0])
            ap50 = float(evaluator.stats[1])
            ap75 = float(evaluator.stats[2])
            ap_small = float(evaluator.stats[3])
            all_stats = [float(value) for value in evaluator.stats]
    finally:
        Path(handler.name).unlink(missing_ok=True)
    _write_json(
        out_dir / "coco_id_map.json",
        {"annotations": id_map, "max_dets": [1, 10, 100], "iou_type": "segm",
         "area_ranges": evaluator.params.areaRng, "area_labels": evaluator.params.areaRngLbl},

    )
    def _value(metric: float) -> Any:
        return "N/A" if metric < 0 else metric

    rows = [
        {"metric": "AP_segm", "value": _value(ap), "reason": "" if ap >= 0 else "unavailable"},
        {"metric": "AP50_segm", "value": _value(ap50), "reason": "" if ap50 >= 0 else "unavailable"},
        {"metric": "AP75_segm", "value": _value(ap75), "reason": "" if ap75 >= 0 else "unavailable"},
        {"metric": "AP_small_segm", "value": _value(ap_small), "reason": "" if ap_small >= 0 else "unavailable"},
    ]
    names = ["AP_medium_segm", "AP_large_segm", "AR1_segm", "AR10_segm",
             "AR100_segm", "AR_small_segm", "AR_medium_segm", "AR_large_segm"]
    rows.extend({"metric": name, "value": _value(value), "reason": "" if value >= 0 else "unavailable"}
                for name, value in zip(names, all_stats[4:]))
    rows.append({"metric": "maxDets", "value": "1,10,100", "reason": ""})
    provenance_path = out_dir / "run_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["coco"] = {"annotation_id_map": id_map, "max_dets": [1, 10, 100],
                          "report_categories": [product.schema.name_for(i) for i in selected_ids],
                          "area_ranges": evaluator.params.areaRng, "iou_type": "segm"}
    _write_json(provenance_path, provenance)
    status = "N/A" if ap < 0 else "reported"
    return {"status": status, "rows": rows}
