"""Optional truth and offline evaluation for region-discovery prediction products."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

from ....data.coco import CocoSourceError, index_coco, load_coco_source
from ....data.paths import normalize_key
from ..artifacts import open_predictions
from ..inputs import (
    SegmentInputError,
    _category_schema,
    _flag,
    _read_csv,
    _void_mask,
)
from ..records import ClassSchema, RunOutcome, SegmentRow
from ..runtime import EXIT_COMPLETE, EXIT_PARTIAL
from ..targets import build_truth

__all__ = [
    "RegionTruthRow",
    "RegionTruthSelection",
    "clustering_scores",
    "evaluate_regions",
    "load_region_truth",
    "matched_scores",
]

_METRIC_ORDER = ("nmi", "ari", "ami", "purity", "matched_miou", "matched_mdice")
_CLUSTERING_METRICS = ("nmi", "ari", "ami", "purity")
_MATCHED_METRICS = ("matched_miou", "matched_mdice")
_ROW_FAILURE_PRIORITY = ("error", "missing_prediction", "incomplete_coverage")
_REASON_PRIORITY = (
    "no_valid_pixels",
    "few_pixels",
    "single_truth_class",
    "single_predicted_label",
)


@dataclass(frozen=True)
class RegionTruthRow:
    image_key: str
    width: int
    height: int
    labels: np.ndarray
    eligible: np.ndarray
    scope: str
    annotation_status: str
    annotations: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        labels = np.asarray(self.labels)
        eligible = np.asarray(self.eligible)
        if labels.ndim != 2 or eligible.shape != labels.shape:
            raise ValueError("truth labels and eligibility must be equal 2-D arrays")
        if eligible.dtype is not np.dtype(bool):
            raise ValueError("truth eligibility must be Boolean")
        if self.scope not in ("complete", "annotated_only", "empty_complete", "none"):
            raise ValueError("unknown truth scope")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "eligible", eligible)
        object.__setattr__(self, "annotations", tuple(self.annotations))

    @property
    def valid(self) -> np.ndarray:
        return self.eligible


@dataclass(frozen=True)
class RegionTruthSelection:
    rows: tuple[RegionTruthRow, ...]
    schema: ClassSchema
    categories: tuple[str, ...]
    identity: Mapping[str, Any]


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _category_names(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        values = (value,) if value.strip() else ()
    elif isinstance(value, (list, tuple, set, frozenset)):
        values = tuple(value)
    else:
        raise ValueError("categories must be a sequence of names")
    names: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("categories entries must be non-empty strings")
        names.append(item.strip())
    return tuple(dict.fromkeys(names))


def load_region_truth(
    truth_data: Path,
    coco_instances: Path,
    *,
    categories: Sequence[str] | str = (),
    assume_annotations_complete: bool = False,
    input_bbox_format: str = "xywh",
    published_images: Mapping[str, Mapping[str, Any]] | None = None,
) -> RegionTruthSelection:
    """Load region truth scopes and original-space truth labels/eligibility."""
    selection_path = Path(truth_data)
    row_dicts, _columns, _selection_bytes = _read_csv(selection_path)
    try:
        payload, coco_snapshot = load_coco_source(Path(coco_instances))
        index = index_coco(
            "instances", payload, coco_snapshot, input_bbox_format=input_bbox_format
        )
    except CocoSourceError as exc:
        raise SegmentInputError(
            "invalid_coco_source",
            exc.issues[0].message if exc.issues else "the COCO source is invalid",
        ) from exc
    selected_categories = _category_names(categories)
    declared_names: list[str] = []
    for category_id in sorted(index.categories_by_id):
        category = index.categories_by_id[category_id]
        name = category.get("name")
        if isinstance(name, str) and name.strip():
            declared_names.append(name.strip())
    if not selected_categories and len(set(declared_names)) > 1:
        raise SegmentInputError(
            "ambiguous_categories",
            "truth COCO declares multiple categories; pass --categories to select "
            "the truth-category mapping explicitly",
        )
    schema = _category_schema(index, selected_categories, None)
    selected_names = tuple(schema.names)

    coco_by_key: dict[str, tuple[Mapping[str, Any], int]] = {}
    for image_id, image in index.images_by_id.items():
        file_name = image.get("file_name")
        if not isinstance(file_name, str) or not file_name.strip():
            continue
        key = normalize_key(file_name)
        if key in coco_by_key:
            raise SegmentInputError(
                "duplicate_coco_image",
                f"two COCO images resolve to the same key {key!r}",
            )
        coco_by_key[key] = (image, int(image_id))

    seen: set[str] = set()
    truth_rows: list[RegionTruthRow] = []
    for source_row in row_dicts:
        reference = str(source_row.get("image") or "").strip()
        if not reference:
            raise SegmentInputError("empty_reference", "an image reference is empty")
        key = normalize_key(reference)
        if key in seen:
            raise SegmentInputError(
                "duplicate_selection", f"image {key!r} is selected more than once"
            )
        seen.add(key)
        coco_entry = coco_by_key.get(key)
        if coco_entry is None:
            raise SegmentInputError(
                "missing_truth",
                f"image {key!r} has no annotation record in the COCO source",
            )
        coco_image, image_id = coco_entry
        declared_width = int(coco_image.get("width") or 0)
        declared_height = int(coco_image.get("height") or 0)
        published = None if published_images is None else published_images.get(key)
        if published is not None:
            width = int(published.get("width") or 0)
            height = int(published.get("height") or 0)
            if (declared_width, declared_height) != (width, height):
                raise SegmentInputError(
                    "conflicting_dimensions",
                    f"image {key!r} is {width}x{height} but its COCO record declares "
                    f"{(declared_width, declared_height)}",
                )
        else:
            width, height = declared_width, declared_height
        if width <= 0 or height <= 0:
            raise SegmentInputError(
                "invalid_dimensions", f"image {key!r} has invalid dimensions"
            )
        annotations = tuple(index.annotations_by_image.get(image_id, ()))
        raw_status = (source_row.get("annotation_status") or "").strip().lower() or None
        if raw_status is not None and raw_status not in (
            "complete",
            "partial",
            "unknown",
        ):
            raise SegmentInputError(
                "invalid_annotation_status",
                f"image {key!r} has annotation_status {raw_status!r}",
            )
        effective_status = (
            raw_status
            if raw_status is not None
            else ("complete" if assume_annotations_complete else "unknown")
        )
        # An explicit partial/unknown status wins over a global complete attestation.
        declared_empty = _flag(source_row, "confirmed_empty")
        if declared_empty and annotations:
            raise SegmentInputError(
                "contradictory_empty",
                f"image {key!r} is confirmed empty but carries annotations",
            )
        if (
            effective_status == "complete"
            and not annotations
            and declared_empty is not True
        ):
            raise SegmentInputError(
                "unconfirmed_empty",
                f"image {key!r} has no annotations; an entirely unannotated row "
                "needs confirmed_empty=true plus a completeness declaration",
            )
        void = _void_mask(selection_path, source_row, width, height)
        row = SegmentRow(
            image_key=key,
            width=width,
            height=height,
            image_sha256="",
            image_snapshot=None,
            metadata={},
            annotations=annotations,
            void_snapshot=None if void is None else void[1],
        )
        semantic_truth = build_truth(row, schema)
        labels = np.asarray(semantic_truth.labels)
        eligibility = np.asarray(semantic_truth.eligible, dtype=bool)
        if effective_status == "complete":
            scope = (
                "empty_complete"
                if not annotations and declared_empty is True
                else "complete"
            )
            valid = eligibility
        elif not annotations:
            scope = "none"
            valid = np.zeros_like(eligibility, dtype=bool)
        else:
            scope = "annotated_only"
            valid = eligibility & (labels > 0)
        truth_rows.append(
            RegionTruthRow(
                image_key=key,
                width=width,
                height=height,
                labels=labels,
                eligible=valid,
                scope=scope,
                annotation_status=effective_status,
                annotations=annotations,
            )
        )
    identity = {
        "selection_sha256": _sha256_path(selection_path),
        "coco_sha256": coco_snapshot.sha256,
        "categories": list(selected_names),
        "assume_annotations_complete": bool(assume_annotations_complete),
        "row_scopes": {row.image_key: row.scope for row in truth_rows},
    }
    return RegionTruthSelection(
        rows=tuple(truth_rows),
        schema=schema,
        categories=selected_names,
        identity=identity,
    )


def _labels_1d(truth: Any, prediction: Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(truth, Mapping):
        truth = truth.get("truth", truth.get("labels"))
    if isinstance(prediction, Mapping):
        prediction = prediction.get("prediction", prediction.get("labels"))
    if hasattr(truth, "truth_labels"):
        truth = truth.truth_labels
    if hasattr(prediction, "predicted_labels"):
        prediction = prediction.predicted_labels
    truth_array = np.asarray(truth).reshape(-1)
    prediction_array = np.asarray(prediction).reshape(-1)
    if truth_array.shape != prediction_array.shape:
        raise ValueError("truth and prediction label arrays must align")
    return truth_array, prediction_array


def _clustering_values(
    truth: np.ndarray, predicted: np.ndarray
) -> tuple[dict[str, float | None], tuple[str, ...], int, int, int]:
    n = int(truth.shape[0])
    if n == 0:
        return (
            {"nmi": None, "ari": None, "ami": None, "purity": None},
            ("no_valid_pixels",),
            0,
            0,
            0,
        )
    truth_unique = np.unique(truth)
    pred_unique = np.unique(predicted)
    t_count = int(len(truth_unique))
    p_count = int(len(pred_unique))
    truth_codes = np.searchsorted(truth_unique, truth)
    pred_codes = np.searchsorted(pred_unique, predicted)
    contingency = np.zeros((t_count, p_count), dtype=np.int64)
    np.add.at(contingency, (truth_codes, pred_codes), 1)
    purity = float(contingency.max(axis=0).sum() / n)
    reasons: list[str] = []
    nmi = ari = ami = None
    if n < 2:
        reasons.append("few_pixels")
    else:
        if t_count < 2:
            reasons.append("single_truth_class")
        if p_count < 2:
            reasons.append("single_predicted_label")
        if t_count >= 2 and p_count >= 2:
            nmi = float(normalized_mutual_info_score(truth_codes, pred_codes))
            ari = float(adjusted_rand_score(truth_codes, pred_codes))
            ami = float(adjusted_mutual_info_score(truth_codes, pred_codes))
    return (
        {"nmi": nmi, "ari": ari, "ami": ami, "purity": purity},
        tuple(reasons),
        n,
        t_count,
        p_count,
    )


def clustering_scores(truth: Any, prediction: Any) -> dict[str, float | None]:
    """Clustering metrics on aligned label arrays (unavailable metrics are None)."""
    truth_array, predicted_array = _labels_1d(truth, prediction)
    values, _reasons, _n, _t, _p = _clustering_values(truth_array, predicted_array)
    return values


def _matched_values(
    truth: np.ndarray, predicted: np.ndarray
) -> tuple[float | None, float | None, int, int, int, float, float]:
    n = int(truth.shape[0])
    if n == 0:
        return None, None, 0, 0, 0, 0.0, 0.0
    truth_unique, truth_inverse = np.unique(truth, return_inverse=True)
    pred_unique, pred_inverse = np.unique(predicted, return_inverse=True)
    t_count = int(len(truth_unique))
    p_count = int(len(pred_unique))
    contingency = np.zeros((t_count, p_count), dtype=np.int64)
    np.add.at(contingency, (truth_inverse, pred_inverse), 1)
    truth_area = contingency.sum(axis=1)
    pred_area = contingency.sum(axis=0)
    union = truth_area[:, None] + pred_area[None, :] - contingency
    iou = np.divide(
        contingency,
        union,
        out=np.zeros(contingency.shape, dtype=np.float64),
        where=union > 0,
    )
    rows, columns = linear_sum_assignment(-iou)
    matched_iou_sum = float(iou[rows, columns].sum())
    denominator_area = truth_area[:, None] + pred_area[None, :]
    dice = np.divide(
        2.0 * contingency,
        denominator_area,
        out=np.zeros(contingency.shape, dtype=np.float64),
        where=denominator_area > 0,
    )
    matched_dice_sum = float(dice[rows, columns].sum())
    denominator = max(t_count, p_count)
    return (
        matched_iou_sum / denominator if denominator else None,
        matched_dice_sum / denominator if denominator else None,
        denominator,
        t_count,
        p_count,
        matched_iou_sum,
        matched_dice_sum,
    )


def matched_scores(truth: Any, prediction: Any) -> dict[str, Any]:
    """Hungarian matched IoU/Dice and image-stratified denominator on label arrays."""
    truth_array, predicted_array = _labels_1d(truth, prediction)
    (
        iou,
        dice,
        denominator,
        t_count,
        p_count,
        iou_sum,
        dice_sum,
    ) = _matched_values(truth_array, predicted_array)
    return {
        "matched_miou": iou,
        "matched_mdice": dice,
        "matched_denominator": denominator,
        "truth_class_count": t_count,
        "predicted_label_count": p_count,
        "matched_iou_sum": iou_sum,
        "matched_dice_sum": dice_sum,
    }


def _prediction_mode(product: Any) -> str:
    provenance = product.manifest.get("provenance") or {}
    mode = provenance.get("mode")
    if mode in ("single-image", "cross-image"):
        return str(mode)
    names = tuple(product.schema.names)
    if names and all(name.startswith("cluster-") for name in names):
        suffixes = [name.removeprefix("cluster-") for name in names]
        if all(suffix.isdigit() for suffix in suffixes):
            return (
                "cross-image"
                if all(len(suffix) >= 4 for suffix in suffixes)
                else "single-image"
            )
    return "cross-image"


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns))
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    target = path.parent
    target.mkdir(parents=True, exist_ok=True)
    path.write_text(buffer.getvalue(), encoding="utf-8")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(payload), sort_keys=True, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _row_failure_priority(statuses: Sequence[str]) -> str:
    for status in _ROW_FAILURE_PRIORITY:
        if status in statuses:
            return status
    return ""


def _scope_metric_status(
    rows: Sequence[Mapping[str, Any]], scope: str
) -> dict[str, str]:
    reasons = [str(row["reason"]) for row in rows if row["reason"]]
    statuses = {str(row["status"]) for row in rows}
    if statuses == {"ok"}:
        status = "complete"
        reason = ""
    elif statuses == {"incomplete"}:
        status = "incomplete"
        reason = reasons[0] if reasons else "incomplete_coverage"
    elif statuses == {"unavailable"}:
        status = "unavailable"
        reason = reasons[0] if reasons else "no_defined_images"
    else:
        status = "partial"
        reason = reasons[0] if reasons else ""
    return {"status": status, "reason": reason}


def evaluate_regions(
    *,
    predictions_root: Path,
    truth_data: Path,
    coco_instances: Path,
    categories: Sequence[str] | str = (),
    assume_annotations_complete: bool = False,
    input_bbox_format: str = "xywh",
    out_dir: Path,
    in_reference_keys: frozenset[str] = frozenset(),
) -> RunOutcome:
    """Score one complete region product against explicit truth rows and write Gate A tables."""
    product = open_predictions(Path(predictions_root), expected_task="regions")
    if product.status != "complete":
        raise ValueError("cannot evaluate a partial region prediction product")
    published = {
        key: {
            "width": int(row.get("width", 0)),
            "height": int(row.get("height", 0)),
            "image_sha256": str(row.get("image_sha256", "")),
        }
        for key, row in product.index.items()
        if row.get("status") == "success"
    }
    truth = load_region_truth(
        Path(truth_data),
        Path(coco_instances),
        categories=tuple(_category_names(categories)),
        assume_annotations_complete=bool(assume_annotations_complete),
        input_bbox_format=str(input_bbox_format),
        published_images=published,
    )
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    mode = _prediction_mode(product)
    success_keys = set(product.keys)

    row_records: list[dict[str, Any]] = []
    pooled_truth_chunks: list[np.ndarray] = []
    pooled_pred_chunks: list[np.ndarray] = []
    pooled_offset = 0
    class_count = len(truth.categories)
    class_support = [0] * class_count
    class_valid_images = [0] * class_count
    class_complete_images = [0] * class_count
    class_annotated_images = [0] * class_count
    background_support = 0
    background_valid_images = 0
    background_complete_images = 0
    background_annotated_images = 0
    known_background = any(
        row.scope in ("complete", "empty_complete") for row in truth.rows
    )
    # build_truth uses selected class ids 1..len(schema.names), aligned to truth.categories.

    for truth_row in truth.rows:
        key = truth_row.image_key
        eligible_mask = np.asarray(truth_row.eligible, dtype=bool)
        truth_labels_full = np.asarray(truth_row.labels, dtype=np.int64)
        truth_values = truth_labels_full[eligible_mask]
        eligible_pixels = int(eligible_mask.sum())
        covered_pixels = 0
        missing_pixels = 0
        truth_class_count = int(len(np.unique(truth_values))) if eligible_pixels else 0
        predicted_label_count = 0
        row_status = "ok"
        row_reason = ""
        truth_scope = truth_row.scope
        metrics = {name: None for name in _METRIC_ORDER}
        matched_denominator = 0
        matched_iou_sum = 0.0
        matched_dice_sum = 0.0
        truth_values_for_pool: np.ndarray | None = None
        pred_values_for_pool: np.ndarray | None = None

        if key not in success_keys:
            row_status = "missing_prediction"
            row_reason = "missing_prediction"
            missing_pixels = eligible_pixels
        else:
            try:
                prediction = product.read(key)
                predicted_full = np.asarray(prediction.labels, dtype=np.int64)
                support = np.asarray(prediction.support, dtype=bool)
                if predicted_full.shape != eligible_mask.shape:
                    raise ValueError("prediction and truth image dimensions disagree")
            except Exception:  # noqa: BLE001 - row-level prediction read/verification error
                row_status = "error"
                row_reason = "error"
                missing_pixels = eligible_pixels
            else:
                missing_mask = eligible_mask & ~support
                missing_pixels = int(missing_mask.sum())
                covered_pixels = int((eligible_mask & support).sum())
                if missing_pixels:
                    row_status = "incomplete_coverage"
                    row_reason = "incomplete_coverage"
                elif eligible_pixels == 0:
                    row_status = "unavailable"
                    row_reason = "no_valid_pixels"
                else:
                    row_status = "ok"
                    predicted_values = predicted_full[eligible_mask]
                    truth_array = truth_values
                    pred_array = predicted_values
                    (
                        clustering,
                        reasons,
                        _n,
                        t_count,
                        p_count,
                    ) = _clustering_values(truth_array, pred_array)
                    (
                        matched_iou,
                        matched_dice,
                        denominator,
                        _mt,
                        _mp,
                        iou_sum,
                        dice_sum,
                    ) = _matched_values(truth_array, pred_array)
                    metrics.update(clustering)
                    metrics["matched_miou"] = matched_iou
                    metrics["matched_mdice"] = matched_dice
                    matched_denominator = denominator
                    matched_iou_sum = iou_sum
                    matched_dice_sum = dice_sum
                    truth_class_count = t_count
                    predicted_label_count = p_count
                    row_reason = ";".join(reasons)
                    truth_values_for_pool = truth_array
                    if mode == "single-image":
                        pred_area = int(pred_array.max(initial=0)) + 1
                        pred_composite = pred_array + pooled_offset
                        pooled_offset += max(1, pred_area)
                        pred_values_for_pool = pred_composite
                    else:
                        pred_values_for_pool = pred_array

        # Per-class truth support always comes from the truth population.
        if eligible_pixels:
            unique_truth, truth_counts = np.unique(truth_values, return_counts=True)
            for class_id, count in zip(unique_truth, truth_counts):
                class_id_int = int(class_id)
                count_int = int(count)
                if class_id_int == 0:
                    background_support += count_int
                    background_valid_images += 1
                    if truth_row.scope in ("complete", "empty_complete"):
                        background_complete_images += 1
                    elif truth_row.scope == "annotated_only":
                        background_annotated_images += 1
                else:
                    index = class_id_int - 1
                    if 0 <= index < class_count:
                        class_support[index] += count_int
                        class_valid_images[index] += 1
                        if truth_row.scope in ("complete", "empty_complete"):
                            class_complete_images[index] += 1
                        elif truth_row.scope == "annotated_only":
                            class_annotated_images[index] += 1

        if truth_values_for_pool is not None and pred_values_for_pool is not None:
            pooled_truth_chunks.append(truth_values_for_pool)
            pooled_pred_chunks.append(pred_values_for_pool)

        row_records.append(
            {
                "image_key": key,
                "status": row_status,
                "truth_scope": truth_scope,
                "eligible_pixels": eligible_pixels,
                "covered_pixels": covered_pixels,
                "missing_pixels": missing_pixels,
                "truth_class_count": truth_class_count,
                "predicted_label_count": predicted_label_count,
                "nmi": metrics["nmi"],
                "ari": metrics["ari"],
                "ami": metrics["ami"],
                "purity": metrics["purity"],
                "matched_miou": metrics["matched_miou"],
                "matched_mdice": metrics["matched_mdice"],
                "reason": row_reason,
                "matched_denominator": matched_denominator,
                "matched_iou_sum": matched_iou_sum,
                "matched_dice_sum": matched_dice_sum,
                "truth_values": truth_values_for_pool,
                "pred_values": pred_values_for_pool,
            }
        )

    # Overall completeness/allocation.
    all_statuses = [row["status"] for row in row_records]
    failure_reason = _row_failure_priority(all_statuses)
    overall_status = "partial" if failure_reason else "complete"
    covered_total = int(sum(row["covered_pixels"] for row in row_records))
    eligible_total = int(sum(row["eligible_pixels"] for row in row_records))
    missing_total = int(sum(row["missing_pixels"] for row in row_records))
    requested_images = len(row_records)

    metrics_rows: list[dict[str, Any]] = []
    if failure_reason:
        contributing_ok = sum(1 for row in row_records if row["status"] == "ok")
        for scope in ("pooled", "macro"):
            for metric in _METRIC_ORDER:
                metrics_rows.append(
                    {
                        "scope": scope,
                        "metric": metric,
                        "value": None,
                        "valid_images": contributing_ok,
                        "eligible_pixels": eligible_total,
                        "status": "incomplete",
                        "reason": failure_reason,
                    }
                )
    else:
        ok_rows = [row for row in row_records if row["status"] == "ok"]
        if pooled_truth_chunks:
            truth_pool = np.concatenate(pooled_truth_chunks)
            pred_pool = np.concatenate(pooled_pred_chunks)
        else:
            truth_pool = np.empty(0, dtype=np.int64)
            pred_pool = np.empty(0, dtype=np.int64)
        pooled_n = int(truth_pool.shape[0])
        if pooled_n == 0:
            pooled_values = {name: None for name in _METRIC_ORDER}
            pooled_reasons = {"nmi": "no_valid_pixels", "ari": "no_valid_pixels", "ami": "no_valid_pixels", "purity": "no_valid_pixels", "matched_miou": "no_valid_pixels", "matched_mdice": "no_valid_pixels"}
        else:
            pooled_values = {}
            pooled_reasons = {}
            t_pool = int(len(np.unique(truth_pool)))
            p_pool = int(len(np.unique(pred_pool)))
            truth_unique, truth_codes = np.unique(truth_pool, return_inverse=True)
            pred_unique, pred_codes = np.unique(pred_pool, return_inverse=True)
            contingency = np.zeros((len(truth_unique), len(pred_unique)), dtype=np.int64)
            np.add.at(contingency, (truth_codes, pred_codes), 1)
            purity = float(contingency.max(axis=0).sum() / pooled_n)
            if pooled_n < 2:
                clustering_reason = "few_pixels"
                pooled_values["nmi"] = pooled_values["ari"] = pooled_values["ami"] = None
            elif t_pool < 2:
                clustering_reason = "single_truth_class"
                pooled_values["nmi"] = pooled_values["ari"] = pooled_values["ami"] = None
            elif p_pool < 2:
                clustering_reason = "single_predicted_label"
                pooled_values["nmi"] = pooled_values["ari"] = pooled_values["ami"] = None
            else:
                clustering_reason = ""
                pooled_values["nmi"] = float(
                    normalized_mutual_info_score(truth_codes, pred_codes)
                )
                pooled_values["ari"] = float(adjusted_rand_score(truth_codes, pred_codes))
                pooled_values["ami"] = float(
                    adjusted_mutual_info_score(truth_codes, pred_codes)
                )
            pooled_values["purity"] = purity
            for metric in ("nmi", "ari", "ami", "purity"):
                pooled_reasons[metric] = clustering_reason
            denominator_sum = int(sum(row["matched_denominator"] for row in ok_rows))
            iou_sum = float(sum(row["matched_iou_sum"] for row in ok_rows))
            dice_sum = float(sum(row["matched_dice_sum"] for row in ok_rows))
            pooled_values["matched_miou"] = (
                iou_sum / denominator_sum if denominator_sum else None
            )
            pooled_values["matched_mdice"] = (
                dice_sum / denominator_sum if denominator_sum else None
            )
            matched_reason = "" if denominator_sum else "no_valid_pixels"
            pooled_reasons["matched_miou"] = matched_reason
            pooled_reasons["matched_mdice"] = matched_reason
        pooled_valid_images = len(ok_rows)
        pooled_eligible = int(sum(row["eligible_pixels"] for row in ok_rows))
        for metric in _METRIC_ORDER:
            value = pooled_values[metric]
            reason = pooled_reasons[metric]
            metrics_rows.append(
                {
                    "scope": "pooled",
                    "metric": metric,
                    "value": value,
                    "valid_images": pooled_valid_images,
                    "eligible_pixels": pooled_eligible,
                    "status": "ok" if value is not None else "unavailable",
                    "reason": reason if value is None else "",
                }
            )
        for metric in _METRIC_ORDER:
            contributing = [
                row
                for row in ok_rows
                if row[metric] is not None
            ]
            if not contributing:
                metrics_rows.append(
                    {
                        "scope": "macro",
                        "metric": metric,
                        "value": None,
                        "valid_images": 0,
                        "eligible_pixels": 0,
                        "status": "unavailable",
                        "reason": "no_defined_images",
                    }
                )
            else:
                value = float(
                    sum(float(row[metric]) for row in contributing) / len(contributing)
                )
                metrics_rows.append(
                    {
                        "scope": "macro",
                        "metric": metric,
                        "value": value,
                        "valid_images": len(contributing),
                        "eligible_pixels": int(
                            sum(row["eligible_pixels"] for row in contributing)
                        ),
                        "status": "ok",
                        "reason": "",
                    }
                )

    per_image_rows = [
        {
            "image_key": row["image_key"],
            "status": row["status"],
            "truth_scope": row["truth_scope"],
            "eligible_pixels": row["eligible_pixels"],
            "covered_pixels": row["covered_pixels"],
            "missing_pixels": row["missing_pixels"],
            "truth_class_count": row["truth_class_count"],
            "predicted_label_count": row["predicted_label_count"],
            "nmi": row["nmi"],
            "ari": row["ari"],
            "ami": row["ami"],
            "purity": row["purity"],
            "matched_miou": row["matched_miou"],
            "matched_mdice": row["matched_mdice"],
            "reason": row["reason"],
        }
        for row in row_records
    ]
    per_class_rows: list[dict[str, Any]] = []
    for index, name in enumerate(truth.categories):
        per_class_rows.append(
            {
                "truth_class": name,
                "support_pixels": int(class_support[index]),
                "valid_images": int(class_valid_images[index]),
                "complete_images": int(class_complete_images[index]),
                "annotated_only_images": int(class_annotated_images[index]),
            }
        )
    if known_background:
        per_class_rows.append(
            {
                "truth_class": "background",
                "support_pixels": int(background_support),
                "valid_images": int(background_valid_images),
                "complete_images": int(background_complete_images),
                "annotated_only_images": int(background_annotated_images),
            }
        )

    _write_csv(
        out_path / "metrics.csv",
        ["scope", "metric", "value", "valid_images", "eligible_pixels", "status", "reason"],
        metrics_rows,
    )
    _write_csv(
        out_path / "per_image.csv",
        [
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
        ],
        per_image_rows,
    )
    _write_csv(
        out_path / "per_class.csv",
        [
            "truth_class",
            "support_pixels",
            "valid_images",
            "complete_images",
            "annotated_only_images",
        ],
        per_class_rows,
    )
    pooled_rows = [row for row in metrics_rows if row["scope"] == "pooled"]
    macro_rows = [row for row in metrics_rows if row["scope"] == "macro"]
    provenance = {
        "format": "segment-region-evaluation",
        "status": overall_status,
        "reason": failure_reason,
        "truth_data": {
            "path": str(Path(truth_data)),
            "sha256": _sha256_path(Path(truth_data)),
        },
        "coco_instances": {
            "path": str(Path(coco_instances)),
            "sha256": _sha256_path(Path(coco_instances)),
        },
        "categories": list(truth.categories),
        "assume_annotations_complete": bool(assume_annotations_complete),
        "row_scopes": {row.image_key: row.scope for row in truth.rows},
        "prediction_manifest_sha256": _sha256_path(
            Path(predictions_root) / "prediction_manifest.json"
        ),
        "prediction_task": product.task,
        "prediction_mode": mode,
        "in_reference_keys": sorted(
            {str(key) for key in (in_reference_keys or ())}
        ),
        "support_rule_version": str(product.manifest.get("support_rule_version", "")),
        "metric_status": {
            "pooled": _scope_metric_status(pooled_rows, "pooled"),
            "macro": _scope_metric_status(macro_rows, "macro"),
        },
        "coverage": {
            "requested_images": requested_images,
            "eligible_pixels": eligible_total,
            "covered_pixels": covered_total,
            "missing_pixels": missing_total,
        },
    }
    _write_json(out_path / "evaluation_provenance.json", provenance)
    return RunOutcome(
        status=overall_status,
        exit_code=EXIT_COMPLETE if overall_status == "complete" else EXIT_PARTIAL,
        record={
            "status": overall_status,
            "reason": failure_reason,
            "out_dir": str(out_path),
            "coverage": provenance["coverage"],
        },
    )
