"""Task-owned exemplar evaluation adapter and fixed evaluation inventory."""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ....data.paths import normalize_key
from ....utils.io import check_output_dir, prepare_output_dir
from ...batch_resume import atomic_bytes, json_bytes
from ..evaluation import (
    boundary_statistics,
    per_object_coverage,
    surface_statistics,
)
from ..metrics import band_width, pixel_confusion, summarize_confusion
from ..runtime import _run_lifecycle
from ..records import ClassSchema, RunOutcome
from ..targets import build_truth
from .artifacts import (
    ExemplarProduct,
    _component_groups,
    open_exemplar_product,
)
from .inputs import ExemplarInputError, ExemplarRequest

__all__ = [
    "EVALUATION_FORMAT",
    "EVALUATION_FILES",
    "EVALUATION_OPTIONAL_FILES",
    "ExemplarTruthRow",
    "ExemplarTruthSelection",
    "ExemplarEvaluation",
    "load_exemplar_truth",
    "evaluate_exemplar_product",
    "evaluate_exemplar_request",
    "evaluate_online_exemplar",
]

EVALUATION_FORMAT = "otuformer.exemplar.evaluation.v1"
EVALUATION_FILES = (
    "summary.json",
    "metrics.csv",
    "per_image.csv",
    "per_image_boundaries.csv",
    "per_object_coverage.csv",
    "evaluation_provenance.json",
    "run_provenance.json",
)
EVALUATION_OPTIONAL_FILES = (
    "coco_id_map.json",
    "coco_metrics.csv",
    "confusion.pdf",
    "confusion_matrix.csv",
    "confusion_matrix_normalized.csv",
    "per_class.csv",
)
_RESERVED_COLUMNS = frozenset({"image", "void_mask", "annotation_status", "confirmed_empty"})
_TRUTHY = frozenset({"1", "true", "yes", "y", "t"})


@dataclass(frozen=True)
class ExemplarTruthRow:
    image_key: str
    width: int
    height: int
    labels: np.ndarray
    eligible: np.ndarray
    annotations: tuple[Mapping[str, Any], ...]
    annotation_status: str
    scope: str
    metadata: Mapping[str, str]

    @property
    def confirmed_empty(self) -> bool:
        return (
            self.scope == "empty_complete"
            or str(self.metadata.get("confirmed_empty") or "").strip().lower() in _TRUTHY
        )


@dataclass(frozen=True)
class ExemplarTruthSelection:
    rows: tuple[ExemplarTruthRow, ...]
    schema: ClassSchema
    categories: tuple[str, ...]
    identity: Mapping[str, Any]
    columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExemplarEvaluation:
    status: str
    out_dir: Path
    metrics: Mapping[str, Any]
    per_image: tuple[Mapping[str, Any], ...]
    summary: Mapping[str, Any]
    evaluation_provenance: Mapping[str, Any]
    run_provenance: Mapping[str, Any]


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_bytes(path, json_bytes(dict(payload)))


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_bytes(path, buffer.getvalue().encode("utf-8"))


def _read_truth_metadata(selection: Path) -> tuple[tuple[str, ...], dict[str, dict[str, str]]]:
    try:
        text = Path(selection).read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ExemplarInputError("invalid_truth_metadata", f"cannot read truth CSV: {exc}") from exc
    reader = csv.DictReader(io.StringIO(text))
    columns = tuple(reader.fieldnames or ())
    metadata: dict[str, dict[str, str]] = {}
    for row in reader:
        reference = str(row.get("image") or "").strip()
        if not reference:
            continue
        key = normalize_key(reference)
        metadata[key] = {
            column: str(value or "")
            for column, value in row.items()
            if column not in _RESERVED_COLUMNS
        }
    return columns, metadata


def load_exemplar_truth(
    truth_data: Path,
    coco_instances: Path,
    *,
    categories: Sequence[str] | str = (),
    assume_annotations_complete: bool = False,
    input_bbox_format: str = "xywh",
    published_images: Mapping[str, Mapping[str, Any]] | None = None,
) -> ExemplarTruthSelection:
    """Load exact-concept truth rows using shared segment truth/status rules."""
    from ..region_discovery.evaluation import load_region_truth

    region = load_region_truth(
        Path(truth_data),
        Path(coco_instances),
        categories=categories,
        assume_annotations_complete=bool(assume_annotations_complete),
        input_bbox_format=str(input_bbox_format),
        published_images=published_images,
    )
    columns, metadata_by_key = _read_truth_metadata(Path(truth_data))
    rows = []
    for row in region.rows:
        rows.append(
            ExemplarTruthRow(
                image_key=str(row.image_key),
                width=int(row.width),
                height=int(row.height),
                labels=np.asarray(row.labels),
                eligible=np.asarray(row.eligible, dtype=bool),
                annotations=tuple(dict(item) for item in row.annotations),
                annotation_status=str(row.annotation_status),
                scope=str(row.scope),
                metadata=dict(metadata_by_key.get(str(row.image_key), {})),
            )
        )
    return ExemplarTruthSelection(
        rows=tuple(rows),
        schema=region.schema,
        categories=tuple(region.categories),
        identity=dict(region.identity),
        columns=columns,
    )


def _coerce_truth_selection(truth: Any) -> ExemplarTruthSelection:
    if isinstance(truth, ExemplarTruthSelection):
        return truth
    rows = getattr(truth, "rows", None)
    if rows is None:
        raise ValueError("truth must be an exemplar truth selection")
    schema = getattr(truth, "schema", None)
    if schema is None:
        raise ValueError("truth selection needs a class schema")
    converted = []
    columns: list[str] = []
    for row in rows:
        metadata = dict(getattr(row, "metadata", {}) or {})
        for name in metadata:
            if name not in columns:
                columns.append(name)
        if hasattr(row, "labels") and hasattr(row, "eligible"):
            labels = np.asarray(row.labels)
            eligible = np.asarray(row.eligible, dtype=bool)
            annotations = tuple(getattr(row, "annotations", ()) or ())
            status = str(getattr(row, "annotation_status", "complete"))
            scope = str(getattr(row, "scope", "complete"))
        else:
            semantic_truth = build_truth(row, schema)
            labels = np.asarray(semantic_truth.labels)
            eligible = np.asarray(semantic_truth.eligible, dtype=bool)
            annotations = tuple(dict(item) for item in getattr(row, "annotations", ()) or ())
            status = str((metadata.get("annotation_status") or "complete")).lower()
            scope = "complete"
        converted.append(
            ExemplarTruthRow(
                image_key=str(getattr(row, "image_key")),
                width=int(getattr(row, "width")),
                height=int(getattr(row, "height")),
                labels=labels,
                eligible=eligible,
                annotations=annotations,
                annotation_status=status,
                scope=scope,
                metadata=metadata,
            )
        )
    return ExemplarTruthSelection(
        rows=tuple(converted),
        schema=schema,
        categories=tuple(getattr(truth, "categories", schema.names)),
        identity=dict(getattr(truth, "identity", {}) or {}),
        columns=tuple(columns),
    )


def _tolerance(width: int, height: int, explicit: int | None) -> int:
    if explicit is not None:
        if isinstance(explicit, bool) or not isinstance(explicit, int) or explicit <= 0:
            raise ValueError("boundary_tolerance_px must be a positive integer")
        return int(explicit)
    return max(1, int(math.floor(0.0025 * math.hypot(width, height) + 0.5)))


def _decode_component_mask(component: Any, *, width: int, height: int) -> np.ndarray:
    from ....data.masks import quiet_pycocotools_decode, require_pycocotools

    rle = dict(component.rle)
    size = rle.get("size")
    if not isinstance(size, (list, tuple)) or len(size) != 2 or [int(size[0]), int(size[1])] != [height, width]:
        raise ValueError("component RLE dimensions disagree with the image")
    counts = rle.get("counts")
    if not isinstance(counts, str):
        raise ValueError("component RLE counts must be text")
    mask_utils = require_pycocotools()
    with quiet_pycocotools_decode():
        decoded = mask_utils.decode(
            {"size": [int(size[0]), int(size[1])], "counts": counts.encode("ascii")}
        )
    return np.asarray(decoded, dtype=bool)


def _truth_annotation_mask(
    annotation: Mapping[str, Any], *, width: int, height: int
) -> np.ndarray:
    from ....data.masks import decode_instance_mask

    return np.asarray(decode_instance_mask(dict(annotation), width, height), dtype=bool)


def _validate_inputs(
    product: ExemplarProduct,
    truth: ExemplarTruthSelection,
    *,
    counts_reference: str | None,
    counts_reference_semantics: str | None,
    boundary_tolerance_px: int | None,
    connectivity: int | None,
) -> tuple[int, int]:
    manifest = product.manifest
    concept = str(manifest.get("concept"))
    if tuple(truth.schema.names) != (concept,):
        raise ValueError(
            "truth categories must match the exemplar product concept exactly: "
            f"{list(truth.schema.names)!r} != {[concept]!r}"
        )
    component_enabled = bool(manifest["component_export"]["enabled"])
    if counts_reference is not None:
        if counts_reference_semantics != "candidate-components":
            raise ValueError(
                "counts_reference requires counts_reference_semantics='candidate-components'"
            )
        if not component_enabled:
            raise ValueError("counts_reference requires enabled component export")
        if counts_reference not in truth.columns:
            raise ValueError(
                f"truth selection has no count reference column {counts_reference!r}"
            )
    elif counts_reference_semantics is not None:
        raise ValueError("counts_reference_semantics requires counts_reference")
    resolved_connectivity = (
        int(manifest["component_export"]["connectivity"])
        if connectivity is None
        else int(connectivity)
    )
    if resolved_connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    if boundary_tolerance_px is not None and (
        isinstance(boundary_tolerance_px, bool)
        or not isinstance(boundary_tolerance_px, int)
        or boundary_tolerance_px <= 0
    ):
        raise ValueError("boundary_tolerance_px must be a positive integer")
    for row in truth.rows:
        record = product.records.get(row.image_key)
        if record is None:
            continue
        if (int(row.width), int(row.height)) != (int(record.width), int(record.height)):
            raise ValueError(
                f"truth image {row.image_key!r} dimensions disagree with its prediction"
            )
        labels = np.asarray(record.prediction.labels)
        support = np.asarray(record.prediction.support, dtype=bool)
        if labels.shape != (int(row.height), int(row.width)) or support.shape != labels.shape:
            raise ValueError("truth and prediction arrays disagree in shape")
    return resolved_connectivity, _tolerance(1, 1, boundary_tolerance_px or 1)


def _boundary_summary(totals: Mapping[str, Any], tolerance: int) -> dict[str, Any]:
    truth = int(totals.get("truth", 0))
    predicted = int(totals.get("predicted", 0))
    truth_hits = int(totals.get("truth_hits", 0))
    predicted_hits = int(totals.get("predicted_hits", 0))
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
    return {
        "boundary_tolerance_px": int(tolerance),
        "boundary_truth": truth,
        "boundary_predicted": predicted,
        "boundary_matched": predicted_hits,
        "boundary_truth_matched": truth_hits,
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": f1,
    }


@dataclass(frozen=True)
class _View:
    labels: np.ndarray
    support: np.ndarray
    status: str
    score: float | None
    score_basis: str | None
    component_count: int | None
    component_masks: tuple[tuple[str, np.ndarray], ...]
    reference_id: str | None = None
    crop_count: int = 0
    megaregion_count: int = 0
    megaregion_distance_px: float | None = None


def _group_boxes(boxes: Sequence[Sequence[float]], distance: float) -> int:
    """Count transitive bbox groups at the configured megaregion distance."""
    if not boxes:
        return 0
    parent = list(range(len(boxes)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for i in range(len(boxes)):
        x1, y1, w1, h1 = (float(value) for value in boxes[i][:4])
        for j in range(i + 1, len(boxes)):
            x2, y2, w2, h2 = (float(value) for value in boxes[j][:4])
            dx = max(0.0, x1 - (x2 + w2), x2 - (x1 + w1))
            dy = max(0.0, y1 - (y2 + h2), y2 - (y1 + h1))
            if (dx * dx + dy * dy) ** 0.5 <= float(distance):
                union(i, j)
    return len({find(index) for index in range(len(boxes))})


def _crop_box(entry: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    try:
        ox, oy = float(entry.get("offset_x", 0.0)), float(entry.get("offset_y", 0.0))
        if "width" in entry and "height" in entry:
            return (ox, oy, float(entry["width"]), float(entry["height"]))
        sheet = entry.get("sheet_bbox_xywh")
        if isinstance(sheet, (list, tuple)) and len(sheet) == 4:
            _rx, _ry, rw, rh = (float(value) for value in sheet)
            # Shared crop entries store object-origin offsets and a
            # sheet-relative bbox; the absolute object box is offset + extent.
            return (ox, oy, rw, rh)
    except (TypeError, ValueError):
        return None
    return None


def _crop_export_metrics(
    record: ExemplarPrediction, manifest: Mapping[str, Any]
) -> tuple[int, int, float]:
    settings = manifest.get("output_settings") or {}
    distance = float(settings.get("megaregion_distance_px", 5.0))
    exports = record.exports if isinstance(record.exports, Mapping) else {}
    crops = exports.get("crops") if isinstance(exports.get("crops"), list) else []
    entries = [entry for entry in crops if isinstance(entry, Mapping)]
    crop_paths = {str(entry.get("path")) for entry in entries if entry.get("path")}
    crop_count = len(crop_paths)
    stored_crop_count = exports.get("crop_count")
    stored_megaregion_count = exports.get("megaregion_count")
    if (
        isinstance(stored_crop_count, int)
        and not isinstance(stored_crop_count, bool)
        and isinstance(stored_megaregion_count, int)
        and not isinstance(stored_megaregion_count, bool)
    ):
        return int(stored_crop_count), int(stored_megaregion_count), distance
    megaregion_ids = {
        str(entry["megaregion_id"])
        for entry in entries
        if entry.get("megaregion_id") is not None
    }
    if megaregion_ids:
        megaregion_count = len(megaregion_ids)
    elif record.components:
        megaregion_count = len(_component_groups(record.components, distance))
    elif entries:
        boxes = [box for entry in entries if (box := _crop_box(entry)) is not None]
        megaregion_count = _group_boxes(boxes, distance) if len(boxes) == len(entries) else crop_count
    else:
        megaregion_count = 0
    return crop_count, megaregion_count, distance


def _primary_views(product: ExemplarProduct) -> dict[str, _View]:
    enabled = bool(product.manifest["component_export"]["enabled"])
    views = {}
    for key, record in product.records.items():
        labels = np.asarray(record.prediction.labels, dtype=np.uint8)
        support = np.asarray(record.prediction.support, dtype=bool)
        component_masks = tuple(
            (
                component.component_id,
                _decode_component_mask(
                    component, width=int(record.width), height=int(record.height)
                ),
            )
            for component in record.components
        )
        crop_count, megaregion_count, distance_px = _crop_export_metrics(record, product.manifest)
        views[key] = _View(
            labels=labels,
            support=support,
            status=record.status,
            score=record.score,
            score_basis=record.score_basis,
            component_count=len(record.components) if enabled else None,
            component_masks=component_masks if enabled else (),
            crop_count=crop_count,
            megaregion_count=megaregion_count,
            megaregion_distance_px=distance_px,
        )
    return views


def _decode_mask_png(path: Path, width: int, height: int) -> np.ndarray:
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as opened:
            opened.load()
            array = np.asarray(opened)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"cannot decode reference result mask {path}: {exc}") from exc
    if array.shape != (height, width) or not np.isin(array, (0, 1)).all():
        raise ValueError("reference result mask has invalid values or shape")
    return array.astype(bool)


def _connected_components(
    mask: np.ndarray, connectivity: int
) -> tuple[tuple[str, np.ndarray], ...]:
    if not bool(mask.any()):
        return ()
    from scipy.ndimage import label as label_components

    structure = (
        np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
        if connectivity == 4
        else np.ones((3, 3), dtype=np.int8)
    )
    component_map, count = label_components(mask, structure=structure)
    return tuple(
        (f"component-{index:04d}", component_map == index)
        for index in range(1, int(count) + 1)
    )


def _reference_views(
    product: ExemplarProduct, *, connectivity: int
) -> dict[str, dict[str, _View]]:
    enabled = bool(product.manifest["component_export"]["enabled"])
    by_reference: dict[str, dict[str, _View]] = {}
    expected_order: tuple[str, ...] | None = None
    for key, record in product.records.items():
        if not record.reference_results:
            raise ValueError(
                f"one-shot prediction row {key!r} is missing reference-level results"
            )
        order = tuple(entry["reference_id"] for entry in record.reference_results)
        if expected_order is None:
            expected_order = order
        elif order != expected_order:
            raise ValueError("one-shot reference_results order differs across rows")
        for entry in record.reference_results:
            ref_id = entry["reference_id"]
            mask = _decode_mask_png(
                product.root / entry["mask_path"], int(record.width), int(record.height)
            )
            support = np.ones(mask.shape, dtype=bool)
            components = _connected_components(mask, connectivity) if enabled else ()
            crop_count, megaregion_count, distance_px = _crop_export_metrics(record, product.manifest)
            view = _View(
                labels=mask.astype(np.uint8),
                support=support,
                status=str(entry["status"]),
                score=entry["score"],
                score_basis=entry["score_basis"],
                component_count=len(components) if enabled else None,
                component_masks=components,
                reference_id=ref_id,
                crop_count=crop_count,
                megaregion_count=megaregion_count,
                megaregion_distance_px=distance_px,
            )
            by_reference.setdefault(ref_id, {})[key] = view
    return by_reference


def _evaluate_pass(
    product: ExemplarProduct,
    selection: ExemplarTruthSelection,
    views: Mapping[str, _View],
    *,
    component_enabled: bool,
    counts_reference: str | None,
    boundary_tolerance_px: int | None,
) -> dict[str, Any]:
    everything = np.zeros((2, 2), dtype=np.int64)
    boundary_totals = {"truth": 0, "predicted": 0, "truth_hits": 0, "predicted_hits": 0}
    surface_intersection = 0
    surface_union = 0
    boundary_ious: list[float] = []
    hd95_values: list[float] = []
    per_image: list[dict[str, Any]] = []
    per_image_boundaries: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    count_pairs: list[tuple[float, float]] = []
    status_counts = {"found": 0, "not_found": 0}
    for row in selection.rows:
        view = views[row.image_key]
        status_counts[view.status] = status_counts.get(view.status, 0) + 1
        labels = np.asarray(view.labels, dtype=np.uint8)
        support = np.asarray(view.support, dtype=bool)
        truth_labels = np.asarray(row.labels)
        eligible = np.asarray(row.eligible, dtype=bool)
        predicted = np.where(support, labels, 0).astype(np.uint8)
        counts = pixel_confusion(truth_labels, predicted, eligible, class_count=2)
        everything += counts
        row_summary = summarize_confusion(counts, foreground_ids=(1,))
        tolerance = _tolerance(row.width, row.height, boundary_tolerance_px)
        boundary_stats = boundary_statistics(
            truth_labels,
            predicted,
            eligible,
            class_count=2,
            tolerance=tolerance,
        )
        class_boundary = boundary_stats.get(
            1, {"truth": 0, "predicted": 0, "truth_hits": 0, "predicted_hits": 0}
        )
        for key in boundary_totals:
            boundary_totals[key] += int(class_boundary.get(key, 0))
        per_image_boundaries.append(
            {
                "reference_id": view.reference_id or "",
                "image_key": row.image_key,
                "class_id": 1,
                "boundary_tolerance_px": tolerance,
                **{
                    key: int(class_boundary.get(key, 0))
                    for key in ("truth", "predicted", "truth_hits", "predicted_hits")
                },
            }
        )
        band_px = band_width(row.width, row.height)
        surfaces = surface_statistics(
            truth_labels,
            predicted,
            eligible,
            class_count=2,
            band_px=band_px,
        )
        class_surface = surfaces.get(1, {"intersection": 0, "union": 0, "hd95_px": None})
        intersection = int(class_surface.get("intersection", 0))
        union = int(class_surface.get("union", 0))
        surface_intersection += intersection
        surface_union += union
        image_boundary_iou = intersection / union if union else None
        if image_boundary_iou is not None:
            boundary_ious.append(float(image_boundary_iou))
        image_hd95 = class_surface.get("hd95_px")
        if image_hd95 is not None:
            hd95_values.append(float(image_hd95))
        truth_fg = (truth_labels == 1) & eligible
        predicted_fg = (predicted == 1) & support
        false_negative = int((truth_fg & ~predicted_fg).sum())
        false_positive = int(
            ((predicted == 1) & support & eligible & (truth_labels != 1)).sum()
        )
        coverage = per_object_coverage(
            row.annotations,
            predicted,
            support,
            schema=selection.schema,
            width=row.width,
            height=row.height,
        )
        component_masks = list(view.component_masks)
        concept_annotations = [
            annotation
            for annotation in row.annotations
            if int(annotation.get("category_id", -1))
            in set(int(value) for value in selection.schema.source_ids)
        ]
        component_touched = 0
        component_coverages: list[float] = []
        for annotation in concept_annotations:
            mask = _truth_annotation_mask(annotation, width=row.width, height=row.height)
            area = int(mask.sum())
            if area and component_masks:
                best = max(
                    float((mask & component_mask).sum()) / float(area)
                    for _component_id, component_mask in component_masks
                )
                component_touched += 1 if best > 0 else 0
                component_coverages.append(best)
        for entry in coverage:
            annotation = next(
                (
                    item
                    for item in concept_annotations
                    if item.get("id") == entry.get("annotation_id")
                ),
                None,
            )
            best_coverage = None
            best_component = None
            if annotation is not None and component_masks:
                mask = _truth_annotation_mask(
                    annotation, width=row.width, height=row.height
                )
                area = int(mask.sum())
                if area:
                    for component_id, component_mask in component_masks:
                        value = float((mask & component_mask).sum()) / float(area)
                        if best_coverage is None or value > best_coverage:
                            best_coverage = value
                            best_component = component_id
            coverage_rows.append(
                {
                    "image_key": row.image_key,
                    **entry,
                    "component_coverage": best_coverage,
                    "component_id": best_component,
                }
            )
        count_reference_value = None
        if counts_reference is not None:
            text = str(row.metadata.get(counts_reference) or "").strip()
            if text:
                try:
                    count_reference_value = float(text)
                except ValueError as exc:
                    raise ValueError(
                        f"count reference {text!r} for {row.image_key!r} must be numeric"
                    ) from exc
                if not math.isfinite(count_reference_value) or count_reference_value < 0:
                    raise ValueError(
                        f"count reference for {row.image_key!r} must be finite and nonnegative"
                    )
                if not component_enabled or view.component_count is None:
                    raise ValueError("count reference requires component export")
                count_pairs.append((float(view.component_count), count_reference_value))
        per_image.append(
            {
                "image_key": row.image_key,
                "status": "success",
                "width": row.width,
                "height": row.height,
                "annotation_status": row.annotation_status,
                "truth_scope": row.scope,
                "eligible_pixels": int(eligible.sum()),
                "supported_pixels": int((eligible & support).sum()),
                "prediction_status": view.status,
                "foreground_miou": row_summary["foreground_miou"],
                "foreground_mdice": row_summary["foreground_mdice"],
                "pixel_accuracy": row_summary["pixel_accuracy"],
                "predicted_foreground": int(predicted_fg.sum()),
                "truth_foreground": int(truth_fg.sum()),
                "truth_empty": not bool(truth_fg.any()),
                "prediction_empty": not bool(predicted_fg.any()),
                "confirmed_empty": row.confirmed_empty,
                "false_negative": false_negative,
                "false_positive": false_positive,
                "boundary_tolerance_px": tolerance,
                **{
                    f"boundary_{name}": int(class_boundary.get(name, 0))
                    for name in ("truth", "predicted", "truth_hits", "predicted_hits")
                },
                "boundary_iou": image_boundary_iou,
                "boundary_iou_band_px": band_px,
                "hd95_px": image_hd95,
                "truth_concept_instance_count": len(concept_annotations),
                "component_count": view.component_count,
                "crop_count": view.crop_count,
                "megaregion_count": view.megaregion_count,
                "megaregion_distance_px": view.megaregion_distance_px,
                "component_truth_instance_touched_count": component_touched,
                "component_truth_instance_mean_coverage": (
                    float(np.mean(component_coverages)) if component_coverages else None
                ),
                "count_reference": count_reference_value,
            }
        )
    return {
        "everything": everything,
        "boundary_totals": boundary_totals,
        "surface_intersection": surface_intersection,
        "surface_union": surface_union,
        "boundary_ious": boundary_ious,
        "hd95_values": hd95_values,
        "per_image": per_image,
        "per_image_boundaries": per_image_boundaries,
        "coverage_rows": coverage_rows,
        "count_pairs": count_pairs,
        "status_counts": status_counts,
    }


def _pass_metrics(
    result: Mapping[str, Any],
    *,
    selection: ExemplarTruthSelection,
    product: ExemplarProduct,
    component_enabled: bool,
    counts_reference: str | None,
    boundary_tolerance_px: int | None,
    connectivity: int,
    explicit_tolerance: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    everything = result["everything"]
    summary = summarize_confusion(everything, foreground_ids=(1,))
    boundary = _boundary_summary(result["boundary_totals"], explicit_tolerance)
    surface_union = result["surface_union"]
    boundary_iou = (
        result["surface_intersection"] / surface_union if surface_union else None
    )
    foreground_false_negative = int(everything[1, 0])
    foreground_false_positive = int(everything[0, 1])
    error_pixels = foreground_false_negative + foreground_false_positive
    count_pairs = result["count_pairs"]
    counts_metrics: dict[str, Any] = {
        "count_reference": counts_reference or "N/A",
        "count_kind": "candidate_components",
    }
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
        counts_metrics["count_samples"] = 0
        counts_metrics["reason"] = (
            "counts_reference omitted"
            if counts_reference is None
            else "no non-empty count reference values in truth rows"
        )
    per_image = result["per_image"]
    metrics = {
        "foreground_miou": summary["foreground_miou"],
        "foreground_mdice": summary["foreground_mdice"],
        "pixel_accuracy": summary["pixel_accuracy"],
        "foreground_boundary_iou": boundary_iou,
        "foreground_boundary_iou_median": (
            float(np.median(result["boundary_ious"]))
            if result["boundary_ious"]
            else None
        ),
        "foreground_boundary_images": len(result["boundary_ious"]),
        "foreground_hd95_median_px": (
            float(np.median(result["hd95_values"]))
            if result["hd95_values"]
            else None
        ),
        "foreground_hd95_images": len(result["hd95_values"]),
        "foreground_false_negative": foreground_false_negative,
        "foreground_false_positive": foreground_false_positive,
        "foreground_fn_share": (
            foreground_false_negative / error_pixels if error_pixels else None
        ),
        "eligible_pixels": int(summary["eligible_pixels"]),
        "class_count": 2,
        "connectivity": connectivity,
        "boundary_tolerance_px": boundary_tolerance_px,
        "boundary_truth": boundary["boundary_truth"],
        "boundary_predicted": boundary["boundary_predicted"],
        "boundary_matched": boundary["boundary_matched"],
        "boundary_truth_matched": boundary["boundary_truth_matched"],
        "boundary_precision": boundary["boundary_precision"],
        "boundary_recall": boundary["boundary_recall"],
        "boundary_f1": boundary["boundary_f1"],
        "truth_images": len(selection.rows),
        "prediction_images": len(product.requested_keys),
        "confirmed_empty_images": sum(1 for row in per_image if row["confirmed_empty"]),
        "truth_concept_instances": sum(
            int(row["truth_concept_instance_count"]) for row in per_image
        ),
        "exported_candidate_components": (
            sum(int(row["component_count"]) for row in per_image)
            if component_enabled
            else None
        ),
        "exported_crop_files": sum(int(row.get("crop_count") or 0) for row in per_image),
        "exported_megaregions": sum(int(row.get("megaregion_count") or 0) for row in per_image),
        "megaregion_distance_px": float(
            (product.manifest.get("output_settings") or {}).get("megaregion_distance_px", 5.0)
        ),
        "component_export_enabled": component_enabled,
        **counts_metrics,
    }
    return metrics, counts_metrics, {"summary": summary, "boundary": boundary, "boundary_iou": boundary_iou, "boundary_iou_median": metrics["foreground_boundary_iou_median"], "hd95_median": metrics["foreground_hd95_median_px"]}


_METRIC_COLUMNS = [
    "foreground_miou",
    "foreground_mdice",
    "foreground_boundary_iou",
    "foreground_boundary_iou_median",
    "foreground_boundary_images",
    "foreground_hd95_median_px",
    "foreground_hd95_images",
    "foreground_false_negative",
    "foreground_false_positive",
    "foreground_fn_share",
    "pixel_accuracy",
    "eligible_pixels",
    "class_count",
    "connectivity",
    "boundary_tolerance_px",
    "boundary_truth",
    "boundary_predicted",
    "boundary_matched",
    "boundary_truth_matched",
    "boundary_precision",
    "boundary_recall",
    "boundary_f1",
    "truth_images",
    "prediction_images",
    "confirmed_empty_images",
    "truth_concept_instances",
    "exported_candidate_components",
    "component_export_enabled",
    "count_kind",
    "count_reference",
    "count_samples",
    "count_mae",
    "count_mean_signed_error",
    "count_exact_rate",
    "exported_crop_files",
    "exported_megaregions",
    "megaregion_distance_px",
]

_PER_IMAGE_COLUMNS = [
    "image_key",
    "status",
    "width",
    "height",
    "annotation_status",
    "truth_scope",
    "eligible_pixels",
    "supported_pixels",
    "prediction_status",
    "foreground_miou",
    "foreground_mdice",
    "pixel_accuracy",
    "predicted_foreground",
    "truth_foreground",
    "truth_empty",
    "prediction_empty",
    "confirmed_empty",
    "false_negative",
    "false_positive",
    "boundary_tolerance_px",
    "boundary_truth",
    "boundary_predicted",
    "boundary_truth_hits",
    "boundary_predicted_hits",
    "boundary_iou",
    "boundary_iou_band_px",
    "hd95_px",
    "truth_concept_instance_count",
    "component_count",
    "crop_count",
    "megaregion_count",
    "megaregion_distance_px",
    "component_truth_instance_touched_count",
    "component_truth_instance_mean_coverage",
    "count_reference",
    "reference_count",
]


def _distribution(values: Sequence[float]) -> dict[str, Any] | None:
    defined = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not defined:
        return None
    arr = np.asarray(defined, dtype=np.float64)
    return {
        "count": int(len(defined)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "median": float(np.median(arr)),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
    }


def _macro_distribution(
    per_reference: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    macro: dict[str, Any] = {}
    distribution: dict[str, Any] = {}
    for key in keys:
        values = []
        for entry in per_reference:
            value = entry["metrics"].get(key)
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            ):
                values.append(float(value))
        stats = _distribution(values)
        if stats is not None:
            macro[key] = stats["mean"]
            distribution[key] = stats
        else:
            macro[key] = per_reference[0]["metrics"].get(key) if per_reference else None
            distribution[key] = None
    return macro, distribution


def _write_incomplete(
    out_dir: Path,
    *,
    product: ExemplarProduct,
    selection: ExemplarTruthSelection,
    missing_keys: Sequence[str],
    coverage: Mapping[str, Mapping[str, int]],
    connectivity: int,
    manifest_digest: str,
    run_provenance: Mapping[str, Any],
    evaluation_provenance: Mapping[str, Any],
    counts_reference: str | None,
    counts_reference_semantics: str | None,
) -> ExemplarEvaluation:
    missing = list(missing_keys)
    per_image_rows = []
    for row in selection.rows:
        entry = coverage.get(row.image_key, {"eligible": 0, "supported": 0, "missing": 0})
        status = (
            "missing"
            if row.image_key in missing
            else ("coverage_incomplete" if entry["missing"] else "available")
        )
        per_image_rows.append(
            {
                "image_key": row.image_key,
                "status": status,
                "width": row.width,
                "height": row.height,
                "annotation_status": row.annotation_status,
                "truth_scope": row.scope,
                "eligible_pixels": int(entry["eligible"]),
                "supported_pixels": int(entry["supported"]),
                "missing_pixels": int(entry["missing"]),
            }
        )
    for name in (
        "metrics.csv",
        "per_image_boundaries.csv",
        "per_object_coverage.csv",
        "per_class.csv",
        "confusion_matrix.csv",
        "confusion_matrix_normalized.csv",
        "confusion.pdf",
    ):
        (out_dir / name).unlink(missing_ok=True)
    summary = {
        "status": "incomplete",
        "format": EVALUATION_FORMAT,
        "prediction_manifest_sha256": manifest_digest,
        "missing": missing,
        "requested": len(selection.rows),
        "available": len(selection.rows) - len(missing),
        "connectivity": connectivity,
        "coverage": {key: dict(value) for key, value in coverage.items()},
        "coverage_incomplete_images": sum(
            1 for key, entry in coverage.items() if key not in missing and entry["missing"] > 0
        ),
        "covered_images": sum(
            1 for key, entry in coverage.items() if key not in missing and entry["missing"] == 0
        ),
        "eligible_pixels": sum(entry["eligible"] for entry in coverage.values()),
        "supported_pixels": sum(entry["supported"] for entry in coverage.values()),
        "missing_pixels": sum(entry["missing"] for entry in coverage.values()),
        "formal_metrics": "not reported for a reduced subset",
        "condition": product.manifest.get("condition"),
        "feature_view": product.manifest.get("feature_view"),
        "method": product.manifest.get("method"),
        "counts_declaration": product.manifest.get("counts_declaration"),
        "counts_reference": counts_reference,
        "counts_reference_semantics": counts_reference_semantics,
    }
    _write_csv(
        out_dir / "per_image.csv",
        [
            "image_key",
            "status",
            "width",
            "height",
            "annotation_status",
            "truth_scope",
            "eligible_pixels",
            "supported_pixels",
            "missing_pixels",
        ],
        per_image_rows,
    )
    run_resolved = {**dict(run_provenance), "status": "incomplete"}
    eval_resolved = {**dict(evaluation_provenance), "status": "incomplete"}
    _write_json(out_dir / "run_provenance.json", run_resolved)
    _write_json(out_dir / "evaluation_provenance.json", eval_resolved)
    _write_json(out_dir / "summary.json", summary)
    return ExemplarEvaluation(
        status="incomplete",
        out_dir=out_dir,
        metrics={},
        per_image=tuple(per_image_rows),
        summary=summary,
        evaluation_provenance=eval_resolved,
        run_provenance=run_resolved,
    )


def evaluate_exemplar_product(
    product: ExemplarProduct | Path,
    truth: Any,
    *,
    counts_reference: str | None,
    counts_reference_semantics: str | None,
    out_dir: Path,
    boundary_tolerance_px: int | None = None,
    connectivity: int | None = None,
) -> ExemplarEvaluation:
    """Evaluate one finalized exemplar product against explicit truth rows."""
    if isinstance(product, Path):
        product = open_exemplar_product(product)
    if not isinstance(product, ExemplarProduct):
        raise ValueError("evaluate_exemplar_product needs an opened exemplar product")
    selection = _coerce_truth_selection(truth)
    resolved_connectivity, explicit_tolerance = _validate_inputs(
        product,
        selection,
        counts_reference=counts_reference,
        counts_reference_semantics=counts_reference_semantics,
        boundary_tolerance_px=boundary_tolerance_px,
        connectivity=connectivity,
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = product.manifest
    concept = str(manifest["concept"])
    manifest_digest = product.manifest_sha256
    _write_json(
        out_dir / "summary.json",
        {
            "status": "incomplete",
            "reason": "exemplar evaluation in progress",
            "prediction_manifest_sha256": manifest_digest,
        },
    )
    run_provenance: dict[str, Any] = {
        "format": EVALUATION_FORMAT,
        "status": "complete",
        "prediction_manifest_sha256": manifest_digest,
        "product": {
            "task_type": manifest["task_type"],
            "schema_version": manifest["schema_version"],
            "artifact_version": manifest["artifact_version"],
            "concept": concept,
            "dataset_id": manifest["dataset_id"],
            "species_condition": manifest["species_condition"],
            "feature_view": manifest["feature_view"],
            "condition": manifest["condition"],
            "method": manifest["method"],
            "component_export": manifest["component_export"],
            "counts_declaration": manifest.get("counts_declaration"),
        },
        "truth": {
            "categories": [concept],
            "identity": dict(selection.identity),
            "images": [row.image_key for row in selection.rows],
            "columns": list(selection.columns),
        },
        "evaluation": {
            "counts_reference": counts_reference,
            "counts_reference_semantics": counts_reference_semantics,
            "boundary_tolerance_px": boundary_tolerance_px,
            "connectivity": resolved_connectivity,
        },
    }
    evaluation_provenance: dict[str, Any] = {
        "format": EVALUATION_FORMAT,
        "status": "complete",
        "prediction_manifest_sha256": manifest_digest,
        "prediction_schema_version": manifest["schema_version"],
        "counts_declaration": manifest.get("counts_declaration"),
        "counts_reference": counts_reference,
        "counts_reference_semantics": counts_reference_semantics,
        "concept": concept,
        "condition": manifest["condition"],
        "feature_view": manifest["feature_view"],
        "method": manifest["method"],
        "component_export": manifest["component_export"],
        "connectivity": resolved_connectivity,
        "boundary_tolerance_px": boundary_tolerance_px,
    }
    _write_json(out_dir / "run_provenance.json", run_provenance)
    _write_json(out_dir / "evaluation_provenance.json", evaluation_provenance)

    component_enabled = bool(manifest["component_export"]["enabled"])
    missing_keys: list[str] = []
    coverage_counts: dict[str, dict[str, int]] = {}
    for row in selection.rows:
        eligible_pixels = int(np.asarray(row.eligible).sum())
        record = product.records.get(row.image_key)
        if record is None:
            missing_keys.append(row.image_key)
            coverage_counts[row.image_key] = {
                "eligible": eligible_pixels,
                "supported": 0,
                "missing": eligible_pixels,
            }
            continue
        supported = int(
            (
                np.asarray(row.eligible, dtype=bool)
                & np.asarray(record.prediction.support, dtype=bool)
            ).sum()
        )
        coverage_counts[row.image_key] = {
            "eligible": eligible_pixels,
            "supported": supported,
            "missing": eligible_pixels - supported,
        }
    if missing_keys or any(entry["missing"] > 0 for entry in coverage_counts.values()):
        return _write_incomplete(
            out_dir,
            product=product,
            selection=selection,
            missing_keys=missing_keys,
            coverage=coverage_counts,
            connectivity=resolved_connectivity,
            manifest_digest=manifest_digest,
            run_provenance=run_provenance,
            evaluation_provenance=evaluation_provenance,
            counts_reference=counts_reference,
            counts_reference_semantics=counts_reference_semantics,
        )

    one_shot = (manifest.get("condition") or {}).get("reference_mode") == "one-shot"
    primary_views = _primary_views(product)
    if one_shot:
        reference_views = _reference_views(product, connectivity=resolved_connectivity)
        reference_ids = tuple(
            entry["reference_id"]
            for entry in product.records[selection.rows[0].image_key].reference_results
        )
        per_reference: list[dict[str, Any]] = []
        for reference_id in reference_ids:
            views = reference_views[reference_id]
            pass_result = _evaluate_pass(
                product,
                selection,
                views,
                component_enabled=component_enabled,
                counts_reference=counts_reference,
                boundary_tolerance_px=boundary_tolerance_px,
            )
            metrics, counts_metrics, _detail = _pass_metrics(
                pass_result,
                selection=selection,
                product=product,
                component_enabled=component_enabled,
                counts_reference=counts_reference,
                boundary_tolerance_px=boundary_tolerance_px,
                connectivity=resolved_connectivity,
                explicit_tolerance=explicit_tolerance,
            )
            counts_matrix = np.asarray(pass_result["everything"], dtype=np.int64)
            support_total = int(counts_matrix[1, :].sum())
            predicted_total = int(counts_matrix[:, 1].sum())
            true_positive = int(counts_matrix[1, 1])
            per_reference.append(
                {
                    "reference_id": reference_id,
                    "status_counts": dict(pass_result["status_counts"]),
                    "metrics": metrics,
                    "counts": counts_metrics,
                    "confusion_matrix": {
                        "truth_rows_actual_predicted": counts_matrix.tolist(),
                        "background": {
                            "true_negative": int(counts_matrix[0, 0]),
                            "false_positive": int(counts_matrix[0, 1]),
                        },
                        "concept": {
                            "false_negative": int(counts_matrix[1, 0]),
                            "true_positive": true_positive,
                        },
                    },
                    "per_class": {
                        "class_id": 1,
                        "class_name": concept,
                        "support": support_total,
                        "predicted": predicted_total,
                        "iou": metrics.get("foreground_miou"),
                        "dice": metrics.get("foreground_mdice"),
                        "precision": (true_positive / predicted_total) if predicted_total else None,
                        "recall": (true_positive / support_total) if support_total else None,
                        "false_negative": metrics.get("foreground_false_negative"),
                        "false_positive": metrics.get("foreground_false_positive"),
                        "boundary_precision": metrics.get("boundary_precision"),
                        "boundary_recall": metrics.get("boundary_recall"),
                        "boundary_f1": metrics.get("boundary_f1"),
                        "boundary_iou": metrics.get("foreground_boundary_iou"),
                        "hd95_px": metrics.get("foreground_hd95_median_px"),
                    },
                    "per_image": [
                        {
                            "image_key": row["image_key"],
                            "prediction_status": row["prediction_status"],
                            "foreground_miou": row["foreground_miou"],
                            "foreground_mdice": row["foreground_mdice"],
                            "foreground_boundary_iou": row["boundary_iou"],
                            "hd95_px": row["hd95_px"],
                        }
                        for row in pass_result["per_image"]
                    ],
                }
            )
        macro, distribution = _macro_distribution(per_reference, _METRIC_COLUMNS)
        metrics = dict(macro)
        # Aggregate per-image diagnostics by reference mean for the headline row.
        first_result = _evaluate_pass(
            product,
            selection,
            reference_views[reference_ids[0]],
            component_enabled=component_enabled,
            counts_reference=counts_reference,
            boundary_tolerance_px=boundary_tolerance_px,
        )
        per_image_rows = []
        for index, base_row in enumerate(first_result["per_image"]):
            aggregate = {
                key: (
                    base_row.get(key)
                    if key in ("image_key", "status", "width", "height", "annotation_status", "truth_scope", "eligible_pixels", "supported_pixels", "boundary_tolerance_px", "boundary_iou_band_px", "truth_concept_instance_count", "confirmed_empty", "truth_empty", "count_reference", "crop_count", "megaregion_count", "megaregion_distance_px")
                    else None
                )
                for key in _PER_IMAGE_COLUMNS
            }
            reference_rows = [
                _evaluate_pass(
                    product,
                    selection,
                    reference_views[ref_id],
                    component_enabled=component_enabled,
                    counts_reference=counts_reference,
                    boundary_tolerance_px=boundary_tolerance_px,
                )["per_image"][index]
                for ref_id in reference_ids
            ]
            for key in _PER_IMAGE_COLUMNS:
                if key in aggregate and aggregate[key] is not None:
                    continue
                values = [
                    row.get(key)
                    for row in reference_rows
                    if row.get(key) is not None and not isinstance(row.get(key), bool)
                ]
                if key == "prediction_status":
                    statuses = {row.get(key) for row in reference_rows}
                    aggregate[key] = statuses.pop() if len(statuses) == 1 else "mixed"
                elif key == "prediction_empty":
                    aggregate[key] = all(bool(row.get(key)) for row in reference_rows)
                elif values and all(isinstance(value, (int, float)) for value in values):
                    aggregate[key] = float(np.mean(values))
                else:
                    aggregate[key] = reference_rows[0].get(key)
            aggregate["truth_empty"] = base_row["truth_empty"]
            aggregate["confirmed_empty"] = base_row["confirmed_empty"]
            aggregate["reference_count"] = len(reference_ids)
            per_image_rows.append(aggregate)
        for ref_id in reference_ids:
            pass_result = _evaluate_pass(
                product,
                selection,
                reference_views[ref_id],
                component_enabled=component_enabled,
                counts_reference=counts_reference,
                boundary_tolerance_px=boundary_tolerance_px,
            )
            # accumulate boundary rows in reference order below
            pass_result["reference_id"] = ref_id
        per_image_boundaries = []
        coverage_accumulator: dict[tuple[str, Any], list[Mapping[str, Any]]] = {}
        for ref_id in reference_ids:
            pass_result = _evaluate_pass(
                product,
                selection,
                reference_views[ref_id],
                component_enabled=component_enabled,
                counts_reference=counts_reference,
                boundary_tolerance_px=boundary_tolerance_px,
            )
            per_image_boundaries.extend(pass_result["per_image_boundaries"])
            for row in pass_result["coverage_rows"]:
                coverage_accumulator.setdefault(
                    (row["image_key"], row.get("annotation_id")), []
                ).append(row)
        coverage_rows = []
        for values in coverage_accumulator.values():
            base = dict(values[0])
            for key in ("coverage", "component_coverage"):
                numeric = [
                    float(item[key])
                    for item in values
                    if item.get(key) is not None
                ]
                base[key] = float(np.mean(numeric)) if numeric else None
            base["reference_count"] = len(values)
            coverage_rows.append(base)
        first_metrics, first_counts, first_detail = _pass_metrics(
            first_result,
            selection=selection,
            product=product,
            component_enabled=component_enabled,
            counts_reference=counts_reference,
            boundary_tolerance_px=boundary_tolerance_px,
            connectivity=resolved_connectivity,
            explicit_tolerance=explicit_tolerance,
        )
        reference_level = {
            "mode": "one-shot",
            "reference_ids": list(reference_ids),
            "reference_count": len(reference_ids),
            "macro_mean": {key: macro.get(key) for key in _METRIC_COLUMNS},
            "distribution": distribution,
            "per_reference": per_reference,
        }
        extra_metrics: dict[str, Any] = {"reference_count": len(reference_ids)}
        for key in (
            "foreground_miou",
            "foreground_mdice",
            "foreground_boundary_iou",
            "foreground_boundary_iou_median",
            "foreground_hd95_median_px",
            "foreground_fn_share",
            "count_mae",
            "count_exact_rate",
        ):
            extra_metrics[f"reference_macro_mean_{key}"] = macro.get(key)
            stats = distribution.get(key)
            if stats is not None:
                extra_metrics[f"reference_{key}_min"] = stats["min"]
                extra_metrics[f"reference_{key}_median"] = stats["median"]
                extra_metrics[f"reference_{key}_max"] = stats["max"]
        metrics = {**metrics, **extra_metrics}
        counts_metrics = dict(first_counts)
        summary_confusion = first_detail["summary"]
        boundary_detail = first_detail["boundary"]
        boundary_iou = first_detail["boundary_iou"]
        run_provenance["reference_level"] = {
            "mode": "one-shot",
            "reference_ids": list(reference_ids),
        }
        evaluation_provenance["reference_level"] = {
            "mode": "one-shot",
            "reference_ids": list(reference_ids),
        }
    else:
        pass_result = _evaluate_pass(
            product,
            selection,
            primary_views,
            component_enabled=component_enabled,
            counts_reference=counts_reference,
            boundary_tolerance_px=boundary_tolerance_px,
        )
        metrics, counts_metrics, detail = _pass_metrics(
            pass_result,
            selection=selection,
            product=product,
            component_enabled=component_enabled,
            counts_reference=counts_reference,
            boundary_tolerance_px=boundary_tolerance_px,
            connectivity=resolved_connectivity,
            explicit_tolerance=explicit_tolerance,
        )
        per_image_rows = [
            {**row, "reference_count": 1} for row in pass_result["per_image"]
        ]
        per_image_boundaries = pass_result["per_image_boundaries"]
        coverage_rows = pass_result["coverage_rows"]
        summary_confusion = detail["summary"]
        boundary_detail = detail["boundary"]
        boundary_iou = detail["boundary_iou"]
        reference_level = None
    metric_columns = list(_METRIC_COLUMNS)
    if one_shot:
        metric_columns.extend(
            key for key in metrics if key not in metric_columns
        )
    _write_csv(
        out_dir / "metrics.csv",
        ["metric", "value"],
        [{"metric": name, "value": metrics.get(name)} for name in metric_columns],
    )
    _write_csv(out_dir / "per_image.csv", _PER_IMAGE_COLUMNS, per_image_rows)
    _write_csv(
        out_dir / "per_image_boundaries.csv",
        [
            "reference_id",
            "image_key",
            "class_id",
            "boundary_tolerance_px",
            "truth",
            "predicted",
            "truth_hits",
            "predicted_hits",
        ],
        per_image_boundaries,
    )
    _write_csv(
        out_dir / "per_object_coverage.csv",
        [
            "image_key",
            "annotation_id",
            "class_id",
            "visible_area",
            "coverage",
            "reason",
            "component_coverage",
            "component_id",
            "reference_count",
        ],
        coverage_rows,
    )
    if one_shot:
        for name in (
            "per_class.csv",
            "confusion_matrix.csv",
            "confusion_matrix_normalized.csv",
            "confusion.pdf",
        ):
            (out_dir / name).unlink(missing_ok=True)
    else:
        per_class_child = per_image_rows[0] if per_image_rows else {}
        per_class_rows = [
            {
                "class_id": 1,
                "class_name": concept,
                "support": int(summary_confusion["counts"][1][0] + summary_confusion["counts"][1][1]),
                "predicted": int(summary_confusion["counts"][0][1] + summary_confusion["counts"][1][1]),
                "iou": metrics.get("foreground_miou"),
                "dice": metrics.get("foreground_mdice"),
                "precision": (
                    summary_confusion["counts"][1][1]
                    / (summary_confusion["counts"][1][1] + summary_confusion["counts"][0][1])
                    if (summary_confusion["counts"][1][1] + summary_confusion["counts"][0][1])
                    else None
                ),
                "recall": (
                    summary_confusion["counts"][1][1]
                    / (summary_confusion["counts"][1][1] + summary_confusion["counts"][1][0])
                    if (summary_confusion["counts"][1][1] + summary_confusion["counts"][1][0])
                    else None
                ),
                "false_negative": metrics.get("foreground_false_negative"),
                "false_positive": metrics.get("foreground_false_positive"),
                "boundary_precision": boundary_detail["boundary_precision"],
                "boundary_recall": boundary_detail["boundary_recall"],
                "boundary_f1": boundary_detail["boundary_f1"],
                "boundary_iou": boundary_iou,
                "hd95_px": metrics.get("foreground_hd95_median_px"),
                "hd95_images": metrics.get("foreground_hd95_images"),
            }
        ]
        _write_csv(out_dir / "per_class.csv", list(per_class_rows[0].keys()), per_class_rows)
        first_matrix = np.asarray(summary_confusion["counts"], dtype=np.float64)
        row_sums = first_matrix.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            normalized = np.where(row_sums[:, None] > 0, first_matrix / row_sums[:, None], np.nan)
        class_names = ["background", concept]
        _write_csv(
            out_dir / "confusion_matrix.csv",
            ["truth\\prediction", *class_names],
            [
                {
                    "truth\\prediction": class_names[index],
                    **{class_names[column]: int(first_matrix[index, column]) for column in range(2)},
                }
                for index in range(2)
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
                        for column in range(2)
                    },
                }
                for index in range(2)
            ],
        )
        try:
            from ....utils.confusion import render_confusion_matrix

            render_confusion_matrix(
                out_dir / "confusion.pdf",
                class_names,
                normalized,
                title="Row-normalized confusion matrix (known truth)",
                bounded=True,
            )
        except Exception:  # noqa: BLE001 - optional rendering report
            (out_dir / "confusion.pdf").unlink(missing_ok=True)
    summary_payload: dict[str, Any] = {
        "status": "complete",
        "format": EVALUATION_FORMAT,
        "prediction_manifest_sha256": manifest_digest,
        "metrics": {name: metrics.get(name) for name in metric_columns},
        "counts": counts_metrics,
        "condition": manifest["condition"],
        "feature_view": manifest["feature_view"],
        "method": manifest["method"],
        "component_export": manifest["component_export"],
        "counts_declaration": manifest.get("counts_declaration"),
        "connectivity": resolved_connectivity,
        "categories": [concept],
        "images": [row.image_key for row in selection.rows],
        "per_image_eligibility": {
            row.image_key: {
                "annotation_status": row.annotation_status,
                "truth_scope": row.scope,
                "eligible_pixels": int(np.asarray(row.eligible).sum()),
                "confirmed_empty": row.confirmed_empty,
            }
            for row in selection.rows
        },
    }
    if reference_level is not None:
        summary_payload["reference_level"] = reference_level
    _write_json(out_dir / "run_provenance.json", run_provenance)
    _write_json(out_dir / "evaluation_provenance.json", evaluation_provenance)
    _write_json(out_dir / "summary.json", summary_payload)
    return ExemplarEvaluation(
        status="complete",
        out_dir=out_dir,
        metrics=metrics,
        per_image=tuple(per_image_rows),
        summary=summary_payload,
        evaluation_provenance=evaluation_provenance,
        run_provenance=run_provenance,
    )


def _truth_categories_for_product(product: ExemplarProduct, requested: Sequence[str]) -> tuple[str, ...]:
    concept = str(product.manifest["concept"])
    names = tuple(str(name) for name in requested)
    if names and names != (concept,):
        raise ValueError(
            "incompatible_categories: requested categories must match the exemplar product concept"
        )
    return (concept,)


def evaluate_online_exemplar(
    request: ExemplarRequest, product_root: Path, out_dir: Path
) -> ExemplarEvaluation:
    product = open_exemplar_product(Path(product_root))
    if request.truth_data is None or request.coco_instances is None:
        raise ValueError("online exemplar evaluation needs paired truth and COCO inputs")
    categories = _truth_categories_for_product(product, request.categories)
    truth = load_exemplar_truth(
        Path(request.truth_data),
        Path(request.coco_instances),
        categories=categories,
        assume_annotations_complete=bool(request.assume_annotations_complete),
        input_bbox_format=str(request.input_bbox_format),
        published_images={
            key: {
                "width": int(record.width),
                "height": int(record.height),
                "image_sha256": "",
            }
            for key, record in product.records.items()
        },
    )
    return evaluate_exemplar_product(
        product,
        truth,
        counts_reference=request.counts_reference,
        counts_reference_semantics=request.counts_reference_semantics,
        out_dir=Path(out_dir),
        boundary_tolerance_px=request.boundary_tolerance_px,
        connectivity=request.connectivity,
    )


def evaluate_exemplar_request(
    request: ExemplarRequest,
    *,
    command_line: str | None = None,
    explicit_options: frozenset[str] = frozenset(),
) -> RunOutcome:
    if not isinstance(request, ExemplarRequest) or not request.offline:
        raise ValueError("evaluate_exemplar_request needs an offline ExemplarRequest")
    if request.predictions is None or request.truth_data is None or request.coco_instances is None:
        raise ValueError("offline evaluation needs predictions, truth and COCO inputs")
    from .runtime import _exemplar_logging_request

    return _evaluate_exemplar_lifecycle(
        _exemplar_logging_request(request),
        exemplar_request=request,
        command_line=command_line,
        explicit_options=explicit_options,
    )


@_run_lifecycle("exemplar", reraise_errors=True)
def _evaluate_exemplar_lifecycle(
    request_map: Mapping[str, Any],
    *,
    exemplar_request: ExemplarRequest,
    command_line: str | None = None,
    explicit_options: frozenset[str] = frozenset(),
) -> RunOutcome:
    from ..runtime import (
        EXIT_COMPLETE,
        EXIT_PARTIAL,
        _apply_cpu_budget,
        _prepare_out_dir,
    )

    request = exemplar_request
    if request.predictions is None or request.truth_data is None or request.coco_instances is None:
        raise ValueError("offline evaluation needs predictions, truth and COCO inputs")
    product = open_exemplar_product(Path(request.predictions))
    categories = _truth_categories_for_product(product, request.categories)
    truth = load_exemplar_truth(
        Path(request.truth_data),
        Path(request.coco_instances),
        categories=categories,
        assume_annotations_complete=bool(request.assume_annotations_complete),
        input_bbox_format=str(request.input_bbox_format),
    )
    _validate_inputs(
        product,
        truth,
        counts_reference=request.counts_reference,
        counts_reference_semantics=request.counts_reference_semantics,
        boundary_tolerance_px=request.boundary_tolerance_px,
        connectivity=request.connectivity,
    )
    protected = tuple(
        Path(value)
        for value in (
            request.predictions,
            request.truth_data,
            request.coco_instances,
        )
        if value is not None
    )
    cpus = _apply_cpu_budget(request.cpus)
    try:
        out = _prepare_out_dir(request_map, protected)
    except (ValueError, FileExistsError) as exc:
        raise ValueError(str(exc)) from exc
    evaluation = evaluate_exemplar_product(
        product,
        truth,
        counts_reference=request.counts_reference,
        counts_reference_semantics=request.counts_reference_semantics,
        out_dir=out,
        boundary_tolerance_px=request.boundary_tolerance_px,
        connectivity=request.connectivity,
    )
    status = "complete" if evaluation.status == "complete" else "incomplete"
    return RunOutcome(
        status=status,
        exit_code=EXIT_COMPLETE if status == "complete" else EXIT_PARTIAL,
        record={
            "operation": "exemplar-evaluate",
            "status": status,
            "out_dir": str(evaluation.out_dir),
            "metrics": dict(evaluation.metrics),
            "summary": dict(evaluation.summary),
            "command_line": command_line,
            "cpus": cpus,
        },
    )
