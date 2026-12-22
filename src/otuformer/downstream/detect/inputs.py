"""Detection selections: strict paths, declared bbox truth and completeness."""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ...data.coco import BBOX_FORMATS, CocoSourceError, index_coco, load_coco_source
from ...data.paths import ReferenceError, normalize_key, require_contained, resolve_reference
from ...data.provenance import canonical_digest, snapshot_bytes
from .records import CategoryMap, DetectionRow, DetectionSelection

__all__ = [
    "DetectionInputError",
    "load_detection_selection",
    "validate_disjoint_detection_selections",
]

ANNOTATION_STATUSES = ("complete", "partial", "unknown")
_RESERVED_COLUMNS = frozenset(
    {"image", "id", "coco_image_id", "annotation_status", "confirmed_empty"}
)
_TRUTHY = frozenset({"1", "true", "yes", "y", "t"})
_FALSY = frozenset({"0", "false", "no", "n", "f", ""})
_BBOX_EPSILON = 1e-6


class DetectionInputError(ValueError):
    """Invalid detection selection; raised before any output is created."""

    def __init__(
        self, code: str, message: str, *, details: Mapping[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})


def _read_csv(selection: Path) -> tuple[list[dict[str, str]], list[str], bytes]:
    path = Path(selection)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise DetectionInputError(
            "unreadable_selection", f"cannot read the CSV: {exc}"
        ) from exc
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DetectionInputError(
            "selection_not_utf8", f"the CSV is not UTF-8: {exc}"
        ) from exc
    reader = csv.DictReader(io.StringIO(text))
    columns = list(reader.fieldnames or [])
    if not columns or "image" not in columns:
        raise DetectionInputError(
            "missing_image_column", "the CSV needs an 'image' column"
        )
    if len(set(columns)) != len(columns):
        raise DetectionInputError("duplicate_column", "the CSV repeats a column name")
    rows: list[dict[str, str]] = []
    for row in reader:
        if any(value is None for value in row.values()):
            raise DetectionInputError(
                "malformed_row", "a CSV row has fewer fields than the header"
            )
        rows.append({key: str(value) for key, value in row.items()})
    if not rows:
        raise DetectionInputError("empty_selection", "the CSV selects no images")
    return rows, columns, data


def _flag(row: Mapping[str, str], column: str) -> bool | None:
    text = (row.get(column) or "").strip().lower()
    if text in _TRUTHY:
        return True
    if text in _FALSY:
        return False
    raise DetectionInputError(
        "invalid_flag",
        f"CSV column {column!r} holds {row.get(column)!r}; use true/false",
    )


def _decode_image(path: Path) -> tuple[int, int, Any]:
    import warnings

    from PIL import Image, UnidentifiedImageError

    try:
        data, snapshot = snapshot_bytes(path)
    except OSError as exc:
        raise DetectionInputError(
            "unreadable_image", f"cannot read image {path}: {exc}"
        ) from exc
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                width, height = image.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise DetectionInputError(
            "image_decode_failed", f"cannot decode image {path}: {exc}"
        ) from exc
    if width <= 0 or height <= 0:
        raise DetectionInputError(
            "image_decode_failed", f"image {path} has an empty extent"
        )
    return int(width), int(height), snapshot


def _resolve_categories(
    index: Any,
    requested: tuple[str, ...],
    expected: CategoryMap | None,
) -> CategoryMap:
    by_name: dict[str, list[int]] = {}
    by_id: dict[int, str] = {}
    for category_id, category in index.categories_by_id.items():
        name = category.get("name")
        if isinstance(name, str) and name.strip():
            clean = name.strip()
            by_name.setdefault(clean, []).append(int(category_id))
            by_id[int(category_id)] = clean

    if expected is not None:
        if requested and tuple(name.strip() for name in requested) != expected.names:
            raise DetectionInputError(
                "incompatible_categories",
                "--categories must match the expected class names",
            )
        for source_id, name in zip(expected.source_ids, expected.names):
            if by_id.get(source_id) != name:
                raise DetectionInputError(
                    "incompatible_categories",
                    "the expected class map does not match the COCO source",
                )
        return expected

    if requested:
        names = tuple(
            dict.fromkeys(name.strip() for name in requested if name.strip())
        )
        if not names:
            raise DetectionInputError(
                "empty_category_selection", "requested categories are empty"
            )
        if len(names) != len(requested):
            # Repeating the same exact name is harmless and deduplicated.
            if set(names) != {name.strip() for name in requested}:
                raise DetectionInputError(
                    "empty_category_selection", "category names must be nonempty"
                )
    else:
        names = tuple(by_id[category_id] for category_id in sorted(by_id))
    if not names:
        raise DetectionInputError(
            "empty_category_selection", "the COCO source declares no usable category names"
        )
    source_ids: list[int] = []
    for name in names:
        matches = by_name.get(name, [])
        if not matches:
            raise DetectionInputError(
                "unknown_category", f"category {name!r} is not in the COCO source"
            )
        if len(matches) > 1:
            raise DetectionInputError(
                "ambiguous_category",
                f"category name {name!r} is ambiguous in the COCO source",
            )
        source_ids.append(int(matches[0]))
    return CategoryMap(tuple(names), tuple(source_ids))


def _validate_declared_annotation(
    annotation: Mapping[str, object],
    categories: CategoryMap,
    width: int,
    height: int,
) -> None:
    try:
        category_id = int(annotation.get("category_id"))  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise DetectionInputError(
            "invalid_annotation", "annotation category id is not an integer"
        ) from exc
    selected = category_id in categories.source_ids
    if "ignore" in annotation:
        marker = annotation["ignore"]
        if not (
            isinstance(marker, bool)
            or (isinstance(marker, int) and not isinstance(marker, bool) and marker in (0, 1))
        ):
            raise DetectionInputError(
                "unsupported_ignore",
                "selected annotation 'ignore' must be Boolean or 0/1",
            )
    if annotation.get("iscrowd") not in (0, 1):
        raise DetectionInputError(
            "invalid_iscrowd", "selected annotation iscrowd must be 0 or 1"
        )
    ignored = annotation.get("iscrowd") == 1 or annotation.get("ignore") in (True, 1)
    if not selected and not ignored:
        return
    bbox = annotation.get("bbox")
    if (
        not isinstance(bbox, (list, tuple))
        or len(bbox) != 4
        or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and np.isfinite(float(value))
            for value in bbox
        )
    ):
        raise DetectionInputError(
            "invalid_bbox", "selected annotation bbox must be four finite numbers"
        )
    x, y, box_w, box_h = (float(value) for value in bbox)
    if box_w <= 0.0 or box_h <= 0.0:
        raise DetectionInputError(
            "nonpositive_bbox",
            "selected annotation bbox must have positive width and height",
        )
    if (
        x < 0.0
        or y < 0.0
        or x + box_w > float(width) + _BBOX_EPSILON
        or y + box_h > float(height) + _BBOX_EPSILON
    ):
        raise DetectionInputError(
            "bbox_out_of_bounds",
            "selected annotation bbox lies outside the source image extent",
        )



def load_detection_selection(
    selection: Path,
    *,
    coco_instances: Path,
    image_root: Path | None,
    categories: tuple[str, ...] = (),
    annotations_complete: bool = False,
    group_column: str | None = None,
    input_bbox_format: str = "xywh",
    expected_categories: CategoryMap | None = None,
) -> DetectionSelection:
    """Validate one detection selection into strict original-space truth."""
    if input_bbox_format not in BBOX_FORMATS:
        raise DetectionInputError(
            "invalid_bbox_format",
            f"unknown input bbox format {input_bbox_format!r}",
        )
    if not isinstance(annotations_complete, bool):
        raise DetectionInputError(
            "invalid_flag", "annotations_complete must be a Boolean"
        )
    if expected_categories is not None and not isinstance(expected_categories, CategoryMap):
        raise DetectionInputError(
            "invalid_categories", "expected_categories must be a CategoryMap"
        )
    rows_in, columns, selection_bytes = _read_csv(Path(selection))
    if group_column is not None and group_column not in columns:
        raise DetectionInputError(
            "missing_group_column",
            f"the CSV has no group column {group_column!r}",
        )
    try:
        payload, coco_snapshot = load_coco_source(Path(coco_instances))
        index = index_coco(
            "instances",
            payload,
            coco_snapshot,
            input_bbox_format=input_bbox_format,
        )
    except CocoSourceError as exc:
        raise DetectionInputError(
            "invalid_coco_source",
            exc.issues[0].message if exc.issues else "the COCO source is invalid",
        ) from exc
    class_map = _resolve_categories(index, tuple(categories), expected_categories)

    image_root_path = None if image_root is None else Path(image_root).expanduser().resolve()
    coco_by_key: dict[str, dict[str, Any]] = {}
    for image_id, image in index.images_by_id.items():
        file_name = image.get("file_name")
        if not isinstance(file_name, str) or not file_name.strip():
            continue
        if image_root_path is None:
            key = normalize_key(file_name)
        else:
            try:
                key, _ = resolve_reference(image_root_path, file_name, basename_fallback=False)
            except ReferenceError as exc:
                raise DetectionInputError(exc.code, str(exc)) from exc
        if key in coco_by_key:
            raise DetectionInputError(
                "duplicate_coco_image",
                f"two COCO images resolve to the same key {key!r}",
            )
        coco_by_key[key] = image

    rows: list[DetectionRow] = []
    protected: list[Path] = [
        Path(selection).expanduser().resolve(),
        Path(coco_instances).expanduser().resolve(),
    ]
    seen_keys: set[str] = set()
    seen_files: set[str] = set()
    identity_rows: list[dict[str, Any]] = []
    for source_row in rows_in:
        reference = str(source_row.get("image") or "").strip()
        if not reference:
            raise DetectionInputError("empty_reference", "an image reference is empty")
        if Path(reference).is_absolute():
            raise DetectionInputError(
                "absolute_reference",
                f"image reference {reference!r} is absolute; detection selections "
                "are relative to their root",
            )
        if image_root_path is None:
            file_key = normalize_key(reference)
            path = None
            image_snapshot = None
            width = height = None
            image_sha256 = ""
        else:
            try:
                file_key, path = resolve_reference(
                    image_root_path, reference, basename_fallback=False
                )
                require_contained(image_root_path, path, reference)
            except ReferenceError as exc:
                raise DetectionInputError(exc.code, str(exc)) from exc
            width, height, image_snapshot = _decode_image(path)
            image_sha256 = image_snapshot.sha256
            protected.append(path)
        if file_key in seen_files:
            raise DetectionInputError(
                "duplicate_selection", f"image {reference!r} is selected more than once"
            )
        seen_files.add(file_key)

        stable_id = str(source_row.get("id") or "").strip()
        image_key = stable_id or file_key
        if image_key in seen_keys:
            raise DetectionInputError(
                "duplicate_selection", f"image {image_key!r} is selected more than once"
            )
        seen_keys.add(image_key)

        coco_image = coco_by_key.get(file_key)
        if coco_image is None:
            raise DetectionInputError(
                "missing_truth",
                f"image {file_key!r} has no annotation record in the COCO source",
            )
        coco_image_id = int(coco_image["id"])
        declared = (int(coco_image.get("width") or 0), int(coco_image.get("height") or 0))
        if width is None:
            width, height = declared
        if declared != (width, height):
            raise DetectionInputError(
                "conflicting_dimensions",
                f"image {file_key!r} is {width}x{height} but its COCO record "
                f"declares {declared}",
            )
        raw_coco_id = str(source_row.get("coco_image_id") or "").strip()
        if raw_coco_id:
            try:
                given_coco_id = int(raw_coco_id)
            except ValueError as exc:
                raise DetectionInputError(
                    "invalid_coco_image_id", "coco_image_id must be an integer"
                ) from exc
            if given_coco_id != coco_image_id:
                raise DetectionInputError(
                    "conflicting_coco_image_id",
                    f"coco_image_id {given_coco_id} does not agree with source "
                    f"filename record {coco_image_id} for {file_key!r}",
                )

        annotations = tuple(index.annotations_by_image.get(coco_image_id, ()))
        for annotation in annotations:
            _validate_declared_annotation(annotation, class_map, width, height)

        status = (source_row.get("annotation_status") or "").strip().lower() or None
        if status is None:
            if not annotations_complete:
                raise DetectionInputError(
                    "missing_annotation_status",
                    f"image {image_key!r} has no annotation_status and "
                    "--assume-annotations-complete was not given",
                )
            status = "complete"
        if status not in ANNOTATION_STATUSES:
            raise DetectionInputError(
                "invalid_annotation_status",
                f"image {image_key!r} annotation_status {status!r} is invalid",
            )
        if status != "complete":
            raise DetectionInputError(
                "incomplete_annotations",
                f"image {image_key!r} is declared {status!r}; detection requires "
                "complete selected-category annotations",
            )
        declared_empty = _flag(source_row, "confirmed_empty")
        if not annotations:
            if declared_empty is not True:
                raise DetectionInputError(
                    "unconfirmed_empty",
                    f"image {image_key!r} has no annotations; declare "
                    "confirmed_empty=true with completeness",
                )
        elif declared_empty:
            raise DetectionInputError(
                "contradictory_empty",
                f"image {image_key!r} is confirmed empty but carries annotations",
            )
        group_value = None
        if group_column is not None:
            group_value = str(source_row.get(group_column) or "").strip()
            if not group_value:
                raise DetectionInputError(
                    "empty_group_value",
                    f"image {image_key!r} has an empty {group_column!r} value",
                )
        metadata = {
            column: str(value or "")
            for column, value in source_row.items()
            if column not in _RESERVED_COLUMNS
        }
        row_identity = {
            "image_key": image_key,
            "image_ref": reference,
            "image_sha256": image_sha256,
            "coco_image_id": coco_image_id,
            "group": group_value,
            "annotations": [canonical_digest(annotation) for annotation in annotations],
        }
        rows.append(
            DetectionRow(
                image_key=image_key,
                image_ref=reference,
                path=path,
                width=int(width),
                height=int(height),
                image_sha256=image_sha256,
                image_snapshot=image_snapshot,
                coco_image_id=coco_image_id,
                annotations=annotations,
                identity=row_identity,
            )
        )
        identity_rows.append(row_identity)

    identity = {
        "selection_sha256": hashlib.sha256(selection_bytes).hexdigest(),
        "coco_sha256": coco_snapshot.sha256,
        "bbox_format": dict(index.bbox_format),
        "categories": list(class_map.names),
        "source_ids": list(class_map.source_ids),
        "annotations_complete": bool(annotations_complete),
        "group_column": group_column,
        "rows": identity_rows,
    }
    identity["digest"] = canonical_digest(identity)
    return DetectionSelection(
        rows=tuple(rows),
        categories=class_map,
        identity=identity,
        protected_paths=tuple(dict.fromkeys(protected)),
    )


def validate_disjoint_detection_selections(
    train: DetectionSelection, val: DetectionSelection
) -> None:
    """Reject shared image identities, bytes or declared specimen groups."""
    if train.categories != val.categories:
        raise DetectionInputError(
            "incompatible_categories",
            "train and validation selections use different class schemas",
        )
    shared_keys = {row.image_key for row in train.rows} & {
        row.image_key for row in val.rows
    }
    if shared_keys:
        raise DetectionInputError(
            "overlap_selection",
            "train and validation selections share image key(s): "
            + ", ".join(sorted(shared_keys)[:3]),
        )
    shared_content = {
        row.image_sha256 for row in train.rows if row.image_sha256
    } & {row.image_sha256 for row in val.rows if row.image_sha256}
    if shared_content:
        raise DetectionInputError(
            "overlap_content",
            "train and validation selections share image content; filenames alone "
            "are not specimen identity",
        )
    train_groups = {
        str(row.get("group"))
        for row in train.identity.get("rows", [])
        if row.get("group") is not None
    }
    val_groups = {
        str(row.get("group"))
        for row in val.identity.get("rows", [])
        if row.get("group") is not None
    }
    shared_groups = train_groups & val_groups
    if shared_groups:
        group_column = train.identity.get("group_column") or val.identity.get("group_column")
        raise DetectionInputError(
            "overlap_group",
            f"train and validation groups overlap on {group_column!r}: "
            + ", ".join(sorted(shared_groups)[:3]),
        )
