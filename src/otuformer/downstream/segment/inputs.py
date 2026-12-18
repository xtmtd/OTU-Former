"""Segment selections: strict paths, category schema, completeness and void.

This adapter owns the segment-specific supervision protocol on top of the shared
COCO reader/decoder. Selection precedes computation: a CSV (or directory) decides
which images are named, the COCO source supplies truth, and nothing is silently
intersected or randomly split. CSV references resolve relative to the image root
without the legacy basename fallback; a ``void_mask`` resolves relative to the
supervision CSV instead, so an overlay can travel with the split list.
"""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ...data.coco import CocoSourceError, index_coco, load_coco_source
from ...data.paths import (
    ReferenceError,
    iter_image_files,
    normalize_key,
    relative_key,
    require_contained,
    resolve_reference,
)
from ...data.provenance import canonical_digest, snapshot_bytes
from ...data.records import FileSnapshot
from .records import (
    ClassSchema,
    PredictionInventory,
    SegmentRow,
    SegmentSelection,
)

__all__ = [
    "SegmentInputError",
    "load_prediction_inventory",
    "load_supervision",
]

ANNOTATION_STATUSES = ("complete", "partial", "unknown")
_RESERVED_COLUMNS = frozenset({"image", "void_mask", "annotation_status", "confirmed_empty"})
_TRUTHY = frozenset({"1", "true", "yes", "y", "t"})
_FALSY = frozenset({"0", "false", "no", "n", "f", ""})


class SegmentInputError(ValueError):
    """Invalid segment selection; nothing is written before this is raised."""

    def __init__(self, code: str, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})


def _read_csv(selection: Path) -> tuple[list[dict[str, str]], list[str], bytes]:
    try:
        data = Path(selection).read_bytes()
    except OSError as exc:
        raise SegmentInputError("unreadable_selection", f"cannot read the CSV: {exc}") from exc
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SegmentInputError(
            "selection_not_utf8", f"the CSV is not UTF-8: {exc}"
        ) from exc
    reader = csv.DictReader(io.StringIO(text))
    columns = list(reader.fieldnames or [])
    if not columns or "image" not in columns:
        raise SegmentInputError(
            "missing_image_column", "the CSV needs an 'image' column"
        )
    if len(set(columns)) != len(columns):
        raise SegmentInputError("duplicate_column", "the CSV repeats a column name")
    rows = [dict(row) for row in reader]
    if not rows:
        raise SegmentInputError("empty_selection", "the CSV selects no images")
    return rows, columns, data


def _strict_reference(root: Path, reference: Any, *, what: str = "image") -> tuple[str, Path]:
    text = "" if reference is None else str(reference).strip()
    if not text:
        raise SegmentInputError("empty_reference", f"an {what} reference is empty")
    if Path(text).is_absolute():
        raise SegmentInputError(
            "absolute_reference",
            f"{what} reference {text!r} is absolute; segment selections are "
            "relative to their root",
        )
    try:
        return resolve_reference(root, text, basename_fallback=False)
    except ReferenceError as exc:
        raise SegmentInputError(exc.code, str(exc)) from exc


def _flag(row: Mapping[str, str], column: str) -> bool | None:
    text = (row.get(column) or "").strip().lower()
    if text in _TRUTHY:
        return True
    if text in _FALSY:
        return False
    raise SegmentInputError(
        "invalid_flag",
        f"CSV column {column!r} holds {row.get(column)!r}; use true/false",
    )


def _decode_image(path: Path, on_bytes=None) -> tuple[int, int, FileSnapshot]:
    """Read verified RGB bytes once: dims and digest describe the same bytes."""
    from PIL import Image, UnidentifiedImageError
    import warnings

    data, snapshot = snapshot_bytes(path)
    if on_bytes is not None:
        on_bytes(snapshot.sha256)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                width, height = image.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise SegmentInputError(
            "image_decode_failed", f"cannot decode image {path}: {exc}"
        ) from exc
    if width <= 0 or height <= 0:
        raise SegmentInputError(
            "image_decode_failed", f"image {path} has an empty extent"
        )
    return int(width), int(height), snapshot


def _void_mask(
    selection: Path, row: Mapping[str, str], width: int, height: int
) -> tuple[Any, FileSnapshot] | None:
    text = (row.get("void_mask") or "").strip()
    if not text:
        return None
    if Path(text).is_absolute():
        raise SegmentInputError(
            "absolute_void_reference",
            f"void_mask {text!r} is absolute; it resolves relative to the CSV",
        )
    base = Path(selection).parent
    try:
        _, path = _strict_reference(base, text, what="void_mask")
        require_contained(base, path, text)
    except ReferenceError as exc:
        raise SegmentInputError(exc.code, str(exc)) from exc
    from PIL import Image

    from io import BytesIO

    data, snapshot = snapshot_bytes(path)
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format != "PNG":
                raise SegmentInputError(
                    "invalid_void_format",
                    f"void_mask {text!r} must be a PNG, got {image.format!r}",
                )
            if image.mode != "L":
                raise SegmentInputError(
                    "invalid_void_format",
                    f"void_mask {text!r} must be 8-bit grayscale (color type 0, "
                    f"mode 'L'), got mode {image.mode!r}",
                )
            image.load()
            values = np.asarray(image, dtype=np.uint8)
    except SegmentInputError:
        raise
    except (OSError, ValueError) as exc:
        raise SegmentInputError(
            "invalid_void_format", f"cannot read void_mask {text!r}: {exc}"
        ) from exc
    if values.shape != (height, width):
        raise SegmentInputError(
            "void_size_mismatch",
            f"void_mask {text!r} is {values.shape[1]}x{values.shape[0]} but the "
            f"image is {width}x{height}",
        )
    if not np.isin(values, (0, 255)).all():
        raise SegmentInputError(
            "nonbinary_void",
            f"void_mask {text!r} may hold only 0 (no override) or 255 (void)",
        )
    return values, snapshot


def _category_schema(
    index: Any, categories: tuple[str, ...], expected_schema: ClassSchema | None
) -> ClassSchema:
    by_name: dict[str, list[int]] = {}
    for category_id, category in index.categories_by_id.items():
        name = category.get("name")
        if isinstance(name, str) and name.strip():
            by_name.setdefault(name.strip(), []).append(int(category_id))
    if expected_schema is not None:
        names = tuple(expected_schema.names)
    elif categories:
        names = tuple(dict.fromkeys(name.strip() for name in categories))
    else:
        names = tuple(
            str(index.categories_by_id[category_id]["name"]).strip()
            for category_id in sorted(index.categories_by_id)
            if isinstance(index.categories_by_id[category_id].get("name"), str)
            and str(index.categories_by_id[category_id]["name"]).strip()
        )
    if not names:
        raise SegmentInputError(
            "empty_category_selection", "the COCO source declares no usable category names"
        )
    source_ids: list[int] = []
    for name in names:
        matches = by_name.get(name, [])
        if not matches:
            raise SegmentInputError(
                "unknown_category", f"category {name!r} is not in the COCO source"
            )
        if len(matches) > 1:
            raise SegmentInputError(
                "ambiguous_category",
                f"category name {name!r} is ambiguous in the COCO source",
            )
        source_ids.append(int(matches[0]))
    return ClassSchema.build(tuple(names), tuple(source_ids))


def load_supervision(
    selection: Path,
    *,
    coco_instances: Path,
    image_root: Path | None,
    categories: tuple[str, ...] = (),
    annotations_complete: bool = False,
    group_column: str | None = None,
    input_bbox_format: str = "xywh",
    expected_schema: ClassSchema | None = None,
    published_images: Mapping[str, object] | None = None,
    allow_missing_published: bool = False,
) -> SegmentSelection:
    """Validate one supervised selection into verify-then-compute rows."""
    if categories and expected_schema is not None:
        if tuple(categories) != tuple(expected_schema.names):
            raise SegmentInputError(
                "incompatible_categories",
                "--categories must match the prediction product's class names",
            )
    rows_in, columns, selection_bytes = _read_csv(selection)
    if group_column is not None and group_column not in columns:
        raise SegmentInputError(
            "missing_group_column",
            f"the CSV has no group column {group_column!r}",
        )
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
    schema = _category_schema(index, categories, expected_schema)
    if expected_schema is not None and schema.names != tuple(expected_schema.names):
        raise SegmentInputError(
            "incompatible_categories",
            "the prediction product's classes do not map onto this COCO source",
        )

    coco_by_key: dict[str, Any] = {}
    for image_id, image in index.images_by_id.items():
        file_name = image.get("file_name")
        if not isinstance(file_name, str) or not file_name.strip():
            continue
        if image_root is None:
            key = normalize_key(file_name)
        else:
            try:
                key, _ = resolve_reference(
                    Path(image_root), file_name, basename_fallback=False
                )
            except ReferenceError as exc:
                raise SegmentInputError(
                    "coco_image_not_found",
                    f"COCO image {file_name!r} does not resolve under the image "
                    f"root: {exc}",
                ) from exc
        if key in coco_by_key:
            raise SegmentInputError(
                "duplicate_coco_image",
                f"two COCO images resolve to the same selection key {key!r}",
            )
        coco_by_key[key] = image

    rows: list[SegmentRow] = []
    protected: list[Path] = [Path(selection).expanduser().resolve(), Path(coco_instances).resolve()]
    seen_keys: set[str] = set()
    identity_rows: list[dict[str, Any]] = []
    for source_row in rows_in:
        if image_root is None:
            reference = str(source_row.get("image") or "").strip()
            if not reference:
                raise SegmentInputError("empty_reference", "an image reference is empty")
            key = normalize_key(reference)
            if key not in published_images and not allow_missing_published:
                raise SegmentInputError(
                    "missing_image",
                    f"image {reference!r} is not in the published product",
                )
        else:
            key, path = _strict_reference(Path(image_root), source_row.get("image"))
            protected.append(path)
        if key in seen_keys:
            raise SegmentInputError(
                "duplicate_selection", f"image {key!r} is selected more than once"
            )
        seen_keys.add(key)

        if image_root is None:
            published = (published_images or {}).get(key)
            if not isinstance(published, Mapping):
                if not allow_missing_published:
                    raise SegmentInputError(
                        "missing_image", f"no published identity for {key!r}"
                    )
                # Evaluation keeps the truth identity when the prediction for an
                # image failed: dimensions come from the COCO declaration and the
                # evaluator reports the missing coverage instead of refusing.
                coco_entry = coco_by_key.get(key)
                if coco_entry is None:
                    raise SegmentInputError(
                        "missing_image", f"no published identity for {key!r}"
                    )
                published = {
                    "width": int(coco_entry.get("width") or 0),
                    "height": int(coco_entry.get("height") or 0),
                    "image_sha256": "",
                }
            width = int(published["width"])
            height = int(published["height"])
            image_sha256 = str(published["image_sha256"])
            image_snapshot = None
        else:
            width, height, image_snapshot = _decode_image(path)
            image_sha256 = image_snapshot.sha256

        coco_image = coco_by_key.get(key)
        if coco_image is None:
            raise SegmentInputError(
                "missing_truth",
                f"image {key!r} has no annotation record in the COCO source",
            )
        declared = (coco_image.get("width"), coco_image.get("height"))
        if declared != (width, height):
            raise SegmentInputError(
                "conflicting_dimensions",
                f"image {key!r} is {width}x{height} but its COCO record declares "
                f"{declared}",
            )
        annotations = tuple(index.annotations_by_image.get(int(coco_image["id"]), ()))

        status = (source_row.get("annotation_status") or "").strip().lower() or None
        if status is None:
            if not annotations_complete:
                raise SegmentInputError(
                    "missing_annotation_status",
                    f"image {key!r} has no annotation_status and "
                    "--assume-annotations-complete was not given",
                )
            status = "complete"
        if status not in ANNOTATION_STATUSES:
            raise SegmentInputError(
                "invalid_annotation_status",
                f"image {key!r} has annotation_status {status!r}",
            )
        if status != "complete":
            raise SegmentInputError(
                "incomplete_annotations",
                f"image {key!r} is declared {status!r}; v1 supervises only "
                "complete selected-category annotations",
            )
        declared_empty = _flag(source_row, "confirmed_empty")
        if not annotations:
            if declared_empty is not True:
                raise SegmentInputError(
                    "unconfirmed_empty",
                    f"image {key!r} has no annotations; an entirely unannotated "
                    "row needs confirmed_empty=true plus the completeness declaration",
                )
        elif declared_empty:
            raise SegmentInputError(
                "contradictory_empty",
                f"image {key!r} is confirmed empty but carries annotations",
            )

        # A void mask is a supervision file, not RGB: even a cache/offline row
        # resolves it relative to the CSV and validates it against the image dims.
        void = _void_mask(Path(selection), source_row, width, height)
        if void is not None:
            protected.append(void[1].path)
        metadata = {
            column: str(value or "")
            for column, value in source_row.items()
            if column not in _RESERVED_COLUMNS
        }
        if group_column is not None and not metadata.get(group_column, "").strip():
            raise SegmentInputError(
                "empty_group_value",
                f"image {key!r} has an empty {group_column!r} value",
            )
        rows.append(
            SegmentRow(
                image_key=key,
                width=width,
                height=height,
                image_sha256=image_sha256,
                image_snapshot=image_snapshot,
                metadata=metadata,
                annotations=annotations,
                void_snapshot=None if void is None else void[1],
            )
        )
        identity_rows.append(
            {
                "image_key": key,
                "image_sha256": image_sha256,
                "annotations": [
                    canonical_digest(annotation) for annotation in annotations
                ],
                "void_sha256": None if void is None else void[1].sha256,
                "group": None if group_column is None else metadata[group_column],
            }
        )
    identity = {
        "selection_sha256": hashlib.sha256(selection_bytes).hexdigest(),
        "coco_sha256": coco_snapshot.sha256,
        "categories": list(schema.names),
        "source_ids": list(schema.source_ids),
        "annotations_complete": bool(annotations_complete),
        "group_column": group_column,
        "rows": identity_rows,
    }
    identity["digest"] = canonical_digest(identity)
    return SegmentSelection(
        rows=tuple(rows),
        schema=schema,
        identity=identity,
        protected_paths=tuple(dict.fromkeys(protected)),
    )


def load_prediction_inventory(
    *,
    image_root: Path | None,
    selection: Path | None,
    spatial_reader: Any = None,
    on_source_bytes=None,
) -> PredictionInventory:
    """Every requested prediction identity, before shared-reader decoding."""
    if (image_root is None) == (spatial_reader is None):
        raise SegmentInputError(
            "ambiguous_source",
            "prediction needs exactly one of an image root or a spatial product",
        )
    if spatial_reader is not None:
        available = spatial_reader.image_keys
        if selection is None:
            keys = tuple(available)
        else:
            rows_in, _columns, _data = _read_csv(Path(selection))
            keys = tuple(str(row.get("image") or "").strip() for row in rows_in)
            missing = [key for key in keys if key not in set(available)]
            if missing:
                raise SegmentInputError(
                    "missing_image",
                    f"selected key(s) are not in the product: {', '.join(missing[:3])}",
                )
        if len(set(keys)) != len(keys):
            raise SegmentInputError(
                "duplicate_selection", "the CSV selects an image more than once"
            )
        rows = []
        for key in keys:
            identity = spatial_reader.sample_identity(key)
            rows.append(
                SegmentRow(
                    image_key=key,
                    width=int(identity["width"]),
                    height=int(identity["height"]),
                    image_sha256=str(identity["image_sha256"]),
                    image_snapshot=None,
                    metadata={},
                    annotations=(),
                )
            )
        return PredictionInventory(
            requested_keys=keys,
            rows=tuple(rows),
            failures={},
            protected_paths=(Path(spatial_reader.path).resolve(),),
        )

    root = Path(image_root).expanduser().resolve()
    if selection is not None:
        rows_in, _columns, _data = _read_csv(Path(selection))
        references = [str(row.get("image") or "") for row in rows_in]
        for reference in references:
            if not reference.strip():
                raise SegmentInputError("empty_reference", "an image reference is empty")
            if Path(reference).is_absolute():
                raise SegmentInputError(
                    "absolute_reference",
                    f"image reference {reference!r} is absolute; prediction "
                    "selections are relative to the image root",
                )
        lexical = [normalize_key(reference) for reference in references]
        if len(set(lexical)) != len(lexical):
            raise SegmentInputError(
                "duplicate_selection", "the CSV selects an image more than once"
            )
        protected = [Path(selection).expanduser().resolve()]
    else:
        if not root.is_dir():
            raise SegmentInputError(
                "invalid_images_root", f"image root is not a directory: {root}"
            )
        paths = iter_image_files(root)
        lexical = [relative_key(root.resolve(), path) for path in paths]
        references = list(lexical)
        protected = []

    rows: list[SegmentRow] = []
    requested: list[str] = []
    failures: dict[str, tuple[str, ...]] = {}
    for reference, key in zip(references, lexical):
        requested.append(key)
        try:
            resolved_key, path = _strict_reference(root, reference)
            width, height, snapshot = _decode_image(
                path, None if on_source_bytes is None else lambda digest: on_source_bytes(key, digest)
            )
        except SegmentInputError as exc:
            if exc.code not in {"missing_image", "unreadable_image", "image_decode_failed"}:
                raise
            failures[key] = (exc.code,)
            continue
        protected.append(path)
        rows.append(
            SegmentRow(
                image_key=resolved_key,
                width=width,
                height=height,
                image_sha256=snapshot.sha256,
                image_snapshot=snapshot,
                metadata={},
                annotations=(),
            )
        )
    return PredictionInventory(
        requested_keys=tuple(requested),
        rows=tuple(rows),
        failures=failures,
        protected_paths=tuple(dict.fromkeys(protected)),
    )
