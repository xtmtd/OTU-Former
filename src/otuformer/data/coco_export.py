"""Lossless COCO instances serialization for project prediction products.

Compressed COCO RLE masks remain the authoritative representation. An explicit
compatibility export may encode a binary mask as deterministic pixel-edge COCO
polygons; interior holes are filled deterministically and reported to the
caller because COCO polygon lists cannot represent holes. Task adapters compute
masks and extension fields; this module owns structural validation, deterministic
JSON bytes and atomic publication.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .masks import MaskDecodeError, decode_instance_mask, require_pycocotools


class CocoExportError(ValueError):
    """Invalid export payload or RLE geometry."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CocoExportError("invalid_field", f"{field} must be an object")
    return value


def _require_sequence(value: Any, field: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise CocoExportError("invalid_field", f"{field} must be an array")
    return value


def _is_binary_mask(mask: Any) -> bool:
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        return False
    if mask.dtype == np.bool_:
        return True
    if not np.issubdtype(mask.dtype, np.integer):
        return False
    return bool(np.all((mask == 0) | (mask == 1)))


def encode_rle_mask(mask: np.ndarray) -> dict[str, Any]:
    """Encode a binary ``(height, width)`` mask as compressed COCO RLE."""
    if isinstance(mask, np.ndarray) and mask.ndim != 2:
        raise CocoExportError("mask_ndim", "mask must be a 2-D array")
    if not _is_binary_mask(mask):
        raise CocoExportError("non_binary_mask", "mask must be a binary 2-D array")
    height, width = (int(mask.shape[0]), int(mask.shape[1]))
    if height <= 0 or width <= 0:
        raise CocoExportError("empty_mask_shape", "mask dimensions must be positive")
    mask_utils = require_pycocotools()
    encoded = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    counts = encoded["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    if not isinstance(counts, str) or not counts:
        raise CocoExportError("invalid_rle", "pycocotools returned invalid RLE counts")
    return {"size": [height, width], "counts": counts}




def _fill_interior_holes(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Fill false pixels not 4-connected to the border and return their count."""
    height, width = int(mask.shape[0]), int(mask.shape[1])
    seen = np.zeros((height, width), dtype=bool)
    stack: list[tuple[int, int]] = []
    for y in range(height):
        for x in (0, width - 1):
            if not mask[y, x] and not seen[y, x]:
                seen[y, x] = True
                stack.append((y, x))
    for x in range(width):
        for y in (0, height - 1):
            if not mask[y, x] and not seen[y, x]:
                seen[y, x] = True
                stack.append((y, x))
    while stack:
        y, x = stack.pop()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if (
                0 <= ny < height
                and 0 <= nx < width
                and not mask[ny, nx]
                and not seen[ny, nx]
            ):
                seen[ny, nx] = True
                stack.append((ny, nx))
    interior = (~mask) & (~seen)
    filled = mask | interior
    return filled, int(np.count_nonzero(interior))


def _simplify_ring(ring: list[tuple[int, int]]) -> list[tuple[int, int]]:
    while len(ring) > 3:
        simplified: list[tuple[int, int]] = []
        count = len(ring)
        changed = False
        for index, point in enumerate(ring):
            previous = ring[index - 1]
            following = ring[(index + 1) % count]
            cross = (
                (point[0] - previous[0]) * (following[1] - point[1])
                - (point[1] - previous[1]) * (following[0] - point[0])
            )
            if cross == 0:
                changed = True
            else:
                simplified.append(point)
        ring = simplified
        if not changed:
            break
    return ring


def _trace_polygons(mask: np.ndarray) -> list[list[list[int]]]:
    height, width = int(mask.shape[0]), int(mask.shape[1])
    outgoing: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def add(start: tuple[int, int], end: tuple[int, int]) -> None:
        outgoing.setdefault(start, []).append(end)

    for y in range(height):
        for x in range(width):
            if not mask[y, x]:
                continue
            if y == 0 or not mask[y - 1, x]:
                add((x, y), (x + 1, y))
            if x == width - 1 or not mask[y, x + 1]:
                add((x + 1, y), (x + 1, y + 1))
            if y == height - 1 or not mask[y + 1, x]:
                add((x + 1, y + 1), (x, y + 1))
            if x == 0 or not mask[y, x - 1]:
                add((x, y + 1), (x, y))

    right_turn = {
        (1, 0): (0, 1),
        (0, 1): (-1, 0),
        (-1, 0): (0, -1),
        (0, -1): (1, 0),
    }
    used: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    rings: list[list[tuple[int, int]]] = []
    for start in list(outgoing):
        for first_next in list(outgoing[start]):
            if (start, first_next) in used:
                continue
            ring = [start]
            previous, current = start, first_next
            while True:
                used.add((previous, current))
                ring.append(current)
                if current == start:
                    break
                candidates = [
                    endpoint
                    for endpoint in outgoing.get(current, [])
                    if (current, endpoint) not in used
                ]
                if not candidates:
                    raise CocoExportError(
                        "polygon_trace_failed",
                        "binary mask boundary could not be traced into closed rings",
                    )
                if len(candidates) == 1:
                    next_point = candidates[0]
                else:
                    direction = (
                        current[0] - previous[0],
                        current[1] - previous[1],
                    )

                    def turn_rank(endpoint: tuple[int, int]) -> tuple[int, int, int]:
                        candidate_direction = (
                            endpoint[0] - current[0],
                            endpoint[1] - current[1],
                        )
                        if candidate_direction == right_turn[direction]:
                            rank = 0
                        elif candidate_direction == direction:
                            rank = 1
                        elif candidate_direction == (-direction[0], -direction[1]):
                            rank = 3
                        else:
                            rank = 2
                        return (rank, endpoint[0], endpoint[1])

                    next_point = min(candidates, key=turn_rank)
                previous, current = current, next_point
            closed = _simplify_ring(ring[:-1])
            if len(closed) < 3:
                raise CocoExportError(
                    "degenerate_polygon",
                    "binary mask boundary produced a degenerate polygon",
                )
            rings.append(closed)
    polygons = [
        [coordinate for point in ring for coordinate in (int(point[0]), int(point[1]))]
        for ring in rings
    ]
    return polygons


def encode_polygon_mask(mask: np.ndarray) -> tuple[list[list[int]], int]:
    """Encode a binary mask as deterministic pixel-edge COCO polygons.

    Coordinates lie on grid lines in ``[0, width] x [0, height]``. Interior holes
    are filled deterministically because a COCO polygon list is a union of filled
    polygons; returns ``(polygons, filled_hole_pixels)``. Rasterizing the returned
    polygons reproduces the filled mask exactly, and the filled pixel count is
    zero when the source mask had no interior holes.
    """
    if isinstance(mask, np.ndarray) and mask.ndim != 2:
        raise CocoExportError("mask_ndim", "mask must be a 2-D array")
    if not _is_binary_mask(mask):
        raise CocoExportError("non_binary_mask", "mask must be a binary 2-D array")
    height, width = int(mask.shape[0]), int(mask.shape[1])
    if height <= 0 or width <= 0:
        raise CocoExportError("empty_mask_shape", "mask dimensions must be positive")
    binary = mask.astype(bool)
    if not binary.any():
        raise CocoExportError("empty_mask", "cannot encode an empty mask as polygons")
    filled, filled_hole_pixels = _fill_interior_holes(binary)
    polygons = _trace_polygons(filled)
    if not polygons:
        raise CocoExportError("empty_mask", "cannot encode an empty mask as polygons")
    decoded = decode_instance_mask({"segmentation": polygons}, width, height).astype(bool)
    if not np.array_equal(decoded, filled):
        raise CocoExportError(
            "polygon_roundtrip_mismatch",
            "encoded polygons do not reproduce the filled source mask exactly",
        )
    return polygons, filled_hole_pixels


def mask_bbox_area(mask: np.ndarray) -> tuple[list[int], int]:
    """Pixel-derived COCO ``[x, y, width, height]`` bbox and area."""
    rows, columns = np.nonzero(mask)
    area = int(rows.size)
    if area == 0:
        return [0, 0, 0, 0], 0
    x0 = int(columns.min())
    y0 = int(rows.min())
    return [x0, y0, int(columns.max() - x0 + 1), int(rows.max() - y0 + 1)], area


def _decode_compact_rle_counts(counts: str) -> list[int]:
    """Decode COCO's compact run counts before trusting the native decoder.

    The native decoder accepts compact strings whose runs under- or over-cover
    the image, leaving missing tail pixels untouched. Decode the LEB128-style
    signed deltas here so coverage and non-negativity are checked explicitly.
    """
    runs: list[int] = []
    position = 0
    while position < len(counts):
        value = 0
        shift = 0
        more = True
        while more:
            if position >= len(counts):
                raise CocoExportError(
                    "invalid_rle", "compact RLE ends inside a continuation run"
                )
            code = ord(counts[position]) - 48
            if code < 0 or code > 63:
                raise CocoExportError("invalid_rle", "compact RLE contains an invalid character")
            value |= (code & 0x1F) << (5 * shift)
            more = bool(code & 0x20)
            position += 1
            shift += 1
            if not more and (code & 0x10):
                value |= -1 << (5 * shift)
        if len(runs) > 2:
            value += runs[len(runs) - 2]
        runs.append(value)
    if any(run < 0 for run in runs):
        raise CocoExportError("invalid_rle", "compact RLE decodes to a negative run")
    return runs


def _validate_rle(
    segmentation: Any, *, width: int, height: int, annotation_id: int
) -> None:
    if not isinstance(segmentation, Mapping):
        raise CocoExportError(
            "rle_required",
            f"annotation {annotation_id} segmentation must be a compressed RLE object",
        )
    size = segmentation.get("size")
    if (
        isinstance(size, (str, bytes))
        or not isinstance(size, Sequence)
        or len(size) != 2
        or not all(_is_int(value) for value in size)
        or [int(size[0]), int(size[1])] != [height, width]
    ):
        raise CocoExportError(
            "invalid_rle_dimensions",
            f"annotation {annotation_id} RLE size must be [{height}, {width}]",
        )
    counts = segmentation.get("counts")
    if not isinstance(counts, str) or not counts:
        raise CocoExportError(
            "invalid_rle_counts",
            f"annotation {annotation_id} RLE counts must be a nonempty compressed string",
        )
    try:
        runs = _decode_compact_rle_counts(counts)
    except CocoExportError as exc:
        raise CocoExportError(exc.code, f"annotation {annotation_id}: {exc}") from exc
    if sum(runs) != width * height:
        raise CocoExportError(
            "invalid_rle",
            f"annotation {annotation_id} RLE runs cover {sum(runs)} pixels, "
            f"expected {width * height}",
        )


def _validate_polygon_parts(
    segmentation: Any, *, width: int, height: int, annotation_id: int
) -> None:
    if not isinstance(segmentation, list) or not segmentation:
        raise CocoExportError(
            "invalid_polygon",
            f"annotation {annotation_id} polygon segmentation must be a nonempty list",
        )
    for part_index, part in enumerate(segmentation):
        if not isinstance(part, list) or len(part) < 6 or len(part) % 2:
            raise CocoExportError(
                "invalid_polygon",
                f"annotation {annotation_id} polygon part {part_index} must have an even "
                "coordinate count of at least six",
            )
        for value in part:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise CocoExportError(
                    "invalid_polygon",
                    f"annotation {annotation_id} polygon coordinates must be numeric",
                )
            if not math.isfinite(float(value)):
                raise CocoExportError(
                    "invalid_polygon",
                    f"annotation {annotation_id} polygon coordinates must be finite",
                )
        for offset in range(0, len(part), 2):
            x, y = float(part[offset]), float(part[offset + 1])
            if not (0.0 <= x <= float(width) and 0.0 <= y <= float(height)):
                raise CocoExportError(
                    "invalid_polygon",
                    f"annotation {annotation_id} polygon coordinates must stay within "
                    f"[0, {width}] x [0, {height}]",
                )


def _validate_segmentation(
    segmentation: Any, *, width: int, height: int, annotation_id: int
) -> None:
    if isinstance(segmentation, Mapping):
        _validate_rle(segmentation, width=width, height=height, annotation_id=annotation_id)
    elif isinstance(segmentation, list):
        _validate_polygon_parts(
            segmentation, width=width, height=height, annotation_id=annotation_id
        )
    else:
        raise CocoExportError(
            "rle_required",
            f"annotation {annotation_id} segmentation must be a compressed RLE object "
            "or polygon list",
        )


def _validate_score(value: Any, *, annotation_id: int) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CocoExportError("invalid_score", f"annotation {annotation_id} score must be numeric")
    if not math.isfinite(float(value)) or not (0.0 <= float(value) <= 1.0):
        raise CocoExportError(
            "invalid_score",
            f"annotation {annotation_id} score must be finite and within [0, 1]",
        )


def _validate_document(document: Mapping[str, Any]) -> None:
    doc = _require_mapping(document, "document")
    for key in ("info", "images", "annotations", "categories"):
        if key not in doc:
            raise CocoExportError("missing_field", f"document is missing {key!r}")
    _require_mapping(doc["info"], "info")
    images = _require_sequence(doc["images"], "images")
    categories = _require_sequence(doc["categories"], "categories")
    annotations = _require_sequence(doc["annotations"], "annotations")

    image_by_id: dict[int, Mapping[str, Any]] = {}
    for index, image in enumerate(images):
        item = _require_mapping(image, f"images[{index}]")
        image_id = item.get("id")
        if not _is_int(image_id):
            raise CocoExportError("invalid_id", f"images[{index}].id must be an integer")
        if image_id in image_by_id:
            raise CocoExportError("duplicate_image_id", f"duplicate image id {image_id}")
        width, height = item.get("width"), item.get("height")
        if not _is_int(width) or width <= 0 or not _is_int(height) or height <= 0:
            raise CocoExportError(
                "invalid_image_size",
                f"image {image_id} width/height must be positive integers",
            )
        file_name = item.get("file_name")
        if not isinstance(file_name, str) or not file_name:
            raise CocoExportError(
                "invalid_file_name",
                f"image {image_id} file_name must be a nonempty string",
            )
        image_by_id[image_id] = item

    category_ids: set[int] = set()
    for index, category in enumerate(categories):
        item = _require_mapping(category, f"categories[{index}]")
        category_id = item.get("id")
        if not _is_int(category_id):
            raise CocoExportError("invalid_id", f"categories[{index}].id must be an integer")
        if category_id in category_ids:
            raise CocoExportError("duplicate_category_id", f"duplicate category id {category_id}")
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise CocoExportError(
                "invalid_category_name",
                f"category {category_id} name must be a nonempty string",
            )
        category_ids.add(category_id)

    annotation_ids: set[int] = set()
    for index, annotation in enumerate(annotations):
        item = _require_mapping(annotation, f"annotations[{index}]")
        annotation_id = item.get("id")
        if not _is_int(annotation_id):
            raise CocoExportError("invalid_id", f"annotations[{index}].id must be an integer")
        if annotation_id in annotation_ids:
            raise CocoExportError(
                "duplicate_annotation_id", f"duplicate annotation id {annotation_id}"
            )
        annotation_ids.add(annotation_id)
        image_id = item.get("image_id")
        if not _is_int(image_id) or image_id not in image_by_id:
            raise CocoExportError(
                "unknown_image_id",
                f"annotation {annotation_id} references unknown image {image_id!r}",
            )
        category_id = item.get("category_id")
        if not _is_int(category_id) or category_id not in category_ids:
            raise CocoExportError(
                "unknown_category_id",
                f"annotation {annotation_id} references unknown category {category_id!r}",
            )
        image = image_by_id[image_id]
        width, height = int(image["width"]), int(image["height"])
        segmentation = item.get("segmentation")
        _validate_segmentation(
            segmentation, width=width, height=height, annotation_id=annotation_id
        )
        try:
            decoded = decode_instance_mask(
                {"segmentation": segmentation}, width, height
            ).astype(bool)
        except (MaskDecodeError, ValueError, TypeError) as exc:
            code = "invalid_rle" if isinstance(segmentation, Mapping) else "invalid_polygon"
            raise CocoExportError(
                code,
                f"annotation {annotation_id} segmentation cannot be decoded: {exc}",
            ) from exc
        expected_bbox, expected_area = mask_bbox_area(decoded)

        bbox = item.get("bbox")
        if (
            isinstance(bbox, (str, bytes))
            or not isinstance(bbox, Sequence)
            or len(bbox) != 4
            or not all(_is_int(value) for value in bbox)
        ):
            raise CocoExportError(
                "invalid_bbox",
                f"annotation {annotation_id} bbox must be four non-negative integers",
            )
        if any(value < 0 for value in bbox):
            raise CocoExportError(
                "invalid_bbox",
                f"annotation {annotation_id} bbox must be non-negative",
            )
        if [int(value) for value in bbox] != expected_bbox:
            raise CocoExportError(
                "mismatched_bbox",
                f"annotation {annotation_id} bbox does not match its decoded mask",
            )
        area = item.get("area")
        if (
            isinstance(area, bool)
            or not isinstance(area, (int, float))
            or not math.isfinite(float(area))
            or float(area) != float(expected_area)
        ):
            raise CocoExportError(
                "mismatched_area",
                f"annotation {annotation_id} area does not match its decoded mask",
            )
        iscrowd = item.get("iscrowd")
        if not _is_int(iscrowd) or iscrowd not in (0, 1):
            raise CocoExportError(
                "invalid_iscrowd",
                f"annotation {annotation_id} iscrowd must be 0 or 1",
            )
        if "score" in item:
            _validate_score(item["score"], annotation_id=annotation_id)


def build_coco_document(
    *,
    images: Sequence[Mapping[str, Any]],
    categories: Sequence[Mapping[str, Any]],
    annotations: Sequence[Mapping[str, Any]],
    info: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and build a deterministic COCO instances document.

    Input sequence order and extension fields are preserved. Validation decodes
    every compressed-RLE or polygon mask and verifies pixel-derived bbox/area and
    references.
    """
    image_items = list(_require_sequence(images, "images"))
    category_items = list(_require_sequence(categories, "categories"))
    annotation_items = list(_require_sequence(annotations, "annotations"))
    info_value = _require_mapping(info, "info")
    document = {
        "info": copy.deepcopy(dict(info_value)),
        "images": [copy.deepcopy(dict(_require_mapping(item, "image"))) for item in image_items],
        "annotations": [
            copy.deepcopy(dict(_require_mapping(item, "annotation")))
            for item in annotation_items
        ],
        "categories": [
            copy.deepcopy(dict(_require_mapping(item, "category"))) for item in category_items
        ],
    }
    _validate_document(document)
    return document


def write_coco_document(path: Path, document: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and atomically write deterministic UTF-8 COCO JSON.

    Serialization and validation happen before creating the temporary file;
    the temporary file is replaced into place with ``os.replace`` on success
    and removed on failure.
    """
    _validate_document(document)
    target = Path(path)
    payload = (
        json.dumps(
            document,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode("utf-8")
    parent = target.parent
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return {
        "path": str(target),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
        "annotation_count": len(document["annotations"]),
        "category_count": len(document["categories"]),
        "image_count": len(document["images"]),
    }
