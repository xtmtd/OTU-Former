"""Spatial feature visualizations: PCA, query cosine, attention and masks.

Rendering reads the sealed product through the existing reader contracts: feature
grids, support arrays, geometry and rebuilt annotations. A visualization never
changes feature values, never re-runs inference, and never fails the product it
describes - every product is reported with its own availability.
"""

from __future__ import annotations

import csv
import json
import shutil
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from ..utils.progress import progress as _progress

from ..constants import (
    SPATIAL_MASK_DISPLAY_CHOICES,
    SPATIAL_MASK_GEOMETRY_CHOICES,
)

FILENAME_MANIFEST = "spatial_visualization.json"
DIRECTORY = "visualizations"
SCHEMA_VERSION = 1
ATTENTION_UNAVAILABLE = (
    "the selected feature source exposes no CLS attention weights; attention is "
    "not reconstructed from features"
)

_RENDER_LOCK = threading.Lock()


class VisualizationUnavailable(RuntimeError):
    """One requested visualization cannot be produced from these features."""


# -- grid geometry --------------------------------------------------------


def patch_hw(view) -> tuple[int, int]:
    rows, columns = view.patch_sampling_valid.shape
    return (
        int(view.trace.view_wh[1]) // int(rows),
        int(view.trace.view_wh[0]) // int(columns),
    )


def _layer_slug(layer: str) -> str:
    return "".join(
        character if character.isalnum() or character in "._-" else "_"
        for character in str(layer)
    )


# -- PCA ------------------------------------------------------------------


def pca_rgb(grid: np.ndarray) -> np.ndarray:
    """First three per-image principal components, each scaled to ``[0, 1]``."""
    values = np.asarray(grid, dtype=np.float64)
    if values.ndim != 3:
        raise VisualizationUnavailable(
            f"a feature grid is (H, W, C), got shape {values.shape}"
        )
    if not np.isfinite(values).all():
        raise VisualizationUnavailable("feature grid contains non-finite values")
    rows, columns, channels = values.shape
    count = rows * columns
    if count < 3 or channels < 2:
        raise VisualizationUnavailable(
            f"PCA needs at least 3 patches and 2 channels; this grid has "
            f"{count} patch(es) and {channels} channel(s)"
        )
    flat = values.reshape(count, channels)
    shifted = flat - flat[0]
    centered = shifted - shifted.mean(axis=0)
    _, singular, components = np.linalg.svd(centered, full_matrices=False)
    tolerance = max(centered.shape) * np.finfo(np.float64).eps * singular[0]
    rank = int(np.count_nonzero(singular > tolerance))
    if rank == 0:
        raise VisualizationUnavailable("PCA has numerical rank zero; patches are identical")
    projected = centered @ components[:min(3, rank)].T
    rgb = np.full((count, 3), 0.5, dtype=np.float64)
    for index in range(min(3, projected.shape[1])):
        component = projected[:, index]
        low, high = float(component.min()), float(component.max())
        span = high - low
        if span == 0:
            continue
        rgb[:, index] = (component - low) / span
    return rgb.reshape(rows, columns, 3).astype(np.float32)


# -- query-patch cosine ---------------------------------------------------


def query_patch_similarity(grid: np.ndarray, *, row: int, column: int) -> np.ndarray:
    """Cosine similarity of one patch against every patch in the same image."""
    values = np.asarray(grid, dtype=np.float64)
    if values.ndim != 3 or not np.isfinite(values).all():
        raise VisualizationUnavailable("feature grid is not a finite (H, W, C) array")
    rows, columns, channels = values.shape
    if not (0 <= row < rows and 0 <= column < columns):
        raise VisualizationUnavailable(f"patch {row}/{column} is outside the grid")
    flat = values.reshape(-1, channels)
    query = flat[row * columns + column]
    query_norm = float(np.linalg.norm(query))
    if not np.isfinite(query_norm) or query_norm == 0.0:
        raise VisualizationUnavailable("the query patch has no usable feature vector")
    norms = np.linalg.norm(flat, axis=1)
    safe = np.where(norms > 0, norms * query_norm, 1.0)
    similarity = np.where(norms > 0, flat @ query / safe, np.nan)
    return np.clip(similarity, -1.0, 1.0).reshape(rows, columns)


def _snap_pixel_edge(value):
    # A composed affine can put an exact integer edge a few ULPs below itself.
    edge = np.rint(value)
    tolerance = 4 * np.spacing(np.maximum(1.0, np.abs(value)))
    return np.where(np.abs(value - edge) <= tolerance, edge, value)


def _source_patch_indices(view, x, y):
    """One pixel-center mapping shared by point queries and source rasters."""
    matrix = np.asarray(view.trace.source_to_view, dtype=np.float64)
    x, y = np.asarray(x, dtype=float) + 0.5, np.asarray(y, dtype=float) + 0.5
    mapped_x = _snap_pixel_edge(matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2])
    mapped_y = _snap_pixel_edge(matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2])
    pixel_x, pixel_y = np.floor(mapped_x).astype(int), np.floor(mapped_y).astype(int)
    patch_h, patch_w = patch_hw(view)
    rows, columns = view.patch_sampling_valid.shape
    row, column = np.floor(mapped_y / patch_h).astype(int), np.floor(mapped_x / patch_w).astype(int)
    height, width = view.pixel_sampling_valid.shape
    valid = ((pixel_x >= 0) & (pixel_x < width) & (pixel_y >= 0) & (pixel_y < height)
             & (row >= 0) & (row < rows) & (column >= 0) & (column < columns))
    valid &= view.pixel_sampling_valid[np.clip(pixel_y, 0, height-1), np.clip(pixel_x, 0, width-1)]
    valid &= view.patch_sampling_valid[np.clip(row, 0, rows-1), np.clip(column, 0, columns-1)]
    return mapped_x, mapped_y, row, column, valid


def _sample_source_grid(values, view):
    width, height = view.trace.source_wh
    sampled = np.full((height, width), np.nan)
    x = np.arange(width)
    for y in range(height):
        _, _, rows, columns, valid = _source_patch_indices(view, x, y)
        sampled[y, valid] = values[rows[valid], columns[valid]]
    return sampled


def _pixel_index_error(x: float, y: float) -> str | None:
    if not (np.isfinite(x) and np.isfinite(y)):
        return "coordinate is not finite"
    if not (x.is_integer() and y.is_integer()):
        return "coordinates must be integer pixel indices"
    return None


def map_query_point(view, xy: Sequence[float]) -> dict[str, Any]:
    """Resolve one original-image point to a view patch through real geometry."""
    try:
        x, y = float(xy[0]), float(xy[1])
    except (TypeError, ValueError, IndexError):
        return {"status": "invalid", "reason": "coordinate is not numeric"}
    if reason := _pixel_index_error(x, y):
        return {"status": "invalid", "reason": reason}
    width, height = (int(v) for v in view.trace.source_wh)
    if not (0.0 <= x < width and 0.0 <= y < height):
        return {
            "status": "invalid",
            "reason": f"coordinate ({x}, {y}) is outside the {width}x{height} image",
        }

    mapped_x, mapped_y, row, column, valid = _source_patch_indices(view, x, y)
    if not valid:
        return {
            "status": "out_of_view",
            "reason": "the mapped point has no usable patch in this view",
        }
    return {
        "status": "mapped",
        "view_xy": [float(mapped_x), float(mapped_y)],
        "row": int(row),
        "column": int(column),
    }


# -- attention ------------------------------------------------------------


def attention_grid(weights: np.ndarray) -> np.ndarray:
    """CLS-to-patch attention on the patch grid.

    ``(heads, rows, columns)`` is averaged over heads; ``(rows, columns)`` is
    already averaged (checkpoint capture returns one grid per layer).
    """
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim == 2:
        if not np.isfinite(values).all():
            raise VisualizationUnavailable("attention grid contains non-finite values")
        return values
    if values.ndim != 3:
        raise VisualizationUnavailable(
            "attention weights are (heads, rows, columns) or (rows, columns), got "
            f"{values.shape}"
        )
    if values.shape[0] < 1 or not np.isfinite(values).all():
        raise VisualizationUnavailable("attention weights are empty or non-finite")
    return values.mean(axis=0)


# -- masks ----------------------------------------------------------------


def _category_selected(record: Mapping[str, Any], categories: str | None) -> bool:
    """Category filter; ids and names compare case-insensitively."""
    if not categories:
        return True
    wanted = {
        part.strip().casefold() for part in str(categories).split(",") if part.strip()
    }
    category = record.get("category") or {}
    return (
        str(record.get("category_id")).casefold() in wanted
        or str(category.get("name") or "").casefold() in wanted
    )


def _polygon_out_of_bounds(segmentation: Any, source_wh: Sequence[int]) -> bool:
    width, height = (float(v) for v in source_wh)
    if not isinstance(segmentation, Sequence) or isinstance(segmentation, (str, bytes)):
        return False
    for part in segmentation:
        if not isinstance(part, Sequence) or isinstance(part, (str, bytes)):
            continue
        coordinates = [float(value) for value in part if isinstance(value, (int, float))]
        for index in range(0, len(coordinates) - 1, 2):
            x, y = coordinates[index], coordinates[index + 1]
            if not (-1.0 <= x <= width + 1.0 and -1.0 <= y <= height + 1.0):
                return True
    return False


def _record_view_mask(
    record: Mapping[str, Any], view, geometry: str
) -> tuple[np.ndarray | None, str, str]:
    """One annotation's view-pixel mask, with its own outcome."""
    source = record.get("source") or {}
    if record.get("dimension_mismatch"):
        return None, "dimension_mismatch", "COCO image dimensions disagree with the decoded image"
    source_wh = view.trace.source_wh
    if geometry == "bbox":
        from ..data.masks import decode_instance_mask
        from ..vision.geometry import warp_categorical

        bbox = source.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return None, "invalid_segmentation", "no explicit bbox geometry"
        try:
            x, y, width, height = (float(value) for value in bbox)
        except (TypeError, ValueError):
            return None, "invalid_segmentation", "bbox is not numeric"
        if not np.isfinite([x, y, width, height]).all() or width <= 0 or height <= 0:
            return None, "invalid_segmentation", "bbox has invalid dimensions"
        if (
            x < -1 or y < -1
            or x + width > float(source_wh[0]) + 1
            or y + height > float(source_wh[1]) + 1
        ):
            return None, "invalid_segmentation", "bbox is outside the source image"
        polygon = [x, y, x + width, y, x + width, y + height, x, y + height]
        raster = decode_instance_mask(
            {"segmentation": [polygon]}, int(source_wh[0]), int(source_wh[1])
        )
        warped, support = warp_categorical(raster, view.trace)
        mask = (warped != 0) & support
        return (mask if mask.any() else None), "empty_mapped_support", "bbox maps to no view pixels"

    segmentation = source.get("segmentation")
    if isinstance(segmentation, Mapping) or record.get("role") == "panoptic":
        size = segmentation.get("size") if isinstance(segmentation, Mapping) else None
        if isinstance(size, (list, tuple)) and len(size) == 2:
            declared = (int(size[1]), int(size[0]))
            if declared != (int(source_wh[0]), int(source_wh[1])):
                return (
                    None,
                    "dimension_mismatch",
                    f"segmentation declares {declared[0]}x{declared[1]}, the stored "
                    f"image is {int(source_wh[0])}x{int(source_wh[1])}",
                )
        warped = record.get("mask")
        if warped is None:
            return (
                None,
                "invalid_segmentation",
                str(record.get("mask_unavailable") or "RLE segmentation is not decodable"),
            )
        mask = (
            np.asarray(warped) == record["annotation_id"]
            if record.get("role") == "panoptic"
            else np.asarray(warped) != 0
        )
        support = record.get("mask_support")
        if support is not None:
            mask = mask & np.asarray(support, dtype=bool)
        return (mask if mask.any() else None), "empty_mapped_support", "mask maps to no view pixels"

    if segmentation in (None, [], ()) or not segmentation:
        return (
            None,
            "invalid_segmentation",
            "no segmentation geometry; bbox is used only as an explicit source",
        )
    if _polygon_out_of_bounds(segmentation, source_wh):
        return None, "invalid_segmentation", "segmentation is outside the source image"
    polygons = record.get("polygons_xy")
    if not polygons:
        return (
            None,
            "empty_mapped_support",
            "segmentation is discarded by the crop or maps to no view pixels",
        )
    from ..data.masks import decode_instance_mask
    from ..vision.geometry import warp_categorical

    raster = decode_instance_mask(dict(source), int(source_wh[0]), int(source_wh[1]))
    warped, support = warp_categorical(raster, view.trace)
    mask = (warped != 0) & support
    return (mask if mask.any() else None), "empty_mapped_support", "polygon maps to no view pixels"


def annotation_mask_on_grid(
    view,
    annotations: Sequence[Mapping[str, Any]],
    *,
    geometry: str = "segmentation",
    categories: str | None = None,
    category_schema: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Union mask of the selected annotations, sampled onto the patch grid."""
    from .protocol import grid_center_point, pixel_point_support

    if geometry not in SPATIAL_MASK_GEOMETRY_CHOICES:
        raise ValueError(
            "mask geometry must be one of "
            f"{', '.join(SPATIAL_MASK_GEOMETRY_CHOICES)}"
        )
    expanded = []
    for record in annotations:
        if record.get("role") != "panoptic":
            expanded.append(record)
            continue
        for segment in (record.get("source") or {}).get("segments_info", []):
            category_id = segment.get("category_id")
            expanded.append({
                **record,
                "annotation_id": segment["id"],
                "category_id": category_id,
                "category": (category_schema or {}).get(f"panoptic:{category_id}", {}),
                "source": segment,
            })
    selected = [record for record in expanded if _category_selected(record, categories)]
    if not selected:
        available = sorted(
            {
                str((record.get("category") or {}).get("name") or record.get("category_id"))
                for record in expanded
            }
        )
        reason = "no stored annotation matches the category selection"
        if available:
            reason += f"; available: {', '.join(available)}"
        return {
            "status": "no_matching_annotation",
            "reason": reason,
            "support": None,
            "records": [],
            "available_categories": available,
        }

    view_mask = np.zeros(view.pixel_sampling_valid.shape, dtype=bool)
    records: list[dict[str, Any]] = []
    for record in selected:
        mask, failure, reason = _record_view_mask(record, view, geometry)
        if mask is not None:
            view_mask |= mask
        records.append(
            {
                "source_id": record["role"],
                "annotation_id": record.get("annotation_id"),
                "category_id": record.get("category_id"),
                "status": "mapped" if mask is not None else failure,
                "reason": None if mask is not None else reason,
            }
        )
    if not view_mask.any():
        return {
            "status": _aggregate_failure(records),
            "reason": next(
                (item["reason"] for item in records if item["status"] != "mapped"),
                "annotation maps to no view pixels",
            ),
            "support": None,
            "records": records,
        }

    patch_h, patch_w = patch_hw(view)
    rows, columns = view.patch_sampling_valid.shape
    support = np.zeros((rows, columns), dtype=bool)
    for row in range(rows):
        for column in range(columns):
            if not bool(view.patch_sampling_valid[row, column]):
                continue
            center = grid_center_point(row, column, (patch_h, patch_w))
            if pixel_point_support(view_mask, center):
                support[row, column] = True
    if not support.any():
        return {
            "status": "empty_mapped_support",
            "reason": "no patch center lies inside the mapped mask",
            "support": None,
            "records": records,
        }
    return {"status": "mapped", "reason": None, "support": support, "records": records}


def _aggregate_failure(records: Sequence[Mapping[str, Any]]) -> str:
    for status in ("dimension_mismatch", "invalid_segmentation"):
        if any(item["status"] == status for item in records):
            return status
    return "empty_mapped_support"


# -- coordinates ----------------------------------------------------------


def read_query_coordinates(
    path: Path | str | None, keys: Sequence[str], *, snapshot: bytes | None = None
) -> dict[str, Any]:
    """``image,x,y`` rows resolved to at most one coordinate per selected image."""
    images = {
        key: {"status": "missing", "reason": "no coordinate row for this image"}
        for key in keys
    }
    if path is None:
        return {"source": None, "images": images}
    path = Path(path)
    text = snapshot.decode("utf-8") if snapshot is not None else path.read_text(encoding="utf-8")
    reader = csv.DictReader(text.splitlines())
    reader.fieldnames = [field.strip() for field in (reader.fieldnames or ())]
    fields = set(reader.fieldnames)
    if any(reader.fieldnames.count(name) > 1 for name in ("image", "x", "y")):
        raise VisualizationUnavailable("duplicate required coordinate columns after trimming whitespace")
    if not {"image", "x", "y"} <= fields:
        raise VisualizationUnavailable(
            f"coordinate CSV {path} needs image,x,y columns; found "
            f"{sorted(fields)}"
        )
    for row in reader:
        image = (row.get("image") or "").strip()
        if image not in images:
            continue
        if images[image]["status"] != "missing":
            images[image] = {
                "status": "invalid",
                "reason": "duplicate coordinate rows for this image",
            }
            continue
        try:
            x, y = float(row.get("x") or ""), float(row.get("y") or "")
        except ValueError:
            images[image] = {
                "status": "invalid",
                "reason": "coordinate is not numeric",
            }
            continue
        if reason := _pixel_index_error(x, y):
            images[image] = {"status": "invalid", "reason": reason}
            continue
        images[image] = {"status": "unresolved", "x": x, "y": y}
    return {"source": str(path), "images": images}


def _resolve_coordinates(views, coordinates: dict[str, Any]) -> None:
    """Record each image's original coordinate and its first-view patch.

    Consumes the view iterator lazily and stops as soon as every selected image
    has an outcome, so coordinate resolution never retains the whole product.
    """
    unresolved = {
        key
        for key, entry in coordinates["images"].items()
        if entry["status"] == "unresolved"
    }
    for view in views:
        if not unresolved:
            break
        entry = coordinates["images"].get(view.image_key)
        if entry is None or entry["status"] != "unresolved":
            continue
        outcome = map_query_point(view, (entry["x"], entry["y"]))
        merged = {**entry, **outcome}
        merged.setdefault("reason", None)
        coordinates["images"][view.image_key] = merged
        unresolved.discard(view.image_key)
    for key, entry in list(coordinates["images"].items()):
        if entry["status"] == "unresolved":
            coordinates["images"][key] = {
                "status": "invalid",
                "reason": "no stored view resolves this coordinate",
            }


# -- rendering ------------------------------------------------------------


def _prepare_rgb(rgb: np.ndarray, mask: Mapping[str, Any] | None, display: str) -> np.ndarray:
    out = np.asarray(rgb, dtype=np.float32).copy()
    if not mask or mask.get("status") != "mapped" or mask.get("support") is None:
        return out
    support = _upscale(np.asarray(mask["support"], dtype=np.float32),
                       out.shape[:2]) > 0.5
    if display == "filter":
        out[~support] = 0.25
        return out
    boundary = support & ~_erode(support)
    out[boundary] = 0.0
    return out


def _erode(support: np.ndarray) -> np.ndarray:
    padded = np.pad(support, 1, constant_values=False)
    interior = (
        padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return support & interior


def _upscale(array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour upscale of an (H, W) or (H, W, C) float array."""
    from PIL import Image

    height, width = int(shape[0]), int(shape[1])
    if array.ndim == 2:
        image = Image.fromarray(array.astype(np.float32), mode="F")
        return np.asarray(image.resize((width, height), resample=Image.NEAREST))
    channels = [np.asarray(
        Image.fromarray(np.ascontiguousarray(array[..., index], dtype=np.float32), mode="F")
        .resize((width, height), resample=Image.NEAREST)
    ) for index in range(array.shape[2])]
    return np.stack(channels, axis=-1)


def _warp(
    values: np.ndarray,
    view,
    shape: tuple[int, int],
    *,
    order: int,
    cval: float,
) -> np.ndarray:
    """Map a view-space raster into the original-image (source) frame."""
    from scipy.ndimage import affine_transform

    matrix = np.asarray(view.trace.source_to_view, dtype=np.float64)
    # Geometry uses xy edges; scipy samples row/column pixel-center indices.
    linear = matrix[:2, :2][::-1, ::-1]
    offset = (matrix[:2, :2] @ np.full(2, 0.5) + matrix[:2, 2] - 0.5)[::-1]
    sampled = affine_transform(
        np.asarray(values, dtype=np.float64),
        linear,
        offset=offset,
        output_shape=(int(shape[0]), int(shape[1])),
        order=int(order),
        mode="nearest",
        cval=float(cval),
        prefilter=False,
    )
    valid = affine_transform(
        view.pixel_sampling_valid.astype(np.uint8),
        linear,
        offset=offset,
        output_shape=(int(shape[0]), int(shape[1])),
        order=0,
        mode="grid-constant",
        cval=0,
        prefilter=False,
    ) != 0
    return np.where(valid, sampled, cval)


def _warp_support(support: np.ndarray, view) -> np.ndarray:
    """Warp a patch-grid support mask into the source frame (nearest)."""
    return _sample_source_grid(support.astype(float), view) > 0.5


def _warp_rgb(rgb: np.ndarray, view) -> tuple[np.ndarray, np.ndarray]:
    view_rgb = _upscale(rgb, view.trace.view_wh)
    width, height = view.trace.source_wh
    warped = np.stack(
        [
            _warp(view_rgb[..., index], view, (height, width), order=1, cval=0.5)
            for index in range(view_rgb.shape[2])
        ],
        axis=-1,
    )
    valid = _warp(
        np.ones(view_rgb.shape[:2], dtype=np.float32), view, (height, width),
        order=0, cval=0.0,
    ) > 0.5
    return warped, valid


def _save_rgba(path: Path, rgb: np.ndarray, valid: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    rgba = np.dstack(
        [
            np.clip(rgb, 0.0, 1.0),
            np.asarray(valid, dtype=np.float32),
        ]
    )
    image = Image.fromarray(
        (np.clip(rgba, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGBA"
    )
    image.save(path)


def _save_rgb(path: Path, rgb: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(
        (np.clip(rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    ).save(path)


def _write_pca_map(
    path: Path,
    view,
    layer: str,
    grid: np.ndarray,
    *,
    masks: Mapping[str, Any] | None = None,
    mask_display: str = "overlay",
    space: str = "view",
) -> None:
    rgb = pca_rgb(grid)
    if space == "view":
        composed = _prepare_rgb(_upscale(rgb, view.trace.view_wh), masks, mask_display)
        _save_rgb(path, composed)
        return
    warped, valid = _warp_rgb(rgb, view)
    support = _mask_support(masks)
    if support is not None:
        support_source = _warp_support(support, view)
        if mask_display == "filter":
            warped[~support_source] = 0.25
        else:
            boundary = support_source & ~_erode(support_source)
            warped[boundary] = 0.0
    _save_rgba(path, warped, valid)


def _write_query_map(
    path: Path,
    view,
    layer: str,
    grid: np.ndarray,
    coordinate: Mapping[str, Any],
    *,
    masks: Mapping[str, Any] | None = None,
    mask_display: str = "overlay",
    space: str = "view",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = query_patch_similarity(
        grid, row=int(coordinate["row"]), column=int(coordinate["column"])
    )
    support = _mask_support(masks)
    marker = (int(coordinate["column"]), int(coordinate["row"]))
    extent = None
    if space == "source":
        width, height = view.trace.source_wh
        values = _sample_source_grid(values, view)
        extent = (0, width, height, 0)
        support = _warp_support(support, view) if support is not None else None
        marker = (float(coordinate["x"]), float(coordinate["y"]))
    if support is not None and mask_display == "filter":
        values = np.where(support, values, np.nan)
    if space == "source":
        _save_scalar_source(path, values, cmap="viridis", vmin=-1., vmax=1.,
                            support=support, display=mask_display, marker=marker)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with _RENDER_LOCK:
        figure, axes = plt.subplots(figsize=_figure_size(view, space))
        try:
            image = axes.imshow(
                values, cmap="viridis", vmin=-1.0, vmax=1.0, extent=extent
            )
            _outline_support(axes, support, mask_display)
            axes.plot(marker[0], marker[1], marker="x", markersize=8, color="red")
            axes.set_title(
                f"Query-patch cosine similarity · {layer} · {_space_label(view, space)}"
            )
            figure.colorbar(image, ax=axes, label="cosine similarity")
            figure.tight_layout()
            figure.savefig(path, bbox_inches="tight", dpi=120)
        finally:
            plt.close(figure)


def _save_scalar_source(path, values, *, cmap, vmin, vmax, support, display, marker=None):
    from matplotlib import colormaps

    valid = np.isfinite(values)
    scaled = np.zeros_like(values) if vmax <= vmin else (values - vmin) / (vmax - vmin)
    rgb = colormaps[cmap](np.nan_to_num(scaled))[..., :3]
    if support is not None and display == "overlay":
        rgb[support & ~_erode(support)] = 1.0
    if marker is not None:
        x, y = (int(value) for value in marker)
        for delta in range(-2, 3):
            for column in (x - delta, x + delta):
                row = y + delta
                if 0 <= row < valid.shape[0] and 0 <= column < valid.shape[1] and valid[row, column]:
                    rgb[row, column] = [1., 0., 0.]
    _save_rgba(path, rgb, valid)


def _figure_size(view, space: str) -> tuple[float, float]:
    if space != "source":
        return (5.0, 4.0)
    width, height = view.trace.source_wh
    scale = 4.0 / max(int(height), 1)
    return (max(4.0, int(width) * scale), max(3.0, int(height) * scale))


def _space_label(view, space: str) -> str:
    width, height = (
        view.trace.source_wh if space == "source" else view.trace.view_wh
    )
    return f"{space} {int(width)}x{int(height)}"


def _mask_support(masks: Mapping[str, Any] | None) -> np.ndarray | None:
    if not masks or masks.get("status") != "mapped" or masks.get("support") is None:
        return None
    return np.asarray(masks["support"], dtype=bool)


def _outline_support(axes, support: np.ndarray | None, display: str) -> None:
    """Draw the mapped mask boundary; filtering is applied to the values."""
    if support is None or display != "overlay":
        return
    from matplotlib.collections import LineCollection

    padded = np.pad(support, 1, constant_values=False)
    segments = []
    for neighbors, delta in (
        (padded[:-2, 1:-1], ((-0.5,-0.5),(0.5,-0.5))),
        (padded[2:, 1:-1], ((-0.5,0.5),(0.5,0.5))),
        (padded[1:-1, :-2], ((-0.5,-0.5),(-0.5,0.5))),
        (padded[1:-1, 2:], ((0.5,-0.5),(0.5,0.5))),
    ):
        for row, column in zip(*np.nonzero(support & ~neighbors)):
            segments.append([(column+dx, row+dy) for dx, dy in delta])
    axes.add_collection(LineCollection(segments, colors="white", linewidths=1.0))


def _write_attention_map(
    path: Path,
    view,
    layer: str,
    weights: np.ndarray,
    *,
    masks: Mapping[str, Any] | None = None,
    mask_display: str = "overlay",
    space: str = "view",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = attention_grid(weights)
    support = _mask_support(masks)
    extent = None
    if space == "source":
        width, height = view.trace.source_wh
        values = _sample_source_grid(values, view)
        extent = (0, width, height, 0)
        support = _warp_support(support, view) if support is not None else None
    finite = values[np.isfinite(values)]
    low, high = (float(finite.min()), float(finite.max())) if finite.size else (0., 1.)
    if support is not None and mask_display == "filter":
        values = np.where(support, values, np.nan)
    if space == "source":
        if not np.isfinite(values).any():
            raise VisualizationUnavailable("no visible patch support for source attention")
        _save_scalar_source(path, values, cmap="magma", vmin=low, vmax=high,
                            support=support, display=mask_display)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with _RENDER_LOCK:
        figure, axes = plt.subplots(figsize=_figure_size(view, space))
        try:
            image = axes.imshow(values, cmap="magma", vmin=low, vmax=high, extent=extent)
            _outline_support(axes, support, mask_display)
            axes.set_title(
                f"CLS-to-patch attention (head mean) · {layer} · "
                f"{_space_label(view, space)}"
            )
            figure.colorbar(image, ax=axes, label="mean attention weight")
            figure.tight_layout()
            figure.savefig(path, bbox_inches="tight", dpi=120)
        finally:
            plt.close(figure)


# -- orchestration --------------------------------------------------------


def _resolve_layers(reader, requested) -> list[str]:
    if requested:
        return [str(layer) for layer in requested]
    contract = getattr(reader, "contract", None)
    paths = list(getattr(contract, "representation_paths", None) or ())
    if paths:
        return paths
    for view in reader.iter_views():
        return list(view.features)
    return []


def _write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def render_spatial_visualizations(
    reader, out_dir: Path | str, settings: Mapping[str, Any]
) -> dict[str, Any]:
    """Render every requested map; return the manifest that records the run."""
    out_dir = Path(out_dir)
    layers = _resolve_layers(reader, settings.get("layers"))
    # Map figures describe final representations; attention stays per real source
    # block, because a fused output has no attention of its own.
    attention_layers = list(
        getattr(getattr(reader, "contract", None), "layer_paths", ()) or ()
    ) or list(layers)
    cpus = int(settings.get("cpus", 12))
    workers = cpus if cpus > 0 else 1
    attention_maps = settings.get("attention_maps") or {}
    # Availability is decided before the per-view release pops these entries.
    attention_available = {
        key[2]
        for key, value in attention_maps.items()
        if isinstance(key, tuple) and len(key) == 3 and not isinstance(value, Mapping)
    }
    attention_failures = {
        key[2]: value["reason"] for key, value in attention_maps.items()
        if isinstance(value, Mapping) and isinstance(key, tuple) and len(key) == 3
    }
    mask_display = str(settings.get("mask_display") or "overlay")
    map_space = str(settings.get("map_space") or "source")
    spaces = (
        ["source", "view"]
        if map_space == "both"
        else [map_space]
    )
    query_csv = settings.get("query_csv")
    coordinates = (
        read_query_coordinates(query_csv, reader.image_keys, snapshot=settings.get("query_bytes"))
        if query_csv else None
    )
    if coordinates is not None:
        _resolve_coordinates(reader.iter_views(), coordinates)
    mask_requested = bool(settings.get("masks"))
    mask_geometry = str(settings.get("mask_geometry") or "segmentation")

    def render_view(view, view_weights):  # noqa: ANN001 - closure body
        """Render every requested map for one view, then release its inputs.

        The mask is mapped once per view and kept only until its figures are
        rendered; nothing accumulates per view in the manifest beyond statuses.
        """
        masks = None
        mask_entry = None
        if mask_requested:
            try:
                records = reader.annotations_for_view(view.image_key, view.view_id)
                masks = annotation_mask_on_grid(
                    view,
                    records,
                    geometry=mask_geometry,
                    categories=settings.get("mask_categories"),
                    category_schema=(getattr(reader, "annotations", {}) or {}).get("categories"),
                )
            except Exception as error:  # noqa: BLE001 - masks are display-only
                masks = {"status": "failed", "reason": str(error)[:200], "records": []}
            mask_entry = {
                "status": masks["status"],
                "reason": masks["reason"],
                "records": masks.get("records", []),
            }
        entries: list[dict[str, Any]] = []
        for layer in layers:
            if layer not in view.features:
                continue
            for kind in ("pca", "query_similarity"):
                if kind == "pca" and not settings.get("pca_map"):
                    continue
                if kind == "query_similarity" and coordinates is None:
                    continue
                for space in spaces:
                    entries.append(
                        _run_one(kind, view, layer, space, masks, None, mask_display)
                    )
        if settings.get("attention_map"):
            for layer in attention_layers:
                weights = view_weights.get(layer)
                for space in spaces:
                    entries.append(
                        _run_one(
                            "attention", view, layer, space, masks, weights, mask_display
                        )
                    )
        for value in view_weights.values():
            if isinstance(value, Path):
                value.unlink(missing_ok=True)
        return entries, (view.image_key, view.view_id, mask_entry)

    def figure_path(view, layer: str, kind: str, space: str) -> Path:
        return (
            Path(DIRECTORY)
            / view.image_key
            / view.view_id
            / f"{_layer_slug(layer)}_{kind}_{space}.png"
        )

    def _run_one(
        kind: str,
        view,
        layer: str,
        space: str,
        masks: Mapping[str, Any] | None,
        weights: Any,
        display: str,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "image_key": view.image_key,
            "view_id": view.view_id,
            "layer": layer,
            "kind": kind,
            "space": space,
            "path": None,
            "status": "unavailable",
            "reason": None,
            "mask_status": None if not mask_requested else (masks or {}).get("status"),
        }
        path = out_dir / figure_path(view, layer, kind, space)
        try:
            coordinate = None
            if kind == "query_similarity":
                image_coordinate = coordinates["images"].get(view.image_key) or {}
                if image_coordinate.get("status") in ("missing", "invalid"):
                    entry.update(status=image_coordinate["status"], reason=image_coordinate.get("reason"))
                    return entry
                resolved = map_query_point(
                    view, (image_coordinate.get("x"), image_coordinate.get("y"))
                )
                if resolved["status"] != "mapped":
                    entry.update(
                        status=resolved["status"],
                        reason=resolved.get("reason")
                        or image_coordinate.get("reason"),
                    )
                    return entry
                coordinate = {**image_coordinate, **resolved}
            elif kind == "attention":
                if weights is None or isinstance(weights, Mapping):
                    entry["reason"] = weights["reason"] if isinstance(weights, Mapping) else ATTENTION_UNAVAILABLE
                    return entry
                if isinstance(weights, Path):
                    weights = np.load(weights, allow_pickle=False)
            if kind == "pca":
                _write_pca_map(
                    path,
                    view,
                    layer,
                    view.features[layer],
                    masks=masks,
                    mask_display=display,
                    space=space,
                )
            elif kind == "query_similarity":
                _write_query_map(
                    path,
                    view,
                    layer,
                    view.features[layer],
                    coordinate,
                    masks=masks,
                    mask_display=display,
                    space=space,
                )
            else:
                _write_attention_map(
                    path,
                    view,
                    layer,
                    weights,
                    masks=masks,
                    mask_display=display,
                    space=space,
                )
            entry.update(
                path=figure_path(view, layer, kind, space).as_posix(),
                status="written",
                row=coordinate["row"] if coordinate else None,
                column=coordinate["column"] if coordinate else None,
            )
        except VisualizationUnavailable as error:
            entry.update(status="unavailable", reason=str(error))
            path.unlink(missing_ok=True)
        except Exception as error:  # noqa: BLE001 - one job never cancels the run
            entry.update(status="failed", reason=str(error)[:200])
            # A figure half-written by a failed job is not a product.
            path.unlink(missing_ok=True)
        return entry

    window = workers
    entries: list[dict[str, Any]] = []
    mask_entries: dict[tuple[str, str], dict[str, Any]] = {}
    views_total = sum(len(reader.view_ids(key)) for key in reader.image_keys)
    bar = _progress(total=views_total, desc="Spatial maps", ncols=120)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending: deque = deque()
            # Views stream one at a time; each view's attention grids are handed
            # to its job and released once that job has rendered them.
            for view in reader.iter_views():
                view_weights = {
                    layer: attention_maps.pop(
                        (view.image_key, view.view_id, layer), None
                    )
                    for layer in attention_layers
                }
                pending.append(pool.submit(render_view, view, view_weights))
                if len(pending) >= window:
                    view_entries, mask_entry = pending.popleft().result()
                    entries.extend(view_entries)
                    if mask_entry is not None and mask_entry[2] is not None:
                        mask_entries[(mask_entry[0], mask_entry[1])] = mask_entry[2]
                    bar.update(1)
            while pending:
                view_entries, mask_entry = pending.popleft().result()
                entries.extend(view_entries)
                if mask_entry is not None and mask_entry[2] is not None:
                    mask_entries[(mask_entry[0], mask_entry[1])] = mask_entry[2]
                bar.update(1)
    except BaseException:
        # The executor has joined, so no worker can recreate a removed figure.
        shutil.rmtree(out_dir / DIRECTORY, ignore_errors=True)
        raise
    finally:
        bar.total = bar.n
        bar.close()

    attention_report = None
    if settings.get("attention_map"):
        layer_status = {}
        for layer in attention_layers:
            available = layer in attention_available
            maps = [entry for entry in entries if entry["kind"] == "attention" and entry["layer"] == layer]
            reasons = list(dict.fromkeys(entry["reason"] for entry in maps if entry.get("reason")))
            layer_status[layer] = {
                "status": "available" if available else "unavailable",
                "reason": None if available else attention_failures.get(layer, ATTENTION_UNAVAILABLE),
                "written": sum(entry["status"] == "written" for entry in maps),
                "unavailable": sum(entry["status"] == "unavailable" for entry in maps),
                "failed": sum(entry["status"] == "failed" for entry in maps),
                "reasons": reasons,
            }
        attention_report = {
            "status": (
                "available"
                if any(item["status"] == "available" for item in layer_status.values())
                else "unavailable"
            ),
            "heads": "mean over heads",
            "layers": layer_status,
        }

    masks_report = None
    if mask_requested:
        images: dict[str, Any] = {}
        for (key, view_id), result in mask_entries.items():
            images.setdefault(key, {})[view_id] = result
        masks_report = {
            "source": "stored_annotations",
            "geometry": str(settings.get("mask_geometry") or "segmentation"),
            "display": mask_display,
            "images": images,
        }

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "requested": {
            "pca_map": bool(settings.get("pca_map")),
            "query_csv": str(query_csv) if query_csv else None,
            "attention_map": bool(settings.get("attention_map")),
            "masks": bool(settings.get("masks")),
            "mask_geometry": str(settings.get("mask_geometry") or "segmentation"),
            "mask_categories": settings.get("mask_categories"),
            "mask_display": mask_display,
            "map_space": map_space,
            "cpus": cpus,
            "layers": list(layers),
            "attention_layers": list(attention_layers),
        },
        "resolved": {
            "workers": workers,
            "layers": list(layers),
            "attention_layers": list(attention_layers),
            "map_space": spaces,
            "cpus_policy": (
                "at most --cpus visualization workers; PyTorch CPU threads capped"
                if cpus > 0
                else "one visualization worker; PyTorch thread count unchanged"
            ),
        },
        "coordinates": coordinates,
        "attention": attention_report,
        "masks": masks_report,
        "maps": entries,
        "errors": [
            {
                "image_key": entry["image_key"],
                "view_id": entry["view_id"],
                "layer": entry["layer"],
                "kind": entry["kind"],
                "reason": entry["reason"],
            }
            for entry in entries
            if entry["status"] == "failed"
        ],
        "files": [
            entry["path"] for entry in entries if entry["status"] == "written"
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / FILENAME_MANIFEST
    try:
        _write_manifest(manifest_path, manifest)
    except BaseException:
        # A manifest is what makes the figures describable; without it they are
        # not products, so this attempt removes everything it wrote.
        shutil.rmtree(out_dir / DIRECTORY, ignore_errors=True)
        manifest_path.unlink(missing_ok=True)
        raise
    manifest["manifest_path"] = FILENAME_MANIFEST
    manifest["files"] = [*manifest["files"], FILENAME_MANIFEST]
    return manifest
