"""Spatial feature visualizations: PCA, query cosine, attention and masks.

Rendering reads the sealed product through the existing reader contracts: feature
grids, support arrays, geometry and rebuilt annotations. A visualization never
changes feature values, never re-runs inference, and never fails the product it
describes - every product is reported with its own availability.
"""

from __future__ import annotations

import csv
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

FILENAME_MANIFEST = "spatial_visualization.json"
DIRECTORY = "visualizations"
SCHEMA_VERSION = 1
MASK_GEOMETRY_MODES = ("segmentation", "bbox")
MASK_DISPLAY_MODES = ("overlay", "filter")
COORDINATE_STATUSES = ("mapped", "missing", "invalid", "out_of_view")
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
    centered = flat - flat.mean(axis=0)
    _, _, components = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ components[:3].T
    rgb = np.full((count, 3), 0.5, dtype=np.float64)
    for index in range(min(3, projected.shape[1])):
        component = projected[:, index]
        low, high = float(component.min()), float(component.max())
        span = high - low
        if span <= np.finfo(np.float64).eps * max(1.0, abs(high)):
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
    similarity = np.where(norms > 0, flat @ query / safe, 0.0)
    return np.clip(similarity, -1.0, 1.0).reshape(rows, columns)


def map_query_point(view, xy: Sequence[float]) -> dict[str, Any]:
    """Resolve one original-image point to a view patch through real geometry."""
    from ..vision.geometry import map_points
    from .protocol import pixel_point_support

    try:
        x, y = float(xy[0]), float(xy[1])
    except (TypeError, ValueError, IndexError):
        return {"status": "invalid", "reason": "coordinate is not numeric"}
    if not (np.isfinite(x) and np.isfinite(y)):
        return {"status": "invalid", "reason": "coordinate is not finite"}
    width, height = (int(v) for v in view.trace.source_wh)
    if not (0.0 <= x < width and 0.0 <= y < height):
        return {
            "status": "invalid",
            "reason": f"coordinate ({x}, {y}) is outside the {width}x{height} image",
        }

    mapped = map_points(view.trace, np.asarray([[x, y]], dtype=np.float64))[0]
    if not pixel_point_support(view.pixel_sampling_valid, mapped):
        return {
            "status": "out_of_view",
            "reason": "the point falls outside the preprocessed view support",
        }
    patch_h, patch_w = patch_hw(view)
    rows, columns = view.patch_sampling_valid.shape
    row = int(mapped[1] // patch_h)
    column = int(mapped[0] // patch_w)
    if not (0 <= row < rows and 0 <= column < columns) or not bool(
        view.patch_sampling_valid[row, column]
    ):
        return {
            "status": "out_of_view",
            "reason": "the mapped point has no usable patch in this view",
        }
    return {
        "status": "mapped",
        "view_xy": [float(mapped[0]), float(mapped[1])],
        "row": row,
        "column": column,
    }


# -- attention ------------------------------------------------------------


def attention_grid(weights: np.ndarray) -> np.ndarray:
    """Average CLS-to-patch attention over heads, keeping the patch grid."""
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 3:
        raise VisualizationUnavailable(
            f"attention weights are (heads, rows, columns), got {values.shape}"
        )
    if values.shape[0] < 1 or not np.isfinite(values).all():
        raise VisualizationUnavailable("attention weights are empty or non-finite")
    return values.mean(axis=0)


# -- masks ----------------------------------------------------------------


def _category_selected(record: Mapping[str, Any], categories: str | None) -> bool:
    if not categories:
        return True
    wanted = {part.strip() for part in str(categories).split(",") if part.strip()}
    category = record.get("category") or {}
    return str(record.get("category_id")) in wanted or str(
        category.get("name")
    ) in wanted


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


def _rasterize(polygons: Sequence[Any], shape: tuple[int, int]) -> np.ndarray:
    from PIL import Image, ImageDraw

    mask = Image.new("1", (int(shape[1]), int(shape[0])), 0)
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        points = [(float(x), float(y)) for x, y in polygon]
        if len(points) >= 3:
            draw.polygon(points, fill=1)
    return np.asarray(mask, dtype=bool)


def _record_view_mask(
    record: Mapping[str, Any], view, geometry: str
) -> tuple[np.ndarray | None, str, str]:
    """One annotation's view-pixel mask, with its own outcome."""
    source = record.get("source") or {}
    source_wh = view.trace.source_wh
    if geometry == "bbox":
        rectangle = record.get("bbox_xyxy")
        if rectangle is None:
            return None, "invalid_segmentation", "no explicit bbox geometry"
        bbox = source.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            x, y, width, height = (float(value) for value in bbox)
            if (
                x < -1
                or y < -1
                or x + width > float(source_wh[0]) + 1
                or y + height > float(source_wh[1]) + 1
            ):
                return None, "invalid_segmentation", "bbox is outside the source image"
        polygon = [
            [rectangle[0], rectangle[1]],
            [rectangle[2], rectangle[1]],
            [rectangle[2], rectangle[3]],
            [rectangle[0], rectangle[3]],
        ]
        mask = _rasterize([polygon], view.pixel_sampling_valid.shape)
        return (mask if mask.any() else None), "empty_mapped_support", "bbox maps to no view pixels"

    segmentation = source.get("segmentation")
    if isinstance(segmentation, Mapping):
        size = segmentation.get("size")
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
        mask = np.asarray(warped) != 0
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
    mask = _rasterize(polygons, view.pixel_sampling_valid.shape)
    return (mask if mask.any() else None), "empty_mapped_support", "polygon maps to no view pixels"


def annotation_mask_on_grid(
    view,
    annotations: Sequence[Mapping[str, Any]],
    *,
    geometry: str = "segmentation",
    categories: str | None = None,
) -> dict[str, Any]:
    """Union mask of the selected annotations, sampled onto the patch grid."""
    from .protocol import grid_center_point, pixel_point_support

    if geometry not in MASK_GEOMETRY_MODES:
        raise ValueError(
            f"mask geometry must be one of {', '.join(MASK_GEOMETRY_MODES)}"
        )
    selected = [record for record in annotations if _category_selected(record, categories)]
    if not selected:
        return {
            "status": "no_matching_annotation",
            "reason": "no stored annotation matches the category selection",
            "support": None,
            "records": [],
        }

    view_mask = np.zeros(view.pixel_sampling_valid.shape, dtype=bool)
    records: list[dict[str, Any]] = []
    for record in selected:
        mask, failure, reason = _record_view_mask(record, view, geometry)
        if mask is not None:
            view_mask |= mask
        records.append(
            {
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
    path: Path | str | None, keys: Sequence[str]
) -> dict[str, Any]:
    """``image,x,y`` rows resolved to at most one coordinate per selected image."""
    images = {
        key: {"status": "missing", "reason": "no coordinate row for this image"}
        for key in keys
    }
    if path is None:
        return {"source": None, "images": images}
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    reader = csv.DictReader(text.splitlines())
    fields = set(reader.fieldnames or ())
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
        if not (np.isfinite(x) and np.isfinite(y)):
            images[image] = {
                "status": "invalid",
                "reason": "coordinate is not finite",
            }
            continue
        images[image] = {"status": "unresolved", "x": x, "y": y}
    return {"source": str(path), "images": images}


def _resolve_coordinates(views, coordinates: dict[str, Any]) -> None:
    """Record each image's original coordinate and its first-view patch."""
    resolved: set[str] = set()
    for view in views:
        entry = coordinates["images"].get(view.image_key)
        if entry is None or entry["status"] != "unresolved" or view.image_key in resolved:
            continue
        outcome = map_query_point(view, (entry["x"], entry["y"]))
        merged = {**entry, **outcome}
        merged.setdefault("reason", None)
        coordinates["images"][view.image_key] = merged
        resolved.add(view.image_key)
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
    support = np.asarray(mask["support"], dtype=bool)
    if display == "filter":
        out[~support] = 0.25
        return out
    boundary = support & ~_erode(support)
    rows, columns = support.shape
    patch_h, patch_w = out.shape[0] // rows, out.shape[1] // columns
    for row, column in zip(*np.nonzero(boundary)):
        out[row * patch_h : (row + 1) * patch_h, column * patch_w : (column + 1) * patch_w] = 0.0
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


def _save_rgb(path: Path, rgb: np.ndarray, scale: int = 16) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8))
    image = image.resize(
        (image.width * scale, image.height * scale), resample=Image.NEAREST
    )
    image.save(path)


def _write_pca_map(
    path: Path,
    view,
    layer: str,
    grid: np.ndarray,
    *,
    masks: Mapping[str, Any] | None = None,
    mask_display: str = "overlay",
) -> None:
    rgb = pca_rgb(grid)
    _save_rgb(path, _prepare_rgb(rgb, masks, mask_display))


def _write_query_map(
    path: Path,
    view,
    layer: str,
    grid: np.ndarray,
    coordinate: Mapping[str, Any],
    *,
    masks: Mapping[str, Any] | None = None,
    mask_display: str = "overlay",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = query_patch_similarity(
        grid, row=int(coordinate["row"]), column=int(coordinate["column"])
    )
    if masks and masks.get("status") == "mapped" and mask_display == "filter":
        values = np.where(np.asarray(masks["support"], dtype=bool), values, np.nan)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _RENDER_LOCK:
        figure, axes = plt.subplots(figsize=(5.0, 4.0))
        try:
            image = axes.imshow(values, cmap="viridis", vmin=-1.0, vmax=1.0)
            axes.plot(
                int(coordinate["column"]),
                int(coordinate["row"]),
                marker="x",
                markersize=8,
                color="red",
            )
            axes.set_title(f"Query-patch cosine similarity · {layer}")
            figure.colorbar(image, ax=axes, label="cosine similarity")
            figure.tight_layout()
            figure.savefig(path, bbox_inches="tight", dpi=120)
        finally:
            plt.close(figure)


def _write_attention_map(path: Path, layer: str, weights: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = attention_grid(weights)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _RENDER_LOCK:
        figure, axes = plt.subplots(figsize=(5.0, 4.0))
        try:
            image = axes.imshow(values, cmap="magma")
            axes.set_title(f"CLS-to-patch attention (head mean) · {layer}")
            figure.colorbar(image, ax=axes, label="mean attention weight")
            figure.tight_layout()
            figure.savefig(path, bbox_inches="tight", dpi=120)
        finally:
            plt.close(figure)


# -- orchestration --------------------------------------------------------


class _MaskCache:
    """Per-view mask results, bounded by the views this run renders."""

    def __init__(self, reader, settings: Mapping[str, Any]) -> None:
        self._reader = reader
        self._settings = settings
        self._results: dict[tuple[str, str], dict[str, Any]] = {}
        self._lock = threading.Lock()

    def get(self, view) -> dict[str, Any]:
        key = (view.image_key, view.view_id)
        with self._lock:
            if key in self._results:
                return self._results[key]
        records = self._reader.annotations_for_view(view.image_key, view.view_id)
        result = annotation_mask_on_grid(
            view,
            records,
            geometry=str(self._settings.get("mask_geometry") or "segmentation"),
            categories=self._settings.get("mask_categories"),
        )
        with self._lock:
            self._results.setdefault(key, result)
            return self._results[key]


def _resolve_layers(reader, views, requested) -> list[str]:
    if requested:
        return [str(layer) for layer in requested]
    contract = getattr(reader, "contract", None)
    paths = list(getattr(contract, "layer_paths", ()) or ())
    if paths:
        return paths
    seen: list[str] = []
    for view in views:
        for path in view.features:
            if path not in seen:
                seen.append(path)
    return seen


def render_spatial_visualizations(
    reader, out_dir: Path | str, settings: Mapping[str, Any]
) -> dict[str, Any]:
    """Render every requested map; return the manifest that records the run."""
    out_dir = Path(out_dir)
    views = list(reader.iter_views())
    layers = _resolve_layers(reader, views, settings.get("layers"))
    cpus = int(settings.get("cpus", 12))
    workers = cpus if cpus > 0 else 1
    attention_maps = settings.get("attention_maps") or {}
    mask_display = str(settings.get("mask_display") or "overlay")
    query_csv = settings.get("query_csv")
    coordinates = (
        read_query_coordinates(query_csv, reader.image_keys) if query_csv else None
    )
    if coordinates is not None:
        _resolve_coordinates(views, coordinates)
    mask_cache = _MaskCache(reader, settings) if settings.get("masks") else None

    jobs: list[tuple[str, Any, str]] = []
    for view in views:
        for layer in layers:
            if layer not in view.features:
                continue
            if settings.get("pca_map"):
                jobs.append(("pca", view, layer))
            if coordinates is not None:
                jobs.append(("query_similarity", view, layer))
            if settings.get("attention_map"):
                jobs.append(("attention", view, layer))

    def figure_path(view, layer: str, kind: str) -> Path:
        return (
            Path(DIRECTORY)
            / view.image_key
            / view.view_id
            / f"{_layer_slug(layer)}_{kind}.png"
        )

    def run(job: tuple[str, Any, str]) -> dict[str, Any]:
        kind, view, layer = job
        entry: dict[str, Any] = {
            "image_key": view.image_key,
            "view_id": view.view_id,
            "layer": layer,
            "kind": kind,
            "path": None,
            "status": "unavailable",
            "reason": None,
        }
        try:
            masks = mask_cache.get(view) if mask_cache is not None else None
            coordinate = None
            if kind == "query_similarity":
                image_coordinate = coordinates["images"].get(view.image_key) or {}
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
                coordinate = resolved
            elif kind == "attention":
                weights = attention_maps.get((view.image_key, view.view_id, layer))
                if weights is None:
                    entry["reason"] = ATTENTION_UNAVAILABLE
                    return entry
            path = out_dir / figure_path(view, layer, kind)
            if kind == "pca":
                _write_pca_map(
                    path,
                    view,
                    layer,
                    view.features[layer],
                    masks=masks,
                    mask_display=mask_display,
                )
            elif kind == "query_similarity":
                _write_query_map(
                    path,
                    view,
                    layer,
                    view.features[layer],
                    coordinate,
                    masks=masks,
                    mask_display=mask_display,
                )
            else:
                _write_attention_map(path, layer, weights)
            entry.update(
                path=figure_path(view, layer, kind).as_posix(),
                status="written",
                row=coordinate["row"] if coordinate else None,
                column=coordinate["column"] if coordinate else None,
            )
        except VisualizationUnavailable as error:
            entry.update(status="unavailable", reason=str(error))
        except Exception as error:  # noqa: BLE001 - one job never cancels the run
            entry.update(status="failed", reason=str(error)[:200])
        return entry

    with ThreadPoolExecutor(max_workers=workers) as pool:
        entries = list(pool.map(run, jobs))

    attention_report = None
    if settings.get("attention_map"):
        layer_status = {}
        for layer in layers:
            available = any(
                (view.image_key, view.view_id, layer) in attention_maps
                for view in views
            )
            layer_status[layer] = (
                {"status": "available", "reason": None}
                if available
                else {"status": "unavailable", "reason": ATTENTION_UNAVAILABLE}
            )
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
    if settings.get("masks"):
        images: dict[str, Any] = {}
        for view in views:
            result = mask_cache.get(view) if mask_cache is not None else {}
            images.setdefault(view.image_key, {})[view.view_id] = {
                "status": result.get("status"),
                "reason": result.get("reason"),
                "records": result.get("records", []),
            }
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
            "cpus": cpus,
            "layers": list(layers),
        },
        "resolved": {
            "workers": workers,
            "layers": list(layers),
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
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    manifest["manifest_path"] = FILENAME_MANIFEST
    manifest["files"] = [*manifest["files"], FILENAME_MANIFEST]
    return manifest
