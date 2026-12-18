"""Optional inspection exports for segment predictions.

Every export is derived from the same final masks the product publishes, so a
crop, cutout or overlay can never disagree with the label PNG or the RLEs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .records import ImagePrediction

__all__ = ["render_crops", "render_masked_image", "render_overlay"]


def _rgb(rgb: np.ndarray) -> np.ndarray:
    values = np.asarray(rgb)
    if values.dtype != np.uint8:
        values = np.clip(values, 0, 255).astype(np.uint8)
    return values[..., :3]


def _display_rgb(source: np.ndarray) -> np.ndarray:
    """Composite source transparency on white for inspection, never for inference."""
    from PIL import Image

    values = np.asarray(source)
    if values.ndim == 3 and values.shape[2] == 4:
        rgba = Image.fromarray(values)
        return np.asarray(Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")).copy()
    return _rgb(values).copy()


def _save(path: Path, array: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def _rle_mask(obj) -> np.ndarray:
    from ...data.masks import require_pycocotools, quiet_pycocotools_decode

    mask_utils = require_pycocotools()
    payload = dict(obj.mask_rle)
    counts = payload["counts"]
    if isinstance(counts, str):
        counts = counts.encode("ascii")
    with quiet_pycocotools_decode():
        decoded = mask_utils.decode(
            {"size": [int(payload["size"][0]), int(payload["size"][1])], "counts": counts}
        )
    return np.asarray(decoded, dtype=bool)


def render_crops(
    directory: Path, prediction: ImagePrediction, rgb: np.ndarray, *, key_id: str,
    mode: str = "separate", megaregion_distance_px: float = 5.0,
) -> list[dict[str, Any]]:
    """Tight RGBA crops, written separately or assembled at native resolution."""
    if mode not in ("separate", "sheet", "megacrops"):
        raise ValueError("crop mode must be separate, sheet or megacrops")
    if mode != "separate":
        from .regions import group_regions

        groups = (tuple(range(len(prediction.objects))),) if mode == "sheet" else group_regions(
            prediction.objects, distance_px=megaregion_distance_px
        )
        entries = []
        source = _rgb(rgb)
        for number, indices in enumerate(groups, 1):
            if not indices:
                continue
            union = np.zeros(prediction.labels.shape, dtype=bool)
            for index in indices:
                union |= _rle_mask(prediction.objects[index])
            ys, xs = np.nonzero(union)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            group_id = f"megaregion-{number:04d}"
            suffix = "" if mode == "sheet" else f"-{group_id}"
            path = Path(directory) / f"{key_id}{suffix}.png"
            _save(path, np.dstack([source[y0:y1, x0:x1], union[y0:y1, x0:x1].astype(np.uint8) * 255]))
            for index in indices:
                obj = prediction.objects[index]
                x, y, w, h = obj.bbox_xywh
                entry = {"object_id": obj.object_id, "path": path.as_posix(),
                         "offset_x": x, "offset_y": y,
                         "sheet_bbox_xywh": [x - x0, y - y0, w, h]}
                if mode == "megacrops":
                    entry["megaregion_id"] = group_id
                entries.append(entry)
        by_id = {entry["object_id"]: entry for entry in entries}
        return [by_id[obj.object_id] for obj in prediction.objects]

    directory = Path(directory)
    source = _rgb(rgb)
    crops: list[dict[str, Any]] = []
    for obj in prediction.objects:
        mask = _rle_mask(obj)
        rows, columns = np.nonzero(mask)
        if rows.size == 0:  # pragma: no cover - objects are non-empty
            continue
        y0, y1 = int(rows.min()), int(rows.max()) + 1
        x0, x1 = int(columns.min()), int(columns.max()) + 1
        core = source[y0:y1, x0:x1]
        alpha = mask[y0:y1, x0:x1]
        rgba = np.dstack([core, (alpha.astype(np.uint8) * 255)])
        path = directory / f"{key_id}-{obj.object_id}.png"
        _save(path, rgba)
        crops.append(
            {
                "object_id": obj.object_id,
                "path": path.as_posix(),
                "offset_x": x0,
                "offset_y": y0,
            }
        )
    return crops


def render_masked_image(path: Path, prediction: ImagePrediction, rgb: np.ndarray | None, *, mode: str = "black") -> None:
    """Display foreground as black, binary, or class-colored mask."""
    labels = np.asarray(prediction.labels)
    support = np.asarray(prediction.support, dtype=bool)
    foreground = (labels > 0) & support
    if mode == "binary":
        shown = np.repeat((foreground.astype(np.uint8) * 255)[..., None], 3, axis=2)
    elif mode == "black":
        if rgb is None:
            raise ValueError("black masked display needs original RGB pixels")
        shown = _display_rgb(rgb)
        shown[foreground] = 0
    elif mode == "color":
        shown = np.zeros((*labels.shape, 3), dtype=np.uint8)
        for class_id in sorted(int(value) for value in np.unique(labels[support]) if int(value) > 0):
            shown[support & (labels == class_id)] = _class_color(class_id)
    else:
        raise ValueError("masked image mode must be black, binary or color")
    _mark_unsupported(shown, support)
    _save(Path(path), shown)


def _mark_unsupported(shown: np.ndarray, support: np.ndarray) -> None:
    y, x = np.indices(support.shape)
    checker = np.where((x // 8 + y // 8) % 2, 160, 96).astype(np.uint8)
    shown[~np.asarray(support)] = checker[~np.asarray(support), None]


def _class_color(class_id: int) -> tuple[int, int, int]:
    import colorsys

    hue = ((int(class_id) - 1) * 0.618033988749895) % 1.0
    return tuple(round(channel * 255) for channel in colorsys.hsv_to_rgb(hue, 0.75, 0.95))


def render_overlay(path: Path, prediction: ImagePrediction, rgb: np.ndarray, *, mode: str = "color") -> None:
    """Class-colored contours, translucent color fill or monochrome outlines."""
    if mode not in ("color", "color-fill", "monochrome"):
        raise ValueError("overlay mode must be color, color-fill or monochrome")
    from PIL import Image, ImageDraw

    source = _display_rgb(rgb)
    if mode == "color-fill":
        labels = np.asarray(prediction.labels)
        support = np.asarray(prediction.support, dtype=bool)
        base = source.astype(np.float32)
        alpha = np.float32(0.45)
        for class_id in sorted(int(value) for value in np.unique(labels[support]) if int(value) > 0):
            mask = support & (labels == class_id)
            color = np.asarray(_class_color(class_id), dtype=np.float32)
            base[mask] = base[mask] * (np.float32(1.0) - alpha) + color * alpha
        source = np.clip(np.rint(base), 0, 255).astype(np.uint8)
    image = Image.fromarray(source)
    draw = ImageDraw.Draw(image)
    for obj in prediction.objects:
        mask = _rle_mask(obj)
        from scipy.ndimage import binary_erosion

        outline = mask & ~binary_erosion(mask, border_value=0)
        rows, columns = np.nonzero(outline)
        color = _class_color(obj.class_id) if mode in ("color", "color-fill") else (0, 0, 0)
        if mode == "monochrome":
            from scipy.ndimage import binary_dilation

            outer = binary_dilation(outline) & ~outline
            ys, xs = np.nonzero(outer)
            for row, column in zip(ys.tolist(), xs.tolist()):
                draw.point((column, row), fill=(255, 255, 255))
        for row, column in zip(rows.tolist(), columns.tolist()):
            draw.point((column, row), fill=color)
        x, y, _width, _height = obj.bbox_xywh
        draw.text((int(x) + 2, int(y) + 1), obj.object_id, fill=color,
                  stroke_width=1 if mode == "monochrome" else 0, stroke_fill=(255, 255, 255))
    shown = np.asarray(image.convert("RGB")).copy()
    _mark_unsupported(shown, prediction.support)
    _save(Path(path), shown)
