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
    return values


def _save(path: Path, array: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def _rle_mask(obj) -> np.ndarray:
    from ...data.masks import require_pycocotools

    mask_utils = require_pycocotools()
    payload = dict(obj.mask_rle)
    counts = payload["counts"]
    if isinstance(counts, str):
        counts = counts.encode("ascii")
    decoded = mask_utils.decode(
        {"size": [int(payload["size"][0]), int(payload["size"][1])], "counts": counts}
    )
    return np.asarray(decoded, dtype=bool)


def render_crops(
    directory: Path, prediction: ImagePrediction, rgb: np.ndarray, *, key_id: str
) -> list[dict[str, Any]]:
    """One tight RGBA PNG per object containing only that object's mask."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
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
    """Display foreground as black on RGB, or white on a black canvas."""
    foreground = (np.asarray(prediction.labels) > 0) & np.asarray(prediction.support)
    if mode == "binary":
        shown = np.repeat((foreground.astype(np.uint8) * 255)[..., None], 3, axis=2)
    elif mode == "black":
        if rgb is None:
            raise ValueError("black masked display needs original RGB pixels")
        shown = _rgb(rgb).copy()
        shown[foreground] = 0
    else:
        raise ValueError("masked image mode must be black or binary")
    _mark_unsupported(shown, prediction.support)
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
    """Class-colored or black/white double contours over the original RGB."""
    if mode not in ("color", "monochrome"):
        raise ValueError("overlay mode must be color or monochrome")
    from PIL import Image, ImageDraw

    source = _rgb(rgb).copy()
    image = Image.fromarray(source)
    draw = ImageDraw.Draw(image)
    for obj in prediction.objects:
        mask = _rle_mask(obj)
        from scipy.ndimage import binary_erosion

        outline = mask & ~binary_erosion(mask, border_value=0)
        rows, columns = np.nonzero(outline)
        color = _class_color(obj.class_id) if mode == "color" else (0, 0, 0)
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
