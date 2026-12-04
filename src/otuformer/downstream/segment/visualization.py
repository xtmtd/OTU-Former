"""Optional RGB exports for segment predictions (all off by default).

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


def render_masked_image(path: Path, prediction: ImagePrediction, rgb: np.ndarray) -> None:
    """Original-size transparent cutout of all selected foreground."""
    source = _rgb(rgb)
    foreground = np.asarray(prediction.labels) > 0
    foreground &= np.asarray(prediction.support)
    alpha = (foreground.astype(np.uint8) * 255)
    _save(Path(path), np.dstack([source, alpha]))


def _class_color(class_id: int) -> tuple[int, int, int]:
    palette = [
        (230, 60, 60),
        (60, 160, 230),
        (60, 190, 90),
        (240, 190, 60),
        (170, 90, 220),
    ]
    return palette[(int(class_id) - 1) % len(palette)]


def render_overlay(path: Path, prediction: ImagePrediction, rgb: np.ndarray) -> None:
    """Class-coloured outlines and object ids over the original image."""
    from PIL import Image, ImageDraw

    source = _rgb(rgb).copy()
    image = Image.fromarray(source)
    draw = ImageDraw.Draw(image)
    for obj in prediction.objects:
        mask = _rle_mask(obj)
        outline = np.zeros_like(mask)
        outline[1:, :] |= mask[1:, :] & ~mask[:-1, :]
        outline[:-1, :] |= mask[:-1, :] & ~mask[1:, :]
        outline[:, 1:] |= mask[:, 1:] & ~mask[:, :-1]
        outline[:, :-1] |= mask[:, :-1] & ~mask[:, 1:]
        rows, columns = np.nonzero(outline)
        color = _class_color(obj.class_id)
        for row, column in zip(rows.tolist(), columns.tolist()):
            draw.point((column, row), fill=color)
        x, y, _width, _height = obj.bbox_xywh
        draw.text((int(x) + 2, int(y) + 1), obj.object_id, fill=color)
    _save(Path(path), np.asarray(image.convert("RGB")))
