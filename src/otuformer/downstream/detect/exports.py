"""Optional inspection exports for detection predictions."""

from __future__ import annotations

import colorsys
import io
import re
import unicodedata
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw

from ..batch_resume import atomic_bytes
from .records import CategoryMap, DetectionPrediction

__all__ = [
    "validate_export_names",
    "render_overlay",
    "render_masked",
    "render_crops",
    "artifact_stem",
]


def _rgb_image(rgb: Any) -> Image.Image:
    if isinstance(rgb, Image.Image):
        return rgb.convert("RGB").copy()
    import numpy as np

    array = rgb.detach().cpu().numpy() if hasattr(rgb, "detach") else np.asarray(rgb)
    if array.ndim == 3 and array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
        array = np.transpose(array, (1, 2, 0))
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def artifact_stem(image_key: str) -> str:
    relative = Path(image_key)
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or "\\" in image_key
        or not image_key
        or any(not part for part in image_key.split("/"))
    ):
        raise ValueError("source path must be a safe relative image path")
    return relative.with_suffix("").as_posix()


def _safe_component(value: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", str(value).strip())
    return cleaned.strip("._") or "object"


def _save_png(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    atomic_bytes(path, buffer.getvalue())


def validate_export_names(
    image_keys: Sequence[str],
    *,
    save_object_crops: str,
    save_masked_image: str,
    save_overlay: str,
) -> None:
    """Refuse colliding or unsafe export paths before product activation."""
    if save_object_crops not in ("none", "separate", "sheet"):
        raise ValueError("invalid crop mode; expected none, separate or sheet")
    if save_masked_image not in ("none", "black", "binary", "color"):
        raise ValueError("invalid masked image mode; expected none, black, binary or color")
    if save_overlay not in ("none", "color", "color-fill", "monochrome"):
        raise ValueError("invalid overlay mode; expected none, color, color-fill or monochrome")
    stems: dict[str, str] = {}
    files: set[str] = set()
    directories: set[str] = set()
    for key in image_keys:
        stem = unicodedata.normalize("NFC", artifact_stem(key)).casefold()
        if stem in stems:
            raise ValueError(
                f"artifact name collision: {stems[stem]!r} and {key!r} share {stem!r}"
            )
        stems[stem] = key
        relative_paths: list[str] = []
        if save_overlay != "none":
            relative_paths.append(f"overlay/{stem}.png")
        if save_masked_image != "none":
            relative_paths.append(f"masked/{stem}.png")
        if save_object_crops == "sheet":
            relative_paths.append(f"crops/{stem}.png")
        # Separate crops use a per-image index namespace, so their names cannot
        # collide across different image keys regardless of detection/category.
        for relative in relative_paths:
            path = Path(relative)
            parents = {parent.as_posix() for parent in path.parents if parent != Path(".")}
            if (
                relative in files
                or relative in directories
                or any(parent in files for parent in parents)
            ):
                raise ValueError(f"artifact name collision for {key!r}: {relative}")
            files.add(relative)
            directories.update(parents)


def _class_color(class_index: int) -> tuple[int, int, int]:
    hue = ((int(class_index) + 1) * 0.618033988749895) % 1.0
    return tuple(round(channel * 255) for channel in colorsys.hsv_to_rgb(hue, 0.75, 0.95))


def _label_text(categories: CategoryMap, class_index: int, score: float) -> str:
    name = (
        categories.names[int(class_index)]
        if 0 <= int(class_index) < categories.class_count else str(class_index)
    )
    return f"{name} {float(score):.2f}"


def _boxes(prediction: DetectionPrediction, width: int, height: int):
    for index in range(int(prediction.scores.shape[0])):
        x, y, w, h = (float(v) for v in prediction.boxes_xywh[index])
        x0 = max(0, min(width, int(round(x))))
        y0 = max(0, min(height, int(round(y))))
        x1 = max(0, min(width, int(round(x + w))))
        y1 = max(0, min(height, int(round(y + h))))
        yield index, (x, y, w, h), (x0, y0, x1, y1)


def render_overlay(
    path: Path,
    prediction: DetectionPrediction,
    rgb: Any,
    *,
    categories: CategoryMap,
    mode: str = "color",
) -> None:
    if mode not in ("color", "color-fill", "monochrome"):
        raise ValueError("overlay mode must be color, color-fill or monochrome")
    source = _rgb_image(rgb)
    width, height = source.size
    if mode == "color-fill":
        overlay = Image.new("RGBA", source.size, (0, 0, 0, 0))
        fill_draw = ImageDraw.Draw(overlay)
        for index, _box, coords in _boxes(prediction, width, height):
            color = _class_color(int(prediction.class_indices[index]))
            fill_draw.rectangle(coords, fill=(*color, 115))
        source = Image.alpha_composite(source.convert("RGBA"), overlay).convert("RGB")
    image = source.convert("RGBA")
    draw = ImageDraw.Draw(image)
    for index, _box, coords in _boxes(prediction, width, height):
        color = _class_color(int(prediction.class_indices[index]))
        if mode == "monochrome":
            draw.rectangle(coords, outline=(255, 255, 255), width=3)
            draw.rectangle(coords, outline=(0, 0, 0), width=1)
            text_color = (255, 255, 255)
            stroke = (0, 0, 0)
        else:
            draw.rectangle(coords, outline=color, width=2)
            text_color = color
            stroke = (0, 0, 0) if mode == "color-fill" else None
        label = _label_text(
            categories, int(prediction.class_indices[index]), float(prediction.scores[index])
        )
        x0, y0, _x1, _y1 = coords
        draw.text(
            (x0 + 2, max(0, y0 - 11)),
            label,
            fill=text_color,
            stroke_width=1 if stroke is not None else 0,
            stroke_fill=stroke,
        )
    _save_png(image.convert("RGB"), path)


def render_masked(
    path: Path,
    prediction: DetectionPrediction,
    rgb: Any,
    *,
    categories: CategoryMap,
    mode: str = "black",
) -> None:
    if mode not in ("black", "binary", "color"):
        raise ValueError("masked image mode must be black, binary or color")
    source = _rgb_image(rgb)
    if mode == "black":
        image = source
    else:
        image = Image.new("RGB", source.size, (0, 0, 0))
    width, height = image.size
    draw = ImageDraw.Draw(image)
    for index, _box, coords in _boxes(prediction, width, height):
        class_index = int(prediction.class_indices[index])
        fill = (
            (0, 0, 0) if mode == "black"
            else (255, 255, 255) if mode == "binary"
            else _class_color(class_index)
        )
        draw.rectangle(coords, fill=fill)
    _save_png(image, path)


def render_crops(
    directory: Path,
    prediction: DetectionPrediction,
    rgb: Any,
    *,
    stem: str,
    image_index: int,
    categories: CategoryMap,
    mode: str,
) -> list[str]:
    if mode not in ("separate", "sheet"):
        raise ValueError("crop mode must be separate or sheet")
    image = _rgb_image(rgb)
    width, height = image.size
    paths: list[str] = []
    boxes = list(_boxes(prediction, width, height))
    if not boxes:
        return paths
    if mode == "sheet":
        x0 = min(coords[0] for _index, _box, coords in boxes)
        y0 = min(coords[1] for _index, _box, coords in boxes)
        x1 = max(coords[2] for _index, _box, coords in boxes)
        y1 = max(coords[3] for _index, _box, coords in boxes)
        if x1 > x0 and y1 > y0:
            path = Path(directory) / f"{stem}.png"
            _save_png(image.crop((x0, y0, x1, y1)), path)
            paths.append(path.as_posix())
        return paths
    namespace = Path(directory) / f"{int(image_index):04d}-{stem}"
    try:
        for index, _box, (x0, y0, x1, y1) in boxes:
            if x1 <= x0 or y1 <= y0:
                continue
            class_index = int(prediction.class_indices[index])
            category = (
                categories.names[class_index]
                if 0 <= class_index < categories.class_count else str(class_index)
            )
            path = namespace / f"{index + 1:04d}-{_safe_component(category)}.png"
            _save_png(image.crop((x0, y0, x1, y1)), path)
            paths.append(path.as_posix())
    except Exception:
        for item in paths:
            try:
                Path(item).unlink(missing_ok=True)
            except OSError:
                pass
        parent = namespace
        root = Path(directory)
        while parent != root:
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent
        raise
    return paths
