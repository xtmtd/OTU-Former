"""Deterministic measurement fixtures generated into ``tmp_path`` at call time.

No image, mask or model payload is committed. Shapes are small and analytic so
the expected geometry is written down next to the input, not inferred from the
implementation.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 20


def write_image(path: Path, size=(SIZE, SIZE), colour=(12, 34, 56)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, colour).save(path)
    return path


def write_mask(path: Path, array: np.ndarray, *, mode: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(array, mode=mode) if mode else Image.fromarray(array)
    image.save(path)
    return path


def write_json(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_csv(path: Path, header, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def rectangle(x0: float, y0: float, x1: float, y1: float) -> list[float]:
    return [x0, y0, x1, y0, x1, y1, x0, y1]


def coco_annotation(
    annotation_id: int,
    *,
    image_id: int = 1,
    category_id: int = 1,
    segmentation=None,
    bbox=(0.0, 0.0, 4.0, 4.0),
    area: float = 16.0,
    iscrowd: int = 0,
    score: float | None = None,
    **extra,
) -> dict:
    annotation = {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": list(bbox),
        "area": area,
        "iscrowd": iscrowd,
        "segmentation": segmentation if segmentation is not None else [
            rectangle(0, 0, 4, 4)
        ],
        **extra,
    }
    if score is not None:
        annotation["score"] = score
    return annotation


def coco_source(
    annotations,
    *,
    images=None,
    categories=None,
) -> dict:
    return {
        "info": {"description": "measurement fixture"},
        "images": images
        if images is not None
        else [{"id": 1, "file_name": "a.png", "width": SIZE, "height": SIZE}],
        "categories": categories
        if categories is not None
        else [{"id": 1, "name": "insect"}],
        "annotations": list(annotations),
    }


def write_coco_case(tmp_path: Path, annotations, *, images=None, categories=None):
    """One image root plus one COCO source with measurement annotations."""
    images_dir = tmp_path / "images"
    write_image(images_dir / "a.png")
    source = write_json(
        tmp_path / "ann" / "instances.json",
        coco_source(annotations, images=images, categories=categories),
    )
    return images_dir, source
