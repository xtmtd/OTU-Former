"""Shared generated fixtures for the downstream-segment tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def write_image(path: Path, *, size=(64, 48), color=(20, 40, 60), mode="RGB") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, size, color).save(path)
    return path


def polygon(x0: int, y0: int, x1: int, y1: int) -> list[float]:
    return [x0, y0, x1, y0, x1, y1, x0, y1]


def coco_source(
    images: list[dict],
    annotations: list[dict],
    *,
    categories: list[dict] | None = None,
) -> dict:
    return {
        "images": images,
        "categories": categories
        or [
            {"id": 7, "name": "Head"},
            {"id": 9, "name": "Pronotum"},
        ],
        "annotations": annotations,
    }


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_csv(path: Path, header: list[str], rows: list[list]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def rle_mask(width: int, height: int, box: tuple[int, int, int, int]) -> dict:
    from pycocotools import mask as mask_utils

    values = np.zeros((height, width), dtype=np.uint8)
    x0, y0, x1, y1 = box
    values[y0:y1, x0:x1] = 1
    encoded = mask_utils.encode(np.asfortranarray(values))
    encoded["counts"] = encoded["counts"].decode("ascii")
    return encoded


def image_entry(image_id: int, file_name: str, width: int, height: int) -> dict:
    return {
        "id": image_id,
        "file_name": file_name,
        "width": width,
        "height": height,
    }


def annotation(
    annotation_id: int,
    image_id: int,
    category_id: int,
    segmentation: list | dict,
    *,
    bbox=(0, 0, 4, 4),
    area: float = 16.0,
    iscrowd: int = 0,
) -> dict:
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": list(bbox),
        "area": area,
        "iscrowd": iscrowd,
        "segmentation": segmentation,
    }


def write_void(path: Path, width: int, height: int, box: tuple[int, int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.zeros((height, width), dtype=np.uint8)
    x0, y0, x1, y1 = box
    values[y0:y1, x0:x1] = 255
    Image.fromarray(values, mode="L").save(path)
    return path
