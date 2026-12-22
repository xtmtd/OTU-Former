"""Small detection-test fixtures: RGB files, strict CSV and COCO documents."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image


def write_image(path: Path, *, size=(16, 12), color=(20, 40, 60)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    return path


def write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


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
    bbox: tuple[float, float, float, float],
    *,
    segmentation: object = None,
    iscrowd: int = 0,
    **extra: object,
) -> dict:
    payload = {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": list(bbox),
        "area": float(bbox[2] * bbox[3]),
        "iscrowd": iscrowd,
        "segmentation": segmentation,
    }
    payload.update(extra)
    return payload


def coco_source(images: list[dict], annotations: list[dict], categories=None) -> dict:
    return {
        "images": images,
        "annotations": annotations,
        "categories": categories
        if categories is not None
        else [
            {"id": 7, "name": "Head"},
            {"id": 9, "name": "Pronotum"},
        ],
    }
