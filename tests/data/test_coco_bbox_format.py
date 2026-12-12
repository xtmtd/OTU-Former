"""Declared COCO bbox conventions are normalized once at ingestion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from otuformer.data.coco import BBOX_FORMATS, normalize_instance_bboxes
from otuformer.data.reader import read_dataset
from otuformer.vision.geometry import build_eval_view, transform_annotations

IMAGE_SIZE = (100, 100)


def _payload(
    bbox: list,
    *,
    polygon: list[float] | None = None,
    width: int = 100,
    height: int = 100,
) -> dict:
    segmentation = [polygon] if polygon is not None else [[10, 10, 60, 10, 60, 60]]
    return {
        "images": [{"id": 1, "file_name": "a.png", "width": width, "height": height}],
        "categories": [{"id": 2, "name": "Head"}],
        "annotations": [
            {
                "id": 11,
                "image_id": 1,
                "category_id": 2,
                "bbox": bbox,
                "area": 2500,
                "iscrowd": 0,
                "segmentation": segmentation,
            }
        ],
    }


def _write_source(tmp_path: Path, payload: dict, name: str = "source.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _images(tmp_path: Path, size=IMAGE_SIZE) -> Path:
    root = tmp_path / "images"
    root.mkdir(exist_ok=True)
    Image.new("RGB", size, (30, 60, 90)).save(root / "a.png")
    return root


def _read(tmp_path: Path, payload: dict, fmt: str, name: str = "source.json"):
    images = _images(tmp_path)
    source = _write_source(tmp_path, payload, name)
    return read_dataset(images, coco_instances=source, input_bbox_format=fmt)


def _canonical(bundle) -> tuple:
    annotations = bundle.sources["instances"].annotations_by_image[1]
    return tuple(tuple(annotation["bbox"]) for annotation in annotations)


def test_explicit_xywh_and_half_open_xyxy_sources_are_identical(tmp_path):
    xywh = _payload([10, 10, 50, 50], polygon=[10, 10, 60, 10, 60, 60, 10, 60])
    xyxy = _payload([10, 10, 60, 60], polygon=[10, 10, 60, 10, 60, 60, 10, 60])

    left = _read(tmp_path, xywh, "xywh", name="xywh.json")
    right = _read(tmp_path, xyxy, "xyxy", name="xyxy.json")
    left.raise_for_errors()
    right.raise_for_errors()

    assert _canonical(left) == _canonical(right) == ((10, 10, 50, 50),)
    assert left.sources["instances"].bbox_format["resolved"] == "xywh"
    assert right.sources["instances"].bbox_format["resolved"] == "xyxy"

    # The bbox fallback consumer sees one canonical geometry for both sources.
    image = Image.open(_images(tmp_path) / "a.png")
    _, trace = build_eval_view(image, name="whole-specimen-pad", size=100)
    rendered = []
    for bundle in (left, right):
        annotation = bundle.sources["instances"].annotations_by_image[1][0]
        records = transform_annotations(
            [annotation],
            bundle.sources["instances"].categories_by_id,
            trace,
            role="instances",
        )
        rendered.append(records)
    assert rendered[0] == rendered[1]


def test_auto_fails_when_both_conventions_explain_a_source(tmp_path):
    payload = _payload([10, 10, 50, 50], polygon=[10, 10, 50, 10, 50, 50, 10, 50])
    bundle = _read(tmp_path, payload, "auto")
    with pytest.raises(ValueError, match="insufficient"):
        bundle.raise_for_errors()


def test_auto_rejects_mixed_and_unexplained_sources():
    mixed = {
        "images": [{"id": 1, "file_name": "a.png", "width": 100, "height": 100}],
        "categories": [{"id": 2, "name": "Head"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 2,
                "bbox": [1, 1, 0, 0],
                "area": 0,
                "iscrowd": 0,
                "segmentation": [],
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 2,
                "bbox": [10, 10, 95, 95],
                "area": 100,
                "iscrowd": 0,
                "segmentation": [[10, 10, 90, 10, 90, 90]],
            },
        ],
    }
    with pytest.raises(ValueError, match="mixes conventions"):
        normalize_instance_bboxes(mixed, requested="auto")

    unexplained = _payload([10, 10, 200, 200], polygon=[10, 10, 20, 10, 20, 20])
    with pytest.raises(ValueError, match="neither"):
        normalize_instance_bboxes(unexplained, requested="auto")


def test_auto_resolves_from_image_bounds_and_polygon_support():
    # Pillar case: 95-wide boxes cannot be xywh inside a 100-pixel canvas.
    wide = _payload([10, 10, 95, 95], polygon=[10, 10, 95, 10, 95, 95])
    payload, provenance = normalize_instance_bboxes(wide, requested="auto")
    assert provenance["resolved"] == "xyxy"
    assert payload["annotations"][0]["bbox"] == [10, 10, 85, 85]

    # A non-tight polygon that only fits the xywh interpretation.
    tall = _payload([10, 10, 50, 50], polygon=[10, 10, 60, 10, 60, 60])
    payload, provenance = normalize_instance_bboxes(tall, requested="auto")
    assert provenance["resolved"] == "xywh"
    assert payload["annotations"][0]["bbox"] == [10, 10, 50, 50]


def test_declared_formats_are_recorded_and_invalid_ones_rejected(tmp_path):
    payload = _payload([10, 10, 50, 50])
    bundle = _read(tmp_path, payload, "xywh")
    provenance = bundle.sources["instances"].bbox_format
    assert provenance["requested"] == "xywh"
    assert provenance["resolved"] == "xywh"
    assert provenance["evidence"]["mode"] == "declared"

    with pytest.raises(ValueError):
        read_dataset(
            _images(tmp_path),
            coco_instances=_write_source(tmp_path, payload, "bad.json"),
            input_bbox_format="cxcywh",
        )
    assert set(BBOX_FORMATS) == {"xywh", "xyxy", "auto"}


def test_measurement_rle_keeps_the_declaration_policy_after_conversion(tmp_path):
    pytest.importorskip("pycocotools")
    from pycocotools import mask as mask_utils

    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:60, 10:60] = 1
    encoded = mask_utils.encode(np.asfortranarray(mask))
    encoded["counts"] = encoded["counts"].decode("ascii")
    payload = {
        "images": [{"id": 1, "file_name": "a.png", "width": 100, "height": 100}],
        "categories": [{"id": 2, "name": "Head"}],
        "annotations": [
            {
                "id": 11,
                "image_id": 1,
                "category_id": 2,
                "bbox": [0, 0, 100, 100],  # accurate under neither 50-extent reading
                "area": int(mask.sum()),
                "iscrowd": 0,
                "segmentation": encoded,
            }
        ],
    }
    bundle = read_dataset(
        _images(tmp_path),
        coco_instances=_write_source(tmp_path, payload),
        input_bbox_format="xyxy",
        annotation_policy="measurement",
    )
    bundle.raise_for_errors()
    bbox = bundle.sources["instances"].annotations_by_image[1][0]["bbox"]
    assert bbox == [0, 0, 100, 100]
    codes = {issue.code for issue in bundle.validation.issues}
    assert "bbox_out_of_bounds" not in codes


def test_panoptic_sources_reject_a_nonstandard_bbox_declaration(tmp_path):
    from otuformer.data.coco import index_coco
    from otuformer.data.records import FileSnapshot

    payload = {
        "images": [{"id": 1, "file_name": "a.png", "width": 10, "height": 10}],
        "categories": [{"id": 2, "name": "Head", "isthing": 1, "iscrowd": 0}],
        "annotations": [
            {
                "image_id": 1,
                "file_name": "panoptic.png",
                "segments_info": [
                    {"id": 1, "category_id": 2, "iscrowd": 0, "area": 4, "bbox": [1, 1, 2, 2]}
                ],
            }
        ],
    }
    snapshot = FileSnapshot(path=tmp_path / "p.json", sha256="0" * 64, size_bytes=1)
    with pytest.raises(ValueError, match="panoptic"):
        index_coco("panoptic", payload, snapshot, input_bbox_format="auto")
    # The declared default still parses panoptic segment boxes.
    assert index_coco("panoptic", payload, snapshot) is not None
