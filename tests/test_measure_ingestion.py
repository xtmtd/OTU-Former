"""Measurement-only annotation-local isolation in the shared reader."""

import copy
import json
from pathlib import Path

import pytest
from PIL import Image

from otuformer.data.provenance import (
    data_content_digest,
    selection_metadata_digest,
)
from otuformer.data.reader import read_dataset


def write_png(path: Path, size=(20, 20), color=(10, 20, 30)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def write_json(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def polygon(x0, y0, x1, y1):
    return [x0, y0, x1, y0, x1, y1, x0, y1]


def source_with(*annotations):
    return {
        "images": [{"id": 1, "file_name": "a.png", "width": 20, "height": 20}],
        "categories": [{"id": 1, "name": "insect"}],
        "annotations": list(annotations),
    }


def annotation(annotation_id, *, segmentation, area=16, bbox=None, iscrowd=0):
    return {
        "id": annotation_id,
        "image_id": 1,
        "category_id": 1,
        "bbox": bbox if bbox is not None else [0, 0, 4, 4],
        "area": area,
        "iscrowd": iscrowd,
        "segmentation": segmentation,
    }


def build(tmp_path, annotations):
    images = tmp_path / "images"
    write_png(images / "a.png")
    source = write_json(tmp_path / "ann" / "instances.json", source_with(*annotations))
    return images, source


def test_measure_policy_retains_good_and_bad_identities(tmp_path):
    images, source = build(
        tmp_path,
        [
            annotation(1, segmentation=[polygon(0, 0, 4, 4)]),
            annotation(2, segmentation=[]),
        ],
    )

    strict = read_dataset(images, coco_instances=source)
    assert not strict.validation.valid
    assert strict.sources == {}

    bundle = read_dataset(
        images, coco_instances=source, annotation_policy="measurement"
    )
    assert bundle.validation.valid
    assert {a["id"] for a in bundle.annotations_for("a.png", "instances")} == {1, 2}
    assert [(i.reference, i.code) for i in bundle.annotation_issues] == [
        (2, "empty_segmentation")
    ]
    assert bundle.annotation_issues[0].severity == "error"
    assert bundle.annotation_issues[0].source_id == "instances"
    assert bundle.annotation_issues[0].image_key == "a.png"

    # Default provenance identities stay byte-compatible.
    assert data_content_digest(bundle) == data_content_digest(
        read_dataset(images, coco_instances=source, annotation_policy="measurement")
    )
    assert selection_metadata_digest(bundle) == selection_metadata_digest(
        read_dataset(images, coco_instances=source, annotation_policy="measurement")
    )


def _duplicate_image_id():
    payload = source_with(annotation(1, segmentation=[polygon(0, 0, 4, 4)]))
    payload["images"].append(dict(payload["images"][0]))
    return payload


def _duplicate_category_id():
    payload = source_with(annotation(1, segmentation=[polygon(0, 0, 4, 4)]))
    payload["categories"].append({"id": 1, "name": "other"})
    return payload


def _duplicate_annotation_id():
    return source_with(
        annotation(1, segmentation=[polygon(0, 0, 4, 4)]),
        annotation(1, segmentation=[polygon(5, 5, 9, 9)]),
    )


def _missing_image_id():
    payload = source_with(annotation(1, segmentation=[polygon(0, 0, 4, 4)]))
    del payload["images"][0]["id"]
    return payload


def _dangling_image():
    payload = source_with(annotation(1, segmentation=[polygon(0, 0, 4, 4)]))
    payload["annotations"][0]["image_id"] = 99
    return payload


def _dangling_category():
    payload = source_with(annotation(1, segmentation=[polygon(0, 0, 4, 4)]))
    payload["annotations"][0]["category_id"] = 99
    return payload


def _invalid_required_field():
    payload = source_with(annotation(1, segmentation=[polygon(0, 0, 4, 4)]))
    payload["annotations"][0]["bbox"] = "wide"
    return payload


def _escaping_path():
    payload = source_with(annotation(1, segmentation=[polygon(0, 0, 4, 4)]))
    payload["images"][0]["file_name"] = "../a.png"
    return payload


@pytest.mark.parametrize(
    "factory",
    [
        _duplicate_image_id,
        _duplicate_category_id,
        _duplicate_annotation_id,
        _missing_image_id,
        _dangling_image,
        _dangling_category,
        _invalid_required_field,
        _escaping_path,
    ],
)
def test_measure_policy_fatal_identity_and_paths(tmp_path, factory):
    images = tmp_path / "images"
    write_png(images / "a.png")
    source = write_json(tmp_path / "ann" / "instances.json", factory())

    strict = read_dataset(images, coco_instances=source)
    measured = read_dataset(
        images, coco_instances=source, annotation_policy="measurement"
    )
    assert not strict.validation.valid
    assert not measured.validation.valid
    assert measured.annotation_issues == ()


def test_measure_policy_rle_declarations(tmp_path):
    from pycocotools import mask as mask_utils

    import numpy as np

    raster = np.zeros((20, 20), dtype=np.uint8)
    raster[0:10, 0:10] = 1
    rle = mask_utils.encode(np.asfortranarray(raster))
    rle["counts"] = rle["counts"].decode("ascii")
    declared = annotation(
        1, segmentation=rle, area=101, bbox=[0.0, 0.0, 10.0, 10.5]
    )

    images, source = build(tmp_path, [declared])
    original = source.read_bytes()

    strict = read_dataset(images, coco_instances=source)
    assert not strict.validation.valid
    assert {i.code for i in strict.validation.issues} >= {
        "rle_area_mismatch",
        "rle_bbox_mismatch",
    }

    bundle = read_dataset(
        images, coco_instances=source, annotation_policy="measurement"
    )
    assert bundle.validation.valid
    assert bundle.annotation_issues == ()
    assert {i.code for i in bundle.validation.by_severity("warning")} == {
        "rle_area_mismatch",
        "rle_bbox_mismatch",
    }
    assert bundle.validation.polygon_diagnostics[0]["rasterized_area"] == 100
    assert bundle.validation.polygon_diagnostics[0]["source_area"] == 101
    assert source.read_bytes() == original
    # The same source under the strict policy keeps the same content identity.
    assert selection_metadata_digest(strict) == selection_metadata_digest(bundle)
    assert data_content_digest(strict) == data_content_digest(bundle)

    # A malformed RLE stays an annotation-local error, not a declaration warning.
    malformed = copy.deepcopy(source_with())
    bad_rle = {"size": [20, 20], "counts": "not-an-rle"}
    malformed["annotations"] = [
        annotation(1, segmentation=bad_rle, area=101, bbox=[0, 0, 10, 10]),
    ]
    bad_source = write_json(tmp_path / "ann" / "bad.json", malformed)
    bad_images = tmp_path / "images"
    bad = read_dataset(
        bad_images, coco_instances=bad_source, annotation_policy="measurement"
    )
    assert bad.validation.valid
    assert {issue.code for issue in bad.annotation_issues} == {"decode_failed"}


def test_measure_policy_rejects_other_sources(tmp_path):
    images = tmp_path / "images"
    write_png(images / "a.png")
    source = write_json(
        tmp_path / "ann" / "instances.json",
        source_with(annotation(1, segmentation=[polygon(0, 0, 4, 4)])),
    )
    with pytest.raises(ValueError):
        read_dataset(
            images,
            coco_instances=source,
            coco_keypoints=source,
            annotation_policy="measurement",
        )
    with pytest.raises(ValueError):
        read_dataset(images, coco_instances=source, annotation_policy="unknown")


def test_missing_segmentation_is_annotation_local(tmp_path):
    box_only = annotation(1, segmentation=None)
    del box_only["segmentation"]
    images, source = build(tmp_path, [box_only])

    # A box-only annotation is legal for the existing consumers.
    assert read_dataset(images, coco_instances=source).validation.valid
    bundle = read_dataset(
        images, coco_instances=source, annotation_policy="measurement"
    )
    assert bundle.validation.valid
    assert [(i.reference, i.code) for i in bundle.annotation_issues] == [
        (1, "missing_segmentation")
    ]


def test_measure_policy_isolates_out_of_bounds_and_invalid_polygons(tmp_path):
    out_of_bounds = annotation(1, segmentation=[polygon(0, 0, 4, 4)])
    outside = annotation(2, segmentation=[[10, 10, 40, 10, 40, 40, 10, 40]])
    images, source = build(tmp_path, [out_of_bounds, outside])

    bundle = read_dataset(
        images, coco_instances=source, annotation_policy="measurement"
    )
    assert bundle.validation.valid
    assert {a["id"] for a in bundle.annotations_for("a.png", "instances")} == {1, 2}
    assert [(issue.reference, issue.code) for issue in bundle.annotation_issues] == [
        (2, "polygon_out_of_bounds")
    ]
    assert bundle.validation.polygon_diagnostics[0]["annotation_id"] == 1

    malformed = annotation(2, segmentation=[["a", "b", "c", "d", "e", "f"]])
    bad_source = write_json(tmp_path / "ann" / "malformed.json", source_with(
        annotation(1, segmentation=[polygon(0, 0, 4, 4)]), malformed
    ))
    bundle = read_dataset(
        images, coco_instances=bad_source, annotation_policy="measurement"
    )
    assert bundle.validation.valid
    assert [(issue.reference, issue.code) for issue in bundle.annotation_issues] == [
        (2, "invalid_polygon")
    ]
