import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest

from otuformer.data import coco_export
from otuformer.data.coco_export import (
    CocoExportError,
    build_coco_document,
    encode_polygon_mask,
    encode_rle_mask,
    write_coco_document,
)
from otuformer.data.masks import decode_instance_mask


def _mask_and_rle():
    mask = np.zeros((7, 9), dtype=bool)
    mask[1:4, 2:7] = True
    return mask, encode_rle_mask(mask)


def _parts():
    _, rle = _mask_and_rle()
    return {
        "images": [{"id": 1, "file_name": "a.png", "width": 9, "height": 7}],
        "categories": [{"id": 1, "name": "thing", "extension": "kept"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "segmentation": rle,
                "bbox": [2, 1, 5, 3],
                "area": 15,
                "iscrowd": 0,
                "score": 0.75,
                "score_basis": "test",
                "candidate_id": "candidate-0001",
            }
        ],
        "info": {"source": "test", "nested": {"b": 2, "a": 1}},
    }


def _build(parts=None):
    payload = _parts() if parts is None else parts
    return build_coco_document(
        images=payload["images"],
        categories=payload["categories"],
        annotations=payload["annotations"],
        info=payload["info"],
    )


def test_coco_document_round_trips_rle_without_polygons():
    mask = np.zeros((7, 9), dtype=bool)
    mask[1:4, 2:7] = True
    rle = encode_rle_mask(mask)
    doc = build_coco_document(
        images=[{"id": 1, "file_name": "a.png", "width": 9, "height": 7}],
        categories=[{"id": 1, "name": "thing"}],
        annotations=[
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "segmentation": rle,
                "bbox": [2, 1, 5, 3],
                "area": 15,
                "iscrowd": 0,
                "score": 0.75,
                "score_basis": "test",
            }
        ],
        info={"source": "test"},
    )
    assert doc["annotations"][0]["segmentation"] == rle
    assert doc["annotations"][0]["segmentation"]["counts"] != [
        0
    ]  # compressed string, not an uncompressed list
    assert np.array_equal(
        decode_instance_mask(doc["annotations"][0], 9, 7).astype(bool), mask
    )


def test_build_preserves_extension_fields_and_input_order():
    doc = _build()
    assert doc["info"] == {"source": "test", "nested": {"b": 2, "a": 1}}
    assert doc["categories"][0]["extension"] == "kept"
    assert doc["annotations"][0]["score_basis"] == "test"
    assert doc["annotations"][0]["candidate_id"] == "candidate-0001"
    assert list(doc) == ["info", "images", "annotations", "categories"]


def test_write_is_deterministic_and_returns_metadata(tmp_path):
    doc = _build()
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first_meta = write_coco_document(first, doc)
    second_meta = write_coco_document(second, doc)
    payload = first.read_bytes()
    assert payload == second.read_bytes()
    assert payload.endswith(b"\n")
    assert first_meta["sha256"] == hashlib.sha256(payload).hexdigest()
    assert first_meta["sha256"] == second_meta["sha256"]
    assert first_meta["annotation_count"] == 1
    assert first_meta["category_count"] == 1
    assert first_meta["image_count"] == 1
    decoded = json.loads(payload.decode("utf-8"))
    assert decoded == doc
    assert "polygon" not in decoded["annotations"][0]["segmentation"]


def test_write_failure_leaves_no_target_or_temporary_file(tmp_path, monkeypatch):
    target = tmp_path / "instances.json"
    doc = _build()

    def fail_replace(source, destination):
        raise OSError("replace failed")

    monkeypatch.setattr(coco_export.os, "replace", fail_replace)
    with pytest.raises(OSError):
        write_coco_document(target, doc)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_write_failure_preserves_existing_target(tmp_path, monkeypatch):
    target = tmp_path / "instances.json"
    original = b"old"
    target.write_bytes(original)
    doc = _build()
    monkeypatch.setattr(
        coco_export.os, "replace", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("boom"))
    )
    with pytest.raises(OSError):
        write_coco_document(target, doc)
    assert target.read_bytes() == original
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize(
    ("field", "code"),
    [
        ("duplicate_image_id", "duplicate_image_id"),
        ("duplicate_category_id", "duplicate_category_id"),
        ("duplicate_annotation_id", "duplicate_annotation_id"),
        ("unknown_image_id", "unknown_image_id"),
        ("unknown_category_id", "unknown_category_id"),
    ],
)
def test_build_rejects_duplicate_and_unknown_ids(field, code):
    parts = _parts()
    if field == "duplicate_image_id":
        parts["images"].append(deepcopy(parts["images"][0]))
    elif field == "duplicate_category_id":
        parts["categories"].append(deepcopy(parts["categories"][0]))
    elif field == "duplicate_annotation_id":
        parts["annotations"].append(deepcopy(parts["annotations"][0]))
    elif field == "unknown_image_id":
        parts["annotations"][0]["image_id"] = 99
    elif field == "unknown_category_id":
        parts["annotations"][0]["category_id"] = 99
    with pytest.raises(CocoExportError) as exc:
        _build(parts)
    assert exc.value.code == code


def test_build_rejects_invalid_rle_dimensions_and_accepts_valid_polygon():
    parts = _parts()
    parts["annotations"][0]["segmentation"]["size"] = [7, 8]
    with pytest.raises(CocoExportError) as exc:
        _build(parts)
    assert exc.value.code == "invalid_rle_dimensions"

    parts = _parts()
    parts["annotations"][0]["segmentation"] = [[2, 1, 2, 1, 7, 1, 7, 4, 2, 4]]
    doc = _build(parts)
    assert np.array_equal(
        decode_instance_mask(doc["annotations"][0], 9, 7).astype(bool),
        _mask_and_rle()[0],
    )


def test_encode_polygon_mask_round_trips_concave_and_disconnected_masks():
    mask = np.zeros((10, 12), dtype=bool)
    mask[1:4, 1:5] = True
    mask[3, 3] = False
    mask[7:9, 8:11] = True
    polygons, filled_pixels = encode_polygon_mask(mask)
    assert polygons
    assert filled_pixels == 0
    assert all(len(part) >= 8 and len(part) % 2 == 0 for part in polygons)
    assert np.array_equal(
        decode_instance_mask({"segmentation": polygons}, 12, 10).astype(bool), mask
    )
    # Build a document using the full mask's pixel bbox/area.
    full_mask = np.zeros((10, 12), dtype=bool)
    full_mask[1:4, 1:5] = True
    full_mask[3, 3] = False
    full_mask[7:9, 8:11] = True
    full_polygons, full_filled = encode_polygon_mask(full_mask)
    assert full_filled == 0
    annotation = {
        "segmentation": full_polygons,
        "bbox": [1, 1, 10, 8],
        "area": int(full_mask.sum()),
    }
    assert (polygons, filled_pixels) == encode_polygon_mask(mask)
    built = build_coco_document(
        images=[{"id": 1, "file_name": "a.png", "width": 12, "height": 10}],
        categories=[{"id": 1, "name": "thing"}],
        annotations=[
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                **annotation,
                "iscrowd": 0,
            }
        ],
        info={"source": "polygon-test"},
    )
    decoded = decode_instance_mask(built["annotations"][0], 12, 10).astype(bool)
    assert np.array_equal(decoded, mask)
    # Adjust bbox/area to the full mask for a valid document assertion.
    assert built["annotations"][0]["segmentation"] == polygons


def test_encode_polygon_mask_fills_holes_and_rejects_empty_or_nonbinary():
    with pytest.raises(CocoExportError) as exc:
        encode_polygon_mask(np.zeros((4, 5), dtype=bool))
    assert exc.value.code == "empty_mask"

    mask = np.zeros((5, 5), dtype=bool)
    mask[1:4, 1:4] = True
    mask[2, 2] = False
    expected = mask.copy()
    expected[2, 2] = True
    polygons, filled_pixels = encode_polygon_mask(mask)
    assert filled_pixels == 1
    assert np.array_equal(
        decode_instance_mask({"segmentation": polygons}, 5, 5).astype(bool),
        expected,
    )
    assert polygons == [[1, 1, 4, 1, 4, 4, 1, 4]]

    with pytest.raises(CocoExportError) as exc:
        encode_polygon_mask(np.array([[0, 2]], dtype=np.uint8))
    assert exc.value.code == "non_binary_mask"


def test_build_rejects_malformed_polygon_parts():
    for segmentation in (
        [],
        [[0, 0, 1, 0]],
        [[0, 0, 1, 0, 1, "1"]],
        [[0, 0, 1, 0, 1, float("nan")]],
        [[0, 0, 1, 0, 1, 8]],
    ):
        parts = _parts()
        parts["annotations"][0]["segmentation"] = segmentation
        with pytest.raises(CocoExportError) as exc:
            _build(parts)
        assert exc.value.code == "invalid_polygon"


def test_build_rejects_uncompressed_rle_counts_and_corrupt_counts():
    parts = _parts()
    counts = parts["annotations"][0]["segmentation"]["counts"]
    parts["annotations"][0]["segmentation"]["counts"] = list(counts)
    with pytest.raises(CocoExportError) as exc:
        _build(parts)
    assert exc.value.code == "invalid_rle_counts"

    parts = _parts()
    parts["annotations"][0]["segmentation"]["counts"] = "@@"
    with pytest.raises(CocoExportError) as exc:
        _build(parts)
    assert exc.value.code == "invalid_rle"


@pytest.mark.parametrize("counts", ["1", "0", "n1", "o", "n2", "~0"])
def test_build_rejects_malformed_or_wrong_coverage_compact_rle(counts):
    parts = _parts()
    parts["annotations"][0]["segmentation"]["counts"] = counts
    with pytest.raises(CocoExportError) as exc:
        _build(parts)
    assert exc.value.code == "invalid_rle"


def test_build_accepts_valid_compact_rle_with_large_runs():
    mask = np.zeros((20, 30), dtype=bool)
    mask[2:6, 3:25] = True
    mask[12:18, 1:4] = True
    parts = _parts()
    parts["images"][0].update(width=30, height=20)
    parts["annotations"][0]["segmentation"] = encode_rle_mask(mask)
    parts["annotations"][0]["bbox"] = [1, 2, 24, 16]
    parts["annotations"][0]["area"] = int(mask.sum())
    doc = _build(parts)
    assert np.array_equal(
        decode_instance_mask(doc["annotations"][0], 30, 20).astype(bool), mask
    )


def test_write_rejects_malformed_rle_without_target_or_temp(tmp_path):
    target = tmp_path / "instances.json"
    doc = _build()
    doc["annotations"][0]["segmentation"]["counts"] = "1"
    with pytest.raises(CocoExportError) as exc:
        write_coco_document(target, doc)
    assert exc.value.code == "invalid_rle"
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "mask",
    [
        np.array([[0, 2]], dtype=np.uint8),
        np.array([[0.0, 1.0]], dtype=np.float32),
        np.array([0, 1], dtype=np.uint8),
    ],
)
def test_encode_rle_rejects_non_binary_or_non_2d_masks(mask):
    with pytest.raises(CocoExportError) as exc:
        encode_rle_mask(mask)
    assert exc.value.code in {"non_binary_mask", "mask_ndim"}


@pytest.mark.parametrize(
    "bbox",
    [
        [-1, 1, 5, 3],
        [2.0, 1, 5, 3],
        [2.5, 1, 5, 3],
        [2, 1, 5],
        [2, 1, 5, "3"],
    ],
)
def test_build_rejects_negative_or_non_integer_bbox(bbox):
    parts = _parts()
    parts["annotations"][0]["bbox"] = bbox
    with pytest.raises(CocoExportError) as exc:
        _build(parts)
    assert exc.value.code == "invalid_bbox"


def test_build_rejects_mismatched_bbox_and_area():
    parts = _parts()
    parts["annotations"][0]["bbox"] = [2, 1, 5, 2]
    with pytest.raises(CocoExportError) as exc:
        _build(parts)
    assert exc.value.code == "mismatched_bbox"

    parts = _parts()
    parts["annotations"][0]["area"] = 14
    with pytest.raises(CocoExportError) as exc:
        _build(parts)
    assert exc.value.code == "mismatched_area"


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.01, 1.01, "0.5", True])
def test_build_rejects_non_finite_out_of_range_or_non_numeric_score(score):
    parts = _parts()
    parts["annotations"][0]["score"] = score
    with pytest.raises(CocoExportError) as exc:
        _build(parts)
    assert exc.value.code == "invalid_score"


def test_build_rejects_invalid_iscrowd_and_accepts_empty_mask():
    parts = _parts()
    parts["annotations"][0]["iscrowd"] = True
    with pytest.raises(CocoExportError) as exc:
        _build(parts)
    assert exc.value.code == "invalid_iscrowd"

    empty = np.zeros((7, 9), dtype=bool)
    parts = _parts()
    parts["annotations"][0]["segmentation"] = encode_rle_mask(empty)
    parts["annotations"][0]["bbox"] = [0, 0, 0, 0]
    parts["annotations"][0]["area"] = 0
    doc = _build(parts)
    assert doc["annotations"][0]["area"] == 0


def test_write_validates_document_before_creating_target(tmp_path):
    target = tmp_path / "instances.json"
    doc = _build()
    doc["annotations"][0]["area"] = 99
    with pytest.raises(CocoExportError):
        write_coco_document(target, doc)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []
