"""Prediction products: lossless ids, support pairs, digests and exports."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from otuformer.downstream.segment.artifacts import (
    PredictionWriter,
    decode_support,
    encode_support,
    open_predictions,
)
from otuformer.downstream.segment.records import (
    ClassSchema,
    ImagePrediction,
    MaskObject,
)
from otuformer.downstream.segment.visualization import (
    render_crops,
    render_masked_image,
    render_overlay,
)

SCHEMA = ClassSchema.build(("Head", "Pronotum"), (7, 9))


def _object(mask: np.ndarray, class_id: int = 1, object_id: str = "o1") -> MaskObject:
    from pycocotools import mask as mask_utils

    packed = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rows, cols = np.nonzero(mask)
    return MaskObject(
        object_id=object_id,
        class_id=class_id,
        mask_rle={
            "size": [int(mask.shape[0]), int(mask.shape[1])],
            "counts": packed["counts"].decode("ascii"),
        },
        bbox_xywh=(
            int(cols.min()),
            int(rows.min()),
            int(cols.max() - cols.min() + 1),
            int(rows.max() - rows.min() + 1),
        ),
        area=int(mask.sum()),
        score=0.9,
        score_basis="mean-class-probability",
    )


def _prediction(labels: np.ndarray, support: np.ndarray | None = None, objects=()) -> ImagePrediction:
    return ImagePrediction(
        image_key="a.png",
        labels=labels,
        support=np.ones_like(labels, dtype=bool) if support is None else support,
        objects=tuple(objects),
    )


def _writer(root: Path, schema=SCHEMA, task="semantic", keys=("a.png",)):
    return PredictionWriter(
        root,
        task=task,
        schema=schema,
        provenance={"feature": {"mode": "checkpoint"}, "connectivity": 8},
        requested_keys=keys,
    )


def test_uint8_and_uint16_ids_round_trip_and_support_pairs(tmp_path):
    pytest.importorskip("pycocotools")
    pytest.importorskip("PIL")
    payload = np.zeros((4, 4), dtype=np.int32)
    payload[1, 1] = 2
    support = np.ones((4, 4), dtype=bool)
    support[0, 0] = False
    writer = _writer(tmp_path / "product")
    writer.add(_prediction(payload, support, [_object(payload == 2, class_id=2)]))
    writer.finalize(status="complete")
    product = open_predictions(tmp_path / "product", expected_task="semantic")
    restored = product.read("a.png")
    assert restored.labels.tolist() == payload.tolist()
    assert restored.support.tolist() == support.tolist()
    assert restored.objects[0].area == 1
    with pytest.raises(ValueError, match="partial prediction support"):
        product.require_full_support("a.png")

    # A 256-class schema can still encode id 255; a 65536-class one id 65535.
    wide = ClassSchema.build(tuple(f"c{index}" for index in range(255)), tuple(range(255)))
    labels = np.zeros((2, 2), dtype=np.int32)
    labels[0, 0] = 255
    writer = _writer(tmp_path / "wide", schema=wide)
    writer.add(_prediction(labels, objects=[_object(labels == 255, class_id=255)]))
    writer.finalize(status="complete")
    assert open_predictions(tmp_path / "wide").read("a.png").labels[0, 0] == 255

    huge = ClassSchema(
        names=tuple(f"c{index}" for index in range(65535)),
        source_ids=tuple(range(65535)),
        encoding="uint16",
    )
    labels = np.zeros((2, 2), dtype=np.int32)
    labels[1, 1] = 65535
    writer = _writer(tmp_path / "huge", schema=huge)
    writer.add(_prediction(labels, objects=[_object(labels == 65535, class_id=65535)]))
    writer.finalize(status="complete")
    assert open_predictions(tmp_path / "huge").read("a.png").labels[1, 1] == 65535


def test_full_canvas_and_rle_support_are_declared_explicitly():
    support = np.ones((5, 6), dtype=bool)
    assert encode_support(support)["kind"] == "full_canvas"
    holey = support.copy()
    holey[2, 2] = False
    encoded = encode_support(holey)
    assert encoded["kind"] == "rle"
    assert np.array_equal(decode_support(encoded), holey)


def test_unsupported_pixels_must_be_storage_fill_zero(tmp_path):
    support = np.ones((3, 3), dtype=bool)
    support[0, 0] = False
    labels = np.zeros((3, 3), dtype=np.int32)
    labels[0, 0] = 1
    with pytest.raises(ValueError, match="storage fill 0"):
        _writer(tmp_path / "bad").add(_prediction(labels, support))


def test_edited_products_fail_their_committed_digest(tmp_path):
    writer = _writer(tmp_path / "product")
    writer.add(_prediction(np.zeros((4, 4), dtype=np.int32)))
    writer.finalize(status="complete")
    product = open_predictions(tmp_path / "product")
    mask = tmp_path / "product" / product.index["a.png"]["mask_path"]
    from PIL import Image

    Image.fromarray(np.ones((4, 4), dtype=np.uint8)).save(mask)
    with pytest.raises(ValueError, match="digest"):
        product.read("a.png")


def test_empty_success_is_a_zero_product_not_a_failure(tmp_path):
    writer = _writer(tmp_path / "product", task="discovery",
                     schema=ClassSchema.build(("foreground",), (1,)))
    writer.add(
        ImagePrediction(
            image_key="a.png",
            labels=np.zeros((4, 5), dtype=np.int32),
            support=np.ones((4, 5), dtype=bool),
        )
    )
    manifest = writer.finalize(status="complete")
    assert manifest["status"] == "complete"
    product = open_predictions(tmp_path / "product", expected_task="discovery")
    assert product.status == "complete"
    assert int(product.read("a.png").labels.sum()) == 0


def test_rgb_exports_agree_with_the_final_masks(tmp_path):
    pytest.importorskip("pycocotools")
    labels = np.zeros((6, 8), dtype=np.int32)
    labels[1:3, 1:4] = 1
    labels[3:5, 5:7] = 2
    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    rgb[..., 0] = 10
    rgb[..., 1] = 20
    rgb[..., 2] = 30
    objects = [_object(labels == 1, 1, "o1"), _object(labels == 2, 2, "o2")]
    prediction = _prediction(labels, objects=objects)

    render_crops(tmp_path / "crops", prediction, rgb, key_id="k")
    render_masked_image(tmp_path / "masked.png", prediction, rgb)
    render_overlay(tmp_path / "overlay.png", prediction, rgb)
    from PIL import Image

    crop = np.asarray(Image.open(tmp_path / "crops" / "k-o1.png"))
    assert crop.shape[:2] == (2, 3)
    assert np.array_equal(crop[..., 3], np.full((2, 3), 255, dtype=np.uint8))
    masked = np.asarray(Image.open(tmp_path / "masked.png"))
    assert masked.shape == (6, 8, 3)
    np.testing.assert_array_equal(masked[labels == 0], rgb[labels == 0])
    assert np.all(masked[labels > 0] == 0)
    overlay = Image.open(tmp_path / "overlay.png")
    assert overlay.size == (8, 6)

    # The writer only exports when asked, and only with original pixels.
    writer = _writer(tmp_path / "product")
    writer.add(prediction)
    writer.finalize(status="complete")
    assert not (tmp_path / "product" / "exports").exists()
    writer = _writer(tmp_path / "needs_rgb", keys=("a.png",))
    with pytest.raises(ValueError, match="original image pixels"):
        from otuformer.downstream.segment.artifacts import write_prediction

        write_prediction(
            tmp_path / "needs_rgb",
            prediction,
            schema=SCHEMA,
            rgb=None,
            save_overlay="color",
        )
