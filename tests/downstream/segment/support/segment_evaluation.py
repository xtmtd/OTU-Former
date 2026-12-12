"""Shared helpers extracted from `segment_evaluation` tests."""

from __future__ import annotations

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pytest
from otuformer.downstream.segment.artifacts import PredictionWriter, open_predictions
from otuformer.downstream.segment.evaluation import (
    boundary_statistics,
    evaluate_product,
)
from otuformer.downstream.segment.inputs import load_supervision
from otuformer.downstream.segment.records import ClassSchema, ImagePrediction, MaskObject
from tests.downstream.segment.support.fixtures import (
    annotation,
    coco_source,
    image_entry,
    polygon,
    write_csv,
    write_image,
    write_json,
    write_void,
)


SCHEMA = ClassSchema.build(("Head",), (7,))



def _fixture(tmp_path, *, annotation_id=1, size=(8, 8), void=False):
    root = tmp_path / "images"
    write_image(root / "a.png", size=size)
    coco = write_json(
        tmp_path / "coco.json",
        coco_source(
            [image_entry(1, "a.png", *size)],
            [
                annotation(
                    annotation_id,
                    1,
                    7,
                    [polygon(0, 0, 4, 8)],
                    bbox=(0, 0, 4, 8),
                    area=32.0,
                )
            ],
        ),
    )
    rows = [["a.png", "", "complete", "false"]]
    header = ["image", "void_mask", "annotation_status", "confirmed_empty"]
    if void:
        write_void(tmp_path / "void" / "a.png", size[0], size[1], (0, 0, 3, 3))
        rows = [["a.png", "void/a.png", "complete", "false"]]
    else:
        rows = [["a.png", "", "complete", "false"]]
    selection = write_csv(tmp_path / "truth.csv", header, rows)
    return load_supervision(
        selection, coco_instances=coco, image_root=root, categories=("Head",)
    )



def _mask_object(mask: np.ndarray) -> MaskObject:
    from pycocotools import mask as mask_utils

    packed = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rows, cols = np.nonzero(mask)
    return MaskObject(
        object_id="class1-0001",
        class_id=1,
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
        score=1.0,
        score_basis="mean-class-probability",
    )



def _product(tmp_path, labels, support=None, *, schema=SCHEMA, objects=()):
    if not objects and np.any(labels > 0):
        objects = (_mask_object(labels > 0),)
    writer = PredictionWriter(
        tmp_path / "predictions",
        task="semantic",
        schema=schema,
        provenance={"connectivity": 8},
        requested_keys=["a.png"],
    )
    writer.add(
        ImagePrediction(
            image_key="a.png",
            labels=labels,
            support=np.ones_like(labels, dtype=bool) if support is None else support,
            objects=tuple(objects),
        )
    )
    writer.finalize(status="complete")
    return open_predictions(tmp_path / "predictions")

