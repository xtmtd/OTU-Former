"""Shared helpers extracted from `segment_artifacts` tests."""

from __future__ import annotations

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

