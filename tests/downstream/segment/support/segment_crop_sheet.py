"""Shared helpers extracted from `segment_crop_sheet` tests."""

from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from otuformer.downstream.segment.artifacts import PredictionWriter, open_predictions, validate_artifact_names
from otuformer.downstream.segment.records import ClassSchema, ImagePrediction
from otuformer.downstream.segment.runtime import validate_request
from otuformer.downstream.segment.visualization import render_crops
from tests.downstream.segment.support.segment_artifacts import _object
from tests.downstream.segment.support.segment_cli import _invoke


def _fixture():
    yy, xx = np.indices((8, 9))
    rgb = np.stack([xx * 20, yy * 25, xx + yy], axis=-1).astype(np.uint8)
    masks = []
    for y, x, h, w in [(1, 1, 2, 3), (3, 5, 3, 2), (6, 2, 1, 1)]:
        mask = np.zeros((8, 9), bool)
        mask[y:y+h, x:x+w] = True
        masks.append(mask)
    masks[0][1, 2] = False
    objects = tuple(_object(mask, 1, f"o{i+1}") for i, mask in enumerate(masks))
    labels = np.logical_or.reduce(masks).astype(np.int32)
    return ImagePrediction("group/a.jpg", labels, np.ones((8, 9), bool), objects), rgb

