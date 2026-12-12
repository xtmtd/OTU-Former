"""Shared helpers extracted from `segment_discovery` tests."""

from __future__ import annotations

from __future__ import annotations
import numpy as np
import pytest
import torch
from PIL import Image
import otuformer.downstream.segment.discovery as discovery_module
from otuformer.downstream.segment.discovery import (
    DiscoveryPolicy,
    _iou,
    discover,
    project_proposal,
)
from otuformer.downstream.segment.records import SegmentGrid
from otuformer.vision.geometry import build_eval_view


def _grid(
    descriptors: np.ndarray,
    *,
    size: int = 64,
    coverage: np.ndarray | None = None,
    source_size: tuple[int, int] | None = None,
    patch: int = 16,
) -> SegmentGrid:
    source = source_size or (size, size)
    image = Image.new("RGB", source)
    _, trace = build_eval_view(image, name="whole-specimen-pad", size=size)
    grid_h, grid_w = descriptors.shape[-2:]
    return SegmentGrid(
        image_key="a.png",
        descriptors=torch.as_tensor(descriptors, dtype=torch.float64),
        trace=trace,
        coverage=torch.ones(grid_h, grid_w, dtype=torch.float64)
        if coverage is None
        else torch.as_tensor(coverage, dtype=torch.float64),
        conservative_valid=torch.ones(size, size, dtype=torch.bool),
        identity={"patch_hw": [patch, patch]},
    )



def _clusters(assignments: list[list[tuple[int, int]]], shape=(4, 4)) -> np.ndarray:
    channels = len(assignments)
    descriptors = np.zeros((channels, *shape), dtype=np.float64)
    for cluster, cells in enumerate(assignments):
        for row, column in cells:
            descriptors[cluster, row, column] = 1.0
    return descriptors

