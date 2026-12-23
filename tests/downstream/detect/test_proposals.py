"""Proposal inventory and eligibility over spatial levels."""

from __future__ import annotations

import numpy as np
import torch

from otuformer.downstream.detect.levels import SpatialLevel
from otuformer.downstream.detect.model import DetectionRecipe
from otuformer.downstream.detect.proposals import proposal_inventory
from otuformer.vision.geometry import GeometryTrace


def _trace(width=64, height=64):
    matrix = np.eye(3, dtype=np.float64)
    return GeometryTrace(
        source_wh=(width, height),
        view_wh=(width, height),
        operations=(),
        source_to_view=matrix,
        view_to_source=matrix,
    )


def _level(height=4, width=4, view=224, hidden=8):
    tensor = torch.zeros(hidden, height, width)
    xs = (torch.arange(width) + 0.5) * (view / width)
    ys = (torch.arange(height) + 0.5) * (view / height)
    centres = torch.stack(
        (xs[None, :].expand(height, width), ys[:, None].expand(height, width)),
        dim=-1,
    )
    x_edges = torch.arange(width + 1) * (view / width)
    y_edges = torch.arange(height + 1) * (view / height)
    extents = torch.stack(
        (
            x_edges[:-1][None, :].expand(height, width),
            y_edges[:-1][:, None].expand(height, width),
            x_edges[1:][None, :].expand(height, width),
            y_edges[1:][:, None].expand(height, width),
        ),
        dim=-1,
    )
    return SpatialLevel(
        stage_index=0,
        source="test",
        role="stage-0",
        tensor=tensor,
        coverage=torch.ones(height, width),
        conservative_valid=torch.ones(height, width, dtype=torch.bool),
        centres_xy=centres,
        bin_extents_xyxy=extents,
        trace=_trace(view, view),
    )


def test_proposal_inventory_strict_eligibility_and_offsets():
    recipe = DetectionRecipe(
        hidden_dim=8,
        encoder_layers=1,
        decoder_layers=1,
        heads=2,
        ffn_dim=16,
        rpe_hidden_dim=4,
    )
    level = _level(4, 4, view=224, hidden=8)
    inventory = proposal_inventory((level,), recipe)
    assert inventory.memory.shape[1] == 8
    assert inventory.boxes_cxcywh_pixels.shape[1] == 4
    assert inventory.eligible.dtype == torch.bool
    assert len(inventory.source_offsets) == 5
    assert inventory.source_offsets[0] == 0
    assert inventory.source_offsets[-1] == inventory.memory.shape[0]
    assert bool(inventory.eligible.any())
    # The largest pyramid keeps its 1%-99% box rules strict.
    assert not bool(inventory.eligible.all())
    assert torch.isfinite(inventory.memory).all()
    # Multi-level uses one source per level, ordered fine-to-coarse.
    second = _level(2, 2, view=224, hidden=8)
    multi = proposal_inventory((level, second), recipe)
    assert len(multi.source_offsets) == 3
    assert multi.source_offsets[-1] == multi.memory.shape[0]
    assert multi.identity["sources"][0]["count"] >= multi.identity["sources"][1]["count"]
