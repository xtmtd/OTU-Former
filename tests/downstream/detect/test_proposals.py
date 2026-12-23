"""Proposal inventory and eligibility over spatial levels."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch
import torch.nn as nn

from otuformer.downstream.detect.levels import SpatialLevel, pool_detection_level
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


def test_regular_grid_proposal_pyramid_uses_upstream_stride_centres():
    recipe = DetectionRecipe(
        hidden_dim=8, encoder_layers=1, decoder_layers=1, heads=2, ffn_dim=16,
        rpe_hidden_dim=4,
    )
    level = _level(14, 14, view=224, hidden=8)
    transform = nn.ConvTranspose2d(8, 8, 2, stride=2)
    inventory = proposal_inventory(
        (level,), recipe,
        enc_output_proj=[transform],
        proposal_strides=(8.0,),
    )
    assert inventory.identity["proposal_centre_policy"] == "upstream-regular-grid"
    assert inventory.identity["proposal_centres_from_actual_geometry"] is False
    centres = inventory.boxes_cxcywh_pixels[:, :2]
    assert centres.shape == (28 * 28, 2)
    torch.testing.assert_close(centres[0], torch.tensor([4.0, 4.0]))
    torch.testing.assert_close(centres[27], torch.tensor([220.0, 4.0]))
    torch.testing.assert_close(centres[-1], torch.tensor([220.0, 220.0]))


def test_uniform_pooled_and_fractional_coverage_levels_use_actual_geometry():
    recipe = DetectionRecipe(
        hidden_dim=8, encoder_layers=1, decoder_layers=1, heads=2, ffn_dim=16,
        rpe_hidden_dim=4,
    )
    native = _level(14, 14, view=224, hidden=8)
    pooled = pool_detection_level(native, (7, 7))
    assert pooled.pooled is True
    transform = nn.ConvTranspose2d(8, 8, 2, stride=2)
    inventory = proposal_inventory(
        (pooled,), recipe,
        enc_output_proj=[transform],
        proposal_strides=(16.0,),
    )
    assert inventory.identity["proposal_centre_policy"] == "actual-geometry"
    assert inventory.identity["proposal_centres_from_actual_geometry"] is True
    assert inventory.boxes_cxcywh_pixels.shape[0] == 14 * 14
    torch.testing.assert_close(
        inventory.boxes_cxcywh_pixels[0, :2], torch.tensor([16.0, 16.0])
    )
    fractional = replace(native, coverage=torch.full_like(native.coverage, 0.5))
    assert fractional.pooled is False
    fallback = proposal_inventory(
        (fractional,), recipe,
        enc_output_proj=[transform],
        proposal_strides=(8.0,),
    )
    assert fallback.identity["proposal_centre_policy"] == "actual-geometry"
    assert fallback.identity["proposal_centres_from_actual_geometry"] is True
    torch.testing.assert_close(
        fallback.boxes_cxcywh_pixels[0, :2], torch.tensor([8.0, 8.0])
    )
