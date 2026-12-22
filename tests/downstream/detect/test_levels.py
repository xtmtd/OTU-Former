"""Detection level planning and support-weighted adaptive pooling."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from otuformer.downstream.detect.levels import (
    LevelPlan,
    SpatialLevel,
    plan_detection_levels,
    pool_detection_level,
)
from otuformer.vision.geometry import GeometryTrace
from otuformer.vision.spatial_fusion import resolve_spatial_fusion


def _trace(width=5, height=3):
    matrix = np.eye(3, dtype=np.float64)
    return GeometryTrace(
        source_wh=(width, height),
        view_wh=(width, height),
        operations=(),
        source_to_view=matrix,
        view_to_source=matrix,
    )


def _level():
    tensor = torch.arange(1, 16, dtype=torch.float32).reshape(1, 3, 5)
    coverage = torch.zeros(3, 5)
    coverage[0, 0] = 1.0
    coverage[0, 1] = 3.0
    centres = torch.zeros(3, 5, 2)
    extents = torch.zeros(3, 5, 4)
    for row in range(3):
        for col in range(5):
            extents[row, col] = torch.tensor([col, row, col + 1, row + 1.0])
            centres[row, col] = torch.tensor([col + 0.5, row + 0.5])
    return SpatialLevel(
        stage_index=0,
        source="test",
        role="stage-0",
        tensor=tensor,
        coverage=coverage,
        conservative_valid=torch.ones(3, 5, dtype=torch.bool),
        centres_xy=centres,
        bin_extents_xyxy=extents,
        trace=_trace(),
    )


def test_budget_uses_support_weighted_bins():
    level = _level()
    pooled = pool_detection_level(level, (2, 2))
    assert pooled.tensor.shape == (1, 2, 2)
    # Output (0,0): rows 0..1, cols 0..2; support only at (0,0)/(0,1).
    assert float(pooled.tensor[0, 0, 0]) == pytest.approx((1.0 * 1.0 + 2.0 * 3.0) / 4.0)
    assert float(pooled.coverage[0, 0]) == pytest.approx(4.0 / 6.0)
    assert bool(pooled.conservative_valid[0, 0]) is True
    # Outputs without support remain masked/zero and conservatively invalid.
    assert torch.all(pooled.tensor[:, 0, 1] == 0.0)
    assert torch.all(pooled.tensor[:, 1, :] == 0.0)
    assert not bool(pooled.conservative_valid[0, 1])
    assert not bool(pooled.conservative_valid[1].any())
    # Actual adaptive bin (0,0) spans columns 0..2 and rows 0..1.
    assert pooled.bin_extents_xyxy[0, 0].tolist() == pytest.approx([0.0, 0.0, 3.0, 2.0])
    assert pooled.centres_xy[0, 0].tolist() == pytest.approx([1.5, 1.0])
    # Matching grids follow the identity path.
    assert pool_detection_level(level, (3, 5)) is level
    with pytest.raises(ValueError, match="enlarge"):
        pool_detection_level(level, (4, 5))


def test_plan_selected_budget_and_rejections():
    layers = ("blocks.0", "blocks.3", "blocks.7", "blocks.11")
    recipe = resolve_spatial_fusion(
        layers, (2, 2, 2, 2), kind="multi-scale", aggregation="per-layer", width=2
    )
    automatic = plan_detection_levels(
        recipe, (3, 5), policy="selected"
    )
    assert automatic.indices == (0, 1, 2)
    assert automatic.output_grids == ((2, 3), (3, 5), (6, 10))
    assert automatic.executed_prefix == 3
    explicit = plan_detection_levels(
        recipe, (3, 5), policy="selected", indices=(2, 0)
    )
    assert explicit.indices == (2, 0)
    assert explicit.output_grids == ((6, 10), (2, 3))
    assert explicit.executed_prefix == 3
    budget = plan_detection_levels(
        recipe, (3, 5), policy="budget", token_budget=100
    )
    assert budget.indices == (0, 1, 2, 3)
    assert sum(h * w for h, w in budget.output_grids) <= 100
    assert budget == plan_detection_levels(
        recipe, (3, 5), policy="budget", token_budget=100
    )
    with pytest.raises(ValueError, match="smaller"):
        plan_detection_levels(recipe, (3, 5), policy="budget", token_budget=3)
    with pytest.raises(ValueError, match="active only"):
        plan_detection_levels(recipe, (3, 5), policy="all", token_budget=100)
    with pytest.raises(ValueError, match="unique"):
        plan_detection_levels(recipe, (3, 5), policy="selected", indices=(1, 1))
    with pytest.raises(ValueError, match="out of range"):
        plan_detection_levels(recipe, (3, 5), policy="selected", indices=(4,))
    single = resolve_spatial_fusion(
        ("blocks.11",), (2,), kind="single-stage", aggregation=None
    )
    assert plan_detection_levels(
        single, (3, 5), policy="selected"
    ).indices == (0,)
