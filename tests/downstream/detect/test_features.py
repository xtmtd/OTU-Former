"""Detection feature adapter: shared fusion levels and budget pooling."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from otuformer.downstream.detect.features import prepare_detection_features
from otuformer.downstream.detect.levels import plan_detection_levels
from otuformer.vision.geometry import GeometryTrace
from otuformer.vision.spatial_fusion import SpatialFusion, resolve_spatial_fusion
from otuformer.vision.spatial_source import SpatialGrid


class _FakeSource:
    layers = ("blocks.0", "blocks.2")
    online = False

    def iter_grids(self, rows, *, feature_source, batch_size, num_workers):
        trace = GeometryTrace(
            source_wh=(4, 4),
            view_wh=(4, 4),
            operations=(),
            source_to_view=np.eye(3),
            view_to_source=np.eye(3),
        )
        for row in rows:
            layer_a = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2)
            layer_b = torch.arange(8, 16, dtype=torch.float32).reshape(2, 2, 2)
            yield SpatialGrid(
                image_key=row.image_key,
                descriptors=layer_a,
                trace=trace,
                coverage=torch.ones(2, 2),
                conservative_valid=torch.ones(2, 2, dtype=torch.bool),
                identity={},
                layer_descriptors=(layer_a, layer_b),
            )


def _recipe():
    return resolve_spatial_fusion(
        ("blocks.0", "blocks.2"),
        (2, 2),
        kind="same-grid",
        aggregation=None,
        width=2,
    )


def test_prepare_features_returns_selected_levels_and_prefix_ownership():
    recipe = _recipe()
    plan = plan_detection_levels(recipe, (2, 2), policy="all")
    row = SimpleNamespace(image_key="a.png")
    levels = prepare_detection_features(
        _FakeSource(), (row,), recipe=recipe, plan=plan, requires_grad=True
    )
    assert len(levels) == 1 and len(levels[0]) == 2
    assert [level.stage_index for level in levels[0]] == [0, 1]
    assert all(level.tensor.shape == (2, 2, 2) for level in levels[0])
    assert levels[0][0].trace.view_wh == (4, 4)
    assert levels[0][1].tensor.requires_grad is True

    prefix_plan = plan_detection_levels(
        recipe, (2, 2), policy="selected", indices=(0,)
    )
    prefix_levels = prepare_detection_features(
        _FakeSource(), (row,), recipe=recipe, plan=prefix_plan, requires_grad=False
    )
    assert [level.stage_index for level in prefix_levels[0]] == [0]
    assert prefix_levels[0][0].tensor.shape == (2, 2, 2)


def test_prepare_features_applies_budget_pooling():
    recipe = _recipe()
    plan = plan_detection_levels(
        recipe, (2, 2), policy="budget", token_budget=3
    )
    assert plan.output_grids == ((1, 1), (1, 2))
    levels = prepare_detection_features(
        _FakeSource(),
        (SimpleNamespace(image_key="a.png"),),
        recipe=recipe,
        plan=plan,
        requires_grad=False,
        fusion=SpatialFusion(recipe, executed_prefix=plan.executed_prefix),
    )
    assert [tuple(level.tensor.shape[-2:]) for level in levels[0]] == [(1, 1), (1, 2)]
