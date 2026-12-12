"""Coverage-weighted reconstruction: geometry, support and gradients."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from otuformer.downstream.segment.reconstruction import (
    reconstruct,
    reconstruct_source,
)
from otuformer.vision.geometry import (
    GeometryOp,
    apply_geometry,
    build_eval_view,
    patch_support,
    pixel_support,
)


def _zero_grid(grid: int, channels: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.zeros(channels, grid, grid), torch.ones(grid, grid)


def test_documented_whole_specimen_geometry_counts():
    image = Image.new("RGB", (224, 140))
    _, trace = build_eval_view(image, name="whole-specimen-pad", size=224)
    coverage, valid = pixel_support(trace)
    assert trace.source_wh == (224, 140)
    assert trace.view_wh == (224, 224)
    assert valid.shape == (224, 224)  # view-space conservative validity
    assert 224 * 140 == 31360  # source pixel centres queried below
    assert int(valid.sum()) == 30464
    patch_coverage, patch_valid = patch_support(
        trace, pixel_sampling_valid=valid, grid_hw=(14, 14), patch_hw=(16, 16)
    )
    assert int((patch_coverage == 1).sum()) == 112
    assert int(((patch_coverage > 0) & (patch_coverage < 1)).sum()) == 28

    values, grid_coverage = _zero_grid(14)
    result = reconstruct_source(
        values,
        grid_coverage,
        trace,
        patch_hw=(16, 16),
    )
    assert result.support.shape == (140, 224)
    # Every source centre is reconstructed with a strictly positive denominator,
    # including the content rows touching the padding.
    assert bool(result.support.all())
    assert bool((result.weight > 0).all())
    assert torch.equal(result.values, torch.zeros_like(result.values))


def test_pure_padding_patch_logits_contribute_no_gradient():
    image = Image.new("RGB", (224, 32))
    _, trace = build_eval_view(image, name="whole-specimen-pad", size=224)
    _coverage, valid = pixel_support(trace)
    grid_coverage = torch.as_tensor(
        patch_support(
            trace,
            pixel_sampling_valid=valid,
            grid_hw=(14, 14),
            patch_hw=(16, 16),
        )[0],
        dtype=torch.float64,
    )
    values = torch.zeros(2, 14, 14, dtype=torch.float64, requires_grad=True)
    result = reconstruct_source(values, grid_coverage, trace, patch_hw=(16, 16))
    result.values.sum().backward()
    gradient = values.grad
    assert gradient is not None
    padding = grid_coverage == 0
    assert padding.any() and (~padding).any()
    assert torch.equal(gradient[:, padding], torch.zeros_like(gradient[:, padding]))
    assert bool((gradient[:, ~padding].abs() > 0).any())


def test_same_shape_grids_use_their_own_view_patch_geometry():
    grid = 28
    ramp = torch.arange(grid * grid, dtype=torch.float64).reshape(1, grid, grid)
    coverage = torch.ones(grid, grid, dtype=torch.float64)
    query = torch.tensor([[[8.0, 8.0]]], dtype=torch.float64)

    small_patch = reconstruct(
        ramp, coverage, query, view_hw=(224, 224), patch_hw=(8, 8)
    )
    large_patch = reconstruct(
        ramp, coverage, query, view_hw=(448, 448), patch_hw=(16, 16)
    )
    assert small_patch.support.item()
    assert large_patch.support.item()
    assert small_patch.values.item() == pytest.approx((0 + 1 + 28 + 29) / 4)
    assert large_patch.values.item() == pytest.approx(0.0)

    with pytest.raises(ValueError, match="not grid"):
        reconstruct(ramp, coverage, query, view_hw=(224, 224), patch_hw=(16, 16))


def test_zero_denominator_is_never_evaluated_and_tiny_weight_counts():
    values = torch.full((2, 3, 3), 5.0, dtype=torch.float64)
    query = torch.tensor([[[4.0, 4.0]]], dtype=torch.float64)
    empty = reconstruct(
        values, torch.zeros(3, 3), query, view_hw=(48, 48), patch_hw=(16, 16)
    )
    assert not empty.support.item()
    assert empty.weight.item() == 0.0
    assert torch.equal(empty.values, torch.zeros_like(empty.values))
    assert not torch.isnan(empty.values).any()

    tiny = reconstruct(
        values,
        torch.full((3, 3), 1e-12, dtype=torch.float64),
        query,
        view_hw=(48, 48),
        patch_hw=(16, 16),
    )
    assert tiny.support.item()
    assert tiny.values[:, 0, 0].tolist() == pytest.approx([5.0, 5.0])


def test_nonfinite_contributing_values_are_errors_but_zero_weight_is_ignored():
    values = torch.zeros(1, 3, 3, dtype=torch.float64)
    query = torch.tensor([[[4.0, 4.0]]], dtype=torch.float64)
    values[0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        reconstruct(
            values,
            torch.ones(3, 3),
            query,
            view_hw=(48, 48),
            patch_hw=(16, 16),
        )
    # The same non-finite cell with zero coverage contributes nothing.
    coverage = torch.ones(3, 3)
    coverage[0, 0] = 0.0
    coverage[0, 1] = 0.0
    coverage[1, 0] = 0.0
    coverage[1, 1] = 0.0
    result = reconstruct(
        values, coverage, query, view_hw=(48, 48), patch_hw=(16, 16)
    )
    assert not result.support.item()


def test_source_domain_gating_precedes_the_patch_lattice():
    image = Image.new("RGB", (8, 8), (10, 20, 30))
    ops = [
        GeometryOp("crop", {"left": 4, "top": 0, "width": 4, "height": 8}),
        GeometryOp("hflip", {"from_wh": [4, 8]}),
        GeometryOp(
            "pad",
            {
                "from_wh": [4, 8],
                "canvas_wh": [8, 8],
                "offset": [0, 0],
                "fill": [0, 0, 0],
            },
        ),
    ]
    _, trace = apply_geometry(image, ops, track=True)
    assert trace is not None
    values = torch.arange(8, dtype=torch.float64).reshape(1, 1, 8)
    coverage = torch.ones(1, 8, dtype=torch.float64)
    result = reconstruct_source(values, coverage, trace, patch_hw=(8, 1))
    supported_columns = result.support.any(dim=0)
    # Retained content is the cropped right half; the discarded left half maps
    # into the same canvas through the flip but is not retained.
    assert supported_columns.tolist() == [False] * 4 + [True] * 4
    assert torch.equal(
        result.values[:, :, :4],
        torch.zeros_like(result.values[:, :, :4]),
    )
