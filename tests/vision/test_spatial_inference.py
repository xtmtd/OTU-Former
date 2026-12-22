"""Shared spatial window planning and cross-scale identity validation."""

from __future__ import annotations

import numpy as np
import pytest

from otuformer.vision.spatial_inference import (
    TOTAL_WINDOW_LIMIT,
    WINDOW_LIMIT,
    plan_windows,
    smallest_tile_within_budget,
    total_windows,
    validate_scale_identity,
)


def test_shared_window_extraction_preserves_semantic_recipe():
    from otuformer.downstream.segment.prediction import (
        fuse_scale_probabilities,
        plan_windows as semantic_plan,
    )

    assert semantic_plan is plan_windows
    assert plan_windows(100, 100, tile_size=32, overlap=0.25) == tuple(
        (left, top, min(left + 32, 100), min(top + 32, 100))
        for top in (0, 24, 48, 68)
        for left in (0, 24, 48, 68)
    )
    # The per-scale and combined limits retain their historical behavior.
    with pytest.raises(ValueError, match="4096"):
        plan_windows(4097 * 16, 16, tile_size=16, overlap=0.0)
    assert total_windows(100, 100, tile_size=32, overlap=0.25, scale_count=2) == 32
    assert TOTAL_WINDOW_LIMIT == 8192 and WINDOW_LIMIT == 4096

    # Shared window extraction never changes the semantic probability recipe.
    probs_a = np.array([[0.2, 0.4], [0.8, 0.6]])
    support_a = np.array([True, False])
    probs_b = np.array([[0.5, 0.1], [0.5, 0.9]])
    support_b = np.array([True, True])
    fused, support = fuse_scale_probabilities(
        [(probs_a, support_a), (probs_b, support_b)]
    )
    expected = np.array([[0.35, 0.1], [0.65, 0.9]])
    assert np.allclose(fused, expected)
    assert support.tolist() == [True, True]


def test_small_tile_budget_preserves_existing_step():
    tile = smallest_tile_within_budget(500, 500, overlap=0.0, scale_count=4, start=10)
    assert tile == 42  # first value 10 + 32*k that fits
    # The helper increments by 32 from the requested start until the limit fits.
    for candidate in range(10, 500 + 1, 32):
        try:
            fits = total_windows(500, 500, tile_size=candidate, overlap=0.0, scale_count=4) <= TOTAL_WINDOW_LIMIT
        except ValueError:
            fits = False
        if fits:
            assert candidate == tile
            break
    else:
        assert tile is None


def test_scale_identity_preserves_resize_allowance_and_rejects_contract_change():
    reference = {
        "checkpoint_sha256": "abc",
        "model_name": "vit",
        "branch": "teacher",
        "norm": "backbone",
        "patch_hw": [16, 16],
        "normalization": {"mean": [1, 2, 3]},
        "input_hw": [224, 224],
        "grid_hw": [14, 14],
        "position": None,
    }
    resized = dict(reference, input_hw=[336, 336], grid_hw=[21, 21], position={"policy": "native"})
    assert validate_scale_identity(reference, resized)
    resized["position"] = {
        "policy": "native",
        "native_input_hw": [224, 224],
        "native_grid_hw": [14, 14],
    }
    assert validate_scale_identity(reference, resized) == []
    changed = dict(reference, checkpoint_sha256="other")
    assert any("checkpoint_sha256" in item for item in validate_scale_identity(reference, changed))
