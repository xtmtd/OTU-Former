"""Shared square inference-size planning contract."""

from __future__ import annotations

import pytest

from otuformer.vision.inference_views import plan_inference_sizes


def test_plan_inference_sizes_base_first_order_and_validation():
    assert plan_inference_sizes(64, (96, 128, 32), patch_size=16) == (
        64,
        96,
        128,
        32,
    )
    assert plan_inference_sizes(64, (), patch_size=16) == (64,)
    assert plan_inference_sizes(64, [32, 128], patch_size=16) == (64, 32, 128)

    for args, kwargs, pattern in (
        ((64, (64,)), {"patch_size": 16}, "duplicate"),
        ((64, (96, 96)), {"patch_size": 16}, "duplicate"),
        ((True, (),), {"patch_size": 16}, "base_size"),
        ((64, (True,)), {"patch_size": 16}, "positive integers"),
        ((64, (0,)), {"patch_size": 16}, "positive integers"),
        ((64, (-16,)), {"patch_size": 16}, "positive integers"),
        ((64, (1.5,)), {"patch_size": 16}, "positive integers"),
        ((64, (40,)), {"patch_size": 16}, "divisible"),
        ((40, (),), {"patch_size": 16}, "divisible"),
        ((64, (96,)), {"patch_size": True}, "patch_size"),
        ((64, (96,)), {"patch_size": 0}, "positive"),
        ((64, "96"), {"patch_size": 16}, "explicit sequence"),
        ((64, (value for value in [96])), {"patch_size": 16}, "explicit sequence"),
    ):
        with pytest.raises(ValueError, match=pattern):
            plan_inference_sizes(*args, **kwargs)


def test_inference_views_and_global_reducer_have_no_task_or_spatial_imports():
    from pathlib import Path

    import otuformer.vision.global_multiscale as global_multiscale
    import otuformer.vision.inference_views as inference_views

    for module in (inference_views, global_multiscale):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "otuformer.downstream" not in source
        assert "vision.spatial" not in source
        assert "spatial_inference" not in source


def test_existing_one_view_fusion_and_task_invalid_scale_policy_unchanged():
    import numpy as np

    from otuformer.downstream.detect.prediction import preflight_tta_scales
    from otuformer.downstream.segment.prediction import fuse_scale_probabilities

    probabilities = np.array([[0.2, 0.7], [0.8, 0.3]])
    support = np.array([True, False])
    fused, fused_support = fuse_scale_probabilities([(probabilities, support)])
    assert np.array_equal(fused_support, support)
    assert np.array_equal(fused[:, support], probabilities[:, support])
    assert np.array_equal(fused[:, ~support], np.zeros_like(fused[:, ~support]))
    assert preflight_tta_scales((), base_wh=(32, 32), patch_hw=(16, 16))[
        "scale_count"
    ] == 1
    with pytest.raises(ValueError, match="native patch"):
        preflight_tta_scales([40], base_wh=(32, 32), patch_hw=(16, 16))
    with pytest.raises(ValueError, match="duplicate"):
        preflight_tta_scales([32], base_wh=(32, 32), patch_hw=(16, 16))
