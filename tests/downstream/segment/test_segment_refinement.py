"""Guided refinement: hand-computed values, support masking and published effects."""

from __future__ import annotations

import numpy as np
import pytest

from otuformer.downstream.segment.refinement import (
    GUIDED_EPS,
    guided_filter,
    luma,
    refine_probabilities,
    refinement_radius,
)

ROW = np.array([[1.0, 0.0, 0.0]])
VALID = np.ones_like(ROW, dtype=bool)


def test_frame_padding_matches_in_frame_normalization():
    # In-frame samples at the left cell are two, so the value is 5/12; reflect
    # padding would give 5/9 and must not appear.
    value = float(guided_filter(np.ones_like(ROW), ROW, VALID, radius=1)[0, 0])
    assert value == pytest.approx(5 / 12, abs=1e-9)
    assert value != pytest.approx(5 / 9, abs=1e-3)


def test_filter_actually_uses_the_guide():
    # A constant guide zeroes the local-linear slope, so a double box filter that
    # ignores RGB reproduces 0.416667; a real guide must give 0.997511 instead.
    with_guide = float(guided_filter(ROW, ROW, VALID, radius=1)[0, 0])
    without = float(guided_filter(np.ones_like(ROW), ROW, VALID, radius=1)[0, 0])
    assert with_guide == pytest.approx(0.997511, abs=1e-6)
    assert without == pytest.approx(0.416667, abs=1e-6)


def test_support_holes_do_not_leak_into_neighbours():
    support = np.array([[True, True, False, True, True]])
    source = np.array([[1.0, 1.0, 0.0, 1.0, 1.0]])
    guide = np.array([[1.0, 1.0, 1.0, 1.0, 1.0]])
    first = guided_filter(guide, source, support, radius=1)
    source[0, 2] = 1.0  # perturb the hole's value only
    second = guided_filter(guide, source, support, radius=1)
    keep = support[0]
    assert np.allclose(first[0, keep], second[0, keep])


def test_clip_and_renormalize_keep_a_distribution():
    rng = np.random.default_rng(0)
    probabilities = rng.random((3, 24, 24))
    probabilities /= probabilities.sum(axis=0, keepdims=True)
    guide = rng.random((24, 24))
    support = np.ones((24, 24), dtype=bool)
    support[8:12, 8:12] = False
    refined = refine_probabilities(probabilities, guide, support, radius=2)
    assert np.all(refined >= 0.0) and np.all(refined <= 1.0)
    assert np.allclose(refined.sum(axis=0)[support], 1.0)
    assert np.allclose(refined[:, ~support], probabilities[:, ~support])


def test_zero_sum_pixels_keep_unrefined_probabilities():
    # A guide and source that push every channel negative would otherwise create a
    # fabricated uniform vector; the original probabilities must survive instead.
    probabilities = np.array([[[0.7, 0.7]], [[0.3, 0.3]]])
    guide = np.zeros((1, 2))
    support = np.ones((1, 2), dtype=bool)
    refined = refine_probabilities(probabilities, guide, support, radius=1, eps=1.0)
    assert np.allclose(refined[:, 0, :], probabilities[:, 0, :])


def test_luma_and_radius_rules():
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    assert luma(rgb)[0, 0] == pytest.approx(0.299)
    assert GUIDED_EPS == 1e-3
    assert refinement_radius(737, 512) == 9
    assert refinement_radius(8, 8) == 1


def test_refinement_has_no_truth_input(tmp_path):
    # The signature is the contract: prediction cannot see void or truth.
    import inspect

    parameters = set(inspect.signature(refine_probabilities).parameters)
    assert parameters == {"probabilities", "guide", "support", "radius", "eps"}
    assert not any("void" in name or "truth" in name for name in parameters)
