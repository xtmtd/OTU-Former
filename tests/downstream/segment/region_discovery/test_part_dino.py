"""Project-owned RAMP, watershed, absorption, cap and region pooling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from otuformer.downstream.segment.region_discovery.geometry import FeatureBand
from otuformer.downstream.segment.region_discovery.part_dino import (
    RegionParams,
    RegionPool,
    _seed_pixels,
    _watershed_from_markers,
    absorb_small_regions,
    accumulate_region_features,
    cap_atomic_regions,
    pool_region_features,
    ramp_contrast,
    segment_regions,
    watershed_regions,
)


def _band(features: np.ndarray, valid: np.ndarray | None = None) -> FeatureBand:
    values = np.asarray(features, dtype=np.float32)
    height, width, _channels = values.shape
    mask = (
        np.ones((height, width), dtype=bool)
        if valid is None
        else np.asarray(valid, dtype=bool)
    )
    return FeatureBand(y0=0, y1=height, values=values, valid=mask)


def _factory(features: np.ndarray, calls: list[int] | None = None):
    values = np.asarray(features, dtype=np.float32)

    def make():
        if calls is not None:
            calls.append(1)
        return [_band(values)]

    return make


def test_ramp_contrast_matches_9x13_contract_fixture():
    payload = json.loads(
        Path("tests/fixtures/region_part_dino_ramp_9x13.json").read_text(
            encoding="utf-8"
        )
    )
    gray = np.asarray(payload["gray"], dtype=np.float64)
    expected = np.asarray(payload["expected"], dtype=np.float64)
    assert gray.shape == (9, 13)
    assert expected.shape == (9, 13)
    assert payload["width"] == 5
    actual = ramp_contrast(gray, 5)
    assert np.allclose(actual, expected, rtol=0.0, atol=1e-12)
    assert np.isfinite(actual).all() and actual.min() >= 0.0
    assert ramp_contrast(gray, 5).shape == gray.shape

    step = np.tile(np.linspace(0.0, 1.0, 13), (9, 1))
    contrast = ramp_contrast(step, 5)
    assert contrast.shape == step.shape
    assert contrast.max() > contrast.min()
    with pytest.raises(ValueError):
        ramp_contrast(np.zeros((2, 2)), 0)
    with pytest.raises(ValueError):
        ramp_contrast(np.zeros((2, 2, 2)), 5)


def test_seed_selection_is_deterministic_separated_foreground_and_border():
    edge = np.full((7, 9), 5.0)
    edge[3, 3] = 0.0
    edge[3, 5] = 0.0
    foreground = np.ones((7, 9), dtype=bool)
    foreground[0, 8] = False
    near = _seed_pixels(edge, foreground, 2)
    assert near.tolist() == [[3, 3], [3, 5]]
    assert np.array_equal(near, _seed_pixels(edge, foreground, 2))
    far = _seed_pixels(edge, foreground, 3)
    assert far.tolist() == [[3, 3]]
    assert all(foreground[row, col] for row, col in far)

    border = np.ones((7, 9), dtype=np.float64)
    border[0, 4] = 0.0
    border[4, 4] = 0.0
    seeded = _seed_pixels(border, np.ones((7, 9), dtype=bool), 2)
    assert seeded.tolist() == [[4, 4]]
    with pytest.raises(ValueError):
        _seed_pixels(edge, np.zeros_like(foreground), 2)


def test_two_flat_minimum_basins_each_receive_a_seed():
    edge = np.ones((9, 13), dtype=np.float64)
    edge[3:5, 2:4] = 0.0
    edge[3:5, 9:11] = 0.0
    foreground = np.ones((9, 13), dtype=bool)
    seeds = _seed_pixels(edge, foreground, 2)
    assert seeds.tolist() == [[3, 2], [3, 9]]
    labels = watershed_regions(edge, foreground, seed_distance=2)
    assert len([value for value in np.unique(labels) if value > 0]) == 2


def test_watershed_fallback_and_disconnected_components_are_seeded():
    plateau = np.ones((4, 4), dtype=np.float64)
    foreground = np.ones((4, 4), dtype=bool)
    labels = watershed_regions(plateau, foreground, seed_distance=2)
    assert set(np.unique(labels).tolist()) == {1}
    assert np.all(labels[foreground] == 1)

    disconnected = np.zeros((5, 7), dtype=bool)
    disconnected[1:3, 1:3] = True
    disconnected[2:4, 4:6] = True
    labels = watershed_regions(np.ones((5, 7)), disconnected, seed_distance=2)
    assert np.all(labels[~disconnected] == 0)
    first = set(np.unique(labels[1:3, 1:3]).tolist())
    second = set(np.unique(labels[2:4, 4:6]).tolist())
    assert first == {1} and second == {2}
    with pytest.raises(ValueError):
        watershed_regions(np.ones((2, 2)), np.zeros((2, 2), dtype=bool), seed_distance=2)


def test_plateau_watershed_pins_entry_time_fifo_basins_and_border_exclusion():
    edge = np.ones((5, 37), dtype=np.float64)
    edge[2, 5] = 0.0
    edge[2, 33] = 0.0
    foreground = np.zeros((5, 37), dtype=bool)
    foreground[2, 2:35] = True
    labels = watershed_regions(edge, foreground, seed_distance=2)
    ids = [int(value) for value in np.unique(labels) if value > 0]
    assert ids == [1, 2]
    assert [int((labels == value).sum()) for value in ids] == [18, 15]
    assert np.array_equal(labels, watershed_regions(edge, foreground, seed_distance=2))


def test_ridge_crossing_carries_monotone_flood_level_from_same_markers():
    edge = np.array(
        [[0, 2, 0, 3, 3], [0, 3, 2, 3, 0], [0, 2, 0, 1, 3]], dtype=np.float64
    )
    foreground = np.ones_like(edge, dtype=bool)
    markers = np.argwhere(
        np.array(
            [[0, 0, 1, 0, 0], [0, 0, 0, 0, 2], [0, 0, 3, 0, 0]], dtype=np.int32
        )
        > 0
    )
    labels = _watershed_from_markers(edge, foreground, markers)
    expected = np.array(
        [[1, 1, 1, 1, 2], [1, 1, 1, 2, 2], [3, 3, 3, 3, 2]], dtype=np.int32
    )
    assert np.array_equal(labels, expected)


def test_absorption_normalizes_pixels_before_comparing_region_means():
    # Raw pixel vectors A=[10,0], B=[1,0], C=[8,6] normalize to
    # A=[1,0], B=[1,0], C=[0.8,0.6]; A must choose B, whereas raw means would
    # choose C (distance 6.325 < 9).
    raw = {"A": np.array([10.0, 0.0]), "B": np.array([1.0, 0.0]), "C": np.array([8.0, 6.0])}
    normalized = {key: value / np.linalg.norm(value) for key, value in raw.items()}
    labels = np.array([[2, 1, 3], [2, 1, 3], [2, 3, 3]], dtype=np.int32)
    features = np.zeros((3, 3, 2), dtype=np.float32)
    features[labels == 1] = normalized["A"]
    features[labels == 2] = normalized["B"]
    features[labels == 3] = normalized["C"]
    sums, counts = accumulate_region_features(labels, [_band(features)])
    result = absorb_small_regions(labels, sums, counts, 3)
    expected = np.array([[1, 1, 2], [1, 1, 2], [1, 2, 2]], dtype=np.int32)
    assert np.array_equal(result, expected)
    assert not np.array_equal(result, labels)


def test_absorption_handles_no_neighbor_removal_zero_threshold_and_ties():
    isolated = np.zeros((5, 5), dtype=np.int32)
    isolated[0, 0] = 1
    isolated[2:4, 2:4] = 2
    features = np.ones((5, 5, 2), dtype=np.float32)
    sums, counts = accumulate_region_features(isolated, [_band(features)])
    result = absorb_small_regions(isolated, sums, counts, 2)
    assert result[0, 0] == 0
    assert np.all(result[2:4, 2:4] == 1)
    assert set(np.unique(result).tolist()) == {0, 1}

    tie_labels = np.array([[2, 2, 1, 3, 3]], dtype=np.int32)
    tie_features = np.ones((1, 5, 2), dtype=np.float32)
    tie_sums, tie_counts = accumulate_region_features(
        tie_labels, [_band(tie_features)]
    )
    tie = absorb_small_regions(tie_labels, tie_sums, tie_counts, 2)
    assert np.array_equal(tie, np.array([[1, 1, 1, 2, 2]], dtype=np.int32))

    untouched = absorb_small_regions(tie_labels, tie_sums, tie_counts, 0)
    assert np.array_equal(untouched, tie_labels)


def test_pooling_normalizes_after_area_weighted_pooling():
    normalized_band = FeatureBand(
        y0=0,
        y1=1,
        values=np.array([[[1.0, 0.0], [1.0, 0.0]]], dtype=np.float32),
        valid=np.ones((1, 2), dtype=bool),
    )
    descriptors, ids = pool_region_features(np.array([[1, 1]]), [normalized_band])
    assert ids == (1,)
    assert np.allclose(descriptors[0], [1.0, 0.0])

    mixed = FeatureBand(
        y0=0,
        y1=1,
        values=np.array([[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]], dtype=np.float32),
        valid=np.array([[True, False, True]]),
    )
    pooled, pooled_ids = pool_region_features(np.array([[1, 1, 1]]), [mixed])
    assert pooled_ids == (1,)
    assert pooled.dtype == np.dtype(np.float32)
    assert np.allclose(pooled[0], [1.0, 0.0])  # invalid pixel excluded

    two = FeatureBand(
        y0=0,
        y1=1,
        values=np.array([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32),
        valid=np.ones((1, 2), dtype=bool),
    )
    descriptors, ids = pool_region_features(np.array([[1, 1]]), [two])
    assert ids == (1,)
    assert np.allclose(descriptors[0], np.array([1.0, 1.0]) / np.sqrt(2.0))

    zero = FeatureBand(
        y0=0,
        y1=1,
        values=np.zeros((1, 1, 2), dtype=np.float32),
        valid=np.ones((1, 1), dtype=bool),
    )
    with pytest.raises(ValueError, match="zero"):
        pool_region_features(np.array([[1]]), [zero])


def test_cap_atomic_regions_recomputes_split_statistics_for_target_selection():
    labels = np.array([[1, 2, 2], [3, 1, 2], [3, 3, 3]], dtype=np.int32)

    def output_for(flip: bool):
        features = np.zeros((3, 3, 2), dtype=np.float32)
        features[...] = np.array([-0.6, 0.8], dtype=np.float32)
        features[0, 0] = [0.0, 1.0] if flip else [1.0, 0.0]
        features[1, 1] = [1.0, 0.0] if flip else [0.0, 1.0]
        calls: list[int] = []
        result = cap_atomic_regions(
            labels, _factory(features, calls), max_regions=2
        )
        assert len(calls) == 2  # initial means plus post-split fresh replay
        return result

    first = output_for(False)
    second = output_for(True)
    assert first.shape == labels.shape
    assert set(np.unique(first).tolist()) == {1, 2}
    assert set(np.unique(second).tolist()) == {1, 2}
    # Same old diagonal sums, different component means => different target.
    assert int(first[0, 0]) != int(second[0, 0])
    assert first[0, 0] == first[1, 1]
    assert second[0, 0] != second[1, 1]


def test_cap_atomic_regions_below_cap_and_deterministic_basic_case():
    labels = np.array([[1, 1, 2, 2, 3, 3, 4, 4]], dtype=np.int32)
    features = np.zeros((1, 8, 2), dtype=np.float32)
    features[0, :2] = [1.0, 0.0]
    features[0, 2:4] = [0.9, 0.1]
    features[0, 4:6] = [0.0, 1.0]
    features[0, 6:8] = [0.1, 0.9]
    calls: list[int] = []
    unchanged = cap_atomic_regions(labels, _factory(features, calls), max_regions=4)
    assert np.array_equal(unchanged, labels)
    assert calls == []
    capped = cap_atomic_regions(labels, _factory(features), max_regions=2)
    assert capped.shape == labels.shape
    assert len([value for value in np.unique(capped) if value > 0]) <= 2
    assert np.array_equal(
        capped, cap_atomic_regions(labels, _factory(features), max_regions=2)
    )


def test_region_params_and_region_pool_validation():
    params = RegionParams()
    assert (params.ramp_width, params.seed_distance, params.min_region_area, params.max_atomic_regions) == (5, 2, 10, 999)
    for kwargs in (
        {"ramp_width": 0},
        {"seed_distance": -1},
        {"min_region_area": -1},
        {"max_atomic_regions": 0},
        {"ramp_width": True},
    ):
        with pytest.raises(ValueError):
            RegionParams(**kwargs)
    with pytest.raises(ValueError):
        RegionPool(
            np.zeros((2, 2), dtype=np.int32),
            np.zeros((1, 2), dtype=np.float32),
            (0,),
        )
    with pytest.raises(ValueError):
        RegionPool(
            np.zeros((2, 2), dtype=np.int32),
            np.zeros((2, 2), dtype=np.float32),
            (1,),
        )


def test_segment_regions_end_to_end_keeps_background_zero_and_pools_foreground():
    image = np.zeros((6, 8, 3), dtype=np.float32)
    image[:, :4] = [0.2, 0.4, 0.6]
    image[:, 4:] = [0.6, 0.4, 0.2]
    foreground = np.ones((6, 8), dtype=bool)
    foreground[0, 0] = False
    features = np.ones((6, 8, 2), dtype=np.float32)
    features[...] = [1.0, 0.0]
    calls: list[int] = []

    def factory():
        calls.append(1)
        return [_band(features)]

    pool = segment_regions(
        image,
        foreground,
        working_hw=(6, 8),
        feature_bands_factory=factory,
        params=RegionParams(ramp_width=5, seed_distance=2, min_region_area=0),
        apply_atomic_cap=False,
    )
    assert isinstance(pool, RegionPool)
    assert pool.labels.shape == (6, 8)
    assert np.all(pool.labels[~foreground] == 0)
    assert np.all(pool.labels[foreground] > 0)
    assert pool.region_ids == tuple(sorted(pool.region_ids))
    assert pool.descriptors.shape == (len(pool.region_ids), 2)
    assert np.allclose(pool.descriptors, [1.0, 0.0])
    assert len(calls) >= 2  # accumulation before absorption plus final pooling

    with pytest.raises(ValueError, match="foreground"):
        segment_regions(
            image,
            np.zeros((6, 8), dtype=bool),
            working_hw=(6, 8),
            feature_bands_factory=factory,
            params=RegionParams(),
            apply_atomic_cap=False,
        )
    with pytest.raises(ValueError, match="image_rgb"):
        segment_regions(
            image[:, :, :2],
            foreground,
            working_hw=(6, 8),
            feature_bands_factory=factory,
            params=RegionParams(),
            apply_atomic_cap=False,
        )
