"""Pixel-edge region metrics, axes and exact section sampling."""

import math

import numpy as np
import pytest

from otuformer.downstream.measure.geometry import (
    GeometryError,
    measure_region,
    reference_axes,
    sample_sections,
    summarize_sections,
)


def rectangle_mask(rows: int, cols: int) -> np.ndarray:
    return np.ones((rows, cols), dtype=bool)


def test_rectangle_pixel_edges_and_phase():
    mask = rectangle_mask(8, 12)
    region = measure_region(mask)
    frame = reference_axes(mask)
    horizontal = sample_sections(mask, frame, axis_id=1, step_px=1.0)
    vertical = sample_sections(mask, frame, axis_id=2, step_px=1.0)

    assert region["area_px2"] == 96
    assert (
        region["bbox_xmin_px"],
        region["bbox_ymin_px"],
        region["bbox_xmax_px"],
        region["bbox_ymax_px"],
    ) == (0, 0, 12, 8)
    np.testing.assert_allclose(frame.centroid_xy, [6.0, 4.0])
    assert frame.length_axis == 1
    np.testing.assert_allclose(frame.spans_px, [12.0, 8.0])
    np.testing.assert_allclose(
        frame.eigenvalues_px2, [(12**2 - 1) / 12, (8**2 - 1) / 12]
    )
    assert frame.direction_source == "pca"
    assert not frame.orientation_ambiguous
    assert region["hole_count"] == 0
    assert region["component_count"] == 1
    assert region["solidity"] == pytest.approx(1.0)
    assert region["bbox_extent"] == pytest.approx(1.0)
    assert region["feret_max_px"] == pytest.approx(math.hypot(12, 8), rel=0.05)

    # Offsets are k * step from the centroid projection: -4 .. 3 for 8 rows.
    np.testing.assert_allclose(horizontal.offsets_px, np.arange(-4, 4))
    np.testing.assert_allclose(horizontal.outer_span_px, 12.0)
    np.testing.assert_allclose(vertical.offsets_px, np.arange(-6, 6))
    np.testing.assert_allclose(vertical.outer_span_px, 8.0)
    assert horizontal.support_span_px == pytest.approx(8.0)
    assert vertical.support_span_px == pytest.approx(12.0)
    # Endpoints are original image coordinates, not rotated copies.
    np.testing.assert_allclose(horizontal.endpoints_xy[0, 0], [0.0, 0.0])
    np.testing.assert_allclose(horizontal.endpoints_xy[0, 1], [12.0, 0.0])

    summary = summarize_sections(horizontal)
    assert summary.status == "available" and summary.count == 8
    assert summary.minimum == summary.maximum == summary.mean == 12.0
    assert summary.min_index == 0 and summary.max_index == 0


def _rectangle_chord(
    centre, normal, direction, offset, bounds
) -> float:
    """Analytic chord length of an axis-aligned rectangle cut by a scan line."""
    (xmin, xmax), (ymin, ymax) = bounds
    point = centre + offset * normal
    low, high = -np.inf, np.inf
    for axis, (bound_low, bound_high) in enumerate(((xmin, xmax), (ymin, ymax))):
        delta = point[axis]
        step = direction[axis]
        if abs(step) < 1e-15:
            if not (bound_low <= delta <= bound_high):
                return 0.0
            continue
        one = (bound_low - delta) / step
        two = (bound_high - delta) / step
        low = max(low, min(one, two))
        high = min(high, max(one, two))
    return max(0.0, high - low)


def test_oblique_section_independent_clipping():
    # Pixel support of a solid rectangle is the rectangle itself, so oblique
    # section lengths match analytic line/rectangle clipping exactly.
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:30, 8:32] = True
    angle = math.degrees(math.atan2(3, 4))
    frame = reference_axes(mask, override_angle_deg=angle)
    profile = sample_sections(mask, frame, axis_id=1, step_px=1.0)

    direction = np.array([4.0, 3.0]) / 5.0
    normal = np.array([-3.0, 4.0]) / 5.0
    centre = np.array([20.0, 20.0])
    checked = 0
    for index, offset in enumerate(profile.offsets_px):
        if not np.isfinite(profile.outer_span_px[index]):
            continue
        analytic = _rectangle_chord(
            centre, normal, direction, offset, ((8.0, 32.0), (10.0, 30.0))
        )
        assert profile.outer_span_px[index] == pytest.approx(analytic, abs=1e-9)
        checked += 1
    assert checked > 10
    # The oblique span exceeds the axis-aligned 24 px width.
    widths = profile.outer_span_px[np.isfinite(profile.outer_span_px)]
    assert widths.max() > 24.0


def test_section_interval_policy_selects_longest_or_outer_span():
    mask = np.zeros((8, 18), dtype=bool)
    mask[2:6, 1:5] = True
    mask[2:6, 10:17] = True
    frame = reference_axes(mask, override_angle_deg=0.0)

    longest = sample_sections(
        mask, frame, axis_id=1, step_px=1.0, interval_policy="longest"
    )
    outer = sample_sections(
        mask, frame, axis_id=1, step_px=1.0, interval_policy="outer-span"
    )
    index = next(
        i for i, intervals in enumerate(longest.intervals_px)
        if intervals.shape == (2, 2)
    )
    intervals = longest.intervals_px[index]
    lengths = intervals[:, 1] - intervals[:, 0]
    assert lengths.tolist() == [4.0, 7.0]
    assert longest.longest_interval_length_px[index] == 7.0
    assert longest.occupied_length_px[index] == 11.0
    assert longest.outer_span_px[index] == 16.0
    assert longest.section_length_px[index] == 7.0
    assert outer.section_length_px[index] == 16.0
    # The selected longest-interval endpoints are the interval with greatest
    # length, not the outer endpoints spanning the gap.
    assert longest.endpoints_xy[index, 0, 0] == pytest.approx(10.0)
    assert longest.endpoints_xy[index, 1, 0] == pytest.approx(17.0)
    assert outer.endpoints_xy[index, 0, 0] == pytest.approx(1.0)
    assert outer.endpoints_xy[index, 1, 0] == pytest.approx(17.0)


def test_longest_interval_ties_choose_first_sorted_interval():
    mask = np.zeros((8, 18), dtype=bool)
    mask[2:6, 1:5] = True
    mask[2:6, 10:14] = True
    profile = sample_sections(
        mask, reference_axes(mask, override_angle_deg=0.0), axis_id=1, step_px=1.0,
    )
    assert np.all(profile.section_length_px == 4.0)
    np.testing.assert_allclose(profile.endpoints_xy[:, 0, 0], 1.0)
    np.testing.assert_allclose(profile.endpoints_xy[:, 1, 0], 5.0)


def test_sections_keep_holes_and_components():
    mask = np.zeros((9, 20), dtype=bool)
    mask[2:6, 1:9] = True  # left block
    mask[2:6, 12:19] = True  # right block
    mask[3:4, 4:6] = False  # hole in one row of the left block
    frame = reference_axes(mask, override_angle_deg=0.0)
    profile = sample_sections(mask, frame, axis_id=1, step_px=1.0)

    counts = [intervals.shape[0] for intervals in profile.intervals_px]
    assert 2 in counts  # two components, never one selected "body" interval
    assert 3 in counts  # the hole splits one row into three intervals

    plain = counts.index(2)
    intervals = profile.intervals_px[plain]
    occupied = intervals[:, 1] - intervals[:, 0]
    assert profile.occupied_length_px[plain] == pytest.approx(occupied.sum())
    assert intervals[1, 0] - intervals[0, 1] == pytest.approx(3.0)
    assert profile.outer_span_px[plain] == pytest.approx(
        intervals[-1, 1] - intervals[0, 0]
    )
    assert profile.longest_interval_length_px[plain] == pytest.approx(8.0)
    assert profile.section_length_px[plain] == pytest.approx(8.0)
    holed = counts.index(3)
    assert profile.outer_span_px[holed] == pytest.approx(
        profile.outer_span_px[plain]
    )
    assert profile.occupied_length_px[holed] < profile.outer_span_px[holed]


def test_holes_component_count_and_border_contact():
    mask = np.zeros((10, 10), dtype=bool)
    mask[1:5, 1:5] = True
    mask[2:3, 2:3] = False
    mask[7:9, 7:9] = True
    mask[0, 9] = True
    region = measure_region(mask)
    assert region["component_count"] == 3
    assert region["hole_count"] == 1
    assert region["border_contact"] is True
    # Components are reported in row-major label order.
    assert region["component_areas_px2"] == [1, 15, 4]


def test_isotropy_degeneracy_and_display_aliases():
    square = np.ones((6, 6), dtype=bool)
    frame = reference_axes(square)
    np.testing.assert_allclose(frame.vectors_xy[0], [1.0, 0.0])
    assert frame.pca_anisotropy == pytest.approx(0.0)
    assert frame.orientation_ambiguous
    assert frame.length_axis == 1  # ties favour axis 1

    circle_like = np.zeros((9, 9), dtype=bool)
    rows, cols = np.ogrid[:9, :9]
    circle_like[(rows - 4) ** 2 + (cols - 4) ** 2 <= 12] = True
    frame = reference_axes(circle_like)
    assert abs(frame.pca_anisotropy) < 0.10
    assert frame.orientation_ambiguous

    wide = np.zeros((40, 40), dtype=bool)
    wide[18:22, 5:35] = True
    frame = reference_axes(wide)
    assert frame.length_axis == 1
    np.testing.assert_allclose(abs(frame.vectors_xy[0][0]), 1.0)

    rotated = np.zeros((40, 40), dtype=bool)
    for row in range(40):
        for col in range(40):
            if abs(row - 20) * 1.0 + abs(col - 20) * 0.0 < 0:
                continue
    rotated[18:22, 5:35] = True
    frame_rotated = reference_axes(rotated, override_angle_deg=135.0)
    assert frame_rotated.direction_source == "override"
    np.testing.assert_allclose(
        np.abs(frame_rotated.vectors_xy[0]), [math.sqrt(0.5), math.sqrt(0.5)]
    )
    # Overrides keep the PCA diagnosis separately.
    assert frame_rotated.pca_anisotropy == pytest.approx(frame.pca_anisotropy)

    single = np.zeros((5, 5), dtype=bool)
    single[2, 2] = True
    with pytest.raises(GeometryError) as excinfo:
        reference_axes(single)
    assert excinfo.value.code == "orientation_unavailable_zero_moment"
    with pytest.raises(GeometryError):
        measure_region(np.zeros((4, 4), dtype=bool))


def test_raw_peak_can_be_skipped():
    # A one-row peak is sampled at 1 px and skipped at 2 px: the coarse grid
    # misses the raw maximum, which filtering would not explain.
    mask = np.zeros((12, 14), dtype=bool)
    mask[2:11, 1:5] = True  # body, x-extent 4
    mask[0, 1:12] = True  # peak row, x-extent 11
    frame = reference_axes(mask, override_angle_deg=0.0)
    fine = sample_sections(mask, frame, axis_id=1, step_px=1.0)
    coarse = sample_sections(mask, frame, axis_id=1, step_px=2.0)
    fine_max = float(np.nanmax(fine.outer_span_px))
    coarse_max = float(np.nanmax(coarse.outer_span_px))
    assert fine_max == 11.0
    assert coarse_max < fine_max


def test_representative_ties():
    mask = np.zeros((6, 12), dtype=bool)
    mask[:, 0:4] = True
    mask[:, 8:12] = True
    frame = reference_axes(mask, override_angle_deg=0.0)
    profile = sample_sections(mask, frame, axis_id=1, step_px=1.0)
    profile = type(profile)(
        axis_id=1,
        offsets_px=np.arange(5, dtype=float),
        intervals_px=(np.empty((0, 2)),) * 5,
        outer_span_px=np.array([4.0, 12.0, 12.0, 6.0, 12.0]),
        occupied_length_px=np.zeros(5),
        longest_interval_length_px=np.array([4.0, 12.0, 12.0, 6.0, 12.0]),
        section_length_px=np.array([4.0, 12.0, 12.0, 6.0, 12.0]),
        endpoints_xy=np.zeros((5, 2, 2)),
        support_span_px=5.0,
        support_lower_px=0.0,
        support_upper_px=5.0,
        step_px=1.0,
    )
    summary = summarize_sections(profile)
    assert summary.max_index == 1  # first offset wins the tie
    assert summary.min_index == 0
    assert summary.median == 12.0
    assert summary.median_index == 1


def test_sections_do_not_build_pixel_by_sample_matrix():
    # A large irregular mask must sample without a foreground-pixel x sample array.
    rng = np.random.default_rng(7)
    mask = rng.random((120, 120)) > 0.45
    frame = reference_axes(mask)
    profile = sample_sections(mask, frame, axis_id=1, step_px=0.5)
    assert profile.offsets_px.size > 100
    assert np.isfinite(profile.outer_span_px).any()
    # Every stored interval is finite and ordered.
    for intervals in profile.intervals_px:
        if intervals.size:
            assert np.all(intervals[:, 1] >= intervals[:, 0])
            assert np.all(np.diff(intervals[:, 0]) > 0)


def test_collinear_pixels_clamp_rounding_and_stay_measurable():
    mask = np.zeros((10, 10), dtype=bool)
    mask[1, 1] = True
    mask[3, 6] = True  # non-axis-aligned collinear pair
    region = measure_region(mask)
    assert region["eigenvalue_2_px2"] >= 0.0
    assert region["ellipse_minor_px"] == 0.0
    assert 0.0 <= region["eccentricity"] <= 1.0
    frame = reference_axes(mask)
    assert frame.pca_anisotropy == pytest.approx(1.0)
    for axis_id in (1, 2):
        profile = sample_sections(mask, frame, axis_id=axis_id, step_px=1.0)
        assert profile.offsets_px.size >= 1
        assert np.isfinite(profile.outer_span_px).any()
