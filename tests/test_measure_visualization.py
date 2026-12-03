"""Diagnostic figure content: panels, profiles, histograms and plot failures."""

from pathlib import Path

import numpy as np
import pytest

from otuformer.downstream.measure import visualization
from otuformer.downstream.measure.records import MeasureOptions, ObjectRef
from otuformer.downstream.measure.runtime import measure_object
from otuformer.downstream.measure.visualization import (
    _overlay_figure,
    histogram,
    render_object,
)


def make_ref() -> ObjectRef:
    return ObjectRef(
        object_key='["mask","m.png","label",1]',
        image_key="m.png",
        source_id="mask",
        category_id=None,
        category_name=None,
        annotation_id=None,
        label_id=1,
        iscrowd=None,
        score=None,
        geometry_sha256="0" * 64,
        payload={"mask_kind": "binary", "relative_path": "m.png"},
    )


def options(**kwargs) -> MeasureOptions:
    return MeasureOptions(
        mask_dir=Path("/tmp/masks"), out_dir=Path("/tmp/out"), **kwargs
    )


def fragmented_mask() -> np.ndarray:
    """Two blocks split by one empty row: sampled sections include an empty one."""
    mask = np.zeros((6, 12), dtype=bool)
    mask[0:2, 2:10] = True
    mask[3:5, 2:10] = True
    return mask


def measure(mask, **kwargs):
    return measure_object(make_ref(), mask, kwargs.pop("options", options()), **kwargs)


def figure_texts(figure) -> str:
    return " ".join(item.get_text() for item in figure.texts) + " " + " ".join(
        text.get_text() for axis in figure.axes for text in axis.texts
    )


def test_overlay_panels_and_representatives():
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:15, 3:13] = True  # near-square: orientation is ambiguous
    mask[0, 0] = True  # border contact and fragmentation
    result = measure(mask)
    assert result.status == "measured"
    figure = _overlay_figure(None, mask, result, None)
    try:
        assert len(figure.axes) == 2  # raw and filtered panels
        for axis in figure.axes:
            assert axis.get_aspect() == 1.0
        labels = [text.get_text() for axis in figure.axes for text in axis.texts]
        assert any("median representative" in label for label in labels)
        assert not any("mean" in label for label in labels if "_*:" not in label)  # text statistics only
        lines = [
            line
            for axis in figure.axes
            for line in axis.get_lines()
            if line.get_color() == "tab:red"
        ]
        assert lines  # actual min/max sections are drawn
        text = figure_texts(figure)
        assert "mean" in text  # means live in the statistics box only
        assert "orientation ambiguous" in text
        assert "touches the image border" in text
        assert "fragmented mask" in text
        assert "assessment" in text and "/" in text
        # One shared legend outside the panels keeps the specimen unobscured.
        assert figure.axes[0].get_legend() is None
        assert figure.legends
        labels = [handle.get_text() for handle in figure.legends[0].get_texts()]
        assert any("axis 1" in label for label in labels)
        assert any("median representative" not in label for label in labels)
    finally:
        visualization.plt.close(figure)


def test_overlay_outline_matches_the_measured_bbox():
    mask = np.zeros((20, 30), dtype=bool)
    mask[2:6, 4:11] = True
    result = measure(mask)
    figure = _overlay_figure(None, mask, result, None)
    try:
        for axis in figure.axes:
            segments = np.concatenate(
                [item.get_segments() for item in axis.collections if len(item.get_segments())]
            )
            xs = segments[..., 0]
            ys = segments[..., 1]
            assert xs.min() == pytest.approx(result.metrics["bbox_xmin_px"])
            assert xs.max() == pytest.approx(result.metrics["bbox_xmax_px"])
            assert ys.min() == pytest.approx(result.metrics["bbox_ymin_px"])
            assert ys.max() == pytest.approx(result.metrics["bbox_ymax_px"])
            # No half-pixel drift or vertical flip from contour-cell mapping.
            assert axis.get_ylim()[0] > axis.get_ylim()[1]
    finally:
        visualization.plt.close(figure)


def test_outline_is_the_unit_square_of_each_pixel():
    single = np.zeros((3, 3), dtype=bool)
    single[1, 1] = True
    segments = visualization._outline_segments(single)
    assert len(segments) == 4
    found = {tuple(map(tuple, segment)) for segment in segments}
    assert found == {
        ((1.0, 1.0), (2.0, 1.0)),  # top
        ((1.0, 2.0), (2.0, 2.0)),  # bottom
        ((1.0, 1.0), (1.0, 2.0)),  # left
        ((2.0, 1.0), (2.0, 2.0)),  # right
    }
    # No segment may be diagonal: every edge shares one coordinate.
    for segment in segments:
        assert (
            segment[0][0] == segment[1][0] or segment[0][1] == segment[1][1]
        )

    block = np.ones((3, 4), dtype=bool)
    outline = visualization._outline_segments(block)
    for segment in outline:
        assert segment[0][0] == segment[1][0] or segment[0][1] == segment[1][1]


def test_overlay_physical_units():
    mask = np.ones((12, 12), dtype=bool)
    result = measure(mask)
    calibrated = _overlay_figure(None, mask, result, 2.0)
    try:
        assert "µm" in figure_texts(calibrated)
    finally:
        visualization.plt.close(calibrated)
    plain = _overlay_figure(None, mask, result, None)
    try:
        assert "µm" not in figure_texts(plain)
    finally:
        visualization.plt.close(plain)


@pytest.mark.parametrize("policy", ["longest", "outer-span"])
def test_all_figures_name_the_interval_policy(policy):
    mask = fragmented_mask()
    result = measure(mask, options=options(section_interval_policy=policy))
    figures = [
        _overlay_figure(None, mask, result, None),
        visualization._profile_figure(result.profiles[0], result.filters[0], result, None),
        visualization._histogram_figure(result.profiles[0], result, None),
    ]
    try:
        for figure in figures:
            text = figure_texts(figure) + " " + " ".join(a.get_title() for a in figure.axes)
            assert f"interval policy: {policy}" in text
    finally:
        for figure in figures:
            visualization.plt.close(figure)


def test_profiles_keep_excluded_points_and_reasons(tmp_path):
    mask = np.ones((5, 12), dtype=bool)
    mask[2, 0:12] = True
    mask[2, 8] = False  # narrow notch creates an excursion-free but irregular curve
    result = measure(mask)
    profile = result.profiles[0]
    filter_result = result.filters[0]
    figure = visualization._profile_figure(profile, filter_result, result, None)
    try:
        labels = [line.get_label() for line in figure.axes[0].get_lines()]
        assert "unfiltered selected section length" in labels
        # Every finite sample stays drawn, whatever its decision.
        raw_points = figure.axes[0].lines[0].get_ydata()
        assert len(raw_points) == int(np.isfinite(profile.outer_span_px).sum())
    finally:
        visualization.plt.close(figure)


def test_profile_line_keeps_sampled_gaps():
    profile = visualization_profile_with_gap()
    result = profile[0]
    figure = visualization._profile_figure(
        profile[1], profile[2], result, None
    )
    try:
        line = figure.axes[0].lines[0]
        assert line.get_label() == "unfiltered selected section length"
        assert len(line.get_ydata()) == profile[1].offsets_px.size
        assert np.isnan(line.get_ydata()).any()  # a gap is not bridged
        marker_line = figure.axes[0].lines[1]
        assert len(marker_line.get_ydata()) == int(
            np.isfinite(profile[1].section_length_px).sum()
        )
    finally:
        visualization.plt.close(figure)


def visualization_profile_with_gap():
    from otuformer.downstream.measure.records import SectionProfile

    values = np.array([18.0, 18.0, 18.0, np.nan, np.nan, np.nan, 18.0, 18.0, 18.0])
    profile = SectionProfile(
        axis_id=1,
        offsets_px=np.arange(9, dtype=float),
        intervals_px=tuple(np.empty((0, 2)) for _ in values),
        outer_span_px=values,
        occupied_length_px=values.copy(),
        longest_interval_length_px=values.copy(),
        section_length_px=values.copy(),
        endpoints_xy=np.full((9, 2, 2), np.nan),
        support_span_px=8.0,
        support_lower_px=0.0,
        support_upper_px=8.0,
        step_px=1.0,
    )
    ref = make_ref()
    result = measure_object(
        ref, np.ones((5, 9), dtype=bool), options(), override_angle_deg=0.0
    )
    from otuformer.downstream.measure.filtering import filter_profile

    filters = filter_profile(
        profile,
        mode="continuity",
        window_fraction=0.10,
        mad_multiplier=3.0,
        max_excursion_fraction=0.05,
    )
    return result, profile, filters


def test_filter_none_adds_no_assessment_markers():
    mask = np.ones((10, 12), dtype=bool)
    result = measure(mask, options=options(section_filter="none"))
    assert result.filters[0].coverage == "disabled"
    figure = visualization._profile_figure(
        result.profiles[0], result.filters[0], result, None
    )
    try:
        labels = [line.get_label() for line in figure.axes[0].get_lines()]
        assert labels[0] == "unfiltered selected section length"
        assert not any("unassessable" in label for label in labels)
        assert not any("excluded" in label for label in labels)
        legend_labels = [
            item.get_text() for item in figure.legends[0].get_texts()
        ]
        assert legend_labels == ["unfiltered selected section length"]
        # Only the line and the finite-sample marker line are drawn.
        assert len(figure.axes[0].get_lines()) == 2
    finally:
        visualization.plt.close(figure)


def test_histogram_rules_and_edges_saved():
    values = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    edges, counts, missing = histogram(values)
    assert missing == 0
    assert counts.sum() == values.size
    assert edges.size <= 101

    constant_edges, constant_counts, _ = histogram(np.array([3.0, 3.0, 3.0]))
    assert constant_edges.size == 2
    assert constant_counts.tolist() == [3]

    tiny_iqr = histogram(np.array([1.0, 1.0, 1.0, 1.0, 1.5, 2.0]))
    assert tiny_iqr[0].size <= 101

    # Sampled-empty sections are counted, never inserted as zero-valued samples.
    mask = fragmented_mask()
    result = measure(mask)
    profile = result.profiles[0]
    finite = int(np.isfinite(profile.outer_span_px).sum())
    assert finite < profile.offsets_px.size
    histogram_edges, histogram_counts, histogram_missing = histogram(
        profile.outer_span_px
    )
    assert histogram_counts.sum() == finite
    assert histogram_missing == profile.offsets_px.size - finite


def test_histogram_tiny_iqr_bounds_allocation():
    rng = np.random.default_rng(11)
    values = np.concatenate(
        [1.0 + rng.random(500) * 1e-12, np.array([100.0])]
    )
    edges, counts, _ = histogram(values)
    assert edges.size <= 101  # at most 100 bins, never an uncapped constructor
    assert counts.size == edges.size - 1
    assert counts.sum() == values.size


def test_skeleton_raw_pruned_and_ignored_area(tmp_path):
    mask = np.zeros((9, 15), dtype=bool)
    mask[4, 0:15] = True
    mask[2:5, 7] = True
    mask[0:1, 0:1] = True  # ignored component for the skeleton path
    result = measure(mask, options=options(skeleton_prune_length_px=2.5))
    assert result.skeleton is not None
    figure = _overlay_figure(None, mask, result, None)
    try:
        labels = [line.get_label() for axis in figure.axes for line in axis.get_lines()]
        assert any("raw main path" in label for label in labels)
        assert any("pruned main path" in label for label in labels)
        assert "ignored area" in figure_texts(figure)
        text = figure_texts(figure)
        # Branch evidence is labelled with its stable id, and the figure states
        # which graph the drawn path uses.
        assert any("b0" == label.split(" ")[0] for label in text.split())
        assert "path uses the pruned graph" in text
        assert "skeleton: raw available" in text
        # The same raw path is drawn in both panels.
        raw_counts = sum(
            1
            for axis in figure.axes
            for line in axis.get_lines()
            if line.get_color() == "tab:orange"
        )
        assert raw_counts == 4  # path plus endpoint markers in both panels
    finally:
        visualization.plt.close(figure)


def test_loop_skeleton_figure_shows_the_unavailable_reason():
    ring = np.zeros((11, 11), dtype=bool)
    ring[2:9, 2:9] = True
    ring[4:7, 4:7] = False
    result = measure(ring, options=options(skeleton_length=True))
    assert result.status == "measured"
    assert result.skeleton is not None and result.skeleton.status == "unavailable"
    figure = _overlay_figure(None, ring, result, None)
    try:
        text = figure_texts(figure)
        assert "skeleton: raw unavailable" in text
        assert "fewer_than_two_endpoints" in text
        assert "path uses the raw skeleton graph" in text
    finally:
        visualization.plt.close(figure)


def test_plot_failure_keeps_other_figures(tmp_path, monkeypatch):
    mask = fragmented_mask()
    result = measure(mask)
    original = visualization.Figure.savefig

    def failing_save(self, path, *args, **kwargs):
        if str(path).endswith("axis-1-histogram.png"):
            raise OSError("disk full")
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(visualization.Figure, "savefig", failing_save)
    out = tmp_path / "figures"
    outcomes = render_object(None, mask, result, out_dir=out, pixel_size_um=None)
    assert len(outcomes) == len(visualization.figure_names())
    failed = [item for item in outcomes if item.status == "error"]
    assert len(failed) == 1
    assert failed[0].path == "axis-1-histogram.png"
    assert "disk full" in (failed[0].reason or "")
    saved = [item for item in outcomes if item.status == "saved"]
    assert len(saved) == len(visualization.figure_names()) - 1
    assert all((out / item.path).is_file() for item in saved)
    assert not (out / failed[0].path).exists()
    assert visualization.plt.get_fignums() == []


def test_render_object_writes_expected_names_and_diagnostics(tmp_path):
    mask = fragmented_mask()
    result = measure(mask)
    out = tmp_path / "figures"
    outcomes = render_object(None, mask, result, out_dir=out, pixel_size_um=None)
    assert [item.path for item in outcomes] == [
        "overlay.png",
        "axis-1-profile.png",
        "axis-1-histogram.png",
        "axis-2-profile.png",
        "axis-2-histogram.png",
        "diagnostics.png",
    ]
    assert all(item.status == "saved" for item in outcomes)
    assert all((out / item.path).is_file() for item in outcomes)
    histogram_outcome = outcomes[2]
    profile = result.profiles[0]
    finite_count = int(np.isfinite(profile.outer_span_px).sum())
    assert sum(histogram_outcome.diagnostics["counts"]) == finite_count
    assert histogram_outcome.diagnostics["missing_count"] == (
        len(profile.offsets_px) - finite_count
    )
    assert histogram_outcome.diagnostics["object_key"] == result.ref.object_key
    assert histogram_outcome.diagnostics["axis_id"] == 1
    assert histogram_outcome.diagnostics["edges_px"]
    assert visualization.plt.get_fignums() == []
