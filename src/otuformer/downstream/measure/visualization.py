"""Original-coordinate overlays, position profiles and span histograms.

Figures never replace tables: every plotted value also lives in ``sections.csv``.
A figure failure is recorded per figure and never hides completed measurements.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from .records import (  # noqa: E402
    STATUS_MEASURED,
    AxisSummary,
    FilterResult,
    ObjectResult,
    PlotOutcome,
    SectionProfile,
)

OVERLAY_FILE = "overlay.png"
MAXIMUM_BINS = 100

MARKER_STYLES = {
    "excluded": ("x", "tab:red", "excluded short upward excursion"),
    "long_run": ("^", "tab:orange", "retained long candidate run"),
    "uncertain": ("s", "tab:blue", "uncertain boundary or support"),
    "unassessable": (".", "tab:gray", "unassessable: too few references"),
}


def figure_names() -> tuple[str, ...]:
    return (
        OVERLAY_FILE,
        "axis-1-profile.png",
        "axis-1-histogram.png",
        "axis-2-profile.png",
        "axis-2-histogram.png",
    )


def render_object(
    photo: np.ndarray | None,
    mask: np.ndarray,
    result: ObjectResult,
    *,
    out_dir: Path,
    pixel_size_um: float | None,
) -> tuple[PlotOutcome, ...]:
    """Render the overlay plus per-axis profiles and histograms for one object."""
    if result.status != STATUS_MEASURED or result.frame is None:
        return ()
    out_dir = Path(out_dir)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        # A figure-directory failure is a per-figure outcome: the numerical
        # measurement is already complete and must still reach the tables.
        return tuple(
            PlotOutcome(
                path=name,
                status="error",
                reason=f"{type(exc).__name__}: {exc}",
            )
            for name in figure_names()
        )
    outcomes: list[PlotOutcome] = []
    outcomes.append(
        _render_figure(
            out_dir / OVERLAY_FILE,
            lambda: _overlay_figure(photo, mask, result, pixel_size_um),
            diagnostics={"object_key": result.ref.object_key, "figure": "overlay"},
        )
    )
    for position, profile in enumerate(result.profiles):
        axis_id = profile.axis_id
        name = f"axis-{axis_id}-profile.png"
        outcomes.append(
            _render_figure(
                out_dir / name,
                lambda profile=profile, position=position: _profile_figure(
                    profile, result.filters[position], result, pixel_size_um
                ),
                diagnostics={"object_key": result.ref.object_key, "axis_id": axis_id},
            )
        )
        name = f"axis-{axis_id}-histogram.png"
        outcomes.append(
            _render_figure(
                out_dir / name,
                lambda profile=profile: _histogram_figure(profile, result, pixel_size_um),
                diagnostics=None,  # filled by the histogram builder below
                histogram_profile=profile,
                object_key=result.ref.object_key,
                axis_id=axis_id,
            )
        )
    return tuple(outcomes)


def _render_figure(
    path: Path,
    builder,
    *,
    diagnostics: dict[str, Any] | None,
    histogram_profile: SectionProfile | None = None,
    object_key: str | None = None,
    axis_id: int | None = None,
) -> PlotOutcome:
    figure: Figure | None = None
    try:
        figure = builder()
        figure.savefig(path, dpi=140)
        payload = dict(diagnostics or {})
        if histogram_profile is not None:
            edges, counts, missing = histogram(histogram_profile.section_length_px)
            payload = {
                "object_key": object_key,
                "axis_id": axis_id,
                "edges_px": edges.tolist() if edges is not None else None,
                "counts": counts.tolist(),
                "missing_count": int(missing),
            }
            if edges is None:
                return PlotOutcome(
                    path=path.name,
                    status="unavailable",
                    reason="no_finite_sections",
                    diagnostics=payload,
                )
        return PlotOutcome(path=path.name, status="saved", diagnostics=payload)
    except (OSError, ValueError, RuntimeError) as exc:
        return PlotOutcome(
            path=path.name,
            status="error",
            reason=f"{type(exc).__name__}: {exc}",
            diagnostics=dict(diagnostics or {}),
        )
    finally:
        if figure is not None:
            plt.close(figure)


def histogram(values: np.ndarray) -> tuple[np.ndarray | None, np.ndarray, int]:
    """Freedman-Diaconis bins capped at 100, Sturges for zero IQR, missing counted."""
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    missing = int(array.size - finite.size)
    if finite.size == 0:
        return None, np.zeros(0, dtype=int), missing
    low = float(finite.min())
    high = float(finite.max())
    if low == high:
        edges = np.array([low - 0.5, high + 0.5], dtype=np.float64)
        counts, _ = np.histogram(finite, bins=edges)
        return edges, counts, missing
    span = high - low
    q1, q3 = np.percentile(finite, [25.0, 75.0])
    iqr = float(q3 - q1)
    count = finite.size
    if iqr <= 0:
        bins = min(MAXIMUM_BINS, max(1, int(math.ceil(math.log2(count) + 1))))
    else:
        width = 2.0 * iqr / (count ** (1.0 / 3.0))
        if not math.isfinite(width) or width <= 0 or width <= span / MAXIMUM_BINS:
            bins = MAXIMUM_BINS
        else:
            bins = min(MAXIMUM_BINS, max(1, int(math.ceil(span / width))))
    edges = np.linspace(low, high, bins + 1)
    counts, _ = np.histogram(finite, bins=edges)
    return edges, counts, missing


# --- overlays --------------------------------------------------------------


def _overlay_figure(
    photo: np.ndarray | None,
    mask: np.ndarray,
    result: ObjectResult,
    pixel_size_um: float | None,
) -> Figure:
    filtering = any(
        filter_result.coverage != "disabled" for filter_result in result.filters
    )
    panels = 2 if filtering else 1
    figure, grid = plt.subplots(
        1, panels, figsize=(7.4 * panels, 8.6), squeeze=False
    )
    axes = grid[0]
    height, width = mask.shape
    handles = []
    for position, axis in enumerate(axes):
        filtered = position == 1 and filtering
        _draw_panel(
            axis, photo, mask, result, pixel_size_um, filtered=filtered
        )
        axis.set_xlim(0, width)
        axis.set_ylim(height, 0)
        axis.set_aspect("equal")
        axis.set_title(
            "filtered: short-local-upward-excursion sections"
            if filtered
            else "raw sections"
        )
        if not handles:
            handles = axis.get_legend_handles_labels()
        legend = axis.get_legend()
        if legend is not None:
            legend.remove()
    lines = _figure_text(figure, result, pixel_size_um, mask)
    # A dedicated statistics band and one shared legend keep the specimen clear.
    band = min(0.55, 0.03 * len(lines) + 0.04)
    figure.subplots_adjust(bottom=0.12, top=1.0 - band, wspace=0.08)
    if handles[0]:
        figure.legend(
            handles[0],
            handles[1],
            loc="lower center",
            ncol=3,
            fontsize=6,
            framealpha=0.9,
        )
    return figure


def _draw_panel(
    axis,
    photo: np.ndarray | None,
    mask: np.ndarray,
    result: ObjectResult,
    pixel_size_um: float | None,
    *,
    filtered: bool,
) -> None:
    height, width = mask.shape
    extent = (0, width, height, 0)
    if photo is not None and getattr(photo, "ndim", 0) in (2, 3):
        axis.imshow(photo, extent=extent, cmap=None if photo.ndim == 3 else "gray")
        axis.imshow(
            np.ma.masked_where(~mask, mask), extent=extent, cmap="autumn", alpha=0.35
        )
    else:
        axis.imshow(mask, extent=extent, cmap="gray", vmin=0, vmax=1)
    outline = _outline_segments(mask)
    if outline.size:
        axis.add_collection(
            LineCollection(
                outline, colors="tab:blue", linewidths=1.0, zorder=2
            )
        )

    frame = result.frame
    centroid = frame.centroid_xy
    names = {frame.length_axis: "length", 3 - frame.length_axis: "width"}
    for position, profile in enumerate(result.profiles):
        axis_id = profile.axis_id
        vector = frame.vectors_xy[axis_id - 1]
        span = float(frame.spans_px[axis_id - 1])
        half = span / 2.0
        start = centroid - half * vector
        end = centroid + half * vector
        axis.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color="tab:green" if axis_id == 1 else "tab:purple",
            linewidth=1.2,
            linestyle="--",
            label=f"axis {axis_id} ({names[axis_id]}) {frame.angle_deg + 90.0 * (axis_id - 1):.1f}°",
        )
        summary_index = (
            result.filtered_summaries[position]
            if filtered
            else result.raw_summaries[position]
        )
        drawn: set[tuple[int, float]] = set()
        for kind, index in (
            ("min", summary_index.min_index),
            ("max", summary_index.max_index),
        ):
            if index is None:
                continue
            endpoints = profile.endpoints_xy[index]
            key = (int(index), float(profile.offsets_px[index]))
            if key in drawn:
                continue
            drawn.add(key)
            axis.plot(
                [endpoints[0, 0], endpoints[1, 0]],
                [endpoints[0, 1], endpoints[1, 1]],
                color="tab:red",
                linewidth=2.0,
            )
            axis.annotate(
                f"{kind} a{axis_id}",
                (endpoints[0, 0], endpoints[0, 1]),
                fontsize=7,
                color="tab:red",
            )
        if summary_index.median_index is not None:
            index = summary_index.median_index
            endpoints = profile.endpoints_xy[index]
            axis.plot(
                [endpoints[0, 0], endpoints[1, 0]],
                [endpoints[0, 1], endpoints[1, 1]],
                color="tab:olive",
                linewidth=1.6,
                linestyle=":",
            )
            axis.annotate(
                "median representative",
                (endpoints[1, 0], endpoints[1, 1]),
                fontsize=7,
                color="tab:olive",
            )
    axis.plot(centroid[0], centroid[1], marker="+", color="black", markersize=10)
    if result.skeleton is not None:
        _draw_skeleton(axis, result)
    axis.legend(loc="upper right", fontsize=6, framealpha=0.85)


def _outline_segments(mask: np.ndarray) -> np.ndarray:
    """Mask boundary in pixel-edge coordinates, one segment per exposed edge.

    ``contour`` maps array indices onto ``extent`` (cell centres, fixed y
    direction), so it cannot align with the imshow pixel grid; these edges use
    the same ``(row, col)`` unit-square convention as every measurement.
    """
    mask = np.asarray(mask, dtype=bool)
    height, width = mask.shape
    empty_row = np.zeros((1, width), dtype=bool)
    empty_col = np.zeros((height, 1), dtype=bool)
    above = np.vstack([empty_row, mask[:-1]])
    below = np.vstack([mask[1:], empty_row])
    left = np.hstack([empty_col, mask[:, :-1]])
    right = np.hstack([mask[:, 1:], empty_col])
    pieces: list[np.ndarray] = []
    for exposed, start, end in (
        (mask & ~above, (0, 0), (1, 0)),  # top edge: (col, row) -> (col+1, row)
        (mask & ~below, (0, 1), (1, 1)),  # bottom edge
        (mask & ~left, (0, 0), (0, 1)),  # left edge
        (mask & ~right, (1, 0), (1, 1)),  # right edge
    ):
        rows, cols = np.nonzero(exposed)
        if rows.size == 0:
            continue
        segments = np.empty((rows.size, 2, 2), dtype=np.float64)
        segments[:, 0, 0] = cols + start[0]
        segments[:, 0, 1] = rows + start[1]
        segments[:, 1, 0] = cols + end[0]
        segments[:, 1, 1] = rows + end[1]
        pieces.append(segments)
    if not pieces:
        return np.empty((0, 2, 2), dtype=np.float64)
    return np.concatenate(pieces)


def _draw_skeleton(axis, result: ObjectResult) -> None:
    skeleton = result.skeleton
    if skeleton is None or skeleton.nodes_xy.size == 0:
        return
    axis.plot(
        skeleton.nodes_xy[:, 0],
        skeleton.nodes_xy[:, 1],
        linestyle="none",
        marker=".",
        markersize=1.2,
        color="tab:cyan",
        alpha=0.45,
        label="skeleton",
    )
    for branch in skeleton.branches:
        indices = np.asarray(branch["node_indices"], dtype=int)
        points = skeleton.nodes_xy[indices]
        removed = bool(branch["removed"])
        axis.plot(
            points[:, 0],
            points[:, 1],
            color="tab:red" if removed else "tab:gray",
            linewidth=1.0,
            linestyle=":" if removed else "-",
            alpha=0.7,
        )
        middle = points[len(points) // 2]
        axis.annotate(
            f"b{branch['branch_id']}" + (" (removed)" if removed else ""),
            (middle[0], middle[1]),
            fontsize=6,
            color="tab:red" if removed else "0.35",
        )
    for record, colour, label in (
        (skeleton.raw, "tab:orange", "raw main path"),
        (skeleton.pruned, "black", "pruned main path"),
    ):
        if not record:
            continue
        points = np.asarray(record.get("points_xy_px") or [])
        if points.size == 0:
            continue
        axis.plot(
            points[:, 0],
            points[:, 1],
            color=colour,
            linewidth=1.8,
            label=label + (" (section filtering does not affect it)" if record is skeleton.raw else ""),
        )
        axis.plot(
            points[[0, -1], 0],
            points[[0, -1], 1],
            linestyle="none",
            marker="o",
            markersize=3.5,
            color=colour,
        )


def _figure_text(
    figure: Figure,
    result: ObjectResult,
    pixel_size_um: float | None,
    mask: np.ndarray,
) -> None:
    lines = [
        f"object {result.ref.object_key}",
        f"interval policy: {result.profiles[0].section_interval_policy}",
    ]
    for position, profile in enumerate(result.profiles):
        summary = result.raw_summaries[position]
        filtered = result.filtered_summaries[position]
        stats = result.filters[position]
        axis_id = profile.axis_id
        lines.append(
            f"axis {axis_id}: span {_value(float(result.frame.spans_px[axis_id - 1]), pixel_size_um)}"
        )
        lines.append(
            "  raw: "
            + _summary_text(summary, pixel_size_um)
            + f" | n={stats.assessable.size} finite={int(np.isfinite(profile.section_length_px).sum())}"
        )
        lines.append("  filtered: " + _summary_text(filtered, pixel_size_um))
        finite = int(np.isfinite(profile.section_length_px).sum())
        assessable = int(np.asarray(stats.assessable, dtype=bool).sum())
        fraction = f"{assessable / finite:.3f}" if finite else "n/a"
        lines.append(
            f"  assessment {stats.coverage} {assessable}/{finite} ({fraction})"
            f" retained={int(np.asarray(~stats.excluded & np.isfinite(profile.section_length_px)).sum())}"
            f" excluded={int(np.asarray(stats.excluded, dtype=bool).sum())}"
            f" long={int(np.asarray(stats.long_run, dtype=bool).sum())}"
            f" uncertain={int(np.asarray(stats.uncertain, dtype=bool).sum())}"
        )
    if result.skeleton is not None:
        skeleton = result.skeleton
        raw = skeleton.raw or {}
        lines.append(
            f"skeleton: raw {skeleton.status} ({_reason_text(skeleton.reason)}); "
            f"endpoints {raw.get('endpoint_count')}, junctions {raw.get('junction_count')}"
        )
        if skeleton.pruned is not None:
            pruned = skeleton.pruned
            lines.append(
                f"  pruned {pruned.get('status')} ({_reason_text(pruned.get('reason'))}); "
                f"removed branches {pruned.get('removed_branch_count')}; "
                "path uses the pruned graph"
            )
        else:
            lines.append("  path uses the raw skeleton graph")
    warnings = _warnings(result, mask)
    if warnings:
        lines.append("WARNING: " + "; ".join(warnings))
    figure.text(
        0.01,
        0.985,
        "\n".join(lines),
        fontsize=7.5,
        va="top",
        family="monospace",
        bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
    )
    return lines


def _reason_text(reason: str | None) -> str:
    return reason if reason else "path available"


def _summary_text(summary: AxisSummary, pixel_size_um: float | None) -> str:
    if summary.status != "available":
        return f"{summary.status} ({summary.reason or 'no value'})"
    def fmt(value):
        return _value(value, pixel_size_um) if value is not None else "-"

    return (
        f"min {fmt(summary.minimum)} max {fmt(summary.maximum)} "
        f"mean {fmt(summary.mean)} median {fmt(summary.median)} n={summary.count}"
    )


def _value(value: float, pixel_size_um: float | None) -> str:
    text = f"{value:.2f} px"
    if pixel_size_um is not None:
        text += f" ({value * pixel_size_um:.2f} µm)"
    return text


def _warnings(result: ObjectResult, mask: np.ndarray) -> list[str]:
    warnings: list[str] = []
    frame = result.frame
    if frame.orientation_ambiguous:
        anisotropy = frame.pca_anisotropy
        warnings.append(
            f"orientation ambiguous (anisotropy {anisotropy:.3f} < 0.10)"
            if anisotropy is not None
            else "orientation ambiguous"
        )
    metrics = result.metrics
    if metrics.get("border_contact"):
        warnings.append("mask touches the image border")
    components = int(metrics.get("component_count") or 1)
    if components > 1:
        warnings.append(
            f"fragmented mask: {components} components; outer spans may cross gaps"
        )
    if result.skeleton is not None and result.skeleton.ignored_area_px2 > 0:
        total = (
            result.skeleton.selected_component_area_px2
            + result.skeleton.ignored_area_px2
        )
        warnings.append(
            f"skeleton path uses the largest component only; ignored area "
            f"{result.skeleton.ignored_area_px2 / total:.1%}"
        )
    for position, summary in enumerate(result.filtered_summaries):
        if summary.status == "unavailable":
            warnings.append(
                f"axis {result.profiles[position].axis_id} filtered statistics "
                f"unavailable ({summary.reason})"
            )
    return warnings


# --- profile and histogram figures ----------------------------------------


def _profile_figure(
    profile: SectionProfile,
    filter_result: FilterResult,
    result: ObjectResult,
    pixel_size_um: float | None,
) -> Figure:
    figure, axis = plt.subplots(figsize=(7.2, 3.6))
    values = np.asarray(profile.section_length_px, dtype=np.float64)
    offsets = np.asarray(profile.offsets_px, dtype=np.float64)
    finite = np.isfinite(values)
    # The line keeps every sampled position, so an empty section breaks it
    # instead of being bridged; markers are drawn only at finite samples.
    axis.plot(
        offsets,
        values,
        color="tab:blue",
        linewidth=1.0,
        label="unfiltered selected section length",
    )
    axis.plot(
        offsets[finite],
        values[finite],
        linestyle="none",
        marker="o",
        markersize=2.5,
        color="tab:blue",
    )
    markers = () if filter_result.coverage == "disabled" else MARKER_STYLES.items()
    for name, (marker, colour, label) in markers:
        mask = _marker_mask(name, filter_result, finite)
        if not mask.any():
            continue
        axis.plot(
            offsets[mask],
            values[mask],
            linestyle="none",
            marker=marker,
            color=colour,
            markersize=5,
            label=label,
        )
    axis.set_xlabel("scan offset (px)")
    axis.set_ylabel("selected section length (px)")
    axis.set_title(
        f"axis {profile.axis_id} unfiltered position profile "
        f"(step {profile.step_px:g} px; interval policy: {profile.section_interval_policy})"
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=6, loc="best")
    if pixel_size_um is not None:
        axis.text(
            0.01,
            0.98,
            f"scale {pixel_size_um:g} µm/px",
            transform=axis.transAxes,
            fontsize=7,
            va="top",
        )
    figure.tight_layout()
    return figure


def _marker_mask(name: str, filter_result: FilterResult, finite: np.ndarray) -> np.ndarray:
    if filter_result.coverage == "disabled":
        return np.zeros_like(finite, dtype=bool)
    if name == "excluded":
        return np.asarray(filter_result.excluded, dtype=bool) & finite
    if name == "long_run":
        return np.asarray(filter_result.long_run, dtype=bool) & finite
    if name == "uncertain":
        return np.asarray(filter_result.uncertain, dtype=bool) & finite
    return finite & ~np.asarray(filter_result.assessable, dtype=bool)


def _histogram_figure(
    profile: SectionProfile, result: ObjectResult, pixel_size_um: float | None
) -> Figure:
    edges, counts, missing = histogram(profile.section_length_px)
    figure, axis = plt.subplots(figsize=(6.0, 3.6))
    if edges is None:
        axis.text(0.5, 0.5, "no finite sections", ha="center", va="center")
        axis.set_axis_off()
        return figure
    if edges.size == 2:
        centre = (edges[0] + edges[1]) / 2.0
        axis.bar([centre], counts, width=(edges[1] - edges[0]), align="center")
    else:
        axis.stairs(counts, edges, fill=True)
    axis.set_xlabel("unfiltered selected section length (px)")
    axis.set_ylabel("sections")
    axis.set_title(
        f"axis {profile.axis_id} section length distribution "
        f"(n={int(counts.sum())}, step {profile.step_px:g} px)\n"
        f"interval policy: {profile.section_interval_policy}"
    )
    axis.text(
        0.99,
        0.97,
        f"missing sections: {missing}\nbins: {int(counts.size)}",
        transform=axis.transAxes,
        fontsize=7,
        ha="right",
        va="top",
    )
    if pixel_size_um is not None:
        axis.text(
            0.01,
            0.97,
            f"scale {pixel_size_um:g} µm/px",
            transform=axis.transAxes,
            fontsize=7,
            va="top",
        )
    figure.tight_layout()
    return figure
