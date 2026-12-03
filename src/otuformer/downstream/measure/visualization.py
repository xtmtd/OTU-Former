"""Original-coordinate overlays, position profiles and span histograms.

Figures never replace tables: every plotted value also lives in ``sections.csv``.
A figure failure is recorded per figure and never hides completed measurements.
"""

from __future__ import annotations

import math
from dataclasses import replace
from functools import cache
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
MAXIMUM_BINS = 64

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
        "diagnostics.png",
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
    # Evaluate inside the figure error boundary, and share only within this object.
    @cache
    def outline():
        return _outline_segments(mask)

    outcomes: list[PlotOutcome] = []
    outcomes.append(
        _render_figure(
            out_dir / OVERLAY_FILE,
            lambda: _overlay_figure(photo, mask, result, pixel_size_um, outline=outline()),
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
    outcomes.append(_render_figure(out_dir / 'diagnostics.png',
        lambda: _diagnostics_figure(photo, mask, result, pixel_size_um, outline=outline()),
        diagnostics=_diagnostic_metadata(result)))
    return tuple(outcomes)


def _diagnostic_metadata(result):
    joint = result.joint
    record = {'object_key': result.ref.object_key, 'figure': 'diagnostics',
        'interval_policy': result.profiles[0].section_interval_policy,
        'cross_axis_policy': joint.policy if joint else None,
        'methods': {'low': 'scott_kde_512_check1.25', 'high': 'smoothed_histogram_64_128_sigma1_2'},
        'guards': {'minimum_finite': 20, 'cutoff_range_fraction': .05, 'minimum_jaccard': .95,
                   'high_max_fraction': .15, 'high_max_run_span_fraction': .10},
        'support_counts': joint.support_counts if joint else None,
        'retained_count': joint.retained_count if joint else None,
        'evidence_join': {'object_key': result.ref.object_key,
            'path': 'diagnostics.section_diagnostics',
            'full_masks': {'requires': '--save-sections',
                'original': {'sections': 'sections.csv', 'intervals': 'section_intervals.jsonl'},
                'joint': {'sections': 'joint_sections.csv', 'intervals': 'joint_intervals.jsonl'},
                'tail_masks': 'tail_runs.jsonl', 'support_pixel_codes': 'joint_support.jsonl'}},
        'sources': {}}
    for source, profiles, screens, filters in (
        ('original', result.profiles, result.screens, result.filters),
        ('joint', joint.profiles if joint else (), result.joint_screens, joint.filters if joint else ())):
        axes = []
        for profile, screen, continuity in zip(profiles, screens, filters):
            axis = {'axis_id': profile.axis_id, 'step_px': profile.step_px,
                'continuity_coverage': continuity.coverage,
                'continuity_excluded_count': int(continuity.excluded.sum()),
                'continuity_low_overlap_count': int((continuity.excluded & screen.low.excluded).sum()),
                'continuity_high_overlap_count': int((continuity.excluded & screen.high.excluded).sum()),
                'low_high_overlap_count': int((screen.low.excluded & screen.high.excluded).sum()),
                'screened_excluded_count': int(screen.excluded.sum()),
                'all_three_excluded_count': int((continuity.excluded & screen.low.excluded & screen.high.excluded).sum()),
                'any_two_or_more_excluded_count': int(((continuity.excluded.astype(int)
                    + screen.low.excluded.astype(int) + screen.high.excluded.astype(int)) > 1).sum())}
            for side in ('low', 'high'):
                tail = getattr(screen, side)
                axis[side] = {'status': tail.status, 'reason': tail.reason,
                    'ratio': tail.diagnostics.get('valley_ratio_limit'),
                    'cutoff_px': tail.cutoff_px, 'check_cutoff_px': tail.check_cutoff_px,
                    'candidate_count': int(tail.candidate.sum()), 'excluded_count': int(tail.excluded.sum())}
            axes.append(axis)
        record['sources'][source] = axes
    return record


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
    existing_figures = set(plt.get_fignums())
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
        # A builder can fail after creating figures but before returning one.
        for number in set(plt.get_fignums()) - existing_figures:
            plt.close(number)


def histogram(values: np.ndarray) -> tuple[np.ndarray | None, np.ndarray, int]:
    """Bounded display bins independent of numerical density decisions."""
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
    bins = min(MAXIMUM_BINS, max(1, finite.size // 2))
    edges = np.linspace(low, high, bins + 1)
    if np.any(np.diff(edges) <= 0):
        edges = np.array([low - .5, high + .5], dtype=np.float64)
    counts, _ = np.histogram(finite, bins=edges)
    return edges, counts, missing


def _tail_profile_artists(axis, profile, result):
    position = profile.axis_id - 1
    if position < len(result.screens):
        screen = result.screens[position]
        for side, color, marker in (('low', 'tab:orange', 'v'), ('high', 'tab:red', '^')):
            tail = getattr(screen, side)
            for mask, style, label in ((tail.candidate, marker, 'candidate'), (tail.excluded, 'x', 'excluded')):
                if mask.any():
                    axis.plot(profile.offsets_px[mask], profile.section_length_px[mask], linestyle='none',
                              marker=style, color=color, label=f'original {side} {label}')
            if tail.cutoff_px is not None:
                axis.axhline(tail.cutoff_px, color=color, linestyle='--', alpha=.5, label=f'{side} cutoff ({tail.reason}; ratio {tail.diagnostics.get("valley_ratio_limit")})')
                if tail.check_cutoff_px is not None and tail.check_cutoff_px != tail.cutoff_px:
                    axis.axhline(tail.check_cutoff_px, color=color, linestyle=':', alpha=.5, label=f'{side} check cutoff')
    joint = result.joint
    if joint and position < len(joint.profiles):
        p = joint.profiles[position]
        axis.plot(p.offsets_px, p.section_length_px, color='tab:purple', alpha=.7, label='joint raw')
        continuity = joint.filters[position].excluded
        if continuity.any():
            axis.plot(p.offsets_px[continuity], p.section_length_px[continuity], linestyle='none',
                      marker='x', color='tab:purple', label='joint continuity excluded')
        for side, color in (('low', 'tab:orange'), ('high', 'tab:red')):
            tail = getattr(result.joint_screens[position], side)
            if tail.candidate.any():
                axis.plot(p.offsets_px[tail.candidate], p.section_length_px[tail.candidate],
                          linestyle='none', marker='s', color=color, label=f'joint {side} candidate')
            if tail.excluded.any():
                axis.plot(p.offsets_px[tail.excluded], p.section_length_px[tail.excluded],
                          linestyle='none', marker='+', color=color, label=f'joint {side} excluded')
            if tail.cutoff_px is not None:
                axis.axhline(tail.cutoff_px, color=color, linestyle='-.', alpha=.4, label=f'joint {side} cutoff')
            if tail.check_cutoff_px is not None and tail.check_cutoff_px != tail.cutoff_px:
                axis.axhline(tail.check_cutoff_px, color=color, linestyle=':', alpha=.4,
                             label=f'joint {side} check cutoff')


def _tail_histogram_artists(axis, profile, result):
    position = profile.axis_id - 1
    density_axis = None
    sources = [('original', profile, result.screens[position])] if position < len(result.screens) else []
    if result.joint and position < len(result.joint.profiles):
        sources.append(('joint', result.joint.profiles[position], result.joint_screens[position]))
    for source, p, screen in sources:
        if source == 'joint':
            edges, counts, _ = histogram(p.section_length_px)
            if edges is not None:
                axis.stairs(counts, edges, color='tab:purple', label='joint counts')
        for side, color in (('low', 'tab:orange'), ('high', 'tab:red')):
            tail = getattr(screen, side)
            if tail.cutoff_px is not None:
                axis.axvline(tail.cutoff_px, color=color, linestyle='--', label=f'{source} {side} cutoff; {tail.reason}')
                if tail.check_cutoff_px is not None and tail.check_cutoff_px != tail.cutoff_px:
                    axis.axvline(tail.check_cutoff_px, color=color, linestyle=':', label=f'{source} {side} check cutoff')
                for mask, alpha, name in ((tail.candidate, .10, 'candidate'), (tail.excluded, .22, 'excluded')):
                    if mask.any():
                        data = p.section_length_px[mask]
                        axis.axvspan(float(data.min()), float(data.max()), color=color, alpha=alpha,
                                     label=f'{source} {side} {name} n={int(mask.sum())}')
            primary = tail.diagnostics.get('primary')
            if primary and density_axis is None:
                density_axis = axis.twinx()
                density_axis.set_ylabel('normalized density (low KDE / high histogram)')
            if primary:
                for fit_name, style in (('primary', '-'), ('check', ':')):
                    fit = tail.diagnostics.get(fit_name)
                    if fit:
                        method = fit.get('method', 'scott_kde')
                        density_axis.plot(fit['grid'], fit['density'],
                            color=color if side == 'high' else 'black' if source == 'original' else 'tab:purple',
                            linestyle=style, alpha=.5, label=f'{source} {side} {method} {fit_name}')
    if density_axis is not None:
        density_axis.legend(fontsize=5, loc='upper right')
    if sources:
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(handles, labels, fontsize=5)


def _diagnostics_figure(photo, mask, result, pixel_size_um, *, outline=None):
    from matplotlib.colors import ListedColormap
    joint = result.joint
    has_joint = joint is not None and joint.policy in {'either', 'both'}
    rows = 3 if has_joint else 2
    figure, grid = plt.subplots(rows, 3, figsize=(15, 5*rows), squeeze=False)
    height, width = mask.shape
    extent = (0, width, height, 0)
    if outline is None:
        outline = _outline_segments(mask)
    for axis in grid.flat[:-2]:
        axis.imshow(photo if photo is not None else mask, extent=extent, cmap='gray', alpha=.8)
        axis.add_collection(LineCollection(outline, colors='cyan', linewidths=.5))
        axis.set(xlim=(0,width), ylim=(height,0), aspect='equal')
    sources = [('original', result.profiles, result.screens)]
    if has_joint:
        sources.append(('joint', joint.profiles, result.joint_screens))
    for row, (source, profiles, screens) in enumerate(sources):
        grid[row,0].set_title(f'{source}: max / median representatives')
        for position in range(2):
            axis = grid[row,position+1]
            axis.set_title(f'{source} axis {position+1}: candidates / exclusions')
            if position >= len(profiles):
                axis.text(.5,.5, joint.derived_reason or joint.derived_status, transform=axis.transAxes,ha='center')
                continue
            p, screen = profiles[position], screens[position]
            for side, color, style in (('low','tab:orange','-'),('high','tab:red','-.')):
                tail = getattr(screen,side)
                for excluded, width_line in ((False,.6),(True,1.8)):
                    ids = np.flatnonzero(tail.excluded if excluded else tail.candidate & ~tail.excluded)
                    segments=[]
                    for index in ids:
                        if p.section_interval_policy == 'outer-span':
                            axis.plot(*p.endpoints_xy[index].T, color=color, linestyle='--', lw=.4, alpha=.5)
                            intervals = p.intervals_px[index]
                            u,v=result.frame.vectors_xy[p.axis_id-1],result.frame.vectors_xy[2-p.axis_id]
                            for a,b in intervals:
                                segments.append(np.array([result.frame.centroid_xy+a*u+p.offsets_px[index]*v,
                                                          result.frame.centroid_xy+b*u+p.offsets_px[index]*v]))
                        else:
                            segments.append(p.endpoints_xy[index])
                    if segments:
                        axis.add_collection(LineCollection(segments,colors=color,linewidths=width_line,linestyles=style,
                            label=f'{side} {"excluded" if excluded else "candidate"}: {len(ids)}'))
                axis.text(.02,.02 if side=='low' else .08,f'{side}: {tail.status} / {tail.reason}; ratio {tail.diagnostics.get("valley_ratio_limit", "off")}',transform=axis.transAxes,fontsize=6,bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'})
            if p.section_interval_policy=='outer-span':
                axis.text(.02,.96,'dashed: measurement span; solid: actual foreground',transform=axis.transAxes,fontsize=6,va='top')
            if axis.get_legend_handles_labels()[0]:axis.legend(fontsize=6)
            summary=screen.summary
            if summary.status=='available':
                for index,label,color in ((summary.max_index,'screened max','lime'),(summary.median_index,'median representative','magenta')):
                    if index is not None:
                        grid[row,0].plot(*p.endpoints_xy[index].T,color=color,lw=1.1,label=f'a{position+1} {label}')
            grid[row,0].text(.02,.02+position*.07,f'a{position+1} screened: {_summary_text(summary,pixel_size_um)}',transform=grid[row,0].transAxes,fontsize=6,bbox={'facecolor':'white','alpha':.9,'edgecolor':'none'})
        if grid[row,0].get_legend_handles_labels()[0]:grid[row,0].legend(fontsize=6)
    support = grid[-1,0]
    support.set_title('joint support: '+(joint.support_status if joint else 'unavailable'))
    if joint and joint.support_codes is not None:
        x,y=joint.support_origin_xy;h,w=joint.support_codes.shape
        support.imshow(np.ma.masked_where(joint.support_codes==0,joint.support_codes),extent=(x,x+w,y+h,y),
                       cmap=ListedColormap(['white','green','purple','violet','dimgray']),vmin=0,vmax=4,alpha=.5)
        # Non-color encodings keep conflict classes distinguishable.
        for code,marker,color in ((2,'.','purple'),(3,'+','purple'),(4,'x','dimgray')):
            rr,cc=np.nonzero(joint.support_codes==code)
            stride=max(1,len(rr)//2000)
            support.scatter(cc[::stride]+x+.5,rr[::stride]+y+.5,s=2,marker=marker,c=color,label={2:'axis1 only',3:'axis2 only',4:'both secondary'}[code])
        if support.get_legend_handles_labels()[0]:support.legend(fontsize=6)
    else:
        support.text(.5,.5,joint.support_reason if joint else 'unavailable',transform=support.transAxes,ha='center')
    for axis in grid.flat[-2:]:
        axis.set_aspect('equal')
        axis.set_axis_off()
    grid[-1,1].text(.02,.95,'Low/high: sampled sections, not filled anatomical regions.\nOrange low; red dash-dot high. Thick = excluded; thin = candidate.\nSupport: green both selected; purple conflict; gray both secondary.\nAll masks/axes original; no anatomical inference.',va='top',fontsize=8)
    figure.suptitle(f'object {result.ref.object_key}\ninterval policy: {result.profiles[0].section_interval_policy}; cross-axis: {joint.policy if joint else "unavailable"}',fontsize=9)
    figure.tight_layout(rect=(0,0,1,.95))
    return figure


# --- overlays --------------------------------------------------------------


def _overlay_figure(
    photo: np.ndarray | None,
    mask: np.ndarray,
    result: ObjectResult,
    pixel_size_um: float | None,
    *,
    outline: np.ndarray | None = None,
) -> Figure:
    if outline is None:
        outline = _outline_segments(mask)
    filtering = any(f.coverage != 'disabled' for f in result.filters)
    tails = any(s.low.status != 'disabled' or s.high.status != 'disabled' for s in result.screens)
    stages = [('raw', 'raw sections')]
    if filtering:
        stages.append(('filtered', 'continuity-only: short-local-upward-excursion'))
    if tails:
        stages.append(('screened', 'screened: enabled continuity + low/high'))
    sources = [('original', '', result)]
    joint = result.joint
    if joint and joint.policy in {'either', 'both'}:
        sources.append(('joint', 'joint_', replace(result, profiles=joint.profiles,
            filters=joint.filters, raw_summaries=joint.raw_summaries,
            filtered_summaries=joint.filtered_summaries, screens=result.joint_screens)))
    figure = plt.figure(figsize=(7.4 * len(stages), 3.4 + 8.6 * len(sources)))
    layout = figure.add_gridspec(1 + 2*len(sources) + 1, len(stages),
        height_ratios=[2.7] + [5.8, 2.8]*len(sources) + [.7],
        left=.04, right=.98, bottom=.02, top=.98, wspace=.12, hspace=.12)
    grid = np.array([[figure.add_subplot(layout[1+2*r, c]) for c in range(len(stages))]
                     for r in range(len(sources))])
    height, width = mask.shape
    handles = []
    for row, (source, prefix, view) in enumerate(sources):
        for col, (kind, title) in enumerate(stages):
            axis = grid[row, col]
            summaries = (tuple(s.summary for s in view.screens) if kind == 'screened'
                         else view.filtered_summaries if kind == 'filtered' else view.raw_summaries)
            _draw_panel(axis, photo, mask, view, pixel_size_um, summaries=summaries,
                        metric_prefix=prefix + kind, outline=outline)
            axis.set(xlim=(0, width), ylim=(height, 0), aspect='equal')
            axis.set_title(f'{source} | {title}', fontsize=9)
            lines = []
            for position, summary in enumerate(summaries):
                axis_id = view.profiles[position].axis_id
                lines.append(f'a{axis_id}_{prefix}{kind}_*:\n  '
                             + _summary_text(summary, pixel_size_um).replace(' median ', '\n  median '))
                if kind == 'screened':
                    screen = view.screens[position]
                    lines.append(f'a{axis_id} low: {screen.low.reason} excluded={int(screen.low.excluded.sum())}; '
                                 f'\n   high: {screen.high.reason} excluded={int(screen.high.excluded.sum())}')
            if not summaries:
                lines.append(f'unavailable: {joint.derived_reason or joint.derived_status}')
            statistics = layout[2+2*row, col].get_position(figure)
            image_bounds = axis.get_position()
            figure.text((image_bounds.x0 + image_bounds.x1)/2, statistics.y1, '\n'.join(lines),
                        fontsize=8, va='top', ha='center', multialignment='left', family='monospace')
            if not handles:
                handles = axis.get_legend_handles_labels()
            if axis.get_legend() is not None:
                axis.get_legend().remove()
    _figure_text(figure, result, pixel_size_um, mask)
    # Statistics and shared legend each own a layout row, independent of image aspect.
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
    summaries: tuple[AxisSummary, ...],
    metric_prefix: str,
    outline: np.ndarray,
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
        summary_index = summaries[position]
        if summary_index.status != 'available':
            continue
        drawn: set[tuple[int, float]] = set()
        for kind, index in (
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
                gid=f'a{axis_id}_{metric_prefix}_max',
            )
            axis.annotate(
                f"{kind} a{axis_id}",
                (endpoints[0, 0], endpoints[0, 1]),
                fontsize=7,
                color="tab:red",
                bbox={'facecolor': 'white', 'alpha': .8, 'edgecolor': 'none', 'pad': 1},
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
                gid=f'a{axis_id}_{metric_prefix}_median',
            )
            axis.annotate(
                "median representative",
                (endpoints[1, 0], endpoints[1, 1]),
                fontsize=7,
                color="tab:olive",
                bbox={'facecolor': 'white', 'alpha': .8, 'edgecolor': 'none', 'pad': 1},
            )
    axis.plot(centroid[0], centroid[1], marker="+", color="black", markersize=10)
    if result.skeleton is not None:
        _draw_skeleton(axis, result)
    if axis.get_legend_handles_labels()[0]:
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
    joint = result.joint
    lines.append(f'cross-axis: {joint.policy if joint else "unavailable"}; '
                 f'support: {joint.support_status if joint else "unavailable"}; '
                 f'derived: {joint.derived_status if joint else "unavailable"}')
    if joint and joint.support_counts is not None:
        lines.append(f'support counts (both / axis1 / axis2 / neither): {joint.support_counts}; retained={joint.retained_count}')
    if joint and joint.policy == 'diagnose':
        lines.append('diagnose: support only; no joint measurement. See diagnostics.png for conflicts.')
    lines.append('CSV prefixes below identify metrics.csv columns: max / mean / median in px (and um when calibrated).')
    lines.append('raw = no section exclusion; filtered = continuity only; screened = enabled continuity + low/high union.')
    lines.append('Red: actual max; olive dotted: median-nearest section (not the numerical median length). Mean: text only.')
    for position, profile in enumerate(result.profiles):
        stats = result.filters[position]
        finite = int(np.isfinite(profile.section_length_px).sum())
        lines.append(f'a{profile.axis_id} original assessment {stats.coverage} {int(stats.assessable.sum())}/{finite}; '
                     f'continuity excluded={int(stats.excluded.sum())}; span '
                     + _value(float(result.frame.spans_px[profile.axis_id-1]), pixel_size_um))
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
        f"max {fmt(summary.maximum)} "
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


def _legend_below(figure: Figure) -> None:
    handles, labels = [], []
    for axis in figure.axes:
        new_handles, new_labels = axis.get_legend_handles_labels()
        for handle, label in zip(new_handles, new_labels):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
        if axis.get_legend() is not None:
            axis.get_legend().remove()
    rows = math.ceil(len(labels)/2)
    band = .22*rows + .25 if labels else .1
    height = 4.2 + band
    figure.set_size_inches(10., height)
    figure.subplots_adjust(left=.09, right=.89, top=1-.6/height, bottom=(band+.6)/height)
    if handles:
        figure.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .02/height),
                      ncol=2, fontsize=6, framealpha=.95)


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
    _tail_profile_artists(axis, profile, result)
    axis.set_xlabel("scan offset (px)")
    axis.set_ylabel("selected section length (px)")
    axis.set_title(
        f"axis {profile.axis_id} unfiltered position profile "
        f"(step {profile.step_px:g} px; interval policy: {profile.section_interval_policy})"
    )
    axis.grid(alpha=0.25)
    if pixel_size_um is not None:
        axis.text(
            0.01,
            0.98,
            f"scale {pixel_size_um:g} µm/px",
            transform=axis.transAxes,
            fontsize=7,
            va="top",
        )
    _legend_below(figure)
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
    _tail_histogram_artists(axis, profile, result)
    _legend_below(figure)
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
    return figure
