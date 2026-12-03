"""Single-pass short-local-upward-excursion filtering of selected section lengths.

The rule is an auditable engineering heuristic: it excludes whole sections whose
selected length rises briefly above a local, including-sample median baseline. It does
not identify appendages, repair masks or re-estimate axes.
"""

from __future__ import annotations

import math

import numpy as np

from .geometry import summarize_sections
from .records import (
    COVERAGE_COMPLETE,
    COVERAGE_DISABLED,
    COVERAGE_NONE,
    COVERAGE_PARTIAL,
    AxisSummary,
    FilterResult,
    SectionProfile,
)

MINIMUM_REFERENCE = 5
MINIMUM_RETAINED = 5
MAD_SCALE = 1.4826
AMPLITUDE_FLOOR_PX = 2.0

REASON_EMPTY = "empty_section"
REASON_UNASSESSABLE = "unassessable_insufficient_reference"
REASON_EXCLUDED = "excluded_short_upward_excursion"
REASON_LONG_RUN = "retained_long_candidate_run"
REASON_UNCERTAIN = "uncertain_boundary_or_support"
REASON_RETAINED = "retained_non_candidate"

FILTERED_DISABLED = "filter_disabled"
FILTERED_NO_ASSESSABLE = "no_assessable_sections"
FILTERED_TOO_FEW = "too_few_retained_sections"
FILTERED_BELOW_HALF = "retained_fraction_below_half"


def _finite_runs(finite: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive index runs of consecutive finite samples."""
    runs: list[tuple[int, int]] = []
    start = None
    for index, value in enumerate(finite):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, len(finite) - 1))
    return runs


def _candidate_runs(candidate: np.ndarray) -> list[tuple[int, int]]:
    return _finite_runs(candidate)


def filter_profile(
    profile: SectionProfile,
    *,
    mode: str,
    window_fraction: float,
    mad_multiplier: float,
    max_excursion_fraction: float,
) -> FilterResult:
    """Classify every sampled section once from the unchanged original curve."""
    values = np.asarray(profile.section_length_px, dtype=np.float64)
    offsets = np.asarray(profile.offsets_px, dtype=np.float64)
    count = values.size
    finite = np.isfinite(values)

    if mode == "none":
        return FilterResult(
            assessable=np.zeros(count, dtype=bool),
            candidate=np.zeros(count, dtype=bool),
            excluded=np.zeros(count, dtype=bool),
            long_run=np.zeros(count, dtype=bool),
            uncertain=np.zeros(count, dtype=bool),
            reference_count=np.zeros(count, dtype=int),
            median_px=np.full(count, np.nan),
            threshold_px=np.full(count, np.nan),
            coverage=COVERAGE_DISABLED,
            reasons=tuple(
                (REASON_EMPTY,) if not value else () for value in finite
            ),
        )
    if mode != "continuity":
        raise ValueError(f"unknown section filter mode: {mode!r}")
    for name, value in (
        ("window_fraction", window_fraction),
        ("max_excursion_fraction", max_excursion_fraction),
    ):
        if not (np.isfinite(value) and 0 < value <= 1):
            raise ValueError(f"{name} must be in (0, 1]: {value!r}")
    if not (np.isfinite(mad_multiplier) and mad_multiplier > 0):
        raise ValueError(f"mad_multiplier must be finite and positive: {mad_multiplier!r}")

    support_span = float(profile.support_span_px)
    half_window = window_fraction * support_span / 2.0
    maximum_run = max_excursion_fraction * support_span

    reference_count = np.zeros(count, dtype=int)
    median = np.full(count, np.nan)
    threshold = np.full(count, np.nan)
    assessable = np.zeros(count, dtype=bool)
    candidate = np.zeros(count, dtype=bool)

    for start, end in _finite_runs(finite):
        run_offsets = offsets[start : end + 1]
        low = np.searchsorted(run_offsets, run_offsets - half_window, side="left")
        high = np.searchsorted(run_offsets, run_offsets + half_window, side="right")
        counts = high - low
        reference_count[start : end + 1] = counts
        for position in np.nonzero(counts >= MINIMUM_REFERENCE)[0]:
            index = start + int(position)
            window = values[start + low[position] : start + high[position]]
            centre = float(np.median(window))
            mad = float(np.median(np.abs(window - centre)))
            limit = max(mad_multiplier * MAD_SCALE * mad, AMPLITUDE_FLOOR_PX)
            median[index] = centre
            threshold[index] = limit
            assessable[index] = True
            candidate[index] = bool(values[index] - centre > limit)

    excluded = np.zeros(count, dtype=bool)
    long_run = np.zeros(count, dtype=bool)
    uncertain = np.zeros(count, dtype=bool)
    for start, end in _candidate_runs(candidate):
        left = start - 1
        right = end + 1
        supported = (
            left >= 0
            and right < count
            and bool(finite[left])
            and bool(assessable[left])
            and not bool(candidate[left])
            and bool(finite[right])
            and bool(assessable[right])
            and not bool(candidate[right])
        )
        extent = float(offsets[end] - offsets[start]) + float(profile.step_px)
        if supported and extent <= maximum_run:
            excluded[start : end + 1] = True
        else:
            if extent > maximum_run:
                long_run[start : end + 1] = True
            if not supported:
                uncertain[start : end + 1] = True

    reasons: list[tuple[str, ...]] = []
    for index in range(count):
        if not finite[index]:
            reasons.append((REASON_EMPTY,))
            continue
        if not assessable[index]:
            reasons.append((REASON_UNASSESSABLE,))
            continue
        if excluded[index]:
            reasons.append((REASON_EXCLUDED,))
            continue
        if candidate[index]:
            collected: list[str] = []
            if long_run[index]:
                collected.append(REASON_LONG_RUN)
            if uncertain[index]:
                collected.append(REASON_UNCERTAIN)
            reasons.append(tuple(collected))
            continue
        reasons.append((REASON_RETAINED,))

    finite_count = int(finite.sum())
    assessable_count = int(assessable.sum())
    if finite_count == 0 or assessable_count == 0:
        coverage = COVERAGE_NONE
    elif assessable_count == finite_count:
        coverage = COVERAGE_COMPLETE
    else:
        coverage = COVERAGE_PARTIAL
    return FilterResult(
        assessable=assessable,
        candidate=candidate,
        excluded=excluded,
        long_run=long_run,
        uncertain=uncertain,
        reference_count=reference_count,
        median_px=median,
        threshold_px=threshold,
        coverage=coverage,
        reasons=tuple(reasons),
    )


def profile_summaries(
    profile: SectionProfile, result: FilterResult
) -> tuple[AxisSummary, AxisSummary]:
    """Raw and filtered summaries over the same policy-selected section values."""
    raw = summarize_sections(profile)
    values = np.asarray(profile.section_length_px, dtype=np.float64)
    finite = np.isfinite(values)
    finite_count = int(finite.sum())
    if result.coverage == COVERAGE_DISABLED:
        filtered = AxisSummary(
            status="disabled", reason=FILTERED_DISABLED, count=0
        )
        return raw, filtered
    if int(result.assessable.sum()) == 0:
        return raw, AxisSummary(
            status="unavailable", reason=FILTERED_NO_ASSESSABLE, count=0
        )
    keep = finite & ~np.asarray(result.excluded, dtype=bool)
    retained = int(keep.sum())
    if retained < MINIMUM_RETAINED:
        return raw, AxisSummary(
            status="unavailable", reason=FILTERED_TOO_FEW, count=retained
        )
    if retained < math.ceil(0.5 * finite_count):
        return raw, AxisSummary(
            status="unavailable", reason=FILTERED_BELOW_HALF, count=retained
        )
    return raw, summarize_sections(profile, keep=keep)


def _tail_spatial_ok(profile, proposed, side):
    finite = np.isfinite(profile.section_length_px)
    offsets = profile.offsets_px
    lower, upper = profile.support_lower_px, profile.support_upper_px
    if side == "low":
        central = finite & (offsets >= lower + .3 * (upper-lower)) & (offsets <= lower + .7 * (upper-lower))
        return bool(central.any() and proposed[central].sum() <= .2 * central.sum())
    if proposed.sum() > .15 * finite.sum():
        return False
    runs = _candidate_runs(proposed)
    return bool(runs) and all(
        start > 0 and end + 1 < len(finite) and finite[start-1] and finite[end+1]
        and not proposed[start-1] and not proposed[end+1]
        and offsets[end]-offsets[start]+profile.step_px <= .1*(upper-lower)
        for start, end in runs
    )


def _high_histogram_proposals(profile, ratio, bins):
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    values = np.asarray(profile.section_length_px)
    finite = np.isfinite(values)
    data = values[finite]
    edges = np.linspace(data.min(), data.max(), bins+1)
    if not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
        raise FloatingPointError('unrepresentable_histogram_edges')
    counts, edges = np.histogram(data, bins=edges)
    grid = (edges[:-1] + edges[1:]) / 2
    smoothed = gaussian_filter1d(counts.astype(float), bins/64, mode='nearest')
    peaks = find_peaks(smoothed, prominence=max(.03*smoothed.max(), .5))[0].tolist()
    if smoothed[0] > smoothed[1]:
        peaks.insert(0, 0)
    if smoothed[-1] > smoothed[-2]:
        peaks.append(bins-1)
    diagnostics = {'method': 'smoothed_histogram', 'bins': bins, 'sigma_bins': bins/64,
        'boundary_mode': 'nearest', 'grid': grid.tolist(),
        'density': (smoothed/smoothed.max()).tolist(), 'peaks': peaks, 'valleys': []}
    proposal = None
    if len(peaks) >= 2:
        left, right = peaks[-2:]
        valley = smoothed[left:right+1]
        minima = np.flatnonzero(np.isclose(valley, valley.min(), rtol=1e-6, atol=1e-9))
        index = left + int(minima[len(minima)//2])
        depth = float(smoothed[index]/min(smoothed[left], smoothed[right]))
        cutoff = float(grid[index])
        diagnostics['valleys'].append({'side': 'high', 'index': index, 'ratio': depth})
        if left < index < right and cutoff > .65*data.max() and depth <= ratio:
            proposal = {'cutoff': cutoff, 'mask': finite & (values > cutoff)}
    return {'high': proposal, 'diagnostics': diagnostics}


def _density_proposals(profile, low_ratio, high_ratio, bandwidth_scale):
    from scipy.signal import find_peaks
    from scipy.stats import gaussian_kde

    values = np.asarray(profile.section_length_px)
    finite = np.isfinite(values)
    data = values[finite]
    kde = gaussian_kde(data)
    kde.set_bandwidth(kde.scotts_factor() * bandwidth_scale)
    grid = np.linspace(data.min(), data.max(), 512)
    density = kde(grid)
    density /= density.max()
    peaks = find_peaks(density, prominence=.03)[0].tolist()
    if density[0] > density[1]:
        peaks.insert(0, 0)
    if density[-1] > density[-2]:
        peaks.append(len(density)-1)
    out = {"low": None, "high": None, "diagnostics": {
        "grid": grid.tolist(), "density": density.tolist(),
        "method": "scott_kde", "bandwidth_factor": float(kde.factor), "peaks": peaks,
        "valleys": [],
    }}
    if len(peaks) < 2:
        return out
    for side, ratio, pair in (("low", low_ratio, peaks[:2]), ("high", high_ratio, peaks[-2:])):
        if ratio is None:
            continue
        left, right = pair
        valley = density[left:right+1]
        minima = np.flatnonzero(valley == valley.min())
        index = left + int(minima[len(minima)//2])
        depth = float(density[index] / min(density[left], density[right]))
        cutoff = float(grid[index])
        out["diagnostics"]["valleys"].append({"side": side, "index": index, "ratio": depth})
        positioned = grid[left] < .2*data.max() if side == "low" else cutoff > .65*data.max()
        if left < index < right and positioned and depth <= ratio:
            mask = finite & (values < cutoff if side == "low" else values > cutoff)
            out[side] = {"cutoff": cutoff, "mask": mask}
    return out


def _combine_tail(profile, side, primary, check, diagnostics):
    from .records import TailDecision

    empty = np.zeros(len(profile.offsets_px), bool)
    p = primary["mask"] if primary is not None else empty.copy()
    c = check["mask"] if check is not None else empty.copy()
    candidate = p | c
    excluded = empty.copy()
    cutoff = primary["cutoff"] if primary is not None else check["cutoff"] if check is not None else None
    check_cutoff = check["cutoff"] if check is not None else None
    source = "union" if primary is not None and check is not None else "primary" if primary is not None else "check" if check is not None else "none"
    reason = "no_tail" if source == "none" else source + "_only"
    if source == "union":
        values = profile.section_length_px
        span = float(np.ptp(values[np.isfinite(values)]))
        jaccard = float((p & c).sum() / max(1, candidate.sum()))
        stable = abs(primary["cutoff"] - check["cutoff"]) <= .05*span and jaccard >= .95
        spatial = _tail_spatial_ok(profile, p, side) and _tail_spatial_ok(profile, c, side)
        diagnostics = dict(diagnostics, jaccard=jaccard, stable=stable, spatial_ok=spatial)
        reason = "unstable_bandwidth" if not stable else "spatial_safeguard" if not spatial else "stable_consensus"
        if stable and spatial:
            excluded = p & c
    return TailDecision("assessable", reason, cutoff, check_cutoff, source, p, c, candidate, excluded, diagnostics)


def tail_decisions(profile, *, low_ratio, high_ratio):
    from .records import TailDecision

    for value in (low_ratio, high_ratio):
        if value is not None and not (np.isfinite(value) and 0 < value < 1):
            raise ValueError("valley ratios must be finite in (0, 1)")
    values = profile.section_length_px
    data = values[np.isfinite(values)]
    reason = "insufficient_finite_samples" if len(data) < 20 else "constant_values" if np.ptp(data) == 0 else None
    results = []
    for side, ratio in (("low", low_ratio), ("high", high_ratio)):
        side_reason = reason
        first = check = None
        if ratio is not None and side_reason is None:
            try:
                if side == 'low':
                    first = _density_proposals(profile, ratio, None, 1.)
                    check = _density_proposals(profile, ratio, None, 1.25)
                else:
                    first = _high_histogram_proposals(profile, ratio, 64)
                    check = _high_histogram_proposals(profile, ratio, 128)
            except np.linalg.LinAlgError:
                side_reason = 'singular_density'
            except FloatingPointError as exc:
                if side != 'high' or str(exc) != 'unrepresentable_histogram_edges':
                    raise
                side_reason = 'unrepresentable_histogram_edges'
        if ratio is None or side_reason is not None:
            masks = [np.zeros(len(values), bool) for _ in range(4)]
            results.append(TailDecision("disabled" if ratio is None else "unavailable",
                                        "disabled" if ratio is None else side_reason,
                                        None, None, "none", *masks, {"valley_ratio_limit": ratio}))
        else:
            results.append(_combine_tail(profile, side, first[side], check[side], {
                "primary": first["diagnostics"], "check": check["diagnostics"], "valley_ratio_limit": ratio,
            }))
    return tuple(results)


def screen_profile(profile, continuity, *, low_ratio, high_ratio):
    from .records import ScreenResult

    low, high = tail_decisions(profile, low_ratio=low_ratio, high_ratio=high_ratio)
    finite = np.isfinite(profile.section_length_px)
    excluded = continuity.excluded | low.excluded | high.excluded
    keep = finite & ~excluded
    count = int(keep.sum())
    enabled = continuity.coverage != COVERAGE_DISABLED or low_ratio is not None or high_ratio is not None
    assessable = continuity.assessable.any() or low.status == "assessable" or high.status == "assessable"
    if not enabled:
        summary = AxisSummary("disabled", "screen_disabled", 0)
    elif not assessable:
        summary = AxisSummary("unavailable", "no_assessable_method", count)
    elif count < MINIMUM_RETAINED:
        summary = AxisSummary("unavailable", FILTERED_TOO_FEW, count)
    elif count < math.ceil(.5*finite.sum()):
        summary = AxisSummary("unavailable", FILTERED_BELOW_HALF, count)
    else:
        summary = summarize_sections(profile, keep=keep)
    reasons = tuple(tuple(name for name, mask in (
        ("continuity", continuity.excluded), ("low_tail", low.excluded), ("high_tail", high.excluded),
    ) if mask[i]) for i in range(len(finite)))
    return ScreenResult(low, high, excluded, summary, reasons)
