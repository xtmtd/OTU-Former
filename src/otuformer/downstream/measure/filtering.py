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
