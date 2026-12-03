"""Auditable local-deviation section filtering and its availability rules."""

import dataclasses

import numpy as np
import pytest

from otuformer.downstream.measure.filtering import (
    filter_profile,
    profile_summaries,
)
from otuformer.downstream.measure.records import SectionProfile


def profile_of(
    values, *, offsets=None, support_span=200.0, step=1.0, axis_id=1
) -> SectionProfile:
    values = np.asarray(values, dtype=np.float64)
    if offsets is None:
        offsets = np.arange(values.size, dtype=np.float64) * step
    return SectionProfile(
        axis_id=axis_id,
        offsets_px=np.asarray(offsets, dtype=np.float64),
        intervals_px=tuple(np.empty((0, 2)) for _ in values),
        outer_span_px=values,
        occupied_length_px=np.where(np.isfinite(values), values, np.nan),
        longest_interval_length_px=values.copy(),
        section_length_px=values.copy(),
        endpoints_xy=np.full((values.size, 2, 2), np.nan),
        support_span_px=support_span,
        support_lower_px=float(offsets[0]) if len(offsets) else 0.,
        support_upper_px=(float(offsets[0]) if len(offsets) else 0.) + support_span,
        step_px=step,
    )


def run(values, *, window_fraction=0.10, mad_multiplier=3.0, max_excursion_fraction=0.05, **kwargs):
    profile = profile_of(values, **kwargs)
    return profile, filter_profile(
        profile,
        mode="continuity",
        window_fraction=window_fraction,
        mad_multiplier=mad_multiplier,
        max_excursion_fraction=max_excursion_fraction,
    )


def test_filter_and_summaries_use_selected_lengths_not_outer_evidence():
    profile = profile_of([10, 10, 10, 10, 20, 10, 10])
    profile = dataclasses.replace(profile, outer_span_px=np.full(7, 100.0))
    result = filter_profile(
        profile, mode="continuity", window_fraction=0.1,
        mad_multiplier=3.0, max_excursion_fraction=0.05,
    )
    raw, filtered = profile_summaries(profile, result)
    assert result.excluded[4]
    assert raw.maximum == 20.0
    assert filtered.maximum == 10.0
    np.testing.assert_array_equal(profile.outer_span_px, 100.0)


def test_including_sample_strict_threshold():
    # R = 4 px gives a 0.4 px window: every section has a single reference only.
    _profile, result = run([10, 10, 10, 10, 20], support_span=4.0)
    assert not result.assessable.any()
    assert result.coverage == "none"
    assert not result.candidate.any()

    # A 40 px support span gives a +/-2 px window: five including-sample references.
    profile, result = run([10, 10, 10, 10, 20, 10, 10], support_span=40.0)
    assert result.assessable[4]
    assert result.reference_count[4] == 5
    assert result.median_px[4] == 10.0
    assert result.threshold_px[4] == 2.0  # MAD 0 -> the fixed 2 px floor
    assert result.candidate[4]

    # Well-supported neighbours make the short run excludable.
    _profile, wide = run([10, 10, 10, 10, 20, 10, 10])
    assert wide.assessable.all()
    assert wide.excluded[4]
    assert wide.coverage == "complete"

    # Equality with the threshold is retained, not an upward candidate.
    _profile, equality = run([10, 10, 10, 10, 12, 10, 10])
    assert equality.assessable[4]
    assert not equality.candidate[4]
    assert not equality.excluded[4]


def test_supported_singleton_and_broad_plateau():
    # A singleton spike with good neighbours is excluded.
    _profile, result = run([10, 10, 10, 10, 30, 10, 10])
    assert result.candidate[4] and result.excluded[4]

    # A broad elevation raises the local baseline and produces no candidates.
    plateau = [10] * 10 + [30] * 20 + [10] * 10
    _profile, flat = run(plateau, support_span=400.0)
    assert not flat.candidate.any()
    # The plateau is absorbed into the local baseline, which is a documented limit.
    assert "retained_long_candidate_run" not in {
        reason for reasons in flat.reasons for reason in reasons
    }


def test_long_and_edge_candidates_retained():
    base = [10.0] * 41
    spike = base.copy()
    spike[20] = 20.0

    # R = 200 px: a 0.05 fraction allows 10 px, so a singleton run is short.
    _profile, result = run(spike)
    assert result.excluded[20]
    # Exactly at the limit, a 1 px run still qualifies (extent = (b - a) + d).
    _profile, result = run(spike, max_excursion_fraction=0.005)
    assert result.excluded[20]
    # Above the limit the run is retained with an explicit reason.
    _profile, result = run(spike, max_excursion_fraction=0.004)
    assert result.long_run[20] and not result.excluded[20]
    assert result.reasons[20] == ("retained_long_candidate_run",)

    # A run at the profile edge has no supported neighbour.
    edge = base.copy()
    edge[0] = 20.0
    _profile, result = run(edge)
    assert result.candidate[0] and result.uncertain[0]
    assert not result.excluded[0]
    assert "uncertain_boundary_or_support" in result.reasons[0]

    # A long run that also lacks boundary support keeps both facts.
    _profile, result = run(edge, max_excursion_fraction=0.004)
    assert result.long_run[0] and result.uncertain[0]
    assert set(result.reasons[0]) == {
        "retained_long_candidate_run",
        "uncertain_boundary_or_support",
    }


def test_partial_none_and_retained_thresholds():
    values = [10, 10, np.nan, 10, 10, 10, 40, 10, 10, 10]
    profile, result = run(values)
    assert result.coverage == "partial"
    assert result.reference_count[1] == 2  # a sampled gap truncates the window
    assert not result.assessable[1]
    assert result.reasons[1] == ("unassessable_insufficient_reference",)

    raw, filtered = profile_summaries(profile, result)
    assert raw.status == "available" and raw.count == 9
    assert filtered.status == "available"
    assert filtered.count == 8  # the unassessable section is retained

    empty = profile_of([np.nan, np.nan])
    none = filter_profile(
        empty,
        mode="continuity",
        window_fraction=0.10,
        mad_multiplier=3.0,
        max_excursion_fraction=0.05,
    )
    assert none.coverage == "none"
    raw, filtered = profile_summaries(empty, none)
    assert raw.status == "unavailable" and raw.reason == "no_sections"
    assert filtered.status == "unavailable"
    assert filtered.reason == "no_assessable_sections"

    # Too few retained sections makes the filtered summary unavailable.
    tiny = profile_of([10, 10, 10, 40])
    tiny_result = filter_profile(
        tiny,
        mode="continuity",
        window_fraction=0.10,
        mad_multiplier=3.0,
        max_excursion_fraction=0.05,
    )
    raw, filtered = profile_summaries(tiny, tiny_result)
    assert raw.count == 4
    assert filtered.status == "unavailable"

    # Enough sections but less than half retained.
    halves = [10, 10, 40, 40, 40, 10, 10]
    profile = profile_of(halves)
    result = filter_profile(
        profile,
        mode="continuity",
        window_fraction=0.10,
        mad_multiplier=3.0,
        max_excursion_fraction=0.05,
    )
    result = dataclasses.replace(result, excluded=np.ones(7, dtype=bool))
    _raw, filtered = profile_summaries(profile, result)
    assert filtered.status == "unavailable"
    assert filtered.reason == "too_few_retained_sections"


def test_disabled_filter_keeps_raw_and_marks_disabled():
    profile = profile_of([10, 20, 10])
    result = filter_profile(
        profile,
        mode="none",
        window_fraction=0.10,
        mad_multiplier=3.0,
        max_excursion_fraction=0.05,
    )
    assert result.coverage == "disabled"
    assert not result.assessable.any()
    assert not result.candidate.any()
    assert np.isnan(result.median_px).all()
    raw, filtered = profile_summaries(profile, result)
    assert raw.status == "available"
    assert filtered.status == "disabled"
    assert filtered.reason == "filter_disabled"


def test_sampled_gap_not_substep_gap():
    # Finite samples either side of a narrower unsampled strip stay one run.
    offsets = np.array([0.0, 1.0, 3.0, 4.0, 5.0])
    _profile, result = run(
        [10, 10, 10, 10, 20], offsets=offsets, support_span=200.0
    )
    assert result.reference_count[2] == 5  # the sub-step gap split nothing
    assert result.assessable[4]

    gap = profile_of([10, 10, np.nan, 10, 40, 10], support_span=40.0)
    gap_result = filter_profile(
        gap,
        mode="continuity",
        window_fraction=0.10,
        mad_multiplier=3.0,
        max_excursion_fraction=0.05,
    )
    assert gap_result.reasons[2] == ("empty_section",)
    assert not gap_result.assessable[3]  # only two references after the gap


def test_step_effects_are_not_amplitude_scaling():
    # The 2 px floor is an outer-span amplitude, not two sampling intervals.
    for step in (0.5, 1.0, 2.0):
        values = np.full(9, 10.0)
        values[4] = 12.0
        offsets = np.arange(9) * step
        _profile, result = run(
            values, offsets=offsets, support_span=200.0, step=step
        )
        assert result.assessable[4]
        assert result.threshold_px[4] == 2.0
        assert not result.candidate[4]  # equality stays retained at every step

    # A coarse grid loses local references even for the same shape.
    fine = profile_of(np.full(9, 10.0), support_span=40.0, step=1.0)
    coarse = profile_of(
        np.full(3, 10.0), offsets=np.array([0.0, 2.0, 4.0]), support_span=40.0, step=2.0
    )
    fine_result = filter_profile(
        fine,
        mode="continuity",
        window_fraction=0.10,
        mad_multiplier=3.0,
        max_excursion_fraction=0.05,
    )
    coarse_result = filter_profile(
        coarse,
        mode="continuity",
        window_fraction=0.10,
        mad_multiplier=3.0,
        max_excursion_fraction=0.05,
    )
    assert fine_result.assessable.sum() == 5
    assert not coarse_result.assessable.any()
    assert coarse_result.coverage == "none"


def test_invalid_parameters_are_rejected():
    profile = profile_of([10, 10, 10, 10, 10, 10])
    with pytest.raises(ValueError):
        filter_profile(
            profile,
            mode="other",
            window_fraction=0.1,
            mad_multiplier=3.0,
            max_excursion_fraction=0.05,
        )
    with pytest.raises(ValueError):
        filter_profile(
            profile,
            mode="continuity",
            window_fraction=0.0,
            mad_multiplier=3.0,
            max_excursion_fraction=0.05,
        )
