"""Per-image measurement core and bounded batch execution.

This module owns the object outcome precedence (error, crowd, measured), the
process pool and the publication lifecycle. It never mutates the output before
preflight has validated every global input.
"""

from __future__ import annotations

import numpy as np

from .filtering import filter_profile, profile_summaries
from .geometry import GeometryError, measure_region, reference_axes, sample_sections
from .records import (
    STATUS_ERROR,
    STATUS_MEASURED,
    STATUS_UNSUPPORTED_CROWD,
    MeasureOptions,
    ObjectRef,
    ObjectResult,
)
from .skeleton import measure_skeleton


def _error_result(ref: ObjectRef, codes: tuple[str, ...]) -> ObjectResult:
    return ObjectResult(
        ref=ref,
        status=STATUS_ERROR,
        reason_codes=codes,
        metrics={},
        frame=None,
        profiles=(),
        filters=(),
        raw_summaries=(),
        filtered_summaries=(),
        skeleton=None,
    )


def measure_object(
    ref: ObjectRef,
    mask: np.ndarray | None,
    options: MeasureOptions,
    *,
    override_angle_deg: float | None = None,
    pixel_size_um: float | None = None,
) -> ObjectResult:
    """Classify one object and compute its evidence in the original pixel frame."""
    if ref.issues:
        return _error_result(ref, tuple(issue.code for issue in ref.issues))
    if mask is None:
        return _error_result(ref, ("missing_mask",))
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return _error_result(ref, ("empty_mask",))
    if ref.iscrowd == 1:
        # Valid crowd masks describe several individuals; no individual geometry.
        return ObjectResult(
            ref=ref,
            status=STATUS_UNSUPPORTED_CROWD,
            reason_codes=("crowd_individual_measurement_unsupported",),
            metrics={},
            frame=None,
            profiles=(),
            filters=(),
            raw_summaries=(),
            filtered_summaries=(),
            skeleton=None,
        )
    try:
        metrics = measure_region(mask)
        frame = reference_axes(mask, override_angle_deg=override_angle_deg)
    except GeometryError as exc:
        return _error_result(ref, (exc.code,))

    profiles = []
    filters = []
    raw_summaries = []
    filtered_summaries = []
    for axis_id in (1, 2):
        profile = sample_sections(
            mask, frame, axis_id=axis_id, step_px=options.section_step_px
        )
        result = filter_profile(
            profile,
            mode=options.section_filter,
            window_fraction=options.filter_window_fraction,
            mad_multiplier=options.filter_mad_multiplier,
            max_excursion_fraction=options.filter_max_excursion_fraction,
        )
        raw, filtered = profile_summaries(profile, result)
        profiles.append(profile)
        filters.append(result)
        raw_summaries.append(raw)
        filtered_summaries.append(filtered)

    skeleton = None
    if options.skeleton_enabled:
        skeleton = measure_skeleton(
            mask,
            prune_length_px=options.skeleton_prune_length_px,
            pixel_size_um=pixel_size_um,
        )
    return ObjectResult(
        ref=ref,
        status=STATUS_MEASURED,
        reason_codes=(),
        metrics=metrics,
        frame=frame,
        profiles=tuple(profiles),
        filters=tuple(filters),
        raw_summaries=tuple(raw_summaries),
        filtered_summaries=tuple(filtered_summaries),
        skeleton=skeleton,
    )
