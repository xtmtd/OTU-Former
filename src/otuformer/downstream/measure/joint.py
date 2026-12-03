"""Single-pass same-position support; no anatomical body inference."""
from dataclasses import replace
import numpy as np
from .geometry import iter_intervals_at_offsets, sample_sections, longest_interval_index, GeometryError
from .records import AxisFrame, SectionProfile, JointResult


def joint_support(
    mask: np.ndarray, frame: AxisFrame, *, policy: str, interval_policy: str,
    profiles: tuple[SectionProfile, ...],
) -> JointResult:
    if policy not in {'diagnose', 'either', 'both'}:
        raise ValueError(f'unknown cross-axis policy: {policy!r}')
    if interval_policy not in {'longest', 'outer-span'}:
        raise ValueError(f'unknown interval policy: {interval_policy!r}')
    if interval_policy == 'outer-span':
        if policy != 'diagnose':
            raise ValueError('either/both require longest interval policy')
        return JointResult('not_applicable', 'not_applicable_outer_span',
                           'not_requested', 'diagnose_only', policy)
    result = JointResult('unavailable', 'numerical_support_failure',
                         'not_requested' if policy == 'diagnose' else 'unavailable',
                         'diagnose_only' if policy == 'diagnose' else 'support_unavailable', policy)
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return result
    points = np.column_stack((cols + .5, rows + .5)) - frame.centroid_xy
    selected = np.zeros((len(rows), 2), bool)
    try:
        for a in range(2):
            along = points @ frame.vectors_xy[a]
            offsets = points @ frame.vectors_xy[1-a]
            # Only exactly equal offsets share a query; never tolerance-bin lines.
            unique, inverse = np.unique(offsets, return_inverse=True)
            bounds = np.empty((len(unique), 2))
            for i, intervals in iter_intervals_at_offsets(mask, frame, axis_id=a+1, offsets_px=unique):
                if not len(intervals):
                    raise FloatingPointError('foreground centre has no interval')
                bounds[i] = intervals[longest_interval_index(intervals)]
            chosen = bounds[inverse]
            selected[:, a] = (chosen[:, 0] <= along) & (along <= chosen[:, 1])
    except (FloatingPointError, GeometryError):
        return result
    values = np.where(selected[:, 0], np.where(selected[:, 1], 1, 2),
                      np.where(selected[:, 1], 3, 4)).astype(np.uint8)
    x0, y0 = int(cols.min()), int(rows.min())
    codes = np.zeros((int(rows.max())-y0+1, int(cols.max())-x0+1), np.uint8)
    codes[rows-y0, cols-x0] = values
    counts = tuple(int(np.count_nonzero(values == i)) for i in range(1, 5))
    keep = np.ones(len(rows), bool) if policy == 'diagnose' else (values == 1 if policy == 'either' else values != 4)
    result = replace(result, support_status='available', support_reason=None,
                     support_codes=codes, support_origin_xy=(x0,y0),
                     support_counts=counts, retained_count=int(keep.sum()))
    if policy == 'diagnose':
        return result
    if keep.sum() < 2:
        return replace(result, derived_reason='joint_support_empty_or_degenerate')
    derived = np.zeros(mask.shape, bool)
    derived[rows[keep], cols[keep]] = True
    try:
        sampled = tuple(sample_sections(
            derived, frame, axis_id=p.axis_id, step_px=p.step_px,
            interval_policy='longest', offsets_px=p.offsets_px,
            support_bounds_px=(p.support_lower_px, p.support_upper_px),
        ) for p in profiles)
    except (FloatingPointError, GeometryError):
        return replace(result, derived_reason='numerical_derived_failure')
    return replace(result, derived_status='available', derived_reason=None, profiles=sampled)
