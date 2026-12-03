"""Region metrics, deterministic principal axes and exact pixel-support sections.

Coordinates follow the shared pixel-edge convention: pixel ``(row, col)`` has
centre ``(col + 0.5, row + 0.5)`` and occupies its unit square. Section lengths
and projection spans use the union of those squares, so an oblique axis yields
fractional endpoints without rotating or resampling the mask.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from skimage.measure import perimeter_crofton, regionprops
from skimage.morphology import convex_hull_image

from .records import AxisFrame, AxisSummary, SectionProfile

#: Tolerance for touching/crossing ties only; never for geometry magnitudes.
TIE_TOLERANCE = 32 * np.finfo(np.float64).eps

BORDER_CONNECTIVITY_4 = np.array(
    [[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool
)
FOREGROUND_CONNECTIVITY_8 = np.ones((3, 3), dtype=bool)


class GeometryError(ValueError):
    """An object whose geometry cannot be measured as requested."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


# --- principal axes --------------------------------------------------------


def _pca(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centroid, descending population eigenvalues and principal direction."""
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        raise GeometryError("empty_mask", "the mask has no foreground pixels")
    x = cols.astype(np.float64) + 0.5
    y = rows.astype(np.float64) + 0.5
    centroid = np.array([x.mean(), y.mean()])
    dx = x - centroid[0]
    dy = y - centroid[1]
    covariance = np.array(
        [[np.mean(dx * dx), np.mean(dx * dy)], [np.mean(dx * dy), np.mean(dy * dy)]]
    )
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]
    if values[0] + values[1] <= 0:
        raise GeometryError(
            "orientation_unavailable_zero_moment",
            "the mask has no second moment to estimate an orientation",
        )
    # A covariance matrix is positive semidefinite; eigh can still return a tiny
    # negative eigenvalue for collinear pixels, which must not reach sqrt().
    values = np.clip(values, 0.0, None)
    if np.isclose(values[0], values[1], rtol=1e-12, atol=0.0):
        # Exact isotropy: a deterministic +x reference, not a claimed direction.
        principal = np.array([1.0, 0.0])
    else:
        principal = vectors[:, 0].astype(np.float64)
        if principal[0] < 0 or (principal[0] == 0 and principal[1] < 0):
            principal = -principal
    return centroid, values, principal


def _unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.hypot(vector[0], vector[1]))
    return vector / length


def _projection_spans(mask: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Support projection span along each unit vector of ``vectors`` (k, 2)."""
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        raise GeometryError("empty_mask", "the mask has no foreground pixels")
    x = cols.astype(np.float64) + 0.5
    y = rows.astype(np.float64) + 0.5
    spans = np.empty(len(vectors), dtype=np.float64)
    for index, vector in enumerate(vectors):
        half = (abs(vector[0]) + abs(vector[1])) / 2.0
        projection = vector[0] * x + vector[1] * y
        spans[index] = (projection.max() + half) - (projection.min() - half)
    return spans


def reference_axes(
    mask: np.ndarray, *, override_angle_deg: float | None = None
) -> AxisFrame:
    """Reference section-line axes; axis 1 is PCA principal without an override."""
    centroid, eigenvalues, principal = _pca(mask)
    anisotropy = float(
        (eigenvalues[0] - eigenvalues[1]) / (eigenvalues[0] + eigenvalues[1])
    )
    if override_angle_deg is None:
        axis_1 = principal
        source = "pca"
    else:
        radians = math.radians(float(override_angle_deg) % 180.0)
        axis_1 = np.array([math.cos(radians), math.sin(radians)])
        source = "override"
    axis_1 = _unit(axis_1)
    axis_2 = np.array([-axis_1[1], axis_1[0]])
    vectors = np.vstack([axis_1, axis_2])
    spans = _projection_spans(mask, vectors)
    angle = math.degrees(math.atan2(axis_1[1], axis_1[0])) % 180.0
    return AxisFrame(
        centroid_xy=centroid,
        vectors_xy=vectors,
        eigenvalues_px2=eigenvalues,
        spans_px=spans,
        angle_deg=float(angle),
        pca_anisotropy=anisotropy,
        orientation_ambiguous=bool(anisotropy < 0.10),
        direction_source=source,
        length_axis=1 if spans[0] >= spans[1] else 2,
    )


# --- region metrics --------------------------------------------------------


def measure_region(mask: np.ndarray) -> dict:
    """Whole-mask region metrics in original pixel units."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise GeometryError("empty_mask", "the mask has no foreground pixels")
    rows, cols = np.nonzero(mask)
    area = int(rows.size)
    height, width = mask.shape

    region = regionprops(mask.astype(np.uint8))[0]
    perimeter = float(perimeter_crofton(mask, directions=4))
    hull_area = float(np.count_nonzero(convex_hull_image(mask)))
    bbox_xmin = int(cols.min())
    bbox_ymin = int(rows.min())
    bbox_xmax = int(cols.max()) + 1
    bbox_ymax = int(rows.max()) + 1
    bbox_area = (bbox_xmax - bbox_xmin) * (bbox_ymax - bbox_ymin)

    centroid, eigenvalues, principal = _pca(mask)
    anisotropy = float(
        (eigenvalues[0] - eigenvalues[1]) / (eigenvalues[0] + eigenvalues[1])
    )

    components, component_count = ndimage.label(
        mask, structure=FOREGROUND_CONNECTIVITY_8
    )
    component_areas = [
        int(count)
        for count in np.bincount(components.ravel())[1:]
        if int(count) > 0
    ]
    component_count = int(component_count)

    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    _background, background_count = ndimage.label(
        ~padded, structure=BORDER_CONNECTIVITY_4
    )
    hole_count = int(background_count) - 1  # minus the zero-padded exterior

    border_contact = bool(
        mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any()
    )

    return {
        "area_px2": area,
        "bbox_xmin_px": bbox_xmin,
        "bbox_ymin_px": bbox_ymin,
        "bbox_xmax_px": bbox_xmax,
        "bbox_ymax_px": bbox_ymax,
        "centroid_x_px": float(centroid[0]),
        "centroid_y_px": float(centroid[1]),
        "perimeter_crofton_px": perimeter,
        "equivalent_area_diameter_px": float(math.sqrt(4.0 * area / math.pi)),
        "eigenvalue_1_px2": float(eigenvalues[0]),
        "eigenvalue_2_px2": float(eigenvalues[1]),
        "ellipse_major_px": float(4.0 * math.sqrt(eigenvalues[0])),
        "ellipse_minor_px": float(4.0 * math.sqrt(eigenvalues[1])),
        "eccentricity": float(
            math.sqrt(max(0.0, 1.0 - min(1.0, eigenvalues[1] / eigenvalues[0])))
            if eigenvalues[0] > 0
            else 0.0
        ),
        "convex_hull_area_px2": hull_area,
        "solidity": float(area / hull_area) if hull_area > 0 else None,
        "bbox_extent": float(area / bbox_area) if bbox_area > 0 else None,
        "circularity": float(4.0 * math.pi * area / (perimeter**2))
        if perimeter > 0
        else None,
        "component_count": component_count,
        "component_areas_px2": component_areas,
        "component_area_fractions": [value / area for value in component_areas],
        "hole_count": hole_count,
        "border_contact": border_contact,
        "feret_max_px": float(region.feret_diameter_max),
        "pca_angle_deg": float(
            math.degrees(math.atan2(principal[1], principal[0])) % 180.0
        ),
        "pca_anisotropy": anisotropy,
        "orientation_ambiguous": bool(anisotropy < 0.10),
    }


# --- sections --------------------------------------------------------------


def _corner_coordinates(
    rows: np.ndarray, cols: np.ndarray, u: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Relative (u, v) coordinates of the four corners of every pixel square."""
    # Corners in boundary order so ``roll`` walks the square, not a bowtie.
    unit = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    x = cols.astype(np.float64)[:, None] + unit[None, :, 0]
    y = rows.astype(np.float64)[:, None] + unit[None, :, 1]
    return x * u[0] + y * u[1], x * v[0] + y * v[1]


def longest_interval_index(intervals: np.ndarray) -> int:
    """First sorted interval within endpoint-roundoff of the longest length."""
    lengths = np.diff(intervals, axis=1)[:, 0]
    tolerance = 32 * np.finfo(np.float64).eps * max(1., float(np.abs(intervals).max()))
    return int(np.flatnonzero(lengths >= lengths.max() - tolerance)[0])


def sample_sections(
    mask: np.ndarray,
    frame: AxisFrame,
    *,
    axis_id: int,
    step_px: float,
    interval_policy: str = "longest",
    offsets_px: np.ndarray | None = None,
    support_bounds_px: tuple[float, float] | None = None,
) -> SectionProfile:
    """Sample one section-line family at centroid-relative offsets along its normal."""
    if axis_id not in (1, 2):
        raise ValueError(f"unknown section axis: {axis_id!r}")
    if not (np.isfinite(step_px) and step_px > 0):
        raise ValueError(f"section step must be finite and positive: {step_px!r}")
    if interval_policy not in {"longest", "outer-span"}:
        raise ValueError(f"unknown section interval policy: {interval_policy!r}")
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise GeometryError("empty_mask", "the mask has no foreground pixels")

    u = frame.vectors_xy[axis_id - 1]
    v = frame.vectors_xy[2 - axis_id]
    centroid = frame.centroid_xy
    centre_u = float(u[0] * centroid[0] + u[1] * centroid[1])
    centre_v = float(v[0] * centroid[0] + v[1] * centroid[1])

    rows, cols = np.nonzero(mask)
    u_corners, v_corners = _corner_coordinates(rows, cols, u, v)
    u_corners = u_corners - centre_u
    v_corners = v_corners - centre_v
    v_min = v_corners.min(axis=1)
    v_max = v_corners.max(axis=1)

    lower = float(v_min.min())
    upper = float(v_max.max())
    diagonal = float(math.hypot(*mask.shape))
    tolerance = TIE_TOLERANCE * max(1.0, diagonal)

    if (offsets_px is None) != (support_bounds_px is None):
        raise ValueError("offsets and support bounds must be supplied together")
    if offsets_px is not None:
        offsets = np.asarray(offsets_px, dtype=np.float64)
        bounds = np.asarray(support_bounds_px, dtype=np.float64)
        if (offsets.ndim != 1 or not np.isfinite(offsets).all()
                or not (np.diff(offsets) > 0).all()
                or bounds.shape != (2,) or not np.isfinite(bounds).all()
                or bounds[0] > bounds[1]):
            raise ValueError("invalid section offsets or support bounds")
        lower, upper = map(float, bounds)
    else:
        k_min = int(math.ceil((lower - tolerance) / step_px))
        k_max = int(math.ceil((upper - tolerance) / step_px)) - 1
        if k_max < k_min:
            offsets = np.empty(0, dtype=np.float64)
        else:
            offsets = np.arange(k_min, k_max + 1, dtype=np.float64) * step_px

    intervals: list[np.ndarray] = []
    outer = np.full(offsets.size, np.nan)
    occupied = np.full(offsets.size, np.nan)
    longest = np.full(offsets.size, np.nan)
    selected = np.full(offsets.size, np.nan)
    endpoints = np.full((offsets.size, 2, 2), np.nan)
    for index, merged in _iter_square_slices(u_corners, v_corners, offsets, tolerance):
        offset = offsets[index]
        intervals.append(merged)
        if merged.size == 0:
            continue
        outer[index] = float(merged[-1, 1] - merged[0, 0])
        lengths = merged[:, 1] - merged[:, 0]
        occupied[index] = float(np.sum(lengths))
        longest_index = longest_interval_index(merged)
        longest[index] = float(lengths[longest_index])
        if interval_policy == "outer-span":
            selected[index] = outer[index]
            start, end = merged[0, 0], merged[-1, 1]
        else:
            selected[index] = longest[index]
            start, end = merged[longest_index]
        endpoints[index, 0] = _absolute_point(start, offset, centroid, u, v)
        endpoints[index, 1] = _absolute_point(end, offset, centroid, u, v)

    return SectionProfile(
        axis_id=int(axis_id),
        offsets_px=offsets,
        intervals_px=tuple(intervals),
        outer_span_px=outer,
        occupied_length_px=occupied,
        longest_interval_length_px=longest,
        section_length_px=selected,
        section_interval_policy=interval_policy,
        endpoints_xy=endpoints,
        support_span_px=float(upper - lower),
        support_lower_px=lower,
        support_upper_px=upper,
        step_px=float(step_px),
    )


def iter_intervals_at_offsets(mask, frame, *, axis_id, offsets_px):
    """Yield exact independent line queries without accumulating their intervals."""
    if axis_id not in (1, 2):
        raise ValueError(f"unknown section axis: {axis_id!r}")
    offsets = np.asarray(offsets_px, dtype=np.float64)
    if offsets.ndim != 1 or not np.isfinite(offsets).all():
        raise ValueError("query offsets must be a finite vector")
    mask = np.asarray(mask, dtype=bool)
    u, v = frame.vectors_xy[axis_id - 1], frame.vectors_xy[2 - axis_id]
    edges = _exposed_edges(mask)
    projected = (edges - frame.centroid_xy) @ np.column_stack((u, v))
    su, sv = projected[:, 0, 0], projected[:, 0, 1]
    eu, ev = projected[:, 1, 0], projected[:, 1, 1]
    low, high = np.minimum(sv, ev), np.maximum(sv, ev)
    order = np.argsort(low)
    low, high = low[order], high[order]
    su, sv, eu, ev = (x[order] for x in (su, sv, eu, ev))
    tolerance = TIE_TOLERANCE * max(1.0, math.hypot(*mask.shape))
    for first in range(0, len(offsets), 256):
        block = offsets[first:first + 256]
        # A half-open edge cannot cross any query outside its projection range.
        candidates = (low <= block.max()) & (block.min() < high)
        yield from _block_intervals(first, block, low[candidates], high[candidates],
                                    su[candidates], sv[candidates], eu[candidates], ev[candidates],
                                    tolerance)


def _block_intervals(base, offsets, low, high, su, sv, eu, ev, tolerance):
    # Fragmented masks can still have many candidates; retain the scratch cap.
    chunk = max(1, min(256, 131072 // max(1, len(low))))
    for first in range(0, len(offsets), chunk):
        query = offsets[first:first + chunk]
        crossing = (low[None, :] <= query[:, None]) & (query[:, None] < high[None, :])
        positions = np.full(crossing.shape, np.inf)
        qi, ei = np.nonzero(crossing)
        positions[qi, ei] = su[ei] + (eu[ei] - su[ei]) * (query[qi] - sv[ei]) / (ev[ei] - sv[ei])
        positions.sort(axis=1)
        for local, row in enumerate(positions):
            ends = row[np.isfinite(row)]
            if len(ends) % 2:
                raise FloatingPointError("unpaired boundary crossing")
            intervals = ends.reshape(-1, 2)
            merged = []
            for start, end in intervals:
                if merged and start <= merged[-1][1] + tolerance:
                    merged[-1][1] = max(merged[-1][1], float(end))
                else:
                    merged.append([float(start), float(end)])
            yield base + first + local, np.asarray(merged, dtype=float).reshape(-1, 2)


def _exposed_edges(mask):
    """Pixel-square edges without shared interior edges, in image coordinates."""
    padded = np.pad(mask, 1)
    pieces = []
    for neighbour, delta in (
        (padded[:-2, 1:-1], ((0, 0), (1, 0))),
        (padded[2:, 1:-1], ((0, 1), (1, 1))),
        (padded[1:-1, :-2], ((0, 0), (0, 1))),
        (padded[1:-1, 2:], ((1, 0), (1, 1))),
    ):
        rows, cols = np.nonzero(mask & ~neighbour)
        origin = np.column_stack((cols, rows))
        pieces.append(origin[:, None, :] + np.asarray(delta)[None, :, :])
    return np.concatenate(pieces).astype(float)


def _iter_square_slices(u_corners, v_corners, offsets, tolerance):
    """Prepared pixel slices shared by public sampling and centre queries."""
    v_min, v_max = v_corners.min(axis=1), v_corners.max(axis=1)
    centres = (v_min + v_max) / 2.0
    order = np.argsort(centres)
    centres = centres[order]
    v_min, v_max = v_min[order], v_max[order]
    half_max = float(np.max((v_max - v_min) / 2.0)) if v_max.size else 0.0
    su, sv = u_corners[order], v_corners[order]
    eu, ev = np.roll(su, -1, axis=1), np.roll(sv, -1, axis=1)
    for index, offset in enumerate(offsets):
        left = int(np.searchsorted(centres, offset - half_max, side="left"))
        right = int(np.searchsorted(centres, offset + half_max, side="right"))
        active = (v_min[left:right] <= offset) & (offset < v_max[left:right])
        yield index, _section_intervals(
            su[left:right][active], sv[left:right][active],
            eu[left:right][active], ev[left:right][active], offset, tolerance,
        )


def _section_intervals(
    start_u: np.ndarray,
    start_v: np.ndarray,
    end_u: np.ndarray,
    end_v: np.ndarray,
    offset: float,
    tolerance: float,
) -> np.ndarray:
    """Union of the pixel-square slices at one scan offset, along the section axis."""
    if start_u.size == 0:
        return np.empty((0, 2))
    crossing = ((start_v <= offset) & (offset < end_v)) | (
        (end_v <= offset) & (offset < start_v)
    )
    if not crossing.any():
        return np.empty((0, 2))
    rows, edges = np.nonzero(crossing)
    denominator = end_v[rows, edges] - start_v[rows, edges]
    positions = start_u[rows, edges] + (
        (end_u[rows, edges] - start_u[rows, edges])
        * (offset - start_v[rows, edges])
        / denominator
    )
    # Two crossings per pixel form that pixel's slice; disjoint slices merge only
    # when they actually touch, so a positive gap is never erased.
    low = np.full(start_u.shape[0], np.inf)
    high = np.full(start_u.shape[0], -np.inf)
    np.minimum.at(low, rows, positions)
    np.maximum.at(high, rows, positions)
    touched = np.isfinite(low) & np.isfinite(high)
    low = low[touched]
    high = high[touched]
    order = np.argsort(low, kind="stable")
    low = low[order]
    high = high[order]
    merged: list[list[float]] = []
    for start, end in zip(low, high):
        if merged and start <= merged[-1][1] + tolerance:
            merged[-1][1] = max(merged[-1][1], float(end))
        else:
            merged.append([float(start), float(end)])
    return np.asarray(merged, dtype=np.float64)


def _absolute_point(
    along: float, offset: float, centroid: np.ndarray, u: np.ndarray, v: np.ndarray
) -> np.ndarray:
    return np.array(
        [
            centroid[0] + along * u[0] + offset * v[0],
            centroid[1] + along * u[1] + offset * v[1],
        ]
    )


def summarize_sections(
    profile: SectionProfile, *, keep: np.ndarray | None = None
) -> AxisSummary:
    """Selected-policy statistics over retained finite sections of one axis family."""
    values = profile.section_length_px
    finite = np.isfinite(values)
    if keep is not None:
        finite = finite & np.asarray(keep, dtype=bool)
    indices = np.nonzero(finite)[0]
    if indices.size == 0:
        return AxisSummary(
            status="unavailable", reason="no_sections", count=0
        )
    selected = values[indices]
    minimum = float(selected.min())
    maximum = float(selected.max())
    mean = float(selected.mean())
    median = float(np.median(selected))
    min_index = int(indices[np.argmax(selected == minimum)])
    max_index = int(indices[np.argmax(selected == maximum)])
    closest = np.abs(selected - median)
    median_index = int(indices[np.argmax(closest == closest.min())])
    return AxisSummary(
        status="available",
        reason=None,
        count=int(indices.size),
        minimum=minimum,
        maximum=maximum,
        mean=mean,
        median=median,
        min_index=min_index,
        max_index=max_index,
        median_index=median_index,
    )
