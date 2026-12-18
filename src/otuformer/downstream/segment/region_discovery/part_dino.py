"""Project-owned structure-only Part-DINO-style region generation.

Implements the reference grayscale RAMP, foreground-only marker watershed,
small-region absorption, fit-phase atomic-region cap and pooled region
descriptors using existing NumPy/SciPy primitives only.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import (
    label as ndi_label,
    maximum_filter,
    maximum_filter1d,
    minimum_filter1d,
)
from scipy.spatial.distance import pdist

from .geometry import FeatureBand

__all__ = [
    "RegionParams",
    "RegionPool",
    "ramp_contrast",
    "watershed_regions",
    "accumulate_region_features",
    "absorb_small_regions",
    "cap_atomic_regions",
    "pool_region_features",
    "segment_regions",
]

_FOUR_CONNECTED = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
_EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class RegionParams:
    ramp_width: int = 5
    seed_distance: int = 2
    min_region_area: int = 10
    max_atomic_regions: int = 999

    def __post_init__(self) -> None:
        for name, minimum in (
            ("ramp_width", 1),
            ("seed_distance", 0),
            ("min_region_area", 0),
            ("max_atomic_regions", 1),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class RegionPool:
    labels: np.ndarray
    descriptors: np.ndarray
    region_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        labels = np.asarray(self.labels)
        descriptors = np.asarray(self.descriptors)
        if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("region pool labels must be a 2-D integer array")
        if descriptors.ndim != 2 or not np.issubdtype(
            descriptors.dtype, np.floating
        ):
            raise ValueError("region pool descriptors must be a 2-D floating array")
        ids = tuple(int(value) for value in self.region_ids)
        if any(value <= 0 for value in ids) or len(set(ids)) != len(ids):
            raise ValueError("region pool ids must be unique positive integers")
        if len(ids) != descriptors.shape[0]:
            raise ValueError("region pool ids and descriptors disagree")
        if descriptors.shape[1] <= 0 and len(ids):
            raise ValueError("region pool descriptors need at least one channel")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "descriptors", descriptors)
        object.__setattr__(self, "region_ids", ids)


def _rotation_matrix(angle_degrees: float, center: tuple[float, float]) -> np.ndarray:
    angle = math.radians(float(angle_degrees))
    alpha = math.cos(angle)
    beta = math.sin(angle)
    cx, cy = float(center[0]), float(center[1])
    return np.array(
        [
            [alpha, beta, (1.0 - alpha) * cx - beta * cy],
            [-beta, alpha, beta * cx + (1.0 - alpha) * cy],
        ],
        dtype=np.float64,
    )


def _affine_inverse(matrix: np.ndarray) -> np.ndarray:
    full = np.eye(3, dtype=np.float64)
    full[:2, :] = np.asarray(matrix, dtype=np.float64)
    return np.linalg.inv(full)


def _warp_linear(image: np.ndarray, matrix: np.ndarray, *, border: str) -> np.ndarray:
    """Linear affine warp with forward-replicate or inverse-zero border semantics."""
    if border not in ("replicate", "zero"):
        raise ValueError(f"unknown warp border policy {border!r}")
    pixels = np.asarray(image, dtype=np.float64)
    height, width = pixels.shape
    yy, xx = np.indices((height, width), dtype=np.float64)
    inverse = _affine_inverse(matrix)
    source_x = inverse[0, 0] * xx + inverse[0, 1] * yy + inverse[0, 2]
    source_y = inverse[1, 0] * xx + inverse[1, 1] * yy + inverse[1, 2]
    x0 = np.floor(source_x).astype(np.int64)
    y0 = np.floor(source_y).astype(np.int64)
    wx = source_x - x0
    wy = source_y - y0

    def sample(iy: np.ndarray, ix: np.ndarray) -> np.ndarray:
        if border == "replicate":
            return pixels[
                np.clip(iy, 0, height - 1), np.clip(ix, 0, width - 1)
            ]
        inside = (iy >= 0) & (iy < height) & (ix >= 0) & (ix < width)
        sampled = np.zeros(iy.shape, dtype=np.float64)
        sampled[inside] = pixels[iy[inside], ix[inside]]
        return sampled

    upper = sample(y0, x0 + 1)
    lower = sample(y0 + 1, x0 + 1)
    top_left = sample(y0, x0)
    bottom_left = sample(y0 + 1, x0)
    return (
        top_left * (1.0 - wy) * (1.0 - wx)
        + upper * (1.0 - wy) * wx
        + bottom_left * wy * (1.0 - wx)
        + lower * wy * wx
    )


def ramp_contrast(gray: np.ndarray, width: int) -> np.ndarray:
    """Four-orientation grayscale contrast RAMP matching the reference formula."""
    image = np.asarray(gray, dtype=np.float64)
    if image.ndim != 2 or image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("ramp_contrast needs a non-empty 2-D grayscale image")
    if not np.isfinite(image).all():
        raise ValueError("ramp_contrast input must be finite")
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise ValueError("RAMP width must be a positive integer")
    height, image_width = image.shape
    center = (float(image_width // 2), float(height // 2))
    weighted_mags = np.zeros((height, image_width), dtype=np.float64)
    sum_qualities = np.full((height, image_width), 1e-8, dtype=np.float64)
    for angle in (0.0, 45.0, 90.0, 135.0):
        forward = _rotation_matrix(angle, center)
        rotated = _warp_linear(image, forward, border="replicate")
        high = maximum_filter1d(rotated, size=width, axis=1)
        low = minimum_filter1d(rotated, size=width, axis=1)
        magnitude = high - low
        quality = magnitude / float(width)
        inverse = _rotation_matrix(-angle, center)
        rotated_magnitude = _warp_linear(magnitude, inverse, border="zero")
        rotated_quality = _warp_linear(quality, inverse, border="zero")
        weighted_mags += rotated_magnitude * rotated_quality
        sum_qualities += rotated_quality
    return weighted_mags / sum_qualities


def _seed_pixels(edge: np.ndarray, foreground: np.ndarray, distance: int) -> np.ndarray:
    height, width = edge.shape
    components, component_count = ndi_label(foreground, structure=_FOUR_CONNECTED)
    if component_count == 0:
        raise ValueError("foreground support is empty")
    # Reference peak_local_max rule on the high-gradient-masked intensity:
    # non-strict maxima within the (2*d+1) neighbourhood, max-intensity peaks
    # ordered stably row-major, Chebyshev spacing suppression, and the
    # reference min_distance border exclusion. Trivial (constant) intensity has
    # no candidates, which lets the per-component fallback seed it.
    masked_edge = np.array(edge, dtype=np.float64, copy=True)
    masked_edge[~foreground] = 1.0
    intensity = 1.0 - masked_edge
    size = 2 * int(distance) + 1
    if size <= 1 or intensity.size == 1:
        local_max = intensity
    else:
        local_max = maximum_filter(
            intensity, footprint=np.ones((size, size), dtype=bool), mode="nearest"
        )
    candidates = intensity == local_max
    if np.all(candidates):
        candidates[:] = False
    threshold = float(intensity.min())
    candidates &= intensity > threshold
    if distance > 0:
        candidates[:distance, :] = False
        candidates[-distance:, :] = False
        candidates[:, :distance] = False
        candidates[:, -distance:] = False
    candidates &= foreground
    chosen: list[tuple[int, int]] = []
    if candidates.any():
        coords = np.argwhere(candidates)
        values = intensity[coords[:, 0], coords[:, 1]]
        # Stable descending intensity with row-major tie order.
        order = np.argsort(-values, kind="stable")
        buckets: dict[tuple[int, int], list[tuple[int, int]]] = {}
        cell = max(1, int(distance))
        for index in order:
            row, col = int(coords[index, 0]), int(coords[index, 1])
            blocked = False
            if distance > 1:
                block_row, block_col = row // cell, col // cell
                for br in range(block_row - 1, block_row + 2):
                    for bc in range(block_col - 1, block_col + 2):
                        for other_row, other_col in buckets.get((br, bc), ()):
                            if (
                                abs(row - other_row) < distance
                                and abs(col - other_col) < distance
                            ):
                                blocked = True
                                break
                        if blocked:
                            break
                    if blocked:
                        break
            if blocked:
                continue
            chosen.append((row, col))
            buckets.setdefault((row // cell, col // cell), []).append((row, col))
    chosen_set = set(chosen)
    for component_id in range(1, int(component_count) + 1):
        component_mask = components == component_id
        if any(component_mask[row, col] for row, col in chosen_set):
            continue
        rows, cols = np.nonzero(component_mask)
        if rows.size == 0:  # pragma: no cover - components are non-empty
            continue
        values = edge[rows, cols]
        order = np.lexsort((cols, rows, values))
        row, col = int(rows[order[0]]), int(cols[order[0]])
        chosen.append((row, col))
        chosen_set.add((row, col))
    if not chosen:
        raise ValueError("foreground support has no seed pixel")
    chosen.sort()
    return np.asarray(chosen, dtype=np.int64)


def watershed_regions(
    edge: np.ndarray,
    foreground: np.ndarray,
    *,
    seed_distance: int,
) -> np.ndarray:
    """Foreground-only marker watershed with entry-time FIFO plateau ties."""
    values = np.asarray(edge, dtype=np.float64)
    mask = np.asarray(foreground)
    if values.ndim != 2 or mask.ndim != 2 or values.shape != mask.shape:
        raise ValueError("edge and foreground must have equal 2-D shapes")
    if mask.dtype is not np.dtype(bool):
        raise ValueError("foreground must be a Boolean array")
    if not mask.any():
        raise ValueError("foreground support is empty")
    if not np.isfinite(values).all():
        raise ValueError("watershed edge map must be finite")
    if isinstance(seed_distance, bool) or not isinstance(seed_distance, int) or seed_distance < 0:
        raise ValueError("seed_distance must be a non-negative integer")
    seeds = _seed_pixels(values, mask, seed_distance)
    return _watershed_from_markers(values, mask, seeds)


def _watershed_from_markers(
    values: np.ndarray,
    mask: np.ndarray,
    seeds: np.ndarray,
) -> np.ndarray:
    """Monotone-priority 4-neighbour watershed from explicit seed pixels."""
    height, width = values.shape
    labels = np.zeros((height, width), dtype=np.int32)
    ordered = np.asarray(seeds, dtype=np.int64)
    if ordered.ndim != 2 or ordered.shape[1] != 2 or ordered.shape[0] == 0:
        raise ValueError("seeds must be a non-empty [N,2] array")
    seen_seeds: set[tuple[int, int]] = set()
    for label_id, (row, col) in enumerate(ordered, 1):
        row, col = int(row), int(col)
        if not (0 <= row < height and 0 <= col < width):
            raise ValueError("seed pixel leaves the image canvas")
        if not mask[row, col]:
            raise ValueError("seed pixel must lie inside foreground support")
        if (row, col) in seen_seeds:
            raise ValueError("seed pixels must be unique")
        seen_seeds.add((row, col))
        labels[row, col] = label_id
    heap: list[tuple[float, int, int, int, int, int]] = []
    sequence = 1
    # Raveled 4-neighbour offsets sorted by distance from the centre: up, left,
    # right, down (references scikit-image's flat neighbourhood order).
    offsets = ((-1, 0), (0, -1), (0, 1), (1, 0))
    # Markers enter the heap as age-0 elements. As in the simple skimage
    # watershed, a neighbor is labeled when first pushed; monotone cost and
    # entry age make that first push equivalent to settlement at pop time.
    for label_id, (row, col) in enumerate(ordered, 1):
        row, col = int(row), int(col)
        heapq.heappush(
            heap,
            (
                float(values[row, col]),
                0,
                label_id,
                row,
                col,
                label_id,
            ),
        )
    while heap:
        level, _age, _order, row, col, label_id = heapq.heappop(heap)
        for dr, dc in offsets:
            nr, nc = row + dr, col + dc
            if (
                0 <= nr < height
                and 0 <= nc < width
                and mask[nr, nc]
                and labels[nr, nc] == 0
            ):
                labels[nr, nc] = label_id
                heapq.heappush(
                    heap,
                    (
                        max(level, float(values[nr, nc])),
                        sequence,
                        0,
                        nr,
                        nc,
                        label_id,
                    ),
                )
                sequence += 1
    if not np.array_equal(labels > 0, mask):  # pragma: no cover - seeded components cover all
        raise ValueError("foreground watershed left unlabeled foreground pixels")
    return labels


def accumulate_region_features(
    labels: np.ndarray,
    bands: Iterable[FeatureBand],
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate area-weighted region sums and pixel counts from feature bands."""
    array = np.asarray(labels)
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError("region labels must be a 2-D integer array")
    if (array < 0).any():
        raise ValueError("region labels must be non-negative")
    height, width = array.shape
    max_label = int(array.max(initial=0))
    sums: np.ndarray | None = None
    counts: np.ndarray | None = None
    for band in bands:
        if not isinstance(band, FeatureBand):
            raise ValueError("feature bands must be FeatureBand instances")
        if band.y0 < 0 or band.y1 > height:
            raise ValueError("feature band rows leave the label canvas")
        if band.y1 - band.y0 != band.y1 - band.y0:  # pragma: no cover - structural
            raise ValueError("feature band row bounds are invalid")
        if band.values.shape[0] != band.y1 - band.y0 or band.values.shape[1] != width:
            raise ValueError("feature band shape disagrees with the label canvas")
        channels = int(band.values.shape[2])
        if sums is None:
            sums = np.zeros((max_label + 1, channels), dtype=np.float64)
            counts = np.zeros(max_label + 1, dtype=np.int64)
        elif channels != sums.shape[1]:
            raise ValueError("feature bands disagree on channel count")
        labels_band = array[band.y0 : band.y1]
        mask = band.valid & (labels_band > 0)
        if not mask.any():
            continue
        flat_labels = labels_band[mask]
        flat_values = np.asarray(band.values[mask], dtype=np.float64)
        np.add.at(sums, flat_labels, flat_values)
        np.add.at(counts, flat_labels, 1)
    if sums is None or counts is None:
        raise ValueError("no feature bands were supplied")
    return sums, counts


def _reindex_labels(labels: np.ndarray) -> np.ndarray:
    old_ids = [int(value) for value in np.unique(labels) if value > 0]
    output = np.zeros_like(labels)
    for new_id, old_id in enumerate(old_ids, 1):
        output[labels == old_id] = new_id
    return output


def _region_adjacency(labels: np.ndarray) -> dict[int, set[int]]:
    height, width = labels.shape
    adjacency: dict[int, set[int]] = {
        int(value): set() for value in np.unique(labels) if value > 0
    }
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            r0 = max(0, -dr)
            r1 = min(height, height - dr)
            c0 = max(0, -dc)
            c1 = min(width, width - dc)
            first = labels[r0:r1, c0:c1]
            second = labels[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
            mask = (first > 0) & (second > 0) & (first != second)
            if not mask.any():
                continue
            pairs = np.unique(np.stack([first[mask], second[mask]], axis=1), axis=0)
            for left, right in pairs:
                left_id, right_id = int(left), int(right)
                adjacency[left_id].add(right_id)
                adjacency[right_id].add(left_id)
    return adjacency


def _require_stats(labels: np.ndarray, sums: np.ndarray, counts: np.ndarray) -> None:
    max_label = int(labels.max(initial=0))
    if sums.ndim != 2 or counts.ndim != 1:
        raise ValueError("region sums/counts must be 2-D/1-D arrays")
    if sums.shape[0] != counts.shape[0] or sums.shape[0] <= max_label:
        raise ValueError("region sums/counts do not cover the label ids")
    for region_id in (int(value) for value in np.unique(labels) if value > 0):
        if int(counts[region_id]) <= 0:
            raise ValueError(f"region {region_id} has no feature pixels")
        if not np.isfinite(sums[region_id]).all():
            raise ValueError(f"region {region_id} has non-finite feature sums")


def _merge_region_into_neighbor(
    labels: np.ndarray,
    sums: np.ndarray,
    counts: np.ndarray,
    adjacency: dict[int, set[int]],
    active: set[int],
    region_id: int,
) -> None:
    neighbors = sorted(
        neighbor
        for neighbor in adjacency.get(region_id, ())
        if neighbor in active and neighbor != region_id
    )
    if not neighbors:
        labels[labels == region_id] = 0
        sums[region_id] = 0.0
        counts[region_id] = 0
        for neighbor in adjacency.get(region_id, ()):
            adjacency[neighbor].discard(region_id)
        adjacency.pop(region_id, None)
        active.discard(region_id)
        return
    mean = sums[region_id] / float(counts[region_id])
    best_neighbor: int | None = None
    best_key: tuple[float, int] | None = None
    for neighbor in neighbors:
        neighbor_mean = sums[neighbor] / float(counts[neighbor])
        distance = float(np.linalg.norm(mean - neighbor_mean))
        key = (distance, neighbor)
        if best_key is None or key < best_key:
            best_key = key
            best_neighbor = neighbor
    assert best_neighbor is not None
    labels[labels == region_id] = best_neighbor
    sums[best_neighbor] += sums[region_id]
    counts[best_neighbor] += counts[region_id]
    sums[region_id] = 0.0
    counts[region_id] = 0
    previous_neighbors = list(adjacency.get(region_id, ()))
    for neighbor in previous_neighbors:
        adjacency[neighbor].discard(region_id)
    adjacency[best_neighbor].discard(region_id)
    for neighbor in previous_neighbors:
        if neighbor == best_neighbor or neighbor not in active:
            continue
        adjacency[best_neighbor].add(neighbor)
        adjacency[neighbor].add(best_neighbor)
    adjacency.pop(region_id, None)
    active.discard(region_id)


def absorb_small_regions(
    labels: np.ndarray,
    sums: np.ndarray,
    counts: np.ndarray,
    min_area: int,
) -> np.ndarray:
    """Iteratively merge/remove below-threshold regions by Euclidean mean distance."""
    array = np.asarray(labels)
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError("region labels must be a 2-D integer array")
    if (array < 0).any():
        raise ValueError("region labels must be non-negative")
    if isinstance(min_area, bool) or not isinstance(min_area, int) or min_area < 0:
        raise ValueError("min_area must be a non-negative integer")
    result = array.copy()
    sum_copy = np.asarray(sums, dtype=np.float64).copy()
    count_copy = np.asarray(counts, dtype=np.int64).copy()
    _require_stats(result, sum_copy, count_copy)
    active = {int(value) for value in np.unique(result) if value > 0}
    adjacency = _region_adjacency(result)
    while min_area > 0:
        small = [region for region in active if int(count_copy[region]) < min_area]
        if not small:
            break
        region_id = min(small, key=lambda value: (int(count_copy[value]), value))
        _merge_region_into_neighbor(
            result, sum_copy, count_copy, adjacency, active, region_id
        )
    return _reindex_labels(result)


def _region_means(
    labels: np.ndarray,
    bands: Iterable[FeatureBand],
) -> tuple[np.ndarray, tuple[int, ...]]:
    sums, counts = accumulate_region_features(labels, bands)
    ids = tuple(int(value) for value in np.unique(labels) if value > 0)
    if not ids:
        return np.zeros((0, sums.shape[1]), dtype=np.float64), ()
    means = np.zeros((len(ids), sums.shape[1]), dtype=np.float64)
    for index, region_id in enumerate(ids):
        count = int(counts[region_id])
        if count <= 0:
            raise ValueError(f"region {region_id} has no feature pixels")
        mean = sums[region_id] / float(count)
        if not np.isfinite(mean).all() or float(np.linalg.norm(mean)) == 0.0:
            raise ValueError(f"region {region_id} has zero or non-finite mean feature")
        means[index] = mean
    return means, ids


def cap_atomic_regions(
    labels: np.ndarray,
    feature_bands_factory: Callable[[], Iterable[FeatureBand]],
    max_regions: int = 999,
) -> np.ndarray:
    """Apply the reference fit-phase atomic-region cap with post-split recomputation."""
    array = np.asarray(labels)
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError("region labels must be a 2-D integer array")
    if (array < 0).any():
        raise ValueError("region labels must be non-negative")
    if not callable(feature_bands_factory):
        raise ValueError("feature_bands_factory must be callable")
    if isinstance(max_regions, bool) or not isinstance(max_regions, int) or max_regions < 1:
        raise ValueError("max_regions must be a positive integer")
    ids = tuple(int(value) for value in np.unique(array) if value > 0)
    if len(ids) <= max_regions:
        return array.copy()
    means, region_ids = _region_means(array, feature_bands_factory())
    distances = pdist(means, metric="cosine")
    if distances.size and not np.isfinite(distances).all():
        raise ValueError("region means produce non-finite cosine distances")
    tree = linkage(distances, method="average")
    cluster_ids = fcluster(tree, t=max_regions, criterion="maxclust")
    clustered = np.zeros_like(array)
    for region_id, cluster_id in zip(region_ids, cluster_ids):
        clustered[array == region_id] = int(cluster_id)
    split = np.zeros_like(array)
    current = 1
    for part_id in sorted(int(value) for value in np.unique(clustered) if value > 0):
        binary = clustered == part_id
        connected, count = ndi_label(binary, structure=_FOUR_CONNECTED)
        for component in range(1, int(count) + 1):
            split[connected == component] = current
            current += 1
    split_ids = [int(value) for value in np.unique(split) if value > 0]
    if len(split_ids) <= max_regions:
        return _reindex_labels(split)
    # Splitting can produce new components; recompute their statistics from a
    # fresh band replay before any further smallest-region absorption.
    sums, counts = accumulate_region_features(split, feature_bands_factory())
    _require_stats(split, sums, counts)
    active = set(split_ids)
    adjacency = _region_adjacency(split)
    while len(active) > max_regions:
        region_id = min(active, key=lambda value: (int(counts[value]), value))
        _merge_region_into_neighbor(
            split, sums, counts, adjacency, active, region_id
        )
    return _reindex_labels(split)


def pool_region_features(
    labels: np.ndarray,
    bands: Iterable[FeatureBand],
) -> tuple[np.ndarray, tuple[int, ...]]:
    """L2-normalize region means after area-weighted pooling of normalized pixels."""
    array = np.asarray(labels)
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError("region labels must be a 2-D integer array")
    if (array < 0).any():
        raise ValueError("region labels must be non-negative")
    sums, counts = accumulate_region_features(array, bands)
    ids = tuple(int(value) for value in np.unique(array) if value > 0)
    if not ids:
        return np.zeros((0, sums.shape[1]), dtype=np.float32), ()
    descriptors = np.zeros((len(ids), sums.shape[1]), dtype=np.float64)
    for index, region_id in enumerate(ids):
        count = int(counts[region_id])
        if count <= 0:
            raise ValueError(f"region {region_id} has no feature pixels")
        mean = sums[region_id] / float(count)
        norm = float(np.linalg.norm(mean))
        if not np.isfinite(mean).all() or not np.isfinite(norm) or norm == 0.0:
            raise ValueError(f"region {region_id} has zero or non-finite mean feature")
        descriptors[index] = mean / norm
    return descriptors.astype(np.float32), ids


def segment_regions(
    image_rgb: np.ndarray,
    foreground: np.ndarray,
    *,
    working_hw: tuple[int, int],
    feature_bands_factory: Callable[[], Iterable[FeatureBand]],
    params: RegionParams,
    apply_atomic_cap: bool,
) -> RegionPool:
    """Run the reference-aligned structure-only region pipeline on one working image."""
    if not isinstance(params, RegionParams):
        raise ValueError("params must be a RegionParams instance")
    if not callable(feature_bands_factory):
        raise ValueError("feature_bands_factory must be callable")
    if not isinstance(apply_atomic_cap, bool):
        raise ValueError("apply_atomic_cap must be a Boolean")
    rgb = np.asarray(image_rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("image_rgb must be [H,W,3]")
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    if (height, width) != (int(working_hw[0]), int(working_hw[1])):
        raise ValueError("image_rgb does not match working_hw")
    if not np.isfinite(rgb).all():
        raise ValueError("image_rgb must be finite")
    mask = np.asarray(foreground)
    if mask.ndim != 2 or mask.dtype is not np.dtype(bool):
        raise ValueError("foreground must be a Boolean 2-D array")
    if mask.shape != (height, width):
        raise ValueError("foreground shape does not match image_rgb")
    if not mask.any():
        raise ValueError("foreground support is empty")
    gray = (
        rgb[:, :, 0].astype(np.float64) * 0.2989
        + rgb[:, :, 1].astype(np.float64) * 0.5870
        + rgb[:, :, 2].astype(np.float64) * 0.1140
    )
    edge = ramp_contrast(gray, params.ramp_width)
    span = float(edge.max() - edge.min())
    edge = (edge - float(edge.min())) / (span + 1e-8)
    labels = watershed_regions(edge, mask, seed_distance=params.seed_distance)
    sums, counts = accumulate_region_features(labels, feature_bands_factory())
    labels = absorb_small_regions(labels, sums, counts, params.min_region_area)
    if apply_atomic_cap:
        labels = cap_atomic_regions(
            labels,
            feature_bands_factory,
            max_regions=params.max_atomic_regions,
        )
    descriptors, region_ids = pool_region_features(labels, feature_bands_factory())
    return RegionPool(labels=labels, descriptors=descriptors, region_ids=region_ids)
