"""Final source-space semantic regions, their counts and their scores.

Regions are derived from the published class labels and the verified support, per
class, with the requested 4/8 connectivity. Nothing is smoothed, filled or
speck-removed. A score is the mean predicted probability of that class on the
region's own pixels; a connectivity-only recomputation can change the counts but
cannot invent new scores.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .records import MaskObject

__all__ = ["extract_regions", "filter_regions", "counts_by_class"]


def _structure(connectivity: int) -> np.ndarray:
    if connectivity == 8:
        return np.ones((3, 3), dtype=np.uint8)
    return np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)


def extract_regions(
    labels: np.ndarray,
    support: np.ndarray,
    *,
    probabilities: np.ndarray | None = None,
    connectivity: int = 8,
) -> tuple[MaskObject, ...]:
    """One scored object per final same-class connected region."""
    from scipy.ndimage import label as label_regions

    from ...data.masks import require_pycocotools

    values = np.asarray(labels)
    valid = np.asarray(support)
    if values.shape != valid.shape or values.ndim != 2:
        raise ValueError("labels and support must be equal 2-D arrays")
    if valid.dtype is not np.dtype(bool):
        raise ValueError("support must be Boolean")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    mask_utils = require_pycocotools()
    structure = _structure(connectivity)
    objects: list[MaskObject] = []
    for class_id in np.unique(values[valid]):
        class_id = int(class_id)
        if class_id == 0:
            continue  # background is not a region
        mask = valid & (values == class_id)
        components, count = label_regions(mask, structure=structure)
        for component in range(1, int(count) + 1):
            region = components == component
            area = int(region.sum())
            if area == 0:  # pragma: no cover - components are non-empty
                continue
            packed = mask_utils.encode(np.asfortranarray(region.astype(np.uint8)))
            rows, columns = np.nonzero(region)
            if probabilities is None:
                score = 0.0
                basis = "unavailable"
            else:
                score = float(
                    np.asarray(probabilities)[class_id][region].mean()
                )
                basis = "mean-class-probability"
            objects.append(
                MaskObject(
                    object_id=f"class{class_id}-{len(objects) + 1:04d}",
                    class_id=class_id,
                    mask_rle={
                        "size": [int(values.shape[0]), int(values.shape[1])],
                        "counts": packed["counts"].decode("ascii"),
                    },
                    bbox_xywh=(
                        int(columns.min()),
                        int(rows.min()),
                        int(columns.max() - columns.min() + 1),
                        int(rows.max() - rows.min() + 1),
                    ),
                    area=area,
                    score=score,
                    score_basis=basis,
                )
            )
    return tuple(objects)


def filter_regions(
    labels: np.ndarray,
    objects: tuple[MaskObject, ...],
    *,
    canvas_pixels: int,
    min_score: float = 0.0,
    min_area_fraction: float = 0.0,
) -> tuple[np.ndarray, tuple[MaskObject, ...], int]:
    """Drop regions below a score or area floor and clear their pixels to background.

    Thresholds are strict: a region equal to the floor is kept. Area is measured
    against every source-canvas pixel, matching the discovery area control. Kept
    regions keep their pixels, scores and order; identities are renumbered so a
    filtered product has no gaps.
    """
    from dataclasses import replace

    from ...data.masks import require_pycocotools

    if min_score < 0 or min_area_fraction < 0:
        raise ValueError("region filters must be non-negative")
    if min_score == 0 and min_area_fraction == 0:
        return np.asarray(labels), tuple(objects), 0
    mask_utils = require_pycocotools()
    floor = float(min_area_fraction) * int(canvas_pixels)
    cleared = np.array(labels, copy=True)
    kept: list[MaskObject] = []
    rejected = 0
    for obj in objects:
        if obj.score < float(min_score) or obj.area < floor:
            decoded = np.asarray(mask_utils.decode(dict(obj.mask_rle)), dtype=bool)
            if decoded.shape != cleared.shape:  # pragma: no cover - RLE size is validated
                raise ValueError(
                    f"region {obj.object_id} decodes to {decoded.shape}, not {cleared.shape}"
                )
            cleared[decoded] = 0
            rejected += 1
            continue
        kept.append(obj)
    renumbered = tuple(
        replace(obj, object_id=f"class{obj.class_id}-{index:04d}")
        for index, obj in enumerate(kept, start=1)
    )
    return cleared, renumbered, rejected


def counts_by_class(objects: tuple[MaskObject, ...]) -> dict[int, int]:
    """Regions per class; part regions never sum to a physical insect count."""
    counts: dict[int, int] = {}
    for obj in objects:
        counts[obj.class_id] = counts.get(obj.class_id, 0) + 1
    return counts
