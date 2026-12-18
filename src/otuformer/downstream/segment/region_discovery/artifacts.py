"""Region prediction construction, shifted scores and cluster objects."""

from __future__ import annotations

from typing import Mapping

import numpy as np
from scipy.ndimage import label as ndi_label

from ....data.coco_export import encode_rle_mask, mask_bbox_area
from ..records import ClassSchema, MaskObject

__all__ = [
    "SCORE_BASIS",
    "assignment_cluster_scores",
    "build_cluster_objects",
    "cluster_class_schema",
    "shifted_cosine_score",
]

SCORE_BASIS = "mean_cosine_similarity_shifted_0_1"


def shifted_cosine_score(mean_cosine: float) -> float:
    """Map mean cosine similarity deterministically to the product [0,1] range."""
    value = float(mean_cosine)
    if not np.isfinite(value):
        raise ValueError("mean cosine score must be finite")
    shifted = (value + 1.0) / 2.0
    return float(min(1.0, max(0.0, shifted)))


def assignment_cluster_scores(
    unit_labels: np.ndarray,
    cosine_scores: np.ndarray,
) -> dict[int, float]:
    """Mean unit cosine per assigned cluster, shifted to [0,1]."""
    labels = np.asarray(unit_labels)
    scores = np.asarray(cosine_scores, dtype=np.float64)
    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("unit labels and cosine scores must be equal 1-D arrays")
    if not np.isfinite(scores).all():
        raise ValueError("cosine assignment scores must be finite")
    result: dict[int, float] = {}
    for cluster_id in sorted(int(value) for value in np.unique(labels) if value > 0):
        selected = scores[labels == cluster_id]
        if selected.size == 0:  # pragma: no cover - unique label selection
            continue
        result[cluster_id] = shifted_cosine_score(float(selected.mean()))
    return result


def cluster_class_schema(mode: str, k: int) -> ClassSchema:
    """Class map with contiguous cluster source ids 1..K and mode-specific names."""
    if mode not in ("single-image", "cross-image"):
        raise ValueError("region mode must be single-image or cross-image")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("region k must be a positive integer")
    names = (
        tuple(f"cluster-{index}" for index in range(1, k + 1))
        if mode == "single-image"
        else tuple(f"cluster-{index:04d}" for index in range(1, k + 1))
    )
    return ClassSchema.build(names, tuple(range(1, k + 1)))


def build_cluster_objects(
    labels: np.ndarray,
    support: np.ndarray,
    cluster_scores: dict[int, float] | Mapping[int, float],
) -> tuple[MaskObject, ...]:
    """One deterministic 8-connected MaskObject per cluster component."""
    values = np.asarray(labels)
    valid = np.asarray(support)
    if values.ndim != 2 or valid.ndim != 2 or values.shape != valid.shape:
        raise ValueError("labels and support must be equal 2-D arrays")
    if not np.issubdtype(values.dtype, np.integer) or valid.dtype is not np.dtype(bool):
        raise ValueError("labels must be integer and support Boolean")
    if (values < 0).any():
        raise ValueError("labels must be non-negative")
    if bool((values[~valid] > 0).any()):
        raise ValueError("unsupported pixels must carry background label 0")
    objects: list[MaskObject] = []
    connectivity = np.ones((3, 3), dtype=bool)
    for cluster_id in sorted(int(item) for item in np.unique(values[valid]) if item > 0):
        if cluster_id not in cluster_scores:
            raise ValueError(f"cluster {cluster_id} has no assignment score")
        score = float(cluster_scores[cluster_id])
        if not np.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("cluster scores must be finite and inside [0,1]")
        mask = valid & (values == cluster_id)
        components, count = ndi_label(mask, structure=connectivity)
        for component in range(1, int(count) + 1):
            region = components == component
            if not region.any():  # pragma: no cover - components are non-empty
                continue
            rle = encode_rle_mask(region)
            bbox, area = mask_bbox_area(region)
            objects.append(
                MaskObject(
                    object_id=f"cluster{cluster_id}-{len(objects) + 1:04d}",
                    class_id=cluster_id,
                    mask_rle=rle,
                    bbox_xywh=tuple(int(value) for value in bbox),
                    area=int(area),
                    score=score,
                    score_basis=SCORE_BASIS,
                )
            )
    return tuple(objects)
