"""Edge-guided boundary refinement of semantic class probabilities.

Fixed, documented parameters: `radius = max(1, round(0.01 * diagonal))` and
`eps = 1e-3` on luma normalized to `[0, 1]`. The filter is a normalized
convolution over the prediction support only: every window sum is divided by the
count of in-frame, supported samples, so padding and unsupported holes never
contribute. A reflect-padding implementation is excluded by the hand-computed
fixture in the tests.

Truth never enters prediction: `void_mask` is supervision input and is not a
parameter of anything here.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "GUIDED_EPS",
    "REFINEMENT_MODES",
    "guided_filter",
    "luma",
    "refine_probabilities",
    "refinement_radius",
]

REFINEMENT_MODES = ("none", "guided")
#: Guided-filter regularization, applied to luma in [0, 1].
GUIDED_EPS = 1e-3


def refinement_radius(width: int, height: int) -> int:
    """Radius for the guided filter: 1% of the image diagonal, at least one pixel."""
    import math

    return max(1, int(round(0.01 * math.hypot(float(width), float(height)))))


def luma(rgb: np.ndarray) -> np.ndarray:
    """Rec.601 luma of an RGB uint8 array, normalized to [0, 1]."""
    values = np.asarray(rgb)
    if values.ndim != 3 or values.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) RGB array, got {values.shape}")
    scaled = values.astype(np.float64) / 255.0
    return 0.299 * scaled[..., 0] + 0.587 * scaled[..., 1] + 0.114 * scaled[..., 2]


def _mean(values: np.ndarray, valid: np.ndarray, size: int) -> np.ndarray:
    """Mean over in-frame, supported samples only (no reflect padding)."""
    from scipy.ndimage import uniform_filter

    mask = valid.astype(np.float64)
    sums = uniform_filter(values * mask, size, mode="constant", cval=0.0) * size
    counts = uniform_filter(mask, size, mode="constant", cval=0.0) * size
    return np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)


def guided_filter(
    guide: np.ndarray,
    source: np.ndarray,
    valid: np.ndarray,
    *,
    radius: int,
    eps: float = GUIDED_EPS,
) -> np.ndarray:
    """Local-linear guided filter with support-aware normalization."""
    guide = np.asarray(guide, dtype=np.float64)
    source = np.asarray(source, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if guide.shape != source.shape or guide.shape != valid.shape:
        raise ValueError("guide, source and valid must share one shape")
    if int(radius) < 1:
        raise ValueError("radius must be positive")
    size = 2 * int(radius) + 1
    mean_i = _mean(guide, valid, size)
    mean_p = _mean(source, valid, size)
    corr_i = _mean(guide * guide, valid, size)
    corr_ip = _mean(guide * source, valid, size)
    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + float(eps))
    b = mean_p - a * mean_i
    return _mean(a, valid, size) * guide + _mean(b, valid, size)


def refine_probabilities(
    probabilities: np.ndarray,
    guide: np.ndarray,
    support: np.ndarray,
    *,
    radius: int | None = None,
    eps: float = GUIDED_EPS,
) -> np.ndarray:
    """Filter every class channel, clip, renormalize, and keep the support.

    Channels are clipped to `[0, 1]` before renormalizing because a local-linear
    filter can leave that range. A pixel whose clipped sum is zero keeps its
    unrefined probabilities instead of a fabricated uniform vector.
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    guide = np.asarray(guide, dtype=np.float64)
    support = np.asarray(support, dtype=bool)
    if probs.ndim != 3:
        raise ValueError(f"probabilities must be (classes, H, W), got {probs.shape}")
    if probs.shape[1:] != guide.shape or probs.shape[1:] != support.shape:
        raise ValueError("probabilities, guide and support must share the image shape")
    if radius is None:
        radius = refinement_radius(support.shape[1], support.shape[0])
    filtered = np.stack(
        [
            np.clip(guided_filter(guide, probs[index], support, radius=radius, eps=eps), 0.0, 1.0)
            for index in range(probs.shape[0])
        ]
    )
    total = filtered.sum(axis=0, keepdims=True)
    renormalized = np.divide(
        filtered,
        np.where(total > 0, total, 1.0),
        out=np.zeros_like(filtered),
        where=total > 0,
    )
    refined = np.where(total > 0, renormalized, probs)
    refined = np.where(support[None, :, :], refined, probs)
    return refined
