"""Classification multi-view probability fusion and recipe identity."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from otuformer.constants import EVAL_TRANSFORM_CHOICES


def stable_log_softmax(logits: np.ndarray) -> np.ndarray:
    """Stable natural-log softmax over rows in float64."""
    matrix = np.asarray(logits, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ValueError("logits must be a nonempty 2-D [rows, classes] array")
    if not np.isfinite(matrix).all():
        raise ValueError("logits must be finite")
    row_max = matrix.max(axis=1, keepdims=True)
    shifted = matrix - row_max
    log_denominator = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    result = shifted - log_denominator
    if not np.isfinite(result).all():
        raise ValueError("log probabilities are not finite")
    return result


def mean_view_log_probabilities(log_probabilities: Sequence[np.ndarray]) -> np.ndarray:
    """Equal-mean probability fusion expressed in stable natural log space.

    Each input must be a nonempty finite ``[rows, classes]`` view of normalized
    natural log probabilities. The returned value is
    ``logsumexp(view_log_probabilities, axis=0) - log(view_count)``.
    """
    if isinstance(log_probabilities, (str, bytes)) or not isinstance(
        log_probabilities, Sequence
    ):
        raise ValueError("log_probabilities must be an explicit sequence of arrays")
    if len(log_probabilities) < 1:
        raise ValueError("mean_view_log_probabilities requires at least one view")
    arrays: list[np.ndarray] = []
    shape: tuple[int, int] | None = None
    for index, value in enumerate(log_probabilities):
        array = np.asarray(value, dtype=np.float64)
        if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
            raise ValueError(
                f"view {index} log probabilities must be a nonempty [rows, classes] array"
            )
        if shape is None:
            shape = (int(array.shape[0]), int(array.shape[1]))
        elif (int(array.shape[0]), int(array.shape[1])) != shape:
            raise ValueError("multi-view log probabilities must share the same shape")
        if not np.isfinite(array).all():
            raise ValueError(f"view {index} log probabilities must be finite")
        row_max = array.max(axis=1, keepdims=True)
        row_lse = row_max + np.log(np.exp(array - row_max).sum(axis=1, keepdims=True))
        if not np.isfinite(row_lse).all() or bool(
            (np.abs(row_lse) > 1e-6).any()
        ):
            raise ValueError(
                f"view {index} log probabilities must be normalized per row "
                "(logsumexp over classes must equal zero)"
            )
        arrays.append(array)
    stacked = np.stack(arrays, axis=0)
    maximum = stacked.max(axis=0)
    shifted = stacked - maximum
    fused = maximum + np.log(np.exp(shifted).sum(axis=0)) - math.log(len(arrays))
    if not np.isfinite(fused).all():
        raise ValueError("fused log probabilities are not finite")
    return fused


def classification_inference_recipe(
    base_size: int,
    sizes: Sequence[int],
    *,
    eval_transform: str,
    gallery: bool,
) -> dict[str, Any]:
    """Build the A3 classification inference recipe record."""
    if type(base_size) is not int or base_size <= 0:
        raise ValueError("base_size must be a positive integer")
    if isinstance(sizes, (str, bytes)) or not isinstance(sizes, Sequence):
        raise ValueError("sizes must be an explicit sequence of positive integers")
    normalized: list[int] = []
    for value in sizes:
        if type(value) is not int or value <= 0:
            raise ValueError("sizes must contain positive integers")
        normalized.append(value)
    if not normalized:
        raise ValueError("sizes must contain at least the base view")
    if normalized[0] != base_size:
        raise ValueError("sizes must start with base_size")
    if len(set(normalized)) != len(normalized):
        raise ValueError("sizes must not repeat")
    if eval_transform not in EVAL_TRANSFORM_CHOICES:
        raise ValueError(
            f"eval_transform must be one of {EVAL_TRANSFORM_CHOICES}, got {eval_transform!r}"
        )
    if not isinstance(gallery, bool):
        raise ValueError("gallery must be a Boolean")
    recipe: dict[str, Any] = {
        "kind": "classification",
        "base_size": base_size,
        "sizes": normalized,
        "reduction": "mean-probability",
        "eval_transform": eval_transform,
    }
    if gallery:
        recipe["gallery_reduction"] = "mean-l2"
    return recipe


def validate_classification_inference_recipe(
    recipe: Mapping[str, Any], *, gallery: bool | None = None
) -> dict[str, Any]:
    """Validate and copy an A3 classification inference recipe."""
    if not isinstance(recipe, Mapping):
        raise ValueError("classification inference_recipe must be a mapping")
    expected = {"kind", "base_size", "sizes", "reduction", "eval_transform"}
    gallery_key = "gallery_reduction"
    if gallery_key in recipe:
        expected.add(gallery_key)
    if set(recipe) != expected:
        raise ValueError(
            "classification inference_recipe must hold exactly "
            f"{sorted(expected)}, got {sorted(recipe)}"
        )
    if recipe["kind"] != "classification":
        raise ValueError("classification inference_recipe kind must be 'classification'")
    if recipe["reduction"] != "mean-probability":
        raise ValueError(
            "classification inference_recipe reduction must be 'mean-probability'"
        )
    if gallery_key in recipe and recipe[gallery_key] != "mean-l2":
        raise ValueError("classification gallery_reduction must be 'mean-l2'")
    present_gallery = gallery_key in recipe
    if gallery is True and not present_gallery:
        raise ValueError(
            "classification gallery-cosine requires gallery_reduction='mean-l2'"
        )
    if gallery is False and present_gallery:
        raise ValueError(
            "classification inference_recipe records gallery_reduction for "
            "gallery-cosine only"
        )
    return classification_inference_recipe(
        recipe["base_size"],
        recipe["sizes"],
        eval_transform=recipe["eval_transform"],
        gallery=present_gallery,
    )


__all__ = [
    "classification_inference_recipe",
    "mean_view_log_probabilities",
    "stable_log_softmax",
    "validate_classification_inference_recipe",
]
