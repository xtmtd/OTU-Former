"""Global equal-weight multi-scale descriptor aggregation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import torch


def descriptor_inference_recipe(
    base_size: int,
    sizes: Sequence[int],
    eval_transform: str,
) -> dict:
    """Build the A3 multi-view descriptor identity record."""
    return validate_descriptor_inference_recipe(
        {
            "kind": "descriptor",
            "base_size": base_size,
            "sizes": list(sizes),
            "reduction": "mean-l2",
            "eval_transform": eval_transform,
        }
    )


def validate_descriptor_inference_recipe(recipe: Mapping) -> dict:
    """Validate and copy the exact unversioned A3 descriptor recipe."""
    from otuformer.constants import EVAL_TRANSFORM_CHOICES

    if not isinstance(recipe, Mapping):
        raise ValueError("descriptor inference_recipe must be a mapping")
    expected = {"kind", "base_size", "sizes", "reduction", "eval_transform"}
    if set(recipe) != expected:
        raise ValueError(
            "descriptor inference_recipe must hold exactly "
            f"{sorted(expected)}, got {sorted(recipe)}"
        )
    if recipe["kind"] != "descriptor":
        raise ValueError("descriptor inference_recipe kind must be 'descriptor'")
    if recipe["reduction"] != "mean-l2":
        raise ValueError("descriptor inference_recipe reduction must be 'mean-l2'")
    eval_transform = recipe["eval_transform"]
    if eval_transform not in EVAL_TRANSFORM_CHOICES:
        raise ValueError(
            f"descriptor inference_recipe eval_transform must be one of "
            f"{EVAL_TRANSFORM_CHOICES}, got {eval_transform!r}"
        )
    base = recipe["base_size"]
    sizes = recipe["sizes"]
    if type(base) is not int or base <= 0:
        raise ValueError("descriptor inference_recipe base_size must be a positive integer")
    if not isinstance(sizes, (list, tuple)) or not sizes:
        raise ValueError("descriptor inference_recipe sizes must be a nonempty integer list")
    normalized: list[int] = []
    for size in sizes:
        if type(size) is not int or size <= 0:
            raise ValueError("descriptor inference_recipe sizes must hold positive integers")
        normalized.append(size)
    if normalized[0] != base:
        raise ValueError("descriptor inference_recipe sizes must start with base_size")
    if len(set(normalized)) != len(normalized):
        raise ValueError("descriptor inference_recipe sizes must be unique")
    return {
        "kind": "descriptor",
        "base_size": base,
        "sizes": normalized,
        "reduction": "mean-l2",
        "eval_transform": eval_transform,
    }


def _normalize_rows(values: torch.Tensor, *, message: str) -> torch.Tensor:
    """Stable per-row L2 normalization without overflow or underflow masking."""
    if not bool(torch.isfinite(values).all()):
        raise ValueError(message)
    scale = values.abs().amax(dim=1, keepdim=True)
    if bool((scale <= 0).any()):
        raise ValueError(message)
    scaled = values / scale
    norms = torch.linalg.vector_norm(scaled, dim=1, keepdim=True)
    if not bool(torch.isfinite(norms).all()) or bool((norms <= 0).any()):
        raise ValueError(message)
    return scaled / norms


def mean_l2_descriptors(views: Sequence[torch.Tensor]) -> torch.Tensor:
    """Mean-L2-normalize equal-width finite 2-D descriptor views."""
    if not isinstance(views, Sequence) or isinstance(views, (str, bytes)):
        raise ValueError("views must be an explicit sequence of tensors")
    if not views:
        raise ValueError("mean_l2_descriptors requires at least one view")
    tensors: list[torch.Tensor] = []
    dtype: torch.dtype | None = None
    shape: torch.Size | None = None
    for view in views:
        if not isinstance(view, torch.Tensor):
            raise ValueError("views must contain torch tensors")
        if view.dim() != 2:
            raise ValueError("descriptor views must be 2-D [batch, width] tensors")
        if view.shape[0] < 1 or view.shape[1] < 1:
            raise ValueError("descriptor views must have positive batch and width")
        if shape is None:
            shape = view.shape
        elif view.shape != shape:
            raise ValueError("descriptor views must share the same [batch, width] shape")
        if not view.is_floating_point():
            raise ValueError("descriptor views must use a floating dtype")
        work = view if view.dtype in (torch.float32, torch.float64) else view.to(torch.float32)
        tensors.append(
            _normalize_rows(work, message="descriptor views must be finite and nonzero")
        )
        dtype = work.dtype if dtype is None or work.dtype == torch.float64 else dtype
    assert shape is not None and dtype is not None
    stacked = torch.stack([view.to(dtype) for view in tensors], dim=0)
    averaged = stacked.mean(dim=0)
    result = _normalize_rows(
        averaged, message="averaged descriptor vectors must be finite and nonzero"
    )
    if not bool(torch.isfinite(result).all()):
        raise ValueError("fused descriptor vectors must be finite")
    return result


__all__ = [
    "descriptor_inference_recipe",
    "mean_l2_descriptors",
    "validate_descriptor_inference_recipe",
]
