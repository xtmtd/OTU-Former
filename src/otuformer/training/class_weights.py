"""CB-DRW arithmetic shared by ``finetune`` and the downstream linear head.

This module is the single implementation of class-balanced effective-number
weights, the deferred-reweighting ramp and the manifest-wide denominator.
``otuformer.training.finetune_support`` re-exports it so its existing callers and
its numeric semantics stay unchanged (design 2026-11-24 §3: "factor CB-DRW
arithmetic once from finetune").

Nothing here trains, reads a file or touches a device policy beyond the CPU
float64 the small weight vector needs.
"""

from __future__ import annotations

import math
from fractions import Fraction

import torch

CB_DRW_BETA = 0.99

CB_DRW_MAX_CLASS_WEIGHT = 3.0

CB_DRW_START_FRACTION = 0.5

CB_DRW_RAMP_FRACTION = 0.1


def effective_number_class_weights(
    counts, *, beta: float = CB_DRW_BETA, cap: float = CB_DRW_MAX_CLASS_WEIGHT
) -> torch.Tensor:
    """Class-Balanced effective-number weights, sample-mean normalized then capped.

    Normalization uses the training counts, and the cap applies to the target
    class weight before the manifest-wide denominator, so the final effective
    coefficient can exceed ``cap``.
    """
    # Compute in CPU float64: MPS has no float64, and the tiny class-weight
    # vector never needs to live on the accelerator.
    values = torch.as_tensor(counts).cpu().to(torch.float64)
    raw = (1.0 - beta) / (1.0 - torch.pow(beta, values))
    row_mean = float((raw * values).sum() / values.sum())
    return torch.clamp(raw / row_mean, max=cap)


def drw_lambda(
    completed_steps: int, total_steps: int, *, fractions: tuple[float | Fraction, float | Fraction] | None = None
) -> float:
    """Interpolate on pre-update indices; finetune keeps its original schedule."""
    if fractions is None:
        start = int(total_steps * CB_DRW_START_FRACTION)
        ramp = int(total_steps * CB_DRW_RAMP_FRACTION)
    else:
        start_fraction, ramp_fraction = (
            value if isinstance(value, Fraction) else Fraction(str(value))
            for value in fractions
        )
        last = total_steps - 1
        start = math.floor(start_fraction * last)
        end = min(last, math.ceil((start_fraction + ramp_fraction) * last)) if ramp_fraction else start
        ramp = end - start
    if ramp <= 0:
        return 1.0 if completed_steps >= start else 0.0
    return min(max((completed_steps - start) / ramp, 0.0), 1.0)


def cb_drw_class_weights(
    target: torch.Tensor, completed_steps: int, total_steps: int
) -> torch.Tensor:
    lam = drw_lambda(completed_steps, total_steps)
    return 1.0 + lam * (target - 1.0)


def cb_drw_r_bar(class_weights: torch.Tensor, training_counts) -> float:
    """Manifest-wide mean row weight; never depends on the current batch."""
    counts = torch.as_tensor(
        training_counts, dtype=class_weights.dtype, device=class_weights.device
    )
    return float((class_weights * counts).sum() / counts.sum())


def weighted_ce(
    per_row: torch.Tensor, labels: torch.Tensor, class_weights: torch.Tensor, r_bar: float
) -> torch.Tensor:
    """``sum_i(w[label_i] * CE_i) / (actual_batch_size * r_bar)``."""
    return (class_weights[labels] * per_row).sum() / (per_row.numel() * r_bar)


# Private aliases kept so existing private-name imports in ``finetune_loop`` and
# the training tests keep working unchanged.
_effective_number_class_weights = effective_number_class_weights
_drw_lambda = drw_lambda
_cb_drw_class_weights = cb_drw_class_weights
_cb_drw_r_bar = cb_drw_r_bar
_weighted_ce = weighted_ce

__all__ = [
    "CB_DRW_BETA",
    "CB_DRW_MAX_CLASS_WEIGHT",
    "CB_DRW_START_FRACTION",
    "CB_DRW_RAMP_FRACTION",
    "effective_number_class_weights",
    "drw_lambda",
    "cb_drw_class_weights",
    "cb_drw_r_bar",
    "weighted_ce",
]