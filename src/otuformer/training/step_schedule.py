"""Stepwise (per-update) LR kernels shared by pretraining and segmentation.

Extracted verbatim from the pretraining recipe so its arrays and resume
behaviour stay unchanged; neither teacher-momentum nor teacher-temperature
schedules belong here.
"""

from __future__ import annotations

import numpy as np

__all__ = ["cosine_schedule"]


def cosine_schedule(
    base_value: float,
    final_value: float,
    epochs: int,
    niter_per_ep: int,
    warmup_epochs: float = 0.0,
    start_warmup_value: float = 0.0,
) -> np.ndarray:
    """Per-update float32 schedule: linear warmup, then discrete cosine decay."""
    total_iters = max(1, epochs * niter_per_ep)
    warmup_iters = int(max(0.0, warmup_epochs) * niter_per_ep)
    warmup_iters = min(warmup_iters, total_iters)
    schedule = np.ones(total_iters, dtype=np.float32) * float(final_value)

    if warmup_iters > 0:
        warmup_schedule = np.linspace(
            start_warmup_value,
            base_value,
            warmup_iters,
            dtype=np.float32,
        )
        schedule[:warmup_iters] = warmup_schedule

    iters = np.arange(total_iters, dtype=np.float32)
    after = iters[warmup_iters:]
    if len(after) > 0:
        schedule[warmup_iters:] = final_value + 0.5 * (base_value - final_value) * (
            1 + np.cos(np.pi * (after - warmup_iters) / max(1, len(after)))
        )
    return schedule
