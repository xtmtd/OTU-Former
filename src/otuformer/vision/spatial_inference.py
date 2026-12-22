"""Shared spatial window planning and cross-scale identity validation."""

from __future__ import annotations

import math
from typing import Any, Mapping

__all__ = [
    "WINDOW_LIMIT",
    "TOTAL_WINDOW_LIMIT",
    "plan_windows",
    "total_windows",
    "smallest_tile_within_budget",
    "validate_scale_identity",
]

#: v1 per-image safety limit on the number of sliding windows at one scale.
WINDOW_LIMIT = 4096
#: Cross-scale limit: the sum of every scale's windows for one image.
TOTAL_WINDOW_LIMIT = 8192

#: Identity fields that must match across TTA scales; the rest is derived from size.
_TTA_INVARIANT_KEYS = (
    "checkpoint_sha256",
    "model_name",
    "branch",
    "source_preset",
    "layers",
    "source_widths",
    "norm",
    "norm_module",
    "epsilon",
    "l2",
    "norm_order",
    "l2_order",
    "normalization",
    "prefix_tokens",
    "register_tokens",
    "added_register_tokens",
    "eval_transform",
    "patch_hw",
)
#: Positional fields that legitimately change with the requested size.
_TTA_SCALE_POSITION_KEYS = ("target_input_hw", "target_grid_hw")


def _line_starts(length: int, tile: int, stride: int) -> tuple[int, ...]:
    if length <= tile:
        return (0,)
    starts: list[int] = []
    start = 0
    while start < length - tile:
        starts.append(start)
        start += stride
    starts.append(length - tile)
    return tuple(starts)


def plan_windows(
    width: int, height: int, *, tile_size: int, overlap: float
) -> tuple[tuple[int, int, int, int], ...]:
    """Plan row-major windows before allocating anything, with a hard window cap."""
    width, height = int(width), int(height)
    tile = int(tile_size)
    if width <= 0 or height <= 0:
        raise ValueError("the image extent must be positive")
    if tile <= 0:
        raise ValueError("tile_size must be a positive integer")
    if isinstance(overlap, bool) or not isinstance(overlap, (int, float)):
        raise ValueError("tile_overlap must be a number in [0,1)")
    overlap = float(overlap)
    if not math.isfinite(overlap) or not 0.0 <= overlap < 1.0:
        raise ValueError("tile_overlap must be finite and in [0,1)")
    stride = max(1, int(math.floor(tile * (1.0 - overlap))))
    columns = 1 + max(0, width - tile + stride - 1) // stride
    rows = 1 + max(0, height - tile + stride - 1) // stride
    count = columns * rows
    if count > WINDOW_LIMIT:
        raise ValueError(
            f"sliding prediction needs {count} windows ({columns}x{rows}) for a "
            f"{width}x{height} image at tile {tile} and overlap {overlap}; the v1 "
            f"limit is {WINDOW_LIMIT}; use a larger --tile-size or a smaller "
            "--tile-overlap"
        )
    x_starts = _line_starts(width, tile, stride)
    y_starts = _line_starts(height, tile, stride)
    windows: list[tuple[int, int, int, int]] = []
    for top in y_starts:
        for left in x_starts:
            windows.append(
                (left, top, min(left + tile, width), min(top + tile, height))
            )
    if len(windows) != count:  # pragma: no cover - planning is arithmetic
        raise ValueError("window planning is inconsistent with its own count")
    return tuple(windows)


def total_windows(
    width: int, height: int, *, tile_size: int, overlap: float, scale_count: int
) -> int:
    """Planned windows for one image across all scales."""
    if int(scale_count) < 1:
        raise ValueError("scale_count must be positive")
    return len(plan_windows(width, height, tile_size=tile_size, overlap=overlap)) * int(scale_count)


def smallest_tile_within_budget(
    width: int, height: int, *, overlap: float, scale_count: int, start: int
) -> int | None:
    """Smallest source tile whose total window count fits the cross-scale budget."""
    limit = max(int(width), int(height), int(start))
    tile = max(1, int(start))
    while tile <= limit:
        if total_windows(
            width, height, tile_size=tile, overlap=overlap, scale_count=scale_count
        ) <= TOTAL_WINDOW_LIMIT:
            return tile
        tile += 32
    return None


def validate_scale_identity(
    reference: Mapping[str, Any], other: Mapping[str, Any]
) -> list[str]:
    """Compare an extra scale's identity against the fitted reference identity."""
    problems: list[str] = []
    for key in _TTA_INVARIANT_KEYS:
        if reference.get(key) != other.get(key):
            problems.append(f"{key}: {other.get(key)!r} != {reference.get(key)!r}")
    reference_position = dict(reference.get("position") or {})
    other_position = dict(other.get("position") or {})
    for key in _TTA_SCALE_POSITION_KEYS:
        reference_position.pop(key, None)
        other_position.pop(key, None)
    if reference_position and other_position:
        if reference_position != other_position:
            problems.append(
                f"position: {other_position!r} != {reference_position!r} "
                "(native grid and interpolation policy must match)"
            )
    elif other_position and not reference_position:
        if list(other_position.get("native_input_hw") or []) != list(reference.get("input_hw") or []):
            problems.append(
                f"position.native_input_hw {other_position.get('native_input_hw')!r} "
                f"does not name the fitted size {reference.get('input_hw')!r}"
            )
        if list(other_position.get("native_grid_hw") or []) != list(reference.get("grid_hw") or []):
            problems.append(
                f"position.native_grid_hw {other_position.get('native_grid_hw')!r} "
                f"does not name the fitted grid {reference.get('grid_hw')!r}"
            )
        if not other_position.get("policy"):
            problems.append("position.policy is missing on a resampled scale")
    elif reference_position and not other_position:
        if list(reference_position.get("native_input_hw") or []) != list(other.get("input_hw") or []):
            problems.append(
                f"the extra scale {other.get('input_hw')!r} is neither the fitted size nor "
                f"a resampling of the fitted native size "
                f"{reference_position.get('native_input_hw')!r}"
            )
    return problems
