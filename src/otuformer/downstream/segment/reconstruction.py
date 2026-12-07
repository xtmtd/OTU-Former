"""Coverage-weighted reconstruction of a patch grid at source/view pixels.

One differentiable operator serves training (query each supervised view pixel
centre) and prediction (map each retained original pixel centre into the view).
At a query point the bilinear patch-centre weights ``b_i`` are multiplied by the
geometric coverage fractions ``c_i``; ``D = sum(b_i * c_i)``. For ``D > 0`` the
value is ``sum(b_i * c_i * z_i) / D`` over the positive-weight neighbours only.
A zero denominator is never evaluated, non-finite contributing values are an
error rather than abstention, and no epsilon cutoff is applied.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .records import Reconstruction

__all__ = ["reconstruct", "reconstruct_source", "scaled_coverage"]


def _require_pair(value: Any, what: str) -> tuple[int, int]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{what} must have two entries")
    first, second = (int(item) for item in value)
    if first <= 0 or second <= 0:
        raise ValueError(f"{what} must be positive")
    return (first, second)


def _grid_geometry(
    values: torch.Tensor,
    coverage: torch.Tensor,
    view_xy: torch.Tensor,
    *,
    view_hw: tuple[int, int],
    patch_hw: tuple[int, int],
) -> tuple[int, int, int, int, int]:
    if values.ndim != 3:
        raise ValueError(
            f"values must be [C,Hg,Wg], got {tuple(values.shape)}"
        )
    if coverage.shape != values.shape[-2:]:
        raise ValueError(
            f"coverage {tuple(coverage.shape)} does not match the grid "
            f"{tuple(values.shape[-2:])}"
        )
    if coverage.dtype not in (torch.float32, torch.float64):
        raise ValueError("coverage must be a floating-point tensor")
    view_h, view_w = _require_pair(view_hw, "view_hw")
    patch_h, patch_w = _require_pair(patch_hw, "patch_hw")
    grid_h, grid_w = int(values.shape[1]), int(values.shape[2])
    if (view_h, view_w) != (grid_h * patch_h, grid_w * patch_w):
        raise ValueError(
            f"view {view_h}x{view_w} is not grid {grid_h}x{grid_w} x patch "
            f"{patch_h}x{patch_w}"
        )
    if view_xy.ndim < 2 or int(view_xy.shape[-1]) != 2:
        raise ValueError(f"view_xy must be [...,2], got {tuple(view_xy.shape)}")
    return grid_h, grid_w, view_h, view_w, int(values.shape[0])



def scaled_coverage(
    trace: Any, *, token_patch_hw: tuple[int, int], upsample: int
) -> tuple[Any, tuple[int, int]]:
    """Coverage of the finer prediction cells, derived from the realized trace.

    A token that straddles content and padding gives per-cell fractions such as
    `[1, 0, 0, 0]`, not a uniform share: the cells are recomputed at the finer
    lattice instead of inheriting the token's scalar. Returns `(None, patch)` when
    no upsampling is requested so callers can keep the token grid untouched.
    """
    upsample = int(upsample)
    if upsample == 1:
        return None, (int(token_patch_hw[0]), int(token_patch_hw[1]))
    from ...vision.geometry import patch_support, pixel_support

    patch_h = int(token_patch_hw[0]) // upsample
    patch_w = int(token_patch_hw[1]) // upsample
    if patch_h < 1 or patch_w < 1:
        raise ValueError(
            f"patch {tuple(token_patch_hw)} cannot be split into {upsample} cells"
        )
    view_w, view_h = (int(trace.view_wh[0]), int(trace.view_wh[1]))
    grid_hw = (view_h // patch_h, view_w // patch_w)
    _pixel_coverage, pixel_valid = pixel_support(trace)
    coverage, _valid = patch_support(
        trace,
        pixel_sampling_valid=pixel_valid,
        grid_hw=grid_hw,
        patch_hw=(patch_h, patch_w),
    )
    import torch

    return torch.from_numpy(np.asarray(coverage, dtype=np.float32)), (patch_h, patch_w)


def reconstruct(
    values: torch.Tensor,
    coverage: torch.Tensor,
    view_xy: torch.Tensor,
    *,
    view_hw: tuple[int, int],
    patch_hw: tuple[int, int],
) -> Reconstruction:
    """Reconstruct ``values`` at view pixel centres ``view_xy`` (x right, y down)."""
    height_cells, width_cells, _view_h, _view_w, channels = _grid_geometry(
        values, coverage, view_xy, view_hw=view_hw, patch_hw=patch_hw
    )
    patch_h, patch_w = int(patch_hw[0]), int(patch_hw[1])
    points = view_xy.reshape(-1, 2).to(device=values.device, dtype=torch.float64)
    grid_x = points[:, 0] / patch_w - 0.5
    grid_y = points[:, 1] / patch_h - 0.5
    finite = torch.isfinite(grid_x) & torch.isfinite(grid_y)
    grid_x = torch.where(finite, grid_x, torch.zeros_like(grid_x))
    grid_y = torch.where(finite, grid_y, torch.zeros_like(grid_y))

    x0 = torch.floor(grid_x)
    y0 = torch.floor(grid_y)
    wx = grid_x - x0
    wy = grid_y - y0
    cells = (
        (x0, y0, (1.0 - wx) * (1.0 - wy)),
        (x0 + 1.0, y0, wx * (1.0 - wy)),
        (x0, y0 + 1.0, (1.0 - wx) * wy),
        (x0 + 1.0, y0 + 1.0, wx * wy),
    )

    flat_values = values.reshape(channels, height_cells * width_cells)
    flat_coverage = coverage.reshape(height_cells * width_cells).to(device=values.device, dtype=torch.float64)
    queries = int(points.shape[0])
    weight = values.new_zeros(queries, dtype=torch.float64)
    numerator = values.new_zeros(channels, queries, dtype=torch.float64)
    for raw_x, raw_y, cell_weight in cells:
        # Clamping folds edge weights into the border cell, the half-pixel
        # lattice-edge convention; no value is extrapolated beyond the grid.
        cell_x = raw_x.clamp(0, width_cells - 1).to(torch.int64)
        cell_y = raw_y.clamp(0, height_cells - 1).to(torch.int64)
        index = cell_y * width_cells + cell_x
        contribution = cell_weight * flat_coverage[index]
        weight = weight + contribution
        selected = flat_values.index_select(1, index)
        contributing = contribution > 0
        if contributing.any():
            bad = contributing & ~torch.isfinite(selected).all(dim=0)
            if bool(bad.any()):
                raise ValueError(
                    "a non-finite grid value contributes to a supported "
                    "reconstruction; model outputs must be finite"
                )
        numerator = numerator + contribution.unsqueeze(0) * torch.where(
            contributing.unsqueeze(0), selected, torch.zeros_like(selected)
        )

    support = finite & (weight > 0)
    out = values.new_zeros(channels, queries, dtype=torch.float64)
    if bool(support.any()):
        # Divide only supported queries: a zero denominator is never evaluated.
        out[:, support] = numerator[:, support] / weight[support]
    return Reconstruction(
        values=out.reshape(channels, *view_xy.shape[:-1]),
        support=support.reshape(view_xy.shape[:-1]),
        weight=weight.reshape(view_xy.shape[:-1]),
    )


def _point_in_convex(polygon: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Vectorized point-in-convex-polygon test (inclusive of the boundary)."""
    if len(polygon) < 3:
        return np.zeros(len(points), dtype=bool)
    inside = np.ones(len(points), dtype=bool)
    orientation = 0.0
    for index in range(len(polygon)):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % len(polygon)]
        cross = (x2 - x1) * (points[:, 1] - y1) - (y2 - y1) * (points[:, 0] - x1)
        if orientation == 0.0 and abs(cross).max(initial=0.0) > 1e-12:
            value = cross[np.argmax(np.abs(cross))]
            orientation = 1.0 if value > 0 else -1.0
        inside &= cross * orientation >= -1e-9
    return inside


def reconstruct_source(
    values: torch.Tensor,
    coverage: torch.Tensor,
    trace: Any,
    *,
    patch_hw: tuple[int, int],
    source_rect: tuple[int, int, int, int] | None = None,
) -> Reconstruction:
    """Map retained original pixel centres through ``trace`` and reconstruct.

    Only pixels inside the trace's retained-content domain are supported: a
    mapped coordinate alone does not establish retention, so a point that an
    intermediate crop discarded stays unsupported even when the final invertible
    map would place it inside the view. Patch-lattice clamping happens after this
    source-domain gate, never before it.
    """
    from ...vision.geometry import content_support

    source_h, source_w = (int(trace.source_wh[1]), int(trace.source_wh[0]))
    if source_rect is None:
        x0, y0, x1, y1 = 0, 0, source_w, source_h
    else:
        if not isinstance(source_rect, (tuple, list)) or len(source_rect) != 4:
            raise ValueError("source_rect must be (x0, y0, x1, y1)")
        x0, y0, x1, y1 = (int(value) for value in source_rect)
    if not (0 <= x0 < x1 <= source_w and 0 <= y0 < y1 <= source_h):
        raise ValueError(
            f"source_rect {(x0, y0, x1, y1)} is not a non-empty rectangle inside "
            f"{source_w}x{source_h}"
        )
    xs = np.arange(x0, x1, dtype=np.float64) + 0.5
    ys = np.arange(y0, y1, dtype=np.float64) + 0.5
    grid_x, grid_y = np.meshgrid(xs, ys)
    centers = np.stack([grid_x.reshape(-1), grid_y.reshape(-1)], axis=-1)
    matrix = np.asarray(trace.source_to_view, dtype=np.float64)
    mapped = centers @ matrix[:2, :2].T + matrix[:2, 2]

    view_w, view_h = (int(trace.view_wh[0]), int(trace.view_wh[1]))
    inside = (
        (mapped[:, 0] >= 0.0)
        & (mapped[:, 0] <= view_w)
        & (mapped[:, 1] >= 0.0)
        & (mapped[:, 1] <= view_h)
    )
    retained = content_support(trace)
    if len(retained) >= 3:
        inside &= _point_in_convex(np.asarray(retained, dtype=np.float64), mapped)
    else:
        inside[:] = False

    query = torch.as_tensor(mapped, dtype=torch.float64, device=values.device)
    reconstruction = reconstruct(
        values,
        coverage,
        query,
        view_hw=(view_h, view_w),
        patch_hw=patch_hw,
    )
    supported = reconstruction.support & torch.as_tensor(inside, device=values.device)
    shape = (y1 - y0, x1 - x0)
    values_out = reconstruction.values.reshape(
        int(values.shape[0]), *shape
    )
    if bool((~supported).any()):
        values_out = values_out.clone()
        values_out[:, ~supported.reshape(shape)] = 0.0
    return Reconstruction(
        values=values_out,
        support=supported.reshape(shape),
        weight=torch.where(
            supported, reconstruction.weight, torch.zeros_like(reconstruction.weight)
        ).reshape(shape),
    )

