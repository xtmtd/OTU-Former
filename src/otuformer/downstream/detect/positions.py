"""Pinned absolute-view sine positions and proposal position encoding."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

__all__ = ["query_positions", "sine_positions_2d", "get_proposal_pos_embed", "native_mask_sine_positions", "real_centre_sine_positions", "level_position_mode"]


def _sine_dtype(tensor: torch.Tensor) -> torch.dtype:
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def _base_sine_axis(coords: torch.Tensor, num_pos_feats: int, temperature: float) -> torch.Tensor:
    """Pinned sinusoidal interleaving for one coordinate axis."""
    dtype = _sine_dtype(coords)
    coords = coords.to(dtype)
    dim_t = torch.arange(num_pos_feats, dtype=dtype, device=coords.device)
    dim_t = temperature ** (2.0 * (dim_t // 2) / max(1, num_pos_feats))
    pos = coords.to(torch.float32).unsqueeze(-1) / dim_t
    return torch.stack((pos[..., 0::2].sin(), pos[..., 1::2].cos()), dim=-1).flatten(-2)


def get_proposal_pos_embed(
    proposals: torch.Tensor,
    num_pos_feats: int,
    *,
    temperature: float = 10000.0,
    scale: float = 2.0 * math.pi,
) -> torch.Tensor:
    """Pinned DINOv3 proposal position embedding over absolute pixels."""
    if proposals.shape[-1] != 4:
        raise ValueError("box tensors must end with four cxcywh values")
    dtype = _sine_dtype(proposals)
    proposals = proposals.to(dtype) * float(scale)
    pos = proposals.unsqueeze(-1) / (
        temperature
        ** (
            2.0
            * (
                torch.arange(num_pos_feats, dtype=dtype, device=proposals.device)
                // 2
            )
            / num_pos_feats
        )
    )
    return torch.stack(
        (pos[..., 0::2].sin(), pos[..., 1::2].cos()), dim=-1
    ).flatten(-2).flatten(-2)


def query_positions(
    boxes_pixels: torch.Tensor,
    *,
    pos_trans: nn.Module,
    pos_trans_norm: nn.Module,
) -> torch.Tensor:
    """Apply pinned 2*hidden pos_trans/norm and return the positional half."""
    in_features = getattr(pos_trans, "in_features", None)
    if in_features is None or in_features % 8 != 0:
        raise ValueError("pos_trans.in_features must be divisible by 8")
    num_pos_feats = in_features // 4
    embedding = get_proposal_pos_embed(boxes_pixels, num_pos_feats)
    projected = pos_trans_norm(pos_trans(embedding))
    return projected[..., : in_features // 2]


def sine_positions_2d(
    centres_xy: torch.Tensor,
    dim: int,
    *,
    temperature: float = 10000.0,
    scale: float = 2.0 * math.pi,
) -> torch.Tensor:
    """Sinusoidal 2-D positions with pinned per-axis frequency layout."""
    if centres_xy.shape[-1] != 2 or dim % 4 != 0:
        raise ValueError("centres must end in 2 and output width must be divisible by 4")
    per_axis = dim // 2
    x = _base_sine_axis(centres_xy[..., 0] * float(scale), per_axis, temperature)
    y = _base_sine_axis(centres_xy[..., 1] * float(scale), per_axis, temperature)
    return torch.cat((y, x), dim=-1)


def native_mask_sine_positions(
    valid_mask: torch.Tensor,
    dim: int,
    *,
    temperature: float = 10000.0,
) -> torch.Tensor:
    """Official cumulative valid-mask sine encoding for a native regular grid."""
    if valid_mask.ndim != 2 or dim % 4 != 0:
        raise ValueError("native positions need a 2-D mask and dim divisible by 4")
    dtype = _sine_dtype(valid_mask)
    valid = valid_mask.to(dtype)
    height, width = valid.shape
    y = torch.cumsum(valid, dim=0)
    x = torch.cumsum(valid, dim=1)
    y = (y - 0.5) / (y[-1:, :] + 1e-6) * (2.0 * math.pi)
    x = (x - 0.5) / (x[:, -1:] + 1e-6) * (2.0 * math.pi)
    per_axis = dim // 2
    return torch.cat(
        (
            _base_sine_axis(y, per_axis, temperature),
            _base_sine_axis(x, per_axis, temperature),
        ),
        dim=-1,
    )


def real_centre_sine_positions(
    centres_xy: torch.Tensor,
    view_wh: tuple[int, int],
    dim: int,
    *,
    temperature: float = 10000.0,
) -> torch.Tensor:
    """Explicit real-centre sine encoding for non-native, pooled or holed grids."""
    view = torch.tensor(
        [float(view_wh[0]), float(view_wh[1])],
        device=centres_xy.device,
        dtype=centres_xy.dtype,
    )
    return sine_positions_2d(centres_xy / view, dim, temperature=temperature)


def level_position_mode(level) -> str:
    """Resolve native-mask-sine vs real-centre for a fused spatial level."""
    coverage = level.coverage
    height, width = coverage.shape
    valid = coverage.to(torch.bool)
    if not bool(valid.any()):
        return "real-centre"
    rows = torch.nonzero(valid.any(dim=1), as_tuple=False).flatten()
    cols = torch.nonzero(valid.any(dim=0), as_tuple=False).flatten()
    box = valid[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    if not bool(box.all()):
        return "real-centre"  # internal support holes
    view_w, view_h = (float(v) for v in level.trace.view_wh)
    xs = torch.linspace(0.0, view_w, width + 1, device=coverage.device, dtype=level.bin_extents_xyxy.dtype)
    ys = torch.linspace(0.0, view_h, height + 1, device=coverage.device, dtype=level.bin_extents_xyxy.dtype)
    ext = level.bin_extents_xyxy
    x_ok = torch.allclose(ext[..., 0], xs[:-1][None, :].expand(height, width)) and torch.allclose(
        ext[..., 2], xs[1:][None, :].expand(height, width)
    )
    y_ok = torch.allclose(ext[..., 1], ys[:-1][:, None].expand(height, width)) and torch.allclose(
        ext[..., 3], ys[1:][:, None].expand(height, width)
    )
    extent_centres = torch.stack(
        ((ext[..., 0] + ext[..., 2]) / 2.0, (ext[..., 1] + ext[..., 3]) / 2.0), dim=-1
    )
    centres_ok = torch.allclose(level.centres_xy, extent_centres)
    return "native-mask-sine" if x_ok and y_ok and centres_ok else "real-centre"
