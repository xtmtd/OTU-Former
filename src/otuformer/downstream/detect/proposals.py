"""Supervised proposal inventory over fused spatial levels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...data.provenance import canonical_digest
from .levels import SpatialLevel

__all__ = ["ProposalInventory", "proposal_inventory"]


@dataclass(frozen=True)
class ProposalInventory:
    memory: torch.Tensor
    boxes_cxcywh_pixels: torch.Tensor
    eligible: torch.Tensor
    source_offsets: tuple[int, ...]
    identity: Mapping[str, object]


def _uniform_centres(height, width, view_wh, device, dtype):
    vw, vh = view_wh
    xs = (torch.arange(width, device=device, dtype=dtype) + 0.5) * (float(vw) / width)
    ys = (torch.arange(height, device=device, dtype=dtype) + 0.5) * (float(vh) / height)
    return torch.stack((xs[None, :].expand(height, width), ys[:, None].expand(height, width)), dim=-1)


def _is_regular_full_support_level(level: SpatialLevel, view_wh: tuple[int, int]) -> bool:
    """Select upstream regular-grid proposal centres only for native full geometry."""
    if level.pooled:
        return False
    height, width = int(level.tensor.shape[1]), int(level.tensor.shape[2])
    view_width, view_height = view_wh
    if not torch.equal(level.coverage, torch.ones_like(level.coverage)) or not bool(
        level.conservative_valid.all()
    ):
        return False
    device = level.centres_xy.device
    dtype = level.centres_xy.dtype
    expected_centres = _uniform_centres(
        height, width, (view_width, view_height), device, dtype
    )
    x_edges = torch.arange(width + 1, device=device, dtype=dtype) * (
        float(view_width) / width
    )
    y_edges = torch.arange(height + 1, device=device, dtype=dtype) * (
        float(view_height) / height
    )
    expected_extents = torch.stack(
        (
            x_edges[:-1].unsqueeze(0).expand(height, width),
            y_edges[:-1].unsqueeze(1).expand(height, width),
            x_edges[1:].unsqueeze(0).expand(height, width),
            y_edges[1:].unsqueeze(1).expand(height, width),
        ),
        dim=-1,
    )
    return bool(
        torch.allclose(level.centres_xy.to(device=device, dtype=dtype), expected_centres, atol=1e-4, rtol=1e-5)
        and torch.allclose(
            level.bin_extents_xyxy.to(device=device, dtype=dtype),
            expected_extents,
            atol=1e-4,
            rtol=1e-5,
        )
    )


def proposal_inventory(
    levels: tuple[SpatialLevel, ...],
    recipe,
    *,
    enc_output: nn.Module | None = None,
    enc_output_norm: nn.Module | None = None,
    enc_output_proj: Sequence[nn.Module] | None = None,
    proposal_strides: tuple[float, ...] | None = None,
) -> ProposalInventory:
    """Build proposal memory/boxes with strict pinned base eligibility."""
    if not levels:
        raise ValueError("proposal_inventory needs at least one SpatialLevel")
    hidden = int(recipe.hidden_dim)
    first = levels[0]
    view_w, view_h = (int(v) for v in first.trace.view_wh)
    device = first.tensor.device
    dtype = first.tensor.dtype
    source_records: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    if len(levels) == 1:
        level = levels[0]
        tensor = level.tensor
        if tensor.shape[0] != hidden:
            raise ValueError("proposal level width must equal hidden_dim")
        if enc_output_proj is not None and proposal_strides is not None:
            if len(enc_output_proj) != len(proposal_strides):
                raise ValueError("proposal transform/stride counts differ")
            grid_h, grid_w = int(tensor.shape[1]), int(tensor.shape[2])
            base_mask = (level.coverage <= 0).to(device=device, dtype=torch.float32)
            regular = _is_regular_full_support_level(level, (view_w, view_h))
            mem4 = tensor.unsqueeze(0)
            masks = []
            grids = []
            for index, (proj, stride) in enumerate(zip(enc_output_proj, proposal_strides)):
                mem = proj(mem4)
                h, w = int(mem.shape[2]), int(mem.shape[3])
                mask = (
                    F.interpolate(base_mask[None, None], size=(h, w), mode="nearest")[0, 0] > 0.5
                    if (h, w) != (grid_h, grid_w)
                    else base_mask > 0.5
                )
                flat = mem[0].permute(1, 2, 0).reshape(h * w, hidden)
                if regular:
                    centres_grid = _uniform_centres(
                        h, w, (view_w, view_h), device, dtype
                    )
                elif (h, w) == (grid_h, grid_w):
                    centres_grid = level.centres_xy.to(device=device, dtype=dtype)
                else:
                    centres_grid = F.interpolate(
                        level.centres_xy.to(device=device, dtype=dtype)
                        .permute(2, 0, 1)[None],
                        size=(h, w),
                        mode="bilinear",
                        align_corners=False,
                    )[0].permute(1, 2, 0)
                centres = centres_grid.reshape(h * w, 2)
                side = float(getattr(recipe, "proposal_base_side", 50.0)) * (
                    float(getattr(recipe, "proposal_side_factor", 2.0)) ** index
                )
                boxes = torch.cat(
                    (centres, torch.full((h * w, 2), side, device=device, dtype=dtype)), dim=-1
                )
                grids.append((h, w, float(stride)))
                masks.append(mask.reshape(-1))
                source_records.append((index, flat, boxes, mask.reshape(-1)))
            # strict bounds use first expanded grid valid extent * its stride
            img_size = torch.tensor(
                [float(view_w), float(view_h), float(view_w), float(view_h)],
                device=device,
                dtype=dtype,
            )
            memory = torch.cat([item[1] for item in source_records], dim=0)
            boxes = torch.cat([item[2] for item in source_records], dim=0)
            mask_flat = torch.cat(masks, dim=0)
            strict = (
                (boxes > 0.01 * img_size) & (boxes < 0.99 * img_size)
            ).all(dim=-1)
            valid = ~mask_flat & strict
            memory = memory.masked_fill(mask_flat.unsqueeze(-1), 0.0)
            memory = memory.masked_fill(~strict.unsqueeze(-1), 0.0)
            if enc_output is not None:
                memory = enc_output(memory)
            if enc_output_norm is not None:
                memory = enc_output_norm(memory)
            offsets = [0]
            for item in source_records:
                offsets.append(offsets[-1] + int(item[1].shape[0]))
            identity = {
                "hidden_dim": hidden,
                "view_wh": [view_w, view_h],
                "proposal_strides": [float(v) for v in proposal_strides],
                "proposal_grids": [[int(g[0]), int(g[1])] for g in grids],
                "source_offsets": offsets,
                "eligibility": [0.01, 0.99],
                "learned_pyramid": True,
                "proposal_centres_from_actual_geometry": not regular,
                "proposal_centre_policy": (
                    "upstream-regular-grid" if regular else "actual-geometry"
                ),
            }
            identity["digest"] = canonical_digest(identity)
            return ProposalInventory(memory, boxes, valid, tuple(offsets), identity)
        # fallback geometry-only inventory (no learned transforms supplied)
        for rank, scale in enumerate((2.0, 1.0, 0.5, 0.25)):
            h = max(1, int(round(tensor.shape[1] * scale)))
            w = max(1, int(round(tensor.shape[2] * scale)))
            source_tensor = tensor if (h, w) == tuple(tensor.shape[1:]) else F.interpolate(tensor[None], size=(h, w), mode="bilinear", align_corners=False)[0]
            cov = level.coverage if (h, w) == tuple(tensor.shape[1:]) else F.interpolate(level.coverage.float()[None, None], size=(h, w), mode="nearest")[0, 0]
            centres = _uniform_centres(h, w, (view_w, view_h), device, dtype)
            mem = source_tensor.permute(1, 2, 0).reshape(h * w, hidden)
            side = float(getattr(recipe, "proposal_base_side", 50.0)) * (float(getattr(recipe, "proposal_side_factor", 2.0)) ** rank)
            boxes = torch.cat((centres.reshape(h * w, 2), torch.full((h * w, 2), side, device=device, dtype=dtype)), dim=-1)
            source_records.append((rank, mem, boxes, cov.reshape(-1) <= 0))
    else:
        ordered = sorted(
            enumerate(levels),
            key=lambda item: (-int(item[1].tensor.shape[1] * item[1].tensor.shape[2]), item[0]),
        )
        for rank, (level_index, level) in enumerate(ordered):
            tensor = level.tensor
            if tensor.shape[0] != hidden:
                raise ValueError("proposal level width must equal hidden_dim")
            h, w = int(tensor.shape[1]), int(tensor.shape[2])
            mem = tensor.permute(1, 2, 0).reshape(h * w, hidden)
            boxes = torch.cat(
                (
                    level.centres_xy.reshape(h * w, 2).to(device=device, dtype=dtype),
                    torch.full(
                        (h * w, 2),
                        float(getattr(recipe, "proposal_base_side", 50.0))
                        * (float(getattr(recipe, "proposal_side_factor", 2.0)) ** rank),
                        device=device,
                        dtype=dtype,
                    ),
                ),
                dim=-1,
            )
            source_records.append((level_index, mem, boxes, level.coverage.reshape(-1) <= 0))
    memory = torch.cat([item[1] for item in source_records], dim=0)
    boxes = torch.cat([item[2] for item in source_records], dim=0)
    padding = torch.cat([item[3] for item in source_records], dim=0)
    img_size = torch.tensor([view_w, view_h, view_w, view_h], device=device, dtype=dtype)
    strict = ((boxes > 0.01 * img_size) & (boxes < 0.99 * img_size)).all(dim=-1)
    valid = ~padding & strict
    memory = memory.masked_fill(padding.unsqueeze(-1), 0.0)
    memory = memory.masked_fill(~strict.unsqueeze(-1), 0.0)
    if enc_output is not None:
        memory = enc_output(memory)
    if enc_output_norm is not None:
        memory = enc_output_norm(memory)
    offsets = [0]
    for item in source_records:
        offsets.append(offsets[-1] + int(item[1].shape[0]))
    identity = {
        "hidden_dim": hidden,
        "view_wh": [view_w, view_h],
        "sources": [{"level_index": int(item[0]), "count": int(item[1].shape[0])} for item in source_records],
        "source_offsets": offsets,
        "eligibility": [0.01, 0.99],
        "learned_pyramid": False,
    }
    identity["digest"] = canonical_digest(identity)
    return ProposalInventory(memory, boxes, valid, tuple(offsets), identity)
