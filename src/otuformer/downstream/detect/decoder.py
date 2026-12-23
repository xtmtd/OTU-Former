"""Global-RPE pre-norm decoder layers with isolated active query slots."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["DecoderLayer", "refine_boxes_pixels"]


def refine_boxes_pixels(
    reference_pixels: torch.Tensor,
    deltas: torch.Tensor,
    *,
    view_wh: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Apply pinned absolute reparameterized update and optional view clipping."""
    if reference_pixels.shape[-1] != 4 or deltas.shape[-1] != 4:
        raise ValueError("box references and deltas must end with four values")
    cx, cy, width, height = reference_pixels.unbind(dim=-1)
    dx, dy, dw, dh = deltas.unbind(dim=-1)
    bound = abs(math.log(16.0 / 1000.0))
    new_cx = cx + width * dx
    new_cy = cy + height * dy
    new_width = width * torch.exp(dw.clamp(-bound, bound))
    new_height = height * torch.exp(dh.clamp(-bound, bound))
    x1 = new_cx - new_width / 2.0
    y1 = new_cy - new_height / 2.0
    x2 = new_cx + new_width / 2.0
    y2 = new_cy + new_height / 2.0
    if view_wh is not None:
        if torch.is_tensor(view_wh):
            max_x = view_wh[..., 0].unsqueeze(-1)
            max_y = view_wh[..., 1].unsqueeze(-1)
            zero_x = torch.zeros_like(max_x)
            zero_y = torch.zeros_like(max_y)
            x1 = torch.clamp(x1, min=zero_x, max=max_x)
            x2 = torch.clamp(x2, min=zero_x, max=max_x)
            y1 = torch.clamp(y1, min=zero_y, max=max_y)
            y2 = torch.clamp(y2, min=zero_y, max=max_y)
        else:
            x1 = x1.clamp(min=0.0, max=float(view_wh[0]))
            x2 = x2.clamp(min=0.0, max=float(view_wh[0]))
            y1 = y1.clamp(min=0.0, max=float(view_wh[1]))
            y2 = y2.clamp(min=0.0, max=float(view_wh[1]))
    return torch.stack(
        ((x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1), dim=-1
    )


def _attend(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    heads: int,
    bias: torch.Tensor | None = None,
    key_valid: torch.Tensor | None = None,
    active: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    batch, q_count, dim = query.shape
    n_count = key.shape[1]
    head_dim = dim // heads
    q = query.view(batch, q_count, heads, head_dim).permute(0, 2, 1, 3)
    k = key.view(batch, n_count, heads, head_dim).permute(0, 2, 1, 3)
    v = value.view(batch, n_count, heads, head_dim).permute(0, 2, 1, 3)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
    if bias is not None:
        scores = scores + bias
    if key_valid is not None:
        allowed = key_valid[:, None, None, :].expand(batch, 1, q_count, n_count)
    else:
        allowed = torch.ones(
            batch, 1, q_count, n_count, dtype=torch.bool, device=query.device
        )
    if attention_mask is not None:
        if attention_mask.shape != (batch, q_count, n_count):
            raise ValueError("attention_mask must have shape [B,Q,N]")
        allowed = allowed & ~attention_mask[:, None, :, :]
    if active is not None:
        inactive_rows = ~active[:, None, :, None].expand(
            batch, 1, q_count, n_count
        )
        if q_count == n_count:
            diag = torch.eye(q_count, dtype=torch.bool, device=query.device)[
                None, None, :, :
            ].expand(batch, 1, q_count, n_count)
            fallback = diag
        else:
            fallback = torch.zeros_like(allowed)
            fallback[..., 0] = True
        allowed = torch.where(inactive_rows, fallback, allowed)
    scores = scores.masked_fill(~allowed, -1e9)
    weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(weights, v).permute(0, 2, 1, 3).reshape(batch, q_count, dim)
    if active is not None:
        output = output * active.unsqueeze(-1).to(output.dtype)
    return output


class DecoderLayer(nn.Module):
    """Pre-norm self/cross attention with global linear-RPE bias."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        heads: int,
        ffn_dim: int,
        rpe_hidden_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.heads = int(heads)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.self_q = nn.Linear(hidden_dim, hidden_dim)
        self.self_k = nn.Linear(hidden_dim, hidden_dim)
        self.self_v = nn.Linear(hidden_dim, hidden_dim)
        self.self_out = nn.Linear(hidden_dim, hidden_dim)
        self.cross_q = nn.Linear(hidden_dim, hidden_dim)
        self.cross_k = nn.Linear(hidden_dim, hidden_dim)
        self.cross_v = nn.Linear(hidden_dim, hidden_dim)
        self.cross_out = nn.Linear(hidden_dim, hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.rpe_x = nn.Sequential(
            nn.Linear(2, rpe_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(rpe_hidden_dim, heads, bias=False),
        )
        self.rpe_y = nn.Sequential(
            nn.Linear(2, rpe_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(rpe_hidden_dim, heads, bias=False),
        )

    def rpe_bias(
        self,
        boxes_pixels: torch.Tensor,
        key_centres: torch.Tensor,
    ) -> torch.Tensor:
        if boxes_pixels.ndim == 2:
            boxes = boxes_pixels.unsqueeze(0)
        else:
            boxes = boxes_pixels
        if key_centres.ndim == 2:
            centres = key_centres.unsqueeze(0)
        else:
            centres = key_centres
        batch, q_count, _ = boxes.shape
        n_count = centres.shape[1]
        dx_centres = centres[:, None, :, 0].expand(batch, q_count, n_count)
        dy_centres = centres[:, None, :, 1].expand(batch, q_count, n_count)
        cx = boxes[:, :, None, 0].expand(batch, q_count, n_count)
        cy = boxes[:, :, None, 1].expand(batch, q_count, n_count)
        width = boxes[:, :, None, 2].expand(batch, q_count, n_count)
        height = boxes[:, :, None, 3].expand(batch, q_count, n_count)
        x_pair = torch.stack(
            (cx - width / 2.0 - dx_centres, cx + width / 2.0 - dx_centres),
            dim=-1,
        )
        y_pair = torch.stack(
            (cy - height / 2.0 - dy_centres, cy + height / 2.0 - dy_centres),
            dim=-1,
        )
        bias = self.rpe_x(x_pair) + self.rpe_y(y_pair)  # B,Q,N,heads
        return bias.permute(0, 3, 1, 2)

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        query_pos: torch.Tensor,
        references_pixels: torch.Tensor,
        memory: torch.Tensor,
        memory_positions: torch.Tensor | None = None,
        key_centres: torch.Tensor,
        key_valid: torch.Tensor,
        active: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        masked_hidden = hidden * active.unsqueeze(-1).to(hidden.dtype)
        normed = self.norm1(masked_hidden)
        q_sa_input = normed + query_pos
        k_sa_input = normed + query_pos
        self_attn = self.self_out(
            _attend(
                self.self_q(q_sa_input),
                self.self_k(k_sa_input),
                self.self_v(normed),
                heads=self.heads,
                key_valid=active,
                active=active,
                attention_mask=attention_mask,
            )
        )
        hidden = masked_hidden + self_attn
        masked_hidden = hidden * active.unsqueeze(-1).to(hidden.dtype)
        normed = self.norm2(masked_hidden)
        q_ca_input = normed + query_pos
        source_keys = memory if memory_positions is None else memory + memory_positions
        bias = self.rpe_bias(references_pixels, key_centres)
        cross = self.cross_out(
            _attend(
                self.cross_q(q_ca_input),
                self.cross_k(source_keys),
                self.cross_v(memory),
                heads=self.heads,
                bias=bias,
                key_valid=key_valid,
                active=active,
            )
        )
        hidden = masked_hidden + cross
        masked_hidden = hidden * active.unsqueeze(-1).to(hidden.dtype)
        hidden = masked_hidden + self.ffn(self.norm3(masked_hidden))
        return hidden * active.unsqueeze(-1).to(hidden.dtype)
