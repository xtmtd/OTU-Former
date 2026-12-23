"""Global-RPE pre-norm decoder layers with isolated active query slots."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint

__all__ = ["DecoderLayer", "refine_boxes_pixels"]

# Keep the pinned RPE MLP exact for small debug shapes while opting large
# query-key pair grids into checkpointed chunks. Without this, the hidden
# width is materialized for B*Q*N pairs on every decoder layer and can exhaust
# unified memory even for a few images.
_RPE_DIRECT_ELEMENT_LIMIT = 8_000_000
_RPE_CHUNK_ELEMENT_LIMIT = 64_000_000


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


def _attend_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    heads: int,
    bias: torch.Tensor | None = None,
    key_valid: torch.Tensor | None = None,
    active: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-attention through fused SDPA with the pinned mask semantics."""
    if bias is None and key_valid is None:
        mask = None
    else:
        mask = bias
        if key_valid is not None:
            batch_dim, q_dim, _ = query.shape
            n_dim = key.shape[1]
            if mask is None:
                mask = torch.zeros(
                    (batch_dim, 1, q_dim, n_dim),
                    dtype=query.dtype,
                    device=query.device,
                )
            allowed = key_valid[:, None, None, :].expand(batch_dim, 1, q_dim, n_dim)
            mask = mask.masked_fill(~allowed, -1e9)
        if mask is not None and mask.shape[1] == 1 and heads != 1:
            mask = mask.expand(-1, heads, -1, -1)
    batch, q_count, dim = query.shape
    n_count = key.shape[1]
    head_dim = dim // heads
    q = query.view(batch, q_count, heads, head_dim).permute(0, 2, 1, 3)
    k = key.view(batch, n_count, heads, head_dim).permute(0, 2, 1, 3)
    v = value.view(batch, n_count, heads, head_dim).permute(0, 2, 1, 3)
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    output = output.permute(0, 2, 1, 3).reshape(batch, q_count, dim)
    if active is not None:
        output = output * active.unsqueeze(-1).to(output.dtype)
    return output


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

    def _rpe_axis(self, mlp: nn.Module, pairs: torch.Tensor) -> torch.Tensor:
        """Evaluate one RPE axis MLP with the existing memory policy."""
        if pairs.numel() == 0:
            out_dim = int(self.heads)
            return pairs.new_zeros((*pairs.shape[:-1], out_dim))
        hidden = int(mlp[0].out_features)
        pair_count = int(pairs.numel() // 2)
        if pair_count * hidden <= _RPE_DIRECT_ELEMENT_LIMIT:
            return mlp(pairs)
        flat = pairs.reshape(-1, 2)
        chunk_pairs = max(1, _RPE_CHUNK_ELEMENT_LIMIT // max(1, hidden))
        chunks = []
        for start in range(0, pair_count, chunk_pairs):
            stop = min(pair_count, start + chunk_pairs)
            chunks.append(
                _checkpoint(mlp, flat[start:stop], use_reentrant=False)
            )
        return torch.cat(chunks, dim=0).reshape(*pairs.shape[:-1], int(self.heads))

    def _rpe_bias_general(
        self,
        boxes: torch.Tensor,
        centres: torch.Tensor,
    ) -> torch.Tensor:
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
        hidden = int(self.rpe_x[0].out_features)
        pairs = int(batch) * int(q_count) * int(n_count)
        if pairs == 0 or pairs * hidden <= _RPE_DIRECT_ELEMENT_LIMIT:
            bias = self.rpe_x(x_pair) + self.rpe_y(y_pair)  # B,Q,N,heads
            return bias.permute(0, 3, 1, 2)
        flat_x = x_pair.reshape(-1, 2)
        flat_y = y_pair.reshape(-1, 2)
        chunk_pairs = max(1, _RPE_CHUNK_ELEMENT_LIMIT // max(1, hidden))
        chunks = []
        for start in range(0, pairs, chunk_pairs):
            stop = min(pairs, start + chunk_pairs)
            chunks.append(
                _checkpoint(self.rpe_x, flat_x[start:stop], use_reentrant=False)
                + _checkpoint(self.rpe_y, flat_y[start:stop], use_reentrant=False)
            )
        bias = torch.cat(chunks, dim=0).reshape(batch, q_count, n_count, -1)
        return bias.permute(0, 3, 1, 2)

    @staticmethod
    def _normalize_grid_shapes(key_grid_shapes, batch: int):
        if key_grid_shapes is None:
            return None
        raw = list(key_grid_shapes)
        if not raw:
            return None
        if (
            isinstance(raw[0], tuple)
            and len(raw[0]) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in raw[0])
        ):
            rows = [tuple(raw)]
        else:
            rows = [tuple(item) for item in raw]
        if len(rows) == 1 and batch != 1:
            rows = rows * batch
        if len(rows) != batch:
            raise ValueError("key_grid_shapes must align with the RPE batch")
        normalized = []
        for row in rows:
            shapes = []
            for item in row:
                if (
                    not isinstance(item, (tuple, list))
                    or len(item) != 2
                    or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in item)
                ):
                    raise ValueError("key_grid_shapes entries must be positive (h, w) pairs")
                shapes.append((int(item[0]), int(item[1])))
            normalized.append(tuple(shapes))
        return tuple(normalized)

    def rpe_bias(
        self,
        boxes_pixels: torch.Tensor,
        key_centres: torch.Tensor,
        *,
        key_grid_shapes: Sequence[Sequence[tuple[int, int]]] | None = None,
    ) -> torch.Tensor:
        if boxes_pixels.ndim == 2:
            boxes = boxes_pixels.unsqueeze(0)
        else:
            boxes = boxes_pixels
        if key_centres.ndim == 2:
            centres = key_centres.unsqueeze(0)
        else:
            centres = key_centres
        if boxes.shape[0] > 1 and centres.shape[0] == 1:
            centres = centres.expand(boxes.shape[0], -1, -1)
        batch, q_count, _ = boxes.shape
        n_count = centres.shape[1]
        grids = self._normalize_grid_shapes(key_grid_shapes, batch)
        if grids is None or centres.requires_grad:
            return self._rpe_bias_general(boxes, centres)
        # Exact DINOv3 axis decomposition for Cartesian per-level grids; a
        # non-Cartesian row falls back to the general per-key path.
        if any(sum(h * w for h, w in shapes) > n_count for shapes in grids):
            raise ValueError("key_grid_shapes exceed key centre count")
        bias = boxes.new_zeros((batch, self.heads, q_count, n_count))
        grouped: dict[tuple[tuple[int, int], ...], list[int]] = {}
        for row, shapes in enumerate(grids):
            grouped.setdefault(shapes, []).append(row)
        for signature, row_indices in grouped.items():
            rows = torch.tensor(row_indices, device=boxes.device, dtype=torch.long)
            group_batch = len(row_indices)
            group_boxes = boxes.index_select(0, rows)
            group_centres = centres.index_select(0, rows)
            group_bias = None
            offset = 0
            for height, width in signature:
                count = height * width
                block = group_centres[:, offset : offset + count, :].reshape(
                    group_batch, height, width, 2
                )
                x_axis = block[:, 0, :, 0]
                y_axis = block[:, :, 0, 1]
                x_ok = torch.equal(
                    block[..., 0],
                    x_axis[:, None, :].expand(group_batch, height, width),
                )
                y_ok = torch.equal(
                    block[..., 1],
                    y_axis[:, :, None].expand(group_batch, height, width),
                )
                if not (x_ok and y_ok):
                    return self._rpe_bias_general(boxes, centres)
                cx, cy, bw, bh = group_boxes.unbind(dim=-1)
                x_axis = x_axis.to(device=boxes.device, dtype=boxes.dtype)
                y_axis = y_axis.to(device=boxes.device, dtype=boxes.dtype)
                x_pair = torch.stack(
                    (
                        cx.unsqueeze(-1) - bw.unsqueeze(-1) / 2.0 - x_axis[:, None, :],
                        cx.unsqueeze(-1) + bw.unsqueeze(-1) / 2.0 - x_axis[:, None, :],
                    ),
                    dim=-1,
                )  # G,Q,width,2
                y_pair = torch.stack(
                    (
                        cy.unsqueeze(-1) - bh.unsqueeze(-1) / 2.0 - y_axis[:, None, :],
                        cy.unsqueeze(-1) + bh.unsqueeze(-1) / 2.0 - y_axis[:, None, :],
                    ),
                    dim=-1,
                )  # G,Q,height,2
                rpe_x = self._rpe_axis(self.rpe_x, x_pair)
                rpe_y = self._rpe_axis(self.rpe_y, y_pair)
                level_bias = (
                    rpe_x[:, :, None, :, :] + rpe_y[:, :, :, None, :]
                ).permute(0, 4, 1, 2, 3).reshape(group_batch, self.heads, q_count, count)
                group_bias = (
                    level_bias if group_bias is None
                    else torch.cat((group_bias, level_bias), dim=-1)
                )
                offset += count
            assert group_bias is not None
            for local_row, row in enumerate(row_indices):
                bias[row, :, :, :offset] = group_bias[local_row]
        return bias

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
        key_grid_shapes: Sequence[Sequence[tuple[int, int]]] | None = None,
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
        bias = self.rpe_bias(
            references_pixels, key_centres, key_grid_shapes=key_grid_shapes
        )
        cross = self.cross_out(
            _attend_sdpa(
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
