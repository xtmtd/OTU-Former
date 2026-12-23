"""LightlyTrain-style contrastive denoising inputs with project sanitizer."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn as nn

from ...data.provenance import canonical_digest

__all__ = ["DenoisingInputs", "build_denoising_inputs", "denoising_identity"]


@dataclass(frozen=True)
class DenoisingInputs:
    content: Any
    boxes_pixels: Any
    attention_mask: Any
    positive_indices: tuple[Any, ...]
    groups: int
    split_sizes: tuple[int, ...]
    metadata: Mapping[str, object]


def _tensor_digest(tensor: torch.Tensor) -> dict[str, object]:
    array = tensor.detach().cpu().contiguous().numpy()
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
    }


def denoising_identity(inputs: DenoisingInputs) -> dict[str, object]:
    """Stable metadata digest used to pair model outputs with loss inputs."""
    return {
        "content": _tensor_digest(inputs.content),
        "boxes_pixels": _tensor_digest(inputs.boxes_pixels),
        "attention_mask": _tensor_digest(inputs.attention_mask),
        "positive_indices": [_tensor_digest(item) for item in inputs.positive_indices],
        "groups": int(inputs.groups),
        "split_sizes": [int(item) for item in inputs.split_sizes],
        "metadata": canonical_digest(inputs.metadata),
    }


def _sanitize_xyxy_to_norm_cxcywh(xyxy: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = xyxy.unbind(dim=-1)
    x_lo, x_hi = torch.minimum(x1, x2), torch.maximum(x1, x2)
    y_lo, y_hi = torch.minimum(y1, y2), torch.maximum(y1, y2)
    w = (x_hi - x_lo).clamp(min=1e-6, max=1.0)
    h = (y_hi - y_lo).clamp(min=1e-6, max=1.0)
    cx = ((x_lo + x_hi) * 0.5).clamp(min=0.0, max=1.0)
    cy = ((y_lo + y_hi) * 0.5).clamp(min=0.0, max=1.0)
    cx = torch.minimum(torch.maximum(cx, w * 0.5), 1.0 - w * 0.5)
    cy = torch.minimum(torch.maximum(cy, h * 0.5), 1.0 - h * 0.5)
    return torch.stack((cx, cy, w, h), dim=-1)


def build_denoising_inputs(
    targets: tuple[Any, ...],
    *,
    recipe,
    class_embed: nn.Embedding,
    view_wh: tuple[tuple[int, int], ...],
    generator: torch.Generator | None = None,
) -> DenoisingInputs | None:
    """Build grouped positive/negative CDN queries from original GT truth."""
    targets = tuple(targets)
    if not targets:
        return None
    if len(view_wh) != len(targets):
        raise ValueError("view_wh must align with targets")
    if not isinstance(class_embed, nn.Embedding):
        raise ValueError("class_embed must be an nn.Embedding")
    num_denoising = int(getattr(recipe, "cdn_num_denoising", 100))
    # Recipe stores the fitted class count elsewhere; padding index is last row.
    class_count = int(class_embed.num_embeddings) - 1
    if class_count <= 0:
        raise ValueError("class_embed must reserve a padding row")
    label_noise_ratio = float(getattr(recipe, "cdn_label_noise_ratio", 0.5))
    box_noise_scale = float(getattr(recipe, "cdn_box_noise_scale", 1.0))
    if not 0.0 <= label_noise_ratio <= 1.0:
        raise ValueError("label_noise_ratio must be in [0,1]")
    if not (box_noise_scale >= 0.0):
        raise ValueError("box_noise_scale must be non-negative")

    counts = [int(target.labels.numel()) for target in targets]
    max_gt = max(counts)
    if max_gt == 0:
        return None
    if num_denoising <= 0:
        return None
    groups = max(1, num_denoising // max_gt)
    qdn = int(max_gt * 2 * groups)
    device = class_embed.weight.device
    dtype = targets[0].boxes.dtype
    batch = len(targets)

    query_class = torch.full(
        (batch, max_gt), class_count, dtype=torch.int64, device=device
    )
    query_boxes = torch.zeros((batch, max_gt, 4), dtype=dtype, device=device)
    pad_mask = torch.zeros((batch, max_gt), dtype=torch.bool, device=device)
    for index, target in enumerate(targets):
        count = counts[index]
        if count:
            boxes = target.boxes.to(device=device, dtype=dtype)
            labels = target.labels.to(device=device, dtype=torch.int64)
            if boxes.shape != (count, 4) or labels.shape != (count,):
                raise ValueError("target boxes and labels must align")
            if not bool(torch.isfinite(boxes).all()):
                raise ValueError("target boxes must be finite")
            query_class[index, :count] = labels
            query_boxes[index, :count] = boxes
            pad_mask[index, :count] = True
    query_class = query_class.tile((1, 2 * groups))
    query_boxes = query_boxes.tile((1, 2 * groups, 1))
    pad_mask = pad_mask.tile((1, 2 * groups))
    negative = torch.zeros((batch, max_gt * 2, 1), dtype=dtype, device=device)
    negative[:, max_gt:] = 1.0
    negative = negative.tile((1, groups, 1))
    positive = 1.0 - negative
    positive_mask = positive.squeeze(-1) * pad_mask
    positive_tensor = torch.nonzero(positive_mask)[:, 1]
    positive_indices = torch.split(
        positive_tensor, [count * groups for count in counts]
    )

    if label_noise_ratio > 0:
        draw = torch.rand(
            query_class.shape, dtype=torch.float, device=device, generator=generator
        )
        noise_mask = draw < (label_noise_ratio * 0.5)
        new_label = torch.randint(
            0,
            class_count,
            query_class.shape,
            dtype=torch.int64,
            device=device,
            generator=generator,
        )
        query_class = torch.where(
            noise_mask & pad_mask, new_label, query_class
        )
    cx, cy, bw, bh = query_boxes.unbind(dim=-1)
    known = torch.stack(
        (cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0), dim=-1
    )
    if box_noise_scale > 0:
        diff = torch.stack((bw * 0.5, bh * 0.5, bw * 0.5, bh * 0.5), dim=-1) * box_noise_scale
        sign = (
            torch.randint(
                0, 2, query_boxes.shape, device=device, generator=generator
            ).to(dtype)
            * 2.0
            - 1.0
        )
        part = torch.rand(
            query_boxes.shape, dtype=dtype, device=device, generator=generator
        )
        part = (part + 1.0) * negative + part * (1.0 - negative)
        known = torch.clamp(known + sign * part * diff, min=0.0, max=1.0)
    else:
        known = torch.clamp(known, min=0.0, max=1.0)
    normalized = _sanitize_xyxy_to_norm_cxcywh(known)
    scales = torch.tensor(
        [[float(view_wh[i][0]), float(view_wh[i][1]), float(view_wh[i][0]), float(view_wh[i][1])]
         for i in range(batch)],
        device=device,
        dtype=dtype,
    ).unsqueeze(1)
    boxes_pixels = normalized * scales
    content = class_embed(query_class)

    one_capacity = int(getattr(recipe, "num_queries"))
    many_capacity = int(getattr(recipe, "one_to_many_queries"))
    total = qdn + one_capacity + many_capacity
    attention_mask = torch.zeros((total, total), dtype=torch.bool, device=device)
    # Matching queries cannot read CDN, and hybrid branches are isolated.
    attention_mask[qdn:, :qdn] = True
    attention_mask[qdn : qdn + one_capacity, qdn + one_capacity :] = True
    attention_mask[qdn + one_capacity :, qdn : qdn + one_capacity] = True
    group_size = 2 * max_gt
    for group in range(groups):
        start = group * group_size
        stop = (group + 1) * group_size
        attention_mask[start:stop, :start] = True
        attention_mask[start:stop, stop:qdn] = True
    metadata = {
        "max_gt": int(max_gt),
        "groups": int(groups),
        "num_denoising": int(qdn),
        "target_counts": [int(v) for v in counts],
        "label_noise_ratio": float(label_noise_ratio),
        "box_noise_scale": float(box_noise_scale),
        "class_pad_index": int(class_count),
        "view_wh": [[int(w), int(h)] for w, h in view_wh],
        "capacity_split": [int(qdn), int(one_capacity), int(many_capacity)],
    }
    return DenoisingInputs(
        content=content,
        boxes_pixels=boxes_pixels,
        attention_mask=attention_mask,
        positive_indices=tuple(positive_indices),
        groups=int(groups),
        split_sizes=(int(qdn), int(one_capacity), int(many_capacity)),
        metadata=metadata,
    )
