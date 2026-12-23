"""Hybrid focal matcher, VFL/IoU criteria and CDN loss assembly."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .denoising import DenoisingInputs, denoising_identity

__all__ = ["match_predictions", "detection_losses"]


def _sanitize(boxes: torch.Tensor) -> torch.Tensor:
    boxes = torch.nan_to_num(boxes, nan=0.0, posinf=1.0, neginf=0.0)
    return boxes.clamp(min=0.0, max=1.0)


def _to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(dim=-1)
    return torch.stack(
        (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0), dim=-1
    )


def _box_iou(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    area_a = ((a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0))
    area_b = ((b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0))
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, None] + area_b[None, :] - inter
    iou = inter / union.clamp(min=1e-9)
    return iou, union


def _giou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    iou, union = _box_iou(a, b)
    lt = torch.minimum(a[:, None, :2], b[None, :, :2])
    rb = torch.maximum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    enclosing = wh[..., 0] * wh[..., 1]
    return iou - (enclosing - union) / enclosing.clamp(min=1e-9)


def _focal_match_cost(
    logits: torch.Tensor,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    target_boxes: torch.Tensor,
    recipe,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    p = probs[:, labels]
    alpha = float(recipe.matcher_alpha)
    gamma = float(recipe.matcher_gamma)
    pos = alpha * ((1.0 - p) ** gamma) * (-(p + 1e-8).log())
    neg = (1.0 - alpha) * (p ** gamma) * (-(1.0 - p + 1e-8).log())
    cost_class = pos - neg
    cost_l1 = torch.cdist(boxes, target_boxes, p=1)
    xyxy_pred, xyxy_tgt = _to_xyxy(boxes), _to_xyxy(target_boxes)
    cost_giou = -_giou(xyxy_pred, xyxy_tgt)
    return (
        float(recipe.matcher_class_weight) * cost_class
        + float(recipe.matcher_l1_weight) * cost_l1
        + float(recipe.matcher_giou_weight) * cost_giou
    )


@torch.no_grad()
def match_predictions(output, targets: tuple[Any, ...]) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    """Independent Hungarian assignment over active queries (focal-derived cost)."""
    targets = tuple(targets)
    if output.logits.ndim != 3 or output.boxes.ndim != 3 or output.active.ndim != 2:
        raise ValueError("branch outputs must be batched [B,Q,...]")
    batch = int(output.logits.shape[0])
    if len(targets) != batch:
        raise ValueError("targets must align with branch batch")
    if output.active.shape != output.logits.shape[:2]:
        raise ValueError("branch active mask must align with logits")
    device = output.logits.device
    result = []
    for index, target in enumerate(targets):
        active_idx = torch.nonzero(output.active[index], as_tuple=False).flatten()
        if active_idx.numel() == 0 or target.labels.numel() == 0:
            result.append(
                (
                    torch.zeros(0, dtype=torch.int64, device=device),
                    torch.zeros(0, dtype=torch.int64, device=device),
                )
            )
            continue
        pred_logits = output.logits[index, active_idx]
        raw_boxes = output.boxes[index, active_idx]
        if not bool(torch.isfinite(pred_logits).all()):
            raise ValueError("active logits must be finite")
        if not bool(torch.isfinite(raw_boxes).all()):
            raise ValueError("active prediction boxes must be finite")
        pred_boxes = _sanitize(raw_boxes)
        tgt_boxes = _sanitize(target.boxes.to(device=device, dtype=pred_boxes.dtype))
        tgt_labels = target.labels.to(device=device, dtype=torch.int64)
        cost = _focal_match_cost_default(pred_logits, pred_boxes, tgt_labels, tgt_boxes)
        cost = torch.nan_to_num(cost, nan=1.0)
        rows, cols = linear_sum_assignment(cost.detach().cpu().numpy())
        result.append(
            (
                active_idx[torch.as_tensor(rows, dtype=torch.int64, device=device)],
                torch.as_tensor(cols, dtype=torch.int64, device=device),
            )
        )
    return tuple(result)


def _focal_match_cost_default(logits, boxes, labels, target_boxes):
    probs = torch.sigmoid(logits)
    p = probs[:, labels]
    alpha, gamma = 0.25, 2.0
    pos = alpha * ((1.0 - p) ** gamma) * (-(p + 1e-8).log())
    neg = (1.0 - alpha) * (p ** gamma) * (-(1.0 - p + 1e-8).log())
    cost_class = pos - neg
    cost_l1 = torch.cdist(boxes, target_boxes, p=1)
    cost_giou = -_giou(_to_xyxy(boxes), _to_xyxy(target_boxes))
    return 2.0 * cost_class + 5.0 * cost_l1 + 2.0 * cost_giou


def _match_with_recipe(output, targets, recipe):
    batch = int(output.logits.shape[0])
    device = output.logits.device
    result = []
    for index, target in enumerate(targets):
        active_idx = torch.nonzero(output.active[index], as_tuple=False).flatten()
        if active_idx.numel() == 0 or target.labels.numel() == 0:
            result.append(
                (
                    torch.zeros(0, dtype=torch.int64, device=device),
                    torch.zeros(0, dtype=torch.int64, device=device),
                )
            )
            continue
        pred_logits = output.logits[index, active_idx]
        raw_boxes = output.boxes[index, active_idx]
        if not bool(torch.isfinite(pred_logits).all()):
            raise ValueError("active logits must be finite")
        if not bool(torch.isfinite(raw_boxes).all()):
            raise ValueError("active prediction boxes must be finite")
        pred_boxes = _sanitize(raw_boxes)
        tgt_boxes = _sanitize(target.boxes.to(device=device, dtype=pred_boxes.dtype))
        tgt_labels = target.labels.to(device=device, dtype=torch.int64)
        cost = _focal_match_cost(pred_logits, pred_boxes, tgt_labels, tgt_boxes, recipe)
        cost = torch.nan_to_num(cost, nan=1.0)
        rows, cols = linear_sum_assignment(cost.detach().cpu().numpy())
        result.append(
            (
                active_idx[torch.as_tensor(rows, dtype=torch.int64, device=device)],
                torch.as_tensor(cols, dtype=torch.int64, device=device),
            )
        )
    return tuple(result)


def _ignored_mask(
    boxes_cxcywh: torch.Tensor,
    ignore_boxes: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Unmatched predictions with intersection/pred-area > 0.5 are ignored."""
    ignored = torch.zeros(valid.shape, dtype=torch.bool, device=boxes_cxcywh.device)
    if ignore_boxes.numel() == 0:
        return ignored
    pred = _to_xyxy(boxes_cxcywh)
    ign = ignore_boxes.to(device=pred.device, dtype=pred.dtype)
    area = ((pred[..., 2] - pred[..., 0]).clamp(min=0) * (pred[..., 3] - pred[..., 1]).clamp(min=0))
    lt = torch.maximum(pred[:, None, :2], ign[None, :, :2])
    rb = torch.minimum(pred[:, None, 2:], ign[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    ratio = inter / area[:, None].clamp(min=1e-12)
    overlap = (ratio > 0.5).any(dim=-1)
    return overlap & valid


def _branch_components(
    output,
    targets: tuple[Any, ...],
    indices,
    *,
    num_boxes: float,
    recipe,
    class_weights: torch.Tensor | None,
    class_weight_factor: torch.Tensor | None = None,
    apply_ignore: bool = True,
) -> dict[str, torch.Tensor]:
    logits = output.logits
    boxes = output.boxes
    active = output.active.bool()
    batch, queries, classes = logits.shape
    if active.shape != (batch, queries):
        raise ValueError("branch active mask must align with logits")
    device, dtype = logits.device, logits.dtype
    active_logits = logits[active]
    active_boxes_raw = boxes[active]
    if not bool(torch.isfinite(active_logits).all()):
        raise ValueError("active logits must be finite")
    if not bool(torch.isfinite(active_boxes_raw).all()):
        raise ValueError("active prediction boxes must be finite")
    active_boxes = _sanitize(active_boxes_raw)
    row_to_flat = torch.full((batch, queries), -1, dtype=torch.int64, device=device)
    offset = 0
    for image_index in range(batch):
        local = torch.nonzero(active[image_index], as_tuple=False).flatten()
        row_to_flat[image_index, local] = torch.arange(
            offset, offset + int(local.numel()), dtype=torch.int64, device=device
        )
        offset += int(local.numel())
    total_active = offset
    target_class = torch.zeros((total_active, classes), dtype=torch.bool, device=device)
    target_score = torch.zeros((total_active, classes), dtype=dtype, device=device)
    ignored = torch.zeros((total_active,), dtype=torch.bool, device=device)
    matched_boxes, matched_targets, matched_labels, matched_src = [], [], [], []
    offset = 0
    for index, target in enumerate(targets):
        local_active = torch.nonzero(active[index], as_tuple=False).flatten()
        count_active = int(local_active.numel())
        src, tgt = indices[index]
        if int(src.numel()) != int(tgt.numel()):
            raise ValueError("matched source and target counts differ")
        matched = torch.zeros(count_active, dtype=torch.bool, device=device)
        if src.numel():
            flat_src = row_to_flat[index, src]
            if bool((flat_src < 0).any()):
                raise ValueError("matching index refers to an inactive query")
            local_src = flat_src - offset
            labels = target.labels.to(device=device, dtype=torch.int64)[tgt]
            tgt_boxes = _sanitize(target.boxes.to(device=device, dtype=dtype)[tgt])
            pred_boxes = active_boxes[flat_src]
            iou = torch.diag(
                _box_iou(_to_xyxy(pred_boxes.detach()), _to_xyxy(tgt_boxes))[0]
            ).detach()
            target_class[flat_src, labels] = True
            target_score[flat_src, labels] = iou.to(dtype)
            matched[local_src] = True
            matched_boxes.append(pred_boxes)
            matched_targets.append(tgt_boxes)
            matched_labels.append(labels)
            matched_src.append(flat_src)
        if count_active:
            ignore = _ignored_mask(
                active_boxes[offset : offset + count_active],
                target.ignore_boxes,
                ~matched,
            )
            ignored[offset : offset + count_active] = ignore
        offset += count_active
    valid = ~ignored if apply_ignore else torch.ones_like(ignored)
    zero_anchor = active_logits.sum() * 0.0
    pred_prob = torch.sigmoid(active_logits).detach()
    alpha = float(recipe.vfl_alpha)
    gamma = float(recipe.vfl_gamma)
    weight = alpha * pred_prob.pow(gamma) * (1.0 - target_class.to(dtype)) + target_score
    if class_weight_factor is not None:
        factor_matrix = torch.ones_like(active_logits, dtype=dtype)
        if matched_src:
            flat_src = torch.cat(matched_src)
            labels = torch.cat(matched_labels)
            factor_matrix[flat_src, labels] = class_weight_factor[labels].to(dtype)
        weight = weight * factor_matrix
    if bool(valid.any()):
        valid_logits = active_logits[valid]
        valid_targets = target_score[valid]
        valid_weight = weight[valid]
        bce = F.binary_cross_entropy_with_logits(
            valid_logits, valid_targets, weight=valid_weight, reduction="none"
        )
        vfl = bce.sum() / float(num_boxes)
    else:
        vfl = zero_anchor

    if matched_boxes:
        src_boxes = torch.cat(matched_boxes, dim=0)
        tgt_all = torch.cat(matched_targets, dim=0)
        loss_bbox = F.l1_loss(src_boxes, tgt_all, reduction="none").sum() / float(num_boxes)
        giou = torch.diag(_giou(_to_xyxy(src_boxes), _to_xyxy(tgt_all)))
        loss_giou = (1.0 - giou).sum() / float(num_boxes)
    else:
        loss_bbox = zero_anchor
        loss_giou = zero_anchor
    return {
        "vfl": vfl * float(recipe.vfl_class_weight),
        "bbox": loss_bbox * float(recipe.vfl_l1_weight),
        "giou": loss_giou * float(recipe.vfl_giou_weight),
    }


def _repeat_targets(targets: tuple[Any, ...], factor: int) -> tuple[Any, ...]:
    from .records import DetectionTarget

    repeated = []
    for target in targets:
        if target.labels.numel() == 0:
            repeated.append(target)
            continue
        boxes = target.boxes.repeat(factor, 1)
        labels = target.labels.repeat(factor)
        annotation_ids = tuple(target.annotation_ids) * int(factor)
        repeated.append(
            DetectionTarget(
                boxes=boxes,
                labels=labels,
                ignore_boxes=target.ignore_boxes,
                annotation_ids=annotation_ids,
            )
        )
    return tuple(repeated)


def _cdn_indices(denoising: DenoisingInputs, targets: tuple[Any, ...]):
    indices = []
    for image_index, target in enumerate(targets):
        count = int(target.labels.numel())
        if count == 0:
            device = denoising.content.device
            indices.append(
                (
                    torch.zeros(0, dtype=torch.int64, device=device),
                    torch.zeros(0, dtype=torch.int64, device=device),
                )
            )
            continue
        pos = denoising.positive_indices[image_index]
        if int(pos.numel()) != count * denoising.groups:
            raise ValueError("CDN positive_indices do not match groups/object counts")
        tgt_idx = torch.arange(count, dtype=torch.int64, device=pos.device).repeat(
            denoising.groups
        )
        indices.append((pos.to(torch.int64), tgt_idx))
    return tuple(indices)


def detection_losses(
    output,
    targets: tuple[Any, ...],
    *,
    recipe,
    class_weights: torch.Tensor | None = None,
    denoising: DenoisingInputs | None = None,
) -> dict[str, torch.Tensor]:
    """Compute named weighted loss components and their sum."""
    targets = tuple(targets)
    batch = len(targets)
    if output.proposals.logits.shape[0] != batch:
        raise ValueError("targets must align with detector output batch")
    output_identity = output.metadata.get("denoising")
    identity = None if denoising is None else denoising_identity(denoising)
    if output_identity != identity:
        raise ValueError("DetectorOutput.denoising does not correspond to denoising inputs")
    if denoising is not None and not output.denoising:
        raise ValueError("denoising outputs are missing")
    if denoising is None and output.denoising:
        raise ValueError("unexpected denoising outputs without denoising inputs")

    counts = torch.tensor(
        [int(target.labels.numel()) for target in targets], dtype=torch.float32
    )
    raw_total = float(counts.sum())
    num_boxes = max(1.0, raw_total)
    factor: torch.Tensor | None = None
    if class_weights is not None:
        classes = int(output.proposals.logits.shape[-1])
        if class_weights.shape != (classes,):
            raise ValueError("class_weights must match the class count")
        if not bool(torch.isfinite(class_weights).all()) or bool((class_weights <= 0).any()):
            raise ValueError("class_weights must be finite and positive")
        factor = class_weights.detach().to(
            device=output.proposals.logits.device,
            dtype=output.proposals.logits.dtype,
        )

    components: dict[str, torch.Tensor] = {}

    one_indices = [_match_with_recipe(layer, targets, recipe) for layer in output.one_to_one]
    for layer_index, (layer, indices) in enumerate(zip(output.one_to_one, one_indices)):
        parts = _branch_components(
            layer, targets, indices, num_boxes=num_boxes, recipe=recipe,
            class_weights=class_weights, class_weight_factor=factor,
        )
        for name, value in parts.items():
            components[f"one_to_one_{layer_index}_{name}"] = value

    if int(recipe.one_to_many_queries) > 0:
        repeated = _repeat_targets(targets, int(recipe.target_repetitions))
        many_boxes = max(1.0, raw_total * float(recipe.target_repetitions))
        for layer_index, layer in enumerate(output.one_to_many):
            indices = _match_with_recipe(layer, repeated, recipe)
            parts = _branch_components(
                layer, repeated, indices, num_boxes=many_boxes, recipe=recipe,
                class_weights=class_weights, class_weight_factor=factor,
            )
            weight = float(recipe.hybrid_weight)
            for name, value in parts.items():
                components[f"one_to_many_{layer_index}_{name}"] = value * weight

    proposal_indices = _match_with_recipe(output.proposals, targets, recipe)
    proposal_parts = _branch_components(
        output.proposals, targets, proposal_indices, num_boxes=num_boxes,
        recipe=recipe, class_weights=class_weights, class_weight_factor=factor,
    )
    for name, value in proposal_parts.items():
        components[f"proposal_{name}"] = value

    if denoising is not None:
        cdn_indices = _cdn_indices(denoising, targets)
        cdn_num_boxes = max(1.0, raw_total * float(denoising.groups))
        for layer_index, layer in enumerate(output.denoising):
            # Explicit adapter: CDN rows retain upstream background/padding
            # supervision; project ignore rectangles are not applied to CDN.
            parts = _branch_components(
                layer, targets, cdn_indices, num_boxes=cdn_num_boxes,
                recipe=recipe, class_weights=class_weights, class_weight_factor=factor,
                apply_ignore=False,
            )
            for name, value in parts.items():
                components[f"denoising_{layer_index}_{name}"] = value

    total = sum(components.values()) if components else output.proposals.logits.sum() * 0.0
    components["loss"] = total
    return components
