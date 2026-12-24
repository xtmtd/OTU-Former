"""Detailed detection decoding and multi-scale merging."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .records import BranchOutput, DetectionBatch, DetectionPrediction, DetectionRow
from .targets import (
    map_detection_box_to_source,
    validate_detection_support_domain,
)
from ...vision.geometry import GeometryTrace, map_points

__all__ = [
    "decode_detections",
    "decode_detections_batch",
    "merge_detection_scales",
    "preflight_tta_scales",
    "predict_detection",
    "predict_detection_batch",
    "iter_predict_detection_batch",
]

_MAX_INT32 = 2**31 - 1


def _flatten_branch(output: BranchOutput):
    logits = output.logits
    boxes = output.boxes
    active = output.active
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
        boxes = boxes.unsqueeze(0)
        if active.ndim == 1:
            active = active.unsqueeze(0)
    if logits.ndim != 3 or boxes.ndim != 3 or active.ndim != 2:
        raise ValueError("branch output must have shapes [B,Q,C], [B,Q,4], [B,Q]")
    if int(logits.shape[0]) != 1 or int(boxes.shape[0]) != 1 or int(active.shape[0]) != 1:
        raise ValueError("decode_detections requires a single image branch")
    if logits.shape[:2] != boxes.shape[:2] or logits.shape[:2] != active.shape:
        raise ValueError("branch logits, boxes and active mask do not align")
    if boxes.shape[-1] != 4:
        raise ValueError("branch boxes must end with four coordinates")
    return logits[0], boxes[0], active[0].to(torch.bool)


def _validate_category_indices(category_indices: Sequence[int] | None, classes: int):
    if category_indices is None:
        return None
    allowed = set()
    for value in category_indices:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("category indices must be integers")
        if value < 0 or value >= classes:
            raise ValueError("category index is out of range")
        allowed.add(value)
    return allowed


def _empty_prediction(row: DetectionRow) -> DetectionPrediction:
    return DetectionPrediction(
        image_key=row.image_key,
        boxes_xywh=np.zeros((0, 4), dtype=np.float32),
        scores=np.zeros(0, dtype=np.float32),
        class_indices=np.zeros(0, dtype=np.int64),
        order=(),
        clipped=np.zeros(0, dtype=bool),
    )


def _finish_host_candidates(
    scores_row,
    view_boxes_row,
    queries_row,
    classes_row,
    candidate_valid_row,
    row: DetectionRow,
    trace: GeometryTrace,
    *,
    min_score: float,
    scale_index: int,
    allowed_categories: set[int] | None,
) -> DetectionPrediction:
    """Exact baseline CPU-float64 centre/geometry/floor/category finishing."""
    scores = np.asarray(scores_row, dtype=np.float64)
    view_boxes = np.asarray(view_boxes_row, dtype=np.float64)
    selected_queries = np.asarray(queries_row, dtype=np.int64)
    selected_classes = np.asarray(classes_row, dtype=np.int64)
    valid = np.asarray(candidate_valid_row) > 0.5
    if not bool(valid.any()):
        return _empty_prediction(row)
    inverse = np.asarray(trace.view_to_source, dtype=np.float64)
    width, height = (float(value) for value in trace.source_wh)
    cx = view_boxes[:, 0]
    cy = view_boxes[:, 1]
    denom = inverse[2, 0] * cx + inverse[2, 1] * cy + inverse[2, 2]
    if bool((np.abs(denom[valid]) <= 1e-12).any()):
        raise ValueError("degenerate geometry map: homogeneous weight is zero")
    safe_denom = np.where(valid, denom, 1.0)
    source_cx = (
        inverse[0, 0] * cx + inverse[0, 1] * cy + inverse[0, 2]
    ) / safe_denom
    source_cy = (
        inverse[1, 0] * cx + inverse[1, 1] * cy + inverse[1, 2]
    ) / safe_denom
    centre_ok = (
        np.isfinite(source_cx)
        & np.isfinite(source_cy)
        & (source_cx >= -1e-7)
        & (source_cx <= width + 1e-7)
        & (source_cy >= -1e-7)
        & (source_cy <= height + 1e-7)
    )
    valid = valid & centre_ok
    if not bool(valid.any()):
        return _empty_prediction(row)
    scores = scores[valid]
    view_boxes = view_boxes[valid]
    selected_queries = selected_queries[valid]
    selected_classes = selected_classes[valid]
    box_cx = view_boxes[:, 0]
    box_cy = view_boxes[:, 1]
    box_w = view_boxes[:, 2]
    box_h = view_boxes[:, 3]
    corners_x = np.stack(
        (
            box_cx - box_w / 2.0,
            box_cx + box_w / 2.0,
            box_cx + box_w / 2.0,
            box_cx - box_w / 2.0,
        ),
        axis=1,
    )
    corners_y = np.stack(
        (
            box_cy - box_h / 2.0,
            box_cy - box_h / 2.0,
            box_cy + box_h / 2.0,
            box_cy + box_h / 2.0,
        ),
        axis=1,
    )
    corner_points = np.stack((corners_x, corners_y), axis=-1).reshape(-1, 2)
    homogeneous = np.concatenate(
        (corner_points, np.ones((corner_points.shape[0], 1), dtype=np.float64)),
        axis=1,
    )
    mapped_h = homogeneous @ inverse.T
    mapped_denom = mapped_h[:, 2]
    if bool((np.abs(mapped_denom) <= 1e-12).any()):
        raise ValueError("degenerate geometry map: homogeneous weight is zero")
    mapped = (mapped_h[:, :2] / mapped_denom[:, None]).reshape(-1, 4, 2)
    mapped_finite = np.isfinite(mapped).all(axis=(1, 2))
    with np.errstate(invalid="ignore"):
        min_x = mapped[:, :, 0].min(axis=1)
        max_x = mapped[:, :, 0].max(axis=1)
        min_y = mapped[:, :, 1].min(axis=1)
        max_y = mapped[:, :, 1].max(axis=1)
    x1 = np.maximum(0.0, min_x)
    y1 = np.maximum(0.0, min_y)
    x2 = np.minimum(width, max_x)
    y2 = np.minimum(height, max_y)
    geometry_valid = mapped_finite & (x2 > x1) & (y2 > y1)
    clipped = (min_x < 0.0) | (min_y < 0.0) | (max_x > width) | (max_y > height)
    keep = geometry_valid & (scores >= float(min_score))
    if allowed_categories is not None:
        allowed_array = np.asarray(sorted(allowed_categories), dtype=np.int64)
        keep = keep & np.isin(selected_classes, allowed_array)
    kept_queries = selected_queries[keep]
    kept_classes = selected_classes[keep]
    kept_scores = scores[keep]
    kept_x1 = x1[keep]
    kept_y1 = y1[keep]
    kept_x2 = x2[keep]
    kept_y2 = y2[keep]
    return DetectionPrediction(
        image_key=row.image_key,
        boxes_xywh=np.stack(
            (kept_x1, kept_y1, kept_x2 - kept_x1, kept_y2 - kept_y1), axis=1,
        ).astype(np.float32).reshape(-1, 4),
        scores=kept_scores.astype(np.float32),
        class_indices=kept_classes.astype(np.int64),
        order=tuple(
            (int(scale_index), int(query), int(class_id))
            for query, class_id in zip(kept_queries, kept_classes)
        ),
        clipped=clipped[keep].astype(bool),
    )


def _split_float32_pair(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dekker split of a float32 tensor into high/low parts."""
    c = values * 4097.0
    high = c - (c - values)
    low = values - high
    return high, low


def _dd_add(
    a_high: torch.Tensor, a_low: torch.Tensor,
    b_high: torch.Tensor, b_low: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    total = a_high + b_high
    virtual = total - a_high
    error = (a_high - (total - virtual)) + (b_high - virtual)
    error = error + a_low + b_low
    high = total + error
    low = error - (high - total)
    return high, low


def _two_prod(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    product = a * b
    a_high, a_low = _split_float32_pair(a)
    b_high, b_low = _split_float32_pair(b)
    error = ((a_high * b_high - product) + a_high * b_low + a_low * b_high) + a_low * b_low
    high = product + error
    low = error - (high - product)
    return high, low


def _coeff_pair(values: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    high_np = values.astype(np.float32)
    low_np = (values - high_np.astype(np.float64)).astype(np.float32)
    return (
        torch.as_tensor(high_np, device=device),
        torch.as_tensor(low_np, device=device),
    )


def _dd_coeff_times(
    coeff_high: torch.Tensor, coeff_low: torch.Tensor, value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    high_part, low_part = _two_prod(coeff_high, value)
    second_high, second_low = _two_prod(coeff_low, value)
    return _dd_add(high_part, low_part, second_high, second_low)


def _dd_compare_sign_nonnegative(
    high: torch.Tensor, low: torch.Tensor, *, positive_denominator: torch.Tensor,
) -> torch.Tensor:
    nonnegative = (high > 0) | ((high == 0) & (low >= 0))
    nonpositive = (high < 0) | ((high == 0) & (low <= 0))
    return torch.where(positive_denominator, nonnegative, nonpositive)


def _dd_form(
    a: np.ndarray, b: np.ndarray, c: np.ndarray,
    x: torch.Tensor, y: torch.Tensor, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    a_hi, a_lo = _coeff_pair(a, device)
    b_hi, b_lo = _coeff_pair(b, device)
    c_hi, c_lo = _coeff_pair(c, device)
    term_x = _dd_coeff_times(a_hi[:, None], a_lo[:, None], x)
    term_y = _dd_coeff_times(b_hi[:, None], b_lo[:, None], y)
    return _dd_add(
        *term_x,
        *_dd_add(*term_y, c_hi[:, None], c_lo[:, None]),
    )


def _dd_strict_positive(high: torch.Tensor, low: torch.Tensor) -> torch.Tensor:
    return (high > 0) | ((high == 0) & (low > 0))


def _mps_exact_nonaffine_center_eligible(
    view_boxes: torch.Tensor,
    inverse_np: np.ndarray,
    widths: np.ndarray,
    heights: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Projective centre eligibility using device double-double comparisons."""
    device = view_boxes.device
    x = view_boxes[..., 0]
    y = view_boxes[..., 1]
    count = inverse_np.shape[0]
    zero = np.zeros(count, dtype=np.float64)
    n_x = _dd_form(
        inverse_np[:, 0, 0], inverse_np[:, 0, 1], inverse_np[:, 0, 2],
        x, y, device,
    )
    n_y = _dd_form(
        inverse_np[:, 1, 0], inverse_np[:, 1, 1], inverse_np[:, 1, 2],
        x, y, device,
    )
    denom = _dd_form(
        inverse_np[:, 2, 0], inverse_np[:, 2, 1], inverse_np[:, 2, 2],
        x, y, device,
    )
    eps_values = np.full(count, 1e-12, dtype=np.float64)
    eps_hi, eps_lo = _coeff_pair(eps_values, device)
    d_minus = _dd_add(
        *denom, -eps_hi[:, None], -eps_lo[:, None],
    )
    d_plus = _dd_add(*denom, eps_hi[:, None], eps_lo[:, None])
    positive = _dd_strict_positive(*d_minus)  # D > 1e-12
    negative = _dd_strict_positive(-d_plus[0], -d_plus[1])  # D < -1e-12
    nondegenerate = positive | negative
    exploit_bounds = []

    def bound_ok(
        a: np.ndarray, b: np.ndarray, c: np.ndarray, *, negate: bool,
    ) -> torch.Tensor:
        form_high, form_low = _dd_form(a, b, c, x, y, device)
        if negate:
            form_high, form_low = -form_high, -form_low
        nonnegative = (form_high > 0) | (
            (form_high == 0) & (form_low >= 0)
        )
        nonpositive = (form_high < 0) | (
            (form_high == 0) & (form_low <= 0)
        )
        return torch.where(positive, nonnegative, nonpositive)

    factor_x_low = np.full(count, 1e-7, dtype=np.float64)
    factor_x_high = widths + 1e-7
    factor_y_low = np.full(count, 1e-7, dtype=np.float64)
    factor_y_high = heights + 1e-7
    exploit_bounds.append(bound_ok(
        inverse_np[:, 0, 0] + factor_x_low * inverse_np[:, 2, 0],
        inverse_np[:, 0, 1] + factor_x_low * inverse_np[:, 2, 1],
        inverse_np[:, 0, 2] + factor_x_low * inverse_np[:, 2, 2],
        negate=False,
    ))
    exploit_bounds.append(bound_ok(
        inverse_np[:, 0, 0] - factor_x_high * inverse_np[:, 2, 0],
        inverse_np[:, 0, 1] - factor_x_high * inverse_np[:, 2, 1],
        inverse_np[:, 0, 2] - factor_x_high * inverse_np[:, 2, 2],
        negate=True,
    ))
    exploit_bounds.append(bound_ok(
        inverse_np[:, 1, 0] + factor_y_low * inverse_np[:, 2, 0],
        inverse_np[:, 1, 1] + factor_y_low * inverse_np[:, 2, 1],
        inverse_np[:, 1, 2] + factor_y_low * inverse_np[:, 2, 2],
        negate=False,
    ))
    exploit_bounds.append(bound_ok(
        inverse_np[:, 1, 0] - factor_y_high * inverse_np[:, 2, 0],
        inverse_np[:, 1, 1] - factor_y_high * inverse_np[:, 2, 1],
        inverse_np[:, 1, 2] - factor_y_high * inverse_np[:, 2, 2],
        negate=True,
    ))
    valid = nondegenerate
    for condition in exploit_bounds:
        valid = valid & condition
    return valid, ~nondegenerate


def _mps_exact_affine_center_eligible(
    view_boxes: torch.Tensor,
    inverse_np: np.ndarray,
    widths: np.ndarray,
    heights: np.ndarray,
) -> torch.Tensor:
    """Compare affine source centres in device double-double arithmetic.

    MPS float32 can round a centre just outside the source domain back to the
    boundary. Double-double (float32-pair) arithmetic decides the float64
    baseline tolerance comparisons without a host query payload transfer.
    """
    device = view_boxes.device
    x = view_boxes[..., 0]
    y = view_boxes[..., 1]
    denom_values = inverse_np[:, 2, 2]
    positive_denominator = torch.as_tensor(
        denom_values > 0.0, device=device,
    )[:, None]

    def linear_form(row: int) -> tuple[torch.Tensor, torch.Tensor]:
        a = inverse_np[:, row, 0]
        b = inverse_np[:, row, 1]
        c = inverse_np[:, row, 2]
        a_hi, a_lo = _coeff_pair(a, device)
        b_hi, b_lo = _coeff_pair(b, device)
        c_hi, c_lo = _coeff_pair(c, device)
        term_x = _dd_coeff_times(a_hi[:, None], a_lo[:, None], x)
        term_y = _dd_coeff_times(b_hi[:, None], b_lo[:, None], y)
        return _dd_add(
            *term_x,
            *_dd_add(*term_y, c_hi[:, None], c_lo[:, None]),
        )

    x_high, x_low = linear_form(0)
    y_high, y_low = linear_form(1)

    def boundary_ok(
        form_high: torch.Tensor, form_low: torch.Tensor,
        inverse_row: int, bound: np.ndarray,
    ) -> torch.Tensor:
        # F = (a*x + b*y + c) - bound*k; source = N/k.
        bound_k = bound * denom_values
        bk_high, bk_low = _coeff_pair(bound_k, device)
        diff_high, diff_low = _dd_add(
            form_high, form_low, -bk_high[:, None], -bk_low[:, None],
        )
        return _dd_compare_sign_nonnegative(
            diff_high, diff_low, positive_denominator=positive_denominator,
        )

    lower = np.full_like(widths, -1e-7, dtype=np.float64)
    upper_x = widths + 1e-7
    upper_y = heights + 1e-7
    x_lower_ok = boundary_ok(x_high, x_low, 0, lower)
    # Upper: bound*k - N satisfies the reversed comparison to zero.
    bk_high, bk_low = _coeff_pair(upper_x * denom_values, device)
    upper_high, upper_low = _dd_add(
        bk_high[:, None], bk_low[:, None], -x_high, -x_low,
    )
    x_upper_ok = _dd_compare_sign_nonnegative(
        upper_high, upper_low, positive_denominator=positive_denominator,
    )
    y_lower_ok = boundary_ok(y_high, y_low, 1, lower)
    bk_high, bk_low = _coeff_pair(upper_y * denom_values, device)
    y_upper_high, y_upper_low = _dd_add(
        bk_high[:, None], bk_low[:, None], -y_high, -y_low,
    )
    y_upper_ok = _dd_compare_sign_nonnegative(
        y_upper_high, y_upper_low, positive_denominator=positive_denominator,
    )
    return x_lower_ok & x_upper_ok & y_lower_ok & y_upper_ok


def _decode_mps_reduced_from_tensors(
    logits: torch.Tensor,
    boxes: torch.Tensor,
    active: torch.Tensor,
    rows: Sequence[DetectionRow],
    traces: Sequence[GeometryTrace],
    *,
    min_score: float,
    max_detections: int | None,
    scale_index: int,
    allowed_categories: set[int] | None,
) -> tuple[DetectionPrediction, ...]:
    """MPS decode: exact device eligibility, cap reduction, bounded payload.

    Affine centres use the specialized fast float32-pair (double-double) path;
    projective/non-affine centres use general double-double ratio comparisons.
    Top-k/cap runs on device; only at most the retained cap candidates per row
    plus one degeneracy flag transfer for CPU-float64 geometry/floor finishing.
    """
    batch, queries, classes = (int(v) for v in logits.shape)
    device = boxes.device
    view_wh = torch.tensor(
        [
            [float(t.view_wh[0]), float(t.view_wh[1]),
             float(t.view_wh[0]), float(t.view_wh[1])]
            for t in traces
        ],
        device=device, dtype=boxes.dtype,
    )
    view_boxes = boxes * view_wh[:, None, :]
    scores = torch.sigmoid(logits.detach())
    finite_logits = torch.isfinite(logits).all(dim=-1)
    base_eligible = (
        active.to(torch.bool)
        & finite_logits
        & torch.isfinite(view_boxes).all(dim=-1)
        & (view_boxes[..., 2] > 0)
        & (view_boxes[..., 3] > 0)
    )
    inverse_np = np.stack([t.view_to_source for t in traces])
    widths = np.asarray([float(t.source_wh[0]) for t in traces], dtype=np.float64)
    heights = np.asarray([float(t.source_wh[1]) for t in traces], dtype=np.float64)
    exact_affine = all(
        t.view_to_source[2, 0] == 0.0 and t.view_to_source[2, 1] == 0.0
        for t in traces
    )
    if exact_affine:
        center_ok = _mps_exact_affine_center_eligible(
            view_boxes, inverse_np, widths, heights,
        )
        denom_small = np.abs(inverse_np[:, 2, 2]) <= 1e-12
        degenerate_flag = (
            base_eligible
            & torch.as_tensor(denom_small, device=device)[:, None]
        ).any(dim=1)
    else:
        center_ok, degenerate_queries = _mps_exact_nonaffine_center_eligible(
            view_boxes, inverse_np, widths, heights,
        )
        degenerate_flag = (base_eligible & degenerate_queries).any(dim=1)
    eligible = base_eligible & center_ok & ~degenerate_flag[:, None]
    valid_candidates = eligible[:, :, None].expand(batch, queries, classes)
    masked_scores = torch.where(
        valid_candidates, scores, torch.full_like(scores, -1.0),
    ).reshape(batch, queries * classes)
    cap = (
        queries * classes if max_detections is None
        else min(int(max_detections), queries * classes)
    )
    order = torch.argsort(masked_scores, dim=1, descending=True, stable=True)[:, :cap]
    selected_queries = order // classes
    selected_classes = order % classes
    selected_scores = scores.reshape(batch, queries * classes).gather(1, order)
    selected_boxes = view_boxes.gather(
        1, selected_queries.unsqueeze(-1).expand(-1, -1, 4),
    )
    candidate_valid = (
        valid_candidates.reshape(batch, queries * classes)
        .to(torch.int64).gather(1, order).to(torch.bool)
    )
    payload = torch.cat(
        (
            selected_scores[..., None].to(torch.float32),
            selected_boxes.to(torch.float32),
            selected_queries[..., None].to(torch.float32),
            selected_classes[..., None].to(torch.float32),
            candidate_valid[..., None].to(torch.float32),
        ),
        dim=-1,
    ).reshape(batch, -1)
    combined = torch.cat(
        (payload, degenerate_flag.to(torch.float32)[:, None]), dim=1,
    )
    data = combined.detach().cpu().numpy()
    candidate_data = data[:, : cap * 8].reshape(batch, cap, 8)
    flags = data[:, -1]
    for index in range(batch):
        if flags[index] > 0.5:
            raise ValueError("degenerate geometry map: homogeneous weight is zero")
    return tuple(
        _finish_host_candidates(
            candidate_data[index, :, 0],
            candidate_data[index, :, 1:5],
            candidate_data[index, :, 5].astype(np.int64),
            candidate_data[index, :, 6].astype(np.int64),
            candidate_data[index, :, 7],
            rows[index], traces[index], min_score=min_score,
            scale_index=scale_index, allowed_categories=allowed_categories,
        )
        for index in range(batch)
    )


def _decode_nonaffine_reduced_from_tensors(
    logits: torch.Tensor,
    boxes: torch.Tensor,
    active: torch.Tensor,
    rows: Sequence[DetectionRow],
    traces: Sequence[GeometryTrace],
    *,
    min_score: float,
    max_detections: int | None,
    scale_index: int,
    allowed_categories: set[int] | None,
) -> tuple[DetectionPrediction, ...]:
    """CPU/CUDA projective decode with device float64 eligibility and cap reduction."""
    batch, queries, classes = (int(v) for v in logits.shape)
    device = boxes.device
    view_wh = torch.tensor(
        [
            [float(t.view_wh[0]), float(t.view_wh[1]),
             float(t.view_wh[0]), float(t.view_wh[1])]
            for t in traces
        ],
        device=device, dtype=boxes.dtype,
    )
    view_boxes = boxes * view_wh[:, None, :]
    scores = torch.sigmoid(logits.detach())
    finite_logits = torch.isfinite(logits).all(dim=-1)
    base_eligible = (
        active.to(torch.bool)
        & finite_logits
        & torch.isfinite(view_boxes).all(dim=-1)
        & (view_boxes[..., 2] > 0)
        & (view_boxes[..., 3] > 0)
    )
    compute_dtype = torch.float64
    inverse = torch.as_tensor(
        np.stack([t.view_to_source for t in traces]),
        device=device, dtype=compute_dtype,
    )
    cx = view_boxes[..., 0].to(compute_dtype)
    cy = view_boxes[..., 1].to(compute_dtype)
    denom = (
        inverse[:, 2, 0:1] * cx + inverse[:, 2, 1:2] * cy + inverse[:, 2, 2:3]
    )
    degenerate = base_eligible & (denom.abs() <= 1e-12)
    safe_denom = torch.where(
        denom.abs() > 1e-12, denom, torch.ones_like(denom),
    )
    source_cx = (
        inverse[:, 0, 0:1] * cx
        + inverse[:, 0, 1:2] * cy
        + inverse[:, 0, 2:3]
    ) / safe_denom
    source_cy = (
        inverse[:, 1, 0:1] * cx
        + inverse[:, 1, 1:2] * cy
        + inverse[:, 1, 2:3]
    ) / safe_denom
    source_w = torch.tensor(
        [float(t.source_wh[0]) for t in traces], device=device, dtype=compute_dtype,
    )
    source_h = torch.tensor(
        [float(t.source_wh[1]) for t in traces], device=device, dtype=compute_dtype,
    )
    center_ok = (
        torch.isfinite(source_cx)
        & torch.isfinite(source_cy)
        & (source_cx >= -1e-7)
        & (source_cx <= source_w[:, None] + 1e-7)
        & (source_cy >= -1e-7)
        & (source_cy <= source_h[:, None] + 1e-7)
    )
    eligible = base_eligible & ~degenerate & center_ok
    valid_candidates = eligible[:, :, None].expand(batch, queries, classes)
    masked_scores = torch.where(
        valid_candidates, scores, torch.full_like(scores, -1.0),
    ).reshape(batch, queries * classes)
    cap = (
        queries * classes if max_detections is None
        else min(int(max_detections), queries * classes)
    )
    order = torch.argsort(masked_scores, dim=1, descending=True, stable=True)[:, :cap]
    selected_queries = order // classes
    selected_classes = order % classes
    selected_scores = scores.reshape(batch, queries * classes).gather(1, order)
    selected_boxes = view_boxes.gather(
        1, selected_queries.unsqueeze(-1).expand(-1, -1, 4),
    )
    candidate_valid = (
        valid_candidates.reshape(batch, queries * classes)
        .to(torch.int64).gather(1, order).to(torch.bool)
    )
    payload = torch.cat(
        (
            selected_scores[..., None].to(torch.float32),
            selected_boxes.to(torch.float32),
            selected_queries[..., None].to(torch.float32),
            selected_classes[..., None].to(torch.float32),
            candidate_valid[..., None].to(torch.float32),
        ),
        dim=-1,
    ).reshape(batch, -1)
    degenerate_flag = degenerate.any(dim=1)
    combined = torch.cat(
        (payload, degenerate_flag.to(torch.float32)[:, None]), dim=1,
    )
    data = combined.detach().cpu().numpy()
    candidate_data = data[:, : cap * 8].reshape(batch, cap, 8)
    flags = data[:, -1]
    for index in range(batch):
        if flags[index] > 0.5:
            raise ValueError("degenerate geometry map: homogeneous weight is zero")
    return tuple(
        _finish_host_candidates(
            candidate_data[index, :, 0],
            candidate_data[index, :, 1:5],
            candidate_data[index, :, 5].astype(np.int64),
            candidate_data[index, :, 6].astype(np.int64),
            candidate_data[index, :, 7],
            rows[index], traces[index], min_score=min_score,
            scale_index=scale_index, allowed_categories=allowed_categories,
        )
        for index in range(batch)
    )


def decode_detections(
    output: BranchOutput,
    row: DetectionRow,
    trace: GeometryTrace,
    *,
    min_score: float,
    max_detections: int | None,
    scale_index: int = 0,
    category_indices: Sequence[int] | None = None,
) -> DetectionPrediction:
    """Decode one view with upstream flat query x class top-k semantics."""
    if trace.source_wh != (row.width, row.height):
        raise ValueError("trace source size must match the detection row")
    validate_detection_support_domain(trace)
    if isinstance(scale_index, bool) or not isinstance(scale_index, int) or scale_index < 0:
        raise ValueError("scale_index must be a non-negative integer")
    min_score = float(min_score)
    if not math.isfinite(min_score):
        raise ValueError("min_score must be finite")
    if max_detections is not None:
        if isinstance(max_detections, bool) or not isinstance(max_detections, int) or max_detections < 0:
            raise ValueError("max_detections must be a non-negative integer or None")
    logits, boxes, active = _flatten_branch(output)
    queries, classes = int(logits.shape[0]), int(logits.shape[1])
    allowed_categories = _validate_category_indices(category_indices, classes)
    if queries == 0 or classes == 0:
        return DetectionPrediction(
            image_key=row.image_key,
            boxes_xywh=np.zeros((0, 4), dtype=np.float32),
            scores=np.zeros(0, dtype=np.float32),
            class_indices=np.zeros(0, dtype=np.int64),
            order=(),
            clipped=np.zeros(0, dtype=bool),
        )
    device = boxes.device
    trace_affine = bool(
        np.allclose(trace.view_to_source[2], [0.0, 0.0, trace.view_to_source[2, 2]])
    )
    if device.type == "mps":
        decoded, = _decode_mps_reduced_from_tensors(
            logits.unsqueeze(0), boxes.unsqueeze(0), active.unsqueeze(0),
            (row,), (trace,), min_score=min_score,
            max_detections=max_detections, scale_index=scale_index,
            allowed_categories=allowed_categories,
        )
        return decoded
    if not trace_affine:
        decoded, = _decode_nonaffine_reduced_from_tensors(
            logits.unsqueeze(0), boxes.unsqueeze(0), active.unsqueeze(0),
            (row,), (trace,), min_score=min_score,
            max_detections=max_detections, scale_index=scale_index,
            allowed_categories=allowed_categories,
        )
        return decoded
    view_w, view_h = (int(v) for v in trace.view_wh)
    source_w, source_h = (float(v) for v in trace.source_wh)
    scale = torch.tensor(
        [float(view_w), float(view_h), float(view_w), float(view_h)],
        device=device,
        dtype=boxes.dtype,
    )
    view_boxes = boxes * scale
    base_eligible = active.to(torch.bool) & torch.isfinite(logits).all(dim=-1)
    base_eligible = base_eligible & torch.isfinite(view_boxes).all(dim=-1)
    cx32, cy32, width32, height32 = view_boxes.detach().unbind(dim=-1)
    base_eligible = base_eligible & (width32 > 0) & (height32 > 0)
    # All selection/geometry/filtering work stays on the tensor path; only the
    # bounded retained candidates cross to host once below.
    compute_dtype = torch.float32 if device.type == "mps" else torch.float64
    inverse = torch.as_tensor(
        trace.view_to_source, device=device, dtype=compute_dtype
    )
    cx = cx32.to(compute_dtype)
    cy = cy32.to(compute_dtype)
    denom = inverse[2, 0] * cx + inverse[2, 1] * cy + inverse[2, 2]
    source_cx = (inverse[0, 0] * cx + inverse[0, 1] * cy + inverse[0, 2]) / denom
    source_cy = (inverse[1, 0] * cx + inverse[1, 1] * cy + inverse[1, 2]) / denom
    valid_centres = (
        torch.isfinite(source_cx)
        & torch.isfinite(source_cy)
        & (source_cx >= -1e-7)
        & (source_cx <= source_w + 1e-7)
        & (source_cy >= -1e-7)
        & (source_cy <= source_h + 1e-7)
    )
    eligible = base_eligible & valid_centres
    scores = torch.sigmoid(logits.detach())
    query_index = torch.arange(queries, device=device, dtype=torch.int64)[:, None]
    class_index = torch.arange(classes, device=device, dtype=torch.int64)[None, :]
    valid_candidates = eligible[:, None].expand(queries, classes)
    # Query-major/class-minor flattened scores; stable descending sort retains
    # exact query-then-class tie order.
    masked_scores = torch.where(
        valid_candidates,
        scores,
        torch.full_like(scores, -1.0),
    ).reshape(-1)
    order_index = torch.argsort(masked_scores, descending=True, stable=True)
    if max_detections is not None:
        order_index = order_index[: int(max_detections)]
    valid_flat = valid_candidates.reshape(-1)
    order_index = order_index[valid_flat[order_index]]
    if int(order_index.numel()) == 0:
        return DetectionPrediction(
            image_key=row.image_key,
            boxes_xywh=np.zeros((0, 4), dtype=np.float32),
            scores=np.zeros(0, dtype=np.float32),
            class_indices=np.zeros(0, dtype=np.int64),
            order=(),
            clipped=np.zeros(0, dtype=bool),
        )
    selected_queries = order_index // classes
    selected_classes = order_index % classes
    box_values = view_boxes.detach()[selected_queries]
    box_cx = box_values[:, 0].to(compute_dtype)
    box_cy = box_values[:, 1].to(compute_dtype)
    box_w = box_values[:, 2].to(compute_dtype)
    box_h = box_values[:, 3].to(compute_dtype)
    corners_x = torch.stack(
        (
            box_cx - box_w / 2.0,
            box_cx + box_w / 2.0,
            box_cx + box_w / 2.0,
            box_cx - box_w / 2.0,
        ),
        dim=1,
    )
    corners_y = torch.stack(
        (
            box_cy - box_h / 2.0,
            box_cy - box_h / 2.0,
            box_cy + box_h / 2.0,
            box_cy + box_h / 2.0,
        ),
        dim=1,
    )
    mapped_denom = (
        inverse[2, 0] * corners_x + inverse[2, 1] * corners_y + inverse[2, 2]
    )
    mapped_x = (
        inverse[0, 0] * corners_x + inverse[0, 1] * corners_y + inverse[0, 2]
    ) / mapped_denom
    mapped_y = (
        inverse[1, 0] * corners_x + inverse[1, 1] * corners_y + inverse[1, 2]
    ) / mapped_denom
    mapped_finite = torch.isfinite(mapped_x).all(dim=1) & torch.isfinite(mapped_y).all(dim=1)
    min_x = mapped_x.min(dim=1).values
    max_x = mapped_x.max(dim=1).values
    min_y = mapped_y.min(dim=1).values
    max_y = mapped_y.max(dim=1).values
    clip_x1 = min_x.clamp(min=0.0, max=source_w)
    clip_y1 = min_y.clamp(min=0.0, max=source_h)
    clip_x2 = max_x.clamp(min=0.0, max=source_w)
    clip_y2 = max_y.clamp(min=0.0, max=source_h)
    width = clip_x2 - clip_x1
    height = clip_y2 - clip_y1
    clipped = (
        (min_x < 0.0)
        | (min_y < 0.0)
        | (max_x > source_w)
        | (max_y > source_h)
    )
    mapped_valid = mapped_finite & (width > 0.0) & (height > 0.0)
    selected_scores = scores.detach().reshape(-1)[order_index]
    if device.type == "mps":
        above_floor = selected_scores >= torch.tensor(
            min_score, device=device, dtype=selected_scores.dtype
        )
    else:
        above_floor = selected_scores.to(torch.float64) >= min_score
    keep = mapped_valid & above_floor
    if allowed_categories is not None:
        allowed_mask = torch.zeros(classes, dtype=torch.bool, device=device)
        for index in sorted(allowed_categories):
            allowed_mask[index] = True
        keep = keep & allowed_mask[selected_classes]
    kept_queries = selected_queries[keep]
    kept_classes = selected_classes[keep]
    kept_scores = selected_scores[keep]
    kept_x1 = clip_x1[keep]
    kept_y1 = clip_y1[keep]
    kept_width = width[keep]
    kept_height = height[keep]
    kept_clipped = clipped[keep]
    payload_dtype = torch.float32 if device.type == "mps" else torch.float64
    payload = torch.cat(
        (
            kept_x1[:, None].to(payload_dtype),
            kept_y1[:, None].to(payload_dtype),
            kept_width[:, None].to(payload_dtype),
            kept_height[:, None].to(payload_dtype),
            kept_scores[:, None].to(payload_dtype),
            kept_queries[:, None].to(payload_dtype),
            kept_classes[:, None].to(payload_dtype),
            kept_clipped[:, None].to(payload_dtype),
        ),
        dim=1,
    ).detach().cpu().numpy()
    kept_boxes = payload[:, 0:4].astype(np.float32, copy=False)
    kept_scores_np = payload[:, 4].astype(np.float32, copy=False)
    kept_queries_np = payload[:, 5].astype(np.int64)
    kept_classes_np = payload[:, 6].astype(np.int64)
    kept_clipped_np = payload[:, 7] > 0.5
    kept_orders = tuple(
        (int(scale_index), int(query), int(class_id))
        for query, class_id in zip(kept_queries_np, kept_classes_np)
    )
    return DetectionPrediction(
        image_key=row.image_key,
        boxes_xywh=kept_boxes.reshape(-1, 4),
        scores=kept_scores_np,
        class_indices=kept_classes_np,
        order=kept_orders,
        clipped=kept_clipped_np,
    )


def decode_detections_batch(
    output: BranchOutput,
    rows: Sequence[DetectionRow],
    traces: Sequence[GeometryTrace],
    *,
    min_score: float,
    max_detections: int | None,
    scale_index: int = 0,
    category_indices: Sequence[int] | None = None,
) -> tuple[DetectionPrediction, ...]:
    """Batched vectorized decode with identical per-row ordering semantics."""
    rows = tuple(rows)
    traces = tuple(traces)
    if len(rows) != len(traces):
        raise ValueError("batch decode rows and traces must align")
    for row, trace in zip(rows, traces):
        if trace.source_wh != (row.width, row.height):
            raise ValueError("trace source size must match the detection row")
        validate_detection_support_domain(trace)
    if isinstance(scale_index, bool) or not isinstance(scale_index, int) or scale_index < 0:
        raise ValueError("scale_index must be a non-negative integer")
    min_score = float(min_score)
    if not math.isfinite(min_score):
        raise ValueError("min_score must be finite")
    if max_detections is not None:
        if isinstance(max_detections, bool) or not isinstance(max_detections, int) or max_detections < 0:
            raise ValueError("max_detections must be a non-negative integer or None")
    if not rows:
        return ()
    logits = output.logits
    boxes = output.boxes
    active = output.active
    if logits.ndim != 3 or boxes.ndim != 3 or active.ndim != 2:
        raise ValueError("branch output must have shapes [B,Q,C], [B,Q,4], [B,Q]")
    batch, queries, classes = int(logits.shape[0]), int(logits.shape[1]), int(logits.shape[2])
    if batch != len(rows):
        raise ValueError("branch batch must match rows")
    if logits.shape[:2] != boxes.shape[:2] or logits.shape[:2] != active.shape:
        raise ValueError("branch logits, boxes and active mask do not align")
    if boxes.shape[-1] != 4:
        raise ValueError("branch boxes must end with four coordinates")
    allowed_categories = _validate_category_indices(category_indices, classes)
    if queries == 0 or classes == 0 or max_detections == 0:
        return tuple(
            DetectionPrediction(
                image_key=row.image_key,
                boxes_xywh=np.zeros((0, 4), dtype=np.float32),
                scores=np.zeros(0, dtype=np.float32),
                class_indices=np.zeros(0, dtype=np.int64),
                order=(),
                clipped=np.zeros(0, dtype=bool),
            )
            for row in rows
        )
    device = boxes.device
    traces_affine = all(
        bool(np.allclose(t.view_to_source[2], [0.0, 0.0, t.view_to_source[2, 2]]))
        for t in traces
    )
    if device.type == "mps":
        return _decode_mps_reduced_from_tensors(
            logits, boxes, active, rows, traces,
            min_score=min_score, max_detections=max_detections,
            scale_index=scale_index, allowed_categories=allowed_categories,
        )
    if not traces_affine:
        return _decode_nonaffine_reduced_from_tensors(
            logits, boxes, active, rows, traces,
            min_score=min_score, max_detections=max_detections,
            scale_index=scale_index, allowed_categories=allowed_categories,
        )
    geometry_traces = traces
    view_wh = torch.tensor(
        [[float(t.view_wh[0]), float(t.view_wh[1]), float(t.view_wh[0]), float(t.view_wh[1])]
         for t in geometry_traces],
        device=device, dtype=boxes.dtype,
    )
    view_boxes = boxes * view_wh[:, None, :]
    active_mask = active.to(torch.bool)
    base_eligible = active_mask & torch.isfinite(logits).all(dim=-1)
    base_eligible = base_eligible & torch.isfinite(view_boxes).all(dim=-1)
    width32 = view_boxes[..., 2]
    height32 = view_boxes[..., 3]
    base_eligible = base_eligible & (width32 > 0) & (height32 > 0)
    compute_dtype = torch.float32 if device.type == "mps" else torch.float64
    inverse = torch.as_tensor(
        np.stack([t.view_to_source for t in geometry_traces]),
        device=device, dtype=compute_dtype,
    )
    cx = view_boxes[..., 0].to(compute_dtype)
    cy = view_boxes[..., 1].to(compute_dtype)
    denom = inverse[:, 2, 0:1] * cx + inverse[:, 2, 1:2] * cy + inverse[:, 2, 2:3]
    source_cx = (
        inverse[:, 0, 0:1] * cx + inverse[:, 0, 1:2] * cy + inverse[:, 0, 2:3]
    ) / denom
    source_cy = (
        inverse[:, 1, 0:1] * cx + inverse[:, 1, 1:2] * cy + inverse[:, 1, 2:3]
    ) / denom
    source_w = torch.tensor([float(t.source_wh[0]) for t in geometry_traces], device=device, dtype=compute_dtype)
    source_h = torch.tensor([float(t.source_wh[1]) for t in geometry_traces], device=device, dtype=compute_dtype)
    valid_centres = (
        torch.isfinite(source_cx)
        & torch.isfinite(source_cy)
        & (source_cx >= -1e-7)
        & (source_cx <= source_w[:, None] + 1e-7)
        & (source_cy >= -1e-7)
        & (source_cy <= source_h[:, None] + 1e-7)
    )
    eligible = base_eligible & valid_centres
    scores = torch.sigmoid(logits.detach())
    valid_candidates = eligible[:, :, None].expand(batch, queries, classes)
    masked_scores = torch.where(
        valid_candidates,
        scores,
        torch.full_like(scores, -1.0),
    ).reshape(batch, queries * classes)
    order = torch.argsort(masked_scores, dim=1, descending=True, stable=True)
    cap = queries * classes if max_detections is None else min(max_detections, queries * classes)
    order = order[:, :cap]
    selected_queries = order // classes
    selected_classes = order % classes
    candidate_valid = valid_candidates.reshape(batch, queries * classes).to(torch.int64).gather(1, order).to(torch.bool)
    box_values = view_boxes.gather(
        1, selected_queries.unsqueeze(-1).expand(-1, -1, 4)
    ).to(compute_dtype)
    box_cx, box_cy, box_w, box_h = box_values.unbind(dim=-1)
    corners_x = torch.stack(
        (box_cx - box_w / 2.0, box_cx + box_w / 2.0, box_cx + box_w / 2.0, box_cx - box_w / 2.0),
        dim=-1,
    )
    corners_y = torch.stack(
        (box_cy - box_h / 2.0, box_cy - box_h / 2.0, box_cy + box_h / 2.0, box_cy + box_h / 2.0),
        dim=-1,
    )
    mapped_denom = (
        inverse[:, 2, 0:1, None] * corners_x
        + inverse[:, 2, 1:2, None] * corners_y
        + inverse[:, 2, 2:3, None]
    )
    mapped_x = (
        inverse[:, 0, 0:1, None] * corners_x
        + inverse[:, 0, 1:2, None] * corners_y
        + inverse[:, 0, 2:3, None]
    ) / mapped_denom
    mapped_y = (
        inverse[:, 1, 0:1, None] * corners_x
        + inverse[:, 1, 1:2, None] * corners_y
        + inverse[:, 1, 2:3, None]
    ) / mapped_denom
    mapped_finite = torch.isfinite(mapped_x).all(dim=-1) & torch.isfinite(mapped_y).all(dim=-1)
    min_x = mapped_x.min(dim=-1).values
    max_x = mapped_x.max(dim=-1).values
    min_y = mapped_y.min(dim=-1).values
    max_y = mapped_y.max(dim=-1).values
    width = torch.minimum(max_x.clamp(min=0.0), source_w[:, None]) - torch.minimum(min_x.clamp(min=0.0), source_w[:, None])
    height = torch.minimum(max_y.clamp(min=0.0), source_h[:, None]) - torch.minimum(min_y.clamp(min=0.0), source_h[:, None])
    x1 = torch.minimum(min_x.clamp(min=0.0), source_w[:, None])
    y1 = torch.minimum(min_y.clamp(min=0.0), source_h[:, None])
    clipped = (
        (min_x < 0.0) | (min_y < 0.0)
        | (max_x > source_w[:, None]) | (max_y > source_h[:, None])
    )
    mapped_valid = candidate_valid & mapped_finite & (width > 0.0) & (height > 0.0)
    selected_scores = scores.reshape(batch, queries * classes).gather(1, order)
    if device.type == "mps":
        above_floor = selected_scores >= torch.tensor(min_score, device=device, dtype=selected_scores.dtype)
    else:
        above_floor = selected_scores.to(torch.float64) >= min_score
    keep = mapped_valid & above_floor
    if allowed_categories is not None:
        allowed_mask = torch.zeros(classes, dtype=torch.bool, device=device)
        for index in sorted(allowed_categories):
            allowed_mask[index] = True
        keep = keep & allowed_mask[selected_classes]
    payload_dtype = torch.float32 if device.type == "mps" else torch.float64
    payload = torch.stack(
        (
            x1.to(payload_dtype), y1.to(payload_dtype), width.to(payload_dtype), height.to(payload_dtype),
            selected_scores.to(payload_dtype), selected_queries.to(payload_dtype),
            selected_classes.to(payload_dtype), clipped.to(payload_dtype), keep.to(payload_dtype),
        ),
        dim=-1,
    ).detach().cpu().numpy()
    predictions = []
    for row_index, row in enumerate(rows):
        row_payload = payload[row_index]
        kept = row_payload[row_payload[:, 8] > 0.5]
        if kept.shape[0] == 0:
            predictions.append(DetectionPrediction(
                image_key=row.image_key,
                boxes_xywh=np.zeros((0, 4), dtype=np.float32),
                scores=np.zeros(0, dtype=np.float32),
                class_indices=np.zeros(0, dtype=np.int64),
                order=(),
                clipped=np.zeros(0, dtype=bool),
            ))
            continue
        kept_queries = kept[:, 5].astype(np.int64)
        kept_classes = kept[:, 6].astype(np.int64)
        predictions.append(DetectionPrediction(
            image_key=row.image_key,
            boxes_xywh=kept[:, 0:4].astype(np.float32, copy=False),
            scores=kept[:, 4].astype(np.float32, copy=False),
            class_indices=kept_classes,
            order=tuple(
                (int(scale_index), int(query), int(class_id))
                for query, class_id in zip(kept_queries, kept_classes)
            ),
            clipped=kept[:, 7] > 0.5,
        ))
    return tuple(predictions)


def _xywh_iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    if others.size == 0:
        return np.zeros(0, dtype=np.float64)
    x1 = box[0]
    y1 = box[1]
    x2 = box[0] + box[2]
    y2 = box[1] + box[3]
    ox1 = others[:, 0]
    oy1 = others[:, 1]
    ox2 = others[:, 0] + others[:, 2]
    oy2 = others[:, 1] + others[:, 3]
    inter_w = np.clip(np.minimum(x2, ox2) - np.maximum(x1, ox1), 0.0, None)
    inter_h = np.clip(np.minimum(y2, oy2) - np.maximum(y1, oy1), 0.0, None)
    inter = inter_w * inter_h
    union = np.maximum(box[2] * box[3], 0.0) + np.maximum(others[:, 2] * others[:, 3], 0.0) - inter
    return inter / np.maximum(union, 1e-12)


def merge_detection_scales(
    predictions: tuple[DetectionPrediction, ...],
    *,
    nms_iou: float,
    max_detections: int,
    category_indices: Sequence[int] | None = None,
) -> DetectionPrediction:
    """Merge source-coordinate TTA candidates with class-aware hard NMS."""
    predictions = tuple(predictions)
    if not predictions:
        raise ValueError("merge_detection_scales needs at least one prediction")
    image_key = predictions[0].image_key
    if any(item.image_key != image_key for item in predictions):
        raise ValueError("TTA predictions must belong to one image")
    nms_iou = float(nms_iou)
    if not math.isfinite(nms_iou) or not 0.0 <= nms_iou <= 1.0:
        raise ValueError("nms_iou must be finite in [0,1]")
    if isinstance(max_detections, bool) or not isinstance(max_detections, int) or max_detections < 0:
        raise ValueError("max_detections must be a non-negative integer")
    box_parts = []
    score_parts = []
    class_parts = []
    clipped_parts = []
    order_parts = []
    for prediction in predictions:
        boxes = np.asarray(prediction.boxes_xywh, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(prediction.scores, dtype=np.float64).reshape(-1)
        classes = np.asarray(prediction.class_indices, dtype=np.int64).reshape(-1)
        clipped = np.asarray(prediction.clipped, dtype=bool).reshape(-1)
        count = int(scores.shape[0])
        if not (boxes.shape[0] == count and classes.shape[0] == count and clipped.shape[0] == count):
            raise ValueError("TTA prediction arrays must align")
        if len(prediction.order) != count:
            raise ValueError("TTA prediction order must align with candidates")
        if count:
            if not (
                np.isfinite(scores).all()
                and np.isfinite(boxes).all()
                and (boxes[:, 2] > 0).all()
                and (boxes[:, 3] > 0).all()
            ):
                raise ValueError("TTA candidates must be finite with positive boxes")
            order_rows = []
            for entry in prediction.order:
                if len(entry) != 3:
                    raise ValueError("candidate order must be [scale,query,class]")
                order_rows.append((int(entry[0]), int(entry[1]), int(entry[2])))
            order_parts.append(np.asarray(order_rows, dtype=np.int64))
            box_parts.append(boxes)
            score_parts.append(scores)
            class_parts.append(classes)
            clipped_parts.append(clipped)
    if not box_parts:
        return DetectionPrediction(
            image_key=image_key,
            boxes_xywh=np.zeros((0, 4), dtype=np.float32),
            scores=np.zeros(0, dtype=np.float32),
            class_indices=np.zeros(0, dtype=np.int64),
            order=(),
            clipped=np.zeros(0, dtype=bool),
        )
    boxes = np.concatenate(box_parts, axis=0)
    scores = np.concatenate(score_parts, axis=0)
    classes = np.concatenate(class_parts, axis=0)
    clipped = np.concatenate(clipped_parts, axis=0)
    orders = np.concatenate(order_parts, axis=0)
    max_class = int(classes.max()) + 1
    allowed = _validate_category_indices(category_indices, max_class)
    # Score descending, then scale/query/class ascending; stable lexsort.
    sort_order = np.lexsort((
        orders[:, 2], orders[:, 1], orders[:, 0], -scores,
    ))
    kept_indices = np.empty(sort_order.shape[0], dtype=np.int64)
    kept_count = 0
    for candidate_index in sort_order:
        box = boxes[candidate_index]
        if kept_count:
            prior = kept_indices[:kept_count]
            same_class = classes[prior] == classes[candidate_index]
            if bool(same_class.any()):
                other = boxes[prior[same_class]]
                inter_w = np.clip(
                    np.minimum(box[0] + box[2], other[:, 0] + other[:, 2])
                    - np.maximum(box[0], other[:, 0]),
                    0.0, None,
                )
                inter_h = np.clip(
                    np.minimum(box[1] + box[3], other[:, 1] + other[:, 3])
                    - np.maximum(box[1], other[:, 1]),
                    0.0, None,
                )
                inter = inter_w * inter_h
                union = (
                    np.maximum(box[2] * box[3], 0.0)
                    + np.maximum(other[:, 2] * other[:, 3], 0.0)
                    - inter
                )
                ious = inter / np.maximum(union, 1e-12)
                if bool((ious > nms_iou).any()):
                    continue
        kept_indices[kept_count] = candidate_index
        kept_count += 1
    kept_indices = kept_indices[:kept_count]
    if max_detections == 0:
        retained = kept_indices[:0]
    else:
        retained = kept_indices[:max_detections]
    if allowed is not None:
        retained = retained[
            np.isin(classes[retained], np.asarray(sorted(allowed), dtype=np.int64))
        ]
    return DetectionPrediction(
        image_key=image_key,
        boxes_xywh=boxes[retained].astype(np.float32, copy=False).reshape(-1, 4),
        scores=scores[retained].astype(np.float32, copy=False),
        class_indices=classes[retained].astype(np.int64, copy=False),
        order=tuple(
            (int(orders[index, 0]), int(orders[index, 1]), int(orders[index, 2]))
            for index in retained
        ),
        clipped=clipped[retained].copy(),
    )


def _checked_product(left: int, right: int, name: str) -> int:
    value = int(left) * int(right)
    if value < 0 or value > 2**63 - 1:
        raise ValueError(f"{name} allocation product overflows")
    return value


def preflight_tta_scales(
    extra_scales: Any,
    *,
    base_wh: tuple[int, int],
    patch_hw: tuple[int, int] | None = None,
    fusion_recipe: Any | None = None,
    level_policy: str = "selected",
    level_indices: Sequence[int] | None = None,
    token_budget: int | None = None,
) -> dict[str, Any]:
    """Validate and estimate all extra TTA view scales before execution."""
    if extra_scales is None:
        raw = []
    elif isinstance(extra_scales, (str, bytes, Mapping)) or not isinstance(extra_scales, (tuple, list)):
        raise ValueError("tta_scales must be a finite explicit tuple/list of sizes")
    else:
        raw = list(extra_scales)
    base_w, base_h = (int(v) for v in base_wh)
    if base_w <= 0 or base_h <= 0:
        raise ValueError("base view size must be positive")
    base_pair = (base_h, base_w)
    normalized = []
    seen = {base_pair}
    patch_h, patch_w = (int(v) for v in patch_hw) if patch_hw is not None else (1, 1)
    if patch_h <= 0 or patch_w <= 0:
        raise ValueError("patch_hw must be positive")
    for index, item in enumerate(raw):
        if isinstance(item, bool):
            raise ValueError("TTA scale size must be exact integers")
        if isinstance(item, int):
            pair = (item, item)
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            if any(isinstance(v, bool) or not isinstance(v, int) for v in item):
                raise ValueError("TTA scale size must be exact integer side lengths")
            pair = (int(item[0]), int(item[1]))
        else:
            raise ValueError("TTA scale size must be an int or (height,width) pair")
        if any(value < 1 or value > _MAX_INT32 for value in pair):
            raise ValueError("TTA scale side lengths must lie in 1..2^31-1")
        if pair in seen:
            raise ValueError("duplicate TTA scale size (including base size)")
        seen.add(pair)
        height, width = pair
        if height % patch_h != 0 or width % patch_w != 0:
            raise ValueError("TTA scale size is not accepted by the native patch grid validator")
        grid_h = height // patch_h
        grid_w = width // patch_w
        if grid_h < 1 or grid_w < 1:
            raise ValueError("TTA scale native grid is empty")
        _checked_product(grid_h, grid_w, "scale grid")
        _checked_product(height, width, "scale view pixels")
        estimate = {"view_hw": [height, width], "grid_hw": [grid_h, grid_w]}
        if fusion_recipe is not None:
            from .levels import plan_detection_levels

            plan = plan_detection_levels(
                fusion_recipe, (grid_h, grid_w), policy=level_policy,
                indices=None if level_indices is None else tuple(level_indices),
                token_budget=token_budget,
            )
            levels = []
            total_tokens = 0
            for grid in plan.output_grids:
                tokens = _checked_product(grid[0], grid[1], "level tokens")
                total_tokens += tokens
                levels.append({"grid_hw": list(grid), "tokens": tokens})
            estimate.update({
                "levels": levels,
                "token_estimate": total_tokens,
                "executed_prefix": int(plan.executed_prefix),
            })
            if level_policy == "budget" and token_budget is not None:
                _checked_product(total_tokens, 1, "per-view budget")
        normalized.append(estimate)
    return {
        "scales": normalized,
        "scale_count": len(normalized) + 1,
        "per_view_token_budget": token_budget,
        "aggregate_cap": None,
        "serial": True,
        "estimates_are_not_guarantees": True,
    }


def _prediction_context(model, source, settings: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(settings, Mapping):
        raise ValueError("prediction settings must be a mapping")
    if "fusion_recipe" not in settings or "level_plan" not in settings:
        raise ValueError("prediction settings require fusion_recipe and level_plan")
    fusion_recipe = settings["fusion_recipe"]
    level_plan = settings["level_plan"]
    contract = getattr(source, "contract", None)
    input_hw = tuple(getattr(contract, "input_hw", ())) if contract is not None else ()
    patch_hw = tuple(getattr(contract, "patch_hw", ())) if contract is not None else None
    if len(input_hw) != 2:
        raise ValueError("prediction source contract needs input_hw")
    base_wh = (int(input_hw[1]), int(input_hw[0]))
    extra = preflight_tta_scales(
        settings.get("tta_scales", ()), base_wh=base_wh, patch_hw=patch_hw,
        fusion_recipe=fusion_recipe,
        level_policy=str(settings.get("detection_level_policy", "selected")),
        level_indices=settings.get("detection_levels"),
        token_budget=settings.get("detection_token_budget"),
    )
    min_score = float(settings.get("min_score", 0.001))
    max_detections = settings.get("max_detections", 100)
    nms_iou = float(settings.get("nms_iou", 0.5))
    category_indices = settings.get("category_indices")
    num_workers = settings.get("num_workers", 0)
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers must be a non-negative integer")
    batch_size = settings.get("batch_size", 1)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    parameter = next(model.parameters(), None)
    model_device = parameter.device if parameter is not None else None
    scale_sources: list[Any] = []
    if extra["scales"]:
        if isinstance(max_detections, bool) or not isinstance(max_detections, int):
            raise ValueError("TTA prediction needs an integer max_detections")
        sources_setting = settings.get("scale_sources")
        if sources_setting is None:
            raise ValueError("TTA extra scales require serial per-scale scale_sources")
        for index, scale in enumerate(extra["scales"]):
            if isinstance(sources_setting, Mapping):
                key = tuple(scale["view_hw"])
                if key not in sources_setting:
                    raise ValueError(f"missing TTA source for scale {key}")
                scale_sources.append(sources_setting[key])
            else:
                if not isinstance(sources_setting, (list, tuple)) or len(sources_setting) != len(extra["scales"]):
                    raise ValueError("scale_sources must align with extra scales")
                scale_sources.append(sources_setting[index])
    all_sources = [source, *scale_sources]
    all_scales = [{"view_hw": [base_wh[1], base_wh[0]]}, *extra["scales"]]
    plan_setting = settings.get("scale_plans")
    if plan_setting is None:
        scale_plans = (level_plan,) * len(all_sources)
    else:
        if not isinstance(plan_setting, (list, tuple)) or len(plan_setting) != len(all_sources):
            raise ValueError("scale_plans must align with prediction sources")
        scale_plans = tuple(plan_setting)
    return {
        "fusion_recipe": fusion_recipe,
        "fusion": settings.get("fusion"),
        "level_plan": level_plan,
        "min_score": min_score,
        "max_detections": max_detections,
        "nms_iou": nms_iou,
        "category_indices": category_indices,
        "num_workers": num_workers,
        "batch_size": batch_size,
        "prefetch": bool(settings.get("prefetch", True)),
        "model_device": model_device,
        "all_sources": all_sources,
        "all_scales": all_scales,
        "scale_plans": scale_plans,
        "extra_scales": bool(extra["scales"]),
    }


def predict_detection(
    model,
    source,
    row: DetectionRow,
    *,
    settings: Mapping[str, Any],
) -> DetectionPrediction:
    """Run single-view or serial multi-scale detection inference."""
    from .features import prepare_detection_features

    context = _prediction_context(model, source, settings)
    all_sources = context["all_sources"]
    all_scales = context["all_scales"]
    scale_plans = context["scale_plans"]
    multi_scale = context["extra_scales"]
    predictions = []
    for scale_index, (scale_source, scale_plan, scale) in enumerate(
        zip(all_sources, scale_plans, all_scales)
    ):
        levels = prepare_detection_features(
            scale_source, (row,), recipe=context["fusion_recipe"], plan=scale_plan,
            requires_grad=False, fusion=context["fusion"],
            num_workers=context["num_workers"], device=context["model_device"],
            feature_batch_size=1,
        )
        trace = levels[0][0].trace
        expected = (int(scale["view_hw"][1]), int(scale["view_hw"][0]))
        if tuple(int(v) for v in trace.view_wh) != expected:
            message = (
                "TTA source view size differs from its preflight scale"
                if multi_scale else "source view size differs from fitted base view"
            )
            raise ValueError(message)
        with torch.no_grad():
            output = model(DetectionBatch(rows=(row,), levels=(levels[0],), targets=None))
        branch = output.one_to_one[-1]
        if multi_scale:
            predictions.append(decode_detections(
                branch, row, trace,
                min_score=context["min_score"], max_detections=None,
                scale_index=scale_index, category_indices=None,
            ))
        else:
            return decode_detections(
                branch, row, trace,
                min_score=context["min_score"],
                max_detections=context["max_detections"],
                scale_index=0, category_indices=context["category_indices"],
            )
    return merge_detection_scales(
        tuple(predictions), nms_iou=context["nms_iou"],
        max_detections=context["max_detections"],
        category_indices=context["category_indices"],
    )


def _prepare_batch_task(
    scale_source: Any,
    chunk_rows: tuple[DetectionRow, ...],
    *,
    batch_size: int,
    num_workers: int,
) -> tuple[str, list[Any]]:
    if bool(getattr(scale_source, "online", False)):
        from ...vision.spatial_source import SpatialViewRequest

        requests = [SpatialViewRequest(row=row, augmentation="none") for row in chunk_rows]
        views = list(scale_source.prepare_views(requests, num_workers=num_workers))
        if len(views) != len(chunk_rows):
            raise ValueError("spatial source must yield exactly one view per row")
        return "views", views
    grids = list(scale_source.iter_grids(
        chunk_rows, feature_source="block-grid",
        batch_size=batch_size, num_workers=num_workers,
    ))
    if len(grids) != len(chunk_rows):
        raise ValueError("spatial source must yield exactly one grid per row")
    return "grids", grids


def _iter_batch_rows(
    context: Mapping[str, Any],
    model,
    source,
    rows: tuple[DetectionRow, ...],
):
    from concurrent.futures import ThreadPoolExecutor

    from .features import prepare_detection_features

    all_sources = context["all_sources"]
    all_scales = context["all_scales"]
    scale_plans = context["scale_plans"]
    n_scales = len(all_sources)
    multi_scale = context["extra_scales"]
    batch_size = context["batch_size"]
    num_workers = context["num_workers"]
    chunk_total = (len(rows) + batch_size - 1) // batch_size

    def task_stream():
        for chunk_index in range(chunk_total):
            start = chunk_index * batch_size
            chunk_rows = rows[start : start + batch_size]
            for scale_index in range(n_scales):
                yield (chunk_index, scale_index, chunk_rows)

    def prepare_one(task):
        chunk_index, scale_index, chunk_rows = task
        try:
            kind, payload = _prepare_batch_task(
                all_sources[scale_index], chunk_rows,
                batch_size=batch_size, num_workers=num_workers,
            )
            return task, kind, payload, None
        except Exception as error:  # noqa: BLE001 - propagated to chunk fallback
            return task, None, None, error

    executor = (
        ThreadPoolExecutor(max_workers=1) if context["prefetch"] else None
    )
    task_iterator = iter(task_stream())
    pending_future = None

    def advance():
        nonlocal pending_future
        if executor is not None:
            if pending_future is None:
                try:
                    task = next(task_iterator)
                except StopIteration:
                    return None
                pending_future = executor.submit(prepare_one, task)
            future = pending_future
            pending_future = None
            result = future.result()
            try:
                next_task = next(task_iterator)
            except StopIteration:
                next_task = None
            if next_task is not None:
                pending_future = executor.submit(prepare_one, next_task)
            return result
        try:
            task = next(task_iterator)
        except StopIteration:
            return None
        return prepare_one(task)

    failed_chunks: set[int] = set()
    current_chunk_index: int | None = None
    current_chunk_rows: tuple[DetectionRow, ...] | None = None
    scale_results: list[list[DetectionPrediction | None]] | None = None
    try:
        while True:
            item = advance()
            if item is None:
                break
            task, kind, payload, prepare_error = item
            chunk_index, scale_index, chunk_rows = task
            if chunk_index in failed_chunks:
                continue
            if chunk_index != current_chunk_index:
                current_chunk_index = chunk_index
                current_chunk_rows = chunk_rows
                scale_results = [
                    [None for _ in range(n_scales)] for _ in chunk_rows
                ]
            try:
                if prepare_error is not None:
                    raise prepare_error
                kwargs = (
                    {"prepared_views": payload}
                    if kind == "views"
                    else {"prepared_grids": payload}
                )
                levels = prepare_detection_features(
                    all_sources[scale_index], chunk_rows,
                    recipe=context["fusion_recipe"], plan=scale_plans[scale_index],
                    requires_grad=False, fusion=context["fusion"],
                    num_workers=num_workers, device=context["model_device"],
                    feature_batch_size=len(chunk_rows), **kwargs,
                )
                if len(levels) != len(chunk_rows):
                    raise ValueError("spatial source must yield exactly one level set per row")
                traces = []
                expected = (
                    int(all_scales[scale_index]["view_hw"][1]),
                    int(all_scales[scale_index]["view_hw"][0]),
                )
                for row_levels in levels:
                    if not row_levels:
                        raise ValueError("spatial source yielded an empty level set")
                    trace = row_levels[0].trace
                    if tuple(int(v) for v in trace.view_wh) != expected:
                        message = (
                            "TTA source view size differs from its preflight scale"
                            if multi_scale else "source view size differs from fitted base view"
                        )
                        raise ValueError(message)
                    traces.append(trace)
                with torch.no_grad():
                    output = model(DetectionBatch(
                        rows=chunk_rows, levels=tuple(levels), targets=None,
                    ))
                decoded = decode_detections_batch(
                    output.one_to_one[-1], chunk_rows, traces,
                    min_score=context["min_score"],
                    max_detections=None if multi_scale else context["max_detections"],
                    scale_index=scale_index,
                    category_indices=None if multi_scale else context["category_indices"],
                )
                if len(decoded) != len(chunk_rows):
                    raise ValueError("decoder did not yield one prediction per row")
                assert scale_results is not None
                for local_index, prediction in enumerate(decoded):
                    scale_results[local_index][scale_index] = prediction
                if scale_index == n_scales - 1:
                    finalized = []
                    for local_index, row in enumerate(chunk_rows):
                        row_predictions = scale_results[local_index]
                        if multi_scale:
                            prediction = merge_detection_scales(
                                tuple(
                                    item for item in row_predictions
                                    if item is not None
                                ),
                                nms_iou=context["nms_iou"],
                                max_detections=context["max_detections"],
                                category_indices=context["category_indices"],
                            )
                        else:
                            prediction = row_predictions[0]
                        if prediction is None:
                            raise RuntimeError(
                                "batched prediction lost a row result"
                            )
                        finalized.append(prediction)
                    for row, prediction in zip(chunk_rows, finalized):
                        yield prediction, None
                    current_chunk_index = None
                    current_chunk_rows = None
                    scale_results = None
            except Exception:  # noqa: BLE001 - isolate a failed batch per row
                failed_chunks.add(chunk_index)
                current_chunk_index = None
                current_chunk_rows = None
                scale_results = None
                for row in chunk_rows:
                    try:
                        prediction = predict_detection(
                            model, source, row, settings=context["settings"],
                        )
                    except Exception as row_error:  # noqa: BLE001 - recorded per row
                        yield None, row_error
                    else:
                        yield prediction, None
    finally:
        if executor is not None:
            if pending_future is not None:
                pending_future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)


def iter_predict_detection_batch(
    model,
    source,
    rows: Sequence[DetectionRow],
    *,
    settings: Mapping[str, Any],
) -> Any:
    """Yield ``(prediction, error)`` pairs in order with bounded memory.

    At most the current image batch, its TTA outputs and one in-flight prefetch
    task are retained; runtime prediction consumes each row immediately.
    """
    row_list = tuple(rows)
    if not row_list:
        return iter(())
    try:
        context = _prediction_context(model, source, settings)
    except Exception as error:  # noqa: BLE001 - reported once per requested row
        return iter((None, error) for _ in row_list)
    context = dict(context)
    context["settings"] = settings
    return _iter_batch_rows(context, model, source, row_list)

def predict_detection_batch(
    model,
    source,
    rows: Sequence[DetectionRow],
    *,
    settings: Mapping[str, Any],
) -> tuple[tuple[DetectionPrediction | None, Exception | None], ...]:
    """Collect ordered batch predictions; runtime uses the streaming iterator.

    This convenience wrapper materializes all results for callers that need a
    tuple; memory-bounded callers must consume ``iter_predict_detection_batch``
    directly.
    """
    return tuple(iter_predict_detection_batch(
        model, source, rows, settings=settings,
    ))
