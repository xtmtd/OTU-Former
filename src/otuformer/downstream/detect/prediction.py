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
    "merge_detection_scales",
    "preflight_tta_scales",
    "predict_detection",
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
    view_w, view_h = (int(v) for v in trace.view_wh)
    scale = torch.tensor(
        [float(view_w), float(view_h), float(view_w), float(view_h)],
        device=boxes.device,
        dtype=boxes.dtype,
    )
    view_boxes = boxes * scale
    eligible = active.clone()
    eligible &= torch.isfinite(logits).all(dim=-1)
    eligible &= torch.isfinite(view_boxes).all(dim=-1)
    if queries:
        cx, cy, width, height = view_boxes.unbind(dim=-1)
        eligible &= (width > 0) & (height > 0)
        # View-geometry eligibility: finite centre inside inverse-mapped source D.
        valid_centres = []
        for index in range(queries):
            if not bool(eligible[index]):
                valid_centres.append(False)
                continue
            mapped = map_points(
                trace,
                np.array([[float(cx[index]), float(cy[index])]], dtype=np.float64),
                inverse=True,
            )
            source_w, source_h = trace.source_wh
            valid_centres.append(
                bool(mapped[0, 0] >= -1e-7 and mapped[0, 0] <= source_w + 1e-7
                     and mapped[0, 1] >= -1e-7 and mapped[0, 1] <= source_h + 1e-7)
            )
        eligible &= torch.tensor(valid_centres, dtype=torch.bool, device=boxes.device)
    scores = torch.sigmoid(logits).detach().cpu()
    boxes_cpu = view_boxes.detach().cpu()
    # Flat query-major, class-minor candidate ordering, stable descending score.
    candidates = []
    for query_index in range(queries):
        if not bool(eligible[query_index]):
            continue
        for class_index in range(classes):
            score = float(scores[query_index, class_index])
            candidates.append(
                (-score, query_index, class_index, score, boxes_cpu[query_index].tolist())
            )
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    if max_detections is not None:
        candidates = candidates[: int(max_detections)]
    kept_boxes, kept_scores, kept_classes, kept_orders, kept_clipped = [], [], [], [], []
    for _, query_index, class_index, score, box in candidates:
        mapped = map_detection_box_to_source(box, trace)
        if mapped is None:
            continue
        source_xywh, clipped = mapped
        if not (float(score) >= min_score):
            continue
        if allowed_categories is not None and class_index not in allowed_categories:
            continue
        x, y, width, height = source_xywh
        if not (
            all(math.isfinite(value) for value in (x, y, width, height))
            and width > 0
            and height > 0
        ):
            continue
        kept_boxes.append([float(x), float(y), float(width), float(height)])
        kept_scores.append(float(score))
        kept_classes.append(int(class_index))
        kept_orders.append((int(scale_index), int(query_index), int(class_index)))
        kept_clipped.append(bool(clipped))
    return DetectionPrediction(
        image_key=row.image_key,
        boxes_xywh=np.asarray(kept_boxes, dtype=np.float32).reshape(-1, 4),
        scores=np.asarray(kept_scores, dtype=np.float32),
        class_indices=np.asarray(kept_classes, dtype=np.int64),
        order=tuple(kept_orders),
        clipped=np.asarray(kept_clipped, dtype=bool),
    )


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
    candidates = []
    classes_seen = set()
    for prediction in predictions:
        for index in range(int(prediction.scores.shape[0])):
            box = np.asarray(prediction.boxes_xywh[index], dtype=np.float64)
            score = float(prediction.scores[index])
            class_index = int(prediction.class_indices[index])
            if not (
                math.isfinite(score)
                and np.isfinite(box).all()
                and box[2] > 0
                and box[3] > 0
            ):
                raise ValueError("TTA candidates must be finite with positive boxes")
            order = prediction.order[index]
            if len(order) != 3:
                raise ValueError("candidate order must be [scale,query,class]")
            classes_seen.add(class_index)
            candidates.append(
                (
                    -score, int(order[0]), int(order[1]), int(order[2]),
                    score, class_index, box, bool(prediction.clipped[index]), order,
                )
            )
    if not candidates:
        return DetectionPrediction(
            image_key=image_key,
            boxes_xywh=np.zeros((0, 4), dtype=np.float32),
            scores=np.zeros(0, dtype=np.float32),
            class_indices=np.zeros(0, dtype=np.int64),
            order=(),
            clipped=np.zeros(0, dtype=bool),
        )
    max_class = max(classes_seen) + 1
    allowed = _validate_category_indices(category_indices, max_class)
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    kept = []
    kept_boxes = []
    kept_classes = []
    for candidate in candidates:
        _, _, _, _, score, class_index, box, clipped, order = candidate
        same_class = np.asarray(
            [k[5] == class_index for k in kept], dtype=bool
        )
        if kept:
            boxes = np.asarray([k[6] for k in kept], dtype=np.float64)
            ious = _xywh_iou(box, boxes)
            if bool((same_class & (ious > nms_iou)).any()):
                continue
        kept.append(candidate)
        kept_boxes.append(box)
    kept = kept[:max_detections]
    retained = [
        item for item in kept
        if allowed is None or item[5] in allowed
    ]
    return DetectionPrediction(
        image_key=image_key,
        boxes_xywh=np.asarray([item[6] for item in retained], dtype=np.float32).reshape(-1, 4),
        scores=np.asarray([item[4] for item in retained], dtype=np.float32),
        class_indices=np.asarray([item[5] for item in retained], dtype=np.int64),
        order=tuple(item[8] for item in retained),
        clipped=np.asarray([item[7] for item in retained], dtype=bool),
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


def predict_detection(
    model,
    source,
    row: DetectionRow,
    *,
    settings: Mapping[str, Any],
) -> DetectionPrediction:
    """Run single-view or serial multi-scale detection inference."""
    from .features import prepare_detection_features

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
    parameter = next(model.parameters(), None)
    model_device = parameter.device if parameter is not None else None
    if not extra["scales"]:
        levels = prepare_detection_features(
            source, (row,), recipe=fusion_recipe, plan=level_plan,
            requires_grad=False, fusion=settings.get("fusion"),
            num_workers=num_workers, device=model_device,
        )
        with torch.no_grad():
            output = model(DetectionBatch(rows=(row,), levels=(levels[0],), targets=None))
        return decode_detections(
            output.one_to_one[-1], row, levels[0][0].trace,
            min_score=min_score, max_detections=max_detections,
            scale_index=0, category_indices=category_indices,
        )
    if isinstance(max_detections, bool) or not isinstance(max_detections, int):
        raise ValueError("TTA prediction needs an integer max_detections")
    sources_setting = settings.get("scale_sources")
    if sources_setting is None:
        raise ValueError("TTA extra scales require serial per-scale scale_sources")
    scale_sources = []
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
    predictions = []
    all_sources = [source, *scale_sources]
    all_scales = [{"view_hw": [base_wh[1], base_wh[0]]}, *extra["scales"]]
    for scale_index, (scale_source, scale) in enumerate(zip(all_sources, all_scales)):
        levels = prepare_detection_features(
            scale_source, (row,), recipe=fusion_recipe, plan=level_plan,
            requires_grad=False, fusion=settings.get("fusion"),
            num_workers=num_workers, device=model_device,
        )
        trace = levels[0][0].trace
        expected = (int(scale["view_hw"][1]), int(scale["view_hw"][0]))
        if tuple(int(v) for v in trace.view_wh) != expected:
            raise ValueError("TTA source view size differs from its preflight scale")
        with torch.no_grad():
            output = model(DetectionBatch(rows=(row,), levels=(levels[0],), targets=None))
        predictions.append(
            decode_detections(
                output.one_to_one[-1], row, trace,
                min_score=min_score, max_detections=None,
                scale_index=scale_index, category_indices=None,
            )
        )
    return merge_detection_scales(
        tuple(predictions), nms_iou=nms_iou, max_detections=max_detections,
        category_indices=category_indices,
    )
