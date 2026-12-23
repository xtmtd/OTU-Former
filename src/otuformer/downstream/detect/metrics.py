"""Official COCO bbox metrics and project diagnostic operating-point metrics."""

from __future__ import annotations

import contextlib
import io
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .records import CategoryMap, DetectionPrediction, DetectionSelection

__all__ = ["compute_detection_metrics", "validate_settings"]

_OFFICIAL_KEYS = (
    "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
    "AR_1", "AR_10", "AR_100", "AR_small", "AR_medium", "AR_large",
)


def _finite(value: float) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def validate_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(settings, Mapping):
        raise ValueError("evaluation settings must be a mapping")
    score_threshold = float(settings.get("score_threshold", 0.5))
    iou_threshold = float(settings.get("iou_threshold", 0.5))
    if not math.isfinite(score_threshold) or not 0.0 <= score_threshold <= 1.0:
        raise ValueError("score_threshold must be finite in [0,1]")
    if not math.isfinite(iou_threshold) or not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be finite in [0,1]")
    max_dets = settings.get("max_dets", (1, 10, 100))
    if not isinstance(max_dets, (list, tuple)) or len(max_dets) != 3:
        raise ValueError("official max_dets must contain three ascending positive integers")
    values = []
    for value in max_dets:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("official max_dets must be positive integers")
        values.append(int(value))
    if not (values[0] < values[1] < values[2]):
        raise ValueError("official max_dets must be strictly ascending")
    cap = settings.get("prediction_cap", settings.get("max_detections"))
    if cap is not None:
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
            raise ValueError("prediction_cap must be a non-negative integer")
        if values[-1] > cap:
            raise ValueError("final official maxDets exceeds prediction cap")
    diagnostic_max = settings.get("diagnostic_max_detections", 100)
    if isinstance(diagnostic_max, bool) or not isinstance(diagnostic_max, int) or diagnostic_max < 0:
        raise ValueError("diagnostic_max_detections must be a non-negative integer")
    floor = float(settings.get("persistence_floor", settings.get("min_score", 0.0)))
    if not math.isfinite(floor) or not 0.0 <= floor <= 1.0:
        raise ValueError("persistence_floor must be finite in [0,1]")
    pr_iou = float(settings.get("pr_iou", 0.5))
    if not math.isfinite(pr_iou) or not 0.0 <= pr_iou <= 1.0:
        raise ValueError("pr_iou must be finite in [0,1]")
    return {
        "score_threshold": score_threshold,
        "iou_threshold": iou_threshold,
        "max_dets": tuple(values),
        "diagnostic_max_detections": int(diagnostic_max),
        "persistence_floor": floor,
        "prediction_cap": None if cap is None else int(cap),
        "pr_iou": pr_iou,
        "official_nonstandard_max_dets": tuple(values) != (1, 10, 100),
    }


def _annotation_ignored(annotation: Mapping[str, Any]) -> bool:
    marker = annotation.get("ignore", False)
    if isinstance(marker, bool):
        ignored = marker
    elif isinstance(marker, int) and marker in (0, 1):
        ignored = bool(marker)
    else:
        raise ValueError("annotation ignore must be Boolean or 0/1")
    crowd = annotation.get("iscrowd", 0)
    if crowd not in (0, 1) or isinstance(crowd, bool):
        raise ValueError("annotation iscrowd must be 0/1")
    return ignored or crowd == 1


def _declared_bbox(annotation: Mapping[str, Any]) -> tuple[float, float, float, float]:
    bbox = annotation.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("annotation bbox must have four values")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in bbox):
        raise ValueError("annotation bbox must be finite numbers")
    x, y, width, height = (float(v) for v in bbox)
    if width <= 0 or height <= 0:
        raise ValueError("annotation bbox must have positive extent")
    return x, y, width, height


def _truth_boxes(selection: DetectionSelection):
    """Return positive source GT and ignore rectangles in source coordinates."""
    selected = set(selection.categories.source_ids)
    positives = []
    ignores = []
    for row_index, row in enumerate(selection.rows):
        image_positives = []
        image_ignores = []
        for annotation in row.annotations:
            category_id = annotation.get("category_id")
            if isinstance(category_id, bool) or not isinstance(category_id, int):
                raise ValueError("annotation category_id must be an integer")
            ignored = _annotation_ignored(annotation)
            bbox = _declared_bbox(annotation)
            if ignored:
                x, y, w, h = bbox
                image_ignores.append((x, y, x + w, y + h))
                if category_id in selected:
                    continue
                continue
            if category_id not in selected:
                continue
            annotation_id = annotation.get("id")
            if not isinstance(annotation_id, int) or isinstance(annotation_id, bool):
                annotation_id = len(image_positives) + 1
            image_positives.append({
                "image_key": row.image_key,
                "image_index": row_index,
                "category_id": category_id,
                "class_index": selection.categories.source_ids.index(category_id),
                "bbox": bbox,
                "annotation_id": annotation_id,
            })
        positives.append(image_positives)
        ignores.append(image_ignores)
    return positives, ignores


def _xyxy_iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, aw, ah = (float(v) for v in a)
    bx1, by1, bw, bh = (float(v) for v in b)
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = max(aw, 0.0) * max(ah, 0.0) + max(bw, 0.0) * max(bh, 0.0) - inter
    return inter / union if union > 0 else 0.0


def _overlap_pred_area_ratio(box: Sequence[float], ignore_xyxy: Sequence[float]) -> float:
    x, y, w, h = (float(v) for v in box)
    if w <= 0 or h <= 0:
        return 0.0
    ix1, iy1, ix2, iy2 = (float(v) for v in ignore_xyxy)
    iw = max(0.0, min(x + w, ix2) - max(x, ix1))
    ih = max(0.0, min(y + h, iy2) - max(y, iy1))
    return (iw * ih) / (w * h)


def _diagnostic_match(
    predictions: tuple[DetectionPrediction, ...],
    truth: DetectionSelection,
    positives,
    ignores,
    *,
    settings: Mapping[str, Any],
    score_threshold: float,
) -> dict[str, Any]:
    classes = truth.categories.class_count
    background = classes
    matrix = np.zeros((classes + 1, classes + 1), dtype=np.int64)
    per_image = []
    errors = []
    for row_index, row in enumerate(truth.rows):
        prediction = next((item for item in predictions if item.image_key == row.image_key), None)
        selected_indices = []
        if prediction is not None:
            for index in range(int(prediction.scores.shape[0])):
                if float(prediction.scores[index]) >= score_threshold:
                    if len(selected_indices) >= settings["diagnostic_max_detections"]:
                        break
                    selected_indices.append(index)
        image_matrix = np.zeros((classes + 1, classes + 1), dtype=np.int64)
        gt_list = list(positives[row_index])
        used_gt = set()
        matched_pairs = []
        for det_position, det_index in enumerate(selected_indices, start=1):
            box = prediction.boxes_xywh[det_index]
            class_index = int(prediction.class_indices[det_index])
            score = float(prediction.scores[det_index])
            best_gt = None
            best_iou = -1.0
            for gt_index, gt in enumerate(gt_list):
                if gt_index in used_gt:
                    continue
                iou = _xyxy_iou_xywh(box, gt["bbox"])
                if iou > best_iou or (
                    iou == best_iou and best_gt is not None
                    and gt["annotation_id"] < best_gt[1]["annotation_id"]
                ):
                    best_iou = iou
                    best_gt = (gt_index, gt)
            detection_id = int(det_index) + 1
            if best_gt is not None and best_iou >= settings["iou_threshold"]:
                gt_index, gt = best_gt
                used_gt.add(gt_index)
                matched_pairs.append((det_index, gt))
                true_class = gt["class_index"]
                if true_class == class_index:
                    image_matrix[true_class, class_index] += 1
                else:
                    image_matrix[true_class, class_index] += 1
                    errors.append({
                        "image_key": row.image_key, "error": "wrong_class",
                        "annotation_id": gt["annotation_id"], "detection_id": detection_id,
                        "true_category_id": int(truth.categories.source_ids[true_class]),
                        "predicted_category_id": int(truth.categories.source_ids[class_index]),
                        "score": score, "iou": best_iou,
                    })
                continue
            suppressed = any(
                _overlap_pred_area_ratio(box, ignore_rect) > 0.5
                for ignore_rect in ignores[row_index]
            )
            if suppressed:
                continue
            image_matrix[background, class_index] += 1
            errors.append({
                "image_key": row.image_key, "error": "unmatched_prediction",
                "annotation_id": "", "detection_id": detection_id,
                "true_category_id": "", "predicted_category_id": int(truth.categories.source_ids[class_index]),
                "score": score, "iou": "",
            })
        # Matched detections overlapping ignore stay positive; ignored rows only
        # suppress unmatched predictions.
        unmatched_gt = [
            gt for index, gt in enumerate(gt_list) if index not in used_gt
        ]
        for gt in unmatched_gt:
            true_class = gt["class_index"]
            image_matrix[true_class, background] += 1
            errors.append({
                "image_key": row.image_key, "error": "unmatched_truth",
                "annotation_id": gt["annotation_id"], "detection_id": "",
                "true_category_id": int(truth.categories.source_ids[true_class]),
                "predicted_category_id": "", "score": "", "iou": "",
            })
        matrix += image_matrix
        truth_count = len(gt_list)
        prediction_count = len(selected_indices)
        true_row = image_matrix[:classes, :]
        pred_col = image_matrix[:, :classes]
        tp = int(np.trace(image_matrix[:classes, :classes]))
        fp = int(pred_col.sum() - tp)
        fn = int(true_row.sum() - tp)
        per_image.append({
            "image_key": row.image_key,
            "status": "success",
            "truth_count": truth_count,
            "prediction_count": prediction_count,
            "tp": tp, "fp": fp, "fn": fn,
            "count_error": prediction_count - truth_count,
            "absolute_count_error": abs(prediction_count - truth_count),
            "squared_count_error": (prediction_count - truth_count) ** 2,
            "exact_count": int(prediction_count == truth_count),
            "empty_false_positives": int(fp if truth_count == 0 else 0),
        })
    return {"matrix": matrix, "per_image": per_image, "errors": errors}


def _official_metrics(
    predictions: tuple[DetectionPrediction, ...],
    truth: DetectionSelection,
    positives,
    ignores,
    settings: Mapping[str, Any],
):
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as error:
        raise ValueError(
            "official COCO bbox metrics require the declared annotations extra (pycocotools)"
        ) from error

    categories = truth.categories
    cat_ids = list(categories.source_ids)
    images = []
    annotations = []
    annotation_id = 1
    image_position = {}
    for row_index, row in enumerate(truth.rows, start=1):
        image_position[row.image_key] = row_index
        images.append({
            "id": row_index, "file_name": row.image_ref,
            "width": int(row.width), "height": int(row.height),
        })
        # Positive eligible truth.
        for gt in positives[row_index - 1]:
            x, y, w, h = gt["bbox"]
            annotations.append({
                "id": annotation_id, "image_id": row_index,
                "category_id": int(gt["category_id"]),
                "bbox": [x, y, w, h], "area": float(w * h),
                "iscrowd": 0,
            })
            annotation_id += 1
        # Crowd/ignore truth suppresses unmatched detections per category.
        for annotation in row.annotations:
            ignored = _annotation_ignored(annotation)
            if not ignored:
                continue
            x, y, w, h = _declared_bbox(annotation)
            annotation_cat = annotation.get("category_id")
            cats_to_emit = [annotation_cat] if annotation_cat in cat_ids else cat_ids
            for cat in cats_to_emit:
                annotations.append({
                    "id": annotation_id, "image_id": row_index,
                    "category_id": int(cat),
                    "bbox": [x, y, w, h], "area": float(w * h),
                    "iscrowd": 1,
                })
                annotation_id += 1
    gt_dataset = {
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": int(cat), "name": categories.names[index]}
            for index, cat in enumerate(categories.source_ids)
        ],
    }
    results = []
    valid_keys = set(image_position)
    for prediction in predictions:
        image_id = image_position[prediction.image_key]
        for index in range(int(prediction.scores.shape[0])):
            class_index = int(prediction.class_indices[index])
            results.append({
                "image_id": image_id,
                "category_id": int(categories.source_ids[class_index]),
                "bbox": [float(v) for v in prediction.boxes_xywh[index]],
                "score": float(prediction.scores[index]),
            })
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt_dataset
        coco_gt.createIndex()
        coco_dt = COCO()
        dt_annotations = [
            {
                "id": index, **result,
                "area": float(result["bbox"][2] * result["bbox"][3]),
                "iscrowd": 0,
            }
            for index, result in enumerate(results, start=1)
        ]
        coco_dt.dataset = {
            "images": images,
            "annotations": dt_annotations,
            "categories": gt_dataset["categories"],
        }
        coco_dt.createIndex()
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.params.maxDets = list(settings["max_dets"])
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
    stats = coco_eval.stats
    params = coco_eval.params
    iou_thrs = list(params.iouThrs)
    max_dets = list(params.maxDets)
    precision = coco_eval.eval["precision"]
    recall = coco_eval.eval["recall"]
    if tuple(max_dets) == (1, 10, 100):
        summary = {}
        for key, value in zip(_OFFICIAL_KEYS, stats):
            number = float(value)
            summary[key] = number if number >= 0 else None
    else:
        area_labels = list(params.areaRngLbl)

        def _mean_precision(area: str, max_index: int, iou: float | None = None):
            area_index = area_labels.index(area)
            if iou is None:
                values = precision[:, :, :, area_index, max_index]
            else:
                matches = np.where(np.isclose(iou_thrs, iou))[0]
                if matches.size == 0:
                    return None
                iou_index = int(matches[0])
                values = precision[iou_index : iou_index + 1, :, :, area_index, max_index]
            valid = values[values > -1]
            return float(valid.mean()) if valid.size else None

        def _mean_recall(area: str, max_index: int):
            area_index = area_labels.index(area)
            values = recall[:, :, area_index, max_index]
            valid = values[values > -1]
            return float(valid.mean()) if valid.size else None

        final_index = len(max_dets) - 1
        summary = {
            "AP": _mean_precision("all", final_index),
            "AP50": _mean_precision("all", final_index, 0.5),
            "AP75": _mean_precision("all", final_index, 0.75),
            "AP_small": _mean_precision("small", final_index),
            "AP_medium": _mean_precision("medium", final_index),
            "AP_large": _mean_precision("large", final_index),
        }
        for index, limit in enumerate(max_dets):
            summary[f"AR_{limit}"] = _mean_recall("all", index)
        summary["AR_small"] = _mean_recall("small", final_index)
        summary["AR_medium"] = _mean_recall("medium", final_index)
        summary["AR_large"] = _mean_recall("large", final_index)
    per_class = []
    for class_index, source_id in enumerate(cat_ids):
        if source_id not in list(params.catIds):
            k_index = None
        else:
            k_index = list(params.catIds).index(source_id)
        truth_count = sum(
            1 for image_gt in positives for gt in image_gt
            if gt["category_id"] == source_id
        )
        ap = ap50 = ap75 = None
        if k_index is not None:
            values = precision[:, :, k_index, 0, -1]
            valid = values[values > -1]
            if valid.size:
                ap = float(valid.mean())
            for target, store in ((0.5, "ap50"), (0.75, "ap75")):
                if target in iou_thrs:
                    ti = iou_thrs.index(target)
                    vals = precision[ti, :, k_index, 0, -1]
                    vals = vals[vals > -1]
                    if vals.size:
                        if store == "ap50":
                            ap50 = float(vals.mean())
                        else:
                            ap75 = float(vals.mean())
        per_class.append({
            "category_id": int(source_id), "category": categories.names[class_index],
            "truth_count": int(truth_count),
            "ap": ap, "ap50": ap50, "ap75": ap75,
        })
    # PR envelope at declared IoU on fixed recall grid.
    pr_rows = []
    if iou_thrs:
        closest = min(range(len(iou_thrs)), key=lambda i: abs(float(iou_thrs[i]) - settings["pr_iou"]))
        max_index = len(max_dets) - 1
        available_classes = []
        for class_index, source_id in enumerate(cat_ids):
            if source_id not in list(params.catIds):
                continue
            k_index = list(params.catIds).index(source_id)
            p_values = precision[closest, :, k_index, 0, max_index]
            valid_indices = np.where(p_values > -1)[0]
            if valid_indices.size == 0:
                continue
            available_classes.append((source_id, k_index))
            for recall_index in valid_indices:
                pr_rows.append({
                    "category_id": int(source_id), "category": categories.names[class_index],
                    "iou": float(iou_thrs[closest]), "area": "all",
                    "max_detections": int(max_dets[max_index]),
                    "recall": float(params.recThrs[recall_index]),
                    "precision": float(p_values[recall_index]),
                })
        if available_classes:
            for recall_index, recall_value in enumerate(params.recThrs):
                values = []
                for _, k_index in available_classes:
                    p_value = precision[closest, recall_index, k_index, 0, max_index]
                    if p_value > -1:
                        values.append(float(p_value))
                if values:
                    pr_rows.append({
                        "category_id": "", "category": "macro",
                        "iou": float(iou_thrs[closest]), "area": "all",
                        "max_detections": int(max_dets[max_index]),
                        "recall": float(recall_value),
                        "precision": float(np.mean(values)),
                    })
    ap_by_iou = []
    for ti, iou_value in enumerate(iou_thrs):
        values = precision[ti, :, :, 0, -1]
        valid = values[values > -1]
        ap_by_iou.append({"iou": float(iou_value), "ap": float(valid.mean()) if valid.size else None})
    return summary, per_class, pr_rows, ap_by_iou


def compute_detection_metrics(
    predictions: tuple[DetectionPrediction, ...],
    truth: DetectionSelection,
    *,
    settings: Mapping[str, object],
) -> dict[str, Any]:
    if not isinstance(truth, DetectionSelection):
        raise ValueError("truth must be DetectionSelection")
    predictions = tuple(predictions)
    resolved = validate_settings(settings)
    truth_keys = [row.image_key for row in truth.rows]
    if len(set(truth_keys)) != len(truth_keys):
        raise ValueError("truth rows repeat image_key")
    pred_keys = [item.image_key for item in predictions]
    if len(set(pred_keys)) != len(pred_keys):
        raise ValueError("predictions repeat image_key")
    foreign = sorted(set(pred_keys) - set(truth_keys))
    if foreign:
        raise ValueError(f"prediction keys are outside truth: {foreign}")
    requested_keys = settings.get("requested_keys", truth_keys)
    if not isinstance(requested_keys, (list, tuple)):
        raise ValueError("requested_keys must be a sequence")
    requested_tuple = tuple(requested_keys)
    if requested_tuple != tuple(truth_keys):
        raise ValueError(
            "requested_keys must equal the ordered truth image keys; "
            "select matching truth explicitly for a subset"
        )
    missing = [key for key in requested_tuple if key not in pred_keys]
    if missing:
        raise ValueError(f"missing requested image(s): {missing}")
    for prediction in predictions:
        if prediction.image_key not in truth_keys:
            raise ValueError("prediction image is not in truth")
        if not np.isfinite(prediction.scores).all() or not np.isfinite(prediction.boxes_xywh).all():
            raise ValueError("prediction values must be finite")
        if (prediction.boxes_xywh[:, 2:] <= 0).any():
            raise ValueError("prediction boxes must have positive extent")
    positives, ignores = _truth_boxes(truth)
    summary, per_class, pr_rows, ap_by_iou = _official_metrics(
        predictions, truth, positives, ignores, resolved
    )
    diagnostic = _diagnostic_match(
        predictions, truth, positives, ignores,
        settings=resolved, score_threshold=resolved["score_threshold"],
    )
    matrix = diagnostic["matrix"]
    classes = truth.categories.class_count
    background = classes
    per_image = diagnostic["per_image"]
    # Compose per-class diagnostic columns into official per-class rows.
    for row, class_index in zip(per_class, range(classes)):
        tp = int(matrix[class_index, class_index])
        fp = int(matrix[:, class_index].sum() - tp)
        fn = int(matrix[class_index, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        recall = tp / (tp + fn) if (tp + fn) > 0 else None
        f1 = (
            0.0 if precision == 0.0 and recall == 0.0
            else 2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall > 0
            else None
        )
        prediction_count = sum(
            1 for item in predictions for idx in range(int(item.scores.shape[0]))
            if int(item.class_indices[idx]) == class_index
            and float(item.scores[idx]) >= resolved["score_threshold"]
        )
        row.update({
            "prediction_count": int(prediction_count),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
        })
    # Threshold sweep.
    threshold_rows = []
    for step in range(101):
        threshold = step / 100.0
        available = threshold >= resolved["persistence_floor"]
        if available:
            sweep = _diagnostic_match(
                predictions, truth, positives, ignores,
                settings=resolved, score_threshold=threshold,
            )["matrix"]
            true_row = sweep[:classes, :]
            pred_col = sweep[:, :classes]
            tp = int(np.trace(sweep[:classes, :classes]))
            fp = int(pred_col.sum() - tp)
            fn = int(true_row.sum() - tp)
            precision = tp / (tp + fp) if (tp + fp) > 0 else None
            recall = tp / (tp + fn) if (tp + fn) > 0 else None
            f1 = (
                0.0 if precision == 0.0 and recall == 0.0
                else 2 * precision * recall / (precision + recall)
                if precision is not None and recall is not None and precision + recall > 0
                else None
            )
            threshold_rows.append({
                "score_threshold": threshold, "iou_threshold": resolved["iou_threshold"],
                "max_detections": resolved["diagnostic_max_detections"],
                "tp": tp, "fp": fp, "fn": fn,
                "precision": precision, "recall": recall, "f1": f1,
                "available": True,
            })
        else:
            threshold_rows.append({
                "score_threshold": threshold, "iou_threshold": resolved["iou_threshold"],
                "max_detections": resolved["diagnostic_max_detections"],
                "tp": None, "fp": None, "fn": None,
                "precision": None, "recall": None, "f1": None,
                "available": False,
            })
    confusion = matrix.tolist()
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = [
        [float(value / int(total[0])) if int(total[0]) else 0.0 for value in row]
        for row, total in zip(matrix, row_sums)
    ]
    labels = list(truth.categories.names) + ["background"]
    counts_by_image = {item["image_key"]: item for item in per_image}
    total_tp = int(np.trace(matrix[:classes, :classes]))
    total_fp = int(matrix[:, :classes].sum() - total_tp)
    total_fn = int(matrix[:classes, :].sum() - total_tp)
    micro_precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else None
    micro_recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else None
    micro_f1 = (
        0.0 if micro_precision == 0.0 and micro_recall == 0.0
        else 2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision is not None and micro_recall is not None
        and micro_precision + micro_recall > 0 else None
    )
    unavailable = {}
    for key, value in summary.items():
        if value is None:
            unavailable[f"official.{key}"] = "no eligible truth for this metric group"
    for row in per_class:
        for key in ("ap", "ap50", "ap75"):
            if row[key] is None:
                unavailable[f"per_class.{row['category_id']}.{key}"] = "no eligible truth for class"
    coverage = {
        "requested": len(requested_keys),
        "success": len(predictions),
        "empty": sum(1 for item in predictions if item.scores.shape[0] == 0),
        "failed": 0,
    }
    result = {
        "status": "complete",
        "settings": {
            **resolved,
            "official_area": "bbox",
            "official_iou": "0.50:0.95:0.05",
            "official_matching": "category-aware COCO bbox",
            "diagnostic_matching": "class-agnostic greedy score-order maximum IoU",
            "no_threshold_selection_claim": True,
        },
        "coverage": coverage,
        "category_mapping": truth.categories.to_json(),
        "input_identity": settings.get("input_identity", {}),
        "official": summary,
        "summary": summary,
        "per_class": per_class,
        "per_image": per_image,
        "pr_curve": pr_rows,
        "ap_by_iou": ap_by_iou,
        "threshold_metrics": threshold_rows,
        "errors": diagnostic["errors"],
        "confusion": {"labels": labels, "matrix": confusion},
        "confusion_normalized": {"labels": labels, "matrix": normalized},
        "operating": {
            "tp": total_tp, "fp": total_fp, "fn": total_fn,
            "precision": micro_precision, "recall": micro_recall, "f1": micro_f1,
        },
        "counts": {
            "truth": int(matrix[:classes, :].sum()),
            "predictions": int(sum(item["prediction_count"] for item in per_image)),
            "count_mae": float(np.mean([item["absolute_count_error"] for item in per_image])) if per_image else None,
            "count_rmse": float(np.sqrt(np.mean([item["squared_count_error"] for item in per_image]))) if per_image else None,
            "count_bias": float(np.mean([item["count_error"] for item in per_image])) if per_image else None,
            "exact_count_accuracy": float(np.mean([item["exact_count"] for item in per_image])) if per_image else None,
            "empty_false_positives": int(sum(item["empty_false_positives"] for item in per_image)),
        },
        "unavailable": unavailable,
    }
    return result
