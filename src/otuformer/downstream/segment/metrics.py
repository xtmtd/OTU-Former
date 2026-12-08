"""Pure pixel confusion and split-level summaries for segmentation.

The split-level interpretation is fixed: valid pixel confusion is accumulated
across the whole split *then* per-class IoU/Dice/precision/recall are computed.
The headline foreground means are equal-class means over foreground classes with
a defined metric, never batch/image means and never pooled foreground+background.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

__all__ = [
    "DENSE_CLASS_LIMIT",
    "DENSE_BYTES_BUDGET",
    "band_width",
    "boundary_band",
    "boundary_surface",
    "hd95",
    "pixel_confusion",
    "preflight_dense_metrics",
    "summarize_confusion",
]

#: plan-proposal v1 dense-report limit: total classes including background.
DENSE_CLASS_LIMIT = 1024
#: Concurrent dense arrays (counts, normalized copy, plotting copy) in bytes.
DENSE_BYTES_BUDGET = 128 * 1024 * 1024
_BYTES_PER_CLASS_CELL = 8 + 8 + 8


def preflight_dense_metrics(class_count: int) -> None:
    """Refuse a dense classification report that cannot be allocated anyway.

    Called only for training/selection/evaluation paths, never for semantic
    prediction or lossless artifact encoding: an id-65535 PNG round trip must not
    need a confusion matrix.
    """
    if isinstance(class_count, bool) or not isinstance(class_count, int):
        raise ValueError(f"class_count must be an integer, got {class_count!r}")
    if class_count < 1:
        raise ValueError(f"class_count must be positive, got {class_count}")
    estimated = class_count * class_count * _BYTES_PER_CLASS_CELL
    if class_count > DENSE_CLASS_LIMIT or estimated > DENSE_BYTES_BUDGET:
        raise ValueError(
            f"dense segmentation metrics refused: {class_count} total classes need "
            f"about {estimated} bytes of working arrays, over the v1 limit of "
            f"{DENSE_CLASS_LIMIT} classes and {DENSE_BYTES_BUDGET} bytes; select "
            "fewer classes instead of filtering the published schema"
        )


def _label_array(name: str, values: Any, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(values)
    if array.shape != shape:
        raise ValueError(f"{name} shape {array.shape} does not match {shape}")
    if array.dtype.kind not in ("u", "i"):
        raise ValueError(f"{name} must hold integer ids, got dtype {array.dtype}")
    return array


def pixel_confusion(
    truth: np.ndarray,
    predicted: np.ndarray,
    eligible: np.ndarray,
    *,
    class_count: int,
) -> np.ndarray:
    """Truth-row/prediction-column int64 counts over eligible pixels."""
    preflight_dense_metrics(class_count)
    truth_array = _label_array("truth", truth, np.asarray(truth).shape)
    predicted_array = _label_array("predicted", predicted, truth_array.shape)
    eligible_array = np.asarray(eligible)
    if eligible_array.shape != truth_array.shape:
        raise ValueError("eligibility must match the label shape")
    if eligible_array.dtype is not np.dtype(bool):
        raise ValueError("eligibility must be Boolean")
    # Cast before any arithmetic: a uint8 pair multiplied in place would wrap
    # (16*16 -> 0) and silently land in a different confusion cell.
    truth_values = truth_array.astype(np.int64, copy=False)
    predicted_values = predicted_array.astype(np.int64, copy=False)
    selected = eligible_array.reshape(-1)
    truth_flat = truth_values.reshape(-1)[selected]
    predicted_flat = predicted_values.reshape(-1)[selected]
    if truth_flat.size:
        if truth_flat.min() < 0 or truth_flat.max() >= class_count:
            raise ValueError(
                f"truth ids must be in [0,{class_count}), got "
                f"[{truth_flat.min()},{truth_flat.max()}]"
            )
        if predicted_flat.min() < 0 or predicted_flat.max() >= class_count:
            raise ValueError(
                f"predicted ids must be in [0,{class_count}), got "
                f"[{predicted_flat.min()},{predicted_flat.max()}]"
            )
    index = truth_flat * class_count + predicted_flat
    counts = np.bincount(index, minlength=class_count * class_count)
    return counts.astype(np.int64).reshape(class_count, class_count)


def _ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def band_width(width: int, height: int) -> int:
    """Boundary IoU band: 2% of the image diagonal, at least one pixel."""
    import math

    return max(1, int(round(0.02 * math.hypot(float(width), float(height)))))


def boundary_band(mask: np.ndarray, width: int) -> np.ndarray:
    """Inner boundary band: the mask minus its erosion (Cheng et al. Boundary IoU)."""
    from scipy.ndimage import binary_erosion

    mask = np.asarray(mask)
    if not bool(mask.any()):
        return np.zeros_like(mask, dtype=bool)
    return mask & ~binary_erosion(mask, iterations=int(width), border_value=0)


def _surface_distance(mask: np.ndarray) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt

    return distance_transform_edt(~mask)


def hd95(truth_band: np.ndarray, predicted_band: np.ndarray) -> float | None:
    """Symmetric 95th-percentile surface distance in pixels; None if undefined."""
    if not bool(truth_band.any()) or not bool(predicted_band.any()):
        return None
    directed = []
    for source, target in ((truth_band, predicted_band), (predicted_band, truth_band)):
        directed.append(float(np.percentile(_surface_distance(target)[source], 95)))
    return float(max(directed))


def boundary_surface(
    truth: np.ndarray,
    predicted: np.ndarray,
    eligible: np.ndarray,
    *,
    class_count: int,
    band_px: int,
    include_hd95: bool = True,
) -> dict[int, dict[str, Any]]:
    """Per-class Boundary IoU counts and HD95 for one image, on eligible pixels."""
    truth = np.asarray(truth)
    predicted = np.asarray(predicted)
    eligible = np.asarray(eligible)
    stats: dict[int, dict[str, Any]] = {}
    for class_id in range(1, class_count):
        truth_band = boundary_band(eligible & (truth == class_id), band_px)
        predicted_band = boundary_band(eligible & (predicted == class_id), band_px)
        stats[class_id] = {
            "band_px": int(band_px),
            "intersection": int((truth_band & predicted_band).sum()),
            "union": int((truth_band | predicted_band).sum()),
            "hd95_px": hd95(truth_band, predicted_band) if include_hd95 else None,
        }
    return stats


def summarize_confusion(
    counts: np.ndarray, *, foreground_ids: tuple[int, ...] | None = None,
) -> Mapping[str, Any]:
    """Per-class supports/IoU/Dice/precision/recall and foreground means."""
    matrix = np.asarray(counts)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"confusion must be square, got {matrix.shape}")
    if matrix.dtype.kind not in ("u", "i"):
        raise ValueError("confusion counts must be integers")
    class_count = int(matrix.shape[0])
    if class_count < 1:
        raise ValueError("confusion must hold at least one class")
    total = int(matrix.sum())
    truth_support = matrix.sum(axis=1)
    predicted_support = matrix.sum(axis=0)
    per_class: list[dict[str, Any]] = []
    for class_id in range(class_count):
        true_positive = int(matrix[class_id, class_id])
        support = int(truth_support[class_id])
        predicted = int(predicted_support[class_id])
        # Both empty across the split is undefined (omitted from the mean);
        # exactly one empty scores zero.
        if support == 0 and predicted == 0:
            iou = dice = precision = recall = None
        else:
            intersection = true_positive
            union = support + predicted - true_positive
            iou = _ratio(intersection, union)
            dice = _ratio(2.0 * intersection, support + predicted)
            if dice is None:
                dice = 0.0
            precision = _ratio(intersection, predicted)
            recall = _ratio(intersection, support)
            precision = 0.0 if precision is None else precision
            recall = 0.0 if recall is None else recall
            iou = 0.0 if iou is None else iou
        per_class.append(
            {
                "class_id": class_id,
                "support": support,
                "predicted": predicted,
                "true_positive": true_positive,
                "iou": iou,
                "dice": dice,
                "precision": precision,
                "recall": recall,
            }
        )
    foreground = per_class[1:] if foreground_ids is None else [per_class[index] for index in foreground_ids]
    scored = [entry for entry in foreground if entry["iou"] is not None]
    foreground_miou = (
        float(np.mean([entry["iou"] for entry in scored])) if scored else None
    )
    foreground_mdice = (
        float(np.mean([entry["dice"] for entry in scored])) if scored else None
    )
    return {
        "class_count": class_count,
        "eligible_pixels": total,
        "pixel_accuracy": _ratio(int(np.trace(matrix)), total),
        "foreground_miou": foreground_miou,
        "foreground_mdice": foreground_mdice,
        "foreground_classes": len(foreground),
        "foreground_classes_scored": len(scored),
        "per_class": per_class,
        "counts": matrix.tolist(),
    }
