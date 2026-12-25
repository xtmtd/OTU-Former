"""Detection CLI runtime: validation, logging, artifact publication and wiring."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from ...data.provenance import canonical_digest, snapshot_bytes
from ...downstream.batch_resume import atomic_bytes, json_bytes
from ...utils import io as io_utils
from ...utils.reproducibility import deterministic_entry

__all__ = [
    "validate_detect_request",
    "run_detect_train",
    "run_detect_predict",
    "run_detect_evaluate",
]

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
_DEVICE_CHOICES = ("auto", "cpu", "cuda", "mps")
_FEATURE_FUSIONS = ("single-stage", "same-grid", "multi-scale")
_FEATURE_AGGREGATIONS = (None, "per-layer", "mean", "concat", "weighted-sum")
_LEVEL_POLICIES = ("all", "selected", "budget")
_BBOX_FORMATS = ("xywh", "xyxy", "auto")
_OVERLAY_CHOICES = ("none", "color", "color-fill", "monochrome")
_CROP_CHOICES = ("none", "separate", "sheet")
_MASKED_CHOICES = ("none", "black", "binary", "color")
_DISPLAY_BBOX = ("xywh", "xyxy")

_HISTORY_COLUMNS = [
    "epoch", "optimizer_update", "loss", "vfl", "l1", "giou",
    "proposal_loss", "one_to_one_loss", "one_to_many_loss",
    "auxiliary_loss", "denoising_loss", "val_ap", "val_ap50",
    "head_lr", "backbone_lr", "best_epoch", "elapsed_seconds",
    "total_epochs", "selected_epoch", "monitor", "monitor_value", "best_value",
]


def _given(values: Mapping[str, Any], name: str) -> bool:
    value = values.get(name)
    return value is not None and value != "" and value is not False


def _finite(value: Any, name: str, *, low: float | None = None, high: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"--{name.replace('_', '-')} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"--{name.replace('_', '-')} must be finite")
    if low is not None and number < low:
        raise ValueError(f"--{name.replace('_', '-')} must be >= {low}")
    if high is not None and number > high:
        raise ValueError(f"--{name.replace('_', '-')} must be <= {high}")
    return number


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"--{name.replace('_', '-')} must be a positive integer")
    return int(value)


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"--{name.replace('_', '-')} must be a non-negative integer")
    return int(value)


def _source_options(values: Mapping[str, Any]) -> None:
    checkpoint = _given(values, "checkpoint")
    spatial = _given(values, "spatial_input")
    if checkpoint == spatial:
        raise ValueError(
            "exactly one feature source is required: --checkpoint or --spatial-input"
        )
    if checkpoint and not _given(values, "input_images_dir"):
        raise ValueError("--checkpoint requires --input-images-dir")
    if _given(values, "feature_layers") and _given(values, "feature_layer_preset"):
        raise ValueError("--feature-layers and --feature-layer-preset are mutually exclusive")
    if str(values.get("feature_branch", "teacher")).lower() not in ("teacher", "student"):
        raise ValueError("--feature-branch must be teacher or student")
    if str(values.get("feature_norm", "backbone")).lower() not in ("backbone", "none"):
        raise ValueError("--feature-norm must be backbone or none")
    fusion = values.get("feature_fusion")
    if fusion is not None and str(fusion) not in _FEATURE_FUSIONS:
        raise ValueError("--feature-fusion must be single-stage, same-grid or multi-scale")
    aggregation = values.get("feature_aggregation")
    if aggregation is not None and aggregation not in ("per-layer", "mean", "concat", "weighted-sum"):
        raise ValueError(
            "--feature-aggregation must be per-layer, mean, concat or weighted-sum"
        )
    if values.get("extract_size") not in (None, "", "auto"):
        raw = values.get("extract_size")
        if isinstance(raw, bool) or not isinstance(raw, str):
            raise ValueError("--extract-size must be auto or a positive integer")
        try:
            size = int(raw)
        except ValueError:
            raise ValueError("--extract-size must be auto or a positive integer") from None
        if str(size) != raw.strip() or size <= 0:
            raise ValueError("--extract-size must be auto or a positive integer")


def validate_detect_request(
    operation: str,
    values: Mapping[str, Any],
    *,
    explicit_options: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Deterministic option/conflict validation before any output mutation."""
    if operation not in ("train", "predict", "evaluate"):
        raise ValueError(f"unknown detection operation {operation!r}")
    if not isinstance(values, Mapping):
        raise ValueError("detection request must be a mapping")
    result = dict(values)
    if "deterministic" in result and not isinstance(result["deterministic"], bool):
        raise ValueError("--deterministic must be a boolean")
    deterministic = bool(result.get("deterministic", False))
    if "num_queries" in result:
        raise ValueError("--num-queries is no longer supported; use --one-to-one-queries")
    if operation != "train":
        structural = sorted(
            name for name in (
                "one_to_one_queries", "one_to_many_queries",
                "num_denoising", "rpe_hidden_dim",
            )
            if name in result
        )
        if structural:
            raise ValueError(
                f"structural option(s) are active only for train: {', '.join(structural)}"
            )
    if not _given(result, "out_dir"):
        raise ValueError("--out-dir is required")
    result["out_dir"] = Path(result["out_dir"])

    if operation == "train":
        for name in ("train_data", "val_data", "coco_instances"):
            if not _given(result, name):
                raise ValueError(f"--{name.replace('_', '-')} is required for train")
            result[name] = Path(result[name])
        _source_options(result)
        result.setdefault("feature_branch", "teacher")
        result.setdefault("feature_layers", None)
        result.setdefault("feature_layer_preset", None)
        result.setdefault("feature_norm", "backbone")
        result.setdefault("feature_aggregation", None)
        result.setdefault("feature_fusion", "single-stage")
        result.setdefault("extract_size", "auto")
        result.setdefault("input_images_dir", None)
        if _given(result, "input_images_dir"):
            result["input_images_dir"] = Path(result["input_images_dir"])
        result.setdefault("categories", ())
        result["categories"] = tuple(result.get("categories") or ())
        if any(not isinstance(name, str) or not name.strip() for name in result["categories"]):
            raise ValueError("--categories values must be nonempty names")
        result.setdefault("assume_annotations_complete", False)
        result.setdefault("input_bbox_format", "xywh")
        if str(result["input_bbox_format"]).lower() not in _BBOX_FORMATS:
            raise ValueError("--input-bbox-format must be xywh, xyxy or auto")
        result["input_bbox_format"] = str(result["input_bbox_format"]).lower()
        result.setdefault("group_column", None)
        if result.get("group_column") is not None and not str(result["group_column"]).strip():
            raise ValueError("--group-column must be nonempty")
        if _given(result, "resume") and bool(result.get("overwrite")):
            raise ValueError("--resume and --overwrite cannot be used together")
        if _given(result, "resume"):
            result["resume"] = Path(result["resume"])
        result.setdefault("resume", None)
        result.setdefault("overwrite", False)
        policy = str(result.get("detection_level_policy", "selected"))
        if policy not in _LEVEL_POLICIES:
            raise ValueError("--detection-level-policy must be all, selected or budget")
        result["detection_level_policy"] = policy
        levels = result.get("detection_levels")
        result["detection_levels"] = None if levels is None else tuple(int(v) for v in levels)
        if result["detection_levels"] is not None:
            if any(isinstance(v, bool) or v < 0 for v in result["detection_levels"]):
                raise ValueError("--detection-levels must be non-negative integers")
            if "detection_levels" in explicit_options and policy != "selected":
                raise ValueError("--detection-levels is active only with --detection-level-policy selected")
        budget = result.get("detection_token_budget", 4096)
        if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
            raise ValueError("--detection-token-budget must be a positive integer")
        if "detection_token_budget" in explicit_options and policy != "budget":
            raise ValueError("--detection-token-budget is active only with --detection-level-policy budget")
        result["detection_token_budget"] = int(budget)
        one_to_one = _positive_int(
            result.get("one_to_one_queries", 300), "one_to_one_queries"
        )
        result["one_to_one_queries"] = one_to_one
        result["one_to_many_queries"] = _nonnegative_int(
            result.get("one_to_many_queries", 0), "one_to_many_queries"
        )
        result["num_denoising"] = _nonnegative_int(
            result.get("num_denoising", 100), "num_denoising"
        )
        result["rpe_hidden_dim"] = _positive_int(
            result.get("rpe_hidden_dim", 224), "rpe_hidden_dim"
        )
        learn = result.get("learn_query_content", True)
        if isinstance(learn, str):
            normalized = learn.strip().lower()
            if normalized in {"true", "1", "yes", "y"}:
                learn = True
            elif normalized in {"false", "0", "no", "n"}:
                learn = False
            else:
                raise ValueError("--learn-query-content must be true or false")
        elif not isinstance(learn, bool):
            raise ValueError("--learn-query-content must be true or false")
        result["learn_query_content"] = learn
        result["learning_rate"] = _finite(result.get("learning_rate", 1e-4), "learning_rate", low=0)
        if result["learning_rate"] <= 0:
            raise ValueError("--learning-rate must be positive")
        result["weight_decay"] = _finite(result.get("weight_decay", 1e-4), "weight_decay", low=0)
        result["max_epochs"] = _positive_int(result.get("max_epochs", 50), "max_epochs")
        schedule = str(result.get("lr_schedule", "constant")).lower()
        if schedule == "warmup-cosine":
            schedule = "cosine"
        if schedule not in ("constant", "cosine"):
            raise ValueError("--lr-schedule must be constant or warmup-cosine")
        result["lr_schedule"] = schedule
        from otuformer.training.lr_ledger import (
            resolve_new_run_warmup,
            validate_warmup_epochs,
        )
        if result.get("resume"):
            warmup = validate_warmup_epochs(result.get("warmup_epochs", 0.0))
            result["warmup_epochs"] = 0.0 if warmup is None else warmup
        else:
            warmup = resolve_new_run_warmup(
                "warmup-cosine" if schedule == "cosine" else "constant",
                result.get("warmup_epochs", 0.0),
                explicit="warmup_epochs" in explicit_options,
            )
            result["warmup_epochs"] = warmup
        trainable = result.get("trainable_blocks", 0)
        if isinstance(trainable, bool) or not isinstance(trainable, int) or trainable < 0:
            raise ValueError("--trainable-blocks must be a non-negative integer")
        result["trainable_blocks"] = int(trainable)
        if trainable > 0 and _given(result, "spatial_input"):
            raise ValueError("--trainable-blocks requires an online --checkpoint source")
        backbone_lr = result.get("backbone_learning_rate")
        if backbone_lr is not None:
            backbone_lr = _finite(backbone_lr, "backbone_learning_rate", low=0)
            if backbone_lr <= 0:
                raise ValueError("--backbone-learning-rate must be positive")
            if trainable == 0:
                raise ValueError("--backbone-learning-rate requires positive --trainable-blocks")
        result["backbone_learning_rate"] = backbone_lr
        select_by = str(result.get("select_by", "ap")).lower()
        if select_by not in ("ap", "ap50"):
            raise ValueError("--select-by must be ap or ap50")
        result["select_by"] = select_by
        patience = result.get("early_stopping_patience")
        result["early_stopping_patience"] = (
            None if patience is None else _positive_int(patience, "early_stopping_patience")
        )
        result["save_every_epochs"] = _positive_int(result.get("save_every_epochs", 10), "save_every_epochs")
        aug = str(result.get("augmentation", "none")).lower()
        if aug not in ("none", "conservative"):
            raise ValueError("--augmentation must be none or conservative")
        if aug != "none":
            if _given(result, "spatial_input"):
                raise ValueError("fixed spatial inputs reject image augmentation")
            if not _given(result, "checkpoint"):
                raise ValueError("--augmentation requires an online --checkpoint source")
        result["augmentation"] = aug
        long_tail = str(result.get("long_tail", "none")).lower()
        if long_tail not in ("none", "cb-drw"):
            raise ValueError("--long-tail must be none or cb-drw")
        result["long_tail"] = long_tail
        start = _finite(result.get("drw_start_fraction", 0.2), "drw_start_fraction", low=0, high=1)
        ramp = _finite(result.get("drw_ramp_fraction", 0.1), "drw_ramp_fraction", low=0, high=1)
        if long_tail != "cb-drw" and explicit_options.intersection({"drw_start_fraction", "drw_ramp_fraction"}):
            raise ValueError("CB-DRW fraction overrides require --long-tail cb-drw")
        if start + ramp > 1.0 + 1e-9:
            raise ValueError("CB-DRW start and ramp fractions must sum to at most 1")
        result["drw_start_fraction"], result["drw_ramp_fraction"] = start, ramp
        result["batch_size"] = _positive_int(result.get("batch_size", 4), "batch_size")
        workers = result.get("num_workers", 4)
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
            raise ValueError("--num-workers must be a non-negative integer")
        result["num_workers"] = int(workers)
        seed = result.get("seed", 42)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("--seed must be a non-negative integer")
        result["seed"] = int(seed)
        result["cpus"] = _positive_int(result.get("cpus", 8), "cpus")
        device = str(result.get("device", "auto")).lower()
        if device not in _DEVICE_CHOICES:
            raise ValueError("--device must be auto, cpu, cuda or mps")
        result["device"] = device
        result["deterministic"] = deterministic
        result["learning_rate"] = float(result["learning_rate"])
        result["weight_decay"] = float(result["weight_decay"])
        result["backbone_learning_rate"] = (
            None if result["backbone_learning_rate"] is None else float(result["backbone_learning_rate"])
        )
        return result

    if operation == "evaluate":
        if deterministic:
            raise ValueError("--deterministic is not supported for offline detection evaluation")
        for name in ("predictions", "truth_data", "coco_instances"):
            if not _given(result, name):
                raise ValueError(f"--{name.replace('_', '-')} is required for evaluate")
            result[name] = Path(result[name])
        result.setdefault("categories", ())
        result["categories"] = tuple(result.get("categories") or ())
        result.setdefault("assume_annotations_complete", False)
        result.setdefault("input_bbox_format", "xywh")
        if str(result["input_bbox_format"]).lower() not in _BBOX_FORMATS:
            raise ValueError("--input-bbox-format must be xywh, xyxy or auto")
        result["input_bbox_format"] = str(result["input_bbox_format"]).lower()
        result.setdefault("group_column", None)
        result["score_threshold"] = _finite(
            result.get("score_threshold", 0.5), "score_threshold", low=0, high=1
        )
        result["iou_threshold"] = _finite(
            result.get("iou_threshold", 0.5), "iou_threshold", low=0, high=1
        )
        result["max_detections"] = _positive_int(result.get("max_detections", 100), "max_detections")
        max_dets = result.get("max_dets")
        if max_dets is None:
            max_dets = (1, 10, 100)
        else:
            if not isinstance(max_dets, (list, tuple)):
                raise ValueError("--max-dets must be supplied as three ascending positive integers")
            max_dets = tuple(max_dets)
        if len(max_dets) != 3 or any(
            isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in max_dets
        ):
            raise ValueError("--max-dets must contain three positive integers")
        if not max_dets[0] < max_dets[1] < max_dets[2]:
            raise ValueError("--max-dets must be strictly ascending")
        if max_dets[-1] > result["max_detections"]:
            raise ValueError("--max-dets final limit must not exceed --max-detections")
        result["max_dets"] = max_dets
        result["cpus"] = _positive_int(result.get("cpus", 8), "cpus")
        result["overwrite"] = bool(result.get("overwrite", False))
        if bool(result.get("resume")):
            raise ValueError("detection evaluate has no --resume option")
        return result

    # predict
    if not _given(result, "head"):
        raise ValueError("--head is required for predict")
    result["head"] = Path(result["head"])
    _source_options(result)
    if deterministic and not _given(result, "checkpoint"):
        raise ValueError(
            "--deterministic requires online --checkpoint encoding; cached "
            "spatial inputs are read-only"
        )
    if not _given(result, "input_images_dir"):
        raise ValueError("--input-images-dir is required to load prediction images")
    result["input_images_dir"] = Path(result["input_images_dir"])
    result.setdefault("feature_branch", "teacher")
    result.setdefault("feature_layers", None)
    result.setdefault("feature_layer_preset", None)
    result.setdefault("feature_norm", "backbone")
    result.setdefault("feature_aggregation", None)
    result.setdefault("feature_fusion", "single-stage")
    result.setdefault("input_data", None)
    if _given(result, "input_data"):
        result["input_data"] = Path(result["input_data"])
    result.setdefault("categories", ())
    result["categories"] = tuple(result.get("categories") or ())
    if any(not isinstance(name, str) or not name.strip() for name in result["categories"]):
        raise ValueError("--categories values must be nonempty names")
    result.setdefault("group_column", None)
    result["min_score"] = _finite(result.get("min_score", 0.001), "min_score", low=0, high=1)
    result["max_detections"] = _positive_int(result.get("max_detections", 100), "max_detections")
    result["nms_iou"] = _finite(result.get("nms_iou", 0.5), "nms_iou", low=0, high=1)
    scales = result.get("tta_scales") or ()
    if not isinstance(scales, (list, tuple)):
        raise ValueError("--tta-scales must be a repeatable positive integer list")
    scales = tuple(scales)
    for value in scales:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("--tta-scales values must be positive integers")
        if value > 2**31 - 1:
            raise ValueError("--tta-scales values must lie in 1..2^31-1")
    result["tta_scales"] = scales
    if scales and _given(result, "spatial_input"):
        raise ValueError("fixed spatial inputs do not support multi-scale TTA")
    if "nms_iou" in explicit_options and not scales:
        raise ValueError("--nms-iou is active only when multiple --tta-scales are requested")
    overlay = str(result.get("save_overlay", "none")).lower()
    if overlay not in _OVERLAY_CHOICES:
        raise ValueError("--save-overlay must be none, color, color-fill or monochrome")
    result["save_overlay"] = overlay
    crops = str(result.get("save_object_crops", "none")).lower()
    if crops not in _CROP_CHOICES:
        raise ValueError("--save-object-crops must be none, separate or sheet")
    result["save_object_crops"] = crops
    masked = str(result.get("save_masked_image", "none")).lower()
    if masked not in _MASKED_CHOICES:
        raise ValueError("--save-masked-image must be none, black, binary or color")
    result["save_masked_image"] = masked
    bbox = str(result.get("output_bbox_format", "xywh")).lower()
    if bbox not in _DISPLAY_BBOX:
        raise ValueError("--output-bbox-format must be xywh or xyxy")
    result["output_bbox_format"] = bbox
    if bool(result.get("resume")) and bool(result.get("overwrite")):
        raise ValueError("--resume and --overwrite cannot be used together")
    result["resume"] = bool(result.get("resume", False))
    result["overwrite"] = bool(result.get("overwrite", False))
    result["batch_size"] = _positive_int(result.get("batch_size", 4), "batch_size")
    workers = result.get("num_workers", 4)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
        raise ValueError("--num-workers must be a non-negative integer")
    result["num_workers"] = int(workers)
    result["cpus"] = _positive_int(result.get("cpus", 8), "cpus")
    seed = result.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("--seed must be a non-negative integer")
    result["seed"] = int(seed)
    device = str(result.get("device", "auto")).lower()
    if device not in _DEVICE_CHOICES:
        raise ValueError("--device must be auto, cpu, cuda or mps")
    result["device"] = device
    result["deterministic"] = deterministic
    return result


def _input_paths(values: Mapping[str, Any]) -> tuple[Path, ...]:
    paths: list[Path] = []
    for name, value in values.items():
        if name in {
            "checkpoint", "spatial_input", "head", "resume", "predictions",
            "input_images_dir", "input_data", "truth_data", "coco_instances",
            "train_data", "val_data",
        } and _given(values, name) and not isinstance(value, bool):
            paths.append(Path(value))
    return tuple(dict.fromkeys(paths))


def _apply_cpu_budget(cpus: Any, *, use_torch: bool = True) -> None:
    value = int(cpus or 0)
    if value <= 0:
        return
    if use_torch:
        import torch

        torch.set_num_threads(value)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=value)
    except Exception:  # noqa: BLE001 - optional BLAS bound
        pass


def _log_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _log_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_log_value(v) for v in value]
    return value


class _RunLog:
    def __init__(self, out_dir: Path, operation: str, *, append: bool = False) -> None:
        self.operation = operation
        self.path = Path(out_dir) / "logs" / f"downstream-detect-{operation}.log"
        self.append = append
        self.logger = None
        self.old_out = None
        self.old_err = None

    def __enter__(self):
        from ...utils.logging import TeeLogger

        self.logger = TeeLogger(self.path, append=self.append)
        self.old_out, self.old_err = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = self.logger
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc is not None:
                if isinstance(exc, KeyboardInterrupt):
                    print(f"[Info] Detect {self.operation}: interrupted")
                elif isinstance(exc, (ValueError, OSError, FileExistsError)):
                    print(f"[Error] {exc}")
                else:
                    print(f"[Error] {type(exc).__name__}: {exc}")
                    print(traceback.format_exc())
        finally:
            sys.stdout, sys.stderr = self.old_out, self.old_err
            if self.logger is not None:
                self.logger.close()
        return False


def _write_log_header(
    values: Mapping[str, Any], effective: Mapping[str, Any], operation: str,
    command_line: str | None, explicit_options: frozenset[str],
) -> None:
    from ...utils.logging import log_block

    if command_line:
        print(f"Command: {command_line}")
    requested = {k: v for k, v in values.items() if k in explicit_options}
    log_block("Requested settings", _log_value(requested))
    log_block("Effective settings", _log_value(effective))
    if "device" in effective:
        print(f"Resolved device: {effective['device']}")
    if values.get("resume"):
        print(f"[Resume] from {values['resume']}")
    print("[Stage] execution started")


def _resolve_device(requested: str, *, needs_encoder: bool) -> str:
    from ...utils.device import resolve_device

    del needs_encoder
    requested = (requested or "auto").lower()
    resolved = resolve_device(requested)
    if requested in ("cuda", "mps") and resolved.type != requested:
        raise ValueError(f"requested device {requested} is unavailable")
    return resolved.type


def _warn_device(device: str) -> None:
    if device != "mps":
        return
    import torch
    from ...training.runtime import warn_if_mps_fallback_unarmed

    warn_if_mps_fallback_unarmed(torch.device(device))


def _source_kwargs(values: Mapping[str, Any], *, layer: str | None = None,
                   device: str = "cpu", extract_size: Any = "auto") -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "checkpoint": Path(values["checkpoint"]) if _given(values, "checkpoint") else None,
        "spatial_input": Path(values["spatial_input"]) if _given(values, "spatial_input") else None,
        "branch": str(values.get("feature_branch", "teacher")).lower(),
        "feature_norm": str(values.get("feature_norm", "backbone")).lower(),
        "extract_size": extract_size,
        "device": device,
        "purpose": "detect",
    }
    if layer is not None:
        kwargs["layer"] = layer
    else:
        if values.get("feature_layers") is not None:
            kwargs["layer"] = str(values["feature_layers"])
        if values.get("feature_layer_preset") is not None:
            kwargs["layer_preset"] = str(values["feature_layer_preset"])
    return kwargs


def _grid_hw(contract: Any) -> tuple[int, int]:
    if hasattr(contract, "grid_hw"):
        grid = tuple(int(v) for v in contract.grid_hw)
        if len(grid) == 2:
            return grid
    return (
        int(contract.input_hw[0]) // int(contract.patch_hw[0]),
        int(contract.input_hw[1]) // int(contract.patch_hw[1]),
    )


def _fusion_recipe(source: Any, values: Mapping[str, Any]):
    from ...vision.spatial_fusion import resolve_spatial_fusion

    return resolve_spatial_fusion(
        tuple(source.layers), tuple(int(v) for v in source.source_widths),
        kind=str(values.get("feature_fusion") or "single-stage"),
        aggregation=values.get("feature_aggregation"),
    )


def _level_policy(values: Mapping[str, Any]) -> tuple[str, tuple[int, ...] | None, int | None]:
    policy = str(values.get("detection_level_policy", "selected"))
    levels = values.get("detection_levels")
    indices = None if levels is None else tuple(int(v) for v in levels)
    budget = int(values.get("detection_token_budget", 4096)) if policy == "budget" else None
    return policy, indices, budget


def _plan_for_grid(fusion_recipe, grid: tuple[int, int], values: Mapping[str, Any]):
    from .levels import plan_detection_levels

    policy, indices, budget = _level_policy(values)
    return plan_detection_levels(
        fusion_recipe, tuple(grid), policy=policy, indices=indices, token_budget=budget
    )


def _source_encoder_binding(source: Any) -> dict[str, str]:
    identity = dict(getattr(source, "identity", {}) or {})
    contract = getattr(source, "contract", None)
    model_identity = dict(getattr(contract, "model_identity", {}) or {})
    checkpoint_sha = identity.get("checkpoint_sha256") or model_identity.get("checkpoint_sha256")
    if not isinstance(checkpoint_sha, str) or not checkpoint_sha:
        checkpoint_sha = canonical_digest({
            "mode": identity.get("mode"),
            "product_id": identity.get("product_id"),
            "model_identity": model_identity,
        })
    branch = str(
        identity.get("branch")
        or model_identity.get("weight_source")
        or "teacher"
    )
    architecture_source = model_identity or {
        "architecture": identity.get("model_name", "unknown")
    }
    return {
        "base_checkpoint_sha256": str(checkpoint_sha),
        "branch": branch,
        "architecture_sha256": canonical_digest(architecture_source),
    }


def _training_settings(
    values: Mapping[str, Any], source: Any, recipe_payload: Mapping[str, Any],
    fusion_recipe: Any, plan: Any, *, device: str = "cpu",
) -> dict[str, Any]:
    encoder_binding = _source_encoder_binding(source)
    return {
        "detection_recipe": dict(recipe_payload),
        "fusion_recipe": fusion_recipe,
        "level_plan": plan,
        "feature_contract": source.contract.to_json(),
        "learning_rate": values["learning_rate"],
        "weight_decay": values["weight_decay"],
        "max_epochs": values["max_epochs"],
        "lr_schedule": values["lr_schedule"],
        "warmup_epochs": values["warmup_epochs"],
        "trainable_blocks": values["trainable_blocks"],
        "augmentation": values["augmentation"],
        "long_tail": values["long_tail"],
        "backbone_learning_rate": values["backbone_learning_rate"],
        "select_by": values["select_by"],
        "early_stopping_patience": values["early_stopping_patience"],
        "batch_size": values["batch_size"],
        "save_every_epochs": values["save_every_epochs"],
        "seed": values["seed"],
        "device": str(device),
        "cb_drw_start_fraction": values["drw_start_fraction"],
        "cb_drw_ramp_fraction": values["drw_ramp_fraction"],
        "run_id": "detection-run",
        "encoder_binding": encoder_binding,
        "num_workers": int(values["num_workers"]),
    }


def _recipe(values: Mapping[str, Any]):
    from .model import DetectionRecipe

    return DetectionRecipe(
        num_queries=int(values["one_to_one_queries"]),
        one_to_many_queries=int(values.get("one_to_many_queries", 0)),
        cdn_num_denoising=int(values.get("num_denoising", 100)),
        rpe_hidden_dim=int(values.get("rpe_hidden_dim", 224)),
        learn_query_content=bool(values["learn_query_content"]),
    )


def _history_csv_bytes(history: list[Mapping[str, Any]]) -> bytes:
    handle = io.StringIO(newline="")
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow(_HISTORY_COLUMNS)
    for record in history:
        row: list[str] = []
        for name in _HISTORY_COLUMNS:
            value = record.get(name)
            if value is None:
                row.append("")
            elif isinstance(value, float):
                if not math.isfinite(value):
                    raise ValueError(f"non-finite history value for {name}")
                row.append(format(value, ".17g"))
            else:
                row.append(str(value))
        writer.writerow(row)
    return handle.getvalue().encode("utf-8")


def _history_csv(path: Path, history: list[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_bytes(path, _history_csv_bytes(history))


def _training_curves(path: Path, history: list[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    handle, temp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.tmp-", suffix=".pdf"
    )
    os.close(handle)
    temp_path = Path(temp_name)
    def _plot_value(item: Mapping[str, Any], name: str) -> float:
        value = item.get(name)
        return np.nan if value in (None, "") else float(value)

    epochs = [int(item["epoch"]) for item in history]

    def integer(item: Mapping[str, Any], name: str) -> int | None:
        value = item.get(name)
        if value in (None, ""):
            return None
        return int(float(value))

    previous_update = 0
    updated_rows = []
    for item in history:
        update = integer(item, "optimizer_update")
        updated = update is None or update > previous_update
        if update is not None:
            previous_update = update
        updated_rows.append(updated)

    def approaches(name: str) -> list[float]:
        return [
            _plot_value(item, name) if updated else np.nan
            for item, updated in zip(history, updated_rows)
        ]

    try:
        with PdfPages(temp_path) as pdf:
            figure, axes = plt.subplots(3, 1, figsize=(7, 9), constrained_layout=True)
            for name in ("loss", "vfl", "l1", "giou"):
                values = approaches(name)
                if any(not np.isnan(value) for value in values):
                    axes[0].plot(epochs, values, label=name)
            axes[0].set_title("Detection losses")
            axes[0].set_xlabel("epoch")
            axes[0].legend()
            for name in ("val_ap", "val_ap50"):
                values = [_plot_value(item, name) for item in history]
                if any(not np.isnan(value) for value in values):
                    axes[1].plot(epochs, values, label=name)
            axes[1].set_title("Validation AP")
            axes[1].set_xlabel("epoch")
            axes[1].legend()
            for name in ("head_lr", "backbone_lr"):
                values = approaches(name)
                if any(not np.isnan(value) for value in values):
                    axes[2].plot(epochs, values, label=name)
            axes[2].set_title("Learning rates")
            axes[2].set_xlabel("epoch")
            axes[2].legend()
            best_epoch = next(
                (
                    int(float(item["selected_epoch"]))
                    for item in reversed(history)
                    if item.get("selected_epoch") not in (None, "")
                ),
                None,
            )
            if best_epoch is None:
                best_epoch = next(
                    (
                        int(float(item["best_epoch"]))
                        for item in reversed(history)
                        if item.get("best_epoch") not in (None, "")
                    ),
                    None,
                )
            if best_epoch is not None:
                last = history[-1] if history else {}
                marker = f"selected epoch {best_epoch}"
                monitor = last.get("monitor")
                if monitor not in (None, ""):
                    marker += f" monitor={monitor}"
                value = last.get("best_value")
                if value not in (None, ""):
                    marker += f" value={float(value):.6g}"
                for axis in axes:
                    axis.axvline(
                        best_epoch,
                        color="black",
                        linestyle="--",
                        label=marker,
                    )
                    axis.legend(fontsize=7)
            pdf.savefig(figure)
            plt.close(figure)
        atomic_bytes(path, temp_path.read_bytes())
    finally:
        temp_path.unlink(missing_ok=True)


def _write_training_diagnostics(out_dir: Path, history: list[Mapping[str, Any]]) -> None:
    _history_csv(out_dir / "logs" / "epoch_metrics.detect.csv", history)


def _write_final_training_curves(
    path: Path, history: list[Mapping[str, Any]]
) -> None:
    try:
        _training_curves(path, history)
    except Exception as error:
        raise ValueError(
            "training curve plotting failed; numeric epoch CSV retained"
        ) from error


def _preview_resume_snapshot(path: Path, out_dir: Path):
    """Read a resume snapshot and report whether pair recovery is pending.

    This is strictly read-only: no marker, stage or output file is modified.
    """
    import torch
    from .model_io import validate_snapshot_payload
    from .snapshots import DetectionPersistence

    path = Path(path)
    marker_path = Path(out_dir) / "training_pair.json"
    if Path(out_dir).exists() and marker_path.is_file():
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError("malformed detection pair marker") from error
        if not isinstance(marker, dict):
            raise ValueError("malformed detection pair marker")
        if path.resolve().is_relative_to(Path(out_dir).resolve()):
            if marker.get("status") == "complete":
                payload = DetectionPersistence(out_dir).load_detection_snapshot(
                    path, expected={}
                )
                return dict(payload), False
            if marker.get("status") == "writing":
                generation = marker.get("generation")
                if (
                    isinstance(generation, bool)
                    or not isinstance(generation, int)
                    or generation < 1
                ):
                    raise ValueError("malformed detection pair marker generation")
                if path.name != "head_latest.pth":
                    raise ValueError(
                        "incomplete detection pair can only resume from head_latest.pth"
                    )
                stage = (
                    Path(out_dir) / ".detection-pair"
                    / f"generation-{generation}" / "snapshot.pth"
                )
                if not stage.is_file():
                    raise ValueError("incomplete detection pair has no staged snapshot")
                data = stage.read_bytes()
                if hashlib.sha256(data).hexdigest() != marker.get("snapshot_sha256"):
                    raise ValueError("incomplete detection pair snapshot checksum mismatch")
                stage_head = stage.parent / "head.pth"
                if not stage_head.is_file():
                    raise ValueError("incomplete detection pair has no staged head")
                if hashlib.sha256(stage_head.read_bytes()).hexdigest() != marker.get("head_sha256"):
                    raise ValueError("incomplete detection pair head checksum mismatch")
                try:
                    payload = torch.load(stage, map_location="cpu", weights_only=False)
                except Exception as error:
                    raise ValueError("malformed staged detection snapshot") from error
                payload = validate_snapshot_payload(payload)
                if marker.get("run_id") != payload.get("run_id"):
                    raise ValueError("incomplete detection pair run_id mismatch")
                return dict(payload), True
            raise ValueError("invalid detection pair marker status")
    if not path.is_file():
        raise ValueError(f"missing detection snapshot: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        raise ValueError("malformed detection snapshot file") from error
    payload = validate_snapshot_payload(payload)
    return dict(payload), False


def _preflight_training_geometry(
    train: Any, source: Any, fusion_recipe: Any, plan: Any, recipe_obj: Any,
) -> None:
    """Reject determinably infeasible geometry/capacity before output cleanup."""
    import dataclasses

    import torch

    from .features import prepare_detection_features
    from .model import build_detector
    from .proposals import proposal_inventory
    from .targets import build_detection_target
    from ...vision.spatial_fusion import SpatialFusion

    device = torch.device("cpu")
    model = build_detector(
        recipe_obj, fusion_recipe, categories=train.categories,
        executed_prefix=plan.executed_prefix, device=device,
    )
    fusion = SpatialFusion(
        fusion_recipe, executed_prefix=plan.executed_prefix
    ).to(device)
    hidden = int(recipe_obj.hidden_dim)
    from ...utils.progress import progress

    with torch.no_grad():
        for row in progress(train.rows, desc="Detect preflight", unit="image", leave=False):
            # Stream one row at a time and discard activations immediately; the
            # preflight must not retain dataset-sized feature or graph memory.
            row_result = prepare_detection_features(
                source, (row,), recipe=fusion_recipe, plan=plan,
                requires_grad=False, fusion=fusion, num_workers=0,
                device=device,
            )
            if len(row_result) != 1:
                raise ValueError(
                    "spatial source must yield one feature set per training row"
                )
            row_levels = row_result[0]
            if not any(
                bool((level.coverage > 0).any()) for level in row_levels
            ):
                raise ValueError(
                    f"preflight {row.image_key}: spatial levels have no valid support tokens"
                )
            trace = row_levels[0].trace
            target = build_detection_target(row, train.categories, trace)
            target_count = int(target.labels.numel())
            if target_count == 0:
                del row_levels, row_result
                continue
            geometry_levels = tuple(
                dataclasses.replace(
                    level,
                    tensor=torch.zeros(
                        (hidden, int(level.tensor.shape[1]), int(level.tensor.shape[2])),
                        dtype=level.tensor.dtype, device=level.tensor.device,
                    ),
                )
                for level in row_levels
            )
            view_w, view_h = (int(v) for v in trace.view_wh)
            base_h = int(geometry_levels[0].tensor.shape[1])
            base_w = int(geometry_levels[0].tensor.shape[2])
            if view_w % base_w == 0 and view_h % base_h == 0:
                base_stride = float(view_w // base_w)
            else:
                base_stride = float(view_w) / float(base_w)
            proposal_strides = tuple(base_stride * f for f in (0.5, 1.0, 2.0, 4.0))
            use_pyramid = model.enc_output_proj is not None and len(geometry_levels) == 1
            inventory = proposal_inventory(
                geometry_levels, recipe_obj,
                enc_output=None, enc_output_norm=None,
                enc_output_proj=model.enc_output_proj if use_pyramid else None,
                proposal_strides=proposal_strides if use_pyramid else None,
            )
            available = int(inventory.eligible.sum().item())
            q1 = min(int(recipe_obj.num_queries), available)
            q_many = min(
                int(recipe_obj.one_to_many_queries), max(0, available - q1)
            )
            need_many = int(recipe_obj.one_to_many_queries) > 0
            required_many = int(recipe_obj.target_repetitions) * target_count
            if q1 < target_count or (need_many and q_many < required_many):
                need = f"q1>={target_count}"
                if need_many:
                    need += f" and qm>={required_many}"
                raise ValueError(
                    f"preflight infeasible hybrid target capacity for {row.image_key}: "
                    f"need {need}, "
                    f"static geometry yields q1={q1}, qm={q_many}, eligible={available}; "
                    "increase --extract-size/levels/token budget or adjust "
                    "--one-to-one-queries/--one-to-many-queries/targets"
                )
            del row_levels, row_result, geometry_levels, inventory, target


def resolve_detection_lr_controls(
    values: Mapping[str, Any],
    *,
    saved_settings: Mapping[str, Any] | None = None,
    explicit_options: frozenset[str] = frozenset(),
) -> tuple[str, float]:
    """Resolve detection LR mode/warmup with saved policy before new defaults."""
    from otuformer.training.lr_ledger import (
        resolve_new_run_warmup,
        validate_warmup_epochs,
    )

    def alias(schedule: Any) -> str:
        value = str(schedule or "constant").lower()
        return "cosine" if value == "warmup-cosine" else value

    if saved_settings is None:
        schedule = alias(values.get("lr_schedule"))
        if schedule not in ("constant", "cosine"):
            raise ValueError("--lr-schedule must be constant or warmup-cosine")
        warmup = resolve_new_run_warmup(
            "warmup-cosine" if schedule == "cosine" else "constant",
            values.get("warmup_epochs", 0.0),
            explicit="warmup_epochs" in explicit_options,
        )
        return schedule, warmup
    saved_schedule = alias(saved_settings.get("lr_schedule", "constant"))
    if saved_schedule not in ("constant", "cosine"):
        raise ValueError(
            f"saved lr_schedule must be one of ('constant', 'cosine'), got {saved_schedule!r}"
        )
    saved_raw = saved_settings.get("warmup_epochs", 0.0)
    if saved_raw is None:
        saved_warmup = 0.0
    else:
        saved_warmup = validate_warmup_epochs(saved_raw)
        if saved_warmup is None:
            saved_warmup = 0.0
    if saved_schedule == "constant" and saved_warmup != 0:
        raise ValueError("saved constant lr_schedule requires warmup_epochs=0")
    if "lr_schedule" in explicit_options:
        if alias(values.get("lr_schedule")) != saved_schedule:
            raise ValueError(
                f"a resumed detection run keeps its saved --lr-schedule "
                f"{saved_schedule!r}; got {values.get('lr_schedule')!r}"
            )
    if "warmup_epochs" in explicit_options:
        requested_warmup = validate_warmup_epochs(values.get("warmup_epochs"))
        if requested_warmup is None:
            raise ValueError("--warmup-epochs must be a finite non-negative number")
        if saved_schedule == "constant" and requested_warmup != 0:
            raise ValueError(
                "--warmup-epochs cannot be combined with --lr-schedule constant; "
                "constant mode has no warmup phase."
            )
        if not math.isclose(
            requested_warmup, float(saved_warmup), rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(
                f"a resumed detection run keeps its saved warmup "
                f"{saved_warmup!r}; got --warmup-epochs {requested_warmup!r}"
            )
        warmup = requested_warmup
    else:
        warmup = float(saved_warmup)
    return saved_schedule, warmup


@deterministic_entry
def _run_detect_train_decorated(
    request: Mapping[str, Any], *,
    explicit_options: frozenset[str] = frozenset(),
    command_line: str | None = None,
):
    from .inputs import (
        load_detection_selection, validate_disjoint_detection_selections,
    )
    from .metrics import compute_detection_metrics
    from .training import fit_detection, preflight_detection_fit

    values = validate_detect_request("train", request, explicit_options=explicit_options)
    out_dir = Path(values["out_dir"])
    protected = _input_paths(values)
    overwrite = bool(values.get("overwrite"))
    resume = values.get("resume")
    try:
        io_utils.check_output_dir(
            out_dir, overwrite=overwrite, allow_existing=bool(resume),
            protected_paths=protected,
        )
    except (ValueError, OSError, FileExistsError) as error:
        raise ValueError(str(error)) from error
    resume_payload = None
    needs_recover = False
    if resume is not None:
        resume_payload, needs_recover = _preview_resume_snapshot(resume, out_dir)
    saved_settings = (
        ((resume_payload or {}).get("binding") or {}).get("settings")
        if resume_payload is not None
        else None
    )
    values["lr_schedule"], values["warmup_epochs"] = resolve_detection_lr_controls(
        values,
        saved_settings=saved_settings,
        explicit_options=explicit_options,
    )
    device = _resolve_device(str(values["device"]), needs_encoder=True)
    _warn_device(device)
    _apply_cpu_budget(values["cpus"])
    image_root = values.get("input_images_dir")
    train = load_detection_selection(
        values["train_data"], coco_instances=values["coco_instances"],
        image_root=image_root, categories=values["categories"],
        annotations_complete=bool(values.get("assume_annotations_complete")),
        group_column=values.get("group_column"),
        input_bbox_format=values["input_bbox_format"],
    )
    val = load_detection_selection(
        values["val_data"], coco_instances=values["coco_instances"],
        image_root=image_root, categories=(),
        annotations_complete=bool(values.get("assume_annotations_complete")),
        group_column=values.get("group_column"),
        input_bbox_format=values["input_bbox_format"],
        expected_categories=train.categories,
    )
    validate_disjoint_detection_selections(train, val)
    from ...vision.spatial_source import prepare_spatial_source

    with ExitStack() as stack:
        kwargs = _source_kwargs(
            values, device=device, extract_size=values["extract_size"]
        )
        source = stack.enter_context(prepare_spatial_source(**kwargs))
        fusion_recipe = _fusion_recipe(source, values)
        plan = _plan_for_grid(fusion_recipe, _grid_hw(source.contract), values)
        recipe = _recipe(values)
        fit_settings = _training_settings(
            values, source, recipe.to_json(), fusion_recipe, plan, device=device,
        )
        preflight_detection_fit(train, val, source, fit_settings)
        recipe_obj = _recipe(values)
        _preflight_training_geometry(
            train, source, fusion_recipe, plan, recipe_obj
        )
        if resume is not None:
            from .training import validate_detection_resume

            validate_detection_resume(
                resume_payload, train=train, val=val, source=source,
                settings=fit_settings,
                deterministic=bool(values.get("deterministic", False)),
            )

        def validate_metrics(predictions, truth):
            result = compute_detection_metrics(
                predictions, truth,
                settings={
                    "min_score": 0.0, "max_detections": 100,
                    "max_dets": (1, 10, 100), "persistence_floor": 0.0,
                    "prediction_cap": 100, "score_threshold": 0.5,
                    "iou_threshold": 0.5, "diagnostic_max_detections": 100,
                },
            )
            official = result.get("official", result.get("summary", {}))
            return {"ap": official.get("AP"), "ap50": official.get("AP50")}

        from .snapshots import DetectionPersistence
        io_utils.prepare_output_dir(
            out_dir, overwrite=overwrite, allow_existing=bool(resume),
            protected_paths=protected,
        )
        if needs_recover:
            recovered = DetectionPersistence(out_dir).recover()
            if recovered is None or recovered.get("status") != "complete":
                raise ValueError("failed to recover interrupted detection pair")
        effective = {**values, "device": device, "run_id": "detection-run"}
        started = time.monotonic()
        with _RunLog(out_dir, "train", append=bool(resume)):
            _write_log_header(values, effective, "train", command_line, explicit_options)
            persistence = DetectionPersistence(out_dir)
            result = fit_detection(
                train, val, source, settings=fit_settings, out_dir=out_dir,
                persistence=persistence, metrics=validate_metrics,
                resume=resume_payload,
                diagnostics=lambda hist: _write_training_diagnostics(out_dir, list(hist)),
                deterministic=bool(values.get("deterministic", False)),
            )
            csv_path = out_dir / "logs" / "epoch_metrics.detect.csv"
            curves = out_dir / "logs" / "training_curves_detect.pdf"
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                history_rows = list(csv.DictReader(handle))
            _write_final_training_curves(curves, history_rows)
            saved_paths = [result.head_path, result.latest_path]
            saved_paths.extend(
                sorted(out_dir.glob("head_epoch_*.pth"), key=lambda path: path.name)
            )
            saved_paths.extend([
                out_dir / "training_pair.json", csv_path, curves,
            ])
            for path in saved_paths:
                print(f"[Saved] {path}")
            best_record = next(
                (
                    record for record in history_rows
                    if record.get("epoch") == str(result.best_epoch)
                ),
                {},
            )
            selected_key = values["select_by"]
            selected_column = "val_ap" if selected_key == "ap" else "val_ap50"
            selected_raw = best_record.get(selected_column)
            selected_float = (
                float(selected_raw) if selected_raw not in (None, "") else None
            )
            last_record = history_rows[-1] if history_rows else {}
            last_epoch = int(float(last_record.get("epoch", result.best_epoch)))
            last_update = (
                int(float(last_record["optimizer_update"]))
                if last_record.get("optimizer_update") not in (None, "")
                else int(best_record.get("optimizer_update", 0))
            )
            print(f"[Stage] completed in {time.monotonic() - started:.2f}s")
            from ...training.epoch_reporting import format_training_end

            print(format_training_end(
                "Detect",
                status="completed",
                reason=(
                    "early-stop"
                    if last_epoch < int(values["max_epochs"])
                    else "horizon"
                ),
                epoch=last_epoch,
                optimizer_update=last_update,
                selection="monitor",
                monitor=selected_key,
                best_epoch=int(result.best_epoch),
                best_value=selected_float,
            ))
        return result


def run_detect_train(
    request: Mapping[str, Any], *,
    explicit_options: frozenset[str] = frozenset(),
    command_line: str | None = None,
):
    if request.get("resume"):
        from .training import resolve_detect_resume_replay_options

        effective = resolve_detect_resume_replay_options(request, explicit_options)
        request = dict(request)
        for key in ("seed", "deterministic", "batch_size", "num_workers", "device"):
            request[key] = effective[key]
        request["cpus"] = int(effective["cpu_threads"])
    return _run_detect_train_decorated(
        request, explicit_options=explicit_options, command_line=command_line
    )


def _load_prediction_rows(values: Mapping[str, Any]) -> tuple[Any, ...]:
    from .records import DetectionRow

    root = Path(values["input_images_dir"]).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"--input-images-dir is not a directory: {root}")
    entries: list[tuple[str, Path]] = []
    if values.get("input_data") is not None:
        rows_in = []
        with Path(values["input_data"]).open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = set(reader.fieldnames or ())
            if "image" not in columns:
                raise ValueError("prediction CSV needs an 'image' column")
            for row in reader:
                rows_in.append(row)
        seen: set[str] = set()
        for index, row in enumerate(rows_in, start=1):
            reference = str(row.get("image") or "").strip()
            if not reference or Path(reference).is_absolute():
                raise ValueError("prediction image reference must be a nonempty relative path")
            path = (root / reference).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"prediction image reference escapes root: {reference!r}")
            key = str(row.get("id") or "").strip() or Path(reference).as_posix()
            if key in seen:
                raise ValueError(f"prediction selection repeats image key {key!r}")
            seen.add(key)
            entries.append((key, path))
    else:
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES:
                entries.append((path.relative_to(root).as_posix(), path))
        if not entries:
            raise ValueError("--input-images-dir contains no images for prediction")

    rows = []
    for index, (key, path) in enumerate(entries, start=1):
        if not path.is_file():
            raise ValueError(f"missing prediction image: {path}")
        data, snapshot = snapshot_bytes(path)
        try:
            with Image.open(path) as opened:
                rgb = opened.convert("RGB")
                width, height = rgb.size
        except Exception as error:
            raise ValueError(f"unreadable prediction image {path.name}: {error}") from error
        rows.append(DetectionRow(
            image_key=key, image_ref=path.relative_to(root).as_posix(), path=path,
            width=int(width), height=int(height), image_sha256=snapshot.sha256,
            image_snapshot=snapshot, coco_image_id=index,
            annotations=(), identity={"prediction_row": index},
        ))
    return tuple(rows)


def _apply_encoder_binding_to_source(
    source: Any, payload: Mapping[str, Any], fusion_recipe: Any, plan: Any,
) -> dict[str, Any]:
    binding = payload["encoder_binding"]
    expected = _source_encoder_binding(source)
    for key in ("base_checkpoint_sha256", "branch", "architecture_sha256"):
        if binding.get(key) != expected[key]:
            raise ValueError(
                f"source encoder binding {key} differs from the fitted head"
            )
    if int(binding["trainable_blocks"]) == 0:
        return {}
    import torch
    from .training import _freeze_encoder, _tuned_parameters

    if not bool(getattr(source, "online", False)):
        raise ValueError("tuned detection head requires an online checkpoint source")
    tuned = _tuned_parameters(
        source, int(binding["trainable_blocks"]),
        fusion_recipe=fusion_recipe, plan=plan,
    )
    _freeze_encoder(source, tuned)
    expected_names = list(binding["tuned_parameter_names"])
    if sorted(tuned) != sorted(expected_names):
        raise ValueError("head tuned suffix differs from supplied source blocks")
    with torch.no_grad():
        for name, parameter in tuned.items():
            value = payload["tuned_backbone_state"].get(name)
            if value is None:
                raise ValueError(f"head is missing tuned parameter {name!r}")
            parameter.data.copy_(value.to(parameter.device, dtype=parameter.dtype))
            parameter.requires_grad_(False)
    return tuned


def _head_model_payload(head: Mapping[str, Any], source: Any, device: str):
    from .model import DetectionRecipe, build_detector
    from .model_io import validate_head_payload
    from .records import CategoryMap
    from .levels import LevelPlan
    from ...vision.spatial_fusion import SpatialFusion, SpatialFusionRecipe

    payload = validate_head_payload(head)
    recipe = DetectionRecipe.from_json(payload["recipe"])
    fusion_recipe = SpatialFusionRecipe.from_json(payload["fusion_recipe"])
    plan = LevelPlan(
        tuple(payload["level_plan"]["indices"]),
        tuple(tuple(item) for item in payload["level_plan"]["output_grids"]),
        int(payload["level_plan"]["executed_prefix"]),
        dict(payload["level_plan"].get("identity", {})),
    )
    categories = CategoryMap.from_json(payload["categories"])
    import torch

    model = build_detector(
        recipe, fusion_recipe, categories=categories,
        executed_prefix=plan.executed_prefix, device=torch.device(device),
    )
    fusion = SpatialFusion(
        fusion_recipe, executed_prefix=plan.executed_prefix,
    ).to(torch.device(device))
    detector_state = {k: v for k, v in payload["model_state"].items() if not k.startswith("fusion.")}
    fusion_state = {
        k[len("fusion."):]: v for k, v in payload["model_state"].items() if k.startswith("fusion.")
    }
    model.load_state_dict(detector_state, strict=True)
    fusion.load_state_dict(fusion_state, strict=True)
    model.eval()
    fusion.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in fusion.parameters():
        parameter.requires_grad_(False)
    _apply_encoder_binding_to_source(source, payload, fusion_recipe, plan)
    return payload, recipe, fusion_recipe, plan, categories, model, fusion


def _assert_scale_contract(base_contract: Mapping[str, Any], scale_contract: Mapping[str, Any], scale: int) -> None:
    allowed_changed = {"input_hw", "layers", "representations", "model_identity"}
    for key in base_contract:
        if key in allowed_changed:
            continue
        if base_contract.get(key) != scale_contract.get(key):
            raise ValueError(f"TTA scale {scale} source contract differs in {key}")
    base_layers = base_contract.get("layers") or []
    scale_layers = scale_contract.get("layers") or []
    if len(base_layers) != len(scale_layers):
        raise ValueError(f"TTA scale {scale} source layers differ")
    for base_layer, scale_layer in zip(base_layers, scale_layers):
        for key in ("path", "block_index", "channels"):
            if base_layer.get(key) != scale_layer.get(key):
                raise ValueError(f"TTA scale {scale} source layer differs in {key}")
    if list(scale_contract.get("input_hw") or []) != [scale, scale]:
        raise ValueError(f"TTA scale {scale} source did not resolve the requested size")
    base_identity = dict(base_contract.get("model_identity") or {})
    scale_identity = dict(scale_contract.get("model_identity") or {})
    for key in base_identity:
        if key in ("input_hw",):
            continue
        if base_identity.get(key) != scale_identity.get(key):
            raise ValueError(f"TTA scale {scale} model identity differs in {key}")


def _predict_settings(
    values: Mapping[str, Any], fusion_recipe: Any, plan: Any, categories: Any,
    category_indices: tuple[int, ...] | None, *, fusion: Any = None,
    scale_plans: tuple[Any, ...] | None = None,
    scale_sources: tuple[Any, ...] | None = None,
) -> dict[str, Any]:
    settings = {
        "fusion_recipe": fusion_recipe,
        "level_plan": plan,
        "fusion": fusion,
        "min_score": values["min_score"],
        "max_detections": values["max_detections"],
        "nms_iou": values["nms_iou"],
        "category_indices": category_indices,
        "detection_level_policy": values.get("detection_level_policy", "selected"),
        "detection_levels": values.get("detection_levels"),
        "detection_token_budget": values.get("detection_token_budget"),
        "tta_scales": tuple(values["tta_scales"]),
        "num_workers": int(values["num_workers"]),
        "batch_size": int(values["batch_size"]),
        "prefetch": True,
    }
    if scale_plans is not None:
        settings["scale_plans"] = tuple(scale_plans)
    if scale_sources is not None:
        settings["scale_sources"] = tuple(scale_sources)
    return settings


def _load_rgb_for_row(row: Any):
    if row.image_snapshot is not None:
        from ...data.provenance import read_verified_bytes
        import io
        data = read_verified_bytes(row.image_snapshot)
        with Image.open(io.BytesIO(data)) as opened:
            return opened.convert("RGB")
    if row.path is not None:
        with Image.open(row.path) as opened:
            return opened.convert("RGB")
    return None


@deterministic_entry
def run_detect_predict(
    request: Mapping[str, Any], *,
    explicit_options: frozenset[str] = frozenset(),
    command_line: str | None = None,
) -> dict[str, Any]:
    from .artifacts import DetectionProductWriter
    from .model_io import load_detection_head
    from .prediction import iter_predict_detection_batch, preflight_tta_scales
    from .recovery import open_detection_predictions
    from ...utils.progress import progress
    from ...vision.spatial_source import prepare_spatial_source

    values = validate_detect_request("predict", request, explicit_options=explicit_options)
    out_dir = Path(values["out_dir"])
    protected = _input_paths(values)
    overwrite = bool(values.get("overwrite"))
    resume = bool(values.get("resume"))
    try:
        io_utils.check_output_dir(
            out_dir, overwrite=overwrite, allow_existing=resume, protected_paths=protected,
        )
    except (ValueError, OSError, FileExistsError) as error:
        raise ValueError(str(error)) from error
    _apply_cpu_budget(values["cpus"])
    head = load_detection_head(values["head"])
    from .records import CategoryMap
    head_categories = CategoryMap.from_json(head["categories"])
    base_contract = head["feature_contract"]
    base_layers = base_contract.get("layers") or []
    layer_text = ",".join(str(item["path"]) for item in base_layers)
    base_norm = str(base_contract.get("norm", "backbone"))
    branch = str((base_contract.get("model_identity") or {}).get("weight_source", "teacher"))
    needs_encoder = _given(values, "checkpoint")
    device = _resolve_device(str(values["device"]), needs_encoder=needs_encoder)
    _warn_device(device)
    rows = _load_prediction_rows(values)
    if (
        values["save_overlay"] != "none"
        or values["save_object_crops"] != "none"
        or values["save_masked_image"] != "none"
    ):
        from .exports import validate_export_names
        validate_export_names(
            [row.image_key for row in rows],
            save_object_crops=values["save_object_crops"],
            save_masked_image=values["save_masked_image"],
            save_overlay=values["save_overlay"],
        )
    if values["categories"]:
        wanted = tuple(values["categories"])
        if len(set(wanted)) != len(wanted) or not set(wanted) <= set(head_categories.names):
            raise ValueError("--categories must name unique fitted classes")
        category_indices = tuple(head_categories.names.index(name) for name in wanted)
    else:
        category_indices = None
    base_fusion = head["fusion_recipe"]
    from ...vision.spatial_fusion import SpatialFusionRecipe
    fusion_recipe = SpatialFusionRecipe.from_json(base_fusion)

    explicit_sources = explicit_options.intersection(
        {"feature_layers", "feature_layer_preset", "feature_branch", "feature_norm"}
    )
    with ExitStack() as stack:
        if explicit_options.intersection({"feature_layers", "feature_layer_preset"}):
            source_kwargs = _source_kwargs(
                values, layer=None, device=device,
                extract_size=str(base_contract["input_hw"][0]),
            )
        else:
            source_kwargs = _source_kwargs(
                values, layer=layer_text, device=device,
                extract_size=str(base_contract["input_hw"][0]),
            )
        source_kwargs["branch"] = (
            values["feature_branch"] if "feature_branch" in explicit_options else branch
        )
        source_kwargs["feature_norm"] = (
            values["feature_norm"] if "feature_norm" in explicit_options else base_norm
        )
        source = stack.enter_context(prepare_spatial_source(**source_kwargs))
        if source.contract.to_json() != base_contract:
            raise ValueError(
                "supplied feature source contract differs from the fitted head feature contract"
            )
        if explicit_options.intersection({"feature_fusion", "feature_aggregation"}):
            resolved_fusion = _fusion_recipe(source, values).to_json()
            if resolved_fusion != head["fusion_recipe"]:
                raise ValueError(
                    "--feature-fusion/--feature-aggregation differ from the fitted head fusion recipe"
                )
        payload, recipe, fusion_recipe, plan, categories, model, fusion = _head_model_payload(
            head, source, device
        )
        # Per-scale plans and sources derived from the fitted policy.
        plan_policy = dict(plan.identity).get("policy", "selected")
        plan_indices = tuple(plan.indices) if plan_policy == "selected" else None
        plan_budget = dict(plan.identity).get("token_budget") if plan_policy == "budget" else None

        def derive_plan(grid):
            from .levels import plan_detection_levels
            return plan_detection_levels(
                fusion_recipe, tuple(grid), policy=plan_policy,
                indices=plan_indices, token_budget=plan_budget,
            )

        # Preflight TTA before output mutation and construct per-scale sources.
        base_wh = (int(source.contract.input_hw[1]), int(source.contract.input_hw[0]))
        patch_hw = tuple(int(v) for v in source.contract.patch_hw)
        tta_info = preflight_tta_scales(
            values["tta_scales"], base_wh=base_wh, patch_hw=patch_hw,
            fusion_recipe=fusion_recipe, level_policy=plan_policy,
            level_indices=plan_indices, token_budget=plan_budget,
        )
        scale_entries = []
        if values["tta_scales"]:
            if not _given(values, "checkpoint"):
                raise ValueError("multi-scale TTA requires an online checkpoint source")
            for index, scale in enumerate(values["tta_scales"]):
                kwargs = dict(source_kwargs)
                kwargs.update(
                    layer=layer_text, branch=branch, feature_norm=base_norm,
                    extract_size=str(scale),
                )
                scale_source = stack.enter_context(prepare_spatial_source(**kwargs))
                scale_contract = scale_source.contract.to_json()
                _assert_scale_contract(base_contract, scale_contract, int(scale))
                _apply_encoder_binding_to_source(
                    scale_source, payload, fusion_recipe, plan
                )
                grid = _grid_hw(scale_source.contract)
                scale_entries.append((scale_source, derive_plan(grid)))
        # Resolve existing healthy numeric units before opening the writer.
        existing = None
        if resume and out_dir.exists():
            try:
                existing = open_detection_predictions(out_dir)
            except ValueError:
                existing = None
        existing_predictions = dict(existing["predictions"]) if existing is not None else {}
        request_payload = {
            "min_score": float(values["min_score"]),
            "max_detections": int(values["max_detections"]),
            "nms_iou": float(values["nms_iou"]),
            "categories": list(values["categories"]),
            "category_indices": list(category_indices) if category_indices is not None else None,
            "tta_scales": [int(v) for v in values["tta_scales"]],
            "scale_count": int(tta_info["scale_count"]),
            "query_capacity": int(recipe.num_queries),
            "output_bbox_format": values["output_bbox_format"],
            "overlay": values["save_overlay"],
            "persistence_floor": float(values["min_score"]),
            "prediction_cap": int(values["max_detections"]),
        }
        if values["save_object_crops"] != "none":
            request_payload["save_object_crops"] = values["save_object_crops"]
        if values["save_masked_image"] != "none":
            request_payload["save_masked_image"] = values["save_masked_image"]
        model_sha = head["identity"].get("model_sha256") or head["identity"]["semantic_sha256"]
        binding = {
            "operation": "detection-predict",
            "rows": [
                {"image_key": row.image_key, "image_sha256": row.image_sha256,
                 "width": row.width, "height": row.height}
                for row in rows
            ],
            "head_identity": head["identity"],
            "request": request_payload,
            "requested_keys": [row.image_key for row in rows],
        }
        io_utils.prepare_output_dir(
            out_dir, overwrite=overwrite, allow_existing=resume, protected_paths=protected,
        )
        started = time.monotonic()
        with _RunLog(out_dir, "predict", append=resume):
            _write_log_header(
                values, {**values, "device": device}, "predict", command_line, explicit_options,
            )
            writer = DetectionProductWriter(
                out_dir, binding=binding, rows=rows, categories=categories,
                request=request_payload, model_sha256=model_sha,
                model_identity={"model_sha256": model_sha, "semantic_sha256": head["identity"].get("semantic_sha256")},
                overlay_settings={
                    "save_overlay": values["save_overlay"],
                    "save_object_crops": values["save_object_crops"],
                    "save_masked_image": values["save_masked_image"],
                },
                resume=resume, bbox_format=values["output_bbox_format"],
            )
            if resume:
                # Reuse only journal-verified healthy units; damaged units are
                # recomputed while intact siblings skip the encoder.
                existing_predictions = {
                    key: entry[0] for key, entry in writer._numeric.items()
                }
            scale_sources_tuple = tuple(scale_source for scale_source, _ in scale_entries)
            predict_settings = _predict_settings(
                values, fusion_recipe, plan, categories, category_indices,
                fusion=fusion,
                scale_plans=(
                    (plan, *(scale_plan for _, scale_plan in scale_entries))
                    if scale_entries else None
                ),
                scale_sources=scale_sources_tuple if scale_entries else None,
            )
            pending_rows = tuple(
                row for row in rows if existing_predictions.get(row.image_key) is None
            )
            pending_iterator = (
                iter_predict_detection_batch(
                    model, source, pending_rows, settings=predict_settings,
                )
                if pending_rows else iter(())
            )
            failures: dict[str, str] = {}
            for row in progress(rows, desc="Detect predict", unit="image"):
                try:
                    prediction = existing_predictions.get(row.image_key)
                    if prediction is None:
                        try:
                            prediction, pending_error = next(pending_iterator)
                        except StopIteration as error:
                            raise RuntimeError(
                                "batched prediction lost a row result"
                            ) from error
                        if pending_error is not None:
                            raise pending_error
                        if prediction is None:
                            raise RuntimeError("prediction produced no result")
                    writer.write_numeric(prediction)
                    if (
                        values["save_overlay"] != "none"
                        or values["save_object_crops"] != "none"
                        or values["save_masked_image"] != "none"
                    ):
                        rgb = _load_rgb_for_row(row)
                        if rgb is None:
                            raise ValueError("inspection exports require original RGB input")
                        writer.write_exports(prediction, rgb)
                except Exception as error:  # noqa: BLE001 - per-row failure recorded
                    # A failed row must not retain a committed numeric unit or
                    # stale owned exports (including ownership restored from a
                    # prior resumed journal); remove both so manifest/status
                    # consistency holds and a later --resume retries the row.
                    writer.discard_numeric(row.image_key)
                    failures[row.image_key] = str(error)
            failed = len(failures)
            status = "complete" if failed == 0 else ("failed" if failed == len(rows) else "partial")
            manifest = writer.finalize(status, failures)
            print(f"[Summary] requested={manifest['counts']['requested']} success={manifest['counts']['success']} empty={manifest['counts']['empty']} failed={manifest['counts']['failed']}")
            if failures:
                print(
                    f"[Warning] Detect predict: {failed} of {len(rows)} image(s) "
                    "failed; details in prediction_manifest.json"
                )
                for key, reason in list(failures.items())[:3]:
                    print(f"[Warning] Detect predict: {key}: {reason}")
                if failed > 3:
                    print(
                        f"[Warning] Detect predict: {failed - 3} more failed image(s); "
                        "see prediction_manifest.json"
                    )
            seen_directories: set[str] = set()
            for entry in manifest["files"]:
                relative = str(entry["path"])
                if "/" in relative:
                    directory = relative.split("/", 1)[0]
                    if directory not in seen_directories:
                        seen_directories.add(directory)
                        print(f"[Saved] {out_dir / directory}")
                else:
                    print(f"[Saved] {out_dir / relative}")
            print(f"[Saved] {out_dir / 'prediction_manifest.json'}")
            stage_word = "completed" if status == "complete" else status
            print(f"[Stage] {stage_word} in {time.monotonic() - started:.2f}s")
            return {
                "status": manifest["status"],
                "manifest": manifest,
                "counts": manifest["counts"],
                "failures": failures,
                "out_dir": out_dir,
            }


def run_detect_evaluate(
    request: Mapping[str, Any], *,
    explicit_options: frozenset[str] = frozenset(),
    command_line: str | None = None,
):
    from .evaluation import evaluate_detection_product
    from .inputs import load_detection_selection
    from .recovery import open_detection_predictions
    from .records import CategoryMap

    values = validate_detect_request("evaluate", request, explicit_options=explicit_options)
    out_dir = Path(values["out_dir"])
    protected = _input_paths(values)
    overwrite = bool(values["overwrite"])
    try:
        io_utils.check_output_dir(
            out_dir, overwrite=overwrite, protected_paths=protected,
        )
    except (ValueError, OSError, FileExistsError) as error:
        raise ValueError(str(error)) from error
    _apply_cpu_budget(values["cpus"], use_torch=False)
    product = open_detection_predictions(values["predictions"])
    manifest_categories = CategoryMap.from_json(product["manifest"]["categories"])
    truth = load_detection_selection(
        values["truth_data"], coco_instances=values["coco_instances"],
        image_root=None, categories=tuple(values.get("categories") or ()),
        annotations_complete=bool(values.get("assume_annotations_complete")),
        group_column=values.get("group_column"),
        input_bbox_format=values["input_bbox_format"],
        expected_categories=manifest_categories,
    )
    settings = {
        "score_threshold": float(values["score_threshold"]),
        "iou_threshold": float(values["iou_threshold"]),
        "max_dets": tuple(values["max_dets"]),
        "diagnostic_max_detections": int(values["max_detections"]),
        "max_detections": int(values["max_detections"]),
        "persistence_floor": float(product["manifest"].get("request", {}).get("min_score", 0.0)),
        "prediction_cap": int(product["manifest"].get("request", {}).get("max_detections", values["max_detections"])),
    }
    # Validate all metric settings and truth/prediction coverage before output mutation.
    from .metrics import compute_detection_metrics, validate_settings
    validate_settings(settings)
    manifest = product.get("manifest", {})
    request = manifest.get("request", {}) if isinstance(manifest, Mapping) else {}
    requested_keys = manifest.get("requested_keys") if isinstance(manifest, Mapping) else None
    local_settings = dict(settings)
    if isinstance(request, Mapping) and ("scale_count" in request or "tta_scales" in request):
        local_settings.setdefault("scale_count", request.get("scale_count"))
    if requested_keys is not None:
        local_settings["requested_keys"] = tuple(requested_keys)
    local_settings.setdefault(
        "input_identity",
        {
            "model_identity": manifest.get("model_identity", {}) if isinstance(manifest, Mapping) else {},
            "request": request,
            "product_manifest_status": manifest.get("status") if isinstance(manifest, Mapping) else None,
        },
    )
    predictions = product.get("predictions")
    if isinstance(predictions, Mapping):
        ordered_keys = list(requested_keys) if requested_keys is not None else list(predictions)
        missing = [key for key in ordered_keys if key not in predictions]
        if missing:
            raise ValueError(f"missing requested image(s): {missing}")
        predictions_tuple = tuple(predictions[key] for key in ordered_keys)
    else:
        predictions_tuple = tuple(predictions or ())
    compute_detection_metrics(predictions_tuple, truth, settings=local_settings)
    io_utils.prepare_output_dir(
        out_dir, overwrite=overwrite, protected_paths=protected,
    )
    started = time.monotonic()
    with _RunLog(out_dir, "evaluate", append=False):
        _write_log_header(values, values, "evaluate", command_line, explicit_options)
        result = evaluate_detection_product(
            values["predictions"], truth, out_dir=out_dir,
            settings=settings, product_reader=open_detection_predictions,
        )
        official = result.metrics.get("official", result.metrics.get("summary", {}))
        if isinstance(official, Mapping):
            parts = []
            for key in ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"):
                if key in official:
                    value = official[key]
                    parts.append(
                        f"{key}={format(value, '.6g') if isinstance(value, float) else value}"
                    )
            if parts:
                print("[Metrics] Detect evaluate: " + " ".join(parts))
        print(f"[Summary] status={result.metrics.get('status', 'complete')} requested={len(truth.rows)}")
        evaluation_path = out_dir / "evaluation.json"
        for path in result.files:
            if Path(path) == evaluation_path:
                continue
            print(f"[Saved] {path}")
        print(f"[Saved] {evaluation_path}")
        print(f"[Stage] completed in {time.monotonic() - started:.2f}s")
        return result
