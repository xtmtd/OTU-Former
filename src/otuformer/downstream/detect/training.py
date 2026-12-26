"""Detection fitting with shared LR ledger, clipping, EMA and paired persistence."""

from __future__ import annotations

import copy
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
import torch.nn as nn

from ...data.provenance import canonical_digest
from ...downstream.batch_resume import atomic_bytes, json_bytes
from ...training.class_weights import drw_lambda, effective_number_class_weights
from ...training.epoch_reporting import (
    EpochSummary,
    format_epoch_summary,
    format_selection,
    format_training_start,
)
from ...training.lr_ledger import (
    apply_group_lr,
    build_group_lr_state,
    validate_group_lr_state,
    verify_group_lr,
)
from ...vision.spatial_fusion import SpatialFusion, SpatialFusionRecipe
from ...vision.spatial_augmentation import CONSERVATIVE_SPATIAL
from .criterion import detection_losses
from .denoising import build_denoising_inputs, denoising_identity
from .ema import DetectionEMA
from .features import prepare_detection_features
from .levels import LevelPlan
from .model import DetectionBatch, DetectionRecipe, build_detector
from .model_io import (
    head_identity, snapshot_identity, state_sha256,
    validate_snapshot_payload,
)
from .prediction import decode_detections
from .records import DetectionSelection, FitResult
from .targets import build_detection_target

__all__ = [
    "DetectionEMA", "preflight_detection_fit", "fit_detection",
    "clip_owned_gradients",
]

CLIP_NORM = 0.1
EMA_MOMENTUM = 0.9999
EMA_WARMUP_UPDATES = 2000
FIXED_VALIDATION_SETTINGS = {
    "min_score": 0.0,
    "max_detections": 100,
    "no_nms": True,
    "weight_source": "ema",
    "official_iou_type": "bbox",
    "official_max_dets": [1, 10, 100],
}


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    return str(value)


def _row_binding(row: Any) -> dict[str, Any]:
    return {
        "image_key": str(row.image_key),
        "image_ref": _jsonable(getattr(row, "image_ref", None)),
        "width": int(row.width),
        "height": int(row.height),
        "image_sha256": _jsonable(getattr(row, "image_sha256", None)),
        "coco_image_id": _jsonable(getattr(row, "coco_image_id", None)),
        "annotations": _jsonable(list(row.annotations)),
    }


def _fit_binding(
    *, run_id: str, train: DetectionSelection, val: DetectionSelection,
    source: Any, resolved: Mapping[str, Any], contract_payload: Mapping[str, Any],
    recipe: DetectionRecipe, fusion_recipe: SpatialFusionRecipe, plan: LevelPlan,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "train": [_row_binding(row) for row in train.rows],
        "val": [_row_binding(row) for row in val.rows],
        "source": {
            "online": bool(getattr(source, "online", False)),
            "contract_sha256": canonical_digest(_jsonable(contract_payload)),
            "identity": _jsonable(getattr(source, "identity", None)),
        },
        "settings": _jsonable(dict(resolved)),
        "recipe_sha256": canonical_digest(_jsonable(recipe.to_json())),
        "fusion_recipe_sha256": canonical_digest(_jsonable(fusion_recipe.to_json())),
        "level_plan_sha256": canonical_digest(_jsonable(_plan_payload(plan))),
    }


def _resolve_encoder_base_binding(source: Any, settings: Mapping[str, Any]) -> dict[str, Any]:
    base_binding = dict(settings.get("encoder_binding") or {})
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
    architecture_source = model_identity or {
        "architecture": identity.get("model_name", "unknown")
    }
    base_binding.setdefault("base_checkpoint_sha256", str(checkpoint_sha))
    base_binding.setdefault(
        "branch",
        str(identity.get("branch") or model_identity.get("weight_source") or "teacher"),
    )
    base_binding.setdefault(
        "architecture_sha256", canonical_digest(_jsonable(architecture_source))
    )
    return base_binding


def _resolve_recipe(value: Any) -> DetectionRecipe:
    if isinstance(value, DetectionRecipe):
        return value
    if value is None:
        return DetectionRecipe(
            hidden_dim=8, encoder_layers=1, decoder_layers=1, heads=2,
            ffn_dim=16, rpe_hidden_dim=4, num_queries=20, one_to_many_queries=60,
            cdn_num_denoising=4,
        )
    if isinstance(value, Mapping):
        return DetectionRecipe.from_json(value)
    raise ValueError("detection_recipe must be DetectionRecipe or JSON mapping")


def _resolve_fusion(value: Any) -> SpatialFusionRecipe:
    if isinstance(value, SpatialFusionRecipe):
        return value
    if isinstance(value, Mapping):
        return SpatialFusionRecipe.from_json(value)
    if value is None:
        from ...vision.spatial_fusion import resolve_spatial_fusion

        return resolve_spatial_fusion(
            ("blocks.11",), (8,), kind="single-stage", aggregation=None
        )
    raise ValueError("fusion_recipe must be SpatialFusionRecipe or JSON mapping")


def _resolve_plan(value: Any) -> LevelPlan:
    if isinstance(value, LevelPlan):
        return value
    if isinstance(value, Mapping):
        return LevelPlan(
            tuple(value["indices"]),
            tuple(tuple(item) for item in value["output_grids"]),
            int(value["executed_prefix"]),
            dict(value.get("identity", {})),
        )
    if value is None:
        return LevelPlan((0,), ((4, 4),), 1, {})
    raise ValueError("level_plan must be LevelPlan or JSON mapping")


def _plan_payload(plan: LevelPlan) -> dict[str, Any]:
    return {
        "indices": list(plan.indices),
        "output_grids": [list(item) for item in plan.output_grids],
        "executed_prefix": int(plan.executed_prefix),
        "identity": dict(plan.identity),
    }


def _resolve_settings(settings: Mapping[str, Any], *, source: Any) -> dict[str, Any]:
    if not isinstance(settings, Mapping):
        raise ValueError("fit settings must be a mapping")
    lr = _finite_number(settings.get("learning_rate", 1e-4), "learning_rate")
    if lr <= 0:
        raise ValueError("learning_rate must be positive")
    weight_decay = _finite_number(settings.get("weight_decay", 1e-4), "weight_decay")
    if weight_decay < 0:
        raise ValueError("weight_decay must be non-negative")
    max_epochs = _positive_int(settings.get("max_epochs", 50), "max_epochs")
    schedule = settings.get("lr_schedule", settings.get("lr_schedule_state", "constant"))
    if schedule not in ("constant", "cosine"):
        raise ValueError("lr_schedule must be constant or cosine")
    warmup = _finite_number(settings.get("warmup_epochs", 0.0), "warmup_epochs")
    if warmup < 0:
        raise ValueError("warmup_epochs must be non-negative")
    if warmup > 0 and schedule == "constant":
        raise ValueError("warmup_epochs is active only with cosine schedule")
    trainable = settings.get("trainable_blocks", 0)
    if isinstance(trainable, bool) or not isinstance(trainable, int) or trainable < 0:
        raise ValueError("trainable_blocks must be a non-negative integer")
    augmentation = settings.get("augmentation", "none")
    if augmentation not in ("none", "conservative"):
        raise ValueError("augmentation must be none or conservative")
    long_tail = settings.get("long_tail", "none")
    if long_tail not in ("none", "cb-drw"):
        raise ValueError("long_tail must be none or cb-drw")
    online = bool(getattr(source, "online", False))
    if not online and (augmentation != "none" or trainable != 0):
        raise ValueError("fixed spatial source rejects augmentation and encoder tuning")
    if trainable > 0 and not online:
        raise ValueError("positive trainable_blocks requires an online source")
    if online and trainable > 0:
        fusion = _resolve_fusion(settings.get("fusion_recipe"))
        plan = _resolve_plan(settings.get("level_plan"))
        selected, last = _reachable_tuned_blocks(fusion, plan, int(trainable))
        if hasattr(source, "_prepared"):
            from ...vision.spatial_source import block_names
            names = block_names(source)
            if last >= len(names):
                raise ValueError(
                    f"consumed feature block blocks.{last} is beyond encoder blocks"
                )
    backbone_lr = settings.get("backbone_learning_rate")
    backbone_lr = lr / 10.0 if backbone_lr is None else _finite_number(backbone_lr, "backbone_learning_rate")
    if backbone_lr <= 0:
        raise ValueError("backbone_learning_rate must be positive")
    select_by = settings.get("select_by", "ap")
    if select_by not in ("ap", "ap50"):
        raise ValueError("select_by must be ap or ap50")
    patience = settings.get("early_stopping_patience")
    if patience is not None:
        patience = _positive_int(patience, "early_stopping_patience")
    batch_size = _positive_int(settings.get("batch_size", 32), "batch_size")
    save_every = _positive_int(settings.get("save_every_epochs", 10), "save_every_epochs")
    seed = settings.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    device = str(settings.get("device", "cpu")).lower()
    if device not in ("cpu", "cuda", "mps"):
        raise ValueError("device must be cpu, cuda, or mps")
    num_workers = settings.get("num_workers", 0)
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers must be a non-negative integer")
    cb_start = _finite_number(settings.get("cb_drw_start_fraction", 0.2), "cb_drw_start_fraction")
    cb_ramp = _finite_number(settings.get("cb_drw_ramp_fraction", 0.1), "cb_drw_ramp_fraction")
    if not 0.0 <= cb_start <= 1.0 or not 0.0 <= cb_ramp <= 1.0:
        raise ValueError("CB-DRW fractions must lie in [0,1]")
    if cb_start + cb_ramp > 1.0 + 1e-9:
        raise ValueError("CB-DRW start + ramp fractions must not exceed 1")
    resolved = {
        "learning_rate": lr, "weight_decay": weight_decay, "max_epochs": max_epochs,
        "lr_schedule": schedule, "warmup_epochs": warmup,
        "trainable_blocks": int(trainable), "augmentation": augmentation,
        "long_tail": long_tail, "backbone_learning_rate": backbone_lr,
        "select_by": select_by, "early_stopping_patience": patience,
        "batch_size": batch_size, "save_every_epochs": save_every,
        "seed": int(seed), "device": device, "num_workers": int(num_workers),
        "cb_drw_start_fraction": cb_start, "cb_drw_ramp_fraction": cb_ramp,
        "online": online, "clip_norm": CLIP_NORM,
        "ema_momentum": EMA_MOMENTUM, "ema_warmup_updates": EMA_WARMUP_UPDATES,
    }
    return resolved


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


def _class_counts(selection: DetectionSelection) -> list[int]:
    selected = set(selection.categories.source_ids)
    counts = [0] * selection.categories.class_count
    for row in selection.rows:
        for annotation in row.annotations:
            if _annotation_ignored(annotation):
                continue
            category_id = annotation.get("category_id")
            if category_id not in selected:
                continue
            counts[selection.categories.source_ids.index(category_id)] += 1
    return counts


def _consumed_source_layers(
    fusion_recipe: SpatialFusionRecipe, plan: LevelPlan
) -> tuple[str, ...]:
    if fusion_recipe.kind == "single-stage":
        if fusion_recipe.aggregation == "per-layer":
            layers = tuple(fusion_recipe.layers[:1])
        else:
            layers = tuple(fusion_recipe.layers)
    else:
        prefix = int(plan.executed_prefix)
        if not 1 <= prefix <= len(fusion_recipe.execution_order):
            raise ValueError("executed fusion prefix is out of range")
        indices = sorted(
            fusion_recipe.execution_order[:prefix],
            key=lambda index: int(fusion_recipe.layers[index].split(".")[-1]),
        )
        layers = tuple(fusion_recipe.layers[index] for index in indices)
    for layer in layers:
        parts = str(layer).split(".")
        if len(parts) != 2 or parts[0] != "blocks" or not parts[1].isdigit():
            raise ValueError(
                f"feature layer {layer!r} is not a complete blocks.<index> path"
            )
    return layers


def _reachable_tuned_blocks(
    fusion_recipe: SpatialFusionRecipe, plan: LevelPlan, count: int
) -> tuple[list[int], int]:
    if count < 0:
        raise ValueError("trainable_blocks must be non-negative")
    consumed = _consumed_source_layers(fusion_recipe, plan)
    indices = [int(layer.split(".")[-1]) for layer in consumed]
    last = max(indices)
    if count > last + 1:
        raise ValueError(
            f"trainable_blocks={count} exceeds reachable consumed suffix "
            f"ending at blocks.{last}"
        )
    return list(range(last - count + 1, last + 1)), last


def preflight_detection_fit(
    train: DetectionSelection,
    val: DetectionSelection,
    source: Any,
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(train, DetectionSelection) or not isinstance(val, DetectionSelection):
        raise ValueError("train and val must be DetectionSelection")
    if not train.rows or not val.rows:
        raise ValueError("train and val selections must be nonempty")
    if train.categories != val.categories:
        raise ValueError("train and val category maps differ")
    resolved = _resolve_settings(settings, source=source)
    counts = _class_counts(train)
    if resolved["long_tail"] == "cb-drw" and any(value <= 0 for value in counts):
        raise ValueError("cb-drw requires eligible training objects for every selected class")
    resolved["class_counts"] = counts
    resolved["train_rows"] = len(train.rows)
    resolved["val_rows"] = len(val.rows)
    resolved["updates_per_epoch"] = math.ceil(len(train.rows) / resolved["batch_size"])
    return resolved


def _compose_state(detector_state: Mapping[str, Any], fusion_state: Mapping[str, Any]):
    state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in detector_state.items()
    }
    for name, tensor in fusion_state.items():
        state[f"fusion.{name}"] = tensor.detach().cpu().clone()
    return state


def _split_state(state: Mapping[str, Any]):
    detector = {k: v for k, v in state.items() if not k.startswith("fusion.")}
    fusion = {k[len("fusion."):]: v for k, v in state.items() if k.startswith("fusion.")}
    return detector, fusion


def _tuned_parameters(
    source: Any,
    count: int,
    *,
    fusion_recipe: SpatialFusionRecipe,
    plan: LevelPlan,
) -> dict[str, nn.Parameter]:
    if count == 0:
        return {}
    online = bool(getattr(source, "online", False))
    if not online:
        raise ValueError("tuned suffix requires an online source")
    selected_indices, last = _reachable_tuned_blocks(fusion_recipe, plan, count)
    selected_names = {f"blocks.{index}" for index in selected_indices}
    if hasattr(source, "tuned_parameters") and callable(source.tuned_parameters):
        provided = source.tuned_parameters(count)
        if not isinstance(provided, Mapping):
            raise ValueError("source.tuned_parameters must return a mapping")
        result = {}
        for name, parameter in provided.items():
            name = str(name)
            if not isinstance(parameter, nn.Parameter):
                raise ValueError("tuned suffix entries must be Parameters")
            if not any(name == block or name.startswith(block + ".") for block in selected_names):
                raise ValueError(
                    f"tuned parameter {name!r} is outside reachable consumed suffix "
                    f"{sorted(selected_names)}"
                )
            result[name] = parameter
        if not result:
            raise ValueError("tuned suffix must expose at least one parameter")
        return result
    encoder = getattr(getattr(source, "_prepared", None), "encoder", None)
    if encoder is None:
        encoder = getattr(source, "encoder", None)
    if encoder is None:
        raise ValueError("online source has no encoder for tuned suffix")
    backbone = getattr(encoder, "backbone", encoder)
    blocks = getattr(backbone, "blocks", None)
    if blocks is None:
        raise ValueError("encoder backbone has no blocks for tuned suffix")
    if last >= len(blocks):
        raise ValueError(
            f"consumed feature block blocks.{last} is beyond encoder blocks"
        )
    result_map: dict[str, nn.Parameter] = {}
    for name, parameter in encoder.named_parameters():
        for index in selected_indices:
            marker = f"blocks.{index}."
            position = name.find(marker)
            if position >= 0:
                suffix = name[position + len(marker):]
                result_map[f"blocks.{index}.{suffix}"] = parameter
    if not result_map:
        raise ValueError("tuned suffix blocks expose no parameters")
    return result_map

def _freeze_encoder(source: Any, tuned: Mapping[str, nn.Parameter]) -> None:
    if hasattr(source, "parameters") and callable(source.parameters):
        for parameter in source.parameters():
            if isinstance(parameter, nn.Parameter):
                parameter.requires_grad_(False)
    encoder = getattr(getattr(source, "_prepared", None), "encoder", None)
    if encoder is None:
        encoder = getattr(source, "encoder", None)
    if encoder is None:
        return
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    for parameter in tuned.values():
        parameter.requires_grad_(True)
    encoder.eval()


def _encode_rng_state(
    device: torch.device, loader: torch.Tensor | None = None
) -> dict[str, Any]:
    from otuformer.utils.reproducibility import loader_generator

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state().tolist()
    if device.type == "cpu":
        device_state = torch_state
    elif device.type == "mps":
        device_state = torch.mps.get_rng_state().cpu().tolist()
    elif device.type == "cuda":
        device_state = torch.cuda.get_rng_state(device).cpu().tolist()
    else:
        raise ValueError("unsupported device replay state")
    return {
        "python": {"version": python_state[0], "state": list(python_state[1]), "gauss": python_state[2]},
        "numpy": {
            "name": str(numpy_state[0]),
            "keys": np.asarray(numpy_state[1]).tolist(),
            "pos": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": {"state": torch_state},
        "device": {"kind": str(device.type), "state": device_state},
        "loader": (
            loader
            if loader is not None
            else loader_generator(0).get_state().clone()
        ),
    }


def _decode_rng_state(state: Mapping[str, Any], device: torch.device) -> None:
    if not isinstance(state, Mapping) or not {"python", "numpy", "torch_cpu", "device"} <= set(state) or set(state) - {"python", "numpy", "torch_cpu", "device", "loader"}:
        raise ValueError("rng_state is incomplete")
    if "loader" in state:
        from otuformer.utils.reproducibility import validate_loader_rng_state

        validate_loader_rng_state(state["loader"], label="detection rng_state.loader")
    py = state["python"]
    random.setstate((int(py["version"]), tuple(int(v) for v in py["state"]), py["gauss"]))
    ns = state["numpy"]
    np.random.set_state((
        ns["name"], np.asarray(ns["keys"], dtype=np.uint32), int(ns["pos"]),
        int(ns["has_gauss"]), float(ns["cached_gaussian"]),
    ))
    torch_cpu = torch.tensor(state["torch_cpu"]["state"], dtype=torch.uint8)
    torch.set_rng_state(torch_cpu)
    saved_device = state["device"]
    if not isinstance(saved_device, Mapping) or set(saved_device) != {"kind", "state"}:
        raise ValueError("unsupported device replay state")
    if saved_device.get("kind") != device.type:
        raise ValueError(
            f"device replay state {saved_device.get('kind')!r} does not match "
            f"resolved device {device.type!r}"
        )
    saved_state = torch.tensor(saved_device["state"], dtype=torch.uint8)
    if device.type == "cpu":
        torch.set_rng_state(saved_state)
    elif device.type == "mps":
        torch.mps.set_rng_state(saved_state)
    elif device.type == "cuda":
        torch.cuda.set_rng_state(saved_state, device)
    else:
        raise ValueError("unsupported device replay state")


def _device_generator(device: torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(int(seed))


def resolve_detect_resume_replay_options(
    request: Mapping[str, Any],
    explicit: frozenset[str] | set[str],
) -> dict[str, Any]:
    """Inherit/validate detection resume replay state before decoration."""
    from ...utils.device import resolve_device
    from ...utils.reproducibility import (
        inherit_replay_options,
        isolated_rng,
        make_reproducibility_settings,
        resolve_deterministic_device,
        validate_resume_reproducibility,
    )

    path = Path(request["resume"])
    out_dir_value = request.get("out_dir")
    try:
        if out_dir_value not in (None, ""):
            from .runtime import _preview_resume_snapshot

            payload, _ = _preview_resume_snapshot(path, Path(out_dir_value))
        else:
            payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(f"cannot resume from {path}: {exc}") from exc
    payload = validate_snapshot_payload(payload)
    requested = {
        "seed": int(request.get("seed", 42)),
        "deterministic": bool(request.get("deterministic", False)),
        "batch_size": int(request.get("batch_size", 32)),
        "num_workers": int(request.get("num_workers", 0) or 0),
        "device": str(request.get("device") or "auto"),
        "cpu_threads": (
            int(request.get("cpus", 0))
            if int(request.get("cpus", 0)) > 0
            else torch.get_num_threads()
        ),
    }
    effective = inherit_replay_options(
        payload.get("reproducibility"),
        requested=requested,
        explicit=explicit,
    )
    resolved_device = (
        resolve_deterministic_device(effective["device"])
        if effective["deterministic"]
        else resolve_device(str(effective["device"]))
    )
    current = make_reproducibility_settings(
        seed=int(effective["seed"]),
        deterministic=bool(effective["deterministic"]),
        backend=resolved_device.type,
        batch_size=int(effective["batch_size"]),
        num_workers=int(effective["num_workers"]),
        cpu_threads=int(effective["cpu_threads"]),
    )
    validate_resume_reproducibility(
        payload.get("reproducibility"),
        payload["rng_state"].get("loader"),
        current_settings=current,
        label="detect resume",
    )
    with isolated_rng(resolved_device):
        _decode_rng_state(payload["rng_state"], resolved_device)
    return {**effective, "backend": resolved_device.type}


def _cpu_copy(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, Mapping):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    return copy.deepcopy(value)


def _epoch_order(count: int, seed: int, epoch: int) -> list[int]:
    values = list(range(count))
    random.Random(int(seed) * 100003 + int(epoch)).shuffle(values)
    return values


def _build_targets(rows, categories, levels_per_row):
    targets = []
    view_whs = []
    for row, levels in zip(rows, levels_per_row):
        trace = levels[0].trace
        targets.append(build_detection_target(row, categories, trace))
        view_whs.append((int(trace.view_wh[0]), int(trace.view_wh[1])))
    return tuple(targets), tuple(view_whs)


def _class_weights(resolved, counts, *, completed_updates, total_updates):
    if resolved["long_tail"] == "none":
        return None
    target = effective_number_class_weights(counts)
    lam = drw_lambda(
        int(completed_updates), int(total_updates),
        fractions=(resolved["cb_drw_start_fraction"], resolved["cb_drw_ramp_fraction"]),
    )
    weights = 1.0 + lam * (target - 1.0)
    count_tensor = torch.as_tensor(counts, dtype=torch.float64)
    mean = float((weights.double() * count_tensor).sum() / count_tensor.sum())
    if mean > 0:
        weights = weights / mean
    return weights.float()


def _log_event(message: str) -> None:
    import sys

    from tqdm import tqdm

    with tqdm.external_write_mode(file=sys.stderr):
        print(message)


def _log_number(value: Any) -> str:
    if value is None:
        return "none"
    if isinstance(value, float):
        return format(value, ".6g")
    return str(value)


def _predict_validation(
    model_ema, fusion_ema, source, rows, recipe, fusion_recipe, plan, categories,
    num_workers=0, device=None, desc="Detect validation", *,
    grid_cache=None, cache_batch_size: int = 8,
):
    from ...utils.progress import progress

    predictions = []
    with torch.no_grad():
        for row in progress(rows, desc=desc, unit="image", leave=False):
            levels = prepare_detection_features(
                source, (row,), recipe=fusion_recipe, plan=plan,
                requires_grad=False, fusion=fusion_ema,
                num_workers=int(num_workers), device=device,
                grid_cache=grid_cache, cache_batch_size=cache_batch_size,
            )
            output = model_ema(
                DetectionBatch(rows=(row,), levels=(levels[0],), targets=None)
            )
            predictions.append(
                decode_detections(
                    output.one_to_one[-1], row, levels[0][0].trace,
                    min_score=0.0, max_detections=100, scale_index=0,
                )
            )
    return tuple(predictions)


_ONE_TO_ONE_COMPONENT = re.compile(r"^one_to_one_(\d+)_(vfl|bbox|giou)$")


def _epoch_loss_record(component_sums: Mapping[str, float], count: int) -> dict[str, float]:
    denom = max(1, int(count))
    values = {name: float(total) / denom for name, total in component_sums.items()}
    vfl = sum(value for name, value in values.items() if name.endswith("_vfl") or name == "vfl")
    l1 = sum(value for name, value in values.items() if name.endswith("_bbox") or name == "bbox")
    giou = sum(value for name, value in values.items() if name.endswith("_giou") or name == "giou")
    proposal = sum(value for name, value in values.items() if name.startswith("proposal_"))
    one_to_many = sum(value for name, value in values.items() if name.startswith("one_to_many_"))
    denoising = sum(value for name, value in values.items() if name.startswith("denoising_"))
    one_layers: dict[int, float] = {}
    for name, value in values.items():
        match = _ONE_TO_ONE_COMPONENT.match(name)
        if match:
            layer = int(match.group(1))
            one_layers[layer] = one_layers.get(layer, 0.0) + value
    one_to_one = sum(one_layers.values())
    if one_layers:
        final_layer = max(one_layers)
        auxiliary = sum(value for layer, value in one_layers.items() if layer != final_layer)
    else:
        auxiliary = 0.0
    loss = values.get("loss", vfl + l1 + giou)
    return {
        "loss": loss,
        "vfl": vfl,
        "l1": l1,
        "giou": giou,
        "proposal_loss": proposal,
        "one_to_one_loss": one_to_one,
        "one_to_many_loss": one_to_many,
        "auxiliary_loss": auxiliary,
        "denoising_loss": denoising,
    }


def clip_owned_gradients(grads: list[torch.Tensor], *, max_norm: float = CLIP_NORM) -> float:
    """Validate and clip all unique optimizer-owned gradients in place."""
    if not math.isfinite(float(max_norm)) or max_norm <= 0:
        raise ValueError("max_norm must be positive and finite")
    for grad in grads:
        if not bool(torch.isfinite(grad).all()):
            raise ValueError("non-finite detection gradient")
    total_norm = math.sqrt(sum(float(grad.detach().pow(2).sum()) for grad in grads))
    if not math.isfinite(total_norm):
        raise ValueError("non-finite gradient norm")
    if total_norm > max_norm:
        coefficient = max_norm / (total_norm + 1e-6)
        for grad in grads:
            grad.mul_(coefficient)
    return total_norm


def validate_detection_resume(
    resume: Mapping[str, Any], *, train: DetectionSelection,
    val: DetectionSelection, source: Any, settings: Mapping[str, Any],
    deterministic: bool = False,
) -> Mapping[str, Any]:
    """Validate a snapshot construction/binding before any output mutation."""
    resolved = preflight_detection_fit(train, val, source, settings)
    recipe = _resolve_recipe(settings.get("detection_recipe"))
    fusion_recipe = _resolve_fusion(settings.get("fusion_recipe"))
    plan = _resolve_plan(settings.get("level_plan"))
    from ...vision.features import FeatureContract

    if settings.get("feature_contract") is not None:
        contract_payload = dict(settings["feature_contract"])
    else:
        source_contract = getattr(source, "contract", None)
        if source_contract is None or not hasattr(source_contract, "to_json"):
            raise ValueError("fit needs feature_contract or a source.contract")
        contract_payload = source_contract.to_json()
    FeatureContract.from_json(contract_payload)
    run_id = str(settings.get("run_id", "detection-run"))
    binding = _fit_binding(
        run_id=run_id, train=train, val=val, source=source,
        resolved=resolved, contract_payload=contract_payload,
        recipe=recipe, fusion_recipe=fusion_recipe, plan=plan,
    )
    tuned_preview_names = list(_tuned_parameters(
        source, resolved["trainable_blocks"],
        fusion_recipe=fusion_recipe, plan=plan,
    ))
    payload = validate_snapshot_payload(resume)
    from ...utils.reproducibility import (
        make_reproducibility_settings,
        validate_resume_reproducibility,
    )

    current_reproducibility = make_reproducibility_settings(
        seed=int(resolved["seed"]),
        deterministic=bool(deterministic),
        backend=str(resolved["device"]),
        batch_size=int(resolved["batch_size"]),
        num_workers=int(resolved["num_workers"]),
        cpu_threads=torch.get_num_threads(),
    )
    validate_resume_reproducibility(
        payload.get("reproducibility"),
        payload["rng_state"].get("loader"),
        current_settings=current_reproducibility,
        label="detect resume",
    )
    from ...utils.reproducibility import isolated_rng

    target_device = torch.device(str(resolved["device"]))
    with isolated_rng(target_device):
        _decode_rng_state(payload["rng_state"], target_device)
    if payload["run_id"] != run_id:
        raise ValueError("resume run_id differs from fit binding")
    if (
        canonical_digest(_jsonable(payload["binding"]))
        != canonical_digest(_jsonable(binding))
    ):
        raise ValueError("resume binding differs from current fit controls/data")
    if (
        payload["recipe"] != recipe.to_json()
        or payload["categories"] != train.categories.to_json()
        or canonical_digest(_jsonable(payload["feature_contract"]))
        != canonical_digest(_jsonable(contract_payload))
        or payload["fusion_recipe"] != fusion_recipe.to_json()
        or payload["level_plan"] != _plan_payload(plan)
    ):
        raise ValueError("resume snapshot construction differs from fit")
    resume_binding = dict(payload["encoder_binding"])
    expected_binding = _resolve_encoder_base_binding(source, settings)
    if (
        resume_binding.get("trainable_blocks") != resolved["trainable_blocks"]
        or list(resume_binding.get("tuned_parameter_names", [])) != tuned_preview_names
        or resume_binding.get("base_checkpoint_sha256") != expected_binding["base_checkpoint_sha256"]
        or resume_binding.get("branch") != expected_binding["branch"]
        or resume_binding.get("architecture_sha256") != expected_binding["architecture_sha256"]
    ):
        raise ValueError("resume snapshot encoder binding differs from fit")
    return payload


def fit_detection(
    train: DetectionSelection,
    val: DetectionSelection,
    source: Any,
    *,
    settings: Mapping[str, Any],
    out_dir: Path,
    persistence: Any,
    metrics: Callable[[tuple[Any, ...], DetectionSelection], Mapping[str, float | None]],
    resume: Mapping[str, Any] | None = None,
    diagnostics: Callable[[list[Mapping[str, Any]]], None] | None = None,
    deterministic: bool = False,
) -> FitResult:
    resolved = preflight_detection_fit(train, val, source, settings)
    out_dir = Path(out_dir)
    recipe = _resolve_recipe(settings.get("detection_recipe"))
    fusion_recipe = _resolve_fusion(settings.get("fusion_recipe"))
    plan = _resolve_plan(settings.get("level_plan"))
    from ...vision.features import FeatureContract

    if settings.get("feature_contract") is not None:
        contract_payload = dict(settings["feature_contract"])
    else:
        source_contract = getattr(source, "contract", None)
        if source_contract is None or not hasattr(source_contract, "to_json"):
            raise ValueError("fit needs feature_contract or a source.contract")
        contract_payload = source_contract.to_json()
    FeatureContract.from_json(contract_payload)
    run_id = str(settings.get("run_id", "detection-run"))
    binding = _fit_binding(
        run_id=run_id, train=train, val=val, source=source,
        resolved=resolved, contract_payload=contract_payload,
        recipe=recipe, fusion_recipe=fusion_recipe, plan=plan,
    )
    resume_payload = None
    tuned_preview = _tuned_parameters(
        source, resolved["trainable_blocks"],
        fusion_recipe=fusion_recipe, plan=plan,
    )
    resume_payload = (
        validate_detection_resume(
            resume, train=train, val=val, source=source, settings=settings,
            deterministic=deterministic,
        )
        if resume is not None
        else None
    )
    from ...utils.reproducibility import (
        loader_generator,
        make_reproducibility_settings,
    )

    current_reproducibility = make_reproducibility_settings(
        seed=int(resolved["seed"]),
        deterministic=bool(deterministic),
        backend=str(resolved["device"]),
        batch_size=int(resolved["batch_size"]),
        num_workers=int(resolved["num_workers"]),
        cpu_threads=torch.get_num_threads(),
    )
    saved_loader_state = (
        resume_payload["rng_state"].get("loader")
        if resume_payload is not None
        else None
    )
    loader_rng = loader_generator(
        int(resolved["seed"]), state=saved_loader_state
    )
    if resume_payload is not None:
        cursor = resume_payload["cursor"]
        stopping_state = resume_payload["stopping"]
        patience = resolved["early_stopping_patience"]
        nonimproving = stopping_state.get("nonimproving_epochs")
        stopped_early = (
            patience is not None
            and isinstance(nonimproving, int)
            and not isinstance(nonimproving, bool)
            and nonimproving >= patience
        )
        if int(cursor["epoch"]) >= int(resolved["max_epochs"]) or stopped_early:
            if diagnostics is not None:
                diagnostics(copy.deepcopy(list(resume_payload["history"])))
            best_head = resume_payload["best_head"]
            if not isinstance(best_head, Mapping) or not isinstance(
                best_head.get("selection"), Mapping
            ):
                raise ValueError("completed resume snapshot lacks selected best head")
            return FitResult(
                head_path=out_dir / "head.pth",
                latest_path=out_dir / "head_latest.pth",
                best_epoch=int(best_head["selection"]["epoch"]),
                stop_reason="early-stop" if stopped_early else "horizon",
            )

    device = torch.device(resolved["device"])
    torch.manual_seed(resolved["seed"])
    if device.type == "mps":
        torch.mps.manual_seed(resolved["seed"])
    elif device.type == "cuda":
        torch.cuda.manual_seed_all(resolved["seed"])
    random.seed(resolved["seed"])
    np.random.seed(resolved["seed"])
    model = build_detector(
        recipe, fusion_recipe, categories=train.categories,
        executed_prefix=plan.executed_prefix, device=device,
    )
    fusion = SpatialFusion(fusion_recipe, executed_prefix=plan.executed_prefix).to(device)
    tuned = tuned_preview
    _freeze_encoder(source, tuned)
    for parameter in tuned.values():
        parameter.requires_grad_(True)
    tuned_live = {name: parameter for name, parameter in tuned.items()}
    tuned_names = list(tuned_live)
    tuned_snapshot_live = {name: p.detach().cpu().clone() for name, p in tuned_live.items()}
    grid_cache = (
        {}
        if bool(getattr(source, "online", False))
        and not tuned_names
        and resolved["augmentation"] == "none"
        else None
    )
    cache_batch_size = int(resolved["batch_size"])
    ema_detector = DetectionEMA(
        model, momentum=resolved["ema_momentum"], warmup_updates=resolved["ema_warmup_updates"]
    )
    ema_fusion = DetectionEMA(
        fusion, momentum=resolved["ema_momentum"], warmup_updates=resolved["ema_warmup_updates"]
    )
    ema_tuned = {name: tensor.clone() for name, tensor in tuned_snapshot_live.items()}

    base_binding = _resolve_encoder_base_binding(source, settings)
    base_binding.update({
        "trainable_blocks": resolved["trainable_blocks"],
        "tuned_parameter_names": list(tuned_names),
        "tuned_state_sha256": state_sha256(tuned_snapshot_live),
    })
    encoder_binding = base_binding

    head_params = [
        (name, parameter) for name, parameter in model.named_parameters()
    ] + [
        ("fusion." + name, parameter) for name, parameter in fusion.named_parameters()
    ]
    param_groups_plan = [{
        "name": "head",
        "parameter_names": [name for name, _ in head_params],
        "base_lr": float(resolved["learning_rate"]),
    }]
    optimizer_groups = [{
        "params": [parameter for _, parameter in head_params],
        "lr": float(resolved["learning_rate"]),
        "weight_decay": float(resolved["weight_decay"]),
    }]
    if tuned_names:
        param_groups_plan.append({
            "name": "backbone",
            "parameter_names": list(tuned_names),
            "base_lr": float(resolved["backbone_learning_rate"]),
        })
        optimizer_groups.append({
            "params": [tuned_live[name] for name in tuned_names],
            "lr": float(resolved["backbone_learning_rate"]),
            "weight_decay": float(resolved["weight_decay"]),
        })
    optimizer = torch.optim.AdamW(
        optimizer_groups, lr=float(resolved["learning_rate"]),
        betas=(0.9, 0.999), eps=1e-8,
        weight_decay=float(resolved["weight_decay"]),
    )
    updates_per_epoch = resolved["updates_per_epoch"]
    lr_schedule = "constant" if resolved["lr_schedule"] == "constant" else "warmup-cosine"
    lr_state = build_group_lr_state(
        param_groups_plan, schedule=lr_schedule,
        updates_per_epoch=updates_per_epoch, max_epochs=resolved["max_epochs"],
        warmup_epochs=resolved["warmup_epochs"],
    )
    total_updates = resolved["max_epochs"] * updates_per_epoch
    counts = resolved["class_counts"]
    history = []
    stopping = {
        "selected_epoch": None, "selected_metric": resolved["select_by"],
        "best_metric_value": None, "nonimproving_epochs": 0,
    }
    cursor = {"epoch": 0, "next_batch": 0, "optimizer_update": 0}
    best_head = None
    best_metric = None
    best_epoch = None
    sampler_next = _epoch_order(len(train.rows), resolved["seed"], 1)
    denoising_state = {
        "recipe": {
            "cdn_num_denoising": int(recipe.cdn_num_denoising),
            "cdn_label_noise_ratio": float(recipe.cdn_label_noise_ratio),
            "cdn_box_noise_scale": float(recipe.cdn_box_noise_scale),
            "target_repetitions": int(recipe.target_repetitions),
        },
        "draw_order": [],
        "rng_state": {"strategy": "torch-generator-seed-epoch-batch", "seed": resolved["seed"]},
    }
    augmentation_state = {
        "profile": resolved["augmentation"],
        "seed": int(resolved["seed"]),
        "config": _jsonable(CONSERVATIVE_SPATIAL) if resolved["augmentation"] == "conservative" else None,
        "rng_policy": "sha256(seed+epoch*100000:image_key:image_sha256)&0x7fffffff",
    }
    if resume is not None:
        payload = resume_payload
        assert payload is not None
        detector_state, fusion_state = _split_state(payload["live_state"])
        model.load_state_dict(detector_state)
        fusion.load_state_dict(fusion_state)
        for name, parameter in tuned_live.items():
            if name not in payload["live_tuned_state"]:
                raise ValueError("resume snapshot tuned suffix is incomplete")
            parameter.data.copy_(payload["live_tuned_state"][name].to(parameter.device))
        ema_detector.load_state_dict({
            "model_state": _split_state(payload["ema_state"]["model_state"])[0],
            "updates": payload["ema_state"]["updates"],
            "momentum": payload["ema_state"]["momentum"],
            "warmup_updates": payload["ema_state"]["warmup_updates"],
        })
        ema_fusion.load_state_dict({
            "model_state": _split_state(payload["ema_state"]["model_state"])[1],
            "updates": payload["ema_state"]["updates"],
            "momentum": payload["ema_state"]["momentum"],
            "warmup_updates": payload["ema_state"]["warmup_updates"],
        })
        ema_tuned = {name: payload["ema_state"]["tuned_backbone_state"][name].clone() for name in tuned_names}
        optimizer.load_state_dict(copy.deepcopy(payload["optimizer_state"]))
        lr_state = copy.deepcopy(payload["lr_state"])
        validate_group_lr_state(lr_state, param_groups_plan)
        apply_group_lr(lr_state, optimizer)
        cursor = copy.deepcopy(payload["cursor"])
        history = copy.deepcopy(payload["history"])
        if diagnostics is not None:
            diagnostics(copy.deepcopy(history))
        stopping = copy.deepcopy(payload["stopping"])
        best_head = copy.deepcopy(payload["best_head"])
        if best_head is not None:
            best_metric = best_head["selection"]["metric_value"]
            best_epoch = best_head["selection"]["epoch"]
        _decode_rng_state(payload["rng_state"], device)
        sampler_next = list(payload["sampler_state"]["ordered_rows"])
        denoising_state = copy.deepcopy(payload["denoising_state"])
        augmentation_state = copy.deepcopy(payload["augmentation_state"])
        start_epoch = int(cursor["epoch"]) + 1
    else:
        start_epoch = 1
    if stopping["nonimproving_epochs"] is None:
        stopping["nonimproving_epochs"] = 0
    _log_event(format_training_start(
        "Detect",
        resuming=resume is not None,
        start_epoch=start_epoch,
        total_epochs=int(resolved["max_epochs"]),
        optimizer_update=int(cursor["optimizer_update"]),
        schedule=lr_schedule,
        warmup_epochs=float(resolved["warmup_epochs"]),
        validation_every=1,
        monitor=str(resolved["select_by"]),
        direction="max",
        selection="monitor",
        stopping_policy=(
            "patience" if resolved["early_stopping_patience"] is not None else "horizon"
        ),
        patience_epochs=resolved["early_stopping_patience"],
    ))
    def make_epoch_snapshot(epoch: int) -> dict[str, Any]:
        live_state = _compose_state(model.state_dict(), fusion.state_dict())
        ema_model_state = _compose_state(
            ema_detector.model.state_dict(), ema_fusion.model.state_dict()
        )
        tuned_live_state = {name: p.detach().cpu().clone() for name, p in tuned_live.items()}
        tuned_ema_state = {name: tensor.detach().cpu().clone() for name, tensor in ema_tuned.items()}
        if best_head is None:
            # A head record is only valid with a validation metric; fit always
            # validates before snapshot publication.
            raise ValueError("snapshot requires selected best head")
        snapshot = {
            "artifact_type": "detection-training-snapshot",
            "run_id": run_id,
            "binding": binding,
            "recipe": recipe.to_json(),
            "categories": train.categories.to_json(),
            "feature_contract": contract_payload,
            "fusion_recipe": fusion_recipe.to_json(),
            "level_plan": _plan_payload(plan),
            "encoder_binding": best_head["encoder_binding"],
            "live_state": live_state,
            "live_tuned_state": tuned_live_state,
            "ema_state": {
                "model_state": ema_model_state,
                "tuned_backbone_state": tuned_ema_state,
                "updates": int(ema_detector.updates),
                "momentum": float(ema_detector.momentum),
                "warmup_updates": int(ema_detector.warmup_updates),
            },
            "best_head": best_head,
            "optimizer_state": _cpu_copy(optimizer.state_dict()),
            "parameter_groups": [
                {
                    "names": list(group["parameter_names"]),
                    "lr": float(group["base_lr"]),
                    "weight_decay": float(resolved["weight_decay"]),
                }
                for group in param_groups_plan
            ],
            "lr_state": copy.deepcopy(lr_state),
            "cursor": copy.deepcopy(cursor),
            "history": copy.deepcopy(history),
            "stopping": copy.deepcopy(stopping),
            "rng_state": _encode_rng_state(device, loader_rng.get_state().clone()),
            "reproducibility": dict(current_reproducibility),
            "sampler_state": {"ordered_rows": list(sampler_next), "cursor": 0},
            "augmentation_state": copy.deepcopy(augmentation_state),
            "denoising_state": copy.deepcopy(denoising_state),
            "numeric_mode": f"{resolved['device']}-float32",
            "validation_settings": dict(FIXED_VALIDATION_SETTINGS),
        }
        snapshot["identity"] = snapshot_identity(snapshot)
        return snapshot

    from ...utils.progress import progress

    stop_reason = "horizon"
    for epoch in progress(
        range(start_epoch, resolved["max_epochs"] + 1),
        desc="Detect train", unit="epoch",
    ):
        epoch_started = time.monotonic()
        epoch_start_update = int(cursor["optimizer_update"])
        if epoch == start_epoch and resume is not None:
            order = list(sampler_next)
        else:
            order = _epoch_order(len(train.rows), resolved["seed"], epoch)
        # Build train targets/features once per batch inside the epoch.
        component_sums: dict[str, float] = {}
        component_count = 0
        for batch_index in progress(
            range(0, len(order), resolved["batch_size"]),
            desc=f"Detect epoch {epoch}", unit="batch", leave=False,
        ):
            batch_indices = order[batch_index : batch_index + resolved["batch_size"]]
            batch_rows = tuple(train.rows[index] for index in batch_indices)
            class_weights = _class_weights(
                resolved, counts,
                completed_updates=cursor["optimizer_update"],
                total_updates=total_updates,
            )
            apply_group_lr(lr_state, optimizer)
            levels = prepare_detection_features(
                source, batch_rows, recipe=fusion_recipe, plan=plan,
                requires_grad=bool(tuned_names), fusion=fusion,
                augmentation=resolved["augmentation"],
                augmentation_seed=resolved["seed"] + epoch * 100000,
                num_workers=resolved["num_workers"], device=device,
                grid_cache=grid_cache, cache_batch_size=cache_batch_size,
            )
            targets, view_whs = _build_targets(batch_rows, train.categories, levels)
            denoising = build_denoising_inputs(
                targets, recipe=recipe, class_embed=model.class_embed,
                view_wh=view_whs,
                generator=_device_generator(
                    device, resolved["seed"] + epoch * 100000 + batch_index
                ),
            )
            output = model(
                DetectionBatch(rows=batch_rows, levels=levels, targets=targets),
                denoising=denoising,
            )
            losses = detection_losses(
                output, targets, recipe=recipe,
                class_weights=class_weights, denoising=denoising,
            )
            loss = losses["loss"]
            if not bool(torch.isfinite(loss)):
                raise ValueError("non-finite detection loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            owned = []
            seen_ids = set()
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    if id(parameter) in seen_ids:
                        continue
                    seen_ids.add(id(parameter))
                    if parameter.grad is not None:
                        owned.append(parameter.grad)
            clip_owned_gradients(owned, max_norm=resolved["clip_norm"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            lr_state["completed_updates"] = int(lr_state["completed_updates"]) + 1
            cursor["optimizer_update"] = int(cursor["optimizer_update"]) + 1
            cursor["next_batch"] = int(cursor["next_batch"]) + 1
            ema_detector.update(model)
            ema_fusion.update(fusion)
            decay = ema_detector.decay(ema_detector.updates)
            with torch.no_grad():
                for name in tuned_names:
                    ema_tuned[name] = (
                        ema_tuned[name] * decay
                        + tuned_live[name].detach().cpu() * (1.0 - decay)
                    )
            for key, value in losses.items():
                if key != "loss":
                    component_sums[key] = component_sums.get(key, 0.0) + float(value.detach())
                else:
                    component_sums["loss"] = component_sums.get("loss", 0.0) + float(value.detach())
            component_count += 1
        cursor["epoch"] = epoch
        cursor["next_batch"] = 0
        # Fixed validation with EMA weights (including EMA tuned suffix) and
        # score0/cap100/no NMS.
        live_tuned_backup = {
            name: parameter.detach().clone() for name, parameter in tuned_live.items()
        }
        if tuned_names:
            with torch.no_grad():
                for name, parameter in tuned_live.items():
                    parameter.copy_(ema_tuned[name].to(parameter.device))
        try:
            predictions = _predict_validation(
                ema_detector.model, ema_fusion.model, source, val.rows,
                recipe, fusion_recipe, plan, train.categories,
                num_workers=resolved["num_workers"], device=device,
                desc=f"Detect validation {epoch}",
                grid_cache=grid_cache, cache_batch_size=cache_batch_size,
            )
        finally:
            if tuned_names:
                with torch.no_grad():
                    for name, parameter in tuned_live.items():
                        parameter.copy_(live_tuned_backup[name].to(parameter.device))
        measured = metrics(predictions, val)
        if not isinstance(measured, Mapping):
            raise ValueError("validation metric callback must return a mapping")
        selected_key = resolved["select_by"]
        selected_value = measured.get(selected_key)
        if selected_value is None and isinstance(measured.get("official"), Mapping):
            selected_value = measured["official"].get("AP" if selected_key == "ap" else "AP50")
        if selected_value is None:
            raise ValueError(f"validation selection metric {selected_key!r} is unavailable")
        selected_value = _finite_number(selected_value, "validation selection metric")
        vals = {key: float(value) for key, value in measured.items() if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))}
        val_ap = vals.get("ap", vals.get("AP"))
        val_ap50 = vals.get("ap50", vals.get("AP50"))
        improved = best_metric is None or selected_value > best_metric
        if improved:
            best_metric = selected_value
            best_epoch = epoch
            stopping["selected_epoch"] = epoch
            stopping["selected_metric"] = selected_key
            stopping["best_metric_value"] = selected_value
            stopping["nonimproving_epochs"] = 0
            best_model_state = _compose_state(
                ema_detector.model.state_dict(), ema_fusion.model.state_dict()
            )
            best_tuned_state = {name: tensor.detach().cpu().clone() for name, tensor in ema_tuned.items()}
            best_binding = dict(encoder_binding)
            best_binding["tuned_state_sha256"] = state_sha256(best_tuned_state)
            best_head = {
                "artifact_type": "detection-head",
                "recipe": recipe.to_json(),
                "categories": train.categories.to_json(),
                "feature_contract": contract_payload,
                "fusion_recipe": fusion_recipe.to_json(),
                "level_plan": _plan_payload(plan),
                "encoder_binding": best_binding,
                "model_state": best_model_state,
                "tuned_backbone_state": best_tuned_state,
                "selection": {
                    "weight_source": "ema",
                    "epoch": epoch,
                    "optimizer_update": cursor["optimizer_update"],
                    "metric_name": selected_key,
                    "metric_value": selected_value,
                    "validation_identity": {"val_rows": [row.image_key for row in val.rows]},
                    "ema": {
                        "momentum": float(ema_detector.momentum),
                        "warmup_updates": int(ema_detector.warmup_updates),
                        "updates": int(ema_detector.updates),
                    },
                },
            }
            best_head["identity"] = head_identity(best_head)
        else:
            stopping["nonimproving_epochs"] = int(stopping["nonimproving_epochs"]) + 1
        updated = int(cursor["optimizer_update"]) > epoch_start_update
        record = {
            "epoch": epoch,
            "optimizer_update": cursor["optimizer_update"],
            **_epoch_loss_record(component_sums, component_count),
            "val_ap": val_ap,
            "val_ap50": val_ap50,
            "head_lr": float(optimizer.param_groups[0]["lr"]) if updated else None,
            "backbone_lr": (
                float(optimizer.param_groups[1]["lr"])
                if updated and len(optimizer.param_groups) > 1
                else None
            ),
            "best_epoch": best_epoch,
            "elapsed_seconds": time.monotonic() - epoch_started,
            "total_epochs": int(resolved["max_epochs"]),
            "selected_epoch": best_epoch,
            "monitor": selected_key,
            "monitor_value": selected_value,
            "best_value": best_metric,
        }
        history.append(record)
        sampler_next = _epoch_order(len(train.rows), resolved["seed"], epoch + 1)
        snapshot = make_epoch_snapshot(epoch)
        state = {"snapshot": snapshot, "head": snapshot["best_head"]}
        persistence.save_live_snapshot(state)
        if improved:
            published_path = persistence.publish_selected_head(state)
            _log_event(format_selection(
                "Detect",
                epoch=int(best_epoch),
                monitor=selected_key,
                direction="max",
                value=float(best_metric),
                checkpoint=published_path,
            ))
        if diagnostics is not None:
            diagnostics(copy.deepcopy(history))
        lr_groups = {"head": record["head_lr"] if updated else None}
        if len(optimizer.param_groups) > 1:
            lr_groups["backbone"] = record["backbone_lr"] if updated else None
        _log_event(format_epoch_summary(EpochSummary(
            "Detect",
            epoch,
            int(resolved["max_epochs"]),
            int(cursor["optimizer_update"]),
            record["loss"] if updated else None,
            {
                name: (record[name] if updated else None)
                for name in (
                    "vfl", "l1", "giou", "proposal_loss",
                    "one_to_one_loss", "one_to_many_loss",
                    "auxiliary_loss", "denoising_loss",
                )
            },
            {"val_ap": val_ap, "val_ap50": val_ap50},
            selected_key,
            selected_value,
            best_epoch,
            best_metric,
            lr_groups,
            record["elapsed_seconds"],
        )))
        if (
            resolved["early_stopping_patience"] is not None
            and stopping["nonimproving_epochs"] >= resolved["early_stopping_patience"]
        ):
            _log_event(
                f"[Info] Detect train: early_stop epoch={epoch} "
                f"patience={resolved['early_stopping_patience']}"
            )
            stop_reason = "early-stop"
            break
    if not history:
        raise ValueError("fit produced no completed epochs")
    return FitResult(
        head_path=out_dir / "head.pth",
        latest_path=out_dir / "head_latest.pth",
        best_epoch=int(best_epoch),
        stop_reason=stop_reason,
    )
