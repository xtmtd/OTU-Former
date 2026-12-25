"""Strict detection head and snapshot artifact validation/publication."""

from __future__ import annotations

import functools
import hashlib
import io
import json
import math
from dataclasses import fields
from pathlib import Path
from typing import Any, Mapping

import torch

from ...data.provenance import canonical_digest
from ...downstream.batch_resume import atomic_bytes
from ...vision.features import FeatureContract
from ...vision.spatial_fusion import SpatialFusionRecipe
from .levels import LevelPlan
from .model import DetectionRecipe
from .records import CategoryMap

__all__ = [
    "HEAD_KEYS",
    "SNAPSHOT_KEYS",
    "validate_head_payload",
    "validate_snapshot_payload",
    "save_detection_head",
    "load_detection_head",
    "head_identity",
    "snapshot_identity",
    "position_identity",
]

HEAD_KEYS = {
    "artifact_type", "recipe", "categories", "feature_contract",
    "fusion_recipe", "level_plan", "encoder_binding", "model_state",
    "tuned_backbone_state", "selection", "identity",
}
SNAPSHOT_KEYS = {
    "artifact_type", "run_id", "binding", "recipe", "categories",
    "feature_contract", "fusion_recipe", "level_plan", "encoder_binding",
    "live_state", "live_tuned_state", "ema_state", "best_head",
    "optimizer_state", "parameter_groups", "lr_state", "cursor", "history",
    "stopping", "rng_state", "sampler_state", "augmentation_state",
    "denoising_state", "numeric_mode", "validation_settings", "identity",
}
POSITION_KEYS = (
    "mode_policy", "modes", "key_order", "rpe_type", "rpe_units", "rpe_direction"
)
MODE_KEYS = ("native-mask-sine", "real-centre-sine")


def _exact_keys(value: Mapping[str, Any], required: set[str], optional: set[str] = frozenset(), name: str = "record") -> None:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    keys = set(value)
    missing = required - keys
    extra = keys - required - set(optional)
    if missing:
        raise ValueError(f"{name} is missing key(s): {sorted(missing)}")
    if extra:
        raise ValueError(f"{name} has unknown key(s): {sorted(extra)}")


def _exact_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _tensor_sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(tuple(array.shape)).encode())
    digest.update(array.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def state_sha256(state: Mapping[str, Any]) -> str:
    if not isinstance(state, Mapping):
        raise ValueError("tensor state must be a mapping")
    summary = {}
    for name in sorted(state):
        if not isinstance(name, str) or not name:
            raise ValueError("state parameter names must be nonempty strings")
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"state {name} must be a Tensor")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"state {name} must be finite")
        summary[name] = {
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "sha256": _tensor_sha256(tensor),
        }
    return canonical_digest(summary)


def _validate_construction_recipe(recipe: Any) -> DetectionRecipe:
    if not isinstance(recipe, Mapping):
        raise ValueError("recipe must be a mapping")
    expected_fields = {item.name for item in fields(DetectionRecipe)}
    _exact_keys(recipe, expected_fields, name="recipe")
    resolved = DetectionRecipe.from_json(recipe)
    position = recipe.get("position_identity")
    if not isinstance(position, Mapping) or tuple(position.keys()) != POSITION_KEYS:
        raise ValueError("position_identity key set/order differs from the fitted recipe")
    modes = position.get("modes")
    if not isinstance(modes, Mapping) or tuple(modes.keys()) != MODE_KEYS:
        raise ValueError("position_identity modes differ")
    for mode_name in MODE_KEYS:
        mode = modes.get(mode_name)
        if not isinstance(mode, Mapping) or set(mode) != {"extent_policy", "normalization"}:
            raise ValueError("position_identity mode record is invalid")
    if position.get("rpe_type") != "linear" or position.get("rpe_units") != "view-pixels":
        raise ValueError("position_identity RPE recipe differs")
    if position.get("rpe_direction") != "box-corner-minus-key":
        raise ValueError("position_identity RPE direction differs")
    if resolved.position_identity != position:
        raise ValueError("position_identity is not the reviewed absolute-view recipe")
    return resolved


def _validate_categories(categories: Any) -> CategoryMap:
    if not isinstance(categories, Mapping):
        raise ValueError("categories must be a mapping")
    _exact_keys(categories, {"names", "source_ids"}, name="categories")
    if not isinstance(categories["names"], list) or not isinstance(categories["source_ids"], list):
        raise ValueError("categories names/source_ids must be ordered lists")
    result = CategoryMap.from_json(categories)
    return result


def _validate_feature_contract(contract: Any):
    if not isinstance(contract, Mapping):
        raise ValueError("feature_contract must be a mapping")
    try:
        resolved = FeatureContract.from_json(contract)
    except Exception as error:
        raise ValueError("feature_contract is invalid") from error
    canonical = resolved.to_json()
    if _json_safe(contract) != canonical:
        raise ValueError("feature_contract does not match its canonical shared record")
    return canonical


def _validate_fusion_recipe(recipe: Any) -> SpatialFusionRecipe:
    if not isinstance(recipe, Mapping):
        raise ValueError("fusion_recipe must be a mapping")
    try:
        resolved = SpatialFusionRecipe.from_json(recipe)
    except Exception as error:
        raise ValueError("fusion_recipe is invalid") from error
    if _json_safe(recipe) != resolved.to_json():
        raise ValueError("fusion_recipe does not match its canonical record")
    return resolved


def _validate_level_plan(plan: Any) -> LevelPlan:
    if not isinstance(plan, Mapping):
        raise ValueError("level_plan must be a mapping")
    _exact_keys(plan, {"indices", "output_grids", "executed_prefix", "identity"}, name="level_plan")
    if not isinstance(plan["indices"], (list, tuple)) or not isinstance(plan["output_grids"], (list, tuple)):
        raise ValueError("level_plan indices/output_grids must be sequences")
    if not isinstance(plan["identity"], Mapping):
        raise ValueError("level_plan identity must be a mapping")
    resolved = LevelPlan(
        tuple(plan["indices"]),
        tuple(tuple(item) for item in plan["output_grids"]),
        plan["executed_prefix"],
        dict(plan["identity"]),
    )
    if "digest" in resolved.identity:
        expected = canonical_digest({k: v for k, v in resolved.identity.items() if k != "digest"})
        if resolved.identity["digest"] != expected:
            raise ValueError("level_plan identity digest mismatch")
    if not _json_safe(plan):
        raise ValueError("level_plan must contain finite JSON values")
    return resolved


def _validate_encoder_binding(binding: Any, tuned_state: Mapping[str, Any]) -> None:
    if not isinstance(binding, Mapping):
        raise ValueError("encoder_binding must be a mapping")
    required = {
        "base_checkpoint_sha256", "branch", "architecture_sha256",
        "trainable_blocks", "tuned_parameter_names", "tuned_state_sha256",
    }
    _exact_keys(binding, required, name="encoder_binding")
    for key in ("base_checkpoint_sha256", "branch", "architecture_sha256"):
        if not isinstance(binding[key], str) or not binding[key]:
            raise ValueError(f"encoder_binding.{key} must be a nonempty string")
    blocks = _exact_int(binding["trainable_blocks"], "encoder_binding.trainable_blocks")
    names = binding["tuned_parameter_names"]
    if not isinstance(names, (list, tuple)) or any(not isinstance(n, str) or not n for n in names):
        raise ValueError("tuned_parameter_names must be strings")
    if len(set(names)) != len(names):
        raise ValueError("tuned_parameter_names must be unique")
    if not isinstance(binding["tuned_state_sha256"], str):
        raise ValueError("tuned_state_sha256 must be a string")
    if blocks == 0:
        if names or tuned_state:
            raise ValueError("frozen encoder requires empty tuned names/state")
    else:
        if not names:
            raise ValueError("positive trainable_blocks requires tuned_parameter_names")
        if set(names) != set(tuned_state):
            raise ValueError("tuned_parameter_names do not match tuned_backbone_state")
    if binding["tuned_state_sha256"] != state_sha256(tuned_state):
        raise ValueError("tuned_state_sha256 mismatch")
    return dict(binding)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite JSON value")
        return value
    raise ValueError("value is not a finite JSON type")


def _validate_selection(selection: Any, *, weight_source: str = "ema") -> None:
    if not isinstance(selection, Mapping):
        raise ValueError("selection must be a mapping")
    _exact_keys(
        selection,
        {"weight_source", "epoch", "optimizer_update", "metric_name", "metric_value", "validation_identity", "ema"},
        name="selection",
    )
    if selection["weight_source"] != weight_source:
        raise ValueError(f"selection weight_source must be {weight_source!r}")
    _exact_int(selection["epoch"], "selection.epoch", minimum=1)
    _exact_int(selection["optimizer_update"], "selection.optimizer_update")
    if not isinstance(selection["metric_name"], str) or not selection["metric_name"]:
        raise ValueError("selection.metric_name must be a nonempty string")
    _finite_number(selection["metric_value"], "selection.metric_value")
    if not isinstance(selection["validation_identity"], (Mapping, str)) or not selection["validation_identity"]:
        raise ValueError("selection.validation_identity is required")
    ema = selection["ema"]
    if not isinstance(ema, Mapping):
        raise ValueError("selection.ema must be a mapping")
    _exact_keys(ema, {"momentum", "warmup_updates", "updates"}, name="selection.ema")
    _finite_number(ema["momentum"], "selection.ema.momentum")
    _exact_int(ema["warmup_updates"], "selection.ema.warmup_updates")
    _exact_int(ema["updates"], "selection.ema.updates")


def position_identity(recipe: DetectionRecipe) -> dict[str, Any]:
    return dict(recipe.position_identity)


def _identity_base(payload: Mapping[str, Any]) -> dict[str, Any]:
    _validate_construction_recipe(payload["recipe"])
    categories = _validate_categories(payload["categories"])
    feature = _validate_feature_contract(payload["feature_contract"])
    fusion = _validate_fusion_recipe(payload["fusion_recipe"])
    level = _validate_level_plan(payload["level_plan"])
    binding = payload["encoder_binding"]
    if not isinstance(binding, Mapping):
        raise ValueError("encoder_binding must be a mapping")
    return {
        "recipe_sha256": canonical_digest(payload["recipe"]),
        "feature_sha256": canonical_digest(feature),
        "category_sha256": canonical_digest(categories.to_json()),
        "fusion_sha256": canonical_digest(fusion.to_json()),
        "level_plan_sha256": canonical_digest(_json_safe(level_plan_payload(level))),
        "encoder_binding_sha256": canonical_digest(_json_safe(binding)),
    }


def level_plan_payload(level: Any) -> dict[str, Any]:
    return {
        "indices": list(level.indices),
        "output_grids": [list(grid) for grid in level.output_grids],
        "executed_prefix": int(level.executed_prefix),
        "identity": dict(level.identity),
    }


def head_identity(payload: Mapping[str, Any]) -> dict[str, str]:
    base = _identity_base(payload)
    model_sha = state_sha256(payload["model_state"])
    tuned_sha = state_sha256(payload["tuned_backbone_state"])
    values = {**base, "model_sha256": model_sha, "tuned_sha256": tuned_sha}
    values["semantic_sha256"] = canonical_digest(values)
    return values






@functools.lru_cache(maxsize=128)
def _schema_cached(recipe_json: str, fusion_json: str, names: tuple[str, ...], source_ids: tuple[int, ...], executed_prefix: int):
    from .model import build_detector
    from ...vision.spatial_fusion import SpatialFusion

    recipe = DetectionRecipe.from_json(json.loads(recipe_json))
    fusion_recipe = SpatialFusionRecipe.from_json(json.loads(fusion_json))
    categories = CategoryMap(names, source_ids)
    with torch.device("meta"):
        model = build_detector(
            recipe, fusion_recipe, categories=categories,
            executed_prefix=executed_prefix, device=torch.device("meta"),
        )
        fusion = SpatialFusion(fusion_recipe, executed_prefix=executed_prefix)
    schema = {}
    for name, tensor in model.state_dict().items():
        schema[name] = (tuple(tensor.shape), tensor.dtype)
    for name, tensor in fusion.state_dict().items():
        schema[f"fusion.{name}"] = (tuple(tensor.shape), tensor.dtype)
    return schema


def expected_task_state_schema(recipe: Any, fusion_recipe: Any, categories: Any, executed_prefix: int):
    recipe_obj = _validate_construction_recipe(recipe)
    fusion_obj = _validate_fusion_recipe(fusion_recipe)
    category_obj = _validate_categories(categories)
    return _schema_cached(
        json.dumps(recipe, sort_keys=True, separators=(",", ":")),
        json.dumps(fusion_recipe, sort_keys=True, separators=(",", ":")),
        category_obj.names,
        category_obj.source_ids,
        int(executed_prefix),
    )


def _validate_task_state(state: Any, *, recipe: Any, fusion_recipe: Any, categories: Any, executed_prefix: int, name: str) -> None:
    if not isinstance(state, Mapping):
        raise ValueError(f"{name} must be a mapping")
    schema = expected_task_state_schema(recipe, fusion_recipe, categories, executed_prefix)
    missing = sorted(set(schema) - set(state))
    extra = sorted(set(state) - set(schema))
    if missing:
        raise ValueError(f"{name} is missing required parameter(s): {missing}")
    if extra:
        raise ValueError(f"{name} has unknown parameter(s): {extra}")
    for key, (shape, dtype) in schema.items():
        tensor = state[key]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{name}.{key} must be a Tensor")
        if tuple(tensor.shape) != shape or tensor.dtype != dtype:
            raise ValueError(
                f"{name}.{key} shape/dtype mismatch: expected {shape}/{dtype}, "
                f"got {tuple(tensor.shape)}/{tensor.dtype}"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name}.{key} must be finite")


def _validate_tuned_state(state: Any, binding: Mapping[str, Any], name: str) -> None:
    if not isinstance(state, Mapping):
        raise ValueError(f"{name} must be a mapping")
    names = binding["tuned_parameter_names"]
    if int(binding["trainable_blocks"]) == 0:
        if state:
            raise ValueError(f"{name} must be empty when frozen")
        return
    if set(state) != set(names):
        raise ValueError(f"{name} parameter names differ from encoder_binding")
    for key, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{name}.{key} must be a Tensor")
        if not tensor.is_floating_point():
            raise ValueError(f"{name}.{key} must be floating point")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name}.{key} must be finite")


def _validate_head_state(
    model_state: Mapping[str, Any], recipe: DetectionRecipe, categories: CategoryMap,
    fusion_recipe: Mapping[str, Any], executed_prefix: int,
) -> None:
    _validate_task_state(
        model_state, recipe=recipe.to_json(), fusion_recipe=fusion_recipe,
        categories=categories.to_json(), executed_prefix=executed_prefix,
        name="model_state",
    )


def validate_head_payload(payload: Any, *, expected: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("detection head must be a mapping")
    _exact_keys(payload, HEAD_KEYS, {"provenance"}, name="detection head")
    if payload["artifact_type"] != "detection-head":
        raise ValueError("wrong detection head artifact_type")
    recipe = _validate_construction_recipe(payload["recipe"])
    _validate_categories(payload["categories"])
    _validate_feature_contract(payload["feature_contract"])
    _validate_fusion_recipe(payload["fusion_recipe"])
    _validate_level_plan(payload["level_plan"])
    binding = _validate_encoder_binding(payload["encoder_binding"], payload["tuned_backbone_state"])
    _validate_tuned_state(payload["tuned_backbone_state"], payload["encoder_binding"], "tuned_backbone_state")
    _validate_selection(payload["selection"], weight_source="ema")
    if not isinstance(payload["model_state"], Mapping) or not isinstance(payload["tuned_backbone_state"], Mapping):
        raise ValueError("head states must be mappings")
    plan = _validate_level_plan(payload["level_plan"])
    _validate_head_state(
        payload["model_state"], recipe, _validate_categories(payload["categories"]),
        payload["fusion_recipe"], plan.executed_prefix,
    )
    if expected is not None:
        _validate_expected_construction(payload, expected, recipe=recipe)
    computed = head_identity(payload)
    if payload["identity"] != computed:
        raise ValueError("detection head identity mismatch")
    return dict(payload)


def _validate_expected_construction(payload: Mapping[str, Any], expected: Mapping[str, Any], *, recipe: DetectionRecipe | None = None) -> None:
    if not isinstance(expected, Mapping):
        raise ValueError("expected identity must be a mapping")
    for key, value in expected.items():
        if key == "position_identity":
            actual = payload["recipe"].get("position_identity")
        elif key == "recipe":
            actual = payload["recipe"]
        elif key in payload:
            actual = payload[key]
        else:
            raise ValueError(f"expected key {key!r} is not present in detection payload")
        if _canonical_compare(actual) != _canonical_compare(value):
            raise ValueError(f"detection payload {key} does not match expected identity")


def _canonical_compare(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return "tensor:" + _tensor_sha256(value)
    if isinstance(value, Mapping):
        return canonical_digest({str(k): _json_safe_or_str(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return canonical_digest([_json_safe_or_str(v) for v in value])
    if hasattr(value, "to_json") and callable(value.to_json):
        return _canonical_compare(value.to_json())
    return canonical_digest(_json_safe_or_str(value))


def _json_safe_or_str(value: Any) -> Any:
    try:
        return _json_safe(value)
    except ValueError:
        if isinstance(value, torch.Tensor):
            return {"tensor_sha256": _tensor_sha256(value), "shape": list(value.shape), "dtype": str(value.dtype)}
        return str(value)


def _head_bytes(payload: Mapping[str, Any]) -> bytes:
    validate_head_payload(payload)
    buffer = io.BytesIO()
    torch.save(dict(payload), buffer)
    return buffer.getvalue()


def save_detection_head(path: Path, payload: Mapping[str, Any]) -> None:
    data = _head_bytes(payload)
    atomic_bytes(Path(path), data)


def load_detection_head(path: Path, *, expected: Mapping[str, Any] | None = None) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"missing detection head: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        raise ValueError("malformed detection head file") from error
    if not isinstance(payload, Mapping):
        raise ValueError("detection head payload must be a mapping")
    _exact_keys(payload, HEAD_KEYS, {"provenance"}, name="detection head")
    if payload["artifact_type"] != "detection-head":
        raise ValueError("wrong detection head artifact_type")
    # Validate construction identity before any model/state tensors are restored.
    recipe = _validate_construction_recipe(payload["recipe"])
    _validate_categories(payload["categories"])
    _validate_feature_contract(payload["feature_contract"])
    _validate_fusion_recipe(payload["fusion_recipe"])
    _validate_level_plan(payload["level_plan"])
    if expected is not None:
        _validate_expected_construction(payload, expected, recipe=recipe)
    validate_head_payload(payload, expected=expected)
    return dict(payload)


def snapshot_identity(payload: Mapping[str, Any]) -> dict[str, str]:
    base = _identity_base(payload)
    values = {
        **base,
        "live_sha256": state_sha256(payload["live_state"]),
        "live_tuned_sha256": state_sha256(payload["live_tuned_state"]),
        "ema_sha256": state_sha256(payload["ema_state"]["model_state"]),
        "ema_tuned_sha256": state_sha256(payload["ema_state"]["tuned_backbone_state"]),
        "best_head_sha256": "" if payload.get("best_head") is None else canonical_digest(_json_safe_or_str(payload["best_head"])),
        "binding_sha256": canonical_digest(_json_safe(payload["binding"])),
        "optimizer_sha256": canonical_digest(_json_safe_or_str(payload["optimizer_state"])),
        "groups_sha256": canonical_digest(_json_safe(payload["parameter_groups"])),
        "lr_sha256": canonical_digest(_json_safe_or_str(payload["lr_state"])),
        "cursor_sha256": canonical_digest(_json_safe(payload["cursor"])),
    }
    values["semantic_sha256"] = canonical_digest(values)
    return values


def _validate_snapshot_construction(payload: Mapping[str, Any], expected: Mapping[str, Any] | None) -> DetectionRecipe:
    recipe = _validate_construction_recipe(payload["recipe"])
    _validate_categories(payload["categories"])
    _validate_feature_contract(payload["feature_contract"])
    _validate_fusion_recipe(payload["fusion_recipe"])
    _validate_level_plan(payload["level_plan"])
    if not isinstance(payload["encoder_binding"], Mapping):
        raise ValueError("encoder_binding must be a mapping")
    if expected is not None:
        _validate_expected_construction(payload, expected, recipe=recipe)
    return recipe


def _validate_ema_state(ema: Any) -> None:
    if not isinstance(ema, Mapping):
        raise ValueError("ema_state must be a mapping")
    _exact_keys(ema, {"model_state", "tuned_backbone_state", "updates", "momentum", "warmup_updates"}, name="ema_state")
    if not isinstance(ema["model_state"], Mapping) or not isinstance(ema["tuned_backbone_state"], Mapping):
        raise ValueError("ema_state tensor states must be mappings")
    _exact_int(ema["updates"], "ema_state.updates")
    _finite_number(ema["momentum"], "ema_state.momentum")
    _exact_int(ema["warmup_updates"], "ema_state.warmup_updates")


def _validate_parameter_groups(groups: Any) -> None:
    if not isinstance(groups, (list, tuple)) or not groups:
        raise ValueError("parameter_groups must be a nonempty ordered list")
    seen = set()
    for index, group in enumerate(groups):
        if not isinstance(group, Mapping):
            raise ValueError("parameter group must be a mapping")
        _exact_keys(group, {"names", "lr", "weight_decay"}, name="parameter_group")
        names = group["names"]
        if not isinstance(names, list) or any(not isinstance(n, str) or not n for n in names):
            raise ValueError("parameter_groups names must be strings")
        if len(set(names)) != len(names) or any(n in seen for n in names):
            raise ValueError("duplicate optimizer parameter name")
        seen.update(names)
        _finite_number(group["lr"], "parameter_group.lr")
        _finite_number(group["weight_decay"], "parameter_group.weight_decay")




def _validate_snapshot_binding(payload: Mapping[str, Any]) -> None:
    binding = payload["encoder_binding"]
    if not isinstance(binding, Mapping):
        raise ValueError("encoder_binding must be a mapping")
    required = {
        "base_checkpoint_sha256", "branch", "architecture_sha256",
        "trainable_blocks", "tuned_parameter_names", "tuned_state_sha256",
    }
    _exact_keys(binding, required, name="encoder_binding")
    for key in ("base_checkpoint_sha256", "branch", "architecture_sha256"):
        if not isinstance(binding[key], str) or not binding[key]:
            raise ValueError(f"encoder_binding.{key} must be a nonempty string")
    blocks = _exact_int(binding["trainable_blocks"], "encoder_binding.trainable_blocks")
    names = binding["tuned_parameter_names"]
    if not isinstance(names, (list, tuple)) or any(not isinstance(n, str) or not n for n in names):
        raise ValueError("tuned_parameter_names must be strings")
    if len(set(names)) != len(names):
        raise ValueError("tuned_parameter_names must be unique")
    if not isinstance(binding["tuned_state_sha256"], str):
        raise ValueError("tuned_state_sha256 must be a string")
    live = payload["live_tuned_state"]
    ema = payload["ema_state"]["tuned_backbone_state"]
    if not isinstance(live, Mapping) or not isinstance(ema, Mapping):
        raise ValueError("tuned suffix states must be mappings")
    if blocks == 0:
        if names or live or ema:
            raise ValueError("frozen encoder requires empty tuned names/state")
    else:
        if not names or set(names) != set(live) or set(names) != set(ema):
            raise ValueError("tuned suffix names mismatch live/EMA tuned states")
    best = payload.get("best_head")
    if best is not None:
        if best["encoder_binding"] != binding:
            raise ValueError("snapshot encoder_binding differs from best_head binding")
        if binding["tuned_state_sha256"] != state_sha256(best["tuned_backbone_state"]):
            raise ValueError("best_head tuned suffix does not match encoder_binding")


def validate_snapshot_payload(payload: Any, *, expected: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("detection snapshot must be a mapping")
    _exact_keys(payload, SNAPSHOT_KEYS, {"failure", "provenance", "reproducibility"}, name="detection snapshot")
    if payload["artifact_type"] != "detection-training-snapshot":
        raise ValueError("wrong detection snapshot artifact_type")
    if not isinstance(payload["run_id"], str) or not payload["run_id"]:
        raise ValueError("snapshot run_id must be a nonempty string")
    recipe = _validate_snapshot_construction(payload, expected)
    if not isinstance(payload["binding"], Mapping):
        raise ValueError("binding must be a mapping")
    _validate_level_plan(payload["level_plan"])
    if not isinstance(payload["live_state"], Mapping) or not isinstance(payload["live_tuned_state"], Mapping):
        raise ValueError("live states must be mappings")
    _validate_snapshot_binding(payload)
    _validate_ema_state(payload["ema_state"])
    plan = _validate_level_plan(payload["level_plan"])
    _validate_task_state(
        payload["live_state"], recipe=payload["recipe"],
        fusion_recipe=payload["fusion_recipe"], categories=payload["categories"],
        executed_prefix=plan.executed_prefix, name="live_state",
    )
    _validate_task_state(
        payload["ema_state"]["model_state"], recipe=payload["recipe"],
        fusion_recipe=payload["fusion_recipe"], categories=payload["categories"],
        executed_prefix=plan.executed_prefix, name="ema_state.model_state",
    )
    _validate_tuned_state(payload["live_tuned_state"], payload["encoder_binding"], "live_tuned_state")
    _validate_tuned_state(
        payload["ema_state"]["tuned_backbone_state"], payload["encoder_binding"],
        "ema_state.tuned_backbone_state",
    )
    if not isinstance(payload["optimizer_state"], Mapping) or not payload["optimizer_state"]:
        raise ValueError("optimizer_state must be a nonempty mapping")
    _validate_parameter_groups(payload["parameter_groups"])
    if not isinstance(payload["lr_state"], Mapping) or not payload["lr_state"]:
        raise ValueError("lr_state must be a nonempty mapping")
    cursor = payload["cursor"]
    if not isinstance(cursor, Mapping):
        raise ValueError("cursor must be a mapping")
    _exact_keys(cursor, {"epoch", "next_batch", "optimizer_update"}, name="cursor")
    _exact_int(cursor["epoch"], "cursor.epoch", minimum=1)
    _exact_int(cursor["next_batch"], "cursor.next_batch")
    _exact_int(cursor["optimizer_update"], "cursor.optimizer_update")
    if not isinstance(payload["history"], list):
        raise ValueError("history must be a list")
    stopping = payload["stopping"]
    if not isinstance(stopping, Mapping):
        raise ValueError("stopping must be a mapping")
    _exact_keys(stopping, {"selected_epoch", "selected_metric", "best_metric_value", "nonimproving_epochs"}, name="stopping")
    if stopping["selected_epoch"] is not None:
        _exact_int(stopping["selected_epoch"], "stopping.selected_epoch", minimum=1)
    if stopping["selected_metric"] is not None:
        if not isinstance(stopping["selected_metric"], str) or not stopping["selected_metric"]:
            raise ValueError("stopping.selected_metric must be a nonempty metric name")
    if stopping["best_metric_value"] is not None:
        _finite_number(stopping["best_metric_value"], "stopping.best_metric_value")
    _exact_int(stopping["nonimproving_epochs"], "stopping.nonimproving_epochs")
    rng = payload["rng_state"]
    if not isinstance(rng, Mapping):
        raise ValueError("rng_state must be a mapping")
    _exact_keys(rng, {"python", "numpy", "torch_cpu", "device"}, optional={"loader"}, name="rng_state")
    if any(rng[key] is None for key in ("python", "numpy", "torch_cpu", "device")):
        raise ValueError("rng_state requires replay state for python/numpy/torch CPU/device")
    if "loader" in rng:
        from ...utils.reproducibility import validate_loader_rng_state

        validate_loader_rng_state(rng["loader"], label="detection rng_state.loader")
    saved_device = rng["device"]
    if not isinstance(saved_device, Mapping):
        raise ValueError("rng_state device replay state must be a mapping")
    _exact_keys(saved_device, {"kind", "state"}, name="rng_state.device")
    if saved_device["kind"] not in ("cpu", "cuda", "mps"):
        raise ValueError("rng_state device replay kind is unsupported")
    if not isinstance(saved_device["state"], list) or not saved_device["state"]:
        raise ValueError("rng_state device replay state must be a nonempty list")
    sampler = payload["sampler_state"]
    if not isinstance(sampler, Mapping):
        raise ValueError("sampler_state must be a mapping")
    _exact_keys(sampler, {"ordered_rows", "cursor"}, name="sampler_state")
    if not isinstance(sampler["ordered_rows"], list):
        raise ValueError("sampler_state ordered_rows must be a list")
    _exact_int(sampler["cursor"], "sampler_state.cursor")
    if not isinstance(payload["augmentation_state"], Mapping):
        raise ValueError("augmentation_state must be a mapping")
    denoising = payload["denoising_state"]
    if not isinstance(denoising, Mapping):
        raise ValueError("denoising_state must be a mapping")
    _exact_keys(denoising, {"recipe", "draw_order", "rng_state"}, name="denoising_state")
    if not isinstance(denoising["recipe"], Mapping) or not isinstance(denoising["draw_order"], list) or not isinstance(denoising["rng_state"], Mapping):
        raise ValueError("denoising_state is invalid")
    if not isinstance(payload["numeric_mode"], str) or not payload["numeric_mode"]:
        raise ValueError("numeric_mode must be a nonempty string")
    if not isinstance(payload["validation_settings"], Mapping):
        raise ValueError("validation_settings must be a mapping")
    if "reproducibility" in payload:
        from ...utils.reproducibility import validate_reproducibility_settings

        validate_reproducibility_settings(
            payload["reproducibility"], label="detection snapshot reproducibility"
        )
    best = payload["best_head"]
    if best is not None:
        validate_head_payload(best)
        for key in ("recipe", "categories", "feature_contract", "fusion_recipe", "level_plan", "encoder_binding"):
            if best[key] != payload[key]:
                raise ValueError(f"best_head {key} differs from snapshot")
    computed = snapshot_identity(payload)
    if payload["identity"] != computed:
        raise ValueError("detection snapshot identity mismatch")
    return dict(payload)


def _snapshot_bytes(payload: Mapping[str, Any]) -> bytes:
    validate_snapshot_payload(payload)
    buffer = io.BytesIO()
    torch.save(dict(payload), buffer)
    return buffer.getvalue()


def load_detection_snapshot(path: Path, *, expected: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    from .snapshots import load_snapshot_bytes

    path = Path(path)
    if not path.is_file():
        raise ValueError(f"missing detection snapshot: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        raise ValueError("malformed detection snapshot file") from error
    if not isinstance(payload, Mapping):
        raise ValueError("detection snapshot payload must be a mapping")
    _exact_keys(payload, SNAPSHOT_KEYS, {"failure", "provenance", "reproducibility"}, name="detection snapshot")
    if payload["artifact_type"] != "detection-training-snapshot":
        raise ValueError("wrong detection snapshot artifact_type")
    if not isinstance(payload["run_id"], str) or not payload["run_id"]:
        raise ValueError("snapshot run_id must be a nonempty string")
    # Construction keys are validated before state tensors/model construction.
    _validate_snapshot_construction(payload, expected)
    validate_snapshot_payload(payload, expected=expected)
    return load_snapshot_bytes(path, payload, out_dir=Path(out_dir))
