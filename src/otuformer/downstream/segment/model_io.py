"""Strict current segmentation feature, model and snapshot contracts.

There is one current structure per artifact kind, identified by
``segment-head`` and ``segment-training-snapshot``. No historical version
dispatch, defaults or converters exist here.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

from ...constants import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PATCH_TARGET_PRESETS,
)

__all__ = [
    "HEAD_FORMAT",
    "SNAPSHOT_FORMAT",
    "FEATURE_IDENTITY_FIELDS",
    "validate_segment_feature",
    "validate_segment_model_payload",
    "validate_segment_snapshot_payload",
    "build_fusion_payload",
]

HEAD_FORMAT = "segment-head"
SNAPSHOT_FORMAT = "segment-training-snapshot"

_MODEL_PREFIX = (
    "segmentation model does not match the current format; retrain with the "
    "current version"
)
_SNAPSHOT_PREFIX = (
    "segmentation training snapshot does not match the current format; restart "
    "training with the current version"
)

FEATURE_IDENTITY_FIELDS = frozenset(
    {
        "mode",
        "product_id",
        "checkpoint_sha256",
        "branch",
        "model_name",
        "source_preset",
        "layers",
        "source_widths",
        "norm",
        "norm_module",
        "epsilon",
        "l2",
        "norm_order",
        "l2_order",
        "input_hw",
        "patch_hw",
        "grid_hw",
        "position",
        "normalization",
        "prefix_tokens",
        "register_tokens",
        "added_register_tokens",
        "eval_transform",
    }
)

_SHA256 = re.compile(r"[0-9a-f]{64}")
_BLOCK_PATH = re.compile(r"blocks\.(?:0|[1-9][0-9]*)")
_NORM_MODULE_FIELDS = frozenset({"path", "qualname"})

_MODEL_FIELDS = frozenset(
    {
        "format",
        "arch",
        "upsample",
        "decoder",
        "tuned_blocks",
        "tuned_names",
        "tuned",
        "tuned_digest",
        "selection",
        "head",
        "schema",
        "feature",
        "network_size",
        "selected_epoch",
        "score",
        "score_name",
        "history",
        "lr_ledger",
        "excluded_rows",
        "long_tail",
        "fusion",
    }
)

_SNAPSHOT_FIELDS = frozenset(
    {
        "format",
        "run_id",
        "epoch",
        "global_update",
        "head",
        "optimizer",
        "best",
        "history",
        "stopping",
        "lr_ledger",
        "tuned",
        "identity",
        "python_rng",
        "numpy_rng",
        "torch_rng",
        "excluded_rows",
        "fusion",
        "optimizer_param_names",
    }
)
_SNAPSHOT_OPTIONAL_FIELDS = frozenset(
    {"execution", "reproducibility", "loader_rng", "accelerator_rng"}
)

_FUSION_FIELDS = frozenset(
    {"recipe", "state", "input_grid_hw", "stage_grid_hw"}
)
_IDENTITY_FIELDS = frozenset({"feature", "schema", "train", "val", "settings", "fusion"})
_BEST_FIELDS = frozenset({"head", "tuned", "score", "score_name", "epoch", "fusion"})
_SELECTION_FIELDS = frozenset({"metric", "score_name", "score"})
_LONG_TAIL_FIELDS = frozenset({"mode", "counts"})
_DECODER_FIELDS = frozenset({"width"})
_STOPPING_FIELDS = frozenset({"since_best"})

_SETTINGS_FIELDS = frozenset(
    {
        "learning_rate",
        "weight_decay",
        "seed",
        "early_stopping_patience",
        "save_every_epochs",
        "augmentation",
        "long_tail",
        "select_by",
        "boundary_weight",
        "arch",
        "upsample",
        "trainable_blocks",
        "backbone_learning_rate",
        "lr_schedule",
        "warmup_epochs",
        "batch_size",
    }
)
_LOSS_VERSION = "eligible-inner-band-composed-ce-v1"
_LR_SCHEDULES = ("constant", "warmup-cosine")
_HEAD_ARCHS = ("linear", "decoder")


def _exact_int(value: object, what: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{what} must be at least {minimum}, got {value!r}")
    return int(value)


def _number(value: object, what: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be a finite number, got {value!r}")
    if positive and number <= 0:
        raise ValueError(f"{what} must be positive, got {value!r}")
    if nonnegative and number < 0:
        raise ValueError(f"{what} must be non-negative, got {value!r}")
    return number


def _positive_pair(value: object, what: str) -> list[int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{what} must hold two positive integers")
    return [_exact_int(item, what, minimum=1) for item in value]


def _normalization(value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("feature normalization must be a mapping")
    if set(value) != {"mean", "std", "space"}:
        raise ValueError(
            "feature normalization must hold exactly mean, std and space"
        )
    means: list[float] = []
    stds: list[float] = []
    for name, target in (("mean", means), ("std", stds)):
        raw = value[name]
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            raise ValueError(f"feature normalization {name} must have three values")
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"normalization {name} values must be finite numbers")
            number = float(item)
            if not math.isfinite(number):
                raise ValueError(f"normalization {name} values must be finite")
            target.append(number)
    if any(number <= 0 for number in stds):
        raise ValueError("feature normalization std must be positive")
    if value["space"] != "rgb01":
        raise ValueError("feature normalization space must be 'rgb01'")
    if tuple(means) != tuple(float(item) for item in IMAGENET_MEAN):
        raise ValueError(
            "feature normalization mean does not match the online segmentation mean"
        )
    if tuple(stds) != tuple(float(item) for item in IMAGENET_STD):
        raise ValueError(
            "feature normalization std does not match the online segmentation std"
        )
    return {"mean": means, "std": stds, "space": "rgb01"}


def _position(value: object) -> dict[str, Any] | None:
    if value is None:
        return None
    from ...utils.position import validate_position_identity

    return validate_position_identity(value)  # type: ignore[arg-type]


def validate_segment_feature(identity: Mapping[str, object]) -> dict[str, Any]:
    """Validate and normalize the one current segmentation feature identity."""
    if not isinstance(identity, Mapping):
        raise ValueError("segment feature identity must be a mapping")
    keys = set(identity)
    if keys != FEATURE_IDENTITY_FIELDS:
        missing = sorted(FEATURE_IDENTITY_FIELDS - keys)
        unknown = sorted(keys - FEATURE_IDENTITY_FIELDS)
        raise ValueError(
            "segment feature identity does not match the current format"
            + (f"; missing {missing}" if missing else "")
            + (f"; unknown {unknown}" if unknown else "")
        )
    mode = identity["mode"]
    if mode not in ("checkpoint", "spatial-product"):
        raise ValueError(
            "segment feature mode must be 'checkpoint' or 'spatial-product'"
        )
    product_id = identity["product_id"]
    if mode == "spatial-product":
        if not isinstance(product_id, str) or not product_id:
            raise ValueError(
                "an explicit spatial product feature needs a non-empty product_id"
            )
        product = product_id
    else:
        if product_id is not None:
            raise ValueError("online checkpoint feature product_id must be null")
        product = None

    digest = identity["checkpoint_sha256"]
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        raise ValueError("feature checkpoint_sha256 must be a lowercase SHA-256 hex string")
    for name in ("branch", "model_name"):
        value = identity[name]
        if not isinstance(value, str) or not value:
            raise ValueError(f"feature {name} must be a non-empty string")

    preset = identity["source_preset"]
    if preset is not None and (
        not isinstance(preset, str) or preset not in PATCH_TARGET_PRESETS
    ):
        raise ValueError(
            f"feature source_preset must be null or one of {PATCH_TARGET_PRESETS}"
        )

    raw_layers = identity["layers"]
    if not isinstance(raw_layers, (list, tuple)) or not raw_layers:
        raise ValueError("feature layers must be a non-empty list")
    layers: list[str] = []
    for path in raw_layers:
        if not isinstance(path, str) or _BLOCK_PATH.fullmatch(path) is None:
            raise ValueError(f"feature layer path {path!r} is not a complete block")
        if path in layers:
            raise ValueError(f"feature layer path {path!r} is listed twice")
        layers.append(path)

    raw_widths = identity["source_widths"]
    if not isinstance(raw_widths, (list, tuple)) or len(raw_widths) != len(layers):
        raise ValueError("feature source_widths must align with layers")
    widths = [
        _exact_int(value, "feature source width", minimum=1) for value in raw_widths
    ]

    norm = identity["norm"]
    if norm not in ("backbone", "none"):
        raise ValueError("feature norm must be 'backbone' or 'none'")
    norm_module = identity["norm_module"]
    if norm == "backbone":
        if not isinstance(norm_module, Mapping) or set(norm_module) != _NORM_MODULE_FIELDS:
            raise ValueError(
                "backbone feature norm needs an exact {path, qualname} norm_module"
            )
        module_identity: dict[str, str] | None = {}
        for field in ("path", "qualname"):
            item = norm_module[field]
            if not isinstance(item, str) or not item:
                raise ValueError(f"feature norm_module {field} must be non-empty text")
            module_identity[field] = item
    else:
        if norm_module is not None:
            raise ValueError("feature norm 'none' must record a null norm_module")
        module_identity = None

    epsilon = identity["epsilon"]
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not math.isfinite(float(epsilon))
        or float(epsilon) <= 0.0
    ):
        raise ValueError("feature epsilon must be a finite positive number")
    if identity["l2"] is not False:
        raise ValueError("segment feature identity must record l2=false")
    if identity["norm_order"] != "per-layer":
        raise ValueError("segment feature identity must record norm_order='per-layer'")
    if identity["l2_order"] != "per-layer":
        raise ValueError("segment feature identity must record l2_order='per-layer'")

    input_hw = _positive_pair(identity["input_hw"], "feature input_hw")
    patch_hw = _positive_pair(identity["patch_hw"], "feature patch_hw")
    grid_hw = _positive_pair(identity["grid_hw"], "feature grid_hw")
    if input_hw[0] % patch_hw[0] or input_hw[1] % patch_hw[1]:
        raise ValueError("feature patch_hw does not tile input_hw")
    if grid_hw != [input_hw[0] // patch_hw[0], input_hw[1] // patch_hw[1]]:
        raise ValueError("feature grid_hw does not match input_hw / patch_hw")

    prefix_tokens = _exact_int(
        identity["prefix_tokens"], "feature prefix_tokens", minimum=0
    )
    register_tokens = _exact_int(
        identity["register_tokens"], "feature register_tokens", minimum=0
    )
    added_register_tokens = _exact_int(
        identity["added_register_tokens"],
        "feature added_register_tokens",
        minimum=0,
    )
    if identity["eval_transform"] != "whole-specimen-pad":
        raise ValueError(
            "segment feature eval_transform must be 'whole-specimen-pad'"
        )

    return {
        "mode": str(mode),
        "product_id": product,
        "checkpoint_sha256": digest,
        "branch": str(identity["branch"]),
        "model_name": str(identity["model_name"]),
        "source_preset": None if preset is None else str(preset),
        "layers": layers,
        "source_widths": widths,
        "norm": str(norm),
        "norm_module": module_identity,
        "epsilon": float(epsilon),
        "l2": False,
        "norm_order": "per-layer",
        "l2_order": "per-layer",
        "input_hw": input_hw,
        "patch_hw": patch_hw,
        "grid_hw": grid_hw,
        "position": _position(identity["position"]),
        "normalization": _normalization(identity["normalization"]),
        "prefix_tokens": prefix_tokens,
        "register_tokens": register_tokens,
        "added_register_tokens": added_register_tokens,
        "eval_transform": "whole-specimen-pad",
    }


def _require_fields(value: Mapping[str, object], fields: frozenset[str], what: str) -> None:
    keys = set(value)
    if keys != fields:
        missing = sorted(fields - keys)
        unknown = sorted(keys - fields)
        raise ValueError(
            f"{what} fields do not match the current format"
            + (f"; missing {missing}" if missing else "")
            + (f"; unknown {unknown}" if unknown else "")
        )


def _parse_recipe(payload: object) -> Any:
    from ...vision.spatial_fusion import SpatialFusionRecipe

    try:
        return SpatialFusionRecipe.from_json(payload)  # type: ignore[arg-type]
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"fusion recipe is invalid: {exc}") from exc


def _validate_recipe_feature(recipe: Any, feature: Mapping[str, Any], where: str) -> None:
    if tuple(recipe.layers) != tuple(feature["layers"]):
        raise ValueError(
            f"{where} recipe layers {list(recipe.layers)!r} do not match feature "
            f"layers {feature['layers']!r}"
        )
    if tuple(recipe.source_widths) != tuple(feature["source_widths"]):
        raise ValueError(
            f"{where} recipe source widths {list(recipe.source_widths)!r} do not "
            f"match feature source widths {feature['source_widths']!r}"
        )


def build_fusion_payload(
    recipe: Any, fusion: Any, input_grid_hw: tuple[int, int]
) -> dict[str, Any]:
    """Serialize one fitted fusion object with its recipe and stage grids."""
    from ...vision.spatial_fusion import fusion_stage_grids

    grid_hw = (int(input_grid_hw[0]), int(input_grid_hw[1]))
    return {
        "recipe": recipe.to_json(),
        "state": fusion.fitted_state(),
        "input_grid_hw": [grid_hw[0], grid_hw[1]],
        "stage_grid_hw": [
            [int(pair[0]), int(pair[1])]
            for pair in fusion_stage_grids(recipe, grid_hw)
        ],
    }


def _validate_fusion_object(
    payload: object,
    feature: Mapping[str, Any],
    *,
    expected_recipe: Any,
    where: str,
) -> dict[str, Any]:
    from ...vision.spatial_fusion import (
        fusion_stage_grids,
        validate_fusion_fitted_state,
    )

    if not isinstance(payload, Mapping):
        raise ValueError(f"{where} must be a mapping")
    _require_fields(payload, _FUSION_FIELDS, where)
    recipe = _parse_recipe(payload["recipe"])
    _validate_recipe_feature(recipe, feature, where)
    if expected_recipe is not None and recipe.to_json() != expected_recipe.to_json():
        raise ValueError(f"{where} recipe disagrees with the model identity recipe")
    input_grid = _positive_pair(payload["input_grid_hw"], f"{where} input_grid_hw")
    if input_grid != list(feature["grid_hw"]):
        raise ValueError(
            f"{where} input_grid_hw {input_grid!r} does not match feature grid_hw "
            f"{feature['grid_hw']!r}"
        )
    expected_stages = [
        [int(pair[0]), int(pair[1])]
        for pair in fusion_stage_grids(recipe, tuple(input_grid))
    ]
    raw_stages = payload["stage_grid_hw"]
    if not isinstance(raw_stages, (list, tuple)):
        raise ValueError(f"{where} stage_grid_hw must be a list")
    stages = [_positive_pair(pair, f"{where} stage_grid_hw entry") for pair in raw_stages]
    if stages != expected_stages:
        raise ValueError(
            f"{where} stage_grid_hw {stages!r} does not match the fused policy "
            f"{expected_stages!r}"
        )
    state = validate_fusion_fitted_state(recipe, payload["state"])  # type: ignore[arg-type]
    return {
        "recipe": recipe.to_json(),
        "state": state,
        "input_grid_hw": input_grid,
        "stage_grid_hw": stages,
    }


def _validate_tuned_mapping(
    tuned: object,
    *,
    count: int,
    where: str,
    require_block_names: bool = True,
) -> dict[str, dict[str, Any]]:
    if not isinstance(tuned, Mapping):
        raise ValueError(f"{where} tuned state must be a mapping")
    if count == 0:
        if tuned:
            raise ValueError(f"{where} tuned state must be empty when trainable_blocks=0")
        return {}
    if len(tuned) != count:
        raise ValueError(
            f"{where} tuned state has {len(tuned)} block(s), expected {count}"
        )
    normalized: dict[str, dict[str, Any]] = {}
    for name, block in tuned.items():
        if (
            not isinstance(name, str)
            or not name
            or (require_block_names and _BLOCK_PATH.fullmatch(name) is None)
        ):
            raise ValueError(f"{where} tuned block name {name!r} is invalid")
        if not isinstance(block, Mapping) or not block:
            raise ValueError(f"{where} tuned block {name!r} needs a mapping state")
        block_state: dict[str, Any] = {}
        for key, value in block.items():
            import torch

            if not isinstance(key, str) or not key:
                raise ValueError(f"{where} tuned block {name!r} has an invalid tensor key")
            if not isinstance(value, torch.Tensor) or value.numel() == 0:
                raise ValueError(
                    f"{where} tuned block {name!r} key {key!r} must be a non-empty Tensor"
                )
            if not bool(torch.isfinite(value).all()):
                raise ValueError(
                    f"{where} tuned block {name!r} key {key!r} must be finite"
                )
            block_state[key] = value
        normalized[name] = block_state
    return normalized


def _validate_tuned_digest(tuned: Mapping[str, Any], digest: object, where: str) -> None:
    from .features import tuned_digest

    expected = tuned_digest(tuned) if tuned else None
    if digest != expected:
        raise ValueError(f"{where} tuned block weights have a mismatched digest")


def _task_head_module(
    recipe: Any,
    *,
    arch: str,
    upsample: int,
    class_count: int,
    width: int = 64,
) -> Any:
    from ...vision.spatial_fusion import fusion_output_channels
    from ...utils.checkpoint import preserved_rng
    from .model import make_task_head
    import torch

    with preserved_rng():
        return make_task_head(
            fusion_output_channels(recipe),
            class_count,
            torch.device("cpu"),
            arch=arch,
            upsample=upsample,
            width=width,
        )


def _validate_head_state(
    state: object,
    *,
    recipe: Any,
    arch: str,
    upsample: int,
    class_count: int,
    where: str,
    width: int = 64,
) -> dict[str, Any]:
    import torch

    if not isinstance(state, Mapping):
        raise ValueError(f"{where} task head state must be a mapping")
    module = _task_head_module(
        recipe,
        arch=arch,
        upsample=upsample,
        class_count=class_count,
        width=width,
    )
    expected = module.state_dict()
    keys = set(state)
    if keys != set(expected):
        missing = sorted(set(expected) - keys)
        extra = sorted(keys - set(expected))
        raise ValueError(
            f"{where} task head state keys do not match the current task head"
            + (f"; missing {missing}" if missing else "")
            + (f"; unknown {extra}" if extra else "")
        )
    normalized: dict[str, Any] = {}
    for name, template in expected.items():
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{where} task head tensor {name!r} must be a Tensor")
        if tensor.dtype != torch.float32:
            raise ValueError(
                f"{where} task head tensor {name!r} must be float32, got {tensor.dtype}"
            )
        if tuple(tensor.shape) != tuple(template.shape):
            raise ValueError(
                f"{where} task head tensor {name!r} has shape {tuple(tensor.shape)}, "
                f"expected {tuple(template.shape)}"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{where} task head tensor {name!r} must be finite")
        normalized[name] = tensor
    module.load_state_dict(dict(normalized), strict=True)
    return normalized


def _validate_architecture(arch: object, upsample: object) -> tuple[str, int]:
    if arch not in _HEAD_ARCHS:
        raise ValueError(f"unknown head arch {arch!r}; expected {_HEAD_ARCHS}")
    upsample = _exact_int(upsample, "head upsample")
    if arch == "linear" and upsample != 1:
        raise ValueError("a linear head cannot upsample; use arch=decoder")
    if arch == "decoder" and upsample not in (2, 4):
        raise ValueError("decoder upsample must be 2 or 4")
    return str(arch), upsample


def _validate_decoder(decoder: object, arch: str) -> dict[str, int] | None:
    if arch == "linear":
        if decoder is not None:
            raise ValueError("a linear head decoder metadata must be null")
        return None
    if not isinstance(decoder, Mapping):
        raise ValueError("a decoder head needs decoder metadata")
    _require_fields(decoder, _DECODER_FIELDS, "decoder")
    width = _exact_int(decoder["width"], "decoder width", minimum=1)
    if width != 64:
        raise ValueError(f"decoder width must be 64, got {width}")
    return {"width": width}


def _validate_schema(payload: object) -> Any:
    from .records import ClassSchema

    if not isinstance(payload, Mapping):
        raise ValueError("class schema must be a mapping")
    try:
        return ClassSchema.from_json(payload)
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"class schema is invalid: {exc}") from exc


def _validate_ledger(payload: object) -> None:
    from .snapshots import _validate_ledger

    _validate_ledger(payload)  # type: ignore[arg-type]


def _validate_payload_misc(value: object, what: str) -> None:
    if not isinstance(value, list) or any(not isinstance(row, Mapping) for row in value):
        raise ValueError(f"{what} must be a list of mappings")


def validate_segment_model_payload(payload: Mapping[str, object]) -> dict[str, Any]:
    """Validate the one current fitted segmentation model structure."""
    try:
        if not isinstance(payload, Mapping):
            raise ValueError("model payload must be a mapping")
        _require_fields(payload, _MODEL_FIELDS, "model")
        if payload["format"] != HEAD_FORMAT:
            raise ValueError(
                f"model format must be {HEAD_FORMAT!r}, got {payload['format']!r}"
            )
        feature = validate_segment_feature(payload["feature"])  # type: ignore[arg-type]
        arch, upsample = _validate_architecture(payload["arch"], payload["upsample"])
        decoder = _validate_decoder(payload["decoder"], arch)
        schema = _validate_schema(payload["schema"])
        class_count = int(schema.class_count)
        fusion = _validate_fusion_object(
            payload["fusion"],
            feature,
            expected_recipe=None,
            where="fusion",
        )
        recipe = _parse_recipe(fusion["recipe"])
        _validate_recipe_feature(recipe, feature, "fusion")
        head_state = _validate_head_state(
            payload["head"],
            recipe=recipe,
            arch=arch,
            upsample=upsample,
            class_count=class_count,
            where="model",
            width=64,
        )
        tuned_blocks = _exact_int(
            payload["tuned_blocks"], "tuned_blocks", minimum=0
        )
        tuned_names = payload["tuned_names"]
        if not isinstance(tuned_names, (list, tuple)) or any(
            not isinstance(name, str) or not name for name in tuned_names
        ):
            raise ValueError("tuned_names must be a list of non-empty strings")
        if len(tuned_names) != tuned_blocks or len(set(tuned_names)) != tuned_blocks:
            raise ValueError("tuned_blocks, tuned_names and count disagree")
        tuned = _validate_tuned_mapping(
            payload["tuned"], count=tuned_blocks, where="model"
        )
        if list(tuned) != list(tuned_names):
            raise ValueError("tuned state names disagree with tuned_names")
        _validate_tuned_digest(tuned, payload["tuned_digest"], "model")
        selection = payload["selection"]
        if not isinstance(selection, Mapping):
            raise ValueError("selection must be a mapping")
        _require_fields(selection, _SELECTION_FIELDS, "selection")
        metric = selection["metric"]
        if metric not in ("miou", "boundary-iou"):
            raise ValueError("selection metric must be miou or boundary-iou")
        expected_score_name = (
            "foreground_boundary_iou" if metric == "boundary-iou" else "foreground_miou"
        )
        if selection["score_name"] != expected_score_name:
            raise ValueError("selection score_name disagrees with its metric")
        score = _number(selection["score"], "selection score")
        if payload["score_name"] != expected_score_name:
            raise ValueError("score_name disagrees with selection")
        if _number(payload["score"], "score") != score:
            raise ValueError("score disagrees with selection")
        selected_epoch = _exact_int(
            payload["selected_epoch"], "selected_epoch", minimum=1
        )
        network_size = _exact_int(
            payload["network_size"], "network_size", minimum=1
        )
        if network_size != int(feature["input_hw"][0]):
            raise ValueError("network_size does not match feature input_hw")
        _validate_payload_misc(payload["history"], "history")
        _validate_ledger(payload["lr_ledger"])
        _validate_payload_misc(payload["excluded_rows"], "excluded_rows")
        long_tail = payload["long_tail"]
        if not isinstance(long_tail, Mapping):
            raise ValueError("long_tail must be a mapping")
        _require_fields(long_tail, _LONG_TAIL_FIELDS, "long_tail")
        if long_tail["mode"] not in ("none", "ce"):
            raise ValueError("long_tail mode must be none or ce")
        counts = long_tail["counts"]
        if not isinstance(counts, (list, tuple)) or len(counts) != class_count:
            raise ValueError("long_tail counts must align with class channels")
        for value in counts:
            _exact_int(value, "long_tail count", minimum=0)
        normalized = dict(payload)
        normalized["feature"] = feature
        normalized["fusion"] = fusion
        normalized["arch"] = arch
        normalized["upsample"] = upsample
        normalized["decoder"] = decoder
        normalized["head"] = head_state
        normalized["tuned"] = tuned
        normalized["tuned_names"] = list(tuned_names)
        normalized["tuned_blocks"] = tuned_blocks
        normalized["history"] = [dict(row) for row in payload["history"]]
        normalized["excluded_rows"] = [dict(row) for row in payload["excluded_rows"]]
        normalized["selected_epoch"] = selected_epoch
        normalized["network_size"] = network_size
        return normalized
    except ValueError as exc:
        if str(exc).startswith(_MODEL_PREFIX):
            raise
        raise ValueError(f"{_MODEL_PREFIX}: {exc}") from exc


def _validate_settings(settings: object) -> dict[str, Any]:
    if not isinstance(settings, Mapping):
        raise ValueError("identity settings must be a mapping")
    keys = set(settings)
    missing = sorted(_SETTINGS_FIELDS - keys)
    unknown = sorted(keys - _SETTINGS_FIELDS - {"loss_version"})
    if missing or unknown:
        raise ValueError(
            "identity settings fields do not match the current format"
            + (f"; missing {missing}" if missing else "")
            + (f"; unknown {unknown}" if unknown else "")
        )
    learning_rate = _number(settings["learning_rate"], "learning_rate", positive=True)
    weight_decay = _number(settings["weight_decay"], "weight_decay", nonnegative=True)
    seed = _exact_int(settings["seed"], "seed", minimum=0)
    patience = settings["early_stopping_patience"]
    if patience is not None:
        patience = _exact_int(patience, "early_stopping_patience", minimum=1)
    save_every = _exact_int(settings["save_every_epochs"], "save_every_epochs", minimum=1)
    augmentation = settings["augmentation"]
    if augmentation not in ("none", "conservative", "native"):
        raise ValueError(f"unknown augmentation {augmentation!r}")
    long_tail = settings["long_tail"]
    if long_tail not in ("none", "ce"):
        raise ValueError(f"unknown long_tail mode {long_tail!r}")
    select_by = settings["select_by"]
    if select_by not in ("miou", "boundary-iou"):
        raise ValueError(f"unknown select_by {select_by!r}")
    boundary_weight = _number(
        settings["boundary_weight"], "boundary_weight", nonnegative=True
    )
    arch, upsample = _validate_architecture(settings["arch"], settings["upsample"])
    trainable_blocks = _exact_int(
        settings["trainable_blocks"], "trainable_blocks", minimum=0
    )
    if trainable_blocks and arch != "decoder":
        raise ValueError("trainable_blocks requires arch=decoder")
    backbone_learning_rate = _number(
        settings["backbone_learning_rate"], "backbone_learning_rate", positive=True
    )
    schedule = settings["lr_schedule"]
    if schedule not in _LR_SCHEDULES:
        raise ValueError(f"unknown lr_schedule {schedule!r}")
    warmup = _number(settings["warmup_epochs"], "warmup_epochs", nonnegative=True)
    if schedule != "warmup-cosine" and warmup:
        raise ValueError("warmup_epochs applies only to lr_schedule=warmup-cosine")
    batch_size = _exact_int(settings["batch_size"], "batch_size", minimum=1)
    uses_loss_version = boundary_weight > 0 or long_tail == "ce"
    if uses_loss_version:
        if "loss_version" not in settings or settings["loss_version"] != _LOSS_VERSION:
            raise ValueError(
                "loss_version must match the current boundary/long-tail loss rule"
            )
    elif "loss_version" in settings:
        raise ValueError(
            "loss_version is only valid when boundary_weight>0 or long_tail=ce"
        )
    normalized = {
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "seed": seed,
        "early_stopping_patience": patience,
        "save_every_epochs": save_every,
        "augmentation": str(augmentation),
        "long_tail": str(long_tail),
        "select_by": str(select_by),
        "boundary_weight": boundary_weight,
        "arch": arch,
        "upsample": upsample,
        "trainable_blocks": trainable_blocks,
        "backbone_learning_rate": backbone_learning_rate,
        "lr_schedule": str(schedule),
        "warmup_epochs": warmup,
        "batch_size": batch_size,
    }
    if uses_loss_version:
        normalized["loss_version"] = _LOSS_VERSION
    return normalized


def _validate_identity(payload: object) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("snapshot identity must be a mapping")
    _require_fields(payload, _IDENTITY_FIELDS, "identity")
    feature = validate_segment_feature(payload["feature"])  # type: ignore[arg-type]
    schema = _validate_schema(payload["schema"])
    for name in ("train", "val"):
        value = payload[name]
        if value is not None and not isinstance(value, str):
            raise ValueError(f"identity {name} must be text or null")
    settings = _validate_settings(payload["settings"])
    recipe = _parse_recipe(payload["fusion"])
    _validate_recipe_feature(recipe, feature, "identity fusion")
    return {
        "feature": feature,
        "schema": schema.to_json(),
        "train": payload["train"],
        "val": payload["val"],
        "settings": settings,
        "fusion": recipe.to_json(),
    }


def _expected_optimizer_names(
    recipe: Any,
    *,
    arch: str,
    upsample: int,
    class_count: int,
) -> list[str]:
    from ...vision.spatial_fusion import fusion_state_shapes
    from ...utils.checkpoint import preserved_rng
    from .model import make_task_head
    import torch

    with preserved_rng():
        head = make_task_head(
            _fusion_channels(recipe),
            class_count,
            torch.device("cpu"),
            arch=arch,
            upsample=upsample,
            width=64,
        )
    names = [f"head.{name}" for name, _ in head.named_parameters()]
    names += [
        f"fusion.{name}" for name in sorted(fusion_state_shapes(recipe))
    ]
    return names


def _fusion_channels(recipe: Any) -> int:
    from ...vision.spatial_fusion import fusion_output_channels

    return int(fusion_output_channels(recipe))


def _expected_optimizer_specs(
    parsed: list[list[str]],
    *,
    recipe: Any,
    arch: str,
    upsample: int,
    class_count: int,
    tuned: Mapping[str, Mapping[str, Any]],
) -> dict[str, tuple[tuple[int, ...], Any]]:
    from ...utils.checkpoint import preserved_rng
    from ...vision.spatial_fusion import fusion_state_shapes
    from .model import make_task_head
    import torch

    specs: dict[str, tuple[tuple[int, ...], Any]] = {}
    with preserved_rng():
        head = make_task_head(
            _fusion_channels(recipe),
            class_count,
            torch.device("cpu"),
            arch=arch,
            upsample=upsample,
            width=64,
        )
    head_params = dict(head.named_parameters())
    fusion_shapes = fusion_state_shapes(recipe)
    for name in parsed[0]:
        if name.startswith("head."):
            param = head_params.get(name[len("head."):])
            if param is None:
                raise ValueError(f"optimizer group 0 names unknown head parameter {name!r}")
            specs[name] = (tuple(int(v) for v in param.shape), param.dtype)
        elif name.startswith("fusion."):
            key = name[len("fusion."):]
            if key not in fusion_shapes:
                raise ValueError(f"optimizer group 0 names unknown fusion parameter {name!r}")
            specs[name] = (tuple(int(v) for v in fusion_shapes[key]), torch.float32)
        else:
            raise ValueError(f"optimizer group 0 names unknown parameter {name!r}")
    for name in (parsed[1] if len(parsed) > 1 else []):
        matched = None
        for block_name in sorted(tuned, key=len, reverse=True):
            prefix = f"backbone.{block_name}."
            if name.startswith(prefix):
                matched = (block_name, name[len(prefix):])
                break
        if matched is None:
            raise ValueError(f"optimizer group 1 names unknown parameter {name!r}")
        block_name, param_name = matched
        tensor = tuned[block_name].get(param_name)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(
                f"optimizer group 1 parameter {name!r} is missing from tuned state"
            )
        specs[name] = (tuple(int(v) for v in tensor.shape), tensor.dtype)
    return specs


def _validate_optimizer_group_settings(group: Mapping[str, Any], where: str) -> None:
    required = {"lr", "betas", "eps", "weight_decay", "amsgrad", "maximize", "params"}
    optional = {
        "foreach",
        "capturable",
        "differentiable",
        "fused",
        "decoupled_weight_decay",
    }
    keys = set(group)
    missing = sorted(required - keys)
    unknown = sorted(keys - required - optional)
    if missing or unknown:
        raise ValueError(
            f"{where} fields do not match the current optimizer format"
            + (f"; missing {missing}" if missing else "")
            + (f"; unknown {unknown}" if unknown else "")
        )
    lr = _number(group["lr"], f"{where} lr", positive=True)
    del lr
    _number(group["weight_decay"], f"{where} weight_decay", nonnegative=True)
    _number(group["eps"], f"{where} eps", positive=True)
    betas = group["betas"]
    if not isinstance(betas, (list, tuple)) or len(betas) != 2:
        raise ValueError(f"{where} betas must hold two numbers")
    for beta in betas:
        value = _number(beta, f"{where} beta")
        if not 0.0 <= value < 1.0:
            raise ValueError(f"{where} betas must lie in [0, 1)")
    if group["amsgrad"] is not False:
        raise ValueError(f"{where} amsgrad must be false")
    if group["maximize"] is not False:
        raise ValueError(f"{where} maximize must be false")
    for flag in ("capturable", "differentiable"):
        if flag in group and group[flag] is not False:
            raise ValueError(f"{where} {flag} must be false")
    for flag in ("foreach", "fused"):
        if flag in group and group[flag] not in (None, False):
            raise ValueError(f"{where} {flag} must be null or false")
    if "decoupled_weight_decay" in group and group["decoupled_weight_decay"] is not True:
        raise ValueError(f"{where} decoupled_weight_decay must be true for AdamW")


def _validate_optimizer(
    optimizer: object,
    names: object,
    *,
    trainable_blocks: int,
    tuned: Mapping[str, Any],
    recipe: Any,
    arch: str,
    upsample: int,
    class_count: int,
) -> list[list[str]]:
    import torch

    if not isinstance(optimizer, Mapping):
        raise ValueError("optimizer state must be a mapping")
    if set(optimizer) != {"state", "param_groups"}:
        raise ValueError("optimizer state must hold exactly state and param_groups")
    state = optimizer["state"]
    if not isinstance(state, Mapping):
        raise ValueError("optimizer state must be a mapping")
    groups = optimizer["param_groups"]
    if not isinstance(groups, list):
        raise ValueError("optimizer param_groups must be a list")
    if not isinstance(names, (list, tuple)):
        raise ValueError("optimizer_param_names must be a list of lists")
    expected_groups = 2 if trainable_blocks > 0 else 1
    if len(names) != expected_groups or len(groups) != expected_groups:
        raise ValueError(
            "optimizer parameter group layout disagrees with trainable_blocks"
        )
    parsed: list[list[str]] = []
    for group_names in names:
        if not isinstance(group_names, (list, tuple)) or any(
            not isinstance(name, str) or not name for name in group_names
        ):
            raise ValueError("optimizer_param_names must hold lists of names")
        if len(set(group_names)) != len(group_names):
            raise ValueError("optimizer_param_names repeats a parameter name")
        parsed.append(list(group_names))
    group0 = _expected_optimizer_names(
        recipe, arch=arch, upsample=upsample, class_count=class_count
    )
    if parsed[0] != group0:
        raise ValueError("optimizer group 0 parameter names do not match the current model")
    if trainable_blocks > 0:
        if not parsed[1] or any(not name.startswith("backbone.") for name in parsed[1]):
            raise ValueError(
                "optimizer group 1 must list backbone parameters in traversal order"
            )
        expected_backbone_count = sum(len(block) for block in tuned.values())
        if len(parsed[1]) != expected_backbone_count:
            raise ValueError(
                "optimizer group 1 parameter count disagrees with tuned block state"
            )
        for block_name in tuned:
            prefix = f"backbone.{block_name}."
            if not any(name.startswith(prefix) for name in parsed[1]):
                raise ValueError(
                    f"optimizer group 1 does not name tuned block {block_name!r}"
                )
    id_to_spec = _expected_optimizer_specs(
        parsed,
        recipe=recipe,
        arch=arch,
        upsample=upsample,
        class_count=class_count,
        tuned=tuned,
    )
    id_to_name: dict[int, str] = {}
    for index, group in enumerate(groups):
        if not isinstance(group, Mapping) or "params" not in group:
            raise ValueError("optimizer param groups must hold params")
        _validate_optimizer_group_settings(group, f"optimizer group {index}")
        params = group["params"]
        if not isinstance(params, list) or any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in params
        ):
            raise ValueError("optimizer param group params must be integer ids")
        if len(params) != len(parsed[index]):
            raise ValueError(
                "optimizer param group length disagrees with optimizer_param_names"
            )
        for param_id, name in zip(params, parsed[index]):
            if param_id in id_to_name:
                raise ValueError("optimizer parameter ids must be unique")
            id_to_name[param_id] = name
    for key, entry in state.items():
        if isinstance(key, bool) or not isinstance(key, int):
            raise ValueError("optimizer state keys must be integer parameter ids")
        if key not in id_to_name:
            raise ValueError(f"optimizer state holds orphan parameter id {key}")
        if not isinstance(entry, Mapping):
            raise ValueError(f"optimizer state entry {key} must be a mapping")
        if set(entry) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError(
                f"optimizer state entry {key} must hold exactly step, exp_avg and exp_avg_sq"
            )
        step = entry["step"]
        exp_avg = entry["exp_avg"]
        exp_avg_sq = entry["exp_avg_sq"]
        if not all(isinstance(tensor, torch.Tensor) for tensor in (step, exp_avg, exp_avg_sq)):
            raise ValueError(f"optimizer state entry {key} moments and step must be Tensors")
        if tuple(step.shape) != () or step.dtype != torch.float32:
            raise ValueError(f"optimizer state entry {key} step must be a float32 scalar")
        if not bool(torch.isfinite(step).all()) or float(step.item()) < 0.0:
            raise ValueError(f"optimizer state entry {key} step must be finite and nonnegative")
        shape, dtype = id_to_spec[id_to_name[key]]
        for name, tensor in (("exp_avg", exp_avg), ("exp_avg_sq", exp_avg_sq)):
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"optimizer state entry {key} {name} has shape "
                    f"{tuple(tensor.shape)}, expected {shape}"
                )
            if tensor.dtype != dtype:
                raise ValueError(
                    f"optimizer state entry {key} {name} has dtype {tensor.dtype}, "
                    f"expected {dtype}"
                )
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(
                    f"optimizer state entry {key} {name} must be finite"
                )
            if name == "exp_avg_sq" and bool((tensor < 0).any()):
                raise ValueError(
                    f"optimizer state entry {key} exp_avg_sq must be nonnegative"
                )
    return parsed


def _validate_accelerator_rng(value: object, backend: str) -> None:
    """Validate the optional semantic accelerator slot without touching hardware."""
    from ...utils.reproducibility import validate_rng_tensor_state

    if not isinstance(value, Mapping):
        raise ValueError("accelerator_rng must be a mapping")
    if backend == "cpu":
        raise ValueError(
            "accelerator_rng must be omitted when reproducibility backend is 'cpu'"
        )
    if backend == "cuda":
        if set(value) != {"cuda"}:
            raise ValueError(
                "accelerator_rng for backend 'cuda' must contain exactly the 'cuda' stream"
            )
        entries = value["cuda"]
        if not isinstance(entries, (list, tuple)) or not entries:
            raise ValueError(
                "accelerator_rng.cuda must be a nonempty sequence of CUDA RNG states"
            )
        for index, entry in enumerate(entries):
            validate_rng_tensor_state(
                entry, label=f"segment snapshot accelerator_rng.cuda[{index}]"
            )
        return
    if backend == "mps":
        if set(value) != {"mps"}:
            raise ValueError(
                "accelerator_rng for backend 'mps' must contain exactly the 'mps' stream"
            )
        validate_rng_tensor_state(
            value["mps"], label="segment snapshot accelerator_rng.mps"
        )
        return
    raise ValueError(
        f"accelerator_rng is not valid for reproducibility backend {backend!r}"
    )


def validate_segment_snapshot_payload(payload: Mapping[str, object]) -> dict[str, Any]:
    """Validate the one current segmentation training-snapshot structure."""
    try:
        if not isinstance(payload, Mapping):
            raise ValueError("snapshot payload must be a mapping")
        keys = set(payload)
        allowed = _SNAPSHOT_FIELDS | _SNAPSHOT_OPTIONAL_FIELDS
        missing = sorted(_SNAPSHOT_FIELDS - keys)
        unknown = sorted(keys - allowed)
        if missing or unknown:
            raise ValueError(
                "snapshot fields do not match the current format"
                + (f"; missing {missing}" if missing else "")
                + (f"; unknown {unknown}" if unknown else "")
            )
        if payload["format"] != SNAPSHOT_FORMAT:
            raise ValueError(
                f"snapshot format must be {SNAPSHOT_FORMAT!r}, got {payload['format']!r}"
            )
        run_id = payload["run_id"]
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("snapshot run_id must be non-empty text")
        epoch = _exact_int(payload["epoch"], "epoch", minimum=0)
        global_update = _exact_int(payload["global_update"], "global_update", minimum=0)
        identity = _validate_identity(payload["identity"])
        feature = identity["feature"]
        recipe = _parse_recipe(identity["fusion"])
        settings = identity["settings"]
        arch = settings["arch"]
        upsample = int(settings["upsample"])
        trainable_blocks = int(settings["trainable_blocks"])
        class_count = int(_validate_schema(identity["schema"]).class_count)
        fusion = _validate_fusion_object(
            payload["fusion"],
            feature,
            expected_recipe=recipe,
            where="snapshot fusion",
        )
        head_state = _validate_head_state(
            payload["head"],
            recipe=recipe,
            arch=arch,
            upsample=upsample,
            class_count=class_count,
            where="snapshot",
            width=64,
        )
        tuned = _validate_tuned_mapping(
            payload["tuned"],
            count=trainable_blocks,
            where="snapshot",
        )
        best = payload["best"]
        if not isinstance(best, Mapping):
            raise ValueError("snapshot best must be a mapping")
        _require_fields(best, _BEST_FIELDS, "best")
        best_head = best["head"]
        best_fusion = best["fusion"]
        best_epoch = best["epoch"]
        best_score = best["score"]
        best_score_name = best["score_name"]
        expected_score_name = (
            "foreground_boundary_iou"
            if settings["select_by"] == "boundary-iou"
            else "foreground_miou"
        )
        if best_score_name != expected_score_name:
            raise ValueError("best score_name disagrees with select_by")
        best_tuned: dict[str, Any]
        if best_head is None:
            if (
                best_epoch is not None
                or best_score is not None
                or best_fusion is not None
                or dict(best["tuned"] or {})
            ):
                raise ValueError("unselected best must carry no selected state")
            best_tuned = {}
        else:
            if best_epoch is None:
                raise ValueError("selected best needs an epoch")
            _exact_int(best_epoch, "best epoch", minimum=1)
            _number(best_score, "best score")
            best_tuned = _validate_tuned_mapping(
                best["tuned"],
                count=trainable_blocks,
                where="best",
            )
            if set(best_tuned) != set(tuned):
                raise ValueError("best tuned block names disagree with current tuned state")
            _validate_head_state(
                best_head,
                recipe=recipe,
                arch=arch,
                upsample=upsample,
                class_count=class_count,
                where="best",
                width=64,
            )
            if best_fusion is None:
                raise ValueError("selected best needs a fusion state")
            _validate_fusion_object(
                best_fusion,
                feature,
                expected_recipe=recipe,
                where="best fusion",
            )
            if (
                best_fusion.get("input_grid_hw") != fusion["input_grid_hw"]
                or best_fusion.get("stage_grid_hw") != fusion["stage_grid_hw"]
            ):
                raise ValueError("best fusion grids disagree with snapshot fusion")
        parsed_names = _validate_optimizer(
            payload["optimizer"],
            payload["optimizer_param_names"],
            trainable_blocks=trainable_blocks,
            tuned=tuned,
            recipe=recipe,
            arch=arch,
            upsample=upsample,
            class_count=class_count,
        )
        stopping = payload["stopping"]
        if not isinstance(stopping, Mapping):
            raise ValueError("stopping must be a mapping")
        _require_fields(stopping, _STOPPING_FIELDS, "stopping")
        _exact_int(stopping["since_best"], "stopping since_best", minimum=0)
        _validate_payload_misc(payload["history"], "history")
        _validate_payload_misc(payload["excluded_rows"], "excluded_rows")
        _validate_ledger(payload["lr_ledger"])
        import torch

        if not isinstance(payload["torch_rng"], torch.Tensor):
            raise ValueError("torch_rng must be a Tensor")
        if not isinstance(payload["numpy_rng"], Mapping):
            raise ValueError("numpy_rng must be a mapping")
        if not isinstance(payload["python_rng"], (tuple, list)):
            raise ValueError("python_rng must be a tuple")
        from ...utils.reproducibility import validate_loader_rng_state
        import random
        import numpy as np

        validate_loader_rng_state(
            payload["torch_rng"], label="segment snapshot torch_rng"
        )
        try:
            np.random.default_rng().bit_generator.state = payload["numpy_rng"]
        except (TypeError, ValueError) as exc:
            raise ValueError("segment snapshot numpy_rng is invalid") from exc
        try:
            python_state = tuple(payload["python_rng"])
            random.Random().setstate(
                (python_state[0], tuple(python_state[1]), python_state[2])
            )
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError("segment snapshot python_rng is invalid") from exc
        if "execution" in payload:
            execution = payload["execution"]
            if not isinstance(execution, Mapping):
                raise ValueError("execution must be a mapping")
            if execution.get("version") != 1:
                raise ValueError("unknown training execution version")
            if execution.get("mode") != "auto-spatial-cache":
                raise ValueError("unknown training execution mode")
            if not isinstance(execution.get("product_id"), str) or not execution.get("product_id"):
                raise ValueError("training execution product_id must be non-empty text")
        if "reproducibility" in payload:
            from ...utils.reproducibility import validate_reproducibility_settings

            _reproducibility = validate_reproducibility_settings(
                payload["reproducibility"], label="segment snapshot reproducibility"
            )
        else:
            _reproducibility = None
        if "accelerator_rng" in payload:
            if _reproducibility is None:
                raise ValueError(
                    "accelerator_rng requires saved reproducibility settings"
                )
            _validate_accelerator_rng(
                payload["accelerator_rng"], str(_reproducibility["backend"])
            )
        if "loader_rng" in payload:
            from ...utils.reproducibility import validate_loader_rng_state

            validate_loader_rng_state(
                payload["loader_rng"], label="segment snapshot loader_rng"
            )
        return {
            **dict(payload),
            "epoch": epoch,
            "global_update": global_update,
            "identity": identity,
            "fusion": fusion,
            "head": head_state,
            "tuned": tuned,
            "best": {
                **dict(best),
                "head": best_head,
                "tuned": best_tuned,
                "fusion": (
                    None
                    if best_fusion is None
                    else _validate_fusion_object(
                        best_fusion,
                        feature,
                        expected_recipe=recipe,
                        where="best fusion",
                    )
                ),
            },
            "optimizer_param_names": parsed_names,
        }
    except ValueError as exc:
        if str(exc).startswith(_SNAPSHOT_PREFIX):
            raise
        raise ValueError(f"{_SNAPSHOT_PREFIX}: {exc}") from exc
