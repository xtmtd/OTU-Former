"""Epoch-boundary state for downstream fits; inference heads stay separate."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

import numpy as np
import torch

from otuformer.constants import (
    DOWNSTREAM_FIT_OPTIONS,
    DOWNSTREAM_FIT_OPTIONS_V2,
    DOWNSTREAM_FIT_OPTIONS_V3,
)
from otuformer.utils.io import write_json_atomic

from .head import EpochRecord, compatible_legacy_branch


def _compatible_binding(recorded, current):
    """Keep original bytes/roles exact while allowing later additive source evidence."""
    from .data import merge_feature_sources

    old_feature = dict(recorded["feature_identity"])
    new_feature = dict(current["feature_identity"])
    merge_feature_sources([old_feature, new_feature])
    # The source kind is compared symmetrically, including a missing (legacy)
    # side: an adapted identity must never silently become a legacy one.
    if old_feature.get("source_kind") != new_feature.get("source_kind"):
        return False
    for key in ("source", "source_verification", "legacy_branch_aliases"):
        old_feature.pop(key, None)
        new_feature.pop(key, None)
    if compatible_legacy_branch(recorded["feature_identity"], current["feature_identity"]):
        old_feature["branch"] = new_feature["branch"]
    return {**recorded, "feature_identity": old_feature} == {**current, "feature_identity": new_feature}

def _merge_binding(recorded, current):
    from .data import merge_feature_sources

    if not _compatible_binding(recorded, current):
        raise ValueError("feature identity, training/validation data, or class order does not match")
    feature = {**current["feature_identity"],
               **merge_feature_sources([recorded["feature_identity"], current["feature_identity"]])}
    return {**current, "feature_identity": feature}


LATEST = "head_latest.pth"
RUN_ID = "training_run.json"
#: Snapshot versions. A fresh run writes v2; a v1 continuation keeps writing v1
#: with its historical shape, and a v2 continuation writes v2.
SNAPSHOT_VERSION = 1
SNAPSHOT_VERSION_CURRENT = 2
SNAPSHOT_VERSION_READOUT = 3
V1_FIT_FIELDS = {
    "epoch", "completed_steps", "total_steps", "linear", "optimizer", "rng",
    "history", "selected_epoch", "best_score", "best_weight", "best_bias",
    "best_non_uniform", "used_non_uniform_any", "stale_epochs", "stop_reason",
}
V2_ONLINE_FIT_FIELDS = {"backbone", "best_backbone", "device_rng"}
V2_FIT_FIELDS = V1_FIT_FIELDS | {
    "numeric_mode", "lr_schedule_state", "augmentation_state",
}
V3_READOUT_FIT_FIELDS = V2_FIT_FIELDS | {
    "readout", "best_readout", "best_completed_steps",
    "readout_binding", "best_readout_binding", "source_cache_identity",
}
NUMERIC_MODES = ("frozen-cpu-float64", "online-float32")


def _exact_int(value: Any, name: str, *, minimum: int = 0) -> int:
    """Read a persisted integer without coercing floats, booleans or strings."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(
            f"{name} must be an integer >= {minimum}, got {value!r}"
        )
    return int(value)
AUGMENTATION_STATE_FIELDS = {
    "version", "profile", "config", "eval_transform", "image_size", "seed",
    "rng_policy", "num_workers",
}
AUGMENTATION_RNG_POLICY = "classify-sample-epoch-sha256-torch-v1"


def fit_state_for_version(state, version):
    """Project one fit state onto the snapshot version's exact field set."""
    if version == SNAPSHOT_VERSION_READOUT:
        missing = V3_READOUT_FIT_FIELDS - set(state)
        if missing:
            raise ValueError(f"a v3 snapshot requires {sorted(missing)}")
        projected = {key: value for key, value in state.items() if key in V3_READOUT_FIT_FIELDS}
        if projected["numeric_mode"] == "online-float32":
            missing = V2_ONLINE_FIT_FIELDS - set(state)
            if missing:
                raise ValueError(f"an online v3 snapshot requires {sorted(missing)}")
            projected.update({key: state[key] for key in V2_ONLINE_FIT_FIELDS})
        return projected
    if version == SNAPSHOT_VERSION_CURRENT:
        missing = V2_FIT_FIELDS - set(state)
        if missing:
            raise ValueError(
                f"a v2 snapshot requires {sorted(missing)}"
            )
        projected = {key: value for key, value in state.items() if key in V2_FIT_FIELDS}
        if projected["numeric_mode"] == "online-float32":
            missing = V2_ONLINE_FIT_FIELDS - set(state)
            if missing:
                raise ValueError(
                    f"an online v2 snapshot requires {sorted(missing)}"
                )
            projected.update(
                {key: state[key] for key in V2_ONLINE_FIT_FIELDS}
            )
        return projected
    if version == SNAPSHOT_VERSION:
        missing = V1_FIT_FIELDS - set(state)
        if missing:
            raise ValueError(f"a v1 snapshot requires {sorted(missing)}")
        return {key: value for key, value in state.items() if key in V1_FIT_FIELDS}
    raise ValueError(f"unsupported training snapshot version {version!r}")


def validate_augmentation_state(
    state,
    *,
    expected_profile,
    expected_size,
    expected_transform,
    expected_seed,
    num_workers,
):
    """Validate a v2 classify augmentation recipe against the current builder."""
    from otuformer.downstream.classify.features import augmentation_config

    current_config = augmentation_config(expected_profile, int(expected_size))

    if not isinstance(state, dict) or set(state) != AUGMENTATION_STATE_FIELDS:
        raise ValueError(
            "fit.augmentation_state must hold exactly "
            f"{sorted(AUGMENTATION_STATE_FIELDS)}"
        )
    if isinstance(state["version"], bool) or state["version"] != 1:
        raise ValueError("unsupported augmentation_state version")
    if state["rng_policy"] != AUGMENTATION_RNG_POLICY:
        raise ValueError(
            f"unknown augmentation RNG policy {state['rng_policy']!r}; expected "
            f"{AUGMENTATION_RNG_POLICY!r}"
        )
    if state["profile"] != expected_profile:
        raise ValueError(
            f"augmentation profile {state['profile']!r} does not match the "
            f"resolved {expected_profile!r} profile"
        )
    if int(state["image_size"]) != int(expected_size):
        raise ValueError("augmentation_state image_size does not match the resolved image size")
    if state["eval_transform"] != expected_transform:
        raise ValueError(
            f"augmentation_state eval_transform {state['eval_transform']!r} does "
            f"not match the resolved {expected_transform!r}"
        )
    if int(state["seed"]) != int(expected_seed):
        raise ValueError("augmentation_state seed does not match the resolved seed")
    if state["config"] != current_config:
        raise ValueError(
            "the expanded augmentation recipe differs from the saved one; "
            "rejecting the resume instead of silently training a new recipe"
        )
    if int(state["num_workers"]) != int(num_workers):
        raise ValueError(
            "augmentation_state num_workers differs from this invocation; "
            "image batches would be produced by a different pipeline"
        )


def prepare_resume(path, out_dir, settings, explicit, binding):
    """Validate a snapshot and inherited settings without touching the output."""
    path = Path(path)
    try:
        data = path.read_bytes()
        snapshot = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        version = (
            snapshot.get("training_snapshot_version")
            if isinstance(snapshot, dict)
            else None
        )
        if version not in (SNAPSHOT_VERSION, SNAPSHOT_VERSION_CURRENT, SNAPSHOT_VERSION_READOUT):
            raise ValueError(
                "expected a downstream training snapshot, not an inference head"
            )
        required_snapshot = {"run_id", "binding", "settings", "fit", "lineage"}
        if not required_snapshot.issubset(snapshot):
            raise ValueError(f"incomplete snapshot fields: {sorted(required_snapshot - snapshot.keys())}")
        binding = _merge_binding(snapshot["binding"], binding)
        fit = snapshot["fit"]
        saved = snapshot["settings"]
        required_fit = set(V1_FIT_FIELDS)
        if version in (SNAPSHOT_VERSION_CURRENT, SNAPSHOT_VERSION_READOUT):
            required_fit |= {
                "numeric_mode", "lr_schedule_state", "augmentation_state",
            }
        if version == SNAPSHOT_VERSION_READOUT:
            required_fit |= V3_READOUT_FIT_FIELDS - V2_FIT_FIELDS
            if fit.get("numeric_mode") not in NUMERIC_MODES:
                raise ValueError("invalid v2 numeric mode")
            if fit.get("numeric_mode") == "online-float32":
                required_fit |= V2_ONLINE_FIT_FIELDS
        if not isinstance(fit, dict) or not required_fit.issubset(fit):
            missing = required_fit - fit.keys() if isinstance(fit, dict) else required_fit
            raise ValueError(f"incomplete fit state: {sorted(missing)}")
        if not isinstance(fit["linear"], dict) or set(fit["linear"]) != {"weight", "bias"}:
            raise ValueError("invalid linear state dictionary")
        if not torch.isfinite(torch.as_tensor(fit["best_score"])):
            raise ValueError("invalid best score")
        fit_options = (
            DOWNSTREAM_FIT_OPTIONS_V3
            if version == SNAPSHOT_VERSION_READOUT
            else DOWNSTREAM_FIT_OPTIONS_V2
            if version == SNAPSHOT_VERSION_CURRENT
            else DOWNSTREAM_FIT_OPTIONS
        )
        if not isinstance(saved, dict) or not set(fit_options).issubset(saved):
            raise ValueError("incomplete saved fit settings")
        if not isinstance(snapshot["run_id"], str) or not snapshot["run_id"]:
            raise ValueError("invalid run identity")
        epoch = fit["epoch"]
        history = [EpochRecord(**row) for row in fit["history"]]
        if epoch < 1 or len(history) != epoch or any(row.epoch != i for i, row in enumerate(history, 1)):
            raise ValueError("invalid epoch history")
        if not 1 <= fit["selected_epoch"] <= epoch or fit["total_steps"] < 1:
            raise ValueError("invalid selected epoch or schedule")
        width = binding["feature_identity"]["width"]
        class_count = len(binding["classes"])
        for weight, bias in ((fit["linear"]["weight"], fit["linear"]["bias"]), (fit["best_weight"], fit["best_bias"])):
            if weight.shape != (class_count, width) or bias.shape != (class_count,):
                raise ValueError("invalid linear tensor shapes")
            if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
                raise ValueError("non-finite linear state")
        rng = np.random.default_rng()
        rng.bit_generator.state = fit["rng"]
        if version in (SNAPSHOT_VERSION_CURRENT, SNAPSHOT_VERSION_READOUT):
            from otuformer.training.lr_ledger import validate_group_lr_state

            lr_state = fit["lr_schedule_state"]
            if not isinstance(lr_state, dict):
                raise ValueError("invalid v2 LR schedule state")
            groups = lr_state.get("groups") or []
            descriptors = [
                {
                    "name": group["name"],
                    "parameter_names": list(group["parameter_names"]),
                    "base_lr": group["base_lr"],
                }
                for group in groups
                if isinstance(group, dict) and {"name", "parameter_names", "base_lr"} <= set(group)
            ]
            if len(descriptors) != len(groups):
                raise ValueError("invalid v2 LR group record")
            validate_group_lr_state(lr_state, descriptors)
            if _exact_int(
                lr_state["completed_updates"], "LR schedule completed_updates"
            ) != _exact_int(fit["completed_steps"], "completed_steps"):
                raise ValueError(
                    "the LR cursor and the recorded optimizer update count disagree"
                )
            recorded_size = binding["feature_identity"].get("image_size")
            state_size = (
                fit["augmentation_state"].get("image_size")
                if isinstance(fit["augmentation_state"], dict)
                else None
            )
            if version == SNAPSHOT_VERSION_READOUT:
                from otuformer.vision.readout_artifact import BINDING_FIELDS

                for name in ("readout_binding", "best_readout_binding"):
                    value = fit.get(name)
                    if not isinstance(value, Mapping) or set(value) != set(BINDING_FIELDS):
                        raise ValueError(f"a v3 snapshot requires the {name} record")
                for name in ("readout", "best_readout"):
                    value = fit.get(name)
                    if not isinstance(value, dict):
                        raise ValueError(f"a v3 snapshot requires the {name} state")
                if not isinstance(fit.get("source_cache_identity"), dict):
                    raise ValueError("a v3 snapshot requires source_cache_identity metadata")
                if not isinstance(fit.get("best_completed_steps"), int) or fit["best_completed_steps"] < 1:
                    raise ValueError("a v3 snapshot requires a positive best_completed_steps")
            validate_augmentation_state(
                fit["augmentation_state"],
                expected_profile=saved["augmentation"],
                expected_size=(
                    int(recorded_size)
                    if recorded_size is not None
                    else int(state_size or 0)
                ),
                expected_transform=str(settings.get("eval_transform", "center-crop")),
                expected_seed=int(saved["seed"]),
                num_workers=int(settings.get("num_workers", 0) or 0),
            )
            if fit["numeric_mode"] == "online-float32":
                for name in V2_ONLINE_FIT_FIELDS:
                    value = fit[name]
                    if not isinstance(value, dict) and name != "device_rng":
                        raise ValueError(f"invalid v2 {name} state")
                if not isinstance(fit["backbone"], dict) or not fit["backbone"]:
                    raise ValueError("invalid v2 current backbone state")
                if not isinstance(fit["best_backbone"], dict) or set(fit["best_backbone"]) != set(fit["backbone"]):
                    raise ValueError("invalid v2 best backbone state")
                if "cpu" not in fit["device_rng"]:
                    raise ValueError("invalid v2 device RNG state")
        if fit["completed_steps"] != history[-1].completed_steps or fit["completed_steps"] < 1:
            raise ValueError("invalid optimizer update count")
        if fit["stop_reason"] not in (None, "max_epochs", "patience") or fit["stale_epochs"] < 0:
            raise ValueError("invalid early stop state")
        optimizer = fit["optimizer"]
        if not isinstance(optimizer, dict) or not isinstance(optimizer.get("param_groups"), list):
            raise ValueError("invalid AdamW state")
        online_snapshot = (
            version in (SNAPSHOT_VERSION_CURRENT, SNAPSHOT_VERSION_READOUT)
            and fit.get("numeric_mode") == "online-float32"
        )
        readout_weighted = (
            version == SNAPSHOT_VERSION_READOUT
            and "layer_weight_logits" in fit.get("readout", {})
        )
        expected_groups = (2 if online_snapshot else 1) + (1 if readout_weighted else 0)
        if len(optimizer["param_groups"]) != expected_groups:
            raise ValueError("invalid AdamW parameter groups")
        group = optimizer["param_groups"][0]
        required = {"params", "lr", "betas", "eps", "weight_decay", "amsgrad"}
        if not isinstance(group, dict) or not required.issubset(group):
            raise ValueError("incomplete AdamW parameter group")
        betas = group["betas"]
        if (not isinstance(betas, (list, tuple)) or len(betas) != 2
                or any(not isinstance(beta, (int, float)) or not 0 <= beta < 1 for beta in betas)
                or not isinstance(group["params"], list)
                or len(group["params"]) != (2 if not online_snapshot else 2)):
            raise ValueError("invalid AdamW parameter group settings")
        params = [item for parameter_group in optimizer["param_groups"] for item in parameter_group["params"]]
        if len(set(params)) != len(params) or set(params) != set(optimizer["state"]):
            raise ValueError("missing AdamW state for a trainable parameter")
        for index, tensor in zip(group["params"], (fit["linear"]["weight"], fit["linear"]["bias"])):
            moments = optimizer["state"][index]
            if not {"step", "exp_avg", "exp_avg_sq"}.issubset(moments):
                raise ValueError("incomplete AdamW moments")
            if moments["step"].item() != fit["completed_steps"]:
                raise ValueError("invalid AdamW step")
            for name in ("exp_avg", "exp_avg_sq"):
                if moments[name].shape != tensor.shape or not torch.isfinite(moments[name]).all():
                    raise ValueError("invalid AdamW moment")
        if version in (SNAPSHOT_VERSION_CURRENT, SNAPSHOT_VERSION_READOUT):
            from otuformer.training.lr_ledger import lr_at

            lr_groups = (fit.get("lr_schedule_state") or {}).get("groups") or []
            if len(lr_groups) != len(optimizer["param_groups"]):
                raise ValueError(
                    "the saved LR groups and optimizer groups disagree in count"
                )
            cursor = _exact_int(
                (fit.get("lr_schedule_state") or {})["completed_updates"],
                "LR schedule completed_updates",
            )
            for index, (lr_group, parameter_group) in enumerate(
                zip(lr_groups, optimizer["param_groups"])
            ):
                ledger = lr_group["ledger"]
                expected = (
                    lr_at(ledger, cursor - 1)
                    if cursor > 0
                    else float(ledger["segments"][0]["start_lr"])
                )
                applied = parameter_group.get("lr")
                if isinstance(applied, bool) or not isinstance(applied, (int, float)):
                    raise ValueError(
                        f"invalid applied LR in optimizer group {index}"
                    )
                if not np.isclose(
                    float(applied), float(expected), rtol=1e-6, atol=0.0
                ):
                    raise ValueError(
                        f"optimizer group {index} carries the applied LR "
                        f"{applied!r}, but the LR ledger records {expected!r}"
                    )
        if online_snapshot:
            for parameter_group in optimizer["param_groups"][1:]:
                for index in parameter_group["params"]:
                    moments = optimizer["state"].get(index)
                    if not isinstance(moments, dict) or not {"step", "exp_avg", "exp_avg_sq"}.issubset(moments):
                        raise ValueError("incomplete AdamW moments")
                    if moments["step"].item() != fit["completed_steps"]:
                        raise ValueError("invalid AdamW step")
                    for name in ("exp_avg", "exp_avg_sq"):
                        if not torch.isfinite(moments[name]).all():
                            raise ValueError("invalid AdamW moment")
        if version == SNAPSHOT_VERSION:
            # A v1 continuation always resolves the historical frozen path.
            if int(settings.get("trainable_blocks") or 0) > 0:
                raise ValueError(
                    "a v1 snapshot continuation requires --trainable-blocks 0; "
                    "resume cannot add backbone training to a frozen run."
                )
            if "backbone_learning_rate" in explicit:
                raise ValueError(
                    "a v1 snapshot continuation rejects --backbone-learning-rate; "
                    "it records no backbone optimizer group."
                )
            if "lr_schedule" in explicit and str(
                settings.get("lr_schedule") or "constant"
            ) != "constant":
                raise ValueError(
                    "a v1 snapshot continuation keeps the historical constant "
                    "learning rate; start a new run to change the schedule."
                )
            if "warmup_epochs" in explicit and float(
                settings.get("warmup_epochs") or 0.0
            ) > 0:
                raise ValueError(
                    "a v1 snapshot continuation has no warmup phase; "
                    "--warmup-epochs is inactive."
                )
        inherited = {name: saved[name] for name in fit_options}
        if version in (SNAPSHOT_VERSION_CURRENT, SNAPSHOT_VERSION_READOUT):
            from otuformer.training.lr_ledger import LR_SCHEDULES

            _exact_int(
                inherited.get("trainable_blocks"),
                "saved trainable_blocks",
            )
            if inherited.get("lr_schedule") not in LR_SCHEDULES:
                raise ValueError(
                    "saved lr_schedule must be one of "
                    f"{LR_SCHEDULES}, got {inherited.get('lr_schedule')!r}"
                )
            warmup = inherited.get("warmup_epochs")
            if isinstance(warmup, bool) or not isinstance(warmup, (int, float)):
                raise ValueError(
                    f"saved warmup_epochs must be a number, got {warmup!r}"
                )
            if not np.isfinite(float(warmup)) or float(warmup) < 0:
                raise ValueError(
                    f"saved warmup_epochs must be finite and non-negative, got {warmup!r}"
                )
            # Omitted controls inherit the saved values, so the mode is compared
            # with the effective scope, not the raw call-site default.
            effective_online = int(inherited.get("trainable_blocks") or 0) > 0
            if (fit["numeric_mode"] == "online-float32") != effective_online:
                raise ValueError(
                    "the saved numeric/device mode does not match the effective "
                    f"trainable-block scope ({fit['numeric_mode']!r})"
                )
        if "max_epochs" in explicit:
            inherited["max_epochs"] = settings["max_epochs"]
        if inherited["max_epochs"] <= epoch:
            if "max_epochs" in explicit:
                raise ValueError("--max-epochs must exceed the saved epoch")
            raise ValueError("the saved epoch target is complete; set a larger --max-epochs to continue")
        if inherited["max_epochs"] < saved["max_epochs"]:
            raise ValueError("--max-epochs cannot shorten the saved target")
        for name in explicit.intersection(fit_options) - {"max_epochs", "save_every_epochs"}:
            if name == "early_stopping_patience" and fit["stop_reason"] == "patience":
                inherited[name] = settings[name]
            elif settings[name] != saved[name]:
                raise ValueError(f"--{name.replace('_', '-')} does not match the saved fit")
        if "save_every_epochs" in explicit:
            inherited["save_every_epochs"] = settings["save_every_epochs"]
        if fit["stop_reason"] == "patience" and inherited["early_stopping_patience"] == saved["early_stopping_patience"]:
            raise ValueError("resuming a patience-stopped fit requires a different explicit --early-stopping-patience")
        if inherited["long_tail"] != "cb-drw" and explicit.intersection({"drw_start_fraction", "drw_ramp_fraction"}):
            raise ValueError("CB-DRW fraction overrides require --long-tail cb-drw")
        out_dir = Path(out_dir).resolve()
        source_dir = path.resolve().parent
        in_place = out_dir == source_dir
        if in_place:
            if path.name != LATEST or path.resolve() != (out_dir / LATEST).resolve() or path.is_symlink():
                raise ValueError("an earlier snapshot must resume into a new output directory")
            for name in (
                RUN_ID, RUN_ID + ".tmp", "logs", "logs/downstream-classify-train.log",
                "logs/epoch_metrics.classify.csv", "training.json.part", "validation.json.part",
                "run_provenance.json.part",
            ):
                if (out_dir / name).is_symlink():
                    raise ValueError(f"in-place resume cannot write through a symlink: {name}")
            run = json.loads((out_dir / RUN_ID).read_text(encoding="utf-8"))
            if snapshot["run_id"] != run["run_id"]:
                raise ValueError("latest snapshot does not belong to this output directory")
            if run.get("latest_epoch") != epoch or run.get("latest_sha256") != hashlib.sha256(data).hexdigest():
                raise ValueError("latest snapshot does not match the latest published epoch and content; resume into a new output directory")
        return dict(settings=inherited, fit=fit, binding=binding, in_place=in_place,
                    snapshot_version=version,
                    run_id=snapshot["run_id"] if in_place else uuid4().hex,
                    lineage={"path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
                             "source_run_id": snapshot["run_id"], "epoch": epoch,
                             "patience_window_restarted": fit["stop_reason"] == "patience"})
    except Exception as error:
        raise ValueError(f"cannot resume from {path}: {error}") from error


def begin_run(out_dir, resume):
    run_id = resume["run_id"] if resume else uuid4().hex
    marker = {"run_id": run_id}
    if resume and resume.get("in_place"):
        marker.update(latest_epoch=resume["lineage"]["epoch"], latest_sha256=resume["lineage"]["sha256"])
    write_json_atomic(marker, out_dir / RUN_ID)
    return run_id


def save_snapshot(path, payload):
    """Publish a complete snapshot atomically in the destination directory."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        temporary.replace(path)
        if path.name == LATEST:
            write_json_atomic({"run_id": payload["run_id"], "latest_epoch": payload["fit"]["epoch"],
                               "latest_sha256": digest}, path.parent / RUN_ID)
    finally:
        temporary.unlink(missing_ok=True)


def peek_snapshot_settings(path):
    """Read only the saved settings of a training snapshot."""
    import io
    raw = Path(path).read_bytes()
    snapshot = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("settings"), dict):
        return None
    return snapshot["settings"]
