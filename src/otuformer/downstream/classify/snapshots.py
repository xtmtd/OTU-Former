"""Epoch-boundary state for downstream fits; inference heads stay separate."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from otuformer.constants import DOWNSTREAM_FIT_OPTIONS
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


def prepare_resume(path, out_dir, settings, explicit, binding):
    """Validate a snapshot and inherited settings without touching the output."""
    path = Path(path)
    try:
        data = path.read_bytes()
        snapshot = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if not isinstance(snapshot, dict) or snapshot.get("training_snapshot_version") != 1:
            raise ValueError("expected a downstream training snapshot, not an inference head")
        required_snapshot = {"run_id", "binding", "settings", "fit", "lineage"}
        if not required_snapshot.issubset(snapshot):
            raise ValueError(f"incomplete snapshot fields: {sorted(required_snapshot - snapshot.keys())}")
        binding = _merge_binding(snapshot["binding"], binding)
        fit = snapshot["fit"]
        saved = snapshot["settings"]
        required_fit = {
            "epoch", "completed_steps", "total_steps", "linear", "optimizer", "rng",
            "history", "selected_epoch", "best_score", "best_weight", "best_bias",
            "best_non_uniform", "used_non_uniform_any", "stale_epochs", "stop_reason",
        }
        if not isinstance(fit, dict) or not required_fit.issubset(fit):
            missing = required_fit - fit.keys() if isinstance(fit, dict) else required_fit
            raise ValueError(f"incomplete fit state: {sorted(missing)}")
        if not isinstance(fit["linear"], dict) or set(fit["linear"]) != {"weight", "bias"}:
            raise ValueError("invalid linear state dictionary")
        if not torch.isfinite(torch.as_tensor(fit["best_score"])):
            raise ValueError("invalid best score")
        if not isinstance(saved, dict) or not set(DOWNSTREAM_FIT_OPTIONS).issubset(saved):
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
        if fit["completed_steps"] != history[-1].completed_steps or fit["completed_steps"] < 1:
            raise ValueError("invalid optimizer update count")
        if fit["stop_reason"] not in (None, "max_epochs", "patience") or fit["stale_epochs"] < 0:
            raise ValueError("invalid early stop state")
        optimizer = fit["optimizer"]
        if not isinstance(optimizer, dict) or not isinstance(optimizer.get("param_groups"), list):
            raise ValueError("invalid AdamW state")
        if len(optimizer["param_groups"]) != 1:
            raise ValueError("invalid AdamW parameter groups")
        group = optimizer["param_groups"][0]
        required = {"params", "lr", "betas", "eps", "weight_decay", "amsgrad"}
        if not isinstance(group, dict) or not required.issubset(group):
            raise ValueError("incomplete AdamW parameter group")
        betas = group["betas"]
        if (not isinstance(betas, (list, tuple)) or len(betas) != 2
                or any(not isinstance(beta, (int, float)) or not 0 <= beta < 1 for beta in betas)
                or not isinstance(group["params"], list) or len(group["params"]) != 2):
            raise ValueError("invalid AdamW parameter group settings")
        params = group["params"]
        if set(params) != set(optimizer["state"]):
            raise ValueError("missing AdamW state for a linear parameter")
        for index, tensor in zip(params, (fit["linear"]["weight"], fit["linear"]["bias"])):
            moments = optimizer["state"][index]
            if not {"step", "exp_avg", "exp_avg_sq"}.issubset(moments):
                raise ValueError("incomplete AdamW moments")
            if moments["step"].item() != fit["completed_steps"]:
                raise ValueError("invalid AdamW step")
            for name in ("exp_avg", "exp_avg_sq"):
                if moments[name].shape != tensor.shape or not torch.isfinite(moments[name]).all():
                    raise ValueError("invalid AdamW moment")
        inherited = {name: saved[name] for name in DOWNSTREAM_FIT_OPTIONS}
        if "max_epochs" in explicit:
            inherited["max_epochs"] = settings["max_epochs"]
        if inherited["max_epochs"] <= epoch:
            if "max_epochs" in explicit:
                raise ValueError("--max-epochs must exceed the saved epoch")
            raise ValueError("the saved epoch target is complete; set a larger --max-epochs to continue")
        if inherited["max_epochs"] < saved["max_epochs"]:
            raise ValueError("--max-epochs cannot shorten the saved target")
        for name in explicit.intersection(DOWNSTREAM_FIT_OPTIONS) - {"max_epochs", "save_every_epochs"}:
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
