"""Task-neutral scalar LR ledger and its ordered parameter-group envelope.

Extracted verbatim from the segment snapshot owner so pretrain, finetune and
downstream training reuse one discrete kernel. This module carries no loss,
task or artifact identity: callers keep their own persisted envelopes and only
share the scalar arithmetic plus the ordered group cursor.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .step_schedule import cosine_schedule

__all__ = [
    "LR_SCHEDULES",
    "build_lr_ledger",
    "extend_lr_ledger",
    "lr_at",
    "build_group_lr_state",
    "validate_group_lr_state",
    "apply_group_lr",
    "extend_group_lr_state",
]

LR_SCHEDULES = ("constant", "warmup-cosine")
COSINE_KERNEL = "stepwise-cosine-v1"
CONSTANT_KERNEL = "constant-v1"
_LEDGER_FIELDS = {
    "schedule",
    "kernel_version",
    "updates_per_epoch",
    "max_epochs",
    "final_lr",
    "segments",
    "next_update",
}
_GROUP_STATE_FIELDS = {"version", "completed_updates", "groups"}
_SEGMENT_FIELDS = {
    "first_update",
    "length",
    "kernel",
    "start_lr",
    "target_lr",
    "warmup_epochs",
    "start_warmup_value",
    "updates_per_epoch",
}
_GROUP_FIELDS = {"name", "parameter_names", "base_lr", "ledger"}
_DESCRIPTOR_FIELDS = {"name", "parameter_names", "base_lr"}


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _segment_schedule(segment: Mapping[str, Any]) -> np.ndarray:
    length = _positive_int(segment["length"], "segment length")
    if segment["kernel"] == CONSTANT_KERNEL:
        return np.full(length, np.float32(segment["start_lr"]), dtype=np.float32)
    if segment["kernel"] != COSINE_KERNEL:
        raise ValueError(f"unknown LR kernel {segment['kernel']!r}")
    # ``epochs=1`` expresses an absolute update count; the warmup fraction is
    # derived from the stored integer update count so the kernel's own flooring
    # reproduces the original boundary exactly.
    warmup_updates = min(
        max(0, int(segment.get("warmup_updates", 0))), length
    )
    return cosine_schedule(
        float(segment["start_lr"]),
        float(segment["target_lr"]),
        1,
        length,
        warmup_epochs=warmup_updates / length,
        start_warmup_value=float(segment["start_warmup_value"]),
    )


def _validate_ledger(ledger: Mapping[str, Any]) -> None:
    if not isinstance(ledger, Mapping) or set(ledger) != _LEDGER_FIELDS:
        raise ValueError(
            "LR ledger must hold exactly "
            f"{sorted(_LEDGER_FIELDS)}, got {sorted(ledger or {})}"
        )
    if ledger["schedule"] not in LR_SCHEDULES:
        raise ValueError(f"unknown LR schedule {ledger['schedule']!r}")
    updates_per_epoch = _positive_int(ledger["updates_per_epoch"], "updates_per_epoch")
    previous_end = 0
    for segment in ledger["segments"]:
        if not isinstance(segment, Mapping):
            raise ValueError("each ledger segment must be a mapping")
        first = int(segment["first_update"])
        length = _positive_int(segment["length"], "segment length")
        if first != previous_end:
            raise ValueError(
                f"LR ledger segments must be contiguous; expected first_update "
                f"{previous_end}, got {first}"
            )
        previous_end = first + length
        if first % updates_per_epoch:
            raise ValueError("ledger segments must start on an epoch boundary")
    if int(ledger["next_update"]) != previous_end:
        raise ValueError(
            f"LR ledger next_update {ledger['next_update']} does not match the "
            f"scheduled end {previous_end}"
        )


def build_lr_ledger(
    *,
    schedule: str,
    base_lr: float,
    updates_per_epoch: int,
    max_epochs: int,
    warmup_epochs: float = 0.0,
) -> dict[str, Any]:
    """Create the absolute segment ledger for a fresh training run."""
    if schedule not in LR_SCHEDULES:
        raise ValueError(f"unknown LR schedule {schedule!r}; expected {LR_SCHEDULES}")
    base_lr = float(base_lr)
    if not np.isfinite(base_lr) or base_lr <= 0:
        raise ValueError(f"base_lr must be finite and positive, got {base_lr!r}")
    updates_per_epoch = _positive_int(updates_per_epoch, "updates_per_epoch")
    max_epochs = _positive_int(max_epochs, "max_epochs")
    warmup_epochs = float(warmup_epochs)
    if not np.isfinite(warmup_epochs) or warmup_epochs < 0:
        raise ValueError(f"warmup_epochs must be finite and non-negative")
    horizon = updates_per_epoch * max_epochs
    if schedule == "constant":
        segment = {
            "first_update": 0,
            "length": horizon,
            "kernel": CONSTANT_KERNEL,
            "start_lr": base_lr,
            "target_lr": base_lr,
            "warmup_epochs": 0.0,
            "start_warmup_value": base_lr,
            "updates_per_epoch": updates_per_epoch,
        }
        final_lr = base_lr
    else:
        final_lr = 0.01 * base_lr
        warmup_updates = min(int(warmup_epochs * updates_per_epoch), horizon)
        segment = {
            "first_update": 0,
            "length": horizon,
            "kernel": COSINE_KERNEL,
            "start_lr": base_lr,
            "target_lr": final_lr,
            "warmup_epochs": warmup_epochs,
            "warmup_updates": warmup_updates,
            "start_warmup_value": 0.1 * base_lr,
            "updates_per_epoch": updates_per_epoch,
        }
    ledger = {
        "schedule": schedule,
        "kernel_version": COSINE_KERNEL if schedule == "warmup-cosine" else CONSTANT_KERNEL,
        "updates_per_epoch": updates_per_epoch,
        "max_epochs": max_epochs,
        "final_lr": final_lr,
        "segments": [segment],
        "next_update": horizon,
    }
    _validate_ledger(ledger)
    return ledger


def lr_at(ledger: Mapping[str, Any], update: int) -> float:
    """Scheduled LR at one absolute (0-based) update index."""
    _validate_ledger(ledger)
    if isinstance(update, bool) or not isinstance(update, int):
        raise ValueError(f"update must be an integer, got {update!r}")
    if update < 0 or update >= int(ledger["next_update"]):
        raise ValueError(
            f"update {update} is outside the scheduled range "
            f"[0,{ledger['next_update']})"
        )
    for segment in ledger["segments"]:
        first = int(segment["first_update"])
        if first <= update < first + int(segment["length"]):
            scheduled = _segment_schedule(segment)
            return float(scheduled[update - first])
    raise ValueError(f"update {update} is not covered by any ledger segment")


def extend_lr_ledger(
    ledger: Mapping[str, Any], *, max_epochs: int
) -> dict[str, Any]:
    """Append updates beyond the current horizon without touching prior segments."""
    _validate_ledger(ledger)
    max_epochs = _positive_int(max_epochs, "max_epochs")
    updates_per_epoch = int(ledger["updates_per_epoch"])
    previous_total = int(ledger["next_update"])
    new_total = updates_per_epoch * max_epochs
    if new_total <= previous_total:
        raise ValueError(
            f"extended max_epochs={max_epochs} keeps {new_total} update(s), not "
            f"more than the scheduled {previous_total}"
        )
    added = new_total - previous_total
    last_lr = lr_at(ledger, previous_total - 1)
    if ledger["schedule"] == "constant":
        segment = {
            "first_update": previous_total,
            "length": added,
            "kernel": CONSTANT_KERNEL,
            "start_lr": float(ledger["final_lr"]),
            "target_lr": float(ledger["final_lr"]),
            "warmup_epochs": 0.0,
            "start_warmup_value": float(ledger["final_lr"]),
            "updates_per_epoch": updates_per_epoch,
        }
    else:
        # Same discrete cosine kernel, appended from the last scheduled LR to the
        # recorded final target; no new warmup.
        segment = {
            "first_update": previous_total,
            "length": added,
            "kernel": COSINE_KERNEL,
            "start_lr": float(last_lr),
            "target_lr": float(ledger["final_lr"]),
            "warmup_epochs": 0.0,
            "warmup_updates": 0,
            "start_warmup_value": float(last_lr),
            "updates_per_epoch": updates_per_epoch,
        }
    extended = {
        **ledger,
        "max_epochs": max_epochs,
        "segments": [*ledger["segments"], segment],
        "next_update": new_total,
    }
    _validate_ledger(extended)
    return extended


# -- ordered parameter-group envelope ------------------------------------


def _group_descriptors(groups: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate optimizer-ordered group descriptors and copy them."""
    if isinstance(groups, (str, bytes)) or not isinstance(groups, Sequence):
        raise ValueError("LR groups must be an ordered sequence of mappings")
    if not groups:
        raise ValueError("at least one LR group is required")
    descriptors: list[dict[str, Any]] = []
    names: list[str] = []
    for group in groups:
        if not isinstance(group, Mapping) or set(group) != _DESCRIPTOR_FIELDS:
            raise ValueError(
                f"LR group descriptor must hold exactly {sorted(_DESCRIPTOR_FIELDS)}, "
                f"got {sorted(group or {})}"
            )
        name = group["name"]
        if not isinstance(name, str) or not name:
            raise ValueError(f"LR group name must be a non-empty string, got {name!r}")
        if name in names:
            raise ValueError(f"duplicate LR group name {name!r}")
        parameter_names = group["parameter_names"]
        if isinstance(parameter_names, (str, bytes)) or not isinstance(
            parameter_names, Sequence
        ):
            raise ValueError(f"group {name!r} parameter_names must be a sequence")
        if not parameter_names:
            raise ValueError(f"group {name!r} must name at least one parameter")
        seen: set[str] = set()
        for parameter_name in parameter_names:
            if not isinstance(parameter_name, str) or not parameter_name:
                raise ValueError(
                    f"group {name!r} parameter name {parameter_name!r} is not a "
                    "non-empty string"
                )
            if parameter_name in seen:
                raise ValueError(
                    f"group {name!r} repeats parameter {parameter_name!r}"
                )
            seen.add(parameter_name)
        base_lr = group["base_lr"]
        if isinstance(base_lr, bool) or not isinstance(base_lr, (int, float)):
            raise ValueError(f"group {name!r} base_lr must be a number, got {base_lr!r}")
        if not np.isfinite(float(base_lr)) or float(base_lr) <= 0:
            raise ValueError(
                f"group {name!r} base_lr must be finite and positive, got {base_lr!r}"
            )
        names.append(name)
        descriptors.append(
            {
                "name": name,
                "parameter_names": list(parameter_names),
                "base_lr": float(base_lr),
            }
        )
    return descriptors


def build_group_lr_state(
    groups: Sequence[Mapping[str, Any]],
    *,
    schedule: str,
    updates_per_epoch: int,
    max_epochs: int,
    warmup_epochs: float = 0.0,
) -> dict[str, Any]:
    """Create a fresh ordered-group envelope with one scalar ledger per group."""
    descriptors = _group_descriptors(groups)
    state = {
        "version": 1,
        "completed_updates": 0,
        "groups": [
            dict(
                descriptor,
                ledger=build_lr_ledger(
                    schedule=schedule,
                    base_lr=descriptor["base_lr"],
                    updates_per_epoch=updates_per_epoch,
                    max_epochs=max_epochs,
                    warmup_epochs=warmup_epochs,
                ),
            )
            for descriptor in descriptors
        ],
    }
    validate_group_lr_state(state, descriptors)
    return state


def validate_group_lr_state(
    state: Mapping[str, Any], groups: Sequence[Mapping[str, Any]]
) -> None:
    """Check the cursor, group identity/order and shared scalar horizons."""
    if not isinstance(state, Mapping) or set(state) != _GROUP_STATE_FIELDS:
        raise ValueError(
            f"LR schedule state must hold exactly {sorted(_GROUP_STATE_FIELDS)}, "
            f"got {sorted(state or {})}"
        )
    version = state["version"]
    if isinstance(version, bool) or version != 1:
        raise ValueError(f"unsupported LR schedule state version {version!r}")
    completed = state["completed_updates"]
    if isinstance(completed, bool) or not isinstance(completed, int) or completed < 0:
        raise ValueError(
            f"completed_updates must be a non-negative integer, got {completed!r}"
        )
    descriptors = _group_descriptors(groups)
    stored = state["groups"]
    if isinstance(stored, (str, bytes)) or not isinstance(stored, Sequence):
        raise ValueError("LR schedule state groups must be an ordered sequence")
    if len(stored) != len(descriptors):
        raise ValueError(
            f"LR schedule state holds {len(stored)} group(s), the optimizer has "
            f"{len(descriptors)} in this order"
        )
    horizon: int | None = None
    updates_per_epoch: int | None = None
    for stored_group, descriptor in zip(stored, descriptors):
        if not isinstance(stored_group, Mapping) or set(stored_group) != _GROUP_FIELDS:
            raise ValueError(
                f"stored LR group must hold exactly {sorted(_GROUP_FIELDS)}, got "
                f"{sorted(stored_group or {})}"
            )
        if stored_group["name"] != descriptor["name"]:
            raise ValueError(
                f"LR group order/name mismatch: stored {stored_group['name']!r}, "
                f"expected {descriptor['name']!r}"
            )
        if list(stored_group["parameter_names"]) != descriptor["parameter_names"]:
            raise ValueError(
                f"LR group {descriptor['name']!r} parameter order drifted from "
                f"{descriptor['parameter_names']}"
            )
        if float(stored_group["base_lr"]) != descriptor["base_lr"]:
            raise ValueError(
                f"LR group {descriptor['name']!r} base_lr is "
                f"{stored_group['base_lr']!r}, expected {descriptor['base_lr']!r}"
            )
        ledger = stored_group["ledger"]
        _validate_ledger(ledger)
        for segment in ledger["segments"]:
            expected = _SEGMENT_FIELDS | (
                {"warmup_updates"} if segment["kernel"] == COSINE_KERNEL else set()
            )
            if set(segment) != expected:
                raise ValueError(
                    "LR ledger segment must hold exactly "
                    f"{sorted(expected)}, got {sorted(segment)}"
                )
        if float(ledger["segments"][0]["start_lr"]) != descriptor["base_lr"]:
            raise ValueError(
                f"LR group {descriptor['name']!r} base_lr and its ledger start_lr differ"
            )
        if updates_per_epoch is None:
            updates_per_epoch = int(ledger["updates_per_epoch"])
            horizon = int(ledger["next_update"])
        elif int(ledger["updates_per_epoch"]) != updates_per_epoch:
            raise ValueError("LR groups disagree on updates_per_epoch")
        elif int(ledger["next_update"]) != horizon:
            raise ValueError("LR groups disagree on their scheduled horizons")
    assert horizon is not None and updates_per_epoch is not None
    if completed > horizon:
        raise ValueError(
            f"completed_updates {completed} is beyond the scheduled horizon {horizon}"
        )


def apply_group_lr(state: Mapping[str, Any], optimizer: torch.optim.Optimizer) -> None:
    """Set every group LR for the current cursor without consuming an update."""
    stored = state.get("groups") if isinstance(state, Mapping) else None
    if isinstance(stored, (str, bytes)) or not isinstance(stored, Sequence):
        raise ValueError("LR schedule state groups must be an ordered sequence")
    descriptors = [
        {key: group[key] for key in _DESCRIPTOR_FIELDS if key in group}
        for group in stored
        if isinstance(group, Mapping)
    ]
    validate_group_lr_state(state, descriptors)
    completed = int(state["completed_updates"])
    if len(optimizer.param_groups) != len(descriptors):
        raise ValueError(
            f"optimizer holds {len(optimizer.param_groups)} group(s), the LR "
            f"schedule state holds {len(descriptors)}"
        )
    planned: list[float] = []
    for index, (group, descriptor, parameter_group) in enumerate(
        zip(stored, descriptors, optimizer.param_groups)
    ):
        if len(parameter_group["params"]) != len(descriptor["parameter_names"]):
            raise ValueError(
                f"optimizer group {index} holds {len(parameter_group['params'])} "
                f"parameter(s), the LR state names "
                f"{len(descriptor['parameter_names'])}"
            )
        ledger = group["ledger"]
        horizon = int(ledger["next_update"])
        if completed >= horizon:
            raise ValueError(
                f"LR horizon completed at {horizon} update(s); extend the LR "
                "schedule before another optimizer update"
            )
        if completed > 0:
            expected = lr_at(ledger, completed - 1)
            applied = float(parameter_group["lr"])
            if not np.isclose(applied, expected, rtol=1e-6, atol=0.0):
                raise ValueError(
                    f"optimizer group {index} carries the applied LR {applied!r}, "
                    f"but the LR ledger records {expected!r} at update {completed - 1}"
                )
        planned.append(lr_at(ledger, completed))
    for parameter_group, learning_rate in zip(optimizer.param_groups, planned):
        parameter_group["lr"] = learning_rate


def extend_group_lr_state(
    state: Mapping[str, Any], *, max_epochs: int
) -> dict[str, Any]:
    """Extend every group ledger to a later epoch horizon; keep the cursor."""
    stored = state.get("groups") if isinstance(state, Mapping) else None
    if isinstance(stored, (str, bytes)) or not isinstance(stored, Sequence):
        raise ValueError("LR schedule state groups must be an ordered sequence")
    descriptors = [
        {key: group[key] for key in _DESCRIPTOR_FIELDS if key in group}
        for group in stored
        if isinstance(group, Mapping)
    ]
    validate_group_lr_state(state, descriptors)
    extended = {
        **state,
        "groups": [
            dict(
                {key: group[key] for key in _DESCRIPTOR_FIELDS},
                ledger=extend_lr_ledger(group["ledger"], max_epochs=max_epochs),
            )
            for group in stored
        ],
    }
    validate_group_lr_state(extended, descriptors)
    return extended
