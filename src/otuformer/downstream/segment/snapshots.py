"""Segment training snapshots and the absolute stepwise LR ledger.

The ledger records every scheduled segment with its absolute update range and
kernel inputs, so a resume (or an interrupted extension) replays the original
trajectory instead of reconstructing a suffix from the last LR.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ...training.step_schedule import cosine_schedule

__all__ = [
    "LR_SCHEDULES",
    "build_lr_ledger",
    "extend_lr_ledger",
    "lr_at",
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
    """Create the absolute segment ledger for a fresh segment-training run."""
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


# -- restricted snapshots ------------------------------------------------

SNAPSHOT_FORMAT = "segment-training-snapshot-v1"
MARKER_FILENAME = "run_marker.json"


def _absolute(path: Path) -> Path:
    target = Path(path).expanduser()
    return target if target.is_absolute() else Path.cwd() / target


def require_managed_path(path: Path, out_dir: Path) -> Path:
    """Refuse a managed write that resolves or traverses outside the run root."""
    out = _absolute(out_dir).resolve()
    target = _absolute(path)
    resolved = target.resolve(strict=False)
    if resolved != out and out not in resolved.parents:
        raise ValueError(
            f"managed output {target} resolves outside the run directory {out}"
        )
    current = target
    while current != out:
        try:
            current.relative_to(out)
        except ValueError:  # pragma: no cover - resolved containment already decided
            break
        if current.is_symlink():
            raise ValueError(
                f"managed output {target} traverses the symlink {current}; "
                "segment writes stay inside the run directory"
            )
        if current == current.parent:  # pragma: no cover - filesystem root
            break
        current = current.parent
    return target


def _basic_types(value: Any, where: str) -> None:
    """Only restricted-load-compatible payloads may be persisted."""
    import torch

    if value is None or isinstance(value, (bool, int, float, str)):
        return
    if isinstance(value, torch.Tensor):
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _basic_types(item, where)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, (str, int)) or isinstance(key, bool):
                raise ValueError(f"{where} has a non-scalar key {key!r}")
            _basic_types(item, f"{where}.{key}")
        return
    raise ValueError(
        f"{where} holds {type(value).__name__}, which is not a restricted-load "
        "snapshot type"
    )


def save_training_snapshot(
    path: Path, state: Mapping[str, Any], *, out_dir: Path | None = None
) -> None:
    """Atomically write a resumable snapshot of basic types and tensors.

    Every managed target and its temporary sibling is checked before the write:
    a pre-existing ``history.csv``/snapshot symlink or an escaping temporary path
    must not let a run overwrite something outside its own directory.
    """
    import torch

    if state.get("format") != SNAPSHOT_FORMAT:
        raise ValueError(f"snapshot format must be {SNAPSHOT_FORMAT!r}")
    _basic_types(dict(state), "snapshot")
    target = Path(path)
    temporary = target.with_name(f".{target.name}.tmp")
    if out_dir is not None:
        require_managed_path(target, out_dir)
        require_managed_path(temporary, out_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state), temporary)
    temporary.replace(target)


def _compare_identity(
    stored: Mapping[str, Any], expected: Mapping[str, Any], *, where: str = "identity"
) -> None:
    """Require every expected binding to be present and equal.

    A missing field is a refusal, not a skip: an older snapshot without the
    training/validation identity must not silently resume against new truth.
    """
    for key, value in expected.items():
        if key not in stored:
            raise ValueError(f"snapshot {where}.{key} is missing; resume refused")
        if isinstance(value, Mapping) and isinstance(stored[key], Mapping):
            _compare_identity(stored[key], value, where=f"{where}.{key}")
        elif stored[key] != value:
            raise ValueError(
                f"snapshot {where}.{key} is {stored[key]!r}, expected {value!r}"
            )


def read_run_marker(out_dir: Path) -> dict[str, Any] | None:
    import json

    path = _absolute(out_dir) / MARKER_FILENAME
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"run marker is unreadable: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("run marker must be an object")
    return payload


def write_run_marker(out_dir: Path, payload: Mapping[str, Any]) -> None:
    import json

    target = require_managed_path(Path(out_dir) / MARKER_FILENAME, out_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    require_managed_path(temporary, out_dir)
    temporary.write_text(json.dumps(dict(payload), sort_keys=True), encoding="utf-8")
    temporary.replace(target)


def load_training_snapshot(
    path: Path, *, expected: Mapping[str, Any], out_dir: Path
) -> dict[str, Any]:
    """Load a resumable snapshot and verify its identity and provenance.

    A snapshot inside ``out_dir`` is an in-place resume: its managed path and run
    marker must match. A snapshot from another directory is the documented
    branch source and is read-only, so it is not required to live under the new
    output directory.
    """
    import torch

    target = _absolute(path)
    out = _absolute(out_dir).resolve()
    in_place = target.resolve(strict=False).parent == out
    if in_place:
        require_managed_path(target, out_dir)
    if not target.is_file():
        raise ValueError(f"training snapshot does not exist: {target}")
    payload = torch.load(target, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != SNAPSHOT_FORMAT:
        raise ValueError(f"{target} is not a segment training snapshot")
    _basic_types(payload, "snapshot")
    _compare_identity(payload.get("identity") or {}, expected)
    if in_place and target.name == "head_latest.pth":
        from ...data.provenance import sha256_bytes

        marker = read_run_marker(out_dir)
        if marker is None:
            raise ValueError(
                "in-place resume needs the run marker written by this run; a "
                "snapshot copied into place is not the latest epoch"
            )
        if marker.get("run_id") != payload.get("run_id"):
            raise ValueError("run marker run_id does not match the snapshot run_id")
        if int(marker.get("latest_epoch", -1)) != int(payload["epoch"]):
            raise ValueError(
                f"run marker records epoch {marker.get('latest_epoch')} but the "
                f"snapshot holds epoch {payload['epoch']}"
            )
        if marker.get("latest_sha256") != sha256_bytes(target.read_bytes()):
            raise ValueError("run marker hash does not match the latest snapshot bytes")
    return dict(payload)
