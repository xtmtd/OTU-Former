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
    a pre-existing history/curves/snapshot symlink or an escaping temporary path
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
    receipt = require_managed_path(Path(out_dir) / ".training-first-pair.json", out_dir)
    if receipt.exists():
        record = json.loads(receipt.read_text())
        if record.get("phase") == "unpublished":
            if record.get("marker") != dict(payload):
                raise ValueError("first-pair marker differs from its publication record")
            _write_pair_record(out_dir, receipt.name, {**record, "phase": "publishing"})
    temporary.replace(target)


def _write_pair_record(out_dir: Path, name: str, record: Mapping[str, Any]) -> None:
    import json

    target = require_managed_path(Path(out_dir) / name, out_dir)
    temporary = require_managed_path(target.with_name(target.name + ".tmp"), out_dir)
    temporary.write_text(json.dumps(dict(record), sort_keys=True), encoding="utf-8")
    temporary.replace(target)


def validate_unpublished_first_pair(out_dir: Path, run_id: str) -> None:
    """Only explicit pre-marker evidence permits restarting an unpaired latest."""
    import json

    out = Path(out_dir)
    receipt = require_managed_path(out / ".training-first-pair.json", out)
    if not receipt.is_file():
        raise ValueError("unpaired latest has no first-publication evidence")
    record = json.loads(receipt.read_text())
    if record.get("version") != 1 or record.get("phase") != "unpublished":
        raise ValueError("first marker may have been published; automatic restart refused")
    state = _pair_state((out / "head_latest.pth").read_bytes(), record.get("marker") or {})
    if state["run_id"] != run_id:
        raise ValueError("first-publication evidence belongs to another attempt")


def read_snapshot_bytes(snapshot_bytes: bytes) -> dict[str, Any]:
    import io
    import pickle
    import torch

    try:
        state = torch.load(io.BytesIO(snapshot_bytes), map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as exc:
        raise ValueError("training snapshot bytes are unreadable") from exc
    if not isinstance(state, dict) or state.get("format") != SNAPSHOT_FORMAT:
        raise ValueError("invalid training snapshot format")
    _basic_types(state, "snapshot")
    return state


def _pair_state(snapshot_bytes: bytes, marker: Mapping[str, Any]) -> dict[str, Any]:
    from ...data.provenance import sha256_bytes

    state = read_snapshot_bytes(snapshot_bytes)
    if (marker.get("run_id") != state.get("run_id")
            or marker.get("latest_epoch") != state.get("epoch")
            or marker.get("latest_sha256") != sha256_bytes(snapshot_bytes)):
        raise ValueError("training snapshot/marker pair is inconsistent")
    return state


def read_training_pair(out_dir: Path) -> dict[str, Any]:
    """Read a committed auto-cache pair, including a retained prior generation."""
    import json
    out = Path(out_dir)
    journal = require_managed_path(out / ".training-pair.json", out)
    require_managed_path(out / "head_latest.pth", out)
    require_managed_path(out / "run_marker.json", out)
    require_managed_path(out / ".head_previous.pth", out)
    if journal.exists():
        record = json.loads(journal.read_text())
        if (record.get("version") != 1 or not isinstance(record.get("previous_marker"), dict)
                or record.get("previous_epoch") != record["previous_marker"].get("latest_epoch")
                or record.get("previous_sha256") != record["previous_marker"].get("latest_sha256")):
            raise ValueError("invalid training pair journal")
        try:
            state = _pair_state((out / "head_latest.pth").read_bytes(), read_run_marker(out) or {})
            if (state["run_id"] == record["run_id"] and state["epoch"] == record["next_epoch"]
                    and read_run_marker(out)["latest_sha256"] == record["next_sha256"]):
                return state
        except (ValueError, OSError):
            pass
        marker = read_run_marker(out)
        if marker != record["previous_marker"]:
            raise ValueError("interrupted pair marker has unexplained changes")
        latest_bytes = (out / "head_latest.pth").read_bytes()
        from ...data.provenance import sha256_bytes
        if sha256_bytes(latest_bytes) not in (record["previous_sha256"], record["next_sha256"]):
            raise ValueError("interrupted latest bytes match neither recorded generation")
        previous = out / ".head_previous.pth"
        payload = previous.read_bytes()
        state = _pair_state(payload, record["previous_marker"])
        if state["run_id"] != record["run_id"]:
            raise ValueError("retained training pair belongs to another run")
        return state
    return _pair_state((out / "head_latest.pth").read_bytes(), read_run_marker(out) or {})


def repair_training_pair(out_dir: Path) -> None:
    """Finish/roll back a validated pair transaction after all request checks."""
    import json
    out = Path(out_dir)
    journal = out / ".training-pair.json"
    if not journal.exists():
        return
    state = read_training_pair(out)
    record = json.loads(journal.read_text())
    marker = read_run_marker(out)
    if marker.get("latest_sha256") != record["next_sha256"]:
        temporary = require_managed_path(out / ".head_latest.pth.tmp", out)
        temporary.write_bytes((out / ".head_previous.pth").read_bytes())
        temporary.replace(require_managed_path(out / "head_latest.pth", out))
        write_run_marker(out, record["previous_marker"])
    journal.unlink()
    (out / ".head_previous.pth").unlink(missing_ok=True)


def publish_training_pair(out_dir: Path, state: Mapping[str, Any]) -> None:
    """Keep the last committed pair until its successor is fully published."""
    import json
    from ...data.provenance import sha256_bytes
    out = Path(out_dir)
    latest = out / "head_latest.pth"
    previous = None
    if latest.exists() and read_run_marker(out) is not None:
        previous = read_training_pair(out)
        if previous["run_id"] != state["run_id"]:
            raise ValueError("cannot replace another run's training pair")
    next_path = require_managed_path(out / ".head_next.pth", out)
    save_training_snapshot(next_path, state, out_dir=out)
    next_digest = sha256_bytes(next_path.read_bytes())
    if previous is not None:
        marker = read_run_marker(out)
        backup = require_managed_path(out / ".head_previous.pth", out)
        backup.write_bytes(latest.read_bytes())
        record = {"version": 1, "run_id": state["run_id"], "next_epoch": state["epoch"],
                  "next_sha256": next_digest, "previous_epoch": previous["epoch"],
                  "previous_sha256": marker["latest_sha256"], "previous_marker": marker}
        target = require_managed_path(out / ".training-pair.json", out)
        temporary = require_managed_path(out / ".training-pair.json.tmp", out)
        temporary.write_text(json.dumps(record, sort_keys=True))
        temporary.replace(target)
    marker = {"run_id": state["run_id"], "latest_epoch": state["epoch"], "latest_sha256": next_digest}
    if previous is None:
        _write_pair_record(out, ".training-first-pair.json",
                           {"version": 1, "phase": "unpublished", "marker": marker})
    next_path.replace(require_managed_path(latest, out))
    write_run_marker(out, marker)
    (out / ".training-pair.json").unlink(missing_ok=True)
    (out / ".head_previous.pth").unlink(missing_ok=True)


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
