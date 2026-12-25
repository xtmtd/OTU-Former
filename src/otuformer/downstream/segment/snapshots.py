"""Segment training snapshots.

The absolute stepwise LR ledger moved to ``training/lr_ledger.py`` so the
other task-owned loops share the same discrete arithmetic; this module keeps
the segment snapshot envelope and compatibility re-exports of that ledger.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from ...training.lr_ledger import (  # noqa: F401 - compatibility re-exports
    CONSTANT_KERNEL,
    COSINE_KERNEL,
    LR_SCHEDULES,
    _LEDGER_FIELDS,
    _positive_int,
    _segment_schedule,
    _validate_ledger,
    build_lr_ledger,
    extend_lr_ledger,
    lr_at,
)
from .model_io import SNAPSHOT_FORMAT, validate_segment_snapshot_payload

__all__ = [
    "LR_SCHEDULES",
    "SNAPSHOT_FORMAT",
    "build_lr_ledger",
    "extend_lr_ledger",
    "lr_at",
]

# -- restricted snapshots ------------------------------------------------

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


def resolve_resume_replay_options(
    request: Mapping[str, Any],
    explicit: frozenset[str] | set[str],
) -> dict[str, Any]:
    """Inherit/validate segment resume replay settings before decoration."""
    import torch

    from ...utils.reproducibility import (
        inherit_replay_options,
        make_reproducibility_settings,
        validate_resume_reproducibility,
    )
    from .model_io import validate_segment_snapshot_payload
    from .head import _resolve_execution_device, _validate_accelerator_rng_runtime

    path = Path(request["resume"])
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"cannot resume from {path}: {exc}") from exc
    validated = validate_segment_snapshot_payload(payload)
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
        validated.get("reproducibility"),
        requested=requested,
        explicit=explicit,
    )
    try:
        trainable_blocks = int(request.get("trainable_blocks") or 0)
    except (TypeError, ValueError):
        trainable_blocks = 0
    resolved_device = _resolve_execution_device(
        str(effective["device"]),
        trainable_blocks,
        deterministic=bool(effective["deterministic"]),
    )
    current = make_reproducibility_settings(
        seed=int(effective["seed"]),
        deterministic=bool(effective["deterministic"]),
        backend=resolved_device.type,
        batch_size=int(effective["batch_size"]),
        num_workers=int(effective["num_workers"]),
        cpu_threads=int(effective["cpu_threads"]),
    )
    saved, _ = validate_resume_reproducibility(
        validated.get("reproducibility"),
        validated.get("loader_rng"),
        current_settings=current,
        label="segment resume",
    )
    strict = bool(
        current["deterministic"]
        or (isinstance(saved, Mapping) and saved.get("deterministic") is True)
    )
    if (
        isinstance(saved, Mapping)
        and resolved_device.type in ("cuda", "mps")
        and saved.get("backend") == resolved_device.type
    ):
        slot = validated.get("accelerator_rng")
        if slot is None:
            if strict:
                raise ValueError(
                    "segment resume strict replay requires saved accelerator RNG "
                    f"state for backend {resolved_device.type!r}"
                )
        else:
            _validate_accelerator_rng_runtime(slot, resolved_device)
    return {**effective, "backend": resolved_device.type}


def save_training_snapshot(
    path: Path, state: Mapping[str, Any], *, out_dir: Path | None = None
) -> None:
    """Atomically write a resumable snapshot of basic types and tensors.

    Every managed target and its temporary sibling is checked before the write:
    a pre-existing history/curves/snapshot symlink or an escaping temporary path
    must not let a run overwrite something outside its own directory.
    """
    import torch

    validated = validate_segment_snapshot_payload(dict(state))
    _basic_types(validated, "snapshot")
    target = Path(path)
    temporary = target.with_name(f".{target.name}.tmp")
    if out_dir is not None:
        require_managed_path(target, out_dir)
        require_managed_path(temporary, out_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(validated, temporary)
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
        raise ValueError(
            "segmentation training snapshot does not match the current format; "
            "restart training with the current version: training snapshot bytes "
            "are unreadable"
        ) from exc
    if not isinstance(state, dict):
        raise ValueError(
            "segmentation training snapshot does not match the current format; "
            "restart training with the current version: snapshot must be an object"
        )
    validated = validate_segment_snapshot_payload(state)
    _basic_types(validated, "snapshot")
    return validated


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
    state = validate_segment_snapshot_payload(dict(state))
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
    if not isinstance(payload, dict):
        raise ValueError(
            "segmentation training snapshot does not match the current format; "
            f"restart training with the current version: {target} is not a segment "
            "training snapshot"
        )
    payload = validate_segment_snapshot_payload(payload)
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
