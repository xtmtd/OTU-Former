"""Atomic detection training pair publication, recovery and persistence hooks."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Mapping

import torch

from ...downstream.batch_resume import atomic_bytes, digest_file, json_bytes

__all__ = [
    "publish_detection_training_pair",
    "recover_detection_training_pair",
    "load_detection_snapshot",
    "DetectionPersistence",
]

MARKER = "training_pair.json"
MARKER_KEYS = {
    "artifact_type", "run_id", "status", "generation",
    "snapshot_sha256", "head_sha256",
}
STAGE_ROOT = ".detection-pair"


def _safe_child(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("unsafe detection artifact path")
    target = root / path
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("escaping detection artifact path")
    if any(parent.is_symlink() for parent in (target, *target.parents) if parent.is_relative_to(root)):
        raise ValueError("symlink detection artifact path")
    return target


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(),
            object_pairs_hook=lambda pairs: _unique_pairs(pairs),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, ValueError, TypeError) as error:
        raise ValueError(f"malformed detection pair marker: {path.name}") from error
    if not isinstance(value, dict):
        raise ValueError("detection pair marker must be an object")
    json_bytes(value)
    return value


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate marker key")
        result[key] = value
    return result


def _validate_marker(marker: Any) -> dict[str, Any]:
    if not isinstance(marker, Mapping) or set(marker) != MARKER_KEYS:
        raise ValueError("detection pair marker keys are invalid")
    if marker["artifact_type"] != "detection-training-pair":
        raise ValueError("wrong detection pair marker artifact_type")
    if not isinstance(marker["run_id"], str) or not marker["run_id"]:
        raise ValueError("detection pair marker run_id is invalid")
    if marker["status"] not in ("writing", "complete"):
        raise ValueError("detection pair marker status is invalid")
    for key in ("generation",):
        if isinstance(marker[key], bool) or not isinstance(marker[key], int) or marker[key] < 1:
            raise ValueError("detection pair marker generation is invalid")
    for key in ("snapshot_sha256", "head_sha256"):
        value = marker[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("detection pair marker digest is invalid")
    return dict(marker)


def _read_marker(out_dir: Path) -> dict[str, Any] | None:
    path = _safe_child(out_dir, MARKER)
    if not path.exists():
        return None
    return _validate_marker(_load_json(path))


def _write_marker(out_dir: Path, marker: Mapping[str, Any]) -> None:
    validated = _validate_marker(marker)
    atomic_bytes(_safe_child(out_dir, MARKER), json_bytes(validated))


def _tensor_bytes_from_payload(payload: Mapping[str, Any]) -> bytes:
    from io import BytesIO

    buffer = BytesIO()
    torch.save(dict(payload), buffer)
    return buffer.getvalue()


def _payload_sha(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_tensor_bytes_from_payload(payload)).hexdigest()


def _same_head(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    from .model_io import validate_head_payload

    validate_head_payload(left)
    validate_head_payload(right)
    return _payload_sha(left) == _payload_sha(right)


def _periodic_snapshot_rel(
    snapshot: Mapping[str, Any]
) -> str | None:
    """Return the periodic path when the epoch honors save_every_epochs."""
    binding = snapshot.get("binding", {})
    settings = binding.get("settings", {}) if isinstance(binding, Mapping) else {}
    interval = settings.get("save_every_epochs", 1) if isinstance(settings, Mapping) else 1
    if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
        interval = 1
    epoch = int(snapshot["cursor"]["epoch"])
    if epoch % interval != 0:
        return None
    return f"head_epoch_{epoch:04d}.pth"


def publish_detection_training_pair(
    out_dir: Path, snapshot: Mapping[str, Any], head: Mapping[str, Any]
) -> None:
    from .model_io import snapshot_identity, validate_head_payload, validate_snapshot_payload

    validate_snapshot_payload(snapshot)
    validate_head_payload(head)
    if snapshot["best_head"] is None or not _same_head(snapshot["best_head"], head):
        raise ValueError("published head must equal snapshot best_head")
    if snapshot["binding"].get("run_id") not in (None, snapshot["run_id"]):
        raise ValueError("snapshot binding run_id differs from snapshot run_id")
    out_dir = Path(out_dir)
    if out_dir.exists() and out_dir.is_symlink():
        raise ValueError("detection output directory must not be a symlink")
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = _read_marker(out_dir)
    if existing is not None:
        if existing["run_id"] != snapshot["run_id"]:
            raise ValueError("detection output directory belongs to another run")
        if existing["status"] == "writing":
            raise ValueError("incomplete detection pair exists; recover explicitly first")
        generation = existing["generation"] + 1
    else:
        generation = 1
    # Snapshot bytes/head bytes are staged fully before the writing marker.
    snapshot_bytes = _tensor_bytes_from_payload(snapshot)
    head_bytes = _tensor_bytes_from_payload(head)
    snapshot_sha = hashlib.sha256(snapshot_bytes).hexdigest()
    head_sha = hashlib.sha256(head_bytes).hexdigest()
    stage = _safe_child(out_dir, f"{STAGE_ROOT}/generation-{generation}")
    stage.mkdir(parents=True, exist_ok=True)
    atomic_bytes(stage / "snapshot.pth", snapshot_bytes)
    atomic_bytes(stage / "head.pth", head_bytes)
    periodic_rel = _periodic_snapshot_rel(snapshot)
    marker = {
        "artifact_type": "detection-training-pair",
        "run_id": snapshot["run_id"],
        "status": "writing",
        "generation": generation,
        "snapshot_sha256": snapshot_sha,
        "head_sha256": head_sha,
    }
    _write_marker(out_dir, marker)
    _publish_finals(out_dir, stage, snapshot_bytes, head_bytes, period_rel=periodic_rel)
    marker["status"] = "complete"
    _write_marker(out_dir, marker)
    shutil.rmtree(stage, ignore_errors=True)


def _publish_finals(
    out_dir: Path, stage: Path, snapshot_bytes: bytes, head_bytes: bytes,
    *, period_rel: str | None,
) -> None:
    if period_rel is not None:
        atomic_bytes(_safe_child(out_dir, period_rel), snapshot_bytes)
    atomic_bytes(_safe_child(out_dir, "head_latest.pth"), snapshot_bytes)
    atomic_bytes(_safe_child(out_dir, "head.pth"), head_bytes)


def _cleanup_owned_stage(out_dir: Path, generation: int) -> None:
    stage = _safe_child(out_dir, f"{STAGE_ROOT}/generation-{generation}")
    if stage.exists():
        shutil.rmtree(stage)


def recover_detection_training_pair(out_dir: Path) -> dict[str, Any] | None:
    """Recover or discard only an owned incomplete writing generation."""
    out_dir = Path(out_dir)
    marker = _read_marker(out_dir)
    if marker is None:
        return None
    generation = marker["generation"]
    if marker["status"] == "complete":
        _validate_completed_files(out_dir, marker)
        return marker
    stage = _safe_child(out_dir, f"{STAGE_ROOT}/generation-{generation}")
    snapshot_stage = stage / "snapshot.pth"
    head_stage = stage / "head.pth"
    if snapshot_stage.is_file() and head_stage.is_file():
        snapshot_bytes = snapshot_stage.read_bytes()
        head_bytes = head_stage.read_bytes()
        if (
            hashlib.sha256(snapshot_bytes).hexdigest() == marker["snapshot_sha256"]
            and hashlib.sha256(head_bytes).hexdigest() == marker["head_sha256"]
        ):
            try:
                snapshot = torch.load(stage / "snapshot.pth", map_location="cpu", weights_only=False)
                period_rel = _periodic_snapshot_rel(snapshot)
                _publish_finals(out_dir, stage, snapshot_bytes, head_bytes, period_rel=period_rel)
                marker["status"] = "complete"
                _write_marker(out_dir, marker)
                shutil.rmtree(stage, ignore_errors=True)
                return marker
            except Exception as error:
                raise ValueError("failed to recover staged detection pair") from error
    # No valid stage: remove only marker/owned stage artifacts, never foreign files.
    _cleanup_owned_stage(out_dir, generation)
    atomic_bytes(
        _safe_child(out_dir, MARKER),
        json_bytes({**marker, "status": "writing"}),
    )
    marker_path = _safe_child(out_dir, MARKER)
    marker_path.unlink(missing_ok=True)
    return None


def _validate_completed_files(out_dir: Path, marker: Mapping[str, Any]) -> None:
    head_path = _safe_child(out_dir, "head.pth")
    latest = _safe_child(out_dir, "head_latest.pth")
    if not head_path.is_file() or not latest.is_file():
        raise ValueError("completed detection pair is missing head files")
    if digest_file(head_path) != marker["head_sha256"]:
        raise ValueError("completed detection pair head checksum mismatch")
    if digest_file(latest) != marker["snapshot_sha256"]:
        raise ValueError("completed detection pair latest snapshot checksum mismatch")


def load_snapshot_bytes(
    path: Path, payload: Mapping[str, Any], *, out_dir: Path
) -> dict[str, Any]:
    from .model_io import validate_head_payload, validate_snapshot_payload

    out_dir = Path(out_dir)
    marker = _read_marker(out_dir)
    if marker is None:
        raise ValueError("missing detection pair marker; incomplete output")
    if marker["status"] != "complete":
        raise ValueError("incomplete detection pair; explicit resume recovery is required")
    _validate_completed_files(out_dir, marker)
    if marker["run_id"] != payload["run_id"]:
        raise ValueError("detection pair run ownership mismatch")
    path = Path(path)
    resolved = path.resolve()
    if not resolved.is_relative_to(out_dir.resolve()):
        raise ValueError("detection snapshot lies outside its output directory")
    if path.name == "head_latest.pth":
        if digest_file(path) != marker["snapshot_sha256"]:
            raise ValueError("latest snapshot checksum differs from pair marker")
    elif (
        path.parent == out_dir
        and path.name.startswith("head_epoch_")
        and path.suffix == ".pth"
    ):
        if digest_file(path) != marker["snapshot_sha256"]:
            raise ValueError("periodic snapshot is not the current paired generation")
    else:
        raise ValueError("unsupported detection snapshot path")
    head_path = _safe_child(out_dir, "head.pth")
    head = torch.load(head_path, map_location="cpu", weights_only=False)
    validate_head_payload(head)
    if payload.get("best_head") is not None and not _same_head(payload["best_head"], head):
        raise ValueError("pair head.pth differs from snapshot best_head")
    validate_snapshot_payload(payload)
    return dict(payload)


class DetectionPersistence:
    """Bind Task7 paired publication/loading hooks to one managed output dir."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)

    @staticmethod
    def _unpack(state: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        if not isinstance(state, Mapping):
            raise ValueError("persistence state must be a mapping")
        if "snapshot" in state and "head" in state:
            return state["snapshot"], state["head"]
        if state.get("artifact_type") == "detection-training-snapshot":
            if state.get("best_head") is None:
                raise ValueError("paired publication requires a selected EMA head")
            return state, state["best_head"]
        raise ValueError("persistence state must hold snapshot and head records")

    def save_live_snapshot(self, state: Mapping[str, Any]) -> None:
        snapshot, head = self._unpack(state)
        publish_detection_training_pair(self.out_dir, snapshot, head)

    def publish_selected_head(self, state: Mapping[str, Any]) -> Path:
        snapshot, head = self._unpack(state)
        publish_detection_training_pair(self.out_dir, snapshot, head)
        return self.out_dir / "head.pth"

    def load_detection_snapshot(
        self, path: Path, *, expected: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from .model_io import load_detection_snapshot

        return load_detection_snapshot(path, expected=expected, out_dir=self.out_dir)

    def recover(self) -> dict[str, Any] | None:
        return recover_detection_training_pair(self.out_dir)
