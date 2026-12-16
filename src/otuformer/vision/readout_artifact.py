"""Immutable fitted global readout artifact and binding codec (design §6.3).

The artifact stores fixed semantic contract data plus optional fitted
``layer_weight_logits`` state. Its identity is the semantic digest over
canonical JSON, never the Torch container bytes; fitted tensors are hashed with
a canonical little-endian record encoding. Workflow-owned optimizer state never
enters this artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping
from uuid import uuid4

import torch

from ..constants import READOUT_ARTIFACT_FORMAT
from ..data.provenance import canonical_json_bytes
from .features import (
    ClsFeatureContract,
    cls_feature_contract_sha256,
    validate_cls_readout_contract,
)

ARTIFACT_FIELDS = frozenset(
    {
        "format",
        "run_id",
        "selected_epoch",
        "update_count",
        "feature_contract",
        "feature_contract_sha256",
        "feature_context",
        "fitted_state_sha256",
        "artifact_digest",
    }
)
BINDING_FIELDS = frozenset(
    {
        "format",
        "artifact_path",
        "artifact_digest",
        "run_id",
        "selected_epoch",
        "update_count",
        "feature_contract_sha256",
        "fitted_state_sha256",
    }
)
CONTEXT_FIELDS = frozenset(
    {
        "encoder_sha256",
        "encoder_format",
        "branch",
        "input_hw",
        "eval_transform",
        "patch_hw",
        "patch_grid_hw",
        "prefix_tokens",
        "register_tokens",
        "source_checkpoint_sha256",
        "adapted_backbone_sha256",
    }
)
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_DTYPE_NAMES = {
    torch.float32: "float32",
    torch.float64: "float64",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.bool: "bool",
}


@dataclass(frozen=True)
class ReadoutArtifact:
    format: str
    run_id: str
    selected_epoch: int
    update_count: int
    feature_contract: dict[str, Any]
    feature_contract_sha256: str
    feature_context: dict[str, Any]
    fitted_state: dict[str, torch.Tensor]
    fitted_state_sha256: str
    artifact_digest: str

    @property
    def contract(self) -> ClsFeatureContract:
        return validate_cls_readout_contract(
            ClsFeatureContract.from_json(self.feature_contract)
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ReadoutArtifact):
            return NotImplemented
        if (
            self.format,
            self.run_id,
            self.selected_epoch,
            self.update_count,
            self.feature_contract,
            self.feature_contract_sha256,
            self.feature_context,
            self.fitted_state_sha256,
            self.artifact_digest,
        ) != (
            other.format,
            other.run_id,
            other.selected_epoch,
            other.update_count,
            other.feature_contract,
            other.feature_contract_sha256,
            other.feature_context,
            other.fitted_state_sha256,
            other.artifact_digest,
        ):
            return False
        if set(self.fitted_state) != set(other.fitted_state):
            return False
        return all(
            torch.equal(self.fitted_state[name], other.fitted_state[name])
            for name in self.fitted_state
        )

    def payload(self) -> dict[str, Any]:
        """Torch-serializable payload with the fixed field omission rule."""
        payload: dict[str, Any] = {
            "format": self.format,
            "run_id": self.run_id,
            "selected_epoch": self.selected_epoch,
            "update_count": self.update_count,
            "feature_contract": dict(self.feature_contract),
            "feature_contract_sha256": self.feature_contract_sha256,
            "feature_context": dict(self.feature_context),
            "fitted_state_sha256": self.fitted_state_sha256,
            "artifact_digest": self.artifact_digest,
        }
        if self.fitted_state:
            payload["fitted_state"] = {
                name: value.detach().cpu().contiguous()
                for name, value in self.fitted_state.items()
            }
        return payload


def _check_int(value: Any, what: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be an integer, got {value!r}")
    if value < (1 if positive else 0):
        raise ValueError(
            f"{what} must be {'positive' if positive else 'non-negative'}, got {value}"
        )
    return int(value)


def _dtype_name(tensor: torch.Tensor) -> str:
    name = _DTYPE_NAMES.get(tensor.dtype)
    if name is None:
        raise ValueError(f"unsupported fitted tensor dtype {tensor.dtype}")
    return name


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    value = tensor.detach().cpu().contiguous()
    raw = value.view(torch.uint8).numpy().tobytes()
    if sys.byteorder == "big" and value.element_size() > 1:
        size = value.element_size()
        chunks = [raw[index : index + size][::-1] for index in range(0, len(raw), size)]
        raw = b"".join(chunks)
    return raw


def fitted_state_sha256(fitted_state: Mapping[str, torch.Tensor]) -> str:
    """Canonical tensor-record SHA-256, sorted by tensor name bytes."""
    if not isinstance(fitted_state, Mapping):
        raise ValueError("fitted state must be a mapping")
    records: list[tuple[bytes, str, torch.Tensor]] = []
    seen: set[str] = set()
    for name, tensor in fitted_state.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"fitted tensor name must be non-empty text, got {name!r}")
        if name in seen:
            raise ValueError(f"duplicate fitted tensor name {name!r}")
        seen.add(name)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"fitted state {name!r} must be a Tensor")
        if tensor.dtype in (
            torch.float32,
            torch.float64,
            torch.float16,
            torch.bfloat16,
        ):
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"fitted state {name!r} must be finite")
        records.append((name.encode("utf-8"), name, tensor))
    digest = hashlib.sha256()
    for name_bytes, name, tensor in sorted(records, key=lambda item: item[0]):
        dtype = _dtype_name(tensor).encode("ascii")
        shape = tuple(int(v) for v in tensor.shape)
        digest.update(struct.pack("<Q", len(name_bytes)))
        digest.update(name_bytes)
        digest.update(struct.pack("<Q", len(dtype)))
        digest.update(dtype)
        digest.update(struct.pack("<Q", len(shape)))
        for entry in shape:
            digest.update(struct.pack("<q", entry))
        digest.update(_tensor_bytes(tensor))
    return digest.hexdigest()


def backbone_state_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Canonical sorted tensor-state digest for embedded/adapted backbones."""
    return fitted_state_sha256(state_dict)


def build_readout_feature_context(
    contract,
    *,
    encoder_sha256: str,
    encoder_format: str,
    branch: str,
    eval_transform: str,
    register_tokens: int,
    source_checkpoint_sha256: str,
    adapted_backbone_sha256: str | None = None,
) -> dict[str, Any]:
    """Build the approved readout feature_context envelope from resolved facts."""
    grid = (
        int(contract.input_hw[0]) // int(contract.patch_hw[0]),
        int(contract.input_hw[1]) // int(contract.patch_hw[1]),
    )
    return {
        "encoder_sha256": encoder_sha256,
        "encoder_format": encoder_format,
        "branch": str(branch),
        "input_hw": [int(contract.input_hw[0]), int(contract.input_hw[1])],
        "eval_transform": str(eval_transform),
        "patch_hw": [int(contract.patch_hw[0]), int(contract.patch_hw[1])],
        "patch_grid_hw": [int(grid[0]), int(grid[1])],
        "prefix_tokens": int(contract.prefix_tokens),
        "register_tokens": int(register_tokens),
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "adapted_backbone_sha256": adapted_backbone_sha256,
    }


def _validate_context(
    context: Any, contract: ClsFeatureContract
) -> dict[str, Any]:
    if not isinstance(context, Mapping):
        raise ValueError("feature_context must be a mapping")
    if set(context) != CONTEXT_FIELDS:
        raise ValueError(
            "feature_context fields do not match the approved envelope "
            f"(missing={sorted(CONTEXT_FIELDS - set(context))}, "
            f"unexpected={sorted(set(context) - CONTEXT_FIELDS)})"
        )
    resolved = dict(context)
    for field in ("encoder_format", "branch", "eval_transform"):
        if not isinstance(resolved[field], str) or not resolved[field].strip():
            raise ValueError(f"feature_context {field} must be non-empty text")
    for field in ("encoder_sha256", "source_checkpoint_sha256"):
        if not isinstance(resolved[field], str) or not _HEX64_RE.fullmatch(
            resolved[field]
        ):
            raise ValueError(f"feature_context {field} must be a SHA-256 hex digest")
    adapted = resolved["adapted_backbone_sha256"]
    if adapted is not None and (
        not isinstance(adapted, str) or not _HEX64_RE.fullmatch(adapted)
    ):
        raise ValueError(
            "feature_context adapted_backbone_sha256 must be null or a SHA-256"
        )
    for field in ("prefix_tokens", "register_tokens"):
        if isinstance(resolved[field], bool) or not isinstance(resolved[field], int):
            raise ValueError(f"feature_context {field} must be an integer")
        if resolved[field] < 0:
            raise ValueError(f"feature_context {field} must be non-negative")
    for field in ("input_hw", "patch_hw", "patch_grid_hw"):
        value = resolved[field]
        if (
            not isinstance(value, (list, tuple))
            or len(value) != 2
            or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
            or any(item <= 0 for item in value)
        ):
            raise ValueError(f"feature_context {field} must be two positive integers")
        resolved[field] = [int(value[0]), int(value[1])]
    grid = (
        int(contract.input_hw[0]) // int(contract.patch_hw[0]),
        int(contract.input_hw[1]) // int(contract.patch_hw[1]),
    )
    if tuple(resolved["input_hw"]) != tuple(contract.input_hw):
        raise ValueError("feature_context input_hw does not match the contract")
    if tuple(resolved["patch_hw"]) != tuple(contract.patch_hw):
        raise ValueError("feature_context patch_hw does not match the contract")
    if tuple(resolved["patch_grid_hw"]) != grid:
        raise ValueError("feature_context patch_grid_hw does not match the contract")
    if int(resolved["prefix_tokens"]) != int(contract.prefix_tokens):
        raise ValueError("feature_context prefix_tokens does not match the contract")
    return resolved


def _validate_fitted_state(
    fitted_state: Any,
    contract: ClsFeatureContract,
    *,
    present: bool,
) -> dict[str, torch.Tensor]:
    weighted = contract.aggregation == "weighted-sum"
    if not weighted:
        if present:
            raise ValueError(
                "a fixed-aggregation readout artifact must omit fitted_state"
            )
        return {}
    if not present:
        raise ValueError("a weighted-sum readout artifact requires fitted_state")
    if not isinstance(fitted_state, Mapping):
        raise ValueError("fitted_state must be a mapping")
    if set(fitted_state) != {"layer_weight_logits"}:
        raise ValueError(
            "fitted_state must contain exactly layer_weight_logits, got "
            f"{sorted(fitted_state)}"
        )
    logits = fitted_state["layer_weight_logits"]
    if not isinstance(logits, torch.Tensor):
        raise ValueError("layer_weight_logits must be a Tensor")
    if logits.dtype != torch.float32:
        raise ValueError(
            f"layer_weight_logits must be float32, got {logits.dtype}"
        )
    expected = len(contract.layers)
    if logits.ndim != 1 or int(logits.shape[0]) != expected:
        raise ValueError(
            f"layer_weight_logits must have shape [{expected}], got "
            f"{tuple(logits.shape)}"
        )
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("layer_weight_logits must be finite")
    return {"layer_weight_logits": logits.detach().cpu().clone()}


def _digest_payload(
    *,
    format: str,
    run_id: str,
    selected_epoch: int,
    update_count: int,
    feature_contract_sha256: str,
    feature_context: Mapping[str, Any],
    fitted_state_sha256: str,
) -> str:
    payload = {
        "format": format,
        "run_id": run_id,
        "selected_epoch": selected_epoch,
        "update_count": update_count,
        "feature_contract_sha256": feature_contract_sha256,
        "feature_context": dict(feature_context),
        "fitted_state_sha256": fitted_state_sha256,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def artifact_digest(artifact: ReadoutArtifact) -> str:
    return _digest_payload(
        format=artifact.format,
        run_id=artifact.run_id,
        selected_epoch=artifact.selected_epoch,
        update_count=artifact.update_count,
        feature_contract_sha256=artifact.feature_contract_sha256,
        feature_context=artifact.feature_context,
        fitted_state_sha256=artifact.fitted_state_sha256,
    )


def build_readout_artifact(
    contract: ClsFeatureContract | Mapping[str, Any],
    *,
    run_id: str,
    selected_epoch: int,
    update_count: int,
    feature_context: Mapping[str, Any],
    fitted_state: Mapping[str, torch.Tensor] | None = None,
) -> ReadoutArtifact:
    if isinstance(contract, Mapping):
        contract = ClsFeatureContract.from_json(contract)
    if not isinstance(contract, ClsFeatureContract):
        raise ValueError("readout artifacts require a unified CLS feature contract")
    contract = validate_cls_readout_contract(contract)
    if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id):
        raise ValueError(
            f"run_id must be non-empty [A-Za-z0-9._-] text, got {run_id!r}"
        )
    selected = _check_int(selected_epoch, "selected_epoch", positive=True)
    updates = _check_int(update_count, "update_count")
    contract_json = contract.to_json()
    ctx = _validate_context(feature_context, contract)
    weighted = contract.aggregation == "weighted-sum"
    if weighted:
        state = _validate_fitted_state(
            {} if fitted_state is None else fitted_state, contract, present=True
        )
    else:
        state = _validate_fitted_state(
            fitted_state, contract, present=bool(fitted_state)
        )
    contract_sha = cls_feature_contract_sha256(contract)
    state_sha = fitted_state_sha256(state)
    digest = _digest_payload(
        format=READOUT_ARTIFACT_FORMAT,
        run_id=run_id,
        selected_epoch=selected,
        update_count=updates,
        feature_contract_sha256=contract_sha,
        feature_context=ctx,
        fitted_state_sha256=state_sha,
    )
    return ReadoutArtifact(
        format=READOUT_ARTIFACT_FORMAT,
        run_id=run_id,
        selected_epoch=selected,
        update_count=updates,
        feature_contract=contract_json,
        feature_contract_sha256=contract_sha,
        feature_context=ctx,
        fitted_state=state,
        fitted_state_sha256=state_sha,
        artifact_digest=digest,
    )


def validate_readout_artifact_payload(
    payload: Mapping[str, Any],
    *,
    expected_contract: ClsFeatureContract | Mapping[str, Any] | None = None,
    expected_context: Mapping[str, Any] | None = None,
) -> ReadoutArtifact:
    if not isinstance(payload, Mapping):
        raise ValueError("readout artifact payload must be a mapping")
    fitted_present = "fitted_state" in payload
    if payload.get("format") != READOUT_ARTIFACT_FORMAT:
        raise ValueError(
            f"unsupported readout artifact format {payload.get('format')!r}; "
            f"expected {READOUT_ARTIFACT_FORMAT!r}; regenerate the readout artifact "
            "(or retrain the readout) instead of reusing an old versioned payload"
        )
    allowed = set(ARTIFACT_FIELDS) | ({"fitted_state"} if fitted_present else set())
    missing = set(ARTIFACT_FIELDS) - set(payload)
    unexpected = set(payload) - allowed
    if missing or unexpected:
        raise ValueError(
            "readout artifact fields do not match the approved envelope "
            f"(missing={sorted(missing)}, unexpected={sorted(unexpected)})"
        )
    run_id = payload["run_id"]
    if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id):
        raise ValueError(f"invalid readout artifact run_id {run_id!r}")
    selected = _check_int(
        payload["selected_epoch"], "selected_epoch", positive=True
    )
    updates = _check_int(payload["update_count"], "update_count")
    contract = validate_cls_readout_contract(
        ClsFeatureContract.from_json(payload["feature_contract"])
    )
    contract_json = contract.to_json()
    contract_sha = cls_feature_contract_sha256(contract)
    if payload["feature_contract_sha256"] != contract_sha:
        raise ValueError("readout artifact feature_contract_sha256 mismatch")
    ctx = _validate_context(payload["feature_context"], contract)
    state = _validate_fitted_state(
        payload.get("fitted_state"), contract, present=fitted_present
    )
    state_sha = fitted_state_sha256(state)
    if payload["fitted_state_sha256"] != state_sha:
        raise ValueError("readout artifact fitted_state_sha256 mismatch")
    digest = _digest_payload(
        format=payload["format"],
        run_id=run_id,
        selected_epoch=selected,
        update_count=updates,
        feature_contract_sha256=contract_sha,
        feature_context=ctx,
        fitted_state_sha256=state_sha,
    )
    if payload["artifact_digest"] != digest:
        raise ValueError("readout artifact_digest mismatch")
    artifact = ReadoutArtifact(
        format=READOUT_ARTIFACT_FORMAT,
        run_id=run_id,
        selected_epoch=selected,
        update_count=updates,
        feature_contract=contract_json,
        feature_contract_sha256=contract_sha,
        feature_context=ctx,
        fitted_state=state,
        fitted_state_sha256=state_sha,
        artifact_digest=digest,
    )
    if expected_contract is not None:
        if isinstance(expected_contract, Mapping):
            expected_contract = ClsFeatureContract.from_json(expected_contract)
        if not isinstance(expected_contract, ClsFeatureContract):
            raise ValueError("expected_contract must be a CLS feature contract")
        expected_contract = validate_cls_readout_contract(expected_contract)
        if expected_contract.to_json() != contract_json:
            raise ValueError("readout artifact contract does not match expected")
        if cls_feature_contract_sha256(expected_contract) != contract_sha:
            raise ValueError("readout artifact contract digest mismatch")
    if expected_context is not None:
        expected = _validate_context(expected_context, contract)
        if expected != ctx:
            raise ValueError("readout artifact feature_context does not match expected")
    return artifact


def readout_artifact_filename(artifact: ReadoutArtifact) -> str:
    return (
        f"readout_{artifact.run_id}_e{artifact.selected_epoch:04d}_"
        f"u{artifact.update_count}_{artifact.artifact_digest}.pth"
    )


def _validate_relative_path(relative_path: str) -> PurePosixPath:
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("artifact_path must be non-empty text")
    if "\\" in relative_path or relative_path.startswith("/"):
        raise ValueError(f"artifact_path must be a normalized relative POSIX path, got {relative_path!r}")
    if re.match(r"^[A-Za-z]:", relative_path):
        raise ValueError("artifact_path must not carry a Windows drive")
    path = PurePosixPath(relative_path)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise ValueError(
            f"artifact_path must not contain empty/dot/parent segments: {relative_path!r}"
        )
    if relative_path != path.as_posix():
        raise ValueError(f"artifact_path is not normalized: {relative_path!r}")
    return path


def readout_binding(
    artifact: ReadoutArtifact, relative_path: str
) -> dict[str, Any]:
    normalized = _validate_relative_path(relative_path)
    expected_name = readout_artifact_filename(artifact)
    if normalized.name != expected_name:
        raise ValueError(
            f"artifact_path basename {normalized.name!r} does not match immutable "
            f"filename {expected_name!r}"
        )
    validate_readout_artifact_payload(artifact.payload())
    return {
        "format": artifact.format,
        "artifact_path": normalized.as_posix(),
        "artifact_digest": artifact.artifact_digest,
        "run_id": artifact.run_id,
        "selected_epoch": artifact.selected_epoch,
        "update_count": artifact.update_count,
        "feature_contract_sha256": artifact.feature_contract_sha256,
        "fitted_state_sha256": artifact.fitted_state_sha256,
    }


def validate_readout_binding(
    binding: Mapping[str, Any],
    artifact: ReadoutArtifact,
    *,
    run_root: Path,
) -> Path:
    if not isinstance(binding, Mapping):
        raise ValueError("readout binding must be a mapping")
    if set(binding) != BINDING_FIELDS:
        raise ValueError(
            "readout binding fields do not match the approved envelope "
            f"(missing={sorted(BINDING_FIELDS - set(binding))}, "
            f"unexpected={sorted(set(binding) - BINDING_FIELDS)})"
        )
    if binding["format"] != READOUT_ARTIFACT_FORMAT:
        raise ValueError(
            f"unsupported readout binding format {binding['format']!r}"
        )
    for field in (
        "artifact_digest",
        "run_id",
        "selected_epoch",
        "update_count",
        "feature_contract_sha256",
        "fitted_state_sha256",
    ):
        if binding[field] != getattr(artifact, field):
            raise ValueError(
                f"readout binding {field} does not match the artifact"
            )
    relative = _validate_relative_path(binding["artifact_path"])
    expected_name = readout_artifact_filename(artifact)
    if relative.name != expected_name:
        raise ValueError(
            "readout binding artifact_path does not name the immutable artifact"
        )
    root = Path(run_root)
    if not root.is_dir():
        raise FileNotFoundError(f"run root {root} does not exist")
    target = root.joinpath(*relative.parts)
    if not target.is_file():
        raise FileNotFoundError(f"paired readout artifact {target} is missing")
    resolved_root = root.resolve()
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"readout artifact path escapes the run root: {binding['artifact_path']!r}"
        ) from exc
    if not resolved_target.is_file():
        raise FileNotFoundError(f"paired readout artifact {target} is missing")
    return resolved_target


def _load_payload(path: Path) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - malformed containers fail closed
        raise ValueError(f"unreadable readout artifact {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("readout artifact container must hold a mapping")
    return payload


def save_readout_artifact(
    run_root: Path,
    artifact: ReadoutArtifact,
    *,
    subdir: str = "readouts",
) -> tuple[Path, dict[str, Any]]:
    """Staged, validated, atomic publication of one immutable artifact."""
    # Validate the semantic payload before touching the filesystem.
    validated = validate_readout_artifact_payload(artifact.payload())
    if validated != artifact:
        raise ValueError("readout artifact failed round-trip validation")
    relative = _validate_relative_path(
        f"{subdir}/{readout_artifact_filename(artifact)}"
    )
    root = Path(run_root)
    directory = root.joinpath(*relative.parts[:-1])
    directory.mkdir(parents=True, exist_ok=True)
    target = root.joinpath(*relative.parts)
    temporary = directory / f".{target.name}.{uuid4().hex}.part"
    binding = readout_binding(artifact, relative.as_posix())
    try:
        torch.save(artifact.payload(), temporary)
        staged = _load_payload(temporary)
        reloaded = validate_readout_artifact_payload(staged)
        if reloaded != artifact:
            raise ValueError("staged readout artifact changed during serialization")
        os.replace(temporary, target)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    return target, binding


def load_readout_artifact(
    run_root: Path,
    binding: Mapping[str, Any],
    *,
    expected_contract: ClsFeatureContract | Mapping[str, Any] | None = None,
    expected_context: Mapping[str, Any] | None = None,
) -> ReadoutArtifact:
    if not isinstance(binding, Mapping):
        raise ValueError("readout binding must be a mapping")
    if set(binding) != BINDING_FIELDS:
        raise ValueError("readout binding fields do not match the approved envelope")
    relative = _validate_relative_path(binding["artifact_path"])
    root = Path(run_root)
    target = root.joinpath(*relative.parts)
    if not target.is_file():
        raise FileNotFoundError(f"paired readout artifact {target} is missing")
    resolved_root = root.resolve()
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"readout artifact path escapes the run root: {binding['artifact_path']!r}"
        ) from exc
    payload = _load_payload(resolved_target)
    artifact = validate_readout_artifact_payload(
        payload,
        expected_contract=expected_contract,
        expected_context=expected_context,
    )
    # Validate every binding field against the decoded semantic artifact.
    if set(binding) != BINDING_FIELDS:
        raise ValueError("readout binding fields do not match the approved envelope")
    if binding["format"] != artifact.format:
        raise ValueError("readout binding format does not match the artifact")
    if relative.name != readout_artifact_filename(artifact):
        raise ValueError(
            "readout binding artifact_path does not name the immutable artifact"
        )
    for field in (
        "artifact_digest",
        "run_id",
        "selected_epoch",
        "update_count",
        "feature_contract_sha256",
        "fitted_state_sha256",
    ):
        if binding[field] != getattr(artifact, field):
            raise ValueError(f"readout binding {field} does not match the artifact")
    return artifact


def load_readout_artifact_path(
    path: Path,
    *,
    expected_contract: ClsFeatureContract | Mapping[str, Any] | None = None,
    expected_context: Mapping[str, Any] | None = None,
) -> ReadoutArtifact:
    """Load and validate a standalone ``otuformer.global-readout`` file."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"readout artifact not found: {target}")
    payload = _load_payload(target)
    return validate_readout_artifact_payload(
        payload,
        expected_contract=expected_contract,
        expected_context=expected_context,
    )
