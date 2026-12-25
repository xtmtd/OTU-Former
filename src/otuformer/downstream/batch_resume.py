"""Private, single-writer recovery records for downstream inference."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

FORMAT = "downstream-batch-resume-v2"


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as error:
        raise ValueError("recovery metadata must contain finite JSON values") from error


def atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


class BatchJournal:
    def __init__(self, root: Path, manifest: Mapping[str, Any]):
        self.root = Path(root).resolve()
        self.directory = self.root / ".batch-resume"
        self.manifest = dict(manifest)
        self.binding_digest = hashlib.sha256(json_bytes(self.manifest)).hexdigest()

    @classmethod
    def open(cls, root: Path, *, operation: str, binding: Mapping[str, Any], resume: bool) -> BatchJournal:
        root = Path(root).resolve()
        manifest = {"format": FORMAT, "operation": operation, "binding": dict(binding)}
        json_bytes(manifest)
        state = cls(root, manifest)
        path = state.directory / "manifest.json"
        if resume:
            if not path.is_file():
                raise ValueError("missing recovery state; use a new output directory")
            state._safe_path(".batch-resume/manifest.json")
            actual = state._load(path)
            if actual != manifest:
                raise ValueError("batch resume binding or recovery version differs; use a new output directory")
            state.validate()
        else:
            if state.directory.exists():
                raise ValueError("recovery state already exists; use --resume or a new output directory")
            atomic_bytes(path, json_bytes(manifest))
        return state

    @staticmethod
    def _load(path: Path) -> dict[str, Any]:
        try:
            def unique_object(pairs):
                result = {}
                for key, item in pairs:
                    if key in result:
                        raise ValueError("duplicate JSON key")
                    result[key] = item
                return result
            value = json.loads(path.read_text(), object_pairs_hook=unique_object,
                               parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            if not isinstance(value, dict):
                raise ValueError("record must be an object")
            json_bytes(value)
            return value
        except (OSError, ValueError, TypeError) as error:
            raise ValueError(f"malformed recovery record: {path.name}") from error

    def _safe_path(self, relative: str) -> Path:
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("unsafe recovery payload path")
        target = self.root / path
        if not target.resolve().is_relative_to(self.root):
            raise ValueError("escaping recovery payload path")
        # Symlinks in managed paths could redirect a later atomic write.
        if any(parent.is_symlink() for parent in (target, *target.parents) if parent.is_relative_to(self.root)):
            raise ValueError("symlink recovery payload path")
        return target

    def relative_path(self, path: Path) -> str:
        """Normalize root aliases without resolving symlinks below the root."""
        path = Path(path).expanduser().absolute()
        ancestors = (path, *path.parents)
        # Prefer the lexical canonical root, so an inner symlink back to the
        # root cannot masquerade as another spelling of the output directory.
        if self.root in ancestors:
            base = self.root
        else:
            bases = [parent for parent in ancestors if parent.resolve() == self.root]
            if not bases:
                raise ValueError("escaping recovery payload path")
            base = bases[-1]
        relative = path.relative_to(base)
        current = base
        for part in relative.parts:
            current /= part
            if current.is_symlink():
                raise ValueError("symlink recovery payload path")
        self._safe_path(relative.as_posix())
        return relative.as_posix()

    def unit_path(self, stage: str, key: str, suffix: str = ".json") -> Path:
        token = hashlib.sha256(json_bytes([stage, key])).hexdigest()
        return self._safe_path(f".batch-resume/payloads/{token}{suffix}")

    def _record_path(self, stage: str, key: str) -> Path:
        token = hashlib.sha256(json_bytes([stage, key])).hexdigest()
        return self._safe_path(f".batch-resume/units/{token}.json")

    def _check_unit_key(self, stage: str, key: str) -> None:
        binding = self.manifest["binding"]
        if "roles" in binding:
            roles = {name.removesuffix("_data"): item["ids"] for name, item in binding["roles"].items()}
            if stage == "feature" or stage.startswith("feature:view:"):
                role, _, sample = key.partition(":")
                allowed = sample in roles.get(role, ())
            else:
                allowed = key in roles.get("query", roles.get("input", ()))
        else:
            allowed = key in binding.get("ids", binding.get("requested_keys", ()))
            if not allowed:
                allowed = self.alias_source(key) is not None
        if not allowed:
            raise ValueError("foreign recovery unit key")

    def _alias_path(self, key: str) -> Path:
        token = hashlib.sha256(key.encode()).hexdigest()
        return self._safe_path(f".batch-resume/aliases/{token}.json")

    def alias_source(self, key: str) -> str | None:
        path = self._alias_path(key)
        if not path.exists():
            return None
        value = self._load(path)
        source = value.get("source")
        if value.get("key") != key or source == key or source not in self.manifest["binding"].get("requested_keys", ()):
            raise ValueError("foreign recovery alias")
        return source

    def bind_alias(self, key: str, source: str) -> None:
        self._check_source_key(source)
        previous = self.alias_source(key)
        if previous is not None and previous != source:
            raise ValueError("changed recovery alias source")
        if key in self.manifest["binding"].get("requested_keys", ()) and key != source:
            raise ValueError("recovery alias shadows a requested key")
        if previous is None:
            atomic_bytes(self._alias_path(key), json_bytes({"key": key, "source": source}))

    def aliases_for(self, source: str) -> list[str]:
        keys = []
        for path in (self.directory / "aliases").glob("*.json"):
            value = self._load(path)
            key = value.get("key")
            if not isinstance(key, str) or path != self._alias_path(key):
                raise ValueError("malformed recovery alias")
            if self.alias_source(key) == source:
                keys.append(key)
        return sorted(keys)

    def _validate_record(self, path: Path) -> dict[str, Any]:
        record = self._load(path)
        if set(record) != {"stage", "key", "value", "files", "content_sha256"} or not isinstance(record["value"], dict):
            raise ValueError("malformed recovery unit")
        if not isinstance(record["stage"], str) or not isinstance(record["key"], str):
            raise ValueError("malformed recovery unit identity")
        self._check_unit_key(record["stage"], record["key"])
        if self._record_path(record["stage"], record["key"]) != path:
            raise ValueError("foreign recovery unit identity")
        if not isinstance(record["files"], dict):
            raise ValueError("malformed recovery file inventory")
        for relative, digest in record["files"].items():
            self._safe_path(relative)
            allowed = {".batch-resume"} if "roles" in self.manifest["binding"] else {".batch-resume", "labels", "regions", "crops", "masked", "overlay", "reference_results", "predictions"}
            if Path(relative).parts[0] not in allowed:
                raise ValueError("unexpected recovery payload path")
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("malformed recovery digest")
        if not isinstance(record["content_sha256"], str) or len(record["content_sha256"]) != 64:
            raise ValueError("malformed recovery content digest")
        return record

    @staticmethod
    def _content_matches(record: Mapping[str, Any]) -> bool:
        content = {key: value for key, value in record.items() if key != "content_sha256"}
        return hashlib.sha256(json_bytes(content)).hexdigest() == record["content_sha256"]

    def validate(self) -> None:
        self._safe_path(".batch-resume/manifest.json")
        for key in self.manifest["binding"].get("requested_keys", ()):
            self.aliases_for(key)
        for path in (self.directory / "units").glob("*.json"):
            self._validate_record(path)
        for name in ("units", "sources", "aliases", "payloads"):
            self._safe_path(f".batch-resume/{name}")
        for path in (self.directory / "sources").glob("*.json"):
            value = self._load(path)
            key = value.get("key")
            if not isinstance(key, str) or path != self._source_path(key):
                raise ValueError("malformed source binding")
            self._check_source_key(key)
            if not isinstance(value.get("sha256"), str) or len(value["sha256"]) != 64:
                raise ValueError("malformed source digest")

    def unit_record(self, stage: str, key: str) -> dict[str, Any] | None:
        """Return the authenticated metadata, including its expected payload digests."""
        path = self._record_path(stage, key)
        if not path.exists():
            return None
        record = self._validate_record(path)
        return record if self._content_matches(record) else None

    def read_unit(self, stage: str, key: str) -> dict[str, Any] | None:
        record = self.unit_record(stage, key)
        if record is None:
            return None
        for relative, digest in record["files"].items():
            payload = self._safe_path(relative)
            if not payload.is_file() or digest_file(payload) != digest:
                return None
        return record["value"]

    def unit_value(self, stage: str, key: str) -> dict[str, Any] | None:
        """Read validated ownership metadata even when a payload needs repair."""
        path = self._record_path(stage, key)
        if not path.exists():
            return None
        record = self._validate_record(path)
        if not self._content_matches(record):
            raise ValueError("recovery ownership metadata integrity check failed")
        return record["value"]

    def commit_unit(self, stage: str, key: str, value: Mapping[str, Any], *, files: Sequence[Path]) -> None:
        json_bytes(value)
        self._check_unit_key(stage, key)
        inventory = {}
        for file in files:
            relative = self.relative_path(file)
            payload = self._safe_path(relative)
            inventory[relative] = digest_file(payload)
        record = {"stage": stage, "key": key, "value": dict(value), "files": inventory}
        for relative in inventory:
            allowed = {".batch-resume"} if "roles" in self.manifest["binding"] else {".batch-resume", "labels", "regions", "crops", "masked", "overlay", "reference_results", "predictions"}
            if Path(relative).parts[0] not in allowed:
                raise ValueError("unexpected recovery payload path")
        record["content_sha256"] = hashlib.sha256(json_bytes(record)).hexdigest()
        atomic_bytes(self._record_path(stage, key), json_bytes(record))

    def invalidate_unit(self, stage: str, key: str) -> None:
        self._record_path(stage, key).unlink(missing_ok=True)

    def _check_source_key(self, key: str) -> None:
        binding = self.manifest["binding"]
        keys = binding.get("ids", binding.get("requested_keys", ()))
        if key not in keys:
            raise ValueError("source key is outside the fixed request")

    def _source_path(self, key: str) -> Path:
        token = hashlib.sha256(key.encode()).hexdigest()
        return self._safe_path(f".batch-resume/sources/{token}.json")

    def source_digest(self, key: str) -> str | None:
        self._check_source_key(key)
        path = self._source_path(key)
        return self._load(path)["sha256"] if path.exists() else None

    def bind_source(self, key: str, sha256: str) -> None:
        previous = self.source_digest(key)
        if previous is not None and previous != sha256:
            raise ValueError(f"source bytes changed for {key!r}; use a new output directory")
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise ValueError("invalid source digest")
        if previous is None:
            atomic_bytes(self._source_path(key), json_bytes({"key": key, "sha256": sha256}))

    def invalidate_publication(self) -> None:
        self._safe_path(".batch-resume/final.json").unlink(missing_ok=True)

    def commit_publication(self, *, record: Path, files: Sequence[Path],
                           expected_digests: Mapping[Path, str] | None = None) -> None:
        inventory = {}
        for path in dict.fromkeys([record, *files]):
            relative = self.relative_path(path)
            inventory[relative] = digest_file(self._safe_path(relative))
        for path, expected in (expected_digests or {}).items():
            if inventory.get(self.relative_path(path)) != expected:
                raise ValueError(f"publication file differs from committed digest: {path}")
        relative = self.relative_path(record)
        value = {"binding_sha256": self.binding_digest, "record": relative,
                 "record_sha256": inventory[relative], "files": inventory}
        atomic_bytes(self._safe_path(".batch-resume/final.json"), json_bytes(value))

    def publication_record(self) -> dict[str, Any]:
        """Authenticate the public record independently of repairable payloads."""
        path = self._safe_path(".batch-resume/final.json")
        if not path.is_file():
            raise ValueError("batch publication is incomplete; resume the original run")
        receipt = self._load(path)
        if set(receipt) != {"binding_sha256", "record", "record_sha256", "files"}:
            raise ValueError("invalid batch publication structure")
        if receipt.get("binding_sha256") != self.binding_digest or not isinstance(receipt.get("files"), dict) or not receipt["files"]:
            raise ValueError("invalid batch publication binding")
        if not isinstance(receipt.get("record"), str) or not isinstance(receipt.get("record_sha256"), str):
            raise ValueError("invalid batch publication record")
        if receipt.get("files", {}).get(receipt.get("record")) != receipt.get("record_sha256"):
            raise ValueError("invalid batch publication record")
        record = self._safe_path(receipt["record"])
        if not record.is_file() or digest_file(record) != receipt["record_sha256"]:
            raise ValueError("batch publication record is incomplete")
        return receipt

    def require_publication(self) -> dict[str, Any]:
        receipt = self.publication_record()
        for relative, digest in receipt["files"].items():
            file = self._safe_path(relative)
            if not file.is_file() or digest_file(file) != digest:
                raise ValueError(f"batch publication file is incomplete: {relative}")
        return receipt
