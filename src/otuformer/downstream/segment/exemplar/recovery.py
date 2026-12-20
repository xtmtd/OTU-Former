"""Exemplar recovery adapter over shared BatchJournal primitives."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ....utils.io import check_output_dir, prepare_output_dir
from ...batch_resume import BatchJournal, atomic_bytes, digest_file, json_bytes
from .artifacts import (
    ExemplarPrediction,
    ExemplarProduct,
    build_exemplar_manifest,
    finalize_exemplar_product,
    open_exemplar_product,
    product_manifest_sha256,
    read_record_row,
    record_row_json,
    write_record_files,
)
from .inputs import ExemplarInputError, ExemplarRequest, exemplar_protected_paths
from .evaluation import evaluate_online_exemplar
from .runtime import ExemplarPredictionRecord, IMPLEMENTATION_IDENTITY

__all__ = [
    "UNIT_SCHEMA_VERSION",
    "EVALUATION_FILES",
    "ResumeState",
    "preflight_resume",
    "prepare_resume",
    "reuse_completed",
    "load_reused_record",
    "invalidate_attached_evaluation",
    "publish_exemplar",
    "ExemplarRecovery",
]

UNIT_SCHEMA_VERSION = "otuformer.exemplar.recovery-unit.v1"
RESOLUTION_SCHEMA_VERSION = "otuformer.exemplar.resolved-identity.v1"
UNIT_STAGE = "exemplar"
RESOLUTION_STAGE = "exemplar-resolution"
EVALUATION_FILES = (
    "summary.json",
    "metrics.csv",
    "per_image.csv",
    "per_image_boundaries.csv",
    "per_object_coverage.csv",
    "evaluation_provenance.json",
    "run_provenance.json",
)
EVALUATION_OPTIONAL = (
    "coco_id_map.json",
    "coco_metrics.csv",
    "confusion.pdf",
    "confusion_matrix.csv",
    "confusion_matrix_normalized.csv",
    "per_class.csv",
)


@dataclass
class ResumeState:
    request: ExemplarRequest
    binding: Mapping[str, Any]
    journal: BatchJournal
    product_root: Path
    observed_source_digests: Mapping[str, str]
    resolution: Mapping[str, Any] | None = None
    rows: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    lock_fd: int | None = None
    lock_path: Path | None = None


def _protected_paths(request: ExemplarRequest) -> tuple[Path, ...]:
    return exemplar_protected_paths(request)


def _safe_under(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"unsafe evaluation path {relative!r}")
    candidate = root / path
    root_resolved = root.resolve()
    if root_resolved not in candidate.resolve(strict=False).parents:
        raise ValueError(f"evaluation path escapes product: {relative!r}")
    for parent in (candidate, *candidate.parents):
        if parent == root_resolved or root_resolved not in parent.parents:
            continue
        if parent.is_symlink():
            raise ValueError(f"evaluation path traverses symlink: {relative!r}")
    return candidate


def _release_lock(state: ResumeState | None) -> None:
    if state is None or state.lock_fd is None:
        return
    try:
        import fcntl

        try:
            fcntl.flock(state.lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
    except ImportError:  # pragma: no cover - Windows
        pass
    try:
        os.close(state.lock_fd)
    except OSError:
        pass
    state.lock_fd = None
    try:
        if state.lock_path is not None:
            state.lock_path.unlink(missing_ok=True)
    except OSError:
        pass


def _acquire_lock(out_dir: Path) -> tuple[int, Path]:
    out = Path(out_dir).expanduser().absolute()
    if out.is_symlink():
        raise ValueError("exemplar output directory must not be a symlink")
    out = out.parent.resolve() / out.name
    out.parent.mkdir(parents=True, exist_ok=True)
    lock_path = out.parent / f".{out.name}.exemplar.lock"
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(lock_path, flags, 0o600)
    except OSError as exc:
        raise ValueError(f"cannot open exemplar writer lock: {exc}") from exc
    try:
        import fcntl

        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            raise ValueError(f"exemplar output destination is busy: {out}") from exc
    except ImportError:  # pragma: no cover - Windows
        pass
    return fd, lock_path


def _check_request_resume(request: ExemplarRequest) -> None:
    if request.resume and request.overwrite:
        raise ValueError("--resume is incompatible with --overwrite")
    if not request.out_dir:
        raise ValueError("exemplar output directory is missing")


def _resolution_key(binding: Mapping[str, Any]) -> str:
    keys = list(binding.get("requested_keys", ()))
    if not keys:
        raise ValueError("exemplar binding has no requested target key")
    return str(keys[0])


def _canonical_resolution(resolution: Mapping[str, Any]) -> dict[str, Any]:
    try:
        return json.loads(json.dumps(dict(resolution), sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("resolved identity must contain finite JSON values") from exc


def _read_resolution(
    journal: BatchJournal, binding: Mapping[str, Any]
) -> dict[str, Any] | None:
    key = _resolution_key(binding)
    value = journal.read_unit(RESOLUTION_STAGE, key)
    if value is None:
        return None
    if (
        not isinstance(value, Mapping)
        or set(value) != {"schema_version", "resolution"}
        or value.get("schema_version") != RESOLUTION_SCHEMA_VERSION
        or not isinstance(value.get("resolution"), Mapping)
    ):
        raise ValueError("malformed stored resolved exemplar identity")
    return _canonical_resolution(value["resolution"])


def _has_completed_rows(journal: BatchJournal, binding: Mapping[str, Any]) -> bool:
    return any(
        journal.unit_record(UNIT_STAGE, str(key)) is not None
        for key in binding.get("requested_keys", ())
    )


def _check_resolved_state(
    root: Path, journal: BatchJournal, binding: Mapping[str, Any]
) -> dict[str, Any] | None:
    stored = _read_resolution(journal, binding)
    manifest_path = Path(root) / "manifest.json"
    if manifest_path.exists():
        if stored is None:
            raise ValueError("recovery state is missing its resolved identity record")
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError("exemplar product manifest is unreadable")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"exemplar product manifest is malformed: {exc}") from exc
        from .artifacts import _validate_product_manifest

        _validate_product_manifest(manifest)
        provenance = manifest.get("provenance") or {}
        problems = []
        if manifest.get("basis") != stored.get("basis"):
            problems.append("basis")
        if manifest.get("rank_selection") != stored.get("rank_selection"):
            problems.append("rank_selection")
        if provenance.get("removed_invalid_references", []) != stored.get("removed_invalid_references", []):
            problems.append("removed_invalid_references")
        if provenance.get("reference_ids", []) != stored.get("reference_ids", []):
            problems.append("reference_ids")
        if problems:
            raise ValueError(
                "stored resolved exemplar identity disagrees with product manifest: "
                + ", ".join(problems)
            )
    elif stored is None and _has_completed_rows(journal, binding):
        raise ValueError(
            "recovery state has completed rows but no resolved identity record"
        )
    return stored


def _persist_resolution(
    state: ResumeState, resolution: Mapping[str, Any]
) -> dict[str, Any]:
    canonical = _canonical_resolution(resolution)
    existing = _read_resolution(state.journal, state.binding)
    if existing is not None:
        if existing != canonical:
            differing = sorted(
                key
                for key in set(existing) | set(canonical)
                if existing.get(key) != canonical.get(key)
            )
            raise ValueError(
                "resolved exemplar identity differs from recovery state: changed "
                + ", ".join(str(key) for key in differing)
            )
        return existing
    if _has_completed_rows(state.journal, state.binding):
        raise ValueError("recovery state has completed rows but no resolved identity record")
    self_key = _resolution_key(state.binding)
    state.journal.commit_unit(
        RESOLUTION_STAGE,
        self_key,
        {"schema_version": RESOLUTION_SCHEMA_VERSION, "resolution": canonical},
        files=(),
    )
    return canonical


def _product_manifest_matches(root: Path, binding_digest: str) -> None:
    manifest_path = Path(root) / "manifest.json"
    if not manifest_path.exists():
        return
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("exemplar product manifest is unreadable")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"exemplar product manifest is malformed: {exc}") from exc
    from .artifacts import _validate_product_manifest

    _validate_product_manifest(manifest)
    binding = (manifest.get("provenance") or {}).get("binding")
    if not isinstance(binding, Mapping) or binding.get("binding_sha256") != binding_digest:
        raise ValueError("exemplar product manifest binding differs from recovery state")


def preflight_resume(request: ExemplarRequest, binding: Mapping[str, Any]) -> None:
    """Validate resume/journal state and output safety before activation."""
    if not isinstance(request, ExemplarRequest):
        raise ValueError("preflight_resume needs an ExemplarRequest")
    _check_request_resume(request)
    root = Path(request.out_dir)
    protected = _protected_paths(request)
    if request.resume:
        if not root.is_dir():
            raise ValueError("missing recovery state; use a new output directory")
        try:
            journal = BatchJournal.open(
                root, operation="exemplar", binding=binding, resume=True
            )
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        _product_manifest_matches(root, journal.binding_digest)
        _check_resolved_state(root, journal, binding)
        return
    if (root / ".batch-resume").exists() and not request.overwrite:
        raise ValueError("recovery state already exists; use --resume or a new output directory")
    try:
        check_output_dir(
            root,
            overwrite=bool(request.overwrite),
            allow_existing=False,
            protected_paths=protected,
        )
    except (ValueError, FileExistsError) as exc:
        raise ValueError(str(exc)) from exc


def prepare_resume(
    request: ExemplarRequest,
    binding: Mapping[str, Any],
    observed_source_digests: Mapping[str, str],
) -> ResumeState:
    """Open or create the shared journal, lock the writer and bind sources."""
    _check_request_resume(request)
    if not isinstance(observed_source_digests, Mapping):
        raise ValueError("observed source digests must be a mapping")
    ids = list(binding.get("ids", binding.get("requested_keys", ())))
    observed = {str(key): str(digest) for key, digest in observed_source_digests.items()}
    if set(observed) != set(ids):
        missing = sorted(set(ids) - set(observed))
        extra = sorted(set(observed) - set(ids))
        raise ValueError(
            "observed source identities differ from the request binding"
            + (f"; missing {missing}" if missing else "")
            + (f"; extra {extra}" if extra else "")
        )
    for key, digest in observed.items():
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError(f"invalid source digest for {key!r}")

    root = Path(request.out_dir).expanduser().absolute()
    lock_fd, lock_path = _acquire_lock(root)
    state = None
    try:
        if request.resume:
            if not root.is_dir():
                raise ValueError("missing recovery state; use a new output directory")
            journal = BatchJournal.open(
                root, operation="exemplar", binding=binding, resume=True
            )
            _product_manifest_matches(root, journal.binding_digest)
            _check_resolved_state(root, journal, binding)
            root = journal.root
        else:
            protected = _protected_paths(request)
            prepare_output_dir(
                root,
                overwrite=bool(request.overwrite),
                allow_existing=False,
                protected_paths=protected,
            )
            journal = BatchJournal.open(
                root, operation="exemplar", binding=binding, resume=False
            )
        state = ResumeState(
            request=request,
            binding=dict(binding),
            journal=journal,
            product_root=Path(journal.root),
            observed_source_digests=observed,
            lock_fd=lock_fd,
            lock_path=lock_path,
        )
        for key, digest in observed.items():
            journal.bind_source(key, digest)
        journal.invalidate_publication()
        return state
    except BaseException:
        if state is not None:
            _release_lock(state)
        else:
            try:
                import fcntl

                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except (ImportError, OSError):
                pass
            try:
                os.close(lock_fd)
            except OSError:
                pass
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _unit_value_matches(state: ResumeState, key: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {
        "schema_version",
        "stage",
        "source_key",
        "source_sha256",
        "row",
    }:
        raise ValueError("malformed exemplar recovery unit metadata")
    if value["schema_version"] != UNIT_SCHEMA_VERSION or value["stage"] != UNIT_STAGE:
        raise ValueError("unsupported exemplar recovery unit metadata version")
    if value["source_key"] != key:
        raise ValueError("exemplar recovery unit source identity mismatch")
    source_digest = state.journal.source_digest(key)
    if source_digest is None:
        raise ValueError("completed exemplar unit has no bound source digest")
    if value["source_sha256"] != source_digest:
        raise ValueError("completed exemplar unit source digest differs from its binding")
    row = value["row"]
    if not isinstance(row, Mapping) or row.get("image_key") != key:
        raise ValueError("completed exemplar unit row identity mismatch")
    return dict(row)


def load_reused_record(
    state: ResumeState, key: str
) -> ExemplarPredictionRecord | None:
    """Authenticate one completed unit and re-read its managed product files."""
    value = state.journal.read_unit(UNIT_STAGE, key)
    if value is None:
        return None
    row = _unit_value_matches(state, key, value)
    try:
        record = read_record_row(state.product_root, row)
    except (ValueError, OSError, KeyError):
        return None
    state.rows[key] = row
    return ExemplarPredictionRecord(
        image_key=record.image_key,
        width=record.width,
        height=record.height,
        labels=np.asarray(record.prediction.labels),
        support=np.asarray(record.prediction.support),
        status=record.status,
        score=record.score,
        score_basis=record.score_basis,
        diagnostics=dict(record.diagnostics),
        reference_results=tuple(dict(item) for item in record.reference_results),
    )


def reuse_completed(state: ResumeState, key: str) -> bool:
    return load_reused_record(state, key) is not None


def invalidate_attached_evaluation(state: ResumeState) -> None:
    root = Path(state.product_root)
    evaluation = root / "evaluation"
    if not evaluation.exists():
        return
    if evaluation.is_symlink() or not evaluation.is_dir():
        raise ValueError("evaluation directory is not a regular directory")
    summary_path = _safe_under(root, "evaluation/summary.json")
    try:
        old = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    except (OSError, ValueError):
        old = {}
    if not isinstance(old, Mapping):
        old = {}
    payload = dict(old)
    payload["status"] = "incomplete"
    payload["reason"] = "exemplar batch recovery in progress"
    atomic_bytes(summary_path, json_bytes(payload))
    for name in (*EVALUATION_FILES, *EVALUATION_OPTIONAL):
        if name == "summary.json":
            continue
        path = evaluation / name
        if path.is_symlink():
            raise ValueError(f"evaluation file must not be a symlink: {name}")
        path.unlink(missing_ok=True)


def _load_rgb_for_export(
    request: ExemplarRequest, key: str, width: int, height: int
) -> np.ndarray | None:
    if request.input_images_dir is None:
        return None
    from PIL import Image, UnidentifiedImageError

    from ....data.paths import ReferenceError, resolve_reference

    try:
        _resolved_key, path = resolve_reference(
            Path(request.input_images_dir), key, basename_fallback=False
        )
        with Image.open(path) as opened:
            rgb = opened.convert("RGB")
            array = np.asarray(rgb, dtype=np.uint8)
    except (ReferenceError, UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"cannot read RGB image for export {key!r}: {exc}") from exc
    if array.shape != (int(height), int(width), 3):
        raise ValueError("RGB export image dimensions disagree with the prediction")
    return np.ascontiguousarray(array)


def _prediction_payload_files(root: Path) -> list[Path]:
    root = Path(root)
    files: list[Path] = []
    for name in ("predictions.jsonl", "per_image.csv", "objects.csv"):
        path = root / name
        if path.is_symlink():
            raise ValueError("prediction payload file must not be a symlink")
        if path.is_file():
            files.append(path)
    for path in sorted(root.glob("coco_instances.*.json")):
        if path.is_symlink():
            raise ValueError("prediction payload file must not be a symlink")
        if path.is_file():
            files.append(path)
    bases = [
        root / name
        for name in (
            "labels",
            "regions",
            "coco",
            "crops",
            "masked",
            "overlay",
            "reference_results",
            "components",
            "support",
            "predictions",
        )
        if (root / name).exists()
    ]
    for base in bases:
        if base.is_symlink() or not base.is_dir():
            raise ValueError("prediction payload directory must not be a symlink")
        for directory, subdirs, names in os.walk(base, followlinks=False):
            current = Path(directory)
            if current.is_symlink():
                raise ValueError("prediction payload directory must not be a symlink")
            for name in sorted(names):
                path = current / name
                if path.is_symlink():
                    raise ValueError("prediction payload file must not be a symlink")
                if path.is_file():
                    files.append(path)
            for name in subdirs:
                if (current / name).is_symlink():
                    raise ValueError("prediction payload directory must not be a symlink")
    return sorted(files)


def _validate_attached_evaluation(root: Path, manifest_sha256: str) -> list[Path]:
    evaluation = root / "evaluation"
    if not evaluation.exists():
        return []
    if evaluation.is_symlink() or not evaluation.is_dir():
        raise ValueError("evaluation directory is not a regular directory")
    for name in EVALUATION_FILES:
        path = _safe_under(root, f"evaluation/{name}")
        if not path.is_file():
            raise ValueError(f"cannot publish incomplete attached evaluation: missing {name}")
    summary_path = _safe_under(root, "evaluation/summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "complete":
        raise ValueError("cannot publish incomplete attached evaluation")
    provenance_path = _safe_under(root, "evaluation/evaluation_provenance.json")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if (
        not isinstance(provenance, Mapping)
        or provenance.get("format") != "otuformer.exemplar.evaluation.v1"
        or provenance.get("status") != "complete"
        or provenance.get("prediction_manifest_sha256") != manifest_sha256
    ):
        raise ValueError(
            "attached evaluation provenance is not bound to the final prediction manifest"
        )
    files = []
    for name in (*EVALUATION_FILES, *EVALUATION_OPTIONAL):
        path = evaluation / name
        if path.is_file() and not path.is_symlink():
            files.append(path)
    return files


def publish_exemplar(
    state: ResumeState, product_root: Path, *, complete: bool
) -> None:
    try:
        root = Path(product_root)
        if root.resolve() != state.product_root.resolve():
            raise ValueError("product root disagrees with recovery state")
        if not complete:
            state.journal.invalidate_publication()
            return
        if state.resolution is None:
            raise ValueError("resolved basis/rank identity was not bound")
        requested = list(state.binding.get("requested_keys", ()))
        missing = [key for key in requested if key not in state.rows]
        if missing:
            raise ValueError(
                f"cannot publish incomplete exemplar predictions: missing {missing[:3]}"
            )
        resolution = {
            **dict(state.resolution),
            "binding": {
                "binding_sha256": state.journal.binding_digest,
                "source_roles": state.binding.get("source_roles"),
            },
        }
        manifest = build_exemplar_manifest(
            state.request,
            resolution=resolution,
            implementation_identity=IMPLEMENTATION_IDENTITY,
        )
        ordered_rows = [state.rows[key] for key in requested]
        product = finalize_exemplar_product(root, manifest, ordered_rows)
        if state.request.truth_data is not None:
            evaluate_online_exemplar(state.request, root, root / "evaluation")
        manifest_path = root / "manifest.json"
        manifest_digest = digest_file(manifest_path)
        if manifest_digest != product.manifest_sha256:
            raise ValueError("finalized exemplar manifest digest changed unexpectedly")
        files: list[Path] = [manifest_path]
        expected: dict[Path, str] = {
            manifest_path: manifest_digest,
        }
        files.extend(_prediction_payload_files(root))
        files.extend(_validate_attached_evaluation(root, manifest_digest))
        state.journal.commit_publication(
            record=manifest_path,
            files=files,
            expected_digests=expected or None,
        )
        state.resolution = resolution
    finally:
        _release_lock(state)


class ExemplarRecovery:
    """Concrete ResumePort backed by shared BatchJournal and task writer."""

    def __init__(self) -> None:
        self.request: ExemplarRequest | None = None
        self.binding: Mapping[str, Any] | None = None
        self.state: ResumeState | None = None

    def preflight(self, request: ExemplarRequest, binding: Mapping[str, Any]) -> None:
        preflight_resume(request, binding)
        self.request = request
        self.binding = dict(binding)

    def bind_sources(self, source_digests: Mapping[str, str]) -> None:
        if self.request is None or self.binding is None:
            raise ValueError("exemplar recovery preflight must run before source binding")
        self.state = prepare_resume(self.request, self.binding, source_digests)

    def bind_resolved(self, resolution: Mapping[str, Any]) -> None:
        if self.state is None:
            raise ValueError("exemplar recovery source binding must run before resolution")
        if not isinstance(resolution, Mapping):
            raise ValueError("resolved identity must be a mapping")
        self.state.resolution = _persist_resolution(self.state, resolution)

    def invalidate_evaluation(self) -> None:
        if self.state is None:
            raise ValueError("exemplar recovery must be prepared before invalidation")
        invalidate_attached_evaluation(self.state)

    def reuse_completed(self, key: str) -> ExemplarPredictionRecord | None:
        if self.state is None:
            raise ValueError("exemplar recovery must be prepared before reuse")
        return load_reused_record(self.state, key)

    def record_completed(
        self, key: str, record: ExemplarPredictionRecord
    ) -> None:
        if self.state is None:
            raise ValueError("exemplar recovery must be prepared before recording")
        if self.state.resolution is None:
            raise ValueError("resolved identity must be bound before recording predictions")
        if key not in set(self.binding.get("requested_keys", ())):
            raise ValueError("completed row key is outside the fixed request")
        source_digest = self.state.journal.source_digest(key)
        if source_digest is None:
            raise ValueError("completed row has no bound source digest")
        rgb = None
        if (
            self.request.save_object_crops != "none"
            or self.request.save_overlay != "none"
            or self.request.save_masked_image == "black"
        ):
            rgb = _load_rgb_for_export(
                self.request, key, int(record.width), int(record.height)
            )
        row, _components, files = write_record_files(
            self.state.product_root,
            record,
            export_components=bool(self.request.export_components),
            connectivity=int(self.request.connectivity),
            rgb=rgb,
            save_object_crops=self.request.save_object_crops,
            megaregion_distance_px=float(self.request.megaregion_distance_px),
            save_masked_image=self.request.save_masked_image,
            save_overlay=self.request.save_overlay,
            save_support=self.request.save_support,
            concept=str((self.request.manifest.concept if self.request.manifest is not None else "exemplar")),
        )
        value = {
            "schema_version": UNIT_SCHEMA_VERSION,
            "stage": UNIT_STAGE,
            "source_key": key,
            "source_sha256": source_digest,
            "row": row,
        }
        self.state.journal.commit_unit(UNIT_STAGE, key, value, files=files)
        self.state.rows[key] = row

    def publish(self, complete: bool) -> None:
        if self.state is None:
            if not complete:
                return
            raise ValueError("exemplar recovery must be prepared before publication")
        publish_exemplar(self.state, self.state.product_root, complete=complete)

    def close(self) -> None:
        if self.state is not None:
            _release_lock(self.state)

