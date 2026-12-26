"""Finetune losses, provenance, pseudo rounds and optimizer layout."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, NamedTuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from otuformer.constants import (
    ARCFACE_FAMILY_LOSSES,
    DINO_CENTERING_MODES,
    DINO_PROTOTYPES_MIN,
    IBOT_PROTOTYPES_MIN,
    LEGACY_RELATIONAL_PAIRING,
    MASKING_STRATEGIES,
    MAX_SUBCENTERS,
    MIN_SUBCENTERS,
    PATCH_LOSS_MODES,
    RELATIONAL_CENTER_SOURCE_CHOICES,
    RELATIONAL_PAIRING_CHOICES,
    RELATIONAL_TEACHER_VIEW_CHOICES,
    SSL_HEAD_BY_METHOD,
    SSL_METHODS,
)
from otuformer.training.dataset import (
    FINETUNE_AUGMENTATIONS,
    ORIENTATION_POLICIES,
    PRETRAIN_AUGMENTATIONS,
    IndexedDataset,
    MetricDataset,
    MultiCropDataset,
    ResolvedTrainingImages,
    _build_recursive_index,
    _resolve_image_path,
    _supports_recursive_lookup,
    build_finetune_augmentation_config,
    build_pretrain_augmentation_config,
    build_weak_teacher_augmentation_config,
    center_crop_eval_transform,
)
from otuformer.training.loss import (
    ArcFaceLoss,
    LOSS_REGISTRY,
    SubCenterArcFaceLoss,
    SupConLoss,
    dino_distillation_loss,
    ibot_patch_loss,
    koleo_loss,
    masked_patch_cosine_loss,
)
from otuformer.vision.model import (
    PATCH_TARGET_LAYERS,
    ArcFaceEmbeddingHead,
    OTUFormerEncoder,
    PatchObjective,
    native_register_count,
)
from otuformer.utils.checkpoint import (
    ARCFACE_EMBEDDING_HEAD,
    PROJECTION_EMBEDDING_HEAD,
    load_checkpoint,
    recorded_register_count,
    resolve_checkpoint,
    resolve_checkpoint_embedding_head,
    resolve_projector_out_dim,
    save_checkpoint,
)
from otuformer.utils.paths import canonical_image_ref, path_identity
from otuformer.utils.size import (
    _positive_int,
    resolve_backbone_native_size,
    resolve_training_image_size,
    validate_input_size,
)
from .augmentation import (
    _finetune_register_plan,
    _select_augmentation_profile,
    _select_orientation_policy,
)
from .pretrain_recipe import (
    _assert_complete_ssl_projector,
)

def _resolve_finetune_ssl_source(
    checkpoint: dict[str, Any],
) -> tuple[str, str] | None:
    """SSL identity of a fine-tune source.

    An active SSL payload yields its own pair (including a historical relational
    inference); a metric-head descendant yields only its validated, SHA-anchored
    source pair. A hash or path alone never produces a pair.
    """
    from otuformer.utils.checkpoint import (
        resolve_checkpoint_ssl_identity,
        resolve_checkpoint_ssl_source,
    )

    state = checkpoint.get("model_state_dict")
    if isinstance(state, dict) and state:
        identity = resolve_checkpoint_ssl_identity(checkpoint, state)
        if identity is not None:
            return identity
    return resolve_checkpoint_ssl_source(checkpoint)


def _declared_readout_width(checkpoint: dict[str, Any]) -> int | None:
    cfg = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    if not isinstance(cfg, dict):
        return None
    contract = cfg.get("cls_feature_contract")
    if contract is None:
        return None
    if not isinstance(contract, dict):
        raise ValueError(
            "checkpoint config cls_feature_contract is not a current CLS feature "
            "contract; regenerate or retrain the readout."
        )
    if "cls_feature_schema_version" in contract:
        raise ValueError(
            "checkpoint config carries a legacy versioned CLS feature contract; "
            "regenerate or retrain the readout before reusing it."
        )
    from otuformer.vision.features import ClsFeatureContract

    parsed = ClsFeatureContract.from_json(contract)
    return int(parsed.representations[0].channels)


def _replace_probe_projector_for_readout(probe, head: str, out_dim: int) -> None:
    from otuformer.vision.model import ArcFaceEmbeddingHead, ProjectionHead

    width = getattr(probe, "_readout_projector_width", None)
    if width is None:
        return
    if width == int(getattr(probe.backbone, "num_features", width)):
        return
    if head == ARCFACE_EMBEDDING_HEAD:
        probe.projector = ArcFaceEmbeddingHead(width, out_dim)
    else:
        hidden = int(probe.projector.net[0].out_features)
        probe.projector = ProjectionHead(width, hidden, out_dim)


def preflight_finetune_source(
    checkpoint: dict[str, Any], model_name: str
) -> tuple[str, int]:
    """Validate a fine-tune source before the CLI creates or clears output.

    Active/source SSL identity is validated against the payload's actual
    ``model_state_dict``, so a valid teacher selection, a zero-register fallback
    or a later metric-head replacement cannot hide a conflicting alias.
    """
    from otuformer.utils.checkpoint import (
        preserved_rng,
        resolve_checkpoint_ssl_identity,
        resolve_checkpoint_ssl_source,
        resolve_projector_out_dim,
    )

    cfg = checkpoint.get("config") or {}
    resolved = cfg.get("model_name") or model_name
    image_size = resolve_training_image_size(checkpoint)
    state = checkpoint.get("model_state_dict")
    declared_dim = cfg.get("out_dim") or cfg.get("metric_embed_dim")
    state_dim = resolve_projector_out_dim(state) if isinstance(state, dict) else None
    out_dim = int(declared_dim) if declared_dim else (state_dim or 256)
    if isinstance(state, dict) and state:
        identity = resolve_checkpoint_ssl_identity(checkpoint, state)
        # A recorded source pair is provenance only, but it must be anchored and
        # consistent even on a source that is not itself an SSL payload.
        resolve_checkpoint_ssl_source(checkpoint)
        if identity is not None:
            with preserved_rng():
                probe = OTUFormerEncoder(
                    model_name=resolved,
                    out_dim=out_dim,
                    return_patch_tokens=True,
                    img_size=image_size,
                    pretrained=False,
                )
                probe._readout_projector_width = _declared_readout_width(checkpoint)
                _replace_probe_projector_for_readout(
                    probe,
                    ARCFACE_EMBEDDING_HEAD
                    if "projector.net.0.weight" in state and state["projector.net.0.weight"].shape[0] == 512
                    else PROJECTION_EMBEDDING_HEAD,
                    out_dim,
                )
            _assert_complete_ssl_projector(
                state, probe, out_dim, "model_state_dict"
            )
        else:
            from otuformer.utils.checkpoint import (
                resolve_checkpoint_embedding_head,
            )
            from otuformer.vision.checkpoint import assert_complete_projector

            head = resolve_checkpoint_embedding_head(checkpoint, state)
            with preserved_rng():
                probe = OTUFormerEncoder(
                    model_name=resolved, out_dim=out_dim, img_size=image_size,
                    pretrained=False,
                )
                if head == ARCFACE_EMBEDDING_HEAD:
                    probe.projector = ArcFaceEmbeddingHead(probe.backbone.num_features, out_dim)
                probe._readout_projector_width = _declared_readout_width(checkpoint)
                _replace_probe_projector_for_readout(probe, head, out_dim)
            assert_complete_projector(state, probe.projector)
    return _finetune_register_plan(checkpoint, resolved, image_size, out_dim)


def _validate_finetune_resume(
    checkpoint: dict[str, Any], current_class_labels: list[str], finetune_epochs: int
) -> None:
    validate_finetune_resume_progress(checkpoint, finetune_epochs)
    saved_labels = checkpoint.get("class_labels")
    if saved_labels is not None and list(saved_labels) != current_class_labels:
        raise ValueError("Cannot resume: training class labels differ from checkpoint.")
    if saved_labels is None:
        print("[Warning] Resume checkpoint lacks class labels; validating class count only.")


_MISSING = object()


_PROJECTOR_FIRST_LINEAR_KEYS = ("projector.net.0.weight", "projector.0.weight")


_ENCODER_STATE_PREFIXES = ("backbone.", "projector.")


def _has_encoder_weights(state: object) -> bool:
    """True when ``state`` carries at least one recognizable encoder parameter."""
    return isinstance(state, dict) and any(
        str(key).startswith(_ENCODER_STATE_PREFIXES) for key in state
    )


_LOSS_DIAGNOSTIC_FIELDS = (
    "epoch",
    "mode",
    "usable_batches",
    "skipped_batches",
    "valid_anchors",
    "margin_satisfied_fraction",
    "compact_hinge_fraction",
    "compact_mean_penalty",
    "local_assignments",
    "argmax_hits",
    "center_direction_cosine",
)


class LossDiagnosticsLogger:
    """Append-only per-epoch v0.8.0 loss diagnostics with a fixed schema."""

    def __init__(self, path: Path, *, validate_only: bool = False) -> None:
        self.path = Path(path)
        if not validate_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size > 0:
            with self.path.open("r", newline="", encoding="utf-8") as handle:
                header = next(csv.reader(handle), None)
            if header != list(_LOSS_DIAGNOSTIC_FIELDS):
                raise ValueError(
                    f"Unrecognized loss-diagnostics schema in {self.path}: "
                    f"{header}. Refusing to append. Move or remove the file to "
                    "start a new log."
                )
            return
        if not validate_only:
            with self.path.open("w", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=_LOSS_DIAGNOSTIC_FIELDS).writeheader()

    def log(self, **fields: object) -> None:
        row = {name: fields.get(name, "") for name in _LOSS_DIAGNOSTIC_FIELDS}
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=_LOSS_DIAGNOSTIC_FIELDS).writerow(row)


class BatchIdTraceLogger:
    """Opt-in JSON-lines trace of each training batch's indices and image refs."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            # Appending on resume matches LossDiagnosticsLogger: an existing
            # trace is extended, never truncated.
            self.path.write_text("", encoding="utf-8")

    def log(self, *, epoch: int, step: int, indices, refs) -> None:
        record = {
            "epoch": int(epoch),
            "step": int(step),
            "indices": [int(index) for index in indices],
            "refs": [str(ref) for ref in refs],
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _prototype_centers(loss_fn: nn.Module) -> torch.Tensor | None:
    """Detached L2-normalized ``(C, K, D)`` prototypes, or ``None`` if none.

    Ordinary ArcFace stores one center per class, so its ``(C, D)`` weight is
    returned as ``(C, 1, D)`` to keep every consumer on one shape.
    """
    weight = getattr(getattr(loss_fn, "head", None), "weight", None)
    if weight is None:
        return None
    centers = F.normalize(weight.detach(), dim=-1).clone()
    return centers.unsqueeze(1) if centers.ndim == 2 else centers


def _prototype_k(loss_fn: nn.Module) -> int:
    """Number of centers per class, for sizing the diagnostic counters."""
    centers = _prototype_centers(loss_fn)
    return int(centers.shape[1]) if centers is not None else 1


def _empty_loss_diagnostic_counts(num_classes: int, k: int) -> dict[str, object]:
    return {
        "local": [[0] * k for _ in range(num_classes)],
        "global": [[0] * k for _ in range(num_classes)],
        "margin_hits": 0,
        "samples": 0,
    }


#: Sentinel: no payload was supplied by the caller.
_UNLOADED = object()


@dataclass(frozen=True)
class _FinetuneHandoff:
    """Private preparation for one finetune invocation, never saved.

    Path-bound like the pretrain handoff: the payload and the decisions derived
    from it are reused only for the path they were loaded from. ``_UNLOADED``
    distinguishes "nothing handed over" from an explicitly supplied ``None``.
    """

    manifest: Any | None = None
    source_path: str | None = None
    source_checkpoint: Any = _UNLOADED
    loss_config: dict[str, Any] | None = None
    #: The CLI already ran the source preflight for this path; the runner must
    #: not build the validation model again.
    source_preflighted: bool = False
    evaluation_images: ResolvedTrainingImages | Exception | None = None
    training_images: ResolvedTrainingImages | None = None


def take_finetune_handoff(args: argparse.Namespace) -> "_FinetuneHandoff":
    """Take this invocation's private handoff and clear the slot."""
    supplied = vars(args).pop("finetune_handoff", None)
    return supplied if isinstance(supplied, _FinetuneHandoff) else _FinetuneHandoff()


def finetune_payload_for(
    handoff: "_FinetuneHandoff", path: Path | None
) -> tuple[Any, bool]:
    """The handed-over payload for *this* path, else a fresh load.

    Returns ``(payload, bound)``; ``bound`` is true only when the payload came
    from the path still requested, so the decisions derived from it may be
    reused. The same path may hold a newer checkpoint, so an unbound call reads
    the file again rather than serving a stale payload.
    """
    requested = "" if path is None else str(path)
    if handoff.source_checkpoint is not _UNLOADED and handoff.source_path == requested:
        return handoff.source_checkpoint, True
    if path is None:
        return None, False
    return load_checkpoint(Path(path)), False


@torch.no_grad()
def _compact_penalty_value(loss_fn: nn.Module) -> float:
    """Detached compact hinge for this batch; zero when the mode has no penalty."""
    penalty = getattr(loss_fn, "compact_penalty", None)
    if penalty is None:
        return 0.0
    return float(penalty().item())


def _has_compact_penalty(loss_fn: nn.Module) -> bool:
    """True only when the run's loss carries a weighted compact hinge."""
    return float(getattr(loss_fn, "compact_weight", 0.0)) > 0.0


def _compact_postfix(compact_value: float, has_compact: bool) -> dict[str, str]:
    """Progress-bar fragment: the extra term exists only in compact mode."""
    return {"compact": f"{compact_value:.4f}"} if has_compact else {}


def _loss_report_lines(
    *,
    epoch: int,
    total_epochs: int,
    mean_loss: float,
    mean_compact: float,
    has_compact: bool,
) -> list[str]:
    """Epoch loss lines: the total always, the split only when it exists."""
    lines = [
        f"[Finetune] Epoch {epoch}/{total_epochs} - Avg Loss: {mean_loss:.4f}"
    ]
    if has_compact:
        lines.append(
            f"[Finetune] Epoch {epoch} loss split: "
            f"main={mean_loss - mean_compact:.4f} compact={mean_compact:.4f}"
        )
    return lines


@torch.no_grad()
def _accumulate_loss_diagnostics(
    counts: dict[str, object],
    loss_fn: nn.Module,
    embeddings: torch.Tensor,
    labels: torch.Tensor,
) -> None:
    """Accumulate detached assignment and margin counts for one batch.

    A local winner is the closest center of the sample's own class; a global
    winner is the closest center of any class. The two counts are separate
    states, and the margin fraction compares the margin-adjusted target logit
    against the best rival logit rather than the ArcFace threshold branch.
    """
    centers = _prototype_centers(loss_fn)
    if centers is None:
        return
    num_classes, k, _ = centers.shape
    features = F.normalize(embeddings.detach(), dim=-1)
    cosine = (features @ centers.reshape(-1, centers.shape[-1]).T).reshape(
        features.shape[0], num_classes, k
    )
    rows = torch.arange(features.shape[0], device=features.device)
    global_winners = cosine.reshape(features.shape[0], -1).argmax(dim=1)
    local_winners = cosine[rows, labels].argmax(dim=1)
    # One host transfer for the whole batch; per-sample ``int(tensor)`` would
    # synchronize once per sample.
    for winner, local, label in torch.stack(
        (global_winners, local_winners, labels), dim=1
    ).tolist():
        counts["global"][winner // k][winner % k] += 1
        counts["local"][label][local] += 1
    if num_classes >= 2:
        logits = loss_fn.head(embeddings.detach(), labels)
        target = logits.gather(1, labels[:, None]).squeeze(1)
        one_hot = F.one_hot(labels, num_classes).bool()
        rival = logits.masked_fill(one_hot, float("-inf")).max(dim=1).values
        counts["margin_hits"] += int((target > rival).sum())
    counts["samples"] += int(features.shape[0])


@torch.no_grad()
def _compact_hinge_stats(loss_fn: nn.Module) -> tuple[float | None, float | None]:
    """Same-class center-pair hinge activation and mean weighted penalty."""
    centers = _prototype_centers(loss_fn)
    weight = float(getattr(loss_fn, "compact_weight", 0.0))
    cap = getattr(loss_fn, "cap", None)
    if centers is None or weight == 0.0 or cap is None or centers.shape[1] < 2:
        return (None, None)
    penalties: list[float] = []
    for i in range(centers.shape[1]):
        for j in range(i + 1, centers.shape[1]):
            distance = 1.0 - (centers[:, i] * centers[:, j]).sum(dim=-1)
            penalties.extend(F.relu(distance - float(cap)).tolist())
    if not penalties:
        return (None, None)
    fraction = sum(1 for value in penalties if value > 0.0) / len(penalties)
    return (fraction, weight * (sum(penalties) / len(penalties)))


def _center_direction_cosine(
    previous: torch.Tensor | None, current: torch.Tensor | None
) -> list[list[float]]:
    """Per-center cosine between two post-epoch normalized center snapshots."""
    if previous is None or current is None:
        return []
    cosine = (previous * current).sum(dim=-1).clamp(-1.0, 1.0)
    return [[float(value) for value in row] for row in cosine]


def _sha256_file(path: Path) -> str:
    """SHA-256 of a checkpoint's bytes, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_image_ref(ref: object, images_root: Path) -> str:
    """Canonical POSIX reference relative to ``input_images_dir``.

    Shared with pseudo-label discovery so both use one definition; see
    :func:`otuformer.utils.paths.canonical_image_ref`.
    """
    return canonical_image_ref(ref, images_root)


def _train_manifest_sha256(
    image_refs: object, label_names: object, images_root: Path
) -> str:
    """SHA-256 of the canonical ``[image_ref, label]`` training manifest.

    Duplicate rows are preserved and rows are sorted, so the hash covers which
    images and labels were listed rather than their CSV order.
    """
    rows = sorted(
        [_canonical_image_ref(ref, images_root), str(label)]
        for ref, label in zip(image_refs, label_names)
    )
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def _path_identity(resolved: Path) -> object:
    """Per-scan file identity; see :func:`otuformer.utils.paths.path_identity`."""
    return path_identity(resolved)


def _expert_path_identity(
    image_refs: object, images_root: Path
) -> tuple[bool, str | None]:
    """Expert-only path-identity check used for pseudo-source eligibility.

    Ordinary manifest validation runs first and keeps its hard failures; this
    check only answers whether the expert rows can seed one pseudo round. A
    duplicate resolved identity (alias) or a reference escaping the image root
    makes the checkpoint ineligible rather than failing ordinary training.

    References are resolved with the same rule :class:`MetricDataset` uses:
    direct path first, then the recursive relative/name index. Otherwise a CSV
    that names bare filenames for a species-subdirectory tree reads fine during
    training yet would be reported missing here.
    """
    from otuformer.training.dataset import (
        _build_recursive_index,
        _resolve_image_path,
        _supports_recursive_lookup,
    )

    root = Path(images_root).resolve()
    refs = [str(ref) for ref in image_refs]
    by_relative: dict[str, Path] = {}
    by_name: dict[str, list[Path]] = {}
    if any(
        _supports_recursive_lookup(ref) and not (root / Path(ref)).exists()
        for ref in refs
    ):
        by_relative, by_name = _build_recursive_index(root)
    seen: set[object] = set()
    for text in refs:
        try:
            target = _resolve_image_path(root, text, by_relative, by_name)
        except FileNotFoundError as exc:
            # Several files share the bare name, so no single identity exists.
            return False, f"ambiguous expert reference {text!r}: {exc}"
        try:
            resolved = target.resolve()
        except OSError as exc:
            return False, f"unresolvable expert reference {text!r}: {exc}"
        if resolved != root and root not in resolved.parents:
            return False, f"expert reference escapes the image root: {text!r}"
        try:
            identity = _path_identity(resolved)
        except OSError as exc:
            return False, f"missing expert image {text!r}: {exc}"
        if identity in seen:
            return False, f"duplicate expert path identity: {text!r}"
        seen.add(identity)
    return True, None


def _pseudo_source_status(
    *, loss: str, ssl_initialization_sha256: str | None, expert_reason: str | None
) -> tuple[bool, str | None]:
    """Decide whether a completed finetune#1 checkpoint may seed a pseudo round."""
    if loss not in ARCFACE_FAMILY_LOSSES:
        return False, f"loss {loss!r} is not ArcFace-family"
    if not ssl_initialization_sha256:
        return False, "missing SSL initialization file SHA-256"
    if expert_reason:
        return False, expert_reason
    return True, None


def _resolved_finetune_identity(
    *,
    optimizer_layout: str,
    finetune_lr: float,
    metric_head_lr: float | None,
    weight_decay: float,
    orientation_policy: str,
    batch_size: int,
    finetune_epochs: int,
    long_tail: str,
) -> dict[str, object]:
    """Resolved experiment-identity keys the existing config block lacks.

    The other identity keys (loss settings, dimensions, freeze ratio, seed,
    augmentation, image size) are already written by the caller; this returns
    only the additive ones so the checkpoint keeps a single identity record.
    """
    return {
        "finetune_lr": float(finetune_lr),
        "effective_metric_head_lr": float(
            finetune_lr if metric_head_lr is None else metric_head_lr
        ),
        "weight_decay": float(weight_decay),
        "orientation_policy": orientation_policy,
        "batch_size": int(batch_size),
        "finetune_epochs": int(finetune_epochs),
        "optimizer_name": "adamw",
        "optimizer_groups": optimizer_layout,
        "arcface_scale": 64.0,
        "arcface_margin": 0.5,
        "long_tail": long_tail,
    }


# The CB-DRW arithmetic itself lives in one named module so a downstream
# consumer can reuse the numbers without importing the finetune pipeline
# (design 2026-11-24 §3). Re-exported here for the existing callers.
from otuformer.training.class_weights import (  # noqa: E402
    CB_DRW_BETA,
    CB_DRW_MAX_CLASS_WEIGHT,
    CB_DRW_RAMP_FRACTION,
    CB_DRW_START_FRACTION,
    _cb_drw_class_weights,
    _cb_drw_r_bar,
    _drw_lambda,
    _effective_number_class_weights,
    _weighted_ce,
)


REQUIRED_PSEUDO_SOURCE_KEYS = (
    "model_name",
    "metric_embed_dim",
    "embedding_head",
    "loss",
    "subcenters",
    "compact_weight",
    "compact_cap",
    "supcon_temperature",
    "freeze_ratio",
    "finetune_lr",
    "effective_metric_head_lr",
    "weight_decay",
    "batch_size",
    "seed",
    "finetune_epochs",
    "image_size",
    "augmentation_profile",
    "augmentation_config",
    "orientation_policy",
    "long_tail",
    "optimizer_name",
    "optimizer_groups",
    "arcface_scale",
    "arcface_margin",
    "train_manifest_sha256",
    "ssl_initialization_checkpoint_sha256",
)


def _assert_pseudo_source_identity(
    source_cfg: dict, resolved: dict, *, ignore: frozenset[str] = frozenset()
) -> None:
    """Reject any resolved experiment difference from the finetune#1 source.

    Omitted options are inherited before this check, so a difference here is a
    genuine mismatch (or an explicit conflict), never a default. ``ignore``
    covers keys governed by another check (for example ``--max-epochs``,
    which legitimately grows on resume).
    """
    for key, value in resolved.items():
        if key in ignore:
            continue
        if key in source_cfg and source_cfg[key] != value:
            raise ValueError(
                "pseudo mode requires the finetune#2 experiment identity to "
                f"match finetune#1: {key} is {value!r}, source has "
                f"{source_cfg[key]!r}."
            )


def _rows_sha256(rows: list[dict]) -> str:
    """Canonical hash of ``[image, label]`` rows, independent of row order."""
    payload = json.dumps(
        sorted([[str(row["image"]), str(row["label"])] for row in rows]),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _expert_rows_from_csv(path: Path) -> list[dict]:
    from otuformer.utils.io import read_csv

    frame = read_csv(path, dtype={"image": str})
    return [
        {"image": str(row["image"]), "label": str(row["label"]), "source": "expert"}
        for _index, row in frame.iterrows()
    ]


def _class_row_counts(
    rows: list[dict] | None, class_to_idx: dict, source: str
) -> dict[str, int]:
    """Per-class training-row counts for one row source (record-keeping only)."""
    counts = {str(label): 0 for label in class_to_idx}
    for row in rows or []:
        if row.get("source") != source:
            continue
        label = str(row.get("label"))
        if label in counts:
            counts[label] += 1
    return counts


def _warn_pseudo_resume_drift(
    cfg: dict[str, Any], args: Any, out_dir: Path
) -> None:
    """Warning-only finetune#2 resume checks (design section 7).

    None of these block: the checkpointed accepted rows are authoritative. A
    moved root, a changed non-accepted candidate pool, or a missing/edited
    ``pseudo_labels.csv`` only warns and logs the current state.
    """
    recorded_root = cfg.get("input_images_dir")
    current_root = str(Path(args.input_images_dir).resolve())
    if recorded_root and str(recorded_root) != current_root:
        print(
            "[Warning] Resuming finetune#2 with a different image root: "
            f"recorded {recorded_root}, current {current_root}."
        )

    from otuformer.embedding.pseudo_label import discover_candidates

    try:
        expert_rows = _expert_rows_from_csv(Path(args.train_data))
        _candidates, _rejections, discovery = discover_candidates(
            expert_rows, Path(args.input_images_dir)
        )
    except Exception as exc:  # noqa: BLE001 - warning only, never blocking
        print(f"[Warning] Cannot rescan the pseudo candidate pool: {exc}")
    else:
        recorded_pool = cfg.get("pseudo_candidate_pool_sha256")
        current_pool = discovery.get("candidate_pool_sha256")
        if recorded_pool and current_pool and recorded_pool != current_pool:
            print(
                "[Warning] Pseudo candidate pool changed since finetune#2 was "
                "checkpointed; checkpointed accepted rows still apply."
            )

    labels_path = Path(out_dir) / "pseudo_labels.csv"
    if not labels_path.is_file():
        print(
            "[Warning] pseudo_labels.csv is missing; checkpointed accepted rows "
            "remain authoritative."
        )
        return
    current_hash = _sha256_file(labels_path)
    recorded_csv = cfg.get("pseudo_labels_sha256")
    if recorded_csv and recorded_csv != current_hash:
        print(
            "[Warning] pseudo_labels.csv changed since checkpointing; current "
            f"sha256 {current_hash[:12]}."
        )
    else:
        print(f"[Info] pseudo_labels.csv sha256 {current_hash[:12]}")


def _write_pseudo_outputs(out_dir: Path, diagnostics: list[dict], summary: dict) -> None:
    import pandas as pd

    from otuformer.utils.io import write_json

    logs_dir = Path(out_dir) / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(diagnostics).to_csv(
        Path(out_dir) / "pseudo_labels.csv", index=False
    )
    write_json(summary, Path(out_dir) / "pseudo_summary.json")


def _assert_pseudo_paths(out_dir: Path, image_root: Path, inputs: list[Path]) -> None:
    """Reject output/root overlap and any file-valued input inside ``out_dir``."""
    out = Path(out_dir).resolve()
    root = Path(image_root).resolve()
    if out == root or out in root.parents or root in out.parents:
        raise ValueError(
            "pseudo out_dir must not overlap the biological image root: "
            f"out_dir={out} root={root}"
        )
    for path in inputs:
        resolved = Path(path).resolve()
        if resolved == out or out in resolved.parents:
            raise ValueError(f"input file is inside out_dir: {path}")


def _resolve_pseudo_ssl_path(cfg: dict, checkpoint: Path | None) -> Path:
    """Locate the recorded SSL initialization, verifying its file SHA-256."""
    recorded_sha = cfg.get("ssl_initialization_checkpoint_sha256")
    if not recorded_sha:
        raise ValueError("pseudo source records no SSL initialization file SHA-256")
    if checkpoint is not None:
        if not Path(checkpoint).is_file():
            raise ValueError(f"relocated SSL checkpoint not found: {checkpoint}")
        if _sha256_file(checkpoint) != recorded_sha:
            raise ValueError("relocated SSL checkpoint file SHA-256 does not match")
        return Path(checkpoint)
    recorded = cfg.get("ssl_initialization_checkpoint_path")
    if not recorded:
        raise ValueError(
            "pseudo source records no SSL checkpoint path; pass --checkpoint to locate it"
        )
    path = Path(recorded)
    if not path.is_file():
        raise ValueError(f"recorded SSL checkpoint is missing: {path}; pass --checkpoint")
    if _sha256_file(path) != recorded_sha:
        raise ValueError("recorded SSL checkpoint file SHA-256 does not match")
    return path


def resolve_pseudo_ssl_source(
    ssl_checkpoint: dict[str, Any], source_config: dict[str, Any]
) -> tuple[str, str] | None:
    """Validate the original SSL identity for a NEW pseudo round.

    The original payload's actual ``model_state_dict`` decides its identity.
    Fine-tune#1 may record a pair, but it is provenance only: it must match the
    original and be SHA-anchored. An unknown original identity with no recorded
    pair stays valid legacy behaviour; a recorded pair that cannot be verified
    is rejected instead of being inherited.
    """
    from otuformer.utils.checkpoint import (
        resolve_checkpoint_ssl_identity,
        resolve_checkpoint_ssl_source,
    )

    state = ssl_checkpoint.get("model_state_dict")
    original = None
    if isinstance(state, dict) and state:
        original = resolve_checkpoint_ssl_identity(ssl_checkpoint, state)
    recorded = resolve_checkpoint_ssl_source({"config": source_config})
    if recorded is None:
        return original
    if original is None:
        raise ValueError(
            "the pseudo source records an SSL source pair, but the original SSL "
            "checkpoint's identity is unknown; a SHA-256 alone cannot verify it."
        )
    if recorded != original:
        raise ValueError(
            f"the pseudo source records SSL source identity {recorded}, which "
            f"contradicts the original SSL checkpoint identity {original}."
        )
    return original


def pseudo_cli_identity(
    *,
    ssl_checkpoint: dict,
    source_cfg: dict,
    resolved_loss: dict,
    model_name: str,
    metric_embed_dim: int | None,
    finetune_epochs: int,
    finetune_lr: float,
    metric_head_lr: float | None,
    weight_decay: float,
    freeze_ratio: float,
    trainable_blocks: int | None = None,
    augmentation: str | None,
    orientation_policy: str | None,
    batch_size: int,
    seed: int,
    long_tail: str,
    source_class_labels: list[str] | None = None,
) -> dict:
    """Resolve the finetune#2 experiment identity from CLI inputs alone.

    Used by the CLI preflight so an identity conflict is reported before any
    output directory is created or cleared; ``run_finetune`` re-checks the same
    keys against its fully resolved values as a backstop.
    """
    profile = _select_augmentation_profile(augmentation, None, stage="finetune")
    policy = _select_orientation_policy(
        orientation_policy, ssl_checkpoint, stage="finetune", resume=False
    )
    image_size = resolve_training_image_size(ssl_checkpoint)
    ssl_cfg = ssl_checkpoint.get("config") or {}
    out_dim = metric_embed_dim
    if out_dim is None:
        out_dim = ssl_cfg.get("metric_embed_dim") or ssl_cfg.get("out_dim") or 256
    # The patch set of the initialized backbone is part of the experiment
    # identity: the same model name can train on different token sets (zero
    # versus four registers, or a CLS-free backbone).
    _register_mode, register_tokens = _finetune_register_plan(
        ssl_checkpoint, model_name, image_size, int(out_dim)
    )
    return {
        "model_name": model_name,
        "metric_embed_dim": int(out_dim),
        "embedding_head": _select_finetune_embedding_head(ssl_checkpoint),
        "loss": str(resolved_loss["loss"]),
        "subcenters": resolved_loss["subcenters"],
        "compact_weight": resolved_loss["compact_weight"],
        "compact_cap": resolved_loss["compact_cap"],
        "supcon_temperature": resolved_loss["supcon_temperature"],
        "freeze_ratio": float(freeze_ratio),
        "trainable_blocks": None if trainable_blocks is None else int(trainable_blocks),
        "finetune_lr": float(finetune_lr),
        "effective_metric_head_lr": float(
            finetune_lr if metric_head_lr is None else metric_head_lr
        ),
        "weight_decay": float(weight_decay),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "finetune_epochs": int(finetune_epochs),
        "image_size": int(image_size),
        "augmentation_profile": profile,
        "augmentation_config": build_finetune_augmentation_config(
            profile, image_size, orientation_policy=policy
        ),
        "orientation_policy": policy,
        "long_tail": long_tail,
        "class_labels": [
            str(label)
            for label in (
                source_class_labels
                if source_class_labels is not None
                else source_cfg.get("class_labels", [])
            )
        ],
        "optimizer_name": "adamw",
        "optimizer_groups": _finetune_optimizer_layout(
            ssl_checkpoint, False, str(resolved_loss["loss"])
        ),
        "arcface_scale": 64.0,
        "arcface_margin": 0.5,
        "register_tokens": int(register_tokens),
    }


def _load_pseudo_source(path: Path) -> dict[str, Any]:
    """Load a pseudo-source checkpoint as one lightweight error type."""
    from otuformer.embedding.pseudo_label import PseudoLabelError

    try:
        return load_checkpoint(Path(path))
    except PseudoLabelError:
        raise
    except Exception as exc:  # noqa: BLE001 - surfaced as one lightweight error
        raise PseudoLabelError(
            f"cannot read pseudo source checkpoint: {exc}"
        ) from exc


def prepare_pseudo_round(
    *,
    pseudo_label_from: Path,
    train_data: Path,
    input_images_dir: Path,
    out_dir: Path,
    similarity_floor: float,
    min_gap: float,
    neighbors: int,
    long_tail: str,
    loss: str | None,
    checkpoint: Path | None,
    device: str,
    batch_size: int,
    num_workers: int,
    cap_multiplier: int | None = None,
    absolute_cap: int | None = None,
    visualize_data: Path | None = None,
    progress=None,
) -> dict:
    """Validate the pseudo source, generate one round in memory, and return it.

    Runs entirely before ``prepare_output_dir``: an empty or invalid round
    leaves no output directory or file behind.
    """
    from otuformer.embedding.pseudo_label import (
        ABSOLUTE_CAP,
        CAP_MULTIPLIER,
        PseudoLabelError,
        generate_pseudo_rows,
    )
    from otuformer.utils.io import read_csv

    if cap_multiplier is None:
        cap_multiplier = CAP_MULTIPLIER
    if absolute_cap is None:
        absolute_cap = ABSOLUTE_CAP

    source = _load_pseudo_source(pseudo_label_from)
    cfg = source.get("config") or {}
    if int(cfg.get("pseudo_round", 0)) != 0:
        raise ValueError("--pseudo-label-from cannot be a finetune#2 checkpoint")
    if not cfg.get("pseudo_source_eligible"):
        raise ValueError(
            "pseudo source is ineligible: "
            f"{cfg.get('pseudo_source_ineligible_reason') or 'unknown reason'}"
        )
    missing = [key for key in REQUIRED_PSEUDO_SOURCE_KEYS if key not in cfg]
    if missing:
        raise ValueError(
            "pseudo source checkpoint is missing required provenance/resolved "
            f"settings: {', '.join(sorted(missing))}"
        )
    if str(cfg.get("loss")) not in ARCFACE_FAMILY_LOSSES:
        raise ValueError("pseudo feedback supports only ArcFace-family losses")
    if loss is not None and str(cfg.get("loss")) != loss:
        raise ValueError(
            f"--loss must match the pseudo source ({cfg.get('loss')!r})"
        )
    if cfg.get("long_tail") != long_tail:
        raise ValueError(
            f"--long-tail must match the pseudo source ({cfg.get('long_tail')!r})"
        )

    frame = read_csv(train_data, dtype={"image": str})
    expert_rows = [
        {"image": str(row["image"]), "label": str(row["label"])}
        for _index, row in frame.iterrows()
    ]
    expert_hash = _train_manifest_sha256(
        [row["image"] for row in expert_rows],
        [row["label"] for row in expert_rows],
        Path(input_images_dir),
    )
    if cfg.get("train_manifest_sha256") != expert_hash:
        raise ValueError(
            "--train-data does not match the pseudo source expert manifest"
        )

    # ``class_order`` is the actual classifier row order of the source run;
    # ``class_labels`` is the historical sorted-string metadata and can differ
    # for numeric labels. A missing table is rejected, never guessed, and these
    # checks run before the expensive candidate generation.
    class_labels = [str(label) for label in (source.get("class_order") or [])]
    if not class_labels:
        raise ValueError("pseudo source checkpoint has no recorded class order")
    recorded_labels = [str(label) for label in (source.get("class_labels") or [])]
    if not recorded_labels:
        raise ValueError("pseudo source checkpoint has no recorded class labels")
    if set(recorded_labels) != set(class_labels):
        raise ValueError(
            "pseudo source class order and historical class labels disagree"
        )
    if set(class_labels) != {row["label"] for row in expert_rows}:
        raise ValueError(
            "expert CSV labels do not match the pseudo source class table"
        )
    planned_epochs = int(cfg.get("finetune_epochs") or 0)
    completed_epochs = int(source.get("epoch", -1)) + 1
    if planned_epochs and completed_epochs < planned_epochs:
        raise ValueError(
            "pseudo source run is incomplete: "
            f"epoch {completed_epochs} of {planned_epochs}"
        )

    ssl_path = _resolve_pseudo_ssl_path(cfg, checkpoint)
    protected = [Path(pseudo_label_from), ssl_path, Path(train_data)]
    if visualize_data is not None:
        protected.append(Path(visualize_data))
    if checkpoint is not None:
        protected.append(Path(checkpoint))
    _assert_pseudo_paths(Path(out_dir), Path(input_images_dir), protected)

    accepted, diagnostics, summary = generate_pseudo_rows(
        expert_rows=expert_rows,
        image_root=Path(input_images_dir),
        pseudo_checkpoint=Path(pseudo_label_from),
        similarity_floor=similarity_floor,
        min_gap=min_gap,
        neighbors=neighbors,
        cap_multiplier=cap_multiplier,
        absolute_cap=absolute_cap,
        model_name=str(cfg.get("model_name") or "vit_tiny_patch16_224"),
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        progress=progress,
    )
    if not accepted:
        raise PseudoLabelError(
            "no candidate accepted; candidate count: "
            + str(summary.get("candidate_count"))
            + "; accepted count: "
            + str(summary.get("accepted_count"))
            + "; acceptance rate: "
            + json.dumps(summary.get("acceptance_rate"))
            + "; rejection counts: "
            + json.dumps(summary.get("rejection_reason_counts", {}), sort_keys=True)
            + "; score quantiles: "
            + json.dumps(summary.get("score_quantiles", {}), sort_keys=True)
            + "; counterfactual pass counts: "
            + json.dumps(
                summary.get("counterfactual_pass_counts", {}), sort_keys=True
            )
            + "; seed-count bins: "
            + json.dumps(summary.get("seed_count_bins", {}), sort_keys=True)
        )

    rows = [
        {"image": row["image"], "label": row["label"], "source": "expert"}
        for row in expert_rows
    ] + [
        {"image": row["image"], "label": row["label"], "source": "known-pseudo"}
        for row in accepted
    ]
    return {
        "rows": rows,
        "accepted": accepted,
        "diagnostics": diagnostics,
        "summary": summary,
        "class_labels": class_labels,
        "source_class_labels": class_labels,
        "ssl_checkpoint": str(ssl_path),
        "source_checkpoint": str(pseudo_label_from),
        "source_config": cfg,
    }


def _classify_finetune_source(checkpoint: dict[str, Any]) -> str:
    """Classify a finetune source per the v0.8.0 checkpoint decision table.

    Loss metadata and embedding-head metadata are independent: ``config.loss``
    selects the loss, ``config.embedding_head`` selects the head, and a
    present-but-empty ``loss_state_dict`` is never the same as an absent one.
    An SSL source additionally needs real encoder weights, so a checkpoint with
    neither loss metadata nor a non-empty ``model_state_dict`` is rejected
    instead of being mistaken for SSL initialization.
    Returns ``ssl``, ``v080``, ``legacy_arcface`` or ``head_only``; ambiguous
    or ref-script sources raise, because guessing a head or a loss from them is
    exactly what the v0.8.0 contract forbids.
    """
    from otuformer.utils.checkpoint import is_final_cls_payload

    if is_final_cls_payload(checkpoint):
        raise ValueError(
            "the final-CLS encoder product cannot initialize or resume a "
            "fine-tune run; it carries no SSL/metric training state"
        )
    if (
        "loss_func" in checkpoint
        or "model" in checkpoint
        or ("args" in checkpoint and "config" not in checkpoint)
    ):
        raise ValueError(
            "Unsupported legacy fine-tune checkpoint format: expected "
            "'model_state_dict' and 'loss_state_dict'. Ref-script checkpoints "
            "('model'/'loss_func', or 'args' without 'config') can be read by "
            "extract/export/cam but not resumed by finetune."
        )
    config = checkpoint.get("config") or {}
    if not _has_encoder_weights(checkpoint.get("model_state_dict")):
        raise ValueError(
            "Cannot use this checkpoint for finetune: it has no valid encoder "
            "weights in 'model_state_dict', so the encoder could only be "
            "re-initialized. Refusing an empty or unrecognized state dict."
        )
    declared_head = config.get("embedding_head")
    state = checkpoint.get("loss_state_dict", _MISSING)
    classifier = isinstance(state, dict) and "head.weight" in state
    if "loss" in config:
        if not declared_head:
            raise ValueError(
                "Malformed v0.8.0 fine-tune checkpoint: config.loss without "
                "config.embedding_head."
            )
        _validate_v080_loss_state(config, state)
        return "v080"
    if classifier:
        return "legacy_arcface"
    if declared_head:
        if state is not _MISSING:
            raise ValueError(
                "Ambiguous fine-tune checkpoint: it declares an embedding head "
                "but has a present loss_state_dict without a classifier, so it "
                "is neither a head-only initialization nor a fine-tune "
                "checkpoint."
            )
        # A declared head and no loss state at all: usable for a new run, but
        # there is nothing for --resume to restore.
        return "head_only"
    if state is _MISSING and "class_labels" not in checkpoint:
        return "ssl"
    raise ValueError(
        "Ambiguous fine-tune checkpoint: it declares neither an embedding head "
        "nor a classifier state, so the loss and head cannot be recovered; "
        "refusing to guess."
    )


def _validate_v080_loss_state(config: dict[str, Any], state: object) -> None:
    """Reject a v0.8.0 loss state that does not match its recorded mode.

    The recorded K and embedding width must agree with the classifier tensor,
    so a corrupt resume is rejected before any output directory is created.
    """
    loss = str(config["loss"])
    if loss not in LOSS_REGISTRY:
        raise ValueError(f"Malformed v0.8.0 checkpoint: unknown loss '{loss}'.")
    if loss == "supcon":
        if state != {}:
            raise ValueError(
                "Malformed v0.8.0 checkpoint: loss 'supcon' has no classifier "
                "and requires an empty loss_state_dict."
            )
        return
    weight = state.get("head.weight") if isinstance(state, dict) else None
    expected_ndim = 2 if loss == "arcface" else 3
    if not isinstance(weight, torch.Tensor) or weight.ndim != expected_ndim:
        raise ValueError(
            f"Malformed v0.8.0 checkpoint: loss '{loss}' requires a "
            f"{expected_ndim}-D loss_state_dict['head.weight']."
        )
    expected_k = config.get("subcenters")
    if expected_k is None and loss == "subcenter-arcface-compact":
        # Compact checkpoints written before K was recorded defaulted to 2.
        expected_k = 2
    if expected_ndim == 3 and expected_k is not None and int(weight.shape[1]) != int(
        expected_k
    ):
        raise ValueError(
            f"Malformed v0.8.0 checkpoint: loss '{loss}' records K={expected_k} "
            f"but head.weight has {int(weight.shape[1])} centers."
        )
    recorded_embed = config.get("metric_embed_dim") or config.get("out_dim")
    if recorded_embed is not None and int(weight.shape[-1]) != int(recorded_embed):
        raise ValueError(
            f"Malformed v0.8.0 checkpoint: recorded embedding dimension "
            f"{recorded_embed} but head.weight is {int(weight.shape[-1])}-wide."
        )


def _select_finetune_embedding_head(checkpoint: dict[str, Any]) -> str:
    kind = _classify_finetune_source(checkpoint)
    declared_head = (checkpoint.get("config") or {}).get("embedding_head")
    if declared_head:
        return declared_head
    if kind == "ssl":
        # SSL initialization installs a fresh fine-tune head.
        return ARCFACE_EMBEDDING_HEAD
    state_dict = checkpoint.get("model_state_dict") or {}
    if not any(key in state_dict for key in _PROJECTOR_FIRST_LINEAR_KEYS):
        raise ValueError(
            "Cannot determine the embedding head: the checkpoint has no "
            "config.embedding_head and no projector weights to infer it from."
        )
    return resolve_checkpoint_embedding_head(checkpoint, state_dict)


def _validate_finetune_embedding_dim(cfg: dict[str, Any], out_dim: int) -> None:
    """Reject a resume that changes the fine-tune embedding width.

    The saved classifier and optimizer state are shaped for the recorded
    dimension, so resizing is only valid for a new ``--checkpoint`` run.
    """
    saved = cfg.get("metric_embed_dim") or cfg.get("out_dim")
    if saved is None or int(saved) == int(out_dim):
        return
    raise ValueError(
        f"Cannot resume: checkpoint embedding dimension is {saved} but "
        f"--metric-embed-dim is {out_dim}; resize only when starting a new "
        "--checkpoint run."
    )


def _validate_finetune_freeze_ratio(checkpoint: dict[str, Any], freeze_ratio: float) -> None:
    """Reject a resume whose ``--freeze-ratio`` differs from the saved run.

    The optimizer only holds ``requires_grad`` backbone parameters, so a
    different freeze ratio changes a group's parameter count and
    ``optimizer.load_state_dict`` would fail with an opaque message.
    """
    saved = (checkpoint.get("config") or {}).get("freeze_ratio")
    if saved is None:
        return
    if not math.isclose(float(saved), float(freeze_ratio), rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"Cannot resume: checkpoint was trained with freeze_ratio={saved} "
            f"but --freeze-ratio is {freeze_ratio}; pass --freeze-ratio {saved}."
        )


def resolve_backbone_block_count(checkpoint: dict[str, Any], model_name: str) -> int:
    """Transformer-block count of the resolved backbone, for preflight checks.

    The depth depends only on the backbone, so a throwaway ``pretrained=False``
    probe answers it; the CLI uses this before ``--overwrite`` can clear output.
    """
    from otuformer.utils.checkpoint import preserved_rng

    cfg = checkpoint.get("config") or {}
    resolved = str(cfg.get("model_name") or model_name)
    image_size = resolve_training_image_size(checkpoint)
    with preserved_rng():
        probe = OTUFormerEncoder(
            model_name=resolved,
            out_dim=16,
            return_patch_tokens=True,
            img_size=int(image_size),
            pretrained=False,
        )
    blocks = getattr(probe.backbone, "blocks", None)
    return 0 if blocks is None else len(blocks)


def _validate_finetune_block_freeze(
    checkpoint: dict[str, Any],
    *,
    freeze_ratio: float,
    trainable_blocks: int | None,
) -> None:
    """Reject a resume whose trainable parameter set would change.

    A checkpoint that recorded ``trainable_blocks`` is reproduced exactly and
    rejects every other selection. A legacy checkpoint that recorded only
    ``freeze_ratio`` keeps its ratio semantics and cannot be resumed through the
    integer option, because that would silently reinterpret the saved run.
    """
    cfg = checkpoint.get("config") or {}
    saved_blocks = cfg.get("trainable_blocks")
    saved_ratio = cfg.get("freeze_ratio")
    if saved_blocks is not None:
        if trainable_blocks is None:
            raise ValueError(
                "Cannot resume: checkpoint was trained with "
                f"trainable_blocks={saved_blocks} but --trainable-blocks was not "
                f"given; pass --trainable-blocks {saved_blocks}."
            )
        if int(saved_blocks) != int(trainable_blocks):
            raise ValueError(
                "Cannot resume: checkpoint was trained with "
                f"trainable_blocks={saved_blocks} but --trainable-blocks is "
                f"{trainable_blocks}."
            )
        return
    if trainable_blocks is not None:
        raise ValueError(
            "Cannot resume: this checkpoint records only "
            f"freeze_ratio={saved_ratio}, so its trainable set must be reproduced "
            f"with --freeze-ratio {saved_ratio}; --trainable-blocks needs a new run."
        )
    _validate_finetune_freeze_ratio(checkpoint, freeze_ratio)


_OPTIMIZER_LAYOUT_GROUPS = {
    "legacy_single": 1,
    "legacy_split": 2,
    "v080_supcon": 2,
    "v080_prototype": 3,
    "readout_supcon": 3,
    "readout_prototype": 4,
}


#: Finetune LR modes. A resume without recorded state is historical constant.
FINETUNE_LR_SCHEDULES = ("constant", "warmup-cosine")


def _stored_group_descriptor(group: Any) -> dict[str, Any]:
    """Project one stored LR group onto its optimizer-ordered descriptor."""
    if not isinstance(group, dict):
        raise ValueError("each saved LR group must be a mapping")
    missing = [key for key in ("name", "parameter_names", "base_lr") if key not in group]
    if missing:
        raise ValueError("saved LR group is missing " + ", ".join(missing))
    return {
        "name": group["name"],
        "parameter_names": list(group["parameter_names"]),
        "base_lr": group["base_lr"],
    }


def resolve_finetune_lr_controls(
    *,
    schedule: str | None,
    warmup_epochs: float | int | None,
    schedule_explicit: bool,
    warmup_explicit: bool,
    saved_state: Any,
    resuming: bool,
) -> tuple[str, float]:
    """Resolve the effective finetune LR mode and warmup before any output.

    Only an explicitly supplied option may conflict with the recorded policy;
    the CLI default string is not a request. ``saved_state`` is the persisted
    ``config.lr_schedule_state`` of a resumed run (``None`` when absent).
    """
    requested = "constant" if schedule is None else str(schedule)
    if requested not in FINETUNE_LR_SCHEDULES:
        raise ValueError(
            f"unknown --lr-schedule {schedule!r}; expected "
            f"{', '.join(FINETUNE_LR_SCHEDULES)}"
        )
    saved_schedule: str | None = None
    saved_warmup: float | None = None
    if saved_state is not None:
        from otuformer.training.lr_ledger import validate_group_lr_state

        if not isinstance(saved_state, dict):
            raise ValueError("config.lr_schedule_state must be a mapping")
        stored_groups = saved_state.get("groups")
        if isinstance(stored_groups, (str, bytes)) or not stored_groups:
            raise ValueError("config.lr_schedule_state must hold ordered groups")
        descriptors = [_stored_group_descriptor(group) for group in stored_groups]
        validate_group_lr_state(saved_state, descriptors)
        schedules = {str(group["ledger"]["schedule"]) for group in stored_groups}
        if len(schedules) != 1:
            raise ValueError("saved LR groups disagree on their schedule")
        saved_schedule = schedules.pop()
        if saved_schedule not in FINETUNE_LR_SCHEDULES:
            raise ValueError(f"unknown saved lr_schedule {saved_schedule!r}")
        saved_warmup = float(
            stored_groups[0]["ledger"]["segments"][0]["warmup_epochs"]
        )
        if schedule_explicit and requested != saved_schedule:
            raise ValueError(
                f"a resumed fine-tune keeps its saved --lr-schedule "
                f"{saved_schedule!r}; got {requested!r}. Start a new run to "
                "change the schedule."
            )
    elif resuming:
        # Historical finetune runs had a constant LR and no ledger; switching
        # that trajectory mid-run is not a resume.
        saved_schedule = "constant"
        saved_warmup = 0.0
        if schedule_explicit and requested != saved_schedule:
            raise ValueError(
                "a resumed legacy fine-tune keeps its historical constant "
                f"learning rate; got --lr-schedule {requested!r}. Start a new "
                "run to change the schedule."
            )
    from otuformer.training.lr_ledger import (
        resolve_new_run_warmup,
        validate_warmup_epochs,
    )

    requested_warmup = validate_warmup_epochs(warmup_epochs)
    if saved_schedule is not None:
        effective = saved_schedule
        if effective == "constant":
            if warmup_explicit and requested_warmup not in (None, 0.0):
                raise ValueError(
                    "--warmup-epochs cannot be combined with --lr-schedule "
                    "constant; constant mode has no warmup phase."
                )
            warmup = 0.0
        else:
            if warmup_explicit:
                if requested_warmup is None:
                    raise ValueError(
                        "--warmup-epochs must be a finite non-negative number"
                    )
                if saved_warmup is not None and not math.isclose(
                    requested_warmup, saved_warmup, rel_tol=1e-9, abs_tol=1e-12
                ):
                    raise ValueError(
                        f"a resumed fine-tune keeps its saved warmup "
                        f"{saved_warmup!r} epoch(s); got --warmup-epochs "
                        f"{requested_warmup!r}."
                    )
            warmup = 0.0 if saved_warmup is None else saved_warmup
    else:
        effective = requested
        warmup = resolve_new_run_warmup(
            effective, warmup_epochs, explicit=warmup_explicit
        )
    return effective, warmup


def _finetune_parameter_names(model: nn.Module, loss_fn: nn.Module, readout: nn.Module | None = None) -> dict[int, str]:
    """Canonical ``encoder.*``/``loss.*`` names for every optimizer parameter."""
    names: dict[int, str] = {}
    for name, parameter in model.named_parameters():
        names[id(parameter)] = f"encoder.{name}"
    for name, parameter in loss_fn.named_parameters():
        names[id(parameter)] = f"loss.{name}"
    if readout is not None:
        for name, parameter in readout.named_parameters():
            names[id(parameter)] = f"readout.{name}"
    return names


def finetune_lr_descriptors(
    optimizer: torch.optim.Optimizer, model: nn.Module, loss_fn: nn.Module,
    readout: nn.Module | None = None,
) -> list[dict[str, Any]]:
    """Ordered group descriptors with the constructed optimizer's base LRs."""
    names = _finetune_parameter_names(model, loss_fn, readout)
    descriptors: list[dict[str, Any]] = []
    for index, group in enumerate(optimizer.param_groups):
        parameter_names = []
        for parameter in group["params"]:
            name = names.get(id(parameter))
            if name is None:
                raise ValueError(
                    f"optimizer group {index} holds a parameter outside the "
                    "model and loss"
                )
            parameter_names.append(name)
        descriptors.append(
            {
                "name": f"group_{index}",
                "parameter_names": parameter_names,
                "base_lr": float(group["lr"]),
            }
        )
    return descriptors


def saved_finetune_lr_descriptors(
    state: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    model: nn.Module,
    loss_fn: nn.Module,
    readout: nn.Module | None = None,
) -> list[dict[str, Any]]:
    """Prove the saved group layout still names this optimizer, in order."""
    names = _finetune_parameter_names(model, loss_fn, readout)
    stored_groups = state.get("groups") or []
    if len(stored_groups) != len(optimizer.param_groups):
        raise ValueError(
            f"resume requires the recorded {len(stored_groups)} optimizer "
            f"group(s), the resolved layout has {len(optimizer.param_groups)}"
        )
    descriptors: list[dict[str, Any]] = []
    for index, (stored, group) in enumerate(zip(stored_groups, optimizer.param_groups)):
        actual = [names.get(id(parameter)) for parameter in group["params"]]
        if actual != list(stored["parameter_names"]):
            raise ValueError(
                f"resume requires optimizer group {index} to keep its recorded "
                "parameter order; the resolved trainable set differs"
            )
        descriptors.append(_stored_group_descriptor(stored))
    return descriptors


FINETUNE_LR_GROUP_NAMES = {
    "legacy_single": ("lr",),
    "legacy_split": ("backbone_lr", "head_lr"),
    "v080_supcon": ("backbone_lr", "projector_lr"),
    "v080_prototype": ("backbone_lr", "projector_lr", "prototype_lr"),
    "readout_supcon": ("backbone_lr", "projector_lr", "readout_lr"),
    "readout_prototype": ("backbone_lr", "projector_lr", "prototype_lr", "readout_lr"),
}


def validate_finetune_resume_progress(checkpoint: dict[str, Any], target_epochs: int) -> None:
    """Reject malformed present progress; absent legacy cursors remain supported."""
    for name in ("epoch", "iteration"):
        if name in checkpoint and (type(checkpoint[name]) is not int or checkpoint[name] < 0):
            raise ValueError(f"Cannot resume: {name} must be a non-negative integer.")
    completed_epochs = checkpoint.get("epoch", -1) + 1
    if target_epochs <= completed_epochs:
        raise ValueError("--max-epochs must exceed the completed checkpoint epoch.")
    state = (checkpoint.get("config") or {}).get("lr_schedule_state")
    if state is not None:
        resolve_finetune_lr_controls(schedule=None, warmup_epochs=None, saved_state=state,
                                     schedule_explicit=False, warmup_explicit=False, resuming=True)
        # Accepted updates can trail attempted iterations; equality is not required.
        if "iteration" in checkpoint and state["completed_updates"] > checkpoint["iteration"]:
            raise ValueError("Cannot resume: LR completed_updates cannot exceed iteration.")


def preflight_finetune_reports(out_dir: Path, checkpoint: dict[str, Any]) -> None:
    """Validate existing reports without creating directories or migrating CSVs."""
    from .reporting import EnhancedMetricsLogger, InstantMetricsLogger

    _validate_finetune_resume_source(checkpoint)
    cfg = checkpoint.get("config") or {}
    layout = _finetune_optimizer_layout(checkpoint, True, str(cfg.get("loss", "arcface")))
    logs = Path(out_dir) / "logs"
    InstantMetricsLogger(logs / "instant_metrics.finetune.csv", mode="finetune", validate_only=True)
    EnhancedMetricsLogger(logs / "metrics.finetune.csv", mode="finetune",
                          lr_group_names=FINETUNE_LR_GROUP_NAMES[layout], validate_only=True)
    LossDiagnosticsLogger(logs / "loss_diagnostics.finetune.csv", validate_only=True)


def _finetune_optimizer_layout(
    checkpoint: dict[str, Any] | None,
    resume: bool,
    loss: str,
    readout: bool = False,
) -> str:
    """Decide which optimizer layout this run must build and load into.

    Group count alone cannot separate a v0.8.0 two-group SupCon checkpoint from
    a legacy two-group ArcFace one. The recorded ``config.optimizer_groups`` is
    the authority when present (a legacy resume keeps its historical layout
    through later resumes); otherwise the recorded ``config.loss`` policy
    decides, and an unmarked unexpected group count is rejected rather than
    guessed.
    """
    if not resume:
        if readout:
            return "readout_supcon" if loss == "supcon" else "readout_prototype"
        return "v080_supcon" if loss == "supcon" else "v080_prototype"
    config = (checkpoint or {}).get("config") or {}
    groups = len(((checkpoint or {}).get("optimizer") or {}).get("param_groups") or [])
    recorded = config.get("optimizer_groups")
    if recorded is not None:
        if recorded not in _OPTIMIZER_LAYOUT_GROUPS:
            raise ValueError(
                f"Cannot resume: unknown recorded optimizer layout '{recorded}'."
            )
        expected = _OPTIMIZER_LAYOUT_GROUPS[recorded]
        if groups != expected:
            raise ValueError(
                f"Cannot resume: recorded optimizer layout '{recorded}' expects "
                f"{expected} optimizer parameter groups but the checkpoint has "
                f"{groups}."
            )
        return recorded
    saved_loss = config.get("loss")
    if saved_loss is not None:
        layout = "v080_supcon" if saved_loss == "supcon" else "v080_prototype"
        expected = _OPTIMIZER_LAYOUT_GROUPS[layout]
        if groups != expected:
            raise ValueError(
                f"Cannot resume: recorded loss '{saved_loss}' expects {expected} "
                f"optimizer parameter groups but the checkpoint has {groups}."
            )
        return layout
    if groups == 1:
        return "legacy_single"
    if groups == 2:
        return "legacy_split"
    raise ValueError(
        f"Cannot resume: unexpected optimizer parameter-group count {groups}."
    )


def _validate_finetune_resume_source(
    checkpoint: dict[str, Any], loss: str | None = None
) -> None:
    """Reject a resume whose source cannot restore a fine-tune run.

    The CLI preflight passes the resolved loss so the optimizer layout is also
    checked before any output exists; ``run_finetune`` uses it for the source
    check and relies on its own layout decision later.
    """
    kind = _classify_finetune_source(checkpoint)
    if kind in ("ssl", "head_only"):
        raise ValueError(
            "Cannot resume: the checkpoint is an SSL/initialization checkpoint "
            "with no fine-tune loss state; pass it as --checkpoint to start a "
            "new run."
        )
    if loss is not None:
        _finetune_optimizer_layout(checkpoint, True, loss)


def _build_finetune_optimizer_for_layout(
    layout: str,
    model: OTUFormerEncoder,
    loss_fn: nn.Module,
    backbone_lr: float,
    metric_head_lr: float | None,
    weight_decay: float,
    readout: nn.Module | None = None,
) -> torch.optim.Optimizer:
    """Build the optimizer for a resolved layout, by Parameter identity.

    Legacy layouts reproduce their historical grouping and decay exactly;
    only ``v080_*`` layouts use the zero-decay prototype group.
    """
    head_lr = backbone_lr if metric_head_lr is None else metric_head_lr
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    projector_params = list(model.projector.parameters())
    prototype_params = list(loss_fn.parameters())
    if layout in ("readout_supcon", "readout_prototype"):
        base = _build_finetune_optimizer_for_layout(
            "v080_supcon" if layout == "readout_supcon" else "v080_prototype",
            model, loss_fn, backbone_lr, metric_head_lr, weight_decay,
        )
        if readout is not None and list(readout.parameters()):
            base.add_param_group({
                "params": list(readout.parameters()),
                "lr": head_lr,
                "weight_decay": weight_decay,
            })
        return base
    if layout == "v080_prototype":
        return _build_finetune_optimizer(
            model, loss_fn, backbone_lr, metric_head_lr, weight_decay
        )
    if layout == "legacy_single":
        return torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad] + prototype_params,
            lr=backbone_lr,
            weight_decay=weight_decay,
        )
    group_specs = {
        "legacy_split": [
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay},
            {
                "params": projector_params + prototype_params,
                "lr": head_lr,
                "weight_decay": weight_decay,
            },
        ],
        "v080_supcon": [
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": projector_params, "lr": head_lr, "weight_decay": weight_decay},
        ],
    }
    if layout not in group_specs:
        raise ValueError(f"Unsupported optimizer layout: {layout}")
    return torch.optim.AdamW(group_specs[layout])


def _resolve_finetune_loss_config(
    args: argparse.Namespace,
    checkpoint: dict[str, Any] | None,
    *,
    explicit_options: frozenset[str] | set[str] = frozenset(),
) -> dict[str, object]:
    """Resolve the effective loss mode and only its applicable settings.

    ``checkpoint`` is the saved fine-tune checkpoint on ``--resume`` and
    ``None`` for a new run, so an omitted ``--loss`` is ArcFace on a new run
    but inherits the recorded mode on resume. Only options the caller marked
    explicit may conflict with saved settings or be rejected as inapplicable;
    a CLI default value is not an explicit choice. Direct Python callers that
    omit ``explicit_options`` therefore get new-run defaults, not validation
    errors.
    """
    explicit = set(explicit_options)
    saved = (checkpoint or {}).get("config") or {}
    saved_loss = saved.get("loss")
    requested = getattr(args, "loss", None) or "arcface"

    if saved_loss is None:
        if checkpoint is not None and "loss" in explicit and requested != "arcface":
            raise ValueError(
                f"Cannot resume: legacy checkpoint has no recorded loss, so only "
                f"--loss arcface can be resumed, not '{requested}'."
            )
        loss = requested
    else:
        if "loss" in explicit and requested != saved_loss:
            raise ValueError(
                f"Cannot resume: checkpoint loss is '{saved_loss}' but --loss "
                f"is '{requested}'."
            )
        loss = saved_loss
    if loss not in LOSS_REGISTRY:
        raise ValueError(
            f"Unknown --loss '{loss}'; choose from {sorted(LOSS_REGISTRY)}."
        )

    # A compact checkpoint written before K was recorded stored
    # ``subcenters: None`` while training with the then-fixed K=2. Treat that as
    # a recorded 2 so an explicit conflicting --subcenters is rejected here
    # instead of later by a head-size mismatch. Copy rather than mutate the
    # checkpoint's own config dict.
    if (
        checkpoint is not None
        and loss == "subcenter-arcface-compact"
        and saved.get("subcenters") is None
    ):
        saved = {**saved, "subcenters": 2}

    def _effective(
        name: str,
        saved_key: str,
        default: object,
        applicable: bool,
        validate: Callable[[object], None],
    ) -> object:
        option = f"--{name.replace('_', '-')}"
        if name in explicit:
            if not applicable:
                raise ValueError(f"{option} does not apply to --loss {loss}.")
            value = getattr(args, name, None)
            validate(value)
            if saved.get(saved_key) is not None and saved[saved_key] != value:
                raise ValueError(
                    f"Cannot resume: checkpoint {name} is {saved[saved_key]} but "
                    f"{option} is {value}."
                )
            return value
        # A recorded ``None`` means the setting did not apply to the saved mode.
        if saved.get(saved_key) is not None:
            validate(saved[saved_key])
            return saved[saved_key]
        return default if applicable else None

    def _validate_subcenters(value: object) -> None:
        number = float(value)
        if not math.isfinite(number) or not number.is_integer():
            raise ValueError(f"--subcenters must be an integer, got {value}.")
        if not MIN_SUBCENTERS <= int(number) <= MAX_SUBCENTERS:
            raise ValueError(
                f"--subcenters must be between {MIN_SUBCENTERS} and "
                f"{MAX_SUBCENTERS}, got {value}."
            )

    def _validate_weight(value: object) -> None:
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise ValueError(
                f"--compact-weight must be a finite value >= 0, got {value}."
            )

    def _validate_temperature(value: object) -> None:
        number = float(value)
        if not math.isfinite(number) or number <= 0.0:
            raise ValueError(
                f"--supcon-temperature must be a finite value > 0, got {value}."
            )

    is_compact = loss == "subcenter-arcface-compact"
    # Both Sub-center modes share the K setting; compact no longer fixes K=2.
    subcenters = _effective(
        "subcenters",
        "subcenters",
        2,
        loss == "subcenter-arcface" or is_compact,
        _validate_subcenters,
    )

    return {
        "loss": loss,
        "subcenters": subcenters,
        "compact_weight": _effective(
            "compact_weight", "compact_weight", 0.1, is_compact, _validate_weight
        ),
        "compact_cap": 0.5 if is_compact else None,
        "supcon_temperature": _effective(
            "supcon_temperature",
            "supcon_temperature",
            0.07,
            loss == "supcon",
            _validate_temperature,
        ),
    }


def _build_finetune_loss(
    loss_config: dict[str, object], embed_dim: int, num_classes: int
) -> nn.Module:
    """Instantiate the resolved loss by explicit mode dispatch.

    The four modes do not share a constructor signature, so each is built with
    only its applicable settings.
    """
    mode = loss_config["loss"]
    if mode == "arcface":
        return ArcFaceLoss(embed_dim, num_classes)
    if mode == "supcon":
        return SupConLoss(temperature=loss_config["supcon_temperature"])
    if mode == "subcenter-arcface":
        return SubCenterArcFaceLoss(
            embed_dim,
            num_classes,
            k=loss_config["subcenters"],
            compact_weight=0.0,
        )
    if mode == "subcenter-arcface-compact":
        return SubCenterArcFaceLoss(
            embed_dim,
            num_classes,
            k=loss_config["subcenters"],
            compact_weight=loss_config["compact_weight"],
            cap=loss_config["compact_cap"],
        )
    raise ValueError(f"Unsupported loss mode: {mode}")


def _build_finetune_optimizer(
    model: OTUFormerEncoder,
    loss_fn: nn.Module,
    backbone_lr: float,
    metric_head_lr: float | None,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """v0.8.0 prototype layout: backbone, projector, zero-decay prototype.

    Only normalized class prototypes drop weight decay; every other parameter
    keeps the requested policy.
    """
    head_lr = backbone_lr if metric_head_lr is None else metric_head_lr
    return torch.optim.AdamW(
        [
            {
                "params": [p for p in model.backbone.parameters() if p.requires_grad],
                "lr": backbone_lr,
                "weight_decay": weight_decay,
            },
            {
                "params": list(model.projector.parameters()),
                "lr": head_lr,
                "weight_decay": weight_decay,
            },
            {
                "params": list(loss_fn.parameters()),
                "lr": head_lr,
                "weight_decay": 0.0,
            },
        ]
    )


def _freeze_backbone_blocks(model: OTUFormerEncoder, freeze_ratio: float) -> None:
    """Freeze the first ``floor(blocks x ratio)`` transformer blocks in place."""
    blocks = getattr(model.backbone, "blocks", None)
    if blocks is None:
        return
    n_blocks = len(blocks)
    n_freeze = int(math.floor(n_blocks * max(0.0, min(1.0, freeze_ratio))))
    for i, block in enumerate(blocks):
        requires_grad = i >= n_freeze
        for p in block.parameters():
            p.requires_grad = requires_grad


def _resolve_trainable_blocks(
    cli_value: int | None,
    *,
    explicit: bool,
    resumed_config: Mapping[str, Any] | None,
) -> int | None:
    """Decide whether the integer control or the deprecated ratio is effective.

    A resumed run whose checkpoint recorded no ``trainable_blocks`` keeps its
    ratio path, so an old run is never reinterpreted by the new integer default.
    """
    if explicit:
        return cli_value
    if resumed_config is not None and resumed_config.get("freeze_ratio") is not None:
        if resumed_config.get("trainable_blocks") is None:
            return None
    return cli_value


def _apply_backbone_freeze(
    model: OTUFormerEncoder,
    *,
    freeze_ratio: float,
    trainable_blocks: int | None,
) -> None:
    """Apply the selected block-freezing policy to ``model`` in place.

    ``trainable_blocks`` is exact (last N blocks stay trainable); the legacy
    ``freeze_ratio`` keeps its floor semantics. They are different knobs that
    coincide only where ``N == blocks - floor(blocks x ratio)``.
    """
    blocks = getattr(model.backbone, "blocks", None)
    if blocks is None:
        if trainable_blocks:
            raise ValueError(
                f"--trainable-blocks={trainable_blocks} needs a transformer "
                "backbone with blocks; the resolved model has none."
            )
        return
    n_blocks = len(blocks)
    if trainable_blocks is None:
        n_freeze = int(math.floor(n_blocks * max(0.0, min(1.0, freeze_ratio))))
    else:
        if trainable_blocks < 0:
            raise ValueError("--trainable-blocks must be non-negative.")
        if trainable_blocks > n_blocks:
            raise ValueError(
                f"--trainable-blocks={trainable_blocks} exceeds the {n_blocks} "
                "transformer blocks of the resolved backbone."
            )
        n_freeze = n_blocks - trainable_blocks
    for i, block in enumerate(blocks):
        requires_grad = i >= n_freeze
        for p in block.parameters():
            p.requires_grad = requires_grad
