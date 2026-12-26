"""Checkpoint save/load utilities."""

from __future__ import annotations

import contextlib
import io
import random
import re
from pathlib import Path
from typing import Any, Mapping, NamedTuple

import numpy as np
import torch

from otuformer.constants import (
    EVAL_TRANSFORM_CHOICES,
    FINAL_CLS_ENCODER_FORMAT,
    SSL_HEAD_BY_METHOD,
    SSL_HEADS,
    SSL_METHODS,
)

#: The final-CLS encoder product's fixed envelope. Every producer and reader
#: imports ``FINAL_CLS_ENCODER_FORMAT`` rather than re-spelling the string.
FINAL_CLS_PAYLOAD_FIELDS = frozenset(
    {
        "format",
        "backbone_state_dict",
        "config",
        "feature_contract",
        "adaptation",
        "source",
    }
)
FINAL_CLS_CONFIG_FIELDS = frozenset(
    {
        "model_name",
        "image_size",
        "register_tokens",
        "added_register_tokens",
        "position_identity",
    }
)
FINAL_CLS_FEATURE_FIELDS = frozenset(
    {
        "width",
        "image_size",
        "layer",
        "eval_transform",
        "normalization",
        "norm",
        "l2_normalize",
        "use_projector_output",
    }
)
FINAL_CLS_ADAPTATION_FIELDS = frozenset(
    {
        "task",
        "selected_epoch",
        "run_id",
        "trainable_blocks",
        "block_names",
        "source_branch",
        "dtype",
        "encoder_mode",
    }
)
FINAL_CLS_SOURCE_REQUIRED_FIELDS = frozenset({"sha256", "lineage"})
FINAL_CLS_SOURCE_OPTIONAL_FIELDS = frozenset({"position_history"})
FINAL_CLS_LAYER = "backbone.final_norm.cls_token_0"
FINAL_CLS_CAPABILITIES = ("classify", "extract-final-cls")

ARCFACE_EMBEDDING_HEAD = "arcface_mlp_512"
PROJECTION_EMBEDDING_HEAD = "projection_mlp_2048"
EMBEDDING_HEADS = (ARCFACE_EMBEDDING_HEAD, PROJECTION_EMBEDDING_HEAD)

# The projector's first linear width identifies which head a checkpoint holds:
# ArcFaceEmbeddingHead is 512-wide, ProjectionHead is 2048-wide.
_HEAD_BY_HIDDEN_DIM = {512: ARCFACE_EMBEDDING_HEAD, 2048: PROJECTION_EMBEDDING_HEAD}

# ``projector.<i>.*`` is the ref-script naming, ``projector.net.<i>.*`` is ours.
_FIRST_LINEAR_KEYS = ("projector.net.0.weight", "projector.0.weight")
_LAST_LINEAR_KEYS = (
    "projector.net.4.weight",
    "projector.4.weight",
    "projector.net.2.weight",
    "projector.2.weight",
)

# Top-level keys that make a payload a metric/head-only/legacy candidate even
# when it also stores SSL-shaped weights, and the fixed first-projector width
# that likewise marks a metric layout.
_METRIC_STATE_KEYS = ("loss_state_dict", "class_labels", "loss_func", "model")
_METRIC_PROJECTOR_WIDTH = 512
_SSL_PROJECTOR_WIDTH = 2048
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


class CheckpointArchitecture(NamedTuple):
    """Everything a read-only consumer needs to rebuild an encoder."""

    model_name: str
    embedding_dim: int
    embedding_head: str
    state_dict: dict[str, Any]
    source_key: str
    # True when ``model_name`` came from checkpoint metadata, which outranks
    # the caller's fallback and therefore cannot be corrected by a CLI flag.
    model_name_from_metadata: bool = False
    # Register layout resolved against the selected weights; ``None`` means
    # "not resolved yet" and is never treated as a count of zero.
    actual_register_tokens: int | None = None
    added_register_tokens: int | None = None
    # Active SSL training identity (method, head), separate from the inference
    # ``embedding_head`` layout and from any recorded source lineage.
    ssl_identity: tuple[str, str] | None = None
    # Validated SSL ancestor identity of a metric-head descendant.
    ssl_source_identity: tuple[str, str] | None = None


def save_checkpoint(state: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def prune_numbered_checkpoints(current: Path, *, prefix: str, epoch: int, keep: int) -> None:
    """Retain numeric current-branch candidates; leave future/foreign files alone."""
    if keep <= 0:
        return
    candidates = []
    for path in current.parent.glob(f"{prefix}_epoch_*.pth"):
        suffix = path.stem.removeprefix(f"{prefix}_epoch_")
        if not suffix.isascii() or not suffix.isdecimal():
            continue
        number = int(suffix)
        if (path.is_symlink() or not path.is_file() or number > epoch
                or path.name != f"{prefix}_epoch_{number:04d}.pth"):
            continue
        candidates.append((number, path))
    others = [path for _, path in sorted(candidates) if path != current]
    # Reserve one slot for the just-published file regardless of its name ordering.
    for path in others[:max(0, len(others) - (keep - 1))]:
        path.unlink(missing_ok=True)
        print(f"[Info] Deleted old checkpoint {path.name}")


def load_checkpoint(path: Path, map_location: str = "cpu") -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=map_location, weights_only=False)


def load_checkpoint_bytes(data: bytes, map_location: str = "cpu") -> dict[str, Any]:
    """Deserialize exactly the bytes a caller already read and verified.

    Keeps the deserialized model and the recorded digest bound to one read: a
    second open could see a replaced file.
    """
    return torch.load(io.BytesIO(data), map_location=map_location, weights_only=False)


def _linear_weight(state_dict: dict, keys: tuple[str, ...]) -> torch.Tensor | None:
    for key in keys:
        value = state_dict.get(key)
        if isinstance(value, torch.Tensor) and value.ndim == 2:
            return value
    return None


def checkpoint_config(checkpoint: dict) -> dict:
    cfg = checkpoint.get("config")
    return cfg if isinstance(cfg, dict) else {}


def _legacy_args(checkpoint: dict) -> dict:
    args = checkpoint.get("args")
    return args if isinstance(args, dict) else {}


_WEIGHT_KEYS = ("teacher", "model_state_dict", "model", "student")


def resolve_checkpoint_state_dict(
    checkpoint: dict, prefer_student: bool = False
) -> tuple[dict, str]:
    """Return ``(state_dict, source_key)``, tolerating legacy script layouts.

    ``teacher`` (EMA, better embeddings) is preferred for SSL checkpoints.
    ``prefer_student`` puts ``student`` first but still falls back, so it has no
    effect on fine-tune checkpoints (which store neither). The ref script
    writes ``model`` for its ArcFace fine-tune checkpoints.
    """
    _reject_final_cls_in_legacy_resolution(checkpoint, "checkpoint state resolution")
    keys = ("student", *_WEIGHT_KEYS) if prefer_student else _WEIGHT_KEYS
    for key in keys:
        if key in checkpoint:
            return checkpoint[key], key
    raise KeyError(
        "Checkpoint has no model weights; expected one of "
        + ", ".join(repr(key) for key in keys)
        + "."
    )


def resolve_checkpoint_embedding_head(checkpoint: dict, state_dict: dict) -> str:
    """Return the embedding head a checkpoint holds.

    An explicit ``config.embedding_head`` wins; otherwise the head is inferred
    from the projector shapes, so checkpoints whose metadata is missing or
    wrong still load the module the weights actually fit.
    """
    _reject_final_cls_in_legacy_resolution(checkpoint, "embedding-head resolution")
    declared = checkpoint_config(checkpoint).get("embedding_head")
    if declared:
        if declared not in EMBEDDING_HEADS:
            raise ValueError(f"Unsupported embedding head: {declared}")
        return declared
    first = _linear_weight(state_dict, _FIRST_LINEAR_KEYS)
    if first is None:
        # No projector weights: historical OTU/SSL checkpoints use ProjectionHead.
        return PROJECTION_EMBEDDING_HEAD
    head = _HEAD_BY_HIDDEN_DIM.get(int(first.shape[0]))
    if head is None:
        raise ValueError(
            f"Unrecognised projector width {int(first.shape[0])}; expected 512 "
            f"({ARCFACE_EMBEDDING_HEAD}) or 2048 ({PROJECTION_EMBEDDING_HEAD})."
        )
    return head


def resolve_projector_out_dim(state_dict: dict) -> int | None:
    """Return the output width of the projector's last linear layer, if present."""
    last = _linear_weight(state_dict, _LAST_LINEAR_KEYS)
    return int(last.shape[0]) if last is not None else None


def normalize_legacy_projector_keys(state_dict: dict) -> dict:
    """Map ref-script ``projector.<i>.*`` names onto ``projector.net.<i>.*``.

    Returns ``state_dict`` unchanged (same object) when no key needs renaming.

    A payload carrying *both* spellings of the same tensor is rejected instead of
    silently keeping whichever came last: picking one by insertion order would let
    a corrupt canonical tensor hide behind a healthy legacy alias (or the reverse),
    which contradicts "the complete selected branch was validated".
    """
    renamed: dict[str, Any] = {}
    conflicts: list[str] = []
    changed = False
    for key, value in state_dict.items():
        parts = key.split(".")
        target = key
        if len(parts) > 2 and parts[0] == "projector" and parts[1].isdigit():
            target = ".".join((parts[0], "net", *parts[1:]))
            changed = True
        if target in renamed:
            conflicts.append(target)
        renamed[target] = value
    if conflicts:
        raise ValueError(
            "Checkpoint projector state is ambiguous: "
            f"{sorted(set(conflicts))[:3]} appear under both the legacy "
            "projector.<i> and the canonical projector.net.<i> spelling."
        )
    return renamed if changed else state_dict


def _validate_ssl_pair(
    method: Any, head: Any, *, origin: str
) -> tuple[str, str]:
    """Return a validated ``(method, head)`` SSL identity pair."""
    if method not in SSL_METHODS:
        raise ValueError(
            f"Unsupported SSL method {method!r} in {origin}; expected one of "
            f"{SSL_METHODS}."
        )
    if head not in SSL_HEADS:
        raise ValueError(
            f"Unsupported SSL head {head!r} in {origin}; expected one of "
            f"{SSL_HEADS}."
        )
    expected = SSL_HEAD_BY_METHOD[method]
    if head != expected:
        raise ValueError(
            f"SSL identity in {origin} is inconsistent: method {method!r} pairs "
            f"with {expected!r}, not {head!r}."
        )
    return (method, head)


def _has_metric_markers(checkpoint: dict) -> bool:
    """True when the payload belongs to the metric/head-only/legacy family.

    Key presence decides, not truthiness: an empty ``loss`` state still marks
    the payload, so it cannot be relabelled as SSL from its weight shapes.
    """
    cfg = checkpoint_config(checkpoint)
    if "embedding_head" in cfg or "loss" in cfg:
        return True
    return any(key in checkpoint for key in _METRIC_STATE_KEYS)


def _reject_contradictory_ssl(checkpoint: dict, reason: str) -> None:
    cfg = checkpoint_config(checkpoint)
    if cfg.get("ssl_method") is not None or cfg.get("ssl_head") is not None:
        raise ValueError(
            f"Checkpoint mixes {reason} with active ssl_method/ssl_head metadata; "
            "SSL identity and metric layout are separate contracts."
        )
    if "dino_objective" in checkpoint:
        raise ValueError(
            f"Checkpoint mixes {reason} with DINO training state; SSL identity and "
            "metric layout are separate contracts."
        )


# The recorded identity's MLP: (layer index, parameter, expected rows, expected
# last dimension). ``None`` means "not fixed here" (input width / D).
_SSL_PROJECTOR_LAYOUT = (
    (0, "weight", _SSL_PROJECTOR_WIDTH, None),
    (0, "bias", _SSL_PROJECTOR_WIDTH, None),
    (2, "weight", _SSL_PROJECTOR_WIDTH, _SSL_PROJECTOR_WIDTH),
    (2, "bias", _SSL_PROJECTOR_WIDTH, None),
    (4, "weight", None, _SSL_PROJECTOR_WIDTH),
    (4, "bias", None, None),
)

# Training-only relational queue metadata. It belongs to relational payloads
# only; a read-only consumer never reconstructs the queue, but the shared
# identity validator still rejects it on a DINO identity.
_QUEUE_CONFIG_KEY = "relational_queue_config"
_QUEUE_STATE_KEY = "relational_queue"

# Config keys that describe an active DINO recipe. A relational identity that
# still records them (or DINO training state) has contradictory metadata.
# KoLeo is not one of them: it is a shared pretrain regularizer, so a relational
# payload may record the four keys when its weight is positive.
_DINO_ONLY_CONFIG_KEYS = (
    "dino_prototypes",
    "dino_centering",
    "dino_hidden_dim",
    "dino_mlp_init_std",
    "dino_mlp_init_bias",
    "dino_weight_norm_api",
    "dino_prototype_scale",
    "dino_freeze_last_layer_epochs",
    "dino_target_dtype",
    "dino_center_momentum",
    "dino_sinkhorn_iterations",
)


def _projector_tensor(
    state_dict: dict, index: int, kind: str
) -> tuple[str, Any] | tuple[None, None]:
    """Find one projector tensor under our naming or the ref-script naming."""
    for prefix in ("projector.net", "projector"):
        key = f"{prefix}.{index}.{kind}"
        value = state_dict.get(key)
        if isinstance(value, torch.Tensor):
            return key, value
    return None, None


def _validate_ssl_projector(
    cfg: dict, state_dict: dict, pair: tuple[str, str]
) -> None:
    """Require the recorded identity's complete D-dimensional MLP layout.

    Every layer, bias and shape of the three-linear ``ProjectionHead`` must be
    present: the shared readers load with ``strict=False``, so a missing tensor
    would otherwise stay at its random initialization while the payload still
    claims the identity.
    """
    last = None
    for index, kind, rows, columns in _SSL_PROJECTOR_LAYOUT:
        key, value = _projector_tensor(state_dict, index, kind)
        if value is None:
            raise ValueError(
                f"Checkpoint records SSL identity {pair} but its projector is "
                f"incomplete: missing projector.{index}.{kind}. A complete "
                f"{_SSL_PROJECTOR_WIDTH}-hidden MLP is required."
            )
        expected_ndim = 2 if kind == "weight" else 1
        if value.ndim != expected_ndim:
            raise ValueError(
                f"Checkpoint records SSL identity {pair} but {key} has "
                f"{value.ndim} dimensions instead of {expected_ndim}."
            )
        if rows is not None and int(value.shape[0]) != rows:
            raise ValueError(
                f"Checkpoint records SSL identity {pair} but {key} has shape "
                f"{tuple(value.shape)}; the recorded MLP needs {rows} rows."
            )
        if columns is not None and int(value.shape[-1]) != columns:
            raise ValueError(
                f"Checkpoint records SSL identity {pair} but {key} has shape "
                f"{tuple(value.shape)}; the recorded MLP needs last dimension "
                f"{columns}."
            )
        if index == 4 and kind == "weight":
            last = value
    assert last is not None  # guarded by the layout loop
    out_dim = cfg.get("out_dim")
    bias_key, bias = _projector_tensor(state_dict, 4, "bias")
    if int(bias.shape[0]) != int(last.shape[0]):
        raise ValueError(
            f"Checkpoint records SSL identity {pair} but {bias_key} has "
            f"{int(bias.shape[0])} entries while the output layer has "
            f"{int(last.shape[0])} rows."
        )
    if out_dim is None:
        return
    if isinstance(out_dim, bool) or not isinstance(out_dim, int) or out_dim <= 0:
        raise ValueError(
            f"Checkpoint records an invalid out_dim {out_dim!r} for SSL identity "
            f"{pair}; expected a positive integer."
        )
    if int(last.shape[0]) != out_dim:
        raise ValueError(
            f"Checkpoint SSL identity {pair} records out_dim={out_dim} but the "
            f"projector outputs {int(last.shape[0])} dimensions."
        )


def resolve_checkpoint_ssl_identity(
    checkpoint: dict, state_dict: dict
) -> tuple[str, str] | None:
    """Return the payload's active SSL identity, or ``None`` when it has none.

    Metric/head-only/legacy payloads own no SSL identity; a historical
    relational payload is inferred from its recognized MLP layout so old files
    keep loading, but that inference is never emitted as recorded provenance.
    """
    cfg = checkpoint_config(checkpoint)
    method = cfg.get("ssl_method")
    head = cfg.get("ssl_head")
    declared = method is not None or head is not None

    if _has_metric_markers(checkpoint):
        _reject_contradictory_ssl(checkpoint, "a metric/legacy embedding payload")
        return None

    first = _linear_weight(state_dict, _FIRST_LINEAR_KEYS)
    width = int(first.shape[0]) if first is not None else None
    if width == _METRIC_PROJECTOR_WIDTH:
        _reject_contradictory_ssl(checkpoint, "a 512-wide metric projector")
        return None

    if declared:
        pair = _validate_ssl_pair(method, head, origin="checkpoint config")
        _validate_ssl_projector(cfg, state_dict, pair)
        if pair[0] == "relational":
            # Relational owns no DINO-exclusive config or objective state; its
            # presence means the payload is mislabelled or inconsistent.
            recorded = sorted(
                name for name in _DINO_ONLY_CONFIG_KEYS if name in cfg
            )
            if "dino_objective" in checkpoint or recorded:
                raise ValueError(
                    "Checkpoint records SSL identity "
                    f"{pair} but also carries DINO-only state "
                    f"({', '.join(recorded) or 'dino_objective'}); a relational "
                    "payload must not record DINO config or objective tensors."
                )
        else:
            # The relational history queue is relational-only state. Readers
            # ignore its tensors, but a DINO identity claiming them is
            # contradictory metadata, not an additive field.
            recorded = [
                name
                for name in (_QUEUE_CONFIG_KEY, _QUEUE_STATE_KEY)
                if (name in cfg if name == _QUEUE_CONFIG_KEY else name in checkpoint)
            ]
            if recorded:
                raise ValueError(
                    f"Checkpoint records SSL identity {pair} but also carries "
                    f"relational queue metadata ({', '.join(recorded)}); the "
                    "queue is relational-only and cannot belong to a DINO run."
                )
        return pair

    if "dino_objective" in checkpoint:
        raise ValueError(
            "Checkpoint stores DINO training state without a complete "
            "ssl_method/ssl_head identity pair."
        )

    if width == _SSL_PROJECTOR_WIDTH and (
        _linear_weight(state_dict, _LAST_LINEAR_KEYS) is not None
    ):
        return ("relational", PROJECTION_EMBEDDING_HEAD)
    return None


def resolve_checkpoint_ssl_source(checkpoint: dict) -> tuple[str, str] | None:
    """Return a metric payload's validated SSL source pair, if it records one.

    The pair is provenance only: it names the SSL ancestor and is anchored by a
    valid ``ssl_initialization_checkpoint_sha256``. A hash or path alone cannot
    establish method/head, and a missing pair stays valid for historical files.
    """
    cfg = checkpoint_config(checkpoint)
    method = cfg.get("ssl_source_method")
    head = cfg.get("ssl_source_head")
    if method is None and head is None:
        return None
    if method is None or head is None:
        raise ValueError(
            "Checkpoint records an incomplete SSL source identity: "
            "ssl_source_method and ssl_source_head must both be present."
        )
    pair = _validate_ssl_pair(method, head, origin="ssl_source_* provenance")
    sha = cfg.get("ssl_initialization_checkpoint_sha256")
    if not isinstance(sha, str) or not _SHA256_HEX.match(sha.strip().lower()):
        raise ValueError(
            f"Checkpoint records SSL source identity {pair} without a valid "
            "ssl_initialization_checkpoint_sha256 (64 hex characters); a path or "
            "method name alone cannot anchor the source."
        )
    return pair


def resolve_checkpoint(
    checkpoint: dict,
    default_model_name: str,
    prefer_student: bool = False,
) -> CheckpointArchitecture:
    """Resolve how to rebuild an encoder from a checkpoint.

    ``config`` wins over a ref-script ``args`` dict, which wins over the
    projector shapes in the weights, which win over the caller's defaults. The
    final-CLS encoder product is a new-format payload with no projector and is
    rejected here so it never reaches the missing-projector fallback.
    """
    _reject_final_cls_in_legacy_resolution(checkpoint, "checkpoint resolution")
    state_dict, source_key = resolve_checkpoint_state_dict(checkpoint, prefer_student)
    cfg = checkpoint_config(checkpoint)
    args = _legacy_args(checkpoint)
    recorded_name = cfg.get("model_name") or args.get("model_name")
    model_name = recorded_name or default_model_name
    embedding_dim = (
        cfg.get("out_dim")
        or cfg.get("metric_embed_dim")
        or args.get("out_dim")
        or args.get("metric_embed_dim")
    )
    if embedding_dim is None:
        embedding_dim = resolve_projector_out_dim(state_dict)
    if embedding_dim is None:
        embedding_dim = 256
    return CheckpointArchitecture(
        model_name=str(model_name),
        embedding_dim=int(embedding_dim),
        embedding_head=resolve_checkpoint_embedding_head(checkpoint, state_dict),
        state_dict=state_dict,
        source_key=source_key,
        model_name_from_metadata=bool(recorded_name),
        ssl_identity=resolve_checkpoint_ssl_identity(checkpoint, state_dict),
        ssl_source_identity=resolve_checkpoint_ssl_source(checkpoint),
    )


# -- final-CLS encoder product -------------------------------------------


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(
            f"final-CLS encoder {name} must be an integer >= {minimum}, got {value!r}"
        )
    return int(value)


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"final-CLS encoder {name} must be a non-empty string")
    return value


def is_final_cls_payload(payload: Mapping[str, Any]) -> bool:
    """True for the final-CLS encoder product (and only for it)."""
    return (
        isinstance(payload, Mapping)
        and payload.get("format") == FINAL_CLS_ENCODER_FORMAT
    )


def validate_final_cls_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the final-CLS encoder envelope without building a model.

    Only structural, constructor-metadata and tensor-metadata checks live here;
    the constructed backbone's key/shape agreement is the model-aware loader's
    job. Unknown or missing required values fail instead of defaulting.
    """
    from otuformer.utils.position import validate_position_identity

    if not isinstance(payload, Mapping):
        raise ValueError("final-CLS encoder payload must be a mapping")
    if payload.get("format") != FINAL_CLS_ENCODER_FORMAT:
        raise ValueError(
            f"unknown encoder product format {payload.get('format')!r}; expected "
            f"{FINAL_CLS_ENCODER_FORMAT}"
        )
    if set(payload) != FINAL_CLS_PAYLOAD_FIELDS:
        raise ValueError(
            f"final-CLS encoder payload must hold exactly "
            f"{sorted(FINAL_CLS_PAYLOAD_FIELDS)}, got {sorted(payload)}"
        )

    state = payload["backbone_state_dict"]
    if not isinstance(state, Mapping) or not state:
        raise ValueError(
            "final-CLS encoder backbone_state_dict must be a non-empty mapping"
        )
    for key, value in state.items():
        if not isinstance(key, str) or not key.startswith("backbone."):
            raise ValueError(
                f"final-CLS encoder tensor key {key!r} is not canonical; every "
                "key needs the 'backbone.' prefix"
            )
        if "projector." in key or key.startswith("loss."):
            raise ValueError(
                f"final-CLS encoder stores a non-backbone tensor {key!r}; the "
                "product carries no projector or loss weights"
            )
        if not isinstance(value, torch.Tensor):
            raise ValueError(
                f"final-CLS encoder tensor {key!r} is {type(value).__name__}, not a tensor"
            )

    config = payload["config"]
    if not isinstance(config, Mapping) or set(config) != FINAL_CLS_CONFIG_FIELDS:
        raise ValueError(
            "final-CLS encoder config must hold exactly "
            f"{sorted(FINAL_CLS_CONFIG_FIELDS)}, got "
            f"{sorted(config) if isinstance(config, Mapping) else config!r}"
        )
    _require_text(config["model_name"], "config.model_name")
    image_size = _require_int(config["image_size"], "config.image_size", minimum=1)
    register_tokens = _require_int(config["register_tokens"], "config.register_tokens")
    added = _require_int(
        config["added_register_tokens"], "config.added_register_tokens"
    )
    if added > register_tokens:
        raise ValueError(
            "final-CLS encoder config.added_register_tokens "
            f"{added} exceeds the actual register count {register_tokens}"
        )
    if added not in (0, 4):
        raise ValueError(
            "final-CLS encoder config.added_register_tokens must be 0 or 4, got "
            f"{added}"
        )
    positions = state.get("backbone.pos_embed")
    identity = config["position_identity"]
    if positions is None:
        if identity is not None:
            raise ValueError(
                "final-CLS encoder config.position_identity must be null: the "
                "stored backbone has no learned absolute positional tensor"
            )
    else:
        if identity is None:
            raise ValueError(
                "final-CLS encoder config.position_identity is required for a "
                "stored absolute positional tensor"
            )
        identity = validate_position_identity(identity)
        if identity["policy"] != "native-no-op":
            raise ValueError(
                "final-CLS encoder config.position_identity must describe the "
                "materialized file state as a native no-op, not creation history"
            )
        target = identity["target_input_hw"]
        if target != [image_size, image_size]:
            raise ValueError(
                "final-CLS encoder config.position_identity target "
                f"{target} disagrees with config.image_size {image_size}"
            )
        if identity["native_input_hw"] != target:
            raise ValueError(
                "final-CLS encoder config.position_identity native/target inputs "
                "must match for a materialized file"
            )
        if identity["native_grid_hw"] != identity["target_grid_hw"]:
            raise ValueError(
                "final-CLS encoder config.position_identity native/target grids "
                "must match for a materialized file"
            )

    contract = payload["feature_contract"]
    if not isinstance(contract, Mapping) or set(contract) != FINAL_CLS_FEATURE_FIELDS:
        raise ValueError(
            "final-CLS encoder feature_contract must hold exactly "
            f"{sorted(FINAL_CLS_FEATURE_FIELDS)}"
        )
    width = _require_int(contract["width"], "feature_contract.width", minimum=1)
    if contract["image_size"] != image_size:
        raise ValueError(
            "final-CLS encoder feature_contract.image_size "
            f"{contract['image_size']!r} disagrees with config.image_size {image_size}"
        )
    if contract["layer"] != FINAL_CLS_LAYER:
        raise ValueError(
            f"final-CLS encoder feature_contract.layer must be {FINAL_CLS_LAYER!r}"
        )
    if contract["eval_transform"] not in EVAL_TRANSFORM_CHOICES:
        raise ValueError(
            "final-CLS encoder feature_contract.eval_transform must be one of "
            f"{EVAL_TRANSFORM_CHOICES}, got {contract['eval_transform']!r}"
        )
    normalization = contract["normalization"]
    if not isinstance(normalization, Mapping) or set(normalization) != {"mean", "std"}:
        raise ValueError(
            "final-CLS encoder feature_contract.normalization must hold exactly "
            "the RGB 'mean' and 'std' channels"
        )
    for name in ("mean", "std"):
        channels = normalization[name]
        if not isinstance(channels, (list, tuple)) or len(channels) != 3:
            raise ValueError(
                f"final-CLS encoder normalization.{name} must hold three channels"
            )
        for value in channels:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"final-CLS encoder normalization.{name} must hold numbers, "
                    f"got {value!r}"
                )
            if not np.isfinite(float(value)):
                raise ValueError(
                    f"final-CLS encoder normalization.{name} must be finite"
                )
        if name == "std" and any(float(value) <= 0 for value in channels):
            raise ValueError(
                "final-CLS encoder normalization.std must be strictly positive"
            )
    if contract["norm"] != "backbone":
        raise ValueError(
            "final-CLS encoder feature_contract.norm must be 'backbone' (final norm only)"
        )
    for name in ("l2_normalize", "use_projector_output"):
        if contract[name] is not False:
            raise ValueError(
                f"final-CLS encoder feature_contract.{name} must be false; the "
                "product is the unnormalized final-normalized CLS"
            )
    for key in ("backbone.cls_token", "backbone.norm.weight"):
        tensor = state.get(key)
        if isinstance(tensor, torch.Tensor) and int(tensor.shape[-1]) != width:
            raise ValueError(
                f"final-CLS encoder feature_contract.width {width} disagrees with "
                f"{key} channels {int(tensor.shape[-1])}"
            )

    adaptation = payload["adaptation"]
    if (
        not isinstance(adaptation, Mapping)
        or set(adaptation) != FINAL_CLS_ADAPTATION_FIELDS
    ):
        raise ValueError(
            "final-CLS encoder adaptation must hold exactly "
            f"{sorted(FINAL_CLS_ADAPTATION_FIELDS)}"
        )
    if adaptation["task"] != "classify":
        raise ValueError(
            f"final-CLS encoder adaptation.task must be 'classify', got "
            f"{adaptation['task']!r}"
        )
    _require_int(adaptation["selected_epoch"], "adaptation.selected_epoch")
    _require_text(adaptation["run_id"], "adaptation.run_id")
    _require_int(
        adaptation["trainable_blocks"], "adaptation.trainable_blocks", minimum=1
    )
    block_names = adaptation["block_names"]
    if isinstance(block_names, (str, bytes)) or not isinstance(block_names, (list, tuple)):
        raise ValueError("final-CLS encoder adaptation.block_names must be a sequence")
    if len(block_names) != adaptation["trainable_blocks"]:
        raise ValueError(
            "final-CLS encoder adaptation.block_names must name every trainable "
            f"block ({adaptation['trainable_blocks']})"
        )
    for name in block_names:
        _require_text(name, "adaptation.block_names entry")
    _require_text(adaptation["source_branch"], "adaptation.source_branch")
    if adaptation["dtype"] not in ("float32",):
        raise ValueError(
            f"final-CLS encoder adaptation.dtype must be 'float32', got "
            f"{adaptation['dtype']!r}"
        )
    if adaptation["encoder_mode"] != "eval":
        raise ValueError(
            "final-CLS encoder adaptation.encoder_mode must be 'eval', got "
            f"{adaptation['encoder_mode']!r}"
        )

    source = payload["source"]
    if not isinstance(source, Mapping):
        raise ValueError("final-CLS encoder source must be a mapping")
    if not FINAL_CLS_SOURCE_REQUIRED_FIELDS <= set(source):
        raise ValueError(
            "final-CLS encoder source must hold at least "
            f"{sorted(FINAL_CLS_SOURCE_REQUIRED_FIELDS)}, got {sorted(source)}"
        )
    extra = set(source) - FINAL_CLS_SOURCE_REQUIRED_FIELDS - FINAL_CLS_SOURCE_OPTIONAL_FIELDS
    if extra:
        raise ValueError(
            f"final-CLS encoder source holds unknown field(s) {sorted(extra)}"
        )
    sha = source["sha256"]
    if not isinstance(sha, str) or not _SHA256_HEX.match(sha.strip().lower()):
        raise ValueError(
            "final-CLS encoder source.sha256 must be 64 hexadecimal characters"
        )
    if not isinstance(source["lineage"], Mapping) or not source["lineage"]:
        raise ValueError("final-CLS encoder source.lineage must be a non-empty mapping")
    if "position_history" in source:
        validate_position_identity(source["position_history"])

    return {
        "format": FINAL_CLS_ENCODER_FORMAT,
        "backbone_state_dict": dict(state),
        "config": dict(config),
        "feature_contract": dict(contract),
        "adaptation": dict(adaptation),
        "source": dict(source),
    }


def require_final_cls_capability(
    payload: Mapping[str, Any], capability: str
) -> None:
    """Gate a consumer on the final-CLS product's approved capabilities.

    Legacy payloads have no product discriminator and are unaffected. A
    recognized product is validated first, then limited to the capabilities this
    topic approved; any other discriminator is rejected rather than treated as a
    generic checkpoint.
    """
    if not isinstance(payload, Mapping):
        return
    declared = payload.get("format")
    if declared is None:
        return
    if declared != FINAL_CLS_ENCODER_FORMAT:
        raise ValueError(
            f"unknown checkpoint product format {declared!r}; only "
            f"{FINAL_CLS_ENCODER_FORMAT} is supported for this workflow"
        )
    validate_final_cls_payload(payload)
    if capability not in FINAL_CLS_CAPABILITIES:
        raise ValueError(
            f"the final-CLS encoder product does not support the {capability!r} "
            f"capability; allowed: {', '.join(FINAL_CLS_CAPABILITIES)}"
        )


def final_cls_encoder_binding(
    payload: Mapping[str, Any], sha256: str
) -> dict[str, Any]:
    """The head-v2 binding for the encoder bytes a consumer actually read."""
    validated = validate_final_cls_payload(payload)
    if not isinstance(sha256, str) or not _SHA256_HEX.match(sha256.strip().lower()):
        raise ValueError(
            "encoder binding sha256 must be 64 hexadecimal characters"
        )
    return {
        "sha256": sha256.strip().lower(),
        "format": FINAL_CLS_ENCODER_FORMAT,
        "selected_epoch": int(validated["adaptation"]["selected_epoch"]),
        "run_id": validated["adaptation"]["run_id"],
    }


def _reject_final_cls_in_legacy_resolution(checkpoint: Any, where: str) -> None:
    """Fail closed before any legacy weight/head inference can run."""
    if is_final_cls_payload(checkpoint):
        raise ValueError(
            f"{where} cannot read the final-CLS encoder product "
            f"({FINAL_CLS_ENCODER_FORMAT}); route it through the dedicated "
            "final-CLS loader instead of legacy checkpoint inference."
        )


def reject_noncanonical_register_keys(state_dict: dict) -> None:
    """Reject any register key that is not exactly ``backbone.reg_token``.

    Wrapper prefixes (``module.``, ``_orig_mod.``, ``student.``) are never
    normalised, so a prefixed register tensor must fail here instead of falling
    through to the legacy zero-register path.
    """
    for key in state_dict:
        if key != "backbone.reg_token" and key.endswith("reg_token"):
            raise ValueError(
                f"Checkpoint register key {key!r} is not canonical; the only "
                "supported location is 'backbone.reg_token'."
            )


def recorded_register_count(checkpoint: dict) -> int | None:
    """Read ``config.register_tokens``, rejecting a malformed value.

    ``args.register_tokens`` is never consulted: it records the invoking option
    and can be ``None``/``0`` even when the saved architecture has registers.
    Every checkpoint entry point validates through this function so an
    unsupported recorded value (negative, boolean, string) is rejected by the
    design's decision table instead of silently passing as a legacy zero.
    """
    recorded = checkpoint_config(checkpoint).get("register_tokens")
    if recorded is None:
        return None
    if isinstance(recorded, bool) or not isinstance(recorded, int) or recorded < 0:
        raise ValueError(
            "Checkpoint config.register_tokens must be a non-negative integer "
            f"count, got {recorded!r}."
        )
    return recorded


@contextlib.contextmanager
def preserved_rng():
    """Run a construction probe without advancing the caller's RNG streams."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    devices = (
        list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    )
    mps_state = None
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        try:
            mps_state = torch.mps.get_rng_state().clone()
        except RuntimeError:  # pragma: no cover - backend not initialised
            mps_state = None
    with torch.random.fork_rng(devices=devices, enabled=True):
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            if mps_state is not None:
                torch.mps.set_rng_state(mps_state)
