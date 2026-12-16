"""Model-aware checkpoint loading: rebuild an encoder from resolved weights.

This module owns the half of checkpoint handling that constructs or inspects a
model. The pure payload parser stays in ``otuformer.utils.checkpoint``; the
split removes the reverse dependency from the shared-support layer into a
domain package (migration-plan X-01).

Read-only consumers (``extract``, ``export``, ``cam``, spatial readers and
classify features) import ``load_checkpoint_encoder`` from here.
"""

from __future__ import annotations

from typing import Any

import torch

from otuformer.utils.checkpoint import (
    ARCFACE_EMBEDDING_HEAD,
    CheckpointArchitecture,
    _legacy_args,
    checkpoint_config,
    normalize_legacy_projector_keys,
    preserved_rng,
    recorded_register_count,
    reject_noncanonical_register_keys,
    validate_final_cls_payload,
)
from otuformer.vision.model import (
    ArcFaceEmbeddingHead,
    OTUFormerEncoder,
    has_class_token,
    native_register_count,
)


def _drop_incompatible_buffers(model, state_dict: dict) -> dict:
    """Drop buffers whose shape differs from the rebuilt model.

    Read-only consumers never use ``center`` (SSL-only training state), and a
    fine-tune checkpoint may have been written while resizing the embedding
    head. Returns ``state_dict`` unchanged (same object) when nothing is
    dropped.
    """
    buffers = dict(model.named_buffers())
    kept: dict[str, Any] = {}
    dropped = False
    for key, value in state_dict.items():
        current = buffers.get(key)
        if (
            current is not None
            and isinstance(value, torch.Tensor)
            and current.shape != value.shape
        ):
            dropped = True
            continue
        kept[key] = value
    return kept if dropped else state_dict


def _reject_backbone_mismatch(
    model, state_dict: dict, architecture: CheckpointArchitecture
) -> None:
    """Fail loudly when the checkpoint's backbone does not fit the model.

    ``strict=False`` hides missing/unexpected keys, so a wrong model name (for
    example a ref-script checkpoint that records no config) would otherwise load
    a partly random backbone or die on an opaque size-mismatch error. Stateless
    backbones (test doubles) are skipped.
    """
    expected = {
        key: value
        for key, value in model.state_dict().items()
        if key.startswith("backbone.")
    }
    if not expected:
        return
    provided = {
        key: value for key, value in state_dict.items() if key.startswith("backbone.")
    }
    missing = sorted(set(expected) - set(provided))
    unexpected = sorted(set(provided) - set(expected))
    mismatched = sorted(
        key
        for key in set(expected) & set(provided)
        if expected[key].shape != provided[key].shape
    )
    if not (missing or unexpected or mismatched):
        return
    if architecture.model_name_from_metadata:
        hint = (
            "the checkpoint records that model name and it takes precedence over "
            "--model-name, so the metadata and the weights disagree"
        )
    else:
        hint = "the checkpoint records no model name; pass the correct --model-name"
    raise ValueError(
        f"Checkpoint backbone does not fit '{architecture.model_name}': "
        f"{len(missing)} missing, {len(unexpected)} unexpected, "
        f"{len(mismatched)} shape-mismatched backbone tensor(s) "
        f"(e.g. {(missing + unexpected + mismatched)[0]}); {hint}."
    )


def resolve_register_layout(
    checkpoint: dict, state_dict: dict, native_backbone: Any
) -> tuple[int, int]:
    """Return ``(actual_count, added_count)`` for the selected encoder state.

    The recorded count is read only from ``config.register_tokens``: ``args``
    records the invoking option and may be ``None``/``0`` even when the saved
    architecture has registers. The native probe has already been validated by
    the encoder constructor, so this function reads its attributes instead of
    duplicating the unsupported-backbone/no-CLS error.
    """
    reject_noncanonical_register_keys(state_dict)
    native = native_register_count(native_backbone)
    hidden = int(getattr(native_backbone, "num_features", 0))
    cfg = checkpoint_config(checkpoint)
    label = cfg.get("model_name") or _legacy_args(checkpoint).get("model_name") or "the checkpoint"
    recorded = recorded_register_count(checkpoint)
    tensor = state_dict.get("backbone.reg_token")
    shape = tuple(tensor.shape) if hasattr(tensor, "shape") else None

    def reject(reason: str) -> None:
        raise ValueError(f"Checkpoint register layout is invalid: {reason}.")

    if not has_class_token(native_backbone):
        if native > 0:  # pragma: no cover - the constructor rejects this first
            reject(f"{label} has native registers but no CLS token")
        if recorded not in (None, 0):
            reject(f"{label} has no CLS token but records register_tokens={recorded}")
        if tensor is not None:
            reject(f"{label} has no CLS token but stores a register tensor")
        return (0, 0)

    if native > 0:
        native_tensor = getattr(native_backbone, "reg_token", None)
        expected = (
            tuple(native_tensor.shape)
            if hasattr(native_tensor, "shape")
            else (1, native, hidden)
        )
        if recorded is not None and recorded != native:
            reject(
                f"{label} natively has {native} register tokens but records "
                f"register_tokens={recorded}"
            )
        if tensor is None or shape != expected:
            reject(
                f"{label} natively has {native} register tokens but the selected "
                f"state holds reg_token {shape} instead of {expected}"
            )
        return (native, 0)

    if recorded in (None, 0):
        if tensor is not None:
            reject(
                f"{label} natively has no register tokens and records "
                f"register_tokens={recorded} but stores reg_token {shape}"
            )
        return (0, 0)
    if recorded == 4:
        expected = (1, 4, hidden)
        if tensor is None or shape != expected:
            reject(
                f"{label} records register_tokens=4 but the selected state holds "
                f"reg_token {shape} instead of {expected}"
            )
        return (4, 4)
    reject(f"{label} records unsupported register_tokens={recorded}")
    raise AssertionError  # pragma: no cover - reject() always raises


def load_checkpoint_encoder(
    checkpoint: dict,
    architecture: CheckpointArchitecture,
    *,
    image_size: int,
    allow_position_resample: bool = False,
) -> tuple[Any, CheckpointArchitecture]:
    """Rebuild a read-only encoder from a resolved checkpoint architecture.

    The selected state is pre-scanned for non-canonical register keys before
    any model exists, an RNG-isolated ``pretrained=False`` native encoder
    resolves the register layout, and that encoder is reused unless four
    registers must be added. The returned architecture carries both counts so
    every read-only consumer loads the same verified layout.

    ``allow_position_resample`` opts into G0: when the requested size differs
    from the size the stored absolute positions were trained at, only their
    separable 2-D lattice is bicubically interpolated once and the policy is
    recorded on ``encoder.position_identity``. Without it, a non-native request
    keeps the previous rejection.
    """
    from otuformer.utils.position import POSITION_ATTR

    state_dict = normalize_legacy_projector_keys(architecture.state_dict)
    reject_noncanonical_register_keys(state_dict)
    with preserved_rng():
        native = OTUFormerEncoder(
            model_name=architecture.model_name,
            out_dim=architecture.embedding_dim,
            return_patch_tokens=True,
            img_size=image_size,
            pretrained=False,
        )
        actual, added = resolve_register_layout(
            checkpoint, state_dict, native.backbone
        )
        if added:
            encoder = OTUFormerEncoder(
                model_name=architecture.model_name,
                out_dim=architecture.embedding_dim,
                return_patch_tokens=True,
                img_size=image_size,
                pretrained=False,
                reg_tokens=4,
            )
        else:
            encoder = native
        resolved = architecture._replace(
            actual_register_tokens=actual, added_register_tokens=added
        )
        if allow_position_resample:
            state_dict, identity = _adapt_loaded_positions(
                encoder=encoder,
                checkpoint=checkpoint,
                state_dict=state_dict,
                image_size=image_size,
            )
            if identity is not None:
                setattr(encoder, POSITION_ATTR, identity)
            if identity is not None and state_dict is not architecture.state_dict:
                resolved = resolved._replace(state_dict=state_dict)
        cfg = checkpoint.get("config") if isinstance(checkpoint, dict) else None
        contract = cfg.get("cls_feature_contract") if isinstance(cfg, dict) else None
        fused_width = None
        if isinstance(contract, dict):
            if "cls_feature_schema_version" in contract:
                raise ValueError(
                    "Checkpoint config carries a legacy versioned CLS feature "
                    "contract; regenerate or retrain the readout before reusing it."
                )
            from otuformer.vision.features import ClsFeatureContract

            parsed = ClsFeatureContract.from_json(contract)
            if parsed.representations:
                fused_width = int(parsed.representations[0].channels)
        if fused_width is not None and fused_width != int(encoder.backbone.num_features):
            from otuformer.utils.checkpoint import ARCFACE_EMBEDDING_HEAD
            from otuformer.vision.model import ArcFaceEmbeddingHead, ProjectionHead

            if getattr(resolved, "embedding_head", None) == ARCFACE_EMBEDDING_HEAD:
                encoder.projector = ArcFaceEmbeddingHead(
                    fused_width, resolved.embedding_dim
                )
            else:
                key = "projector.net.0.weight"
                normalized = normalize_legacy_projector_keys(state_dict)
                hidden = int(normalized[key].shape[0]) if key in normalized else 512
                encoder.projector = ProjectionHead(
                    fused_width, hidden, resolved.embedding_dim
                )
        apply_checkpoint_weights(
            encoder, resolved, projector_input_width=fused_width
        )
    return encoder, resolved



class FinalCLSEncoder(torch.nn.Module):
    """A backbone-only encoder for the final-CLS product.

    It exposes the same readout every final-CLS consumer uses: the final
    normalized token sequence's index 0. There is no projector, classifier or
    SSL-only buffer, so no consumer can mistake a random head for a trained one.
    """

    def __init__(self, backbone: Any, *, model_name: str, image_size: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.model_name = str(model_name)
        self.image_size = int(image_size)
        self.return_patch_tokens = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.backbone.forward_features(images)
        if isinstance(features, dict):
            features = features["x"]
        return features[:, 0]


def build_final_cls_payload(
    encoder: Any,
    *,
    config: dict,
    feature_contract: dict,
    adaptation: dict,
    source: dict,
) -> dict:
    """Serialize a selected backbone as the final-CLS encoder product.

    The payload is validated with the same reader-side rules before it is
    returned, so a producer cannot write an envelope its own loader rejects.
    """
    from otuformer.constants import FINAL_CLS_ENCODER_FORMAT

    backbone = getattr(encoder, "backbone", encoder)
    width = int(getattr(backbone, "num_features", 0))
    if int(feature_contract["width"]) != width:
        raise ValueError(
            f"feature_contract.width {feature_contract['width']} disagrees with "
            f"the selected backbone width {width}"
        )
    state: dict[str, Any] = {}
    for key, value in backbone.state_dict().items():
        if not isinstance(value, torch.Tensor):
            raise ValueError(
                f"backbone state {key!r} is {type(value).__name__}, not a tensor"
            )
        state[f"backbone.{key}"] = value.detach().to("cpu").clone()
    payload = {
        "format": FINAL_CLS_ENCODER_FORMAT,
        "backbone_state_dict": state,
        "config": dict(config),
        "feature_contract": dict(feature_contract),
        "adaptation": dict(adaptation),
        "source": dict(source),
    }
    validate_final_cls_payload(payload)
    return payload


def _materialized_lattice(
    backbone: Any, *, image_size: int, positions: torch.Tensor, identity: dict
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Verify the stored absolute lattice is already the file's own grid."""
    patch_embed = getattr(backbone, "patch_embed", None)
    patch_size = getattr(patch_embed, "patch_size", None)
    if patch_size is None:
        raise ValueError(
            "the final-CLS encoder stores positions but its backbone declares no "
            "patch size; the positional lattice cannot be verified"
        )
    patch_hw = (
        (int(patch_size), int(patch_size))
        if isinstance(patch_size, int)
        else tuple(int(value) for value in patch_size)
    )
    target_hw = (int(image_size), int(image_size))
    if target_hw[0] % patch_hw[0] or target_hw[1] % patch_hw[1]:
        raise ValueError(
            f"final-CLS encoder image_size {image_size} is not a whole number of "
            f"{patch_hw[0]}x{patch_hw[1]} patches"
        )
    grid = (target_hw[0] // patch_hw[0], target_hw[1] // patch_hw[1])
    if list(identity["target_grid_hw"]) != [grid[0], grid[1]]:
        raise ValueError(
            "final-CLS encoder config.position_identity target grid "
            f"{identity['target_grid_hw']} disagrees with the {grid} lattice of "
            f"image_size {image_size}"
        )
    prefix = int(getattr(backbone, "num_prefix_tokens", 0))
    if int(identity["prefix_tokens"]) != prefix:
        raise ValueError(
            "final-CLS encoder config.position_identity prefix_tokens "
            f"{identity['prefix_tokens']} disagrees with the constructed backbone "
            f"prefix count {prefix}"
        )
    rows = int(positions.shape[1])
    expected = grid[0] * grid[1] + (
        prefix if identity["prefix_layout"] == "embedded" else 0
    )
    if rows != expected:
        raise ValueError(
            f"final-CLS encoder stores {rows} positional row(s) but the "
            f"{grid[0]}x{grid[1]} lattice with prefix_layout "
            f"{identity['prefix_layout']!r} needs {expected}"
        )
    return target_hw, grid


def load_final_cls_encoder(payload: dict) -> torch.nn.Module:
    """Rebuild the backbone-only final-CLS encoder from a validated payload.

    No file path is read and no teacher/student branch is inferred: the
    constructor identity comes only from ``config``. A materialized position
    lattice is declared for its own grid and installed unchanged, so reloading
    never interpolates the stored positions a second time.
    """
    from otuformer.constants import FINAL_CLS_ENCODER_FORMAT
    from otuformer.utils.position import (
        POSITION_ATTR,
        _declare_target_lattice,
    )

    if payload.get("format") != FINAL_CLS_ENCODER_FORMAT:
        raise ValueError(
            f"not a final-CLS encoder payload: format {payload.get('format')!r}"
        )
    validated = validate_final_cls_payload(payload)
    config = validated["config"]
    state = validated["backbone_state_dict"]
    if config["added_register_tokens"] not in (0, 4):
        raise ValueError(
            "final-CLS encoder config.added_register_tokens must be 0 or 4, got "
            f"{config['added_register_tokens']!r}"
        )
    width = int(validated["feature_contract"]["width"])
    with preserved_rng():
        native = OTUFormerEncoder(
            model_name=config["model_name"],
            out_dim=width,
            return_patch_tokens=False,
            img_size=int(config["image_size"]),
            pretrained=False,
        )
        actual, added = resolve_register_layout(payload, state, native.backbone)
        if (
            actual != int(config["register_tokens"])
            or added != int(config["added_register_tokens"])
        ):
            raise ValueError(
                "final-CLS encoder register layout disagrees with its config: "
                f"resolved {actual} token(s) with {added} added, config records "
                f"{config['register_tokens']} with {config['added_register_tokens']} added"
            )
        if added:
            native = OTUFormerEncoder(
                model_name=config["model_name"],
                out_dim=width,
                return_patch_tokens=False,
                img_size=int(config["image_size"]),
                pretrained=False,
                reg_tokens=4,
            )
        encoder = native
        expected = {
            f"backbone.{key}": value
            for key, value in encoder.backbone.state_dict().items()
        }
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        mismatched = sorted(
            key
            for key in set(expected) & set(state)
            if tuple(expected[key].shape) != tuple(state[key].shape)
        )
        if missing or unexpected or mismatched:
            detail = (missing + unexpected + mismatched)[0]
            raise ValueError(
                "final-CLS encoder backbone state disagrees with its config: "
                f"{len(missing)} missing, {len(unexpected)} unexpected, "
                f"{len(mismatched)} shape-mismatched tensor(s) (e.g. {detail})"
            )
        positions = state.get("backbone.pos_embed")
        if positions is not None:
            identity = config["position_identity"]
            target_hw, grid = _materialized_lattice(
                encoder.backbone,
                image_size=int(config["image_size"]),
                positions=positions,
                identity=identity,
            )
            # Declare the file's own lattice before loading, so timm's resampler
            # is a no-op and the stored tensor is installed byte-for-byte.
            _declare_target_lattice(encoder.backbone, target_hw, grid)
        encoder.backbone.load_state_dict(
            {key[len("backbone."):]: value for key, value in state.items()},
            strict=True,
        )
        if positions is not None:
            setattr(encoder, POSITION_ATTR, dict(config["position_identity"]))
    result = FinalCLSEncoder(
        encoder.backbone,
        model_name=config["model_name"],
        image_size=int(config["image_size"]),
    )
    if positions is not None:
        setattr(result, POSITION_ATTR, dict(config["position_identity"]))
    return result


def _adapt_loaded_positions(
    *,
    encoder: Any,
    checkpoint: dict,
    state_dict: dict,
    image_size: int,
) -> tuple[dict, dict[str, object] | None]:
    """Install the checkpoint's native positions, adapt them, rebind the state."""
    from otuformer.utils.position import adapt_absolute_position, resolve_native_input_hw
    from otuformer.utils.size import resolve_training_image_size

    positions = state_dict.get("backbone.pos_embed")
    if not isinstance(positions, torch.Tensor):
        return state_dict, None
    backbone = encoder.backbone
    patch_size = getattr(getattr(backbone, "patch_embed", None), "patch_size", None)
    if patch_size is None:
        raise ValueError(
            "checkpoint stores a positional embedding but the backbone declares "
            "no patch size; the positional layout cannot be verified"
        )
    patch_hw = (
        (patch_size, patch_size)
        if isinstance(patch_size, int)
        else tuple(int(value) for value in patch_size)
    )
    target_hw = (int(image_size), int(image_size))
    native_hw = resolve_native_input_hw(
        pos_tokens=int(positions.shape[1]),
        prefix_tokens=int(backbone.num_prefix_tokens),
        patch_hw=patch_hw,
        recorded_size=resolve_training_image_size(checkpoint),
    )
    if native_hw != target_hw:
        with torch.no_grad():
            backbone.pos_embed = torch.nn.Parameter(
                positions.detach().clone(),
                requires_grad=bool(backbone.pos_embed.requires_grad),
            )
    identity = adapt_absolute_position(
        encoder, native_input_hw=native_hw, target_input_hw=target_hw
    )
    if native_hw != target_hw:
        state_dict = {
            **state_dict,
            "backbone.pos_embed": backbone.pos_embed.detach().clone(),
        }
    return state_dict, identity


def assert_complete_projector(state_dict: dict, projector: torch.nn.Module) -> None:
    """Reject partial saved heads before permissive encoder loading.

    Historical backbone-only files keep their existing fallback. Once a head
    has saved tensors, every parameter must fit the selected inference layout.
    """
    state = normalize_legacy_projector_keys(state_dict)
    provided = {key: value for key, value in state.items() if key.startswith("projector.")}
    if not provided:
        return
    expected = {f"projector.{key}": value for key, value in projector.state_dict().items()}
    missing = sorted(set(expected) - set(provided))
    unexpected = sorted(set(provided) - set(expected))
    mismatched = sorted(
        key for key in set(expected) & set(provided)
        if not isinstance(provided[key], torch.Tensor)
        or provided[key].shape != expected[key].shape
    )
    if missing or unexpected or mismatched:
        raise ValueError(
            "Checkpoint projector is incomplete or incompatible with the selected head: "
            f"{len(missing)} missing, {len(unexpected)} unexpected, "
            f"{len(mismatched)} shape-mismatched tensor(s) "
            f"(e.g. {(missing + unexpected + mismatched)[0]})."
        )


def apply_checkpoint_weights(
    model, architecture: CheckpointArchitecture, *, projector_input_width: int | None = None
) -> None:
    """Install the checkpoint's embedding head on ``model`` and load its weights."""
    if architecture.embedding_head == ARCFACE_EMBEDDING_HEAD:
        width = (
            int(projector_input_width)
            if projector_input_width is not None
            else model.backbone.num_features
        )
        model.projector = ArcFaceEmbeddingHead(
            width, architecture.embedding_dim
        )
    state_dict = _drop_incompatible_buffers(
        model, normalize_legacy_projector_keys(architecture.state_dict)
    )
    _reject_backbone_mismatch(model, state_dict, architecture)
    if architecture.ssl_identity is None and any(
        key.startswith("projector.") for key in state_dict
    ):
        assert_complete_projector(state_dict, model.projector)
    model.load_state_dict(state_dict, strict=False)
