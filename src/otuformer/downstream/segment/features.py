"""Frozen segment feature sources: online SSl checkpoints and completed caches.

One source serves discovery, fitting and prediction. Online encoding runs the
shared verified RGB loader, geometry and :class:`SpatialFeatureForward`; a
completed spatial product is consumed through its sealed ``base`` views only.
Descriptor identity (checkpoint content, branch, complete block, norm, grid,
positional policy, product) is what makes two runs comparable, and any mismatch
fails before a caller can mutate an output.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch

from ...constants import IMAGENET_MEAN, IMAGENET_STD
from ...data.provenance import canonical_digest, read_verified_bytes, snapshot_bytes
from ...data.records import FileSnapshot
from ...utils.checkpoint import (
    load_checkpoint_bytes,
    resolve_checkpoint,
)
from ...vision.checkpoint import load_checkpoint_encoder
from ...utils.device import resolve_device
from ...utils.position import NATIVE_POLICY, encoder_position_identity
from ...utils.size import resolve_training_image_size, validate_input_size
from ...vision.features import (
    SpatialFeatureForward,
    capture_attention_keys,
    resolve_block_preset,
    resolve_feature_contract,
    resolve_feature_layers,
)
from ...vision.geometry import (
    GeometryOp,
    apply_geometry,
    evaluation_view_ops,
    normalize_tensor,
    patch_support,
    pixel_support,
)
from .inputs import SegmentInputError
from .records import (
    PreparedSegmentView,
    SegmentGrid,
    SegmentRow,
    ViewRequest,
)

__all__ = [
    "FEATURE_SOURCES",
    "SegmentFeatureError",
    "FEATURE_CONTRACT_KEYS",
    "SegmentFeatureSource",
    "feature_contract",
    "prepare_source",
]

FEATURE_SOURCES = ("block-grid", "attention-k")
FEATURE_BRANCHES = ("teacher", "student")
AUGMENTATIONS = ("none", "conservative", "native")

#: plan-proposal native-scale augmentation: crop at the inference tile scale.
NATIVE_AUGMENTATION = {
    "profile": "native-v1",
    "crop_scale_range": [0.6, 1.0],
    "hflip_probability": 0.5,
    "vflip_probability": 0.5,
}

#: plan-proposal conservative augmentation: whole-specimen preserving, seeded.
CONSERVATIVE_AUGMENTATION = {
    "profile": "conservative-v1",
    "hflip_probability": 0.5,
    "vflip_probability": 0.5,
    "brightness_range": [0.9, 1.1],
    "contrast_range": [0.9, 1.1],
    "saturation_range": [0.9, 1.1],
    "hue": "none",
    "crop": "none",
    "rotation": "none",
}

#: Numeric feature contract: these must match for a head to be reusable. Source
#: provenance (mode, product id) is recorded but never restricts inference.
FEATURE_CONTRACT_KEYS = (
    "checkpoint_sha256",
    "branch",
    "model_name",
    "layer",
    "norm",
    "input_hw",
    "patch_hw",
    "grid_hw",
    "position",
)
_IDENTITY_KEYS = (
    "mode",
    "checkpoint_sha256",
    "branch",
    "model_name",
    "layer",
    "norm",
    "input_hw",
    "patch_hw",
    "grid_hw",
    "position",
    "product_id",
)


from ...vision.spatial_source import (
    SpatialFeatureError,
    SpatialSource,
    prepare_spatial_source,
)

SegmentFeatureError = SpatialFeatureError


@dataclass(frozen=True)
class _Prepared:
    encoder: torch.nn.Module
    contract: Any
    forward: SpatialFeatureForward
    device: torch.device



def block_names(source: "SegmentFeatureSource") -> list[str]:
    """Ordered transformer block names of the loaded backbone, e.g. blocks.11."""
    encoder = source._prepared.encoder if source._prepared is not None else None
    if encoder is None:
        raise SegmentFeatureError("tuned blocks require an online encoder")
    from ...vision.features import _backbone

    backbone = _backbone(encoder)
    blocks = getattr(backbone, "blocks", None)
    if blocks is None:
        raise SegmentFeatureError("the backbone exposes no transformer blocks")
    return [f"blocks.{index}" for index in range(len(blocks))]


def tuned_blocks_state(source: "SegmentFeatureSource", count: int) -> dict[str, dict]:
    """Current weights of the last `count` blocks, detached to CPU."""
    names = block_names(source)[-int(count):] if int(count) else []
    encoder = source._prepared.encoder
    state: dict[str, dict] = {}
    for name in names:
        module = encoder.backbone.get_submodule(name) if hasattr(encoder, "backbone") else None
        if module is None:
            from ...vision.features import get_module_by_name

            module = get_module_by_name(encoder.backbone, name)
        state[name] = {
            key: value.detach().cpu().clone() for key, value in module.state_dict().items()
        }
    return state


def set_tuned_blocks(source: "SegmentFeatureSource", tuned: Mapping[str, Mapping]) -> None:
    """Load saved tuned block weights into the online encoder."""
    if source._prepared is None:
        raise SegmentFeatureError("tuned blocks require an online encoder")
    if not tuned:
        return
    from ...vision.features import get_module_by_name

    for name, state in tuned.items():
        module = get_module_by_name(source._prepared.encoder.backbone, name)
        module.load_state_dict(dict(state))


def tuned_digest(tuned: Mapping[str, Mapping]) -> str:
    """Stable digest of the tuned-block tensors for artifact identity."""
    import hashlib

    hasher = hashlib.sha256()
    for name in sorted(tuned):
        hasher.update(name.encode("utf-8"))
        for key in sorted(tuned[name]):
            hasher.update(key.encode("utf-8"))
            tensor = tuned[name][key]
            hasher.update(bytes(str(tuple(tensor.shape)), "utf-8"))
            hasher.update(tensor.detach().cpu().numpy().tobytes())
    return hasher.hexdigest()


class SegmentFeatureSource(SpatialSource):
    """Semantic compatibility facade over the shared spatial source."""

    def _apply_photometric(self, image: Any, rng: random.Random) -> Any:
        return _photometric(image, rng)


def _photometric(image: Any, rng: random.Random) -> Any:
    """Seeded brightness/contrast/saturation on RGB only (never on targets)."""
    from PIL import ImageEnhance

    low, high = CONSERVATIVE_AUGMENTATION["brightness_range"]
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(low, high))
    low, high = CONSERVATIVE_AUGMENTATION["contrast_range"]
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(low, high))
    low, high = CONSERVATIVE_AUGMENTATION["saturation_range"]
    return ImageEnhance.Color(image).enhance(rng.uniform(low, high))


def _validated_rect(
    rect: tuple[int, int, int, int] | None, width: int, height: int
) -> tuple[int, int, int, int]:
    if rect is None:
        return (0, 0, int(width), int(height))
    if not isinstance(rect, (tuple, list)) or len(rect) != 4:
        raise SegmentFeatureError("source_rect must be (x0, y0, x1, y1)")
    x0, y0, x1, y1 = (int(value) for value in rect)
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise SegmentFeatureError(
            f"source_rect {(x0, y0, x1, y1)} is not inside {width}x{height}"
        )
    return (x0, y0, x1, y1)


def feature_contract(identity: Mapping[str, Any]) -> dict[str, Any]:
    """The comparable part of a feature identity.

    Current semantic identities compare every current field except provenance
    (mode/product_id); legacy discover identities keep their historical subset.
    """
    if "layers" in identity and "layer" not in identity:
        from .model_io import validate_segment_feature

        normalized = validate_segment_feature(identity)
        return {
            key: value
            for key, value in normalized.items()
            if key not in ("mode", "product_id")
        }
    return {key: identity.get(key) for key in FEATURE_CONTRACT_KEYS}


def _expected_mismatches(
    identity: Mapping[str, object], expected: Mapping[str, object]
) -> list[str]:
    problems: list[str] = []
    for key in _IDENTITY_KEYS:
        if key in expected and key in identity and expected[key] != identity[key]:
            problems.append(f"{key}: stored {expected[key]!r} != actual {identity[key]!r}")
    return problems


def _validate_semantic_expected(
    expected: Mapping[str, object] | None,
) -> dict[str, Any] | None:
    if expected is None:
        return None
    from .model_io import validate_segment_feature

    try:
        return validate_segment_feature(expected)
    except ValueError as exc:
        raise SegmentFeatureError(
            f"expected feature identity is not the complete current schema: {exc}"
        ) from exc


def _semantic_expected_problems(
    stored: Mapping[str, Any], expected: Mapping[str, Any]
) -> list[str]:
    problems: list[str] = []
    for key, value in expected.items():
        if key in ("mode", "product_id"):
            continue
        if stored.get(key) != value:
            problems.append(f"{key}: stored {stored.get(key)!r} != expected {value!r}")
    return problems


def _resolve_semantic_layers(
    backbone: torch.nn.Module,
    layer: str | None,
    layer_preset: str | None,
    expected: Mapping[str, Any] | None,
) -> tuple[tuple[str, ...], str | None]:
    if layer is not None and not isinstance(layer, str):
        raise SegmentFeatureError("feature layers must be text or omitted")
    layer_text = layer if isinstance(layer, str) and layer.strip() else None
    if layer_preset is not None:
        if not isinstance(layer_preset, str) or not layer_preset.strip():
            raise SegmentFeatureError("feature layer preset must be non-empty text")
        if layer_text is not None:
            raise SegmentFeatureError(
                "feature layers and feature layer preset are mutually exclusive"
            )
    if layer_text is None and layer_preset is None:
        if expected is not None:
            if expected["source_preset"] is not None:
                layer_preset = str(expected["source_preset"])
            else:
                layer_text = ",".join(str(path) for path in expected["layers"])
        else:
            layer_preset = "last"
    if layer_preset is not None:
        try:
            depth = len(getattr(backbone, "blocks", ()))
            resolved = resolve_block_preset(layer_preset, depth)
        except ValueError as exc:
            raise SegmentFeatureError(str(exc)) from exc
        return tuple(resolved), str(layer_preset)
    try:
        resolved = resolve_feature_layers(backbone, layer_text)
    except ValueError as exc:
        raise SegmentFeatureError(str(exc)) from exc
    return tuple(resolved), None


def _semantic_identity(
    *,
    mode: str,
    product_id: str | None,
    checkpoint_sha256: object,
    branch: object,
    model_name: object,
    source_preset: str | None,
    layers: Sequence[str],
    contract: Any,
    width_by_path: Mapping[str, int],
    norm: str,
    register_tokens: object,
    added_register_tokens: object,
) -> dict[str, Any]:
    from .model_io import validate_segment_feature

    grid_hw = (
        int(contract.input_hw[0]) // int(contract.patch_hw[0]),
        int(contract.input_hw[1]) // int(contract.patch_hw[1]),
    )
    identity: dict[str, object] = {
        "mode": mode,
        "product_id": product_id,
        "checkpoint_sha256": checkpoint_sha256,
        "branch": branch,
        "model_name": model_name,
        "source_preset": source_preset,
        "layers": list(layers),
        "source_widths": [int(width_by_path[path]) for path in layers],
        "norm": norm,
        "norm_module": contract.norm_module,
        "epsilon": contract.epsilon,
        "l2": contract.l2,
        "norm_order": contract.norm_order,
        "l2_order": contract.l2_order,
        "input_hw": [int(contract.input_hw[0]), int(contract.input_hw[1])],
        "patch_hw": [int(contract.patch_hw[0]), int(contract.patch_hw[1])],
        "grid_hw": [grid_hw[0], grid_hw[1]],
        "position": contract.position,
        "normalization": dict(contract.normalization),
        "prefix_tokens": int(contract.prefix_tokens),
        "register_tokens": register_tokens,
        "added_register_tokens": added_register_tokens,
        "eval_transform": "whole-specimen-pad",
    }
    try:
        return validate_segment_feature(identity)
    except ValueError as exc:
        raise SegmentFeatureError(
            f"segment feature identity does not match the current format: {exc}"
        ) from exc


def prepare_source(
    *,
    checkpoint: Path | None = None,
    spatial_input: Path | None = None,
    branch: str = "teacher",
    layer: str | None = None,
    feature_norm: str = "backbone",
    extract_size: int | str | None = "auto",
    device: str = "auto",
    expected: Mapping[str, object] | None = None,
    purpose: str = "discover",
    layer_preset: str | None = None,
) -> SegmentFeatureSource:
    """Verify and open one semantic feature source via the shared preparation owner."""
    if purpose not in ("discover", "semantic", "regions"):
        raise SegmentFeatureError(
            f"unknown feature source purpose {purpose!r}; expected discover, semantic or regions"
        )
    if (checkpoint is None) == (spatial_input is None):
        raise SegmentFeatureError(
            "exactly one of a checkpoint or a completed spatial product is required"
        )
    if branch not in FEATURE_BRANCHES:
        raise SegmentFeatureError(
            f"unknown feature branch {branch!r}; expected {FEATURE_BRANCHES}"
        )
    if feature_norm not in ("backbone", "none"):
        raise SegmentFeatureError(
            f"unknown feature norm {feature_norm!r}; expected 'backbone' or 'none'"
        )
    if layer is not None and not isinstance(layer, str):
        raise SegmentFeatureError("feature layers must be text or omitted")
    expected_norm = (
        _validate_semantic_expected(expected)
        if purpose in ("semantic", "regions")
        else None
    )
    semantic_cached = spatial_input is not None and purpose in ("semantic", "regions")
    try:
        source = prepare_spatial_source(
            checkpoint=checkpoint,
            spatial_input=spatial_input,
            branch=branch,
            layer=None if semantic_cached else layer,
            feature_norm=feature_norm,
            extract_size=extract_size,
            device=device,
            expected=None if semantic_cached else (
                expected_norm if expected_norm is not None else expected
            ),
            purpose=purpose,
            layer_preset=None if semantic_cached else layer_preset,
        )
    except SpatialFeatureError as exc:
        if purpose in ("semantic", "regions") and "per-layer block grids only" in str(exc):
            fusion_label = "region discovery" if purpose == "regions" else "segmentation"
            raise SegmentFeatureError(
                f"{fusion_label} consumes per-layer block grids only; "
                "fused spatial products are unsupported"
            ) from exc
        raise
    source.__class__ = SegmentFeatureSource
    if purpose == "discover":
        source.identity = {key: source.identity.get(key) for key in _IDENTITY_KEYS}
        return source
    if spatial_input is not None:
        _validate_semantic_cached_source(
            source,
            Path(spatial_input),
            layer=layer,
            feature_norm=feature_norm,
            expected=expected_norm,
            layer_preset=layer_preset,
            purpose=purpose,
        )
        return source
    contract = source.contract
    width_by_path = {
        str(layer_spec.path): int(layer_spec.channels)
        for layer_spec in contract.layers
    }
    identity = _semantic_identity(
        mode="checkpoint",
        product_id=None,
        checkpoint_sha256=source.identity.get("checkpoint_sha256"),
        branch=source.identity.get("branch"),
        model_name=source.identity.get("model_name"),
        source_preset=source.source_preset,
        layers=source.layers,
        contract=contract,
        width_by_path=width_by_path,
        norm=feature_norm,
        register_tokens=source.identity.get("register_tokens"),
        added_register_tokens=source.identity.get("added_register_tokens"),
    )
    if expected_norm is not None:
        problems = _semantic_expected_problems(identity, expected_norm)
        if problems:
            source.close()
            raise SegmentFeatureError(
                "the checkpoint does not match the fitted feature contract: "
                + "; ".join(problems)
            )
    source.identity = identity
    return source


def _validate_semantic_cached_source(
    source: SegmentFeatureSource,
    path: Path,
    *,
    layer: str | None,
    feature_norm: str,
    expected: Mapping[str, object] | None,
    layer_preset: str | None,
    purpose: str,
) -> None:
    import json

    fusion_label = "region discovery" if purpose == "regions" else "segmentation"
    eval_label = "region discovery" if purpose == "regions" else "semantic fusion"
    contract = source._reader.contract
    if contract.aggregation != "per-layer" or list(
        contract.representation_paths
    ) != list(contract.layer_paths):
        source.close()
        raise SegmentFeatureError(
            f"{fusion_label} consumes per-layer block grids only; "
            "fused spatial products are unsupported"
        )
    try:
        record = json.loads((path / "run_provenance.json").read_text(encoding="utf-8"))
        effective = record.get("effective") if isinstance(record, Mapping) else None
        transform = effective.get("eval_transform") if isinstance(effective, Mapping) else None
    except (OSError, ValueError, TypeError):
        transform = None
    if not isinstance(transform, str) or not transform:
        source.close()
        raise SegmentFeatureError(
            f"{eval_label} requires recorded eval_transform=whole-specimen-pad; "
            "product metadata is missing; re-extract features"
        )
    if transform != "whole-specimen-pad":
        source.close()
        raise SegmentFeatureError(
            f"{eval_label} requires eval_transform=whole-specimen-pad; "
            f"product records {transform}; re-extract features"
        )
    metadata = contract.model_identity if isinstance(contract.model_identity, Mapping) else {}
    architecture = metadata.get("architecture")
    if not isinstance(architecture, str) or not architecture.strip():
        source.close()
        raise SegmentFeatureError(
            "the spatial product architecture metadata is missing; re-extract features"
        )
    recorded_register = metadata.get("register_tokens")
    added_register = metadata.get("added_register_tokens")
    if (
        isinstance(recorded_register, bool)
        or not isinstance(recorded_register, int)
        or recorded_register < 0
        or isinstance(added_register, bool)
        or not isinstance(added_register, int)
        or added_register not in (0, 4)
    ):
        source.close()
        raise SegmentFeatureError(
            "the spatial product register metadata is missing or invalid; re-extract features"
        )
    from ...utils.checkpoint import preserved_rng

    probe = None
    backbone = None
    blocks = None
    probe_patch: tuple[int, int] | None = None
    prefix = -1
    registers = -1
    width = -1
    resolved_layers: tuple[str, ...] = ()
    preset: str | None = None
    with preserved_rng(), torch.device("cpu"):
        try:
            from ...vision.model import OTUFormerEncoder, native_register_count

            kwargs: dict[str, Any] = {
                "model_name": architecture,
                "img_size": int(contract.input_hw[0]),
                "pretrained": False,
            }
            if added_register == 4:
                kwargs["reg_tokens"] = 4
            try:
                probe = OTUFormerEncoder(**kwargs)
            except Exception as exc:  # noqa: BLE001
                raise SegmentFeatureError(
                    "the spatial product architecture is unavailable or "
                    f"inconsistent: {exc}"
                ) from exc
            backbone = probe.backbone
            blocks = getattr(backbone, "blocks", None)
            if blocks is None or not hasattr(blocks, "__len__") or len(blocks) == 0:
                raise SegmentFeatureError(
                    "the spatial product architecture exposes no transformer blocks"
                )
            width = int(
                getattr(backbone, "num_features", 0)
                or getattr(backbone, "embed_dim", 0)
            )
            if width <= 0:
                raise SegmentFeatureError(
                    "the spatial product architecture exposes no channel width"
                )
            patch_embed = getattr(backbone, "patch_embed", None)
            patch_size = getattr(patch_embed, "patch_size", None)
            if patch_size is None:
                raise SegmentFeatureError(
                    "the spatial product architecture exposes no patch size"
                )
            if isinstance(patch_size, int):
                probe_patch = (int(patch_size), int(patch_size))
            else:
                values = tuple(int(value) for value in patch_size)
                if len(values) != 2:
                    raise SegmentFeatureError(
                        "the spatial product architecture reports an unsupported patch size"
                    )
                probe_patch = values
            prefix = int(getattr(backbone, "num_prefix_tokens", -1))
            registers = int(native_register_count(backbone))
            resolved_layers, preset = _resolve_semantic_layers(
                backbone, layer, layer_preset, expected
            )
        finally:
            del blocks
            del backbone
            del probe
    contract_patch = (int(contract.patch_hw[0]), int(contract.patch_hw[1]))
    if probe_patch != contract_patch:
        source.close()
        raise SegmentFeatureError(
            f"the spatial product patch size {contract_patch} does not match "
            f"the architecture patch size {probe_patch}; re-extract features"
        )
    for layer_spec in contract.layers:
        if int(layer_spec.channels) != width:
            source.close()
            raise SegmentFeatureError(
                f"the spatial product channel width {int(layer_spec.channels)} "
                f"does not match the architecture width {width}"
            )
    if prefix != int(contract.prefix_tokens):
        source.close()
        raise SegmentFeatureError(
            f"the spatial product prefix token count {int(contract.prefix_tokens)} "
            f"does not match the architecture prefix count {prefix}"
        )
    if registers != recorded_register:
        source.close()
        raise SegmentFeatureError(
            f"the spatial product register metadata records {recorded_register} "
            f"token(s) but the architecture has {registers}"
        )
    paths = list(contract.layer_paths)
    for path_name in resolved_layers:
        if path_name not in paths:
            source.close()
            raise SegmentFeatureError(
                f"the spatial product stores {paths}, not {path_name!r}; re-extract features"
            )
    width_by_path = {
        str(layer_spec.path): int(layer_spec.channels)
        for layer_spec in contract.layers
    }
    identity = _semantic_identity(
        mode="spatial-product",
        product_id=source._reader.product_id,
        checkpoint_sha256=metadata.get("checkpoint_sha256"),
        branch=metadata.get("weight_source"),
        model_name=metadata.get("architecture"),
        source_preset=preset,
        layers=resolved_layers,
        contract=contract,
        width_by_path=width_by_path,
        norm=feature_norm,
        register_tokens=int(recorded_register),
        added_register_tokens=int(added_register),
    )
    if expected is not None:
        problems = _semantic_expected_problems(identity, expected)
        if problems:
            source.close()
            raise SegmentFeatureError(
                "the spatial product does not match the fitted feature contract: "
                + "; ".join(problems)
            )
    source.identity = identity
    source.layers = tuple(resolved_layers)
    source.layer = resolved_layers[0]
    source.source_preset = preset
    source.source_widths = tuple(int(width_by_path[name]) for name in resolved_layers)
    source.purpose = purpose


def cache_training_source(
    source: SegmentFeatureSource, rows: Sequence[SegmentRow], *,
    cache_dir: Path, batch_size: int, num_workers: int,
    phase_callback=None,
    purpose: str | None = None,
) -> SegmentFeatureSource:
    """Seal deterministic base views with the standard spatial writer."""
    import time
    from ...spatial.storage import SpatialWriter
    from ...spatial.records import SpatialSample
    from ...spatial.extractor import _base_view_views, publish_spatial_run

    resolved_purpose = purpose or getattr(source, "purpose", "discover")
    if resolved_purpose not in ("discover", "semantic"):
        raise SegmentFeatureError(
            f"unknown feature source purpose {resolved_purpose!r}"
        )
    semantic = resolved_purpose == "semantic"
    started = time.monotonic()
    identity = dict(source.identity)
    if not Path(cache_dir).exists():
        writer = SpatialWriter(
            Path(cache_dir), contract=source.contract, layout="per-image",
            samples=[SpatialSample(r.image_key, r.image_sha256, r.width, r.height) for r in rows],
        )
        for grid in source.iter_grids(rows, feature_source="block-grid", batch_size=batch_size, num_workers=num_workers):
            descriptors = (
                grid.layer_descriptors
                if grid.layer_descriptors is not None
                else (grid.descriptors,)
            )
            if len(descriptors) != len(source.layers):
                raise SegmentFeatureError(
                    "encoded source layers do not match the selected feature layers"
                )
            by_path = {
                path: tensor
                for path, tensor in zip(source.layers, descriptors)
            }
            outputs = [
                by_path[path].permute(1, 2, 0).numpy()[None]
                for path in source.contract.representation_paths
            ]
            writer.write(_base_view_views(grid, grid.trace, source.contract, outputs, 0))
        writer.finish()
        if phase_callback is not None:
            phase_callback("manifest_written")
        record: dict[str, Any] = {"status": "completed"}
        if semantic:
            record["effective"] = {"eval_transform": "whole-specimen-pad"}
        publish_spatial_run(Path(cache_dir), record, include_log=False)
        if phase_callback is not None:
            phase_callback("provenance_written")
    if semantic:
        selector: dict[str, Any] = {}
        if source.source_preset is not None:
            selector["layer_preset"] = source.source_preset
        else:
            selector["layer"] = ",".join(source.layers)
        cached = prepare_source(
            spatial_input=Path(cache_dir),
            branch=source.branch,
            feature_norm=source.norm,
            expected=identity,
            purpose="semantic",
            **selector,
        )
    else:
        cached = prepare_source(
            spatial_input=Path(cache_dir),
            branch=source.branch,
            layer=source.layer,
            feature_norm=source.norm,
        )
    try:
        cached._reader.verify_logical_id()
        if list(cached._reader.image_keys) != [r.image_key for r in rows]:
            raise ValueError("training cache selected inventory differs")
        for row in rows:
            sample = cached._reader.sample_identity(row.image_key)
            if sample["image_sha256"] != row.image_sha256 or (sample["width"], sample["height"]) != (row.width, row.height):
                raise ValueError("training cache image identity differs")
        if feature_contract(cached.identity) != feature_contract(identity):
            raise ValueError("training cache feature contract differs")
        cached.identity = identity
        cached.execution = {"version": 1, "mode": "auto-spatial-cache", "cache_path": str(cache_dir),
                            "product_id": cached._reader.product_id, "extraction_seconds": time.monotonic() - started}
    except BaseException:
        cached.close()
        raise
    source.close()
    return cached

def grid_identity_digest(identity: Mapping[str, object]) -> str:
    return canonical_digest(dict(identity))
