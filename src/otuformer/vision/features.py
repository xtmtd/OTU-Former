"""Verified complete-block ViT feature grids.

This module owns the narrow, importable feature-reading contract: module
lookup/listing, the resolved :class:`FeatureContract`, one tensor-returning
forward that yields the requested complete block outputs, and bilinear sampling
of a grid at view-edge coordinates.

It never imports ``vision.cam``, the CLI or the trainer, and it never detaches,
enters ``inference_mode`` or changes the model's mode/RNG state: CAM needs its
own gradient path and callers own the execution context.

Tap semantics: for block ``i`` the recorded grid is the tensor returned by
``backbone.blocks[i](tokens)`` — after that complete module's residual and
internal normalizations, before any next block or the final ``backbone.norm``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from ..constants import (
    CLS_FEATURE_SCHEMA_VERSION,
    CLS_READOUT_AGGREGATIONS,
    CLS_READOUT_PRESETS,
    FEATURE_AGGREGATION_CHOICES,
    FEATURE_NORM_CHOICES,
    FEATURE_ORDER_CHOICES,
    PATCH_TARGET_PRESETS,
    SPATIAL_FUSED_PRODUCT_SCHEMA_VERSION,
    SPATIAL_PER_LAYER_PRODUCT_SCHEMA_VERSION,
)
from ..utils.position import validate_position_identity

#: Fields that identify the resolved backbone final norm module.
NORM_MODULE_FIELDS = frozenset({"path", "qualname"})

__all__ = [
    "ClsReadoutChoice",
    "ClsReadoutContract",
    "ClsRepresentationSpec",
    "FeatureContract",
    "FeaturePipeline",
    "CLSFeatureForward",
    "resolve_cls_readout_choice",
    "resolve_cls_readout_contract",
    "LayerSpec",
    "RepresentationSpec",
    "SpatialFeatureForward",
    "aggregate_feature_tensors",
    "cls_feature_contract_sha256",
    "resolve_cls_feature_contract",
    "resolve_feature_pipeline",
    "resolve_representations",
    "capture_attention_keys",
    "cls_attention_grid",
    "cls_attention_weights",
    "describe_feature_layers",
    "get_module_by_name",
    "resolve_feature_contract",
    "resolve_feature_layers",
    "sample_grid_features",
]


@dataclass(frozen=True)
class LayerSpec:
    """One verified complete-block output."""

    path: str
    block_index: int
    grid_hw: tuple[int, int]
    channels: int

    def to_json(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "block_index": self.block_index,
            "grid_hw": [int(self.grid_hw[0]), int(self.grid_hw[1])],
            "channels": int(self.channels),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "LayerSpec":
        _require_keys(payload, {"path", "block_index", "grid_hw", "channels"}, "layer")
        grid = _positive_pair(payload["grid_hw"], "layer grid_hw")
        path = payload["path"]
        if not isinstance(path, str) or not path:
            raise ValueError(f"layer path must be a non-empty string, got {path!r}")
        block_index = _exact_int(payload["block_index"], "layer block_index")
        # The stored pair is what a reader uses to locate the grid; a mismatch
        # between the path and its index would name a layer the product does not
        # hold, so it is checked instead of trusted.
        if path != f"blocks.{block_index}":
            raise ValueError(
                f"layer path {path!r} does not match block_index {block_index}"
            )
        channels = _exact_int(payload["channels"], "layer channels")
        if channels <= 0:
            raise ValueError(f"layer channels must be positive, got {channels}")
        return cls(
            path=path,
            block_index=block_index,
            grid_hw=grid,
            channels=channels,
        )


@dataclass(frozen=True)
class RepresentationSpec:
    """One exported feature output, identified independently of its sources.

    A per-layer output names one real block; a fused output names ``concat`` or
    ``mean`` and lists the ordered real sources it was built from. Fused
    representations never pretend to be a block of the backbone, so they carry no
    block index, and spatial descriptors carry the output grid while CLS
    descriptors omit it. Aggregation, normalization positions and the final-norm
    identity belong to the enclosing contract, not to this descriptor.
    """

    id: str
    sources: tuple[str, ...]
    channels: int
    grid_hw: tuple[int, int] | None = None
    channel_slices: tuple[tuple[int, int], ...] | None = None

    @property
    def fused(self) -> bool:
        return len(self.sources) > 1

    def to_json(self, *, spatial: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": self.id, "sources": list(self.sources)}
        if spatial:
            payload["grid_hw"] = (
                None
                if self.grid_hw is None
                else [int(self.grid_hw[0]), int(self.grid_hw[1])]
            )
        payload["channels"] = int(self.channels)
        payload["channel_slices"] = (
            None
            if self.channel_slices is None
            else [[int(start), int(stop)] for start, stop in self.channel_slices]
        )
        return payload

    @classmethod
    def from_json(
        cls, payload: Mapping[str, Any], *, spatial: bool = True
    ) -> "RepresentationSpec":
        fields = {"id", "sources", "channels", "channel_slices"}
        if spatial:
            fields.add("grid_hw")
        _require_keys(payload, fields, "representation")
        identifier = payload["id"]
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(
                f"representation id must be a non-empty string, got {identifier!r}"
            )
        sources = payload["sources"]
        if not isinstance(sources, (list, tuple)) or not sources:
            raise ValueError(
                f"representation {identifier!r} must name at least one source"
            )
        resolved_sources: list[str] = []
        for source in sources:
            if not isinstance(source, str) or not source:
                raise ValueError(
                    f"representation {identifier!r} has an unusable source {source!r}"
                )
            if source in resolved_sources:
                raise ValueError(
                    f"representation {identifier!r} repeats source {source!r}"
                )
            resolved_sources.append(source)
        channels = _exact_int(payload["channels"], "representation channels")
        if channels <= 0:
            raise ValueError(
                f"representation {identifier!r} channels must be positive, got {channels}"
            )
        grid_hw = None
        if spatial:
            raw_grid = payload["grid_hw"]
            grid_hw = None if raw_grid is None else _positive_pair(raw_grid, "grid_hw")
        raw_slices = payload["channel_slices"]
        channel_slices = None
        if raw_slices is not None:
            if not isinstance(raw_slices, (list, tuple)) or not raw_slices:
                raise ValueError(
                    f"representation {identifier!r} channel_slices must be null or a "
                    "non-empty list of [start, stop] pairs"
                )
            pairs = []
            for item in raw_slices:
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    raise ValueError(
                        f"representation {identifier!r} channel slice {item!r} is "
                        "not a [start, stop] pair"
                    )
                start = _exact_int(item[0], "channel slice start")
                stop = _exact_int(item[1], "channel slice stop")
                if start < 0 or stop <= start:
                    raise ValueError(
                        f"representation {identifier!r} channel slice "
                        f"{item!r} is not a positive interval"
                    )
                pairs.append((start, stop))
            channel_slices = tuple(pairs)
        spec = cls(
            id=identifier,
            sources=tuple(resolved_sources),
            channels=channels,
            grid_hw=grid_hw,
            channel_slices=channel_slices,
        )
        spec._validate(spatial=spatial)
        return spec

    def _validate(self, *, spatial: bool) -> None:
        if self.fused:
            if self.id not in ("concat", "mean"):
                raise ValueError(
                    f"a fused representation is named 'concat' or 'mean', not "
                    f"{self.id!r}"
                )
        elif self.id != self.sources[0]:
            raise ValueError(
                f"per-layer representation id {self.id!r} must equal its source "
                f"{self.sources[0]!r}"
            )
        if spatial and self.grid_hw is None:
            raise ValueError(f"spatial representation {self.id!r} needs a grid_hw")
        if not spatial and self.grid_hw is not None:
            raise ValueError(
                f"CLS representation {self.id!r} does not carry a spatial grid"
            )
        if self.channel_slices is None:
            if self.fused and self.id == "concat":
                raise ValueError("a concat representation needs channel slices")
            return
        if not self.fused:
            raise ValueError(
                f"representation {self.id!r} is not fused and cannot carry channel slices"
            )
        if self.id != "concat":
            raise ValueError(
                f"only a concat representation carries channel slices, not {self.id!r}"
            )
        if len(self.channel_slices) != len(self.sources):
            raise ValueError(
                f"representation {self.id!r} needs one channel slice per source"
            )
        expected = 0
        for start, stop in self.channel_slices:
            if start != expected:
                raise ValueError(
                    f"representation {self.id!r} channel slices must tile the output "
                    f"width from 0, got {self.channel_slices}"
                )
            expected = stop
        if expected != self.channels:
            raise ValueError(
                f"representation {self.id!r} channel slices end at {expected} but "
                f"declare {self.channels} channel(s)"
            )


@dataclass(frozen=True)
class FeatureContract:
    """Everything a stored grid needs to be interpreted without the model.

    ``norm_module`` records the resolved backbone-relative module path and the
    fully qualified Python class when ``norm`` is ``backbone``; it is ``None``
    when norm is ``none``. Round-tripping that identity is what lets a reader
    refuse a graph or artifact whose normalization is not the stored one.
    """

    layers: tuple[LayerSpec, ...]
    input_hw: tuple[int, int]
    patch_hw: tuple[int, int]
    prefix_tokens: int
    norm: str
    norm_module: dict[str, str] | None
    l2: bool
    epsilon: float
    normalization: dict[str, Any]
    model_identity: dict[str, Any]
    position: dict[str, Any] | None = None
    aggregation: str = "per-layer"
    norm_order: str = "per-layer"
    l2_order: str = "per-layer"
    representations: tuple[RepresentationSpec, ...] | None = None
    kind: str = "spatial"
    cls_feature_schema_version: int | None = None

    def __post_init__(self) -> None:
        if self.aggregation not in FEATURE_AGGREGATION_CHOICES:
            raise ValueError(
                f"feature contract aggregation must be one of "
                f"{FEATURE_AGGREGATION_CHOICES}, got {self.aggregation!r}"
            )
        for name, value in (
            ("norm_order", self.norm_order),
            ("l2_order", self.l2_order),
        ):
            if value not in FEATURE_ORDER_CHOICES:
                raise ValueError(
                    f"feature contract {name} must be one of {FEATURE_ORDER_CHOICES}, "
                    f"got {value!r}"
                )
        if self.norm_order == "after-aggregation" and self.norm != "backbone":
            raise ValueError(
                "backbone normalization after aggregation needs an applied backbone norm"
            )
        if self.norm_order == "after-aggregation" and self.aggregation != "mean":
            raise ValueError(
                "backbone normalization after aggregation is only valid for a mean "
                "representation; concat changes the fixed norm width"
            )
        if self.l2_order == "after-aggregation" and not self.l2:
            raise ValueError(
                "L2 normalization after aggregation needs an enabled L2 step"
            )
        if self.representations is not None:
            self._validate_representations(self.representations)

    def _validate_representations(
        self, representations: tuple[RepresentationSpec, ...]
    ) -> None:
        if not representations:
            raise ValueError("a feature contract must declare at least one output")
        if len({item.id for item in representations}) != len(representations):
            raise ValueError("a feature contract repeats an output representation id")
        source_paths = self.layer_paths
        spatial = self.kind != "cls"
        if self.aggregation == "per-layer":
            if tuple(item.id for item in representations) != source_paths:
                raise ValueError(
                    "per-layer outputs must name the requested sources in order, got "
                    f"{tuple(item.id for item in representations)!r}"
                )
        elif len(representations) != 1 or representations[0].id != self.aggregation:
            raise ValueError(
                f"{self.aggregation} aggregation needs exactly one output named "
                f"{self.aggregation!r}"
            )
        width = {layer.path: int(layer.channels) for layer in self.layers}
        for item in representations:
            if tuple(sorted(item.sources)) != tuple(sorted(source_paths)) and (
                item.fused or self.aggregation != "per-layer"
            ):
                raise ValueError(
                    f"representation {item.id!r} sources {item.sources!r} do not "
                    f"match the contract sources {source_paths!r}"
                )
            if item.id in width and int(item.channels) != width[item.id]:
                raise ValueError(
                    f"representation {item.id!r} width {item.channels} does not match "
                    f"its source width {width[item.id]}"
                )
            if item.fused:
                widths = [width[source] for source in item.sources]
                expected = sum(widths) if item.id == "concat" else widths[0]
                if item.id == "mean" and len(set(widths)) != 1:
                    raise ValueError(
                        "a mean representation needs equal source widths, got "
                        f"{widths}"
                    )
                if int(item.channels) != expected:
                    raise ValueError(
                        f"representation {item.id!r} width {item.channels} does not "
                        f"match its sources ({expected})"
                    )
            grid = None if self.kind == "cls" else self._lattice()
            if spatial and item.grid_hw != grid:
                raise ValueError(
                    f"representation {item.id!r} grid {item.grid_hw} does not match "
                    f"the contract lattice {grid}"
                )

    def _lattice(self) -> tuple[int, int]:
        return (
            self.input_hw[0] // self.patch_hw[0],
            self.input_hw[1] // self.patch_hw[1],
        )

    @property
    def layer_paths(self) -> tuple[str, ...]:
        return tuple(layer.path for layer in self.layers)

    @property
    def representation_paths(self) -> tuple[str, ...]:
        """Output identities: the stored/exported arrays a consumer iterates."""
        if self.representations is not None:
            return tuple(item.id for item in self.representations)
        return self.layer_paths

    def representation(self, identifier: str) -> RepresentationSpec:
        for item in self.representations or ():
            if item.id == identifier:
                return item
        for layer in () if self.representations is not None else self.layers:
            if layer.path == identifier:
                return RepresentationSpec(
                    id=layer.path,
                    sources=(layer.path,),
                    channels=int(layer.channels),
                    grid_hw=None if self.kind == "cls" else tuple(layer.grid_hw),
                )
        raise ValueError(f"{identifier!r} is not an output of this feature contract")

    def to_json(self, *, version: int | None = None) -> dict[str, Any]:
        """Serialize the spatial contract; version 1 keeps the legacy payload."""
        selected = self.product_version if version is None else int(version)
        payload = self._shared_json()
        if selected == SPATIAL_PER_LAYER_PRODUCT_SCHEMA_VERSION:
            if self.aggregation != "per-layer":
                raise ValueError(
                    f"a {self.aggregation} representation is not a version-1 product"
                )
            return payload
        if selected != SPATIAL_FUSED_PRODUCT_SCHEMA_VERSION:
            raise ValueError(f"unsupported feature contract version {selected}")
        payload.update(
            {
                "aggregation": self.aggregation,
                "norm_order": self.norm_order,
                "l2_order": self.l2_order,
                "representations": [
                    item.to_json() for item in self._resolved_representations()
                ],
            }
        )
        return payload

    def to_cls_json(self) -> dict[str, Any]:
        """Serialize the CLS feature contract: fixed version-1 feature schema."""
        payload = self._shared_json()
        payload.update(
            {
                "kind": "cls",
                "cls_feature_schema_version": int(
                    self.cls_feature_schema_version or 0
                ),
                "aggregation": self.aggregation,
                "norm_order": self.norm_order,
                "l2_order": self.l2_order,
                "representations": [
                    item.to_json(spatial=False)
                    for item in self._resolved_representations()
                ],
            }
        )
        return payload

    @property
    def product_version(self) -> int:
        """The spatial product version this contract is written as."""
        return (
            SPATIAL_FUSED_PRODUCT_SCHEMA_VERSION
            if self.aggregation != "per-layer"
            else SPATIAL_PER_LAYER_PRODUCT_SCHEMA_VERSION
        )

    def _resolved_representations(self) -> tuple[RepresentationSpec, ...]:
        if self.representations is not None:
            return self.representations
        return tuple(
            RepresentationSpec(
                id=layer.path,
                sources=(layer.path,),
                channels=int(layer.channels),
                grid_hw=None if self.kind == "cls" else tuple(layer.grid_hw),
            )
            for layer in self.layers
        )

    def _shared_json(self) -> dict[str, Any]:
        payload = {
            "layers": [layer.to_json() for layer in self.layers],
            "input_hw": [int(self.input_hw[0]), int(self.input_hw[1])],
            "patch_hw": [int(self.patch_hw[0]), int(self.patch_hw[1])],
            "prefix_tokens": int(self.prefix_tokens),
            "norm": self.norm,
            "norm_module": None if self.norm_module is None else dict(self.norm_module),
            "l2": bool(self.l2),
            "epsilon": float(self.epsilon),
            "normalization": dict(self.normalization),
            "model_identity": dict(self.model_identity),
        }
        # Legacy products omit the field entirely; only a recorded policy is
        # written, so an absent field never implies a cross-size equivalence.
        if self.position is not None:
            payload["position"] = dict(self.position)
        return payload

    @classmethod
    def from_json(
        cls, payload: Mapping[str, Any], *, version: int | None = None, kind: str = "spatial"
    ) -> "FeatureContract":
        """Parse a spatial (or, with ``kind='cls'``, a CLS feature) contract."""
        cls_kind = kind == "cls"
        payload = dict(payload)
        if cls_kind:
            if payload.get("kind") != "cls":
                raise ValueError("a CLS feature contract must declare kind 'cls'")
            declared = payload.get("cls_feature_schema_version")
            if isinstance(declared, bool) or declared != 1:
                raise ValueError(
                    f"unsupported CLS feature schema version {declared!r}; this "
                    "build implements version 1"
                )
            for name in ("kind", "cls_feature_schema_version"):
                payload.pop(name)
            version = SPATIAL_FUSED_PRODUCT_SCHEMA_VERSION
        if "aggregation" in payload or "kind" in payload:
            selected = (
                SPATIAL_FUSED_PRODUCT_SCHEMA_VERSION if version is None else int(version)
            )
        else:
            selected = (
                SPATIAL_PER_LAYER_PRODUCT_SCHEMA_VERSION if version is None else int(version)
            )
        if selected not in (
            SPATIAL_PER_LAYER_PRODUCT_SCHEMA_VERSION,
            SPATIAL_FUSED_PRODUCT_SCHEMA_VERSION,
        ):
            raise ValueError(f"unsupported feature contract version {selected}")
        extension: dict[str, Any] = {}
        if selected == SPATIAL_FUSED_PRODUCT_SCHEMA_VERSION:
            for name in ("aggregation", "norm_order", "l2_order", "representations"):
                if name not in payload:
                    raise ValueError(
                        f"feature contract version 2 is missing field {name!r}"
                    )
                extension[name] = payload.pop(name)
        else:
            extra = {
                "aggregation",
                "norm_order",
                "l2_order",
                "representations",
                "kind",
                "cls_feature_schema_version",
            } & set(payload)
            if extra:
                raise ValueError(
                    "feature contract version 1 cannot carry "
                    f"{', '.join(sorted(extra))}"
                )
        position = payload.pop("position", None)
        if position is not None:
            position = validate_position_identity(position)
        _require_keys(
            payload,
            {
                "layers",
                "input_hw",
                "patch_hw",
                "prefix_tokens",
                "norm",
                "norm_module",
                "l2",
                "epsilon",
                "normalization",
                "model_identity",
            },
            "feature contract",
        )
        input_hw = _positive_pair(payload["input_hw"], "feature contract input_hw")
        patch_hw = _positive_pair(payload["patch_hw"], "feature contract patch_hw")
        if input_hw[0] % patch_hw[0] or input_hw[1] % patch_hw[1]:
            raise ValueError(
                f"patch {patch_hw} does not tile the input canvas {input_hw}"
            )
        grid_hw = (input_hw[0] // patch_hw[0], input_hw[1] // patch_hw[1])
        prefix_tokens = _exact_int(
            payload["prefix_tokens"], "feature contract prefix_tokens"
        )
        if prefix_tokens < 0:
            raise ValueError(
                f"feature contract prefix_tokens must be non-negative, got "
                f"{prefix_tokens}"
            )
        norm = payload["norm"]
        if norm not in FEATURE_NORM_CHOICES:
            raise ValueError(
                f"feature contract norm must be one of {FEATURE_NORM_CHOICES}, "
                f"got {norm!r}"
            )
        if not isinstance(payload["l2"], bool):
            # ``bool("false")`` is True, so a string must not decide L2.
            raise ValueError(
                f"feature contract l2 must be a Boolean, got {payload['l2']!r}"
            )
        epsilon = payload["epsilon"]
        if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
            raise ValueError(
                f"feature contract epsilon must be a number, got {epsilon!r}"
            )
        if not math.isfinite(float(epsilon)) or float(epsilon) <= 0.0:
            raise ValueError(
                f"feature contract epsilon must be finite and positive, got {epsilon!r}"
            )
        norm_module = payload["norm_module"]
        if norm_module is not None:
            if not isinstance(norm_module, Mapping):
                raise ValueError("feature contract norm_module must be a mapping")
            if set(norm_module) != NORM_MODULE_FIELDS:
                raise ValueError(
                    "feature contract norm_module must hold exactly "
                    f"{sorted(NORM_MODULE_FIELDS)}, got {sorted(norm_module)}"
                )
            for field, value in norm_module.items():
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"feature contract norm_module {field!r} must be a "
                        f"non-empty string, got {value!r}"
                    )
            norm_module = dict(norm_module)
            if norm == "none":
                # ``none`` means no module is applied, so recording one contradicts
                # the representation it describes.
                raise ValueError(
                    "feature contract norm 'none' must not record a norm_module"
                )
        elif norm == "backbone":
            # ``norm="backbone"`` means "apply this resolved module"; without its
            # identity the stored representation cannot be reproduced.
            raise ValueError(
                "feature contract norm 'backbone' needs the resolved norm_module"
            )
        normalization = payload["normalization"]
        model_identity = payload["model_identity"]
        for name, value in (
            ("normalization", normalization),
            ("model_identity", model_identity),
        ):
            if not isinstance(value, Mapping):
                raise ValueError(f"feature contract {name} must be a mapping")
        layers = tuple(LayerSpec.from_json(item) for item in payload["layers"])
        if not layers:
            raise ValueError("feature contract must declare at least one layer")
        if len({layer.path for layer in layers}) != len(layers):
            raise ValueError("feature contract repeats a layer path")
        for layer in layers:
            if layer.grid_hw != grid_hw:
                raise ValueError(
                    f"layer {layer.path!r} grid {layer.grid_hw} does not match the "
                    f"input/patch lattice {grid_hw}"
                )
        aggregation = "per-layer"
        norm_order = "per-layer"
        l2_order = "per-layer"
        representations = resolve_representations(
            [layer.path for layer in layers],
            [int(layer.channels) for layer in layers],
            aggregation="per-layer",
            grid_hw=None if cls_kind else grid_hw,
        )
        if selected == SPATIAL_FUSED_PRODUCT_SCHEMA_VERSION:
            aggregation = extension["aggregation"]
            norm_order = extension["norm_order"]
            l2_order = extension["l2_order"]
            raw_representations = extension["representations"]
            if not isinstance(raw_representations, (list, tuple)):
                raise ValueError("feature contract representations must be a list")
            representations = tuple(
                RepresentationSpec.from_json(item, spatial=not cls_kind)
                for item in raw_representations
            )
        return cls(
            layers=layers,
            input_hw=input_hw,
            patch_hw=patch_hw,
            prefix_tokens=prefix_tokens,
            norm=str(norm),
            norm_module=norm_module,
            l2=bool(payload["l2"]),
            epsilon=float(epsilon),
            normalization=dict(normalization),
            model_identity=dict(model_identity),
            position=position,
            aggregation=str(aggregation),
            norm_order=str(norm_order),
            l2_order=str(l2_order),
            representations=representations,
            kind="cls" if cls_kind else "spatial",
            cls_feature_schema_version=1 if cls_kind else None,
        )

    @classmethod
    def from_cls_json(cls, payload: Mapping[str, Any]) -> "FeatureContract":
        """Parse the CLS feature contract; the shared parser owns the rules."""
        return cls.from_json(payload, kind="cls")


def _exact_int(value: Any, what: str) -> int:
    """Accept only a real integer, never a float or a string that coerces."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be an integer, got {value!r}")
    return int(value)


def _positive_pair(value: Any, what: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{what} must have two entries, got {value!r}")
    first, second = (_exact_int(item, what) for item in value)
    if first <= 0 or second <= 0:
        raise ValueError(f"{what} must be positive, got {value!r}")
    return (first, second)


def _require_keys(payload: Mapping[str, Any], required: set[str], what: str) -> None:
    """Reject unexpected or missing fields instead of guessing a meaning."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"{what} must be a mapping")
    missing = required - set(payload)
    unexpected = set(payload) - required
    if missing:
        raise ValueError(f"{what} is missing field(s): {', '.join(sorted(missing))}")
    if unexpected:
        raise ValueError(
            f"{what} has unexpected field(s): {', '.join(sorted(unexpected))}"
        )


def get_module_by_name(model: torch.nn.Module, name: str) -> torch.nn.Module:
    """Resolve a dotted backbone-relative module path.

    Numeric segments index sequences, so ``blocks.5`` addresses a block. The
    lookup is shared: :mod:`otuformer.vision.cam` delegates here.
    """
    module = model
    for attr in name.split("."):
        if attr.isdigit():
            index = int(attr)
            try:
                module = module[index]
            except Exception as exc:  # noqa: BLE001 - resolved as one lookup error
                raise AttributeError(
                    f"module {type(module).__name__!r} has no index {attr!r}"
                ) from exc
            continue
        if isinstance(module, torch.nn.ModuleDict) and attr in module:
            module = module[attr]
            continue
        if not hasattr(module, attr):
            raise AttributeError(
                f"module {type(module).__name__!r} has no attribute {attr!r}"
            )
        module = getattr(module, attr)
    return module


def _backbone(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "backbone", model)


def _blocks(backbone: torch.nn.Module) -> Sequence[torch.nn.Module]:
    blocks = getattr(backbone, "blocks", None)
    if blocks is None or not hasattr(blocks, "__len__") or len(blocks) == 0:
        raise ValueError(
            "spatial feature reading needs a standard ViT backbone with a "
            "non-empty 'blocks' sequence"
        )
    return blocks


def _block_index(backbone: torch.nn.Module, module: torch.nn.Module) -> int | None:
    for index, block in enumerate(_blocks(backbone)):
        if block is module:
            return index
    return None


def describe_feature_layers(backbone: torch.nn.Module) -> list[dict[str, Any]]:
    """List every module path and mark the spatial-eligible complete blocks.

    Mirrors CAM's dump convention (dotted backbone-relative paths) so
    ``--dump-model-structure`` can reuse one report. Only direct children of
    ``backbone.blocks`` are eligible; internal submodules are listed but marked
    ineligible because a spatial grid is a complete block output.
    """
    backbone = _backbone(backbone)
    rows: list[dict[str, Any]] = []
    for name, module in backbone.named_modules():
        index = _block_index(backbone, module) if name.count(".") == 1 else None
        eligible = index is not None and name == f"blocks.{index}"
        rows.append(
            {
                "path": name or "<root>",
                "module_class": f"{type(module).__module__}.{type(module).__qualname__}",
                "parameter_count": sum(
                    parameter.numel() for parameter in module.parameters()
                ),
                "spatial_eligible": bool(eligible),
                "embedding_eligible": bool(eligible and getattr(backbone, "cls_token", None) is not None),
                "block_index": index if eligible else None,
            }
        )
    return rows


def write_model_layers(path: Path, backbone: torch.nn.Module) -> Path:
    """Write checkpoint discovery for embedding and spatial extraction."""
    lines = [
        "# Named modules for --feature-layers",
        "# Format: <name>\\t<class>\\t<spatial-eligible>\\t<embedding-cls-eligible>",
    ]
    for row in describe_feature_layers(backbone):
        lines.append(
            f"{row['path']}\\t{row['module_class'].rsplit('.', 1)[-1]}"
            f"\\t{'yes' if row['spatial_eligible'] else ''}"
            f"\\t{'yes' if row['embedding_eligible'] else ''}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def embedding_block_tokens(
    backbone: torch.nn.Module, images: torch.Tensor, path: str
) -> torch.Tensor:
    """Read one full block through the native forward, retaining its CLS token."""
    captured: list[torch.Tensor] = []
    block = get_module_by_name(backbone, path)
    handle = block.register_forward_hook(
        lambda _module, _inputs, output: captured.append(output)
    )
    try:
        backbone.forward_features(images)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise ValueError(f"feature layer {path!r} must run exactly once")
    norm, _ = _norm_module(backbone, "backbone")
    return norm(captured[0]) if norm is not None else captured[0]


def resolve_feature_layers(
    backbone: torch.nn.Module, text: str | None
) -> tuple[str, ...]:
    """Resolve the requested complete-block paths, preserving request order.

    Omitted (``None`` or an empty string) means the final complete block. Empty
    entries, duplicates, malformed lists, unknown paths and non-block modules
    fail before any forward.
    """
    backbone = _backbone(backbone)
    _blocks(backbone)
    if text is None or (isinstance(text, str) and not text.strip()):
        last = len(_blocks(backbone)) - 1
        return (f"blocks.{last}",)

    if not isinstance(text, str):
        raise ValueError(f"feature layer list must be text, got {type(text).__name__}")
    entries = [entry.strip() for entry in text.split(",")]
    if any(entry == "" for entry in entries):
        raise ValueError(
            f"feature layer list has an empty entry: {text!r}; "
            "use a comma-separated list such as 'blocks.5,blocks.11'"
        )
    resolved: list[str] = []
    for entry in entries:
        if entry in resolved:
            raise ValueError(f"feature layer {entry!r} is requested twice")
        try:
            module = get_module_by_name(backbone, entry)
        except AttributeError as exc:
            raise ValueError(f"unknown feature layer {entry!r}: {exc}") from exc
        if _block_index(backbone, module) is None:
            raise ValueError(
                f"feature layer {entry!r} is not a complete transformer block; "
                "spatial v1 accepts only 'blocks.<index>' paths"
            )
        resolved.append(entry)
    return tuple(resolved)


PATCH_BLOCK_PRESETS = PATCH_TARGET_PRESETS
"""Named ordered complete-block source selections shared by consumers."""


def resolve_block_preset(preset: str, depth: int) -> tuple[str, ...]:
    """Resolve a named layer preset to ordered complete-block paths.

    A preset names source identity only. Each caller still captures those
    blocks in its own forward and owns prefix removal, normalization and
    aggregation.
    """
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        raise ValueError(
            f"backbone depth must be a positive integer, got {depth!r}"
        )
    if preset not in PATCH_BLOCK_PRESETS:
        raise ValueError(
            f"unknown layer preset {preset!r}; choose from: "
            f"{', '.join(PATCH_BLOCK_PRESETS)}"
        )
    if preset == "last":
        return (f"blocks.{depth - 1}",)
    if depth < 4:
        raise ValueError(
            f"layer preset {preset!r} needs at least 4 transformer blocks, "
            f"but the backbone has {depth}"
        )
    if preset == "last4":
        return tuple(f"blocks.{index}" for index in range(depth - 4, depth))
    # distributed4: one-based layers (k * depth + 3) // 4 for k = 1, 2, 3, 4.
    return tuple(f"blocks.{(k * depth + 3) // 4 - 1}" for k in range(1, 5))


def block_indices(paths: Sequence[str]) -> tuple[int, ...]:
    """Read ``blocks.<index>`` paths as zero-based indices, preserving order.

    Only parsing lives here: any order, including non-contiguous sources, is
    valid. Preset ordering and uniqueness belong to ``resolve_block_preset``.
    """
    indices: list[int] = []
    for path in paths:
        if not isinstance(path, str):
            raise ValueError(f"block path must be text, got {path!r}")
        prefix, _, suffix = path.partition(".")
        if prefix != "blocks" or not suffix.isdigit():
            raise ValueError(
                f"invalid block path {path!r}; expected 'blocks.<index>'"
            )
        index = int(suffix)
        if index in indices:
            raise ValueError(f"block path {path!r} is listed twice")
        indices.append(index)
    return tuple(indices)


def _patch_size(backbone: torch.nn.Module) -> tuple[int, int]:
    patch_embed = getattr(backbone, "patch_embed", None)
    if patch_embed is None:
        raise ValueError("spatial feature reading needs a ViT patch embedding")
    if bool(getattr(patch_embed, "dynamic_img_pad", False)):
        raise ValueError(
            "dynamic patch padding is not supported: the patch lattice would "
            "depend on the input size and hidden padding would become pixels"
        )
    size = getattr(patch_embed, "patch_size", None)
    if size is None:
        raise ValueError("patch embedding does not report patch_size")
    if isinstance(size, int):
        return (int(size), int(size))
    values = tuple(int(v) for v in size)
    if len(values) != 2:
        raise ValueError(f"unsupported patch_size {size!r}")
    return values


def _prefix_count(backbone: torch.nn.Module) -> int:
    count = getattr(backbone, "num_prefix_tokens", None)
    if not isinstance(count, int) or count < 0:
        raise ValueError(
            "backbone does not report an integer num_prefix_tokens; the real "
            "prefix/register layout cannot be verified"
        )
    return int(count)


def _norm_module(
    backbone: torch.nn.Module, norm: str
) -> tuple[torch.nn.Module | None, dict[str, str] | None]:
    if norm not in ("backbone", "none"):
        raise ValueError(f"unknown feature norm {norm!r}; expected 'backbone' or 'none'")
    if norm == "none":
        return None, None
    module = getattr(backbone, "norm", None)
    if module is None or not isinstance(module, torch.nn.Module):
        raise ValueError(
            "feature_norm='backbone' requires the backbone's final norm module, "
            "which this backbone does not declare"
        )
    path = None
    for name, candidate in backbone.named_modules():
        if candidate is module:
            path = name
            break
    if path is None:  # pragma: no cover - a declared module is always named
        raise ValueError("the backbone's final norm is not a named submodule")
    if not _normalizes_last_dim(module):
        raise ValueError(
            f"the backbone's final norm ({type(module).__qualname__}) is not a "
            "per-token normalization; spatial v1 will not treat it as one"
        )
    return module, {
        "path": path,
        "qualname": f"{type(module).__module__}.{type(module).__qualname__}",
    }


def _normalizes_last_dim(module: torch.nn.Module) -> bool:
    """True when the module normalizes channels of a ``(B, N, C)`` tensor.

    LayerNorm (timm's fast variant included) normalizes the trailing dimension.
    ``nn.Identity`` and unknown modules are rejected rather than silently
    treated as an identity normalization.
    """
    if isinstance(module, torch.nn.Identity):
        return False
    normalized_shape = getattr(module, "normalized_shape", None)
    if normalized_shape is not None:
        return True
    # timm's fast LayerNorm exposes ``weight`` but not ``normalized_shape``.
    return hasattr(module, "weight") and hasattr(module, "eps")


def resolve_feature_pipeline(
    *,
    aggregation: str = "per-layer",
    norm: str = "backbone",
    norm_order: str | None = None,
    l2: bool = False,
    l2_order: str | None = None,
) -> "FeaturePipeline":
    """Resolve the enabled normalization positions from explicit user input.

    ``None`` means the option was omitted, which is not the same as an explicit
    value: an omitted order for a disabled operation stays inactive, while an
    explicitly supplied one is rejected instead of inventing a meaningless
    distinct identity.
    """
    if aggregation not in FEATURE_AGGREGATION_CHOICES:
        raise ValueError(
            f"feature aggregation must be one of {FEATURE_AGGREGATION_CHOICES}, "
            f"got {aggregation!r}"
        )
    if norm not in FEATURE_NORM_CHOICES:
        raise ValueError(
            f"feature norm must be one of {FEATURE_NORM_CHOICES}, got {norm!r}"
        )
    for name, value in (("norm_order", norm_order), ("l2_order", l2_order)):
        if value is not None and value not in FEATURE_ORDER_CHOICES:
            raise ValueError(
                f"--feature-{'norm' if name == 'norm_order' else 'l2-normalize'}-order "
                f"must be one of {FEATURE_ORDER_CHOICES}, got {value!r}"
            )
    if norm == "none" and norm_order is not None:
        raise ValueError(
            "--feature-norm-order needs --feature-norm backbone; the operation is "
            "disabled, so an explicit order would describe nothing"
        )
    if not l2 and l2_order is not None:
        raise ValueError(
            "--feature-l2-normalize-order needs --feature-l2-normalize; the "
            "operation is disabled, so an explicit order would describe nothing"
        )
    if aggregation == "per-layer" and "after-aggregation" in (norm_order, l2_order):
        raise ValueError(
            "per-layer aggregation has no aggregation stage; use --feature-aggregation "
            "concat or mean with an after-aggregation order"
        )
    if norm_order == "after-aggregation" and aggregation == "concat":
        raise ValueError(
            "backbone normalization after aggregation is only valid for a mean "
            "representation: concat changes the fixed norm width"
        )
    return FeaturePipeline(
        aggregation=str(aggregation),
        norm_order=str(norm_order or "per-layer"),
        l2_order=str(l2_order or "per-layer"),
    )


def resolve_representations(
    sources: Sequence[str],
    channels: Sequence[int],
    *,
    aggregation: str = "per-layer",
    grid_hw: tuple[int, int] | None = None,
) -> tuple[RepresentationSpec, ...]:
    """Resolve the ordered output descriptors for the requested sources.

    Concat/mean need at least two distinct resolved sources; duplicate selection
    cannot satisfy that minimum and is refused here rather than fused into an
    otherwise equivalent-looking product.
    """
    paths = tuple(sources)
    widths = tuple(int(value) for value in channels)
    if not paths:
        raise ValueError("feature selection must resolve at least one source layer")
    if len(paths) != len(widths):
        raise ValueError("each feature source needs exactly one channel width")
    if len(set(paths)) != len(paths):
        raise ValueError(f"duplicate feature source layer(s) in {paths!r}")
    if aggregation not in FEATURE_AGGREGATION_CHOICES:
        raise ValueError(
            f"feature aggregation must be one of {FEATURE_AGGREGATION_CHOICES}, "
            f"got {aggregation!r}"
        )
    if aggregation == "per-layer":
        return tuple(
            RepresentationSpec(
                id=path,
                sources=(path,),
                channels=width,
                grid_hw=grid_hw,
            )
            for path, width in zip(paths, widths)
        )
    if len(paths) < 2:
        raise ValueError(
            f"{aggregation} needs at least two distinct source layers; a single "
            "layer uses per-layer aggregation"
        )
    if aggregation == "mean":
        if len(set(widths)) != 1:
            raise ValueError(
                f"mean needs equal source widths, got {dict(zip(paths, widths))}"
            )
        return (
            RepresentationSpec(
                id="mean",
                sources=paths,
                channels=widths[0],
                grid_hw=grid_hw,
            ),
        )
    slices: list[tuple[int, int]] = []
    start = 0
    for width in widths:
        slices.append((start, start + width))
        start += width
    return (
        RepresentationSpec(
            id="concat",
            sources=paths,
            channels=start,
            grid_hw=grid_hw,
            channel_slices=tuple(slices),
        ),
    )


def aggregate_feature_tensors(
    features: Sequence[torch.Tensor],
    *,
    aggregation: str,
    norm_module: torch.nn.Module | None = None,
    norm_order: str = "per-layer",
    l2: bool = False,
    l2_order: str = "per-layer",
    epsilon: float = 1e-12,
) -> tuple[torch.Tensor, ...]:
    """Apply the approved feature pipeline to one or more source tensors.

    Order: raw vectors -> per-layer backbone norm -> per-layer L2 -> aggregation
    -> aggregate backbone norm -> aggregate L2. The stages act on the final axis
    and no stage is applied twice or silently added.
    """
    tensors = tuple(features)
    if not tensors:
        raise ValueError("feature aggregation needs at least one source tensor")
    if aggregation not in FEATURE_AGGREGATION_CHOICES:
        raise ValueError(
            f"feature aggregation must be one of {FEATURE_AGGREGATION_CHOICES}, "
            f"got {aggregation!r}"
        )
    if len(tensors) < 2 and aggregation != "per-layer":
        raise ValueError(
            f"{aggregation} needs at least two distinct source layers; a single "
            "layer uses per-layer aggregation"
        )
    if norm_order not in FEATURE_ORDER_CHOICES or l2_order not in FEATURE_ORDER_CHOICES:
        raise ValueError(
            f"normalization orders must be one of {FEATURE_ORDER_CHOICES}, got "
            f"{(norm_order, l2_order)!r}"
        )
    if norm_module is None and norm_order != "per-layer":
        raise ValueError("an after-aggregation norm order needs an applied norm module")
    if aggregation == "per-layer" and "after-aggregation" in (norm_order, l2_order):
        raise ValueError("per-layer aggregation has no aggregation stage")
    if norm_order == "after-aggregation" and aggregation != "mean":
        raise ValueError(
            "an after-aggregation norm order is only valid for a mean representation"
        )
    if not l2 and l2_order != "per-layer":
        raise ValueError("an after-aggregation L2 order needs an enabled L2 step")
    base = tensors[0]
    if aggregation == "mean" and len(tensors) < 2:  # pragma: no cover - guarded above
        raise ValueError("mean needs at least two source tensors")
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(
                f"feature sources must be tensors, got {type(tensor).__name__}"
            )
        if aggregation == "mean" and tensor.shape != base.shape:
            raise ValueError(
                f"mean needs equal source shapes, got {base.shape} and {tensor.shape}"
            )
        if aggregation == "concat" and tensor.shape[:-1] != base.shape[:-1]:
            raise ValueError(
                "concat needs matching non-channel shapes, got "
                f"{base.shape} and {tensor.shape}; sources are never aligned implicitly"
            )
        # shortcut: a traced/compiled graph cannot branch on tensor values, so
        # finiteness is checked on the eager path and by export's own parity
        # validation; upgrade if a traced export ever needs the same refusal.
        if not (torch.jit.is_tracing() or torch.compiler.is_compiling()):
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError("feature sources must be finite")
    prepared: list[torch.Tensor] = []
    for tensor in tensors:
        value = tensor
        if norm_module is not None and norm_order == "per-layer":
            value = norm_module(value)
        if l2 and l2_order == "per-layer":
            value = _channel_l2(value, epsilon)
        prepared.append(value)
    if aggregation == "per-layer":
        return tuple(prepared)
    fused = (
        torch.cat(prepared, dim=-1)
        if aggregation == "concat"
        else torch.stack(prepared, dim=0).mean(dim=0)
    )
    if norm_module is not None and norm_order == "after-aggregation":
        _require_norm_width(norm_module, int(fused.shape[-1]))
        fused = norm_module(fused)
    if l2 and l2_order == "after-aggregation":
        fused = _channel_l2(fused, epsilon)
    return (fused,)


def _channel_l2(tensor: torch.Tensor, epsilon: float) -> torch.Tensor:
    norms = torch.linalg.vector_norm(tensor, dim=-1, keepdim=True)
    return tensor / norms.clamp_min(float(epsilon))


def _require_norm_width(module: torch.nn.Module, width: int) -> None:
    shape = getattr(module, "normalized_shape", None)
    if shape is None:
        return
    size = int(shape[-1]) if isinstance(shape, (tuple, list)) else int(shape)
    if size != int(width):
        raise ValueError(
            f"the backbone final norm covers {size} channel(s) and cannot be applied "
            f"to a {width}-channel representation"
        )


@dataclass(frozen=True)
class FeaturePipeline:
    """Resolved aggregation and normalization positions."""

    aggregation: str = "per-layer"
    norm_order: str = "per-layer"
    l2_order: str = "per-layer"


def resolve_feature_contract(
    encoder: torch.nn.Module,
    image_size: int,
    layers: Sequence[str],
    *,
    norm: str = "backbone",
    l2: bool = False,
    model_identity: Mapping[str, Any] | None = None,
    normalization: Mapping[str, Any] | None = None,
    epsilon: float = 1e-12,
    position: Mapping[str, Any] | None = None,
    aggregation: str = "per-layer",
    norm_order: str | None = None,
    l2_order: str | None = None,
) -> FeatureContract:
    """Verify the backbone capability and freeze one :class:`FeatureContract`.

    Everything here is a resolved fact: block sequence, positional-embedding
    path, prefix/register count, patch lattice, final norm identity and channel
    width. Unsupported architectures, duplicate/non-block/missing/empty paths
    and hidden patch padding fail before any forward.
    """
    backbone = _backbone(encoder)
    image_size = int(image_size)
    if image_size <= 0:
        raise ValueError(f"image size must be positive, got {image_size}")
    patch_hw = _patch_size(backbone)
    grid_hw = (image_size // patch_hw[0], image_size // patch_hw[1])
    if grid_hw[0] <= 0 or grid_hw[1] <= 0:
        raise ValueError(
            f"image size {image_size} is smaller than the patch size {patch_hw}"
        )
    if image_size % patch_hw[0] or image_size % patch_hw[1]:
        raise ValueError(
            f"image size {image_size} is not a whole multiple of the patch size "
            f"{patch_hw}; the patch lattice would need padding"
        )
    prefix = _prefix_count(backbone)
    _verify_positional_embedding(backbone, grid_hw, patch_hw, prefix)
    if position is not None:
        position = validate_position_identity(position)
        if position["target_input_hw"] != [image_size, image_size]:
            raise ValueError(
                f"position identity targets {position['target_input_hw']} but the "
                f"contract fixes {image_size}x{image_size}; a resampled lattice "
                "must describe the input it is recorded for"
            )
        if position["target_grid_hw"] != [grid_hw[0], grid_hw[1]]:
            raise ValueError(
                f"position identity target grid {position['target_grid_hw']} does "
                f"not match the contract patch lattice {list(grid_hw)}"
            )
        if int(position["prefix_tokens"]) != prefix:
            raise ValueError(
                f"position identity prefix count {position['prefix_tokens']} does "
                f"not match the backbone's {prefix} prefix token(s)"
            )
    norm_module, norm_module_meta = _norm_module(backbone, norm)

    channels = _channels(backbone, patch_hw)
    requested = resolve_feature_layers(
        backbone, ",".join(layers) if layers else None
    )
    pipeline = resolve_feature_pipeline(
        aggregation=aggregation,
        norm=norm,
        norm_order=norm_order,
        l2=l2,
        l2_order=l2_order,
    )
    specs = tuple(
        LayerSpec(
            path=path,
            block_index=int(_block_index(backbone, get_module_by_name(backbone, path))),
            grid_hw=grid_hw,
            channels=channels,
        )
        for path in requested
    )
    representations = resolve_representations(
        requested,
        tuple(channels for _ in requested),
        aggregation=pipeline.aggregation,
        grid_hw=grid_hw,
    )
    return FeatureContract(
        layers=specs,
        input_hw=(image_size, image_size),
        patch_hw=patch_hw,
        prefix_tokens=prefix,
        norm=norm,
        norm_module=norm_module_meta,
        l2=bool(l2),
        epsilon=float(epsilon),
        normalization=dict(
            normalization
            if normalization is not None
            else {"mean": [], "std": [], "space": "unspecified"}
        ),
        model_identity=dict(model_identity or {}),
        position=None if position is None else dict(position),
        aggregation=pipeline.aggregation,
        norm_order=pipeline.norm_order,
        l2_order=pipeline.l2_order,
        representations=representations,
    )


def _verify_positional_embedding(
    backbone: torch.nn.Module,
    grid_hw: tuple[int, int],
    patch_hw: tuple[int, int],
    prefix: int,
) -> None:
    """Reject a lattice that would resample or pad positional embeddings."""
    pos_embed = getattr(backbone, "pos_embed", None)
    pos_embed_fn = getattr(backbone, "_pos_embed", None)
    if pos_embed_fn is None or not callable(pos_embed_fn):
        raise ValueError(
            "backbone does not expose the standard '_pos_embed' path; the "
            "prefix/positional layout cannot be verified"
        )
    patch_embed = getattr(backbone, "patch_embed", None)
    declared = getattr(patch_embed, "img_size", None)
    if declared is not None:
        declared_hw = (
            (int(declared), int(declared))
            if isinstance(declared, int)
            else tuple(int(v) for v in declared)
        )
        expected_grid = (declared_hw[0] // patch_hw[0], declared_hw[1] // patch_hw[1])
        if expected_grid != grid_hw:
            raise ValueError(
                f"requested grid {grid_hw} differs from the backbone's declared "
                f"patch grid {expected_grid}; spatial v1 requires the fixed "
                "declared resolution rather than positional-embedding resampling"
            )
    if pos_embed is None or not hasattr(pos_embed, "shape"):
        raise ValueError("backbone does not declare a positional embedding tensor")
    tokens = int(pos_embed.shape[1])
    expected = grid_hw[0] * grid_hw[1] + prefix
    if tokens != expected:
        raise ValueError(
            f"positional embedding holds {tokens} tokens but the resolved "
            f"{grid_hw} grid with {prefix} prefix token(s) needs {expected}; the "
            "model would resample or pad the lattice"
        )


def _channels(backbone: torch.nn.Module, patch_hw: tuple[int, int]) -> int:
    embed_dim = getattr(backbone, "embed_dim", None)
    if isinstance(embed_dim, int) and embed_dim > 0:
        return int(embed_dim)
    patch_embed = getattr(backbone, "patch_embed", None)
    projection = getattr(patch_embed, "proj", None)
    out_channels = getattr(projection, "out_channels", None)
    if isinstance(out_channels, int) and out_channels > 0:
        return int(out_channels)
    raise ValueError("backbone does not report a channel width for its grids")


def _block_qkv(block, tokens: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
    """Query and key projections of one block, through its own norms/scaling.

    Shared by CLS attention and raw key capture so the two cannot drift: the
    layout (heads, head_dim, q/k normalization) is verified once from the block.
    """
    attn = block.attn
    inputs = block.norm1(tokens)
    batch, count = int(inputs.shape[0]), int(inputs.shape[1])
    qkv = (
        attn.qkv(inputs)
        .reshape(batch, count, 3, attn.num_heads, attn.head_dim)
        .permute(2, 0, 3, 1, 4)
    )
    query, key, _ = qkv.unbind(0)
    return attn.q_norm(query), attn.k_norm(key)


def cls_attention_weights(block, tokens: "torch.Tensor") -> "torch.Tensor":
    """Per-head softmax attention from the CLS token, ``(B, heads, N)``.

    Uses the block's own projections, norms and scale, so the weights are the
    attention the block computes; no feature or gradient substitute is involved.
    """
    attn = block.attn
    query, key = _block_qkv(block, tokens)
    scale = float(getattr(attn, "scale", attn.head_dim ** -0.5))
    scores = (query[:, :, 0:1] * scale) @ key.transpose(-2, -1)
    return scores.softmax(dim=-1)[:, :, 0]


def capture_attention_keys(
    encoder: torch.nn.Module, images: torch.Tensor, *, layer: str
) -> torch.Tensor:
    """Actual per-patch keys of ``layer`` without prefixes, ``(B, D, Hg, Wg)``.

    K is the raw key projection of the real forward path (block norms applied),
    not a softmax probability, CLS similarity or the block output, and it never
    receives the backbone's final norm. Any unsupported or non-block layer fails
    instead of falling back to another representation.
    """
    backbone = _backbone(encoder)
    if images.ndim != 4:
        raise ValueError(f"expected (B, 3, H, W) input, got {tuple(images.shape)}")
    resolved = resolve_feature_layers(backbone, layer)
    if len(resolved) != 1:
        raise ValueError(
            f"attention-key capture needs exactly one block, got {list(resolved)}"
        )
    block = get_module_by_name(backbone, resolved[0])
    patch_hw = _patch_size(backbone)
    prefix = _prefix_count(backbone)
    height, width = int(images.shape[-2]), int(images.shape[-1])
    if height % patch_hw[0] or width % patch_hw[1]:
        raise ValueError(
            f"input {height}x{width} is not a whole number of {patch_hw} patches"
        )
    grid_hw = (height // patch_hw[0], width // patch_hw[1])
    expected = grid_hw[0] * grid_hw[1] + prefix
    captured: list[torch.Tensor] = []

    def _capture(module, arguments):
        if not arguments or not isinstance(arguments[0], torch.Tensor):
            raise ValueError(
                f"feature layer {layer!r} received no token tensor; the "
                "attention layout cannot be verified"
            )
        tokens = arguments[0]
        if int(tokens.shape[1]) != expected:
            raise ValueError(
                f"feature layer {layer!r} received {int(tokens.shape[1])} tokens "
                f"for a {grid_hw[0]}x{grid_hw[1]} grid and {prefix} prefix "
                "token(s)"
            )
        _, key = _block_qkv(block, tokens)
        if key.ndim != 4 or int(key.shape[2]) != expected:
            raise ValueError(
                f"feature layer {layer!r} produced an unsupported key layout "
                f"{tuple(key.shape)}"
            )
        captured.append(key)

    handle = block.register_forward_pre_hook(_capture)
    try:
        backbone.forward_features(images)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise ValueError(f"feature layer {layer!r} must run exactly once")
    key = captured[0]
    batch, heads, _, head_dim = (int(value) for value in key.shape)
    channels = int(heads * head_dim)
    patches = key[:, :, prefix:, :].permute(0, 2, 1, 3).reshape(
        batch, expected - prefix, heads * head_dim
    )
    return patches.reshape(batch, grid_hw[0], grid_hw[1], channels).permute(0, 3, 1, 2)


def cls_attention_grid(
    block,
    tokens: "torch.Tensor",
    *,
    grid_hw: tuple[int, int],
    prefix_tokens: int,
) -> "torch.Tensor":
    """CLS-to-patch attention averaged over heads, shaped ``(B, H, W)``."""
    if prefix_tokens < 1:
        raise ValueError("CLS attention requires a CLS prefix token")
    weights = cls_attention_weights(block, tokens)
    patch = weights[:, :, int(prefix_tokens) :].mean(dim=1)
    return patch.reshape(int(weights.shape[0]), int(grid_hw[0]), int(grid_hw[1]))


class CLSFeatureForward:
    """One forward yields every requested block's CLS vector.

    The CLS token is token zero of the block output, read before any prefix
    removal, and no projector or patch pooling is involved. The same approved
    aggregation/normalization pipeline as the spatial grids applies on the final
    axis.
    """

    def __init__(self, encoder: torch.nn.Module, contract: FeatureContract) -> None:
        if contract.kind != "cls":
            raise ValueError("CLS feature extraction needs a CLS feature contract")
        backbone = _backbone(encoder)
        if getattr(backbone, "cls_token", None) is None:
            raise ValueError("CLS feature extraction requires a backbone CLS token")
        self.encoder = encoder
        self.contract = contract
        self._backbone = backbone
        self._blocks = _blocks(backbone)
        self._indices = tuple(
            int(_block_index(backbone, get_module_by_name(backbone, path)))
            for path in contract.layer_paths
        )
        self._norm_module, _ = _norm_module(backbone, contract.norm)
        self.representation_ids = contract.representation_paths

    def __call__(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        wanted = {index: order for order, index in enumerate(self._indices)}
        captured: dict[int, torch.Tensor] = {}

        def _capture(_module, _inputs, output, *, order: int) -> None:
            captured[order] = output

        handles = []
        for index, block in enumerate(self._blocks):
            order = wanted.get(index)
            if order is None:
                continue
            handles.append(
                block.register_forward_hook(
                    lambda module, inputs, output, order=order: _capture(
                        module, inputs, output, order=order
                    )
                )
            )
        try:
            self._backbone.forward_features(images)
        finally:
            for handle in handles:
                handle.remove()
        if len(captured) != len(self._indices):
            raise ValueError(
                f"CLS features need {len(self._indices)} block output(s), the "
                f"backbone produced {len(captured)}"
            )
        vectors: list[torch.Tensor] = []
        for order in range(len(self._indices)):
            tokens = captured[order]
            if tokens.ndim != 3 or int(tokens.shape[1]) < 1:
                raise ValueError(
                    f"feature layer {self.contract.layer_paths[order]!r} produced "
                    f"an unsupported token layout {tuple(tokens.shape)}"
                )
            vectors.append(tokens[:, 0, :])
        return aggregate_feature_tensors(
            vectors,
            aggregation=self.contract.aggregation,
            norm_module=self._norm_module,
            norm_order=self.contract.norm_order,
            l2=self.contract.l2,
            l2_order=self.contract.l2_order,
            epsilon=self.contract.epsilon,
        )


def resolve_cls_feature_contract(
    encoder: torch.nn.Module,
    image_size: int,
    layers: Sequence[str],
    *,
    norm: str = "backbone",
    l2: bool = False,
    aggregation: str = "per-layer",
    norm_order: str | None = None,
    l2_order: str | None = None,
    model_identity: Mapping[str, Any] | None = None,
    normalization: Mapping[str, Any] | None = None,
    epsilon: float = 1e-12,
    position: Mapping[str, Any] | None = None,
) -> FeatureContract:
    """Resolve the verified backbone and freeze a version-1 CLS contract.

    The source descriptors keep the backbone lattice; the output descriptors
    carry no grid, because a CLS vector is a plain ``[B, C]`` value.
    """
    base = resolve_feature_contract(
        encoder,
        image_size,
        layers,
        norm=norm,
        l2=l2,
        aggregation=aggregation,
        norm_order=norm_order,
        l2_order=l2_order,
        model_identity=model_identity,
        normalization=normalization,
        epsilon=epsilon,
        position=position,
    )
    representations = resolve_representations(
        base.layer_paths,
        tuple(int(layer.channels) for layer in base.layers),
        aggregation=base.aggregation,
        grid_hw=None,
    )
    return replace(
        base,
        kind="cls",
        cls_feature_schema_version=1,
        representations=representations,
    )


def cls_feature_contract_sha256(
    contract: "FeatureContract | ClsReadoutContract",
) -> str:
    """SHA-256 of the canonical CLS contract, shared by tables and graphs."""
    import hashlib

    from ..data.provenance import canonical_json_bytes

    if isinstance(contract, ClsReadoutContract):
        return hashlib.sha256(
            canonical_json_bytes(contract.to_cls_json())
        ).hexdigest()
    return hashlib.sha256(
        canonical_json_bytes(contract.to_cls_json())
    ).hexdigest()


class SpatialFeatureForward:
    """One forward obtains every requested complete-block grid.

    The callable returns a tuple of BHWC tensors in requested order. It performs
    exactly the timm ViT token path — patch embedding, positional/prefix
    embedding, patch drop, pre-normalization, blocks — and applies the requested
    final norm and channel L2 after removing prefix tokens on the real grid.
    It does not fuse layers, does not detach and never enters inference mode.
    """

    def __init__(self, encoder: torch.nn.Module, contract: FeatureContract) -> None:
        self.encoder = encoder
        self.contract = contract
        backbone = _backbone(encoder)
        self._backbone = backbone
        self._blocks = _blocks(backbone)
        self._indices = tuple(
            int(_block_index(backbone, get_module_by_name(backbone, path)))
            for path in contract.layer_paths
        )
        self._norm_module, _ = _norm_module(backbone, contract.norm)
        for layer in contract.layers:
            if tuple(layer.grid_hw) != tuple(contract.input_hw[i] // contract.patch_hw[i] for i in (0, 1)):
                raise ValueError(
                    f"layer {layer.path!r} grid {layer.grid_hw} does not match the "
                    f"contract input/patch sizes {contract.input_hw}/{contract.patch_hw}"
                )
            if int(layer.channels) != _channels(backbone, contract.patch_hw):
                raise ValueError(
                    f"layer {layer.path!r} channel width {layer.channels} does not "
                    "match the backbone"
                )

    def __call__(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self._forward(images, capture_attention=False)[0]

    def forward_with_attention(
        self, images: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, ...], dict[int, torch.Tensor]]:
        """Feature grids plus per-layer CLS-to-patch attention for this batch."""
        return self._forward(images, capture_attention=True)

    def _forward(
        self, images: torch.Tensor, *, capture_attention: bool
    ) -> tuple[tuple[torch.Tensor, ...], dict[int, torch.Tensor]]:
        backbone = self._backbone
        if images.ndim != 4:
            raise ValueError(f"expected (B, 3, H, W) input, got {tuple(images.shape)}")
        height, width = int(images.shape[-2]), int(images.shape[-1])
        if (height, width) != tuple(self.contract.input_hw):
            raise ValueError(
                f"input is {width}x{height} but the feature contract fixes "
                f"{self.contract.input_hw[0]}x{self.contract.input_hw[1]}"
            )
        grid_h, grid_w = (
            height // self.contract.patch_hw[0],
            width // self.contract.patch_hw[1],
        )

        patches = backbone.patch_embed(images)
        if patches.dim() == 4:
            # timm's dynamic-size ViT keeps the NHWC grid for ``_pos_embed``.
            batch, grid_h_patch, grid_w_patch, _ = patches.shape
            if (int(grid_h_patch), int(grid_w_patch)) != (grid_h, grid_w):
                raise ValueError(
                    f"patch embedding produced grid {(grid_h_patch, grid_w_patch)} "
                    f"but the contract expects {(grid_h, grid_w)}"
                )
        tokens = backbone._pos_embed(patches)
        if tokens.dim() == 4:
            tokens = tokens.flatten(2).transpose(1, 2)
        tokens = backbone.patch_drop(tokens)
        tokens = backbone.norm_pre(tokens)
        prefix = int(self.contract.prefix_tokens)
        expected_tokens = grid_h * grid_w + prefix
        if int(tokens.shape[1]) != expected_tokens:
            raise ValueError(
                f"token path produced {int(tokens.shape[1])} tokens for a "
                f"{grid_h}x{grid_w} grid and {prefix} prefix token(s)"
            )

        wanted = {index: order for order, index in enumerate(self._indices)}
        captured: list[torch.Tensor | None] = [None] * len(self._indices)
        attention: dict[int, torch.Tensor] = {}
        for index, block in enumerate(self._blocks):
            order = wanted.get(index)
            if (order is not None and capture_attention
                    and getattr(backbone, "cls_token", None) is not None and prefix > 0):
                try:
                    attention[order] = cls_attention_grid(
                        block,
                        tokens,
                        grid_hw=(grid_h, grid_w),
                        prefix_tokens=prefix,
                    )
                except (AttributeError, TypeError, ValueError, RuntimeError):
                    # Optional attention must not block ordinary feature extraction.
                    pass
            tokens = block(tokens)
            if order is not None:
                captured[order] = tokens

        outputs: list[torch.Tensor] = []
        patches = [
            tensor[:, prefix:, :]
            for tensor in captured
            if tensor is not None
        ]
        if len(patches) != len(captured):  # pragma: no cover - guarded by construction
            raise RuntimeError("a feature layer was never executed")
        prepared = aggregate_feature_tensors(
            patches,
            aggregation=self.contract.aggregation,
            norm_module=self._norm_module,
            norm_order=self.contract.norm_order,
            l2=self.contract.l2,
            l2_order=self.contract.l2_order,
            epsilon=self.contract.epsilon,
        )
        for values in prepared:
            # ``-1`` keeps the batch axis symbolic: a traced constant batch would
            # bake a fixed reshape into an exported graph and break batch 2.
            channels = int(values.shape[-1])
            outputs.append(values.reshape(-1, grid_h, grid_w, channels))
        return tuple(outputs), attention


def sample_grid_features(
    grid: torch.Tensor,
    xy: torch.Tensor,
    *,
    patch_hw: tuple[int, int],
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinear-sample ``grid`` at view-edge coordinates ``xy``.

    ``grid`` is BHWC, ``xy`` is ``[B,Q,2]`` in view-edge coordinates (x right,
    y down) and ``valid`` is the Boolean ``[B,Hg,Wg]`` support of the grid.
    Returns channels ``[B,Q,C]`` and a complete-support Boolean ``[B,Q]``.

    Mapping: a point ``(x,y)`` becomes zero-based feature index coordinates
    ``u=x/patch_w-0.5`` and ``v=y/patch_h-0.5``; with ``align_corners=False``
    the normalized coordinates are ``gx=2*(u+0.5)/Gw-1`` and ``gy=2*(v+0.5)/Gh-1``.
    Every contributor with nonzero interpolation weight must be inside the grid
    and valid: out-of-bounds or invalid support is unavailable, never zero-filled
    evidence. Zero-weight neighbours outside the grid do not invalidate a sample.
    A non-finite coordinate has no support at all, so it is reported unusable
    instead of inheriting the neighbouring cells' validity.
    """
    if grid.ndim != 4:
        raise ValueError(f"grid must be BHWC, got {tuple(grid.shape)}")
    if xy.ndim != 3 or int(xy.shape[-1]) != 2:
        raise ValueError(f"xy must be [B,Q,2], got {tuple(xy.shape)}")
    if valid.dtype is not torch.bool:
        raise ValueError(f"valid must be Boolean, got {valid.dtype}")
    batch, grid_h, grid_w, channels = grid.shape
    if int(valid.shape[0]) != batch or tuple(valid.shape[-2:]) != (grid_h, grid_w):
        raise ValueError(
            f"valid shape {tuple(valid.shape)} does not match grid {tuple(grid.shape)}"
        )
    if int(xy.shape[0]) != batch:
        raise ValueError("grid and xy batch sizes differ")

    patch_w = int(patch_hw[1])
    patch_h = int(patch_hw[0])
    if patch_w <= 0 or patch_h <= 0:
        raise ValueError(f"patch_hw must be positive, got {patch_hw}")

    finite = torch.isfinite(xy).all(dim=-1)
    points = torch.where(finite.unsqueeze(-1), xy, torch.zeros_like(xy)).to(
        dtype=grid.dtype
    )
    # A finite coordinate can still overflow the grid dtype (1e100 in a float32
    # grid), so representability is part of validity, not only the input value.
    finite = finite & torch.isfinite(points).all(dim=-1)
    u = points[..., 0] / patch_w - 0.5
    v = points[..., 1] / patch_h - 0.5

    # grid_sample needs the explicit BHWC -> BCHW adaption; callers must not
    # pre-permute a second time.
    gx = 2.0 * (u + 0.5) / float(grid_w) - 1.0
    gy = 2.0 * (v + 0.5) / float(grid_h) - 1.0
    sampling = torch.stack([gx, gy], dim=-1).unsqueeze(1)
    sampled = F.grid_sample(
        grid.permute(0, 3, 1, 2),
        sampling,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    values = sampled[:, :, 0, :].permute(0, 2, 1)

    usable = _complete_support(u, v, valid, grid_h=grid_h, grid_w=grid_w)
    return values, usable & finite


def _complete_support(
    u: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
    *,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """True when every nonzero-weight contributor is inside and valid."""
    batch = int(u.shape[0])
    col0 = torch.floor(u)
    row0 = torch.floor(v)
    weight_col1 = (u - col0).clamp(0.0, 1.0)
    weight_row1 = (v - row0).clamp(0.0, 1.0)
    col0 = col0.to(torch.int64)
    row0 = row0.to(torch.int64)
    col1 = col0 + 1
    row1 = row0 + 1

    usable = torch.ones_like(u, dtype=torch.bool)
    for rows, row_weights in ((row0, 1.0 - weight_row1), (row1, weight_row1)):
        for cols, col_weights in ((col0, 1.0 - weight_col1), (col1, weight_col1)):
            weight = row_weights * col_weights
            contributing = weight > 0
            inside = (
                (rows >= 0)
                & (rows < grid_h)
                & (cols >= 0)
                & (cols < grid_w)
            )
            clamped_rows = rows.clamp(0, grid_h - 1)
            clamped_cols = cols.clamp(0, grid_w - 1)
            index = clamped_rows * grid_w + clamped_cols
            flat_valid = valid.reshape(batch, grid_h * grid_w)
            neighbour_valid = torch.gather(flat_valid, 1, index)
            usable &= ~contributing | (inside & neighbour_valid)
    return usable


# ---------------------------------------------------------------------------
# Global CLS readout contract v2 (design 2026-12-15 §6.2).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClsReadoutChoice:
    """Resolved readout choice before touching a backbone."""

    preset: str
    aggregation: str
    patch_pool: bool
    contract_version: int


def resolve_cls_readout_choice(
    preset: str | None,
    aggregation: str | None,
    patch_pool: bool = False,
) -> ClsReadoutChoice:
    """Resolve the CLI readout names to one canonical choice.

    Omitted preset/aggregation (and no patch) is the legacy final-CLS v1 path.
    Explicit ``last`` + ``per-layer`` without patch resolves to the same v1
    identity. Any other permitted combination selects contract v2.
    """
    if not isinstance(patch_pool, bool):
        raise ValueError(f"patch_pool must be a Boolean, got {patch_pool!r}")
    if preset is None:
        if aggregation is not None and aggregation not in ("per-layer",):
            raise ValueError(
                "an explicit --feature-aggregation requires an explicit "
                "--feature-layer-preset"
            )
        preset = "last"
    if preset not in CLS_READOUT_PRESETS:
        raise ValueError(
            f"unknown feature layer preset {preset!r}; choose from: "
            f"{', '.join(CLS_READOUT_PRESETS)}"
        )
    if aggregation is None:
        if preset == "last":
            aggregation = "per-layer"
        else:
            raise ValueError(
                f"preset {preset!r} needs an explicit --feature-aggregation "
                "from mean, concat or weighted-sum"
            )
    if aggregation not in CLS_READOUT_AGGREGATIONS:
        raise ValueError(
            f"unknown feature aggregation {aggregation!r}; choose from: "
            f"{', '.join(CLS_READOUT_AGGREGATIONS)}"
        )
    if preset == "last" and aggregation != "per-layer":
        raise ValueError(
            "the 'last' preset permits only per-layer aggregation; choose "
            "last4 or distributed4 for multi-source aggregation"
        )
    if preset in ("last4", "distributed4") and aggregation == "per-layer":
        raise ValueError(
            f"preset {preset!r} needs mean, concat or weighted-sum aggregation"
        )
    v1 = preset == "last" and aggregation == "per-layer" and not patch_pool
    return ClsReadoutChoice(
        preset=preset,
        aggregation=aggregation,
        patch_pool=patch_pool,
        contract_version=1 if v1 else CLS_FEATURE_SCHEMA_VERSION,
    )


@dataclass(frozen=True)
class ClsRepresentationSpec:
    """One strict v2 CLS output descriptor."""

    id: str
    sources: tuple[str, ...]
    channels: int
    grid_hw: None = None
    channel_slices: tuple[tuple[int, int], ...] | None = None
    cls_layer_slices: tuple[tuple[int, int], ...] | None = None

    def to_json(self, *, patch: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "sources": list(self.sources),
            "channels": int(self.channels),
            "grid_hw": None,
            "channel_slices": (
                None
                if self.channel_slices is None
                else [[int(start), int(stop)] for start, stop in self.channel_slices]
            ),
        }
        if patch:
            payload["cls_layer_slices"] = (
                None
                if self.cls_layer_slices is None
                else [
                    [int(start), int(stop)] for start, stop in self.cls_layer_slices
                ]
            )
        return payload


def _validate_slices(
    raw: Any,
    *,
    name: str,
    expected_count: int,
    width: int,
) -> tuple[tuple[int, int], ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"{name} must be null or a non-empty list of [start, stop] pairs")
    pairs: list[tuple[int, int]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"{name} entry {item!r} is not a [start, stop] pair")
        start = _exact_int(item[0], f"{name} start")
        stop = _exact_int(item[1], f"{name} stop")
        if start < 0 or stop <= start:
            raise ValueError(f"{name} interval {item!r} is not a positive interval")
        pairs.append((start, stop))
    expected = 0
    for start, stop in pairs:
        if start != expected:
            raise ValueError(
                f"{name} must tile from 0 without gaps or overlap, got {pairs}"
            )
        expected = stop
    if expected != width:
        raise ValueError(f"{name} ends at {expected} but width is {width}")
    if len(pairs) != expected_count:
        raise ValueError(f"{name} needs {expected_count} slice(s), got {len(pairs)}")
    return tuple(pairs)


@dataclass(frozen=True)
class ClsReadoutContract:
    """Fixed semantic contract for one v2 global CLS readout."""

    layers: tuple[LayerSpec, ...]
    input_hw: tuple[int, int]
    patch_hw: tuple[int, int]
    prefix_tokens: int
    norm: str
    norm_module: dict[str, str] | None
    l2: bool
    epsilon: float
    normalization: dict[str, Any]
    model_identity: dict[str, Any]
    source_preset: str
    aggregation: str
    norm_order: str
    l2_order: str
    patch_pool: dict[str, Any] | None
    representations: tuple[ClsRepresentationSpec, ...]
    position: dict[str, Any] | None = None
    kind: str = "cls"
    cls_feature_schema_version: int = CLS_FEATURE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.kind != "cls":
            raise ValueError("a CLS readout contract must declare kind 'cls'")
        if self.cls_feature_schema_version != CLS_FEATURE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported CLS feature schema version "
                f"{self.cls_feature_schema_version!r}; expected 2"
            )
        if self.source_preset not in CLS_READOUT_PRESETS:
            raise ValueError(f"unknown source preset {self.source_preset!r}")
        if self.aggregation not in CLS_READOUT_AGGREGATIONS:
            raise ValueError(f"unknown aggregation {self.aggregation!r}")
        if self.source_preset == "last" and self.aggregation != "per-layer":
            raise ValueError("the 'last' preset permits only per-layer aggregation")
        if self.source_preset in ("last4", "distributed4") and self.aggregation == "per-layer":
            raise ValueError(
                f"preset {self.source_preset!r} needs mean, concat or weighted-sum"
            )
        if self.norm != "backbone":
            raise ValueError("CLS contract v2 requires norm 'backbone'")
        if self.norm_module is None:
            raise ValueError("CLS contract v2 requires the backbone norm_module")
        if self.norm_order != "per-layer":
            raise ValueError("CLS contract v2 requires norm_order 'per-layer'")
        if self.l2_order not in FEATURE_ORDER_CHOICES:
            raise ValueError(f"unknown l2_order {self.l2_order!r}")
        if self.l2_order == "after-aggregation" and not self.l2:
            raise ValueError("L2 after aggregation needs an enabled L2 step")
        if not self.layers:
            raise ValueError("CLS readout contract needs at least one layer")
        paths = tuple(layer.path for layer in self.layers)
        if len(set(paths)) != len(paths):
            raise ValueError("CLS readout contract repeats a layer path")
        channels = {int(layer.channels) for layer in self.layers}
        if len(channels) != 1:
            raise ValueError("CLS readout sources must share one channel width")
        depth = max(int(layer.block_index) for layer in self.layers) + 1
        expected_paths = resolve_block_preset(self.source_preset, depth)
        if paths != expected_paths:
            raise ValueError(
                f"layers {paths!r} do not match preset {self.source_preset!r} "
                f"at depth {depth}: expected {expected_paths!r}"
            )
        grid = (int(self.input_hw[0]) // int(self.patch_hw[0]), int(self.input_hw[1]) // int(self.patch_hw[1]))
        for layer in self.layers:
            if tuple(layer.grid_hw) != grid:
                raise ValueError(
                    f"layer {layer.path!r} grid {layer.grid_hw} does not match "
                    f"the contract lattice {grid}"
                )
        if self.patch_pool is not None:
            if self.l2 or self.l2_order != "per-layer":
                raise ValueError("CLS-plus-patch requires l2 false and l2_order per-layer")
            _require_keys(
                self.patch_pool,
                {
                    "source",
                    "token_selection",
                    "pooling",
                    "coverage",
                    "norm",
                    "norm_order",
                },
                "patch_pool",
            )
            expected_patch = {
                "source": paths[-1],
                "token_selection": "spatial-only",
                "pooling": "coverage-weighted-mean",
                "coverage": "view-support-fraction",
                "norm": "backbone",
                "norm_order": "per-layer",
            }
            if dict(self.patch_pool) != expected_patch:
                raise ValueError(
                    f"patch_pool must be exactly {expected_patch!r}, got "
                    f"{dict(self.patch_pool)!r}"
                )
        self._validate_representations()

    @property
    def layer_paths(self) -> tuple[str, ...]:
        return tuple(layer.path for layer in self.layers)

    @property
    def representation_paths(self) -> tuple[str, ...]:
        return tuple(item.id for item in self.representations)

    def representation(self, identifier: str) -> ClsRepresentationSpec:
        for item in self.representations:
            if item.id == identifier:
                return item
        raise ValueError(f"{identifier!r} is not an output of this CLS readout contract")

    def _validate_representations(self) -> None:
        if not self.representations:
            raise ValueError("CLS readout contract needs a representation")
        if len({item.id for item in self.representations}) != len(self.representations):
            raise ValueError("CLS readout contract repeats a representation id")
        paths = self.layer_paths
        width = int(self.layers[0].channels)
        patch = self.patch_pool is not None
        for item in self.representations:
            if item.grid_hw is not None:
                raise ValueError("CLS v2 representations carry no spatial grid")
            if int(item.channels) <= 0:
                raise ValueError("representation channels must be positive")
        if patch:
            n = len(paths)
            w_cls = n * width if self.aggregation == "concat" else width
            cls_slices = (
                tuple((index * width, (index + 1) * width) for index in range(n))
                if self.aggregation == "concat"
                else None
            )
            expected = ClsRepresentationSpec(
                id="cls-patch-concat",
                sources=("cls", f"patch_pool:{paths[-1]}"),
                channels=w_cls + width,
                grid_hw=None,
                channel_slices=((0, w_cls), (w_cls, w_cls + width)),
                cls_layer_slices=cls_slices,
            )
            if self.representations != (expected,):
                raise ValueError(
                    "CLS-plus-patch needs exactly one cls-patch-concat descriptor "
                    f"{expected.to_json(patch=True)!r}"
                )
            if self.aggregation == "per-layer" and len(paths) != 1:
                raise ValueError("per-layer patch readout resolves exactly one layer")
            return
        if self.aggregation == "per-layer":
            expected = tuple(
                ClsRepresentationSpec(
                    id=path,
                    sources=(path,),
                    channels=width,
                    grid_hw=None,
                    channel_slices=None,
                )
                for path in paths
            )
            if self.representations != expected:
                raise ValueError(
                    "per-layer CLS representation must list each layer in order"
                )
            return
        if len(self.representations) != 1:
            raise ValueError(
                f"{self.aggregation} aggregation needs exactly one representation"
            )
        item = self.representations[0]
        if item.sources != paths:
            raise ValueError("representation sources must equal ordered layers")
        expected_width = len(paths) * width if self.aggregation == "concat" else width
        if int(item.channels) != expected_width:
            raise ValueError(
                f"{self.aggregation} width must be {expected_width}, got {item.channels}"
            )
        if item.id != self.aggregation:
            raise ValueError(f"representation id must be {self.aggregation!r}")
        if self.aggregation == "concat":
            slices = tuple(
                (index * width, (index + 1) * width) for index in range(len(paths))
            )
            if item.channel_slices != slices:
                raise ValueError(f"concat channel_slices must be {slices!r}")
        elif item.channel_slices is not None:
            raise ValueError(
                f"{self.aggregation} representation has no channel_slices"
            )
        if item.cls_layer_slices is not None:
            raise ValueError("CLS-only representations have no cls_layer_slices")

    def to_cls_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": "cls",
            "cls_feature_schema_version": int(self.cls_feature_schema_version),
            "layers": [layer.to_json() for layer in self.layers],
            "input_hw": [int(self.input_hw[0]), int(self.input_hw[1])],
            "patch_hw": [int(self.patch_hw[0]), int(self.patch_hw[1])],
            "prefix_tokens": int(self.prefix_tokens),
            "norm": self.norm,
            "norm_module": None if self.norm_module is None else dict(self.norm_module),
            "l2": bool(self.l2),
            "epsilon": float(self.epsilon),
            "normalization": dict(self.normalization),
            "model_identity": dict(self.model_identity),
            "source_preset": self.source_preset,
            "aggregation": self.aggregation,
            "norm_order": self.norm_order,
            "l2_order": self.l2_order,
            "patch_pool": None if self.patch_pool is None else dict(self.patch_pool),
            "representations": [
                item.to_json(patch=self.patch_pool is not None)
                for item in self.representations
            ],
        }
        if self.position is not None:
            payload["position"] = dict(self.position)
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "ClsReadoutContract":
        if not isinstance(payload, Mapping):
            raise ValueError("CLS readout contract must be a mapping")
        raw = dict(payload)
        required = {
            "kind",
            "cls_feature_schema_version",
            "layers",
            "input_hw",
            "patch_hw",
            "prefix_tokens",
            "norm",
            "norm_module",
            "l2",
            "epsilon",
            "normalization",
            "model_identity",
            "source_preset",
            "aggregation",
            "norm_order",
            "l2_order",
            "patch_pool",
            "representations",
        }
        missing = required - set(raw)
        unexpected = set(raw) - required - {"position"}
        if missing or unexpected:
            raise ValueError(
                "CLS readout contract v2 fields do not match "
                f"(missing={sorted(missing)}, unexpected={sorted(unexpected)})"
            )
        if raw["kind"] != "cls":
            raise ValueError("a CLS readout contract must declare kind 'cls'")
        declared = raw["cls_feature_schema_version"]
        if isinstance(declared, bool) or declared != CLS_FEATURE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported CLS feature schema version {declared!r}; expected 2"
            )
        if raw["norm"] != "backbone":
            raise ValueError("CLS contract v2 requires norm 'backbone'")
        norm_module = raw["norm_module"]
        if not isinstance(norm_module, Mapping):
            raise ValueError("CLS contract v2 requires the backbone norm_module")
        norm_module = dict(norm_module)
        _require_keys(norm_module, set(NORM_MODULE_FIELDS), "norm_module")
        for field, value in norm_module.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"norm_module {field!r} must be non-empty text")
        input_hw = _positive_pair(raw["input_hw"], "contract input_hw")
        patch_hw = _positive_pair(raw["patch_hw"], "contract patch_hw")
        if input_hw[0] % patch_hw[0] or input_hw[1] % patch_hw[1]:
            raise ValueError(
                f"patch {patch_hw} does not tile the input canvas {input_hw}"
            )
        prefix = _exact_int(raw["prefix_tokens"], "contract prefix_tokens")
        if prefix < 0:
            raise ValueError("contract prefix_tokens must be non-negative")
        l2 = raw["l2"]
        if not isinstance(l2, bool):
            raise ValueError(f"contract l2 must be a Boolean, got {l2!r}")
        epsilon = raw["epsilon"]
        if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
            raise ValueError(f"contract epsilon must be a number, got {epsilon!r}")
        if not math.isfinite(float(epsilon)) or float(epsilon) <= 0.0:
            raise ValueError("contract epsilon must be finite and positive")
        for name in ("normalization", "model_identity"):
            if not isinstance(raw[name], Mapping):
                raise ValueError(f"contract {name} must be a mapping")
        layers_raw = raw["layers"]
        if not isinstance(layers_raw, (list, tuple)) or not layers_raw:
            raise ValueError("contract layers must be a non-empty list")
        layers = tuple(LayerSpec.from_json(item) for item in layers_raw)
        position = raw.get("position")
        if position is not None:
            position = validate_position_identity(position)
        patch_raw = raw["patch_pool"]
        if patch_raw is not None and not isinstance(patch_raw, Mapping):
            raise ValueError("patch_pool must be null or a mapping")
        representations_raw = raw["representations"]
        if not isinstance(representations_raw, (list, tuple)) or not representations_raw:
            raise ValueError("contract representations must be a non-empty list")
        patch = patch_raw is not None
        expected_desc_keys = {
            "id",
            "sources",
            "channels",
            "grid_hw",
            "channel_slices",
        } | ({"cls_layer_slices"} if patch else set())
        representations: list[ClsRepresentationSpec] = []
        for item in representations_raw:
            _require_keys(item, expected_desc_keys, "CLS representation")
            if item["grid_hw"] is not None:
                raise ValueError("CLS v2 representations must carry grid_hw null")
            identifier = item["id"]
            if not isinstance(identifier, str) or not identifier:
                raise ValueError("representation id must be non-empty text")
            sources = item["sources"]
            if not isinstance(sources, (list, tuple)) or not sources:
                raise ValueError("representation sources must be a non-empty list")
            for source in sources:
                if not isinstance(source, str) or not source:
                    raise ValueError(f"unusable representation source {source!r}")
            channels = _exact_int(item["channels"], "representation channels")
            if channels <= 0:
                raise ValueError("representation channels must be positive")
            raw_slices = item["channel_slices"]
            slices = None
            if raw_slices is not None:
                if not isinstance(raw_slices, (list, tuple)) or len(raw_slices) != 2:
                    # CLS-only concat descriptors carry one slice per source.
                    count = len(sources)
                else:
                    count = 2
                # Validate tiling generically; the exact count is rechecked below.
                if raw_slices:
                    count = len(raw_slices)
                slices = _validate_slices(
                    raw_slices,
                    name="channel_slices",
                    expected_count=count,
                    width=channels,
                )
            cls_slices = None
            if patch and item["cls_layer_slices"] is not None:
                source_width = int(layers[0].channels)
                cls_width = (
                    len(layers) * source_width
                    if raw["aggregation"] == "concat"
                    else source_width
                )
                cls_slices = _validate_slices(
                    item["cls_layer_slices"],
                    name="cls_layer_slices",
                    expected_count=len(layers),
                    width=cls_width,
                )
            representations.append(
                ClsRepresentationSpec(
                    id=identifier,
                    sources=tuple(sources),
                    channels=channels,
                    grid_hw=None,
                    channel_slices=slices,
                    cls_layer_slices=cls_slices,
                )
            )
        contract = cls(
            layers=layers,
            input_hw=input_hw,
            patch_hw=patch_hw,
            prefix_tokens=prefix,
            norm=str(raw["norm"]),
            norm_module=norm_module,
            l2=l2,
            epsilon=float(epsilon),
            normalization=dict(raw["normalization"]),
            model_identity=dict(raw["model_identity"]),
            source_preset=str(raw["source_preset"]),
            aggregation=str(raw["aggregation"]),
            norm_order=str(raw["norm_order"]),
            l2_order=str(raw["l2_order"]),
            patch_pool=None if patch_raw is None else dict(patch_raw),
            representations=tuple(representations),
            position=position,
        )
        # Reject silently ignored optional fields: patch descriptors require
        # cls_layer_slices only for concat; validated in __post_init__.
        return contract


def resolve_cls_readout_contract(
    encoder: torch.nn.Module,
    image_size: int,
    choice: ClsReadoutChoice,
    *,
    normalization: Mapping[str, Any] | None = None,
    model_identity: Mapping[str, Any] | None = None,
    l2: bool = False,
    epsilon: float = 1e-12,
    position: Mapping[str, Any] | None = None,
) -> "FeatureContract | ClsReadoutContract":
    """Freeze the resolved CLS readout contract for one choice.

    The legacy v1 choice builds the existing :class:`FeatureContract` through
    the unchanged v1 resolver. Every v2 choice resolves the named preset
    against the actual backbone depth and constructs the strict v2 contract.
    """
    if not isinstance(choice, ClsReadoutChoice):
        raise ValueError("choice must be a ClsReadoutChoice")
    backbone = _backbone(encoder)
    if getattr(backbone, "cls_token", None) is None:
        raise ValueError("CLS readout requires a backbone CLS token")
    depth = len(_blocks(backbone))
    paths = resolve_block_preset(choice.preset, depth)
    if choice.contract_version == 1:
        if choice.preset != "last" or choice.aggregation != "per-layer" or choice.patch_pool:
            raise ValueError("v1 CLS contract only represents last + per-layer, no patch")
        return resolve_cls_feature_contract(
            encoder,
            image_size,
            paths,
            norm="backbone",
            l2=False,
            aggregation="per-layer",
            model_identity=model_identity,
            normalization=normalization,
            epsilon=epsilon,
            position=position,
        )
    if l2 and choice.patch_pool:
        raise ValueError("CLS-plus-patch requires L2 disabled")
    l2_order = "after-aggregation" if l2 else "per-layer"
    base = resolve_feature_contract(
        encoder,
        image_size,
        paths,
        norm="backbone",
        l2=l2,
        aggregation="mean" if l2 else "per-layer",
        l2_order=l2_order if l2 else None,
        model_identity=model_identity,
        normalization=normalization,
        epsilon=epsilon,
        position=position,
    )
    width = int(base.layers[0].channels)
    patch_pool = (
        {
            "source": paths[-1],
            "token_selection": "spatial-only",
            "pooling": "coverage-weighted-mean",
            "coverage": "view-support-fraction",
            "norm": "backbone",
            "norm_order": "per-layer",
        }
        if choice.patch_pool
        else None
    )
    if choice.patch_pool:
        w_cls = len(paths) * width if choice.aggregation == "concat" else width
        cls_slices = (
            tuple((index * width, (index + 1) * width) for index in range(len(paths)))
            if choice.aggregation == "concat"
            else None
        )
        representations = (
            ClsRepresentationSpec(
                id="cls-patch-concat",
                sources=("cls", f"patch_pool:{paths[-1]}"),
                channels=w_cls + width,
                grid_hw=None,
                channel_slices=((0, w_cls), (w_cls, w_cls + width)),
                cls_layer_slices=cls_slices,
            ),
        )
    elif choice.aggregation == "per-layer":
        representations = tuple(
            ClsRepresentationSpec(
                id=path,
                sources=(path,),
                channels=width,
                grid_hw=None,
                channel_slices=None,
            )
            for path in paths
        )
    elif choice.aggregation == "concat":
        representations = (
            ClsRepresentationSpec(
                id="concat",
                sources=paths,
                channels=len(paths) * width,
                grid_hw=None,
                channel_slices=tuple(
                    (index * width, (index + 1) * width)
                    for index in range(len(paths))
                ),
            ),
        )
    else:
        representations = (
            ClsRepresentationSpec(
                id=choice.aggregation,
                sources=paths,
                channels=width,
                grid_hw=None,
                channel_slices=None,
            ),
        )
    return ClsReadoutContract(
        layers=base.layers,
        input_hw=base.input_hw,
        patch_hw=base.patch_hw,
        prefix_tokens=base.prefix_tokens,
        norm=base.norm,
        norm_module=None if base.norm_module is None else dict(base.norm_module),
        l2=bool(base.l2),
        epsilon=float(base.epsilon),
        normalization=dict(base.normalization),
        model_identity=dict(base.model_identity),
        source_preset=choice.preset,
        aggregation=choice.aggregation,
        norm_order="per-layer",
        l2_order=l2_order,
        patch_pool=patch_pool,
        representations=representations,
        position=None if base.position is None else dict(base.position),
    )
