"""Shared frozen spatial feature source over online checkpoints and caches."""

from __future__ import annotations

import io
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Protocol, Sequence

import numpy as np
import torch

from ..data.provenance import read_verified_bytes
from ..data.records import FileSnapshot
from ..utils.device import resolve_device
from ..utils.position import NATIVE_POLICY, encoder_position_identity
from ..utils.size import resolve_training_image_size, validate_input_size
from .checkpoint import load_checkpoint_encoder
from ..utils.checkpoint import load_checkpoint_bytes, resolve_checkpoint
from .features import (
    SpatialFeatureForward,
    capture_attention_keys,
    resolve_feature_contract,
    resolve_feature_layers,
)
from .geometry import (
    GeometryOp,
    GeometryTrace,
    apply_geometry,
    evaluation_view_ops,
    normalize_tensor,
    patch_support,
    pixel_support,
)
from .spatial_augmentation import conservative_spatial_view, photometric_only

__all__ = [
    "SpatialFeatureError",
    "SpatialSource",
    "SpatialRow",
    "SpatialViewRequest",
    "PreparedSpatialView",
    "SpatialGrid",
    "prepare_spatial_source",
    "block_names",
    "tuned_blocks_state",
    "set_tuned_blocks",
    "tuned_digest",
]

FEATURE_SOURCES = ("block-grid", "attention-k")
FEATURE_BRANCHES = ("teacher", "student")
AUGMENTATIONS = ("none", "conservative", "native")
NATIVE_AUGMENTATION = {
    "profile": "native-v1",
    "crop_scale_range": [0.6, 1.0],
    "hflip_probability": 0.5,
    "vflip_probability": 0.5,
}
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


class SpatialFeatureError(ValueError):
    """A feature source or descriptor cannot be verified."""


class SpatialRow(Protocol):
    image_key: str
    width: int
    height: int
    image_sha256: str
    image_snapshot: FileSnapshot | None


@dataclass(frozen=True)
class SpatialViewRequest:
    row: Any
    source_rect: tuple[int, int, int, int] | None = None
    augmentation: str = "none"
    augmentation_seed: int | None = None


@dataclass(frozen=True)
class PreparedSpatialView:
    image_key: str
    rgb: torch.Tensor
    trace: GeometryTrace
    coverage: torch.Tensor
    conservative_valid: torch.Tensor
    source_rect: tuple[int, int, int, int]


@dataclass(frozen=True)
class SpatialGrid:
    image_key: str
    descriptors: torch.Tensor
    trace: GeometryTrace
    coverage: torch.Tensor
    conservative_valid: torch.Tensor
    identity: Mapping[str, object] = field(default_factory=dict)
    layer_descriptors: tuple[torch.Tensor, ...] | None = None


@dataclass(frozen=True)
class _Prepared:
    encoder: torch.nn.Module
    contract: Any
    forward: SpatialFeatureForward
    device: torch.device


def block_names(source: "SpatialSource") -> list[str]:
    """Ordered transformer block names of the loaded backbone, e.g. blocks.11."""
    encoder = source._prepared.encoder if source._prepared is not None else None
    if encoder is None:
        raise SpatialFeatureError("tuned blocks require an online encoder")
    from .features import _backbone

    backbone = _backbone(encoder)
    blocks = getattr(backbone, "blocks", None)
    if blocks is None:
        raise SpatialFeatureError("the backbone exposes no transformer blocks")
    return [f"blocks.{index}" for index in range(len(blocks))]


def tuned_blocks_state(source: "SpatialSource", count: int) -> dict[str, dict]:
    """Current weights of the last `count` blocks, detached to CPU."""
    names = block_names(source)[-int(count):] if int(count) else []
    encoder = source._prepared.encoder
    state: dict[str, dict] = {}
    for name in names:
        module = encoder.backbone.get_submodule(name) if hasattr(encoder, "backbone") else None
        if module is None:
            from .features import get_module_by_name

            module = get_module_by_name(encoder.backbone, name)
        state[name] = {
            key: value.detach().cpu().clone() for key, value in module.state_dict().items()
        }
    return state


def set_tuned_blocks(source: "SpatialSource", tuned: Mapping[str, Mapping]) -> None:
    """Load saved tuned block weights into the online encoder."""
    if source._prepared is None:
        raise SpatialFeatureError("tuned blocks require an online encoder")
    if not tuned:
        return
    from .features import get_module_by_name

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


class SpatialSource:
    """One frozen feature source, used as a context manager."""

    def __init__(
        self,
        *,
        identity: Mapping[str, object],
        branch: str,
        layer: str,
        norm: str,
        prepared: _Prepared | None = None,
        reader: Any = None,
        position: Mapping[str, object] | None = None,
        layers: Sequence[str] | None = None,
        source_preset: str | None = None,
        source_widths: Sequence[int] | None = None,
        purpose: str = "discover",
    ) -> None:
        self.identity = dict(identity)
        self.branch = branch
        self.layers = tuple(layers) if layers is not None else (layer,)
        # Legacy callers read one source path; multi-source callers use .layers.
        self.layer = self.layers[0]
        self.source_preset = source_preset
        if source_widths is None:
            widths = tuple(
                int(layer_spec.channels)
                for layer_spec in getattr(
                    prepared.contract if prepared is not None else reader.contract,
                    "layers",
                    (),
                )
                if getattr(layer_spec, "path", None) in self.layers
            )
            width_by_path = {
                str(getattr(layer_spec, "path", "")): int(layer_spec.channels)
                for layer_spec in getattr(
                    prepared.contract if prepared is not None else reader.contract,
                    "layers",
                    (),
                )
            }
            self.source_widths = tuple(
                width_by_path.get(path, widths[0] if widths else 0)
                for path in self.layers
            )
        else:
            self.source_widths = tuple(int(value) for value in source_widths)
        self.purpose = str(purpose)
        self.norm = norm
        self.position = None if position is None else dict(position)
        self._prepared = prepared
        self._reader = reader
        self._closed = False

    # -- lifecycle -------------------------------------------------------
    def __enter__(self) -> "SpatialSource":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        self._prepared = None

    @property
    def online(self) -> bool:
        return self._prepared is not None

    def force_cpu(self) -> None:
        """Move the encoder to CPU.

        The reconstruction and loss are float64 by contract and MPS has no float64,
        so tuned-block runs stay on CPU instead of silently changing dtypes.
        """
        if self._prepared is None or self._prepared.device.type != "mps":
            return
        self._prepared.encoder.to(torch.device("cpu"))
        object.__setattr__(
            self._prepared, "device", torch.device("cpu")
        )

    @property
    def torch_device(self):
        """The encoder's torch device, or None for a cache."""
        return None if self._prepared is None else self._prepared.device

    @property
    def device(self) -> str:
        """The encoder device actually used, or the reason none is needed."""
        return "none (spatial cache)" if self._prepared is None else str(self._prepared.device)

    @property
    def contract(self) -> Any:
        if self._reader is not None:
            return self._reader.contract
        if self._prepared is None:  # pragma: no cover - closed source
            raise SpatialFeatureError("the feature source is closed")
        return self._prepared.contract

    @property
    def network_size(self) -> int:
        return int(self.contract.input_hw[0])

    # -- online views ----------------------------------------------------
    def prepare_views(
        self, requests: Sequence[SpatialViewRequest], *, num_workers: int = 0
    ) -> Iterator[PreparedSpatialView]:
        """Prepare views on ordered loader workers; encoding stays on the caller."""
        if self._prepared is None:
            raise SpatialFeatureError(
                "a cached feature source cannot prepare augmented views"
            )
        if int(num_workers) < 0:
            raise SpatialFeatureError("num_workers must be non-negative")
        if num_workers:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=int(num_workers)) as workers:
                yield from workers.map(self._prepare_one, requests)
        else:
            for request in requests:
                yield self._prepare_one(request)

    def prepare_detection_views(
        self, requests: Sequence[SpatialViewRequest], *, num_workers: int = 0
    ) -> Iterator[PreparedSpatialView]:
        """Detection-order conservative views: flips then photometric, then pad.

        Legacy semantic ``prepare_views`` keeps its historical photometric-first
        operation order; this method reuses the shared detection primitive from
        ``spatial_augmentation.conservative_spatial_view`` without changing it.
        """
        if self._prepared is None:
            raise SpatialFeatureError(
                "a cached feature source cannot prepare augmented views"
            )
        if int(num_workers) < 0:
            raise SpatialFeatureError("num_workers must be non-negative")

        def run(request: SpatialViewRequest) -> PreparedSpatialView:
            if request.augmentation == "none":
                return self._prepare_one(request)
            if request.augmentation != "conservative":
                raise SpatialFeatureError(
                    "detection views support only none or conservative augmentation"
                )
            if request.augmentation_seed is None:
                raise SpatialFeatureError("detection conservative view needs a seed")
            return self._prepare_detection_conservative(request)

        if num_workers:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=int(num_workers)) as workers:
                yield from workers.map(run, requests)
        else:
            for request in requests:
                yield run(request)

    def _prepare_detection_conservative(
        self, request: SpatialViewRequest
    ) -> PreparedSpatialView:
        from PIL import Image

        row = request.row
        if row.image_snapshot is None:
            raise SpatialFeatureError(
                f"{row.image_key!r} has no original image available for online encoding"
            )
        data = read_verified_bytes(row.image_snapshot)
        with Image.open(io.BytesIO(data)) as opened:
            image = opened.convert("RGB")
        source_rect = _validated_rect(request.source_rect, row.width, row.height)
        if source_rect != (0, 0, row.width, row.height):
            raise SpatialFeatureError(
                "detection conservative views require the whole-source rectangle"
            )
        seed = request.augmentation_seed
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise SpatialFeatureError("detection conservative seed must be an integer")
        viewed, primitive_trace, _realized = conservative_spatial_view(image, seed=seed)
        pad_ops = evaluation_view_ops(
            viewed, name="whole-specimen-pad", size=self.network_size
        )
        padded, pad_trace = apply_geometry(viewed, pad_ops, track=True)
        assert pad_trace is not None
        operations = tuple(primitive_trace.operations) + tuple(pad_trace.operations)
        trace = GeometryTrace(
            source_wh=(int(row.width), int(row.height)),
            view_wh=(int(self.network_size), int(self.network_size)),
            operations=operations,
            source_to_view=pad_trace.source_to_view @ primitive_trace.source_to_view,
            view_to_source=primitive_trace.view_to_source @ pad_trace.view_to_source,
        )
        _pixel_coverage, pixel_valid = pixel_support(trace)
        grid_hw = (
            int(self.contract.input_hw[0]) // int(self.contract.patch_hw[0]),
            int(self.contract.input_hw[1]) // int(self.contract.patch_hw[1]),
        )
        patch_coverage, _patch_valid = patch_support(
            trace,
            pixel_sampling_valid=pixel_valid,
            grid_hw=grid_hw,
            patch_hw=tuple(int(v) for v in self.contract.patch_hw),
        )
        return PreparedSpatialView(
            image_key=row.image_key,
            rgb=normalize_tensor(padded),
            trace=trace,
            coverage=torch.from_numpy(np.asarray(patch_coverage, dtype=np.float32)),
            conservative_valid=torch.from_numpy(pixel_valid),
            source_rect=source_rect,
        )

    def _apply_photometric(self, image: Any, rng: random.Random) -> Any:
        from .spatial_augmentation import conservative_spatial_view, photometric_only

        return photometric_only(image, rng)

    def _prepare_one(self, request: SpatialViewRequest) -> PreparedSpatialView:
        from PIL import Image

        row = request.row
        if row.image_snapshot is None:
            raise SpatialFeatureError(
                f"{row.image_key!r} has no original image available for online encoding"
            )
        if request.augmentation not in AUGMENTATIONS:
            raise SpatialFeatureError(
                f"unknown augmentation {request.augmentation!r}; expected {AUGMENTATIONS}"
            )
        data = read_verified_bytes(row.image_snapshot)
        with Image.open(io.BytesIO(data)) as opened:
            image = opened.convert("RGB")
        source_rect = _validated_rect(request.source_rect, row.width, row.height)
        ops: list[GeometryOp] = []
        cropped = image
        if source_rect != (0, 0, row.width, row.height):
            crop = GeometryOp(
                "crop",
                {
                    "left": source_rect[0],
                    "top": source_rect[1],
                    "width": source_rect[2] - source_rect[0],
                    "height": source_rect[3] - source_rect[1],
                },
            )
            ops.append(crop)
            cropped, _ = apply_geometry(image, [crop])

        aug_rng = random.Random(request.augmentation_seed)
        if request.augmentation == "conservative":
            image = self._apply_photometric(image, aug_rng)
            if aug_rng.random() < CONSERVATIVE_AUGMENTATION["hflip_probability"]:
                ops.append(GeometryOp("hflip", {"from_wh": list(cropped.size)}))
            if aug_rng.random() < CONSERVATIVE_AUGMENTATION["vflip_probability"]:
                ops.append(GeometryOp("vflip", {"from_wh": list(cropped.size)}))
        if request.augmentation == "native":
            low, high = NATIVE_AUGMENTATION["crop_scale_range"]
            side = int(round(self.network_size * aug_rng.uniform(low, high)))
            width, height = cropped.size
            side = max(1, min(side, int(width), int(height)))
            left = aug_rng.randrange(0, int(width) - side + 1)
            top = aug_rng.randrange(0, int(height) - side + 1)
            crop = GeometryOp(
                "crop",
                {"left": left, "top": top, "width": side, "height": side},
            )
            ops.append(crop)
            cropped, _ = apply_geometry(cropped, [crop])
            if aug_rng.random() < NATIVE_AUGMENTATION["hflip_probability"]:
                ops.append(GeometryOp("hflip", {"from_wh": list(cropped.size)}))
            if aug_rng.random() < NATIVE_AUGMENTATION["vflip_probability"]:
                ops.append(GeometryOp("vflip", {"from_wh": list(cropped.size)}))
        ops.extend(
            evaluation_view_ops(cropped, name="whole-specimen-pad", size=self.network_size)
        )
        viewed, trace = apply_geometry(image, ops, track=True)
        assert trace is not None
        pixel_coverage, pixel_valid = pixel_support(trace)
        _ = pixel_coverage
        grid_hw = (
            int(self.contract.input_hw[0]) // int(self.contract.patch_hw[0]),
            int(self.contract.input_hw[1]) // int(self.contract.patch_hw[1]),
        )
        patch_coverage, _patch_valid = patch_support(
            trace,
            pixel_sampling_valid=pixel_valid,
            grid_hw=grid_hw,
            patch_hw=tuple(int(v) for v in self.contract.patch_hw),
        )
        return PreparedSpatialView(
            image_key=row.image_key,
            rgb=normalize_tensor(viewed),
            trace=trace,
            coverage=torch.from_numpy(np.asarray(patch_coverage, dtype=np.float32)),
            # Conservative per-view-pixel validity selects fitting targets; the
            # patch coverage above is the reconstruction denominator.
            conservative_valid=torch.from_numpy(pixel_valid),
            source_rect=source_rect,
        )

    # -- encoding --------------------------------------------------------
    def encode_views(
        self,
        views: Sequence[PreparedSpatialView],
        *,
        feature_source: str,
        requires_grad: bool = False,
        keep_device: bool = False,
    ) -> tuple[SpatialGrid, ...]:
        """Encode the exact prepared tensors once, in one batch."""
        if self._prepared is None:
            raise SpatialFeatureError(
                "a cached feature source cannot encode views; use iter_grids"
            )
        if feature_source not in FEATURE_SOURCES:
            raise SpatialFeatureError(
                f"unknown feature source {feature_source!r}; expected {FEATURE_SOURCES}"
            )
        if not views:
            return ()
        prepared = self._prepared
        size = self.network_size
        for view in views:
            if tuple(view.rgb.shape) != (3, size, size):
                raise SpatialFeatureError(
                    f"prepared view {view.image_key!r} is {tuple(view.rgb.shape)} but "
                    f"the contract fixes 3x{size}x{size}"
                )
        batch = torch.stack([view.rgb for view in views]).to(prepared.device)
        if feature_source == "attention-k" and len(self.layers) != 1:
            raise SpatialFeatureError(
                "attention-k feature source requires exactly one feature layer"
            )
        with torch.set_grad_enabled(bool(requires_grad)):
            if feature_source == "block-grid":
                outputs = prepared.forward(batch)
                contract_paths = tuple(prepared.contract.layer_paths)
                grid_batches: list[torch.Tensor] = []
                for path in self.layers:
                    try:
                        index = contract_paths.index(path)
                    except ValueError as exc:
                        raise SpatialFeatureError(
                            f"the online contract does not provide feature layer {path!r}"
                        ) from exc
                    grid_batches.append(outputs[index])
            else:
                keys = capture_attention_keys(
                    prepared.encoder, batch, layer=self.layer
                )
                grid_batches = [keys.permute(0, 2, 3, 1)]
        grid_hw = tuple(int(value) for value in self.contract.grid_hw) if hasattr(
            self.contract, "grid_hw"
        ) else (
            int(self.contract.input_hw[0]) // int(self.contract.patch_hw[0]),
            int(self.contract.input_hw[1]) // int(self.contract.patch_hw[1]),
        )
        selected_batches: list[torch.Tensor] = []
        for grid_batch in grid_batches:
            if requires_grad:
                descriptors = grid_batch
            elif keep_device:
                descriptors = grid_batch.detach()
            else:
                descriptors = grid_batch.detach().cpu()
            if tuple(descriptors.shape[1:3]) != grid_hw:
                raise SpatialFeatureError(
                    f"encoder produced grid {tuple(descriptors.shape[1:3])} but the "
                    f"contract fixes {grid_hw}"
                )
            selected_batches.append(descriptors)
        grids: list[SpatialGrid] = []
        for position, view in enumerate(views):
            layer_tensors = tuple(
                batch_tensor[position].permute(2, 0, 1)
                for batch_tensor in selected_batches
            )
            layer_descriptors = (
                layer_tensors
                if len(layer_tensors) > 1 or self.purpose in ("semantic", "regions")
                else None
            )
            grids.append(
                SpatialGrid(
                    image_key=view.image_key,
                    descriptors=layer_tensors[0],
                    trace=view.trace,
                    coverage=view.coverage,
                    conservative_valid=view.conservative_valid,
                    identity={
                        **self.identity,
                        "feature_source": feature_source,
                        "source_rect": list(view.source_rect),
                    },
                    layer_descriptors=layer_descriptors,
                )
            )
        return tuple(grids)

    def iter_grids(
        self,
        rows: Sequence[SpatialRow],
        *,
        feature_source: str,
        batch_size: int,
        num_workers: int,
    ) -> Iterator[SpatialGrid]:
        """Deterministic whole-view grids for ``rows`` in selection order."""
        if int(batch_size) <= 0:
            raise SpatialFeatureError("batch_size must be positive")
        if self._reader is not None:
            yield from self._iter_cached(
                rows, feature_source=feature_source, batch_size=batch_size
            )
            return
        requests = [SpatialViewRequest(row=row) for row in rows]
        prepared_views: list[PreparedSpatialView] = []
        for position, view in enumerate(
            self.prepare_views(requests, num_workers=num_workers)
        ):
            prepared_views.append(view)
            if len(prepared_views) == batch_size or position == len(rows) - 1:
                yield from self.encode_views(
                    prepared_views, feature_source=feature_source
                )
                prepared_views = []

    def _iter_cached(
        self,
        rows: Sequence[SpatialRow],
        *,
        feature_source: str,
        batch_size: int,
    ) -> Iterator[SpatialGrid]:
        if feature_source != "block-grid":
            raise SpatialFeatureError(
                "a cached product stores block grids only; attention K and "
                "sliding cannot be reconstructed from it"
            )
        reader = self._reader
        contract = reader.contract
        size = (int(contract.input_hw[0]), int(contract.input_hw[1]))
        for row in rows:
            try:
                view = reader.get_view(row.image_key, "base")
            except Exception as exc:  # noqa: BLE001 - one stable feature error
                raise SpatialFeatureError(
                    f"cannot read the base view of {row.image_key!r}: {exc}"
                ) from exc
            if view.role != "base":
                raise SpatialFeatureError(
                    f"{row.image_key!r}/base is not a base view (role {view.role!r})"
                )
            if tuple(view.trace.view_wh) != size:
                raise SpatialFeatureError(
                    f"{row.image_key!r}/base geometry {tuple(view.trace.view_wh)} does "
                    f"not match the contract {size}"
                )
            layer_tensors: list[torch.Tensor] = []
            for layer in self.layers:
                if layer not in view.features:
                    raise SpatialFeatureError(
                        f"{row.image_key!r}/base does not store layer {layer!r}"
                    )
                features = np.asarray(view.features[layer], dtype=np.float32)
                layer_tensors.append(
                    torch.from_numpy(features).permute(2, 0, 1)
                )
            tensors = tuple(layer_tensors)
            grid = SpatialGrid(
                image_key=row.image_key,
                descriptors=tensors[0],
                trace=view.trace,
                coverage=torch.from_numpy(
                    np.asarray(view.geometric_coverage, dtype=np.float32)
                ),
                conservative_valid=torch.from_numpy(
                    np.asarray(view.pixel_sampling_valid, dtype=bool)
                ),
                identity={
                    **self.identity,
                    "feature_source": feature_source,
                    "view_id": "base",
                    "source_rect": [0, 0, row.width, row.height],
                },
                layer_descriptors=(
                    tensors
                    if len(tensors) > 1 or self.purpose in ("semantic", "regions")
                    else None
                ),
            )
            yield grid
        _ = batch_size  # cached numeric reads are already per-image and lazy




def _photometric(image: Any, rng: random.Random) -> Any:
    return photometric_only(image, rng)


def _validated_rect(
    rect: tuple[int, int, int, int] | None, width: int, height: int
) -> tuple[int, int, int, int]:
    if rect is None:
        return (0, 0, int(width), int(height))
    if not isinstance(rect, (tuple, list)) or len(rect) != 4:
        raise SpatialFeatureError("source_rect must be (x0, y0, x1, y1)")
    x0, y0, x1, y1 = (int(value) for value in rect)
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise SpatialFeatureError(
            f"source_rect {(x0, y0, x1, y1)} is not inside {width}x{height}"
        )
    return (x0, y0, x1, y1)


def _expected_problems(identity: Mapping[str, object], expected: Mapping[str, object]) -> list[str]:
    return [
        f"{key}: stored {identity.get(key)!r} != actual {value!r}"
        for key, value in expected.items()
        if key not in ("mode", "product_id") and identity.get(key) != value
    ]


def _resolve_shared_layers(
    backbone: torch.nn.Module,
    layer: str | None,
    layer_preset: str | None,
    expected: Mapping[str, object] | None,
    purpose: str,
) -> tuple[tuple[str, ...], str | None]:
    from .features import resolve_block_preset, resolve_feature_layers

    if layer is not None and not isinstance(layer, str):
        raise SpatialFeatureError("feature layers must be text or omitted")
    layer_text = layer if isinstance(layer, str) and layer.strip() else None
    if layer_preset is not None:
        if not isinstance(layer_preset, str) or not layer_preset.strip():
            raise SpatialFeatureError("feature layer preset must be non-empty text")
        if layer_text is not None:
            raise SpatialFeatureError(
                "feature layers and feature layer preset are mutually exclusive"
            )
    if layer_text is None and layer_preset is None and expected is not None:
        if expected.get("source_preset") is not None:
            layer_preset = str(expected["source_preset"])
        elif expected.get("layers") is not None:
            layer_text = ",".join(str(path) for path in expected["layers"])
    if layer_text is None and layer_preset is None:
        if purpose == "discover":
            try:
                return tuple(resolve_feature_layers(backbone, None)), None
            except ValueError as exc:
                raise SpatialFeatureError(str(exc)) from exc
        layer_preset = "last"
    if purpose == "discover" and layer_preset is not None:
        raise SpatialFeatureError(
            "feature layer presets are not supported for discover; "
            "use --feature-layers to select one complete block"
        )
    if layer_preset is not None:
        try:
            depth = len(getattr(backbone, "blocks", ()))
            resolved = resolve_block_preset(layer_preset, depth)
        except ValueError as exc:
            raise SpatialFeatureError(str(exc)) from exc
        return tuple(resolved), str(layer_preset)
    try:
        resolved = resolve_feature_layers(backbone, layer_text)
    except ValueError as exc:
        raise SpatialFeatureError(str(exc)) from exc
    return tuple(resolved), None


def _shared_identity(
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
) -> dict[str, object]:
    grid_hw = (
        int(contract.input_hw[0]) // int(contract.patch_hw[0]),
        int(contract.input_hw[1]) // int(contract.patch_hw[1]),
    )
    return {
        "mode": mode,
        "product_id": product_id,
        "checkpoint_sha256": checkpoint_sha256,
        "branch": branch,
        "model_name": model_name,
        "source_preset": source_preset,
        "layers": list(layers),
        "layer": layers[0] if len(layers) == 1 else ",".join(layers),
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


def prepare_spatial_source(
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
) -> SpatialSource:
    """Open one shared spatial feature source for a task adapter."""
    if purpose not in ("discover", "semantic", "regions", "detect"):
        raise SpatialFeatureError(
            f"unknown feature source purpose {purpose!r}"
        )
    if (checkpoint is None) == (spatial_input is None):
        raise SpatialFeatureError(
            "exactly one of a checkpoint or a completed spatial product is required"
        )
    if branch not in FEATURE_BRANCHES:
        raise SpatialFeatureError(
            f"unknown feature branch {branch!r}; expected {FEATURE_BRANCHES}"
        )
    if feature_norm not in ("backbone", "none"):
        raise SpatialFeatureError(
            f"unknown feature norm {feature_norm!r}; expected 'backbone' or 'none'"
        )
    if spatial_input is not None:
        from ..spatial.storage import open_spatial_product
        from .features import resolve_block_preset

        try:
            reader = open_spatial_product(Path(spatial_input))
        except Exception as exc:  # noqa: BLE001
            raise SpatialFeatureError(f"cannot open the spatial product: {exc}") from exc
        try:
            contract = reader.contract
            if contract.aggregation != "per-layer" or list(
                contract.representation_paths
            ) != list(contract.layer_paths):
                raise SpatialFeatureError(
                    "spatial source consumes per-layer block grids only"
                )
            paths = list(contract.layer_paths)
            if layer_preset is not None:
                if layer is not None:
                    raise SpatialFeatureError(
                        "feature layers and feature layer preset are mutually exclusive"
                    )
                resolved_layers = resolve_block_preset(str(layer_preset), len(paths))
                preset = str(layer_preset)
            elif layer is not None:
                resolved_layers = tuple(
                    part.strip() for part in str(layer).split(",")
                )
                preset = None
            elif expected is not None and expected.get("layers") is not None:
                resolved_layers = tuple(str(path) for path in expected["layers"])
                preset = None
            else:
                resolved_layers = (paths[-1],)
                preset = None
            if not resolved_layers or any(path not in paths for path in resolved_layers):
                raise SpatialFeatureError(
                    f"the spatial product stores {paths}, not {list(resolved_layers)!r}"
                )
            if int(contract.norm == "backbone") != int(feature_norm == "backbone"):
                raise SpatialFeatureError(
                    f"the product stores norm {contract.norm!r}; requested {feature_norm!r}"
                )
            metadata = contract.model_identity if isinstance(contract.model_identity, Mapping) else {}
            stored_branch = str(metadata.get("weight_source"))
            if (stored_branch in FEATURE_BRANCHES and stored_branch != branch) or (
                stored_branch not in FEATURE_BRANCHES and branch == "student"
            ):
                raise SpatialFeatureError("requested branch disagrees with the cache contract")
            if extract_size not in (None, "", "auto"):
                try:
                    requested_size = int(extract_size)
                except (TypeError, ValueError):
                    raise SpatialFeatureError(
                        f"extract_size must be 'auto' or a positive integer, got {extract_size!r}"
                    ) from None
                if requested_size != int(contract.input_hw[0]):
                    raise SpatialFeatureError("requested size disagrees with the cache contract")
            width_by_path = {
                str(layer_spec.path): int(layer_spec.channels)
                for layer_spec in contract.layers
            }
            identity = _shared_identity(
                mode="spatial-product",
                product_id=reader.product_id,
                checkpoint_sha256=metadata.get("checkpoint_sha256"),
                branch=stored_branch,
                model_name=str(metadata.get("architecture")),
                source_preset=preset,
                layers=resolved_layers,
                contract=contract,
                width_by_path=width_by_path,
                norm=feature_norm,
                register_tokens=metadata.get("register_tokens"),
                added_register_tokens=metadata.get("added_register_tokens"),
            )
            problems = _expected_problems(identity, expected or {})
            if problems:
                raise SpatialFeatureError(
                    "the spatial product does not match the fitted feature contract: "
                    + "; ".join(problems)
                )
            source = SpatialSource(
                identity=identity,
                branch=branch,
                layer=resolved_layers[0],
                norm=feature_norm,
                reader=reader,
                position=contract.position,
                layers=resolved_layers,
                source_preset=preset,
                source_widths=tuple(int(width_by_path[path]) for path in resolved_layers),
                purpose="discover" if purpose == "discover" else purpose,
            )
        except BaseException:
            reader.close()
            raise
        return source

    from ..constants import IMAGENET_MEAN as MEAN, IMAGENET_STD as STD
    from ..data.provenance import snapshot_bytes
    from ..utils.checkpoint import load_checkpoint_bytes, resolve_checkpoint
    from ..utils.size import resolve_training_image_size, validate_input_size
    from .checkpoint import load_checkpoint_encoder
    from .features import resolve_feature_contract

    data, snapshot = snapshot_bytes(Path(checkpoint))
    payload = load_checkpoint_bytes(data)
    architecture = resolve_checkpoint(
        payload, "vit_tiny_patch16_224", prefer_student=branch == "student"
    )
    if ("teacher" in payload or "student" in payload) and (
        architecture.source_key != branch
    ):
        raise SpatialFeatureError(
            f"the checkpoint has no {branch!r} branch (source is "
            f"{architecture.source_key!r})"
        )
    recorded = int(resolve_training_image_size(payload))
    if extract_size in (None, "", "auto"):
        size = recorded
    else:
        try:
            size = int(extract_size)
        except (TypeError, ValueError):
            raise SpatialFeatureError(
                f"extract_size must be 'auto' or a positive integer, got {extract_size!r}"
            ) from None
        if size <= 0:
            raise SpatialFeatureError("extract_size must be positive")
    encoder, resolved = load_checkpoint_encoder(
        payload, architecture, image_size=size, allow_position_resample=True
    )
    validate_input_size(size, encoder, resolved.model_name)
    resolved_layers, preset = _resolve_shared_layers(
        encoder.backbone, layer, layer_preset, expected, purpose
    )
    if purpose == "discover":
        if len(resolved_layers) != 1:
            raise SpatialFeatureError(
                f"discover features need exactly one complete block, got {list(resolved_layers)}"
            )
        preset = None
    position = encoder_position_identity(encoder)
    if position is not None and position["policy"] == NATIVE_POLICY:
        position = None
    contract = resolve_feature_contract(
        encoder,
        size,
        resolved_layers,
        norm=feature_norm,
        model_identity={
            "architecture": resolved.model_name,
            "checkpoint_sha256": snapshot.sha256,
            "weight_source": resolved.source_key,
            "register_tokens": resolved.actual_register_tokens,
            "added_register_tokens": resolved.added_register_tokens,
        },
        normalization={"mean": list(MEAN), "std": list(STD), "space": "rgb01"},
        position=position,
    )
    width_by_path = {
        str(layer_spec.path): int(layer_spec.channels) for layer_spec in contract.layers
    }
    identity = _shared_identity(
        mode="checkpoint",
        product_id=None,
        checkpoint_sha256=snapshot.sha256,
        branch=str(resolved.source_key),
        model_name=str(resolved.model_name),
        source_preset=preset,
        layers=resolved_layers,
        contract=contract,
        width_by_path=width_by_path,
        norm=feature_norm,
        register_tokens=int(resolved.actual_register_tokens),
        added_register_tokens=int(resolved.added_register_tokens),
    )
    problems = _expected_problems(identity, expected or {})
    if problems:
        raise SpatialFeatureError(
            "the checkpoint does not match the fitted feature contract: "
            + "; ".join(problems)
        )
    resolved_device = resolve_device(device)
    encoder.to(resolved_device)
    encoder.eval()
    encoder.requires_grad_(False)
    return SpatialSource(
        identity=identity,
        branch=branch,
        layer=resolved_layers[0],
        norm=feature_norm,
        prepared=_Prepared(
            encoder=encoder,
            contract=contract,
            forward=SpatialFeatureForward(encoder, contract),
            device=resolved_device,
        ),
        position=position,
        layers=resolved_layers,
        source_preset=preset,
        source_widths=tuple(int(width_by_path[path]) for path in resolved_layers),
        purpose=purpose,
    )
