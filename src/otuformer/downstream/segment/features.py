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


class SegmentFeatureError(ValueError):
    """A feature source or descriptor cannot be verified."""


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


class SegmentFeatureSource:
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
    def __enter__(self) -> "SegmentFeatureSource":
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
            raise SegmentFeatureError("the feature source is closed")
        return self._prepared.contract

    @property
    def network_size(self) -> int:
        return int(self.contract.input_hw[0])

    # -- online views ----------------------------------------------------
    def prepare_views(
        self, requests: Sequence[ViewRequest], *, num_workers: int = 0
    ) -> Iterator[PreparedSegmentView]:
        """Prepare views on ordered loader workers; encoding stays on the caller."""
        if self._prepared is None:
            raise SegmentFeatureError(
                "a cached feature source cannot prepare augmented views"
            )
        if int(num_workers) < 0:
            raise SegmentFeatureError("num_workers must be non-negative")
        if num_workers:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=int(num_workers)) as workers:
                yield from workers.map(self._prepare_one, requests)
        else:
            for request in requests:
                yield self._prepare_one(request)

    def _prepare_one(self, request: ViewRequest) -> PreparedSegmentView:
        from PIL import Image

        row = request.row
        if row.image_snapshot is None:
            raise SegmentFeatureError(
                f"{row.image_key!r} has no original image available for online encoding"
            )
        if request.augmentation not in AUGMENTATIONS:
            raise SegmentFeatureError(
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
            image = _photometric(image, aug_rng)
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
        return PreparedSegmentView(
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
        views: Sequence[PreparedSegmentView],
        *,
        feature_source: str,
        requires_grad: bool = False,
        keep_device: bool = False,
    ) -> tuple[SegmentGrid, ...]:
        """Encode the exact prepared tensors once, in one batch."""
        if self._prepared is None:
            raise SegmentFeatureError(
                "a cached feature source cannot encode views; use iter_grids"
            )
        if feature_source not in FEATURE_SOURCES:
            raise SegmentFeatureError(
                f"unknown feature source {feature_source!r}; expected {FEATURE_SOURCES}"
            )
        if not views:
            return ()
        prepared = self._prepared
        size = self.network_size
        for view in views:
            if tuple(view.rgb.shape) != (3, size, size):
                raise SegmentFeatureError(
                    f"prepared view {view.image_key!r} is {tuple(view.rgb.shape)} but "
                    f"the contract fixes 3x{size}x{size}"
                )
        batch = torch.stack([view.rgb for view in views]).to(prepared.device)
        if feature_source == "attention-k" and len(self.layers) != 1:
            raise SegmentFeatureError(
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
                        raise SegmentFeatureError(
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
                raise SegmentFeatureError(
                    f"encoder produced grid {tuple(descriptors.shape[1:3])} but the "
                    f"contract fixes {grid_hw}"
                )
            selected_batches.append(descriptors)
        grids: list[SegmentGrid] = []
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
                SegmentGrid(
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
        rows: Sequence[SegmentRow],
        *,
        feature_source: str,
        batch_size: int,
        num_workers: int,
    ) -> Iterator[SegmentGrid]:
        """Deterministic whole-view grids for ``rows`` in selection order."""
        if int(batch_size) <= 0:
            raise SegmentFeatureError("batch_size must be positive")
        if self._reader is not None:
            yield from self._iter_cached(
                rows, feature_source=feature_source, batch_size=batch_size
            )
            return
        requests = [ViewRequest(row=row) for row in rows]
        prepared_views: list[PreparedSegmentView] = []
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
        rows: Sequence[SegmentRow],
        *,
        feature_source: str,
        batch_size: int,
    ) -> Iterator[SegmentGrid]:
        if feature_source != "block-grid":
            raise SegmentFeatureError(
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
                raise SegmentFeatureError(
                    f"cannot read the base view of {row.image_key!r}: {exc}"
                ) from exc
            if view.role != "base":
                raise SegmentFeatureError(
                    f"{row.image_key!r}/base is not a base view (role {view.role!r})"
                )
            if tuple(view.trace.view_wh) != size:
                raise SegmentFeatureError(
                    f"{row.image_key!r}/base geometry {tuple(view.trace.view_wh)} does "
                    f"not match the contract {size}"
                )
            layer_tensors: list[torch.Tensor] = []
            for layer in self.layers:
                if layer not in view.features:
                    raise SegmentFeatureError(
                        f"{row.image_key!r}/base does not store layer {layer!r}"
                    )
                features = np.asarray(view.features[layer], dtype=np.float32)
                layer_tensors.append(
                    torch.from_numpy(features).permute(2, 0, 1)
                )
            tensors = tuple(layer_tensors)
            grid = SegmentGrid(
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
    """Verify and open exactly one frozen feature source."""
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
    if spatial_input is not None:
        source = _prepare_cached(
            Path(spatial_input),
            branch=branch,
            layer=layer,
            feature_norm=feature_norm,
            expected=expected,
            purpose=purpose,
            layer_preset=layer_preset,
        )
        stored_branch = source.identity["branch"]
        if (stored_branch in FEATURE_BRANCHES and stored_branch != branch) or (
            stored_branch not in FEATURE_BRANCHES and branch == "student"
        ):
            source.close()
            raise SegmentFeatureError("requested branch disagrees with the cache contract")
        if extract_size not in (None, "", "auto") and int(extract_size) != source.network_size:
            source.close()
            raise SegmentFeatureError("requested size disagrees with the cache contract")
        return source

    from ...constants import IMAGENET_MEAN as MEAN, IMAGENET_STD as STD

    data, snapshot = snapshot_bytes(Path(checkpoint))
    payload = load_checkpoint_bytes(data)
    architecture = resolve_checkpoint(
        payload, "vit_tiny_patch16_224", prefer_student=branch == "student"
    )
    if ("teacher" in payload or "student" in payload) and (
        architecture.source_key != branch
    ):
        raise SegmentFeatureError(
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
            raise SegmentFeatureError(
                f"extract_size must be 'auto' or a positive integer, got {extract_size!r}"
            ) from None
        if size <= 0:
            raise SegmentFeatureError("extract_size must be positive")
    encoder, resolved = load_checkpoint_encoder(
        payload, architecture, image_size=size, allow_position_resample=True
    )
    validate_input_size(size, encoder, resolved.model_name)

    if purpose == "discover":
        if layer_preset is not None:
            raise SegmentFeatureError(
                "feature layer presets are not supported for discover; "
                "use --feature-layers to select one complete block"
            )
        try:
            resolved_layers = resolve_feature_layers(encoder.backbone, layer)
        except ValueError as exc:
            raise SegmentFeatureError(str(exc)) from exc
        if len(resolved_layers) != 1:
            raise SegmentFeatureError(
                "segment features need exactly one complete block, got "
                f"{list(resolved_layers)}"
            )
        resolved_layer = resolved_layers[0]
        position = encoder_position_identity(encoder)
        if position is not None and position["policy"] == NATIVE_POLICY:
            position = None
        contract = resolve_feature_contract(
            encoder,
            size,
            (resolved_layer,),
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
        resolved_device = resolve_device(device)
        encoder.to(resolved_device)
        encoder.eval()
        encoder.requires_grad_(False)
        grid_hw = (
            int(contract.input_hw[0]) // int(contract.patch_hw[0]),
            int(contract.input_hw[1]) // int(contract.patch_hw[1]),
        )
        identity: dict[str, object] = {
            "mode": "checkpoint",
            "checkpoint_sha256": snapshot.sha256,
            "branch": str(resolved.source_key),
            "model_name": str(resolved.model_name),
            "layer": resolved_layer,
            "norm": feature_norm,
            "input_hw": [size, size],
            "patch_hw": [int(contract.patch_hw[0]), int(contract.patch_hw[1])],
            "grid_hw": [grid_hw[0], grid_hw[1]],
            "position": None if position is None else dict(position),
            "product_id": None,
        }
        problems = _expected_mismatches(identity, expected or {})
        if problems:
            raise SegmentFeatureError(
                "the checkpoint does not match the fitted feature contract: "
                + "; ".join(problems)
            )
        return SegmentFeatureSource(
            identity=identity,
            branch=branch,
            layer=resolved_layer,
            norm=feature_norm,
            prepared=_Prepared(
                encoder=encoder,
                contract=contract,
                forward=SpatialFeatureForward(encoder, contract),
                device=resolved_device,
            ),
            position=position,
            layers=(resolved_layer,),
            source_preset=None,
            source_widths=(int(contract.layers[0].channels),),
            purpose="discover",
        )

    expected_norm = _validate_semantic_expected(expected)
    resolved_layers, preset = _resolve_semantic_layers(
        encoder.backbone, layer, layer_preset, expected_norm
    )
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
        str(layer_spec.path): int(layer_spec.channels)
        for layer_spec in contract.layers
    }
    identity = _semantic_identity(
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
    if expected_norm is not None:
        problems = _semantic_expected_problems(identity, expected_norm)
        if problems:
            raise SegmentFeatureError(
                "the checkpoint does not match the fitted feature contract: "
                + "; ".join(problems)
            )
    resolved_device = resolve_device(device)
    encoder.to(resolved_device)
    encoder.eval()
    encoder.requires_grad_(False)
    return SegmentFeatureSource(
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


def _prepare_cached(
    path: Path,
    *,
    branch: str,
    layer: str | None,
    feature_norm: str,
    expected: Mapping[str, object] | None,
    purpose: str = "discover",
    layer_preset: str | None = None,
) -> SegmentFeatureSource:
    if purpose in ("semantic", "regions"):
        return _prepare_cached_semantic(
            path,
            branch=branch,
            layer=layer,
            feature_norm=feature_norm,
            expected=expected,
            layer_preset=layer_preset,
            purpose=purpose,
        )
    if layer_preset is not None:
        raise SegmentFeatureError(
            "feature layer presets are not supported for discover; "
            "use --feature-layers to select one complete block"
        )
    from ...spatial.storage import open_spatial_product

    try:
        reader = open_spatial_product(path)
    except Exception as exc:  # noqa: BLE001 - one actionable feature error
        raise SegmentFeatureError(f"cannot open the spatial product: {exc}") from exc
    contract = reader.contract
    if contract.aggregation != "per-layer" or list(
        contract.representation_paths
    ) != list(contract.layer_paths):
        # A fused or reordered representation has no single source block to
        # consume here. Refuse it before any model, head or output work rather
        # than silently picking a source or recomputing features.
        saved = sorted(contract.representation_paths)
        reader.close()
        raise SegmentFeatureError(
            f"the spatial product stores {contract.aggregation!r} outputs {saved}; "
            "segmentation consumes legacy-equivalent per-layer block grids only. "
            "Extract with --feature-aggregation per-layer to use it here."
        )
    paths = list(contract.layer_paths)
    resolved_layer = layer or paths[-1]
    if resolved_layer not in paths:
        reader.close()
        raise SegmentFeatureError(
            f"the product stores {paths}, not {resolved_layer!r}"
        )
    if int(contract.norm == "backbone") != int(feature_norm == "backbone"):
        reader.close()
        raise SegmentFeatureError(
            f"the product stores norm {contract.norm!r}; requested {feature_norm!r}"
        )
    grid_hw = (
        int(contract.input_hw[0]) // int(contract.patch_hw[0]),
        int(contract.input_hw[1]) // int(contract.patch_hw[1]),
    )
    identity: dict[str, object] = {
        "mode": "spatial-product",
        "checkpoint_sha256": contract.model_identity.get("checkpoint_sha256"),
        "branch": str(contract.model_identity.get("weight_source")),
        "model_name": str(contract.model_identity.get("architecture")),
        "layer": resolved_layer,
        "norm": feature_norm,
        "input_hw": [int(contract.input_hw[0]), int(contract.input_hw[1])],
        "patch_hw": [int(contract.patch_hw[0]), int(contract.patch_hw[1])],
        "grid_hw": [grid_hw[0], grid_hw[1]],
        "position": contract.position,
        "product_id": reader.product_id,
    }
    problems = _expected_mismatches(identity, expected or {})
    if problems:
        reader.close()
        raise SegmentFeatureError(
            "the spatial product does not match the fitted feature contract: "
            + "; ".join(problems)
        )
    width_by_path = {
        str(layer_spec.path): int(layer_spec.channels)
        for layer_spec in contract.layers
    }
    return SegmentFeatureSource(
        identity=identity,
        branch=branch,
        layer=resolved_layer,
        norm=feature_norm,
        reader=reader,
        position=contract.position,
        layers=(resolved_layer,),
        source_preset=None,
        source_widths=(width_by_path.get(resolved_layer, 0),),
        purpose="discover",
    )


def _prepare_cached_semantic(
    path: Path,
    *,
    branch: str,
    layer: str | None,
    feature_norm: str,
    expected: Mapping[str, object] | None,
    layer_preset: str | None,
    purpose: str = "semantic",
) -> SegmentFeatureSource:
    import json
    from ...spatial.storage import open_spatial_product

    fusion_label = "region discovery" if purpose == "regions" else "segmentation"
    eval_label = "region discovery" if purpose == "regions" else "semantic fusion"
    expected_norm = _validate_semantic_expected(expected)
    reader = None
    try:
        try:
            reader = open_spatial_product(path)
        except Exception as exc:  # noqa: BLE001 - one actionable feature error
            raise SegmentFeatureError(
                f"cannot open the spatial product: {exc}"
            ) from exc
        contract = reader.contract
        if contract.aggregation != "per-layer" or list(
            contract.representation_paths
        ) != list(contract.layer_paths):
            raise SegmentFeatureError(
                f"{fusion_label} consumes per-layer block grids only; "
                "fused spatial products are unsupported"
            )
        # Semantic eligibility checks base-view metadata before any source work.
        try:
            record = json.loads(
                (Path(path) / "run_provenance.json").read_text(encoding="utf-8")
            )
            effective = record.get("effective") if isinstance(record, Mapping) else None
            transform = (
                effective.get("eval_transform")
                if isinstance(effective, Mapping)
                else None
            )
        except (OSError, ValueError, TypeError):
            transform = None
        if not isinstance(transform, str) or not transform:
            raise SegmentFeatureError(
                f"{eval_label} requires recorded "
                "eval_transform=whole-specimen-pad; product metadata is missing; "
                "re-extract features"
            )
        if transform != "whole-specimen-pad":
            raise SegmentFeatureError(
                f"{eval_label} requires eval_transform=whole-specimen-pad; "
                f"product records {transform}; re-extract features"
            )
        if int(contract.norm == "backbone") != int(feature_norm == "backbone"):
            raise SegmentFeatureError(
                f"the product stores norm {contract.norm!r}; requested {feature_norm!r}"
            )

        metadata = contract.model_identity if isinstance(
            contract.model_identity, Mapping
        ) else {}
        architecture = metadata.get("architecture")
        if not isinstance(architecture, str) or not architecture.strip():
            raise SegmentFeatureError(
                "the spatial product architecture metadata is missing; "
                "re-extract features"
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
            raise SegmentFeatureError(
                "the spatial product register metadata is missing or invalid; "
                "re-extract features"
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
                except Exception as exc:  # noqa: BLE001 - architecture is untrusted metadata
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
                depth = len(blocks)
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
                    backbone, layer, layer_preset, expected_norm
                )
            finally:
                del blocks
                del backbone
                del probe

        contract_patch = (int(contract.patch_hw[0]), int(contract.patch_hw[1]))
        if probe_patch != contract_patch:
            raise SegmentFeatureError(
                f"the spatial product patch size {contract_patch} does not match "
                f"the architecture patch size {probe_patch}; re-extract features"
            )
        for layer_spec in contract.layers:
            if int(layer_spec.channels) != width:
                raise SegmentFeatureError(
                    f"the spatial product channel width {int(layer_spec.channels)} "
                    f"does not match the architecture width {width}"
                )
        if prefix != int(contract.prefix_tokens):
            raise SegmentFeatureError(
                f"the spatial product prefix token count {int(contract.prefix_tokens)} "
                f"does not match the architecture prefix count {prefix}"
            )
        if registers != recorded_register:
            raise SegmentFeatureError(
                f"the spatial product register metadata records {recorded_register} "
                f"token(s) but the architecture has {registers}"
            )

        paths = list(contract.layer_paths)
        for path_name in resolved_layers:
            if path_name not in paths:
                raise SegmentFeatureError(
                    f"the spatial product stores {paths}, not {path_name!r}; "
                    "re-extract features"
                )
        width_by_path = {
            str(layer_spec.path): int(layer_spec.channels)
            for layer_spec in contract.layers
        }
        identity = _semantic_identity(
            mode="spatial-product",
            product_id=reader.product_id,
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
        if expected_norm is not None:
            problems = _semantic_expected_problems(identity, expected_norm)
            if problems:
                raise SegmentFeatureError(
                    "the spatial product does not match the fitted feature contract: "
                    + "; ".join(problems)
                )
        return SegmentFeatureSource(
            identity=identity,
            branch=branch,
            layer=resolved_layers[0],
            norm=feature_norm,
            reader=reader,
            position=contract.position,
            layers=resolved_layers,
            source_preset=preset,
            source_widths=tuple(
                int(width_by_path[path_name]) for path_name in resolved_layers
            ),
            purpose=purpose,
        )
    except BaseException:
        if reader is not None:
            reader.close()
        raise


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
