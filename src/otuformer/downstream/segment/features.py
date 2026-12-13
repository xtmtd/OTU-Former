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
    ) -> None:
        self.identity = dict(identity)
        self.branch = branch
        self.layer = layer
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
        with torch.set_grad_enabled(bool(requires_grad)):
            if feature_source == "block-grid":
                outputs = prepared.forward(batch)
                index = prepared.contract.layer_paths.index(self.layer)
                grid_batch = outputs[index]
            else:
                keys = capture_attention_keys(
                    prepared.encoder, batch, layer=self.layer
                )
                grid_batch = keys.permute(0, 2, 3, 1)
        grid_hw = tuple(int(value) for value in self.contract.grid_hw) if hasattr(
            self.contract, "grid_hw"
        ) else (
            int(self.contract.input_hw[0]) // int(self.contract.patch_hw[0]),
            int(self.contract.input_hw[1]) // int(self.contract.patch_hw[1]),
        )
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
        grids: list[SegmentGrid] = []
        for position, view in enumerate(views):
            grids.append(
                SegmentGrid(
                    image_key=view.image_key,
                    descriptors=descriptors[position].permute(2, 0, 1),
                    trace=view.trace,
                    coverage=view.coverage,
                    conservative_valid=view.conservative_valid,
                    identity={
                        **self.identity,
                        "feature_source": feature_source,
                        "source_rect": list(view.source_rect),
                    },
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
            layer = self.layer
            if layer not in view.features:
                raise SegmentFeatureError(
                    f"{row.image_key!r}/base does not store layer {layer!r}"
                )
            features = np.asarray(view.features[layer], dtype=np.float32)
            grids = SegmentGrid(
                image_key=row.image_key,
                descriptors=torch.from_numpy(features).permute(2, 0, 1),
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
            )
            yield grids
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
    """The comparable numeric part of a feature identity."""
    return {key: identity.get(key) for key in FEATURE_CONTRACT_KEYS}


def _expected_mismatches(
    identity: Mapping[str, object], expected: Mapping[str, object]
) -> list[str]:
    problems: list[str] = []
    for key in _IDENTITY_KEYS:
        if key in expected and key in identity and expected[key] != identity[key]:
            problems.append(f"{key}: stored {expected[key]!r} != actual {identity[key]!r}")
    return problems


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
) -> SegmentFeatureSource:
    """Verify and open exactly one frozen feature source."""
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
    if spatial_input is not None:
        source = _prepare_cached(
            Path(spatial_input),
            branch=branch,
            layer=layer,
            feature_norm=feature_norm,
            expected=expected,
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
    )


def _prepare_cached(
    path: Path,
    *,
    branch: str,
    layer: str | None,
    feature_norm: str,
    expected: Mapping[str, object] | None,
) -> SegmentFeatureSource:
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
    return SegmentFeatureSource(
        identity=identity,
        branch=branch,
        layer=resolved_layer,
        norm=feature_norm,
        reader=reader,
        position=contract.position,
    )


def cache_training_source(
    source: SegmentFeatureSource, rows: Sequence[SegmentRow], *,
    cache_dir: Path, batch_size: int, num_workers: int,
    phase_callback=None,
) -> SegmentFeatureSource:
    """Seal deterministic base views with the standard spatial writer."""
    import time
    from ...spatial.storage import SpatialWriter
    from ...spatial.records import SpatialSample
    from ...spatial.extractor import _base_view_views, publish_spatial_run

    started = time.monotonic()
    identity = dict(source.identity)
    if not Path(cache_dir).exists():
        writer = SpatialWriter(
            Path(cache_dir), contract=source.contract, layout="per-image",
            samples=[SpatialSample(r.image_key, r.image_sha256, r.width, r.height) for r in rows],
        )
        for grid in source.iter_grids(rows, feature_source="block-grid", batch_size=batch_size, num_workers=num_workers):
            output = grid.descriptors.permute(1, 2, 0).numpy()[None]
            writer.write(_base_view_views(grid, grid.trace, source.contract, [output], 0))
        writer.finish()
        if phase_callback is not None:
            phase_callback("manifest_written")
        publish_spatial_run(Path(cache_dir), {"status": "completed"}, include_log=False)
        if phase_callback is not None:
            phase_callback("provenance_written")
    cached = prepare_source(spatial_input=Path(cache_dir), branch=source.branch, layer=source.layer, feature_norm=source.norm)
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
