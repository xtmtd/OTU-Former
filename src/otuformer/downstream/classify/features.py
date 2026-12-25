"""Frozen final-CLS feature extraction for downstream tasks (design §4.2).

The read path is exactly the one ``extract --token-mode cls`` uses: rebuild the
encoder from a resolved checkpoint, run ``backbone.forward_features`` in eval
mode with no gradients and read index 0 of the final normalized token sequence.
Nothing here touches a projector, an ArcFace head or a spatial grid.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import monotonic
from typing import Any, Iterable, NamedTuple, Sequence

import torch
from torch.utils.data import DataLoader
from otuformer.utils.progress import progress as _progress
from PIL import Image

from otuformer.data.provenance import read_verified_bytes

from otuformer.embedding.record_dataset import RecordImageDataset
from otuformer.utils.checkpoint import (
    CheckpointArchitecture,
    final_cls_encoder_binding,
    is_final_cls_payload,
    load_checkpoint_bytes,
    require_final_cls_capability,
    resolve_checkpoint,
    validate_final_cls_payload,
)
from otuformer.vision.checkpoint import load_checkpoint_encoder, load_final_cls_encoder
from otuformer.utils.device import resolve_device
from otuformer.utils.size import resolve_training_image_size, validate_input_size

from .data import FeatureTable, Selection
from .head import FINAL_CLS_BRANCH, FINAL_CLS_SOURCE_KIND
from otuformer.utils.reproducibility import (
    loader_generator,
    seed_dataloader_worker,
)

#: Backbone output used as the image-level feature.
CLS_LAYER = "backbone.final_norm.cls_token_0"


@dataclass(frozen=True)
class FeatureIdentity:
    """Everything that makes two feature vectors comparable (design §4.2)."""

    mode: str
    checkpoint_sha256: str | None = None
    branch: str | None = None
    model_name: str | None = None
    embedding_head: str | None = None
    layer: str = CLS_LAYER
    norm: str = "backbone final norm, no extra cosine normalization"
    image_size: int | None = None
    eval_transform: str = "center-crop"
    feature_id: str | None = None
    width: int = 0
    legacy_branch_aliases: tuple[str, ...] = ()
    #: ``None`` for a legacy/SSL/metric source; the type discriminator of an
    #: adapted final-CLS source. Omitted from ``as_record`` when ``None`` so old
    #: identity records keep their exact key set.
    source_kind: str | None = None
    cls_feature_contract_sha256: str | None = None
    readout_descriptor: str | None = None
    #: A3 multi-view descriptor recipe; omitted for single-view records.
    inference_recipe: Mapping[str, Any] | None = None

    def as_record(self) -> dict[str, Any]:
        record = {
            "mode": self.mode,
            "checkpoint_sha256": self.checkpoint_sha256,
            "branch": self.branch,
            "model_name": self.model_name,
            "embedding_head": self.embedding_head,
            "layer": self.layer,
            "norm": self.norm,
            "image_size": self.image_size,
            "eval_transform": self.eval_transform,
            "feature_id": self.feature_id,
            "width": self.width,
            "legacy_branch_aliases": list(self.legacy_branch_aliases),
        }
        if self.source_kind is not None:
            record["source_kind"] = self.source_kind
        if self.cls_feature_contract_sha256 is not None:
            record["cls_feature_contract_sha256"] = self.cls_feature_contract_sha256
        if self.readout_descriptor is not None:
            record["readout_descriptor"] = self.readout_descriptor
        if self.inference_recipe is not None:
            from otuformer.vision.global_multiscale import (
                validate_descriptor_inference_recipe,
            )

            record["inference_recipe"] = validate_descriptor_inference_recipe(
                self.inference_recipe
            )
        return record


@dataclass(frozen=True)
class FeatureBatch:
    """Ordered features for one selection, with what produced them."""

    selection: Selection
    table: FeatureTable
    identity: FeatureIdentity
    settings: dict[str, Any] = field(default_factory=dict)


#: Prepared encoder plus the exact bytes it was rebuilt from.
class PreparedEncoder(NamedTuple):
    encoder: torch.nn.Module
    architecture: CheckpointArchitecture
    recorded_size: int
    #: Head encoder binding for the consumed encoder file; ``None`` for legacy sources.
    binding: dict[str, Any] | None
    #: Kept last: ``prepared[-1]`` is the historical identity accessor.
    identity: FeatureIdentity



def _verify_product_normalization(contract, size: int) -> None:
    """Require the recorded RGB normalization to be the reader's own recipe."""
    from otuformer.embedding.extractor import _transform_normalization
    from otuformer.training.dataset import build_eval_transform

    actual = _transform_normalization(
        build_eval_transform(str(contract["eval_transform"]), int(size))
    )
    if actual != dict(contract["normalization"]):
        raise ValueError(
            "the final-CLS encoder product records normalization "
            f"{dict(contract['normalization'])!r} but this codebase's "
            f"{contract['eval_transform']!r} recipe is {actual!r}"
        )


def prepare_encoder(
    checkpoint,
    *,
    branch,
    eval_transform,
    model_name,
    image_size,
    branch_explicit: bool = False,
):
    """Load one frozen encoder and resolve feature identity without inference.

    A final-CLS encoder product dispatches before the legacy teacher/student
    branch guard: its single source is fixed, so an explicitly supplied branch
    is a conflict rather than a default. An omitted branch resolves to
    ``final-cls``.
    """
    from otuformer.data.provenance import snapshot_bytes

    if branch not in ("teacher", "student"):
        raise ValueError(f"unknown checkpoint branch {branch!r}; choose 'teacher' or 'student'")
    data, snapshot = snapshot_bytes(checkpoint)
    payload = load_checkpoint_bytes(data)
    if is_final_cls_payload(payload):
        return _prepare_final_cls_encoder(
            payload,
            sha256=snapshot.sha256,
            eval_transform=eval_transform,
            image_size=image_size,
            branch_explicit=branch_explicit,
        )
    require_final_cls_capability(payload, "classify")
    architecture = resolve_checkpoint(payload, model_name, prefer_student=branch == "student")
    if ("teacher" in payload or "student" in payload) and architecture.source_key != branch:
        raise ValueError(f"checkpoint has no requested SSL branch {branch!r}; available source is {architecture.source_key!r}")
    recorded_size = resolve_training_image_size(payload)
    size = int(image_size) if image_size else int(recorded_size)
    encoder, architecture = load_checkpoint_encoder(payload, architecture, image_size=size)
    validate_input_size(size, encoder, architecture.model_name)
    encoder.eval().requires_grad_(False)
    identity = FeatureIdentity(
        mode="checkpoint",
        checkpoint_sha256=snapshot.sha256,
        branch=architecture.source_key,
        model_name=architecture.model_name,
        embedding_head=architecture.embedding_head,
        image_size=size,
        eval_transform=eval_transform,
        width=int(encoder.backbone.num_features),
        legacy_branch_aliases=("teacher", "student") if (
            "teacher" not in payload and "student" not in payload
            and architecture.source_key in ("model_state_dict", "model")
        ) else (),
    )
    return PreparedEncoder(encoder, architecture, recorded_size, None, identity)


def _prepare_final_cls_encoder(
    payload,
    *,
    sha256,
    eval_transform,
    image_size,
    branch_explicit,
):
    """Rebuild the fixed `final-cls` source of a final-CLS encoder product."""
    if branch_explicit:
        raise ValueError(
            "a final-CLS encoder product has one fixed source; omit "
            "--feature-branch instead of requesting a teacher/student branch"
        )
    require_final_cls_capability(payload, "classify")
    validated = validate_final_cls_payload(payload)
    config = validated["config"]
    contract = validated["feature_contract"]
    size = int(config["image_size"])
    if eval_transform != contract["eval_transform"]:
        raise ValueError(
            "the final-CLS encoder product records the preprocessing "
            f"{contract['eval_transform']!r}; got --eval-transform "
            f"{eval_transform!r}. Its feature contract cannot be redefined by a "
            "request."
        )
    _verify_product_normalization(contract, size)
    if image_size is not None and int(image_size) != size:
        raise ValueError(
            "a final-CLS encoder product carries its own input size "
            f"{size}; --image-size {image_size} would need a resampled lattice "
            "that this product does not store"
        )
    encoder = load_final_cls_encoder(payload)
    validate_input_size(size, encoder, config["model_name"])
    encoder.eval().requires_grad_(False)
    width = int(validated["feature_contract"]["width"])
    identity = FeatureIdentity(
        mode="checkpoint",
        checkpoint_sha256=sha256,
        branch=FINAL_CLS_BRANCH,
        source_kind=FINAL_CLS_SOURCE_KIND,
        model_name=str(config["model_name"]),
        embedding_head=None,
        image_size=size,
        eval_transform=contract["eval_transform"],
        width=width,
        legacy_branch_aliases=(),
    )
    architecture = CheckpointArchitecture(
        model_name=str(config["model_name"]),
        embedding_dim=width,
        embedding_head="",
        state_dict=validated["backbone_state_dict"],
        source_key=FINAL_CLS_BRANCH,
        model_name_from_metadata=True,
        actual_register_tokens=int(config["register_tokens"]),
        added_register_tokens=int(config["added_register_tokens"]),
    )
    return PreparedEncoder(
        encoder,
        architecture,
        size,
        final_cls_encoder_binding(payload, sha256),
        identity,
    )


def augmentation_config(profile, size):
    from otuformer.training.dataset import (
        build_finetune_augmentation_config, build_pretrain_augmentation_config,
    )

    if profile == "conservative":
        return build_finetune_augmentation_config(profile, size)
    if profile == "global-barcode":
        return build_pretrain_augmentation_config(profile, size, size, 0)
    return {"profile": "none"}


class AugmentedImageDataset(RecordImageDataset):
    def __init__(
        self, selection: Selection, size: int, profile: str, seed: int, epoch: int,
        *, patch_support_spec: tuple[tuple[int, int], tuple[int, int]] | None = None,
    ):
        from otuformer.training.dataset import _ConservativeTransform, _build_pretrain_view_transform

        super().__init__(
            selection.records_bundle(), size, patch_support_spec=patch_support_spec
        )
        if len(self.records) != len(selection.ids):
            raise ValueError("selected IDs do not align with the resolved image records")
        self.ids = selection.ids
        self.output_ids = tuple(record.output_id for record in self.records)
        self.seed, self.epoch = seed, epoch
        config = augmentation_config(profile, size)
        self.view = (
            _ConservativeTransform(config) if profile == "conservative"
            else _build_pretrain_view_transform(config, "global", config["blur"]["probabilities"][0])
        )
        self.transform = self._augmented

    def _augmented(self, image):
        from otuformer.training.dataset import _estimate_background_color

        return self.view(image, _estimate_background_color(image))

    def __getitem__(self, index):
        from otuformer.training.dataset import _estimate_background_color, support_weights_from_trace

        key = json.dumps([self.seed, self.epoch, self.ids[index]], ensure_ascii=False).encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            if self.patch_support_spec is None:
                return self._tensor(index), self.output_ids[index]
            record = self.records[index]
            data = read_verified_bytes(self._verified_snapshot(record))
            with Image.open(io.BytesIO(data)) as image:
                rgb = image.convert("RGB")
            fill = _estimate_background_color(rgb)
            try:
                tensor, trace = self.view.transform_with_geometry(rgb, fill)
                support = support_weights_from_trace(trace, self.patch_support_spec)
            except (AttributeError, ValueError) as exc:
                raise ValueError(
                    f"sample {record.image_key!r}: augmentation view cannot provide "
                    f"an exact support trace: {exc}"
                ) from exc
            return tensor, self.output_ids[index], support


def extract_final_cls(
    checkpoint: Path,
    selection: Selection,
    *,
    branch: str = "teacher",
    batch_size: int = 32,
    device: str = "auto",
    eval_transform: str = "center-crop",
    num_workers: int = 0,
    model_name: str = "vit_tiny_patch16_224",
    image_size: int | None = None,
    prepared=None,
    progress: bool = False,
    augmentation: str = "none",
    seed: int = 42,
    epoch: int | None = None,
    on_batch=None,
    tta_scales: Sequence[int] = (),
) -> FeatureBatch:
    """Extract frozen final-CLS features for one validated selection."""
    if selection.image_root is None:
        raise ValueError(
            "checkpoint feature mode needs an image root; pass --input-images-dir"
        )
    if not selection.records:
        raise ValueError(
            f"selection {selection.path} carries no resolved image records; read it "
            "with an image root first"
        )
    checkpoint = Path(checkpoint)
    resolve = resolve_device(device)
    prepared = prepared or prepare_encoder(
        checkpoint, branch=branch, eval_transform=eval_transform,
        model_name=model_name, image_size=image_size,
    )
    encoder, architecture, recorded_size, _binding, identity = prepared
    size = identity.image_size
    encoder.to(resolve)

    dataset = (
        RecordImageDataset(selection.records_bundle(), size, eval_transform=eval_transform)
        if augmentation == "none"
        else AugmentedImageDataset(selection, size, augmentation, seed, epoch)
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        generator=loader_generator(int(seed)),
        worker_init_fn=seed_dataloader_worker,
    )
    identity = replace(identity, width=int(encoder.backbone.num_features))
    settings = {
        "checkpoint": str(checkpoint),
        "branch": branch,
        "model_name": architecture.model_name,
        "model_name_from_metadata": architecture.model_name_from_metadata,
        "source_key": architecture.source_key,
        "checkpoint_image_size": int(recorded_size),
        "requested_student": branch == "student",
        "eval_transform": eval_transform,
        "effective_image_size": size,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "requested_device": device,
        "device": str(resolve),
        "register_tokens": {
            "actual": architecture.actual_register_tokens,
            "added": architecture.added_register_tokens,
        },
        "frozen_parameters": True,
        "token_mode": "cls",
        "feature_layer": None,
        "use_projector_output": False,
    }
    phase = selection.role if epoch is None else f"{selection.role} epoch={epoch} augmentation={augmentation}"
    raw_tta = _normalize_classify_tta_scales(tta_scales)
    if raw_tta:
        if augmentation != "none" or on_batch is not None:
            raise ValueError(
                "--tta-scales is not supported for training augmentation or "
                "per-batch training hooks"
            )
        from otuformer.vision.inference_views import plan_inference_sizes
        from otuformer.vision.global_multiscale import descriptor_inference_recipe
        from otuformer.utils.size import resolve_backbone_patch_size

        patch_size = resolve_backbone_patch_size(encoder)
        if patch_size is None:
            raise ValueError(
                "--tta-scales cannot adapt a source without a declared patch size"
            )
        view_sizes = plan_inference_sizes(
            int(size), raw_tta, patch_size=int(patch_size)
        )
        recipe = descriptor_inference_recipe(
            int(size), view_sizes, eval_transform
        )
        return _extract_final_cls_multiview(
            encoder=encoder,
            selection=selection,
            checkpoint=checkpoint,
            sizes=view_sizes,
            batch_size=batch_size,
            device=resolve,
            eval_transform=eval_transform,
            num_workers=num_workers,
            seed=seed,
            progress=progress,
            phase=phase,
            settings=settings,
            identity=replace(identity, inference_recipe=recipe),
            recipe=recipe,
        )
    vectors: list[torch.Tensor] = []
    ids: list[str] = []
    started = monotonic()
    if progress:
        print(f"[Stage] Encoding {selection.row_count} {phase} images")
    terminal = getattr(sys.stderr, "terminal", sys.stderr)
    show_progress = progress and terminal.isatty()
    with torch.no_grad():
        for batch in _progress(loader, desc=f"Encode {selection.role}", disable=not show_progress):
            images, image_ids = batch[:2]
            images = images.to(resolve)
            features = encoder.backbone.forward_features(images)
            if isinstance(features, dict):
                features = features["x"]
            vectors.append(features[:, 0].detach().cpu())
            offset = len(ids)
            image_ids = list(image_ids)
            expected_image_ids = tuple(
                record.output_id for record in selection.records[offset:offset + len(image_ids)]
            )
            if tuple(image_ids) != expected_image_ids:
                raise ValueError("the encoder returned image records in an unexpected order")
            ids.extend(selection.ids[offset:offset + len(image_ids)])
            if on_batch is not None:
                on_batch(
                    ids[offset:],
                    vectors[-1].to(torch.float64).numpy(),
                    settings,
                    identity,
                )
    if not vectors:
        raise ValueError(f"selection {selection.path} produced no images to encode")
    matrix = torch.cat(vectors, dim=0).to(torch.float64).numpy()
    if len(ids) != len(selection.ids):
        raise ValueError(
            "the encoder returned a different row count from the validated selection; "
            f"expected {len(selection.ids)} rows and got {len(ids)}"
        )
    if progress:
        print(f"[Stage] Encoded {len(ids)} {phase} images in {monotonic() - started:.2f}s")
    reference = build_feature_table(
        matrix, ids, checkpoint, identity=identity.as_record()
    )
    return FeatureBatch(
        selection=selection, table=reference, identity=identity, settings=settings
    )


def _normalize_classify_tta_scales(tta_scales) -> tuple[int, ...]:
    if tta_scales in (None, ()):
        return ()
    if isinstance(tta_scales, (str, bytes)) or not isinstance(
        tta_scales, (list, tuple)
    ):
        raise ValueError(
            "--tta-scales must be an explicit sequence of positive integer sizes"
        )
    values: list[int] = []
    for value in tta_scales:
        if type(value) is not int or value <= 0:
            raise ValueError(
                "--tta-scales must be an explicit sequence of positive integer sizes"
            )
        values.append(value)
    return tuple(values)


def _extract_final_cls_multiview(
    *,
    encoder,
    selection: Selection,
    checkpoint: Path,
    sizes: tuple[int, ...],
    batch_size: int,
    device,
    eval_transform: str,
    num_workers: int,
    seed: int,
    progress: bool,
    phase: str,
    settings: dict[str, Any],
    identity: FeatureIdentity,
    recipe: dict[str, Any],
) -> FeatureBatch:
    from otuformer.vision.global_multiscale import mean_l2_descriptors

    started = monotonic()
    view_matrices: list[torch.Tensor] = []
    ids: list[str] = []
    for view_index, size in enumerate(sizes):
        dataset = RecordImageDataset(
            selection.records_bundle(), size, eval_transform=eval_transform
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            generator=loader_generator(int(seed)),
            worker_init_fn=seed_dataloader_worker,
        )
        vectors: list[torch.Tensor] = []
        view_ids: list[str] = []
        if progress:
            print(
                f"[Stage] Encoding {selection.row_count} {phase} images "
                f"view {view_index + 1}/{len(sizes)} ({size}px)"
            )
        terminal = getattr(sys.stderr, "terminal", sys.stderr)
        show_progress = progress and terminal.isatty()
        with torch.no_grad():
            for batch in _progress(
                loader,
                desc=f"Encode {selection.role}",
                disable=not show_progress,
            ):
                images, image_ids = batch[:2]
                images = images.to(device)
                features = encoder.backbone.forward_features(images)
                if isinstance(features, dict):
                    features = features["x"]
                vectors.append(features[:, 0].detach().cpu())
                offset = len(view_ids)
                image_ids = list(image_ids)
                expected = tuple(
                    record.output_id
                    for record in selection.records[offset : offset + len(image_ids)]
                )
                if tuple(image_ids) != expected:
                    raise ValueError(
                        "the encoder returned image records in an unexpected order"
                    )
                view_ids.extend(selection.ids[offset : offset + len(image_ids)])
        if not vectors:
            raise ValueError(
                f"selection {selection.path} produced no images to encode"
            )
        if view_index == 0:
            ids = view_ids
        elif view_ids != ids:
            raise ValueError("multi-scale encoder views returned different rows")
        view_matrices.append(torch.cat(vectors, dim=0).to(torch.float64))
    if len(ids) != len(selection.ids):
        raise ValueError(
            "the encoder returned a different row count from the validated selection; "
            f"expected {len(selection.ids)} rows and got {len(ids)}"
        )
    matrix = mean_l2_descriptors(view_matrices).to(torch.float64).numpy()
    if progress:
        print(
            f"[Stage] Encoded {len(ids)} {phase} images in "
            f"{monotonic() - started:.2f}s"
        )
    settings = dict(settings)
    settings["tta_scales"] = list(recipe["sizes"][1:])
    settings["view_image_sizes"] = list(recipe["sizes"])
    settings["inference_recipe"] = dict(recipe)
    reference = build_feature_table(
        matrix, ids, checkpoint, identity=identity.as_record()
    )
    return FeatureBatch(
        selection=selection, table=reference, identity=identity, settings=settings
    )


def _view_cls_readout_contract(contract, size: int):
    from dataclasses import replace

    if int(contract.input_hw[0]) == int(size) and int(contract.input_hw[1]) == int(size):
        return contract
    lattice = (
        int(size) // int(contract.patch_hw[0]),
        int(size) // int(contract.patch_hw[1]),
    )
    layers = tuple(replace(layer, grid_hw=lattice) for layer in contract.layers)
    position = contract.position
    if position is not None:
        from otuformer.utils.position import (
            NATIVE_POLICY,
            RESAMPLE_POLICY,
            validate_position_identity,
        )

        updated = dict(position)
        native = tuple(position["native_input_hw"])
        updated["target_input_hw"] = [int(size), int(size)]
        updated["target_grid_hw"] = [lattice[0], lattice[1]]
        updated["policy"] = (
            NATIVE_POLICY if native == (int(size), int(size)) else RESAMPLE_POLICY
        )
        position = validate_position_identity(updated)
    from otuformer.vision.features import validate_cls_readout_contract

    return validate_cls_readout_contract(
        replace(
            contract,
            input_hw=(int(size), int(size)),
            layers=layers,
            position=position,
        )
    )


def extract_final_cls_views(
    selection: Selection,
    *,
    prepared,
    sizes: Sequence[int],
    batch_size: int = 32,
    device: str = "auto",
    eval_transform: str = "center-crop",
    num_workers: int = 0,
    seed: int = 42,
    progress: bool = False,
) -> list[FeatureBatch]:
    """Encode each requested view independently for classification fusion."""
    if selection.image_root is None:
        raise ValueError(
            "checkpoint feature mode needs an image root; pass --input-images-dir"
        )
    if not selection.records:
        raise ValueError(
            f"selection {selection.path} carries no resolved image records; read it "
            "with an image root first"
        )
    encoder, architecture, recorded_size, _binding, identity = prepared
    resolve = resolve_device(device)
    encoder.to(resolve)
    base_size = int(identity.image_size)
    base_identity = replace(identity, width=int(encoder.backbone.num_features))
    batches: list[FeatureBatch] = []
    for view_index, size in enumerate(sizes):
        data = RecordImageDataset(
            selection.records_bundle(), int(size), eval_transform=eval_transform
        )
        loader = DataLoader(
            data,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            generator=loader_generator(int(seed)),
            worker_init_fn=seed_dataloader_worker,
        )
        vectors: list[torch.Tensor] = []
        ids: list[str] = []
        terminal = getattr(sys.stderr, "terminal", sys.stderr)
        show_progress = progress and terminal.isatty()
        with torch.no_grad():
            for batch in _progress(
                loader,
                desc=f"Encode {selection.role}",
                disable=not show_progress,
            ):
                images, image_ids = batch[:2]
                images = images.to(resolve)
                features = encoder.backbone.forward_features(images)
                if isinstance(features, dict):
                    features = features["x"]
                vectors.append(features[:, 0].detach().cpu())
                offset = len(ids)
                image_ids = list(image_ids)
                expected = tuple(
                    record.output_id
                    for record in selection.records[offset : offset + len(image_ids)]
                )
                if tuple(image_ids) != expected:
                    raise ValueError(
                        "the encoder returned image records in an unexpected order"
                    )
                ids.extend(selection.ids[offset : offset + len(image_ids)])
        if not vectors:
            raise ValueError(
                f"selection {selection.path} produced no images to encode"
            )
        if len(ids) != len(selection.ids) or list(ids) != list(selection.ids):
            raise ValueError(
                "the multi-scale encoder returned a different row order from the "
                "validated selection"
            )
        matrix = torch.cat(vectors, dim=0).to(torch.float64).numpy()
        settings = {
            "checkpoint": "",
            "branch": str(getattr(selection, "branch", "teacher")),
            "model_name": architecture.model_name,
            "model_name_from_metadata": architecture.model_name_from_metadata,
            "source_key": architecture.source_key,
            "checkpoint_image_size": int(recorded_size),
            "requested_student": False,
            "eval_transform": eval_transform,
            "effective_image_size": base_size,
            "batch_size": int(batch_size),
            "num_workers": int(num_workers),
            "requested_device": str(device),
            "device": str(resolve),
            "register_tokens": {
                "actual": architecture.actual_register_tokens,
                "added": architecture.added_register_tokens,
            },
            "frozen_parameters": True,
            "token_mode": "cls",
            "feature_layer": None,
            "use_projector_output": False,
            "view_image_size": int(size),
        }
        table = build_feature_table(
            matrix,
            list(ids),
            Path(selection.image_root),
            identity=base_identity.as_record(),
        )
        batches.append(FeatureBatch(selection, table, base_identity, settings))
    return batches


def enable_last_blocks(encoder: torch.nn.Module, count: int) -> list[str]:
    """Freeze every encoder parameter, then unfreeze only the last N blocks.

    Returns the canonical block names, so a resumed run can prove the same
    trainable set. ``0`` freezes the whole encoder; the classifier is fitted
    separately and is never part of this scope.
    """
    backbone = getattr(encoder, "backbone", encoder)
    blocks = getattr(backbone, "blocks", None)
    if blocks is None:
        raise ValueError(
            "the resolved checkpoint has no transformer blocks; "
            "--trainable-blocks needs a supported ViT backbone"
        )
    count = int(count)
    if count < 0:
        raise ValueError(f"--trainable-blocks must be non-negative, got {count}")
    if count > len(blocks):
        raise ValueError(
            f"--trainable-blocks={count} exceeds the {len(blocks)} transformer "
            "blocks of the resolved backbone"
        )
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    names: list[str] = []
    for index in range(len(blocks) - count, len(blocks)):
        for parameter in blocks[index].parameters():
            parameter.requires_grad_(True)
        names.append(f"backbone.blocks.{index}")
    return names


def online_batches(
    selection: Selection,
    indices: Sequence[int],
    *,
    image_size: int,
    augmentation: str,
    seed: int,
    epoch: int,
    batch_size: int,
    num_workers: int,
    eval_transform: str,
    patch_support_spec: tuple[tuple[int, int], tuple[int, int]] | None = None,
    generator: torch.Generator | None = None,
) -> Iterable[tuple]:
    """Yield ``(images, original indices)`` for one ordered epoch batch plan.

    Order is preserved (``shuffle=False``) and no feature is cached: the caller
    re-encodes every batch with the current encoder. Image randomness is keyed
    by sample/epoch inside ``AugmentedImageDataset``, so worker count does not
    change the pixels each sample receives.
    """
    from torch.utils.data import DataLoader, Subset

    positions = [int(index) for index in indices]
    if not positions:
        return
    dataset = (
        RecordImageDataset(
            selection.records_bundle(), image_size, eval_transform=eval_transform,
            patch_support_spec=patch_support_spec,
        )
        if augmentation == "none"
        else AugmentedImageDataset(
            selection, image_size, augmentation, seed, epoch,
            patch_support_spec=patch_support_spec,
        )
    )
    loader = DataLoader(
        Subset(dataset, positions),
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=int(num_workers),
        generator=(
            generator
            if generator is not None
            else loader_generator(int(seed) + int(epoch or 0))
        ),
        worker_init_fn=seed_dataloader_worker,
    )
    offset = 0
    for batch in loader:
        images = batch[0]
        chunk = positions[offset : offset + len(images)]
        offset += len(images)
        if patch_support_spec is None:
            yield images, chunk
        else:
            yield images, chunk, batch[-1]


def build_feature_table(
    matrix,
    ids: list[str],
    source: Path,
    *,
    identity: dict[str, Any] | None = None,
) -> FeatureTable:
    """Wrap an in-memory matrix in the same shape a CSV table has."""
    import numpy as np

    array = np.asarray(matrix, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("feature matrix must be two-dimensional")
    if array.shape[0] != len(ids):
        raise ValueError("feature matrix rows must match the id count")
    if len(set(ids)) != len(ids):
        raise ValueError("feature ids must be unique")
    digest = hashlib.sha256(
        f"{source}|{'|'.join(ids)}|{array.shape}".encode("utf-8")
    )
    # The vectors themselves bind the hash: a re-export with the same ids and
    # shape but different values is a different feature table.
    digest.update(np.ascontiguousarray(array).tobytes())
    return FeatureTable(
        path=Path(source),
        ids=tuple(ids),
        matrix=array,
        dimensions=int(array.shape[1]),
        metadata={},
        sha256=digest.hexdigest(),
        identity=dict(identity) if identity is not None else None,
    )

# ---------------------------------------------------------------------------
# Global CLS readout (unified CLS feature contract)
# ---------------------------------------------------------------------------


def readout_choice_from_values(values: dict[str, Any]):
    from otuformer.vision.features import resolve_cls_readout_choice

    return resolve_cls_readout_choice(
        values.get("feature_layer_preset"),
        values.get("feature_aggregation"),
        bool(values.get("feature_patch_pool")),
    )


def readout_contract_for_encoder(prepared, image_size: int, eval_transform: str, choice):
    from otuformer.training.dataset import build_eval_transform
    from otuformer.embedding.extractor import _transform_normalization
    from otuformer.vision.features import resolve_cls_readout_contract

    normalization = _transform_normalization(
        build_eval_transform(eval_transform, int(image_size))
    )
    identity = prepared.identity
    return resolve_cls_readout_contract(
        prepared.encoder,
        int(image_size),
        choice,
        normalization=normalization,
        model_identity={
            "model_name": identity.model_name or "",
            "branch": identity.branch or "",
        },
    )


def readout_feature_context(
    prepared,
    contract,
    *,
    eval_transform: str,
    encoder_sha256: str | None = None,
    encoder_format: str | None = None,
    adapted_backbone_sha256: str | None = None,
    source_checkpoint_sha256: str | None = None,
    branch: str | None = None,
) -> dict[str, Any]:
    from otuformer.constants import FINAL_CLS_ENCODER_FORMAT
    from otuformer.vision.features import _backbone

    from otuformer.vision.readout_artifact import build_readout_feature_context

    identity = prepared.identity
    backbone = _backbone(prepared.encoder)
    checkpoint_sha = identity.checkpoint_sha256
    if encoder_sha256 is None:
        encoder_sha256 = checkpoint_sha
    if encoder_format is None:
        encoder_format = (
            FINAL_CLS_ENCODER_FORMAT
            if identity.source_kind == FINAL_CLS_SOURCE_KIND
            else "legacy-checkpoint"
        )
    if branch is None:
        branch = identity.branch or "teacher"
    if source_checkpoint_sha256 is None:
        source_checkpoint_sha256 = checkpoint_sha
    register_tokens = int(getattr(backbone, "num_reg_tokens", 0) or 0)
    return build_readout_feature_context(
        contract,
        encoder_sha256=encoder_sha256,
        encoder_format=encoder_format,
        branch=branch,
        eval_transform=eval_transform,
        register_tokens=register_tokens,
        source_checkpoint_sha256=source_checkpoint_sha256,
        adapted_backbone_sha256=adapted_backbone_sha256,
    )


def validate_readout_against_encoder(
    prepared, contract, context: dict[str, Any], *, eval_transform: str
) -> dict[str, Any]:
    """Build actual context from the loaded encoder and compare with an artifact."""
    actual = readout_feature_context(
        prepared,
        contract,
        eval_transform=eval_transform,
        encoder_sha256=context.get("encoder_sha256"),
        encoder_format=context.get("encoder_format"),
        adapted_backbone_sha256=context.get("adapted_backbone_sha256"),
        source_checkpoint_sha256=context.get("source_checkpoint_sha256"),
        branch=context.get("branch"),
    )
    # Compare against the actual loaded identity for provenance fields too.
    rebuilt = readout_feature_context(
        prepared,
        contract,
        eval_transform=eval_transform,
    )
    for field in ("input_hw", "eval_transform", "patch_hw", "patch_grid_hw", "prefix_tokens", "register_tokens"):
        if actual[field] != rebuilt[field]:
            raise ValueError(
                f"readout feature_context {field} does not match the loaded encoder/contract"
            )
    if context.get("encoder_sha256") != actual["encoder_sha256"]:
        raise ValueError("readout feature_context encoder_sha256 does not match the loaded encoder")
    if context.get("encoder_format") != actual["encoder_format"]:
        raise ValueError("readout feature_context encoder_format does not match the loaded encoder")
    if context.get("source_checkpoint_sha256") != actual["source_checkpoint_sha256"]:
        raise ValueError("readout feature_context source_checkpoint_sha256 does not match the source checkpoint")
    if context.get("adapted_backbone_sha256") != actual["adapted_backbone_sha256"]:
        raise ValueError("readout feature_context adapted_backbone_sha256 does not match the loaded encoder")
    if context.get("branch") != actual["branch"]:
        raise ValueError("readout feature_context branch does not match the loaded encoder")
    return actual


def extract_cls_readout_features(
    selection: Selection,
    *,
    prepared,
    contract,
    artifact=None,
    readout=None,
    batch_size: int = 32,
    device: str = "auto",
    eval_transform: str = "center-crop",
    num_workers: int = 0,
    augmentation: str = "none",
    seed: int = 42,
    epoch: int | None = None,
    progress: bool = False,
    tta_scales: Sequence[int] = (),
) -> FeatureBatch:
    """Extract fused readout vectors for one validated selection."""
    from otuformer.vision.cls_readout import ClsReadout, capture_cls_readout_sources
    from otuformer.vision.features import ClsFeatureContract, cls_feature_contract_sha256
    from otuformer.utils.device import resolve_device

    if not isinstance(contract, ClsFeatureContract):
        raise ValueError("readout extraction requires a unified CLS feature contract")
    if selection.image_root is None or not selection.records:
        raise ValueError("readout extraction needs checkpoint plus images")
    if readout is None:
        fitted = None if artifact is None else artifact.fitted_state
        readout = ClsReadout(contract, fitted or None)
    if artifact is not None:
        if contract.aggregation == "weighted-sum" and not artifact.fitted_state:
            raise ValueError("weighted-sum readout artifact is missing fitted state")
        if contract.aggregation != "weighted-sum" and artifact.fitted_state:
            raise ValueError("fixed-aggregation readout artifact must omit fitted state")
    resolve = resolve_device(device)
    prepared.encoder.to(resolve).eval()
    readout.to(resolve).eval()
    size = int(contract.input_hw[0])
    raw_tta = _normalize_classify_tta_scales(tta_scales)
    if raw_tta:
        if augmentation != "none":
            raise ValueError(
                "--tta-scales is not supported for training augmentation views"
            )
        from otuformer.vision.inference_views import plan_inference_sizes
        from otuformer.vision.global_multiscale import (
            descriptor_inference_recipe,
            mean_l2_descriptors,
        )

        view_sizes = plan_inference_sizes(
            int(contract.input_hw[0]),
            raw_tta,
            patch_size=int(contract.patch_hw[0]),
        )
        recipe = descriptor_inference_recipe(
            int(contract.input_hw[0]), view_sizes, eval_transform
        )
        view_batches = []
        for view_size in view_sizes:
            view_contract = _view_cls_readout_contract(contract, view_size)
            view_batches.append(
                extract_cls_readout_features(
                    selection,
                    prepared=prepared,
                    contract=view_contract,
                    artifact=artifact,
                    readout=None if artifact is not None else readout,
                    batch_size=batch_size,
                    device=device,
                    eval_transform=eval_transform,
                    num_workers=num_workers,
                    augmentation=augmentation,
                    seed=seed,
                    epoch=epoch,
                    progress=progress,
                    tta_scales=(),
                )
            )
        ids = list(view_batches[0].table.ids)
        for batch in view_batches[1:]:
            if list(batch.table.ids) != ids:
                raise ValueError("multi-scale readout views returned different rows")
        matrix = mean_l2_descriptors(
            [torch.from_numpy(batch.table.matrix) for batch in view_batches]
        ).to(torch.float64).numpy()
        identity = replace(
            view_batches[0].identity, inference_recipe=recipe
        )
        settings = dict(view_batches[0].settings)
        settings["tta_scales"] = list(recipe["sizes"][1:])
        settings["view_image_sizes"] = list(recipe["sizes"])
        settings["inference_recipe"] = dict(recipe)
        table = build_feature_table(
            matrix,
            ids,
            Path(selection.image_root),
            identity=identity.as_record(),
        )
        return FeatureBatch(
            selection=selection,
            table=table,
            identity=identity,
            settings=settings,
        )
    patch_spec = None
    if getattr(contract, "patch_pool", None) is not None:
        grid = (
            int(contract.input_hw[0]) // int(contract.patch_hw[0]),
            int(contract.input_hw[1]) // int(contract.patch_hw[1]),
        )
        patch_spec = (grid, tuple(contract.patch_hw))
    from otuformer.training.dataset import validate_patch_support_spec

    patch_spec = validate_patch_support_spec(patch_spec)
    dataset = (
        RecordImageDataset(
            selection.records_bundle(), size, eval_transform=eval_transform,
            patch_support_spec=patch_spec,
        )
        if augmentation == "none"
        else AugmentedImageDataset(
            selection, size, augmentation, seed, epoch if epoch is not None else 0,
            patch_support_spec=patch_spec,
        )
    )
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        generator=loader_generator(int(seed) + int(epoch or 0)),
        worker_init_fn=seed_dataloader_worker,
    )
    vectors: list[torch.Tensor] = []
    ids: list[str] = []
    started = monotonic()
    phase = (
        selection.role
        if epoch is None
        else f"{selection.role} epoch={epoch} augmentation={augmentation}"
    )
    if progress:
        print(f"[Stage] Encoding {selection.row_count} {phase} images")
    terminal = getattr(sys.stderr, "terminal", sys.stderr)
    show_progress = progress and terminal.isatty()
    with torch.no_grad():
        for batch in _progress(
            loader, desc=f"Encode {selection.role}", disable=not show_progress
        ):
            images = batch[0].to(resolve)
            image_ids = list(batch[1])
            support = None
            if patch_spec is not None:
                support = batch[-1].to(resolve)
            sources = capture_cls_readout_sources(
                prepared.encoder, contract, images, patch_support=support
            )
            fused = readout(sources).detach().cpu()
            vectors.append(fused)
            offset = len(ids)
            expected_ids = tuple(
                record.output_id for record in selection.records[offset : offset + len(image_ids)]
            )
            if tuple(image_ids) != expected_ids:
                raise ValueError("the encoder returned image records in an unexpected order")
            ids.extend(selection.ids[offset : offset + len(image_ids)])
    if not vectors:
        raise ValueError(f"selection {selection.path} produced no images to encode")
    matrix = torch.cat(vectors, dim=0).to(torch.float64).numpy()
    if len(ids) != len(selection.ids):
        raise ValueError(
            f"readout encoded {len(ids)} rows for {len(selection.ids)} selected images"
        )
    if progress:
        print(
            f"[Stage] Encoded {len(ids)} {phase} images in "
            f"{monotonic() - started:.2f}s"
        )
    descriptor = contract.representation_paths[0]
    width = int(contract.representations[0].channels)
    identity = replace(
        prepared.identity,
        width=width,
        layer="backbone.readout.global_cls",
        norm="backbone final norm, readout aggregation",
        cls_feature_contract_sha256=cls_feature_contract_sha256(contract),
        readout_descriptor=descriptor,
    )
    table = build_feature_table(matrix, ids, Path(selection.image_root), identity=identity.as_record())
    settings = {
        "feature_mode": "checkpoint",
        "readout": True,
        "cls_feature_contract_sha256": cls_feature_contract_sha256(contract),
        "readout_descriptor": descriptor,
        "output_kind": "fused-readout",
        "eval_transform": eval_transform,
        "effective_image_size": size,
        "requested_device": device,
        "device": str(resolve),
    }
    return FeatureBatch(selection=selection, table=table, identity=identity, settings=settings)


def extract_cls_readout_source_tensors(
    prepared,
    contract,
    selection: Selection,
    *,
    augmentation: str = "none",
    seed: int = 42,
    epoch: int | None = None,
    eval_transform: str = "center-crop",
    batch_size: int = 32,
    num_workers: int = 0,
    device: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Encode ordered post-final-norm CLS sources and optional pooled patches.

    Returns ``(cls_layers [N, S, C], patch_pooled [N, C] | None)`` on CPU.
    Used by frozen-source caching for readout classification training.
    """
    from otuformer.utils.device import resolve_device
    from otuformer.vision.cls_readout import capture_cls_readout_sources
    from otuformer.training.dataset import validate_patch_support_spec

    if selection.image_root is None or not selection.records:
        raise ValueError("readout source extraction needs checkpoint plus images")
    resolve = resolve_device(device)
    prepared.encoder.to(resolve).eval()
    size = int(prepared.identity.image_size)
    patch_spec = None
    if getattr(contract, "patch_pool", None) is not None:
        grid = (
            int(contract.input_hw[0]) // int(contract.patch_hw[0]),
            int(contract.input_hw[1]) // int(contract.patch_hw[1]),
        )
        patch_spec = (grid, tuple(contract.patch_hw))
    patch_spec = validate_patch_support_spec(patch_spec)
    dataset = (
        RecordImageDataset(
            selection.records_bundle(), size, eval_transform=eval_transform,
            patch_support_spec=patch_spec,
        )
        if augmentation == "none"
        else AugmentedImageDataset(
            selection, size, augmentation, seed, epoch if epoch is not None else 0,
            patch_support_spec=patch_spec,
        )
    )
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        generator=loader_generator(int(seed) + int(epoch or 0)),
        worker_init_fn=seed_dataloader_worker,
    )
    cls_batches: list[torch.Tensor] = []
    patch_batches: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in loader:
            images = batch[0].to(resolve)
            support = batch[-1].to(resolve) if patch_spec is not None else None
            sources = capture_cls_readout_sources(
                prepared.encoder, contract, images, patch_support=support
            )
            cls_batches.append(
                torch.stack(
                    [tensor.detach().cpu() for tensor in sources.cls_layers], dim=1
                )
            )
            if sources.patch_pooled is not None:
                patch_batches.append(sources.patch_pooled.detach().cpu())
    if not cls_batches:
        raise ValueError(f"selection {selection.path} produced no images to encode")
    stacked = torch.cat(cls_batches, dim=0)
    patch = torch.cat(patch_batches, dim=0) if patch_batches else None
    return stacked, patch
