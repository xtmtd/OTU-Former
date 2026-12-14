"""Frozen final-CLS feature extraction for downstream tasks (design §4.2).

The read path is exactly the one ``extract --token-mode cls`` uses: rebuild the
encoder from a resolved checkpoint, run ``backbone.forward_features`` in eval
mode with no gradients and read index 0 of the final normalized token sequence.
Nothing here touches a projector, an ArcFace head or a spatial grid.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import monotonic
from typing import Any, Iterable, NamedTuple, Sequence

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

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
    #: Head-v2 binding for the consumed encoder file; ``None`` for legacy sources.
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
    def __init__(self, selection: Selection, size: int, profile: str, seed: int, epoch: int):
        from otuformer.training.dataset import _ConservativeTransform, _build_pretrain_view_transform

        super().__init__(selection.records_bundle(), size)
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
        key = json.dumps([self.seed, self.epoch, self.ids[index]], ensure_ascii=False).encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return self._tensor(index), self.output_ids[index]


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
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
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
    vectors: list[torch.Tensor] = []
    ids: list[str] = []
    started = monotonic()
    phase = selection.role if epoch is None else f"{selection.role} epoch={epoch} augmentation={augmentation}"
    if progress:
        print(f"[Stage] Encoding {selection.row_count} {phase} images")
    terminal = getattr(sys.stderr, "terminal", sys.stderr)
    show_progress = progress and terminal.isatty()
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Encode {selection.role}", disable=not show_progress):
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
) -> Iterable[tuple[torch.Tensor, Sequence[int]]]:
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
        RecordImageDataset(selection.records_bundle(), image_size, eval_transform=eval_transform)
        if augmentation == "none"
        else AugmentedImageDataset(selection, image_size, augmentation, seed, epoch)
    )
    loader = DataLoader(
        Subset(dataset, positions),
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=int(num_workers),
    )
    offset = 0
    for batch in loader:
        images = batch[0]
        chunk = positions[offset : offset + len(images)]
        offset += len(images)
        yield images, chunk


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