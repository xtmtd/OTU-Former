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
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from otuformer.embedding.record_dataset import RecordImageDataset
from otuformer.utils.checkpoint import (
    load_checkpoint_bytes,
    resolve_checkpoint,
)
from otuformer.vision.checkpoint import load_checkpoint_encoder
from otuformer.utils.device import resolve_device
from otuformer.utils.size import resolve_training_image_size, validate_input_size

from .data import FeatureTable, Selection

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

    def as_record(self) -> dict[str, Any]:
        return {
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


@dataclass(frozen=True)
class FeatureBatch:
    """Ordered features for one selection, with what produced them."""

    selection: Selection
    table: FeatureTable
    identity: FeatureIdentity
    settings: dict[str, Any] = field(default_factory=dict)


def prepare_encoder(checkpoint, *, branch, eval_transform, model_name, image_size):
    """Load one frozen encoder and resolve feature identity without inference."""
    from otuformer.data.provenance import snapshot_bytes

    if branch not in ("teacher", "student"):
        raise ValueError(f"unknown checkpoint branch {branch!r}; choose 'teacher' or 'student'")
    data, snapshot = snapshot_bytes(checkpoint)
    payload = load_checkpoint_bytes(data)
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
    return encoder, architecture, recorded_size, identity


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
    encoder, architecture, recorded_size, identity = prepared or prepare_encoder(
        checkpoint, branch=branch, eval_transform=eval_transform,
        model_name=model_name, image_size=image_size,
    )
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