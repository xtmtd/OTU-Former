"""Fused global-CLS readout extraction core.

This module owns the image -> fused-vector path for an approved
``otuformer.global-readout`` artifact. It imports vision/data/training
helpers only; workflow orchestration (CLI preflight, tables and provenance)
stays in the extract command.
"""

from __future__ import annotations

import sys
from time import monotonic
from typing import Any

import torch
from torch.utils.data import DataLoader
from otuformer.utils.progress import progress as _progress

from otuformer.data.records import DataBundle
from otuformer.embedding.record_dataset import RecordImageDataset
from otuformer.training.dataset import validate_patch_support_spec
from otuformer.vision.cls_readout import ClsReadout, capture_cls_readout_sources
from otuformer.vision.features import (
    ClsFeatureContract,
    _backbone,
    cls_feature_contract_sha256,
)
from otuformer.vision.readout_artifact import (
    load_readout_artifact_path,
    backbone_state_sha256,
)


def readout_patch_spec(contract: ClsFeatureContract):
    if getattr(contract, "patch_pool", None) is None:
        return None
    grid = (
        int(contract.input_hw[0]) // int(contract.patch_hw[0]),
        int(contract.input_hw[1]) // int(contract.patch_hw[1]),
    )
    return validate_patch_support_spec((grid, tuple(contract.patch_hw)))


def validate_readout_against_model(
    model,
    contract: ClsFeatureContract,
    artifact,
    *,
    checkpoint_sha256: str,
    checkpoint_is_final_cls: bool,
    eval_transform: str,
    source_checkpoint_sha256: str | None = None,
) -> None:
    """Validate artifact identity against the loaded model/checkpoint."""
    context = artifact.feature_context
    if tuple(context["input_hw"]) != tuple(contract.input_hw):
        raise ValueError("readout artifact input_hw does not match the contract")
    if context["eval_transform"] != eval_transform:
        raise ValueError(
            "readout artifact eval_transform does not match --eval-transform"
        )
    expected_format = (
        "otuformer.encoder.final-cls.v1"
        if checkpoint_is_final_cls
        else "legacy-checkpoint"
    )
    backbone_digest = backbone_state_sha256(
        {k: v.detach().cpu() for k, v in _backbone(model).state_dict().items()}
    )
    if context["encoder_format"] == "otuformer.backbone-state.v1":
        if context["encoder_sha256"] != backbone_digest:
            raise ValueError(
                "readout artifact encoder_sha256 does not match the loaded backbone"
            )
        expected_source = source_checkpoint_sha256 or checkpoint_sha256
        if context["source_checkpoint_sha256"] != expected_source:
            raise ValueError(
                "readout artifact source_checkpoint_sha256 does not match the "
                "checkpoint provenance"
            )
    else:
        if context["encoder_sha256"] != checkpoint_sha256:
            raise ValueError(
                "readout artifact encoder_sha256 does not match the consumed checkpoint"
            )
        if context["encoder_format"] != expected_format:
            raise ValueError(
                "readout artifact encoder_format does not match the consumed checkpoint"
            )
    adapted = context.get("adapted_backbone_sha256")
    if adapted is not None and adapted != backbone_digest:
        raise ValueError(
            "readout artifact adapted_backbone_sha256 does not match the loaded backbone"
        )


def extract_fused_readout(
    model,
    contract: ClsFeatureContract,
    artifact,
    records: DataBundle,
    *,
    out_id: str = "fused-readout",
    batch_size: int = 32,
    num_workers: int = 0,
    device: str = "auto",
    eval_transform: str = "center-crop",
    progress: bool = False,
) -> tuple[Any, list[str], dict[str, Any]]:
    """Return a fused feature table, ids and extraction settings.

    The model is evaluated in inference mode; the artifact's fitted state is
    reconstructed as an immutable readout module.
    """
    from otuformer.utils.device import resolve_device

    if not isinstance(contract, ClsFeatureContract):
        raise ValueError("fused readout extraction requires a unified CLS feature contract")
    if contract.aggregation == "weighted-sum" and not artifact.fitted_state:
        raise ValueError("weighted-sum readout artifact is missing fitted state")
    if contract.aggregation != "weighted-sum" and artifact.fitted_state:
        raise ValueError("fixed-aggregation readout artifact must omit fitted state")
    resolve = resolve_device(device)
    model.to(resolve).eval()
    readout = ClsReadout(contract, artifact.fitted_state or None).to(resolve).eval()
    size = int(contract.input_hw[0])
    spec = readout_patch_spec(contract)
    dataset = RecordImageDataset(
        records,
        size,
        eval_transform=eval_transform,
        patch_support_spec=spec,
    )
    loader = DataLoader(
        dataset, batch_size=max(1, int(batch_size)), shuffle=False,
        num_workers=max(0, int(num_workers)),
    )
    ids: list[str] = []
    vectors: list[torch.Tensor] = []
    started = monotonic()
    if progress:
        print(f"[Stage] Encoding {len(records.records)} fused-readout images")
    terminal = getattr(sys.stderr, "terminal", sys.stderr)
    show_progress = progress and bool(
        getattr(terminal, "isatty", lambda: False)()
    )
    with torch.no_grad():
        for batch in _progress(
            loader, desc=f"Encode {out_id}", disable=not show_progress
        ):
            images = batch[0].to(resolve)
            batch_ids = [str(value) for value in batch[1]]
            support = None
            if spec is not None:
                support = batch[-1].to(resolve)
            sources = capture_cls_readout_sources(
                model, contract, images, patch_support=support
            )
            fused = readout(sources).detach().cpu().to(torch.float64).numpy()
            vectors.append(fused)
            ids.extend(batch_ids)
    if not vectors:
        raise ValueError("the image selection produced no rows")
    import numpy as np

    matrix = np.concatenate(vectors, axis=0)
    if matrix.shape[0] != len(records.records):
        raise ValueError(
            f"fused readout produced {matrix.shape[0]} rows for "
            f"{len(records.records)} records"
        )
    if progress:
        print(
            f"[Stage] Encoded {matrix.shape[0]} fused-readout images in "
            f"{monotonic() - started:.2f}s"
        )
    settings = {
        "feature_mode": "checkpoint",
        "readout": True,
        "cls_feature_contract": contract.to_json(),
        "cls_feature_contract_sha256": cls_feature_contract_sha256(contract),
        "readout_descriptor": contract.representation_paths[0],
        "output_kind": "fused-readout",
        "readout_artifact_digest": artifact.artifact_digest,
        "readout_binding": artifact_binding(artifact),
        "eval_transform": eval_transform,
        "effective_image_size": size,
        "requested_device": device,
        "device": str(resolve),
    }
    return (matrix, ids, settings)


def artifact_binding(artifact) -> dict[str, Any]:
    from otuformer.vision.readout_artifact import readout_binding, readout_artifact_filename

    return readout_binding(artifact, f"readouts/{readout_artifact_filename(artifact)}")
