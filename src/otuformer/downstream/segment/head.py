"""Frozen-backbone linear pixel head: fitting, selection and recovery.

One ``1x1`` convolution turns a complete-block grid into background plus
selected-class logits. The encoder never receives gradients and stays in eval
mode; training reuses the shared coverage-normalized reconstruction so the
supervised logits are evaluated at view pixel centres exactly like prediction.
Validation reconstructs each original truth-eligible pixel and refuses to score
an epoch whose prediction does not cover all of them.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from ...data.provenance import canonical_digest, sha256_bytes
from ...training.epoch_reporting import (
    EpochSummary,
    format_epoch_summary,
    format_selection,
    format_training_start,
)
from ...training.step_schedule import cosine_schedule
from .features import tuned_digest
from .metrics import (
    band_width,
    boundary_surface,
    pixel_confusion,
    preflight_dense_metrics,
    summarize_confusion,
)
from .reconstruction import reconstruct, reconstruct_source, scaled_coverage
from .records import (
    ClassSchema,
    SegmentGrid,
    SegmentRow,
    SegmentSelection,
    SemanticTruth,
    ViewRequest,
    segment_grid_inputs,
)
from .features import feature_contract
from .snapshots import (
    SNAPSHOT_FORMAT,
    build_lr_ledger,
    extend_lr_ledger,
    lr_at,
    load_training_snapshot,
    require_managed_path,
    save_training_snapshot,
    write_run_marker,
)
from .model import make_task_head as _make_head
from .model_io import (
    HEAD_FORMAT,
    build_fusion_payload,
    validate_segment_model_payload,
    validate_segment_snapshot_payload,
)
from ...vision.spatial_fusion import (
    SpatialFusion,
    SpatialFusionRecipe,
    fusion_output_channels,
    resolve_spatial_fusion,
)

__all__ = [
    "ValidationCoverageError",
    "fit_head",
    "load_head",
    "pixel_class_weights",
    "semantic_loss",
]
#: Supported head architectures; v1 artifacts are refused outright.
HEAD_ARCHS = ("linear", "decoder")
#: Allowed sub-patch factors; linear heads are always 1.


class ValidationCoverageError(RuntimeError):
    """A validation image has no prediction support on a truth-eligible pixel."""


def semantic_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    eligible: torch.Tensor,
    *,
    ce_weights: torch.Tensor | None = None,
    boundary: torch.Tensor | None = None,
    boundary_weight: float = 0.0,
) -> tuple[torch.Tensor, Mapping[str, torch.Tensor]]:
    """CE + equal-foreground-class mean soft Dice over ``eligible`` pixels."""
    if logits.ndim != 2:
        raise ValueError(f"logits must be [classes, pixels], got {tuple(logits.shape)}")
    labels = labels.reshape(-1)
    eligible = eligible.reshape(-1)
    if int(labels.shape[0]) != int(logits.shape[1]):
        raise ValueError("logits and labels describe different pixel counts")
    selected = torch.nonzero(eligible, as_tuple=False).reshape(-1)
    if int(selected.numel()) == 0:
        raise ValueError("no eligible pixel in this supervision")
    logits = logits[:, selected]
    targets = labels[selected].to(torch.long)
    class_count = int(logits.shape[0])
    if int(targets.max()) >= class_count or int(targets.min()) < 0:
        raise ValueError("supervision ids exceed the head's class channels")
    per_pixel = F.cross_entropy(
        logits.transpose(0, 1),
        targets,
        weight=ce_weights,
        reduction="none",
    )
    weights = torch.ones_like(per_pixel)
    if boundary is not None and float(boundary_weight) > 0.0:
        weights = weights + float(boundary_weight) * boundary.reshape(-1)[selected].to(per_pixel.dtype)
    denominator = weights if ce_weights is None else weights * ce_weights[targets]
    cross_entropy = (per_pixel * weights).sum() / denominator.sum()
    probabilities = torch.softmax(logits, dim=0)
    dice_terms: list[torch.Tensor] = []
    for class_id in range(1, class_count):
        truth = (targets == class_id).to(probabilities.dtype)
        if float(truth.sum()) == 0.0:
            continue
        predicted = probabilities[class_id]
        dice_terms.append(
            1.0
            - (2.0 * (predicted * truth).sum() + 1.0)
            / (predicted.sum() + truth.sum() + 1.0)
        )
    dice = (
        torch.stack(dice_terms).mean()
        if dice_terms
        else probabilities.new_zeros(())
    )
    return cross_entropy + dice, {"ce": cross_entropy, "dice": dice}


def pixel_class_weights(counts: torch.Tensor) -> torch.Tensor:
    """Inverse-square-root pixel weights normalized to mean one on support."""
    counts = torch.as_tensor(counts, dtype=torch.float64).reshape(-1)
    if int(counts.numel()) < 2:
        raise ValueError("pixel weights need background plus at least one class")
    if bool((counts < 0).any()):
        raise ValueError("pixel counts must be nonnegative")
    supported = counts > 0
    if not bool(supported[1:].all()):
        raise ValueError(
            "a selected foreground class has no eligible training pixel; "
            "segment fitting refuses infinite class weights"
        )
    weights = torch.zeros_like(counts)
    inverse = 1.0 / torch.sqrt(counts[supported])
    weights[supported] = inverse / inverse.mean()
    return weights


def _view_pixel_centers(height: int, width: int) -> torch.Tensor:
    ys = torch.arange(height, dtype=torch.float64) + 0.5
    xs = torch.arange(width, dtype=torch.float64) + 0.5
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)


def _augmentation_seed(seed: int, epoch: int, image_key: str) -> int:
    payload = json.dumps([int(seed), int(epoch), image_key], ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


def boundary_pixels(
    labels: torch.Tensor, eligible: torch.Tensor, *, width: int
) -> torch.Tensor:
    """Foreground inner band in view pixels; unknown neighbours are not edges."""
    grid = labels.reshape(labels.shape[-2], labels.shape[-1])
    valid = eligible.reshape_as(grid)
    foreground = (grid > 0) & valid
    edge = torch.zeros_like(grid, dtype=torch.bool)
    horizontal = valid[:, 1:] & valid[:, :-1]
    vertical = valid[1:, :] & valid[:-1, :]
    differ = (grid[:, 1:] != grid[:, :-1]) & horizontal
    edge[:, 1:] |= differ
    edge[:, :-1] |= differ
    differ_y = (grid[1:, :] != grid[:-1, :]) & vertical
    edge[1:, :] |= differ_y
    edge[:-1, :] |= differ_y
    edge &= foreground
    # Erode within each class using 4-neighbours, without crossing void or padding.
    same_x = (grid[:, 1:] == grid[:, :-1]) & horizontal
    same_y = (grid[1:, :] == grid[:-1, :]) & vertical
    for _ in range(int(width) - 1):
        expanded = edge.clone()
        expanded[:, 1:] |= edge[:, :-1] & same_x
        expanded[:, :-1] |= edge[:, 1:] & same_x
        expanded[1:, :] |= edge[:-1, :] & same_y
        expanded[:-1, :] |= edge[1:, :] & same_y
        edge = expanded & foreground
    return edge.reshape(-1)


def _eligibility_mask(
    truth: SemanticTruth, grid: SegmentGrid
) -> tuple[torch.Tensor, torch.Tensor]:
    from .targets import build_supervised_view

    labels, eligible = build_supervised_view(truth, grid.trace)
    valid = eligible & grid.conservative_valid
    return labels, valid


def _class_pixel_counts(
    truth: SemanticTruth, grid: SegmentGrid, class_count: int
) -> torch.Tensor:
    labels, valid = _eligibility_mask(truth, grid)
    selected = labels[valid].to(torch.long)
    counts = torch.bincount(selected, minlength=class_count)
    return counts.to(torch.int64)


def _resolve_fit_recipe(
    source: Any, fusion_recipe: SpatialFusionRecipe | None
) -> SpatialFusionRecipe:
    layers = tuple(getattr(source, "layers", (source.layer,)))
    if hasattr(source, "source_widths"):
        widths = tuple(int(value) for value in source.source_widths)
    else:
        widths = tuple(
            int(item.channels) for item in source.contract.layers
        )
    if fusion_recipe is None:
        recipe = resolve_spatial_fusion(
            layers, widths, kind="single-stage", aggregation=None
        )
    else:
        if not isinstance(fusion_recipe, SpatialFusionRecipe):
            raise ValueError("fusion_recipe must be a SpatialFusionRecipe")
        recipe = fusion_recipe
    if tuple(recipe.layers) != layers:
        raise ValueError(
            "fusion recipe layers must match the selected feature layers in order: "
            f"{list(recipe.layers)!r} != {list(layers)!r}"
        )
    if tuple(recipe.source_widths) != widths:
        raise ValueError(
            "fusion recipe source widths must match the selected feature widths: "
            f"{list(recipe.source_widths)!r} != {list(widths)!r}"
        )
    return recipe


def _checkpoint_identity(
    source: Any,
    settings: Mapping[str, Any],
    fusion_recipe: SpatialFusionRecipe | None = None,
) -> dict[str, Any]:
    from .model_io import validate_segment_feature

    recipe = (
        fusion_recipe
        if fusion_recipe is not None
        else _resolve_fit_recipe(source, None)
    )
    identity = {
        "feature": validate_segment_feature(dict(source.identity)),
        "settings": {
            key: settings[key]
            # max_epochs is intentionally absent: extending the horizon keeps
            # the recorded LR prefix and is a supported resume.
            for key in (
                "learning_rate",
                "weight_decay",
                "seed",
                "early_stopping_patience",
                "save_every_epochs",
                "augmentation",
                "long_tail",
                "select_by",
                "boundary_weight",
                "arch",
                "upsample",
                "trainable_blocks",
                "backbone_learning_rate",
                "lr_schedule",
                "warmup_epochs",
                "batch_size",
            )
            if key in settings
        },
        "fusion": recipe.to_json(),
    }
    if settings.get("boundary_weight", 0.0) > 0 or settings.get("long_tail", "none") == "ce":
        identity["settings"]["loss_version"] = "eligible-inner-band-composed-ce-v1"
    return identity


def _require_disjoint(train: SegmentSelection, val: SegmentSelection) -> None:
    """Train and validation identities must not share images, content or groups."""
    if train.schema != val.schema:
        raise ValueError("train and validation selections use different class schemas")
    shared_keys = {row.image_key for row in train.rows} & {
        row.image_key for row in val.rows
    }
    if shared_keys:
        raise ValueError(
            "train and validation selections share image key(s): "
            + ", ".join(sorted(shared_keys)[:3])
        )
    shared_content = {row.image_sha256 for row in train.rows} & {
        row.image_sha256 for row in val.rows
    }
    if shared_content:
        raise ValueError(
            "train and validation selections share image content; filenames alone "
            "are not specimen identity"
        )
    group_column = train.identity.get("group_column")
    if group_column:
        train_groups = {
            str(row.get("group")) for row in train.identity.get("rows", [])
        }
        val_groups = {str(row.get("group")) for row in val.identity.get("rows", [])}
        shared = train_groups & val_groups
        if shared:
            raise ValueError(
                f"train and validation groups overlap on {group_column!r}: "
                + ", ".join(sorted(shared)[:3])
            )


def _selection_identity(train: SegmentSelection, val: SegmentSelection) -> dict[str, Any]:
    return {
        "schema": train.schema.to_json(),
        "train": train.identity.get("digest"),
        "val": val.identity.get("digest"),
    }


def _validate_architecture(arch: str, upsample: int) -> None:
    if arch not in HEAD_ARCHS:
        raise ValueError(f"unknown head arch {arch!r}; expected {HEAD_ARCHS}")
    if type(upsample) is not int:
        raise ValueError("head upsample must be an integer")
    if arch == "linear" and upsample != 1:
        raise ValueError("a linear head cannot upsample; use arch=decoder")
    if arch == "decoder" and upsample not in (2, 4):
        raise ValueError("decoder upsample must be 2 or 4")


def _validate_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    def positive(name: str) -> float:
        value = float(settings[name])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
        return value

    learning_rate = positive("learning_rate")
    weight_decay = float(settings.get("weight_decay", 0.0))
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    max_epochs = int(settings.get("max_epochs", 50))
    if max_epochs <= 0:
        raise ValueError("max_epochs must be positive")
    num_workers = int(settings.get("num_workers", 0))
    if num_workers < 0:
        raise ValueError("num_workers must be nonnegative")
    batch_size = int(settings.get("batch_size", 32))
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    save_every = int(settings.get("save_every_epochs", 10))
    if save_every <= 0:
        raise ValueError("save_every_epochs must be positive")
    patience = settings.get("early_stopping_patience")
    if patience is not None and int(patience) <= 0:
        raise ValueError("early_stopping_patience must be positive when supplied")
    augmentation = str(settings.get("augmentation", "none"))
    if augmentation not in ("none", "conservative", "native"):
        raise ValueError(f"unknown augmentation {augmentation!r}")
    long_tail = str(settings.get("long_tail", "none"))
    if long_tail not in ("none", "ce"):
        raise ValueError(f"unknown long_tail mode {long_tail!r}")
    select_by = str(settings.get("select_by", "miou"))
    if select_by not in ("miou", "boundary-iou"):
        raise ValueError(f"unknown select_by {select_by!r}; expected miou or boundary-iou")
    boundary_weight = float(settings.get("boundary_weight", 0.0))
    if not math.isfinite(boundary_weight) or boundary_weight < 0:
        raise ValueError("boundary_weight must be finite and non-negative")
    arch = settings.get("arch", "decoder")
    upsample = settings.get("upsample", 1 if arch == "linear" else 4)
    _validate_architecture(arch, upsample)
    trainable_blocks = int(settings.get("trainable_blocks", 0))
    if trainable_blocks < 0:
        raise ValueError("trainable_blocks must be non-negative")
    if trainable_blocks and arch != "decoder":
        raise ValueError("trainable_blocks requires arch=decoder")
    backbone_learning_rate = float(
        settings.get("backbone_learning_rate", 0.1 * learning_rate)
    )
    if not math.isfinite(backbone_learning_rate) or backbone_learning_rate <= 0:
        raise ValueError("backbone_learning_rate must be finite and positive")
    if trainable_blocks and "backbone_learning_rate" not in settings:
        backbone_learning_rate = 0.1 * learning_rate
    if not trainable_blocks and "backbone_learning_rate" in settings:
        raise ValueError("backbone_learning_rate applies only with trainable_blocks>0")
    schedule = str(settings.get("lr_schedule", "constant"))
    if schedule not in ("constant", "warmup-cosine"):
        raise ValueError(f"unknown lr_schedule {schedule!r}")
    warmup = float(settings.get("warmup_epochs", 0.0))
    if not math.isfinite(warmup) or warmup < 0:
        raise ValueError("warmup_epochs must be finite and non-negative")
    if schedule != "warmup-cosine" and warmup:
        raise ValueError("warmup_epochs applies only to lr_schedule=warmup-cosine")
    seed = settings.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    return {
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "max_epochs": max_epochs,
        "seed": seed,
        "early_stopping_patience": None if patience is None else int(patience),
        "save_every_epochs": save_every,
        "augmentation": augmentation,
        "long_tail": long_tail,
        "select_by": select_by,
        "boundary_weight": boundary_weight,
        "arch": arch,
        "upsample": upsample,
        "trainable_blocks": trainable_blocks,
        "backbone_learning_rate": backbone_learning_rate,
        "lr_schedule": schedule,
        "warmup_epochs": warmup,
        "batch_size": batch_size,
        "num_workers": num_workers,
    }


def _base_grid(source: Any, row: SegmentRow) -> SegmentGrid:
    """One deterministic whole-image grid (online or cached)."""
    return next(
        iter(
            source.iter_grids(
                [row], feature_source="block-grid", batch_size=1, num_workers=0
            )
        )
    )


def _base_target(truth: SemanticTruth, source: Any, row: SegmentRow) -> tuple[torch.Tensor, bool]:
    """Deterministic base-view eligibility, resolved before any shuffling."""
    grid = _base_grid(source, row)
    _labels, valid = _eligibility_mask(truth, grid)
    return valid, bool(valid.any())


def _batch_grids(
    source: Any,
    rows: list[SegmentRow],
    *,
    augmentation: str,
    seed: int,
    epoch: int,
    num_workers: int = 0,
    requires_grad: bool = False,
) -> tuple[SegmentGrid, ...]:
    """Grids for one batch: augmented online views or plain deterministic ones."""
    if (augmentation == "none" and not requires_grad) or not source.online:
        return tuple(
            source.iter_grids(
                rows,
                feature_source="block-grid",
                batch_size=max(1, len(rows)),
                num_workers=num_workers,
            )
        )
    requests = [
        ViewRequest(
            row=row,
            augmentation=augmentation,
            augmentation_seed=_augmentation_seed(seed, epoch, row.image_key),
        )
        for row in rows
    ]
    return source.encode_views(
        list(source.prepare_views(requests, num_workers=num_workers)),
        feature_source="block-grid",
        requires_grad=requires_grad,
        keep_device=requires_grad,
    )



def head_patch_hw(patch_hw: tuple[int, int], upsample: int) -> tuple[int, int]:
    """Patch size of one predicted cell: `patch / upsample`."""
    from .decoder import decoder_patch_hw

    if int(upsample) == 1:
        return (int(patch_hw[0]), int(patch_hw[1]))
    return decoder_patch_hw(patch_hw, int(upsample))




def _validate_tuned_state(tuned: Any, names: Any, count: Any, *, where: str) -> None:
    """A declared tuned block must carry a nonempty tensor state, even before hashing."""
    if (
        isinstance(count, bool) or not isinstance(count, int) or count < 0
        or not isinstance(names, (list, tuple))
        or any(not isinstance(name, str) or not name for name in names)
        or len(names) != count or len(set(names)) != count
        or not isinstance(tuned, Mapping) or set(tuned) != set(names)
    ):
        raise ValueError(f"{where}: tuned block count, names and weights disagree")
    for name, state in tuned.items():
        if not isinstance(state, Mapping) or not state or any(
            not isinstance(key, str) or not isinstance(value, torch.Tensor) or value.numel() == 0
            for key, value in state.items()
        ):
            raise ValueError(f"{where}: tuned block {name!r} needs a nonempty tensor state")


def _tuned_state(source: Any, tuned_names: "list[str]") -> dict[str, dict]:
    """Current tuned-block weights, detached to CPU for the artifact."""
    if not tuned_names:
        return {}
    from .features import tuned_blocks_state

    return tuned_blocks_state(source, len(tuned_names))


def _make_fit_model(
    recipe: SpatialFusionRecipe,
    class_count: int,
    device: torch.device,
    resolved: Mapping[str, Any],
    *,
    fusion_state: Mapping[str, torch.Tensor] | None = None,
    head_state: Mapping[str, torch.Tensor] | None = None,
    isolated: bool = False,
):
    from contextlib import nullcontext
    from ...utils.checkpoint import preserved_rng
    from .model import (
        SegmentSpatialModel,
        build_segment_model,
        make_task_head,
    )

    arch = str(resolved["arch"])
    upsample = int(resolved["upsample"])
    if fusion_state is None and head_state is None:
        return build_segment_model(
            recipe,
            int(class_count),
            arch=arch,
            upsample=upsample,
            device=device,
        )
    context = preserved_rng() if isolated else nullcontext()
    with context:
        task_head = make_task_head(
            fusion_output_channels(recipe),
            int(class_count),
            torch.device(device),
            arch=arch,
            upsample=upsample,
        )
        fusion = SpatialFusion(recipe, fitted_state=fusion_state or {}).to(device)
        model = SegmentSpatialModel(
            fusion, task_head, arch=arch, upsample=upsample
        )
    if head_state is not None:
        model.task_head.load_state_dict(dict(head_state))
    return model


def _optimizer_parameter_names(
    head,
    source,
    tuned_names,
    fusion=None,
) -> list[list[str]]:
    group0 = [f"head.{name}" for name, _ in head.named_parameters()]
    if fusion is not None:
        group0.extend(
            f"fusion.{name}" for name, _ in fusion.canonical_named_parameters()
        )
    groups = [group0]
    if tuned_names:
        from ...vision.features import get_module_by_name

        backbone = source._prepared.encoder.backbone
        backbone_names: list[str] = []
        for block_name in tuned_names:
            module = get_module_by_name(backbone, block_name)
            backbone_names.extend(
                f"backbone.{block_name}.{name}"
                for name, _ in module.named_parameters()
            )
        groups.append(backbone_names)
    return groups


def _make_optimizer(head, source, tuned_names, resolved, *, fusion=None):
    """Two AdamW groups when blocks are tuned: head at lr, blocks at backbone lr."""
    import torch

    head_params = list(head.parameters())
    if fusion is not None:
        head_params.extend(
            parameter for _, parameter in fusion.canonical_named_parameters()
        )
    groups = [
        {"params": head_params, "lr": resolved["learning_rate"]},
    ]
    if tuned_names:
        from ...vision.features import get_module_by_name

        modules = [
            get_module_by_name(source._prepared.encoder.backbone, name)
            for name in tuned_names
        ]
        for module in modules:
            module.requires_grad_(True)
        groups.append(
            {
                "params": [p for module in modules for p in module.parameters()],
                "lr": resolved["backbone_learning_rate"],
            }
        )
    return torch.optim.AdamW(groups, weight_decay=resolved["weight_decay"])


def preflight_fit(
    source,
    train,
    val,
    *,
    settings: Mapping[str, Any],
    fusion_recipe: SpatialFusionRecipe | None = None,
) -> Mapping[str, Any]:
    """Resolve effective supervision before any output is activated."""
    from .model_io import validate_segment_feature

    resolved = _validate_settings(settings)
    recipe = _resolve_fit_recipe(source, fusion_recipe)
    feature = validate_segment_feature(dict(source.identity))
    class_count = train.schema.class_count
    preflight_dense_metrics(class_count)
    from .targets import build_truth

    _require_disjoint(train, val)
    from ...utils.progress import progress

    retained: list[SegmentRow] = []
    excluded: list[dict[str, str]] = []
    for row in progress(train.rows, desc="Segment train preflight", unit="image"):
        _valid, usable = _base_target(build_truth(row, train.schema), source, row)
        if usable:
            retained.append(row)
        else:
            excluded.append(
                {"image_key": row.image_key, "reason": "no_eligible_loss_pixel"}
            )
    if not retained:
        raise ValueError("no training row keeps an eligible loss pixel")
    updates_per_epoch = int(math.ceil(len(retained) / resolved["batch_size"]))
    ledger = build_lr_ledger(
        schedule=resolved["lr_schedule"],
        base_lr=resolved["learning_rate"],
        updates_per_epoch=updates_per_epoch,
        max_epochs=resolved["max_epochs"],
        warmup_epochs=resolved["warmup_epochs"],
    )
    counts = torch.zeros(class_count, dtype=torch.int64)
    for row in retained:
        grid = _base_grid(source, row)
        counts += _class_pixel_counts(build_truth(row, train.schema), grid, class_count)
    if bool((counts[1:] == 0).any()):
        raise ValueError(
            "each selected class needs an eligible training pixel before fitting"
        )
    val_counts = np.zeros(class_count, dtype=np.int64)
    for row in val.rows:
        truth = build_truth(row, val.schema)
        grid = _base_grid(source, row)
        coverage, patch_hw = scaled_coverage(
            grid.trace, token_patch_hw=tuple(grid.identity["patch_hw"]),
            upsample=resolved["upsample"],
        )
        coverage = grid.coverage if coverage is None else coverage
        support = reconstruct_source(
            torch.zeros((1, *coverage.shape), dtype=torch.float64), coverage,
            grid.trace, patch_hw=patch_hw,
        ).support.cpu().numpy()
        if bool((truth.eligible & ~support).any()):
            raise ValidationCoverageError(f"{row.image_key!r} has eligible validation pixels without prediction support")
        val_counts += np.bincount(truth.labels[truth.eligible & support], minlength=class_count)
    if bool((val_counts[1:] == 0).any()):
        raise ValueError("each selected class needs an eligible validation pixel before fitting")
    ce_weights = (
        pixel_class_weights(counts) if resolved["long_tail"] == "ce" else None
    )
    checkpoint_identity = _checkpoint_identity(source, resolved, recipe)
    expected = {
        "feature": checkpoint_identity["feature"],
        "schema": train.schema.to_json(),
        "train": train.identity.get("digest"),
        "val": val.identity.get("digest"),
        "settings": checkpoint_identity["settings"],
        "fusion": checkpoint_identity["fusion"],
    }
    return dict(
        resolved=resolved,
        class_count=class_count,
        retained=retained,
        excluded=excluded,
        updates_per_epoch=updates_per_epoch,
        ledger=ledger,
        counts=counts,
        val_counts=val_counts,
        ce_weights=ce_weights,
        expected=expected,
        feature=feature,
        recipe=recipe,
    )


def _resolve_execution_device(
    device: str, trainable_blocks: int, *, deterministic: bool
) -> torch.device:
    """Mirror the semantic task's actual optimization/execution backend."""
    from ...utils.device import resolve_device
    from ...utils.reproducibility import resolve_deterministic_device

    if int(trainable_blocks or 0) <= 0:
        return torch.device("cpu")
    resolved = (
        resolve_deterministic_device(device)
        if deterministic
        else resolve_device(str(device or "auto"))
    )
    if resolved.type == "mps":
        return torch.device("cpu")
    return resolved


def _capture_accelerator_rng(device: torch.device) -> dict[str, Any] | None:
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA RNG state cannot be captured without CUDA")
        return {"cuda": [item.clone() for item in torch.cuda.get_rng_state_all()]}
    if device.type == "mps":
        if not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise RuntimeError("MPS RNG state cannot be captured without MPS")
        return {"mps": torch.mps.get_rng_state().clone()}
    return None


def _validate_accelerator_rng_runtime(
    state: object, device: torch.device
) -> None:
    """Validate saved accelerator streams against the active target hardware."""
    from ...utils.reproducibility import validate_rng_tensor_state

    if not isinstance(state, Mapping):
        raise ValueError("saved accelerator RNG state must be a mapping")
    if device.type == "cuda":
        if set(state) != {"cuda"}:
            raise ValueError(
                "saved accelerator RNG state for CUDA execution must contain "
                "exactly the 'cuda' stream"
            )
        entries = state["cuda"]
        if not isinstance(entries, (list, tuple)) or not entries:
            raise ValueError(
                "saved accelerator RNG state cuda must be a nonempty sequence"
            )
        for index, entry in enumerate(entries):
            validate_rng_tensor_state(
                entry, label=f"saved accelerator RNG state cuda[{index}]"
            )
        if not torch.cuda.is_available():
            raise RuntimeError(
                "saved accelerator RNG state requires an available CUDA device"
            )
        templates = torch.cuda.get_rng_state_all()
        if len(entries) != len(templates):
            raise ValueError(
                "saved accelerator RNG state does not match the CUDA device count"
            )
        for index, (entry, template) in enumerate(zip(entries, templates)):
            if entry.numel() != template.numel():
                raise ValueError(
                    f"saved accelerator RNG state cuda[{index}] has the wrong size"
                )
        return
    if device.type == "mps":
        if set(state) != {"mps"}:
            raise ValueError(
                "saved accelerator RNG state for MPS execution must contain "
                "exactly the 'mps' stream"
            )
        entry = state["mps"]
        validate_rng_tensor_state(entry, label="saved accelerator RNG state mps")
        if not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise RuntimeError(
                "saved accelerator RNG state requires an available MPS device"
            )
        if entry.numel() != torch.mps.get_rng_state().numel():
            raise ValueError("saved accelerator RNG state mps has the wrong size")
        return
    raise ValueError("accelerator RNG state is only valid for CUDA or MPS execution")


def _resume_accelerator_state(
    state: Mapping[str, Any],
    saved_settings: Mapping[str, Any] | None,
    current_settings: Mapping[str, Any],
    device: torch.device,
    *,
    warn: bool,
) -> Mapping[str, Any] | None:
    """Resolve accelerator recovery compatibility before model/output mutation."""
    if saved_settings is None:
        return None
    saved_backend = saved_settings.get("backend")
    target_backend = device.type
    strict = bool(
        current_settings["deterministic"] or saved_settings.get("deterministic")
    )
    if target_backend in ("cuda", "mps"):
        if saved_backend != target_backend:
            if strict:
                raise ValueError(
                    "segment resume strict replay conflicts with saved "
                    f"reproducibility settings: backend saved={saved_backend!r} "
                    f"current={target_backend!r}"
                )
            if warn:
                print(
                    "[Warning] segment resume changes execution backend from "
                    f"{saved_backend!r} to {target_backend!r}; skipping incompatible "
                    "accelerator RNG state."
                )
            return None
        slot = state.get("accelerator_rng")
        if slot is None:
            if strict:
                raise ValueError(
                    "segment resume strict replay requires saved accelerator RNG "
                    f"state for backend {target_backend!r}"
                )
            if warn:
                print(
                    "[Warning] segment resume has no saved accelerator RNG state "
                    f"for backend {target_backend!r}; continuing best-effort with "
                    "the target-device policy."
                )
            return None
        _validate_accelerator_rng_runtime(slot, device)
        return slot
    if saved_backend in ("cuda", "mps") and saved_backend != target_backend:
        if warn:
            print(
                "[Warning] segment resume changes execution backend from "
                f"{saved_backend!r} to {target_backend!r}; skipping incompatible "
                "accelerator RNG state."
            )
    return None


def _restore_training_rng(
    *,
    python_state: Any,
    numpy_state: Any,
    torch_state: torch.Tensor,
    numpy_rng: Any,
    device: torch.device,
    accelerator_state: Mapping[str, Any] | None,
) -> None:
    """Restore Python/NumPy/Torch and accelerator streams transactionally."""
    if accelerator_state is not None:
        _validate_accelerator_rng_runtime(accelerator_state, device)
    prior_python = random.getstate()
    prior_torch = torch.get_rng_state()
    prior_numpy = numpy_rng.bit_generator.state
    prior_accelerator: Any = None
    if accelerator_state is not None:
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "saved accelerator RNG state requires an available CUDA device"
                )
            prior_accelerator = [
                item.clone() for item in torch.cuda.get_rng_state_all()
            ]
        elif device.type == "mps":
            if not (
                hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            ):
                raise RuntimeError(
                    "saved accelerator RNG state requires an available MPS device"
                )
            prior_accelerator = torch.mps.get_rng_state().clone()
        else:
            raise ValueError(
                "accelerator RNG state is only valid for CUDA or MPS execution"
            )
    try:
        random.setstate(python_state)
        numpy_rng.bit_generator.state = numpy_state
        torch.set_rng_state(torch_state)
        if accelerator_state is not None:
            if device.type == "cuda":
                torch.cuda.set_rng_state_all(list(accelerator_state["cuda"]))
            else:
                torch.mps.set_rng_state(accelerator_state["mps"])
    except BaseException as exc:
        rollback_errors: list[str] = []

        def rollback(name: str, action: Any) -> None:
            try:
                action()
            except BaseException as rollback_exc:  # pragma: no cover - defensive
                rollback_errors.append(f"{name}: {rollback_exc!r}")

        rollback("python", lambda: random.setstate(prior_python))
        rollback(
            "numpy",
            lambda: setattr(numpy_rng.bit_generator, "state", prior_numpy),
        )
        rollback("torch", lambda: torch.set_rng_state(prior_torch))
        if prior_accelerator is not None:
            if device.type == "cuda":
                rollback(
                    "accelerator",
                    lambda: torch.cuda.set_rng_state_all(prior_accelerator),
                )
            else:
                rollback(
                    "accelerator",
                    lambda: torch.mps.set_rng_state(prior_accelerator),
                )
        if rollback_errors:
            raise RuntimeError(
                f"failed to restore training RNG state ({exc}); rollback failed: "
                + "; ".join(rollback_errors)
            ) from exc
        raise


def fit_head(
    source: Any,
    train: SegmentSelection,
    val: SegmentSelection,
    *,
    out_dir: Path,
    settings: Mapping[str, Any],
    resume: Path | None = None,
    prepare_output: Any = None,
    fusion_recipe: SpatialFusionRecipe | None = None,
    deterministic: bool = False,
) -> Mapping[str, Any]:
    """Train one frozen-backbone task head with best/latest recovery."""
    from ...utils.progress import progress
    from .targets import build_truth
    from .model_io import validate_segment_feature

    out_dir = Path(out_dir)
    preflight = getattr(source, "fit_preflight", None) or preflight_fit(
        source, train, val, settings=settings, fusion_recipe=fusion_recipe
    )
    resolved, class_count = preflight["resolved"], preflight["class_count"]
    retained, excluded = preflight["retained"], preflight["excluded"]
    updates_per_epoch, ledger = preflight["updates_per_epoch"], preflight["ledger"]
    counts, ce_weights, expected = preflight["counts"], preflight["ce_weights"], preflight["expected"]
    recipe = preflight.get("recipe") or _resolve_fit_recipe(source, fusion_recipe)
    feature = validate_segment_feature(dict(expected["feature"]))
    grid_hw = (int(feature["grid_hw"][0]), int(feature["grid_hw"][1]))
    device = torch.device("cpu")
    tuned_names: list[str] = []
    if resolved["trainable_blocks"]:
        from .features import block_names

        encoder_device = getattr(source, "torch_device", None)
        if encoder_device is None:
            raise ValueError("trainable_blocks needs online encoding, not a feature cache")
        names = block_names(source)
        if not names:
            raise ValueError("the backbone exposes no transformer blocks")
        if resolved["trainable_blocks"] > len(names):
            raise ValueError(
                f"requested trainable_blocks={resolved['trainable_blocks']}, "
                f"but the backbone has only {len(names)} blocks"
            )
        selected_layers = tuple(getattr(source, "layers", (source.layer,)))
        if names[-1] not in selected_layers:
            raise ValueError(
                "trainable_blocks requires the final complete block among the "
                f"selected feature layers: selected {list(selected_layers)!r} while "
                f"unfreezing up to {names[-1]!r} would leave those blocks out of "
                "the loss path"
            )
        tuned_names = names[-int(resolved["trainable_blocks"]):]
        if encoder_device.type == "mps":
            # float64 reconstruction/loss is unsupported on MPS; stay on CPU.
            source.force_cpu()
            encoder_device = source.torch_device
        device = encoder_device
    start_epoch = 0
    global_update = 0
    best_scores: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    python_state = random.getstate()
    numpy_state = np.random.default_rng(resolved["seed"]).bit_generator.state
    torch_state = torch.get_rng_state()
    from ...utils.reproducibility import (
        loader_generator,
        make_reproducibility_settings,
        validate_resume_reproducibility,
    )

    current_reproducibility = make_reproducibility_settings(
        seed=int(resolved["seed"]),
        deterministic=bool(deterministic),
        backend=device.type,
        batch_size=int(resolved["batch_size"]),
        num_workers=int(resolved["num_workers"]),
        cpu_threads=torch.get_num_threads(),
    )
    saved_loader_state = None
    saved_accelerator_state = None
    if resume is not None:
        state = getattr(source, "resume_state", None) or load_training_snapshot(
            Path(resume), expected=expected, out_dir=out_dir
        )
        state = validate_segment_snapshot_payload(state)
        saved_settings, saved_loader_state = validate_resume_reproducibility(
            state.get("reproducibility"),
            state.get("loader_rng"),
            current_settings=current_reproducibility,
            label="segment resume",
        )
        saved_accelerator_state = _resume_accelerator_state(
            state,
            saved_settings,
            current_reproducibility,
            device,
            warn=True,
        )
        _validate_tuned_state(
            state.get("tuned", {}), tuned_names, len(tuned_names), where="snapshot current"
        )
        best_scores = state.get("best")
        if best_scores and best_scores.get("head") is not None:
            _validate_tuned_state(
                best_scores.get("tuned", {}), tuned_names, len(tuned_names), where="snapshot best"
            )
        model = _make_fit_model(
            recipe,
            class_count,
            device,
            resolved,
            fusion_state=state["fusion"]["state"],
            head_state=state["head"],
            isolated=True,
        )
        if tuned_names:
            from .features import set_tuned_blocks

            set_tuned_blocks(source, state.get("tuned") or {})
        optimizer = _make_optimizer(
            model.task_head, source, tuned_names, resolved, fusion=model.fusion
        )
        optimizer_names = _optimizer_parameter_names(
            model.task_head, source, tuned_names, model.fusion
        )
        if state["optimizer_param_names"] != optimizer_names:
            raise ValueError(
                "segmentation training snapshot does not match the current "
                "format; restart training with the current version: optimizer "
                "parameter names do not match the current model"
            )
        optimizer.load_state_dict(state["optimizer"])
        ledger = _resume_ledger(state["lr_ledger"], resolved, counts, expected)
        stopping = state.get("stopping") or {}
        since_best = int(stopping.get("since_best", 0))
        start_epoch = int(state["epoch"])
        global_update = int(state["global_update"])
        history = list(state.get("history") or [])
        python_state = _restored(state.get("python_rng"), python_state)
        numpy_state = _restored(state.get("numpy_rng"), numpy_state)
        torch_state = _restored(state.get("torch_rng"), torch_state)
    else:
        # The run seed initializes the head: an ambient torch RNG must not change
        # the weights a given --seed produces.
        torch.manual_seed(resolved["seed"])
        model = _make_fit_model(recipe, class_count, device, resolved)
        torch_state = torch.get_rng_state()
        optimizer = _make_optimizer(
            model.task_head, source, tuned_names, resolved, fusion=model.fusion
        )
        optimizer_names = _optimizer_parameter_names(
            model.task_head, source, tuned_names, model.fusion
        )
        since_best = 0
    best_head: dict[str, torch.Tensor] | None = (
        None
        if best_scores is None or best_scores.get("head") is None
        else {key: value.detach().clone() for key, value in best_scores["head"].items()}
    )
    best_tuned = {} if best_scores is None else dict(best_scores.get("tuned") or {})
    best_fusion = None if best_scores is None else best_scores.get("fusion")
    best_score = None if best_scores is None else best_scores.get("score")
    best_epoch = None if best_scores is None else best_scores.get("epoch")
    run_id = getattr(source, "attempt_run_id", None) or _run_id(out_dir)
    head_path = out_dir / "head.pth"
    latest_path = out_dir / "head_latest.pth"
    history_path = out_dir / "logs" / "epoch_metrics.segment.csv"
    curves_path = out_dir / "logs" / "training_curves_segment.pdf"

    # Validate every possible write before cleanup or the first training update.
    names = [
        "head.pth",
        "head_latest.pth",
        "logs/epoch_metrics.segment.csv",
        "logs/training_curves_segment.pdf",
        "logs/downstream-segment-train.log",
        "run_marker.json",
    ]
    if getattr(source, "execution", None):
        names.extend([".head_next.pth", ".head_previous.pth", ".training-pair.json", ".training-pair.json.tmp",
                      ".training-first-pair.json", ".training-first-pair.json.tmp"])
    names.extend(
        f"head_epoch_{epoch:04d}.pth"
        for epoch in range(1, resolved["max_epochs"] + 1)
    )
    for name in names:
        require_managed_path(out_dir / name, out_dir)
        require_managed_path(out_dir / f".{name}.tmp", out_dir)
    if prepare_output is not None:
        prepare_output()
    out_dir.mkdir(parents=True, exist_ok=True)
    from .runtime import _log_run

    _log_run(out_dir, "train", {"status": "ready", "start_epoch": start_epoch,
             "feature": dict(source.identity), "data": expected, "settings": resolved,
             "train_rows": len(retained), "val_rows": len(val.rows),
             "encoder_device": source.device, "head_device": str(device),
             "execution": getattr(source, "execution", None),
             "group_disjointness": "verified" if train.identity.get("group_column") else "unverified"})

    score_name = (
        "foreground_boundary_iou"
        if resolved["select_by"] == "boundary-iou"
        else "foreground_miou"
    )
    patience = resolved["early_stopping_patience"]
    print(format_training_start(
        "Segment",
        resuming=resume is not None,
        start_epoch=start_epoch + 1,
        total_epochs=int(resolved["max_epochs"]),
        optimizer_update=global_update,
        schedule=str(resolved["lr_schedule"]),
        warmup_epochs=float(resolved["warmup_epochs"]),
        validation_every=1,
        monitor=str(resolved["select_by"]),
        direction="max",
        selection="monitor",
        stopping_policy="patience" if patience is not None else "horizon",
        patience_epochs=patience,
    ))
    already_stopped = patience is not None and since_best >= patience
    stop_reason = "early-stop" if already_stopped else "horizon"
    epochs = range(start_epoch, start_epoch if already_stopped else resolved["max_epochs"])
    # Repair all RNG streams only after reconstruction/output validation and
    # immediately before resumed computation.
    numpy_rng = np.random.default_rng()
    _restore_training_rng(
        python_state=python_state,
        numpy_state=numpy_state,
        torch_state=torch_state,
        numpy_rng=numpy_rng,
        device=device,
        accelerator_state=saved_accelerator_state,
    )
    loader_rng = loader_generator(
        int(resolved["seed"]), state=saved_loader_state
    )
    for epoch in progress(epochs, desc="Segment train", unit="epoch"):
        epoch_started = time.monotonic()
        epoch_start_update = global_update
        model.train()
        order = numpy_rng.permutation(len(retained)).tolist()
        epoch_losses = {"ce": 0.0, "dice": 0.0, "total": 0.0}
        batches = 0
        learning_rate = None
        aug_rows = 0
        aug_foreground_rows = 0
        aug_fallback_rows = 0
        aug_crop_sides: list[int] = []
        eligible_class_pixels = torch.zeros(class_count, dtype=torch.int64, device=device)
        for start in progress(range(0, len(order), resolved["batch_size"]),
                              desc=f"Segment epoch {epoch + 1}", unit="batch", leave=False):
            chunk = order[start : start + resolved["batch_size"]]
            batch_rows = [retained[position] for position in chunk]
            grids = _batch_grids(
                source,
                batch_rows,
                augmentation=resolved["augmentation"],
                seed=resolved["seed"],
                epoch=epoch,
                num_workers=resolved["num_workers"],
                requires_grad=bool(tuned_names),
            )
            batch_logits: list[torch.Tensor] = []
            batch_labels: list[torch.Tensor] = []
            batch_eligible: list[torch.Tensor] = []
            batch_boundary: list[torch.Tensor] = []
            for grid, row in zip(grids, batch_rows):
                truth = build_truth(row, train.schema)
                labels, valid = _eligibility_mask(truth, grid)
                if resolved["augmentation"] != "none":
                    aug_rows += 1
                    aug_foreground_rows += int(bool(((labels > 0) & valid).any()))
                if resolved["augmentation"] == "native":
                    crop = next(op for op in grid.trace.operations if op.kind == "crop")
                    aug_crop_sides.append(int(crop.params["width"]))
                if not bool(valid.any()):
                    grid = _batch_grids(
                        source, [row], augmentation="none", seed=resolved["seed"],
                        epoch=epoch, num_workers=resolved["num_workers"],
                        requires_grad=bool(tuned_names),
                    )[0]
                    labels, valid = _eligibility_mask(truth, grid)
                    aug_fallback_rows += 1
                    if not bool(valid.any()):
                        raise ValueError(
                            f"{row.image_key!r} lost all supervision before an update; "
                            "the run is aborted instead of stepping AdamW without loss"
                        )
                height, width = int(grid.trace.view_wh[1]), int(grid.trace.view_wh[0])
                xy = _view_pixel_centers(height, width).to(device)
                inputs = segment_grid_inputs(grid, device=device)
                logits = model(inputs)
                fine_coverage, patch_hw = scaled_coverage(
                    grid.trace,
                    token_patch_hw=(
                        int(grid.identity["patch_hw"][0]),
                        int(grid.identity["patch_hw"][1]),
                    ),
                    upsample=resolved["upsample"],
                )
                coverage = grid.coverage if fine_coverage is None else fine_coverage
                reconstruction = reconstruct(
                    logits,
                    coverage.to(device),
                    xy,
                    view_hw=(height, width),
                    patch_hw=patch_hw,
                )
                labels = labels.to(device)
                valid = valid.to(device)
                eligible = valid.reshape(-1) & reconstruction.support
                if not bool(eligible.any()):
                    continue
                eligible_class_pixels += torch.bincount(
                    labels.reshape(-1)[eligible].to(torch.long), minlength=class_count
                )
                batch_logits.append(reconstruction.values)
                batch_labels.append(labels.reshape(-1))
                batch_eligible.append(eligible)
                batch_boundary.append(
                    boundary_pixels(labels, eligible, width=max(patch_hw))
                    if resolved["boundary_weight"] > 0
                    else torch.zeros_like(eligible)
                )
            if not batch_logits:  # pragma: no cover - base view is guaranteed above
                raise ValueError("a training batch kept no supervision")
            # One loss over the whole minibatch: Dice pools eligible pixels within
            # each foreground class across images, then averages classes equally.
            weights = None if ce_weights is None else ce_weights.to(device)
            loss, parts = semantic_loss(
                torch.cat(batch_logits, dim=1),
                torch.cat(batch_labels),
                torch.cat(batch_eligible),
                ce_weights=weights,
                boundary=torch.cat(batch_boundary),
                boundary_weight=resolved["boundary_weight"],
            )
            batch_loss = loss.to(torch.float64)
            epoch_losses["ce"] += float(parts["ce"].detach())
            epoch_losses["dice"] += float(parts["dice"].detach())
            optimizer.zero_grad(set_to_none=True)
            learning_rate = lr_at(ledger, global_update)
            for index, group in enumerate(optimizer.param_groups):
                group["lr"] = learning_rate * (
                    resolved["backbone_learning_rate"] / resolved["learning_rate"]
                    if index == 1 else 1.0
                )
            batch_loss.backward()
            optimizer.step()
            global_update += 1
            batches += 1
            epoch_losses["total"] += float(batch_loss.detach())

        metrics = _validate(
            source,
            model,
            val.rows,
            val.schema,
            class_count,
            upsample=resolved["upsample"],
            device=device if tuned_names else None,
        )
        score = metrics[score_name]
        improved = score is not None and (best_score is None or score > best_score)
        if improved:
            best_score = score
            best_epoch = epoch + 1
            best_head = {
                key: value.detach().clone()
                for key, value in model.task_head.state_dict().items()
            }
            best_fusion = build_fusion_payload(recipe, model.fusion, grid_hw)
            best_tuned = _tuned_state(source, tuned_names)
            since_best = 0
        else:
            since_best += 1
        updated = global_update > epoch_start_update
        row = {
            "epoch": epoch + 1,
            "updates": global_update,
            "lr": learning_rate,
            "ce": epoch_losses["ce"] / max(1, batches),
            "dice": epoch_losses["dice"] / max(1, batches),
            "total": epoch_losses["total"] / max(1, batches),
            "foreground_miou": metrics["foreground_miou"],
            "foreground_mdice": metrics["foreground_mdice"],
            "foreground_boundary_iou": metrics["foreground_boundary_iou"],
            "aug_foreground_rate": (
                aug_foreground_rows / aug_rows if aug_rows else None
            ),
            "aug_fallback_rate": (
                aug_fallback_rows / aug_rows if aug_rows else None
            ),
            "aug_crop_sides": aug_crop_sides,
            "eligible_class_pixels": eligible_class_pixels.tolist(),
            "total_epochs": int(resolved["max_epochs"]),
            "selected_epoch": best_epoch,
            "monitor": str(resolved["select_by"]),
            "monitor_value": score,
            "best_value": best_score,
            "elapsed_seconds": time.monotonic() - epoch_started,
            "backbone_lr": (
                learning_rate * resolved["backbone_learning_rate"] / resolved["learning_rate"]
                if tuned_names and learning_rate is not None
                else None
            ),
        }
        history.append(row)
        summary = EpochSummary(
            "Segment",
            epoch + 1,
            int(resolved["max_epochs"]),
            global_update,
            row["total"] if updated else None,
            {
                "ce": row["ce"] if updated else None,
                "dice": row["dice"] if updated else None,
            },
            {
                "foreground_miou": metrics["foreground_miou"],
                "foreground_mdice": metrics["foreground_mdice"],
                "foreground_boundary_iou": metrics["foreground_boundary_iou"],
            },
            str(resolved["select_by"]),
            score,
            best_epoch,
            best_score,
            {
                "head": row["lr"] if updated else None,
                **({"backbone": row["backbone_lr"] if updated else None} if tuned_names else {}),
            },
            row["elapsed_seconds"],
        )
        snapshot = {
            "format": SNAPSHOT_FORMAT,
            "run_id": run_id,
            "epoch": epoch + 1,
            "global_update": global_update,
            "head": model.task_head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best": {
                "head": best_head,
                "tuned": best_tuned,
                "score": best_score,
                "score_name": score_name,
                "epoch": best_epoch,
                "fusion": best_fusion,
            },
            "history": history,
            "stopping": {"since_best": int(since_best)},
            "lr_ledger": ledger,
            "tuned": _tuned_state(source, tuned_names),
            "identity": expected,
            "python_rng": random.getstate(),
            "numpy_rng": numpy_rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "reproducibility": dict(current_reproducibility),
            "loader_rng": loader_rng.get_state().clone(),
            "excluded_rows": excluded,
            "fusion": build_fusion_payload(recipe, model.fusion, grid_hw),
            "optimizer_param_names": optimizer_names,
        }
        if device.type in ("cuda", "mps"):
            snapshot["accelerator_rng"] = _capture_accelerator_rng(device)
        if getattr(source, "execution", None):
            from .snapshots import publish_training_pair
            snapshot["execution"] = dict(source.execution)
            publish_training_pair(out_dir, snapshot)
            complete_attempt = getattr(source, "attempt_complete", None)
            if complete_attempt:
                complete_attempt()
        else:
            save_training_snapshot(latest_path, snapshot, out_dir=out_dir)
            write_run_marker(out_dir, {"run_id": run_id, "latest_epoch": epoch + 1,
                                      "latest_sha256": sha256_bytes(latest_path.read_bytes())})
        _write_history(history_path, history, out_dir)
        _log_run(out_dir, "train", {
            "status": "epoch_complete", "summary": summary, **history[-1]
        })
        stopped = patience is not None and since_best >= patience
        if stopped:
            stop_reason = "early-stop"
        if (epoch + 1) % resolved["save_every_epochs"] == 0 or epoch + 1 == resolved["max_epochs"] or stopped:
            save_training_snapshot(
                out_dir / f"head_epoch_{epoch + 1:04d}.pth", snapshot, out_dir=out_dir
            )
        if stopped:
            break

    if best_head is None or best_score is None:
        raise ValueError("no epoch produced a selectable foreground mIoU")
    if not epochs:
        # A no-update branch still needs recovery state bound to its own run.
        snapshot = {
            **state,
            "run_id": run_id,
            "identity": expected,
            "lr_ledger": ledger,
            "fusion": build_fusion_payload(recipe, model.fusion, grid_hw),
            "optimizer_param_names": optimizer_names,
        }
        if getattr(source, "execution", None):
            from .snapshots import publish_training_pair
            snapshot["execution"] = dict(source.execution)
            publish_training_pair(out_dir, snapshot)
            complete_attempt = getattr(source, "attempt_complete", None)
            if complete_attempt:
                complete_attempt()
        else:
            save_training_snapshot(latest_path, snapshot, out_dir=out_dir)
            write_run_marker(out_dir, {
                "run_id": run_id,
                "latest_epoch": start_epoch,
                "latest_sha256": sha256_bytes(latest_path.read_bytes()),
            })
        save_training_snapshot(out_dir / f"head_epoch_{start_epoch:04d}.pth", snapshot, out_dir=out_dir)
        _write_history(history_path, history, out_dir)
    model.task_head.load_state_dict(best_head)
    if best_fusion is not None:
        model.fusion.load_state_dict(dict(best_fusion["state"]))
    if tuned_names:
        from .features import set_tuned_blocks

        set_tuned_blocks(source, best_tuned)
    tuned_state = best_tuned
    metadata = {
        "format": HEAD_FORMAT,
        "arch": resolved["arch"],
        "upsample": int(resolved["upsample"]),
        "decoder": {"width": 64} if resolved["arch"] == "decoder" else None,
        "tuned_blocks": len(tuned_names),
        "tuned_names": list(tuned_names),
        "tuned": tuned_state,
        "tuned_digest": tuned_digest(tuned_state) if tuned_state else None,
        "selection": {
            "metric": resolved["select_by"],
            "score_name": score_name,
            "score": best_score,
        },
        "head": {
            key: value.detach().clone()
            for key, value in model.task_head.state_dict().items()
        },
        "schema": train.schema.to_json(),
        "feature": feature,
        "network_size": int(source.network_size),
        "selected_epoch": best_epoch,
        "score": best_score,
        "score_name": score_name,
        "history": history,
        "lr_ledger": ledger,
        "excluded_rows": excluded,
        "long_tail": {"mode": resolved["long_tail"], "counts": counts.tolist()},
        "fusion": best_fusion,
    }
    metadata = validate_segment_model_payload(metadata)
    require_managed_path(head_path, out_dir)
    temporary = head_path.with_name(f".{head_path.name}.tmp")
    require_managed_path(temporary, out_dir)
    torch.save(metadata, temporary)
    temporary.replace(head_path)
    print(format_selection(
        "Segment",
        epoch=int(best_epoch),
        monitor=str(resolved["select_by"]),
        direction="max",
        value=float(best_score),
        checkpoint=head_path,
    ))
    import csv

    with history_path.open(newline="", encoding="utf-8") as handle:
        history_rows = list(csv.DictReader(handle))
    curves = _render_training_curves(
        curves_path,
        history_rows,
        best_epoch,
        monitor=str(resolved["select_by"]),
        monitor_value=float(best_score),
    )
    return {
        "status": "completed",
        "head": str(head_path),
        "latest": str(latest_path),
        "history_csv": str(history_path),
        "training_curves": str(curves_path) if curves else None,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "monitor": str(resolved["select_by"]),
        "stop_reason": stop_reason,
        "last_epoch": int(history[-1]["epoch"]) if history else int(start_epoch),
        "updates": global_update,
        "updates_per_epoch": updates_per_epoch,
        "excluded_rows": excluded,
        "history": history,
        "lr_ledger": ledger,
        "class_counts": counts.tolist(),
        "ce_weights": None if ce_weights is None else ce_weights.tolist(),
    }


def _resume_ledger(
    stored: Mapping[str, Any],
    resolved: Mapping[str, Any],
    counts: torch.Tensor,
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    from .snapshots import _validate_ledger

    _validate_ledger(stored)
    ledger = dict(stored)
    if int(ledger["updates_per_epoch"]) * int(ledger["max_epochs"]) < int(ledger["next_update"]):
        raise ValueError("stored LR ledger is shorter than its next update")
    if resolved["max_epochs"] > int(ledger["max_epochs"]):
        ledger = extend_lr_ledger(ledger, max_epochs=resolved["max_epochs"])
    elif resolved["max_epochs"] < int(ledger["max_epochs"]):
        raise ValueError(
            "the requested max_epochs would shorten an existing LR trajectory"
        )
    return ledger


def _restored(stored: Any, default: Any) -> Any:
    return default if stored is None else stored


def _run_id(out_dir: Path) -> str:
    marker = out_dir / "run_marker.json"
    if marker.is_file():
        try:
            return str(json.loads(marker.read_text(encoding="utf-8"))["run_id"])
        except (OSError, ValueError, KeyError):  # pragma: no cover - marker validated on resume
            pass
    return canonical_digest({"out_dir": str(out_dir), "pid": os.getpid()})


def _write_history(path: Path, history: list[dict[str, Any]], out_dir: Path) -> None:
    import csv
    import io

    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=[
            "epoch",
            "updates",
            "lr",
            "ce",
            "dice",
            "total",
            "foreground_miou",
            "foreground_mdice",
            "foreground_boundary_iou",
            "aug_foreground_rate",
            "aug_fallback_rate",
            "aug_crop_sides",
            "eligible_class_pixels",
            "total_epochs",
            "selected_epoch",
            "monitor",
            "monitor_value",
            "best_value",
            "elapsed_seconds",
            "backbone_lr",
        ],
    )
    writer.writeheader()
    for row in history:
        writer.writerow({key: row.get(key) for key in writer.fieldnames})
    require_managed_path(path, out_dir)
    temporary = path.with_name(f".{path.name}.tmp")
    require_managed_path(temporary, out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(buffer.getvalue(), encoding="utf-8")
    temporary.replace(path)


def _render_training_curves(
    path: Path,
    history: list[dict[str, Any]],
    selected_epoch: int | None,
    *,
    monitor: str | None = None,
    monitor_value: float | None = None,
) -> bool:
    """Render the numeric history to one headless PDF page; skip without matplotlib."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except ImportError:
        print("[Warning] matplotlib is missing -> skip segment training curves.")
        return False

    def number(row, key):
        value = row.get(key)
        if value is None or value == "":
            return np.nan
        return float(value)

    def integer(row, key):
        value = row.get(key)
        if value is None or value == "":
            return None
        return int(float(value))

    epochs = [integer(row, "epoch") for row in history]
    previous_updates = 0
    updated_rows = []
    for row in history:
        updates = integer(row, "updates")
        updated = updates is None or updates > previous_updates
        if updates is not None:
            previous_updates = updates
        updated_rows.append(updated)

    def masked(key):
        return [
            number(row, key) if updated else np.nan
            for row, updated in zip(history, updated_rows)
        ]

    figure, (loss_axis, metric_axis, lr_axis) = plt.subplots(
        3, 1, figsize=(8, 9), sharex=True
    )
    for field in ("ce", "dice", "total"):
        loss_axis.plot(epochs, masked(field), label=field)
    loss_axis.set_ylabel("training loss")
    metric_axis.plot(
        epochs, [number(row, "foreground_miou") for row in history], label="validation mIoU"
    )
    metric_axis.plot(
        epochs, [number(row, "foreground_mdice") for row in history], label="validation mDice"
    )
    metric_axis.plot(
        epochs,
        [number(row, "foreground_boundary_iou") for row in history],
        label="validation Boundary IoU",
    )
    metric_axis.set_ylabel("foreground validation metric")
    metric_axis.set_xlabel("epoch")
    for field, label in (("lr", "head LR"), ("backbone_lr", "backbone LR")):
        values = masked(field)
        if not np.isnan(values).all():
            lr_axis.plot(epochs, values, label=label)
    lr_axis.set_ylabel("learning rate")
    lr_axis.set_xlabel("epoch")
    if monitor is None and history:
        monitor = history[-1].get("monitor")
    if monitor_value is None and history:
        candidate = history[-1].get("best_value")
        if candidate not in (None, ""):
            monitor_value = float(candidate)
    if selected_epoch is not None:
        marker = f"selected epoch {selected_epoch}"
        if monitor:
            marker += f" monitor={monitor}"
        if monitor_value is not None:
            marker += f" value={float(monitor_value):.6g}"
        for axis in (loss_axis, metric_axis, lr_axis):
            axis.axvline(
                selected_epoch,
                color="black",
                linestyle="--",
                label=marker,
            )
    for axis in (loss_axis, metric_axis, lr_axis):
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7)
    loss_axis.set_title("Downstream segment semantic head")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(path) as pdf:
        pdf.savefig(figure, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return True


def _validate(
    source: Any,
    head: torch.nn.Module,
    rows: tuple[SegmentRow, ...],
    schema: Any,
    class_count: int,
    *,
    upsample: int = 1,
    device: Any = None,
) -> Mapping[str, Any]:
    head.eval()
    counts = np.zeros((class_count, class_count), dtype=np.int64)
    surface_intersection = 0
    surface_union = 0
    from ...utils.progress import progress

    with torch.no_grad():
        for row in progress(rows, desc="Segment validation", unit="image", leave=False):
            grid = _base_grid(source, row)
            inputs = (
                segment_grid_inputs(grid, device=device)
                if device is not None
                else segment_grid_inputs(grid)
            )
            logits = head(inputs)
            from .targets import build_truth

            truth = build_truth(row, schema)
            fine_coverage, patch_hw = scaled_coverage(
                grid.trace,
                token_patch_hw=(
                    int(grid.identity["patch_hw"][0]),
                    int(grid.identity["patch_hw"][1]),
                ),
                upsample=upsample,
            )
            coverage = grid.coverage if fine_coverage is None else fine_coverage
            reconstruction = reconstruct_source(
                logits,
                coverage.to(device) if device is not None else coverage,
                grid.trace,
                patch_hw=patch_hw,
            )
            eligible = np.asarray(truth.eligible)
            support = reconstruction.support.cpu().numpy()
            missing = eligible & ~support
            if bool(missing.any()):
                raise ValidationCoverageError(
                    f"{row.image_key!r} has {int(missing.sum())} truth-eligible "
                    "pixel(s) without prediction support; the epoch cannot be scored"
                )
            predicted = (
                reconstruction.values.argmax(dim=0).cpu().numpy()
            )
            counts += pixel_confusion(
                truth.labels,
                predicted,
                eligible,
                class_count=class_count,
            )
            surfaces = boundary_surface(
                truth.labels,
                predicted,
                eligible,
                class_count=class_count,
                band_px=band_width(row.width, row.height),
                include_hd95=False,
            )
            surface_intersection += sum(int(entry["intersection"]) for entry in surfaces.values())
            surface_union += sum(int(entry["union"]) for entry in surfaces.values())
    summary = dict(summarize_confusion(counts))
    summary["foreground_boundary_iou"] = (
        surface_intersection / surface_union if surface_union else None
    )
    return summary


def load_head(
    path: Path, *, expected_feature: Mapping[str, Any]
) -> tuple[torch.nn.Module, ClassSchema, Mapping[str, Any]]:
    """Load the current fitted model wrapper and verify its feature contract."""
    from ...utils.checkpoint import preserved_rng
    from .features import feature_contract
    from .model import SegmentSpatialModel, make_task_head
    from .model_io import (
        FEATURE_IDENTITY_FIELDS,
        validate_segment_feature,
    )

    prefix = (
        "segmentation model does not match the current format; retrain with "
        "the current version"
    )
    import pickle

    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError, OSError) as exc:
        raise ValueError(
            f"{prefix}: {path} is not a readable fitted segment model"
        ) from exc
    payload = validate_segment_model_payload(payload)
    try:
        expected_norm = validate_segment_feature(dict(expected_feature))
    except ValueError as exc:
        raise ValueError(
            f"{prefix}: expected feature identity is not the complete current "
            f"schema: {exc}"
        ) from exc
    stored_contract = feature_contract(payload["feature"])
    expected_contract = feature_contract(expected_norm)
    for key in expected_contract:
        if stored_contract.get(key) != expected_contract[key]:
            raise ValueError(
                f"{prefix}: head feature {key!r} is "
                f"{stored_contract.get(key)!r}, expected {expected_contract[key]!r}"
            )
    schema = ClassSchema.from_json(payload["schema"])
    arch = str(payload["arch"])
    upsample = int(payload["upsample"])
    recipe = SpatialFusionRecipe.from_json(payload["fusion"]["recipe"])
    decoder = payload["decoder"]
    width = 64 if decoder is None else int(decoder["width"])
    with preserved_rng():
        task_head = make_task_head(
            fusion_output_channels(recipe),
            schema.class_count,
            torch.device("cpu"),
            arch=arch,
            upsample=upsample,
            width=width,
        )
        fusion = SpatialFusion(recipe, fitted_state=payload["fusion"]["state"])
        loaded = SegmentSpatialModel(
            fusion, task_head, arch=arch, upsample=upsample
        )
    loaded.task_head.load_state_dict(dict(payload["head"]))
    loaded.eval()
    metadata = dict(payload)
    metadata["tuned"] = payload["tuned"]
    metadata["arch"] = arch
    metadata["upsample"] = upsample
    for parameter in loaded.parameters():
        parameter.requires_grad_(False)
    return loaded, schema, metadata
