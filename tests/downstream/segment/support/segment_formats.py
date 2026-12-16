"""Complete current-format fixtures for model and snapshot lifecycle tests."""

from __future__ import annotations

import random
from typing import Any, Mapping

import numpy as np
import torch

from otuformer.constants import IMAGENET_MEAN, IMAGENET_STD
from otuformer.downstream.segment.model import make_task_head
from otuformer.downstream.segment.model_io import (
    HEAD_FORMAT,
    SNAPSHOT_FORMAT,
)
from otuformer.downstream.segment.records import ClassSchema
from otuformer.downstream.segment.snapshots import build_lr_ledger
from otuformer.vision.spatial_fusion import (
    SpatialFusion,
    fusion_output_channels,
    fusion_stage_grids,
    resolve_spatial_fusion,
)

DEFAULT_SCHEMA = ClassSchema.build(("Head", "Pronotum"), (7, 9))


def make_feature(
    *,
    layers=("blocks.11",),
    widths=(8,),
    source_preset: str | None = "last",
    size: int = 32,
    patch: int = 16,
    **overrides,
):
    grid = size // patch
    identity = {
        "mode": "checkpoint",
        "product_id": None,
        "checkpoint_sha256": "c" * 64,
        "branch": "teacher",
        "model_name": "vit_tiny_patch16_224",
        "source_preset": source_preset,
        "layers": list(layers),
        "source_widths": [int(value) for value in widths],
        "norm": "backbone",
        "norm_module": {"path": "norm", "qualname": "torch.nn.LayerNorm"},
        "epsilon": 1e-12,
        "l2": False,
        "norm_order": "per-layer",
        "l2_order": "per-layer",
        "input_hw": [size, size],
        "patch_hw": [patch, patch],
        "grid_hw": [grid, grid],
        "position": None,
        "normalization": {
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "space": "rgb01",
        },
        "prefix_tokens": 1,
        "register_tokens": 0,
        "added_register_tokens": 0,
        "eval_transform": "whole-specimen-pad",
    }
    identity.update(overrides)
    return identity


def make_recipe(
    *,
    layers=("blocks.11",),
    widths=(8,),
    kind: str = "single-stage",
    aggregation: str | None = None,
    width: int = 64,
):
    return resolve_spatial_fusion(
        tuple(layers),
        tuple(int(value) for value in widths),
        kind=kind,
        aggregation=aggregation,
        width=int(width),
    )


def make_settings(
    *,
    arch: str = "linear",
    upsample: int = 1,
    trainable_blocks: int = 0,
    max_epochs: int | None = None,
    schedule: str = "constant",
    warmup_epochs: float = 0.0,
    **overrides,
):
    settings: dict[str, Any] = {
        "learning_rate": 0.01,
        "weight_decay": 0.0,
        "seed": 42,
        "early_stopping_patience": None,
        "save_every_epochs": 1,
        "augmentation": "none",
        "long_tail": "none",
        "select_by": "miou",
        "boundary_weight": 0.0,
        "arch": arch,
        "upsample": upsample,
        "trainable_blocks": trainable_blocks,
        "backbone_learning_rate": 0.001,
        "lr_schedule": schedule,
        "warmup_epochs": warmup_epochs,
        "batch_size": 1,
    }
    settings.update(overrides)
    if settings.get("boundary_weight", 0.0) > 0 or settings.get("long_tail") == "ce":
        settings["loss_version"] = "eligible-inner-band-composed-ce-v1"
    return settings


def make_fusion_payload(
    recipe,
    *,
    state: Mapping[str, torch.Tensor] | None = None,
    grid_hw: tuple[int, int] = (2, 2),
    seed: int = 1,
):
    if state is None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            fusion = SpatialFusion(recipe)
            state = fusion.fitted_state()
    return {
        "recipe": recipe.to_json(),
        "state": {
            key: value.detach().cpu().clone()
            for key, value in sorted(state.items())
        },
        "input_grid_hw": [int(grid_hw[0]), int(grid_hw[1])],
        "stage_grid_hw": [
            [int(pair[0]), int(pair[1])]
            for pair in fusion_stage_grids(recipe, tuple(int(v) for v in grid_hw))
        ],
    }


def make_model_payload(
    *,
    schema=None,
    arch: str = "linear",
    upsample: int = 1,
    recipe=None,
    feature=None,
    seed: int = 1,
    **overrides,
):
    schema = DEFAULT_SCHEMA if schema is None else schema
    layers = ("blocks.11",) if feature is None else tuple(feature["layers"])
    widths = (8,) if feature is None else tuple(feature["source_widths"])
    if recipe is None:
        recipe = make_recipe(layers=layers, widths=widths)
    if feature is None:
        feature = make_feature(layers=layers, widths=widths)
    fusion = make_fusion_payload(
        recipe, seed=seed, grid_hw=tuple(int(v) for v in feature["grid_hw"])
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = make_task_head(
            fusion_output_channels(recipe),
            schema.class_count,
            torch.device("cpu"),
            arch=arch,
            upsample=upsample,
        )
    score_name = "foreground_miou"
    payload = {
        "format": HEAD_FORMAT,
        "arch": arch,
        "upsample": upsample,
        "decoder": {"width": 64} if arch == "decoder" else None,
        "tuned_blocks": 0,
        "tuned_names": [],
        "tuned": {},
        "tuned_digest": None,
        "selection": {
            "metric": "miou",
            "score_name": score_name,
            "score": 0.5,
        },
        "head": {
            key: value.detach().clone()
            for key, value in head.state_dict().items()
        },
        "schema": schema.to_json(),
        "feature": feature,
        "network_size": int(feature["input_hw"][0]),
        "selected_epoch": 1,
        "score": 0.5,
        "score_name": score_name,
        "history": [],
        "lr_ledger": build_lr_ledger(
            schedule="constant",
            base_lr=0.01,
            updates_per_epoch=1,
            max_epochs=1,
            warmup_epochs=0.0,
        ),
        "excluded_rows": [],
        "long_tail": {
            "mode": "none",
            "counts": [0] * schema.class_count,
        },
        "fusion": fusion,
    }
    payload.update(overrides)
    return payload


def make_segment_snapshot(
    *,
    run_id: str = "test-run",
    epoch: int = 1,
    global_update: int | None = None,
    arch: str = "linear",
    upsample: int = 1,
    recipe=None,
    feature=None,
    schema=None,
    trainable_blocks: int = 0,
    tuned: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
    best_selected: bool = True,
    execution: Mapping[str, Any] | None = None,
    seed: int = 1,
    **overrides,
):
    schema = DEFAULT_SCHEMA if schema is None else schema
    layers = ("blocks.11",) if feature is None else tuple(feature["layers"])
    widths = (8,) if feature is None else tuple(feature["source_widths"])
    if recipe is None:
        recipe = make_recipe(layers=layers, widths=widths)
    if feature is None:
        feature = make_feature(layers=layers, widths=widths)
    if trainable_blocks:
        raise ValueError("factory supports trainable_blocks=0 snapshots only")
    tuned = {} if tuned is None else dict(tuned)
    global_update = epoch if global_update is None else global_update
    model = make_model_payload(
        schema=schema,
        arch=arch,
        upsample=upsample,
        recipe=recipe,
        feature=feature,
        seed=seed,
    )
    settings = make_settings(arch=arch, upsample=upsample)
    identity = {
        "feature": feature,
        "schema": schema.to_json(),
        "train": "train-digest",
        "val": "val-digest",
        "settings": settings,
        "fusion": recipe.to_json(),
    }
    fusion = model["fusion"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        fusion_module = SpatialFusion(recipe)
        group0 = [f"head.{name}" for name, _ in _head_param_names(model["head"])]
        group0 += [
            f"fusion.{name}" for name, _ in fusion_module.canonical_named_parameters()
        ]
    optimizer = {
        "state": {},
        "param_groups": [
            {
                "lr": 0.01,
                "betas": (0.9, 0.999),
                "eps": 1e-08,
                "weight_decay": 0.0,
                "amsgrad": False,
                "maximize": False,
                "foreach": None,
                "capturable": False,
                "differentiable": False,
                "fused": None,
                "decoupled_weight_decay": True,
                "params": list(range(len(group0))),
            }
        ],
    }
    if best_selected:
        best = {
            "head": {
                key: value.detach().clone()
                for key, value in model["head"].items()
            },
            "tuned": {},
            "score": 0.5,
            "score_name": "foreground_miou",
            "epoch": epoch,
            "fusion": {
                "recipe": fusion["recipe"],
                "state": {
                    key: value.detach().clone()
                    for key, value in fusion["state"].items()
                },
                "input_grid_hw": list(fusion["input_grid_hw"]),
                "stage_grid_hw": [list(pair) for pair in fusion["stage_grid_hw"]],
            },
        }
    else:
        best = {
            "head": None,
            "tuned": {},
            "score": None,
            "score_name": "foreground_miou",
            "epoch": None,
            "fusion": None,
        }
    snapshot = {
        "format": SNAPSHOT_FORMAT,
        "run_id": run_id,
        "epoch": epoch,
        "global_update": global_update,
        "head": model["head"],
        "optimizer": optimizer,
        "best": best,
        "history": [],
        "stopping": {"since_best": 0},
        "lr_ledger": build_lr_ledger(
            schedule="constant",
            base_lr=0.01,
            updates_per_epoch=1,
            max_epochs=max(epoch, 1),
            warmup_epochs=0.0,
        ),
        "tuned": tuned,
        "identity": identity,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.default_rng(seed).bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "excluded_rows": [],
        "fusion": fusion,
        "optimizer_param_names": [group0],
    }
    if execution is not None:
        snapshot["execution"] = dict(execution)
    snapshot.update(overrides)
    return snapshot


def _head_param_names(state):
    # Capture named_parameters order from the same module builder in make_model_payload.
    class_names = [
        (name, None)
        for name in state
        if name in ("weight", "bias")
    ]
    if class_names and set(state) == {"weight", "bias"}:
        return class_names
    # Decoder parameter order is fixed by module registration in SegmentDecoder.
    return [
        ("proj.weight", None),
        ("proj.bias", None),
        ("block_one.weight", None),
        ("block_one.bias", None),
        ("block_two.weight", None),
        ("block_two.bias", None),
        ("classifier.weight", None),
        ("classifier.bias", None),
    ]
