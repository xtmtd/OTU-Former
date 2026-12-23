"""Detection adapter: fuse one row's shared feature grids into spatial levels."""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from ...vision.spatial_fusion import SpatialFusion, SpatialFusionRecipe
from ...vision.spatial_source import SpatialSource, SpatialViewRequest
from .levels import LevelPlan, SpatialLevel, pool_detection_level
from .records import DetectionRow

__all__ = ["prepare_detection_features"]


def _grid_valid(grid: object, height: int, width: int) -> torch.Tensor:
    valid = grid.conservative_valid
    if tuple(valid.shape) == (height, width):
        return valid.bool()
    view_height, view_width = int(grid.trace.view_wh[1]), int(grid.trace.view_wh[0])
    if (
        view_height % height == 0
        and view_width % width == 0
        and valid.numel() == view_height * view_width
    ):
        patch_h, patch_w = view_height // height, view_width // width
        return valid.bool().reshape(height, patch_h, width, patch_w).all(dim=(1, 3))
    return valid.bool()


def _resize_coverage(coverage: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if tuple(coverage.shape) == (height, width):
        return coverage
    resized = F.interpolate(
        coverage.float()[None, None],
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    return resized.clamp(0.0, 1.0).to(dtype=coverage.dtype)


def _resize_valid(valid: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if tuple(valid.shape) == (height, width):
        return valid.bool()
    resized = F.interpolate(
        valid.float()[None, None],
        size=(height, width),
        mode="nearest",
    )[0, 0]
    return resized > 0.5


def _uniform_geometry(
    trace: object, height: int, width: int, *, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    view_width, view_height = trace.view_wh
    xs = (torch.arange(width, device=device, dtype=dtype) + 0.5) * (
        float(view_width) / width
    )
    ys = (torch.arange(height, device=device, dtype=dtype) + 0.5) * (
        float(view_height) / height
    )
    centres = torch.stack(
        (xs.unsqueeze(0).expand(height, width), ys.unsqueeze(1).expand(height, width)),
        dim=-1,
    )
    x_edges = torch.arange(width + 1, device=device, dtype=dtype) * (
        float(view_width) / width
    )
    y_edges = torch.arange(height + 1, device=device, dtype=dtype) * (
        float(view_height) / height
    )
    x1 = x_edges[:-1].unsqueeze(0).expand(height, width)
    x2 = x_edges[1:].unsqueeze(0).expand(height, width)
    y1 = y_edges[:-1].unsqueeze(1).expand(height, width)
    y2 = y_edges[1:].unsqueeze(1).expand(height, width)
    extents = torch.stack((x1, y1, x2, y2), dim=-1)
    return centres, extents


def prepare_detection_features(
    source: SpatialSource,
    rows: Sequence[DetectionRow],
    *,
    recipe: SpatialFusionRecipe,
    plan: LevelPlan,
    requires_grad: bool,
    fusion: SpatialFusion | None = None,
    augmentation: str = "none",
    augmentation_seed: int | None = None,
    num_workers: int = 0,
) -> tuple[tuple[SpatialLevel, ...], ...]:
    """Read one row, run shared fusion once and return selected pooled levels."""
    if not isinstance(recipe, SpatialFusionRecipe):
        raise ValueError("prepare_detection_features needs a SpatialFusionRecipe")
    if not isinstance(plan, LevelPlan):
        raise ValueError("prepare_detection_features needs a LevelPlan")
    if not plan.indices:
        raise ValueError("level plan must select at least one stage")
    source_layers = tuple(getattr(source, "layers", (getattr(source, "layer", None),)))
    if source_layers != tuple(recipe.layers):
        raise ValueError(
            f"source layers {source_layers} do not match fusion recipe {recipe.layers}"
        )
    if augmentation not in {"none", "conservative"}:
        raise ValueError("augmentation must be 'none' or 'conservative'")
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers must be a non-negative integer")
    if augmentation != "none":
        if not bool(getattr(source, "online", False)):
            raise ValueError("augmented feature preparation requires an online source")
        if augmentation_seed is None or isinstance(augmentation_seed, bool) or not isinstance(augmentation_seed, int):
            raise ValueError("augmented feature preparation requires an integer seed")
        if not callable(getattr(source, "prepare_detection_views", None)):
            raise ValueError(
                "augmented detection features require source detection-order views"
            )
    if fusion is None:
        fusion = SpatialFusion(recipe, executed_prefix=plan.executed_prefix)
    elif fusion.recipe != recipe:
        raise ValueError("fusion recipe disagrees with the requested recipe")
    if fusion.executed_prefix < plan.executed_prefix:
        raise ValueError("fusion executed prefix is shorter than the level plan")
    row_list = tuple(rows)
    prepared_grids: list[Any] = []
    if bool(getattr(source, "online", False)) and (
        requires_grad or augmentation != "none"
    ):
        requests = []
        for row in row_list:
            seed = None
            if augmentation != "none":
                material = (
                    f"{int(augmentation_seed)}:{row.image_key}:"
                    f"{getattr(row, 'image_sha256', '')}"
                ).encode("utf-8")
                seed = int.from_bytes(
                    hashlib.sha256(material).digest()[:8], "big"
                ) & 0x7FFFFFFF
            requests.append(SpatialViewRequest(
                row=row, augmentation=augmentation, augmentation_seed=seed,
            ))
        if augmentation == "none":
            views = list(source.prepare_views(requests, num_workers=num_workers))
        else:
            views = list(
                source.prepare_detection_views(requests, num_workers=num_workers)
            )
        if len(views) != len(row_list):
            raise ValueError("spatial source must yield exactly one view per row")
        for view in views:
            grids = list(source.encode_views(
                [view], feature_source="block-grid",
                requires_grad=bool(requires_grad),
            ))
            if len(grids) != 1:
                raise ValueError("spatial source must yield exactly one grid per row")
            prepared_grids.append(grids[0])
    else:
        grids = list(source.iter_grids(
            row_list, feature_source="block-grid",
            batch_size=1, num_workers=num_workers,
        ))
        if len(grids) != len(row_list):
            raise ValueError("spatial source must yield exactly one grid per row")
        prepared_grids = grids
    output: list[tuple[SpatialLevel, ...]] = []
    for row, grid in zip(row_list, prepared_grids):
        layer_tensors = (
            tuple(grid.layer_descriptors)
            if grid.layer_descriptors is not None
            else (grid.descriptors,)
        )
        if len(layer_tensors) != len(recipe.layers):
            raise ValueError(
                f"spatial grid has {len(layer_tensors)} layer(s), recipe needs "
                f"{len(recipe.layers)}"
            )
        batch = [tensor.unsqueeze(0) for tensor in layer_tensors]
        selected_stages = fusion.forward_levels(batch, stage_indices=plan.indices)
        base_height, base_width = int(layer_tensors[0].shape[-2]), int(layer_tensors[0].shape[-1])
        base_valid = _grid_valid(grid, base_height, base_width)
        base_coverage = grid.coverage
        levels: list[SpatialLevel] = []
        for position, (stage_index, stage_tensor) in enumerate(
            zip(plan.indices, selected_stages)
        ):
            tensor = stage_tensor.squeeze(0)
            height, width = int(tensor.shape[-2]), int(tensor.shape[-1])
            coverage = _resize_coverage(base_coverage, height, width)
            valid = _resize_valid(base_valid, height, width)
            centres, extents = _uniform_geometry(
                grid.trace,
                height,
                width,
                device=tensor.device,
                dtype=tensor.dtype,
            )
            level = SpatialLevel(
                stage_index=int(stage_index),
                source="spatial-fusion",
                role=f"stage-{stage_index}",
                tensor=tensor,
                coverage=coverage.to(device=tensor.device, dtype=tensor.dtype),
                conservative_valid=valid.to(device=tensor.device),
                centres_xy=centres,
                bin_extents_xyxy=extents,
                trace=grid.trace,
            )
            target = plan.output_grids[position]
            if tuple(target) != (height, width):
                level = pool_detection_level(level, tuple(target))
            levels.append(level)
        output.append(tuple(levels))
    return tuple(output)
