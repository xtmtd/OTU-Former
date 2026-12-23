"""Detection spatial levels, deterministic budget planning and pooling."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

import torch

from ...data.provenance import canonical_digest
from ...vision.geometry import GeometryTrace
from ...vision.spatial_fusion import SpatialFusionRecipe, fusion_stage_grids

__all__ = [
    "LevelPlan",
    "SpatialLevel",
    "plan_detection_levels",
    "pool_detection_level",
]


def _positive_pair(value: object, what: str) -> tuple[int, int]:
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in value
        )
    ):
        raise ValueError(f"{what} must be two positive integers")
    return int(value[0]), int(value[1])


@dataclass(frozen=True)
class SpatialLevel:
    stage_index: int
    source: str
    role: str
    tensor: torch.Tensor
    coverage: torch.Tensor
    conservative_valid: torch.Tensor
    centres_xy: torch.Tensor
    bin_extents_xyxy: torch.Tensor
    trace: GeometryTrace
    pooled: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.stage_index, bool) or not isinstance(self.stage_index, int) or self.stage_index < 0:
            raise ValueError("stage_index must be a non-negative integer")
        tensor = self.tensor
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
            raise ValueError("SpatialLevel tensor must have shape (C, H, W)")
        channels, height, width = (int(value) for value in tensor.shape)
        if channels <= 0 or height <= 0 or width <= 0:
            raise ValueError("SpatialLevel tensor axes must be positive")
        if tuple(self.coverage.shape) != (height, width):
            raise ValueError("SpatialLevel coverage must align with the grid")
        if tuple(self.conservative_valid.shape) != (height, width):
            raise ValueError("SpatialLevel conservative_valid must align with the grid")
        if tuple(self.centres_xy.shape) != (height, width, 2):
            raise ValueError("SpatialLevel centres_xy must have shape (H, W, 2)")
        if tuple(self.bin_extents_xyxy.shape) != (height, width, 4):
            raise ValueError("SpatialLevel bin_extents_xyxy must have shape (H, W, 4)")
        if int(self.trace.view_wh[0]) <= 0 or int(self.trace.view_wh[1]) <= 0:
            raise ValueError("SpatialLevel trace needs positive view dimensions")
        if not isinstance(self.pooled, bool):
            raise ValueError("SpatialLevel pooled provenance must be a bool")


@dataclass(frozen=True)
class LevelPlan:
    indices: tuple[int, ...]
    output_grids: tuple[tuple[int, int], ...]
    executed_prefix: int
    identity: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        indices = tuple(self.indices)
        grids = tuple(tuple(int(v) for v in grid) for grid in self.output_grids)
        if not indices or len(indices) != len(grids):
            raise ValueError("level plan indices and output grids must align")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in indices):
            raise ValueError("level plan indices must be non-negative integers")
        if len(set(indices)) != len(indices):
            raise ValueError("level plan indices must be unique")
        if isinstance(self.executed_prefix, bool) or not isinstance(self.executed_prefix, int) or self.executed_prefix < 1:
            raise ValueError("executed_prefix must be a positive integer")
        if max(indices) >= self.executed_prefix:
            raise ValueError("level plan index exceeds its executed prefix")
        for grid in grids:
            if len(grid) != 2 or any(value <= 0 for value in grid):
                raise ValueError("level plan output grids must be positive pairs")
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "output_grids", grids)


def _budget_grids(
    base_grids: tuple[tuple[int, int], ...], token_budget: int
) -> tuple[tuple[int, int], ...]:
    count = len(base_grids)
    if token_budget < count:
        raise ValueError(
            f"detection token budget {token_budget} is smaller than the {count} "
            "available levels; every level needs at least one position"
        )
    grids = [list(grid) for grid in base_grids]
    while sum(h * w for h, w in grids) > token_budget:
        reducible = [
            (h * w, -index, index, h, w)
            for index, (h, w) in enumerate(grids)
            if h > 1 or w > 1
        ]
        if not reducible:
            raise ValueError("token budget is infeasible for the available levels")
        _, _, index, height, width = max(reducible)
        source_height, source_width = base_grids[index]
        source_aspect = float(source_height) / float(source_width)
        candidates: list[tuple[float, int, int]] = []
        if height > 1:
            candidates.append(
                (abs(math.log(((height - 1) / width) / source_aspect)), 0, height - 1)
            )
        if width > 1:
            candidates.append(
                (abs(math.log((height / (width - 1)) / source_aspect)), 1, width - 1)
            )
        _, _, reduced = min(candidates)
        if height > 1 and width > 1:
            if min(candidates)[1] == 0:
                grids[index] = [height - 1, width]
            else:
                grids[index] = [height, width - 1]
        elif height > 1:
            grids[index] = [height - 1, width]
        else:
            grids[index] = [height, width - 1]
    return tuple((int(h), int(w)) for h, w in grids)


def plan_detection_levels(
    recipe: SpatialFusionRecipe,
    grid_hw: tuple[int, int],
    *,
    policy: str,
    indices: tuple[int, ...] | None = None,
    token_budget: int | None = None,
) -> LevelPlan:
    """Plan level indices and deterministic output grids for one source grid."""
    if not isinstance(recipe, SpatialFusionRecipe):
        raise ValueError("plan_detection_levels needs a SpatialFusionRecipe")
    base_grid = _positive_pair(grid_hw, "grid_hw")
    if policy not in ("all", "selected", "budget"):
        raise ValueError(f"unknown detection level policy {policy!r}")
    if policy != "budget" and token_budget is not None:
        raise ValueError("token_budget is active only for the budget policy")
    if recipe.kind == "single-stage":
        base_grids: tuple[tuple[int, int], ...] = (base_grid,)
    else:
        base_grids = tuple(fusion_stage_grids(recipe, base_grid))
    count = len(base_grids)
    if policy == "budget":
        if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget <= 0:
            raise ValueError("token_budget must be a positive integer")
        output_grids = _budget_grids(base_grids, token_budget)
        resolved_indices = tuple(range(count))
        prefix = count
    elif policy == "all":
        resolved_indices = tuple(range(count))
        output_grids = base_grids
        prefix = count
    else:
        if indices is None:
            max_height = 2 * base_grid[0]
            max_width = 2 * base_grid[1]
            resolved_indices = tuple(
                index
                for index, (height, width) in enumerate(base_grids)
                if height <= max_height and width <= max_width
            )
            if not resolved_indices:
                resolved_indices = (count - 1,)
        else:
            if not isinstance(indices, (tuple, list)):
                raise ValueError("indices must be a sequence of integers")
            resolved_indices = tuple(indices)
            if not resolved_indices or any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in resolved_indices
            ):
                raise ValueError("selected indices must be non-empty integers")
            if len(set(resolved_indices)) != len(resolved_indices):
                raise ValueError("selected level indices must be unique")
            if any(value < 0 or value >= count for value in resolved_indices):
                raise ValueError("selected level index is out of range")
        output_grids = tuple(base_grids[index] for index in resolved_indices)
        prefix = max(resolved_indices) + 1
    identity = {
        "policy": policy,
        "recipe_sha256": canonical_digest(recipe.to_json()),
        "source_grid_hw": list(base_grid),
        "source_stage_grids": [list(grid) for grid in base_grids],
        "indices": list(resolved_indices),
        "output_grids": [list(grid) for grid in output_grids],
        "executed_prefix": prefix,
        "token_budget": token_budget,
        "allocator": "largest-position-aspect-v1" if policy == "budget" else None,
    }
    identity["digest"] = canonical_digest(identity)
    return LevelPlan(
        indices=tuple(int(index) for index in resolved_indices),
        output_grids=tuple(output_grids),
        executed_prefix=int(prefix),
        identity=identity,
    )


def pool_detection_level(level: SpatialLevel, output_hw: tuple[int, int]) -> SpatialLevel:
    """Support-weighted adaptive pooling with actual bin centres/extents."""
    if not isinstance(level, SpatialLevel):
        raise ValueError("pool_detection_level needs a SpatialLevel")
    out_h, out_w = _positive_pair(output_hw, "output_hw")
    tensor = level.tensor
    height, width = int(tensor.shape[1]), int(tensor.shape[2])
    if out_h == height and out_w == width:
        return level
    if out_h > height or out_w > width:
        raise ValueError("adaptive pooling cannot enlarge a spatial level")
    coverage = level.coverage.to(device=tensor.device, dtype=tensor.dtype)
    valid = level.conservative_valid.to(device=tensor.device, dtype=torch.bool)
    pooled_rows: list[list[torch.Tensor]] = []
    cov_rows: list[list[torch.Tensor]] = []
    valid_rows: list[list[torch.Tensor]] = []
    centres_rows: list[list[torch.Tensor]] = []
    extent_rows: list[list[torch.Tensor]] = []
    for out_y in range(out_h):
        start_y = math.floor(out_y * height / out_h)
        end_y = math.ceil((out_y + 1) * height / out_h)
        pooled_col: list[torch.Tensor] = []
        cov_col: list[torch.Tensor] = []
        valid_col: list[torch.Tensor] = []
        centre_col: list[torch.Tensor] = []
        extent_col: list[torch.Tensor] = []
        for out_x in range(out_w):
            start_x = math.floor(out_x * width / out_w)
            end_x = math.ceil((out_x + 1) * width / out_w)
            area = float((end_y - start_y) * (end_x - start_x))
            cov_bin = coverage[start_y:end_y, start_x:end_x]
            cov_sum = cov_bin.sum()
            if float(cov_sum) > 0.0:
                weighted = (
                    tensor[:, start_y:end_y, start_x:end_x] * cov_bin.unsqueeze(0)
                ).sum(dim=(1, 2))
                pooled = weighted / cov_sum
                total_cov = cov_sum / area
                is_valid = bool(valid[start_y:end_y, start_x:end_x].all())
            else:
                pooled = tensor.new_zeros(tensor.shape[0])
                total_cov = cov_sum / area
                is_valid = False
            extents = level.bin_extents_xyxy[start_y:end_y, start_x:end_x]
            x1 = extents[..., 0].min()
            y1 = extents[..., 1].min()
            x2 = extents[..., 2].max()
            y2 = extents[..., 3].max()
            pooled_col.append(pooled)
            cov_col.append(total_cov)
            valid_col.append(torch.as_tensor(is_valid, device=tensor.device, dtype=torch.bool))
            centre_col.append(torch.stack(((x1 + x2) / 2.0, (y1 + y2) / 2.0)))
            extent_col.append(torch.stack((x1, y1, x2, y2)))
        pooled_rows.append(torch.stack(pooled_col, dim=1))
        cov_rows.append(torch.stack(cov_col, dim=0))
        valid_rows.append(torch.stack(valid_col, dim=0))
        centres_rows.append(torch.stack(centre_col, dim=0))
        extent_rows.append(torch.stack(extent_col, dim=0))
    return SpatialLevel(
        stage_index=level.stage_index,
        source=level.source,
        role=level.role,
        tensor=torch.stack(pooled_rows, dim=1),
        coverage=torch.stack(cov_rows, dim=0).to(dtype=level.coverage.dtype),
        conservative_valid=torch.stack(valid_rows, dim=0),
        centres_xy=torch.stack(centres_rows, dim=0).to(dtype=level.centres_xy.dtype),
        bin_extents_xyxy=torch.stack(extent_rows, dim=0).to(
            dtype=level.bin_extents_xyxy.dtype
        ),
        trace=level.trace,
        pooled=True,
    )
