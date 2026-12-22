"""Reusable spatial feature fusion recipes and tensor modules.

This module owns recipe validation and deterministic stage geometry for the
three spatial fusion candidates. It does not import segmentation labels,
losses, trainers, storage writers or CLI modules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .features import block_indices

__all__ = [
    "SPATIAL_FUSION_KINDS",
    "SPATIAL_FUSION_AGGREGATIONS",
    "SPATIAL_FUSION_WIDTH",
    "SPATIAL_FUSION_SCALE_POLICY",
    "SpatialFusionRecipe",
    "SpatialFusion",
    "fusion_output_channels",
    "fusion_state_shapes",
    "fusion_stage_grids",
    "validate_fusion_fitted_state",
    "resolve_spatial_fusion",
]

SPATIAL_FUSION_KINDS = ("single-stage", "same-grid", "multi-scale")
SPATIAL_FUSION_AGGREGATIONS = ("per-layer", "mean", "concat", "weighted-sum")
SPATIAL_FUSION_WIDTH = 64
SPATIAL_FUSION_SCALE_POLICY = "bounded-log-4-to-half"

_RECIPE_FIELDS = frozenset(
    {
        "kind",
        "aggregation",
        "layers",
        "source_widths",
        "execution_order",
        "width",
        "scale_policy",
    }
)


def _exact_int(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be an integer, got {value!r}")
    return int(value)


def _sequence_tuple(value: object, what: str) -> tuple:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{what} must be a list or tuple, got {type(value).__name__}")
    return tuple(value)


@dataclass(frozen=True)
class SpatialFusionRecipe:
    """One resolved spatial fusion recipe, independent of fitted weights."""

    kind: str
    aggregation: str
    layers: tuple[str, ...]
    source_widths: tuple[int, ...]
    execution_order: tuple[int, ...]
    width: int | None
    scale_policy: str | None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "layers", _sequence_tuple(self.layers, "fusion layers")
        )
        object.__setattr__(
            self,
            "source_widths",
            _sequence_tuple(self.source_widths, "fusion source_widths"),
        )
        object.__setattr__(
            self,
            "execution_order",
            _sequence_tuple(self.execution_order, "fusion execution_order"),
        )
        if not isinstance(self.kind, str) or self.kind not in SPATIAL_FUSION_KINDS:
            raise ValueError(
                f"fusion kind must be one of {SPATIAL_FUSION_KINDS}, got {self.kind!r}"
            )
        if not self.layers:
            raise ValueError("fusion layers must be a non-empty sequence")
        for path in self.layers:
            if not isinstance(path, str) or not path:
                raise ValueError(f"fusion layer path must be non-empty text, got {path!r}")
        indices = block_indices(self.layers)
        count = len(self.layers)
        if len(self.source_widths) != count:
            raise ValueError("fusion source_widths must align with layers")
        for value in self.source_widths:
            width = _exact_int(value, "fusion source width")
            if width <= 0:
                raise ValueError(f"fusion source widths must be positive, got {value!r}")
        if len(set(self.source_widths)) != 1:
            raise ValueError("spatial fusion requires equal source widths")
        if (
            not isinstance(self.aggregation, str)
            or self.aggregation not in SPATIAL_FUSION_AGGREGATIONS
        ):
            raise ValueError(
                f"fusion aggregation must be one of {SPATIAL_FUSION_AGGREGATIONS}, "
                f"got {self.aggregation!r}"
            )
        if self.kind == "single-stage":
            if count == 1:
                if self.aggregation != "per-layer":
                    raise ValueError(
                        "single-stage fusion with one source only supports "
                        "per-layer aggregation"
                    )
            elif self.aggregation not in ("mean", "concat", "weighted-sum"):
                raise ValueError(
                    "single-stage fusion with multiple sources cannot use "
                    "per-layer aggregation"
                )
            if self.width is not None:
                raise ValueError("single-stage fusion records no width")
            if self.scale_policy is not None:
                raise ValueError("single-stage fusion records no scale policy")
            if self.execution_order:
                raise ValueError("single-stage fusion records no execution order")
            return
        if count < 2:
            raise ValueError(
                f"{self.kind} fusion requires at least two sources"
            )
        if self.aggregation != "per-layer":
            raise ValueError(
                f"{self.kind} fusion requires per-layer aggregation"
            )
        if isinstance(self.width, bool) or not isinstance(self.width, int) or self.width <= 0:
            raise ValueError(
                f"{self.kind} fusion width must be a positive integer, got {self.width!r}"
            )
        expected_order = tuple(
            sorted(range(count), key=lambda index: indices[index], reverse=True)
        )
        if len(self.execution_order) != count:
            raise ValueError("fusion execution_order must list every source once")
        seen: set[int] = set()
        for value in self.execution_order:
            index = _exact_int(value, "fusion execution_order entry")
            if index in seen or not 0 <= index < count:
                raise ValueError(
                    "fusion execution_order must list every source index once"
                )
            seen.add(index)
        if self.execution_order != expected_order:
            raise ValueError(
                "fusion execution_order must order sources deepest to shallowest"
            )
        expected_policy = (
            SPATIAL_FUSION_SCALE_POLICY if self.kind == "multi-scale" else None
        )
        if self.scale_policy != expected_policy:
            raise ValueError(
                f"{self.kind} fusion scale_policy must be {expected_policy!r}"
            )

    def to_json(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "aggregation": self.aggregation,
            "layers": list(self.layers),
            "source_widths": [int(value) for value in self.source_widths],
            "execution_order": [int(value) for value in self.execution_order],
            "width": self.width,
            "scale_policy": self.scale_policy,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> "SpatialFusionRecipe":
        if not isinstance(payload, Mapping):
            raise ValueError("fusion recipe must be a mapping")
        keys = set(payload)
        if keys != _RECIPE_FIELDS:
            missing = sorted(_RECIPE_FIELDS - keys)
            unknown = sorted(keys - _RECIPE_FIELDS)
            raise ValueError(
                "fusion recipe fields do not match the current format"
                + (f"; missing {missing}" if missing else "")
                + (f"; unknown {unknown}" if unknown else "")
            )
        layers = payload["layers"]
        if isinstance(layers, (list, tuple)):
            layers = tuple(layers)
        widths = payload["source_widths"]
        if isinstance(widths, (list, tuple)):
            widths = tuple(widths)
        order = payload["execution_order"]
        if isinstance(order, (list, tuple)):
            order = tuple(order)
        return cls(
            kind=payload["kind"],
            aggregation=payload["aggregation"],
            layers=layers,
            source_widths=widths,
            execution_order=order,
            width=payload["width"],
            scale_policy=payload["scale_policy"],
        )


def resolve_spatial_fusion(
    layers: tuple[str, ...],
    source_widths: tuple[int, ...],
    *,
    kind: str,
    aggregation: str | None,
    width: int = SPATIAL_FUSION_WIDTH,
) -> SpatialFusionRecipe:
    """Resolve one strict spatial fusion recipe from validated request fields."""
    if not isinstance(kind, str) or kind not in SPATIAL_FUSION_KINDS:
        raise ValueError(
            f"fusion kind must be one of {SPATIAL_FUSION_KINDS}, got {kind!r}"
        )
    if not isinstance(layers, (tuple, list)):
        raise ValueError("fusion layers must be a list or tuple")
    if not isinstance(source_widths, (tuple, list)):
        raise ValueError("fusion source_widths must be a list or tuple")
    layers = tuple(layers)
    if not layers:
        raise ValueError("fusion layers must be a non-empty sequence")
    if aggregation is not None and not isinstance(aggregation, str):
        raise ValueError("fusion aggregation must be text or omitted")
    count = len(layers)
    if kind == "single-stage":
        if count == 1:
            if aggregation not in (None, "per-layer"):
                raise ValueError(
                    "single-stage fusion with one source only supports "
                    "per-layer aggregation"
                )
            resolved_aggregation = "per-layer"
        else:
            resolved_aggregation = "concat" if aggregation is None else aggregation
            if resolved_aggregation not in ("mean", "concat", "weighted-sum"):
                raise ValueError(
                    "single-stage fusion with multiple sources accepts mean, "
                    "concat or weighted-sum aggregation"
                )
        return SpatialFusionRecipe(
            kind=kind,
            aggregation=resolved_aggregation,
            layers=layers,
            source_widths=tuple(source_widths),
            execution_order=(),
            width=None,
            scale_policy=None,
        )
    if count < 2:
        raise ValueError(f"{kind} fusion requires at least two sources")
    if aggregation not in (None, "per-layer"):
        raise ValueError(f"{kind} fusion requires per-layer aggregation")
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError(f"{kind} fusion width must be a positive integer, got {width!r}")
    indices = block_indices(layers)
    order = tuple(
        sorted(range(count), key=lambda index: indices[index], reverse=True)
    )
    return SpatialFusionRecipe(
        kind=kind,
        aggregation="per-layer",
        layers=layers,
        source_widths=tuple(source_widths),
        execution_order=order,
        width=int(width),
        scale_policy=(
            SPATIAL_FUSION_SCALE_POLICY if kind == "multi-scale" else None
        ),
    )


def fusion_output_channels(recipe: SpatialFusionRecipe) -> int:
    """Width of the fused NCHW activation for one recipe."""
    if not isinstance(recipe, SpatialFusionRecipe):
        raise ValueError("fusion_output_channels needs a SpatialFusionRecipe")
    if recipe.kind == "single-stage":
        if recipe.aggregation == "concat":
            return sum(int(value) for value in recipe.source_widths)
        return int(recipe.source_widths[0])
    return int(recipe.width)


def fusion_stage_grids(
    recipe: SpatialFusionRecipe, grid_hw: tuple[int, int]
) -> tuple[tuple[int, int], ...]:
    """Resolve per-stage grids in recipe execution order for an input grid."""
    if not isinstance(recipe, SpatialFusionRecipe):
        raise ValueError("fusion_stage_grids needs a SpatialFusionRecipe")
    if (
        not isinstance(grid_hw, (tuple, list))
        or len(grid_hw) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in grid_hw
        )
    ):
        raise ValueError(f"grid_hw must be two positive integers, got {grid_hw!r}")
    height, width = int(grid_hw[0]), int(grid_hw[1])
    if recipe.kind == "single-stage":
        return ()
    if recipe.kind == "same-grid":
        return tuple((height, width) for _ in recipe.layers)
    count = len(recipe.layers)
    indices = block_indices(recipe.layers)
    ascending = sorted(range(count), key=lambda index: indices[index])
    rank = {source: position for position, source in enumerate(ascending)}
    grids: dict[int, tuple[int, int]] = {}
    for source in range(count):
        position = rank[source]
        scale = 4.0 * 2.0 ** (-3.0 * position / (count - 1))
        grids[source] = (
            max(1, math.floor(height * scale + 0.5)),
            max(1, math.floor(width * scale + 0.5)),
        )
    return tuple(grids[source] for source in recipe.execution_order)


def _validated_prefix(recipe: SpatialFusionRecipe, executed_prefix: int | None) -> int:
    if recipe.kind == "single-stage":
        total = 1
    else:
        total = len(recipe.layers)
    if executed_prefix is None:
        return total
    if isinstance(executed_prefix, bool) or not isinstance(executed_prefix, int):
        raise ValueError("executed_prefix must be an integer")
    if not 1 <= executed_prefix <= total:
        raise ValueError(
            f"executed_prefix must be in 1..{total}, got {executed_prefix!r}"
        )
    return executed_prefix


def fusion_state_shapes(
    recipe: SpatialFusionRecipe, *, executed_prefix: int | None = None
) -> dict[str, tuple[int, ...]]:
    """Canonical fitted tensor names and shapes for one recipe."""
    if not isinstance(recipe, SpatialFusionRecipe):
        raise ValueError("fusion_state_shapes needs a SpatialFusionRecipe")
    prefix = _validated_prefix(recipe, executed_prefix)
    if recipe.kind == "single-stage":
        if recipe.aggregation == "weighted-sum":
            return {"layer_weight_logits": (len(recipe.layers),)}
        return {}
    width = int(recipe.width)
    shapes: dict[str, tuple[int, ...]] = {}
    reachable_sources = set(recipe.execution_order[:prefix])
    for index, input_width in enumerate(recipe.source_widths):
        if index not in reachable_sources:
            continue
        shapes[f"projections.{index}.weight"] = (
            width,
            int(input_width),
            1,
            1,
        )
        shapes[f"projections.{index}.bias"] = (width,)
    for stage in range(max(0, prefix - 1)):
        for conv in ("conv1", "conv2"):
            shapes[f"refinements.{stage}.{conv}.weight"] = (
                width,
                width,
                3,
                3,
            )
            shapes[f"refinements.{stage}.{conv}.bias"] = (width,)
    return shapes


def validate_fusion_fitted_state(
    recipe: SpatialFusionRecipe,
    state: Mapping[str, torch.Tensor],
    *,
    executed_prefix: int | None = None,
) -> dict[str, torch.Tensor]:
    """Validate exact fitted-state keys, shapes, dtype and finiteness."""
    if not isinstance(state, Mapping):
        raise ValueError("fusion fitted state must be a mapping")
    expected = fusion_state_shapes(recipe, executed_prefix=executed_prefix)
    keys = set(state)
    if keys != set(expected):
        missing = sorted(set(expected) - keys)
        extra = sorted(keys - set(expected))
        raise ValueError(
            "fusion fitted state keys do not match the current recipe"
            + (f" (missing {missing})" if missing else "")
            + (f" (extra {extra})" if extra else "")
        )
    normalized: dict[str, torch.Tensor] = {}
    for name in sorted(expected):
        shape = expected[name]
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"fusion tensor {name!r} must be a Tensor")
        if tensor.dtype != torch.float32:
            raise ValueError(
                f"fusion tensor {name!r} must be float32, got {tensor.dtype}"
            )
        if tuple(tensor.shape) != tuple(shape):
            raise ValueError(
                f"fusion tensor {name!r} has shape {tuple(tensor.shape)}, "
                f"expected {tuple(shape)}"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"fusion tensor {name!r} must be finite")
        normalized[name] = tensor
    return normalized


class _Refinement(nn.Module):
    """Residual 3x3 local refinement stage."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.conv2(F.gelu(self.conv1(values)))


class SpatialFusion(nn.Module):
    """Task-independent A/B/C spatial fusion over batched NCHW sources.

    The module owns only fitted fusion parameters. Input normalization and
    preprocessing belong to the caller; geometry/support metadata stay outside
    the activation tensors.
    """

    def __init__(
        self,
        recipe: SpatialFusionRecipe,
        fitted_state: Mapping[str, torch.Tensor] | None = None,
        *,
        executed_prefix: int | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(recipe, SpatialFusionRecipe):
            raise ValueError("SpatialFusion needs a SpatialFusionRecipe")
        self.recipe = recipe
        self.executed_prefix = _validated_prefix(recipe, executed_prefix)
        state = None
        if fitted_state is not None:
            state = validate_fusion_fitted_state(
                recipe, fitted_state, executed_prefix=executed_prefix
            )

        if recipe.kind == "single-stage":
            if recipe.aggregation == "weighted-sum":
                if state is None:
                    initial = torch.zeros(len(recipe.layers), dtype=torch.float32)
                else:
                    initial = state["layer_weight_logits"].detach().cpu().clone()
                self.layer_weight_logits = nn.Parameter(initial)
            return

        width = int(recipe.width)
        input_widths = [int(value) for value in recipe.source_widths]
        reachable_sources = set(recipe.execution_order[: self.executed_prefix])
        self.projections = nn.ModuleList(
            [
                nn.Conv2d(input_width, width, 1)
                if index in reachable_sources
                else nn.Identity()
                for index, input_width in enumerate(input_widths)
            ]
        )
        reachable_refinements = max(0, self.executed_prefix - 1)
        self.refinements = nn.ModuleList(
            [
                _Refinement(width) if stage < reachable_refinements else nn.Identity()
                for stage in range(len(recipe.layers) - 1)
            ]
        )
        if state is not None:
            parameters = dict(self.named_parameters())
            with torch.no_grad():
                for name, value in state.items():
                    parameters[name].copy_(value.detach().to("cpu"))

    @property
    def output_channels(self) -> int:
        return fusion_output_channels(self.recipe)

    def output_grid(self, grid_hw: tuple[int, int]) -> tuple[int, int]:
        if (
            not isinstance(grid_hw, (tuple, list))
            or len(grid_hw) != 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                for value in grid_hw
            )
        ):
            raise ValueError(
                f"grid_hw must be two positive integers, got {grid_hw!r}"
            )
        grid = (int(grid_hw[0]), int(grid_hw[1]))
        if self.recipe.kind != "multi-scale":
            return grid
        return fusion_stage_grids(self.recipe, grid)[-1]

    def _validated_inputs(
        self, features: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, ...]:
        if isinstance(features, torch.Tensor) or not isinstance(
            features, (tuple, list)
        ):
            raise ValueError("fusion inputs must be an ordered tuple or list of tensors")
        tensors = tuple(features)
        if len(tensors) != len(self.recipe.layers):
            raise ValueError(
                f"fusion expects {len(self.recipe.layers)} source tensor(s), got "
                f"{len(tensors)}"
            )
        reference: torch.Tensor | None = None
        for index, (tensor, expected_width) in enumerate(
            zip(tensors, self.recipe.source_widths)
        ):
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(
                    f"fusion source {index} must be a Tensor, got "
                    f"{type(tensor).__name__}"
                )
            if tensor.ndim != 4:
                raise ValueError(
                    f"fusion source {index} must be batched NCHW, got "
                    f"shape {tuple(tensor.shape)}"
                )
            if int(tensor.shape[0]) < 1 or min(tensor.shape[-2:]) < 1:
                raise ValueError("fusion sources must have positive batch and grid")
            if int(tensor.shape[1]) != int(expected_width):
                raise ValueError(
                    f"fusion source {index} width {int(tensor.shape[1])} does not "
                    f"match the recipe width {int(expected_width)}"
                )
            if reference is None:
                reference = tensor
            else:
                if tuple(tensor.shape[0:1]) + tuple(tensor.shape[-2:]) != (
                    tuple(reference.shape[0:1]) + tuple(reference.shape[-2:])
                ):
                    raise ValueError(
                        "fusion sources must share batch size and original grid"
                    )
                if tensor.dtype != reference.dtype or tensor.device != reference.device:
                    raise ValueError(
                        "fusion sources must share dtype and device"
                    )
        return tensors

    def _single_stage(self, tensors: tuple[torch.Tensor, ...]) -> torch.Tensor:
        recipe = self.recipe
        if recipe.aggregation == "per-layer":
            return tensors[0]
        if recipe.aggregation == "mean":
            return torch.stack(tensors, dim=0).mean(dim=0)
        if recipe.aggregation == "concat":
            return torch.cat(tensors, dim=1)
        reference = tensors[0]
        weights = torch.softmax(
            self.layer_weight_logits.to(
                device=reference.device, dtype=reference.dtype
            ),
            dim=0,
        ).view(-1, 1, 1, 1, 1)
        return (torch.stack(tensors, dim=0) * weights).sum(dim=0)

    def _stages(
        self, tensors: tuple[torch.Tensor, ...], upto: int
    ) -> list[torch.Tensor]:
        recipe = self.recipe
        order = recipe.execution_order
        if not 1 <= upto <= len(order):
            raise ValueError(f"stage execution count {upto} is out of range")
        if recipe.kind == "same-grid":
            first = order[0]
            current = self.projections[first](tensors[first])
            stages = [current]
            for stage in range(1, upto):
                source = order[stage]
                current = current + self.projections[source](tensors[source])
                current = self.refinements[stage - 1](current)
                stages.append(current)
            return stages
        grid_hw = (int(tensors[0].shape[-2]), int(tensors[0].shape[-1]))
        stage_grids = fusion_stage_grids(recipe, grid_hw)
        first = order[0]
        current = F.interpolate(
            self.projections[first](tensors[first]),
            size=stage_grids[0],
            mode="bilinear",
            align_corners=False,
        )
        stages = [current]
        for stage in range(1, upto):
            source = order[stage]
            target = stage_grids[stage]
            current = F.interpolate(
                current,
                size=target,
                mode="bilinear",
                align_corners=False,
            )
            projected = F.interpolate(
                self.projections[source](tensors[source]),
                size=target,
                mode="bilinear",
                align_corners=False,
            )
            current = current + projected
            current = self.refinements[stage - 1](current)
            stages.append(current)
        return stages

    def forward_levels(
        self, features: Sequence[torch.Tensor], *, stage_indices: tuple[int, ...]
    ) -> tuple[torch.Tensor, ...]:
        tensors = self._validated_inputs(features)
        if not isinstance(stage_indices, (tuple, list)) or not all(
            isinstance(value, int) and not isinstance(value, bool) for value in stage_indices
        ):
            raise ValueError("stage_indices must be a sequence of integers")
        stages = tuple(stage_indices)
        if len(set(stages)) != len(stages) or any(value < 0 for value in stages):
            raise ValueError("stage_indices must be unique and non-negative")
        if not stages:
            return ()
        total = 1 if self.recipe.kind == "single-stage" else len(self.recipe.execution_order)
        if any(value >= self.executed_prefix for value in stages):
            raise ValueError(
                f"stage index {max(stages)} is outside executed prefix {self.executed_prefix}"
            )
        if any(value >= total for value in stages):
            raise ValueError("stage index is out of range")
        if self.recipe.kind == "single-stage":
            output = self._single_stage(tensors)
            return tuple(output for _ in stages)
        outputs = self._stages(tensors, max(stages) + 1)
        return tuple(outputs[index] for index in stages)

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        tensors = self._validated_inputs(features)
        recipe = self.recipe
        if recipe.kind == "single-stage":
            return self._single_stage(tensors)
        if self.executed_prefix < len(recipe.execution_order):
            raise ValueError(
                "forward is invalid for an incomplete executed prefix; use forward_levels"
            )
        return self._stages(tensors, len(recipe.execution_order))[-1]

    def canonical_parameter_names(self) -> tuple[str, ...]:
        return tuple(sorted(name for name, _ in self.named_parameters()))

    def canonical_named_parameters(self) -> tuple[tuple[str, nn.Parameter], ...]:
        parameters = dict(self.named_parameters())
        return tuple((name, parameters[name]) for name in sorted(parameters))

    def fitted_state(self) -> dict[str, torch.Tensor]:
        state = {
            name: parameter.detach().cpu().clone()
            for name, parameter in self.named_parameters()
        }
        return {name: state[name] for name in sorted(state)}
