"""Task-owned assembly of reusable spatial fusion and the pixel task head."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from ...vision.spatial_fusion import (
    SpatialFusion,
    SpatialFusionRecipe,
    fusion_output_channels,
)

__all__ = [
    "SegmentSpatialModel",
    "build_segment_model",
    "make_task_head",
]


def make_task_head(
    channels: int,
    class_count: int,
    device: torch.device,
    *,
    arch: str = "linear",
    upsample: int = 1,
    width: int = 64,
) -> torch.nn.Module:
    """Build the pixel head: a 1x1 probe or the sub-patch decoder."""
    if arch == "decoder":
        from .decoder import SegmentDecoder

        return SegmentDecoder(channels, class_count, upsample=upsample, width=width).to(device)
    if arch != "linear":
        raise ValueError(f"unknown head arch {arch!r}")
    head = torch.nn.Conv2d(channels, class_count, 1)
    torch.nn.init.zeros_(head.bias)
    torch.nn.init.xavier_uniform_(head.weight)
    return head.to(device)


class SegmentSpatialModel(nn.Module):
    """Fusion module plus task head with explicit original-grid geometry."""

    def __init__(
        self,
        fusion: SpatialFusion,
        task_head: nn.Module,
        *,
        arch: str,
        upsample: int,
    ) -> None:
        super().__init__()
        if not isinstance(fusion, SpatialFusion):
            raise ValueError("SegmentSpatialModel needs a SpatialFusion module")
        if not isinstance(task_head, nn.Module):
            raise ValueError("SegmentSpatialModel needs an nn.Module task head")
        if arch not in ("linear", "decoder"):
            raise ValueError(f"unknown head arch {arch!r}")
        if isinstance(upsample, bool) or not isinstance(upsample, int):
            raise ValueError("head upsample must be an integer")
        if arch == "linear" and upsample != 1:
            raise ValueError("a linear head cannot upsample; use arch=decoder")
        if arch == "decoder" and upsample not in (2, 4):
            raise ValueError("decoder upsample must be 2 or 4")
        self.fusion = fusion
        self.task_head = task_head
        self.arch = arch
        self.upsample = int(upsample)
        self.in_channels = int(fusion.output_channels)
        head_in = getattr(task_head, "in_channels", None)
        if head_in is not None and int(head_in) != self.in_channels:
            raise ValueError(
                f"task head input width {int(head_in)} does not match fusion "
                f"output width {self.in_channels}"
            )
        head_out = getattr(task_head, "out_channels", None)
        if head_out is None:
            raise ValueError("task head must expose out_channels")
        self.out_channels = int(head_out)

    def forward(
        self, descriptors: torch.Tensor | Sequence[torch.Tensor]
    ) -> torch.Tensor:
        if isinstance(descriptors, torch.Tensor):
            if len(self.fusion.recipe.layers) != 1:
                raise ValueError(
                    "a Tensor input is only valid for a single-source fusion "
                    "recipe; pass an ordered tuple of source tensors"
                )
            sources = (descriptors,)
        elif isinstance(descriptors, (tuple, list)):
            sources = tuple(descriptors)
        else:
            raise ValueError(
                "model input must be one CHW tensor or an ordered tuple of CHW tensors"
            )
        if len(sources) != len(self.fusion.recipe.layers):
            raise ValueError(
                f"model expects {len(self.fusion.recipe.layers)} source(s), got "
                f"{len(sources)}"
            )
        for index, source in enumerate(sources):
            if not isinstance(source, torch.Tensor) or source.ndim != 3:
                raise ValueError(
                    f"model source {index} must be an unbatched CHW tensor, got "
                    f"{tuple(source.shape) if isinstance(source, torch.Tensor) else type(source).__name__}"
                )
        reference_shape = tuple(int(value) for value in sources[0].shape[-2:])
        for source in sources[1:]:
            if tuple(int(value) for value in source.shape[-2:]) != reference_shape:
                raise ValueError("model sources must share the original patch grid")
        fused = self.fusion(
            tuple(source.unsqueeze(0) for source in sources)
        )[0]
        if self.arch == "linear":
            if (int(fused.shape[-2]), int(fused.shape[-1])) != reference_shape:
                fused = F.interpolate(
                    fused.unsqueeze(0),
                    size=reference_shape,
                    mode="bilinear",
                    align_corners=False,
                )[0]
            return self.task_head(fused)
        target_hw = (
            reference_shape[0] * self.upsample,
            reference_shape[1] * self.upsample,
        )
        return self.task_head(fused, target_hw=target_hw)


def build_segment_model(
    recipe: SpatialFusionRecipe,
    class_count: int,
    *,
    arch: str,
    upsample: int,
    device: torch.device,
) -> SegmentSpatialModel:
    """Construct the task head first, then fusion, preserving seed order."""
    if not isinstance(recipe, SpatialFusionRecipe):
        raise ValueError("build_segment_model needs a SpatialFusionRecipe")
    if isinstance(class_count, bool) or not isinstance(class_count, int) or class_count <= 0:
        raise ValueError("class_count must be a positive integer")
    if arch not in ("linear", "decoder"):
        raise ValueError(f"unknown head arch {arch!r}")
    if isinstance(upsample, bool) or not isinstance(upsample, int):
        raise ValueError("head upsample must be an integer")
    if arch == "linear" and upsample != 1:
        raise ValueError("a linear head cannot upsample; use arch=decoder")
    if arch == "decoder" and upsample not in (2, 4):
        raise ValueError("decoder upsample must be 2 or 4")
    device = torch.device(device)
    head = make_task_head(
        fusion_output_channels(recipe),
        int(class_count),
        device,
        arch=arch,
        upsample=int(upsample),
    )
    fusion = SpatialFusion(recipe).to(device)
    return SegmentSpatialModel(
        fusion, head, arch=arch, upsample=int(upsample)
    )
