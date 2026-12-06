"""Sub-patch decoder head: predicted logits at a finer grid than the token grid.

`1x1 (C -> width)` -> bilinear upsample by `upsample` -> two `3x3` + GELU ->
`1x1 (width -> classes)`. Width is fixed at 64 and recorded in the artifact.

The module is deliberately not a query-based mask transformer: the point of this
step is to test whether a finer output cell helps at all. It predicts logits for
`upsample` x `upsample` cells inside every token, so the reconstruction receives
`patch_hw = (patch / upsample)` and every published mask still has full source
resolution.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["DECODER_WIDTH", "SegmentDecoder", "decoder_patch_hw"]

#: Fixed decoder width; recorded in `head.pth` so a loader never guesses.
DECODER_WIDTH = 64


def decoder_patch_hw(patch_hw: tuple[int, int], upsample: int) -> tuple[int, int]:
    """Patch size of one decoder cell, in network-input pixels."""
    upsample = int(upsample)
    if upsample not in (1, 2, 4):
        raise ValueError(f"upsample must be 1, 2 or 4, got {upsample}")
    out = []
    for size in (int(patch_hw[0]), int(patch_hw[1])):
        if size % upsample:
            raise ValueError(
                f"patch size {size} is not divisible by upsample {upsample}"
            )
        out.append(size // upsample)
    return (out[0], out[1])


class SegmentDecoder(nn.Module):
    """Small convolutional decoder producing logits at 1/upsample token pitch."""

    def __init__(
        self,
        in_channels: int,
        class_count: int,
        *,
        upsample: int = 4,
        width: int = DECODER_WIDTH,
    ) -> None:
        super().__init__()
        if int(upsample) not in (2, 4):
            raise ValueError(f"decoder upsample must be 2 or 4, got {upsample}")
        self.in_channels = int(in_channels)
        self.out_channels = int(class_count)
        self.upsample = int(upsample)
        self.proj = nn.Conv2d(int(in_channels), int(width), 1)
        self.block_one = nn.Conv2d(int(width), int(width), 3, padding=1)
        self.block_two = nn.Conv2d(int(width), int(width), 3, padding=1)
        self.classifier = nn.Conv2d(int(width), int(class_count), 1)
        self.activation = nn.GELU()
        self.width = int(width)

    def forward(self, descriptors: torch.Tensor) -> torch.Tensor:
        """`[C, h, w]` -> `[classes, h*upsample, w*upsample]`."""
        values = descriptors.unsqueeze(0)
        values = self.proj(values)
        values = nn.functional.interpolate(
            values, scale_factor=self.upsample, mode="bilinear", align_corners=False
        )
        values = self.activation(self.block_one(values))
        values = self.activation(self.block_two(values))
        return self.classifier(values)[0]
