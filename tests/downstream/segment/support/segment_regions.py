"""Shared helpers for region-discovery request tests."""

from __future__ import annotations

from otuformer.downstream.segment.records import SegmentRow


def make_rows(count: int) -> tuple[SegmentRow, ...]:
    return tuple(
        SegmentRow(
            image_key=f"image-{index}.png",
            width=8,
            height=6,
            image_sha256=f"{index:064x}",
            image_snapshot=None,
            metadata={},
            annotations=(),
        )
        for index in range(1, count + 1)
    )
