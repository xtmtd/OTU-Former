"""Whole-image and bounded sliding semantic prediction in original coordinates.

Whole images and individual windows go through the same frozen encoder and the
same coverage-normalized reconstruction. Sliding averages window logits with one
unit vote per supported window and takes exactly one argmax for the whole canvas;
no tile is counted or cropped on its own.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from .records import ImagePrediction, SegmentRow, ViewRequest
from .reconstruction import reconstruct_source

__all__ = [
    "WINDOW_LIMIT",
    "predict_semantic",
    "plan_windows",
]

#: v1 per-image safety limit on the number of sliding windows.
WINDOW_LIMIT = 4096


def _line_starts(length: int, tile: int, stride: int) -> tuple[int, ...]:
    if length <= tile:
        return (0,)
    starts: list[int] = []
    start = 0
    while start < length - tile:
        starts.append(start)
        start += stride
    starts.append(length - tile)
    return tuple(starts)


def plan_windows(
    width: int, height: int, *, tile_size: int, overlap: float
) -> tuple[tuple[int, int, int, int], ...]:
    """Plan row-major windows before allocating anything, with a hard window cap."""
    width, height = int(width), int(height)
    tile = int(tile_size)
    if width <= 0 or height <= 0:
        raise ValueError("the image extent must be positive")
    if tile <= 0:
        raise ValueError("tile_size must be a positive integer")
    if isinstance(overlap, bool) or not isinstance(overlap, (int, float)):
        raise ValueError("tile_overlap must be a number in [0,1)")
    overlap = float(overlap)
    if not math.isfinite(overlap) or not 0.0 <= overlap < 1.0:
        raise ValueError("tile_overlap must be finite and in [0,1)")
    stride = max(1, int(math.floor(tile * (1.0 - overlap))))
    columns = 1 + max(0, width - tile + stride - 1) // stride
    rows = 1 + max(0, height - tile + stride - 1) // stride
    count = columns * rows
    if count > WINDOW_LIMIT:
        raise ValueError(
            f"sliding prediction needs {count} windows ({columns}x{rows}) for a "
            f"{width}x{height} image at tile {tile} and overlap {overlap}; the v1 "
            f"limit is {WINDOW_LIMIT}; use a larger --tile-size or a smaller "
            "--tile-overlap"
        )
    x_starts = _line_starts(width, tile, stride)
    y_starts = _line_starts(height, tile, stride)
    windows: list[tuple[int, int, int, int]] = []
    for top in y_starts:
        for left in x_starts:
            windows.append(
                (left, top, min(left + tile, width), min(top + tile, height))
            )
    if len(windows) != count:  # pragma: no cover - planning is arithmetic
        raise ValueError("window planning is inconsistent with its own count")
    return tuple(windows)


def _accumulate(
    source: Any,
    head: torch.nn.Conv2d,
    row: SegmentRow,
    windows: tuple[tuple[int, int, int, int], ...],
    *,
    batch_size: int,
    num_workers: int = 0,
    geometry: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Mean window logits and one vote per supported window, in source order."""
    class_count = int(head.out_channels)
    width, height = int(row.width), int(row.height)
    accumulated = np.zeros((class_count, height, width), dtype=np.float64)
    votes = np.zeros((height, width), dtype=np.int32)
    if not getattr(source, "online", True):
        grid = next(
            iter(
                source.iter_grids(
                    [row], feature_source="block-grid", batch_size=1, num_workers=0
                )
            )
        )
        if geometry is not None:
            geometry.append({"source_rect": [0, 0, width, height], "trace": grid.trace.to_json()})
        with torch.no_grad():
            logits = head(grid.descriptors.unsqueeze(0))[0].to(torch.float64)
        patch = grid.identity.get("patch_hw")
        reconstruction = reconstruct_source(
            logits,
            grid.coverage,
            grid.trace,
            patch_hw=(int(patch[0]), int(patch[1])),
            source_rect=(0, 0, int(row.width), int(row.height)),
        )
        values = reconstruction.values.numpy()
        support = reconstruction.support.numpy()
        accumulated[:, support] += values[:, support]
        votes[support] += 1
        return accumulated, votes, 1

    pending = [
        ViewRequest(row=row, source_rect=window) for window in windows
    ]
    for start in range(0, len(pending), batch_size):
        chunk = pending[start : start + batch_size]
        views = list(source.prepare_views(chunk, num_workers=num_workers))
        grids = source.encode_views(views, feature_source="block-grid")
        for grid, view in zip(grids, views):
            if geometry is not None:
                geometry.append({"source_rect": list(view.source_rect), "trace": grid.trace.to_json()})
            with torch.no_grad():
                logits = head(grid.descriptors.unsqueeze(0))[0].to(torch.float64)
            patch = grid.identity.get("patch_hw")
            reconstruction = reconstruct_source(
                logits,
                grid.coverage,
                grid.trace,
                patch_hw=(int(patch[0]), int(patch[1])),
                source_rect=view.source_rect,
            )
            x0, y0, x1, y1 = view.source_rect
            values = reconstruction.values.numpy()
            support = reconstruction.support.numpy()
            destination = accumulated[:, y0:y1, x0:x1]
            destination[:, support] += values[:, support]
            votes[y0:y1, x0:x1][support] += 1
    return accumulated, votes, len(windows)


def predict_semantic(
    head: torch.nn.Conv2d,
    source: Any,
    row: SegmentRow,
    *,
    inference_mode: str = "whole",
    tile_size: int | None = None,
    tile_overlap: float = 0.25,
    connectivity: int = 8,
    min_region_score: float = 0.0,
    min_region_area_fraction: float = 0.0,
    batch_size: int = 32,
    num_workers: int = 0,
) -> ImagePrediction:
    """Predict one image and return final source-space labels, support and regions."""
    from .regions import extract_regions, filter_regions

    if inference_mode not in ("whole", "sliding"):
        raise ValueError(f"unknown inference_mode {inference_mode!r}")
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    if not source.online and inference_mode == "sliding":
        raise ValueError(
            "sliding prediction needs the original RGB and matching backbone; a "
            "completed cache stores one whole-image view only"
        )
    if inference_mode == "whole":
        if tile_size is not None:
            raise ValueError("--tile-size applies only to sliding prediction")
        windows = ((0, 0, int(row.width), int(row.height)),)
    else:
        if tile_size is None:
            raise ValueError("sliding prediction requires --tile-size")
        windows = plan_windows(
            row.width, row.height, tile_size=tile_size, overlap=tile_overlap
        )
    geometry: list[dict[str, Any]] = []
    accumulated, votes, window_count = _accumulate(
        source, head, row, windows, batch_size=int(batch_size), num_workers=num_workers,
        geometry=geometry,
    )
    supported = votes > 0
    mean_logits = np.zeros_like(accumulated)
    mean_logits[:, supported] = accumulated[:, supported] / votes[supported]
    probabilities = np.exp(
        mean_logits - mean_logits.max(axis=0, keepdims=True)
    )
    probabilities /= probabilities.sum(axis=0, keepdims=True)
    labels = np.where(supported, mean_logits.argmax(axis=0), 0).astype(np.int32)
    objects = extract_regions(
        labels, supported, probabilities=probabilities, connectivity=connectivity
    )
    labels, objects, rejected = filter_regions(
        labels,
        objects,
        canvas_pixels=int(row.width) * int(row.height),
        min_score=float(min_region_score),
        min_area_fraction=float(min_region_area_fraction),
    )
    return ImagePrediction(
        image_key=row.image_key,
        labels=labels,
        support=supported,
        objects=objects,
        diagnostics={
            "inference_mode": inference_mode,
            "tile_size": None if tile_size is None else int(tile_size),
            "tile_overlap": None if inference_mode == "whole" else float(tile_overlap),
            "windows": window_count,
            "stride": None if inference_mode == "whole" else max(1, math.floor(tile_size * (1 - tile_overlap))),
            "window_geometry": geometry,
            "votes_min": int(votes[supported].min()) if supported.any() else 0,
            "votes_max": int(votes.max()) if supported.any() else 0,
            "connectivity": int(connectivity),
            "region_filter": {
                "min_region_score": float(min_region_score),
                "min_region_area_fraction": float(min_region_area_fraction),
                "rejected_regions": int(rejected),
            },
        },
    )
