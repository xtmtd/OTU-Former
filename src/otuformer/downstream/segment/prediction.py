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

from .records import (
    ImagePrediction,
    SegmentRow,
    ViewRequest,
    ClassSchema,
    category_ids,
    segment_grid_inputs,
)
from .reconstruction import reconstruct_source, scaled_coverage

__all__ = [
    "WINDOW_LIMIT",
    "predict_semantic",
    "plan_windows",
    "select_prediction_categories",
]


def select_prediction_categories(
    prediction: ImagePrediction, schema: ClassSchema, categories: tuple[str, ...] = (),
) -> ImagePrediction:
    """Filter completed predictions; never restrict model competition or reindex."""
    from dataclasses import replace

    ids = category_ids(schema, categories)
    return replace(
        prediction,
        labels=np.where(np.isin(prediction.labels, ids), prediction.labels, 0),
        objects=tuple(obj for obj in prediction.objects if obj.class_id in ids),
        diagnostics={**prediction.diagnostics, "retained_categories": [schema.name_for(i) for i in ids]},
    )

#: v1 per-image safety limit on the number of sliding windows at one scale.
WINDOW_LIMIT = 4096
#: Cross-scale limit: the sum of every scale's windows for one image.
TOTAL_WINDOW_LIMIT = 8192


def total_windows(width: int, height: int, *, tile_size: int, overlap: float, scale_count: int) -> int:
    """Planned windows for one image across all scales."""
    if int(scale_count) < 1:
        raise ValueError("scale_count must be positive")
    return len(plan_windows(width, height, tile_size=tile_size, overlap=overlap)) * int(scale_count)


def smallest_tile_within_budget(
    width: int, height: int, *, overlap: float, scale_count: int, start: int
) -> int | None:
    """Smallest source tile whose total window count fits the cross-scale budget."""
    limit = max(int(width), int(height), int(start))
    tile = max(1, int(start))
    while tile <= limit:
        if total_windows(width, height, tile_size=tile, overlap=overlap, scale_count=scale_count) <= TOTAL_WINDOW_LIMIT:
            return tile
        tile += 32
    return None


def fuse_scale_probabilities(
    per_scale: "list[tuple[np.ndarray, np.ndarray]]",
) -> tuple[np.ndarray, np.ndarray]:
    """Average per-scale probabilities over the scales that support each pixel.

    Logits are never averaged across scales: their magnitudes differ, and the
    documented order is per-scale logits -> per-scale softmax -> probability mean
    over supporting scales.
    """
    if not per_scale:
        raise ValueError("at least one scale is required")
    total = np.zeros_like(per_scale[0][0], dtype=np.float64)
    counts = np.zeros(per_scale[0][0].shape[1:], dtype=np.int32)
    for probabilities, supported in per_scale:
        supported = np.asarray(supported, dtype=bool)
        total[:, supported] += np.asarray(probabilities, dtype=np.float64)[:, supported]
        counts[supported] += 1
    support = counts > 0
    out = np.zeros_like(total)
    if support.any():
        out[:, support] = total[:, support] / counts[support]
    return out, support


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
    head: torch.nn.Module,
    row: SegmentRow,
    windows: tuple[tuple[int, int, int, int], ...],
    *,
    batch_size: int,
    num_workers: int = 0,
    upsample: int = 1,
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
            logits = head(segment_grid_inputs(grid)).to(torch.float64)
        fine_coverage, patch_hw = scaled_coverage(
            grid.trace, token_patch_hw=tuple(int(v) for v in grid.identity.get("patch_hw")),
            upsample=upsample,
        )
        reconstruction = reconstruct_source(
            logits,
            grid.coverage if fine_coverage is None else fine_coverage,
            grid.trace,
            patch_hw=patch_hw,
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
                logits = head(segment_grid_inputs(grid)).to(torch.float64)
            fine_coverage, patch_hw = scaled_coverage(
                grid.trace,
                token_patch_hw=tuple(int(v) for v in grid.identity.get("patch_hw")),
                upsample=upsample,
            )
            reconstruction = reconstruct_source(
                logits,
                grid.coverage if fine_coverage is None else fine_coverage,
                grid.trace,
                patch_hw=patch_hw,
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
    min_region_score: float = 0.5,
    min_region_area_fraction: float = 0.0,
    refine: str = "guided",
    guide: np.ndarray | None = None,
    extra_sources: "tuple[Any, ...]" = (),
    upsample: int = 1,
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
        upsample=int(upsample), geometry=geometry,
    )
    supported = votes > 0
    mean_logits = np.zeros_like(accumulated)
    mean_logits[:, supported] = accumulated[:, supported] / votes[supported]
    probabilities = np.exp(
        mean_logits - mean_logits.max(axis=0, keepdims=True)
    )
    probabilities /= probabilities.sum(axis=0, keepdims=True)
    per_scale: list[tuple[np.ndarray, np.ndarray]] = [(probabilities, supported)]
    extra_windows: list[int] = []
    for extra in extra_sources:
        extra_accumulated, extra_votes, extra_count = _accumulate(
            extra, head, row, windows, batch_size=int(batch_size), num_workers=num_workers,
            upsample=int(upsample),
        )
        extra_supported = extra_votes > 0
        extra_logits = np.zeros_like(extra_accumulated)
        extra_logits[:, extra_supported] = (
            extra_accumulated[:, extra_supported] / extra_votes[extra_supported]
        )
        extra_probabilities = np.exp(
            extra_logits - extra_logits.max(axis=0, keepdims=True)
        )
        extra_probabilities /= extra_probabilities.sum(axis=0, keepdims=True)
        per_scale.append((extra_probabilities, extra_supported))
        extra_windows.append(int(extra_count))
    if extra_sources:
        probabilities, supported = fuse_scale_probabilities(per_scale)
    if refine not in ("none", "guided"):
        raise ValueError(f"unknown refinement {refine!r}")
    radius_px = None
    if refine == "guided":
        if guide is None:
            raise ValueError("guided refinement needs the original RGB")
        from .refinement import luma, refine_probabilities, refinement_radius

        radius_px = refinement_radius(int(row.width), int(row.height))
        probabilities = refine_probabilities(probabilities, luma(guide), supported, radius=radius_px)
    labels = np.where(supported, probabilities.argmax(axis=0), 0).astype(np.int32)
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
            "upsample": int(upsample),
            "refinement": refine,
            "radius_px": radius_px,
            "tta_scales": len(per_scale),
            "tta_windows": extra_windows,
            "region_filter": {
                "min_region_score": float(min_region_score),
                "min_region_area_fraction": float(min_region_area_fraction),
                "rejected_regions": int(rejected),
            },
        },
    )
