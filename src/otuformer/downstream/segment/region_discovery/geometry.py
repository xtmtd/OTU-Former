"""Working-view geometry, categorical projection and bounded feature bands."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from ..reconstruction import _point_in_convex, reconstruct_source
from ..records import SegmentRow
from .masks import _image_bytes

__all__ = [
    "FeatureBand",
    "MODEL_VIEW_FEATURE_POLICY",
    "ORIGINAL_FEATURE_POLICY",
    "foreground_on_view",
    "prediction_support_from_trace",
    "patch_center_foreground",
    "project_patch_labels",
    "project_region_labels",
    "working_hw",
    "iter_working_feature_bands",
    "working_rgb",
]

MODEL_VIEW_FEATURE_POLICY = "bilinear-align-corners-false-l2-v1"
ORIGINAL_FEATURE_POLICY = "source-rect-reconstruct-l2-v1"


def _patch_hw(grid) -> tuple[int, int]:
    patch = grid.identity.get("patch_hw") if isinstance(grid.identity, dict) else None
    if not isinstance(patch, (list, tuple)) or len(patch) != 2:
        raise ValueError("grid identity does not record patch_hw")
    if any(isinstance(value, bool) or int(value) <= 0 for value in patch):
        raise ValueError("grid patch_hw must be two positive integers")
    return (int(patch[0]), int(patch[1]))


def _grid_hw(grid) -> tuple[int, int]:
    shape = tuple(int(value) for value in grid.descriptors.shape)
    if len(shape) != 3 or shape[0] <= 0 or shape[1] <= 0 or shape[2] <= 0:
        raise ValueError("grid descriptors must be [C,Hg,Wg]")
    return (shape[1], shape[2])


def _require_int_labels(values: np.ndarray, what: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{what} must be a 2-D integer array")
    return array


def foreground_on_view(mask: np.ndarray, trace) -> np.ndarray:
    """Replay an original-space Boolean foreground mask through the trace."""
    array = np.asarray(mask)
    if array.ndim != 2 or array.dtype is not np.dtype(bool):
        raise ValueError("foreground mask must be a Boolean 2-D array")
    if array.shape != (int(trace.source_wh[1]), int(trace.source_wh[0])):
        raise ValueError("foreground mask shape does not match trace source size")
    from ....vision.geometry import warp_categorical

    warped, surviving = warp_categorical(array.astype(np.int32), trace)
    result = np.asarray(warped) != 0
    result &= np.asarray(surviving, dtype=bool)
    if result.shape != (int(trace.view_wh[1]), int(trace.view_wh[0])):
        raise ValueError("warped foreground shape does not match trace view size")
    return result


def prediction_support_from_trace(
    trace,
    patch_hw: tuple[int, int],
    source_rect: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Boolean original-canvas geometric prediction support for one trace."""
    from ....vision.geometry import patch_support, pixel_support

    if not isinstance(patch_hw, (tuple, list)) or len(patch_hw) != 2:
        raise ValueError("patch_hw must have two entries")
    ph, pw = (int(patch_hw[0]), int(patch_hw[1]))
    if ph <= 0 or pw <= 0:
        raise ValueError("patch_hw must be positive")
    view_w, view_h = (int(trace.view_wh[0]), int(trace.view_wh[1]))
    if view_h % ph or view_w % pw:
        raise ValueError("trace view size is not divisible by patch_hw")
    grid_hw = (view_h // ph, view_w // pw)
    _coverage, valid = pixel_support(trace)
    grid_coverage, _grid_valid = patch_support(
        trace,
        pixel_sampling_valid=valid,
        grid_hw=grid_hw,
        patch_hw=(ph, pw),
    )
    zeros = torch.zeros((1, grid_hw[0], grid_hw[1]), dtype=torch.float32)
    reconstruction = reconstruct_source(
        zeros,
        torch.as_tensor(np.asarray(grid_coverage, dtype=np.float32)),
        trace,
        patch_hw=(ph, pw),
        source_rect=source_rect,
    )
    return np.asarray(reconstruction.support.numpy(), dtype=bool)


def patch_center_foreground(grid, foreground_view: np.ndarray) -> np.ndarray:
    """Boolean [Hg,Wg] eligibility from the foreground value at patch centers."""
    _channels, grid_h, grid_w = tuple(int(value) for value in grid.descriptors.shape)
    ph, pw = _patch_hw(grid)
    view = np.asarray(foreground_view)
    if view.ndim != 2 or view.dtype is not np.dtype(bool):
        raise ValueError("foreground_view must be a Boolean 2-D array")
    if view.shape != (grid_h * ph, grid_w * pw):
        raise ValueError("foreground_view shape does not match the feature grid")
    rows = np.arange(grid_h) * ph + ph // 2
    columns = np.arange(grid_w) * pw + pw // 2
    return np.asarray(view[rows[:, None], columns[None, :]], dtype=bool)


def _source_inside(
    trace,
    source_width: int,
    source_height: int,
) -> tuple[np.ndarray, np.ndarray]:
    from ....vision.geometry import content_support

    xs = np.arange(source_width, dtype=np.float64) + 0.5
    ys = np.arange(source_height, dtype=np.float64) + 0.5
    grid_x, grid_y = np.meshgrid(xs, ys)
    centers = np.stack([grid_x.reshape(-1), grid_y.reshape(-1)], axis=-1)
    matrix = np.asarray(trace.source_to_view, dtype=np.float64)
    mapped = centers @ matrix[:2, :2].T + matrix[:2, 2]
    view_w, view_h = (int(trace.view_wh[0]), int(trace.view_wh[1]))
    inside = (
        (mapped[:, 0] >= 0.0)
        & (mapped[:, 0] <= view_w)
        & (mapped[:, 1] >= 0.0)
        & (mapped[:, 1] <= view_h)
    )
    retained = content_support(trace)
    if len(retained) >= 3:
        inside &= _point_in_convex(np.asarray(retained, dtype=np.float64), mapped)
    else:
        inside[:] = False
    return mapped, inside


def _validate_foreground(foreground, shape: tuple[int, int]) -> np.ndarray | None:
    if foreground is None:
        return None
    array = np.asarray(foreground)
    if array.ndim != 2 or array.dtype is not np.dtype(bool):
        raise ValueError("foreground must be a Boolean 2-D array")
    if array.shape != shape:
        raise ValueError("foreground shape does not match original source size")
    return array


def project_patch_labels(labels: np.ndarray, grid, foreground: np.ndarray | None = None) -> np.ndarray:
    """Project [Hg,Wg] patch labels to original pixels by nearest cell."""
    values = _require_int_labels(labels, "patch labels")
    grid_h, grid_w = _grid_hw(grid)
    if values.shape != (grid_h, grid_w):
        raise ValueError("patch labels shape does not match the feature grid")
    trace = grid.trace
    ph, pw = _patch_hw(grid)
    view_w, view_h = (int(trace.view_wh[0]), int(trace.view_wh[1]))
    if (grid_h * ph, grid_w * pw) != (view_h, view_w):
        raise ValueError("patch_hw does not tile the trace view")
    source_w, source_h = (int(trace.source_wh[0]), int(trace.source_wh[1]))
    mapped, inside = _source_inside(trace, source_w, source_h)
    rows = np.floor(mapped[:, 1] / ph).astype(np.int64)
    columns = np.floor(mapped[:, 0] / pw).astype(np.int64)
    np.clip(rows, 0, grid_h - 1, out=rows)
    np.clip(columns, 0, grid_w - 1, out=columns)
    output = np.zeros((source_h, source_w), dtype=values.dtype)
    flat_inside = inside
    sampled = values[rows[flat_inside], columns[flat_inside]]
    output.reshape(-1)[flat_inside] = sampled
    foreground_array = _validate_foreground(foreground, (source_h, source_w))
    if foreground_array is not None:
        output[~foreground_array] = 0
    return output


def project_region_labels(
    labels_view: np.ndarray,
    grid,
    foreground: np.ndarray | None = None,
    *,
    resolution: str,
) -> np.ndarray:
    """Project categorical region labels to source pixels in an explicit space."""
    if resolution not in ("model-view", "original"):
        raise ValueError(f"unknown region resolution {resolution!r}")
    values = _require_int_labels(labels_view, "region labels")
    trace = grid.trace
    source_w, source_h = (int(trace.source_wh[0]), int(trace.source_wh[1]))
    view_w, view_h = (int(trace.view_wh[0]), int(trace.view_wh[1]))
    source_shape = (source_h, source_w)
    ph, pw = _patch_hw(grid)
    support = prediction_support_from_trace(trace, (ph, pw))
    output = np.zeros(source_shape, dtype=values.dtype)
    if resolution == "model-view":
        if values.shape != (view_h, view_w):
            raise ValueError("model-view region labels must match the trace view canvas")
        mapped, inside = _source_inside(trace, source_w, source_h)
        valid = inside & support.reshape(-1)
        rows = np.floor(mapped[:, 1]).astype(np.int64)
        columns = np.floor(mapped[:, 0]).astype(np.int64)
        np.clip(rows, 0, view_h - 1, out=rows)
        np.clip(columns, 0, view_w - 1, out=columns)
        sampled = values[rows[valid], columns[valid]]
        output.reshape(-1)[valid] = sampled
    else:
        if values.shape != source_shape:
            raise ValueError("original region labels must match the source canvas")
        output[support] = values[support]
    foreground_array = _validate_foreground(foreground, source_shape)
    if foreground_array is not None:
        output[~foreground_array] = 0
    return output


def working_hw(grid, *, resolution: str) -> tuple[int, int]:
    if resolution not in ("model-view", "original"):
        raise ValueError(f"unknown region resolution {resolution!r}")
    trace = grid.trace
    if resolution == "model-view":
        return (int(trace.view_wh[1]), int(trace.view_wh[0]))
    return (int(trace.source_wh[1]), int(trace.source_wh[0]))


@dataclass(frozen=True)
class FeatureBand:
    y0: int
    y1: int
    values: np.ndarray
    valid: np.ndarray

    def __post_init__(self) -> None:
        if isinstance(self.y0, bool) or isinstance(self.y1, bool):
            raise ValueError("feature band row bounds must be integers")
        y0, y1 = int(self.y0), int(self.y1)
        if y0 < 0 or y1 <= y0:
            raise ValueError("feature band row bounds must satisfy 0 <= y0 < y1")
        values = self.values
        valid = self.valid
        if not isinstance(values, np.ndarray) or values.ndim != 3:
            raise ValueError("feature band values must be a 3-D ndarray")
        if values.dtype != np.dtype(np.float32):
            raise ValueError("feature band values must be float32")
        if not isinstance(valid, np.ndarray) or valid.ndim != 2 or valid.dtype is not np.dtype(bool):
            raise ValueError("feature band valid must be a Boolean 2-D ndarray")
        if values.shape[0] != y1 - y0 or valid.shape[0] != y1 - y0:
            raise ValueError("feature band shape does not match its row bounds")
        if values.shape[1] != valid.shape[1]:
            raise ValueError("feature band values and valid widths disagree")
        if values.shape[1] <= 0 or values.shape[2] <= 0:
            raise ValueError("feature band width and channels must be positive")


def _normalize_band(values: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float32).copy()
    valid = np.asarray(valid, dtype=bool)
    if values.shape[:2] != valid.shape:
        raise ValueError("feature band values and valid masks disagree")
    if values.shape[2] <= 0:
        raise ValueError("feature band must have at least one channel")
    if valid.any():
        block = values[valid]
        if not np.isfinite(block).all():
            raise ValueError("a valid feature-band pixel is non-finite")
        norms = np.linalg.norm(block, axis=-1)
        if not np.isfinite(norms).all() or (norms == 0.0).any():
            raise ValueError("a valid feature-band pixel has zero or non-finite norm")
        values[valid] = block / norms[:, None]
    values[~valid] = 0.0
    return values, valid


def _band_height(width: int, channels: int, max_band_bytes: int) -> int:
    if isinstance(max_band_bytes, bool) or not isinstance(max_band_bytes, int):
        raise ValueError("max_band_bytes must be a positive integer")
    if max_band_bytes <= 0:
        raise ValueError("max_band_bytes must be a positive integer")
    bytes_per_row = int(width) * int(channels) * 4 + int(width)
    if bytes_per_row > max_band_bytes:
        raise ValueError(
            f"max_band_bytes={max_band_bytes} cannot hold one {width}x{channels} "
            "feature row"
        )
    return max(1, max_band_bytes // bytes_per_row)


def iter_working_feature_bands(
    grid,
    *,
    resolution: str,
    max_band_bytes: int = 64 * 1024 * 1024,
) -> Iterator[FeatureBand]:
    """Yield bounded, L2-normalized per-pixel descriptor row bands."""
    if resolution not in ("model-view", "original"):
        raise ValueError(f"unknown region resolution {resolution!r}")
    descriptors = grid.descriptors
    shape = tuple(int(value) for value in descriptors.shape)
    if len(shape) != 3:
        raise ValueError("grid descriptors must be [C,Hg,Wg]")
    channels, grid_h, grid_w = shape
    if channels <= 0 or grid_h <= 0 or grid_w <= 0:
        raise ValueError("grid descriptors must have positive shape")
    ph, pw = _patch_hw(grid)
    out_h, out_w = working_hw(grid, resolution=resolution)
    if out_h <= 0 or out_w <= 0:
        raise ValueError("working resolution must be positive")
    band_height = _band_height(out_w, channels, max_band_bytes)

    if resolution == "model-view":
        if (grid_h * ph, grid_w * pw) != (out_h, out_w):
            raise ValueError("feature grid does not cover the working view resolution")
        if (out_h, out_w) != (int(grid.trace.view_wh[1]), int(grid.trace.view_wh[0])):
            raise ValueError("working view resolution disagrees with the trace")
        source = torch.as_tensor(descriptors, dtype=torch.float32).detach().cpu()
        ys_all = (torch.arange(out_h, dtype=torch.float32) + 0.5) * (
            grid_h / out_h
        ) - 0.5
        xs_all = (torch.arange(out_w, dtype=torch.float32) + 0.5) * (
            grid_w / out_w
        ) - 0.5
        ys_all = ys_all.clamp(0.0, grid_h - 1)
        xs_all = xs_all.clamp(0.0, grid_w - 1)
        y0_all = torch.floor(ys_all).to(torch.long)
        x0_all = torch.floor(xs_all).to(torch.long)
        y1_all = torch.clamp(y0_all + 1, max=grid_h - 1)
        x1_all = torch.clamp(x0_all + 1, max=grid_w - 1)
        for y0 in range(0, out_h, band_height):
            y1 = min(out_h, y0 + band_height)
            ys = ys_all[y0:y1]
            y0i, y1i = y0_all[y0:y1], y1_all[y0:y1]
            wy = (ys - torch.floor(ys)).view(-1, 1)
            wx = (xs_all - torch.floor(xs_all)).view(1, -1)
            x0i, x1i = x0_all, x1_all
            a = source[:, y0i[:, None], x0i[None, :]]
            b = source[:, y0i[:, None], x1i[None, :]]
            c = source[:, y1i[:, None], x0i[None, :]]
            d = source[:, y1i[:, None], x1i[None, :]]
            band = (
                a * ((1.0 - wy) * (1.0 - wx))
                + b * ((1.0 - wy) * wx)
                + c * (wy * (1.0 - wx))
                + d * (wy * wx)
            )
            values = band.permute(1, 2, 0).numpy()
            valid = np.ones((y1 - y0, out_w), dtype=bool)
            normalized, valid = _normalize_band(values, valid)
            yield FeatureBand(y0=y0, y1=y1, values=normalized, valid=valid)
        return

    # Original working resolution: reconstruct each bounded source row rectangle.
    if tuple(int(value) for value in getattr(grid.coverage, "shape", ())) != (
        grid_h,
        grid_w,
    ):
        raise ValueError("grid coverage does not match the feature grid")
    values_t = torch.as_tensor(descriptors, dtype=torch.float32)
    coverage_t = torch.as_tensor(grid.coverage, dtype=torch.float32)
    for y0 in range(0, out_h, band_height):
        y1 = min(out_h, y0 + band_height)
        result = reconstruct_source(
            values_t,
            coverage_t,
            grid.trace,
            patch_hw=(ph, pw),
            source_rect=(0, y0, out_w, y1),
        )
        values = result.values.permute(1, 2, 0).numpy().astype(np.float32)
        valid = np.asarray(result.support.numpy(), dtype=bool)
        normalized, valid = _normalize_band(values, valid)
        yield FeatureBand(y0=y0, y1=y1, values=normalized, valid=valid)


def working_rgb(
    row: SegmentRow,
    trace,
    *,
    resolution: str,
    input_images_dir: Path | None,
) -> np.ndarray:
    """Load original RGB and return float32 [0,1] in working or original resolution."""
    if resolution not in ("model-view", "original"):
        raise ValueError(f"unknown region resolution {resolution!r}")
    if (int(row.width), int(row.height)) != (
        int(trace.source_wh[0]),
        int(trace.source_wh[1]),
    ):
        raise ValueError("row dimensions disagree with the geometry trace")
    data = _image_bytes(row, input_images_dir)
    from PIL import Image, UnidentifiedImageError
    from ....vision.geometry import apply_geometry

    try:
        with Image.open(BytesIO(data)) as opened:
            if (opened.width, opened.height) != (int(row.width), int(row.height)):
                raise ValueError("decoded image dimensions disagree with the row identity")
            rgb = opened.convert("RGB")
        if resolution == "original":
            result = rgb
        else:
            viewed, _ = apply_geometry(rgb, trace.operations, track=False)
            if (viewed.width, viewed.height) != (
                int(trace.view_wh[0]),
                int(trace.view_wh[1]),
            ):
                raise ValueError("replayed RGB size disagrees with the trace view")
            result = viewed
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"cannot prepare working RGB for {row.image_key!r}: {exc}") from exc
    array = np.asarray(result.convert("RGB"), dtype=np.float32) / np.float32(255.0)
    if not np.isfinite(array).all():
        raise ValueError("working RGB contains non-finite pixels")
    return array
