"""Pure INSID3-style exemplar matching core.

The module owns reference-support rasterization, official forward/backward
correspondence, raw-space target clustering, seed selection, cluster
aggregation and the separately identified arithmetic-mean score-fusion
extension. It performs no filesystem or publication IO.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ....vision.geometry import GeometryTrace, content_support, warp_categorical
from ....vision.geometry_support import point_in_polygon
from .positional import normalize_spatial_features

__all__ = [
    "SUPPORT_TYPES",
    "REFERENCE_SUPPORT_KINDS",
    "TAU",
    "DISTANCE_THRESHOLD",
    "MERGE_THRESHOLD",
    "ReferenceSupport",
    "ReferenceSample",
    "TargetSample",
    "ExemplarMaskResult",
    "InvalidReferenceError",
    "rasterize_reference_support",
    "match_target",
    "finalize_feature_mask",
]

SUPPORT_TYPES = ("mask", "box", "point")
REFERENCE_SUPPORT_KINDS = ("mask", "box", "point", "alpha", "full-image")
TAU = 0.6
DISTANCE_THRESHOLD = 1.0 - TAU
MERGE_THRESHOLD = 0.2
TWO_SIDED_QUANTILE = 0.9


class InvalidReferenceError(ValueError):
    """No valid reference remains after input-adaptation failures."""

    code = "invalid_reference"


def _canonical(value: Any) -> Any:
    import json

    try:
        return json.loads(
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("matching provenance must contain finite JSON values") from exc


def _support_hash(mask: torch.Tensor, support_type: str) -> str:
    array = np.ascontiguousarray(mask.detach().cpu().numpy().astype(np.uint8))
    hasher = hashlib.sha256()
    hasher.update(
        f"{support_type}:{array.shape[0]}x{array.shape[1]}:".encode("ascii")
    )
    hasher.update(np.packbits(array).tobytes())
    return hasher.hexdigest()


@dataclass(frozen=True)
class ReferenceSupport:
    """Rasterized reference support on the feature grid plus its transform."""

    support_type: str
    status: str
    reason: str | None
    mask: torch.Tensor | None
    transform: Mapping[str, Any]
    support_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.support_type not in REFERENCE_SUPPORT_KINDS:
            raise ValueError(f"support_type must be one of {REFERENCE_SUPPORT_KINDS}")
        if self.status not in ("valid", "invalid_reference"):
            raise ValueError("reference support status must be valid or invalid_reference")
        if not isinstance(self.transform, Mapping):
            raise ValueError("reference support transform must be a mapping")
        object.__setattr__(self, "transform", _canonical(dict(self.transform)))
        if self.status == "valid":
            if not isinstance(self.mask, torch.Tensor):
                raise ValueError("valid reference support needs a grid mask tensor")
            if self.mask.ndim != 2 or self.mask.dtype != torch.bool:
                raise ValueError("reference support mask must be a 2-D Boolean tensor")
            if not bool(self.mask.any()):
                raise ValueError("valid reference support mask must contain a token")
            if not isinstance(self.reason, str) and self.reason is not None:
                raise ValueError("invalid reason must be text or null")
            if not isinstance(self.support_sha256, str) or len(self.support_sha256) != 64:
                raise ValueError("valid reference support needs a SHA-256 hash")
        else:
            if self.mask is not None:
                raise ValueError("invalid reference support carries no mask")
            if not isinstance(self.reason, str) or not self.reason:
                raise ValueError("invalid reference support needs a reason")
            if self.support_sha256 is not None:
                raise ValueError("invalid reference support carries no hash")
            object.__setattr__(self, "mask", None)

    @property
    def valid(self) -> bool:
        return self.status == "valid"


@dataclass(frozen=True)
class ReferenceSample:
    """One reference feature grid plus its rasterized grid support."""

    reference_id: str
    features: torch.Tensor
    support: ReferenceSupport | torch.Tensor
    debiased_features: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.reference_id, str) or not self.reference_id:
            raise ValueError("reference_id must be non-empty text")


@dataclass(frozen=True)
class TargetSample:
    """One target feature grid in raw and optional debiased views."""

    target_id: str
    features: torch.Tensor
    debiased_features: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.target_id, str) or not self.target_id:
            raise ValueError("target_id must be non-empty text")


@dataclass(frozen=True)
class ExemplarMaskResult:
    """Feature-grid exemplar matching result before original-coordinate mapping."""

    final_mask: torch.Tensor
    candidate_support: torch.Tensor
    forward_support: torch.Tensor
    backward_support: torch.Tensor
    cluster_labels: torch.Tensor | None
    cluster_scores: Mapping[int, Mapping[str, float]]
    seed_cluster: int | None
    accepted_clusters: tuple[int, ...]
    score: float | None
    score_basis: str | None
    status: str
    fallback: bool
    fallback_reason: str | None
    feature_view: str
    fusion_mode: str
    method: Mapping[str, Any]
    reference_ids: tuple[str, ...]
    removed_invalid_references: tuple[Mapping[str, Any], ...]
    diagnostics: Mapping[str, Any]

    @property
    def not_found(self) -> bool:
        return self.status == "not_found"


def _image_wh(image: Any) -> tuple[int, int]:
    try:
        from PIL import Image

        if isinstance(image, Image.Image):
            return (int(image.size[0]), int(image.size[1]))
    except Exception:  # pragma: no cover - defensive
        pass
    if isinstance(image, (tuple, list)) and len(image) == 2:
        values = image
    else:
        try:
            array = np.asarray(image)
        except Exception as exc:  # noqa: BLE001
            raise ValueError("reference image cannot provide its width/height") from exc
        if array.ndim < 2:
            raise ValueError("reference image must be 2-D or 3-D")
        return (int(array.shape[1]), int(array.shape[0]))
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in values):
        raise ValueError("reference image dimensions must be positive integers")
    return (int(values[0]), int(values[1]))


def _grid_shape(value: Any) -> tuple[int, int]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("grid_shape must be a pair of positive integers")
    values = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ValueError("grid_shape must be a pair of positive integers")
        values.append(int(item))
    return (values[0], values[1])


def _validate_geometry(geometry: Any, width: int, height: int) -> GeometryTrace:
    if not isinstance(geometry, GeometryTrace):
        raise ValueError("geometry must be a GeometryTrace")
    if (int(geometry.source_wh[0]), int(geometry.source_wh[1])) != (width, height):
        raise ValueError("geometry source size disagrees with the reference image size")
    return geometry


def _mask_array(support: Any) -> np.ndarray:
    try:
        from PIL import Image

        if isinstance(support, Image.Image):
            support = support.convert("L")
    except Exception:  # pragma: no cover - defensive
        pass
    if isinstance(support, torch.Tensor):
        support = support.detach().cpu().numpy()
    array = np.asarray(support)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    if array.ndim != 2:
        raise ValueError("reference mask must be a 2-D array")
    if array.dtype == np.bool_:
        return array.copy()
    try:
        numeric = array.astype(np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("reference mask must be numeric") from exc
    if not bool(np.isfinite(numeric).all()):
        raise ValueError("reference mask contains non-finite values")
    return numeric > 0.5


def _resize_mask_nearest(mask: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if tuple(mask.shape) == tuple(size):
        return mask
    return (
        F.interpolate(
            mask.float().view(1, 1, int(mask.shape[0]), int(mask.shape[1])),
            size=(int(size[0]), int(size[1])),
            mode="nearest",
        )[0, 0]
        > 0.5
    )


def _source_mask_to_view(
    source_mask: np.ndarray,
    geometry: GeometryTrace,
    *,
    view_wh: tuple[int, int],
) -> np.ndarray:
    values = np.asarray(source_mask, dtype=np.int32)
    restored, surviving = warp_categorical(values, geometry)
    if tuple(restored.shape) != (int(view_wh[1]), int(view_wh[0])):
        raise ValueError("warped reference mask shape disagrees with geometry view size")
    return (restored != 0) & np.asarray(surviving, dtype=bool)


def _downsample_mask(
    view_mask: np.ndarray, grid_shape: tuple[int, int]
) -> tuple[torch.Tensor, dict[str, Any]]:
    mask = torch.as_tensor(np.asarray(view_mask, dtype=bool))
    if mask.ndim != 2 or not bool(mask.any()):
        raise ValueError("image-size reference mask has no foreground pixels")
    grid_h, grid_w = grid_shape
    view_h, view_w = int(mask.shape[0]), int(mask.shape[1])
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError("feature grid shape must be positive")
    mask4 = mask.float().view(1, 1, view_h, view_w)
    bilinear = (
        F.interpolate(
            mask4, size=(grid_h, grid_w), mode="bilinear", align_corners=False
        )[0, 0]
        > 0.5
    )
    if bool(bilinear.any()):
        return bilinear, {"fallback": "none"}
    nearest = (
        F.interpolate(mask4, size=(grid_h, grid_w), mode="nearest")[0, 0] > 0.5
    )
    if bool(nearest.any()):
        return nearest, {"fallback": "nearest"}
    center = torch.argwhere(mask).float().mean(dim=0)
    scale_y = view_h // grid_h
    scale_x = view_w // grid_w
    if scale_y <= 0 or scale_x <= 0:
        raise ValueError("feature grid is larger than the image tensor size")
    cy = min(max(int(float(center[0]) / scale_y), 0), grid_h - 1)
    cx = min(max(int(float(center[1]) / scale_x), 0), grid_w - 1)
    down = torch.zeros((grid_h, grid_w), dtype=torch.bool)
    down[cy, cx] = True
    return down, {
        "fallback": "centroid",
        "centroid_yx": [cy, cx],
        "scale_yx": [scale_y, scale_x],
    }


def _geometry_record(geometry: GeometryTrace) -> dict[str, Any]:
    return geometry.to_json()


def _invalid_support(
    support_type: str,
    reason: str,
    transform: Mapping[str, Any],
) -> ReferenceSupport:
    return ReferenceSupport(
        support_type=support_type,
        status="invalid_reference",
        reason=reason,
        mask=None,
        transform=transform,
        support_sha256=None,
    )


def _valid_support(
    support_type: str,
    mask: torch.Tensor,
    transform: Mapping[str, Any],
) -> ReferenceSupport:
    mask = mask.detach().cpu()
    return ReferenceSupport(
        support_type=support_type,
        status="valid",
        reason=None,
        mask=mask,
        transform=transform,
        support_sha256=_support_hash(mask, support_type),
    )


def _support_transform(
    *,
    support_type: str,
    source_wh: tuple[int, int],
    view_wh: tuple[int, int],
    grid_shape: tuple[int, int],
    geometry: GeometryTrace,
    extra: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "support_type": support_type,
        "source_wh": [int(source_wh[0]), int(source_wh[1])],
        "view_wh": [int(view_wh[0]), int(view_wh[1])],
        "grid_hw": [int(grid_shape[0]), int(grid_shape[1])],
        "geometry": _geometry_record(geometry),
        **extra,
    }


def _rasterize_mask_path(
    source_mask: np.ndarray,
    geometry: GeometryTrace,
    grid_shape: tuple[int, int],
    *,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, dict[str, Any], np.ndarray, np.ndarray]:
    original_wh = (
        int(geometry.source_wh[0]),
        int(geometry.source_wh[1]),
    )
    view_wh = (int(geometry.view_wh[0]), int(geometry.view_wh[1]))
    mask_tensor = torch.as_tensor(source_mask, dtype=torch.bool)
    if (int(mask_tensor.shape[1]), int(mask_tensor.shape[0])) != original_wh:
        mask_tensor = _resize_mask_nearest(
            mask_tensor, (int(original_wh[1]), int(original_wh[0]))
        )
    if not bool(mask_tensor.any()):
        raise ValueError("source reference mask has no foreground pixels")
    view_mask = _source_mask_to_view(
        mask_tensor.numpy(), geometry, view_wh=view_wh
    )
    if not bool(view_mask.any()):
        raise ValueError("reference mask maps to no view pixels")
    grid_mask, fallback = _downsample_mask(view_mask, grid_shape)
    params = {
        "source_to_view": "shared-geometry-categorical-nearest",
        "view_to_grid": {
            "mode": "bilinear-align-corners-false",
            "threshold": float(threshold),
            "nearest_fallback": True,
            "centroid_fallback": True,
            **fallback,
        },
        "image_size": int(view_wh[0]),
    }
    return grid_mask, params, view_mask, mask_tensor.numpy()


def rasterize_reference_support(
    image: Any,
    support: Any,
    *,
    support_type: str,
    geometry: GeometryTrace,
    grid_shape: tuple[int, int],
    foreground_source: str | None = None,
) -> ReferenceSupport:
    """Map one original-coordinate reference support onto the feature grid.

    Mask supports follow the released resize/downsample path with nearest
    source-to-image mapping, bilinear image-to-grid, nearest fallback and the
    foreground-centroid fallback. Box supports rasterize original pixel centers
    inside the clipped half-open rectangle through that same path. Point
    supports rescale the geometry-mapped coordinate and use round-half-up
    ``floor(value + 0.5)`` with grid-bound clamping.
    """
    if foreground_source is None:
        source = support_type if support_type in ("alpha", "full-image") else "annotation"
    else:
        source = foreground_source
    if source not in ("annotation", "alpha", "full-image"):
        raise ValueError("foreground_source must be annotation, alpha or full-image")
    if source == "annotation":
        if support_type not in SUPPORT_TYPES:
            raise ValueError(f"support_type must be one of {SUPPORT_TYPES}")
    elif source == "alpha":
        if support_type not in ("alpha", "mask"):
            raise ValueError("alpha foreground uses support kind alpha")
    else:
        if support_type not in ("full-image",):
            raise ValueError("full-image foreground uses support kind full-image")
    width, height = _image_wh(image)
    grid_shape = _grid_shape(grid_shape)
    geometry = _validate_geometry(geometry, width, height)
    source_wh = (width, height)
    view_wh = (int(geometry.view_wh[0]), int(geometry.view_wh[1]))
    if source == "alpha":
        mask = _mask_array(support)
        if mask.ndim != 2 or not bool((mask > 0).any()):
            raise ValueError("alpha foreground mask is empty")
        try:
            grid_mask, params, view_mask, normalized_mask = _rasterize_mask_path(
                (mask > 0).astype(np.uint8), geometry, grid_shape
            )
        except ValueError as exc:
            raise ValueError(f"invalid alpha reference support: {exc}") from exc
        transform = _support_transform(
            support_type="alpha",
            source_wh=source_wh,
            view_wh=view_wh,
            grid_shape=grid_shape,
            geometry=geometry,
            extra={
                "foreground_source": "alpha",
                "source_mask_wh": [int(mask.shape[1]), int(mask.shape[0])],
                "view_mask_pixels": int(np.asarray(view_mask).sum()),
                "rasterization": params,
            },
        )
        return _valid_support("alpha", grid_mask, transform)
    if source == "full-image":
        full_mask = np.ones((height, width), dtype=np.uint8)
        try:
            grid_mask, params, view_mask, normalized_mask = _rasterize_mask_path(
                full_mask, geometry, grid_shape
            )
        except ValueError as exc:
            raise ValueError(f"invalid full-image reference support: {exc}") from exc
        transform = _support_transform(
            support_type="full-image",
            source_wh=source_wh,
            view_wh=view_wh,
            grid_shape=grid_shape,
            geometry=geometry,
            extra={
                "foreground_source": "full-image",
                "view_mask_pixels": int(np.asarray(view_mask).sum()),
                "rasterization": params,
            },
        )
        return _valid_support("full-image", grid_mask, transform)
    if support_type == "mask":
        mask = _mask_array(support)
        source_hw = (int(mask.shape[1]), int(mask.shape[0]))  # (width, height)
        try:
            grid_mask, params, view_mask, normalized_mask = _rasterize_mask_path(
                mask, geometry, grid_shape
            )
        except ValueError as exc:
            raise ValueError(f"invalid mask reference: {exc}") from exc
        transform = _support_transform(
            support_type="mask",
            source_wh=source_wh,
            view_wh=view_wh,
            grid_shape=grid_shape,
            geometry=geometry,
            extra={
                "source_mask_wh": [int(source_hw[0]), int(source_hw[1])],
                "source_to_original_resize": (
                    "nearest-threshold-0.5"
                    if (int(mask.shape[1]), int(mask.shape[0])) != source_wh
                    else "none"
                ),
                "view_mask_pixels": int(np.asarray(view_mask).sum()),
                "rasterization": params,
            },
        )
        return _valid_support("mask", grid_mask, transform)

    if support_type == "box":
        box_values: list[float] = []
        try:
            if isinstance(support, (str, bytes)):
                raise TypeError
            items = list(support)
            if len(items) != 4:
                raise ValueError
            for item in items:
                if isinstance(item, bool) or not isinstance(item, (int, float)):
                    raise ValueError
                number = float(item)
                if not math.isfinite(number):
                    raise ValueError
                box_values.append(number)
        except (TypeError, ValueError):
            return _invalid_support(
                "box",
                "box_xyxy must hold four finite numbers",
                _support_transform(
                    support_type="box",
                    source_wh=source_wh,
                    view_wh=view_wh,
                    grid_shape=grid_shape,
                    geometry=geometry,
                    extra={"box_xyxy": repr(support)},
                ),
            )
        x0, y0, x1, y1 = box_values
        transform = _support_transform(
            support_type="box",
            source_wh=source_wh,
            view_wh=view_wh,
            grid_shape=grid_shape,
            geometry=geometry,
            extra={
                "box_xyxy": box_values,
                "pixel_center_rule": "original centers (x+0.5, y+0.5) in half-open clipped [x0,x1) x [y0,y1)",
            },
        )
        if not (math.isfinite(x0) and math.isfinite(x1) and math.isfinite(y0) and math.isfinite(y1)):
            return _invalid_support("box", "box_xyxy must be finite", transform)
        if x0 >= x1 or y0 >= y1:
            return _invalid_support("box", "box_xyxy requires x0 < x1 and y0 < y1", transform)
        cx0, cx1 = max(x0, 0.0), min(x1, float(width))
        cy0, cy1 = max(y0, 0.0), min(y1, float(height))
        if cx1 <= cx0 or cy1 <= cy0:
            transform = {**transform, "clipped_xyxy": [cx0, cy0, cx1, cy1]}
            return _invalid_support("box", "box clipped extent has zero area", transform)
        xs = np.arange(width, dtype=np.float64) + 0.5
        ys = np.arange(height, dtype=np.float64) + 0.5
        cols = (xs >= cx0) & (xs < cx1)
        rows = (ys >= cy0) & (ys < cy1)
        source_mask = rows[:, None] & cols[None, :]
        transform = {
            **transform,
            "clipped_xyxy": [cx0, cy0, cx1, cy1],
            "source_mask_pixels": int(source_mask.sum()),
        }
        if not bool(source_mask.any()):
            return _invalid_support(
                "box", "box contains no original pixel centers", transform
            )
        try:
            grid_mask, params, view_mask, _normalized = _rasterize_mask_path(
                source_mask, geometry, grid_shape
            )
        except ValueError as exc:
            return _invalid_support("box", str(exc), transform)
        transform = {
            **transform,
            "view_mask_pixels": int(np.asarray(view_mask).sum()),
            "rasterization": params,
        }
        if not bool(grid_mask.any()):
            return _invalid_support(
                "box", "box support has no valid feature token", transform
            )
        return _valid_support("box", grid_mask, transform)

    # Point support.
    point_values: list[float] = []
    try:
        if isinstance(support, (str, bytes)):
            raise TypeError
        items = list(support)
        if len(items) != 2:
            raise ValueError
        for item in items:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError
            number = float(item)
            if not math.isfinite(number):
                raise ValueError
            point_values.append(number)
    except (TypeError, ValueError):
        return _invalid_support(
            "point",
            "point_xy must hold two finite numbers",
            _support_transform(
                support_type="point",
                source_wh=source_wh,
                view_wh=view_wh,
                grid_shape=grid_shape,
                geometry=geometry,
                extra={"point_xy": repr(support)},
            ),
        )
    point_x, point_y = point_values
    transform = _support_transform(
        support_type="point",
        source_wh=source_wh,
        view_wh=view_wh,
        grid_shape=grid_shape,
        geometry=geometry,
        extra={
            "point_xy": point_values,
            "coordinate_bounds": "[0,width) x [0,height)",
            "rounding": "floor(value+0.5)-clamp",
        },
    )
    if not (0.0 <= point_x < float(width) and 0.0 <= point_y < float(height)):
        return _invalid_support(
            "point", "point_xy lies outside the original image", transform
        )
    mapped = geometry.source_to_view @ np.array([point_x, point_y, 1.0], dtype=np.float64)
    view_x, view_y = float(mapped[0]), float(mapped[1])
    support_polygon = content_support(geometry)
    on_canvas = (
        0.0 <= view_x <= float(view_wh[0])
        and 0.0 <= view_y <= float(view_wh[1])
    )
    inside_content = bool(
        on_canvas and point_in_polygon(support_polygon, (view_x, view_y))
    )
    transform = {**transform, "view_xy": [view_x, view_y]}
    if not inside_content:
        return _invalid_support(
            "point",
            "point maps outside the surviving view content",
            transform,
        )
    grid_h, grid_w = grid_shape
    scaled_x = view_x * float(grid_w) / float(view_wh[0])
    scaled_y = view_y * float(grid_h) / float(view_wh[1])
    grid_x = min(max(int(math.floor(scaled_x + 0.5)), 0), grid_w - 1)
    grid_y = min(max(int(math.floor(scaled_y + 0.5)), 0), grid_h - 1)
    mask = torch.zeros((grid_h, grid_w), dtype=torch.bool)
    mask[grid_y, grid_x] = True
    transform = {
        **transform,
        "scaled_grid_xy": [scaled_x, scaled_y],
        "grid_xy": [grid_x, grid_y],
        "geometry_mapping": "source-to-view affine then official keypoint rescale",
    }
    return _valid_support("point", mask, transform)


def _grid_tokens(grid: Any, what: str) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
    try:
        tensor = torch.as_tensor(grid)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"{what} must be a tensor-like feature grid") from exc
    if tensor.ndim != 3:
        raise ValueError(f"{what} must be a [C,H,W] feature grid")
    if not tensor.is_floating_point():
        raise ValueError(f"{what} must hold floating features")
    tensor = tensor.detach().to(device="cpu")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{what} contains non-finite values")
    channels, height, width = (int(v) for v in tensor.shape)
    if channels <= 0 or height <= 0 or width <= 0:
        raise ValueError(f"{what} must have positive dimensions")
    tokens = tensor.reshape(channels, height * width).transpose(0, 1).contiguous()
    normalized = normalize_spatial_features(tokens, dim=-1)
    return normalized, tensor, (height, width)


def _support_mask(
    sample: ReferenceSample, grid_hw: tuple[int, int]
) -> torch.Tensor:
    support = sample.support
    if isinstance(support, ReferenceSupport):
        if not support.valid:
            raise ValueError("invalid reference support reached matching")
        mask = support.mask
    else:
        try:
            mask = torch.as_tensor(support)
        except Exception as exc:  # noqa: BLE001
            raise ValueError("reference support must be a ReferenceSupport or grid mask") from exc
    if not isinstance(mask, torch.Tensor):
        raise ValueError("reference support mask must be a tensor")
    if mask.dtype != torch.bool:
        raise ValueError("reference support grid mask must be Boolean")
    if tuple(mask.shape) != tuple(grid_hw):
        raise ValueError(
            f"reference support shape {tuple(mask.shape)} does not match feature grid {grid_hw}"
        )
    mask = mask.detach().to(device="cpu")
    if not bool(mask.any()):
        raise ValueError("reference support mask must contain at least one token")
    return mask.reshape(-1)


def _cluster_prototypes(
    tokens: torch.Tensor, labels: torch.Tensor, count: int
) -> torch.Tensor:
    channels = int(tokens.shape[1])
    prototypes = torch.zeros((count, channels), dtype=tokens.dtype)
    for index in range(count):
        selected = labels == index
        if bool(selected.any()):
            mean = tokens[selected].mean(dim=0)
            prototypes[index] = F.normalize(mean, p=2, dim=-1, eps=1e-12)
    return prototypes


def _method_identity(fusion_mode: str) -> dict[str, Any]:
    if fusion_mode == "prototype":
        return {
            "name": "insid3-style-prototype-averaging",
            "official": True,
            "extension": False,
        }
    return {
        "name": "otuformer-arithmetic-mean-score-fusion",
        "official": False,
        "extension": True,
    }


def match_target(
    references: Sequence[ReferenceSample],
    target: TargetSample,
    *,
    feature_view: str,
    fusion_mode: str,
) -> ExemplarMaskResult:
    """Run the official INSID3-style route or the identified score extension."""
    if feature_view not in ("raw", "debiased"):
        raise ValueError("feature_view must be 'raw' or 'debiased'")
    if fusion_mode not in ("prototype", "score"):
        raise ValueError("fusion_mode must be 'prototype' or 'score'")
    if isinstance(references, (str, bytes)) or not isinstance(references, Sequence):
        raise ValueError("references must be a sequence of ReferenceSample values")
    if not references:
        raise ValueError("at least one reference is required")
    if not isinstance(target, TargetSample):
        raise ValueError("target must be a TargetSample")

    target_raw, target_raw_grid, target_hw = _grid_tokens(target.features, "target features")
    if target.debiased_features is not None:
        target_debiased, _target_debiased_grid, debiased_hw = _grid_tokens(
            target.debiased_features, "target debiased features"
        )
        if debiased_hw != target_hw:
            raise ValueError("target debiased feature grid differs from its raw grid")
    else:
        target_debiased = None
    if feature_view == "debiased" and target_debiased is None:
        raise ValueError("debiased feature view requires target debiased_features")

    valid_samples: list[ReferenceSample] = []
    removed: list[dict[str, Any]] = []
    for sample in references:
        if not isinstance(sample, ReferenceSample):
            raise ValueError("references must hold ReferenceSample values")
        support = sample.support
        if isinstance(support, ReferenceSupport) and support.status == "invalid_reference":
            removed.append(
                {
                    "reference_id": sample.reference_id,
                    "status": support.status,
                    "reason": support.reason,
                }
            )
            continue
        valid_samples.append(sample)
    if not valid_samples:
        details = "; ".join(
            f"{item['reference_id']}: {item['reason']}" for item in removed
        )
        raise InvalidReferenceError(
            "no valid reference remains"
            + (f" ({details})" if details else "")
        )

    prepared: list[dict[str, Any]] = []
    channels: int | None = None
    for sample in valid_samples:
        raw_tokens, raw_grid, reference_hw = _grid_tokens(
            sample.features, f"reference {sample.reference_id!r} features"
        )
        if channels is None:
            channels = int(raw_grid.shape[0])
        elif channels != int(raw_grid.shape[0]):
            raise ValueError("reference feature channel widths disagree")
        debiased_tokens = None
        if feature_view == "debiased":
            if sample.debiased_features is None:
                raise ValueError(
                    f"debiased feature view requires debiased_features for {sample.reference_id!r}"
                )
            debiased_tokens, debiased_grid, debiased_hw = _grid_tokens(
                sample.debiased_features,
                f"reference {sample.reference_id!r} debiased features",
            )
            if debiased_hw != reference_hw:
                raise ValueError(
                    f"reference {sample.reference_id!r} debiased grid differs from raw grid"
                )
        active = debiased_tokens if feature_view == "debiased" else raw_tokens
        assert active is not None
        support_flat = _support_mask(sample, reference_hw)
        prepared.append(
            {
                "sample": sample,
                "raw": raw_tokens,
                "active": active,
                "support": support_flat,
                "grid_hw": reference_hw,
            }
        )
    if channels != int(target_raw.shape[1]):
        raise ValueError("target feature channel width disagrees with references")
    target_active = target_debiased if feature_view == "debiased" else target_raw
    assert target_active is not None

    per_reference_means: list[torch.Tensor] = []
    for entry in prepared:
        active = entry["active"]
        selected = active[entry["support"]]
        if int(selected.shape[0]) == 0:
            raise ValueError(
                f"reference {entry['sample'].reference_id!r} support has no foreground tokens"
            )
        per_reference_means.append(selected.mean(dim=0))
    means = torch.stack(per_reference_means, dim=0)

    if fusion_mode == "prototype":
        reference_prototype = F.normalize(
            means.mean(dim=0), p=2, dim=-1, eps=1e-12
        )
        forward_map = target_active @ reference_prototype
        per_reference_maps = None
    else:
        normalized_prototypes = F.normalize(means, p=2, dim=-1, eps=1e-12)
        per_reference_maps = target_active @ normalized_prototypes.transpose(0, 1)
        forward_map = per_reference_maps.mean(dim=1)
    forward_positive = forward_map > 0
    forward_fallback = False
    forward_quantile: float | None = None
    forward_threshold = 0.0
    if not bool(forward_positive.any()):
        forward_fallback = True
        quantile_tensor = torch.quantile(forward_map, TWO_SIDED_QUANTILE)
        forward_quantile = float(quantile_tensor.item())
        forward_threshold = forward_quantile
        forward_positive = forward_map > quantile_tensor

    votes = torch.zeros(int(target_active.shape[0]), dtype=torch.int32)
    for entry in prepared:
        similarity = entry["active"] @ target_active.transpose(0, 1)
        nearest = similarity.argmax(dim=0)
        votes += entry["support"][nearest].to(torch.int32)
    majority = (len(prepared) + 1) // 2
    backward_positive = votes >= majority
    candidate_flat = forward_positive & backward_positive
    forward_grid = forward_positive.reshape(target_hw)
    backward_grid = backward_positive.reshape(target_hw)
    candidate_grid = candidate_flat.reshape(target_hw)
    method = _method_identity(fusion_mode)
    reference_ids = tuple(entry["sample"].reference_id for entry in prepared)
    removed_tuple = tuple(removed)

    diagnostics: dict[str, Any] = {
        "forward_fallback": forward_fallback,
        "forward_quantile": forward_quantile,
        "forward_threshold": float(forward_threshold),
        "backward_vote_majority": int(majority),
        "reference_count": len(prepared),
        "prototype_order": list(reference_ids),
        "tau": TAU,
        "distance_threshold": DISTANCE_THRESHOLD,
        "merge_threshold": MERGE_THRESHOLD,
        "feature_view": feature_view,
        "fusion_mode": fusion_mode,
        "removed_invalid_references": [dict(item) for item in removed],
    }
    if not bool(candidate_flat.any()):
        empty = torch.zeros(target_hw, dtype=torch.bool)
        return ExemplarMaskResult(
            final_mask=empty,
            candidate_support=candidate_grid,
            forward_support=forward_grid,
            backward_support=backward_grid,
            cluster_labels=None,
            cluster_scores={},
            seed_cluster=None,
            accepted_clusters=(),
            score=None,
            score_basis=None,
            status="not_found",
            fallback=False,
            fallback_reason=None,
            feature_view=feature_view,
            fusion_mode=fusion_mode,
            method=method,
            reference_ids=reference_ids,
            removed_invalid_references=removed_tuple,
            diagnostics=diagnostics,
        )

    from sklearn.cluster import AgglomerativeClustering

    if int(target_raw.shape[0]) < 2:
        labels_np = np.zeros(int(target_raw.shape[0]), dtype=np.int64)
    else:
        cosine = (target_raw @ target_raw.transpose(0, 1)).clamp(-1.0, 1.0)
        distances = (1.0 - cosine).detach().cpu().numpy()
        labels_np = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=float(DISTANCE_THRESHOLD),
        ).fit_predict(distances)
    labels = torch.as_tensor(labels_np, dtype=torch.int64)
    cluster_count = int(labels.max().item()) + 1 if labels.numel() else 0
    matched_mask = candidate_flat & (labels >= 0)
    if not bool(matched_mask.any()):
        cluster_scores = {}
        return ExemplarMaskResult(
            final_mask=candidate_grid.clone(),
            candidate_support=candidate_grid,
            forward_support=forward_grid,
            backward_support=backward_grid,
            cluster_labels=labels.reshape(target_hw),
            cluster_scores=cluster_scores,
            seed_cluster=None,
            accepted_clusters=(),
            score=None,
            score_basis="candidate-support-fallback",
            status="found",
            fallback=True,
            fallback_reason="no-matched-cluster",
            feature_view=feature_view,
            fusion_mode=fusion_mode,
            method=method,
            reference_ids=reference_ids,
            removed_invalid_references=removed_tuple,
            diagnostics={**diagnostics, "fallback_reason": "no-matched-cluster"},
        )

    active_prototypes = _cluster_prototypes(
        target_active, labels, cluster_count
    )
    raw_prototypes = _cluster_prototypes(target_raw, labels, cluster_count)
    matched_ids = [
        index
        for index in range(cluster_count)
        if bool((labels[matched_mask] == index).any())
    ]
    all_counts = torch.bincount(labels, minlength=cluster_count).to(
        dtype=forward_map.dtype
    )
    matched_counts = torch.bincount(labels[matched_mask], minlength=cluster_count).to(
        dtype=forward_map.dtype
    )
    area_weights = torch.zeros(cluster_count, dtype=forward_map.dtype)
    for index in matched_ids:
        if float(all_counts[index]) > 0:
            area_weights[index] = matched_counts[index] / all_counts[index]

    fg_sim_tokens = forward_map
    cross_sim = torch.zeros(cluster_count, dtype=forward_map.dtype)
    for index in range(cluster_count):
        selected = labels == index
        if bool(selected.any()):
            cross_sim[index] = fg_sim_tokens[selected].mean()

    if fusion_mode == "prototype":
        matched_scores = active_prototypes[matched_ids] @ reference_prototype
        seed_offset = int(torch.argmax(matched_scores).item())
    else:
        seed_offset = int(torch.argmax(cross_sim[matched_ids]).item())
    seed_cluster = matched_ids[seed_offset]

    intra_sim = raw_prototypes @ raw_prototypes[seed_cluster]
    area_weights[seed_cluster] = 1.0
    combined = cross_sim * intra_sim * area_weights
    accepted_mask = combined > MERGE_THRESHOLD
    valid_tokens = labels >= 0
    final_flat = torch.zeros(int(labels.shape[0]), dtype=torch.bool)
    final_flat[valid_tokens] = accepted_mask[labels[valid_tokens]]
    final_grid = final_flat.reshape(target_hw)
    accepted_ids = [
        index for index in range(cluster_count) if bool(accepted_mask[index])
    ]
    cluster_scores: dict[int, dict[str, float]] = {}
    for index in range(cluster_count):
        cluster_scores[index] = {
            "cross": float(cross_sim[index].item()),
            "intra": float(intra_sim[index].item()),
            "area": float(area_weights[index].item()),
            "combined": float(combined[index].item()),
        }
    if bool(final_grid.any()):
        score: float | None = float(combined[accepted_mask].max().item())
        score_basis: str | None = "max-accepted-cluster-combined"
        status = "found"
    else:
        score = None
        score_basis = None
        status = "not_found"
    diagnostics = {
        **diagnostics,
        "seed_cluster": int(seed_cluster),
        "accepted_clusters": list(accepted_ids),
        "cluster_count": cluster_count,
        "matched_clusters": [int(index) for index in matched_ids],
    }
    return ExemplarMaskResult(
        final_mask=final_grid,
        candidate_support=candidate_grid,
        forward_support=forward_grid,
        backward_support=backward_grid,
        cluster_labels=labels.reshape(target_hw),
        cluster_scores=cluster_scores,
        seed_cluster=int(seed_cluster),
        accepted_clusters=tuple(accepted_ids),
        score=score,
        score_basis=score_basis,
        status=status,
        fallback=False,
        fallback_reason=None,
        feature_view=feature_view,
        fusion_mode=fusion_mode,
        method=method,
        reference_ids=reference_ids,
        removed_invalid_references=removed_tuple,
        diagnostics=diagnostics,
    )


def finalize_feature_mask(
    mask: torch.Tensor, *, view_hw: tuple[int, int]
) -> torch.Tensor:
    """Bilinear feature-grid finalization with strict ``> 0.5`` thresholding."""
    if not isinstance(mask, torch.Tensor) or mask.ndim != 2:
        raise ValueError("feature mask must be a 2-D tensor")
    if mask.dtype != torch.bool:
        raise ValueError("feature mask must be Boolean")
    if not isinstance(view_hw, (tuple, list)) or len(view_hw) != 2:
        raise ValueError("view_hw must be a pair of positive integers")
    heights = []
    for value in view_hw:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("view_hw must be a pair of positive integers")
        heights.append(int(value))
    view_h, view_w = heights
    if (int(mask.shape[0]), int(mask.shape[1])) == (view_h, view_w):
        return mask.clone()
    upsampled = F.interpolate(
        mask.float().view(1, 1, int(mask.shape[0]), int(mask.shape[1])),
        size=(view_h, view_w),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    return upsampled > 0.5
