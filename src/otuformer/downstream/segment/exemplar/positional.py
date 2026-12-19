"""Positional debiasing basis and its versioned artifact.

The basis is the subspace spanned by position alone, estimated from the shared
general spatial-feature module on the ImageNet-normalized zero image. Raw
features remain canonical; the debiased view is an explicit derived projection.
"""

from __future__ import annotations

import io
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ....constants import IMAGENET_MEAN, IMAGENET_STD
from ....vision.spatial_fusion import (
    SpatialFusion,
    SpatialFusionRecipe,
    fusion_output_channels,
)
from ..model_io import validate_segment_feature

__all__ = [
    "POSITIONAL_BASIS_SCHEMA_VERSION",
    "ZERO_INPUT_RULE",
    "SVD_METHOD",
    "PositionalBasis",
    "SpatialFeatureModule",
    "basis_feature_identity",
    "build_positional_basis",
    "numerical_rank",
    "normalized_zero_input",
    "normalize_spatial_features",
    "apply_positional_view",
    "write_basis",
    "load_basis",
]

POSITIONAL_BASIS_SCHEMA_VERSION = "otuformer.exemplar.positional-basis.v1"
ZERO_INPUT_RULE = "imagenet-normalized-zero-rgb01-v1"
SVD_METHOD = "torch.linalg.svd"
_FIXED_AGGREGATIONS = ("per-layer", "mean", "concat")
_METADATA_KEYS = frozenset(
    {
        "schema_version",
        "checkpoint_sha256",
        "branch",
        "feature_identity",
        "feature_recipe",
        "input_hw",
        "grid_hw",
        "channels",
        "positions",
        "source_snapshot",
        "zero_input",
        "svd",
        "numerical_rank",
        "numerical_rank_tolerance",
        "candidate_ranks",
    }
)
_NPZ_KEYS = frozenset({"vectors", "singular_values", "metadata"})


def _canonical_json(value: Any) -> Any:
    """Return plain JSON data, rejecting non-finite and non-encodable values."""
    try:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return json.loads(text)
    except (TypeError, ValueError) as exc:
        raise ValueError("basis metadata must contain finite JSON values") from exc


def _image_hw(image_size: Any) -> tuple[int, int]:
    if isinstance(image_size, bool):
        raise ValueError("image_size must be a positive integer or a pair")
    if isinstance(image_size, int):
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        return (int(image_size), int(image_size))
    if isinstance(image_size, (list, tuple)) and len(image_size) == 2:
        values = []
        for value in image_size:
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("image_size entries must be positive integers")
            values.append(int(value))
        return (values[0], values[1])
    raise ValueError("image_size must be a positive integer or a pair")


def normalized_zero_input(
    image_size: int | tuple[int, int],
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """The official INSID3 ImageNet-normalized zero input tensor ``(1,3,H,W)``.

    The tensor is built directly at the feature-module input boundary; it is
    never passed through RGB conversion/preprocessing that would alter values.
    """
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("positional basis input dtype must be float32 or float64")
    height, width = _image_hw(image_size)
    mean = torch.tensor(IMAGENET_MEAN, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=dtype).view(1, 3, 1, 1)
    zero = torch.zeros((1, 3, height, width), dtype=dtype)
    return zero.sub(mean).div(std)


def normalize_spatial_features(
    features: torch.Tensor,
    *,
    dim: int = -1,
    epsilon: float = 1e-12,
) -> torch.Tensor:
    """L2-normalize each spatial feature vector along the channel axis."""
    if not isinstance(features, torch.Tensor):
        raise ValueError("spatial features must be a torch Tensor")
    if features.numel() == 0:
        raise ValueError("spatial features must be non-empty")
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not math.isfinite(float(epsilon))
        or float(epsilon) <= 0.0
    ):
        raise ValueError("feature normalization epsilon must be finite and positive")
    if not bool(torch.isfinite(features).all()):
        raise ValueError("spatial features contain non-finite values")
    return F.normalize(features, p=2, dim=dim, eps=float(epsilon))


def _eps_for_dtype(dtype: torch.dtype) -> float:
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("SVD dtype must be torch.float32 or torch.float64")
    return float(torch.finfo(dtype).eps)


def _rank_from_singular_values(
    singular_values: Sequence[float], channels: int, positions: int, dtype: torch.dtype
) -> tuple[int, float, float]:
    values = [float(value) for value in singular_values]
    if not values:
        return (0, 0.0, 0.0)
    sigma_max = values[0]
    tolerance = max(int(channels), int(positions)) * _eps_for_dtype(dtype) * sigma_max
    rank = sum(1 for value in values if value > tolerance)
    return (rank, tolerance, sigma_max)


def numerical_rank(
    centered_matrix: torch.Tensor | np.ndarray, *, dtype: torch.dtype
) -> int:
    """Numerical rank of a centered feature matrix with the recorded tolerance.

    ``tol = max(D, P) * eps(dtype) * sigma_max`` and singular values strictly
    greater than ``tol`` are counted.
    """
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("SVD dtype must be torch.float32 or torch.float64")
    matrix = centered_matrix if isinstance(centered_matrix, torch.Tensor) else torch.as_tensor(centered_matrix)
    if matrix.ndim != 2:
        raise ValueError("centered feature matrix must be 2-D")
    if min(int(matrix.shape[0]), int(matrix.shape[1])) <= 0:
        raise ValueError("centered feature matrix must be non-empty")
    if not bool(torch.isfinite(matrix).all()):
        raise ValueError("centered feature matrix contains non-finite values")
    typed = matrix.detach().to(dtype=dtype, device="cpu")
    if not bool(torch.isfinite(typed).all()):
        raise ValueError("centered feature matrix overflows the SVD dtype")
    try:
        singular_values = torch.linalg.svdvals(typed)
    except RuntimeError as exc:  # pragma: no cover - defensive
        raise ValueError(f"cannot compute singular values: {exc}") from exc
    rank, _tol, _sigma_max = _rank_from_singular_values(
        singular_values.tolist(), int(typed.shape[0]), int(typed.shape[1]), dtype
    )
    return int(rank)


def _candidate_ranks(channels: int, numerical_rank_value: int) -> tuple[int, ...]:
    raw = (500, channels // 8, channels // 4, channels // 2)
    legal = sorted(
        {
            int(value)
            for value in raw
            if isinstance(value, int)
            and value > 0
            and value < channels
            and value <= numerical_rank_value
        }
    )
    return tuple(legal)


def basis_feature_identity(
    feature_identity: Mapping[str, Any], feature_recipe: Mapping[str, Any]
) -> dict[str, Any]:
    """Canonical comparable identity bound into a positional-basis artifact."""
    return {
        "feature_identity": _canonical_json(dict(feature_identity)),
        "feature_recipe": _canonical_json(dict(feature_recipe)),
    }


class SpatialFeatureModule:
    """One shared spatial feature source with its fixed single-stage recipe.

    Only the fixed ``per-layer``/``mean``/``concat`` single-stage aggregation is
    accepted; learned, weighted-sum, same-grid and multi-scale fusion are
    rejected. This binds the shared feature reading and output contract without
    adding a second encoder path.
    """

    def __init__(self, source: Any, recipe: SpatialFusionRecipe) -> None:
        if not getattr(source, "online", False):
            raise ValueError("positional basis requires an online checkpoint source")
        if not isinstance(recipe, SpatialFusionRecipe):
            raise ValueError("spatial feature module needs a SpatialFusionRecipe")
        if recipe.kind != "single-stage":
            raise ValueError(
                f"feature fusion {recipe.kind!r} is unsupported; only single-stage is supported"
            )
        if recipe.aggregation == "weighted-sum":
            raise ValueError(
                "feature aggregation 'weighted-sum' is unsupported; never fit fusion weights"
            )
        if recipe.aggregation not in _FIXED_AGGREGATIONS:
            raise ValueError(
                f"feature aggregation {recipe.aggregation!r} is unsupported; "
                f"expected one of {_FIXED_AGGREGATIONS}"
            )
        layers = tuple(str(path) for path in getattr(source, "layers", ()))
        widths = tuple(int(value) for value in getattr(source, "source_widths", ()))
        if tuple(recipe.layers) != layers:
            raise ValueError("feature recipe layers do not match the shared feature source")
        if tuple(int(value) for value in recipe.source_widths) != widths:
            raise ValueError("feature recipe widths do not match the shared feature source")
        self.source = source
        self.recipe = recipe
        self._fusion = SpatialFusion(recipe)
        self._trace = None

    @property
    def online(self) -> bool:
        return bool(getattr(self.source, "online", False))

    @property
    def identity(self) -> Mapping[str, Any]:
        return dict(self.source.identity)

    @property
    def channels(self) -> int:
        return int(fusion_output_channels(self.recipe))

    @property
    def grid_hw(self) -> tuple[int, int]:
        identity = self.source.identity
        grid = identity.get("grid_hw") if isinstance(identity, Mapping) else None
        if isinstance(grid, (list, tuple)) and len(grid) == 2:
            return (int(grid[0]), int(grid[1]))
        contract = getattr(self.source, "contract", None)
        return (
            int(contract.input_hw[0]) // int(contract.patch_hw[0]),
            int(contract.input_hw[1]) // int(contract.patch_hw[1]),
        )

    @property
    def input_hw(self) -> tuple[int, int]:
        identity = self.source.identity
        size = identity.get("input_hw") if isinstance(identity, Mapping) else None
        if isinstance(size, (list, tuple)) and len(size) == 2:
            return (int(size[0]), int(size[1]))
        contract = getattr(self.source, "contract", None)
        return (int(contract.input_hw[0]), int(contract.input_hw[1]))

    def basis_feature_identity(self) -> dict[str, Any]:
        return basis_feature_identity(self.identity, self.recipe.to_json())

    def _synthetic_trace(self):
        if self._trace is None:
            from PIL import Image

            from ....vision.geometry import apply_geometry, evaluation_view_ops

            height, width = self.input_hw
            canvas = Image.new("RGB", (width, height))
            ops = evaluation_view_ops(canvas, name="whole-specimen-pad", size=height)
            _viewed, trace = apply_geometry(canvas, ops, track=True)
            assert trace is not None
            self._trace = trace
        return self._trace

    def encode_normalized(self, images: torch.Tensor) -> torch.Tensor:
        """Run normalized ``(B,3,H,W)`` tensors through the shared feature module."""
        if not self.online:
            raise ValueError("positional basis requires an online checkpoint source")
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError("normalized feature input must be a batched NCHW tensor")
        if int(images.shape[1]) != 3:
            raise ValueError("normalized feature input must have 3 channels")
        height, width = self.input_hw
        if (int(images.shape[2]), int(images.shape[3])) != (height, width):
            raise ValueError(
                f"normalized feature input is {int(images.shape[2])}x{int(images.shape[3])} "
                f"but the feature contract fixes {height}x{width}"
            )
        if not bool(torch.isfinite(images).all()):
            raise ValueError("normalized feature input contains non-finite values")
        from ..records import PreparedSegmentView, segment_grid_inputs

        trace = self._synthetic_trace()
        grid_hw = self.grid_hw
        coverage = torch.zeros(grid_hw, dtype=torch.float32)
        conservative = torch.ones(grid_hw, dtype=torch.bool)
        views = []
        for index in range(int(images.shape[0])):
            views.append(
                PreparedSegmentView(
                    image_key=f"positional-basis-{index}",
                    rgb=images[index].detach().to(dtype=torch.float32, device="cpu"),
                    trace=trace,
                    coverage=coverage,
                    conservative_valid=conservative,
                    source_rect=(0, 0, width, height),
                )
            )
        with torch.no_grad():
            grids = self.source.encode_views(views, feature_source="block-grid")
            if len(grids) != len(views):
                raise ValueError("shared feature module returned an unexpected grid count")
            per_layer: list[list[torch.Tensor]] = [
                [] for _ in range(len(self.recipe.layers))
            ]
            for grid in grids:
                sources = segment_grid_inputs(grid)
                if len(sources) != len(self.recipe.layers):
                    raise ValueError(
                        "shared feature module produced a different number of layers "
                        "than the fixed recipe"
                    )
                for position, tensor in enumerate(sources):
                    per_layer[position].append(
                        torch.as_tensor(tensor, dtype=torch.float32).detach().cpu()
                    )
            batched = [
                torch.stack(items, dim=0).to(torch.float32) for items in per_layer
            ]
            fused = self._fusion(batched)
        fused = torch.as_tensor(fused)
        if fused.ndim != 4 or int(fused.shape[0]) != len(views) or int(fused.shape[1]) != self.channels:
            raise ValueError("shared feature module returned an unexpected fused shape")
        if not bool(torch.isfinite(fused).all()):
            raise ValueError("shared feature module returned non-finite features")
        return fused.detach().cpu()


@dataclass(frozen=True)
class PositionalBasis:
    """Ordered left singular vectors through the largest legal candidate."""

    vectors: torch.Tensor
    singular_values: torch.Tensor
    numerical_rank: int
    candidates: tuple[int, ...]
    metadata: Mapping[str, Any]

    @property
    def channels(self) -> int:
        return int(self.metadata["channels"])

    @property
    def positions(self) -> int:
        return int(self.metadata["positions"])

    @property
    def max_candidate(self) -> int:
        return int(max(self.candidates))

    def identity(self) -> dict[str, Any]:
        return basis_feature_identity(
            self.metadata["feature_identity"], self.metadata["feature_recipe"]
        )


def _validate_source_identity(
    source: Any, *, image_size: int | tuple[int, int]
) -> tuple[dict[str, Any], SpatialFusionRecipe, tuple[int, int], tuple[int, int]]:
    if not getattr(source, "online", False):
        raise ValueError("positional basis requires an online checkpoint source")
    try:
        identity = validate_segment_feature(source.identity)
    except ValueError as exc:
        raise ValueError(f"shared feature identity is invalid: {exc}") from exc
    raw_recipe = getattr(source, "recipe", None)
    if raw_recipe is None:
        raise ValueError("positional basis source must expose a feature recipe")
    if hasattr(raw_recipe, "to_json"):
        recipe_payload = raw_recipe.to_json()
    elif isinstance(raw_recipe, Mapping):
        recipe_payload = dict(raw_recipe)
    else:
        raise ValueError("positional basis source must expose a feature recipe")
    try:
        recipe = SpatialFusionRecipe.from_json(_canonical_json(recipe_payload))
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"feature recipe is invalid: {exc}") from exc
    if recipe.kind != "single-stage":
        raise ValueError(
            f"feature fusion {recipe.kind!r} is unsupported; only single-stage is supported"
        )
    if recipe.aggregation == "weighted-sum":
        raise ValueError(
            "feature aggregation 'weighted-sum' is unsupported; never fit fusion weights"
        )
    if recipe.aggregation not in _FIXED_AGGREGATIONS:
        raise ValueError(
            f"feature aggregation {recipe.aggregation!r} is unsupported; "
            f"expected one of {_FIXED_AGGREGATIONS}"
        )
    if tuple(recipe.layers) != tuple(identity["layers"]):
        raise ValueError("feature recipe layers do not match the feature identity")
    if tuple(int(value) for value in recipe.source_widths) != tuple(
        int(value) for value in identity["source_widths"]
    ):
        raise ValueError("feature recipe widths do not match the feature identity")
    if identity["mode"] != "checkpoint" or identity["product_id"] is not None:
        raise ValueError("positional basis requires an online checkpoint feature identity")
    input_hw = (int(identity["input_hw"][0]), int(identity["input_hw"][1]))
    grid_hw = (int(identity["grid_hw"][0]), int(identity["grid_hw"][1]))
    resolved_size = _image_hw(image_size)
    if resolved_size != input_hw:
        raise ValueError(
            f"requested image_size {resolved_size} disagrees with the feature contract "
            f"{input_hw}"
        )
    if hasattr(source, "channels") and int(source.channels) != int(fusion_output_channels(recipe)):
        raise ValueError("source channel width disagrees with the fixed recipe")
    if hasattr(source, "grid_hw") and tuple(int(value) for value in source.grid_hw) != grid_hw:
        raise ValueError("source grid disagrees with the feature identity")
    return identity, recipe, input_hw, grid_hw


def build_positional_basis(
    source: Any, *, image_size: int | tuple[int, int]
) -> PositionalBasis:
    """Estimate one positional basis from the shared spatial feature module.

    The source must expose the shared online feature contract and
    ``encode_normalized(images)`` returning the raw (un-debiased) spatial
    feature grid.
    """
    identity, recipe, input_hw, grid_hw = _validate_source_identity(
        source, image_size=image_size
    )
    channels = int(fusion_output_channels(recipe))
    positions = int(grid_hw[0]) * int(grid_hw[1])
    zero = normalized_zero_input(input_hw, dtype=torch.float32)
    features = source.encode_normalized(zero)
    if not isinstance(features, torch.Tensor):
        features = torch.as_tensor(features)
    if features.ndim == 3:
        features = features.unsqueeze(0)
    if features.ndim != 4 or int(features.shape[0]) != 1:
        raise ValueError("shared feature module must return one NCHW feature grid")
    if not features.is_floating_point() or features.dtype not in (
        torch.float32,
        torch.float64,
    ):
        raise ValueError("shared feature module must return float32 or float64 features")
    if not bool(torch.isfinite(features).all()):
        raise ValueError("shared feature module returned non-finite features")
    if int(features.shape[1]) != channels:
        raise ValueError(
            f"feature width {int(features.shape[1])} disagrees with recipe width {channels}"
        )
    if (int(features.shape[2]), int(features.shape[3])) != grid_hw:
        raise ValueError(
            f"feature grid {tuple(features.shape[2:])} disagrees with contract {grid_hw}"
        )
    svd_dtype = features.dtype
    flat = features[0].detach().to(dtype=svd_dtype, device="cpu").reshape(channels, positions)
    # Official INSID3: per-position L2 normalization over channels, then center
    # each channel over positions.
    normalized = F.normalize(flat, p=2, dim=0, eps=1e-12)
    centered = normalized - normalized.mean(dim=1, keepdim=True)
    if not bool(torch.isfinite(centered).all()):
        raise ValueError("centered positional matrix contains non-finite values")
    try:
        u, singular, _vh = torch.linalg.svd(centered, full_matrices=False)
    except RuntimeError as exc:  # pragma: no cover - defensive
        raise ValueError(f"cannot compute positional SVD: {exc}") from exc
    rank, tolerance, sigma_max = _rank_from_singular_values(
        singular.tolist(), channels, positions, svd_dtype
    )
    candidates = _candidate_ranks(channels, rank)
    if not candidates:
        raise ValueError(
            "no legal positional basis rank candidate is available for "
            f"D={channels}, P={positions}, numerical_rank={rank}"
        )
    max_candidate = candidates[-1]
    vectors = u[:, :max_candidate].detach().to(dtype=svd_dtype, device="cpu").contiguous()
    if not bool(torch.isfinite(vectors).all()):
        raise ValueError("positional basis vectors are non-finite")
    metadata = _canonical_json(
        {
            "schema_version": POSITIONAL_BASIS_SCHEMA_VERSION,
            "checkpoint_sha256": str(identity["checkpoint_sha256"]),
            "branch": str(identity["branch"]),
            "feature_identity": identity,
            "feature_recipe": recipe.to_json(),
            "input_hw": [int(input_hw[0]), int(input_hw[1])],
            "grid_hw": [int(grid_hw[0]), int(grid_hw[1])],
            "channels": channels,
            "positions": positions,
            "source_snapshot": {
                "mode": str(identity["mode"]),
                "checkpoint_sha256": str(identity["checkpoint_sha256"]),
                "branch": str(identity["branch"]),
                "model_name": str(identity["model_name"]),
            },
            "zero_input": {
                "rule": ZERO_INPUT_RULE,
                "rgb": [0, 0, 0],
                "mean": list(IMAGENET_MEAN),
                "std": list(IMAGENET_STD),
            },
            "svd": {
                "method": SVD_METHOD,
                "dtype": "float32" if svd_dtype == torch.float32 else "float64",
                "full_matrices": False,
            },
            "numerical_rank": int(rank),
            "numerical_rank_tolerance": {
                "formula": "max(D,P)*eps(dtype)*sigma_max",
                "epsilon": _eps_for_dtype(svd_dtype),
                "sigma_max": float(sigma_max),
                "value": float(tolerance),
            },
            "candidate_ranks": [int(value) for value in candidates],
        }
    )
    return PositionalBasis(
        vectors=vectors,
        singular_values=singular.detach().to(dtype=svd_dtype, device="cpu").contiguous(),
        numerical_rank=int(rank),
        candidates=tuple(candidates),
        metadata=metadata,
    )


def apply_positional_view(
    features: torch.Tensor, basis: PositionalBasis, *, rank: int
) -> torch.Tensor:
    """Normalize raw features, project off the basis and normalize again.

    ``features`` carry channels in the last dimension. The first ``rank`` basis
    columns define the removed positional subspace.
    """
    if not isinstance(basis, PositionalBasis):
        raise ValueError("positional view needs a PositionalBasis")
    if isinstance(rank, bool) or not isinstance(rank, int):
        raise ValueError("basis rank must be an integer")
    if rank not in basis.candidates:
        raise ValueError(
            f"basis rank {rank} is not a legal candidate {list(basis.candidates)}"
        )
    if not isinstance(features, torch.Tensor):
        raise ValueError("features must be a torch Tensor")
    if features.ndim < 1 or int(features.shape[-1]) != basis.channels:
        raise ValueError("feature channel dimension does not match the basis")
    columns = basis.vectors[:, :rank].to(device=features.device, dtype=features.dtype)
    normalized = normalize_spatial_features(features, dim=-1)
    projected = normalized - (normalized @ columns) @ columns.transpose(0, 1)
    return normalize_spatial_features(projected, dim=-1)


def _reject_symlinks(path: Path) -> None:
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"positional basis artifact path must not use symlinks: {path}")


def _checked_artifact_path(path: str | os.PathLike[str], *, must_exist: bool) -> Path:
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError("positional basis artifact path must be a path")
    raw = Path(path).expanduser()
    if not str(raw) or raw.name in ("", ".", ".."):
        raise ValueError("positional basis artifact path is empty or a directory")
    if ".." in raw.parts:
        raise ValueError("positional basis artifact path must not use '..'")
    lexical = Path(os.path.normpath(str(raw) if raw.is_absolute() else os.path.abspath(raw)))
    _reject_symlinks(lexical)
    parent = lexical.parent
    if not parent.exists() or not parent.is_dir() or parent.is_symlink():
        raise ValueError(f"positional basis artifact parent must exist and not be a symlink: {parent}")
    if must_exist:
        if not lexical.exists() or lexical.is_symlink() or not lexical.is_file():
            raise ValueError(f"positional basis artifact is not a readable file: {lexical}")
    elif lexical.exists() and (lexical.is_symlink() or not lexical.is_file()):
        raise ValueError(f"positional basis artifact destination is not a regular file: {lexical}")
    return lexical


def _validate_payload(
    metadata: Mapping[str, Any], vectors: np.ndarray, singular_values: np.ndarray
) -> SpatialFusionRecipe:
    if set(metadata) != _METADATA_KEYS:
        missing = sorted(_METADATA_KEYS - set(metadata))
        unknown = sorted(set(metadata) - _METADATA_KEYS)
        raise ValueError(
            "positional basis metadata does not match the current schema"
            + (f"; missing {missing}" if missing else "")
            + (f"; unknown {unknown}" if unknown else "")
        )
    if metadata.get("schema_version") != POSITIONAL_BASIS_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported positional basis schema_version {metadata.get('schema_version')!r}; "
            f"expected {POSITIONAL_BASIS_SCHEMA_VERSION!r}"
        )
    try:
        identity = validate_segment_feature(metadata["feature_identity"])
    except ValueError as exc:
        raise ValueError(f"positional basis feature identity is invalid: {exc}") from exc
    if identity["mode"] != "checkpoint" or identity["product_id"] is not None:
        raise ValueError("positional basis artifact must bind an online checkpoint feature identity")
    try:
        recipe = SpatialFusionRecipe.from_json(metadata["feature_recipe"])
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"positional basis feature recipe is invalid: {exc}") from exc
    if recipe.kind != "single-stage" or recipe.aggregation not in _FIXED_AGGREGATIONS:
        raise ValueError("positional basis artifact uses an unsupported feature recipe")
    if tuple(recipe.layers) != tuple(identity["layers"]):
        raise ValueError("positional basis recipe layers disagree with feature identity")
    if tuple(int(value) for value in recipe.source_widths) != tuple(
        int(value) for value in identity["source_widths"]
    ):
        raise ValueError("positional basis recipe widths disagree with feature identity")
    if metadata.get("checkpoint_sha256") != identity["checkpoint_sha256"]:
        raise ValueError("positional basis checkpoint_sha256 disagrees with feature identity")
    if metadata.get("branch") != identity["branch"]:
        raise ValueError("positional basis branch disagrees with feature identity")
    input_hw = _pair(metadata.get("input_hw"), "input_hw")
    grid_hw = _pair(metadata.get("grid_hw"), "grid_hw")
    if input_hw != tuple(int(value) for value in identity["input_hw"]):
        raise ValueError("positional basis input_hw disagrees with feature identity")
    if grid_hw != tuple(int(value) for value in identity["grid_hw"]):
        raise ValueError("positional basis grid_hw disagrees with feature identity")
    channels = _positive_int(metadata.get("channels"), "channels")
    if channels != int(fusion_output_channels(recipe)):
        raise ValueError("positional basis channels disagree with the feature recipe")
    positions = _positive_int(metadata.get("positions"), "positions")
    if positions != int(grid_hw[0]) * int(grid_hw[1]):
        raise ValueError("positional basis positions do not match grid_hw")
    snapshot = metadata.get("source_snapshot")
    if not isinstance(snapshot, Mapping):
        raise ValueError("positional basis source_snapshot must be a mapping")
    if snapshot.get("mode") != "checkpoint" or snapshot.get("checkpoint_sha256") != identity["checkpoint_sha256"] or snapshot.get("branch") != identity["branch"]:
        raise ValueError("positional basis source_snapshot disagrees with feature identity")
    zero_input = metadata.get("zero_input")
    if not isinstance(zero_input, Mapping) or set(zero_input) != {"rule", "rgb", "mean", "std"}:
        raise ValueError("positional basis zero_input record is malformed")
    if zero_input.get("rule") != ZERO_INPUT_RULE:
        raise ValueError("positional basis zero_input rule is unsupported")
    if zero_input.get("rgb") != [0, 0, 0] or zero_input.get("mean") != list(IMAGENET_MEAN) or zero_input.get("std") != list(IMAGENET_STD):
        raise ValueError("positional basis zero_input normalization disagrees with ImageNet settings")
    svd = metadata.get("svd")
    if not isinstance(svd, Mapping) or set(svd) != {"method", "dtype", "full_matrices"}:
        raise ValueError("positional basis SVD record is malformed")
    if svd.get("method") != SVD_METHOD or svd.get("full_matrices") is not False:
        raise ValueError("positional basis SVD settings are unsupported")
    dtype_name = svd.get("dtype")
    if dtype_name not in ("float32", "float64"):
        raise ValueError("positional basis SVD dtype must be float32 or float64")
    expected_dtype = np.float32 if dtype_name == "float32" else np.float64
    torch_dtype = torch.float32 if dtype_name == "float32" else torch.float64
    if not isinstance(vectors, np.ndarray) or vectors.dtype != np.dtype(expected_dtype):
        raise ValueError("positional basis vectors dtype disagrees with SVD metadata")
    if not isinstance(singular_values, np.ndarray) or singular_values.dtype != np.dtype(expected_dtype):
        raise ValueError("positional basis singular_values dtype disagrees with SVD metadata")
    rank = metadata.get("numerical_rank")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
        raise ValueError("positional basis numerical_rank must be a nonnegative integer")
    if singular_values.ndim != 1 or int(singular_values.size) != min(channels, positions):
        raise ValueError("positional basis singular_values shape is invalid")
    if not bool(np.isfinite(singular_values).all()) or bool((singular_values < 0).any()):
        raise ValueError("positional basis singular_values must be finite and nonnegative")
    if int(singular_values.size) > 1 and bool((np.diff(singular_values) > 0).any()):
        raise ValueError("positional basis singular_values must be nonincreasing")
    computed_rank, computed_tolerance, computed_sigma_max = _rank_from_singular_values(
        [float(value) for value in singular_values], channels, positions, torch_dtype
    )
    if int(rank) != computed_rank:
        raise ValueError("positional basis numerical_rank disagrees with its singular values")
    tolerance_record = metadata.get("numerical_rank_tolerance")
    if not isinstance(tolerance_record, Mapping) or set(tolerance_record) != {
        "formula",
        "epsilon",
        "sigma_max",
        "value",
    }:
        raise ValueError("positional basis numerical_rank_tolerance record is malformed")
    if tolerance_record.get("formula") != "max(D,P)*eps(dtype)*sigma_max":
        raise ValueError("positional basis tolerance formula is unsupported")
    if not _close(tolerance_record.get("epsilon"), _eps_for_dtype(torch_dtype)):
        raise ValueError("positional basis tolerance epsilon disagrees with the SVD dtype")
    if not _close(tolerance_record.get("sigma_max"), computed_sigma_max):
        raise ValueError("positional basis tolerance sigma_max disagrees with singular values")
    if not _close(tolerance_record.get("value"), computed_tolerance):
        raise ValueError("positional basis tolerance disagrees with its formula")
    raw_candidates = metadata.get("candidate_ranks")
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise ValueError("positional basis candidate_ranks must be a non-empty list")
    candidates = []
    for value in raw_candidates:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("positional basis candidate ranks must be positive integers")
        candidates.append(value)
    expected_candidates = list(_candidate_ranks(channels, int(rank)))
    if candidates != expected_candidates:
        raise ValueError(
            "positional basis candidate_ranks are not the complete legal candidate set"
        )
    max_candidate = candidates[-1]
    if vectors.ndim != 2 or tuple(int(value) for value in vectors.shape) != (channels, max_candidate):
        raise ValueError("positional basis vectors shape is invalid")
    if not bool(np.isfinite(vectors).all()):
        raise ValueError("positional basis vectors must be finite")
    gram = vectors.T @ vectors
    deviation = float(np.max(np.abs(gram - np.eye(max_candidate, dtype=vectors.dtype))))
    ortho_tol = 1e-8 if expected_dtype == np.float64 else 1e-4
    if not math.isfinite(deviation) or deviation > ortho_tol:
        raise ValueError("positional basis vectors are not orthonormal")
    return recipe


def _close(value: Any, expected: float) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if not math.isfinite(float(value)):
        return False
    return math.isclose(float(value), float(expected), rel_tol=1e-9, abs_tol=1e-12)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"positional basis {name} must be a positive integer")
    return int(value)


def _pair(value: Any, name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"positional basis {name} must be a pair")
    return (_positive_int(value[0], name), _positive_int(value[1], name))


def _metadata_bytes(metadata: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(
            metadata, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("positional basis metadata must contain finite JSON values") from exc


def write_basis(path: str | os.PathLike[str], basis: PositionalBasis) -> None:
    """Atomically publish one positional-basis NPZ artifact."""
    if not isinstance(basis, PositionalBasis):
        raise ValueError("write_basis needs a PositionalBasis")
    metadata = _canonical_json(dict(basis.metadata))
    vectors = basis.vectors.detach().cpu().numpy()
    singular_values = basis.singular_values.detach().cpu().numpy()
    _validate_payload(metadata, vectors, singular_values)
    destination = _checked_artifact_path(path, must_exist=False)
    metadata_array = np.array(
        json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    )
    buffer = io.BytesIO()
    np.savez(
        buffer,
        vectors=vectors,
        singular_values=singular_values,
        metadata=metadata_array,
    )
    data = buffer.getvalue()
    parent = destination.parent
    expected_parent = parent.resolve()
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if temporary.is_symlink() or temporary.resolve().parent != expected_parent:
            raise ValueError("positional basis temporary file escaped its destination directory")
        _reject_symlinks(destination)
        if destination.exists() and (destination.is_symlink() or not destination.is_file()):
            raise ValueError("positional basis destination is not a regular file")
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def load_basis(
    path: str | os.PathLike[str], *, expected_feature_identity: Mapping[str, Any]
) -> PositionalBasis:
    """Read and strictly validate one positional-basis artifact."""
    source_path = _checked_artifact_path(path, must_exist=True)
    if not isinstance(expected_feature_identity, Mapping):
        raise ValueError("expected_feature_identity must be a mapping")
    expected = _canonical_json(dict(expected_feature_identity))
    if set(expected) != {"feature_identity", "feature_recipe"}:
        raise ValueError(
            "expected_feature_identity must hold feature_identity and feature_recipe"
        )
    try:
        with source_path.open("rb") as handle:
            with np.load(handle, allow_pickle=False) as payload:
                keys = set(payload.files)
                if keys != _NPZ_KEYS:
                    raise ValueError(
                        "positional basis NPZ keys do not match the current format"
                    )
                vectors = np.array(payload["vectors"], copy=True)
                singular_values = np.array(payload["singular_values"], copy=True)
                metadata_array = np.array(payload["metadata"], copy=True)
    except Exception as exc:  # noqa: BLE001 - one stable malformed-artifact error
        raise ValueError(f"cannot read positional basis artifact: {exc}") from exc
    if not isinstance(metadata_array, np.ndarray) or metadata_array.ndim != 0:
        raise ValueError("positional basis metadata must be a 0-d JSON scalar")
    metadata_value = metadata_array.item()
    if isinstance(metadata_value, bytes):
        try:
            metadata_text = metadata_value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("positional basis metadata is not valid UTF-8") from exc
    elif isinstance(metadata_value, str):
        metadata_text = metadata_value
    else:
        raise ValueError("positional basis metadata must be UTF-8 JSON text")

    def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("positional basis metadata repeats a JSON key")
            result[key] = value
        return result

    try:
        metadata = json.loads(
            metadata_text,
            object_pairs_hook=_unique,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
        )
    except (ValueError, TypeError) as exc:
        raise ValueError(f"positional basis metadata is malformed: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError("positional basis metadata must be a JSON object")
    recipe = _validate_payload(metadata, vectors, singular_values)
    actual = basis_feature_identity(metadata["feature_identity"], recipe.to_json())
    if actual["feature_identity"] != expected["feature_identity"]:
        raise ValueError(
            "positional basis feature identity does not match the expected feature identity"
        )
    if actual["feature_recipe"] != expected["feature_recipe"]:
        raise ValueError(
            "positional basis feature recipe does not match the expected feature recipe"
        )
    dtype = torch.float64 if vectors.dtype == np.float64 else torch.float32
    return PositionalBasis(
        vectors=torch.from_numpy(vectors).to(dtype=dtype).clone(),
        singular_values=torch.from_numpy(singular_values).to(dtype=dtype).clone(),
        numerical_rank=int(metadata["numerical_rank"]),
        candidates=tuple(int(value) for value in metadata["candidate_ranks"]),
        metadata=metadata,
    )
