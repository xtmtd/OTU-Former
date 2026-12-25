"""Region discovery runtime: request activation, discovery and publication."""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from dataclasses import asdict, dataclass, fields, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from ....utils.io import check_output_dir
from ....utils.progress import progress
from ....utils.reproducibility import deterministic_entry
from ....vision.spatial_fusion import (
    SpatialFusion,
    SpatialFusionRecipe,
    fusion_output_channels,
    resolve_spatial_fusion,
)
from ..artifacts import PredictionWriter, open_predictions
from ..features import prepare_source
from ..records import (
    ImagePrediction,
    RunOutcome,
    SegmentGrid,
    SegmentRow,
    segment_grid_inputs,
)
from ..runtime import _apply_cpu_budget, _log_run, _prepare_out_dir, _run_lifecycle
from .artifacts import (
    assignment_cluster_scores,
    build_cluster_objects,
    cluster_class_schema,
)
from .clustering import (
    DescriptorPool,
    PrototypeArtifact,
    assign_descriptors,
    create_descriptor_pool,
    fit_prototypes,
    load_prototypes,
    normalize_descriptors,
    save_prototypes,
    validate_prototype_compatibility,
)
from .geometry import (
    FeatureBand,
    foreground_on_view,
    iter_working_feature_bands,
    patch_center_foreground,
    prediction_support_from_trace,
    project_patch_labels,
    project_region_labels,
    working_hw,
    working_rgb,
)
from .inputs import (
    RegionInputError,
    RegionRequest,
    load_region_rows,
    sample_reference_rows,
)
from .masks import ForegroundError, ForegroundProvider, ForegroundSupport
from .part_dino import (
    RegionParams,
    RegionPool,
    segment_regions,
)

__all__ = ["run_regions"]

_PROTOTYPE_SOURCES = ("local", "reference-fit", "loaded")
_FIXED_AGGREGATIONS = ("per-layer", "mean", "concat")
_DISK_SAFETY_BYTES = 64 * 1024


@dataclass(frozen=True)
class _Resolved:
    method: str
    k: int
    params: RegionParams
    region_resolution: str
    foreground_source: str
    feature_layers: str | None
    feature_layer_preset: str | None
    feature_norm: str
    extract_size: object
    feature_branch: str
    recipe_kind: str
    recipe_aggregation: str | None
    prototype_source: str
    prototype_artifact: PrototypeArtifact | None
    prototype_digest: str | None


def _region_mapping(request: RegionRequest) -> dict[str, Any]:
    return {field.name: getattr(request, field.name) for field in fields(RegionRequest)}


def _request_from_mapping(values: Mapping[str, Any]) -> RegionRequest:
    names = {field.name for field in fields(RegionRequest)}
    missing = sorted(names - set(values))
    if missing:
        raise RegionInputError("invalid_request", f"region request is missing {missing}")
    return RegionRequest(**{name: values[name] for name in names})


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _prototype_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _foreground_policy(source: str) -> str:
    return "full_image" if source == "full_image" else "masked"


def _check_fixed_recipe(kind: str | None, aggregation: str | None) -> None:
    if kind not in (None, "single-stage"):
        raise RegionInputError(
            "unsupported",
            f"feature fusion kind {kind!r} is unsupported; only single-stage is supported",
        )
    if aggregation == "weighted-sum":
        raise RegionInputError(
            "unsupported",
            "feature aggregation 'weighted-sum' is unsupported; never fit fusion weights",
        )
    if aggregation is not None and aggregation not in _FIXED_AGGREGATIONS:
        # None is valid for resolve_spatial_fusion defaults; unsupported routes
        # were already rejected by request resolution.
        if aggregation in ("same-grid", "multi-scale"):
            raise RegionInputError("unsupported", "learned spatial fusion is unsupported")
        raise RegionInputError("unsupported", f"unsupported feature aggregation {aggregation!r}")


def _prototype_params(metadata: Mapping[str, Any]) -> RegionParams:
    stored = metadata["region_params"]
    return RegionParams(
        ramp_width=int(stored.get("ramp_width", 5)),
        seed_distance=int(stored.get("seed_distance", 2)),
        min_region_area=int(stored.get("min_region_area", 10)),
        max_atomic_regions=int(stored.get("max_atomic_regions", 999)),
    )


def _resolve_prototype(
    request: RegionRequest,
    artifact: PrototypeArtifact,
    *,
    explicit_options: frozenset[str],
) -> _Resolved:
    metadata = artifact.metadata
    recipe = metadata["aggregation_recipe"]
    identity = metadata["feature_identity"]
    stored_params = metadata["region_params"]

    if request.method is not None and request.method != metadata["method"]:
        raise RegionInputError(
            "prototype_conflict",
            f"--method {request.method!r} conflicts with stored prototype method "
            f"{metadata['method']!r}",
        )
    if request.k is not None and request.k != metadata["k"]:
        raise RegionInputError(
            "prototype_conflict",
            f"--k {request.k} conflicts with stored prototype k={metadata['k']}",
        )
    if request.region_resolution is not None and request.region_resolution != metadata[
        "region_resolution"
    ]:
        raise RegionInputError(
            "prototype_conflict",
            f"region resolution {request.region_resolution!r} conflicts with stored "
            f"prototype resolution {metadata['region_resolution']!r}",
        )
    for field_name, request_value in (
        ("ramp_width", request.ramp_width),
        ("seed_distance", request.seed_distance),
        ("min_region_area", request.min_region_area),
    ):
        if request_value is not None and field_name in stored_params and request_value != int(
            stored_params[field_name]
        ):
            raise RegionInputError(
                "prototype_conflict",
                f"{field_name}={request_value} conflicts with stored prototype "
                f"{field_name}={stored_params[field_name]}",
            )
    if request.feature_fusion is not None and request.feature_fusion != recipe["kind"]:
        raise RegionInputError(
            "prototype_conflict",
            f"feature fusion {request.feature_fusion!r} conflicts with stored "
            f"prototype recipe {recipe['kind']!r}",
        )
    if request.feature_aggregation is not None and request.feature_aggregation != recipe[
        "aggregation"
    ]:
        raise RegionInputError(
            "prototype_conflict",
            f"feature aggregation {request.feature_aggregation!r} conflicts with "
            f"stored prototype recipe {recipe['aggregation']!r}",
        )

    method = metadata["method"]
    k = metadata["k"]
    params = _prototype_params(metadata)
    region_resolution = metadata["region_resolution"]

    if request.feature_layers is not None:
        feature_layers, feature_layer_preset = request.feature_layers, None
    elif request.feature_layer_preset is not None:
        feature_layers, feature_layer_preset = None, request.feature_layer_preset
    else:
        if identity.get("source_preset") is not None:
            feature_layers, feature_layer_preset = None, str(identity["source_preset"])
        else:
            layers = identity.get("layers") or []
            if not layers:
                raise RegionInputError(
                    "invalid_prototype", "prototype feature_identity records no layers"
                )
            feature_layers, feature_layer_preset = ",".join(str(x) for x in layers), None
    feature_norm = request.feature_norm or identity.get("norm") or "backbone"
    if request.extract_size is None:
        input_hw = identity.get("input_hw")
        extract_size: object = int(input_hw[0]) if input_hw else "auto"
    else:
        extract_size = request.extract_size
    if "feature_branch" in explicit_options or request.feature_branch != "teacher":
        feature_branch = request.feature_branch
    else:
        branch = identity.get("branch")
        feature_branch = str(branch) if branch in ("teacher", "student") else request.feature_branch

    foreground_source = request.foreground_source
    if (
        foreground_source == "alpha"
        and "foreground_source" not in explicit_options
        and metadata["foreground_policy"] == "full_image"
    ):
        foreground_source = "full_image"
    if method == "part-dino" and foreground_source == "full_image":
        raise RegionInputError(
            "unsupported_foreground",
            "part-dino rejects full-image foreground; supply alpha or COCO truth",
        )
    if _foreground_policy(foreground_source) != metadata["foreground_policy"]:
        raise RegionInputError(
            "prototype_conflict",
            f"foreground policy {_foreground_policy(foreground_source)!r} conflicts with "
            f"stored prototype foreground_policy {metadata['foreground_policy']!r}",
        )

    _check_fixed_recipe(recipe["kind"], recipe["aggregation"])
    return _Resolved(
        method=method,
        k=k,
        params=params,
        region_resolution=region_resolution,
        foreground_source=foreground_source,
        feature_layers=feature_layers,
        feature_layer_preset=feature_layer_preset,
        feature_norm=str(feature_norm),
        extract_size=extract_size,
        feature_branch=feature_branch,
        recipe_kind=str(recipe["kind"]),
        recipe_aggregation=str(recipe["aggregation"]),
        prototype_source="loaded",
        prototype_artifact=artifact,
        prototype_digest=_prototype_digest(Path(request.prototypes)),
    )


def _resolve_options(
    request: RegionRequest,
    *,
    explicit_options: frozenset[str],
) -> _Resolved:
    if request.prototypes is not None:
        artifact = load_prototypes(Path(request.prototypes))
        return _resolve_prototype(
            request, artifact, explicit_options=frozenset(explicit_options)
        )
    if request.method is None or request.k is None:
        raise RegionInputError(
            "missing_method", "method and k are required when not loading prototypes"
        )
    params = RegionParams(
        ramp_width=5 if request.ramp_width is None else int(request.ramp_width),
        seed_distance=2 if request.seed_distance is None else int(request.seed_distance),
        min_region_area=10
        if request.min_region_area is None
        else int(request.min_region_area),
    )
    region_resolution = request.region_resolution or "model-view"
    foreground_source = request.foreground_source
    if request.method == "part-dino" and foreground_source == "full_image":
        raise RegionInputError(
            "unsupported_foreground",
            "part-dino rejects full-image foreground; supply alpha or COCO truth",
        )
    if (
        request.method == "part-dino"
        and request.spatial_input is not None
        and request.input_images_dir is None
    ):
        raise RegionInputError(
            "part_dino_needs_rgb",
            "part-dino with --spatial-input requires --input-images-dir for RAMP pixels",
        )
    _check_fixed_recipe(request.feature_fusion or "single-stage", request.feature_aggregation)
    prototype_source = "reference-fit" if request.reference_data is not None else "local"
    return _Resolved(
        method=request.method,
        k=int(request.k),
        params=params,
        region_resolution=region_resolution,
        foreground_source=foreground_source,
        feature_layers=request.feature_layers,
        feature_layer_preset=request.feature_layer_preset,
        feature_norm=str(request.feature_norm or "backbone"),
        extract_size=request.extract_size if request.extract_size is not None else "auto",
        feature_branch=request.feature_branch,
        recipe_kind=str(request.feature_fusion or "single-stage"),
        recipe_aggregation=request.feature_aggregation,
        prototype_source=prototype_source,
        prototype_artifact=None,
        prototype_digest=None,
    )


def _protected_paths(request: RegionRequest) -> tuple[Path, ...]:
    paths: list[Path] = []
    for name in (
        "checkpoint",
        "spatial_input",
        "input_images_dir",
        "input_data",
        "reference_data",
        "prototypes",
        "truth_data",
        "coco_instances",
        "foreground_coco",
        "predictions",
    ):
        value = getattr(request, name)
        if value is not None:
            paths.append(Path(value).expanduser())
    return tuple(dict.fromkeys(paths))


def _precheck_output(request: RegionRequest) -> None:
    if request.predictions is not None:
        product = Path(request.predictions).expanduser().resolve()
        output = Path(request.out_dir).expanduser().resolve()
        if output == product or product in output.parents:
            raise RegionInputError(
                "output_clears_input",
                "evaluation output must be outside the input prediction product, "
                "including with --overwrite",
            )
    try:
        check_output_dir(
            Path(request.out_dir),
            overwrite=bool(request.overwrite),
            allow_existing=bool(request.resume),
            protected_paths=_protected_paths(request),
        )
    except ValueError as exc:
        raise RegionInputError("output_clears_input", str(exc)) from exc


def _prepare_foreground_provider(
    request: RegionRequest, foreground_source: str
) -> ForegroundProvider | None:
    if foreground_source == "full_image":
        return None
    try:
        return ForegroundProvider.prepare(
            foreground_source,
            image_root=request.input_images_dir,
            coco_foreground=request.foreground_coco,
            categories=request.foreground_categories,
            input_bbox_format=request.input_bbox_format,
        )
    except ForegroundError as exc:
        raise RegionInputError(exc.code, str(exc)) from exc


def _load_foreground(
    provider: ForegroundProvider | None,
    row: SegmentRow,
    foreground_source: str,
) -> ForegroundSupport:
    if provider is None:
        mask = np.ones((int(row.height), int(row.width)), dtype=bool)
        return ForegroundSupport(
            mask,
            "full_image",
            {
                "source": "full_image",
                "rule": "full-image",
                "image_sha256": str(row.image_sha256),
            },
        )
    try:
        return provider.load(row)
    except ForegroundError as exc:
        raise ValueError(f"{exc.code}: {exc}") from exc


def _grid_patch_hw(grid: SegmentGrid) -> tuple[int, int]:
    patch = grid.identity.get("patch_hw") if isinstance(grid.identity, Mapping) else None
    if not isinstance(patch, (list, tuple)) or len(patch) != 2:
        raise ValueError("feature grid identity does not record patch_hw")
    ph, pw = int(patch[0]), int(patch[1])
    if ph <= 0 or pw <= 0:
        raise ValueError("feature grid patch_hw must be positive")
    return (ph, pw)


def _extract_fused_grid(source: Any, ctx: _Resolved, recipe: SpatialFusionRecipe, fusion: SpatialFusion, row: SegmentRow, *, num_workers: int) -> SegmentGrid:
    grids = list(
        source.iter_grids(
            [row],
            feature_source="block-grid",
            batch_size=1,
            num_workers=int(num_workers),
        )
    )
    if len(grids) != 1:
        raise ValueError(f"expected one feature grid for {row.image_key!r}, got {len(grids)}")
    grid = grids[0]
    sources = segment_grid_inputs(grid)
    if len(sources) != len(recipe.layers):
        raise ValueError(
            f"feature grid exposes {len(sources)} source(s), recipe expects {len(recipe.layers)}"
        )
    tensors = [torch.as_tensor(item, dtype=torch.float32).detach().cpu().unsqueeze(0) for item in sources]
    with torch.no_grad():
        fused = fusion(tensors)
    channels = int(fusion_output_channels(recipe))
    if fused.ndim != 4 or int(fused.shape[0]) != 1 or int(fused.shape[1]) != channels:
        raise ValueError("spatial fusion returned an unexpected shape")
    if not bool(torch.isfinite(fused).all()):
        raise ValueError(f"fused feature grid for {row.image_key!r} contains non-finite values")
    return replace(
        grid,
        descriptors=fused[0].detach().cpu().contiguous(),
        layer_descriptors=None,
    )


def _patch_units(
    resolved: _Resolved,
    grid: SegmentGrid,
    foreground: ForegroundSupport,
) -> tuple[np.ndarray, np.ndarray]:
    coverage = grid.coverage
    coverage_array = (
        coverage.detach().cpu().numpy() if hasattr(coverage, "detach") else np.asarray(coverage)
    )
    coverage_mask = np.asarray(coverage_array, dtype=np.float32) > 0.0
    if resolved.foreground_source == "full_image":
        eligible = coverage_mask.copy()
    else:
        foreground_view = foreground_on_view(foreground.mask, grid.trace)
        eligible = patch_center_foreground(grid, foreground_view) & coverage_mask
    descriptors = grid.descriptors
    tensor = descriptors.detach().cpu() if hasattr(descriptors, "detach") else torch.as_tensor(descriptors)
    array = np.asarray(tensor.detach().cpu().permute(1, 2, 0).numpy(), dtype=np.float32)
    if eligible.shape != array.shape[:2]:
        raise ValueError("patch eligibility shape disagrees with the feature grid")
    flat = array[eligible]
    if flat.shape[0] == 0:
        return eligible, np.zeros((0, int(array.shape[2])), dtype=np.float32)
    normalized = normalize_descriptors(flat)
    return eligible, normalized


def _part_dino_pool(
    resolved: _Resolved,
    request: RegionRequest,
    row: SegmentRow,
    grid: SegmentGrid,
    foreground: ForegroundSupport,
    *,
    fit_phase: bool,
) -> RegionPool:
    resolution = resolved.region_resolution
    height, width = working_hw(grid, resolution=resolution)
    rgb = working_rgb(
        row,
        grid.trace,
        resolution=resolution,
        input_images_dir=request.input_images_dir,
    )
    if rgb.shape[:2] != (height, width):
        raise ValueError("working RGB shape disagrees with the working resolution")
    if resolution == "model-view":
        working_foreground = foreground_on_view(foreground.mask, grid.trace)
    else:
        working_foreground = foreground.mask
    if working_foreground.shape != (height, width):
        raise ValueError("working foreground shape disagrees with the working resolution")
    if not working_foreground.any():
        return RegionPool(
            labels=np.zeros((height, width), dtype=np.int32),
            descriptors=np.zeros((0, 0), dtype=np.float32),
            region_ids=(),
        )

    def bands_factory():
        return iter_working_feature_bands(grid, resolution=resolution)

    return segment_regions(
        rgb,
        working_foreground,
        working_hw=(height, width),
        feature_bands_factory=bands_factory,
        params=resolved.params,
        apply_atomic_cap=bool(fit_phase),
    )


def _needs_export_rgb(request: RegionRequest) -> bool:
    return bool(
        request.save_object_crops != "none"
        or request.save_overlay != "none"
        or request.save_masked_image == "black"
    )


def _export_rgb(request: RegionRequest, row: SegmentRow) -> np.ndarray | None:
    """Original RGB/RGBA pixels for inspection exports, or None when unused."""
    if not _needs_export_rgb(request):
        return None
    import io

    from PIL import Image

    from .masks import _image_bytes

    data = _image_bytes(row, request.input_images_dir)
    with Image.open(io.BytesIO(data)) as image:
        has_alpha = "A" in image.getbands() or "transparency" in image.info
        return np.asarray(image.convert("RGBA" if has_alpha else "RGB"))


def _preflight_disk_space(path: Path, required_bytes: int = 0) -> None:
    if isinstance(required_bytes, bool) or not isinstance(required_bytes, int) or required_bytes < 0:
        raise ValueError("required_bytes must be a non-negative integer")
    try:
        free = int(shutil.disk_usage(path).free)
    except OSError as exc:
        raise RegionInputError("disk_space", f"cannot inspect disk space: {exc}") from exc
    needed = int(required_bytes) + _DISK_SAFETY_BYTES
    if free < needed:
        raise RegionInputError(
            "disk_space",
            f"insufficient free disk space for the descriptor pool: "
            f"{free} bytes available, need at least {needed} "
            f"({required_bytes} pool bytes + {_DISK_SAFETY_BYTES} safety margin)",
        )


def _fit_from_descriptors(
    out: Path,
    descriptors: np.ndarray,
    *,
    k: int,
    seed: int,
    prefix: str,
) -> np.ndarray:
    array = np.ascontiguousarray(descriptors, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] < k:
        raise ValueError(
            f"prototype fitting needs at least k={k} eligible descriptors, "
            f"got {0 if array.ndim != 2 else int(array.shape[0])}"
        )
    _preflight_disk_space(out, int(array.size * 4))
    path = Path(out) / f".region-fit-pool-{prefix}-{uuid.uuid4().hex}.bin"
    pool: DescriptorPool | None = None
    try:
        pool = create_descriptor_pool(path, int(array.shape[1]))
        pool.append(array)
        return fit_prototypes(pool.array(), k=k, seed=seed)
    finally:
        if pool is not None:
            pool.close()
        path.unlink(missing_ok=True)


def _fit_reference_prototypes(
    out: Path,
    resolved: _Resolved,
    request: RegionRequest,
    source: Any,
    recipe: SpatialFusionRecipe,
    fusion: SpatialFusion,
    provider: ForegroundProvider | None,
    reference_rows: tuple[SegmentRow, ...],
    foreground_identities: list[dict[str, Any]],
) -> np.ndarray:
    _preflight_disk_space(out, 0)
    path = Path(out) / f".region-fit-pool-reference-{uuid.uuid4().hex}.bin"
    pool: DescriptorPool | None = None
    width: int | None = None
    try:
        for row in progress(reference_rows, desc="Reference fit", unit="image"):
            foreground = _load_foreground(
                provider, row, resolved.foreground_source
            )
            foreground_identities.append(_jsonable(dict(foreground.identity)))
            grid = _extract_fused_grid(
                source,
                resolved,
                recipe,
                fusion,
                row,
                num_workers=request.num_workers,
            )
            if resolved.method == "patch":
                _eligible, descriptors = _patch_units(resolved, grid, foreground)
            else:
                region_pool = _part_dino_pool(
                    resolved,
                    request,
                    row,
                    grid,
                    foreground,
                    fit_phase=True,
                )
                descriptors = np.ascontiguousarray(
                    region_pool.descriptors, dtype=np.float32
                )
            if descriptors.shape[0] == 0:
                continue
            descriptors = np.ascontiguousarray(descriptors, dtype=np.float32)
            if width is None:
                width = int(descriptors.shape[1])
                pool = create_descriptor_pool(path, width)
            elif int(descriptors.shape[1]) != width:
                raise ValueError("reference descriptors disagree on channel width")
            _preflight_disk_space(out, int(descriptors.size * 4))
            pool.append(descriptors)
        if pool is None or pool.count < resolved.k:
            available = 0 if pool is None else int(pool.count)
            raise ValueError(
                f"prototype fit pool needs at least k={resolved.k} eligible units, "
                f"got {available}"
            )
        return fit_prototypes(pool.array(), k=resolved.k, seed=int(request.seed))
    finally:
        if pool is not None:
            pool.close()
        path.unlink(missing_ok=True)


def _mode_for(resolved: _Resolved) -> str:
    return "single-image" if resolved.prototype_source == "local" else "cross-image"


def _diagnostics(
    row: SegmentRow,
    resolved: _Resolved,
    foreground: ForegroundSupport,
    *,
    zero_units: bool,
    eligible_units: int,
) -> dict[str, Any]:
    return {
        "method": resolved.method,
        "k": int(resolved.k),
        "mode": _mode_for(resolved),
        "foreground_source": resolved.foreground_source,
        "foreground_identity": _jsonable(dict(foreground.identity)),
        "region_resolution": resolved.region_resolution,
        "zero_units": bool(zero_units),
        "eligible_units": int(eligible_units),
    }


def _patch_prediction(
    row: SegmentRow,
    grid: SegmentGrid,
    foreground: ForegroundSupport,
    resolved: _Resolved,
    centers: np.ndarray | None,
    out: Path,
    seed: int,
    index: int,
) -> tuple[ImagePrediction, bool]:
    eligible, descriptors = _patch_units(resolved, grid, foreground)
    patch_hw = _grid_patch_hw(grid)
    support = prediction_support_from_trace(grid.trace, patch_hw)
    if resolved.prototype_source == "local":
        if descriptors.shape[0] < resolved.k:
            raise ValueError(
                f"local patch fit needs at least k={resolved.k} eligible units, "
                f"got {int(descriptors.shape[0])}"
            )
        local_centers = _fit_from_descriptors(
            out,
            descriptors,
            k=resolved.k,
            seed=seed,
            prefix=f"local-{index}",
        )
        unit_labels, unit_scores = assign_descriptors(descriptors, local_centers)
    else:
        if descriptors.shape[0] == 0:
            labels = np.zeros(support.shape, dtype=np.int32)
            return (
                ImagePrediction(
                    row.image_key,
                    labels,
                    support,
                    objects=(),
                    diagnostics=_diagnostics(
                        row,
                        resolved,
                        foreground,
                        zero_units=True,
                        eligible_units=0,
                    ),
                ),
                True,
            )
        if centers is None:
            raise ValueError("query patch assignment needs prototype centers")
        unit_labels, unit_scores = assign_descriptors(descriptors, centers)
    patch_labels = np.zeros(eligible.shape, dtype=np.int32)
    patch_labels[eligible] = np.asarray(unit_labels, dtype=np.int32)
    foreground_arg = (
        None if resolved.foreground_source == "full_image" else foreground.mask
    )
    labels_orig = project_patch_labels(patch_labels, grid, foreground=foreground_arg)
    labels_orig = np.where(support, labels_orig, 0).astype(np.int32)
    cluster_scores = assignment_cluster_scores(unit_labels, unit_scores)
    objects = build_cluster_objects(labels_orig, support, cluster_scores)
    return (
        ImagePrediction(
            row.image_key,
            labels_orig,
            support,
            objects=objects,
            diagnostics=_diagnostics(
                row,
                resolved,
                foreground,
                zero_units=False,
                eligible_units=int(descriptors.shape[0]),
            ),
        ),
        False,
    )


def _part_prediction(
    row: SegmentRow,
    grid: SegmentGrid,
    foreground: ForegroundSupport,
    resolved: _Resolved,
    request: RegionRequest,
    centers: np.ndarray | None,
    out: Path,
    seed: int,
    index: int,
) -> tuple[ImagePrediction, bool]:
    fit_phase = resolved.prototype_source == "local"
    region_pool = _part_dino_pool(
        resolved,
        request,
        row,
        grid,
        foreground,
        fit_phase=fit_phase,
    )
    patch_hw = _grid_patch_hw(grid)
    support = prediction_support_from_trace(grid.trace, patch_hw)
    if not fit_phase and (
        region_pool.descriptors.shape[0] == 0 or len(region_pool.region_ids) == 0
    ):
        labels = np.zeros(support.shape, dtype=np.int32)
        return (
            ImagePrediction(
                row.image_key,
                labels,
                support,
                objects=(),
                diagnostics=_diagnostics(
                    row,
                    resolved,
                    foreground,
                    zero_units=True,
                    eligible_units=0,
                ),
            ),
            True,
        )
    if fit_phase:
        if region_pool.descriptors.shape[0] < resolved.k:
            raise ValueError(
                f"local region fit needs at least k={resolved.k} eligible regions, "
                f"got {int(region_pool.descriptors.shape[0])}"
            )
        local_centers = _fit_from_descriptors(
            out,
            region_pool.descriptors,
            k=resolved.k,
            seed=seed,
            prefix=f"local-{index}",
        )
        unit_labels, unit_scores = assign_descriptors(
            region_pool.descriptors, local_centers
        )
    else:
        if centers is None:
            raise ValueError("query region assignment needs prototype centers")
        unit_labels, unit_scores = assign_descriptors(
            region_pool.descriptors, centers
        )
    mapped = np.zeros_like(region_pool.labels)
    for region_id, cluster_id in zip(region_pool.region_ids, unit_labels):
        mapped[region_pool.labels == region_id] = int(cluster_id)
    labels_orig = project_region_labels(
        mapped,
        grid,
        foreground=foreground.mask,
        resolution=resolved.region_resolution,
    )
    labels_orig = np.where(support, labels_orig, 0).astype(np.int32)
    cluster_scores = assignment_cluster_scores(unit_labels, unit_scores)
    objects = build_cluster_objects(labels_orig, support, cluster_scores)
    return (
        ImagePrediction(
            row.image_key,
            labels_orig,
            support,
            objects=objects,
            diagnostics=_diagnostics(
                row,
                resolved,
                foreground,
                zero_units=False,
                eligible_units=int(region_pool.descriptors.shape[0]),
            ),
        ),
        False,
    )


def _reference_payload(
    reference_meta: Mapping[str, Any],
    foreground_identities: list[dict[str, Any]],
) -> dict[str, Any]:
    keys = [str(item) for item in reference_meta["keys"]]
    shas = [str(item) for item in reference_meta["image_sha256"]]
    identities = [dict(item) for item in foreground_identities]
    actual = int(reference_meta["actual"])
    if len(keys) != actual or len(shas) != actual or len(identities) != actual:
        raise ValueError("reference metadata identities do not match actual count")
    return _jsonable(
        {
            "requested": int(reference_meta["requested"]),
            "actual": actual,
            "seed": int(reference_meta["seed"]),
            "keys": keys,
            "image_sha256": shas,
            "foreground_identities": identities,
        }
    )


def _prototype_metadata(
    resolved: _Resolved,
    source_identity: Mapping[str, Any],
    recipe: SpatialFusionRecipe,
    reference_payload: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "format": "segment-region-prototypes",
        "method": resolved.method,
        "k": int(resolved.k),
        "descriptor": "patch-l2" if resolved.method == "patch" else "region-l2",
        "feature_identity": _jsonable(dict(source_identity)),
        "aggregation_recipe": recipe.to_json(),
        "output_width": int(fusion_output_channels(recipe)),
        "region_resolution": resolved.region_resolution,
        "region_params": asdict(resolved.params),
        "foreground_policy": _foreground_policy(resolved.foreground_source),
        "reference": dict(reference_payload),
        "implementation": _identity_info(),
    }


def _identity_info() -> dict[str, Any]:
    try:
        package_version = version("otuformer")
    except PackageNotFoundError:  # pragma: no cover - source checkout without metadata
        package_version = "unknown"
    return {
        "package_version": package_version,
        "algorithm": {
            "normalization": "per-pixel-l2-before-absorption-v1",
            "score_shift": "mean-cosine-shifted-0-1-v1",
            "prototype_clustering": "minibatch-kmeans-n-init-10-v1",
        },
    }


@deterministic_entry
def run_regions(
    request: RegionRequest,
    *,
    command_line: str | None = None,
    explicit_options: frozenset[str] = frozenset(),
) -> RunOutcome:
    """Run one resolved region-discovery request through the shared lifecycle."""
    if not isinstance(request, RegionRequest):
        raise RegionInputError("invalid_request", "run_regions expects a RegionRequest")
    mapping = _region_mapping(request)
    return _run_regions_lifecycle(
        mapping,
        command_line=command_line,
        explicit_options=explicit_options,
    )


@_run_lifecycle("regions")
def _run_regions_lifecycle(
    request_map: Mapping[str, Any],
    *,
    command_line: str | None = None,
    explicit_options: frozenset[str] = frozenset(),
) -> RunOutcome:
    request = _request_from_mapping(request_map)
    return _execute_regions(request, command_line=command_line, explicit_options=explicit_options)


def _execute_regions(
    request: RegionRequest,
    *,
    command_line: str | None = None,
    explicit_options: frozenset[str] = frozenset(),
) -> RunOutcome:
    from ..runtime import EXIT_COMPLETE, EXIT_PARTIAL

    cpus = _apply_cpu_budget(request.cpus)
    mapping = _region_mapping(request)
    _precheck_output(request)
    protected = _protected_paths(request)

    if request.predictions is not None:
        from .evaluation import evaluate_regions

        product = open_predictions(Path(request.predictions), expected_task="regions")
        if product.status != "complete":
            raise ValueError("cannot evaluate a partial region prediction product")
        out = _prepare_out_dir(mapping, protected)
        overlap = (product.manifest.get("provenance") or {}).get(
            "reference_overlap"
        ) or {}
        in_reference = tuple(overlap.get("in_reference") or ())
        result = evaluate_regions(
            predictions_root=Path(request.predictions),
            truth_data=Path(request.truth_data),
            coco_instances=Path(request.coco_instances),
            categories=request.categories,
            assume_annotations_complete=request.assume_annotations_complete,
            input_bbox_format=request.input_bbox_format,
            out_dir=out,
            in_reference_keys=frozenset(in_reference),
        )
        status = str(result.status)
        _log_run(out, "regions", {"status": status, "product": str(out), "cpus": cpus})
        return result

    resolved = _resolve_options(request, explicit_options=frozenset(explicit_options))
    if request.spatial_input is not None and resolved.foreground_source == "alpha":
        raise RegionInputError(
            "spatial_input_alpha",
            "--spatial-input cannot provide original RGBA alpha foreground; "
            "use --foreground-source coco_truth or full_image with patch mode",
        )
    if (
        resolved.method == "part-dino"
        and request.spatial_input is not None
        and request.input_images_dir is None
    ):
        raise RegionInputError(
            "part_dino_needs_rgb",
            "part-dino with --spatial-input requires --input-images-dir for RAMP pixels",
        )
    provider = _prepare_foreground_provider(request, resolved.foreground_source)
    with prepare_source(
        checkpoint=request.checkpoint,
        spatial_input=request.spatial_input,
        branch=resolved.feature_branch,
        layer=resolved.feature_layers,
        layer_preset=resolved.feature_layer_preset,
        feature_norm=resolved.feature_norm,
        extract_size=resolved.extract_size,
        device=request.device,
        purpose="regions",
    ) as source:
        try:
            recipe = resolve_spatial_fusion(
                tuple(source.layers),
                tuple(int(value) for value in source.source_widths),
                kind=resolved.recipe_kind,
                aggregation=resolved.recipe_aggregation,
            )
        except ValueError as exc:
            raise RegionInputError("invalid_parameter", str(exc)) from exc
        if recipe.kind != "single-stage" or recipe.aggregation not in _FIXED_AGGREGATIONS:
            raise RegionInputError(
                "unsupported",
                "only fixed single-stage per-layer/mean/concat aggregation is supported",
            )
        if resolved.prototype_artifact is not None:
            stored_params = resolved.prototype_artifact.metadata["region_params"]
            compatible_params = {
                key: getattr(resolved.params, key) for key in stored_params
            }
            validate_prototype_compatibility(
                resolved.prototype_artifact,
                method=resolved.method,
                k=resolved.k,
                feature_identity=_jsonable(dict(source.identity)),
                aggregation_recipe=recipe.to_json(),
                output_width=int(fusion_output_channels(recipe)),
                region_resolution=resolved.region_resolution,
                region_params=compatible_params,
                foreground_policy=_foreground_policy(resolved.foreground_source),
            )
        fusion = SpatialFusion(recipe)

        prediction_rows = load_region_rows(
            request, selection=request.input_data, reference=False
        )
        if not prediction_rows:
            raise RegionInputError("missing_input", "no prediction rows were selected")
        reference_rows: tuple[SegmentRow, ...] = ()
        reference_meta: Mapping[str, Any] | None = None
        if resolved.prototype_source == "reference-fit":
            all_references = load_region_rows(
                request, selection=request.reference_data, reference=True
            )
            if not all_references:
                raise RegionInputError("missing_reference", "no reference rows were selected")
            reference_rows, reference_meta = sample_reference_rows(
                all_references, request.n_reference, request.seed
            )
            reference_keys = [str(row.image_key) for row in reference_rows]
        elif resolved.prototype_source == "loaded":
            reference_keys = [
                str(key)
                for key in resolved.prototype_artifact.metadata["reference"]["keys"]
            ]
        else:
            reference_keys = []
        prediction_keys = [str(row.image_key) for row in prediction_rows]
        in_reference = [
            key for key in prediction_keys if key in set(reference_keys)
        ]
        reference_overlap = {
            "reference_keys": reference_keys,
            "prediction_keys": prediction_keys,
            "in_reference": in_reference,
        }
        from types import SimpleNamespace

        from .. import recovery

        observed = {
            str(row.image_key): str(row.image_sha256)
            for row in prediction_rows
        }
        resume_mapping = {
            **mapping,
            "resume_reference_images": {
                str(row.image_key): str(row.image_sha256) for row in reference_rows
            },
            "resume_implementation": _identity_info(),
        }
        if request.resume:
            recovery.preflight_resume(resume_mapping, "regions")
        binding, journal = recovery.prepare(
            resume_mapping,
            SimpleNamespace(requested_keys=tuple(prediction_keys)),
            observed,
            "regions",
        )
        out = _prepare_out_dir(mapping, protected)
        journal = recovery.activate(resume_mapping, binding, journal, observed, "regions")
        zero_unit_keys: list[str] = []
        prototype_metadata: dict[str, Any] | None = None
        prototypes_path: str | None = None
        prototypes_sha256: str | None = None
        centers: np.ndarray | None = None
        if resolved.prototype_source == "reference-fit":
            foreground_identities: list[dict[str, Any]] = []
            centers = _fit_reference_prototypes(
                out,
                resolved,
                request,
                source,
                recipe,
                fusion,
                provider,
                reference_rows,
                foreground_identities,
            )
            reference_prov = _reference_payload(
                reference_meta, foreground_identities
            )
            prototype_metadata = _prototype_metadata(
                resolved, source.identity, recipe, reference_prov
            )
            prototype_file = Path(out) / "prototypes.npz"
            save_prototypes(
                prototype_file,
                PrototypeArtifact(centers=centers, metadata=prototype_metadata),
            )
            prototypes_sha256 = _prototype_digest(prototype_file)
            prototypes_path = "prototypes.npz"
        elif resolved.prototype_source == "loaded":
            centers = resolved.prototype_artifact.centers
            prototype_metadata = dict(resolved.prototype_artifact.metadata)
            prototypes_path = str(Path(request.prototypes))
            prototypes_sha256 = resolved.prototype_digest
            reference_prov = dict(prototype_metadata["reference"])
        else:
            reference_prov = {
                "requested": 0,
                "actual": 0,
                "seed": int(request.seed),
                "keys": [],
                "image_sha256": [],
                "foreground_identities": [],
            }
        mode = _mode_for(resolved)
        schema = cluster_class_schema(mode, resolved.k)
        provenance: dict[str, Any] = {
            "mode": mode,
            "prototype_mode": resolved.prototype_source,
            "method": resolved.method,
            "k": int(resolved.k),
            "seed": int(request.seed),
            "feature": _jsonable(dict(source.identity)),
            "feature_fusion": recipe.to_json(),
            "aggregation_recipe": recipe.to_json(),
            "output_width": int(fusion_output_channels(recipe)),
            "feature_branch": resolved.feature_branch,
            "feature_layers": resolved.feature_layers,
            "feature_layer_preset": resolved.feature_layer_preset,
            "feature_norm": resolved.feature_norm,
            "extract_size": resolved.extract_size,
            "foreground_source": resolved.foreground_source,
            "foreground_identity": (
                _jsonable(dict(provider.identity))
                if provider is not None
                else {"source": "full_image", "rule": "full-image"}
            ),
            "region_resolution": resolved.region_resolution,
            "region_params": asdict(resolved.params),
            "geometry": {
                "region_resolution": resolved.region_resolution,
                "working_trace": "recorded-segment-grid-trace",
            },
            "reference": reference_prov,
            "reference_overlap": reference_overlap,
            "zero_unit_keys": zero_unit_keys,
            "input_images": {
                str(row.image_key): str(row.image_sha256) for row in prediction_rows
            },
            "prototypes_path": prototypes_path,
            "prototypes_sha256": prototypes_sha256,
            "prototype_metadata": prototype_metadata,
            "save_object_crops": request.save_object_crops,
            "megaregion_distance_px": float(request.megaregion_distance_px),
            "save_masked_image": request.save_masked_image,
            "save_overlay": request.save_overlay,
            "output_bbox_format": request.output_bbox_format,
            "implementation": _identity_info(),
        }
        writer = PredictionWriter(
            Path(out),
            task="regions",
            schema=schema,
            provenance=provenance,
            output_bbox_format=request.output_bbox_format,
            requested_keys=tuple(prediction_keys),
            images={
                row.image_key: {
                    "width": int(row.width),
                    "height": int(row.height),
                    "image_sha256": str(row.image_sha256),
                }
                for row in prediction_rows
            },
        )
        failures: dict[str, tuple[str, ...]] = {}
        export_options = {
            "save_object_crops": request.save_object_crops,
            "megaregion_distance_px": float(request.megaregion_distance_px),
            "save_masked_image": request.save_masked_image,
            "save_overlay": request.save_overlay,
        }
        for index, row in enumerate(
            progress(prediction_rows, desc="Segment regions", unit="image")
        ):
            try:
                rgb = _export_rgb(request, row)
                if recovery.reuse(
                    writer,
                    journal,
                    row.image_key,
                    rgb=rgb,
                    export_options=export_options,
                ):
                    if journal.aliases_for(row.image_key):
                        failures[str(row.image_key)] = ("source_key_changed",)
                    saved = writer.rows.get(str(row.image_key)) or {}
                    regions_path = saved.get("regions_path")
                    if regions_path:
                        import json

                        regions_payload = json.loads(
                            (Path(writer.root) / regions_path).read_text(encoding="utf-8")
                        )
                        if (regions_payload.get("diagnostics") or {}).get("zero_units"):
                            zero_unit_keys.append(str(row.image_key))
                    continue
                foreground = _load_foreground(
                    provider, row, resolved.foreground_source
                )
                grid = _extract_fused_grid(
                    source,
                    resolved,
                    recipe,
                    fusion,
                    row,
                    num_workers=request.num_workers,
                )
                if resolved.method == "patch":
                    prediction, zero_units = _patch_prediction(
                        row,
                        grid,
                        foreground,
                        resolved,
                        centers,
                        Path(out),
                        int(request.seed),
                        index,
                    )
                else:
                    prediction, zero_units = _part_prediction(
                        row,
                        grid,
                        foreground,
                        resolved,
                        request,
                        centers,
                        Path(out),
                        int(request.seed),
                        index,
                    )
                if zero_units:
                    zero_unit_keys.append(str(row.image_key))
                writer.add(
                    prediction,
                    rgb=rgb,
                    output_bbox_format=request.output_bbox_format,
                    save_object_crops=request.save_object_crops,
                    megaregion_distance_px=float(request.megaregion_distance_px),
                    save_masked_image=request.save_masked_image,
                    save_overlay=request.save_overlay,
                    journal=journal,
                )
            except Exception as exc:  # noqa: BLE001 - keep successful rows
                failures[str(row.image_key)] = (type(exc).__name__, str(exc))
        status = "complete" if not failures else "partial"
        recovery.finalize(
            writer,
            journal,
            status=status,
            failures=failures,
            coco_representation=request.coco_representation,
            coco_mask_format=request.coco_mask_format,
        )
        record: dict[str, Any] = {
            "product": str(out),
            "failures": failures,
        }
        if request.truth_data is not None:
            if status == "complete":
                from .evaluation import evaluate_regions

                evaluation = evaluate_regions(
                    predictions_root=Path(out),
                    truth_data=Path(request.truth_data),
                    coco_instances=Path(request.coco_instances),
                    categories=request.categories,
                    assume_annotations_complete=request.assume_annotations_complete,
                    input_bbox_format=request.input_bbox_format,
                    out_dir=Path(out) / "evaluation",
                    in_reference_keys=frozenset(in_reference),
                )
                record["evaluation"] = str(evaluation.status)
                if str(evaluation.status) != "complete":
                    status = "partial"
            else:
                record["evaluation"] = "skipped_partial"
        recovery.publish(journal, Path(out), complete=status == "complete")
        _log_run(
            Path(out),
            "regions",
            {
                "status": status,
                "product": str(out),
                "failures": list(failures),
                "cpus": cpus,
            },
        )
        return RunOutcome(
            status=status,
            exit_code=EXIT_COMPLETE if status == "complete" else EXIT_PARTIAL,
            record=record,
        )
