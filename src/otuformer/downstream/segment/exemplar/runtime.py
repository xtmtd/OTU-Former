"""Exemplar inference runtime, calibration callback and original mapping."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ....vision.spatial_fusion import (
    SpatialFusion,
    fusion_output_channels,
    resolve_spatial_fusion,
)
from ..features import prepare_source
from ..records import ImagePrediction, RunOutcome, SegmentGrid, SegmentRow, segment_grid_inputs
from ..region_discovery.geometry import project_region_labels
from ..runtime import _apply_cpu_budget, _run_lifecycle, _start_run_logging
from ..targets import build_truth
from .calibration import (
    CalibrationCondition,
    CalibrationFold,
    CalibrationFolds,
    CalibrationScope,
    RankSelection,
    build_calibration_folds,
    select_rank,
)
from .inputs import (
    ExemplarInputError,
    ExemplarRequest,
    ManifestReference,
    validate_exemplar_input_safety,
)
from .inputs import iter_reference_prompts
from .matching import (
    ExemplarMaskResult,
    InvalidReferenceError,
    ReferenceSample,
    ReferenceSupport,
    TargetSample,
    finalize_feature_mask,
    match_target,
    rasterize_reference_support,
)
from ....utils.progress import progress
from ....utils.reproducibility import deterministic_entry
from .positional import (
    PositionalBasis,
    SpatialFeatureModule,
    apply_positional_view,
    basis_feature_identity,
    build_positional_basis,
    load_basis,
    write_basis,
)

__all__ = [
    "IMPLEMENTATION_IDENTITY",
    "ExemplarPredictionRecord",
    "ResumePort",
    "run_exemplar",
]

IMPLEMENTATION_IDENTITY = {
    "component": "otuformer.downstream.segment.exemplar",
    "version": "exemplar-v1",
    "matching": "insid3-style",
    "tau": 0.6,
    "merge_threshold": 0.2,
    "extensions": ["arithmetic-mean-score-fusion"],
}


@dataclass(frozen=True)
class ExemplarPredictionRecord:
    image_key: str
    width: int
    height: int
    labels: np.ndarray
    support: np.ndarray
    status: str
    score: float | None
    score_basis: str | None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    reference_results: tuple[Mapping[str, Any], ...] = ()
    reference_masks: tuple[Mapping[str, Any], ...] = ()
    component_clusters: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        labels = np.asarray(self.labels)
        support = np.asarray(self.support)
        if labels.shape != (int(self.height), int(self.width)):
            raise ValueError("prediction labels shape disagrees with image dimensions")
        if support.shape != labels.shape or support.dtype != np.bool_:
            raise ValueError("prediction support must be Boolean and match labels")
        if self.status not in ("found", "not_found"):
            raise ValueError("prediction status must be found or not_found")
        if self.status == "not_found" and bool(labels.any()):
            raise ValueError("not_found prediction must have an empty foreground mask")
        if self.status == "found" and not bool(labels.any()):
            raise ValueError("found prediction must have a non-empty foreground mask")
        object.__setattr__(self, "labels", labels.astype(np.uint8, copy=False))
        object.__setattr__(self, "support", support)

    @property
    def not_found(self) -> bool:
        return self.status == "not_found"


class ResumePort(Protocol):
    def preflight(self, request: ExemplarRequest, binding: Mapping[str, Any]) -> None: ...

    def bind_sources(self, source_digests: Mapping[str, str]) -> None: ...

    def bind_resolved(self, resolution: Mapping[str, Any]) -> None: ...

    def reuse_completed(self, key: str) -> ExemplarPredictionRecord | None: ...

    def record_completed(self, key: str, record: ExemplarPredictionRecord) -> None: ...

    def invalidate_evaluation(self) -> None: ...

    def publish(self, complete: bool) -> None: ...


class _NullPort:
    def preflight(self, request: ExemplarRequest, binding: Mapping[str, Any]) -> None:
        return None

    def bind_sources(self, source_digests: Mapping[str, str]) -> None:
        return None

    def bind_resolved(self, resolution: Mapping[str, Any]) -> None:
        return None

    def reuse_completed(self, key: str) -> ExemplarPredictionRecord | None:
        return None

    def record_completed(self, key: str, record: ExemplarPredictionRecord) -> None:
        return None

    def invalidate_evaluation(self) -> None:
        return None

    def publish(self, complete: bool) -> None:
        return None


@dataclass
class _ReferenceContext:
    reference: ManifestReference
    row: SegmentRow
    grid: SegmentGrid
    raw_features: torch.Tensor
    supports: dict[str, ReferenceSupport] = field(default_factory=dict)
    debiased_cache: dict[tuple[str, int], torch.Tensor] = field(default_factory=dict)


def _fused_grid(grid: SegmentGrid, fusion: SpatialFusion, recipe: Any) -> SegmentGrid:
    sources = segment_grid_inputs(grid)
    if len(sources) != len(recipe.layers):
        raise ValueError("feature grid source count disagrees with the feature recipe")
    tensors = [
        torch.as_tensor(item, dtype=torch.float32).unsqueeze(0) for item in sources
    ]
    with torch.no_grad():
        fused = fusion(tensors)
    if (
        fused.ndim != 4
        or int(fused.shape[0]) != 1
        or int(fused.shape[1]) != int(fusion_output_channels(recipe))
    ):
        raise ValueError("spatial fusion returned an unexpected shape")
    if not bool(torch.isfinite(fused).all()):
        raise ValueError("spatial fusion returned non-finite features")
    return replace(
        grid,
        descriptors=fused[0].detach().cpu().contiguous(),
        layer_descriptors=None,
        identity={**grid.identity, "feature_recipe": recipe.to_json()},
    )


def _reference_row(reference: ManifestReference) -> SegmentRow:
    return SegmentRow(
        image_key=reference.image_key,
        width=int(reference.width),
        height=int(reference.height),
        image_sha256=str(reference.image_sha256),
        image_snapshot=reference.image_snapshot,
        metadata={},
        annotations=(),
    )


def _load_mask_array(path: Path | None) -> np.ndarray:
    if path is None:
        raise ValueError("reference has no mask path")
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as opened:
            opened.load()
            array = np.asarray(opened)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"cannot read reference mask {path}: {exc}") from exc
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    if array.ndim != 2:
        raise ValueError("reference mask must be a 2-D image")
    return array


def _support_input(reference: ManifestReference, support_type: str) -> Any:
    if support_type == "mask":
        if reference.inline_mask is not None:
            return np.asarray(reference.inline_mask)
        return _load_mask_array(reference.mask_path)
    if support_type == "box":
        return list(reference.box_xyxy) if reference.box_xyxy is not None else None
    if support_type == "point":
        return list(reference.point_xy) if reference.point_xy is not None else None
    raise ValueError(f"unknown support type {support_type!r}")


def _alpha_mask_from_reference(reference: ManifestReference) -> np.ndarray:
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(reference.image_path) as image:
            if "A" not in image.getbands():
                raise ValueError(
                    f"reference image {reference.image_key!r} has no alpha band; "
                    "alpha foreground requires RGBA pixels"
                )
            alpha = np.asarray(image.convert("RGBA"), dtype=np.uint8)[:, :, 3]
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"cannot decode alpha reference {reference.image_key!r}: {exc}") from exc
    if tuple(alpha.shape) != (int(reference.height), int(reference.width)):
        raise ValueError("alpha foreground dimensions disagree with reference image")
    mask = alpha > 0
    if not bool(mask.any()):
        raise ValueError(f"alpha foreground is empty for reference {reference.image_key!r}")
    return mask


def _condition_support_key(condition: Any) -> str:
    source = getattr(condition, "foreground_source", "annotation")
    if source == "annotation":
        return str(getattr(condition, "support_type"))
    return str(source)


def _rasterize_support(
    context: _ReferenceContext, support_type: str
) -> ReferenceSupport:
    cached = context.supports.get(support_type)
    if cached is not None:
        return cached
    reference = context.reference
    grid_hw = (
        int(context.grid.descriptors.shape[1]),
        int(context.grid.descriptors.shape[2]),
    )
    try:
        if support_type == "alpha":
            support = _alpha_mask_from_reference(reference)
            rasterized = rasterize_reference_support(
                (int(reference.width), int(reference.height)),
                support,
                support_type="alpha",
                geometry=context.grid.trace,
                grid_shape=grid_hw,
                foreground_source="alpha",
            )
        elif support_type == "full-image":
            rasterized = rasterize_reference_support(
                (int(reference.width), int(reference.height)),
                None,
                support_type="full-image",
                geometry=context.grid.trace,
                grid_shape=grid_hw,
                foreground_source="full-image",
            )
        else:
            if not reference.support_present(support_type):
                raise ExemplarInputError(
                    "missing_support",
                    f"reference {reference.image_key!r} lacks the requested {support_type!r} support",
                )
            support = _support_input(reference, support_type)
            rasterized = rasterize_reference_support(
                (int(reference.width), int(reference.height)),
                support,
                support_type=support_type,
                geometry=context.grid.trace,
                grid_shape=grid_hw,
                foreground_source="annotation",
            )
    except (ValueError, TypeError, ExemplarInputError, KeyError) as exc:
        rasterized = ReferenceSupport(
            support_type=support_type,
            status="invalid_reference",
            reason=str(exc) or "reference support could not be rasterized",
            mask=None,
            transform={
                "support_type": support_type,
                "grid_hw": [grid_hw[0], grid_hw[1]],
                "error": str(exc),
            },
            support_sha256=None,
        )
    context.supports[support_type] = rasterized
    return rasterized


def _debiased_grid(
    raw_features: torch.Tensor, basis: PositionalBasis, rank: int
) -> torch.Tensor:
    # raw_features is [C,H,W]; apply the positional view on channels-last data.
    channels_last = raw_features.detach().permute(1, 2, 0).contiguous()
    projected = apply_positional_view(channels_last, basis, rank=int(rank))
    return projected.permute(2, 0, 1).contiguous()


def _reference_sample(
    context: _ReferenceContext,
    support_type: str,
    *,
    feature_view: str,
    basis: PositionalBasis | None,
    rank: int | None,
) -> ReferenceSample:
    support = _rasterize_support(context, support_type)
    debiased = None
    if feature_view == "debiased":
        if basis is None or rank is None:
            raise ValueError("debiased feature view needs a positional basis and rank")
        cache_key = (support_type, int(rank))
        debiased = context.debiased_cache.get((support_type, int(rank)))
        if debiased is None:
            debiased = _debiased_grid(context.raw_features, basis, int(rank))
            context.debiased_cache[(support_type, int(rank))] = debiased
    return ReferenceSample(
        reference_id=context.reference.image_key,
        features=context.raw_features,
        support=support,
        debiased_features=debiased,
    )


def _target_sample(
    row: SegmentRow,
    grid: SegmentGrid,
    *,
    feature_view: str,
    basis: PositionalBasis | None,
    rank: int | None,
) -> TargetSample:
    debiased = None
    if feature_view == "debiased":
        if basis is None or rank is None:
            raise ValueError("debiased feature view needs a positional basis and rank")
        debiased = _debiased_grid(grid.descriptors, basis, int(rank))
    return TargetSample(
        target_id=row.image_key,
        features=grid.descriptors,
        debiased_features=debiased,
    )


def _project_feature_mask(mask: torch.Tensor, grid: SegmentGrid) -> np.ndarray:
    trace = grid.trace
    width, height = int(trace.source_wh[0]), int(trace.source_wh[1])
    if not bool(mask.any()):
        return np.zeros((height, width), dtype=bool)
    view_h, view_w = int(trace.view_wh[1]), int(trace.view_wh[0])
    view_mask = finalize_feature_mask(mask, view_hw=(view_h, view_w))
    if not bool(view_mask.any()):
        return np.zeros((height, width), dtype=bool)
    projected = project_region_labels(
        np.asarray(view_mask.detach().cpu().numpy(), dtype=np.int32),
        grid,
        resolution="model-view",
    )
    return np.asarray(projected != 0, dtype=bool)


def _project_result_mask(
    result: ExemplarMaskResult, grid: SegmentGrid
) -> np.ndarray:
    return _project_feature_mask(result.final_mask, grid)


def _cluster_contributions(
    result: ExemplarMaskResult, grid: SegmentGrid
) -> tuple[Mapping[str, Any], ...]:
    if result.cluster_labels is None or not result.accepted_clusters:
        return ()
    contributions: list[Mapping[str, Any]] = []
    for cluster_id in result.accepted_clusters:
        cluster_mask = result.cluster_labels == int(cluster_id)
        projected = _project_feature_mask(cluster_mask, grid)
        if not bool(projected.any()):
            continue
        score_entry = result.cluster_scores.get(int(cluster_id), {})
        score = score_entry.get("combined")
        if score is None:
            continue
        contributions.append(
            {
                "cluster_id": int(cluster_id),
                "score": float(score),
                "mask": projected,
            }
        )
    return tuple(contributions)


def _held_out_truth_mask(
    reference: ManifestReference, condition: Any
) -> np.ndarray:
    width, height = int(reference.width), int(reference.height)
    source = getattr(condition, "foreground_source", "annotation")
    support_type = getattr(condition, "support_type", condition)
    if source == "full-image":
        return np.ones((height, width), dtype=bool)
    if source == "alpha":
        return np.asarray(_alpha_mask_from_reference(reference), dtype=bool)
    if support_type == "mask":
        array = _support_input(reference, "mask")
        mask = torch.as_tensor(array.astype(np.float32) > 0.5)
        if tuple(mask.shape) != (height, width):
            mask = (
                F.interpolate(
                    mask.float().view(1, 1, int(mask.shape[0]), int(mask.shape[1])),
                    size=(height, width),
                    mode="nearest",
                )[0, 0]
                > 0.5
            )
        return mask.numpy().astype(bool)
    if support_type == "box":
        box = reference.box_xyxy
        if box is None:
            raise ValueError("held-out reference has no box support")
        x0, y0, x1, y1 = box
        clipped = (
            max(float(x0), 0.0),
            max(float(y0), 0.0),
            min(float(x1), float(width)),
            min(float(y1), float(height)),
        )
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            return np.zeros((height, width), dtype=bool)
        xs = np.arange(width, dtype=np.float64) + 0.5
        ys = np.arange(height, dtype=np.float64) + 0.5
        cols = (xs >= clipped[0]) & (xs < clipped[2])
        rows = (ys >= clipped[1]) & (ys < clipped[3])
        return rows[:, None] & cols[None, :]
    if support_type == "point":
        point = reference.point_xy
        if point is None:
            raise ValueError("held-out reference has no point support")
        x, y = point
        if not (0.0 <= float(x) < float(width) and 0.0 <= float(y) < float(height)):
            return np.zeros((height, width), dtype=bool)
        mask = np.zeros((height, width), dtype=bool)
        mask[min(int(math.floor(float(y))), height - 1), min(int(math.floor(float(x))), width - 1)] = True
        return mask
    raise ValueError(f"unknown support type {support_type!r}")


def _record_from_result(
    *,
    row: SegmentRow,
    result: ExemplarMaskResult,
    labels: np.ndarray,
    support: np.ndarray,
    feature_view: str,
    fusion_mode: str,
    reference_ids: tuple[str, ...],
    removed_invalid: tuple[Mapping[str, Any], ...],
    rank_selection: RankSelection | None,
    reference_results: tuple[Mapping[str, Any], ...] = (),
    reference_masks: tuple[Mapping[str, Any], ...] = (),
    component_clusters: tuple[Mapping[str, Any], ...] = (),
) -> ExemplarPredictionRecord:
    foreground = np.asarray(labels, dtype=bool)
    if bool(foreground.any()):
        status = "found"
        score = result.score if result.score is not None else None
        score_basis = result.score_basis
        if result.status == "not_found":
            # Projection emptied a nonempty feature-grid result.
            status = "not_found"
            foreground = np.zeros_like(foreground, dtype=bool)
            score = None
            score_basis = None
    else:
        status = "not_found"
        score = None
        score_basis = None
    diagnostics = {
        "feature_view": feature_view,
        "fusion_mode": fusion_mode,
        "method": dict(result.method),
        "reference_ids": list(reference_ids),
        "removed_invalid_references": [dict(item) for item in removed_invalid],
        "seed_cluster": result.seed_cluster,
        "accepted_clusters": list(result.accepted_clusters),
        "cluster_scores": {
            str(index): dict(scores)
            for index, scores in result.cluster_scores.items()
        },
        "fallback": bool(result.fallback),
        "fallback_reason": result.fallback_reason,
        "matching_diagnostics": dict(result.diagnostics),
        "rank_selection": (
            None if rank_selection is None else rank_selection.to_json()
        ),
    }
    return ExemplarPredictionRecord(
        image_key=row.image_key,
        width=int(row.width),
        height=int(row.height),
        labels=foreground.astype(np.uint8),
        support=np.asarray(support, dtype=bool),
        status=status,
        score=score if status == "found" else None,
        score_basis=score_basis if status == "found" else None,
        diagnostics=diagnostics,
        reference_results=reference_results,
        reference_masks=reference_masks,
        component_clusters=component_clusters,
    )


def _source_digests(
    request: ExemplarRequest, target_rows: Sequence[SegmentRow]
) -> dict[str, str]:
    digests: dict[str, str] = {}
    for row in target_rows:
        if row.image_sha256:
            digests[row.image_key] = row.image_sha256
    if request.manifest is not None:
        for reference in request.manifest.references:
            if reference.image_sha256:
                digests[reference.image_key] = reference.image_sha256
    if request.calibration_selection is not None:
        for row in request.calibration_selection.rows:
            if row.image_sha256:
                digests[row.image_key] = row.image_sha256
    return digests


def _task_name(concept: str) -> str:
    return "whole-insect" if str(concept).strip().lower() == "insect" else "part"


def _open_inventory(request: ExemplarRequest) -> tuple[SegmentRow, ...]:
    from ....downstream.segment.inputs import load_prediction_inventory

    if request.spatial_input is not None:
        from ....spatial.storage import open_spatial_product

        reader = None
        try:
            reader = open_spatial_product(Path(request.spatial_input))
            try:
                inventory = load_prediction_inventory(
                    image_root=None,
                    selection=request.input_data,
                    spatial_reader=reader,
                )
            except SegmentInputError as exc:
                raise ExemplarInputError(exc.code, str(exc)) from exc
        except ExemplarInputError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ExemplarInputError("invalid_path", f"cannot open spatial product: {exc}") from exc
        finally:
            if reader is not None:
                reader.close()
    else:
        if request.input_images_dir is None:
            raise ExemplarInputError("missing_images", "online exemplar prediction needs --input-images-dir")
        try:
            inventory = load_prediction_inventory(
                image_root=Path(request.input_images_dir),
                selection=request.input_data,
            )
        except SegmentInputError as exc:
            raise ExemplarInputError(exc.code, str(exc)) from exc
    if inventory.failures:
        details = "; ".join(
            f"{key}: {','.join(codes)}" for key, codes in inventory.failures.items()
        )
        raise ExemplarInputError("selection_failures", f"unreadable selected images: {details}")
    return tuple(inventory.rows)


def _assert_disjoint_roles(
    request: ExemplarRequest,
    target_rows: Sequence[SegmentRow],
) -> None:
    manifest = request.manifest
    if manifest is None:
        raise ExemplarInputError("invalid_request", "inference request has no manifest")
    target_keys = {row.image_key for row in target_rows}
    target_norm = {key for key in target_keys}
    target_norm = {Path(key).as_posix() for key in target_keys}
    target_hashes = {row.image_sha256 for row in target_rows if row.image_sha256}
    reference_keys = {reference.image_key for reference in manifest.references}
    reference_hashes = {reference.image_sha256 for reference in manifest.references}
    overlap = {Path(key).as_posix() for key in reference_keys} & target_norm
    if overlap:
        raise ExemplarInputError(
            "reference_target_overlap",
            f"reference image(s) appear in the target selection: {sorted(overlap)}",
        )
    shared_hashes = reference_hashes & target_hashes
    if shared_hashes:
        raise ExemplarInputError(
            "reference_target_overlap",
            "reference image bytes appear in the target selection",
        )
    if request.calibration_selection is not None:
        calibration_rows = request.calibration_selection.rows
        calibration_keys = {Path(row.image_key).as_posix() for row in calibration_rows}
        calibration_hashes = {row.image_sha256 for row in calibration_rows if row.image_sha256}
        if calibration_keys & {Path(key).as_posix() for key in reference_keys} or (
            calibration_hashes & reference_hashes
        ):
            raise ExemplarInputError(
                "reference_calibration_overlap",
                "calibration images overlap reference images",
            )
        if calibration_keys & target_norm or (calibration_hashes & target_hashes):
            raise ExemplarInputError(
                "calibration_target_overlap",
                "calibration images overlap reported targets",
            )


_LOG_FIELDS = (
    "out_dir", "overwrite", "resume", "checkpoint", "spatial_input",
    "feature_branch", "feature_layers", "feature_layer_preset", "feature_norm",
    "feature_aggregation", "feature_fusion", "extract_size", "input_images_dir",
    "basis_artifact", "reference_manifest", "reference_data", "foreground_source",
    "support_type", "reference_mode", "fusion_mode", "feature_view",
    "calibration_data", "calibration_coco_instances", "truth_data", "coco_instances",
    "categories", "assume_annotations_complete", "input_bbox_format",
    "boundary_tolerance_px", "connectivity", "counts_reference",
    "counts_reference_semantics", "device", "batch_size", "num_workers", "cpus",
    "save_object_crops", "megaregion_distance_px", "save_masked_image",
    "save_overlay", "save_support", "output_bbox_format", "coco_representation", "coco_mask_format",
    "export_components", "save_basis",
)


def _exemplar_logging_request(request: ExemplarRequest) -> dict[str, Any]:
    """CLI-facing request dictionary used by shared run logging."""
    return {name: getattr(request, name) for name in _LOG_FIELDS}


@deterministic_entry
def run_exemplar(
    request: ExemplarRequest,
    *,
    recovery: ResumePort | None = None,
    command_line: str | None = None,
    explicit_options: frozenset[str] = frozenset(),
) -> RunOutcome:
    """Run one resolved exemplar inference request."""
    if not isinstance(request, ExemplarRequest):
        raise ExemplarInputError("invalid_request", "run_exemplar expects an ExemplarRequest")
    if request.offline or request.predictions is not None:
        raise ExemplarInputError(
            "offline_request", "run_exemplar handles inference requests; use evaluation for --predictions"
        )
    if request.manifest is None or request.condition is None:
        raise ExemplarInputError("invalid_request", "inference request is missing its manifest or condition")
    validate_exemplar_input_safety(request)
    return _run_exemplar_lifecycle(
        _exemplar_logging_request(request),
        exemplar_request=request,
        recovery=recovery,
        command_line=command_line,
        explicit_options=explicit_options,
    )


@_run_lifecycle("exemplar", reraise_errors=True)
def _run_exemplar_lifecycle(
    request_map: Mapping[str, Any],
    *,
    exemplar_request: ExemplarRequest,
    recovery: ResumePort | None = None,
    command_line: str | None = None,
    explicit_options: frozenset[str] = frozenset(),
) -> RunOutcome:
    from ..runtime import EXIT_COMPLETE, EXIT_PARTIAL

    request = exemplar_request
    manifest = request.manifest
    if manifest is None or request.condition is None:
        raise ExemplarInputError("invalid_request", "inference request is missing its manifest or condition")
    cpus = _apply_cpu_budget(request.cpus)
    port: ResumePort = recovery if recovery is not None else _NullPort()
    target_rows = _open_inventory(request)
    if not target_rows:
        raise ExemplarInputError("missing_input", "no target rows were selected")
    _assert_disjoint_roles(request, target_rows)
    from .artifacts import validate_exemplar_artifact_names

    try:
        validate_exemplar_artifact_names(
            [row.image_key for row in target_rows],
            save_support=request.save_support,
            save_object_crops=request.save_object_crops,
            save_masked_image=request.save_masked_image,
            save_overlay=request.save_overlay,
            reference_mode=request.reference_mode,
        )
    except ValueError as exc:
        raise ExemplarInputError("artifact_name_collision", str(exc)) from exc

    requested_keys = [row.image_key for row in target_rows]
    # Imported here so binding is a pure request builder independent of I/O.
    from .inputs import build_exemplar_binding

    binding = build_exemplar_binding(
        request,
        requested_keys,
        implementation_identity=IMPLEMENTATION_IDENTITY,
    )
    port.preflight(request, binding)
    bind_sources_hook = getattr(port, "bind_sources", None)
    if callable(bind_sources_hook):
        bind_sources_hook(_source_digests(request, target_rows))
    if Path(request.out_dir).is_dir():
        _start_run_logging(
            request_map,
            Path(request.out_dir),
            append=bool(request.resume),
        )
    port.invalidate_evaluation()

    with prepare_source(
        checkpoint=request.checkpoint,
        spatial_input=request.spatial_input,
        branch=request.feature_branch,
        layer=request.feature_layers,
        layer_preset=request.feature_layer_preset,
        feature_norm=request.feature_norm,
        extract_size=request.extract_size,
        device=request.device,
        purpose="regions",
    ) as source:
        try:
            recipe = resolve_spatial_fusion(
                tuple(source.layers),
                tuple(int(value) for value in source.source_widths),
                kind=request.feature_fusion,
                aggregation=request.feature_aggregation,
            )
        except ValueError as exc:
            raise ExemplarInputError("invalid_parameter", str(exc)) from exc
        if recipe.kind != "single-stage" or recipe.aggregation not in (
            "per-layer",
            "mean",
            "concat",
        ):
            raise ExemplarInputError(
                "unsupported", "only fixed single-stage per-layer/mean/concat aggregation is supported"
            )
        fusion = SpatialFusion(recipe)

        def encode_rows(rows: Sequence[SegmentRow], *, desc: str) -> dict[str, SegmentGrid]:
            if not rows:
                return {}
            result: dict[str, SegmentGrid] = {}
            for grid in progress(
                source.iter_grids(
                    rows,
                    feature_source="block-grid",
                    batch_size=int(request.batch_size),
                    num_workers=int(request.num_workers),
                ),
                desc=desc,
                unit="image",
            ):
                result[grid.image_key] = _fused_grid(grid, fusion, recipe)
            return result

        reference_rows = [_reference_row(reference) for reference in manifest.references]
        reference_grids = encode_rows(reference_rows, desc="Exemplar references")
        if len(reference_grids) != len(manifest.references):
            raise ExemplarInputError("reference_features", "not all reference images produced feature grids")
        reference_contexts: dict[str, _ReferenceContext] = {}
        for manifest_reference, row in zip(manifest.references, reference_rows):
            grid = reference_grids[manifest_reference.image_key]
            reference_contexts[manifest_reference.image_key] = _ReferenceContext(
                reference=manifest_reference,
                row=row,
                grid=grid,
                raw_features=grid.descriptors,
            )

        # Resolve and filter adapted product references before basis/calibration
        # work; invalid adapted references are removed only when another valid
        # reference remains, and removals are recorded in run provenance.
        support_type = _condition_support_key(request.condition)
        rasterized_by_key: dict[str, ReferenceSupport] = {}
        removed_invalid: list[dict[str, Any]] = []
        for reference in manifest.references:
            support = _rasterize_support(
                reference_contexts[reference.image_key], support_type
            )
            rasterized_by_key[reference.image_key] = support
            if not support.valid:
                removed_invalid.append(
                    {
                        "reference_id": reference.image_key,
                        "status": support.status,
                        "reason": support.reason,
                    }
                )
        valid_reference_keys = [
            reference.image_key
            for reference in manifest.references
            if rasterized_by_key[reference.image_key].valid
        ]
        if not valid_reference_keys:
            details = "; ".join(
                f"{item['reference_id']}: {item['reason']}" for item in removed_invalid
            )
            raise InvalidReferenceError(
                "no valid reference remains" + (f" ({details})" if details else "")
            )
        removed_tuple = tuple(dict(item) for item in removed_invalid)
        print(
            f"[Info] Exemplar references: {len(valid_reference_keys)}/{len(manifest.references)} valid."
        )
        if removed_tuple:
            print(f"[Warning] Exemplar removed invalid references: {len(removed_tuple)} item(s).")

        basis: PositionalBasis | None = None
        basis_source = "none"
        if request.feature_view == "debiased":
            if request.checkpoint is not None:
                module = SpatialFeatureModule(source, recipe)
                basis = build_positional_basis(module, image_size=source.network_size)
                basis_source = "checkpoint"
                if request.save_basis is not None:
                    write_basis(request.save_basis, basis)
            else:
                assert request.basis_artifact is not None
                comparable_identity = dict(source.identity)
                if comparable_identity.get("mode") == "spatial-product":
                    comparable_identity["mode"] = "checkpoint"
                    comparable_identity["product_id"] = None
                try:
                    basis = load_basis(
                        request.basis_artifact,
                        expected_feature_identity=basis_feature_identity(
                            comparable_identity, recipe.to_json()
                        ),
                    )
                except Exception as exc:  # noqa: BLE001
                    raise ExemplarInputError("invalid_basis_artifact", str(exc)) from exc
                basis_source = "artifact"

        calibration_grids: dict[str, SegmentGrid] = {}
        calibration_rows_by_key: dict[str, SegmentRow] = {}
        if request.calibration_selection is not None:
            calibration_rows_list = list(request.calibration_selection.rows)
            calibration_grids = encode_rows(calibration_rows_list, desc="Exemplar calibration")
            calibration_rows_by_key = {
                row.image_key: row for row in calibration_rows_list
            }

        rank_selection: RankSelection | None = None
        if request.feature_view == "debiased":
            assert basis is not None
            scope = CalibrationScope(
                task=_task_name(manifest.concept),
                dataset=manifest.dataset_id,
                concept=manifest.concept,
                feature_identity=dict(source.identity),
                feature_recipe=recipe.to_json(),
                input_hw=(
                    int(source.identity["input_hw"][0]),
                    int(source.identity["input_hw"][1]),
                ),
                channels=int(fusion_output_channels(recipe)),
            )
            valid_reference_set = set(valid_reference_keys)
            fold_mapping = manifest.fold_mapping()
            fold_mapping["references"] = [
                entry
                for entry in fold_mapping["references"]
                if entry["image_key"] in valid_reference_set
            ]
            folds = build_calibration_folds(
                scope=scope,
                independent_validation=request.validation_selection,
                reference_manifest=fold_mapping,
                conditions=manifest.calibration_conditions,
            )
            # Geometry-invalid supports are omitted/removed per calibration
            # condition before rank selection instead of reaching matching.
            filtered_folds: list[CalibrationFold] = []
            support_omissions: list[dict[str, Any]] = []
            for fold in folds:
                condition = fold.condition
                valid_prompts: list[str] = []
                for prompt_id in fold.prompt_ids:
                    context = reference_contexts.get(prompt_id)
                    support = (
                        None
                        if context is None
                        else _rasterize_support(context, _condition_support_key(condition))
                    )
                    if support is not None and support.valid:
                        valid_prompts.append(prompt_id)
                    else:
                        support_omissions.append(
                            {
                                "condition": condition.to_json(),
                                "calibration_mode": fold.calibration_mode,
                                "held_out_image_id": fold.held_out_image_id,
                                "reference_image_ids": [prompt_id],
                                "reason": (
                                    "calibration prompt reference lacks a valid "
                                    f"{condition.condition_kind} support: "
                                    + (
                                        "unknown reference"
                                        if support is None
                                        else str(support.reason)
                                    )
                                ),
                            }
                        )
                if not valid_prompts:
                    continue
                if fold.calibration_mode == "leave-one-reference-out":
                    held_context = reference_contexts.get(fold.held_out_image_id)
                    held_support = (
                        None
                        if held_context is None
                        else _rasterize_support(held_context, _condition_support_key(condition))
                    )
                    if held_support is None or not held_support.valid:
                        support_omissions.append(
                            {
                                "condition": condition.to_json(),
                                "calibration_mode": fold.calibration_mode,
                                "held_out_image_id": fold.held_out_image_id,
                                "reference_image_ids": [],
                                "reason": (
                                    "held-out reference lacks a valid "
                                    f"{condition.condition_kind} support: "
                                    + (
                                        "unknown reference"
                                        if held_support is None
                                        else str(held_support.reason)
                                    )
                                ),
                            }
                        )
                        continue
                if tuple(valid_prompts) != tuple(fold.prompt_ids):
                    fold = replace(fold, prompt_ids=tuple(valid_prompts))
                filtered_folds.append(fold)
            folds = CalibrationFolds(
                filtered_folds,
                mode=str(getattr(folds, "mode", "validation")),
                declared_conditions=tuple(
                    getattr(folds, "declared_conditions", manifest.calibration_conditions)
                ),
                omissions=[
                    *[dict(item) for item in getattr(folds, "omissions", ())],
                    *support_omissions,
                ],
                reference_image_ids=tuple(getattr(folds, "reference_image_ids", ())),
                validation_image_ids=tuple(getattr(folds, "validation_image_ids", ())),
                excluded_image_ids=tuple(getattr(folds, "excluded_image_ids", ())),
            )

            def calibration_predict(rank: int, fold: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                prompt_samples = []
                for prompt_id in fold.prompt_ids:
                    context = reference_contexts.get(prompt_id)
                    if context is None:
                        raise ExemplarInputError(
                            "invalid_calibration_fold",
                            f"calibration prompt {prompt_id!r} is not a manifest reference",
                        )
                    prompt_samples.append(
                        _reference_sample(
                            context,
                            _condition_support_key(fold.condition),
                            feature_view=request.feature_view,
                            basis=basis,
                            rank=rank,
                        )
                    )
                if fold.calibration_mode == "validation":
                    row = calibration_rows_by_key.get(fold.held_out_image_id)
                    grid = calibration_grids.get(fold.held_out_image_id)
                    if row is None or grid is None:
                        raise ExemplarInputError(
                            "invalid_calibration_fold",
                            f"validation target {fold.held_out_image_id!r} is not selected calibration data",
                        )
                    truth = build_truth(row, request.calibration_selection.schema)
                    truth_mask = np.asarray(truth.labels == 1, dtype=bool)
                    eligible = np.asarray(truth.eligible, dtype=bool)
                    target_sample = _target_sample(
                        row,
                        grid,
                        feature_view=request.feature_view,
                        basis=basis,
                        rank=rank,
                    )
                    target_grid = grid
                else:
                    context = reference_contexts.get(fold.held_out_image_id)
                    if context is None:
                        raise ExemplarInputError(
                            "invalid_calibration_fold",
                            f"held-out reference {fold.held_out_image_id!r} is not in the manifest",
                        )
                    truth_mask = _held_out_truth_mask(
                        context.reference, fold.condition
                    )
                    eligible = np.ones_like(truth_mask, dtype=bool)
                    target_sample = _target_sample(
                        context.row,
                        context.grid,
                        feature_view=request.feature_view,
                        basis=basis,
                        rank=rank,
                    )
                    target_grid = context.grid
                match_result = match_target(
                    prompt_samples,
                    target_sample,
                    feature_view=request.feature_view,
                    fusion_mode=fold.condition.fusion_mode,
                )
                prediction = _project_result_mask(match_result, target_grid)
                return prediction, truth_mask, eligible

            rank_selection = select_rank(
                basis.candidates,
                scope=scope,
                folds=folds,
                reference_count=len(valid_reference_keys),
                predict=calibration_predict,
            )

        if request.reference_mode == "multi-shot":
            product_prompts: list[tuple[str, ...]] = [tuple(valid_reference_keys)]
        else:
            product_prompts = [(key,) for key in valid_reference_keys]

        resolved_resolution = {
            "feature_identity": dict(source.identity),
            "feature_recipe": recipe.to_json(),
            "method": (
                {
                    "name": "insid3-style-prototype-averaging",
                    "official": True,
                    "extension": False,
                }
                if request.fusion_mode == "prototype"
                else {
                    "name": "otuformer-arithmetic-mean-score-fusion",
                    "official": False,
                    "extension": True,
                }
            ),
            "excluded_calibration_image_ids": []
            if rank_selection is None
            else list(rank_selection.excluded_image_ids),
            "rank_selection": None if rank_selection is None else rank_selection.to_json(),
            "basis": {
                "source": basis_source,
                "artifact": None if request.basis_artifact is None else str(request.basis_artifact),
                "schema_version": None if basis is None else basis.metadata.get("schema_version"),
                "candidates": [] if basis is None else list(basis.candidates),
                "numerical_rank": None if basis is None else int(basis.numerical_rank),
            },
            "removed_invalid_references": [dict(item) for item in removed_tuple],
            "reference_ids": list(valid_reference_keys),
        }
        bind_resolved_hook = getattr(port, "bind_resolved", None)
        if callable(bind_resolved_hook):
            bind_resolved_hook(resolved_resolution)

        target_grids = encode_rows(list(target_rows), desc="Exemplar targets")

        rank_value = None if rank_selection is None else int(rank_selection.rank)
        records: list[ExemplarPredictionRecord] = []
        reused_keys: list[str] = []
        processed_keys: list[str] = []
        try:
            for row in progress(target_rows, desc="Exemplar predict", unit="image"):
                key = row.image_key
                reused = port.reuse_completed(key)
                if reused is not None:
                    records.append(reused)
                    reused_keys.append(key)
                    continue
                grid = target_grids[key]
                target_sample = _target_sample(
                    row,
                    grid,
                    feature_view=request.feature_view,
                    basis=basis,
                    rank=rank_value,
                )
                per_reference_records: list[Mapping[str, Any]] = []
                per_reference_masks: list[Mapping[str, Any]] = []
                if len(product_prompts) == 1:
                    references_for_prompt = tuple(
                        _reference_sample(
                            reference_contexts[reference_key],
                            support_type,
                            feature_view=request.feature_view,
                            basis=basis,
                            rank=rank_value,
                        )
                        for reference_key in product_prompts[0]
                    )
                    result = match_target(
                        references_for_prompt,
                        target_sample,
                        feature_view=request.feature_view,
                        fusion_mode=request.fusion_mode,
                    )
                    projected = _project_result_mask(result, grid)
                    full_support = np.ones((int(row.height), int(row.width)), dtype=bool)
                    reference_ids = tuple(product_prompts[0])
                    record = _record_from_result(
                        row=row,
                        result=result,
                        labels=projected,
                        support=full_support,
                        feature_view=request.feature_view,
                        fusion_mode=request.fusion_mode,
                        reference_ids=reference_ids,
                        removed_invalid=removed_tuple,
                        rank_selection=rank_selection,
                        component_clusters=_cluster_contributions(result, grid),
                    )
                else:
                    # One-shot: each manifest reference is a separate prompt.
                    masks: list[tuple[str, ExemplarMaskResult, np.ndarray]] = []
                    for prompt in product_prompts:
                        reference_key = prompt[0]
                        sample = _reference_sample(
                            reference_contexts[reference_key],
                            support_type,
                            feature_view=request.feature_view,
                            basis=basis,
                            rank=rank_value,
                        )
                        result = match_target(
                            [sample],
                            target_sample,
                            feature_view=request.feature_view,
                            fusion_mode=request.fusion_mode,
                        )
                        projected = _project_result_mask(result, grid)
                        masks.append((reference_key, result, projected))
                        per_reference_records.append(
                            {
                                "reference_id": reference_key,
                                "status": "found" if bool(projected.any()) else "not_found",
                                "score": result.score if bool(projected.any()) else None,
                                "score_basis": result.score_basis if bool(projected.any()) else None,
                                "foreground_pixels": int(projected.sum()),
                            }
                        )
                        per_reference_masks.append(
                            {
                                "reference_id": reference_key,
                                "status": "found" if bool(projected.any()) else "not_found",
                                "score": result.score if bool(projected.any()) else None,
                                "score_basis": result.score_basis if bool(projected.any()) else None,
                                "mask": projected.astype(bool),
                            }
                        )
                    # Primary record uses the first manifest reference; the
                    # per-reference results carry the reference-level distribution.
                    first_key, first_result, first_mask = masks[0]
                    full_support = np.ones((int(row.height), int(row.width)), dtype=bool)
                    record = _record_from_result(
                        row=row,
                        result=first_result,
                        labels=first_mask,
                        support=full_support,
                        feature_view=request.feature_view,
                        fusion_mode=request.fusion_mode,
                        reference_ids=(first_key,),
                        removed_invalid=removed_tuple,
                        rank_selection=rank_selection,
                        reference_results=tuple(per_reference_records),
                        reference_masks=tuple(per_reference_masks),
                        component_clusters=_cluster_contributions(first_result, grid),
                    )
                port.record_completed(key, record)
                records.append(record)
                processed_keys.append(key)
        except BaseException:
            port.publish(False)
            raise
        port.publish(True)

        status = "complete"
        summary = [
            {
                "image_key": record.image_key,
                "status": record.status,
                "score": record.score,
                "score_basis": record.score_basis,
                "foreground_pixels": int(np.asarray(record.labels).astype(bool).sum()),
                "support_pixels": int(np.asarray(record.support).astype(bool).sum()),
                "support_full": bool(np.asarray(record.support).all()),
                "reference_results": list(record.reference_results),
            }
            for record in records
        ]
        outcome_record = {
            "operation": "exemplar",
            "status": status,
            "requested_keys": requested_keys,
            "processed_keys": processed_keys,
            "reused_keys": reused_keys,
            "predictions": summary,
            "reference_ids": list(valid_reference_keys),
            "removed_invalid_references": [dict(item) for item in removed_tuple],
            "feature_view": request.feature_view,
            "fusion_mode": request.fusion_mode,
            "cpus": cpus,
            "support_type": support_type,
            "foreground_source": getattr(request.condition, "foreground_source", "annotation"),
            "reference_mode": request.reference_mode,
            "feature_identity": dict(source.identity),
            "feature_recipe": recipe.to_json(),
            "basis": {
                "source": basis_source,
                "artifact": None if request.basis_artifact is None else str(request.basis_artifact),
                "saved": None if request.save_basis is None else str(request.save_basis),
                "schema_version": None
                if basis is None
                else basis.metadata.get("schema_version"),
                "candidates": [] if basis is None else list(basis.candidates),
                "numerical_rank": None if basis is None else int(basis.numerical_rank),
            },
            "rank_selection": None
            if rank_selection is None
            else rank_selection.to_json(),
            "excluded_calibration_image_ids": []
            if rank_selection is None
            else list(rank_selection.excluded_image_ids),
            "manifest": {
                "sha256": manifest.sha256,
                "identity_digest": manifest.identity_digest,
                "dataset_id": manifest.dataset_id,
                "concept": manifest.concept,
                "species_condition": manifest.species_condition,
            },
        }
        return RunOutcome(
            status=status,
            exit_code=EXIT_COMPLETE,
            record=outcome_record,
        )
