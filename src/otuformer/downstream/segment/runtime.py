"""Segment runtime: validated requests, bounded execution and publication.

Each leaf validates its exact field set and inactive options before touching the
output directory, then runs the task-owned lifecycle. Preflight problems return
exit 2; a partial or runtime failure returns exit 1 after keeping successful
evidence; a complete run returns 0.
"""

from __future__ import annotations

from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import platform
import time
from typing import Any, Mapping

from ...utils.io import check_output_dir, prepare_output_dir
from ...vision.spatial_inference import validate_scale_identity
from ...vision.inference_views import plan_inference_sizes
from ...utils.progress import progress
from ...utils.reproducibility import deterministic_entry
from .artifacts import PredictionWriter, open_predictions, validate_artifact_names
from .inputs import (
    SegmentInputError,
    load_prediction_inventory,
    load_supervision,
)
from .records import RunOutcome

__all__ = [
    "run_discover",
    "run_evaluate",
    "run_predict",
    "run_train",
    "validate_request",
]

EXIT_COMPLETE = 0
EXIT_PARTIAL = 1
EXIT_INVALID = 2

_ACTIVE_RUN: ContextVar[dict[str, Any] | None] = ContextVar("segment_active_run", default=None)


def _precheck_training_attempt(request: Mapping[str, Any]) -> None:
    out = Path(request["out_dir"]).expanduser().resolve()
    pending = out.parent / f".{out.name}.segment-train-pending"
    if not pending.exists():
        return
    marker = pending / "attempt.json"
    if not marker.is_file():
        raise ValueError(f"training staging ownership is missing: {pending}")
    import json
    try:
        attempt = json.loads(marker.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"training staging ownership is unreadable: {pending}") from exc
    if attempt.get("version") != 1:
        raise ValueError("unknown training staging attempt version")
    eligible = bool(request.get("checkpoint")) and (request.get("augmentation") or "none") == "none" and not request.get("trainable_blocks", 0)
    if not eligible or attempt.get("destination") != str(out):
        raise ValueError("pending automatic training attempt requires its original training mode and destination")


def _precheck_training_parent(request: Mapping[str, Any]) -> None:
    """A branch must never write inside, or around, its parent run."""
    if not _given(request, "resume"):
        return
    resume = Path(request["resume"]).expanduser().absolute()
    out = Path(request["out_dir"]).expanduser().absolute()
    if resume.resolve() == (out / "head_latest.pth").resolve():
        return
    parent = resume.resolve().parent
    if not any((parent / name).exists() for name in ("run_marker.json", ".segment-attempt.json", "feature_cache")):
        return  # A standalone copied snapshot does not own its containing directory.
    pending = out.parent / f".{out.name}.segment-train-pending"
    lock = out.parent / f".{out.name}.segment-train.lock"
    protected = (parent, parent.parent / f".{parent.name}.segment-train-pending",
                 parent.parent / f".{parent.name}.segment-train.lock")
    for path in (out, pending, lock):
        candidate = path.resolve()
        for root in protected:
            root = root.resolve()
            if candidate == root or root in candidate.parents or candidate in root.parents:
                raise ValueError(f"branch output/staging overlaps parent recovery path: {path} and {root}")


@contextmanager
def training_lock(out_dir: Path):
    """One OS-owned writer per destination, across every training route."""
    import os
    import stat
    from .snapshots import require_managed_path

    out = Path(out_dir).expanduser().absolute()
    if out.is_symlink():
        raise ValueError("training destination must not be a symbolic link")
    out = out.resolve()
    lock = out.parent / f".{out.name}.segment-train.lock"
    require_managed_path(lock, out.parent)
    out.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(lock, flags | os.O_EXCL, 0o600)
        created = True
    except FileExistsError:
        fd = os.open(lock, flags, 0o600)
        created = False
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("training lock must be a regular file without hard-link aliases")
        if os.name == "nt":
            import msvcrt
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError(f"semantic train destination is busy: {out}") from exc
            try:
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"0")
                    os.fsync(fd)
                yield
            finally:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"semantic train destination is busy: {out}") from exc
            yield
    finally:
        os.close(fd)


def _run_lifecycle(operation: str, *, reraise_errors: bool = False):
    """Separate preflight rejection from failures after output preparation."""
    def decorate(runner):
        @wraps(runner)
        def wrapped(request, *, command_line: str | None = None, **kwargs):
            import sys

            state = {"operation": operation, "request": dict(request), "started": time.monotonic(),
                     "output": None, "logger": None, "terminal": sys.stdout,
                     "command_line": command_line, "explicit": kwargs.get("explicit_options", frozenset())}
            token = _ACTIVE_RUN.set(state)
            lock = None
            acquired = False
            try:
                if operation == "train":
                    validate_request("train", request, explicit_options=kwargs.get("explicit_options", frozenset()))
                    _precheck_training_parent(request)
                    lock = training_lock(Path(request["out_dir"]))
                    lock.__enter__()
                    acquired = True
                    _precheck_training_attempt(request)
                try:
                    outcome = runner(request, **kwargs)
                except (Exception, KeyboardInterrupt) as exc:
                    if state["output"] is None:
                        raise
                    interrupted = isinstance(exc, KeyboardInterrupt)
                    expected = isinstance(exc, (ValueError, OSError))
                    error = f"{type(exc).__name__}: {exc}"
                    if not interrupted and not expected:
                        import traceback

                        error += "\n" + traceback.format_exc()
                    outcome = RunOutcome(status="interrupted" if interrupted else "failed",
                                         exit_code=130 if interrupted else EXIT_PARTIAL,
                                         record={"error": error})
                    if reraise_errors:
                        elapsed = time.monotonic() - state["started"]
                        print(f"[Error] {error}")
                        _report_outputs(state["output"], operation, outcome, elapsed)
                        raise
                if state["output"] is not None:
                    elapsed = time.monotonic() - state["started"]
                    if outcome.record.get("error"):
                        print(f"[Error] {outcome.record['error']}")
                    _report_outputs(state["output"], operation, outcome, elapsed)
                return outcome
            finally:
                sys.stdout = state["terminal"]
                if state["logger"] is not None:
                    state["logger"].close()
                _ACTIVE_RUN.reset(token)
                if acquired:
                    lock.__exit__(None, None, None)
        return wrapped
    return decorate

_SOURCE_FIELDS = {"checkpoint", "spatial_input", "feature_branch", "feature_layers", "feature_norm", "extract_size"}
_COMPUTE_FIELDS = {"device", "batch_size", "num_workers", "cpus"}
_COMMON_FIELDS = {"out_dir", "overwrite"}
_EXPORT_FIELDS = {"save_object_crops", "megaregion_distance_px", "save_masked_image", "save_overlay", "output_bbox_format"}

DISCOVER_FIELDS = {
    "resume",
    *_COMMON_FIELDS,
    *_SOURCE_FIELDS,
    *_COMPUTE_FIELDS,
    *_EXPORT_FIELDS,
    "input_images_dir",
    "input_data",
    "spatial_input",
    "feature_source",
    "max_candidates",
    "graph_threshold",
    "min_candidate_area_fraction",
    "seed",
    "truth_data",
    "coco_instances",
    "categories",
    "annotations_complete",
    "input_bbox_format",
    "predictions",
    "group_column",
    "boundary_tolerance_px",
    "counts_reference",
    "coco_representation",
    "coco_mask_format",
    "deterministic",
}
TRAIN_FIELDS = {
    *_COMMON_FIELDS,
    *_SOURCE_FIELDS,
    *_COMPUTE_FIELDS,
    "input_images_dir",
    "train_data",
    "val_data",
    "coco_instances",
    "categories",
    "annotations_complete",
    "input_bbox_format",
    "group_column",
    "learning_rate",
    "weight_decay",
    "max_epochs",
    "seed",
    "early_stopping_patience",
    "save_every_epochs",
    "resume",
    "augmentation",
    "long_tail",
    "select_by",
    "boundary_weight",
    "arch",
    "upsample",
    "trainable_blocks",
    "backbone_learning_rate",
    "lr_schedule",
    "warmup_epochs",
    "feature_layer_preset",
    "feature_aggregation",
    "feature_fusion",
    "deterministic",
}
PREDICT_FIELDS = {
    "resume",
    *_COMMON_FIELDS,
    *_SOURCE_FIELDS,
    *_COMPUTE_FIELDS,
    *_EXPORT_FIELDS,
    "head",
    "input_images_dir",
    "input_data",
    "inference_mode",
    "tile_size",
    "tile_overlap",
    "connectivity",
    "min_region_score",
    "min_region_area_fraction",
    "refine_boundaries",
    "tta_scales",
    "categories",
    "feature_layer_preset",
    "feature_aggregation",
    "feature_fusion",
    "coco_representation",
    "coco_mask_format",
    "deterministic",
}
EVALUATE_FIELDS = {
    *_COMMON_FIELDS,
    "predictions",
    "truth_data",
    "coco_instances",
    "categories",
    "annotations_complete",
    "input_bbox_format",
    "group_column",
    "connectivity",
    "boundary_tolerance_px",
    "counts_reference",
    "cpus",
}

_FIELDS = {
    "discover": DISCOVER_FIELDS,
    "train": TRAIN_FIELDS,
    "predict": PREDICT_FIELDS,
    "evaluate": EVALUATE_FIELDS,
}


def _given(values: Mapping[str, Any], name: str) -> bool:
    value = values.get(name)
    return bool(value)


def validate_request(
    operation: str,
    values: Mapping[str, Any],
    *,
    explicit_options: frozenset[str] = frozenset(),
) -> None:
    """Reject unknown keys and combinations this leaf can never satisfy."""
    if values.get("resume") and operation in ("predict", "discover"):
        if values.get("overwrite") or values.get("predictions"):
            raise SegmentInputError("invalid_resume", "--resume is incompatible with --overwrite and offline --predictions")
    if operation == "predict":
        values = {"refine_boundaries": "guided", "min_region_score": 0.5, **values}
    if operation not in _FIELDS:
        raise SegmentInputError("unknown_operation", f"unknown segment operation {operation!r}")
    unknown = set(values) - _FIELDS[operation]
    if unknown:
        raise SegmentInputError(
            "unknown_option", f"unknown option(s) for segment {operation}: {sorted(unknown)}"
        )
    if not isinstance(values.get("deterministic", False), bool):
        raise SegmentInputError(
            "invalid_parameter", "deterministic must be a boolean"
        )
    deterministic = bool(values.get("deterministic", False))
    for option, choices in (("save_object_crops", ("none", "separate", "sheet", "megacrops")),
                            ("save_masked_image", ("none", "black", "binary", "color")),
                            ("save_overlay", ("none", "color", "color-fill", "monochrome"))):
        if option in values and values[option] not in choices:
            raise SegmentInputError("invalid_display_mode", f"{option} must be one of {choices}")
    if "megaregion_distance_px" in values:
        import math

        distance = values["megaregion_distance_px"]
        if isinstance(distance, bool) or not isinstance(distance, (int, float)) or not math.isfinite(distance) or distance < 0:
            raise SegmentInputError("invalid_parameter", "megaregion_distance_px must be finite and nonnegative")
    if operation in ("discover", "predict") and _given(values, "spatial_input") and not _given(values, "predictions"):
        if _needs_rgb(values) and not _given(values, "input_images_dir"):
            raise SegmentInputError("export_needs_images", "RGB exports or guided refinement need --input-images-dir with a cache; use --refine-boundaries none for cache-only prediction without RGB exports")
    if operation == "discover" and _given(values, "spatial_input") and values.get("feature_source") == "attention-k":
        raise SegmentInputError("cached_feature_source", "a cache stores block grids only; attention-k needs a checkpoint")
    if not _given(values, "out_dir"):
        raise SegmentInputError("missing_out_dir", "--out-dir is required")
    import math
    for name in ("batch_size", "max_epochs", "save_every_epochs", "max_candidates", "tile_size", "boundary_tolerance_px"):
        if values.get(name) is not None and int(values[name]) <= 0:
            raise SegmentInputError("invalid_parameter", f"{name} must be positive")
    if values.get("num_workers") is not None and int(values["num_workers"]) < 0:
        raise SegmentInputError("invalid_parameter", "num_workers must be nonnegative")
    if operation == "predict" and str(values.get("inference_mode") or "whole") == "whole" and "tile_overlap" in explicit_options:
        raise SegmentInputError("inactive_tile", "--tile-overlap applies only to sliding prediction")
    if operation == "discover" and not _given(values, "truth_data"):
        if any(_given(values, name) for name in ("coco_instances", "categories", "annotations_complete", "group_column", "boundary_tolerance_px", "counts_reference")):
            raise SegmentInputError("inactive_truth", "evaluation options require --truth-data")
    for name, choices in {"inference_mode": ("whole", "sliding"), "connectivity": (4, 8),
                          "feature_source": ("block-grid", "attention-k"), "output_bbox_format": ("xywh", "xyxy"),
                          "coco_representation": ("merged", "components", "both"),
                          "coco_mask_format": ("rle", "polygon", "both")}.items():
        if values.get(name) is not None and values[name] not in choices:
            raise SegmentInputError("invalid_parameter", f"{name} must be one of {choices}")
    if operation in ("train", "predict"):
        preset = values.get("feature_layer_preset")
        if preset is not None and preset not in ("last", "last4", "distributed4"):
            raise SegmentInputError(
                "invalid_parameter",
                "feature_layer_preset must be one of ('last', 'last4', 'distributed4')",
            )
        fusion = values.get("feature_fusion")
        if fusion is not None and fusion not in ("single-stage", "same-grid", "multi-scale"):
            raise SegmentInputError(
                "invalid_parameter",
                "feature_fusion must be one of ('single-stage', 'same-grid', 'multi-scale')",
            )
        aggregation = values.get("feature_aggregation")
        if aggregation is not None and aggregation not in ("per-layer", "mean", "concat", "weighted-sum"):
            raise SegmentInputError(
                "invalid_parameter",
                "feature_aggregation must be one of ('per-layer', 'mean', 'concat', 'weighted-sum')",
            )
        if values.get("feature_layers") not in (None, "") and preset is not None:
            raise SegmentInputError(
                "invalid_parameter",
                "--feature-layers and --feature-layer-preset are mutually exclusive",
            )
    if operation == "discover":
        from .discovery import DiscoveryPolicy

        DiscoveryPolicy(graph_threshold=values.get("graph_threshold", 0.2),
                        min_candidate_area_fraction=values.get("min_candidate_area_fraction", 0.0)).validate()
    source = _given(values, "checkpoint") + _given(values, "spatial_input")
    offline_discovery = operation == "discover" and _given(values, "predictions")
    if operation == "discover" and offline_discovery:
        if source:
            raise SegmentInputError(
                "inactive_model", "offline discovery evaluation takes no model/source"
            )
        for name in ("device", "batch_size", "num_workers", "input_data", "input_images_dir", "graph_threshold", "min_candidate_area_fraction", "deterministic"):
            if name in explicit_options or (name == "deterministic" and deterministic):
                raise SegmentInputError(
                    "inactive_option",
                    f"{name} is inactive for offline discovery evaluation",
                )
        if "coco_representation" in explicit_options:
            raise SegmentInputError(
                "inactive_option",
                "coco_representation is inactive for offline discovery evaluation",
            )
        if "coco_mask_format" in explicit_options:
            raise SegmentInputError(
                "inactive_option",
                "coco_mask_format is inactive for offline discovery evaluation",
            )
        if not _given(values, "truth_data") or not _given(values, "coco_instances"):
            raise SegmentInputError(
                "missing_truth",
                "offline discovery evaluation needs --truth-data and --coco-instances",
            )
        return
    if operation == "predict" or (operation == "discover" and not offline_discovery):
        from .coco_exports import preflight_coco_export
        from ...data.masks import MaskDependencyError

        try:
            preflight_coco_export(
                str(values.get("coco_representation") or "both"),
                str(values.get("coco_mask_format") or "rle"),
            )
        except MaskDependencyError as exc:
            raise SegmentInputError("missing_dependency", str(exc)) from exc
    if operation != "evaluate" and source != 1:
        raise SegmentInputError(
            "ambiguous_source",
            "pass exactly one of --checkpoint or --spatial-input",
        )
    if deterministic and operation in ("discover", "predict") and _given(values, "spatial_input"):
        raise SegmentInputError(
            "deterministic_needs_checkpoint",
            "--deterministic requires online checkpoint encoding; cached spatial input is read-only",
        )
    if operation == "evaluate":
        for name in ("checkpoint", "spatial_input", "device", "batch_size", "num_workers", "input_images_dir"):
            if _given(values, name) or name in explicit_options:
                raise SegmentInputError(
                    "inactive_option", f"{name} is inactive for semantic evaluation"
                )
        if not (_given(values, "predictions") and _given(values, "truth_data") and _given(values, "coco_instances")):
            raise SegmentInputError(
                "missing_input",
                "semantic evaluation needs --predictions, --truth-data and --coco-instances",
            )
        return
    if operation == "train":
        if not (_given(values, "train_data") and _given(values, "val_data") and _given(values, "coco_instances")):
            raise SegmentInputError(
                "missing_input",
                "semantic training needs --train-data, --val-data and --coco-instances",
            )
        if _given(values, "input_images_dir") is False and not _given(values, "spatial_input"):
            raise SegmentInputError(
                "missing_images",
                "checkpoint training needs --input-images-dir",
            )
        arch = str(values.get("arch") or "decoder")
        if arch not in ("linear", "decoder"):
            raise SegmentInputError("invalid_parameter", "arch must be linear or decoder")
        requested_upsample = values.get("upsample")
        upsample = (1 if arch == "linear" else 4) if requested_upsample in (None, 0) else int(requested_upsample)
        if upsample not in (1, 2, 4):
            raise SegmentInputError("invalid_parameter", "upsample must be 1, 2 or 4")
        if arch == "linear" and upsample != 1:
            raise SegmentInputError(
                "invalid_parameter", "a linear head cannot upsample; use --head-arch decoder"
            )
        if int(values.get("trainable_blocks") or 0) < 0:
            raise SegmentInputError("invalid_parameter", "trainable_blocks must be non-negative")
        if int(values.get("trainable_blocks") or 0) and _given(values, "spatial_input"):
            raise SegmentInputError(
                "tuned_blocks_need_checkpoint",
                "--trainable-blocks needs online encoding: a cache holds untuned features",
            )
        if str(values.get("select_by") or "miou") not in ("miou", "boundary-iou"):
            raise SegmentInputError(
                "invalid_parameter", "select_by must be miou or boundary-iou"
            )
        boundary_weight = float(values.get("boundary_weight") or 0.0)
        if not math.isfinite(boundary_weight) or boundary_weight < 0:
            raise SegmentInputError(
                "invalid_parameter", "boundary_weight must be finite and non-negative"
            )
        schedule = str(values.get("lr_schedule") or "constant")
        if schedule not in ("constant", "warmup-cosine"):
            raise SegmentInputError("invalid_parameter", "--lr-schedule must be constant or warmup-cosine")
        from otuformer.training.lr_ledger import (
            resolve_new_run_warmup,
            validate_warmup_epochs,
        )
        if values.get("resume"):
            try:
                validate_warmup_epochs(values.get("warmup_epochs"))
            except ValueError as exc:
                raise SegmentInputError("invalid_parameter", str(exc)) from exc
        else:
            try:
                resolve_new_run_warmup(
                    schedule,
                    values.get("warmup_epochs"),
                    explicit="warmup_epochs" in explicit_options,
                )
            except ValueError as exc:
                raise SegmentInputError("invalid_parameter", str(exc)) from exc
        if (
            str(values.get("augmentation") or "none") in ("conservative", "native")
            and _given(values, "spatial_input")
        ):
            raise SegmentInputError(
                "augmentation_needs_images",
                "conservative augmentation needs fresh RGB; a spatial cache fixes its views",
            )
        return
    if operation == "predict":
        if _given(values, "checkpoint") and not _given(values, "input_images_dir"):
            raise SegmentInputError("missing_images", "checkpoint prediction needs --input-images-dir")
        if _given(values, "spatial_input") and values.get("inference_mode") == "sliding":
            raise SegmentInputError("sliding_needs_images", "sliding prediction requires a checkpoint and original RGB")
        if not _given(values, "head"):
            raise SegmentInputError("missing_head", "semantic prediction needs --head")
        if str(values.get("inference_mode") or "whole") == "whole" and _given(values, "tile_size"):
            raise SegmentInputError(
                "inactive_tile", "--tile-size applies only to --inference-mode sliding"
            )
        if str(values.get("inference_mode") or "whole") == "sliding" and not _given(values, "tile_size"):
            raise SegmentInputError(
                "missing_tile", "sliding prediction requires --tile-size"
            )
        wants_exports = _needs_rgb(values)
        if (
            wants_exports
            and _given(values, "spatial_input")
            and not _given(values, "input_images_dir")
        ):
            raise SegmentInputError(
                "export_needs_images",
                "RGB exports read original pixels: pass --input-images-dir with a cache",
            )
        overlap = float(values.get("tile_overlap", 0.25))
        if not math.isfinite(overlap) or not 0 <= overlap < 1:
            raise SegmentInputError("invalid_overlap", "--tile-overlap must be in [0,1)")
        if "extract_size" in explicit_options:
            raise SegmentInputError(
                "inactive_option",
                "--extract-size is inactive for semantic prediction: the fitted head "
                "fixes the network size, so the option must be omitted",
            )
        scales = tuple(values.get("tta_scales") or ())
        for size in scales:
            if isinstance(size, bool) or int(size) <= 0:
                raise SegmentInputError(
                    "invalid_parameter", "--tta-scales values must be positive integers"
                )
        if scales and _given(values, "spatial_input"):
            raise SegmentInputError(
                "tta_needs_checkpoint",
                "--tta-scales needs online encoding: a spatial cache stores one size",
            )
        if str(values.get("refine_boundaries") or "none") not in ("none", "guided"):
            raise SegmentInputError(
                "invalid_parameter", "refine_boundaries must be none or guided"
            )
        for name in ("min_region_score", "min_region_area_fraction"):
            value = values.get(name, 0.0)
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise SegmentInputError(
                    "invalid_parameter", f"{name} must be a finite number in [0,1]"
                ) from None
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise SegmentInputError(
                    "invalid_parameter", f"{name} must be a finite number in [0,1]"
                )
        return
    if operation == "discover":
        if _given(values, "truth_data") and not _given(values, "coco_instances"):
            raise SegmentInputError(
                "missing_coco", "discovery evaluation needs --coco-instances"
            )
        if not _given(values, "input_images_dir") and not _given(values, "spatial_input"):
            raise SegmentInputError(
                "missing_images",
                "online discovery needs --input-images-dir or a completed spatial product",
            )



def _tta_identity_problems(reference: Mapping[str, Any], other: Mapping[str, Any]) -> list[str]:
    """Compatibility wrapper over the shared scale-identity validator."""
    return validate_scale_identity(reference, other)


def _tta_sources(request: Mapping[str, Any], base: Mapping[str, Any], sizes: "tuple[int, ...]"):
    """Open one extra feature source per requested scale."""
    from .features import prepare_source

    sources = []
    for size in sizes:
        kwargs = _source_kwargs({**request, "extract_size": size})
        sources.append(prepare_source(**kwargs, purpose="semantic"))
    return sources


def _request_fusion_recipe(source: Any, request: Mapping[str, Any]):
    from ...vision.spatial_fusion import resolve_spatial_fusion

    layers = tuple(getattr(source, "layers", (source.layer,)))
    widths = tuple(int(value) for value in source.source_widths)
    kind = str(request.get("feature_fusion") or "single-stage")
    aggregation = request.get("feature_aggregation")
    return resolve_spatial_fusion(
        layers, widths, kind=kind, aggregation=aggregation
    )


def _source_kwargs(values: Mapping[str, Any]) -> dict[str, Any]:
    kwargs = {
        "checkpoint": Path(values["checkpoint"]) if _given(values, "checkpoint") else None,
        "spatial_input": Path(values["spatial_input"]) if _given(values, "spatial_input") else None,
        "branch": str(values.get("feature_branch") or "teacher"),
        "layer": values.get("feature_layers") or None,
        "feature_norm": str(values.get("feature_norm") or "backbone"),
        "extract_size": values.get("extract_size", "auto"),
        "device": str(values.get("device") or "auto"),
    }
    if values.get("feature_layer_preset") is not None:
        kwargs["layer_preset"] = values.get("feature_layer_preset")
    return kwargs


def _input_paths(request: Mapping[str, Any], *extra: Path) -> tuple[Path, ...]:
    """Every file/directory this run reads, resolved before any cleanup."""
    paths: list[Path] = []
    for name in (
        "checkpoint",
        "spatial_input",
        "head",
        "resume",
        "predictions",
        "input_images_dir",
        "input_data",
        "truth_data",
        "coco_instances",
        "train_data",
        "val_data",
    ):
        if _given(request, name) and not isinstance(request[name], bool):
            paths.append(Path(request[name]).expanduser())
    for path in extra:
        if path is not None:
            paths.append(Path(path))
    return tuple(dict.fromkeys(paths))


def _precheck_out_dir(
    request: Mapping[str, Any], *, allow_existing: bool = False
) -> None:
    """Refuse a destructive --overwrite before any source is loaded."""
    try:
        if _given(request, "predictions"):
            product = Path(request["predictions"]).expanduser().resolve()
            output = Path(request["out_dir"]).expanduser().resolve()
            if output == product or product in output.parents:
                raise ValueError("evaluation output must be outside the input prediction product, including with --overwrite")
        check_output_dir(
            Path(request["out_dir"]),
            overwrite=bool(request.get("overwrite")),
            allow_existing=allow_existing or request.get("resume") is True,
            protected_paths=_input_paths(request),
        )
    except ValueError as exc:
        raise SegmentInputError("output_clears_input", str(exc)) from exc


def _prepare_out_dir(
    request: Mapping[str, Any],
    protected: tuple[Path, ...],
    *,
    allow_existing: bool = False,
) -> Path:
    out_dir = Path(request["out_dir"])
    prepare_output_dir(
        out_dir,
        overwrite=bool(request.get("overwrite")),
        allow_existing=allow_existing or request.get("resume") is True,
        protected_paths=protected,
    )
    _start_run_logging(
        request,
        out_dir,
        append=allow_existing or request.get("resume") is True,
    )
    return out_dir


def _start_run_logging(
    request: Mapping[str, Any],
    out_dir: Path,
    *,
    append: bool = False,
) -> None:
    """Initialize the shared console/file logger for an already-prepared output."""
    state = _ACTIVE_RUN.get()
    if state is None:
        return
    from ...utils.logging import TeeLogger, log_block
    from .snapshots import require_managed_path
    import sys

    path = require_managed_path(_log_path(out_dir, str(state["operation"])), out_dir)
    logger = TeeLogger(path, append=append)
    state["logger"] = logger
    state["output"] = out_dir
    sys.stdout = logger
    if state["command_line"]:
        print(f"Command: {state['command_line']}")
    requested = {
        key: value
        for key, value in state["request"].items()
        if key in state["explicit"]
    }
    log_block("Requested settings", _log_value(requested))
    log_block("Effective settings", _log_value(state["request"]))
    if request.get("resume"):
        print(f"[Resume] from {request['resume']}")
    # No environment/dependency dump here: the logging contract forbids it,
    # and this line is the segment's run marker, not a provenance record.
    if state["operation"] != "train":
        _log_run(out_dir, state["operation"], {"status": "started"})


def _apply_cpu_budget(cpus: Any) -> int | None:
    """Bound this stage's numerical threads; <=0 leaves the library default."""
    if cpus is None:
        return None
    value = int(cpus)
    if value <= 0:
        return None
    import torch

    torch.set_num_threads(value)
    try:  # bound BLAS pools too when threadpoolctl is present
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=value)
    except Exception:  # noqa: BLE001 - optional dependency only bounds BLAS
        pass
    return value


def _log_value(value):
    """JSON-compatible form so `log_block` needs no `default=str` crutch."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _log_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_log_value(item) for item in value]
    return value


def _log_path(out_dir: Path, operation: str) -> Path:
    """The leaf run log lives beside sibling command logs, not in the product root."""
    return Path(out_dir) / "logs" / f"downstream-segment-{operation}.log"


def _log_run(out_dir: Path, operation: str, payload: Mapping[str, Any]) -> None:
    """Print readable stage records through the shared console/file logger."""
    from contextlib import redirect_stdout
    import json
    from ...utils.logging import TeeLogger, log_block
    from .snapshots import require_managed_path

    def report() -> None:
        if operation == "train" and payload.get("status") == "epoch_complete":
            summary = payload.get("summary")
            if summary is not None:
                from ...training.epoch_reporting import format_epoch_summary

                print(format_epoch_summary(summary))
                return
            keys = ("epoch", "updates", "lr", "ce", "dice", "total", "foreground_miou", "foreground_mdice", "foreground_boundary_iou")
            details = " ".join(f"{key}={value:.6g}" if isinstance(value, float) else f"{key}={value}"
                               for key in keys if (value := payload.get(key)) is not None)
            print(f"[Info] Segment train: epoch_complete {details}")
            return
        if "status" in payload:
            print(f"[Info] Segment {operation}: {payload['status']}")
        for key, value in payload.items():
            if key == "status":
                continue
            if isinstance(value, Mapping):
                # Structured values are blocks, never a one-line JSON dump.
                log_block(key.replace("_", " ").capitalize(), value)
            elif isinstance(value, (list, tuple)):
                print(f"[Info] {key}: {len(value)} item(s)")
            else:
                print(f"[Info] {key}: {value}")

    state = _ACTIVE_RUN.get()
    from tqdm import tqdm
    import sys

    # Clear stderr progress before stdout logs, then redraw the active bars.
    with tqdm.external_write_mode(file=sys.stderr):
        if state is not None and state.get("logger") is not None:
            report()
        else:
            # Direct head calls have no runtime lifecycle to own the stream.
            logger = TeeLogger(require_managed_path(_log_path(Path(out_dir), operation), out_dir), append=True)
            try:
                with redirect_stdout(logger):
                    report()
            finally:
                logger.close()


def _published_prediction_roots(out_dir: Path) -> list[Path]:
    roots: list[Path] = []
    for candidate in (out_dir, out_dir / "predictions"):
        if candidate in roots:
            continue
        manifest = candidate / "prediction_manifest.json"
        if not manifest.is_file() or manifest.is_symlink():
            continue
        try:
            open_predictions(candidate)
        except Exception:
            continue
        roots.append(candidate)
    return roots


def _report_outputs(out_dir: Path, operation: str, outcome: RunOutcome, elapsed: float) -> list[str]:
    """Report closed outputs without listing every image/crop on the console."""
    import json

    artifacts: list[str] = []
    failed = outcome.status in ("failed", "interrupted")
    prediction_operation = operation in ("discover", "predict", "regions", "exemplar")
    published = bool(_published_prediction_roots(out_dir))
    if operation == "exemplar":
        published = (out_dir / "manifest.json").is_file() and not (out_dir / "manifest.json").is_symlink()
    if failed and prediction_operation and not published:
        print(
            f"[Error] No finalized {operation} product was published under {out_dir}; "
            "intermediate files are left unverified."
        )
        print(f"[Error] Segment {operation}: {outcome.status} in {elapsed:.2f} s.")
        return artifacts
    roots = [out_dir]
    if (out_dir / "predictions").is_dir():
        roots.append(out_dir / "predictions")
    if (out_dir / "evaluation").is_dir() and not (failed and prediction_operation):
        roots.append(out_dir / "evaluation")
    for root in roots:
        for path in sorted(root.iterdir()):
            if path.is_symlink() or path.name.startswith("."):
                continue
            if path.is_file() and path.suffix in (".csv", ".json", ".pth", ".pdf"):
                artifacts.append(path.relative_to(out_dir).as_posix())
        for relative in ("logs", "labels", "support", "regions", "components", "coco", "crops", "masked", "overlay", "reference_results"):
            path = root / relative
            if path.is_dir() and not path.is_symlink():
                artifacts.append(path.relative_to(out_dir).as_posix())
        manifest = root / "prediction_manifest.json"
        if manifest.is_file() and not manifest.is_symlink():
            payload = json.loads(manifest.read_text())
            rows = payload["images"]
            successful = [row for row in rows if row["status"] == "success"]
            count_name = "candidates" if payload["task"] == "discovery" else "regions"
            message = (f"[Info] Predictions: {len(successful)}/{len(rows)} images successful, "
                       f"{sum(int(row.get('region_count', 0)) for row in successful)} {count_name}.")
            print(message)
        if operation == "exemplar" and root == out_dir and not failed:
            requested = list(outcome.record.get("requested_keys") or ())
            predictions = list(outcome.record.get("predictions") or ())
            found = sum(1 for item in predictions if item.get("status") == "found")
            print(
                f"[Info] Predictions: {len(predictions)}/{len(requested)} images successful, "
                f"{found} found."
            )
        summary_path = root / "summary.json"
        if (
            summary_path.is_file()
            and not summary_path.is_symlink()
            and not (failed and prediction_operation)
        ):
            summary = json.loads(summary_path.read_text())
            metrics = summary.get("metrics") or {}
            message = f"[Info] Evaluation: {summary.get('status')}; " + ", ".join(
                f"{name}={metrics.get(name)}" for name in (
                    "foreground_miou", "foreground_mdice", "pixel_accuracy",
                    "foreground_boundary_iou", "foreground_hd95_median_px",
                    "foreground_fn_share"))
            print(message)
    for relative in artifacts:
        message = f"[Saved] {out_dir / relative}"
        print(message)
    # Exactly one terminal record, last, without CLI exit-code plumbing.
    if outcome.status in ("failed", "interrupted"):
        print(f"[Error] Segment {operation}: {outcome.status} in {elapsed:.2f} s.")
    elif operation == "train":
        from ...training.epoch_reporting import format_training_end

        print(format_training_end(
            "Segment",
            status="completed",
            reason=str(outcome.record.get("stop_reason", "horizon")),
            epoch=int(outcome.record.get("last_epoch", outcome.record.get("best_epoch", 0))),
            optimizer_update=outcome.record.get("updates"),
            selection="monitor",
            monitor=outcome.record.get("monitor"),
            best_epoch=outcome.record.get("best_epoch"),
            best_value=outcome.record.get("best_score"),
        ))
    else:
        print(f"[Info] Segment {operation}: {outcome.status} in {elapsed:.2f} s.")
    return artifacts


def _needs_rgb(request: Mapping[str, Any]) -> bool:
    return bool(
        request.get("save_object_crops", "none") != "none"
        or request.get("save_overlay", "none") != "none"
        or request.get("save_masked_image", "none") == "black"
        or request.get("refine_boundaries", "none") != "none"
    )


def _export_rgb(request: Mapping[str, Any], row: Any, source: Any):
    """Verified original pixels for RGB exports, or None when none were asked."""
    wants = _needs_rgb(request)
    if not wants:
        return None
    import io

    import numpy as np
    from PIL import Image

    from ...data.provenance import read_verified_bytes, snapshot_bytes

    if row.image_snapshot is not None:
        data = read_verified_bytes(row.image_snapshot)
    else:
        if not _given(request, "input_images_dir"):
            raise SegmentInputError(
                "export_needs_images",
                "RGB exports or guided refinement need --input-images-dir: a cache stores no pixels; use --refine-boundaries none for cache-only prediction without RGB exports",
            )
        from ...data.paths import resolve_reference

        _key, path = resolve_reference(
            Path(request["input_images_dir"]), row.image_key, basename_fallback=False
        )
        data, snapshot = snapshot_bytes(path)
        if snapshot.sha256 != row.image_sha256:
            raise SegmentInputError(
                "export_identity_mismatch",
                f"image {row.image_key!r} bytes do not match the cached identity",
            )
    with Image.open(io.BytesIO(data)) as image:
        # Preserve source alpha for displays; inference still uses the RGB channels.
        has_alpha = "A" in image.getbands() or "transparency" in image.info
        return np.asarray(image.convert("RGBA" if has_alpha else "RGB"))



def _preflight_tta_windows(
    request: Mapping[str, Any], inventory: Any, scale_count: int
) -> None:
    """Refuse an over-budget multi-scale request before any output cleanup."""
    if str(request.get("inference_mode") or "whole") != "sliding":
        return
    from .prediction import smallest_tile_within_budget, total_windows

    tile = int(request.get("tile_size") or 0)
    overlap = float(request.get("tile_overlap", 0.25))
    for row in inventory.rows:
        planned = total_windows(
            row.width, row.height, tile_size=tile, overlap=overlap, scale_count=scale_count
        )
        if planned <= 8192:
            continue
        suggestion = smallest_tile_within_budget(
            row.width, row.height, overlap=overlap, scale_count=scale_count, start=tile
        )
        hint = (
            f"use --tile-size {suggestion} or larger"
            if suggestion is not None
            else "reduce --tta-scales or disable sliding"
        )
        raise SegmentInputError(
            "tta_window_budget",
            f"{row.image_key!r} would need {planned} windows across {scale_count} scales "
            f"(tile {tile}, overlap {overlap}); the cross-scale limit is 8192 per image; "
            f"{hint}",
        )


def _preflight_prediction(request: Mapping[str, Any], inventory: Any, source: Any) -> None:
    """Reject deterministic per-source failures before replacing prior results."""
    from .prediction import plan_windows

    validate_artifact_names(inventory.requested_keys, save_object_crops=str(request.get("save_object_crops", "none")))
    for row in inventory.rows:
        if request.get("inference_mode") == "sliding":
            plan_windows(row.width, row.height, tile_size=int(request["tile_size"]),
                         overlap=float(request.get("tile_overlap", 0.25)))
        if _needs_rgb(request):
            _export_rgb(request, row, source)


def _export_kwargs(request: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "output_bbox_format": str(request.get("output_bbox_format") or "xywh"),
        "save_object_crops": request.get("save_object_crops", "none"),
        "megaregion_distance_px": float(request.get("megaregion_distance_px", 5.0)),
        "save_masked_image": request.get("save_masked_image", "none"),
        "save_overlay": request.get("save_overlay", "none"),
    }


def _discovery_reference(request: Mapping[str, Any]) -> tuple[str, int]:
    """Resolve discovery's single reference category from the truth COCO."""
    from ...data.coco import load_coco_source

    payload, _snapshot = load_coco_source(Path(request["coco_instances"]))
    by_name: dict[str, list[int]] = {}
    for category in payload.get("categories") or []:
        if isinstance(category, dict) and isinstance(category.get("name"), str):
            by_name.setdefault(category["name"].strip(), []).append(int(category["id"]))
    requested = tuple(request.get("categories") or ())
    if requested:
        if len(requested) != 1:
            raise SegmentInputError(
                "discovery_reference",
                "discovery evaluation needs exactly one --categories reference name",
            )
        name = requested[0].strip()
    else:
        named = [name for name in by_name if name]
        if len(named) != 1:
            raise SegmentInputError(
                "discovery_reference",
                "this COCO source is multi-category; pass exactly one --categories "
                "reference name for discovery evaluation",
            )
        name = named[0]
    matches = by_name.get(name, [])
    if len(matches) != 1:
        raise SegmentInputError(
            "unknown_category",
            f"discovery reference {name!r} is missing or ambiguous in the COCO source",
        )
    return name, int(matches[0])


def _discovery_schema(request: Mapping[str, Any]):
    from .records import ClassSchema

    name, source_id = _discovery_reference(request)
    return ClassSchema.build((name,), (source_id,))


@_run_lifecycle("discover")
@deterministic_entry
def run_discover(
    request: Mapping[str, Any], *, explicit_options: frozenset[str] = frozenset()
) -> RunOutcome:
    from .discovery import DiscoveryPolicy, discover
    from .evaluation import evaluate_product, preflight_evaluation
    from .features import prepare_source

    validate_request("discover", request, explicit_options=explicit_options)
    from . import recovery
    recovery.preflight_resume(request, "discover")
    _precheck_out_dir(request)
    cpus = _apply_cpu_budget(request.get("cpus"))
    if _given(request, "predictions"):
        product = open_predictions(Path(request["predictions"]), expected_task="discovery")
        reference, _ = _discovery_reference(request)
        truth = load_supervision(
            Path(request["truth_data"]),
            coco_instances=Path(request["coco_instances"]),
            image_root=Path(request["input_images_dir"]) if _given(request, "input_images_dir") else None,
            categories=(reference,),
            group_column=request.get("group_column"),
            annotations_complete=bool(request.get("annotations_complete")),
            input_bbox_format=str(request.get("input_bbox_format") or "xywh"),
            published_images=_published_identities(product),
            allow_missing_published=True,
        )
        preflight_evaluation(product, truth, boundary_tolerance_px=request.get("boundary_tolerance_px"),
                             counts_reference=request.get("counts_reference"))
        out = _prepare_out_dir(request, _input_paths(request, *truth.protected_paths))
        result = evaluate_product(product, truth, out_dir=out,
                                  boundary_tolerance_px=request.get("boundary_tolerance_px"),
                                  counts_reference=request.get("counts_reference"))
        _log_run(out, "discover", {"status": result["status"], "cpus": cpus})
        return RunOutcome(
            status="complete" if result["status"] == "complete" else "partial",
            exit_code=EXIT_COMPLETE if result["status"] == "complete" else EXIT_PARTIAL,
            record=result,
        )
    from . import recovery
    observed = {}
    with prepare_source(**_source_kwargs(request), purpose="discover") as source:
        inventory = load_prediction_inventory(
            image_root=Path(request["input_images_dir"]) if source.online else None,
            selection=Path(request["input_data"]) if _given(request, "input_data") else (
                Path(request["truth_data"]) if _given(request, "truth_data") else None),
            spatial_reader=None if source.online else source._reader,
            on_source_bytes=lambda key, digest: observed.__setitem__(key, digest),
        )
        observed.update({row.image_key: row.image_sha256 for row in inventory.rows})
        binding, journal = recovery.prepare(request, inventory, observed, "discover")
        joint = _given(request, "truth_data")
        schema = _discovery_schema(request) if joint else _discovery_schema_default()
        truth = None
        if joint:
            # Truth is prepared before any output is cleared; a failed image is
            # reflected by the evaluator's coverage gate, not by a missing file.
            truth = load_supervision(
                Path(request["truth_data"]),
                coco_instances=Path(request["coco_instances"]),
                image_root=None,
                categories=(schema.names[0],),
                group_column=request.get("group_column"),
                annotations_complete=bool(request.get("annotations_complete")),
                input_bbox_format=str(request.get("input_bbox_format") or "xywh"),
                published_images={
                    row.image_key: {
                        "width": row.width,
                        "height": row.height,
                        "image_sha256": row.image_sha256,
                    }
                    for row in inventory.rows
                },
                allow_missing_published=True,
            )
        _preflight_prediction(request, inventory, source)
        protected = _input_paths(request, *inventory.protected_paths)
        if truth is not None:
            protected = tuple(dict.fromkeys((*protected, *truth.protected_paths)))
        out = _prepare_out_dir(request, protected)
        journal = recovery.activate(request, binding, journal, observed, "discover")
        product_dir = out / "predictions" if joint else out
        (product_dir / "prediction_manifest.json").unlink(missing_ok=True)
        writer = PredictionWriter(
            product_dir,
            task="discovery",
            schema=schema,
            provenance={
                "megaregion_distance_px": float(request.get("megaregion_distance_px", 5.0)),
                "save_object_crops": request.get("save_object_crops", "none"),
                "feature": dict(source.identity),
                "seed": int(request.get("seed") or 42),
                "connectivity": int(request.get("connectivity") or 8),
            },
            output_bbox_format=str(request.get("output_bbox_format") or "xywh"),
            requested_keys=inventory.requested_keys,
            images={
                row.image_key: {
                    "width": row.width,
                    "height": row.height,
                    "image_sha256": row.image_sha256,
                }
                for row in inventory.rows
            },
        )
        policy = DiscoveryPolicy(graph_threshold=request.get("graph_threshold", 0.2),
                                 min_candidate_area_fraction=request.get("min_candidate_area_fraction", 0.0))
        failures: dict[str, tuple[str, ...]] = dict(inventory.failures)
        feature_source = str(request.get("feature_source") or "block-grid")
        batch_size = max(1, int(request.get("batch_size") or 32))
        rows = []
        for row in inventory.rows:
            try:
                if recovery.reuse(writer, journal, row.image_key, rgb=_export_rgb(request, row, source), export_options=_export_kwargs(request)):
                    if journal.aliases_for(row.image_key):
                        failures[row.image_key] = ("source_key_changed",)
                    continue
            except Exception as exc:
                failures[row.image_key] = (type(exc).__name__, str(exc))
                continue
            rows.append(row)
        for start in progress(range(0, len(rows), batch_size), desc="Discover", unit="batch"):
            chunk = rows[start : start + batch_size]
            try:
                grids = list(
                    source.iter_grids(
                        chunk,
                        feature_source=feature_source,
                        batch_size=len(chunk),
                        num_workers=int(request.get("num_workers") or 0),
                    )
                )
            except Exception:  # noqa: BLE001 - retry individually to isolate a bad row
                grids = []
                successful_rows = []
                for row in chunk:
                    try:
                        grid = next(source.iter_grids(
                            [row], feature_source=feature_source, batch_size=1,
                            num_workers=int(request.get("num_workers") or 0)))
                    except Exception as exc:  # noqa: BLE001 - single-image failure
                        failures[row.image_key] = (type(exc).__name__, str(exc))
                    else:
                        grids.append(grid)
                        successful_rows.append(row)
                chunk = successful_rows
            for row, grid in zip(chunk, grids):
                try:
                    prediction = discover(
                        grid,
                        policy=policy,
                        max_candidates=request.get("max_candidates"),
                    )
                    if prediction.diagnostics.get("stop_reason") == "solver_failure":
                        failures[row.image_key] = ("solver_failure",)
                        continue
                    if prediction.image_key != row.image_key:
                        journal.bind_alias(prediction.image_key, row.image_key)
                        failures[row.image_key] = ("source_key_changed",)
                    writer.add(
                        prediction,
                        rgb=_export_rgb(request, row, source),
                        journal=journal,
                        **_export_kwargs(request),
                    )
                except Exception as exc:  # noqa: BLE001 - keep successful rows
                    failures[row.image_key] = (type(exc).__name__,)
        status = "complete" if not failures else "partial"
        recovery.finalize(
            writer,
            journal,
            status=status,
            failures=failures,
            coco_representation=str(request.get("coco_representation") or "both"),
            coco_mask_format=str(request.get("coco_mask_format") or "rle"),
        )
    record: dict[str, Any] = {"product": str(product_dir), "failures": failures}
    if truth is not None:
        evaluation = evaluate_product(
            open_predictions(product_dir, expected_task="discovery"),
            truth,
            out_dir=out / "evaluation",
            boundary_tolerance_px=request.get("boundary_tolerance_px"),
            counts_reference=request.get("counts_reference"),
        )
        record["evaluation"] = evaluation["status"]
        if evaluation["status"] != "complete":
            status = "partial"
    recovery.publish(journal, product_dir, complete=status == "complete")
    discover_payload = {
        "status": status,
        "product": str(product_dir),
        "failures": list(failures),
    }
    if failures:
        discover_payload["failure detail"] = str(product_dir / "prediction_manifest.json")
    _log_run(
        out,
        "discover",
        {
            **discover_payload,
            "cpus": cpus,
        },
    )
    return RunOutcome(
        status=status,
        exit_code=EXIT_COMPLETE if status == "complete" else EXIT_PARTIAL,
        record=record,
    )


def _discovery_schema_default():
    from .records import ClassSchema

    return ClassSchema.build(("foreground",), (1,))


def _published_identities(product) -> dict[str, dict[str, Any]]:
    return {
        key: {
            "width": row["width"],
            "height": row["height"],
            "image_sha256": row["image_sha256"],
        }
        for key, row in product.index.items()
        if row.get("status") == "success"
    }


def _attempt_write(path: Path, record: Mapping[str, Any]) -> None:
    import json
    from .snapshots import require_managed_path
    temporary = require_managed_path(path.with_suffix(".tmp"), path.parent)
    temporary.write_text(json.dumps(dict(record), sort_keys=True))
    temporary.replace(path)


def _attempt_inventory(root: Path, owned: list[str]) -> None:
    """Never clean an attempt containing paths not reserved by that attempt."""
    from .snapshots import require_managed_path
    allowed = set(owned)
    for path in root.rglob("*"):
        require_managed_path(path, root)
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            if not any(name.startswith(relative + "/") for name in allowed):
                raise ValueError(f"unowned directory in training attempt: {path}")
        elif relative not in allowed:
            raise ValueError(f"unowned file in training attempt: {path}")


def _automatic_training(source, train, val, settings, request, protected, resume, state):
    import json
    import shutil
    import uuid
    from ...data.provenance import canonical_digest
    from .features import cache_training_source
    from .head import preflight_fit, _validate_settings, _checkpoint_identity, _resume_ledger, _require_disjoint
    from .snapshots import (_compare_identity, require_managed_path, repair_training_pair,
                            read_training_pair, validate_unpublished_first_pair)

    out = Path(request["out_dir"]).expanduser().resolve()
    pending = out.parent / f".{out.name}.segment-train-pending"
    require_managed_path(pending, out.parent)
    check_output_dir(pending, overwrite=False, allow_existing=True, protected_paths=protected)
    marker = pending / "attempt.json"
    resolved = _validate_settings(settings)
    _require_disjoint(train, val)
    recipe = _request_fusion_recipe(source, request)
    checkpoint_identity = _checkpoint_identity(source, resolved, recipe)
    expected = {
        "feature": checkpoint_identity["feature"],
        "schema": train.schema.to_json(),
        "train": train.identity.get("digest"),
        "val": val.identity.get("digest"),
        "settings": checkpoint_identity["settings"],
        "fusion": checkpoint_identity["fusion"],
    }
    if state is not None:
        _compare_identity(state.get("identity", {}), expected)
        _resume_ledger(state["lr_ledger"], resolved, None, expected)
        if (int(state["global_update"]) > int(state["lr_ledger"]["next_update"])
                or int(state["epoch"]) * int(state["lr_ledger"]["updates_per_epoch"]) != int(state["global_update"])):
            raise ValueError("saved epoch/update/LR ledger state is inconsistent")
    parent_digest = request.get("_parent_snapshot_sha256") if resume is not None else None
    binding = canonical_digest({"identity": expected, "max_epochs": resolved["max_epochs"],
                                "out": str(out), "overwrite": bool(request.get("overwrite")),
                                "parent_sha256": parent_digest})
    attempt = None
    if pending.exists():
        if not marker.is_file():
            raise ValueError(f"training staging ownership is missing: {pending}")
        attempt = json.loads(marker.read_text())
        if attempt.get("version") != 1:
            raise ValueError("unknown training attempt version")
        _attempt_inventory(pending, attempt["owned"] + ["attempt.json", "attempt.tmp", "activation/.segment-attempt.json", "activation/.segment-attempt.tmp"])
        committed = None
        token = out / ".segment-attempt.json"
        installed = attempt.get("activated") or (
            attempt.get("activating") and token.is_file()
            and json.loads(token.read_text()).get("run_id") == attempt["run_id"]
        )
        if installed and ((out / "run_marker.json").exists() or (out / "run_marker.json").is_symlink()
                          or (out / ".training-pair.json").exists()):
            # An existing marker is committed evidence, never an unpaired first latest.
            committed = read_training_pair(out)
            if committed["run_id"] != attempt["run_id"]:
                raise ValueError("committed training pair belongs to another attempt")
        elif installed and (out / "head_latest.pth").exists():
            validate_unpublished_first_pair(out, attempt["run_id"])
        elif installed and (out / ".training-first-pair.json").exists():
            raise ValueError("first-publication evidence has no matching latest snapshot")
        if committed is not None:
            if resume is None or Path(resume).resolve() != out / "head_latest.pth":
                raise ValueError("current attempt has a committed pair; use --resume head_latest.pth")
            if state is None or state["run_id"] != committed["run_id"]:
                raise ValueError("resume does not belong to the committed attempt")
            _attempt_inventory(out, attempt["final_owned"])
        elif attempt.get("binding") != binding:
            raise ValueError("training staging request or parent snapshot changed")
    else:
        attempt = {"version": 1, "binding": binding, "run_id": uuid.uuid4().hex,
                   "destination": str(out), "identity": expected, "overwrite": bool(request.get("overwrite")),
                   "activated": False, "owned": [], "parent_sha256": parent_digest}
        if state is not None and Path(resume).resolve().parent == out:
            attempt["run_id"] = state["run_id"]
    token = out / ".segment-attempt.json"
    installed = False
    if attempt.get("activating") and token.is_file():
        installed = json.loads(token.read_text()).get("run_id") == attempt["run_id"]
    activated = attempt["activated"] or installed
    if activated:
        _attempt_inventory(out, attempt["final_owned"])
    in_place = state is not None and Path(resume).resolve().parent == out
    cache = out / "feature_cache" if (activated or in_place) and (out / "feature_cache").exists() else pending / "feature_cache"
    require_managed_path(cache, out if cache.parent == out else pending)
    existing_cache = cache.exists() and (cache / "run_provenance.json").is_file()
    if cache == pending / "feature_cache" and not pending.exists():
        pending.mkdir()
        _attempt_write(marker, attempt)
    if cache == pending / "feature_cache" and not existing_cache:
        names = ["feature_cache/run_provenance.json", "feature_cache/run_provenance.json.part", "feature_cache/spatial_manifest.json", "feature_cache/spatial_index.jsonl"]
        names += [f"feature_cache/features/{i:06d}.npz" for i in range(1, len(train.rows) + len(val.rows) + 1)]
        attempt["owned"] = names
        _attempt_write(marker, attempt)
        if cache.exists() and not (cache / "run_provenance.json").exists():
            if attempt.get("cache_state") not in ("extracting", "manifest_written"):
                raise ValueError("training cache is incomplete or corrupt; owned evidence retained")
            _attempt_inventory(pending, names + ["attempt.json", "attempt.tmp"])
            for relative in reversed(names):
                path = pending / relative
                if path.is_file():
                    path.unlink()
            for directory in sorted((p for p in cache.rglob("*") if p.is_dir()), reverse=True):
                directory.rmdir()
            cache.rmdir()
    def record_cache_phase(phase):
        attempt["cache_state"] = phase
        _attempt_write(marker, attempt)

    if cache == pending / "feature_cache" and not cache.exists():
        record_cache_phase("extracting")
    cached = cache_training_source(source, [*train.rows, *val.rows], cache_dir=cache,
                                   batch_size=resolved["batch_size"], num_workers=resolved["num_workers"],
                                   phase_callback=record_cache_phase if cache == pending / "feature_cache" else None)
    try:
        if cache == pending / "feature_cache":
            attempt["cache_state"] = "verified"
            attempt["cache_product_id"] = cached.execution["product_id"]
            _attempt_write(marker, attempt)
        if state and cached.execution["product_id"] != state["execution"]["product_id"]:
            raise ValueError("rebuilt training cache logical product_id changed")
        cached.fit_preflight = preflight_fit(
            cached, train, val, settings=settings, fusion_recipe=recipe
        )
        if state:
            _compare_identity(state["identity"], cached.fit_preflight["expected"])
            if state["lr_ledger"]["updates_per_epoch"] != cached.fit_preflight["updates_per_epoch"]:
                raise ValueError("eligible training update count changed")
        final_owned = [str(p.relative_to(cache)) for p in cache.rglob("*") if p.is_file()]
        final_owned = ["feature_cache/" + p for p in final_owned]
        final_owned += ["head.pth", ".head.pth.tmp", "head_latest.pth", ".head_latest.pth.tmp", "run_marker.json", ".run_marker.json.tmp",
                        "logs/downstream-segment-train.log", "logs/epoch_metrics.segment.csv", "logs/.epoch_metrics.segment.csv.tmp", "logs/training_curves_segment.pdf",
                        ".training-pair.json", ".training-pair.json.tmp", ".head_previous.pth", ".head_next.pth", "..head_next.pth.tmp",
                        ".segment-attempt.json", ".segment-attempt.tmp",
                        ".training-first-pair.json", ".training-first-pair.json.tmp"]
        final_owned += [name for i in range(0, resolved["max_epochs"] + 1)
                        for name in (f"head_epoch_{i:04d}.pth", f".head_epoch_{i:04d}.pth.tmp")]
        attempt["final_owned"] = final_owned
        def activate_output():
            if not pending.exists():
                pending.mkdir()
            _attempt_write(marker, attempt)
            if activated and not in_place:
                # Before the first pair, repeat from the pinned parent or fresh seed.
                for name in final_owned:
                    if not name.startswith("feature_cache/") and name != ".segment-attempt.json":
                        require_managed_path(out / name, out).unlink(missing_ok=True)
            if not activated and not in_place:
                # Install a directory carrying its ownership token atomically.
                attempt["activating"] = True
                _attempt_write(marker, attempt)
                activation = pending / "activation"
                activation.mkdir(exist_ok=True)
                _attempt_write(activation / token.name, {"run_id": attempt["run_id"]})
                prepare_output_dir(out, overwrite=bool(request.get("overwrite")), protected_paths=protected)
                out.rmdir()
                activation.replace(out)
            if cache != out / "feature_cache":
                cached._reader.close()
                cache.replace(out / "feature_cache")
                from .features import prepare_source
                selector = {}
                if getattr(source, "source_preset", None) is not None:
                    selector["layer_preset"] = source.source_preset
                else:
                    selector["layer"] = ",".join(source.layers)
                reopened = prepare_source(
                    spatial_input=out / "feature_cache",
                    branch=source.branch,
                    feature_norm=source.norm,
                    purpose="semantic",
                    expected=dict(cached.identity),
                    **selector,
                )
                cached._reader = reopened._reader
                reopened._reader = None
                cached.execution["cache_path"] = str(out / "feature_cache")
            _prepare_out_dir({**request, "overwrite": False}, protected, allow_existing=True)
            attempt["activated"] = True
            _attempt_write(marker, attempt)
            if in_place:
                repair_training_pair(out)
        cached.activate_output = activate_output
        cached.attempt_run_id = state["run_id"] if in_place else attempt["run_id"]
        cached.resume_state = state
        def complete_attempt():
            if pending.exists():
                _attempt_inventory(pending, attempt["owned"] + ["attempt.json", "attempt.tmp", "activation/.segment-attempt.json", "activation/.segment-attempt.tmp"])
                shutil.rmtree(pending)
            require_managed_path(token, out).unlink(missing_ok=True)
            require_managed_path(out / ".training-first-pair.json", out).unlink(missing_ok=True)
        cached.attempt_complete = complete_attempt
        return cached
    except BaseException:
        cached.close()
        raise


def resolve_semantic_lr_controls(
    values: Mapping[str, Any],
    *,
    saved_settings: Mapping[str, Any] | None = None,
    explicit_options: frozenset[str] = frozenset(),
) -> tuple[str, float]:
    """Resolve semantic LR mode/warmup, applying saved policy before new defaults."""
    import math

    from otuformer.training.lr_ledger import (
        resolve_new_run_warmup,
        validate_warmup_epochs,
    )

    if saved_settings is None:
        schedule = str(values.get("lr_schedule") or "constant")
        if schedule not in ("constant", "warmup-cosine"):
            raise ValueError(
                "--lr-schedule must be constant or warmup-cosine"
            )
        warmup = resolve_new_run_warmup(
            schedule,
            values.get("warmup_epochs"),
            explicit="warmup_epochs" in explicit_options,
        )
        return schedule, warmup
    saved_schedule = saved_settings.get("lr_schedule", "constant")
    if saved_schedule not in ("constant", "warmup-cosine"):
        raise ValueError(
            f"saved lr_schedule must be one of ('constant', 'warmup-cosine'), got {saved_schedule!r}"
        )
    saved_raw = saved_settings.get("warmup_epochs", 0.0)
    if saved_raw is None:
        saved_warmup = 0.0
    else:
        try:
            saved_warmup = validate_warmup_epochs(saved_raw)
        except ValueError as exc:
            raise ValueError("saved warmup_epochs is invalid") from exc
        if saved_warmup is None:
            saved_warmup = 0.0
    if saved_schedule == "constant" and saved_warmup != 0:
        raise ValueError("saved constant lr_schedule requires warmup_epochs=0")
    if "lr_schedule" in explicit_options:
        requested_schedule = str(values.get("lr_schedule") or "constant")
        if requested_schedule != saved_schedule:
            raise ValueError(
                f"a resumed semantic run keeps its saved --lr-schedule {saved_schedule!r}; "
                f"got {requested_schedule!r}"
            )
    if "warmup_epochs" in explicit_options:
        requested_warmup = validate_warmup_epochs(values.get("warmup_epochs"))
        if requested_warmup is None:
            raise ValueError("--warmup-epochs must be a finite non-negative number")
        if saved_schedule == "constant" and requested_warmup != 0:
            raise ValueError(
                "--warmup-epochs cannot be combined with --lr-schedule constant; "
                "constant mode has no warmup phase."
            )
        if not math.isclose(
            requested_warmup, float(saved_warmup), rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(
                f"a resumed semantic run keeps its saved warmup {saved_warmup!r}; "
                f"got --warmup-epochs {requested_warmup!r}"
            )
        warmup = requested_warmup
    else:
        warmup = float(saved_warmup)
    return saved_schedule, warmup


@_run_lifecycle("train")
@deterministic_entry
def _run_train_decorated(
    request: Mapping[str, Any], *, explicit_options: frozenset[str] = frozenset()
) -> RunOutcome:
    from .features import prepare_source
    from .head import fit_head

    validate_request("train", request, explicit_options=explicit_options)
    request = dict(request)
    resume = Path(request["resume"]) if _given(request, "resume") else None
    in_place = resume is not None and resume.expanduser().resolve(strict=False) == (
        Path(request["out_dir"]).expanduser() / "head_latest.pth"
    ).resolve(strict=False)
    pending = Path(request["out_dir"]).expanduser().absolute()
    pending = pending.parent / f".{pending.name}.segment-train-pending"
    eligible = bool(request.get("checkpoint")) and (request.get("augmentation") or "none") == "none" and not request.get("trainable_blocks", 0)
    pending_attempt = pending / "attempt.json"
    if pending.exists():
        if not pending_attempt.is_file():
            raise ValueError(f"training staging ownership is missing: {pending}")
        try:
            public_attempt = __import__("json").loads(pending_attempt.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"training staging ownership is unreadable: {pending}") from exc
        if public_attempt.get("version") != 1:
            raise ValueError("unknown training staging attempt version")
        request_owns_auto = eligible and public_attempt.get("destination") == str(Path(request["out_dir"]).expanduser().resolve())
        if not request_owns_auto:
            raise ValueError("pending automatic training attempt requires its original training mode and destination")
    _precheck_out_dir(request, allow_existing=in_place or pending_attempt.is_file())
    resume_state = None
    if resume is not None:
        from .snapshots import read_training_pair
        if in_place:
            resume_state = read_training_pair(Path(request["out_dir"]))
        else:
            from .snapshots import read_snapshot_bytes
            from ...data.provenance import sha256_bytes
            parent_bytes = resume.read_bytes()
            parent = resume.resolve().parent
            if resume.name == "head_latest.pth" and any(
                (parent / name).exists() for name in ("run_marker.json", "feature_cache", ".segment-attempt.json")
            ):
                from .snapshots import _pair_state, read_run_marker
                # Validate the exact bytes pinned below, not a second file read.
                try:
                    _pair_state(parent_bytes, read_run_marker(parent) or {})
                except ValueError as exc:
                    raise ValueError("parent latest is not a committed pair; recover the parent run first") from exc
            resume_state = read_snapshot_bytes(parent_bytes)
            request = {**request, "_parent_snapshot_sha256": sha256_bytes(parent_bytes)}
        execution = resume_state.get("execution")
        if "execution" in resume_state and (not isinstance(execution, Mapping)
                or execution.get("version") != 1 or execution.get("mode") != "auto-spatial-cache"
                or not isinstance(execution.get("product_id"), str)):
            raise ValueError("unknown or invalid training execution record")
    if pending.exists() and resume_state is not None and not resume_state.get("execution"):
        raise ValueError("pending automatic training attempt cannot switch to legacy resume")
    saved_settings = (
        ((resume_state or {}).get("identity") or {}).get("settings")
        if resume_state is not None
        else None
    )
    schedule, warmup = resolve_semantic_lr_controls(
        request,
        saved_settings=saved_settings,
        explicit_options=explicit_options,
    )
    request["lr_schedule"] = schedule
    request["warmup_epochs"] = warmup
    source_expected = None
    if resume_state is not None:
        stored_identity = resume_state.get("identity") or {}
        stored_feature = stored_identity.get("feature")
        stored_recipe = stored_identity.get("fusion")
        if isinstance(stored_feature, Mapping) and isinstance(stored_recipe, Mapping):
            source_expected = dict(stored_feature)
            updates = {}
            if not (request.get("feature_layers") or request.get("feature_layer_preset")):
                if stored_feature.get("source_preset") is not None:
                    updates["feature_layer_preset"] = stored_feature["source_preset"]
                    updates["feature_layers"] = None
                else:
                    updates["feature_layers"] = ",".join(stored_feature["layers"])
                    updates["feature_layer_preset"] = None
            if request.get("feature_fusion") is None:
                updates["feature_fusion"] = stored_recipe["kind"]
            if request.get("feature_aggregation") is None:
                updates["feature_aggregation"] = stored_recipe["aggregation"]
            for option, field, default in (
                ("feature_branch", "branch", "teacher"),
                ("feature_norm", "norm", "backbone"),
                ("extract_size", "input_hw", "auto"),
            ):
                if option in explicit_options:
                    continue
                current = request.get(option, default)
                if current in (None, "", default):
                    if option == "feature_branch" and stored_feature.get(field) not in ("teacher", "student"):
                        continue
                    updates[option] = (
                        stored_feature["input_hw"][0]
                        if field == "input_hw"
                        else stored_feature[field]
                    )
            if updates:
                request = {**request, **updates}
    cpus = _apply_cpu_budget(request.get("cpus"))
    image_root = Path(request["input_images_dir"]) if _given(request, "input_images_dir") else None
    sources = prepare_source(
        **_source_kwargs(request),
        purpose="semantic",
        expected=source_expected,
    )
    with sources:
        published = None
        if not sources.online:
            published = {
                key: sources._reader.sample_identity(key)
                for key in sources._reader.image_keys
            }
        train = load_supervision(
            Path(request["train_data"]),
            coco_instances=Path(request["coco_instances"]),
            image_root=image_root,
            categories=tuple(request.get("categories") or ()),
            annotations_complete=bool(request.get("annotations_complete")),
            group_column=request.get("group_column"),
            input_bbox_format=str(request.get("input_bbox_format") or "xywh"),
            published_images=published,
        )
        val = load_supervision(
            Path(request["val_data"]),
            coco_instances=Path(request["coco_instances"]),
            image_root=image_root,
            categories=tuple(train.schema.names),
            annotations_complete=bool(request.get("annotations_complete")),
            group_column=request.get("group_column"),
            input_bbox_format=str(request.get("input_bbox_format") or "xywh"),
            published_images=published,
        )
        protected = _input_paths(
            request, *train.protected_paths, *val.protected_paths
        )
        out_dir = Path(request["out_dir"]).expanduser()
        if in_place and bool(request.get("overwrite")):
            raise SegmentInputError(
                "resume_overwrite",
                "--overwrite cannot combine with in-place resume",
            )
        out = out_dir
        settings = {
            key: request[key]
            for key in (
                "learning_rate",
                "weight_decay",
                "max_epochs",
                "seed",
                "early_stopping_patience",
                "save_every_epochs",
                "augmentation",
                "long_tail",
                "select_by",
                "boundary_weight",
                "arch",
                "upsample",
                "trainable_blocks",
                "backbone_learning_rate",
                "lr_schedule",
                "warmup_epochs",
                "batch_size",
                "num_workers",
            )
            if key in request and request[key] is not None
        }
        if "upsample" not in settings or settings["upsample"] in (None, 0):
            settings["upsample"] = 1 if settings.get("arch", "decoder") == "linear" else 4
        auto = eligible
        if resume_state is not None:
            auto = auto and bool(resume_state.get("execution"))
        if auto:
            sources = _automatic_training(sources, train, val, settings, request, protected, resume, resume_state)
        try:
            recipe = _request_fusion_recipe(sources, request)
            result = fit_head(
                sources, train, val, out_dir=out, settings=settings, resume=resume,
                prepare_output=sources.activate_output if auto else lambda: _prepare_out_dir(request, protected, allow_existing=in_place),
                fusion_recipe=recipe,
                deterministic=bool(request.get("deterministic", False)),
            )
        finally:
            if auto:
                sources.close()
    return RunOutcome(status="complete", exit_code=EXIT_COMPLETE, record=result)


def run_train(
    request: Mapping[str, Any],
    *,
    explicit_options: frozenset[str] = frozenset(),
    command_line: str | None = None,
) -> RunOutcome:
    if _given(request, "resume"):
        from .snapshots import resolve_resume_replay_options

        effective = resolve_resume_replay_options(request, explicit_options)
        request = dict(request)
        for key in ("seed", "deterministic", "batch_size", "num_workers", "device"):
            request[key] = effective[key]
        request["cpus"] = int(effective["cpu_threads"])
    return _run_train_decorated(
        request, explicit_options=explicit_options, command_line=command_line
    )


@_run_lifecycle("predict")
@deterministic_entry
def run_predict(
    request: Mapping[str, Any], *, explicit_options: frozenset[str] = frozenset()
) -> RunOutcome:
    from .features import prepare_source
    from .head import load_head
    from .prediction import predict_semantic, select_prediction_categories
    from .records import category_ids

    request = {"refine_boundaries": "guided", "min_region_score": 0.5, **request}
    validate_request("predict", request, explicit_options=explicit_options)
    from . import recovery
    _precheck_out_dir(request)
    cpus = _apply_cpu_budget(request.get("cpus"))
    # Restore fitted numerical settings unless the caller explicitly supplied them.
    from .model_io import validate_segment_model_payload
    from ...vision.spatial_fusion import SpatialFusionRecipe
    import torch
    saved = torch.load(Path(request["head"]), map_location="cpu", weights_only=True)
    try:
        saved = validate_segment_model_payload(saved)
    except ValueError as exc:
        raise SegmentInputError("invalid_head", str(exc)) from exc
    fitted = saved["feature"]
    recipe = SpatialFusionRecipe.from_json(saved["fusion"]["recipe"])
    resolved_request = dict(request)
    tta_sizes = tuple(int(size) for size in (request.get("tta_scales") or ()))
    try:
        all_sizes = plan_inference_sizes(
            int(fitted["input_hw"][0]),
            tta_sizes,
            patch_size=int(fitted["patch_hw"][0]),
        )
    except ValueError as exc:
        raise SegmentInputError(
            "invalid_parameter", f"--tta-scales is invalid: {exc}"
        ) from exc
    defaults = {"feature_branch": "teacher", "feature_layers": None,
                "feature_norm": "backbone", "extract_size": "auto"}
    settings_map = {"feature_branch": "branch", "feature_norm": "norm",
                    "extract_size": "input_hw"}
    for option, field in settings_map.items():
        value = fitted[field][0] if field == "input_hw" else fitted[field]
        if option not in explicit_options and resolved_request.get(option, defaults[option]) == defaults[option]:
            if option != "feature_branch" or value in ("teacher", "student"):
                resolved_request[option] = value
    if (
        request.get("feature_layers") in (None, "")
        and request.get("feature_layer_preset") is None
    ):
        if fitted["source_preset"] is not None:
            resolved_request["feature_layer_preset"] = fitted["source_preset"]
            resolved_request["feature_layers"] = None
        else:
            resolved_request["feature_layers"] = ",".join(fitted["layers"])
            resolved_request["feature_layer_preset"] = None
    for option, expected_value in (
        ("feature_fusion", recipe.kind),
        ("feature_aggregation", recipe.aggregation),
    ):
        value = request.get(option)
        if value in (None, ""):
            resolved_request[option] = expected_value
        elif value != expected_value:
            raise SegmentInputError(
                "fusion_conflict",
                f"--{option.replace('_', '-')} {value!r} conflicts with the fitted "
                f"fusion recipe {expected_value!r}",
            )
        else:
            resolved_request[option] = value
    resolved_request["semantic_fusion_binding"] = {
        "feature": dict(fitted),
        "recipe": recipe.to_json(),
    }
    recovery.preflight_resume(resolved_request, "predict")
    source = prepare_source(
        **_source_kwargs(resolved_request),
        purpose="semantic",
        expected=fitted,
    )
    if _request_fusion_recipe(source, resolved_request) != recipe:
        source.close()
        raise SegmentInputError(
            "fusion_conflict",
            "the prediction source does not match the fitted fusion recipe",
        )
    extra = _tta_sources(resolved_request, source.identity, tta_sizes) if tta_sizes else []
    with source:
        head, schema, metadata = load_head(
            Path(request["head"]), expected_feature=dict(source.identity)
        )
        retained_ids = category_ids(schema, tuple(request.get("categories") or ()))
        upsample = int(metadata.get("upsample") or 1)
        tuned = dict(metadata.get("tuned") or {})
        if tuned:
            if not source.online:
                for item in extra:
                    item.close()
                raise SegmentInputError(
                    "tuned_head_needs_checkpoint",
                    "this head carries tuned backbone blocks: a spatial cache stores "
                    "features of the untuned checkpoint, so pass --checkpoint",
                )
            from .features import set_tuned_blocks

            source.force_cpu()
            set_tuned_blocks(source, tuned)
            for other in extra:
                other.force_cpu()
                set_tuned_blocks(other, tuned)
        for other in extra:
            problems = _tta_identity_problems(dict(source.identity), dict(other.identity))
            if not problems and _request_fusion_recipe(other, resolved_request) != recipe:
                problems.append("fusion recipe mismatch")
            if problems:
                for item in extra:
                    item.close()
                raise SegmentInputError(
                    "incompatible_tta_scale",
                    "a --tta-scales source is not the same feature contract: "
                    + "; ".join(problems),
                )
        from . import recovery
        observed = {}
        inventory = load_prediction_inventory(
            image_root=Path(request["input_images_dir"]) if source.online else None,
            selection=Path(request["input_data"]) if _given(request, "input_data") else None,
            spatial_reader=None if source.online else source._reader,
            on_source_bytes=lambda key, digest: observed.__setitem__(key, digest),
        )
        observed.update({row.image_key: row.image_sha256 for row in inventory.rows})
        binding, journal = recovery.prepare(resolved_request, inventory, observed, "predict")
        try:
            _preflight_tta_windows(resolved_request, inventory, 1 + len(extra))
            _preflight_prediction(resolved_request, inventory, source)
        except Exception:
            for other in extra:
                other.close()
            raise
        protected = _input_paths(resolved_request, *inventory.protected_paths)
        out = _prepare_out_dir(resolved_request, protected)
        journal = recovery.activate(resolved_request, binding, journal, observed, "predict")
        (out / "prediction_manifest.json").unlink(missing_ok=True)
        writer = PredictionWriter(
            out,
            task="semantic",
            schema=schema,
            provenance={
                "retained_categories": [schema.name_for(i) for i in retained_ids],
                "megaregion_distance_px": float(request.get("megaregion_distance_px", 5.0)),
                "save_object_crops": request.get("save_object_crops", "none"),
                "feature": dict(source.identity),
                "head": str(Path(request["head"])),
                "network_size": metadata.get("network_size"),
                "head_arch": metadata.get("arch"),
                "upsample": upsample,
                "tuned_blocks": metadata.get("tuned_blocks"),
                "tuned_digest": metadata.get("tuned_digest"),
                "inference_mode": str(request.get("inference_mode") or "whole"),
                "connectivity": int(request.get("connectivity") or 8),
                "region_filter": {
                    "min_region_score": float(request.get("min_region_score", 0.5)),
                    "min_region_area_fraction": float(
                        request.get("min_region_area_fraction") or 0.0
                    ),
                },
                "tta": {
                    "scales": [int(source.network_size), *tta_sizes],
                    "extra_scales": list(tta_sizes),
                },
                "refinement": {
                    "mode": str(request.get("refine_boundaries", "guided")),
                    "radius_rule": "max(1, round(0.01 * image diagonal))",
                    "eps": 1e-3,
                },
            },
            output_bbox_format=str(request.get("output_bbox_format") or "xywh"),
            requested_keys=inventory.requested_keys,
            images={
                row.image_key: {
                    "width": row.width,
                    "height": row.height,
                    "image_sha256": row.image_sha256,
                }
                for row in inventory.rows
            },
        )
        failures: dict[str, tuple[str, ...]] = dict(inventory.failures)
        for row in progress(inventory.rows, desc="Segment predict", unit="image"):
            try:
                rgb = _export_rgb(request, row, source)
                if recovery.reuse(writer, journal, row.image_key, rgb=rgb, export_options=_export_kwargs(request)):
                    if journal.aliases_for(row.image_key):
                        failures[row.image_key] = ("source_key_changed",)
                    continue
                prediction = predict_semantic(
                    head,
                    source,
                    row,
                    refine=str(request.get("refine_boundaries", "guided")),
                    guide=None if rgb is None else rgb[..., :3],
                    extra_sources=tuple(extra),
                    upsample=upsample,
                    inference_mode=str(request.get("inference_mode") or "whole"),
                    tile_size=request.get("tile_size"),
                    tile_overlap=float(request.get("tile_overlap", 0.25)),
                    connectivity=int(request.get("connectivity") or 8),
                    min_region_score=float(request.get("min_region_score", 0.5)),
                    min_region_area_fraction=float(
                        request.get("min_region_area_fraction") or 0.0
                    ),
                    batch_size=int(request.get("batch_size") or 32),
                    num_workers=int(request.get("num_workers") or 0),
                )
                prediction = select_prediction_categories(prediction, schema, tuple(request.get("categories") or ()))
                if prediction.image_key != row.image_key:
                    journal.bind_alias(prediction.image_key, row.image_key)
                    failures[row.image_key] = ("source_key_changed",)
                writer.add(
                    prediction,
                    rgb=rgb,
                    journal=journal,
                    **_export_kwargs(request),
                )
            except Exception as exc:  # noqa: BLE001 - keep successful rows
                failures[row.image_key] = (type(exc).__name__, str(exc))
        status = "complete" if not failures else "partial"
        recovery.finalize(
            writer,
            journal,
            status=status,
            failures=failures,
            coco_representation=str(request.get("coco_representation") or "both"),
            coco_mask_format=str(request.get("coco_mask_format") or "rle"),
        )
        recovery.publish(journal, out, complete=status == "complete")
    for other in extra:
        other.close()
    predict_payload = {
        "status": status,
        "product": str(out),
        "failures": list(failures),
    }
    if failures:
        predict_payload["failure detail"] = str(out / "prediction_manifest.json")
    _log_run(
        out,
        "predict",
        {
            **predict_payload,
            "cpus": cpus,
        },
    )
    return RunOutcome(
        status=status,
        exit_code=EXIT_COMPLETE if status == "complete" else EXIT_PARTIAL,
        record={"product": str(out), "failures": failures},
    )


@_run_lifecycle("evaluate")
def run_evaluate(
    request: Mapping[str, Any], *, explicit_options: frozenset[str] = frozenset()
) -> RunOutcome:
    from .evaluation import evaluate_product

    validate_request("evaluate", request, explicit_options=explicit_options)
    _precheck_out_dir(request)
    cpus = _apply_cpu_budget(request.get("cpus"))
    product = open_predictions(Path(request["predictions"]), expected_task="semantic")
    truth = load_supervision(
        Path(request["truth_data"]),
        coco_instances=Path(request["coco_instances"]),
        image_root=Path(request["input_images_dir"]) if _given(request, "input_images_dir") else None,
        categories=(),  # Always decode the complete truth schema, even for subset reports.
        annotations_complete=bool(request.get("annotations_complete")),
        group_column=request.get("group_column"),
        input_bbox_format=str(request.get("input_bbox_format") or "xywh"),
        expected_schema=product.schema,
        published_images=_published_identities(product),
        allow_missing_published=True,
    )
    from .evaluation import preflight_evaluation
    preflight_evaluation(product, truth, connectivity=request.get("connectivity"),
                         boundary_tolerance_px=request.get("boundary_tolerance_px"),
                         counts_reference=request.get("counts_reference"),
                         categories=tuple(request.get("categories") or ()))
    out = _prepare_out_dir(request, _input_paths(request, *truth.protected_paths))
    result = evaluate_product(
        product,
        truth,
        connectivity=request.get("connectivity"),
        boundary_tolerance_px=request.get("boundary_tolerance_px"),
        out_dir=out,
        counts_reference=request.get("counts_reference"),
        categories=tuple(request.get("categories") or ()),
    )
    _log_run(out, "evaluate", {"status": result["status"], "cpus": cpus})
    return RunOutcome(
        status="complete" if result["status"] == "complete" else "partial",
        exit_code=EXIT_COMPLETE if result["status"] == "complete" else EXIT_PARTIAL,
        record=result,
    )
