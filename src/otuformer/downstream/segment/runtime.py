"""Segment runtime: validated requests, bounded execution and publication.

Each leaf validates its exact field set and inactive options before touching the
output directory, then runs the task-owned lifecycle. Preflight problems return
exit 2; a partial or runtime failure returns exit 1 after keeping successful
evidence; a complete run returns 0.
"""

from __future__ import annotations

from pathlib import Path
from contextvars import ContextVar
from functools import wraps
import platform
import time
from typing import Any, Mapping

from ...utils.io import check_output_dir, prepare_output_dir
from .artifacts import PredictionWriter, open_predictions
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


def _run_lifecycle(operation: str):
    """Separate preflight rejection from failures after output preparation."""
    def decorate(runner):
        @wraps(runner)
        def wrapped(request, **kwargs):
            state = {"operation": operation, "request": dict(request), "started": time.monotonic(), "output": None}
            token = _ACTIVE_RUN.set(state)
            try:
                outcome = runner(request, **kwargs)
            except (Exception, KeyboardInterrupt) as exc:
                if state["output"] is None:
                    raise
                interrupted = isinstance(exc, KeyboardInterrupt)
                outcome = RunOutcome(status="interrupted" if interrupted else "failed",
                                     exit_code=130 if interrupted else EXIT_PARTIAL,
                                     record={"error": f"{type(exc).__name__}: {exc}"})
            finally:
                _ACTIVE_RUN.reset(token)
            if state["output"] is not None:
                _log_run(state["output"], operation, {"status": outcome.status, "exit_code": outcome.exit_code,
                         "elapsed_seconds": time.monotonic() - state["started"], "result": dict(outcome.record)})
            return outcome
        return wrapped
    return decorate

_SOURCE_FIELDS = {"checkpoint", "spatial_input", "feature_branch", "feature_layers", "feature_norm", "extract_size"}
_COMPUTE_FIELDS = {"device", "batch_size", "num_workers", "cpus"}
_COMMON_FIELDS = {"out_dir", "overwrite"}
_EXPORT_FIELDS = {"save_object_crops", "save_masked_image", "save_overlay", "output_bbox_format"}

DISCOVER_FIELDS = {
    *_COMMON_FIELDS,
    *_SOURCE_FIELDS,
    *_COMPUTE_FIELDS,
    *_EXPORT_FIELDS,
    "input_images_dir",
    "input_data",
    "spatial_input",
    "feature_source",
    "max_candidates",
    "seed",
    "truth_data",
    "coco_instances",
    "categories",
    "annotations_complete",
    "input_bbox_format",
    "predictions",
    "group_column",
    "boundary_tolerance_px",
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
    "lr_schedule",
    "warmup_epochs",
}
PREDICT_FIELDS = {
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
    if operation not in _FIELDS:
        raise SegmentInputError("unknown_operation", f"unknown segment operation {operation!r}")
    unknown = set(values) - _FIELDS[operation]
    if unknown:
        raise SegmentInputError(
            "unknown_option", f"unknown option(s) for segment {operation}: {sorted(unknown)}"
        )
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
        if any(_given(values, name) for name in ("coco_instances", "categories", "annotations_complete", "group_column", "boundary_tolerance_px")):
            raise SegmentInputError("inactive_truth", "evaluation options require --truth-data")
    for name, choices in {"inference_mode": ("whole", "sliding"), "connectivity": (4, 8),
                          "feature_source": ("block-grid", "attention-k"), "output_bbox_format": ("xywh", "xyxy")}.items():
        if values.get(name) is not None and values[name] not in choices:
            raise SegmentInputError("invalid_parameter", f"{name} must be one of {choices}")
    source = _given(values, "checkpoint") + _given(values, "spatial_input")
    offline_discovery = operation == "discover" and _given(values, "predictions")
    if operation == "discover" and offline_discovery:
        if source:
            raise SegmentInputError(
                "inactive_model", "offline discovery evaluation takes no model/source"
            )
        for name in ("device", "batch_size", "num_workers", "input_data", "input_images_dir"):
            if name in explicit_options:
                raise SegmentInputError(
                    "inactive_option",
                    f"{name} is inactive for offline discovery evaluation",
                )
        if not _given(values, "truth_data") or not _given(values, "coco_instances"):
            raise SegmentInputError(
                "missing_truth",
                "offline discovery evaluation needs --truth-data and --coco-instances",
            )
        return
    if operation != "evaluate" and source != 1:
        raise SegmentInputError(
            "ambiguous_source",
            "pass exactly one of --checkpoint or --spatial-input",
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
        if str(values.get("lr_schedule") or "constant") != "warmup-cosine" and float(values.get("warmup_epochs") or 0.0):
            raise SegmentInputError(
                "inactive_warmup", "--warmup-epochs applies only to --lr-schedule warmup-cosine"
            )
        if _given(values, "augmentation") and str(values.get("augmentation")) == "conservative" and _given(values, "spatial_input"):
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
        wants_exports = any(
            values.get(name)
            for name in ("save_object_crops", "save_masked_image", "save_overlay")
        )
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


def _source_kwargs(values: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "checkpoint": Path(values["checkpoint"]) if _given(values, "checkpoint") else None,
        "spatial_input": Path(values["spatial_input"]) if _given(values, "spatial_input") else None,
        "branch": str(values.get("feature_branch") or "teacher"),
        "layer": values.get("feature_layers") or None,
        "feature_norm": str(values.get("feature_norm") or "backbone"),
        "extract_size": values.get("extract_size", "auto"),
        "device": str(values.get("device") or "auto"),
    }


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
        if _given(request, name):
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
        check_output_dir(
            Path(request["out_dir"]),
            overwrite=bool(request.get("overwrite")),
            allow_existing=allow_existing,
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
        allow_existing=allow_existing,
        protected_paths=protected,
    )
    state = _ACTIVE_RUN.get()
    if state is not None:
        state["output"] = out_dir
        from importlib.metadata import version
        from ...utils.logging import run_provenance
        import torch

        _log_run(out_dir, state["operation"], {"status": "started", "arguments": state["request"],
                 "code": run_provenance(), "python": platform.python_version(), "platform": platform.platform(),
                 "dependencies": {name: version(name) for name in ("torch", "numpy", "timm", "pycocotools")},
                 "torch_threads": torch.get_num_threads()})
    return out_dir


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


def _log_run(out_dir: Path, operation: str, payload: Mapping[str, Any]) -> None:
    """Append one plain-text summary line; no ANSI or carriage returns."""
    import json

    from .snapshots import require_managed_path

    path = require_managed_path(Path(out_dir) / "run.log", out_dir)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {"operation": operation, "timestamp": time.time(), **dict(payload)},
                sort_keys=True,
                default=str,
            )
            + "\n"
        )


def _export_rgb(request: Mapping[str, Any], row: Any, source: Any):
    """Verified original pixels for RGB exports, or None when none were asked."""
    wants = any(
        bool(request.get(name))
        for name in ("save_object_crops", "save_masked_image", "save_overlay")
    )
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
                "RGB exports need --input-images-dir: a cache stores no pixels",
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
        return np.asarray(image.convert("RGB"))


def _export_kwargs(request: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "output_bbox_format": str(request.get("output_bbox_format") or "xywh"),
        "save_object_crops": bool(request.get("save_object_crops")),
        "save_masked_image": bool(request.get("save_masked_image")),
        "save_overlay": bool(request.get("save_overlay")),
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
def run_discover(
    request: Mapping[str, Any], *, explicit_options: frozenset[str] = frozenset()
) -> RunOutcome:
    from .discovery import DiscoveryPolicy, discover
    from .evaluation import evaluate_product, preflight_evaluation
    from .features import prepare_source

    validate_request("discover", request, explicit_options=explicit_options)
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
        preflight_evaluation(product, truth, boundary_tolerance_px=request.get("boundary_tolerance_px"))
        out = _prepare_out_dir(request, _input_paths(request, *truth.protected_paths))
        result = evaluate_product(product, truth, out_dir=out,
                                  boundary_tolerance_px=request.get("boundary_tolerance_px"))
        _log_run(out, "discover", {"status": result["status"], "cpus": cpus})
        return RunOutcome(
            status="complete" if result["status"] == "complete" else "partial",
            exit_code=EXIT_COMPLETE if result["status"] == "complete" else EXIT_PARTIAL,
            record=result,
        )
    with prepare_source(**_source_kwargs(request)) as source:
        inventory = load_prediction_inventory(
            image_root=Path(request["input_images_dir"]) if source.online else None,
            selection=Path(request["input_data"]) if _given(request, "input_data") else (
                Path(request["truth_data"]) if _given(request, "truth_data") else None),
            spatial_reader=None if source.online else source._reader,
        )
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
        protected = _input_paths(request, *inventory.protected_paths)
        if truth is not None:
            protected = tuple(dict.fromkeys((*protected, *truth.protected_paths)))
        out = _prepare_out_dir(request, protected)
        product_dir = out / "predictions" if joint else out
        writer = PredictionWriter(
            product_dir,
            task="discovery",
            schema=schema,
            provenance={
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
        policy = DiscoveryPolicy()
        failures: dict[str, tuple[str, ...]] = dict(inventory.failures)
        feature_source = str(request.get("feature_source") or "block-grid")
        batch_size = max(1, int(request.get("batch_size") or 32))
        rows = list(inventory.rows)
        for start in range(0, len(rows), batch_size):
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
                    writer.add(
                        prediction,
                        rgb=_export_rgb(request, row, source),
                        **_export_kwargs(request),
                    )
                except Exception as exc:  # noqa: BLE001 - keep successful rows
                    failures[row.image_key] = (type(exc).__name__,)
        status = "complete" if not failures else "partial"
        writer.finalize(status=status, failures=failures)
    record: dict[str, Any] = {"product": str(product_dir), "failures": failures}
    if truth is not None:
        evaluation = evaluate_product(
            open_predictions(product_dir, expected_task="discovery"),
            truth,
            out_dir=out / "evaluation",
            boundary_tolerance_px=request.get("boundary_tolerance_px"),
        )
        record["evaluation"] = evaluation["status"]
        if evaluation["status"] != "complete":
            status = "partial"
    _log_run(
        out,
        "discover",
        {
            "status": status,
            "product": str(product_dir),
            "failures": list(failures),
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


@_run_lifecycle("train")
def run_train(
    request: Mapping[str, Any], *, explicit_options: frozenset[str] = frozenset()
) -> RunOutcome:
    from .features import prepare_source
    from .head import fit_head

    validate_request("train", request, explicit_options=explicit_options)
    resume = Path(request["resume"]) if _given(request, "resume") else None
    in_place = resume is not None and resume.expanduser().resolve(strict=False) == (
        Path(request["out_dir"]).expanduser() / "head_latest.pth"
    ).resolve(strict=False)
    _precheck_out_dir(request, allow_existing=in_place)
    cpus = _apply_cpu_budget(request.get("cpus"))
    image_root = Path(request["input_images_dir"]) if _given(request, "input_images_dir") else None
    sources = prepare_source(**_source_kwargs(request))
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
                "lr_schedule",
                "warmup_epochs",
                "batch_size",
                "num_workers",
            )
            if key in request and request[key] is not None
        }
        result = fit_head(
            sources,
            train,
            val,
            out_dir=out,
            settings=settings,
            resume=resume,
            prepare_output=lambda: _prepare_out_dir(request, protected, allow_existing=in_place),
        )
    _log_run(out, "train", {"status": "completed", "cpus": cpus, "head": result["head"]})
    return RunOutcome(status="complete", exit_code=EXIT_COMPLETE, record=result)


@_run_lifecycle("predict")
def run_predict(
    request: Mapping[str, Any], *, explicit_options: frozenset[str] = frozenset()
) -> RunOutcome:
    from .features import prepare_source
    from .head import load_head
    from .prediction import predict_semantic

    validate_request("predict", request, explicit_options=explicit_options)
    _precheck_out_dir(request)
    cpus = _apply_cpu_budget(request.get("cpus"))
    # Restore fitted numerical settings unless the caller explicitly supplied them.
    from .head import HEAD_FORMAT
    import torch
    saved = torch.load(Path(request["head"]), map_location="cpu", weights_only=True)
    if saved.get("format") != HEAD_FORMAT:
        raise SegmentInputError("invalid_head", "expected a segment inference head")
    fitted = saved["feature"]
    resolved_request = dict(request)
    defaults = {"feature_branch": "teacher", "feature_layers": None,
                "feature_norm": "backbone", "extract_size": "auto"}
    settings_map = {"feature_branch": "branch", "feature_layers": "layer",
                    "feature_norm": "norm", "extract_size": "input_hw"}
    for option, field in settings_map.items():
        value = fitted[field][0] if field == "input_hw" else fitted[field]
        if option not in explicit_options and resolved_request.get(option, defaults[option]) == defaults[option]:
            if option != "feature_branch" or value in ("teacher", "student"):
                resolved_request[option] = value
    source = prepare_source(**_source_kwargs(resolved_request))
    with source:
        head, schema, metadata = load_head(
            Path(request["head"]), expected_feature=dict(source.identity)
        )
        inventory = load_prediction_inventory(
            image_root=Path(request["input_images_dir"]) if source.online else None,
            selection=Path(request["input_data"]) if _given(request, "input_data") else None,
            spatial_reader=None if source.online else source._reader,
        )
        protected = _input_paths(request, *inventory.protected_paths)
        out = _prepare_out_dir(request, protected)
        writer = PredictionWriter(
            out,
            task="semantic",
            schema=schema,
            provenance={
                "feature": dict(source.identity),
                "head": str(Path(request["head"])),
                "network_size": metadata.get("network_size"),
                "inference_mode": str(request.get("inference_mode") or "whole"),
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
        failures: dict[str, tuple[str, ...]] = dict(inventory.failures)
        for row in inventory.rows:
            try:
                prediction = predict_semantic(
                    head,
                    source,
                    row,
                    inference_mode=str(request.get("inference_mode") or "whole"),
                    tile_size=request.get("tile_size"),
                    tile_overlap=float(request.get("tile_overlap", 0.25)),
                    connectivity=int(request.get("connectivity") or 8),
                    batch_size=int(request.get("batch_size") or 32),
                    num_workers=int(request.get("num_workers") or 0),
                )
                writer.add(
                    prediction,
                    rgb=_export_rgb(request, row, source),
                    **_export_kwargs(request),
                )
            except Exception as exc:  # noqa: BLE001 - keep successful rows
                failures[row.image_key] = (type(exc).__name__, str(exc))
        status = "complete" if not failures else "partial"
        writer.finalize(status=status, failures=failures)
    _log_run(
        out,
        "predict",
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
        categories=tuple(request.get("categories") or ()),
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
                         counts_reference=request.get("counts_reference"))
    out = _prepare_out_dir(request, _input_paths(request, *truth.protected_paths))
    result = evaluate_product(
        product,
        truth,
        connectivity=request.get("connectivity"),
        boundary_tolerance_px=request.get("boundary_tolerance_px"),
        out_dir=out,
        counts_reference=request.get("counts_reference"),
    )
    _log_run(out, "evaluate", {"status": result["status"], "cpus": cpus})
    return RunOutcome(
        status="complete" if result["status"] == "complete" else "partial",
        exit_code=EXIT_COMPLETE if result["status"] == "complete" else EXIT_PARTIAL,
        record=result,
    )
