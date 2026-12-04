"""Segment runtime: validated requests, bounded execution and publication.

Each leaf validates its exact field set and inactive options before touching the
output directory, then runs the task-owned lifecycle. Preflight problems return
exit 2; a partial or runtime failure returns exit 1 after keeping successful
evidence; a complete run returns 0.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from ...utils.io import prepare_output_dir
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
    return value is not None and value != "" and value is not False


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
        if int(values.get("tile_overlap", 0.25)) < 0 or float(values.get("tile_overlap", 0.25)) >= 1:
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


def _failure(codes: tuple[str, ...], message: str) -> RunOutcome:
    return RunOutcome(
        status="failed", exit_code=EXIT_PARTIAL, record={"codes": list(codes), "error": message}
    )


def _prepare_out_dir(values: Mapping[str, Any], protected: tuple[Path, ...]) -> Path:
    out_dir = Path(values["out_dir"])
    prepare_output_dir(
        out_dir,
        overwrite=bool(values.get("overwrite")),
        protected_paths=protected,
    )
    return out_dir


def run_discover(
    request: Mapping[str, Any], *, explicit_options: frozenset[str] = frozenset()
) -> RunOutcome:
    from .discovery import DiscoveryPolicy, discover
    from .evaluation import evaluate_product
    from .features import SegmentFeatureError, prepare_source

    validate_request("discover", request, explicit_options=explicit_options)
    if _given(request, "predictions"):
        product = open_predictions(Path(request["predictions"]))
        truth = load_supervision(
            Path(request["truth_data"]),
            coco_instances=Path(request["coco_instances"]),
            image_root=Path(request["input_images_dir"]) if _given(request, "input_images_dir") else None,
            categories=tuple(request.get("categories") or ()),
            annotations_complete=bool(request.get("annotations_complete")),
            input_bbox_format=str(request.get("input_bbox_format") or "xywh"),
            published_images={
                key: {
                    "width": row["width"],
                    "height": row["height"],
                    "image_sha256": row["image_sha256"],
                }
                for key, row in product.index.items()
                if row.get("status") == "success"
            },
        )
        out = _prepare_out_dir(request, ())
        result = evaluate_product(product, truth, out_dir=out)
        return RunOutcome(
            status="complete" if result["status"] == "complete" else "partial",
            exit_code=EXIT_COMPLETE if result["status"] == "complete" else EXIT_PARTIAL,
            record=result,
        )
    with prepare_source(**_source_kwargs(request)) as source:
        inventory = load_prediction_inventory(
            image_root=Path(request["input_images_dir"]) if source.online else None,
            selection=Path(request["input_data"]) if _given(request, "input_data") else None,
            spatial_reader=None if source.online else source._reader,
        )
        published = {
            row.image_key: {
                "width": row.width,
                "height": row.height,
                "image_sha256": row.image_sha256,
            }
            for row in inventory.rows
        }
        joint = _given(request, "truth_data")
        out = _prepare_out_dir(request, inventory.protected_paths)
        product_dir = out / "predictions" if joint else out
        writer = PredictionWriter(
            product_dir,
            task="discovery",
            schema=_discovery_schema(request),
            provenance={"feature": dict(source.identity), "seed": int(request.get("seed") or 42)},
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
        for row in inventory.rows:
            try:
                grid = next(
                    source.iter_grids(
                        [row],
                        feature_source=str(request.get("feature_source") or "block-grid"),
                        batch_size=1,
                        num_workers=int(request.get("num_workers") or 0),
                    )
                )
                prediction = discover(
                    grid,
                    policy=policy,
                    max_candidates=request.get("max_candidates"),
                )
                writer.add(prediction)
            except Exception as exc:  # noqa: BLE001 - per-image failure, keep evidence
                failures[row.image_key] = (type(exc).__name__,)
        status = "complete" if not failures else "partial"
        writer.finalize(status=status, failures=failures)
    record: dict[str, Any] = {"product": str(product_dir), "failures": failures}
    if _given(request, "truth_data"):
        truth = load_supervision(
            Path(request["truth_data"]),
            coco_instances=Path(request["coco_instances"]),
            image_root=Path(request["input_images_dir"]) if _given(request, "input_images_dir") else None,
            categories=tuple(request.get("categories") or ()),
            annotations_complete=bool(request.get("annotations_complete")),
            input_bbox_format=str(request.get("input_bbox_format") or "xywh"),
            published_images=published,
        )
        evaluation = evaluate_product(
            open_predictions(product_dir),
            truth,
            out_dir=out / "evaluation",
            boundary_tolerance_px=request.get("boundary_tolerance_px"),
        )
        record["evaluation"] = evaluation["status"]
        if evaluation["status"] != "complete":
            status = "partial"
    return RunOutcome(
        status=status,
        exit_code=EXIT_COMPLETE if status == "complete" else EXIT_PARTIAL,
        record=record,
    )


def _discovery_schema(request: Mapping[str, Any]):
    from .records import ClassSchema

    categories = tuple(request.get("categories") or ())
    names = categories if categories else ("foreground",)
    return ClassSchema.build(names, tuple(range(1, len(names) + 1)))


def run_train(
    request: Mapping[str, Any], *, explicit_options: frozenset[str] = frozenset()
) -> RunOutcome:
    from .features import prepare_source
    from .head import fit_head

    validate_request("train", request, explicit_options=explicit_options)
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
        out = _prepare_out_dir(request, (*train.protected_paths, *val.protected_paths))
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
            )
            if key in request and request[key] is not None
        }
        result = fit_head(
            sources,
            train,
            val,
            out_dir=out,
            settings=settings,
            resume=Path(request["resume"]) if _given(request, "resume") else None,
        )
    return RunOutcome(status="complete", exit_code=EXIT_COMPLETE, record=result)


def run_predict(
    request: Mapping[str, Any], *, explicit_options: frozenset[str] = frozenset()
) -> RunOutcome:
    from .artifacts import open_predictions  # noqa: F401 - keeps the reader importable
    from .features import prepare_source
    from .head import load_head
    from .prediction import predict_semantic

    validate_request("predict", request, explicit_options=explicit_options)
    source = prepare_source(**_source_kwargs(request))
    with source:
        head, schema, metadata = load_head(
            Path(request["head"]), expected_feature=dict(source.identity)
        )
        inventory = load_prediction_inventory(
            image_root=Path(request["input_images_dir"]) if _given(request, "input_images_dir") else None,
            selection=Path(request["input_data"]) if _given(request, "input_data") else None,
            spatial_reader=source._reader if not source.online else None,
        )
        out = _prepare_out_dir(request, inventory.protected_paths)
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
                )
                writer.add(prediction)
            except Exception as exc:  # noqa: BLE001 - keep successful rows
                failures[row.image_key] = (type(exc).__name__,)
        status = "complete" if not failures else "partial"
        writer.finalize(status=status, failures=failures)
    return RunOutcome(
        status=status,
        exit_code=EXIT_COMPLETE if status == "complete" else EXIT_PARTIAL,
        record={"product": str(out), "failures": failures},
    )


def run_evaluate(
    request: Mapping[str, Any], *, explicit_options: frozenset[str] = frozenset()
) -> RunOutcome:
    from .evaluation import evaluate_product

    validate_request("evaluate", request, explicit_options=explicit_options)
    product = open_predictions(Path(request["predictions"]))
    published = {
        key: {
            "width": row["width"],
            "height": row["height"],
            "image_sha256": row["image_sha256"],
        }
        for key, row in product.index.items()
        if row.get("status") == "success"
    }
    truth = load_supervision(
        Path(request["truth_data"]),
        coco_instances=Path(request["coco_instances"]),
        image_root=Path(request["input_images_dir"]) if _given(request, "input_images_dir") else None,
        categories=tuple(product.schema.names),
        annotations_complete=bool(request.get("annotations_complete")),
        group_column=request.get("group_column"),
        input_bbox_format=str(request.get("input_bbox_format") or "xywh"),
        expected_schema=product.schema,
        published_images=published,
    )
    out = _prepare_out_dir(request, truth.protected_paths + product.protection_paths())
    result = evaluate_product(
        product,
        truth,
        connectivity=request.get("connectivity"),
        boundary_tolerance_px=request.get("boundary_tolerance_px"),
        out_dir=out,
        counts_reference=request.get("counts_reference"),
    )
    return RunOutcome(
        status="complete" if result["status"] == "complete" else "partial",
        exit_code=EXIT_COMPLETE if result["status"] == "complete" else EXIT_PARTIAL,
        record=result,
    )
