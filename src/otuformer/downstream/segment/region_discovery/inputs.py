"""Region-discovery request resolution, selection and reference sampling.

Request resolution is pure and runs before any output mutation: it validates
option combinations, resolves fitting defaults, leaves prototype-inherited
options unresolved, and separates offline inspection from feature extraction.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..records import SegmentRow

__all__ = [
    "RegionInputError",
    "RegionRequest",
    "resolve_region_request",
    "load_region_rows",
    "sample_reference_rows",
]

METHODS = ("patch", "part-dino")
FOREGROUND_SOURCES = ("alpha", "coco_truth", "full_image")
REGION_RESOLUTIONS = ("model-view", "original")
FEATURE_BRANCHES = ("teacher", "student")
FEATURE_NORMS = ("backbone", "none")
FUSION_KINDS = ("single-stage", "same-grid", "multi-scale")
AGGREGATIONS = ("per-layer", "mean", "concat", "weighted-sum")
DEVICES = ("auto", "cpu", "cuda", "mps")
BBOX_FORMATS = ("xywh", "xyxy", "auto")
COCO_REPRESENTATIONS = ("merged", "components", "both")
COCO_MASK_FORMATS = ("rle", "polygon", "both")
SAVE_CROP_MODES = ("none", "separate", "sheet", "megacrops")
SAVE_MASKED_MODES = ("none", "black", "binary", "color")
SAVE_OVERLAY_MODES = ("none", "color", "color-fill", "monochrome")
OUTPUT_BBOX_FORMATS = ("xywh", "xyxy")
LAYER_PRESETS = ("last", "last4", "distributed4")

_FIELDS = frozenset(
    {
        "method",
        "k",
        "seed",
        "out_dir",
        "overwrite",
        "checkpoint",
        "spatial_input",
        "input_images_dir",
        "input_data",
        "feature_branch",
        "feature_layers",
        "feature_layer_preset",
        "feature_norm",
        "feature_aggregation",
        "feature_fusion",
        "extract_size",
        "device",
        "deterministic",
        "batch_size",
        "num_workers",
        "cpus",
        "foreground_source",
        "coco_foreground",
        "foreground_categories",
        "region_resolution",
        "ramp_width",
        "watershed_min_distance",
        "seed_distance",
        "min_region_area",
        "n_reference",
        "reference_data",
        "prototypes",
        "truth_data",
        "coco_instances",
        "categories",
        "assume_annotations_complete",
        "input_bbox_format",
        "predictions",
        "resume",
        "coco_representation",
        "coco_mask_format",
        "save_object_crops",
        "megaregion_distance_px",
        "save_masked_image",
        "save_overlay",
        "output_bbox_format",
    }
)

_ALIASES = {"seed_distance": ("seed_distance", "watershed_min_distance")}
_OFFLINE_INACTIVE = (
    "method",
    "deterministic",
    "k",
    "seed",
    "checkpoint",
    "spatial_input",
    "input_images_dir",
    "input_data",
    "feature_branch",
    "feature_layers",
    "feature_layer_preset",
    "feature_norm",
    "feature_aggregation",
    "feature_fusion",
    "extract_size",
    "device",
    "batch_size",
    "num_workers",
    "foreground_source",
    "coco_foreground",
    "foreground_categories",
    "region_resolution",
    "ramp_width",
    "watershed_min_distance",
    "seed_distance",
    "min_region_area",
    "n_reference",
    "reference_data",
    "prototypes",
    "resume",
    "coco_representation",
    "coco_mask_format",
    "save_object_crops",
    "megaregion_distance_px",
    "save_masked_image",
    "save_overlay",
    "output_bbox_format",
)


class RegionInputError(ValueError):
    """Invalid region-discovery request or selection; nothing was written."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class RegionRequest:
    method: str | None
    k: int | None
    seed: int
    out_dir: Path
    overwrite: bool
    checkpoint: Path | None
    spatial_input: Path | None
    input_images_dir: Path | None
    input_data: Path | None
    feature_branch: str
    feature_layers: str | None
    feature_layer_preset: str | None
    feature_norm: str | None
    feature_aggregation: str | None
    feature_fusion: str | None
    extract_size: str | None
    device: str
    batch_size: int
    num_workers: int
    cpus: int
    foreground_source: str
    foreground_coco: Path | None
    foreground_categories: tuple[str, ...]
    region_resolution: str | None
    ramp_width: int | None
    seed_distance: int | None
    min_region_area: int | None
    n_reference: int
    reference_data: Path | None
    prototypes: Path | None
    truth_data: Path | None
    coco_instances: Path | None
    categories: tuple[str, ...]
    assume_annotations_complete: bool
    input_bbox_format: str
    predictions: Path | None
    resume: bool
    coco_representation: str
    coco_mask_format: str
    save_object_crops: str = "none"
    megaregion_distance_px: float = 5.0
    save_masked_image: str = "none"
    save_overlay: str = "none"
    output_bbox_format: str = "xywh"
    deterministic: bool = False


def _names(value: Any, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        values = (value,)
    elif isinstance(value, (list, tuple)):
        values = tuple(value)
    else:
        raise RegionInputError("invalid_parameter", f"{field} must be a list of names")
    cleaned = []
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise RegionInputError(
                "invalid_parameter", f"{field} entries must be non-empty strings"
            )
        cleaned.append(item.strip())
    if len(set(cleaned)) != len(cleaned):
        raise RegionInputError("invalid_parameter", f"{field} repeats a name")
    return tuple(cleaned)


def _int(value: Any, field: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RegionInputError("invalid_parameter", f"{field} must be an integer")
    if minimum is not None and value < minimum:
        raise RegionInputError(
            "invalid_parameter", f"{field} must be at least {minimum}"
        )
    return int(value)


def _path(value: Any, field: str) -> Path | None:
    if value is None or value == "":
        return None
    if not isinstance(value, (str, Path)):
        raise RegionInputError("invalid_parameter", f"{field} must be a path")
    return Path(value)


def _require_file(path: Path | None, field: str) -> Path | None:
    if path is None:
        return None
    if not path.is_file():
        raise RegionInputError(
            "invalid_path", f"{field} path does not exist or is not a file: {path}"
        )
    return path


def _require_dir(path: Path | None, field: str) -> Path | None:
    if path is None:
        return None
    if not path.is_dir():
        raise RegionInputError(
            "invalid_path", f"{field} path does not exist or is not a directory: {path}"
        )
    return path


def _aliases(name: str) -> tuple[str, ...]:
    if name in ("seed_distance", "watershed_min_distance"):
        return ("seed_distance", "watershed_min_distance")
    return (name,)


def _raw(values: Mapping[str, Any], name: str) -> Any:
    for key in _aliases(name):
        if key in values:
            return values[key]
    return None


def _present(values: Mapping[str, Any], name: str) -> bool:
    return any(key in values for key in _aliases(name))


def _explicit(
    name: str,
    values: Mapping[str, Any],
    explicit_options: frozenset[str],
    default: Any = None,
) -> bool:
    names = _aliases(name)
    if any(key in explicit_options for key in names):
        return True
    value = _raw(values, name)
    if value is None or value == "" or value == () or value == []:
        return False
    if default is None:
        return True
    return value != default


def _validate_layers_and_preset(
    feature_layers: Any,
    feature_layer_preset: Any,
) -> tuple[str | None, str | None]:
    layers = None if feature_layers in (None, "") else str(feature_layers)
    preset = None if feature_layer_preset in (None, "") else str(feature_layer_preset)
    if layers is not None and preset is not None:
        raise RegionInputError(
            "invalid_parameter",
            "feature_layers and feature_layer_preset are mutually exclusive",
        )
    if preset is not None and preset not in LAYER_PRESETS:
        raise RegionInputError(
            "invalid_parameter",
            f"feature_layer_preset must be one of {LAYER_PRESETS}",
        )
    return layers, preset


def resolve_region_request(
    values: Mapping[str, Any],
    explicit_options: frozenset[str] = frozenset(),
) -> RegionRequest:
    """Resolve one region-discovery request without touching output paths."""
    if not isinstance(values, Mapping):
        raise RegionInputError("invalid_request", "region request must be a mapping")
    unknown = set(values) - _FIELDS
    if unknown:
        raise RegionInputError(
            "unknown_option", f"unknown region option(s): {sorted(unknown)}"
        )
    explicit = frozenset(explicit_options or ())
    deterministic = values.get("deterministic", False)
    if not isinstance(deterministic, bool):
        raise RegionInputError("invalid_parameter", "deterministic must be a boolean")

    out_value = values.get("out_dir")
    out_dir = _path(out_value, "out_dir")
    if out_dir is None:
        raise RegionInputError("missing_out_dir", "--out-dir is required")
    if out_dir.exists() and not out_dir.is_dir():
        raise RegionInputError(
            "invalid_path", f"out_dir exists and is not a directory: {out_dir}"
        )
    overwrite = bool(values.get("overwrite", False))
    resume = bool(values.get("resume", False))

    seed = _int(values.get("seed", 42) if values.get("seed") is not None else 42, "seed", minimum=0)
    batch_size = _int(
        values.get("batch_size", 32) if values.get("batch_size") is not None else 32,
        "batch_size",
        minimum=1,
    )
    num_workers = _int(
        values.get("num_workers", 4) if values.get("num_workers") is not None else 4,
        "num_workers",
        minimum=0,
    )
    cpus = _int(
        values.get("cpus", 8) if values.get("cpus") is not None else 8,
        "cpus",
        minimum=1,
    )
    device = str(values.get("device") or "auto")
    if device not in DEVICES:
        raise RegionInputError("invalid_parameter", f"device must be one of {DEVICES}")
    input_bbox_format = str(values.get("input_bbox_format") or "xywh")
    if input_bbox_format not in BBOX_FORMATS:
        raise RegionInputError(
            "invalid_parameter",
            f"input_bbox_format must be one of {BBOX_FORMATS}",
        )
    coco_representation = str(values.get("coco_representation") or "both")
    if coco_representation not in COCO_REPRESENTATIONS:
        raise RegionInputError(
            "invalid_parameter",
            f"coco_representation must be one of {COCO_REPRESENTATIONS}",
        )
    coco_mask_format = str(values.get("coco_mask_format") or "rle")
    if coco_mask_format not in COCO_MASK_FORMATS:
        raise RegionInputError(
            "invalid_parameter",
            f"coco_mask_format must be one of {COCO_MASK_FORMATS}",
        )
    save_object_crops = str(values.get("save_object_crops") or "none")
    if save_object_crops not in SAVE_CROP_MODES:
        raise RegionInputError(
            "invalid_parameter",
            f"save_object_crops must be one of {SAVE_CROP_MODES}",
        )
    megaregion_raw = values.get("megaregion_distance_px", 5.0)
    if megaregion_raw is None:
        megaregion_raw = 5.0
    if isinstance(megaregion_raw, bool) or not isinstance(megaregion_raw, (int, float)):
        raise RegionInputError(
            "invalid_parameter", "megaregion_distance_px must be a finite nonnegative number"
        )
    megaregion_distance_px = float(megaregion_raw)
    if not math.isfinite(megaregion_distance_px) or megaregion_distance_px < 0.0:
        raise RegionInputError(
            "invalid_parameter", "megaregion_distance_px must be a finite nonnegative number"
        )
    save_masked_image = str(values.get("save_masked_image") or "none")
    if save_masked_image not in SAVE_MASKED_MODES:
        raise RegionInputError(
            "invalid_parameter",
            f"save_masked_image must be one of {SAVE_MASKED_MODES}",
        )
    save_overlay = str(values.get("save_overlay") or "none")
    if save_overlay not in SAVE_OVERLAY_MODES:
        raise RegionInputError(
            "invalid_parameter",
            f"save_overlay must be one of {SAVE_OVERLAY_MODES}",
        )
    output_bbox_format = str(values.get("output_bbox_format") or "xywh")
    if output_bbox_format not in OUTPUT_BBOX_FORMATS:
        raise RegionInputError(
            "invalid_parameter",
            f"output_bbox_format must be one of {OUTPUT_BBOX_FORMATS}",
        )
    foreground_source = str(values.get("foreground_source") or "alpha")
    if foreground_source not in FOREGROUND_SOURCES:
        raise RegionInputError(
            "invalid_parameter",
            f"foreground_source must be one of {FOREGROUND_SOURCES}",
        )
    foreground_categories = _names(
        values.get("foreground_categories"), "foreground_categories"
    )
    categories = _names(values.get("categories"), "categories")
    assume_annotations_complete = bool(values.get("assume_annotations_complete", False))

    checkpoint = _path(values.get("checkpoint"), "checkpoint")
    spatial_input = _path(values.get("spatial_input"), "spatial_input")
    input_images_dir = _path(values.get("input_images_dir"), "input_images_dir")
    input_data = _path(values.get("input_data"), "input_data")
    predictions = _path(values.get("predictions"), "predictions")
    prototypes = _path(values.get("prototypes"), "prototypes")
    reference_data = _path(values.get("reference_data"), "reference_data")
    truth_data = _path(values.get("truth_data"), "truth_data")
    coco_instances = _path(values.get("coco_instances"), "coco_instances")
    coco_foreground = _path(values.get("coco_foreground"), "coco_foreground")

    n_reference_raw = values.get("n_reference", 6000)
    n_reference = _int(
        6000 if n_reference_raw is None else n_reference_raw,
        "n_reference",
        minimum=1,
    )

    if resume and overwrite:
        raise RegionInputError(
            "invalid_resume", "--resume is incompatible with --overwrite"
        )

    # Offline evaluation is a distinct leaf: no model, feature, foreground or
    # reference options may influence it, and a saved product + truth are required.
    if predictions is not None:
        if deterministic:
            raise RegionInputError("inactive_option", "deterministic is inactive for offline region evaluation")
        defaults = {
            "method": "patch",
            "k": 8,
            "seed": 42,
            "feature_branch": "teacher",
            "feature_norm": "backbone",
            "feature_fusion": "single-stage",
            "extract_size": "auto",
            "device": "auto",
            "batch_size": 32,
            "num_workers": 4,
            "foreground_source": "alpha",
            "region_resolution": "model-view",
            "ramp_width": 5,
            "seed_distance": 2,
            "watershed_min_distance": 2,
            "min_region_area": 10,
            "coco_representation": "both",
            "coco_mask_format": "rle",
            "resume": False,
            "save_object_crops": "none",
            "megaregion_distance_px": 5.0,
            "save_masked_image": "none",
            "save_overlay": "none",
            "output_bbox_format": "xywh",
            "n_reference": 6000,
            "deterministic": False,
        }
        for name in _OFFLINE_INACTIVE:
            if _explicit(name, values, explicit, defaults.get(name)):
                raise RegionInputError(
                    "inactive_option",
                    f"{name} is inactive for offline region evaluation",
                )
        if truth_data is None or coco_instances is None:
            raise RegionInputError(
                "missing_truth",
                "offline region evaluation needs --truth-data and --coco-instances",
            )
        _require_file(truth_data, "truth_data")
        _require_file(coco_instances, "coco_instances")
        _require_dir(predictions, "predictions")
        method = "patch"
        k = 8
        feature_layers = None
        feature_layer_preset = None
        feature_norm = "backbone"
        feature_aggregation = "per-layer"
        feature_fusion = "single-stage"
        extract_size = "auto"
        feature_branch = "teacher"
        region_resolution = "model-view"
        ramp_width = 5
        seed_distance = 2
        min_region_area = 10
        return RegionRequest(
            method=method,
            k=k,
            seed=seed,
            out_dir=out_dir,
            overwrite=overwrite,
            checkpoint=None,
            spatial_input=None,
            input_images_dir=None,
            input_data=None,
            feature_branch=feature_branch,
            feature_layers=feature_layers,
            feature_layer_preset=feature_layer_preset,
            feature_norm=feature_norm,
            feature_aggregation=feature_aggregation,
            feature_fusion=feature_fusion,
            extract_size=extract_size,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            cpus=cpus,
            foreground_source=foreground_source,
            foreground_coco=None,
            foreground_categories=(),
            region_resolution=region_resolution,
            ramp_width=ramp_width,
            seed_distance=seed_distance,
            min_region_area=min_region_area,
            n_reference=n_reference,
            reference_data=None,
            prototypes=None,
            truth_data=truth_data,
            coco_instances=coco_instances,
            categories=categories,
            assume_annotations_complete=assume_annotations_complete,
            input_bbox_format=input_bbox_format,
            predictions=predictions,
            resume=False,
            coco_representation=coco_representation,
            coco_mask_format=coco_mask_format,
            save_object_crops="none",
            megaregion_distance_px=5.0,
            save_masked_image="none",
            save_overlay="none",
            output_bbox_format="xywh",
            deterministic=False,
        )

    if prototypes is not None and reference_data is not None:
        raise RegionInputError(
            "exclusive_reference",
            "--reference-data and --prototypes are mutually exclusive",
        )
    if _explicit("n_reference", values, explicit, 6000) and reference_data is None:
        raise RegionInputError(
            "missing_reference",
            "--n-reference requires reference mode (--reference-data)",
        )

    checkpoint = _require_file(checkpoint, "checkpoint")
    spatial_input = _require_dir(spatial_input, "spatial_input")
    input_images_dir = _require_dir(input_images_dir, "input_images_dir")
    input_data = _require_file(input_data, "input_data")
    prototypes = _require_file(prototypes, "prototypes")
    reference_data = _require_file(reference_data, "reference_data")
    truth_data = _require_file(truth_data, "truth_data")
    coco_instances = _require_file(coco_instances, "coco_instances")

    if (checkpoint is None) == (spatial_input is None):
        raise RegionInputError(
            "ambiguous_source",
            "pass exactly one of --checkpoint or --spatial-input",
        )
    if checkpoint is not None and input_images_dir is None:
        raise RegionInputError(
            "missing_images", "checkpoint runs need --input-images-dir"
        )
    if (
        spatial_input is not None
        and input_images_dir is None
        and (
            save_object_crops != "none"
            or save_overlay != "none"
            or save_masked_image == "black"
        )
    ):
        raise RegionInputError(
            "export_needs_images",
            "RGB exports need --input-images-dir with --spatial-input; "
            "a cache stores no pixels (use --save-masked-image binary or color "
            "for cache-only display)",
        )

    prototypes_mode = prototypes is not None
    method = None
    if prototypes_mode:
        if _explicit("method", values, explicit, "patch"):
            raw_method = _raw(values, "method")
            if raw_method not in (None, ""):
                method = str(raw_method)
                if method not in METHODS:
                    raise RegionInputError(
                        "invalid_parameter", f"method must be one of {METHODS}"
                    )
    else:
        method = str(_raw(values, "method") or "patch")
        if method not in METHODS:
            raise RegionInputError("invalid_parameter", f"method must be one of {METHODS}")

    k = None
    if prototypes_mode:
        if _explicit("k", values, explicit, 8):
            raw_k = _raw(values, "k")
            if raw_k is not None:
                k = _int(raw_k, "k", minimum=1)
    else:
        raw_k = _raw(values, "k")
        k = _int(8 if raw_k is None else raw_k, "k", minimum=1)

    feature_branch = str(values.get("feature_branch") or "teacher")
    if feature_branch not in FEATURE_BRANCHES:
        raise RegionInputError(
            "invalid_parameter", f"feature_branch must be one of {FEATURE_BRANCHES}"
        )

    raw_layers = values.get("feature_layers")
    raw_preset = values.get("feature_layer_preset")
    if prototypes_mode and not _explicit("feature_layers", values, explicit, None) and not _explicit("feature_layer_preset", values, explicit, None):
        layers_raw = None
        preset_raw = None
    else:
        layers_raw = raw_layers if _explicit("feature_layers", values, explicit, None) else (
            raw_layers if not prototypes_mode else None
        )
        preset_raw = raw_preset if _explicit("feature_layer_preset", values, explicit, None) else (
            raw_preset if not prototypes_mode else None
        )
    feature_layers, feature_layer_preset = _validate_layers_and_preset(layers_raw, preset_raw)

    if prototypes_mode:
        raw_norm = _raw(values, "feature_norm")
        feature_norm = (
            str(raw_norm)
            if _explicit("feature_norm", values, explicit, "backbone")
            and raw_norm not in (None, "")
            else None
        )
    else:
        feature_norm = str(_raw(values, "feature_norm") or "backbone")
    if feature_norm is not None and feature_norm not in FEATURE_NORMS:
        raise RegionInputError(
            "invalid_parameter", f"feature_norm must be one of {FEATURE_NORMS}"
        )

    if prototypes_mode:
        raw_fusion = _raw(values, "feature_fusion")
        feature_fusion = (
            str(raw_fusion)
            if _explicit("feature_fusion", values, explicit, "single-stage")
            and raw_fusion not in (None, "")
            else None
        )
    else:
        feature_fusion = str(_raw(values, "feature_fusion") or "single-stage")
    if feature_fusion is not None:
        if feature_fusion in ("same-grid", "multi-scale"):
            raise RegionInputError(
                "unsupported",
                f"feature_fusion {feature_fusion!r} is unsupported; only single-stage is supported",
            )
        if feature_fusion not in FUSION_KINDS:
            raise RegionInputError(
                "invalid_parameter", f"feature_fusion must be one of {FUSION_KINDS}"
            )

    if prototypes_mode:
        raw_agg = _raw(values, "feature_aggregation")
        feature_aggregation = (
            str(raw_agg)
            if _explicit("feature_aggregation", values, explicit, None)
            and raw_agg not in (None, "")
            else None
        )
    else:
        raw_aggregation = _raw(values, "feature_aggregation")
        count = 1
        if feature_layer_preset in ("last4", "distributed4"):
            count = 4
        elif feature_layers:
            parts = [part.strip() for part in feature_layers.split(",") if part.strip()]
            count = max(1, len(parts))
        if raw_aggregation in (None, ""):
            feature_aggregation = "per-layer" if count == 1 else "concat"
        else:
            feature_aggregation = str(raw_aggregation)
        if feature_aggregation == "weighted-sum":
            raise RegionInputError(
                "unsupported",
                "feature_aggregation 'weighted-sum' is unsupported; never fit fusion weights",
            )
        if feature_aggregation not in AGGREGATIONS:
            raise RegionInputError(
                "invalid_parameter",
                f"feature_aggregation must be one of {AGGREGATIONS}",
            )
        expected = "per-layer" if count == 1 else ("mean", "concat")
        if (count == 1 and feature_aggregation != "per-layer") or (
            count > 1 and feature_aggregation not in ("mean", "concat")
        ):
            raise RegionInputError(
                "invalid_parameter",
                f"single-stage aggregation {feature_aggregation!r} does not match {count} source(s)",
            )
    if feature_aggregation is not None and prototypes_mode:
        if feature_aggregation == "weighted-sum":
            raise RegionInputError(
                "unsupported",
                "feature_aggregation 'weighted-sum' is unsupported; never fit fusion weights",
            )
        if feature_aggregation not in AGGREGATIONS:
            raise RegionInputError(
                "invalid_parameter",
                f"feature_aggregation must be one of {AGGREGATIONS}",
            )

    if prototypes_mode:
        raw_extract = _raw(values, "extract_size")
        extract_size = (
            raw_extract
            if _explicit("extract_size", values, explicit, "auto")
            and raw_extract not in (None, "")
            else None
        )
    else:
        extract_raw = _raw(values, "extract_size")
        extract_size = "auto" if extract_raw in (None, "") else extract_raw
    if extract_size is not None:
        if isinstance(extract_size, bool):
            raise RegionInputError("invalid_parameter", "extract_size must be auto or a positive integer")
        text = "auto" if extract_size == "auto" else str(extract_size)
        if text != "auto":
            try:
                size_value = int(text)
            except (TypeError, ValueError):
                raise RegionInputError(
                    "invalid_parameter", "extract_size must be auto or a positive integer"
                ) from None
            if size_value <= 0 or str(size_value) != text:
                raise RegionInputError(
                    "invalid_parameter", "extract_size must be auto or a positive integer"
                )
        extract_size = text

    if prototypes_mode:
        raw_resolution = _raw(values, "region_resolution")
        region_resolution = (
            str(raw_resolution)
            if _explicit("region_resolution", values, explicit, "model-view")
            and raw_resolution not in (None, "")
            else None
        )
    else:
        region_resolution = str(_raw(values, "region_resolution") or "model-view")
    if region_resolution is not None and region_resolution not in REGION_RESOLUTIONS:
        raise RegionInputError(
            "invalid_parameter",
            f"region_resolution must be one of {REGION_RESOLUTIONS}",
        )

    def _region_param(name: str, default: int) -> int | None:
        if prototypes_mode:
            if not _explicit(name, values, explicit, default):
                return None
            raw = _raw(values, name)
            value = default if raw is None else raw
        else:
            raw = _raw(values, name)
            value = default if raw is None else raw
        if name == "ramp_width":
            return _int(value, "ramp_width", minimum=1)
        if name in ("seed_distance", "watershed_min_distance"):
            return _int(value, "seed_distance", minimum=0)
        return _int(value, "min_region_area", minimum=0)

    ramp_width = _region_param("ramp_width", 5)
    seed_distance = _region_param("seed_distance", 2)
    min_region_area = _region_param("min_region_area", 10)

    if spatial_input is not None and foreground_source == "alpha":
        raise RegionInputError(
            "spatial_input_alpha",
            "--spatial-input cannot provide original RGBA alpha foreground; "
            "use --foreground-source coco_truth or full_image with patch mode",
        )
    if method == "part-dino" and foreground_source == "full_image":
        raise RegionInputError(
            "unsupported_foreground",
            "part-dino rejects full-image foreground; supply alpha, COCO truth, or a spatial source",
        )
    if method == "part-dino" and spatial_input is not None and input_images_dir is None:
        raise RegionInputError(
            "part_dino_needs_rgb",
            "part-dino with --spatial-input requires --input-images-dir for RAMP pixels",
        )

    if foreground_source == "coco_truth":
        if coco_foreground is None:
            raise RegionInputError(
                "missing_coco_foreground",
                "--foreground-source coco_truth requires --coco-foreground",
            )
        _require_file(coco_foreground, "coco_foreground")
        from ....data.coco import CocoSourceError, load_coco_source

        try:
            payload, _snapshot = load_coco_source(coco_foreground)
        except CocoSourceError as exc:
            raise RegionInputError(
                "invalid_coco_foreground", f"cannot read foreground COCO: {exc}"
            ) from exc
        names = {
            str(item.get("name")).strip()
            for item in payload.get("categories") or ()
            if isinstance(item, Mapping)
            and isinstance(item.get("name"), str)
            and str(item.get("name")).strip()
        }
        if not names:
            raise RegionInputError(
                "invalid_coco_foreground",
                "foreground COCO needs named categories",
            )
        unknown = set(foreground_categories) - names
        if unknown:
            raise RegionInputError(
                "invalid_categories",
                f"unknown foreground categor(y/ies): {sorted(unknown)}",
            )
    else:
        if coco_foreground is not None or foreground_categories:
            raise RegionInputError(
                "inactive_option",
                "coco_foreground and foreground_categories apply only to coco_truth foreground; "
                "use --coco-instances for evaluation truth",
            )

    if truth_data is not None or coco_instances is not None:
        if truth_data is None:
            raise RegionInputError(
                "missing_truth", "evaluation needs both --truth-data and --coco-instances"
            )
        if coco_instances is None:
            raise RegionInputError(
                "missing_coco", "evaluation needs both --truth-data and --coco-instances"
            )
    else:
        if categories or assume_annotations_complete:
            raise RegionInputError(
                "inactive_truth", "evaluation options require --truth-data and --coco-instances"
            )

    if deterministic and (checkpoint is None or spatial_input is not None):
        raise RegionInputError(
            "deterministic_needs_checkpoint",
            "--deterministic requires an online --checkpoint source; cached spatial input is read-only",
        )
    return RegionRequest(
        method=method,
        k=k,
        seed=seed,
        out_dir=out_dir,
        overwrite=overwrite,
        checkpoint=checkpoint,
        spatial_input=spatial_input,
        input_images_dir=input_images_dir,
        input_data=input_data,
        feature_branch=feature_branch,
        feature_layers=feature_layers,
        feature_layer_preset=feature_layer_preset,
        feature_norm=feature_norm,
        feature_aggregation=feature_aggregation,
        feature_fusion=feature_fusion,
        extract_size=extract_size,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        cpus=cpus,
        foreground_source=foreground_source,
        foreground_coco=coco_foreground,
        foreground_categories=foreground_categories,
        region_resolution=region_resolution,
        ramp_width=ramp_width,
        seed_distance=seed_distance,
        min_region_area=min_region_area,
        n_reference=n_reference,
        reference_data=reference_data,
        prototypes=prototypes,
        truth_data=truth_data,
        coco_instances=coco_instances,
        categories=categories,
        assume_annotations_complete=assume_annotations_complete,
        input_bbox_format=input_bbox_format,
        predictions=None,
        resume=resume,
        coco_representation=coco_representation,
        coco_mask_format=coco_mask_format,
        save_object_crops=save_object_crops,
        megaregion_distance_px=megaregion_distance_px,
        save_masked_image=save_masked_image,
        save_overlay=save_overlay,
        output_bbox_format=output_bbox_format,
        deterministic=deterministic,
    )


def load_region_rows(
    request: RegionRequest,
    *,
    selection: Path | None,
    reference: bool,
) -> tuple[SegmentRow, ...]:
    """Load separated prediction/reference rows with segment selection semantics."""
    from ..inputs import SegmentInputError, load_prediction_inventory

    if request.predictions is not None:
        raise RegionInputError(
            "offline_predictions",
            "offline mode evaluates a saved product and loads no image rows",
        )
    if reference and selection is None:
        raise RegionInputError(
            "missing_reference", "reference row loading needs a reference CSV"
        )
    if request.spatial_input is not None:
        from ....spatial.storage import open_spatial_product

        try:
            reader = open_spatial_product(Path(request.spatial_input))
        except Exception as exc:  # noqa: BLE001 - one actionable selection error
            raise RegionInputError(
                "invalid_path", f"cannot open spatial product: {exc}"
            ) from exc
        try:
            try:
                inventory = load_prediction_inventory(
                    image_root=None,
                    selection=None if selection is None else Path(selection),
                    spatial_reader=reader,
                )
            except SegmentInputError as exc:
                raise RegionInputError(exc.code, str(exc)) from exc
        finally:
            reader.close()
    else:
        if request.input_images_dir is None:
            raise RegionInputError(
                "missing_images", "online region selection needs --input-images-dir"
            )
        try:
            inventory = load_prediction_inventory(
                image_root=Path(request.input_images_dir),
                selection=None if selection is None else Path(selection),
            )
        except SegmentInputError as exc:
            raise RegionInputError(exc.code, str(exc)) from exc
    if inventory.failures:
        details = "; ".join(
            f"{key}: {','.join(codes)}" for key, codes in inventory.failures.items()
        )
        raise RegionInputError("selection_failures", f"unreadable selected images: {details}")
    return tuple(inventory.rows)


def sample_reference_rows(
    rows: Sequence[SegmentRow],
    n_reference: int,
    seed: int,
) -> tuple[tuple[SegmentRow, ...], dict[str, Any]]:
    """Deterministic absolute reference sampling without replacement, capped."""
    count = _int(n_reference, "n_reference", minimum=1)
    seed_value = _int(seed, "seed", minimum=0)
    source = tuple(rows)
    actual = min(count, len(source))
    rng = random.Random(seed_value)
    indices = sorted(rng.sample(range(len(source)), actual))
    chosen = tuple(source[index] for index in indices)
    metadata = {
        "requested": count,
        "actual": actual,
        "seed": seed_value,
        "keys": [str(row.image_key) for row in chosen],
        "image_sha256": [str(row.image_sha256) for row in chosen],
    }
    return chosen, metadata
