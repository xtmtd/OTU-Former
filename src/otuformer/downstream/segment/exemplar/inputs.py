"""Exemplar request resolution, frozen reference manifests and pure binding."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ....data.coco import CocoSourceError, index_coco, load_coco_source
from ....data.paths import (
    ReferenceError,
    iter_image_files,
    normalize_key,
    relative_key,
    resolve_reference,
)
from ....data.provenance import canonical_digest, snapshot_bytes
from ....downstream.segment.inputs import (
    SegmentInputError,
    load_prediction_inventory,
    load_supervision,
)
from ....downstream.segment.records import SegmentRow, SegmentSelection
from ....downstream.segment.targets import build_truth
from ....utils.io import check_output_dir
from .calibration import (
    CalibrationCondition,
    CalibrationScope,
    RankSelection,
    ValidationSelection,
    build_calibration_folds,
)

__all__ = [
    "MANIFEST_SCHEMA_VERSION",
    "SUPPORT_TYPES",
    "FOREGROUND_SOURCES",
    "FOREGROUND_SOURCE_CHOICES",
    "load_reference_data",
    "REFERENCE_MODES",
    "FUSION_MODES",
    "FEATURE_VIEWS",
    "ExemplarInputError",
    "ManifestReference",
    "ReferenceManifest",
    "ExemplarRequest",
    "resolve_exemplar_request",
    "build_exemplar_binding",
    "iter_reference_prompts",
]

MANIFEST_SCHEMA_VERSION = "otuformer.exemplar.references.v1"
SUPPORT_TYPES = ("mask", "box", "point")
FOREGROUND_SOURCES = ("annotation", "alpha", "full-image")
FOREGROUND_SOURCE_CHOICES = ("auto", "annotation", "alpha", "full-image")
REFERENCE_MODES = ("one-shot", "multi-shot")
FUSION_MODES = ("prototype", "score")
FEATURE_VIEWS = ("raw", "debiased")
FEATURE_BRANCHES = ("teacher", "student")
FEATURE_NORMS = ("backbone", "none")
FEATURE_FUSIONS = ("single-stage",)
FIXED_AGGREGATIONS = ("per-layer", "mean", "concat")
DEVICES = ("auto", "cpu", "cuda", "mps")
BBOX_FORMATS = ("xywh", "xyxy", "auto")
COCO_REPRESENTATIONS = ("merged", "components", "both")
COCO_MASK_FORMATS = ("rle", "polygon", "both")
SAVE_CROP_MODES = ("none", "separate", "sheet", "megacrops")
SAVE_MASKED_MODES = ("none", "black", "binary", "color")
SAVE_OVERLAY_MODES = ("none", "color", "color-fill", "monochrome")
SAVE_SUPPORT_MODES = ("none", "png")
OUTPUT_BBOX_FORMATS = ("xywh", "xyxy")
LAYER_PRESETS = ("last", "last4", "distributed4")
COUNT_SEMANTICS = ("candidate-components",)

_FIELDS = frozenset(
    {
        "input_data",
        "predictions",
        "checkpoint",
        "spatial_input",
        "feature_branch",
        "feature_layers",
        "feature_layer_preset",
        "feature_norm",
        "feature_aggregation",
        "feature_fusion",
        "extract_size",
        "input_images_dir",
        "basis_artifact",
        "reference_manifest",
        "reference_data",
        "foreground_source",
        "support_type",
        "reference_mode",
        "fusion_mode",
        "feature_view",
        "calibration_data",
        "calibration_coco_instances",
        "truth_data",
        "coco_instances",
        "categories",
        "assume_annotations_complete",
        "input_bbox_format",
        "boundary_tolerance_px",
        "connectivity",
        "counts_reference",
        "counts_reference_semantics",
        "device",
        "batch_size",
        "num_workers",
        "cpus",
        "out_dir",
        "overwrite",
        "resume",
        "save_object_crops",
        "megaregion_distance_px",
        "save_masked_image",
        "save_overlay",
        "save_support",
        "output_bbox_format",
        "coco_representation",
        "coco_mask_format",
        "export_components",
        "save_basis",
        "deterministic",
    }
)
_OFFLINE_INACTIVE = (
    "deterministic",
    "checkpoint",
    "spatial_input",
    "feature_branch",
    "feature_layers",
    "feature_layer_preset",
    "feature_norm",
    "feature_aggregation",
    "feature_fusion",
    "extract_size",
    "input_images_dir",
    "basis_artifact",
    "reference_manifest",
    "reference_data",
    "foreground_source",
    "support_type",
    "reference_mode",
    "fusion_mode",
    "feature_view",
    "calibration_data",
    "calibration_coco_instances",
    "device",
    "batch_size",
    "num_workers",
    "cpus",
    "resume",
    "save_object_crops",
    "megaregion_distance_px",
    "save_masked_image",
    "save_overlay",
    "save_support",
    "output_bbox_format",
    "coco_representation",
    "coco_mask_format",
    "export_components",
    "save_basis",
)
_REFERENCE_REQUIRED_KEYS = frozenset(
    {"image_key", "image", "width", "height"}
)
_REFERENCE_OPTIONAL_KEYS = frozenset(
    {"annotation_id", "species", "mask", "box_xyxy", "point_xy"}
)
_MANIFEST_KEYS = frozenset(
    {
        "schema_version",
        "dataset_id",
        "concept",
        "species_condition",
        "selection",
        "references",
        "exclusions",
        "calibration_conditions",
    }
)


class ExemplarInputError(ValueError):
    """Invalid exemplar request, manifest or calibration input."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _stable_id(value: Any, what: str) -> str:
    if isinstance(value, bool) or value is None:
        raise ExemplarInputError("invalid_manifest", f"{what} must be a string or integer")
    if isinstance(value, str):
        if not value:
            raise ExemplarInputError("invalid_manifest", f"{what} must not be empty")
        return value
    if isinstance(value, int):
        return str(value)
    raise ExemplarInputError("invalid_manifest", f"{what} must be a string or integer")


def _exact_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ExemplarInputError("invalid_parameter", f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ExemplarInputError("invalid_parameter", f"{name} must be at least {minimum}")
    return int(value)


def _names(value: Any, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        values = (value,)
    elif isinstance(value, (list, tuple)):
        values = tuple(value)
    else:
        raise ExemplarInputError("invalid_parameter", f"{name} must be a list of names")
    cleaned: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ExemplarInputError("invalid_parameter", f"{name} entries must be non-empty strings")
        cleaned.append(item.strip())
    if len(set(cleaned)) != len(cleaned):
        raise ExemplarInputError("invalid_parameter", f"{name} repeats a name")
    return tuple(cleaned)


def _canonical(value: Any) -> Any:
    try:
        return json.loads(
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise ExemplarInputError("invalid_parameter", "metadata must contain finite JSON values") from exc


def _raw(values: Mapping[str, Any], name: str) -> Any:
    return values.get(name)


def _explicit(
    name: str,
    values: Mapping[str, Any],
    explicit_options: frozenset[str],
    default: Any = None,
) -> bool:
    if name in explicit_options:
        return True
    value = values.get(name)
    if value is None or value == "" or value == () or value == []:
        return False
    if default is None:
        return True
    return value != default


def _reject_symlinks(absolute: Path) -> None:
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise ExemplarInputError(
                "unsafe_path", f"path must not contain a symlink component: {absolute}"
            )


def _absolute_lexical(value: Any, name: str) -> Path:
    if not isinstance(value, (str, os.PathLike)):
        raise ExemplarInputError("invalid_path", f"{name} must be a path")
    text = str(value)
    if not text:
        raise ExemplarInputError("invalid_path", f"{name} is empty")
    return Path(os.path.abspath(os.path.expanduser(text)))


def _safe_cli_path(value: Any, name: str, *, must_exist: bool, kind: str) -> Path:
    if not isinstance(value, (str, os.PathLike)):
        raise ExemplarInputError("invalid_path", f"{name} must be a path")
    raw = Path(os.path.expanduser(str(value)))
    if not str(raw) or raw.name in ("", ".", ".."):
        raise ExemplarInputError("invalid_path", f"{name} is empty or a directory")
    if ".." in raw.parts:
        raise ExemplarInputError("invalid_path", f"{name} must not contain '..'")
    lexical = Path(os.path.abspath(str(raw)))
    _reject_symlinks(lexical)
    if must_exist:
        if kind == "file":
            if not lexical.is_file():
                raise ExemplarInputError("invalid_path", f"{name} does not exist or is not a file: {lexical}")
        elif kind == "dir":
            if not lexical.is_dir():
                raise ExemplarInputError("invalid_path", f"{name} does not exist or is not a directory: {lexical}")
        return lexical
    parent = lexical.parent
    if not parent.exists() or not parent.is_dir() or parent.is_symlink():
        raise ExemplarInputError(
            "invalid_path", f"{name} parent must exist and not be a symlink: {parent}"
        )
    if lexical.exists() and (lexical.is_symlink() or not lexical.is_file()):
        raise ExemplarInputError("invalid_path", f"{name} destination is not a regular file: {lexical}")
    return lexical


def _plain_path(value: Any, name: str) -> Path | None:
    if value is None or value == "":
        return None
    if not isinstance(value, (str, os.PathLike)):
        raise ExemplarInputError("invalid_parameter", f"{name} must be a path")
    return Path(value)


def _require_file(path: Path | None, name: str) -> Path | None:
    if path is None:
        return None
    if not Path(path).is_file():
        raise ExemplarInputError("invalid_path", f"{name} does not exist or is not a file: {path}")
    return path


def _require_dir(path: Path | None, name: str) -> Path | None:
    if path is None:
        return None
    if not Path(path).is_dir():
        raise ExemplarInputError("invalid_path", f"{name} does not exist or is not a directory: {path}")
    return path


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(chunk)
    except OSError as exc:
        raise ExemplarInputError("invalid_path", f"cannot read {path}: {exc}") from exc
    return hasher.hexdigest()


def _manifest_relative_file(root: Path, value: Any, what: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ExemplarInputError("invalid_manifest", f"{what} must be a non-empty relative path")
    raw = Path(value)
    if raw.is_absolute():
        raise ExemplarInputError("invalid_manifest", f"{what} must be relative to the manifest directory")
    normalized_text = os.path.normpath(value)
    if normalized_text in ("", ".", "..") or normalized_text.startswith("../") or Path(normalized_text).is_absolute():
        raise ExemplarInputError("invalid_manifest", f"{what} escapes the manifest directory")
    normalized = Path(normalized_text)
    if ".." in normalized.parts:
        raise ExemplarInputError("invalid_manifest", f"{what} escapes the manifest directory")
    root_resolved = Path(root).resolve()
    lexical = root_resolved / normalized
    _reject_symlinks(lexical)
    resolved = lexical.resolve()
    if resolved == root_resolved or root_resolved not in resolved.parents:
        raise ExemplarInputError("invalid_manifest", f"{what} resolves outside the manifest directory")
    if not resolved.is_file():
        raise ExemplarInputError("missing_file", f"{what} does not exist: {value}")
    return resolved


def _json_object_bytes(path: Path, what: str) -> tuple[dict[str, Any], str]:
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise ExemplarInputError("invalid_path", f"cannot read {what}: {exc}") from exc
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ExemplarInputError("invalid_manifest", f"{what} is not UTF-8: {exc}") from exc

    def _unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ExemplarInputError("invalid_manifest", f"{what} repeats JSON key {key!r}")
            result[key] = value
        return result

    try:
        payload = json.loads(
            text,
            object_pairs_hook=_unique,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
        )
    except ExemplarInputError:
        raise
    except (ValueError, TypeError) as exc:
        raise ExemplarInputError("invalid_manifest", f"{what} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ExemplarInputError("invalid_manifest", f"{what} must be a JSON object")
    return payload, hashlib.sha256(data).hexdigest()


def _finite_pair_or_quad(value: Any, name: str, length: int) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ExemplarInputError("invalid_manifest", f"{name} must hold {length} numbers")
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ExemplarInputError("invalid_manifest", f"{name} entries must be numbers")
        number = float(item)
        if not math.isfinite(number):
            raise ExemplarInputError("invalid_manifest", f"{name} entries must be finite")
        result.append(number)
    return tuple(result)


def _image_dimensions(data: bytes, name: str) -> tuple[int, int]:
    from PIL import Image, UnidentifiedImageError

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                width, height = image.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ExemplarInputError("invalid_image", f"cannot decode {name}: {exc}") from exc
    if width <= 0 or height <= 0:
        raise ExemplarInputError("invalid_image", f"{name} has an empty extent")
    return int(width), int(height)


@dataclass(frozen=True)
class ManifestReference:
    image_key: str
    image: str
    image_path: Path
    image_sha256: str
    image_snapshot: Any
    annotation_id: Any
    width: int
    height: int
    species: str | None
    mask: str | None
    mask_path: Path | None
    mask_sha256: str | None
    box_xyxy: tuple[float, float, float, float] | None
    point_xy: tuple[float, float] | None
    inline_mask: np.ndarray | None = None

    def annotation_key(self) -> str | None:
        if self.annotation_id is None:
            return None
        return _stable_id(self.annotation_id, "annotation_id")

    def support_present(self, support_type: str) -> bool:
        if support_type == "mask":
            return self.mask_path is not None or self.inline_mask is not None
        if support_type == "box":
            return self.box_xyxy is not None
        if support_type == "point":
            return self.point_xy is not None
        return False

    def fold_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {"image_key": self.image_key}
        annotation_key = self.annotation_key()
        if annotation_key is not None:
            entry["annotation_id"] = annotation_key
        if self.mask is not None:
            entry["mask"] = self.mask
        elif self.inline_mask is not None:
            entry["mask"] = "inline-mask"
        if self.box_xyxy is not None:
            entry["box_xyxy"] = list(self.box_xyxy)
        if self.point_xy is not None:
            entry["point_xy"] = list(self.point_xy)
        return entry


@dataclass(frozen=True)
class ReferenceManifest:
    path: Path
    sha256: str
    schema_version: str
    dataset_id: str
    concept: str
    species_condition: str
    selection: Any
    references: tuple[ManifestReference, ...]
    exclusions: tuple[Any, ...]
    calibration_conditions: tuple[CalibrationCondition, ...]
    identity_digest: str
    source_kind: str = "manifest"
    canonical_sha256: str = ""

    def fold_mapping(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "dataset_id": self.dataset_id,
            "concept": self.concept,
            "species_condition": self.species_condition,
            "selection": self.selection,
            "references": [reference.fold_entry() for reference in self.references],
            "exclusions": list(self.exclusions),
            "calibration_conditions": [
                condition.to_json() for condition in self.calibration_conditions
            ],
        }

    def identity(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "identity_digest": self.identity_digest,
            "dataset_id": self.dataset_id,
            "concept": self.concept,
            "species_condition": self.species_condition,
            "references": [
                {
                    "image_key": reference.image_key,
                    **(
                        {"annotation_id": reference.annotation_key()}
                        if reference.annotation_key() is not None
                        else {}
                    ),
                    "image_sha256": reference.image_sha256,
                    "mask_sha256": reference.mask_sha256,
                    "box_xyxy": list(reference.box_xyxy) if reference.box_xyxy is not None else None,
                    "point_xy": list(reference.point_xy) if reference.point_xy is not None else None,
                    "species": reference.species,
                }
                for reference in self.references
            ],
            "calibration_conditions": [
                condition.to_json() for condition in self.calibration_conditions
            ],
        }


def _parse_manifest_condition(item: Any) -> CalibrationCondition:
    if not isinstance(item, Mapping):
        raise ExemplarInputError("invalid_manifest", "calibration_conditions entries must be objects")
    keys = set(item)
    if "foreground_source" not in keys:
        if keys != {"support_type", "reference_mode", "fusion_mode"}:
            raise ExemplarInputError(
                "invalid_manifest",
                "calibration_conditions entries need exactly support_type, reference_mode and fusion_mode",
            )
        try:
            return CalibrationCondition(
                support_type=item["support_type"],
                reference_mode=item["reference_mode"],
                fusion_mode=item["fusion_mode"],
            )
        except (ValueError, TypeError) as exc:
            raise ExemplarInputError("invalid_manifest", f"invalid calibration condition: {exc}") from exc
    source = item.get("foreground_source")
    if source not in FOREGROUND_SOURCES:
        raise ExemplarInputError(
            "invalid_manifest",
            f"calibration condition foreground_source must be one of {FOREGROUND_SOURCES}",
        )
    if source == "annotation":
        if keys != {"foreground_source", "support_type", "reference_mode", "fusion_mode"}:
            raise ExemplarInputError(
                "invalid_manifest",
                "annotation calibration condition needs foreground_source, support_type, reference_mode and fusion_mode",
            )
        try:
            return CalibrationCondition(
                support_type=item["support_type"],
                reference_mode=item["reference_mode"],
                fusion_mode=item["fusion_mode"],
                foreground_source="annotation",
            )
        except (ValueError, TypeError) as exc:
            raise ExemplarInputError("invalid_manifest", f"invalid calibration condition: {exc}") from exc
    if keys != {"foreground_source", "reference_mode", "fusion_mode"}:
        raise ExemplarInputError(
            "invalid_manifest",
            "alpha/full-image calibration condition needs exactly foreground_source, reference_mode and fusion_mode",
        )
    try:
        return CalibrationCondition(
            support_type=None,
            reference_mode=item["reference_mode"],
            fusion_mode=item["fusion_mode"],
            foreground_source=str(source),
        )
    except (ValueError, TypeError) as exc:
        raise ExemplarInputError("invalid_manifest", f"invalid calibration condition: {exc}") from exc


def load_reference_manifest(path: Path) -> ReferenceManifest:
    """Read and strictly validate the frozen reference-manifest contract."""
    manifest_path = Path(path)
    _reject_symlinks(manifest_path.absolute())
    if not manifest_path.is_file():
        raise ExemplarInputError("missing_reference_manifest", f"reference manifest not found: {manifest_path}")
    payload, sha = _json_object_bytes(manifest_path, "reference manifest")
    keys = set(payload)
    if keys != _MANIFEST_KEYS:
        missing = sorted(_MANIFEST_KEYS - keys)
        unknown = sorted(keys - _MANIFEST_KEYS)
        raise ExemplarInputError(
            "invalid_manifest",
            "reference manifest fields do not match the current schema"
            + (f"; missing {missing}" if missing else "")
            + (f"; unknown {unknown}" if unknown else ""),
        )
    if payload.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ExemplarInputError(
            "unsupported_manifest_version",
            f"reference manifest schema_version must be {MANIFEST_SCHEMA_VERSION!r}",
        )
    for name in ("dataset_id", "concept", "species_condition"):
        value = payload.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ExemplarInputError("invalid_manifest", f"{name} must be non-empty text")
    if payload["species_condition"] not in ("same-species", "held-out-species"):
        raise ExemplarInputError(
            "invalid_manifest",
            "species_condition must be 'same-species' or 'held-out-species'",
        )
    selection = payload.get("selection")
    if isinstance(selection, str):
        if not selection.strip():
            raise ExemplarInputError("invalid_manifest", "selection must not be empty")
    elif isinstance(selection, Mapping):
        if not selection:
            raise ExemplarInputError("invalid_manifest", "selection must not be empty")
        if "seed" in selection:
            _exact_int(selection["seed"], "selection seed", minimum=0)
        elif "rule" not in selection or not isinstance(selection["rule"], str) or not selection["rule"].strip():
            raise ExemplarInputError("invalid_manifest", "selection needs a seed or deterministic rule")
    else:
        raise ExemplarInputError("invalid_manifest", "selection must be a seed or deterministic rule")

    root = manifest_path.resolve().parent
    raw_references = payload.get("references")
    if not isinstance(raw_references, list) or not raw_references:
        raise ExemplarInputError("invalid_manifest", "references must be a non-empty ordered list")
    references: list[ManifestReference] = []
    seen_keys: set[str] = set()
    seen_annotations: set[str] = set()
    species_condition = str(payload["species_condition"])
    for entry in raw_references:
        if not isinstance(entry, Mapping):
            raise ExemplarInputError("invalid_manifest", "reference entries must be objects")
        entry_keys = set(entry)
        if not _REFERENCE_REQUIRED_KEYS <= entry_keys:
            raise ExemplarInputError(
                "invalid_manifest",
                f"reference entry is missing {sorted(_REFERENCE_REQUIRED_KEYS - entry_keys)}",
            )
        unknown = entry_keys - _REFERENCE_REQUIRED_KEYS - _REFERENCE_OPTIONAL_KEYS
        if unknown:
            raise ExemplarInputError(
                "invalid_manifest", f"reference entry has unknown field(s) {sorted(unknown)}"
            )
        image_key = _stable_id(entry.get("image_key"), "reference image_key")
        if image_key in seen_keys:
            raise ExemplarInputError("invalid_manifest", "references repeat an image_key")
        seen_keys.add(image_key)
        annotation_value = entry.get("annotation_id")
        if annotation_value is not None:
            if isinstance(annotation_value, bool) or not isinstance(annotation_value, (str, int)):
                raise ExemplarInputError("invalid_manifest", "reference annotation_id must be a string or integer")
            annotation_key = _stable_id(annotation_value, "reference annotation_id")
            if annotation_key in seen_annotations:
                raise ExemplarInputError("invalid_manifest", "references repeat an annotation_id")
            seen_annotations.add(annotation_key)
        width = _exact_int(entry.get("width"), "reference width", minimum=1)
        height = _exact_int(entry.get("height"), "reference height", minimum=1)
        image_relative = entry.get("image")
        image_path = _manifest_relative_file(root, image_relative, "reference image")
        image_data, image_snapshot = snapshot_bytes(image_path)
        actual_dimensions = _image_dimensions(image_data, f"reference image {image_relative!r}")
        if actual_dimensions != (width, height):
            raise ExemplarInputError(
                "image_dimensions_mismatch",
                f"reference image {image_key!r} is {actual_dimensions} but declares {(width, height)}",
            )
        species = entry.get("species")
        if species is not None:
            if not isinstance(species, str) or not species.strip():
                raise ExemplarInputError("invalid_manifest", "reference species must be non-empty text")
            species = species.strip()
        if species_condition == "held-out-species" and species is None:
            raise ExemplarInputError(
                "invalid_manifest", "held-out-species references need a species identity"
            )
        mask_value = entry.get("mask")
        mask_path = None
        mask_sha = None
        if mask_value is not None:
            if not isinstance(mask_value, str) or not mask_value.strip():
                raise ExemplarInputError("invalid_manifest", "reference mask must be a relative path")
            mask_path = _manifest_relative_file(root, mask_value, "reference mask")
            mask_data, _mask_snapshot = snapshot_bytes(mask_path)
            mask_sha = hashlib.sha256(mask_data).hexdigest()
        box_xyxy = None
        if "box_xyxy" in entry and entry.get("box_xyxy") is not None:
            box_xyxy = _finite_pair_or_quad(entry.get("box_xyxy"), "box_xyxy", 4)
        point_xy = None
        if "point_xy" in entry and entry.get("point_xy") is not None:
            point_xy = _finite_pair_or_quad(entry.get("point_xy"), "point_xy", 2)
        references.append(
            ManifestReference(
                image_key=image_key,
                image=str(image_relative),
                image_path=image_path,
                image_sha256=image_snapshot.sha256,
                image_snapshot=image_snapshot,
                annotation_id=annotation_value,
                width=width,
                height=height,
                species=species,
                mask=str(mask_value) if mask_value is not None else None,
                mask_path=mask_path,
                mask_sha256=mask_sha,
                box_xyxy=box_xyxy,
                point_xy=point_xy,
            )
        )
    exclusions = payload.get("exclusions")
    if not isinstance(exclusions, list):
        raise ExemplarInputError("invalid_manifest", "exclusions must be a list")
    raw_conditions = payload.get("calibration_conditions")
    if not isinstance(raw_conditions, list) or not raw_conditions:
        raise ExemplarInputError("invalid_manifest", "calibration_conditions must be a non-empty list")
    conditions: list[CalibrationCondition] = []
    seen_conditions = set()
    for item in raw_conditions:
        condition = _parse_manifest_condition(item)
        key = (condition.foreground_source, condition.support_type, condition.reference_mode, condition.fusion_mode)
        if key in seen_conditions:
            raise ExemplarInputError("invalid_manifest", "calibration_conditions repeats a condition")
        seen_conditions.add(key)
        conditions.append(condition)
    if not all(condition.foreground_source != "annotation" for condition in conditions):
        for reference in references:
            if reference.mask_path is None and reference.inline_mask is None and reference.box_xyxy is None and reference.point_xy is None:
                raise ExemplarInputError(
                    "invalid_manifest",
                    f"reference {reference.image_key!r} declares no support input",
                )
    manifest = ReferenceManifest(
        path=manifest_path.resolve(),
        sha256=sha,
        schema_version=MANIFEST_SCHEMA_VERSION,
        dataset_id=str(payload["dataset_id"]),
        concept=str(payload["concept"]),
        species_condition=species_condition,
        selection=_canonical(selection),
        references=tuple(references),
        exclusions=tuple(_canonical(item) for item in exclusions),
        calibration_conditions=tuple(conditions),
        identity_digest="",
        source_kind="manifest",
        canonical_sha256=sha,
    )
    identity_bytes = json.dumps(
        {
            "sha256": sha,
            "references": manifest.identity()["references"],
            "conditions": [condition.to_json() for condition in conditions],
            "dataset_id": manifest.dataset_id,
            "concept": manifest.concept,
            "species_condition": manifest.species_condition,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    object.__setattr__(manifest, "identity_digest", hashlib.sha256(identity_bytes.encode()).hexdigest())
    return manifest


@dataclass(frozen=True)
class ExemplarRequest:
    input_data: Path | None
    predictions: Path | None
    checkpoint: Path | None
    spatial_input: Path | None
    feature_branch: str
    feature_layers: str | None
    feature_layer_preset: str | None
    feature_norm: str
    feature_aggregation: str | None
    feature_fusion: str
    extract_size: str
    input_images_dir: Path | None
    basis_artifact: Path | None
    reference_manifest: Path | None
    manifest: ReferenceManifest | None
    support_type: str | None
    reference_mode: str | None
    fusion_mode: str | None
    feature_view: str
    calibration_data: Path | None
    calibration_coco_instances: Path | None
    calibration_selection: SegmentSelection | None
    truth_data: Path | None
    coco_instances: Path | None
    categories: tuple[str, ...]
    assume_annotations_complete: bool
    input_bbox_format: str
    boundary_tolerance_px: int | None
    connectivity: int
    counts_reference: str | None
    counts_reference_semantics: str | None
    device: str
    batch_size: int
    num_workers: int
    cpus: int
    out_dir: Path
    overwrite: bool
    resume: bool
    save_object_crops: str
    megaregion_distance_px: float
    save_masked_image: str
    save_overlay: str
    save_support: str
    output_bbox_format: str
    coco_representation: str
    coco_mask_format: str
    export_components: bool
    save_basis: Path | None
    condition: CalibrationCondition | None
    offline: bool
    checkpoint_sha256: str | None = None
    basis_sha256: str | None = None
    calibration_data_sha256: str | None = None
    calibration_coco_sha256: str | None = None
    truth_data_sha256: str | None = None
    coco_instances_sha256: str | None = None
    validation_selection: ValidationSelection | None = None
    rank_selection: RankSelection | None = None
    reference_data: Path | None = None
    foreground_source: str = "annotation"
    reference_coco_used: bool = False
    deterministic: bool = False


def _selection_preview(selection: Path, *, species: bool = False) -> tuple[list[str], dict[str, str]]:
    try:
        data = Path(selection).read_bytes()
    except OSError as exc:
        raise ExemplarInputError("invalid_path", f"cannot read selection CSV: {exc}") from exc
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ExemplarInputError("invalid_selection", f"selection CSV is not UTF-8: {exc}") from exc
    reader = csv.DictReader(io.StringIO(text))
    columns = list(reader.fieldnames or [])
    if "image" not in columns:
        raise ExemplarInputError("invalid_selection", "selection CSV needs an 'image' column")
    rows = [dict(row) for row in reader]
    if not rows:
        raise ExemplarInputError("invalid_selection", "selection CSV selects no images")
    keys: list[str] = []
    species_map: dict[str, str] = {}
    species_column = None
    if species:
        species_column = "species" if "species" in columns else ("label" if "label" in columns else None)
    for row in rows:
        reference = str(row.get("image") or "").strip()
        if not reference:
            raise ExemplarInputError("invalid_selection", "selection CSV has an empty image reference")
        if Path(reference).is_absolute():
            raise ExemplarInputError("invalid_selection", "selection image references must be relative")
        key = normalize_key(reference)
        keys.append(key)
        if species_column is not None:
            value = str(row.get(species_column) or "").strip()
            if value:
                species_map[key] = value
    if len(set(keys)) != len(keys):
        raise ExemplarInputError("invalid_selection", "selection CSV selects an image more than once")
    return keys, species_map


def _selection_keys_for_targets(request_fields: Mapping[str, Any]) -> list[str] | None:
    input_data = request_fields.get("input_data")
    if input_data is not None:
        keys, _species = _selection_preview(input_data)
        return keys
    spatial_input = request_fields.get("spatial_input")
    if spatial_input is not None:
        return None
    images_dir = request_fields.get("input_images_dir")
    if images_dir is None:
        return None
    root = Path(images_dir).expanduser().resolve()
    if not root.is_dir():
        raise ExemplarInputError("invalid_path", f"input_images_dir is not a directory: {images_dir}")
    return [relative_key(root, path) for path in iter_image_files(root)]


def _calibration_rows(
    request_fields: Mapping[str, Any], manifest: ReferenceManifest
) -> tuple[SegmentSelection, ValidationSelection, list[str], dict[str, str]]:
    selection = Path(request_fields["calibration_data"])
    coco = Path(request_fields["calibration_coco_instances"])
    image_root = request_fields.get("input_images_dir")
    published = None
    if image_root is None:
        spatial_input = request_fields.get("spatial_input")
        if spatial_input is None:
            raise ExemplarInputError(
                "missing_images", "calibration without --input-images-dir needs --spatial-input"
            )
        from ....spatial.storage import open_spatial_product

        reader = None
        try:
            reader = open_spatial_product(Path(spatial_input))
            published = {}
            for key in reader.image_keys:
                identity = reader.sample_identity(key)
                published[key] = {
                    "width": int(identity["width"]),
                    "height": int(identity["height"]),
                    "image_sha256": str(identity["image_sha256"]),
                }
        except Exception as exc:  # noqa: BLE001
            raise ExemplarInputError("invalid_path", f"cannot open spatial product: {exc}") from exc
        finally:
            if reader is not None:
                reader.close()
    try:
        loaded = load_supervision(
            selection,
            coco_instances=coco,
            image_root=None if image_root is None else Path(image_root),
            categories=(manifest.concept,),
            annotations_complete=bool(request_fields.get("assume_annotations_complete", False)),
            input_bbox_format=str(request_fields.get("input_bbox_format", "xywh")),
            published_images=published,
        )
    except SegmentInputError as exc:
        raise ExemplarInputError("invalid_calibration_truth", str(exc)) from exc
    concept_id = int(loaded.schema.source_ids[0])
    rows: list[SegmentRow] = []
    for row in loaded.rows:
        concept_annotations = [
            annotation
            for annotation in row.annotations
            if int(annotation.get("category_id", -1)) == concept_id
        ]
        if not concept_annotations:
            raise ExemplarInputError(
                "calibration_not_positive",
                f"calibration image {row.image_key!r} has no confirmed-positive {manifest.concept!r} truth",
            )
        truth = build_truth(row, loaded.schema)
        if not bool(((truth.labels == 1) & truth.eligible).any()):
            raise ExemplarInputError(
                "calibration_not_positive",
                f"calibration image {row.image_key!r} has no eligible confirmed-positive {manifest.concept!r} truth",
            )
        rows.append(row)
    image_ids = tuple(str(row.image_key) for row in rows)
    truth_ids = tuple(
        ",".join(sorted(
            str(annotation.get("id"))
            for annotation in row.annotations
            if int(annotation.get("category_id", -1)) == concept_id
        ))
        for row in rows
    )
    validation = ValidationSelection(
        image_ids=image_ids,
        truth_ids=truth_ids,
        eligible=tuple(True for _ in rows),
    )
    keys, species_map = _selection_preview(selection, species=True)
    return loaded, validation, keys, species_map


_REFERENCE_CSV_COLUMNS = frozenset(
    {
        "image", "id", "annotation_id", "species", "mask",
        "box_x", "box_y", "box_w", "box_h", "point_x", "point_y",
    }
)


def _alpha_support_available(path: Path) -> bool:
    from PIL import Image

    try:
        with Image.open(path) as image:
            if "A" not in image.getbands():
                return False
            alpha = np.asarray(image.convert("RGBA"), dtype=np.uint8)[:, :, 3]
    except Exception:  # noqa: BLE001 - unreadable was rejected during dimension check
        return False
    return bool((alpha > 0).any())


def _coco_reference_index(path: Path) -> Any:
    try:
        payload, snapshot = load_coco_source(Path(path))
        return index_coco("instances", payload, snapshot, input_bbox_format="xywh")
    except CocoSourceError as exc:
        message = exc.issues[0].message if getattr(exc, "issues", None) else str(exc)
        raise ExemplarInputError("invalid_reference_coco", message) from exc


def _normalized_annotation_id_value(value: Any) -> tuple[str, Any]:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ExemplarInputError("invalid_reference_data", "annotation_id must be text or an integer")
    text = str(value).strip()
    if not text:
        raise ExemplarInputError("invalid_reference_data", "annotation_id must not be empty")
    if text.isdigit() and str(int(text)) == text:
        return "int", int(text)
    return "str", text


def _coco_image_key_map(index: Any, image_root: Path) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for image_id, image in index.images_by_id.items():
        file_name = image.get("file_name")
        if not isinstance(file_name, str) or not file_name.strip():
            raise ExemplarInputError("invalid_reference_coco", "COCO image needs file_name")
        raw = Path(file_name)
        if raw.is_absolute() or ".." in raw.parts:
            raise ExemplarInputError(
                "invalid_reference_coco",
                f"COCO image file_name must stay relative: {file_name!r}",
            )
        key = normalize_key(file_name)
        if key in mapping:
            raise ExemplarInputError(
                "duplicate_coco_image",
                f"duplicate COCO images resolve to the same normalized key {key!r}",
            )
        mapping[key] = int(image_id)
    return mapping


def _validate_coco_reference_dimensions(
    index: Any,
    key_map: Mapping[str, int],
    *,
    image_key: str,
    width: int,
    height: int,
) -> None:
    normalized = normalize_key(image_key)
    image_id = key_map.get(normalized)
    if image_id is None:
        raise ExemplarInputError(
            "reference_coco_image_missing",
            f"reference image {image_key!r} is not present in the COCO source",
        )
    image = index.images_by_id.get(int(image_id))
    if not isinstance(image, Mapping):
        raise ExemplarInputError(
            "invalid_reference_coco",
            f"COCO image record for {image_key!r} is missing",
        )
    try:
        coco_width = int(image.get("width"))
        coco_height = int(image.get("height"))
    except (TypeError, ValueError):
        raise ExemplarInputError(
            "invalid_reference_coco",
            f"COCO image record for {image_key!r} has invalid dimensions",
        ) from None
    if (coco_width, coco_height) != (int(width), int(height)):
        raise ExemplarInputError(
            "conflicting_dimensions",
            f"conflicting dimensions: reference image {image_key!r} is {int(width)}x{int(height)} "
            f"but its COCO image record declares {coco_width}x{coco_height}",
        )


def _resolve_coco_annotation(
    index: Any,
    key_map: Mapping[str, int],
    *,
    concept: str,
    image_key: str,
    annotation_selector: str | None,
) -> dict[str, Any]:
    concept_categories = [
        int(category_id)
        for category_id, category in index.categories_by_id.items()
        if str(category.get("name", "")).strip() == concept
    ]
    if len(concept_categories) != 1:
        raise ExemplarInputError(
            "invalid_reference_coco",
            f"COCO categories must contain exactly one concept named {concept!r}",
        )
    concept_id = concept_categories[0]
    normalized_key = normalize_key(image_key)
    if normalized_key not in key_map:
        raise ExemplarInputError(
            "reference_coco_image_missing",
            f"reference image {image_key!r} is not present in the COCO source",
        )
    image_id = key_map[normalized_key]
    annotations = tuple(index.annotations_by_image.get(image_id, ()))
    if annotation_selector:
        wanted_kind, wanted = _normalized_annotation_id_value(annotation_selector)
        matches = []
        for annotation in annotations:
            annotation_id = annotation.get("id")
            try:
                kind, value = _normalized_annotation_id_value(annotation_id)
            except ExemplarInputError:
                continue
            if kind == wanted_kind and value == wanted:
                matches.append(annotation)
        if len(matches) == 1:
            selected = matches[0]
            if int(selected.get("category_id", -1)) != concept_id:
                raise ExemplarInputError(
                    "reference_coco_category_mismatch",
                    f"annotation {annotation_selector!r} on {image_key!r} does not have concept {concept!r}",
                )
            return selected
        if len(matches) > 1:
            raise ExemplarInputError(
                "reference_coco_annotation_ambiguous",
                f"annotation_id {annotation_selector!r} matches multiple annotations on {image_key!r}",
            )
        # Distinguish wrong image / wrong category / unknown ID for diagnostics.
        for other_image_id, other_annotations in index.annotations_by_image.items():
            for annotation in other_annotations:
                try:
                    kind, value = _normalized_annotation_id_value(annotation.get("id"))
                except ExemplarInputError:
                    continue
                if kind == wanted_kind and value == wanted:
                    raise ExemplarInputError(
                        "reference_coco_annotation_mismatch",
                        f"annotation {annotation_selector!r} is not on matched image {image_key!r} or concept {concept!r}",
                    )
        raise ExemplarInputError(
            "reference_coco_annotation_missing",
            f"annotation_id {annotation_selector!r} was not found on {image_key!r}",
        )
    concept_annotations = [
        annotation
        for annotation in annotations
        if int(annotation.get("category_id", -1)) == concept_id
    ]
    if not concept_annotations:
        raise ExemplarInputError(
            "reference_coco_annotation_missing",
            f"image {image_key!r} has no {concept!r} annotation in the COCO source",
        )
    if len(concept_annotations) > 1:
        raise ExemplarInputError(
            "reference_coco_annotation_ambiguous",
            f"image {image_key!r} has multiple {concept!r} annotations; provide annotation_id",
        )
    return concept_annotations[0]


def load_reference_data(
    path: Path,
    *,
    input_images_dir: Path | None,
    categories: tuple[str, ...],
    foreground_source: str,
    support_type: str | None,
    reference_mode: str,
    fusion_mode: str,
    coco_instances: Path | None,
) -> tuple[ReferenceManifest, bool]:
    """Parse a human reference CSV into the canonical frozen manifest identity."""
    csv_path = Path(path)
    _reject_symlinks(csv_path.absolute())
    if not csv_path.is_file():
        raise ExemplarInputError("invalid_path", f"reference_data does not exist or is not a file: {csv_path}")
    if input_images_dir is None:
        raise ExemplarInputError(
            "missing_images", "--reference-data needs --input-images-dir for reference images"
        )
    image_root = _require_dir(input_images_dir, "input_images_dir")
    assert image_root is not None
    if foreground_source not in FOREGROUND_SOURCE_CHOICES:
        raise ExemplarInputError(
            "invalid_parameter", f"foreground_source must be one of {FOREGROUND_SOURCE_CHOICES}"
        )
    if support_type not in (None, "") and support_type not in SUPPORT_TYPES:
        raise ExemplarInputError("invalid_parameter", f"support_type must be one of {SUPPORT_TYPES}")
    explicit_support_type = str(support_type) if support_type not in (None, "") else None
    if reference_mode not in REFERENCE_MODES:
        raise ExemplarInputError("invalid_parameter", f"reference_mode must be one of {REFERENCE_MODES}")
    if fusion_mode not in FUSION_MODES:
        raise ExemplarInputError("invalid_parameter", f"fusion_mode must be one of {FUSION_MODES}")
    try:
        raw_bytes = csv_path.read_bytes()
        raw_sha = hashlib.sha256(raw_bytes).hexdigest()
        text = raw_bytes.decode("utf-8-sig")
    except OSError as exc:
        raise ExemplarInputError("invalid_path", f"cannot read reference_data: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ExemplarInputError("invalid_reference_data", f"reference CSV is not UTF-8: {exc}") from exc
    reader = csv.DictReader(io.StringIO(text))
    headers = list(reader.fieldnames or [])
    if len(set(headers)) != len(headers):
        raise ExemplarInputError("invalid_reference_data", "reference CSV has duplicate column names")
    if "image" not in headers:
        raise ExemplarInputError("invalid_reference_data", "reference CSV needs an 'image' column")
    rows: list[dict[str, str]] = []
    for raw_row in reader:
        row: dict[str, str] = {}
        for column in headers:
            value = raw_row.get(column)
            row[column] = str(value).strip() if value is not None else ""
        if not row.get("image"):
            raise ExemplarInputError("invalid_reference_data", "reference CSV has an empty image reference")
        rows.append(row)
    if not rows:
        raise ExemplarInputError("invalid_reference_data", "reference CSV selects no references")

    def _family_values(row: Mapping[str, str], family: str) -> dict[str, str]:
        if family == "mask":
            return {"mask": row.get("mask", "")}
        if family == "box":
            return {name: row.get(name, "") for name in ("box_x", "box_y", "box_w", "box_h")}
        return {name: row.get(name, "") for name in ("point_x", "point_y")}

    family_present: dict[str, bool] = {}
    for family in ("mask", "box", "point"):
        present = False
        for row in rows:
            values = _family_values(row, family)
            nonempty = [bool(v) for v in values.values()]
            if any(nonempty):
                present = True
                if not all(nonempty):
                    raise ExemplarInputError(
                        "invalid_reference_data",
                        f"reference CSV row {row['image']!r} has partial {family} support columns",
                    )
        family_present[family] = present
    has_support_data = any(family_present.values())
    has_annotation_selector = any(bool(row.get("annotation_id")) for row in rows)

    coco_index = None
    coco_key_map: dict[str, int] | None = None
    reference_coco_used = False

    def _ensure_coco() -> tuple[Any, dict[str, int]]:
        nonlocal coco_index, coco_key_map
        if coco_instances is None:
            raise ExemplarInputError(
                "missing_reference_coco",
                "--coco-instances is required to resolve annotation supports with no inline support",
            )
        if coco_index is None:
            coco_index = _coco_reference_index(Path(coco_instances))
            coco_key_map = _coco_image_key_map(coco_index, image_root)
        assert coco_key_map is not None
        return coco_index, coco_key_map

    if categories:
        if len(categories) != 1:
            raise ExemplarInputError(
                "invalid_parameter",
                "--reference-data accepts exactly one --categories concept name",
            )
        concept = categories[0]
    else:
        if coco_instances is None:
            raise ExemplarInputError(
                "missing_categories",
                "--categories with exactly one concept name is required for --reference-data "
                "unless --coco-instances supplies a single category that can be inferred",
            )
        index, _ = _ensure_coco()
        category_names = sorted(
            {
                str(category.get("name", "")).strip()
                for category in index.categories_by_id.values()
                if str(category.get("name", "")).strip()
            }
        )
        if len(category_names) == 1:
            concept = category_names[0]
        elif len(category_names) > 1:
            raise ExemplarInputError(
                "ambiguous_categories",
                f"--categories is required when COCO has multiple categories: {', '.join(category_names)}",
            )
        else:
            raise ExemplarInputError(
                "missing_categories",
                "--categories with exactly one concept name is required; COCO source has no categories",
            )

    resolved_source = foreground_source
    if resolved_source == "auto":
        if explicit_support_type is not None or has_support_data or has_annotation_selector:
            resolved_source = "annotation"
        else:
            # Auto alpha requires every reference image to be a valid RGBA cutout.
            image_paths = [
                _manifest_relative_file(image_root, row["image"], "reference image")
                for row in rows
            ]
            if all(_alpha_support_available(path) for path in image_paths):
                resolved_source = "alpha"
            elif coco_instances is not None:
                # Plain RGB references can still be resolved from COCO annotations;
                # require every reference row to match a concept annotation before
                # selecting annotation mode (mask default, or box when no mask).
                index, key_map = _ensure_coco()
                for row in rows:
                    _resolve_coco_annotation(
                        index,
                        key_map,
                        concept=concept,
                        image_key=normalize_key(row["image"]),
                        annotation_selector=row.get("annotation_id") or None,
                    )
                resolved_source = "annotation"
            else:
                raise ExemplarInputError(
                    "invalid_reference_source",
                    "cannot auto-select foreground source without annotation data or RGBA alpha; "
                    "pass --foreground-source full-image for plain RGB images",
                )

    if resolved_source in ("alpha", "full-image"):
        if explicit_support_type is not None:
            raise ExemplarInputError(
                "invalid_parameter",
                "--support-type is only valid with --foreground-source annotation",
            )
        if has_support_data:
            raise ExemplarInputError(
                "invalid_reference_data",
                f"support columns must be empty for --foreground-source {resolved_source}",
            )
    if resolved_source == "annotation":
        if explicit_support_type is None:
            present_families = [family for family in ("mask", "box", "point") if family_present[family]]
            if not present_families:
                if coco_instances is not None:
                    index, key_map = _ensure_coco()
                    selected_annotations = [
                        _resolve_coco_annotation(
                            index,
                            key_map,
                            concept=concept,
                            image_key=normalize_key(row["image"]),
                            annotation_selector=row.get("annotation_id") or None,
                        )
                        for row in rows
                    ]
                    if all(bool(annotation.get("segmentation")) for annotation in selected_annotations):
                        explicit_support_type = "mask"
                    elif all(
                        isinstance(annotation.get("bbox"), (list, tuple))
                        and len(annotation.get("bbox")) == 4
                        for annotation in selected_annotations
                    ):
                        explicit_support_type = "box"
                    else:
                        raise ExemplarInputError(
                            "missing_support",
                            "COCO reference annotations provide neither segmentation nor bbox support",
                        )
                else:
                    raise ExemplarInputError(
                        "ambiguous_support",
                        "cannot infer --support-type from empty support columns; provide mask, box or point",
                    )
            elif len(present_families) > 1:
                raise ExemplarInputError(
                    "ambiguous_support",
                    "multiple support families are present; specify --support-type mask, box or point",
                )
            else:
                explicit_support_type = present_families[0]
        support_type = explicit_support_type

    references: list[ManifestReference] = []
    seen_image_keys: set[str] = set()
    seen_annotation_keys: set[str] = set()
    condition = CalibrationCondition(
        support_type=support_type if resolved_source == "annotation" else None,
        reference_mode=reference_mode,
        fusion_mode=fusion_mode,
        foreground_source=resolved_source,
    )
    for row in rows:
        raw_image = row["image"]
        image_path = _manifest_relative_file(image_root, raw_image, "reference image")
        image_data, image_snapshot = snapshot_bytes(image_path)
        width, height = _image_dimensions(image_data, f"reference image {raw_image!r}")
        normalized_image = normalize_key(raw_image)
        row_id = row.get("id", "")
        image_key = row_id if row_id else normalized_image
        if not image_key:
            raise ExemplarInputError("invalid_reference_data", "reference image key must not be empty")
        if image_key in seen_image_keys:
            raise ExemplarInputError(
                "invalid_reference_data", f"reference CSV repeats reference identity {image_key!r}"
            )
        seen_image_keys.add(image_key)
        species = row.get("species") or None
        raw_annotation_selector = row.get("annotation_id") or None
        annotation_value: Any = raw_annotation_selector
        mask_rel: str | None = None
        mask_path: Path | None = None
        mask_sha: str | None = None
        inline_mask: np.ndarray | None = None
        box_xyxy: tuple[float, float, float, float] | None = None
        point_xy: tuple[float, float] | None = None
        if resolved_source == "annotation":
            assert support_type in SUPPORT_TYPES
            inline_available = False
            if support_type == "mask":
                if row.get("mask"):
                    inline_available = True
                    mask_rel = row["mask"]
                    mask_path = _manifest_relative_file(csv_path.resolve().parent, mask_rel, "reference mask")
                    mask_data, _mask_snapshot = snapshot_bytes(mask_path)
                    mask_sha = hashlib.sha256(mask_data).hexdigest()
            elif support_type == "box":
                values = _family_values(row, "box")
                if any(values.values()):
                    inline_available = True
                    try:
                        numbers = [float(values[name]) for name in ("box_x", "box_y", "box_w", "box_h")]
                    except ValueError as exc:
                        raise ExemplarInputError(
                            "invalid_reference_data", f"invalid box value for {image_key!r}"
                        ) from exc
                    if not all(math.isfinite(value) for value in numbers):
                        raise ExemplarInputError(
                            "invalid_reference_data", f"box values must be finite for {image_key!r}"
                        )
                    x, y, box_w, box_h = numbers
                    box_xyxy = (x, y, x + box_w, y + box_h)
            else:
                values = _family_values(row, "point")
                if any(values.values()):
                    inline_available = True
                    try:
                        numbers = [float(values["point_x"]), float(values["point_y"])]
                    except ValueError as exc:
                        raise ExemplarInputError(
                            "invalid_reference_data", f"invalid point value for {image_key!r}"
                        ) from exc
                    if not all(math.isfinite(value) for value in numbers):
                        raise ExemplarInputError(
                            "invalid_reference_data", f"point values must be finite for {image_key!r}"
                        )
                    point_xy = (numbers[0], numbers[1])
            if not inline_available:
                if support_type == "point":
                    raise ExemplarInputError(
                        "missing_support",
                        f"reference {image_key!r} lacks inline point support (COCO keypoints are unsupported)",
                    )
                index, key_map = _ensure_coco()
                reference_coco_used = True
                try:
                    selected = _resolve_coco_annotation(
                        index,
                        key_map,
                        concept=concept,
                        image_key=normalized_image,
                        annotation_selector=raw_annotation_selector,
                    )
                except ExemplarInputError as exc:
                    raise ExemplarInputError(exc.code, str(exc)) from exc
                _validate_coco_reference_dimensions(
                    index,
                    key_map,
                    image_key=normalized_image,
                    width=width,
                    height=height,
                )
                annotation_value = selected.get("id")
                if support_type == "mask":
                    from ....data.masks import decode_instance_mask

                    try:
                        decoded = decode_instance_mask(selected, width, height)
                    except Exception as exc:  # noqa: BLE001
                        raise ExemplarInputError(
                            "invalid_reference_coco", f"cannot decode reference mask: {exc}"
                        ) from exc
                    inline_mask = np.asarray(decoded, dtype=np.uint8)
                    mask_sha = hashlib.sha256(
                        np.ascontiguousarray(inline_mask).tobytes()
                    ).hexdigest()
                else:
                    bbox = selected.get("bbox")
                    try:
                        values = [float(v) for v in bbox]
                    except Exception as exc:  # noqa: BLE001
                        raise ExemplarInputError(
                            "invalid_reference_coco", "COCO annotation bbox must have four numbers"
                        ) from exc
                    if len(values) != 4 or not all(math.isfinite(v) for v in values):
                        raise ExemplarInputError(
                            "invalid_reference_coco", "COCO annotation bbox must have four finite numbers"
                        )
                    x, y, box_w, box_h = values
                    box_xyxy = (x, y, x + box_w, y + box_h)
        if annotation_value is not None:
            annotation_key = _stable_id(annotation_value, "annotation_id")
            if annotation_key in seen_annotation_keys:
                raise ExemplarInputError(
                    "invalid_reference_data", f"reference CSV repeats annotation_id {annotation_key!r}"
                )
            seen_annotation_keys.add(annotation_key)
        references.append(
            ManifestReference(
                image_key=image_key,
                image=raw_image,
                image_path=image_path,
                image_sha256=image_snapshot.sha256,
                image_snapshot=image_snapshot,
                annotation_id=annotation_value,
                width=width,
                height=height,
                species=species,
                mask=mask_rel,
                mask_path=mask_path,
                mask_sha256=mask_sha,
                box_xyxy=box_xyxy,
                point_xy=point_xy,
                inline_mask=inline_mask,
            )
        )
    dataset_id = image_root.resolve().name or "exemplar"
    payload = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "concept": concept,
        "species_condition": "same-species",
        "selection": {"rule": "reference-data-order"},
        "references": [
            {
                "image_key": reference.image_key,
                "image": reference.image,
                **(
                    {"annotation_id": reference.annotation_key()}
                    if reference.annotation_key() is not None
                    else {}
                ),
                "width": reference.width,
                "height": reference.height,
                **({"species": reference.species} if reference.species is not None else {}),
                **({"mask": reference.mask} if reference.mask is not None else {}),
                **(
                    {"box_xyxy": list(reference.box_xyxy)}
                    if reference.box_xyxy is not None
                    else {}
                ),
                **(
                    {"point_xy": list(reference.point_xy)}
                    if reference.point_xy is not None
                    else {}
                ),
            }
            for reference in references
        ],
        "exclusions": [],
        "calibration_conditions": [condition.to_json()],
    }
    canonical_bytes = json.dumps(
        _canonical(payload), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    canonical_sha = hashlib.sha256(canonical_bytes).hexdigest()
    manifest = ReferenceManifest(
        path=csv_path.resolve(),
        sha256=raw_sha,
        schema_version=MANIFEST_SCHEMA_VERSION,
        dataset_id=dataset_id,
        concept=concept,
        species_condition="same-species",
        selection={"rule": "reference-data-order"},
        references=tuple(references),
        exclusions=(),
        calibration_conditions=(condition,),
        identity_digest="",
        source_kind="csv",
        canonical_sha256=canonical_sha,
    )
    identity_bytes = json.dumps(
        {
            "sha256": canonical_sha,
            "references": manifest.identity()["references"],
            "conditions": [condition.to_json()],
            "dataset_id": manifest.dataset_id,
            "concept": manifest.concept,
            "species_condition": manifest.species_condition,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    object.__setattr__(
        manifest, "identity_digest", hashlib.sha256(identity_bytes.encode()).hexdigest()
    )
    return manifest, reference_coco_used


def _reference_asset_paths(manifest: ReferenceManifest | None) -> list[Path]:
    paths: list[Path] = []
    if manifest is None:
        return paths
    paths.append(Path(manifest.path))
    for reference in manifest.references:
        if reference.image_path is not None:
            paths.append(Path(reference.image_path))
        if reference.mask_path is not None:
            paths.append(Path(reference.mask_path))
    return paths


def exemplar_protected_paths(request: ExemplarRequest) -> tuple[Path, ...]:
    """All CLI inputs plus resolved reference image/mask assets."""
    paths: list[Path] = []
    for name in (
        "input_data",
        "predictions",
        "checkpoint",
        "spatial_input",
        "input_images_dir",
        "basis_artifact",
        "reference_manifest",
        "reference_data",
        "calibration_data",
        "calibration_coco_instances",
        "truth_data",
        "coco_instances",
    ):
        value = getattr(request, name, None)
        if value is not None:
            paths.append(Path(value))
    paths.extend(_reference_asset_paths(request.manifest))
    return tuple(dict.fromkeys(paths))


def _validate_save_basis_destination(
    save_basis: Path | None,
    protected_paths: Sequence[Path],
    out_dir: Path,
) -> None:
    if save_basis is None:
        return
    save_resolved = Path(save_basis).resolve()
    for input_path in protected_paths:
        input_resolved = Path(input_path).resolve()
        if save_resolved == input_resolved:
            raise ExemplarInputError(
                "output_clears_input",
                f"--save-basis collides with input {input_path}",
            )
        if Path(input_path).is_dir() and input_resolved in save_resolved.parents:
            raise ExemplarInputError(
                "output_clears_input",
                f"--save-basis lies inside input directory {input_path}",
            )
    output_resolved = Path(out_dir).resolve()
    if save_resolved == output_resolved or output_resolved in save_resolved.parents:
        raise ExemplarInputError(
            "invalid_basis_output",
            "--save-basis must be outside the output product directory",
        )


def validate_exemplar_input_safety(request: ExemplarRequest) -> None:
    """Re-check destructive output protection against resolved reference assets."""
    if not isinstance(request, ExemplarRequest):
        raise ExemplarInputError("invalid_request", "input safety needs an ExemplarRequest")
    protected = exemplar_protected_paths(request)
    _validate_save_basis_destination(request.save_basis, protected, request.out_dir)
    try:
        check_output_dir(
            Path(request.out_dir),
            overwrite=bool(request.overwrite),
            allow_existing=bool(request.resume),
            protected_paths=protected,
        )
    except (ValueError, FileExistsError) as exc:
        raise ExemplarInputError("invalid_output", str(exc)) from exc


def resolve_exemplar_request(
    values: Mapping[str, Any], explicit_options: frozenset[str] = frozenset()
) -> ExemplarRequest:
    """Validate and resolve one exemplar request before any output write."""
    if not isinstance(values, Mapping):
        raise ExemplarInputError("invalid_request", "exemplar request must be a mapping")
    unknown = set(values) - _FIELDS
    if unknown:
        raise ExemplarInputError("unknown_option", f"unknown exemplar option(s): {sorted(unknown)}")
    explicit = frozenset(explicit_options or ())
    deterministic = values.get("deterministic", False)
    if not isinstance(deterministic, bool):
        raise ExemplarInputError("invalid_parameter", "deterministic must be a boolean")

    out_value = values.get("out_dir")
    if out_value is None or out_value == "":
        raise ExemplarInputError("missing_out_dir", "--out-dir is required")
    out_dir = Path(out_value)
    if out_dir.exists() and not out_dir.is_dir():
        raise ExemplarInputError("invalid_path", f"out_dir exists and is not a directory: {out_dir}")
    overwrite = bool(values.get("overwrite", False))
    resume = bool(values.get("resume", False))
    if resume and overwrite:
        raise ExemplarInputError("invalid_resume", "--resume is incompatible with --overwrite")

    predictions = _plain_path(values.get("predictions"), "predictions")
    if predictions is not None:
        _require_dir(predictions, "predictions")

    batch_size = _exact_int(32 if values.get("batch_size") is None else values.get("batch_size"), "batch_size", minimum=1)
    num_workers = _exact_int(4 if values.get("num_workers") is None else values.get("num_workers"), "num_workers", minimum=0)
    cpus = _exact_int(8 if values.get("cpus") is None else values.get("cpus"), "cpus", minimum=1)
    device = str(values.get("device") or "auto")
    if device not in DEVICES:
        raise ExemplarInputError("invalid_parameter", f"device must be one of {DEVICES}")
    input_bbox_format = str(values.get("input_bbox_format") or "xywh")
    if input_bbox_format not in BBOX_FORMATS:
        raise ExemplarInputError("invalid_parameter", f"input_bbox_format must be one of {BBOX_FORMATS}")
    coco_representation = str(values.get("coco_representation") or "both")
    if coco_representation not in COCO_REPRESENTATIONS:
        raise ExemplarInputError("invalid_parameter", f"coco_representation must be one of {COCO_REPRESENTATIONS}")
    coco_mask_format = str(values.get("coco_mask_format") or "rle")
    if coco_mask_format not in COCO_MASK_FORMATS:
        raise ExemplarInputError("invalid_parameter", f"coco_mask_format must be one of {COCO_MASK_FORMATS}")
    save_object_crops = str(values.get("save_object_crops") or "none")
    if save_object_crops not in SAVE_CROP_MODES:
        raise ExemplarInputError("invalid_parameter", f"save_object_crops must be one of {SAVE_CROP_MODES}")
    save_masked_image = str(values.get("save_masked_image") or "none")
    if save_masked_image not in SAVE_MASKED_MODES:
        raise ExemplarInputError("invalid_parameter", f"save_masked_image must be one of {SAVE_MASKED_MODES}")
    save_overlay = str(values.get("save_overlay") or "none")
    if save_overlay not in SAVE_OVERLAY_MODES:
        raise ExemplarInputError("invalid_parameter", f"save_overlay must be one of {SAVE_OVERLAY_MODES}")
    save_support = str(values.get("save_support") or "none")
    if save_support not in SAVE_SUPPORT_MODES:
        raise ExemplarInputError("invalid_parameter", f"save_support must be one of {SAVE_SUPPORT_MODES}")
    output_bbox_format = str(values.get("output_bbox_format") or "xywh")
    if output_bbox_format not in OUTPUT_BBOX_FORMATS:
        raise ExemplarInputError("invalid_parameter", f"output_bbox_format must be one of {OUTPUT_BBOX_FORMATS}")
    megaregion_raw = 5.0 if values.get("megaregion_distance_px") is None else values.get("megaregion_distance_px")
    if isinstance(megaregion_raw, bool) or not isinstance(megaregion_raw, (int, float)):
        raise ExemplarInputError("invalid_parameter", "megaregion_distance_px must be a finite nonnegative number")
    megaregion_distance_px = float(megaregion_raw)
    if not math.isfinite(megaregion_distance_px) or megaregion_distance_px < 0:
        raise ExemplarInputError("invalid_parameter", "megaregion_distance_px must be a finite nonnegative number")
    connectivity = _exact_int(8 if values.get("connectivity") is None else values.get("connectivity"), "connectivity")
    if connectivity not in (4, 8):
        raise ExemplarInputError("invalid_parameter", "connectivity must be 4 or 8")
    boundary_raw = values.get("boundary_tolerance_px")
    boundary_tolerance_px = None
    if boundary_raw is not None:
        boundary_tolerance_px = _exact_int(boundary_raw, "boundary_tolerance_px", minimum=1)
    categories = _names(values.get("categories"), "categories")
    assume_annotations_complete = bool(values.get("assume_annotations_complete", False))
    counts_reference = values.get("counts_reference")
    if counts_reference is not None and counts_reference != "":
        if not isinstance(counts_reference, str) or not counts_reference.strip():
            raise ExemplarInputError("invalid_parameter", "counts_reference must be a non-empty column name")
        counts_reference = counts_reference.strip()
    else:
        counts_reference = None
    counts_semantics_input = values.get("counts_reference_semantics")
    if counts_semantics_input not in (None, "", "candidate-components"):
        raise ExemplarInputError(
            "invalid_counts_semantics", "counts-reference semantics are fixed to candidate-components"
        )
    export_components = bool(values.get("export_components", False))
    if counts_reference is not None:
        counts_semantics = "candidate-components"
        if predictions is None:
            # Online inference auto-enables persisted component export. Offline
            # evaluation cannot mutate the loaded product; product validation
            # later requires existing declared components.
            export_components = True
    else:
        counts_semantics = None
        if counts_semantics_input not in (None, ""):
            raise ExemplarInputError(
                "orphan_counts_semantics", "counts-reference semantics requires --counts-reference"
            )

    # Shared regions option resolution.
    checkpoint = _plain_path(values.get("checkpoint"), "checkpoint")
    spatial_input = _plain_path(values.get("spatial_input"), "spatial_input")
    input_images_dir = _plain_path(values.get("input_images_dir"), "input_images_dir")
    input_data = _plain_path(values.get("input_data"), "input_data")
    truth_data = _plain_path(values.get("truth_data"), "truth_data")
    coco_instances = _plain_path(values.get("coco_instances"), "coco_instances")
    reference_manifest_path = _plain_path(values.get("reference_manifest"), "reference_manifest")
    reference_data_path = _plain_path(values.get("reference_data"), "reference_data")
    foreground_source = str(values.get("foreground_source") or "auto")
    if foreground_source not in FOREGROUND_SOURCE_CHOICES:
        raise ExemplarInputError(
            "invalid_parameter", f"foreground_source must be one of {FOREGROUND_SOURCE_CHOICES}"
        )
    calibration_data = _plain_path(values.get("calibration_data"), "calibration_data")
    calibration_coco = _plain_path(
        values.get("calibration_coco_instances"), "calibration_coco_instances"
    )
    feature_view = str(values.get("feature_view") or "raw")
    if feature_view not in FEATURE_VIEWS:
        raise ExemplarInputError("invalid_parameter", f"feature_view must be one of {FEATURE_VIEWS}")
    feature_branch = str(values.get("feature_branch") or "teacher")
    if feature_branch not in FEATURE_BRANCHES:
        raise ExemplarInputError("invalid_parameter", f"feature_branch must be one of {FEATURE_BRANCHES}")
    feature_norm = str(values.get("feature_norm") or "backbone")
    if feature_norm not in FEATURE_NORMS:
        raise ExemplarInputError("invalid_parameter", f"feature_norm must be one of {FEATURE_NORMS}")
    feature_fusion = str(values.get("feature_fusion") or "single-stage")
    if feature_fusion not in FEATURE_FUSIONS:
        raise ExemplarInputError(
            "unsupported", f"feature_fusion {feature_fusion!r} is unsupported; only single-stage is supported"
        )
    feature_layers = values.get("feature_layers")
    if feature_layers in (None, ""):
        feature_layers = None
    else:
        feature_layers = str(feature_layers)
    feature_layer_preset = values.get("feature_layer_preset")
    if feature_layer_preset in (None, ""):
        feature_layer_preset = None
    else:
        feature_layer_preset = str(feature_layer_preset)
    if feature_layers is not None and feature_layer_preset is not None:
        raise ExemplarInputError(
            "invalid_parameter", "feature_layers and feature_layer_preset are mutually exclusive"
        )
    if feature_layer_preset is not None and feature_layer_preset not in LAYER_PRESETS:
        raise ExemplarInputError("invalid_parameter", f"feature_layer_preset must be one of {LAYER_PRESETS}")
    source_count = 1
    if feature_layer_preset in ("last4", "distributed4"):
        source_count = 4
    elif feature_layers is not None:
        parts = [part.strip() for part in feature_layers.split(",") if part.strip()]
        if not parts:
            raise ExemplarInputError("invalid_parameter", "feature_layers must not be empty")
        source_count = len(parts)
    raw_aggregation = values.get("feature_aggregation")
    if raw_aggregation in (None, ""):
        feature_aggregation = "per-layer" if source_count == 1 else "concat"
    else:
        feature_aggregation = str(raw_aggregation)
        if feature_aggregation == "weighted-sum":
            raise ExemplarInputError(
                "unsupported", "feature_aggregation 'weighted-sum' is unsupported; never fit fusion weights"
            )
        if feature_aggregation not in FIXED_AGGREGATIONS:
            raise ExemplarInputError(
                "invalid_parameter", f"feature_aggregation must be one of {FIXED_AGGREGATIONS}"
            )
        if (source_count == 1 and feature_aggregation != "per-layer") or (
            source_count > 1 and feature_aggregation not in ("mean", "concat")
        ):
            raise ExemplarInputError(
                "invalid_parameter",
                f"single-stage aggregation {feature_aggregation!r} does not match {source_count} source(s)",
            )
    extract_raw = values.get("extract_size")
    if extract_raw in (None, "", "auto"):
        extract_size = "auto"
    else:
        if isinstance(extract_raw, bool):
            raise ExemplarInputError("invalid_parameter", "extract_size must be auto or a positive integer")
        text = str(extract_raw)
        try:
            value = int(text)
        except ValueError:
            raise ExemplarInputError("invalid_parameter", "extract_size must be auto or a positive integer") from None
        if value <= 0 or str(value) != text:
            raise ExemplarInputError("invalid_parameter", "extract_size must be auto or a positive integer")
        extract_size = text
    support_type = values.get("support_type")
    reference_mode = str(values.get("reference_mode") or "multi-shot")
    fusion_mode = str(values.get("fusion_mode") or "prototype")

    # Offline evaluation path.
    if predictions is not None:
        if deterministic:
            raise ExemplarInputError(
                "inactive_option",
                "deterministic is inactive for offline exemplar evaluation",
            )
        defaults = {
            "feature_branch": "teacher",
            "feature_norm": "backbone",
            "feature_fusion": "single-stage",
            "extract_size": "auto",
            "feature_view": "raw",
            "reference_mode": "multi-shot",
            "fusion_mode": "prototype",
            "foreground_source": "auto",
            "device": "auto",
            "batch_size": 32,
            "num_workers": 4,
            "cpus": 8,
            "connectivity": 8,
            "coco_representation": "both",
            "coco_mask_format": "rle",
            "save_object_crops": "none",
            "megaregion_distance_px": 5.0,
            "save_masked_image": "none",
            "save_overlay": "none",
            "save_support": "none",
            "output_bbox_format": "xywh",
            "resume": False,
            "export_components": False,
            "deterministic": False,
        }
        inactive = {
            "deterministic",
            "checkpoint",
            "spatial_input",
            "feature_branch",
            "feature_layers",
            "feature_layer_preset",
            "feature_norm",
            "feature_aggregation",
            "feature_fusion",
            "extract_size",
            "input_images_dir",
            "input_data",
            "basis_artifact",
            "reference_manifest",
            "support_type",
            "reference_mode",
            "fusion_mode",
            "feature_view",
            "calibration_data",
            "calibration_coco_instances",
            "device",
            "batch_size",
            "num_workers",
            "cpus",
            "resume",
            "save_object_crops",
            "megaregion_distance_px",
            "save_masked_image",
            "save_overlay",
            "save_support",
            "output_bbox_format",
            "coco_representation",
            "coco_mask_format",
            "export_components",
            "save_basis",
        }
        for name in sorted(inactive):
            if _explicit(name, values, explicit, defaults.get(name)):
                raise ExemplarInputError(
                    "inactive_option", f"{name} is inactive for offline exemplar evaluation"
                )
        if truth_data is None or coco_instances is None:
            raise ExemplarInputError(
                "missing_truth", "offline exemplar evaluation needs --truth-data and --coco-instances"
            )
        truth_data = _require_file(truth_data, "truth_data")
        coco_instances = _require_file(coco_instances, "coco_instances")
        if counts_reference is not None and truth_data is None:
            raise ExemplarInputError("missing_truth", "--counts-reference requires truth data")
        product_resolved = Path(predictions).expanduser().resolve()
        output_resolved = Path(out_dir).expanduser().resolve()
        if output_resolved == product_resolved or product_resolved in output_resolved.parents:
            raise ExemplarInputError(
                "output_clears_input",
                "evaluation output must be outside the input prediction product, including with --overwrite",
            )
        try:
            check_output_dir(Path(out_dir), overwrite=overwrite, allow_existing=False)
        except (ValueError, FileExistsError) as exc:
            raise ExemplarInputError("invalid_output", str(exc)) from exc
        return ExemplarRequest(
            input_data=None,
            predictions=predictions,
            checkpoint=None,
            spatial_input=None,
            feature_branch="teacher",
            feature_layers=None,
            feature_layer_preset=None,
            feature_norm="backbone",
            feature_aggregation="per-layer",
            feature_fusion="single-stage",
            extract_size="auto",
            input_images_dir=None,
            basis_artifact=None,
            reference_manifest=None,
            manifest=None,
            support_type=None,
            reference_mode=None,
            fusion_mode=None,
            feature_view="raw",
            calibration_data=None,
            calibration_coco_instances=None,
            calibration_selection=None,
            truth_data=truth_data,
            coco_instances=coco_instances,
            categories=categories,
            assume_annotations_complete=assume_annotations_complete,
            input_bbox_format=input_bbox_format,
            boundary_tolerance_px=boundary_tolerance_px,
            connectivity=connectivity,
            counts_reference=counts_reference,
            counts_reference_semantics=counts_semantics,
            device="auto",
            batch_size=batch_size,
            num_workers=num_workers,
            cpus=cpus,
            out_dir=out_dir,
            overwrite=overwrite,
            resume=False,
            save_object_crops="none",
            megaregion_distance_px=5.0,
            save_masked_image="none",
            save_overlay="none",
            save_support="none",
            output_bbox_format="xywh",
            coco_representation="both",
            coco_mask_format="rle",
            export_components=False,
            save_basis=None,
            condition=None,
            offline=True,
            deterministic=False,
            truth_data_sha256=_sha256_file(truth_data),
            coco_instances_sha256=_sha256_file(coco_instances),
        )

    # Inference request.
    checkpoint = _require_file(checkpoint, "checkpoint")
    spatial_input = _require_dir(spatial_input, "spatial_input")
    input_images_dir = _require_dir(input_images_dir, "input_images_dir")
    input_data = _require_file(input_data, "input_data")
    truth_data = _require_file(truth_data, "truth_data")
    coco_instances = _require_file(coco_instances, "coco_instances")
    calibration_data = _require_file(calibration_data, "calibration_data")
    calibration_coco = _require_file(calibration_coco, "calibration_coco_instances")
    if coco_instances is None and truth_data is not None:
        raise ExemplarInputError(
            "missing_coco", "paired evaluation needs --truth-data and --coco-instances"
        )
    if truth_data is None:
        if (categories and reference_data_path is None) or assume_annotations_complete or boundary_tolerance_px is not None:
            raise ExemplarInputError(
                "inactive_truth", "evaluation options require paired --truth-data and --coco-instances"
            )
    if (calibration_data is None) != (calibration_coco is None):
        raise ExemplarInputError(
            "partial_calibration", "--calibration-data and --calibration-coco-instances must be paired"
        )
    if feature_view == "raw" and (calibration_data is not None or calibration_coco is not None):
        raise ExemplarInputError(
            "inactive_calibration", "calibration inputs are only valid for the debiased feature view"
        )
    if (checkpoint is None) == (spatial_input is None):
        raise ExemplarInputError(
            "ambiguous_source", "pass exactly one of --checkpoint or --spatial-input"
        )
    if checkpoint is not None and input_images_dir is None:
        raise ExemplarInputError("missing_images", "checkpoint runs need --input-images-dir")
    if spatial_input is not None and input_images_dir is None and (
        save_object_crops != "none" or save_overlay != "none" or save_masked_image == "black"
    ):
        raise ExemplarInputError(
            "export_needs_images",
            "RGB exports need --input-images-dir with --spatial-input; a cache stores no pixels",
        )
    if support_type in (None, ""):
        support_type = None
    elif not isinstance(support_type, str) or support_type not in SUPPORT_TYPES:
        raise ExemplarInputError("invalid_parameter", f"support_type must be one of {SUPPORT_TYPES}")
    if reference_mode not in REFERENCE_MODES:
        raise ExemplarInputError("invalid_parameter", f"reference_mode must be one of {REFERENCE_MODES}")
    if fusion_mode not in FUSION_MODES:
        raise ExemplarInputError("invalid_parameter", f"fusion_mode must be one of {FUSION_MODES}")

    basis_artifact = None
    save_basis = None
    if values.get("basis_artifact") not in (None, ""):
        basis_artifact = _safe_cli_path(values.get("basis_artifact"), "basis_artifact", must_exist=True, kind="file")
    if values.get("save_basis") not in (None, ""):
        save_basis = _safe_cli_path(values.get("save_basis"), "save_basis", must_exist=False, kind="file")
    if feature_view == "raw" and (basis_artifact is not None or save_basis is not None):
        raise ExemplarInputError(
            "inactive_basis", "--basis-artifact and --save-basis are only valid with --feature-view debiased"
        )
    if basis_artifact is not None:
        if spatial_input is None or feature_view != "debiased":
            raise ExemplarInputError(
                "invalid_basis_source", "--basis-artifact is accepted only for spatial-input debiased inference"
            )
    if save_basis is not None:
        if checkpoint is None or feature_view != "debiased":
            raise ExemplarInputError(
                "invalid_basis_output", "--save-basis is accepted only for checkpoint debiased inference"
            )
    if spatial_input is not None and feature_view == "debiased" and basis_artifact is None:
        raise ExemplarInputError(
            "missing_basis_artifact",
            "spatial-input debiased inference requires an explicitly compatible --basis-artifact",
        )

    protected_paths: list[Path] = []
    for item in (
        checkpoint,
        spatial_input,
        input_images_dir,
        input_data,
        calibration_data,
        calibration_coco,
        truth_data,
        coco_instances,
        basis_artifact,
        reference_manifest_path,
        reference_data_path,
        predictions,
    ):
        if item is not None:
            protected_paths.append(Path(item))
    if basis_artifact is not None and save_basis is not None:
        if Path(basis_artifact).resolve() == Path(save_basis).resolve():
            raise ExemplarInputError("basis_alias", "--basis-artifact and --save-basis must differ")
    if save_basis is not None:
        save_resolved = Path(save_basis).resolve()
        for input_path in protected_paths:
            input_resolved = Path(input_path).resolve()
            if save_resolved == input_resolved:
                raise ExemplarInputError("output_clears_input", f"--save-basis collides with input {input_path}")
            if Path(input_path).is_dir() and input_resolved in save_resolved.parents:
                raise ExemplarInputError("output_clears_input", f"--save-basis lies inside input directory {input_path}")
        output_resolved = Path(out_dir).resolve()
        if save_resolved == output_resolved or output_resolved in save_resolved.parents:
            raise ExemplarInputError(
                "invalid_basis_output",
                "--save-basis must be outside the output product directory",
            )
    try:
        check_output_dir(
            Path(out_dir),
            overwrite=overwrite,
            allow_existing=resume,
            protected_paths=tuple(protected_paths),
        )
    except (ValueError, FileExistsError) as exc:
        raise ExemplarInputError("invalid_output", str(exc)) from exc

    if reference_manifest_path is not None and reference_data_path is not None:
        raise ExemplarInputError(
            "ambiguous_reference_source", "pass only one of --reference-manifest or --reference-data"
        )
    if reference_manifest_path is None and reference_data_path is None:
        raise ExemplarInputError(
            "missing_reference_manifest", "one of --reference-manifest or --reference-data is required"
        )
    reference_coco_used = False
    if reference_manifest_path is not None:
        manifest = load_reference_manifest(Path(reference_manifest_path))
        if foreground_source == "annotation" and support_type is None:
            raise ExemplarInputError("invalid_parameter", "support_type is required for annotation foreground source")
        if foreground_source in ("alpha", "full-image") and support_type is not None:
            raise ExemplarInputError(
                "invalid_parameter",
                "--support-type is only valid with --foreground-source annotation",
            )
        candidates = []
        for candidate in manifest.calibration_conditions:
            if candidate.reference_mode != reference_mode or candidate.fusion_mode != fusion_mode:
                continue
            if foreground_source != "auto" and candidate.foreground_source != foreground_source:
                continue
            if support_type is not None and (
                candidate.foreground_source != "annotation" or candidate.support_type != support_type
            ):
                continue
            candidates.append(candidate)
        if not candidates:
            raise ExemplarInputError(
                "undeclared_condition",
                "requested foreground/support/reference/fusion condition is not declared in manifest calibration_conditions",
            )
        if len(candidates) > 1:
            raise ExemplarInputError(
                "ambiguous_condition",
                "multiple manifest calibration conditions match; specify --foreground-source and/or --support-type",
            )
        condition = candidates[0]
        support_type = condition.support_type
        foreground_source_resolved = condition.foreground_source
        if condition.foreground_source == "annotation":
            for reference in manifest.references:
                if not reference.support_present(str(condition.support_type)):
                    raise ExemplarInputError(
                        "missing_support",
                        f"reference {reference.image_key!r} lacks the requested {condition.support_type!r} support",
                    )
    else:
        manifest, reference_coco_used = load_reference_data(
            Path(reference_data_path),
            input_images_dir=input_images_dir,
            categories=categories,
            foreground_source=foreground_source,
            support_type=support_type,
            reference_mode=reference_mode,
            fusion_mode=fusion_mode,
            coco_instances=coco_instances,
        )
        condition = manifest.calibration_conditions[0]
        support_type = condition.support_type
        foreground_source_resolved = condition.foreground_source
        if not categories:
            categories = (manifest.concept,)
    if truth_data is None and coco_instances is not None and not reference_coco_used:
        raise ExemplarInputError("missing_truth", "paired evaluation needs --truth-data and --coco-instances")
    protected_paths.extend(_reference_asset_paths(manifest))
    _validate_save_basis_destination(save_basis, protected_paths, Path(out_dir))
    try:
        check_output_dir(
            Path(out_dir),
            overwrite=overwrite,
            allow_existing=resume,
            protected_paths=tuple(protected_paths),
        )
    except (ValueError, FileExistsError) as exc:
        raise ExemplarInputError("invalid_output", str(exc)) from exc

    calibration_selection = None
    validation_selection = None
    calibration_keys: list[str] = []
    calibration_species: dict[str, str] = {}
    if calibration_data is not None:
        calibration_selection, validation_selection, calibration_keys, calibration_species = _calibration_rows(
            {
                "calibration_data": calibration_data,
                "calibration_coco_instances": calibration_coco,
                "input_images_dir": input_images_dir,
                "spatial_input": spatial_input,
                "assume_annotations_complete": assume_annotations_complete,
                "input_bbox_format": input_bbox_format,
            },
            manifest,
        )

    reference_keys = {reference.image_key for reference in manifest.references}
    reference_key_norm = {normalize_key(reference.image_key) for reference in manifest.references}
    if manifest.source_kind == "csv":
        reference_keys.update(reference.image for reference in manifest.references)
        reference_key_norm.update(normalize_key(reference.image) for reference in manifest.references)
    target_keys_preview = _selection_keys_for_targets(
        {"input_data": input_data, "spatial_input": spatial_input, "input_images_dir": input_images_dir}
    )
    if target_keys_preview is not None:
        normalized_targets = {normalize_key(key) for key in target_keys_preview}
        overlap = sorted(reference_key_norm & normalized_targets)
        if not overlap:
            overlap = sorted(
                set(target_keys_preview) & reference_keys
            )
        if overlap:
            raise ExemplarInputError(
                "reference_target_overlap",
                f"reference image(s) appear in the target selection: {overlap}",
            )
    if calibration_data is not None:
        normalized_calibration = {normalize_key(key) for key in calibration_keys}
        ref_overlap = sorted(normalized_calibration & reference_key_norm)
        if not ref_overlap:
            ref_overlap = sorted({
                key for key in normalized_calibration
                if normalize_key(key) in reference_keys
            })
        if ref_overlap:
            raise ExemplarInputError(
                "reference_calibration_overlap",
                f"calibration image(s) overlap reference images: {ref_overlap}",
            )
        if target_keys_preview is not None:
            target_norm = {normalize_key(key) for key in target_keys_preview}
            target_overlap = sorted(normalized_calibration & target_norm)
            if target_overlap:
                raise ExemplarInputError(
                    "calibration_target_overlap",
                    f"calibration image(s) overlap targets: {target_overlap}",
                )
        if manifest.species_condition == "held-out-species":
            reference_species = {reference.species for reference in manifest.references if reference.species}
            bad_species = sorted(
                {
                    calibration_species.get(key)
                    for key in normalized_calibration
                    if calibration_species.get(key) is not None and calibration_species.get(key) not in reference_species
                }
                - {None}
            )
            if bad_species:
                raise ExemplarInputError(
                    "held_out_species_in_calibration",
                    f"calibration images include held-out species: {bad_species}",
                )
    if target_keys_preview is not None and manifest.species_condition in ("held-out-species", "same-species"):
        target_species_map: dict[str, str] = {}
        if input_data is not None:
            _keys, target_species_map = _selection_preview(input_data, species=True)
        if target_species_map:
            reference_species = {reference.species for reference in manifest.references if reference.species}
            if manifest.species_condition == "held-out-species":
                bad = sorted({value for value in target_species_map.values() if value in reference_species})
                if bad:
                    raise ExemplarInputError(
                        "held_out_species_overlap",
                        f"held-out-species targets share a species with references: {bad}",
                    )
            elif reference_species:
                bad = sorted({value for value in target_species_map.values() if value not in reference_species})
                if bad:
                    raise ExemplarInputError(
                        "same_species_mismatch",
                        f"same-species targets have other species: {bad}",
                    )

    if counts_reference is not None and truth_data is None:
        raise ExemplarInputError("missing_truth", "--counts-reference requires paired truth data")

    if deterministic and (checkpoint is None or spatial_input is not None):
        raise ExemplarInputError(
            "deterministic_needs_checkpoint",
            "--deterministic requires an online --checkpoint source; cached spatial input is read-only",
        )
    aggregations_for_request = feature_aggregation if feature_aggregation in FIXED_AGGREGATIONS else None
    return ExemplarRequest(
        input_data=input_data,
        predictions=None,
        checkpoint=checkpoint,
        spatial_input=spatial_input,
        feature_branch=feature_branch,
        feature_layers=feature_layers,
        feature_layer_preset=feature_layer_preset,
        feature_norm=feature_norm,
        feature_aggregation=aggregations_for_request,
        feature_fusion=feature_fusion,
        extract_size=extract_size,
        input_images_dir=input_images_dir,
        basis_artifact=basis_artifact,
        reference_manifest=manifest.path,
        manifest=manifest,
        support_type=support_type,
        reference_mode=reference_mode,
        fusion_mode=fusion_mode,
        feature_view=feature_view,
        calibration_data=calibration_data,
        calibration_coco_instances=calibration_coco,
        calibration_selection=calibration_selection,
        truth_data=truth_data,
        coco_instances=coco_instances,
        categories=categories,
        assume_annotations_complete=assume_annotations_complete,
        input_bbox_format=input_bbox_format,
        boundary_tolerance_px=boundary_tolerance_px,
        connectivity=connectivity,
        counts_reference=counts_reference,
        counts_reference_semantics=counts_semantics,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        cpus=cpus,
        out_dir=out_dir,
        overwrite=overwrite,
        resume=resume,
        save_object_crops=save_object_crops,
        megaregion_distance_px=megaregion_distance_px,
        save_masked_image=save_masked_image,
        save_overlay=save_overlay,
        save_support=save_support,
        output_bbox_format=output_bbox_format,
        coco_representation=coco_representation,
        coco_mask_format=coco_mask_format,
        export_components=export_components,
        save_basis=save_basis,
        condition=condition,
        offline=False,
        deterministic=deterministic,
        checkpoint_sha256=_sha256_file(checkpoint) if checkpoint is not None else None,
        basis_sha256=_sha256_file(basis_artifact) if basis_artifact is not None else None,
        calibration_data_sha256=_sha256_file(calibration_data) if calibration_data is not None else None,
        calibration_coco_sha256=_sha256_file(calibration_coco) if calibration_coco is not None else None,
        truth_data_sha256=_sha256_file(truth_data) if truth_data is not None else None,
        coco_instances_sha256=_sha256_file(coco_instances) if coco_instances is not None else None,
        validation_selection=validation_selection,
        reference_data=reference_data_path,
        foreground_source=foreground_source_resolved,
        reference_coco_used=reference_coco_used,
    )


def iter_reference_prompts(
    request: ExemplarRequest,
) -> tuple[tuple[ManifestReference, ...], ...]:
    """Ordered prompts for the requested reference mode."""
    if request.manifest is None or request.reference_mode is None:
        raise ExemplarInputError("invalid_request", "inference request has no reference manifest")
    references = tuple(request.manifest.references)
    if request.reference_mode == "multi-shot":
        return (references,)
    return tuple((reference,) for reference in references)


def _normalized_options(request: ExemplarRequest) -> dict[str, Any]:
    paths = {
        name: None if getattr(request, name) is None else str(getattr(request, name))
        for name in (
            "input_data",
            "checkpoint",
            "spatial_input",
            "input_images_dir",
            "basis_artifact",
            "reference_manifest",
            "calibration_data",
            "calibration_coco_instances",
            "truth_data",
            "coco_instances",
            "save_basis",
        )
    }
    if getattr(request, "reference_data", None) is not None:
        paths["reference_data"] = str(request.reference_data)
    identities = {
        "checkpoint_sha256": request.checkpoint_sha256,
        "basis_sha256": request.basis_sha256,
        "manifest_sha256": None if request.manifest is None else request.manifest.sha256,
        "manifest_identity": None if request.manifest is None else request.manifest.identity_digest,
        "calibration_data_sha256": request.calibration_data_sha256,
        "calibration_coco_sha256": request.calibration_coco_sha256,
        "calibration_selection_digest": (
            None
            if request.calibration_selection is None
            else request.calibration_selection.identity.get("digest")
        ),
        "truth_data_sha256": request.truth_data_sha256,
        "coco_instances_sha256": request.coco_instances_sha256,
    }
    if request.manifest is not None and request.manifest.source_kind == "csv":
        identities["reference_source_kind"] = "csv"
        identities["reference_canonical_sha256"] = request.manifest.canonical_sha256
    return _canonical(
        {
            "offline": bool(request.offline),
            "paths": paths,
            "feature": {
                "branch": request.feature_branch,
                "layers": request.feature_layers,
                "layer_preset": request.feature_layer_preset,
                "norm": request.feature_norm,
                "aggregation": request.feature_aggregation,
                "fusion": request.feature_fusion,
                "extract_size": request.extract_size,
                "view": request.feature_view,
            },
            "identities": identities,
            "reference_condition": (
                None if request.condition is None else request.condition.to_json()
            ),
            "manifest_conditions": (
                []
                if request.manifest is None
                else [item.to_json() for item in request.manifest.calibration_conditions]
            ),
            "output": {
                "export_components": bool(request.export_components),
                "connectivity": int(request.connectivity),
                "coco_representation": request.coco_representation,
                "coco_mask_format": request.coco_mask_format,
                "save_object_crops": request.save_object_crops,
                "megaregion_distance_px": float(request.megaregion_distance_px),
                "save_masked_image": request.save_masked_image,
                "save_overlay": request.save_overlay,
                "save_support": request.save_support,
                "output_bbox_format": request.output_bbox_format,
            },
            "evaluation": {
                "categories": list(request.categories),
                "assume_annotations_complete": bool(request.assume_annotations_complete),
                "input_bbox_format": request.input_bbox_format,
                "boundary_tolerance_px": request.boundary_tolerance_px,
                "counts_reference": request.counts_reference,
                "counts_reference_semantics": request.counts_reference_semantics,
            },
        }
    )


def build_exemplar_binding(
    request: ExemplarRequest,
    requested_keys: Sequence[str],
    *,
    implementation_identity: Any,
) -> dict[str, Any]:
    """Pure canonical request binding for shared BatchJournal recovery."""
    if not isinstance(request, ExemplarRequest):
        raise ExemplarInputError("invalid_request", "binding needs an ExemplarRequest")
    if isinstance(requested_keys, (str, bytes)) or not isinstance(requested_keys, Sequence):
        raise ExemplarInputError("invalid_request", "requested_keys must be a sequence")
    keys: list[str] = []
    for key in requested_keys:
        if not isinstance(key, str) or not key:
            raise ExemplarInputError("invalid_request", "requested keys must be non-empty strings")
        keys.append(key)
    if len(set(keys)) != len(keys):
        raise ExemplarInputError("invalid_request", "requested_keys repeats a key")
    references: list[str] = []
    if request.manifest is not None:
        references = [reference.image_key for reference in request.manifest.references]
    calibration: list[str] = []
    if request.calibration_selection is not None:
        calibration = [row.image_key for row in request.calibration_selection.rows]
    if len(set(keys)) != len(keys):
        raise ExemplarInputError("invalid_request", "target keys repeat")
    overlap = (set(keys) & set(references)) | (set(keys) & set(calibration)) | (set(references) & set(calibration))
    if overlap:
        raise ExemplarInputError("role_overlap", f"source identities overlap roles: {sorted(overlap)}")
    source_roles = {
        "targets": keys,
        "references": references,
        "calibration": calibration,
    }
    all_ids = sorted(set(keys) | set(references) | set(calibration))
    options = _normalized_options(request)
    if request.rank_selection is not None:
        options["rank_selection"] = request.rank_selection.to_json()
    binding = {
        "operation": "exemplar",
        "requested_keys": keys,
        "ids": all_ids,
        "source_roles": source_roles,
        "options": options,
        "implementation_identity": _canonical(implementation_identity),
    }
    return _canonical(binding)
