"""Preflight, input inventory and object identity for ``downstream measure``.

Nothing here mutates the output directory: the caller runs this first, then the
runtime rechecks protection and snapshot identity before any destructive step.
Optional dependencies (scikit-image, pycocotools) are imported only here and in
numerical calls, so importing the package stays cheap.
"""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, UnidentifiedImageError

from otuformer.data.masks import MaskDecodeError, decode_instance_mask
from otuformer.data.paths import is_within, iter_image_files, relative_key
from otuformer.data.provenance import (
    canonical_digest,
    canonical_json_bytes,
    read_verified_bytes,
    snapshot_bytes,
)
from otuformer.data.reader import read_dataset
from otuformer.data.records import (
    DataBundle,
    FileSnapshot,
    ImageRecord,
    ValidationIssue,
)

from .records import (
    MASK_KINDS,
    SECTION_FILTERS,
    ImageJob,
    MeasureOptions,
    ObjectRef,
    PreparedRun,
)

MEASURE_EXTRA = "scikit-image"
MEASURE_HINT = "install it with `pip install 'otuformer[measure]'`"
ANNOTATIONS_HINT = "install it with `pip install 'otuformer[measure,annotations]'`"

COCO_SOURCE_ID = "instances"
MASK_SOURCE_ID = "mask"
VIEW_FIELD = "view"
VIEW_SOURCES = ("none", "source", "invalid", "conflict")
SCALE_SOURCES = ("none", "batch", "file")

AXES_COLUMNS = ("object_key", "image_key", "geometry_sha256", "override_angle_deg")
CALIBRATION_COLUMNS = ("image_key", "pixel_size_um")


class MeasureInputError(ValueError):
    """A global input problem: report as an input error before measuring."""

    def __init__(
        self, code: str, message: str, *, issues: Iterable[ValidationIssue] = ()
    ) -> None:
        super().__init__(message)
        self.code = code
        self.issues = tuple(issues)


# --- preflight -------------------------------------------------------------


def _validate_options(options: MeasureOptions, explicit: frozenset[str]) -> None:
    coco = options.coco_instances is not None
    masks = options.mask_dir is not None
    if coco == masks:
        raise MeasureInputError(
            "invalid_input_mode",
            "exactly one of --coco-instances and --mask-dir is required",
        )
    if coco and options.input_images_dir is None:
        raise MeasureInputError(
            "missing_image_root", "--input-images-dir is required with --coco-instances"
        )
    if masks and options.input_images_dir is not None:
        raise MeasureInputError(
            "inactive_image_root",
            "--input-images-dir is unavailable with --mask-dir; "
            "mask visualisation draws on the mask itself",
        )
    if masks and options.categories:
        raise MeasureInputError(
            "inactive_categories", "--categories is only available with --coco-instances"
        )
    if coco and "mask_kind" in explicit:
        raise MeasureInputError(
            "inactive_mask_kind", "--mask-kind is only available with --mask-dir"
        )
    if options.mask_kind not in MASK_KINDS:
        raise MeasureInputError(
            "invalid_mask_kind",
            f"--mask-kind must be one of {', '.join(MASK_KINDS)}",
        )
    if options.section_filter not in SECTION_FILTERS:
        raise MeasureInputError(
            "invalid_section_filter",
            f"--section-filter must be one of {', '.join(SECTION_FILTERS)}",
        )
    if options.section_filter == "none":
        inactive = sorted(
            name
            for name in (
                "filter_window_fraction",
                "filter_mad_multiplier",
                "filter_max_excursion_fraction",
            )
            if name in explicit
        )
        if inactive:
            raise MeasureInputError(
                "inactive_filter_option",
                f"--section-filter none makes {', '.join('--' + n.replace('_', '-') for n in inactive)} "
                "inactive; drop the option or enable continuity filtering",
            )
    _require_finite_positive(options.section_step_px, "--section-step-px")
    if options.section_interval_policy not in {"longest", "outer-span"}:
        raise MeasureInputError(
            "invalid_section_interval_policy",
            "--section-interval-policy must be one of: longest, outer-span",
        )
    if options.section_cross_axis_policy not in {"none", "diagnose", "either", "both"}:
        raise MeasureInputError("invalid_cross_axis_policy", "--section-cross-axis-policy must be none, diagnose, either or both")
    if options.section_interval_policy == "outer-span" and options.section_cross_axis_policy in {"either", "both"}:
        raise MeasureInputError("incompatible_cross_axis_policy", "either/both require --section-interval-policy longest")
    for name in ("filter_low_valley_ratio", "filter_high_valley_ratio"):
        value = getattr(options, name)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 < value < 1):
            raise MeasureInputError("invalid_valley_ratio", f"--{name.replace('_', '-')} must be finite in (0, 1)")
    _require_finite_positive(options.filter_mad_multiplier, "--filter-mad-multiplier")
    _require_fraction(options.filter_window_fraction, "--filter-window-fraction")
    _require_fraction(
        options.filter_max_excursion_fraction, "--filter-max-excursion-fraction"
    )
    if options.pixel_size_um is not None:
        _require_finite_positive(options.pixel_size_um, "--pixel-size-um")
    if options.skeleton_prune_length_px is not None:
        _require_finite_positive(
            options.skeleton_prune_length_px, "--skeleton-prune-length-px"
        )
    if not isinstance(options.cpus, int) or isinstance(options.cpus, bool):
        raise MeasureInputError("invalid_cpus", "--cpus must be a positive integer")
    if options.cpus < 1:
        raise MeasureInputError("invalid_cpus", "--cpus must be a positive integer")
    if not str(options.out_dir) or options.out_dir == Path():
        raise MeasureInputError("missing_out_dir", "--out-dir is required")


def _require_finite_positive(value: Any, option: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise MeasureInputError("invalid_option", f"{option} must be a finite number")
    if not np.isfinite(value) or value <= 0:
        raise MeasureInputError(
            "invalid_option", f"{option} must be a finite positive number"
        )


def _require_fraction(value: Any, option: str) -> None:
    _require_finite_positive(value, option)
    if value > 1:
        raise MeasureInputError(
            "invalid_option", f"{option} must be in (0, 1], got {value}"
        )


def _require_dependencies(options: MeasureOptions) -> None:
    """Fail with the extra name that provides the missing package."""
    try:  # pragma: no cover - exercised with an import blocker
        import skimage  # noqa: F401
    except ImportError as exc:
        raise MeasureInputError(
            "missing_measure_dependency",
            f"mask measurement needs scikit-image {MEASURE_HINT}",
        ) from exc
    try:  # pragma: no cover - exercised with an import blocker
        import threadpoolctl  # noqa: F401
    except ImportError as exc:
        raise MeasureInputError(
            "missing_measure_dependency",
            f"mask measurement needs threadpoolctl {MEASURE_HINT}",
        ) from exc
    if options.coco_instances is not None:
        try:  # pragma: no cover - exercised with an import blocker
            import pycocotools  # noqa: F401
        except ImportError as exc:
            raise MeasureInputError(
                "missing_annotations_dependency",
                f"COCO instances need pycocotools: {ANNOTATIONS_HINT}",
            ) from exc


def dependency_versions() -> dict[str, Any]:
    """Recorded library versions; absent optional packages stay explicit."""
    from importlib.metadata import PackageNotFoundError, version

    names = {
        "python": None,
        "numpy": "numpy",
        "scipy": "scipy",
        "scikit-image": "scikit-image",
        "pycocotools": "pycocotools",
        "threadpoolctl": "threadpoolctl",
        "pillow": "pillow",
        "matplotlib": "matplotlib",
        "pandas": "pandas",
    }
    found: dict[str, Any] = {}
    import sys

    found["python"] = sys.version.split()[0]
    for key, package in names.items():
        if package is None:
            continue
        try:
            found[key] = version(package)
        except PackageNotFoundError:
            found[key] = None
    return found


def _input_roots(options: MeasureOptions) -> tuple[Path, ...]:
    values = [
        options.input_images_dir,
        options.coco_instances,
        options.mask_dir,
        options.axes_file,
        options.calibration_file,
    ]
    return tuple(Path(value) for value in values if value is not None)


def validate_output_separation(
    out_dir: Path, *, input_roots: tuple[Path, ...]
) -> None:
    """Reject an output that is, holds or sits inside an input, symlinks included.

    ``utils.io``'s check only refuses clearing an input during ``--overwrite``.
    Measurement additionally refuses a descendant output (``masks/results``)
    because writing there would litter — or later clear — the mask root.
    """
    target = Path(out_dir).expanduser()
    spellings = {target.absolute()}
    try:
        spellings.add(target.resolve())
    except OSError:  # pragma: no cover - defensive
        pass
    for path in input_roots:
        root = Path(path).expanduser()
        others = {root.absolute()}
        try:
            others.add(root.resolve())
        except OSError:  # pragma: no cover - defensive
            pass
        for one in spellings:
            for other in others:
                if one == other or one in other.parents or other in one.parents:
                    raise MeasureInputError(
                        "output_input_overlap",
                        f"--out-dir {target} overlaps the input {root}; "
                        "choose a directory outside every input",
                    )


# --- files -----------------------------------------------------------------


def _read_axes_rows(
    path: Path, *, snapshots: list[FileSnapshot] | None = None
) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for row in _read_strict_csv(path, AXES_COLUMNS, "--axes-file", snapshots=snapshots):
        key = row["object_key"]
        if key in rows:
            raise MeasureInputError(
                "duplicate_axes_row", f"--axes-file repeats object_key {key!r}"
            )
        rows[key] = row
    return rows


def _read_calibration(
    path: Path, *, snapshots: list[FileSnapshot] | None = None
) -> dict[str, float]:
    values: dict[str, float] = {}
    for row in _read_strict_csv(path, CALIBRATION_COLUMNS, "--calibration-file", snapshots=snapshots):
        key = row["image_key"]
        if key in values:
            raise MeasureInputError(
                "duplicate_calibration_row",
                f"--calibration-file repeats image_key {key!r}",
            )
        value = _finite_positive(row["pixel_size_um"], "--calibration-file pixel_size_um")
        values[key] = value
    return values


def _read_strict_csv(
    path: Path, columns: tuple[str, ...], label: str,
    *, snapshots: list[FileSnapshot] | None = None,
) -> list[dict[str, str]]:
    try:
        data, snapshot = snapshot_bytes(Path(path))
        with io.StringIO(data.decode("utf-8-sig"), newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            header = tuple(name.strip() for name in (reader.fieldnames or ()))
            missing = [name for name in columns if name not in header]
            if missing:
                raise MeasureInputError(
                    "invalid_correction_file",
                    f"{label} is missing column(s): {', '.join(missing)}",
                )
            if not all(header) or len(set(header)) != len(header):
                raise MeasureInputError(
                    "invalid_correction_file", f"{label} has empty or duplicate columns",
                )
            reader.fieldnames = list(header)
            rows = []
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise MeasureInputError(
                        "invalid_correction_file",
                        f"{label} row {reader.line_num} has missing or extra cells",
                    )
                rows.append(dict(row))
            if snapshots is not None:
                snapshots.append(snapshot)
            return rows
    except FileNotFoundError as exc:
        raise MeasureInputError(
            "missing_correction_file", f"{label} does not exist: {path}"
        ) from exc
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise MeasureInputError(
            "unreadable_correction_file", f"cannot read {label}: {exc}"
        ) from exc


def _finite_positive(text: Any, label: str) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError) as exc:
        raise MeasureInputError(
            "invalid_correction_value", f"{label} is not a number: {text!r}"
        ) from exc
    if not np.isfinite(value) or value <= 0:
        raise MeasureInputError(
            "invalid_correction_value",
            f"{label} must be a finite positive number, got {text!r}",
        )
    return value


def _override_angle(text: Any, label: str) -> float | None:
    if text is None or str(text).strip() == "":
        return None
    try:
        value = float(text)
    except (TypeError, ValueError) as exc:
        raise MeasureInputError(
            "invalid_correction_value", f"{label} is not a number: {text!r}"
        ) from exc
    if not np.isfinite(value):
        raise MeasureInputError(
            "invalid_correction_value", f"{label} must be finite, got {text!r}"
        )
    return float(value % 180.0)


def _object_key(parts: list[Any]) -> str:
    return canonical_json_bytes(parts).decode("utf-8")


def _mask_geometry_sha256(png_sha256: str, mask_kind: str, label_id: int) -> str:
    material = f"{png_sha256}|{mask_kind}|{label_id}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _dedupe_issues(issues: Iterable[ValidationIssue]) -> tuple[ValidationIssue, ...]:
    """One issue per (source, reference, code), first occurrence wins."""
    seen: set[tuple[str | None, Any, str]] = set()
    unique: list[ValidationIssue] = []
    for issue in issues:
        key = (issue.source_id, issue.reference, issue.code)
        if key in seen:
            continue
        seen.add(key)
        unique.append(issue)
    return tuple(unique)


def _issue(
    code: str,
    message: str,
    *,
    severity: str = "error",
    source_id: str | None = None,
    reference: str | int | None = None,
    image_key: str | None = None,
    **details: Any,
) -> ValidationIssue:
    return ValidationIssue(
        severity=severity,
        code=code,
        message=message,
        source_id=source_id,
        reference=reference,
        image_key=image_key,
        details=details,
    )


# --- mask decoding ---------------------------------------------------------


def _binary_foreground(values: np.ndarray, *, code: str, reference: str) -> np.ndarray:
    unique = {int(value) for value in np.unique(values)}
    if unique <= {0, 1}:
        return values == 1
    if unique <= {0, 255}:
        return values == 255
    raise MaskDecodeError(
        code,
        f"{reference} must use exactly 0/1 or 0/255 foreground values, "
        f"got {sorted(unique)[:5]}",
    )


def decode_mask_png(
    data: bytes, mask_kind: str, *, reference: str
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Decode one explicit PNG mask, rejecting ambiguous or lossy payloads."""
    # Pillow expands packed grayscale IDs and downcasts 16-bit RGBA.
    if not data.startswith(b'\x89PNG\r\n\x1a\n'):
        raise MaskDecodeError('unsupported_mask_format', f'{reference} must be a PNG mask')
    if len(data) < 33 or data[8:16] != b'\0\0\0\rIHDR':
        raise MaskDecodeError('unreadable_mask', f'{reference} must start with a 13-byte PNG IHDR')
    depth, color = data[24], data[25]
    if mask_kind == 'alpha' and (depth != 8 or color != 6):
        raise MaskDecodeError('unsupported_mask_mode', f'alpha mask {reference} needs original 8-bit RGBA PNG; use --mask-kind binary for an 8-bit grayscale mask')
    if mask_kind == 'binary' and (depth != 8 or color != 0):
        raise MaskDecodeError('unsupported_mask_mode', f'binary mask {reference} needs original 8-bit grayscale PNG')
    if mask_kind == 'labels' and (depth not in (8, 16) or color != 0):
        raise MaskDecodeError('unsupported_mask_mode', f'label mask {reference} needs original 8-bit or 16-bit grayscale PNG; packed IDs are not converted')

    # Pillow accepts a second IHDR and uses it instead of the validated depth.
    offset = 33
    while offset + 12 <= len(data):
        size = int.from_bytes(data[offset:offset + 4], 'big')
        kind = data[offset + 4:offset + 8]
        if kind == b'IHDR':
            raise MaskDecodeError('unreadable_mask', f'{reference} contains a second PNG IHDR')
        if kind == b'IEND':
            break
        offset += 12 + size
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.n_frames != 1:
                raise MaskDecodeError('unsupported_mask_format', f'{reference} must be a single-frame PNG mask')
            image.load()
            mode = image.mode
            payload = np.asarray(image)
    except MaskDecodeError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise MaskDecodeError("unreadable_mask", f"{reference} is not an image: {exc}")
    if mask_kind == "binary":
        if mode != "L":
            raise MaskDecodeError(
                "unsupported_mask_mode",
                f"binary mask {reference} needs one 8-bit grayscale channel, got "
                f"{mode!r}; use --mask-kind alpha for an RGBA cutout",
            )
        foreground = _binary_foreground(
            payload, code="nonbinary_mask", reference=reference
        )
        return foreground, (1,)
    if mask_kind == "alpha":
        if mode != "RGBA":
            raise MaskDecodeError(
                "unsupported_mask_mode",
                f"alpha mask {reference} needs RGBA, got {mode!r}; use "
                "--mask-kind binary for a grayscale mask",
            )
        alpha = payload[..., 3]
        foreground = _binary_foreground(
            alpha, code="nonbinary_alpha", reference=reference
        )
        return foreground, (1,)
    # labels: unsigned integer IDs, 0 background
    if mode == "L":
        labels = payload.astype(np.uint16)
    elif mode in ("I;16", "I;16L", "I;16B") or mode == "I":
        if payload.dtype.kind not in ("u", "i"):
            raise MaskDecodeError(
                "unsupported_mask_mode",
                f"label mask {reference} must hold integer IDs, got {mode!r}",
            )
        if int(payload.min()) < 0:
            raise MaskDecodeError(
                "negative_label_id",
                f"label mask {reference} contains negative IDs",
            )
        if int(payload.max()) > 65535:
            raise MaskDecodeError(
                "unsupported_label_depth",
                f"label mask {reference} exceeds 16-bit label IDs",
            )
        labels = payload.astype(np.uint16)
    else:
        raise MaskDecodeError(
            "unsupported_mask_mode",
            f"label mask {reference} needs an integer grayscale mode, got {mode!r}; "
            "use --mask-kind binary or alpha for a two-value mask",
        )
    found = tuple(int(value) for value in np.unique(labels) if int(value) != 0)
    if not found:
        raise MaskDecodeError("empty_label_mask", f"label mask {reference} has no labels")
    return labels, found


# --- COCO inventory --------------------------------------------------------


def _prepare_coco(
    options: MeasureOptions,
) -> tuple[
    tuple[ImageJob, ...],
    tuple[str, ...],
    tuple[dict[str, Any], ...],
    tuple[FileSnapshot, ...],
    tuple[ValidationIssue, ...],
]:
    bundle = read_dataset(
        Path(options.input_images_dir),
        coco_instances=Path(options.coco_instances),
        annotation_policy="measurement",
    )
    if not bundle.validation.valid:
        errors = bundle.validation.by_severity("error")
        raise MeasureInputError(
            "invalid_source",
            errors[0].message if errors else "the COCO input is invalid",
            issues=tuple(bundle.validation.issues),
        )
    index = bundle.sources[COCO_SOURCE_ID]
    source_id = f"{COCO_SOURCE_ID}:{index.file.sha256}"
    category_ids = _selected_categories(options.categories, index)
    inventory = _category_inventory(bundle, index, category_ids, source_id)
    if options.categories and not any(row["annotation_count"] for row in inventory):
        raise MeasureInputError(
            "empty_category_selection",
            "--categories selected no annotations: " + ", ".join(options.categories),
        )

    local_issues: dict[int, list[ValidationIssue]] = {}
    for issue in bundle.annotation_issues:
        if isinstance(issue.reference, int):
            local_issues.setdefault(issue.reference, []).append(issue)

    jobs: list[ImageJob] = []
    diagnostics: list[ValidationIssue] = []
    for record in bundle.records:
        objects: list[ObjectRef] = []
        view, view_source, view_issues = _resolve_view(record, bundle.sources)
        diagnostics.extend(view_issues)
        for ref in record.coco_images:
            if ref.source_id != COCO_SOURCE_ID:
                continue
            annotations = index.annotations_by_image.get(ref.image_id, ())
            for annotation in sorted(annotations, key=lambda item: item["id"]):
                if annotation["category_id"] not in category_ids:
                    continue
                category = index.categories_by_id[annotation["category_id"]]
                objects.append(
                    ObjectRef(
                        object_key=_object_key(
                            [source_id, record.image_key, "annotation", annotation["id"]]
                        ),
                        image_key=record.image_key,
                        source_id=source_id,
                        category_id=int(annotation["category_id"]),
                        category_name=str(category.get("name")),
                        annotation_id=int(annotation["id"]),
                        label_id=None,
                        iscrowd=annotation.get("iscrowd"),
                        score=_score(annotation),
                        geometry_sha256=canonical_digest(annotation.get("segmentation")),
                        payload=annotation,
                        issues=tuple(local_issues.get(annotation["id"], ())),
                    )
                )
        if not objects:
            continue
        jobs.append(
            ImageJob(
                image_key=record.image_key,
                snapshot=record.image_file,
                width=record.width,
                height=record.height,
                input_mode="coco",
                objects=tuple(objects),
                view=view,
                view_source=view_source,
                # The background image is the measured coordinate system.
                background=record.image_file,
            )
        )
    nonfatal = [
        issue
        for issue in bundle.validation.issues
        if issue.severity != "error"
    ]
    return (
        tuple(jobs),
        tuple(record.image_key for record in bundle.records),
        inventory,
        (index.file,),
        _dedupe_issues([*bundle.annotation_issues, *diagnostics, *nonfatal]),
    )


def _score(annotation: dict[str, Any]) -> float | None:
    value = annotation.get("score")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if np.isfinite(value):
            return float(value)
    return None


def _selected_categories(
    requested: tuple[str, ...], index: Any
) -> set[int]:
    by_name: dict[str, list[int]] = {}
    for category_id, category in index.categories_by_id.items():
        name = category.get("name")
        if isinstance(name, str):
            by_name.setdefault(name.strip(), []).append(int(category_id))
    if not requested:
        return {int(category_id) for category_id in index.categories_by_id}
    selected: set[int] = set()
    for name in dict.fromkeys(requested):
        matches = by_name.get(name.strip(), [])
        if not matches:
            available = ", ".join(sorted(by_name)) or "none"
            raise MeasureInputError(
                "unknown_category",
                f"--categories names unknown category {name!r}; available: {available}",
            )
        if len(matches) > 1:
            raise MeasureInputError(
                "ambiguous_category",
                f"--categories name {name!r} is ambiguous: category ids {matches}",
            )
        selected.add(matches[0])
    return selected


def _category_inventory(
    bundle: DataBundle, index: Any, category_ids: set[int], source_id: str
) -> tuple[dict[str, Any], ...]:
    annotated: dict[int, set[str]] = {category_id: set() for category_id in category_ids}
    counts: dict[int, int] = {category_id: 0 for category_id in category_ids}
    for record in bundle.records:
        for ref in record.coco_images:
            if ref.source_id != COCO_SOURCE_ID:
                continue
            for annotation in index.annotations_by_image.get(ref.image_id, ()):
                category_id = annotation["category_id"]
                if category_id not in category_ids:
                    continue
                annotated[category_id].add(record.image_key)
                counts[category_id] += 1
    rows: list[dict[str, Any]] = []
    for category_id in sorted(category_ids):
        category = index.categories_by_id[category_id]
        rows.append(
            {
                "source_id": source_id,
                "category_id": int(category_id),
                "category_name": str(category.get("name")),
                "annotated_image_keys": tuple(sorted(annotated[category_id])),
                "annotation_count": counts[category_id],
            }
        )
    return tuple(rows)


def _resolve_view(
    record: ImageRecord, sources: dict[str, Any]
) -> tuple[str, str, list[ValidationIssue]]:
    """Explicit source view only: no filename, PCA or category inference."""
    values: list[tuple[str, str]] = []
    issues: list[ValidationIssue] = []
    for ref in record.coco_images:
        index = sources.get(ref.source_id)
        if index is None:
            continue
        payload = index.images_by_id.get(ref.image_id, {})
        if VIEW_FIELD not in payload:
            continue
        field = f"{ref.source_id}:images[{ref.image_id}].{VIEW_FIELD}"
        raw = payload[VIEW_FIELD]
        if isinstance(raw, str) and raw.strip():
            values.append((raw, field))
        else:
            issues.append(
                _issue(
                    "invalid_view_metadata",
                    f"{record.image_key} has an unusable view field at {field}",
                    severity="warning",
                    source_id=ref.source_id,
                    reference=ref.image_id,
                    image_key=record.image_key,
                    field=field,
                    value=raw,
                )
            )
    if not values:
        return "unknown", "none", issues
    distinct = {value for value, _field in values}
    if len(distinct) > 1:
        issues.append(
            _issue(
                "conflicting_view_metadata",
                f"{record.image_key} declares {sorted(distinct)} views; reporting unknown",
                severity="warning",
                source_id=COCO_SOURCE_ID,
                image_key=record.image_key,
                values=sorted(distinct),
            )
        )
        return "unknown", "conflict", issues
    return values[0][0], "source", issues


# --- standalone masks ------------------------------------------------------


def _prepare_masks(
    options: MeasureOptions,
) -> tuple[
    tuple[ImageJob, ...],
    tuple[str, ...],
    tuple[dict[str, Any], ...],
    tuple[FileSnapshot, ...],
    tuple[ValidationIssue, ...],
]:
    root = Path(options.mask_dir).expanduser()
    if not root.is_dir():
        raise MeasureInputError(
            "invalid_mask_root", f"--mask-dir is not a directory: {root}"
        )
    root = root.resolve()
    files = iter_image_files(root)
    if not files:
        raise MeasureInputError(
            "empty_mask_selection", f"--mask-dir holds no image files: {root}"
        )
    rejected = [path for path in files if path.suffix.lower() != ".png"]
    if rejected:
        first = relative_key(root, rejected[0])
        raise MeasureInputError(
            "unsupported_mask_format",
            f"{first} is not a PNG mask; JPEG and other lossy or ambiguous formats "
            "are rejected rather than guessed",
        )

    jobs: list[ImageJob] = []
    image_keys: list[str] = []
    diagnostics: list[ValidationIssue] = []
    for path in files:
        image_key = relative_key(root, path)
        resolved = path.expanduser().resolve()
        if not is_within(root, resolved):
            # A file symlink must not smuggle an input from outside the root,
            # including one inside an --overwrite target.
            raise MeasureInputError(
                "mask_escape",
                f"mask {image_key} resolves outside --mask-dir: {resolved}",
            )
        image_keys.append(image_key)
        try:
            data, snapshot = snapshot_bytes(path)
        except OSError as exc:
            raise MeasureInputError(
                "unreadable_mask_file", f"cannot read mask {image_key}: {exc}"
            ) from exc
        objects, issues, width, height = _mask_objects(
            image_key, snapshot, data, options.mask_kind
        )
        diagnostics.extend(issues)
        jobs.append(
            ImageJob(
                image_key=image_key,
                snapshot=snapshot,
                width=width,
                height=height,
                input_mode="mask",
                objects=objects,
            )
        )
    inventory = (
        {
            "source_id": MASK_SOURCE_ID,
            "category_id": None,
            "category_name": None,
            "annotated_image_keys": tuple(image_keys),
            "annotation_count": sum(len(job.objects) for job in jobs),
        },
    )
    return (
        tuple(jobs),
        tuple(image_keys),
        inventory,
        (),
        tuple(diagnostics),
    )


def _mask_objects(
    image_key: str, snapshot: FileSnapshot, data: bytes, mask_kind: str
) -> tuple[tuple[ObjectRef, ...], list[ValidationIssue], int, int]:
    try:
        _payload, labels = decode_mask_png(data, mask_kind, reference=image_key)
    except MaskDecodeError as exc:
        issue = _issue(
            exc.code,
            str(exc),
            source_id=MASK_SOURCE_ID,
            reference=1,
            image_key=image_key,
        )
        return (
            (
                ObjectRef(
                    object_key=_object_key([MASK_SOURCE_ID, image_key, "label", 1]),
                    image_key=image_key,
                    source_id=MASK_SOURCE_ID,
                    category_id=None,
                    category_name=None,
                    annotation_id=None,
                    label_id=1,
                    iscrowd=None,
                    score=None,
                    geometry_sha256=_mask_geometry_sha256(
                        snapshot.sha256, mask_kind, 1
                    ),
                    payload={"mask_kind": mask_kind, "relative_path": image_key},
                    issues=(issue,),
                ),
            ),
            [issue],
            0,
            0,
        )
    height, width = _payload.shape[:2]
    objects = tuple(
        ObjectRef(
            object_key=_object_key([MASK_SOURCE_ID, image_key, "label", label_id]),
            image_key=image_key,
            source_id=MASK_SOURCE_ID,
            category_id=None,
            category_name=None,
            annotation_id=None,
            label_id=label_id,
            iscrowd=None,
            score=None,
            geometry_sha256=_mask_geometry_sha256(
                snapshot.sha256, mask_kind, label_id
            ),
            payload={"mask_kind": mask_kind, "relative_path": image_key},
        )
        for label_id in labels
    )
    return objects, [], int(width), int(height)


# --- preparation -----------------------------------------------------------


def prepare_measure(
    options: MeasureOptions,
    *,
    explicit: frozenset[str] = frozenset(),
    requested: dict[str, Any] | None = None,
) -> PreparedRun:
    """Validate every global input without touching the output directory."""
    _validate_options(options, explicit)
    _require_dependencies(options)
    validate_output_separation(options.out_dir, input_roots=_input_roots(options))

    correction_snapshots: list[FileSnapshot] = []
    axes_rows = (
        _read_axes_rows(options.axes_file, snapshots=correction_snapshots)
        if options.axes_file else {}
    )
    calibration = (
        _read_calibration(options.calibration_file, snapshots=correction_snapshots)
        if options.calibration_file
        else {}
    )

    if options.coco_instances is not None:
        jobs, image_keys, inventory, sources, diagnostics = _prepare_coco(options)
    else:
        jobs, image_keys, inventory, sources, diagnostics = _prepare_masks(options)

    unknown_scale = sorted(set(calibration) - set(image_keys))
    if unknown_scale:
        raise MeasureInputError(
            "unknown_calibration_image",
            f"--calibration-file names unknown image keys: {unknown_scale[:3]}",
        )
    overrides = _bind_overrides(axes_rows, jobs)

    calibrated: list[ImageJob] = []
    for job in jobs:
        if job.image_key in calibration:
            scale, scale_source = calibration[job.image_key], "file"
        elif options.pixel_size_um is not None:
            scale, scale_source = float(options.pixel_size_um), "batch"
        else:
            scale, scale_source = None, "none"
        calibrated.append(
            replace(
                job,
                pixel_size_um=scale,
                scale_source=scale_source,
                overrides=overrides.get(job.image_key, {}),
            )
        )

    protected = list(_input_roots(options)) + [job.snapshot.path for job in jobs]
    return PreparedRun(
        options=options,
        jobs=tuple(calibrated),
        selected_image_count=len(image_keys),
        category_inventory=inventory,
        source_snapshots=sources + tuple(correction_snapshots),
        protected_paths=tuple(dict.fromkeys(protected)),
        source_diagnostics=diagnostics,
        requested=dict(requested or {}),
        dependencies=dependency_versions(),
    )


def _bind_overrides(
    rows: dict[str, dict[str, str]], jobs: tuple[ImageJob, ...]
) -> dict[str, dict[str, float]]:
    by_key: dict[str, ObjectRef] = {
        obj.object_key: obj for job in jobs for obj in job.objects
    }
    overrides: dict[str, dict[str, float]] = {}
    for key, row in rows.items():
        ref = by_key.get(key)
        if ref is None:
            raise MeasureInputError(
                "unknown_axes_row", f"--axes-file names unknown object_key {key!r}"
            )
        if row["image_key"] != ref.image_key:
            raise MeasureInputError(
                "axes_identity_drift",
                f"--axes-file row {key!r} names image {row['image_key']!r}, "
                f"measured {ref.image_key!r}",
            )
        if row["geometry_sha256"] != ref.geometry_sha256:
            raise MeasureInputError(
                "axes_geometry_drift",
                f"--axes-file row {key!r} was made for different source geometry",
            )
        angle = _override_angle(row["override_angle_deg"], f"--axes-file row {key!r}")
        if angle is None:
            continue
        overrides.setdefault(ref.image_key, {})[key] = angle
    return overrides


# --- worker-side decoding --------------------------------------------------


def decode_job(
    job: ImageJob,
) -> tuple[tuple[ObjectRef, np.ndarray | None], ...]:
    """Decode this job's masks once; expected failures stay per-object."""
    data = read_verified_bytes(job.snapshot)
    if job.input_mode == "coco":
        decoded: list[tuple[ObjectRef, np.ndarray | None]] = []
        for ref in job.objects:
            if ref.issues:
                decoded.append((ref, None))
                continue
            try:
                mask = decode_instance_mask(ref.payload, job.width, job.height)
            except MaskDecodeError as exc:
                decoded.append((_with_issue(ref, exc), None))
                continue
            decoded.append((ref, np.asarray(mask, dtype=bool)))
        return tuple(decoded)

    try:
        payload, _labels = decode_mask_png(
            data, job.objects[0].payload["mask_kind"], reference=job.image_key
        )
    except MaskDecodeError as exc:
        return tuple((_with_issue(ref, exc), None) for ref in job.objects)
    results: list[tuple[ObjectRef, np.ndarray | None]] = []
    for ref in job.objects:
        if ref.issues:
            results.append((ref, None))
            continue
        if ref.payload["mask_kind"] == "labels":
            results.append((ref, payload == int(ref.label_id or 0)))
        else:
            results.append((ref, np.asarray(payload, dtype=bool)))
    return tuple(results)


def _with_issue(ref: ObjectRef, exc: MaskDecodeError) -> ObjectRef:
    if any(issue.code == exc.code for issue in ref.issues):
        return ref
    issue = _issue(
        exc.code,
        str(exc),
        source_id=ref.source_id,
        reference=ref.annotation_id if ref.annotation_id is not None else ref.label_id,
        image_key=ref.image_key,
    )
    return replace(ref, issues=ref.issues + (issue,))
