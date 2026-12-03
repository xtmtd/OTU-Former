"""Task records for downstream geometric measurement.

Stdlib plus NumPy only: importing this module must never pull torch, pandas,
scikit-image or the CLI. Numeric arrays are worker-owned and read-only after
construction; consumers never mutate them in place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from otuformer.data.records import FileSnapshot, ValidationIssue

STATUS_MEASURED = "measured"
STATUS_ERROR = "error"
STATUS_UNSUPPORTED_CROWD = "unsupported_crowd_individual_measurement"
STATUSES = (STATUS_MEASURED, STATUS_ERROR, STATUS_UNSUPPORTED_CROWD)
INPUT_MODES = ("coco", "mask")
MASK_KINDS = ("binary", "labels", "alpha")
SECTION_FILTERS = ("none", "continuity")
FILTER_AVAILABLE = "available"
FILTER_UNAVAILABLE = "unavailable"
FILTER_DISABLED = "disabled"
COVERAGE_NONE = "none"
COVERAGE_PARTIAL = "partial"
COVERAGE_COMPLETE = "complete"
COVERAGE_DISABLED = "disabled"


@dataclass(frozen=True, kw_only=True)
class MeasureOptions:
    """Resolved measurement settings; defaults match the design's CLI table."""

    input_images_dir: Path | None = None
    coco_instances: Path | None = None
    categories: tuple[str, ...] = ()
    mask_dir: Path | None = None
    mask_kind: str = "alpha"
    section_step_px: float = 1.0
    section_interval_policy: str = "longest"
    section_cross_axis_policy: str = "none"
    filter_low_valley_ratio: float | None = None
    filter_high_valley_ratio: float | None = None
    section_filter: str = "continuity"
    filter_window_fraction: float = 0.10
    filter_mad_multiplier: float = 3.0
    filter_max_excursion_fraction: float = 0.05
    axes_file: Path | None = None
    pixel_size_um: float | None = None
    calibration_file: Path | None = None
    skeleton_length: bool = False
    skeleton_prune_length_px: float | None = None
    cpus: int = 8
    visualise: bool = False
    save_sections: bool = False
    out_dir: Path = field(default_factory=Path)
    overwrite: bool = False

    @property
    def skeleton_enabled(self) -> bool:
        """A supplied pruning threshold implies skeleton measurement."""
        return self.skeleton_length or self.skeleton_prune_length_px is not None


@dataclass(frozen=True)
class ObjectRef:
    """One measured object identity: source, image and annotation or label."""

    object_key: str
    image_key: str
    source_id: str
    category_id: int | None
    category_name: str | None
    annotation_id: int | None
    label_id: int | None
    iscrowd: int | None
    score: float | None
    geometry_sha256: str
    payload: dict[str, Any]
    issues: tuple[ValidationIssue, ...] = ()


@dataclass(frozen=True)
class ImageJob:
    """Everything one worker needs for one image; masks are decoded there."""

    image_key: str
    snapshot: FileSnapshot
    width: int
    height: int
    input_mode: str
    objects: tuple[ObjectRef, ...]
    view: str = "unknown"
    view_source: str = "none"
    pixel_size_um: float | None = None
    scale_source: str = "none"
    overrides: dict[str, float] = field(default_factory=dict)
    background: FileSnapshot | None = None


@dataclass(frozen=True)
class PreparedRun:
    """Validated, preflighted input inventory; no output has been touched."""

    options: MeasureOptions
    jobs: tuple[ImageJob, ...]
    selected_image_count: int
    category_inventory: tuple[dict[str, Any], ...]
    source_snapshots: tuple[FileSnapshot, ...]
    protected_paths: tuple[Path, ...]
    source_diagnostics: tuple[ValidationIssue, ...] = ()
    requested: dict[str, Any] = field(default_factory=dict)
    dependencies: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AxisFrame:
    """Reference section-line axes: axis 1 is PCA principal unless overridden."""

    centroid_xy: np.ndarray
    vectors_xy: np.ndarray
    eigenvalues_px2: np.ndarray
    spans_px: np.ndarray
    angle_deg: float
    pca_anisotropy: float | None
    orientation_ambiguous: bool
    direction_source: str
    length_axis: int


@dataclass(frozen=True)
class SectionProfile:
    """Selected section lengths and unchanged interval evidence for one axis family."""

    axis_id: int
    offsets_px: np.ndarray
    intervals_px: tuple[np.ndarray, ...]
    outer_span_px: np.ndarray
    occupied_length_px: np.ndarray
    endpoints_xy: np.ndarray
    support_span_px: float
    support_lower_px: float
    support_upper_px: float
    step_px: float
    longest_interval_length_px: np.ndarray
    section_length_px: np.ndarray
    section_interval_policy: str = "longest"


@dataclass(frozen=True)
class FilterResult:
    """Per-section filtering decisions over unchanged original spans."""

    assessable: np.ndarray
    candidate: np.ndarray
    excluded: np.ndarray
    long_run: np.ndarray
    uncertain: np.ndarray
    reference_count: np.ndarray
    median_px: np.ndarray
    threshold_px: np.ndarray
    coverage: str
    reasons: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class AxisSummary:
    """Raw or filtered policy-selected section statistics for one axis family."""

    status: str
    reason: str | None
    count: int
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    median: float | None = None
    min_index: int | None = None
    max_index: int | None = None
    median_index: int | None = None


@dataclass(frozen=True)
class TailDecision:
    status: str
    reason: str | None
    cutoff_px: float | None
    check_cutoff_px: float | None
    candidate_source: str
    primary_candidate: np.ndarray
    check_candidate: np.ndarray
    candidate: np.ndarray
    excluded: np.ndarray
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class ScreenResult:
    low: TailDecision
    high: TailDecision
    excluded: np.ndarray
    summary: AxisSummary
    reasons: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class SpoolRef:
    relative_path: str
    expected_bytes: int
    sha256: str
    object_key: str
    width: int
    height: int
    support_status: str
    derived_status: str


@dataclass(frozen=True)
class JointResult:
    """Original-mask support evidence independent of derived-profile availability."""
    support_status: str
    support_reason: str | None
    derived_status: str
    derived_reason: str | None
    policy: str
    support_counts: tuple[int, int, int, int] | None = None
    retained_count: int | None = None
    support_codes: np.ndarray | None = None
    support_origin_xy: tuple[int, int] | None = None
    support_spool: SpoolRef | None = None
    profiles: tuple[SectionProfile, ...] = ()
    filters: tuple[FilterResult, ...] = ()
    raw_summaries: tuple[AxisSummary, ...] = ()
    filtered_summaries: tuple[AxisSummary, ...] = ()


@dataclass(frozen=True)
class SkeletonResult:
    """Optional skeleton evidence for the largest foreground component."""

    status: str
    reason: str | None
    selected_component_area_px2: int
    ignored_area_px2: int
    nodes_xy: np.ndarray
    edges: np.ndarray
    branches: tuple[dict[str, Any], ...]
    raw: dict[str, Any]
    pruned: dict[str, Any] | None = None


@dataclass(frozen=True)
class ObjectResult:
    """One object's primary outcome with its numeric evidence."""

    ref: ObjectRef
    status: str
    reason_codes: tuple[str, ...]
    metrics: dict[str, Any]
    frame: AxisFrame | None
    profiles: tuple[SectionProfile, ...]
    filters: tuple[FilterResult, ...]
    raw_summaries: tuple[AxisSummary, ...]
    filtered_summaries: tuple[AxisSummary, ...]
    skeleton: SkeletonResult | None = None
    joint: JointResult | None = None
    screens: tuple[ScreenResult, ...] = ()
    joint_screens: tuple[ScreenResult, ...] = ()


@dataclass(frozen=True)
class PlotOutcome:
    """One requested figure's result, including histogram diagnostics."""

    path: str
    status: str
    reason: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ImageResult:
    """One image's ordered object results and figures."""

    image_key: str
    objects: tuple[ObjectResult, ...]
    plots: tuple[PlotOutcome, ...] = ()
    used_files: tuple[FileSnapshot, ...] = ()
    worker_policy: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunOutcome:
    """Published run status; the CLI only renders these fields."""

    status: str
    exit_code: int
    record: dict[str, Any]
