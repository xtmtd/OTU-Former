"""Fixed measurement schemas, serializers, category summaries and run record.

Headers are defined once here and reused by the serializers and by
``metric_definitions.csv``; no consumer infers dimensions from a suffix at
runtime. Structured cells use JSON, never pickle, and unavailable scalars are
written as an empty cell rather than ``nan``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from otuformer.data.records import ValidationIssue

from .records import (
    STATUS_ERROR,
    STATUS_MEASURED,
    STATUS_UNSUPPORTED_CROWD,
    AxisSummary,
    ImageJob,
    ImageResult,
    ObjectResult,
    PreparedRun,
)

METRICS_FILE = "metrics.csv"
SECTIONS_FILE = "sections.csv"
INTERVALS_FILE = "section_intervals.jsonl"
SUMMARY_FILE = "metrics_summary.csv"
DEFINITIONS_FILE = "metric_definitions.csv"
AXES_FILE = "axes.csv"
SKELETON_FILE = "skeleton_paths.jsonl"
PROVENANCE_FILE = "run_provenance.json"
LOG_FILE = "logs/downstream-measure.log"

SCHEMA_VERSION = 1

COMMON_COLUMNS = (
    "object_key",
    "source_id",
    "image_key",
    "category_id",
    "category_name",
    "annotation_id",
    "label_id",
    "iscrowd",
    "score",
    "geometry_sha256",
    "status",
    "reason_codes_json",
    "view",
    "view_source",
    "pixel_size_um",
    "scale_source",
    "section_interval_policy",
)

REGION_COLUMNS = (
    "source_area_px2",
    "source_bbox_json",
    "area_px2",
    "bbox_xmin_px",
    "bbox_ymin_px",
    "bbox_xmax_px",
    "bbox_ymax_px",
    "centroid_x_px",
    "centroid_y_px",
    "perimeter_crofton_px",
    "equivalent_area_diameter_px",
    "eigenvalue_1_px2",
    "eigenvalue_2_px2",
    "ellipse_major_px",
    "ellipse_minor_px",
    "eccentricity",
    "convex_hull_area_px2",
    "solidity",
    "bbox_extent",
    "circularity",
    "component_count",
    "component_areas_px2_json",
    "component_area_fractions_json",
    "hole_count",
    "border_contact",
    "feret_max_px",
    "pca_anisotropy",
    "orientation_ambiguous",
    "direction_source",
    "length_axis",
    "width_axis",
)

AXIS_COLUMNS = (
    "projection_span_px",
    "angle_deg",
    "vector_x",
    "vector_y",
    "scan_vector_x",
    "scan_vector_y",
    "phase_origin_x_px",
    "phase_origin_y_px",
    "offset_min_px",
    "offset_max_px",
    "sample_count",
    "step_px",
    "support_span_px",
    "filter_status",
    "assessment_coverage",
    "finite_count",
    "assessable_count",
    "assessment_fraction",
    "unassessable_count",
    "candidate_count",
    "retained_count",
    "excluded_count",
    "long_run_count",
    "uncertain_count",
    "excluded_fraction",
    "long_run_fraction",
    "uncertain_fraction",
)

SUMMARY_COLUMNS = (
    "status",
    "reason",
    "count",
    "min_px",
    "max_px",
    "mean_px",
    "median_px",
    "min_section_index",
    "max_section_index",
    "median_section_index",
)

SKELETON_COLUMNS = (
    "skeleton_status",
    "skeleton_reason",
    "skeleton_selected_area_px2",
    "skeleton_ignored_area_px2",
    "skeleton_ignored_area_fraction",
    "skeleton_endpoint_count",
    "skeleton_junction_count",
    "skeleton_raw_path_px",
    "skeleton_raw_chord_px",
    "skeleton_raw_ratio",
    "skeleton_pruned_status",
    "skeleton_pruned_reason",
    "skeleton_pruned_endpoint_count",
    "skeleton_pruned_junction_count",
    "skeleton_pruned_path_px",
    "skeleton_pruned_chord_px",
    "skeleton_pruned_ratio",
    "skeleton_removed_branch_count",
    "skeleton_removed_graph_length_px",
)

UNSCALED_PX_COLUMNS = ("source_area_px2", "a1_step_px", "a2_step_px")
PHYSICAL_LIST_COLUMNS = {"component_areas_px2_json": "component_areas_um2_json"}

SECTION_COLUMNS = (
    "object_key",
    "axis_id",
    "section_index",
    "offset_px",
    "section_length_px",
    "longest_interval_length_px",
    "outer_span_px",
    "occupied_length_px",
    "interval_count",
    "gap_length_px",
    "endpoint_0_x_px",
    "endpoint_0_y_px",
    "endpoint_1_x_px",
    "endpoint_1_y_px",
    "valid",
    "reference_count",
    "assessable",
    "candidate",
    "excluded",
    "retained",
    "long_run",
    "uncertain",
    "local_median_px",
    "threshold_px",
    "reason_codes_json",
)

INTERVAL_FIELDS = (
    "object_key",
    "axis_id",
    "section_index",
    "intervals_t_px",
    "intervals_xy_px",
    "gaps_t_px",
    "pixel_size_um",
    "intervals_t_um",
    "intervals_xy_um",
    "gaps_t_um",
)

AXES_COLUMNS = (
    "object_key",
    "image_key",
    "geometry_sha256",
    "centroid_x_px",
    "centroid_y_px",
    "pca_angle_deg",
    "axis_1_angle_deg",
    "axis_2_angle_deg",
    "projection_span_1_px",
    "projection_span_2_px",
    "pca_anisotropy",
    "orientation_ambiguous",
    "direction_source",
    "override_angle_deg",
)

SUMMARY_TABLE_COLUMNS = (
    "source_id",
    "category_id",
    "category_name",
    "unit",
    "metric",
    "selected_image_count",
    "category_annotated_image_count",
    "missing_annotation_image_count",
    "category_coverage_fraction",
    "category_annotation_count",
    "successful_measurement_object_count",
    "failed_object_count",
    "unsupported_crowd_count",
    "calibrated_object_count",
    "uncalibrated_object_count",
    "view_counts_json",
    "unknown_view_count",
    "mixed_view",
    "scale_values_json",
    "mixed_known_scales",
    "count",
    "min",
    "max",
    "mean",
    "median",
)

DEFINITION_COLUMNS = ("table", "column", "unit", "definition", "method", "missing_rule")

#: Geometry keys whose exported column carries the structured-value suffix.
METRIC_COLUMN_ALIASES = {
    "component_areas_px2": "component_areas_px2_json",
    "component_area_fractions": "component_area_fractions_json",
}

SKELETON_RECORD_FIELDS = (
    "object_key",
    "status",
    "reason",
    "selected_component_area_px2",
    "ignored_area_px2",
    "nodes_xy_px",
    "edges",
    "branches",
    "raw",
    "pruned",
    "pixel_size_um",
)


# --- schema derivation -----------------------------------------------------


def base_metric_columns() -> tuple[str, ...]:
    columns: list[str] = list(COMMON_COLUMNS) + list(REGION_COLUMNS)
    for axis in ("a1", "a2"):
        columns.extend(f"{axis}_{name}" for name in AXIS_COLUMNS)
        for kind in ("raw", "filtered"):
            columns.extend(f"{axis}_{kind}_{name}" for name in SUMMARY_COLUMNS)
    columns.extend(SKELETON_COLUMNS)
    from .diagnostics import metric_columns
    columns.extend(metric_columns())
    return tuple(columns)


def metrics_columns() -> tuple[str, ...]:
    columns = base_metric_columns()
    return columns + physical_columns(columns) + tuple(PHYSICAL_LIST_COLUMNS.values())


def physical_columns(columns: Iterable[str]) -> tuple[str, ...]:
    """Calibrated copies of every measured length/area column, in source order."""
    names: list[str] = []
    for column in columns:
        if column in UNSCALED_PX_COLUMNS or column in PHYSICAL_LIST_COLUMNS:
            continue
        if column.endswith("_px2"):
            names.append(column[: -len("_px2")] + "_um2")
        elif column.endswith("_px"):
            names.append(column[: -len("_px")] + "_um")
    return tuple(names)


def section_columns() -> tuple[str, ...]:
    from .diagnostics import SECTION_DIAGNOSTICS
    columns = list(SECTION_COLUMNS) + list(SECTION_DIAGNOSTICS)
    for name in SECTION_COLUMNS:
        if name.endswith("_px"):
            columns.append(name[: -len("_px")] + "_um")
    return tuple(columns)


def axes_columns() -> tuple[str, ...]:
    return AXES_COLUMNS


def definition_rows() -> list[dict[str, str]]:
    """One definition row per output column, generated from the schema itself."""
    from .diagnostics import JOINT_SECTIONS_FILE, JOINT_INTERVALS_FILE, SUPPORT_FILE, TAIL_RUNS_FILE
    rows: list[dict[str, str]] = []
    for table, columns in (
        (METRICS_FILE, metrics_columns()),
        (JOINT_SECTIONS_FILE, section_columns() + ('source_profile_index',)),
        (JOINT_INTERVALS_FILE, INTERVAL_FIELDS),
        (SUPPORT_FILE, ('object_key','support_status','support_reason','derived_status','derived_reason','policy','width','height','support_counts','retained_count','runs','code_definitions')),
        (TAIL_RUNS_FILE, ('object_key','source','axis_id','side','status','source_finite_count','support_lower_px','support_upper_px','runs')),
        (SECTIONS_FILE, section_columns()),
        (INTERVALS_FILE, INTERVAL_FIELDS),
        (AXES_FILE, AXES_COLUMNS),
        (SUMMARY_FILE, SUMMARY_TABLE_COLUMNS),
        (SKELETON_FILE, SKELETON_RECORD_FIELDS),
    ):
        for column in columns:
            unit, definition, method, missing = _table_definition(table, column) or _describe(column)
            rows.append(
                {
                    "table": table,
                    "column": column,
                    "unit": unit,
                    "definition": definition,
                    "method": method,
                    "missing_rule": missing,
                }
            )
    return rows


_BASE_DEFINITIONS: dict[str, tuple[str, str, str]] = {
    "area": ("count", "Foreground pixel count of the whole annotation mask.", "count of foreground pixels"),
    "bbox_xmin": ("coordinate", "Left pixel-edge bound of the foreground mask.", "minimum foreground column"),
    "bbox_ymin": ("coordinate", "Top pixel-edge bound of the foreground mask.", "minimum foreground row"),
    "bbox_xmax": ("coordinate", "Right exclusive pixel-edge bound of the foreground mask.", "maximum foreground column + 1"),
    "bbox_ymax": ("coordinate", "Bottom exclusive pixel-edge bound of the foreground mask.", "maximum foreground row + 1"),
    "axis_id": ("index", "Section-line axis identity, 1 or 2.", "reference axis order"),
    "section_index": ("index", "Zero-based sample index in increasing scan-offset order.", "offset enumeration"),
    "bbox_extent": ("dimensionless", "Foreground area divided by its pixel-edge bounding-box area.", "area_px2 / bbox area"),
    "perimeter_crofton": ("length", "4-direction Crofton perimeter estimate of the whole mask.", "skimage.measure.perimeter_crofton(directions=4)"),
    "equivalent_area_diameter": ("length", "Diameter of a disc with the measured foreground area.", "sqrt(4 * area / pi)"),
    "eigenvalue_1": ("area", "Larger population covariance eigenvalue of foreground pixel centres.", "np.linalg.eigh of pixel-centre covariance"),
    "eigenvalue_2": ("area", "Smaller population covariance eigenvalue of foreground pixel centres.", "np.linalg.eigh of pixel-centre covariance"),
    "ellipse_major": ("length", "Major axis of the second-moment equivalent ellipse; its area need not equal mask area.", "4 * sqrt(eigenvalue_1)"),
    "ellipse_minor": ("length", "Minor axis of the second-moment equivalent ellipse; its area need not equal mask area.", "4 * sqrt(eigenvalue_2)"),
    "eccentricity": ("dimensionless", "Equivalent-ellipse eccentricity, 0 when circular.", "sqrt(1 - eigenvalue_2 / eigenvalue_1)"),
    "convex_hull_area": ("area", "Raster convex-hull area of the whole mask.", "skimage.morphology.convex_hull_image"),
    "solidity": ("dimensionless", "Foreground area divided by convex-hull area.", "area / hull area"),
    "circularity": ("dimensionless", "Isoperimetric ratio using the recorded Crofton perimeter.", "4 * pi * area / perimeter^2"),
    "component_count": ("count", "Number of 8-connected foreground components.", "scipy.ndimage.label(3x3 structure)"),
    "component_areas": ("area", "Areas of the 8-connected foreground components in scan order.", "scipy.ndimage.label + bincount"),
    "component_area_fractions": ("dimensionless", "Component areas divided by whole-mask area.", "component area / area"),
    "hole_count": ("count", "4-connected background components enclosed by foreground.", "padded 4-connected background labelling minus the exterior"),
    "border_contact": ("boolean", "True when foreground touches an image border.", "border row/column check"),
    "feret_max": ("length", "Maximum caliper diameter of the whole mask.", "regionprops feret_diameter_max"),
    "pca_anisotropy": ("dimensionless", "(eigenvalue_1 - eigenvalue_2) / (eigenvalue_1 + eigenvalue_2).", "population covariance eigenvalues"),
    "orientation_ambiguous": ("boolean", "True when PCA anisotropy is below the 0.10 diagnostic cutoff.", "pca_anisotropy < 0.10"),
    "section_interval_policy": ("enum", "Section length policy: longest single interval or outer-span across all intervals.", "explicit section interval policy"),
    "direction_source": ("enum", "Whether axis 1 came from PCA or a per-object override.", "axes correction binding"),
    "length_axis": ("count", "Axis id (1 or 2) whose whole-mask projection span is greater; ties favour axis 1.", "argmax of projection spans"),
    "width_axis": ("count", "The other axis id after assigning the greater span to length_axis.", "remaining axis id"),
    "projection_span": ("length", "Whole-mask support span along that reference axis.", "pixel-square support projection"),
    "angle": ("degrees", "Undirected angle of the section-line axis, modulo 180 degrees.", "atan2 of the section-axis vector"),
    "vector_x": ("dimensionless", "X component of the unit section-axis vector.", "PCA eigenvector or override angle"),
    "vector_y": ("dimensionless", "Y component of the unit section-axis vector.", "PCA eigenvector or override angle"),
    "scan_vector_x": ("dimensionless", "X component of the unit scan-offset direction (perpendicular to the section line).", "rotated section-axis vector"),
    "scan_vector_y": ("dimensionless", "Y component of the unit scan-offset direction (perpendicular to the section line).", "rotated section-axis vector"),
    "phase_origin": ("coordinate", "Image coordinate of the profile phase origin (the foreground centroid).", "foreground pixel-centre mean"),
    "offset_min": ("length", "Smallest scan offset sampled in that axis family.", "k * step over the support"),
    "offset_max": ("length", "Largest scan offset sampled in that axis family.", "k * step over the support"),
    "sample_count": ("count", "Number of sampled section positions, including empty ones.", "offset enumeration"),
    "step": ("length", "Requested scan-offset spacing in original pixels.", "user option"),
    "support_span": ("length", "Whole-mask support span along the scan-offset direction.", "pixel-square support projection"),
    "filter_status": ("enum", "Whether the continuity filter was applied to this axis family.", "section filter option"),
    "assessment_coverage": ("enum", "none, partial or complete assessment over the original finite sections.", "assessable_count / finite_count"),
    "finite_count": ("count", "Sections with a finite policy-selected length, before filtering decisions.", "isfinite(section_length)"),
    "assessable_count": ("count", "Sections whose local window held at least five finite references.", "including-sample local window"),
    "assessment_fraction": ("dimensionless", "assessable_count divided by finite_count.", "assessable_count / finite_count"),
    "unassessable_count": ("count", "Finite sections without enough local references.", "finite_count - assessable_count"),
    "candidate_count": ("count", "Sections classified as short local upward candidates.", "section_length - local median > threshold"),
    "retained_count": ("count", "Finite sections not excluded by filtering.", "finite_count - excluded_count"),
    "excluded_count": ("count", "Sections excluded as short supported upward excursions.", "candidate run and neighbour rules"),
    "long_run_count": ("count", "Candidate sections retained because the run is too long.", "run extent > maximum_excursion_fraction * support span"),
    "uncertain_count": ("count", "Candidate sections retained for missing or unsupportive neighbours.", "edge or support rule"),
    "excluded_fraction": ("dimensionless", "excluded_count divided by finite_count.", "excluded_count / finite_count"),
    "long_run_fraction": ("dimensionless", "long_run_count divided by finite_count.", "long_run_count / finite_count"),
    "uncertain_fraction": ("dimensionless", "uncertain_count divided by finite_count.", "uncertain_count / finite_count"),
    "status": ("enum", "Availability status of the value or record.", "explicit outcome code"),
    "reason": ("text", "Machine-readable reason for an unavailable or retained value.", "explicit outcome code"),
    "count": ("count", "Number of sections contributing to the statistic.", "finite retained sections"),
    "min": ("length", "Minimum policy-selected section length over contributing sections.", "actual section value"),
    "max": ("length", "Maximum policy-selected section length over contributing sections.", "actual section value"),
    "mean": ("length", "Mean policy-selected section length over contributing sections.", "arithmetic mean over sections"),
    "median": ("length", "Median policy-selected section length over contributing sections.", "numeric median over sections"),
    "min_section_index": ("index", "Section index of the minimum; ties use the lowest offset.", "argmin over offsets"),
    "max_section_index": ("index", "Section index of the maximum; ties use the lowest offset.", "argmax over offsets"),
    "median_section_index": ("index", "Section index nearest the numeric median; ties use the lowest offset.", "argmin |value - median|"),
    "offset": ("length", "Scan offset from the profile phase origin.", "k * step"),
    "section_length": ("length", "Policy-selected length of one sampled section.", "longest interval by default; outer span when requested"),
    "longest_interval_length": ("length", "Maximum single interval length in one section.", "max(end - start) over sorted intervals"),
    "outer_span": ("length", "Distance between the extreme support endpoints of one section.", "merged interval endpoints"),
    "occupied_length": ("length", "Sum of foreground interval lengths in one section.", "sum of interval lengths"),
    "interval_count": ("count", "Number of disjoint foreground intervals in one section.", "merged pixel-square slices"),
    "gap_length": ("length", "Outer span minus occupied length for one section.", "outer_span - occupied_length"),
    "endpoint_0": ("coordinate", "Absolute image coordinate of the first policy-selected section endpoint.", "selected interval or outer-span endpoint"),
    "endpoint_1": ("coordinate", "Absolute image coordinate of the second policy-selected section endpoint.", "selected interval or outer-span endpoint"),
    "valid": ("boolean", "True when the section had a finite selected length.", "isfinite(section_length)"),
    "reference_count": ("count", "Finite samples inside the local window, including the assessed sample.", "including-sample local window"),
    "assessable": ("boolean", "True when the section had at least five local references.", "reference_count >= 5"),
    "candidate": ("boolean", "True when the section exceeded its local deviation threshold.", "strict upward inequality"),
    "excluded": ("boolean", "True when the section was excluded by the continuity rule.", "candidate run and neighbour rules"),
    "retained": ("boolean", "True when a valid section is not excluded.", "valid and not excluded"),
    "long_run": ("boolean", "True when the candidate run exceeded the extent limit.", "run extent > maximum_excursion_fraction * support span"),
    "uncertain": ("boolean", "True when a candidate run lacked supported non-candidate neighbours.", "edge or support rule"),
    "local_median": ("length", "Median selected section length of the local including-sample window.", "np.median of the window"),
    "threshold": ("length", "Local deviation threshold applied to the assessed section.", "max(mad_multiplier * 1.4826 * MAD, 2 px)"),
    "reason_codes_json": ("json", "Machine-readable decision codes for the row.", "explicit outcome codes"),
    "intervals_t": ("length", "Signed along-axis interval endpoints relative to the centroid.", "pixel-square slice union"),
    "intervals_xy": ("coordinate", "Absolute image endpoints of every section interval.", "centroid + along * u + offset * v"),
    "gaps_t": ("length", "Signed gaps between consecutive intervals of one section.", "consecutive interval endpoints"),
    "centroid": ("coordinate", "Foreground pixel-centre mean in image coordinates.", "mean of pixel centres"),
    "pca_angle": ("degrees", "Automatic PCA principal direction, modulo 180 degrees.", "np.linalg.eigh principal eigenvector"),
    "override_angle": ("degrees", "Applied per-object override angle; blank for automatic orientation.", "axes correction file"),
    "selected_component_area": ("area", "Area of the largest 8-connected component used for the skeleton.", "scipy.ndimage.label"),
    "ignored_area": ("area", "Foreground area outside the component used for the skeleton.", "area_px2 - selected_component_area_px2"),
    "ignored_area_fraction": ("dimensionless", "Ignored area divided by whole-mask area.", "ignored_area / area"),
    "endpoint_count": ("count", "Skeleton pixels with exactly one neighbour.", "graph degree == 1"),
    "junction_count": ("count", "Skeleton pixels with three or more neighbours.", "graph degree >= 3"),
    "raw_path": ("length", "Geodesic main-path length on the unpruned skeleton graph.", "scipy.sparse.csgraph.dijkstra"),
    "raw_chord": ("length", "Straight-line distance between the selected endpoint pair.", "Euclidean endpoint distance"),
    "raw_ratio": ("dimensionless", "Path length divided by its endpoint chord.", "length / chord"),
    "pruned_path": ("length", "Main-path length after one-pass terminal-branch pruning.", "scipy.sparse.csgraph.dijkstra"),
    "selected_area": ("area", "Area of the largest 8-connected component used for the skeleton.", "scipy.ndimage.label"),
    "pruned_status": ("enum", "Availability of the pruned main path.", "explicit outcome code"),
    "pruned_reason": ("text", "Reason the pruned main path is unavailable.", "explicit outcome code"),
    "pruned_endpoint_count": ("count", "Skeleton endpoints after pruning.", "graph degree == 1"),
    "pruned_junction_count": ("count", "Skeleton junctions after pruning.", "graph degree >= 3"),
    "pruned_chord": ("length", "Endpoint chord after pruning.", "Euclidean endpoint distance"),
    "pruned_ratio": ("dimensionless", "Pruned path length divided by its endpoint chord.", "length / chord"),
    "removed_branch_count": ("count", "Terminal branches removed in the single pruning pass.", "branch length <= threshold"),
    "removed_graph_length": ("length", "Sum of removed terminal-branch lengths.", "sum of branch lengths"),
    "object_key": ("identity", "Canonical JSON object identity.", "canonical_json_bytes"),
    "source_id": ("identity", "Source identity, instances:<sha256> or mask.", "source snapshot hash"),
    "image_key": ("identity", "Root-relative image key.", "reader image key"),
    "category_id": ("identity", "Source-local COCO category id.", "COCO source"),
    "category_name": ("identity", "COCO category name; blank for standalone masks.", "COCO source"),
    "annotation_id": ("identity", "Source-local COCO annotation id; blank for masks.", "COCO source"),
    "label_id": ("identity", "PNG label id or 1 for binary/alpha single objects.", "mask encoding"),
    "iscrowd": ("flag", "Source iscrowd value, preserved as an independent fact.", "COCO source"),
    "score": ("number", "Source annotation score when supplied.", "COCO source"),
    "geometry_sha256": ("identity", "Hash of the source segmentation payload or mask identity.", "canonical digest"),
    "view": ("text", "Explicit supplied view or unknown; never inferred.", "source image view field"),
    "view_source": ("enum", "Where the view value came from: none, source, invalid or conflict.", "view resolution"),
    "pixel_size_um": ("length", "Effective isotropic micrometres per pixel for this object.", "batch or calibration file"),
    "scale_source": ("enum", "Where the scale came from: none, batch or file.", "calibration resolution"),
    "table": ("text", "Output table name.", "fixed schema"),
    "column": ("text", "Output column name.", "fixed schema"),
    "unit": ("text", "Declared unit or dimension of the column.", "fixed schema"),
    "definition": ("text", "Plain-language meaning of the column.", "fixed schema"),
    "method": ("text", "Calculation or estimator used for the column.", "fixed schema"),
    "missing_rule": ("text", "What an empty cell means for the column.", "fixed schema"),
    "source_area": ("area", "Source-declared annotation area metadata, not measured truth.", "COCO source"),
    "source_bbox": ("coordinate", "Source-declared annotation bbox metadata, not measured truth.", "COCO source"),
    "metric": ("text", "Summarized metric column name.", "allowlist"),
    "nodes_xy": ("coordinate", "Skeleton node coordinates in image pixels.", "row-major skeleton pixels"),
    "edges": ("index", "Undirected skeleton graph edges as node-index pairs.", "8-neighbour graph with diagonal suppression"),
    "branches": ("json", "Terminal branch evidence with stable ids and lengths.", "endpoint-to-first-junction walk"),
    "raw": ("json", "Unpruned skeleton path record.", "main-path geodesic"),
    "pruned": ("json", "Pruned skeleton path record and removal evidence.", "one-pass terminal-branch pruning"),
    "selected_image_count": ("count", "Selected source images before category filtering.", "validated image inventory"),
    "category_annotated_image_count": ("count", "Selected images with at least one annotation of the category.", "source annotations"),
    "missing_annotation_image_count": ("count", "Selected images without an annotation of the category.", "selected_image_count - annotated"),
    "category_coverage_fraction": ("dimensionless", "Annotated images divided by selected images.", "annotated / selected"),
    "category_annotation_count": ("count", "All annotations of the category on selected images.", "annotation inventory"),
    "successful_measurement_object_count": ("count", "Objects measured successfully.", "status == measured"),
    "failed_object_count": ("count", "Objects with a local geometry error.", "status == error"),
    "unsupported_crowd_count": ("count", "Valid crowd annotations without individual geometry.", "status == unsupported_crowd_individual_measurement"),
    "calibrated_object_count": ("count", "Measured objects with an effective physical scale.", "pixel_size_um present"),
    "uncalibrated_object_count": ("count", "Measured objects without a physical scale.", "pixel_size_um empty"),
    "view_counts_json": ("json", "Counts of measured objects per supplied view value.", "view column tally"),
    "unknown_view_count": ("count", "Measured objects whose view is unknown.", "view == unknown"),
    "mixed_view": ("boolean", "True when more than one view value is present.", "distinct view values"),
    "scale_values_json": ("json", "Distinct effective pixel sizes among measured objects.", "pixel_size_um tally"),
    "mixed_known_scales": ("boolean", "True when more than one known scale is present.", "distinct pixel sizes"),
}


def _describe(column: str) -> tuple[str, str, str, str]:
    """Unit, definition, method and missing rule for one output column."""
    base = _base_name(column)
    entry = _BASE_DEFINITIONS.get(base)
    unit = _unit_of(column)
    if entry is not None:
        unit_kind, definition, method = entry
        if unit == "text":
            unit = unit_kind
        return unit, definition, method, "Empty cell means unavailable, not zero."
    diagnostic = _diagnostic_definition(column)
    if diagnostic is not None:
        return diagnostic
    return (
        unit,
        "Fixed schema column; see the command manual for its interpretation.",
        "Copied from its source record.",
        "Empty cell means unavailable, not zero.",
    )


def _table_definition(table, column):
    if table not in {'joint_support.jsonl', 'tail_runs.jsonl'}:
        return None
    shared = {
        'object_key': ('text', 'Stable object identity; joins metrics.csv and object provenance.'),
        'support_lower_px': ('px', 'Original continuous lower normal-projection bound.'),
        'support_upper_px': ('px', 'Original continuous upper normal-projection bound.'),
        'source_finite_count': ('count', 'Finite samples in this source before exclusions.'),
        'axis_id': ('index', 'Reference axis 1 or 2.'),
        'status': ('text', 'Tail method status: disabled, unavailable or assessable.'),
        'source': ('text', 'Measurement source: original or joint.'),
        'side': ('text', 'Independent low or high tail method.'),
    }
    support = {
        'width': ('px', 'Original image width in pixels.'),
        'height': ('px', 'Original image height in pixels.'),
        'runs': ('json', 'Support RLE entries [row, start_column, end_column_exclusive, code] in original image coordinates; background omitted.'),
        'code_definitions': ('json', 'Code mapping: 1 both_selected, 2 axis1_only, 3 axis2_only, 4 both_secondary; 0 background omitted.'),
        'support_counts': ('count', 'Foreground counts for codes 1,2,3,4 in that order; null unless classification available.'),
        'retained_count': ('count', 'Foreground pixel count retained by chosen joint policy; null unless support available.'),
        'policy': ('text', 'none skips support; diagnose keeps original; either retains code1; both retains codes1/2/3.'),
        'support_status': ('text', 'Classification status independent of derived resampling availability.'),
        'support_reason': ('text', 'Reason support classification is disabled, unavailable or not applicable; null when available.'),
        'derived_status': ('text', 'Derived profile availability; diagnose/none do not request derived measurements.'),
        'derived_reason': ('text', 'Independent derived profile status reason; does not invalidate successful support.'),
    }
    entry = (support if table == 'joint_support.jsonl' else {
        'runs': ('json', 'Independent primary_candidate, check_candidate, candidate and excluded arrays of [start_index, end_index_inclusive, start_offset_px, end_offset_px]; inclusive profile-index runs, not pixel RLE.')
    }).get(column) or shared.get(column)
    if entry is None:
        return None
    return entry[0], entry[1], 'Exact support codes or source-local tail decisions; see method/status fields and object provenance.', 'Null denotes unavailable/not requested; an empty runs array means that particular mask has no entries.'


def _diagnostic_definition(column):
    from .diagnostics import metric_columns, SECTION_DIAGNOSTICS
    original = column.replace('_um2', '_px2').removesuffix('_um') + ('_px' if column.endswith('_um') else '')
    if original not in metric_columns() and column not in SECTION_DIAGNOSTICS and column not in {'source_profile_index','support_status','support_reason','derived_status','derived_reason','policy','width','height','support_counts','retained_count','runs','code_definitions','source','side','source_finite_count','support_lower_px','support_upper_px'}:
        return None
    unit = _unit_of(column)
    if column.endswith(('_count', '_index')):
        unit = 'count'
    if column.endswith(('_candidate', '_excluded')):
        unit = 'flag'
    meaning = column.replace('_', ' ')
    if 'support lower' in meaning or 'support upper' in meaning:
        definition = 'Original continuous pixel-square normal-projection boundary, relative to original centroid; reused unchanged for derived profiles.'
    elif 'source finite count' in meaning:
        definition = 'Finite section count for this source before continuity or tail exclusions; not another source denominator.'
    elif 'cutoff' in meaning:
        definition = 'Tail valley length cutoff from the primary fit (or check fit when primary is absent); check cutoff identifies the low 1.25 Scott or high128-bin sigma2 proposal. Consensus exclusions require both fits.'
    elif 'candidate' in meaning or 'excluded' in meaning:
        definition = 'Independent tail evidence: candidates are the union of fit proposals; exclusions are their stable spatially eligible intersection. Screened exclusion also includes continuity.'
    elif 'joint' in meaning:
        definition = 'Joint-axis evidence: support classification and derived availability are independent. Diagnose preserves original support; either retains both-selected, both retains at-least-one-selected. Original measurements are unchanged. Field: ' + meaning + '.'
    else:
        definition = 'Screened section evidence combines independent continuity/low/high exclusions once, using this source finite values, five retained and at least half finite samples. Field: ' + meaning + '.'
    return unit, definition, 'Exact original-frame support; low Scott/1.25 KDE, high64/128-bin sigma1/2 smoothed histogram consensus; no anatomical inference.', 'Empty means disabled, not requested or unavailable as specified by companion status/reason.'


_EXPLICIT_UNITS = {
    "component_areas_px2_json": "px2",
    "component_areas_um2_json": "um2",
    "source_bbox_json": "coordinate",
    "bbox_extent": "dimensionless",
    "eccentricity": "dimensionless",
    "solidity": "dimensionless",
    "circularity": "dimensionless",
    "pca_anisotropy": "dimensionless",
    "length_axis": "count",
    "width_axis": "count",
    "angle_deg": "degrees",
    "pca_angle_deg": "degrees",
    "axis_1_angle_deg": "degrees",
    "axis_2_angle_deg": "degrees",
    "override_angle_deg": "degrees",
    "score": "number",
    "iscrowd": "flag",
}


def _unit_of(column: str) -> str:
    if column in _EXPLICIT_UNITS:
        return _EXPLICIT_UNITS[column]
    for suffix, unit in (
        ("_px2", "px2"),
        ("_px", "px"),
        ("_um2", "um2"),
        ("_um", "um"),
        ("_json", "json"),
    ):
        if column.endswith(suffix):
            return unit
    if column.endswith("_fraction") or column.endswith("_ratio"):
        return "dimensionless"
    return "text"


def _base_name(column: str) -> str:
    if column in _BASE_DEFINITIONS:
        return column
    name = column.removesuffix("_json")
    for prefix in ("a1_", "a2_", "skeleton_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    for suffix in ("_px2", "_px", "_um2", "_um", "_json", "_deg"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    if name in _BASE_DEFINITIONS:
        return name
    for prefix in ("raw_", "filtered_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    if name in ("axis_1_angle", "axis_2_angle"):
        return "angle"
    if name in ("projection_span_1", "projection_span_2"):
        return "projection_span"
    for prefix in ("centroid", "phase_origin", "endpoint_0", "endpoint_1"):
        if name in (prefix + "_x", prefix + "_y"):
            return prefix
    return name


# --- formatting ------------------------------------------------------------


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return ""
        return format(number, ".17g")
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, (list, tuple, dict)):
        # Structured cells are JSON in the contract, not Python reprs.
        return _json(list(value) if isinstance(value, tuple) else value)
    return str(value)


def _json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=False)


def _scale(value: Any, factor: float | None) -> Any:
    if value is None or factor is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return number * factor
    return None


# --- tables ----------------------------------------------------------------


class MeasurementTables:
    """Parent-owned, fixed-header writers; one buffered image at a time."""

    def __init__(
        self,
        out_dir: Path,
        *,
        skeleton_enabled: bool,
        save_sections: bool = True,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.skeleton_enabled = bool(skeleton_enabled)
        self.save_sections = bool(save_sections)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._metrics_columns = metrics_columns()
        self._physical_columns = physical_columns(base_metric_columns())
        self._section_columns = section_columns()
        self._handles: dict[str, Any] = {}
        self._writers: dict[str, csv.DictWriter] = {}
        self._open(METRICS_FILE, self._metrics_columns)
        if self.save_sections:
            from .diagnostics import SUPPORT_FILE, JOINT_SECTIONS_FILE, JOINT_INTERVALS_FILE, TAIL_RUNS_FILE
            self._open(SECTIONS_FILE, self._section_columns)
            self._open_intervals()
            self._open(JOINT_SECTIONS_FILE, self._section_columns + ('source_profile_index',))
            self._open_jsonl(JOINT_INTERVALS_FILE)
            self._open_jsonl(TAIL_RUNS_FILE)
            self._handles[SUPPORT_FILE] = (self.out_dir / SUPPORT_FILE).open('w+b')
        self._open(AXES_FILE, AXES_COLUMNS)
        if self.skeleton_enabled:
            self._open_jsonl(SKELETON_FILE)
        self._closed = False
        self.close_errors = []
        self.publication = {'tables': {name: {'provisional_committed_rows': 0, 'valid_published_rows': 0,
            'validity': 'pending', 'reason': None} for name in self._handles}, 'images_fully_published': 0}

    def _open(self, name: str, columns: Sequence[str]) -> None:
        handle = (self.out_dir / name).open("w", encoding="utf-8", newline="")
        self._handles[name] = handle
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        self._writers[name] = writer

    def _open_intervals(self) -> None:
        self._handles[INTERVALS_FILE] = (self.out_dir / INTERVALS_FILE).open(
            "w", encoding="utf-8", newline="\n"
        )

    def _open_jsonl(self, name: str) -> None:
        self._handles[name] = (self.out_dir / name).open(
            "w", encoding="utf-8", newline="\n"
        )

    def __enter__(self) -> "MeasurementTables":
        return self

    def __exit__(self, *exc_info) -> None:
        if not self._closed:
            self.close()

    def _write_record(self, name: str, value, *, jsonl: bool = False) -> None:
        state = self.publication['tables'][name]
        try:
            if state['validity'] == 'invalid':
                raise OSError(f'{name}: artifact already invalid')
            if jsonl:
                text = _json(value) + '\n'
                written = self._handles[name].write(text)
                if written != len(text):
                    raise OSError(f'{name}: short write')
            else:
                self._writers[name].writerow(value)
            self._handles[name].flush()
        except BaseException as exc:
            state.update(validity='invalid', valid_published_rows=0, reason=f'write: {type(exc).__name__}: {exc}')
            raise

    def append_image(self, job: ImageJob, result: ImageResult) -> None:
        scale = job.pixel_size_um
        for object_result in result.objects:
            row = self._metric_row(job, object_result)
            self._write_record(METRICS_FILE,
                {name: _fmt(row.get(name)) for name in self._metrics_columns})
            self.publication['tables'][METRICS_FILE]['provisional_committed_rows'] += 1
            if self.save_sections:
                from dataclasses import replace
                from .diagnostics import SUPPORT_FILE, JOINT_SECTIONS_FILE, JOINT_INTERVALS_FILE, TAIL_RUNS_FILE, tail_runs
                from .publication import publish_support
                if object_result.joint and object_result.joint.support_spool:
                    publish_support(self.out_dir, self._handles[SUPPORT_FILE], object_result.joint.support_spool,
                        object_key=object_result.ref.object_key, image_key=job.image_key,
                        width=job.width, height=job.height, joint=object_result.joint,
                        state=self.publication['tables'][SUPPORT_FILE])
                self._append_sections(job, object_result, scale)
                joint = object_result.joint
                if joint and joint.profiles:
                    derived = replace(object_result, profiles=joint.profiles, filters=joint.filters,
                        raw_summaries=joint.raw_summaries, filtered_summaries=joint.filtered_summaries,
                        screens=object_result.joint_screens)
                    self._append_sections(job, derived, scale, sections_file=JOINT_SECTIONS_FILE, intervals_file=JOINT_INTERVALS_FILE)
                for record in tail_runs(object_result):
                    self._write_record(TAIL_RUNS_FILE, record, jsonl=True)
                    self.publication['tables'][TAIL_RUNS_FILE]['provisional_committed_rows'] += 1
            if object_result.status == STATUS_MEASURED and object_result.frame is not None:
                self._write_record(AXES_FILE,
                    {
                        name: _fmt(value)
                        for name, value in self._axes_row(job, object_result).items()
                    }
                )
                self.publication['tables'][AXES_FILE]['provisional_committed_rows'] += 1
            if self.skeleton_enabled and object_result.status == STATUS_MEASURED:
                self._write_skeleton_row(object_result, scale)
                self.publication['tables'][SKELETON_FILE]['provisional_committed_rows'] += 1

        self.publication['images_fully_published'] += 1

    # -- metrics ------------------------------------------------------------
    def _metric_row(self, job: ImageJob, result: ObjectResult) -> dict[str, Any]:
        ref = result.ref
        row: dict[str, Any] = {
            "object_key": ref.object_key,
            "source_id": ref.source_id,
            "image_key": ref.image_key,
            "category_id": ref.category_id,
            "category_name": ref.category_name,
            "annotation_id": ref.annotation_id,
            "label_id": ref.label_id,
            "iscrowd": ref.iscrowd,
            "score": ref.score,
            "geometry_sha256": ref.geometry_sha256,
            "status": result.status,
            "reason_codes_json": list(result.reason_codes),
            "view": job.view,
            "view_source": job.view_source,
            "pixel_size_um": job.pixel_size_um,
            "scale_source": job.scale_source,
            "section_interval_policy": (
                result.profiles[0].section_interval_policy if result.profiles else None
            ),
            "source_area_px2": _source_value(ref.payload, "area"),
            "source_bbox_json": _source_bbox(ref.payload),
        }
        if result.status == STATUS_MEASURED and result.frame is not None:
            mapped = dict(result.metrics)
            for source_name, column in METRIC_COLUMN_ALIASES.items():
                mapped[column] = mapped.pop(source_name, None)
            row.update(mapped)
            self._axis_fields(row, result)
            self._diagnostic_fields(row, result)
        row.update(self._skeleton_fields(result))
        scale = job.pixel_size_um
        for column in self._physical_columns:
            source_name = _source_of_physical(column)
            factor = None
            if scale is not None:
                factor = scale * scale if column.endswith("_um2") else scale
            row[column] = _scale(row.get(source_name), factor)
        row["component_areas_um2_json"] = (
            [
                value * scale * scale
                for value in (row.get("component_areas_px2_json") or [])
            ]
            if scale is not None
            else None
        )
        return row

    def _axis_fields(self, row: dict[str, Any], result: ObjectResult) -> None:
        frame = result.frame
        row["pca_anisotropy"] = frame.pca_anisotropy
        row["orientation_ambiguous"] = frame.orientation_ambiguous
        row["direction_source"] = frame.direction_source
        row["length_axis"] = frame.length_axis
        row["width_axis"] = 3 - frame.length_axis
        for position, axis in enumerate(("a1", "a2")):
            profile = result.profiles[position]
            filters = result.filters[position]
            raw = result.raw_summaries[position]
            filtered = result.filtered_summaries[position]
            scan_vector = frame.vectors_xy[1 - position]
            values = np.asarray(profile.section_length_px, dtype=np.float64)
            finite = int(np.isfinite(values).sum())
            assessable = int(np.asarray(filters.assessable, dtype=bool).sum())
            excluded = int(np.asarray(filters.excluded, dtype=bool).sum())
            retained = finite - excluded
            offsets = np.asarray(profile.offsets_px, dtype=np.float64)
            row.update(
                {
                    f"{axis}_projection_span_px": float(frame.spans_px[position]),
                    f"{axis}_angle_deg": float(
                        (frame.angle_deg + 90.0 * position) % 180.0
                    ),
                    f"{axis}_vector_x": float(frame.vectors_xy[position][0]),
                    f"{axis}_vector_y": float(frame.vectors_xy[position][1]),
                    f"{axis}_scan_vector_x": float(scan_vector[0]),
                    f"{axis}_scan_vector_y": float(scan_vector[1]),
                    f"{axis}_phase_origin_x_px": float(frame.centroid_xy[0]),
                    f"{axis}_phase_origin_y_px": float(frame.centroid_xy[1]),
                    f"{axis}_offset_min_px": float(offsets.min()) if offsets.size else None,
                    f"{axis}_offset_max_px": float(offsets.max()) if offsets.size else None,
                    f"{axis}_sample_count": int(offsets.size),
                    f"{axis}_step_px": float(profile.step_px),
                    f"{axis}_support_span_px": float(profile.support_span_px),
                    f"{axis}_filter_status": (
                        "disabled"
                        if filters.coverage == "disabled"
                        else "enabled"
                    ),
                    f"{axis}_assessment_coverage": filters.coverage,
                    f"{axis}_finite_count": finite,
                    f"{axis}_assessable_count": assessable,
                    f"{axis}_assessment_fraction": (
                        assessable / finite if finite else None
                    ),
                    f"{axis}_unassessable_count": finite - assessable,
                    f"{axis}_candidate_count": int(
                        np.asarray(filters.candidate, dtype=bool).sum()
                    ),
                    f"{axis}_retained_count": retained,
                    f"{axis}_excluded_count": excluded,
                    f"{axis}_long_run_count": int(
                        np.asarray(filters.long_run, dtype=bool).sum()
                    ),
                    f"{axis}_uncertain_count": int(
                        np.asarray(filters.uncertain, dtype=bool).sum()
                    ),
                    f"{axis}_excluded_fraction": (
                        excluded / finite if finite else None
                    ),
                    f"{axis}_long_run_fraction": (
                        int(np.asarray(filters.long_run, dtype=bool).sum()) / finite
                        if finite
                        else None
                    ),
                    f"{axis}_uncertain_fraction": (
                        int(np.asarray(filters.uncertain, dtype=bool).sum()) / finite
                        if finite
                        else None
                    ),
                }
            )
            for kind, summary in (("raw", raw), ("filtered", filtered)):
                self._summary_fields(row, f"{axis}_{kind}", summary)

    def _diagnostic_fields(self, row, result):
        from .diagnostics import tail_fields
        joint = result.joint
        if joint:
            row['section_cross_axis_policy'] = joint.policy
            for key in ('support_status', 'support_reason', 'derived_status', 'derived_reason'):
                row['joint_' + key] = getattr(joint, key)
            counts = joint.support_counts
            for i, name in enumerate(('both_selected', 'axis1_only', 'axis2_only', 'both_secondary')):
                row['joint_' + name + '_px2'] = counts[i] if counts is not None else None
            row['joint_retained_px2'] = joint.retained_count
        for source, profiles, screens in (('', result.profiles, result.screens), ('joint_', joint.profiles if joint else (), result.joint_screens)):
            for i, (profile, screen) in enumerate(zip(profiles, screens)):
                prefix = f'a{i+1}_' + source
                row[prefix+'support_lower_px'] = profile.support_lower_px
                row[prefix+'support_upper_px'] = profile.support_upper_px
                row[prefix+'source_finite_count'] = int(np.isfinite(profile.section_length_px).sum())
                row.update({prefix+key: value for key, value in tail_fields(screen).items()})
                self._summary_fields(row, prefix+'screened', screen.summary)
                if source:
                    self._summary_fields(row, prefix+'raw', joint.raw_summaries[i])
                    self._summary_fields(row, prefix+'filtered', joint.filtered_summaries[i])
        if joint and not joint.profiles:
            for axis in ('a1', 'a2'):
                for kind in ('raw', 'filtered', 'screened'):
                    row[f'{axis}_joint_{kind}_status'] = joint.derived_status
                    row[f'{axis}_joint_{kind}_reason'] = joint.derived_reason

    @staticmethod
    def _summary_fields(row: dict[str, Any], prefix: str, summary: AxisSummary) -> None:
        row[f"{prefix}_status"] = summary.status
        row[f"{prefix}_reason"] = summary.reason
        row[f"{prefix}_count"] = summary.count
        row[f"{prefix}_min_px"] = summary.minimum
        row[f"{prefix}_max_px"] = summary.maximum
        row[f"{prefix}_mean_px"] = summary.mean
        row[f"{prefix}_median_px"] = summary.median
        row[f"{prefix}_min_section_index"] = summary.min_index
        row[f"{prefix}_max_section_index"] = summary.max_index
        row[f"{prefix}_median_section_index"] = summary.median_index

    def _skeleton_fields(self, result: ObjectResult) -> dict[str, Any]:
        skeleton = result.skeleton
        fields: dict[str, Any] = {name: None for name in SKELETON_COLUMNS}
        if skeleton is None:
            return fields
        raw = skeleton.raw
        pruned = skeleton.pruned or {}
        fields.update(
            {
                "skeleton_status": skeleton.status,
                "skeleton_reason": skeleton.reason,
                "skeleton_selected_area_px2": skeleton.selected_component_area_px2,
                "skeleton_ignored_area_px2": skeleton.ignored_area_px2,
                "skeleton_ignored_area_fraction": (
                    skeleton.ignored_area_px2
                    / (skeleton.selected_component_area_px2 + skeleton.ignored_area_px2)
                    if skeleton.selected_component_area_px2
                    + skeleton.ignored_area_px2
                    else None
                ),
                "skeleton_endpoint_count": raw.get("endpoint_count"),
                "skeleton_junction_count": raw.get("junction_count"),
                "skeleton_raw_path_px": raw.get("length_px"),
                "skeleton_raw_chord_px": raw.get("chord_px"),
                "skeleton_raw_ratio": raw.get("path_chord_ratio"),
            }
        )
        if skeleton.pruned is not None:
            fields.update(
                {
                    "skeleton_pruned_status": pruned.get("status"),
                    "skeleton_pruned_reason": pruned.get("reason"),
                    "skeleton_pruned_endpoint_count": pruned.get("endpoint_count"),
                    "skeleton_pruned_junction_count": pruned.get("junction_count"),
                    "skeleton_pruned_path_px": pruned.get("length_px"),
                    "skeleton_pruned_chord_px": pruned.get("chord_px"),
                    "skeleton_pruned_ratio": pruned.get("path_chord_ratio"),
                    "skeleton_removed_branch_count": pruned.get(
                        "removed_branch_count"
                    ),
                    "skeleton_removed_graph_length_px": pruned.get(
                        "removed_graph_length_px"
                    ),
                }
            )
        return fields

    # -- sections -----------------------------------------------------------
    def _append_sections(
        self, job: ImageJob, result: ObjectResult, scale: float | None,
        *, sections_file: str = SECTIONS_FILE, intervals_file: str = INTERVALS_FILE,
    ) -> None:
        if result.frame is None:
            return
        for position, profile in enumerate(result.profiles):
            filters = result.filters[position]
            axis_id = profile.axis_id
            u = result.frame.vectors_xy[axis_id - 1]
            v = result.frame.vectors_xy[2 - axis_id]
            centroid = result.frame.centroid_xy
            for index in range(profile.offsets_px.size):
                intervals = np.asarray(profile.intervals_px[index], dtype=np.float64)
                offset = float(profile.offsets_px[index])
                outer = float(profile.outer_span_px[index])
                occupied = float(profile.occupied_length_px[index])
                selected = float(profile.section_length_px[index])
                longest = float(profile.longest_interval_length_px[index])
                valid = bool(np.isfinite(selected))
                endpoints = profile.endpoints_xy[index]
                gaps = _gaps(intervals)
                row = {
                    "object_key": result.ref.object_key,
                    "axis_id": axis_id,
                    "section_index": index,
                    "offset_px": offset,
                    "section_length_px": selected,
                    "longest_interval_length_px": longest,
                    "outer_span_px": outer,
                    "occupied_length_px": occupied,
                    "interval_count": int(intervals.shape[0]),
                    "gap_length_px": (outer - occupied) if valid else None,
                    "endpoint_0_x_px": endpoints[0, 0] if valid else None,
                    "endpoint_0_y_px": endpoints[0, 1] if valid else None,
                    "endpoint_1_x_px": endpoints[1, 0] if valid else None,
                    "endpoint_1_y_px": endpoints[1, 1] if valid else None,
                    "valid": valid,
                    "reference_count": int(filters.reference_count[index]),
                    "assessable": bool(filters.assessable[index]),
                    "candidate": bool(filters.candidate[index]),
                    "excluded": bool(filters.excluded[index]),
                    "retained": bool(valid and not filters.excluded[index]),
                    "long_run": bool(filters.long_run[index]),
                    "uncertain": bool(filters.uncertain[index]),
                    "local_median_px": float(filters.median_px[index]),
                    "threshold_px": float(filters.threshold_px[index]),
                    "reason_codes_json": list(filters.reasons[index]),
                }
                if position < len(result.screens):
                    from .diagnostics import section_fields
                    row.update(section_fields(result.screens[position], index))
                if sections_file != SECTIONS_FILE:
                    row['source_profile_index'] = index
                for name in self._section_columns:
                    if name.endswith("_um"):
                        source_name = name[: -len("_um")] + "_px"
                        row[name] = _scale(row.get(source_name), scale)
                fields = self._section_columns + (('source_profile_index',) if sections_file != SECTIONS_FILE else ())
                self._write_record(sections_file, {name: _fmt(row.get(name)) for name in fields})
                self.publication['tables'][sections_file]['provisional_committed_rows'] += 1

                intervals_xy = _intervals_xy(intervals, offset, centroid, u, v)
                record = {
                    "object_key": result.ref.object_key,
                    "axis_id": axis_id,
                    "section_index": index,
                    "intervals_t_px": intervals.tolist(),
                    "intervals_xy_px": intervals_xy,
                    "gaps_t_px": gaps.tolist(),
                    "pixel_size_um": scale,
                    "intervals_t_um": (
                        (intervals * scale).tolist() if scale is not None else None
                    ),
                    "intervals_xy_um": (
                        [
                            [
                                [x * scale, y * scale]
                                for x, y in interval
                            ]
                            for interval in intervals_xy
                        ]
                        if scale is not None
                        else None
                    ),
                    "gaps_t_um": (gaps * scale).tolist() if scale is not None else None,
                }
                self._write_record(intervals_file, record, jsonl=True)
                self.publication['tables'][intervals_file]['provisional_committed_rows'] += 1

    # -- axes ---------------------------------------------------------------
    def _axes_row(self, job: ImageJob, result: ObjectResult) -> dict[str, Any]:
        frame = result.frame
        override = (
            float(frame.angle_deg) if frame.direction_source == "override" else None
        )
        return {
            "object_key": result.ref.object_key,
            "image_key": result.ref.image_key,
            "geometry_sha256": result.ref.geometry_sha256,
            "centroid_x_px": float(frame.centroid_xy[0]),
            "centroid_y_px": float(frame.centroid_xy[1]),
            "pca_angle_deg": result.metrics.get("pca_angle_deg"),
            "axis_1_angle_deg": float(frame.angle_deg),
            "axis_2_angle_deg": float((frame.angle_deg + 90.0) % 180.0),
            "projection_span_1_px": float(frame.spans_px[0]),
            "projection_span_2_px": float(frame.spans_px[1]),
            "pca_anisotropy": frame.pca_anisotropy,
            "orientation_ambiguous": frame.orientation_ambiguous,
            "direction_source": frame.direction_source,
            "override_angle_deg": override,
        }

    # -- skeleton -----------------------------------------------------------
    def _write_skeleton_row(
        self, result: ObjectResult, pixel_size_um: float | None
    ) -> None:
        skeleton = result.skeleton
        if skeleton is None:
            return
        record = {
            "object_key": result.ref.object_key,
            "status": skeleton.status,
            "reason": skeleton.reason,
            "selected_component_area_px2": skeleton.selected_component_area_px2,
            "ignored_area_px2": skeleton.ignored_area_px2,
            "nodes_xy_px": skeleton.nodes_xy.tolist(),
            "edges": skeleton.edges.tolist(),
            "branches": [
                {
                    "branch_id": branch["branch_id"],
                    "node_indices": [int(node) for node in branch["node_indices"]],
                    "length_px": float(branch["length_px"]),
                    "length_um": branch.get("length_um"),
                    "removed": bool(branch["removed"]),
                }
                for branch in skeleton.branches
            ],
            "raw": _path_record(skeleton.raw),
            "pruned": _path_record(skeleton.pruned) if skeleton.pruned else None,
            "pixel_size_um": pixel_size_um,
        }
        self._write_record(SKELETON_FILE, _jsonable(record), jsonl=True)

    # -- closing ------------------------------------------------------------
    def close(self) -> tuple[dict[str, Any], ...]:
        if self._closed:
            return ()
        entries = []
        for name, handle in self._handles.items():
            state = self.publication['tables'][name]
            try:
                handle.flush()
            except Exception as exc:
                state.update(validity='invalid', reason=f'flush: {exc}')
                self.close_errors.append({'artifact': name, 'stage': 'flush', 'message': str(exc)})
            try:
                handle.close()
            except Exception as exc:
                state.update(validity='invalid', reason=f'close: {exc}')
                self.close_errors.append({'artifact': name, 'stage': 'close', 'message': str(exc)})
            if state['validity'] == 'invalid':
                state['valid_published_rows'] = 0
                continue
            try:
                entry = _artifact_entry(self.out_dir, self.out_dir / name)
            except Exception as exc:
                state.update(validity='invalid', reason=f'hash: {exc}')
                self.close_errors.append({'artifact': name, 'stage': 'hash', 'message': str(exc)})
                continue
            state.update(validity='valid', valid_published_rows=state['provisional_committed_rows'])
            entries.append(entry)
        self._closed = True
        return tuple(entries)


def _source_value(payload: dict[str, Any], name: str) -> Any:
    value = payload.get(name)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _source_bbox(payload: dict[str, Any]) -> Any:
    value = payload.get("bbox")
    if isinstance(value, list) and len(value) == 4:
        try:
            return [float(item) for item in value]
        except (TypeError, ValueError):
            return None
    return None


def _source_of_physical(column: str) -> str:
    if column.endswith("_um2"):
        return column[: -len("_um2")] + "_px2"
    return column[: -len("_um")] + "_px"


def _gaps(intervals: np.ndarray) -> np.ndarray:
    if intervals.shape[0] < 2:
        return np.empty((0, 2), dtype=np.float64)
    return np.column_stack((intervals[:-1, 1], intervals[1:, 0]))


def _intervals_xy(
    intervals: np.ndarray,
    offset: float,
    centroid: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> list[list[list[float]]]:
    points: list[list[list[float]]] = []
    for start, end in intervals:
        pair = []
        for along in (start, end):
            pair.append(
                [
                    float(centroid[0] + along * u[0] + offset * v[0]),
                    float(centroid[1] + along * u[1] + offset * v[1]),
                ]
            )
        points.append(pair)
    return points


def _path_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": record.get("status"),
        "reason": record.get("reason"),
        "node_indices": [int(node) for node in record.get("node_indices") or []],
        "points_xy_px": record.get("points_xy_px") or [],
        "points_xy_um": record.get("points_xy_um"),
        "length_px": record.get("length_px"),
        "length_um": record.get("length_um"),
        "chord_px": record.get("chord_px"),
        "chord_um": record.get("chord_um"),
        "path_chord_ratio": record.get("path_chord_ratio"),
        "endpoint_count": record.get("endpoint_count"),
        "junction_count": record.get("junction_count"),
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _artifact_entry(out_dir: Path, path: Path, rows: int | None = None) -> dict[str, Any]:
    from .diagnostics import file_digest
    size, digest = file_digest(path)
    entry = {
        "path": Path(path).relative_to(out_dir).as_posix(),
        "sha256": digest,
        "bytes": size,
    }
    if rows is not None:
        entry["rows"] = int(rows)
    return entry


# --- definitions and summaries --------------------------------------------


def write_definitions(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(DEFINITION_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(definition_rows())


PIXEL_SUMMARY_METRICS = (
    "area_px2",
    "perimeter_crofton_px",
    "equivalent_area_diameter_px",
    "eigenvalue_1_px2",
    "eigenvalue_2_px2",
    "ellipse_major_px",
    "ellipse_minor_px",
    "convex_hull_area_px2",
    "feret_max_px",
    "a1_projection_span_px",
    "a2_projection_span_px",
    "a1_raw_min_px",
    "a1_raw_max_px",
    "a1_raw_mean_px",
    "a1_raw_median_px",
    "a2_raw_min_px",
    "a2_raw_max_px",
    "a2_raw_mean_px",
    "a2_raw_median_px",
    "a1_filtered_min_px",
    "a1_filtered_max_px",
    "a1_filtered_mean_px",
    "a1_filtered_median_px",
    "a2_filtered_min_px",
    "a2_filtered_max_px",
    "a2_filtered_mean_px",
    "a2_filtered_median_px",
    "skeleton_raw_path_px",
    "skeleton_raw_chord_px",
    "skeleton_pruned_path_px",
    "skeleton_pruned_chord_px",
    "skeleton_removed_graph_length_px",
)

PIXEL_SUMMARY_METRICS += tuple(
    f'{axis}_{source}{kind}_{stat}_px'
    for axis in ('a1', 'a2')
    for source, kinds in (('', ('screened',)), ('joint_', ('raw', 'filtered', 'screened')))
    for kind in kinds for stat in ('min', 'max', 'mean', 'median')
)

PIXEL_SUMMARY_METRICS += tuple('joint_'+name+'_px2' for name in
    ('both_selected', 'axis1_only', 'axis2_only', 'both_secondary', 'retained'))
PIXEL_SUMMARY_METRICS += tuple(
    f'{axis}_{source}{side}_{cutoff}_px'
    for axis in ('a1', 'a2') for source in ('', 'joint_')
    for side in ('low', 'high') for cutoff in ('cutoff', 'check_cutoff'))

COUNT_SUMMARY_METRICS = tuple(
    f'{axis}_{source}{name}'
    for axis in ('a1', 'a2') for source in ('', 'joint_')
    for name in ('source_finite_count', 'raw_count', 'filtered_count', 'screened_count',
                 'low_candidate_count', 'low_excluded_count', 'high_candidate_count', 'high_excluded_count'))

DIMENSIONLESS_SUMMARY_METRICS = (
    "bbox_extent",
    "eccentricity",
    "solidity",
    "circularity",
    "skeleton_raw_ratio",
    "skeleton_pruned_ratio",
)


def _summary_metric_plan() -> tuple[tuple[str, str], ...]:
    """(metric, unit) pairs: pixel values, their physical copies, dimensionless."""
    plan: list[tuple[str, str]] = [(name, _unit_of(name)) for name in PIXEL_SUMMARY_METRICS]
    for name in PIXEL_SUMMARY_METRICS:
        if name.endswith("_px2"):
            plan.append((name[: -len("_px2")] + "_um2", "um2"))
        elif name.endswith("_px"):
            plan.append((name[: -len("_px")] + "_um", "um"))
    plan.extend((name, "dimensionless") for name in DIMENSIONLESS_SUMMARY_METRICS)
    plan.extend((name, 'count') for name in COUNT_SUMMARY_METRICS)
    return tuple(plan)


def summarize_metrics(
    metrics_path: Path,
    inventory: Sequence[dict[str, Any]],
    selected_image_count: int,
) -> list[dict[str, Any]]:
    """Category-scoped status counters and allowlisted scalar statistics."""
    with Path(metrics_path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        key = (row["source_id"], row["category_id"] or "")
        grouped.setdefault(key, []).append(row)

    plan = _summary_metric_plan()
    summaries: list[dict[str, Any]] = []
    for entry in inventory:
        category_id = entry.get("category_id")
        key = (
            str(entry["source_id"]),
            "" if category_id is None else str(category_id),
        )
        objects = grouped.get(key, [])
        measured = [row for row in objects if row["status"] == STATUS_MEASURED]
        failed = [row for row in objects if row["status"] == STATUS_ERROR]
        unsupported = [
            row for row in objects if row["status"] == STATUS_UNSUPPORTED_CROWD
        ]
        calibrated = [row for row in measured if row["pixel_size_um"]]
        views = Counter(row["view"] for row in measured)
        scales = sorted({row["pixel_size_um"] for row in calibrated})
        annotated_images = len(entry.get("annotated_image_keys") or ())
        coverage = (
            annotated_images / selected_image_count if selected_image_count else None
        )
        base = {
            "source_id": entry["source_id"],
            "category_id": category_id,
            "category_name": entry.get("category_name"),
            "selected_image_count": int(selected_image_count),
            "category_annotated_image_count": annotated_images,
            "missing_annotation_image_count": int(selected_image_count)
            - annotated_images,
            "category_coverage_fraction": coverage,
            "category_annotation_count": int(entry.get("annotation_count") or 0),
            "successful_measurement_object_count": len(measured),
            "failed_object_count": len(failed),
            "unsupported_crowd_count": len(unsupported),
            "calibrated_object_count": len(calibrated),
            "uncalibrated_object_count": len(measured) - len(calibrated),
            "view_counts_json": dict(sorted(views.items())),
            "unknown_view_count": views.get("unknown", 0),
            "mixed_view": len(views) > 1,
            "scale_values_json": scales,
            "mixed_known_scales": len(scales) > 1,
        }
        summaries.append(
            {
                **base,
                "unit": "count",
                "metric": "coverage",
                "count": None,
                "min": None,
                "max": None,
                "mean": None,
                "median": None,
            }
        )
        for metric, unit in plan:
            sample = calibrated if unit in ("um", "um2") else measured
            values = []
            for row in sample:
                if not _summary_method_available(row, metric):
                    continue
                text = row.get(metric, "")
                if text in ("", None):
                    continue
                try:
                    values.append(float(text))
                except ValueError:
                    continue
            statistics = _statistics(values)
            summaries.append(
                {**base, "unit": unit, "metric": metric, **statistics}
            )
    return summaries


def _summary_method_available(row, metric):
    if metric.startswith('skeleton_raw_'):
        return row.get('skeleton_status') == 'available'
    if metric.startswith('skeleton_pruned_'):
        return row.get('skeleton_pruned_status') == 'available'
    if not metric.startswith(('a1_', 'a2_')):
        return True
    for side in ('low', 'high'):
        marker = '_' + side + '_'
        if marker in metric:
            prefix = metric.split(marker, 1)[0] + marker
            return row.get(prefix + 'status') == 'assessable'
    for kind in ('raw', 'filtered', 'screened'):
        marker = '_' + kind + '_'
        if marker in metric:
            prefix = metric.split(marker, 1)[0] + marker
            return row.get(prefix + 'status') == 'available'
    return True


def _statistics(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "min": float(array.min()),
        "max": float(array.max()),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
    }


def write_summary(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(SUMMARY_TABLE_COLUMNS), lineterminator="\n"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({name: _fmt(row.get(name)) for name in SUMMARY_TABLE_COLUMNS})


def build_measure_record(
    prepared: PreparedRun,
    *,
    status: str,
    outcome: str | None,
    started_at: str,
    ended_at: str | None,
    artifacts: Sequence[dict[str, Any]],
    diagnostics: dict[str, Any],
    failure: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize one measurement run; publication belongs to the runtime."""
    if status not in ("running", "completed", "failed", "interrupted"):
        raise ValueError(f"unknown run status: {status!r}")
    from otuformer import __version__
    from otuformer.utils.logging import run_provenance

    options = prepared.options
    effective = {
        "input_images_dir": _jsonable(options.input_images_dir),
        "coco_instances": _jsonable(options.coco_instances),
        "mask_dir": _jsonable(options.mask_dir),
        "mask_kind": options.mask_kind,
        "categories": list(options.categories),
        "section_step_px": options.section_step_px,
        "section_interval_policy": options.section_interval_policy,
        "section_cross_axis_policy": options.section_cross_axis_policy,
        "filter_low_valley_ratio": options.filter_low_valley_ratio,
        "filter_high_valley_ratio": options.filter_high_valley_ratio,
        "section_filter": options.section_filter,
        "filter_window_fraction": options.filter_window_fraction,
        "filter_mad_multiplier": options.filter_mad_multiplier,
        "filter_max_excursion_fraction": options.filter_max_excursion_fraction,
        "axes_file": _jsonable(options.axes_file),
        "pixel_size_um": options.pixel_size_um,
        "calibration_file": _jsonable(options.calibration_file),
        "skeleton_length": bool(options.skeleton_enabled),
        "skeleton_prune_length_px": options.skeleton_prune_length_px,
        "cpus": options.cpus,
        "visualise": options.visualise,
        "save_sections": options.save_sections,
        "overwrite": options.overwrite,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "outcome": outcome,
        "command": "downstream measure",
        "operation": "measure",
        "artifact_type": "geometric_measurement",
        "started_at": started_at,
        "ended_at": ended_at,
        "package": {
            "name": "otuformer",
            "version": __version__,
            "provenance": run_provenance(),
        },
        "dependencies": dict(prepared.dependencies),
        "requested": _jsonable(prepared.requested),
        "effective": effective,
        "roles": {
            "input_mode": "coco" if options.coco_instances is not None else "mask",
            "selected_image_count": prepared.selected_image_count,
            "category_inventory_scope": (
                "all_source_categories" if not options.categories else "filtered"
            ),
        },
        "artifacts": [_jsonable(entry) for entry in artifacts],
        "split": {
            "status": "not_applicable",
            "reason": "measurement uses no data split",
        },
        "held_out_test": {
            "status": "not_applicable",
            "reason": "measurement evaluates no held-out set",
        },
        "task_head": {
            "status": "not_applicable",
            "reason": "no model head is trained or applied",
        },
        "calibration": {
            "batch_pixel_size_um": options.pixel_size_um,
            "calibration_file": _jsonable(options.calibration_file),
            "images_with_file_scale": sum(
                1 for job in prepared.jobs if job.scale_source == "file"
            ),
            "images_with_batch_scale": sum(
                1 for job in prepared.jobs if job.scale_source == "batch"
            ),
            "images_without_scale": sum(
                1 for job in prepared.jobs if job.scale_source == "none"
            ),
            "isotropic": True,
        },
        "thresholds": {
            "section_filter": options.section_filter,
            "window_fraction": options.filter_window_fraction,
            "mad_multiplier": options.filter_mad_multiplier,
            "mad_scale": 1.4826,
            "amplitude_floor_px": 2.0,
            "maximum_excursion_fraction": options.filter_max_excursion_fraction,
            "minimum_reference_sections": 5,
            "minimum_retained_sections": 5,
            "retained_fraction_rule": 0.5,
            "orientation_ambiguous_anisotropy": 0.10,
            "skeleton_prune_length_px": options.skeleton_prune_length_px,
        },
        "coordinate_methods": {
            "pixel_convention": "pixel (row, col) occupies [col, col+1] x [row, row+1]",
            "centroid": "mean of foreground pixel centres",
            "pca": "population covariance of foreground pixel centres",
            "sections": "pixel-square boundary crossings, half-open scan offsets",
            "offset_phase": "k * step from the centroid projection",
            "sampled_gap_semantics": "a sampled empty section splits runs; sub-step gaps do not",
            "skeleton": 'skimage.morphology.skeletonize(method="zhang")',
            "histogram": "display-only: min(64,max(1,n//2)) equal-width bins; constant single bin",
            "joint_support": "exact original foreground-centre lines intersect exposed pixel-square boundaries; half-open crossings; bit-identical query reuse only; one pass original frame",
            "tail_density": "low:512 grid Scott KDE plus 1.25 Scott; high:64/128 equal-width histogram gaussian sigma1/2 bins nearest boundary, prominence max(.03*peak,.5), endpoint maxima; proposal union stable spatial intersection; independent display bins",
            "tail_stability": {"cutoff_range_fraction": 0.05, "jaccard_minimum": 0.95, "peak_prominence": 0.03, "minimum_finite": 20},
            "tail_spatial": {"low_peak_max_fraction": 0.20, "central_bounds_fraction": [0.30, 0.70], "central_candidate_max_fraction": 0.20, "high_cutoff_min_fraction": 0.65, "high_candidate_max_fraction": 0.15, "high_run_max_span_fraction": 0.10},
            "screening": "source-local finite denominator; low central fraction uses finite central-window count; five retained and at least half source finite samples",
            "publication": "1MiB closed-file hashes; worker digest/size spool; flush-before-record-commit; independent artifact close validity",
        },
        "sources": [
            {
                "path": str(snapshot.path),
                "sha256": snapshot.sha256,
                "bytes": int(snapshot.size_bytes),
            }
            for snapshot in prepared.source_snapshots
        ],
        "used_files": [
            {
                "path": str(snapshot.path),
                "sha256": snapshot.sha256,
                "bytes": int(snapshot.size_bytes),
            }
            for snapshot in _used_files(prepared)
        ],
        "source_diagnostics": [
            _issue_record(issue) for issue in prepared.source_diagnostics
        ],
        "diagnostics": _jsonable(diagnostics),
        "failure": _jsonable(failure),
    }


def _used_files(prepared: PreparedRun) -> tuple[Any, ...]:
    seen: dict[str, Any] = {}
    for job in prepared.jobs:
        seen[str(job.snapshot.path)] = job.snapshot
    for snapshot in prepared.source_snapshots:
        seen[str(snapshot.path)] = snapshot
    return tuple(seen[key] for key in sorted(seen))


def _issue_record(issue: ValidationIssue) -> dict[str, Any]:
    return {
        "severity": issue.severity,
        "code": issue.code,
        "message": issue.message,
        "source_id": issue.source_id,
        "reference": issue.reference,
        "image_key": issue.image_key,
        "details": _jsonable(dict(issue.details)),
    }
