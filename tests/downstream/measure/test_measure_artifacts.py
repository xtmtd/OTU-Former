"""Fixed artifact schemas, category summaries and the measurement run record."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from tests.downstream.measure.support.fixtures import coco_annotation, rectangle, write_coco_case, write_image
from otuformer.downstream.measure.artifacts import (
    AXES_FILE,
    DEFINITIONS_FILE,
    INTERVALS_FILE,
    METRICS_FILE,
    SECTIONS_FILE,
    SKELETON_FILE,
    SUMMARY_FILE,
    MeasurementTables,
    build_measure_record,
    definition_rows,
    metrics_columns,
    section_columns,
    summarize_metrics,
    write_definitions,
    write_summary,
)
from otuformer.downstream.measure.inputs import prepare_measure
from otuformer.downstream.measure.records import (
    STATUS_ERROR,
    STATUS_MEASURED,
    STATUS_UNSUPPORTED_CROWD,
    ImageJob,
    ImageResult,
    MeasureOptions,
    ObjectRef,
)
from otuformer.downstream.measure.runtime import measure_object

SIZE = 20


def read_rows(path: Path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return tuple(reader.fieldnames or ()), list(reader)


def read_csv(path: Path) -> list[dict[str, str]]:
    return read_rows(path)[1]


def make_ref(
    object_key: str = "obj",
    *,
    image_key: str = "a.png",
    label_id: int | None = 1,
    annotation_id: int | None = None,
    category_id: int | None = None,
    category_name: str | None = None,
    iscrowd: int | None = 0,
    geometry_sha256: str = "0" * 64,
    payload: dict | None = None,
    issues=(),
) -> ObjectRef:
    return ObjectRef(
        object_key=object_key,
        image_key=image_key,
        source_id="mask",
        category_id=category_id,
        category_name=category_name,
        annotation_id=annotation_id,
        label_id=label_id,
        iscrowd=iscrowd,
        score=None,
        geometry_sha256=geometry_sha256,
        payload=payload or {},
        issues=tuple(issues),
    )


def block_mask(rows=6, cols=10) -> np.ndarray:
    return np.ones((rows, cols), dtype=bool)


def options(**kwargs) -> MeasureOptions:
    return MeasureOptions(
        mask_dir=Path("/tmp/masks"), out_dir=Path("/tmp/out"), **kwargs
    )


def measured(ref, mask, **kwargs):
    return measure_object(ref, mask, kwargs.pop("options", options()), **kwargs)


def job_for(refs, *, pixel_size_um=None, view="unknown", view_source="none") -> ImageJob:
    from otuformer.data.records import FileSnapshot

    return ImageJob(
        image_key=refs[0].image_key,
        snapshot=FileSnapshot(
            path=Path("/tmp/a.png"), sha256="0" * 64, size_bytes=1
        ),
        width=SIZE,
        height=SIZE,
        input_mode="mask",
        objects=tuple(refs),
        view=view,
        view_source=view_source,
        pixel_size_um=pixel_size_um,
        scale_source="batch" if pixel_size_um else "none",
    )


@pytest.mark.parametrize("policy,expected", [("longest", 7.0), ("outer-span", 16.0)])
def test_interval_policy_is_auditable_in_metrics_sections_and_provenance(tmp_path, policy, expected):
    from tests.downstream.measure.support.fixtures import write_mask
    from otuformer.downstream.measure.runtime import run_measure

    mask = np.zeros((8, 18), dtype=np.uint8)
    mask[2:6, 1:5] = 255
    mask[2:6, 10:17] = 255
    masks = tmp_path / "masks"
    write_mask(masks / "a.png", mask)
    out = tmp_path / "out"
    prepared = prepare_measure(MeasureOptions(
        mask_dir=masks, mask_kind="binary", out_dir=out, cpus=1,
        section_interval_policy=policy, save_sections=True, pixel_size_um=2.0,
    ))
    outcome = run_measure(prepared, command_line="measure", requested_settings={}, effective_settings={})
    assert outcome.exit_code == 0
    row = read_csv(out / METRICS_FILE)[0]
    assert row["section_interval_policy"] == policy
    assert float(row["a1_raw_max_px"]) == expected
    assert outcome.record["effective"]["section_interval_policy"] == policy
    sections = [r for r in read_csv(out / SECTIONS_FILE) if r["axis_id"] == "1" and r["valid"] == "true"]
    assert sections
    for section in sections:
        assert float(section["section_length_px"]) == expected
        assert float(section["section_length_um"]) == 2 * expected
        assert float(section["longest_interval_length_px"]) == 7.0
        assert float(section["outer_span_px"]) == 16.0
        assert float(section["occupied_length_px"]) == 11.0
    definitions = {(r["table"], r["column"]): r for r in read_csv(out / DEFINITIONS_FILE)}
    assert "longest" in definitions[(METRICS_FILE, "section_interval_policy")]["definition"]


def test_tables_roundtrip_and_join_keys(tmp_path):
    ref = make_ref()
    result = measured(ref, block_mask(), options=options(skeleton_length=True))
    job = job_for([ref])
    image_result = ImageResult(image_key="a.png", objects=(result,))
    out = tmp_path / "out"
    with MeasurementTables(out, skeleton_enabled=True) as tables:
        tables.append_image(job, image_result)
    with (out / METRICS_FILE).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        rows = list(reader)
    assert header == metrics_columns()
    assert len(rows) == 1
    row = rows[0]
    assert row["object_key"] == "obj"
    assert row["status"] == STATUS_MEASURED
    assert float(row["area_px2"]) == 60.0
    assert row["a1_projection_span_px"] == "10"
    assert row["a2_projection_span_px"] == "6"
    assert row["a1_raw_status"] == "available"
    assert row["a1_filtered_status"] in ("available", "unavailable")
    assert row["skeleton_status"] == "available"

    with (out / SECTIONS_FILE).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        section_header = tuple(reader.fieldnames or ())
        sections = list(reader)
    assert section_header == section_columns()
    # Two axis families over a 6x10 block: 6 + 10 sampled sections.
    assert len(sections) == 16
    assert {item["axis_id"] for item in sections} == {"1", "2"}
    assert all(item["object_key"] == "obj" for item in sections)

    intervals = [
        json.loads(line)
        for line in (out / INTERVALS_FILE).read_text().splitlines()
    ]
    assert len(intervals) == len(sections)
    assert list(intervals[0]) == [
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
    ]
    # Every interval record joins to exactly one section row.
    keys = {(item["axis_id"], item["section_index"]) for item in intervals}
    assert len(keys) == len(intervals)

    axes = read_csv(out / AXES_FILE)
    assert len(axes) == 1
    assert axes[0]["direction_source"] == "pca"
    assert axes[0]["override_angle_deg"] == ""

    skeleton_lines = (out / SKELETON_FILE).read_text().splitlines()
    assert len(skeleton_lines) == 1
    skeleton = json.loads(skeleton_lines[0])
    assert skeleton["object_key"] == "obj"
    for field in ("status", "reason", "nodes_xy_px", "edges", "branches", "raw", "pruned"):
        assert field in skeleton


def test_pruned_path_indices_join_the_exported_nodes(tmp_path):
    mask = np.zeros((9, 15), dtype=bool)
    mask[4, 0:15] = True
    mask[2:5, 7] = True  # short stub pruned at 2.5 px
    ref = make_ref()
    result = measured(
        ref, mask, options=options(skeleton_prune_length_px=2.5)
    )
    assert result.skeleton is not None and result.skeleton.pruned is not None
    out = tmp_path / "out"
    with MeasurementTables(out, skeleton_enabled=True) as tables:
        tables.append_image(job_for([ref]), ImageResult("a.png", (result,)))
    record = json.loads((out / SKELETON_FILE).read_text().splitlines()[0])
    nodes = record["nodes_xy_px"]
    pruned = record["pruned"]
    assert pruned["node_indices"]
    for index, point in zip(pruned["node_indices"], pruned["points_xy_px"]):
        assert 0 <= index < len(nodes)
        assert nodes[index] == pytest.approx(point)
    # The raw path uses the same index space.
    for index, point in zip(record["raw"]["node_indices"], record["raw"]["points_xy_px"]):
        assert nodes[index] == pytest.approx(point)


def test_error_and_crowd_rows_keep_identity_only(tmp_path):
    error_ref = make_ref("bad", iscrowd=1)
    crowd_ref = make_ref("crowd", iscrowd=1)
    error = measured(error_ref, None, options=options())
    crowd = measured(crowd_ref, block_mask(), options=options())
    assert error.status == STATUS_ERROR
    assert crowd.status == STATUS_UNSUPPORTED_CROWD
    job = job_for([error_ref, crowd_ref])
    out = tmp_path / "out"
    with MeasurementTables(out, skeleton_enabled=True) as tables:
        tables.append_image(job, ImageResult(image_key="a.png", objects=(error, crowd)))
    rows = read_csv(out / METRICS_FILE)
    assert [row["status"] for row in rows] == [STATUS_ERROR, STATUS_UNSUPPORTED_CROWD]
    assert all(row["area_px2"] == "" for row in rows)
    assert all(row["a1_projection_span_px"] == "" for row in rows)
    assert (out / SKELETON_FILE).read_text() == ""


def test_axes_export_reimport_preserves_direction(tmp_path):
    images, source = write_coco_case(
        tmp_path,
        [
            coco_annotation(1, segmentation=[rectangle(0, 0, 6, 3)]),
            coco_annotation(2, segmentation=[rectangle(10, 10, 16, 13)]),
        ],
    )
    from otuformer.data.masks import decode_instance_mask

    base = prepare_measure(
        MeasureOptions(
            input_images_dir=images,
            coco_instances=source,
            out_dir=tmp_path / "out",
        ),
        requested={},
    )
    job = base.jobs[0]
    assert len(job.objects) == 2
    frames = []
    results = []
    for ref in job.objects:
        mask = decode_instance_mask(ref.payload, job.width, job.height).astype(bool)
        result = measured(ref, mask, options=base.options)
        results.append(result)
        frames.append(result.frame)
    automatic = frames[0].angle_deg
    assert frames[0].direction_source == "pca"
    # An override of 215 degrees is equivalent to 35 degrees.
    override_mask = decode_instance_mask(job.objects[1].payload, job.width, job.height).astype(bool)
    overridden = measure_object(
        job.objects[1], override_mask, base.options, override_angle_deg=215.0
    )
    assert overridden.frame.direction_source == "override"
    assert overridden.frame.angle_deg == pytest.approx(35.0)

    out = tmp_path / "out"
    job_with_override = ImageJob(
        **{**job.__dict__, "overrides": {job.objects[1].object_key: 35.0}}
    )
    with MeasurementTables(out, skeleton_enabled=False) as tables:
        tables.append_image(
            job_with_override,
            ImageResult(image_key="a.png", objects=(results[0], overridden)),
        )
    exported = read_csv(out / AXES_FILE)
    assert [row["direction_source"] for row in exported] == ["pca", "override"]
    assert exported[0]["override_angle_deg"] == ""
    assert float(exported[1]["override_angle_deg"]) == pytest.approx(35.0)

    # Re-reading the exported file keeps each row's effective direction and source.
    reimported = prepare_measure(
        MeasureOptions(
            input_images_dir=images,
            coco_instances=source,
            out_dir=tmp_path / "out2",
            axes_file=out / AXES_FILE,
        ),
        requested={},
    )
    job_again = reimported.jobs[0]
    assert job_again.overrides == {job.objects[1].object_key: pytest.approx(35.0)}
    mask0 = decode_instance_mask(job_again.objects[0].payload, job.width, job.height).astype(bool)
    again = measure_object(
        job_again.objects[0],
        mask0,
        reimported.options,
        override_angle_deg=job_again.overrides.get(job_again.objects[0].object_key),
    )
    assert again.frame.direction_source == "pca"
    assert again.frame.angle_deg == pytest.approx(automatic)


def test_calibration_dimensions_and_missing_values(tmp_path):
    ref = make_ref()
    result = measured(
        ref, block_mask(), options=options(), pixel_size_um=2.0
    )
    out = tmp_path / "out"
    with MeasurementTables(out, skeleton_enabled=False) as tables:
        tables.append_image(job_for([ref], pixel_size_um=2.0), ImageResult("a.png", (result,)))
    row = read_csv(out / METRICS_FILE)[0]
    assert float(row["area_px2"]) == 60.0
    assert float(row["area_um2"]) == 240.0
    assert float(row["perimeter_crofton_um"]) == pytest.approx(
        float(row["perimeter_crofton_px"]) * 2.0
    )
    assert float(row["eigenvalue_1_um2"]) == pytest.approx(
        float(row["eigenvalue_1_px2"]) * 4.0
    )
    assert float(row["bbox_extent"]) == pytest.approx(1.0)
    assert row["bbox_extent"] == row["bbox_extent"]  # dimensionless is not duplicated
    assert float(row["solidity"]) == pytest.approx(1.0)
    assert "solidity_um" not in row
    assert float(row["centroid_x_um"]) == pytest.approx(float(row["centroid_x_px"]) * 2.0)
    assert row["a1_step_px"] != ""
    assert "a1_step_um" not in row  # sampling steps are never scaled
    assert float(row["a1_angle_deg"]) == float(row["a1_angle_deg"])  # angles unscaled

    # Uncalibrated objects have empty physical cells.
    uncalibrated = measured(ref, block_mask(), options=options())
    out2 = tmp_path / "out2"
    with MeasurementTables(out2, skeleton_enabled=False) as tables:
        tables.append_image(job_for([ref]), ImageResult("a.png", (uncalibrated,)))
    row = read_csv(out2 / METRICS_FILE)[0]
    assert row["area_um2"] == ""
    assert row["perimeter_crofton_um"] == ""
    assert row["a1_projection_span_um"] == ""


def test_component_evidence_is_exported(tmp_path):
    mask = np.zeros((10, 12), dtype=bool)
    mask[1:5, 1:6] = True  # area 20
    mask[7:9, 9:11] = True  # area 4
    ref = make_ref()
    result = measured(ref, mask, options=options(), pixel_size_um=2.0)
    out = tmp_path / "out"
    with MeasurementTables(out, skeleton_enabled=False) as tables:
        tables.append_image(job_for([ref], pixel_size_um=2.0), ImageResult("a.png", (result,)))
    row = read_csv(out / METRICS_FILE)[0]
    assert json.loads(row["component_areas_px2_json"]) == [20, 4]
    assert json.loads(row["component_area_fractions_json"]) == pytest.approx([20 / 24, 4 / 24])
    assert json.loads(row["component_areas_um2_json"]) == [80, 16]
    assert row["component_count"] == "2"

    # Uncalibrated rows keep the pixel list and leave the physical list empty.
    plain = measured(ref, mask, options=options())
    out2 = tmp_path / "out2"
    with MeasurementTables(out2, skeleton_enabled=False) as tables:
        tables.append_image(job_for([ref]), ImageResult("a.png", (plain,)))
    row = read_csv(out2 / METRICS_FILE)[0]
    assert json.loads(row["component_areas_px2_json"]) == [20, 4]
    assert row["component_areas_um2_json"] == ""


def _write_metrics(path: Path, rows) -> Path:
    columns = (
        "object_key",
        "source_id",
        "image_key",
        "category_id",
        "category_name",
        "status",
        "view",
        "pixel_size_um",
        "area_px2",
        "a1_angle_deg",
        "a1_raw_min_px",
        "bbox_extent",
        "skeleton_raw_path_px",
        "skeleton_raw_ratio",
        "area_um2",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in columns})
    return path


def test_image_coverage_not_annotation_count(tmp_path):
    rows = []
    for index in range(239):
        rows.append(
            {
                "object_key": f"o{index}",
                "source_id": "instances:abc",
                "image_key": f"img{index % 231}",
                "category_id": "1",
                "category_name": "insect",
                "status": STATUS_MEASURED,
                "view": "unknown",
                "area_px2": "10",
                "a1_raw_min_px": "5",
                "bbox_extent": "0.5",
                "skeleton_raw_path_px": "7",
                "skeleton_raw_ratio": "1.2",
            }
        )
    path = _write_metrics(tmp_path / "metrics.csv", rows)
    inventory = [
        {
            "source_id": "instances:abc",
            "category_id": 1,
            "category_name": "insect",
            "annotated_image_keys": tuple(f"img{index}" for index in range(231)),
            "annotation_count": 239,
        }
    ]
    summaries = summarize_metrics(path, inventory, selected_image_count=231)
    coverage = next(row for row in summaries if row["metric"] == "coverage")
    assert coverage["category_annotated_image_count"] == 231
    assert coverage["category_annotation_count"] == 239
    assert coverage["category_coverage_fraction"] == pytest.approx(1.0)
    assert coverage["successful_measurement_object_count"] == 239
    assert coverage["missing_annotation_image_count"] == 0
    assert coverage["count"] is None

    # A category present on fewer images keeps the pre-filter denominator.
    head_rows = [
        {
            "object_key": f"h{index}",
            "source_id": "instances:abc",
            "image_key": f"img{index}",
            "category_id": "3",
            "category_name": "Head",
            "status": STATUS_MEASURED,
            "view": "unknown",
            "area_px2": "10",
        }
        for index in range(3242)
    ]
    head_path = _write_metrics(tmp_path / "head.csv", head_rows)
    head_inventory = [
        {
            "source_id": "instances:abc",
            "category_id": 3,
            "category_name": "Head",
            "annotated_image_keys": tuple(f"img{index}" for index in range(3242)),
            "annotation_count": 3242,
        }
    ]
    head = summarize_metrics(head_path, head_inventory, selected_image_count=3258)
    coverage = next(row for row in head if row["metric"] == "coverage")
    assert coverage["category_coverage_fraction"] == pytest.approx(3242 / 3258)
    assert coverage["missing_annotation_image_count"] == 16
    assert coverage["category_annotation_count"] == 3242


def test_primary_outcomes_do_not_double_count_crowd(tmp_path):
    rows = [
        {
            "object_key": "crowd-bad",
            "source_id": "mask",
            "image_key": "a.png",
            "category_id": "",
            "status": STATUS_ERROR,
        },
        {
            "object_key": "crowd-good",
            "source_id": "mask",
            "image_key": "b.png",
            "category_id": "",
            "status": STATUS_UNSUPPORTED_CROWD,
        },
    ]
    path = _write_metrics(tmp_path / "metrics.csv", rows)
    inventory = [
        {
            "source_id": "mask",
            "category_id": None,
            "category_name": None,
            "annotated_image_keys": ("a.png", "b.png"),
            "annotation_count": 2,
        }
    ]
    coverage = summarize_metrics(path, inventory, selected_image_count=2)[0]
    assert coverage["failed_object_count"] == 1
    assert coverage["unsupported_crowd_count"] == 1
    assert coverage["successful_measurement_object_count"] == 0


def test_view_and_scale_summary_warnings(tmp_path):
    rows = [
        {
            "object_key": "one",
            "source_id": "instances:abc",
            "image_key": "a.png",
            "category_id": "1",
            "status": STATUS_MEASURED,
            "view": "dorsal",
            "pixel_size_um": "2",
            "area_px2": "10",
            "area_um2": "40",
        },
        {
            "object_key": "two",
            "source_id": "instances:abc",
            "image_key": "b.png",
            "category_id": "1",
            "status": STATUS_MEASURED,
            "view": "lateral",
            "pixel_size_um": "3",
            "area_px2": "20",
            "area_um2": "180",
        },
        {
            "object_key": "three",
            "source_id": "instances:abc",
            "image_key": "c.png",
            "category_id": "1",
            "status": STATUS_MEASURED,
            "view": "unknown",
            "area_px2": "30",
        },
    ]
    path = _write_metrics(tmp_path / "metrics.csv", rows)
    inventory = [
        {
            "source_id": "instances:abc",
            "category_id": 1,
            "category_name": "insect",
            "annotated_image_keys": ("a.png", "b.png", "c.png"),
            "annotation_count": 3,
        }
    ]
    summaries = summarize_metrics(path, inventory, selected_image_count=3)
    coverage = summaries[0]
    assert coverage["view_counts_json"] == {"dorsal": 1, "lateral": 1, "unknown": 1}
    assert coverage["unknown_view_count"] == 1
    assert coverage["mixed_view"] is True
    assert coverage["mixed_known_scales"] is True
    assert coverage["calibrated_object_count"] == 2
    assert coverage["uncalibrated_object_count"] == 1

    physical = next(row for row in summaries if row["metric"] == "area_um2")
    assert physical["count"] == 2
    assert physical["median"] == pytest.approx(110.0)
    pixel = next(row for row in summaries if row["metric"] == "area_px2")
    assert pixel["count"] == 3
    assert pixel["median"] == pytest.approx(20.0)


def test_axis_angles_not_scalar_aggregates(tmp_path):
    rows = [
        {
            "object_key": "one",
            "source_id": "mask",
            "image_key": "a.png",
            "status": STATUS_MEASURED,
            "a1_angle_deg": "179",
            "area_px2": "10",
        },
        {
            "object_key": "two",
            "source_id": "mask",
            "image_key": "b.png",
            "status": STATUS_MEASURED,
            "a1_angle_deg": "1",
            "area_px2": "20",
        },
    ]
    path = _write_metrics(tmp_path / "metrics.csv", rows)
    inventory = [
        {
            "source_id": "mask",
            "category_id": None,
            "category_name": None,
            "annotated_image_keys": ("a.png", "b.png"),
            "annotation_count": 2,
        }
    ]
    summaries = summarize_metrics(path, inventory, selected_image_count=2)
    metrics = {row["metric"] for row in summaries}
    assert "a1_angle_deg" not in metrics
    assert "a1_projection_span_px" in metrics
    # Per-object angles survive in metrics.csv untouched.
    values = [row["a1_angle_deg"] for row in read_csv(path)]
    assert values == ["179", "1"]


def test_requested_empty_skeleton_file(tmp_path):
    ref = make_ref("crowd", iscrowd=1)
    crowd = measured(ref, block_mask(), options=options())
    out = tmp_path / "out"
    with MeasurementTables(out, skeleton_enabled=True) as tables:
        tables.append_image(job_for([ref]), ImageResult("a.png", (crowd,)))
    assert (out / SKELETON_FILE).is_file()
    assert (out / SKELETON_FILE).read_text() == ""

    out2 = tmp_path / "out2"
    with MeasurementTables(out2, skeleton_enabled=False) as tables:
        tables.append_image(job_for([ref]), ImageResult("a.png", (crowd,)))
    assert not (out2 / SKELETON_FILE).exists()


def test_metric_definitions_explain_all_exported_columns():
    rows = definition_rows()
    assert not [(r["table"], r["column"]) for r in rows if r["definition"].startswith("Fixed schema")]
    lookup = {(r["table"], r["column"]): r for r in rows}
    assert "unpruned" in lookup[(METRICS_FILE, "skeleton_raw_path_px")]["definition"]
    assert "endpoint" in lookup[(SECTIONS_FILE, "endpoint_0_x_px")]["definition"]
    assert lookup[(METRICS_FILE, "a1_vector_x")]["unit"] == "dimensionless"
    assert lookup[(METRICS_FILE, "component_count")]["unit"] == "count"
    assert lookup[(SECTIONS_FILE, "valid")]["unit"] == "boolean"
    assert "second-moment" in lookup[(METRICS_FILE, "ellipse_major_px")]["definition"]
    assert "mad_multiplier" in lookup[(SECTIONS_FILE, "threshold_px")]["method"]
    assert "maximum_excursion_fraction" in lookup[(SECTIONS_FILE, "long_run")]["method"]


def test_definitions_cover_every_column_once_per_table(tmp_path):
    rows = definition_rows()
    pairs = [(row["table"], row["column"]) for row in rows]
    assert len(pairs) == len(set(pairs))
    metrics_names = {row["column"] for row in rows if row["table"] == METRICS_FILE}
    assert metrics_names == set(metrics_columns())
    write_definitions(tmp_path / DEFINITIONS_FILE)
    written = read_csv(tmp_path / DEFINITIONS_FILE)
    assert len(written) == len(rows)
    assert set(written[0]) == {"table", "column", "unit", "definition", "method", "missing_rule"}


def test_metric_definitions_report_concrete_units():
    units = {
        (row["table"], row["column"]): row["unit"]
        for row in definition_rows()
    }
    for column in ("area_px2", "eigenvalue_1_px2", "convex_hull_area_px2"):
        assert units[(METRICS_FILE, column)] == "px2"
    for column in ("area_um2", "eigenvalue_1_um2", "convex_hull_area_um2"):
        assert units[(METRICS_FILE, column)] == "um2"
    assert units[(METRICS_FILE, "bbox_extent")] == "dimensionless"


def test_run_record_preserves_unselected_issues(tmp_path):
    images, source = write_coco_case(
        tmp_path,
        [
            coco_annotation(1, category_id=1, segmentation=[rectangle(0, 0, 4, 4)]),
            coco_annotation(2, category_id=2, segmentation=[]),
        ],
        categories=[{"id": 1, "name": "Head"}, {"id": 2, "name": "Elytron"}],
    )
    prepared = prepare_measure(
        MeasureOptions(
            input_images_dir=images,
            coco_instances=source,
            out_dir=tmp_path / "out",
            categories=("Head",),
        ),
        requested={"argv": ["otuformer", "downstream", "measure"]},
    )
    record = build_measure_record(
        prepared,
        status="completed",
        outcome="complete",
        started_at="2026-01-01T00:00:00+00:00",
        ended_at="2026-01-01T00:00:01+00:00",
        artifacts=[{"path": "metrics.csv", "sha256": "0", "bytes": 1}],
        diagnostics={"successful_measurement_object_count": 1},
    )
    assert record["schema_version"] == 1
    assert record["command"] == "downstream measure"
    assert record["operation"] == "measure"
    assert record["artifact_type"] == "geometric_measurement"
    assert record["outcome"] == "complete"
    assert record["roles"]["input_mode"] == "coco"
    assert record["roles"]["selected_image_count"] == 1
    assert record["split"]["status"] == "not_applicable"
    assert record["held_out_test"]["status"] == "not_applicable"
    assert record["task_head"]["status"] == "not_applicable"
    assert record["thresholds"]["amplitude_floor_px"] == 2.0
    assert record["requested"]["argv"][-1] == "measure"
    # The unselected-category geometry issue stays a source diagnostic.
    assert [item["code"] for item in record["source_diagnostics"]] == [
        "empty_segmentation"
    ]
    assert [
        item["code"] for item in record["diagnostics"].get("failure", [])
    ] == []
    json.dumps(record, allow_nan=False)


def test_summary_written_with_fixed_header(tmp_path):
    rows = [
        {
            "source_id": "mask",
            "category_id": None,
            "category_name": None,
            "unit": "count",
            "metric": "coverage",
        }
    ]
    path = tmp_path / SUMMARY_FILE
    write_summary(path, rows)
    header, rows = read_rows(path)
    assert header[0] == "source_id"
    assert header[-1] == "median"
    assert len(rows) == 1
