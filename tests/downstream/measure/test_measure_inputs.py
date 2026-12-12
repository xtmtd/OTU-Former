"""Validated inputs, object identities and physical metadata for measurement."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tests.downstream.measure.support.fixtures import (
    coco_annotation,
    coco_source,
    rectangle,
    write_csv,
    write_coco_case,
    write_image,
    write_json,
    write_mask,
)
from otuformer.downstream.measure.inputs import (
    MeasureInputError,
    decode_job,
    prepare_measure,
)
from otuformer.downstream.measure.records import MeasureOptions


def mask_options(mask_dir: Path, out_dir: Path, **kwargs) -> MeasureOptions:
    return MeasureOptions(mask_dir=mask_dir, out_dir=out_dir, **kwargs)


def coco_options(images: Path, source: Path, out: Path, **kwargs) -> MeasureOptions:
    return MeasureOptions(
        input_images_dir=images, coco_instances=source, out_dir=out, **kwargs
    )


@pytest.mark.parametrize("text", [
    "object_key,image_key,geometry_sha256,override_angle_deg\nobj,a.png,hash\n",
    "object_key,image_key,geometry_sha256,override_angle_deg\nobj,a.png,hash,,extra\n",
    "object_key,image_key,geometry_sha256,override_angle_deg,override_angle_deg\nobj,a.png,hash,,25\n",
])
def test_correction_csv_rejects_ambiguous_rows(tmp_path, text):
    from otuformer.downstream.measure.inputs import _read_axes_rows

    path = tmp_path / "axes.csv"
    path.write_text(text)
    with pytest.raises(MeasureInputError, match="column|cell"):
        _read_axes_rows(path)


def test_correction_csv_normalizes_header_whitespace(tmp_path):
    from otuformer.downstream.measure.inputs import _read_axes_rows

    path = tmp_path / "axes.csv"
    path.write_text(" object_key ,image_key,geometry_sha256,override_angle_deg\nobj,a.png,hash,25\n")
    assert _read_axes_rows(path)["obj"]["override_angle_deg"] == "25"


def test_calibration_snapshot_matches_consumed_bytes(tmp_path, monkeypatch):
    import hashlib
    from otuformer.downstream.measure import inputs

    masks = tmp_path / "masks"
    write_mask(masks / "a.png", np.ones((4, 6), dtype=np.uint8))
    calibration = tmp_path / "scale.csv"
    original = b"image_key,pixel_size_um\na.png,2\n"
    calibration.write_bytes(original)
    read_calibration = inputs._read_calibration

    def mutate_after_read(*args, **kwargs):
        rows = read_calibration(*args, **kwargs)
        calibration.write_text("image_key,pixel_size_um\na.png,3\n")
        return rows

    monkeypatch.setattr(inputs, "_read_calibration", mutate_after_read)
    prepared = prepare_measure(mask_options(
        masks, tmp_path / "out", mask_kind="binary", calibration_file=calibration,
    ))
    assert prepared.jobs[0].pixel_size_um == 2.0
    snapshot = next(s for s in prepared.source_snapshots if s.path == calibration)
    assert snapshot.sha256 == hashlib.sha256(original).hexdigest()
    from otuformer.downstream.measure.runtime import run_measure
    with pytest.raises(MeasureInputError, match="input changed after preflight"):
        run_measure(prepared, command_line="measure", requested_settings={}, effective_settings={})
    assert not (tmp_path / "out").exists()


def test_png_encodings_and_recursive_ids(tmp_path):
    masks = tmp_path / "masks"
    binary_unity = np.zeros((6, 6), dtype=np.uint8)
    binary_unity[1:4, 1:4] = 1
    write_mask(masks / "a" / "same.png", binary_unity)

    binary_full = np.zeros((6, 6), dtype=np.uint8)
    binary_full[0:2, 0:2] = 255
    write_mask(masks / "b" / "same.png", binary_full)

    # One label twice: both disconnected regions stay in that one object.
    labels = np.zeros((6, 6), dtype=np.uint8)
    labels[0:2, 0:2] = 1
    labels[4:6, 4:6] = 1
    labels[2:3, 2:3] = 2
    write_mask(masks / "c.png", labels)

    wide = np.zeros((6, 6), dtype=np.uint16)
    wide[0:2, 0:2] = 300
    wide[3:4, 3:4] = 7
    write_mask(masks / "d.png", wide)

    rgba = np.zeros((6, 6, 4), dtype=np.uint8)
    rgba[..., 0] = 200
    rgba[..., 3] = 255
    rgba[0:2, 0:2, 3] = 0
    write_mask(masks / "e.png", rgba)

    prepared = prepare_measure(
        mask_options(masks, tmp_path / "out", mask_kind="alpha"), requested={}
    )
    alpha = {job.image_key: job for job in prepared.jobs}["e.png"]
    (ref, decoded), = decode_job(alpha)
    assert ref.label_id == 1
    assert decoded.sum() == 32

    prepared = prepare_measure(
        mask_options(masks, tmp_path / "out", mask_kind="binary"), requested={}
    )
    by_key = {job.image_key: job for job in prepared.jobs}
    assert sorted(by_key) == ["a/same.png", "b/same.png", "c.png", "d.png", "e.png"]
    # Identical basenames in different directories are distinct object keys.
    keys = {obj.object_key for job in prepared.jobs for obj in job.objects}
    assert len(keys) == len({tuple(sorted(key.split('"'))) for key in keys})

    (unity_ref, unity_mask), = decode_job(by_key["a/same.png"])
    assert unity_ref.label_id == 1 and unity_mask.sum() == 9
    (full_ref, full_mask), = decode_job(by_key["b/same.png"])
    assert full_mask.sum() == 4

    # Label mode keeps the disconnected same-label regions in one object.
    label_options = dataclasses.replace(
        mask_options(masks, tmp_path / "out"), mask_kind="labels"
    )
    prepared = prepare_measure(label_options, requested={})
    by_key = {job.image_key: job for job in prepared.jobs}
    labels_job = by_key["c.png"]
    assert [obj.label_id for obj in labels_job.objects] == [1, 2]
    decoded = {obj.label_id: mask for obj, mask in decode_job(labels_job)}
    assert decoded[1].sum() == 8
    assert decoded[2].sum() == 1
    wide_job = by_key["d.png"]
    assert [obj.label_id for obj in wide_job.objects] == [7, 300]

    # A different file name for the alpha payload is not the same geometry.
    geometries = [obj.geometry_sha256 for job in prepared.jobs for obj in job.objects]
    assert len(set(geometries)) == len(geometries) == 7


def test_alpha_is_the_default_mask_encoding(tmp_path):
    masks = tmp_path / "cutouts"
    rgba = np.zeros((5, 7, 4), dtype=np.uint8)
    rgba[1:4, 2:6, 3] = 255  # 0/255 hard alpha
    write_mask(masks / "cutout.png", rgba)
    prepared = prepare_measure(
        MeasureOptions(mask_dir=masks, out_dir=tmp_path / "out"), requested={}
    )
    job = prepared.jobs[0]
    assert job.objects[0].payload["mask_kind"] == "alpha"
    (ref, mask), = decode_job(job)
    assert mask is not None and mask.sum() == 12
    assert ref.issues == ()

    # A grayscale mask under the alpha default is a local, actionable error.
    grayscale = tmp_path / "gray"
    gray = np.zeros((4, 4), dtype=np.uint8)
    gray[1:3, 1:3] = 1
    write_mask(grayscale / "m.png", gray)
    ready = prepare_measure(
        MeasureOptions(mask_dir=grayscale, out_dir=tmp_path / "out2"), requested={}
    )
    reason = ready.jobs[0].objects[0].issues[0]
    assert reason.code == "unsupported_mask_mode"
    assert "--mask-kind binary" in reason.message


def test_malformed_mask_files_stay_local(tmp_path):
    masks = tmp_path / "masks"
    masks.mkdir()
    write_image(masks / "bad.png")
    prepared = prepare_measure(mask_options(masks, tmp_path / "out"), requested={})
    job = prepared.jobs[0]
    assert [obj.label_id for obj in job.objects] == [1]
    assert [issue.code for issue in job.objects[0].issues] == ["unsupported_mask_mode"]
    (ref, mask), = decode_job(job)
    assert mask is None and ref.issues


@pytest.mark.parametrize("payload", ["rgb", "palette", "soft", "jpeg"])
def test_rejected_mask_encodings(tmp_path, payload):
    masks = tmp_path / "masks"
    masks.mkdir()
    if payload == "rgb":
        write_image(masks / "bad.png")
        expected = "unsupported_mask_mode"
    elif payload == "palette":
        image = Image.new("P", (4, 4))
        image.putpalette([0, 0, 0, 255, 255, 255] + [0, 0, 0] * 254)
        image.save(masks / "bad.png")
        expected = "unsupported_mask_mode"
    elif payload == "soft":
        soft = np.zeros((4, 4, 4), dtype=np.uint8)
        soft[..., 3] = 128
        write_mask(masks / "bad.png", soft)
        expected = "nonbinary_alpha"
    else:
        write_image(masks / "bad.jpg")
        expected = "unsupported_mask_format"
    kind = "alpha" if payload == "soft" else "binary"
    if payload == "jpeg":
        with pytest.raises(MeasureInputError) as excinfo:
            prepare_measure(
                mask_options(masks, tmp_path / "out", mask_kind=kind), requested={}
            )
        assert excinfo.value.code == expected
        return
    # A malformed PNG keeps its object identity as a per-object error row.
    prepared = prepare_measure(
        mask_options(masks, tmp_path / "out", mask_kind=kind), requested={}
    )
    assert [issue.code for issue in prepared.jobs[0].objects[0].issues] == [expected]


def test_selected_category_failure_scope(tmp_path):
    source_payload = coco_source(
        [
            coco_annotation(1, category_id=1, segmentation=[rectangle(0, 0, 4, 4)]),
            coco_annotation(2, category_id=2, segmentation=[]),
        ],
        categories=[{"id": 1, "name": "Head"}, {"id": 2, "name": "Elytron"}],
    )
    images = tmp_path / "images"
    write_image(images / "a.png")
    source = write_json(tmp_path / "ann" / "instances.json", source_payload)

    head = coco_options(images, source, tmp_path / "out", categories=("Head",))
    prepared = prepare_measure(head, explicit=frozenset({"categories"}), requested={})
    assert prepared.selected_image_count == 1
    assert [obj.category_name for job in prepared.jobs for obj in job.objects] == [
        "Head"
    ]
    assert any(
        issue.code == "empty_segmentation" for issue in prepared.source_diagnostics
    )
    assert prepared.category_inventory[0]["annotation_count"] == 1
    # Exported identity must match metrics.csv, not the bundle-local role name.
    assert prepared.category_inventory[0]["source_id"].startswith("instances:")

    everything = prepare_measure(
        coco_options(images, source, tmp_path / "out2"), requested={}
    )
    elytron = [
        obj
        for job in everything.jobs
        for obj in job.objects
        if obj.category_name == "Elytron"
    ]
    assert len(elytron) == 1
    assert [issue.code for issue in elytron[0].issues] == ["empty_segmentation"]


def test_bad_polygon_beside_a_valid_object_is_isolated(tmp_path):
    images = tmp_path / "images"
    write_image(images / "a.png")
    source = write_json(
        tmp_path / "ann" / "instances.json",
        coco_source(
            [
                coco_annotation(1, category_id=1, segmentation=[rectangle(0, 0, 4, 4)]),
                coco_annotation(
                    2,
                    category_id=1,
                    segmentation=[[10, 10, 40, 10, 40, 40, 10, 40]],
                ),
            ],
            categories=[{"id": 1, "name": "Head"}],
        ),
    )
    prepared = prepare_measure(
        coco_options(images, source, tmp_path / "out"), requested={}
    )
    objects = [obj for job in prepared.jobs for obj in job.objects]
    assert [obj.annotation_id for obj in objects] == [1, 2]
    assert objects[0].issues == ()
    assert [issue.code for issue in objects[1].issues] == ["polygon_out_of_bounds"]
    assert prepared.selected_image_count == 1


def test_crowd_segmentation_precedence(tmp_path):
    images = tmp_path / "images"
    write_image(images / "a.png")
    valid_crowd = write_json(
        tmp_path / "ann" / "valid.json",
        coco_source(
            [
                coco_annotation(1, segmentation=[rectangle(0, 0, 4, 4)], iscrowd=1),
                coco_annotation(2, segmentation=[rectangle(5, 5, 9, 9)]),
            ]
        ),
    )
    prepared = prepare_measure(
        coco_options(images, valid_crowd, tmp_path / "o1"), requested={}
    )
    crowd = [obj for job in prepared.jobs for obj in job.objects if obj.iscrowd == 1]
    assert len(crowd) == 1
    assert crowd[0].issues == ()

    invalid_crowd = write_json(
        tmp_path / "ann" / "invalid.json",
        coco_source(
            [
                coco_annotation(1, segmentation=[], iscrowd=1),
                coco_annotation(2, segmentation=[rectangle(5, 5, 9, 9)]),
            ]
        ),
    )
    prepared = prepare_measure(
        coco_options(images, invalid_crowd, tmp_path / "o2"), requested={}
    )
    crowd = [obj for job in prepared.jobs for obj in job.objects if obj.iscrowd == 1]
    assert len(crowd) == 1
    assert [issue.code for issue in crowd[0].issues] == ["empty_segmentation"]


def test_overrides_and_calibration(tmp_path):
    images, source = write_coco_case(
        tmp_path,
        [
            coco_annotation(1, segmentation=[rectangle(0, 0, 4, 4)]),
            coco_annotation(2, segmentation=[rectangle(5, 5, 9, 9)]),
        ],
    )
    base = prepare_measure(
        coco_options(images, source, tmp_path / "out"), requested={}
    )
    objects = [obj for job in base.jobs for obj in job.objects]

    axes = write_csv(
        tmp_path / "axes.csv",
        ["object_key", "image_key", "geometry_sha256", "override_angle_deg"],
        [[objects[0].object_key, "a.png", objects[0].geometry_sha256, ""],
         [objects[1].object_key, "a.png", objects[1].geometry_sha256, "215"]],
    )
    calibrated = prepare_measure(
        coco_options(
            images, source, tmp_path / "out", axes_file=axes, pixel_size_um=2.0
        ),
        requested={},
    )
    job = calibrated.jobs[0]
    assert list(job.overrides.values()) == [35.0]
    assert job.pixel_size_um == 2.0 and job.scale_source == "batch"

    # Per-image calibration overrides the batch default; unknown keys fail.
    scale_file = write_csv(
        tmp_path / "scale.csv", ["image_key", "pixel_size_um"], [["a.png", "0.5"]]
    )
    prepared = prepare_measure(
        coco_options(
            images,
            source,
            tmp_path / "out",
            axes_file=axes,
            calibration_file=scale_file,
            pixel_size_um=2.0,
        ),
        requested={},
    )
    assert prepared.jobs[0].pixel_size_um == 0.5
    assert prepared.jobs[0].scale_source == "file"

    unknown_scale = write_csv(
        tmp_path / "bad-scale.csv",
        ["image_key", "pixel_size_um"],
        [["other.png", "1.0"]],
    )
    with pytest.raises(MeasureInputError) as excinfo:
        prepare_measure(
            coco_options(
                images, source, tmp_path / "out", calibration_file=unknown_scale
            ),
            requested={},
        )
    assert excinfo.value.code == "unknown_calibration_image"

    duplicate = write_csv(
        tmp_path / "dup.csv",
        ["object_key", "image_key", "geometry_sha256", "override_angle_deg"],
        [[objects[0].object_key, "a.png", objects[0].geometry_sha256, ""],
         [objects[0].object_key, "a.png", objects[0].geometry_sha256, "5"]],
    )
    with pytest.raises(MeasureInputError) as excinfo:
        prepare_measure(
            coco_options(images, source, tmp_path / "out", axes_file=duplicate),
            requested={},
        )
    assert excinfo.value.code == "duplicate_axes_row"

    drift = write_csv(
        tmp_path / "drift.csv",
        ["object_key", "image_key", "geometry_sha256", "override_angle_deg"],
        [[objects[0].object_key, "a.png", "0" * 64, "10"]],
    )
    with pytest.raises(MeasureInputError) as excinfo:
        prepare_measure(
            coco_options(images, source, tmp_path / "out", axes_file=drift),
            requested={},
        )
    assert excinfo.value.code == "axes_geometry_drift"

    unknown_object = write_csv(
        tmp_path / "unknown.csv",
        ["object_key", "image_key", "geometry_sha256", "override_angle_deg"],
        [["[\"x\"]", "a.png", "0" * 64, "10"]],
    )
    with pytest.raises(MeasureInputError) as excinfo:
        prepare_measure(
            coco_options(images, source, tmp_path / "out", axes_file=unknown_object),
            requested={},
        )
    assert excinfo.value.code == "unknown_axes_row"


def test_view_passthrough(tmp_path):
    def payload(view=None, **fields):
        image = {"id": 1, "file_name": "a.png", "width": 20, "height": 20, **fields}
        if view is not None:
            image["view"] = view
        return coco_source(
            [coco_annotation(1, segmentation=[rectangle(0, 0, 4, 4)])], images=[image]
        )

    images = tmp_path / "images"
    write_image(images / "a.png")

    def job_for(payload_value, name):
        source = write_json(tmp_path / name / "instances.json", payload_value)
        prepared = prepare_measure(
            coco_options(images, source, tmp_path / name / "out"), requested={}
        )
        return prepared.jobs[0], prepared.source_diagnostics

    explicit, _ = job_for(payload(view="dorsal"), "explicit")
    assert (explicit.view, explicit.view_source) == ("dorsal", "source")

    # A filename that hints at a view is never read as one.
    missing, _ = job_for(payload(), "missing")
    assert (missing.view, missing.view_source) == ("unknown", "none")

    blank, diagnostics = job_for(payload(view="   "), "blank")
    assert (blank.view, blank.view_source) == ("unknown", "none")
    assert [issue.code for issue in diagnostics] == ["invalid_view_metadata"]

    invalid, _ = job_for(payload(view=3), "invalid")
    assert (invalid.view, invalid.view_source) == ("unknown", "none")

    # Two roles that disagree on one image key produce unknown + a conflict warning.
    from otuformer.data.records import CocoImageRef, FileSnapshot, ImageRecord, SourceIndex

    snapshot = FileSnapshot(path=images / "a.png", sha256="0" * 64, size_bytes=1)
    sources = {
        "instances": SourceIndex(
            source_id="instances",
            file=snapshot,
            payload={},
            images_by_id={1: {"id": 1, "view": "dorsal"}},
            categories_by_id={},
            annotations_by_image={},
            image_keys={1: "a.png"},
        ),
        "keypoints": SourceIndex(
            source_id="keypoints",
            file=snapshot,
            payload={},
            images_by_id={2: {"id": 2, "view": "lateral"}},
            categories_by_id={},
            annotations_by_image={},
            image_keys={2: "a.png"},
        ),
    }
    from otuformer.downstream.measure.inputs import _resolve_view

    record = ImageRecord(
        image_key="a.png",
        access_path=images / "a.png",
        output_id="a",
        selector_reference=None,
        width=20,
        height=20,
        image_file=snapshot,
        coco_images=(CocoImageRef("instances", 1), CocoImageRef("keypoints", 2)),
    )
    view, view_source, issues = _resolve_view(record, sources)
    assert (view, view_source) == ("unknown", "conflict")
    assert [issue.code for issue in issues] == ["conflicting_view_metadata"]

    masks = tmp_path / "masks"
    write_mask(masks / "m.png", np.ones((4, 4), dtype=np.uint8))
    prepared = prepare_measure(mask_options(masks, tmp_path / "mout"), requested={})
    assert (prepared.jobs[0].view, prepared.jobs[0].view_source) == (
        "unknown",
        "none",
    )


def test_mask_symlink_escape_is_rejected(tmp_path):
    # A mask file link must not smuggle an input from outside the mask root,
    # including one that lives inside a later --overwrite target.
    out = tmp_path / "out"
    out.mkdir()
    original = out / "original.png"
    write_mask(original, np.ones((5, 5), dtype=np.uint8))
    masks = tmp_path / "masks"
    masks.mkdir()
    (masks / "a.png").symlink_to(original)
    with pytest.raises(MeasureInputError) as excinfo:
        prepare_measure(mask_options(masks, out, overwrite=True), requested={})
    assert excinfo.value.code == "mask_escape"
    assert original.is_file()

    # An in-root link still works and its real file is protected.
    (masks / "a.png").unlink()
    inner = masks / "real.png"
    write_mask(inner, np.ones((5, 5), dtype=np.uint8))
    (masks / "b.png").symlink_to(inner)
    prepared = prepare_measure(mask_options(masks, tmp_path / "out2"), requested={})
    assert inner.resolve() in {path.resolve() for path in prepared.protected_paths}


def test_rle_declaration_warnings_reach_source_diagnostics(tmp_path):
    from pycocotools import mask as mask_utils

    raster = np.zeros((20, 20), dtype=np.uint8)
    raster[0:10, 0:10] = 1
    rle = mask_utils.encode(np.asfortranarray(raster))
    rle["counts"] = rle["counts"].decode("ascii")
    images, source = write_coco_case(
        tmp_path,
        [
            coco_annotation(
                1, segmentation=rle, area=101, bbox=[0.0, 0.0, 10.0, 10.5]
            )
        ],
    )
    prepared = prepare_measure(
        MeasureOptions(
            input_images_dir=images, coco_instances=source, out_dir=tmp_path / "out"
        ),
        requested={},
    )
    assert {issue.code for issue in prepared.source_diagnostics} == {
        "rle_area_mismatch",
        "rle_bbox_mismatch",
    }
    from otuformer.downstream.measure.artifacts import build_measure_record

    record = build_measure_record(
        prepared,
        status="running",
        outcome=None,
        started_at="2026-01-01T00:00:00+00:00",
        ended_at=None,
        artifacts=(),
        diagnostics={},
    )
    assert {item["code"] for item in record["source_diagnostics"]} == {
        "rle_area_mismatch",
        "rle_bbox_mismatch",
    }


def test_dependency_preflight_is_lazy(tmp_path, monkeypatch):
    masks = tmp_path / "masks"
    write_mask(masks / "m.png", np.ones((4, 4), dtype=np.uint8))
    monkeypatch.setitem(sys.modules, "skimage", None)
    with pytest.raises(MeasureInputError) as excinfo:
        prepare_measure(mask_options(masks, tmp_path / "out"), requested={})
    assert "otuformer[measure]" in str(excinfo.value)
    assert not (tmp_path / "out").exists()

    monkeypatch.undo()
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)
    with pytest.raises(MeasureInputError) as excinfo:
        prepare_measure(mask_options(masks, tmp_path / "out"), requested={})
    assert "threadpoolctl" in str(excinfo.value)
    monkeypatch.undo()
    images = tmp_path / "images"
    write_image(images / "a.png")
    source = write_json(
        tmp_path / "ann" / "instances.json",
        coco_source([coco_annotation(1, segmentation=[rectangle(0, 0, 4, 4)])]),
    )
    monkeypatch.setitem(sys.modules, "pycocotools", None)
    with pytest.raises(MeasureInputError) as excinfo:
        prepare_measure(coco_options(images, source, tmp_path / "out"), requested={})
    assert "otuformer[measure,annotations]" in str(excinfo.value)


def test_nonexistent_output_descendant_rejected_without_overwrite(tmp_path):
    masks = tmp_path / "masks"
    write_mask(masks / "m.png", np.ones((4, 4), dtype=np.uint8))
    out = masks / "results"
    with pytest.raises(MeasureInputError) as excinfo:
        prepare_measure(mask_options(masks, out), requested={})
    assert excinfo.value.code == "output_input_overlap"
    assert not out.exists()


@pytest.mark.parametrize("relationship", ["equal", "ancestor", "symlink"])
def test_output_overlap_with_image_root(tmp_path, relationship):
    images = tmp_path / "images"
    write_image(images / "a.png")
    source = write_json(
        tmp_path / "ann" / "instances.json",
        coco_source([coco_annotation(1, segmentation=[rectangle(0, 0, 4, 4)])]),
    )
    if relationship == "equal":
        out = images
    elif relationship == "ancestor":
        out = tmp_path
    else:
        alias = tmp_path / "alias"
        alias.symlink_to(images, target_is_directory=True)
        out = alias
    with pytest.raises(MeasureInputError) as excinfo:
        prepare_measure(coco_options(images, source, out), requested={})
    assert excinfo.value.code == "output_input_overlap"


def test_mode_and_option_validation(tmp_path):
    masks = tmp_path / "masks"
    write_mask(masks / "m.png", np.ones((4, 4), dtype=np.uint8))
    with pytest.raises(MeasureInputError):
        prepare_measure(MeasureOptions(out_dir=tmp_path / "out"), requested={})
    with pytest.raises(MeasureInputError):
        prepare_measure(
            mask_options(masks, tmp_path / "out", input_images_dir=tmp_path),
            requested={},
        )
    with pytest.raises(MeasureInputError):
        prepare_measure(
            mask_options(masks, tmp_path / "out", section_step_px=0.0), requested={}
        )
    with pytest.raises(MeasureInputError):
        prepare_measure(
            mask_options(masks, tmp_path / "out", filter_window_fraction=1.5),
            requested={},
        )
    with pytest.raises(MeasureInputError) as excinfo:
        prepare_measure(
            mask_options(
                masks,
                tmp_path / "out",
                section_filter="none",
                filter_mad_multiplier=2.0,
            ),
            explicit=frozenset({"filter_mad_multiplier"}),
            requested={},
        )
    assert excinfo.value.code == "inactive_filter_option"

    images = tmp_path / "images"
    write_image(images / "a.png")
    source = write_json(
        tmp_path / "ann" / "instances.json",
        coco_source([coco_annotation(1, segmentation=[rectangle(0, 0, 4, 4)])]),
    )
    with pytest.raises(MeasureInputError) as excinfo:
        prepare_measure(
            coco_options(images, source, tmp_path / "out"),
            explicit=frozenset({"mask_kind"}),
            requested={},
        )
    assert excinfo.value.code == "inactive_mask_kind"


def test_pruning_implies_skeleton(tmp_path):
    masks = tmp_path / "masks"
    write_mask(masks / "m.png", np.ones((4, 4), dtype=np.uint8))
    options = mask_options(masks, tmp_path / "out", skeleton_prune_length_px=2.0)
    assert options.skeleton_enabled
    prepared = prepare_measure(options, requested={})
    assert prepared.dependencies["scikit-image"]


def test_measure_extra_is_declared():
    import tomllib

    root = Path(__file__).resolve().parents[3]
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["optional-dependencies"]["measure"] == [
        "scikit-image>=0.26",
        "threadpoolctl>=3.6",
    ]
    assert "annotations" in data["project"]["optional-dependencies"]
