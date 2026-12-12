"""Source-pixel distance grouping never changes original region pixels."""

import json

import numpy as np
import pytest
from PIL import Image

from otuformer.downstream.segment.records import ClassSchema, ImagePrediction
from otuformer.downstream.segment.artifacts import PredictionWriter
from otuformer.downstream.segment.runtime import validate_request
from tests.downstream.segment.support.segment_artifacts import _object


def objects_at(points, shape=(20, 30)):
    objects = []
    for index, (y, x) in enumerate(points):
        mask = np.zeros(shape, bool)
        mask[y, x] = True
        objects.append(_object(mask, 1, f"o{index + 1}"))
    return tuple(objects)


def test_exact_distance_transitivity_zero_and_overlap():
    from otuformer.downstream.segment.regions import group_regions

    objects = objects_at([(1, 1), (4, 5), (7, 9), (15, 20)])
    assert group_regions(objects, distance_px=5) == ((0, 1, 2), (3,))
    assert group_regions(objects, distance_px=4.99) == ((0,), (1,), (2,), (3,))
    assert group_regions(objects_at([(1, 1), (2, 2)]), distance_px=1) == ((0,), (1,))
    assert group_regions(objects_at([(1, 1), (2, 2)]), distance_px=2**0.5) == ((0, 1),)
    assert group_regions(objects_at([(1, 1), (1, 1)]), distance_px=0) == ((0, 1),)
    assert group_regions((), distance_px=5) == ()


@pytest.mark.parametrize("distance", [-1, float("nan"), float("inf"), True])
def test_invalid_group_distance_is_rejected(distance):
    from otuformer.downstream.segment.regions import group_regions

    with pytest.raises(ValueError, match="distance"):
        group_regions((), distance_px=distance)
    with pytest.raises(ValueError, match="megaregion_distance_px"):
        validate_request("predict", {"megaregion_distance_px": distance})


def test_writer_groups_count_membership_and_native_megacrops(tmp_path):
    objects = objects_at([(1, 1), (4, 5), (7, 9), (15, 20)])
    labels = np.zeros((20, 30), np.int32)
    for y, x in [(1, 1), (4, 5), (7, 9), (15, 20)]:
        labels[y, x] = 1
    rgb = np.arange(20*30*3, dtype=np.uint8).reshape(20, 30, 3)
    prediction = ImagePrediction("group/a.jpg", labels, np.ones_like(labels, bool), objects)
    writer = PredictionWriter(tmp_path, task="semantic", schema=ClassSchema.build(("insect",), (7,)), provenance={})
    row = writer.add(prediction, rgb=rgb, save_object_crops="megacrops", megaregion_distance_px=5)
    writer.finalize(status="complete")
    assert row["region_count"] == 4 and row["megaregion_count"] == 2
    regions = json.loads((tmp_path / row["regions_path"]).read_text())
    assert regions["megaregion_distance_px"] == 5
    assert [g["object_ids"] for g in regions["megaregions"]] == [["o1", "o2", "o3"], ["o4"]]
    entries = row["exports"]["crops"]
    assert entries[0]["path"] == entries[2]["path"] != entries[3]["path"]
    merged = np.asarray(Image.open(entries[0]["path"]))
    assert merged.shape == (7, 9, 4)
    np.testing.assert_array_equal(merged[:, :, :3], rgb[1:8, 1:10])
    np.testing.assert_array_equal(merged[:, :, 3], (labels[1:8, 1:10] > 0).astype(np.uint8)*255)
    assert entries[1]["offset_x"] == 5 and entries[1]["sheet_bbox_xywh"] == [4, 3, 1, 1]
    assert "megaregion_count" in (tmp_path / "per_image.csv").read_text().splitlines()[0]


def test_nested_masks_merge_at_zero_without_boundary_contact():
    from otuformer.downstream.segment.regions import group_regions

    outer = np.zeros((20, 30), bool)
    outer[2:12, 3:13] = True
    inner = np.zeros_like(outer)
    inner[5:7, 6:8] = True
    objects = (_object(outer, 1, "outer"), _object(inner, 1, "inner"))
    assert group_regions(objects, distance_px=0) == ((0, 1),)


@pytest.mark.parametrize("key", ["a-megaregion-0001.jpg", "a-megaregion-0001.png/b.jpg"])
def test_generated_megacrop_source_name_collision(key):
    from otuformer.downstream.segment.artifacts import validate_artifact_names

    with pytest.raises(ValueError, match="collision"):
        validate_artifact_names(["a.jpg", key], save_object_crops="megacrops")


@pytest.mark.parametrize("operation", ["discover", "predict"])
def test_nondefault_distance_reaches_runtime_and_invalid_preserves_output(tmp_path, monkeypatch, operation):
    from typer.testing import CliRunner
    from otuformer.cli import downstream_segment as cli

    captured = []
    monkeypatch.setattr(cli, "_run", lambda op, request, ctx, **kwargs: captured.append(request))
    args = ["discover"] if operation == "discover" else ["semantic", "predict", "--head", "head.pth"]
    result = CliRunner().invoke(cli.app, [*args, "--spatial-input", "cache", "--out-dir", str(tmp_path),
                                        "--save-object-crops", "megacrops", "--megaregion-distance-px", "2.5"])
    assert result.exit_code == 0, result.output
    assert captured[0]["save_object_crops"] == "megacrops"
    assert captured[0]["megaregion_distance_px"] == 2.5
    sentinel = tmp_path / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(ValueError, match="megaregion_distance_px"):
        validate_request(operation, {"out_dir": tmp_path, "overwrite": True, "megaregion_distance_px": -1})
    assert sentinel.read_text() == "keep"
