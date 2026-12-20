"""Explicit crop exports retain native pixels and numerical predictions."""

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from otuformer.downstream.segment.artifacts import PredictionWriter, open_predictions, validate_artifact_names
from otuformer.downstream.segment.records import ClassSchema, ImagePrediction
from otuformer.downstream.segment.runtime import validate_request
from otuformer.downstream.segment.visualization import render_crops
from tests.downstream.segment.support.segment_artifacts import _object
from tests.downstream.segment.support.segment_cli import _invoke
from tests.downstream.segment.support.segment_crop_sheet import _fixture


def test_crop_modes_are_documented_in_user_guides_and_workflow_skill():
    root = Path(__file__).resolve().parents[3]
    # Leaf command manuals that expose crop options own their documentation; README stays navigation.
    docs = [root / "docs/commands" / f"downstream-segment-{leaf}{suffix}"
            for leaf in ("discover", "semantic-predict", "regions", "exemplar")
            for suffix in (".md", ".cn.md")]
    for relative in [*docs, root / "skills/otuformer-workflow/SKILL.md",
                     root / "skills/otuformer-workflow/references/workflow.md"]:
        text = Path(relative).read_text()
        assert "--save-object-crops" in text, relative
        assert "separate" in text and "sheet" in text, relative
    for path in docs:
        assert "--save-object-crops --out-dir" not in path.read_text()




def test_sheet_exact_pixels_offsets_and_rectangles(tmp_path):
    prediction, rgb = _fixture()
    separate = render_crops(tmp_path / "separate", prediction, rgb, key_id="group/a")
    entries = render_crops(tmp_path / "sheet", prediction, rgb, key_id="group/a", mode="sheet")
    path = tmp_path / "sheet/group/a.png"
    shown = np.asarray(Image.open(path))
    assert shown.shape == (6, 6, 4)  # collective source bbox: x=1..6, y=1..6
    expected = np.zeros((6, 6, 4), np.uint8)
    # RGB under transparent pixels is retained from the original source.
    expected[:, :, :3] = rgb[1:7, 1:7]
    for entry, original, bbox in zip(entries, separate, [(0, 0, 3, 2), (4, 2, 2, 3), (1, 5, 1, 1)]):
        x, y, w, h = bbox
        expected[y:y+h, x:x+w] = np.asarray(Image.open(original["path"]))
        assert entry["sheet_bbox_xywh"] == list(bbox)
        assert entry["path"] == str(path)
        assert (entry["offset_x"], entry["offset_y"]) == (original["offset_x"], original["offset_y"])
    np.testing.assert_array_equal(shown, expected)


def test_sheet_zero_one_and_overlapping_candidates(tmp_path):
    prediction, rgb = _fixture()
    one = ImagePrediction(prediction.image_key, prediction.labels, prediction.support, prediction.objects[:1])
    a = render_crops(tmp_path / "one", one, rgb, key_id="a", mode="sheet")
    b = render_crops(tmp_path / "separate", one, rgb, key_id="a")
    np.testing.assert_array_equal(np.asarray(Image.open(a[0]["path"])), np.asarray(Image.open(b[0]["path"])))
    empty = ImagePrediction("empty.jpg", np.zeros((8, 9), np.int32), prediction.support, ())
    assert render_crops(tmp_path / "empty", empty, rgb, key_id="empty", mode="sheet") == []
    assert not (tmp_path / "empty/empty.png").exists()
    overlap = ImagePrediction("overlap.jpg", prediction.labels, prediction.support,
                              (prediction.objects[0], _object(prediction.labels > 0, 1, "o4")))
    entries = render_crops(tmp_path / "overlap", overlap, rgb, key_id="overlap", mode="sheet")
    assert len(entries) == 2


def test_writer_sheet_references_and_numeric_parity(tmp_path):
    prediction, rgb = _fixture()
    schema = ClassSchema.build(("insect",), (7,))
    products = []
    for mode in ("none", "separate", "sheet"):
        root = tmp_path / mode
        writer = PredictionWriter(root, task="semantic", schema=schema, provenance={})
        row = writer.add(prediction, rgb=rgb if mode != "none" else None, save_object_crops=mode)
        writer.finalize(status="complete")
        product = open_predictions(root)
        products.append(product.read(prediction.image_key))
        if mode == "sheet":
            assert len(row["exports"]["crops"]) == 3
            assert all(entry["sheet_bbox_xywh"] for entry in row["exports"]["crops"])
            with (root / "objects.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            assert {r["crop_path"] for r in rows} == {"crops/group/a.png"}
            assert [(int(r["offset_x"]), int(r["offset_y"])) for r in rows] == [(1, 1), (5, 3), (2, 6)]
        if mode == "none":
            assert not (root / "crops").exists()
    for saved in products:
        np.testing.assert_array_equal(saved.labels, prediction.labels)
        assert [o.mask_rle for o in saved.objects] == [o.mask_rle for o in prediction.objects]
        assert [o.score for o in saved.objects] == [o.score for o in prediction.objects]


@pytest.mark.parametrize("bad", [True, False, "yes", "bogus", ""])
def test_internal_crop_modes_reject_booleans_and_unknown_values(tmp_path, bad):
    with pytest.raises(ValueError, match="save_object_crops"):
        validate_request("predict", {"save_object_crops": bad})
    prediction, rgb = _fixture()
    writer = PredictionWriter(tmp_path, task="semantic", schema=ClassSchema.build(("insect",), (7,)), provenance={})
    with pytest.raises(ValueError, match="crop"):
        writer.add(prediction, rgb=rgb, save_object_crops=bad)
    assert not (tmp_path / "labels/group/a.png").exists()


@pytest.mark.parametrize("mode", ["separate", "sheet"])
def test_enabled_crops_need_rgb(tmp_path, mode):
    prediction, _ = _fixture()
    writer = PredictionWriter(tmp_path, task="semantic", schema=ClassSchema.build(("insect",), (7,)), provenance={})
    with pytest.raises(ValueError, match="RGB"):
        writer.add(prediction, save_object_crops=mode)


def test_sheet_symlink_is_rejected_before_numeric_writes(tmp_path):
    prediction, rgb = _fixture()
    root = tmp_path / "product"
    writer = PredictionWriter(root, task="semantic", schema=ClassSchema.build(("insect",), (7,)), provenance={})
    (root / "crops").mkdir()
    (root / "crops/group").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        writer.add(prediction, rgb=rgb, save_object_crops="sheet")
    assert not (root / "labels/group/a.png").exists()
    assert not (tmp_path / "a.png").exists()


@pytest.mark.parametrize("mode", ["none", "separate", "sheet", "megacrops"])
def test_crop_mode_controls_rgb_requirement(mode):
    from otuformer.downstream.segment.runtime import _needs_rgb

    assert _needs_rgb({"save_object_crops": mode}) is (mode != "none")
    assert not _needs_rgb({})


@pytest.mark.parametrize("leaf", [["discover"], ["semantic", "predict"]])
@pytest.mark.parametrize("mode", [None, "none", "separate", "sheet"])
def test_cli_forwards_explicit_mode_and_disabled_default(tmp_path, monkeypatch, leaf, mode):
    import otuformer.downstream.segment.runtime as runtime

    captured = []

    def runner(request, **kwargs):
        captured.append(request["save_object_crops"])
        raise ValueError("forwarded-mode-check")

    monkeypatch.setattr(runtime, "run_discover" if leaf[-1] == "discover" else "run_predict", runner)
    argv = ["downstream", "segment", *leaf]
    if leaf[-1] == "predict":
        argv += ["--head", str(tmp_path / "head.pth")]
    argv += ["--checkpoint", str(tmp_path / "checkpoint.pth"), "--input-images-dir", str(tmp_path),
             "--out-dir", str(tmp_path / "out")]
    if mode is not None:
        argv += ["--save-object-crops", mode]
    result = _invoke(argv)
    assert captured == [mode or "none"]
    assert "forwarded-mode-check" in result.output


def test_sheet_path_collision_is_rejected():
    with pytest.raises(ValueError, match="collision"):
        validate_artifact_names(["a.jpg", "a.png/child.jpg"])


@pytest.mark.parametrize("leaf", [["discover"], ["semantic", "predict"]])
@pytest.mark.parametrize("value", [None, "invalid"])
def test_cli_bare_and_invalid_crops_preserve_output(tmp_path, leaf, value):
    out = tmp_path / "out"
    out.mkdir()
    keep = out / "keep"
    keep.write_bytes(b"unchanged")
    argv = ["downstream", "segment", *leaf]
    if leaf[-1] == "predict":
        argv += ["--head", str(tmp_path / "head.pth")]
    argv += ["--checkpoint", str(tmp_path / "checkpoint.pth"), "--input-images-dir", str(tmp_path),
             "--out-dir", str(out), "--overwrite", "--save-object-crops"]
    if value is not None:
        argv += [value]
    result = _invoke(argv)
    assert result.exit_code != 0
    assert "save-object-crops" in result.output or "save_object_crops" in result.output
    assert keep.read_bytes() == b"unchanged"
    assert list(out.iterdir()) == [keep]
