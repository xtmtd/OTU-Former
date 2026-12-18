"""Visible displays keep numeric masks, paths and support unambiguous."""

import numpy as np
import pytest
from PIL import Image

from otuformer.downstream.segment.artifacts import PredictionWriter, open_predictions
from otuformer.downstream.segment.records import ClassSchema, ImagePrediction
from otuformer.downstream.segment.visualization import render_masked_image, render_overlay
from tests.downstream.segment.support.segment_artifacts import _object


def prediction(key="group/a.jpg"):
    labels = np.zeros((8, 9), np.int32)
    labels[2:6, 2:6] = 1
    return ImagePrediction(key, labels, np.ones_like(labels, bool), (_object(labels == 1, 1, "o1"),))


def test_masked_modes_preserve_background_or_show_binary(tmp_path):
    pred = prediction()
    rgb = np.full((8, 9, 3), [50, 100, 150], np.uint8)
    render_masked_image(tmp_path / "black.png", pred, rgb)
    shown = np.asarray(Image.open(tmp_path / "black.png"))
    np.testing.assert_array_equal(shown[0, 0], [50, 100, 150])
    np.testing.assert_array_equal(shown[3, 3], [0, 0, 0])
    render_masked_image(tmp_path / "binary.png", pred, None, mode="binary")
    shown = np.asarray(Image.open(tmp_path / "binary.png"))
    assert np.all(shown[0, 0] == 0) and np.all(shown[3, 3] == 255)
    render_masked_image(tmp_path / "color.png", pred, None, mode="color")
    shown = np.asarray(Image.open(tmp_path / "color.png"))
    assert shown.shape == (8, 9, 3)
    assert not np.array_equal(shown[3, 3], [0, 0, 0])
    assert np.all(shown[0, 0] == 0)


def test_transparent_source_displays_use_white_without_changing_crop_rgb(tmp_path):
    from otuformer.downstream.segment.visualization import render_crops

    pred = prediction()
    rgba = np.zeros((8, 9, 4), np.uint8)
    rgba[2:6, 2:6] = [20, 40, 60, 255]
    rgba[0, 1] = [0, 0, 0, 128]
    rgba[0, 2] = [10, 20, 30, 255]
    render_masked_image(tmp_path / "black.png", pred, rgba)
    shown = np.asarray(Image.open(tmp_path / "black.png"))
    assert shown.shape == (8, 9, 3)
    np.testing.assert_array_equal(shown[0, 0], [255, 255, 255])
    np.testing.assert_array_equal(shown[0, 1], [127, 127, 127])
    np.testing.assert_array_equal(shown[0, 2], [10, 20, 30])
    np.testing.assert_array_equal(shown[3, 3], [0, 0, 0])
    render_overlay(tmp_path / "overlay.png", pred, rgba)
    np.testing.assert_array_equal(np.asarray(Image.open(tmp_path / "overlay.png"))[0, 0], [255]*3)
    for mode in ("separate", "sheet", "megacrops"):
        entries = render_crops(tmp_path / mode, pred, rgba, key_id="a", mode=mode)
        crop = np.asarray(Image.open(entries[0]["path"]))
        np.testing.assert_array_equal(crop[1, 1], [20, 40, 60, 255])


def test_verified_rgba_loader_retains_alpha_for_display_and_rgb_for_guide(tmp_path):
    from otuformer.data.provenance import snapshot_bytes
    from otuformer.downstream.segment.runtime import _export_rgb
    from otuformer.downstream.segment.records import SegmentRow
    from otuformer.downstream.segment.refinement import luma

    path = tmp_path / "alpha.png"
    rgba = np.zeros((8, 9, 4), np.uint8)
    rgba[2:6, 2:6] = [20, 40, 60, 255]
    Image.fromarray(rgba).save(path)
    _, snapshot = snapshot_bytes(path)
    row = SegmentRow("alpha.png", 9, 8, snapshot.sha256, snapshot, {}, ())
    loaded = _export_rgb({"save_masked_image": "black"}, row, None)
    np.testing.assert_array_equal(loaded, rgba)
    np.testing.assert_array_equal(luma(loaded[..., :3]), luma(rgba[..., :3]))
    render_masked_image(tmp_path / "shown.png", prediction(), loaded)
    np.testing.assert_array_equal(np.asarray(Image.open(tmp_path / "shown.png"))[0, 0], [255]*3)


def test_monochrome_overlay_has_black_and_white_contours(tmp_path):
    pred = prediction()
    rgb = np.full((8, 9, 3), 100, np.uint8)
    render_overlay(tmp_path / "outline.png", pred, rgb, mode="monochrome")
    shown = np.asarray(Image.open(tmp_path / "outline.png"))
    assert np.any(np.all(shown == 0, axis=2))
    assert np.any(np.all(shown == 255, axis=2))
    np.testing.assert_array_equal(shown[0, 0], [100, 100, 100])


def test_overlay_draws_frame_touching_objects_and_marks_unsupported(tmp_path):
    labels = np.ones((24, 24), np.int32)
    support = np.ones_like(labels, bool)
    support[23, 23] = False
    labels[~support] = 0
    pred = ImagePrediction("a.png", labels, support, (_object(labels > 0, 1, "o1"),))
    render_overlay(tmp_path / "edge.png", pred, np.full((24, 24, 3), 100, np.uint8), mode="monochrome")
    shown = np.asarray(Image.open(tmp_path / "edge.png"))
    assert np.all(shown[0, 20] == 0)
    assert not np.all(shown[23, 23] == 100)


def test_nested_source_names_without_duplicate_previews_or_exports(tmp_path):
    schema = ClassSchema.build(("insect",), (7,))
    keys = ("group/a.jpg", "group/b.png", "other/a.jpg")
    writer = PredictionWriter(tmp_path, task="discovery", schema=schema, provenance={}, requested_keys=keys)
    for key in keys:
        writer.add(prediction(key))
    writer.finalize(status="complete")
    product = open_predictions(tmp_path)
    for key in keys:
        row = product.index[key]
        from pathlib import Path
        stem = Path(key).with_suffix("").as_posix()
        assert row["mask_path"] == f"labels/{stem}.png"
        assert row["support_path"] == f"labels/{stem}.support.json"
        assert row["regions_path"] == f"regions/{stem}.json"
        raw = np.asarray(Image.open(tmp_path / row["mask_path"]))
        assert set(np.unique(raw)) == {0, 1}
        np.testing.assert_array_equal(product.read(key).labels, raw)
    for directory in ("previews", "exports", "masked", "overlay", "crops"):
        assert not (tmp_path / directory).exists()


@pytest.mark.parametrize("keys", [("a.jpg", "a.png"), ("a.png", "a.json/b.png"),
                                 ("a.png", "a.support.json/b.png")])
def test_artifact_collisions_fail_before_overwrite(tmp_path, keys):
    from types import SimpleNamespace
    from otuformer.downstream.segment.runtime import _preflight_prediction
    from otuformer.downstream.segment.artifacts import validate_artifact_names
    validate_artifact_names(("group/a.jpg", "other/a.png"))
    out = tmp_path / "old"
    out.mkdir()
    sentinel = out / "keep"
    sentinel.write_text("original")
    inventory = SimpleNamespace(requested_keys=keys, rows=())
    with pytest.raises(ValueError, match="collision"):
        _preflight_prediction({"out_dir": out, "overwrite": True}, inventory, None)
    assert sentinel.read_text() == "original"
    with pytest.raises(ValueError, match="collision"):
        PredictionWriter(tmp_path / "writer", task="discovery", schema=ClassSchema.build(("insect",), (1,)),
                         provenance={}, requested_keys=keys)
    assert not (tmp_path / "writer").exists()


def test_discovery_collision_keeps_old_output_untouched(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from otuformer.downstream.segment import runtime
    cache, *_ = _cache_and_truth(tmp_path)
    out = tmp_path / "old"
    out.mkdir()
    sentinel = out / "keep"
    sentinel.write_text("original")
    monkeypatch.setattr(runtime, "load_prediction_inventory", lambda **kwargs: SimpleNamespace(
        requested_keys=("a.jpg", "a.png"), rows=(), protected_paths=()))
    with pytest.raises(ValueError, match="collision"):
        runtime.run_discover({"spatial_input": cache, "out_dir": out, "overwrite": True, "cpus": 1})
    assert sentinel.read_text() == "original"
    assert not (out / "logs").exists()


def test_incremental_writer_rejects_colliding_source_stems(tmp_path):
    writer = PredictionWriter(tmp_path, task="discovery", schema=ClassSchema.build(("insect",), (1,)), provenance={})
    row = writer.add(prediction("a.jpg"))
    original = (tmp_path / row["mask_path"]).read_bytes()
    with pytest.raises(ValueError, match="collision"):
        writer.add(prediction("a.png"))
    assert (tmp_path / row["mask_path"]).read_bytes() == original


def test_optional_displays_mark_unsupported_background(tmp_path):
    schema = ClassSchema.build(("Head", "Pronotum"), (7, 9))
    labels = np.zeros((8, 9), np.int32)
    labels[2:4, 2:4] = 1
    labels[4:6, 4:6] = 2
    support = np.ones((8, 9), bool)
    support[0, 0] = False
    pred = ImagePrediction("a.png", labels, support, tuple(_object(labels == i, i, f"o{i}") for i in (1, 2)))
    writer = PredictionWriter(tmp_path, task="semantic", schema=schema, provenance={})
    row = writer.add(pred, save_masked_image="binary")
    assert row["exports"]["masked_image"] == "masked/a.png"
    shown = np.asarray(Image.open(tmp_path / row["exports"]["masked_image"]))
    assert np.all(shown[2, 2] == 255) and np.all(shown[4, 4] == 255)
    assert not np.array_equal(shown[0, 0], shown[0, 1])
    assert not (tmp_path / "previews").exists()


@pytest.mark.parametrize("key", ["../a.png", "/a.png", "a/../../b.png", "a\\b.png"])
def test_writer_rejects_unsafe_source_names_before_writes(tmp_path, key):
    writer = PredictionWriter(tmp_path, task="discovery", schema=ClassSchema.build(("insect",), (1,)), provenance={})
    with pytest.raises(ValueError, match="path|relative|source"):
        writer.add(prediction(key))
    assert not (tmp_path / "labels").exists()


@pytest.mark.parametrize("class_id", [255, 65535])
def test_display_keeps_high_label_ids_and_measure_grayscale_contract(tmp_path, class_id):
    schema = ClassSchema.build(tuple(f"part-{i}" for i in range(class_id)), tuple(range(class_id)))
    labels = np.zeros((2, 2), np.int32)
    labels[1, 1] = class_id
    writer = PredictionWriter(tmp_path, task="semantic", schema=schema, provenance={})
    row = writer.add(ImagePrediction("a.png", labels, np.ones((2, 2), bool), (_object(labels == class_id, class_id, "o1"),)), save_masked_image="binary")
    writer.finalize(status="complete")
    with Image.open(tmp_path / row["mask_path"]) as raw:
        assert raw.mode in ("L", "I;16", "I")
        assert np.asarray(raw)[1, 1] == class_id
    np.testing.assert_array_equal(open_predictions(tmp_path).read("a.png").labels, labels)
    assert np.asarray(Image.open(tmp_path / "masked/a.png")).shape == (2, 2, 3)


def test_nested_crops_and_symlink_paths_are_safe(tmp_path):
    schema = ClassSchema.build(("insect",), (1,))
    root = tmp_path / "product"
    writer = PredictionWriter(root, task="discovery", schema=schema, provenance={})
    row = writer.add(prediction(), rgb=np.full((8, 9, 3), 100, np.uint8), save_object_crops="separate",
                     save_masked_image="black", save_overlay="color")
    assert (root / "crops/group/a-o1.png").is_file()
    assert row["exports"]["masked_image"] == "masked/group/a.png"
    assert row["exports"]["overlay"] == "overlay/group/a.png"
    writer.finalize(status="complete")
    import csv
    with (root / "objects.csv").open(newline="") as handle:
        assert list(csv.DictReader(handle))[0]["crop_path"] == "crops/group/a-o1.png"
    with (root / "per_image.csv").open(newline="") as handle:
        saved = list(csv.DictReader(handle))[0]
        assert saved["image_key"] == "group/a.jpg" and saved["mask_path"] == "labels/group/a.png"
    assert open_predictions(root).read("group/a.jpg").objects
    (root / "masked/escape").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        writer.add(prediction("escape/a.png"), rgb=np.full((8, 9, 3), 100, np.uint8), save_masked_image="black")
    assert not (root / "labels/escape/a.png").exists()


def test_old_hash_product_remains_readable(tmp_path):
    import hashlib
    import json
    writer = PredictionWriter(tmp_path, task="discovery", schema=ClassSchema.build(("insect",), (1,)), provenance={})
    row = writer.add(prediction())
    writer.finalize(status="complete")
    manifest_path = tmp_path / "prediction_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    saved = manifest["images"][0]
    for key in ("mask_path", "support_path", "regions_path"):
        old = tmp_path / row[key]
        suffix = ".support.json" if key == "support_path" else old.suffix
        directory = tmp_path / ("regions" if key == "regions_path" else "masks")
        directory.mkdir(exist_ok=True)
        hashed = directory / (hashlib.sha256(b"group/a.jpg").hexdigest()[:24] + suffix)
        old.rename(hashed)
        saved[key] = hashed.relative_to(tmp_path).as_posix()
    saved.pop("preview_path", None)
    manifest_path.write_text(json.dumps(manifest))
    np.testing.assert_array_equal(open_predictions(tmp_path).read("group/a.jpg").labels, prediction().labels)


def test_binary_export_with_cache_needs_no_rgb_but_black_does(tmp_path):
    from otuformer.downstream.segment.runtime import run_discover, validate_request
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    cache, *_ = _cache_and_truth(tmp_path)
    request = {"spatial_input": cache, "out_dir": tmp_path / "binary", "cpus": 1,
               "save_masked_image": "binary"}
    outcome = run_discover(request)
    assert outcome.exit_code == 0
    assert (tmp_path / "binary/masked/a.png").is_file()
    with pytest.raises(ValueError, match="RGB|images|pixels"):
        validate_request("discover", {**request, "save_masked_image": "black"})


@pytest.mark.parametrize("option,value", [("save_masked_image", "invalid"), ("save_overlay", "binary"),
                                         ("save_masked_image", True), ("save_overlay", True)])
def test_invalid_export_values_fail_validation(option, value):
    from otuformer.downstream.segment.runtime import validate_request
    with pytest.raises(ValueError, match="must be one of"):
        validate_request("discover", {"checkpoint": "ssl.pth", "input_images_dir": "images", "out_dir": "out", option: value})


def test_cli_exports_are_direct_value_options_with_none_default():
    from otuformer.cli.downstream_segment import app
    from typer.main import get_command
    command = get_command(app)
    for leaf in (
        command.commands["discover"],
        command.commands["semantic"].commands["predict"],
        command.commands["regions"],
    ):
        params = {p.name: p for p in leaf.params}
        assert params["save_masked_image"].default == "none"
        assert params["save_overlay"].default == "none"
        assert not params["save_masked_image"].is_flag
        assert not params["save_overlay"].is_flag
        assert "masked_image_mode" not in params and "overlay_mode" not in params


def test_completeness_flag_states_an_assumption():
    from typer.main import get_command
    from otuformer.cli.downstream_segment import app
    command = get_command(app)
    for leaf in (command.commands["discover"], command.commands["semantic"].commands["train"],
                 command.commands["semantic"].commands["evaluate"]):
        param = next(p for p in leaf.params if p.name == "annotations_complete")
        assert param.opts == ["--assume-annotations-complete"]
        assert param.default is False
        assert "missing" in param.help.lower()


def test_direct_cli_values_reach_runtime_and_schema(tmp_path, monkeypatch):
    from otuformer.downstream.segment import runtime
    from otuformer.downstream.segment.records import RunOutcome
    from otuformer.cli_schema import build_argv
    from tests.downstream.segment.support.segment_cli import _invoke

    received = []
    def capture(request, **kwargs):
        received.append(request)
        return RunOutcome(status="complete", exit_code=0)

    monkeypatch.setattr(runtime, "run_discover", capture)
    argv = ["downstream", "segment", "discover", "--checkpoint", "ssl.pth", "--input-images-dir", "images",
            "--out-dir", str(tmp_path), "--save-masked-image", "binary", "--save-overlay", "monochrome"]
    result = _invoke(argv)
    assert result.exit_code == 0, result.output
    assert received[0]["save_masked_image"] == "binary"
    assert received[0]["save_overlay"] == "monochrome"
    result = _invoke(argv[:-4])
    assert result.exit_code == 0, result.output
    assert received[1]["save_masked_image"] == received[1]["save_overlay"] == "none"
    result = _invoke(argv[:-4] + ["--save-masked-image"])
    assert result.exit_code == 2
    built = build_argv("downstream segment discover", {
        "checkpoint": "ssl.pth", "input_images_dir": "images", "out_dir": str(tmp_path),
        "save_masked_image": "binary", "save_overlay": "monochrome"}, executable=["otuformer"])
    assert built[built.index("--save-masked-image") + 1] == "binary"
    assert built[built.index("--save-overlay") + 1] == "monochrome"

def test_color_masked_and_color_fill_overlay_distinguish_classes(tmp_path):
    labels = np.zeros((24, 24), np.int32)
    labels[2:10, 2:10] = 1
    labels[14:22, 14:22] = 2
    support = np.ones((24, 24), bool)
    pred = ImagePrediction(
        "a.png", labels, support,
        tuple(_object(labels == cid, cid, f"o{cid}") for cid in (1, 2)),
    )
    render_masked_image(tmp_path / "color.png", pred, None, mode="color")
    shown = np.asarray(Image.open(tmp_path / "color.png"))
    first = tuple(shown[5, 5])
    second = tuple(shown[18, 18])
    assert first != (0, 0, 0) and second != (0, 0, 0) and first != second

    rgb = np.full((24, 24, 3), 100, np.uint8)
    render_overlay(tmp_path / "fill.png", pred, rgb, mode="color-fill")
    filled = np.asarray(Image.open(tmp_path / "fill.png"))
    assert filled.shape == (24, 24, 3)
    assert not np.array_equal(filled[5, 5], rgb[5, 5])
    assert not np.array_equal(filled[18, 18], rgb[18, 18])
    assert not np.array_equal(filled[5, 5], filled[18, 18])
    assert np.array_equal(filled[0, 0], rgb[0, 0])

def test_color_inspection_modes_validate_for_shared_leaves():
    from otuformer.downstream.segment.runtime import validate_request
    validate_request(
        "discover",
        {
            "checkpoint": "ssl.pth",
            "input_images_dir": "images",
            "out_dir": "out",
            "save_masked_image": "color",
            "save_overlay": "color-fill",
        },
    )

