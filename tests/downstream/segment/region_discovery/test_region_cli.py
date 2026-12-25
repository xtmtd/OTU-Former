"""CLI surface, logging lifecycle, overwrite safety and offline leaf tests."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from typer.main import get_command

from otuformer.cli import docs_url
from otuformer.cli.main import app
from otuformer.cli_schema import export_cli_schema
from tests.downstream.segment.support.segment_cli import _cache_and_truth, _invoke


REGION_OPTION_NAMES = {
    "method",
    "k",
    "seed",
    "out_dir",
    "overwrite",
    "resume",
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
    "reference_data",
    "n_reference",
    "prototypes",
    "foreground_source",
    "coco_foreground",
    "foreground_categories",
    "region_resolution",
    "ramp_width",
    "watershed_min_distance",
    "min_region_area",
    "truth_data",
    "coco_instances",
    "categories",
    "assume_annotations_complete",
    "input_bbox_format",
    "predictions",
    "coco_representation",
    "coco_mask_format",
    "save_object_crops",
    "megaregion_distance_px",
    "save_masked_image",
    "save_overlay",
    "output_bbox_format",
    "device",
    "deterministic",
    "batch_size",
    "num_workers",
    "cpus",
}


def _logged_block(text: str, title: str) -> dict:
    lines = [re.sub(r"^\[[^\]]*\] ", "", line) for line in text.splitlines()]
    start = next(i for i, line in enumerate(lines) if line == f"{title}:")
    body = []
    depth = 0
    for line in lines[start + 1 :]:
        body.append(line)
        depth += line.count("{") - line.count("}")
        if depth == 0:
            break
    return json.loads("\n".join(body))


def test_regions_help_lists_commands_options_panels_example_and_schema():
    root_help = _invoke(["downstream", "segment", "--help"])
    assert root_help.exit_code == 0
    assert "regions" in root_help.output
    result = _invoke(["downstream", "segment", "regions", "--help"])
    assert result.exit_code == 0, result.output
    help_text = result.output
    for name in sorted(REGION_OPTION_NAMES):
        option = f"--{name.replace('_', '-')}"
        assert option in help_text, (name, option)
    for panel in (
        "Region discovery",
        "Feature source",
        "Foreground",
        "Region generation",
        "Evaluation and reporting",
        "Runtime and reproducibility",
        "Output and safety",
    ):
        assert panel in help_text
    boxes = re.findall(r"╭─ (.+?) ─", re.sub(r"\x1b\[[0-9;]*m", "", help_text))
    assert boxes[0] == "Options"
    assert boxes[1] == "Input and identity"
    assert boxes[-2:] == ["Runtime and reproducibility", "Output and safety"]
    assert "otuformer downstream segment regions" in help_text
    assert "exploratory" in help_text and "anatomical part" in help_text

    command = get_command(app)
    for part in ("downstream", "segment", "regions"):
        command = command.commands[part]
    assert docs_url("downstream-segment-regions") in (command.help or "")
    live_names = [
        parameter.name
        for parameter in command.params
        if getattr(parameter, "name", None) not in ("ctx", "context")
        and getattr(parameter, "expose_value", True)
    ]
    assert set(live_names) == REGION_OPTION_NAMES
    schema = export_cli_schema()
    entry = schema["commands"]["downstream segment regions"]
    assert entry["path"] == "downstream segment regions"
    assert [item["name"] for item in entry["parameters"]] == live_names
    options = {item["name"]: item for item in entry["parameters"]}
    assert options["method"]["opts"] == ["--method"]
    assert options["feature_aggregation"]["default"] == {"kind": "null"}
    assert options["watershed_min_distance"]["opts"] == ["--watershed-min-distance"]
    assert options["coco_representation"]["opts"] == ["--coco-representation"]
    assert options["coco_mask_format"]["opts"] == ["--coco-mask-format"]
    assert options["save_masked_image"]["opts"] == ["--save-masked-image"]
    assert options["save_overlay"]["opts"] == ["--save-overlay"]
    assert options["save_object_crops"]["opts"] == ["--save-object-crops"]


def test_regions_help_and_preflight_do_not_mutate_output(tmp_path):
    out = tmp_path / "out"
    result = _invoke(
        [
            "downstream",
            "segment",
            "regions",
            "--method",
            "part-dino",
            "--foreground-source",
            "full-image",
            "--out-dir",
            str(out),
        ]
    )
    assert result.exit_code != 0
    assert not out.exists()
    assert not (out / "logs").exists()


def test_regions_success_logging_overwrite_and_offline_evaluation(tmp_path):
    cache, coco, _train, val = _cache_and_truth(tmp_path)
    out = tmp_path / "regions"
    argv = [
        "downstream",
        "segment",
        "regions",
        "--spatial-input",
        str(cache),
        "--method",
        "patch",
        "--k",
        "1",
        "--foreground-source",
        "full-image",
        "--cpus",
        "1",
        "--num-workers",
        "0",
        "--out-dir",
        str(out),
    ]
    result = _invoke(argv)
    assert result.exit_code == 0, result.output
    assert (out / "prediction_manifest.json").is_file()
    manifest = json.loads((out / "prediction_manifest.json").read_text())
    assert manifest["task"] == "regions"
    log_path = out / "logs" / "downstream-segment-regions.log"
    content = log_path.read_text()
    assert content.count("Command: ") == 1
    command = next(
        line.split("Command: ", 1)[1]
        for line in content.splitlines()
        if "Command: " in line
    )
    tokens = command.split()
    assert tokens[:4] == ["otuformer", "downstream", "segment", "regions"]
    assert tokens[tokens.index("--out-dir") + 1] == str(out)
    assert "--overwrite" not in tokens
    assert "Requested settings:" in content and "Effective settings:" in content
    requested = _logged_block(content, "Requested settings")
    effective = _logged_block(content, "Effective settings")
    assert requested["out_dir"] == str(out)
    assert "overwrite" not in requested
    assert effective["out_dir"] == str(out)
    assert effective["method"] == "patch"
    assert effective["k"] == 1
    assert content.count("[Info] Segment regions: started") == 1
    assert len(re.findall(r"^\[[^\]]+\] \[Info\] Segment regions: complete$", content, flags=re.MULTILINE)) == 1
    assert "Predictions: 2/2 images successful" in content
    assert "PosixPath(" not in content and "\x1b" not in content and "\r" not in content

    # Existing destination without --overwrite is refused before any new log start.
    sentinel = out / "operator-notes.txt"
    sentinel.write_text("keep")
    refused = _invoke(argv)
    assert refused.exit_code == 2
    assert sentinel.read_text() == "keep"
    assert log_path.read_text() == content

    # Offline evaluation writes the Gate A tables at the output root and no manifest.
    offline = tmp_path / "offline"
    evaluated = _invoke(
        [
            "downstream",
            "segment",
            "regions",
            "--predictions",
            str(out),
            "--truth-data",
            str(val),
            "--coco-instances",
            str(coco),
            "--categories",
            "Head",
            "--assume-annotations-complete",
            "--cpus",
            "1",
            "--out-dir",
            str(offline),
        ]
    )
    assert evaluated.exit_code == 0, evaluated.output
    for name in (
        "metrics.csv",
        "per_image.csv",
        "per_class.csv",
        "evaluation_provenance.json",
    ):
        assert (offline / name).is_file()
    assert not (offline / "prediction_manifest.json").exists()
    offline_log = (offline / "logs" / "downstream-segment-regions.log").read_text()
    assert "Command: " in offline_log and "Effective settings:" in offline_log
    offline_command = next(
        line.split("Command: ", 1)[1]
        for line in offline_log.splitlines()
        if "Command: " in line
    )
    assert offline_command.split()[:4] == [
        "otuformer",
        "downstream",
        "segment",
        "regions",
    ]
    assert "--predictions" in offline_command

    # Offline output cannot overwrite or live inside the prediction product.
    inside = out / "offline-inside"
    bad = _invoke(
        [
            "downstream",
            "segment",
            "regions",
            "--predictions",
            str(out),
            "--truth-data",
            str(val),
            "--coco-instances",
            str(coco),
            "--categories",
            "Head",
            "--out-dir",
            str(inside),
        ]
    )
    assert bad.exit_code == 2
    assert not inside.exists()

    # Offline evaluation rejects explicit producer/COCO representation options.
    inactive = _invoke(
        [
            "downstream",
            "segment",
            "regions",
            "--predictions",
            str(out),
            "--truth-data",
            str(val),
            "--coco-instances",
            str(coco),
            "--categories",
            "Head",
            "--coco-representation",
            "merged",
            "--out-dir",
            str(tmp_path / "inactive-out"),
        ]
    )
    assert inactive.exit_code == 2
    assert "inactive" in inactive.output
    assert not (tmp_path / "inactive-out").exists()

    invalid_coco = _invoke(
        [
            "downstream",
            "segment",
            "regions",
            "--spatial-input",
            str(cache),
            "--method",
            "patch",
            "--k",
            "1",
            "--foreground-source",
            "full-image",
            "--coco-representation",
            "nope",
            "--out-dir",
            str(tmp_path / "invalid-coco"),
            "--cpus",
            "1",
        ]
    )
    assert invalid_coco.exit_code == 2
    assert not (tmp_path / "invalid-coco").exists()


def test_regions_joint_truth_writes_root_product_and_evaluation_child(tmp_path):
    cache, coco, _train, val = _cache_and_truth(tmp_path)
    out = tmp_path / "joint"
    result = _invoke(
        [
            "downstream",
            "segment",
            "regions",
            "--spatial-input",
            str(cache),
            "--method",
            "patch",
            "--k",
            "1",
            "--foreground-source",
            "full-image",
            "--truth-data",
            str(val),
            "--coco-instances",
            str(coco),
            "--categories",
            "Head",
            "--assume-annotations-complete",
            "--cpus",
            "1",
            "--num-workers",
            "0",
            "--out-dir",
            str(out),
        ]
    )
    assert result.exit_code == 0, result.output
    assert (out / "prediction_manifest.json").is_file()
    assert (out / "evaluation" / "metrics.csv").is_file()
    assert (out / "evaluation" / "evaluation_provenance.json").is_file()
    assert not (out / "predictions").exists()
    log = (out / "logs" / "downstream-segment-regions.log").read_text()
    assert "Effective settings:" in log
    assert len(re.findall(r"^\[[^\]]+\] \[Info\] Segment regions: complete$", log, flags=re.MULTILINE)) == 1


def test_regions_coco_representation_merged_only_and_explicit_overwrite(tmp_path):
    cache, _coco, _train, _val = _cache_and_truth(tmp_path)
    out = tmp_path / "merged"
    result = _invoke(
        [
            "downstream",
            "segment",
            "regions",
            "--spatial-input",
            str(cache),
            "--method",
            "patch",
            "--k",
            "1",
            "--foreground-source",
            "full-image",
            "--coco-representation",
            "merged",
            "--overwrite",
            "--cpus",
            "1",
            "--out-dir",
            str(out),
        ]
    )
    assert result.exit_code == 0, result.output
    manifest = json.loads((out / "prediction_manifest.json").read_text())
    assert set(manifest["coco_exports"]["exports"]) == {"merged"}
    assert (out / "coco_instances.merged.json").is_file()
    assert not (out / "coco_instances.components.json").exists()
    overwritten = _invoke(
        [
            "downstream",
            "segment",
            "regions",
            "--spatial-input",
            str(cache),
            "--method",
            "patch",
            "--k",
            "1",
            "--foreground-source",
            "full-image",
            "--coco-representation",
            "both",
            "--overwrite",
            "--cpus",
            "1",
            "--out-dir",
            str(out),
        ]
    )
    assert overwritten.exit_code == 0, overwritten.output
    assert (out / "coco_instances.components.json").is_file()


def test_regions_coco_mask_format_polygon_writes_compatibility_json(tmp_path):
    cache, _coco, _train, _val = _cache_and_truth(tmp_path)
    out = tmp_path / "polygon"
    result = _invoke(
        [
            "downstream",
            "segment",
            "regions",
            "--spatial-input",
            str(cache),
            "--method",
            "patch",
            "--k",
            "1",
            "--foreground-source",
            "full-image",
            "--coco-representation",
            "merged",
            "--coco-mask-format",
            "polygon",
            "--cpus",
            "1",
            "--out-dir",
            str(out),
        ]
    )
    assert result.exit_code == 0, result.output
    manifest = json.loads((out / "prediction_manifest.json").read_text())
    assert manifest["coco_exports"]["mask_format"] == "polygon"
    assert set(manifest["coco_exports"]["exports"]) == {"merged.polygon"}
    polygon_file = out / "coco_instances.merged.polygon.json"
    assert polygon_file.is_file()
    assert not (out / "coco_instances.merged.json").exists()
    payload = json.loads(polygon_file.read_text())
    assert payload["info"]["otuformer"]["mask_format"] == "polygon"
    assert all(
        isinstance(annotation["segmentation"], list)
        for annotation in payload["annotations"]
    )

    offline = _invoke(
        [
            "downstream",
            "segment",
            "regions",
            "--predictions",
            str(out),
            "--truth-data",
            str(tmp_path / "truth.csv"),
            "--coco-instances",
            str(tmp_path / "truth.json"),
            "--coco-mask-format",
            "polygon",
            "--out-dir",
            str(tmp_path / "offline"),
        ]
    )
    assert offline.exit_code == 2
    assert "inactive" in offline.output
    assert not (tmp_path / "offline").exists()

    offline_display = _invoke(
        [
            "downstream",
            "segment",
            "regions",
            "--predictions",
            str(out),
            "--truth-data",
            str(tmp_path / "truth.csv"),
            "--coco-instances",
            str(tmp_path / "truth.json"),
            "--save-masked-image",
            "color",
            "--out-dir",
            str(tmp_path / "offline-display"),
        ]
    )
    assert offline_display.exit_code == 2
    assert "inactive" in offline_display.output
    assert not (tmp_path / "offline-display").exists()

def test_regions_inspection_exports_and_cache_color_mask(tmp_path):
    cache, _coco, _train, _val = _cache_and_truth(tmp_path)
    out = tmp_path / "display"
    result = _invoke(
        [
            "downstream",
            "segment",
            "regions",
            "--spatial-input",
            str(cache),
            "--input-images-dir",
            str(tmp_path / "images"),
            "--method",
            "patch",
            "--k",
            "1",
            "--foreground-source",
            "full-image",
            "--save-object-crops",
            "separate",
            "--megaregion-distance-px",
            "5",
            "--save-masked-image",
            "color",
            "--save-overlay",
            "color-fill",
            "--output-bbox-format",
            "xyxy",
            "--cpus",
            "1",
            "--out-dir",
            str(out),
        ]
    )
    assert result.exit_code == 0, result.output
    assert (out / "masked" / "a.png").is_file()
    assert (out / "overlay" / "a.png").is_file()
    crops = sorted((out / "crops").glob("*.png"))
    assert crops
    with (out / "objects.csv").open(newline="") as handle:
        header = next(handle)
    assert "bbox_x0" in header and "crop_path" in header
    manifest = json.loads((out / "prediction_manifest.json").read_text())
    assert manifest["provenance"]["save_overlay"] == "color-fill"
    assert "overlay" in manifest["images"][0]["exports"]

    color_only = tmp_path / "color-only"
    result = _invoke(
        [
            "downstream",
            "segment",
            "regions",
            "--spatial-input",
            str(cache),
            "--method",
            "patch",
            "--k",
            "1",
            "--foreground-source",
            "full-image",
            "--save-masked-image",
            "color",
            "--cpus",
            "1",
            "--out-dir",
            str(color_only),
        ]
    )
    assert result.exit_code == 0, result.output
    assert (color_only / "masked" / "a.png").is_file()

    rejected = tmp_path / "needs-rgb"
    result = _invoke(
        [
            "downstream",
            "segment",
            "regions",
            "--spatial-input",
            str(cache),
            "--method",
            "patch",
            "--k",
            "1",
            "--foreground-source",
            "full-image",
            "--save-overlay",
            "color-fill",
            "--out-dir",
            str(rejected),
        ]
    )
    assert result.exit_code == 2
    assert "input-images-dir" in result.output
    assert not rejected.exists()
