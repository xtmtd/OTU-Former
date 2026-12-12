"""``otuformer downstream measure`` leaf: help, constraints, schema and smoke."""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from tests.downstream.measure.support.fixtures import (
    coco_annotation,
    rectangle,
    write_coco_case,
    write_mask,
)
from otuformer.cli.main import app
from otuformer.cli_schema import build_argv, export_cli_schema, render_parameter_card

RUNNER = CliRunner()
LEAF = "downstream measure"
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def plain(text: str) -> str:
    return _ANSI.sub("", text)


def mask_dir(tmp_path: Path) -> Path:
    """An RGBA cutout with binary alpha: the default --mask-kind."""
    masks = tmp_path / "masks"
    rgba = np.zeros((6, 10, 4), dtype=np.uint8)
    rgba[..., 0:3] = 180
    rgba[1:5, 1:9, 3] = 255
    write_mask(masks / "a.png", rgba)
    return masks


def test_measure_help_defaults_panels_and_docs():
    result = RUNNER.invoke(app, ["downstream", "measure", "--help"])
    assert result.exit_code == 0, result.output
    text = plain(result.output)
    for option in (
        "--input-images-dir",
        "--coco-instances",
        "--categories",
        "--mask-dir",
        "--mask-kind",
        "--section-step-px",
        "--section-filter",
        "--filter-window-fraction",
        "--filter-mad-multiplier",
        "--filter-max-excursion-fraction",
        "--axes-file",
        "--pixel-size-um",
        "--calibration-file",
        "--skeleton-length",
        "--skeleton-prune-length-px",
        "--cpus",
        "--visualise",
        "--out-dir",
        "--overwrite",
    ):
        assert option in text
    for panel in (
        "Input",
        "Sections and filtering",
        "Axes and calibration",
        "Skeleton",
        "Runtime and reproducibility",
        "Output and safety",
    ):
        assert panel in text
    assert "[default: alpha]" in text
    assert "[default: continuity]" in text
    assert "[default: 0.1]" in text
    assert "[default: 3.0]" in text
    assert "[default: 0.05]" in text
    assert "[default: 8]" in text
    for absent in ("--checkpoint", "--device", "--seed", "--resume", "--batch-size"):
        assert absent not in text
    squashed = "".join(text.split())
    assert (
        "https://github.com/xtmtd/OTU-Former/blob/main/docs/commands/downstream-measure.md"
        in squashed
    )
    assert "--mask-dirmasks" in squashed


def test_measure_mode_and_explicit_inactive_options(tmp_path):
    masks = mask_dir(tmp_path)
    out = tmp_path / "out"
    both = RUNNER.invoke(
        app,
        [
            "downstream", "measure",
            "--mask-dir", str(masks),
            "--coco-instances", str(tmp_path / "ann.json"),
            "--input-images-dir", str(tmp_path / "images"),
            "--out-dir", str(out),
        ],
    )
    assert both.exit_code == 2
    assert "mutually exclusive" in both.output

    none = RUNNER.invoke(app, ["downstream", "measure", "--out-dir", str(out)])
    assert none.exit_code == 2
    assert "input mode is required" in none.output

    image_root = RUNNER.invoke(
        app,
        [
            "downstream", "measure",
            "--mask-dir", str(masks),
            "--input-images-dir", str(tmp_path / "images"),
            "--out-dir", str(out),
        ],
    )
    assert image_root.exit_code == 2

    categories = RUNNER.invoke(
        app,
        [
            "downstream", "measure",
            "--mask-dir", str(masks),
            "--categories", "Head",
            "--out-dir", str(out),
        ],
    )
    assert categories.exit_code == 2

    images, source = write_coco_case(
        tmp_path,
        [coco_annotation(1, segmentation=[rectangle(0, 0, 4, 4)])],
    )
    mask_kind = RUNNER.invoke(
        app,
        [
            "downstream", "measure",
            "--coco-instances", str(source),
            "--input-images-dir", str(images),
            "--mask-kind", "binary",
            "--out-dir", str(out),
        ],
    )
    assert mask_kind.exit_code == 2
    assert "--mask-kind" in mask_kind.output

    missing_root = RUNNER.invoke(
        app,
        ["downstream", "measure", "--coco-instances", str(source), "--out-dir", str(out)],
    )
    assert missing_root.exit_code == 2
    assert "--input-images-dir" in missing_root.output

    for values in (
        ["--section-step-px", "0"],
        ["--filter-window-fraction", "1.5"],
        ["--filter-mad-multiplier", "-1"],
        ["--filter-max-excursion-fraction", "0"],
        ["--pixel-size-um", "0"],
        ["--skeleton-prune-length-px", "-2"],
        ["--cpus", "0"],
        ["--section-filter", "invalid"],
        ["--section-interval-policy", "invalid"],
        ["--mask-kind", "invalid"],
    ):
        result = RUNNER.invoke(
            app,
            ["downstream", "measure", "--mask-dir", str(masks), "--out-dir", str(out), *values],
        )
        assert result.exit_code == 2, (values, result.output)

    inactive = RUNNER.invoke(
        app,
        [
            "downstream", "measure",
            "--mask-dir", str(masks),
            "--out-dir", str(out),
            "--section-filter", "none",
            "--filter-mad-multiplier", "2",
        ],
    )
    assert inactive.exit_code == 2
    assert "inactive" in inactive.output
    assert not out.exists()


def test_measure_schema_and_copyable_argv():
    schema = export_cli_schema(LEAF)
    assert set(schema["commands"]) == {LEAF}
    entry = schema["commands"][LEAF]
    assert entry["path"] == LEAF
    from inspect import signature
    from otuformer.cli.downstream_measure import measure_command
    assert len(entry["parameters"]) == len(signature(measure_command).parameters) - 1
    assert {'section_cross_axis_policy', 'filter_low_valley_ratio', 'filter_high_valley_ratio'} <= {p['name'] for p in entry['parameters']}
    cross = next(p for p in entry['parameters'] if p['name'] == 'section_cross_axis_policy')
    assert cross['default'] == {'kind': 'value', 'value': 'none'}
    assert 'none' in str(cross)
    assert "backbone" in (entry["help"] or "")
    assert "downstream-measure.md" in (entry["help"] or "")
    parameters = {item["name"]: item for item in entry["parameters"]}
    assert parameters["categories"]["multiple"] is True
    assert parameters["mask_kind"]["choices"] is None  # validated by the leaf
    assert "--section-interval-policy" in parameters["section_interval_policy"]["opts"]
    assert parameters["out_dir"]["required"] is True
    assert parameters["overwrite"]["is_flag"] is True

    argv = build_argv(
        LEAF,
        {
            "coco_instances": "ann/instances.json",
            "input_images_dir": "images",
            "out_dir": "out",
            "categories": ["Head", "Pronotum"],
            "visualise": True,
        },
        executable=("otuformer",),
    )
    assert argv[:3] == ["otuformer", "downstream", "measure"]
    assert "--checkpoint" not in argv
    assert argv.count("--categories") == 2
    # build_argv emits the canonical spelling; --visualise stays accepted.
    assert "--visualize" in argv

    card = render_parameter_card(
        LEAF, {"mask_dir": "masks", "out_dir": "out"}
    )
    assert LEAF in card
    assert "--mask-dir" in card or "mask_dir" in card


def test_measure_log_formats_settings_as_multiline_json(tmp_path):
    masks = mask_dir(tmp_path)
    out = tmp_path / "out"
    result = RUNNER.invoke(app, [
        "downstream", "measure", "--mask-dir", str(masks),
        "--out-dir", str(out), "--cpus", "1",
    ])
    assert result.exit_code == 0, result.output
    # Drop timestamp prefixes, preserving indentation within the JSON blocks.
    lines = (out / "logs" / "downstream-measure.log").read_text().splitlines()
    body = "\n".join(line.split("] ", 1)[-1] for line in lines)
    assert 'Requested settings:\n{\n  "cpus": 1,' in body
    assert 'Effective settings:\n{\n  "axes_file": null,' in body
    assert '\n  "section_interval_policy": "longest",\n' in body
    # Canonical block form: the title owns its line, the payload starts below it.
    assert "Requested settings: {" not in body
    assert "Effective settings: {" not in body
    # Final products are recorded inside the run log before it closes.
    saved = [line for line in body.splitlines() if line.startswith("[Saved] ")]
    assert any(line.endswith("metrics_summary.csv") for line in saved)
    assert any(line.endswith("metric_definitions.csv") for line in saved)


def test_measure_cli_tiny_end_to_end(tmp_path):
    masks = mask_dir(tmp_path)
    out = tmp_path / "out"
    result = RUNNER.invoke(
        app,
        ["downstream", "measure", "--mask-dir", str(masks), "--out-dir", str(out), "--cpus", "1"],
    )
    assert result.exit_code == 0, result.output
    assert (out / "metrics.csv").is_file()
    assert (out / "logs" / "downstream-measure.log").is_file()
    assert (out / "run_provenance.json").is_file()
    assert not (out / "log.txt").exists()

    images, source = write_coco_case(
        tmp_path,
        [coco_annotation(1, segmentation=[rectangle(0, 0, 4, 4)])],
    )
    coco_out = tmp_path / "coco"
    coco = RUNNER.invoke(
        app,
        [
            "downstream", "measure",
            "--coco-instances", str(source),
            "--input-images-dir", str(images),
            "--out-dir", str(coco_out),
            "--cpus", "1",
        ],
    )
    assert coco.exit_code == 0, coco.output

    # A crowd-only run is unsupported input: measurements exist, exit is nonzero.
    crowd_images, crowd_source = write_coco_case(
        tmp_path / "crowd",
        [coco_annotation(1, segmentation=[rectangle(0, 0, 4, 4)], iscrowd=1)],
    )
    crowd_out = tmp_path / "crowd-out"
    crowd = RUNNER.invoke(
        app,
        [
            "downstream", "measure",
            "--coco-instances", str(crowd_source),
            "--input-images-dir", str(crowd_images),
            "--out-dir", str(crowd_out),
            "--cpus", "1",
        ],
    )
    assert crowd.exit_code == 1
    assert (crowd_out / "metrics.csv").is_file()

    # Input errors exit 2 before anything is written.
    bad_out = tmp_path / "bad"
    bad = RUNNER.invoke(
        app,
        ["downstream", "measure", "--mask-dir", str(tmp_path / "missing"), "--out-dir", str(bad_out)],
    )
    assert bad.exit_code == 2
    assert not bad_out.exists()

    rejected = RUNNER.invoke(
        app,
        [
            "downstream", "measure",
            "--mask-dir", str(masks),
            "--out-dir", str(tmp_path / "c"),
            "--checkpoint", "m.pth",
        ],
    )
    assert rejected.exit_code == 2


def test_help_without_measure_dependencies(monkeypatch):
    monkeypatch.setitem(sys.modules, "skimage", None)
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)
    monkeypatch.setitem(sys.modules, "pycocotools", None)
    result = RUNNER.invoke(app, ["downstream", "measure", "--help"])
    assert result.exit_code == 0, result.output
    schema = export_cli_schema(LEAF)
    assert LEAF in schema["commands"]
    assert schema["commands"][LEAF]["parameters"]


def test_missing_measure_dependency_reports_the_install_hint(tmp_path, monkeypatch):
    masks = mask_dir(tmp_path)
    out = tmp_path / "out"
    monkeypatch.setitem(sys.modules, "skimage", None)
    result = RUNNER.invoke(
        app,
        ["downstream", "measure", "--mask-dir", str(masks), "--out-dir", str(out)],
    )
    assert result.exit_code == 2, result.output
    assert "otuformer[measure]" in result.output
    assert "ModuleNotFoundError" not in result.output
    assert not out.exists()

    monkeypatch.undo()
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)
    result = RUNNER.invoke(
        app,
        ["downstream", "measure", "--mask-dir", str(masks), "--out-dir", str(out)],
    )
    assert result.exit_code == 2, result.output
    assert "threadpoolctl" in result.output
    assert "otuformer[measure]" in result.output
    assert not out.exists()


def test_encoding_mismatch_names_the_alternatives(tmp_path):
    masks = tmp_path / "gray"
    gray = np.zeros((4, 4), dtype=np.uint8)
    gray[1:3, 1:3] = 1
    write_mask(masks / "a.png", gray)  # grayscale 0/1 under the alpha default
    out = tmp_path / "out"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "measure",
            "--mask-dir", str(masks),
            "--out-dir", str(out),
            "--cpus", "1",
        ],
    )
    assert result.exit_code == 1
    assert "defaults to alpha" in result.output
    assert "--mask-kind binary" in result.output
    with (out / "metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    # One reason code per object, not one per decoding attempt.
    assert json.loads(rows[0]["reason_codes_json"]) == ["unsupported_mask_mode"]


def test_skeleton_and_visualise_flags_reach_the_run(tmp_path):
    masks = mask_dir(tmp_path)
    out = tmp_path / "out"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "measure",
            "--mask-dir", str(masks),
            "--out-dir", str(out),
            "--visualise",
            "--skeleton-prune-length-px", "2",
            "--cpus", "1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "skeleton_paths.jsonl").is_file()
    assert (out / "visualisations").is_dir()
