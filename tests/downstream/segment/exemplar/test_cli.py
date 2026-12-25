"""Exemplar CLI leaf options, panels, rejections and end-to-end invocation."""

from __future__ import annotations

from pathlib import Path

import typer
from typer.testing import CliRunner

from otuformer.cli.main import app
from otuformer.downstream.segment.exemplar.artifacts import open_exemplar_product
from tests.downstream.segment.exemplar.support import (
    build_reference_manifest,
    write_target_images,
)
from tests.downstream.segment.support.segment_features import _checkpoint, _state

def _invoke(argv):
    # Use a fresh runner with an explicit environment and Rich width so help
    # wrapping cannot depend on suite order, a prior invocation, COLUMNS, or
    # Typer's import-time TERMINAL_WIDTH-derived MAX_WIDTH global.
    import typer.rich_utils as rich_utils

    previous_max_width = getattr(rich_utils, "MAX_WIDTH", None)
    try:
        rich_utils.MAX_WIDTH = 200
        return CliRunner().invoke(
            app,
            argv,
            terminal_width=200,
            color=False,
            env={"COLUMNS": "200", "LINES": "200", "NO_COLOR": "1", "TERMINAL_WIDTH": "200"},
        )
    finally:
        rich_utils.MAX_WIDTH = previous_max_width


def _exemplar_command():
    root = typer.main.get_command(app)
    return root.commands["downstream"].commands["segment"].commands["exemplar"]


def _subprocess_help(argv):
    """Render real CLI help in a fresh interpreter.

    Suite-order pollution can change Typer/Rich/Click module globals in-process;
    a clean subprocess pins the published help contract independently.
    """
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[4]
    env = dict(os.environ)
    env.update(
        {
            "COLUMNS": "200",
            "LINES": "200",
            "NO_COLOR": "1",
            "TERMINAL_WIDTH": "200",
            "PYTHONPATH": os.pathsep.join(
                [str(root / "src"), env.get("PYTHONPATH", "")]
            ).strip(os.pathsep),
        }
    )
    completed = subprocess.run(
        [sys.executable, "-c", "from otuformer.cli.main import app; app()", *argv],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, (completed.returncode, completed.stdout, completed.stderr)
    from click import unstyle

    # Presence-based color handling (FORCE_COLOR=0/NO_COLOR=1) can still emit
    # ANSI bold around option fragments; assert against rendered plain text.
    return unstyle(completed.stdout)


def test_exemplar_cli_options_order_panels_defaults_and_forbidden_absence():
    command = _exemplar_command()
    expected_order = [
        ("input_data", "--input-data", None),
        ("predictions", "--predictions", None),
        ("reference_data", "--reference-data", None),
        ("reference_manifest", "--reference-manifest", None),
        ("foreground_source", "--foreground-source", "auto"),
        ("coco_instances", "--coco-instances", None),
        ("truth_data", "--truth-data", None),
        ("categories", "--categories", None),
        ("assume_annotations_complete", "--assume-annotations-complete", False),
        ("input_bbox_format", "--input-bbox-format", "xywh"),
        ("checkpoint", "--checkpoint", None),
        ("spatial_input", "--spatial-input", None),
        ("feature_branch", "--feature-branch", "teacher"),
        ("feature_layers", "--feature-layers", None),
        ("feature_layer_preset", "--feature-layer-preset", None),
        ("feature_norm", "--feature-norm", "backbone"),
        ("feature_aggregation", "--feature-aggregation", None),
        ("feature_fusion", "--feature-fusion", "single-stage"),
        ("extract_size", "--extract-size", "auto"),
        ("input_images_dir", "--input-images-dir", None),
        ("basis_artifact", "--basis-artifact", None),
        ("support_type", "--support-type", None),
        ("reference_mode", "--reference-mode", "multi-shot"),
        ("fusion_mode", "--fusion-mode", "prototype"),
        ("feature_view", "--feature-view", "raw"),
        ("calibration_data", "--calibration-data", None),
        ("calibration_coco_instances", "--calibration-coco-instances", None),
        ("megaregion_distance_px", "--megaregion-distance-px", 5.0),
        ("boundary_tolerance_px", "--boundary-tolerance-px", None),
        ("connectivity", "--connectivity", 8),
        ("counts_reference", "--counts-reference", None),
        ("device", "--device", "auto"),
        ("deterministic", "--deterministic", False),
        ("batch_size", "--batch-size", 32),
        ("num_workers", "--num-workers", 4),
        ("cpus", "--cpus", 8),
        ("out_dir", "--out-dir", None),
        ("overwrite", "--overwrite", False),
        ("resume", "--resume", False),
        ("save_object_crops", "--save-object-crops", "none"),
        ("save_masked_image", "--save-masked-image", "none"),
        ("save_overlay", "--save-overlay", "none"),
        ("save_support", "--save-support", "none"),
        ("output_bbox_format", "--output-bbox-format", "xywh"),
        ("coco_representation", "--coco-representation", "both"),
        ("coco_mask_format", "--coco-mask-format", "rle"),
        ("export_components", "--export-components", False),
        ("save_basis", "--save-basis", None),
    ]
    assert [(p.name, p.opts[0], p.default) for p in command.params] == expected_order
    panels = {
        "input_data": "Input and identity",
        "predictions": "Input and identity",
        "reference_data": "Input and identity",
        "reference_manifest": "Input and identity",
        "foreground_source": "Input and identity",
        "coco_instances": "Input and identity",
        "checkpoint": "Feature source",
        "basis_artifact": "Feature source",
        "support_type": "Exemplar",
        "calibration_coco_instances": "Exemplar",
        "megaregion_distance_px": "Exemplar",
        "truth_data": "Input and identity",
        "categories": "Input and identity",
        "assume_annotations_complete": "Input and identity",
        "input_bbox_format": "Input and identity",
        "counts_reference": "Evaluation and reporting",
        "device": "Runtime and reproducibility",
        "deterministic": "Runtime and reproducibility",
        "cpus": "Runtime and reproducibility",
        "out_dir": "Output and safety",
        "save_basis": "Output and safety",
    }
    by_name = {param.name: param for param in command.params}
    for name, panel in panels.items():
        assert getattr(by_name[name], "rich_help_panel", None) == panel
    assert by_name["out_dir"].required is True
    opts = {opt for param in command.params for opt in param.opts}
    for forbidden in (
        "--seed",
        "--region-resolution",
        "--method",
        "--k",
        "--prototypes",
        "--feature-source",
        "--counts-reference-semantics",
        "--tile-size",
        "--tta-scales",
        "--refine-boundaries",
        "--group-column",
        "--manual-rank",
    ):
        assert forbidden not in opts
    help_text = _subprocess_help(["downstream", "segment", "exemplar", "--help"])
    assert "--reference-manifest" in help_text
    assert "--reference-data" in help_text
    assert "--foreground-source" in help_text
    assert "--support-type" in help_text
    assert "--export-components" in help_text
    assert "--save-basis" in help_text
    assert "--save-support" in help_text
    assert "--region-resolution" not in help_text
    top_help = _subprocess_help(["downstream", "segment", "--help"])
    assert "exemplar" in top_help


def test_exemplar_cli_rejects_invalid_request_combinations(tmp_path):
    result = _invoke(
        [
            "downstream",
            "segment",
            "exemplar",
            "--out-dir",
            str(tmp_path / "out"),
            "--feature-fusion",
            "same-grid",
        ]
    )
    assert result.exit_code != 0
    assert "rejected" in result.output
    result = _invoke(
        [
            "downstream",
            "segment",
            "exemplar",
            "--out-dir",
            str(tmp_path / "out"),
            "--connectivity",
            "6",
        ]
    )
    assert result.exit_code != 0 and "connectivity" in result.output
    result = _invoke(
        [
            "downstream",
            "segment",
            "exemplar",
            "--out-dir",
            str(tmp_path / "out"),
            "--counts-reference",
            "count_col",
        ]
    )
    assert result.exit_code != 0
    result = _invoke(
        [
            "downstream",
            "segment",
            "exemplar",
            "--out-dir",
            str(tmp_path / "out"),
            "--counts-reference-semantics",
            "instances",
        ]
    )
    assert result.exit_code != 0 and "No such option" in result.output
    product = tmp_path / "product"
    product.mkdir()
    result = _invoke(
        [
            "downstream",
            "segment",
            "exemplar",
            "--out-dir",
            str(tmp_path / "eval-out"),
            "--predictions",
            str(product),
            "--truth-data",
            str(tmp_path / "truth.csv"),
            "--coco-instances",
            str(tmp_path / "coco.json"),
            "--resume",
        ]
    )
    assert result.exit_code != 0 and "inactive" in result.output
    result = _invoke(
        [
            "downstream",
            "segment",
            "exemplar",
            "--out-dir",
            str(tmp_path / "eval-out"),
            "--predictions",
            str(product),
            "--truth-data",
            str(tmp_path / "truth.csv"),
            "--coco-instances",
            str(tmp_path / "coco.json"),
            "--save-support",
            "png",
        ]
    )
    assert result.exit_code != 0 and "inactive" in result.output
    result = _invoke(
        [
            "downstream",
            "segment",
            "exemplar",
            "--out-dir",
            str(tmp_path / "out"),
            "--region-resolution",
            "model-view",
        ]
    )
    assert result.exit_code != 0


def test_exemplar_cli_runs_checkpoint_inference_through_product_writer(tmp_path):
    images = tmp_path / "images"
    targets, _paths = write_target_images(images, keys=("t1.png", "t2.png"))
    manifest_path, _payload = build_reference_manifest(
        tmp_path / "manifest", keys=("ref-a",)
    )
    checkpoint = _checkpoint(
        tmp_path / "ssl.pth", {"teacher": _state(9, size=32)}, size=32
    )
    out = tmp_path / "matching"
    result = _invoke(
        [
            "downstream",
            "segment",
            "exemplar",
            "--checkpoint",
            str(checkpoint),
            "--input-images-dir",
            str(images),
            "--input-data",
            str(targets),
            "--reference-manifest",
            str(manifest_path),
            "--support-type",
            "mask",
            "--export-components",
            "--out-dir",
            str(out),
        ]
    )
    assert result.exit_code == 0, result.output
    assert "segment exemplar: complete" in result.output
    product = open_exemplar_product(out)
    assert product.requested_keys == ("t1.png", "t2.png")
    assert product.manifest["component_export"] == {"enabled": True, "connectivity": 8}
    assert (out / ".batch-resume" / "final.json").is_file()
    for key in product.requested_keys:
        record = product.records[key]
        assert bool(record.prediction.support.all())
        if record.status == "not_found":
            assert not record.prediction.labels.any()
            assert record.score is None and record.score_basis is None


def test_exemplar_cli_save_support_png_writes_optional_support_file(tmp_path):
    images = tmp_path / "images"
    targets, _paths = write_target_images(images, keys=("t1.png", "t2.png"))
    manifest_path, _payload = build_reference_manifest(
        tmp_path / "manifest", keys=("ref-a",)
    )
    checkpoint = _checkpoint(
        tmp_path / "ssl.pth", {"teacher": _state(9, size=32)}, size=32
    )
    out = tmp_path / "matching"
    result = _invoke(
        [
            "downstream",
            "segment",
            "exemplar",
            "--checkpoint",
            str(checkpoint),
            "--input-images-dir",
            str(images),
            "--input-data",
            str(targets),
            "--reference-manifest",
            str(manifest_path),
            "--support-type",
            "mask",
            "--save-support",
            "png",
            "--out-dir",
            str(out),
        ]
    )
    assert result.exit_code == 0, result.output
    product = open_exemplar_product(out)
    assert product.manifest["output_settings"]["save_support"] == "png"
    for key in product.requested_keys:
        record = product.records[key]
        assert record.support_path == f"labels/{Path(key).stem}.support.png"
        assert (out / record.support_path).is_file()


def test_exemplar_runtime_rejects_support_label_collision_before_writes(tmp_path):
    manifest_path, _payload = build_reference_manifest(
        tmp_path / "manifest", keys=("ref-a",)
    )
    checkpoint = _checkpoint(
        tmp_path / "ssl.pth", {"teacher": _state(9, size=32)}, size=32
    )
    for order, keys in enumerate(
        (("t1.png", "t1.support.png"), ("t1.support.png", "t1.png"))
    ):
        case = tmp_path / f"case-{order}"
        images = case / "images"
        targets, _paths = write_target_images(images, keys=keys)
        out = case / "matching"
        result = _invoke(
            [
                "downstream",
                "segment",
                "exemplar",
                "--checkpoint",
                str(checkpoint),
                "--input-images-dir",
                str(images),
                "--input-data",
                str(targets),
                "--reference-manifest",
                str(manifest_path),
                "--support-type",
                "mask",
                "--save-support",
                "png",
                "--out-dir",
                str(out),
            ]
        )
        assert result.exit_code != 0
        assert "collision" in result.output
        assert not (out / "labels").exists()


def test_published_exemplar_quick_start_invocation(tmp_path):
    import shlex

    from PIL import Image
    from tests.downstream.segment.support.fixtures import write_csv, write_image

    docs = (Path(__file__).resolve().parents[4] / "docs/commands/downstream-segment-exemplar.md").read_text()
    quick = docs.split("### Quick Start", 1)[1].split("`refs.csv` is", 1)[0]
    line = next(
        item.strip()
        for item in quick.splitlines()
        if item.strip().startswith("otuformer downstream segment exemplar ")
    )
    images = tmp_path / "images"
    targets, _ = write_target_images(images, keys=("t1.png", "t2.png"))
    write_image(images / "ref.png", size=(32, 32))
    Image.new("L", (32, 32), 255).save(tmp_path / "mask.png")
    refs = write_csv(
        tmp_path / "refs.csv", ["id", "image", "mask"], [["ref1", "ref.png", "mask.png"]]
    )
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(9, size=32)}, size=32)
    replacements = {
        "ssl.pth": str(checkpoint),
        "images": str(images),
        "refs.csv": str(refs),
        "targets.csv": str(targets),
        "matching": str(tmp_path / "matching"),
    }
    tokens = shlex.split(line)
    argv = []
    for token in tokens[1:]:
        argv.append(replacements.get(token, token))
    result = _invoke(argv)
    assert result.exit_code == 0, result.output
    assert (tmp_path / "matching" / "manifest.json").is_file()


def test_exemplar_overwrite_clears_existing_recovery_and_writes_cli_log(tmp_path):
    from tests.downstream.segment.support.fixtures import write_image

    images = tmp_path / "images"
    targets, _ = write_target_images(images, keys=("t1.png", "t2.png"))
    write_image(images / "ref.png", size=(32, 32))
    refs = __import__("tests.downstream.segment.support.fixtures", fromlist=["write_csv"]).write_csv(
        tmp_path / "refs.csv", ["image", "mask"], [["ref.png", "mask.png"]]
    )
    from PIL import Image
    Image.new("L", (32, 32), 255).save(tmp_path / "mask.png")
    manifest_path, _payload = build_reference_manifest(tmp_path / "manifest")
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(9, size=32)}, size=32)
    base = [
        "downstream", "segment", "exemplar",
        "--checkpoint", str(checkpoint),
        "--input-images-dir", str(images),
        "--input-data", str(targets),
        "--reference-manifest", str(manifest_path),
        "--support-type", "mask",
    ]
    out = tmp_path / "matching"
    first = _invoke([*base, "--out-dir", str(out), "--cpus", "1", "--num-workers", "0"])
    assert first.exit_code == 0, first.output
    log = out / "logs" / "downstream-segment-exemplar.log"
    assert log.is_file()
    first_log = log.read_text()
    assert "Command: " in first_log
    assert "Requested settings:" in first_log and "Effective settings:" in first_log
    assert "[Info] Segment exemplar: started" in first_log
    assert "[Info] Segment exemplar: complete" in first_log
    assert "\r" not in first_log and "\x1b" not in first_log
    (out / "operator-sentinel.txt").write_text("stale")
    second = _invoke(
        [*base, "--out-dir", str(out), "--overwrite", "--cpus", "1", "--num-workers", "0"]
    )
    assert second.exit_code == 0, second.output
    assert not (out / "operator-sentinel.txt").exists()
    second_log = log.read_text()
    assert second_log.count("[Info] Segment exemplar: started") == 1
    assert "[Info] Segment exemplar: complete" in second_log
    assert "--overwrite" in second_log
