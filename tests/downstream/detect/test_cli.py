"""Task 10 CLI surface, help, panel and option-conflict tests."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from click.testing import CliRunner
from typer.main import get_command

from otuformer.cli.main import app

_ANSI_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")


def _run(args):
    return CliRunner().invoke(get_command(app), args)


TRAIN_OPTIONS = {
    "--train-data", "--val-data", "--coco-instances", "--categories",
    "--assume-annotations-complete", "--input-bbox-format", "--group-column",
    "--checkpoint", "--spatial-input", "--input-images-dir", "--feature-branch",
    "--feature-layers", "--feature-layer-preset", "--feature-norm",
    "--feature-aggregation", "--feature-fusion", "--extract-size",
    "--detection-level-policy", "--detection-levels", "--detection-token-budget",
    "--one-to-one-queries", "--one-to-many-queries",
    "--num-denoising", "--rpe-hidden-dim", "--learn-query-content",
    "--learning-rate", "--weight-decay", "--max-epochs", "--lr-schedule",
    "--warmup-epochs", "--trainable-blocks", "--backbone-learning-rate",
    "--select-by", "--early-stopping-patience", "--save-every-epochs",
    "--resume", "--augmentation", "--long-tail", "--drw-start-fraction",
    "--drw-ramp-fraction", "--batch-size", "--num-workers", "--device",
    "--seed", "--deterministic", "--cpus", "--out-dir", "--overwrite",
}
PREDICT_OPTIONS = {
    "--head", "--input-data", "--categories", "--checkpoint", "--spatial-input",
    "--input-images-dir", "--feature-branch", "--feature-layers",
    "--feature-layer-preset", "--feature-norm", "--feature-aggregation",
    "--feature-fusion", "--tta-scales", "--min-score", "--max-detections",
    "--nms-iou", "--save-overlay", "--save-object-crops",
    "--save-masked-image", "--output-bbox-format", "--device",
    "--batch-size", "--num-workers", "--cpus", "--seed", "--deterministic", "--resume",
    "--out-dir", "--overwrite",
}
EVALUATE_OPTIONS = {
    "--predictions", "--truth-data", "--coco-instances", "--categories",
    "--assume-annotations-complete", "--input-bbox-format", "--score-threshold",
    "--iou-threshold", "--max-detections", "--max-dets", "--cpus",
    "--out-dir", "--overwrite",
}
FORBIDDEN = {
    "--tile-size", "--inference-mode", "--tile-overlap", "--task",
    "--mask-kind", "--mask-dir", "--head-arch",
    "--feature-patch-pool", "--readout-artifact",
}


def test_detection_cli_inventory_is_complete():
    from otuformer.cli_schema import export_cli_schema

    schema = export_cli_schema()["commands"]
    expected = {
        "downstream detect train": TRAIN_OPTIONS,
        "downstream detect predict": PREDICT_OPTIONS,
        "downstream detect evaluate": EVALUATE_OPTIONS,
    }
    for leaf, options in expected.items():
        params = schema[leaf]["parameters"]
        actual = {opt for p in params for opt in p["opts"] + p["secondary_opts"]}
        assert actual == options, leaf
        assert not (actual & FORBIDDEN), leaf
        by_name = {p["name"]: p for p in params}
        if leaf.endswith("train"):
            assert by_name["learning_rate"]["default"]["value"] == 1e-4
            assert by_name["weight_decay"]["default"]["value"] == 1e-4
            assert by_name["max_epochs"]["default"]["value"] == 50
            assert by_name["lr_schedule"]["default"]["value"] == "constant"
            assert by_name["warmup_epochs"]["default"]["value"] == 0.0
            assert by_name["trainable_blocks"]["default"]["value"] == 0
            assert by_name["augmentation"]["default"]["value"] == "none"
            assert by_name["long_tail"]["default"]["value"] == "none"
            assert by_name["select_by"]["default"]["value"] == "ap"
            assert by_name["batch_size"]["default"]["value"] == 4
            assert by_name["num_workers"]["default"]["value"] == 4
            assert by_name["device"]["default"]["value"] == "auto"
            assert by_name["seed"]["default"]["value"] == 42
            assert by_name["cpus"]["default"]["value"] == 8
            assert by_name["detection_level_policy"]["default"]["value"] == "selected"
            assert by_name["detection_token_budget"]["default"]["value"] == 4096
            assert by_name["one_to_one_queries"]["default"]["value"] == 300
            assert by_name["one_to_many_queries"]["default"]["value"] == 0
            assert by_name["num_denoising"]["default"]["value"] == 100
            assert by_name["rpe_hidden_dim"]["default"]["value"] == 224
            assert "num_queries" not in by_name
            assert by_name["learn_query_content"]["default"]["value"] == "true"
            assert by_name["learn_query_content"]["type"] == "text"
            assert by_name["learn_query_content"]["is_flag"] is False
            assert by_name["learn_query_content"]["secondary_opts"] == []
        if leaf.endswith("predict"):
            assert by_name["feature_fusion"]["default"] == {"kind": "null"}
            assert by_name["min_score"]["default"]["value"] == 0.001
            assert by_name["max_detections"]["default"]["value"] == 100
            assert by_name["nms_iou"]["default"]["value"] == 0.5
            assert by_name["save_overlay"]["default"]["value"] == "none"
            assert by_name["output_bbox_format"]["default"]["value"] == "xywh"
        if leaf.endswith("evaluate"):
            assert by_name["score_threshold"]["default"]["value"] == 0.5
            assert by_name["iou_threshold"]["default"]["value"] == 0.5
            assert by_name["max_detections"]["default"]["value"] == 100
            assert "device" not in by_name
            assert "checkpoint" not in by_name


def test_help_lists_leaves_panels_and_docs_without_forbidden_flags():
    group = _run(["downstream", "detect", "--help"])
    assert group.exit_code == 0
    for leaf in ("train", "predict", "evaluate"):
        assert leaf in group.output

    train = _run(["downstream", "detect", "train", "--help"])
    assert train.exit_code == 0
    panels = [
        "Input and identity", "Feature source", "Model", "Optimization",
        "Augmentation", "Validation and checkpoints",
        "Runtime and reproducibility", "Output and safety",
    ]
    compact_train = "".join(_ANSI_RE.sub("", train.output).split())
    plain_help = _ANSI_RE.sub("", train.output)
    positions = [plain_help.find(name) for name in panels]
    assert all(pos >= 0 for pos in positions)
    assert positions == sorted(positions)
    for flag in FORBIDDEN:
        assert flag not in compact_train

    for leaf, options, expected_panels in (
        ("predict", PREDICT_OPTIONS, [
            "Input and identity", "Feature source", "Inference",
            "Runtime and reproducibility", "Output and safety",
        ]),
        ("evaluate", EVALUATE_OPTIONS, [
            "Input and identity", "Evaluation and reporting",
            "Runtime and reproducibility", "Output and safety",
        ]),
    ):
        result = _run(["downstream", "detect", leaf, "--help"])
        assert result.exit_code == 0
        plain_result = _ANSI_RE.sub("", result.output)
        compact_result = "".join(plain_result.split())
        positions = [plain_result.find(name) for name in expected_panels]
        assert all(pos >= 0 for pos in positions)
        assert positions == sorted(positions)
        for flag in FORBIDDEN:
            assert flag not in compact_result
        assert "downstream-detect.md" in compact_result
    assert "--no-learn-query-content" not in compact_train
    assert "--num-queries" not in compact_train


def test_callbacks_forward_explicit_options_and_values(monkeypatch):
    from otuformer.downstream.detect import runtime

    captured = {}

    def fake_train(values, *, explicit_options, command_line):
        captured["train"] = (values, explicit_options, command_line)

    monkeypatch.setattr(runtime, "run_detect_train", fake_train)
    result = _run([
        "downstream", "detect", "train",
        "--train-data", "train.csv", "--val-data", "val.csv",
        "--coco-instances", "instances.json", "--checkpoint", "ssl.pth",
        "--input-images-dir", "images", "--learn-query-content", "false",
        "--categories", "Head", "--categories", "Pronotum",
        "--detection-level-policy", "selected", "--detection-levels", "0",
        "--detection-levels", "2", "--num-workers", "2", "--out-dir", "out",
    ])
    assert result.exit_code == 0, result.output
    values, explicit, command = captured["train"]
    assert values["learn_query_content"] is False
    assert values["categories"] == ("Head", "Pronotum")
    assert values["detection_levels"] == (0, 2)
    assert values["num_workers"] == 2
    assert "learn_query_content" in explicit
    assert "categories" in explicit
    assert "detection_levels" in explicit
    assert "--learn-query-content false" in command

    result = _run([
        "downstream", "detect", "train",
        "--train-data", "train.csv", "--val-data", "val.csv",
        "--coco-instances", "instances.json", "--checkpoint", "ssl.pth",
        "--input-images-dir", "images", "--one-to-one-queries", "120",
        "--one-to-many-queries", "0", "--num-denoising", "40",
        "--rpe-hidden-dim", "64", "--out-dir", "out",
    ])
    assert result.exit_code == 0, result.output
    values, explicit, _command = captured["train"]
    assert values["one_to_one_queries"] == 120
    assert values["one_to_many_queries"] == 0
    assert values["num_denoising"] == 40
    assert values["rpe_hidden_dim"] == 64
    assert "rpe_hidden_dim" in explicit
    # The former --num-queries spelling is removed from the CLI.
    result = _run([
        "downstream", "detect", "train",
        "--train-data", "train.csv", "--val-data", "val.csv",
        "--coco-instances", "instances.json", "--checkpoint", "ssl.pth",
        "--input-images-dir", "images", "--num-queries", "96",
        "--out-dir", "out",
    ])
    assert result.exit_code == 2

    monkeypatch.setattr(
        runtime, "run_detect_predict",
        lambda *a, **k: {"status": "complete"},
    )
    result = _run([
        "downstream", "detect", "predict", "--head", "head.pth",
        "--checkpoint", "ssl.pth", "--input-images-dir", "images",
        "--out-dir", "out",
    ])
    assert result.exit_code == 0

    from types import SimpleNamespace

    monkeypatch.setattr(
        runtime, "run_detect_evaluate",
        lambda *a, **k: SimpleNamespace(metrics={"status": "complete"}),
    )
    result = _run([
        "downstream", "detect", "evaluate", "--predictions", "pred",
        "--truth-data", "truth.csv", "--coco-instances", "instances.json",
        "--out-dir", "out",
    ])
    assert result.exit_code == 0


def test_shared_help_and_panels_follow_conventions():
    detect = get_command(app).commands["downstream"].commands["detect"]
    train = detect.commands["train"]
    predict = detect.commands["predict"]
    evaluate = detect.commands["evaluate"]
    train_params = {p.name: p for p in train.params}
    predict_params = {p.name: p for p in predict.params}
    evaluate_params = {p.name: p for p in evaluate.params}
    assert train_params["train_data"].rich_help_panel == "Input and identity"
    assert train_params["resume"].rich_help_panel == "Output and safety"
    assert train_params["augmentation"].rich_help_panel == "Augmentation"
    assert train_params["out_dir"].rich_help_panel == "Output and safety"
    assert predict_params["save_overlay"].rich_help_panel == "Output and safety"
    assert predict_params["output_bbox_format"].rich_help_panel == "Output and safety"
    assert predict_params["resume"].rich_help_panel == "Output and safety"
    assert evaluate_params["predictions"].rich_help_panel == "Input and identity"
    assert evaluate_params["score_threshold"].rich_help_panel == "Evaluation and reporting"
    for name in (
        "checkpoint", "spatial_input", "feature_branch", "feature_layers",
        "feature_layer_preset", "feature_norm", "feature_aggregation",
        "feature_fusion", "num_workers", "cpus",
    ):
        assert train_params[name].help == predict_params[name].help, name
    for name in ("assume_annotations_complete", "input_bbox_format", "coco_instances"):
        assert train_params[name].help == evaluate_params[name].help, name


def test_learn_query_content_values_and_legacy_flag_rejected(monkeypatch):
    from otuformer.downstream.detect import runtime

    called = []
    monkeypatch.setattr(runtime, "run_detect_train", lambda *a, **k: called.append(1))
    base = [
        "downstream", "detect", "train",
        "--train-data", "train.csv", "--val-data", "val.csv",
        "--coco-instances", "instances.json", "--checkpoint", "ssl.pth",
        "--input-images-dir", "images", "--out-dir", "out",
    ]
    result = _run(base + ["--learn-query-content", "true"])
    assert result.exit_code == 0, result.output
    result = _run(base + ["--learn-query-content", "false"])
    assert result.exit_code == 0, result.output
    result = _run(base + ["--learn-query-content", "maybe"])
    assert result.exit_code == 2
    assert "true or false" in result.output
    result = _run(base + ["--no-learn-query-content"])
    assert result.exit_code == 2
    assert len(called) == 2


def test_explicit_option_conflicts_fail_before_output_mutation(tmp_path):
    base = {
        "train": [
            "downstream", "detect", "train",
            "--train-data", "t.csv", "--val-data", "v.csv",
            "--coco-instances", "c.json", "--input-images-dir", "images",
            "--out-dir", str(tmp_path / "never"),
        ],
        "predict": [
            "downstream", "detect", "predict", "--head", "head.pth",
            "--checkpoint", "ssl.pth", "--input-images-dir", "images",
            "--out-dir", str(tmp_path / "never"),
        ],
        "evaluate": [
            "downstream", "detect", "evaluate", "--predictions", "pred",
            "--truth-data", "truth.csv", "--coco-instances", "c.json",
            "--out-dir", str(tmp_path / "never"),
        ],
    }
    conflicts = [
        ("train", ["--spatial-input", "cache", "--augmentation", "conservative"]),
        ("train", ["--checkpoint", "a.pth", "--spatial-input", "cache"]),
        ("train", ["--checkpoint", "a.pth", "--feature-layers", "blocks.0", "--feature-layer-preset", "last"]),
        ("train", ["--checkpoint", "a.pth", "--detection-level-policy", "all", "--detection-levels", "0"]),
        ("train", ["--checkpoint", "a.pth", "--detection-level-policy", "selected", "--detection-token-budget", "10"]),
        ("train", ["--checkpoint", "a.pth", "--warmup-epochs", "0.5"]),
        ("train", ["--checkpoint", "a.pth", "--drw-start-fraction", "0.1"]),
        ("train", ["--checkpoint", "a.pth", "--trainable-blocks", "0", "--backbone-learning-rate", "0.01"]),
        ("train", ["--checkpoint", "a.pth", "--resume", "s.pth", "--overwrite"]),
        ("train", ["--num-queries", "81"]),
        ("train", ["--one-to-many-queries", "-1"]),
        ("train", ["--num-denoising", "-1"]),
        ("train", ["--rpe-hidden-dim", "0"]),
        ("predict", ["--nms-iou", "0.6"]),
        ("predict", ["--spatial-input", "cache", "--tta-scales", "96"]),
        ("predict", ["--resume", "--overwrite"]),
        ("evaluate", ["--max-dets", "1", "--max-dets", "10", "--max-dets", "100", "--max-detections", "5"]),
        ("evaluate", ["--score-threshold", "1.5"]),
    ]
    for operation, extra in conflicts:
        args = base[operation] + extra
        # Provide checkpoint for train cases that did not name one explicitly
        # and remove the default checkpoint when a conflict supplies one.
        if operation == "train" and "--checkpoint" not in args and "--spatial-input" in args:
            pass
        elif operation == "train" and "--checkpoint" not in args and "--spatial-input" not in args:
            args += ["--checkpoint", "a.pth", "--input-images-dir", "images"]
        elif operation == "train" and args.count("--checkpoint") > 1:
            first = args.index("--checkpoint")
            # base has no checkpoint, so duplicates only if extra listed it once
        result = _run(args)
        assert result.exit_code == 2, (operation, extra, result.output)
        assert not (tmp_path / "never").exists()


def test_help_import_stays_light():
    script = (
        "import sys; from otuformer.cli.main import app; "
        "heavy=[m for m in ('torch','torchvision','timm','PIL') if m in sys.modules]; "
        "print(','.join(heavy))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True,
        cwd=Path(__file__).resolve().parents[3],
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == ""


def test_predict_export_modes_defaults_and_validation(tmp_path):
    from otuformer.downstream.detect.runtime import validate_detect_request

    request = {
        "head": tmp_path / "head.pth",
        "checkpoint": tmp_path / "encoder.pth",
        "input_images_dir": tmp_path / "images",
        "out_dir": tmp_path / "out",
    }
    values = validate_detect_request("predict", request)
    assert values["batch_size"] == 4
    assert values["save_overlay"] == "none"
    assert values["save_object_crops"] == "none"
    assert values["save_masked_image"] == "none"
    for key, bad in (
        ("save_overlay", "outline"),
        ("save_object_crops", "megacrops"),
        ("save_masked_image", "alpha"),
    ):
        with pytest.raises(ValueError):
            validate_detect_request("predict", {**request, key: bad})
