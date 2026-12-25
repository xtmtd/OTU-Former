"""Cross-command acceptance matrix for training and inference consistency."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch
from typer.main import get_command
from typer.testing import CliRunner

from otuformer.cli.main import app
from otuformer.cli_schema import validate_parameters
from otuformer.training.epoch_reporting import (
    EpochSummary,
    format_epoch_summary,
    format_training_end,
)

RUNNER = CliRunner()
TRAINERS = (
    "pretrain",
    "finetune",
    "downstream classify train",
    "downstream segment semantic train",
    "downstream detect train",
)
TTA_SUPPORTED = {
    "extract",
    "downstream classify predict",
    "downstream classify retrieve",
    "downstream classify knn",
    "downstream classify calibrate",
    "downstream segment semantic predict",
    "downstream detect predict",
}
TTA_PANELS = {
    name: "Feature source" if name == "extract" else "Inference"
    for name in TTA_SUPPORTED
}


def _leaves():
    found = {}

    def walk(command, path=()):
        children = getattr(command, "commands", None)
        if children:
            for name, child in children.items():
                walk(child, path + (name,))
            return
        found[" ".join(path)] = command

    walk(get_command(app))
    return found


def _proposal_inputs(command):
    if command == "pretrain":
        return {
            "out_dir": "out",
            "input_images_dir": "images",
            "model_name": "vit_tiny_patch16_224",
            "ssl_method": "relational",
        }
    if command == "finetune":
        return {
            "out_dir": "out",
            "train_data": "train.csv",
            "input_images_dir": "images",
        }
    values = {
        "out_dir": "out",
        "train_data": "train.csv",
        "val_data": "val.csv",
        "checkpoint": "ssl.pth",
        "input_images_dir": "images",
    }
    if command != "downstream classify train":
        values["coco_instances"] = "annotations.json"
    return values


def _strict_cli_args(command, out_dir: Path):
    base = ["otuformer", *command.split()]
    if command == "pretrain":
        return base + [
            "--input-images-dir",
            str(out_dir / "missing-images"),
            "--out-dir",
            str(out_dir / "run"),
            "--deterministic",
            "--device",
            "cuda",
        ]
    if command == "finetune":
        return base + [
            "--train-data",
            str(out_dir / "missing.csv"),
            "--input-images-dir",
            str(out_dir / "missing-images"),
            "--out-dir",
            str(out_dir / "run"),
            "--deterministic",
            "--device",
            "cuda",
        ]
    if command == "downstream classify train":
        return base + [
            "--train-data",
            str(out_dir / "missing.csv"),
            "--val-data",
            str(out_dir / "missing-val.csv"),
            "--checkpoint",
            str(out_dir / "missing.pth"),
            "--input-images-dir",
            str(out_dir / "missing-images"),
            "--out-dir",
            str(out_dir / "run"),
            "--deterministic",
            "--device",
            "cuda",
        ]
    return base + [
        "--train-data",
        str(out_dir / "missing.csv"),
        "--val-data",
        str(out_dir / "missing-val.csv"),
        "--coco-instances",
        str(out_dir / "missing.json"),
        "--checkpoint",
        str(out_dir / "missing.pth"),
        "--input-images-dir",
        str(out_dir / "missing-images"),
        "--out-dir",
        str(out_dir / "run"),
        "--deterministic",
        "--device",
        "cuda",
    ]


def test_training_warmup_props_and_strict_preflight_matrix(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for command in TRAINERS:
        omitted = validate_parameters(
            command, {**_proposal_inputs(command), "lr_schedule": "warmup-cosine"}
        )
        assert omitted["values"]["warmup_epochs"] == 3.0, command
        constant = validate_parameters(
            command, {**_proposal_inputs(command), "lr_schedule": "constant"}
        )
        assert constant["values"]["warmup_epochs"] == 0.0, command
        inherited = validate_parameters(
            command, {**_proposal_inputs(command), "resume": "latest.pth"}
        )
        assert inherited["provenance"]["warmup_epochs"] == "omitted-inherited", command
        assert inherited["provenance"]["lr_schedule"] == "omitted-inherited", command

        out_dir = tmp_path / command.replace(" ", "_")
        args = _strict_cli_args(command, out_dir)
        result = RUNNER.invoke(app, args[1:], color=False)
        assert result.exit_code != 0, command
        details = result.output + (
            f" {result.exception}" if result.exception is not None else ""
        )
        assert "strict determinism requires an available CUDA device" in details, (
            command,
            details,
        )
        assert "finished status=completed" not in result.output
        assert not (out_dir / "run").exists(), command


def test_segment_semantic_train_max_epochs_default_is_100():
    from otuformer.cli_schema import export_cli_schema

    parameters = export_cli_schema()["commands"][
        "downstream segment semantic train"
    ]["parameters"]
    option = next(item for item in parameters if item["name"] == "max_epochs")
    assert option["default"] == {"kind": "value", "value": 100}


def test_training_non_tty_summary_matrix():
    summaries = {
        "Pretrain": dict(
            components={"global_loss": 2.0, "local_loss": 2.1, "mask_loss": 1.0, "cos": 0.4, "mom": 0.99},
            validation={},
            monitor=None,
            monitor_value=None,
            best_epoch=None,
            best_value=None,
            lr_groups={"lr": 0.001},
        ),
        "Finetune": dict(
            components={"loss_main": 2.0, "loss_compact": 0.2},
            validation={},
            monitor=None,
            monitor_value=None,
            best_epoch=None,
            best_value=None,
            lr_groups={"backbone_lr": 0.001, "head_lr": 0.002},
        ),
        "Classify": dict(
            components={},
            validation={"accuracy": 0.75},
            monitor="accuracy",
            monitor_value=0.75,
            best_epoch=1,
            best_value=0.75,
            lr_groups={"head_lr": 0.001},
        ),
        "Segment": dict(
            components={"ce": 0.4, "dice": 0.3},
            validation={"foreground_miou": 0.6},
            monitor="miou",
            monitor_value=0.6,
            best_epoch=1,
            best_value=0.6,
            lr_groups={"backbone_lr": 0.001},
        ),
        "Detect": dict(
            components={"vfl": 0.2, "l1": 0.1, "giou": 0.3},
            validation={"val_ap": 0.4},
            monitor="ap",
            monitor_value=0.4,
            best_epoch=1,
            best_value=0.4,
            lr_groups={"head_lr": 0.001, "backbone_lr": 0.002},
        ),
    }
    for task, fields in summaries.items():
        line = format_epoch_summary(
            EpochSummary(
                task=task,
                epoch=1,
                total_epochs=2,
                optimizer_update=4,
                train_loss=1.5,
                elapsed_seconds=1.25,
                **fields,
            )
        )
        assert line.startswith(f"[Info] {task} train: epoch_complete "), line
        assert "\x1b" not in line and "\r" not in line and "\n" not in line, line
        if task in {"Pretrain", "Finetune"}:
            assert "monitor=" not in line and "best_" not in line, line
            assert "n/a" not in line, line
        else:
            assert "monitor=" in line and "best_epoch=" in line, line
        selection = "final_latest" if task in {"Pretrain", "Finetune"} else "monitor"
        end = format_training_end(
            task,
            status="completed",
            reason="horizon",
            epoch=2,
            optimizer_update=8,
            selection=selection,
            monitor=fields["monitor"],
            best_epoch=fields["best_epoch"],
            best_value=fields["best_value"],
        )
        assert end.startswith(f"[Info] {task} train: finished status=completed "), end
        assert "\x1b" not in end and "\r" not in end and "\n" not in end, end


def test_tta_option_matrix_supported_and_excluded_leaves():
    leaves = _leaves()
    with_option = {}
    for name, command in leaves.items():
        option = next(
            (
                parameter
                for parameter in command.params
                if "--tta-scales" in getattr(parameter, "opts", ())
            ),
            None,
        )
        if option is not None:
            with_option[name] = option
    assert set(with_option) == TTA_SUPPORTED
    for name, option in with_option.items():
        assert option.rich_help_panel == TTA_PANELS[name], name
    for command in TRAINERS:
        assert command not in with_option
    for excluded in (
        "downstream segment discover",
        "downstream segment regions",
        "downstream segment exemplar",
        "downstream classify evaluate",
        "downstream segment semantic evaluate",
        "downstream detect evaluate",
        "downstream measure",
        "cluster",
        "diversity",
        "annotate",
        "export",
    ):
        assert excluded not in with_option, excluded


@pytest.fixture(scope="module")
def trained_cli_outputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("acceptance-trainers")
    results = {}

    from tests.cli.test_cli_smoke import (
        _make_tiny_finetune_data,
        _make_tiny_pretrain_data,
    )

    pretrain_data = root / "pretrain-data"
    pretrain_data.mkdir()
    pretrain_csv = _make_tiny_pretrain_data(pretrain_data)
    pretrain_out = root / "pretrain-out"
    result = RUNNER.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(pretrain_csv),
            "--input-images-dir", str(pretrain_data),
            "--out-dir", str(pretrain_out),
            "--model-name", "vit_tiny_patch16_224",
            "--out-dim", "64",
            "--max-epochs", "1",
            "--batch-size", "2",
            "--num-workers", "0",
            "--disable-embedding-metrics",
            "--device", "cpu",
        ],
        color=False,
    )
    assert result.exit_code == 0, result.output
    results["Pretrain"] = (pretrain_out, result.output)

    finetune_data = root / "finetune-data"
    finetune_data.mkdir()
    finetune_csv = _make_tiny_finetune_data(finetune_data)
    finetune_out = root / "finetune-out"
    result = RUNNER.invoke(
        app,
        [
            "finetune",
            "--checkpoint", str(pretrain_out / "SSL_latest.pth"),
            "--train-data", str(finetune_csv),
            "--input-images-dir", str(finetune_data),
            "--out-dir", str(finetune_out),
            "--model-name", "vit_tiny_patch16_224",
            "--metric-embed-dim", "64",
            "--finetune-epochs", "1",
            "--batch-size", "2",
            "--num-workers", "0",
            "--disable-embedding-metrics",
            "--device", "cpu",
        ],
        color=False,
    )
    assert result.exit_code == 0, result.output
    results["Finetune"] = (finetune_out, result.output)

    from tests.support.downstream import write_downstream_fixture

    fx = write_downstream_fixture(root / "classify-fx")
    classify_out = root / "classify-out"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "train",
            "--embeddings", str(fx["train_features"]),
            "--embeddings", str(fx["val_features"]),
            "--feature-id", "fx",
            "--train-data", str(fx["train"]),
            "--val-data", str(fx["val"]),
            "--max-epochs", "1",
            "--out-dir", str(classify_out),
        ],
        color=False,
    )
    assert result.exit_code == 0, result.output
    results["Classify"] = (classify_out, result.output)

    from tests.downstream.segment.support.segment_cli import (
        _cache_and_truth,
        _invoke as invoke_segment,
    )

    cache, coco, train, val = _cache_and_truth(root / "segment-data")
    segment_out = root / "segment-out"
    result = invoke_segment(
        [
            "downstream", "segment", "semantic", "train",
            "--spatial-input", str(cache),
            "--train-data", str(train),
            "--val-data", str(val),
            "--coco-instances", str(coco),
            "--categories", "Head",
            "--assume-annotations-complete",
            "--max-epochs", "1",
            "--batch-size", "1",
            "--cpus", "1",
            "--out-dir", str(segment_out),
        ]
    )
    assert result.exit_code == 0, result.output
    results["Segment"] = (segment_out, result.output)

    from tests.downstream.detect.cli_helpers import (
        dataset as detect_dataset,
        invoke as invoke_detect,
        train_args as detect_train_args,
    )

    detect_data = detect_dataset(root / "detect-data")
    detect_out = root / "detect-out"
    result = invoke_detect(
        detect_train_args(
            detect_data, detect_out, extra=["--max-epochs", "1"]
        )
    )
    assert result.exit_code == 0, result.output
    results["Detect"] = (detect_out, result.output)
    return results


def test_all_five_trainers_emit_complete_non_tty_outputs(trained_cli_outputs):
    expected_artifacts = {
        "Pretrain": ("SSL_latest.pth", "logs/metrics.pretrain.csv"),
        "Finetune": ("finetune_latest.pth", "logs/metrics.finetune.csv"),
        "Classify": ("head.pth", "training.json"),
        "Segment": ("head.pth",),
        "Detect": ("head.pth",),
    }
    log_names = {
        "Pretrain": "logs/pretrain.log",
        "Finetune": "logs/finetune.log",
        "Classify": "logs/downstream-classify-train.log",
        "Segment": "logs/downstream-segment-train.log",
        "Detect": "logs/downstream-detect-train.log",
    }
    for task, (out_dir, output) in trained_cli_outputs.items():
        text = output
        log_path = out_dir / log_names[task]
        if log_path.is_file():
            text += "\n" + log_path.read_text(encoding="utf-8")
        assert "\x1b" not in text and "\r" not in text, task
        assert f"[Info] {task} train: epoch_complete " in text, task
        assert f"[Info] {task} train: finished status=completed " in text, task
        for artifact in expected_artifacts[task]:
            assert (out_dir / artifact).exists(), (task, artifact)
        for match in re.finditer(r"checkpoint=(?P<path>[^\s]+)", text):
            path = Path(match.group("path"))
            if not path.is_absolute():
                path = out_dir / path
            assert path.exists(), (task, path)
        for match in re.finditer(r"Saved training curves to (?P<path>[^\n]+)", text):
            path = Path(match.group("path").strip())
            if not path.is_absolute():
                path = out_dir / path
            assert path.exists(), (task, path)


def test_pretrain_finalization_failure_never_claims_completed(
    tmp_path, monkeypatch
):
    from tests.cli.test_cli_smoke import _make_tiny_pretrain_data
    from otuformer.training import reporting as training_reporting

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    csv_path = _make_tiny_pretrain_data(data_dir)
    out_dir = tmp_path / "out"

    def fail_plot(self, *args, **kwargs):
        raise RuntimeError("report finalization failed")

    monkeypatch.setattr(training_reporting.InstantMetricsLogger, "plot", fail_plot)
    result = RUNNER.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(csv_path),
            "--input-images-dir", str(data_dir),
            "--out-dir", str(out_dir),
            "--model-name", "vit_tiny_patch16_224",
            "--out-dim", "64",
            "--max-epochs", "1",
            "--batch-size", "2",
            "--num-workers", "0",
            "--disable-embedding-metrics",
            "--device", "cpu",
        ],
        color=False,
    )
    assert result.exit_code != 0
    assert "report finalization failed" in result.output
    assert "finished status=completed" not in result.output
    assert "Saved training curves" not in result.output
    assert not (out_dir / "logs/training_curves_pretrain.pdf").exists()
