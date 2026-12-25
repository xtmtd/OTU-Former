"""CLI strict-deterministic applicability, preflight and schema contracts."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from typer.main import get_command
from typer.testing import CliRunner

from otuformer.cli.main import app

RUNTIME = "Runtime and reproducibility"
APPLICABLE = {
    "pretrain",
    "finetune",
    "extract",
    "cam",
    "downstream classify train",
    "downstream classify predict",
    "downstream classify retrieve",
    "downstream classify knn",
    "downstream classify calibrate",
    "downstream segment discover",
    "downstream segment regions",
    "downstream segment exemplar",
    "downstream segment semantic train",
    "downstream segment semantic predict",
    "downstream detect train",
    "downstream detect predict",
}
NOT_APPLICABLE = {
    "export",
    "annotate",
    "cluster",
    "diversity",
    "downstream measure",
    "downstream classify evaluate",
    "downstream segment semantic evaluate",
    "downstream detect evaluate",
}
RUNNER = CliRunner()


def _leaves():
    root = get_command(app)
    found = {}

    def walk(command, path=()):
        children = getattr(command, "commands", None)
        if children:
            for name, child in children.items():
                walk(child, path + (name,))
            return
        found[" ".join(path)] = command

    walk(root)
    return found


LEAVES = _leaves()


def _deterministic_option(command):
    return next(
        (
            parameter
            for parameter in command.params
            if "--deterministic" in getattr(parameter, "opts", ())
        ),
        None,
    )


def test_deterministic_applicability_and_panel_coverage():
    for leaf in sorted(APPLICABLE):
        option = _deterministic_option(LEAVES[leaf])
        assert option is not None, leaf
        assert option.default is False
        assert option.rich_help_panel == RUNTIME
        assert "unsupported operations" in (option.help or "")
    for leaf in sorted(NOT_APPLICABLE):
        assert _deterministic_option(LEAVES[leaf]) is None, leaf


def test_deterministic_schema_parameters_match_cli():
    from otuformer.cli_schema import export_cli_schema

    commands = export_cli_schema()["commands"]
    for leaf in sorted(APPLICABLE):
        entry = next(
            item
            for item in commands[leaf]["parameters"]
            if item["name"] == "deterministic"
        )
        assert entry["is_flag"] is True
        assert entry["default"] == {"kind": "value", "value": False}
    for leaf in sorted(NOT_APPLICABLE):
        assert not any(
            item["name"] == "deterministic"
            for item in commands[leaf]["parameters"]
        ), leaf


def test_extract_rejects_deterministic_unsafe_modes_before_output(
    tmp_path, monkeypatch
):
    from otuformer.cli import extract as extract_cli

    called = []
    monkeypatch.setattr(
        extract_cli,
        "_run_spatial",
        lambda *args, **kwargs: called.append("spatial"),
    )
    monkeypatch.setattr(
        extract_cli,
        "_run_model_structure_dump",
        lambda *args, **kwargs: called.append("structure"),
    )
    out_dir = tmp_path / "out"
    cases = [
        [
            "--output-kind",
            "spatial",
            "--spatial-input",
            str(tmp_path / "cache"),
        ],
        [
            "--output-kind",
            "spatial",
            "--onnx-path",
            str(tmp_path / "model.onnx"),
        ],
        ["--onnx-path", str(tmp_path / "model.onnx")],
        ["--dump-model-structure", "--checkpoint", str(tmp_path / "ssl.pth")],
    ]
    for extra in cases:
        result = RUNNER.invoke(
            app,
            [
                "extract",
                "--deterministic",
                "--out-dir",
                str(out_dir),
                *extra,
            ],
        )
        assert result.exit_code != 0
        assert "deterministic" in result.output.lower()
    assert called == []
    assert not out_dir.exists()


def test_strict_device_preflight_fails_before_output_mutation(
    monkeypatch, tmp_path
):
    from otuformer.cli import downstream_support
    from otuformer.downstream.classify import operations

    calls = []
    monkeypatch.setattr(
        downstream_support.io_utils,
        "prepare_output_dir",
        lambda *args, **kwargs: calls.append("prepare"),
    )
    monkeypatch.setattr(
        downstream_support.io_utils,
        "check_output_dir",
        lambda *args, **kwargs: calls.append("check"),
    )
    monkeypatch.setattr(
        operations,
        "prepare",
        lambda *args, **kwargs: calls.append("domain"),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out_dir = tmp_path / "classify"
    result = RUNNER.invoke(
        app,
        [
            "downstream",
            "classify",
            "train",
            "--checkpoint",
            str(tmp_path / "ssl.pth"),
            "--input-images-dir",
            str(tmp_path / "images"),
            "--train-data",
            str(tmp_path / "train.csv"),
            "--val-data",
            str(tmp_path / "val.csv"),
            "--out-dir",
            str(out_dir),
            "--device",
            "cuda",
            "--deterministic",
        ],
    )
    assert result.exit_code == 2
    assert "CUDA" in result.output
    assert calls == []
    assert not out_dir.exists()


def test_strict_cli_preflight_restores_global_flags(monkeypatch, tmp_path):
    from otuformer.cli import downstream_support
    from otuformer.downstream.classify import operations

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    try:
        def stop_after_preflight(*args, **kwargs):
            raise ValueError("stop after preflight")

        monkeypatch.setattr(
            operations, "prepare", stop_after_preflight
        )
        out_dir = tmp_path / "classify"
        result = RUNNER.invoke(
            app,
            [
                "downstream",
                "classify",
                "train",
                "--checkpoint",
                str(tmp_path / "ssl.pth"),
                "--input-images-dir",
                str(tmp_path / "images"),
                "--train-data",
                str(tmp_path / "train.csv"),
                "--val-data",
                str(tmp_path / "val.csv"),
                "--out-dir",
                str(out_dir),
                "--device",
                "cpu",
                "--deterministic",
            ],
        )
        assert result.exit_code == 2
        assert "stop after preflight" in result.output
        assert torch.are_deterministic_algorithms_enabled() is True
        assert torch.is_deterministic_algorithms_warn_only_enabled() is True
        assert torch.backends.cudnn.deterministic is False
        assert torch.backends.cudnn.benchmark is True
        assert not out_dir.exists()
    finally:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False


def test_offline_or_table_modes_reject_deterministic_requests():
    from otuformer.cli.constraints import validate_downstream
    from otuformer.downstream.detect.runtime import validate_detect_request
    from otuformer.downstream.segment.inputs import SegmentInputError
    from otuformer.downstream.segment.runtime import validate_request

    with pytest.raises(ValueError, match="deterministic requires --checkpoint"):
        validate_downstream(
            "predict",
            {
                "embeddings": [Path("features.csv")],
                "feature_id": "demo",
                "head": Path("head.pth"),
                "input_data": Path("input.csv"),
                "out_dir": Path("out"),
                "deterministic": True,
            },
            explicit_options=frozenset({"deterministic"}),
        )
    with pytest.raises(ValueError, match="deterministic requires online"):
        validate_detect_request(
            "predict",
            {
                "head": Path("head.pth"),
                "spatial_input": Path("cache"),
                "input_images_dir": Path("images"),
                "input_data": Path("input.csv"),
                "out_dir": Path("out"),
                "deterministic": True,
            },
            explicit_options=frozenset({"deterministic"}),
        )
    with pytest.raises(SegmentInputError, match="deterministic requires online"):
        validate_request(
            "predict",
            {
                "head": Path("head.pth"),
                "spatial_input": Path("cache"),
                "refine_boundaries": "none",
                "out_dir": Path("out"),
                "deterministic": True,
            },
            explicit_options=frozenset({"deterministic"}),
        )
    with pytest.raises(SegmentInputError, match="inactive"):
        validate_request(
            "discover",
            {
                "predictions": Path("product"),
                "truth_data": Path("truth.csv"),
                "coco_instances": Path("coco.json"),
                "out_dir": Path("out"),
                "deterministic": True,
            },
            explicit_options=frozenset({"deterministic"}),
        )


def test_classify_handler_runs_under_strict_context_and_restores(monkeypatch, tmp_path):
    from otuformer.downstream.classify import commands, operations

    seen = {}

    def handler(values, out_dir):
        seen["flags"] = (
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.benchmark,
        )
        return {"artifacts": []}

    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    monkeypatch.setattr(commands, "run_train", handler)
    operations.execute(
        "train",
        "downstream classify train",
        {"deterministic": True, "device": "cpu"},
        tmp_path / "out",
        prepared={},
    )
    assert seen["flags"] == (True, False, True, False)
    assert not torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    assert torch.backends.cudnn.deterministic is False
    assert torch.backends.cudnn.benchmark is True


def test_exemplar_has_no_decorative_seed_or_tta():
    command = LEAVES["downstream segment exemplar"]
    options = {
        option
        for parameter in command.params
        for option in getattr(parameter, "opts", ())
    }
    assert "--deterministic" in options
    assert "--seed" not in options
    assert "--tta-scales" not in options
