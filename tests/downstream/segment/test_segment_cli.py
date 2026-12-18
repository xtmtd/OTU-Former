"""Segment CLI: navigation, exit codes and a cache end-to-end smoke."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from otuformer.cli.main import app

from tests.downstream.segment.support.fixtures import (
    annotation,
    coco_source,
    image_entry,
    polygon,
    write_csv,
    write_image,
    write_json,
)
from tests.downstream.segment.support.segment_cli import _cache_and_truth, _invoke





def test_feature_contract_preflight_reports_exit_two(tmp_path, monkeypatch):
    from otuformer.downstream.segment import runtime
    def reject(*args, **kwargs):
        raise ValueError("head feature layer mismatch")
    monkeypatch.setattr(runtime, "run_predict", reject)
    result = _invoke(["downstream", "segment", "semantic", "predict", "--head", str(tmp_path / "head.pth"),
                      "--checkpoint", str(tmp_path / "ssl.pth"), "--input-images-dir", str(tmp_path),
                      "--out-dir", str(tmp_path / "out")])
    assert result.exit_code == 2
    assert "head feature layer mismatch" in result.output


def test_navigation_and_help_are_available_without_running_anything():
    for argv in (
        ["downstream", "--help"],
        ["downstream", "segment", "--help"],
        ["downstream", "segment", "semantic", "--help"],
        ["downstream", "segment", "discover", "--help"],
        ["downstream", "segment", "semantic", "train", "--help"],
        ["downstream", "segment", "semantic", "predict", "--help"],
        ["downstream", "segment", "semantic", "evaluate", "--help"],
    ):
        result = _invoke(argv)
        assert result.exit_code == 0, (argv, result.output)
    help_text = _invoke(["downstream", "segment", "--help"]).output
    assert "discover" in help_text and "semantic" in help_text
    discover_help = _invoke(["downstream", "segment", "discover", "--help"]).output
    assert "--assume-annotations-complete" in discover_help
    assert "--tile-size" not in discover_help
    assert "--coco-representation" in discover_help
    assert "--coco-mask-format" in discover_help
    semantic_predict_help = _invoke([
        "downstream", "segment", "semantic", "predict", "--help"
    ]).output
    assert "--coco-representation" in semantic_predict_help
    assert "--coco-mask-format" in semantic_predict_help


def test_invalid_preflight_combinations_exit_two(tmp_path):
    out = str(tmp_path / "out")
    result = _invoke(
        [
            "downstream", "segment", "discover",
            "--checkpoint", str(tmp_path / "a.pth"),
            "--spatial-input", str(tmp_path / "cache"),
            "--out-dir", out,
        ]
    )
    assert result.exit_code == 2
    assert "exactly one" in result.output

    result = _invoke(
        [
            "downstream", "segment", "discover",
            "--predictions", str(tmp_path / "product"),
            "--truth-data", str(tmp_path / "truth.csv"),
            "--coco-instances", str(tmp_path / "coco.json"),
            "--device", "cpu",
            "--out-dir", out,
        ]
    )
    assert result.exit_code == 2
    assert "inactive" in result.output

    result = _invoke(
        [
            "downstream", "segment", "semantic", "predict",
            "--head", str(tmp_path / "head.pth"),
            "--checkpoint", str(tmp_path / "a.pth"),
            "--input-images-dir", str(tmp_path / "images"),
            "--tile-size", "64",
            "--out-dir", out,
        ]
    )
    assert result.exit_code == 2
    assert "tile-size" in result.output

    result = _invoke(
        [
            "downstream", "segment", "discover",
            "--predictions", str(tmp_path / "product"),
            "--truth-data", str(tmp_path / "truth.csv"),
            "--coco-instances", str(tmp_path / "coco.json"),
            "--coco-representation", "merged",
            "--out-dir", out,
        ]
    )
    assert result.exit_code == 2
    assert "inactive" in result.output

    result = _invoke(
        [
            "downstream", "segment", "discover",
            "--predictions", str(tmp_path / "product"),
            "--truth-data", str(tmp_path / "truth.csv"),
            "--coco-instances", str(tmp_path / "coco.json"),
            "--coco-mask-format", "polygon",
            "--out-dir", out,
        ]
    )
    assert result.exit_code == 2
    assert "inactive" in result.output

    result = _invoke(
        [
            "downstream", "segment", "semantic", "evaluate",
            "--predictions", str(tmp_path / "product"),
            "--truth-data", str(tmp_path / "truth.csv"),
            "--coco-instances", str(tmp_path / "coco.json"),
            "--device", "cpu",
            "--out-dir", out,
        ]
    )
    # The evaluate leaf has no model/device options at all: parse-time refusal.
    assert result.exit_code == 2
    assert "No such option" in result.output or "no such option" in result.output.lower()




def test_cache_train_predict_evaluate_chain(tmp_path):
    cache, coco, train, val = _cache_and_truth(tmp_path)
    trained = _invoke(
        [
            "downstream", "segment", "semantic", "train",
            "--spatial-input", str(cache),
            "--train-data", str(train),
            "--val-data", str(val),
            "--coco-instances", str(coco),
            "--assume-annotations-complete",
            "--categories", "Head",
            "--max-epochs", "1",
            "--batch-size", "1",
            "--save-every-epochs", "1",
            "--out-dir", str(tmp_path / "fit"),
        ]
    )
    assert trained.exit_code == 0, trained.output
    head = tmp_path / "fit" / "head.pth"
    assert head.is_file()

    predicted = _invoke(
        [
            "downstream", "segment", "semantic", "predict",
            "--head", str(head),
            "--spatial-input", str(cache),
            "--refine-boundaries", "none",
            "--coco-mask-format", "polygon",
            "--out-dir", str(tmp_path / "predictions"),
        ]
    )
    assert predicted.exit_code == 0, predicted.output
    assert (tmp_path / "predictions" / "prediction_manifest.json").is_file()
    assert (tmp_path / "predictions" / "per_image.csv").is_file()
    assert (
        tmp_path / "predictions" / "coco_instances.merged.polygon.json"
    ).is_file()
    assert (
        tmp_path / "predictions" / "coco_instances.components.polygon.json"
    ).is_file()

    evaluated = _invoke(
        [
            "downstream", "segment", "semantic", "evaluate",
            "--predictions", str(tmp_path / "predictions"),
            "--truth-data", str(val),
            "--coco-instances", str(coco),
            "--assume-annotations-complete",
            "--out-dir", str(tmp_path / "evaluation"),
        ]
    )
    assert evaluated.exit_code == 0, evaluated.output
    assert (tmp_path / "evaluation" / "metrics.csv").is_file()
    assert (tmp_path / "evaluation" / "summary.json").is_file()


def test_discover_coco_polygon_export_is_additive(tmp_path):
    cache, _coco, _train, _val = _cache_and_truth(tmp_path)
    out = tmp_path / "discover-polygon"
    result = _invoke(
        [
            "downstream",
            "segment",
            "discover",
            "--spatial-input",
            str(cache),
            "--coco-representation",
            "merged",
            "--coco-mask-format",
            "polygon",
            "--out-dir",
            str(out),
        ]
    )
    assert result.exit_code == 0, result.output
    manifest = json.loads((out / "prediction_manifest.json").read_text())
    assert manifest["coco_exports"]["mask_format"] == "polygon"
    assert set(manifest["coco_exports"]["exports"]) == {"merged.polygon"}
    assert (out / "coco_instances.merged.polygon.json").is_file()
    assert not (out / "coco_instances.merged.json").exists()
