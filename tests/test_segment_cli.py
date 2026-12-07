"""Segment CLI: navigation, exit codes and a cache end-to-end smoke."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from otuformer.cli.main import app

from segment_fixtures import (
    annotation,
    coco_source,
    image_entry,
    polygon,
    write_csv,
    write_image,
    write_json,
)

RUNNER = CliRunner()


def _invoke(argv):
    import re
    result = RUNNER.invoke(app, argv, terminal_width=160, color=False)
    for name in ("stdout_bytes", "stderr_bytes", "output_bytes"):
        value = getattr(result, name, None)
        if value is not None:
            setattr(result, name, re.sub(rb"\x1b\[[0-9;]*m", b"", value))
    return result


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


def _cache_and_truth(tmp_path):
    from otuformer.spatial.extractor import extract_spatial, prepare_spatial_request
    from test_spatial_extract import base_values, write_checkpoint

    images = tmp_path / "images"
    entries, annotations = [], []
    for index, name in enumerate(("a.png", "b.png")):
        write_image(images / name, size=(48, 40), color=(20 + index, 40, 60))
        entries.append(image_entry(index + 1, name, 48, 40))
        annotations.append(
            annotation(
                index + 1,
                index + 1,
                7,
                [polygon(4, 4, 24, 36)],
                bbox=(4, 4, 20, 32),
                area=640.0,
            )
        )
    coco = write_json(tmp_path / "coco.json", coco_source(entries, annotations))
    checkpoint = write_checkpoint(tmp_path / "model.pt", image_size=32)
    request = prepare_spatial_request(
        base_values(tmp_path, checkpoint=str(checkpoint), input_images_dir=str(images)),
        explicit_options=frozenset(),
    )
    try:
        result = extract_spatial(request)
    finally:
        request.close()
    assert result["status"] == "completed"
    train = write_csv(
        tmp_path / "train.csv", ["image", "annotation_status"], [["a.png", "complete"]]
    )
    val = write_csv(
        tmp_path / "val.csv", ["image", "annotation_status"], [["b.png", "complete"]]
    )
    return Path(result["out_dir"]), coco, train, val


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
            "--out-dir", str(tmp_path / "predictions"),
        ]
    )
    assert predicted.exit_code == 0, predicted.output
    assert (tmp_path / "predictions" / "prediction_manifest.json").is_file()
    assert (tmp_path / "predictions" / "per_image.csv").is_file()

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
