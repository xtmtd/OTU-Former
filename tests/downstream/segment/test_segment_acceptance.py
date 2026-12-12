"""Cross-task acceptance: generated fixtures through the real leaves.

These are contract checks on generated data, not quality evidence. They exercise
the CLI leaves end to end and compare the published products against independent
arithmetic rather than against the production formula that produced them.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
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
    write_void,
)

RUNNER = CliRunner()


def _extract_cache(tmp_path: Path, names=("a.png", "b.png"), size=(48, 40)):
    from otuformer.spatial.extractor import extract_spatial, prepare_spatial_request
    from tests.spatial.support.helpers import base_values, write_checkpoint

    images = tmp_path / "images"
    entries = []
    for index, name in enumerate(names):
        write_image(images / name, size=size, color=(20 + index, 40, 60))
        entries.append(image_entry(index + 1, name, *size))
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
    return Path(result["out_dir"]), images, entries, checkpoint


def _truth(tmp_path: Path, entries, *, images=("a.png", "b.png"), void=False):
    annotations = []
    for entry in entries:
        if entry["file_name"] not in images:
            continue
        width, height = entry["width"], entry["height"]
        annotations.append(
            annotation(
                entry["id"],
                entry["id"],
                7,
                [polygon(4, 4, width // 2, height - 4)],
                bbox=(4, 4, width // 2 - 4, height - 8),
                area=float((width // 2 - 4) * (height - 8)),
            )
        )
    coco = write_json(
        tmp_path / "coco.json",
        coco_source(entries, annotations, categories=[{"id": 7, "name": "Head"}]),
    )
    header = ["image", "void_mask", "annotation_status", "confirmed_empty"]
    rows = [[name, "", "complete", "false"] for name in images]
    if void:
        write_void(tmp_path / "void" / "a.png", 48, 40, (0, 0, 10, 10))
        rows = [
            [name, "void/a.png" if index == 0 else "", "complete", "false"]
            for index, name in enumerate(images)
        ]
    selection = write_csv(tmp_path / "truth.csv", header, rows)
    return coco, selection


def test_cache_train_predict_evaluate_against_independent_pixel_arithmetic(tmp_path):
    cache, images, entries, _checkpoint = _extract_cache(tmp_path)
    coco, truth = _truth(tmp_path, entries)
    train = write_csv(
        tmp_path / "train.csv", ["image", "annotation_status"], [["a.png", "complete"]]
    )
    val = write_csv(
        tmp_path / "val.csv", ["image", "annotation_status"], [["b.png", "complete"]]
    )
    trained = RUNNER.invoke(
        app,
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
        ],
    )
    assert trained.exit_code == 0, trained.output
    predicted = RUNNER.invoke(
        app,
        [
            "downstream", "segment", "semantic", "predict",
            "--head", str(tmp_path / "fit" / "head.pth"),
            "--spatial-input", str(cache),
            "--refine-boundaries", "none",
            "--out-dir", str(tmp_path / "predictions"),
        ],
    )
    assert predicted.exit_code == 0, predicted.output
    evaluated = RUNNER.invoke(
        app,
        [
            "downstream", "segment", "semantic", "evaluate",
            "--predictions", str(tmp_path / "predictions"),
            "--truth-data", str(truth),
            "--coco-instances", str(coco),
            "--assume-annotations-complete",
            "--out-dir", str(tmp_path / "evaluation"),
        ],
    )
    assert evaluated.exit_code == 0, evaluated.output

    # Independent reference: decode the truth polygon and the published PNG,
    # rebuild the 2x2 confusion and the foreground mIoU, and compare with the
    # evaluator's metrics.csv.
    from otuformer.downstream.segment.artifacts import open_predictions
    from otuformer.downstream.segment.inputs import load_supervision
    from otuformer.downstream.segment.targets import build_truth

    product = open_predictions(tmp_path / "predictions")
    metrics = {
        row["metric"]: row["value"]
        for row in csv.DictReader((tmp_path / "evaluation" / "metrics.csv").open())
    }
    selection = load_supervision(
        truth, coco_instances=coco, image_root=tmp_path / "images",
        categories=("Head",), annotations_complete=True,
    )
    truth_labels: dict[str, np.ndarray] = {}
    for row in selection.rows:
        truth_labels[row.image_key] = np.asarray(build_truth(row, selection.schema).labels)
    entries = []
    for key in ("a.png", "b.png"):
        prediction = product.read(key)
        labels = np.where(np.asarray(prediction.support), np.asarray(prediction.labels), 0)
        truth_image = truth_labels[key]
        tp = int(((truth_image == 1) & (labels == 1)).sum())
        fp = int(((truth_image != 1) & (labels == 1)).sum())
        fn = int(((truth_image == 1) & (labels != 1)).sum())
        entries.append((tp, fp, fn))
    tp = sum(entry[0] for entry in entries)
    fp = sum(entry[1] for entry in entries)
    fn = sum(entry[2] for entry in entries)
    reference_iou = tp / (tp + fp + fn)
    assert float(metrics["foreground_miou"]) == pytest.approx(reference_iou, abs=1e-9)
    assert int(metrics["eligible_pixels"]) == int(
        sum(int((truth_labels[key] >= 0).sum()) for key in ("a.png", "b.png"))
    )
    assert Path(tmp_path / "evaluation" / "confusion.pdf").is_file()


def test_discovery_online_and_offline_evaluation_parity(tmp_path):
    cache, _images, entries, _checkpoint = _extract_cache(tmp_path)
    coco, truth = _truth(tmp_path, entries)
    online = RUNNER.invoke(
        app,
        [
            "downstream", "segment", "discover",
            "--spatial-input", str(cache),
            "--truth-data", str(truth),
            "--coco-instances", str(coco),
            "--assume-annotations-complete",
            "--categories", "Head",
            "--out-dir", str(tmp_path / "run"),
        ],
    )
    assert online.exit_code == 0, online.output
    product = tmp_path / "run" / "predictions"
    assert (product / "prediction_manifest.json").is_file()
    assert (tmp_path / "run" / "evaluation" / "metrics.csv").is_file()
    offline = RUNNER.invoke(
        app,
        [
            "downstream", "segment", "discover",
            "--predictions", str(product),
            "--truth-data", str(truth),
            "--coco-instances", str(coco),
            "--assume-annotations-complete",
            "--categories", "Head",
            "--out-dir", str(tmp_path / "offline"),
        ],
    )
    assert offline.exit_code == 0, offline.output
    online_metrics = {
        row["metric"]: row["value"]
        for row in csv.DictReader((tmp_path / "run" / "evaluation" / "metrics.csv").open())
    }
    offline_metrics = {
        row["metric"]: row["value"]
        for row in csv.DictReader((tmp_path / "offline" / "metrics.csv").open())
    }
    assert offline_metrics == online_metrics, (offline_metrics, online_metrics)
    for name in ("per_class.csv", "per_image.csv"):
        assert (tmp_path / "offline" / name).is_file(), name


def test_partial_prediction_keeps_retry_and_evaluation_gate(tmp_path):
    cache, images, entries, _checkpoint = _extract_cache(
        tmp_path, names=("a.png", "b.png")
    )
    coco, truth = _truth(tmp_path, entries)
    train = write_csv(
        tmp_path / "train.csv", ["image", "annotation_status"], [["a.png", "complete"]]
    )
    val = write_csv(
        tmp_path / "val.csv", ["image", "annotation_status"], [["b.png", "complete"]]
    )
    trained = RUNNER.invoke(
        app,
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
            "--out-dir", str(tmp_path / "fit"),
        ],
    )
    assert trained.exit_code == 0, trained.output
    # A selection naming a missing image is refused at preflight, before any
    # output mutation, and the successful retry list still publishes evidence.
    selection = write_csv(
        tmp_path / "predict.csv", ["image"], [["a.png"], ["missing.png"]]
    )
    predicted = RUNNER.invoke(
        app,
        [
            "downstream", "segment", "semantic", "predict",
            "--head", str(tmp_path / "fit" / "head.pth"),
            "--spatial-input", str(cache),
            "--input-data", str(selection),
            "--out-dir", str(tmp_path / "predictions"),
        ]
    )
    # Missing keys are rejected at preflight, not published as failures.
    assert predicted.exit_code == 2, predicted.output
    retry = write_csv(tmp_path / "retry.csv", ["image"], [["a.png"]])
    ok = RUNNER.invoke(
        app,
        [
            "downstream", "segment", "semantic", "predict",
            "--head", str(tmp_path / "fit" / "head.pth"),
            "--spatial-input", str(cache),
            "--input-data", str(retry),
            "--refine-boundaries", "none",
            "--out-dir", str(tmp_path / "predictions"),
        ]
    )
    assert ok.exit_code == 0, ok.output
    manifest = json.loads(
        (tmp_path / "predictions" / "prediction_manifest.json").read_text()
    )
    assert manifest["requested_keys"] == ["a.png"]


def test_custom_void_and_empty_discovery_are_recorded_not_hidden(tmp_path):
    cache, _images, entries, _checkpoint = _extract_cache(tmp_path, names=("a.png",))
    coco, truth = _truth(tmp_path, entries, images=("a.png",), void=True)
    assert cache.is_dir()
    evaluated = RUNNER.invoke(
        app,
        [
            "downstream", "segment", "discover",
            "--spatial-input", str(cache),
            "--truth-data", str(truth),
            "--coco-instances", str(coco),
            "--assume-annotations-complete",
            "--categories", "Head",
            "--out-dir", str(tmp_path / "run"),
        ],
    )
    assert evaluated.exit_code == 0, evaluated.output
    coco_rows = list(
        csv.DictReader((tmp_path / "run" / "evaluation" / "coco_metrics.csv").open())
    )
    assert coco_rows[0]["value"] == "N/A"
