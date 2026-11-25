"""End-to-end CLI behaviour for predict/calibrate rejection wiring."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from downstream_fixtures import write_downstream_fixture
from otuformer.cli.main import app

RUNNER = CliRunner()


def _write_csv(path: Path, header, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("cli-rejection")
    fx = write_downstream_fixture(root / "fx")
    head_dir = root / "trained"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "train",
            "--embeddings", str(fx["train_features"]),
            "--embeddings", str(fx["val_features"]),
            "--feature-id", "fx",
            "--train-data", str(fx["train"]),
            "--val-data", str(fx["val"]),
            "--max-epochs", "60",
            "--out-dir", str(head_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    return {"root": root, "fx": fx, "head": head_dir / "head.pt"}


def predict_args(trained, out_dir: Path, *extra: str) -> list[str]:
    fx = trained["fx"]
    return [
        "downstream", "classify", "predict",
        "--head", str(trained["head"]),
        "--embeddings", str(fx["test_features"]),
        "--embeddings", str(fx["train_features"]),
        "--feature-id", "fx",
        "--input-data", str(fx["test"]),
        "--out-dir", str(out_dir),
        *extra,
    ]


def test_train_writes_a_head_and_a_provenance_record(trained) -> None:
    head_dir = trained["head"].parent

    assert trained["head"].is_file()
    record = json.loads((head_dir / "run_provenance.json").read_text())
    assert record["command"] == "downstream classify train"
    assert record["task_head"]["selected_epoch"] >= 0
    assert record["split"]["status"] == "declared"


def test_predict_without_rejection_is_closed_set(trained, tmp_path: Path) -> None:
    out = tmp_path / "predict"

    result = RUNNER.invoke(app, predict_args(trained, out))

    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader((out / "predictions.csv").open()))
    assert rows and all(row["accepted"] == "True" for row in rows)
    assert all(row["final_label"] == row["candidate"] for row in rows)
    record = json.loads((out / "run_provenance.json").read_text())
    assert record["artifact_type"] == "closed_set_predictions"
    assert record["thresholds"]["status"] == "not_provided"


def test_predict_with_a_manual_softmax_threshold_rejects_weak_rows(
    trained, tmp_path: Path
) -> None:
    out = tmp_path / "predict"

    result = RUNNER.invoke(
        app, predict_args(trained, out, "--reject-max-softmax-threshold", "0.999")
    )

    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader((out / "predictions.csv").open()))
    assert any(row["accepted"] == "False" for row in rows)
    rejected = [row for row in rows if row["accepted"] == "False"]
    assert all(row["final_label"] == "" for row in rejected)
    assert all(row["candidate"] for row in rejected)
    record = json.loads((out / "run_provenance.json").read_text())
    assert record["artifact_type"] == "predictions_with_rejection"
    assert record["thresholds"]["policy"] == "numeric"


def test_predict_with_both_manual_thresholds_is_an_and_rule(
    trained, tmp_path: Path
) -> None:
    fx = trained["fx"]
    out = tmp_path / "predict"

    result = RUNNER.invoke(
        app,
        predict_args(
            trained,
            out,
            "--reject-max-softmax-threshold", "0.999",
            "--reject-gallery-cosine-threshold", "0.99",
            "--gallery-data", str(fx["train"]),
        ),
    )

    assert result.exit_code == 0, result.output
    record = json.loads((out / "run_provenance.json").read_text())
    assert record["thresholds"]["policy"] == "numeric_pair"
    rows = list(csv.DictReader((out / "predictions.csv").open()))
    assert {"max_softmax", "gallery_cosine"} <= set(rows[0])


def test_calibrate_known_only_then_predict_applies_the_artifact(
    trained, tmp_path: Path
) -> None:
    fx = trained["fx"]
    calibration_dir = tmp_path / "calibrate"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "calibrate",
            "--head", str(trained["head"]),
            "--embeddings", str(fx["val_features"]),
            "--embeddings", str(fx["train_features"]),
            "--feature-id", "fx",
            "--known-data", str(fx["val"]),
            "--score-method", "max-softmax",
            "--max-known-frr", "0.05",
            "--out-dir", str(calibration_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    artifact = json.loads((calibration_dir / "calibration.json").read_text())
    assert artifact["protocol"] == "known_only"

    out = tmp_path / "predict"
    result = RUNNER.invoke(
        app,
        predict_args(trained, out, "--calibration", str(calibration_dir / "calibration.json")),
    )

    assert result.exit_code == 0, result.output
    record = json.loads((out / "run_provenance.json").read_text())
    assert record["calibration"]["status"] == "applied"
    assert record["calibration"]["protocol"] == "known_only"


def test_predict_rejects_a_softmax_artifact_from_another_head(
    trained, tmp_path: Path
) -> None:
    fx = trained["fx"]
    calibration_dir = tmp_path / "calibrate"
    RUNNER.invoke(
        app,
        [
            "downstream", "classify", "calibrate",
            "--head", str(trained["head"]),
            "--embeddings", str(fx["val_features"]),
            "--embeddings", str(fx["train_features"]),
            "--feature-id", "fx",
            "--known-data", str(fx["val"]),
            "--score-method", "max-softmax",
            "--max-known-frr", "0.05",
            "--out-dir", str(calibration_dir),
        ],
    )
    payload = json.loads((calibration_dir / "calibration.json").read_text())
    payload["head_identity"]["head_sha256"] = "0" * 64
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(payload), encoding="utf-8")

    out = tmp_path / "predict"
    result = RUNNER.invoke(app, predict_args(trained, out, "--calibration", str(tampered)))

    assert result.exit_code == 2
    assert "different head" in result.output
    assert not (out / "predictions.csv").exists()


def test_manual_thresholds_conflict_with_a_calibration_artifact(
    trained, tmp_path: Path
) -> None:
    out = tmp_path / "predict"
    result = RUNNER.invoke(
        app,
        predict_args(
            trained,
            out,
            "--calibration", str(tmp_path / "anything.json"),
            "--reject-max-softmax-threshold", "0.5",
        ),
    )

    assert result.exit_code == 2
    assert "cannot be combined" in result.output


def test_calibrate_rejects_overlapping_known_and_unknown_classes(
    trained, tmp_path: Path
) -> None:
    fx = trained["fx"]
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "calibrate",
            "--head", str(trained["head"]),
            "--embeddings", str(fx["val_features"]),
            "--embeddings", str(fx["train_features"]),
            "--feature-id", "fx",
            "--known-data", str(fx["val"]),
            "--unknown-data", str(fx["test"]),
            "--score-method", "max-softmax",
            "--max-unknown-far", "0.1",
            "--out-dir", str(tmp_path / "calibrate"),
        ],
    )

    assert result.exit_code == 2
    assert "class-disjoint" in result.output


def test_predict_rejects_a_stale_feature_identity(trained, tmp_path: Path) -> None:
    fx = trained["fx"]
    out = tmp_path / "predict"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "predict",
            "--head", str(trained["head"]),
            "--embeddings", str(fx["test_features"]),
            "--embeddings", str(fx["train_features"]),
            "--feature-id", "different-features",
            "--input-data", str(fx["test"]),
            "--out-dir", str(out),
        ],
    )

    assert result.exit_code == 2
    assert "different feature space" in result.output
    assert not (out / "predictions.csv").exists()


def test_predict_refuses_to_overwrite_its_own_input(trained, tmp_path: Path) -> None:
    """--overwrite must not delete a selection the same run is about to read."""
    out = tmp_path / "shared"
    source = _write_csv(
        out / "selection.csv", ["image", "label"], [["a.png", "alpha"]]
    )

    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "predict",
            "--head", str(trained["head"]),
            "--embeddings", str(trained["fx"]["test_features"]),
            "--feature-id", "fx",
            "--input-data", str(source),
            "--out-dir", str(out),
            "--overwrite",
        ],
    )

    assert result.exit_code == 2
    assert "holds the input" in result.output
    assert source.is_file()