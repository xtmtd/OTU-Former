"""End-to-end CLI behaviour for predict/calibrate rejection wiring."""

from __future__ import annotations

import csv
import json
import sys
import types
from pathlib import Path

import numpy as np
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


def test_train_writes_epoch_metrics_and_training_curves(trained) -> None:
    """Design §6: the epoch CSV round-trips the JSON history; both are listed."""
    head_dir = trained["head"].parent
    metrics_path = head_dir / "logs" / "epoch_metrics.classify.csv"
    curves_path = head_dir / "logs" / "training_curves_classify.pdf"

    with metrics_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == [
            "epoch",
            "mean_loss",
            "accuracy",
            "balanced_accuracy",
            "mean_class_recall_1_9",
            "mean_class_recall_10_19",
            "mean_class_recall_20_plus",
            "completed_steps",
            "last_lambda",
        ]
        rows = list(reader)

    validation = json.loads((head_dir / "validation.json").read_text())
    assert [int(row["epoch"]) for row in rows] == [
        entry["epoch"] for entry in validation["history"]
    ]
    for row, entry in zip(rows, validation["history"]):
        for name in ("mean_loss", "accuracy", "balanced_accuracy"):
            assert float(row[name]) == entry[name]
        assert row["completed_steps"] == str(entry["completed_steps"])
        for name in (
            "mean_class_recall_1_9",
            "mean_class_recall_10_19",
            "mean_class_recall_20_plus",
            "last_lambda",
        ):
            assert (row[name] == "") is (entry[name] is None)
            if row[name] != "":
                assert float(row[name]) == entry[name]

    assert curves_path.is_file()
    assert curves_path.stat().st_size > 0
    record = json.loads((head_dir / "run_provenance.json").read_text())
    listed = {item["path"] for item in record["artifacts"]}
    assert "logs/epoch_metrics.classify.csv" in listed
    assert "logs/training_curves_classify.pdf" in listed


def test_epoch_metrics_flush_each_completed_epoch(tmp_path: Path) -> None:
    """A later failure keeps the rows of the epochs that did complete."""
    from otuformer.downstream.commands import EPOCH_METRIC_COLUMNS, _open_epoch_metrics
    from otuformer.downstream.head import fit_linear_head

    features = np.asarray([[1.0, 0.0], [1.1, 0.0], [0.0, 1.0], [0.0, 1.1]])
    labels = ["alpha", "alpha", "beta", "beta"]
    path = tmp_path / "logs" / "epoch_metrics.classify.csv"
    handle, write = _open_epoch_metrics(path)

    def interrupt_after_two(record) -> None:
        write(record)
        if record.epoch == 1:
            raise RuntimeError("interrupted")

    try:
        with pytest.raises(RuntimeError, match="interrupted"):
            fit_linear_head(
                features,
                labels,
                features,
                labels,
                {"max_epochs": 4, "seed": 0},
                on_epoch=interrupt_after_two,
            )
    finally:
        handle.close()

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == list(EPOCH_METRIC_COLUMNS)
        assert [row["epoch"] for row in reader] == ["0", "1"]


def test_training_curves_mark_the_selected_epoch(tmp_path: Path, monkeypatch) -> None:
    """The marker follows the finalized selection, not the last epoch."""
    from otuformer.downstream import commands as module

    markers: list[float] = []

    class _Axis:
        def plot(self, *args, **kwargs) -> None:
            pass

        def axvline(self, value, **kwargs) -> None:
            markers.append(value)

        def grid(self, *args, **kwargs) -> None:
            pass

        def legend(self, *args, **kwargs) -> None:
            pass

        def set_xlabel(self, *args, **kwargs) -> None:
            pass

        def set_ylabel(self, *args, **kwargs) -> None:
            pass

        def set_title(self, *args, **kwargs) -> None:
            pass

    class _Figure:
        def tight_layout(self) -> None:
            pass

    class _Pages:
        def __init__(self, path) -> None:
            self.path = Path(path)

        def __enter__(self):
            return self

        def __exit__(self, *args) -> bool:
            return False

        def savefig(self, figure, **kwargs) -> None:
            self.path.write_bytes(b"%PDF-1.4\n")

    pyplot = types.ModuleType("matplotlib.pyplot")
    pyplot.subplots = lambda *args, **kwargs: (_Figure(), (_Axis(), _Axis()))
    pyplot.close = lambda figure: None
    matplotlib = types.ModuleType("matplotlib")
    matplotlib.use = lambda backend: None
    backend_pdf = types.ModuleType("matplotlib.backends.backend_pdf")
    backend_pdf.PdfPages = _Pages
    monkeypatch.setitem(sys.modules, "matplotlib", matplotlib)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", pyplot)
    monkeypatch.setitem(sys.modules, "matplotlib.backends", types.ModuleType("matplotlib.backends"))
    monkeypatch.setitem(sys.modules, "matplotlib.backends.backend_pdf", backend_pdf)

    history = [
        types.SimpleNamespace(
            epoch=epoch,
            mean_loss=1.0 - epoch / 10,
            accuracy=0.5,
            balanced_accuracy=0.4 + epoch / 10,
            mean_class_recall_1_9=0.3,
            mean_class_recall_10_19=None,
            mean_class_recall_20_plus=None,
        )
        for epoch in range(4)
    ]
    result = types.SimpleNamespace(history=history, selected_epoch=1)

    path = tmp_path / "curves.pdf"
    assert module._render_training_curves(path, result) is True
    assert markers and set(markers) == {1}


def test_predict_without_rejection_is_closed_set(trained, tmp_path: Path) -> None:
    out = tmp_path / "predict"

    result = RUNNER.invoke(app, predict_args(trained, out))

    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader((out / "predictions.csv").open()))
    assert rows
    # A closed-set run makes no rejection decision, so it records none.
    assert "accepted" not in rows[0]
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


def test_predict_overwrite_replaces_previous_artifacts(trained, tmp_path: Path) -> None:
    """A successful run still replaces the directory it finally commits to."""
    out = tmp_path / "predict"
    RUNNER.invoke(app, predict_args(trained, out))
    (out / "stale.txt").write_text("old\n", encoding="utf-8")

    result = RUNNER.invoke(app, predict_args(trained, out, "--overwrite"))

    assert result.exit_code == 0, result.output
    assert not (out / "stale.txt").exists()
    assert (out / "predictions.csv").is_file()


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

# ------------------------------------------------------- retrieval round trips

def test_retrieve_writes_a_bounded_ranking(trained, tmp_path: Path) -> None:
    fx = trained["fx"]
    out = tmp_path / "retrieve"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "retrieve",
            "--embeddings", str(fx["test_features"]),
            "--embeddings", str(fx["train_features"]),
            "--feature-id", "fx",
            "--gallery-data", str(fx["train"]),
            "--query-data", str(fx["test"]),
            "--top-k", "2",
            "--out-dir", str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader((out / "ranking.csv").open()))
    assert len(rows) == 2 * len(list(csv.DictReader(fx["test"].open())))
    record = json.loads((out / "run_provenance.json").read_text())
    assert record["effective"]["requested_k"] == 2
    assert record["artifact_type"] == "retrieval_ranking"


def test_full_ranking_and_explicit_top_k_conflict(trained, tmp_path: Path) -> None:
    fx = trained["fx"]
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "retrieve",
            "--embeddings", str(fx["test_features"]),
            "--embeddings", str(fx["train_features"]),
            "--feature-id", "fx",
            "--gallery-data", str(fx["train"]),
            "--query-data", str(fx["test"]),
            "--full-ranking",
            "--top-k", "3",
            "--out-dir", str(tmp_path / "retrieve"),
        ],
    )

    assert result.exit_code == 2
    assert "mutually exclusive" in result.output


def test_retrieve_then_evaluate_reports_hit_and_recall(trained, tmp_path: Path) -> None:
    fx = trained["fx"]
    ranking_dir = tmp_path / "retrieve"
    RUNNER.invoke(
        app,
        [
            "downstream", "classify", "retrieve",
            "--embeddings", str(fx["test_features"]),
            "--embeddings", str(fx["train_features"]),
            "--feature-id", "fx",
            "--gallery-data", str(fx["train"]),
            "--query-data", str(fx["test"]),
            "--full-ranking",
            "--out-dir", str(ranking_dir),
        ],
    )

    out = tmp_path / "evaluate"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "evaluate",
            "--predictions", str(ranking_dir / "ranking.csv"),
            "--query-data", str(fx["test"]),
            "--gallery-data", str(fx["train"]),
            "--out-dir", str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    metrics = json.loads((out / "metrics.json").read_text())
    assert "hit@1" in metrics and "recall@1" in metrics and "mAP" in metrics


def test_knn_then_evaluate_reports_classification_metrics(trained, tmp_path: Path) -> None:
    fx = trained["fx"]
    knn_dir = tmp_path / "knn"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "knn",
            "--embeddings", str(fx["test_features"]),
            "--embeddings", str(fx["train_features"]),
            "--feature-id", "fx",
            "--gallery-data", str(fx["train"]),
            "--query-data", str(fx["test"]),
            "--k", "3",
            "--out-dir", str(knn_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (knn_dir / "evidence.csv").is_file()

    out = tmp_path / "evaluate"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "evaluate",
            "--predictions", str(knn_dir / "predictions.csv"),
            "--query-data", str(fx["test"]),
            "--gallery-data", str(fx["train"]),
            "--out-dir", str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["samples"] == len(list(csv.DictReader(fx["test"].open())))
    assert "queries_with_five_candidates" in metrics


def _read_metrics_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["metric", "value", "unavailable_reason"]
        return list(reader)


def test_metric_rows_keep_a_real_zero_and_blank_an_unavailable_metric() -> None:
    from otuformer.downstream.commands import _metric_rows

    rows = _metric_rows(
        {
            "metrics": {"zero_metric": 0.0},
            "unavailable_metrics": {"truncated_metric": "truncated ranking"},
        }
    )

    assert rows == [
        {"metric": "truncated_metric", "value": "", "unavailable_reason": "truncated ranking"},
        {"metric": "zero_metric", "value": 0.0, "unavailable_reason": ""},
    ]


def test_evaluate_writes_metrics_csv_matching_metrics_json(
    trained, tmp_path: Path
) -> None:
    """Task 10: one stable-order row per aggregate metric, values in parity."""
    fx = trained["fx"]
    predict_dir = tmp_path / "predict"
    RUNNER.invoke(app, predict_args(trained, predict_dir))
    out = tmp_path / "evaluate"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "evaluate",
            "--predictions", str(predict_dir / "predictions.csv"),
            "--truth-data", str(fx["test"]),
            "--out-dir", str(out),
        ],
    )
    assert result.exit_code == 0, result.output

    rows = _read_metrics_csv(out / "metrics.csv")
    names = [row["metric"] for row in rows]
    assert names == sorted(names)
    assert len(names) == len(set(names))

    metrics = json.loads((out / "metrics.json").read_text())
    by_name = {row["metric"]: row for row in rows}
    for name, value in metrics.items():
        assert by_name[name]["value"] != "", name
        assert float(by_name[name]["value"]) == float(value)
        assert by_name[name]["unavailable_reason"] == ""
    assert "ranking" not in by_name
    assert "auroc" not in by_name
    record = json.loads((out / "run_provenance.json").read_text())
    assert any(item["path"] == "metrics.csv" for item in record["artifacts"])


def test_evaluate_metrics_csv_reports_unavailable_map_as_a_blank_row(
    trained, tmp_path: Path
) -> None:
    fx = trained["fx"]
    ranking_dir = tmp_path / "retrieve"
    RUNNER.invoke(
        app,
        [
            "downstream", "classify", "retrieve",
            "--embeddings", str(fx["test_features"]),
            "--embeddings", str(fx["train_features"]),
            "--feature-id", "fx",
            "--gallery-data", str(fx["train"]),
            "--query-data", str(fx["test"]),
            "--top-k", "2",
            "--out-dir", str(ranking_dir),
        ],
    )
    out = tmp_path / "evaluate"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "evaluate",
            "--predictions", str(ranking_dir / "ranking.csv"),
            "--query-data", str(fx["test"]),
            "--gallery-data", str(fx["train"]),
            "--out-dir", str(out),
        ],
    )
    assert result.exit_code == 0, result.output

    rows = {row["metric"]: row for row in _read_metrics_csv(out / "metrics.csv")}
    assert rows["hit@2"]["value"] != ""
    assert rows["mAP"]["value"] == ""
    assert rows["mAP"]["unavailable_reason"]
    assert "ranking" not in rows


def test_train_predict_evaluate_needs_only_saved_evidence(trained, tmp_path: Path) -> None:
    fx = trained["fx"]
    predict_dir = tmp_path / "predict"
    RUNNER.invoke(app, predict_args(trained, predict_dir))

    out = tmp_path / "evaluate"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "evaluate",
            "--predictions", str(predict_dir / "predictions.csv"),
            "--truth-data", str(fx["test"]),
            "--out-dir", str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["top1_accuracy"] > 0.5
    # The artifact of a no-rejection run is scored as closed-set classification.
    assert "known_false_rejection" not in metrics


def test_evaluate_fails_on_mismatched_truth_without_writing_output(
    trained, tmp_path: Path
) -> None:
    fx = trained["fx"]
    predict_dir = tmp_path / "predict"
    RUNNER.invoke(app, predict_args(trained, predict_dir))
    other = _write_csv(
        tmp_path / "other.csv", ["image", "label"], [["unknown.png", "alpha"]]
    )
    out = tmp_path / "evaluate"

    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "evaluate",
            "--predictions", str(predict_dir / "predictions.csv"),
            "--truth-data", str(other),
            "--out-dir", str(out),
        ],
    )

    assert result.exit_code == 2
    assert "no truth row" in result.output
    assert not (out / "metrics.json").exists()


def test_failed_evaluate_with_overwrite_keeps_the_previous_output(
    trained, tmp_path: Path
) -> None:
    """Validation failures must not clear an existing --out-dir (plan Task 8)."""
    fx = trained["fx"]
    predict_dir = tmp_path / "predict"
    RUNNER.invoke(app, predict_args(trained, predict_dir))
    other = _write_csv(
        tmp_path / "other.csv", ["image", "label"], [["unknown.png", "alpha"]]
    )
    out = tmp_path / "evaluate"
    out.mkdir()
    (out / "keep.txt").write_text("previous result\n", encoding="utf-8")

    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "evaluate",
            "--predictions", str(predict_dir / "predictions.csv"),
            "--truth-data", str(other),
            "--out-dir", str(out),
            "--overwrite",
        ],
    )

    assert result.exit_code == 2
    assert (out / "keep.txt").is_file()
    assert not (out / "metrics.json").exists()


def test_predict_saves_top5_and_evaluate_scores_it(trained, tmp_path: Path) -> None:
    """Design §6 wants Top-5 for linear predictions, so predict saves the order."""
    fx = trained["fx"]
    predict_dir = tmp_path / "predict"
    RUNNER.invoke(app, predict_args(trained, predict_dir))
    rows = list(csv.DictReader((predict_dir / "predictions.csv").open()))
    assert rows
    for row in rows:
        labels = row["top5"].split("|")
        assert 1 <= len(labels) <= 5
        assert labels[0] == row["candidate"]

    out = tmp_path / "evaluate"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "evaluate",
            "--predictions", str(predict_dir / "predictions.csv"),
            "--truth-data", str(fx["test"]),
            "--out-dir", str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    metrics = json.loads((out / "metrics.json").read_text())
    assert "top5_accuracy" in metrics
    record = json.loads((out / "run_provenance.json").read_text())
    assert record["held_out_test"]["independence"] == "verified_by_id"


def test_unknown_test_species_must_be_disjoint_from_unknown_calibration_species() -> None:
    """Design §4.1: a calibrated unknown species is not held-out evidence."""
    from types import SimpleNamespace

    from otuformer.downstream.commands import _unknown_species_check

    prior = {"calibration:unknown": {"ids": ["u1"], "labels": ["delta"]}}
    overlapping = SimpleNamespace(role="truth", labels={"t1": "delta"})
    held_out = SimpleNamespace(role="truth", labels={"t1": "zeta"})

    with pytest.raises(ValueError, match="unknown test species"):
        _unknown_species_check([overlapping], prior, {"alpha", "beta"})
    assert (
        _unknown_species_check([held_out], prior, {"alpha", "beta"})["status"]
        == "verified"
    )


def test_calibrate_rejects_overlap_with_the_heads_train_split(
    trained, tmp_path: Path
) -> None:
    """Design §4.1: train and every calibration selection must be disjoint."""
    fx = trained["fx"]

    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "calibrate",
            "--head", str(trained["head"]),
            "--embeddings", str(fx["train_features"]),
            "--embeddings", str(fx["val_features"]),
            "--feature-id", "fx",
            "--known-data", str(fx["train"]),
            "--score-method", "max-softmax",
            "--max-known-frr", "0.1",
            "--out-dir", str(tmp_path / "calibrate"),
        ],
    )

    assert result.exit_code == 2
    assert "overlaps the head's train role" in result.output


def test_evaluate_accepts_no_model_or_image_options(trained, tmp_path: Path) -> None:
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "evaluate",
            "--predictions", "x.csv",
            "--checkpoint", "m.pth",
            "--out-dir", str(tmp_path / "evaluate"),
        ],
    )

    assert result.exit_code == 2
    assert "No such option" in result.output or "--checkpoint" in result.output


def test_run_log_replays_a_repeatable_option_once_per_file(trained, tmp_path: Path) -> None:
    """The logged Command line must be copy-runnable (master design §2.3)."""
    fx = trained["fx"]
    out = tmp_path / "retrieve"
    RUNNER.invoke(
        app,
        [
            "downstream", "classify", "retrieve",
            "--embeddings", str(fx["test_features"]),
            "--embeddings", str(fx["train_features"]),
            "--feature-id", "fx",
            "--gallery-data", str(fx["train"]),
            "--query-data", str(fx["test"]),
            "--top-k", "2",
            "--out-dir", str(out),
        ],
    )

    log = (out / "logs" / "downstream-classify-retrieve.log").read_text()
    command = next(line for line in log.splitlines() if "Command:" in line)
    assert command.count("--embeddings") == 2
    assert "PosixPath(" not in command
    assert "[" not in command.split("Command:", 1)[1]


def test_predict_rejects_a_cosine_artifact_from_another_gallery(trained, tmp_path: Path) -> None:
    """A cosine threshold stays bound to the gallery it was calibrated on."""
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
            "--gallery-data", str(fx["train"]),
            "--score-method", "gallery-cosine",
            "--max-known-frr", "0.5",
            "--out-dir", str(calibration_dir),
        ],
    )
    payload = json.loads((calibration_dir / "calibration.json").read_text())
    payload["gallery_identity"]["gallery_sha256"] = "0" * 64
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(payload), encoding="utf-8")

    out = tmp_path / "predict"
    result = RUNNER.invoke(
        app,
        predict_args(
            trained, out, "--calibration", str(tampered), "--gallery-data", str(fx["train"])
        ),
    )

    assert result.exit_code == 2
    assert "gallery" in result.output
    assert not (out / "predictions.csv").exists()


def test_predict_refuses_to_overwrite_its_image_root(trained, tmp_path: Path) -> None:
    """--overwrite must never clear the images this run is about to read."""
    images = tmp_path / "images"
    images.mkdir()
    (images / "keep.png").write_bytes(b"x")
    fx = trained["fx"]

    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "train",
            "--checkpoint", str(fx["checkpoint"]),
            "--input-images-dir", str(images),
            "--train-data", str(fx["train"]),
            "--val-data", str(fx["val"]),
            "--out-dir", str(images),
            "--overwrite",
        ],
    )

    assert result.exit_code == 2
    assert (images / "keep.png").is_file()


def test_calibration_artifact_reports_distinct_and_saturated_scores(
    trained, tmp_path: Path
) -> None:
    """Design §5.3 asks for the distinct-score count and how many hit the top."""
    fx = trained["fx"]
    out = tmp_path / "calibrate"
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
            "--max-known-frr", "0.5",
            "--out-dir", str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    artifact = json.loads((out / "calibration.json").read_text())
    summary = artifact["calibration"]["diagnostics"]["known_score_summary"]
    assert summary["distinct"] > 0
    assert summary["at_top_of_range"] >= 0
    assert summary["samples"] == 3
