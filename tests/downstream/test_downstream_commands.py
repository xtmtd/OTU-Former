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

from tests.support.downstream import write_downstream_fixture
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
    return {"root": root, "fx": fx, "head": head_dir / "head.pth"}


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


@pytest.mark.parametrize("damage", [
    "weight_list", "feature_identity", "settings", "validation", "format_version",
    "fractional_version", "boolean_version", "string_classes",
    "duplicate_class", "empty_class", "non_string_class",
])
def test_malformed_head_is_an_input_error_before_overwrite(trained, tmp_path, damage):
    import torch

    payload = torch.load(trained["head"], weights_only=True)
    if damage == "weight_list":
        payload["linear"]["weight"] = payload["linear"]["weight"].tolist()
    elif damage == "format_version":
        payload["format_version"] = None
    elif damage == "fractional_version":
        payload["format_version"] = 1.9
    elif damage == "boolean_version":
        payload["format_version"] = True
    elif damage == "string_classes":
        payload["classes"] = "".join(chr(ord("a") + i) for i in range(len(payload["classes"])))
    elif damage == "duplicate_class":
        payload["classes"][1] = payload["classes"][0]
    elif damage == "empty_class":
        payload["classes"][0] = ""
    elif damage == "non_string_class":
        payload["classes"][0] = ["invalid"]
    else:
        del payload[damage]
    head = tmp_path / "head.pth"
    torch.save(payload, head)
    out = tmp_path / "output"
    out.mkdir()
    sentinel = out / "keep.bin"
    sentinel.write_bytes(b"old output\x00")
    result = RUNNER.invoke(app, predict_args({**trained, "head": head}, out, "--overwrite"))
    assert result.exit_code == 2, (result.output, result.exception)
    assert "head" in result.output
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {"keep.bin": b"old output\x00"}


@pytest.mark.parametrize("input_mode", ["embeddings", "checkpoint"])
def test_fresh_process_workflow_and_resume(tmp_path, input_mode):
    import subprocess
    import sys

    import torch

    fx = write_downstream_fixture(tmp_path / "fixture")
    features = ["--checkpoint", str(fx["checkpoint"]), "--input-images-dir", str(fx["images"]),
                "--device", "cpu", "--num-workers", "0"] if input_mode == "checkpoint" else [
        "--feature-id", "fixture", *[token for role in ("train", "val", "test")
                                       for token in ("--embeddings", str(fx[f"{role}_features"]))],
    ]

    def cli(leaf, name, *args, status=0):
        out = tmp_path / name
        proc = subprocess.run([sys.executable, "-c", "from otuformer.cli.main import app; app()",
                               "downstream", "classify", leaf, "--out-dir", str(out), *map(str, args)],
                              capture_output=True, text=True, timeout=60)
        assert proc.returncode == status, proc.stdout + proc.stderr
        if status == 0:
            assert (out / "logs" / f"downstream-classify-{leaf}.log").is_file()
            record = json.loads((out / "run_provenance.json").read_text())
            assert all((out / artifact["path"]).is_file() for artifact in record["artifacts"])
        return out

    split = ["--train-data", fx["train"], "--val-data", fx["val"], "--group-column", "group"]
    train = cli("train", "train", *features, *split, "--max-epochs", 2, "--save-every-epochs", 1)
    assert {str(path.relative_to(train)) for path in train.rglob("*") if path.is_file()} == {
        "head.pth", "head_latest.pth", "head_epoch_0001.pth", "head_epoch_0002.pth",
        "training_run.json", "training.json", "validation.json", "run_provenance.json",
        "logs/downstream-classify-train.log", "logs/epoch_metrics.classify.csv", "logs/training_curves_classify.pdf",
    }
    branch = cli("train", "branch", *features, *split, "--resume", train / "head_epoch_0001.pth")
    def history_rows(path):
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        index = rows[0].index("elapsed_seconds")
        return [[cell for position, cell in enumerate(row) if position != index] for row in rows]
    assert history_rows(branch / "logs/epoch_metrics.classify.csv") == history_rows(train / "logs/epoch_metrics.classify.csv")
    cli("train", "train", *features, *split, "--resume", train / "head_latest.pth", "--max-epochs", 3)
    assert (train / "head_epoch_0003.pth").is_file()

    head = branch / "head.pth"
    if input_mode == "embeddings":
        # The old v1 head uses float64 affine tensors, epoch-zero metadata and a .pt suffix.
        legacy = torch.load(head, weights_only=True)
        legacy["linear"] = {name: tensor.double() for name, tensor in legacy["linear"].items()}
        legacy["validation"]["selected_epoch"] = 0
        head = tmp_path / "head.pt"
        torch.save(legacy, head)
    calibrated = cli("calibrate", "calibrate", *features, "--head", head, "--known-data", fx["val"],
                     "--score-method", "max-softmax", "--max-known-frr", 0.1)
    prediction = cli("predict", "predict", *features, "--head", head, "--input-data", fx["test"],
                     "--calibration", calibrated / "calibration.json", "--include-input-column", "group",
                     "--save-probabilities")
    assert {p.name for p in prediction.iterdir()} == {
        "logs", ".batch-resume", "predictions.csv", "log_probabilities.csv", "probabilities.csv", "summary.json", "run_provenance.json",
    }
    evaluation = cli("evaluate", "evaluate", "--predictions", prediction, "--truth-data", fx["test"])
    before = {p.relative_to(evaluation): p.read_bytes() for p in evaluation.rglob("*") if p.is_file()}
    assert {Path(name) for name in ("confusion.csv", "confusion_matrix.csv", "confusion_matrix_normalized.csv")} <= before.keys()
    cli("evaluate", "evaluate", "--predictions", prediction, "--truth-data", fx["val"], "--overwrite", status=2)
    assert {p.relative_to(evaluation): p.read_bytes() for p in evaluation.rglob("*") if p.is_file()} == before
    pair = ["--gallery-data", fx["train"], "--query-data", fx["test"]]
    ranking = cli("retrieve", "retrieve", *features, *pair)
    knn = cli("knn", "knn", *features, *pair, "--k", 1)
    cli("evaluate", "retrieval-eval", "--predictions", ranking, *pair)
    cli("evaluate", "knn-eval", "--predictions", knn, *pair)


def test_negative_seed_is_rejected_before_overwrite(trained, tmp_path):
    fx = trained["fx"]
    out = tmp_path / "existing"
    out.mkdir()
    sentinel = out / "keep.txt"
    sentinel.write_text("prior result")
    result = RUNNER.invoke(app, [
        "downstream", "classify", "train", "--embeddings", str(fx["train_features"]),
        "--embeddings", str(fx["val_features"]), "--feature-id", "fx",
        "--train-data", str(fx["train"]), "--val-data", str(fx["val"]),
        "--seed", "-1", "--out-dir", str(out), "--overwrite",
    ])
    assert result.exit_code == 2 and "--seed" in result.output
    assert sentinel.read_text() == "prior result"
    assert list(out.iterdir()) == [sentinel]


def test_train_resumes_latest_and_branches_from_earlier_snapshot(trained, tmp_path):
    import torch

    fx = trained["fx"]
    source = tmp_path / "source"
    branch = tmp_path / "branch"
    args = ["downstream", "classify", "train", "--embeddings", str(fx["train_features"]),
            "--embeddings", str(fx["val_features"]), "--feature-id", "fx",
            "--train-data", str(fx["train"]), "--val-data", str(fx["val"])]
    def run(out, *extra):
        return RUNNER.invoke(app, [*args, "--out-dir", str(out), *extra])

    result = run(source, "--max-epochs", "3", "--save-every-epochs", "1", "--long-tail", "cb-drw")
    assert result.exit_code == 0, result.output
    latest = source / "head_latest.pth"
    earlier = source / "head_epoch_0001.pth"
    before = latest.read_bytes()
    corrupt = tmp_path / "corrupt.pth"
    corrupt.write_bytes(b"not a snapshot")
    bad = run(source, "--resume", str(corrupt))
    assert bad.exit_code == 2 and "cannot resume" in bad.output
    assert latest.read_bytes() == before
    bad = run(source, "--resume", str(earlier))
    assert bad.exit_code == 2 and "new output directory" in bad.output
    assert latest.read_bytes() == before
    latest.write_bytes(earlier.read_bytes())
    replaced_files = {path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    bad = run(source, "--resume", str(latest), "--max-epochs", "4")
    assert bad.exit_code == 2 and "latest" in bad.output
    assert {path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()} == replaced_files
    latest.write_bytes(before)
    for field in ("best_score", "best_weight", "optimizer", "optimizer_betas"):
        payload = torch.load(latest, weights_only=True)
        if field == "optimizer":
            payload["fit"]["optimizer"]["state"].clear()
        elif field == "optimizer_betas":
            del payload["fit"]["optimizer"]["param_groups"][0]["betas"]
        else:
            del payload["fit"][field]
        latest.write_bytes(b"")
        torch.save(payload, latest)
        corrupted = {path.relative_to(source): path.read_bytes()
                     for path in source.rglob("*") if path.is_file()}
        bad = run(source, "--resume", str(latest), "--max-epochs", "4")
        assert bad.exit_code == 2 and "cannot resume" in bad.output
        assert {path.relative_to(source): path.read_bytes()
                for path in source.rglob("*") if path.is_file()} == corrupted
    latest.write_bytes(before)
    bad = run(source, "--resume", str(latest), "--max-epochs", "4", "--monitor", "balanced-accuracy")
    assert bad.exit_code == 2 and "monitor" in bad.output
    assert latest.read_bytes() == before
    prior_files = {path.relative_to(source): path.read_bytes()
                   for path in source.rglob("*") if path.is_file()}
    bad_feature = RUNNER.invoke(app, ["downstream", "classify", "train",
        "--embeddings", str(fx["train_features"]), "--embeddings", str(fx["val_features"]),
        "--feature-id", "other-space", "--train-data", str(fx["train"]), "--val-data", str(fx["val"]),
        "--resume", str(latest), "--max-epochs", "4", "--out-dir", str(source)])
    assert bad_feature.exit_code == 2 and "does not match" in bad_feature.output
    assert {path.relative_to(source): path.read_bytes()
            for path in source.rglob("*") if path.is_file()} == prior_files
    for malformed in ("best_weight", "optimizer"):
        payload = torch.load(latest, weights_only=True)
        if malformed == "best_weight":
            payload["fit"].pop("best_weight")
        else:
            payload["fit"]["optimizer"]["state"].clear()
        latest.write_bytes(b"")
        torch.save(payload, latest)
        snapshot = {path.relative_to(source): path.read_bytes()
                    for path in source.rglob("*") if path.is_file()}
        bad = run(source, "--resume", str(latest), "--max-epochs", "4")
        assert bad.exit_code == 2
        assert {path.relative_to(source): path.read_bytes()
                for path in source.rglob("*") if path.is_file()} == snapshot
        latest.write_bytes(before)
    alternate_val = tmp_path / "reordered-val.csv"
    with fx["val"].open(newline="") as stream:
        val_rows = list(csv.reader(stream))
    _write_csv(alternate_val, val_rows[0], list(reversed(val_rows[1:])))
    bad = RUNNER.invoke(app, ["downstream", "classify", "train", "--embeddings", str(fx["train_features"]),
                              "--embeddings", str(fx["val_features"]), "--feature-id", "fx",
                              "--train-data", str(fx["train"]), "--val-data", str(alternate_val),
                              "--resume", str(latest), "--max-epochs", "4", "--out-dir", str(source)])
    assert bad.exit_code == 2 and "does not match" in bad.output
    assert {path.relative_to(source): path.read_bytes()
            for path in source.rglob("*") if path.is_file()} == prior_files
    result = run(branch, "--resume", str(earlier))
    assert result.exit_code == 0, result.output
    assert latest.read_bytes() == before
    expected = torch.load(latest, weights_only=True)["fit"]
    actual = torch.load(branch / latest.name, weights_only=True)["fit"]
    assert [
        {key: value for key, value in row.items() if key != "elapsed_seconds"}
        for row in actual["history"]
    ] == [
        {key: value for key, value in row.items() if key != "elapsed_seconds"}
        for row in expected["history"]
    ]
    torch.testing.assert_close(actual["linear"]["weight"], expected["linear"]["weight"], atol=0, rtol=0)
    progress = source / "logs/epoch_metrics.classify.csv"
    with progress.open("a") as stream:
        stream.write("stale,partial,row\n")
    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_text("keep me")
    linked_output = source / "training.json.part"
    linked_output.symlink_to(sentinel)
    invalid = run(source, "--resume", str(latest), "--max-epochs", "4")
    assert invalid.exit_code == 2 and "symlink" in invalid.output
    assert latest.read_bytes() == before and sentinel.read_text() == "keep me"
    linked_output.unlink()
    at_target = run(source, "--resume", str(latest))
    assert at_target.exit_code == 2 and "target is complete" in at_target.output
    assert latest.read_bytes() == before
    result = run(source, "--resume", str(latest), "--max-epochs", "4")
    assert result.exit_code == 0, result.output
    assert "stale" not in progress.read_text()
    assert "Resume" in (source / "logs/downstream-classify-train.log").read_text()
    final = torch.load(latest, weights_only=True)["fit"]
    assert final["epoch"] == 4 and final["total_steps"] == expected["total_steps"]


def test_patience_resume_restarts_window_but_preserves_best(trained, tmp_path):
    import torch

    fx = trained["fx"]
    out = tmp_path / "patience"
    args = ["downstream", "classify", "train", "--embeddings", str(fx["train_features"]),
            "--embeddings", str(fx["val_features"]), "--feature-id", "fx",
            "--train-data", str(fx["train"]), "--val-data", str(fx["val"]), "--out-dir", str(out)]
    result = RUNNER.invoke(app, [*args, "--max-epochs", "8", "--early-stopping-patience", "1"])
    assert result.exit_code == 0, result.output
    latest = out / "head_latest.pth"
    first = torch.load(latest, weights_only=True)["fit"]
    assert first["stop_reason"] == "patience"
    prior = latest.read_bytes()
    for extra in ([], ["--early-stopping-patience", "1"]):
        bad = RUNNER.invoke(app, [*args, "--resume", str(latest), *extra])
        assert bad.exit_code == 2 and "patience" in bad.output
        assert latest.read_bytes() == prior
    resumed = RUNNER.invoke(app, [*args, "--resume", str(latest), "--early-stopping-patience", "2"])
    assert resumed.exit_code == 0, resumed.output
    final = torch.load(latest, weights_only=True)
    assert final["fit"]["epoch"] == first["epoch"] + 2
    assert final["fit"]["selected_epoch"] == first["selected_epoch"]
    assert final["fit"]["history"][:first["epoch"]] == first["history"]
    assert final["lineage"]["patience_window_restarted"] is True


def test_checkpoint_training_preserves_explicit_ids_distinct_from_image_names(trained, tmp_path):
    fx = trained["fx"]
    train = _write_csv(tmp_path / "train-explicit.csv", ["id", "image", "label", "group"], [
        ["specimen-a", "a001.png", "alpha", "spec_a1"],
        ["specimen-b", "b001.png", "beta", "spec_b1"],
        ["specimen-g", "g001.png", "gamma", "spec_g1"],
    ])
    val = _write_csv(tmp_path / "val-explicit.csv", ["id", "image", "label", "group"], [
        ["val-a", "a005.png", "alpha", "spec_a3"],
        ["val-b", "b005.png", "beta", "spec_b3"],
        ["val-g", "g005.png", "gamma", "spec_g3"],
    ])
    out = tmp_path / "trained"
    result = RUNNER.invoke(app, [
        "downstream", "classify", "train", "--checkpoint", str(fx["checkpoint"]),
        "--input-images-dir", str(fx["images"]), "--device", "cpu", "--num-workers", "0",
        "--train-data", str(train), "--val-data", str(val), "--group-column", "group",
        "--max-epochs", "1", "--out-dir", str(out),
    ])
    assert result.exit_code == 0, result.output
    record = json.loads((out / "run_provenance.json").read_text())
    assert record["roles"]["train"]["ids"] == ["specimen-a", "specimen-b", "specimen-g"]
    predict = _write_csv(tmp_path / "predict-explicit.csv", ["id", "image"], [["query-id", "a004.png"]])
    pred_out = tmp_path / "predicted"
    result = RUNNER.invoke(app, [
        "downstream", "classify", "predict", "--head", str(out / "head.pth"),
        "--checkpoint", str(fx["checkpoint"]), "--input-images-dir", str(fx["images"]),
        "--device", "cpu", "--num-workers", "0", "--input-data", str(predict), "--out-dir", str(pred_out),
    ])
    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader((pred_out / "predictions.csv").read_text().splitlines()))
    assert rows[0]["sample_id"] == "query-id"


def test_augmented_train_resume_only_reencodes_needed_epochs(trained, tmp_path, monkeypatch):
    import torch
    from otuformer.downstream.classify import commands

    fx = trained["fx"]
    source, branch = tmp_path / "source", tmp_path / "branch"
    args = ["downstream", "classify", "train", "--checkpoint", str(fx["checkpoint"]),
            "--input-images-dir", str(fx["images"]), "--train-data", str(fx["train"]),
            "--val-data", str(fx["val"]), "--device", "cpu", "--num-workers", "0"]
    load = commands.load_features
    encoded = []

    def observe(values, *, role_selection, epoch=None):
        encoded.append((role_selection.role, epoch))
        return load(values, role_selection=role_selection, epoch=epoch)

    monkeypatch.setattr(commands, "load_features", observe)
    result = RUNNER.invoke(app, [*args, "--augmentation", "conservative", "--max-epochs", "3",
                                "--save-every-epochs", "2", "--out-dir", str(source)])
    assert result.exit_code == 0, result.output
    assert encoded == [("val", None), ("train", 1), ("train", 2), ("train", 3)]
    assert not (source / "head_epoch_0001.pth").exists()
    encoded.clear()
    result = RUNNER.invoke(app, [*args, "--resume", str(source / "head_epoch_0002.pth"),
                                "--out-dir", str(branch)])
    assert result.exit_code == 0, result.output
    assert encoded == [("val", None), ("train", 3)]
    log = (branch / "logs/downstream-classify-train.log").read_text()
    assert "train epoch=3 augmentation=conservative images in" in log
    expected = torch.load(source / "head_latest.pth", weights_only=True)["fit"]
    actual = torch.load(branch / "head_latest.pth", weights_only=True)["fit"]
    assert [
        {key: value for key, value in row.items() if key != "elapsed_seconds"}
        for row in actual["history"]
    ] == [
        {key: value for key, value in row.items() if key != "elapsed_seconds"}
        for row in expected["history"]
    ]
    torch.testing.assert_close(actual["linear"]["weight"], expected["linear"]["weight"], atol=0, rtol=0)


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
            "total_epochs",
            "selected_epoch",
            "monitor",
            "monitor_value",
            "best_value",
            "elapsed_seconds",
            "head_lr",
            "backbone_lr",
            "readout_lr",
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
    from otuformer.downstream.classify.commands import EPOCH_METRIC_COLUMNS, _open_epoch_metrics
    from otuformer.downstream.classify.head import fit_linear_head

    features = np.asarray([[1.0, 0.0], [1.1, 0.0], [0.0, 1.0], [0.0, 1.1]])
    labels = ["alpha", "alpha", "beta", "beta"]
    path = tmp_path / "logs" / "epoch_metrics.classify.csv"
    handle, write = _open_epoch_metrics(path)

    def interrupt_after_two(record) -> None:
        write(record)
        if record.epoch == 2:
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
        assert [row["epoch"] for row in reader] == ["1", "2"]


@pytest.mark.parametrize("overwrite", [False, True])
def test_train_exposes_metrics_before_completion(trained, tmp_path, monkeypatch, overwrite) -> None:
    from otuformer.downstream.classify import commands

    fx = trained["fx"]
    out = tmp_path / "live"
    if overwrite:
        out.mkdir()
        (out / "previous.bin").write_bytes(b"previous run")
    open_metrics = commands._open_epoch_metrics

    def observe(path):
        handle, write = open_metrics(path)

        def inspect(record):
            write(record)
            assert path == out / commands.EPOCH_METRICS_FILE
            with path.open(newline="", encoding="utf-8") as stream:
                assert len(list(csv.DictReader(stream))) == 1
            assert "[Stage] execution started" in (out / "logs/downstream-classify-train.log").read_text()
            assert not (out / "previous.bin").exists()
            assert not (out / "run_provenance.json").exists()
            raise ValueError("stopped after first epoch")

        return handle, inspect

    monkeypatch.setattr(commands, "_open_epoch_metrics", observe)
    result = RUNNER.invoke(app, [
        "downstream", "classify", "train", "--train-data", str(fx["train"]),
        "--val-data", str(fx["val"]), "--embeddings", str(fx["train_features"]),
        "--embeddings", str(fx["val_features"]), "--feature-id", "fx",
        "--max-epochs", "2", "--out-dir", str(out), *(["--overwrite"] if overwrite else []),
    ])
    assert result.exit_code == 2, result.output
    assert "stopped after first epoch" in result.output
    assert (out / commands.EPOCH_METRICS_FILE).is_file()
    assert not (out / "run_provenance.json").exists()


def test_training_curves_mark_the_selected_epoch(tmp_path: Path, monkeypatch) -> None:
    """The marker follows the finalized selection, not the last epoch."""
    from otuformer.downstream.classify import commands as module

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
    pyplot.subplots = lambda *args, **kwargs: (_Figure(), (_Axis(), _Axis(), _Axis()))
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
            last_lambda=None,
        )
        for epoch in range(1, 5)
    ]
    result = types.SimpleNamespace(history=history, selected_epoch=1)

    path = tmp_path / "curves.pdf"
    assert module._render_training_curves(path, result) is True
    assert markers and set(markers) == {1}


def test_predict_exports_ordered_metadata_and_unmasked_probabilities(trained, tmp_path):
    rows = [["b004.png", "beta", "  specimen 2  "], ["a004.png", "alpha", "specimen 1"]]
    inputs = _write_csv(tmp_path / "input.csv", ["id", "label", "note"], rows)
    out = tmp_path / "predict"
    args = predict_args(trained, out, "--include-input-column", "note", "--save-probabilities",
                        "--reject-max-softmax-threshold", "1")
    args[args.index("--input-data") + 1] = str(inputs)
    result = RUNNER.invoke(app, args)
    assert result.exit_code == 0, result.output
    predictions = list(csv.DictReader((out / "predictions.csv").read_text().splitlines()))
    probs = list(csv.DictReader((out / "probabilities.csv").read_text().splitlines()))
    log_probability_rows = list(csv.DictReader((out / "log_probabilities.csv").read_text().splitlines()))
    summary = json.loads((out / "summary.json").read_text())
    columns = [summary["probability_columns"][label] for label in summary["classes"]]
    log_probability_columns = [summary["log_probability_columns"][label] for label in summary["classes"]]
    assert list(probs[0]) == ["sample_id", *columns]
    assert list(log_probability_rows[0]) == ["sample_id", *log_probability_columns]
    assert "logit_columns" not in summary
    assert not (out / "logits.csv").exists()
    for source, pred, probability, log_probability in zip(rows, predictions, probs, log_probability_rows, strict=True):
        assert pred["sample_id"] == probability["sample_id"] == log_probability["sample_id"] == source[0]
        assert [pred["input_label"], pred["input_note"]] == source[1:]
        assert pred["accepted"] == "False"
        vector = [float(probability[column]) for column in columns]
        log_vector = np.asarray([float(log_probability[column]) for column in log_probability_columns])
        assert np.exp(log_vector) == pytest.approx(np.asarray(vector), abs=1e-12, rel=1e-12)
        assert sum(vector) == pytest.approx(1)
        assert np.exp(log_vector).sum() == pytest.approx(1)
        assert max(vector) == pytest.approx(float(pred["max_softmax"]))
        assert summary["classes"][int(np.argmax(log_vector))] == pred["candidate"]
    previous = (out / "predictions.csv").read_bytes()
    for column, message in [("missing", "missing"), ("label", "reserved"), ("note", "duplicate")]:
        invalid = RUNNER.invoke(app, [*args, "--include-input-column", column, "--overwrite"])
        assert invalid.exit_code == 2 and message in invalid.output
        assert (out / "predictions.csv").read_bytes() == previous


def test_knn_copies_only_selected_query_metadata(trained, tmp_path):
    fx = trained["fx"]
    out = tmp_path / "knn"
    result = RUNNER.invoke(app, [
        "downstream", "classify", "knn", "--gallery-data", str(fx["train"]),
        "--query-data", str(fx["query"]), "--embeddings", str(fx["train_features"]),
        "--embeddings", str(fx["test_features"]), "--feature-id", "fx", "--k", "1",
        "--include-input-column", "group", "--out-dir", str(out),
    ])
    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader((out / "predictions.csv").read_text().splitlines()))
    assert rows[0]["input_group"] == "spec_a2"
    assert "input_label" not in rows[0]
    assert not (out / "probabilities.csv").exists()


def test_predict_without_rejection_is_closed_set(trained, tmp_path: Path) -> None:
    out = tmp_path / "predict"

    result = RUNNER.invoke(app, predict_args(trained, out))

    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader((out / "predictions.csv").open()))
    assert rows
    # A closed-set run makes no rejection decision, so it records none.
    assert "accepted" not in rows[0]
    assert "input_label" in rows[0]
    assert not (out / "probabilities.csv").exists()
    assert not (out / "log_probabilities.csv").exists()
    assert not (out / "logits.csv").exists()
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


def test_calibration_artifact_rejects_conflicting_method_and_policy_before_overwrite(
    trained, tmp_path: Path
) -> None:
    fx = trained["fx"]
    calibration_dir = tmp_path / "calibrate"
    result = RUNNER.invoke(app, [
        "downstream", "classify", "calibrate", "--head", str(trained["head"]),
        "--embeddings", str(fx["val_features"]), "--embeddings", str(fx["train_features"]),
        "--feature-id", "fx", "--known-data", str(fx["val"]),
        "--score-method", "max-softmax", "--max-known-frr", "0.05",
        "--out-dir", str(calibration_dir),
    ])
    assert result.exit_code == 0, result.output
    artifact_path = calibration_dir / "calibration.json"
    artifact = json.loads(artifact_path.read_text())
    artifact["method"] = "max-softmax"
    artifact["policy"] = {"policy": "numeric_pair", "method": "both",
                          "max_softmax": 0.5, "gallery_cosine": 0.2}
    artifact_path.write_text(json.dumps(artifact))

    out = tmp_path / "predict"
    out.mkdir()
    sentinel = out / "keep.txt"
    sentinel.write_text("preserve")
    result = RUNNER.invoke(app, predict_args(
        trained, out, "--calibration", str(artifact_path), "--overwrite"
    ))
    assert result.exit_code == 2 and "method" in result.output
    assert sentinel.read_text() == "preserve"
    assert {path.name for path in out.iterdir()} == {"keep.txt"}


def test_calibration_known_classes_must_be_modeled_even_without_unknown_data(
    trained, tmp_path: Path
) -> None:
    fx = trained["fx"]
    extra_features = tmp_path / "extra.csv"
    source_rows = list(csv.reader(fx["val_features"].open(newline="")))
    _write_csv(extra_features, source_rows[0], source_rows[1:])
    known = tmp_path / "known.csv"
    source_known = list(csv.reader(fx["val"].open(newline="")))
    _write_csv(known, source_known[0], [[row[0], "UNMODELED", *row[2:]] for row in source_known[1:]])
    out = tmp_path / "calibrate"
    result = RUNNER.invoke(app, [
        "downstream", "classify", "calibrate", "--head", str(trained["head"]),
        "--embeddings", str(extra_features), "--embeddings", str(fx["train_features"]),
        "--feature-id", "fx", "--known-data", str(known), "--score-method", "max-softmax",
        "--max-known-frr", "0.05", "--out-dir", str(out),
    ])
    assert result.exit_code == 2 and "modeled vocabulary" in result.output
    assert not out.exists()


def test_evaluate_does_not_verify_replaced_prediction_csv_from_old_provenance(trained, tmp_path: Path) -> None:
    import shutil
    fx = trained["fx"]
    output = tmp_path / "predict"
    result = RUNNER.invoke(app, predict_args(trained, output))
    assert result.exit_code == 0, result.output
    predictions = output / "predictions.csv"
    rows = list(csv.DictReader(predictions.open(newline="")))
    # Legacy directories have no mandatory batch publication receipt.
    shutil.rmtree(output / ".batch-resume")
    rows[0]["candidate"] = rows[1]["candidate"]
    labels = json.loads(rows[0]["top5"])
    rows[0]["top5"] = json.dumps([rows[0]["candidate"], *[label for label in labels if label != rows[0]["candidate"]]])
    rows[0]["final_label"] = rows[0]["candidate"]
    _write_csv(predictions, list(rows[0]), [list(row.values()) for row in rows])
    evaluated = tmp_path / "evaluation"
    result = RUNNER.invoke(app, [
        "downstream", "classify", "evaluate", "--predictions", str(predictions),
        "--truth-data", str(fx["test"]), "--out-dir", str(evaluated),
    ])
    assert result.exit_code == 0, result.output
    record = json.loads((evaluated / "run_provenance.json").read_text())
    assert record["held_out_test"]["independence"] == "unverified"
    assert "does not authenticate predictions.csv" in record["held_out_test"]["unverified"][0]


def test_cosine_preflight_ignores_unselected_zero_feature_rows(trained, tmp_path: Path) -> None:
    fx = trained["fx"]
    table = tmp_path / "features.csv"
    rows = list(csv.reader(fx["train_features"].open(newline="")))
    test_rows = list(csv.reader(fx["test_features"].open(newline="")))
    _write_csv(table, rows[0], [*rows[1:], *test_rows[1:], ["unused", *(["0"] * (len(rows[0]) - 1))]])
    out = tmp_path / "knn"
    result = RUNNER.invoke(app, [
        "downstream", "classify", "knn", "--embeddings", str(table), "--feature-id", "fx",
        "--gallery-data", str(fx["train"]), "--query-data", str(fx["test"]),
        "--k", "1", "--out-dir", str(out),
    ])
    assert result.exit_code == 0, result.output


def test_cosine_calibration_records_its_checked_gallery_role(
    trained, tmp_path: Path
) -> None:
    """The gallery the cosine threshold was calibrated against is prior evidence."""
    fx = trained["fx"]
    calibration_dir = tmp_path / "calibrate"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "calibrate",
            "--head", str(trained["head"]),
            "--embeddings", str(fx["val_features"]),
            "--embeddings", str(fx["train_features"]),
            "--embeddings", str(fx["test_features"]),
            "--feature-id", "fx",
            "--known-data", str(fx["val"]),
            "--gallery-data", str(fx["train"]),
            "--score-method", "gallery-cosine",
            "--max-known-frr", "0.05",
            "--out-dir", str(calibration_dir),
        ],
    )
    assert result.exit_code == 0, result.output

    artifact = json.loads((calibration_dir / "calibration.json").read_text())
    gallery_role = artifact["roles"]["gallery"]
    assert gallery_role["ids"]
    record = json.loads((calibration_dir / "run_provenance.json").read_text())
    assert record["roles"]["gallery"]["ids"] == gallery_role["ids"]

    out = tmp_path / "predict"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "predict",
            "--head", str(trained["head"]),
            "--embeddings", str(fx["val_features"]),
            "--embeddings", str(fx["train_features"]),
            "--embeddings", str(fx["test_features"]),
            "--feature-id", "fx",
            "--input-data", str(fx["test"]),
            "--gallery-data", str(fx["train"]),
            "--calibration", str(calibration_dir / "calibration.json"),
            "--out-dir", str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    predict_record = json.loads((out / "run_provenance.json").read_text())
    assert predict_record["calibration"]["roles"]["gallery"]["ids"] == gallery_role["ids"]

    evaluated = tmp_path / "evaluate"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "evaluate",
            "--predictions", str(out / "predictions.csv"),
            "--truth-data", str(fx["test"]),
            "--out-dir", str(evaluated),
        ],
    )
    assert result.exit_code == 0, result.output
    record = json.loads((evaluated / "run_provenance.json").read_text())
    priors = {check["prior"] for check in record["held_out_test"]["checks"]}
    assert "calibration:gallery" in priors


def test_cosine_calibration_reuses_gallery_when_feature_inputs_have_different_other_rows(
    trained, tmp_path: Path
) -> None:
    fx = trained["fx"]
    calibration_dir = tmp_path / "calibrate"
    result = RUNNER.invoke(app, [
        "downstream", "classify", "calibrate", "--head", str(trained["head"]),
        "--embeddings", str(fx["val_features"]), "--embeddings", str(fx["train_features"]),
        "--feature-id", "fx", "--known-data", str(fx["val"]),
        "--gallery-data", str(fx["train"]), "--score-method", "gallery-cosine",
        "--max-known-frr", "0.05", "--out-dir", str(calibration_dir),
    ])
    assert result.exit_code == 0, result.output
    # Reusing val + the same gallery is sufficient; unrelated calibration rows
    # are intentionally absent from the new feature inputs.
    out = tmp_path / "predict"
    result = RUNNER.invoke(app, [
        "downstream", "classify", "predict", "--head", str(trained["head"]),
        "--embeddings", str(fx["test_features"]), "--embeddings", str(fx["train_features"]),
        "--feature-id", "fx", "--input-data", str(fx["test"]),
        "--gallery-data", str(fx["train"]), "--calibration", str(calibration_dir / "calibration.json"),
        "--out-dir", str(out),
    ])
    assert result.exit_code == 0, result.output


def test_cosine_calibration_rejects_a_different_gallery_selection(
    trained, tmp_path: Path
) -> None:
    """The same feature table with another gallery subset is a different gallery."""
    fx = trained["fx"]
    calibration_dir = tmp_path / "calibrate"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "calibrate",
            "--head", str(trained["head"]),
            "--embeddings", str(fx["val_features"]),
            "--embeddings", str(fx["train_features"]),
            "--embeddings", str(fx["test_features"]),
            "--feature-id", "fx",
            "--known-data", str(fx["val"]),
            "--gallery-data", str(fx["train"]),
            "--score-method", "gallery-cosine",
            "--max-known-frr", "0.05",
            "--out-dir", str(calibration_dir),
        ],
    )
    assert result.exit_code == 0, result.output

    with fx["train"].open() as handle:
        table = list(csv.reader(handle))
    subset = _write_csv(tmp_path / "gallery-subset.csv", table[0], table[1:6])
    out = tmp_path / "predict"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "predict",
            "--head", str(trained["head"]),
            "--embeddings", str(fx["val_features"]),
            "--embeddings", str(fx["train_features"]),
            "--embeddings", str(fx["test_features"]),
            "--feature-id", "fx",
            "--input-data", str(fx["test"]),
            "--gallery-data", str(subset),
            "--calibration", str(calibration_dir / "calibration.json"),
            "--out-dir", str(out),
        ],
    )

    assert result.exit_code == 2
    assert "different gallery" in result.output
    assert "gallery_selection_sha256" in result.output
    assert "byte-for-byte, including formatting" in result.output
    assert not (out / "predictions.csv").exists()


def test_manual_cosine_predict_records_the_gallery_role(
    trained, tmp_path: Path
) -> None:
    """Manual cosine rejection must leave the gallery it scored against."""
    fx = trained["fx"]
    out = tmp_path / "predict"
    result = RUNNER.invoke(
        app,
        predict_args(
            trained,
            out,
            "--gallery-data", str(fx["train"]),
            "--reject-gallery-cosine-threshold", "0.5",
        ),
    )
    assert result.exit_code == 0, result.output

    record = json.loads((out / "run_provenance.json").read_text())
    train_ids = [row["image"] for row in csv.DictReader(fx["train"].open())]
    assert record["roles"]["gallery"]["ids"] == train_ids

    evaluated = tmp_path / "evaluate"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "evaluate",
            "--predictions", str(out / "predictions.csv"),
            "--truth-data", str(fx["test"]),
            "--out-dir", str(evaluated),
        ],
    )
    assert result.exit_code == 0, result.output
    record = json.loads((evaluated / "run_provenance.json").read_text())
    checks = {check["prior"]: check for check in record["held_out_test"]["checks"]}
    assert "predict:gallery" in checks
    assert checks["predict:gallery"]["overlap_ids"] == 0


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


def test_predict_feature_mismatch_leaves_overwrite_target_untouched(trained, tmp_path: Path) -> None:
    out = tmp_path / "predict"
    out.mkdir()
    previous = out / "previous.bin"
    previous.write_bytes(b"previous output\x00")
    args = predict_args(trained, out, "--overwrite")
    args[args.index("--feature-id") + 1] = "different"

    result = RUNNER.invoke(app, args)

    assert result.exit_code == 2, result.output
    assert "different feature space" in result.output
    assert list(out.iterdir()) == [previous]
    assert previous.read_bytes() == b"previous output\x00"


@pytest.mark.parametrize("operation", ["train", "predict", "retrieve", "knn", "calibrate"])
def test_invalid_selector_preserves_overwrite_target(trained, tmp_path, operation) -> None:
    fx = trained["fx"]
    bad = _write_csv(tmp_path / "bad.csv", ["image", "label"], [["", "alpha"]])
    out = tmp_path / "out"
    out.mkdir()
    previous = out / "previous.bin"
    previous.write_bytes(b"previous output\x00")
    options = {
        "train": ["--train-data", str(bad), "--val-data", str(fx["val"])],
        "predict": ["--head", str(trained["head"]), "--input-data", str(bad)],
        "retrieve": ["--gallery-data", str(fx["train"]), "--query-data", str(bad)],
        "knn": ["--gallery-data", str(fx["train"]), "--query-data", str(bad), "--k", "1"],
        "calibrate": ["--head", str(trained["head"]), "--known-data", str(bad),
                      "--score-method", "max-softmax", "--max-known-frr", "0.1"],
    }
    result = RUNNER.invoke(app, [
        "downstream", "classify", operation, *options[operation],
        "--embeddings", str(fx["train_features"]), "--feature-id", "fx",
        "--out-dir", str(out), "--overwrite",
    ])
    assert result.exit_code == 2, result.output
    assert "blank" in result.output
    assert list(out.iterdir()) == [previous]
    assert previous.read_bytes() == b"previous output\x00"


def test_checkpoint_train_reuses_prepared_encoder_and_logs_live_stages(trained, tmp_path, monkeypatch) -> None:
    from otuformer.downstream.classify import features

    load = features.load_checkpoint_bytes
    loads = 0

    def observe(data):
        nonlocal loads
        loads += 1
        return load(data)

    monkeypatch.setattr(features, "load_checkpoint_bytes", observe)
    fx = trained["fx"]
    out = tmp_path / "image-train"
    result = RUNNER.invoke(app, [
        "downstream", "classify", "train", "--checkpoint", str(fx["checkpoint"]),
        "--input-images-dir", str(fx["images"]), "--train-data", str(fx["train"]),
        "--val-data", str(fx["val"]), "--device", "cpu", "--num-workers", "0",
        "--max-epochs", "1", "--out-dir", str(out),
    ])
    assert result.exit_code == 0, result.output
    assert loads == 1
    log = (out / "logs/downstream-classify-train.log").read_text()
    assert "Device requested=cpu resolved=cpu; batch_size=32; num_workers=0" in log
    assert "Encoded 9 train images" in log and "Encoded 3 val images" in log
    assert f"[Saved] {out / 'head.pth'}" in log


def test_checkpoint_preflight_resolves_head_identity_without_encoding(trained, tmp_path, monkeypatch) -> None:
    from otuformer.downstream.classify import context

    def must_not_encode(*args, **kwargs):
        pytest.fail("an incompatible head must be rejected before encoding")

    monkeypatch.setattr(context, "extract_final_cls", must_not_encode)
    fx = trained["fx"]
    out = tmp_path / "out"
    out.mkdir()
    previous = out / "previous.bin"
    previous.write_bytes(b"previous output")
    result = RUNNER.invoke(app, [
        "downstream", "classify", "predict", "--head", str(trained["head"]),
        "--checkpoint", str(fx["checkpoint"]), "--input-images-dir", str(fx["images"]),
        "--input-data", str(fx["test"]), "--out-dir", str(out), "--overwrite",
    ])
    assert result.exit_code == 2, result.output
    assert "different feature space" in result.output
    assert list(out.iterdir()) == [previous]
    assert previous.read_bytes() == b"previous output"


def test_predict_requires_overwrite_for_nonempty_target(trained, tmp_path: Path) -> None:
    out = tmp_path / "predict"
    out.mkdir()
    previous = out / "previous.bin"
    previous.write_bytes(b"previous output")

    result = RUNNER.invoke(app, predict_args(trained, out))

    assert result.exit_code == 2, result.output
    assert "pass --overwrite" in result.output
    assert list(out.iterdir()) == [previous]
    assert previous.read_bytes() == b"previous output"


def test_predict_overwrite_protects_selector_reached_through_symlink(trained, tmp_path: Path) -> None:
    out = tmp_path / "predict"
    out.mkdir()
    previous = out / "input.csv"
    original = trained["fx"]["test"].read_bytes()
    previous.write_bytes(original)
    selector = tmp_path / "input-link.csv"
    selector.symlink_to(previous)
    args = predict_args(trained, out, "--overwrite")
    args[args.index("--input-data") + 1] = str(selector)

    result = RUNNER.invoke(app, args)

    assert result.exit_code == 2, result.output
    assert "holds the input" in result.output
    assert list(out.iterdir()) == [previous]
    assert selector.read_bytes() == original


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

    reordered = tmp_path / "reordered-gallery.csv"
    with fx["train"].open(newline="") as stream:
        rows = list(csv.reader(stream))
    _write_csv(reordered, rows[0], list(reversed(rows[1:])))
    before = {path.name: path.read_bytes() for path in out.iterdir() if path.is_file()}
    result = RUNNER.invoke(app, [
        "downstream", "classify", "evaluate",
        "--predictions", str(ranking_dir / "ranking.csv"),
        "--query-data", str(fx["test"]), "--gallery-data", str(reordered),
        "--out-dir", str(out), "--overwrite",
    ])
    assert result.exit_code == 2, result.output
    assert "byte-for-byte, including row order and formatting" in result.output
    assert {path.name: path.read_bytes() for path in out.iterdir() if path.is_file()} == before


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
    from otuformer.downstream.classify.commands import _metric_rows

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


def test_metric_report_order_keeps_unavailable_values_in_their_groups():
    from otuformer.downstream.classify.commands import _metric_rows

    rows = _metric_rows({
        "metrics": {"auroc_max_softmax": 0.9, "unknown_false_acceptance": 0.1,
                    "macro_f1": 0.8, "samples": 10, "weighted_precision": 0.7},
        "unavailable_metrics": {"mcc": "no variation", "known_samples": "no inventory"},
    })
    assert [row["metric"] for row in rows] == [
        "samples", "known_samples", "weighted_precision", "macro_f1", "mcc",
        "unknown_false_acceptance", "auroc_max_softmax",
    ]
    assert rows[1]["value"] == "" and rows[1]["unavailable_reason"] == "no inventory"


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
    assert names == [
        "classes", "samples", "known_samples", "out_of_vocabulary_samples",
        "top1_accuracy", "top5_accuracy", "known_top1_accuracy", "known_top5_accuracy",
        "balanced_accuracy", "macro_precision", "weighted_precision", "weighted_recall",
        "macro_f1", "weighted_f1", "mcc",
    ]
    assert len(names) == len(set(names))

    metrics = json.loads((out / "metrics.json").read_text())
    assert list(metrics) == [name for name in names if name in metrics]
    by_name = {row["metric"]: row for row in rows}
    for name, value in metrics.items():
        assert by_name[name]["value"] != "", name
        assert float(by_name[name]["value"]) == float(value)
        assert by_name[name]["unavailable_reason"] == ""
    assert "ranking" not in by_name
    assert "auroc" not in by_name
    record = json.loads((out / "run_provenance.json").read_text())
    assert any(item["path"] == "metrics.csv" for item in record["artifacts"])


def test_evaluate_exports_both_confusion_layouts(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "summary.json").write_text(json.dumps({"classes": ["beta", "alpha", "label"]}))
    policy = json.dumps({"method": "max-softmax", "policy": "numeric", "threshold": 0.5})
    predictions = _write_csv(inputs / "predictions.csv", ["sample_id", "candidate", "accepted", "method", "policy", "threshold_policy", "max_softmax"], [
        ["a1", "alpha", False, "max-softmax", "numeric", policy, 0.1],
        ["a2", "beta", True, "max-softmax", "numeric", policy, 0.9],
        ["u1", "alpha", False, "max-softmax", "numeric", policy, 0.1],
    ])
    truth = _write_csv(inputs / "truth.csv", ["id", "label"], [
        ["a1", "alpha"], ["a2", "alpha"], ["u1", "unknown"],
    ])
    out = tmp_path / "evaluate"
    result = RUNNER.invoke(app, ["downstream", "classify", "evaluate", "--predictions", str(predictions),
                                 "--truth-data", str(truth), "--out-dir", str(out)])
    assert result.exit_code == 0, result.output
    counts = list(csv.reader((out / "confusion_matrix.csv").read_text().splitlines()))
    normalized = list(csv.reader((out / "confusion_matrix_normalized.csv").read_text().splitlines()))
    assert counts == [["label", "beta", "alpha", "label"],
                      ["beta", "0", "0", "0"], ["alpha", "1", "1", "0"], ["label", "0", "0", "0"]]
    assert normalized == [counts[0], ["beta", "", "", ""], ["alpha", "0.5", "0.5", "0.0"], ["label", "", "", ""]]
    long_rows = list(csv.DictReader((out / "confusion.csv").read_text().splitlines()))
    assert [(r["true"], r["predicted"], r["count"]) for r in long_rows] == [
        (label, predicted, count) for label, *cells in counts[1:]
        for predicted, count in zip(counts[0][1:], cells, strict=True)
    ]
    by_name = {row["metric"]: row for row in _read_metrics_csv(out / "metrics.csv")}
    assert by_name["mcc"]["value"] == "" and by_name["mcc"]["unavailable_reason"]
    assert float(by_name["unknown_false_acceptance"]["value"]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["confusion"]["prediction"] == "candidate"
    assert summary["confusion"]["excluded_out_of_vocabulary_samples"] == 1
    assert (out / "confusion.pdf").read_bytes().startswith(b"%PDF-")
    record = json.loads((out / "run_provenance.json").read_text())
    pdf_record = next(item for item in record["artifacts"] if item["path"] == "confusion.pdf")
    from otuformer.downstream.classify.artifacts import sha256_file
    assert pdf_record["sha256"] == sha256_file(out / "confusion.pdf")


def test_confusion_pdf_preserves_large_class_axes_and_blank_rows(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from otuformer.downstream.classify.commands import _render_confusion_matrix

    classes = [f"class_{i:03d}" for i in range(51)]
    matrix = np.eye(len(classes))
    matrix[-1] = np.nan
    original = Figure.savefig
    rendered = []

    def save(figure, *args, **kwargs):
        axis = figure.axes[0]
        image = axis.images[0]
        np.testing.assert_allclose(image.get_array()[:-1], matrix[:-1])
        assert np.ma.getmaskarray(image.get_array())[-1].all()
        assert image.get_clim() == (0, 1)
        assert [tick.get_text() for tick in axis.get_xticklabels()] == classes
        assert [tick.get_text() for tick in axis.get_yticklabels()] == classes
        assert not axis.texts
        rendered.append(figure)
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    before = plt.get_fignums()
    path = tmp_path / "confusion.pdf"
    _render_confusion_matrix(path, classes, matrix)
    assert len(rendered) == 1
    assert path.read_bytes().startswith(b"%PDF-")
    assert plt.get_fignums() == before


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


def test_evaluate_overwrite_protects_directory_artifact_csv_symlink(
    trained, tmp_path: Path
) -> None:
    fx = trained["fx"]
    artifact = tmp_path / "artifact"
    RUNNER.invoke(app, predict_args(trained, artifact))
    predictions = artifact / "predictions.csv"
    out = tmp_path / "evaluate"
    out.mkdir()
    sentinel = out / "prior.bin"
    prior_bytes = predictions.read_bytes()
    sentinel.write_bytes(prior_bytes)
    linked = tmp_path / "linked-predictions"
    linked.mkdir()
    (linked / "predictions.csv").symlink_to(sentinel)

    result = RUNNER.invoke(app, [
        "downstream", "classify", "evaluate", "--predictions", str(linked),
        "--truth-data", str(fx["test"]), "--out-dir", str(out), "--overwrite",
    ])

    assert result.exit_code == 2, result.output
    assert "holds the input" in result.output
    assert sentinel.read_bytes() == prior_bytes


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
    with (predict_dir / "predictions.csv").open(newline="") as handle:
        assert csv.DictReader(handle).fieldnames == [
            "sample_id",
            "candidate",
            "final_label",
            "max_softmax",
            "top5",
            "candidate_encoding",
            "input_label",
        ]
    rows = list(csv.DictReader((predict_dir / "predictions.csv").open()))
    assert rows
    for row in rows:
        labels = json.loads(row["top5"])
        assert row["candidate_encoding"] == "json"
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

    from otuformer.downstream.classify.commands import _unknown_species_check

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


def test_partial_prior_evidence_cannot_verify_head_fit_roles(tmp_path):
    from otuformer.downstream.classify.commands import _held_out_check
    from otuformer.downstream.classify.data import Selection
    sel = Selection(tmp_path / "test.csv", "truth", ("test",), {}, "id", "", 1)
    report = _held_out_check([("truth", sel)], {"predict:gallery": {"ids": ["g"]}}, [])
    assert report["independence"] == "unverified"
    assert any("head:train" in reason for reason in report["unverified"])


def test_cross_run_group_namespaces_must_match():
    from otuformer.downstream.classify.context import overlap_report
    report = overlap_report(["test"], ["same"], {"ids": ["train"], "groups": ["same"], "group_column": "specimen"}, group_column="batch")
    assert not report["verified_by_group"]
    assert not report.get("overlap_groups")


def test_softmax_calibration_reports_species_and_resolution_warning(trained, tmp_path):
    fx = trained["fx"]
    with fx["test"].open() as handle:
        rows = list(csv.DictReader(handle))
    for index, row in enumerate(rows):
        row["label"] = "unknown_a" if index % 2 else "unknown_b"
    unknown = _write_csv(tmp_path / "unknown.csv", list(rows[0]), [list(row.values()) for row in rows])
    out = tmp_path / "calibration"
    result = RUNNER.invoke(app, ["downstream", "classify", "calibrate", "--head", str(trained["head"]),
        "--embeddings", str(fx["val_features"]), "--embeddings", str(fx["train_features"]),
        "--embeddings", str(fx["test_features"]), "--feature-id", "fx",
        "--known-data", str(fx["val"]), "--unknown-data", str(unknown),
        "--score-method", "max-softmax", "--max-unknown-far", "0.001", "--out-dir", str(out)])
    assert result.exit_code == 0, result.output
    report = json.loads((out / "calibration.json").read_text())["calibration"]
    species = report["unknown_species"]
    assert sum(row["total"] for row in species) == len(rows)
    assert sum(row["accepted"] for row in species) == report["counts"]["unknown_accepted"]
    assert report["species_equal_unknown_false_acceptance"] == pytest.approx(sum(row["accepted"]/row["total"] for row in species)/len(species))
    assert "empirical resolution" in result.output


def test_evaluate_rejects_invalid_operating_point_before_overwrite(trained, tmp_path):
    predicted = tmp_path / "predicted"
    result = RUNNER.invoke(app, predict_args(trained, predicted, "--reject-max-softmax-threshold", "0.5"))
    assert result.exit_code == 0, result.output
    path = predicted / "predictions.csv"
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["accepted"] = "nonsense"
    _write_csv(path, list(rows[0]), [list(row.values()) for row in rows])
    out = tmp_path / "evaluation"
    out.mkdir()
    (out / "keep.txt").write_bytes(b"unchanged")
    result = RUNNER.invoke(app, ["downstream", "classify", "evaluate", "--predictions", str(path),
        "--truth-data", str(trained["fx"]["test"]), "--out-dir", str(out), "--overwrite"])
    assert result.exit_code == 2
    assert (out / "keep.txt").read_bytes() == b"unchanged"
    assert not (out / "metrics.json").exists()
