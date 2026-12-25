"""Downstream epoch/selection reporting and curve contracts (Task 5)."""

from __future__ import annotations

import csv
import io
import sys
import types
from contextlib import redirect_stdout
from pathlib import Path

import pytest
import torch

from otuformer.cli.main import app
from otuformer.downstream.classify import commands as classify_commands
from otuformer.downstream.classify.head import EpochRecord, fit_linear_head
from otuformer.downstream.detect import runtime as detect_runtime
from otuformer.downstream.detect import training as detect_training
from tests.downstream.detect.cli_helpers import dataset, invoke, train_args
from otuformer.downstream.segment import head as segment_head
from otuformer.downstream.segment import runtime as segment_runtime
from tests.downstream.segment.support.segment_cli import _cache_and_truth
from tests.downstream.segment.support.segment_runtime import _train_request
from otuformer.training.epoch_reporting import EpochSummary, format_epoch_summary
from tests.downstream.test_classify_training_controls import (
    _checkpoint,
    _dataset,
    _train,
    _values,
)
from tests.downstream.detect.test_training import (
    RecordingMetrics,
    RecordingPersistence,
    make_rows,
    make_settings,
    make_source,
)
from otuformer.downstream.detect.records import CategoryMap, DetectionSelection
from typer.testing import CliRunner
from typer.main import get_command


CLASSIFY_HEADER = [
    "epoch", "mean_loss", "accuracy", "balanced_accuracy",
    "mean_class_recall_1_9", "mean_class_recall_10_19",
    "mean_class_recall_20_plus", "completed_steps", "last_lambda",
    "total_epochs", "selected_epoch", "monitor", "monitor_value",
    "best_value", "elapsed_seconds", "head_lr", "backbone_lr", "readout_lr",
]
SEGMENT_HEADER = [
    "epoch", "updates", "lr", "ce", "dice", "total", "foreground_miou",
    "foreground_mdice", "foreground_boundary_iou", "aug_foreground_rate",
    "aug_fallback_rate", "aug_crop_sides", "eligible_class_pixels",
    "total_epochs", "selected_epoch", "monitor", "monitor_value",
    "best_value", "elapsed_seconds", "backbone_lr",
]
DETECT_HEADER = [
    "epoch", "optimizer_update", "loss", "vfl", "l1", "giou",
    "proposal_loss", "one_to_one_loss", "one_to_many_loss",
    "auxiliary_loss", "denoising_loss", "val_ap", "val_ap50",
    "head_lr", "backbone_lr", "best_epoch", "elapsed_seconds",
    "total_epochs", "selected_epoch", "monitor", "monitor_value", "best_value",
]


@pytest.fixture(scope="module")
def classify_trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("classify-reporting")
    ckpt = _checkpoint(root)
    train_csv, val_csv, images = _dataset(root)
    values = _values(
        root,
        ckpt,
        train_csv,
        val_csv,
        images,
        name="run",
        max_epochs=2,
        trainable_blocks=1,
        lr_schedule="warmup-cosine",
        warmup_epochs=1.0,
    )
    output = io.StringIO()
    with redirect_stdout(output):
        _train(
            root,
            values,
            explicit=frozenset(
                {"lr_schedule", "warmup_epochs", "trainable_blocks"}
            ),
        )
    out = root / "run"
    return out, output.getvalue()


@pytest.fixture(scope="module")
def segment_trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("segment-reporting")
    cache, coco, train, val = _cache_and_truth(root)
    request = _train_request(
        root,
        cache,
        coco,
        train,
        val,
        max_epochs=2,
        save_every_epochs=1,
    )
    outcome = segment_runtime.run_train(request)
    assert outcome.status == "complete"
    return Path(request["out_dir"])


@pytest.fixture(scope="module")
def detect_trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("detect-reporting")
    data = dataset(root)
    fit = root / "fit"
    result = invoke(train_args(data, fit, extra=["--max-epochs", "2"]))
    assert result.exit_code == 0, result.output
    return fit


def _rows(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _capture_curve_labels(monkeypatch):
    labels: list[str] = []

    class Axis:
        def plot(self, *args, **kwargs):
            pass

        def axvline(self, value, **kwargs):
            labels.append(str(kwargs.get("label", "")))

        def set_title(self, *args, **kwargs):
            pass

        def set_xlabel(self, *args, **kwargs):
            pass

        def set_ylabel(self, *args, **kwargs):
            pass

        def grid(self, *args, **kwargs):
            pass

        def legend(self, *args, **kwargs):
            pass

    class Figure:
        def tight_layout(self):
            pass

    class Pages:
        def __init__(self, path):
            self.path = Path(path)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def savefig(self, figure, **kwargs):
            self.path.write_bytes(b"%PDF-1.4\n")

    def subplots(*args, **kwargs):
        return Figure(), (Axis(), Axis(), Axis())

    pyplot = types.ModuleType("matplotlib.pyplot")
    pyplot.subplots = subplots
    pyplot.close = lambda figure: None
    matplotlib = types.ModuleType("matplotlib")
    matplotlib.use = lambda backend: None
    backend_pdf = types.ModuleType("matplotlib.backends.backend_pdf")
    backend_pdf.PdfPages = Pages
    backends = types.ModuleType("matplotlib.backends")
    monkeypatch.setitem(sys.modules, "matplotlib", matplotlib)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", pyplot)
    monkeypatch.setitem(sys.modules, "matplotlib.backends", backends)
    monkeypatch.setitem(sys.modules, "matplotlib.backends.backend_pdf", backend_pdf)
    return labels


def test_downstream_epoch_monitor_and_group_rates(
    classify_trained, segment_trained, detect_trained, tmp_path
):
    classify_out, classify_log = classify_trained
    header, rows = _rows(classify_out / "logs/epoch_metrics.classify.csv")
    assert header == CLASSIFY_HEADER
    assert len(rows) == 2
    assert [int(row["total_epochs"]) for row in rows] == [2, 2]
    assert [row["monitor"] for row in rows] == ["accuracy", "accuracy"]
    best_epoch = 1
    best_value = -1.0
    for expected_epoch, row in enumerate(rows, 1):
        score = float(row["accuracy"])
        if score > best_value:
            best_value = score
            best_epoch = expected_epoch
        assert int(row["selected_epoch"]) == best_epoch
        assert float(row["best_value"]) == pytest.approx(best_value)
    for row in rows:
        assert 0.0 <= float(row["monitor_value"]) <= 1.0
        assert int(row["completed_steps"]) > 0
        assert float(row["elapsed_seconds"]) >= 0
        assert float(row["head_lr"]) > 0
        assert float(row["backbone_lr"]) > 0
        assert row["readout_lr"] == ""
    training = __import__("json").loads((classify_out / "training.json").read_text())
    assert int(rows[-1]["selected_epoch"]) == training["selected_epoch"]
    assert float(rows[-1]["best_value"]) == pytest.approx(training["best_score"])
    assert "[Info] Classify train: started" in classify_log
    assert "monitor=accuracy direction=max selection=monitor" in classify_log
    assert classify_log.count("[Info] Classify train: epoch_complete") == 2
    assert "head_lr=" in classify_log and "backbone_lr=" in classify_log
    assert "readout_lr=" not in classify_log
    assert classify_log.count("[Info] Classify train: selected_best") == 1
    assert "[Info] Classify train: finished status=completed" in classify_log
    assert f"best_epoch={training['selected_epoch']}" in classify_log

    segment_out = segment_trained
    header, rows = _rows(segment_out / "logs/epoch_metrics.segment.csv")
    assert header == SEGMENT_HEADER
    assert len(rows) == 2
    assert all(row["monitor"] == "miou" for row in rows)
    best_epoch = 1
    best_value = -1.0
    for expected_epoch, row in enumerate(rows, 1):
        score = float(row["foreground_miou"])
        if score > best_value:
            best_value = score
            best_epoch = expected_epoch
        assert int(row["selected_epoch"]) == best_epoch
        assert float(row["best_value"]) == pytest.approx(best_value)
    for row in rows:
        assert float(row["monitor_value"]) == pytest.approx(float(row["foreground_miou"]))
        assert int(row["updates"]) > 0
        assert float(row["lr"]) > 0
        assert float(row["elapsed_seconds"]) >= 0
        assert row["backbone_lr"] == ""
    head = torch.load(segment_out / "head.pth", weights_only=False)
    assert int(rows[-1]["selected_epoch"]) == head["selected_epoch"]
    assert float(rows[-1]["best_value"]) == pytest.approx(head["score"])
    segment_log = (segment_out / "logs/downstream-segment-train.log").read_text()
    assert "[Info] Segment train: started" in segment_log
    assert "monitor=miou direction=max selection=monitor" in segment_log
    assert segment_log.count("[Info] Segment train: epoch_complete") == 2
    assert "head_lr=" in segment_log and "foreground_miou=" in segment_log
    assert segment_log.count("[Info] Segment train: selected_best") == 1
    assert "[Info] Segment train: finished status=completed" in segment_log
    assert f"best_epoch={head['selected_epoch']}" in segment_log

    detect_out = detect_trained
    header, rows = _rows(detect_out / "logs/epoch_metrics.detect.csv")
    assert header == DETECT_HEADER
    assert len(rows) == 2
    assert all(row["monitor"] == "ap" for row in rows)
    assert [row["best_epoch"] for row in rows] == [row["selected_epoch"] for row in rows]
    best_value = -1.0
    for row in rows:
        score = float(row["val_ap"])
        if score > best_value:
            best_value = score
        assert float(row["monitor_value"]) == pytest.approx(score)
        assert float(row["best_value"]) == pytest.approx(best_value)
        assert int(row["optimizer_update"]) > 0
        assert float(row["head_lr"]) > 0
        assert row["backbone_lr"] == ""
    head = torch.load(detect_out / "head.pth", weights_only=False)
    assert int(rows[-1]["selected_epoch"]) == head["selection"]["epoch"]
    assert float(rows[-1]["best_value"]) == pytest.approx(
        head["selection"]["metric_value"]
    )
    detect_log = (detect_out / "logs/downstream-detect-train.log").read_text()
    assert "[Info] Detect train: started" in detect_log
    assert "monitor=ap direction=max selection=monitor" in detect_log
    assert detect_log.count("[Info] Detect train: epoch_complete") == 2
    assert "val_ap=" in detect_log and "head_lr=" in detect_log
    assert detect_log.count("[Info] Detect train: selected_best") >= 1
    assert "[Info] Detect train: finished status=completed" in detect_log
    assert f"best_epoch={head['selection']['epoch']}" in detect_log


def test_skipped_failed_and_zero_update_epoch_reports(tmp_path, monkeypatch):
    features = [[1.0, 0.0], [1.1, 0.0], [0.0, 1.0], [0.0, 1.1]]
    labels = ["alpha", "alpha", "beta", "beta"]
    records: list[EpochRecord] = []
    import otuformer.downstream.classify.head as classify_head

    original = classify_head._balanced_accuracy
    calls = {"count": 0}

    def fail_second(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("validation failed after optimizer updates")
        return original(*args, **kwargs)

    monkeypatch.setattr(classify_head, "_balanced_accuracy", fail_second)
    with pytest.raises(RuntimeError, match="validation failed"):
        fit_linear_head(
            features, labels, features, labels,
            {"max_epochs": 3, "seed": 0}, on_epoch=records.append,
        )
    assert len(records) == 1
    assert records[0].epoch == 1 and records[0].total_epochs == 3

    zero = EpochSummary(
        "Detect", 2, 5, 3, None,
        {"vfl": None, "l1": None, "giou": None},
        {"val_ap": 0.2, "val_ap50": 0.3},
        "ap", 0.2, 1, 0.4, {"head": None, "backbone": None}, 0.1,
    )
    rendered = format_epoch_summary(zero)
    assert "loss=n/a vfl=n/a l1=n/a giou=n/a" in rendered
    assert "monitor=ap monitor_value=0.2 best_epoch=1 best_value=0.4" in rendered
    assert "head_lr=n/a backbone_lr=n/a" in rendered

    rows = make_rows()
    categories = CategoryMap(("Head", "Pronotum"), (7, 9))
    train = DetectionSelection(tuple(rows), categories, {"fold": "train"})
    val = DetectionSelection((rows[0],), categories, {"fold": "val"})
    source = make_source(rows)
    persistence = RecordingPersistence()
    monkeypatch.setattr(
        detect_training,
        "detection_losses",
        lambda *args, **kwargs: {"loss": torch.tensor(float("nan"))},
    )
    with pytest.raises(ValueError, match="non-finite detection loss"):
        detect_training.fit_detection(
            train, val, source,
            settings=make_settings(source, max_epochs=1),
            out_dir=tmp_path / "detect-never",
            persistence=persistence,
            metrics=RecordingMetrics(),
        )
    assert persistence.saved == [] and persistence.published == []
    assert not (tmp_path / "detect-never").exists()


def test_not_evaluated_is_not_last_value():
    record = EpochSummary(
        "Classify", 3, 5, 5, 0.5, {},
        {}, "accuracy", None, 2, 0.75, {"head": 0.001}, 0.2,
    )
    rendered = format_epoch_summary(record)
    assert "monitor=accuracy monitor_value=n/a best_epoch=2 best_value=0.75" in rendered
    assert "monitor_value=0.75" not in rendered


def test_selected_marker_matches_published_head(
    classify_trained, segment_trained, detect_trained, monkeypatch, tmp_path
):
    labels = _capture_curve_labels(monkeypatch)
    classify_out, _ = classify_trained
    _, classify_rows = _rows(classify_out / "logs/epoch_metrics.classify.csv")
    training = __import__("json").loads((classify_out / "training.json").read_text())
    result = types.SimpleNamespace(
        selected_epoch=training["selected_epoch"],
        effective={"monitor": training["monitor"], "best_score": training["best_score"]},
    )
    labels.clear()
    assert classify_commands._render_training_curves(
        tmp_path / "classify.pdf", result, classify_rows
    )
    expected = (
        f"selected epoch {training['selected_epoch']} "
        f"monitor={training['monitor']} value={float(training['best_score']):.6g}"
    )
    assert expected in labels

    _, segment_rows = _rows(segment_trained / "logs/epoch_metrics.segment.csv")
    segment_head_meta = torch.load(segment_trained / "head.pth", weights_only=False)
    labels.clear()
    assert segment_head._render_training_curves(
        tmp_path / "segment.pdf",
        segment_rows,
        segment_head_meta["selected_epoch"],
        monitor="miou",
        monitor_value=segment_head_meta["score"],
    )
    assert (
        f"selected epoch {segment_head_meta['selected_epoch']} monitor=miou "
        f"value={float(segment_head_meta['score']):.6g}"
    ) in labels

    _, detect_rows = _rows(detect_trained / "logs/epoch_metrics.detect.csv")
    detect_head_meta = torch.load(detect_trained / "head.pth", weights_only=False)
    labels.clear()
    detect_runtime._training_curves(tmp_path / "detect.pdf", detect_rows)
    assert (
        f"selected epoch {detect_head_meta['selection']['epoch']} monitor=ap "
        f"value={float(detect_head_meta['selection']['metric_value']):.6g}"
    ) in labels


def test_publish_failure_never_claims_selected_saved(tmp_path, monkeypatch, capsys):
    from otuformer.downstream.classify import commands

    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    values = _values(
        tmp_path, ckpt, train_csv, val_csv, images, name="failed-publish",
        max_epochs=1, trainable_blocks=1,
        lr_schedule="warmup-cosine", warmup_epochs=1.0,
    )
    original = commands._publish_deployment

    def fail_publish(*args, **kwargs):
        raise RuntimeError("selected head publication failed")

    monkeypatch.setattr(commands, "_publish_deployment", fail_publish)
    with pytest.raises(RuntimeError, match="selected head publication failed"):
        _train(
            tmp_path, values,
            explicit=frozenset({"lr_schedule", "warmup_epochs", "trainable_blocks"}),
        )
    captured = capsys.readouterr().out
    assert "selected_best" not in captured
    assert "finished status=completed" not in captured
    assert not (tmp_path / "failed-publish" / "head.pth").exists()

    monkeypatch.setattr(commands, "_publish_deployment", original)
    def fail_report(*args, **kwargs):
        raise RuntimeError("report finalization failed")

    monkeypatch.setattr(commands, "build_downstream_record", fail_report)
    values = _values(
        tmp_path, ckpt, train_csv, val_csv, images, name="failed-report",
        max_epochs=1, trainable_blocks=1,
        lr_schedule="warmup-cosine", warmup_epochs=1.0,
    )
    with pytest.raises(RuntimeError, match="report finalization failed"):
        _train(
            tmp_path, values,
            explicit=frozenset({"lr_schedule", "warmup_epochs", "trainable_blocks"}),
        )
    captured = capsys.readouterr().out
    assert (tmp_path / "failed-report" / "head.pth").is_file()
    assert "selected_best" in captured
    assert "finished status=completed" not in captured
