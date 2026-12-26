from __future__ import annotations

import csv

import pandas as pd
import pytest
import torch

from otuformer.training.epoch_reporting import EpochLossAccumulator, EpochSummary
from otuformer.training import reporting
from otuformer.training.reporting import (
    EnhancedMetricsLogger,
    InstantMetricsLogger,
    _ENHANCED_LEGACY_FIELDS,
    _LEGACY_TASK3_PRETRAIN_FIELDS,
    _training_epoch_figure,
)


def test_pretrain_epoch_mean_is_not_sampled_mean():
    accumulator = EpochLossAccumulator()
    for value in (torch.tensor(1.0), torch.tensor(3.0), torch.tensor(8.0)):
        accumulator.add(value)
    assert accumulator.updates == 3
    assert accumulator.mean() == 4.0


def test_finetune_skipped_batches_and_compact_mean(tmp_path):
    logger = EnhancedMetricsLogger(
        tmp_path / "metrics.finetune.csv",
        mode="finetune",
        lr_group_names=("backbone_lr", "projector_lr", "readout_lr"),
    )
    logger.log(
        epoch=1,
        split="train",
        metrics={
            "NMI": 0.2,
            "total_epochs": 2,
            "optimizer_update": 3,
            "train_loss": 4.0,
            "loss_main": 3.0,
            "loss_compact": 1.0,
            "backbone_lr": 0.001,
            "projector_lr": 0.0001,
        },
    )
    rows = list(csv.DictReader((tmp_path / "metrics.finetune.csv").open()))
    assert rows[0]["split"] == "train"
    assert rows[0]["NMI"] == "0.2"
    assert float(rows[0]["loss_main"]) + float(rows[0]["loss_compact"]) == float(rows[0]["train_loss"])
    assert rows[0]["optimizer_update"] == "3"
    # Finite combined rows have no NaN text and unavailable LR groups stay blank.
    assert rows[0]["readout_lr"] == ""
    logger.log(epoch=2, split="train", metrics={"NMI": 0.3})
    eval_row = list(csv.DictReader((tmp_path / "metrics.finetune.csv").open()))[1]
    assert eval_row["NMI"] == "0.3"
    assert eval_row["train_loss"] == ""


def test_ssl_final_latest_and_sparse_validation(tmp_path):
    logger = EnhancedMetricsLogger(
        tmp_path / "metrics.pretrain.csv",
        mode="pretrain",
        lr_group_names=("decay_lr", "no_decay_lr"),
    )
    assert "elapsed_seconds" in logger.fieldnames
    logger.log(
        epoch=1,
        split="training_epoch",
        metrics={
            "total_epochs": 3,
            "optimizer_update": 2,
            "train_loss": 2.0,
            "decay_lr": 0.1,
        },
    )
    logger.log(
        epoch=3,
        split="training_epoch",
        metrics={
            "total_epochs": 3,
            "optimizer_update": 6,
            "train_loss": 1.0,
            "decay_lr": 0.05,
        },
    )
    logger.log(epoch=3, split="train", metrics={"NMI": 0.5})
    df = pd.read_csv(tmp_path / "metrics.pretrain.csv")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = _training_epoch_figure(df, plt, "pretrain")
    assert fig is not None
    loss_ax, lr_ax = fig.axes[:2]
    assert list(loss_ax.lines[0].get_xdata()) == [1.0, 3.0]
    assert list(loss_ax.lines[0].get_ydata()) == [2.0, 1.0]
    assert list(loss_ax.lines[1].get_xdata()) == [3.0, 3.0]
    assert list(lr_ax.lines[0].get_ydata()) == [0.1, 0.05]
    assert any("Final/latest" in line.get_label() for line in loss_ax.lines)
    assert not any("best" in line.get_label().lower() for line in loss_ax.lines)
    plt.close(fig)
    summary = EpochSummary(
        "Pretrain", 3, 3, 6, 1.0, {}, {}, None, None, None, None, {"lr": 0.05}, 1.0
    )
    from otuformer.training.epoch_reporting import format_epoch_summary

    rendered = format_epoch_summary(summary)
    assert "monitor" not in rendered
    assert " lr=0.05 " in rendered


def test_legacy_metric_header_extension_preserves_history(tmp_path):
    path = tmp_path / "metrics.pretrain.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(_ENHANCED_LEGACY_FIELDS)
        writer.writerow(["1", "train", "0.1"] + ["0.2"] * (len(_ENHANCED_LEGACY_FIELDS) - 3))
    logger = EnhancedMetricsLogger(path, mode="pretrain")
    rows = list(csv.reader(path.read_text().splitlines()))
    assert rows[0] == logger.fieldnames
    old_index = {name: i for i, name in enumerate(_ENHANCED_LEGACY_FIELDS)}
    new_index = {name: i for i, name in enumerate(logger.fieldnames)}
    assert rows[1][new_index["NMI"]] == "0.1"
    assert rows[1][new_index["Linear_Probing_Balanced_Acc"]] == "0.2"
    assert rows[1][new_index["train_loss"]] == ""
    assert rows[1][new_index["elapsed_seconds"]] == ""
    assert "lr" in new_index
    assert "monitor" not in new_index
    assert "monitor_value" not in new_index


def test_combined_epoch_and_embedding_row(tmp_path):
    logger = EnhancedMetricsLogger(tmp_path / "metrics.pretrain.csv", mode="pretrain")
    logger.log(
        epoch=2,
        split="train",
        metrics={"train_loss": 1.5, "NMI": 0.9, "lr": 0.001},
    )
    rows = list(csv.DictReader((tmp_path / "metrics.pretrain.csv").open()))
    assert len(rows) == 1
    assert rows[0]["train_loss"] == "1.5"
    assert rows[0]["NMI"] == "0.9"
    assert rows[0]["lr"] == "0.001"
    assert rows[0]["split"] == "train"


def test_combined_eval_row_supplies_epoch_history(tmp_path):
    logger = EnhancedMetricsLogger(
        tmp_path / "metrics.pretrain.csv",
        mode="pretrain",
        lr_group_names=("decay_lr", "no_decay_lr"),
    )
    logger.log(
        epoch=1,
        split="train",
        metrics={"NMI": 0.5, "train_loss": 2.0, "decay_lr": 0.1},
    )
    logger.log(epoch=2, split="train", metrics={"NMI": 0.6})
    logger.log(
        epoch=3,
        split="train",
        metrics={"NMI": 0.7, "train_loss": 1.0, "decay_lr": 0.05},
    )
    df = pd.read_csv(tmp_path / "metrics.pretrain.csv")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = _training_epoch_figure(df, plt, "pretrain")
    assert fig is not None
    loss_ax, lr_ax = fig.axes[:2]
    assert list(loss_ax.lines[0].get_xdata()) == [1.0, 3.0]
    assert list(loss_ax.lines[0].get_ydata()) == [2.0, 1.0]
    assert list(lr_ax.lines[0].get_ydata()) == [0.1, 0.05]
    plt.close(fig)


def test_resumed_plot_merges_prior_combined_csv_history(tmp_path, monkeypatch):
    metrics_path = tmp_path / "metrics.pretrain.csv"
    epoch_logger = EnhancedMetricsLogger(metrics_path, mode="pretrain")
    epoch_logger.log(1, "train", {"train_loss": 2.0, "lr": 0.1})
    epoch_logger.log(2, "train", {"train_loss": 1.5, "lr": 0.08})
    instant_path = tmp_path / "instant_metrics.pretrain.csv"
    instant = InstantMetricsLogger(instant_path, mode="pretrain")
    instant.log(iteration=1, loss=2.0)
    instant.log(iteration=2, loss=1.5)

    captured = []
    original = reporting._training_epoch_figure

    def capture(frame, plt, mode):
        captured.append(frame.copy())
        return original(frame, plt, mode)

    monkeypatch.setattr(reporting, "_training_epoch_figure", capture)
    InstantMetricsLogger(instant_path, mode="pretrain").plot(
        tmp_path,
        metrics_path,
        epoch_rows=[
            {"epoch": 1, "split": "training_epoch", "train_loss": 2.0, "lr": 0.1},
            {"epoch": 2, "split": "training_epoch", "train_loss": 1.5, "lr": 0.08},
        ],
    )
    assert captured[-1]["epoch"].tolist() == [1, 2]

    epoch_logger.log(3, "train", {"train_loss": 1.0, "lr": 0.05})
    instant3 = InstantMetricsLogger(instant_path, mode="pretrain")
    instant3.log(iteration=3, loss=1.0)
    InstantMetricsLogger(instant_path, mode="pretrain").plot(
        tmp_path,
        metrics_path,
        epoch_rows=[
            {"epoch": 3, "split": "training_epoch", "train_loss": 1.0, "lr": 0.05}
        ],
    )
    resumed = captured[-1]
    assert resumed["epoch"].tolist() == [1, 2, 3]
    assert resumed["train_loss"].tolist() == [2.0, 1.5, 1.0]
    assert resumed["lr"].tolist() == [0.1, 0.08, 0.05]


@pytest.mark.parametrize("mode", ["pretrain", "finetune"])
def test_epoch_only_plot_filters_future_history_without_rewriting(tmp_path, monkeypatch, mode):
    metrics = EnhancedMetricsLogger(tmp_path / "metrics.csv", mode=mode)
    for epoch in range(1, 6):
        metrics.log(epoch, "train", {"train_loss": 6 - epoch, "lr": 0.1})
    before = metrics.path.read_bytes()
    instant = InstantMetricsLogger(tmp_path / "instant.csv", mode=mode)
    captured = []
    original = reporting._training_epoch_figure

    def capture(frame, plt, selected_mode):
        captured.append(frame.copy())
        return original(frame, plt, selected_mode)

    monkeypatch.setattr(reporting, "_training_epoch_figure", capture)
    instant.plot(tmp_path, metrics.path, resume_epoch=2, epoch_rows=[
        {"epoch": epoch, "train_loss": 0.5, "lr": 0.01} for epoch in (3, 4)
    ])
    assert captured[-1]["epoch"].tolist() == [3, 4]
    assert metrics.path.read_bytes() == before
    assert (tmp_path / f"training_curves_{mode}.pdf").exists()


def test_resume_plot_keeps_current_embedding_evaluations(tmp_path, monkeypatch):
    import matplotlib.axes

    metrics = EnhancedMetricsLogger(tmp_path / "metrics.csv", mode="pretrain")
    for epoch in (1, 2, 3, 4):
        metrics.log(epoch, "train", {"Recall@1": epoch / 10})
    instant = InstantMetricsLogger(tmp_path / "instant.csv")
    plotted = []
    original = matplotlib.axes.Axes.plot

    def capture(axis, x, y, *args, **kwargs):
        if kwargs.get("label") == "Recall@1":
            plotted.append((list(x), list(y)))
        return original(axis, x, y, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", capture)
    instant.plot(tmp_path, metrics.path, resume_epoch=2, evaluation_history_rows=2,
                 epoch_rows=[{"epoch": 3, "train_loss": 1.0, "lr": 0.1},
                             {"epoch": 4, "train_loss": 0.5, "lr": 0.05}])
    assert plotted == [([3, 4], [0.3, 0.4])]


def test_resume_plot_drops_abandoned_and_future_instant_rows(tmp_path, monkeypatch):
    import matplotlib.axes

    path = tmp_path / "instant.csv"
    instant = InstantMetricsLogger(path)
    for epoch, iteration in zip((0, 1, 2, 3, 4), (1, 2, 3, 4, 5)):
        instant.log(epoch=epoch, iteration=iteration, loss=iteration)
    # Resume from the checkpoint after epoch 2; the same file also has rows
    # appended by the new run for 0-based epochs 2 and 3.
    for epoch, iteration in ((2, 6), (3, 7)):
        instant.log(epoch=epoch, iteration=iteration, loss=iteration)
    plotted = []
    original = matplotlib.axes.Axes.plot

    def capture(axis, x, y, *args, **kwargs):
        if kwargs.get("label") == "Total loss":
            plotted.append((list(x), list(y)))
        return original(axis, x, y, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", capture)
    instant.plot(tmp_path, resume_epoch=2, instant_history_rows=5,
                 epoch_rows=[{"epoch": 3, "train_loss": 1.0, "lr": 0.1},
                             {"epoch": 4, "train_loss": 0.5, "lr": 0.05}])
    assert plotted == [([6, 7], [6, 7])]


@pytest.mark.parametrize("mode", ["pretrain", "finetune"])
def test_epoch_only_report_keeps_evaluation_and_epoch_pages(tmp_path, monkeypatch, mode):
    import matplotlib.backends.backend_pdf

    metrics = EnhancedMetricsLogger(tmp_path / "metrics.csv", mode=mode)
    metrics.log(1, "train", {"Recall@1": 0.4, "train_loss": 2.0, "lr": 0.1})
    instant = InstantMetricsLogger(tmp_path / "instant.csv", mode=mode)
    saved = []
    original = matplotlib.backends.backend_pdf.PdfPages.savefig

    def capture(self, figure, *args, **kwargs):
        saved.append([
            label for axis in figure.axes
            for line in axis.get_lines()
            if (label := line.get_label()) and not label.startswith("_")
        ])
        return original(self, figure, *args, **kwargs)

    monkeypatch.setattr(matplotlib.backends.backend_pdf.PdfPages, "savefig", capture)
    instant.plot(tmp_path, metrics.path,
                 epoch_rows=[{"epoch": 1, "train_loss": 2.0, "lr": 0.1}])
    assert any("Recall@1" in labels for labels in saved)
    assert any("Full-epoch training loss" in labels for labels in saved)
    assert len(saved) == 2


@pytest.mark.parametrize("mode", ["pretrain", "finetune"])
def test_resumed_training_publishes_current_evaluation_to_pdf(tmp_path, monkeypatch, mode):
    import matplotlib.backends.backend_pdf
    from otuformer.training import pretrain_loop, finetune_loop

    active_epoch = [0]
    saved = []
    real_save = matplotlib.backends.backend_pdf.PdfPages.savefig

    def capture(self, figure, *args, **kwargs):
        for axis in figure.axes:
            for line in axis.get_lines():
                if line.get_label() in {"Recall@1", "mAP"}:
                    saved.append((line.get_label(), list(line.get_xdata()), list(line.get_ydata())))
        return real_save(self, figure, *args, **kwargs)

    def evaluate(*args, **kwargs):
        active_epoch[0] += 1
        return {"Recall@1": active_epoch[0] / 10, "mAP": active_epoch[0] / 20}

    monkeypatch.setattr(matplotlib.backends.backend_pdf.PdfPages, "savefig", capture)
    loop = pretrain_loop if mode == "pretrain" else finetune_loop
    monkeypatch.setattr(loop, "_compute_and_log_all_metrics", evaluate)
    if mode == "pretrain":
        from tests.training.test_dino_resume import _images
        from tests.training.test_reproducible_resume import _pretrain_args
        _images(tmp_path / "run", rows=2)
        args = _pretrain_args(tmp_path, "run", max_epochs=2, device="cpu",
                              compute_embedding_metrics=True)
        loop.run_pretrain(args)
        args.resume = str(tmp_path / "run/out/SSL_latest.pth")
        args.max_epochs = 4
    else:
        from tests.training.test_finetune_lr_controls import _args, _dataset, _ssl_checkpoint
        ssl = _ssl_checkpoint(tmp_path)
        csv, images = _dataset(tmp_path, ["a", "a", "b", "b"])
        args = _args(tmp_path, "run", ssl, csv, images, finetune_epochs=2,
                     compute_embedding_metrics=False)
        loop.run_finetune(args)
        args.compute_embedding_metrics = True
        args.resume = str(tmp_path / "run/finetune_latest.pth")
        args.finetune_epochs = 4
    saved.clear()
    getattr(loop, "run_" + mode)(args)
    expected = ([3, 4], [0.3, 0.4]) if mode == "pretrain" else ([3, 4], [0.1, 0.2])
    assert ("Recall@1", *expected) in saved
    assert ("mAP", expected[0], [value / 2 for value in expected[1]]) in saved


@pytest.mark.parametrize("mode", ["pretrain", "finetune"])
def test_resume_older_checkpoint_excludes_abandoned_instant_pdf_data(tmp_path, monkeypatch, mode):
    import matplotlib.backends.backend_pdf
    from otuformer.training import pretrain_loop, finetune_loop

    if mode == "pretrain":
        from tests.training.test_dino_resume import _images
        from tests.training.test_reproducible_resume import _pretrain_args
        _images(tmp_path / "run", rows=2)
        args = _pretrain_args(tmp_path, "run", max_epochs=2, device="cpu",
                              compute_embedding_metrics=False, log_every_n_steps=1,
                              keep_last_checkpoints=0)
        loop = pretrain_loop.run_pretrain
        loop(args)
        args.resume = str(tmp_path / "run/out/SSL_epoch_0002.pth")
        args.max_epochs = 5
        loop(args)
        args.max_epochs = 4
        expected_iterations = [2, 3]
    else:
        from tests.training.test_finetune_lr_controls import _args, _dataset, _ssl_checkpoint
        ssl = _ssl_checkpoint(tmp_path)
        csv, images = _dataset(tmp_path, ["a", "a", "b", "b"])
        args = _args(tmp_path, "run", ssl, csv, images, finetune_epochs=5,
                     log_every_n_steps=1)
        loop = finetune_loop.run_finetune
        loop(args)
        args.resume = str(tmp_path / "run/finetune_epoch_0002.pth")
        args.finetune_epochs = 4
        expected_iterations = list(range(4, 8))
    saved = []
    real_save = matplotlib.backends.backend_pdf.PdfPages.savefig

    def capture(self, figure, *a, **kw):
        for axis in figure.axes:
            for line in axis.get_lines():
                if line.get_label() == "Total loss":
                    saved.append(list(line.get_xdata()))
        return real_save(self, figure, *a, **kw)

    monkeypatch.setattr(matplotlib.backends.backend_pdf.PdfPages, "savefig", capture)
    loop(args)
    assert saved == [expected_iterations]


@pytest.mark.parametrize("mode", ["pretrain", "finetune"])
def test_repeated_resume_does_not_reintroduce_abandoned_pdf_history(tmp_path, monkeypatch, mode):
    import matplotlib.backends.backend_pdf
    from otuformer.training import pretrain_loop, finetune_loop

    branch = ["A"]
    eval_epoch = [0]
    saved = []
    real_save = matplotlib.backends.backend_pdf.PdfPages.savefig

    def evaluate(*a, **kw):
        eval_epoch[0] += 1
        # Branch B intentionally has no evaluation at epoch 3.
        if branch[0] == "B" and eval_epoch[0] == 1:
            return None
        return {"Recall@1": (0.1 if branch[0] == "A" else 0.6) + eval_epoch[0] / 100}

    def capture(self, figure, *a, **kw):
        for axis in figure.axes:
            for line in axis.get_lines():
                if line.get_label() in {"Recall@1", "Total loss", "Full-epoch training loss"}:
                    saved.append((line.get_label(), list(line.get_xdata()), list(line.get_ydata())))
        return real_save(self, figure, *a, **kw)

    loop = pretrain_loop if mode == "pretrain" else finetune_loop
    monkeypatch.setattr(loop, "_compute_and_log_all_metrics", evaluate)
    if mode == "pretrain":
        from tests.training.test_dino_resume import _images
        from tests.training.test_reproducible_resume import _pretrain_args
        _images(tmp_path / "run", rows=2)
        args = _pretrain_args(tmp_path, "run", max_epochs=2, device="cpu",
                              compute_embedding_metrics=True, keep_last_checkpoints=0)
        run = loop.run_pretrain
        out = tmp_path / "run/out"
        run(args)
        args.resume = str(out / "SSL_epoch_0002.pth")
        args.max_epochs = 5
        run(args)
        args.max_epochs = 4
    else:
        from tests.training.test_finetune_lr_controls import _args, _dataset, _ssl_checkpoint
        ssl = _ssl_checkpoint(tmp_path)
        csv, images = _dataset(tmp_path, ["a", "a", "b", "b"])
        args = _args(tmp_path, "run", ssl, csv, images, finetune_epochs=5,
                     compute_embedding_metrics=True, log_every_n_steps=1)
        run = loop.run_finetune
        out = tmp_path / "run"
        run(args)
        args.resume = str(out / "finetune_epoch_0002.pth")
        args.finetune_epochs = 4
    branch[0] = "B"
    eval_epoch[0] = 0
    run(args)
    args.resume = str(out / ("SSL_latest.pth" if mode == "pretrain" else "finetune_latest.pth"))
    if mode == "pretrain":
        args.max_epochs = 6
    else:
        args.finetune_epochs = 6
    before = (out / f"logs/metrics.{mode}.csv").read_bytes()
    monkeypatch.setattr(matplotlib.backends.backend_pdf.PdfPages, "savefig", capture)
    run(args)
    assert (out / f"logs/metrics.{mode}.csv").read_bytes().startswith(before)
    recall = [item for item in saved if item[0] == "Recall@1"]
    assert recall == [("Recall@1", [5, 6], [0.63, 0.64])]
    epoch_loss = [item for item in saved if item[0] == "Full-epoch training loss"]
    assert epoch_loss and epoch_loss[0][1] == [5, 6]
    instant = [item for item in saved if item[0] == "Total loss"]
    assert instant and all(x >= (4 if mode == "pretrain" else 8) for x in instant[0][1])


@pytest.mark.parametrize("mode", ["pretrain", "finetune"])
def test_rollback_retention_protects_current_and_preserves_future_checkpoints(tmp_path, mode):
    from otuformer.training import pretrain_loop, finetune_loop

    if mode == "pretrain":
        from tests.training.test_dino_resume import _images
        from tests.training.test_reproducible_resume import _pretrain_args
        _images(tmp_path / "run", rows=2)
        args = _pretrain_args(tmp_path, "run", max_epochs=2, device="cpu", keep_last_checkpoints=0)
        run = pretrain_loop.run_pretrain
        out, prefix = tmp_path / "run/out", "SSL"
        run(args)
        args.resume = str(out / "SSL_epoch_0002.pth")
        args.max_epochs = 5
        run(args)
        args.max_epochs = 3
    else:
        from tests.training.test_finetune_lr_controls import _args, _dataset, _ssl_checkpoint
        ssl = _ssl_checkpoint(tmp_path)
        csv, images = _dataset(tmp_path, ["a", "a", "b", "b"])
        args = _args(tmp_path, "run", ssl, csv, images, finetune_epochs=5)
        run = finetune_loop.run_finetune
        out, prefix = tmp_path / "run", "finetune"
        run(args)
        args.resume = str(out / "finetune_epoch_0002.pth")
        args.finetune_epochs = 3
    future = {p.name: p.read_bytes() for p in out.glob(f"{prefix}_epoch_000[45].pth")}
    args.keep_last_checkpoints = 1
    run(args)
    assert (out / f"{prefix}_epoch_0003.pth").is_file()
    assert future == {name: (out / name).read_bytes() for name in future}
    assert not (out / f"{prefix}_epoch_0002.pth").exists()


def _write_legacy_task3_metrics(path, values):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(_LEGACY_TASK3_PRETRAIN_FIELDS)
        row = {name: "" for name in _LEGACY_TASK3_PRETRAIN_FIELDS}
        row.update({"epoch": "1", "split": "training_epoch", **values})
        writer.writerow([row[name] for name in _LEGACY_TASK3_PRETRAIN_FIELDS])


def test_legacy_populated_surplus_lr_is_rejected_without_mutation(tmp_path):
    path = tmp_path / "metrics.pretrain.csv"
    _write_legacy_task3_metrics(path, {"lr_group_0": "0.001", "lr_group_1": "0.002"})
    before = path.read_bytes()
    with pytest.raises(ValueError, match="cannot be mapped losslessly"):
        EnhancedMetricsLogger(path, mode="pretrain", lr_group_names=("lr",))
    assert path.read_bytes() == before


def test_legacy_blank_surplus_lr_migrates_losslessly(tmp_path):
    path = tmp_path / "metrics.pretrain.csv"
    _write_legacy_task3_metrics(path, {"lr_group_0": "0.001", "lr_group_1": ""})
    logger = EnhancedMetricsLogger(path, mode="pretrain", lr_group_names=("lr",))
    assert logger.lr_group_names == ("lr",)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert rows[0]["lr"] == "0.001"
    assert "lr_group_0" not in rows[0]


def test_legacy_two_group_lr_mapping_preserves_both_values(tmp_path):
    path = tmp_path / "metrics.pretrain.csv"
    _write_legacy_task3_metrics(path, {"lr_group_0": "0.1", "lr_group_1": "0.05"})
    EnhancedMetricsLogger(
        path, mode="pretrain", lr_group_names=("decay_lr", "no_decay_lr")
    )
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert rows[0]["decay_lr"] == "0.1"
    assert rows[0]["no_decay_lr"] == "0.05"


def test_legacy_populated_monitor_is_rejected_without_mutation(tmp_path):
    path = tmp_path / "metrics.pretrain.csv"
    _write_legacy_task3_metrics(path, {"monitor": "val_loss", "monitor_value": "0.5"})
    before = path.read_bytes()
    with pytest.raises(ValueError, match="cannot be mapped losslessly"):
        EnhancedMetricsLogger(path, mode="pretrain", lr_group_names=("lr",))
    assert path.read_bytes() == before


@pytest.mark.parametrize("header", [["epoch", "dataset"], ["epoch", "split", "NMI"]])
def test_malformed_enhanced_header_is_rejected(tmp_path, header):
    path = tmp_path / "metrics.pretrain.csv"
    path.write_text(",".join(header) + "\n1,x\n")
    before = path.read_bytes()
    with pytest.raises(ValueError):
        EnhancedMetricsLogger(path, mode="pretrain")
    assert path.read_bytes() == before
