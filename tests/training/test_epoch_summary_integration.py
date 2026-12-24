from __future__ import annotations

import csv

import pandas as pd
import pytest
import torch

from otuformer.training.epoch_reporting import EpochLossAccumulator, EpochSummary
from otuformer.training.reporting import (
    EnhancedMetricsLogger,
    _ENHANCED_LEGACY_FIELDS,
    _training_epoch_figure,
)


def test_pretrain_epoch_mean_is_not_sampled_mean():
    accumulator = EpochLossAccumulator()
    for value in (torch.tensor(1.0), torch.tensor(3.0), torch.tensor(8.0)):
        accumulator.add(value)
    assert accumulator.updates == 3
    assert accumulator.mean() == 4.0


def test_finetune_skipped_batches_and_compact_mean(tmp_path):
    logger = EnhancedMetricsLogger(tmp_path / "metrics.finetune.csv", mode="finetune")
    logger.log(
        epoch=1,
        split="training_epoch",
        metrics={
            "total_epochs": 2,
            "optimizer_update": 3,
            "train_loss": 4.0,
            "loss_main": 3.0,
            "loss_compact": 1.0,
            "lr_group_0": 0.001,
            "lr_group_1": 0.0001,
        },
    )
    rows = list(csv.DictReader((tmp_path / "metrics.finetune.csv").open()))
    assert rows[0]["split"] == "training_epoch"
    assert float(rows[0]["loss_main"]) + float(rows[0]["loss_compact"]) == float(rows[0]["train_loss"])
    assert rows[0]["optimizer_update"] == "3"
    # Finite epoch rows have no NaN text and unavailable LR groups stay blank.
    assert rows[0]["lr_group_2"] == ""
    logger.log(epoch=1, split="train", metrics={"NMI": 0.2})
    eval_row = list(csv.DictReader((tmp_path / "metrics.finetune.csv").open()))[1]
    assert eval_row["split"] == "train" and eval_row["NMI"] == "0.2"
    assert eval_row["train_loss"] == ""


def test_ssl_final_latest_and_sparse_validation(tmp_path):
    logger = EnhancedMetricsLogger(tmp_path / "metrics.pretrain.csv", mode="pretrain")
    assert "elapsed_seconds" in logger.fieldnames
    logger.log(
        epoch=1,
        split="training_epoch",
        metrics={"total_epochs": 3, "optimizer_update": 2, "train_loss": 2.0, "lr_group_0": 0.1},
    )
    logger.log(
        epoch=3,
        split="training_epoch",
        metrics={"total_epochs": 3, "optimizer_update": 6, "train_loss": 1.0, "lr_group_0": 0.05},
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
        "Pretrain", 3, 3, 6, 1.0, {}, {}, None, None, None, None, {"group_0": 0.05}, 1.0
    )
    from otuformer.training.epoch_reporting import format_epoch_summary

    assert "monitor=n/a monitor_value=n/a best_epoch=n/a best_value=n/a" in format_epoch_summary(summary)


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


def test_epoch_and_embedding_rows_are_separate(tmp_path):
    logger = EnhancedMetricsLogger(tmp_path / "metrics.pretrain.csv", mode="pretrain")
    logger.log(epoch=2, split="training_epoch", metrics={"train_loss": 1.5, "NMI": 0.9})
    rows = list(csv.DictReader((tmp_path / "metrics.pretrain.csv").open()))
    assert rows[0]["train_loss"] == "1.5"
    assert rows[0]["NMI"] == ""
    logger.log(epoch=2, split="test", metrics={"train_loss": 8.0, "NMI": 0.4})
    rows = list(csv.DictReader((tmp_path / "metrics.pretrain.csv").open()))
    assert rows[1]["split"] == "test" and rows[1]["NMI"] == "0.4"
    assert rows[1]["train_loss"] == ""


@pytest.mark.parametrize("header", [["epoch", "dataset"], ["epoch", "split", "NMI"]])
def test_malformed_enhanced_header_is_rejected(tmp_path, header):
    path = tmp_path / "metrics.pretrain.csv"
    path.write_text(",".join(header) + "\n1,x\n")
    before = path.read_bytes()
    with pytest.raises(ValueError):
        EnhancedMetricsLogger(path, mode="pretrain")
    assert path.read_bytes() == before
