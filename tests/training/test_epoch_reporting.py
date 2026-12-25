from __future__ import annotations

from pathlib import Path

import pytest

from otuformer.training.epoch_reporting import (
    EpochSummary,
    format_epoch_summary,
    format_selection,
    format_training_end,
    format_training_start,
)


def test_epoch_summary_order_missing_and_units():
    record = EpochSummary(
        task="Detect",
        epoch=20,
        total_epochs=20,
        optimizer_update=740,
        train_loss=12.7028,
        components={"vfl": 3.89761, "l1": None, "giou": 3.16806},
        validation={"val_ap": 0.864157, "val_ap50": 1.0},
        monitor="ap",
        monitor_value=0.909727,
        best_epoch=19,
        best_value=0.909727,
        lr_groups={"head": 0.0001, "backbone": None},
        elapsed_seconds=19.15,
    )
    assert format_epoch_summary(record) == (
        "[Info] Detect train: epoch_complete epoch=20/20 update=740 "
        "loss=12.7028 vfl=3.89761 l1=n/a giou=3.16806 "
        "val_ap=0.864157 val_ap50=1 monitor=ap monitor_value=0.909727 "
        "best_epoch=19 best_value=0.909727 "
        "head_lr=0.0001 backbone_lr=n/a elapsed=19.15s"
    )


def test_epoch_summary_keeps_caller_order_and_rejects_nonfinite():
    record = EpochSummary(
        "Segment", 2, 10, 4, 0.5, {"zeta": 1.0, "alpha": 2.0}, {}, None, None, None, None,
        {"head": 0.1, "backbone": 0.2}, 3.0,
    )
    rendered = format_epoch_summary(record)
    assert " zeta=1 alpha=2 head_lr=0.1 backbone_lr=0.2 elapsed=3s" in rendered
    assert "monitor" not in rendered
    with pytest.raises(ValueError):
        format_epoch_summary(
            EpochSummary("Detect", 1, 1, 0, float("nan"), {}, {}, None, None, None, None, {}, 1.0)
        )


def test_start_selection_end_grammars():
    start = format_training_start(
        "Finetune",
        resuming=False,
        start_epoch=1,
        total_epochs=10,
        optimizer_update=0,
        schedule="constant",
        warmup_epochs=0,
        validation_every=None,
        monitor=None,
        direction=None,
        selection="final_latest",
        stopping_policy="horizon",
        patience_epochs=None,
    )
    assert start == (
        "[Info] Finetune train: started epoch=1/10 update=0 schedule=constant "
        "warmup_epochs=0 validation_every=n/a "
        "selection=final_latest stopping=horizon"
    )
    patience = format_training_start(
        "Classify",
        resuming=True,
        start_epoch=3,
        total_epochs=20,
        optimizer_update=100,
        schedule="warmup-cosine",
        warmup_epochs=1.5,
        validation_every=1,
        monitor="accuracy",
        direction="max",
        selection="monitor",
        stopping_policy="patience",
        patience_epochs=4,
    )
    assert "resumed epoch=3/20 update=100" in patience
    assert "monitor=accuracy direction=max selection=monitor stopping=patience patience_epochs=4" in patience
    selected = format_selection(
        "Classify", epoch=5, monitor="accuracy", direction="max", value=0.875,
        checkpoint=Path("runs/head.pth"),
    )
    assert selected == (
        "[Info] Classify train: selected_best epoch=5 monitor=accuracy direction=max "
        "value=0.875 checkpoint=runs/head.pth"
    )
    end = format_training_end(
        "Finetune",
        status="completed",
        reason="horizon",
        epoch=10,
        optimizer_update=42,
        selection="final_latest",
        monitor=None,
        best_epoch=None,
        best_value=None,
    )
    assert end == (
        "[Info] Finetune train: finished status=completed reason=horizon epoch=10 "
        "update=42 selection=final_latest"
    )


def test_pretrain_finetune_epoch_summary_omits_na_and_uses_semantic_lr():
    pretrain = EpochSummary(
        task="Pretrain",
        epoch=2,
        total_epochs=50,
        optimizer_update=14,
        train_loss=8.64,
        components={"global_loss": 3.2, "local_loss": 3.4, "mask_loss": 2.0},
        validation={},
        monitor=None,
        monitor_value=None,
        best_epoch=None,
        best_value=None,
        lr_groups={"lr": 0.0003425},
        elapsed_seconds=25.4,
    )
    rendered = format_epoch_summary(pretrain)
    assert rendered == (
        "[Info] Pretrain train: epoch_complete epoch=2/50 update=14 loss=8.64 "
        "global_loss=3.2 local_loss=3.4 mask_loss=2 lr=0.0003425 elapsed=25.4s"
    )
    assert "n/a" not in rendered
    finetune = EpochSummary(
        task="Finetune",
        epoch=1,
        total_epochs=3,
        optimizer_update=2,
        train_loss=1.2,
        components={"loss_main": 1.0, "loss_compact": 0.2},
        validation={},
        monitor=None,
        monitor_value=None,
        best_epoch=None,
        best_value=None,
        lr_groups={"backbone_lr": 0.0001, "projector_lr": 0.0002},
        elapsed_seconds=0.5,
    )
    rendered_finetune = format_epoch_summary(finetune)
    assert "loss_main=1 loss_compact=0.2 backbone_lr=0.0001 projector_lr=0.0002" in rendered_finetune
    assert "monitor" not in rendered_finetune and "best_" not in rendered_finetune


def test_training_record_policy_validation():
    base = dict(
        task="Classify", resuming=False, start_epoch=1, total_epochs=5, optimizer_update=0,
        schedule="constant", warmup_epochs=0, validation_every=None,
    )
    with pytest.raises(ValueError):
        format_training_start(
            **base, monitor="accuracy", direction="max", selection="final_latest",
            stopping_policy="horizon", patience_epochs=None,
        )
    with pytest.raises(ValueError):
        format_training_start(
            **base, monitor=None, direction=None, selection="final_latest",
            stopping_policy="patience", patience_epochs=None,
        )
    with pytest.raises(ValueError):
        format_training_start(
            **base, monitor=None, direction="max", selection="monitor",
            stopping_policy="horizon", patience_epochs=None,
        )
    with pytest.raises(ValueError):
        format_training_end(
            "Detect", status="completed", reason="early-stop", epoch=2, optimizer_update=5,
            selection="monitor", monitor=None, best_epoch=None, best_value=None,
        )
