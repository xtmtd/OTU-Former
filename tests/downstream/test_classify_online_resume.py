"""Online/augmented classify recovery: replay parity and adapted N=0 binding."""

from __future__ import annotations

import copy
import json

import pandas as pd
import pytest
import torch

from otuformer.downstream.classify import head as head_module
from otuformer.downstream.classify.context import HEAD_FILE
from otuformer.downstream.classify.operations import execute, prepare

from .test_classify_training_controls import (  # noqa: F401 - shared fixture helpers
    ENCODER_FILE,
    _checkpoint,
    _dataset,
    _snapshot,
    _train,
    _values,
)


def _head(tmp_path, name):
    return torch.load(
        tmp_path / name / HEAD_FILE, map_location="cpu", weights_only=True
    )


def test_augmented_resume_replays_pixels_and_order(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    base = _values(
        tmp_path,
        ckpt,
        train_csv,
        val_csv,
        images,
        name="aug_full",
        max_epochs=2,
        augmentation="conservative",
    )
    explicit = frozenset({"augmentation", "max_epochs"})
    _train(tmp_path, base, explicit)
    reference = _snapshot(tmp_path / "aug_full")

    interrupted = copy.deepcopy(base)
    # Two workers here, none in the uninterrupted reference: identical pixels
    # and order prove the worker count does not change the recipe.
    interrupted.update(
        max_epochs=1, out_dir=str(tmp_path / "aug_split"), num_workers=2
    )
    _train(tmp_path, interrupted, explicit)
    resumed = copy.deepcopy(interrupted)
    resumed.update(
        max_epochs=2,
        num_workers=2,
        resume=str(tmp_path / "aug_split" / "head_latest.pth"),
    )
    _train(tmp_path, resumed, explicit)
    replayed = _snapshot(tmp_path / "aug_split")
    assert replayed["fit"]["selected_epoch"] == reference["fit"]["selected_epoch"]
    torch.testing.assert_close(
        replayed["fit"]["linear"]["weight"],
        reference["fit"]["linear"]["weight"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        replayed["fit"]["linear"]["bias"],
        reference["fit"]["linear"]["bias"],
        rtol=0,
        atol=0,
    )
    from otuformer.training.lr_ledger import lr_at

    replayed_ledger = replayed["fit"]["lr_schedule_state"]
    reference_ledger = reference["fit"]["lr_schedule_state"]
    assert replayed_ledger["completed_updates"] == reference_ledger["completed_updates"]
    for replayed_group, reference_group in zip(
        replayed_ledger["groups"], reference_ledger["groups"]
    ):
        assert [
            lr_at(replayed_group["ledger"], update) for update in range(4)
        ] == [
            lr_at(reference_group["ledger"], update) for update in range(4)
        ]
    assert replayed["fit"]["augmentation_state"]["num_workers"] == 2


def test_worker_count_drift_is_rejected_before_restore(tmp_path, monkeypatch):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    values = _values(tmp_path, ckpt, train_csv, val_csv, images, name="workers")
    _train(tmp_path, values)
    snapshot = _snapshot(tmp_path / "workers")
    from otuformer.downstream.classify.snapshots import prepare_resume

    loaded = []
    monkeypatch.setattr(
        torch.optim.Optimizer,
        "load_state_dict",
        lambda self, state: loaded.append(1),
    )
    drifted = copy.deepcopy(values)
    drifted["num_workers"] = 3
    with pytest.raises(ValueError, match="num_workers"):
        prepare_resume(
            tmp_path / "workers" / "head_latest.pth",
            tmp_path / "workers",
            drifted,
            frozenset(),
            snapshot["binding"],
        )
    assert loaded == []


def test_adapted_n0_has_distinct_encoder_epoch(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    _train(
        tmp_path,
        _values(tmp_path, ckpt, train_csv, val_csv, images, name="adapt", trainable_blocks=1),
    )
    encoder_path = tmp_path / "adapt" / ENCODER_FILE
    payload = torch.load(encoder_path, map_location="cpu", weights_only=False)
    assert payload["adaptation"]["selected_epoch"] == 1
    # A later N=0 head over this unchanged encoder records the encoder's own
    # adaptation epoch in its binding, not the new head's epoch.
    payload["adaptation"] = dict(payload["adaptation"], selected_epoch=7)
    torch.save(payload, encoder_path)

    _train(
        tmp_path,
        _values(
            tmp_path,
            encoder_path,
            train_csv,
            val_csv,
            images,
            name="head_only",
            max_epochs=2,
        ),
    )
    head = torch.load(
        tmp_path / "head_only" / HEAD_FILE, map_location="cpu", weights_only=True
    )
    assert "format_version" not in head
    assert head["encoder_binding"]["selected_epoch"] == 7
    assert head["validation"]["selected_epoch"] <= 2
    assert (tmp_path / "head_only" / ENCODER_FILE).exists() is False
    # Retrieval works from the bound external encoder.
    from otuformer.downstream.classify.features import prepare_encoder
    from otuformer.downstream.classify.head import load_head

    prepared = prepare_encoder(
        encoder_path,
        branch="teacher",
        eval_transform="center-crop",
        model_name="vit_tiny_patch16_224",
        image_size=None,
    )
    loaded = load_head(
        tmp_path / "head_only" / HEAD_FILE,
        feature_identity=prepared.identity,
        encoder_binding=prepared.binding,
    )
    assert loaded.encoder_binding["selected_epoch"] == 7


def test_online_validation_reencodes_with_the_current_encoder(tmp_path, monkeypatch):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    calls = []
    real = head_module._final_cls_features

    def spy(encoder, batch):
        calls.append(tuple(batch.shape))
        return real(encoder, batch)

    monkeypatch.setattr(head_module, "_final_cls_features", spy)
    _train(
        tmp_path,
        _values(
            tmp_path,
            ckpt,
            train_csv,
            val_csv,
            images,
            name="online_val",
            max_epochs=2,
            trainable_blocks=1,
        ),
        frozenset({"max_epochs"}),
    )
    # Two training batches plus one validation batch per epoch: validation is
    # never cached from a previous epoch's encoder.
    assert len(calls) == 6
    snapshot = _snapshot(tmp_path / "online_val")
    assert snapshot["fit"]["numeric_mode"] == "online-float32"
    assert "best_backbone" in snapshot["fit"]
