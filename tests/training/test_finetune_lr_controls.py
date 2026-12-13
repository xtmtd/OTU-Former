"""Finetune LR controls: cursor, skipped batches, resume and legacy constant."""

from __future__ import annotations

import argparse

import pandas as pd
import pytest
import torch
from PIL import Image

import otuformer.training.finetune_loop as finetune_loop_module
from otuformer.training.finetune_support import (
    finetune_lr_descriptors,
    resolve_finetune_lr_controls,
    saved_finetune_lr_descriptors,
)
from otuformer.training.lr_ledger import lr_at
from otuformer.utils.checkpoint import load_checkpoint
from otuformer.vision.model import OTUFormerEncoder


def _ssl_checkpoint(tmp_path, *, iteration=0):
    encoder = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224", out_dim=16, pretrained=False, img_size=32
    )
    payload = {
        "model_state_dict": encoder.state_dict(),
        "config": {"model_name": "vit_tiny_patch16_224", "out_dim": 16},
        "args": {"global_crop_size": 32},
    }
    if iteration:
        payload["iteration"] = iteration
    path = tmp_path / "pretrain.pth"
    torch.save(payload, path)
    return path


def _dataset(tmp_path, labels, size=32):
    images = tmp_path / "images"
    images.mkdir(exist_ok=True)
    names = []
    for index, label in enumerate(labels):
        name = f"img_{index}_{label}.jpg"
        Image.new("RGB", (size, size), color=(index * 30 % 255, 20, 20)).save(
            images / name
        )
        names.append(name)
    csv = tmp_path / "labels.csv"
    pd.DataFrame({"image": names, "label": labels}).to_csv(csv, index=False)
    return csv, images


def _args(tmp_path, name, ssl, csv, images, **overrides):
    values = dict(
        seed=42,
        cpus=0,
        device="cpu",
        out_dir=str(tmp_path / name),
        checkpoint=str(ssl),
        resume="",
        train_data=str(csv),
        input_images_dir=str(images),
        model_name="vit_tiny_patch16_224",
        metric_embed_dim=16,
        finetune_epochs=1,
        finetune_lr=1e-4,
        freeze_ratio=0.7,
        loss="arcface",
        batch_size=2,
        num_workers=0,
        log_every_n_steps=50,
        save_every_epochs=1,
        keep_last_checkpoints=0,
        compute_embedding_metrics=False,
        extract_size=None,
        visualize_data="",
        metrics_sample_size=10000,
        lr_schedule="constant",
        lr_schedule_explicit=False,
        warmup_epochs=0.0,
        warmup_epochs_explicit=False,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def _trainable_ids(model):
    return [id(p) for p in model.parameters() if p.requires_grad]


def _run(args):
    finetune_loop_module.run_finetune(args)
    from pathlib import Path

    return load_checkpoint(Path(args.out_dir) / "finetune_latest.pth")


def test_finetune_default_constant_preserves_group_policy(tmp_path):
    ssl = _ssl_checkpoint(tmp_path)
    csv, images = _dataset(tmp_path, ["a", "a", "b", "b"])
    payload = _run(_args(tmp_path, "ft", ssl, csv, images))
    config = payload["config"]
    state = config["lr_schedule_state"]
    groups = state["groups"]
    assert [group["ledger"]["schedule"] for group in groups] == ["constant"] * 3
    assert [group["name"] for group in groups] == ["group_0", "group_1", "group_2"]
    assert groups[0]["base_lr"] == pytest.approx(1e-4)
    assert groups[1]["base_lr"] == pytest.approx(1e-4)
    assert all(
        name.startswith("encoder.") or name.startswith("loss.")
        for group in groups
        for name in group["parameter_names"]
    )
    assert "loss.head.weight" in groups[2]["parameter_names"]
    # Default constant keeps the historical trajectory: every group at its base.
    for group in groups:
        assert lr_at(group["ledger"], 0) == pytest.approx(group["base_lr"], rel=1e-6)
        assert group["ledger"]["segments"][0]["warmup_epochs"] == 0.0
    assert state["completed_updates"] == 2
    # Freeze policy is untouched: the built optimizer group count is unchanged.
    assert config["optimizer_groups"] == "v080_prototype"
    assert config["freeze_ratio"] == 0.7


def test_supcon_skips_do_not_consume_lr(tmp_path, monkeypatch):
    ssl = _ssl_checkpoint(tmp_path)
    csv, images = _dataset(tmp_path, ["a", "a", "b", "b", "c", "c"])
    real_build = finetune_loop_module._build_finetune_loss
    seen = {"calls": 0}

    def build(config, out_dim, n_classes):
        fn = real_build(config, out_dim, n_classes)
        original = fn.forward

        def forward(embeddings, labels):
            seen["calls"] += 1
            if seen["calls"] <= 2:
                # The trainer's own skipped-batch contract: no differentiable
                # signal for this batch.
                fn.last_valid_anchors = 0
                return None
            return original(embeddings, labels)

        fn.forward = forward
        return fn

    monkeypatch.setattr(finetune_loop_module, "_build_finetune_loss", build)
    applied = []
    real_apply = finetune_loop_module.apply_group_lr

    def spy(state, optimizer):
        real_apply(state, optimizer)
        applied.append(int(state["completed_updates"]))

    monkeypatch.setattr(finetune_loop_module, "apply_group_lr", spy)
    payload = _run(
        _args(
            tmp_path,
            "ft_skip",
            ssl,
            csv,
            images,
            batch_size=2,
            finetune_epochs=1,
        )
    )
    state = payload["config"]["lr_schedule_state"]
    assert seen["calls"] == 3
    assert state["completed_updates"] == 1
    assert applied == [0]


def test_ssl_iteration_is_not_lr_progress(tmp_path):
    ssl = _ssl_checkpoint(tmp_path, iteration=97)
    csv, images = _dataset(tmp_path, ["a", "a", "b", "b"])
    payload = _run(_args(tmp_path, "ft_iter", ssl, csv, images))
    state = payload["config"]["lr_schedule_state"]
    assert state["completed_updates"] == 2
    assert state["groups"][0]["ledger"]["next_update"] == 2
    # The inherited iteration counter keeps its own historical meaning.
    assert payload["iteration"] == 99


def test_schedule_resume_same_next_lr(tmp_path):
    ssl = _ssl_checkpoint(tmp_path)
    csv, images = _dataset(tmp_path, ["a", "a", "b", "b"])
    first = _run(
        _args(
            tmp_path,
            "ft_warm",
            ssl,
            csv,
            images,
            lr_schedule="warmup-cosine",
            lr_schedule_explicit=True,
            warmup_epochs=0.5,
            warmup_epochs_explicit=True,
            finetune_epochs=1,
        )
    )
    original = first["config"]["lr_schedule_state"]
    assert original["completed_updates"] == 2
    assert original["groups"][0]["ledger"]["next_update"] == 2

    resumed = _run(
        _args(
            tmp_path,
            "ft_warm",
            ssl,
            csv,
            images,
            resume=str(tmp_path / "ft_warm" / "finetune_latest.pth"),
            finetune_epochs=3,
        )
    )
    extended = resumed["config"]["lr_schedule_state"]
    assert extended["completed_updates"] == 6
    assert extended["groups"][0]["ledger"]["segments"][0] == (
        original["groups"][0]["ledger"]["segments"][0]
    )
    for index, group in enumerate(original["groups"]):
        assert lr_at(extended["groups"][index]["ledger"], 0) == pytest.approx(
            lr_at(group["ledger"], 0), rel=1e-12
        )
        # No warmup restart: the appended segment continues from the last
        # scheduled sample of the original horizon.
        assert lr_at(extended["groups"][index]["ledger"], 2) == pytest.approx(
            lr_at(group["ledger"], 1)
        )

    with pytest.raises(ValueError, match="saved --lr-schedule"):
        _run(
            _args(
                tmp_path,
                "ft_warm",
                ssl,
                csv,
                images,
                resume=str(tmp_path / "ft_warm" / "finetune_latest.pth"),
                finetune_epochs=4,
                lr_schedule="constant",
                lr_schedule_explicit=True,
            )
        )


def test_legacy_resume_keeps_freeze_and_schedule(tmp_path):
    ssl = _ssl_checkpoint(tmp_path)
    csv, images = _dataset(tmp_path, ["a", "a", "b", "b"])
    fresh = _run(_args(tmp_path, "ft_legacy", ssl, csv, images))
    path = tmp_path / "ft_legacy" / "finetune_latest.pth"
    legacy = dict(fresh)
    legacy["config"] = {
        key: value
        for key, value in fresh["config"].items()
        if key != "lr_schedule_state"
    }
    torch.save(legacy, path)

    resumed = _run(
        _args(
            tmp_path,
            "ft_legacy",
            ssl,
            csv,
            images,
            resume=str(path),
            finetune_epochs=2,
        )
    )
    state = resumed["config"]["lr_schedule_state"]
    assert [group["ledger"]["schedule"] for group in state["groups"]] == [
        "constant"
    ] * 3
    assert state["completed_updates"] == 2
    assert state["groups"][0]["ledger"]["next_update"] == 4
    for group in state["groups"]:
        assert lr_at(group["ledger"], 0) == pytest.approx(group["base_lr"], rel=1e-6)
    # Freeze selection and the historical constant LR survive the resume.
    assert resumed["config"]["freeze_ratio"] == fresh["config"]["freeze_ratio"]

    with pytest.raises(ValueError, match="constant"):
        _run(
            _args(
                tmp_path,
                "ft_legacy",
                ssl,
                csv,
                images,
                resume=str(path),
                finetune_epochs=2,
                lr_schedule="warmup-cosine",
                lr_schedule_explicit=True,
            )
        )


def test_explicit_conflicts_and_layout_drift_fail(tmp_path):
    with pytest.raises(ValueError, match="warmup"):
        resolve_finetune_lr_controls(
            schedule="constant",
            warmup_epochs=1.0,
            schedule_explicit=True,
            warmup_explicit=True,
            saved_state=None,
            resuming=False,
        )
    with pytest.raises(ValueError, match="lr-schedule"):
        resolve_finetune_lr_controls(
            schedule="exponential",
            warmup_epochs=0.0,
            schedule_explicit=True,
            warmup_explicit=False,
            saved_state=None,
            resuming=False,
        )
    with pytest.raises(ValueError, match="finite"):
        resolve_finetune_lr_controls(
            schedule="warmup-cosine",
            warmup_epochs=float("inf"),
            schedule_explicit=True,
            warmup_explicit=False,
            saved_state=None,
            resuming=False,
        )
    from otuformer.training.lr_ledger import build_group_lr_state

    well_formed = build_group_lr_state(
        [
            {
                "name": "group_0",
                "parameter_names": ["encoder.weight"],
                "base_lr": 1e-3,
            }
        ],
        schedule="constant",
        updates_per_epoch=2,
        max_epochs=1,
    )
    malformed = dict(well_formed, version=7)
    with pytest.raises(ValueError, match="version"):
        resolve_finetune_lr_controls(
            schedule="constant",
            warmup_epochs=0.0,
            schedule_explicit=False,
            warmup_explicit=False,
            saved_state=malformed,
            resuming=True,
        )

    model = torch.nn.Linear(2, 2)
    loss_fn = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(
        [
            {"params": [model.weight], "lr": 1e-3},
            {"params": [model.bias], "lr": 1e-4},
        ]
    )
    descriptors = finetune_lr_descriptors(optimizer, model, loss_fn)
    assert [group["name"] for group in descriptors] == ["group_0", "group_1"]
    assert descriptors[0]["parameter_names"] == ["encoder.weight"]
    state = build_group_lr_state(
        descriptors, schedule="constant", updates_per_epoch=2, max_epochs=1
    )
    saved_finetune_lr_descriptors(state, optimizer, model, loss_fn)
    drifted = torch.optim.AdamW(
        [
            {"params": [model.bias], "lr": 1e-3},
            {"params": [model.weight], "lr": 1e-4},
        ]
    )
    with pytest.raises(ValueError, match="parameter order"):
        saved_finetune_lr_descriptors(state, drifted, model, loss_fn)
