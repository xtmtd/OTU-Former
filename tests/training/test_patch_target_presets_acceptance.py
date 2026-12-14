"""Integrated acceptance for the shared patch-target source presets.

Self-contained by design: the testing policy forbids importing helpers from
another ``test_*.py`` module, so this module builds its own tiny CPU/auto
pretrain harness instead of reusing ``test_masked_pretrain``'s.
"""

from __future__ import annotations

import argparse

import pandas as pd
import pytest
import timm
import torch
from PIL import Image

import otuformer.training.pretrain_loop as pretrain_loop_module

DEPTH = 8


def _factory(*args, **kwargs):
    from timm.models.vision_transformer import VisionTransformer

    return VisionTransformer(
        img_size=64,
        patch_size=8,
        embed_dim=16,
        depth=DEPTH,
        num_heads=2,
        num_classes=0,
        global_pool="",
        dynamic_img_size=True,
    )


def _make_data(tmp_path, count=4):
    names = []
    for index in range(count):
        path = tmp_path / f"img_{index}.jpg"
        Image.new("RGB", (64, 64), color=(index * 40, 30, 20)).save(path)
        names.append(path.name)
    csv_path = tmp_path / "images.csv"
    pd.DataFrame({"image": names}).to_csv(csv_path, index=False)
    return csv_path


class _Interrupt(Exception):
    """Stop a run at a chosen epoch-end save."""


def _run(tmp_path, monkeypatch, label, device="cpu", stop_after_epoch=None, **overrides):
    monkeypatch.setattr(timm, "create_model", _factory)
    if stop_after_epoch is not None:
        real_save = pretrain_loop_module.save_checkpoint

        def spy_save(state, path):
            real_save(state, path)
            if path.name == f"SSL_epoch_{stop_after_epoch:04d}.pth":
                raise _Interrupt

        monkeypatch.setattr(pretrain_loop_module, "save_checkpoint", spy_save)
    csv_path = _make_data(tmp_path)
    out_dir = tmp_path / f"acc{label}"
    settings = {
        "patch_loss": "masked-feature",
        "masking_strategy": "random",
        "mask_ratio": "auto",
        "patch_target_preset": None,
        "mask_ratio_explicit": False,
        "patch_loss_explicit": False,
        "masking_strategy_explicit": False,
        "ibot_prototypes": 512,
        "ibot_prototypes_explicit": False,
        "lambda_mask": 1.0,
        "lambda_mask_explicit": False,
        "lambda_local": 1.0,
        "global_crop_size": 64,
        "local_crop_size": 16,
        "local_crops": 1,
        "max_epochs": 1,
        "save_every_epochs": 1,
        "resume": "",
        "relational_teacher_views": "ordinary",
        "relational_center_source": None,
        "relational_pairing": "full",
        "teacher_temp_warmup_ratio": 0.7,
        "teacher_temp_start": 0.04,
        "teacher_temp_end": 0.07,
    }
    settings.update(overrides)
    args = argparse.Namespace(
        train_data=str(csv_path),
        input_images_dir=str(tmp_path),
        out_dir=str(out_dir),
        overwrite=False,
        model_name="tiny-acceptance-vit",
        out_dim=8,
        lr=1e-3,
        weight_decay=0.0,
        warmup_epochs=0,
        augmentation="legacy",
        orientation_policy="sensitive",
        teacher_momentum=0.9,
        teacher_momentum_end=0.99,
        student_temp=0.1,
        log_every_n_steps=1,
        keep_last_checkpoints=1,
        visualize_data="",
        extract_size=None,
        metrics_sample_size=100,
        umap_n_neighbors=15,
        umap_min_dist=0.1,
        umap_metric="cosine",
        visualize_class_number=20,
        compute_embedding_metrics=False,
        batch_size=4,
        num_workers=0,
        cpus=2,
        device=device,
        seed=42,
        **settings,
    )
    try:
        pretrain_loop_module.run_pretrain(args)
    except _Interrupt:
        if stop_after_epoch is None:
            raise
    return out_dir


def _load(out_dir, epoch):
    return torch.load(
        out_dir / f"SSL_epoch_{epoch:04d}.pth",
        map_location="cpu",
        weights_only=False,
    )


def test_last4_default_matches_the_historical_recipe_end_to_end(
    tmp_path, monkeypatch
):
    implied = _run(tmp_path, monkeypatch, "_implied")
    explicit = _run(
        tmp_path, monkeypatch, "_explicit", patch_target_preset="last4"
    )

    implied_ckpt = _load(implied, 1)
    explicit_ckpt = _load(explicit, 1)
    assert implied_ckpt["config"]["patch_target_preset"] == "last4"
    assert implied_ckpt["config"]["patch_target_block_paths"] == [
        f"blocks.{index}" for index in range(DEPTH - 4, DEPTH)
    ]
    # The historical four-trailing-block recipe is exactly what the default
    # resolves to: identical parameters and training-only state.
    for key in ("student", "teacher", "patch_objective"):
        for name, tensor in implied_ckpt[key].items():
            torch.testing.assert_close(tensor, explicit_ckpt[key][name])


def test_distributed4_resume_matches_uninterrupted(tmp_path, monkeypatch):
    uninterrupted = _run(
        tmp_path,
        monkeypatch,
        "_whole",
        max_epochs=2,
        patch_target_preset="distributed4",
    )
    first = _run(
        tmp_path,
        monkeypatch,
        "_first",
        max_epochs=2,
        stop_after_epoch=1,
        patch_target_preset="distributed4",
    )
    resumed = _run(
        tmp_path,
        monkeypatch,
        "_resumed",
        max_epochs=2,
        resume=str(first / "SSL_epoch_0001.pth"),
    )

    whole = _load(uninterrupted, 2)
    after = _load(resumed, 2)
    assert whole["config"]["patch_target_preset"] == "distributed4"
    assert after["config"]["patch_target_preset"] == "distributed4"
    assert whole["config"]["patch_target_block_paths"] == [
        "blocks.1",
        "blocks.3",
        "blocks.5",
        "blocks.7",
    ]
    assert after["config"]["patch_target_block_paths"] == whole["config"][
        "patch_target_block_paths"
    ]
    assert whole["iteration"] == after["iteration"]
    for key in ("student", "patch_objective"):
        for name, tensor in whole[key].items():
            torch.testing.assert_close(tensor, after[key][name])

    # An explicit conflicting preset still fails before touching the output.
    with pytest.raises(ValueError, match="patch_target_preset"):
        _run(
            tmp_path,
            monkeypatch,
            "_conflict",
            max_epochs=2,
            patch_target_preset="last4",
            resume=str(first / "SSL_epoch_0001.pth"),
        )
    assert not (tmp_path / "acc_conflict").exists()


def test_multilayer_ibot_updates_center_once_per_step(tmp_path, monkeypatch):
    updates = []
    real_update = pretrain_loop_module._update_patch_center

    def spy_center(center, logits):
        updates.append(tuple(logits.shape))
        return real_update(center, logits)

    monkeypatch.setattr(pretrain_loop_module, "_update_patch_center", spy_center)

    # CPU: this run's local-crop geometry needs the antialiased bicubic
    # backward, which is unimplemented on MPS (testing-policy retained CPU
    # exception; the ordinary device resolver would pick MPS here).
    out_dir = _run(
        tmp_path,
        monkeypatch,
        "_ibot",
        device="cpu",
        patch_loss="ibot",
        patch_target_preset="last4",
    )
    ckpt = _load(out_dir, 1)
    config = ckpt["config"]
    assert config["patch_target_preset"] == "last4"
    assert config["patch_target_layers"] is None
    assert config["patch_target_block_paths"] == [
        f"blocks.{index}" for index in range(DEPTH - 4, DEPTH)
    ]
    # Two global views, one successful step, one center update.
    assert len(updates) == 1
    assert all(shape[1] == 512 for shape in updates)
    center = ckpt["patch_objective"]["patch_center"]
    assert torch.isfinite(center).all()
    assert float(center.abs().sum()) > 0.0


def test_masked_feature_last_single_source_end_to_end(tmp_path, monkeypatch):
    out_dir = _run(
        tmp_path, monkeypatch, "_mflast", patch_target_preset="last"
    )
    ckpt = _load(out_dir, 1)
    config = ckpt["config"]
    assert config["patch_target_preset"] == "last"
    assert config["patch_target_block_paths"] == [f"blocks.{DEPTH - 1}"]
    # The historical four-trailing-block marker is not written for one source.
    assert config["patch_target_layers"] is None

    resumed = _run(
        tmp_path,
        monkeypatch,
        "_mflast_resume",
        max_epochs=2,
        resume=str(out_dir / "SSL_epoch_0001.pth"),
    )
    resumed_config = _load(resumed, 2)["config"]
    assert resumed_config["patch_target_preset"] == "last"
    assert resumed_config["patch_target_block_paths"] == [f"blocks.{DEPTH - 1}"]
