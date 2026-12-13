"""Classify training controls: online blocks, LR cursor and snapshot lineage."""

from __future__ import annotations

import copy
import json

import pandas as pd
import pytest
import torch
from PIL import Image

from otuformer.downstream.classify import snapshots
from otuformer.downstream.classify.commands import validate_training_controls
from otuformer.downstream.classify.context import HEAD_FILE
from otuformer.downstream.classify.head import LinearHead
from otuformer.downstream.classify.operations import execute, prepare
from otuformer.training.lr_ledger import lr_at
from otuformer.vision.model import OTUFormerEncoder

MODEL = "vit_tiny_patch16_224"
SIZE = 32
ENCODER_FILE = "encoder.pth"


def _checkpoint(tmp_path):
    encoder = OTUFormerEncoder(
        model_name=MODEL, out_dim=16, pretrained=False, img_size=SIZE
    )
    path = tmp_path / "ssl.pth"
    torch.save(
        {
            "model_state_dict": encoder.state_dict(),
            "config": {"model_name": MODEL, "out_dim": 16},
            "args": {"global_crop_size": SIZE},
        },
        path,
    )
    return path


def _dataset(tmp_path):
    images = tmp_path / "images"
    images.mkdir(exist_ok=True)
    train_rows, val_rows = [], []
    for index in range(8):
        label = "a" if index < 4 else "b"
        name = f"train_{index}.jpg"
        Image.new("RGB", (SIZE, SIZE), color=(index * 25, 40, 20)).save(images / name)
        train_rows.append((name, label))
    for index in range(4):
        label = "a" if index < 2 else "b"
        name = f"val_{index}.jpg"
        Image.new("RGB", (SIZE, SIZE), color=(index * 35, 90, 60)).save(images / name)
        val_rows.append((name, label))
    train_csv = tmp_path / "train.csv"
    pd.DataFrame(train_rows, columns=["image", "label"]).to_csv(train_csv, index=False)
    val_csv = tmp_path / "val.csv"
    pd.DataFrame(val_rows, columns=["image", "label"]).to_csv(val_csv, index=False)
    return train_csv, val_csv, images


def _values(tmp_path, ckpt, train_csv, val_csv, images, name="run", **overrides):
    values = dict(
        train_data=train_csv,
        val_data=val_csv,
        checkpoint=ckpt,
        embeddings=None,
        feature_id=None,
        input_images_dir=images,
        feature_branch="teacher",
        eval_transform="center-crop",
        max_epochs=1,
        learning_rate=1e-3,
        weight_decay=1e-4,
        lr_schedule="constant",
        warmup_epochs=0.0,
        trainable_blocks=0,
        backbone_learning_rate=None,
        monitor="accuracy",
        early_stopping_patience=None,
        save_every_epochs=1,
        resume=None,
        augmentation="none",
        long_tail="none",
        drw_start_fraction=0.2,
        drw_ramp_fraction=0.1,
        batch_size=4,
        num_workers=0,
        device="cpu",
        seed=42,
        group_column=None,
        out_dir=str(tmp_path / name),
        overwrite=False,
    )
    values.update(overrides)
    return values


def _train(tmp_path, values, explicit=frozenset()):
    from pathlib import Path

    out_dir = Path(values["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared = prepare("train", values, explicit=explicit)
    return execute("train", "downstream classify train", values, out_dir, prepared)


def _snapshot(out_dir, name="head_latest.pth"):
    from pathlib import Path

    return torch.load(Path(out_dir) / name, map_location="cpu", weights_only=True)


def _encoder_state(ckpt_path):
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return payload["model_state_dict"]


def test_online_updates_only_last_blocks_and_head(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    before = {key: value.clone() for key, value in payload["model_state_dict"].items()}

    record = _train(
        tmp_path,
        _values(
            tmp_path,
            ckpt,
            train_csv,
            val_csv,
            images,
            trainable_blocks=1,
        ),
    )
    out_dir = tmp_path / "run"
    encoder_payload = torch.load(out_dir / ENCODER_FILE, map_location="cpu", weights_only=False)
    assert encoder_payload["format"] == "otuformer.encoder.final-cls.v1"
    assert encoder_payload["adaptation"]["trainable_blocks"] == 1
    assert encoder_payload["adaptation"]["block_names"] == ["backbone.blocks.11"]
    assert encoder_payload["adaptation"]["encoder_mode"] == "eval"
    assert encoder_payload["adaptation"]["dtype"] == "float32"
    selected = encoder_payload["backbone_state_dict"]
    changed = {
        key for key, value in selected.items()
        if not torch.equal(value, before[key])
    }
    assert changed, "the selected block must train"
    assert all(key.startswith("backbone.blocks.11.") for key in changed), changed
    # Excluded parameters and buffers stay byte-identical.
    for key, value in selected.items():
        if key.startswith("backbone.blocks.11."):
            continue
        assert torch.equal(value, before[key]), key
    # Head v2 binds the published encoder bytes and the same epoch.
    head = torch.load(out_dir / HEAD_FILE, map_location="cpu", weights_only=True)
    assert head["format_version"] == 2
    assert head["feature_identity"]["source_kind"] == "final-cls-encoder"
    assert head["feature_identity"]["branch"] == "final-cls"
    assert head["encoder_binding"]["sha256"] == record["artifacts"][0]["sha256"]
    assert head["encoder_binding"]["selected_epoch"] == head["validation"]["selected_epoch"]
    assert head["linear"]["weight"].dtype == torch.float64
    assert record["artifacts"][0]["path"] == ENCODER_FILE
    assert record["artifacts"][0]["sha256_verified"] is True


def test_n0_preserves_float64_path(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    _train(tmp_path, _values(tmp_path, ckpt, train_csv, val_csv, images, name="frozen"))
    out_dir = tmp_path / "frozen"
    assert not (out_dir / ENCODER_FILE).exists()
    head = torch.load(out_dir / HEAD_FILE, map_location="cpu", weights_only=True)
    assert head["format_version"] == 1
    assert head["linear"]["weight"].dtype == torch.float64
    snapshot = _snapshot(out_dir)
    assert snapshot["training_snapshot_version"] == 2
    assert snapshot["fit"]["numeric_mode"] == "frozen-cpu-float64"
    assert "backbone" not in snapshot["fit"]
    ledger = snapshot["fit"]["lr_schedule_state"]
    assert [group["name"] for group in ledger["groups"]] == ["head"]
    assert ledger["groups"][0]["ledger"]["schedule"] == "constant"


def test_classify_lr_resume_and_drw_horizon(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    values = _values(
        tmp_path,
        ckpt,
        train_csv,
        val_csv,
        images,
        name="lr",
        max_epochs=2,
        lr_schedule="warmup-cosine",
        warmup_epochs=0.5,
        long_tail="cb-drw",
    )
    explicit = frozenset(
        {"lr_schedule", "warmup_epochs", "long_tail", "max_epochs"}
    )
    _train(tmp_path, values, explicit)
    first = _snapshot(tmp_path / "lr")
    ledger = first["fit"]["lr_schedule_state"]
    group = ledger["groups"][0]["ledger"]
    assert group["schedule"] == "warmup-cosine"
    assert group["max_epochs"] == 2
    assert first["fit"]["completed_steps"] == 4
    assert ledger["completed_updates"] == 4
    drw_total = first["fit"]["total_steps"]

    resumed = copy.deepcopy(values)
    resumed.update(
        name="lr2",
        max_epochs=3,
        resume=str(tmp_path / "lr" / "head_latest.pth"),
        out_dir=str(tmp_path / "lr2"),
    )
    _train(tmp_path, resumed, explicit)
    extended = _snapshot(tmp_path / "lr2")
    new_ledger = extended["fit"]["lr_schedule_state"]
    assert new_ledger["completed_updates"] == 6
    assert new_ledger["groups"][0]["ledger"]["segments"][0] == group["segments"][0]
    assert new_ledger["groups"][0]["ledger"]["next_update"] == 6
    # No warmup restart and no DRW horizon rewrite.
    assert lr_at(new_ledger["groups"][0]["ledger"], 4) == pytest.approx(
        lr_at(group, 3)
    )
    assert extended["fit"]["total_steps"] == drw_total


def test_v1_snapshot_still_resumes(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    values = _values(tmp_path, ckpt, train_csv, val_csv, images, name="v1")
    _train(tmp_path, values)
    v2_path = tmp_path / "v1" / "head_latest.pth"
    snapshot = _snapshot(tmp_path / "v1")
    v1 = copy.deepcopy(snapshot)
    v1["training_snapshot_version"] = 1
    for key in ("lr_schedule_state", "numeric_mode", "augmentation_state"):
        v1["fit"].pop(key)
    v1["settings"] = {
        key: value
        for key, value in snapshot["settings"].items()
        if key
        not in ("lr_schedule", "warmup_epochs", "trainable_blocks", "backbone_learning_rate")
    }
    torch.save(v1, v2_path)

    resumed = copy.deepcopy(values)
    resumed.update(
        max_epochs=2,
        resume=str(v2_path),
        out_dir=str(tmp_path / "v1b"),
    )
    _train(tmp_path, resumed, frozenset({"max_epochs"}))
    latest = _snapshot(tmp_path / "v1b")
    assert latest["training_snapshot_version"] == 1
    assert "lr_schedule_state" not in latest["fit"]
    assert set(latest["settings"]) == set(v1["settings"])


def test_v1_continuation_rejects_backbone_controls(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    _train(tmp_path, _values(tmp_path, ckpt, train_csv, val_csv, images, name="v1c"))
    snapshot = _snapshot(tmp_path / "v1c")
    v1 = copy.deepcopy(snapshot)
    v1["training_snapshot_version"] = 1
    for key in ("lr_schedule_state", "numeric_mode", "augmentation_state"):
        v1["fit"].pop(key)
    v1["settings"] = {
        key: value
        for key, value in snapshot["settings"].items()
        if key
        not in ("lr_schedule", "warmup_epochs", "trainable_blocks", "backbone_learning_rate")
    }
    path = tmp_path / "v1c" / "head_latest.pth"
    torch.save(v1, path)

    with pytest.raises(ValueError, match="backbone-learning-rate"):
        validate_training_controls(
            {
                "trainable_blocks": 0,
                "backbone_learning_rate": 1e-4,
                "lr_schedule": "constant",
                "warmup_epochs": 0.0,
            },
            frozenset({"backbone_learning_rate"}),
        )
    with pytest.raises(ValueError, match="cannot be combined"):
        validate_training_controls(
            {"trainable_blocks": 0, "lr_schedule": "constant", "warmup_epochs": 1.0},
            frozenset({"warmup_epochs"}),
        )

    resumed = _values(
        tmp_path,
        ckpt,
        train_csv,
        val_csv,
        images,
        name="v1c",
        max_epochs=2,
        resume=str(path),
        trainable_blocks=1,
    )
    from otuformer.downstream.classify.snapshots import prepare_resume

    with pytest.raises(ValueError, match="--trainable-blocks 0"):
        prepare_resume(
            path,
            tmp_path / "v1c",
            resumed,
            frozenset({"trainable_blocks"}),
            v1["binding"],
        )


def test_snapshot_writer_version_follows_lineage(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    # Fresh frozen run writes v2 with the added control fields.
    _train(tmp_path, _values(tmp_path, ckpt, train_csv, val_csv, images, name="fresh0"))
    fresh = _snapshot(tmp_path / "fresh0")
    assert fresh["training_snapshot_version"] == 2
    assert "lr_schedule_state" in fresh["fit"]
    assert "augmentation_state" in fresh["fit"]

    _train(
        tmp_path,
        _values(
            tmp_path,
            ckpt,
            train_csv,
            val_csv,
            images,
            name="fresh1",
            trainable_blocks=1,
        ),
    )
    online = _snapshot(tmp_path / "fresh1")
    assert online["training_snapshot_version"] == 2
    assert online["fit"]["numeric_mode"] == "online-float32"
    assert online["fit"]["device_rng"]["cpu"].dtype == torch.uint8

    # A v2 continuation writes v2 and keeps the run identity files unchanged.
    marker = json.loads((tmp_path / "fresh1" / "training_run.json").read_text())
    assert set(marker) == {"run_id", "latest_epoch", "latest_sha256"}
    resumed = _values(
        tmp_path,
        ckpt,
        train_csv,
        val_csv,
        images,
        name="fresh1",
        max_epochs=2,
        resume=str(tmp_path / "fresh1" / "head_latest.pth"),
        trainable_blocks=1,
    )
    _train(tmp_path, resumed, frozenset({"max_epochs"}))
    latest = _snapshot(tmp_path / "fresh1")
    assert latest["training_snapshot_version"] == 2
    assert latest["fit"]["numeric_mode"] == "online-float32"
    assert set(json.loads((tmp_path / "fresh1" / "training_run.json").read_text())) == {
        "run_id",
        "latest_epoch",
        "latest_sha256",
    }


def test_online_v2_replay_restores_current_and_best(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    values = _values(
        tmp_path,
        ckpt,
        train_csv,
        val_csv,
        images,
        name="replay",
        max_epochs=3,
        trainable_blocks=1,
    )
    _train(tmp_path, values)
    uninterrupted = _snapshot(tmp_path / "replay")

    interrupted = _values(
        tmp_path,
        ckpt,
        train_csv,
        val_csv,
        images,
        name="replay2",
        max_epochs=1,
        trainable_blocks=1,
    )
    _train(tmp_path, interrupted)
    resumed = _values(
        tmp_path,
        ckpt,
        train_csv,
        val_csv,
        images,
        name="replay2",
        max_epochs=3,
        trainable_blocks=1,
        resume=str(tmp_path / "replay2" / "head_latest.pth"),
    )
    _train(tmp_path, resumed, frozenset({"max_epochs"}))
    replayed = _snapshot(tmp_path / "replay2")
    assert replayed["fit"]["selected_epoch"] == uninterrupted["fit"]["selected_epoch"]
    assert replayed["fit"]["completed_steps"] == uninterrupted["fit"]["completed_steps"]
    assert replayed["fit"]["lr_schedule_state"]["completed_updates"] == (
        uninterrupted["fit"]["lr_schedule_state"]["completed_updates"]
    )
    for key, value in replayed["fit"]["best_backbone"].items():
        torch.testing.assert_close(
            value, uninterrupted["fit"]["best_backbone"][key], rtol=0, atol=0
        )
    head = load_head_compat(
        tmp_path / "replay2" / "head.pth", tmp_path / "replay2" / ENCODER_FILE
    )
    reference = load_head_compat(
        tmp_path / "replay" / "head.pth", tmp_path / "replay" / ENCODER_FILE
    )
    assert abs(head.weights - reference.weights).max() < 1e-9


def load_head_compat(head_path, encoder_path):
    from otuformer.downstream.classify.features import prepare_encoder
    from otuformer.downstream.classify.head import load_head

    prepared = prepare_encoder(
        encoder_path,
        branch="teacher",
        eval_transform="center-crop",
        model_name=MODEL,
        image_size=None,
    )
    return load_head(
        head_path,
        feature_identity=prepared.identity,
        encoder_binding=prepared.binding,
    )


def test_augmentation_recipe_drift_fails_before_restore(tmp_path, monkeypatch):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    values = _values(
        tmp_path,
        ckpt,
        train_csv,
        val_csv,
        images,
        name="aug",
        augmentation="conservative",
    )
    _train(tmp_path, values, frozenset({"augmentation"}))
    path = tmp_path / "aug" / "head_latest.pth"
    snapshot = _snapshot(tmp_path / "aug")
    from otuformer.downstream.classify.features import augmentation_config

    profile = snapshot["settings"]["augmentation"]
    drifted = augmentation_config(profile, SIZE)
    drifted["drift_probe"] = 1
    drifted_state = copy.deepcopy(snapshot["fit"]["augmentation_state"])
    drifted_state["config"] = drifted

    loaded = []

    def spy(state):
        loaded.append(1)
        return state

    monkeypatch.setattr(torch.optim.Optimizer, "load_state_dict", spy)
    from otuformer.downstream.classify.snapshots import prepare_resume

    v2 = copy.deepcopy(snapshot)
    v2["fit"]["augmentation_state"] = drifted_state
    torch.save(v2, path)
    with pytest.raises(ValueError, match="augmentation recipe"):
        prepare_resume(
            path,
            tmp_path / "aug",
            values,
            frozenset(),
            snapshot["binding"],
        )
    assert loaded == []


def test_output_publication_and_input_protection(tmp_path):
    # A symlinked deployment staging file must be refused before publication.
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    out_dir = tmp_path / "linked"
    out_dir.mkdir()
    victim = tmp_path / "victim.pth"
    victim.write_bytes(b"keep")
    (out_dir / f"{HEAD_FILE}.part").symlink_to(victim)
    from otuformer.downstream.classify.commands import _checked_stage

    with pytest.raises(ValueError, match="symlink"):
        _checked_stage(out_dir, HEAD_FILE)
    assert victim.read_bytes() == b"keep"

    # An adapted N=0 run binds the protected external encoder and publishes no copy.
    _train(
        tmp_path,
        _values(tmp_path, ckpt, train_csv, val_csv, images, name="protected"),
    )
    assert not (tmp_path / "protected" / ENCODER_FILE).exists()
    head = torch.load(
        tmp_path / "protected" / HEAD_FILE, map_location="cpu", weights_only=True
    )
    # A legacy source keeps head v1 and no binding.
    assert head["format_version"] == 1
    assert "encoder_binding" not in head
