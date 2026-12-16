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
    assert "format_version" not in head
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
    assert "format_version" not in head
    assert head["linear"]["weight"].dtype == torch.float64
    snapshot = _snapshot(out_dir)
    assert "training_snapshot_version" not in snapshot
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


def test_legacy_versioned_snapshot_is_rejected(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    values = _values(tmp_path, ckpt, train_csv, val_csv, images, name="v1")
    _train(tmp_path, values)
    v2_path = tmp_path / "v1" / "head_latest.pth"
    snapshot = _snapshot(tmp_path / "v1")
    legacy = copy.deepcopy(snapshot)
    legacy["training_snapshot_version"] = 1
    torch.save(legacy, v2_path)

    resumed = copy.deepcopy(values)
    resumed.update(max_epochs=2, resume=str(v2_path), out_dir=str(tmp_path / "v1b"))
    with pytest.raises(ValueError, match="legacy versioned training snapshot"):
        _train(tmp_path, resumed, frozenset({"max_epochs"}))
    assert not (tmp_path / "v1b" / "head_latest.pth").exists()


def test_legacy_snapshot_rejected_before_control_validation(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    _train(tmp_path, _values(tmp_path, ckpt, train_csv, val_csv, images, name="v1c"))
    snapshot = _snapshot(tmp_path / "v1c")
    legacy = copy.deepcopy(snapshot)
    legacy["training_snapshot_version"] = 1
    path = tmp_path / "v1c" / "legacy_latest.pth"
    torch.save(legacy, path)
    resumed = _values(
        tmp_path, ckpt, train_csv, val_csv, images,
        name="v1c", max_epochs=2, resume=str(path), trainable_blocks=1,
    )
    from otuformer.downstream.classify.snapshots import prepare_resume

    with pytest.raises(ValueError, match="legacy versioned training snapshot"):
        prepare_resume(
            path, tmp_path / "v1c", resumed,
            frozenset({"trainable_blocks"}), legacy["binding"],
        )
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


def test_snapshot_writer_single_structure_follows_lineage(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    # Fresh frozen run writes v2 with the added control fields.
    _train(tmp_path, _values(tmp_path, ckpt, train_csv, val_csv, images, name="fresh0"))
    fresh = _snapshot(tmp_path / "fresh0")
    assert "training_snapshot_version" not in fresh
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
    assert "training_snapshot_version" not in online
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
    assert "training_snapshot_version" not in latest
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
    assert "format_version" not in head
    assert "encoder_binding" not in head


def test_frozen_resume_rejects_optimizer_lr_drift(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    _train(tmp_path, _values(tmp_path, ckpt, train_csv, val_csv, images, name="drift"))
    snapshot = _snapshot(tmp_path / "drift")
    assert snapshot["fit"]["numeric_mode"] == "frozen-cpu-float64"
    # A tampered applied LR must fail against the recorded constant ledger
    # during semantic preflight: before optimizer loading and before in-place
    # cleanup can delete the published head.
    tampered = copy.deepcopy(snapshot)
    group = tampered["fit"]["optimizer"]["param_groups"][0]
    assert group["lr"] == pytest.approx(0.001)
    group["lr"] = 0.7
    path = tmp_path / "drift" / "head_latest.pth"
    torch.save(tampered, path)
    # Regenerate the verified-latest marker so the in-place path is exercised.
    import hashlib

    marker = json.loads((tmp_path / "drift" / "training_run.json").read_text())
    marker.update(latest_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (tmp_path / "drift" / "training_run.json").write_text(json.dumps(marker))
    published_head = tmp_path / "drift" / HEAD_FILE
    assert published_head.is_file()

    from otuformer.downstream.classify.operations import prepare

    in_place = _values(
        tmp_path,
        ckpt,
        train_csv,
        val_csv,
        images,
        name="drift",
        max_epochs=2,
        resume=str(path),
    )
    with pytest.raises(ValueError, match="applied LR"):
        prepare("train", in_place, explicit=frozenset({"max_epochs"}))
    assert published_head.is_file(), "preflight must run before in-place cleanup"


def test_legacy_versions_do_not_bypass_current_snapshot_validation(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    _train(tmp_path, _values(tmp_path, ckpt, train_csv, val_csv, images, name="v1s"))
    snapshot = _snapshot(tmp_path / "v1s")
    legacy = copy.deepcopy(snapshot)
    legacy["training_snapshot_version"] = 1
    for key in ("lr_schedule_state", "numeric_mode", "augmentation_state"):
        legacy["fit"].pop(key)
    path = tmp_path / "v1s" / "legacy.pth"
    torch.save(legacy, path)
    from otuformer.downstream.classify.snapshots import prepare_resume

    values = _values(tmp_path, ckpt, train_csv, val_csv, images, name="v1s", max_epochs=2)
    values["lr_schedule"] = "warmup-cosine"
    with pytest.raises(ValueError, match="legacy versioned training snapshot"):
        prepare_resume(
            path, tmp_path / "v1s", values, frozenset({"lr_schedule"}),
            legacy["binding"],
        )


def test_online_training_uses_the_requested_device(tmp_path, monkeypatch):
    import torch

    import otuformer.downstream.classify.commands as commands_module

    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    calls = []
    import otuformer.utils.device as device_module

    real = device_module.resolve_device

    def spy(request):
        calls.append(request)
        return real(request)

    monkeypatch.setattr(device_module, "resolve_device", spy)
    _train(
        tmp_path,
        _values(
            tmp_path,
            ckpt,
            train_csv,
            val_csv,
            images,
            name="device",
            trainable_blocks=1,
            device="cpu",
        ),
    )
    assert calls, "the online path must resolve --device instead of assuming CPU"
    snapshot = _snapshot(tmp_path / "device")
    assert snapshot["fit"]["numeric_mode"] == "online-float32"
    assert snapshot["fit"]["backbone"]["cls_token"].device.type == "cpu"


def test_excessive_block_count_preserves_an_existing_output(tmp_path):
    from typer.testing import CliRunner

    from otuformer.cli.main import app

    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    sentinel = out_dir / "prior-result.txt"
    sentinel.write_text("keep me")
    result = CliRunner().invoke(
        app,
        [
            "downstream", "classify", "train",
            "--checkpoint", str(ckpt),
            "--input-images-dir", str(images),
            "--train-data", str(train_csv),
            "--val-data", str(val_csv),
            "--trainable-blocks", "13",
            "--out-dir", str(out_dir),
            "--overwrite",
        ],
    )
    assert result.exit_code != 0
    assert "trainable-blocks" in result.output
    assert sentinel.read_text() == "keep me"
    assert sorted(path.name for path in out_dir.iterdir()) == ["prior-result.txt"]


def test_interrupted_publication_is_rejected_and_recoverable(tmp_path, monkeypatch):
    import pathlib

    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    real_replace = pathlib.Path.replace
    state = {"fired": False}

    def crash_before_head(self, target):
        if pathlib.Path(target).name == HEAD_FILE and not state["fired"]:
            state["fired"] = True
            raise RuntimeError("injected crash between the encoder and head renames")
        return real_replace(self, target)

    monkeypatch.setattr(pathlib.Path, "replace", crash_before_head)
    with pytest.raises(RuntimeError, match="injected crash"):
        _train(
            tmp_path,
            _values(
                tmp_path,
                ckpt,
                train_csv,
                val_csv,
                images,
                name="crash",
                trainable_blocks=1,
            ),
        )
    crash_dir = tmp_path / "crash"
    assert (crash_dir / ENCODER_FILE).is_file()
    assert not (crash_dir / HEAD_FILE).exists()
    # The stale staging file is not a product and the training snapshot survives.
    assert (crash_dir / f"{HEAD_FILE}.part").is_file()
    assert (crash_dir / "head_latest.pth").is_file()

    # A missing head, or one bound to other encoder bytes, never loads.
    from otuformer.downstream.classify.features import prepare_encoder
    from otuformer.downstream.classify.head import FeatureIdentityMismatch, load_head

    prepared = prepare_encoder(
        crash_dir / ENCODER_FILE,
        branch="teacher",
        eval_transform="center-crop",
        model_name=MODEL,
        image_size=None,
    )
    with pytest.raises(FileNotFoundError):
        load_head(
            crash_dir / HEAD_FILE,
            feature_identity=prepared.identity,
            encoder_binding=prepared.binding,
        )
    foreign = tmp_path / "foreign.pth"
    _train(
        tmp_path,
        _values(tmp_path, ckpt, train_csv, val_csv, images, name="foreign", trainable_blocks=1),
    )
    import shutil

    shutil.copy(tmp_path / "foreign" / HEAD_FILE, crash_dir / HEAD_FILE)
    with pytest.raises(FeatureIdentityMismatch, match="encoder bytes"):
        load_head(
            crash_dir / HEAD_FILE,
            feature_identity=prepared.identity,
            encoder_binding=prepared.binding,
        )

    # Recovery: the verified training snapshot republishes a matched pair.
    resumed = _values(
        tmp_path,
        ckpt,
        train_csv,
        val_csv,
        images,
        name="recovered",
        max_epochs=2,
        trainable_blocks=1,
    )
    resumed["resume"] = str(crash_dir / "head_latest.pth")
    _train(tmp_path, resumed, frozenset({"max_epochs"}))
    recovered = tmp_path / "recovered"
    head = torch.load(recovered / HEAD_FILE, map_location="cpu", weights_only=True)
    import hashlib

    digest = hashlib.sha256((recovered / ENCODER_FILE).read_bytes()).hexdigest()
    assert head["encoder_binding"]["sha256"] == digest
    load_head(
        recovered / HEAD_FILE,
        feature_identity=prepare_encoder(
            recovered / ENCODER_FILE,
            branch="teacher",
            eval_transform="center-crop",
            model_name=MODEL,
            image_size=None,
        ).identity,
        encoder_binding={"sha256": digest, "format": head["encoder_binding"]["format"],
                         "selected_epoch": head["encoder_binding"]["selected_epoch"],
                         "run_id": head["encoder_binding"]["run_id"]},
    )
    assert not list(recovered.glob("*.part"))


def test_saved_lr_layout_is_checked_before_optimizer_loading(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    values = _values(
        tmp_path, ckpt, train_csv, val_csv, images, name="scope", trainable_blocks=1
    )
    _train(tmp_path, values)
    snapshot = _snapshot(tmp_path / "scope")
    ledger = snapshot["fit"]["lr_schedule_state"]
    assert [group["name"] for group in ledger["groups"]] == ["head", "backbone"]

    # Reorder the recorded backbone parameters: the saved scope no longer
    # describes the resolved trainable set.
    tampered = copy.deepcopy(snapshot)
    tampered["fit"]["lr_schedule_state"]["groups"][1]["parameter_names"].reverse()
    tampered["fit"]["lr_schedule_state"]["completed_updates"] = snapshot["fit"][
        "completed_steps"
    ]
    path = tmp_path / "tampered_scope.pth"
    torch.save(tampered, path)

    from otuformer.downstream.classify.operations import prepare

    resumed = _values(
        tmp_path,
        ckpt,
        train_csv,
        val_csv,
        images,
        name="scope",
        max_epochs=2,
        trainable_blocks=1,
    )
    resumed["resume"] = str(path)
    with pytest.raises(ValueError, match="trainable parameter set"):
        prepare("train", resumed, explicit=frozenset({"max_epochs"}))

    # A cursor/history disagreement is rejected too, before loading.
    cursor = copy.deepcopy(snapshot)
    cursor["fit"]["lr_schedule_state"]["completed_updates"] = 0
    torch.save(cursor, path)
    from otuformer.downstream.classify.snapshots import prepare_resume

    with pytest.raises(ValueError, match="LR cursor"):
        prepare_resume(path, tmp_path / "scope", resumed, frozenset({"max_epochs"}), snapshot["binding"])


def test_omitted_n_online_resume_inherits_the_saved_scope(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    _train(
        tmp_path,
        _values(tmp_path, ckpt, train_csv, val_csv, images, name="scope_inherit", trainable_blocks=1),
    )
    from otuformer.downstream.classify.operations import prepare

    # The CLI default N=0 is not an explicit request: the saved online scope and
    # numeric mode are inherited.
    resumed = _values(
        tmp_path,
        ckpt,
        train_csv,
        val_csv,
        images,
        name="scope_inherit",
        max_epochs=2,
        resume=str(tmp_path / "scope_inherit" / "head_latest.pth"),
    )
    prepared = prepare("train", resumed, explicit=frozenset({"max_epochs"}))
    assert prepared["_resume"]["settings"]["trainable_blocks"] == 1
    _train(tmp_path, resumed, frozenset({"max_epochs"}))
    latest = _snapshot(tmp_path / "scope_inherit")
    assert latest["fit"]["numeric_mode"] == "online-float32"
    assert "backbone" in latest["fit"]

    # An explicitly conflicting scope still fails before loading.
    conflict = _values(
        tmp_path,
        ckpt,
        train_csv,
        val_csv,
        images,
        name="scope_inherit",
        max_epochs=3,
        trainable_blocks=0,
        resume=str(tmp_path / "scope_inherit" / "head_latest.pth"),
    )
    with pytest.raises(ValueError, match="trainable-blocks"):
        prepare("train", conflict, explicit=frozenset({"max_epochs", "trainable_blocks"}))


def test_deployment_staging_is_validated_before_cleanup(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    # Fresh overwrite run: a symlinked encoder staging sibling must be refused
    # before the existing output directory is cleared.
    out_dir = tmp_path / "guarded"
    out_dir.mkdir()
    sentinel = out_dir / "prior-result.txt"
    sentinel.write_text("keep me")
    victim = tmp_path / "victim.pth"
    victim.write_text("keep me too")
    (out_dir / f"{ENCODER_FILE}.part").symlink_to(victim)

    from typer.testing import CliRunner

    from otuformer.cli.main import app

    result = CliRunner().invoke(
        app,
        [
            "downstream", "classify", "train",
            "--checkpoint", str(ckpt),
            "--input-images-dir", str(images),
            "--train-data", str(train_csv),
            "--val-data", str(val_csv),
            "--trainable-blocks", "1",
            "--out-dir", str(out_dir),
            "--overwrite",
        ],
    )
    assert result.exit_code != 0
    assert "symlink" in result.output
    assert sentinel.read_text() == "keep me"
    assert victim.read_text() == "keep me too"

    # In-place resume: the same guard must run before the published head is
    # deleted for the next epoch.
    _train(
        tmp_path,
        _values(tmp_path, ckpt, train_csv, val_csv, images, name="inplace", trainable_blocks=1),
    )
    inplace_dir = tmp_path / "inplace"
    published_head = inplace_dir / HEAD_FILE
    (inplace_dir / f"{HEAD_FILE}.part").symlink_to(victim)
    resumed = _values(
        tmp_path,
        ckpt,
        train_csv,
        val_csv,
        images,
        name="inplace",
        max_epochs=2,
        trainable_blocks=1,
        resume=str(inplace_dir / "head_latest.pth"),
    )
    from otuformer.downstream.classify.operations import prepare

    with pytest.raises(ValueError, match="symlink"):
        prepare("train", resumed, explicit=frozenset({"max_epochs"}))
    assert published_head.is_file()
    assert victim.read_text() == "keep me too"


def test_malformed_cursor_and_saved_controls_fail_before_mutation(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    _train(tmp_path, _values(tmp_path, ckpt, train_csv, val_csv, images, name="cursor"))
    snapshot = _snapshot(tmp_path / "cursor")
    from otuformer.downstream.classify.snapshots import prepare_resume

    resumed = _values(
        tmp_path, ckpt, train_csv, val_csv, images, name="cursor", max_epochs=2
    )

    def rejected(mutate, match):
        broken = copy.deepcopy(snapshot)
        mutate(broken)
        path = tmp_path / "broken.pth"
        torch.save(broken, path)
        with pytest.raises(ValueError, match=match):
            prepare_resume(
                path,
                tmp_path / "cursor",
                resumed,
                frozenset({"max_epochs"}),
                snapshot["binding"],
            )

    rejected(
        lambda s: s["fit"]["lr_schedule_state"].__setitem__(
            "completed_updates", 1.5
        ),
        "completed_updates",
    )
    rejected(
        lambda s: s["fit"]["lr_schedule_state"].__setitem__(
            "completed_updates", True
        ),
        "completed_updates",
    )
    rejected(
        lambda s: s["settings"].__setitem__("trainable_blocks", 1.5),
        "trainable_blocks",
    )
    rejected(
        lambda s: s["settings"].__setitem__("trainable_blocks", True),
        "trainable_blocks",
    )
    rejected(
        lambda s: s["settings"].__setitem__("lr_schedule", "exponential"),
        "lr_schedule",
    )
    rejected(
        lambda s: s["settings"].__setitem__("warmup_epochs", float("nan")),
        "warmup_epochs",
    )


def test_partial_or_mixed_readout_snapshot_group_is_rejected(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    _train(tmp_path, _values(tmp_path, ckpt, train_csv, val_csv, images, name="partial"))
    snapshot = _snapshot(tmp_path / "partial")
    path = tmp_path / "partial" / "head_latest.pth"
    resumed = _values(
        tmp_path, ckpt, train_csv, val_csv, images,
        name="partial_resume", max_epochs=2, resume=str(path),
    )
    from otuformer.downstream.classify.snapshots import prepare_resume

    non_readout = copy.deepcopy(snapshot)
    non_readout["fit"]["readout"] = {}
    torch.save(non_readout, path)
    with pytest.raises(ValueError, match="must not carry readout"):
        prepare_resume(path, tmp_path / "partial_resume", resumed, frozenset(), snapshot["binding"])

    readout_partial = copy.deepcopy(snapshot)
    readout_partial["settings"]["feature_layer_preset"] = "last4"
    readout_partial["settings"]["feature_aggregation"] = "mean"
    readout_partial["fit"].update(
        readout={}, best_readout={}, best_completed_steps=1,
    )
    torch.save(readout_partial, path)
    with pytest.raises(ValueError, match="complete readout fit group"):
        prepare_resume(path, tmp_path / "partial_resume", resumed, frozenset(), snapshot["binding"])
