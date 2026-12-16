"""Segment resume: snapshot identity, marker binding and trajectory replay."""

from __future__ import annotations

import pytest


def test_auto_epoch_pair_recovers_previous_commit_after_marker_interruption(tmp_path, monkeypatch):
    import torch
    import pytest
    from otuformer.downstream.segment import snapshots

    from tests.downstream.segment.support.segment_formats import (
        make_segment_snapshot,
    )

    out = tmp_path / "fit"
    out.mkdir()
    state = make_segment_snapshot(
        run_id="test-run",
        epoch=1,
        execution={
            "version": 1,
            "mode": "auto-spatial-cache",
            "product_id": "test-product",
        },
    )
    snapshots.publish_training_pair(out, state)
    original = snapshots.write_run_marker
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("between latest and marker")
    monkeypatch.setattr(snapshots, "write_run_marker", interrupted)
    with pytest.raises(KeyboardInterrupt):
        snapshots.publish_training_pair(out, {**state, "epoch": 2})
    recovered = snapshots.read_training_pair(out)
    assert recovered["epoch"] == 1
    monkeypatch.setattr(snapshots, "write_run_marker", original)
    snapshots.repair_training_pair(out)
    assert snapshots.read_training_pair(out)["epoch"] == 1
    assert snapshots.read_run_marker(out)["latest_epoch"] == 1



@pytest.mark.parametrize("damage", ["latest", "previous", "marker"])
def test_auto_interrupted_pair_refuses_unexplained_damage(tmp_path, monkeypatch, damage):
    from otuformer.downstream.segment import snapshots
    from tests.downstream.segment.support.segment_formats import (
        make_segment_snapshot,
    )

    out = tmp_path / "fit"
    out.mkdir()
    state = make_segment_snapshot(run_id="run", epoch=1)
    snapshots.publish_training_pair(out, state)
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt()
    monkeypatch.setattr(snapshots, "write_run_marker", interrupted)
    with pytest.raises(KeyboardInterrupt):
        snapshots.publish_training_pair(out, {**state, "epoch": 2})
    target = out / {"latest": "head_latest.pth", "previous": ".head_previous.pth", "marker": "run_marker.json"}[damage]
    target.write_bytes(b"{}" if damage == "marker" else b"damaged")
    before = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    with pytest.raises(ValueError):
        snapshots.read_training_pair(out)
    assert before == {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}


import json
from pathlib import Path

import numpy as np
import torch

from otuformer.downstream.segment.head import fit_head, load_head
from otuformer.downstream.segment.inputs import load_supervision
from otuformer.downstream.segment.snapshots import SNAPSHOT_FORMAT

from tests.downstream.segment.support.segment_head import _FakeSource, _training_fixture

def test_resume_is_verified_against_a_renamed_or_mismatched_snapshot(tmp_path):
    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    source = _FakeSource()
    settings = {
        "learning_rate": 0.01,
        "weight_decay": 0.0,
        "max_epochs": 1,
        "seed": 3,
        "batch_size": 2,
        "save_every_epochs": 1,
        "augmentation": "none",
        "long_tail": "none",
        "lr_schedule": "constant",
    }
    result = fit_head(source, train, val, out_dir=tmp_path / "fit", settings=settings)
    latest = Path(result["latest"])
    copied = tmp_path / "fit" / "copied_latest.pth"
    copied.write_bytes(latest.read_bytes())
    # An internally complete snapshot renamed to head_latest.pth is refused: the
    # marker binds the exact bytes of the actual latest epoch.
    renamed = tmp_path / "other"
    renamed.mkdir()
    (renamed / "head_latest.pth").write_bytes(copied.read_bytes())
    with pytest.raises(ValueError, match="run marker"):
        fit_head(
            source,
            train,
            val,
            out_dir=renamed,
            settings={**settings, "max_epochs": 2},
            resume=renamed / "head_latest.pth",
        )
    with pytest.raises(ValueError, match="snapshot"):
        fit_head(
            source,
            train,
            val,
            out_dir=tmp_path / "fit",
            settings={**settings, "max_epochs": 2},
            resume=tmp_path / "fit" / "missing.pth",
        )


def test_resume_replays_the_uninterrupted_trajectory(tmp_path):
    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    settings = {
        "learning_rate": 0.02,
        "weight_decay": 0.01,
        "max_epochs": 3,
        "seed": 11,
        "batch_size": 1,
        "save_every_epochs": 1,
        "augmentation": "none",
        "long_tail": "none",
        "lr_schedule": "warmup-cosine",
        "warmup_epochs": 1.0,
    }
    straight = fit_head(
        _FakeSource(), train, val, out_dir=tmp_path / "straight", settings=settings
    )
    partial = fit_head(
        _FakeSource(),
        train,
        val,
        out_dir=tmp_path / "partial",
        settings={**settings, "max_epochs": 1},
    )
    resumed = fit_head(
        _FakeSource(),
        train,
        val,
        out_dir=tmp_path / "partial",
        settings=settings,
        resume=Path(partial["latest"]),
    )
    assert resumed["best_epoch"] == straight["best_epoch"]
    assert [row["lr"] for row in resumed["history"]] == [
        row["lr"] for row in straight["history"]
    ]
    straight_meta = torch.load(straight["head"], weights_only=True)
    resumed_meta = torch.load(resumed["head"], weights_only=True)
    for key, value in straight_meta["head"].items():
        torch.testing.assert_close(value, resumed_meta["head"][key], rtol=0, atol=0)




def test_snapshot_payloads_load_with_restricted_loading_and_reproduce_rng(tmp_path):
    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    source = _FakeSource()
    result = fit_head(
        source,
        train,
        val,
        out_dir=tmp_path / "fit",
        settings={
            "learning_rate": 0.01,
            "max_epochs": 2,
            "seed": 5,
            "batch_size": 1,
            "save_every_epochs": 1,
            "augmentation": "none",
            "long_tail": "none",
            "lr_schedule": "constant",
        },
    )
    latest = torch.load(result["latest"], weights_only=True)
    assert latest["format"] == SNAPSHOT_FORMAT
    for artifact in (result["head"], result["latest"], str(tmp_path / "fit" / "head_epoch_0001.pth")):
        payload = torch.load(artifact, weights_only=True)
        assert isinstance(payload, dict)
    # The recorded NumPy generator state reproduces the next draw exactly.
    first = np.random.default_rng()
    first.bit_generator.state = latest["numpy_rng"]
    second = np.random.default_rng()
    second.bit_generator.state = latest["numpy_rng"]
    assert first.random() == second.random()
    torch.manual_seed(0)
    torch.set_rng_state(latest["torch_rng"])
    left = torch.rand(4)
    torch.set_rng_state(latest["torch_rng"])
    right = torch.rand(4)
    assert torch.equal(left, right)
    marker = json.loads((tmp_path / "fit" / "run_marker.json").read_text())
    assert marker["latest_epoch"] == 2


def test_managed_write_symlink_escape_is_refused(tmp_path):
    from otuformer.downstream.segment.snapshots import require_managed_path

    out = tmp_path / "run"
    out.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (out / "logs").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        require_managed_path(out / "logs" / "history.csv", out)
    with pytest.raises(ValueError, match="outside"):
        require_managed_path(tmp_path / "elsewhere.pth", out)


def test_real_tiny_training_smoke_with_device_auto(tmp_path):
    from otuformer.downstream.segment.features import prepare_source
    from tests.spatial.support.helpers import write_checkpoint

    root, coco, training, validation = _training_fixture(tmp_path)
    checkpoint = write_checkpoint(tmp_path / "model.pt", image_size=32)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    with prepare_source(
        checkpoint=checkpoint,
        branch="teacher",
        extract_size=32,
        device="auto",
        purpose="semantic",
    ) as source:
        result = fit_head(
            source,
            train,
            val,
            out_dir=tmp_path / "fit",
            settings={
                "learning_rate": 0.01,
                "max_epochs": 1,
                "seed": 2,
                "batch_size": 1,
                "save_every_epochs": 1,
                "augmentation": "none",
                "long_tail": "none",
                "lr_schedule": "constant",
            },
        )
        head, schema, metadata = load_head(
            Path(result["head"]), expected_feature=source.identity
        )
    assert metadata["network_size"] == 32
    assert schema == train.schema
    assert result["updates"] == 2  # two rows, batch size one


def test_train_and_validation_must_be_disjoint(tmp_path):
    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    settings = {
        "learning_rate": 0.01,
        "max_epochs": 1,
        "batch_size": 1,
        "save_every_epochs": 1,
        "augmentation": "none",
        "long_tail": "none",
        "lr_schedule": "constant",
    }
    with pytest.raises(ValueError, match="share image key"):
        fit_head(_FakeSource(), train, train, out_dir=tmp_path / "fit", settings=settings)


def test_native_224_checkpoint_fits_at_448_and_only_predicts_there(tmp_path):
    from otuformer.downstream.segment.features import prepare_source
    from tests.spatial.support.helpers import write_checkpoint

    root, coco, training, validation = _training_fixture(tmp_path)
    checkpoint = write_checkpoint(tmp_path / "model.pt", image_size=224)
    one, other = training, validation
    # Two distinct images: train on a.png, validate on b.png.
    import csv

    def _single(path: Path, name: str) -> Path:
        rows = list(csv.reader(path.read_text().splitlines()))
        path.write_text("\n".join([",".join(rows[0]), ",".join([name, "complete"])]) + "\n")
        return path

    train_csv = _single(one, "a.png")
    val_csv = _single(other, "b.png")
    train = load_supervision(train_csv, coco_instances=coco, image_root=root)
    val = load_supervision(val_csv, coco_instances=coco, image_root=root)
    with prepare_source(
        checkpoint=checkpoint,
        branch="teacher",
        extract_size=448,
        device="cpu",
        purpose="semantic",
    ) as source:
        result = fit_head(
            source,
            train,
            val,
            out_dir=tmp_path / "fit448",
            settings={
                "learning_rate": 0.01,
                "max_epochs": 1,
                "batch_size": 1,
                "save_every_epochs": 1,
                "augmentation": "none",
                "long_tail": "none",
                "lr_schedule": "constant",
            },
        )
        assert source.network_size == 448
        head, _schema, metadata = load_head(
            Path(result["head"]), expected_feature=source.identity
        )
        assert metadata["network_size"] == 448
        with pytest.raises(ValueError, match="input_hw"):
            load_head(
                Path(result["head"]),
                expected_feature={**source.identity, "input_hw": [224, 224]},
            )
        assert head.in_channels > 0
