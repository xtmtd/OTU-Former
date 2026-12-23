"""Task 7 crash-point and checksum atomicity tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from otuformer.downstream.detect import snapshots
from otuformer.downstream.detect.model_io import load_detection_snapshot
from otuformer.downstream.detect.snapshots import (
    publish_detection_training_pair,
    recover_detection_training_pair,
)

from tests.downstream.detect.test_model_io import expected_construction, make_snapshot


def test_interrupted_pair_write_recovers_only_owned_generation(tmp_path, monkeypatch):
    snap = make_snapshot(epoch=2)
    out_dir = tmp_path / "out"
    original = snapshots.atomic_bytes
    state = {"failed": False}
    def faulty(path, data):
        target = Path(path)
        if not state["failed"] and target.name == "head.pth" and target.parent == out_dir:
            state["failed"] = True
            raise OSError("injected head.pth failure")
        return original(path, data)
    monkeypatch.setattr(snapshots, "atomic_bytes", faulty)
    with pytest.raises(OSError, match="injected"):
        publish_detection_training_pair(out_dir, snap, snap["best_head"])
    assert state["failed"]
    marker = json.loads((out_dir / "training_pair.json").read_text())
    assert marker["status"] == "writing"
    # Interrupted generation is not loadable until explicit recovery.
    monkeypatch.setattr(snapshots, "atomic_bytes", original)
    with pytest.raises(ValueError, match="incomplete"):
        load_detection_snapshot(
            out_dir / "head_latest.pth", expected=expected_construction(snap), out_dir=out_dir
        )
    recovered = recover_detection_training_pair(out_dir)
    assert recovered is not None and recovered["status"] == "complete"
    loaded = load_detection_snapshot(
        out_dir / "head_latest.pth", expected=expected_construction(snap), out_dir=out_dir
    )
    assert loaded["run_id"] == snap["run_id"]
    assert (out_dir / "snapshots" / "head_epoch-0002.pth").is_file()


def test_completed_pair_checksum_tamper_rejected(tmp_path):
    snap = make_snapshot()
    out_dir = tmp_path / "out"
    publish_detection_training_pair(out_dir, snap, snap["best_head"])
    head_path = out_dir / "head.pth"
    bytes_value = bytearray(head_path.read_bytes())
    bytes_value[-1] ^= 1
    head_path.write_bytes(bytes_value)
    with pytest.raises(ValueError, match="checksum"):
        load_detection_snapshot(
            out_dir / "head_latest.pth", expected=expected_construction(snap), out_dir=out_dir
        )
    with pytest.raises(ValueError, match="checksum"):
        recover_detection_training_pair(out_dir)


def test_marker_and_periodic_names_exact(tmp_path):
    snap = make_snapshot(epoch=3)
    out_dir = tmp_path / "out"
    publish_detection_training_pair(out_dir, snap, snap["best_head"])
    assert sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file()) == [
        "head.pth", "head_latest.pth", "snapshots/head_epoch-0003.pth", "training_pair.json"
    ]
    assert json.loads((out_dir / "training_pair.json").read_text())["generation"] == 1
