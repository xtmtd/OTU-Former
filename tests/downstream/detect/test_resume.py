"""Task 7 paired resume/roundtrip tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from otuformer.downstream.detect.model_io import (
    load_detection_head,
    load_detection_snapshot,
)
from otuformer.downstream.detect.snapshots import (
    DetectionPersistence,
    publish_detection_training_pair,
    recover_detection_training_pair,
)

from tests.downstream.detect.test_model_io import (
    expected_construction,
    make_head,
    make_snapshot,
)


def test_snapshot_roundtrip_restores_live_ema_not_best_live(tmp_path):
    for content in (True, False):
        for tuned in (False, True):
            snap = make_snapshot(content=content, tuned=tuned, epoch=2)
            head = snap["best_head"]
            out_dir = tmp_path / f"run-{content}-{tuned}"
            publish_detection_training_pair(out_dir, snap, head)
            marker = json.loads((out_dir / "training_pair.json").read_text())
            assert set(marker) == {
                "artifact_type", "run_id", "status", "generation",
                "snapshot_sha256", "head_sha256",
            }
            assert marker["artifact_type"] == "detection-training-pair"
            assert marker["status"] == "complete" and marker["generation"] == 1
            assert (out_dir / "head.pth").is_file()
            assert (out_dir / "head_latest.pth").is_file()
            assert (out_dir / "snapshots" / "head_epoch-0002.pth").is_file()
            loaded = load_detection_snapshot(
                out_dir / "head_latest.pth", expected=expected_construction(snap), out_dir=out_dir
            )
            torch.testing.assert_close(loaded["live_state"]["class_heads.0.bias"], snap["live_state"]["class_heads.0.bias"])
            torch.testing.assert_close(
                loaded["ema_state"]["model_state"]["class_heads.0.bias"],
                snap["ema_state"]["model_state"]["class_heads.0.bias"],
            )
            torch.testing.assert_close(
                loaded["best_head"]["model_state"]["class_heads.0.bias"],
                head["model_state"]["class_heads.0.bias"],
            )
            assert not torch.allclose(
                loaded["ema_state"]["model_state"]["class_heads.0.bias"],
                loaded["best_head"]["model_state"]["class_heads.0.bias"],
            )
            head_loaded = load_detection_head(out_dir / "head.pth", expected=expected_construction(snap))
            assert head_loaded["identity"] == head["identity"]
            persistence = DetectionPersistence(out_dir)
            loaded2 = persistence.load_detection_snapshot(
                out_dir / "head_latest.pth", expected=expected_construction(snap)
            )
            assert loaded2["run_id"] == snap["run_id"]


def test_persistence_hooks_publish_paired_and_second_generation(tmp_path):
    persistence = DetectionPersistence(tmp_path / "out")
    snap1 = make_snapshot(epoch=2)
    snap1 = {**snap1, "cursor": {**snap1["cursor"], "epoch": 2}}
    # rebuild identity after changing cursor
    from otuformer.downstream.detect.model_io import snapshot_identity
    snap1["identity"] = snapshot_identity(snap1)
    persistence.save_live_snapshot({"snapshot": snap1, "head": snap1["best_head"]})
    first = json.loads((tmp_path / "out" / "training_pair.json").read_text())
    assert first["generation"] == 1
    path = persistence.publish_selected_head({"snapshot": snap1, "head": snap1["best_head"]})
    assert path == tmp_path / "out" / "head.pth"
    marker = json.loads((tmp_path / "out" / "training_pair.json").read_text())
    assert marker["generation"] == 2 and marker["status"] == "complete"
    recovered = recover_detection_training_pair(tmp_path / "out")
    assert recovered is not None and recovered["status"] == "complete"


def test_wrong_run_ownership_and_incomplete_marker_rejected(tmp_path):
    out_dir = tmp_path / "out"
    snap = make_snapshot()
    publish_detection_training_pair(out_dir, snap, snap["best_head"])
    other = make_snapshot()
    other["run_id"] = "run-2"
    other["binding"]["run_id"] = "run-2"
    from otuformer.downstream.detect.model_io import snapshot_identity
    other["identity"] = snapshot_identity(other)
    with pytest.raises(ValueError, match="another run"):
        publish_detection_training_pair(out_dir, other, other["best_head"])
    marker_path = out_dir / "training_pair.json"
    marker = json.loads(marker_path.read_text())
    marker["status"] = "writing"
    marker_path.write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="incomplete"):
        load_detection_snapshot(
            out_dir / "head_latest.pth", expected=expected_construction(snap), out_dir=out_dir
        )
