"""Fused-readout extraction tests (Task 7)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from tests.support.downstream import write_downstream_fixture

OTUF = str(Path(sys.executable).with_name("otuformer"))


def _run(*args: str):
    return subprocess.run([OTUF, *args], capture_output=True, text=True, check=False)


def _train_and_artifact(tmp_path: Path):
    paths = write_downstream_fixture(tmp_path)
    run = tmp_path / "run"
    result = _run(
        "downstream", "classify", "train",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--train-data", str(paths["train"]),
        "--val-data", str(paths["val"]),
        "--out-dir", str(run),
        "--device", "cpu", "--num-workers", "0",
        "--max-epochs", "1", "--batch-size", "4",
        "--feature-layer-preset", "last4",
        "--feature-aggregation", "weighted-sum",
        "--feature-patch-pool",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    artifact = next((run / "readouts").glob("readout_*e0001_*.pth"))
    return paths, artifact


def test_extract_checkpoint_v2_writes_fused_readout_and_provenance(tmp_path):
    paths, artifact = _train_and_artifact(tmp_path)
    out = tmp_path / "fused"
    result = _run(
        "extract",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--readout-artifact", str(artifact),
        "--extract-size", "32",
        "--out-dir", str(out),
        "--device", "cpu", "--num-workers", "0",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    frame = pd.read_csv(out / "fused_readout.csv")
    assert list(frame.columns[:1]) == ["id"]
    assert frame.shape[1] == 385  # id + 384 fused channels
    assert len(frame) == 15
    import json

    record = json.loads((out / "run_provenance.json").read_text())
    text = json.dumps(record)
    assert "fused-readout" in text
    assert "weighted-sum" in text
    assert "readout_artifact_digest" in text


def test_extract_v2_rejects_wrong_artifact_before_output(tmp_path):
    paths, artifact = _train_and_artifact(tmp_path)
    # A different checkpoint with another SHA cannot satisfy the artifact context.
    other = tmp_path / "other.ckpt"
    shutil.copyfile(paths["checkpoint"], other)
    payload = __import__("torch").load(other, map_location="cpu", weights_only=False)
    payload["config"]["note"] = "mutated"
    __import__("torch").save(payload, other)
    out = tmp_path / "bad"
    result = _run(
        "extract",
        "--checkpoint", str(other),
        "--input-images-dir", str(paths["images"]),
        "--readout-artifact", str(artifact),
        "--extract-size", "32",
        "--out-dir", str(out),
        "--device", "cpu", "--num-workers", "0",
    )
    assert result.returncode != 0
    assert not (out / "fused_readout.csv").exists()
    # Missing artifact only fails before writing extraction output.
    bad = tmp_path / "bad2"
    missing = _run(
        "extract",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--readout-artifact", str(tmp_path / "missing.pth"),
        "--out-dir", str(bad),
        "--device", "cpu", "--num-workers", "0",
    )
    assert missing.returncode != 0
    assert not (bad / "fused_readout.csv").exists()


def test_extract_v2_rejects_explicit_feature_controls(tmp_path):
    paths, artifact = _train_and_artifact(tmp_path)
    out = tmp_path / "bad"
    result = _run(
        "extract",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--readout-artifact", str(artifact),
        "--feature-layers", "blocks.11",
        "--extract-size", "32",
        "--out-dir", str(out),
        "--device", "cpu", "--num-workers", "0",
    )
    assert result.returncode != 0
    assert not (out / "fused_readout.csv").exists()


def test_extract_v1_legacy_path_unchanged(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    out = tmp_path / "legacy"
    result = _run(
        "extract",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--extract-size", "32",
        "--out-dir", str(out),
        "--device", "cpu", "--num-workers", "0",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert (out / "embeddings.csv").is_file()
    assert not (out / "fused_readout.csv").exists()


def test_onnx_current_readout_graph_dispatches_without_feature_flags_or_artifact(tmp_path):
    paths, artifact = _train_and_artifact(tmp_path)
    exported = tmp_path / "exported"
    result = _run(
        "export",
        "--checkpoint", str(paths["checkpoint"]),
        "--readout-artifact", str(artifact),
        "--out-dir", str(exported),
        "--overwrite",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    out = tmp_path / "onnx_fused"
    result = _run(
        "extract",
        "--onnx-path", str(exported / "encoder.onnx"),
        "--input-images-dir", str(paths["images"]),
        "--extract-size", "32",
        "--out-dir", str(out),
        "--device", "cpu", "--num-workers", "0",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    frame = pd.read_csv(out / "fused_readout.csv")
    assert frame.shape == (15, 385)
