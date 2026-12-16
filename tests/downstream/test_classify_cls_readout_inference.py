"""Classify readout inference validation tests."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import torch

from tests.support.downstream import write_downstream_fixture

OTUF = str(Path(sys.executable).with_name("otuformer"))


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([OTUF, *args], capture_output=True, text=True, check=False)


def _train(tmp_path: Path) -> tuple[dict, Path]:
    paths = write_downstream_fixture(tmp_path)
    out = tmp_path / "run"
    result = _run(
        "downstream", "classify", "train",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--train-data", str(paths["train"]),
        "--val-data", str(paths["val"]),
        "--out-dir", str(out),
        "--device", "cpu", "--num-workers", "0",
        "--max-epochs", "1", "--batch-size", "4",
        "--feature-layer-preset", "last4",
        "--feature-aggregation", "weighted-sum",
        "--feature-patch-pool",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return paths, out


def test_predict_and_calibrate_work_from_moved_complete_run(tmp_path):
    paths, out = _train(tmp_path)
    moved = tmp_path / "moved"
    shutil.move(str(out), str(moved))
    predict = _run(
        "downstream", "classify", "predict",
        "--head", str(moved / "head.pth"),
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--input-data", str(paths["test"]),
        "--out-dir", str(tmp_path / "pred"),
        "--device", "cpu", "--num-workers", "0",
    )
    assert predict.returncode == 0, predict.stderr[-2000:]
    assert (tmp_path / "pred" / "predictions.csv").is_file()
    calibrate = _run(
        "downstream", "classify", "calibrate",
        "--head", str(moved / "head.pth"),
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--known-data", str(paths["val"]),
        "--score-method", "max-softmax",
        "--max-known-frr", "0.34",
        "--out-dir", str(tmp_path / "cal"),
        "--device", "cpu", "--num-workers", "0",
    )
    assert calibrate.returncode == 0, calibrate.stderr[-2000:]
    assert (tmp_path / "cal" / "calibration.json").is_file()


def test_retrieve_and_knn_headless_use_fused_artifact(tmp_path):
    paths, out = _train(tmp_path)
    artifact = next((out / "readouts").glob("readout_*e0001_*.pth"))
    retrieve = _run(
        "downstream", "classify", "retrieve",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--gallery-data", str(paths["val"]),
        "--query-data", str(paths["query"]),
        "--readout-artifact", str(artifact),
        "--top-k", "2",
        "--out-dir", str(tmp_path / "ret"),
        "--device", "cpu", "--num-workers", "0",
    )
    assert retrieve.returncode == 0, retrieve.stderr[-2000:]
    ranking = (tmp_path / "ret" / "ranking.csv").read_text(encoding="utf-8")
    assert "query_id" in ranking
    knn = _run(
        "downstream", "classify", "knn",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--gallery-data", str(paths["val"]),
        "--query-data", str(paths["query"]),
        "--readout-artifact", str(artifact),
        "--k", "2",
        "--out-dir", str(tmp_path / "knn"),
        "--device", "cpu", "--num-workers", "0",
    )
    assert knn.returncode == 0, knn.stderr[-2000:]
    assert (tmp_path / "knn" / "predictions.csv").is_file()


def test_readout_inference_fails_closed_on_missing_or_wrong_artifact(tmp_path):
    paths, out = _train(tmp_path)
    moved_head = tmp_path / "lonely" / "head.pth"
    moved_head.parent.mkdir()
    shutil.copyfile(out / "head.pth", moved_head)
    missing = _run(
        "downstream", "classify", "predict",
        "--head", str(moved_head),
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--input-data", str(paths["test"]),
        "--out-dir", str(tmp_path / "pred_missing"),
        "--device", "cpu", "--num-workers", "0",
    )
    assert missing.returncode == 2
    assert not (tmp_path / "pred_missing").exists()

    # A readout head with embeddings input is rejected before output mutation.
    embeddings = _run(
        "downstream", "classify", "predict",
        "--head", str(out / "head.pth"),
        "--embeddings", str(paths["test_features"]),
        "--feature-id", "f",
        "--input-data", str(paths["test"]),
        "--out-dir", str(tmp_path / "pred_emb"),
        "--device", "cpu", "--num-workers", "0",
    )
    assert embeddings.returncode == 2
    assert not (tmp_path / "pred_emb").exists()

    # A missing headless artifact is rejected.
    retrieve = _run(
        "downstream", "classify", "retrieve",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--gallery-data", str(paths["val"]),
        "--query-data", str(paths["query"]),
        "--readout-artifact", str(tmp_path / "missing.pth"),
        "--out-dir", str(tmp_path / "ret_bad"),
        "--device", "cpu", "--num-workers", "0",
    )
    assert retrieve.returncode == 2
    assert not (tmp_path / "ret_bad").exists()

    # Corrupted artifact content fails closed too.
    corrupted_run = tmp_path / "corrupt_run"
    shutil.copytree(out, corrupted_run)
    artifact = next((corrupted_run / "readouts").glob("readout_*e0001_*.pth"))
    payload = torch.load(artifact, map_location="cpu", weights_only=True)
    payload["artifact_digest"] = "0" * 64
    torch.save(payload, artifact)
    bad = _run(
        "downstream", "classify", "predict",
        "--head", str(corrupted_run / "head.pth"),
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--input-data", str(paths["test"]),
        "--out-dir", str(tmp_path / "pred_bad"),
        "--device", "cpu", "--num-workers", "0",
    )
    assert bad.returncode == 2
    assert not (tmp_path / "pred_bad").exists()
