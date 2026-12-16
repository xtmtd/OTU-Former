"""Classify global CLS readout training tests."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import torch

from tests.support.downstream import write_downstream_fixture

OTUF = str(Path(sys.executable).with_name("otuformer"))


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [OTUF, *args], capture_output=True, text=True, check=False
    )


def _train(root: Path, out: Path, *extra: str, checkpoint: Path | None = None, images: Path | None = None, train: Path | None = None, val: Path | None = None):
    paths = write_downstream_fixture(root) if checkpoint is None else None
    checkpoint = checkpoint or paths["checkpoint"]
    images = images or paths["images"]
    train = train or paths["train"]
    val = val or paths["val"]
    return _run(
        "downstream", "classify", "train",
        "--checkpoint", str(checkpoint),
        "--input-images-dir", str(images),
        "--train-data", str(train),
        "--val-data", str(val),
        "--out-dir", str(out),
        "--device", "cpu", "--num-workers", "0",
        "--max-epochs", "1", "--batch-size", "4",
        "--save-every-epochs", "1",
        *extra,
    )


def test_readout_train_writes_bound_head_snapshot_and_artifact(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    out = tmp_path / "run"
    result = _train(
        tmp_path, out,
        "--feature-layer-preset", "last4",
        "--feature-aggregation", "weighted-sum",
        "--feature-patch-pool",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    payload = torch.load(out / "head.pth", map_location="cpu", weights_only=True)
    assert "format_version" not in payload
    binding = payload["readout_binding"]
    assert binding["format"] == "otuformer.global-readout"
    artifact_path = out / binding["artifact_path"]
    assert artifact_path.is_file()
    artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
    assert "cls_feature_schema_version" not in artifact["feature_contract"]
    assert artifact["feature_contract"]["source_preset"] == "last4"
    assert artifact["feature_contract"]["aggregation"] == "weighted-sum"
    assert "patch_pool" in artifact["feature_contract"]
    assert artifact["fitted_state"]["layer_weight_logits"].shape == (4,)
    assert artifact["artifact_digest"] == binding["artifact_digest"]
    assert "cls_feature_schema_version" not in payload["feature_identity"]
    assert payload["feature_identity"]["width"] == 384
    assert payload["feature_identity"]["readout_descriptor"] == "cls-patch-concat"

    snapshot = torch.load(out / "head_latest.pth", map_location="cpu", weights_only=True)
    assert "training_snapshot_version" not in snapshot
    fit = snapshot["fit"]
    for field in (
        "readout", "best_readout", "best_completed_steps",
        "readout_binding", "best_readout_binding", "source_cache_identity",
    ):
        assert field in fit
    assert fit["readout"]["layer_weight_logits"].shape == (4,)
    assert fit["readout_binding"]["feature_contract_sha256"] == binding["feature_contract_sha256"]
    assert fit["source_cache_identity"]["contract_sha256"] == binding["feature_contract_sha256"]
    assert fit["best_readout_binding"]["artifact_digest"] != ""
    assert snapshot["settings"]["feature_layer_preset"] == "last4"
    assert snapshot["settings"]["feature_aggregation"] == "weighted-sum"
    assert snapshot["settings"]["feature_patch_pool"] is True


def test_fixed_aggregation_writes_artifact_without_fitted_state(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    out = tmp_path / "run"
    result = _train(
        tmp_path, out,
        "--feature-layer-preset", "last4",
        "--feature-aggregation", "mean",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    payload = torch.load(out / "head.pth", map_location="cpu", weights_only=True)
    assert "format_version" not in payload
    artifact = torch.load(
        out / payload["readout_binding"]["artifact_path"],
        map_location="cpu", weights_only=True,
    )
    assert "fitted_state" not in artifact
    assert artifact["fitted_state_sha256"] == hashlib.sha256(b"").hexdigest()
    assert payload["feature_identity"]["readout_descriptor"] == "mean"
    snapshot = torch.load(out / "head_latest.pth", map_location="cpu", weights_only=True)
    assert snapshot["fit"]["readout"] == {}


def test_default_final_cls_and_explicit_last_create_no_readout_artifact(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    for index, extra in enumerate(((), ("--feature-layer-preset", "last"))):
        out = tmp_path / f"v1_{index}"
        result = _train(tmp_path, out, *extra)
        assert result.returncode == 0, result.stderr[-2000:]
        payload = torch.load(out / "head.pth", map_location="cpu", weights_only=True)
        assert "format_version" not in payload
        assert "readout_binding" not in payload
        assert not (out / "readouts").exists()
        snapshot = torch.load(out / "head_latest.pth", map_location="cpu", weights_only=True)
        assert "training_snapshot_version" not in snapshot
        assert snapshot["settings"]["feature_layer_preset"] is None
        assert snapshot["settings"]["feature_aggregation"] is None
        assert snapshot["settings"]["feature_patch_pool"] is False


def test_invalid_readout_combinations_and_embeddings_are_rejected(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    cases = [
        ("--feature-layer-preset", "last", "--feature-aggregation", "mean"),
        ("--feature-layer-preset", "last4", "--feature-aggregation", "per-layer"),
        ("--feature-layer-preset", "last4"),
        ("--feature-layer-preset", "last4", "--feature-aggregation", "mean", "--embeddings", str(paths["train_features"]), "--feature-id", "f"),
    ]
    for index, extra in enumerate(cases):
        out = tmp_path / f"bad_{index}"
        result = _train(tmp_path, out, *extra)
        assert result.returncode == 2, (extra, result.stderr[-1000:])
        assert not out.exists()


def test_readout_resume_restores_readout_and_rejects_conflict(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    out = tmp_path / "run"
    first = _train(
        tmp_path, out,
        "--feature-layer-preset", "last4",
        "--feature-aggregation", "weighted-sum",
    )
    assert first.returncode == 0, first.stderr[-1500:]
    resumed = tmp_path / "resumed"
    result = _run(
        "downstream", "classify", "train",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--train-data", str(paths["train"]),
        "--val-data", str(paths["val"]),
        "--out-dir", str(resumed),
        "--device", "cpu", "--num-workers", "0",
        "--max-epochs", "2", "--batch-size", "4",
        "--resume", str(out / "head_latest.pth"),
    )
    assert result.returncode == 0, result.stderr[-2000:]
    snapshot = torch.load(resumed / "head_latest.pth", map_location="cpu", weights_only=True)
    assert "training_snapshot_version" not in snapshot
    assert snapshot["settings"]["feature_aggregation"] == "weighted-sum"
    conflict = _run(
        "downstream", "classify", "train",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--train-data", str(paths["train"]),
        "--val-data", str(paths["val"]),
        "--out-dir", str(tmp_path / "conflict"),
        "--device", "cpu", "--num-workers", "0",
        "--max-epochs", "2", "--batch-size", "4",
        "--resume", str(out / "head_latest.pth"),
        "--feature-layer-preset", "distributed4",
        "--feature-aggregation", "mean",
    )
    assert conflict.returncode == 2
    assert not (tmp_path / "conflict").exists()


def test_default_final_cls_resume_accepts_equivalent_explicit_last_per_layer(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    cases = (
        (
            "explicit",
            ("--feature-layer-preset", "last", "--feature-aggregation", "per-layer"),
            ("--feature-layer-preset", "last", "--feature-aggregation", "per-layer"),
        ),
        (
            "omitted_to_explicit",
            (),
            ("--feature-layer-preset", "last", "--feature-aggregation", "per-layer"),
        ),
    )
    for name, fresh_extra, resume_extra in cases:
        out = tmp_path / name
        first = _train(
            tmp_path,
            out,
            *fresh_extra,
            checkpoint=paths["checkpoint"],
            images=paths["images"],
            train=paths["train"],
            val=paths["val"],
        )
        assert first.returncode == 0, first.stderr[-2000:]
        snapshot = torch.load(
            out / "head_latest.pth", map_location="cpu", weights_only=True
        )
        assert snapshot["settings"]["feature_layer_preset"] is None
        assert snapshot["settings"]["feature_aggregation"] is None
        assert snapshot["settings"]["feature_patch_pool"] is False
        assert not (out / "readouts").exists()

        resumed = tmp_path / f"{name}_resumed"
        result = _run(
            "downstream", "classify", "train",
            "--checkpoint", str(paths["checkpoint"]),
            "--input-images-dir", str(paths["images"]),
            "--train-data", str(paths["train"]),
            "--val-data", str(paths["val"]),
            "--out-dir", str(resumed),
            "--device", "cpu", "--num-workers", "0",
            "--max-epochs", "2", "--batch-size", "4",
            "--resume", str(out / "head_latest.pth"),
            *resume_extra,
        )
        assert result.returncode == 0, result.stderr[-2000:]
        resumed_snapshot = torch.load(
            resumed / "head_latest.pth", map_location="cpu", weights_only=True
        )
        assert resumed_snapshot["settings"]["feature_layer_preset"] is None
        assert resumed_snapshot["settings"]["feature_aggregation"] is None
        assert resumed_snapshot["settings"]["feature_patch_pool"] is False
        assert not (resumed / "readouts").exists()
        head = torch.load(resumed / "head.pth", map_location="cpu", weights_only=True)
        assert "readout_binding" not in head
        assert "format_version" not in head
