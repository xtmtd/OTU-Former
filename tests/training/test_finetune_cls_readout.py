"""Finetune v2 global CLS readout tests (Task 6)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch

from tests.support.downstream import write_downstream_fixture

OTUF = str(Path(sys.executable).with_name("otuformer"))


def _run(*args: str):
    return subprocess.run([OTUF, *args], capture_output=True, text=True, check=False)


def _finetune(tmp_path: Path, out: Path, *extra: str, max_epochs: int = 1, resume: Path | None = None):
    paths = write_downstream_fixture(tmp_path) if not out.parent.exists() else write_downstream_fixture(tmp_path)
    args = [
        "finetune",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--train-data", str(paths["train"]),
        "--out-dir", str(out),
        "--device", "cpu", "--num-workers", "0",
        "--max-epochs", str(max_epochs), "--batch-size", "4",
        "--save-every-epochs", "1",
        "--trainable-blocks", "1",
        "--disable-embedding-metrics",
        *extra,
    ]
    if resume is not None:
        args += ["--resume", str(resume)]
    return _run(*args), paths


def test_v1_default_has_no_readout_artifact_or_contract_config(tmp_path):
    out = tmp_path / "ft_v1"
    result, _ = _finetune(tmp_path, out)
    assert result.returncode == 0, result.stderr[-2000:]
    checkpoint = torch.load(out / "finetune_epoch_0001.pth", map_location="cpu", weights_only=True)
    assert "readout_binding" not in checkpoint
    assert "cls_feature_contract" not in checkpoint["config"]
    assert not (out / "readouts").exists()


def test_v2_weighted_readout_writes_artifact_checkpoint_binding_and_optimizer_group(tmp_path):
    out = tmp_path / "ft_v2"
    result, _ = _finetune(
        tmp_path, out,
        "--feature-layer-preset", "last4",
        "--feature-aggregation", "weighted-sum",
        "--feature-patch-pool",
    )
    assert result.returncode == 0, result.stderr[-2500:]
    checkpoint = torch.load(out / "finetune_epoch_0001.pth", map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    assert config["cls_feature_schema_version"] == 2
    assert config["feature_layer_preset"] == "last4"
    assert config["feature_aggregation"] == "weighted-sum"
    assert config["feature_patch_pool"] is True
    assert config["optimizer_groups"] == "v2_readout_supcon" or config["optimizer_groups"] == "v2_readout_prototype"
    names = [
        name
        for group in config["lr_schedule_state"]["groups"]
        for name in group["parameter_names"]
    ]
    assert "readout.layer_weight_logits" in names
    assert checkpoint["readout_state_dict"]["layer_weight_logits"].shape == (4,)
    binding = checkpoint["readout_binding"]
    artifact_path = out / binding["artifact_path"]
    assert artifact_path.is_file()
    artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
    assert artifact["format"] == "otuformer.global-readout.v1"
    assert artifact["feature_contract"]["aggregation"] == "weighted-sum"
    assert artifact["fitted_state"]["layer_weight_logits"].shape == (4,)
    assert artifact["artifact_digest"] == binding["artifact_digest"]


def test_v2_fixed_aggregation_has_no_readout_group_but_binds_artifact(tmp_path):
    out = tmp_path / "ft_mean"
    result, _ = _finetune(
        tmp_path, out,
        "--feature-layer-preset", "last4",
        "--feature-aggregation", "mean",
    )
    assert result.returncode == 0, result.stderr[-2500:]
    checkpoint = torch.load(out / "finetune_epoch_0001.pth", map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    names = [
        name
        for group in config["lr_schedule_state"]["groups"]
        for name in group["parameter_names"]
    ]
    assert "readout.layer_weight_logits" not in names
    assert config["optimizer_groups"] in ("v080_supcon", "v080_prototype")
    assert checkpoint["readout_state_dict"] == {}
    artifact = torch.load(
        out / checkpoint["readout_binding"]["artifact_path"],
        map_location="cpu", weights_only=True,
    )
    assert "fitted_state" not in artifact


def test_v2_resume_restores_readout_and_rejects_contract_conflict(tmp_path):
    out = tmp_path / "ft_resume"
    result, paths = _finetune(
        tmp_path, out,
        "--feature-layer-preset", "last4",
        "--feature-aggregation", "weighted-sum",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    resumed = tmp_path / "ft_resume2"
    second = _run(
        "finetune",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--train-data", str(paths["train"]),
        "--out-dir", str(resumed),
        "--device", "cpu", "--num-workers", "0",
        "--max-epochs", "2", "--batch-size", "4",
        "--save-every-epochs", "1", "--trainable-blocks", "1",
        "--disable-embedding-metrics",
        "--resume", str(out / "finetune_latest.pth"),
    )
    assert second.returncode == 0, second.stderr[-2500:]
    checkpoint = torch.load(resumed / "finetune_latest.pth", map_location="cpu", weights_only=True)
    assert checkpoint["config"]["feature_aggregation"] == "weighted-sum"
    assert checkpoint["readout_binding"]["artifact_digest"] != ""
    conflict = _run(
        "finetune",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--train-data", str(paths["train"]),
        "--out-dir", str(tmp_path / "ft_conflict"),
        "--device", "cpu", "--num-workers", "0",
        "--max-epochs", "2", "--batch-size", "4",
        "--trainable-blocks", "1", "--disable-embedding-metrics",
        "--resume", str(out / "finetune_latest.pth"),
        "--feature-layer-preset", "last4",
        "--feature-aggregation", "mean",
    )
    assert conflict.returncode != 0


def test_v2_rejects_embeddings_or_invalid_combinations(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    out = tmp_path / "bad"
    invalid = _run(
        "finetune",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--train-data", str(paths["train"]),
        "--out-dir", str(out),
        "--device", "cpu", "--num-workers", "0",
        "--max-epochs", "1", "--disable-embedding-metrics",
        "--trainable-blocks", "1",
        "--feature-layer-preset", "last",
        "--feature-aggregation", "mean",
    )
    assert invalid.returncode != 0
    assert not out.exists()
