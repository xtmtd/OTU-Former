"""End-to-end acceptance coverage for the global CLS readout plan (Task 9)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.support.downstream import write_downstream_fixture

OTUF = str(Path(sys.executable).with_name("otuformer"))


def _run(*args: str):
    return subprocess.run([OTUF, *args], capture_output=True, text=True, check=False)


def _train_classify(paths, out, *extra):
    result = _run(
        "downstream", "classify", "train",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--train-data", str(paths["train"]),
        "--val-data", str(paths["val"]),
        "--out-dir", str(out),
        "--device", "cpu", "--num-workers", "0",
        "--max-epochs", "1", "--batch-size", "4",
        *extra,
    )
    assert result.returncode == 0, result.stderr[-2500:]
    return result


def test_default_final_cls_and_explicit_last_are_identical(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    for name, extra in (("default", ()), ("explicit", ("--feature-layer-preset", "last"))):
        out = tmp_path / name
        _train_classify(paths, out, *extra)
        head = torch.load(out / "head.pth", map_location="cpu", weights_only=True)
        assert "format_version" not in head
        assert "readout_binding" not in head
        assert not (out / "readouts").exists()
        snapshot = torch.load(out / "head_latest.pth", map_location="cpu", weights_only=True)
        assert "training_snapshot_version" not in snapshot
        assert snapshot["settings"]["feature_layer_preset"] is None
        assert snapshot["settings"]["feature_aggregation"] is None
        assert snapshot["settings"]["feature_patch_pool"] is False
        assert not any(name in snapshot["fit"] for name in (
            "readout", "best_readout", "readout_binding", "best_readout_binding",
            "source_cache_identity", "best_completed_steps",
        ))
        if name == "default":
            baseline = head["feature_identity"]
        else:
            assert head["feature_identity"] == baseline


def test_depth4_presets_keep_distinct_identity_and_depth3_fails(monkeypatch):
    from otuformer.vision import features as feature_module
    from otuformer.vision.features import (
        ClsFeatureContract,
        RepresentationSpec,
        cls_feature_contract_sha256,
        resolve_cls_readout_choice,
        resolve_cls_readout_contract,
    )
    from otuformer.vision.model import OTUFormerEncoder

    encoder = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224",
        out_dim=8,
        pretrained=False,
        img_size=32,
    )
    contract = resolve_cls_readout_contract(
        encoder,
        32,
        resolve_cls_readout_choice("last4", "mean", False),
        normalization={"mean": [], "std": [], "space": "unspecified"},
        model_identity={},
    )
    layers = tuple(
        replace(contract.layers[0], path=f"blocks.{index}", block_index=index)
        for index in range(4)
    )
    last4 = replace(
        contract,
        layers=layers,
        source_preset="last4",
        representations=(
            RepresentationSpec(
                id="mean",
                sources=("blocks.0", "blocks.1", "blocks.2", "blocks.3"),
                channels=192,
                grid_hw=None,
            ),
        ),
    )
    distributed = replace(last4, source_preset="distributed4")
    assert last4.layer_paths == distributed.layer_paths
    assert cls_feature_contract_sha256(last4) != cls_feature_contract_sha256(distributed)
    monkeypatch.setattr(feature_module, "_blocks", lambda backbone: (object(),) * 3)
    with pytest.raises(ValueError, match="at least 4"):
        resolve_cls_readout_contract(
            encoder,
            32,
            resolve_cls_readout_choice("distributed4", "mean", False),
            normalization={"mean": [], "std": [], "space": "unspecified"},
            model_identity={},
        )


def test_cls_plus_patch_support_and_gradients():
    from PIL import Image
    from otuformer.vision.cls_readout import (
        ClsReadout,
        capture_cls_readout_sources,
    )
    from otuformer.vision.features import (
        resolve_cls_readout_choice,
        resolve_cls_readout_contract,
    )
    from otuformer.vision.geometry import (
        build_eval_view,
        patch_support_weights,
    )
    from otuformer.vision.model import OTUFormerEncoder

    encoder = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224",
        out_dim=8,
        pretrained=False,
        img_size=32,
    )
    contract = resolve_cls_readout_contract(
        encoder,
        32,
        resolve_cls_readout_choice("last4", "weighted-sum", True),
        normalization={"mean": [], "std": [], "space": "unspecified"},
        model_identity={},
    )
    image = Image.new("RGB", (48, 32), color=(120, 90, 60))
    tensor, trace = build_eval_view(image, name="whole-specimen-pad", size=32)
    support_np = patch_support_weights(trace, grid_hw=(2, 2), patch_hw=(16, 16))
    support = torch.from_numpy(support_np).unsqueeze(0)
    images = tensor.unsqueeze(0)
    sources = capture_cls_readout_sources(
        encoder, contract, images, patch_support=support
    )
    readout = ClsReadout(contract)
    fused = readout(sources)
    assert fused.shape == (1, 384)
    assert bool((support_np >= 0).all()) and bool((support_np <= 1).all())
    assert not np.array_equal(support_np, np.ones((2, 2), dtype=np.float32))
    fused.square().sum().backward()
    assert readout.layer_weight_logits.grad is not None
    assert any(
        p.grad is not None and bool(p.grad.abs().sum() > 0)
        for p in encoder.backbone.norm.parameters()
    )
    assert any(
        p.grad is not None and bool(p.grad.abs().sum() > 0)
        for p in encoder.backbone.blocks[8].parameters()
    )


def test_frozen_cache_vs_trainable_reencode_across_resume(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    frozen = tmp_path / "frozen"
    _train_classify(
        paths, frozen,
        "--feature-layer-preset", "last4",
        "--feature-aggregation", "weighted-sum",
        "--save-every-epochs", "1",
    )
    snap = torch.load(frozen / "head_latest.pth", map_location="cpu", weights_only=True)
    assert "training_snapshot_version" not in snap
    cache_identity = snap["fit"]["source_cache_identity"]
    assert cache_identity["ordered_sources"] == [
        "blocks.8", "blocks.9", "blocks.10", "blocks.11"
    ]
    assert "sources" not in cache_identity and "tensors" not in cache_identity
    frozen_resumed = tmp_path / "frozen_resumed"
    result = _run(
        "downstream", "classify", "train",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--train-data", str(paths["train"]),
        "--val-data", str(paths["val"]),
        "--out-dir", str(frozen_resumed),
        "--device", "cpu", "--num-workers", "0",
        "--max-epochs", "2", "--batch-size", "4",
        "--resume", str(frozen / "head_latest.pth"),
    )
    assert result.returncode == 0, result.stderr[-2500:]
    snap2 = torch.load(frozen_resumed / "head_latest.pth", map_location="cpu", weights_only=True)
    assert snap2["fit"]["source_cache_identity"]["contract_sha256"] == cache_identity["contract_sha256"]

    online = tmp_path / "online"
    _train_classify(
        paths, online,
        "--feature-layer-preset", "last4",
        "--feature-aggregation", "mean",
        "--trainable-blocks", "1",
        "--backbone-learning-rate", "0.0001",
        "--save-every-epochs", "1",
    )
    online_snap = torch.load(online / "head_latest.pth", map_location="cpu", weights_only=True)
    assert "training_snapshot_version" not in online_snap
    assert online_snap["fit"]["backbone"] and online_snap["fit"]["best_backbone"]
    online_resumed = tmp_path / "online_resumed"
    resumed = _run(
        "downstream", "classify", "train",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--train-data", str(paths["train"]),
        "--val-data", str(paths["val"]),
        "--out-dir", str(online_resumed),
        "--device", "cpu", "--num-workers", "0",
        "--max-epochs", "2", "--batch-size", "4",
        "--resume", str(online / "head_latest.pth"),
    )
    assert resumed.returncode == 0, resumed.stderr[-2500:]
    resumed_snap = torch.load(online_resumed / "head_latest.pth", map_location="cpu", weights_only=True)
    assert resumed_snap["fit"]["backbone"] and resumed_snap["fit"]["best_backbone"]


def test_classify_v2_journey_and_headless_retrieval(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    run = tmp_path / "run"
    _train_classify(
        paths, run,
        "--feature-layer-preset", "last4",
        "--feature-aggregation", "weighted-sum",
        "--feature-patch-pool",
    )
    moved = tmp_path / "moved"
    shutil.move(str(run), str(moved))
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
    artifact = next((moved / "readouts").glob("readout_*e0001_*.pth"))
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
    assert (tmp_path / "ret" / "ranking.csv").is_file()
    # Missing artifact on a copied run fails closed.
    broken = tmp_path / "broken"
    shutil.copytree(moved, broken)
    next((broken / "readouts").glob("readout_*.pth")).unlink()
    bad = _run(
        "downstream", "classify", "predict",
        "--head", str(broken / "head.pth"),
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--input-data", str(paths["test"]),
        "--out-dir", str(tmp_path / "pred_bad"),
        "--device", "cpu", "--num-workers", "0",
    )
    assert bad.returncode != 0
    assert not (tmp_path / "pred_bad" / "predictions.csv").exists()


def test_finetune_v2_save_resume_and_extraction(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    out = tmp_path / "ft"
    first = _run(
        "finetune",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--train-data", str(paths["train"]),
        "--out-dir", str(out),
        "--device", "cpu", "--num-workers", "0",
        "--max-epochs", "1", "--batch-size", "4",
        "--save-every-epochs", "1", "--trainable-blocks", "1",
        "--disable-embedding-metrics",
        "--feature-layer-preset", "last4",
        "--feature-aggregation", "weighted-sum",
        "--feature-patch-pool",
    )
    assert first.returncode == 0, first.stderr[-2500:]
    ckpt = torch.load(out / "finetune_epoch_0001.pth", map_location="cpu", weights_only=False)
    artifact = out / ckpt["readout_binding"]["artifact_path"]
    assert artifact.is_file()
    resumed = tmp_path / "ft2"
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
    latest = torch.load(resumed / "finetune_latest.pth", map_location="cpu", weights_only=False)
    latest_artifact = resumed / latest["readout_binding"]["artifact_path"]
    ext = tmp_path / "extract"
    result = _run(
        "extract",
        "--checkpoint", str(resumed / "finetune_latest.pth"),
        "--input-images-dir", str(paths["images"]),
        "--readout-artifact", str(latest_artifact),
        "--extract-size", "32",
        "--out-dir", str(ext),
        "--device", "cpu", "--num-workers", "0",
    )
    assert result.returncode == 0, result.stderr[-2500:]
    assert (ext / "fused_readout.csv").is_file()
    header = (ext / "fused_readout.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.count("dim_") == 384


def test_onnx_v2_roundtrip_and_parity(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    weighted_run = tmp_path / "weighted"
    _train_classify(
        paths, weighted_run,
        "--feature-layer-preset", "last4",
        "--feature-aggregation", "weighted-sum",
        "--feature-patch-pool",
    )
    weighted_art = next((weighted_run / "readouts").glob("readout_*e0001_*.pth"))
    export_w = tmp_path / "export_w"
    result = _run(
        "export",
        "--checkpoint", str(paths["checkpoint"]),
        "--readout-artifact", str(weighted_art),
        "--out-dir", str(export_w),
        "--overwrite",
    )
    assert result.returncode == 0, result.stderr[-2500:]
    from otuformer.vision.export import read_cls_readout_onnx_contract

    validated = read_cls_readout_onnx_contract(export_w / "encoder.onnx")
    assert validated["contract"].aggregation == "weighted-sum"
    assert validated["artifact"].fitted_state["layer_weight_logits"].shape == (4,)
    sidecar = export_w / validated["binding"]["artifact_path"]
    assert sidecar.read_bytes() == weighted_art.read_bytes()
    report = json.loads((export_w / "export_report.json").read_text())
    assert set(report["batch_validation"]) == {"batch_1", "batch_2"}

    mean_run = tmp_path / "mean"
    _train_classify(
        paths, mean_run,
        "--feature-layer-preset", "last4",
        "--feature-aggregation", "mean",
    )
    mean_art = next((mean_run / "readouts").glob("readout_*e0001_*.pth"))
    export_m = tmp_path / "export_m"
    result = _run(
        "export",
        "--checkpoint", str(paths["checkpoint"]),
        "--readout-artifact", str(mean_art),
        "--out-dir", str(export_m),
        "--overwrite",
    )
    assert result.returncode == 0, result.stderr[-2500:]
    validated_m = read_cls_readout_onnx_contract(export_m / "encoder.onnx")
    assert validated_m["artifact"].fitted_state == {}
    proto = __import__("onnx").load(str(export_m / "encoder.onnx"), load_external_data=False)
    assert "otuformer_cls_layer_weight_logits" not in {
        item.name for item in proto.graph.initializer
    }
