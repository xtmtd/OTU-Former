"""Task 10 user-facing tiny offline CLI acceptance gates."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from otuformer.downstream.detect import snapshots
from otuformer.downstream.detect.recovery import open_detection_predictions

from otuformer.downstream.detect.artifacts import DetectionProductWriter
from otuformer.downstream.detect.records import (
    CategoryMap, DetectionPrediction, DetectionRow,
)

from tests.downstream.detect.cli_helpers import (
    dataset, evaluate_args, invoke, predict_args, train_args, write_spatial_cache,
)


def _assert_complete_products(fit: Path, product: Path, evaluation: Path):
    assert (fit / "head.pth").is_file()
    assert (fit / "training_pair.json").is_file()
    assert (fit / "logs" / "epoch_metrics.detect.csv").is_file()
    assert (fit / "logs" / "training_curves_detect.pdf").is_file()
    loaded = open_detection_predictions(product)
    assert loaded["manifest"]["status"] == "complete"
    assert sorted(loaded["manifest"]["requested_keys"]) == ["c.png", "e.png"]
    assert json.loads((evaluation / "evaluation.json").read_text())["status"] == "complete"


def test_tiny_cli_both_content_modes_online_and_negative(tmp_path):
    data = dataset(tmp_path / "data")
    for content in (True, False):
        fit = tmp_path / f"fit-{content}"
        extra = ["--max-epochs", "1"] + ([] if content else ["--learn-query-content", "false"])
        result = invoke(train_args(data, fit, extra=extra))
        assert result.exit_code == 0, result.output
        product = tmp_path / f"pred-{content}"
        result = invoke(predict_args(data, fit / "head.pth", product))
        assert result.exit_code == 0, result.output
        evaluation = tmp_path / f"eval-{content}"
        result = invoke(evaluate_args(data, product, evaluation))
        assert result.exit_code == 0, result.output
        _assert_complete_products(fit, product, evaluation)
        snapshot = torch.load(fit / "head_latest.pth", map_location="cpu", weights_only=False)
        assert snapshot["recipe"]["learn_query_content"] is content
        assert any(row["image_key"] == "e.png" for row in snapshot["binding"]["val"])


def test_tiny_cli_compatible_spatial_cache_train_predict_evaluate(tmp_path):
    data = dataset(tmp_path / "data")
    cache = write_spatial_cache(data, tmp_path / "cache")
    fit = tmp_path / "cache-fit"
    args = train_args(data, fit, checkpoint=False, extra=[
        "--spatial-input", str(cache), "--max-epochs", "1",
    ])
    result = invoke(args)
    assert result.exit_code == 0, result.output
    product = tmp_path / "cache-pred"
    args = predict_args(data, fit / "head.pth", product, checkpoint=False, extra=[
        "--spatial-input", str(cache),
    ])
    result = invoke(args)
    assert result.exit_code == 0, result.output
    evaluation = tmp_path / "cache-eval"
    result = invoke(evaluate_args(data, product, evaluation))
    assert result.exit_code == 0, result.output
    _assert_complete_products(fit, product, evaluation)


def test_tiny_cli_resume_after_interrupted_pair_publication(tmp_path, monkeypatch):
    data = dataset(tmp_path / "data")
    fit = tmp_path / "fit"
    args = train_args(data, fit, extra=["--max-epochs", "2"], save_every=10)
    original = snapshots._publish_finals
    calls = {"count": 0}

    def fail_first(*positional, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("interrupted pair publication")
        return original(*positional, **kwargs)

    monkeypatch.setattr(snapshots, "_publish_finals", fail_first)
    result = invoke(args)
    assert result.exit_code != 0
    assert json.loads((fit / "training_pair.json").read_text())["status"] == "writing"
    assert not list(fit.glob("head_epoch_*.pth"))
    monkeypatch.setattr(snapshots, "_publish_finals", original)
    result = invoke(args + ["--resume", str(fit / "head_latest.pth")])
    assert result.exit_code == 0, result.output
    snapshot = torch.load(fit / "head_latest.pth", map_location="cpu", weights_only=False)
    assert snapshot["cursor"]["epoch"] == 2
    assert len(snapshot["history"]) == 2
    assert (fit / "logs" / "epoch_metrics.detect.csv").read_text().count("2,") >= 1
    log = (fit / "logs" / "downstream-detect-train.log").read_text(encoding="utf-8")
    assert "[Resume]" in log and "[Error] interrupted pair publication" not in log
    assert json.loads((fit / "training_pair.json").read_text())["status"] == "complete"
    assert not list(fit.glob("head_epoch_*.pth"))
    # Resume construction/binding mismatch must fail before log/output mutation.
    sentinel = fit / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    log_before = (fit / "logs" / "downstream-detect-train.log").read_bytes()
    head_before = (fit / "head_latest.pth").read_bytes()
    mismatch_args = train_args(data, fit, extra=["--max-epochs", "3"], save_every=10)
    result = invoke(mismatch_args + ["--resume", str(fit / "head_latest.pth")])
    assert result.exit_code == 2
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert (fit / "logs" / "downstream-detect-train.log").read_bytes() == log_before
    assert (fit / "head_latest.pth").read_bytes() == head_before
    assert json.loads((fit / "training_pair.json").read_text())["status"] == "complete"


def test_tiny_cli_tta_prediction_manifest_and_resume_guard(tmp_path):
    data = dataset(tmp_path / "data")
    fit = tmp_path / "fit"
    result = invoke(train_args(data, fit, extra=["--max-epochs", "1"]))
    assert result.exit_code == 0, result.output
    product = tmp_path / "tta"
    result = invoke(predict_args(
        data, fit / "head.pth", product,
        extra=["--tta-scales", "80", "--save-overlay", "color"],
    ))
    assert result.exit_code == 0, result.output
    loaded = open_detection_predictions(product)
    assert loaded["manifest"]["request"]["scale_count"] == 2
    assert loaded["manifest"]["request"]["tta_scales"] == [80]
    # Base-size duplicate is rejected before output activation.
    bad = tmp_path / "bad-tta"
    result = invoke(predict_args(
        data, fit / "head.pth", bad, extra=["--tta-scales", "64"],
    ))
    assert result.exit_code == 2
    assert not bad.exists()


def test_tiny_cli_tuned_head_binding_and_tta_restores_same_suffix(tmp_path, monkeypatch):
    import hashlib
    from otuformer.data.provenance import canonical_digest
    from otuformer.downstream.detect import runtime

    data = dataset(tmp_path / "data")
    fit = tmp_path / "fit"
    result = invoke(train_args(
        data, fit, extra=["--max-epochs", "1", "--trainable-blocks", "1"],
    ))
    assert result.exit_code == 0, result.output
    head = torch.load(fit / "head.pth", map_location="cpu", weights_only=False)
    checkpoint_sha = hashlib.sha256(data["checkpoint"].read_bytes()).hexdigest()
    binding = head["encoder_binding"]
    model_identity = head["feature_contract"]["model_identity"]
    assert binding["base_checkpoint_sha256"] == checkpoint_sha
    assert binding["base_checkpoint_sha256"] == model_identity["checkpoint_sha256"]
    assert binding["branch"] == "teacher"
    assert binding["architecture_sha256"] == canonical_digest(model_identity)
    assert binding["base_checkpoint_sha256"] != "0" * 64
    assert binding["architecture_sha256"] != "0" * 64
    assert binding["tuned_parameter_names"]
    assert all(name.startswith("blocks.0.") for name in binding["tuned_parameter_names"])
    snapshot = torch.load(fit / "head_latest.pth", map_location="cpu", weights_only=False)
    assert snapshot["encoder_binding"] == binding

    original = runtime._apply_encoder_binding_to_source
    restored = []

    def spy(source, payload, fusion_recipe, plan):
        tuned = original(source, payload, fusion_recipe, plan)
        restored.append({
            name: parameter.detach().cpu().clone()
            for name, parameter in tuned.items()
        })
        return tuned

    monkeypatch.setattr(runtime, "_apply_encoder_binding_to_source", spy)
    product = tmp_path / "tta"
    result = invoke(predict_args(
        data, fit / "head.pth", product,
        extra=["--tta-scales", "80"],
    ))
    assert result.exit_code == 0, result.output
    assert len(restored) == 2  # base 64px and extra 80px sources
    expected = head["tuned_backbone_state"]
    for state in restored:
        assert set(state) == set(expected)
        for name in expected:
            assert torch.equal(state[name], expected[name]), name
    assert set(restored[0]) == set(restored[1])
    for name in expected:
        assert torch.equal(restored[0][name], restored[1][name]), name
    assert open_detection_predictions(product)["manifest"]["request"]["scale_count"] == 2


def test_predict_overlay_failure_keeps_product_valid_and_resume_retries(tmp_path, monkeypatch):
    from otuformer.downstream.detect.artifacts import DetectionProductWriter

    data = dataset(tmp_path / "data")
    fit = tmp_path / "fit"
    result = invoke(train_args(data, fit, extra=["--max-epochs", "1"]))
    assert result.exit_code == 0, result.output
    product = tmp_path / "pred"
    original = DetectionProductWriter.write_exports
    calls = {"count": 0}

    def fail_first(self, prediction, rgb):
        calls["count"] += 1
        if calls["count"] == 1:
            raise OSError("simulated overlay failure")
        return original(self, prediction, rgb)

    monkeypatch.setattr(DetectionProductWriter, "write_exports", fail_first)
    args = predict_args(data, fit / "head.pth", product, extra=["--save-overlay", "color"])
    result = invoke(args)
    assert result.exit_code == 1, result.output
    assert "detect predict: partial" in result.output
    loaded = open_detection_predictions(product)
    assert loaded["manifest"]["status"] == "partial"
    assert loaded["manifest"]["counts"]["failed"] == 1
    assert set(loaded["predictions"]) == {"e.png"}
    failed_key = loaded["manifest"]["failures"][0]["image_key"]
    assert failed_key == "c.png"
    partial_log = (product / "logs" / "downstream-detect-predict.log").read_text(encoding="utf-8")
    assert "[Warning] Detect predict: 1 of 2 image(s) failed" in partial_log
    assert "c.png: simulated overlay failure" in partial_log
    assert "[Stage] partial" in partial_log
    assert "[Stage] completed" not in partial_log
    assert not any(
        entry["path"].startswith("predictions/") and failed_key in entry["path"]
        for entry in loaded["manifest"]["files"]
    )
    monkeypatch.setattr(DetectionProductWriter, "write_exports", original)
    result = invoke(args + ["--resume"])
    assert result.exit_code == 0, result.output
    assert "detect predict: complete" in result.output
    complete = open_detection_predictions(product)
    assert complete["manifest"]["status"] == "complete"
    assert set(complete["predictions"]) == {"c.png", "e.png"}
    assert len(list((product / "overlay").glob("*.png"))) == 2


def test_train_geometry_preflight_preserves_sentinel_on_infeasible_capacity(tmp_path):
    data = dataset(tmp_path / "data")
    fit = tmp_path / "fit"
    fit.mkdir()
    sentinel = fit / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    result = invoke(train_args(
        data, fit,
        extra=["--overwrite", "--max-epochs", "1", "--one-to-many-queries", "1500"],
        num_queries=300,
    ))
    assert result.exit_code == 2
    assert "preflight" in result.output
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert not (fit / "logs").exists()
    assert not (fit / "training_pair.json").exists()


def test_evaluate_mismatched_truth_preserves_sentinel_before_report_cleanup(tmp_path):
    data = dataset(tmp_path / "data")
    product = tmp_path / "product"
    rows = (
        DetectionRow(
            image_key="c.png", image_ref="c.png", path=data["images"] / "c.png",
            width=64, height=48, image_sha256="a" * 64, image_snapshot=None,
            coco_image_id=3, annotations=(), identity={},
        ),
        DetectionRow(
            image_key="e.png", image_ref="e.png", path=data["images"] / "e.png",
            width=64, height=48, image_sha256="b" * 64, image_snapshot=None,
            coco_image_id=5, annotations=(), identity={},
        ),
    )
    writer = DetectionProductWriter(
        product,
        binding={"requested_keys": ["c.png", "e.png"]},
        rows=rows,
        categories=CategoryMap(("Head",), (7,)),
        request={"min_score": 0.001, "max_detections": 100},
        model_sha256="d" * 64,
    )
    for key in ("c.png", "e.png"):
        writer.write_numeric(DetectionPrediction(
            image_key=key,
            boxes_xywh=torch.zeros((0, 4), dtype=torch.float32).numpy(),
            scores=torch.zeros((0,), dtype=torch.float32).numpy(),
            class_indices=torch.zeros((0,), dtype=torch.int64).numpy(),
            order=(), clipped=torch.zeros((0,), dtype=torch.bool).numpy(),
        ))
    writer.finalize("complete", [])
    evaluation = tmp_path / "eval"
    evaluation.mkdir()
    sentinel = evaluation / "report.pdf"
    sentinel.write_bytes(b"old-report")
    args = evaluate_args(data, product, evaluation, extra=["--overwrite"])
    truth_flag = args.index("--truth-data")
    args[truth_flag + 1] = str(data["train_csv"])
    result = invoke(args)
    assert result.exit_code == 2
    assert sentinel.read_bytes() == b"old-report"
    assert not (evaluation / "logs").exists()
    assert not (evaluation / "evaluation.json").exists()
