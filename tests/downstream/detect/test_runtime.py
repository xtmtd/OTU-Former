"""Task 10 detection runtime validation and safety tests."""

from __future__ import annotations

import pytest

from otuformer.downstream.detect.runtime import validate_detect_request


def test_validate_request_rejects_conflicts_and_preserves_required():
    with pytest.raises(ValueError, match="out-dir"):
        validate_detect_request("train", {})
    train = {
        "train_data": "t.csv", "val_data": "v.csv", "coco_instances": "c.json",
        "checkpoint": "m.pth", "input_images_dir": "images", "out_dir": "out",
    }
    values = validate_detect_request("train", train)
    assert values["detection_level_policy"] == "selected"
    assert values["augmentation"] == "none"
    assert values["long_tail"] == "none"
    parsed = validate_detect_request(
        "train", {**train, "learn_query_content": "false", "lr_schedule": "warmup-cosine"}
    )
    assert parsed["learn_query_content"] is False
    assert parsed["lr_schedule"] == "cosine"
    with pytest.raises(ValueError, match="true or false"):
        validate_detect_request("train", {**train, "learn_query_content": "maybe"})
    with pytest.raises(ValueError, match="exactly one feature source"):
        validate_detect_request("train", {**train, "spatial_input": "cache"})
    with pytest.raises(ValueError, match="fixed spatial inputs"):
        validate_detect_request(
            "train", {k: v for k, v in train.items() if k not in ("checkpoint", "input_images_dir")}
            | {"spatial_input": "cache", "augmentation": "conservative"},
            explicit_options=frozenset({"augmentation"}),
        )
    with pytest.raises(ValueError, match="requires an online"):
        validate_detect_request(
            "train", {k: v for k, v in train.items() if k not in ("checkpoint", "input_images_dir")}
            | {"spatial_input": "cache", "trainable_blocks": 1},
        )
    with pytest.raises(ValueError, match="CB-DRW fraction"):
        validate_detect_request(
            "train", {**train, "drw_start_fraction": 0.3},
            explicit_options=frozenset({"drw_start_fraction"}),
        )
    predict = {
        "head": "head.pth", "checkpoint": "m.pth",
        "input_images_dir": "images", "out_dir": "out",
    }
    with pytest.raises(ValueError, match="nms-iou"):
        validate_detect_request(
            "predict", {**predict, "nms_iou": 0.6},
            explicit_options=frozenset({"nms_iou"}),
        )
    with pytest.raises(ValueError, match="fixed spatial inputs"):
        validate_detect_request(
            "predict",
            {k: v for k, v in predict.items() if k != "checkpoint"}
            | {"spatial_input": "cache", "tta_scales": (96,)},
        )
    evaluate = {
        "predictions": "pred", "truth_data": "truth.csv",
        "coco_instances": "c.json", "out_dir": "out",
    }
    with pytest.raises(ValueError, match="strictly ascending"):
        validate_detect_request("evaluate", {**evaluate, "max_dets": (10, 10, 100)})
    with pytest.raises(ValueError, match="must not exceed"):
        validate_detect_request("evaluate", {**evaluate, "max_detections": 5})


def test_runtime_device_resolution_allows_accelerators_and_refuses_missing(monkeypatch):
    import torch

    from otuformer.downstream.detect import runtime
    from otuformer.utils import device as device_module

    resolved = {
        "auto": torch.device("mps"),
        "cpu": torch.device("cpu"),
        "mps": torch.device("mps"),
        "cuda": torch.device("cpu"),
    }
    monkeypatch.setattr(device_module, "resolve_device", lambda requested: resolved[requested])
    assert runtime._resolve_device("auto", needs_encoder=True) == "mps"
    assert runtime._resolve_device("cpu", needs_encoder=False) == "cpu"
    assert runtime._resolve_device("mps", needs_encoder=True) == "mps"
    with pytest.raises(ValueError, match="unavailable"):
        runtime._resolve_device("cuda", needs_encoder=True)


def test_predict_and_evaluate_offline_require_no_model_options():
    with pytest.raises(ValueError, match="required"):
        validate_detect_request("predict", {"out_dir": "out"})
    result = validate_detect_request("evaluate", {
        "predictions": "pred", "truth_data": "truth.csv",
        "coco_instances": "c.json", "out_dir": "out",
    })
    assert "device" not in result
    assert "checkpoint" not in result


def test_fit_num_workers_reaches_training_and_validation_preparation(tmp_path):
    from otuformer.downstream.detect import training
    from tests.downstream.detect.test_training import (
        RecordingMetrics, RecordingPersistence, make_rows, make_settings,
        make_source, fusion_recipe,
    )
    from otuformer.downstream.detect.records import CategoryMap, DetectionSelection

    rows = make_rows()
    categories = CategoryMap(("Head", "Pronotum"), (7, 9))
    train = DetectionSelection(tuple(rows), categories, {"fold": "train"})
    val = DetectionSelection((rows[0],), categories, {"fold": "val"})
    source = make_source(rows)
    seen = []
    original = training.prepare_detection_features

    def spy(*args, **kwargs):
        seen.append(kwargs.get("num_workers"))
        return original(*args, **kwargs)

    training.prepare_detection_features = spy
    try:
        training.fit_detection(
            train, val, source,
            settings=make_settings(source, max_epochs=1, num_workers=2),
            out_dir=tmp_path / "out", persistence=RecordingPersistence(),
            metrics=RecordingMetrics(),
        )
    finally:
        training.prepare_detection_features = original
    assert seen and all(value == 2 for value in seen)


def test_training_geometry_preflight_streams_rows_without_grad(tmp_path, monkeypatch):
    from otuformer.downstream.detect import features
    from tests.downstream.detect.cli_helpers import dataset, invoke, train_args

    data = dataset(tmp_path / "data")
    original = features.prepare_detection_features
    calls = []

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append({
            "rows": len(args[1]),
            "grad_fns": [
                tensor.grad_fn is not None
                for row_levels in result for level in row_levels
                for tensor in (level.tensor,)
            ],
            "requires_grad": [
                bool(tensor.requires_grad)
                for row_levels in result for level in row_levels
                for tensor in (level.tensor,)
            ],
        })
        return result

    monkeypatch.setattr(features, "prepare_detection_features", spy)
    result = invoke(train_args(data, tmp_path / "fit", extra=["--max-epochs", "1"]))
    assert result.exit_code == 0, result.output
    assert [call["rows"] for call in calls] == [1, 1, 1]
    assert all(
        not any(call["grad_fns"]) and not any(call["requires_grad"])
        for call in calls
    )


def test_train_extract_size_propagates_to_spatial_source(tmp_path, monkeypatch):
    from otuformer.downstream.detect import runtime
    from tests.downstream.detect.cli_helpers import dataset, invoke, train_args

    data = dataset(tmp_path / "data")
    seen = []
    original = runtime._source_kwargs

    def spy(values, **kwargs):
        seen.append(kwargs.get("extract_size"))
        return original(values, **kwargs)

    monkeypatch.setattr(runtime, "_source_kwargs", spy)
    result = invoke(train_args(data, tmp_path / "explicit", extra=["--max-epochs", "1"]))
    assert result.exit_code == 0, result.output
    assert seen == ["64"]
    seen.clear()
    args = train_args(data, tmp_path / "auto", extra=["--max-epochs", "1"])
    index = args.index("--extract-size")
    del args[index : index + 2]
    result = invoke(args)
    assert result.exit_code == 0, result.output
    assert seen == ["auto"]
