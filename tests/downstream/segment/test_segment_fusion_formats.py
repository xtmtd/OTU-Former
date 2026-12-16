"""Current segmentation feature/fusion format contracts must be strict."""

from __future__ import annotations

import copy

import pytest

from otuformer.constants import IMAGENET_MEAN, IMAGENET_STD
from otuformer.downstream.segment.model_io import validate_segment_feature


def _feature(**overrides):
    base = {
        "mode": "checkpoint",
        "product_id": None,
        "checkpoint_sha256": "a" * 64,
        "branch": "teacher",
        "model_name": "vit_tiny_patch16_224",
        "source_preset": "last",
        "layers": ["blocks.11"],
        "source_widths": [192],
        "norm": "backbone",
        "norm_module": {
            "path": "norm",
            "qualname": "torch.nn.LayerNorm",
        },
        "epsilon": 1e-12,
        "l2": False,
        "norm_order": "per-layer",
        "l2_order": "per-layer",
        "input_hw": [32, 32],
        "patch_hw": [16, 16],
        "grid_hw": [2, 2],
        "position": None,
        "normalization": {
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "space": "rgb01",
        },
        "prefix_tokens": 1,
        "register_tokens": 0,
        "added_register_tokens": 0,
        "eval_transform": "whole-specimen-pad",
    }
    base.update(overrides)
    return base


def test_selector_identity_omitted_and_explicit():
    last = validate_segment_feature(_feature(source_preset="last"))
    explicit = validate_segment_feature(_feature(source_preset=None))

    assert last["source_preset"] == "last"
    assert explicit["source_preset"] is None
    assert last["layers"] == explicit["layers"] == ["blocks.11"]
    assert last != explicit

    for preset in ("last4", "distributed4", None):
        validated = validate_segment_feature(
            _feature(source_preset=preset)
        )
        assert validated["source_preset"] == preset

    with pytest.raises(ValueError):
        validate_segment_feature(_feature(source_preset="first4"))

    # A spatial-product source keeps its explicit product identity.
    product = validate_segment_feature(
        _feature(mode="spatial-product", product_id="product-123")
    )
    assert product["product_id"] == "product-123"
    with pytest.raises(ValueError):
        validate_segment_feature(
            _feature(mode="spatial-product", product_id=None)
        )
    with pytest.raises(ValueError):
        validate_segment_feature(
            _feature(mode="checkpoint", product_id="product-123")
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"layer": "blocks.11"},
        {"unknown": 1},
        {"mode": "other"},
        {"checkpoint_sha256": "a" * 63},
        {"checkpoint_sha256": "g" * 64},
        {"branch": ""},
        {"model_name": ""},
        {"layers": []},
        {"layers": ["blocks.11", "blocks.11"]},
        {"layers": ["norm"]},
        {"layers": ["blocks.11"], "source_widths": [192, 192]},
        {"source_widths": [0]},
        {"source_widths": [True]},
        {"source_widths": [192.0]},
        {"norm": "other"},
        {"norm": "none"},
        {"norm_module": None},
        {"norm": "none", "norm_module": {"path": "norm", "qualname": "LN"}},
        {"norm_module": {"path": "norm"}},
        {"epsilon": 0.0},
        {"epsilon": -1e-12},
        {"epsilon": float("nan")},
        {"epsilon": True},
        {"l2": True},
        {"norm_order": "after-aggregation"},
        {"l2_order": "after-aggregation"},
        {"input_hw": [0, 32]},
        {"input_hw": [33, 32]},
        {"patch_hw": [16, 0]},
        {"grid_hw": [3, 2]},
        {"grid_hw": [2]},
        {"prefix_tokens": -1},
        {"prefix_tokens": True},
        {"register_tokens": -1},
        {"added_register_tokens": -1},
        {"eval_transform": "center-crop"},
        {"normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD), "space": "rgb"}},
        {"normalization": {"mean": [0.5, 0.5, 0.5], "std": list(IMAGENET_STD), "space": "rgb01"}},
        {"normalization": {"mean": list(IMAGENET_MEAN), "std": [0.0, 0.224, 0.225], "space": "rgb01"}},
        {"normalization": {"mean": [float("nan"), 0.456, 0.406], "std": list(IMAGENET_STD), "space": "rgb01"}},
        {"position": {"policy": "bad"}},
        {"position": "native"},
    ],
)
def test_feature_schema_rejects_missing_unknown_and_malformed_fields(overrides):
    payload = _feature(**overrides)
    with pytest.raises(ValueError):
        validate_segment_feature(payload)


def test_feature_schema_rejects_missing_keys():
    base = _feature()
    for key in base:
        payload = dict(base)
        del payload[key]
        with pytest.raises(ValueError):
            validate_segment_feature(payload)


def test_validate_segment_feature_returns_normalized_copy_without_mutation():
    payload = _feature()
    original = copy.deepcopy(payload)
    normalized = validate_segment_feature(payload)
    assert payload == original
    assert normalized == payload
    assert normalized is not payload
    assert normalized["normalization"] is not payload["normalization"]
    assert normalized["layers"] is not payload["layers"]

    product = _feature(
        mode="spatial-product", product_id="p",
        source_preset=None,
        norm="none", norm_module=None,
    )
    normalized = validate_segment_feature(product)
    assert normalized["mode"] == "spatial-product"
    assert normalized["source_preset"] is None
    assert normalized["norm_module"] is None


def _valid_payloads(tmp_path):
    import torch
    from otuformer.downstream.segment.head import fit_head
    from tests.downstream.segment.support.segment_head import (
        _FakeSource,
        _training_fixture,
    )
    from otuformer.downstream.segment.inputs import load_supervision

    root, coco, training_csv, validation_csv = _training_fixture(tmp_path)
    train = load_supervision(training_csv, coco_instances=coco, image_root=root)
    val = load_supervision(validation_csv, coco_instances=coco, image_root=root)
    out = tmp_path / "fit"
    result = fit_head(
        _FakeSource(),
        train,
        val,
        out_dir=out,
        settings={
            "learning_rate": 0.01,
            "max_epochs": 1,
            "batch_size": 1,
            "save_every_epochs": 1,
            "augmentation": "none",
            "long_tail": "none",
            "lr_schedule": "constant",
            "arch": "linear",
            "upsample": 1,
        },
    )
    head_payload = torch.load(result["head"], weights_only=True)
    snapshot = torch.load(result["latest"], weights_only=True)
    return head_payload, snapshot


def test_model_payload_allowlist_rejects_unknown_missing_and_wrong_tensors(tmp_path):
    from copy import deepcopy
    import torch
    from otuformer.downstream.segment.model_io import (
        validate_segment_model_payload,
    )

    payload, _snapshot = _valid_payloads(tmp_path)
    validated = validate_segment_model_payload(payload)
    assert validated["format"] == "segment-head"
    assert validated["feature"]["layers"] == ["blocks.11"]
    mutations = [
        lambda p: p.pop("fusion"),
        lambda p: p.__setitem__("unknown", 1),
        lambda p: p.__setitem__("format", "segment-head-v2"),
        lambda p: p["feature"].__setitem__("layer", "blocks.11"),
        lambda p: p["feature"].pop("eval_transform"),
        lambda p: p["fusion"].__setitem__("version", 1),
        lambda p: p["fusion"].__setitem__("extra", 1),
        lambda p: p["fusion"]["recipe"].__setitem__("extra", 1),
        lambda p: p["fusion"]["state"].__setitem__("extra", torch.zeros(1)),
        lambda p: p["fusion"].__setitem__("state", None),
        lambda p: p["fusion"].__setitem__("stage_grid_hw", [[1, 1]]),
        lambda p: p["head"].__setitem__("head.weight", torch.zeros(8, 3, 1, 1)),
        lambda p: p["head"].__setitem__("weight", torch.zeros(3, 7, 1, 1)),
        lambda p: p["head"].__setitem__("weight", torch.zeros(3, 8, 1, 1, dtype=torch.float64)),
        lambda p: p["head"].__setitem__("bias", torch.tensor([0.0, float("inf"), 0.0])),
        lambda p: p.__setitem__("arch", "decoder"),
        lambda p: p.__setitem__("upsample", 2),
        lambda p: p.__setitem__("decoder", {"width": 64}),
        lambda p: p.__setitem__("tuned_blocks", 1),
        lambda p: p.__setitem__("tuned_names", ["blocks.11"]),
        lambda p: p.__setitem__("selection", {"metric": "miou", "score_name": "foreground_miou"}),
        lambda p: p["selection"].__setitem__("extra", 1),
        lambda p: p.__setitem__("selected_epoch", 0),
        lambda p: p.__setitem__("network_size", 31),
        lambda p: p.__setitem__("history", ["bad"]),
        lambda p: p["lr_ledger"].pop("next_update"),
        lambda p: p.__setitem__("excluded_rows", ["bad"]),
        lambda p: p["long_tail"].__setitem__("extra", 1),
        lambda p: p["long_tail"].__setitem__("counts", [0, 0]),
        lambda p: p["schema"].__setitem__("names", []),
        lambda p: p["feature"].__setitem__("layers", ["blocks.10", "blocks.11"]),
    ]
    for mutate in mutations:
        damaged = deepcopy(payload)
        mutate(damaged)
        with pytest.raises(ValueError, match="segmentation model does not match the current format"):
            validate_segment_model_payload(damaged)


def test_snapshot_payload_allowlist_and_historical_formats(tmp_path):
    from copy import deepcopy
    import torch
    from otuformer.downstream.segment.model_io import (
        validate_segment_snapshot_payload,
    )
    from otuformer.downstream.segment.snapshots import load_training_snapshot

    _payload, snapshot = _valid_payloads(tmp_path)
    validated = validate_segment_snapshot_payload(snapshot)
    assert validated["format"] == "segment-training-snapshot"
    assert validated["identity"]["fusion"]["kind"] == "single-stage"
    mutations = [
        lambda s: s.pop("optimizer_param_names"),
        lambda s: s.__setitem__("unknown", 1),
        lambda s: s.__setitem__("format", "segment-training-snapshot-v1"),
        lambda s: s["identity"].__setitem__("extra", 1),
        lambda s: s["identity"].pop("fusion"),
        lambda s: s["identity"]["feature"].__setitem__("layer", "blocks.11"),
        lambda s: s["identity"]["settings"].pop("batch_size"),
        lambda s: s["identity"]["settings"].__setitem__("extra", 1),
        lambda s: s["identity"]["settings"].__setitem__("loss_version", "wrong"),
        lambda s: s["identity"]["schema"].__setitem__("names", []),
        lambda s: s["fusion"].__setitem__("extra", 1),
        lambda s: s["fusion"].__setitem__("state", None),
        lambda s: s["fusion"].__setitem__("input_grid_hw", [1, 1]),
        lambda s: s["best"].__setitem__("extra", 1),
        lambda s: s["best"].update(
            {"head": None, "fusion": deepcopy(s["fusion"]), "epoch": 1, "score": 1.0}
        ),
        lambda s: s["optimizer_param_names"][0].reverse(),
        lambda s: s["optimizer_param_names"].append(["backbone.blocks.11.weight"]),
        lambda s: s["optimizer"]["param_groups"][0]["params"].clear(),
        lambda s: s["stopping"].__setitem__("extra", 1),
        lambda s: s.__setitem__("history", ["bad"]),
        lambda s: s.__setitem__("excluded_rows", ["bad"]),
        lambda s: s["lr_ledger"].pop("next_update"),
        lambda s: s.__setitem__("torch_rng", "bad"),
        lambda s: s.__setitem__("numpy_rng", "bad"),
        lambda s: s.__setitem__("python_rng", "bad"),
        lambda s: s.__setitem__("execution", {"version": 2, "mode": "auto-spatial-cache", "product_id": "p"}),
    ]
    for mutate in mutations:
        damaged = deepcopy(snapshot)
        mutate(damaged)
        with pytest.raises(
            ValueError,
            match="segmentation training snapshot does not match the current format",
        ):
            validate_segment_snapshot_payload(damaged)

    # Literal historical structures fail with the generic format message.
    old_head = {
        "format": "segment-head-v2",
        "head": {},
        "feature": {},
        "schema": {},
    }
    old_snapshot = {
        "format": "segment-training-snapshot-v1",
        "epoch": 1,
        "identity": {},
    }
    head_path = tmp_path / "old-head.pth"
    snapshot_path = tmp_path / "old-snapshot.pth"
    torch.save(old_head, head_path)
    torch.save(old_snapshot, snapshot_path)
    from otuformer.downstream.segment.head import load_head
    from otuformer.downstream.segment.model_io import validate_segment_feature

    with pytest.raises(ValueError, match="retrain with the current version"):
        load_head(head_path, expected_feature=_feature(source_preset=None))
    with pytest.raises(ValueError, match="restart training with the current version"):
        load_training_snapshot(
            snapshot_path, expected={}, out_dir=tmp_path / "fresh"
        )
    assert not (tmp_path / "fresh").exists()


def test_heterogeneous_widths_rejected_at_model_and_snapshot_boundaries(tmp_path):
    from copy import deepcopy
    from otuformer.downstream.segment.model_io import (
        validate_segment_model_payload,
        validate_segment_snapshot_payload,
    )

    payload, snapshot = _valid_payloads(tmp_path)
    damaged = deepcopy(payload)
    damaged["feature"]["layers"] = ["blocks.10", "blocks.11"]
    damaged["feature"]["source_widths"] = [192, 384]
    damaged["fusion"]["recipe"]["layers"] = ["blocks.10", "blocks.11"]
    damaged["fusion"]["recipe"]["source_widths"] = [192, 384]
    with pytest.raises(ValueError, match="spatial fusion requires equal source widths"):
        validate_segment_model_payload(damaged)

    damaged = deepcopy(snapshot)
    damaged["identity"]["feature"]["layers"] = ["blocks.10", "blocks.11"]
    damaged["identity"]["feature"]["source_widths"] = [192, 384]
    damaged["identity"]["fusion"]["layers"] = ["blocks.10", "blocks.11"]
    damaged["identity"]["fusion"]["source_widths"] = [192, 384]
    with pytest.raises(ValueError, match="spatial fusion requires equal source widths"):
        validate_segment_snapshot_payload(damaged)
