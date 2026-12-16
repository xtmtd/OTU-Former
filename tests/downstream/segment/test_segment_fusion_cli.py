"""Task-scoped fusion CLI, prediction inheritance, TTA and recovery binding."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from otuformer.downstream.segment.head import load_head
from otuformer.downstream.segment.runtime import run_predict, run_train, validate_request
from otuformer.vision.model import OTUFormerEncoder
from otuformer.vision.spatial_fusion import resolve_spatial_fusion
from tests.downstream.segment.support.segment_cli import _invoke
from tests.downstream.segment.support.segment_formats import (
    make_model_payload,
    make_recipe,
)
from tests.downstream.segment.support.segment_head import _training_fixture

MODEL = "vit_tiny_patch16_224"


def _checkpoint(tmp_path: Path, seed: int = 1) -> Path:
    torch.manual_seed(seed)
    model = OTUFormerEncoder(
        model_name=MODEL,
        out_dim=8,
        return_patch_tokens=True,
        img_size=32,
        pretrained=False,
    )
    path = tmp_path / "ssl.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {"model_name": MODEL, "out_dim": 8, "image_size": 32},
        },
        path,
    )
    return path


def _train_request(tmp_path: Path, *, feature_fusion: str, feature_layers: str):
    root, coco, train_csv, val_csv = _training_fixture(tmp_path)
    checkpoint = _checkpoint(tmp_path)
    return {
        "out_dir": tmp_path / f"fit-{feature_fusion}",
        "checkpoint": checkpoint,
        "input_images_dir": root,
        "train_data": train_csv,
        "val_data": val_csv,
        "coco_instances": coco,
        "annotations_complete": True,
        "categories": ("Head", "Pronotum"),
        "feature_layers": feature_layers,
        "feature_fusion": feature_fusion,
        "feature_aggregation": "per-layer" if feature_fusion != "single-stage" else None,
        "learning_rate": 0.01,
        "weight_decay": 0.0,
        "max_epochs": 1,
        "seed": 5,
        "batch_size": 2,
        "save_every_epochs": 1,
        "augmentation": "none",
        "long_tail": "none",
        "lr_schedule": "constant",
        "arch": "linear",
        "upsample": 1,
        "device": "cpu",
        "num_workers": 0,
        "cpus": 1,
    }


def _predict_request(
    tmp_path: Path,
    request: dict,
    name: str,
    *,
    online: bool = False,
    **overrides,
):
    base = {
        "out_dir": tmp_path / name,
        "head": request["out_dir"] / "head.pth",
        "input_data": request["val_data"],
        "refine_boundaries": "none",
        "batch_size": 1,
        "num_workers": 0,
        "cpus": 1,
        "device": "cpu",
    }
    if online:
        base.update(
            {
                "checkpoint": request["checkpoint"],
                "input_images_dir": request["input_images_dir"],
            }
        )
    else:
        base["spatial_input"] = request["out_dir"] / "feature_cache"
    base.update(overrides)
    return base


def test_cli_fusion_defaults_and_explicit_conflicts(tmp_path):
    train_help = _invoke(["downstream", "segment", "semantic", "train", "--help"])
    assert train_help.exit_code == 0
    for option in (
        "--feature-layer-preset",
        "--feature-aggregation",
        "--feature-fusion",
    ):
        assert option in train_help.output
    predict_help = _invoke(
        ["downstream", "segment", "semantic", "predict", "--help"]
    )
    assert predict_help.exit_code == 0
    for option in (
        "--feature-layer-preset",
        "--feature-aggregation",
        "--feature-fusion",
    ):
        assert option in predict_help.output
    discover_help = _invoke(["downstream", "segment", "discover", "--help"])
    assert discover_help.exit_code == 0
    for option in (
        "--feature-layer-preset",
        "--feature-aggregation",
        "--feature-fusion",
    ):
        assert option not in discover_help.output

    base = {
        "out_dir": tmp_path / "x",
        "train_data": tmp_path / "t.csv",
        "val_data": tmp_path / "v.csv",
        "coco_instances": tmp_path / "c.json",
    }
    for values in (
        {"feature_layers": "blocks.11", "feature_layer_preset": "last"},
        {"feature_layer_preset": "first4"},
        {"feature_layer_preset": True},
        {"feature_fusion": "other"},
        {"feature_aggregation": "weighted"},
        {"feature_aggregation": -1},
    ):
        with pytest.raises(ValueError):
            validate_request("train", {**base, **values})
        with pytest.raises(ValueError):
            validate_request(
                "predict",
                {"out_dir": tmp_path / "x", "head": tmp_path / "h", **values},
            )
    # CLI callback and direct request validation reject explicit conflicts.
    result = _invoke(
        [
            "downstream",
            "segment",
            "semantic",
            "train",
            "--checkpoint",
            str(tmp_path / "c"),
            "--input-images-dir",
            str(tmp_path),
            "--train-data",
            str(tmp_path / "t.csv"),
            "--val-data",
            str(tmp_path / "v.csv"),
            "--coco-instances",
            str(tmp_path / "c.json"),
            "--feature-layers",
            "blocks.11",
            "--feature-layer-preset",
            "last",
            "--out-dir",
            str(tmp_path / "out"),
        ]
    )
    assert result.exit_code != 0
    assert "mutually exclusive" in result.output

    from otuformer.vision.features import resolve_block_preset

    with pytest.raises(ValueError):
        resolve_block_preset("last4", 3)

    # New training omitted selectors canonicalize to preset last and default
    # single-stage per-layer fusion.
    request = _train_request(
        tmp_path, feature_fusion="single-stage", feature_layers="blocks.11"
    )
    request.pop("feature_layers")
    request.pop("feature_fusion")
    request.pop("feature_aggregation")
    request["out_dir"] = tmp_path / "default"
    assert run_train(request).exit_code == 0
    payload = torch.load(
        request["out_dir"] / "head.pth", map_location="cpu", weights_only=True
    )
    assert payload["feature"]["source_preset"] == "last"
    assert payload["fusion"]["recipe"]["kind"] == "single-stage"
    assert payload["fusion"]["recipe"]["aggregation"] == "per-layer"


def test_predict_inherits_complete_fitted_recipe(tmp_path):
    request = _train_request(
        tmp_path, feature_fusion="same-grid", feature_layers="blocks.8,blocks.11"
    )
    trained = run_train(request)
    assert trained.exit_code == 0, trained.record
    head_path = request["out_dir"] / "head.pth"
    head_before = head_path.read_bytes()

    cached = run_predict(_predict_request(tmp_path, request, "pred-cached"))
    assert cached.exit_code == 0, cached.record
    manifest = json.loads(
        (tmp_path / "pred-cached" / "prediction_manifest.json").read_text()
    )
    assert manifest["provenance"]["feature"]["layers"] == [
        "blocks.8",
        "blocks.11",
    ]
    recovery = json.loads(
        (tmp_path / "pred-cached" / ".batch-resume/manifest.json").read_text()
    )
    options = recovery["binding"]["options"]
    assert options["feature_layer_preset"] is None
    assert options["feature_fusion"] == "same-grid"
    assert options["feature_aggregation"] == "per-layer"
    assert options["semantic_fusion_binding"]["recipe"]["kind"] == "same-grid"
    assert options["semantic_fusion_binding"]["feature"]["layers"] == [
        "blocks.8",
        "blocks.11",
    ]

    online = run_predict(
        _predict_request(tmp_path, request, "pred-online", online=True)
    )
    assert online.exit_code == 0, online.record
    online_manifest = json.loads(
        (tmp_path / "pred-online" / "prediction_manifest.json").read_text()
    )
    assert online_manifest["provenance"]["feature"]["mode"] == "checkpoint"
    assert online_manifest["provenance"]["feature"]["layers"] == [
        "blocks.8",
        "blocks.11",
    ]

    matching = run_predict(
        _predict_request(
            tmp_path,
            request,
            "pred-explicit",
            feature_layers="blocks.8,blocks.11",
            feature_fusion="same-grid",
            feature_aggregation="per-layer",
        )
    )
    assert matching.exit_code == 0, matching.record

    for name, mismatch in (
        ("bad-fusion", {"feature_fusion": "single-stage"}),
        ("bad-aggregation", {"feature_aggregation": "concat"}),
        ("bad-preset", {"feature_layer_preset": "last"}),
    ):
        out = tmp_path / name
        with pytest.raises(ValueError):
            run_predict(
                _predict_request(tmp_path, request, name, **mismatch)
            )
        assert not out.exists()
    assert head_path.read_bytes() == head_before


def test_tta_rebuilds_grids_without_changing_weights(tmp_path):
    request = _train_request(
        tmp_path, feature_fusion="multi-scale", feature_layers="blocks.8,blocks.11"
    )
    trained = run_train(request)
    assert trained.exit_code == 0, trained.record
    head_path = request["out_dir"] / "head.pth"
    before = head_path.read_bytes()
    payload = torch.load(head_path, weights_only=True)

    # The same loaded weights operate on a smaller and a larger TTA grid; the
    # recipe grid policy is derived per call and weights are unchanged.
    loaded, _, _ = load_head(head_path, expected_feature=payload["feature"])
    from otuformer.vision.spatial_fusion import SpatialFusionRecipe

    recipe = SpatialFusionRecipe.from_json(payload["fusion"]["recipe"])
    with torch.no_grad():
        small = loaded(
            tuple(
                torch.zeros(int(width), 2, 2)
                for width in payload["feature"]["source_widths"]
            )
        )
        large = loaded(
            tuple(
                torch.zeros(int(width), 4, 4)
                for width in payload["feature"]["source_widths"]
            )
        )
    assert tuple(small.shape[1:]) == (2, 2)
    assert tuple(large.shape[1:]) == (4, 4)
    assert recipe.kind == "multi-scale"
    assert head_path.read_bytes() == before

    prediction = run_predict(
        _predict_request(
            tmp_path,
            request,
            "pred-tta",
            online=True,
            tta_scales=(64,),
        )
    )
    assert prediction.exit_code == 0, prediction.record
    manifest = json.loads(
        (tmp_path / "pred-tta" / "prediction_manifest.json").read_text()
    )
    assert manifest["provenance"]["tta"]["scales"] == [32, 64]
    assert head_path.read_bytes() == before


def test_changed_fusion_invalidates_prediction_resume(tmp_path):
    request = _train_request(
        tmp_path,
        feature_fusion="single-stage",
        feature_layers="blocks.8,blocks.11",
    )
    request["feature_aggregation"] = "concat"
    trained = run_train(request)
    assert trained.exit_code == 0, trained.record
    first = run_predict(_predict_request(tmp_path, request, "pred"))
    assert first.exit_code == 0, first.record
    out = tmp_path / "pred"
    before = {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file()}

    payload = torch.load(request["out_dir"] / "head.pth", weights_only=True)
    other_recipe = make_recipe(
        layers=tuple(payload["feature"]["layers"]),
        widths=tuple(payload["feature"]["source_widths"]),
        kind="same-grid",
        aggregation="per-layer",
    )
    other_payload = make_model_payload(
        schema=__import__(
            "otuformer.downstream.segment.records", fromlist=["ClassSchema"]
        ).ClassSchema.from_json(payload["schema"]),
        feature=payload["feature"],
        recipe=other_recipe,
        arch=payload["arch"],
        upsample=payload["upsample"],
    )
    other_head = tmp_path / "other-head.pth"
    torch.save(other_payload, other_head)
    with pytest.raises(
        ValueError,
        match="prediction recovery binding does not match the current contract; use a fresh output directory",
    ):
        run_predict({**_predict_request(tmp_path, request, "pred"), "head": other_head, "resume": True})
    after = {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert after == before

    # Replacing fusion weights under the same recipe also invalidates resume
    # through the head-input digest binding.
    changed = make_model_payload(
        schema=__import__(
            "otuformer.downstream.segment.records", fromlist=["ClassSchema"]
        ).ClassSchema.from_json(payload["schema"]),
        feature=payload["feature"],
        recipe=make_recipe(
            layers=tuple(payload["feature"]["layers"]),
            widths=tuple(payload["feature"]["source_widths"]),
            kind="single-stage",
            aggregation="concat",
        ),
        arch=payload["arch"],
        upsample=payload["upsample"],
        seed=99,
    )
    changed_head = tmp_path / "changed-head.pth"
    torch.save(changed, changed_head)
    with pytest.raises(ValueError):
        run_predict(
            {
                **_predict_request(tmp_path, request, "pred"),
                "head": changed_head,
                "resume": True,
            }
        )
    after = {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert after == before


def test_discover_has_no_new_fusion_surface(tmp_path):
    result = _invoke(["downstream", "segment", "discover", "--help"])
    assert result.exit_code == 0
    for option in (
        "--feature-layer-preset",
        "--feature-aggregation",
        "--feature-fusion",
    ):
        assert option not in result.output
    with pytest.raises(ValueError, match="unknown option"):
        validate_request(
            "discover",
            {
                "out_dir": tmp_path / "out",
                "checkpoint": tmp_path / "c",
                "input_images_dir": tmp_path,
                "feature_fusion": "same-grid",
            },
        )
    bad = _invoke(
        [
            "downstream",
            "segment",
            "discover",
            "--checkpoint",
            str(tmp_path / "c"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--feature-fusion",
            "same-grid",
        ]
    )
    assert bad.exit_code != 0


def test_old_prediction_journal_refused_before_activation(tmp_path):
    request = _train_request(
        tmp_path, feature_fusion="single-stage", feature_layers="blocks.11"
    )
    trained = run_train(request)
    assert trained.exit_code == 0, trained.record
    first = run_predict(_predict_request(tmp_path, request, "pred"))
    assert first.exit_code == 0, first.record
    out = tmp_path / "pred"
    manifest_path = out / ".batch-resume/manifest.json"
    original = json.loads(manifest_path.read_text())
    before = {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file()}

    # Missing and mismatched current-contract binding both fail before any
    # journal open or activation, leaving every file untouched.
    for mutate in ("missing", "mismatch"):
        record = json.loads(json.dumps(original))
        if mutate == "missing":
            record["binding"]["options"].pop("semantic_fusion_binding", None)
        else:
            record["binding"]["options"]["semantic_fusion_binding"]["recipe"][
                "kind"
            ] = "multi-scale"
        manifest_path.write_text(json.dumps(record))
        with pytest.raises(
            ValueError,
            match="prediction recovery binding does not match the current contract; use a fresh output directory",
        ):
            run_predict(
                {**_predict_request(tmp_path, request, "pred"), "resume": True}
            )
        current = {
            str(p.relative_to(out)): p.read_bytes()
            for p in out.rglob("*")
            if p.is_file()
        }
        # Only the manifest we edited differs from the captured baseline.
        changed_manifest = json.dumps(record).encode()
        expected = {
            **before,
            ".batch-resume/manifest.json": changed_manifest,
        }
        assert current == expected

    # A current-binding interrupted prediction repairs only the missing output.
    manifest_path.write_text(json.dumps(original))
    masks = sorted((out / "labels").glob("*.png"))
    assert masks
    masks[0].unlink()
    resumed = run_predict(
        {**_predict_request(tmp_path, request, "pred"), "resume": True}
    )
    assert resumed.exit_code == 0, resumed.record
    assert masks[0].is_file()
    assert (out / "prediction_manifest.json").is_file()
