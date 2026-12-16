"""Consumers of the final-CLS encoder product: identity, head v2 and rejection."""

from __future__ import annotations

import copy
import json

import pandas as pd
import pytest
import torch
from PIL import Image
from typer.testing import CliRunner

from otuformer.cli.main import app
from otuformer.constants import FINAL_CLS_ENCODER_FORMAT
from otuformer.downstream.classify.features import (
    CLS_LAYER,
    FeatureIdentity,
    prepare_encoder,
)
from otuformer.downstream.classify.head import (
    FINAL_CLS_BRANCH,
    FINAL_CLS_SOURCE_KIND,
    FeatureIdentityMismatch,
    HeadFitResult,
    load_head,
    save_head,
)
from otuformer.downstream.classify.rejection import CalibrationError, _require_same
from otuformer.utils.checkpoint import (
    final_cls_encoder_binding,
    resolve_checkpoint,
    validate_final_cls_payload,
)
from otuformer.utils.position import NATIVE_POLICY
from otuformer.vision.checkpoint import build_final_cls_payload
from otuformer.vision.model import OTUFormerEncoder

MODEL = "vit_tiny_patch16_224"
SIZE = 32


def _encoder():
    return OTUFormerEncoder(
        model_name=MODEL, out_dim=16, pretrained=False, img_size=SIZE
    )


def _payload(encoder=None):
    encoder = encoder or _encoder()
    width = int(encoder.backbone.num_features)
    config = {
        "model_name": MODEL,
        "image_size": SIZE,
        "register_tokens": 0,
        "added_register_tokens": 0,
        "position_identity": {
            "policy": NATIVE_POLICY,
            "native_input_hw": [SIZE, SIZE],
            "target_input_hw": [SIZE, SIZE],
            "native_grid_hw": [SIZE // 16, SIZE // 16],
            "target_grid_hw": [SIZE // 16, SIZE // 16],
            "prefix_tokens": 1,
            "prefix_layout": "embedded",
        },
    }
    return build_final_cls_payload(
        encoder,
        config=config,
        feature_contract={
            "width": width,
            "image_size": SIZE,
            "layer": CLS_LAYER,
            "eval_transform": "center-crop",
            "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
            "norm": "backbone",
            "l2_normalize": False,
            "use_projector_output": False,
        },
        adaptation={
            "task": "classify",
            "selected_epoch": 3,
            "run_id": "run-1",
            "trainable_blocks": 1,
            "block_names": ["backbone.blocks.11"],
            "source_branch": "final-cls",
            "dtype": "float32",
            "encoder_mode": "eval",
        },
        source={"sha256": "a" * 64, "lineage": {"format": FINAL_CLS_ENCODER_FORMAT}},
    )


def _write(path, payload):
    torch.save(payload, path)
    return path


def _legacy_identity():
    return FeatureIdentity(
        mode="checkpoint",
        checkpoint_sha256="c" * 64,
        branch="teacher",
        model_name=MODEL,
        embedding_head="projection_mlp_2048",
        image_size=SIZE,
        width=192,
    )


def _result(width=192, classes=("a", "b")):
    weights = torch.arange(len(classes) * width, dtype=torch.float64).reshape(
        len(classes), width
    )
    return HeadFitResult(
        classes=tuple(classes),
        weights=weights.numpy() / 1e6,
        bias=torch.zeros(len(classes), dtype=torch.float64).numpy(),
        selected_epoch=1,
        history=(),
        validation_support={},
        support_bands={},
        requested={},
        effective={"monitor": "balanced_accuracy", "best_score": 1.0, "stop_reason": "max_epochs"},
        cb_drw=None,
    )


def test_legacy_identity_key_set_is_unchanged(tmp_path):
    legacy = _legacy_identity().as_record()
    assert "source_kind" not in legacy
    assert set(legacy) == {
        "mode",
        "checkpoint_sha256",
        "branch",
        "model_name",
        "embedding_head",
        "layer",
        "norm",
        "image_size",
        "eval_transform",
        "feature_id",
        "width",
        "legacy_branch_aliases",
    }
    adapted = FeatureIdentity(
        mode="checkpoint", source_kind=FINAL_CLS_SOURCE_KIND, branch=FINAL_CLS_BRANCH
    ).as_record()
    assert adapted["source_kind"] == FINAL_CLS_SOURCE_KIND

    head_path = tmp_path / "head.pth"
    record = save_head(head_path, _result(), feature_identity=legacy, label_schema=("a", "b"))
    payload = torch.load(head_path, map_location="cpu", weights_only=True)
    assert "format_version" not in payload
    assert "encoder_binding" not in payload
    assert "encoder_sha256" not in record
    load_head(head_path, feature_identity=legacy)


def test_old_calibration_remains_usable():
    legacy = _legacy_identity().as_record()
    adapted = dict(legacy, source_kind=FINAL_CLS_SOURCE_KIND, branch=FINAL_CLS_BRANCH)
    _require_same("feature", legacy, dict(legacy))
    with pytest.raises(CalibrationError, match="source kind"):
        _require_same("feature", adapted, legacy)
    with pytest.raises(CalibrationError, match="source kind"):
        _require_same("feature", legacy, adapted)


def test_head_binding_rejects_both_source_mismatch_directions(tmp_path):
    payload = _payload()
    validated = validate_final_cls_payload(payload)
    binding = final_cls_encoder_binding(payload, "d" * 64)
    adapted = FeatureIdentity(
        mode="checkpoint",
        checkpoint_sha256="d" * 64,
        branch=FINAL_CLS_BRANCH,
        source_kind=FINAL_CLS_SOURCE_KIND,
        model_name=MODEL,
        image_size=SIZE,
        width=int(validated["feature_contract"]["width"]),
    )
    head_path = tmp_path / "head.pth"
    record = save_head(
        head_path,
        _result(width=int(validated["feature_contract"]["width"])),
        feature_identity=adapted,
        label_schema=("a", "b"),
        encoder_binding=binding,
    )
    payload = torch.load(head_path, map_location="cpu", weights_only=True)
    assert "format_version" not in payload
    assert payload["encoder_binding"] == binding
    assert record["encoder_sha256"] == binding["sha256"]

    load_head(head_path, feature_identity=adapted, encoder_binding=binding)
    with pytest.raises(FeatureIdentityMismatch, match="different encoder bytes"):
        load_head(
            head_path,
            feature_identity=adapted,
            encoder_binding=dict(binding, sha256="e" * 64),
        )
    with pytest.raises(FeatureIdentityMismatch, match="requires the encoder binding"):
        load_head(head_path, feature_identity=adapted)
    with pytest.raises(FeatureIdentityMismatch, match="source kind"):
        load_head(
            head_path,
            feature_identity=_legacy_identity(),
            encoder_binding=binding,
        )

    legacy_path = tmp_path / "legacy.pth"
    save_head(
        legacy_path,
        _result(),
        feature_identity=_legacy_identity(),
        label_schema=("a", "b"),
    )
    with pytest.raises(FeatureIdentityMismatch, match="source kind"):
        load_head(
            legacy_path,
            feature_identity=adapted,
            encoder_binding=binding,
        )
    with pytest.raises(FeatureIdentityMismatch, match="source kind"):
        load_head(legacy_path, feature_identity=adapted, encoder_binding=None)

    with pytest.raises(ValueError, match="encoder binding"):
        save_head(
            legacy_path,
            _result(),
            feature_identity=_legacy_identity(),
            label_schema=("a", "b"),
            encoder_binding=binding,
        )


def test_default_branch_resolves_but_explicit_branch_fails(tmp_path):
    path = _write(tmp_path / "encoder.pth", _payload())
    prepared = prepare_encoder(
        path,
        branch="teacher",
        eval_transform="center-crop",
        model_name=MODEL,
        image_size=None,
    )
    assert prepared.identity.branch == FINAL_CLS_BRANCH
    assert prepared.identity.source_kind == FINAL_CLS_SOURCE_KIND
    assert prepared.identity.embedding_head is None
    assert prepared.identity.image_size == SIZE
    assert prepared.binding["sha256"] == prepared.identity.checkpoint_sha256
    with pytest.raises(ValueError, match="omit"):
        prepare_encoder(
            path,
            branch="teacher",
            eval_transform="center-crop",
            model_name=MODEL,
            image_size=None,
            branch_explicit=True,
        )
    with pytest.raises(ValueError, match="own input size"):
        prepare_encoder(
            path,
            branch="teacher",
            eval_transform="center-crop",
            model_name=MODEL,
            image_size=64,
        )


def test_adapted_csv_cannot_reuse_v2_head(tmp_path):
    # A declared CSV identity is a legacy identity: it can never satisfy a v2
    # head's binding even when the numeric width matches.
    head_path = tmp_path / "head.pth"
    payload = _payload()
    binding = final_cls_encoder_binding(payload, "d" * 64)
    width = int(validate_final_cls_payload(payload)["feature_contract"]["width"])
    adapted = FeatureIdentity(
        mode="checkpoint",
        checkpoint_sha256="d" * 64,
        branch=FINAL_CLS_BRANCH,
        source_kind=FINAL_CLS_SOURCE_KIND,
        width=width,
        image_size=SIZE,
    )
    save_head(
        head_path,
        _result(width=width),
        feature_identity=adapted,
        label_schema=("a", "b"),
        encoder_binding=binding,
    )
    csv_identity = FeatureIdentity(
        mode="embedding", feature_id="declared", width=width, image_size=SIZE
    )
    with pytest.raises(FeatureIdentityMismatch, match="source kind"):
        load_head(head_path, feature_identity=csv_identity)


def test_unsupported_product_fails_before_output(tmp_path):
    path = _write(tmp_path / "encoder.pth", _payload())
    with pytest.raises(ValueError, match="final-cls"):
        resolve_checkpoint(torch.load(path, map_location="cpu", weights_only=False), MODEL)

    from otuformer.embedding.extractor import _load_model
    from otuformer.training.finetune_support import _classify_finetune_source

    with pytest.raises(ValueError, match="final-CLS"):
        _classify_finetune_source(torch.load(path, map_location="cpu", weights_only=False))

    images = tmp_path / "images"
    images.mkdir()
    for index in range(2):
        Image.new("RGB", (32, 32), color=(index * 40, 10, 10)).save(
            images / f"img_{index}.jpg"
        )
    csv = tmp_path / "rows.csv"
    pd.DataFrame({"image": ["img_0.jpg", "img_1.jpg"], "label": ["a", "b"]}).to_csv(
        csv, index=False
    )
    out_dir = tmp_path / "out"
    result = CliRunner().invoke(
        app,
        [
            "downstream", "classify", "predict",
            "--checkpoint", str(path),
            "--input-images-dir", str(images),
            "--input-data", str(csv),
            "--head", str(tmp_path / "missing.pth"),
            "--feature-branch", "teacher",
            "--out-dir", str(out_dir),
        ],
    )
    assert result.exit_code != 0
    assert not out_dir.exists()
    json.dumps(result.output)  # the failure text stays a plain message


def test_product_recipe_cannot_be_redefined(tmp_path):
    payload = _payload()
    path = _write(tmp_path / "encoder.pth", payload)

    def prepare(eval_transform="center-crop"):
        from otuformer.downstream.classify.features import prepare_encoder

        return prepare_encoder(
            path,
            branch="teacher",
            eval_transform=eval_transform,
            model_name=MODEL,
            image_size=None,
        )

    assert prepare().identity.eval_transform == "center-crop"
    with pytest.raises(ValueError, match="records the preprocessing"):
        prepare("whole-specimen-pad")

    invented = copy.deepcopy(payload)
    invented["feature_contract"]["eval_transform"] = "invented-recipe"
    torch.save(invented, path)
    with pytest.raises(ValueError, match="eval_transform"):
        prepare()

    wrong_norm = copy.deepcopy(payload)
    wrong_norm["feature_contract"]["normalization"] = {
        "mean": [10, 20, 30],
        "std": [2, 3, 4],
    }
    torch.save(wrong_norm, path)
    with pytest.raises(ValueError, match="records normalization"):
        prepare()

    flat_norm = copy.deepcopy(payload)
    flat_norm["feature_contract"]["normalization"] = {"mean": [0.485], "std": [0.229]}
    torch.save(flat_norm, path)
    with pytest.raises(ValueError, match="three channels"):
        prepare()
