"""The final-CLS encoder product: validation, construction and position state."""

from __future__ import annotations

import copy

import pytest
import torch

from otuformer.constants import FINAL_CLS_ENCODER_FORMAT
from otuformer.utils.checkpoint import (
    final_cls_encoder_binding,
    require_final_cls_capability,
    resolve_checkpoint,
    resolve_checkpoint_embedding_head,
    validate_final_cls_payload,
)
from otuformer.utils.position import (
    NATIVE_POLICY,
    POSITION_ATTR,
    adapt_absolute_position,
)
from otuformer.vision.checkpoint import (
    build_final_cls_payload,
    load_final_cls_encoder,
)
from otuformer.vision.model import OTUFormerEncoder

MODEL = "vit_tiny_patch16_224"
SIZE = 32


def _encoder(*, size=SIZE, reg_tokens=None):
    return OTUFormerEncoder(
        model_name=MODEL,
        out_dim=16,
        pretrained=False,
        img_size=size,
        reg_tokens=reg_tokens,
    )


def _identity(hw, prefix_tokens=1, prefix_layout="embedded"):
    return {
        "policy": NATIVE_POLICY,
        "native_input_hw": [hw, hw],
        "target_input_hw": [hw, hw],
        "native_grid_hw": [hw // 16, hw // 16],
        "target_grid_hw": [hw // 16, hw // 16],
        "prefix_tokens": prefix_tokens,
        "prefix_layout": prefix_layout,
    }


def _payload(encoder=None, *, size=SIZE, **overrides):
    encoder = encoder or _encoder(size=size)
    width = int(encoder.backbone.num_features)
    has_positions = "pos_embed" in dict(encoder.backbone.state_dict())
    identity = (
        _identity(size, prefix_tokens=int(encoder.backbone.num_prefix_tokens))
        if has_positions
        else None
    )
    config = {
        "model_name": MODEL,
        "image_size": size,
        "register_tokens": 0 if encoder.backbone.reg_token is None else 4,
        "added_register_tokens": 0 if encoder.backbone.reg_token is None else 4,
        "position_identity": identity,
    }
    feature_contract = {
        "width": width,
        "image_size": size,
        "layer": "backbone.final_norm.cls_token_0",
        "eval_transform": "center-crop",
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "norm": "backbone",
        "l2_normalize": False,
        "use_projector_output": False,
    }
    adaptation = {
        "task": "classify",
        "selected_epoch": 3,
        "run_id": "run-1",
        "trainable_blocks": 1,
        "block_names": ["backbone.blocks.11"],
        "source_branch": "final-cls",
        "dtype": "float32",
        "encoder_mode": "eval",
    }
    source = {"sha256": "a" * 64, "lineage": {"format": FINAL_CLS_ENCODER_FORMAT}}
    values = dict(
        config=config,
        feature_contract=feature_contract,
        adaptation=adaptation,
        source=source,
    )
    values.update(overrides)
    return build_final_cls_payload(encoder, **values)


def _readout(encoder, images):
    features = encoder.backbone.forward_features(images)
    if isinstance(features, dict):
        features = features["x"]
    return features[:, 0]


@pytest.mark.parametrize("reg_tokens", [None, 4])
def test_final_cls_round_trip_is_backbone_only(reg_tokens):
    encoder = _encoder(reg_tokens=reg_tokens)
    payload = _payload(encoder)
    assert payload["format"] == FINAL_CLS_ENCODER_FORMAT
    assert set(payload) == {
        "format",
        "backbone_state_dict",
        "config",
        "feature_contract",
        "adaptation",
        "source",
    }
    assert all(key.startswith("backbone.") for key in payload["backbone_state_dict"])
    assert not any(
        "projector" in key or key.startswith("loss.")
        for key in payload["backbone_state_dict"]
    )
    assert all(
        isinstance(value, torch.Tensor) and value.device.type == "cpu"
        for value in payload["backbone_state_dict"].values()
    )

    loaded = load_final_cls_encoder(payload)
    expected = payload["backbone_state_dict"]
    actual = {
        f"backbone.{key}": value for key, value in loaded.backbone.state_dict().items()
    }
    assert set(actual) == set(expected)
    for key, value in expected.items():
        assert actual[key].shape == value.shape, key
        assert torch.equal(actual[key], value), key
    assert int(loaded.backbone.num_features) == payload["feature_contract"]["width"]
    assert getattr(loaded, POSITION_ATTR) == payload["config"]["position_identity"]
    assert loaded.position_identity["prefix_tokens"] == loaded.backbone.num_prefix_tokens
    assert not hasattr(loaded, "projector")

    images = torch.zeros(2, 3, SIZE, SIZE)
    with torch.no_grad():
        features = loaded(images)
    assert features.shape == (2, payload["feature_contract"]["width"])
    torch.testing.assert_close(features, _readout(encoder, images))


def test_final_cls_rejects_metadata_tensor_disagreement(monkeypatch):
    payload = _payload()

    calls = []
    real_load = torch.nn.Module.load_state_dict

    def spy(self, *args, **kwargs):
        calls.append(1)
        return real_load(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "load_state_dict", spy)

    def rejected(mutate, match):
        broken = copy.deepcopy(payload)
        mutate(broken)
        calls.clear()
        with pytest.raises(ValueError, match=match):
            load_final_cls_encoder(broken)
        assert calls == [], "metadata must be rejected before weights are loaded"

    rejected(
        lambda p: p["feature_contract"].__setitem__("width", 7), "width"
    )
    rejected(
        lambda p: p["feature_contract"].__setitem__("width", True), "width"
    )
    rejected(
        lambda p: p["config"].__setitem__("image_size", 64), "image_size"
    )
    rejected(
        lambda p: p["config"].__setitem__("register_tokens", -1), "register"
    )
    rejected(
        lambda p: p["config"].__setitem__("added_register_tokens", 2), "added"
    )
    rejected(
        lambda p: p["config"].pop("position_identity"), "position_identity"
    )
    rejected(
        lambda p: p["config"].__setitem__("image_size", True), "image_size"
    )
    rejected(
        lambda p: p["adaptation"].__setitem__("encoder_mode", "train"),
        "encoder_mode",
    )
    rejected(
        lambda p: p["adaptation"].__setitem__("trainable_blocks", 0), "trainable"
    )
    rejected(
        lambda p: p["backbone_state_dict"].pop("backbone.cls_token"), "cls_token"
    )
    rejected(
        lambda p: p["backbone_state_dict"].__setitem__(
            "backbone.blocks.0.attn.qkv.weight", torch.zeros(3)
        ),
        "shape",
    )
    rejected(
        lambda p: p["backbone_state_dict"].__setitem__(
            "backbone.projector.net.0.weight", torch.zeros(3)
        ),
        "projector",
    )
    rejected(lambda p: p.__setitem__("format", "otuformer.encoder.other"), "format")
    rejected(lambda p: p.__setitem__("extra", 1), "exactly")


def test_materialized_positions_reload_without_resampling(monkeypatch):
    # Materialize once: the stored lattice is now the 32x32 input lattice.
    native = _encoder(size=224)
    adapt_absolute_position(
        native, native_input_hw=(224, 224), target_input_hw=(SIZE, SIZE)
    )
    payload = _payload(native, size=SIZE)
    stored = payload["backbone_state_dict"]["backbone.pos_embed"].clone()
    assert stored.shape[1] == (SIZE // 16) ** 2 + 1

    import torch.nn.functional as F

    class _Refuse:
        pass

    def refuse(*args, **kwargs):
        raise AssertionError("the loader must not resample positions again")

    monkeypatch.setattr(F, "interpolate", refuse)
    loaded = load_final_cls_encoder(payload)
    assert torch.equal(loaded.backbone.pos_embed, stored)
    identity = loaded.position_identity
    assert identity["policy"] == NATIVE_POLICY
    assert identity["native_input_hw"] == identity["target_input_hw"] == [SIZE, SIZE]
    assert identity["native_grid_hw"] == identity["target_grid_hw"] == [SIZE // 16] * 2
    # The declared lattice is the file state, so timm's resampler is a no-op.
    assert tuple(loaded.backbone.patch_embed.grid_size) == (SIZE // 16,) * 2
    with torch.no_grad():
        assert loaded(torch.zeros(1, 3, SIZE, SIZE)).shape[1] == 192


def test_final_cls_never_enters_legacy_projector_inference():
    payload = _payload()
    with pytest.raises(ValueError, match="final-cls"):
        resolve_checkpoint(payload, MODEL)
    with pytest.raises(ValueError, match="final-cls"):
        resolve_checkpoint_embedding_head(payload, payload["backbone_state_dict"])


def test_capability_and_binding_are_narrow():
    payload = _payload()
    require_final_cls_capability(payload, "classify")
    require_final_cls_capability(payload, "extract-final-cls")
    with pytest.raises(ValueError, match="capability"):
        require_final_cls_capability(payload, "segment")
    legacy = {"model_state_dict": {}, "config": {}}
    require_final_cls_capability(legacy, "segment")
    require_final_cls_capability(legacy, "extract-final-cls")

    binding = final_cls_encoder_binding(payload, "b" * 64)
    assert binding == {
        "sha256": "b" * 64,
        "format": FINAL_CLS_ENCODER_FORMAT,
        "selected_epoch": 3,
        "run_id": "run-1",
    }
    with pytest.raises(ValueError, match="sha256"):
        final_cls_encoder_binding(payload, "not-a-digest")
    with pytest.raises(ValueError, match="format"):
        require_final_cls_capability({"format": "otuformer.unknown.v9"}, "classify")

    validated = validate_final_cls_payload(payload)
    assert validated["config"]["image_size"] == SIZE
    assert validated["format"] == FINAL_CLS_ENCODER_FORMAT
