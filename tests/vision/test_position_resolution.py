"""G0: verified opt-in positional-embedding resolution.

A native request stays a byte-identical no-op; an explicit non-native request
interpolates only the separable absolute 2-D lattice once and records the
policy so a cache with the same tensor shapes but a different positional
history is never mistaken for an equivalent one.
"""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from otuformer.vision.model import OTUFormerEncoder
from otuformer.utils.checkpoint import resolve_checkpoint
from otuformer.vision.checkpoint import load_checkpoint_encoder
from otuformer.vision.features import FeatureContract, resolve_feature_contract

MODEL = "vit_tiny_patch16_224"


def _checkpoint(*, reg_tokens: int | None = None, recorded_size: int | None = 224) -> dict:
    torch.manual_seed(7)
    model = OTUFormerEncoder(
        model_name=MODEL,
        out_dim=8,
        img_size=224,
        pretrained=False,
        reg_tokens=reg_tokens,
    )
    config: dict = {"model_name": MODEL, "out_dim": 8}
    if recorded_size is not None:
        config["image_size"] = recorded_size
    if reg_tokens is not None:
        config["register_tokens"] = reg_tokens
    return {"model_state_dict": model.state_dict(), "config": config, "args": {}}


def _reference_positions(pos: torch.Tensor, native_grid: int, target_grid: int) -> torch.Tensor:
    """Independent float32 bicubic reference for the spatial lattice only."""
    channels = int(pos.shape[-1])
    prefix = int(pos.shape[1]) - native_grid * native_grid
    spatial = (
        pos[:, prefix:].float().reshape(1, native_grid, native_grid, channels).permute(0, 3, 1, 2)
    )
    resized = torch.nn.functional.interpolate(
        spatial, size=(target_grid, target_grid), mode="bicubic", align_corners=False
    )
    lattice = resized.permute(0, 2, 3, 1).reshape(1, -1, channels).to(pos.dtype)
    return torch.cat([pos[:, :prefix], lattice], dim=1)


def _rng_state() -> tuple:
    return (
        torch.random.get_rng_state().clone(),
        np.random.get_state()[1].copy(),
        random.getstate(),
    )


def _assert_rng_equal(before: tuple, after: tuple) -> None:
    assert torch.equal(before[0], after[0])
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2] == after[2]


def test_native_is_identical_and_rng_is_preserved():
    checkpoint = _checkpoint()
    architecture = resolve_checkpoint(checkpoint, MODEL)
    source = checkpoint["model_state_dict"]

    torch.manual_seed(11)
    np.random.seed(11)
    random.seed(11)
    before = _rng_state()
    encoder, _resolved = load_checkpoint_encoder(
        checkpoint, architecture, image_size=224, allow_position_resample=True
    )
    _assert_rng_equal(before, _rng_state())

    for key, value in source.items():
        assert torch.equal(encoder.state_dict()[key], value), key

    identity = encoder.position_identity
    assert identity["policy"] == "native-no-op"
    assert identity["native_input_hw"] == [224, 224]
    assert identity["target_input_hw"] == [224, 224]
    assert identity["native_grid_hw"] == [14, 14]
    assert identity["target_grid_hw"] == [14, 14]

    images = torch.randn(2, 3, 224, 224)
    encoder.eval()
    plain, _ = load_checkpoint_encoder(checkpoint, architecture, image_size=224)
    plain.eval()
    with torch.no_grad():
        native_out = encoder(images)
        plain_out = plain(images)
    assert torch.equal(native_out[0], plain_out[0])
    assert torch.equal(native_out[1], plain_out[1])


def test_real_224_to_448_changes_only_spatial_positions():
    checkpoint = _checkpoint()
    architecture = resolve_checkpoint(checkpoint, MODEL)
    source = checkpoint["model_state_dict"]
    native_pos = source["backbone.pos_embed"].clone()

    encoder, resolved = load_checkpoint_encoder(
        checkpoint, architecture, image_size=448, allow_position_resample=True
    )
    assert resolved.actual_register_tokens == 0

    identity = encoder.position_identity
    assert identity["policy"] == "bicubic-fp32-align-corners-false-v1"
    assert identity["native_input_hw"] == [224, 224]
    assert identity["target_input_hw"] == [448, 448]
    assert identity["native_grid_hw"] == [14, 14]
    assert identity["target_grid_hw"] == [28, 28]
    assert identity["prefix_tokens"] == 1

    adapted = encoder.backbone.pos_embed
    assert tuple(adapted.shape) == (1, 785, 192)
    torch.testing.assert_close(
        adapted, _reference_positions(native_pos, 14, 28), rtol=0, atol=0
    )

    for key, value in source.items():
        if key == "backbone.pos_embed":
            continue
        assert torch.equal(encoder.state_dict()[key], value), key

    # The source checkpoint is never rewritten.
    assert tuple(source["backbone.pos_embed"].shape) == (1, 197, 192)
    assert torch.equal(source["backbone.pos_embed"], native_pos)

    # The declared lattice follows the target so timm cannot resample a second time.
    assert tuple(encoder.backbone.patch_embed.img_size) == (448, 448)
    assert tuple(encoder.backbone.patch_embed.grid_size) == (28, 28)

    encoder.eval()
    with torch.no_grad():
        _, patches = encoder(torch.randn(1, 3, 448, 448))
    assert tuple(patches.shape) == (1, 784, 192)


def test_register_prefix_layout_is_preserved():
    checkpoint = _checkpoint(reg_tokens=4)
    architecture = resolve_checkpoint(checkpoint, MODEL)
    source = checkpoint["model_state_dict"]
    native_pos = source["backbone.pos_embed"].clone()

    encoder, resolved = load_checkpoint_encoder(
        checkpoint, architecture, image_size=448, allow_position_resample=True
    )
    assert resolved.actual_register_tokens == 4
    assert resolved.added_register_tokens == 4  # vit_tiny has no native registers
    assert encoder.backbone.num_prefix_tokens == 5

    adapted = encoder.backbone.pos_embed
    assert tuple(adapted.shape) == (1, 789, 192)
    torch.testing.assert_close(adapted[:, :5], native_pos[:, :5], rtol=0, atol=0)
    torch.testing.assert_close(
        adapted, _reference_positions(native_pos, 14, 28), rtol=0, atol=0
    )
    assert torch.equal(encoder.backbone.reg_token, source["backbone.reg_token"])
    assert torch.equal(encoder.backbone.cls_token, source["backbone.cls_token"])
    assert encoder.position_identity["prefix_tokens"] == 5


@pytest.mark.parametrize(
    "tokens, recorded_size",
    [
        (200, 224),  # stored lattice disagrees with the recorded input size
        (200, None),  # unknown non-square layout
    ],
)
def test_unverified_layout_rejected(tokens: int, recorded_size: int | None):
    checkpoint = _checkpoint(recorded_size=recorded_size)
    native_pos = checkpoint["model_state_dict"]["backbone.pos_embed"]
    # A stored lattice that no verified native size explains.
    checkpoint["model_state_dict"]["backbone.pos_embed"] = torch.randn(
        1, tokens, native_pos.shape[-1]
    )
    architecture = resolve_checkpoint(checkpoint, MODEL)

    with pytest.raises(ValueError, match="positional"):
        load_checkpoint_encoder(
            checkpoint, architecture, image_size=448, allow_position_resample=True
        )


def test_rank_two_position_tensor_rejected():
    checkpoint = _checkpoint()
    checkpoint["model_state_dict"]["backbone.pos_embed"] = (
        checkpoint["model_state_dict"]["backbone.pos_embed"][0].clone()
    )
    architecture = resolve_checkpoint(checkpoint, MODEL)

    with pytest.raises(ValueError, match="positional"):
        load_checkpoint_encoder(
            checkpoint, architecture, image_size=448, allow_position_resample=True
        )


def test_non_native_request_without_opt_in_still_fails():
    checkpoint = _checkpoint()
    architecture = resolve_checkpoint(checkpoint, MODEL)

    with pytest.raises(ValueError):
        load_checkpoint_encoder(checkpoint, architecture, image_size=448)


def test_same_shape_different_position_identity_rejected():
    checkpoint = _checkpoint()
    architecture = resolve_checkpoint(checkpoint, MODEL)
    encoder, _ = load_checkpoint_encoder(
        checkpoint, architecture, image_size=448, allow_position_resample=True
    )
    position = dict(encoder.position_identity)

    contract = resolve_feature_contract(
        encoder, 448, ("blocks.11",), position=position
    )
    payload = contract.to_json()
    assert payload["position"] == position
    assert FeatureContract.from_json(payload) == contract

    legacy = dict(payload)
    legacy.pop("position")
    legacy_contract = FeatureContract.from_json(legacy)
    assert legacy_contract.position is None
    assert legacy_contract != contract

    other = dict(position)
    other["native_grid_hw"] = [15, 15]
    mismatched = resolve_feature_contract(
        encoder, 448, ("blocks.11",), position=other
    )
    assert mismatched != contract

    with pytest.raises(ValueError, match="position"):
        resolve_feature_contract(
            encoder,
            448,
            ("blocks.11",),
            position={**position, "target_input_hw": [224, 224]},
        )
