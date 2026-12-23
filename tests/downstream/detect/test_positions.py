"""Detector positions, linear RPE input convention and recipe identity."""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn

from otuformer.downstream.detect.decoder import DecoderLayer
from otuformer.downstream.detect.model import DetectionRecipe
from otuformer.downstream.detect.positions import (
    get_proposal_pos_embed,
    query_positions,
    sine_positions_2d,
)


def test_rpe_linear_corner_minus_key_pixels():
    layer = DecoderLayer(
        hidden_dim=8, heads=2, ffn_dim=16, rpe_hidden_dim=4
    )
    assert layer.rpe_x[0].in_features == 2
    assert layer.rpe_y[0].in_features == 2
    boxes = torch.tensor([[10.0, 20.0, 4.0, 6.0]])
    keys = torch.tensor([[3.0, 5.0]])
    x_pair = torch.tensor([[[10.0 - 2.0 - 3.0, 10.0 + 2.0 - 3.0]]])
    y_pair = torch.tensor([[[20.0 - 3.0 - 5.0, 20.0 + 3.0 - 5.0]]])
    expected = (layer.rpe_x(x_pair) + layer.rpe_y(y_pair)).permute(0, 2, 1).unsqueeze(-1)
    actual = layer.rpe_bias(boxes, keys)
    assert actual.shape == (1, 2, 1, 1)
    torch.testing.assert_close(actual, expected)
    # The transform is linear in pixel offsets, not signed-log(abs_log8).
    far_keys = torch.tensor([[3.0 + 1000.0, 5.0]])
    far_actual = layer.rpe_bias(boxes, far_keys)
    assert not torch.allclose(far_actual, actual)
    assert torch.isfinite(far_actual).all()


def test_chunked_checkpointed_rpe_matches_direct_and_backprops(monkeypatch):
    import otuformer.downstream.detect.decoder as decoder

    layer = DecoderLayer(
        hidden_dim=8, heads=2, ffn_dim=16, rpe_hidden_dim=4
    )
    boxes = torch.tensor([
        [[10.0, 20.0, 4.0, 6.0], [30.0, 40.0, 8.0, 10.0]],
        [[12.0, 22.0, 5.0, 7.0], [32.0, 42.0, 9.0, 11.0]],
    ])
    keys = torch.tensor([
        [[3.0, 5.0], [7.0, 11.0], [13.0, 17.0]],
        [[4.0, 6.0], [8.0, 12.0], [14.0, 18.0]],
    ])
    direct = layer.rpe_bias(boxes, keys)
    calls = []
    original = decoder._checkpoint

    def spy(function, *args, **kwargs):
        calls.append(function)
        return original(function, *args, **kwargs)

    monkeypatch.setattr(decoder, "_checkpoint", spy)
    monkeypatch.setattr(decoder, "_RPE_DIRECT_ELEMENT_LIMIT", 0)
    monkeypatch.setattr(decoder, "_RPE_CHUNK_ELEMENT_LIMIT", 4)
    chunked = layer.rpe_bias(boxes, keys)
    assert calls
    torch.testing.assert_close(chunked, direct, atol=1e-5, rtol=1e-4)
    chunked.square().sum().backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in layer.rpe_x.parameters()
    )


def test_query_and_2d_sine_positions_shape_and_scale():
    hidden = 16
    pos_trans = nn.Linear(hidden * 2, hidden * 2)
    norm = nn.LayerNorm(hidden * 2)
    boxes = torch.tensor([[10.0, 20.0, 4.0, 6.0], [30.0, 40.0, 8.0, 10.0]])
    out = query_positions(boxes, pos_trans=pos_trans, pos_trans_norm=norm)
    assert out.shape == (2, hidden)
    raw = get_proposal_pos_embed(boxes, hidden // 2)
    assert raw.shape == (2, hidden * 2)
    assert torch.isfinite(out).all()
    centres = torch.tensor([[0.1, 0.2], [0.8, 0.9]])
    sine = sine_positions_2d(centres, hidden)
    assert sine.shape == (2, hidden)
    assert torch.isfinite(sine).all()
    assert not torch.allclose(sine[0], sine[1])


def test_position_identity_serialization():
    recipe = DetectionRecipe(
        hidden_dim=8, encoder_layers=1, decoder_layers=1, heads=2, ffn_dim=16, rpe_hidden_dim=4
    )
    payload = recipe.to_json()
    restored = DetectionRecipe.from_json(payload)
    assert restored == recipe
    assert restored.position_identity["rpe_type"] == "linear"
    assert restored.position_identity["rpe_units"] == "view-pixels"
    broken = copy.deepcopy(payload)
    broken["position_identity"]["rpe_type"] = "abs_log8"
    with pytest.raises(ValueError, match="position_identity|linear"):
        DetectionRecipe.from_json(broken)
    with pytest.raises(ValueError, match="current format"):
        DetectionRecipe.from_json({"hidden_dim": 8})
