"""Reviewer-requested Task 4 boundary and batching checks."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from otuformer.downstream.detect.decoder import DecoderLayer
from otuformer.downstream.detect.levels import pool_detection_level
from otuformer.downstream.detect.model import build_detector
from otuformer.downstream.detect.positions import (
    level_position_mode,
    native_mask_sine_positions,
    real_centre_sine_positions,
)
from otuformer.downstream.detect.proposals import proposal_inventory
from otuformer.downstream.detect.records import CategoryMap, DetectionBatch
from otuformer.vision.geometry import GeometryTrace
from otuformer.vision.spatial_fusion import resolve_spatial_fusion

from tests.downstream.detect.test_model import _level, _model, _recipe


def test_position_mode_dispatch_matches_independent_expected_tensors():
    level = _level(4, 4, 64, 8)
    full = native_mask_sine_positions(level.coverage > 0, 8)
    assert level_position_mode(level) == "native-mask-sine"
    # Independent full-grid expectation: (index+0.5)/4 * 2*pi.
    y = ((torch.arange(4, dtype=torch.float32) + 0.5) / 4 * 2 * torch.pi)[:, None]
    x = ((torch.arange(4, dtype=torch.float32) + 0.5) / 4 * 2 * torch.pi)[None, :]
    def axis(c):
        dim = torch.arange(4, dtype=torch.float32)
        dim = 10000.0 ** (2 * (dim // 2) / 4)
        p = c[..., None] / dim
        return torch.stack((p[..., 0::2].sin(), p[..., 1::2].cos()), -1).flatten(-2)
    expected_full = torch.cat(
        (
            axis(y.expand(4, 4)).reshape(4, 4, 4),
            axis(x.expand(4, 4)).reshape(4, 4, 4),
        ),
        -1,
    )
    torch.testing.assert_close(full, expected_full, atol=1e-5, rtol=1e-5)

    padded = replace(level, coverage=torch.ones(4, 4))
    padded.coverage[0, :] = 0.0
    assert level_position_mode(padded) == "native-mask-sine"
    valid = padded.coverage > 0
    cy = torch.cumsum(valid.float(), 0)
    cx = torch.cumsum(valid.float(), 1)
    cy = (cy - 0.5) / (cy[-1:, :] + 1e-6) * 2 * torch.pi
    cx = (cx - 0.5) / (cx[:, -1:] + 1e-6) * 2 * torch.pi
    expected_padded = torch.cat(
        (
            axis(cy).reshape(4, 4, 4),
            axis(cx).reshape(4, 4, 4),
        ),
        -1,
    )
    torch.testing.assert_close(
        native_mask_sine_positions(valid, 8), expected_padded, atol=1e-5, rtol=1e-5
    )
    assert not torch.allclose(
        native_mask_sine_positions(valid, 8)[1],
        full[1],
        atol=1e-4,
    )

    holed = replace(level, coverage=torch.ones(4, 4))
    holed.coverage[1, 1] = 0.0
    assert level_position_mode(holed) == "real-centre"
    torch.testing.assert_close(
        real_centre_sine_positions(holed.centres_xy, (64, 64), 8), full,
        atol=1e-5, rtol=1e-5,
    )

    nonuniform = replace(level, centres_xy=level.centres_xy + torch.tensor([1.0, 2.0]))
    assert level_position_mode(nonuniform) == "real-centre"
    expected_real = torch.cat(
        (
            axis((nonuniform.centres_xy[..., 1:2] / 64 * 2 * torch.pi).expand(4, 4, 1)).reshape(4, 4, 4),
            axis((nonuniform.centres_xy[..., 0:1] / 64 * 2 * torch.pi).expand(4, 4, 1)).reshape(4, 4, 4),
        ),
        -1,
    )
    torch.testing.assert_close(
        real_centre_sine_positions(nonuniform.centres_xy, (64, 64), 8),
        expected_real,
        atol=1e-5,
        rtol=1e-5,
    )

    resized_trace = replace(level.trace, source_wh=(80, 64))
    resized = replace(level, trace=resized_trace)
    assert level_position_mode(resized) == "native-mask-sine"
    torch.testing.assert_close(
        native_mask_sine_positions(resized.coverage > 0, 8), full, atol=1e-5, rtol=1e-5
    )


def _as_double(level):
    return replace(
        level,
        tensor=level.tensor.double(),
        coverage=level.coverage.double(),
        centres_xy=level.centres_xy.double(),
        bin_extents_xyxy=level.bin_extents_xyxy.double(),
    )


def test_model_batched_decoder_execution_matches_single_images_and_gradients():
    recipe = _recipe(num_queries=100, one_to_many_queries=200)
    model = _model(recipe).double()
    model.eval()
    first = _as_double(_level(4, 4, 64, recipe.hidden_dim))
    second = _as_double(_level(5, 5, 64, recipe.hidden_dim))
    rows = (SimpleNamespace(image_key="a"), SimpleNamespace(image_key="b"))
    batch = DetectionBatch(rows=rows, levels=((first,), (second,)), targets=None)
    out = model(batch)
    q1s = [out.metadata["images"][i]["q1"] for i in range(2)]
    assert q1s[0] != q1s[1], "test needs different batch-local Q1 widths"
    for branch in ("one_to_one", "one_to_many"):
        batched = getattr(out, branch)
        singles = [
            getattr(model(DetectionBatch(rows=(row,), levels=(lv,), targets=None)), branch)
            for row, lv in ((rows[0], (first,)), (rows[1], (second,)))
        ]
        for layer_index, layer_out in enumerate(batched):
            for image_index, single in enumerate(singles):
                q = int(single[layer_index].logits.shape[1])
                assert layer_out.active[image_index, q:].sum() == 0
                torch.testing.assert_close(
                    layer_out.logits[image_index, :q], single[layer_index].logits[0],
                    atol=1e-10, rtol=1e-9,
                )
                torch.testing.assert_close(
                    layer_out.boxes[image_index, :q], single[layer_index].boxes[0],
                    atol=1e-10, rtol=1e-9,
                )
                torch.testing.assert_close(
                    layer_out.boxes[image_index, q:],
                    torch.zeros_like(layer_out.boxes[image_index, q:]),
                )
        # selected parameter gradient from batched execution
        if not any(bool(l.active.any()) for l in batched):
            continue
        model.zero_grad()
        sum(l.logits[l.active].sum() for l in batched).backward(retain_graph=True)
        batched_grad = [
            p.grad.detach().clone() if p.grad is not None else None
            for p in model.parameters()
        ]
        model.zero_grad()
        total = None
        for row, lv in ((rows[0], (first,)), (rows[1], (second,))):
            single = getattr(model(DetectionBatch(rows=(row,), levels=(lv,), targets=None)), branch)
            value = sum(l.logits[l.active].sum() for l in single)
            total = value if total is None else total + value
        total.backward()
        for p, grad in zip(model.parameters(), batched_grad):
            if grad is not None and p.grad is not None:
                torch.testing.assert_close(grad, p.grad, atol=1e-9, rtol=1e-8)


def test_multilevel_model_has_no_single_grid_transforms_and_uses_actual_geometry():
    recipe = _recipe()
    single = _model(recipe)
    assert single.enc_output_proj is not None
    multi_recipe = resolve_spatial_fusion(
        ("blocks.0", "blocks.1"),
        (recipe.hidden_dim, recipe.hidden_dim),
        kind="same-grid",
        aggregation=None,
        width=recipe.hidden_dim,
    )
    multi = build_detector(
        recipe,
        multi_recipe,
        categories=CategoryMap(("Head",), (7,)),
        executed_prefix=2,
        device=torch.device("cpu"),
    )
    assert multi.enc_output_proj is None
    assert all("enc_output_proj" not in name for name, _ in multi.named_parameters())
    level = _level(4, 4, 64, recipe.hidden_dim)
    shifted = replace(level, centres_xy=level.centres_xy + torch.tensor([7.0, 11.0]))
    shifted = replace(shifted, coverage=level.coverage.clone())
    shifted.coverage[1, 2] = 0.0
    stage1 = replace(shifted, stage_index=1, source="test-b", role="stage-1")
    batch = DetectionBatch(
        rows=(SimpleNamespace(image_key="a"),),
        levels=((shifted, stage1),),
        targets=None,
    )
    out = multi(batch)
    (
        out.one_to_one[-1].logits[out.one_to_one[-1].active].sum()
        + out.proposals.logits[out.proposals.active].sum()
    ).backward()
    unused_encoder = [
        name for name, parameter in multi.named_parameters()
        if name.startswith(("enc_output", "enc_output_norm"))
        and parameter.requires_grad and parameter.grad is None
    ]
    assert not unused_encoder, unused_encoder
    # identity transform retains actual nonuniform centres; transformed grid is
    # also geometry-derived, not the old linspace stride grid.
    transforms = single.enc_output_proj
    strides = tuple((64.0 / 4) * f for f in (0.5, 1.0, 2.0, 4.0))
    inv = proposal_inventory(
        (replace(shifted, stage_index=0),),
        recipe,
        enc_output=single.enc_output,
        enc_output_norm=single.enc_output_norm,
        enc_output_proj=transforms,
        proposal_strides=strides,
    )
    assert inv.identity["proposal_centre_policy"] == "actual-geometry"
    assert inv.identity["proposal_centres_from_actual_geometry"] is True
    offset = inv.source_offsets[1]
    expected_identity = shifted.centres_xy.reshape(16, 2)
    torch.testing.assert_close(inv.boxes_cxcywh_pixels[offset : offset + 16, :2], expected_identity)
    first_grid = inv.boxes_cxcywh_pixels[:64, :2]
    uniform_first = torch.stack(
        ((torch.arange(8).repeat(8) + 0.5) * 8.0,
         (torch.arange(8).repeat_interleave(8) + 0.5) * 8.0), -1
    )
    assert not torch.allclose(first_grid, uniform_first)
    # pooled-normalized nonuniform extents classify as real-centre
    nonuniform = replace(
        shifted,
        bin_extents_xyxy=shifted.bin_extents_xyxy + torch.tensor([1.0, 2.0, 3.0, 4.0]),
    )
    assert level_position_mode(nonuniform) == "real-centre"


def test_model_preserves_pooled_provenance_for_proposal_dispatch(monkeypatch):
    import otuformer.downstream.detect.model as model_module

    recipe = _recipe()
    model = _model(recipe)
    native = _level(14, 14, 224, recipe.hidden_dim)
    pooled = pool_detection_level(native, (7, 7))
    assert native.pooled is False and pooled.pooled is True
    projected = model._project_level(pooled)
    assert projected.pooled is True
    captured = {}
    original = model_module.proposal_inventory

    def spy(levels, recipe_arg, **kwargs):
        captured["pooled"] = [level.pooled for level in levels]
        inventory = original(levels, recipe_arg, **kwargs)
        captured["policy"] = inventory.identity["proposal_centre_policy"]
        captured["first"] = inventory.boxes_cxcywh_pixels[0, :2].detach().clone()
        return inventory

    monkeypatch.setattr(model_module, "proposal_inventory", spy)
    model(DetectionBatch(
        rows=(SimpleNamespace(image_key="a"),),
        levels=((pooled,),), targets=None,
    ))
    assert captured["pooled"] == [True]
    assert captured["policy"] == "actual-geometry"
    torch.testing.assert_close(captured["first"], torch.tensor([16.0, 16.0]))


def test_pinned_decoder_layer_activation_and_selected_gradient_match_upstream():
    with np.load("tests/fixtures/detection/upstream_expected.npz") as data:
        layer = DecoderLayer(hidden_dim=8, heads=2, ffn_dim=16, rpe_hidden_dim=4)
        in_proj = torch.from_numpy(data["self_attn.in_proj_weight"])
        in_proj_bias = torch.from_numpy(data["self_attn.in_proj_bias"])
        with torch.no_grad():
            layer.self_q.weight.copy_(in_proj[:8])
            layer.self_k.weight.copy_(in_proj[8:16])
            layer.self_v.weight.copy_(in_proj[16:24])
            layer.self_q.bias.copy_(in_proj_bias[:8])
            layer.self_k.bias.copy_(in_proj_bias[8:16])
            layer.self_v.bias.copy_(in_proj_bias[16:24])
            layer.self_out.weight.copy_(torch.from_numpy(data["self_attn.out_proj.weight"]))
            layer.self_out.bias.copy_(torch.from_numpy(data["self_attn.out_proj.bias"]))
            layer.cross_q.weight.copy_(torch.from_numpy(data["cross_attn.q.weight"]))
            layer.cross_q.bias.copy_(torch.from_numpy(data["cross_attn.q.bias"]))
            layer.cross_k.weight.copy_(torch.from_numpy(data["cross_attn.k.weight"]))
            layer.cross_k.bias.copy_(torch.from_numpy(data["cross_attn.k.bias"]))
            layer.cross_v.weight.copy_(torch.from_numpy(data["cross_attn.v.weight"]))
            layer.cross_v.bias.copy_(torch.from_numpy(data["cross_attn.v.bias"]))
            layer.cross_out.weight.copy_(torch.from_numpy(data["cross_attn.proj.weight"]))
            layer.cross_out.bias.copy_(torch.from_numpy(data["cross_attn.proj.bias"]))
            layer.norm1.weight.copy_(torch.from_numpy(data["norm2.weight"]))
            layer.norm1.bias.copy_(torch.from_numpy(data["norm2.bias"]))
            layer.norm2.weight.copy_(torch.from_numpy(data["norm1.weight"]))
            layer.norm2.bias.copy_(torch.from_numpy(data["norm1.bias"]))
            layer.norm3.weight.copy_(torch.from_numpy(data["norm3.weight"]))
            layer.norm3.bias.copy_(torch.from_numpy(data["norm3.bias"]))
            layer.ffn[0].weight.copy_(torch.from_numpy(data["linear1.weight"]))
            layer.ffn[0].bias.copy_(torch.from_numpy(data["linear1.bias"]))
            layer.ffn[3].weight.copy_(torch.from_numpy(data["linear2.weight"]))
            layer.ffn[3].bias.copy_(torch.from_numpy(data["linear2.bias"]))
            for target, prefix in ((layer.rpe_x, "cpb_mlp1"), (layer.rpe_y, "cpb_mlp2")):
                target[0].weight.copy_(torch.from_numpy(data[f"cross_attn.{prefix}.0.weight"]))
                target[0].bias.copy_(torch.from_numpy(data[f"cross_attn.{prefix}.0.bias"]))
                target[2].weight.copy_(torch.from_numpy(data[f"cross_attn.{prefix}.2.weight"]))
        tgt = torch.from_numpy(data["tgt"]).clone().requires_grad_(True)
        query_pos = torch.from_numpy(data["query_pos"])
        ref = torch.from_numpy(data["ref"])
        src = torch.from_numpy(data["src"])
        src_pos = torch.from_numpy(data["src_pos"])
        key_centres = torch.tensor(
            [[[8.0, 8.0], [24.0, 8.0], [8.0, 24.0], [24.0, 24.0]]]
        )
        out = layer(
            tgt,
            query_pos=query_pos,
            references_pixels=ref,
            memory=src,
            memory_positions=src_pos,
            key_centres=key_centres,
            key_valid=torch.ones(1, 4, dtype=torch.bool),
            active=torch.ones(1, 2, dtype=torch.bool),
        )
        torch.testing.assert_close(out, torch.from_numpy(data["expected_out"]), atol=1e-5, rtol=1e-4)
        grad = torch.autograd.grad(out.square().sum(), tgt)[0]
        torch.testing.assert_close(
            grad, torch.from_numpy(data["expected_tgt_grad"]), atol=1e-5, rtol=1e-4
        )


def test_detection_model_consumes_already_fused_levels_without_duplicate_fusion_state():
    recipe = _recipe()
    model = _model(recipe)
    assert not hasattr(model, "fusion")
    assert all(not name.startswith("fusion.") for name, _ in model.named_parameters())
    assert len(model.input_projections) == 1
    assert len(model.input_norms) == 1
    level = _level(4, 4, 64, recipe.hidden_dim)
    out_before = model(DetectionBatch(
        rows=(SimpleNamespace(image_key="a"),), levels=((level,),), targets=None
    ))
    first_active = out_before.one_to_one[-1].active
    loss = out_before.one_to_one[-1].logits[first_active].sum()
    loss.backward()
    assert model.input_projections[0].weight.grad is not None
    assert torch.count_nonzero(model.input_projections[0].weight.grad) > 0
    assert model.input_norms[0].weight.grad is not None

    multi_recipe = resolve_spatial_fusion(
        ("blocks.0", "blocks.1"),
        (recipe.hidden_dim, recipe.hidden_dim),
        kind="same-grid",
        aggregation=None,
        width=recipe.hidden_dim,
    )
    multi = build_detector(
        recipe,
        multi_recipe,
        categories=CategoryMap(("Head",), (7,)),
        executed_prefix=2,
        device=torch.device("cpu"),
    )
    assert not hasattr(multi, "fusion")
    assert len(multi.input_projections) == 2
    stage0 = level
    stage1 = replace(level, stage_index=1, source="test-b", role="stage-1")
    out_multi = multi(DetectionBatch(
        rows=(SimpleNamespace(image_key="a"),), levels=((stage0, stage1),), targets=None
    ))
    active = out_multi.one_to_one[-1].active
    out_multi.one_to_one[-1].logits[active].sum().backward()
    for projection in multi.input_projections:
        assert projection.weight.grad is not None
        assert torch.count_nonzero(projection.weight.grad) > 0
