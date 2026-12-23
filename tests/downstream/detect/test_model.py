"""Detector construction, variable query padding and finite gradients."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from otuformer.downstream.detect.model import (
    DetectionModel,
    DetectionRecipe,
    build_detector,
)
from otuformer.downstream.detect.levels import SpatialLevel
from otuformer.downstream.detect.records import (
    CategoryMap,
    DetectionBatch,
    DetectionTarget,
)
from otuformer.vision.geometry import GeometryTrace
from otuformer.vision.spatial_fusion import resolve_spatial_fusion


def _level(height, width, view, hidden):
    trace = GeometryTrace(
        source_wh=(view, view),
        view_wh=(view, view),
        operations=(),
        source_to_view=np.eye(3),
        view_to_source=np.eye(3),
    )
    xs = (torch.arange(width) + 0.5) * (view / width)
    ys = (torch.arange(height) + 0.5) * (view / height)
    centres = torch.stack(
        (xs[None, :].expand(height, width), ys[:, None].expand(height, width)),
        dim=-1,
    )
    x_edges = torch.arange(width + 1) * (view / width)
    y_edges = torch.arange(height + 1) * (view / height)
    extents = torch.stack(
        (
            x_edges[:-1][None, :].expand(height, width),
            y_edges[:-1][:, None].expand(height, width),
            x_edges[1:][None, :].expand(height, width),
            y_edges[1:][:, None].expand(height, width),
        ),
        dim=-1,
    )
    return SpatialLevel(
        stage_index=0,
        source="test",
        role="stage-0",
        tensor=torch.arange(hidden * height * width, dtype=torch.float32).reshape(hidden, height, width) / 100.0,
        coverage=torch.ones(height, width),
        conservative_valid=torch.ones(height, width, dtype=torch.bool),
        centres_xy=centres,
        bin_extents_xyxy=extents,
        trace=trace,
    )


def _recipe(**kwargs):
    defaults = dict(
        hidden_dim=8,
        encoder_layers=1,
        decoder_layers=1,
        heads=2,
        ffn_dim=16,
        rpe_hidden_dim=4,
        num_queries=20,
        one_to_many_queries=60,
    )
    defaults.update(kwargs)
    return DetectionRecipe(**defaults)


def _fusion_recipe(width=8):
    return resolve_spatial_fusion(
        ("blocks.11",), (width,), kind="single-stage", aggregation=None
    )


def _model(recipe=None):
    recipe = recipe or _recipe()
    return build_detector(
        recipe,
        _fusion_recipe(recipe.hidden_dim),
        categories=CategoryMap(("Head",), (7,)),
        executed_prefix=1,
        device=torch.device("cpu"),
    )


def test_heads_initialization_norm_order_and_content_modes():
    recipe = _recipe(decoder_layers=6, hidden_dim=32, heads=4, ffn_dim=64, rpe_hidden_dim=8, encoder_layers=2)
    model = _model(recipe)
    assert len(model.class_heads) == 7
    assert len(model.bbox_heads) == 7
    pointers = [head.weight.data_ptr() for head in model.class_heads]
    assert len(set(pointers)) == 7
    bbox_pointers = [head[-1].weight.data_ptr() for head in model.bbox_heads]
    assert len(set(bbox_pointers)) == 7
    expected_bias = -np.log((1.0 - 0.01) / 0.01)
    for head in model.class_heads:
        assert torch.allclose(head.bias, torch.full_like(head.bias, expected_bias))
    for head in model.bbox_heads:
        assert torch.count_nonzero(head[-1].weight) == 0
        assert torch.count_nonzero(head[-1].bias) == 0
    assert all(layer.norm_first is False for layer in model.encoder_layers)
    assert model.encoder_norm is None
    assert isinstance(model.decoder_final_norm, nn.LayerNorm)
    assert all(isinstance(layer.norm1, nn.LayerNorm) for layer in model.decoder_layers)
    assert hasattr(model, "query_content_1") and hasattr(model, "query_content_m")

    no_content = _model(recipe.__class__(**{**recipe.to_json(), "learn_query_content": False}))
    assert not hasattr(no_content, "query_content_1")
    assert not hasattr(no_content, "query_content_m")
    assert all("query_content" not in name for name, _ in no_content.named_parameters())


def test_7x7_supply_fails_nonempty_hybrid_targets():
    recipe = _recipe(num_queries=300, one_to_many_queries=1500)
    model = _model(recipe)
    level = _level(7, 7, 224, recipe.hidden_dim)
    target = DetectionTarget(
        boxes=torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
        labels=torch.tensor([0], dtype=torch.int64),
        ignore_boxes=torch.zeros((0, 4)),
        annotation_ids=(1,),
    )
    batch = DetectionBatch(
        rows=(SimpleNamespace(image_key="a"),),
        levels=((level,),),
        targets=(target,),
    )
    with pytest.raises(ValueError, match="insufficient eligible proposals"):
        model(batch)


def test_forward_shapes_and_finite_gradients_both_content_modes():
    for learned in (True, False):
        recipe = _recipe(learn_query_content=learned)
        model = _model(recipe)
        level = _level(20, 20, 224, recipe.hidden_dim)
        target = DetectionTarget(
            boxes=torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
            labels=torch.tensor([0], dtype=torch.int64),
            ignore_boxes=torch.zeros((0, 4)),
            annotation_ids=(1,),
        )
        batch = DetectionBatch(
            rows=(SimpleNamespace(image_key="a"),),
            levels=((level,),),
            targets=(target,),
        )
        output = model(batch)
        assert len(output.one_to_one) == 1
        assert len(output.one_to_many) == 1
        branch = output.one_to_one[0]
        assert branch.logits.shape[0] == 1 and branch.logits.shape[-1] == 1
        assert branch.active.shape == branch.logits.shape[:2]
        assert output.proposals.logits.shape[-1] == 1
        assert torch.isfinite(branch.logits).all()
        (branch.logits.sum() + branch.boxes.sum()).backward()
        grads = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
        assert grads and all(torch.isfinite(grad).all() for grad in grads)
        assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in model.decoder_layers.parameters())


def test_matching_query_batch_padding_is_inert():
    recipe = _recipe(decoder_layers=1, num_queries=300, one_to_many_queries=1500)
    for learned in (True, False):
        recipe = recipe.__class__(**{**recipe.to_json(), "learn_query_content": learned})
        model = _model(recipe)
        small = _level(4, 4, 224, recipe.hidden_dim)
        large = _level(7, 7, 224, recipe.hidden_dim)
        small_batch = DetectionBatch(
            rows=(SimpleNamespace(image_key="a"),),
            levels=((small,),),
            targets=None,
        )
        alone = model(small_batch)
        batched = model(
            DetectionBatch(
                rows=(SimpleNamespace(image_key="a"), SimpleNamespace(image_key="b")),
                levels=((small,), (large,)),
                targets=None,
            )
        )
        alone_branch = alone.one_to_one[0]
        batch_branch = batched.one_to_one[0]
        q_small = int(alone_branch.active[0].sum())
        assert q_small > 0
        assert int(batch_branch.active[0].sum()) == q_small
        assert int(batch_branch.active[1].sum()) > q_small
        torch.testing.assert_close(
            batch_branch.logits[0, :q_small], alone_branch.logits[0, :q_small]
        )
        torch.testing.assert_close(
            batch_branch.boxes[0, :q_small], alone_branch.boxes[0, :q_small]
        )
        assert torch.count_nonzero(batch_branch.logits[0, q_small:]) == 0
        assert torch.count_nonzero(batch_branch.boxes[0, q_small:]) == 0


def test_encoder_masks_unsupported_tokens_and_uses_positions():
    recipe = _recipe()
    model = _model(recipe)
    level = _level(4, 4, 64, recipe.hidden_dim)
    level.coverage[0, 0] = 0.0
    row = SimpleNamespace(image_key="a")
    first = model(DetectionBatch(rows=(row,), levels=((level,),), targets=None))
    perturbed = _level(4, 4, 64, recipe.hidden_dim)
    perturbed.coverage[0, 0] = 0.0
    perturbed.tensor[0, 0, 0] += 100.0
    second = model(DetectionBatch(rows=(row,), levels=((perturbed,),), targets=None))
    q = int(first.one_to_one[0].active[0].sum())
    torch.testing.assert_close(
        first.one_to_one[0].logits[0, :q], second.one_to_one[0].logits[0, :q]
    )
    # Actual centres feed positions; shifting them changes the result.
    shifted = _level(4, 4, 64, recipe.hidden_dim)
    shifted.coverage[0, 0] = 0.0
    from dataclasses import replace
    shifted = replace(shifted, centres_xy=shifted.centres_xy + 20.0)
    third = model(DetectionBatch(rows=(row,), levels=((shifted,),), targets=None))
    assert not torch.allclose(
        first.one_to_one[0].logits[0, :q], third.one_to_one[0].logits[0, :q]
    )


def test_padded_query_safe_diagonal_and_denoising_refusal():
    from otuformer.downstream.detect.decoder import DecoderLayer

    layer = DecoderLayer(hidden_dim=8, heads=2, ffn_dim=16, rpe_hidden_dim=4)
    hidden = torch.randn(2, 8, requires_grad=True)
    query_pos = torch.randn(2, 8)
    refs = torch.tensor([[16.0, 16.0, 8.0, 8.0], [20.0, 20.0, 8.0, 8.0]])
    memory = torch.randn(4, 8)
    key_centres = torch.tensor([[8.0, 8.0], [24.0, 8.0], [8.0, 24.0], [24.0, 24.0]])
    key_valid = torch.ones(4, dtype=torch.bool)
    active = torch.tensor([True, False])
    out = layer(
        hidden.unsqueeze(0),
        query_pos=query_pos.unsqueeze(0),
        references_pixels=refs.unsqueeze(0),
        memory=memory.unsqueeze(0),
        key_centres=key_centres.unsqueeze(0),
        key_valid=key_valid.unsqueeze(0),
        active=active.unsqueeze(0),
    )[0]
    assert torch.count_nonzero(out[1]) == 0
    out[0].sum().backward()
    assert torch.count_nonzero(hidden.grad[1]) == 0
    # Inert padded row: active row output is unchanged by its hidden content.
    hidden2 = hidden.detach().clone()
    hidden2[1] = torch.randn(8) * 50
    out2 = layer(
        hidden2.unsqueeze(0),
        query_pos=query_pos.unsqueeze(0),
        references_pixels=refs.unsqueeze(0),
        memory=memory.unsqueeze(0),
        key_centres=key_centres.unsqueeze(0),
        key_valid=key_valid.unsqueeze(0),
        active=active.unsqueeze(0),
    )[0]
    torch.testing.assert_close(out2[0].detach(), out[0].detach())
    model = _model()
    batch = DetectionBatch(
        rows=(SimpleNamespace(image_key="a"),),
        levels=((_level(4, 4, 64, model.recipe.hidden_dim),),),
        targets=None,
    )
    with pytest.raises(ValueError, match="denoising"):
        model(batch, denoising=object())


def test_look_forward_twice_detaches_internal_reference_for_last_layer_gradient():
    recipe = _recipe(decoder_layers=3, num_queries=20, one_to_many_queries=60)
    model = _model(recipe)
    level = _level(20, 20, 224, recipe.hidden_dim)
    target = DetectionTarget(
        boxes=torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
        labels=torch.tensor([0], dtype=torch.int64),
        ignore_boxes=torch.zeros((0, 4)),
        annotation_ids=(1,),
    )
    output = model(
        DetectionBatch(
            rows=(SimpleNamespace(image_key="a"),),
            levels=((level,),),
            targets=(target,),
        )
    )
    last_boxes = output.one_to_one[-1].boxes
    last_boxes.sum().backward()
    first_grad = model.bbox_heads[0][-1].weight.grad
    last_grad = model.bbox_heads[2][-1].weight.grad
    assert first_grad is None or torch.count_nonzero(first_grad) == 0
    assert last_grad is not None and torch.count_nonzero(last_grad) > 0
