"""Hybrid six-repeat and combined CDN isolation checks (Task 5)."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from otuformer.downstream.detect.criterion import detection_losses
from otuformer.downstream.detect.denoising import build_denoising_inputs, denoising_identity
from otuformer.downstream.detect.model import DetectionRecipe, build_detector
from otuformer.downstream.detect.records import (
    BranchOutput, CategoryMap, DetectionBatch, DetectionTarget, DetectorOutput,
)
from otuformer.vision.spatial_fusion import resolve_spatial_fusion

from tests.downstream.detect.test_model import _level


def _target():
    return DetectionTarget(
        boxes=torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
        labels=torch.tensor([0]),
        ignore_boxes=torch.zeros(0, 4),
        annotation_ids=(1,),
    )


def _recipe(**kw):
    defaults = dict(
        hidden_dim=8, encoder_layers=1, decoder_layers=1, heads=2,
        ffn_dim=16, rpe_hidden_dim=4, num_queries=20, one_to_many_queries=60,
    )
    defaults.update(kw)
    return DetectionRecipe(**defaults)


def _model(recipe):
    fusion = resolve_spatial_fusion(
        ("blocks.11",), (recipe.hidden_dim,), kind="single-stage", aggregation=None
    )
    return build_detector(
        recipe, fusion, categories=CategoryMap(("Head",), (7,)),
        executed_prefix=1, device=torch.device("cpu"),
    )


def test_hybrid_repeats_six_without_repeating_cdn_and_mask_boundaries():
    recipe = _recipe(target_repetitions=6)
    embed = torch.nn.Embedding(2, 8, padding_idx=1)
    denoising = build_denoising_inputs(
        (_target(),), recipe=recipe, class_embed=embed, view_wh=((64, 64),),
        generator=torch.Generator().manual_seed(0),
    )
    assert denoising is not None
    qdn, one_cap, many_cap = denoising.split_sizes
    mask = denoising.attention_mask
    assert mask.shape == (qdn + one_cap + many_cap,) * 2
    assert bool(mask[qdn:, :qdn].all())  # matching cannot read CDN
    assert bool(mask[qdn : qdn + one_cap, qdn + one_cap :].all())
    assert bool(mask[qdn + one_cap :, qdn : qdn + one_cap].all())
    group_size = 2 * denoising.metadata["max_gt"]
    for group in range(denoising.groups):
        start = group * group_size
        stop = (group + 1) * group_size
        assert bool(mask[start:stop, :start].all())
        assert bool(mask[start:stop, stop:qdn].all())
        assert not bool(mask[start:stop, start:stop].any())
    # CDN may read matching queries.
    assert not bool(mask[:qdn, qdn:].any())

    # one-to-many branch normalizes by 6*T; denoising by T*g.
    many_logits = torch.zeros(1, 6, 1, requires_grad=True)
    many_boxes = torch.zeros(1, 6, 4)
    many_boxes[..., 0] = 0.4
    many_boxes[..., 1] = 0.5
    many_boxes[..., 2:] = 0.2
    many = BranchOutput(many_logits, many_boxes, torch.ones(1, 6, dtype=torch.bool))
    one = BranchOutput(
        torch.zeros(1, 1, 1, requires_grad=True),
        torch.tensor([[[0.4, 0.5, 0.2, 0.2]]]),
        torch.ones(1, 1, dtype=torch.bool),
    )
    proposals = BranchOutput(
        torch.zeros(1, 1, 1, requires_grad=True),
        torch.tensor([[[0.5, 0.5, 0.2, 0.2]]]),
        torch.tensor([[True]]),
    )
    dn_logits = torch.zeros(1, qdn, 1, requires_grad=True)
    dn_boxes = torch.zeros(1, qdn, 4)
    dn_boxes[..., 0] = 0.3
    dn_boxes[..., 1] = 0.5
    dn_boxes[..., 2:] = 0.2
    dn = BranchOutput(dn_logits, dn_boxes, torch.ones(1, qdn, dtype=torch.bool))
    output = DetectorOutput(
        one_to_one=(one,), one_to_many=(many,), proposals=proposals,
        denoising=(dn,), metadata={"denoising": denoising_identity(denoising)},
    )
    losses = detection_losses(output, (_target(),), recipe=recipe, denoising=denoising)
    # Numerical denominators: one-to-one raw T=1, hybrid 6*T=6, CDN T*g=100.
    # one: L1=.1 * 5 / 1 = .5; hybrid: 6*.1*5/6 = .5; CDN: 100*.2*5/100 = 1.0.
    assert torch.isclose(losses["one_to_one_0_bbox"], torch.tensor(0.5), atol=1e-6)
    assert torch.isclose(losses["one_to_many_0_bbox"], torch.tensor(0.5), atol=1e-6)
    assert torch.isclose(losses["denoising_0_bbox"], torch.tensor(1.0), atol=1e-6)
    losses["loss"].backward()
    for tensor in (many_logits, dn_logits):
        assert torch.isfinite(tensor.grad).all()


def test_model_cdn_integration_metadata_mismatch_and_hybrid_attention():
    recipe = _recipe(decoder_layers=2, num_queries=20, one_to_many_queries=60)
    model = _model(recipe)
    level = _level(4, 4, 64, recipe.hidden_dim)
    target = _target()
    batch = DetectionBatch(
        rows=(SimpleNamespace(image_key="a"),), levels=((level,),), targets=(target,)
    )
    denoising = build_denoising_inputs(
        (target,), recipe=recipe, class_embed=model.class_embed,
        view_wh=((64, 64),), generator=torch.Generator().manual_seed(5),
    )
    assert denoising is not None
    plain = model(batch)
    output = model(batch, denoising=denoising)
    assert len(output.denoising) == recipe.decoder_layers
    assert output.metadata["denoising"] == denoising_identity(denoising)
    # Matching query outputs are isolated from CDN in the combined decoder.
    plain_logits = plain.one_to_one[-1].logits
    cdn_logits = output.one_to_one[-1].logits
    torch.testing.assert_close(
        cdn_logits[output.one_to_one[-1].active],
        plain_logits[plain.one_to_one[-1].active],
        atol=1e-5, rtol=1e-4,
    )
    losses = detection_losses(model(batch, denoising=denoising), (target,), recipe=recipe, denoising=denoising)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert torch.isfinite(next(model.parameters()).grad).all()
    tampered = denoising.__class__(
        denoising.content, denoising.boxes_pixels, denoising.attention_mask,
        denoising.positive_indices, denoising.groups, denoising.split_sizes,
        dict(denoising.metadata, groups=denoising.groups + 1),
    )
    import pytest
    with pytest.raises(ValueError, match="does not correspond"):
        detection_losses(output, (target,), recipe=recipe, denoising=tampered)


def test_capacity_failure_is_per_image():
    import pytest
    recipe = _recipe(num_queries=20, one_to_many_queries=60)
    model = _model(recipe)
    level = _level(4, 4, 64, recipe.hidden_dim)
    good = DetectionTarget(
        torch.tensor([[0.5, 0.5, 0.2, 0.2]]), torch.tensor([0]),
        torch.zeros(0, 4), (1,),
    )
    bad = DetectionTarget(
        torch.tensor([[0.5, 0.5, 0.1, 0.1]]).repeat(100, 1),
        torch.zeros(100, dtype=torch.int64),
        torch.zeros(0, 4), tuple(range(100)),
    )
    batch = DetectionBatch(
        rows=(SimpleNamespace(image_key="good"), SimpleNamespace(image_key="bad")),
        levels=((level,), (level,)),
        targets=(good, bad),
    )
    with pytest.raises(ValueError, match="insufficient eligible proposals"):
        model(batch)


def test_three_layer_look_forward_twice_outer_gradient_and_finite_difference():
    recipe = _recipe(decoder_layers=3, cdn_num_denoising=4)
    model = _model(recipe)
    model.eval()
    level = _level(4, 4, 64, recipe.hidden_dim)
    target = _target()
    batch = DetectionBatch(
        rows=(SimpleNamespace(image_key="a"),), levels=((level,),), targets=(target,)
    )
    denoising = build_denoising_inputs(
        (target,), recipe=recipe, class_embed=model.class_embed,
        view_wh=((64, 64),), generator=torch.Generator().manual_seed(2),
    )
    out = model(batch, denoising=denoising)
    loss = out.denoising[-1].boxes.sum()
    loss.backward()
    grads = [head[-1].bias.grad for head in model.bbox_heads[:3]]
    assert grads[0] is None or torch.count_nonzero(grads[0]) == 0
    assert grads[1] is not None and torch.count_nonzero(grads[1]) > 0
    assert grads[2] is not None and torch.count_nonzero(grads[2]) > 0
    # Independent finite-difference expectation for the selected previous-head bias.
    bias = model.bbox_heads[1][-1].bias
    original = bias[0].detach().clone()
    eps = 1e-3
    with torch.no_grad():
        bias[0] = original + eps
        plus = model(batch, denoising=denoising).denoising[-1].boxes.sum().item()
        bias[0] = original - eps
        minus = model(batch, denoising=denoising).denoising[-1].boxes.sum().item()
        bias[0] = original
    numeric = (plus - minus) / (2 * eps)
    assert torch.isclose(grads[1][0], torch.tensor(numeric), atol=2e-2, rtol=5e-2)

    # Shared repair also gives ordinary look-forward-twice gradients.
    plain = model(DetectionBatch(
        rows=(SimpleNamespace(image_key="a"),), levels=((level,),), targets=(target,)
    ))
    plain.one_to_one[-1].boxes.sum().backward()
    plain_grads = [head[-1].bias.grad for head in model.bbox_heads[:3]]
    assert plain_grads[1] is not None and torch.count_nonzero(plain_grads[1]) > 0
    assert plain_grads[2] is not None and torch.count_nonzero(plain_grads[2]) > 0


def test_cdn_class_embedding_normal_foreground_zero_padding_both_modes():
    for learn in (True, False):
        recipe = _recipe(learn_query_content=learn, cdn_num_denoising=4)
        torch.manual_seed(17)
        first = _model(recipe)
        torch.manual_seed(17)
        second = _model(recipe)
        torch.testing.assert_close(first.class_embed.weight, second.class_embed.weight)
        assert torch.count_nonzero(first.class_embed.weight[-1]) == 0
        assert torch.count_nonzero(first.class_embed.weight[:-1]) > 0
        level = _level(4, 4, 64, recipe.hidden_dim)
        target = _target()
        batch = DetectionBatch(
            rows=(SimpleNamespace(image_key="a"),), levels=((level,),), targets=(target,)
        )
        denoising = build_denoising_inputs(
            (target,), recipe=recipe, class_embed=first.class_embed,
            view_wh=((64, 64),), generator=torch.Generator().manual_seed(1),
        )
        out = first(batch, denoising=denoising)
        (out.denoising[-1].logits.sum() + out.denoising[-1].boxes.sum() + out.one_to_one[-1].logits.sum()).backward()
        grad = first.class_embed.weight.grad
        assert grad is not None
        assert torch.count_nonzero(grad[-1]) == 0
        assert torch.count_nonzero(grad[:-1]) > 0


def test_variable_q1_qm_combined_cdn_isolation_outputs_and_gradients():
    recipe = _recipe(
        decoder_layers=2, num_queries=70, one_to_many_queries=60,
        cdn_num_denoising=4,
    )
    model = _model(recipe)
    model.eval()
    first = _level(4, 4, 64, recipe.hidden_dim)
    second = _level(5, 5, 64, recipe.hidden_dim)
    target = _target()
    empty = DetectionTarget(
        torch.zeros(0, 4), torch.zeros(0, dtype=torch.int64),
        torch.zeros(0, 4), (),
    )
    batch_targets = (empty, target)
    rows = (SimpleNamespace(image_key="a"), SimpleNamespace(image_key="b"))
    batch = DetectionBatch(rows=rows, levels=((first,), (second,)), targets=batch_targets)
    denoising = build_denoising_inputs(
        batch_targets, recipe=recipe, class_embed=model.class_embed,
        view_wh=((64, 64), (64, 64)), generator=torch.Generator().manual_seed(8),
    )
    output = model(batch, denoising=denoising)
    q1s = [output.metadata["images"][i]["q1"] for i in range(2)]
    qms = [output.metadata["images"][i]["q_many"] for i in range(2)]
    assert q1s[0] != q1s[1] and qms[0] != qms[1]
    for image_index, level in enumerate((first, second)):
        single = model(DetectionBatch(
            rows=(rows[image_index],), levels=((level,),),
            targets=(batch_targets[image_index],),
        ))
        for branch in ("one_to_one", "one_to_many"):
            for layer_index in range(recipe.decoder_layers):
                combined_layer = getattr(output, branch)[layer_index]
                single_layer = getattr(single, branch)[layer_index]
                q = int(single_layer.active[0].sum())
                assert combined_layer.active[image_index, q:].sum() == 0
                torch.testing.assert_close(
                    combined_layer.logits[image_index, :q],
                    single_layer.logits[0, :q], atol=1e-5, rtol=1e-4,
                )
                torch.testing.assert_close(
                    combined_layer.boxes[image_index, :q],
                    single_layer.boxes[0, :q], atol=1e-5, rtol=1e-4,
                )
    # Matching-only loss cannot leak gradient into CDN content/class_embedding.
    model.zero_grad()
    matching_loss = sum(
        branch.logits[branch.active].sum()
        for branch in (output.one_to_one[-1], output.one_to_many[-1])
    )
    matching_loss.backward()
    assert model.class_embed.weight.grad is None or torch.count_nonzero(model.class_embed.weight.grad) == 0
    combined_grad = [
        p.grad.detach().clone() if p.grad is not None else None
        for p in model.parameters()
    ]
    model.zero_grad()
    singles = 0.0
    for image_index, level in enumerate((first, second)):
        single = model(DetectionBatch(
            rows=(rows[image_index],), levels=((level,),),
            targets=(batch_targets[image_index],),
        ))
        singles = singles + sum(
            branch.logits[branch.active].sum()
            for branch in (single.one_to_one[-1], single.one_to_many[-1])
        )
    singles.backward()
    for parameter, grad in zip(model.parameters(), combined_grad):
        if grad is not None and parameter.grad is not None:
            torch.testing.assert_close(grad, parameter.grad, atol=1e-4, rtol=1e-2)


def test_cdn_ignore_policy_is_explicit_and_retains_padded_background_rows():
    from types import SimpleNamespace
    recipe = _recipe(cdn_num_denoising=4)
    model = _model(recipe)
    embed = model.class_embed
    pos = DetectionTarget(
        torch.tensor([[0.5, 0.5, 0.2, 0.2]]), torch.tensor([0]),
        torch.zeros(0, 4), (1,),
    )
    empty = DetectionTarget(
        torch.zeros(0, 4), torch.zeros(0, dtype=torch.int64),
        torch.zeros(0, 4), (),
    )
    empty_ignore = DetectionTarget(
        torch.zeros(0, 4), torch.zeros(0, dtype=torch.int64),
        torch.tensor([[0.0, 0.0, 1.0, 1.0]]), (),
    )
    denoising = build_denoising_inputs(
        (pos, empty), recipe=recipe, class_embed=embed,
        view_wh=((64, 64), (64, 64)), generator=torch.Generator().manual_seed(4),
    )
    qdn = denoising.split_sizes[0]
    logits = torch.zeros(2, 1, 1, requires_grad=True)
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]], [[0.5, 0.5, 0.8, 0.8]]])
    active = torch.tensor([[True], [True]])
    branch = BranchOutput(logits, boxes, active)
    dn_logits = torch.zeros(2, qdn, 1, requires_grad=True)
    dn_boxes = torch.full((2, qdn, 4), 0.5)
    dn_boxes[..., 2:] = 0.2
    dn = BranchOutput(dn_logits, dn_boxes, torch.ones(2, qdn, dtype=torch.bool))
    output = DetectorOutput(
        (branch,), (), branch, (dn,),
        {"denoising": denoising_identity(denoising)},
    )
    no_ignore = detection_losses(output, (pos, empty), recipe=recipe, denoising=denoising)
    with_ignore = detection_losses(output, (pos, empty_ignore), recipe=recipe, denoising=denoising)
    # Ordinary matching ignores the unmatched full-overlap query.
    assert not torch.isclose(no_ignore["one_to_one_0_vfl"], with_ignore["one_to_one_0_vfl"])
    # CDN explicitly retains upstream background/padding rows, including the
    # empty image's padded rows; ignore rectangles do not alter CDN loss.
    for name in ("denoising_0_vfl", "denoising_0_bbox", "denoising_0_giou"):
        torch.testing.assert_close(no_ignore[name], with_ignore[name])
    assert no_ignore["denoising_0_vfl"] > 0
    no_ignore["loss"].backward()
    # The empty image's padded CDN rows still receive background gradients.
    assert torch.count_nonzero(dn_logits.grad[1]) > 0
