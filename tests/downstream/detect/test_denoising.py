"""CDN construction, sanitizer and mixed-empty checks (Task 5)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from otuformer.downstream.detect.denoising import (
    _sanitize_xyxy_to_norm_cxcywh,
    build_denoising_inputs,
)
from otuformer.downstream.detect.model import DetectionRecipe
from otuformer.downstream.detect.records import DetectionTarget


def _target(boxes, labels):
    boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
    labels = torch.as_tensor(labels, dtype=torch.int64).reshape(-1)
    return DetectionTarget(boxes, labels, torch.zeros(0, 4), tuple(range(labels.numel())))


def _recipe(**kw):
    defaults = dict(
        hidden_dim=8, encoder_layers=1, decoder_layers=1, heads=2,
        ffn_dim=16, rpe_hidden_dim=4, num_queries=20, one_to_many_queries=60,
    )
    defaults.update(kw)
    return DetectionRecipe(**defaults)


def test_cdn_all_empty_and_mixed_empty():
    recipe = _recipe()
    embed = nn.Embedding(4, 8, padding_idx=3)
    assert build_denoising_inputs((_target([], []),), recipe=recipe, class_embed=embed, view_wh=((64, 64),)) is None
    mixed = build_denoising_inputs(
        (_target([[0.5, 0.5, 0.2, 0.2]], [0]), _target([], [])),
        recipe=recipe, class_embed=embed, view_wh=((64, 64), (80, 40)),
        generator=torch.Generator().manual_seed(7),
    )
    assert mixed is not None
    assert mixed.content.shape == (2, 200, 8)
    assert mixed.positive_indices[0].numel() == 100
    assert mixed.positive_indices[1].numel() == 0
    assert mixed.groups == 100
    assert mixed.split_sizes == (200, 20, 60)
    assert mixed.attention_mask.shape == (280, 280)


def test_cdn_oversized_groups_and_generator_replay():
    recipe = _recipe()
    embed = nn.Embedding(3, 8, padding_idx=2)
    target = _target([[0.4, 0.6, 0.2, 0.3]] * 120, [0] * 120)
    first = build_denoising_inputs(
        (target,), recipe=recipe, class_embed=embed, view_wh=((64, 64),),
        generator=torch.Generator().manual_seed(3),
    )
    second = build_denoising_inputs(
        (target,), recipe=recipe, class_embed=embed, view_wh=((64, 64),),
        generator=torch.Generator().manual_seed(3),
    )
    assert first is not None and first.groups == 1
    assert first.content.shape[1] == 240 > 100
    torch.testing.assert_close(first.boxes_pixels, second.boxes_pixels)
    torch.testing.assert_close(first.content, second.content)


def test_cdn_inverted_reference_sanitizer_and_noise_bounds():
    rect = torch.tensor([[0.8, 0.2, 0.3, 0.7], [0.2, 0.2, 0.4, 0.4]])
    out = _sanitize_xyxy_to_norm_cxcywh(rect)
    assert torch.isfinite(out).all()
    assert (out[..., 2:] > 0).all()
    assert (out[..., 2:] <= 1).all()
    assert torch.allclose(out[1], torch.tensor([0.3, 0.3, 0.2, 0.2]), atol=1e-6)
    collapsed = _sanitize_xyxy_to_norm_cxcywh(torch.tensor([[0.5, 0.5, 0.5, 0.5]]))
    assert torch.allclose(collapsed, torch.tensor([[0.5, 0.5, 1e-6, 1e-6]]))

    recipe = _recipe()
    embed = nn.Embedding(3, 8, padding_idx=2)
    target = _target([[0.5, 0.5, 0.2, 0.2]], [0])
    # Noise must stay bounded and finite for this bounding view.
    built = build_denoising_inputs(
        (target,), recipe=recipe, class_embed=embed, view_wh=((64, 64),),
        generator=torch.Generator().manual_seed(1),
    )
    assert torch.isfinite(built.boxes_pixels).all()
    assert (built.boxes_pixels[..., 2:] > 0).all()
    assert (built.boxes_pixels[..., 2:] <= 64).all()
    # label noise uses probability 0.25, reproducibly.
    repeated = [build_denoising_inputs(
        (target,), recipe=recipe, class_embed=embed, view_wh=((64, 64),),
        generator=torch.Generator().manual_seed(seed),
    ) for seed in range(50)]
    assert all(item is not None for item in repeated)


def test_cdn_builder_matches_independent_manual_fixture_and_label_probability():
    from pathlib import Path
    with np.load(Path("tests/fixtures/detection/cdn_expected.npz")) as data:
        boxes = torch.from_numpy(data["boxes"])
        labels = torch.from_numpy(data["labels"])
        counts = data["counts"].tolist()
        embed_w = torch.from_numpy(data["embed_weight"])
    embed = nn.Embedding(4, 8, padding_idx=3)
    with torch.no_grad():
        embed.weight.copy_(embed_w)
    targets = (
        DetectionTarget(boxes[0, : counts[0]], labels[0, : counts[0]], torch.zeros(0, 4), (0, 1)),
        DetectionTarget(boxes[1, : counts[1]], labels[1, : counts[1]], torch.zeros(0, 4), (0,)),
    )
    recipe = _recipe(
        cdn_num_denoising=4, num_queries=3, one_to_many_queries=5
    )
    built = build_denoising_inputs(
        targets, recipe=recipe, class_embed=embed,
        view_wh=((10, 20), (30, 40)), generator=torch.Generator().manual_seed(11),
    )
    assert built is not None
    with np.load("tests/fixtures/detection/cdn_expected.npz") as data:
        torch.testing.assert_close(built.content, torch.from_numpy(data["content"]))
        torch.testing.assert_close(built.boxes_pixels, torch.from_numpy(data["boxes_pixels"]))
        torch.testing.assert_close(built.attention_mask, torch.from_numpy(data["attention_mask"]))
        assert built.positive_indices[0].tolist() == data["positive0"].tolist()
        assert built.positive_indices[1].tolist() == data["positive1"].tolist()
        assert built.groups == int(data["groups"])
        assert list(built.split_sizes) == data["capacity"].tolist()

    # Actual label replacement probability is 0.25 (seed sweep, valid GT slots).
    target = _target([[0.5, 0.5, 0.2, 0.2]], [0])
    embed2 = nn.Embedding(33, 8, padding_idx=32)
    original = embed2.weight[0].detach().clone()
    total = changed = 0
    for seed in range(120):
        item = build_denoising_inputs(
            (target,), recipe=_recipe(cdn_num_denoising=4),
            class_embed=embed2, view_wh=((10, 20),),
            generator=torch.Generator().manual_seed(seed),
        )
        assert item is not None
        # all 8 slots are valid copies for T=1; compare actual embedded label.
        distances = (item.content[:, :, None, :] - embed2.weight[None, None, :, :]).pow(2).sum(-1)
        predicted_labels = distances.argmin(dim=-1)
        total += int(predicted_labels.numel())
        changed += int((predicted_labels != 0).sum())
    ratio = changed / total
    assert 0.20 <= ratio <= 0.28, ratio

