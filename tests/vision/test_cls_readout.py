"""Shared runtime tests for global CLS readout capture and aggregation."""

from __future__ import annotations

import pytest
import torch

from otuformer.vision.cls_readout import (
    ClsReadout,
    ClsReadoutSources,
    capture_cls_readout_sources,
)
from otuformer.vision.features import (
    CLSFeatureForward,
    cls_feature_contract_sha256,
    resolve_cls_readout_choice,
    resolve_cls_readout_contract,
)
from otuformer.vision.model import OTUFormerEncoder


def _encoder():
    model = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224",
        out_dim=8,
        pretrained=False,
        img_size=32,
    )
    model.eval()
    return model


def _contract(encoder, preset, aggregation, patch=False, l2=False):
    choice = resolve_cls_readout_choice(preset, aggregation, patch)
    return resolve_cls_readout_contract(
        encoder,
        32,
        choice,
        normalization={"mean": [], "std": [], "space": "unspecified"},
        model_identity={},
        l2=l2,
    )


def _images(seed=0, batch=2):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, 3, 32, 32, generator=generator)


def test_capture_one_forward_and_norm_called_once_per_source_plus_patch():
    encoder = _encoder()
    contract = _contract(encoder, "last4", "concat", patch=True)
    calls = []
    forward_calls = []
    handle_norm = encoder.backbone.norm.register_forward_hook(
        lambda *args: calls.append(1)
    )
    handle_block = encoder.backbone.blocks[11].register_forward_hook(
        lambda *args: forward_calls.append(1)
    )
    try:
        sources = capture_cls_readout_sources(
            encoder,
            contract,
            _images(),
            patch_support=torch.ones(2, 2, 2),
        )
    finally:
        handle_norm.remove()
        handle_block.remove()
    assert len(calls) == 5  # four selected CLS sources + one patch token set
    assert len(forward_calls) == 1  # one pass over the final block
    assert len(sources.cls_layers) == 4
    assert sources.patch_pooled is not None
    assert sources.patch_pooled.shape == (2, 192)


def test_last_per_layer_equals_legacy_final_normalized_cls_bit_for_bit():
    encoder = _encoder()
    v1 = _contract(encoder, "last", "per-layer")
    images = _images()
    legacy = CLSFeatureForward(encoder, v1)(images)[0]
    sources = capture_cls_readout_sources(encoder, v1, images)
    assert torch.equal(sources.cls_layers[0], legacy)


def test_mean_concat_and_weighted_sum_semantics():
    encoder = _encoder()
    images = _images()
    mean_contract = _contract(encoder, "last4", "mean")
    sources = capture_cls_readout_sources(encoder, mean_contract, images)
    mean = ClsReadout(mean_contract)(sources)
    expected = torch.stack(sources.cls_layers, dim=0).mean(dim=0)
    assert torch.allclose(mean, expected, atol=0, rtol=0)

    concat_contract = _contract(encoder, "last4", "concat")
    concat = ClsReadout(concat_contract)(sources)
    assert torch.equal(concat, torch.cat(sources.cls_layers, dim=-1))

    weighted_contract = _contract(encoder, "last4", "weighted-sum")
    module = ClsReadout(weighted_contract)
    assert module.layer_weight_logits.shape == (4,)
    assert torch.equal(module.layer_weight_logits.detach(), torch.zeros(4))
    weighted = module(sources)
    assert torch.allclose(weighted, mean, atol=1e-7, rtol=0)
    assert cls_feature_contract_sha256(weighted_contract) != cls_feature_contract_sha256(
        mean_contract
    )
    # A changed weight vector changes the fused result.
    with torch.no_grad():
        module.layer_weight_logits.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert not torch.allclose(module(sources), mean, atol=1e-5)


def test_weighted_sum_gradients_reach_logits_and_selected_blocks_and_norm():
    encoder = _encoder()
    contract = _contract(encoder, "last4", "concat", patch=False)
    weighted = _contract(encoder, "last4", "weighted-sum")
    images = _images()
    sources = capture_cls_readout_sources(encoder, weighted, images)
    module = ClsReadout(weighted)
    loss = module(sources).square().sum()
    loss.backward()
    assert module.layer_weight_logits.grad is not None
    assert torch.isfinite(module.layer_weight_logits.grad).all()
    assert any(
        parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
        for parameter in encoder.backbone.blocks[8].parameters()
    )
    assert any(
        parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
        for parameter in encoder.backbone.norm.parameters()
    )
    # The selected blocks participate in the single forward and receive grads.
    assert any(
        parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
        for parameter in encoder.backbone.blocks[11].parameters()
    )


def test_frozen_inputs_still_train_logits_and_patch_pooling_uses_fractional_weights():
    encoder = _encoder()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    contract = _contract(encoder, "last4", "weighted-sum", patch=True)
    images = _images()
    support = torch.tensor(
        [[[1.0, 0.5], [0.25, 0.0]], [[1.0, 1.0], [1.0, 1.0]]]
    )
    sources = capture_cls_readout_sources(
        encoder, contract, images, patch_support=support
    )
    module = ClsReadout(contract)
    output = module(sources)
    assert output.shape == (2, 384)
    assert output.requires_grad
    output.square().sum().backward()
    assert module.layer_weight_logits.grad is not None
    assert torch.isfinite(module.layer_weight_logits.grad).all()

    # Pooled patch equals the manually weighted mean over spatial tokens only.
    backbone = encoder.backbone
    captured = {}

    def hook(module, inputs, output):
        captured["last"] = output

    handle = backbone.blocks[11].register_forward_hook(hook)
    try:
        with torch.no_grad():
            backbone.forward_features(images)
    finally:
        handle.remove()
    patch = captured["last"][:, contract.prefix_tokens :, :]
    patch = backbone.norm(patch)
    flat = support.reshape(2, 4, 1)
    expected = (patch * flat).sum(1) / flat.sum(1)
    assert torch.allclose(sources.patch_pooled, expected, atol=1e-6, rtol=1e-6)
    assert torch.allclose(module(sources)[:, 192:], expected, atol=1e-6)


def test_patch_after_cls_including_last_and_zero_support_rejected():
    encoder = _encoder()
    contract = _contract(encoder, "last", "per-layer", patch=True)
    images = _images()
    sources = capture_cls_readout_sources(
        encoder, contract, images, patch_support=torch.ones(2, 2, 2)
    )
    output = ClsReadout(contract)(sources)
    assert output.shape == (2, 384)
    assert torch.allclose(output[:, :192], sources.cls_layers[0])
    assert torch.allclose(output[:, 192:], sources.patch_pooled)

    with pytest.raises(ValueError, match="no positive valid patch support"):
        capture_cls_readout_sources(
            encoder, contract, images, patch_support=torch.zeros(2, 2, 2)
        )
    with pytest.raises(ValueError, match="requires exact patch support"):
        capture_cls_readout_sources(encoder, contract, images)


def test_fitted_state_validation_and_fixed_weights_rejected():
    encoder = _encoder()
    fixed = _contract(encoder, "last4", "mean")
    with pytest.raises(ValueError, match="takes no fitted"):
        ClsReadout(fixed, {"layer_weight_logits": torch.zeros(4)})
    weighted = _contract(encoder, "last4", "weighted-sum")
    module = ClsReadout(
        weighted, {"layer_weight_logits": torch.arange(4, dtype=torch.float32)}
    )
    assert torch.equal(
        module.fitted_state()["layer_weight_logits"],
        torch.arange(4, dtype=torch.float32),
    )
    for bad in (
        torch.zeros(3),
        torch.zeros(4, dtype=torch.float64),
        torch.tensor([1.0, float("nan"), 0.0, 0.0]),
    ):
        with pytest.raises(ValueError):
            ClsReadout(weighted, {"layer_weight_logits": bad})


def test_l2_after_aggregation_and_unknown_sources_rejected():
    encoder = _encoder()
    contract = _contract(encoder, "last4", "mean", l2=True)
    assert contract.l2_order == "after-aggregation"
    images = _images()
    sources = capture_cls_readout_sources(encoder, contract, images)
    output = ClsReadout(contract)(sources)
    expected = torch.stack(sources.cls_layers, 0).mean(0)
    expected = expected / expected.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    assert torch.allclose(output, expected)
    with pytest.raises(ValueError, match="needs 4"):
        ClsReadout(contract)(
            ClsReadoutSources(cls_layers=sources.cls_layers[:2], patch_pooled=None)
        )
