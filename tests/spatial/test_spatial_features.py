"""Verified complete-block feature grids and bilinear grid sampling."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from otuformer.vision.model import OTUFormerEncoder
from otuformer.vision.features import (
    FeatureContract,
    LayerSpec,
    SpatialFeatureForward,
    aggregate_feature_tensors,
    describe_feature_layers,
    get_module_by_name,
    resolve_feature_contract,
    resolve_feature_layers,
    resolve_feature_pipeline,
    resolve_representations,
    sample_grid_features,
)


def tiny_encoder(reg_tokens: int | None = None, image_size: int = 32) -> OTUFormerEncoder:
    torch.manual_seed(0)
    encoder = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224",
        out_dim=8,
        pretrained=False,
        img_size=image_size,
        reg_tokens=reg_tokens,
    )
    return encoder.eval()


def contract_for(
    encoder: OTUFormerEncoder,
    layers=("blocks.0", "blocks.1"),
    *,
    norm: str = "backbone",
    l2: bool = False,
    image_size: int = 32,
) -> FeatureContract:
    return resolve_feature_contract(
        encoder,
        image_size,
        layers,
        norm=norm,
        l2=l2,
        model_identity={"architecture": "tiny", "weights": "random-test"},
        normalization={"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
    )


def fixed_input(size: int = 32, seed: int = 3) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(1, 3, size, size, generator=generator)


def block_grid_expected(
    encoder: OTUFormerEncoder, x: torch.Tensor, index: int, *, norm: str
) -> torch.Tensor:
    """Test oracle: run the real modules and record one block's output."""
    backbone = encoder.backbone
    patches = backbone.patch_embed(x)
    tokens = backbone._pos_embed(patches)
    tokens = backbone.patch_drop(tokens)
    tokens = backbone.norm_pre(tokens)
    captured = None
    for position, block in enumerate(backbone.blocks):
        tokens = block(tokens)
        if position == index:
            captured = tokens
            break
    assert captured is not None
    if norm == "backbone":
        captured = backbone.norm(captured)
    prefix = int(backbone.num_prefix_tokens)
    patch = captured[:, prefix:, :]
    grid_h = int(x.shape[-2]) // int(backbone.patch_embed.patch_size[0])
    grid_w = int(x.shape[-1]) // int(backbone.patch_embed.patch_size[1])
    batch, channels = int(patch.shape[0]), int(patch.shape[-1])
    return patch.reshape(batch, grid_h, grid_w, channels)


def test_selected_blocks_equal_real_module_outputs():
    encoder = tiny_encoder()
    x = fixed_input()
    contract = contract_for(encoder)
    forward = SpatialFeatureForward(encoder, contract)

    with torch.no_grad():
        outputs = forward(x)

    assert len(outputs) == 2
    for order, index in enumerate((0, 1)):
        expected = block_grid_expected(encoder, x, index, norm="backbone")
        assert outputs[order].shape == expected.shape
        assert outputs[order].shape[:2] == (1, 2)  # 32x32 input, patch 16 -> 2x2
        torch.testing.assert_close(outputs[order], expected)
        assert torch.isfinite(outputs[order]).all()


def test_final_block_matches_ordinary_final_spatial_output():
    encoder = tiny_encoder()
    x = fixed_input()
    contract = contract_for(encoder, layers=("blocks.11",))
    forward = SpatialFeatureForward(encoder, contract)
    with torch.no_grad():
        (grid,) = forward(x)
        tokens = encoder.backbone.forward_features(x)
    prefix = int(encoder.backbone.num_prefix_tokens)
    patch = tokens[:, prefix:, :]
    channels = patch.shape[-1]
    expected = patch.reshape(1, 2, 2, channels)
    torch.testing.assert_close(grid, expected)


def test_request_order_is_preserved_and_blocks_run_once():
    encoder = tiny_encoder()
    x = fixed_input()
    calls: list[int] = []
    handles = [
        block.register_forward_hook(
            lambda module, inputs, output, index=index: calls.append(index)
        )
        for index, block in enumerate(encoder.backbone.blocks)
    ]
    try:
        contract = contract_for(encoder, layers=("blocks.1", "blocks.0"))
        with torch.no_grad():
            outputs = SpatialFeatureForward(encoder, contract)(x)
    finally:
        for handle in handles:
            handle.remove()

    assert calls == list(range(12))  # one execution per block, no fusion
    expected_first = block_grid_expected(encoder, x, 1, norm="backbone")
    expected_second = block_grid_expected(encoder, x, 0, norm="backbone")
    torch.testing.assert_close(outputs[0], expected_first)
    torch.testing.assert_close(outputs[1], expected_second)


def test_register_tokens_never_become_pixels():
    encoder = tiny_encoder(reg_tokens=4)
    assert int(encoder.backbone.num_prefix_tokens) == 5
    x = fixed_input()
    contract = contract_for(encoder, layers=("blocks.1",))
    assert contract.prefix_tokens == 5
    with torch.no_grad():
        (grid,) = SpatialFeatureForward(encoder, contract)(x)
    expected = block_grid_expected(encoder, x, 1, norm="backbone")
    assert grid.shape == (1, 2, 2, expected.shape[-1])
    torch.testing.assert_close(grid, expected)


def test_norm_metadata_records_resolved_module_identity():
    encoder = tiny_encoder()
    contract = contract_for(encoder)
    norm = encoder.backbone.norm
    qualname = f"{type(norm).__module__}.{type(norm).__qualname__}"
    assert contract.norm == "backbone"
    assert contract.norm_module == {"path": "norm", "qualname": qualname}

    none_contract = contract_for(encoder, layers=("blocks.0",), norm="none")
    assert none_contract.norm_module is None
    with torch.no_grad():
        (raw,) = SpatialFeatureForward(encoder, none_contract)(fixed_input())
    expected = block_grid_expected(encoder, fixed_input(), 0, norm="none")
    torch.testing.assert_close(raw, expected)


def test_missing_or_incompatible_norm_is_rejected():
    encoder = tiny_encoder()
    encoder.backbone.norm = torch.nn.Identity()
    with pytest.raises(ValueError, match="per-token normalization"):
        contract_for(encoder)

    encoder = tiny_encoder()
    del encoder.backbone.norm
    with pytest.raises(ValueError, match="final norm"):
        contract_for(encoder)


def test_norm_and_l2_formulas_and_zero_vector():
    encoder = tiny_encoder()
    x = fixed_input()
    plain = contract_for(encoder, layers=("blocks.1",), norm="none")
    with torch.no_grad():
        (raw,) = SpatialFeatureForward(encoder, plain)(x)
    normalized = contract_for(encoder, layers=("blocks.1",), norm="none", l2=True)
    with torch.no_grad():
        (unit,) = SpatialFeatureForward(encoder, normalized)(x)
    expected = raw / torch.linalg.vector_norm(raw, dim=-1, keepdim=True).clamp_min(1e-12)
    torch.testing.assert_close(unit, expected)

    # A zero token normalizes to zero rather than NaN/inf.
    zeros = torch.zeros(1, 1, 1, 4)
    with torch.no_grad():
        norms = torch.linalg.vector_norm(zeros, dim=-1, keepdim=True).clamp_min(1e-12)
        normalized_zero = zeros / norms
    assert torch.count_nonzero(normalized_zero) == 0


def test_identity_forward_repeat_is_an_engineering_check():
    encoder = tiny_encoder()
    x = fixed_input()
    contract = contract_for(encoder, layers=("blocks.11",))
    forward = SpatialFeatureForward(encoder, contract)
    with torch.no_grad():
        first = forward(x)[0]
        second = forward(x)[0]
    torch.testing.assert_close(first, second)
    assert torch.isfinite(first).all()


def test_unsupported_layer_requests_fail_before_forward():
    encoder = tiny_encoder()
    for bad in ("blocks.99", "blocks", "norm", "blocks.0.norm1", "blocks.0,blocks.0", ""):
        if bad == "":
            with pytest.raises(ValueError, match="empty entry"):
                resolve_feature_layers(encoder.backbone, "blocks.0,")
            continue
        with pytest.raises(ValueError):
            resolve_feature_layers(encoder.backbone, bad)


def test_omitted_layer_list_resolves_to_final_block():
    encoder = tiny_encoder()
    assert resolve_feature_layers(encoder.backbone, None) == ("blocks.11",)
    assert resolve_feature_layers(encoder.backbone, "  ") == ("blocks.11",)
    assert resolve_feature_layers(encoder.backbone, " blocks.0 , blocks.3 ") == (
        "blocks.0",
        "blocks.3",
    )


def test_mismatched_input_size_and_patch_padding_are_rejected():
    encoder = tiny_encoder(image_size=32)
    contract = contract_for(encoder)
    with pytest.raises(ValueError, match="fixes 32x32"):
        SpatialFeatureForward(encoder, contract)(torch.zeros(1, 3, 64, 64))
    with pytest.raises(ValueError, match="not a whole multiple"):
        resolve_feature_contract(encoder, 40, ("blocks.0",), model_identity={})
    encoder.backbone.patch_embed.dynamic_img_pad = True
    with pytest.raises(ValueError, match="dynamic patch padding"):
        contract_for(encoder)


def test_contract_round_trips_through_json():
    encoder = tiny_encoder()
    contract = contract_for(encoder, l2=True)
    payload = contract.to_json()
    restored = FeatureContract.from_json(payload)
    assert restored == contract
    assert restored.layer_paths == ("blocks.0", "blocks.1")
    assert restored.layers[0] == LayerSpec(
        path="blocks.0", block_index=0, grid_hw=(2, 2), channels=192
    )

    tampered = dict(payload)
    tampered["extra_field"] = 1
    with pytest.raises(ValueError, match="unexpected field"):
        FeatureContract.from_json(tampered)
    missing = dict(payload)
    missing.pop("l2")
    with pytest.raises(ValueError, match="missing field"):
        FeatureContract.from_json(missing)


def test_describe_feature_layers_marks_only_complete_blocks():
    encoder = tiny_encoder()
    rows = describe_feature_layers(encoder.backbone)
    eligible = [row["path"] for row in rows if row["spatial_eligible"]]
    assert eligible == [f"blocks.{index}" for index in range(12)]
    assert all(row["block_index"] == index for index, row in enumerate(
        row for row in rows if row["spatial_eligible"]
    ))
    paths = {row["path"] for row in rows}
    assert "blocks.0.norm1" in paths
    assert any(row["path"] == "norm" for row in rows)
    assert get_module_by_name(encoder.backbone, "blocks.3") is encoder.backbone.blocks[3]


def test_sampling_fixture_matches_documented_lattice():
    grid = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4, 1)
    xy = torch.tensor([[[24.0, 40.0]]])
    values, usable = sample_grid_features(
        grid, xy, patch_hw=(16, 16), valid=torch.ones(1, 4, 4, dtype=torch.bool)
    )
    torch.testing.assert_close(values, torch.tensor([[[9.0]]]))
    assert usable.tolist() == [[True]]


def test_sampling_first_last_centers_and_interior():
    grid = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4, 1)
    valid = torch.ones(1, 4, 4, dtype=torch.bool)
    # First patch center (8, 8) -> index (0, 0); last center (56, 56) -> (3, 3).
    xy = torch.tensor([[[8.0, 8.0], [56.0, 56.0]]])
    values, usable = sample_grid_features(grid, xy, patch_hw=(16, 16), valid=valid)
    torch.testing.assert_close(values.flatten(), torch.tensor([0.0, 15.0]))
    assert usable.tolist() == [[True, True]]

    # Halfway between cells (2,1) and (2,2) along x only -> mean of 9 and 10.
    xy = torch.tensor([[[32.0, 40.0]]])
    values, _ = sample_grid_features(grid, xy, patch_hw=(16, 16), valid=valid)
    torch.testing.assert_close(values, torch.tensor([[[9.5]]]))
    # A true interior point averages all four contributing cells.
    xy = torch.tensor([[[32.0, 32.0]]])
    values, _ = sample_grid_features(grid, xy, patch_hw=(16, 16), valid=valid)
    torch.testing.assert_close(values, torch.tensor([[[7.5]]]))
    # Exact cell center (2, 2) keeps the stored value.
    xy = torch.tensor([[[40.0, 40.0]]])
    values, _ = sample_grid_features(grid, xy, patch_hw=(16, 16), valid=valid)
    torch.testing.assert_close(values, torch.tensor([[[10.0]]]))


def test_sampling_multichannel_layout_and_invalid_support():
    batch, height, width, channels = 1, 4, 4, 3
    grid = torch.zeros(batch, height, width, channels)
    for row in range(height):
        for column in range(width):
            grid[0, row, column] = torch.tensor(
                [float(row), float(column), float(row * 10 + column)]
            )
    valid = torch.ones(batch, height, width, dtype=torch.bool)
    # Exact center of cell (2, 1): every channel keeps its own axis.
    values, usable = sample_grid_features(
        grid, torch.tensor([[[24.0, 40.0]]]), patch_hw=(16, 16), valid=valid
    )
    torch.testing.assert_close(values, torch.tensor([[[2.0, 1.0, 21.0]]]))
    assert usable.tolist() == [[True]]

    # A nonzero-weight neighbour that is invalid rejects the sample.
    invalid = valid.clone()
    invalid[0, 2, 2] = False
    midpoint = torch.tensor([[[32.0, 32.0]]])
    _, usable = sample_grid_features(grid, midpoint, patch_hw=(16, 16), valid=invalid)
    assert usable.tolist() == [[False]]

    # A zero-weight neighbour outside the grid is harmless.
    _, usable = sample_grid_features(
        grid, torch.tensor([[[56.0, 56.0]]]), patch_hw=(16, 16), valid=valid
    )
    assert usable.tolist() == [[True]]

    # Out-of-bounds support is unavailable, not zero-filled evidence.
    _, usable = sample_grid_features(
        grid, torch.tensor([[[64.0 + 0.5, 8.0]]]), patch_hw=(16, 16), valid=valid
    )
    assert usable.tolist() == [[False]]


def test_sampling_gradients_flow_through_grid_and_points():
    grid = torch.arange(16, dtype=torch.float64).reshape(1, 4, 4, 1).requires_grad_(True)
    xy = torch.tensor([[[32.0, 32.0]]], dtype=torch.float64, requires_grad=True)
    values, _ = sample_grid_features(
        grid, xy, patch_hw=(16, 16), valid=torch.ones(1, 4, 4, dtype=torch.bool)
    )
    values.sum().backward()
    assert grid.grad is not None and xy.grad is not None
    assert torch.isfinite(grid.grad).all()
    torch.testing.assert_close(values, torch.tensor([[[7.5]]], dtype=torch.float64))


@pytest.mark.parametrize("source_kind", ["current", "legacy", "teacher-student"])
def test_checkpoint_sources_rebuild_and_read_full_grids(tmp_path, source_kind):
    """Representative saved sources keep their verified layout through the loader."""
    from otuformer.utils.checkpoint import resolve_checkpoint
    from otuformer.vision.checkpoint import load_checkpoint_encoder

    written = tiny_encoder()
    state = written.state_dict()
    config = {
        "model_name": "vit_tiny_patch16_224",
        "out_dim": 8,
        "image_size": 32,
    }
    if source_kind == "current":
        checkpoint = {"model_state_dict": state, "config": config}
    elif source_kind == "legacy":
        checkpoint = {
            "model": state,
            "args": {"model_name": "vit_tiny_patch16_224", "out_dim": 8},
        }
    else:
        checkpoint = {
            "teacher": state,
            "student": state,
            "model_state_dict": state,
            "config": config,
        }

    architecture = resolve_checkpoint(checkpoint, "vit_tiny_patch16_224")
    encoder, resolved = load_checkpoint_encoder(
        checkpoint, architecture, image_size=32
    )
    encoder.eval()
    contract = resolve_feature_contract(
        encoder,
        32,
        ("blocks.0", "blocks.11"),
        model_identity={"architecture": source_kind},
    )
    x = fixed_input()
    with torch.no_grad():
        outputs = SpatialFeatureForward(encoder, contract)(x)
    assert len(outputs) == 2
    assert outputs[0].shape == (1, 2, 2, 192)
    assert outputs[1].shape == (1, 2, 2, 192)
    assert resolved.actual_register_tokens == 0


def test_forward_preserves_model_mode_and_rng():
    encoder = tiny_encoder()
    encoder.train()
    torch.manual_seed(11)
    before = torch.random.get_rng_state().clone()
    contract = contract_for(encoder, layers=("blocks.0",))
    forward = SpatialFeatureForward(encoder, contract)
    with torch.no_grad():
        forward(fixed_input())
    assert encoder.training is True
    assert torch.equal(torch.random.get_rng_state(), before)


def test_contract_values_are_validated_not_coerced():
    """A stored contract describes a representation; malformed values are refused."""
    from otuformer.vision.features import FeatureContract

    encoder = tiny_encoder()
    payload = contract_for(encoder, layers=("blocks.0",)).to_json()

    cases = (
        ({"norm": "banana"}, "norm must be one of"),
        ({"epsilon": -1.0}, "epsilon must be finite and positive"),
        ({"l2": "false"}, "l2 must be a Boolean"),
        ({"prefix_tokens": -1}, "prefix_tokens must be non-negative"),
        ({"prefix_tokens": 1.5}, "prefix_tokens must be an integer"),
        ({"patch_hw": [0, 0]}, "patch_hw must be positive"),
        ({"patch_hw": [24, 24]}, "does not tile"),
        ({"norm_module": None}, "needs the resolved norm_module"),
        (
            {"layers": [dict(payload["layers"][0], block_index=9)]},
            "does not match block_index",
        ),
    )
    for patch, match in cases:
        with pytest.raises(ValueError, match=match):
            FeatureContract.from_json({**payload, **patch})


def test_sampling_reports_non_finite_and_unrepresentable_coordinates_unusable():
    grid = torch.zeros(1, 4, 4, 1)
    valid = torch.ones(1, 4, 4, dtype=torch.bool)
    # Finite in float64 but overflowing the float32 grid.
    xy = torch.tensor(
        [[[float("nan"), 8.0], [float("inf"), 8.0], [1e100, 24.0], [8.0, 8.0]]],
        dtype=torch.float64,
    )
    _values, usable = sample_grid_features(grid, xy, patch_hw=(16, 16), valid=valid)
    assert usable.tolist() == [[False, False, False, True]]


def test_norm_module_identity_is_a_fixed_schema():
    from otuformer.vision.features import FeatureContract

    encoder = tiny_encoder()
    payload = contract_for(encoder, layers=("blocks.0",)).to_json()
    for module, match in (
        ({}, "must hold exactly"),
        ({"path": "norm"}, "must hold exactly"),
        ({"bogus": "value"}, "must hold exactly"),
        ({"path": "", "qualname": "q"}, "non-empty string"),
        ({"path": "norm", "qualname": "q", "extra": "x"}, "must hold exactly"),
    ):
        with pytest.raises(ValueError, match=match):
            FeatureContract.from_json({**payload, "norm_module": module})
    with pytest.raises(ValueError, match="must not record a norm_module"):
        FeatureContract.from_json({**payload, "norm": "none"})


def test_cls_attention_weights_reproduce_the_block_cls_output():
    from otuformer.vision.features import cls_attention_weights

    encoder = tiny_encoder()
    block = encoder.backbone.blocks[0]
    attn = block.attn
    tokens = torch.randn(2, 5, encoder.backbone.embed_dim)

    weights = cls_attention_weights(block, tokens)  # (B, heads, N)

    expected_shape = (2, attn.num_heads, 5)
    assert tuple(weights.shape) == expected_shape
    torch.testing.assert_close(
        weights.sum(-1), torch.ones(2, attn.num_heads), atol=1e-6, rtol=1e-6
    )
    # Rebuild the block's own CLS attention output from the captured weights.
    qkv = (
        attn.qkv(block.norm1(tokens))
        .reshape(2, 5, 3, attn.num_heads, attn.head_dim)
        .permute(2, 0, 3, 1, 4)
    )
    _, _, value = qkv.unbind(0)
    attended = (weights.unsqueeze(-1) * value).sum(dim=2)  # (B, heads, head_dim)
    attended = attended.reshape(2, 1, attn.num_heads * attn.head_dim)
    attended = attn.proj(attn.norm(attended))[:, 0]
    reference = attn(block.norm1(tokens))[:, 0]
    torch.testing.assert_close(attended, reference, atol=1e-6, rtol=1e-5)


def test_no_cls_token_keeps_features_without_cls_attention():
    encoder = tiny_encoder()
    encoder.backbone.cls_token = None
    encoder.backbone.num_prefix_tokens = 0
    encoder.backbone.pos_embed = torch.nn.Parameter(encoder.backbone.pos_embed[:, 1:].detach())
    forward = SpatialFeatureForward(encoder, contract_for(encoder))
    images = fixed_input()
    expected = forward(images)
    outputs, attention = forward.forward_with_attention(images)
    assert attention == {}
    for actual, wanted in zip(outputs, expected):
        torch.testing.assert_close(actual, wanted)


def test_unavailable_attention_layer_keeps_features_and_other_attention(monkeypatch):
    import otuformer.vision.features as features
    encoder = tiny_encoder()
    contract = contract_for(encoder)
    forward = SpatialFeatureForward(encoder, contract)
    images = torch.randn(2, 3, 32, 32)
    expected = forward(images)
    real = features.cls_attention_grid
    first = encoder.backbone.blocks[contract.layers[0].block_index]
    def partial(block, tokens, **kwargs):
        if block is first:
            raise AttributeError("qkv unavailable")
        return real(block, tokens, **kwargs)
    monkeypatch.setattr(features, "cls_attention_grid", partial)
    outputs, attention = forward.forward_with_attention(images)
    for actual, wanted in zip(outputs, expected):
        torch.testing.assert_close(actual, wanted)
    assert 0 not in attention
    assert len(attention) == len(contract.layers) - 1


def test_spatial_forward_captures_one_attention_grid_per_layer():
    encoder = tiny_encoder()
    contract = contract_for(encoder)
    forward = SpatialFeatureForward(encoder, contract)

    outputs, attention = forward.forward_with_attention(torch.randn(2, 3, 32, 32))

    assert len(outputs) == len(contract.layer_paths)
    assert set(attention) == set(range(len(contract.layer_paths)))
    for grid in attention.values():
        assert tuple(grid.shape) == (2, 2, 2)
        assert torch.isfinite(grid).all()
        assert (grid >= 0).all() and (grid <= 1).all()


# --- shared aggregation / normalization-position contract (design §13.2-13.3) ---

def sources(seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    first = torch.randn(2, 3, 4, generator=generator) * 3.0
    second = torch.randn(2, 3, 4, generator=generator) + 1.0
    return first, second


def learned_norm(width: int = 4) -> torch.nn.Module:
    """A learned, non-identity LayerNorm over the test channel width."""
    generator = torch.Generator().manual_seed(11)
    module = torch.nn.LayerNorm(width)
    with torch.no_grad():
        module.weight.copy_(0.5 + torch.rand(width, generator=generator))
        module.bias.copy_(torch.randn(width, generator=generator) * 0.25)
    return module


def manual_norm(module: torch.nn.Module, tensor: torch.Tensor) -> torch.Tensor:
    """Independent LayerNorm: no call into the module under test."""
    return F.layer_norm(
        tensor,
        (int(tensor.shape[-1]),),
        module.weight,
        module.bias,
        float(module.eps),
    )


def manual_l2(tensor: torch.Tensor, epsilon: float = 1e-12) -> torch.Tensor:
    return tensor / tensor.norm(dim=-1, keepdim=True).clamp_min(epsilon)


def test_feature_aggregation_manual_values_and_orders():
    norm = learned_norm()
    first, second = sources()
    both = (first, second)

    # Per-layer: each source independently keeps its own values.
    per_layer = aggregate_feature_tensors(
        both, aggregation="per-layer", norm_module=norm
    )
    assert len(per_layer) == 2
    torch.testing.assert_close(per_layer[0], manual_norm(norm, first))
    torch.testing.assert_close(per_layer[1], manual_norm(norm, second))
    assert not torch.allclose(per_layer[0], first)

    per_layer_l2 = aggregate_feature_tensors(
        both,
        aggregation="per-layer",
        norm_module=norm,
        l2=True,
    )
    torch.testing.assert_close(per_layer_l2[0], manual_l2(manual_norm(norm, first)))

    # Mean: equal arithmetic mean of the prepared vectors.
    mean_per_layer = aggregate_feature_tensors(
        both,
        aggregation="mean",
        norm_module=norm,
        l2=True,
    )
    assert len(mean_per_layer) == 1
    expected_mean = (
        manual_l2(manual_norm(norm, first)) + manual_l2(manual_norm(norm, second))
    ) / 2
    torch.testing.assert_close(mean_per_layer[0], expected_mean)

    # A norm applied after the mean is a different number than the mean of
    # normalized layers: neither stage is silently moved.
    mean_after_norm = aggregate_feature_tensors(
        both,
        aggregation="mean",
        norm_module=norm,
        norm_order="after-aggregation",
    )
    torch.testing.assert_close(
        mean_after_norm[0], manual_norm(norm, (first + second) / 2)
    )
    assert not torch.allclose(mean_after_norm[0], (manual_norm(norm, first) + manual_norm(norm, second)) / 2)

    # L2 after aggregation acts on the aggregate only.
    mean_after_l2 = aggregate_feature_tensors(
        both,
        aggregation="mean",
        norm_module=norm,
        l2=True,
        l2_order="after-aggregation",
    )
    torch.testing.assert_close(
        mean_after_l2[0],
        manual_l2((manual_norm(norm, first) + manual_norm(norm, second)) / 2),
    )

    # Both enabled stages may sit after the mean, in the approved order.
    both_after = aggregate_feature_tensors(
        both,
        aggregation="mean",
        norm_module=norm,
        norm_order="after-aggregation",
        l2=True,
        l2_order="after-aggregation",
    )
    torch.testing.assert_close(
        both_after[0],
        manual_l2(manual_norm(norm, (first + second) / 2)),
    )

    # Per-layer L2 followed by mean and then the backbone norm is valid, and the
    # enabled L2 flag does not make the final vector unit length.
    mixed = aggregate_feature_tensors(
        both,
        aggregation="mean",
        norm_module=norm,
        norm_order="after-aggregation",
        l2=True,
        l2_order="per-layer",
    )
    torch.testing.assert_close(
        mixed[0],
        manual_norm(norm, (manual_l2(first) + manual_l2(second)) / 2),
    )
    lengths = mixed[0].norm(dim=-1)
    assert not torch.allclose(lengths, torch.ones_like(lengths), atol=1e-5)

    # Concat keeps request order with the recorded channel slices.
    concat = aggregate_feature_tensors(
        both, aggregation="concat", norm_module=norm
    )
    assert len(concat) == 1 and concat[0].shape == (2, 3, 8)
    torch.testing.assert_close(concat[0][..., :4], manual_norm(norm, first))
    torch.testing.assert_close(concat[0][..., 4:], manual_norm(norm, second))
    specs = resolve_representations(
        ("blocks.1", "blocks.0"), (4, 4), aggregation="concat"
    )
    assert specs[0].channel_slices == ((0, 4), (4, 8))

    # A single source stays per-layer.
    single = aggregate_feature_tensors(
        (first,), aggregation="per-layer", norm_module=norm
    )
    assert len(single) == 1
    torch.testing.assert_close(single[0], manual_norm(norm, first))

    # Epsilon and zero vectors: a zero vector stays zero, a tiny vector is not
    # amplified into unit length.
    zeros = torch.zeros(1, 2, 4)
    tiny = zeros + 1e-20
    (kept,) = aggregate_feature_tensors((zeros,), aggregation="per-layer", l2=True)
    assert torch.equal(kept, zeros)
    (scaled,) = aggregate_feature_tensors((tiny,), aggregation="per-layer", l2=True)
    torch.testing.assert_close(scaled, tiny / 1e-12)


def test_feature_aggregation_shape_and_gradient_contract():
    first, second = sources()
    first = first.clone().requires_grad_(True)
    second = second.clone().requires_grad_(True)
    norm = learned_norm()

    (fused,) = aggregate_feature_tensors(
        (first, second), aggregation="mean", norm_module=norm, l2=True
    )
    assert fused.requires_grad
    fused.sum().backward()
    assert first.grad is not None and second.grad is not None
    assert torch.isfinite(first.grad).all()

    # Mean needs equal shapes; nothing is aligned implicitly.
    with pytest.raises(ValueError, match="equal source shapes"):
        aggregate_feature_tensors(
            (first, second[:1]), aggregation="mean", norm_module=norm
        )
    with pytest.raises(ValueError, match="matching non-channel shapes"):
        aggregate_feature_tensors(
            (first, second.repeat(1, 2, 1)), aggregation="concat", norm_module=norm
        )
    nonfinite = first.detach().clone()
    nonfinite[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        aggregate_feature_tensors((nonfinite,), aggregation="per-layer")

    # An after-aggregation norm must cover the fused width.
    narrow = torch.nn.LayerNorm(2)
    with pytest.raises(ValueError, match="cannot be applied"):
        aggregate_feature_tensors(
            (first, second),
            aggregation="mean",
            norm_module=narrow,
            norm_order="after-aggregation",
        )
    with pytest.raises(ValueError, match="mean representation"):
        aggregate_feature_tensors(
            (first, second),
            aggregation="concat",
            norm_module=norm,
            norm_order="after-aggregation",
        )
    with pytest.raises(ValueError, match="per-layer aggregation has no aggregation stage"):
        aggregate_feature_tensors(
            (first, second),
            aggregation="per-layer",
            norm_module=norm,
            norm_order="after-aggregation",
        )
    with pytest.raises(ValueError, match="needs an enabled L2 step"):
        aggregate_feature_tensors(
            (first, second), aggregation="mean", l2_order="after-aggregation"
        )
    with pytest.raises(ValueError, match="needs an applied norm module"):
        aggregate_feature_tensors(
            (first, second), aggregation="mean", norm_order="after-aggregation"
        )


def test_feature_aggregation_invalid_combinations():
    encoder = tiny_encoder()
    with pytest.raises(ValueError, match="at least two distinct source layers"):
        aggregate_feature_tensors(
            (torch.zeros(1, 2, 4),), aggregation="mean"
        )
    with pytest.raises(ValueError, match="at least two distinct source layers"):
        aggregate_feature_tensors((torch.zeros(1, 2, 4),), aggregation="concat")
    with pytest.raises(ValueError, match="at least two distinct"):
        resolve_representations(("blocks.5",), (192,), aggregation="mean")
    with pytest.raises(ValueError, match="duplicate feature source"):
        resolve_representations(
            ("blocks.5", "blocks.5"), (192, 192), aggregation="per-layer"
        )
    with pytest.raises(ValueError, match="equal source widths"):
        resolve_representations(("blocks.5", "blocks.11"), (192, 384), aggregation="mean")

    # Request preflight: an omitted selection resolving to one block cannot be
    # fused just because the mode was chosen.
    with pytest.raises(ValueError, match="at least two distinct"):
        resolve_feature_contract(encoder, 32, (), aggregation="mean")
    contract = resolve_feature_contract(
        encoder, 32, ("blocks.11", "blocks.5"), aggregation="concat"
    )
    assert contract.representation_paths == ("concat",)
    assert contract.representations[0].sources == ("blocks.11", "blocks.5")
    v1_with_v2_fields = dict(contract.to_json())
    v1_with_v2_fields.pop("representations")
    with pytest.raises(ValueError, match="version 1 cannot carry"):
        FeatureContract.from_json(v1_with_v2_fields, version=1)
    with pytest.raises(ValueError, match="not a version-1 product"):
        contract.to_json(version=1)

    # Explicitly disabled operations reject their order options instead of
    # creating a meaningless distinct identity.
    with pytest.raises(ValueError, match="needs --feature-norm backbone"):
        resolve_feature_pipeline(norm="none", norm_order="per-layer")
    with pytest.raises(ValueError, match="needs --feature-l2-normalize"):
        resolve_feature_pipeline(l2=False, l2_order="per-layer")
    with pytest.raises(ValueError, match="only valid for a mean representation"):
        resolve_feature_pipeline(
            aggregation="concat", norm_order="after-aggregation"
        )
    with pytest.raises(ValueError, match="no aggregation stage"):
        resolve_feature_pipeline(norm_order="after-aggregation")
    pipeline = resolve_feature_pipeline(
        aggregation="mean", norm_order="after-aggregation", l2=True
    )
    assert pipeline == resolve_feature_pipeline(
        aggregation="mean", norm_order="after-aggregation", l2_order="per-layer", l2=True
    )
    json_payload = contract.to_json()
    assert json_payload["aggregation"] == "concat"
    assert FeatureContract.from_json(json_payload, version=2) == contract
    with pytest.raises(ValueError, match="not a version-1 product"):
        contract.to_json(version=1)
