"""Standalone spatial fusion + task-head assembly and output geometry."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from otuformer.downstream.segment.decoder import SegmentDecoder, decoder_patch_hw
from otuformer.downstream.segment.head import HEAD_FORMAT, _make_head, head_patch_hw
from otuformer.downstream.segment.model import (
    SegmentSpatialModel,
    build_segment_model,
    make_task_head,
)
from otuformer.vision.spatial_fusion import SpatialFusion, resolve_spatial_fusion


def _recipes():
    return [
        resolve_spatial_fusion(
            ("blocks.11",), (8,), kind="single-stage", aggregation=None
        ),
        resolve_spatial_fusion(
            ("blocks.5", "blocks.11"),
            (8, 8),
            kind="single-stage",
            aggregation="mean",
        ),
        resolve_spatial_fusion(
            ("blocks.5", "blocks.11"),
            (8, 8),
            kind="single-stage",
            aggregation="concat",
        ),
        resolve_spatial_fusion(
            ("blocks.5", "blocks.11"),
            (6, 6),
            kind="single-stage",
            aggregation="weighted-sum",
        ),
        resolve_spatial_fusion(
            ("blocks.2", "blocks.11"),
            (8, 8),
            kind="same-grid",
            aggregation=None,
        ),
        resolve_spatial_fusion(
            ("blocks.1", "blocks.5", "blocks.11"),
            (8, 8, 8),
            kind="multi-scale",
            aggregation="per-layer",
        ),
    ]


def _expected_channels(recipe):
    if recipe.kind == "single-stage":
        return (
            sum(recipe.source_widths)
            if recipe.aggregation == "concat"
            else recipe.source_widths[0]
        )
    return recipe.width


def test_all_fusion_head_grid_combinations():
    device = torch.device("cpu")
    class_count = 3
    original_hw = (3, 5)
    for recipe in _recipes():
        for arch, upsample in (("linear", 1), ("decoder", 2), ("decoder", 4)):
            model = build_segment_model(
                recipe,
                class_count,
                arch=arch,
                upsample=upsample,
                device=device,
            )
            assert isinstance(model, SegmentSpatialModel)
            assert model.out_channels == class_count
            assert model.in_channels == _expected_channels(recipe)
            assert model.in_channels == model.fusion.output_channels
            assert isinstance(model.fusion, SpatialFusion)
            if arch == "linear":
                assert model.task_head.__class__.__name__ == "Conv2d"
            else:
                assert isinstance(model.task_head, SegmentDecoder)

            sources = tuple(
                torch.randn(width, *original_hw)
                for width in recipe.source_widths
            )
            if len(sources) == 1:
                output = model(sources[0])
            else:
                output = model(sources)
            assert int(output.shape[0]) == class_count
            if arch == "linear":
                expected_hw = original_hw
            else:
                expected_hw = (
                    original_hw[0] * upsample,
                    original_hw[1] * upsample,
                )
            assert tuple(output.shape[1:]) == expected_hw

            if len(sources) > 1:
                with pytest.raises(ValueError):
                    model(sources[0])
            with pytest.raises(ValueError):
                model(tuple(sources) + (sources[0],))
            # Ordered single-source tuples and lists are valid too.
            ordered = model(list(sources))
            torch.testing.assert_close(ordered, output)

            # Head construction happens first and matches standalone seed order.
            torch.manual_seed(17)
            standalone = make_task_head(
                model.in_channels,
                class_count,
                device,
                arch=arch,
                upsample=upsample,
            )
            torch.manual_seed(17)
            rebuilt = build_segment_model(
                recipe,
                class_count,
                arch=arch,
                upsample=upsample,
                device=device,
            )
            assert standalone.state_dict().keys() == rebuilt.task_head.state_dict().keys()
            for name, tensor in standalone.state_dict().items():
                assert torch.equal(tensor, rebuilt.task_head.state_dict()[name])


def test_legacy_decoder_exact_output_and_state_keys():
    torch.manual_seed(4)
    decoder = SegmentDecoder(8, 3, upsample=4, width=6)
    expected_keys = {
        "proj.weight",
        "proj.bias",
        "block_one.weight",
        "block_one.bias",
        "block_two.weight",
        "block_two.bias",
        "classifier.weight",
        "classifier.bias",
    }
    assert set(decoder.state_dict()) == expected_keys
    descriptors = torch.randn(8, 5, 3)
    legacy = decoder(descriptors)
    assert tuple(legacy.shape) == (3, 20, 12)
    with torch.no_grad():
        values = descriptors.unsqueeze(0)
        values = decoder.proj(values)
        values = F.interpolate(
            values, scale_factor=decoder.upsample, mode="bilinear", align_corners=False
        )
        values = decoder.activation(decoder.block_one(values))
        values = decoder.activation(decoder.block_two(values))
        reference = decoder.classifier(values)[0]
    torch.testing.assert_close(legacy, reference, atol=0, rtol=0)

    explicit = decoder(descriptors, target_hw=(20, 12))
    torch.testing.assert_close(explicit, legacy)

    linear = make_task_head(8, 3, torch.device("cpu"), arch="linear")
    assert set(linear.state_dict()) == {"weight", "bias"}
    assert torch.equal(linear.bias, torch.zeros(3))
    assert _make_head is make_task_head
    assert head_patch_hw((8, 8), 4) == (2, 2)
    with pytest.raises(ValueError):
        decoder_patch_hw((8, 8), 3)
    with pytest.raises(ValueError):
        build_segment_model(
            resolve_spatial_fusion(
                ("blocks.11",), (8,), kind="single-stage", aggregation=None
            ),
            3,
            arch="linear",
            upsample=2,
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError):
        make_task_head(8, 3, torch.device("cpu"), arch="decoder", upsample=1)
    with pytest.raises(ValueError):
        make_task_head(8, 3, torch.device("cpu"), arch="bad")


def test_support_and_targets_follow_original_patch_pitch():
    device = torch.device("cpu")
    recipe = resolve_spatial_fusion(
        ("blocks.1", "blocks.5", "blocks.11"),
        (8, 8, 8),
        kind="multi-scale",
        aggregation="per-layer",
        width=6,
    )
    original_hw = (5, 7)
    assert tuple((original_hw[0] * 4, original_hw[1] * 4)) == (20, 28)
    for arch, upsample in (("linear", 1), ("decoder", 2), ("decoder", 4)):
        model = build_segment_model(
            recipe, 2, arch=arch, upsample=upsample, device=device
        )
        sources = tuple(torch.randn(8, *original_hw) for _ in recipe.layers)
        output = model(sources)
        if arch == "linear":
            assert tuple(output.shape[1:]) == original_hw
        else:
            assert tuple(output.shape[1:]) == (
                original_hw[0] * upsample,
                original_hw[1] * upsample,
            )
        assert tuple(output.shape[1:]) != (
            original_hw[0] * 4 * upsample,
            original_hw[1] * 4 * upsample,
        )

    # C never enlarges the decoder's factor-4 target to 16x the original grid.
    model = build_segment_model(
        recipe, 2, arch="decoder", upsample=4, device=device
    )
    output = model(tuple(torch.randn(8, *original_hw) for _ in recipe.layers))
    assert tuple(output.shape[1:]) == (20, 28) != (80, 112)

    # Decoder patch pitch is computed from the original grid and final factor.
    assert decoder_patch_hw((16, 16), 4) == (4, 4)
    assert head_patch_hw((16, 16), 2) == (8, 8)


def test_c_decoder_factor2_and4_numeric_graph():
    torch.manual_seed(9)
    device = torch.device("cpu")
    recipe = resolve_spatial_fusion(
        ("blocks.2", "blocks.11"),
        (4, 4),
        kind="multi-scale",
        aggregation="per-layer",
        width=6,
    )
    original_hw = (3, 5)
    expected_c_grid = (original_hw[0] * 4, original_hw[1] * 4)
    sources = tuple(torch.randn(4, *original_hw) for _ in recipe.layers)
    for upsample in (2, 4):
        model = build_segment_model(
            recipe,
            3,
            arch="decoder",
            upsample=upsample,
            device=device,
        )
        target_hw = (
            original_hw[0] * upsample,
            original_hw[1] * upsample,
        )
        inputs: dict[str, list[tuple[int, int]]] = {"proj": [], "conv1": []}
        handles = [
            model.task_head.proj.register_forward_hook(
                lambda _m, args, _out: inputs["proj"].append(tuple(args[0].shape[-2:]))
            ),
            model.task_head.block_one.register_forward_hook(
                lambda _m, args, _out: inputs["conv1"].append(tuple(args[0].shape[-2:]))
            ),
        ]
        try:
            logits = model(sources)
        finally:
            for handle in handles:
                handle.remove()
        assert inputs["proj"] == [expected_c_grid]
        assert inputs["conv1"] == [target_hw]
        assert tuple(logits.shape) == (3, *target_hw)

        with torch.no_grad():
            fused = model.fusion(
                tuple(source.unsqueeze(0) for source in sources)
            ).squeeze(0)
            projected = model.task_head.proj(fused.unsqueeze(0))
            if upsample == 2:
                projected = F.interpolate(
                    projected,
                    size=target_hw,
                    mode="bilinear",
                    align_corners=False,
                )
            reference = model.task_head.classifier(
                F.gelu(
                    model.task_head.block_two(
                        F.gelu(model.task_head.block_one(projected))
                    )
                )
            )[0]
        torch.testing.assert_close(logits, reference, atol=1e-6, rtol=1e-5)
