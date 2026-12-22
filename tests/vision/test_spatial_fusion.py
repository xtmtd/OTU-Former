"""Spatial fusion recipes, grids and tensor modules."""

from __future__ import annotations

import math

import pytest
import torch

from otuformer.vision.spatial_fusion import (
    SpatialFusion,
    SpatialFusionRecipe,
    fusion_stage_grids,
    resolve_spatial_fusion,
)


def _recipe(layers, widths, **kwargs):
    return resolve_spatial_fusion(
        tuple(layers), tuple(widths), **kwargs
    )


def test_fusion_recipe_combinations():
    # Single-stage, one source: omitted aggregation canonicalizes to per-layer.
    one = _recipe(("blocks.11",), (192,), kind="single-stage", aggregation=None)
    assert one.kind == "single-stage"
    assert one.aggregation == "per-layer"
    assert one.width is None
    assert one.execution_order == ()
    assert one.scale_policy is None
    assert one.to_json() == {
        "kind": "single-stage",
        "aggregation": "per-layer",
        "layers": ["blocks.11"],
        "source_widths": [192],
        "execution_order": [],
        "width": None,
        "scale_policy": None,
    }

    # Multiple-source A: omitted aggregation defaults to concat; all three
    # learned/fixed combinations are accepted.
    for n in (2, 3, 6):
        layers = tuple(f"blocks.{n - index}" for index in range(n))
        widths = tuple(192 for _ in layers)
        default = _recipe(
            layers, widths, kind="single-stage", aggregation=None
        )
        assert default.aggregation == "concat"
        assert default.width is None and default.execution_order == ()
        for aggregation in ("mean", "concat", "weighted-sum"):
            recipe = _recipe(
                layers,
                widths,
                kind="single-stage",
                aggregation=aggregation,
            )
            assert recipe.aggregation == aggregation
            assert recipe.layers == layers
            assert recipe.source_widths == widths
            assert recipe.width is None

    # B/C require two or more sources and per-layer aggregation.
    for kind in ("same-grid", "multi-scale"):
        for n in (2, 3, 4, 6):
            layers = tuple(f"blocks.{index}" for index in range(n))
            widths = tuple(192 for _ in layers)
            recipe = _recipe(
                layers,
                widths,
                kind=kind,
                aggregation=None,
                width=48,
            )
            assert recipe.kind == kind
            assert recipe.aggregation == "per-layer"
            assert recipe.width == 48
            assert recipe.layers == layers
            assert len(recipe.execution_order) == n
            assert set(recipe.execution_order) == set(range(n))
            explicit = _recipe(
                layers,
                widths,
                kind=kind,
                aggregation="per-layer",
                width=48,
            )
            assert explicit == recipe
            if kind == "same-grid":
                assert recipe.scale_policy is None
            else:
                assert recipe.scale_policy == "bounded-log-4-to-half"

    # Rejections for unsupported combinations.
    with pytest.raises(ValueError):
        _recipe(("blocks.11",), (192,), kind="single-stage", aggregation="mean")
    with pytest.raises(ValueError):
        _recipe(("blocks.11",), (192,), kind="single-stage", aggregation="concat")
    with pytest.raises(ValueError):
        _recipe(
            ("blocks.11",), (192,), kind="single-stage", aggregation="weighted-sum"
        )
    with pytest.raises(ValueError):
        _recipe(
            ("blocks.5", "blocks.11"),
            (192, 192),
            kind="single-stage",
            aggregation="per-layer",
        )
    for kind in ("same-grid", "multi-scale"):
        with pytest.raises(ValueError):
            _recipe(("blocks.11",), (192,), kind=kind, aggregation=None)
        with pytest.raises(ValueError):
            _recipe(
                ("blocks.5", "blocks.11"),
                (192, 192),
                kind=kind,
                aggregation="mean",
            )
        with pytest.raises(ValueError):
            _recipe(
                ("blocks.5", "blocks.11"),
                (192, 192),
                kind=kind,
                aggregation="concat",
            )
        with pytest.raises(ValueError):
            _recipe(
                ("blocks.5", "blocks.11"),
                (192, 192),
                kind=kind,
                aggregation="weighted-sum",
            )
    with pytest.raises(ValueError):
        _recipe(("blocks.11",), (192,), kind="unknown", aggregation="per-layer")


def test_reject_heterogeneous_source_widths():
    for kind, aggregation in (
        ("same-grid", "per-layer"),
        ("multi-scale", "per-layer"),
        ("single-stage", "mean"),
        ("single-stage", "weighted-sum"),
    ):
        with pytest.raises(ValueError, match="spatial fusion requires equal source widths"):
            resolve_spatial_fusion(
                ("blocks.5", "blocks.11"),
                (192, 384),
                kind=kind,
                aggregation=aggregation,
            )
    # Parsed recipe boundary rejects the same payload.
    payload = {
        "kind": "same-grid",
        "aggregation": "per-layer",
        "layers": ["blocks.5", "blocks.11"],
        "source_widths": [192, 384],
        "execution_order": [1, 0],
        "width": 64,
        "scale_policy": None,
    }
    with pytest.raises(ValueError, match="spatial fusion requires equal source widths"):
        SpatialFusionRecipe.from_json(payload)


def test_scale_grids_half_up_and_bounded():
    shallow_deep = ("blocks.0", "blocks.3", "blocks.7", "blocks.11")
    recipe = resolve_spatial_fusion(
        shallow_deep,
        (192, 192, 192, 192),
        kind="multi-scale",
        aggregation=None,
        width=64,
    )
    assert recipe.execution_order == (3, 2, 1, 0)
    assert fusion_stage_grids(recipe, (3, 5)) == (
        (2, 3),
        (3, 5),
        (6, 10),
        (12, 20),
    )

    scrambled = ("blocks.8", "blocks.2", "blocks.11", "blocks.5")
    other = resolve_spatial_fusion(
        scrambled,
        (192, 192, 192, 192),
        kind="multi-scale",
        aggregation="per-layer",
        width=64,
    )
    assert other.execution_order == (2, 0, 3, 1)
    assert other.layers == scrambled
    assert fusion_stage_grids(other, (3, 5)) == (
        (2, 3),
        (3, 5),
        (6, 10),
        (12, 20),
    )
    # Each stage grid pairs with its source projection, not list position.
    grids = fusion_stage_grids(other, (3, 5))
    by_source = {
        other.execution_order[index]: grids[index]
        for index in range(len(grids))
    }
    assert by_source == {0: (3, 5), 1: (12, 20), 2: (2, 3), 3: (6, 10)}

    # N=2..6 stay bounded by [0.5x, 4x], with odd and tiny grids clamped to 1.
    for n in (2, 3, 6):
        layers = tuple(f"blocks.{index}" for index in range(n))
        recipe = resolve_spatial_fusion(
            layers,
            (192,) * n,
            kind="multi-scale",
            aggregation="per-layer",
            width=32,
        )
        grids = fusion_stage_grids(recipe, (7, 3))
        # Deepest source has the coarsest scale; shallowest has the finest.
        rank = {
            source: index
            for index, source in enumerate(reversed(recipe.execution_order))
        }
        assert grids[0] == (
            max(1, math.floor(7 * 0.5 + 0.5)),
            max(1, math.floor(3 * 0.5 + 0.5)),
        )
        assert grids[-1] == (28, 12)
        for source in range(n):
            scale = 4.0 * 2.0 ** (-3.0 * rank[source] / (n - 1))
            expected = (
                max(1, math.floor(7 * scale + 0.5)),
                max(1, math.floor(3 * scale + 0.5)),
            )
            assert grids[recipe.execution_order.index(source)] == expected
        assert min(grids[0]) >= 1 and grids[-1] == (28, 12)

    # Same-grid keeps one original grid per source in execution order.
    same = resolve_spatial_fusion(
        ("blocks.2", "blocks.11", "blocks.5"),
        (192, 192, 192),
        kind="same-grid",
        aggregation=None,
        width=64,
    )
    assert fusion_stage_grids(same, (3, 5)) == ((3, 5), (3, 5), (3, 5))

    # Single stage has no extra stage grids.
    single = resolve_spatial_fusion(
        ("blocks.11",), (192,), kind="single-stage", aggregation=None
    )
    assert fusion_stage_grids(single, (3, 5)) == ()


def test_recipe_rejects_unknown_missing_and_invalid_fields():
    valid = {
        "kind": "multi-scale",
        "aggregation": "per-layer",
        "layers": ["blocks.5", "blocks.11"],
        "source_widths": [192, 192],
        "execution_order": [1, 0],
        "width": 64,
        "scale_policy": "bounded-log-4-to-half",
    }
    parsed = SpatialFusionRecipe.from_json(valid)
    assert parsed.to_json() == valid
    assert SpatialFusionRecipe.from_json(parsed.to_json()) == parsed

    for field in valid:
        missing = {key: value for key, value in valid.items() if key != field}
        with pytest.raises(ValueError):
            SpatialFusionRecipe.from_json(missing)
    with pytest.raises(ValueError):
        SpatialFusionRecipe.from_json({**valid, "extra": 1})
    with pytest.raises(ValueError):
        SpatialFusionRecipe.from_json({**valid, "schema_version": 1})
    with pytest.raises(ValueError):
        SpatialFusionRecipe.from_json({**valid, "version": 1})

    invalid_payloads = [
        {**valid, "kind": "bad"},
        {**valid, "kind": True},
        {**valid, "aggregation": "per-layer ", "kind": "same-grid"},
        {**valid, "layers": []},
        {**valid, "layers": "blocks.5"},
        {**valid, "layers": ["blocks.5", "blocks.5"]},
        {**valid, "layers": ["blocks.5", "norm"]},
        {**valid, "source_widths": [192, 0]},
        {**valid, "source_widths": [192, True]},
        {**valid, "source_widths": [192]},
        {**valid, "source_widths": [192, float("nan")]},
        {**valid, "execution_order": [0, 0]},
        {**valid, "execution_order": [1]},
        {**valid, "execution_order": [0, 1]},
        {**valid, "execution_order": [1, 2]},
        {**valid, "execution_order": [1, False]},
        {**valid, "width": True},
        {**valid, "width": 0},
        {**valid, "width": float("inf")},
        {**valid, "width": None},
        {**valid, "scale_policy": None},
        {**valid, "scale_policy": "bounded-log-4-to-half-x"},
        {**valid, "kind": "same-grid", "width": None},
        {**valid, "kind": "single-stage", "width": 64, "execution_order": []},
        {**valid, "kind": "single-stage", "scale_policy": None},
        {
            **valid,
            "kind": "single-stage",
            "aggregation": "concat",
            "width": None,
            "scale_policy": "bounded-log-4-to-half",
            "execution_order": [],
        },
    ]
    for payload in invalid_payloads:
        with pytest.raises(ValueError):
            SpatialFusionRecipe.from_json(payload)

    # Direct constructors enforce the same strict invariants.
    with pytest.raises(ValueError):
        SpatialFusionRecipe(
            kind="single-stage",
            aggregation="per-layer",
            layers=("blocks.11",),
            source_widths=(192,),
            execution_order=(),
            width=64,
            scale_policy=None,
        )
    with pytest.raises(ValueError):
        SpatialFusionRecipe(
            kind="same-grid",
            aggregation="per-layer",
            layers=("blocks.5", "blocks.11"),
            source_widths=(192, True),
            execution_order=(1, 0),
            width=64,
            scale_policy=None,
        )


def test_single_stage_math_and_gradients():
    torch.manual_seed(3)
    first = torch.randn(2, 8, 3, 5, requires_grad=True)
    second = torch.randn(2, 8, 3, 5, requires_grad=True)
    layers = ("blocks.5", "blocks.11")

    identity_recipe = resolve_spatial_fusion(
        ("blocks.11",), (8,), kind="single-stage", aggregation=None
    )
    identity = SpatialFusion(identity_recipe)
    assert identity.output_channels == 8
    assert identity.output_grid((3, 5)) == (3, 5)
    assert dict(identity.named_parameters()) == {}
    result = identity((second,))
    assert torch.equal(result, second)
    result.sum().backward()
    assert second.grad is not None and bool(second.grad.abs().sum() > 0)

    for aggregation in ("mean", "concat"):
        recipe = resolve_spatial_fusion(
            layers, (8, 8), kind="single-stage", aggregation=aggregation
        )
        fusion = SpatialFusion(recipe)
        assert dict(fusion.named_parameters()) == {}
        assert fusion.output_grid((3, 5)) == (3, 5)
        result = fusion((first, second))
        if aggregation == "mean":
            assert tuple(result.shape) == (2, 8, 3, 5)
            assert fusion.output_channels == 8
            expected = torch.stack((first, second), dim=0).mean(dim=0)
        else:
            assert tuple(result.shape) == (2, 16, 3, 5)
            assert fusion.output_channels == 16
            expected = torch.cat((first, second), dim=1)
            assert torch.equal(result[:, :8], first)
            assert torch.equal(result[:, 8:], second)
        assert torch.allclose(result, expected)
        loss = (result * torch.linspace(0.5, 1.5, result.numel()).reshape_as(result)).sum()
        loss.backward()
        assert first.grad is not None and bool(first.grad.abs().sum() > 0)
        assert second.grad is not None and bool(second.grad.abs().sum() > 0)
        first.grad = second.grad = None

    weighted_recipe = resolve_spatial_fusion(
        layers, (8, 8), kind="single-stage", aggregation="weighted-sum"
    )
    weighted = SpatialFusion(weighted_recipe)
    assert set(dict(weighted.named_parameters())) == {"layer_weight_logits"}
    logits = weighted.layer_weight_logits
    assert tuple(logits.shape) == (2,)
    assert logits.dtype == torch.float32
    assert torch.equal(logits.detach(), torch.zeros(2))
    equal_result = weighted((first, second))
    assert torch.allclose(
        equal_result, torch.stack((first, second), dim=0).mean(dim=0)
    )

    with torch.no_grad():
        weighted.layer_weight_logits.copy_(torch.tensor([0.2, -0.1]))
    weights = torch.softmax(weighted.layer_weight_logits, dim=0)
    manual = (
        first * weights[0].view(1, 1, 1) + second * weights[1].view(1, 1, 1)
    )
    assert torch.allclose(weighted((first, second)), manual)
    first.grad = second.grad = None
    target = torch.randn_like(manual)
    ((weighted((first, second)) - target) ** 2).sum().backward()
    assert weighted.layer_weight_logits.grad is not None
    assert bool(weighted.layer_weight_logits.grad.abs().sum() > 0)
    assert first.grad is not None and bool(first.grad.abs().sum() > 0)

    # Input count, rank, width and matching-shape checks.
    with pytest.raises(ValueError):
        weighted((first,))
    with pytest.raises(ValueError):
        weighted((first, second, second))
    with pytest.raises(ValueError):
        identity((first, second))
    with pytest.raises(ValueError):
        identity((first[0],))
    with pytest.raises(ValueError):
        SpatialFusion(
            resolve_spatial_fusion(
                layers, (8, 8), kind="single-stage", aggregation="concat"
            )
        )((torch.randn(2, 7, 3, 5), second))
    with pytest.raises(ValueError):
        SpatialFusion(
            resolve_spatial_fusion(
                layers, (8, 8), kind="single-stage", aggregation="mean"
            )
        )((first, torch.randn(2, 8, 5, 3)))


def test_progressive_fusion_shapes_and_all_parameter_gradients():
    torch.manual_seed(7)
    for kind in ("same-grid", "multi-scale"):
        for n in (2, 3, 4, 6):
            layers = tuple(f"blocks.{index * 2}" for index in range(n))
            recipe = resolve_spatial_fusion(
                layers,
                (6,) * n,
                kind=kind,
                aggregation="per-layer",
                width=8,
            )
            fusion = SpatialFusion(recipe)
            assert fusion.output_channels == 8
            inputs = tuple(
                torch.randn(2, 6, 3, 5, requires_grad=True) for _ in range(n)
            )
            output = fusion(inputs)
            if kind == "same-grid":
                assert tuple(output.shape) == (2, 8, 3, 5)
                assert fusion.output_grid((3, 5)) == (3, 5)
            else:
                assert tuple(output.shape) == (2, 8, 12, 20)
                assert fusion.output_grid((3, 5)) == (12, 20)
                tiny = fusion(tuple(torch.randn(2, 6, 1, 1) for _ in range(n)))
                assert tuple(tiny.shape) == (2, 8, 4, 4)
                assert fusion.output_grid((1, 1)) == (4, 4)

            parameters = dict(fusion.named_parameters())
            assert parameters and all(p.dtype == torch.float32 for p in parameters.values())
            assert all(bool(torch.isfinite(p).all()) for p in parameters.values())
            assert [
                name for name in fusion.canonical_parameter_names()
            ] == sorted(parameters)
            expected_keys = {
                f"projections.{i}.{field}"
                for i in range(n)
                for field in ("weight", "bias")
            } | {
                f"refinements.{j}.{conv}.{field}"
                for j in range(n - 1)
                for conv in ("conv1", "conv2")
                for field in ("weight", "bias")
            }
            assert set(parameters) == expected_keys
            assert set(fusion.state_dict()) == expected_keys  # no buffers
            assert all(p.requires_grad for p in parameters.values())

            # Every parameter receives a gradient from one loss.
            target = torch.randn_like(output)
            (((output - target) ** 2).mean()).backward()
            for name, parameter in parameters.items():
                assert parameter.grad is not None, name
                assert bool(parameter.grad.abs().sum() > 0), name
            for tensor in inputs:
                assert tensor.grad is not None
                assert bool(tensor.grad.abs().sum() > 0)

            # Independent stage parameters, no weight tying.
            data_ptrs = {p.data_ptr() for p in parameters.values()}
            assert len(data_ptrs) == len(parameters)
            saved = parameters["projections.0.weight"].detach().clone()
            with torch.no_grad():
                parameters["projections.1.weight"].add_(1.0)
            assert torch.equal(parameters["projections.0.weight"], saved)
            with torch.no_grad():
                parameters["projections.1.weight"].copy_(saved)

            # Fitted state round trip is strict and deterministic.
            state = fusion.fitted_state()
            assert list(state) == sorted(state)
            restored = SpatialFusion(recipe, fitted_state=state)
            for name, value in fusion.fitted_state().items():
                assert torch.equal(restored.fitted_state()[name], value)
            with torch.no_grad():
                restored.eval()
            assert torch.allclose(fusion(inputs).detach(), restored(inputs).detach())

            # Missing, extra, wrong-shaped, wrong-dtype and non-finite state fail.
            with pytest.raises(ValueError):
                SpatialFusion(recipe, fitted_state={})
            with pytest.raises(ValueError):
                SpatialFusion(recipe, fitted_state={**state, "extra": torch.zeros(1)})
            missing = dict(state)
            missing.pop("projections.0.bias")
            with pytest.raises(ValueError):
                SpatialFusion(recipe, fitted_state=missing)
            wrong_shape = dict(state)
            wrong_shape["projections.0.weight"] = torch.zeros(8, 6, 3, 3)
            with pytest.raises(ValueError):
                SpatialFusion(recipe, fitted_state=wrong_shape)
            wrong_dtype = dict(state)
            wrong_dtype["projections.0.weight"] = state["projections.0.weight"].double()
            with pytest.raises(ValueError):
                SpatialFusion(recipe, fitted_state=wrong_dtype)
            nonfinite = dict(state)
            nonfinite["projections.0.weight"] = state["projections.0.weight"].clone()
            nonfinite["projections.0.weight"][0, 0, 0, 0] = float("nan")
            with pytest.raises(ValueError):
                SpatialFusion(recipe, fitted_state=nonfinite)

    # Weighted single-stage fitted state is exact too.
    weighted_recipe = resolve_spatial_fusion(
        ("blocks.5", "blocks.11"),
        (6, 6),
        kind="single-stage",
        aggregation="weighted-sum",
    )
    weighted = SpatialFusion(weighted_recipe)
    with pytest.raises(ValueError):
        SpatialFusion(weighted_recipe, fitted_state={})
    with pytest.raises(ValueError):
        SpatialFusion(
            weighted_recipe,
            fitted_state={"layer_weight_logits": torch.zeros(2, dtype=torch.float64)},
        )
    with pytest.raises(ValueError):
        SpatialFusion(
            weighted_recipe,
            fitted_state={"layer_weight_logits": torch.tensor([0.0, float("inf")])},
        )
    state = weighted.fitted_state()
    assert list(state) == ["layer_weight_logits"]
    restored = SpatialFusion(weighted_recipe, fitted_state=state)
    assert torch.equal(
        restored.fitted_state()["layer_weight_logits"],
        state["layer_weight_logits"],
    )
    fixed_recipe = resolve_spatial_fusion(
        ("blocks.5", "blocks.11"),
        (6, 6),
        kind="single-stage",
        aggregation="mean",
    )
    assert SpatialFusion(fixed_recipe, fitted_state={}).fitted_state() == {}
    with pytest.raises(ValueError):
        SpatialFusion(
            fixed_recipe,
            fitted_state={"layer_weight_logits": torch.zeros(2)},
        )


def test_fusion_keeps_input_order_but_executes_by_depth():
    # C maps each stage grid to its source projection by execution order, not
    # by user-list position.
    layers = ("blocks.8", "blocks.2", "blocks.11", "blocks.5")
    recipe = resolve_spatial_fusion(
        layers, (2, 2, 2, 2), kind="multi-scale", aggregation="per-layer", width=2
    )
    assert recipe.layers == layers
    assert recipe.execution_order == (2, 0, 3, 1)
    fusion = SpatialFusion(recipe)
    # Projection 2 belongs to the deepest source blocks.11 (coarsest stage).
    with torch.no_grad():
        for projection in fusion.projections:
            projection.weight.zero_()
            projection.bias.zero_()
        fusion.projections[2].bias[0] = 1.0
        for refinement in fusion.refinements:
            refinement.conv1.weight.zero_()
            refinement.conv1.bias.zero_()
            refinement.conv2.weight.zero_()
            refinement.conv2.bias.zero_()
    inputs = tuple(
        torch.zeros(1, 2, 3, 5, requires_grad=False) for _ in range(4)
    )
    output = fusion(inputs)
    assert tuple(output.shape) == (1, 2, 12, 20)
    # Only source 2 projects to channel 0; because source 2 is the deepest it
    # starts at the coarsest grid and is upsampled to 12x20.
    assert torch.allclose(output[:, 0].detach(), torch.ones_like(output[:, 0].detach()))
    assert torch.all(output[:, 1].detach() == 0.0)
    # Projection 0 belongs to blocks.8 (second coarsest). Give it channel 1 a
    # distinct grid size; the output must reflect that mapping too.
    with torch.no_grad():
        fusion.projections[0].bias[1] = 1.0
    output = fusion(inputs)
    assert torch.allclose(output[:, 0].detach(), torch.ones_like(output[:, 0].detach()))
    assert torch.allclose(output[:, 1].detach(), torch.ones_like(output[:, 1].detach()))


def test_final_only_is_unchanged():
    from otuformer.vision.spatial_fusion import SpatialFusion

    layers = ("blocks.0", "blocks.3", "blocks.7", "blocks.11")
    recipe = resolve_spatial_fusion(
        layers, (2, 2, 2, 2), kind="multi-scale", aggregation="per-layer", width=2
    )
    fusion = SpatialFusion(recipe)
    inputs = tuple(torch.arange(30, dtype=torch.float32).reshape(1, 2, 3, 5) for _ in layers)
    final = fusion(inputs)
    levels = fusion.forward_levels(inputs, stage_indices=(0, 1, 2, 3))
    assert len(levels) == 4
    torch.testing.assert_close(levels[-1], final)


def test_original_recipe_prefix_geometry():
    from otuformer.vision.spatial_fusion import (
        SpatialFusion,
        fusion_state_shapes,
        validate_fusion_fitted_state,
    )

    layers = ("blocks.0", "blocks.3", "blocks.7", "blocks.11")
    recipe = resolve_spatial_fusion(
        layers, (2, 2, 2, 2), kind="multi-scale", aggregation="per-layer", width=2
    )
    full = SpatialFusion(recipe)
    prefix = SpatialFusion(recipe, executed_prefix=2)
    full_state = full.fitted_state()
    prefix_shapes = fusion_state_shapes(recipe, executed_prefix=2)
    prefix_names = set(prefix_shapes)
    assert set(prefix.canonical_parameter_names()) == prefix_names
    assert "projections.0.weight" not in prefix_names  # omitted tail source
    assert "projections.1.weight" not in prefix_names
    assert "refinements.1.conv1.weight" not in prefix_names
    # Reachable parameters retain their original full-recipe names.
    assert "projections.2.weight" in prefix_names and "refinements.0.conv1.weight" in prefix_names
    prefix_state = validate_fusion_fitted_state(
        recipe,
        {name: full_state[name] for name in prefix_names},
        executed_prefix=2,
    )
    reconstructed = SpatialFusion(
        recipe, fitted_state=prefix_state, executed_prefix=2
    )
    assert set(reconstructed.canonical_parameter_names()) == prefix_names
    with pytest.raises(ValueError):
        validate_fusion_fitted_state(recipe, full_state, executed_prefix=2)
    inputs = tuple(torch.arange(30, dtype=torch.float32).reshape(1, 2, 3, 5) for _ in layers)
    with pytest.raises(ValueError, match="incomplete executed prefix"):
        prefix(inputs)
    full_levels = full.forward_levels(inputs, stage_indices=(0, 1))
    prefix_levels = reconstructed.forward_levels(inputs, stage_indices=(0, 1))
    assert tuple(full_levels[0].shape[-2:]) == (2, 3)
    assert tuple(full_levels[1].shape[-2:]) == (3, 5)
    for left, right in zip(full_levels, prefix_levels):
        torch.testing.assert_close(left, right)
    with pytest.raises(ValueError, match="unique|out of range|prefix"):
        reconstructed.forward_levels(inputs, stage_indices=(1, 1))
