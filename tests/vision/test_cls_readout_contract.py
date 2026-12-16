"""Unified CLS feature/readout contract tests (Task 1)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from otuformer.vision.cls_readout import ClsReadout, ClsReadoutSources
from otuformer.vision.features import (
    ClsFeatureContract,
    RepresentationSpec,
    cls_feature_contract_sha256,
    resolve_cls_feature_contract,
    resolve_cls_readout_choice,
    resolve_cls_readout_contract,
)
from otuformer.vision.model import OTUFormerEncoder

_COMMON = {
    "normalization": {"mean": [], "std": [], "space": "unspecified"},
    "model_identity": {},
}


def _encoder():
    model = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224",
        out_dim=8,
        pretrained=False,
        img_size=32,
    )
    model.eval()
    return model


def _resolve(encoder, preset, aggregation, patch=False, *, l2=False):
    choice = resolve_cls_readout_choice(preset, aggregation, patch)
    contract = resolve_cls_readout_contract(
        encoder, 32, choice, l2=l2, **_COMMON
    )
    return choice, contract


def test_default_final_cls_predicate_and_unified_contract():
    encoder = _encoder()
    explicit = resolve_cls_feature_contract(
        encoder, 32, ("blocks.11",), **_COMMON
    )
    for preset, aggregation in ((None, None), ("last", None), ("last", "per-layer")):
        choice = resolve_cls_readout_choice(preset, aggregation, False)
        assert choice.is_default_final_cls
        assert choice.preset == "last"
        assert choice.aggregation == "per-layer"
    choice, contract = _resolve(encoder, "last", "per-layer")
    assert isinstance(contract, ClsFeatureContract)
    assert choice.is_default_final_cls
    assert explicit.source_preset is None
    assert contract.source_preset == "last"
    assert contract.to_json()["kind"] == "cls"
    assert explicit.to_json()["kind"] == "cls"
    assert cls_feature_contract_sha256(contract) != cls_feature_contract_sha256(explicit)
    for preset, aggregation, patch in (
        ("last", "per-layer", True),
        ("last4", "mean", False),
        ("last4", "concat", False),
        ("distributed4", "weighted-sum", False),
    ):
        assert not resolve_cls_readout_choice(
            preset, aggregation, patch
        ).is_default_final_cls


def test_unified_contract_serialization_has_no_version_field():
    encoder = _encoder()
    contract = resolve_cls_feature_contract(
        encoder, 32, ("blocks.11",), **_COMMON
    )
    payload = contract.to_json()
    assert set(payload) == {
        "kind",
        "layers",
        "input_hw",
        "patch_hw",
        "prefix_tokens",
        "norm",
        "norm_module",
        "l2",
        "epsilon",
        "normalization",
        "model_identity",
        "source_preset",
        "aggregation",
        "norm_order",
        "l2_order",
        "patch_pool",
        "representations",
    }
    assert "cls_feature_schema_version" not in payload
    assert payload["kind"] == "cls"
    assert payload["source_preset"] is None
    assert payload["representations"] == [
        {
            "id": "blocks.11",
            "sources": ["blocks.11"],
            "grid_hw": None,
            "channels": 192,
            "channel_slices": None,
        }
    ]
    assert ClsFeatureContract.from_json(payload) == contract


@pytest.mark.parametrize(
    "layers,aggregation,kwargs,expected_paths,expected_width,expected_l2_order",
    [
        (("blocks.10", "blocks.11"), "per-layer", {}, ("blocks.10", "blocks.11"), 192, "per-layer"),
        (("blocks.10", "blocks.11"), "mean", {}, ("mean",), 192, "per-layer"),
        (("blocks.10", "blocks.11"), "concat", {}, ("concat",), 384, "per-layer"),
        (("blocks.11",), "per-layer", {"norm": "none"}, ("blocks.11",), 192, "per-layer"),
        (
            ("blocks.10", "blocks.11"),
            "mean",
            {"norm": "backbone", "norm_order": "after-aggregation"},
            ("mean",),
            192,
            "per-layer",
        ),
        (
            ("blocks.10", "blocks.11"),
            "concat",
            {"l2": True, "l2_order": "after-aggregation"},
            ("concat",),
            384,
            "after-aggregation",
        ),
        (
            ("blocks.10", "blocks.11"),
            "mean",
            {"l2": True, "l2_order": "after-aggregation"},
            ("mean",),
            192,
            "after-aggregation",
        ),
    ],
)
def test_explicit_cls_contract_roundtrips_every_current_shape(
    layers, aggregation, kwargs, expected_paths, expected_width, expected_l2_order
):
    encoder = _encoder()
    contract = resolve_cls_feature_contract(
        encoder, 32, layers, aggregation=aggregation, **kwargs, **_COMMON
    )
    assert contract.source_preset is None
    assert contract.aggregation == aggregation
    assert contract.representation_paths == expected_paths
    assert contract.representations[0].channels == expected_width
    assert contract.l2_order == expected_l2_order
    payload = contract.to_json()
    parsed = ClsFeatureContract.from_json(payload)
    assert parsed == contract
    assert parsed.to_json() == payload


def test_shared_parser_accepts_extraction_norm_none_and_after_aggregation_orders():
    encoder = _encoder()
    none_contract = resolve_cls_feature_contract(
        encoder, 32, ("blocks.11",), norm="none", **_COMMON
    )
    assert none_contract.norm == "none"
    assert none_contract.norm_module is None
    assert ClsFeatureContract.from_json(none_contract.to_json()) == none_contract
    after = resolve_cls_feature_contract(
        encoder,
        32,
        ("blocks.10", "blocks.11"),
        aggregation="concat",
        l2=True,
        l2_order="after-aggregation",
        **_COMMON,
    )
    assert after.l2 and after.l2_order == "after-aggregation"
    assert ClsFeatureContract.from_json(after.to_json()) == after


@pytest.mark.parametrize(
    "preset,aggregation,patch,width,descriptor",
    [
        ("last4", "mean", False, 192, "mean"),
        ("distributed4", "weighted-sum", False, 192, "weighted-sum"),
        ("last4", "concat", False, 768, "concat"),
        ("last", "per-layer", True, 384, "cls-patch-concat"),
        ("last4", "mean", True, 384, "cls-patch-concat"),
        ("distributed4", "concat", True, 960, "cls-patch-concat"),
    ],
)
def test_preset_choice_resolves_and_roundtrips(
    preset, aggregation, patch, width, descriptor
):
    encoder = _encoder()
    choice, contract = _resolve(encoder, preset, aggregation, patch)
    assert not choice.is_default_final_cls
    assert isinstance(contract, ClsFeatureContract)
    payload = contract.to_json()
    assert payload["kind"] == "cls"
    assert "cls_feature_schema_version" not in payload
    assert payload["source_preset"] == preset
    assert payload["aggregation"] == aggregation
    assert payload["norm"] == "backbone"
    assert payload["norm_order"] == "per-layer"
    assert "position" not in payload
    assert contract.representations[0].id == descriptor
    assert contract.representations[0].channels == width
    assert contract.representations[0].grid_hw is None
    descriptor_payload = payload["representations"][0]
    assert descriptor_payload["grid_hw"] is None
    if patch and aggregation == "concat":
        assert descriptor_payload["cls_layer_slices"] is not None
    else:
        assert "cls_layer_slices" not in descriptor_payload
    parsed = ClsFeatureContract.from_json(payload)
    assert parsed == contract
    assert parsed.to_json() == payload


def test_weighted_sum_with_post_aggregation_l2_readout_contract():
    encoder = _encoder()
    choice, contract = _resolve(
        encoder, "last4", "weighted-sum", False, l2=True
    )
    assert contract.aggregation == "weighted-sum"
    assert contract.l2 is True
    assert contract.l2_order == "after-aggregation"
    assert contract.patch_pool is None
    payload = contract.to_json()
    assert payload["l2_order"] == "after-aggregation"
    assert ClsFeatureContract.from_json(payload) == contract
    readout = ClsReadout(
        contract, {"layer_weight_logits": torch.zeros(len(contract.layers))}
    )
    sources = ClsReadoutSources(
        cls_layers=tuple(torch.full((2, 192), 3.0) for _ in contract.layers),
        patch_pooled=None,
    )
    fused = readout(sources)
    assert fused.shape == (2, 192)
    assert torch.allclose(
        torch.linalg.vector_norm(fused, dim=-1),
        torch.ones(2),
        atol=1e-6,
    )


def test_patch_contract_with_and_without_concat_roundtrip():
    encoder = _encoder()
    for aggregation in ("per-layer", "mean", "concat", "weighted-sum"):
        preset = "last" if aggregation == "per-layer" else "last4"
        _, contract = _resolve(encoder, preset, aggregation, True)
        assert contract.patch_pool is not None
        payload = contract.to_json()
        descriptor = payload["representations"][0]
        assert descriptor["id"] == "cls-patch-concat"
        assert descriptor["sources"] == ["cls", "patch_pool:blocks.11"]
        assert contract.patch_pool["source"] == "blocks.11"
        if aggregation == "concat":
            assert descriptor["cls_layer_slices"] == [
                [0, 192],
                [192, 384],
                [384, 576],
                [576, 768],
            ]
        else:
            assert "cls_layer_slices" not in descriptor
        assert ClsFeatureContract.from_json(payload) == contract


def test_depth_four_presets_keep_distinct_identities():
    encoder = _encoder()
    _, last4 = _resolve(encoder, "last4", "mean")
    _, distributed = _resolve(encoder, "distributed4", "mean")
    depth4_layers = tuple(
        replace(layer, path=f"blocks.{index}", block_index=index)
        for index, layer in enumerate(last4.layers[:1] * 4)
    )
    paths = ("blocks.0", "blocks.1", "blocks.2", "blocks.3")
    expected = (
        RepresentationSpec(
            id="mean",
            sources=paths,
            channels=192,
            grid_hw=None,
        ),
    )
    a = replace(
        last4,
        layers=depth4_layers,
        source_preset="last4",
        representations=expected,
    )
    b = replace(a, source_preset="distributed4")
    assert a.layer_paths == b.layer_paths == paths
    assert cls_feature_contract_sha256(a) != cls_feature_contract_sha256(b)
    assert a.source_preset != b.source_preset
    assert last4.source_preset == "last4"
    assert distributed.source_preset == "distributed4"


def test_depth_three_fails_before_building(monkeypatch):
    encoder = _encoder()
    import otuformer.vision.features as features

    monkeypatch.setattr(features, "_blocks", lambda backbone: (object(),) * 3)
    choice = resolve_cls_readout_choice("last4", "mean")
    with pytest.raises(ValueError, match="at least 4"):
        resolve_cls_readout_contract(encoder, 32, choice, **_COMMON)


def test_invalid_choice_pairs_are_rejected():
    for preset, aggregation in (
        ("last", "mean"),
        ("last", "concat"),
        ("last", "weighted-sum"),
        ("last4", None),
        ("distributed4", None),
        ("last4", "per-layer"),
        ("distributed4", "per-layer"),
    ):
        with pytest.raises(ValueError):
            resolve_cls_readout_choice(preset, aggregation)
    with pytest.raises(ValueError, match="explicit --feature-layer-preset"):
        resolve_cls_readout_choice(None, "mean")


def test_parser_rejects_missing_extra_unknown_and_versioned_fields():
    encoder = _encoder()
    _, contract = _resolve(encoder, "last4", "concat", True)
    base = contract.to_json()
    missing = dict(base)
    missing.pop("patch_pool")
    with pytest.raises(ValueError, match="missing"):
        ClsFeatureContract.from_json(missing)
    extra = dict(base)
    extra["unexpected"] = 1
    with pytest.raises(ValueError, match="unexpected"):
        ClsFeatureContract.from_json(extra)
    versioned = dict(base)
    versioned["cls_feature_schema_version"] = 2
    with pytest.raises(ValueError, match="regenerate|retrain"):
        ClsFeatureContract.from_json(versioned)
    wrong_kind = dict(base)
    wrong_kind["kind"] = "spatial"
    with pytest.raises(ValueError, match="kind"):
        ClsFeatureContract.from_json(wrong_kind)
    bad_patch = dict(base)
    bad_patch["patch_pool"] = {**base["patch_pool"], "source": "blocks.0"}
    with pytest.raises(ValueError, match="patch_pool"):
        ClsFeatureContract.from_json(bad_patch)
    bad_desc = dict(base)
    bad_desc["representations"] = [
        {**base["representations"][0], "sources": ["cls", "patch_pool:blocks.0"]}
    ]
    with pytest.raises(ValueError):
        ClsFeatureContract.from_json(bad_desc)
    bad_slice = dict(base)
    bad_slice["representations"] = [
        {**base["representations"][0], "channel_slices": [[0, 500], [600, 960]]}
    ]
    with pytest.raises(ValueError, match="tile"):
        ClsFeatureContract.from_json(bad_slice)
    bad_width = dict(base)
    bad_width["representations"] = [
        {**base["representations"][0], "channels": 959}
    ]
    with pytest.raises(ValueError):
        ClsFeatureContract.from_json(bad_width)


def test_invalid_combinations_are_rejected_by_contract_validation():
    encoder = _encoder()
    _, base = _resolve(encoder, "last4", "mean")
    payload = base.to_json()
    # Patch pooling requires L2 disabled and per-layer orders.
    choice = resolve_cls_readout_choice("last", "per-layer", True)
    with pytest.raises(ValueError, match="L2"):
        resolve_cls_readout_contract(encoder, 32, choice, l2=True, **_COMMON)
    bad_patch_norm = dict(payload)
    bad_patch_norm["patch_pool"] = {
        "source": "blocks.11",
        "token_selection": "spatial-only",
        "pooling": "coverage-weighted-mean",
        "coverage": "view-support-fraction",
        "norm": "backbone",
        "norm_order": "per-layer",
    }
    with pytest.raises(ValueError):
        ClsFeatureContract.from_json(bad_patch_norm)
    bad_l2_order = dict(payload)
    bad_l2_order["l2"] = True
    bad_l2_order["aggregation"] = "per-layer"
    bad_l2_order["l2_order"] = "after-aggregation"
    bad_l2_order["representations"] = [
        {
            "id": "blocks.8",
            "sources": ["blocks.8"],
            "grid_hw": None,
            "channels": 192,
            "channel_slices": None,
        }
    ]
    with pytest.raises(ValueError, match="after aggregation"):
        ClsFeatureContract.from_json(bad_l2_order)
    bad_norm_order = dict(payload)
    bad_norm_order["norm_order"] = "after-aggregation"
    with pytest.raises(ValueError, match="mean"):
        # Concat cannot apply the fixed backbone norm after aggregation.
        resolve_cls_feature_contract(
            encoder,
            32,
            ("blocks.10", "blocks.11"),
            aggregation="concat",
            norm_order="after-aggregation",
            **_COMMON,
        )


def test_digest_is_stable_across_key_order_and_changes_with_semantics():
    encoder = _encoder()
    _, contract = _resolve(encoder, "last4", "weighted-sum", False)
    payload = contract.to_json()
    reordered = {key: payload[key] for key in reversed(list(payload))}
    parsed = ClsFeatureContract.from_json(reordered)
    assert parsed.to_json() == payload
    assert cls_feature_contract_sha256(parsed) == cls_feature_contract_sha256(contract)
    from otuformer.vision.features import resolve_block_preset

    paths = resolve_block_preset("distributed4", 12)
    layers = tuple(
        replace(layer, path=path, block_index=int(path.split(".")[1]))
        for layer, path in zip(contract.layers, paths)
    )
    changed = replace(
        contract,
        source_preset="distributed4",
        layers=layers,
        representations=(
            RepresentationSpec(
                id="weighted-sum",
                sources=paths,
                channels=192,
                grid_hw=None,
                channel_slices=None,
            ),
        ),
    )
    assert cls_feature_contract_sha256(changed) != cls_feature_contract_sha256(contract)


def test_repr_widths_and_ordered_sources_for_every_combination():
    encoder = _encoder()
    _, last4 = _resolve(encoder, "last4", "mean")
    fixed_paths = last4.layer_paths
    for preset in ("last4", "distributed4"):
        for aggregation in ("mean", "concat", "weighted-sum"):
            for patch in (False, True):
                _, contract = _resolve(encoder, preset, aggregation, patch)
                paths = expected_paths(preset, 12)
                assert contract.layer_paths == paths
                assert contract.to_json()["layers"][0]["path"] == paths[0]
                if aggregation == "concat":
                    expected_width = (5 if patch else 4) * 192
                elif patch:
                    expected_width = 384
                else:
                    expected_width = 192
                assert contract.representations[0].channels == expected_width
    assert fixed_paths


def expected_paths(preset, depth):
    if preset == "last4":
        return tuple(f"blocks.{index}" for index in range(depth - 4, depth))
    return tuple(f"blocks.{(k * depth + 3) // 4 - 1}" for k in range(1, 5))
