"""Versioned global CLS readout contract tests (Task 1)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from otuformer.constants import CLS_FEATURE_SCHEMA_VERSION
from otuformer.vision.features import (
    ClsReadoutContract,
    ClsRepresentationSpec,
    FeatureContract,
    LayerSpec,
    cls_feature_contract_sha256,
    resolve_cls_feature_contract,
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


def _resolve(encoder, preset, aggregation, patch=False):
    choice = resolve_cls_readout_choice(preset, aggregation, patch)
    contract = resolve_cls_readout_contract(
        encoder,
        32,
        choice,
        normalization={"mean": [], "std": [], "space": "unspecified"},
        model_identity={},
    )
    return choice, contract


def test_omitted_and_explicit_last_per_layer_resolve_identical_v1_contract():
    encoder = _encoder()
    legacy = resolve_cls_feature_contract(
        encoder,
        32,
        ("blocks.11",),
        normalization={"mean": [], "std": [], "space": "unspecified"},
        model_identity={},
    )
    for preset, aggregation in ((None, None), ("last", None), ("last", "per-layer")):
        choice = resolve_cls_readout_choice(preset, aggregation, False)
        assert choice.contract_version == 1
        assert choice.preset == "last"
        assert choice.aggregation == "per-layer"
    _, contract = _resolve(encoder, "last", "per-layer")
    assert isinstance(contract, FeatureContract)
    assert contract.to_cls_json() == legacy.to_cls_json()
    assert cls_feature_contract_sha256(contract) == cls_feature_contract_sha256(legacy)


def test_v1_contract_serialization_and_digest_are_unchanged():
    encoder = _encoder()
    _, contract = _resolve(encoder, "last", "per-layer")
    payload = contract.to_cls_json()
    assert set(payload) == {
        "kind",
        "cls_feature_schema_version",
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
        "aggregation",
        "norm_order",
        "l2_order",
        "representations",
    }
    assert payload["kind"] == "cls"
    assert payload["cls_feature_schema_version"] == 1
    assert payload["representations"] == [
        {
            "id": "blocks.11",
            "sources": ["blocks.11"],
            "channels": 192,
            "channel_slices": None,
        }
    ]
    assert FeatureContract.from_cls_json(payload) == contract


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
def test_v2_choice_resolves_roundtrips_and_has_exact_shape(
    preset, aggregation, patch, width, descriptor
):
    encoder = _encoder()
    choice, contract = _resolve(encoder, preset, aggregation, patch)
    assert choice.contract_version == CLS_FEATURE_SCHEMA_VERSION == 2
    assert isinstance(contract, ClsReadoutContract)
    payload = contract.to_cls_json()
    assert payload["kind"] == "cls"
    assert payload["cls_feature_schema_version"] == 2
    assert payload["source_preset"] == preset
    assert payload["aggregation"] == aggregation
    assert payload["norm"] == "backbone"
    assert payload["norm_order"] == "per-layer"
    assert contract.representations[0].id == descriptor
    assert contract.representations[0].channels == width
    assert contract.representations[0].grid_hw is None
    if patch:
        assert payload["representations"][0]["grid_hw"] is None
        assert "cls_layer_slices" in payload["representations"][0]
    else:
        assert "cls_layer_slices" not in payload["representations"][0]
    parsed = ClsReadoutContract.from_json(payload)
    assert parsed == contract
    assert parsed.to_cls_json() == payload


def test_depth_four_presets_keep_distinct_identities():
    encoder = _encoder()
    _, last4 = _resolve(encoder, "last4", "mean")
    _, distributed = _resolve(encoder, "distributed4", "mean")
    depth4_layers = tuple(
        replace(layer, path=f"blocks.{index}", block_index=index)
        for index, layer in enumerate(last4.layers[:1] * 4)
    )
    # Both presets resolve to blocks.0..3 at depth 4 but stay distinct.
    a = replace(
        last4,
        layers=depth4_layers,
        source_preset="last4",
        representations=(
            ClsRepresentationSpec(
                id="mean",
                sources=("blocks.0", "blocks.1", "blocks.2", "blocks.3"),
                channels=192,
            ),
        ),
    )
    b = replace(
        a,
        source_preset="distributed4",
    )
    assert a.layer_paths == b.layer_paths == (
        "blocks.0",
        "blocks.1",
        "blocks.2",
        "blocks.3",
    )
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
        resolve_cls_readout_contract(
            encoder,
            32,
            choice,
            normalization={"mean": [], "std": [], "space": "unspecified"},
            model_identity={},
        )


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


def test_v2_parser_rejects_missing_extra_and_unknown_fields():
    encoder = _encoder()
    _, contract = _resolve(encoder, "last4", "concat", True)
    base = contract.to_cls_json()
    missing = dict(base)
    missing.pop("patch_pool")
    with pytest.raises(ValueError, match="missing"):
        ClsReadoutContract.from_json(missing)
    extra = dict(base)
    extra["unexpected"] = 1
    with pytest.raises(ValueError, match="unexpected"):
        ClsReadoutContract.from_json(extra)
    wrong_version = dict(base)
    wrong_version["cls_feature_schema_version"] = 1
    with pytest.raises(ValueError, match="unsupported"):
        ClsReadoutContract.from_json(wrong_version)
    wrong_kind = dict(base)
    wrong_kind["kind"] = "spatial"
    with pytest.raises(ValueError, match="kind"):
        ClsReadoutContract.from_json(wrong_kind)
    bad_patch = dict(base)
    bad_patch["patch_pool"] = {**base["patch_pool"], "source": "blocks.0"}
    with pytest.raises(ValueError, match="patch_pool"):
        ClsReadoutContract.from_json(bad_patch)
    bad_desc = dict(base)
    bad_desc["representations"] = [
        {**base["representations"][0], "sources": ["cls", "patch_pool:blocks.0"]}
    ]
    with pytest.raises(ValueError):
        ClsReadoutContract.from_json(bad_desc)
    bad_slice = dict(base)
    bad_slice["representations"] = [
        {**base["representations"][0], "channel_slices": [[0, 500], [600, 960]]}
    ]
    with pytest.raises(ValueError, match="tile"):
        ClsReadoutContract.from_json(bad_slice)
    bad_width = dict(base)
    bad_width["representations"] = [
        {**base["representations"][0], "channels": 959}
    ]
    with pytest.raises(ValueError):
        ClsReadoutContract.from_json(bad_width)


def test_v2_rejects_norm_none_and_patch_with_l2():
    encoder = _encoder()
    choice = resolve_cls_readout_choice("last", "per-layer", True)
    with pytest.raises(ValueError, match="L2"):
        resolve_cls_readout_contract(
            encoder,
            32,
            choice,
            normalization={"mean": [], "std": [], "space": "unspecified"},
            model_identity={},
            l2=True,
        )
    _, base = _resolve(encoder, "last4", "mean")
    payload = base.to_cls_json()
    payload["norm"] = "none"
    with pytest.raises(ValueError, match="norm"):
        ClsReadoutContract.from_json(payload)


def test_v2_digest_is_stable_across_key_order_and_changes_with_semantics():
    encoder = _encoder()
    _, contract = _resolve(encoder, "last4", "weighted-sum", False)
    payload = contract.to_cls_json()
    reordered = {key: payload[key] for key in reversed(list(payload))}
    parsed = ClsReadoutContract.from_json(reordered)
    assert parsed.to_cls_json() == payload
    assert cls_feature_contract_sha256(parsed) == cls_feature_contract_sha256(contract)
    # Replace layers with the matching distributed4 preset paths (depth 12).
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
            ClsRepresentationSpec(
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
    fixed_paths = resolve_block_resolution(last4)
    for preset in ("last4", "distributed4"):
        for aggregation in ("mean", "concat", "weighted-sum"):
            for patch in (False, True):
                _, contract = _resolve(encoder, preset, aggregation, patch)
                paths = expected_paths(preset, 12)
                assert contract.layer_paths == paths
                assert contract.to_cls_json()["layers"][0]["path"] == paths[0]
                if aggregation == "concat":
                    expected_width = (5 if patch else 4) * 192
                elif patch:
                    expected_width = 384
                else:
                    expected_width = 192
                assert contract.representations[0].channels == expected_width
    assert fixed_paths


def resolve_block_resolution(contract):
    return contract.layer_paths


def expected_paths(preset, depth):
    if preset == "last4":
        return tuple(f"blocks.{index}" for index in range(depth - 4, depth))
    return tuple(f"blocks.{(k * depth + 3) // 4 - 1}" for k in range(1, 5))
