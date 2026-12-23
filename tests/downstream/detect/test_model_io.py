"""Task 7 strict detection head/snapshot validation tests."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
import torch

from otuformer.data.provenance import canonical_digest
from otuformer.downstream.detect.levels import plan_detection_levels
from otuformer.downstream.detect.model import DetectionRecipe, build_detector
from otuformer.downstream.detect.model_io import (
    head_identity,
    load_detection_head,
    save_detection_head,
    snapshot_identity,
    validate_head_payload,
    validate_snapshot_payload,
)
from otuformer.downstream.detect.records import CategoryMap
from otuformer.vision.features import FeatureContract, LayerSpec
from otuformer.vision.spatial_fusion import resolve_spatial_fusion


def contract():
    return FeatureContract(
        layers=(LayerSpec(path="blocks.11", block_index=11, grid_hw=(4, 4), channels=8),),
        input_hw=(64, 64), patch_hw=(16, 16), prefix_tokens=1, norm="backbone",
        norm_module={"path": "norm", "qualname": "timm.layers.norm.LayerNorm"},
        l2=False, epsilon=1e-12,
        normalization={"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        model_identity={"architecture": "test-detection"},
    )


def recipe(**kw):
    defaults = dict(
        hidden_dim=8, encoder_layers=1, decoder_layers=1, heads=2,
        ffn_dim=16, rpe_hidden_dim=4, num_queries=20, one_to_many_queries=60,
        cdn_num_denoising=4,
    )
    defaults.update(kw)
    return DetectionRecipe(**defaults)


def fusion(recipe_obj):
    return resolve_spatial_fusion(
        ("blocks.11",), (recipe_obj.hidden_dim,), kind="single-stage", aggregation=None
    )


def plan_dict(recipe_obj, fusion_obj):
    plan = plan_detection_levels(fusion_obj, (4, 4), policy="selected")
    return {
        "indices": list(plan.indices),
        "output_grids": [list(item) for item in plan.output_grids],
        "executed_prefix": plan.executed_prefix,
        "identity": dict(plan.identity),
    }


def make_head(recipe_obj=None, *, content=True, tuned=False, epoch=1):
    recipe_obj = recipe_obj or recipe(learn_query_content=content)
    fusion_obj = fusion(recipe_obj)
    model = build_detector(
        recipe_obj, fusion_obj, categories=CategoryMap(("Head",), (7,)),
        executed_prefix=1, device=torch.device("cpu"),
    )
    tuned_state = {"blocks.11.weight": torch.arange(8, dtype=torch.float32)} if tuned else {}
    payload = {
        "artifact_type": "detection-head",
        "recipe": recipe_obj.to_json(),
        "categories": CategoryMap(("Head",), (7,)).to_json(),
        "feature_contract": contract().to_json(),
        "fusion_recipe": fusion_obj.to_json(),
        "level_plan": plan_dict(recipe_obj, fusion_obj),
        "encoder_binding": {
            "base_checkpoint_sha256": "a" * 64,
            "branch": "teacher",
            "architecture_sha256": "b" * 64,
            "trainable_blocks": 1 if tuned else 0,
            "tuned_parameter_names": list(tuned_state),
            "tuned_state_sha256": __import__("otuformer.downstream.detect.model_io", fromlist=["state_sha256"]).state_sha256(tuned_state),
        },
        "model_state": {name: tensor.detach().clone() for name, tensor in model.state_dict().items()},
        "tuned_backbone_state": tuned_state,
        "selection": {
            "weight_source": "ema", "epoch": epoch, "optimizer_update": epoch,
            "metric_name": "ap", "metric_value": 0.5,
            "validation_identity": {"fold": "val"},
            "ema": {"momentum": 0.9999, "warmup_updates": 2000, "updates": epoch},
        },
    }
    payload["identity"] = head_identity(payload)
    return payload


def make_snapshot(*, content=True, tuned=False, epoch=2):
    head = make_head(content=content, tuned=tuned, epoch=epoch - 1)
    recipe_obj = recipe(learn_query_content=content, **{k: v for k, v in head["recipe"].items() if k != "learn_query_content"})
    # rebuild directly from head recipe to preserve exact fields
    recipe_obj = DetectionRecipe.from_json(head["recipe"])
    live = {name: tensor.detach().clone() + 1.0 for name, tensor in head["model_state"].items()}
    ema = {name: tensor.detach().clone() + 2.0 for name, tensor in head["model_state"].items()}
    live_tuned = {}
    ema_tuned = {}
    if tuned:
        live_tuned = {"blocks.11.weight": torch.arange(8, dtype=torch.float32) + 3.0}
        ema_tuned = {"blocks.11.weight": torch.arange(8, dtype=torch.float32) + 4.0}
    names = list(live_state_names(live))
    snapshot = {
        "artifact_type": "detection-training-snapshot",
        "run_id": "run-1",
        "binding": {"run_id": "run-1", "train_rows": ["a"], "val_rows": ["b"]},
        "recipe": head["recipe"],
        "categories": head["categories"],
        "feature_contract": head["feature_contract"],
        "fusion_recipe": head["fusion_recipe"],
        "level_plan": head["level_plan"],
        "encoder_binding": head["encoder_binding"],
        "live_state": live,
        "live_tuned_state": live_tuned,
        "ema_state": {
            "model_state": ema,
            "tuned_backbone_state": ema_tuned,
            "updates": epoch, "momentum": 0.9999, "warmup_updates": 2000,
        },
        "best_head": head,
        "optimizer_state": {"state": {"0": {"step": torch.tensor(2.0)}}, "param_groups": [{"params": [0]}]},
        "parameter_groups": [
            {"names": names, "lr": 1e-4, "weight_decay": 1e-4},
        ],
        "lr_state": {"policy": "constant", "cursor": epoch},
        "cursor": {"epoch": epoch, "next_batch": 0, "optimizer_update": epoch},
        "history": [{"epoch": 1}],
        "stopping": {
            "selected_epoch": epoch - 1, "selected_metric": "ap",
            "best_metric_value": 0.5, "nonimproving_epochs": 0,
        },
        "rng_state": {
            "python": {"version": 1, "state": [1]},
            "numpy": {"version": 1, "state": [1]},
            "torch_cpu": {"state": [1]},
            "device": {"kind": "cpu", "state": [1]},
        },
        "sampler_state": {"ordered_rows": [0, 1], "cursor": 0},
        "augmentation_state": {"profile": "none"},
        "denoising_state": {
            "recipe": {"num_denoising": 4, "label_noise_ratio": 0.5, "box_noise_scale": 1.0},
            "draw_order": [],
            "rng_state": {"state": [1]},
        },
        "numeric_mode": "frozen-cpu-float32",
        "validation_settings": {"max_dets": [1, 10, 100], "min_score": 0, "max_detections": 100},
    }
    snapshot["identity"] = snapshot_identity(snapshot)
    return snapshot


def live_state_names(state):
    return sorted(state)


def expected_construction(snapshot):
    return {
        "categories": snapshot["categories"],
        "feature_contract": snapshot["feature_contract"],
        "fusion_recipe": snapshot["fusion_recipe"],
        "level_plan": snapshot["level_plan"],
        "encoder_binding": snapshot["encoder_binding"],
    }


def test_head_roundtrip_and_strict_validation(tmp_path):
    for content in (True, False):
        head = make_head(content=content)
        path = tmp_path / f"head-{content}.pth"
        save_detection_head(path, head)
        loaded = load_detection_head(path, expected=expected_construction(head))
        assert loaded["identity"] == head["identity"]
        torch.testing.assert_close(
            loaded["model_state"]["class_heads.0.weight"],
            head["model_state"]["class_heads.0.weight"],
        )
    head = make_head()
    validate_head_payload(head)
    # malformed/unknown/mixed family
    with pytest.raises(ValueError, match="wrong|missing|unknown"):
        validate_head_payload({**head, "artifact_type": "semantic-head"})
    with pytest.raises(ValueError, match="unknown"):
        validate_head_payload({**head, "extra": 1})
    missing = {k: v for k, v in head.items() if k != "selection"}
    with pytest.raises(ValueError, match="missing"):
        validate_head_payload(missing)
    # NaN tensor and missing required head parameter
    bad_state = dict(head["model_state"])
    bad_state["class_heads.0.bias"] = torch.full_like(bad_state["class_heads.0.bias"], float("nan"))
    bad = {**head, "model_state": bad_state}
    with pytest.raises(ValueError, match="finite"):
        validate_head_payload(bad)
    missing_param = dict(head["model_state"])
    del missing_param["class_heads.0.bias"]
    bad = {**head, "model_state": missing_param}
    bad["identity"] = head_identity(bad)
    with pytest.raises(ValueError, match="missing required parameter"):
        validate_head_payload(bad)
    # duplicate categories
    bad = {**head, "categories": {"names": ["A", "A"], "source_ids": [1, 2]}}
    bad["identity"] = head["identity"]
    with pytest.raises(ValueError, match="repeat"):
        validate_head_payload(bad)
    # bool-as-int and consumed-level mismatch
    bad = {**head, "encoder_binding": {**head["encoder_binding"], "trainable_blocks": True}}
    bad["identity"] = head_identity(bad)
    with pytest.raises(ValueError, match="integer"):
        validate_head_payload(bad)
    bad = {**head, "level_plan": {**head["level_plan"], "executed_prefix": 0}}
    bad["identity"] = head["identity"]
    with pytest.raises(ValueError):
        validate_head_payload(bad)
    # edited array checksum
    edited = {**head, "model_state": {**head["model_state"]}}
    edited["model_state"]["class_heads.0.bias"] = edited["model_state"]["class_heads.0.bias"] + 1.0
    with pytest.raises(ValueError, match="identity mismatch"):
        validate_head_payload(edited)


def test_position_identity_mismatch_refused_before_state_validation(tmp_path):
    import copy
    head = make_head()
    base_position = copy.deepcopy(head["recipe"]["position_identity"])
    mutations = [
        lambda p: p["modes"]["native-mask-sine"].__setitem__("normalization", "identity"),
        lambda p: p["modes"]["real-centre-sine"].__setitem__("extent_policy", "view-wh"),
        lambda p: p.__setitem__("rpe_type", "abs_log8"),
        lambda p: p.__setitem__("rpe_units", "normalized"),
        lambda p: p.__setitem__("rpe_direction", "key-minus-box-corner"),
        lambda p: p["modes"]["native-mask-sine"].__setitem__("extent_policy", "view-wh"),
        lambda p: p.__setitem__("key_order", "reordered"),
    ]
    for mutate in mutations:
        position = copy.deepcopy(base_position)
        mutate(position)
        bad_recipe = copy.deepcopy(head["recipe"])
        bad_recipe["position_identity"] = position
        bad = {**head, "recipe": bad_recipe, "model_state": {"bad": torch.tensor(float("nan"))}}
        bad["identity"] = {"wrong": "digest"}
        with pytest.raises(ValueError):
            validate_head_payload(bad)
    # Mapping key order itself is part of the canonical identity.
    reordered = {k: copy.deepcopy(base_position[k]) for k in reversed(list(base_position))}
    bad_recipe = copy.deepcopy(head["recipe"])
    bad_recipe["position_identity"] = reordered
    bad = {**head, "recipe": bad_recipe, "identity": {"wrong": "digest"}}
    with pytest.raises(ValueError, match="key set/order"):
        validate_head_payload(bad)


def test_snapshot_validation_roundtrip_both_modes_and_tuned():
    for content in (True, False):
        for tuned in (False, True):
            snap = make_snapshot(content=content, tuned=tuned)
            validate_snapshot_payload(snap)
            assert snap["ema_state"]["updates"] == 2
            # Snapshot stores live and EMA current states plus a separate best head.
            torch.testing.assert_close(
                snap["live_state"]["class_heads.0.bias"],
                snap["ema_state"]["model_state"]["class_heads.0.bias"] - 1.0,
            )
            assert snap["best_head"]["model_state"]["class_heads.0.bias"].data_ptr() != snap["live_state"]["class_heads.0.bias"].data_ptr()


def test_snapshot_rejects_missing_ema_counter_duplicate_optimizer_and_checksum():
    snap = make_snapshot()
    bad = {**snap, "ema_state": {k: v for k, v in snap["ema_state"].items() if k != "updates"}}
    with pytest.raises(ValueError, match="missing"):
        validate_snapshot_payload(bad)
    for bad_rng in (
        {"kind": "tpu", "state": [1]},
        {"kind": "mps", "state": []},
        {"kind": "mps"},
    ):
        bad_rng_state = {**snap, "rng_state": {**snap["rng_state"], "device": bad_rng}}
        bad_rng_state["identity"] = snapshot_identity(bad_rng_state)
        with pytest.raises(ValueError, match="rng_state.device|device replay"):
            validate_snapshot_payload(bad_rng_state)
    dup_names = list(snap["parameter_groups"][0]["names"])
    bad = {
        **snap,
        "parameter_groups": [
            snap["parameter_groups"][0],
            {"names": [dup_names[0]], "lr": 1e-4, "weight_decay": 0.0},
        ],
    }
    with pytest.raises(ValueError, match="duplicate optimizer parameter name"):
        validate_snapshot_payload(bad)
    edited = {**snap, "ema_state": {**snap["ema_state"], "model_state": {**snap["ema_state"]["model_state"]}}}
    edited["ema_state"]["model_state"]["class_heads.0.bias"] = (
        edited["ema_state"]["model_state"]["class_heads.0.bias"] + 1.0
    )
    with pytest.raises(ValueError, match="identity mismatch"):
        validate_snapshot_payload(edited)


def test_snapshot_identity_precedes_state_validation(tmp_path):
    snap = make_snapshot()
    path = tmp_path / "bad-state-snapshot.pth"
    snapshot_bad_state = {**snap, "live_state": "not-a-state"}
    torch.save(snapshot_bad_state, path)
    expected = expected_construction(snap)
    for key in ("categories", "feature_contract", "fusion_recipe", "level_plan", "encoder_binding"):
        mismatch = dict(expected)
        if key == "categories":
            mismatch[key] = {"names": ["Other"], "source_ids": [9]}
        elif key == "feature_contract":
            changed = contract().to_json()
            changed["l2"] = True
            mismatch[key] = changed
        elif key == "fusion_recipe":
            mismatch[key] = {**snap["fusion_recipe"], "width": 999}
        elif key == "level_plan":
            mismatch[key] = {**snap["level_plan"], "executed_prefix": 99}
        else:
            mismatch[key] = {**snap["encoder_binding"], "branch": "student"}
        from otuformer.downstream.detect.model_io import load_detection_snapshot
        with pytest.raises(ValueError, match=f"{key} does not match expected identity"):
            load_detection_snapshot(path, expected=mismatch, out_dir=tmp_path)


def test_state_schema_tamper_with_recomputed_identity_rejected():
    head = make_head()
    # delete a real non-head parameter and recompute identity
    for mutate in (
        lambda st: st.pop("encoder_layers.0.linear1.weight"),
        lambda st: st.__setitem__("not_a_real_parameter", torch.zeros(1)),
        lambda st: st.__setitem__("encoder_layers.0.linear1.weight", st["encoder_layers.0.linear1.weight"].double()),
        lambda st: st.__setitem__("encoder_layers.0.linear1.weight", st["encoder_layers.0.linear1.weight"].reshape(-1)),
    ):
        state = {k: v.detach().clone() if isinstance(v, torch.Tensor) else v for k, v in head["model_state"].items()}
        mutate(state)
        bad = {**head, "model_state": state}
        bad["identity"] = head_identity(bad)
        with pytest.raises(ValueError, match="model_state"):
            validate_head_payload(bad)

    snap = make_snapshot(tuned=True)
    for family in ("live", "ema"):
        for mutate in (
            lambda st: st.pop("encoder_layers.0.linear1.weight"),
            lambda st: st.__setitem__("not_a_real_parameter", torch.zeros(1)),
        ):
            state = {k: v.detach().clone() for k, v in (
                snap["live_state"] if family == "live" else snap["ema_state"]["model_state"]
            ).items()}
            mutate(state)
            bad = {**snap}
            if family == "live":
                bad["live_state"] = state
            else:
                bad["ema_state"] = {**snap["ema_state"], "model_state": state}
            bad["identity"] = snapshot_identity(bad)
            with pytest.raises(ValueError, match=f"{family}" if family == "live" else "ema_state.model_state"):
                validate_snapshot_payload(bad)
    # tuned suffix missing/extra keys with recomputed identity
    bad = {**snap, "live_tuned_state": {}}
    bad["identity"] = snapshot_identity(bad)
    with pytest.raises(ValueError, match="tuned"):
        validate_snapshot_payload(bad)
    head_bad = make_head(tuned=True)
    head_bad["tuned_backbone_state"] = {"blocks.11.weight": torch.zeros(8)}
    head_bad["identity"] = head_identity(head_bad)
    with pytest.raises(ValueError, match="tuned_state_sha256"):
        validate_head_payload(head_bad)


def test_identity_binds_fusion_level_and_encoder_binding_mutations():
    import copy
    head = make_head()
    original = head["identity"]["semantic_sha256"]
    # Different still-valid fusion recipe.
    fusion_recipe = copy.deepcopy(head["fusion_recipe"])
    fusion_recipe["layers"] = ["blocks.12"]
    changed = {**head, "fusion_recipe": fusion_recipe}
    changed_identity = head_identity(changed)
    assert changed_identity["fusion_sha256"] != head["identity"]["fusion_sha256"]
    assert changed_identity["semantic_sha256"] != original
    with pytest.raises(ValueError, match="identity mismatch"):
        validate_head_payload(changed)
    changed["identity"] = changed_identity
    validate_head_payload(changed)

    # Different still-valid level plan identity.
    level_plan = copy.deepcopy(head["level_plan"])
    level_plan["identity"]["source_grid_hw"] = [8, 8]
    level_plan["identity"]["digest"] = canonical_digest(
        {k: v for k, v in level_plan["identity"].items() if k != "digest"}
    )
    changed = {**head, "level_plan": level_plan}
    changed_identity = head_identity(changed)
    assert changed_identity["level_plan_sha256"] != head["identity"]["level_plan_sha256"]
    assert changed_identity["semantic_sha256"] != original
    with pytest.raises(ValueError, match="identity mismatch"):
        validate_head_payload(changed)
    changed["identity"] = changed_identity
    validate_head_payload(changed)

    # Different checkpoint binding.
    binding = {**head["encoder_binding"], "base_checkpoint_sha256": "c" * 64}
    changed = {**head, "encoder_binding": binding}
    changed_identity = head_identity(changed)
    assert changed_identity["encoder_binding_sha256"] != head["identity"]["encoder_binding_sha256"]
    assert changed_identity["semantic_sha256"] != original
    with pytest.raises(ValueError, match="identity mismatch"):
        validate_head_payload(changed)
    changed["identity"] = changed_identity
    validate_head_payload(changed)

    # Snapshot identity binds its construction/binding fields; recomputed sha changes.
    snap = make_snapshot()
    snap_changed = {**snap, "binding": {**snap["binding"], "train_rows": ["a", "c"]}}
    old_identity = snap["identity"]["semantic_sha256"]
    new_identity = snapshot_identity(snap_changed)
    assert new_identity["semantic_sha256"] != old_identity
    assert new_identity["binding_sha256"] != snap["identity"]["binding_sha256"]
    with pytest.raises(ValueError, match="identity mismatch"):
        validate_snapshot_payload(snap_changed)
    snap_changed["identity"] = new_identity
    validate_snapshot_payload(snap_changed)
    # Mutating snapshot fusion without updating embedded best head is rejected.
    bad_fusion = {**snap, "fusion_recipe": copy.deepcopy(snap["fusion_recipe"])}
    bad_fusion["fusion_recipe"]["layers"] = ["blocks.12"]
    bad_fusion["identity"] = snapshot_identity(bad_fusion)
    with pytest.raises(ValueError, match="best_head fusion_recipe differs"):
        validate_snapshot_payload(bad_fusion)


def test_snapshot_identity_binds_construction_with_no_best_head():
    import copy
    snap = make_snapshot()
    snap = {**snap, "best_head": None}
    snap["identity"] = snapshot_identity(snap)
    validate_snapshot_payload(snap)
    original = snap["identity"]["semantic_sha256"]
    mutations = []
    fusion_changed = {**snap, "fusion_recipe": copy.deepcopy(snap["fusion_recipe"])}
    fusion_changed["fusion_recipe"]["layers"] = ["blocks.12"]
    mutations.append(("fusion_sha256", fusion_changed))
    level_changed = {**snap, "level_plan": copy.deepcopy(snap["level_plan"])}
    level_changed["level_plan"]["identity"]["source_grid_hw"] = [8, 8]
    level_changed["level_plan"]["identity"]["digest"] = canonical_digest(
        {k: v for k, v in level_changed["level_plan"]["identity"].items() if k != "digest"}
    )
    mutations.append(("level_plan_sha256", level_changed))
    binding_changed = {**snap, "encoder_binding": {**snap["encoder_binding"], "base_checkpoint_sha256": "d" * 64}}
    mutations.append(("encoder_binding_sha256", binding_changed))
    for digest_key, changed in mutations:
        assert snapshot_identity(changed)[digest_key] != snap["identity"][digest_key]
        assert snapshot_identity(changed)["semantic_sha256"] != original
        with pytest.raises(ValueError, match="identity mismatch"):
            validate_snapshot_payload(changed)
        changed["identity"] = snapshot_identity(changed)
        validate_snapshot_payload(changed)
