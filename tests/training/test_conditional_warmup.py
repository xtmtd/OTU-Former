"""Conditional warmup defaults and saved-schedule inheritance."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from otuformer.cli_schema import validate_parameters
from otuformer.downstream.classify.commands import validate_training_controls
from otuformer.downstream.classify.operations import prepare as prepare_classify
from otuformer.downstream.detect.runtime import (
    resolve_detection_lr_controls,
    validate_detect_request,
)
from otuformer.downstream.segment.runtime import (
    resolve_semantic_lr_controls,
    validate_request as validate_segment_request,
)
from otuformer.training.finetune_support import resolve_finetune_lr_controls
from otuformer.training.lr_ledger import (
    LR_SCHEDULES,
    build_group_lr_state,
    build_lr_ledger,
    lr_at,
    resolve_new_run_warmup,
    validate_warmup_epochs,
)
from otuformer.training.pretrain_recipe import (
    _build_pretrain_schedules,
    resolve_pretrain_lr_controls,
)
from otuformer.training.step_schedule import cosine_schedule


FAMILIES = ("pretrain", "finetune", "classify", "segment", "detect")


def _fresh_warmup(family, schedule, raw, explicit):
    if family == "pretrain":
        return resolve_pretrain_lr_controls(
            None,
            requested=schedule,
            requested_explicit=True,
            warmup_epochs=raw,
            warmup_explicit=explicit,
        )[1]
    if family == "finetune":
        return resolve_finetune_lr_controls(
            schedule=schedule,
            warmup_epochs=raw,
            schedule_explicit=True,
            warmup_explicit=explicit,
            saved_state=None,
            resuming=False,
        )[1]
    if family == "classify":
        return validate_training_controls(
            {
                "lr_schedule": schedule,
                "warmup_epochs": raw,
                "trainable_blocks": 0,
            },
            {"warmup_epochs"} if explicit else frozenset(),
        )
    if family == "segment":
        return resolve_semantic_lr_controls(
            {"lr_schedule": schedule, "warmup_epochs": raw},
            explicit_options=(
                frozenset({"warmup_epochs"}) if explicit else frozenset()
            ),
        )[1]
    return resolve_detection_lr_controls(
        {"lr_schedule": schedule, "warmup_epochs": raw},
        explicit_options=(
            frozenset({"warmup_epochs"}) if explicit else frozenset()
        ),
    )[1]


def _fresh_schedule(family, schedule, raw, explicit):
    if family == "pretrain":
        return resolve_pretrain_lr_controls(
            None,
            requested=schedule,
            requested_explicit=True,
            warmup_epochs=raw,
            warmup_explicit=explicit,
        )[0]
    if family == "finetune":
        return resolve_finetune_lr_controls(
            schedule=schedule,
            warmup_epochs=raw,
            schedule_explicit=True,
            warmup_explicit=explicit,
            saved_state=None,
            resuming=False,
        )[0]
    if family == "classify":
        validate_training_controls(
            {
                "lr_schedule": schedule,
                "warmup_epochs": raw,
                "trainable_blocks": 0,
            },
            {"warmup_epochs"} if explicit else frozenset(),
        )
        return schedule
    if family == "segment":
        return resolve_semantic_lr_controls(
            {"lr_schedule": schedule, "warmup_epochs": raw},
            explicit_options=(
                frozenset({"warmup_epochs"}) if explicit else frozenset()
            ),
        )[0]
    return resolve_detection_lr_controls(
        {"lr_schedule": schedule, "warmup_epochs": raw},
        explicit_options=(
            frozenset({"warmup_epochs"}) if explicit else frozenset()
        ),
    )[0]


def test_resolve_new_run_warmup_is_conditional_and_validated():
    assert resolve_new_run_warmup("warmup-cosine", None, explicit=False) == 3.0
    assert resolve_new_run_warmup("warmup-cosine", 0.0, explicit=False) == 3.0
    assert resolve_new_run_warmup("warmup-cosine", 0.0, explicit=True) == 0.0
    assert resolve_new_run_warmup("warmup-cosine", 0.5, explicit=True) == 0.5
    assert resolve_new_run_warmup("constant", 3.0, explicit=False) == 0.0
    assert resolve_new_run_warmup("constant", 0.0, explicit=True) == 0.0
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_new_run_warmup("constant", 0.5, explicit=True)
    for invalid in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="warmup-epochs|finite"):
            validate_warmup_epochs(invalid)
        for schedule in LR_SCHEDULES:
            with pytest.raises(ValueError, match="warmup-epochs|finite"):
                resolve_new_run_warmup(schedule, invalid, explicit=True)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("raw", (0.0, 3.0))
def test_omitted_warmup_resolves_three_for_warmup_cosine(family, raw):
    assert _fresh_warmup(family, "warmup-cosine", raw, False) == 3.0


@pytest.mark.parametrize("family", FAMILIES)
def test_omitted_warmup_resolves_zero_for_constant(family):
    assert _fresh_warmup(family, "constant", 3.0, False) == 0.0


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("value", (0.0, 0.5, 3.0))
def test_explicit_warmup_values_are_retained(family, value):
    assert _fresh_warmup(family, "warmup-cosine", value, True) == value


@pytest.mark.parametrize("family", FAMILIES)
def test_explicit_zero_keeps_zero_for_constant(family):
    assert _fresh_warmup(family, "constant", 0.0, True) == 0.0


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("invalid", (-0.25, float("nan"), float("inf")))
def test_invalid_warmup_rejected_in_every_family(family, invalid):
    with pytest.raises(ValueError, match="warmup-epochs|finite"):
        _fresh_warmup(family, "warmup-cosine", invalid, True)


@pytest.mark.parametrize("family", FAMILIES)
def test_explicit_nonzero_warmup_with_constant_rejected(family):
    with pytest.raises(ValueError, match="warmup"):
        _fresh_warmup(family, "constant", 0.5, True)


@pytest.mark.parametrize("family", ("pretrain", "finetune", "classify", "segment", "detect"))
def test_short_horizon_uses_resolved_warmup_without_failure(family):
    warmup = _fresh_warmup(family, "warmup-cosine", 0.0, False)
    assert warmup == 3.0
    if family == "pretrain":
        args = type("Args", (), {})()
        args.max_epochs = 1
        args.lr = 1e-3
        args.warmup_epochs = 0.0
        args.warmup_epochs_explicit = False
        args.lr_schedule = "warmup-cosine"
        args.lr_schedule_explicit = True
        args.teacher_momentum = 0.995
        args.teacher_momentum_end = 0.999
        args.teacher_temp_start = 0.08
        args.teacher_temp_end = 0.11
        args.teacher_temp_warmup_ratio = 0.7
        args.student_temp = 0.1
        lr, _, _, _, metadata = _build_pretrain_schedules(
            args, None, steps_per_epoch=1, global_step=0, completed_epochs=0
        )
        assert len(lr) == 1 and metadata["warmup_steps"] == 1
    elif family == "finetune":
        state = build_group_lr_state(
            [{"name": "group_0", "parameter_names": ["w"], "base_lr": 1e-3}],
            schedule="warmup-cosine",
            updates_per_epoch=1,
            max_epochs=1,
            warmup_epochs=warmup,
        )
        assert state["completed_updates"] == 0
    else:
        ledger = build_lr_ledger(
            schedule="warmup-cosine",
            base_lr=1e-3,
            updates_per_epoch=1,
            max_epochs=1,
            warmup_epochs=warmup,
        )
        assert np.isfinite(lr_at(ledger, 0))


def _pretrain_saved(warmup):
    return {
        "version": 1,
        "lr_schedule": "warmup-cosine",
        "original_max_epochs": 2,
        "total_steps": 8,
        "steps_per_epoch": 4,
        "warmup_steps": int(warmup * 4),
        "last_lr": 0.001,
        "final_lr": 0.00001,
    }


@pytest.mark.parametrize("warmup", (0.0, 0.5, 3.0))
def test_pretrain_saved_warmup_wins_over_new_default_and_conflicts(warmup):
    saved = _pretrain_saved(warmup)
    schedule, effective = resolve_pretrain_lr_controls(
        saved,
        requested="warmup-cosine",
        requested_explicit=False,
        warmup_epochs=3.0,
        warmup_explicit=False,
    )
    assert (schedule, effective) == ("warmup-cosine", warmup)
    if warmup not in (0.0,):
        with pytest.raises(ValueError, match="warmup"):
            resolve_pretrain_lr_controls(
                saved,
                requested="warmup-cosine",
                requested_explicit=False,
                warmup_epochs=0.25,
                warmup_explicit=True,
            )
    legacy = dict(saved)
    legacy.pop("version")
    legacy.pop("lr_schedule")
    schedule, effective = resolve_pretrain_lr_controls(
        legacy,
        requested="warmup-cosine",
        requested_explicit=False,
        warmup_epochs=3.0,
        warmup_explicit=False,
    )
    assert (schedule, effective) == ("warmup-cosine", warmup)


@pytest.mark.parametrize("warmup", (0.0, 0.5, 3.0))
def test_pretrain_saved_sequence_is_unchanged(warmup):
    saved = _pretrain_saved(warmup)
    args = type("Args", (), {})()
    args.max_epochs = 2
    args.lr = 0.001
    args.warmup_epochs = 3.0
    args.warmup_epochs_explicit = False
    args.lr_schedule = "warmup-cosine"
    args.lr_schedule_explicit = False
    args.teacher_momentum = 0.995
    args.teacher_momentum_end = 0.999
    args.teacher_temp_start = 0.08
    args.teacher_temp_end = 0.11
    args.teacher_temp_warmup_ratio = 0.7
    args.student_temp = 0.1
    lr, *_ = _build_pretrain_schedules(
        args, saved, steps_per_epoch=4, global_step=0, completed_epochs=0
    )
    expected = cosine_schedule(
        0.001,
        0.00001,
        2,
        4,
        warmup_epochs=warmup,
        start_warmup_value=0.0001,
    )
    np.testing.assert_array_equal(lr, expected)


def _finetune_saved(warmup):
    return build_group_lr_state(
        [
            {"name": "group_0", "parameter_names": ["w"], "base_lr": 1e-3},
            {"name": "group_1", "parameter_names": ["b"], "base_lr": 1e-4},
        ],
        schedule="warmup-cosine",
        updates_per_epoch=2,
        max_epochs=2,
        warmup_epochs=warmup,
    )


@pytest.mark.parametrize("warmup", (0.0, 0.5, 3.0))
def test_finetune_saved_warmup_and_sequence_are_unchanged(warmup):
    state = _finetune_saved(warmup)
    before = {
        (name, update): lr_at(group["ledger"], update)
        for name, group in enumerate(state["groups"])
        for update in range(4)
    }
    schedule, effective = resolve_finetune_lr_controls(
        schedule="constant",
        warmup_epochs=0.0,
        schedule_explicit=False,
        warmup_explicit=False,
        saved_state=state,
        resuming=True,
    )
    assert (schedule, effective) == ("warmup-cosine", warmup)
    for name, group in enumerate(state["groups"]):
        for update in range(4):
            assert lr_at(group["ledger"], update) == before[name, update]
        assert state["groups"][name]["ledger"]["segments"][0]["warmup_epochs"] == warmup
    assert resolve_finetune_lr_controls(
        schedule="warmup-cosine",
        warmup_epochs=warmup,
        schedule_explicit=True,
        warmup_explicit=True,
        saved_state=state,
        resuming=True,
    ) == ("warmup-cosine", warmup)
    with pytest.raises(ValueError, match="warmup"):
        resolve_finetune_lr_controls(
            schedule="warmup-cosine",
            warmup_epochs=warmup + 0.5,
            schedule_explicit=True,
            warmup_explicit=True,
            saved_state=state,
            resuming=True,
        )


def test_finetune_legacy_resume_keeps_historical_constant_policy():
    schedule, effective = resolve_finetune_lr_controls(
        schedule="warmup-cosine",
        warmup_epochs=3.0,
        schedule_explicit=False,
        warmup_explicit=False,
        saved_state=None,
        resuming=True,
    )
    assert (schedule, effective) == ("constant", 0.0)


@pytest.mark.parametrize("warmup", (0.0, 0.5, 3.0))
def test_segment_saved_warmup_and_ledger_are_unchanged(warmup):
    saved = {"lr_schedule": "warmup-cosine", "warmup_epochs": warmup}
    schedule, effective = resolve_semantic_lr_controls(
        {"lr_schedule": "constant", "warmup_epochs": 0.0},
        saved_settings=saved,
        explicit_options=frozenset(),
    )
    assert (schedule, effective) == ("warmup-cosine", warmup)
    ledger = build_lr_ledger(
        schedule="warmup-cosine",
        base_lr=0.1,
        updates_per_epoch=2,
        max_epochs=2,
        warmup_epochs=effective,
    )
    expected = cosine_schedule(
        0.1, 0.001, 2, 2, warmup_epochs=warmup, start_warmup_value=0.01
    )
    replayed = [lr_at(ledger, update) for update in range(4)]
    assert replayed == pytest.approx(expected.astype(np.float64).tolist())
    with pytest.raises(ValueError, match="warmup"):
        resolve_semantic_lr_controls(
            {"lr_schedule": "warmup-cosine", "warmup_epochs": warmup + 0.5},
            saved_settings=saved,
            explicit_options=frozenset({"warmup_epochs"}),
        )


@pytest.mark.parametrize("warmup", (0.0, 0.5, 3.0))
def test_detect_saved_warmup_and_policy_are_unchanged(warmup):
    saved = {"lr_schedule": "cosine", "warmup_epochs": warmup}
    schedule, effective = resolve_detection_lr_controls(
        {"lr_schedule": "constant", "warmup_epochs": 0.0},
        saved_settings=saved,
        explicit_options=frozenset(),
    )
    assert (schedule, effective) == ("cosine", warmup)
    ledger = build_lr_ledger(
        schedule="warmup-cosine",
        base_lr=0.1,
        updates_per_epoch=2,
        max_epochs=2,
        warmup_epochs=effective,
    )
    assert lr_at(ledger, 3) == pytest.approx(
        cosine_schedule(
            0.1, 0.001, 2, 2, warmup_epochs=warmup, start_warmup_value=0.01
        )[-1],
        rel=1e-6,
    )
    with pytest.raises(ValueError, match="warmup"):
        resolve_detection_lr_controls(
            {"lr_schedule": "cosine", "warmup_epochs": warmup + 0.5},
            saved_settings=saved,
            explicit_options=frozenset({"warmup_epochs"}),
        )


def test_detect_and_segment_missing_legacy_schedule_defaults_to_historical_constant():
    schedule, warmup = resolve_semantic_lr_controls(
        {"lr_schedule": "constant", "warmup_epochs": 0.0},
        saved_settings={},
        explicit_options=frozenset(),
    )
    assert (schedule, warmup) == ("constant", 0.0)
    schedule, warmup = resolve_detection_lr_controls(
        {"lr_schedule": "constant", "warmup_epochs": 0.0},
        saved_settings={},
        explicit_options=frozenset(),
    )
    assert (schedule, warmup) == ("constant", 0.0)


def test_classify_resume_validation_does_not_apply_new_run_default():
    values = {
        "lr_schedule": "constant",
        "warmup_epochs": 0.0,
        "trainable_blocks": 0,
        "resume": "/tmp/snapshot.pth",
    }
    assert validate_training_controls(values, frozenset()) is None
    values["warmup_epochs"] = 0.5
    assert validate_training_controls(values, frozenset({"warmup_epochs"})) is None
    values["warmup_epochs"] = float("nan")
    with pytest.raises(ValueError, match="warmup"):
        validate_training_controls(values, frozenset({"warmup_epochs"}))


def test_inactive_warmup_preflight_leaves_output_unchanged(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    marker = out / "keep.txt"
    marker.write_text("keep")
    with pytest.raises(Exception):
        prepare_classify(
            "train",
            {"lr_schedule": "constant", "warmup_epochs": 0.5, "out_dir": out},
            explicit=frozenset({"warmup_epochs"}),
        )
    with pytest.raises(Exception):
        validate_segment_request(
            "train",
            {"lr_schedule": "constant", "warmup_epochs": 0.5, "out_dir": out},
            explicit_options=frozenset({"warmup_epochs"}),
        )
    with pytest.raises(Exception):
        validate_detect_request(
            "train",
            {"lr_schedule": "constant", "warmup_epochs": 0.5, "out_dir": out},
            explicit_options=frozenset({"warmup_epochs"}),
        )
    assert marker.read_text() == "keep"
    assert sorted(path.name for path in out.iterdir()) == ["keep.txt"]


@pytest.mark.parametrize("warmup", (0.0, 0.5, 3.0))
def test_classify_resume_keeps_saved_warmup_and_lr_state(tmp_path, warmup):
    from tests.downstream.test_classify_training_controls import (
        _checkpoint,
        _dataset,
        _snapshot,
        _train,
        _values,
    )

    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    fresh = _values(
        tmp_path,
        ckpt,
        train_csv,
        val_csv,
        images,
        max_epochs=1,
        lr_schedule="warmup-cosine",
        warmup_epochs=warmup,
        trainable_blocks=1,
    )
    _train(
        tmp_path,
        fresh,
        explicit=frozenset({"lr_schedule", "warmup_epochs"}),
    )
    out_dir = tmp_path / "run"
    saved = _snapshot(out_dir)
    saved_state = saved["fit"]["lr_schedule_state"]
    assert saved["settings"]["warmup_epochs"] == warmup
    resumed = _values(
        tmp_path,
        ckpt,
        train_csv,
        val_csv,
        images,
        max_epochs=2,
        resume=str(out_dir / "head_latest.pth"),
    )
    prepared = prepare_classify(
        "train", resumed, explicit=frozenset({"max_epochs"})
    )
    inherited = prepared["_resume"]["settings"]
    assert inherited["lr_schedule"] == "warmup-cosine"
    assert inherited["warmup_epochs"] == warmup
    assert prepared["_resume"]["fit"]["lr_schedule_state"] == saved_state
    from otuformer.downstream.classify.operations import execute

    execute("train", "downstream classify train", resumed, out_dir, prepared)
    after = _snapshot(out_dir)["fit"]["lr_schedule_state"]
    for old_group, new_group in zip(saved_state["groups"], after["groups"]):
        assert new_group["ledger"]["segments"][0] == old_group["ledger"]["segments"][0]
        assert (
            new_group["ledger"]["segments"][0]["warmup_epochs"]
            == old_group["ledger"]["segments"][0]["warmup_epochs"]
        )
    assert after["groups"][0]["base_lr"] / after["groups"][1]["base_lr"] == pytest.approx(
        saved_state["groups"][0]["base_lr"] / saved_state["groups"][1]["base_lr"]
    )


def _proposal_inputs(command):
    if command == "pretrain":
        return {
            "out_dir": "out",
            "input_images_dir": "images",
            "model_name": "vit_tiny_patch16_224",
            "ssl_method": "relational",
        }
    if command == "finetune":
        return {
            "out_dir": "out",
            "train_data": "train.csv",
            "input_images_dir": "images",
        }
    base = {
        "out_dir": "out",
        "train_data": "train.csv",
        "val_data": "val.csv",
    }
    if command == "downstream classify train":
        base.update(
            {"checkpoint": "ssl.pth", "input_images_dir": "images"}
        )
    else:
        base.update(
            {
                "checkpoint": "ssl.pth",
                "input_images_dir": "images",
                "coco_instances": "annotations.json",
            }
        )
    return base


@pytest.mark.parametrize(
    "command",
    (
        "pretrain",
        "finetune",
        "downstream classify train",
        "downstream segment semantic train",
        "downstream detect train",
    ),
)
@pytest.mark.parametrize(
    "schedule,explicit,raw,expected",
    (
        ("warmup-cosine", False, None, 3.0),
        ("constant", False, None, 0.0),
        ("warmup-cosine", True, 0.0, 0.0),
        ("warmup-cosine", True, 0.5, 0.5),
    ),
)
def test_proposed_schema_stores_effective_warmup(
    command, schedule, explicit, raw, expected
):
    values = {
        **_proposal_inputs(command),
        "lr_schedule": schedule,
    }
    if explicit:
        values["warmup_epochs"] = raw
    result = validate_parameters(command, values)
    assert result["values"]["warmup_epochs"] == expected
    if explicit:
        assert result["provenance"]["warmup_epochs"] == "explicit"


@pytest.mark.parametrize(
    "command",
    (
        "pretrain",
        "finetune",
        "downstream classify train",
        "downstream segment semantic train",
        "downstream detect train",
    ),
)
def test_proposed_resume_marks_warmup_inherited(command):
    values = {
        **_proposal_inputs(command),
        "resume": "latest.pth",
    }
    result = validate_parameters(command, values)
    assert result["provenance"]["warmup_epochs"] == "omitted-inherited"
    assert result["provenance"]["lr_schedule"] == "omitted-inherited"
