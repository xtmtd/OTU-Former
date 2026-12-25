"""Shared scalar LR ledger and the ordered parameter-group envelope."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from otuformer.training import lr_ledger
from otuformer.training.lr_ledger import (
    CONSTANT_KERNEL,
    COSINE_KERNEL,
    LR_SCHEDULES,
    _LEDGER_FIELDS,
    _positive_int,
    _segment_schedule,
    _validate_ledger,
    apply_group_lr,
    build_group_lr_state,
    build_lr_ledger,
    extend_group_lr_state,
    extend_lr_ledger,
    lr_at,
    validate_group_lr_state,
)
from otuformer.training.step_schedule import cosine_schedule

SCALAR_SYMBOLS = (
    "LR_SCHEDULES",
    "COSINE_KERNEL",
    "CONSTANT_KERNEL",
    "_LEDGER_FIELDS",
    "_positive_int",
    "_segment_schedule",
    "_validate_ledger",
    "build_lr_ledger",
    "lr_at",
    "extend_lr_ledger",
)


def _replay(ledger, horizon):
    return np.asarray([lr_at(ledger, update) for update in range(horizon)])


def test_scalar_ledger_matches_existing_kernel():
    base, target = 0.1, 0.001

    no_warmup = build_lr_ledger(
        schedule="warmup-cosine",
        base_lr=base,
        updates_per_epoch=4,
        max_epochs=1,
    )
    np.testing.assert_array_equal(
        _replay(no_warmup, 4).astype(np.float32),
        cosine_schedule(
            base, target, 1, 4, warmup_epochs=0.0, start_warmup_value=0.01
        ),
    )

    one_warmup = build_lr_ledger(
        schedule="warmup-cosine",
        base_lr=base,
        updates_per_epoch=4,
        max_epochs=1,
        warmup_epochs=0.25,
    )
    np.testing.assert_array_equal(
        _replay(one_warmup, 4).astype(np.float32),
        cosine_schedule(
            base, target, 1, 4, warmup_epochs=0.25, start_warmup_value=0.01
        ),
    )
    assert lr_at(one_warmup, 0) == pytest.approx(0.01)

    full_warmup = build_lr_ledger(
        schedule="warmup-cosine",
        base_lr=base,
        updates_per_epoch=4,
        max_epochs=1,
        warmup_epochs=1.0,
    )
    np.testing.assert_array_equal(
        _replay(full_warmup, 4).astype(np.float32),
        cosine_schedule(
            base, target, 1, 4, warmup_epochs=1.0, start_warmup_value=0.01
        ),
    )
    assert lr_at(full_warmup, 3) == pytest.approx(base, rel=1e-6)

    fractional = build_lr_ledger(
        schedule="warmup-cosine",
        base_lr=base,
        updates_per_epoch=4,
        max_epochs=2,
        warmup_epochs=0.5,
    )
    np.testing.assert_array_equal(
        _replay(fractional, 8).astype(np.float32),
        cosine_schedule(
            base, target, 2, 4, warmup_epochs=0.5, start_warmup_value=0.01
        ),
    )
    assert fractional["segments"][0]["warmup_updates"] == 2

    one_update = build_lr_ledger(
        schedule="warmup-cosine",
        base_lr=base,
        updates_per_epoch=1,
        max_epochs=1,
        warmup_epochs=0.0,
    )
    assert one_update["next_update"] == 1
    assert lr_at(one_update, 0) == pytest.approx(base, rel=1e-6)

    constant = build_lr_ledger(
        schedule="constant", base_lr=base, updates_per_epoch=2, max_epochs=2
    )
    np.testing.assert_array_equal(
        _replay(constant, 4).astype(np.float32), np.full(4, base, dtype=np.float32)
    )
    assert constant["final_lr"] == base
    assert constant["segments"][0]["kernel"] == CONSTANT_KERNEL
    assert "warmup_updates" not in constant["segments"][0]

    extended = extend_lr_ledger(fractional, max_epochs=4)
    assert extended["segments"][0] == fractional["segments"][0]
    last = lr_at(fractional, 7)
    tail = cosine_schedule(
        last, target, 1, 8, warmup_epochs=0.0, start_warmup_value=last
    )
    np.testing.assert_array_equal(
        np.asarray([lr_at(extended, 8 + index) for index in range(8)], dtype=np.float32),
        tail,
    )
    assert extended["segments"][1]["kernel"] == COSINE_KERNEL


def _groups():
    return [
        {
            "name": "head",
            "parameter_names": ["head.weight", "head.bias"],
            "base_lr": 0.001,
        },
        {
            "name": "backbone",
            "parameter_names": ["backbone.blocks.11.attn.qkv.weight"],
            "base_lr": 0.0001,
        },
    ]


def _state(**overrides):
    values = {
        "groups": _groups(),
        "schedule": "warmup-cosine",
        "updates_per_epoch": 4,
        "max_epochs": 2,
        "warmup_epochs": 0.5,
    }
    values.update(overrides)
    return build_group_lr_state(**values)


def _optimizer(state):
    tensors = [
        [
            torch.nn.Parameter(torch.zeros(2)) for _ in group["parameter_names"]
        ]
        for group in state["groups"]
    ]
    return torch.optim.SGD(
        [{"params": params} for params in tensors], lr=0.5
    )


def test_group_cursor_and_layout_are_strict():
    state = _state()
    assert state["version"] == 1
    assert state["completed_updates"] == 0
    assert [group["name"] for group in state["groups"]] == ["head", "backbone"]
    for group in state["groups"]:
        assert group["ledger"]["next_update"] == 8

    optimizer = _optimizer(state)
    apply_group_lr(state, optimizer)
    for index, group in enumerate(state["groups"]):
        assert optimizer.param_groups[index]["lr"] == pytest.approx(
            lr_at(group["ledger"], 0)
        )
    assert (
        optimizer.param_groups[1]["lr"] / optimizer.param_groups[0]["lr"]
        == pytest.approx(0.1, rel=1e-6)
    )
    assert state["completed_updates"] == 0

    reloaded = json.loads(json.dumps(state))
    for index, group in enumerate(reloaded["groups"]):
        assert lr_at(group["ledger"], 3) == lr_at(state["groups"][index]["ledger"], 3)

    # Exclusive end: the cursor may reach next_update, but no update is scheduled.
    finished = json.loads(json.dumps(state))
    finished["completed_updates"] = 8
    validate_group_lr_state(finished, _groups())
    with pytest.raises(ValueError, match="horizon"):
        apply_group_lr(finished, _optimizer(finished))

    with pytest.raises(ValueError, match="order"):
        validate_group_lr_state(state, list(reversed(_groups())))
    with pytest.raises(ValueError, match="order"):
        validate_group_lr_state(state, _groups()[:1])
    with pytest.raises(ValueError, match="duplicate"):
        build_group_lr_state(
            groups=[_groups()[0], dict(_groups()[1], name="head")],
            schedule="constant",
            updates_per_epoch=1,
            max_epochs=1,
        )
    with pytest.raises(ValueError, match="finite"):
        build_group_lr_state(
            groups=[dict(_groups()[0], base_lr=float("nan"))],
            schedule="constant",
            updates_per_epoch=1,
            max_epochs=1,
        )
    with pytest.raises(ValueError, match="positive integer"):
        build_group_lr_state(
            groups=_groups(),
            schedule="constant",
            updates_per_epoch=True,
            max_epochs=1,
        )
    with pytest.raises(ValueError, match="positive integer"):
        build_lr_ledger(
            schedule="constant", base_lr=0.1, updates_per_epoch=True, max_epochs=1
        )

    extra = json.loads(json.dumps(state))
    extra["planned_epochs"] = 2
    with pytest.raises(ValueError, match="exactly"):
        validate_group_lr_state(extra, _groups())

    version = json.loads(json.dumps(state))
    version["version"] = 2
    with pytest.raises(ValueError, match="version"):
        validate_group_lr_state(version, _groups())

    cursor = json.loads(json.dumps(state))
    cursor["completed_updates"] = True
    with pytest.raises(ValueError, match="completed_updates"):
        validate_group_lr_state(cursor, _groups())

    beyond = json.loads(json.dumps(state))
    beyond["completed_updates"] = 9
    with pytest.raises(ValueError, match="beyond"):
        validate_group_lr_state(beyond, _groups())

    # Gaps, overlaps and unknown segment keys never pass as one schedule.
    gap = json.loads(json.dumps(state))
    gap["groups"][0]["ledger"] = extend_lr_ledger(gap["groups"][0]["ledger"], max_epochs=3)
    with pytest.raises(ValueError, match="horizons"):
        validate_group_lr_state(gap, _groups())

    overlap = json.loads(json.dumps(state))
    overlap["groups"][0]["ledger"]["segments"][0]["length"] = 9
    with pytest.raises(ValueError, match="next_update"):
        validate_group_lr_state(overlap, _groups())

    unknown = json.loads(json.dumps(state))
    unknown["groups"][0]["ledger"]["segments"][0]["min_lr"] = 1e-6
    with pytest.raises(ValueError, match="ledger"):
        validate_group_lr_state(unknown, _groups())

    mismatched = json.loads(json.dumps(state))
    mismatched["groups"][1]["ledger"] = build_lr_ledger(
        schedule="warmup-cosine",
        base_lr=0.002,
        updates_per_epoch=4,
        max_epochs=2,
        warmup_epochs=0.5,
    )
    with pytest.raises(ValueError, match="base_lr"):
        validate_group_lr_state(mismatched, _groups())

    layout = json.loads(json.dumps(state))
    bad_optimizer = torch.optim.SGD([{"params": [torch.nn.Parameter(torch.zeros(1))]}], lr=0.1)
    with pytest.raises(ValueError, match="optimizer"):
        apply_group_lr(layout, bad_optimizer)

    # A recovered optimizer must already carry the last applied LR.
    applied = json.loads(json.dumps(state))
    applied["completed_updates"] = 2
    drifted = _optimizer(applied)
    with pytest.raises(ValueError, match="applied"):
        apply_group_lr(applied, drifted)
    for index, group in enumerate(applied["groups"]):
        drifted.param_groups[index]["lr"] = lr_at(group["ledger"], 1)
    apply_group_lr(applied, drifted)
    for index, group in enumerate(applied["groups"]):
        assert drifted.param_groups[index]["lr"] == pytest.approx(
            lr_at(group["ledger"], 2)
        )


def test_constant_zero_group_lr_is_valid_but_mixed_and_cosine_zero_reject():
    groups = [
        {
            "name": "head",
            "parameter_names": ["head.weight"],
            "base_lr": 0.0,
        },
        {
            "name": "backbone",
            "parameter_names": ["backbone.weight"],
            "base_lr": 0.0,
        },
    ]
    state = build_group_lr_state(
        groups=groups,
        schedule="constant",
        updates_per_epoch=2,
        max_epochs=2,
    )
    validate_group_lr_state(json.loads(json.dumps(state)), groups)
    optimizer = _optimizer(state)
    apply_group_lr(state, optimizer)
    assert [group["lr"] for group in optimizer.param_groups] == [0.0, 0.0]
    for group in state["groups"]:
        assert [lr_at(group["ledger"], update) for update in range(4)] == [
            0.0,
            0.0,
            0.0,
            0.0,
        ]

    mixed = [groups[0], {**groups[1], "base_lr": 0.001}]
    with pytest.raises(ValueError, match="zero"):
        build_group_lr_state(
            groups=mixed,
            schedule="constant",
            updates_per_epoch=2,
            max_epochs=2,
        )
    with pytest.raises(ValueError, match="positive"):
        build_group_lr_state(
            groups=groups,
            schedule="warmup-cosine",
            updates_per_epoch=2,
            max_epochs=2,
        )


def test_extension_preserves_old_prefix():
    state = _state()
    state["completed_updates"] = 6
    extended = extend_group_lr_state(state, max_epochs=4)
    assert extended["completed_updates"] == 6
    for index, group in enumerate(state["groups"]):
        old_ledger = group["ledger"]
        new_ledger = extended["groups"][index]["ledger"]
        assert new_ledger["segments"][0] == old_ledger["segments"][0]
        assert new_ledger["next_update"] == 16
        for update in range(old_ledger["next_update"]):
            assert lr_at(new_ledger, update) == lr_at(old_ledger, update)
        assert new_ledger["segments"][1]["warmup_epochs"] == 0.0
        assert new_ledger["segments"][1]["start_lr"] == pytest.approx(
            lr_at(old_ledger, old_ledger["next_update"] - 1)
        )
    assert extended["groups"][1]["ledger"]["segments"][1]["start_lr"] == pytest.approx(
        0.1 * extended["groups"][0]["ledger"]["segments"][1]["start_lr"], rel=1e-6
    )
    with pytest.raises(ValueError, match="not"):
        extend_group_lr_state(extended, max_epochs=4)


def test_scalar_dependency_closure_has_no_reverse_import():
    from otuformer.downstream.segment import snapshots as segment_snapshots

    for name in SCALAR_SYMBOLS:
        assert getattr(segment_snapshots, name) is getattr(lr_ledger, name), name
    assert segment_snapshots.__all__ == [
        "LR_SCHEDULES",
        "SNAPSHOT_FORMAT",
        "build_lr_ledger",
        "extend_lr_ledger",
        "lr_at",
    ]
    assert LR_SCHEDULES == ("constant", "warmup-cosine")
    assert COSINE_KERNEL == "stepwise-cosine-v1"
    assert CONSTANT_KERNEL == "constant-v1"
    assert _LEDGER_FIELDS == {
        "schedule",
        "kernel_version",
        "updates_per_epoch",
        "max_epochs",
        "final_lr",
        "segments",
        "next_update",
    }

    module = ast.parse(Path(lr_ledger.__file__).read_text())
    imported = set()
    for node in ast.walk(module):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    forbidden = ("downstream", "cli")
    for name in imported:
        parts = name.split(".")
        assert not {"downstream", "cli"} & set(parts), (name, forbidden)


def test_corrupted_scalar_ledgers_fail_closed():
    ledger = build_lr_ledger(
        schedule="warmup-cosine",
        base_lr=0.001,
        updates_per_epoch=2,
        max_epochs=1,
        warmup_epochs=0.5,
    )

    def rejected(mutate, match):
        broken = json.loads(json.dumps(ledger))
        mutate(broken)
        with pytest.raises(ValueError, match=match):
            lr_at(broken, 0)

    rejected(lambda b: b["segments"][0].__setitem__("target_lr", float("nan")), "target_lr")
    rejected(lambda b: b.__setitem__("final_lr", float("nan")), "final_lr")
    rejected(lambda b: b["segments"][0].__setitem__("start_lr", -1.0), "start_lr")
    rejected(
        lambda b: b["segments"][0].__setitem__("start_warmup_value", float("inf")),
        "start_warmup_value",
    )
    rejected(lambda b: b["segments"][0].__setitem__("warmup_updates", 0.5), "warmup_updates")
    rejected(lambda b: b["segments"][0].__setitem__("warmup_updates", True), "warmup_updates")
    rejected(lambda b: b["segments"][0].__setitem__("warmup_updates", 99), "warmup_updates")
    rejected(lambda b: b.__setitem__("kernel_version", "mystery-v9"), "kernel_version")
    rejected(lambda b: b.__setitem__("schedule", "constant"), "kernel_version")
    rejected(lambda b: b["segments"][0].__setitem__("kernel", "mystery"), "kernel")
    rejected(lambda b: b["segments"][0].__setitem__("updates_per_epoch", 3), "updates_per_epoch")
    rejected(lambda b: b.__setitem__("max_epochs", 0), "max_epochs")
    rejected(lambda b: b.__setitem__("max_epochs", 3), "epoch plan")
    rejected(lambda b: b.__setitem__("next_update", 6), "next_update")
    rejected(lambda b: b["segments"][0].__setitem__("start_lr", 0.0), "start_lr")

    constant = build_lr_ledger(
        schedule="constant", base_lr=0.01, updates_per_epoch=2, max_epochs=1
    )
    tampered = json.loads(json.dumps(constant))
    tampered["segments"][0]["target_lr"] = 0.5
    with pytest.raises(ValueError, match="constant"):
        lr_at(tampered, 0)


def test_ledger_integer_indices_and_shared_trajectory_are_strict():
    ledger = build_lr_ledger(
        schedule="warmup-cosine",
        base_lr=0.001,
        updates_per_epoch=4,
        max_epochs=1,
        warmup_epochs=0.5,
    )
    for name, value in (("first_update", 0.9), ("next_update", 4.9), ("first_update", True)):
        broken = json.loads(json.dumps(ledger))
        key = name
        if key == "first_update":
            broken["segments"][0][key] = value
        else:
            broken[key] = value
        with pytest.raises(ValueError, match="integer"):
            lr_at(broken, 0)

    def groups(warmup_updates, final_factor=0.01, warmup_epochs=0.5):
        built = []
        for name, base in (("head", 0.001), ("backbone", 0.0001)):
            state = build_lr_ledger(
                schedule="warmup-cosine",
                base_lr=base,
                updates_per_epoch=4,
                max_epochs=2,
                warmup_epochs=warmup_epochs,
            )
            state["segments"][0]["warmup_updates"] = warmup_updates
            state["segments"][0]["target_lr"] = base * final_factor
            state["final_lr"] = base * final_factor
            built.append(
                {
                    "name": name,
                    "parameter_names": ["p"] if name == "head" else ["q"],
                    "base_lr": base,
                    "ledger": state,
                }
            )
        return {
            "version": 1,
            "completed_updates": 0,
            "groups": built,
        }

    shared = groups(2)
    validate_group_lr_state(
        shared,
        [{key: group[key] for key in ("name", "parameter_names", "base_lr")} for group in shared["groups"]],
    )
    asymmetric_warmup = groups(2)
    asymmetric_warmup["groups"][1]["ledger"]["segments"][0]["warmup_updates"] = 4
    descriptors = [
        {key: group[key] for key in ("name", "parameter_names", "base_lr")}
        for group in asymmetric_warmup["groups"]
    ]
    with pytest.raises(ValueError, match="disagrees on warmup_updates"):
        validate_group_lr_state(asymmetric_warmup, descriptors)
    # A group with a different final multiplier is not the same schedule.
    asymmetric_final = groups(2)
    asymmetric_final["groups"][1]["ledger"]["final_lr"] = 0.0001 * 0.5
    asymmetric_final["groups"][1]["ledger"]["segments"][0]["target_lr"] = 0.0001 * 0.5
    descriptors = [
        {key: group[key] for key in ("name", "parameter_names", "base_lr")}
        for group in asymmetric_final["groups"]
    ]
    with pytest.raises(ValueError, match="shared target_lr ratio|final-LR multiplier"):
        validate_group_lr_state(asymmetric_final, descriptors)
