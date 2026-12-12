"""Segment LR ledger: absolute replay, extension prefixes and rejections."""

from __future__ import annotations

import numpy as np
import pytest

from otuformer.downstream.segment.snapshots import (
    build_lr_ledger,
    extend_lr_ledger,
    lr_at,
)
from otuformer.training.step_schedule import cosine_schedule


def _ledger(**overrides):
    values = {
        "schedule": "warmup-cosine",
        "base_lr": 0.1,
        "updates_per_epoch": 4,
        "max_epochs": 3,
        "warmup_epochs": 1.0,
    }
    values.update(overrides)
    return build_lr_ledger(**values)


def test_same_plan_replays_the_kernel_exactly():
    ledger = _ledger()
    horizon = 12
    assert ledger["next_update"] == horizon
    expected = cosine_schedule(
        0.1, 0.001, 3, 4, warmup_epochs=1.0, start_warmup_value=0.01
    )
    replayed = [lr_at(ledger, update) for update in range(horizon)]
    np.testing.assert_allclose(replayed, expected.astype(np.float64), rtol=0, atol=0)
    assert replayed[0] == pytest.approx(0.01)
    assert replayed[4] == pytest.approx(0.1, rel=1e-6)
    with pytest.raises(ValueError, match="outside the scheduled range"):
        lr_at(ledger, horizon)


def test_extension_finishes_the_original_segment_unchanged():
    ledger = _ledger()
    extended = extend_lr_ledger(ledger, max_epochs=5)
    assert extended["segments"][0] == ledger["segments"][0]
    assert extended["next_update"] == 20
    for update in range(12):
        assert lr_at(extended, update) == lr_at(ledger, update)

    # No new warmup: the new segment starts at the previous scheduled LR.
    assert lr_at(extended, 12) == pytest.approx(lr_at(ledger, 11), rel=1e-6)
    tail = cosine_schedule(
        lr_at(ledger, 11), 0.001, 1, 8, warmup_epochs=0.0,
        start_warmup_value=lr_at(ledger, 11),
    )
    assert lr_at(extended, 19) == pytest.approx(float(tail[-1]), rel=1e-6)


def test_mid_extension_resume_continues_the_original_segment_not_a_restart():
    ledger = _ledger()
    extended = extend_lr_ledger(ledger, max_epochs=5)
    # Mid-extension resume: the remaining updates replay the appended segment.
    resume_update = 14
    recorded = lr_at(extended, resume_update)
    prefix = [lr_at(extended, update) for update in range(12, 20)]
    assert recorded == pytest.approx(prefix[resume_update - 12])

    # A naive "restart the remaining cosine" produces a different LR, which is
    # why the absolute segment is stored instead of a suffix length.
    remaining = 20 - resume_update
    restart = cosine_schedule(
        recorded, 0.001, 1, remaining, warmup_epochs=0.0, start_warmup_value=recorded
    )
    assert restart[0] == pytest.approx(recorded)
    assert not np.allclose(
        np.asarray([lr_at(extended, resume_update + index) for index in range(remaining)]),
        restart,
    )


def test_repeated_extensions_preserve_every_prefix():
    ledger = _ledger()
    first = extend_lr_ledger(ledger, max_epochs=4)
    second = extend_lr_ledger(first, max_epochs=6)
    assert second["segments"][:2] == first["segments"]
    for update in range(first["next_update"]):
        assert lr_at(second, update) == lr_at(first, update)
    assert second["next_update"] == 24


def test_constant_schedule_stays_constant_across_extension():
    ledger = build_lr_ledger(
        schedule="constant", base_lr=0.05, updates_per_epoch=2, max_epochs=2
    )
    extended = extend_lr_ledger(ledger, max_epochs=4)
    values = [lr_at(extended, update) for update in range(8)]
    assert all(value == pytest.approx(0.05) for value in values)


def test_shortened_or_inconsistent_targets_are_rejected():
    ledger = _ledger()
    with pytest.raises(ValueError, match="not"):
        extend_lr_ledger(ledger, max_epochs=3)
    with pytest.raises(ValueError, match="not"):
        extend_lr_ledger(ledger, max_epochs=1)
    broken = dict(ledger)
    broken["next_update"] = ledger["next_update"] + 1
    with pytest.raises(ValueError, match="next_update"):
        lr_at(broken, 0)
    two_segments = extend_lr_ledger(ledger, max_epochs=4)
    broken = dict(two_segments)
    broken["segments"] = [two_segments["segments"][0], dict(two_segments["segments"][1])]
    broken["segments"][1]["first_update"] = 13
    with pytest.raises(ValueError, match="contiguous"):
        lr_at(broken, 0)
    with pytest.raises(ValueError, match="schedule"):
        build_lr_ledger(
            schedule="exponential", base_lr=0.1, updates_per_epoch=1, max_epochs=1
        )
    with pytest.raises(ValueError, match="positive"):
        build_lr_ledger(
            schedule="constant", base_lr=0.1, updates_per_epoch=0, max_epochs=1
        )
    with pytest.raises(ValueError, match="warmup_epochs"):
        build_lr_ledger(
            schedule="warmup-cosine",
            base_lr=0.1,
            updates_per_epoch=1,
            max_epochs=1,
            warmup_epochs=-1,
        )
