"""The shared stepwise LR kernel is unchanged by the extraction."""

from __future__ import annotations

import numpy as np
import pytest

from otuformer.training.pretrain_recipe import _cosine_scheduler
from otuformer.training.step_schedule import cosine_schedule


@pytest.mark.parametrize(
    "epochs, updates_per_epoch, warmup_epochs",
    [
        (1, 1, 0.0),
        (4, 3, 0.0),
        (4, 3, 0.5),
        (2, 5, 1.5),  # fractional warmup
        (2, 2, 9.0),  # clipped to the horizon
    ],
)
def test_pretrain_alias_returns_the_identical_float32_array(epochs, updates_per_epoch, warmup_epochs):
    base, final = 0.05, 0.0005
    shared = cosine_schedule(
        base,
        final,
        epochs,
        updates_per_epoch,
        warmup_epochs=warmup_epochs,
        start_warmup_value=0.005,
    )
    legacy = _cosine_scheduler(
        base,
        final,
        epochs,
        updates_per_epoch,
        warmup_epochs=warmup_epochs,
        start_warmup_value=0.005,
    )
    assert shared.dtype == np.float32
    np.testing.assert_array_equal(shared, legacy)
    assert shared.shape == (max(1, epochs * updates_per_epoch),)


def test_warmup_and_decay_endpoints_are_the_documented_values():
    schedule = cosine_schedule(
        0.1, 0.001, 2, 4, warmup_epochs=0.5, start_warmup_value=0.01
    )
    assert schedule.shape == (8,)
    assert schedule[0] == pytest.approx(0.01)
    assert schedule[1] == pytest.approx(0.1)
    # The discrete kernel does not reach the target on its final update.
    expected_last = 0.001 + 0.5 * (0.1 - 0.001) * (
        1 + np.cos(np.pi * 5 / 6)
    )
    assert schedule[-1] == pytest.approx(expected_last, rel=1e-5)
    # Monotone decay after the warmup.
    decay = schedule[2:]
    assert np.all(np.diff(decay) <= 0)
