"""Task 6 EMA arithmetic and resume tests."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from otuformer.downstream.detect.ema import DetectionEMA


def test_ema_first_step_and_resume():
    live = nn.Linear(2, 2)
    live.weight.data.fill_(1.0)
    live.bias.data.fill_(0.0)
    live.register_buffer("counter", torch.tensor([3], dtype=torch.int64))
    torch.manual_seed(3)
    ema = DetectionEMA(live, momentum=0.9999, warmup_updates=2000)
    initial = ema.model.weight.detach().clone()
    live.weight.data.fill_(5.0)
    live.counter.fill_(9)
    ema.update(live)
    d1 = 0.9999 * (1.0 - math.exp(-1.0 / 2000.0))
    expected = initial * d1 + live.weight.detach() * (1.0 - d1)
    torch.testing.assert_close(ema.model.weight, expected)
    assert ema.updates == 1
    assert ema.model.training is False
    # Nonfloating buffers retain initialized values.
    assert int(ema.model.counter.item()) == 3
    state = ema.state_dict()
    assert state["updates"] == 1
    assert state["momentum"] == 0.9999 and state["warmup_updates"] == 2000

    restored = DetectionEMA(live, momentum=0.111, warmup_updates=5)
    restored.load_state_dict({**state, "updates": 2000})
    before = restored.model.weight.detach().clone()
    live.weight.data.fill_(-2.0)
    restored.update(live)
    d2001 = 0.9999 * (1.0 - math.exp(-2001.0 / 2000.0))
    torch.testing.assert_close(
        restored.model.weight, before * d2001 + live.weight.detach() * (1.0 - d2001)
    )
    assert restored.updates == 2001  # counter is scalar, not averaged
    # NaN live tensor refuses before counter/model mutation.
    before = restored.model.weight.detach().clone()
    updates = restored.updates
    live.weight.data[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        restored.update(live)
    assert restored.updates == updates
    torch.testing.assert_close(restored.model.weight, before)


def test_ema_state_load_validation():
    live = nn.Linear(2, 2)
    ema = DetectionEMA(live)
    bad = ema.state_dict()
    bad["updates"] = -1
    with pytest.raises(ValueError):
        ema.load_state_dict(bad)
    bad = ema.state_dict()
    bad["model_state"]["weight"] = bad["model_state"]["weight"].double()
    with pytest.raises(ValueError, match="dtype"):
        ema.load_state_dict(bad)
