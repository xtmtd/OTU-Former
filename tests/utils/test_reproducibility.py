"""Shared reproducibility primitives: RNG state, isolation and strict kernels."""

from __future__ import annotations

import os
import random

import numpy as np
import pytest
import torch

from otuformer.utils.reproducibility import (
    capture_rng_state,
    deterministic_runtime,
    isolated_rng,
    loader_generator,
    restore_rng_state,
    seed_rngs,
)


@pytest.fixture(autouse=True)
def _restore_ambient_process_state():
    mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    device = torch.device("mps") if mps else None
    state = capture_rng_state(device)
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    deterministic = torch.backends.cudnn.deterministic
    benchmark = torch.backends.cudnn.benchmark
    try:
        yield
    finally:
        restore_rng_state(state)
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = benchmark


def _seed_outputs(seed: int) -> tuple[float, float, torch.Tensor]:
    seed_rngs(seed)
    return random.random(), float(np.random.rand()), torch.rand(3)


def test_seeded_local_and_loader_streams():
    assert _seed_outputs(1234)[0:2] == _seed_outputs(1234)[0:2]
    first = _seed_outputs(1234)
    second = _seed_outputs(1234)
    assert first[0] == second[0]
    assert first[1] == second[1]
    torch.testing.assert_close(first[2], second[2], rtol=0, atol=0)

    # A loader generator owns its CPU stream and does not advance globals.
    expected = _seed_outputs(77)
    seed_rngs(77)
    generator = loader_generator(77)
    torch.testing.assert_close(
        torch.rand(1, generator=generator), expected[2][:1], rtol=0, atol=0
    )
    actual_global = (random.random(), float(np.random.rand()), torch.rand(1))
    assert actual_global[0] == expected[0]
    assert actual_global[1] == expected[1]
    torch.testing.assert_close(actual_global[2], expected[2][:1], rtol=0, atol=0)

    stream = loader_generator(2024)
    expected = [torch.rand(4, generator=stream) for _ in range(2)]
    saved = stream.get_state().clone()
    replay = loader_generator(2024)
    torch.testing.assert_close(
        [torch.rand(4, generator=replay) for _ in range(2)],
        expected,
        rtol=0,
        atol=0,
    )
    resumed = loader_generator(999, state=saved)
    torch.testing.assert_close(
        torch.rand(4, generator=resumed),
        torch.rand(4, generator=stream),
        rtol=0,
        atol=0,
    )

    for bad in (
        torch.empty(0, dtype=torch.uint8),
        torch.zeros(4, dtype=torch.int64),
        torch.zeros((2, 2), dtype=torch.uint8),
        [1, 2, 3],
    ):
        with pytest.raises(ValueError, match="loader.*state"):
            loader_generator(1, state=bad)

    state = capture_rng_state()
    assert {"python", "numpy", "torch"} <= set(state)
    assert torch.equal(state["torch"], torch.get_rng_state())


def test_rng_isolation_restores_after_exception():
    expected = _seed_outputs(9)
    seed_rngs(9)
    with pytest.raises(RuntimeError, match="inner failure"):
        with isolated_rng(torch.device("cpu")):
            random.random()
            np.random.rand()
            torch.rand(100)
            raise RuntimeError("inner failure")
    actual = (random.random(), float(np.random.rand()), torch.rand(3))
    assert actual[0] == expected[0]
    assert actual[1] == expected[1]
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)

    # Nested isolation restores the outer temporary stream after success too.
    seed_rngs(31)
    random.random()
    np.random.rand()
    torch.rand(10)
    expected_outer = (random.random(), float(np.random.rand()), torch.rand(2))
    seed_rngs(31)
    with isolated_rng(torch.device("cpu")):
        random.random()
        np.random.rand()
        torch.rand(10)
        with isolated_rng(torch.device("cpu")):
            random.random()
            np.random.rand()
            torch.rand(50)
        actual_outer = (random.random(), float(np.random.rand()), torch.rand(2))
    assert actual_outer[0] == expected_outer[0]
    assert actual_outer[1] == expected_outer[1]
    torch.testing.assert_close(actual_outer[2], expected_outer[2], rtol=0, atol=0)

    # Invalid state is validated before any global stream is mutated.
    seed_rngs(44)
    before = (random.random(), float(np.random.rand()), torch.rand(2))
    seed_rngs(44)
    state = capture_rng_state()
    with pytest.raises(ValueError, match="NumPy"):
        restore_rng_state({**state, "numpy": "broken"})
    after = (random.random(), float(np.random.rand()), torch.rand(2))
    assert after[0] == before[0] and after[1] == before[1]
    torch.testing.assert_close(after[2], before[2], rtol=0, atol=0)


def test_determinism_restores_all_flags():
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    with deterministic_runtime(True, device=torch.device("cpu")):
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.is_deterministic_algorithms_warn_only_enabled()
    assert torch.backends.cudnn.deterministic is False
    assert torch.backends.cudnn.benchmark is True

    with pytest.raises(ValueError, match="strict kernel failure"):
        with deterministic_runtime(True, device=torch.device("cpu")):
            raise ValueError("strict kernel failure")
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.is_deterministic_algorithms_warn_only_enabled()
    assert torch.backends.cudnn.deterministic is False
    assert torch.backends.cudnn.benchmark is True

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.use_deterministic_algorithms(False)
    with deterministic_runtime(True, device=torch.device("cpu")):
        pass
    assert not torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    assert torch.backends.cudnn.deterministic is False
    assert torch.backends.cudnn.benchmark is True

    with deterministic_runtime(False, device=torch.device("cpu")):
        assert not torch.are_deterministic_algorithms_enabled()
        assert torch.backends.cudnn.benchmark is True


def test_strict_unsupported_operation_fails():
    torch.use_deterministic_algorithms(False)
    values = torch.zeros(4, dtype=torch.float32)
    with deterministic_runtime(True, device=torch.device("cpu")):
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
        with pytest.raises(RuntimeError, match="deterministic implementation"):
            values.put_(torch.tensor([0, 0]), torch.tensor([1.0, 2.0]))
        assert torch.equal(values, torch.zeros(4))
    values.put_(torch.tensor([0, 0]), torch.tensor([1.0, 2.0]))
    assert float(values[0]) == 2.0
    assert not torch.are_deterministic_algorithms_enabled()

    before = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    )
    with pytest.raises(ValueError, match="unsupported.*device"):
        with deterministic_runtime(True, device=torch.device("meta")):
            pass
    assert (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    ) == before


def test_malformed_mps_state_is_rejected_without_mutation():
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("requires an MPS device")
    seed_rngs(11)
    captured = capture_rng_state(torch.device("mps"))
    malformed = dict(captured)
    malformed["mps"] = torch.zeros(1, dtype=torch.uint8)

    seed_rngs(22)
    expected = (random.random(), float(np.random.rand()), torch.rand(3))
    seed_rngs(22)
    mps_before = torch.mps.get_rng_state().clone()
    with pytest.raises(ValueError, match="mps RNG state"):
        restore_rng_state(malformed)
    actual = (random.random(), float(np.random.rand()), torch.rand(3))
    assert actual[0] == expected[0] and actual[1] == expected[1]
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)
    assert torch.equal(torch.mps.get_rng_state(), mps_before)


def test_mps_setter_failure_rolls_back_all_streams(monkeypatch):
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("requires an MPS device")
    real_set = torch.mps.set_rng_state
    calls = 0

    def fail_once(value):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("backend setter failure")
        return real_set(value)

    seed_rngs(11)
    captured = capture_rng_state(torch.device("mps"))
    seed_rngs(22)
    expected = (random.random(), float(np.random.rand()), torch.rand(3))
    seed_rngs(22)
    mps_before = torch.mps.get_rng_state().clone()
    monkeypatch.setattr(torch.mps, "set_rng_state", fail_once)
    with pytest.raises(RuntimeError, match="backend setter failure"):
        restore_rng_state(captured)
    assert calls == 2
    actual = (random.random(), float(np.random.rand()), torch.rand(3))
    assert actual[0] == expected[0] and actual[1] == expected[1]
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)
    assert torch.equal(torch.mps.get_rng_state(), mps_before)


def test_cuda_malformed_device_state_is_rejected_without_mutation(monkeypatch):
    seed_rngs(33)
    target_cpu = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    seed_rngs(44)
    expected = (random.random(), float(np.random.rand()), torch.rand(3))
    seed_rngs(44)
    current = [
        torch.tensor([1, 2], dtype=torch.uint8),
        torch.tensor([3, 4], dtype=torch.uint8),
    ]
    set_calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_rng_state_all", lambda: [item.clone() for item in current]
    )
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state_all",
        lambda states: set_calls.append(list(states)),
    )
    bad = {
        **target_cpu,
        "cuda": [torch.zeros(2, dtype=torch.uint8), torch.zeros(1, dtype=torch.uint8)],
    }
    with pytest.raises(ValueError, match=r"cuda RNG state\[1\]"):
        restore_rng_state(bad)
    assert set_calls == []
    actual = (random.random(), float(np.random.rand()), torch.rand(3))
    assert actual[0] == expected[0] and actual[1] == expected[1]
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)
    assert all(
        torch.equal(left, right) for left, right in zip(current, [torch.tensor([1, 2]), torch.tensor([3, 4])])
    )


def test_cuda_partial_multi_device_restore_rolls_back_all_streams(monkeypatch):
    seed_rngs(17)
    target_cpu = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    seed_rngs(99)
    expected = (random.random(), float(np.random.rand()), torch.rand(3))
    seed_rngs(99)
    prior_devices = [
        torch.tensor([1, 2], dtype=torch.uint8),
        torch.tensor([3, 4], dtype=torch.uint8),
    ]
    current = [item.clone() for item in prior_devices]
    target_devices = [
        torch.tensor([5, 6], dtype=torch.uint8),
        torch.tensor([7, 8], dtype=torch.uint8),
    ]
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_rng_state_all", lambda: [item.clone() for item in current]
    )

    def partial_set(states):
        calls.append([item.clone() for item in states])
        if len(calls) == 1:
            current[0] = states[0].clone()
            raise RuntimeError("partial multi-device failure")
        for index, item in enumerate(states):
            current[index] = item.clone()

    monkeypatch.setattr(torch.cuda, "set_rng_state_all", partial_set)
    state = {**target_cpu, "cuda": target_devices}
    with pytest.raises(RuntimeError, match="partial multi-device failure"):
        restore_rng_state(state)
    assert len(calls) == 2
    for left, right in zip(current, prior_devices):
        assert torch.equal(left, right)
    actual = (random.random(), float(np.random.rand()), torch.rand(3))
    assert actual[0] == expected[0] and actual[1] == expected[1]
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)


def test_cuda_workspace_preflight_no_environment_mutation(monkeypatch):
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    before = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
        with deterministic_runtime(True, device=torch.device("cuda")):
            pass
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
    assert (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    ) == before

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:4")
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
        with deterministic_runtime(True, device=torch.device("cuda")):
            pass
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:4"
    assert (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    ) == before

    for value in (":4096:8", ":16:8"):
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", value)
        with deterministic_runtime(True, device=torch.device("cuda")):
            assert torch.are_deterministic_algorithms_enabled()
            assert not torch.is_deterministic_algorithms_warn_only_enabled()
            assert torch.backends.cudnn.deterministic is True
            assert torch.backends.cudnn.benchmark is False
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == value
        assert (
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.benchmark,
        ) == before

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(RuntimeError, match="CUDA"):
        with deterministic_runtime(True, device=torch.device("cuda")):
            pass
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
    assert (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    ) == before
