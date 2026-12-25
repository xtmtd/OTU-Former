"""Equal-weight global mean-L2 descriptor aggregation contract."""

from __future__ import annotations

import pytest
import torch

from otuformer.vision.global_multiscale import mean_l2_descriptors


def test_mean_l2_descriptor_formula_and_zero_rejection():
    views = [
        torch.tensor([[3.0, 4.0], [1.0, 1.0]], dtype=torch.float64),
        torch.tensor([[0.0, 5.0], [2.0, 0.0]], dtype=torch.float64),
    ]
    normalized = [view / torch.linalg.vector_norm(view, dim=1, keepdim=True) for view in views]
    expected = torch.stack(normalized).mean(dim=0)
    expected = expected / torch.linalg.vector_norm(expected, dim=1, keepdim=True)
    result = mean_l2_descriptors(views)
    assert torch.allclose(result, expected, atol=1e-12, rtol=0)
    assert torch.allclose(torch.linalg.vector_norm(result, dim=1), torch.ones(2, dtype=torch.float64), atol=1e-12)
    raw_mean = torch.stack([view for view in views]).mean(dim=0)
    raw_mean = raw_mean / torch.linalg.vector_norm(raw_mean, dim=1, keepdim=True)
    assert not torch.allclose(result, raw_mean, atol=1e-4)

    for bad in (
        [],
        [torch.zeros((2, 3))],
        [torch.tensor([[1.0, 0.0]]), torch.tensor([[-1.0, 0.0]])],
        [torch.tensor([[float("nan"), 1.0]])],
        [torch.tensor([[float("inf"), 1.0]])],
        [torch.tensor([[1.0, 2.0]]), torch.tensor([[1.0, 2.0], [3.0, 4.0]])],
        [torch.tensor([1.0, 2.0])],
        [torch.tensor([[1.0, 2.0]], dtype=torch.int64)],
        [torch.empty((0, 3))],
        "not-a-tensor-sequence",
        (torch.tensor([[1.0, 2.0]]) for _ in range(1)),
    ):
        with pytest.raises(ValueError):
            mean_l2_descriptors(bad)


def test_mean_l2_descriptor_preserves_float32_and_handles_bfloat16():
    views = [torch.tensor([[3.0, 4.0]], dtype=torch.float32)]
    result = mean_l2_descriptors(views)
    assert result.dtype == torch.float32
    assert torch.allclose(result, torch.tensor([[0.6, 0.8]], dtype=torch.float32))
    half = [torch.tensor([[3.0, 4.0]], dtype=torch.bfloat16)]
    assert mean_l2_descriptors(half).dtype == torch.float32


@pytest.mark.parametrize(
    ("dtype", "magnitude"),
    [
        (torch.float32, 1e20),
        (torch.float32, 1e-30),
        (torch.float64, 1e308),
        (torch.float64, 1e-300),
    ],
)
def test_mean_l2_descriptor_is_scale_invariant_at_extreme_finite_values(dtype, magnitude):
    views = [
        torch.tensor([[magnitude, 0.0]], dtype=dtype),
        torch.tensor([[0.0, 1.0]], dtype=dtype),
    ]
    result = mean_l2_descriptors(views)
    expected = torch.full((1, 2), 2.0 ** -0.5, dtype=result.dtype)
    assert torch.allclose(result, expected, rtol=1e-6 if dtype == torch.float32 else 1e-12)
    assert torch.allclose(
        torch.linalg.vector_norm(result, dim=1),
        torch.ones(1, dtype=result.dtype),
        rtol=1e-6 if dtype == torch.float32 else 1e-12,
    )


def test_mean_l2_descriptor_distinguishes_zero_and_cancellation_from_extreme_norms():
    for bad in (
        [torch.tensor([[0.0, 0.0]], dtype=torch.float32)],
        [torch.tensor([[1.0, 0.0]], dtype=torch.float32), torch.tensor([[-1.0, 0.0]], dtype=torch.float32)],
        [torch.tensor([[1.0, 0.0]], dtype=torch.float64), torch.tensor([[-1.0, 0.0]], dtype=torch.float64)],
    ):
        with pytest.raises(ValueError):
            mean_l2_descriptors(bad)
    tiny = mean_l2_descriptors(
        [torch.tensor([[1e-45, 0.0]], dtype=torch.float32)]
    )
    assert torch.equal(tiny, torch.tensor([[1.0, 0.0]], dtype=torch.float32))
    huge = mean_l2_descriptors(
        [torch.tensor([[3.4e38, 0.0]], dtype=torch.float32)]
    )
    assert torch.equal(huge, torch.tensor([[1.0, 0.0]], dtype=torch.float32))
