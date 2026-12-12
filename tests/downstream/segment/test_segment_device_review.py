"""Reconstruction buffers follow values, independent of the default device."""

import pytest
import torch

from PIL import Image

from otuformer.downstream.segment.reconstruction import reconstruct, reconstruct_source
from otuformer.vision.geometry import apply_geometry


def test_reconstruction_uses_input_device_instead_of_default_device():
    values = torch.tensor([[[1.0, 3.0]]], requires_grad=True)
    coverage = torch.ones(1, 2)
    points = torch.tensor([[1.0, 0.5]])
    # A meta default exposes an accidental default-device allocation on CPU CI.
    with torch.device("meta"):
        result = reconstruct(values, coverage, points, view_hw=(1, 2), patch_hw=(1, 1))
    assert result.values.device.type == "cpu"
    assert result.support.device.type == "cpu"
    assert result.weight.device.type == "cpu"
    assert result.values.item() == pytest.approx(2.0)
    result.values.sum().backward()
    assert torch.equal(values.grad, torch.tensor([[[0.5, 0.5]]]))


def test_source_queries_and_retention_mask_follow_values_device():
    _, trace = apply_geometry(Image.new("RGB", (2, 2)), [], track=True)
    values = torch.tensor([[[3.0]]], requires_grad=True)
    coverage = torch.ones(1, 1)
    with torch.device("meta"):
        result = reconstruct_source(values, coverage, trace, patch_hw=(2, 2))
    assert result.values.device.type == result.support.device.type == "cpu"
    assert result.support.all()
    assert torch.equal(result.values, torch.full((1, 2, 2), 3., dtype=torch.float64))
    result.values.sum().backward()
    assert values.grad.item() == pytest.approx(4.0)
