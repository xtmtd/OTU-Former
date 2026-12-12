"""Shared utility-test fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch


@pytest.fixture
def checkpoint(tmp_path):
    from otuformer.vision.model import OTUFormerEncoder

    model = OTUFormerEncoder(out_dim=16, pretrained=False, img_size=32)
    source = tmp_path / "source.pth"
    torch.save({"model_state_dict": model.state_dict(), "config": {"model_name": "vit_tiny_patch16_224", "out_dim": 16, "image_size": 32}}, source)
    return source
