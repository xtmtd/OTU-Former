"""Shared conservative spatial augmentation operation order and geometry."""

from __future__ import annotations

import random

import numpy as np
import torch
from PIL import Image

from otuformer.vision.geometry import map_points
from otuformer.vision.spatial_augmentation import (
    CONSERVATIVE_SPATIAL,
    conservative_spatial_view,
)


def test_conservative_view_is_seeded_flips_and_photometric_without_crop():
    image = Image.new("RGB", (16, 12), (100, 120, 140))
    viewed, trace, realized = conservative_spatial_view(image, seed=7)
    again, trace_again, realized_again = conservative_spatial_view(image, seed=7)
    assert viewed.size == (16, 12)
    assert trace.view_wh == (16, 12) and trace.source_wh == (16, 12)
    assert trace.to_json() == trace_again.to_json()
    assert realized == realized_again
    assert realized["profile"] == CONSERVATIVE_SPATIAL["profile"]
    assert all(op["kind"] in ("hflip", "vflip") for op in realized["operations"])
    assert {op["kind"] for op in realized["operations"]} <= {"hflip", "vflip"}

    rng = random.Random(7)
    hflip = rng.random() < CONSERVATIVE_SPATIAL["hflip_probability"]
    vflip = rng.random() < CONSERVATIVE_SPATIAL["vflip_probability"]
    low, high = CONSERVATIVE_SPATIAL["brightness_range"]
    brightness = rng.uniform(low, high)
    low, high = CONSERVATIVE_SPATIAL["contrast_range"]
    contrast = rng.uniform(low, high)
    low, high = CONSERVATIVE_SPATIAL["saturation_range"]
    saturation = rng.uniform(low, high)
    assert (realized["hflip"], realized["vflip"]) == (hflip, vflip)
    assert (realized["brightness"], realized["contrast"], realized["saturation"]) == (
        brightness,
        contrast,
        saturation,
    )
    # The geometry trace maps source points according to the drawn flips.
    corner = np.array([[0.0, 0.0], [16.0, 0.0], [16.0, 12.0], [0.0, 12.0]])
    expected = corner.copy()
    if vflip:
        expected[:, 1] = 12.0 - expected[:, 1]
    if hflip:
        expected[:, 0] = 16.0 - expected[:, 0]
    np.testing.assert_allclose(map_points(trace, corner), expected, atol=1e-9)
    assert np.array_equal(np.asarray(viewed), np.asarray(again)) or torch.equal(
        torch.as_tensor(np.asarray(viewed)), torch.as_tensor(np.asarray(again))
    )


def test_conservative_view_has_no_backbone_gradient_side_effect(tmp_path):
    from tests.downstream.segment.support.segment_features import _checkpoint, _row, _state
    from otuformer.vision.spatial_source import (
        SpatialViewRequest,
        prepare_spatial_source,
    )

    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(3)})
    row = _row(tmp_path)
    with prepare_spatial_source(
        checkpoint=checkpoint, extract_size=32, device="cpu", purpose="detect"
    ) as source:
        request = SpatialViewRequest(row, augmentation="conservative", augmentation_seed=7)
        views = list(source.prepare_views([request], num_workers=0))
        assert len(views) == 1
        grids = source.encode_views(views, feature_source="block-grid", requires_grad=False)
        assert grids[0].descriptors.requires_grad is False
        assert all(param.requires_grad is False for param in source._prepared.encoder.parameters())
