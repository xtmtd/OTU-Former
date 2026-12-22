"""Shared whole-specimen-preserving spatial augmentation primitives."""

from __future__ import annotations

import random
from typing import Any, Mapping

from .geometry import GeometryOp, GeometryTrace, apply_geometry, trace_operations

__all__ = ["CONSERVATIVE_SPATIAL", "conservative_spatial_view", "photometric_only"]

CONSERVATIVE_SPATIAL = {
    "profile": "conservative-v1",
    "hflip_probability": 0.5,
    "vflip_probability": 0.5,
    "brightness_range": [0.9, 1.1],
    "contrast_range": [0.9, 1.1],
    "saturation_range": [0.9, 1.1],
    "hue": "none",
    "crop": "none",
    "rotation": "none",
}


def _photometric(image: Any, rng: random.Random) -> Any:
    from PIL import ImageEnhance

    low, high = CONSERVATIVE_SPATIAL["brightness_range"]
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(low, high))
    low, high = CONSERVATIVE_SPATIAL["contrast_range"]
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(low, high))
    low, high = CONSERVATIVE_SPATIAL["saturation_range"]
    return ImageEnhance.Color(image).enhance(rng.uniform(low, high))


def photometric_only(image: Any, rng: random.Random) -> Any:
    """Brightness, contrast and saturation in the legacy semantic order."""
    return _photometric(image, rng)


def conservative_spatial_view(
    image: Any, *, seed: int
) -> tuple[Any, GeometryTrace, Mapping[str, object]]:
    """Return flipped/photometric RGB and the realized flip geometry.

    Decisions are sampled in the task-documented order: hflip, vflip, brightness,
    contrast, saturation. No crop, rotation or hue operation is introduced.
    """
    rng = random.Random(int(seed))
    hflip = rng.random() < CONSERVATIVE_SPATIAL["hflip_probability"]
    vflip = rng.random() < CONSERVATIVE_SPATIAL["vflip_probability"]
    low, high = CONSERVATIVE_SPATIAL["brightness_range"]
    brightness = rng.uniform(low, high)
    low, high = CONSERVATIVE_SPATIAL["contrast_range"]
    contrast = rng.uniform(low, high)
    low, high = CONSERVATIVE_SPATIAL["saturation_range"]
    saturation = rng.uniform(low, high)
    width, height = image.size
    operations: list[GeometryOp] = []
    if hflip:
        operations.append(GeometryOp("hflip", {"from_wh": [width, height]}))
    if vflip:
        operations.append(GeometryOp("vflip", {"from_wh": [width, height]}))
    if operations:
        viewed, trace = apply_geometry(image, operations, track=True)
        assert trace is not None
    else:
        viewed = image
        trace = trace_operations((int(width), int(height)), ())
    from PIL import ImageEnhance

    viewed = ImageEnhance.Brightness(viewed).enhance(brightness)
    viewed = ImageEnhance.Contrast(viewed).enhance(contrast)
    viewed = ImageEnhance.Color(viewed).enhance(saturation)
    realized: dict[str, object] = {
        "profile": CONSERVATIVE_SPATIAL["profile"],
        "seed": int(seed),
        "hflip": hflip,
        "vflip": vflip,
        "brightness": brightness,
        "contrast": contrast,
        "saturation": saturation,
        "operations": [op.to_json() for op in operations],
    }
    return viewed, trace, realized
