"""Original-space semantic truth and its deterministic supervised views.

Truth is built on the original annotated canvas before any geometry: selected
classes map to contiguous output ids, same-class annotations are unioned, and a
pixel covered by different classes (where a selected class is involved) becomes
ignore rather than letting JSON order pick a winner. Crowd and custom void pixels
are also ignore; neither padding (a transformed-view fact) nor void ever becomes
a background label.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import torch

from ...data.provenance import canonical_digest
from .records import ClassSchema, SegmentRow, SemanticTruth

__all__ = ["build_supervised_view", "build_truth"]


def _decode_mask(annotation: dict[str, Any], width: int, height: int) -> np.ndarray:
    from ...data.masks import decode_instance_mask

    return decode_instance_mask(annotation, width, height).astype(bool)


def build_truth(row: SegmentRow, schema: ClassSchema) -> SemanticTruth:
    """Decode one row's annotations into eligible original-space class labels."""
    height, width = int(row.height), int(row.width)
    owner = np.zeros((height, width), dtype=np.int32)
    labels = np.zeros((height, width), dtype=np.int32)
    eligible = np.ones((height, width), dtype=bool)
    selected = {int(source_id): index + 1 for index, source_id in enumerate(schema.source_ids)}
    for annotation in row.annotations:
        mask = _decode_mask(annotation, width, height)
        if not mask.any():
            continue
        class_id = selected.get(int(annotation.get("category_id", -1)))
        target = class_id if class_id is not None else -1
        if int(annotation.get("iscrowd") or 0) == 1:
            # Crowd pixels are excluded from pixel supervision and counts.
            eligible &= ~mask
            continue
        fresh = mask & (owner == 0)
        labels[fresh] = class_id if class_id is not None else 0
        owner[fresh] = target
        overlap = mask & ~fresh
        if overlap.any():
            conflict = overlap & (owner != target)
            eligible &= ~conflict
            union = overlap & (owner == target) & (target > 0)
            labels[union] = target
    void = row.void_snapshot
    if void is not None:
        eligible &= ~_read_void(void, width, height)
    if labels.dtype != np.int32:
        labels = labels.astype(np.int32)
    identity = canonical_digest(
        {
            "image_sha256": row.image_sha256,
            "schema": schema.to_json(),
            "annotations": [
                canonical_digest(annotation) for annotation in row.annotations
            ],
            "void_sha256":
                None if row.void_snapshot is None else row.void_snapshot.sha256,
            "labels_sha256": hashlib.sha256(labels.tobytes()).hexdigest(),
            "eligible_sha256": hashlib.sha256(eligible.tobytes()).hexdigest(),
        }
    )
    return SemanticTruth(
        labels=labels,
        eligible=eligible,
        instances=tuple(dict(annotation) for annotation in row.annotations),
        identity=identity,
    )


def _read_void(snapshot: Any, width: int, height: int) -> np.ndarray:
    """Read a validated single-channel 8-bit void PNG as a Boolean mask."""
    from io import BytesIO
    from PIL import Image
    from ...data.provenance import read_verified_bytes

    path = snapshot.path
    with Image.open(BytesIO(read_verified_bytes(snapshot))) as image:
        if image.mode != "L":
            raise ValueError(
                f"void mask {path} must be a single-channel 8-bit grayscale PNG "
                f"(mode 'L'), got mode {image.mode!r}"
            )
        values = np.asarray(image, dtype=np.uint8)
    if values.shape != (height, width):
        raise ValueError(
            f"void mask {path} has shape {values.shape}, expected {(height, width)}"
        )
    if not np.isin(values, (0, 255)).all():
        raise ValueError(
            f"void mask {path} may hold only 0 (no override) or 255 (void)"
        )
    return values == 255


def build_supervised_view(
    truth: SemanticTruth, trace: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replay the categorical truth and its eligibility through ``trace``.

    ``warp_categorical`` gives a nearest-neighbour replay and its surviving
    support, so padding written by a transformed view is never a background
    target. The caller intersects the result with the conservative validity of
    the realized trace.
    """
    from ...vision.geometry import warp_categorical

    labels, surviving = warp_categorical(np.asarray(truth.labels), trace)
    eligible, surviving_eligible = warp_categorical(
        np.asarray(truth.eligible, dtype=np.uint8), trace
    )
    valid = surviving & surviving_eligible & (eligible != 0)
    return (
        torch.from_numpy(labels.astype(np.int64)),
        torch.from_numpy(valid),
    )
