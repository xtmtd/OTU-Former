"""Geometry-bound detection targets and source-domain box mapping."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ...vision.geometry import GeometryTrace, map_points
from .records import CategoryMap, DetectionRow, DetectionTarget

__all__ = [
    "DetectionTargetError",
    "build_detection_target",
    "map_detection_box_to_source",
    "validate_detection_support_domain",
]

_ALLOWED_DOMAIN_OPS = frozenset({"resize", "pad", "hflip", "vflip"})
_BBOX_EPSILON = 1e-6


class DetectionTargetError(ValueError):
    """Invalid detection truth or geometry."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def validate_detection_support_domain(
    trace: GeometryTrace,
) -> tuple[float, float, float, float]:
    """Validate and return the view rectangle containing the complete source image.

    Detection v1 supports only whole-image resize/pad/flips. Crops, arbitrary
    affine/rotation, or other partial/nonrectangular observed-image domains are
    rejected rather than approximated by a bounding rectangle.
    """
    disallowed = sorted({op.kind for op in trace.operations} - _ALLOWED_DOMAIN_OPS)
    if disallowed:
        raise DetectionTargetError(
            "unsupported_support_domain",
            "detection support domain requires whole-image resize/pad/flips; "
            f"got {disallowed}",
        )
    width, height = trace.source_wh
    corners = np.array(
        [[0.0, 0.0], [float(width), 0.0], [float(width), float(height)], [0.0, float(height)]],
        dtype=np.float64,
    )
    mapped = map_points(trace, corners)
    if not np.isfinite(mapped).all():
        raise DetectionTargetError(
            "nonfinite_support_domain", "mapped support domain is not finite"
        )
    x1, y1 = mapped.min(axis=0)
    x2, y2 = mapped.max(axis=0)
    expected = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
    if not np.allclose(mapped[np.lexsort((mapped[:, 1], mapped[:, 0]))],
                       expected[np.lexsort((expected[:, 1], expected[:, 0]))],
                       atol=1e-7, rtol=0.0):
        raise DetectionTargetError(
            "unsupported_support_domain",
            "detection support domain must remain an axis-aligned rectangle",
        )
    view_width, view_height = trace.view_wh
    if (
        x1 < -1e-7
        or y1 < -1e-7
        or x2 > float(view_width) + 1e-7
        or y2 > float(view_height) + 1e-7
    ):
        raise DetectionTargetError(
            "unsupported_support_domain",
            "mapped source-domain rectangle leaves the view canvas",
        )
    if x2 - x1 <= 0.0 or y2 - y1 <= 0.0:
        raise DetectionTargetError(
            "unsupported_support_domain", "source-domain rectangle has zero extent"
        )
    return float(x1), float(y1), float(x2), float(y2)


def map_detection_box_to_source(
    box_cxcywh: Sequence[float], trace: GeometryTrace
) -> tuple[tuple[float, float, float, float], bool] | None:
    """Map one view-pixel cxcywh box to source pixels and clip to source D.

    Returns ``(source_xywh, clipped)`` for an eligible box whose centre lies in
    the inclusive source rectangle and whose clipped enclosure has positive
    area; returns ``None`` for invalid geometry or padding-only boxes.
    """
    validate_detection_support_domain(trace)
    if len(box_cxcywh) != 4:
        return None
    try:
        cx, cy, box_w, box_h = (float(value) for value in box_cxcywh)
    except (TypeError, ValueError):
        return None
    if not (
        np.isfinite([cx, cy, box_w, box_h]).all() and box_w > 0.0 and box_h > 0.0
    ):
        return None
    width, height = trace.source_wh
    centre = map_points(trace, np.array([[cx, cy]], dtype=np.float64), inverse=True)[0]
    if not (
        -1e-7 <= centre[0] <= float(width) + 1e-7
        and -1e-7 <= centre[1] <= float(height) + 1e-7
    ):
        return None
    corners = np.array(
        [
            [cx - box_w / 2.0, cy - box_h / 2.0],
            [cx + box_w / 2.0, cy - box_h / 2.0],
            [cx + box_w / 2.0, cy + box_h / 2.0],
            [cx - box_w / 2.0, cy + box_h / 2.0],
        ],
        dtype=np.float64,
    )
    mapped = map_points(trace, corners, inverse=True)
    if not np.isfinite(mapped).all():
        return None
    mx1, my1 = mapped.min(axis=0)
    mx2, my2 = mapped.max(axis=0)
    x1 = max(0.0, float(mx1))
    y1 = max(0.0, float(my1))
    x2 = min(float(width), float(mx2))
    y2 = min(float(height), float(my2))
    if x2 <= x1 or y2 <= y1:
        return None
    clipped = bool(
        mx1 < 0.0 or my1 < 0.0 or mx2 > float(width) or my2 > float(height)
    )
    return (x1, y1, x2 - x1, y2 - y1), clipped


def _declared_bbox(annotation: Mapping[str, object]) -> tuple[float, float, float, float]:
    bbox = annotation.get("bbox")
    if (
        not isinstance(bbox, (list, tuple))
        or len(bbox) != 4
        or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and np.isfinite(float(value))
            for value in bbox
        )
    ):
        raise DetectionTargetError(
            "invalid_bbox", "declared annotation bbox must be four finite numbers"
        )
    x, y, width, height = (float(value) for value in bbox)
    if width <= 0.0 or height <= 0.0:
        raise DetectionTargetError(
            "nonpositive_bbox", "declared annotation bbox must have positive extent"
        )
    return x, y, width, height


def _annotation_ignored(annotation: Mapping[str, object]) -> bool:
    if "ignore" in annotation:
        marker = annotation["ignore"]
        if isinstance(marker, bool):
            explicit = marker
        elif isinstance(marker, int) and marker in (0, 1):
            explicit = bool(marker)
        else:
            raise DetectionTargetError(
                "unsupported_ignore",
                "annotation 'ignore' must be Boolean or 0/1",
            )
    else:
        explicit = False
    crowd = annotation.get("iscrowd")
    if crowd not in (0, 1):
        raise DetectionTargetError("invalid_iscrowd", "annotation iscrowd must be 0/1")
    return explicit or crowd == 1


def _map_source_box(
    bbox: tuple[float, float, float, float], trace: GeometryTrace
) -> tuple[float, float, float, float] | None:
    x, y, width, height = bbox
    corners = np.array(
        [[x, y], [x + width, y], [x + width, y + height], [x, y + height]],
        dtype=np.float64,
    )
    mapped = map_points(trace, corners)
    if not np.isfinite(mapped).all():
        raise DetectionTargetError(
            "nonfinite_bbox", "mapped annotation bbox is not finite"
        )
    view_width, view_height = trace.view_wh
    x1 = max(0.0, float(mapped[:, 0].min()))
    y1 = max(0.0, float(mapped[:, 1].min()))
    x2 = min(float(view_width), float(mapped[:, 0].max()))
    y2 = min(float(view_height), float(mapped[:, 1].max()))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def build_detection_target(
    row: DetectionRow,
    categories: CategoryMap,
    trace: GeometryTrace,
) -> DetectionTarget:
    """Map declared positive/ignore rectangles into normalized view coordinates."""
    validate_detection_support_domain(trace)
    if trace.source_wh != (row.width, row.height):
        raise DetectionTargetError(
            "source_size_mismatch",
            f"geometry source size {trace.source_wh} does not match row image "
            f"source size {(row.width, row.height)}",
        )
    selected_ids = set(categories.source_ids)
    view_width, view_height = trace.view_wh
    boxes: list[list[float]] = []
    labels: list[int] = []
    ignore_boxes: list[list[float]] = []
    annotation_ids: list[int] = []
    for annotation in row.annotations:
        category_id = annotation.get("category_id")
        if isinstance(category_id, bool) or not isinstance(category_id, int):
            raise DetectionTargetError(
                "invalid_category", "annotation category id is not an integer"
            )
        ignored = _annotation_ignored(annotation)
        if category_id not in selected_ids and not ignored:
            continue
        bbox = _declared_bbox(annotation)
        x, y, width, height = bbox
        if (
            x < 0.0
            or y < 0.0
            or x + width > float(row.width) + _BBOX_EPSILON
            or y + height > float(row.height) + _BBOX_EPSILON
        ):
            raise DetectionTargetError(
                "bbox_out_of_bounds",
                "declared annotation bbox lies outside the source image extent",
            )
        mapped = _map_source_box(bbox, trace)
        if mapped is None:
            continue
        x1, y1, x2, y2 = mapped
        if ignored:
            ignore_boxes.append(
                [x1 / view_width, y1 / view_height, x2 / view_width, y2 / view_height]
            )
            continue
        annotation_id = annotation.get("id")
        if isinstance(annotation_id, bool) or not isinstance(annotation_id, int):
            raise DetectionTargetError(
                "invalid_annotation_id", "annotation id is not an integer"
            )
        boxes.append(
            [
                (x1 + x2) / (2.0 * view_width),
                (y1 + y2) / (2.0 * view_height),
                (x2 - x1) / view_width,
                (y2 - y1) / view_height,
            ]
        )
        labels.append(categories.model_index(category_id))
        annotation_ids.append(annotation_id)
    box_tensor = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
    label_tensor = torch.as_tensor(labels, dtype=torch.int64).reshape(-1)
    ignore_tensor = torch.as_tensor(ignore_boxes, dtype=torch.float32).reshape(-1, 4)
    return DetectionTarget(
        boxes=box_tensor,
        labels=label_tensor,
        ignore_boxes=ignore_tensor,
        annotation_ids=tuple(annotation_ids),
    )
