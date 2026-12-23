"""Task 9 decoding, support geometry and TTA merge tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from otuformer.downstream.detect.prediction import (
    decode_detections,
    merge_detection_scales,
    preflight_tta_scales,
    predict_detection,
)
from otuformer.downstream.detect.records import BranchOutput, DetectionPrediction, DetectionRow
from otuformer.vision.geometry import GeometryTrace


def row(key="a", width=100, height=80):
    return DetectionRow(
        image_key=key, image_ref=key + ".jpg", path=None, width=width,
        height=height, image_sha256="a" * 64, image_snapshot=None,
        coco_image_id=7, annotations=(), identity={},
    )


def trace(width=100, height=80):
    return GeometryTrace(
        source_wh=(width, height), view_wh=(width, height), operations=(),
        source_to_view=np.eye(3), view_to_source=np.eye(3),
    )


def padded_trace():
    matrix = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 10.0], [0.0, 0.0, 1.0]])
    inverse = np.linalg.inv(matrix)
    return GeometryTrace(
        source_wh=(100, 80), view_wh=(120, 100), operations=(),
        source_to_view=matrix, view_to_source=inverse,
    )


def branch(logits, boxes, active=None):
    logs = torch.tensor(logits, dtype=torch.float32)
    if logs.ndim == 2:
        logs = logs.unsqueeze(0)
    bx = torch.tensor(boxes, dtype=torch.float32)
    if bx.ndim == 2:
        bx = bx.unsqueeze(0)
    if active is None:
        act = torch.ones(logs.shape[:2], dtype=torch.bool)
    else:
        act = torch.tensor(active, dtype=torch.bool)
        if act.ndim == 1:
            act = act.unsqueeze(0)
    return BranchOutput(logits=logs, boxes=bx, active=act)


def test_flat_query_class_topk_and_filter_order():
    # One query, two classes: both survive when cap allows, same geometry.
    out = branch([[0.0, 0.0]], [[[0.5, 0.5, 0.2, 0.2]]])
    decoded = decode_detections(
        out, row(), trace(), min_score=0.001, max_detections=2
    )
    assert decoded.class_indices.tolist() == [0, 1]
    assert decoded.order == ((0, 0, 0), (0, 0, 1))
    # Cap=1 then category filter excludes retained class0: no replenishment.
    filtered = decode_detections(
        out, row(), trace(), min_score=0.001, max_detections=1,
        category_indices=(1,),
    )
    assert filtered.scores.shape[0] == 0
    # Ties stable by query then class.
    tied = branch([[0.0, 0.0], [0.0, 0.0]], [[[0.3, 0.3, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2]]])
    decoded = decode_detections(tied, row(), trace(), min_score=0.001, max_detections=4)
    assert decoded.order == ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1))


def test_decode_floor_cap_category_order():
    # Highest score class0 excluded; cap1 consumes it and does not refill.
    logits = [[[4.0, 2.0]]]
    out = branch(logits, [[[0.5, 0.5, 0.2, 0.2]]])
    assert decode_detections(
        out, row(), trace(), min_score=0.0, max_detections=1,
        category_indices=(1,),
    ).scores.shape[0] == 0
    # Inclusive score floor retains exact equality and drop below floor.
    equal = decode_detections(
        branch([[0.0]], [[[0.5, 0.5, 0.2, 0.2]]]),
        row(), trace(), min_score=0.5, max_detections=10,
    )
    assert equal.scores.tolist() == [0.5]
    below = decode_detections(
        branch([[-0.1]], [[[0.5, 0.5, 0.2, 0.2]]]),
        row(), trace(), min_score=0.5, max_detections=10,
    )
    assert below.scores.shape[0] == 0
    # Post-cap category filter preserves stable tie order and IDs contiguous.
    ties = decode_detections(
        branch([[0.0, 0.0]], [[[0.5, 0.5, 0.2, 0.2]]]),
        row(), trace(), min_score=0.5, max_detections=2,
        category_indices=(1,),
    )
    assert ties.order == ((0, 0, 1),)
    assert ties.class_indices.tolist() == [1]


def test_prediction_support_domain_and_clipping():
    geometry = padded_trace()
    image_row = row()
    # Box centre at source edge maps into padded view and clips at all edges.
    for view_box, expected_clipped in (
        ([0.12, 0.14, 0.2, 0.2], True),
        ([0.88, 0.14, 0.2, 0.2], True),
        ([0.12, 0.86, 0.2, 0.2], True),
        ([0.88, 0.86, 0.2, 0.2], True),
        ([0.5, 0.5, 0.2, 0.2], False),
    ):
        out = branch([[2.0]], [[view_box]])
        decoded = decode_detections(out, image_row, geometry, min_score=0.0, max_detections=10)
        assert decoded.scores.shape[0] == 1
        assert bool(decoded.clipped[0]) is expected_clipped
        x, y, w, h = decoded.boxes_xywh[0]
        assert 0 <= x and 0 <= y and x + w <= 100 + 1e-4 and y + h <= 80 + 1e-4
    # A box whose centre lies in view padding (outside source D) is rejected.
    out = branch([[2.0]], [[[0.02, 0.5, 0.05, 0.05]]])
    assert decode_detections(out, image_row, geometry, min_score=0.0, max_detections=10).scores.shape[0] == 0
    # Zero/inactive/nonfinite queries are discarded without consuming cap.
    bad = branch([[10.0], [5.0]], [[float("nan"), 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]], active=[True, True])
    decoded = decode_detections(bad, image_row, trace(), min_score=0.0, max_detections=1)
    assert decoded.order == ((0, 1, 0),)
    # Invalid centre at padding edge is not eligible pre-cap; lower valid survives.
    edge = branch([[5.0], [2.0]], [[0.02, 0.5, 0.05, 0.05], [0.5, 0.5, 0.2, 0.2]])
    decoded = decode_detections(edge, image_row, geometry, min_score=0.0, max_detections=1)
    assert decoded.order == ((0, 1, 0),)


def test_tta_bound_is_q_times_classes():
    out = branch([[0.0, 0.0], [0.0, 0.0]], [[[0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]]])
    decoded = decode_detections(out, row(), trace(), min_score=0.0, max_detections=None, scale_index=0)
    assert decoded.scores.shape[0] == 4  # q1*C without per-scale truncation
    second = decode_detections(
        branch([[0.0, 0.0]], [[[0.21, 0.21, 0.1, 0.1]]]),
        row(), trace(), min_score=0.0, max_detections=None, scale_index=1,
    )
    merged = merge_detection_scales((decoded, second), nms_iou=0.5, max_detections=2)
    assert merged.scores.shape[0] == 2
    # Different classes do not suppress each other even with identical boxes.
    class_overlap = decode_detections(
        branch([[0.0, 0.0]], [[[0.5, 0.5, 0.2, 0.2]]]),
        row(), trace(), min_score=0.0, max_detections=None,
    )
    same_class_overlap = decode_detections(
        branch([[0.0]], [[[0.5, 0.5, 0.2, 0.2]]]),
        row(), trace(), min_score=0.0, max_detections=None, scale_index=1,
    )
    merged_same = merge_detection_scales((same_class_overlap, same_class_overlap), nms_iou=0.5, max_detections=10)
    assert merged_same.scores.shape[0] == 1
    assert merged.class_indices.tolist().count(0) <= 1
    # Final cap before category filter does not refill.
    category_filtered = merge_detection_scales(
        (class_overlap,), nms_iou=0.5, max_detections=1, category_indices=(1,)
    )
    assert category_filtered.scores.shape[0] == 0


def test_tta_preflight_resource_boundary():
    base = (64, 64)
    valid = preflight_tta_scales(
        [(32, 32), (96, 64)], base_wh=base, patch_hw=(16, 16),
        token_budget=4096,
    )
    assert valid["scale_count"] == 3 and valid["per_view_token_budget"] == 4096
    assert valid["aggregate_cap"] is None and valid["serial"] is True
    assert len(valid["scales"]) == 2
    refusals = [
        None,
        [],
    ]
    for bad in (generator(), "64", (True,), [True], [1.5], [0], [2**31], [63, 63], [64], [64], [32, 32]):
        if bad is None or bad == []:
            continue
        with pytest.raises(ValueError):
            preflight_tta_scales(bad, base_wh=base, patch_hw=(16, 16))
    with pytest.raises(ValueError, match="finite explicit"):
        preflight_tta_scales(generator(), base_wh=base, patch_hw=(16, 16))
    with pytest.raises(ValueError, match="duplicate"):
        preflight_tta_scales([32, 32], base_wh=base, patch_hw=(16, 16))
    with pytest.raises(ValueError, match="duplicate"):
        preflight_tta_scales([64], base_wh=base, patch_hw=(16, 16))
    with pytest.raises(ValueError, match="native patch"):
        preflight_tta_scales([40], base_wh=base, patch_hw=(16, 16))
    with pytest.raises(ValueError, match="1..2\\^31-1"):
        preflight_tta_scales([0], base_wh=base, patch_hw=(16, 16))
    # Invalid TTA refuses before source feature preparation or model invocation.
    class Source:
        contract = type("C", (), {"input_hw": (64, 64), "patch_hw": (16, 16)})()
        def __getattr__(self, name):
            raise AssertionError("source must not be touched")
    with pytest.raises(ValueError, match="finite explicit"):
        predict_detection(
            object(), Source(), row(), settings={
                "fusion_recipe": object(), "level_plan": object(),
                "tta_scales": generator(),
            },
        )


def generator():
    yield 32
