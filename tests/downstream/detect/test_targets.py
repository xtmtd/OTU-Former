"""Geometry-bound detection targets and source-domain box mapping."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from otuformer.downstream.detect.inputs import load_detection_selection
from otuformer.downstream.detect.targets import (
    build_detection_target,
    map_detection_box_to_source,
    validate_detection_support_domain,
)
from otuformer.vision.geometry import (
    GeometryOp,
    GeometryTrace,
    content_validity,
    map_points,
    trace_operations,
)

from .support import annotation, coco_source, image_entry, write_csv, write_image, write_json


def _loaded(
    tmp_path,
    annotations,
    *,
    images=None,
    categories=None,
    selected_categories=(),
    image_size=(16, 12),
):
    root = tmp_path / "images"
    write_image(root / "a.png", size=image_size)
    images = images or [image_entry(1, "a.png", image_size[0], image_size[1])]
    coco = write_json(tmp_path / "instances.json", coco_source(images, annotations, categories))
    selection = write_csv(tmp_path / "selection.csv", ["image"], [["a.png"]])
    return load_detection_selection(
        selection,
        coco_instances=coco,
        image_root=root,
        categories=selected_categories,
        annotations_complete=True,
    )


def _identity_trace(width=16, height=12):
    matrix = np.eye(3, dtype=np.float64)
    return GeometryTrace(
        source_wh=(width, height),
        view_wh=(width, height),
        operations=(),
        source_to_view=matrix,
        view_to_source=matrix,
    )


def _pad_trace():
    return trace_operations(
        (16, 12),
        [
            GeometryOp(
                "pad",
                {
                    "from_wh": [16, 12],
                    "canvas_wh": [24, 16],
                    "offset": [4, 2],
                },
            )
        ],
    )


def test_bbox_is_not_replaced_by_segmentation(tmp_path):
    loaded = _loaded(
        tmp_path,
        [
            annotation(
                1,
                1,
                7,
                (10, 20, 30, 40),
                segmentation=[[55, 60, 70, 60, 70, 80]],
                area=150.0,
            )
        ],
        images=[image_entry(1, "a.png", 80, 90)],
        image_size=(80, 90),
    )
    row = loaded.rows[0]
    trace = _identity_trace(80, 90)
    target = build_detection_target(row, loaded.categories, trace)
    assert target.annotation_ids == (1,)
    assert target.labels.tolist() == [0]
    np.testing.assert_allclose(
        target.boxes.numpy(),
        [[25 / 80, 40 / 90, 30 / 80, 40 / 90]],
        atol=1e-6,
    )


def test_unselected_crowd_and_ignored_truth_remain_ignore_geometry(tmp_path):
    loaded = _loaded(
        tmp_path,
        [
            annotation(3, 1, 9, (6, 1, 2, 2)),
            annotation(1, 1, 9, (1, 1, 4, 4), iscrowd=1, segmentation=[[1, 1, 5, 1, 5, 5, 1, 5]]),
            annotation(2, 1, 9, (2, 2, 2, 2), ignore=1),
        ],
        selected_categories=("Head",),
    )
    trace = _identity_trace()
    target = build_detection_target(loaded.rows[0], loaded.categories, trace)
    assert target.labels.numel() == 0
    assert target.boxes.shape == (0, 4)
    assert target.annotation_ids == ()
    assert target.ignore_boxes.shape == (2, 4)
    np.testing.assert_allclose(
        target.ignore_boxes.numpy(),
        [[1 / 16, 1 / 12, 5 / 16, 5 / 12], [2 / 16, 2 / 12, 4 / 16, 4 / 12]],
        atol=1e-6,
    )


def test_target_empty_and_nonfinite_inputs(tmp_path):
    loaded = _loaded(
        tmp_path,
        [annotation(1, 1, 7, (1, 2, 4, 3))],
    )
    trace = _identity_trace()
    target = build_detection_target(loaded.rows[0], loaded.categories, trace)
    assert target.boxes.shape == (1, 4)
    assert target.boxes.dtype == torch.float32
    assert target.labels.dtype == torch.int64
    assert target.ignore_boxes.shape == (0, 4)
    assert target.ignore_boxes.dtype == torch.float32

    bad_annotation = dict(loaded.rows[0].annotations[0])
    bad_annotation["bbox"] = [1.0, 2.0, float("nan"), 3.0]
    bad_row = replace(loaded.rows[0], annotations=(bad_annotation,))
    with pytest.raises(ValueError, match="finite"):
        build_detection_target(bad_row, loaded.categories, trace)

    wrong_source = _identity_trace(17, 12)
    with pytest.raises(ValueError, match="source size"):
        build_detection_target(loaded.rows[0], loaded.categories, wrong_source)


def test_bbox_roundtrip_pad_flip_edges(tmp_path):
    trace = _pad_trace()
    assert validate_detection_support_domain(trace)
    # Fractional source edges round-trip exactly through resize/pad geometry.
    corners = np.array([[0.25, 0.5], [4.0, 0.5], [4.0, 2.75], [0.25, 2.75]])
    view = map_points(trace, corners)
    back = map_points(trace, view, inverse=True)
    np.testing.assert_allclose(back, corners, atol=1e-9)
    flipped = trace_operations(
        (16, 12),
        [GeometryOp("hflip", {"from_wh": [16, 12], "canvas_wh": [16, 12]})],
    )
    assert validate_detection_support_domain(flipped)
    np.testing.assert_allclose(
        map_points(flipped, corners), [[15.75, 0.5], [12.0, 0.5], [12.0, 2.75], [15.75, 2.75]], atol=1e-9
    )
    # Map a view box that crosses the source edge into padding: retained area
    # is positive and the source-space box is clipped and flagged.
    box_xywh, clipped = map_detection_box_to_source(
        (4.0, 3.0, 4.0, 4.0), trace
    )
    assert clipped is True
    np.testing.assert_allclose(box_xywh, (0.0, 0.0, 2.0, 3.0), atol=1e-9)
    # A box wholly in padding has its centre outside the source rectangle.
    assert map_detection_box_to_source((1.0, 1.0, 2.0, 2.0), trace) is None
    # Inclusive source-edge centres remain eligible.
    edge_box, edge_clipped = map_detection_box_to_source(
        (4.0, 3.0, 2.0, 2.0), trace
    )
    assert edge_clipped is True
    np.testing.assert_allclose(edge_box, (0.0, 0.0, 1.0, 2.0), atol=1e-9)
    # Fractional source box maps to source coordinates and is not clipped.
    src_box, src_clipped = map_detection_box_to_source(
        (6.125, 3.625, 3.75, 2.25), trace
    )
    assert src_clipped is False
    np.testing.assert_allclose(src_box, (0.25, 0.5, 3.75, 2.25), atol=1e-9)


def test_image_support_is_source_rectangle(tmp_path):
    trace = _pad_trace()
    assert validate_detection_support_domain(trace)
    # Padding is outside feature validity but the source domain is still the
    # complete image rectangle; feature holes are token metadata, not box cuts.
    valid = content_validity(trace)
    assert valid.shape == (16, 24)
    assert valid[0, 0] == 0 and valid[4, 4] == 1
    source_box, clipped = map_detection_box_to_source((6.125, 3.625, 3.75, 2.25), trace)
    assert clipped is False
    assert source_box[2] > 0 and source_box[3] > 0

    crop = trace_operations(
        (16, 12),
        [
            GeometryOp(
                "crop",
                {
                    "from_wh": [16, 12],
                    "canvas_wh": [10, 8],
                    "left": 3,
                    "top": 2,
                    "width": 10,
                    "height": 8,
                },
            )
        ],
    )
    with pytest.raises(ValueError, match="support domain|crop"):
        validate_detection_support_domain(crop)
    loaded = _loaded(
        tmp_path,
        [annotation(1, 1, 7, (1, 1, 2, 2))],
    )
    with pytest.raises(ValueError, match="support domain|crop"):
        build_detection_target(loaded.rows[0], loaded.categories, crop)
