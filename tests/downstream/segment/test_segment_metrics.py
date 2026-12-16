"""Pure pixel metrics: accumulation, N/A rules and dense limits."""

from __future__ import annotations

import numpy as np
import pytest

from otuformer.downstream.segment.metrics import (
    DENSE_CLASS_LIMIT,
    pixel_confusion,
    preflight_dense_metrics,
    summarize_confusion,
)


def test_boundary_surface_can_skip_hd95_without_changing_counts(monkeypatch):
    from otuformer.downstream.segment import metrics

    truth = np.zeros((8, 8), dtype=np.int32)
    truth[1:6, 1:6] = 1
    predicted = np.roll(truth, 1, axis=1)
    valid = np.ones_like(truth, dtype=bool)
    reference = metrics.boundary_surface(truth, predicted, valid, class_count=2, band_px=1)
    assert reference[1]["hd95_px"] > 0

    def forbidden(*args):
        raise AssertionError("HD95 must not run")

    monkeypatch.setattr(metrics, "hd95", forbidden)
    actual = metrics.boundary_surface(
        truth, predicted, valid, class_count=2, band_px=1, include_hd95=False
    )
    assert actual == {1: {**reference[1], "hd95_px": None}}


def test_training_validation_skips_hd95_and_preserves_metrics(tmp_path, monkeypatch):
    import torch
    from otuformer.downstream.segment import head
    from otuformer.downstream.segment.inputs import load_supervision
    from tests.downstream.segment.support.segment_head import _FakeSource, _training_fixture

    root, coco, train_csv, val_csv = _training_fixture(tmp_path)
    val = load_supervision(val_csv, coco_instances=coco, image_root=root)
    source = _FakeSource()
    from otuformer.downstream.segment.model import build_segment_model
    from otuformer.vision.spatial_fusion import resolve_spatial_fusion
    torch.manual_seed(0)
    model = build_segment_model(
        resolve_spatial_fusion(
            ("blocks.11",), (8,), kind="single-stage", aggregation=None
        ),
        val.schema.class_count,
        arch="linear",
        upsample=1,
        device=torch.device("cpu"),
    )
    original = head.boundary_surface
    def full_surface(*args, **kwargs):
        kwargs["include_hd95"] = True
        return original(*args, **kwargs)
    monkeypatch.setattr(head, "boundary_surface", full_surface)
    reference = head._validate(source, model, val.rows, val.schema, val.schema.class_count)
    monkeypatch.setattr(head, "boundary_surface", original)

    def forbidden(*args):
        raise AssertionError("training computed unused HD95")

    monkeypatch.setattr("otuformer.downstream.segment.metrics.hd95", forbidden)
    assert head._validate(source, model, val.rows, val.schema, val.schema.class_count) == reference


def test_reference_confusion_and_foreground_means():
    counts = pixel_confusion(
        np.array([[0, 1, 2]]),
        np.array([[0, 1, 0]]),
        np.ones((1, 3), dtype=bool),
        class_count=3,
    )
    assert counts.tolist() == [[1, 0, 0], [0, 1, 0], [1, 0, 0]]
    result = summarize_confusion(counts)
    assert result["foreground_miou"] == 0.5
    assert result["foreground_mdice"] == 0.5
    assert result["pixel_accuracy"] == pytest.approx(2 / 3)


def test_split_accumulation_absent_and_one_empty_rules():
    truth = np.array([[1, 1], [2, 2]])
    predicted = np.array([[1, 0], [2, 2]])
    first = pixel_confusion(truth, predicted, np.ones((2, 2), dtype=bool), class_count=3)
    # Rebatching the split must not change the aggregate confusion or its means.
    left = pixel_confusion(truth[:1], predicted[:1], np.ones((1, 2), dtype=bool), class_count=3)
    right = pixel_confusion(truth[1:], predicted[1:], np.ones((1, 2), dtype=bool), class_count=3)
    assert np.array_equal(first, left + right)
    summary = summarize_confusion(first)
    classes = {entry["class_id"]: entry for entry in summary["per_class"]}
    assert classes[1]["iou"] == pytest.approx(1 / 2)
    assert classes[2]["iou"] == 1.0
    assert summary["foreground_miou"] == pytest.approx(0.75)

    # Truth and prediction both empty for a class: N/A, omitted from the mean.
    counts = pixel_confusion(
        np.array([[1, 0], [0, 1]]),
        np.array([[1, 0], [0, 1]]),
        np.ones((2, 2), dtype=bool),
        class_count=3,
    )
    summary = summarize_confusion(counts)
    assert summary["per_class"][2]["iou"] is None
    assert summary["foreground_classes_scored"] == 1

    # Exactly one empty scores zero, not N/A.
    counts = pixel_confusion(
        np.zeros((2, 2), dtype=int),
        np.full((2, 2), 2),
        np.ones((2, 2), dtype=bool),
        class_count=3,
    )
    summary = summarize_confusion(counts)
    assert summary["per_class"][2]["iou"] == 0.0
    assert summary["foreground_miou"] == 0.0


def test_rare_missed_class_does_not_disappear_in_a_mean():
    truth = np.array([[1, 1, 2]])
    predicted = np.array([[1, 1, 0]])
    counts = pixel_confusion(
        truth, predicted, np.ones((1, 3), dtype=bool), class_count=3
    )
    summary = summarize_confusion(counts)
    classes = {entry["class_id"]: entry for entry in summary["per_class"]}
    assert classes[2]["dice"] == 0.0
    assert summary["foreground_mdice"] == pytest.approx(0.5)


def test_no_eligible_foreground_class_is_na_not_one():
    counts = pixel_confusion(
        np.zeros((2, 2), dtype=int),
        np.zeros((2, 2), dtype=int),
        np.ones((2, 2), dtype=bool),
        class_count=3,
    )
    summary = summarize_confusion(counts)
    assert summary["foreground_miou"] is None
    assert summary["foreground_mdice"] is None


@pytest.mark.parametrize(
    "dtype, class_count, value",
    [
        (np.uint8, 17, 16),
        (np.uint16, 257, 256),
    ],
)
def test_wide_ids_land_on_the_diagonal(dtype, class_count, value):
    truth = np.full((2, 2), value, dtype=dtype)
    predicted = np.full((2, 2), value, dtype=dtype)
    counts = pixel_confusion(
        truth, predicted, np.ones((2, 2), dtype=bool), class_count=class_count
    )
    assert counts[value, value] == 4
    assert counts.sum() == 4
    assert int(np.trace(counts)) == 4


def test_dense_guard_refuses_before_allocation():
    preflight_dense_metrics(1024)
    for count in (1025, 65536):
        with pytest.raises(ValueError, match="dense segmentation metrics refused"):
            preflight_dense_metrics(count)
    with pytest.raises(ValueError, match="dense segmentation metrics refused"):
        pixel_confusion(
            np.zeros((1, 1), dtype=int),
            np.zeros((1, 1), dtype=int),
            np.ones((1, 1), dtype=bool),
            class_count=DENSE_CLASS_LIMIT + 1,
        )


def test_eligibility_is_required_and_ids_are_validated():
    with pytest.raises(ValueError, match="Boolean"):
        pixel_confusion(
            np.zeros((1, 1), dtype=int),
            np.zeros((1, 1), dtype=int),
            np.ones((1, 1), dtype=int),
            class_count=2,
        )
    with pytest.raises(ValueError, match="truth ids"):
        pixel_confusion(
            np.array([[3]]),
            np.array([[0]]),
            np.ones((1, 1), dtype=bool),
            class_count=2,
        )
