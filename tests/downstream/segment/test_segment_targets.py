"""Original-space semantic truth and supervised-view replay."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from otuformer.downstream.segment.inputs import load_supervision
from otuformer.downstream.segment.records import ClassSchema, SegmentRow
from otuformer.downstream.segment.targets import build_supervised_view, build_truth
from otuformer.vision.geometry import build_eval_view

from tests.downstream.segment.support.fixtures import (
    annotation,
    coco_source,
    image_entry,
    polygon,
    write_csv,
    write_image,
    write_json,
    write_void,
)

SCHEMA = ClassSchema.build(("Head", "Pronotum"), (7, 9))


def _row(annotations, *, size=(16, 12), void=None, image_sha="a" * 64) -> SegmentRow:
    return SegmentRow(
        image_key="a.png",
        width=size[0],
        height=size[1],
        image_sha256=image_sha,
        image_snapshot=None,
        metadata={},
        annotations=tuple(annotations),
        void_snapshot=void,
    )


def test_same_class_union_selected_negative_and_cross_class_conflict():
    annotations = [
        # Two Head polygons: their union is one class region.
        annotation(1, 1, 7, [polygon(1, 1, 5, 5)], bbox=(1, 1, 4, 4)),
        annotation(2, 1, 7, [polygon(4, 4, 8, 8)], bbox=(4, 4, 4, 4)),
        # Pronotum overlaps the second Head polygon: the overlap is ignore.
        annotation(3, 1, 9, [polygon(6, 6, 10, 10)], bbox=(6, 6, 4, 4)),
    ]
    truth = build_truth(_row(annotations), SCHEMA)
    assert truth.labels[2, 2] == 1  # Head
    assert truth.labels[8, 8] == 2  # Pronotum
    assert truth.labels[0, 0] == 0  # selected-class negative stays background
    assert truth.eligible[8, 8]
    assert not truth.eligible[7, 7]  # Head/Pronotum overlap is ignore
    assert truth.eligible[0, 0]
    assert truth.instances and len(truth.instances) == 3


def test_unselected_classes_are_background_and_crowd_is_ignored():
    annotations = [
        annotation(1, 1, 7, [polygon(1, 1, 5, 5)], bbox=(1, 1, 4, 4)),
        annotation(2, 1, 99, [polygon(10, 6, 16, 12)], bbox=(10, 6, 6, 6)),
        annotation(3, 1, 7, [polygon(0, 6, 4, 12)], bbox=(0, 6, 4, 6), iscrowd=1),
    ]
    schema = ClassSchema.build(("Head",), (7,))
    truth = build_truth(_row(annotations), schema)
    assert truth.labels[8, 12] == 0  # unselected annotation -> non-target background
    assert truth.eligible[8, 12]
    assert not truth.eligible[8, 1]  # crowd pixels are excluded
    assert truth.labels[2, 2] == 1


def test_void_wins_and_alpha_is_not_a_void_source(tmp_path):
    image = write_image(tmp_path / "images" / "a.png", size=(16, 12), mode="RGBA")
    assert image.exists()
    void = write_void(tmp_path / "void" / "a.png", 16, 12, (0, 0, 4, 4))
    coco = write_json(
        tmp_path / "coco.json",
        coco_source(
            [image_entry(1, "a.png", 16, 12)],
            [annotation(1, 1, 7, [polygon(0, 0, 8, 8)], bbox=(0, 0, 8, 8))],
        ),
    )
    selection = write_csv(
        tmp_path / "sel.csv",
        ["image", "void_mask", "annotation_status"],
        [["a.png", "void/a.png", "complete"]],
    )
    result = load_supervision(
        selection, coco_instances=coco, image_root=tmp_path / "images"
    )
    row = result.rows[0]
    assert row.void_snapshot is not None
    truth = build_truth(row, result.schema)
    assert not truth.eligible[1, 1]  # void override
    assert truth.eligible[9, 9]  # transparent/opaque alpha is not void
    assert truth.labels[1, 1] == 1

    # The same row without a void keeps the annotated pixel eligible.
    plain = write_csv(
        tmp_path / "plain.csv",
        ["image", "annotation_status"],
        [["a.png", "complete"]],
    )
    plain_result = load_supervision(
        plain, coco_instances=coco, image_root=tmp_path / "images"
    )
    plain_truth = build_truth(plain_result.rows[0], plain_result.schema)
    assert plain_truth.eligible[1, 1]
    assert plain_truth.identity != truth.identity
    assert void.is_file()


def test_supervised_view_never_turns_padding_into_background():
    labels = np.zeros((12, 16), dtype=np.int32)
    labels[2:6, 2:6] = 1
    eligible = np.ones((12, 16), dtype=bool)
    truth = build_truth(
        _row([annotation(1, 1, 7, [polygon(2, 2, 6, 6)], bbox=(2, 2, 4, 4))]),
        ClassSchema.build(("Head",), (7,)),
    )
    assert (truth.labels[2:6, 2:6] == 1).all()

    image = Image.new("RGB", (16, 12))
    _, trace = build_eval_view(image, name="whole-specimen-pad", size=16)
    view_labels, view_eligible = build_supervised_view(truth, trace)
    supervised = view_eligible.numpy()
    kept = view_labels.numpy()
    # Pad rows of the transformed view have no target at all (2 above 12 rows).
    assert not supervised[:2].any()
    assert supervised[2:].any()
    assert kept[supervised].max() == 1
    assert set(np.unique(kept[supervised])).issubset({0, 1})
    assert eligible.any()
