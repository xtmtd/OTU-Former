"""Detection selections: declared bbox truth, strict paths and complete coverage."""

from __future__ import annotations

import numpy as np
import pytest

from otuformer.downstream.detect.inputs import (
    DetectionInputError,
    load_detection_selection,
    validate_disjoint_detection_selections,
)
from otuformer.downstream.detect.records import CategoryMap

from .support import annotation, coco_source, image_entry, write_csv, write_image, write_json


def _inputs(tmp_path, *, annotations=None, images=None, rows=None, categories=None, header=None):
    root = tmp_path / "images"
    write_image(root / "a.png", size=(80, 90))
    images = images or [image_entry(1, "a.png", 80, 90)]
    if annotations is None:
        annotations = [annotation(1, 1, 7, (10, 20, 30, 40))]
    coco = write_json(tmp_path / "instances.json", coco_source(images, annotations, categories))
    if header is None:
        header = ["image", "annotation_status", "confirmed_empty"]
    if rows is None:
        rows = [["a.png", "complete", "false"]]
    selection = write_csv(tmp_path / "selection.csv", header, rows)
    return root, coco, selection


def test_bbox_is_not_replaced_by_segmentation(tmp_path):
    root, coco, selection = _inputs(
        tmp_path,
        annotations=[
            annotation(
                1,
                1,
                7,
                (10, 20, 30, 40),
                segmentation=[[55, 60, 70, 60, 70, 80]],
                area=150.0,
            )
        ],
    )
    result = load_detection_selection(
        selection, coco_instances=coco, image_root=root, annotations_complete=True
    )
    assert result.rows[0].annotations[0]["bbox"] == [10, 20, 30, 40]
    assert result.categories == CategoryMap(("Head", "Pronotum"), (7, 9))


def test_completeness_and_missing_image_records(tmp_path):
    root, coco, selection = _inputs(tmp_path, annotations=[])
    with pytest.raises(DetectionInputError, match="confirmed_empty"):
        load_detection_selection(
            selection, coco_instances=coco, image_root=root, annotations_complete=True
        )

    confirmed = write_csv(
        tmp_path / "confirmed.csv",
        ["image", "annotation_status", "confirmed_empty"],
        [["a.png", "complete", "true"]],
    )
    negative = load_detection_selection(
        confirmed, coco_instances=coco, image_root=root
    )
    assert negative.rows[0].annotations == ()
    assert negative.rows[0].image_snapshot is not None

    # No image bytes at all: evaluation may still load truth by COCO identity.
    truth_only = load_detection_selection(
        confirmed, coco_instances=coco, image_root=None
    )
    assert truth_only.rows[0].path is None
    assert truth_only.rows[0].width == 80
    assert truth_only.rows[0].image_sha256 == ""

    unconfirmed = write_csv(tmp_path / "unconfirmed.csv", ["image"], [["a.png"]])
    with pytest.raises(DetectionInputError, match="annotation_status|complete"):
        load_detection_selection(
            unconfirmed, coco_instances=coco, image_root=root
        )
    partial = write_csv(
        tmp_path / "partial.csv",
        ["image", "annotation_status"],
        [["a.png", "partial"]],
    )
    with pytest.raises(DetectionInputError, match="partial"):
        load_detection_selection(
            partial,
            coco_instances=coco,
            image_root=root,
            annotations_complete=True,
        )

    only_other_category = _inputs(
        tmp_path / "other",
        annotations=[annotation(1, 1, 9, (1, 2, 3, 4))],
    )
    unselected = load_detection_selection(
        only_other_category[2],
        coco_instances=only_other_category[1],
        image_root=only_other_category[0],
        categories=("Head",),
    )
    assert unselected.categories == CategoryMap(("Head",), (7,))
    assert unselected.rows[0].annotations  # source truth is retained verbatim

    contradictory = write_csv(
        tmp_path / "contradictory.csv",
        ["image", "annotation_status", "confirmed_empty"],
        [["a.png", "complete", "true"]],
    )
    with pytest.raises(DetectionInputError, match="confirmed empty"):
        load_detection_selection(
            contradictory,
            coco_instances=_inputs(tmp_path / "with-object")[1],
            image_root=_inputs(tmp_path / "with-object")[0],
        )

    missing = write_csv(tmp_path / "missing.csv", ["image"], [["b.png"]])
    write_image(root / "b.png", size=(80, 90))
    with pytest.raises(DetectionInputError, match="no annotation record"):
        load_detection_selection(missing, coco_instances=coco, image_root=root)


def test_geometry_transforms_bbox_and_ignore_together(tmp_path):
    from otuformer.downstream.detect.targets import build_detection_target
    from otuformer.vision.geometry import GeometryOp, trace_operations

    root = tmp_path / "images"
    write_image(root / "a.png", size=(16, 12))
    coco = write_json(
        tmp_path / "instances.json",
        coco_source(
            [image_entry(1, "a.png", 16, 12)],
            [
                annotation(1, 1, 7, (2, 3, 4, 2)),
                annotation(2, 1, 7, (10, 1, 2, 4), iscrowd=1, segmentation=[[10, 1, 12, 1, 12, 5, 10, 5]]),
                annotation(3, 1, 9, (1, 1, 1, 1), ignore=1, segmentation=[[1, 1, 2, 1, 2, 2, 1, 2]]),
            ],
        ),
    )
    selection = write_csv(tmp_path / "selection.csv", ["image"], [["a.png"]])
    loaded = load_detection_selection(
        selection, coco_instances=coco, image_root=root, annotations_complete=True
    )
    trace = trace_operations(
        (16, 12),
        [GeometryOp("hflip", {"from_wh": [16, 12], "canvas_wh": [16, 12]})],
    )
    target = build_detection_target(loaded.rows[0], loaded.categories, trace)
    assert target.labels.tolist() == [0]
    assert target.annotation_ids == (1,)
    np.testing.assert_allclose(
        target.boxes.numpy(),
        [[12 / 16, 4 / 12, 4 / 16, 2 / 12]],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        target.ignore_boxes.numpy(),
        [[4 / 16, 1 / 12, 6 / 16, 5 / 12], [14 / 16, 1 / 12, 15 / 16, 2 / 12]],
        atol=1e-6,
    )
    assert target.ignore_boxes.dtype.is_floating_point
    assert target.boxes.dtype == __import__("torch").float32


def test_requested_order_categories_ids_and_duplicate_selection(tmp_path):
    root = tmp_path / "images"
    write_image(root / "b.png", size=(16, 12))
    write_image(root / "a.png", size=(16, 12))
    coco = write_json(
        tmp_path / "coco.json",
        coco_source(
            [image_entry(5, "b.png", 16, 12), image_entry(2, "a.png", 16, 12)],
            [
                annotation(1, 5, 9, (1, 1, 4, 4)),
                annotation(2, 2, 7, (2, 2, 4, 4)),
            ],
            categories=[
                {"id": 9, "name": "Head"},
                {"id": 7, "name": "Pronotum"},
                {"id": 11, "name": "Elytron"},
            ],
        ),
    )
    selection = write_csv(
        tmp_path / "sel.csv",
        ["id", "image", "coco_image_id", "annotation_status"],
        [
            ["sample-b", "b.png", "5", "complete"],
            ["sample-a", "a.png", "2", "complete"],
        ],
    )
    result = load_detection_selection(
        selection,
        coco_instances=coco,
        image_root=root,
        categories=("Head", "Head", "Pronotum"),
    )
    assert [row.image_key for row in result.rows] == ["sample-b", "sample-a"]
    assert [row.image_ref for row in result.rows] == ["b.png", "a.png"]
    assert [row.coco_image_id for row in result.rows] == [5, 2]
    assert result.categories == CategoryMap(("Head", "Pronotum"), (9, 7))

    bad_id = write_csv(
        tmp_path / "bad-id.csv",
        ["image", "coco_image_id"],
        [["a.png", "5"]],
    )
    with pytest.raises(DetectionInputError, match="coco_image_id"):
        load_detection_selection(
            bad_id, coco_instances=coco, image_root=root, annotations_complete=True
        )

    duplicate = write_csv(
        tmp_path / "duplicate.csv",
        ["image"],
        [["a.png"], ["a.png"]],
    )
    with pytest.raises(DetectionInputError, match="more than once"):
        load_detection_selection(
            duplicate, coco_instances=coco, image_root=root, annotations_complete=True
        )

    ambiguous = write_json(
        tmp_path / "ambiguous.json",
        coco_source(
            [image_entry(2, "a.png", 16, 12)],
            [],
            categories=[{"id": 3, "name": "Head"}, {"id": 4, "name": "Head"}],
        ),
    )
    with pytest.raises(DetectionInputError, match="ambiguous"):
        load_detection_selection(
            selection, coco_instances=ambiguous, image_root=root, categories=("Head",)
        )

    with pytest.raises(DetectionInputError, match="not in the COCO"):
        load_detection_selection(
            selection, coco_instances=coco, image_root=root, categories=("Leg",)
        )


@pytest.mark.parametrize(
    ("bbox", "ignore", "code"),
    [
        ((1, 1, 0, 4), None, "nonpositive_bbox"),
        ((1, 1, 4, -2), None, "nonpositive_bbox"),
        ((70, 1, 20, 4), None, "bbox_out_of_bounds"),
        ((1, 1, 4, 4), 2, "unsupported_ignore"),
    ],
)
def test_invalid_declared_boxes_and_ignore_markers_fail(tmp_path, bbox, ignore, code):
    extra = {} if ignore is None else {"ignore": ignore}
    root, coco, selection = _inputs(
        tmp_path,
        images=[image_entry(1, "a.png", 80, 90)],
        annotations=[annotation(1, 1, 7, bbox, **extra)],
    )
    with pytest.raises(DetectionInputError) as raised:
        load_detection_selection(
            selection, coco_instances=coco, image_root=root
        )
    assert raised.value.code in {code, "invalid_coco_source"}


def test_empty_category_map_rejected():
    with pytest.raises(ValueError, match="at least one"):
        CategoryMap((), ())
    with pytest.raises(ValueError, match="at least one"):
        CategoryMap.from_json({"names": [], "source_ids": []})


def test_group_metadata_and_disjoint_selections(tmp_path):
    root = tmp_path / "images"
    write_image(root / "a.png", size=(16, 12), color=(20, 40, 60))
    write_image(root / "b.png", size=(16, 12), color=(30, 50, 70))
    coco = write_json(
        tmp_path / "coco.json",
        coco_source(
            [image_entry(1, "a.png", 16, 12), image_entry(2, "b.png", 16, 12)],
            [],
        ),
    )
    train_csv = write_csv(
        tmp_path / "train.csv",
        ["image", "annotation_status", "confirmed_empty", "specimen"],
        [["a.png", "complete", "true", "g1"]],
    )
    val_csv = write_csv(
        tmp_path / "val.csv",
        ["image", "annotation_status", "confirmed_empty", "specimen"],
        [["b.png", "complete", "true", "g2"]],
    )
    train = load_detection_selection(
        train_csv, coco_instances=coco, image_root=root, group_column="specimen"
    )
    val = load_detection_selection(
        val_csv, coco_instances=coco, image_root=root, group_column="specimen"
    )
    assert train.identity["rows"][0]["group"] == "g1"
    validate_disjoint_detection_selections(train, val)

    with pytest.raises(DetectionInputError, match="group column"):
        load_detection_selection(
            train_csv, coco_instances=coco, image_root=root, group_column="missing"
        )
    empty_group = write_csv(
        tmp_path / "empty-group.csv",
        ["image", "annotation_status", "confirmed_empty", "specimen"],
        [["a.png", "complete", "true", ""]],
    )
    with pytest.raises(DetectionInputError, match="empty"):
        load_detection_selection(
            empty_group, coco_instances=coco, image_root=root, group_column="specimen"
        )

    with pytest.raises(ValueError, match="share image key"):
        validate_disjoint_detection_selections(train, train)

    write_image(root / "c.png", size=(16, 12), color=(20, 40, 60))
    coco_with_c = write_json(
        tmp_path / "coco-with-c.json",
        coco_source(
            [
                image_entry(1, "a.png", 16, 12),
                image_entry(2, "b.png", 16, 12),
                image_entry(3, "c.png", 16, 12),
            ],
            [],
        ),
    )
    same_content = load_detection_selection(
        write_csv(
            tmp_path / "same-content.csv",
            ["image", "annotation_status", "confirmed_empty", "specimen"],
            [["c.png", "complete", "true", "g3"]],
        ),
        coco_instances=coco_with_c,
        image_root=root,
    )
    # c.png is identical bytes to a.png; the selection key differs.
    with pytest.raises(ValueError, match="content"):
        validate_disjoint_detection_selections(train, same_content)

    overlapping_group = load_detection_selection(
        write_csv(
            tmp_path / "group.csv",
            ["image", "annotation_status", "confirmed_empty", "specimen"],
            [["b.png", "complete", "true", "g1"]],
        ),
        coco_instances=coco,
        image_root=root,
        group_column="specimen",
    )
    with pytest.raises(ValueError, match="groups overlap"):
        validate_disjoint_detection_selections(train, overlapping_group)

    other_category = write_json(
        tmp_path / "other-category.json",
        coco_source(
            [image_entry(1, "a.png", 16, 12), image_entry(2, "b.png", 16, 12)],
            [],
            categories=[{"id": 11, "name": "Elytron"}],
        ),
    )
    val_other = load_detection_selection(
        val_csv, coco_instances=other_category, image_root=root
    )
    with pytest.raises(ValueError, match="different class"):
        validate_disjoint_detection_selections(train, val_other)
