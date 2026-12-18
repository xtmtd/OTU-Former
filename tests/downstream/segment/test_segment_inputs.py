"""Segment selections: strict identities, completeness, void and inventory."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from otuformer.downstream.segment.inputs import (
    SegmentInputError,
    load_prediction_inventory,
    load_supervision,
)
from otuformer.downstream.segment.records import ClassSchema

from tests.downstream.segment.support.fixtures import (
    annotation,
    coco_source,
    image_entry,
    polygon,
    rle_mask,
    write_csv,
    write_image,
    write_json,
    write_void,
)


def _supervised(tmp_path, *, rows=None, annotations=None, categories=None, **kwargs):
    root = write_image(tmp_path / "images" / "a.png", size=(16, 12))
    images = [image_entry(1, "a.png", 16, 12)]
    annotations = (
        [annotation(1, 1, 7, [polygon(2, 2, 10, 10)], bbox=(2, 2, 8, 8), area=64)]
        if annotations is None
        else annotations
    )
    coco = write_json(
        tmp_path / "coco.json",
        coco_source(images, annotations, categories=categories),
    )
    if rows is None:
        rows = [["a.png", "", "complete", "false"]]
    selection = write_csv(
        tmp_path / "selection.csv",
        ["image", "void_mask", "annotation_status", "confirmed_empty"],
        rows,
    )
    return root.parent, selection, coco, kwargs


def test_exact_category_names_and_mapping(tmp_path):
    images_dir, selection, coco, _ = _supervised(tmp_path, categories=[
        {"id": 9, "name": "Pronotum"},
        {"id": 7, "name": "Head"},
    ])
    result = load_supervision(
        selection,
        coco_instances=coco,
        image_root=images_dir,
        categories=("Pronotum",),
    )
    assert result.schema == ClassSchema.build(("Pronotum",), (9,))
    assert result.rows[0].annotations
    with pytest.raises(SegmentInputError, match="not in the COCO"):
        load_supervision(
            selection,
            coco_instances=coco,
            image_root=images_dir,
            categories=("Elytron",),
        )
    ambiguous = write_json(
        tmp_path / "ambiguous.json",
        coco_source(
            [image_entry(1, "a.png", 16, 12)],
            [],
            categories=[{"id": 3, "name": "Head"}, {"id": 4, "name": "Head"}],
        ),
    )
    with pytest.raises(SegmentInputError, match="ambiguous"):
        load_supervision(
            selection,
            coco_instances=ambiguous,
            image_root=images_dir,
            categories=("Head",),
        )


def test_omitted_categories_select_every_named_class_in_source_order(tmp_path):
    images_dir, selection, coco, _ = _supervised(tmp_path)
    result = load_supervision(selection, coco_instances=coco, image_root=images_dir)
    assert result.schema.names == ("Head", "Pronotum")
    assert result.schema.source_ids == (7, 9)
    assert result.schema.encoding == "uint8"


def test_bare_basename_never_resolves_a_nested_image(tmp_path):
    images = tmp_path / "images"
    write_image(images / "nested" / "a.png", size=(16, 12))
    coco = write_json(
        tmp_path / "coco.json",
        coco_source(
            [image_entry(1, "nested/a.png", 16, 12)],
            [annotation(1, 1, 7, [polygon(1, 1, 5, 5)], bbox=(1, 1, 4, 4))],
        ),
    )
    selection = write_csv(
        tmp_path / "sel.csv",
        ["image", "annotation_status"],
        [["a.png", "complete"]],
    )
    with pytest.raises(SegmentInputError, match="not found"):
        load_supervision(selection, coco_instances=coco, image_root=images)
    good = write_csv(
        tmp_path / "good.csv",
        ["image", "annotation_status"],
        [["nested/a.png", "complete"]],
    )
    result = load_supervision(good, coco_instances=coco, image_root=images)
    assert result.rows[0].image_key == "nested/a.png"

    inventory = load_prediction_inventory(image_root=images, selection=selection)
    assert inventory.rows == ()
    assert inventory.requested_keys == ("a.png",)
    assert inventory.failures == {"a.png": ("missing_image",)}


def test_duplicate_and_absolute_references_are_global_errors(tmp_path):
    images_dir, selection, coco, _ = _supervised(tmp_path)
    duplicate = write_csv(
        tmp_path / "dup.csv",
        ["image", "annotation_status"],
        [["a.png", "complete"], ["a.png", "complete"]],
    )
    with pytest.raises(SegmentInputError, match="more than once"):
        load_supervision(duplicate, coco_instances=coco, image_root=images_dir)
    absolute = write_csv(
        tmp_path / "abs.csv",
        ["image", "annotation_status"],
        [[str(images_dir / "a.png"), "complete"]],
    )
    with pytest.raises(SegmentInputError, match="absolute"):
        load_supervision(absolute, coco_instances=coco, image_root=images_dir)
    with pytest.raises(SegmentInputError, match="absolute"):
        load_prediction_inventory(image_root=images_dir, selection=absolute)


def test_completeness_declaration_precedence(tmp_path):
    images_dir, selection, coco, _ = _supervised(
        tmp_path, rows=[["a.png", "", "", "false"]]
    )
    with pytest.raises(SegmentInputError, match="annotation_status"):
        load_supervision(selection, coco_instances=coco, image_root=images_dir)
    declared = load_supervision(
        selection, coco_instances=coco, image_root=images_dir, annotations_complete=True
    )
    assert declared.identity["annotations_complete"] is True

    partial = write_csv(
        tmp_path / "partial.csv",
        ["image", "annotation_status"],
        [["a.png", "partial"]],
    )
    for declared_flag in (False, True):
        with pytest.raises(SegmentInputError, match="partial"):
            load_supervision(
                partial,
                coco_instances=coco,
                image_root=images_dir,
                annotations_complete=declared_flag,
            )
    unknown = write_csv(
        tmp_path / "unknown.csv", ["image", "annotation_status"], [["a.png", "unknown"]]
    )
    with pytest.raises(SegmentInputError, match="unknown"):
        load_supervision(unknown, coco_instances=coco, image_root=images_dir)

    # A prediction-only list needs no completeness declaration at all.
    load_prediction_inventory(image_root=images_dir, selection=selection)


def test_unannotated_rows_need_confirmed_empty_and_conflicts_are_rejected(tmp_path):
    images = [image_entry(1, "a.png", 16, 12)]
    coco = write_json(tmp_path / "coco.json", coco_source(images, []))
    root = write_image(tmp_path / "images" / "a.png", size=(16, 12)).parent
    without = write_csv(
        tmp_path / "s1.csv", ["image", "annotation_status"], [["a.png", "complete"]]
    )
    with pytest.raises(SegmentInputError, match="confirmed_empty"):
        load_supervision(without, coco_instances=coco, image_root=root)
    with_empty = write_csv(
        tmp_path / "s2.csv",
        ["image", "annotation_status", "confirmed_empty"],
        [["a.png", "complete", "true"]],
    )
    result = load_supervision(with_empty, coco_instances=coco, image_root=root)
    assert result.rows[0].annotations == ()

    positive = write_json(
        tmp_path / "positive.json",
        coco_source(
            images,
            [annotation(1, 1, 7, [polygon(1, 1, 5, 5)], bbox=(1, 1, 4, 4))],
        ),
    )
    with pytest.raises(SegmentInputError, match="confirmed empty"):
        load_supervision(with_empty, coco_instances=positive, image_root=root)


def test_void_mask_contract(tmp_path):
    images_dir, selection, coco, _ = _supervised(
        tmp_path, rows=[["a.png", "void/a.png", "complete", "false"]]
    )
    write_void(tmp_path / "void" / "a.png", 16, 12, (0, 0, 4, 4))
    result = load_supervision(selection, coco_instances=coco, image_root=images_dir)
    assert result.rows[0].void_snapshot is not None
    assert result.rows[0].void_snapshot.path.parent == (tmp_path / "void").resolve()

    # The image root does not contain the CSV-relative void file.
    (tmp_path / "void" / "a.png").unlink()
    with pytest.raises(SegmentInputError):
        load_supervision(selection, coco_instances=coco, image_root=images_dir)

    write_void(tmp_path / "void" / "a.png", 16, 12, (0, 0, 4, 4))
    # RGBA/palette/16-bit binaries are rejected even when they decode to 0/255.
    rgb = np.zeros((12, 16, 3), dtype=np.uint8)
    rgb[:4, :4] = 255
    Image.fromarray(rgb, mode="RGB").save(tmp_path / "void" / "a.png")
    with pytest.raises(SegmentInputError, match="grayscale"):
        load_supervision(selection, coco_instances=coco, image_root=images_dir)

    values = np.zeros((12, 16), dtype=np.uint8)
    values[:4, :4] = 128
    Image.fromarray(values, mode="L").save(tmp_path / "void" / "a.png")
    with pytest.raises(SegmentInputError, match="0 .*255|only 0"):
        load_supervision(selection, coco_instances=coco, image_root=images_dir)

    write_void(tmp_path / "void" / "a.png", 8, 12, (0, 0, 4, 4))
    with pytest.raises(SegmentInputError, match="16x12|8x12"):
        load_supervision(selection, coco_instances=coco, image_root=images_dir)


def test_void_bytes_change_the_selection_identity(tmp_path):
    images_dir, selection, coco, _ = _supervised(
        tmp_path, rows=[["a.png", "void/a.png", "complete", "false"]]
    )
    write_void(tmp_path / "void" / "a.png", 16, 12, (0, 0, 4, 4))
    first = load_supervision(selection, coco_instances=coco, image_root=images_dir)
    write_void(tmp_path / "void" / "a.png", 16, 12, (4, 4, 8, 8))
    second = load_supervision(selection, coco_instances=coco, image_root=images_dir)
    assert first.identity["digest"] != second.identity["digest"]


def test_inventory_partitions_requested_keys_exactly(tmp_path):
    images = tmp_path / "images"
    write_image(images / "a.png")
    write_image(images / "b.png")
    (images / "broken.png").write_bytes(b"not an image at all")
    inventory = load_prediction_inventory(image_root=images, selection=None)
    assert len(inventory.requested_keys) == 3
    assert len(inventory.rows) == 2
    assert list(inventory.failures) == ["broken.png"]
    assert inventory.failures["broken.png"] == ("image_decode_failed",)
    assert {row.image_key for row in inventory.rows} == {"a.png", "b.png"}
    assert all(row.width > 0 and row.height > 0 for row in inventory.rows)

    retry = write_csv(tmp_path / "retry.csv", ["image"], [["broken.png"]])
    retry_inventory = load_prediction_inventory(image_root=images, selection=retry)
    assert retry_inventory.requested_keys == ("broken.png",)
    assert retry_inventory.rows == ()
    assert retry_inventory.failures == {"broken.png": ("image_decode_failed",)}


def test_offline_supervision_uses_published_identity(tmp_path):
    images = tmp_path / "images"
    write_image(images / "a.png", size=(16, 12))
    coco = write_json(
        tmp_path / "coco.json",
        coco_source(
            [image_entry(1, "a.png", 16, 12)],
            [annotation(1, 1, 7, [polygon(1, 1, 5, 5)], bbox=(1, 1, 4, 4))],
        ),
    )
    selection = write_csv(
        tmp_path / "sel.csv", ["image", "annotation_status"], [["a.png", "complete"]]
    )
    published = {"a.png": {"width": 16, "height": 12, "image_sha256": "a" * 64}}
    result = load_supervision(
        selection,
        coco_instances=coco,
        image_root=None,
        published_images=published,
    )
    assert result.rows[0].image_snapshot is None
    assert result.rows[0].image_sha256 == "a" * 64
    with pytest.raises(SegmentInputError, match="not in the published"):
        load_supervision(
            write_csv(tmp_path / "other.csv", ["image"], [["b.png"]]),
            coco_instances=coco,
            image_root=None,
            published_images=published,
        )


def test_rle_truth_is_accepted_and_alpha_is_not_void(tmp_path):
    pytest.importorskip("pycocotools")
    images = tmp_path / "images"
    path = images / "a.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    rgba = Image.new("RGBA", (16, 12), (0, 0, 0, 0))
    rgba.paste((200, 200, 200, 255), (0, 0, 16, 12))
    rgba.save(path)
    coco = write_json(
        tmp_path / "coco.json",
        coco_source(
            [image_entry(1, "a.png", 16, 12)],
            [
                annotation(
                    1,
                    1,
                    7,
                    rle_mask(16, 12, (2, 2, 8, 8)),
                    bbox=(2, 2, 6, 6),
                    area=36.0,
                )
            ],
        ),
    )
    selection = write_csv(
        tmp_path / "sel.csv", ["image", "annotation_status"], [["a.png", "complete"]]
    )
    result = load_supervision(selection, coco_instances=coco, image_root=images)
    assert result.rows[0].void_snapshot is None
    assert result.rows[0].image_snapshot is not None


def test_cached_inventory_uses_sealed_sample_identity(tmp_path):
    from otuformer.spatial.extractor import extract_spatial, prepare_spatial_request
    from otuformer.spatial.storage import open_spatial_product
    from tests.spatial.support.helpers import base_values, write_checkpoint, write_images

    images = write_images(tmp_path / "images")
    checkpoint = write_checkpoint(tmp_path / "model.pt", image_size=32)
    values = base_values(
        tmp_path,
        checkpoint=str(checkpoint),
        input_images_dir=str(images),
    )
    request = prepare_spatial_request(values, explicit_options=frozenset())
    try:
        result = extract_spatial(request)
    finally:
        request.close()
    assert result["status"] == "completed"

    # Selector metadata named like sealed fields must not override them.
    selector = write_csv(
        tmp_path / "selector.csv",
        ["image", "width", "height", "image_sha256"],
        [["nested/b.png", "1", "1", "b" * 64], ["a.png", "2", "2", "c" * 64]],
    )
    reader = open_spatial_product(
        __import__("pathlib").Path(result["out_dir"]), selector_csv=selector
    )
    try:
        before = len(reader._verified_payloads)
        inventory = load_prediction_inventory(
            image_root=None, selection=None, spatial_reader=reader
        )
        assert len(reader._verified_payloads) == before
        sealed = {row.image_key: row for row in inventory.rows}
        assert inventory.requested_keys == ("nested/b.png", "a.png")
        for key, row in sealed.items():
            identity = reader.sample_identity(key)
            assert row.width == identity["width"] == 48
            assert row.height == identity["height"] == 40
            assert row.image_sha256 == identity["image_sha256"]
            assert row.image_snapshot is None
        with pytest.raises(SegmentInputError, match="not in the product"):
            load_prediction_inventory(
                image_root=None,
                selection=write_csv(tmp_path / "bad.csv", ["image"], [["missing.png"]]),
                spatial_reader=reader,
            )
    finally:
        reader.close()

def test_inventory_accepts_relative_image_root_without_selection(tmp_path, monkeypatch):
    images = tmp_path / "images"
    write_image(images / "a.png")
    write_image(images / "nested" / "b.png")
    monkeypatch.chdir(tmp_path)
    inventory = load_prediction_inventory(
        image_root=Path("images"), selection=None
    )
    assert inventory.requested_keys == ("a.png", "nested/b.png")
    assert tuple(row.image_key for row in inventory.rows) == (
        "a.png",
        "nested/b.png",
    )
    assert not inventory.failures
