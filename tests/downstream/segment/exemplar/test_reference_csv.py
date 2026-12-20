"""Human reference CSV, foreground sources and COCO support resolution."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from otuformer.downstream.segment.exemplar.inputs import (
    ExemplarInputError,
    build_exemplar_binding,
    resolve_exemplar_request,
)
from otuformer.downstream.segment.exemplar.recovery import preflight_resume
from tests.downstream.segment.exemplar.support import (
    build_reference_manifest,
    write_mask,
    write_target_images,
)
from tests.downstream.segment.support.fixtures import (
    annotation,
    coco_source,
    image_entry,
    polygon,
    write_csv,
    write_image,
    write_json,
)


def _rgba(path: Path, *, size=(16, 16), alpha_box=(2, 2, 10, 10)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGBA", size, (30, 80, 150, 0))
    pixels = image.load()
    for y in range(alpha_box[1], alpha_box[3]):
        for x in range(alpha_box[0], alpha_box[2]):
            pixels[x, y] = (30, 80, 150, 255)
    image.save(path)
    return path


def _resolve_csv(tmp_path: Path, rows, header, **overrides):
    images = tmp_path / "images"
    targets, _ = write_target_images(images)
    for row in rows:
        image_name = row[header.index("image")]
        path = images / image_name
        if not path.exists():
            if image_name.endswith(".png"):
                _rgba(path) if "alpha" in image_name else write_image(path, size=(16, 16))
    refs = write_csv(tmp_path / "refs.csv", header, rows)
    values = {
        "input_images_dir": images,
        "input_data": targets,
        "checkpoint": tmp_path / "ssl.pth",
        "out_dir": tmp_path / "out",
        "reference_data": refs,
        "categories": ["Head"],
    }
    values["checkpoint"].write_bytes(b"checkpoint")
    values.update(overrides)
    return resolve_exemplar_request(values)


def test_csv_inline_mask_box_point_auto_and_defaults(tmp_path):
    images = tmp_path / "images"
    write_image(images / "ref.png", size=(16, 16))
    mask = tmp_path / "mask.png"
    Image.fromarray(__import__("numpy").zeros((16, 16), dtype="uint8")).save(mask)
    mask_rel = Path("mask.png")
    targets, _ = write_target_images(images)
    refs = write_csv(
        tmp_path / "refs.csv",
        ["id", "image", "annotation_id", "species", "mask", "box_x", "box_y", "box_w", "box_h", "point_x", "point_y"],
        [["r1", "ref.png", "", "spA", "mask.png", "", "", "", "", "", ""]],
    )
    values = {
        "input_images_dir": images,
        "input_data": targets,
        "checkpoint": tmp_path / "ssl.pth",
        "out_dir": tmp_path / "out",
        "reference_data": refs,
        "categories": ["Head"],
    }
    values["checkpoint"].write_bytes(b"checkpoint")
    request = resolve_exemplar_request(values)
    assert request.foreground_source == "annotation"
    assert request.support_type == "mask"
    manifest = request.manifest
    assert manifest is not None and manifest.source_kind == "csv"
    assert manifest.path == refs.resolve()
    assert manifest.sha256 == __import__("hashlib").sha256(refs.read_bytes()).hexdigest()
    assert manifest.canonical_sha256
    assert manifest.dataset_id == "images"
    assert manifest.concept == "Head"
    assert manifest.selection == {"rule": "reference-data-order"}
    assert manifest.calibration_conditions[0].to_json() == {
        "support_type": "mask",
        "reference_mode": "multi-shot",
        "fusion_mode": "prototype",
    }
    reference = manifest.references[0]
    assert reference.image_key == "r1"
    assert reference.annotation_id is None
    assert reference.species == "spA"
    assert reference.mask_path is not None and reference.mask_sha256
    assert reference.width == 16 and reference.height == 16
    # CSV source path/raw sha/canonical digest bind before preflight.
    binding = build_exemplar_binding(request, ["t1.png"], implementation_identity={"version": "test"})
    assert binding["options"]["paths"]["reference_data"] == str(refs)
    assert binding["options"]["identities"]["reference_source_kind"] == "csv"
    assert binding["options"]["identities"]["manifest_sha256"] == manifest.sha256
    assert binding["options"]["identities"]["reference_canonical_sha256"] == manifest.canonical_sha256


def test_csv_box_xywh_and_point_inference_and_mixed_family_rejection(tmp_path):
    images = tmp_path / "images"
    write_image(images / "ref.png", size=(16, 16))
    targets, _ = write_target_images(images)
    header = ["image", "box_x", "box_y", "box_w", "box_h", "point_x", "point_y"]
    box_csv = write_csv(tmp_path / "box.csv", header, [["ref.png", "1", "2", "4", "5", "", ""]])
    values = {
        "input_images_dir": images,
        "input_data": targets,
        "checkpoint": tmp_path / "ssl.pth",
        "out_dir": tmp_path / "box-out",
        "reference_data": box_csv,
        "categories": ["Head"],
    }
    values["checkpoint"].write_bytes(b"checkpoint")
    box = resolve_exemplar_request(values)
    assert box.support_type == "box"
    assert box.manifest.references[0].box_xyxy == (1.0, 2.0, 5.0, 7.0)
    point_csv = write_csv(tmp_path / "point.csv", header, [["ref.png", "", "", "", "", "3", "4"]])
    values.update({"out_dir": tmp_path / "point-out", "reference_data": point_csv})
    point = resolve_exemplar_request(values)
    assert point.support_type == "point"
    assert point.manifest.references[0].point_xy == (3.0, 4.0)
    mixed = write_csv(tmp_path / "mixed.csv", header, [["ref.png", "1", "2", "4", "5", "3", "4"]])
    values.update({"out_dir": tmp_path / "mixed-out", "reference_data": mixed})
    with pytest.raises(ExemplarInputError, match="multiple support families"):
        resolve_exemplar_request(values)
    # Explicit support-type disambiguates mixed columns.
    values.update({"support_type": "box"})
    resolved = resolve_exemplar_request(values)
    assert resolved.support_type == "box"
    from otuformer.downstream.segment.exemplar.inputs import load_reference_data

    # Direct loader rejects partial support columns.
    partial = write_csv(tmp_path / "partial.csv", header, [["ref.png", "1", "", "4", "5", "", ""]])
    with pytest.raises(ExemplarInputError, match="partial"):
        load_reference_data(
            partial,
            input_images_dir=images,
            categories=("Head",),
            foreground_source="auto",
            support_type=None,
            reference_mode="multi-shot",
            fusion_mode="prototype",
            coco_instances=None,
        )


def test_csv_alpha_and_full_image_and_auto_rules(tmp_path):
    images = tmp_path / "images"
    _rgba(images / "ref.png")
    write_image(images / "plain.png", size=(16, 16), mode="RGB")
    targets, _ = write_target_images(images)
    refs_alpha = write_csv(tmp_path / "alpha.csv", ["image"], [["ref.png"]])
    base = {
        "input_images_dir": images,
        "input_data": targets,
        "checkpoint": tmp_path / "ssl.pth",
        "out_dir": tmp_path / "out-alpha",
        "reference_data": refs_alpha,
        "categories": ["Head"],
    }
    base["checkpoint"].write_bytes(b"checkpoint")
    alpha = resolve_exemplar_request(base)
    assert alpha.foreground_source == "alpha"
    assert alpha.support_type is None
    assert alpha.condition.to_json() == {
        "foreground_source": "alpha",
        "reference_mode": "multi-shot",
        "fusion_mode": "prototype",
    }
    assert alpha.manifest.references[0].annotation_id is None

    refs_plain = write_csv(tmp_path / "plain.csv", ["image"], [["plain.png"]])
    base.update({"out_dir": tmp_path / "out-plain", "reference_data": refs_plain})
    with pytest.raises(ExemplarInputError, match="full-image"):
        resolve_exemplar_request(base)
    full = resolve_exemplar_request({**base, "foreground_source": "full-image"})
    assert full.foreground_source == "full-image"
    assert full.support_type is None
    assert full.condition.to_json() == {
        "foreground_source": "full-image",
        "reference_mode": "multi-shot",
        "fusion_mode": "prototype",
    }
    assert full.manifest.references[0].annotation_id is None
    explicit_alpha = resolve_exemplar_request(
        {**base, "out_dir": tmp_path / "out-explicit-alpha", "foreground_source": "alpha"}
    )
    assert explicit_alpha.foreground_source == "alpha"

    # Mixed-family RGBA must never fall back to alpha.
    rgba_mixed = write_csv(
        tmp_path / "rgba-mixed.csv",
        ["image", "mask", "box_x", "box_y", "box_w", "box_h"],
        [["ref.png", "mask.png", "1", "2", "4", "5"]],
    )
    base.update({"out_dir": tmp_path / "out-mixed", "reference_data": rgba_mixed})
    with pytest.raises(ExemplarInputError):
        resolve_exemplar_request(base)
    # Partial malformed support plus RGBA rejects, never alpha fallback.
    malformed = write_csv(
        tmp_path / "rgba-malformed.csv",
        ["image", "box_x", "box_y", "box_w"],
        [["ref.png", "1", "2", ""]],
    )
    base.update({"out_dir": tmp_path / "out-malformed", "reference_data": malformed})
    with pytest.raises(ExemplarInputError, match="partial"):
        resolve_exemplar_request(base)
    with pytest.raises(ExemplarInputError, match="support columns"):
        resolve_exemplar_request(
            {
                **base,
                "out_dir": tmp_path / "out-alpha-support",
                "reference_data": write_csv(
                    tmp_path / "alpha-mask.csv", ["image", "mask"], [["ref.png", "mask.png"]]
                ),
                "foreground_source": "alpha",
            }
        )


def test_csv_requires_categories_and_changed_csv_binding_rejects(tmp_path):
    images = tmp_path / "images"
    write_image(images / "ref.png", size=(16, 16))
    Image.fromarray(__import__("numpy").ones((16, 16), dtype="uint8") * 255).save(tmp_path / "mask.png")
    refs = write_csv(tmp_path / "refs.csv", ["image", "mask"], [["ref.png", "mask.png"]])
    targets, _ = write_target_images(images)
    base = {
        "input_images_dir": images,
        "input_data": targets,
        "checkpoint": tmp_path / "ssl.pth",
        "out_dir": tmp_path / "out",
        "reference_data": refs,
    }
    base["checkpoint"].write_bytes(b"checkpoint")
    with pytest.raises(ExemplarInputError, match="categories"):
        resolve_exemplar_request(base)
    base["categories"] = ["Head"]
    first = resolve_exemplar_request(base)
    first_binding = build_exemplar_binding(first, ["t1.png"], implementation_identity={"version": "t"})
    refs.write_text("image,mask\nref.png,mask.png\n", encoding="utf-8")
    second = resolve_exemplar_request({**base, "out_dir": tmp_path / "out2"})
    second_binding = build_exemplar_binding(second, ["t1.png"], implementation_identity={"version": "t"})
    assert first_binding != second_binding
    assert first.manifest.sha256 != second.manifest.sha256


def _coco_fixture(root: Path, *, annotations=None, categories=None, images=None):
    root.mkdir(parents=True, exist_ok=True)
    images = images or [image_entry(1, "ref.png", 16, 16)]
    annotations = annotations if annotations is not None else [
        annotation(10, 1, 7, [polygon(2, 2, 10, 10)], bbox=(2, 2, 8, 8), area=64.0)
    ]
    payload = coco_source(images, annotations, categories=categories)
    coco_path = write_json(root / "coco.json", payload)
    return coco_path


def test_csv_coco_resolution_inline_equivalence_and_optional_annotation_id(tmp_path):
    images = tmp_path / "images"
    write_image(images / "ref.png", size=(16, 16))
    targets, _ = write_target_images(images)
    coco = _coco_fixture(tmp_path)
    refs = write_csv(tmp_path / "coco.csv", ["image"], [["ref.png"]])
    base = {
        "input_images_dir": images,
        "input_data": targets,
        "checkpoint": tmp_path / "ssl.pth",
        "out_dir": tmp_path / "out",
        "reference_data": refs,
        "coco_instances": coco,
        "categories": ["Head"],
    }
    base["checkpoint"].write_bytes(b"checkpoint")
    # COCO-only explicit support-type resolves annotation (never alpha).
    resolved = resolve_exemplar_request({**base, "support_type": "mask"})
    assert resolved.foreground_source == "annotation" and resolved.support_type == "mask"
    reference = resolved.manifest.references[0]
    assert reference.annotation_id == 10
    assert reference.inline_mask is not None and reference.inline_mask.any()
    assert reference.mask_sha256
    assert resolved.reference_coco_used is True
    box = resolve_exemplar_request(
        {**base, "out_dir": tmp_path / "box", "support_type": "box"}
    )
    assert box.manifest.references[0].box_xyxy == (2.0, 2.0, 10.0, 10.0)
    # Inline mask and COCO mask produce equivalent canonical support hash.
    mask_path = tmp_path / "mask.png"
    Image.fromarray((reference.inline_mask * 255).astype("uint8")).save(mask_path)
    inline = write_csv(tmp_path / "inline.csv", ["image", "mask"], [["ref.png", "mask.png"]])
    inline_request = resolve_exemplar_request(
        {**base, "out_dir": tmp_path / "inline", "reference_data": inline, "coco_instances": None}
    )
    assert inline_request.support_type == "mask"
    assert inline_request.manifest.references[0].annotation_id is None
    # Duplicate same-category annotations need annotation_id.
    dup_coco = _coco_fixture(
        tmp_path / "dup",
        annotations=[
            annotation(10, 1, 7, [polygon(2, 2, 10, 10)], bbox=(2, 2, 8, 8)),
            annotation(11, 1, 7, [polygon(1, 1, 5, 5)], bbox=(1, 1, 4, 4)),
        ],
    )
    with pytest.raises(ExemplarInputError, match="multiple|annotation_id"):
        resolve_exemplar_request(
            {**base, "out_dir": tmp_path / "dup-out", "coco_instances": dup_coco, "support_type": "mask"}
        )
    selected = write_csv(tmp_path / "selected.csv", ["image", "annotation_id"], [["ref.png", "11"]])
    chosen = resolve_exemplar_request(
        {
            **base,
            "out_dir": tmp_path / "dup-selected",
            "reference_data": selected,
            "coco_instances": dup_coco,
            "support_type": "mask",
        }
    )
    assert chosen.manifest.references[0].annotation_id == 11
    # Mismatched annotation id / wrong category reject.
    wrong_id = write_csv(tmp_path / "wrong-id.csv", ["image", "annotation_id"], [["ref.png", "99"]])
    with pytest.raises(ExemplarInputError, match="annotation"):
        resolve_exemplar_request(
            {
                **base,
                "out_dir": tmp_path / "wrong-id",
                "reference_data": wrong_id,
                "coco_instances": dup_coco,
                "support_type": "mask",
            }
        )
    wrong_cat_coco = _coco_fixture(
        tmp_path / "wrong-cat-coco",
        annotations=[annotation(10, 1, 9, [polygon(2, 2, 10, 10)], bbox=(2, 2, 8, 8))],
    )
    with pytest.raises(ExemplarInputError, match="annotation|categories"):
        resolve_exemplar_request(
            {
                **base,
                "out_dir": tmp_path / "wrong-cat",
                "coco_instances": wrong_cat_coco,
                "support_type": "mask",
            }
        )
    # Duplicate normalized COCO image keys reject; basename collision does not match.
    dup_images = [
        image_entry(1, "nested/ref.png", 16, 16),
        image_entry(2, "nested/ref.png", 16, 16),
    ]
    dup_coco = _coco_fixture(
        tmp_path / "dup-img",
        images=dup_images,
        annotations=[annotation(10, 1, 7, [polygon(2, 2, 10, 10)], bbox=(2, 2, 8, 8))],
    )
    with pytest.raises(ExemplarInputError, match="duplicate"):
        resolve_exemplar_request(
            {**base, "out_dir": tmp_path / "dup-img-out", "coco_instances": dup_coco, "support_type": "mask"}
        )
    nested = tmp_path / "nested-images"
    write_image(nested / "ref.png", size=(16, 16))
    write_image(nested / "nested" / "ref.png", size=(16, 16))
    colliding = write_csv(tmp_path / "colliding.csv", ["image"], [["ref.png"]])
    with pytest.raises(ExemplarInputError, match="not present|missing"):
        resolve_exemplar_request(
            {
                **base,
                "input_images_dir": nested,
                "out_dir": tmp_path / "collide-out",
                "reference_data": colliding,
                "coco_instances": _coco_fixture(
                    tmp_path / "nested-coco",
                    images=[image_entry(1, "nested/ref.png", 16, 16)],
                    annotations=[annotation(10, 1, 7, [polygon(2, 2, 10, 10)], bbox=(2, 2, 8, 8))],
                ),
                "support_type": "mask",
            }
        )


def test_csv_coco_reference_dimensions_must_match_decoded_image(tmp_path):
    images = tmp_path / "images"
    write_image(images / "ref.png", size=(32, 32))
    targets, _ = write_target_images(images)
    mismatched = _coco_fixture(
        tmp_path / "mismatch",
        images=[image_entry(1, "ref.png", 16, 16)],
        annotations=[
            annotation(10, 1, 7, [polygon(2, 2, 10, 10)], bbox=(2, 2, 8, 8), area=64.0)
        ],
    )
    refs = write_csv(tmp_path / "coco.csv", ["image"], [["ref.png"]])
    checkpoint = tmp_path / "ssl.pth"
    checkpoint.write_bytes(b"checkpoint")
    for support_type in ("mask", "box"):
        with pytest.raises(ExemplarInputError, match="dimensions|conflicting") as excinfo:
            resolve_exemplar_request(
                {
                    "input_images_dir": images,
                    "input_data": targets,
                    "checkpoint": checkpoint,
                    "out_dir": tmp_path / f"mismatch-{support_type}",
                    "reference_data": refs,
                    "coco_instances": mismatched,
                    "categories": ["Head"],
                    "support_type": support_type,
                }
            )
        assert excinfo.value.code == "conflicting_dimensions"
    # Matching dimensions resolve successfully for both mask and box.
    matching = _coco_fixture(
        tmp_path / "matching",
        images=[image_entry(1, "ref.png", 32, 32)],
        annotations=[
            annotation(10, 1, 7, [polygon(2, 2, 10, 10)], bbox=(2, 2, 8, 8), area=64.0)
        ],
    )
    for support_type in ("mask", "box"):
        resolved = resolve_exemplar_request(
            {
                "input_images_dir": images,
                "input_data": targets,
                "checkpoint": checkpoint,
                "out_dir": tmp_path / f"matching-{support_type}",
                "reference_data": refs,
                "coco_instances": matching,
                "categories": ["Head"],
                "support_type": support_type,
            }
        )
        assert resolved.support_type == support_type


def test_reference_assets_protected_from_overwrite_and_save_basis_alias(tmp_path):
    from dataclasses import replace

    # CSV reference resolves an external support mask inside the overwrite target.
    images = tmp_path / "images"
    write_image(images / "ref.png", size=(16, 16))
    targets, _ = write_target_images(images)
    out = tmp_path / "out"
    out.mkdir()
    support_mask = write_mask(out / "ref-mask.png", size=(16, 16))
    support_bytes = support_mask.read_bytes()
    refs = write_csv(
        tmp_path / "refs.csv",
        ["image", "mask"],
        [["ref.png", "out/ref-mask.png"]],
    )
    checkpoint = tmp_path / "ssl.pth"
    checkpoint.write_bytes(b"checkpoint")
    values = {
        "input_images_dir": images,
        "input_data": targets,
        "checkpoint": checkpoint,
        "out_dir": out,
        "overwrite": True,
        "reference_data": refs,
        "categories": ["Head"],
    }
    with pytest.raises(ExemplarInputError, match="overwrite|clear|holds the input"):
        resolve_exemplar_request(values)
    assert support_mask.exists() and support_mask.read_bytes() == support_bytes
    assert sorted(path.name for path in out.iterdir()) == ["ref-mask.png"]

    # Recovery preflight uses the same resolved asset inventory.
    safe_request = resolve_exemplar_request(
        {**values, "out_dir": tmp_path / "safe-out", "overwrite": False}
    )
    binding = build_exemplar_binding(
        safe_request, ["t1.png"], implementation_identity={"version": "test"}
    )
    with pytest.raises(ValueError, match="overwrite|clear|holds the input"):
        preflight_resume(
            replace(safe_request, out_dir=out, overwrite=True), binding
        )
    assert support_mask.exists() and support_mask.read_bytes() == support_bytes
    assert sorted(path.name for path in out.iterdir()) == ["ref-mask.png"]

    # JSON manifest reference mask cannot be overwritten by --save-basis.
    manifest_path, payload = build_reference_manifest(
        tmp_path / "json-manifest", keys=("ref-a",), size=(16, 16)
    )
    mask_path = manifest_path.parent / payload["references"][0]["mask"]
    mask_bytes = mask_path.read_bytes()
    json_values = {
        "input_images_dir": images,
        "input_data": targets,
        "checkpoint": checkpoint,
        "out_dir": tmp_path / "json-out",
        "reference_manifest": manifest_path,
        "support_type": "mask",
        "feature_view": "debiased",
        "save_basis": mask_path,
    }
    with pytest.raises(ExemplarInputError, match="collides|input|output"):
        resolve_exemplar_request(json_values)
    assert mask_path.exists() and mask_path.read_bytes() == mask_bytes


def test_manifest_optional_annotation_id_and_image_only_full_image(tmp_path):
    images = tmp_path / "images"
    write_image(images / "ref.png", size=(16, 16))
    targets, _ = write_target_images(images)
    manifest = tmp_path / "manifest" / "manifest.json"
    manifest.parent.mkdir()
    write_image(manifest.parent / "images" / "ref.png", size=(16, 16))
    payload = {
        "schema_version": "otuformer.exemplar.references.v1",
        "dataset_id": "D",
        "concept": "Head",
        "species_condition": "same-species",
        "selection": {"rule": "fixture"},
        "references": [{"image_key": "r1", "image": "images/ref.png", "width": 16, "height": 16}],
        "exclusions": [],
        "calibration_conditions": [{"foreground_source": "full-image", "reference_mode": "multi-shot", "fusion_mode": "prototype"}],
    }
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    values = {
        "input_images_dir": images,
        "input_data": targets,
        "checkpoint": tmp_path / "ssl.pth",
        "out_dir": tmp_path / "out",
        "reference_manifest": manifest,
        "foreground_source": "full-image",
    }
    values["checkpoint"].write_bytes(b"checkpoint")
    request = resolve_exemplar_request(values)
    assert request.foreground_source == "full-image"
    assert request.support_type is None
    assert request.manifest.references[0].annotation_id is None
    # Auto resolves the only full-image condition; annotation default remains compatible.
    auto = resolve_exemplar_request({**values, "out_dir": tmp_path / "auto", "foreground_source": "auto"})
    assert auto.foreground_source == "full-image"
    # Duplicate non-empty annotation ids still reject.
    payload["references"][0]["annotation_id"] = 5
    payload["references"].append({"image_key": "r2", "image": "images/ref.png", "annotation_id": 5, "width": 16, "height": 16})
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ExemplarInputError, match="annotation_id"):
        resolve_exemplar_request({**values, "out_dir": tmp_path / "dup"})


def test_csv_id_alias_overlap_checks_image_paths(tmp_path):
    images = tmp_path / "images"
    write_image(images / "ref.png", size=(16, 16))
    targets, _ = write_target_images(images)
    refs = write_csv(tmp_path / "refs.csv", ["id", "image", "mask"], [["alias", "ref.png", "mask.png"]])
    Image.fromarray(__import__("numpy").ones((16, 16), dtype="uint8") * 255).save(tmp_path / "mask.png")
    target_selection = write_csv(tmp_path / "targets-with-ref.csv", ["image"], [["ref.png"], ["t1.png"]])
    checkpoint = tmp_path / "ssl.pth"
    checkpoint.write_bytes(b"checkpoint")
    values = {
        "input_images_dir": images,
        "input_data": target_selection,
        "checkpoint": checkpoint,
        "out_dir": tmp_path / "out",
        "reference_data": refs,
        "categories": ["Head"],
    }
    with pytest.raises(ExemplarInputError, match="appear|overlap"):
        resolve_exemplar_request(values)


def test_csv_metadata_columns_ignored_and_single_coco_category_inferred(tmp_path):
    images = tmp_path / "images"
    for name in ("r1.png", "r2.png"):
        write_image(images / name, size=(16, 16))
    write_image(images / "t1.png", size=(16, 16))
    write_image(images / "t2.png", size=(16, 16))
    targets = write_csv(tmp_path / "targets.csv", ["image"], [["t1.png"], ["t2.png"]])
    refs = write_csv(
        tmp_path / "val.csv",
        ["image", "label", "extra_metadata"],
        [["r1.png", "Epidorcus_gracilis", "a"], ["r2.png", "Epidorcus_gracilis", "b"]],
    )
    coco = write_json(
        tmp_path / "coco.json",
        coco_source(
            [image_entry(1, "r1.png", 16, 16), image_entry(2, "r2.png", 16, 16)],
            [
                annotation(11, 1, 7, [polygon(2, 2, 10, 10)], bbox=(2, 2, 8, 8)),
                annotation(12, 2, 7, [polygon(2, 2, 10, 10)], bbox=(2, 2, 8, 8)),
            ],
            categories=[{"id": 7, "name": "Head"}],
        ),
    )
    checkpoint = tmp_path / "ssl.pth"
    checkpoint.write_bytes(b"checkpoint")
    request = resolve_exemplar_request(
        {
            "input_images_dir": images,
            "input_data": targets,
            "checkpoint": checkpoint,
            "out_dir": tmp_path / "out",
            "reference_data": refs,
            "coco_instances": coco,
        }
    )
    assert request.manifest.concept == "Head"
    assert request.categories == ("Head",)
    assert request.foreground_source == "annotation"
    assert request.support_type == "mask"
    assert request.reference_coco_used is True
    assert all(reference.inline_mask is not None for reference in request.manifest.references)
