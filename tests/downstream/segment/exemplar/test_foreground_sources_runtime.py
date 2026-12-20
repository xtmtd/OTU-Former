"""Runtime coverage for reference CSV foreground sources and counts autos."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from otuformer.downstream.segment.exemplar import runtime as runtime_module
from otuformer.downstream.segment.exemplar.artifacts import open_exemplar_product
from otuformer.downstream.segment.exemplar.inputs import resolve_exemplar_request
from otuformer.downstream.segment.exemplar.recovery import ExemplarRecovery
from tests.downstream.segment.exemplar.support import write_target_images
from tests.downstream.segment.support.fixtures import write_csv, write_image
from tests.downstream.segment.support.segment_features import _checkpoint, _state


def _rgba(path: Path, *, size=(32, 32), box=(4, 4, 20, 20)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGBA", size, (30, 80, 150, 0))
    pixels = image.load()
    for y in range(box[1], box[3]):
        for x in range(box[0], box[2]):
            pixels[x, y] = (30, 80, 150, 255)
    image.save(path)
    return path


def _run(tmp_path: Path, *, keys, csv_rows, header, **overrides):
    images = tmp_path / "images"
    targets, _ = write_target_images(images, keys=("t1.png", "t2.png"))
    for key in keys:
        if key.endswith("alpha.png"):
            _rgba(images / key)
        else:
            write_image(images / key, size=(32, 32))
    refs = write_csv(tmp_path / "refs.csv", header, csv_rows)
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(11, size=32)}, size=32)
    values = {
        "out_dir": tmp_path / "out",
        "checkpoint": checkpoint,
        "input_images_dir": images,
        "input_data": targets,
        "reference_data": refs,
        "categories": ["Head"],
    }
    values.update(overrides)
    request = resolve_exemplar_request(values)
    outcome = runtime_module.run_exemplar(request, recovery=ExemplarRecovery())
    assert outcome.status == "complete"
    return request, open_exemplar_product(Path(request.out_dir))


def test_full_image_and_alpha_csv_runtime_outputs_mask_products(tmp_path):
    full_req, full_product = _run(
        tmp_path / "full",
        keys=("ref.png",),
        csv_rows=[["ref.png", "r1"]],
        header=["image", "id"],
        foreground_source="full-image",
    )
    assert full_req.foreground_source == "full-image"
    assert full_product.manifest["condition"] == {
        "foreground_source": "full-image",
        "reference_mode": "multi-shot",
        "fusion_mode": "prototype",
    }
    ref_manifest = full_product.manifest["reference_manifest"]
    assert ref_manifest["source_kind"] == "csv"
    assert ref_manifest["canonical_sha256"]
    assert ref_manifest["path"].endswith("refs.csv")
    record = full_product.records["t1.png"]
    assert record.image_key == "t1.png" and record.status in ("found", "not_found")

    alpha_req, alpha_product = _run(
        tmp_path / "alpha",
        keys=("refalpha.png",),
        csv_rows=[["refalpha.png"]],
        header=["image"],
    )
    assert alpha_req.foreground_source == "alpha"
    assert alpha_product.manifest["condition"]["foreground_source"] == "alpha"
    assert "annotation_id" not in alpha_product.manifest["references"][0]


def test_full_image_split_counts_auto_enables_components(tmp_path):
    from tests.downstream.segment.exemplar.test_end_to_end import _online_truth
    from tests.downstream.segment.exemplar.support import build_reference_manifest
    from tests.downstream.segment.support.segment_features import _checkpoint, _state

    images = tmp_path / "images"
    targets, _ = write_target_images(images, keys=("t1.png", "t2.png"))
    # Reuse the built-in manifest fixture but request counts without export flag.
    from tests.downstream.segment.exemplar.support import build_reference_manifest

    manifest, _ = build_reference_manifest(tmp_path / "manifest")
    truth, coco = _online_truth(tmp_path)
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(11, size=32)}, size=32)
    request = resolve_exemplar_request(
        {
            "out_dir": tmp_path / "out",
            "checkpoint": checkpoint,
            "input_images_dir": images,
            "input_data": targets,
            "reference_manifest": manifest,
            "support_type": "mask",
            "truth_data": truth,
            "coco_instances": coco,
            "counts_reference": "candidate_count",
        }
    )
    assert request.foreground_source == "annotation"
    assert request.export_components is True
    assert request.counts_reference_semantics == "candidate-components"
    outcome = runtime_module.run_exemplar(request, recovery=ExemplarRecovery())
    assert outcome.status == "complete"


def test_full_image_loro_debiased_without_calibration_records_all_foreground_truth(tmp_path):
    # 2 full-image references, no calibration pair, debiased view.
    from tests.downstream.segment.support.segment_features import _checkpoint, _state

    images = tmp_path / "images"
    targets, _ = write_target_images(images, keys=("t1.png", "t2.png"), size=(96, 96))
    write_image(images / "r1.png", size=(96, 96))
    write_image(images / "r2.png", size=(96, 96))
    refs = write_csv(tmp_path / "refs.csv", ["image", "id"], [["r1.png", "r1"], ["r2.png", "r2"]])
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(11, size=96)}, size=96)
    request = resolve_exemplar_request(
        {
            "out_dir": tmp_path / "out",
            "checkpoint": checkpoint,
            "input_images_dir": images,
            "input_data": targets,
            "reference_data": refs,
            "categories": ["Head"],
            "foreground_source": "full-image",
            "feature_view": "debiased",
        }
    )
    outcome = runtime_module.run_exemplar(request, recovery=ExemplarRecovery())
    assert outcome.status == "complete"
    product = open_exemplar_product(Path(request.out_dir))
    provenance = product.manifest["rank_selection"]["provenance"]
    assert provenance["full_image_loro_all_foreground_image_ids"] == ["r1", "r2"]
    assert provenance["held_out_truth_semantics"]["leave-one-reference-out"].startswith("annotation/alpha/point support-derived truth; full-image uses all held-out pixels")


def test_coco_mask_loro_debiased_uses_inline_held_out_truth(tmp_path):
    from tests.downstream.segment.support.fixtures import (
        annotation,
        coco_source,
        image_entry,
        polygon,
        write_json,
    )

    images = tmp_path / "images"
    targets, _ = write_target_images(images, keys=("t1.png",), size=(96, 96))
    for name in ("r1.png", "r2.png"):
        write_image(images / name, size=(96, 96))
    refs = write_csv(tmp_path / "refs.csv", ["image"], [["r1.png"], ["r2.png"]])
    coco = write_json(
        tmp_path / "coco.json",
        coco_source(
            [image_entry(1, "r1.png", 96, 96), image_entry(2, "r2.png", 96, 96)],
            [
                annotation(11, 1, 7, [polygon(8, 8, 80, 80)], bbox=(8, 8, 72, 72)),
                annotation(12, 2, 7, [polygon(8, 8, 80, 80)], bbox=(8, 8, 72, 72)),
            ],
        ),
    )
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(11, size=96)}, size=96)
    request = resolve_exemplar_request(
        {
            "out_dir": tmp_path / "out",
            "checkpoint": checkpoint,
            "input_images_dir": images,
            "input_data": targets,
            "reference_data": refs,
            "categories": ["Head"],
            "support_type": "mask",
            "coco_instances": coco,
            "feature_view": "debiased",
        }
    )
    assert all(
        reference.inline_mask is not None and reference.mask_path is None
        for reference in request.manifest.references
    )
    outcome = runtime_module.run_exemplar(request, recovery=ExemplarRecovery())
    assert outcome.status == "complete"
    product = open_exemplar_product(Path(request.out_dir))
    rank = product.manifest["rank_selection"]
    assert rank["calibration_mode"] == "leave-one-reference-out"
    assert rank["provenance"]["fold_count"] == 2
    assert rank["provenance"]["validation_image_ids"] == []
    assert set(product.records) == {"t1.png"}


def test_changed_csv_bytes_rejects_resume_identity(tmp_path):
    import pytest

    images = tmp_path / "images"
    targets, _ = write_target_images(images, keys=("t1.png", "t2.png"))
    write_image(images / "ref.png", size=(32, 32))
    refs = write_csv(tmp_path / "refs.csv", ["image", "id"], [["ref.png", "r1"]])
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(11, size=32)}, size=32)
    values = {
        "out_dir": tmp_path / "out",
        "checkpoint": checkpoint,
        "input_images_dir": images,
        "input_data": targets,
        "reference_data": refs,
        "categories": ["Head"],
        "foreground_source": "full-image",
    }
    request = resolve_exemplar_request(values)
    outcome = runtime_module.run_exemplar(request, recovery=ExemplarRecovery())
    assert outcome.status == "complete"
    refs.write_bytes(refs.read_bytes() + b"\n")
    changed = resolve_exemplar_request({**values, "resume": True})
    with pytest.raises(Exception, match="identity|binding|changed|resume"):
        runtime_module.run_exemplar(changed, recovery=ExemplarRecovery())
