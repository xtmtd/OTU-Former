"""Additive COCO instances adapters, product authentication and recovery."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from otuformer.data.coco_export import CocoExportError, encode_rle_mask
from otuformer.data.coco_export import mask_bbox_area
from otuformer.data.masks import decode_instance_mask, require_pycocotools
from otuformer.downstream.batch_resume import BatchJournal
from otuformer.downstream.segment import coco_exports, recovery
from otuformer.downstream.segment.artifacts import PredictionWriter, open_predictions
from otuformer.downstream.segment.records import (
    ClassSchema,
    ImagePrediction,
    MaskObject,
)

SEMANTIC_SCHEMA = ClassSchema.build(("Head", "Pronotum"), (7, 9))
DISCOVERY_SCHEMA = ClassSchema.build(("foreground",), (1,))
COCO_FILES = ("coco_instances.merged.json", "coco_instances.components.json")


def _mask_object(
    mask: np.ndarray,
    *,
    class_id: int,
    object_id: str,
    score: float = 0.75,
    score_basis: str = "mean-class-probability",
) -> MaskObject:
    bbox, area = mask_bbox_area(mask)
    return MaskObject(
        object_id=object_id,
        class_id=class_id,
        mask_rle=encode_rle_mask(mask),
        bbox_xywh=tuple(bbox),
        area=area,
        score=float(score),
        score_basis=score_basis,
    )


def _semantic_inputs():
    labels = np.zeros((5, 6), dtype=np.int32)
    support = np.ones((5, 6), dtype=bool)
    support[4, 5] = False
    first = np.zeros_like(support)
    first[1, 1] = first[1, 2] = True
    second = np.zeros_like(support)
    second[2, 1] = True
    third = np.zeros_like(support)
    third[3, 3] = third[3, 4] = True
    labels[first] = 1
    labels[second] = 1
    labels[third] = 2
    objects = (
        _mask_object(first, class_id=1, object_id="Head-1", score=0.8),
        _mask_object(second, class_id=1, object_id="Head-2", score=0.5),
        _mask_object(third, class_id=2, object_id="Pronotum-1", score=0.7),
    )
    return ImagePrediction("a.png", labels, support, objects=objects)


def _semantic_product(
    root: Path,
    *,
    requested_keys=("a.png",),
    with_journal: bool = False,
    representation: str = "both",
    mask_format: str = "rle",
    partial: bool = False,
):
    journal = None
    if with_journal:
        journal = BatchJournal.open(
            root,
            operation="predict",
            binding={"requested_keys": list(requested_keys)},
            resume=False,
        )
        journal.bind_source("a.png", "a" * 64)
    writer = PredictionWriter(
        root,
        task="semantic",
        schema=SEMANTIC_SCHEMA,
        provenance={"connectivity": 4},
        requested_keys=requested_keys,
        images={
            "a.png": {"width": 6, "height": 5, "image_sha256": "a" * 64},
            "b.png": {"width": 6, "height": 5, "image_sha256": "b" * 64},
        },
    )
    writer.add(_semantic_inputs(), journal=journal)
    failures = {"b.png": ("image_decode_failed",)} if partial else {}
    manifest = writer.finalize(
        status="partial" if partial else "complete",
        failures=failures,
        coco_representation=representation,
        coco_mask_format=mask_format,
    )
    return writer, journal, manifest


def _discover_inputs():
    support = np.ones((5, 5), dtype=bool)
    first_mask = np.zeros((5, 5), dtype=bool)
    first_mask[0, 0] = first_mask[4, 4] = True
    second_mask = np.zeros((5, 5), dtype=bool)
    second_mask[0, 0] = second_mask[0, 1] = True
    labels = np.where(first_mask | second_mask, 1, 0).astype(np.int32)
    objects = (
        _mask_object(
            first_mask,
            class_id=1,
            object_id="candidate-0001",
            score=1.0,
            score_basis="discovery-rank",
        ),
        _mask_object(
            second_mask,
            class_id=1,
            object_id="candidate-0002",
            score=0.5,
            score_basis="discovery-rank",
        ),
    )
    return ImagePrediction("a.png", labels, support, objects=objects)


def _discover_product(
    root: Path, *, representation: str = "both", mask_format: str = "rle"
):
    writer = PredictionWriter(
        root,
        task="discovery",
        schema=DISCOVERY_SCHEMA,
        provenance={"connectivity": 8},
        requested_keys=("a.png",),
        images={"a.png": {"width": 5, "height": 5, "image_sha256": "a" * 64}},
    )
    writer.add(_discover_inputs())
    return writer, writer.finalize(
        status="complete",
        coco_representation=representation,
        coco_mask_format=mask_format,
    )


def test_semantic_merged_and_components_are_lossless_and_additive(tmp_path):
    root = tmp_path / "product"
    writer = PredictionWriter(
        root,
        task="semantic",
        schema=SEMANTIC_SCHEMA,
        provenance={"connectivity": 4},
        requested_keys=("a.png",),
        images={"a.png": {"width": 6, "height": 5, "image_sha256": "a" * 64}},
    )
    writer.add(_semantic_inputs())
    before = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }
    manifest = writer.finalize(status="complete")
    assert manifest["status"] == "complete"
    expected_keys = {
        "format",
        "task",
        "status",
        "support_rule_version",
        "class_map",
        "output_bbox_format",
        "provenance",
        "requested_keys",
        "failures",
        "retry",
        "images",
        "objects_sha256",
        "per_image_sha256",
        "coco_exports",
    }
    assert set(manifest) == expected_keys
    for relative, payload in before.items():
        assert (root / relative).read_bytes() == payload
    for filename in COCO_FILES:
        assert (root / filename).is_file()
    assert manifest["coco_exports"]["representation"] == "both"
    exports = manifest["coco_exports"]["exports"]
    assert exports["merged"]["path"] == "coco_instances.merged.json"
    assert exports["components"]["path"] == "coco_instances.components.json"

    def load(name: str):
        payload = json.loads((root / name).read_text(encoding="utf-8"))
        entry = exports["merged" if "merged" in name else "components"]
        assert entry["sha256"] == hashlib.sha256((root / name).read_bytes()).hexdigest()
        assert entry["annotation_count"] == len(payload["annotations"])
        assert entry["category_count"] == len(payload["categories"])
        assert payload["info"]["otuformer"] == {
            "format": "otuformer-coco-instances",
            "task": "semantic",
            "representation": "merged" if "merged" in name else "components",
            "mask_format": "rle",
            "support_manifest": "prediction_manifest.json",
        }
        return payload

    merged = load("coco_instances.merged.json")
    components = load("coco_instances.components.json")
    assert merged["categories"] == [
        {"id": 7, "name": "Head"},
        {"id": 9, "name": "Pronotum"},
    ]
    assert [a["id"] for a in merged["annotations"]] == [1, 2]
    assert [a["category_id"] for a in merged["annotations"]] == [7, 9]
    inputs = _semantic_inputs()
    for index, class_id in enumerate((1, 2)):
        annotation = merged["annotations"][index]
        expected = inputs.support & (inputs.labels == class_id)
        assert np.array_equal(
            decode_instance_mask(annotation, 6, 5).astype(bool), expected
        )
        assert annotation["iscrowd"] == 0
        assert isinstance(annotation["segmentation"]["counts"], str)
        assert annotation["score_basis"] == "mean-class-probability"
    assert merged["annotations"][0]["score"] == pytest.approx((0.8 * 2 + 0.5) / 3)
    assert merged["annotations"][1]["score"] == pytest.approx(0.7)
    assert merged["images"] == [
        {
            "id": 1,
            "file_name": "a.png",
            "width": 6,
            "height": 5,
            "support_path": manifest["images"][0]["support_path"],
        }
    ]

    assert components["categories"] == merged["categories"]
    assert [a["id"] for a in components["annotations"]] == [1, 2, 3]
    assert [a["component_id"] for a in components["annotations"]] == [
        "Head-1",
        "Head-2",
        "Pronotum-1",
    ]
    assert [a["category_id"] for a in components["annotations"]] == [7, 7, 9]
    for annotation, obj in zip(components["annotations"], inputs.objects):
        assert annotation["segmentation"] == obj.mask_rle
        assert annotation["bbox"] == list(obj.bbox_xywh)
        assert annotation["area"] == obj.area
        assert annotation["score"] == pytest.approx(obj.score)
        assert annotation["score_basis"] == obj.score_basis


def test_semantic_single_representation_and_deterministic_order(tmp_path):
    for representation, expected_file in (
        ("merged", COCO_FILES[0]),
        ("components", COCO_FILES[1]),
    ):
        root = tmp_path / representation
        _, _, manifest = _semantic_product(root, representation=representation)
        assert set(manifest["coco_exports"]["exports"]) == {representation}
        assert {
            path.name for path in root.iterdir() if path.name.startswith("coco_")
        } == {expected_file}
        first_bytes = (root / expected_file).read_bytes()
        other = tmp_path / f"{representation}-again"
        _semantic_product(other, representation=representation)
        assert first_bytes == (other / expected_file).read_bytes()


def test_historical_manifest_without_coco_exports_still_opens(tmp_path):
    root = tmp_path / "historical"
    _, _, manifest = _semantic_product(root)
    historical = {key: value for key, value in manifest.items() if key != "coco_exports"}
    (root / "prediction_manifest.json").write_text(
        json.dumps(historical, sort_keys=True), encoding="utf-8"
    )
    for filename in COCO_FILES:
        (root / filename).unlink()
    product = open_predictions(root, expected_task="semantic")
    assert product.status == "complete"
    assert product.read("a.png").labels.shape == (5, 6)


def test_open_predictions_rejects_missing_or_tampered_coco_files(tmp_path):
    root = tmp_path / "tamper"
    _semantic_product(root)
    (root / "coco_instances.merged.json").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="digest"):
        open_predictions(root)

    root = tmp_path / "missing"
    _semantic_product(root)
    (root / "coco_instances.components.json").unlink()
    with pytest.raises(ValueError, match="digest"):
        open_predictions(root)


def test_discover_merged_preserves_identity_overlap_and_components_split_eight_connected(
    tmp_path,
):
    root = tmp_path / "discover"
    _, manifest = _discover_product(root)
    merged = json.loads((root / "coco_instances.merged.json").read_text())
    components = json.loads((root / "coco_instances.components.json").read_text())
    assert merged["categories"] == [{"id": 1, "name": "foreground-candidate"}]
    assert components["categories"] == merged["categories"]
    assert [a["id"] for a in merged["annotations"]] == [1, 2]
    assert [a["candidate_id"] for a in merged["annotations"]] == [
        "candidate-0001",
        "candidate-0002",
    ]
    assert [a["score"] for a in merged["annotations"]] == [1.0, 0.5]
    assert all(
        a["score_basis"] == "discovery-rank" for a in merged["annotations"]
    )
    decoded = [
        decode_instance_mask(annotation, 5, 5).astype(bool)
        for annotation in merged["annotations"]
    ]
    expected_first = np.zeros((5, 5), dtype=bool)
    expected_first[0, 0] = expected_first[4, 4] = True
    expected_second = np.zeros((5, 5), dtype=bool)
    expected_second[0, 0] = expected_second[0, 1] = True
    assert np.array_equal(decoded[0], expected_first)
    assert np.array_equal(decoded[1], expected_second)
    assert bool((decoded[0] & decoded[1]).any())  # overlap is preserved, not unioned
    assert not np.array_equal(decoded[0] | decoded[1], decoded[0])

    # Candidate 1 has two far-apart 8-connected components; candidate 2 one.
    assert [a["id"] for a in components["annotations"]] == [1, 2, 3]
    assert [a["candidate_id"] for a in components["annotations"]] == [
        "candidate-0001",
        "candidate-0001",
        "candidate-0002",
    ]
    assert [a["component_id"] for a in components["annotations"]] == [
        "candidate-0001-component-0001",
        "candidate-0001-component-0002",
        "candidate-0002-component-0001",
    ]
    assert all(a["score"] == 1.0 for a in components["annotations"][:2])
    assert components["annotations"][2]["score"] == 0.5
    component_masks = [
        decode_instance_mask(annotation, 5, 5).astype(bool)
        for annotation in components["annotations"]
    ]
    assert all(int(mask.sum()) > 0 for mask in component_masks)
    assert not bool((component_masks[0] & component_masks[1]).any())
    assert np.array_equal(component_masks[0] | component_masks[1], decoded[0])
    assert np.array_equal(component_masks[2], decoded[1])
    assert manifest["coco_exports"]["exports"]["components"]["annotation_count"] == 3
    assert manifest["coco_exports"]["exports"]["merged"]["annotation_count"] == 2


def _region_inputs():
    labels = np.zeros((4, 5), dtype=np.int32)
    support = np.ones((4, 5), dtype=bool)
    first = np.zeros_like(support)
    first[0, 0] = first[0, 1] = True
    second = np.zeros_like(support)
    second[2, 3] = True
    labels[first] = 1
    labels[second] = 2
    objects = (
        _mask_object(
            first,
            class_id=1,
            object_id="component-1",
            score=0.6,
            score_basis="mean_cosine_similarity_shifted_0_1",
        ),
        _mask_object(
            second,
            class_id=2,
            object_id="component-2",
            score=0.8,
            score_basis="mean_cosine_similarity_shifted_0_1",
        ),
    )
    return ImagePrediction("a.png", labels, support, objects=objects)


def test_region_writer_local_mode_uses_generic_category_and_local_cluster_extension(tmp_path):
    root = tmp_path / "local-regions"
    schema = ClassSchema.build(("cluster-1", "cluster-2"), (1, 2))
    writer = PredictionWriter(
        root,
        task="regions",
        schema=schema,
        provenance={"mode": "single-image", "connectivity": 8},
        requested_keys=("a.png",),
        images={"a.png": {"width": 5, "height": 4, "image_sha256": "a" * 64}},
    )
    writer.add(_region_inputs())
    manifest = writer.finalize(status="complete")
    merged = json.loads((root / "coco_instances.merged.json").read_text())
    components = json.loads((root / "coco_instances.components.json").read_text())
    assert merged["categories"] == [{"id": 1, "name": "discovered-region"}]
    assert components["categories"] == merged["categories"]
    assert [a["category_id"] for a in merged["annotations"]] == [1, 1]
    assert [a["image_local_cluster_id"] for a in merged["annotations"]] == [1, 2]
    assert [a["image_local_cluster_id"] for a in components["annotations"]] == [1, 2]
    assert all("prototype_id" not in a for a in merged["annotations"])
    assert manifest["coco_exports"]["representation"] == "both"
    open_predictions(root, expected_task="regions")


def test_region_writer_cross_image_mode_uses_cluster_categories_and_prototype_id(tmp_path):
    root = tmp_path / "cross-regions"
    schema = ClassSchema.build(("cluster-0001", "cluster-0002"), (1, 2))
    writer = PredictionWriter(
        root,
        task="regions",
        schema=schema,
        provenance={"mode": "cross-image", "connectivity": 8},
        requested_keys=("a.png",),
        images={"a.png": {"width": 5, "height": 4, "image_sha256": "a" * 64}},
    )
    writer.add(_region_inputs())
    writer.finalize(status="complete")
    merged = json.loads((root / "coco_instances.merged.json").read_text())
    components = json.loads((root / "coco_instances.components.json").read_text())
    assert merged["categories"] == [
        {"id": 1, "name": "cluster-0001"},
        {"id": 2, "name": "cluster-0002"},
    ]
    assert [a["category_id"] for a in merged["annotations"]] == [1, 2]
    assert [a["prototype_id"] for a in merged["annotations"]] == [1, 2]
    assert [a["category_id"] for a in components["annotations"]] == [1, 2]
    assert [a["prototype_id"] for a in components["annotations"]] == [1, 2]
    assert all("image_local_cluster_id" not in a for a in merged["annotations"])
    open_predictions(root, expected_task="regions")


def test_discover_product_is_deterministic(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _discover_product(first)
    _discover_product(second)
    for filename in COCO_FILES:
        assert (first / filename).read_bytes() == (second / filename).read_bytes()


def test_partial_product_exports_successful_rows_and_stays_authenticated(tmp_path):
    root = tmp_path / "partial"
    _, _, manifest = _semantic_product(
        root, requested_keys=("a.png", "b.png"), partial=True
    )
    assert manifest["status"] == "partial"
    assert "coco_exports" in manifest
    merged = json.loads((root / "coco_instances.merged.json").read_text())
    assert [image["file_name"] for image in merged["images"]] == ["a.png"]
    assert len(merged["annotations"]) == 2
    product = open_predictions(root, expected_task="semantic")
    assert product.status == "partial"
    for name in COCO_FILES:
        assert manifest["coco_exports"]["exports"]["merged" if "merged" in name else "components"][
            "sha256"
        ] == hashlib.sha256((root / name).read_bytes()).hexdigest()


def test_coco_failure_prevents_manifest_and_publication(tmp_path, monkeypatch):
    root = tmp_path / "failure"
    journal = BatchJournal.open(
        root, operation="predict", binding={"requested_keys": ["a.png"]}, resume=False
    )
    journal.bind_source("a.png", "a" * 64)
    writer = PredictionWriter(
        root,
        task="semantic",
        schema=SEMANTIC_SCHEMA,
        provenance={"connectivity": 4},
        requested_keys=("a.png",),
        images={"a.png": {"width": 6, "height": 5, "image_sha256": "a" * 64}},
    )
    writer.add(_semantic_inputs(), journal=journal)

    def fail_write(*args, **kwargs):
        raise OSError("coco write failed")

    monkeypatch.setattr(coco_exports, "write_coco_document", fail_write)
    with pytest.raises(OSError, match="coco write failed"):
        writer.finalize(status="complete")
    assert not (root / "prediction_manifest.json").exists()
    assert not (root / ".batch-resume/final.json").exists()
    with pytest.raises((ValueError, FileNotFoundError)):
        recovery.publish(journal, root, complete=True)
    assert not (root / ".batch-resume/final.json").exists()


def test_recovery_publish_authenticates_coco_exports_and_rejects_partial(tmp_path):
    root = tmp_path / "publish"
    _, journal, _ = _semantic_product(root, with_journal=True)
    assert journal is not None
    recovery.publish(journal, root, complete=True)
    receipt = journal.require_publication()
    for filename in COCO_FILES:
        assert filename in receipt["files"]
        assert receipt["files"][filename] == hashlib.sha256(
            (root / filename).read_bytes()
        ).hexdigest()
    (root / "coco_instances.merged.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="incomplete"):
        journal.require_publication()

    partial_root = tmp_path / "partial-publish"
    _, partial_journal, manifest = _semantic_product(
        partial_root,
        requested_keys=("a.png", "b.png"),
        with_journal=False,
        partial=True,
    )
    assert manifest["status"] == "partial"
    incomplete = BatchJournal.open(
        partial_root,
        operation="predict",
        binding={"requested_keys": ["a.png", "b.png"]},
        resume=False,
    )
    with pytest.raises(ValueError, match="incomplete"):
        recovery.publish(incomplete, partial_root, complete=True)
    assert not (partial_root / ".batch-resume/final.json").exists()


def test_missing_optional_decoder_fails_preflight_with_actionable_message(tmp_path, monkeypatch):
    from otuformer.data.masks import INSTALL_HINT, MaskDependencyError
    from otuformer.downstream.segment.inputs import SegmentInputError
    from otuformer.downstream.segment.runtime import validate_request

    def missing_decoder():
        raise MaskDependencyError(INSTALL_HINT)

    monkeypatch.setattr(coco_exports, "require_pycocotools", missing_decoder)
    with pytest.raises(SegmentInputError, match="annotations") as exc:
        validate_request(
            "predict",
            {"out_dir": tmp_path / "out", "coco_representation": "both"},
        )
    assert exc.value.code == "missing_dependency"
    assert not (tmp_path / "out").exists()


def test_invalid_coco_representation_fails_before_manifest(tmp_path):
    root = tmp_path / "reject"
    writer = PredictionWriter(
        root,
        task="semantic",
        schema=SEMANTIC_SCHEMA,
        provenance={"connectivity": 4},
        requested_keys=("a.png",),
        images={"a.png": {"width": 6, "height": 5, "image_sha256": "a" * 64}},
    )
    writer.add(_semantic_inputs())
    with pytest.raises(ValueError, match="coco_representation"):
        writer.finalize(status="complete", coco_representation="merged-only")
    assert not (root / "prediction_manifest.json").exists()

def test_polygon_export_is_additive_and_preserves_rle_and_extensions(tmp_path):
    root = tmp_path / "product"
    _, _, manifest = _semantic_product(
        root, representation="both", mask_format="both"
    )
    assert manifest["coco_exports"]["mask_format"] == "both"
    assert manifest["coco_exports"]["polygon_fidelity"] == "exact_or_holes_filled"
    exports = manifest["coco_exports"]["exports"]
    assert set(exports) == {"merged", "components", "merged.polygon", "components.polygon"}
    for key in ("merged.polygon", "components.polygon"):
        assert exports[key]["hole_annotation_count"] == 0
        assert exports[key]["filled_hole_pixels"] == 0
    assert exports["merged.polygon"]["path"] == "coco_instances.merged.polygon.json"
    assert exports["components.polygon"]["path"] == "coco_instances.components.polygon.json"
    # RLE filenames and document payload remain available beside polygons.
    for name in ("merged", "components", "merged.polygon", "components.polygon"):
        assert exports[name]["sha256"] == hashlib.sha256(
            (root / exports[name]["path"]).read_bytes()
        ).hexdigest()
    polygon_merged = json.loads(
        (root / "coco_instances.merged.polygon.json").read_text(encoding="utf-8")
    )
    rle_merged = json.loads(
        (root / "coco_instances.merged.json").read_text(encoding="utf-8")
    )
    assert polygon_merged["info"]["otuformer"]["mask_format"] == "polygon"
    assert polygon_merged["info"]["otuformer"]["polygon_fidelity"] == "exact_or_holes_filled"
    assert polygon_merged["info"]["otuformer"]["hole_annotation_count"] == 0
    assert polygon_merged["info"]["otuformer"]["filled_hole_pixels"] == 0
    assert rle_merged["info"]["otuformer"]["mask_format"] == "rle"
    assert "polygon_fidelity" not in rle_merged["info"]["otuformer"]
    assert polygon_merged["images"] == rle_merged["images"]
    assert polygon_merged["categories"] == rle_merged["categories"]
    assert len(polygon_merged["annotations"]) == len(rle_merged["annotations"])
    for polygon_ann, rle_ann in zip(
        polygon_merged["annotations"], rle_merged["annotations"]
    ):
        assert polygon_ann["id"] == rle_ann["id"]
        assert polygon_ann["image_id"] == rle_ann["image_id"]
        assert polygon_ann["category_id"] == rle_ann["category_id"]
        assert polygon_ann["bbox"] == rle_ann["bbox"]
        assert polygon_ann["area"] == rle_ann["area"]
        assert polygon_ann["score"] == rle_ann["score"]
        assert isinstance(polygon_ann["segmentation"], list)
        assert np.array_equal(
            decode_instance_mask(polygon_ann, 6, 5).astype(bool),
            decode_instance_mask(rle_ann, 6, 5).astype(bool),
        )
    # Existing loader verifies all four listed exports and rejects tampering.
    reopened = open_predictions(root, expected_task="semantic")
    assert reopened.manifest["coco_exports"]["mask_format"] == "both"
    (root / "coco_instances.components.polygon.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        open_predictions(root, expected_task="semantic")


def test_polygon_only_and_discovery_component_extensions(tmp_path):
    root = tmp_path / "discovery"
    _, manifest = _discover_product(
        root, representation="merged", mask_format="polygon"
    )
    assert manifest["coco_exports"]["mask_format"] == "polygon"
    assert manifest["coco_exports"]["polygon_fidelity"] == "exact_or_holes_filled"
    assert set(manifest["coco_exports"]["exports"]) == {"merged.polygon"}
    assert manifest["coco_exports"]["exports"]["merged.polygon"]["hole_annotation_count"] == 0
    assert manifest["coco_exports"]["exports"]["merged.polygon"]["filled_hole_pixels"] == 0
    assert not (root / "coco_instances.merged.json").exists()
    polygon_doc = json.loads(
        (root / "coco_instances.merged.polygon.json").read_text(encoding="utf-8")
    )
    assert {a["candidate_id"] for a in polygon_doc["annotations"]} == {
        "candidate-0001",
        "candidate-0002",
    }
    assert all(isinstance(a["segmentation"], list) for a in polygon_doc["annotations"])
    open_predictions(root, expected_task="discovery")


def test_polygon_export_fills_holes_and_records_fidelity_metadata(tmp_path):
    root = tmp_path / "holed"
    writer = PredictionWriter(
        root,
        task="semantic",
        schema=SEMANTIC_SCHEMA,
        provenance={"connectivity": 4},
        requested_keys=("a.png",),
        images={"a.png": {"width": 6, "height": 5, "image_sha256": "a" * 64}},
    )
    labels = np.zeros((5, 6), dtype=np.int32)
    support = np.ones((5, 6), dtype=bool)
    mask = np.zeros((5, 6), dtype=bool)
    mask[1:4, 1:4] = True
    mask[2, 2] = False
    labels[mask] = 1
    writer.add(
        ImagePrediction(
            "a.png",
            labels,
            support,
            objects=(_mask_object(mask, class_id=1, object_id="Head-1"),),
        )
    )
    manifest = writer.finalize(status="complete", coco_mask_format="both")
    assert manifest["coco_exports"]["mask_format"] == "both"
    assert manifest["coco_exports"]["polygon_fidelity"] == "exact_or_holes_filled"
    for key in ("merged.polygon", "components.polygon"):
        entry = manifest["coco_exports"]["exports"][key]
        assert entry["hole_annotation_count"] == 1
        assert entry["filled_hole_pixels"] == 1

    rle_doc = json.loads(
        (root / "coco_instances.merged.json").read_text(encoding="utf-8")
    )
    polygon_doc = json.loads(
        (root / "coco_instances.merged.polygon.json").read_text(encoding="utf-8")
    )
    rle_annotation = rle_doc["annotations"][0]
    polygon_annotation = polygon_doc["annotations"][0]
    assert rle_annotation["area"] == 8
    assert polygon_annotation["area"] == 9
    assert polygon_annotation["bbox"] == [1, 1, 3, 3]
    assert polygon_annotation["polygon_fidelity"] == "holes_filled"
    assert polygon_annotation["filled_hole_pixels"] == 1
    assert isinstance(polygon_annotation["segmentation"], list)
    filled = mask.copy()
    filled[2, 2] = True
    assert np.array_equal(
        decode_instance_mask(polygon_annotation, 6, 5).astype(bool), filled
    )
    assert np.array_equal(
        decode_instance_mask(rle_annotation, 6, 5).astype(bool), mask
    )
    assert polygon_doc["info"]["otuformer"]["polygon_fidelity"] == "exact_or_holes_filled"
    assert polygon_doc["info"]["otuformer"]["hole_annotation_count"] == 1
    assert polygon_doc["info"]["otuformer"]["filled_hole_pixels"] == 1
    assert "polygon_fidelity" not in rle_doc["info"]["otuformer"]
    open_predictions(root, expected_task="semantic")


def test_polygon_export_failure_names_image_and_extension_identity(tmp_path, monkeypatch):
    root = tmp_path / "failure"
    writer = PredictionWriter(
        root,
        task="discovery",
        schema=DISCOVERY_SCHEMA,
        provenance={"connectivity": 8},
        requested_keys=("a.png",),
        images={"a.png": {"width": 5, "height": 5, "image_sha256": "a" * 64}},
    )
    writer.add(_discover_inputs())

    def fail(mask):
        raise CocoExportError("polygon_roundtrip_mismatch", "injected polygon failure")

    monkeypatch.setattr(coco_exports, "encode_polygon_mask", fail)
    with pytest.raises(CocoExportError) as exc:
        writer.finalize(status="complete", coco_representation="merged", coco_mask_format="polygon")
    assert exc.value.code == "polygon_roundtrip_mismatch"
    assert "polygon export failed for image 'a.png'" in str(exc.value)
    assert "candidate_id=candidate-0001" in str(exc.value)
    assert "--coco-mask-format rle" in str(exc.value)
    assert not (root / "prediction_manifest.json").exists()
