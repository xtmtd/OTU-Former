"""Exemplar prediction product writer, reader and component contracts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from otuformer.downstream.segment.exemplar.artifacts import (
    PRODUCT_ARTIFACT_VERSION,
    PRODUCT_SCHEMA_VERSION,
    PRODUCT_TASK_TYPE,
    ExemplarComponent,
    build_components,
    _component_groups,
    open_exemplar_product,
    write_exemplar_product,
)
from otuformer.downstream.segment.exemplar.runtime import ExemplarPredictionRecord
from otuformer.downstream.segment.artifacts import open_predictions


def _manifest(**overrides):
    payload = {
        "task_type": PRODUCT_TASK_TYPE,
        "schema_version": PRODUCT_SCHEMA_VERSION,
        "artifact_version": PRODUCT_ARTIFACT_VERSION,
        "source": {
            "checkpoint_sha256": "a" * 64,
            "spatial_input": None,
            "basis_artifact": None,
            "basis_artifact_sha256": None,
            "save_basis": None,
        },
        "feature_identity": {"checkpoint_sha256": "a" * 64},
        "feature_recipe": {"kind": "single-stage", "aggregation": "per-layer"},
        "concept": "Head",
        "dataset_id": "Lucaninae-v2",
        "species_condition": "same-species",
        "references": [
            {
                "image_key": "ref-a.png",
                "annotation_id": "1",
                "image_sha256": "b" * 64,
                "mask_sha256": "c" * 64,
                "box_xyxy": [1, 1, 8, 8],
                "point_xy": [4, 4],
                "species": "spA",
            }
        ],
        "reference_manifest": {
            "path": "/fixture/manifest.json",
            "sha256": "d" * 64,
            "identity_digest": "e" * 64,
        },
        "condition": {
            "support_type": "mask",
            "reference_mode": "multi-shot",
            "fusion_mode": "prototype",
        },
        "feature_view": "raw",
        "method": {
            "name": "insid3-style-prototype-averaging",
            "official": True,
            "extension": False,
            "implementation_version": "exemplar-v1",
        },
        "basis": None,
        "rank_selection": None,
        "component_export": {"enabled": True, "connectivity": 8},
        "counts_declaration": {
            "column": "candidate_count",
            "semantics": "candidate-components",
        },
        "output_settings": {
            "coco_representation": "both",
            "coco_mask_format": "rle",
            "save_object_crops": "none",
            "megaregion_distance_px": 5.0,
            "save_masked_image": "none",
            "save_overlay": "none",
            "output_bbox_format": "xywh",
        },
        "provenance": {
            "implementation_identity": {"component": "test"},
            "removed_invalid_references": [],
            "reference_ids": ["ref-a.png"],
            "excluded_calibration_image_ids": [],
            "binding": {"binding_sha256": "f" * 64, "source_roles": {}},
        },
    }
    payload.update(overrides)
    return payload


def _record(
    key="t1.png",
    *,
    labels,
    status="found",
    score=0.8,
    score_basis="max-accepted-cluster-combined",
    clusters=(),
    reference_results=(),
    diagnostics=None,
    support=None,
):
    labels_array = np.asarray(labels, dtype=np.uint8)
    support_array = (
        np.ones(labels_array.shape, dtype=bool)
        if support is None
        else np.asarray(support, dtype=bool)
    )
    return ExemplarPredictionRecord(
        image_key=key,
        width=int(labels_array.shape[1]),
        height=int(labels_array.shape[0]),
        labels=labels_array,
        support=support_array,
        status=status,
        score=score,
        score_basis=score_basis,
        diagnostics=diagnostics or {"feature_view": "raw", "fusion_mode": "prototype"},
        reference_results=tuple(reference_results),
        component_clusters=tuple(clusters),
    )


def _two_component_masks():
    labels = np.zeros((8, 8), dtype=np.uint8)
    labels[0:2, 0:2] = 1
    labels[4:6, 4:6] = 1
    mask_a = np.zeros((8, 8), dtype=bool)
    mask_a[0:2, 0:2] = True
    mask_b = np.zeros((8, 8), dtype=bool)
    mask_b[4:6, 4:6] = True
    return labels, mask_a, mask_b


def test_component_builder_connectivity_ordering_ties_and_fallback():
    labels, mask_a, mask_b = _two_component_masks()
    components = build_components(
        labels,
        connectivity=8,
        score=0.8,
        score_basis="max-accepted-cluster-combined",
        component_clusters=(
            {"cluster_id": 0, "score": 0.25, "mask": mask_a},
            {"cluster_id": 1, "score": 0.75, "mask": mask_b},
        ),
    )
    assert [component.score for component in components] == [
        pytest.approx(0.75),
        pytest.approx(0.25),
    ]
    assert [component.rank for component in components] == [1, 2]
    assert all(component.score_basis == "max-accepted-cluster-combined" for component in components)
    assert components[0].area == 4 and components[0].bbox_xywh == (4, 4, 2, 2)
    assert components[1].bbox_xywh == (0, 0, 2, 2)

    # Equal scores tie by stable component id (scan order).
    tied = build_components(
        labels,
        connectivity=8,
        score=0.8,
        score_basis="max-accepted-cluster-combined",
        component_clusters=(
            {"cluster_id": 0, "score": 0.5, "mask": mask_a},
            {"cluster_id": 1, "score": 0.5, "mask": mask_b},
        ),
    )
    assert [(c.component_id, c.rank, c.score) for c in tied] == [
        ("component-0001", 1, pytest.approx(0.5)),
        ("component-0002", 2, pytest.approx(0.5)),
    ]

    # Fallback-only mask has null score/rank and fallback basis.
    fallback = build_components(
        labels,
        connectivity=8,
        score=None,
        score_basis="candidate-support-fallback",
        fallback=True,
    )
    assert all(c.score is None and c.rank is None for c in fallback)
    assert all(c.score_basis == "candidate-support-fallback" for c in fallback)

    # 4- vs 8-connectivity partitions diagonal-touching pixels differently.
    diagonal = np.zeros((4, 4), dtype=np.uint8)
    diagonal[0, 0] = 1
    diagonal[1, 1] = 1
    four = build_components(
        diagonal, connectivity=4, score=0.5, score_basis="max-accepted-cluster-combined"
    )
    eight = build_components(
        diagonal, connectivity=8, score=0.5, score_basis="max-accepted-cluster-combined"
    )
    assert len(four) == 2 and len(eight) == 1
    assert all(c.score is None for c in four)  # no contributing cluster masks supplied


def test_product_round_trip_components_scores_counts_and_not_found(tmp_path):
    labels, mask_a, mask_b = _two_component_masks()
    found = _record(
        "t1.png",
        labels=labels,
        clusters=(
            {"cluster_id": 0, "score": 0.25, "mask": mask_a},
            {"cluster_id": 1, "score": 0.75, "mask": mask_b},
        ),
    )
    empty = _record(
        "t2.png",
        labels=np.zeros((6, 5), dtype=np.uint8),
        status="not_found",
        score=None,
        score_basis=None,
    )
    root = tmp_path / "product"
    manifest = _manifest()
    product = write_exemplar_product(root, manifest, [found, empty])
    assert product.requested_keys == ("t1.png", "t2.png")
    reopened = open_exemplar_product(root)
    assert reopened.requested_keys == ("t1.png", "t2.png")
    first = reopened.records["t1.png"]
    assert first.status == "found" and first.score == 0.8
    assert first.prediction.labels.shape == (8, 8)
    assert first.prediction.support.all()
    assert first.mask_path == "labels/t1.png"
    assert first.support_path is None
    assert len(first.components) == 2
    assert all(isinstance(component, ExemplarComponent) for component in first.components)
    assert [c.rank for c in first.components] == [1, 2]
    assert [c.score for c in first.components] == [pytest.approx(0.75), pytest.approx(0.25)]
    assert first.prediction.objects == ()
    second = reopened.records["t2.png"]
    assert second.status == "not_found" and second.score is None and second.score_basis is None
    assert second.components == ()
    assert not second.prediction.labels.any()
    assert second.prediction.support.all()
    rows = [
        json.loads(line)
        for line in (root / "predictions.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [row["image_key"] for row in rows] == ["t1.png", "t2.png"]
    for row in rows:
        assert {"image_key", "width", "height", "mask_path", "support_path", "status", "score", "score_basis", "components"} <= set(row)
    assert reopened.manifest["task_type"] == "exemplar"
    assert reopened.manifest["schema_version"] == "otuformer.segment.exemplar.v1"
    assert reopened.manifest["artifact_version"] == 1
    assert reopened.manifest["condition"]["support_type"] == "mask"
    assert reopened.manifest["counts_declaration"] == {
        "column": "candidate_count",
        "semantics": "candidate-components",
    }
    assert reopened.manifest_sha256 == product.manifest_sha256
    assert (root / "coco_instances.merged.json").is_file()
    assert (root / "coco_instances.components.json").is_file()
    coco_payload = json.loads(
        (root / "coco_instances.merged.json").read_text()
    )
    assert coco_payload["categories"][0]["name"] == "Head"
    assert len(coco_payload["images"]) == 2
    assert set(reopened.manifest["coco_exports"]["exports"]) == {
        "merged",
        "components",
    }
    assert reopened.manifest["per_image_sha256"]
    assert reopened.manifest["objects_sha256"]

    # Fallback row components carry null score/rank and fallback basis.
    fallback_root = tmp_path / "fallback"
    fallback = _record(
        "t1.png",
        labels=labels,
        score=None,
        score_basis="candidate-support-fallback",
        diagnostics={"fallback": True, "fallback_reason": "no-matched-cluster"},
    )
    write_exemplar_product(
        fallback_root,
        _manifest(component_export={"enabled": True, "connectivity": 8}, counts_declaration=None),
        [fallback],
    )
    reopened_fallback = open_exemplar_product(fallback_root)
    record = reopened_fallback.records["t1.png"]
    assert record.status == "found" and record.score is None
    assert record.score_basis == "candidate-support-fallback"
    assert all(c.score is None and c.rank is None for c in record.components)
    assert all(c.score_basis == "candidate-support-fallback" for c in record.components)

    # Additive optional fields are tolerated within the same schema version.
    extra_manifest = _manifest()
    extra_manifest["optional_extension"] = {"a": 1}
    extra_root = tmp_path / "extra"
    write_exemplar_product(extra_root, extra_manifest, [found])
    path = extra_root / "predictions.jsonl"
    row = json.loads(path.read_text().splitlines()[0])
    row["optional_record_extension"] = True
    path.write_text(json.dumps(row) + "\n")
    open_exemplar_product(extra_root)


def test_product_reader_rejects_schema_missing_fields_paths_and_consistency(tmp_path):
    labels, mask_a, mask_b = _two_component_masks()
    record = _record(
        "t1.png",
        labels=labels,
        clusters=(
            {"cluster_id": 0, "score": 0.25, "mask": mask_a},
            {"cluster_id": 1, "score": 0.75, "mask": mask_b},
        ),
    )
    good = tmp_path / "good"
    write_exemplar_product(good, _manifest(), [record])
    for overrides in (
        {"task_type": "semantic"},
        {"schema_version": "otuformer.segment.exemplar.v2"},
        {"artifact_version": 2},
        {"feature_view": "other"},
        {"component_export": {"enabled": True, "connectivity": 6}},
        {"counts_declaration": {"column": "x", "semantics": "instances"}},
        {"component_export": {"enabled": False, "connectivity": 8}},
        {"method": {"name": "x", "official": True, "extension": True, "implementation_version": "1"}},
    ):
        manifest = json.loads((good / "manifest.json").read_text())
        manifest.update(overrides)
        if overrides.get("component_export", {}).get("enabled") is False:
            manifest["counts_declaration"] = None
        import shutil

        bad = tmp_path / f"bad-{len(list(tmp_path.glob('bad-*')))}"
        shutil.copytree(good, bad)
        (bad / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(ValueError):
            open_exemplar_product(bad)

    missing_manifest = json.loads((good / "manifest.json").read_text())
    missing_manifest.pop("concept")
    (good / "manifest.json").write_text(json.dumps(missing_manifest))
    with pytest.raises(ValueError, match="missing"):
        open_exemplar_product(good)

    # Restore a valid product then mutate row/mask/component consistency.
    def fresh(name):
        root = tmp_path / name
        write_exemplar_product(root, _manifest(), [record])
        return root

    bad_row = fresh("bad-row")
    row_path = bad_row / "predictions.jsonl"
    row = json.loads(row_path.read_text())
    row["mask_path"] = "../escape.png"
    row_path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="escaping|outside"):
        open_exemplar_product(bad_row)

    bad_status = fresh("bad-status")
    row = json.loads((bad_status / "predictions.jsonl").read_text())
    row["status"] = "not_found"
    (bad_status / "predictions.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="not_found"):
        open_exemplar_product(bad_status)

    bad_png = fresh("bad-png")
    from PIL import Image

    Image.fromarray(np.full((8, 8), 2, dtype=np.uint8), mode="L").save(
        bad_png / "labels/t1.png"
    )
    with pytest.raises(ValueError, match="0/1"):
        open_exemplar_product(bad_png)

    bad_support = tmp_path / "bad-support"
    support_manifest = _manifest()
    support_manifest["output_settings"]["save_support"] = "png"
    write_exemplar_product(bad_support, support_manifest, [record])
    Image.fromarray(np.full((8, 8), 7, dtype=np.uint8), mode="L").save(
        bad_support / "labels/t1.support.png"
    )
    import hashlib

    row_path = bad_support / "predictions.jsonl"
    row = json.loads(row_path.read_text())
    row["support_sha256"] = hashlib.sha256(
        (bad_support / "labels/t1.support.png").read_bytes()
    ).hexdigest()
    row_path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="0/255"):
        open_exemplar_product(bad_support)

    bad_component = fresh("bad-component")
    row = json.loads((bad_component / "predictions.jsonl").read_text())
    row["components"][0]["area"] = 99
    (bad_component / "predictions.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="area"):
        open_exemplar_product(bad_component)

    bad_rank = fresh("bad-rank")
    row = json.loads((bad_rank / "predictions.jsonl").read_text())
    row["components"][0]["rank"] = 2
    row["components"][1]["rank"] = 1
    (bad_rank / "predictions.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="order|rank"):
        open_exemplar_product(bad_rank)

    symlink_root = fresh("symlink-root")
    target = tmp_path / "outside-label.png"
    target.write_bytes((symlink_root / "labels/t1.png").read_bytes())
    (symlink_root / "labels/t1.png").unlink()
    (symlink_root / "labels/t1.png").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        open_exemplar_product(symlink_root)

    # Empty-row component requirement when export is enabled.
    empty_found = _record(
        "t1.png",
        labels=np.zeros((8, 8), dtype=np.uint8),
        status="not_found",
        score=None,
        score_basis=None,
    )
    good_empty = tmp_path / "empty-good"
    write_exemplar_product(good_empty, _manifest(), [empty_found])
    open_exemplar_product(good_empty)


def test_enabled_export_families_render_and_report_managed_files(tmp_path):
    labels, mask_a, mask_b = _two_component_masks()
    rgb = np.full((8, 8, 3), 120, dtype=np.uint8)
    record = _record(
        "t1.png",
        labels=labels,
        clusters=(
            {"cluster_id": 0, "score": 0.25, "mask": mask_a},
            {"cluster_id": 1, "score": 0.75, "mask": mask_b},
        ),
    )
    from otuformer.downstream.segment.exemplar.artifacts import write_record_files

    for mode in ("separate", "sheet", "megacrops"):
        root = tmp_path / f"crops-{mode}"
        row, _components, files = write_record_files(
            root,
            record,
            export_components=True,
            connectivity=8,
            rgb=rgb,
            save_object_crops=mode,
            megaregion_distance_px=5.0,
        )
        written = sorted(path.relative_to(root).as_posix() for path in files)
        if mode == "separate":
            assert "crops/t1-component-0001.png" in written
            assert "crops/t1-component-0002.png" in written
        elif mode == "sheet":
            assert "crops/t1.png" in written
        else:
            assert any(
                name.startswith("crops/t1-megaregion-")
                for name in written
            )
        assert row["exports"]["crops"]
        for path in files:
            assert path.is_file()

    for mode in ("binary", "color", "black"):
        root = tmp_path / f"masked-{mode}"
        row, _components, files = write_record_files(
            root,
            record,
            export_components=True,
            connectivity=8,
            rgb=rgb,
            save_masked_image=mode,
        )
        assert (root / "masked/t1.png").is_file()
        assert row["exports"]["masked_image"] == "masked/t1.png"
        assert (root / "masked/t1.png") in files

    for mode in ("color", "color-fill", "monochrome"):
        root = tmp_path / f"overlay-{mode}"
        row, _components, files = write_record_files(
            root,
            record,
            export_components=True,
            connectivity=8,
            rgb=rgb,
            save_overlay=mode,
        )
        assert (root / "overlay/t1.png").is_file()
        assert row["exports"]["overlay"] == "overlay/t1.png"
        assert (root / "overlay/t1.png") in files

    # Crop and overlay exports derive transient components when persisted
    # component export is disabled; persisted components stay empty.
    transient_root = tmp_path / "transient"
    row, components, files = write_record_files(
        transient_root,
        record,
        export_components=False,
        connectivity=8,
        rgb=rgb,
        save_object_crops="separate",
        save_overlay="color",
    )
    assert components == () and row["components"] == []
    written = {path.relative_to(transient_root).as_posix() for path in files}
    assert "crops/t1-component-0001.png" in written
    assert "crops/t1-component-0002.png" in written
    assert "overlay/t1.png" in written
    assert row["exports"]["crops"]
    assert row["exports"]["overlay"] == "overlay/t1.png"
    manifest = _manifest(component_export={"enabled": False, "connectivity": 8}, counts_declaration=None)
    product = write_exemplar_product(
        tmp_path / "transient-product",
        manifest,
        [record],
        export_components=False,
        connectivity=8,
    )
    assert product.records["t1.png"].components == ()


def test_shared_segment_readers_never_alias_exemplar_products(tmp_path):
    labels, mask_a, mask_b = _two_component_masks()
    root = tmp_path / "exemplar"
    write_exemplar_product(
        root,
        _manifest(),
        [
            _record(
                "t1.png",
                labels=labels,
                clusters=(
                    {"cluster_id": 0, "score": 0.25, "mask": mask_a},
                    {"cluster_id": 1, "score": 0.75, "mask": mask_b},
                ),
            )
        ],
    )
    with pytest.raises(ValueError):
        open_predictions(root)
    legacy = tmp_path / "semantic"
    legacy.mkdir()
    (legacy / "manifest.json").write_text(
        json.dumps({"format": "downstream-segment-prediction-v1", "task": "semantic"})
    )
    with pytest.raises(ValueError):
        open_exemplar_product(legacy)


def test_save_support_default_none_and_optional_png(tmp_path):
    labels, mask_a, mask_b = _two_component_masks()
    record = _record(
        "t1.png",
        labels=labels,
        clusters=(
            {"cluster_id": 0, "score": 0.25, "mask": mask_a},
            {"cluster_id": 1, "score": 0.75, "mask": mask_b},
        ),
    )
    root = tmp_path / "default"
    product = write_exemplar_product(root, _manifest(), [record])
    assert not (root / "predictions").exists()
    assert not (root / "labels" / "t1.support.png").exists()
    row = json.loads((root / "predictions.jsonl").read_text())
    assert row["support_path"] is None and row["support_kind"] == "full_canvas"
    assert product.records["t1.png"].support_path is None
    assert product.records["t1.png"].prediction.support.all()

    png_root = tmp_path / "support-png"
    manifest = _manifest()
    manifest["output_settings"] = {**manifest["output_settings"], "save_support": "png"}
    write_exemplar_product(png_root, manifest, [record])
    assert (png_root / "labels" / "t1.support.png").is_file()
    row = json.loads((png_root / "predictions.jsonl").read_text())
    assert row["support_path"] == "labels/t1.support.png"
    reopened = open_exemplar_product(png_root)
    assert reopened.records["t1.png"].support_path == "labels/t1.support.png"


def test_product_tables_and_regions_match_root_layout(tmp_path):
    import csv

    labels, mask_a, mask_b = _two_component_masks()
    record = _record(
        "t1.png",
        labels=labels,
        clusters=(
            {"cluster_id": 0, "score": 0.25, "mask": mask_a},
            {"cluster_id": 1, "score": 0.75, "mask": mask_b},
        ),
    )
    manifest = _manifest()
    manifest["output_settings"] = {
        **manifest["output_settings"],
        "megaregion_distance_px": 1.0,
        "output_bbox_format": "xyxy",
    }
    root = tmp_path / "tables"
    product = write_exemplar_product(root, manifest, [record])
    assert (root / "predictions.jsonl").is_file()
    assert (root / "labels" / "t1.png").is_file()
    assert (root / "regions" / "t1.json").is_file()
    assert (root / "per_image.csv").is_file()
    assert (root / "objects.csv").is_file()
    assert product.manifest["per_image_sha256"]
    assert product.manifest["objects_sha256"]
    with (root / "per_image.csv").open(newline="") as handle:
        per_rows = list(csv.DictReader(handle))
    assert len(per_rows) == 1
    assert per_rows[0]["component_count"] == "2"
    assert per_rows[0]["megaregion_count"] == "2"
    assert per_rows[0]["megaregion_distance_px"] == "1.0"
    assert per_rows[0]["crop_count"] == "0"
    with (root / "objects.csv").open(newline="") as handle:
        object_rows = list(csv.DictReader(handle))
    assert {row["object_id"] for row in object_rows} == {"component-0001", "component-0002"}
    assert "bbox_x0" in object_rows[0] and "bbox_w" not in object_rows[0]
    regions = json.loads((root / "regions" / "t1.json").read_text())
    assert regions["megaregion_distance_px"] == 1.0
    assert len(regions["megaregions"]) == 2
    assert {item["object_id"] for item in regions["objects"]} == {
        "component-0001",
        "component-0002",
    }


def test_legacy_predictions_wrapper_product_remains_readable(tmp_path):
    from PIL import Image

    labels, mask_a, mask_b = _two_component_masks()
    record = _record(
        "t1.png",
        labels=labels,
        clusters=(
            {"cluster_id": 0, "score": 0.25, "mask": mask_a},
            {"cluster_id": 1, "score": 0.75, "mask": mask_b},
        ),
    )
    root = tmp_path / "legacy"
    write_exemplar_product(root, _manifest(), [record])
    legacy_dir = root / "predictions"
    legacy_dir.mkdir()
    (root / "labels").rename(legacy_dir / "labels")
    for coco_file in root.glob("coco_instances.*.json"):
        coco_file.unlink()
    (legacy_dir / "support").mkdir()
    Image.fromarray(np.full((8, 8), 255, dtype=np.uint8), mode="L").save(
        legacy_dir / "support" / "t1.png"
    )
    row = json.loads((root / "predictions.jsonl").read_text())
    row["mask_path"] = "predictions/labels/t1.png"
    row["support_path"] = "predictions/support/t1.png"
    for key in ("mask_sha256", "support_sha256", "regions_path", "regions_sha256"):
        row.pop(key, None)
    row["exports"]["masked_image"] = None
    row["exports"]["overlay"] = None
    (legacy_dir / "predictions.jsonl").write_text(json.dumps(row) + "\n")
    (root / "predictions.jsonl").unlink()
    (root / "per_image.csv").unlink()
    (root / "objects.csv").unlink()
    regions = root / "regions"
    for path in sorted(regions.glob("*")):
        path.unlink()
    regions.rmdir()
    manifest = json.loads((root / "manifest.json").read_text())
    manifest.pop("per_image_sha256", None)
    manifest.pop("objects_sha256", None)
    manifest.pop("coco_exports", None)
    (root / "manifest.json").write_text(json.dumps(manifest))
    opened = open_exemplar_product(root)
    assert opened.records["t1.png"].mask_path == "predictions/labels/t1.png"
    assert opened.records["t1.png"].support_path == "predictions/support/t1.png"


def test_product_reader_rejects_tampered_tables_and_coco_exports(tmp_path):
    import hashlib

    labels, mask_a, mask_b = _two_component_masks()
    record = _record(
        "t1.png",
        labels=labels,
        clusters=(
            {"cluster_id": 0, "score": 0.25, "mask": mask_a},
            {"cluster_id": 1, "score": 0.75, "mask": mask_b},
        ),
    )
    good = tmp_path / "good"
    write_exemplar_product(good, _manifest(), [record])
    bad_table = tmp_path / "bad-table"
    import shutil

    shutil.copytree(good, bad_table)
    (bad_table / "per_image.csv").write_text("tampered\n")
    with pytest.raises(ValueError, match="per_image.csv"):
        open_exemplar_product(bad_table)

    bad_coco = tmp_path / "bad-coco"
    shutil.copytree(good, bad_coco)
    (bad_coco / "coco_instances.merged.json").write_text("{}")
    with pytest.raises(ValueError, match="coco export|coco_instances"):
        open_exemplar_product(bad_coco)

    # A product with save_support png must not collide with a label stem,
    # and the rejection must happen before payload writes in either order.
    support_manifest = _manifest()
    support_manifest["output_settings"] = {
        **support_manifest["output_settings"],
        "save_support": "png",
    }
    for order, keys in enumerate(
        (("t1.png", "t1.support.png"), ("t1.support.png", "t1.png"))
    ):
        collision = tmp_path / f"collision-{order}"
        with pytest.raises(ValueError, match="collision"):
            write_exemplar_product(
                collision,
                support_manifest,
                [_record(key, labels=labels) for key in keys],
            )
        assert not (collision / "labels").exists()

    # Nested source keys can also collide as file vs directory paths.
    plain_manifest = _manifest()
    for order, keys in enumerate(
        (("foo.jpg", "foo.png/bar.jpg"), ("foo.png/bar.jpg", "foo.jpg"))
    ):
        nested_root = tmp_path / f"nested-collision-{order}"
        with pytest.raises(ValueError, match="collision"):
            write_exemplar_product(
                nested_root,
                plain_manifest,
                [_record(key, labels=labels) for key in keys],
            )
        assert not nested_root.exists() or not (nested_root / "labels").exists()

    # Save-support png products cannot silently lose their support artifact.
    png_root = tmp_path / "png-product"
    write_exemplar_product(png_root, support_manifest, [record])
    original_row = json.loads((png_root / "predictions.jsonl").read_text())
    support_file = png_root / "labels" / "t1.support.png"
    support_file.unlink()
    with pytest.raises(ValueError, match="missing managed support|missing"):
        open_exemplar_product(png_root)
    row = dict(original_row)
    row["support_path"] = None
    (png_root / "predictions.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="save_support png|support_sha256"):
        open_exemplar_product(png_root)
    row.pop("support_sha256", None)
    (png_root / "predictions.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="save_support png"):
        open_exemplar_product(png_root)
    from otuformer.downstream.segment.exemplar.artifacts import read_record_row

    with pytest.raises(ValueError, match="save_support png"):
        read_record_row(png_root, row)

    # Read must reject deleted, corrupted or escaping regions files.
    bad_regions = tmp_path / "bad-regions"
    shutil.copytree(good, bad_regions)
    (bad_regions / "regions" / "t1.json").unlink()
    with pytest.raises(ValueError, match="regions file is missing"):
        open_exemplar_product(bad_regions)
    corrupt_regions = tmp_path / "corrupt-regions"
    shutil.copytree(good, corrupt_regions)
    (corrupt_regions / "regions" / "t1.json").write_text("{}")
    with pytest.raises(ValueError, match="does not match its digest"):
        open_exemplar_product(corrupt_regions)
    foreign_regions = tmp_path / "foreign-regions"
    shutil.copytree(good, foreign_regions)
    row = json.loads((foreign_regions / "predictions.jsonl").read_text())
    row["regions_path"] = "../escape.json"
    (foreign_regions / "predictions.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="escaping|outside"):
        open_exemplar_product(foreign_regions)
    missing_objects = tmp_path / "missing-objects"
    shutil.copytree(good, missing_objects)
    (missing_objects / "objects.csv").unlink()
    with pytest.raises(ValueError, match="objects.csv"):
        open_exemplar_product(missing_objects)


def test_crop_exports_align_shared_object_offsets_and_exact_grouping(tmp_path):
    labels, mask_a, mask_b = _two_component_masks()
    rgb = np.full((8, 8, 3), 120, dtype=np.uint8)
    record = _record(
        "t1.png",
        labels=labels,
        clusters=(
            {"cluster_id": 0, "score": 0.25, "mask": mask_a},
            {"cluster_id": 1, "score": 0.75, "mask": mask_b},
        ),
    )
    from otuformer.downstream.segment.exemplar.artifacts import write_record_files

    root = tmp_path / "megacrops"
    row, components, _files = write_record_files(
        root,
        record,
        export_components=True,
        connectivity=8,
        rgb=rgb,
        save_object_crops="megacrops",
        megaregion_distance_px=2.0,
    )
    entries = row["exports"]["crops"]
    by_id = {component.component_id: component.bbox_xywh for component in components}
    assert {entry["component_id"] for entry in entries} == set(by_id)
    for entry in entries:
        bbox = by_id[entry["component_id"]]
        assert (entry["offset_x"], entry["offset_y"]) == (bbox[0], bbox[1])
        assert entry["sheet_bbox_xywh"][2:] == [bbox[2], bbox[3]]
    assert len({entry["megaregion_id"] for entry in entries}) == 2
    assert len(_component_groups(components, 2.0)) == 2
    assert len(_component_groups(components, 5.0)) == 1


def test_coco_polygon_exports_are_authenticated_in_manifest(tmp_path):
    labels, mask_a, mask_b = _two_component_masks()
    record = _record(
        "t1.png",
        labels=labels,
        clusters=(
            {"cluster_id": 0, "score": 0.25, "mask": mask_a},
            {"cluster_id": 1, "score": 0.75, "mask": mask_b},
        ),
    )
    manifest = _manifest()
    manifest["output_settings"] = {
        **manifest["output_settings"],
        "coco_representation": "both",
        "coco_mask_format": "both",
    }
    root = tmp_path / "polygon"
    product = write_exemplar_product(root, manifest, [record])
    payload = product.manifest["coco_exports"]
    assert payload["mask_format"] == "both"
    assert payload["polygon_fidelity"] == "exact_or_holes_filled"
    assert set(payload["exports"]) == {
        "merged",
        "components",
        "merged.polygon",
        "components.polygon",
    }
    for name in (
        "coco_instances.merged.json",
        "coco_instances.components.json",
        "coco_instances.merged.polygon.json",
        "coco_instances.components.polygon.json",
    ):
        assert (root / name).is_file()
    open_exemplar_product(root)


def test_transient_crop_grouping_is_persisted_without_component_export(tmp_path):
    import csv
    from otuformer.downstream.segment.exemplar.artifacts import (
        finalize_exemplar_product,
        write_record_files,
    )
    from otuformer.downstream.segment.exemplar.evaluation import _crop_export_metrics
    from otuformer.downstream.segment.exemplar.runtime import ExemplarPredictionRecord

    labels = np.zeros((11, 11), dtype=np.uint8)
    labels[1:10, 1:10] = 1
    labels[2:9, 2:9] = 0
    labels[5, 5] = 1
    rgb = np.full((11, 11, 3), 100, dtype=np.uint8)
    record = ExemplarPredictionRecord(
        image_key="ring.png",
        width=11,
        height=11,
        labels=labels,
        support=np.ones((11, 11), dtype=bool),
        status="found",
        score=0.8,
        score_basis="max-accepted-cluster-combined",
        diagnostics={"feature_view": "raw", "fusion_mode": "prototype"},
    )
    for export_components in (False, True):
        for mode, expected_crops in (("sheet", 1), ("separate", 2)):
            root = tmp_path / f"transient-{export_components}-{mode}"
            row, persisted, _files = write_record_files(
                root,
                record,
                export_components=export_components,
                connectivity=8,
                rgb=rgb,
                save_object_crops=mode,
                megaregion_distance_px=2.0,
            )
            assert row["exports"]["megaregion_count"] == 2
            assert row["exports"]["crop_count"] == expected_crops
            manifest = _manifest(
                component_export={"enabled": export_components, "connectivity": 8},
                counts_declaration=None,
            )
            manifest["output_settings"] = {
                **manifest["output_settings"],
                "save_object_crops": mode,
                "megaregion_distance_px": 2.0,
            }
            product = finalize_exemplar_product(root, manifest, [row])
            with (root / "per_image.csv").open(newline="") as handle:
                per_rows = list(csv.DictReader(handle))
            assert per_rows[0]["megaregion_count"] == "2"
            assert per_rows[0]["crop_count"] == str(expected_crops)
            crop_count, megaregion_count, distance = _crop_export_metrics(
                product.records["ring.png"], product.manifest
            )
            assert (crop_count, megaregion_count, distance) == (
                expected_crops,
                2,
                2.0,
            )
