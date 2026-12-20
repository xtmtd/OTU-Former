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
):
    labels_array = np.asarray(labels, dtype=np.uint8)
    return ExemplarPredictionRecord(
        image_key=key,
        width=int(labels_array.shape[1]),
        height=int(labels_array.shape[0]),
        labels=labels_array,
        support=np.ones(labels_array.shape, dtype=bool),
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
    assert first.mask_path == "predictions/labels/t1.png"
    assert first.support_path == "predictions/support/t1.png"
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
        for line in (root / "predictions/predictions.jsonl").read_text().splitlines()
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
    assert (root / "predictions/coco/coco_instances.merged.json").is_file()
    assert (root / "predictions/coco/coco_instances.components.json").is_file()
    coco_payload = json.loads(
        (root / "predictions/coco/coco_instances.merged.json").read_text()
    )
    assert coco_payload["categories"][0]["name"] == "Head"
    assert len(coco_payload["images"]) == 2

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
    path = extra_root / "predictions/predictions.jsonl"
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
        bad = tmp_path / f"bad-{len(list(tmp_path.glob('bad-*')))}"
        (bad / "predictions").mkdir(parents=True)
        for name in ("labels", "support"):
            (bad / "predictions" / name).mkdir()
        (bad / "predictions/labels/t1.png").write_bytes((good / "predictions/labels/t1.png").read_bytes())
        (bad / "predictions/support/t1.png").write_bytes((good / "predictions/support/t1.png").read_bytes())
        (bad / "predictions/predictions.jsonl").write_text((good / "predictions/predictions.jsonl").read_text())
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
    row_path = bad_row / "predictions/predictions.jsonl"
    row = json.loads(row_path.read_text())
    row["mask_path"] = "../escape.png"
    row_path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="escaping|outside"):
        open_exemplar_product(bad_row)

    bad_status = fresh("bad-status")
    row = json.loads((bad_status / "predictions/predictions.jsonl").read_text())
    row["status"] = "not_found"
    (bad_status / "predictions/predictions.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="not_found"):
        open_exemplar_product(bad_status)

    bad_png = fresh("bad-png")
    from PIL import Image

    Image.fromarray(np.full((8, 8), 2, dtype=np.uint8), mode="L").save(
        bad_png / "predictions/labels/t1.png"
    )
    with pytest.raises(ValueError, match="0/1"):
        open_exemplar_product(bad_png)

    bad_support = fresh("bad-support")
    Image.fromarray(np.full((8, 8), 7, dtype=np.uint8), mode="L").save(
        bad_support / "predictions/support/t1.png"
    )
    with pytest.raises(ValueError, match="0/255"):
        open_exemplar_product(bad_support)

    bad_component = fresh("bad-component")
    row = json.loads((bad_component / "predictions/predictions.jsonl").read_text())
    row["components"][0]["area"] = 99
    (bad_component / "predictions/predictions.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="area"):
        open_exemplar_product(bad_component)

    bad_rank = fresh("bad-rank")
    row = json.loads((bad_rank / "predictions/predictions.jsonl").read_text())
    row["components"][0]["rank"] = 2
    row["components"][1]["rank"] = 1
    (bad_rank / "predictions/predictions.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="order|rank"):
        open_exemplar_product(bad_rank)

    symlink_root = fresh("symlink-root")
    target = tmp_path / "outside-label.png"
    target.write_bytes((symlink_root / "predictions/labels/t1.png").read_bytes())
    (symlink_root / "predictions/labels/t1.png").unlink()
    (symlink_root / "predictions/labels/t1.png").symlink_to(target)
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
            assert "predictions/crops/t1-component-0001.png" in written
            assert "predictions/crops/t1-component-0002.png" in written
        elif mode == "sheet":
            assert "predictions/crops/t1.png" in written
        else:
            assert any(
                name.startswith("predictions/crops/t1-megaregion-")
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
        assert (root / "predictions/masked/t1.png").is_file()
        assert row["exports"]["masked_image"] == "predictions/masked/t1.png"
        assert (root / "predictions/masked/t1.png") in files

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
        assert (root / "predictions/overlay/t1.png").is_file()
        assert row["exports"]["overlay"] == "predictions/overlay/t1.png"
        assert (root / "predictions/overlay/t1.png") in files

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
    assert "predictions/crops/t1-component-0001.png" in written
    assert "predictions/crops/t1-component-0002.png" in written
    assert "predictions/overlay/t1.png" in written
    assert row["exports"]["crops"]
    assert row["exports"]["overlay"] == "predictions/overlay/t1.png"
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
