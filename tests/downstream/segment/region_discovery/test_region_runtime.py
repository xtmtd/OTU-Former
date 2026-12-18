"""Region discovery runtime, publication, prototypes and failure behavior."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from otuformer.downstream.segment.artifacts import open_predictions
from otuformer.downstream.segment.region_discovery import runtime as region_runtime
from otuformer.downstream.segment.region_discovery.clustering import load_prototypes
from otuformer.downstream.segment.region_discovery.inputs import (
    RegionInputError,
    resolve_region_request,
)
from otuformer.downstream.segment.region_discovery.runtime import run_regions


def _run_values(tmp_path, name: str, **values):
    values.setdefault("out_dir", tmp_path / name)
    explicit = frozenset(values)
    request = resolve_region_request(values, explicit)
    return run_regions(request, explicit_options=explicit), request


def _rgba_image(path: Path, alpha_mask: np.ndarray | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.full((40, 48, 4), 128, dtype=np.uint8)
    array[..., 3] = 255 if alpha_mask is None else alpha_mask.astype(np.uint8)
    Image.fromarray(array, mode="RGBA").save(path)
    return path


def _online_setup(tmp_path):
    from tests.spatial.support.helpers import write_checkpoint

    images = tmp_path / "images"
    images.mkdir()
    _rgba_image(images / "a.png")
    corner = np.zeros((40, 48), dtype=bool)
    corner[0, 0] = True
    _rgba_image(images / "b.png", corner)
    checkpoint = write_checkpoint(tmp_path / "model.pt", image_size=32)
    reference = tmp_path / "reference.csv"
    reference.write_text("image\na.png\n", encoding="utf-8")
    prediction = tmp_path / "prediction.csv"
    prediction.write_text("image\nb.png\n", encoding="utf-8")
    return checkpoint, images, reference, prediction


def test_single_image_patch_full_image_publishes_task_coco_and_products(tmp_path):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth

    cache, _coco, _train, _val = _cache_and_truth(tmp_path)
    outcome, _request = _run_values(
        tmp_path,
        "run",
        spatial_input=cache,
        method="patch",
        k=1,
        foreground_source="full_image",
        cpus=1,
        num_workers=0,
    )
    assert outcome.status == "complete" and outcome.exit_code == 0, outcome.record
    root = tmp_path / "run"
    manifest = json.loads((root / "prediction_manifest.json").read_text())
    assert manifest["task"] == "regions"
    assert manifest["status"] == "complete"
    assert manifest["class_map"]["names"] == ["cluster-1"]
    assert manifest["class_map"]["source_ids"] == [1]
    assert manifest["provenance"]["mode"] == "single-image"
    assert manifest["provenance"]["method"] == "patch"
    assert manifest["provenance"]["k"] == 1
    assert manifest["provenance"]["foreground_source"] == "full_image"
    assert manifest["provenance"]["prototype_mode"] == "local"
    assert manifest["provenance"]["reference_overlap"]["in_reference"] == []
    assert manifest["provenance"]["zero_unit_keys"] == []
    assert (root / "coco_instances.merged.json").is_file()
    assert (root / "coco_instances.components.json").is_file()
    assert set(manifest["coco_exports"]["exports"]) == {"merged", "components"}
    assert not (root / "prototypes.npz").exists()
    product = open_predictions(root, expected_task="regions")
    assert product.status == "complete"
    for key in product.keys:
        prediction = product.read(key)
        assert prediction.labels.shape == prediction.support.shape
        assert set(np.unique(prediction.labels).tolist()).issubset({0, 1})
        for obj in prediction.objects:
            assert 0.0 <= obj.score <= 1.0
            assert obj.score_basis == "mean_cosine_similarity_shifted_0_1"
    merged = json.loads((root / "coco_instances.merged.json").read_text())
    assert merged["categories"] == [{"id": 1, "name": "discovered-region"}]
    assert all("image_local_cluster_id" in item for item in merged["annotations"])
    assert not list(root.glob(".region-fit-pool-*"))


def test_alpha_online_checkpoint_fit_and_zero_unit_query_succeeds(tmp_path):
    checkpoint, images, reference, prediction = _online_setup(tmp_path)
    outcome, _request = _run_values(
        tmp_path,
        "run",
        checkpoint=checkpoint,
        input_images_dir=images,
        method="patch",
        k=1,
        foreground_source="alpha",
        reference_data=reference,
        input_data=prediction,
        n_reference=10,
        device="cpu",
        num_workers=0,
        cpus=1,
    )
    assert outcome.status == "complete" and outcome.exit_code == 0, outcome.record
    root = tmp_path / "run"
    manifest = json.loads((root / "prediction_manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["provenance"]["prototype_mode"] == "reference-fit"
    assert manifest["provenance"]["zero_unit_keys"] == ["b.png"]
    assert manifest["provenance"]["reference_overlap"]["in_reference"] == []
    reference_meta = load_prototypes(root / "prototypes.npz").metadata["reference"]
    assert reference_meta["requested"] == 10
    assert reference_meta["actual"] == 1
    assert reference_meta["keys"] == ["a.png"]
    assert len(reference_meta["foreground_identities"]) == 1
    assert reference_meta["foreground_identities"][0]["source"] == "alpha"
    product = open_predictions(root, expected_task="regions")
    prediction_b = product.read("b.png")
    assert int(prediction_b.labels.max(initial=0)) == 0
    assert prediction_b.objects == ()

    # Reload the prototypes through the online checkpoint with the default alpha source.
    loaded_outcome, loaded_request = _run_values(
        tmp_path,
        "reloaded",
        checkpoint=checkpoint,
        input_images_dir=images,
        prototypes=root / "prototypes.npz",
        input_data=prediction,
        device="cpu",
        num_workers=0,
        cpus=1,
    )
    assert loaded_outcome.status == "complete"
    assert loaded_request.method is None and loaded_request.k is None
    assert loaded_request.feature_norm is None and loaded_request.extract_size is None
    loaded_manifest = json.loads(
        (tmp_path / "reloaded" / "prediction_manifest.json").read_text()
    )
    assert loaded_manifest["provenance"]["prototype_mode"] == "loaded"
    assert loaded_manifest["provenance"]["prototypes_sha256"] == manifest[
        "provenance"
    ]["prototypes_sha256"]
    assert loaded_manifest["provenance"]["mode"] == "cross-image"
    assert not (tmp_path / "reloaded" / "prototypes.npz").exists()
    assert not (tmp_path / "reloaded" / "evaluation").exists()
    assert not list((tmp_path / "run").glob(".region-fit-pool-*"))


def test_spatial_product_part_dino_coco_truth_model_view_and_original(tmp_path):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth

    cache, coco, _train, _val = _cache_and_truth(tmp_path)
    images = tmp_path / "images"
    common = dict(
        spatial_input=cache,
        input_images_dir=images,
        method="part-dino",
        k=1,
        foreground_source="coco_truth",
        coco_foreground=coco,
        foreground_categories=("Head",),
        cpus=1,
        num_workers=0,
    )
    outcome, request = _run_values(
        tmp_path, "model-view", **common, region_resolution="model-view"
    )
    assert outcome.status == "complete" and outcome.exit_code == 0, outcome.record
    assert request.region_resolution == "model-view"
    manifest = json.loads(
        (tmp_path / "model-view" / "prediction_manifest.json").read_text()
    )
    assert manifest["provenance"]["region_resolution"] == "model-view"
    assert manifest["provenance"]["foreground_source"] == "coco_truth"
    assert manifest["provenance"]["foreground_identity"]["oracle"] is True

    original_values = dict(
        **common,
        region_resolution="original",
        ramp_width=5,
        watershed_min_distance=2,
        min_region_area=10,
    )
    original_outcome, _ = _run_values(
        tmp_path, "original", **original_values
    )
    assert original_outcome.status == "complete", original_outcome.record
    original_manifest = json.loads(
        (tmp_path / "original" / "prediction_manifest.json").read_text()
    )
    assert original_manifest["provenance"]["region_resolution"] == "original"
    assert open_predictions(
        tmp_path / "original", expected_task="regions"
    ).status == "complete"


def test_cached_part_dino_without_rgb_rejected_before_output(tmp_path):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth

    cache, coco, _train, _val = _cache_and_truth(tmp_path)
    valid, request = _run_values(
        tmp_path,
        "valid",
        spatial_input=cache,
        input_images_dir=tmp_path / "images",
        method="part-dino",
        k=1,
        foreground_source="coco_truth",
        coco_foreground=coco,
    )
    assert valid.status == "complete"
    bad = replace(request, out_dir=tmp_path / "bad", input_images_dir=None)
    from otuformer.downstream.segment.region_discovery.runtime import _resolve_options

    with pytest.raises(RegionInputError, match="input-images-dir"):
        _resolve_options(bad, explicit_options=frozenset())
    assert not (tmp_path / "bad").exists()

    with pytest.raises(RegionInputError, match="input-images-dir"):
        resolve_region_request(
            {
                "out_dir": tmp_path / "bad2",
                "spatial_input": cache,
                "method": "part-dino",
                "foreground_source": "coco_truth",
                "coco_foreground": coco,
            },
            frozenset({"out_dir", "spatial_input", "method", "foreground_source"}),
        )
    assert not (tmp_path / "bad2").exists()


def test_cross_image_fit_reload_inheritance_overlap_and_conflicts(tmp_path):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth

    cache, _coco, train, _val = _cache_and_truth(tmp_path)
    outcome, request = _run_values(
        tmp_path,
        "fit",
        spatial_input=cache,
        method="patch",
        k=1,
        foreground_source="full_image",
        reference_data=train,
        n_reference=10,
        cpus=1,
        num_workers=0,
    )
    assert outcome.status == "complete" and outcome.exit_code == 0, outcome.record
    root = tmp_path / "fit"
    manifest = json.loads((root / "prediction_manifest.json").read_text())
    assert manifest["class_map"]["names"] == ["cluster-0001"]
    assert manifest["provenance"]["mode"] == "cross-image"
    assert manifest["provenance"]["prototype_mode"] == "reference-fit"
    assert manifest["provenance"]["prototypes_path"] == "prototypes.npz"
    assert manifest["provenance"]["prototypes_sha256"]
    assert manifest["provenance"]["reference_overlap"]["in_reference"] == ["a.png"]
    assert manifest["provenance"]["reference_overlap"]["reference_keys"] == ["a.png"]
    assert manifest["provenance"]["reference_overlap"]["prediction_keys"] == [
        "a.png",
        "b.png",
    ]
    loaded_artifact = load_prototypes(root / "prototypes.npz")
    assert loaded_artifact.metadata["reference"]["requested"] == 10
    assert loaded_artifact.metadata["reference"]["actual"] == 1
    assert loaded_artifact.metadata["k"] == 1
    assert not list(root.glob(".region-fit-pool-*"))

    reloaded_outcome, reloaded_request = _run_values(
        tmp_path,
        "reloaded",
        spatial_input=cache,
        prototypes=root / "prototypes.npz",
        foreground_source="full_image",
        cpus=1,
        num_workers=0,
    )
    assert reloaded_outcome.status == "complete"
    assert reloaded_request.method is None and reloaded_request.k is None
    assert reloaded_request.feature_layers is None
    assert reloaded_request.feature_layer_preset is None
    assert reloaded_request.feature_norm is None
    assert reloaded_request.extract_size is None
    assert reloaded_request.region_resolution is None
    reloaded_manifest = json.loads(
        (tmp_path / "reloaded" / "prediction_manifest.json").read_text()
    )
    assert reloaded_manifest["provenance"]["prototype_mode"] == "loaded"
    assert reloaded_manifest["provenance"]["prototypes_sha256"] == manifest[
        "provenance"
    ]["prototypes_sha256"]
    assert reloaded_manifest["provenance"]["mode"] == "cross-image"
    assert not (tmp_path / "reloaded" / "prototypes.npz").exists()

    for name, override in (
        ("bad-k", {"k": 2}),
        ("bad-aggregation", {"feature_aggregation": "concat"}),
        ("bad-method", {"method": "part-dino"}),
    ):
        bad_values = {
            "out_dir": tmp_path / name,
            "spatial_input": cache,
            "prototypes": root / "prototypes.npz",
            "foreground_source": "full_image",
            **override,
        }
        explicit = frozenset(bad_values)
        with pytest.raises((RegionInputError, ValueError)):
            bad_request = resolve_region_request(bad_values, explicit)
            run_regions(bad_request, explicit_options=explicit)
        assert not (tmp_path / name).exists()


def test_local_fewer_than_k_is_partial_and_skips_same_run_evaluation(tmp_path):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth

    cache, coco, _train, val = _cache_and_truth(tmp_path)
    outcome, _request = _run_values(
        tmp_path,
        "partial",
        spatial_input=cache,
        method="patch",
        k=99,
        foreground_source="full_image",
        truth_data=val,
        coco_instances=coco,
        categories=("Head",),
        assume_annotations_complete=True,
        cpus=1,
        num_workers=0,
    )
    assert outcome.status == "partial" and outcome.exit_code == 1
    assert outcome.record["evaluation"] == "skipped_partial"
    root = tmp_path / "partial"
    manifest = json.loads((root / "prediction_manifest.json").read_text())
    assert manifest["status"] == "partial"
    assert set(manifest["failures"]) == {"a.png", "b.png"}
    assert not (root / "evaluation").exists()
    assert manifest["coco_exports"]["representation"] == "both"
    assert (root / "coco_instances.merged.json").is_file()


def test_row_failure_keeps_successful_rows_partial(tmp_path, monkeypatch):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth

    cache, _coco, _train, _val = _cache_and_truth(tmp_path)
    original = region_runtime._extract_fused_grid

    def fail_b(*args, **kwargs):
        row = args[4]
        if row.image_key == "b.png":
            raise RuntimeError("injected row failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(region_runtime, "_extract_fused_grid", fail_b)
    outcome, _ = _run_values(
        tmp_path,
        "mixed",
        spatial_input=cache,
        method="patch",
        k=1,
        foreground_source="full_image",
        cpus=1,
        num_workers=0,
    )
    assert outcome.status == "partial" and outcome.exit_code == 1
    root = tmp_path / "mixed"
    manifest = json.loads((root / "prediction_manifest.json").read_text())
    assert manifest["status"] == "partial"
    assert set(manifest["failures"]) == {"b.png"}
    successful = [row["image_key"] for row in manifest["images"] if row["status"] == "success"]
    assert successful == ["a.png"]
    assert (root / "retry.csv").is_file()
    product = open_predictions(root, expected_task="regions")
    assert product.keys == ("a.png",)
    merged = json.loads((root / "coco_instances.merged.json").read_text())
    assert [item["file_name"] for item in merged["images"]] == ["a.png"]


def test_coco_export_failure_prevents_complete_manifest(tmp_path, monkeypatch):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from otuformer.downstream.segment import coco_exports

    cache, _coco, _train, _val = _cache_and_truth(tmp_path)

    def fail_write(*args, **kwargs):
        raise OSError("injected COCO failure")

    monkeypatch.setattr(coco_exports, "write_coco_document", fail_write)
    outcome, _ = _run_values(
        tmp_path,
        "failure",
        spatial_input=cache,
        method="patch",
        k=1,
        foreground_source="full_image",
        cpus=1,
        num_workers=0,
    )
    assert outcome.status != "complete" and outcome.exit_code != 0
    assert not (tmp_path / "failure" / "prediction_manifest.json").exists()


def test_negative_cosine_cluster_scores_shift_to_finite_product_range(tmp_path, monkeypatch):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth

    cache, _coco, _train, _val = _cache_and_truth(tmp_path)

    def negative_assign(descriptors, centers):
        rows = int(np.asarray(descriptors).shape[0])
        return (
            np.ones(rows, dtype=np.int32),
            np.full(rows, -0.5, dtype=np.float64),
        )

    monkeypatch.setattr(region_runtime, "assign_descriptors", negative_assign)
    outcome, _ = _run_values(
        tmp_path,
        "negative",
        spatial_input=cache,
        method="patch",
        k=1,
        foreground_source="full_image",
        cpus=1,
        num_workers=0,
    )
    assert outcome.status == "complete", outcome.record
    product = open_predictions(tmp_path / "negative", expected_task="regions")
    for key in product.keys:
        prediction = product.read(key)
        assert prediction.objects
        for obj in prediction.objects:
            assert obj.score == pytest.approx(0.25)
            assert obj.score_basis == "mean_cosine_similarity_shifted_0_1"


def test_online_checkpoint_concat_layers_publish_fused_width(tmp_path):
    from tests.spatial.support.helpers import write_checkpoint

    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (48, 40), (30, 60, 90)).save(images / "a.png")
    checkpoint = write_checkpoint(tmp_path / "model.pt", image_size=32)
    outcome, _ = _run_values(
        tmp_path,
        "concat",
        checkpoint=checkpoint,
        input_images_dir=images,
        input_data=None,
        method="patch",
        k=1,
        foreground_source="full_image",
        feature_layers="blocks.0,blocks.11",
        feature_aggregation="concat",
        device="cpu",
        num_workers=0,
        cpus=1,
    )
    assert outcome.status == "complete", outcome.record
    manifest = json.loads(
        (tmp_path / "concat" / "prediction_manifest.json").read_text()
    )
    recipe = manifest["provenance"]["feature_fusion"]
    assert recipe["kind"] == "single-stage"
    assert recipe["aggregation"] == "concat"
    assert recipe["layers"] == ["blocks.0", "blocks.11"]
    assert manifest["provenance"]["output_width"] == sum(
        manifest["provenance"]["feature"]["source_widths"]
    )


def test_part_dino_fit_phase_uses_cap_and_query_bypasses_it(tmp_path, monkeypatch):
    from dataclasses import replace as dc_replace
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from otuformer.downstream.segment.region_discovery.part_dino import (
        segment_regions as original_segment_regions,
    )
    from tests.downstream.segment.support.fixtures import write_csv

    cache, coco, train, _val = _cache_and_truth(tmp_path)
    prediction_csv = write_csv(
        tmp_path / "prediction.csv", ["image"], [["b.png"]]
    )
    flags: list[bool] = []

    def recording_segment_regions(*args, **kwargs):
        flags.append(bool(kwargs["apply_atomic_cap"]))
        kwargs["params"] = dc_replace(kwargs["params"], max_atomic_regions=1)
        return original_segment_regions(*args, **kwargs)

    monkeypatch.setattr(region_runtime, "segment_regions", recording_segment_regions)
    outcome, _ = _run_values(
        tmp_path,
        "capped",
        spatial_input=cache,
        input_images_dir=tmp_path / "images",
        method="part-dino",
        k=1,
        foreground_source="coco_truth",
        coco_foreground=coco,
        foreground_categories=("Head",),
        reference_data=train,
        n_reference=10,
        input_data=prediction_csv,
        cpus=1,
        num_workers=0,
    )
    assert outcome.status == "complete", outcome.record
    assert flags == [True, False]
    assert (tmp_path / "capped" / "prototypes.npz").is_file()


def test_part_dino_empty_working_foreground_query_is_successful_zero_units(
    tmp_path, monkeypatch
):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from tests.downstream.segment.support.fixtures import write_csv
    from otuformer.downstream.segment.region_discovery.masks import ForegroundSupport

    cache, coco, train, _val = _cache_and_truth(tmp_path)
    prediction_csv = write_csv(tmp_path / "prediction.csv", ["image"], [["b.png"]])
    original_load = region_runtime._load_foreground

    def empty_for_b(provider, row, source):
        if row.image_key == "b.png":
            return ForegroundSupport(
                np.zeros((row.height, row.width), dtype=bool),
                "coco_truth",
                {"source": "coco_truth", "rule": "empty"},
            )
        return original_load(provider, row, source)

    monkeypatch.setattr(region_runtime, "_load_foreground", empty_for_b)
    outcome, _ = _run_values(
        tmp_path,
        "empty-query",
        spatial_input=cache,
        input_images_dir=tmp_path / "images",
        method="part-dino",
        k=1,
        foreground_source="coco_truth",
        coco_foreground=coco,
        foreground_categories=("Head",),
        reference_data=train,
        n_reference=10,
        input_data=prediction_csv,
        cpus=1,
        num_workers=0,
    )
    assert outcome.status == "complete" and outcome.exit_code == 0, outcome.record
    root = tmp_path / "empty-query"
    manifest = json.loads((root / "prediction_manifest.json").read_text())
    assert manifest["provenance"]["zero_unit_keys"] == ["b.png"]
    product = open_predictions(root, expected_task="regions")
    prediction = product.read("b.png")
    assert int(prediction.labels.max(initial=0)) == 0
    assert prediction.objects == ()
    assert (root / "prototypes.npz").is_file()


def test_descriptor_pool_disk_preflight_checks_required_bytes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tests.downstream.segment.support.segment_cli import _cache_and_truth

    descriptors = np.ones((100, 4), dtype=np.float32)
    descriptors /= np.linalg.norm(descriptors, axis=1, keepdims=True)
    monkeypatch.setattr(
        region_runtime.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(free=1024),
    )
    with pytest.raises(RegionInputError, match="disk space") as exc:
        region_runtime._fit_from_descriptors(
            tmp_path, descriptors, k=1, seed=1, prefix="disk"
        )
    assert exc.value.code == "disk_space"
    assert not list(tmp_path.glob(".region-fit-pool-*"))

    # Reference-fit preflight also checks each append and cleans its pool.
    monkeypatch.undo()
    cache, _coco, train, _val = _cache_and_truth(tmp_path)
    monkeypatch.setattr(
        region_runtime.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(free=1024),
    )
    outcome, _ = _run_values(
        tmp_path,
        "disk-ref",
        spatial_input=cache,
        method="patch",
        k=1,
        foreground_source="full_image",
        reference_data=train,
        n_reference=10,
    )
    assert outcome.status != "complete" and outcome.exit_code != 0
    assert not (tmp_path / "disk-ref" / "prototypes.npz").exists()
    assert not list((tmp_path / "disk-ref").glob(".region-fit-pool-*"))


def test_foreground_identity_provenance_and_reference_metadata(tmp_path):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth

    # The tiny cached patch run has a complete feature identity and provenance.
    cache, _coco, train, _val = _cache_and_truth(tmp_path)
    outcome, request = _run_values(
        tmp_path,
        "prov",
        spatial_input=cache,
        method="patch",
        k=1,
        foreground_source="full_image",
        reference_data=train,
        n_reference=20,
    )
    assert outcome.status == "complete"
    manifest = json.loads(
        (tmp_path / "prov" / "prediction_manifest.json").read_text()
    )
    provenance = manifest["provenance"]
    assert provenance["region_params"]["ramp_width"] == 5
    assert provenance["region_params"]["seed_distance"] == 2
    assert provenance["region_params"]["min_region_area"] == 10
    assert provenance["reference"]["requested"] == 20
    assert provenance["prototypes_path"] == "prototypes.npz"
    assert provenance["prototype_metadata"]["format"] == "segment-region-prototypes"
    assert provenance["feature"] == provenance["prototype_metadata"]["feature_identity"]

def test_region_resume_reuses_completed_rows_and_rejects_overwrite(tmp_path, monkeypatch):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth

    cache, _coco, _train, _val = _cache_and_truth(tmp_path)
    values = {
        "spatial_input": cache,
        "method": "patch",
        "k": 1,
        "foreground_source": "full_image",
        "cpus": 1,
        "num_workers": 0,
    }
    original = region_runtime._patch_prediction
    calls = []
    state = {"fail": True}

    def flaky(row, *args, **kwargs):
        calls.append(row.image_key)
        if state["fail"] and row.image_key == "b.png":
            raise ValueError("injected interruption")
        return original(row, *args, **kwargs)

    monkeypatch.setattr(region_runtime, "_patch_prediction", flaky)
    first, _ = _run_values(tmp_path, "resume-run", **values)
    assert first.status == "partial"
    root = tmp_path / "resume-run"
    assert (root / "prediction_manifest.json").is_file()
    assert (root / ".batch-resume" / "manifest.json").is_file()
    assert calls == ["a.png", "b.png"]

    with pytest.raises(RegionInputError) as exc:
        _run_values(
            tmp_path,
            "resume-run",
            **values,
            resume=True,
            overwrite=True,
        )
    assert exc.value.code == "invalid_resume"

    state["fail"] = False
    calls.clear()
    resumed, _ = _run_values(tmp_path, "resume-run", **values, resume=True)
    assert resumed.status == "complete" and resumed.exit_code == 0, resumed.record
    assert calls == ["b.png"]
    assert (root / ".batch-resume" / "final.json").is_file()
    assert open_predictions(root, expected_task="regions").status == "complete"

def test_region_resume_rejects_changed_reference_image(tmp_path):
    checkpoint, images, reference, prediction = _online_setup(tmp_path)
    values = {
        "checkpoint": checkpoint,
        "input_images_dir": images,
        "method": "patch",
        "k": 1,
        "foreground_source": "alpha",
        "reference_data": reference,
        "input_data": prediction,
        "n_reference": 10,
        "device": "cpu",
        "num_workers": 0,
        "cpus": 1,
    }
    first, _ = _run_values(tmp_path, "reference-resume", **values)
    assert first.status == "complete", first.record
    root = tmp_path / "reference-resume"
    manifest_before = (root / "prediction_manifest.json").read_bytes()
    prototypes_before = (root / "prototypes.npz").read_bytes()
    _rgba_image(images / "a.png", np.ones((40, 48), dtype=bool))
    # Pixel values differ while dimensions stay valid; reference bytes changed.
    arr = np.full((40, 48, 4), 77, dtype=np.uint8)
    Image.fromarray(arr, mode="RGBA").save(images / "a.png")
    with pytest.raises(ValueError, match="binding|resume|prototype"):
        _run_values(tmp_path, "reference-resume", **values, resume=True)
    assert (root / "prediction_manifest.json").read_bytes() == manifest_before
    assert (root / "prototypes.npz").read_bytes() == prototypes_before


def test_region_resume_restores_zero_unit_keys(tmp_path):
    checkpoint, images, reference, prediction = _online_setup(tmp_path)
    values = {
        "checkpoint": checkpoint,
        "input_images_dir": images,
        "method": "patch",
        "k": 1,
        "foreground_source": "alpha",
        "reference_data": reference,
        "input_data": prediction,
        "n_reference": 10,
        "device": "cpu",
        "num_workers": 0,
        "cpus": 1,
    }
    first, _ = _run_values(tmp_path, "zero-resume", **values)
    assert first.status == "complete", first.record
    root = tmp_path / "zero-resume"
    manifest = json.loads((root / "prediction_manifest.json").read_text())
    assert manifest["provenance"]["zero_unit_keys"] == ["b.png"]
    resumed, _ = _run_values(tmp_path, "zero-resume", **values, resume=True)
    assert resumed.status == "complete", resumed.record
    manifest_after = json.loads((root / "prediction_manifest.json").read_text())
    assert manifest_after["provenance"]["zero_unit_keys"] == ["b.png"]


def test_resumed_regions_invalidates_stale_attached_evaluation(tmp_path, monkeypatch):
    from tests.downstream.segment.support.segment_cli import _cache_and_truth

    cache, coco, train, val = _cache_and_truth(tmp_path)
    values = {
        "spatial_input": cache,
        "method": "patch",
        "k": 1,
        "foreground_source": "full_image",
        "input_data": val,
        "truth_data": val,
        "coco_instances": coco,
        "categories": ["Head"],
        "cpus": 1,
        "num_workers": 0,
    }
    first, _ = _run_values(tmp_path, "eval-resume", **values)
    assert first.status == "complete", first.record
    root = tmp_path / "eval-resume"
    evaluation = root / "evaluation"
    assert (evaluation / "metrics.csv").is_file()
    assert json.loads((evaluation / "evaluation_provenance.json").read_text())["status"] == "complete"
    unrelated = evaluation / "operator-notes.txt"
    unrelated.write_text("keep")

    def fail_evaluation(*args, **kwargs):
        raise RuntimeError("injected resumed evaluation failure")

    monkeypatch.setattr(
        "otuformer.downstream.segment.region_discovery.evaluation.evaluate_regions",
        fail_evaluation,
    )
    resumed, _ = _run_values(tmp_path, "eval-resume", **values, resume=True)
    assert resumed.status == "failed"
    assert not (evaluation / "metrics.csv").exists()
    assert not (evaluation / "per_image.csv").exists()
    assert not (evaluation / "per_class.csv").exists()
    stale = json.loads((evaluation / "evaluation_provenance.json").read_text())
    assert stale["status"] == "failed"
    assert stale["reason"] == "batch recovery in progress"
    assert unrelated.read_text() == "keep"
    assert not (root / ".batch-resume" / "final.json").exists()


def test_regions_publication_authenticates_prototypes_and_attached_evaluation(tmp_path):
    from otuformer.downstream.batch_resume import BatchJournal
    from tests.downstream.segment.support.segment_cli import _cache_and_truth

    cache, coco, train, val = _cache_and_truth(tmp_path)
    outcome, _ = _run_values(
        tmp_path,
        "receipt",
        spatial_input=cache,
        method="patch",
        k=1,
        foreground_source="full_image",
        reference_data=train,
        input_data=val,
        truth_data=val,
        coco_instances=coco,
        categories=["Head"],
        n_reference=10,
        cpus=1,
        num_workers=0,
    )
    assert outcome.status == "complete", outcome.record
    root = tmp_path / "receipt"
    receipt = json.loads((root / ".batch-resume" / "final.json").read_text())
    expected = {
        "prototypes.npz",
        "evaluation/metrics.csv",
        "evaluation/per_image.csv",
        "evaluation/per_class.csv",
        "evaluation/evaluation_provenance.json",
    }
    assert expected <= set(receipt["files"])
    journal_manifest = json.loads(
        (root / ".batch-resume" / "manifest.json").read_text()
    )
    journal = BatchJournal.open(
        root,
        operation="regions",
        binding=journal_manifest["binding"],
        resume=True,
    )
    journal.require_publication()
    (root / "evaluation" / "metrics.csv").write_text("tampered")
    with pytest.raises(ValueError, match="incomplete"):
        journal.require_publication()

def test_relative_loaded_prototypes_reuse_publishes_without_local_prototype(tmp_path, monkeypatch):
    checkpoint, images, reference, prediction = _online_setup(tmp_path)
    fit, _ = _run_values(
        tmp_path,
        "fit-relative",
        checkpoint=checkpoint,
        input_images_dir=images,
        method="patch",
        k=1,
        foreground_source="alpha",
        reference_data=reference,
        input_data=prediction,
        n_reference=10,
        device="cpu",
        num_workers=0,
        cpus=1,
    )
    assert fit.status == "complete", fit.record
    monkeypatch.chdir(tmp_path)
    reused, _ = _run_values(
        tmp_path,
        "reuse-relative",
        checkpoint=checkpoint,
        input_images_dir=images,
        prototypes=Path("fit-relative/prototypes.npz"),
        input_data=prediction,
        device="cpu",
        num_workers=0,
        cpus=1,
    )
    assert reused.status == "complete", reused.record
    root = tmp_path / "reuse-relative"
    manifest = json.loads((root / "prediction_manifest.json").read_text())
    assert manifest["provenance"]["prototype_mode"] == "loaded"
    assert not (root / "prototypes.npz").exists()
    receipt = json.loads((root / ".batch-resume" / "final.json").read_text())
    assert "prototypes.npz" not in receipt["files"]
    assert not any("fit-relative/prototypes.npz" in key for key in receipt["files"])


def test_region_invalidation_writes_status_before_removing_reports(tmp_path, monkeypatch):
    from otuformer.downstream.batch_resume import BatchJournal
    from otuformer.downstream.segment import recovery

    root = tmp_path / "invalidate"
    journal = BatchJournal.open(
        root, operation="regions", binding={"requested_keys": []}, resume=False
    )
    evaluation = root / "evaluation"
    evaluation.mkdir(parents=True)
    (evaluation / "metrics.csv").write_text("old-metrics")
    (evaluation / "per_image.csv").write_text("old-per-image")
    (evaluation / "per_class.csv").write_text("old-per-class")
    (evaluation / "evaluation_provenance.json").write_text(
        json.dumps(
            {
                "format": "segment-region-evaluation",
                "status": "complete",
                "reason": "",
            }
        )
    )
    original_unlink = Path.unlink

    def interrupt_on_metrics(path, *args, **kwargs):
        if path.name == "metrics.csv":
            raise OSError("injected interruption after provenance revocation")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", interrupt_on_metrics)
    with pytest.raises(OSError, match="injected interruption"):
        recovery.invalidate_region_evaluation(journal)
    stale = json.loads((evaluation / "evaluation_provenance.json").read_text())
    assert stale["status"] == "failed"
    assert stale["reason"] == "batch recovery in progress"
    assert (evaluation / "metrics.csv").read_text() == "old-metrics"
