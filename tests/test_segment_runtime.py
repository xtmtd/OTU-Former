"""Review fixes: input protection, resume paths, exports, solver failure, reader."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from otuformer.downstream.segment.artifacts import (
    PredictionWriter,
    open_predictions,
    write_product_manifest,
)
from otuformer.downstream.segment.inputs import SegmentInputError
from otuformer.downstream.segment.records import (
    ClassSchema,
    ImagePrediction,
    MaskObject,
)
from otuformer.downstream.segment.runtime import (
    run_discover,
    run_evaluate,
    run_predict,
    run_train,
)

from segment_fixtures import write_csv, write_void
from test_segment_cli import _cache_and_truth

SCHEMA = ClassSchema.build(("Head",), (7,))


def _train_request(tmp_path, cache, coco, train, val, **overrides):
    request = {
        "out_dir": tmp_path / "fit",
        "overwrite": False,
        "spatial_input": cache,
        "checkpoint": None,
        "train_data": train,
        "val_data": val,
        "coco_instances": coco,
        "annotations_complete": True,
        "categories": ("Head",),
        "max_epochs": 1,
        "batch_size": 1,
        "save_every_epochs": 1,
        "learning_rate": 1e-2,
        "weight_decay": 0.0,
        "seed": 7,
        "early_stopping_patience": None,
        "lr_schedule": "constant",
        "warmup_epochs": 0.0,
        "long_tail": "none",
        "augmentation": "none",
        "group_column": None,
        "feature_branch": "teacher",
        "feature_layers": None,
        "feature_norm": "backbone",
        "extract_size": "auto",
        "input_bbox_format": "xywh",
        "input_images_dir": None,
        "device": "cpu",
        "num_workers": 0,
        "cpus": 1,
    }
    request.update(overrides)
    return request


def test_overwrite_never_clears_the_checkpoint_or_the_product(tmp_path):
    cache, coco, train, val = _cache_and_truth(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    checkpoint = run_dir / "model.pt"
    checkpoint.write_bytes(b"weights")
    request = _train_request(
        tmp_path,
        cache,
        coco,
        train,
        val,
        out_dir=run_dir,
        overwrite=True,
        spatial_input=None,
        checkpoint=checkpoint,
        input_images_dir=tmp_path / "images",
    )
    with pytest.raises(ValueError, match="overwrite"):
        run_train(request)
    assert checkpoint.is_file()

    # Offline discovery evaluation protects the product it reads.
    product = tmp_path / "product"
    writer = PredictionWriter(
        product, task="semantic", schema=SCHEMA, provenance={}, requested_keys=["a.png"]
    )
    writer.add(
        ImagePrediction(
            image_key="a.png",
            labels=np.ones((4, 4), dtype=np.int32),
            support=np.ones((4, 4), dtype=bool),
        )
    )
    writer.finalize(status="complete")
    with pytest.raises(ValueError, match="overwrite"):
        run_discover(
            {
                "out_dir": product,
                "overwrite": True,
                "predictions": product,
                "truth_data": train,
                "coco_instances": coco,
                "annotations_complete": True,
                "categories": ("Head",),
                "input_images_dir": tmp_path / "images",
                "input_bbox_format": "xywh",
                "cpus": 1,
            }
        )
    assert (product / "prediction_manifest.json").is_file()


def test_joint_discovery_refuses_an_overwrite_that_would_delete_truth(tmp_path):
    cache, coco, train, val = _cache_and_truth(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    truth = run_dir / "truth.csv"
    truth.write_text(Path(val).read_text())
    with pytest.raises(SegmentInputError, match="overwrite"):
        run_discover(
            {
                "out_dir": run_dir,
                "overwrite": True,
                "spatial_input": cache,
                "checkpoint": None,
                "feature_branch": "teacher",
                "feature_layers": None,
                "feature_norm": "backbone",
                "extract_size": "auto",
                "feature_source": "block-grid",
                "max_candidates": None,
                "seed": 1,
                "device": "cpu",
                "batch_size": 2,
                "num_workers": 0,
                "cpus": 1,
                "input_images_dir": None,
                "input_data": None,
                "predictions": None,
                "truth_data": truth,
                "coco_instances": coco,
                "categories": ("Head",),
                "annotations_complete": True,
                "input_bbox_format": "xywh",
                "boundary_tolerance_px": None,
                "save_object_crops": "none",
                "save_masked_image": "none",
                "save_overlay": "none",
                "output_bbox_format": "xywh",
            }
        )
    assert truth.is_file()


def test_solver_failure_is_a_partial_failure_not_a_successful_zero(tmp_path, monkeypatch):
    cache, coco, train, val = _cache_and_truth(tmp_path)
    import otuformer.downstream.segment.discovery as discovery_module

    def _failure(*_args, **_kwargs):
        return ImagePrediction(
            image_key="a.png",
            labels=np.zeros((8, 8), dtype=np.int32),
            support=np.ones((8, 8), dtype=bool),
            diagnostics={"stop_reason": "solver_failure"},
        )

    monkeypatch.setattr(discovery_module, "discover", _failure)
    outcome = run_discover(
        {
            "out_dir": tmp_path / "discovery",
            "overwrite": False,
            "spatial_input": cache,
            "checkpoint": None,
            "feature_branch": "teacher",
            "feature_layers": None,
            "feature_norm": "backbone",
            "extract_size": "auto",
            "feature_source": "block-grid",
            "max_candidates": None,
            "seed": 1,
            "device": "cpu",
            "batch_size": 2,
            "num_workers": 0,
            "cpus": 1,
            "input_images_dir": None,
            "input_data": None,
            "predictions": None,
            "truth_data": None,
            "coco_instances": None,
            "categories": (),
            "annotations_complete": False,
            "input_bbox_format": "xywh",
            "boundary_tolerance_px": None,
            "save_object_crops": "none",
            "save_masked_image": "none",
            "save_overlay": "none",
            "output_bbox_format": "xywh",
        }
    )
    assert outcome.status == "partial"
    assert outcome.exit_code == 1
    assert set(outcome.record["failures"].values()) == {("solver_failure",)}
    manifest = json.loads(
        (tmp_path / "discovery" / "prediction_manifest.json").read_text()
    )
    assert manifest["status"] == "partial"
    assert manifest["retry"]


def _train_once(tmp_path, cache, coco, train, val, **overrides):
    outcome = run_train(_train_request(tmp_path, cache, coco, train, val, **overrides))
    assert outcome.status == "complete"
    return outcome


def test_in_place_resume_and_periodic_branch_both_run(tmp_path):
    cache, coco, train, val = _cache_and_truth(tmp_path)
    first = _train_once(tmp_path, cache, coco, train, val)
    latest = Path(first.record["latest"])
    # In-place resume: the existing run directory is allowed, no overwrite.
    second = run_train(
        _train_request(
            tmp_path,
            cache,
            coco,
            train,
            val,
            max_epochs=2,
            resume=latest,
        )
    )
    assert second.status == "complete"
    assert second.record["best_epoch"] is not None
    assert (tmp_path / "fit" / "logs" / "downstream-segment-train.log").is_file()
    with pytest.raises(SegmentInputError, match="overwrite"):
        run_train(
            _train_request(
                tmp_path,
                cache,
                coco,
                train,
                val,
                max_epochs=3,
                resume=latest,
                overwrite=True,
            )
        )
    # Branch from a periodic snapshot into a fresh directory.
    branch_dir = tmp_path / "branch"
    third = run_train(
        _train_request(
            tmp_path,
            cache,
            coco,
            train,
            val,
            out_dir=branch_dir,
            max_epochs=2,
            resume=tmp_path / "fit" / "head_epoch_0001.pth",
        )
    )
    assert third.status == "complete"
    assert Path(third.record["head"]).parent == branch_dir


def test_resume_refuses_changed_truth_identity(tmp_path):
    from segment_fixtures import annotation, coco_source, image_entry, polygon, write_json

    cache, coco, train, val = _cache_and_truth(tmp_path)
    first = _train_once(tmp_path, cache, coco, train, val)
    payload = json.loads(Path(coco).read_text())
    payload["annotations"][0]["segmentation"] = [polygon(6, 6, 26, 36)]
    changed = write_json(tmp_path / "changed.json", payload)
    with pytest.raises(ValueError, match="identity"):
        run_train(
            _train_request(
                tmp_path,
                cache,
                changed,
                train,
                val,
                max_epochs=2,
                resume=Path(first.record["latest"]),
            )
        )


@pytest.mark.parametrize("crop_mode", ["separate", "sheet"])
def test_exports_are_wired_and_need_original_pixels(tmp_path, crop_mode):
    cache, coco, train, val = _cache_and_truth(tmp_path)
    first = _train_once(tmp_path, cache, coco, train, val)
    base = {
        "out_dir": tmp_path / "predictions",
        "overwrite": False,
        "head": Path(first.record["head"]),
        "spatial_input": cache,
        "checkpoint": None,
        "input_images_dir": tmp_path / "images",
        "input_data": None,
        "inference_mode": "whole",
        "tile_size": None,
        "tile_overlap": 0.25,
        "connectivity": 8,
        "feature_branch": "teacher",
        "feature_layers": None,
        "feature_norm": "backbone",
        "extract_size": "auto",
        "device": "cpu",
        "batch_size": 1,
        "num_workers": 0,
        "cpus": 1,
        "save_object_crops": crop_mode,
        "save_masked_image": "black",
        "save_overlay": "color",
        "output_bbox_format": "xyxy",
    }
    outcome = run_predict(dict(base))
    assert outcome.status == "complete"
    manifest = json.loads((tmp_path / "predictions/prediction_manifest.json").read_text())
    assert manifest["provenance"]["save_object_crops"] == crop_mode
    assert (tmp_path / "predictions" / "logs" / "downstream-segment-predict.log").is_file()
    log = (tmp_path / "predictions" / "logs" / "downstream-segment-predict.log").read_text()
    assert log.count("[Saved]") > 0
    assert log.count("[Saved]") == len(set(line.split("[Saved]", 1)[1] for line in log.splitlines() if "[Saved]" in line))
    assert (tmp_path / "predictions" / "overlay").is_dir()
    assert (tmp_path / "predictions" / "masked").is_dir()
    objects = (tmp_path / "predictions" / "objects.csv").read_text()
    assert "bbox_x0" in objects.splitlines()[0]

    without_images = dict(base)
    without_images["out_dir"] = tmp_path / "no-images"
    without_images["input_images_dir"] = None
    with pytest.raises(SegmentInputError, match="input-images-dir"):
        run_predict(without_images)


def test_seed_controls_head_initialization(tmp_path):
    from test_segment_head import _FakeSource, _training_fixture
    from otuformer.downstream.segment.head import fit_head
    from otuformer.downstream.segment.inputs import load_supervision

    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    settings = {
        "learning_rate": 0.01,
        "max_epochs": 1,
        "seed": 17,
        "batch_size": 1,
        "save_every_epochs": 1,
        "augmentation": "none",
        "long_tail": "none",
        "lr_schedule": "constant",
    }
    torch.manual_seed(1)
    left = fit_head(
        _FakeSource(), train, val, out_dir=tmp_path / "left", settings=settings
    )
    torch.manual_seed(9999)
    right = fit_head(
        _FakeSource(), train, val, out_dir=tmp_path / "right", settings=settings
    )
    left_head = torch.load(left["head"], weights_only=True)["head"]
    right_head = torch.load(right["head"], weights_only=True)["head"]
    for key, value in left_head.items():
        assert torch.equal(value, right_head[key]), key


def test_read_product_validates_paths_and_content(tmp_path):
    from otuformer.downstream.segment.artifacts import write_prediction

    labels = np.zeros((4, 4), dtype=np.int32)
    labels[1:3, 1:3] = 1
    from pycocotools import mask as mask_utils

    packed = mask_utils.encode(np.asfortranarray((labels == 1).astype(np.uint8)))
    obj = MaskObject(
        object_id="o1",
        class_id=1,
        mask_rle={
            "size": [4, 4],
            "counts": packed["counts"].decode("ascii"),
        },
        bbox_xywh=(1, 1, 2, 2),
        area=4,
        score=0.5,
        score_basis="mean-class-probability",
    )
    root = tmp_path / "product"
    writer = PredictionWriter(
        root, task="semantic", schema=SCHEMA, provenance={}, requested_keys=["a.png"]
    )
    writer.add(
        ImagePrediction(
            image_key="a.png",
            labels=labels,
            support=np.ones((4, 4), dtype=bool),
            objects=(obj,),
        )
    )
    writer.finalize(status="complete")
    with pytest.raises(ValueError, match="task"):
        open_predictions(root, expected_task="discovery")

    # An escaping artifact path is refused even with matching digests.
    manifest = json.loads((root / "prediction_manifest.json").read_text())
    manifest["images"][0]["mask_path"] = "masks/../../outside.png"
    write_product_manifest(root, manifest)
    with pytest.raises(ValueError, match="escaping"):
        open_predictions(root)

    # A forged region whose area does not match its RLE is refused on read.
    manifest["images"][0]["mask_path"] = writer.rows["a.png"]["mask_path"]
    write_product_manifest(root, manifest)
    regions_path = root / manifest["images"][0]["regions_path"]
    regions = json.loads(regions_path.read_text())
    regions["objects"][0]["area"] = 99
    regions_path.write_text(json.dumps(regions))
    import hashlib

    manifest["images"][0]["regions_sha256"] = hashlib.sha256(
        regions_path.read_bytes()
    ).hexdigest()
    write_product_manifest(root, manifest)
    product = open_predictions(root, expected_task="semantic")
    with pytest.raises(ValueError, match="area"):
        product.read("a.png")


def test_evaluation_uses_the_verified_truth_category_ids(tmp_path):
    """A product whose source ids are 1 must still score COCO Head=7 truth."""
    from otuformer.downstream.segment.evaluation import evaluate_product
    from otuformer.downstream.segment.inputs import load_supervision

    from segment_fixtures import (
        annotation,
        coco_source,
        image_entry,
        polygon,
        write_image,
        write_json,
    )

    root = tmp_path / "images"
    write_image(root / "a.png", size=(8, 8))
    coco = write_json(
        tmp_path / "coco.json",
        coco_source(
            [image_entry(1, "a.png", 8, 8)],
            [annotation(1, 1, 7, [polygon(0, 0, 4, 8)], bbox=(0, 0, 4, 8), area=32.0)],
            categories=[{"id": 7, "name": "Head"}],
        ),
    )
    truth = load_supervision(
        write_csv(tmp_path / "truth.csv", ["image", "annotation_status"], [["a.png", "complete"]]),
        coco_instances=coco,
        image_root=root,
        categories=("Head",),
    )
    labels = np.zeros((8, 8), dtype=np.int32)
    labels[:, :4] = 1
    product_dir = tmp_path / "product"
    writer = PredictionWriter(
        product_dir,
        task="semantic",
        schema=ClassSchema.build(("Head",), (1,)),
        provenance={"connectivity": 8},
        requested_keys=["a.png"],
    )
    from otuformer.downstream.segment.regions import extract_regions
    support = np.ones((8, 8), dtype=bool)
    writer.add(
        ImagePrediction(
            image_key="a.png",
            labels=labels,
            support=support,
            objects=extract_regions(labels, support),
        )
    )
    writer.finalize(status="complete")
    result = evaluate_product(
        open_predictions(product_dir), truth, out_dir=tmp_path / "evaluation"
    )
    assert result["status"] == "complete"
    assert result["metrics"]["foreground_miou"] == 1.0
    assert result["per_image"][0]["truth_foreground"] == 32


def test_evaluation_reports_incomplete_for_a_failed_truth_image(tmp_path):
    cache, coco, train, val = _cache_and_truth(tmp_path)
    first = _train_once(tmp_path, cache, coco, train, val)
    product_dir = tmp_path / "product"
    writer = PredictionWriter(
        product_dir,
        task="semantic",
        schema=ClassSchema.build(("Head",), (7,)),
        provenance={},
        requested_keys=["a.png", "b.png"],
    )
    writer.add(
        ImagePrediction(
            image_key="a.png",
            labels=np.zeros((40, 48), dtype=np.int32),
            support=np.ones((40, 48), dtype=bool),
        )
    )
    writer.finalize(status="partial", failures={"b.png": ("image_decode_failed",)})
    outcome = run_evaluate(
        {
            "out_dir": tmp_path / "evaluation",
            "overwrite": False,
            "predictions": product_dir,
            "truth_data": val,
            "coco_instances": coco,
            "annotations_complete": True,
            "categories": (),
            "input_bbox_format": "xywh",
            "group_column": None,
            "connectivity": None,
            "boundary_tolerance_px": None,
            "cpus": 1,
        }
    )
    assert outcome.status == "partial"
    assert outcome.record["status"] == "incomplete"
    assert outcome.record["missing"] == ["b.png"]
    summary = json.loads((tmp_path / "evaluation" / "summary.json").read_text())
    assert summary["formal_metrics"].startswith("not reported")


def test_batch_dice_pools_pixels_across_images():
    from otuformer.downstream.segment.head import semantic_loss

    torch.manual_seed(0)
    # Image A: some foreground; image B: background only.
    logits_a = torch.tensor([[2.0, -1.0, 0.0], [-2.0, 1.0, 0.5]], dtype=torch.float64)
    labels_a = torch.tensor([0, 0, 1])
    logits_b = torch.tensor([[1.5, -1.0, 0.2], [-1.5, 0.4, 0.1]], dtype=torch.float64)
    labels_b = torch.tensor([0, 0, 0])
    pooled, _ = semantic_loss(
        torch.cat([logits_a, logits_b], dim=1),
        torch.cat([labels_a, labels_b]),
        torch.ones(6, dtype=torch.bool),
    )
    per_image = (
        semantic_loss(logits_a, labels_a, torch.ones(3, dtype=torch.bool))[0]
        + semantic_loss(logits_b, labels_b, torch.ones(3, dtype=torch.bool))[0]
    ) / 2
    assert not torch.allclose(pooled, per_image)
    # Independent pooled reference: Dice over all six pixels, classes present.
    selected = torch.cat([logits_a, logits_b], dim=1)
    bare = semantic_loss(selected, torch.cat([labels_a, labels_b]), torch.ones(6, dtype=torch.bool))[1]
    probs = torch.softmax(selected, dim=0)
    truth = (torch.cat([labels_a, labels_b]) == 1).double()
    dice = 1 - (2 * (probs[1] * truth).sum() + 1) / (probs[1].sum() + truth.sum() + 1)
    assert float(bare["dice"]) == pytest.approx(float(dice))


def test_load_head_ignores_source_provenance_but_not_the_contract(tmp_path):
    from otuformer.downstream.segment.head import load_head

    contract = {
        "mode": "spatial-product",
        "checkpoint_sha256": "c" * 64,
        "branch": "teacher",
        "model_name": "vit_tiny_patch16_224",
        "layer": "blocks.11",
        "norm": "backbone",
        "input_hw": [32, 32],
        "patch_hw": [16, 16],
        "grid_hw": [2, 2],
        "position": None,
        "product_id": "product-a",
    }
    head = torch.nn.Conv2d(8, SCHEMA.class_count, 1)
    payload = {
        "format": "segment-head-v2",
        "arch": "linear",
        "upsample": 1,
        "tuned_blocks": 0, "tuned_names": [], "tuned": {}, "tuned_digest": None,
        "head": head.state_dict(),
        "schema": SCHEMA.to_json(),
        "feature": contract,
        "network_size": 32,
    }
    torch.save(payload, tmp_path / "head.pth")
    online = {**contract, "mode": "checkpoint", "product_id": None}
    loaded, schema, _ = load_head(tmp_path / "head.pth", expected_feature=online)
    assert schema == SCHEMA and loaded.out_channels == SCHEMA.class_count
    with pytest.raises(ValueError, match="layer"):
        load_head(
            tmp_path / "head.pth",
            expected_feature={**online, "layer": "blocks.5"},
        )
    with pytest.raises(ValueError, match="norm"):
        load_head(tmp_path / "head.pth", expected_feature={**online, "norm": "none"})
