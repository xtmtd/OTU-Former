"""Regression checks for the second segmentation contract audit."""

from pathlib import Path

import pytest

from otuformer.downstream.segment import head, runtime, snapshots
from otuformer.downstream.segment.inputs import SegmentInputError
from tests.downstream.segment.support.segment_cli import _cache_and_truth
from tests.downstream.segment.support.fixtures import write_csv
from tests.downstream.segment.support.segment_runtime import _train_once, _train_request


def _discover_request(tmp_path, **changes):
    values = {"out_dir": tmp_path / "discovery", "batch_size": 2, "cpus": 1}
    values.update(changes)
    return values


@pytest.mark.parametrize("name", [
    "logs/epoch_metrics.segment.csv",
    "logs/training_curves_segment.pdf",
    "logs/downstream-segment-train.log",
    ".run_marker.json.tmp",
])
def test_resume_refuses_all_external_managed_paths_before_any_write(tmp_path, name):
    cache, coco, train, val = _cache_and_truth(tmp_path)
    result = _train_once(tmp_path, cache, coco, train, val)
    run = tmp_path / "fit"
    outside = tmp_path / "outside"
    outside.write_bytes(b"preserve external bytes")
    target = run / name
    target.unlink(missing_ok=True)
    target.symlink_to(outside)
    before = {p.name: p.read_bytes() for p in run.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match="symlink|outside"):
        runtime.run_train(_train_request(
            tmp_path, cache, coco, train, val,
            max_epochs=2, resume=Path(result.record["latest"]),
        ))
    assert outside.read_bytes() == b"preserve external bytes"
    assert before == {p.name: p.read_bytes() for p in run.iterdir() if p.is_file()}


def test_invalid_training_settings_preserve_existing_output(tmp_path):
    cache, coco, train, val = _cache_and_truth(tmp_path)
    run = tmp_path / "fit"
    run.mkdir()
    sentinel = run / "keep.txt"
    sentinel.write_text("old result")
    with pytest.raises(ValueError, match="learning_rate"):
        runtime.run_train(_train_request(
            tmp_path, cache, coco, train, val,
            learning_rate=-1, overwrite=True,
        ))
    assert sentinel.read_text() == "old result"


def test_unexpected_segment_failure_keeps_traceback_in_run_log(tmp_path, monkeypatch):
    import sys
    import time

    out = tmp_path / "segment"
    terminal = sys.stdout
    state = {
        "operation": "discover",
        "request": {},
        "started": time.monotonic(),
        "output": None,
        "logger": None,
        "terminal": terminal,
        "command_line": "otuformer downstream segment discover",
        "explicit": frozenset(),
    }
    token = runtime._ACTIVE_RUN.set(state)

    def fail(request, **_kwargs):
        runtime._prepare_out_dir(request, ())
        (out / "unfinalized.json").write_text("{}")
        raise RuntimeError("injected segment failure")

    try:
        outcome = runtime._run_lifecycle("discover")(fail)({"out_dir": out})
    finally:
        sys.stdout = terminal
        runtime._ACTIVE_RUN.reset(token)

    log = (out / "logs" / "downstream-segment-discover.log").read_text()
    assert outcome.status == "failed"
    assert "Traceback (most recent call last)" in log
    assert "RuntimeError: injected segment failure" in log
    assert "[Error] RuntimeError: injected segment failure" in log
    assert "[Error] Segment discover: failed in " in log
    assert "No finalized discover product was published" in log
    assert "intermediate files are left unverified" in log
    assert "[Saved]" not in log
    assert log.splitlines()[-1].endswith("s.")


def test_cached_source_refuses_wrong_branch_and_size(tmp_path):
    from otuformer.downstream.segment.features import prepare_source
    cache, *_ = _cache_and_truth(tmp_path)
    for kwargs in ({"branch": "student"}, {"extract_size": 448}):
        with pytest.raises(ValueError, match="branch|size|contract"):
            prepare_source(spatial_input=cache, **kwargs)


def test_discovery_batch_failure_preserves_good_images(tmp_path, monkeypatch):
    from otuformer.downstream.segment.features import SegmentFeatureSource
    cache, *_ = _cache_and_truth(tmp_path)
    original = SegmentFeatureSource.iter_grids
    def failing(self, rows, **kwargs):
        for row in rows:
            if row.image_key == "b.png":
                raise ValueError("injected feature failure")
            yield from original(self, [row], **kwargs)
    monkeypatch.setattr(SegmentFeatureSource, "iter_grids", failing)
    outcome = runtime.run_discover(_discover_request(tmp_path, spatial_input=cache))
    from otuformer.downstream.segment.artifacts import open_predictions
    product = open_predictions(tmp_path / "discovery")
    assert outcome.exit_code == 1
    assert product.keys == ("a.png",)
    assert product.index["b.png"]["status"] == "failed"


def test_offline_discovery_requires_one_reference_and_passes_tolerance(tmp_path):
    import json
    cache, coco, train, _ = _cache_and_truth(tmp_path)
    runtime.run_discover(_discover_request(tmp_path, spatial_input=cache))
    request = _discover_request(tmp_path, predictions=tmp_path / "discovery",
        truth_data=train, coco_instances=coco, annotations_complete=True,
        out_dir=tmp_path / "evaluation", boundary_tolerance_px=9)
    data = json.loads(coco.read_text())
    data["categories"].append({"id": 99, "name": "Other"})
    coco.write_text(json.dumps(data))
    with pytest.raises(SegmentInputError, match="reference"):
        runtime.run_discover(request)
    request["categories"] = ("Head",)
    runtime.run_discover(request)
    import csv
    rows = list(csv.DictReader((tmp_path / "evaluation" / "per_image.csv").open()))
    assert all(int(row["boundary_tolerance_px"]) == 9 for row in rows)


def test_joint_online_corrupt_truth_keeps_good_predictions(tmp_path):
    from tests.spatial.support.helpers import write_checkpoint
    from tests.downstream.segment.support.fixtures import write_image, write_json, coco_source, image_entry, annotation, polygon
    images = tmp_path / "images"
    write_image(images / "a.png", size=(32, 32))
    (images / "b.png").write_bytes(b"corrupt image bytes")
    checkpoint = write_checkpoint(tmp_path / "model.pth", image_size=32)
    coco = write_json(tmp_path / "coco.json", coco_source(
        [image_entry(1, "a.png", 32, 32), image_entry(2, "b.png", 32, 32)],
        [annotation(i, i, 7, [polygon(4, 4, 20, 20)]) for i in (1, 2)],
        categories=[{"id": 7, "name": "Head"}]))
    truth = write_csv(tmp_path / "truth.csv", ["image"], [["a.png"], ["b.png"]])
    outcome = runtime.run_discover(_discover_request(tmp_path, checkpoint=checkpoint,
        input_images_dir=images, truth_data=truth, coco_instances=coco,
        annotations_complete=True, categories=("Head",)))
    assert outcome.exit_code == 1
    import json
    summary = json.loads((tmp_path / "discovery/evaluation/summary.json").read_text())
    assert summary["status"] == "incomplete"
    assert summary["missing"] == ["b.png"]
    assert (tmp_path / "discovery/predictions/retry.csv").read_text().splitlines() == ["image", "b.png"]


def test_unsafe_prediction_path_is_global_error(tmp_path):
    from otuformer.downstream.segment.inputs import load_prediction_inventory
    images = tmp_path / "images"
    images.mkdir()
    external = tmp_path / "external.png"
    external.write_bytes(b"external")
    (images / "escape.png").symlink_to(external)
    selection = write_csv(tmp_path / "select.csv", ["image"], [["escape.png"]])
    with pytest.raises(SegmentInputError, match="outside|escape"):
        load_prediction_inventory(image_root=images, selection=selection)


def test_photometric_changes_reach_prepared_rgb(tmp_path, monkeypatch):
    from PIL import Image
    from otuformer.downstream.segment import features
    from otuformer.downstream.segment.records import ViewRequest
    from tests.downstream.segment.support.segment_features import _row, _state, _checkpoint
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(3)})
    row = _row(tmp_path)
    with features.prepare_source(checkpoint=checkpoint, extract_size=32, device="cpu") as source:
        request = ViewRequest(row, augmentation="conservative", augmentation_seed=3)
        monkeypatch.setattr(features, "_photometric", lambda image, rng: Image.new("RGB", image.size, (255, 0, 0)))
        red = source._prepare_one(request)
        monkeypatch.setattr(features, "_photometric", lambda image, rng: Image.new("RGB", image.size, (0, 255, 0)))
        green = source._prepare_one(request)
    import torch
    assert not torch.equal(red.rgb, green.rgb)
    assert red.trace.to_json() == green.trace.to_json()


@pytest.mark.parametrize("directory", ["labels", "masks", "regions"])
def test_product_refuses_symlinked_artifact_directory(tmp_path, directory):
    from otuformer.downstream.segment.artifacts import _require_product_path
    root = tmp_path / "product"
    root.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    (root / directory).symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink|outside"):
        _require_product_path(root, directory + "/x.png", directory, "a.png")


@pytest.mark.parametrize("damage", ["labels", "bbox", "score", "dimensions", "support"])
def test_product_rejects_inconsistent_region_content(tmp_path, damage):
    import json, hashlib
    import numpy as np
    from PIL import Image
    from pycocotools import mask as mu
    from otuformer.downstream.segment.artifacts import PredictionWriter, open_predictions, write_product_manifest
    from otuformer.downstream.segment.records import ClassSchema, ImagePrediction, MaskObject
    labels = np.zeros((4, 4), dtype=np.int32)
    labels[3, 3] = 1
    packed = mu.encode(np.asfortranarray((labels > 0).astype(np.uint8)))
    obj = MaskObject("o", 1, {"size": [4, 4], "counts": packed["counts"].decode()}, (3, 3, 1, 1), 1, .8, "mean")
    writer = PredictionWriter(tmp_path, task="semantic", schema=ClassSchema.build(("Head",), (7,)), provenance={}, requested_keys=("a.png",))
    writer.add(ImagePrediction("a.png", labels, np.ones((4, 4), bool), (obj,)))
    manifest = writer.finalize(status="complete")
    row = manifest["images"][0]
    regions_path = tmp_path / row["regions_path"]
    regions = json.loads(regions_path.read_text())
    if damage == "labels":
        Image.fromarray(np.zeros((4, 4), np.uint8)).save(tmp_path / row["mask_path"])
        row["mask_sha256"] = hashlib.sha256((tmp_path / row["mask_path"]).read_bytes()).hexdigest()
    elif damage == "bbox":
        regions["objects"][0]["bbox"] = [0, 0, 1, 1]
    elif damage == "score":
        regions["objects"][0]["score"] = float("nan")
    elif damage == "dimensions":
        row["width"] = 5
    else:
        payload = json.loads((tmp_path / row["support_path"]).read_text())
        payload["kind"] = "rle"
        empty = mu.encode(np.asfortranarray(np.zeros((4, 4), np.uint8)))
        payload.update(size=[4, 4], counts=empty["counts"].decode())
        (tmp_path / row["support_path"]).write_text(json.dumps(payload))
        row["support_sha256"] = hashlib.sha256((tmp_path / row["support_path"]).read_bytes()).hexdigest()
    regions_path.write_text(json.dumps(regions))
    row["regions_sha256"] = hashlib.sha256(regions_path.read_bytes()).hexdigest()
    write_product_manifest(tmp_path, manifest)
    with pytest.raises(ValueError):
        open_predictions(tmp_path).read("a.png")


def test_discovery_with_truth_and_no_input_predicts_truth_selection(tmp_path):
    cache, coco, train, _ = _cache_and_truth(tmp_path)
    outcome = runtime.run_discover(_discover_request(tmp_path, spatial_input=cache,
        truth_data=train, coco_instances=coco, annotations_complete=True, categories=("Head",)))
    from otuformer.downstream.segment.artifacts import open_predictions
    assert outcome.exit_code == 0
    assert tuple(open_predictions(tmp_path / "discovery/predictions").index) == ("a.png",)


def test_predict_restores_fitted_layer_size_and_norm(tmp_path):
    from tests.downstream.segment.support.segment_features import _checkpoint, _state
    from tests.downstream.segment.support.segment_head import _training_fixture
    from otuformer.downstream.segment.inputs import load_supervision
    from otuformer.downstream.segment.features import prepare_source
    root, coco, train, val = _training_fixture(tmp_path)
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(3)})
    training = load_supervision(train, coco_instances=coco, image_root=root)
    validation = load_supervision(val, coco_instances=coco, image_root=root)
    with prepare_source(checkpoint=checkpoint, layer="blocks.0", feature_norm="none", extract_size=64, device="cpu", purpose="semantic") as source:
        fit = head.fit_head(source, training, validation, out_dir=tmp_path / "fit", settings={"learning_rate": .01, "max_epochs": 1})
    request = {"checkpoint": checkpoint, "head": fit["head"], "input_images_dir": root,
               "out_dir": tmp_path / "predicted", "cpus": 1}
    assert runtime.run_predict(request).exit_code == 0
    request.update(out_dir=tmp_path / "rejected", extract_size=32)
    with pytest.raises(ValueError, match="size|input_hw"):
        runtime.run_predict(request, explicit_options=frozenset({"extract_size"}))
    assert not (tmp_path / "rejected").exists()


def test_early_stop_always_saves_final_epoch_snapshot(tmp_path, monkeypatch):
    cache, coco, train, val = _cache_and_truth(tmp_path)
    monkeypatch.setattr(head, "_validate", lambda *a, **k: {"foreground_miou": .5, "foreground_mdice": .6,
                                                         "foreground_boundary_iou": .3})
    result = _train_once(tmp_path, cache, coco, train, val, max_epochs=8,
                         early_stopping_patience=1, save_every_epochs=10)
    assert result.record["updates"] == 2
    assert (tmp_path / "fit/head_epoch_0002.pth").is_file()


@pytest.mark.parametrize("changes", [
    {"inference_mode": "whole", "tile_overlap": .3},
    {"inference_mode": "sliding", "tile_size": 1, "tile_overlap": float("nan")},
    {"batch_size": 0},
])
def test_predict_invalid_options_fail_preflight(tmp_path, changes):
    request = {"head": tmp_path / "h", "checkpoint": tmp_path / "c", "out_dir": tmp_path / "out"}
    request.update(changes)
    with pytest.raises(ValueError):
        runtime.validate_request("predict", request, explicit_options=frozenset(changes))


def test_coco_adapter_reports_all_standard_statistics(tmp_path):
    from tests.downstream.segment.support.segment_evaluation import _fixture, _product, _mask_object
    from otuformer.downstream.segment.evaluation import evaluate_product
    import numpy as np, csv
    truth = _fixture(tmp_path)
    labels = np.zeros((8, 8), np.int32)
    labels[:, :4] = 1
    product = _product(tmp_path, labels, objects=(_mask_object(labels > 0),))
    evaluate_product(product, truth, out_dir=tmp_path / "evaluation")
    rows = {row["metric"] for row in csv.DictReader((tmp_path / "evaluation/coco_metrics.csv").open())}
    assert {"AP_medium_segm", "AP_large_segm", "AR1_segm", "AR10_segm", "AR100_segm", "AR_small_segm", "AR_medium_segm", "AR_large_segm"} <= rows


def test_ap_small_uses_rle_area_even_when_bbox_is_large(tmp_path):
    import numpy as np, csv
    from pycocotools import mask as mu
    from tests.downstream.segment.support.fixtures import write_json, write_image, coco_source, image_entry, annotation, polygon
    from otuformer.downstream.segment.inputs import load_supervision
    from otuformer.downstream.segment.artifacts import PredictionWriter, open_predictions
    from otuformer.downstream.segment.records import ClassSchema, ImagePrediction, MaskObject
    from otuformer.downstream.segment.evaluation import evaluate_product
    root = tmp_path / "images"
    write_image(root / "a.png", size=(128, 128))
    coco = write_json(tmp_path / "c.json", coco_source([image_entry(1, "a.png", 128, 128)],
        [annotation(0, 1, 7, [polygon(100, 100, 108, 108)], bbox=(100, 100, 8, 8), area=64)],
        categories=[{"id": 7, "name": "Head"}]))
    truth = load_supervision(write_csv(tmp_path / "truth.csv", ["image"], [["a.png"]]),
        coco_instances=coco, image_root=root, annotations_complete=True)
    false = np.zeros((128, 128), bool)
    false[np.arange(64), np.arange(64)] = True
    true = np.zeros_like(false)
    true[100:108, 100:108] = True
    objects = []
    for index, (mask, bbox, score) in enumerate([(false, (0, 0, 64, 64), .9), (true, (100, 100, 8, 8), .8)]):
        packed = mu.encode(np.asfortranarray(mask.astype(np.uint8)))
        objects.append(MaskObject(str(index), 1, {"size": [128, 128], "counts": packed["counts"].decode()}, bbox, 64, score, "rank"))
    writer = PredictionWriter(tmp_path / "p", task="discovery", schema=ClassSchema.build(("Head",), (7,)), provenance={}, requested_keys=("a.png",))
    writer.add(ImagePrediction("a.png", (false | true).astype(np.int32), np.ones_like(false), tuple(objects)))
    writer.finalize(status="complete")
    evaluate_product(open_predictions(tmp_path / "p"), truth, out_dir=tmp_path / "evaluation")
    metrics = {r["metric"]: r["value"] for r in csv.DictReader((tmp_path / "evaluation/coco_metrics.csv").open())}
    assert float(metrics["AP_small_segm"]) == pytest.approx(.5)
    naive = [{"image_id": 1, "category_id": 7, "segmentation": dict(obj.mask_rle), "bbox": list(obj.bbox_xywh), "score": obj.score} for obj in objects]
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(coco))
        # COCOeval uses zero as unmatched; pin this behavior separately below.
        gt.dataset["annotations"][0]["id"] = 1
        gt.createIndex()
        result = gt.loadRes(naive)
        evaluator = COCOeval(gt, result, "segm")
        evaluator.evaluate(); evaluator.accumulate(); evaluator.summarize()
    assert result.anns[1]["area"] == 4096
    assert evaluator.stats[3] == pytest.approx(1.0)


def test_parallel_views_preserve_seeded_pixels_and_geometry(tmp_path):
    import torch
    from tests.downstream.segment.support.segment_features import _checkpoint, _state, _row
    from otuformer.downstream.segment.features import prepare_source
    from otuformer.downstream.segment.records import ViewRequest
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(3)})
    row = _row(tmp_path)
    requests = [ViewRequest(row, augmentation="conservative", augmentation_seed=seed) for seed in (3, 1, 2)]
    with prepare_source(checkpoint=checkpoint, extract_size=32, device="cpu") as source:
        serial = list(source.prepare_views(requests, num_workers=0))
        parallel = list(source.prepare_views(requests, num_workers=2))
    assert all(torch.equal(a.rgb, b.rgb) and a.trace.to_json() == b.trace.to_json()
               for a, b in zip(serial, parallel))


def test_prepare_views_uses_ordered_workers(monkeypatch):
    from otuformer.downstream.segment.features import SegmentFeatureSource
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    calls = []
    class RecordingPool(ThreadPoolExecutor):
        def __init__(self, max_workers):
            calls.append(max_workers)
            super().__init__(max_workers=max_workers)
    monkeypatch.setattr("concurrent.futures.ThreadPoolExecutor", RecordingPool)
    source = SimpleNamespace(_prepared=object(), _prepare_one=lambda request: request * 2)
    assert list(SegmentFeatureSource.prepare_views(source, [3, 1, 2], num_workers=2)) == [6, 2, 4]
    assert calls == [2]


def test_evaluate_rejects_edited_product_before_overwrite(tmp_path):
    from tests.downstream.segment.support.segment_evaluation import _fixture, _product
    import numpy as np
    truth = _fixture(tmp_path)
    product = _product(tmp_path, np.zeros((8, 8), dtype=np.int32))
    row = product.index["a.png"]
    (product.root / row["mask_path"]).write_bytes(b"corrupt")
    out = tmp_path / "evaluation"
    out.mkdir()
    sentinel = out / "keep"
    sentinel.write_bytes(b"original")
    request = {"predictions": product.root, "truth_data": tmp_path / "truth.csv",
               "coco_instances": tmp_path / "coco.json", "out_dir": out,
               "annotations_complete": True, "overwrite": True}
    with pytest.raises(ValueError):
        runtime.run_evaluate(request)
    assert sentinel.read_bytes() == b"original"


@pytest.mark.parametrize("failure,code,status", [(ValueError("runtime failed"), 1, "failed"), (KeyboardInterrupt(), 130, "interrupted")])
def test_runtime_records_failures_after_output_setup(tmp_path, monkeypatch, failure, code, status):
    from tests.downstream.segment.support.segment_evaluation import _fixture, _product
    import numpy as np
    import sys
    _fixture(tmp_path)
    product = _product(tmp_path, np.zeros((8, 8), dtype=np.int32))
    from otuformer.downstream.segment import evaluation
    terminal = sys.stdout
    def fail(*args, **kwargs):
        print("[Info] evaluation entered")
        raise failure
    monkeypatch.setattr(evaluation, "evaluate_product", fail)
    out = tmp_path / "evaluation"
    request = {"predictions": product.root, "truth_data": tmp_path / "truth.csv", "coco_instances": tmp_path / "coco.json",
               "annotations_complete": True, "out_dir": out}
    outcome = runtime.run_evaluate(request)
    assert (outcome.exit_code, outcome.status) == (code, status)
    content = (out / "logs" / "downstream-segment-evaluate.log").read_text()
    assert "otuformer " in content and "(commit " in content
    assert "[Info] Segment evaluate: started" in content
    assert str(out) in content
    assert "[Info] evaluation entered" in content
    assert f"[Error] Segment evaluate: {status}" in content  # failure/interruption tag
    # The terminal record is the last line and carries no CLI exit-code plumbing.
    # The terminal record carries a rounded duration, so do not pin its value.
    import re
    last = content.splitlines()[-1]
    assert re.search(rf"\[Error\] Segment evaluate: {status} in [\d.]+ s\.$", last)
    assert "[Error]" in content and type(failure).__name__ in content
    assert sys.stdout is terminal


def test_normalized_cut_rejects_finite_but_invalid_eigenvectors(monkeypatch):
    import numpy as np
    from otuformer.downstream.segment.discovery import _normalized_cut
    monkeypatch.setattr("scipy.linalg.eigh", lambda matrix: (np.array([-.5, .5, 1.]), np.eye(3)))
    with pytest.raises(ValueError, match="residual"):
        _normalized_cut(np.ones((3, 3)) - np.eye(3))


def test_marker_requires_matching_run_id(tmp_path):
    import json
    import torch
    from tests.downstream.segment.support.segment_formats import (
        make_segment_snapshot,
    )

    state = make_segment_snapshot(run_id="a", epoch=1)
    path = tmp_path / "head_latest.pth"
    torch.save(state, path)
    from otuformer.data.provenance import sha256_bytes
    (tmp_path / "run_marker.json").write_text(json.dumps({
        "run_id": "b", "latest_epoch": 1, "latest_sha256": sha256_bytes(path.read_bytes()),
    }))
    with pytest.raises(ValueError, match="run.*id|run_id"):
        snapshots.load_training_snapshot(path, expected={}, out_dir=tmp_path)

def test_failed_after_finalization_reports_finalized_product(tmp_path, capsys):
    import numpy as np

    from otuformer.downstream.segment.artifacts import PredictionWriter
    from otuformer.downstream.segment.records import ClassSchema, ImagePrediction, RunOutcome

    out = tmp_path / "segment"
    writer = PredictionWriter(
        out,
        task="discovery",
        schema=ClassSchema.build(("foreground",), (1,)),
        provenance={"connectivity": 8},
        requested_keys=("a.png",),
        images={"a.png": {"width": 5, "height": 4, "image_sha256": "a" * 64}},
    )
    writer.add(
        ImagePrediction(
            "a.png",
            np.zeros((4, 5), dtype=np.int32),
            np.ones((4, 5), dtype=bool),
            objects=(),
        )
    )
    writer.finalize(status="complete")
    assert (out / "prediction_manifest.json").is_file()
    outcome = RunOutcome(
        status="failed",
        exit_code=runtime.EXIT_PARTIAL,
        record={"error": "post-finalization failure"},
    )
    artifacts = runtime._report_outputs(out, "discover", outcome, 1.0)
    printed = capsys.readouterr().out
    assert "No finalized discover product was published" not in printed
    assert "prediction_manifest.json" in artifacts
    assert f"[Saved] {out / 'prediction_manifest.json'}" in printed
    assert "[Error] Segment discover: failed in 1.00 s." in printed
