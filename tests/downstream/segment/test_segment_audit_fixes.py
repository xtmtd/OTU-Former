"""Regressions for the post-implementation segmentation audit."""

import pytest

from otuformer.downstream.segment import runtime
from tests.downstream.segment.support.segment_cli import _cache_and_truth
from tests.downstream.segment.support.segment_runtime import _train_once


def test_offline_output_cannot_be_inside_prediction_product(tmp_path):
    cache, coco, train, _ = _cache_and_truth(tmp_path)
    product = tmp_path / "product"
    runtime.run_discover({"spatial_input": cache, "out_dir": product, "cpus": 1})
    masks = product / "labels"
    sentinel = masks / "old.png"
    sentinel.write_bytes(b"original prediction")
    with pytest.raises(ValueError, match="input|product"):
        runtime.run_discover({"predictions": product, "truth_data": train,
                              "coco_instances": coco, "out_dir": masks,
                              "annotations_complete": True, "categories": ("Head",),
                              "overwrite": True, "cpus": 1})
    assert sentinel.read_bytes() == b"original prediction"


def test_cached_attention_k_is_rejected_before_output_cleanup(tmp_path):
    cache, *_ = _cache_and_truth(tmp_path)
    out = tmp_path / "existing-result"
    out.mkdir()
    sentinel = out / "keep"
    sentinel.write_bytes(b"old output")
    with pytest.raises(ValueError, match="attention|block"):
        runtime.run_discover({"spatial_input": cache, "feature_source": "attention-k",
                              "out_dir": out, "overwrite": True, "cpus": 1})
    assert sentinel.read_bytes() == b"old output"


def test_cached_export_identity_is_checked_before_output_cleanup(tmp_path):
    from PIL import Image
    cache, coco, train, val = _cache_and_truth(tmp_path)
    trained = _train_once(tmp_path, cache, coco, train, val)
    Image.new("RGB", (48, 40), "red").save(tmp_path / "images/a.png")
    out = tmp_path / "existing-result"
    out.mkdir()
    sentinel = out / "keep"
    sentinel.write_bytes(b"old output")
    with pytest.raises(ValueError, match="identity|bytes"):
        runtime.run_predict({"spatial_input": cache, "head": trained.record["head"],
                             "input_images_dir": tmp_path / "images", "save_overlay": "color",
                             "out_dir": out, "overwrite": True, "cpus": 1})
    assert sentinel.read_bytes() == b"old output"


def test_validation_missing_a_selected_class_preserves_output(tmp_path):
    import json
    from otuformer.downstream.segment.head import fit_head
    from otuformer.downstream.segment.inputs import load_supervision
    from tests.downstream.segment.support.segment_head import _FakeSource, _training_fixture
    root, coco, training, validation = _training_fixture(tmp_path)
    payload = json.loads(coco.read_text())
    payload["annotations"] = [a for a in payload["annotations"]
                              if not (a["image_id"] >= 3 and a["category_id"] == 7)]
    coco.write_text(json.dumps(payload))
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    out = tmp_path / "fit"
    out.mkdir()
    sentinel = out / "keep"
    sentinel.write_bytes(b"old output")
    with pytest.raises(ValueError, match="validation.*pixel|pixel.*validation"):
        fit_head(_FakeSource(), train, val, out_dir=out,
                 settings={"learning_rate": .01, "max_epochs": 1, "batch_size": 1})
    assert sentinel.read_bytes() == b"old output"
    assert not (out / "head_latest.pth").exists()


def test_rejected_edge_proposal_can_retry_distinct_component_with_cap_one(monkeypatch):
    import numpy as np
    from PIL import Image
    from otuformer.downstream.segment import discovery
    from otuformer.vision.geometry import build_eval_view, patch_support, pixel_support
    from tests.downstream.segment.support.segment_discovery import _grid
    _, trace = build_eval_view(Image.new("RGB", (224, 132)), name="whole-specimen-pad", size=224)
    _, valid = pixel_support(trace)
    coverage, _ = patch_support(trace, pixel_sampling_valid=valid, grid_hw=(14, 14), patch_hw=(16, 16))
    descriptors = np.zeros((3, 14, 14))
    descriptors[0] = 1
    descriptors[:, 2, 0] = [0, 1, 0]
    descriptors[:, 4, 0] = [0, 0, 1]
    # Control only the solver partition: both disconnected nodes are foreground.
    def partition(affinity):
        vector = -np.ones(len(affinity))
        vector[0] = vector[28] = 1
        return vector
    monkeypatch.setattr(discovery, "_normalized_cut", partition)
    result = discovery.discover(_grid(descriptors, size=224, source_size=(224, 132),
                                     coverage=coverage), policy=discovery.DiscoveryPolicy(), max_candidates=1)
    assert result.diagnostics["rejections"][0]["code"] == "empty_after_projection"
    assert result.diagnostics["attempts"] == 2
    assert len(result.objects) == 1
    assert result.objects[0].object_id == "candidate-0001"


@pytest.mark.parametrize("command,values", [
    ("downstream segment discover", {"checkpoint": "ssl.pth", "input_images_dir": "images", "out_dir": "out"}),
    ("downstream segment semantic train", {"spatial_input": "cache", "train_data": "train.csv", "val_data": "val.csv", "coco_instances": "truth.json", "out_dir": "out"}),
    ("downstream segment semantic predict", {"spatial_input": "cache", "head": "head.pth", "out_dir": "out", "refine_boundaries": "none"}),
    ("downstream segment semantic evaluate", {"predictions": "predictions", "truth_data": "truth.csv", "coco_instances": "truth.json", "out_dir": "out"}),
])
def test_workflow_builds_segment_argv(command, values):
    from otuformer.cli_schema import build_argv
    argv = build_argv(command, values, executable=["otuformer"])
    assert argv[:len(command.split()) + 1] == ["otuformer", *command.split()]
    assert "--out-dir" in argv


def test_discovery_count_uses_retained_candidates_even_when_they_touch(tmp_path):
    import csv
    import numpy as np
    from otuformer.downstream.segment.artifacts import PredictionWriter
    from otuformer.downstream.segment.records import ImagePrediction
    from tests.downstream.segment.support.segment_evaluation import _fixture, _mask_object
    from dataclasses import replace
    truth = _fixture(tmp_path)
    left = np.zeros((8, 8), bool)
    left[:, :4] = True
    right = ~left
    objects = (_mask_object(left), replace(_mask_object(right), object_id="candidate-0002"))
    writer = PredictionWriter(tmp_path / "predictions", task="discovery", schema=truth.schema,
                              provenance={}, requested_keys=["a.png"])
    writer.add(ImagePrediction("a.png", np.ones((8, 8), np.int32), np.ones((8, 8), bool), objects))
    writer.finalize(status="complete")
    # Use the runtime path, including structural option validation.
    selection = tmp_path / "truth.csv"
    rows = list(csv.DictReader(selection.open()))
    rows[0]["placed_count"] = "2"
    with selection.open("w") as handle:
        csv_writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    outcome = runtime.run_discover({"predictions": tmp_path / "predictions", "truth_data": selection,
                                   "coco_instances": tmp_path / "coco.json", "categories": ("Head",),
                                   "counts_reference": "placed_count", "out_dir": tmp_path / "evaluation", "cpus": 1})
    assert outcome.exit_code == 0
    metrics = {row["metric"]: row["value"] for row in csv.DictReader((tmp_path / "evaluation/metrics.csv").open())}
    assert float(metrics["count_mae"]) == 0
    per_image = next(csv.DictReader((tmp_path / "evaluation/per_image.csv").open()))
    assert per_image["candidate_count"] == "2"
    assert per_image["region_count"] == "1"


def test_void_drift_after_selection_cannot_change_effective_truth(tmp_path):
    from PIL import Image
    from otuformer.data.provenance import SnapshotDriftError
    from otuformer.downstream.segment.targets import build_truth
    from tests.downstream.segment.support.segment_evaluation import _fixture
    truth = _fixture(tmp_path, void=True)
    Image.new("L", (8, 8), 255).save(truth.rows[0].void_snapshot.path)
    with pytest.raises(SnapshotDriftError):
        build_truth(truth.rows[0], truth.schema)


def test_void_validation_decodes_the_snapshotted_bytes(tmp_path, monkeypatch):
    from PIL import Image
    from otuformer.downstream.segment import inputs
    from otuformer.data.provenance import snapshot_bytes
    from tests.downstream.segment.support.fixtures import write_void
    path = write_void(tmp_path / "void.png", 8, 8, (0, 0, 2, 2))
    def replace_after_snapshot(path):
        data, snapshot = snapshot_bytes(path)
        Image.new("L", (8, 8), 255).save(path)
        return data, snapshot
    monkeypatch.setattr(inputs, "snapshot_bytes", replace_after_snapshot)
    values, snapshot = inputs._void_mask(tmp_path / "truth.csv", {"void_mask": "void.png"}, 8, 8)
    assert (values == 255).sum() == 4


def test_evaluation_publishes_per_image_boundary_and_empty_evidence(tmp_path):
    import csv
    import numpy as np
    from tests.downstream.segment.support.segment_evaluation import _fixture, _product
    from otuformer.downstream.segment.evaluation import evaluate_product
    truth = _fixture(tmp_path)
    labels = np.zeros((8, 8), np.int32)
    labels[:, :4] = 1
    product = _product(tmp_path, labels)
    evaluate_product(product, truth, out_dir=tmp_path / "evaluation")
    row = next(csv.DictReader((tmp_path / "evaluation/per_image.csv").open()))
    assert row["boundary_truth"] == "8"
    assert row["boundary_predicted"] == "8"
    assert row["boundary_truth_hits"] == "8"
    assert row["boundary_predicted_hits"] == "8"
    assert row["confirmed_empty"] == "False"
    assert row["prediction_empty"] == "False"


def test_sliding_records_realized_rectangles_stride_and_padding(tmp_path):
    from tests.downstream.segment.support.segment_prediction import _row, _WindowSource, _head
    from otuformer.downstream.segment.prediction import predict_semantic
    result = predict_semantic(_head(), _WindowSource(), _row(tmp_path, size=(8, 3)), refine="none",
                              inference_mode="sliding", tile_size=4, tile_overlap=0)
    assert result.diagnostics["stride"] == 4
    windows = result.diagnostics["window_geometry"]
    assert [w["source_rect"] for w in windows] == [[0, 0, 4, 3], [4, 0, 8, 3]]
    assert all(w["trace"]["operations"] for w in windows)


@pytest.mark.parametrize("compressed", [False, True])
def test_bbox_auto_uses_rle_support(compressed):
    import numpy as np
    from pycocotools import mask as mu
    from otuformer.data.coco import normalize_instance_bboxes
    mask = np.zeros((20, 20), np.uint8)
    mask[4:12, 4:12] = 1
    if compressed:
        packed = mu.encode(np.asfortranarray(mask))
        segmentation = {"size": [20, 20], "counts": packed["counts"].decode()}
    else:
        segmentation = {"size": [20, 20], "counts": [84, 8, 12, 8, 12, 8, 12, 8, 12, 8, 12, 8, 12, 8, 12, 8, 168]}
    payload = {"images": [{"id": 1, "width": 20, "height": 20}],
               "annotations": [{"id": 1, "image_id": 1, "bbox": [4, 4, 8, 8], "segmentation": segmentation}]}
    normalized, provenance = normalize_instance_bboxes(payload, requested="auto")
    assert provenance["resolved"] == "xywh"
    assert normalized["annotations"][0]["bbox"] == [4, 4, 8, 8]


def test_extension_interruption_replays_every_update_and_final_state(tmp_path, monkeypatch):
    import torch
    from pathlib import Path
    from otuformer.downstream.segment.head import fit_head
    from otuformer.downstream.segment.inputs import load_supervision
    from tests.downstream.segment.support.segment_head import _FakeSource, _training_fixture
    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    settings = {"learning_rate": .02, "weight_decay": .01, "max_epochs": 2, "seed": 11,
                "batch_size": 1, "save_every_epochs": 1, "lr_schedule": "warmup-cosine", "warmup_epochs": 1.}
    initial = fit_head(_FakeSource(), train, val, out_dir=tmp_path / "initial", settings=settings)
    trajectory = []
    original_step = torch.optim.AdamW.step
    def recording_step(self, *args, **kwargs):
        trajectory.append(self.param_groups[0]["lr"])
        return original_step(self, *args, **kwargs)
    monkeypatch.setattr(torch.optim.AdamW, "step", recording_step)
    extended = {**settings, "max_epochs": 6}
    straight = fit_head(_FakeSource(), train, val, out_dir=tmp_path / "straight", settings=extended,
                        resume=Path(initial["latest"]))
    expected_lrs = list(trajectory)
    expected = torch.load(straight["latest"], weights_only=True)
    # Interrupt the same extension after publishing its halfway epoch snapshot.
    from otuformer.downstream.segment import head as head_module
    original_save = head_module.save_training_snapshot
    def interrupt_after_periodic(path, state, **kwargs):
        original_save(path, state, **kwargs)
        if Path(path).name == "head_epoch_0004.pth":
            raise KeyboardInterrupt("controlled epoch-boundary interruption")
    interrupted = tmp_path / "interrupted"
    with monkeypatch.context() as patch:
        patch.setattr(head_module, "save_training_snapshot", interrupt_after_periodic)
        with pytest.raises(KeyboardInterrupt):
            fit_head(_FakeSource(), train, val, out_dir=interrupted, settings=extended,
                     resume=Path(initial["latest"]))
    checkpoint = interrupted / "head_epoch_0004.pth"
    def assert_equal(left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        elif isinstance(left, dict):
            assert left.keys() == right.keys()
            for key in left:
                if key == "elapsed_seconds":
                    continue
                assert_equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            assert len(left) == len(right)
            for a, b in zip(left, right):
                assert_equal(a, b)
        else:
            assert left == right
    for destination, resume in ((interrupted, interrupted / "head_latest.pth"),
                                (tmp_path / "branched", checkpoint)):
        trajectory.clear()
        result = fit_head(_FakeSource(), train, val, out_dir=destination, settings=extended, resume=resume)
        assert trajectory == expected_lrs[4:]
        actual = torch.load(result["latest"], weights_only=True)
        for key in ("head", "optimizer", "lr_ledger", "global_update", "history", "best", "numpy_rng", "torch_rng"):
            assert_equal(expected[key], actual[key])


@pytest.mark.parametrize("interactive", [False, True])
def test_segment_commands_show_progress_only_on_terminal_and_keep_logs_clean(tmp_path, monkeypatch, capsys, interactive):
    import sys
    from tests.downstream.segment.support.segment_runtime import _train_request
    monkeypatch.setattr(sys.stderr, "isatty", lambda: interactive)
    cache, coco, train, val = _cache_and_truth(tmp_path)
    capsys.readouterr()
    runtime.run_discover({"spatial_input": cache, "out_dir": tmp_path / "discovery", "cpus": 1})
    trained = runtime.run_train(_train_request(tmp_path, cache, coco, train, val))
    runtime.run_predict({"spatial_input": cache, "head": trained.record["head"],
                         "out_dir": tmp_path / "prediction", "cpus": 1, "refine_boundaries": "none"})
    runtime.run_evaluate({"predictions": tmp_path / "prediction", "truth_data": val,
                          "coco_instances": coco, "out_dir": tmp_path / "evaluation", "cpus": 1})
    console = capsys.readouterr().err
    for label in ("Discover", "Segment train", "Segment validation", "Segment predict", "Segment evaluate"):
        assert (label in console) == interactive
    for log in tmp_path.rglob("downstream-segment-*.log"):
        content = log.read_bytes()
        assert b"\x1b" not in content and b"\r" not in content
        assert b"it/s" not in content


def test_classify_cached_training_and_retrieval_show_progress(tmp_path, monkeypatch, capsys):
    import sys
    from tests.downstream.support.helpers import separable, SETTINGS
    from tests.downstream.support.helpers import selection_with, table
    from otuformer.downstream.classify.head import fit_linear_head
    from otuformer.downstream.classify.neighbors import rank_gallery
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    x, labels = separable(rows_per_class=2)
    fit = fit_linear_head(x, labels, x, labels, {**SETTINGS, "max_epochs": 1})
    gallery = selection_with(tmp_path / "g.csv", [["g1", "alpha"]], "gallery")
    query = selection_with(tmp_path / "q.csv", [["q1"]], "query")
    ranked = rank_gallery(table([[1., 0.]], ["g1"], tmp_path / "g"), gallery,
                          table([[1., 0.]], ["q1"], tmp_path / "q"), query)
    output = capsys.readouterr().err
    assert "Classify train" in output and "Retrieve" in output
    assert len(fit.history) == 1
    assert ranked.queries[0].neighbors[0].sample_id == "g1"


def test_classify_calibration_shows_progress(monkeypatch, capsys):
    import sys
    from otuformer.downstream.classify.rejection import calibrate_threshold
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    result = calibrate_threshold([.5, .7, .9], method="max-softmax", target_rate=.1)
    assert "Calibrate" in capsys.readouterr().err
    assert result is not None


def test_segment_completion_reports_actual_artifacts_to_console_and_log(tmp_path, capsys):
    import json
    cache, coco, train, val = _cache_and_truth(tmp_path)
    trained = _train_once(tmp_path, cache, coco, train, val)
    fit_console = capsys.readouterr().out
    assert "[Saved]" in fit_console and "head.pth" in fit_console and "logs" in fit_console
    assert "best_epoch" in fit_console and "best_value" in fit_console
    outcome = runtime.run_discover({"spatial_input": cache, "truth_data": train,
                                   "coco_instances": coco, "categories": ("Head",),
                                   "out_dir": tmp_path / "joint", "cpus": 1})
    console = capsys.readouterr().out
    for artifact in ("prediction_manifest.json", "per_image.csv", "objects.csv", "metrics.csv", "summary.json"):
        assert artifact in console
    assert "[Saved]" in console
    assert "[Info]" in console
    assert "candidate" in console.lower()
    assert "foreground_miou" in console
    log = (tmp_path / "joint" / "logs" / "downstream-segment-discover.log").read_text()
    assert "otuformer " in log and "(commit " in log
    assert "[Info] Segment discover: started" in log
    assert "[Saved]" in log and "[Info]" in log
    assert "predictions/prediction_manifest.json" in log
    assert "evaluation/metrics.csv" in log
    assert "predictions/exports/overlay" not in log
    assert "[Info] Segment discover: complete" in log
    assert outcome.exit_code == 0
    runtime.run_predict({"spatial_input": cache, "head": trained.record["head"],
                         "out_dir": tmp_path / "semantic", "cpus": 1, "refine_boundaries": "none"})
    assert "prediction_manifest.json" in capsys.readouterr().out
    runtime.run_evaluate({"predictions": tmp_path / "semantic", "truth_data": val,
                          "coco_instances": coco, "out_dir": tmp_path / "evaluation", "cpus": 1})
    evaluation_console = capsys.readouterr().out
    assert "foreground_miou" in evaluation_console and "metrics.csv" in evaluation_console


def test_training_does_not_retain_dataset_sized_original_truth(tmp_path, monkeypatch):
    import weakref
    from otuformer.downstream.segment import targets
    from otuformer.downstream.segment.head import fit_head
    from otuformer.downstream.segment.inputs import load_supervision
    from tests.downstream.segment.support.segment_head import _FakeSource, _training_fixture
    root, coco, training, validation = _training_fixture(tmp_path, train_images=tuple(f"t{i}.png" for i in range(6)),
                                                       val_images=tuple(f"v{i}.png" for i in range(6)))
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    original = targets.build_truth
    references = []
    peak = 0
    def tracked(*args):
        nonlocal peak
        truth = original(*args)
        references.append(weakref.ref(truth))
        peak = max(peak, sum(ref() is not None for ref in references))
        return truth
    monkeypatch.setattr(targets, "build_truth", tracked)
    fit_head(_FakeSource(), train, val, out_dir=tmp_path / "fit",
             settings={"learning_rate": .01, "max_epochs": 1, "batch_size": 1})
    assert peak <= 3  # current row, previous row during replacement, caller's last row


def test_sliding_budget_is_checked_before_output_cleanup(tmp_path):
    from tests.downstream.segment.support.fixtures import write_image
    cache, coco, train, val = _cache_and_truth(tmp_path)
    trained = _train_once(tmp_path, cache, coco, train, val)
    # A large source image still uses the same fitted 32-pixel encoder contract.
    write_image(tmp_path / "images/a.png", size=(4000, 4000))
    out = tmp_path / "existing-result"
    out.mkdir()
    sentinel = out / "keep"
    sentinel.write_bytes(b"old output")
    with pytest.raises(ValueError, match="4096|4,096"):
        runtime.run_predict({"checkpoint": tmp_path / "model.pt", "head": trained.record["head"],
                             "input_images_dir": tmp_path / "images", "inference_mode": "sliding",
                             "tile_size": 64, "tile_overlap": .99,
                             "out_dir": out, "overwrite": True, "cpus": 1})
    assert sentinel.read_bytes() == b"old output"
