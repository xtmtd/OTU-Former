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


def _auto_request(tmp_path, **overrides):
    from test_segment_features import _checkpoint, _state
    from test_segment_head import _training_fixture

    images, coco, train, val = _training_fixture(tmp_path / "data")
    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(2)})
    request = _train_request(tmp_path, None, coco, train, val,
                             checkpoint=checkpoint, input_images_dir=images,
                             categories=(), save_every_epochs=10, max_epochs=2)
    request.update(overrides)
    return request


def test_automatic_checkpoint_training_persists_cache_and_execution(tmp_path):
    request = _auto_request(tmp_path)
    result = run_train(request)
    assert result.exit_code == 0
    out = request["out_dir"]
    assert (out / "feature_cache/run_provenance.json").is_file()
    snapshot = torch.load(out / "head_latest.pth", weights_only=False)
    assert snapshot["execution"]["mode"] == "auto-spatial-cache"
    assert snapshot["identity"]["feature"]["mode"] == "checkpoint"
    assert snapshot["global_update"] == 4


def test_automatic_cache_failure_retries_original_command(tmp_path, monkeypatch):
    from otuformer.downstream.segment import features

    request = _auto_request(tmp_path)
    original = features.SegmentFeatureSource.iter_grids
    def interrupted(source, *args, **kwargs):
        if source.online:
            raise KeyboardInterrupt("extraction interrupted")
        yield from original(source, *args, **kwargs)
    monkeypatch.setattr(features.SegmentFeatureSource, "iter_grids", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_train(request)
    assert not (request["out_dir"] / "head_latest.pth").exists()
    monkeypatch.setattr(features.SegmentFeatureSource, "iter_grids", original)
    assert run_train(request).exit_code == 0


def test_auto_resume_shortened_horizon_does_not_regenerate_cache(tmp_path):
    import shutil
    request = _auto_request(tmp_path)
    assert run_train(request).exit_code == 0
    out = request["out_dir"]
    shutil.rmtree(out / "feature_cache")
    before = {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="shorten"):
        run_train({**request, "resume": out / "head_latest.pth", "max_epochs": 1})
    assert before == {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert not (out.parent / f".{out.name}.segment-train-pending").exists()


def _assert_training_states_equal(left, right):
    def same(a, b):
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b)
        elif isinstance(a, dict):
            assert a.keys() == b.keys()
            for key in a:
                same(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                same(x, y)
        else:
            assert a == b
    for key in ("head", "optimizer", "history", "lr_ledger", "global_update", "best"):
        same(left[key], right[key])


def test_auto_resume_and_branch_replay_match_uninterrupted(tmp_path):
    request = _auto_request(tmp_path, max_epochs=3, save_every_epochs=1)
    assert run_train(request).exit_code == 0
    out = request["out_dir"]
    expected = torch.load(out / "head_latest.pth", weights_only=False)
    parent = out / "head_epoch_0001.pth"
    branch = tmp_path / "branch"
    assert run_train({**request, "out_dir": branch, "resume": parent}).exit_code == 0
    _assert_training_states_equal(expected, torch.load(branch / "head_latest.pth", weights_only=False))
    assert run_train({**request, "resume": out / "head_latest.pth"}).exit_code == 0
    _assert_training_states_equal(expected, torch.load(out / "head_latest.pth", weights_only=False))


def test_auto_second_epoch_pair_interrupt_replays_without_numbered_snapshot(tmp_path, monkeypatch):
    from otuformer.downstream.segment import snapshots
    request = _auto_request(tmp_path, max_epochs=3, save_every_epochs=10)
    original = snapshots.write_run_marker
    def interrupted(out, payload):
        if payload["latest_epoch"] == 2:
            raise KeyboardInterrupt("second pair interrupted")
        return original(out, payload)
    monkeypatch.setattr(snapshots, "write_run_marker", interrupted)
    outcome = run_train(request)
    assert outcome.exit_code == 130
    out = request["out_dir"]
    assert not list(out.glob("head_epoch_*.pth"))
    assert snapshots.read_training_pair(out)["epoch"] == 1
    def interrupt_restore(out, payload):
        if payload["latest_epoch"] == 1:
            raise KeyboardInterrupt("restoration interrupted")
        return original(out, payload)
    monkeypatch.setattr(snapshots, "write_run_marker", interrupt_restore)
    assert run_train({**request, "resume": out / "head_latest.pth"}).exit_code == 130
    assert snapshots.read_training_pair(out)["epoch"] == 1
    monkeypatch.setattr(snapshots, "write_run_marker", original)
    assert run_train({**request, "resume": out / "head_latest.pth"}).exit_code == 0
    recovered = torch.load(out / "head_latest.pth", weights_only=False)
    reference = tmp_path / "reference"
    assert run_train({**request, "out_dir": reference}).exit_code == 0
    _assert_training_states_equal(recovered, torch.load(reference / "head_latest.pth", weights_only=False))


def test_branch_first_pair_retry_uses_pinned_parent_and_refuses_replacement(tmp_path, monkeypatch):
    from otuformer.downstream.segment import snapshots
    request = _auto_request(tmp_path, max_epochs=3, save_every_epochs=1)
    assert run_train(request).exit_code == 0
    parent = request["out_dir"] / "head_epoch_0001.pth"
    parent_bytes = parent.read_bytes()
    branch_request = {**request, "out_dir": tmp_path / "branch", "resume": parent}
    original = snapshots.write_run_marker
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("first local marker")
    monkeypatch.setattr(snapshots, "write_run_marker", interrupted)
    assert run_train(branch_request).exit_code == 130
    branch = branch_request["out_dir"]
    before = {str(p.relative_to(branch)): p.read_bytes() for p in branch.rglob("*") if p.is_file()}
    parent.write_bytes((request["out_dir"] / "head_epoch_0002.pth").read_bytes())
    with pytest.raises(ValueError, match="parent|staging"):
        run_train(branch_request)
    assert before == {str(p.relative_to(branch)): p.read_bytes() for p in branch.rglob("*") if p.is_file()}
    parent.write_bytes(parent_bytes)
    monkeypatch.setattr(snapshots, "write_run_marker", original)
    assert run_train(branch_request).exit_code == 0
    _assert_training_states_equal(torch.load(request["out_dir"] / "head_latest.pth", weights_only=False),
                                 torch.load(branch / "head_latest.pth", weights_only=False))


def test_auto_no_update_resume_retires_pending_and_preserves_execution(tmp_path):
    request = _auto_request(tmp_path)
    assert run_train(request).exit_code == 0
    out = request["out_dir"]
    assert run_train({**request, "resume": out / "head_latest.pth"}).exit_code == 0
    pending = out.parent / f".{out.name}.segment-train-pending"
    assert not pending.exists()
    snapshot = torch.load(out / "head_latest.pth", weights_only=False)
    assert snapshot["execution"]["version"] == 1


def test_auto_rejected_overwrite_keeps_old_output_and_user_staging_files(tmp_path, monkeypatch):
    from otuformer.downstream.segment import features
    request = _auto_request(tmp_path)
    out = request["out_dir"]
    out.mkdir()
    (out / "old-head").write_bytes(b"old head")
    original = features.SegmentFeatureSource.iter_grids
    def interrupted(source, *args, **kwargs):
        if source.online:
            raise KeyboardInterrupt("extraction")
        yield from original(source, *args, **kwargs)
    monkeypatch.setattr(features.SegmentFeatureSource, "iter_grids", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_train({**request, "overwrite": True})
    pending = out.parent / f".{out.name}.segment-train-pending"
    (pending / "feature_cache/features/user-notes.txt").write_text("keep")
    monkeypatch.setattr(features.SegmentFeatureSource, "iter_grids", original)
    before = {str(p): p.read_bytes() for root in [out, pending] for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="unowned"):
        run_train({**request, "overwrite": True})
    assert before == {str(p): p.read_bytes() for root in [out, pending] for p in root.rglob("*") if p.is_file()}


def test_auto_pair_committed_before_pending_cleanup_requires_resume(tmp_path, monkeypatch):
    import shutil
    request = _auto_request(tmp_path)
    original = shutil.rmtree
    def interrupted(path, *args, **kwargs):
        if str(path).endswith("segment-train-pending"):
            raise KeyboardInterrupt("after first committed pair")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(shutil, "rmtree", interrupted)
    assert run_train(request).exit_code == 130
    out = request["out_dir"]
    before = {str(p): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    monkeypatch.setattr(shutil, "rmtree", original)
    with pytest.raises(ValueError, match="resume"):
        run_train(request)
    assert before == {str(p): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert run_train({**request, "resume": out / "head_latest.pth"}).exit_code == 0


def test_auto_cache_install_interruption_retries_original_command(tmp_path, monkeypatch):
    from otuformer.downstream.segment import runtime
    request = _auto_request(tmp_path)
    original = runtime._attempt_write
    def interrupted(path, record):
        if record.get("activated"):
            raise KeyboardInterrupt("cache installed before activation record")
        return original(path, record)
    monkeypatch.setattr(runtime, "_attempt_write", interrupted)
    assert run_train(request).exit_code == 130
    monkeypatch.setattr(runtime, "_attempt_write", original)
    assert run_train(request).exit_code == 0


def _paused_training_process(request, phase, ready, release, result):
    from otuformer.downstream.segment import features, head
    module, name = (features, "cache_training_source") if phase == "extract" else (head, "_batch_grids")
    original = getattr(module, name)
    def paused(*args, **kwargs):
        setattr(module, name, original)
        ready.send(True)
        if not release.poll(30):
            raise RuntimeError("test holder was not released")
        release.recv()
        return original(*args, **kwargs)
    setattr(module, name, paused)
    try:
        result.send(run_train(request).exit_code)
    except BaseException as exc:
        result.send(repr(exc))


@pytest.mark.parametrize("phase", ["extract", "activated"])
def test_auto_process_lock_excludes_all_routes_until_holder_exits(tmp_path, phase):
    import multiprocessing
    request = _auto_request(tmp_path)
    context = multiprocessing.get_context("spawn")
    ready, child_ready = context.Pipe(duplex=False)
    child_release, release = context.Pipe(duplex=False)
    result, child_result = context.Pipe(duplex=False)
    holder = context.Process(target=_paused_training_process, args=(request, phase, child_ready, child_release, child_result))
    holder.start()
    try:
        assert ready.poll(30), "holder did not reach its paused phase"
        ready.recv()
        out = request["out_dir"]
        pending = out.parent / f".{out.name}.segment-train-pending"
        before = {str(p): p.read_bytes() for root in (out, pending) for p in root.rglob("*") if p.is_file()}
        contender = request if phase == "extract" else {**request, "checkpoint": None, "spatial_input": out / "feature_cache", "overwrite": True}
        with pytest.raises(ValueError, match="busy"):
            run_train(contender)
        assert before == {str(p): p.read_bytes() for root in (out, pending) for p in root.rglob("*") if p.is_file()}
        if phase == "extract":
            holder.terminate()
            holder.join(10)
            assert run_train(request).exit_code == 0
        else:
            release.send(True)
            holder.join(30)
            assert result.poll(5)
            assert result.recv() == 0
            assert (out / "head_latest.pth").is_file()
    finally:
        if holder.is_alive():
            holder.terminate()
        holder.join(10)
        for connection in (ready, child_ready, child_release, release, result, child_result):
            connection.close()


def test_auto_last_validation_corruption_rejects_read_only(tmp_path):
    request = _auto_request(tmp_path)
    assert run_train(request).exit_code == 0
    out = request["out_dir"]
    payload = out / "feature_cache/features/000004.npz"
    payload.write_bytes(payload.read_bytes()[:-1] + b"x")
    before = {str(p): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        run_train({**request, "resume": out / "head_latest.pth"})
    assert before == {str(p): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert not (out.parent / f".{out.name}.segment-train-pending").exists()


def test_auto_deleted_cache_regenerates_and_inference_uses_checkpoint(tmp_path):
    import shutil
    from otuformer.downstream.segment.head import load_head
    from otuformer.downstream.segment.features import prepare_source
    request = _auto_request(tmp_path)
    assert run_train(request).exit_code == 0
    out = request["out_dir"]
    saved = torch.load(out / "head_latest.pth", weights_only=False)
    shutil.rmtree(out / "feature_cache")
    assert run_train({**request, "resume": out / "head_latest.pth"}).exit_code == 0
    current = torch.load(out / "head_latest.pth", weights_only=False)
    _assert_training_states_equal(saved, current)
    assert current["execution"]["product_id"] == saved["execution"]["product_id"]
    shutil.rmtree(out / "feature_cache")
    with prepare_source(checkpoint=request["checkpoint"], device="cpu") as source:
        model, schema, metadata = load_head(out / "head.pth", expected_feature=source.identity)
        assert metadata["feature"]["mode"] == "checkpoint"
    from otuformer.downstream.segment.runtime import PREDICT_FIELDS
    prediction = {key: value for key, value in request.items() if key in PREDICT_FIELDS}
    outcome = run_predict({**prediction, "out_dir": tmp_path / "predictions", "head": out / "head.pth",
                           "input_data": request["val_data"], "inference_mode": "whole", "connectivity": 8,
                           "save_object_crops": "none", "save_masked_image": "none", "save_overlay": "none"})
    assert outcome.exit_code == 0
    assert (tmp_path / "predictions/prediction_manifest.json").is_file()


@pytest.mark.parametrize("invalid_split", ["train", "val"])
def test_auto_supervision_preflight_preserves_overwritten_result(tmp_path, invalid_split):
    request = _auto_request(tmp_path)
    assert run_train(request).exit_code == 0
    out = request["out_dir"]
    before = {str(p): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    coco = json.loads(request["coco_instances"].read_text())
    invalid_ids = {1, 2} if invalid_split == "train" else {3, 4}
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] not in invalid_ids]
    request["coco_instances"].write_text(json.dumps(coco))
    import csv
    selection = request[f"{invalid_split}_data"]
    with selection.open() as stream:
        rows = list(csv.DictReader(stream))
    with selection.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "annotation_status", "confirmed_empty"])
        writer.writeheader()
        writer.writerows({**row, "confirmed_empty": "true"} for row in rows)
    with pytest.raises(ValueError, match="eligible"):
        run_train({**request, "overwrite": True})
    assert before == {str(p): p.read_bytes() for p in out.rglob("*") if p.is_file()}


def test_auto_matches_direct_online_training(tmp_path):
    from otuformer.downstream.segment.features import prepare_source
    from otuformer.downstream.segment.inputs import load_supervision
    from otuformer.downstream.segment.head import fit_head
    request = _auto_request(tmp_path, max_epochs=3)
    assert run_train(request).exit_code == 0
    with prepare_source(checkpoint=request["checkpoint"], device="cpu") as source:
        selections = [load_supervision(request[key], coco_instances=request["coco_instances"],
                                      image_root=request["input_images_dir"], categories=(), annotations_complete=True)
                      for key in ("train_data", "val_data")]
        settings = {k: request[k] for k in ("max_epochs", "batch_size", "learning_rate", "weight_decay", "seed", "save_every_epochs")}
        fit_head(source, *selections, out_dir=tmp_path / "online", settings=settings)
    _assert_training_states_equal(torch.load(request["out_dir"] / "head_latest.pth", weights_only=False),
                                 torch.load(tmp_path / "online/head_latest.pth", weights_only=False))


@pytest.mark.parametrize("stale_id", [False, True])
def test_auto_sealed_descriptor_mutation_rejects_before_writes(tmp_path, stale_id):
    import hashlib
    from test_spatial_storage import _index_lines, _tamper_array, _rewrite_index
    from otuformer.spatial.storage import SpatialWriter, open_spatial_product
    request = _auto_request(tmp_path)
    assert run_train(request).exit_code == 0
    out = request["out_dir"]
    cache = out / "feature_cache"
    entries = _index_lines(cache)
    entry = entries[-1]
    name = next(k for k in entry["arrays"] if k.startswith("feature"))
    ref = entry["refs"][name]
    with np.load(cache / ref["path"]) as archive:
        values = archive[ref["key"]].copy()
    values.flat[0] += 1
    _tamper_array(cache, entry, name, values)
    _rewrite_index(cache, entries)
    manifest_path = cache / "spatial_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for item in manifest["files"]:
        payload = (cache / item["path"]).read_bytes()
        item.update(sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))
    manifest_path.write_text(json.dumps(manifest))
    (cache / "run_provenance.json").write_text(json.dumps({"status": "completed", "artifacts": [
        {"path": manifest_path.name, "sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()}]}))
    if not stale_id:
        with open_spatial_product(cache) as reader:
            logical_id = SpatialWriter._logical_id(reader.contract, entries, reader.evaluation_plan, None)
        manifest_path = cache / "spatial_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["product_id"] = logical_id
        manifest_path.write_text(json.dumps(manifest))
        (cache / "run_provenance.json").write_text(json.dumps({"status": "completed", "artifacts": [
            {"path": manifest_path.name, "sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()}]}))
    before = {str(p): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="logical product_id"):
        run_train({**request, "resume": out / "head_latest.pth"})
    assert before == {str(p): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert not (out.parent / f".{out.name}.segment-train-pending").exists()


@pytest.mark.parametrize("damage", ["missing-provenance", "unowned-file"])
def test_resume_never_deletes_unproven_cache_directory(tmp_path, monkeypatch, damage):
    from otuformer.downstream.segment import head
    request = _auto_request(tmp_path)
    out = request["out_dir"]
    original_fit = head.fit_head
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("completed staged extraction")
    monkeypatch.setattr(head, "fit_head", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_train(request)
    monkeypatch.setattr(head, "fit_head", original_fit)
    pending = out.parent / f".{out.name}.segment-train-pending"
    cache = pending / "feature_cache"
    (cache / "run_provenance.json").unlink()
    if damage == "unowned-file":
        (cache / "user-note.txt").write_text("preserve")
    before = {str(p): p.read_bytes() for p in pending.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="incomplete or corrupt|unowned"):
        run_train(request)
    assert before == {str(p): p.read_bytes() for p in pending.rglob("*") if p.is_file()}
    assert not out.exists()


def test_auto_cache_relocation_preserves_logical_resume(tmp_path):
    import shutil
    request = _auto_request(tmp_path)
    assert run_train(request).exit_code == 0
    out = request["out_dir"]
    relocated = tmp_path / "relocated"
    shutil.copytree(out, relocated)
    shutil.rmtree(out / "feature_cache")
    assert run_train({**request, "out_dir": relocated, "resume": relocated / "head_latest.pth"}).exit_code == 0


@pytest.mark.parametrize("settings", [{"augmentation": "conservative"}, {"trainable_blocks": 1}])
def test_augmentation_and_tuned_training_remain_online(tmp_path, monkeypatch, settings):
    from otuformer.downstream.segment import features
    def forbidden(*args, **kwargs):
        raise AssertionError("ineligible run tried to extract a cache")
    monkeypatch.setattr(features, "cache_training_source", forbidden)
    request = _auto_request(tmp_path, **settings)
    assert run_train(request).exit_code == 0
    assert not (request["out_dir"] / "feature_cache").exists()
    assert "execution" not in torch.load(request["out_dir"] / "head_latest.pth", weights_only=False)


def test_legacy_checkpoint_snapshot_keeps_online_route(tmp_path, monkeypatch):
    from otuformer.downstream.segment import features, snapshots
    request = _auto_request(tmp_path)
    assert run_train(request).exit_code == 0
    state = torch.load(request["out_dir"] / "head_latest.pth", weights_only=False)
    del state["execution"]
    legacy = tmp_path / "legacy.pth"
    snapshots.save_training_snapshot(legacy, state)
    def forbidden(*args, **kwargs):
        raise AssertionError("legacy resume tried to extract a cache")
    monkeypatch.setattr(features, "cache_training_source", forbidden)
    branch = tmp_path / "legacy-branch"
    assert run_train({**request, "out_dir": branch, "resume": legacy}).exit_code == 0
    assert not (branch / "feature_cache").exists()
    assert "execution" not in torch.load(branch / "head_latest.pth", weights_only=False)


@pytest.mark.parametrize("change", ["execution", "ledger", "checkpoint", "image", "selection", "settings"])
def test_auto_invalid_resume_refuses_before_cache_regeneration(tmp_path, change):
    import shutil
    from otuformer.downstream.segment import snapshots
    from otuformer.data.provenance import sha256_bytes
    request = _auto_request(tmp_path)
    assert run_train(request).exit_code == 0
    out = request["out_dir"]
    latest = out / "head_latest.pth"
    if change in ("execution", "ledger"):
        state = torch.load(latest, weights_only=False)
        if change == "execution":
            state["execution"]["version"] = 99
        else:
            state["lr_ledger"]["next_update"] += 1
        snapshots.save_training_snapshot(latest, state, out_dir=out)
        snapshots.write_run_marker(out, {"run_id": state["run_id"], "latest_epoch": state["epoch"],
                                        "latest_sha256": sha256_bytes(latest.read_bytes())})
    elif change == "checkpoint":
        from test_segment_features import _checkpoint, _state
        _checkpoint(request["checkpoint"], {"teacher": _state(99)})
    elif change == "image":
        from PIL import Image
        Image.new("RGB", (64, 48), color=(1, 2, 3)).save(request["input_images_dir"] / "a.png")
    elif change == "selection":
        lines = request["train_data"].read_text().splitlines()
        request["train_data"].write_text("\n".join([lines[0], *reversed(lines[1:])]) + "\n")
    else:
        request["learning_rate"] *= 2
    shutil.rmtree(out / "feature_cache")
    before = {str(p): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        run_train({**request, "resume": latest})
    assert before == {str(p): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert not (out.parent / f".{out.name}.segment-train-pending").exists()


def test_auto_complete_staging_retry_reuses_without_encoder_and_closes_reader(tmp_path, monkeypatch):
    from otuformer.downstream.segment import features, head
    request = _auto_request(tmp_path)
    original_fit = head.fit_head
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("after completed preflight before activation")
    monkeypatch.setattr(head, "fit_head", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_train(request)
    original_iter = features.SegmentFeatureSource.iter_grids
    readers = []
    original_close = features.SegmentFeatureSource.close
    def no_encoding(source, *args, **kwargs):
        assert not source.online, "complete staging cache was encoded again"
        yield from original_iter(source, *args, **kwargs)
    def close(source):
        if source._reader is not None:
            readers.append(source)
        original_close(source)
    monkeypatch.setattr(head, "fit_head", original_fit)
    monkeypatch.setattr(features.SegmentFeatureSource, "iter_grids", no_encoding)
    monkeypatch.setattr(features.SegmentFeatureSource, "close", close)
    assert run_train(request).exit_code == 0
    assert readers and all(source._reader is None for source in readers)


def test_auto_interrupted_overwrite_ignores_old_committed_pair(tmp_path, monkeypatch):
    from otuformer.downstream.segment import features
    request = _auto_request(tmp_path)
    assert run_train(request).exit_code == 0
    out = request["out_dir"]
    old = torch.load(out / "head_latest.pth", weights_only=False)
    before = {str(p): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    original = features.SegmentFeatureSource.iter_grids
    def interrupted(source, *args, **kwargs):
        if source.online:
            raise KeyboardInterrupt("overwrite extraction")
        yield from original(source, *args, **kwargs)
    monkeypatch.setattr(features.SegmentFeatureSource, "iter_grids", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_train({**request, "overwrite": True})
    assert before == {str(p): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    monkeypatch.setattr(features.SegmentFeatureSource, "iter_grids", original)
    assert run_train({**request, "overwrite": True}).exit_code == 0
    current = torch.load(out / "head_latest.pth", weights_only=False)
    assert current["run_id"] != old["run_id"]
    _assert_training_states_equal(old, current)


def test_auto_extension_preserves_recorded_lr_prefix(tmp_path):
    from otuformer.downstream.segment.snapshots import lr_at
    request = _auto_request(tmp_path)
    assert run_train(request).exit_code == 0
    latest = request["out_dir"] / "head_latest.pth"
    old = torch.load(latest, weights_only=False)
    assert run_train({**request, "resume": latest, "max_epochs": 3}).exit_code == 0
    current = torch.load(latest, weights_only=False)
    assert current["global_update"] == 6
    assert [lr_at(old["lr_ledger"], i) for i in range(4)] == [lr_at(current["lr_ledger"], i) for i in range(4)]


def test_auto_repacked_cache_keeps_verified_logical_identity(tmp_path):
    import shutil
    from otuformer.spatial.storage import SpatialWriter, open_spatial_product
    from otuformer.spatial.records import SpatialSample
    from otuformer.spatial.extractor import publish_spatial_run
    request = _auto_request(tmp_path)
    assert run_train(request).exit_code == 0
    out = request["out_dir"]
    cache = out / "feature_cache"
    repacked = tmp_path / "repacked"
    with open_spatial_product(cache) as reader:
        samples = [SpatialSample(**reader.sample_identity(key)) for key in reader.image_keys]
        writer = SpatialWriter(repacked, contract=reader.contract, layout="sharded", samples=samples)
        for view in reader.iter_views():
            writer.write(view)
        writer.finish()
        assert writer.logical_id() == reader.product_id
    publish_spatial_run(repacked, {"status": "completed"}, include_log=False)
    shutil.rmtree(cache)
    repacked.replace(cache)
    assert run_train({**request, "resume": out / "head_latest.pth"}).exit_code == 0


def test_auto_all_ignore_overwrite_preserves_old_result(tmp_path):
    request = _auto_request(tmp_path)
    assert run_train(request).exit_code == 0
    out = request["out_dir"]
    before = {str(p): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    void = write_void(request["train_data"].parent / "void.png", 64, 48, (0, 0, 64, 48))
    write_csv(request["train_data"], ["image", "annotation_status", "void_mask"],
              [[name, "complete", void.name] for name in ("a.png", "b.png")])
    with pytest.raises(ValueError, match="no training row"):
        run_train({**request, "overwrite": True})
    assert before == {str(p): p.read_bytes() for p in out.rglob("*") if p.is_file()}


def _directory_bytes(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("destination", ["output", "staging", "ancestor"])
def test_branch_refuses_parent_run_overlap_before_any_write(tmp_path, destination):
    request = _auto_request(tmp_path)
    parent = request["out_dir"]
    if destination == "ancestor":
        branch_root = tmp_path / "root"
        parent = branch_root / "fit"
        request["out_dir"] = parent
    assert run_train(request).exit_code == 0
    if destination == "output":
        branch = parent / "feature_cache"
    elif destination == "ancestor":
        branch = parent.parent
    else:
        # The output is a sibling, but its reserved staging root is the parent run.
        branch = tmp_path / "branch"
        relocated = tmp_path / ".branch.segment-train-pending"
        parent.rename(relocated)
        parent = relocated
    before = _directory_bytes(parent)
    before_branch = _directory_bytes(branch) if branch.exists() else None
    with pytest.raises(ValueError, match="parent recovery path"):
        run_train({**request, "resume": parent / "head_latest.pth", "out_dir": branch, "overwrite": True})
    assert _directory_bytes(parent) == before
    if before_branch is not None:
        assert _directory_bytes(branch) == before_branch


@pytest.mark.parametrize("mode", ["augmentation", "tuned", "spatial", "legacy"])
def test_pending_auto_attempt_blocks_mode_switch_without_mutation(tmp_path, monkeypatch, mode):
    from otuformer.downstream.segment import features
    request = _auto_request(tmp_path)
    assert run_train(request).exit_code == 0
    out = request["out_dir"]
    original = features.SegmentFeatureSource.iter_grids
    def interrupted(source, *args, **kwargs):
        if source.online:
            raise KeyboardInterrupt("before extraction")
        yield from original(source, *args, **kwargs)
    monkeypatch.setattr(features.SegmentFeatureSource, "iter_grids", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_train({**request, "overwrite": True})
    monkeypatch.setattr(features.SegmentFeatureSource, "iter_grids", original)
    pending = out.parent / f".{out.name}.segment-train-pending"
    before_out, before_pending = _directory_bytes(out), _directory_bytes(pending)
    change = {"augmentation": "conservative"} if mode == "augmentation" else {"trainable_blocks": 1}
    if mode == "spatial":
        change = {"checkpoint": None, "spatial_input": out / "feature_cache"}
    elif mode == "legacy":
        from otuformer.downstream.segment.snapshots import save_training_snapshot
        state = torch.load(out / "head_latest.pth", weights_only=False)
        del state["execution"]
        legacy = tmp_path / "legacy.pth"
        save_training_snapshot(legacy, state)
        change = {"resume": legacy}
    with pytest.raises(ValueError, match="attempt|staging|pending"):
        run_train({**request, "overwrite": True, **change})
    assert _directory_bytes(out) == before_out
    assert _directory_bytes(pending) == before_pending
    assert run_train({**request, "overwrite": True}).exit_code == 0


@pytest.mark.parametrize("damage", ["digest", "epoch", "run_id", "unreadable", "missing"])
def test_committed_pair_damage_never_becomes_first_publication_retry(tmp_path, monkeypatch, damage):
    import shutil
    request = _auto_request(tmp_path)
    original = shutil.rmtree
    def interrupted(path, *args, **kwargs):
        if str(path).endswith("segment-train-pending"):
            raise KeyboardInterrupt("committed pair before cleanup")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(shutil, "rmtree", interrupted)
    assert run_train(request).exit_code == 130
    monkeypatch.setattr(shutil, "rmtree", original)
    out = request["out_dir"]
    marker_path = out / "run_marker.json"
    marker = json.loads(marker_path.read_text())
    if damage == "digest":
        marker["latest_sha256"] = "0" * 64
    elif damage == "epoch":
        marker["latest_epoch"] += 1
    elif damage == "run_id":
        marker["run_id"] = "another-run"
    if damage == "missing":
        marker_path.unlink()
    else:
        marker_path.write_text("unreadable" if damage == "unreadable" else json.dumps(marker))
    pending = out.parent / f".{out.name}.segment-train-pending"
    before_out, before_pending = _directory_bytes(out), _directory_bytes(pending)
    with pytest.raises(ValueError):
        run_train(request)
    assert _directory_bytes(out) == before_out
    assert _directory_bytes(pending) == before_pending


def test_branch_preserves_parent_sibling_recovery_paths(tmp_path, monkeypatch):
    from otuformer.downstream.segment import features
    request = _auto_request(tmp_path)
    assert run_train(request).exit_code == 0
    out = request["out_dir"]
    pending = out.parent / f".{out.name}.segment-train-pending"
    lock = out.parent / f".{out.name}.segment-train.lock"
    original = features.SegmentFeatureSource.iter_grids
    def interrupted(source, *args, **kwargs):
        if source.online:
            raise KeyboardInterrupt("parent overwrite extraction")
        yield from original(source, *args, **kwargs)
    monkeypatch.setattr(features.SegmentFeatureSource, "iter_grids", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_train({**request, "overwrite": True})
    monkeypatch.setattr(features.SegmentFeatureSource, "iter_grids", original)
    before_out, before_pending, before_lock = _directory_bytes(out), _directory_bytes(pending), lock.read_bytes()
    with pytest.raises(ValueError, match="parent|overlap"):
        run_train({**request, "resume": out / "head_latest.pth", "out_dir": pending, "overwrite": True})
    assert _directory_bytes(out) == before_out
    assert _directory_bytes(pending) == before_pending
    assert lock.read_bytes() == before_lock
    assert not (pending.parent / f".{pending.name}.segment-train.lock").exists()
    assert run_train({**request, "overwrite": True}).exit_code == 0


def test_branch_latest_refuses_uncommitted_parent_epoch(tmp_path, monkeypatch):
    from otuformer.downstream.segment import snapshots
    request = _auto_request(tmp_path, max_epochs=3)
    original = snapshots.write_run_marker
    def interrupted(out, marker):
        if marker["latest_epoch"] == 2:
            raise KeyboardInterrupt("second latest before marker")
        return original(out, marker)
    monkeypatch.setattr(snapshots, "write_run_marker", interrupted)
    assert run_train(request).exit_code == 130
    monkeypatch.setattr(snapshots, "write_run_marker", original)
    out = request["out_dir"]
    assert snapshots.read_training_pair(out)["epoch"] == 1
    assert torch.load(out / "head_latest.pth", weights_only=False)["epoch"] == 2
    before = _directory_bytes(out)
    branch = tmp_path / "branch"
    with pytest.raises(ValueError, match="parent|pair|marker"):
        run_train({**request, "resume": out / "head_latest.pth", "out_dir": branch})
    assert _directory_bytes(out) == before
    assert not branch.exists()
    assert not (branch.parent / f".{branch.name}.segment-train-pending").exists()
    assert run_train({**request, "resume": out / "head_latest.pth"}).exit_code == 0
    assert run_train({**request, "resume": out / "head_latest.pth", "out_dir": branch}).exit_code == 0


def test_unpaired_first_latest_still_allows_original_fresh_retry(tmp_path, monkeypatch):
    from otuformer.downstream.segment import snapshots
    request = _auto_request(tmp_path)
    original = snapshots.write_run_marker
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("before first marker")
    monkeypatch.setattr(snapshots, "write_run_marker", interrupted)
    assert run_train(request).exit_code == 130
    out = request["out_dir"]
    assert (out / "head_latest.pth").is_file()
    assert not (out / "run_marker.json").exists()
    receipt = json.loads((out / ".training-first-pair.json").read_text())
    assert receipt["phase"] == "unpublished"
    monkeypatch.setattr(snapshots, "write_run_marker", original)
    assert run_train(request).exit_code == 0
    reference = tmp_path / "reference"
    assert run_train({**request, "out_dir": reference}).exit_code == 0
    _assert_training_states_equal(torch.load(out / "head_latest.pth", weights_only=False),
                                 torch.load(reference / "head_latest.pth", weights_only=False))


@pytest.mark.parametrize("evidence", ["missing", "publishing", "unknown"])
def test_first_pair_without_proven_unpublished_state_refuses_restart(tmp_path, monkeypatch, evidence):
    from otuformer.downstream.segment import snapshots
    request = _auto_request(tmp_path)
    original = snapshots.write_run_marker
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("before first marker")
    monkeypatch.setattr(snapshots, "write_run_marker", interrupted)
    assert run_train(request).exit_code == 130
    monkeypatch.setattr(snapshots, "write_run_marker", original)
    out = request["out_dir"]
    receipt = out / ".training-first-pair.json"
    if evidence == "missing":
        receipt.unlink()
    else:
        record = json.loads(receipt.read_text())
        record["phase"] = evidence
        receipt.write_text(json.dumps(record))
    pending = out.parent / f".{out.name}.segment-train-pending"
    before_out, before_pending = _directory_bytes(out), _directory_bytes(pending)
    with pytest.raises(ValueError, match="publication|published|marker"):
        run_train(request)
    assert _directory_bytes(out) == before_out
    assert _directory_bytes(pending) == before_pending


def test_invalid_training_request_does_not_create_lock_file(tmp_path):
    out = tmp_path / "fit"
    with pytest.raises(ValueError):
        run_train({"out_dir": out})
    assert not (tmp_path / ".fit.segment-train.lock").exists()


def test_corrupt_completed_cache_does_not_downgrade_retry_phase(tmp_path, monkeypatch):
    from otuformer.downstream.segment import features
    request = _auto_request(tmp_path)
    original = features.cache_training_source

    def interrupt_after_cache(*args, **kwargs):
        result = original(*args, **kwargs)
        raise KeyboardInterrupt("after completed cache publication")

    monkeypatch.setattr(features, "cache_training_source", interrupt_after_cache)
    with pytest.raises(KeyboardInterrupt):
        run_train(request)
    pending = request["out_dir"].parent / f".{request['out_dir'].name}.segment-train-pending"
    cache = pending / "feature_cache"
    attempt_path = pending / "attempt.json"
    assert json.loads(attempt_path.read_text())["cache_state"] == "provenance_written"
    (cache / "run_provenance.json").write_text("invalid provenance")
    before = attempt_path.read_bytes()

    monkeypatch.setattr(features, "cache_training_source", original)
    with pytest.raises(ValueError, match="cannot open the spatial product"):
        run_train(request)

    assert attempt_path.read_bytes() == before


def test_manifest_phase_crash_is_rebuilt_on_retry(tmp_path, monkeypatch):
    from otuformer.downstream.segment import features
    request = _auto_request(tmp_path)
    original = features.cache_training_source
    def interrupted(*args, phase_callback=None, **kwargs):
        def stop_after_manifest(phase):
            if phase == "manifest_written":
                raise KeyboardInterrupt("crash after manifest")
            if phase_callback:
                phase_callback(phase)
        return original(*args, phase_callback=stop_after_manifest, **kwargs)
    monkeypatch.setattr(features, "cache_training_source", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_train(request)
    pending = request["out_dir"].parent / f".{request['out_dir'].name}.segment-train-pending"
    assert (pending / "feature_cache" / "spatial_manifest.json").is_file()
    monkeypatch.setattr(features, "cache_training_source", original)
    result = run_train(request)
    assert result.exit_code == 0


@pytest.mark.skipif(__import__("os").name != "nt", reason="Windows lock semantics")
def _windows_lock_contender(out, start, results):
    import time
    from otuformer.downstream.segment.runtime import training_lock
    start.wait()
    try:
        with training_lock(out):
            results.put("acquired")
            time.sleep(0.4)
    except ValueError:
        results.put("busy")


@pytest.mark.skipif(__import__("os").name != "nt", reason="Windows lock semantics")
def test_windows_simultaneous_lock_contenders_have_one_winner(tmp_path):
    import multiprocessing

    out = tmp_path / "fit"
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Event()
    results = ctx.Queue()
    processes = [ctx.Process(target=_windows_lock_contender, args=(out, start, results)) for _ in range(2)]
    for process in processes:
        process.start()
    start.set()
    outcomes = [results.get(timeout=10) for _ in processes]
    for process in processes:
        process.join(timeout=10)
        assert process.exitcode == 0
    assert sorted(outcomes) == ["acquired", "busy"]
    lock = tmp_path / ".fit.segment-train.lock"
    before = lock.read_bytes()
    with pytest.raises(ValueError, match="invalid"):
        run_train({"out_dir": out})
    assert lock.read_bytes() == before


def test_public_training_lock_refuses_a_competing_spatial_overwrite(tmp_path):
    from otuformer.downstream.segment.runtime import training_lock

    cache, coco, train, val = _cache_and_truth(tmp_path)
    out = tmp_path / "fit"
    out.mkdir()
    (out / "keep").write_bytes(b"old run")
    with training_lock(out):
        with pytest.raises(ValueError, match="busy"):
            run_train(_train_request(tmp_path, cache, coco, train, val, overwrite=True))
        assert (out / "keep").read_bytes() == b"old run"
    with training_lock(out):
        pass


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
    assert objects.splitlines()[0] == (
        "image_key,object_id,class_id,class_name,bbox_x0,bbox_y0,bbox_x1,bbox_y1,"
        "area,score,score_basis,offset_x,offset_y,crop_path"
    )
    per_image = (tmp_path / "predictions" / "per_image.csv").read_text()
    assert per_image.splitlines()[0] == (
        "image_key,status,width,height,mask_path,mask_sha256,support_path,"
        "support_sha256,support_kind,regions_path,regions_sha256,region_count,"
        "megaregion_count,megaregion_distance_px,error"
    )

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
