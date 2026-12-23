"""Task 9 product writer/reader and overlay tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from otuformer.downstream.detect.artifacts import DetectionProductWriter
from otuformer.downstream.detect.records import CategoryMap, DetectionPrediction, DetectionRow
from otuformer.downstream.detect.recovery import open_detection_predictions


def row(key="a", width=20, height=10):
    return DetectionRow(
        image_key=key, image_ref=key + ".jpg", path=None, width=width, height=height,
        image_sha256="b" * 64, image_snapshot=None, coco_image_id=7,
        annotations=(), identity={},
    )


def prediction(key="a", boxes=None, scores=None, classes=None, order=None, clipped=None):
    if boxes is None:
        boxes = np.array([[2.0, 2.0, 4.0, 3.0]], dtype=np.float32)
    if scores is None:
        scores = np.array([0.5], dtype=np.float32)
    if classes is None:
        classes = np.array([0], dtype=np.int64)
    if order is None:
        order = ((0, 0, 0),)
    if clipped is None:
        clipped = np.array([False], dtype=bool)
    return DetectionPrediction(
        image_key=key,
        boxes_xywh=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        scores=np.asarray(scores, dtype=np.float32),
        class_indices=np.asarray(classes, dtype=np.int64),
        order=tuple(order),
        clipped=np.asarray(clipped, dtype=bool),
    )


def writer(root, rows, *, resume=False):
    categories = CategoryMap(("Head", "Pronotum"), (7, 9))
    return DetectionProductWriter(
        root,
        binding={"requested_keys": [r.image_key for r in rows]},
        rows=rows,
        categories=categories,
        request={"min_score": 0.001, "max_detections": 100},
        model_sha256="c" * 64,
        resume=resume,
    )


def test_zero_box_success_and_overlay_repair(tmp_path):
    rows = (row("empty"), row("hit"))
    product = tmp_path / "out"
    w = writer(product, rows)
    empty = prediction("empty", boxes=[], scores=[], classes=[], order=[], clipped=[])
    hit = prediction("hit")
    w.write_numeric(empty)
    w.write_numeric(hit)
    manifest = w.finalize("complete", [])
    assert manifest["counts"] == {"requested": 2, "success": 2, "empty": 1, "failed": 0}
    # New writer resumes healthy numeric units without inference or rewrite.
    calls = []
    class FakeJournal:
        pass
    w2 = writer(product, rows, resume=True)
    numeric_path = product / "predictions" / w._numeric["hit"][1].split("/")[-1]
    before = numeric_path.stat().st_mtime_ns
    w2.write_numeric(hit)
    assert numeric_path.stat().st_mtime_ns == before
    # Overlay-only repair uses healthy numeric evidence without encoder.
    image = Image.new("RGB", (20, 10), (1, 2, 3))
    rel = w2.write_overlay(hit, image)
    assert rel.startswith("overlay/")
    # Damage one numeric unit; fresh writer rebuilds only that unit.
    damaged = product / "predictions" / w._numeric["empty"][1].split("/")[-1]
    damaged.write_text("{broken")
    w3 = writer(product, rows, resume=True)
    w3.write_numeric(empty)
    assert damaged.read_text() != "{broken"
    loaded = open_detection_predictions(product)
    assert set(loaded["predictions"]) == {"empty", "hit"}
    assert loaded["predictions"]["empty"].scores.shape[0] == 0
    assert loaded["images"]["empty"]["status"] == "success"
    assert loaded["images"]["empty"]["detection_count"] == 0


def test_overlay_uses_singular_journal_root_and_numeric_reuse(tmp_path, monkeypatch):
    rows = (row("a"),)
    product = tmp_path / "out"
    w = writer(product, rows)
    hit = prediction("a")
    w.write_numeric(hit)
    calls = []
    original = w.journal.commit_unit
    def spy(stage, key, value, *, files):
        calls.append((stage, [Path(f).relative_to(product).as_posix() for f in files]))
        return original(stage, key, value, files=files)
    monkeypatch.setattr(w.journal, "commit_unit", spy)
    w.write_overlay(hit, Image.new("RGB", (20, 10)))
    assert calls and calls[-1][0] == "overlay"
    assert all(path.startswith("overlay/") for path in calls[-1][1])
    assert not any(path.startswith("overlays/") for path in calls[-1][1])
    # Overlay repair after reopen reuses numeric unit and commits only overlay.
    w2 = writer(product, rows, resume=True)
    calls2 = []
    original2 = w2.journal.commit_unit
    monkeypatch.setattr(w2.journal, "commit_unit", lambda stage, key, value, *, files: (calls2.append((stage, value)), original2(stage, key, value, files=files)))
    w2.write_overlay(hit, Image.new("RGB", (20, 10)))
    assert len(calls2) == 1 and calls2[0][0] == "overlay"
    assert calls2[0][1]["numeric_generation"]


def test_writer_reader_manifest_csv_coco_and_failures(tmp_path):
    rows = (row("a"), row("b"))
    product = tmp_path / "out"
    w = writer(product, rows)
    hit = prediction("a")
    w.write_numeric(hit)
    manifest = w.finalize("partial", {"b": "failed"})
    assert manifest["counts"] == {"requested": 2, "success": 1, "empty": 0, "failed": 1}
    assert (product / "images.csv").read_text().splitlines()[0] == (
        "image_key,image,coco_image_id,source_coco_image_id,width,height,status,detection_count"
    )
    assert (product / "detections.csv").read_text().splitlines()[0] == (
        "image_key,detection_id,category_id,category,score,bbox_x,bbox_y,bbox_width,bbox_height,clipped"
    )
    loaded = open_detection_predictions(product)
    assert loaded["predictions"]["a"].order == ((0, 0, 0),)
    assert loaded["images"]["b"]["status"] == "failed"
    assert loaded["coco_results"][0]["image_id"] == 1
    # Damaged numeric file is detected by strict reader.
    damaged = product / "predictions" / w._numeric["a"][1].split("/")[-1]
    damaged.write_text("{}")
    with pytest.raises(ValueError):
        open_detection_predictions(product)


def test_writer_and_reader_reject_contradictory_status_and_failure_inventory(tmp_path):
    import json
    rows = (row("a"),)
    product = tmp_path / "contradict"
    w = writer(product, rows)
    hit = prediction("a")
    w.write_numeric(hit)
    with pytest.raises(ValueError, match="contradictory product status"):
        w.finalize("complete", {"a": "failed"})
    assert not (product / "prediction_manifest.json").exists()
    with pytest.raises(ValueError, match="contradictory product status"):
        w.finalize("failed", {})
    with pytest.raises(ValueError, match="duplicate failure"):
        w.finalize("failed", [{"image_key": "a"}, {"image_key": "a"}])
    with pytest.raises(ValueError, match="foreign"):
        w.finalize("failed", {"other": "x"})
    rows2 = (row("a"), row("b"))
    product2 = tmp_path / "missing"
    w2 = writer(product2, rows2)
    w2.write_numeric(prediction("a"))
    with pytest.raises(ValueError, match="failure inventory"):
        w2.finalize("partial", {})
    assert not (product2 / "prediction_manifest.json").exists()

    # Tampered manifest relationships are rejected by the strict reader.
    good = tmp_path / "good"
    w3 = writer(good, rows)
    w3.write_numeric(hit)
    w3.finalize("complete", [])
    manifest_path = good / "prediction_manifest.json"
    base = json.loads(manifest_path.read_text())
    def check_bad(**changes):
        tampered = {**base, **changes}
        manifest_path.write_text(json.dumps(tampered))
        with pytest.raises(ValueError):
            open_detection_predictions(good)
    check_bad(status="failed")
    check_bad(counts={**base["counts"], "failed": 1, "success": 0}, status="failed")
    check_bad(counts={**base["counts"], "empty": 1})
    check_bad(failures=[{"image_key": "foreign", "error": "x"}], status="partial",
              counts={**base["counts"], "failed": 1, "success": 0})
    check_bad(failures=[{"image_key": "a", "error": "x"}, {"image_key": "a", "error": "y"}],
              status="failed", counts={**base["counts"], "failed": 1, "success": 0})
    check_bad(failures=[{"image_key": "a", "error": "x"}], status="failed",
              counts={**base["counts"], "failed": 1, "success": 0})
    manifest_path.write_text(json.dumps(base))
    assert open_detection_predictions(good)["manifest"]["status"] == "complete"


def test_numeric_unit_geometry_order_bounds_and_reader_tamper(tmp_path):
    import hashlib
    import json
    rows = (row("a"),)
    product = tmp_path / "geom"
    w = DetectionProductWriter(
        product,
        binding={"requested_keys": ["a"]},
        rows=rows,
        categories=CategoryMap(("Head",), (7,)),
        request={"min_score": 0.0, "scale_count": 1, "query_capacity": 2},
        model_sha256="e" * 64,
    )
    good = prediction("a")
    w.write_numeric(good)
    w.finalize("complete", [])
    # Writer rejects invalid boxes/order before committing a unit.
    bad_boxes = prediction("a", boxes=[[19.0, 0.0, 10.0, 5.0]])
    with pytest.raises(ValueError, match="outside"):
        w.write_numeric(bad_boxes)
    bad_order = prediction("a", order=((0, 0, 1),))
    with pytest.raises(ValueError, match="order class"):
        w.write_numeric(bad_order)
    bad_scale = prediction("a", order=((1, 0, 0),))
    with pytest.raises(ValueError, match="scale index"):
        w.write_numeric(bad_scale)
    bad_query = prediction("a", order=((0, 2, 0),))
    with pytest.raises(ValueError, match="query index"):
        w.write_numeric(bad_query)

    numeric = next((product / "predictions").glob("*.json"))
    manifest = json.loads((product / "prediction_manifest.json").read_text())
    entry = next(item for item in manifest["files"] if item["path"] == numeric.relative_to(product).as_posix())
    base_payload = json.loads(numeric.read_text())
    def rewrite(payload):
        data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        numeric.write_bytes(data)
        entry["bytes"] = len(data)
        entry["sha256"] = hashlib.sha256(data).hexdigest()
        (product / "prediction_manifest.json").write_text(json.dumps(manifest))
        (product / ".batch-resume" / "final.json").unlink(missing_ok=True)
        # Reader checks manifest file list only, not journal final receipt.
    for mutate in (
        lambda p: p["detections"][0].__setitem__("bbox_xywh", [99.0, 0.0, 10.0, 10.0]),
        lambda p: p["detections"][0].__setitem__("bbox_xywh", [-1.0, 0.0, 2.0, 2.0]),
        lambda p: p["detections"][0].__setitem__("order", [0, 0, 1]),
        lambda p: p["detections"][0].__setitem__("order", [1, 0, 0]),
        lambda p: p["detections"][0].__setitem__("order", [0, 2, 0]),
    ):
        payload = json.loads(json.dumps(base_payload))
        mutate(payload)
        rewrite(payload)
        with pytest.raises(ValueError):
            open_detection_predictions(product)
    rewrite(base_payload)
    assert open_detection_predictions(product)["predictions"]["a"].order == ((0, 0, 0),)


def test_full_coco_and_inspection_exports_use_source_names(tmp_path):
    rows = (row("a"), row("nested/a"))
    product = tmp_path / "out"
    categories = CategoryMap(("Head", "Pronotum"), (7, 9))
    w = DetectionProductWriter(
        product,
        binding={"requested_keys": [r.image_key for r in rows]},
        rows=rows,
        categories=categories,
        request={"min_score": 0.001, "max_detections": 100},
        model_sha256="c" * 64,
        overlay_settings={
            "save_overlay": "color-fill",
            "save_masked_image": "black",
            "save_object_crops": "separate",
        },
    )
    hit = prediction("a")
    empty = prediction("nested/a", boxes=[], scores=[], classes=[], order=[], clipped=[])
    w.write_numeric(hit)
    w.write_numeric(empty)
    image = Image.new("RGB", (20, 10), (10, 20, 30))
    paths = w.write_exports(hit, image)
    assert set(paths) == {
        "overlay/a.png", "masked/a.png", "crops/0001-a/0001-Head.png",
    }
    assert (product / "overlay" / "a.png").is_file()
    assert (product / "masked" / "a.png").is_file()
    assert (product / "crops" / "0001-a" / "0001-Head.png").is_file()
    manifest = w.finalize("complete", [])
    listed = {entry["path"] for entry in manifest["files"]}
    assert "coco_instances.json" in listed
    assert {"overlay/a.png", "masked/a.png", "crops/0001-a/0001-Head.png"} <= listed
    document = json.loads((product / "coco_instances.json").read_text())
    assert document["images"] == [
        {"id": 1, "file_name": "a.jpg", "width": 20, "height": 10},
        {"id": 2, "file_name": "nested/a.jpg", "width": 20, "height": 10},
    ]
    assert document["categories"] == [
        {"id": 7, "name": "Head"}, {"id": 9, "name": "Pronotum"},
    ]
    assert len(document["annotations"]) == 1
    assert document["annotations"][0]["image_id"] == 1
    assert document["annotations"][0]["category_id"] == 7
    assert document["annotations"][0]["detection_id"] == 1
    loaded = open_detection_predictions(product)
    assert set(loaded["predictions"]) == {"a", "nested/a"}
    document["annotations"][0]["score"] = 0.1
    (product / "coco_instances.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="manifest file checksum"):
        open_detection_predictions(product)


def test_export_name_collisions_and_unsafe_paths_rejected_before_mutation(tmp_path):
    categories = CategoryMap(("Head",), (7,))
    for keys in (("a.png", "a.jpg"), ("A.png", "a.png"), ("../a.png",)):
        product = tmp_path / ("bad-" + str(abs(hash(keys))))
        with pytest.raises(ValueError):
            DetectionProductWriter(
                product,
                binding={"requested_keys": list(keys)},
                rows=tuple(row(key) for key in keys),
                categories=categories,
                request={"min_score": 0.001, "max_detections": 100},
                model_sha256="c" * 64,
                overlay_settings={"save_overlay": "color"},
            )
        assert not product.exists()


def test_partial_export_failure_cleans_owned_files_and_retry_has_manifest(tmp_path, monkeypatch):
    from otuformer.downstream.detect import artifacts

    rows = (row("a"),)
    product = tmp_path / "out"
    settings = {
        "save_overlay": "color",
        "save_masked_image": "black",
        "save_object_crops": "separate",
    }
    categories = CategoryMap(("Head", "Pronotum"), (7, 9))
    w = DetectionProductWriter(
        product, binding={"requested_keys": ["a"]}, rows=rows,
        categories=categories, request={"min_score": 0.001, "max_detections": 100},
        model_sha256="c" * 64, overlay_settings=settings,
    )
    hit = prediction("a")
    w.write_numeric(hit)
    image = Image.new("RGB", (20, 10), (10, 20, 30))
    original = artifacts.render_crops

    def fail_crops(*args, **kwargs):
        raise RuntimeError("injected crop failure")

    monkeypatch.setattr(artifacts, "render_crops", fail_crops)
    with pytest.raises(RuntimeError, match="injected crop failure"):
        w.write_exports(hit, image)
    assert not (product / "overlay" / "a.png").exists()
    assert not (product / "masked" / "a.png").exists()
    assert "a" not in w._exports
    # A failed row must not leave stale exports or numeric evidence in a failed product.
    w.discard_numeric("a")
    failed = w.finalize("failed", {"a": "injected crop failure"})
    assert not any(entry["path"].startswith(("overlay/", "masked/", "crops/")) for entry in failed["files"])
    loaded = open_detection_predictions(product)
    assert loaded["manifest"]["status"] == "failed"
    # Retrying the row in the same writer recovers cleanly and publishes exports.
    monkeypatch.setattr(artifacts, "render_crops", original)
    w.write_numeric(hit)
    paths = w.write_exports(hit, image)
    assert set(paths) == {
        "overlay/a.png", "masked/a.png", "crops/0001-a/0001-Head.png",
    }
    complete = w.finalize("complete", [])
    listed = {entry["path"] for entry in complete["files"]}
    assert {"overlay/a.png", "masked/a.png", "crops/0001-a/0001-Head.png"} <= listed


def test_adversarial_separate_crop_names_use_unique_namespace(tmp_path):
    categories = CategoryMap(("x-0001-y", "y"), (1, 2))
    rows = (
        DetectionRow(
            image_key="a.jpg", image_ref="a.jpg", path=None, width=20, height=10,
            image_sha256="1" * 64, image_snapshot=None, coco_image_id=1,
            annotations=(), identity={},
        ),
        DetectionRow(
            image_key="a-0001-x.jpg", image_ref="a-0001-x.jpg", path=None,
            width=20, height=10, image_sha256="2" * 64, image_snapshot=None,
            coco_image_id=2, annotations=(), identity={},
        ),
    )
    product = tmp_path / "out"
    w = DetectionProductWriter(
        product, binding={"requested_keys": [r.image_key for r in rows]},
        rows=rows, categories=categories,
        request={"min_score": 0.001, "max_detections": 100},
        model_sha256="c" * 64,
        overlay_settings={"save_object_crops": "separate"},
    )
    first = prediction("a.jpg", classes=[0], order=((0, 0, 0),))
    second = prediction("a-0001-x.jpg", classes=[1], order=((0, 0, 1),))
    image = Image.new("RGB", (20, 10), (10, 20, 30))
    w.write_numeric(first)
    w.write_numeric(second)
    first_paths = w.write_exports(first, image)
    second_paths = w.write_exports(second, image)
    assert first_paths == ["crops/0001-a/0001-x-0001-y.png"]
    assert second_paths == ["crops/0002-a-0001-x/0001-y.png"]
    assert len(set(first_paths) & set(second_paths)) == 0
    manifest = w.finalize("complete", [])
    listed = {entry["path"] for entry in manifest["files"]}
    assert set(first_paths + second_paths) <= listed
    loaded = open_detection_predictions(product)
    assert set(loaded["predictions"]) == {"a.jpg", "a-0001-x.jpg"}


def test_resumed_writer_restores_export_ownership_and_cleans_on_failure(tmp_path, monkeypatch):
    from otuformer.downstream.detect import artifacts

    rows = (row("a"),)
    product = tmp_path / "out"
    settings = {
        "save_overlay": "color",
        "save_masked_image": "black",
        "save_object_crops": "separate",
    }
    categories = CategoryMap(("Head", "Pronotum"), (7, 9))
    kwargs = dict(
        binding={"requested_keys": ["a"]}, rows=rows, categories=categories,
        request={"min_score": 0.001, "max_detections": 100},
        model_sha256="c" * 64, overlay_settings=settings,
    )
    hit = prediction("a")
    image = Image.new("RGB", (20, 10), (10, 20, 30))
    w = DetectionProductWriter(product, **kwargs)
    w.write_numeric(hit)
    w.write_exports(hit, image)
    w.finalize("complete", [])
    expected = (
        "overlay/a.png", "masked/a.png", "crops/0001-a/0001-Head.png",
    )
    assert all((product / rel).is_file() for rel in expected)
    # Damage export payloads while authenticated journal metadata stays valid.
    (product / "masked" / "a.png").unlink()
    (product / "crops" / "0001-a" / "0001-Head.png").write_bytes(b"damaged")
    resumed = DetectionProductWriter(product, resume=True, **kwargs)
    assert set(resumed._exports["a"]) == set(expected)
    original = artifacts.render_masked

    def fail_masked(*args, **kwargs):
        raise RuntimeError("injected resumed mask failure")

    monkeypatch.setattr(artifacts, "render_masked", fail_masked)
    with pytest.raises(RuntimeError, match="injected resumed mask failure"):
        resumed.write_exports(hit, image)
    # Overlay was re-rendered before the mask failure; restored crops were stale.
    assert all(not (product / rel).exists() for rel in expected)
    assert "a" not in resumed._exports
    resumed.discard_numeric("a")
    failed = resumed.finalize("failed", {"a": "injected resumed mask failure"})
    assert not any(
        entry["path"].startswith(("overlay/", "masked/", "crops/"))
        for entry in failed["files"]
    )
    loaded_failed = open_detection_predictions(product)
    assert loaded_failed["manifest"]["status"] == "failed"
    # Retry publishes clean exports and a consistent manifest.
    monkeypatch.setattr(artifacts, "render_masked", original)
    resumed.write_numeric(hit)
    paths = resumed.write_exports(hit, image)
    assert set(paths) == set(expected)
    complete = resumed.finalize("complete", [])
    listed = {entry["path"] for entry in complete["files"]}
    assert set(expected) <= listed
    assert all((product / rel).is_file() for rel in expected)
    assert open_detection_predictions(product)["manifest"]["status"] == "complete"


def _rehash_manifest(product):
    manifest_path = product / "prediction_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest["files"]:
        path = product / entry["path"]
        data = path.read_bytes()
        entry["bytes"] = len(data)
        entry["sha256"] = hashlib.sha256(data).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2))


def test_full_coco_rehashed_semantic_tampering_is_rejected(tmp_path):
    import copy

    rows = (row("a"),)
    product = tmp_path / "out"
    w = writer(product, rows)
    w.write_numeric(prediction("a"))
    w.finalize("complete", [])
    doc_path = product / "coco_instances.json"
    manifest_path = product / "prediction_manifest.json"
    original_doc_bytes = doc_path.read_bytes()
    original_doc = json.loads(original_doc_bytes)
    original_manifest = manifest_path.read_text()
    mutations = [
        lambda doc: doc["annotations"][0].__setitem__("area", -999),
        lambda doc: doc["annotations"][0].__setitem__("area", 999),
        lambda doc: doc["annotations"][0].__setitem__("detection_id", 999),
        lambda doc: doc["annotations"][0].__setitem__("detection_id", True),
        lambda doc: doc["annotations"][0].__setitem__("detection_id", "1"),
        lambda doc: doc["annotations"][0].pop("detection_id"),
        lambda doc: doc["annotations"][0].pop("area"),
        lambda doc: doc["annotations"][0].__setitem__("extra", 1),
        lambda doc: doc["annotations"][0].__setitem__("iscrowd", True),
        lambda doc: doc["annotations"][0].__setitem__("id", True),
        lambda doc: doc["annotations"][0].__setitem__("category_id", True),
        lambda doc: doc["annotations"][0].__setitem__("bbox", [2.0, 2.0, 4.0]),
        lambda doc: doc["annotations"][0].__setitem__("score", 0.1),
        lambda doc: doc["images"][0].__setitem__("id", True),
        lambda doc: doc["categories"][0].__setitem__("id", True),
    ]
    for mutate in mutations:
        document = copy.deepcopy(original_doc)
        mutate(document)
        doc_path.write_text(json.dumps(document))
        _rehash_manifest(product)
        with pytest.raises(ValueError, match="coco_instances"):
            open_detection_predictions(product)
        doc_path.write_bytes(original_doc_bytes)
        manifest_path.write_text(original_manifest)
    assert open_detection_predictions(product)["manifest"]["status"] == "complete"
