"""Task 9 product writer/reader and overlay tests."""

from __future__ import annotations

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
