"""Task 9 batch failure/retry and publication integrity tests."""

from __future__ import annotations

import pytest
from PIL import Image

from otuformer.downstream.detect.artifacts import DetectionProductWriter
from otuformer.downstream.detect.records import CategoryMap
from otuformer.downstream.detect.recovery import open_detection_predictions

from tests.downstream.detect.test_artifacts import prediction, row


def writer(root, rows, resume=False):
    return DetectionProductWriter(
        root,
        binding={"requested_keys": [r.image_key for r in rows]},
        rows=rows,
        categories=CategoryMap(("Head",), (7,)),
        request={"min_score": 0.001, "max_detections": 100},
        model_sha256="d" * 64,
        resume=resume,
    )


def test_failure_retry_and_ordered_partial_manifest(tmp_path):
    rows = (row("a"), row("b"))
    product = tmp_path / "out"
    w = writer(product, rows)
    w.write_numeric(prediction("a"))
    partial = w.finalize("partial", {"b": "transient"})
    assert partial["status"] == "partial"
    loaded = open_detection_predictions(product)
    assert list(loaded["predictions"]) == ["a"]
    assert [value["status"] for value in loaded["images"].values()] == ["success", "failed"]
    w2 = writer(product, rows, resume=True)
    w2.write_numeric(prediction("b"))
    complete = w2.finalize("complete", [])
    assert complete["counts"]["success"] == 2
    loaded2 = open_detection_predictions(product)
    assert list(loaded2["predictions"]) == ["a", "b"]
    assert [row["image_id"] for row in loaded2["coco_results"]] == [1, 2]


def test_orphan_overlay_does_not_validate_numeric_reuse(tmp_path):
    rows = (row("a"),)
    product = tmp_path / "out"
    w = writer(product, rows)
    hit = prediction("a")
    w.write_numeric(hit)
    # Orphan overlay file without committed unit is ignored and not reused.
    (product / "overlay").mkdir(parents=True)
    (product / "overlay" / "orphan.png").write_bytes(b"not-a-png")
    w.finalize("complete", [])
    w2 = writer(product, rows, resume=True)
    rel = w2.write_overlay(hit, Image.new("RGB", (20, 10)))
    assert rel != "overlay/orphan.png"
    loaded = open_detection_predictions(product)
    assert loaded["predictions"]["a"].scores.shape[0] == 1
