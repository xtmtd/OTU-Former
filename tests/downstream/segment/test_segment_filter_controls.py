"""Discovery filters are source-space controls, never confidence thresholds."""

import numpy as np
import pytest

from otuformer.downstream.segment import discovery
from otuformer.downstream.segment.runtime import validate_request
from tests.downstream.segment.support.segment_discovery import _clusters, _grid


@pytest.mark.parametrize("option,value", [("graph_threshold", -0.1), ("graph_threshold", 1.0),
    ("graph_threshold", float("nan")), ("graph_threshold", float("inf")),
    ("min_candidate_area_fraction", -0.1), ("min_candidate_area_fraction", 1.1),
    ("min_candidate_area_fraction", float("nan"))])
def test_invalid_filter_fails_before_source_or_output(option, value, tmp_path):
    out = tmp_path / "old"
    out.mkdir()
    keep = out / "keep.txt"
    keep.write_text("old")
    with pytest.raises(ValueError, match=option):
        validate_request("discover", {"checkpoint": "missing.pth", "input_images_dir": "missing", "out_dir": out, option: value})
    assert keep.read_text() == "old"


@pytest.mark.parametrize("option", ["graph_threshold", "min_candidate_area_fraction"])
def test_offline_evaluation_rejects_explicit_discovery_controls(option):
    with pytest.raises(ValueError, match="inactive|offline"):
        validate_request("discover", {"predictions": "p", "truth_data": "t", "coco_instances": "c", "out_dir": "o", option: 0.2},
                         explicit_options=frozenset({option}))


def test_area_filter_uses_full_source_pixels_and_includes_equality():
    cells = [(0, 0), (1, 0), (0, 1)]
    descriptors = _clusters([cells, [(r, c) for r in range(4) for c in range(4) if (r, c) not in cells]])
    grid = _grid(descriptors)
    base = discovery.discover(grid, policy=discovery.DiscoveryPolicy(), max_candidates=1)
    fraction = base.objects[0].area / base.labels.size
    accepted = discovery.discover(grid, policy=discovery.DiscoveryPolicy(min_candidate_area_fraction=fraction), max_candidates=1)
    rejected = discovery.discover(grid, policy=discovery.DiscoveryPolicy(min_candidate_area_fraction=fraction + 1e-4), max_candidates=1)
    assert len(accepted.objects) == 1
    assert not rejected.objects
    rejection = rejected.diagnostics["rejections"][0]
    assert rejection["code"] == "candidate_too_small"
    assert rejection["area_fraction"] == fraction


def test_small_rejection_retries_without_suppression_or_consuming_cap(monkeypatch):
    descriptors = np.zeros((2, 4, 4))
    descriptors[0] = 1
    descriptors[:, 0, 1:3] = np.array([0, 1])[:, None]
    def partition(affinity):
        vector = -np.ones(len(affinity))
        vector[0:3] = 1
        return vector
    monkeypatch.setattr(discovery, "_normalized_cut", partition)
    result = discovery.discover(_grid(descriptors), policy=discovery.DiscoveryPolicy(min_candidate_area_fraction=0.1), max_candidates=1)
    assert result.diagnostics["rejections"][0]["code"] == "candidate_too_small"
    assert result.diagnostics["attempts"] == 2
    assert len(result.objects) == 1
    assert result.objects[0].object_id == "candidate-0001"
    assert result.diagnostics["stop_reason"] == "max_candidates_reached"


def test_filter_values_reach_runtime_and_saved_policy(tmp_path):
    import json
    from tests.downstream.segment.support.segment_cli import _cache_and_truth, _invoke
    cache, *_ = _cache_and_truth(tmp_path)
    out = tmp_path / "filtered"
    result = _invoke(["downstream", "segment", "discover", "--spatial-input", str(cache),
        "--out-dir", str(out), "--cpus", "1", "--graph-threshold", "0.35", "--min-candidate-area-fraction", "0.99"])
    assert result.exit_code == 0, result.output
    files = list((out / "regions").rglob("*.json"))
    assert files
    policy = json.loads(files[0].read_text())["diagnostics"]["policy"]
    assert policy["graph_threshold"] == 0.35
    assert policy["min_candidate_area_fraction"] == 0.99


# -- semantic prediction region filters -------------------------------------

def test_filter_regions_clears_rejected_pixels_and_renumbers():
    from otuformer.downstream.segment.regions import extract_regions, filter_regions

    labels = np.zeros((4, 4), dtype=np.int32)
    labels[0, 0:2] = 1   # large, high score
    labels[2, 0] = 1     # single pixel, low score
    labels[3, 3] = 1     # single pixel, high score
    probabilities = np.zeros((2, 4, 4))
    probabilities[0] = 1.0
    probabilities[1] = 0.2
    probabilities[1, 0, 0:2] = 0.9
    probabilities[1, 3, 3] = 0.95
    objects = extract_regions(labels, np.ones((4, 4), bool), probabilities=probabilities)
    assert [obj.object_id for obj in objects] == ["class1-0001", "class1-0002", "class1-0003"]

    kept_labels, kept, rejected = filter_regions(
        labels, objects, canvas_pixels=16, min_score=0.5
    )
    assert rejected == 1
    assert [obj.object_id for obj in kept] == ["class1-0001", "class1-0002"]
    assert kept_labels[2, 0] == 0 and kept_labels[0, 0] == 1 and kept_labels[3, 3] == 1

    # The area floor is measured against every source pixel, and equality is kept.
    floor = 2 / 16
    _, sized, rejected = filter_regions(
        labels, objects, canvas_pixels=16, min_area_fraction=floor
    )
    assert rejected == 2 and [obj.object_id for obj in sized] == ["class1-0001"]
    _, none, rejected = filter_regions(labels, objects, canvas_pixels=16, min_area_fraction=0.5)
    assert rejected == 3 and not none


@pytest.mark.parametrize("option,value", [("min_region_score", -0.1), ("min_region_score", 1.1),
    ("min_region_score", float("nan")), ("min_region_area_fraction", -0.1),
    ("min_region_area_fraction", 1.1), ("min_region_area_fraction", float("inf"))])
def test_predict_filter_ranges_fail_before_output(option, value, tmp_path):
    out = tmp_path / "old"
    out.mkdir()
    keep = out / "keep.txt"
    keep.write_text("old")
    with pytest.raises(ValueError, match=option):
        validate_request("predict", {"spatial_input": "cache", "head": "head.pth",
                                     "out_dir": out, "input_images_dir": "images",
                                     option: value})
    assert keep.read_text() == "old"


def test_predict_rejects_an_explicit_extract_size():
    with pytest.raises(ValueError, match="extract-size"):
        validate_request("predict", {"spatial_input": "cache", "head": "head.pth",
                                     "out_dir": "out", "input_images_dir": "images",
                                     "extract_size": "224"},
                         explicit_options=frozenset({"extract_size"}))


def test_predict_score_filter_clears_pixels_and_records_the_floor(tmp_path):
    import json
    from pathlib import Path

    from PIL import Image

    from otuformer.downstream.segment import runtime
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from tests.downstream.segment.support.segment_runtime import _train_once

    cache, coco, train, val = _cache_and_truth(tmp_path)
    trained = _train_once(tmp_path, cache, coco, train, val)
    head = trained.record["head"]

    def predict(name, **extra):
        out = tmp_path / name
        runtime.run_predict({"spatial_input": cache, "head": head, "out_dir": out,
                             "input_images_dir": tmp_path / "images", "cpus": 1, **extra})
        return out

    def objects(out):
        import csv
        with (out / "objects.csv").open() as handle:
            return list(csv.DictReader(handle))

    def foreground(out):
        return sum(int((np.asarray(Image.open(path)) > 0).sum())
                   for path in sorted((out / "labels").glob("*.png")))

    baseline = predict("baseline")
    rows = objects(baseline)
    # Head fitting shuffles with the ambient RNG, so the fixture may fit a
    # background-only head; the filter contract is checked either way.
    assert foreground(baseline) == sum(int(row["area"]) for row in rows)

    # No mean class probability reaches 1.0, so this floor rejects every region.
    filtered = predict("filtered", min_region_score=1.0)
    assert objects(filtered) == []
    assert foreground(filtered) == 0
    manifest = json.loads((filtered / "prediction_manifest.json").read_text())
    assert manifest["provenance"]["region_filter"] == {
        "min_region_score": 1.0, "min_region_area_fraction": 0.0
    }
    reported = sum(json.loads(path.read_text())["diagnostics"]["region_filter"]["rejected_regions"]
                   for path in (filtered / "regions").rglob("*.json"))
    assert reported == len(rows)
    assert Path(filtered / "labels").is_dir()
