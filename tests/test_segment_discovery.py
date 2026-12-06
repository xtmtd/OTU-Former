"""Bounded MaskCut-style discovery: projection, dedup, caps and stop reasons."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

import otuformer.downstream.segment.discovery as discovery_module
from otuformer.downstream.segment.discovery import (
    DiscoveryPolicy,
    _iou,
    discover,
    project_proposal,
)
from otuformer.downstream.segment.records import SegmentGrid
from otuformer.vision.geometry import build_eval_view

POLICY = DiscoveryPolicy()


def _grid(
    descriptors: np.ndarray,
    *,
    size: int = 64,
    coverage: np.ndarray | None = None,
    source_size: tuple[int, int] | None = None,
    patch: int = 16,
) -> SegmentGrid:
    source = source_size or (size, size)
    image = Image.new("RGB", source)
    _, trace = build_eval_view(image, name="whole-specimen-pad", size=size)
    grid_h, grid_w = descriptors.shape[-2:]
    return SegmentGrid(
        image_key="a.png",
        descriptors=torch.as_tensor(descriptors, dtype=torch.float64),
        trace=trace,
        coverage=torch.ones(grid_h, grid_w, dtype=torch.float64)
        if coverage is None
        else torch.as_tensor(coverage, dtype=torch.float64),
        conservative_valid=torch.ones(size, size, dtype=torch.bool),
        identity={"patch_hw": [patch, patch]},
    )


def _clusters(assignments: list[list[tuple[int, int]]], shape=(4, 4)) -> np.ndarray:
    channels = len(assignments)
    descriptors = np.zeros((channels, *shape), dtype=np.float64)
    for cluster, cells in enumerate(assignments):
        for row, column in cells:
            descriptors[cluster, row, column] = 1.0
    return descriptors


def test_two_separated_clusters_yield_one_candidate_with_a_cap_of_one():
    descriptors = _clusters(
        [[(0, 0), (1, 0), (0, 1)], [(r, c) for r in range(4) for c in range(4) if (r, c) not in {(0, 0), (1, 0), (0, 1)}]]
    )
    prediction = discover(_grid(descriptors), policy=POLICY, max_candidates=1)
    assert prediction.diagnostics["candidate_count"] == 1
    assert prediction.diagnostics["stop_reason"] == "max_candidates_reached"
    assert len(prediction.objects) == 1
    obj = prediction.objects[0]
    assert obj.object_id == "candidate-0001"
    assert obj.area == int(prediction.labels.sum())
    x, y, width, height = obj.bbox_xywh
    assert x == 0 and y == 0
    assert width <= 32 and height <= 32
    assert obj.score == 1.0
    assert obj.score_basis == "discovery-rank"


def test_degenerate_constant_lattice_is_a_valid_zero_with_diagnostics():
    descriptors = np.zeros((2, 4, 4), dtype=np.float64)
    descriptors[:, 0, 0] = 1.0  # same empty-cluster everywhere else
    result = discover(_grid(descriptors), policy=POLICY)
    assert result.objects == ()
    assert int(result.labels.sum()) == 0
    assert result.support.any()  # a valid zero prediction, not a failure
    assert result.diagnostics["stop_reason"] == "no_supported_foreground"
    assert result.diagnostics["rejections"][0]["code"] == "degenerate_graph"


def test_background_with_only_above_threshold_affinities_is_not_split():
    # Smooth descriptor variation is not evidence of another object once all
    # remaining patches belong to one threshold-connected complete graph.
    descriptors = np.ones((3, 4, 4), dtype=np.float64)
    descriptors[1] = np.linspace(0.7, 1.3, 16).reshape(4, 4)
    descriptors[2] = np.linspace(1.2, 0.8, 16).reshape(4, 4)
    result = discover(_grid(descriptors), policy=POLICY)
    assert result.objects == ()
    assert result.diagnostics["rejections"][0]["code"] == "unpartitioned_graph"


def test_object_then_smooth_background_stops_without_a_forced_second_object():
    descriptors = np.zeros((3, 4, 4), dtype=np.float64)
    descriptors[0] = 1.0
    descriptors[1] = np.linspace(0.1, 0.5, 16).reshape(4, 4)
    descriptors[:, :2, :2] = np.array([0.0, 0.0, 1.0])[:, None, None]
    result = discover(_grid(descriptors), policy=POLICY)
    assert len(result.objects) == 1, result.diagnostics
    assert result.diagnostics["rejections"][-1]["code"] == "unpartitioned_graph"


def test_cap_one_never_forces_a_positive():
    descriptors = np.zeros((2, 4, 4), dtype=np.float64)
    result = discover(_grid(descriptors), policy=POLICY, max_candidates=1)
    assert result.objects == ()
    assert result.diagnostics["attempts"] == 0


def test_discovery_is_deterministic_for_the_same_grid():
    descriptors = _clusters(
        [[(0, 0), (1, 0), (0, 1)], [(r, c) for r in range(4) for c in range(4) if (r, c) not in {(0, 0), (1, 0), (0, 1)}]]
    )
    grid = _grid(descriptors)
    first = discover(grid, policy=POLICY, max_candidates=1)
    second = discover(grid, policy=POLICY, max_candidates=1)
    assert np.array_equal(first.labels, second.labels)
    assert first.objects == second.objects
    assert first.diagnostics["rejections"] == second.diagnostics["rejections"]


def test_six_object_fixture_is_not_capped_at_three():
    cells: list[list[tuple[int, int]]] = []
    for block_row in range(3):
        for block_col in range(2):
            cells.append(
                [
                    (2 * block_row + dr, 3 * block_col + dc)
                    for dr in range(2)
                    for dc in range(3)
                ]
            )
    descriptors = _clusters(cells, shape=(6, 6))
    result = discover(_grid(descriptors, size=96), policy=POLICY)
    assert len(result.objects) >= 4, result.diagnostics
    assert len(result.objects) != 3


def test_partial_edge_row_projects_empty_and_a_content_patch_is_accepted():
    # 224x132 content inside a 224x224 view: the top content row is a 0.125
    # coverage patch row, so a proposal confined to it cannot reach 0.5.
    image = Image.new("RGB", (224, 132))
    _, trace = build_eval_view(image, name="whole-specimen-pad", size=224)
    from otuformer.vision.geometry import patch_support, pixel_support

    _coverage, valid = pixel_support(trace)
    patch_coverage, _patch_valid = patch_support(
        trace, pixel_sampling_valid=valid, grid_hw=(14, 14), patch_hw=(16, 16)
    )
    membership = np.zeros((14, 14), dtype=np.float64)
    membership[2, 0] = 1.0
    mask = project_proposal(torch.from_numpy(membership), _grid(
        np.zeros((1, 14, 14)), size=224, coverage=patch_coverage,
        source_size=(224, 132),
    ))
    assert not mask.any()

    membership[2, 0] = 0.0
    membership[3, 0] = 1.0
    mask = project_proposal(torch.from_numpy(membership), _grid(
        np.zeros((1, 14, 14)), size=224, coverage=patch_coverage,
        source_size=(224, 132),
    ))
    assert mask.sum() > 0


def test_duplicate_iou_boundary_is_inclusive_at_ninety_percent():
    support = np.ones((10, 10), dtype=bool)
    retained = np.zeros((10, 10), dtype=bool)
    retained[:9, :10] = True  # 90 pixels
    proposal = np.zeros((10, 10), dtype=bool)
    proposal[:10, :10] = True  # 100 pixels containing the retained mask
    assert _iou(retained, proposal, support) == pytest.approx(0.90)
    assert (_iou(retained, proposal, support) >= POLICY.duplicate_iou) is True

    smaller = proposal.copy()
    smaller[0, 0] = False  # 89/100 overlap
    assert _iou(retained, smaller, support) == pytest.approx(89 / 100)
    assert (_iou(retained, smaller, support) >= POLICY.duplicate_iou) is False


def test_solver_failure_is_distinct_from_a_valid_zero(monkeypatch):
    descriptors = _clusters(
        [[(0, 0), (1, 0), (0, 1)], [(r, c) for r in range(4) for c in range(4) if (r, c) not in {(0, 0), (1, 0), (0, 1)}]]
    )

    def _fail(_affinity):
        raise ValueError("injected solver failure")

    monkeypatch.setattr(discovery_module, "_normalized_cut", _fail)
    result = discover(_grid(descriptors), policy=POLICY)
    assert result.objects == ()
    assert result.diagnostics["stop_reason"] == "solver_failure"
    assert result.diagnostics["rejections"][0]["code"] == "solver_failure"


def test_graph_budget_refuses_before_allocation():
    policy = DiscoveryPolicy(budget_bytes=16 * 16 * 48 - 1)
    descriptors = _clusters(
        [[(0, 0)], [(r, c) for r in range(4) for c in range(4) if (r, c) != (0, 0)]]
    )
    with pytest.raises(ValueError, match="graph refused"):
        discover(_grid(descriptors), policy=policy)


def test_unseen_nodes_stop_the_run_with_no_new_support():
    descriptors = _clusters(
        [[(0, 0), (1, 0), (0, 1)], [(r, c) for r in range(4) for c in range(4) if (r, c) not in {(0, 0), (1, 0), (0, 1)}]]
    )
    result = discover(_grid(descriptors), policy=POLICY)
    assert result.diagnostics["stop_reason"] in {
        "no_supported_foreground",
        "no_new_support",
    }
    # Every accepted candidate adds source foreground.
    assert int(result.labels.sum()) == int(result.support[result.labels.astype(bool)].sum())
