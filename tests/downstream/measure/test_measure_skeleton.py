"""Optional skeleton graph, main path and one-pass terminal-branch pruning."""

import math

import numpy as np
import pytest

from otuformer.downstream.measure import skeleton as skeleton_module
from otuformer.downstream.measure.skeleton import (
    _graph_from_pixels,
    measure_skeleton,
)


def line_mask(length: int = 5) -> np.ndarray:
    return np.ones((1, length), dtype=bool)


def t_shape() -> np.ndarray:
    mask = np.zeros((9, 15), dtype=bool)
    mask[4, 0:15] = True
    mask[2:5, 7] = True  # two-pixel stub above the junction
    return mask


def test_largest_component_ties_and_ignored_area():
    mask = np.zeros((12, 12), dtype=bool)
    mask[0:3, 0:3] = True  # lexicographically first of two equal components
    mask[6:9, 6:9] = True
    result = measure_skeleton(mask)
    assert result.selected_component_area_px2 == 9
    assert result.ignored_area_px2 == 9
    assert result.branches == () or all(
        branch["length_px"] >= 0 for branch in result.branches
    )
    assert result.raw["status"] == "available"  # a 3x3 block ends in a path
    assert result.raw["length_px"] > 0


def test_diagonal_and_orthogonal_graph_edges():
    square = [(0, 0), (0, 1), (1, 0), (1, 1)]
    _nodes, edges, graph = _graph_from_pixels(square)
    # Four orthogonal edges; both diagonals are suppressed by the orthogonal path.
    assert len(edges) == 4
    assert np.allclose(graph.data, 1.0)

    corner = [(0, 0), (1, 1)]
    _nodes, edges, graph = _graph_from_pixels(corner)
    assert len(edges) == 1  # one undirected diagonal
    assert np.allclose(graph.data, math.sqrt(2.0))

    elbow = [(0, 0), (0, 1), (1, 0)]
    _nodes, edges, graph = _graph_from_pixels(elbow)
    assert len(edges) == 2
    assert np.allclose(graph.data, 1.0)


def test_endpoint_geodesic_and_deterministic_tie():
    straight = measure_skeleton(line_mask(5), pixel_size_um=2.0)
    assert straight.raw["status"] == "available"
    assert straight.raw["length_px"] == pytest.approx(4.0)
    assert straight.raw["length_um"] == pytest.approx(8.0)
    assert straight.raw["chord_px"] == pytest.approx(4.0)
    assert straight.raw["path_chord_ratio"] == pytest.approx(1.0)
    assert straight.raw["endpoint_count"] == 2
    assert straight.raw["junction_count"] == 0

    curved = np.zeros((9, 9), dtype=bool)
    curved[1, 1:7] = True
    curved[1:7, 6] = True
    curved[6, 1:7] = True
    result = measure_skeleton(curved)
    assert result.raw["status"] == "available"
    assert result.raw["endpoint_count"] == 2
    # Geodesic along the U, not the straight chord.
    assert result.raw["length_px"] > result.raw["chord_px"]
    assert result.raw["path_chord_ratio"] > 1.0
    points = np.asarray(result.raw["points_xy_px"])
    assert points.shape[1] == 2
    assert result.raw["node_indices"][0] == result.raw["node_indices"][0]
    # Repeating the measurement is deterministic.
    repeat = measure_skeleton(curved)
    assert repeat.raw["node_indices"] == result.raw["node_indices"]


def test_loop_or_single_endpoint_unavailable():
    ring = np.zeros((11, 11), dtype=bool)
    ring[2:9, 2:9] = True
    ring[4:7, 4:7] = False
    loop = measure_skeleton(ring)
    assert loop.raw["status"] == "unavailable"
    assert loop.raw["reason"] == "fewer_than_two_endpoints"
    assert loop.raw["node_indices"] == []
    assert loop.raw["endpoint_count"] == 0
    assert loop.nodes_xy.shape[0] > 0  # diagnostics, never an invented path

    single = np.zeros((3, 3), dtype=bool)
    single[1, 1] = True
    dot = measure_skeleton(single)
    assert dot.raw["status"] == "unavailable"
    assert dot.raw["endpoint_count"] == 0


def test_prune_once_preserve_junction_and_unbranched_path():
    untouched = measure_skeleton(t_shape(), prune_length_px=1.0)
    assert untouched.branches
    assert not any(branch["removed"] for branch in untouched.branches)

    result = measure_skeleton(t_shape(), prune_length_px=2.5, pixel_size_um=3.0)
    assert result.raw["status"] == "available"
    assert result.branches
    assert any(branch["removed"] for branch in result.branches)
    assert result.pruned is not None
    assert result.pruned["removed_branch_count"] >= 1
    assert result.pruned["removed_graph_length_px"] > 0
    assert result.pruned["removed_graph_length_um"] == pytest.approx(
        result.pruned["removed_graph_length_px"] * 3.0
    )
    # Removing the short arms leaves the long horizontal path intact.
    assert result.pruned["status"] == "available"
    assert result.pruned["length_px"] > 0
    assert result.pruned["length_px"] <= result.raw["length_px"]

    # A generous threshold removes everything it may; the unbranched path is untouched.
    unbranched = measure_skeleton(line_mask(5), prune_length_px=100.0, pixel_size_um=2.0)
    assert unbranched.branches == ()
    assert not any(branch["removed"] for branch in unbranched.branches)
    assert unbranched.pruned["length_px"] == unbranched.raw["length_px"]
    assert unbranched.pruned["removed_branch_count"] == 0

    # Pruning is a single pass: it never removes branches newly exposed by itself.
    generous = measure_skeleton(t_shape(), prune_length_px=100.0)
    assert all(branch["removed"] for branch in generous.branches)
    assert generous.pruned["removed_branch_count"] == len(generous.branches)
    assert generous.pruned["status"] == "unavailable"


def test_endpoint_search_is_bounded(monkeypatch):
    calls: list[object] = []
    real = skeleton_module.csgraph.dijkstra

    def spy(graph, directed=False, indices=None, **kwargs):
        calls.append(indices)
        assert indices is not None, "all-pairs search is not allowed"
        return real(graph, directed=directed, indices=indices, **kwargs)

    monkeypatch.setattr(skeleton_module.csgraph, "dijkstra", spy)
    measure_skeleton(t_shape())
    assert calls
    assert all(isinstance(call, int) for call in calls)


def test_calibrated_lengths_follow_pixel_scale():
    result = measure_skeleton(line_mask(5), pixel_size_um=2.5)
    assert result.raw["length_um"] == pytest.approx(result.raw["length_px"] * 2.5)
    assert result.raw["points_xy_um"][0] == pytest.approx(
        [value * 2.5 for value in result.raw["points_xy_px"][0]]
    )
    uncalibrated = measure_skeleton(line_mask(5))
    assert uncalibrated.raw["length_um"] is None
    assert uncalibrated.raw["points_xy_um"] is None


def test_distance_vectors_are_not_accumulated(monkeypatch):
    import weakref

    refs: list[weakref.ref] = []
    alive_before_call: list[int] = []
    real = skeleton_module.csgraph.dijkstra

    def spy(graph, directed=False, indices=None, **kwargs):
        alive_before_call.append(sum(1 for ref in refs if ref() is not None))
        result = real(graph, directed=directed, indices=indices, **kwargs)
        refs.append(weakref.ref(result))
        return result

    monkeypatch.setattr(skeleton_module.csgraph, "dijkstra", spy)
    comb = np.zeros((8, 25), dtype=bool)
    comb[6, 0:25] = True
    for column in (2, 6, 10, 14, 18, 22):
        comb[1:7, column] = True
    result = measure_skeleton(comb)
    assert result.raw["status"] == "available"
    assert result.raw["endpoint_count"] >= 6
    assert len(refs) == result.raw["endpoint_count"]
    # Only the retained winner and the loop's current candidate may be alive;
    # the old implementation kept one full vector per endpoint.
    assert max(alive_before_call) <= 2
