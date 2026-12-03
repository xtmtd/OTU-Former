"""Optional skeleton and main-path evidence on the largest foreground component.

The path is a weighted pixel-graph geodesic, not an anatomical midline: it uses
8-neighbour skeleton centres, suppresses diagonal shortcuts around orthogonal
paths and reports raw and one-pass pruned evidence separately.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse import csgraph
from skimage.morphology import skeletonize

from .records import SkeletonResult

SIDE_STEPS = ((0, 1, 1.0), (1, 0, 1.0), (0, -1, 1.0), (-1, 0, 1.0))
DIAGONAL_STEPS = (
    (1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (-1, -1, math.sqrt(2.0)),
)
NO_PATH = "fewer_than_two_endpoints"


def _pixels(mask: np.ndarray) -> list[tuple[int, int]]:
    rows, cols = np.nonzero(mask)
    return sorted(zip(rows.tolist(), cols.tolist()))


def _graph_from_pixels(
    pixels: list[tuple[int, int]]
) -> tuple[np.ndarray, np.ndarray, sparse.csr_matrix]:
    """Row-major node coordinates, unique undirected edges and a weighted graph."""
    present = set(pixels)
    index = {pixel: position for position, pixel in enumerate(pixels)}
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for pixel in pixels:
        row, col = pixel
        for delta_row, delta_col, weight in SIDE_STEPS + DIAGONAL_STEPS:
            other = (row + delta_row, col + delta_col)
            if other not in present:
                continue
            if delta_row and delta_col:
                # A diagonal shortcut around an existing orthogonal path would
                # inflate the path length with a triangle the raster never has.
                if (row + delta_row, col) in present or (row, col + delta_col) in present:
                    continue
            if index[other] < index[pixel]:
                continue
            edges.append((index[pixel], index[other]))
            weights.append(weight)
    nodes = np.array(
        [[col + 0.5, row + 0.5] for row, col in pixels], dtype=np.float64
    )
    if edges:
        pairs = np.asarray(edges, dtype=np.int64)
        data = np.asarray(weights, dtype=np.float64)
        rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
        graph = sparse.coo_matrix(
            (np.concatenate([data, data]), (rows, cols)),
            shape=(len(pixels), len(pixels)),
        ).tocsr()
    else:
        graph = sparse.csr_matrix((len(pixels), len(pixels)), dtype=np.float64)
    return nodes, np.asarray(edges, dtype=np.int64), graph


def _degrees(graph: sparse.csr_matrix) -> np.ndarray:
    """Neighbour count per node (edge count, not weighted degree)."""
    if graph.shape[0] == 0:
        return np.zeros(0, dtype=int)
    return np.diff(graph.indptr)


def _main_path(
    nodes: np.ndarray, graph: sparse.csr_matrix, degrees: np.ndarray
) -> dict:
    """Endpoint-to-endpoint geodesic with bounded memory and stable tie-breaks."""
    endpoints = np.nonzero(degrees == 1)[0]
    junctions = np.nonzero(degrees >= 3)[0]
    record = {
        "status": "unavailable",
        "reason": NO_PATH,
        "node_indices": [],
        "points_xy_px": [],
        "length_px": None,
        "chord_px": None,
        "path_chord_ratio": None,
        "endpoint_count": int(endpoints.size),
        "junction_count": int(junctions.size),
    }
    if endpoints.size < 2:
        return record
    best: tuple[int, int, float] | None = None
    distances: np.ndarray | None = None
    for source in endpoints:
        candidate = csgraph.dijkstra(graph, directed=False, indices=int(source))
        for target in endpoints:
            target = int(target)
            if target <= int(source):
                continue
            distance = float(candidate[target])
            if not math.isfinite(distance):
                continue
            if best is None or distance > best[2]:
                best = (int(source), target, distance)
                # Only the winning source's O(V) vector is retained; a later
                # improvement replaces it instead of accumulating one per endpoint.
                distances = candidate
    if best is None or distances is None:
        return record
    source, target, length = best
    path = _reconstruct(graph, distances, source, target)
    chord = float(np.linalg.norm(nodes[target] - nodes[source]))
    record.update(
        {
            "status": "available",
            "reason": None,
            "node_indices": [int(node) for node in path],
            "points_xy_px": [[float(x), float(y)] for x, y in nodes[path]],
            "length_px": float(length),
            "chord_px": chord,
            "path_chord_ratio": float(length / chord) if chord > 0 else None,
        }
    )
    return record


def _reconstruct(
    graph: sparse.csr_matrix, distances: np.ndarray, source: int, target: int
) -> list[int]:
    """Distance-consistent path back to the source, lowest node id on ties."""
    path = [int(target)]
    current = int(target)
    guard = 0
    while current != int(source):
        guard += 1
        if guard > graph.shape[0] + 1:  # pragma: no cover - defensive
            raise RuntimeError("skeleton path reconstruction did not converge")
        neighbours = graph.indices[graph.indptr[current] : graph.indptr[current + 1]]
        weights = graph.data[graph.indptr[current] : graph.indptr[current + 1]]
        chosen = None
        for neighbour, weight in zip(neighbours, weights):
            neighbour = int(neighbour)
            if not abs(distances[neighbour] + float(weight) - distances[current]) <= 1e-9:
                continue
            if chosen is None or neighbour < chosen:
                chosen = neighbour
        if chosen is None:  # pragma: no cover - defensive
            raise RuntimeError("skeleton path has no distance-consistent neighbour")
        path.append(chosen)
        current = chosen
    path.reverse()
    return path


def _terminal_branches(
    graph: sparse.csr_matrix, degrees: np.ndarray
) -> list[dict]:
    """Endpoint-to-first-junction branches with stable endpoint-order ids."""
    endpoints = np.nonzero(degrees == 1)[0]
    branches: list[dict] = []
    for branch_id, endpoint in enumerate(int(value) for value in endpoints):
        nodes = [endpoint]
        length = 0.0
        previous = -1
        current = endpoint
        while True:
            neighbours = graph.indices[graph.indptr[current] : graph.indptr[current + 1]]
            weights = graph.data[graph.indptr[current] : graph.indptr[current + 1]]
            candidates = [
                (int(neighbour), float(weight))
                for neighbour, weight in zip(neighbours, weights)
                if int(neighbour) != previous
            ]
            if len(candidates) != 1:
                break  # reached a junction (or another endpoint)
            neighbour, weight = candidates[0]
            length += weight
            previous, current = current, neighbour
            nodes.append(current)
            if degrees[current] != 2:
                break
        if degrees[current] < 3:
            continue  # no junction: an unbranched path is never a branch
        branches.append(
            {
                "branch_id": branch_id,
                "node_indices": nodes,
                "length_px": float(length),
                "removed": False,
            }
        )
    return branches


def _prune(
    pixels: list[tuple[int, int]],
    branches: list[dict],
    threshold: float,
) -> tuple[list[tuple[int, int]], list[dict], float]:
    """Remove every qualifying terminal branch in one simultaneous pass."""
    removed: set[int] = set()
    removed_length = 0.0
    for branch in branches:
        if branch["length_px"] > threshold:
            continue
        # The junction node ends every branch node list and always survives.
        removed.update(branch["node_indices"][:-1])
        branch["removed"] = True
        removed_length += branch["length_px"]
    kept = [
        pixel
        for position, pixel in enumerate(pixels)
        if position not in removed
    ]
    return kept, branches, removed_length


def _calibrated(value: float | None, scale: float | None) -> float | None:
    if value is None or scale is None:
        return None
    return float(value) * float(scale)


def _with_units(record: dict, scale: float | None) -> dict:
    points = record.get("points_xy_px") or []
    record = dict(record)
    record["length_um"] = _calibrated(record.get("length_px"), scale)
    record["chord_um"] = _calibrated(record.get("chord_px"), scale)
    record["points_xy_um"] = (
        [[x * float(scale), y * float(scale)] for x, y in points]
        if scale is not None and points
        else ([] if not points else None)
    )
    return record


def measure_skeleton(
    mask: np.ndarray,
    *,
    prune_length_px: float | None = None,
    pixel_size_um: float | None = None,
) -> SkeletonResult:
    """Skeleton diagnostics and an optional geodesic main path."""
    mask = np.asarray(mask, dtype=bool)
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        empty = {
            "status": "unavailable",
            "reason": "empty_mask",
            "node_indices": [],
            "points_xy_px": [],
            "length_px": None,
            "chord_px": None,
            "path_chord_ratio": None,
            "endpoint_count": 0,
            "junction_count": 0,
        }
        return SkeletonResult(
            status="unavailable",
            reason="empty_mask",
            selected_component_area_px2=0,
            ignored_area_px2=0,
            nodes_xy=np.empty((0, 2)),
            edges=np.empty((0, 2), dtype=np.int64),
            branches=(),
            raw=_with_units(empty, pixel_size_um),
        )

    areas = np.bincount(labels.ravel())
    areas[0] = 0
    largest = int(np.argmax(areas))
    component = labels == largest
    selected_area = int(areas[largest])
    ignored_area = int(mask.sum()) - selected_area

    skeleton = skeletonize(component, method="zhang")
    pixels = _pixels(skeleton)
    nodes, edges, graph = _graph_from_pixels(pixels)
    degrees = _degrees(graph)
    raw = _with_units(_main_path(nodes, graph, degrees), pixel_size_um)
    branches = _terminal_branches(graph, degrees)

    pruned = None
    if prune_length_px is not None:
        kept, branches, removed_length = _prune(pixels, branches, prune_length_px)
        pruned_nodes, _pruned_edges, pruned_graph = _graph_from_pixels(kept)
        pruned_degrees = _degrees(pruned_graph)
        pruned = _with_units(
            _main_path(pruned_nodes, pruned_graph, pruned_degrees), pixel_size_um
        )
        # The pruned graph renumbers its nodes; the exported ``nodes_xy_px`` array
        # keeps the original numbering, so map the path back to that index space.
        original_index = {pixel: position for position, pixel in enumerate(pixels)}
        remap = [original_index[pixel] for pixel in kept]
        pruned["node_indices"] = [
            remap[int(node)] for node in pruned["node_indices"]
        ]
        pruned["points_xy_px"] = [
            [float(x), float(y)] for x, y in nodes[pruned["node_indices"]]
        ]
        pruned["removed_branch_count"] = sum(
            1 for branch in branches if branch["removed"]
        )
        pruned["removed_graph_length_px"] = float(removed_length)
        pruned["removed_graph_length_um"] = _calibrated(
            removed_length, pixel_size_um
        )
    else:
        pruned = None

    for branch in branches:
        branch["length_um"] = _calibrated(branch["length_px"], pixel_size_um)

    return SkeletonResult(
        status=raw["status"],
        reason=raw["reason"],
        selected_component_area_px2=selected_area,
        ignored_area_px2=ignored_area,
        nodes_xy=nodes,
        edges=edges,
        branches=tuple(branches),
        raw=raw,
        pruned=pruned,
    )
