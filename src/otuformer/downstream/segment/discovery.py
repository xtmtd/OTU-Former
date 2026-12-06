"""Bounded MaskCut-style foreground discovery on one frozen feature grid.

One thresholded cosine graph yields a normalized-cut partition; its seed's
connected component is projected back to the source canvas and tested against
the accepted union before any support is suppressed. A rejected proposal consumes
no candidate slot and paints no explained support, so bounded retries cannot hide
real objects behind a duplicate or an edge artefact.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from .records import ImagePrediction, MaskObject, SegmentGrid
from .reconstruction import reconstruct_source

__all__ = [
    "DiscoveryPolicy",
    "MEMBERSHIP_THRESHOLD",
    "discover",
    "project_proposal",
]

#: plan-proposal v1 dense working-set budget for the graph and eigensolver.
GRAPH_BUDGET_BYTES = 512 * 1024 * 1024
_BYTES_PER_NODE_PAIR = 6 * 8
#: v1 fixed acceptance threshold on the reconstructed membership.
MEMBERSHIP_THRESHOLD = 0.5


@dataclass(frozen=True)
class DiscoveryPolicy:
    """Every effective graph/acceptance value, versioned as one policy."""

    version: str = "maskcut-segment-v1"
    graph_threshold: float = 0.2
    min_candidate_area_fraction: float = 0.0
    affinity_floor: float = 1e-5
    duplicate_iou: float = 0.90
    budget_bytes: int = GRAPH_BUDGET_BYTES
    descriptor_epsilon: float = 1e-12

    def to_json(self) -> dict[str, object]:
        return asdict(self)

    def validate(self) -> None:
        if not 0.0 <= self.graph_threshold < 1.0:
            raise ValueError("graph_threshold must be in [0,1)")
        if not 0.0 <= self.min_candidate_area_fraction <= 1.0:
            raise ValueError("min_candidate_area_fraction must be in [0,1]")
        if not 0.0 < self.affinity_floor <= 1.0:
            raise ValueError("affinity_floor must be in (0,1]")
        if not 0.0 < self.duplicate_iou <= 1.0:
            raise ValueError("duplicate_iou must be in (0,1]")
        if int(self.budget_bytes) <= 0:
            raise ValueError("budget_bytes must be positive")


def _patch_hw(grid: SegmentGrid) -> tuple[int, int]:
    patch = grid.identity.get("patch_hw")
    if not isinstance(patch, (list, tuple)) or len(patch) != 2:
        raise ValueError("the grid identity does not record its patch geometry")
    return (int(patch[0]), int(patch[1]))


def _project(membership: np.ndarray, grid: SegmentGrid) -> tuple[np.ndarray, np.ndarray]:
    """Source-space membership values and their D>0 support from one grid."""
    values = torch.as_tensor(membership, dtype=torch.float64).reshape(
        1, *grid.coverage.shape
    )
    result = reconstruct_source(
        values,
        torch.as_tensor(grid.coverage, dtype=torch.float64),
        grid.trace,
        patch_hw=_patch_hw(grid),
    )
    return result.values[0].numpy(), result.support.numpy()


def project_proposal(membership: torch.Tensor, grid: SegmentGrid) -> np.ndarray:
    """Reconstruct a grid membership and threshold it on supported source pixels."""
    values = torch.as_tensor(membership, dtype=torch.float64)
    if values.ndim == 2:
        values = values.unsqueeze(0)
    reconstructed, support = _project(values[0], grid)
    return support & (reconstructed >= MEMBERSHIP_THRESHOLD)


def _normalized_cut(affinity: np.ndarray) -> np.ndarray:
    """Fiedler vector of the normalized Laplacian (dense, deterministic)."""
    from scipy.linalg import eigh

    degrees = affinity.sum(axis=1)
    inverse = 1.0 / np.sqrt(np.maximum(degrees, 1e-12))
    normalized = affinity * inverse[:, None] * inverse[None, :]
    values, vectors = eigh(normalized)
    if not np.isfinite(values).all() or not np.isfinite(vectors).all():
        raise ValueError("the normalized-cut solve produced non-finite values")
    # L = I - A_norm, so its Fiedler vector is the eigenvector of A_norm's
    # *second largest* eigenvalue (the largest is the trivial constant).
    order = np.argsort(-values, kind="stable")
    if len(order) < 2:
        raise ValueError("the graph cannot be partitioned")
    selected = int(order[1])
    vector = vectors[:, selected]
    residual = np.linalg.norm(normalized @ vector - values[selected] * vector)
    if residual > 1e-8 * max(1.0, abs(float(values[selected]))):
        raise ValueError(f"normalized-cut eigenvector residual {residual} exceeds 1e-8")
    return vector * inverse


def _orient_foreground(vector: np.ndarray, degrees: np.ndarray) -> np.ndarray:
    """Deterministic orientation: the smaller side, then the lighter side."""
    positive = vector > 0.0
    if positive.sum() == 0 or (~positive).sum() == 0:
        return positive
    if positive.sum() != (~positive).sum():
        return positive if positive.sum() < (~positive).sum() else ~positive
    positive_degree = float(degrees[positive].sum())
    negative_degree = float(degrees[~positive].sum())
    if abs(positive_degree - negative_degree) > 1e-12:
        return positive if positive_degree < negative_degree else ~positive
    return positive if positive[0] else ~positive


def _components(affinity: np.ndarray, members: np.ndarray, seed: int) -> np.ndarray:
    """Connected component of ``seed`` inside ``members`` (in code, not grid)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    index = np.flatnonzero(members)
    if index.size == 0:
        return np.zeros_like(members)
    subgraph = affinity[np.ix_(index, index)] > 0.0
    _count, labels = connected_components(csr_matrix(subgraph), directed=False)
    position = int(np.flatnonzero(index == seed)[0])
    component = np.zeros_like(members)
    component[index[labels == labels[position]]] = True
    return component


def _encode_mask(
    mask: np.ndarray,
) -> tuple[dict[str, Any], tuple[int, int, int, int], int]:
    from ...data.masks import require_pycocotools

    mask_utils = require_pycocotools()
    packed = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    packed["counts"] = packed["counts"].decode("ascii")
    rows, cols = np.nonzero(mask)
    if rows.size == 0:  # pragma: no cover - accepted proposals are non-empty
        bbox = (0, 0, 0, 0)
    else:
        bbox = (
            int(cols.min()),
            int(rows.min()),
            int(cols.max() - cols.min() + 1),
            int(rows.max() - rows.min() + 1),
        )
    return (
        {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": packed["counts"]},
        bbox,
        int(mask.sum()),
    )


def _iou(first: np.ndarray, second: np.ndarray, support: np.ndarray) -> float:
    common = (first | second) & support
    denominator = int(common.sum())
    if denominator == 0:
        return 0.0
    return float(((first & second) & support).sum()) / denominator


def discover(
    grid: SegmentGrid,
    *,
    policy: DiscoveryPolicy,
    max_candidates: int | None = None,
) -> ImagePrediction:
    """Accept source-space proposals until no supported foreground remains."""
    policy.validate()
    if max_candidates is not None and int(max_candidates) <= 0:
        raise ValueError("max_candidates must be positive when supplied")
    cap = None if max_candidates is None else int(max_candidates)
    descriptors = torch.as_tensor(grid.descriptors, dtype=torch.float64)
    if descriptors.ndim != 3:
        raise ValueError(
            f"grid descriptors must be [C,Hg,Wg], got {tuple(descriptors.shape)}"
        )
    coverage = torch.as_tensor(grid.coverage, dtype=torch.float64)
    if coverage.shape != descriptors.shape[-2:]:
        raise ValueError("grid coverage does not match its descriptors")
    channels, grid_h, grid_w = descriptors.shape
    flat = descriptors.reshape(channels, -1).T.numpy()
    flat_coverage = coverage.reshape(-1).numpy()

    _empty, support = _project(np.zeros(grid_h * grid_w), grid)
    union = np.zeros_like(support, dtype=bool)
    retained: list[np.ndarray] = []
    objects: list[MaskObject] = []
    rejections: list[dict[str, Any]] = []
    attempts = 0
    explained = np.zeros(grid_h * grid_w, dtype=bool)
    stop_reason = "no_supported_foreground"

    while True:
        available = (flat_coverage > 0) & ~explained
        nodes = int(available.sum())
        if nodes == 0:
            stop_reason = "no_supported_foreground"
            break
        if cap is not None and len(objects) >= cap:
            stop_reason = "max_candidates_reached"
            break
        estimate = nodes * nodes * _BYTES_PER_NODE_PAIR
        if estimate > int(policy.budget_bytes):
            raise ValueError(
                f"discovery graph refused before allocation: {nodes} positive-coverage "
                f"nodes need about {estimate} bytes, over the "
                f"{int(policy.budget_bytes)}-byte v1 graph budget"
            )
        index = np.flatnonzero(available)
        features = flat[index]
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        features = features / np.maximum(norms, policy.descriptor_epsilon)
        similarity = features @ features.T
        off_diagonal = similarity[~np.eye(nodes, dtype=bool)] if nodes > 1 else similarity
        if nodes < 2 or float(np.ptp(off_diagonal)) <= 1e-9:
            rejections.append({"code": "degenerate_graph", "nodes": nodes})
            stop_reason = "no_supported_foreground"
            break
        if bool((off_diagonal > policy.graph_threshold).all()):
            # A complete threshold graph has no separate object evidence.
            rejections.append({"code": "unpartitioned_graph", "nodes": nodes})
            stop_reason = "no_supported_foreground"
            break
        affinity = np.where(
            similarity > policy.graph_threshold, similarity, policy.affinity_floor
        )
        np.fill_diagonal(affinity, 0.0)
        try:
            vector = _normalized_cut(affinity)
        except ValueError as exc:
            rejections.append({"code": "solver_failure", "detail": str(exc)})
            stop_reason = "solver_failure"
            break
        degrees = affinity.sum(axis=1)
        foreground = _orient_foreground(vector, degrees)
        if foreground.sum() == 0 or (~foreground).sum() == 0:
            rejections.append({"code": "no_partition", "nodes": nodes})
            stop_reason = "no_supported_foreground"
            break

        tried = np.zeros(nodes, dtype=bool)
        accepted = False
        while True:
            candidates = foreground & ~tried
            if not candidates.any():
                break
            seed = int(np.argmax(np.where(candidates, degrees, -np.inf)))
            component = _components(similarity > policy.graph_threshold, foreground, seed) & ~tried
            if not component.any():
                tried[seed] = True
                continue
            membership = np.zeros(nodes, dtype=np.float64)
            membership[component] = 1.0
            full = np.zeros(grid_h * grid_w, dtype=np.float64)
            full[index] = membership
            reconstructed, _support = _project(full, grid)
            mask = support & (reconstructed >= MEMBERSHIP_THRESHOLD)
            attempts += 1
            outcome = "accepted"
            area_fraction = float(mask.sum() / mask.size)
            if not mask.any():
                outcome = "empty_after_projection"
            elif area_fraction < policy.min_candidate_area_fraction:
                outcome = "candidate_too_small"
            else:
                duplicate = any(
                    _iou(mask, previous, support) >= policy.duplicate_iou
                    for previous in retained
                )
                if duplicate:
                    outcome = "duplicate_mask"
                elif not bool((mask & ~union).any()):
                    outcome = "no_new_source_foreground"
            if outcome != "accepted":
                rejections.append({"code": outcome, "nodes": int(component.sum()),
                                   "area_fraction": area_fraction})
                tried |= component
                continue
            accepted = True
            retained.append(mask)
            union |= mask
            explained |= full > 0
            rank = len(objects) + 1
            rle, bbox, area = _encode_mask(mask)
            objects.append(
                MaskObject(
                    object_id=f"candidate-{rank:04d}",
                    class_id=1,
                    mask_rle=rle,
                    bbox_xywh=bbox,
                    area=area,
                    score=float(1.0 / rank),
                    score_basis="discovery-rank",
                )
            )
            break
        if not accepted:
            stop_reason = "no_new_support"
            break

    labels = np.where(support, union.astype(np.int32), 0)
    return ImagePrediction(
        image_key=grid.image_key,
        labels=labels,
        support=support,
        objects=tuple(objects),
        diagnostics={
            "stop_reason": stop_reason,
            "attempts": attempts,
            "rejections": rejections,
            "candidate_count": len(objects),
            "policy": policy.to_json(),
            "nodes": int((flat_coverage > 0).sum()),
        },
    )
