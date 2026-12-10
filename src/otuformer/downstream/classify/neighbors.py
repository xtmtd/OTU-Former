"""Deterministic cosine ranking, retrieval and equal-vote kNN (design §5.2).

One ordering serves retrieval, kNN and gallery-based rejection: descending
cosine similarity, exact ties broken by the stable gallery sample id. Nothing
here trains or reads a head.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .data import FeatureTable, Selection


class RankingError(ValueError):
    """A ranking request that cannot be answered without guessing."""


@dataclass(frozen=True)
class Neighbor:
    sample_id: str
    similarity: float
    label: str | None = None


@dataclass(frozen=True)
class QueryRanking:
    query_id: str
    neighbors: tuple[Neighbor, ...]


@dataclass(frozen=True)
class Ranking:
    """Saved ranking evidence for one operation."""

    queries: tuple[QueryRanking, ...]
    gallery_ids: tuple[str, ...]
    requested_k: int
    effective_k: int
    full: bool
    gallery_feature_sha256: str
    query_feature_sha256: str

    @property
    def truncated(self) -> bool:
        return not self.full

    def evidence_rows(self) -> list[dict[str, Any]]:
        return [
            {
                "query_id": query.query_id,
                "rank": rank,
                "gallery_id": neighbor.sample_id,
                "similarity": neighbor.similarity,
                "label": neighbor.label,
            }
            for query in self.queries
            for rank, neighbor in enumerate(query.neighbors, start=1)
        ]


@dataclass(frozen=True)
class Candidate:
    label: str
    votes: int
    closest_similarity: float


@dataclass(frozen=True)
class KNNPrediction:
    query_id: str
    candidates: tuple[Candidate, ...]
    neighbors: tuple[Neighbor, ...]

    @property
    def predicted(self) -> str | None:
        return self.candidates[0].label if self.candidates else None


@dataclass(frozen=True)
class KNNResult:
    predictions: tuple[KNNPrediction, ...]
    gallery_ids: tuple[str, ...]
    requested_k: int
    effective_k: int
    gallery_labels: dict[str, str] = field(default_factory=dict)
    gallery_feature_sha256: str = ""
    query_feature_sha256: str = ""

    def evidence_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for prediction in self.predictions:
            candidate_ranks = {candidate.label: rank for rank, candidate in enumerate(prediction.candidates, start=1)}
            for rank, neighbor in enumerate(prediction.neighbors, start=1):
                rows.append(
                    {
                        "query_id": prediction.query_id,
                        "rank": rank,
                        "gallery_id": neighbor.sample_id,
                        "similarity": neighbor.similarity,
                        "label": neighbor.label,
                        "predicted": prediction.predicted,
                        "candidate_rank": candidate_ranks.get(neighbor.label or ""),
                    }
                )
        return rows


# ---------------------------------------------------------------- normalization


def normalized_rows(table: FeatureTable) -> np.ndarray:
    """L2-normalize rows, rejecting zero or non-finite vectors."""
    matrix = np.asarray(table.matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise RankingError("features must be two-dimensional")
    if not np.isfinite(matrix).all():
        raise RankingError(
            f"feature table {table.path} contains non-finite values; a cosine "
            "ranking over them is undefined"
        )
    norms = np.linalg.norm(matrix, axis=1)
    zero = np.flatnonzero((norms <= 1e-12) | ~np.isfinite(norms))
    if zero.size:
        raise RankingError(
            f"feature table {table.path} has {zero.size} zero-norm row(s) "
            f"(first: {table.ids[int(zero[0])]}); cosine similarity is undefined"
        )
    return matrix / norms[:, None]


def _aligned(table: FeatureTable, selection: Selection) -> np.ndarray:
    """Rows of ``table`` in the selection's order, by exact id."""
    index = table.row_index()
    missing = [sample_id for sample_id in selection.ids if sample_id not in index]
    if missing:
        raise RankingError(
            f"selection {selection.path} asks for {len(missing)} id(s) the feature "
            f"table {table.path} does not contain (e.g. {missing[0]!r})"
        )
    aligned = np.asarray(table.matrix, dtype=np.float64)[
        [index[sample_id] for sample_id in selection.ids]
    ]
    return aligned


def _check_disjoint(gallery: Selection, query: Selection) -> None:
    from .data import check_role_pair

    check_role_pair(gallery, query)


# --------------------------------------------------------------------- ranking


def rank_gallery(
    gallery_features: FeatureTable,
    gallery: Selection,
    query_features: FeatureTable,
    query: Selection,
    *,
    requested_k: int = 10,
    full: bool = False,
    gallery_labels: dict[str, str] | None = None,
    show_progress: bool = True,
    _gallery_matrix=None,
) -> Ranking:
    """Rank the gallery for every query, deterministically."""
    if requested_k <= 0:
        raise RankingError("--top-k must be a positive integer")
    _check_disjoint(gallery, query)
    gallery_matrix = _gallery_matrix if _gallery_matrix is not None else normalized_rows(FeatureTable(
        path=gallery_features.path,
        ids=gallery_features.ids,
        matrix=_aligned(gallery_features, gallery),
        dimensions=gallery_features.dimensions,
        metadata=gallery_features.metadata,
        sha256=gallery_features.sha256,
    ))
    query_matrix = normalized_rows(FeatureTable(
        path=query_features.path,
        ids=query_features.ids,
        matrix=_aligned(query_features, query),
        dimensions=query_features.dimensions,
        metadata=query_features.metadata,
        sha256=query_features.sha256,
    ))

    gallery_size = gallery_matrix.shape[0]
    effective_k = gallery_size if full else min(requested_k, gallery_size)
    if full:
        effective_k = gallery_size
    similarities = np.clip(query_matrix @ gallery_matrix.T, -1.0, 1.0)
    gallery_ids = list(gallery.ids)
    labels = gallery_labels if gallery_labels is not None else gallery.labels

    ranked_queries: list[QueryRanking] = []
    from otuformer.utils.progress import progress

    # A caller that ranks one query at a time owns the progress display; a bar
    # per single-row call produced one bar per image.
    sequence = (
        progress(query.ids, desc="Retrieve", unit="query")
        if show_progress
        else query.ids
    )
    for row, query_id in enumerate(sequence):
        scores = similarities[row]
        # Descending similarity; an exact tie falls back to the gallery id, so
        # the order never depends on the input row order.
        order = sorted(
            range(gallery_size), key=lambda i: (-scores[i], gallery_ids[i])
        )[:effective_k]
        ranked_queries.append(
            QueryRanking(
                query_id=query_id,
                neighbors=tuple(
                    Neighbor(
                        sample_id=gallery_ids[i],
                        similarity=float(scores[i]),
                        label=labels.get(gallery_ids[i]),
                    )
                    for i in order
                ),
            )
        )
    return Ranking(
        queries=tuple(ranked_queries),
        gallery_ids=tuple(gallery_ids),
        requested_k=int(requested_k),
        effective_k=int(effective_k),
        full=bool(full),
        gallery_feature_sha256=gallery_features.sha256,
        query_feature_sha256=query_features.sha256,
    )


# ------------------------------------------------------------------------- kNN


def predict_knn(
    gallery_features: FeatureTable,
    gallery: Selection,
    query_features: FeatureTable,
    query: Selection,
    *,
    requested_k: int,
    require_closed_set: bool = False,
) -> KNNResult:
    """Equal-vote kNN over the same ranking primitive."""
    if requested_k <= 0:
        raise RankingError("--k must be a positive integer")
    _check_disjoint(gallery, query)
    labels = gallery.labels
    if require_closed_set:
        missing = sorted(set(query.labels.values()) - set(labels.values()))
        if missing:
            raise RankingError(
                "a closed-set kNN benchmark requires a gallery representative for "
                f"every claimed class; missing: {', '.join(missing)}"
            )
    if not labels:
        raise RankingError(
            f"gallery {gallery.path} carries no labels; kNN needs a labeled gallery"
        )

    ranking = rank_gallery(
        gallery_features,
        gallery,
        query_features,
        query,
        requested_k=requested_k,
        full=False,
        gallery_labels=labels,
    )
    return knn_from_ranking(ranking, gallery=gallery)


def knn_from_ranking(ranking: Ranking, *, gallery: Selection) -> KNNResult:
    """Vote using the complete verified gallery's class order."""
    labels = gallery.labels
    if ranking.gallery_ids != tuple(gallery.ids):
        raise RankingError("ranking gallery IDs do not match the gallery")
    for query in ranking.queries:
        for neighbor in query.neighbors:
            if neighbor.sample_id not in gallery.ids or neighbor.label != labels.get(neighbor.sample_id):
                raise RankingError("ranking neighbor differs from the gallery")
    predictions: list[KNNPrediction] = []
    for query_ranking in ranking.queries:
        votes: dict[str, int] = {}
        closest: dict[str, float] = {}
        for neighbor in query_ranking.neighbors:
            label = neighbor.label
            if not label:
                continue
            votes[label] = votes.get(label, 0) + 1
            if label not in closest or neighbor.similarity > closest[label]:
                closest[label] = neighbor.similarity
        if not votes:
            raise RankingError(
                f"query {query_ranking.query_id!r} has no labeled neighbor among "
                f"k={ranking.effective_k}"
            )
        class_order = {label: index for index, label in enumerate(gallery.ordered_labels)}
        ordered = sorted(
            votes,
            key=lambda label: (
                -votes[label],
                -closest[label],
                class_order.get(label, 0),
            ),
        )
        predictions.append(
            KNNPrediction(
                query_id=query_ranking.query_id,
                candidates=tuple(
                    Candidate(
                        label=label,
                        votes=votes[label],
                        closest_similarity=closest[label],
                    )
                    for label in ordered
                ),
                neighbors=query_ranking.neighbors,
            )
        )
    return KNNResult(
        predictions=tuple(predictions),
        gallery_ids=tuple(gallery.ids),
        requested_k=int(ranking.requested_k),
        effective_k=int(ranking.effective_k),
        gallery_labels=dict(labels),
        gallery_feature_sha256=ranking.gallery_feature_sha256,
        query_feature_sha256=ranking.query_feature_sha256,
    )


def gallery_scores(ranking: Ranking) -> dict[str, float]:
    """Maximum gallery cosine per query, the rejection score for gallery mode."""
    return {
        query.query_id: (
            max(neighbor.similarity for neighbor in query.neighbors)
            if query.neighbors
            else float("nan")
        )
        for query in ranking.queries
    }


def as_records(ranking: Ranking) -> list[dict[str, Any]]:
    """CSV-ready ranking rows in a stable column order."""
    return ranking.evidence_rows()