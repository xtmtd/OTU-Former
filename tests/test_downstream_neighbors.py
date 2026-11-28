"""Deterministic cosine retrieval and equal-vote kNN (design §5.2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from otuformer.downstream.classify.data import validate_selection
from otuformer.downstream.classify.neighbors import (
    RankingError,
    gallery_scores,
    predict_knn,
    rank_gallery,
)
from downstream_fixtures import write_downstream_fixture


@pytest.fixture()
def fx(tmp_path: Path):
    return write_downstream_fixture(tmp_path / "fx")


def table(vectors, ids, path: Path):
    from otuformer.downstream.classify.features import build_feature_table

    return build_feature_table(np.asarray(vectors, dtype=np.float64), list(ids), path)


def selection_with(path: Path, rows, role: str, group_column: str | None = None):
    import csv

    width = max(len(row) for row in rows)
    header = ["image", "label"] + ([group_column] if group_column else [])
    header = header[:width] if width < len(header) else header
    padded = [list(row) + [""] * (len(header) - len(row)) for row in rows]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(padded)
    return validate_selection(path, role=role, group_column=group_column)


# ----------------------------------------------------------------- ranking

def test_ranking_uses_exact_cosine_order(tmp_path: Path) -> None:
    gallery = selection_with(
        tmp_path / "g.csv", [["g1", "alpha"], ["g2", "beta"], ["g3", "gamma"]], "gallery"
    )
    query = selection_with(tmp_path / "q.csv", [["q1"]], "query")
    gallery_table = table([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]], ["g1", "g2", "g3"], tmp_path / "g")
    query_table = table([[1.0, 0.0]], ["q1"], tmp_path / "q")

    ranking = rank_gallery(gallery_table, gallery, query_table, query, requested_k=2)

    neighbors = ranking.queries[0].neighbors
    assert [n.sample_id for n in neighbors] == ["g1", "g2"]
    assert neighbors[0].similarity == pytest.approx(1.0)
    assert neighbors[1].similarity == pytest.approx(0.0)
    assert ranking.requested_k == 2 and ranking.effective_k == 2


def test_rankings_are_scale_invariant_after_l2_normalization(tmp_path: Path) -> None:
    gallery = selection_with(tmp_path / "g.csv", [["g1", "alpha"]], "gallery")
    query = selection_with(tmp_path / "q.csv", [["q1"]], "query")
    gallery_table = table([[3.0, 4.0]], ["g1"], tmp_path / "g")
    query_table = table([[6.0, 8.0]], ["q1"], tmp_path / "q")

    ranking = rank_gallery(gallery_table, gallery, query_table, query)

    assert ranking.queries[0].neighbors[0].similarity == pytest.approx(1.0)


def test_exact_similarity_ties_break_by_gallery_id(tmp_path: Path) -> None:
    gallery = selection_with(
        tmp_path / "g.csv", [["z9", "alpha"], ["a1", "beta"]], "gallery"
    )
    query = selection_with(tmp_path / "q.csv", [["q1"]], "query")
    gallery_table = table([[1.0, 0.0], [1.0, 0.0]], ["z9", "a1"], tmp_path / "g")
    query_table = table([[1.0, 0.0]], ["q1"], tmp_path / "q")

    ranking = rank_gallery(gallery_table, gallery, query_table, query, requested_k=2)

    assert [n.sample_id for n in ranking.queries[0].neighbors] == ["a1", "z9"]


def test_tie_break_does_not_depend_on_input_row_order(tmp_path: Path) -> None:
    query = selection_with(tmp_path / "q.csv", [["q1"]], "query")
    query_table = table([[1.0, 0.0]], ["q1"], tmp_path / "q")
    forward = selection_with(tmp_path / "g1.csv", [["b", "alpha"], ["a", "beta"]], "gallery")
    backward = selection_with(tmp_path / "g2.csv", [["a", "beta"], ["b", "alpha"]], "gallery")
    ide = lambda ids: table([[1.0, 0.0], [1.0, 0.0]], ids, tmp_path / ("t" + "".join(ids)))

    first = rank_gallery(ide(["b", "a"]), forward, query_table, query, requested_k=2)
    second = rank_gallery(ide(["a", "b"]), backward, query_table, query, requested_k=2)

    assert [n.sample_id for n in first.queries[0].neighbors] == [
        n.sample_id for n in second.queries[0].neighbors
    ] == ["a", "b"]


def test_requested_depth_is_capped_to_the_gallery_size(tmp_path: Path) -> None:
    gallery = selection_with(
        tmp_path / "g.csv", [["g1", "alpha"], ["g2", "beta"]], "gallery"
    )
    query = selection_with(tmp_path / "q.csv", [["q1"]], "query")
    gallery_table = table([[1.0, 0.0], [0.0, 1.0]], ["g1", "g2"], tmp_path / "g")
    query_table = table([[1.0, 0.0]], ["q1"], tmp_path / "q")

    ranking = rank_gallery(gallery_table, gallery, query_table, query, requested_k=25)

    assert ranking.requested_k == 25
    assert ranking.effective_k == 2
    assert len(ranking.queries[0].neighbors) == 2


def test_full_ranking_saves_every_gallery_row(tmp_path: Path) -> None:
    gallery = selection_with(
        tmp_path / "g.csv", [["g1", "alpha"], ["g2", "beta"], ["g3", "gamma"]], "gallery"
    )
    query = selection_with(tmp_path / "q.csv", [["q1"]], "query")
    gallery_table = table([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], ["g1", "g2", "g3"], tmp_path / "g")
    query_table = table([[1.0, 0.0]], ["q1"], tmp_path / "q")

    ranking = rank_gallery(
        gallery_table, gallery, query_table, query, requested_k=1, full=True
    )

    assert ranking.full is True
    assert ranking.effective_k == 3
    assert len(ranking.queries[0].neighbors) == 3


def test_non_positive_depth_is_rejected(tmp_path: Path) -> None:
    gallery = selection_with(tmp_path / "g.csv", [["g1", "alpha"]], "gallery")
    query = selection_with(tmp_path / "q.csv", [["q1"]], "query")
    t = table([[1.0, 0.0]], ["g1"], tmp_path / "g")
    q = table([[1.0, 0.0]], ["q1"], tmp_path / "q")

    with pytest.raises(RankingError, match="positive"):
        rank_gallery(t, gallery, q, query, requested_k=0)


def test_gallery_query_overlap_is_rejected_regardless_of_labels(tmp_path: Path) -> None:
    gallery = selection_with(tmp_path / "g.csv", [["x", "alpha"]], "gallery")
    query = selection_with(tmp_path / "q.csv", [["x", "beta"]], "query")
    t = table([[1.0, 0.0]], ["x"], tmp_path / "g")
    q = table([[1.0, 0.0]], ["x"], tmp_path / "q")

    with pytest.raises(ValueError, match="disjoint"):
        rank_gallery(t, gallery, q, query)


def test_gallery_query_overlap_by_explicit_group_is_rejected(tmp_path: Path) -> None:
    gallery = selection_with(
        tmp_path / "g.csv", [["x", "alpha", "spec1"]], "gallery", group_column="specimen"
    )
    query = selection_with(
        tmp_path / "q.csv", [["y", "alpha", "spec1"]], "query", group_column="specimen"
    )
    t = table([[1.0, 0.0]], ["x"], tmp_path / "g")
    q = table([[1.0, 0.0]], ["y"], tmp_path / "q")

    with pytest.raises(ValueError, match="disjoint"):
        rank_gallery(t, gallery, q, query)


def test_zero_norm_and_non_finite_rows_are_rejected(tmp_path: Path) -> None:
    gallery = selection_with(tmp_path / "g.csv", [["g1", "alpha"]], "gallery")
    query = selection_with(tmp_path / "q.csv", [["q1"]], "query")
    good = table([[1.0, 0.0]], ["g1"], tmp_path / "g")
    q = table([[1.0, 0.0]], ["q1"], tmp_path / "q")

    zero = table([[0.0, 0.0]], ["g1"], tmp_path / "z")
    with pytest.raises(RankingError, match="zero"):
        rank_gallery(zero, gallery, q, query)
    non_finite = table([[np.nan, 0.0]], ["g1"], tmp_path / "n")
    with pytest.raises(RankingError, match="finite"):
        rank_gallery(non_finite, gallery, q, query)


def test_query_label_may_be_absent_from_the_gallery_class_set(tmp_path: Path) -> None:
    gallery = selection_with(tmp_path / "g.csv", [["g1", "alpha"]], "gallery")
    query = selection_with(tmp_path / "q.csv", [["q1", "delta"]], "query")
    t = table([[1.0, 0.0]], ["g1"], tmp_path / "g")
    q = table([[1.0, 0.0]], ["q1"], tmp_path / "q")

    ranking = rank_gallery(t, gallery, q, query)

    assert ranking.queries[0].neighbors[0].sample_id == "g1"


# --------------------------------------------------------------------- kNN

def _knn_setup(tmp_path: Path, gallery_rows, query_rows, vectors, query_vectors, k):
    gallery = selection_with(tmp_path / "g.csv", gallery_rows, "gallery")
    query = selection_with(tmp_path / "q.csv", query_rows, "query")
    ids = [row[0] for row in gallery_rows]
    qids = [row[0] for row in query_rows]
    return (
        table(vectors, ids, tmp_path / "g"),
        gallery,
        table(query_vectors, qids, tmp_path / "q"),
        query,
        k,
    )


def test_equal_votes_order_by_votes_then_closest_then_class_order(tmp_path: Path) -> None:
    gallery_table, gallery, query_table, query, k = _knn_setup(
        tmp_path,
        [["g1", "beta"], ["g2", "alpha"], ["g3", "gamma"]],
        [["q1"]],
        [[0.9, 0.1], [0.9, 0.2], [0.9, 0.3]],
        [[1.0, 0.0]],
        3,
    )

    result = predict_knn(gallery_table, gallery, query_table, query, requested_k=k)

    candidates = result.predictions[0].candidates
    assert [c.label for c in candidates] == ["beta", "alpha", "gamma"]
    assert all(c.votes == 1 for c in candidates)
    assert candidates[0].closest_similarity > candidates[1].closest_similarity


def test_vote_count_beats_closeness(tmp_path: Path) -> None:
    gallery_table, gallery, query_table, query, k = _knn_setup(
        tmp_path,
        [["g1", "beta"], ["g2", "alpha"], ["g3", "alpha"]],
        [["q1"]],
        [[0.9, 0.1], [0.8, 0.2], [0.7, 0.3]],
        [[1.0, 0.0]],
        3,
    )

    result = predict_knn(gallery_table, gallery, query_table, query, requested_k=k)

    assert result.predictions[0].predicted == "alpha"
    assert result.predictions[0].candidates[0].votes == 2


def test_zero_vote_classes_are_never_padded(tmp_path: Path) -> None:
    gallery_table, gallery, query_table, query, k = _knn_setup(
        tmp_path,
        [["g1", "alpha"], ["g2", "beta"], ["g3", "gamma"]],
        [["q1"]],
        [[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]],
        [[1.0, 0.0]],
        1,
    )

    result = predict_knn(gallery_table, gallery, query_table, query, requested_k=k)

    assert [c.label for c in result.predictions[0].candidates] == ["alpha"]


def test_exact_vote_tie_falls_back_to_stable_class_order(tmp_path: Path) -> None:
    gallery_table, gallery, query_table, query, k = _knn_setup(
        tmp_path,
        [["g1", "gamma"], ["g2", "alpha"]],
        [["q1"]],
        [[1.0, 0.0], [1.0, 0.0]],
        [[1.0, 0.0]],
        2,
    )

    result = predict_knn(gallery_table, gallery, query_table, query, requested_k=k)

    # Same votes and same similarity -> the gallery's first-appearance order wins.
    assert [c.label for c in result.predictions[0].candidates] == ["gamma", "alpha"]


def test_closed_set_protocol_fails_when_a_class_has_no_gallery_row(tmp_path: Path) -> None:
    gallery_table, gallery, query_table, query, k = _knn_setup(
        tmp_path,
        [["g1", "alpha"]],
        [["q1", "delta"]],
        [[1.0, 0.0]],
        [[1.0, 0.0]],
        1,
    )

    with pytest.raises(RankingError, match="closed-set"):
        predict_knn(
            gallery_table,
            gallery,
            query_table,
            query,
            requested_k=k,
            require_closed_set=True,
        )

    # Without the closed-set claim a disjoint query label is legitimate.
    result = predict_knn(gallery_table, gallery, query_table, query, requested_k=k)
    assert result.predictions[0].predicted == "alpha"


def test_knn_records_requested_and_effective_k(tmp_path: Path) -> None:
    gallery_table, gallery, query_table, query, k = _knn_setup(
        tmp_path,
        [["g1", "alpha"], ["g2", "beta"]],
        [["q1"]],
        [[1.0, 0.0], [0.0, 1.0]],
        [[1.0, 0.0]],
        9,
    )

    result = predict_knn(gallery_table, gallery, query_table, query, requested_k=k)

    assert result.requested_k == 9
    assert result.effective_k == 2
    assert len(result.predictions[0].neighbors) == 2


def test_knn_evidence_rows_carry_neighbors_and_candidate_rank(tmp_path: Path) -> None:
    gallery_table, gallery, query_table, query, k = _knn_setup(
        tmp_path,
        [["g1", "alpha"], ["g2", "beta"]],
        [["q1"]],
        [[1.0, 0.0], [0.0, 1.0]],
        [[1.0, 0.0]],
        2,
    )

    result = predict_knn(gallery_table, gallery, query_table, query, requested_k=k)
    rows = result.evidence_rows()

    assert len(rows) == 2
    assert rows[0]["gallery_id"] == "g1"
    assert rows[0]["candidate_rank"] == 1
    assert rows[0]["predicted"] == "alpha"


def test_retrieval_evidence_rows_are_ranked_rows(tmp_path: Path) -> None:
    gallery = selection_with(tmp_path / "g.csv", [["g1", "alpha"], ["g2", "beta"]], "gallery")
    query = selection_with(tmp_path / "q.csv", [["q1"]], "query")
    t = table([[1.0, 0.0], [0.0, 1.0]], ["g1", "g2"], tmp_path / "g")
    q = table([[1.0, 0.0]], ["q1"], tmp_path / "q")

    ranking = rank_gallery(t, gallery, q, query, requested_k=2)

    rows = ranking.evidence_rows()
    assert [row["rank"] for row in rows] == [1, 2]
    assert rows[0]["gallery_id"] == "g1"


def test_gallery_scores_are_max_cosine_per_query(tmp_path: Path) -> None:
    gallery = selection_with(tmp_path / "g.csv", [["g1", "alpha"], ["g2", "beta"]], "gallery")
    query = selection_with(tmp_path / "q.csv", [["q1"]], "query")
    t = table([[1.0, 0.0], [0.0, 1.0]], ["g1", "g2"], tmp_path / "g")
    q = table([[3.0, 0.0]], ["q1"], tmp_path / "q")

    ranking = rank_gallery(t, gallery, q, query, requested_k=2)

    assert gallery_scores(ranking)["q1"] == pytest.approx(1.0)


def test_fixture_gallery_and_query_produce_a_full_ranking(tmp_path: Path, fx) -> None:
    gallery = validate_selection(fx["train"], role="gallery", feature_table=None)
    query = validate_selection(fx["test"], role="query")
    from otuformer.downstream.classify.data import load_feature_table

    table_g = load_feature_table(fx["train_features"])
    table_q = load_feature_table(fx["test_features"])

    ranking = rank_gallery(table_g, gallery, table_q, query, full=True)

    assert len(ranking.queries) == len(query.ids)
    assert ranking.effective_k == len(gallery.ids)
    assert ranking.gallery_ids == gallery.ids