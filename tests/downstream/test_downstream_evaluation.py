"""Offline evaluation of saved downstream artifacts (design §6)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from otuformer.downstream.classify.data import validate_selection
from otuformer.downstream.classify.evaluation import EvaluationError, evaluate_artifact
from tests.support.downstream import write_downstream_fixture


def write_rows(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        if "accepted" in row:
            row.setdefault("method", "max-softmax")
            row.setdefault("policy", "numeric")
            row.setdefault("threshold_policy", json.dumps({"method": "max-softmax", "policy": "numeric", "threshold": 0.5}))
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def truth_selection(tmp_path: Path, rows, role: str = "truth"):
    path = tmp_path / f"{role}.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "label"])
        writer.writerows(rows)
    return validate_selection(path, role=role)


# ------------------------------------------------------------- closed set

def test_closed_set_metrics_and_confusion(tmp_path: Path) -> None:
    truth = truth_selection(
        tmp_path,
        [["a1", "alpha"], ["a2", "alpha"], ["b1", "beta"], ["c1", "gamma"]],
    )
    predictions = write_rows(
        tmp_path / "predictions.csv",
        [
            {"sample_id": "a1", "candidate": "alpha"},
            {"sample_id": "a2", "candidate": "beta"},
            {"sample_id": "b1", "candidate": "beta"},
            {"sample_id": "c1", "candidate": "gamma"},
        ],
    )

    result = evaluate_artifact(predictions, truth=truth)

    metrics = result["metrics"]
    assert metrics["samples"] == 4
    assert metrics["top1_accuracy"] == pytest.approx(0.75)
    # Per-class recall: alpha 1/2, beta 1/1, gamma 1/1 -> mean 5/6
    assert metrics["balanced_accuracy"] == pytest.approx(5 / 6)
    assert result["task"] == "classification"

    rows = {row["label"]: row for row in result["per_class"]}
    assert rows["alpha"]["recall"] == pytest.approx(0.5)
    assert rows["alpha"]["support"] == 2
    assert rows["alpha"]["precision"] == pytest.approx(1.0)

    confusion = {(row["true"], row["predicted"]): row["count"] for row in result["coverage"]}
    assert confusion[("alpha", "beta")] == 1
    assert confusion[("alpha", "alpha")] == 1


@pytest.mark.parametrize("mixed", [False, True])
def test_class_averages_use_only_known_truth(tmp_path: Path, mixed: bool) -> None:
    truth_rows = [["a1", "alpha"], ["a2", "alpha"], ["b1", "beta"], ["c1", "gamma"]]
    guesses = ["alpha", "alpha", "beta", "beta"]
    if mixed:
        truth_rows.append(["u1", "unknown"])
        guesses.append("alpha")
    truth = truth_selection(tmp_path, truth_rows)
    (tmp_path / "summary.json").write_text(json.dumps({"classes": ["beta", "alpha", "gamma", "delta"]}))
    predictions = write_rows(tmp_path / "predictions.csv", [
        {"sample_id": sample_id, "candidate": guess, "top5": guess}
        for (sample_id, _), guess in zip(truth_rows, guesses, strict=True)
    ])
    result = evaluate_artifact(predictions, truth=truth)
    metrics = result["metrics"]
    assert metrics["known_samples"] == 4
    assert metrics["out_of_vocabulary_samples"] == int(mixed)
    assert metrics["known_top1_accuracy"] == metrics["known_top5_accuracy"] == 3 / 4
    assert metrics["top1_accuracy"] == metrics["top5_accuracy"] == 3 / len(truth_rows)
    assert metrics["balanced_accuracy"] == pytest.approx(2 / 3)
    assert metrics["macro_precision"] == pytest.approx(1.5 / 3)
    assert metrics["macro_f1"] == pytest.approx((1 + 2 / 3) / 3)
    assert metrics["weighted_precision"] == pytest.approx(2.5 / 4)
    assert metrics["weighted_recall"] == pytest.approx(3 / 4)
    assert metrics["weighted_f1"] == pytest.approx((2 + 2 / 3) / 4)
    assert metrics["mcc"] == pytest.approx(6 / np.sqrt(80))
    assert [row["label"] for row in result["per_class"]] == ["beta", "alpha", "gamma", "delta"]
    assert result["per_class"][2]["precision"] is None
    assert result["per_class"][2]["f1"] == 0
    assert result["per_class"][3]["support"] == 0


@pytest.mark.parametrize("truth_label, known", [("alpha", True), ("unknown", False)])
def test_mcc_is_unavailable_without_variation(tmp_path, truth_label, known):
    truth = truth_selection(tmp_path, [["a1", truth_label]])
    (tmp_path / "summary.json").write_text(json.dumps({"classes": ["alpha"]}))
    predictions = write_rows(tmp_path / "predictions.csv", [
        {"sample_id": "a1", "candidate": "alpha", "top5": "alpha"},
    ])
    result = evaluate_artifact(predictions, truth=truth)
    assert "mcc" in result["unavailable_metrics"]
    assert "mcc" not in result["metrics"]
    assert result["metrics"]["known_samples"] == int(known)
    if not known:
        assert {"known_top1_accuracy", "known_top5_accuracy", "balanced_accuracy"} <= result["unavailable_metrics"].keys()


def test_a_class_without_test_support_is_unavailable_not_a_miss(tmp_path: Path) -> None:
    truth = truth_selection(tmp_path, [["a1", "alpha"], ["b1", "beta"]])
    predictions = write_rows(
        tmp_path / "predictions.csv",
        [{"sample_id": "a1", "candidate": "alpha"}, {"sample_id": "b1", "candidate": "alpha"}],
    )

    result = evaluate_artifact(predictions, truth=truth)

    # Only the classes present in truth are modeled here, so coverage is complete.
    assert result["metrics"]["balanced_accuracy"] == pytest.approx(0.5)


def test_absent_class_in_truth_is_reported_unavailable(tmp_path: Path) -> None:
    truth_path = tmp_path / "truth.csv"
    with truth_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "label"])
        writer.writerows([["a1", "alpha"], ["b1", "beta"], ["c1", "gamma"]])
    truth = validate_selection(truth_path, role="truth")
    predictions = write_rows(
        tmp_path / "predictions.csv",
        [
            {"sample_id": "a1", "candidate": "alpha"},
            {"sample_id": "b1", "candidate": "alpha"},
            {"sample_id": "c1", "candidate": "alpha"},
        ],
    )
    # The head recorded four classes; ``delta`` simply has no test support.
    (tmp_path / "summary.json").write_text(
        json.dumps({"classes": ["alpha", "beta", "gamma", "delta"]}), encoding="utf-8"
    )

    result = evaluate_artifact(predictions, truth=truth)

    gamma = next(row for row in result["per_class"] if row["label"] == "delta")
    assert gamma["support"] == 0
    assert gamma["recall"] is None
    assert gamma["unavailable"] == "no_test_support"


def test_supported_class_with_no_predictions_contributes_zero_f1(tmp_path: Path) -> None:
    """Macro-F1 must not drop a tested class that the model never predicted."""
    truth = truth_selection(tmp_path, [["a1", "alpha"], ["b1", "beta"]])
    predictions = write_rows(
        tmp_path / "predictions.csv",
        [
            {"sample_id": "a1", "candidate": "alpha"},
            {"sample_id": "b1", "candidate": "alpha"},
        ],
    )

    result = evaluate_artifact(predictions, truth=truth)

    beta = next(row for row in result["per_class"] if row["label"] == "beta")
    assert beta["recall"] == 0.0
    assert beta["precision"] is None
    assert beta["f1"] == 0.0  # F1 = 2/3 and 0, so the macro mean is 1/3
    assert result["metrics"]["macro_f1"] == pytest.approx(1 / 3)


def test_missing_truth_row_is_an_error(tmp_path: Path) -> None:
    truth = truth_selection(tmp_path, [["a1", "alpha"]])
    predictions = write_rows(
        tmp_path / "predictions.csv", [{"sample_id": "zz", "candidate": "alpha"}]
    )

    with pytest.raises(EvaluationError, match="no truth row"):
        evaluate_artifact(predictions, truth=truth)


def test_truth_id_without_a_prediction_is_an_error(tmp_path: Path) -> None:
    """Silently scoring the overlap would drop truth rows from the denominator."""
    truth = truth_selection(tmp_path, [["a1", "alpha"], ["b1", "beta"]])
    predictions = write_rows(
        tmp_path / "predictions.csv", [{"sample_id": "a1", "candidate": "alpha"}]
    )

    with pytest.raises(EvaluationError, match="have no prediction row"):
        evaluate_artifact(predictions, truth=truth)


def test_saved_top5_column_is_scored(tmp_path: Path) -> None:
    truth = truth_selection(tmp_path, [["a1", "alpha"], ["b1", "beta"]])
    predictions = write_rows(
        tmp_path / "predictions.csv",
        [
            {"sample_id": "a1", "candidate": "beta", "top5": "beta|alpha"},
            {"sample_id": "b1", "candidate": "beta", "top5": "beta|alpha"},
        ],
    )

    result = evaluate_artifact(predictions, truth=truth)

    assert result["metrics"]["top5_accuracy"] == 1.0


def test_duplicate_prediction_ids_are_rejected(tmp_path: Path) -> None:
    truth = truth_selection(tmp_path, [["a1", "alpha"]])
    predictions = write_rows(
        tmp_path / "predictions.csv",
        [{"sample_id": "a1", "candidate": "alpha"}, {"sample_id": "a1", "candidate": "beta"}],
    )

    with pytest.raises(EvaluationError, match="repeats id"):
        evaluate_artifact(predictions, truth=truth)


def test_top5_is_unavailable_without_ranked_candidates(tmp_path: Path) -> None:
    truth = truth_selection(tmp_path, [["a1", "alpha"]])
    predictions = write_rows(
        tmp_path / "predictions.csv", [{"sample_id": "a1", "candidate": "alpha"}]
    )

    result = evaluate_artifact(predictions, truth=truth)

    assert "top5" in result["unavailable"]
    assert "top5_accuracy" not in result["metrics"]


# -------------------------------------------------------------- retrieval

def _retrieval_fixture(tmp_path: Path):
    """One query, three relevant gallery rows and one irrelevant row.

    Ranks: r1 (relevant), r2 (relevant), x1 (irrelevant), r3 (relevant).
    """
    gallery = truth_selection(
        tmp_path,
        [["r1", "alpha"], ["r2", "alpha"], ["x1", "beta"], ["r3", "alpha"]],
        role="gallery",
    )
    query = truth_selection(tmp_path, [["q1", "alpha"]], role="query")
    rows = [
        {"query_id": "q1", "rank": 1, "gallery_id": "r1", "similarity": 0.9},
        {"query_id": "q1", "rank": 2, "gallery_id": "r2", "similarity": 0.8},
        {"query_id": "q1", "rank": 3, "gallery_id": "x1", "similarity": 0.7},
        {"query_id": "q1", "rank": 4, "gallery_id": "r3", "similarity": 0.6},
    ]
    ranking = write_rows(tmp_path / "ranking.csv", rows)
    return ranking, query, gallery


def test_hit_recall_and_ap_at_each_saved_depth(tmp_path: Path) -> None:
    ranking, query, gallery = _retrieval_fixture(tmp_path)

    result = evaluate_artifact(ranking, query=query, gallery=gallery)

    metrics = result["metrics"]
    # Relevant set is {r1, r2, r3}: 3 eligible references.
    assert metrics["hit@1"] == pytest.approx(1.0)
    assert metrics["recall@1"] == pytest.approx(1 / 3)
    assert metrics["hit@2"] == pytest.approx(1.0)
    assert metrics["recall@2"] == pytest.approx(2 / 3)
    assert metrics["hit@3"] == pytest.approx(1.0)
    assert metrics["recall@3"] == pytest.approx(2 / 3)
    # AP@2 = (1/1 + 2/2) / min(2, 3) = 1.0
    assert metrics["mAP@2"] == pytest.approx(1.0)
    # AP@4 = (1/1 + 2/2 + 3/4) / min(4, 3) = 2.75 / 3
    assert metrics["mAP@4"] == pytest.approx(2.75 / 3)


def test_complete_ranking_reports_full_map_and_truncated_does_not(tmp_path: Path) -> None:
    ranking, query, gallery = _retrieval_fixture(tmp_path)

    complete = evaluate_artifact(ranking, query=query, gallery=gallery)
    assert "mAP" in complete["metrics"]

    truncated = write_rows(
        tmp_path / "short.csv",
        [
            {"query_id": "q1", "rank": 1, "gallery_id": "r1", "similarity": 0.9},
            {"query_id": "q1", "rank": 2, "gallery_id": "r2", "similarity": 0.8},
        ],
    )
    result = evaluate_artifact(truncated, query=query, gallery=gallery)

    assert "mAP" in result["unavailable"]
    assert "mAP" not in result["metrics"]


def test_a_repeated_gallery_id_cannot_inflate_recall(tmp_path: Path) -> None:
    ranking, query, gallery = _retrieval_fixture(tmp_path)
    repeated = write_rows(
        tmp_path / "repeated.csv",
        [
            {"query_id": "q1", "rank": 1, "gallery_id": "r1", "similarity": 0.9},
            {"query_id": "q1", "rank": 2, "gallery_id": "r1", "similarity": 0.8},
        ],
    )

    with pytest.raises(EvaluationError, match="more than once"):
        evaluate_artifact(repeated, query=query, gallery=gallery)


def test_uneven_query_depths_cannot_report_complete_map(tmp_path: Path) -> None:
    """One query reaching the deepest rank does not make the artifact complete."""
    gallery = truth_selection(
        tmp_path, [["r1", "alpha"], ["x1", "beta"]], role="gallery"
    )
    query = truth_selection(
        tmp_path, [["q1", "alpha"], ["q2", "alpha"]], role="query"
    )
    ranking = write_rows(
        tmp_path / "ranking.csv",
        [
            {"query_id": "q1", "rank": 1, "gallery_id": "r1", "similarity": 0.9},
            {"query_id": "q1", "rank": 2, "gallery_id": "x1", "similarity": 0.8},
            {"query_id": "q2", "rank": 1, "gallery_id": "r1", "similarity": 0.9},
        ],
    )

    result = evaluate_artifact(ranking, query=query, gallery=gallery)

    assert "mAP" in result["unavailable"]
    assert "mAP" not in result["metrics"]
    assert "hit@1" in result["metrics"]


def test_missing_query_rows_are_an_error(tmp_path: Path) -> None:
    gallery = truth_selection(
        tmp_path, [["r1", "alpha"], ["x1", "beta"]], role="gallery"
    )
    query = truth_selection(
        tmp_path, [["q1", "alpha"], ["q2", "alpha"]], role="query"
    )
    ranking = write_rows(
        tmp_path / "ranking.csv",
        [
            {"query_id": "q1", "rank": 1, "gallery_id": "r1", "similarity": 0.9},
            {"query_id": "q1", "rank": 2, "gallery_id": "x1", "similarity": 0.8},
        ],
    )

    with pytest.raises(EvaluationError, match="no rows for"):
        evaluate_artifact(ranking, query=query, gallery=gallery)


def test_rank_gap_is_rejected(tmp_path: Path) -> None:
    ranking, query, gallery = _retrieval_fixture(tmp_path)
    gapped = write_rows(
        tmp_path / "gapped.csv",
        [
            {"query_id": "q1", "rank": 1, "gallery_id": "r1", "similarity": 0.9},
            {"query_id": "q1", "rank": 3, "gallery_id": "r2", "similarity": 0.8},
        ],
    )

    with pytest.raises(EvaluationError, match="rank gap"):
        evaluate_artifact(gapped, query=query, gallery=gallery)


def test_query_without_a_relevant_reference_is_counted_separately(tmp_path: Path) -> None:
    gallery = truth_selection(tmp_path, [["r1", "alpha"]], role="gallery")
    query = truth_selection(
        tmp_path, [["q1", "alpha"], ["q2", "delta"]], role="query"
    )
    ranking = write_rows(
        tmp_path / "ranking.csv",
        [
            {"query_id": "q1", "rank": 1, "gallery_id": "r1", "similarity": 0.9},
            {"query_id": "q2", "rank": 1, "gallery_id": "r1", "similarity": 0.4},
        ],
    )

    result = evaluate_artifact(ranking, query=query, gallery=gallery)

    assert result["metrics"]["queries_without_relevant_reference"] == 1
    # The one scored query still has a hit; the unavailable one is not a zero.
    assert result["metrics"]["hit@1"] == pytest.approx(1.0)


def test_species_equal_means_are_reported_with_support(tmp_path: Path) -> None:
    gallery = truth_selection(
        tmp_path,
        [["a1", "alpha"], ["b1", "beta"]],
        role="gallery",
    )
    query = truth_selection(
        tmp_path, [["qa", "alpha"], ["qb1", "beta"], ["qb2", "beta"]], role="query"
    )
    ranking = write_rows(
        tmp_path / "ranking.csv",
        [
            {"query_id": "qa", "rank": 1, "gallery_id": "a1", "similarity": 0.9},
            {"query_id": "qa", "rank": 2, "gallery_id": "b1", "similarity": 0.1},
            {"query_id": "qb1", "rank": 1, "gallery_id": "b1", "similarity": 0.9},
            {"query_id": "qb1", "rank": 2, "gallery_id": "a1", "similarity": 0.1},
            {"query_id": "qb2", "rank": 1, "gallery_id": "a1", "similarity": 0.9},
            {"query_id": "qb2", "rank": 2, "gallery_id": "b1", "similarity": 0.1},
        ],
    )

    result = evaluate_artifact(ranking, query=query, gallery=gallery)

    # query-weighted hit@1 = 2/3, species-equal = mean(1.0, 0.5) = 0.75
    assert result["metrics"]["query_weighted_hit@1"] == pytest.approx(2 / 3)
    assert result["metrics"]["species_equal_hit@1"] == pytest.approx(0.75)
    species = {row["label"]: row for row in result["per_species"]}
    assert species["beta"]["queries"] == 2
    # qb1 hits at rank 1 (AP 1.0); qb2 hits at rank 2 (AP 0.5).
    assert species["beta"]["mean_ap"] == pytest.approx((1.0 + 0.5) / 2)


def test_ranking_evaluation_requires_gallery_and_query(tmp_path: Path) -> None:
    ranking, query, _gallery = _retrieval_fixture(tmp_path)

    with pytest.raises(EvaluationError, match="gallery-data"):
        evaluate_artifact(ranking, query=query)


def test_ranking_unknown_query_id_is_rejected(tmp_path: Path) -> None:
    ranking, query, gallery = _retrieval_fixture(tmp_path)
    bad = write_rows(
        tmp_path / "bad.csv",
        [{"query_id": "ghost", "rank": 1, "gallery_id": "r1", "similarity": 0.9}],
    )

    with pytest.raises(EvaluationError, match="absent from the query selection"):
        evaluate_artifact(bad, query=query, gallery=gallery)


# ---------------------------------------------------------------- knn

def test_knn_is_scored_as_classification_with_candidate_coverage(tmp_path: Path) -> None:
    gallery = truth_selection(
        tmp_path, [["g1", "alpha"], ["g2", "beta"], ["g3", "gamma"]], role="gallery"
    )
    query = truth_selection(
        tmp_path, [["q1", "alpha"], ["q2", "beta"]], role="query"
    )
    predictions = write_rows(
        tmp_path / "predictions.csv",
        [
            {"sample_id": "q1", "predicted": "alpha", "candidates": 3},
            {"sample_id": "q2", "predicted": "alpha", "candidates": 2},
        ],
    )

    result = evaluate_artifact(predictions, query=query, gallery=gallery)

    assert result["task"] == "knn"
    assert result["metrics"]["top1_accuracy"] == pytest.approx(0.5)
    assert result["metrics"]["queries_with_five_candidates"] == 0


@pytest.mark.parametrize("summary", [None, b"not json", json.dumps({"classes": []}).encode()])
def test_missing_class_inventory_does_not_treat_unknown_truth_as_known(tmp_path: Path, summary) -> None:
    truth = truth_selection(tmp_path, [["k1", "alpha"], ["u1", "novel"]])
    if summary is not None:
        (tmp_path / "summary.json").write_bytes(summary)
    predictions = write_rows(tmp_path / "predictions.csv", [
        {"sample_id": "k1", "candidate": "alpha", "accepted": True, "max_softmax": 0.9},
        {"sample_id": "u1", "candidate": "novel", "accepted": True, "max_softmax": 0.8},
    ])
    result = evaluate_artifact(predictions, truth=truth)
    assert "known_samples" not in result["metrics"]
    assert "out_of_vocabulary_samples" not in result["metrics"]
    assert result["unavailable_metrics"]["known_top1_accuracy"]
    assert result["unavailable_metrics"]["unknown_false_acceptance"]
    assert "balanced_accuracy" not in result["metrics"]


def test_evaluator_uses_completed_provenance_class_order_as_fallback(tmp_path: Path) -> None:
    truth = truth_selection(tmp_path, [["k1", "alpha"], ["u1", "novel"]])
    (tmp_path / "summary.json").write_text("{bad", encoding="utf-8")
    (tmp_path / "run_provenance.json").write_text(json.dumps({
        "status": "completed",
        "task_head": {"class_order": ["alpha", "beta"], "identity": {"head_sha256": "h1"}},
    }), encoding="utf-8")
    predictions = write_rows(tmp_path / "predictions.csv", [
        {"sample_id": "k1", "candidate": "alpha"},
        {"sample_id": "u1", "candidate": "alpha"},
    ])

    result = evaluate_artifact(predictions, truth=truth)

    assert result["metrics"]["known_samples"] == 1
    assert result["metrics"]["out_of_vocabulary_samples"] == 1


def test_knn_duplicate_prediction_ids_are_rejected(tmp_path: Path) -> None:
    gallery = truth_selection(tmp_path, [["g1", "alpha"], ["g2", "beta"]], role="gallery")
    query = truth_selection(tmp_path, [["q1", "alpha"], ["q2", "beta"]], role="query")
    predictions = write_rows(tmp_path / "predictions.csv", [
        {"sample_id": "q1", "predicted": "alpha"},
        {"sample_id": "q1", "predicted": "alpha"},
        {"sample_id": "q2", "predicted": "alpha"},
    ])
    with pytest.raises(EvaluationError, match="repeats id"):
        evaluate_artifact(predictions, query=query, gallery=gallery)


# ------------------------------------------------------------ rejection

def test_rejection_metrics_report_both_populations(tmp_path: Path) -> None:
    truth_path = tmp_path / "truth.csv"
    with truth_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "label"])
        writer.writerows(
            [
                ["k1", "alpha"],
                ["k2", "alpha"],
                ["k3", "alpha"],
                ["u1", "delta"],
                ["u2", "delta"],
            ]
        )
    truth = validate_selection(truth_path, role="truth")
    (tmp_path / "summary.json").write_text(
        json.dumps({"classes": ["alpha", "beta"]}), encoding="utf-8"
    )
    predictions = write_rows(
        tmp_path / "predictions.csv",
        [
            {"sample_id": "k1", "candidate": "alpha", "accepted": True, "max_softmax": 0.9},
            {"sample_id": "k2", "candidate": "alpha", "accepted": False, "max_softmax": 0.3},
            {"sample_id": "k3", "candidate": "beta", "accepted": True, "max_softmax": 0.8},
            {"sample_id": "u1", "candidate": "alpha", "accepted": True, "max_softmax": 0.7},
            {"sample_id": "u2", "candidate": "alpha", "accepted": False, "max_softmax": 0.2},
        ],
    )

    result = evaluate_artifact(predictions, truth=truth)

    metrics = result["metrics"]
    # ``delta`` rows are the unknown population: they are outside the recorded
    # known universe, so they feed false acceptance rather than false rejection.
    assert metrics["known_false_rejection"] == pytest.approx(1 / 3)
    assert metrics["correct_known_acceptance"] == pytest.approx(1 / 3)
    assert metrics["unknown_false_acceptance"] == pytest.approx(0.5)
    assert metrics["species_equal_unknown_false_acceptance"] == pytest.approx(0.5)
    assert metrics["auroc_max_softmax"] == pytest.approx(5 / 6)
    assert metrics["known_top1_accuracy"] == pytest.approx(2 / 3)
    counts = {(row["true"], row["predicted"]): row["count"] for row in result["coverage"]}
    assert counts[("alpha", "alpha")] == 2  # Includes the rejected correct candidate.
    assert sum(counts.values()) == 3


def test_rejection_without_summary_uses_provenance_class_order(tmp_path: Path) -> None:
    truth = truth_selection(tmp_path, [["a", "A"], ["n", "NOVEL"]])
    predictions = tmp_path / "predictions.csv"
    write_rows(predictions, [
        {"sample_id": "a", "candidate": "A", "accepted": True, "final_label": "A", "max_softmax": 0.9},
        {"sample_id": "n", "candidate": "A", "accepted": True, "final_label": "A", "max_softmax": 0.8},
    ])
    (tmp_path / "run_provenance.json").write_text(json.dumps({
        "status": "completed", "task_head": {"class_order": ["A", "B"]}
    }), encoding="utf-8")
    result = evaluate_artifact(predictions, truth=truth)
    assert result["metrics"]["known_samples"] == 1
    assert result["metrics"]["out_of_vocabulary_samples"] == 1
    assert result["metrics"]["known_top1_accuracy"] == 1.0


def test_rejection_without_unknown_truth_is_unavailable(tmp_path: Path) -> None:
    truth = truth_selection(tmp_path, [["k1", "alpha"], ["k2", "beta"]])
    predictions = write_rows(
        tmp_path / "predictions.csv",
        [
            {"sample_id": "k1", "candidate": "alpha", "accepted": True, "max_softmax": 0.9},
            {"sample_id": "k2", "candidate": "beta", "accepted": False, "max_softmax": 0.2},
        ],
    )

    result = evaluate_artifact(predictions, truth=truth)

    assert "known_false_rejection" not in result["metrics"]
    assert "trustworthy modeled class inventory" in result["unavailable_metrics"]["known_false_rejection"]
    assert "known_samples" in result["unavailable_metrics"]
    assert "out_of_vocabulary_samples" in result["unavailable_metrics"]
    assert "auroc_max_softmax" in result["unavailable_metrics"]
    reasons = {result["unavailable_metrics"][name] for name in (
        "known_samples", "out_of_vocabulary_samples", "known_false_rejection",
        "correct_known_acceptance", "unknown_false_acceptance", "auroc_max_softmax",
    )}
    assert reasons == {"the artifact has no trustworthy modeled class inventory"}
    assert "trustworthy modeled class inventory" in result["unavailable"]["auroc"]


def test_unknown_artifact_kind_is_rejected(tmp_path: Path) -> None:
    path = write_rows(tmp_path / "x.csv", [{"something": "else"}])

    with pytest.raises(EvaluationError, match="cannot identify"):
        evaluate_artifact(path, truth=None)


def test_evaluation_reads_a_directory_artifact(tmp_path: Path) -> None:
    truth = truth_selection(tmp_path, [["a1", "alpha"]])
    artifact_dir = tmp_path / "run"
    write_rows(
        artifact_dir / "predictions.csv",
        [{"sample_id": "a1", "candidate": "alpha"}],
    )

    result = evaluate_artifact(artifact_dir, truth=truth)

    assert result["metrics"]["top1_accuracy"] == pytest.approx(1.0)

def test_a_closed_set_artifact_is_not_scored_as_a_rejection_artifact(tmp_path: Path) -> None:
    """A no-rejection run must not report rejection metrics it never produced."""
    truth = truth_selection(tmp_path, [["a1", "alpha"], ["b1", "beta"]])
    predictions = write_rows(
        tmp_path / "predictions.csv",
        [
            {"sample_id": "a1", "candidate": "alpha", "final_label": "alpha"},
            {"sample_id": "b1", "candidate": "beta", "final_label": "beta"},
        ],
    )

    result = evaluate_artifact(predictions, truth=truth)

    assert result["task"] == "classification"
    assert "known_false_rejection" not in result["metrics"]


def test_rejection_artifact_with_a_decision_column_is_scored_as_rejection(tmp_path: Path) -> None:
    truth = truth_selection(tmp_path, [["a1", "alpha"]])
    (tmp_path / "summary.json").write_text(
        json.dumps({"classes": ["alpha"]}), encoding="utf-8"
    )
    predictions = write_rows(
        tmp_path / "predictions.csv",
        [
            {
                "sample_id": "a1",
                "candidate": "alpha",
                "final_label": "alpha",
                "accepted": True,
                "method": "max-softmax",
                "max_softmax": 0.9,
            }
        ],
    )

    result = evaluate_artifact(predictions, truth=truth)

    assert result["task"] == "classification_with_rejection"
    assert "known_false_rejection" in result["metrics"]
