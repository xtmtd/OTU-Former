"""Offline evaluators for saved downstream artifacts (design §6).

The evaluator reads saved rows and never loads a model, a feature table or an
image. Every unavailable measure carries a reason; nothing unavailable becomes a
zero, and no two rejection methods are ever pooled into one result.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

PREDICTION_KINDS = ("closed_set", "with_rejection", "ranking", "knn")


class EvaluationError(ValueError):
    """A saved artifact that cannot be joined or scored without guessing."""


@dataclass(frozen=True)
class ClassMetric:
    label: str
    support: int
    precision: float | None
    recall: float | None
    f1: float | None
    unavailable: str | None = None


@dataclass(frozen=True)
class RuleCoverage:
    label: str
    matched: int
    total: int


@dataclass(frozen=True)
class Evaluation:
    task: str
    metrics: dict[str, Any]
    per_class: list[dict[str, Any]] = field(default_factory=list)
    per_species: list[dict[str, Any]] = field(default_factory=list)
    unavailable: dict[str, str] = field(default_factory=dict)
    coverage: list[dict[str, Any]] = field(default_factory=list)
    #: Applicable aggregate metrics keyed by the name they would carry.
    unavailable_metrics: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "metrics": self.metrics,
            "per_class": self.per_class,
            "per_species": self.per_species,
            "unavailable": self.unavailable,
            "coverage": self.coverage,
            "unavailable_metrics": self.unavailable_metrics,
        }


# ------------------------------------------------------------------ reading


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("rows") if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            raise EvaluationError(f"{path} does not hold a row list")
        return list(rows[0].keys()) if rows else [], [dict(row) for row in rows]
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = [dict(row) for row in reader]
            return list(reader.fieldnames or []), rows
    except OSError as exc:
        raise EvaluationError(f"cannot read {path}: {exc}") from exc


def _unique_ids(rows: Sequence[Mapping[str, Any]], key: str, source: str) -> list[str]:
    ids = [str(row.get(key, "")).strip() for row in rows]
    blanks = sum(1 for sample_id in ids if not sample_id)
    if blanks:
        raise EvaluationError(f"{source} has {blanks} row(s) without a {key!r} value")
    duplicated = sorted({sample_id for sample_id in ids if ids.count(sample_id) > 1})
    if duplicated:
        raise EvaluationError(
            f"{source} repeats id(s): {', '.join(duplicated[:3])}; a join needs one "
            "row per sample"
        )
    return ids


def _detect_kind(header: Sequence[str]) -> str:
    columns = set(header)
    if {"query_id", "gallery_id", "rank"} <= columns:
        return "knn" if "predicted" in columns else "ranking"
    if {"sample_id", "predicted"} <= columns and "candidate" not in columns:
        # A kNN prediction row: one predicted class per query, plus the count of
        # ranked candidates. Its neighbour evidence lives in ``evidence.csv``.
        return "knn"
    if "accepted" in columns:
        return "with_rejection"
    if {"sample_id", "candidate"} <= columns:
        return "closed_set"
    raise EvaluationError(
        "cannot identify the saved artifact kind from its columns: "
        + ", ".join(sorted(columns))
    )


# ------------------------------------------------------------ classification


def _class_rows(
    truth_labels: Sequence[str], predicted_labels: Sequence[str], modeled: Sequence[str]
) -> tuple[list[ClassMetric], dict[str, Any]]:
    rows: list[ClassMetric] = []
    unavailable: dict[str, str] = {}
    for label in modeled:
        support = sum(1 for value in truth_labels if value == label)
        predicted = sum(1 for value in predicted_labels if value == label)
        hits = sum(
            1
            for actual, guess in zip(truth_labels, predicted_labels)
            if actual == label and guess == label
        )
        if support == 0:
            rows.append(
                ClassMetric(label, 0, None, None, None, unavailable="no_test_support")
            )
            unavailable[f"recall:{label}"] = "no test support for this class"
            continue
        recall = hits / support
        if predicted == 0:
            # A supported class that is never predicted always misses: F1 is 0,
            # not undefined, or macro-F1 would silently drop it.
            rows.append(ClassMetric(label, support, None, recall, 0.0))
            continue
        precision = hits / predicted
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision and recall and (precision + recall)
            else (0.0 if precision is not None else None)
        )
        rows.append(ClassMetric(label, support, precision, recall, f1))
    return rows, unavailable


def _confusion(
    truth_labels: Sequence[str], predicted_labels: Sequence[str], modeled: Sequence[str]
) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str], int] = {}
    for actual, guess in zip(truth_labels, predicted_labels):
        counts[(actual, guess)] = counts.get((actual, guess), 0) + 1
    return [
        {"true": actual, "predicted": guess, "count": counts.get((actual, guess), 0)}
        for actual in modeled
        for guess in modeled
    ]


def _top5(
    rows: Sequence[Mapping[str, Any]], truth: Mapping[str, str], candidate_lists: Sequence[Sequence[str]] | None
) -> tuple[int | None, str | None]:
    if candidate_lists is None:
        return None, "the saved artifact carries no ranked candidates"
    hits = 0
    for row, candidates in zip(rows, candidate_lists):
        sample_id = str(row["sample_id"])
        if truth[sample_id] in candidates[:5]:
            hits += 1
    return hits, None


def _classification_result(task, rows, truth, guessed, modeled, predictions) -> Evaluation:
    actual = [truth[str(row["sample_id"])] for row in rows]
    universe = set(modeled)
    known_pairs = [(label, guess) for label, guess in zip(actual, guessed, strict=True) if label in universe]
    known_truth = [label for label, _ in known_pairs]
    known_guesses = [guess for _, guess in known_pairs]
    known = len(known_truth)
    hits = sum(label == guess for label, guess in known_pairs)
    class_rows, unavailable = _class_rows(known_truth, known_guesses, modeled)
    metrics = {
        "samples": len(rows),
        "top1_accuracy": hits / len(rows),
        "known_samples": known,
        "out_of_vocabulary_samples": len(rows) - known,
    }
    unavailable_metrics = {}
    if known:
        supported = [row for row in class_rows if row.support]
        metrics["known_top1_accuracy"] = hits / known
        for name, attribute, weighted in (
            ("balanced_accuracy", "recall", False),
            ("macro_precision", "precision", False),
            ("macro_f1", "f1", False),
            ("weighted_precision", "precision", True),
            ("weighted_recall", "recall", True),
            ("weighted_f1", "f1", True),
        ):
            metrics[name] = sum((getattr(row, attribute) or 0.0) * (row.support if weighted else 1)
                                for row in supported) / (known if weighted else len(supported))
    else:
        unavailable_metrics.update(dict.fromkeys((
            "known_top1_accuracy", "balanced_accuracy", "macro_precision", "macro_f1",
            "weighted_precision", "weighted_recall", "weighted_f1",
        ), "no known truth samples"))

    truth_counts = Counter(known_truth)
    guess_counts = Counter(known_guesses)
    denominator = (known**2 - sum(n**2 for n in truth_counts.values())) * (
        known**2 - sum(n**2 for n in guess_counts.values())
    )
    if denominator:
        expected = sum(count * guess_counts[label] for label, count in truth_counts.items())
        metrics["mcc"] = (hits * known - expected) / math.sqrt(denominator)
    else:
        unavailable_metrics["mcc"] = "MCC needs variation in known truth and predictions"

    candidates = _candidate_lists(predictions, rows)
    top5, reason = _top5(rows, truth, candidates)
    if top5 is None:
        unavailable["top5"] = reason or "unavailable"
        unavailable_metrics["top5_accuracy"] = unavailable["top5"]
        unavailable_metrics["known_top5_accuracy"] = unavailable["top5"]
    else:
        metrics["top5_accuracy"] = top5 / len(rows)
        if known:
            metrics["known_top5_accuracy"] = sum(
                label in ranked[:5] for label, ranked in zip(actual, candidates, strict=True) if label in universe
            ) / known
        else:
            unavailable_metrics["known_top5_accuracy"] = "no known truth samples"

    return Evaluation(task, metrics, per_class=[asdict(row) for row in class_rows],
                      unavailable=unavailable, coverage=_confusion(known_truth, known_guesses, modeled),
                      unavailable_metrics=unavailable_metrics)


def _recorded_classes(prediction_path: Path) -> list[str] | None:
    """The class order an operation recorded beside its predictions."""
    summary = prediction_path.parent / "summary.json"
    try:
        payload = json.loads(summary.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = {}
    classes = payload.get("classes")
    if isinstance(classes, list) and classes and all(isinstance(item, str) and item for item in classes):
        return classes
    record_path = prediction_path.parent / "run_provenance.json"
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if record.get("status") != "completed":
        return None
    task_head = record.get("task_head") or {}
    inventory = task_head.get("class_order")
    if not isinstance(inventory, list) or not inventory or not all(isinstance(item, str) and item for item in inventory):
        return None
    recorded_identity = task_head.get("identity")
    summary_identity = payload.get("head_identity")
    if summary_identity is not None and recorded_identity != summary_identity:
        return None
    return inventory


def _candidate_lists(
    prediction_path: Path, rows: Sequence[Mapping[str, Any]]
) -> list[list[str]] | None:
    """Ranked candidate labels per prediction row, when the artifact saved them."""
    columns = set(rows[0].keys()) if rows else set()
    for column in ("top5", "candidate_labels"):
        if column in columns:
            lists = [
                [part for part in str(row.get(column) or "").split("|") if part][:5]
                for row in rows
            ]
            return lists if all(lists) else None
    # kNN also keeps its neighbour evidence in a sibling ``evidence.csv``.
    evidence = prediction_path.parent / "evidence.csv"
    if not evidence.is_file():
        return None
    header, evidence_rows = _read_csv(evidence)
    if "candidate_rank" not in header:
        return None
    ordered: dict[str, list[tuple[int, str]]] = {}
    for row in evidence_rows:
        rank = row.get("candidate_rank") or ""
        if rank == "":
            continue
        ordered.setdefault(str(row["query_id"]), []).append((int(rank), str(row["label"])))
    lists = [
        [label for _, label in sorted(ordered.get(str(row["sample_id"]), []))][:5]
        for row in rows
    ]
    return lists if all(lists) else None


# ---------------------------------------------------------------- retrieval


def _ranking_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[tuple[int, str, float]]]:
    per_query: dict[str, list[tuple[int, str, float]]] = {}
    for row in rows:
        query = str(row["query_id"])
        per_query.setdefault(query, []).append(
            (int(row["rank"]), str(row["gallery_id"]), float(row["similarity"]))
        )
    for query, ranked in per_query.items():
        ranks = [rank for rank, _, _ in ranked]
        if ranks != sorted(ranks):
            raise EvaluationError(f"query {query!r} has out-of-order ranks")
        if len(set(ranks)) != len(ranks):
            raise EvaluationError(f"query {query!r} repeats a rank")
        gallery_ids = [gallery_id for _, gallery_id, _ in ranked]
        if len(set(gallery_ids)) != len(gallery_ids):
            repeated = sorted(
                {gallery_id for gallery_id in gallery_ids if gallery_ids.count(gallery_id) > 1}
            )
            raise EvaluationError(
                f"query {query!r} ranks gallery id(s) more than once: "
                + ", ".join(repeated[:3])
                + "; a reference is one gallery row"
            )
        expected = list(range(1, len(ranks) + 1))
        if ranks != expected:
            missing = sorted(set(expected) - set(ranks))
            raise EvaluationError(
                f"query {query!r} has a rank gap: ranks must be contiguous from 1 "
                f"(missing: {', '.join(str(value) for value in missing[:3])})"
            )
    return per_query


def _eligible_relevant(
    query_id: str,
    truth: Mapping[str, str],
    gallery_labels: Mapping[str, str],
    gallery_ids: Sequence[str],
) -> list[str]:
    label = truth[query_id]
    return [gid for gid in gallery_ids if gallery_labels.get(gid) == label and gid != query_id]


def _retrieval_metrics(
    per_query: Mapping[str, list[tuple[int, str, float]]],
    truth: Mapping[str, str],
    gallery_labels: Mapping[str, str],
    gallery_ids: Sequence[str],
    *,
    depths: Sequence[int],
    complete: bool,
) -> tuple[
    dict[str, Any], dict[str, str], dict[str, str], dict[str, list[dict[str, Any]]]
]:
    metrics: dict[str, Any] = {}
    unavailable: dict[str, str] = {}
    unavailable_metrics: dict[str, str] = {}
    per_species: dict[str, list[dict[str, Any]]] = {}
    no_relevant = [query for query in per_query if not _eligible_relevant(query, truth, gallery_labels, gallery_ids)]
    if no_relevant:
        metrics["queries_without_relevant_reference"] = len(no_relevant)
        unavailable["ranking"] = (
            f"{len(no_relevant)} query/queries have no eligible relevant gallery "
            "reference; their ranking measures are unavailable"
        )
    scored = [query for query in per_query if query not in no_relevant]
    if not scored:
        reason = "no query has an eligible relevant reference"
        unavailable["hit_at_k"] = reason
        for depth in depths:
            for name in (f"hit@{depth}", f"recall@{depth}", f"mAP@{depth}"):
                unavailable_metrics[name] = reason
        if complete:
            unavailable_metrics["mAP"] = reason
        return metrics, unavailable, unavailable_metrics, per_species

    known_depth = min(len(ranked) for ranked in per_query.values())
    for depth in depths:
        if depth > known_depth:
            reason = f"the saved ranking depth is {known_depth}; {depth} cannot be scored"
            unavailable[f"hit@{depth}"] = reason
            for name in (f"hit@{depth}", f"recall@{depth}", f"mAP@{depth}"):
                unavailable_metrics[name] = reason
            continue
        hits: list[float] = []
        recalls: list[float] = []
        average_precisions: list[float] = []
        depth_species: dict[str, list[dict[str, Any]]] = {}
        for query in scored:
            relevant = set(_eligible_relevant(query, truth, gallery_labels, gallery_ids))
            top = [gid for _, gid, _ in sorted(per_query[query])][:depth]
            found = [1 if gid in relevant else 0 for gid in top]
            hits.append(1.0 if any(found) else 0.0)
            recalls.append(sum(found) / len(relevant))
            running = 0
            precisions = []
            for position, hit in enumerate(found, start=1):
                running += hit
                if hit:
                    precisions.append(running / position)
            denominator = min(depth, len(relevant))
            average_precisions.append(sum(precisions) / denominator if denominator else 0.0)
            depth_species.setdefault(truth[query], []).append(
                {
                    "query": query,
                    "hit": bool(any(found)),
                    "recall": sum(found) / len(relevant),
                    "ap": average_precisions[-1],
                }
            )
        metrics[f"hit@{depth}"] = float(np.mean(hits))
        metrics[f"recall@{depth}"] = float(np.mean(recalls))
        metrics[f"mAP@{depth}"] = float(np.mean(average_precisions))
        metrics[f"query_weighted_hit@{depth}"] = float(np.mean(hits))
        metrics[f"species_equal_hit@{depth}"] = float(
            np.mean([np.mean([entry["hit"] for entry in entries]) for entries in depth_species.values()])
        )
        metrics[f"species_equal_mAP@{depth}"] = float(
            np.mean([np.mean([entry["ap"] for entry in entries]) for entries in depth_species.values()])
        )
        # ``per_species`` keeps the deepest scored depth only: one row per species.
        per_species = depth_species
    if complete:
        metrics["mAP"] = metrics.get(f"mAP@{known_depth}")
    else:
        reason = (
            "complete mAP needs every query ranked through the whole gallery; "
            "the saved artifact is truncated or uneven"
        )
        unavailable["mAP"] = reason
        unavailable_metrics["mAP"] = reason
    return metrics, unavailable, unavailable_metrics, per_species


# ---------------------------------------------------------------- rejection


def _auroc(scores: Sequence[float], is_known: Sequence[bool]) -> float | None:
    positives = [s for s, k in zip(scores, is_known) if k]
    negatives = [s for s, k in zip(scores, is_known) if not k]
    if not positives or not negatives:
        return None
    greater = 0
    ties = 0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                greater += 1
            elif positive == negative:
                ties += 1
    return (greater + 0.5 * ties) / (len(positives) * len(negatives))


def _rejection_metrics(
    rows: Sequence[Mapping[str, Any]],
    truth: Mapping[str, str],
    known_universe: set[str] | None,
) -> tuple[
    dict[str, Any], dict[str, str], dict[str, str], dict[str, list[dict[str, Any]]]
]:
    metrics: dict[str, Any] = {}
    unavailable: dict[str, str] = {}
    unavailable_metrics: dict[str, str] = {}
    per_species: dict[str, list[dict[str, Any]]] = {}

    def accepted(row) -> bool:
        return str(row.get("accepted", "")).lower() in ("true", "1", "yes")

    known_rows = []
    unknown_rows = []
    for row in rows:
        sample_id = str(row["sample_id"])
        label = truth.get(sample_id)
        if label is None:
            raise EvaluationError(
                f"the truth selection has no row for prediction id {sample_id!r}"
            )
        if known_universe is not None and label not in known_universe:
            unknown_rows.append((row, label))
        else:
            known_rows.append((row, label))

    if not unknown_rows:
        reason = "no unknown truth supplied; unknown-dependent values are unavailable"
        unavailable["unknown_false_acceptance"] = reason
        for key in ("sample_weighted_unknown_false_acceptance", "species_equal_unknown_false_acceptance", "auroc"):
            unavailable[key] = "no unknown truth supplied"
        unavailable_metrics["unknown_false_acceptance"] = reason
        unavailable_metrics["species_equal_unknown_false_acceptance"] = reason
        for score_name in ("max_softmax", "gallery_cosine"):
            if any(score_name in row for row in rows):
                unavailable_metrics[f"auroc_{score_name}"] = reason
    else:
        accepted_unknown = sum(1 for row, _ in unknown_rows if accepted(row))
        metrics["unknown_false_acceptance"] = accepted_unknown / len(unknown_rows)
        per_label: dict[str, list[bool]] = {}
        for row, label in unknown_rows:
            per_label.setdefault(label, []).append(accepted(row))
        species_rates = [
            {"label": label, "accepted": sum(values), "total": len(values)}
            for label, values in sorted(per_label.items())
        ]
        metrics["species_equal_unknown_false_acceptance"] = float(
            np.mean([item["accepted"] / item["total"] for item in species_rates])
        )
        per_species["unknown"] = species_rates
        for score_name in ("max_softmax", "gallery_cosine"):
            if not any(score_name in row for row in rows):
                continue
            scored = [
                (float(row[score_name]), label)
                for row, label in known_rows + unknown_rows
                if row.get(score_name) not in (None, "")
            ]
            if len(scored) != len(known_rows) + len(unknown_rows):
                continue
            value = _auroc(
                [score for score, _ in scored],
                [label in (known_universe or set()) for _, label in scored],
            )
            if value is None:
                reason = "AUROC needs both a known and an unknown population"
                unavailable[f"auroc:{score_name}"] = reason
                unavailable_metrics[f"auroc_{score_name}"] = reason
            else:
                metrics[f"auroc_{score_name}"] = value

    if known_rows:
        rejected_known = sum(1 for row, _ in known_rows if not accepted(row))
        correct_accepted = sum(
            1
            for row, label in known_rows
            if accepted(row) and str(row.get("candidate")) == label
        )
        metrics["known_false_rejection"] = rejected_known / len(known_rows)
        metrics["correct_known_acceptance"] = correct_accepted / len(known_rows)
    else:
        unavailable["known_false_rejection"] = "no known truth supplied"
        unavailable_metrics["known_false_rejection"] = "no known truth supplied"
        unavailable_metrics["correct_known_acceptance"] = "no known truth supplied"
    return metrics, unavailable, unavailable_metrics, per_species


# ------------------------------------------------------------------- entry


def resolve_prediction_path(predictions: Path) -> Path:
    """Resolve the actual saved CSV consumed by directory-mode evaluation."""
    predictions = Path(predictions)
    if predictions.is_dir():
        candidate = predictions / "predictions.csv"
        if not candidate.is_file():
            candidate = predictions / "ranking.csv"
        return candidate
    return predictions


def evaluate_artifact(
    predictions: Path,
    *,
    truth=None,
    query=None,
    gallery=None,
) -> dict[str, Any]:
    """Score one saved artifact against its truth, without any inference."""
    predictions = resolve_prediction_path(predictions)
    if not predictions.is_file():
        raise EvaluationError(f"saved artifact not found: {predictions}")
    header, rows = _read_csv(predictions)
    kind = _detect_kind(header)

    if kind in ("ranking", "knn"):
        if query is None or gallery is None:
            # A kNN prediction artifact is scorable against truth alone, but its
            # candidate coverage and class universe come from the gallery.
            raise EvaluationError(
                "retrieval/kNN evaluation needs --query-data and --gallery-data for "
                "the relevance denominators and the class universe"
            )
        return _evaluate_ranking(kind, rows, query, gallery, predictions)
    if truth is None:
        raise EvaluationError(
            "classification/rejection evaluation needs --truth-data"
        )
    return _evaluate_classification(kind, rows, truth, predictions)


def _evaluate_classification(kind, rows, truth, predictions: Path) -> dict[str, Any]:
    ids = _unique_ids(rows, "sample_id", str(predictions))
    truth_ids = list(truth.ids)
    truth_labels = {sample_id: truth.labels[sample_id] for sample_id in truth_ids}
    missing = [sample_id for sample_id in ids if sample_id not in truth_labels]
    if missing:
        raise EvaluationError(
            f"{len(missing)} prediction id(s) have no truth row (e.g. {missing[0]!r}); "
            "predictions and truth must match by id"
        )
    predicted_ids = set(ids)
    unpredicted = [sample_id for sample_id in truth_ids if sample_id not in predicted_ids]
    if unpredicted:
        # Scoring the overlap would silently drop truth rows from the recall
        # denominator, so a truth id without a prediction is an error.
        raise EvaluationError(
            f"{len(unpredicted)} truth id(s) have no prediction row "
            f"(e.g. {unpredicted[0]!r}); predictions and truth must match by id"
        )
    guessed = [str(row.get("candidate") or row.get("predicted")) for row in rows]
    # Modeled classes come from the artifact when it recorded them, so a class the
    # test set happens not to contain is reported unavailable, not as a miss.
    recorded = _recorded_classes(predictions)
    if kind == "with_rejection" and recorded is None:
        task = "classification_with_rejection"
        unavailable_metrics = {
            "known_top1_accuracy": "the artifact has no trustworthy modeled class inventory",
            "known_top5_accuracy": "the artifact has no trustworthy modeled class inventory",
            "balanced_accuracy": "the artifact has no trustworthy modeled class inventory",
            "macro_precision": "the artifact has no trustworthy modeled class inventory",
            "macro_f1": "the artifact has no trustworthy modeled class inventory",
            "weighted_precision": "the artifact has no trustworthy modeled class inventory",
            "weighted_recall": "the artifact has no trustworthy modeled class inventory",
            "weighted_f1": "the artifact has no trustworthy modeled class inventory",
            "mcc": "the artifact has no trustworthy modeled class inventory",
            "known_samples": "the artifact has no trustworthy modeled class inventory",
            "out_of_vocabulary_samples": "the artifact has no trustworthy modeled class inventory",
            "correct_known_acceptance": "the artifact has no trustworthy modeled class inventory",
            "known_false_rejection": "the artifact has no trustworthy modeled class inventory",
            "unknown_false_acceptance": "the artifact has no trustworthy modeled class inventory",
            "species_equal_unknown_false_acceptance": "the artifact has no trustworthy modeled class inventory",
        }
        candidate_lists = _candidate_lists(predictions, rows)
        top5, reason = _top5(rows, truth_labels, candidate_lists)
        actual = [truth_labels[sample_id] for sample_id in ids]
        metrics = {"samples": len(ids), "top1_accuracy": sum(a == b for a, b in zip(actual, guessed, strict=True)) / len(ids)}
        unavailable = {"known_class_metrics": "missing modeled class inventory"}
        for score_name in ("max_softmax", "gallery_cosine"):
            if any(score_name in row for row in rows):
                unavailable_metrics[f"auroc_{score_name}"] = "the artifact has no trustworthy modeled class inventory"
        unavailable["auroc"] = "the artifact has no trustworthy modeled class inventory"
        if top5 is None:
            unavailable["top5"] = reason or "unavailable"
            unavailable_metrics["top5_accuracy"] = reason or "unavailable"
        else:
            metrics["top5_accuracy"] = top5 / len(ids)
        return Evaluation(task, metrics, unavailable=unavailable,
                          unavailable_metrics=unavailable_metrics).as_dict()
    modeled = recorded or list(dict.fromkeys(truth.ordered_labels))
    introduced = sorted(set(guessed) - set(modeled))
    if introduced:
        # A prediction outside the recorded vocabulary means the artifact and the
        # declared class space disagree; scoring it would invent a class.
        raise EvaluationError(
            "the saved predictions use classes outside the modeled vocabulary: "
            + ", ".join(introduced)
        )

    task = "classification" if kind == "closed_set" else "classification_with_rejection"
    evaluation = _classification_result(task, rows, truth_labels, guessed, modeled, predictions)
    evaluation.metrics["classes"] = len(modeled)
    if kind == "with_rejection":
        rejection, unavailable, unavailable_metrics, per_species = _rejection_metrics(rows, truth_labels, set(modeled))
        evaluation.metrics.update(rejection)
        evaluation.unavailable.update(unavailable)
        evaluation.unavailable_metrics.update(unavailable_metrics)
        evaluation.per_species.extend(per_species.get("unknown", []))
    return evaluation.as_dict()


def _evaluate_ranking(kind, rows, query, gallery, predictions: Path) -> dict[str, Any]:
    if kind == "knn":
        return _evaluate_knn(rows, query, gallery, predictions)
    per_query = _ranking_rows(rows)
    unknown_queries = [q for q in per_query if q not in set(query.ids)]
    if unknown_queries:
        raise EvaluationError(
            f"the saved ranking has query id(s) absent from the query selection "
            f"(e.g. {unknown_queries[0]!r})"
        )
    missing_queries = sorted(set(query.ids) - set(per_query))
    if missing_queries:
        raise EvaluationError(
            f"the saved ranking has no rows for {len(missing_queries)} query id(s) "
            f"(e.g. {missing_queries[0]!r}); every query needs its ranking"
        )
    invalid_references = sorted(
        {gallery_id for ranked in per_query.values() for _, gallery_id, _ in ranked}
        - set(gallery.ids)
    )
    if invalid_references:
        raise EvaluationError(
            f"the saved ranking references {len(invalid_references)} gallery id(s) "
            f"absent from the pinned gallery (e.g. {invalid_references[0]!r}); the "
            "relevance denominator would be wrong"
        )
    overlap = sorted(set(query.ids) & set(gallery.ids))
    if overlap:
        raise EvaluationError(
            f"query and gallery selections share {len(overlap)} sample id(s) "
            f"(e.g. {overlap[0]!r}); gallery and query must be disjoint"
        )
    truth = {sample_id: query.labels[sample_id] for sample_id in query.ids if sample_id in query.labels}
    if not truth:
        raise EvaluationError(
            "retrieval evaluation needs query labels in the query selection"
        )
    gallery_labels = dict(gallery.labels)
    metrics, unavailable = {}, {}
    per_species: dict[str, list[dict[str, Any]]] = {}

    depths = sorted({rank for ranked in per_query.values() for rank, _, _ in ranked})
    # Complete mAP needs every query ranked through the whole pinned gallery, not
    # just one query that happens to reach the deepest rank.
    complete = all(len(ranked) == len(gallery.ids) for ranked in per_query.values())
    metrics, unavailable, unavailable_metrics, per_species = _retrieval_metrics(
        per_query,
        truth,
        gallery_labels,
        list(gallery.ids),
        depths=depths,
        complete=complete,
    )
    species_rows = [
        {
            "label": label,
            "queries": len(entries),
            "mean_ap": float(np.mean([entry["ap"] for entry in entries])),
        }
        for label, entries in sorted(per_species.items())
    ]
    return Evaluation(
        task="retrieval",
        metrics=metrics,
        per_species=species_rows,
        unavailable=unavailable,
        unavailable_metrics=unavailable_metrics,
    ).as_dict()


def _evaluate_knn(rows, query, gallery, predictions: Path) -> dict[str, Any]:
    """kNN is scored with classification metrics over the gallery class universe."""
    _unique_ids(rows, "sample_id", str(predictions))
    overlap = sorted(set(query.ids) & set(gallery.ids))
    if overlap:
        raise EvaluationError(
            f"query and gallery selections share {len(overlap)} sample id(s) "
            f"(e.g. {overlap[0]!r}); gallery and query must be disjoint"
        )
    truth = {
        sample_id: query.labels[sample_id]
        for sample_id in query.ids
        if sample_id in query.labels
    }
    prediction_ids = [str(row["sample_id"]) for row in rows]
    for row in rows:
        if str(row["sample_id"]) not in truth:
            raise EvaluationError(
                f"kNN prediction id {row['sample_id']!r} has no truth label"
            )
    unpredicted = [sample_id for sample_id in query.ids if sample_id not in set(prediction_ids)]
    if unpredicted:
        raise EvaluationError(
            f"{len(unpredicted)} query id(s) have no kNN prediction row "
            f"(e.g. {unpredicted[0]!r}); predictions and query must match by id"
        )
    guessed = [str(row.get("predicted") or "") for row in rows]
    modeled = list(dict.fromkeys(gallery.ordered_labels))
    introduced = sorted(set(guessed) - set(modeled))
    if introduced:
        raise EvaluationError(
            "the saved kNN predictions use classes outside the gallery vocabulary: "
            + ", ".join(introduced)
        )
    evaluation = _classification_result("knn", rows, truth, guessed, modeled, predictions)
    evaluation.metrics["queries_with_five_candidates"] = sum(
        int(row.get("candidates") or 0) >= 5 for row in rows
    )
    return evaluation.as_dict()
