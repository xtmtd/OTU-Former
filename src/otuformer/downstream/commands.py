"""Implementations of the ``downstream classify`` leaves.

Each function turns one validated invocation into artifacts. Two rules hold
everywhere: the closed-set candidate class always comes from the linear head
(rejection adds a decision and never replaces the classifier, design §5.3), and
the run record is written last, after every artifact it lists exists.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .artifacts import sha256_file, write_json, write_rows
from .context import (
    CALIBRATION_FILE,
    EVIDENCE_FILE,
    declared_feature_identity,
    HEAD_FILE,
    METRICS_FILE,
    PREDICTIONS_FILE,
    RANKING_FILE,
    RUN_RECORD_FILE,
    feature_identity,
    load_features,
    pair_records,
    role_record,
    rows_for,
    selection,
)
from .data import check_role_pair
from .head import fit_linear_head, load_head, save_head
from .neighbors import gallery_scores, predict_knn, rank_gallery
from .records import build_downstream_record, write_record
from .rejection import (
    CalibrationArtifact,
    ThresholdPolicy,
    apply_threshold,
    calibrate_threshold,
    gallery_score,
    known_score,
    manual_policy,
)


# --------------------------------------------------------------------- train


def run_train(values: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir = Path(out_dir)
    train = selection(values, "train_data", "train")
    val = selection(values, "val_data", "val")
    check_role_pair(train, val)

    train_table, train_settings = load_features(values, role_selection=train)
    val_table, _ = load_features(values, role_selection=val)
    check_role_pair(train, val)

    train_index = train_table.row_index()
    val_index = val_table.row_index()
    train_labels = [train.labels[s] for s in train.ids]
    val_labels = [val.labels[s] for s in val.ids]
    if not train_labels or not val_labels:
        raise ValueError(
            "training and validation need labelled rows present in the feature table"
        )

    result = fit_linear_head(
        train_table.matrix[[train_index[s] for s in train.ids]],
        train_labels,
        val_table.matrix[[val_index[s] for s in val.ids]],
        val_labels,
        {
            "max_epochs": int(values.get("max_epochs", 50)),
            "learning_rate": float(values.get("learning_rate", 0.001)),
            "weight_decay": float(values.get("weight_decay", 0.0001)),
            "seed": int(values.get("seed", 42)),
            "batch_size": int(values.get("batch_size", 32)),
        },
        long_tail=str(values.get("long_tail", "none")),
    )

    head_record = save_head(
        out_dir / HEAD_FILE,
        result,
        feature_identity=feature_identity(values, train_table),
        label_schema=result.classes,
    )
    artifacts = [
        head_record,
        write_json(
            out_dir / "validation.json",
            {
                "history": [
                    {
                        "epoch": row.epoch,
                        "balanced_accuracy": row.balanced_accuracy,
                        "accuracy": row.accuracy,
                        "mean_loss": row.mean_loss,
                    }
                    for row in result.history
                ],
                "support": result.validation_support,
                "support_bands": result.support_bands,
            },
        ),
        write_json(
            out_dir / "training.json",
            {
                "classes": list(result.classes),
                "selected_epoch": result.selected_epoch,
                "balanced_accuracy": result.history[result.selected_epoch].balanced_accuracy,
                "cb_drw": (
                    {
                        "used_non_uniform_weights": result.cb_drw.used_non_uniform_weights,
                        "last_lambda": result.cb_drw.last_lambda,
                        "completed_steps": result.cb_drw.completed_steps,
                        "pre_step_index": result.cb_drw.pre_step_index,
                        "selected_before_effective_reweighting": (
                            result.cb_drw.selected_before_effective_reweighting
                        ),
                    }
                    if result.cb_drw is not None
                    else None
                ),
            },
        ),
    ]
    if result.cb_drw is not None and not result.cb_drw.used_non_uniform_weights:
        print(
            "[Warning] CB-DRW was requested but the selected head predates the "
            "reweighting ramp; this checkpoint has uniform effective weights and "
            "is not evidence of CB-DRW behaviour."
        )

    record = build_downstream_record(
        command="downstream classify train",
        operation="train",
        artifact_type="linear_head",
        requested=dict(values),
        effective={
            "feature": train_settings,
            "class_order": list(result.classes),
            "fit": result.effective,
        },
        roles={"train": role_record(train), "val": role_record(val)},
        artifacts=artifacts,
        split={
            "status": "declared",
            "roles": {"train": str(train.path), "val": str(val.path)},
        },
        task_head={
            "artifact": HEAD_FILE,
            "selected_epoch": result.selected_epoch,
            "classes": len(result.classes),
            "feature_identity": feature_identity(values, train_table),
        },
        diagnostics={"role_pairs": pair_records([(train, val)])},
    )
    write_record(out_dir / RUN_RECORD_FILE, record)
    return record


# --------------------------------------------------------------- predict


def _head_identity(path: Path) -> dict[str, Any]:
    return {"head_sha256": sha256_file(Path(path))}


def _softmax_scores(head, table, sel) -> np.ndarray:
    return known_score(head.logits(rows_for(table, sel)))


def _cosine_scores(values, sel, table, own_features: dict[str, Any]) -> np.ndarray:
    gallery = selection(values, "gallery_data", "gallery")
    gallery_table, _ = load_features(values, role_selection=gallery)
    ranking = rank_gallery(
        gallery_table, gallery, table, sel, requested_k=1
    )
    per_query = gallery_scores(ranking)
    return gallery_score([per_query[s] for s in sel.ids])


def run_predict(values: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir = Path(out_dir)
    input_selection = selection(values, "input_data", "input")
    features, settings = load_features(values, role_selection=input_selection)
    head_path = Path(values["head"])
    head = load_head(head_path, feature_identity=feature_identity(values, features))

    matrix = rows_for(features, input_selection)
    candidates = head.predict(matrix)
    probabilities = head.softmax(matrix)

    policy: ThresholdPolicy | None = None
    calibration_record: dict[str, Any] | None = None
    threshold_record: dict[str, Any] = {
        "status": "not_provided",
        "reason": "no rejection requested",
    }

    if values.get("calibration") is not None:
        artifact = _calibration_artifact(Path(values["calibration"]))
        method = artifact.method
        # The same reuse rule the artifact declares: softmax needs the head,
        # cosine needs the gallery, and both need the feature space and the
        # scoring algorithm (design §5.3).
        gallery_identity = None
        if method in ("gallery-cosine", "both"):
            gallery = selection(values, "gallery_data", "gallery")
            gallery_table, _ = load_features(values, role_selection=gallery)
            gallery_identity = {"gallery_sha256": gallery_table.sha256}
        artifact.check_compatible(
            head_identity=_head_identity(head_path),
            feature_identity=declared_feature_identity(values, features),
            gallery_identity=gallery_identity,
            scoring_algorithm="exact-cosine",
        )
        payload = artifact.record
        policy = _policy_from_record(payload["policy"], method)
        calibration_record = {
            "status": "applied",
            "artifact": str(values["calibration"]),
            "artifact_sha256": sha256_file(Path(values["calibration"])),
            "protocol": payload.get("protocol"),
            "method": method,
        }
        threshold_record = policy.as_record()
    elif (
        values.get("reject_max_softmax") is not None
        or values.get("reject_gallery_cosine") is not None
    ):
        policy = manual_policy(
            max_softmax=values.get("reject_max_softmax"),
            gallery_cosine=values.get("reject_gallery_cosine"),
        )
        threshold_record = policy.as_record()

    rows_out: list[dict[str, Any]] = []
    if policy is None:
        for position, sample_id in enumerate(input_selection.ids):
            # No ``accepted`` column: a closed-set run made no rejection
            # decision, and the evaluator must not score one (design §3).
            rows_out.append(
                {
                    "sample_id": sample_id,
                    "candidate": candidates[position],
                    "final_label": candidates[position],
                    "max_softmax": float(probabilities[position].max()),
                }
            )
        decisions = None
    else:
        softmax_scores = (
            _softmax_scores(head, features, input_selection)
            if policy.method in ("max-softmax", "both")
            else None
        )
        cosine_scores = (
            _cosine_scores(values, input_selection, features, settings)
            if policy.method in ("gallery-cosine", "both")
            else None
        )
        decisions = apply_threshold(
            input_selection.ids,
            candidates,
            policy=policy,
            softmax_scores=softmax_scores,
            cosine_scores=cosine_scores,
        )
        for position, decision in enumerate(decisions.decisions):
            row: dict[str, Any] = {
                "sample_id": decision.sample_id,
                "candidate": decision.candidate,
                "final_label": decision.final_label,
                "accepted": decision.accepted,
                "method": decision.method,
                "policy": decision.policy.get("policy"),
                "max_softmax": float(probabilities[position].max()),
            }
            for name, value in decision.scores.items():
                row[name.replace("-", "_")] = value
            rows_out.append(row)

    artifacts = [write_rows(out_dir / PREDICTIONS_FILE, rows_out)]
    summary = {
        "samples": len(rows_out),
        "classes": list(head.classes),
        "candidate_count": {label: candidates.count(label) for label in sorted(set(candidates))},
        "rejection_method": decisions.method if decisions is not None else None,
        "accepted": (
            sum(1 for row in rows_out if row["accepted"]) if decisions is not None else len(rows_out)
        ),
        "rejected": (
            sum(1 for row in rows_out if not row["accepted"]) if decisions is not None else 0
        ),
        "feature_identity": feature_identity(values, features),
        "head_identity": _head_identity(head_path),
    }
    artifacts.append(write_json(out_dir / "summary.json", summary))
    record = build_downstream_record(
        command="downstream classify predict",
        operation="predict",
        artifact_type=(
            "predictions_with_rejection" if decisions is not None else "closed_set_predictions"
        ),
        requested=dict(values),
        effective={"feature": settings, "candidate_counts": summary["candidate_count"]},
        roles={"input": role_record(input_selection)},
        artifacts=artifacts,
        task_head={
            "artifact": head_path.name,
            "classes": len(head.classes),
            "identity": _head_identity(head_path),
        },
        calibration=calibration_record,
        thresholds=threshold_record,
    )
    write_record(out_dir / RUN_RECORD_FILE, record)
    return record


def _calibration_artifact(path: Path) -> CalibrationArtifact:
    """Rebuild a saved artifact so its own compatibility rule can be applied."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    method = str(payload["method"])
    return CalibrationArtifact(
        method=method,
        policy=_policy_from_record(payload["policy"], method),
        head_identity=payload.get("head_identity"),
        feature_identity=payload.get("feature_identity"),
        gallery_identity=payload.get("gallery_identity"),
        scoring_algorithm=str(payload.get("scoring_algorithm") or "exact-cosine"),
        protocol=str(payload.get("protocol") or "known_only"),
        record=payload,
    )


def _policy_from_record(record: Mapping[str, Any], method: str) -> ThresholdPolicy:
    if record.get("policy") == "reject_all":
        return ThresholdPolicy(method=method, reject_all=True)
    if record.get("policy") == "numeric_pair":
        return ThresholdPolicy(
            method="both",
            pair=(float(record["max_softmax"]), float(record["gallery_cosine"])),
        )
    return ThresholdPolicy(method=method, threshold=float(record["threshold"]))


# -------------------------------------------------------------- calibrate


def run_calibrate(values: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir = Path(out_dir)
    known = selection(values, "known_data", "known")
    unknown = (
        selection(values, "unknown_data", "unknown")
        if values.get("unknown_data") is not None
        else None
    )
    if unknown is not None:
        check_role_pair(known, unknown)
        overlapping = set(known.ordered_labels) & set(unknown.ordered_labels)
        if overlapping:
            raise ValueError(
                "unknown calibration must be class-disjoint from the known "
                "universe; overlapping species: " + ", ".join(sorted(overlapping))
            )

    known_features, settings = load_features(values, role_selection=known)
    head_path = Path(values["head"])
    head = load_head(
        head_path, feature_identity=feature_identity(values, known_features)
    )
    method = str(values["score_method"])

    known_softmax = (
        _softmax_scores(head, known_features, known)
        if method in ("max-softmax", "both")
        else None
    )
    known_cosine = (
        _cosine_scores(values, known, known_features, settings)
        if method in ("gallery-cosine", "both")
        else None
    )
    unknown_softmax = unknown_cosine = None
    if unknown is not None:
        unknown_features, _ = load_features(values, role_selection=unknown)
        unknown_softmax = (
            _softmax_scores(head, unknown_features, unknown)
            if method in ("max-softmax", "both")
            else None
        )
        unknown_cosine = (
            _cosine_scores(values, unknown, unknown_features, settings)
            if method in ("gallery-cosine", "both")
            else None
        )

    has_known_cap = values.get("max_known_frr") is not None
    target = float(
        values["max_known_frr"] if has_known_cap else values["max_unknown_far"]
    )
    primary_known = (
        known_softmax if method in ("max-softmax", "both") else known_cosine
    )
    primary_unknown = (
        unknown_softmax if method in ("max-softmax", "both") else unknown_cosine
    )
    calibration = calibrate_threshold(
        primary_known,
        method=method,
        target_rate=target,
        unknown_scores=primary_unknown,
        known_softmax=known_softmax,
        known_cosine=known_cosine,
        unknown_softmax=unknown_softmax,
        unknown_cosine=unknown_cosine,
    )

    # Score-shape diagnostics: distinct boundaries and saturation at the top of
    # the range decide whether a threshold can be told apart at all (§5.3).
    from .rejection import summarise_scores

    known_summary = summarise_scores(primary_known, method if method != "both" else "max-softmax")

    gallery_identity = None
    if method in ("gallery-cosine", "both"):
        gallery = selection(values, "gallery_data", "gallery")
        gallery_table, _ = load_features(values, role_selection=gallery)
        gallery_identity = {"gallery_sha256": gallery_table.sha256}
        if calibration.insufficient_resolution:
            print(
                "[Warning] the requested cap is finer than the empirical "
                f"resolution 1/{calibration.unknown_total or calibration.known_total}; "
                "the operating point cannot be distinguished at this sample size."
            )

    artifact = CalibrationArtifact(
        method=method,
        policy=calibration.policy,
        head_identity=_head_identity(head_path),
        feature_identity=feature_identity(values, known_features),
        gallery_identity=gallery_identity,
        scoring_algorithm="exact-cosine",
        protocol=calibration.protocol,
        record=calibration.as_record(),
    )
    calibration_record = calibration.as_record()
    calibration_record["diagnostics"] = {
        **calibration_record.get("diagnostics", {}),
        "known_score_summary": {
            "method": known_summary.method,
            "samples": known_summary.samples,
            "distinct": known_summary.distinct,
            "at_top_of_range": known_summary.at_top_of_range,
            "low": known_summary.low,
            "high": known_summary.high,
        },
    }
    payload = {
        "artifact_type": "threshold_calibration",
        "method": method,
        "protocol": calibration.protocol,
        "policy": calibration.policy.as_record(),
        "head_identity": artifact.head_identity,
        "feature_identity": artifact.feature_identity,
        "gallery_identity": artifact.gallery_identity,
        "scoring_algorithm": artifact.scoring_algorithm,
        "calibration": calibration_record,
    }
    artifacts = [write_json(out_dir / CALIBRATION_FILE, payload)]

    record = build_downstream_record(
        command="downstream classify calibrate",
        operation="calibrate",
        artifact_type="threshold_calibration",
        requested=dict(values),
        effective={"feature": settings, "calibration": calibration.as_record()},
        roles={
            "known": role_record(known),
            **({"unknown": role_record(unknown)} if unknown is not None else {}),
        },
        artifacts=artifacts,
        split={
            "status": "declared",
            "roles": {
                "known": str(known.path),
                **({"unknown": str(unknown.path)} if unknown is not None else {}),
            },
        },
        calibration=calibration_record,
        thresholds=calibration.policy.as_record(),
        diagnostics={
            "role_pairs": pair_records(
                [(known, unknown)] if unknown is not None else []
            ),
            "known_validation_reuse": True,
        },
    )
    write_record(out_dir / RUN_RECORD_FILE, record)
    return record

# --------------------------------------------------------------- retrieve


def run_retrieve(values: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir = Path(out_dir)
    gallery = selection(values, "gallery_data", "gallery")
    query = selection(values, "query_data", "query")
    check_role_pair(gallery, query)

    gallery_table, settings = load_features(values, role_selection=gallery)
    query_table, _ = load_features(values, role_selection=query)
    check_role_pair(gallery, query)

    full = bool(values.get("full_ranking"))
    requested = int(values.get("top_k", 10)) if not full else max(len(gallery.ids), 1)
    ranking = rank_gallery(
        gallery_table,
        gallery,
        query_table,
        query,
        requested_k=requested,
        full=full,
    )
    summary = {
        "queries": len(ranking.queries),
        "gallery": len(ranking.gallery_ids),
        "requested_k": ranking.requested_k,
        "effective_k": ranking.effective_k,
        "full": ranking.full,
    }
    artifacts = [
        write_rows(out_dir / RANKING_FILE, ranking.evidence_rows()),
        write_json(out_dir / "summary.json", summary),
    ]
    record = build_downstream_record(
        command="downstream classify retrieve",
        operation="retrieve",
        artifact_type="retrieval_ranking",
        requested=dict(values),
        effective={"feature": settings, **summary},
        roles={"gallery": role_record(gallery), "query": role_record(query)},
        artifacts=artifacts,
        split={
            "status": "declared",
            "roles": {"gallery": str(gallery.path), "query": str(query.path)},
        },
        diagnostics={"role_pairs": pair_records([(gallery, query)])},
    )
    write_record(out_dir / RUN_RECORD_FILE, record)
    return record


# -------------------------------------------------------------------- knn


def run_knn(values: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir = Path(out_dir)
    gallery = selection(values, "gallery_data", "gallery")
    query = selection(values, "query_data", "query")
    check_role_pair(gallery, query)

    gallery_table, settings = load_features(values, role_selection=gallery)
    query_table, _ = load_features(values, role_selection=query)
    check_role_pair(gallery, query)

    result = predict_knn(
        gallery_table,
        gallery,
        query_table,
        query,
        requested_k=int(values["k"]),
    )
    prediction_rows = [
        {
            "sample_id": prediction.query_id,
            "predicted": prediction.predicted,
            "candidates": len(prediction.candidates),
            "candidate_labels": "|".join(
                candidate.label for candidate in prediction.candidates
            ),
        }
        for prediction in result.predictions
    ]
    summary = {
        "queries": len(result.predictions),
        "gallery": len(result.gallery_ids),
        "requested_k": result.requested_k,
        "effective_k": result.effective_k,
        "queries_with_five_candidates": sum(
            1 for prediction in result.predictions if len(prediction.candidates) >= 5
        ),
    }
    artifacts = [
        write_rows(out_dir / PREDICTIONS_FILE, prediction_rows),
        write_rows(out_dir / EVIDENCE_FILE, result.evidence_rows()),
        write_json(out_dir / "summary.json", summary),
    ]
    record = build_downstream_record(
        command="downstream classify knn",
        operation="knn",
        artifact_type="knn_predictions",
        requested=dict(values),
        effective={"feature": settings, **summary},
        roles={"gallery": role_record(gallery), "query": role_record(query)},
        artifacts=artifacts,
        split={
            "status": "declared",
            "roles": {"gallery": str(gallery.path), "query": str(query.path)},
        },
        diagnostics={"role_pairs": pair_records([(gallery, query)])},
    )
    write_record(out_dir / RUN_RECORD_FILE, record)
    return record


# ---------------------------------------------------------------- evaluate


def run_evaluate(values: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    from .evaluation import evaluate_artifact

    out_dir = Path(out_dir)
    truth = (
        selection(values, "truth_data", "truth")
        if values.get("truth_data") is not None
        else None
    )
    query = (
        selection(values, "query_data", "query")
        if values.get("query_data") is not None
        else None
    )
    gallery = (
        selection(values, "gallery_data", "gallery")
        if values.get("gallery_data") is not None
        else None
    )
    result = evaluate_artifact(
        Path(values["predictions"]), truth=truth, query=query, gallery=gallery
    )
    artifacts = [write_json(out_dir / METRICS_FILE, result["metrics"])]
    if result.get("per_class"):
        artifacts.append(write_rows(out_dir / "per_class.csv", result["per_class"]))
    if result.get("coverage"):
        artifacts.append(write_rows(out_dir / "confusion.csv", result["coverage"]))
    if result.get("per_species"):
        artifacts.append(write_rows(out_dir / "per_species.csv", result["per_species"]))

    record = build_downstream_record(
        command="downstream classify evaluate",
        operation="evaluate",
        artifact_type=f"{result['task']}_evaluation",
        requested=dict(values),
        effective={"task": result["task"]},
        roles={
            name: role_record(sel)
            for name, sel in (("truth", truth), ("query", query), ("gallery", gallery))
            if sel is not None
        },
        artifacts=artifacts,
        held_out_test=(
            {"status": "declared", "selection": str(truth.path)}
            if truth is not None
            else None
        ),
        diagnostics={"unavailable": result.get("unavailable", {})},
    )
    write_record(out_dir / RUN_RECORD_FILE, record)
    return record
