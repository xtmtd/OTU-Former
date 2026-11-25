"""Implementations of the ``downstream classify`` leaves.

Each function turns one validated invocation into artifacts. Two rules hold
everywhere: the closed-set candidate class always comes from the linear head
(rejection adds a decision and never replaces the classifier, design §5.3), and
the run record is written last, after every artifact it lists exists.
"""

from __future__ import annotations

import csv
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
    overlap_report,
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

#: Per-epoch training diagnostics, appended and flushed as the fit progresses.
EPOCH_METRICS_FILE = Path("logs") / "epoch_metrics.classify.csv"
TRAINING_CURVES_FILE = Path("logs") / "training_curves_classify.pdf"
EPOCH_METRIC_COLUMNS = (
    "epoch",
    "mean_loss",
    "accuracy",
    "balanced_accuracy",
    "mean_class_recall_1_9",
    "mean_class_recall_10_19",
    "mean_class_recall_20_plus",
    "completed_steps",
    "last_lambda",
)


def _epoch_cell(record, name: str):
    """Unavailable or inapplicable values stay blank, never a fabricated zero."""
    value = getattr(record, name)
    return "" if value is None else value


def _open_epoch_metrics(path: Path):
    """Open the epoch CSV and return the handle plus a flushing row writer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", newline="", encoding="utf-8")
    writer = csv.writer(handle)
    writer.writerow(EPOCH_METRIC_COLUMNS)
    handle.flush()

    def write(record) -> None:
        writer.writerow([_epoch_cell(record, name) for name in EPOCH_METRIC_COLUMNS])
        handle.flush()

    return handle, write


def _render_training_curves(path: Path, result) -> bool:
    """Render the fit history to one headless PDF page; skip if matplotlib is absent."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except ImportError:
        print("[Warning] matplotlib is missing -> skip downstream training curves.")
        return False
    epochs = [row.epoch for row in result.history]
    figure, (loss_axis, metric_axis) = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True
    )
    loss_axis.plot(epochs, [row.mean_loss for row in result.history], label="mean training loss")
    loss_axis.set_ylabel("mean training loss")
    metric_axis.plot(epochs, [row.accuracy for row in result.history], label="validation Top-1")
    metric_axis.plot(
        epochs,
        [row.balanced_accuracy for row in result.history],
        label="validation balanced accuracy",
    )
    for field, label in (
        ("mean_class_recall_1_9", "band 1-9"),
        ("mean_class_recall_10_19", "band 10-19"),
        ("mean_class_recall_20_plus", "band 20+"),
    ):
        values = [
            np.nan if getattr(row, field) is None else getattr(row, field)
            for row in result.history
        ]
        if not np.isnan(values).all():
            metric_axis.plot(epochs, values, label=f"mean class recall {label}")
    for axis in (loss_axis, metric_axis):
        axis.axvline(
            result.selected_epoch,
            color="black",
            linestyle="--",
            label=f"selected epoch {result.selected_epoch}",
        )
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7)
    metric_axis.set_xlabel("epoch")
    metric_axis.set_ylabel("validation metric")
    loss_axis.set_title("Downstream classify linear head")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(path) as pdf:
        pdf.savefig(figure, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"[Info] Saved training curves to {TRAINING_CURVES_FILE}")
    return True


def _log_artifact(out_dir: Path, path: Path, *, rows: int | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": str(Path(path).relative_to(out_dir)),
        "sha256": sha256_file(path),
    }
    if rows is not None:
        record["rows"] = rows
    return record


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

    epoch_path = out_dir / EPOCH_METRICS_FILE
    epoch_handle, write_epoch = _open_epoch_metrics(epoch_path)
    try:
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
            on_epoch=write_epoch,
        )
    finally:
        epoch_handle.close()

    head_record = save_head(
        out_dir / HEAD_FILE,
        result,
        feature_identity=feature_identity(values, train_table),
        label_schema=result.classes,
        fit_roles={"train": role_record(train), "val": role_record(val)},
    )
    artifacts = [
        head_record,
        write_json(
            out_dir / "validation.json",
            {
                "history": [
                    {
                        "epoch": row.epoch,
                        "mean_loss": row.mean_loss,
                        "accuracy": row.accuracy,
                        "balanced_accuracy": row.balanced_accuracy,
                        "mean_class_recall_1_9": row.mean_class_recall_1_9,
                        "mean_class_recall_10_19": row.mean_class_recall_10_19,
                        "mean_class_recall_20_plus": row.mean_class_recall_20_plus,
                        "completed_steps": row.completed_steps,
                        "last_lambda": row.last_lambda,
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
        _log_artifact(out_dir, epoch_path, rows=len(result.history)),
    ]
    curves_path = out_dir / TRAINING_CURVES_FILE
    if _render_training_curves(curves_path, result):
        artifacts.append(_log_artifact(out_dir, curves_path))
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
            "fit_roles": {
                "train": role_record(train),
                "val": role_record(val),
            },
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


def _top_labels(classes, probabilities: np.ndarray, position: int) -> str:
    """The first up to five candidate labels, so Top-5 stays scorable offline."""
    order = np.argsort(-probabilities[position], kind="stable")[:5]
    return "|".join(str(classes[index]) for index in order)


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
            "roles": payload.get("roles") or {},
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
                    "top5": _top_labels(head.classes, probabilities, position),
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
                "top5": _top_labels(head.classes, probabilities, position),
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
            "fit_roles": head.fit_roles,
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


def _role_overlap(sel, record: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    """ID and group overlap of one selection with a recorded prior role."""
    overlap_ids = set(sel.ids) & set(record.get("ids") or [])
    overlap_groups: set[str] = set()
    if sel.grouping_verified:
        overlap_groups = set(sel.groups.values()) & set(record.get("groups") or [])
    return overlap_ids, overlap_groups


def _role_reuse_checks(
    head, known, unknown
) -> tuple[bool | None, dict[str, Any]]:
    """Check a calibration run against the head's recorded fit roles (§4.1).

    Train and unknown calibration must be disjoint, as must head-selection
    validation and unknown calibration. Known calibration may intentionally
    reuse the head-selection validation; that reuse is recorded rather than
    assumed.
    """
    train = head.fit_roles.get("train")
    val = head.fit_roles.get("val")
    if not isinstance(train, Mapping) or not isinstance(val, Mapping):
        return None, {
            "known_validation_reuse": None,
            "unverified": ["head_fit_roles"],
            "reason": (
                "the head records no train/validation role ids; reuse and "
                "calibration overlap cannot be verified"
            ),
        }
    checks: list[dict[str, Any]] = []
    for name, sel in (("known", known), ("unknown", unknown)):
        if sel is None:
            continue
        for prior_name, prior in (("train", train), ("val", val)):
            if (prior_name, name) == ("val", "known"):
                continue  # intentional reuse, recorded below
            overlap_ids, overlap_groups = _role_overlap(sel, prior)
            checks.append(
                {
                    "roles": [f"head:{prior_name}", name],
                    "overlap_ids": len(overlap_ids),
                    "overlap_groups": len(overlap_groups),
                }
            )
            if overlap_ids or overlap_groups:
                raise ValueError(
                    f"the {name} calibration selection overlaps the head's "
                    f"{prior_name} role ({len(overlap_ids)} id(s), "
                    f"{len(overlap_groups)} group(s)); these roles must be "
                    "disjoint"
                )
    reuse_ids, reuse_groups = _role_overlap(known, val)
    reuse = bool(reuse_ids or reuse_groups)
    checks.append(
        {
            "roles": ["head:val", "known"],
            "overlap_ids": len(reuse_ids),
            "overlap_groups": len(reuse_groups),
            "reused": reuse,
        }
    )
    record: dict[str, Any] = {
        "known_validation_reuse": reuse,
        "reuse_ids": len(reuse_ids),
        "reuse_groups": len(reuse_groups),
        "checks": checks,
    }
    if known.grouping_verified and not val.get("groups"):
        record["unverified"] = ["group"]
    return reuse, record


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

    gallery_sel = None
    if method in ("gallery-cosine", "both"):
        gallery_sel = selection(values, "gallery_data", "gallery")
        check_role_pair(known, gallery_sel)
        if unknown is not None:
            check_role_pair(unknown, gallery_sel)

    _known_validation_reuse, head_role_checks = _role_reuse_checks(
        head, known, unknown
    )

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
    if gallery_sel is not None:
        gallery_table, _ = load_features(values, role_selection=gallery_sel)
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
        "roles": {
            "known": role_record(known),
            **(
                {"unknown": role_record(unknown)}
                if unknown is not None
                else {}
            ),
        },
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
            )
            + (
                pair_records(
                    [(known, gallery_sel)]
                    + ([(unknown, gallery_sel)] if unknown is not None else [])
                )
                if gallery_sel is not None
                else []
            ),
            "head_role_checks": head_role_checks,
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


def _prior_role_evidence(predictions: Path) -> tuple[dict[str, Any], list[str]]:
    """Prior role evidence the saved artifact's own run record carries."""
    base = Path(predictions)
    if base.is_dir():
        candidate = base / "predictions.csv"
        base = candidate if candidate.is_file() else base / "ranking.csv"
    record_path = base.parent / RUN_RECORD_FILE
    if not record_path.is_file():
        return {}, [f"no {RUN_RECORD_FILE} beside the saved artifact"]
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return {}, [f"cannot read {RUN_RECORD_FILE}: {error}"]
    prior: dict[str, Any] = {}
    for name, role in (record.get("roles") or {}).items():
        # ``input``/``query`` are the artifact's own rows (a join, not a split).
        if name in ("input", "query") or not isinstance(role, Mapping):
            continue
        prior[f"{record.get('operation')}:{name}"] = dict(role)
    for name, role in ((record.get("task_head") or {}).get("fit_roles") or {}).items():
        if isinstance(role, Mapping):
            prior[f"head:{name}"] = dict(role)
    for name, role in ((record.get("calibration") or {}).get("roles") or {}).items():
        if isinstance(role, Mapping):
            prior[f"calibration:{name}"] = dict(role)
    return prior, []


def _held_out_check(
    selections: Sequence[tuple[str, Any]], prior: Mapping[str, Any], unverified: list[str]
) -> dict[str, Any]:
    """Report test-vs-prior overlap without claiming an unverified pass."""
    checks: list[dict[str, Any]] = []
    reasons = list(unverified)
    overlapped = False
    for test_name, sel in selections:
        groups = (
            sorted(set(sel.groups.values())) if sel.grouping_verified else None
        )
        for prior_name, role in prior.items():
            report = overlap_report(sel.ids, groups, role)
            checks.append({"test": test_name, "prior": prior_name, **report})
            overlapped = overlapped or bool(
                report.get("overlap_ids") or report.get("overlap_groups")
            )
            if not report.get("verified_by_id"):
                reasons.append(f"{prior_name} records no sample ids")
    if not prior:
        reasons.append("no prior role ids in the saved run record")
    if overlapped:
        independence = "overlap_recorded"
    elif reasons:
        independence = "unverified"
    else:
        independence = "verified_by_id"
    return {
        "independence": independence,
        "checks": checks,
        "unverified": reasons,
    }


def _unknown_species_check(
    selections: Sequence[Any], prior: Mapping[str, Any], known_universe: set[str]
) -> dict[str, Any]:
    """Design §4.1: unknown calibration and unknown test species stay disjoint."""
    record = prior.get("calibration:unknown")
    species = set(record.get("labels") or []) if isinstance(record, Mapping) else set()
    if not species:
        return {
            "status": "unverified",
            "reason": "the artifact records no unknown calibration species",
        }
    if not known_universe:
        return {
            "status": "unverified",
            "reason": "the artifact records no closed-set class universe",
        }
    overlaps = {
        sel.role: shared
        for sel in selections
        if (
            shared := sorted(
                {label for label in sel.labels.values() if label not in known_universe}
                & species
            )
        )
    }
    if overlaps:
        names = ", ".join(
            f"{role}: {', '.join(labels)}" for role, labels in sorted(overlaps.items())
        )
        raise ValueError(
            "unknown test species must be disjoint from the unknown calibration "
            f"species ({names}); a test row from a calibrated unknown species is "
            "not held-out evidence"
        )
    return {"status": "verified", "calibration_species": len(species)}


def _metric_rows(evaluation: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Aggregate metrics as rows; an unavailable metric keeps a blank value."""
    metrics = {
        str(name): value
        for name, value in (evaluation.get("metrics") or {}).items()
        if not isinstance(value, (dict, list))
    }
    rows = [
        {"metric": name, "value": value, "unavailable_reason": ""}
        for name, value in metrics.items()
    ]
    for name, reason in (evaluation.get("unavailable_metrics") or {}).items():
        if name in metrics:
            continue
        rows.append({"metric": str(name), "value": "", "unavailable_reason": reason})
    rows.sort(key=lambda row: row["metric"])
    return rows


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
    prior_roles, missing_evidence = _prior_role_evidence(Path(values["predictions"]))
    held_out = _held_out_check(
        [
            (name, sel)
            for name, sel in (("truth", truth), ("query", query))
            if sel is not None
        ],
        prior_roles,
        list(missing_evidence),
    )
    species_check = _unknown_species_check(
        [sel for sel in (truth, query) if sel is not None],
        prior_roles,
        {str(row["label"]) for row in result.get("per_class") or []},
    )
    artifacts = [
        write_json(out_dir / METRICS_FILE, result["metrics"]),
        write_rows(out_dir / "metrics.csv", _metric_rows(result)),
    ]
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
            {
                "status": "declared",
                "selection": str(truth.path) if truth is not None else str(query.path),
                **held_out,
                "unknown_species": species_check,
            }
            if truth is not None or query is not None
            else None
        ),
        diagnostics={
            "unavailable": result.get("unavailable", {}),
            "prior_roles": sorted(prior_roles),
            "held_out_unverified": list(missing_evidence),
            "unknown_species": species_check,
        },
    )
    write_record(out_dir / RUN_RECORD_FILE, record)
    return record
