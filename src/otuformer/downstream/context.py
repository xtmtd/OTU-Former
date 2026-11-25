"""Selection, feature-source and role helpers shared by the leaf commands.

Kept separate from the operations themselves so a leaf's file reads as its
behaviour, not its plumbing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from .artifacts import sha256_file
from .data import FeatureTable, Selection, inspect_role_pair, validate_selection
from .features import FeatureBatch, extract_final_cls

PREDICTIONS_FILE = "predictions.csv"
EVIDENCE_FILE = "evidence.csv"
RANKING_FILE = "ranking.csv"
HEAD_FILE = "head.pt"
CALIBRATION_FILE = "calibration.json"
METRICS_FILE = "metrics.json"
RUN_RECORD_FILE = "run_provenance.json"


def feature_mode(values: Mapping[str, Any]) -> str:
    return "checkpoint" if values.get("checkpoint") else "embedding_csv"


def feature_identity(
    values: Mapping[str, Any], table: FeatureTable | None = None
) -> dict[str, Any]:
    """The identity a head or threshold artifact pins against reuse."""
    if values.get("checkpoint"):
        identity: dict[str, Any] = (
            dict(table.identity)
            if table is not None and table.identity
            else {"mode": "checkpoint"}
        )
        identity["feature_id"] = values.get("feature_id")
        if table is not None:
            identity["width"] = table.dimensions
            identity["sha256"] = table.sha256
        return identity
    identity: dict[str, Any] = {
        "mode": "embedding_csv",
        "feature_id": values.get("feature_id"),
    }
    if table is not None:
        identity["width"] = table.dimensions
        identity["sha256"] = table.sha256
    return identity


def declared_feature_identity(
    values: Mapping[str, Any], table: FeatureTable | None = None
) -> dict[str, Any]:
    """The part of the identity that decides comparability, without role hashes.

    ``feature_identity`` also records the consumed table's hash as provenance; a
    different selection legitimately has different bytes, so that hash must not
    be part of a reuse check (design §4.2).
    """
    identity = feature_identity(values, table)
    identity.pop("sha256", None)
    return identity


def selection(
    values: Mapping[str, Any],
    key: str,
    role: str,
    *,
    feature_table: FeatureTable | None = None,
) -> Selection:
    """Validate one role selection for this invocation."""
    path = values.get(key)
    if path is None:
        raise ValueError(f"missing --{key.replace('_', '-')}")
    images = values.get("input_images_dir")
    return validate_selection(
        Path(path),
        role=role,
        feature_table=feature_table,
        image_root=(
            Path(images)
            if images is not None and values.get("checkpoint") and role != "truth"
            else None
        ),
        group_column=values.get("group_column"),
    )


def load_features(
    values: Mapping[str, Any], *, role_selection: Selection
) -> tuple[FeatureTable, dict[str, Any]]:
    """Load one role's features in whichever mode the invocation selected."""
    if values.get("checkpoint"):
        batch: FeatureBatch = extract_final_cls(
            Path(values["checkpoint"]),
            role_selection,
            branch=str(values.get("feature_branch", "teacher")),
            batch_size=int(values.get("batch_size", 32)),
            device=str(values.get("device", "auto")),
            eval_transform=str(values.get("eval_transform", "center-crop")),
            num_workers=int(values.get("num_workers", 4)),
        )
        return batch.table, batch.settings
    entries = values["embeddings"]
    paths = [Path(item) for item in entries] if isinstance(entries, (list, tuple)) else [Path(entries)]
    table = load_feature_tables(paths)
    validate_selection(
        role_selection.path,
        role=role_selection.role,
        feature_table=table,
        group_column=role_selection.group_column,
    )
    return table, {
        "feature_mode": "embedding_csv",
        "feature_id": values.get("feature_id"),
        "feature_tables": [str(Path(item)) for item in (entries if isinstance(entries, (list, tuple)) else [entries])],
        "feature_table_sha256": table.sha256,
        "feature_width": table.dimensions,
        "rows": len(table.ids),
    }


def load_feature_table(path: Path) -> FeatureTable:
    from .data import load_feature_table as _load

    return _load(path)


def load_feature_tables(paths):
    from .data import load_feature_tables as _load

    return _load(paths)


def role_record(sel: Selection) -> dict[str, Any]:
    """One role's provenance, including the ids a later overlap check needs."""
    record: dict[str, Any] = {
        "path": str(sel.path),
        "sha256": sel.source_sha256,
        "rows": sel.row_count,
        "id_policy": sel.id_policy,
        "group_column": sel.group_column,
        "grouping_verified": sel.grouping_verified,
        "data_content_sha256": sel.data_content_sha256,
        "ids": list(sel.ids),
    }
    if sel.labels:
        record["labels"] = sorted(set(sel.labels.values()))
    if sel.grouping_verified:
        record["groups"] = sorted(set(sel.groups.values()))
    return record


def overlap_report(
    test_ids: Sequence[str],
    test_groups: Sequence[str] | None,
    prior: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare one test selection with a recorded prior role, without guessing.

    A record that predates id evidence cannot be verified; the report says which
    identity type was unavailable instead of returning a pass (design §4.1).
    """
    prior_ids = prior.get("ids")
    if not isinstance(prior_ids, list):
        return {"verified_by_id": False, "unverified": ["id"]}
    overlap_ids = sorted(set(test_ids) & {str(item) for item in prior_ids})
    report: dict[str, Any] = {
        "verified_by_id": True,
        "overlap_ids": len(overlap_ids),
        "example_id": overlap_ids[0] if overlap_ids else None,
    }
    prior_groups = prior.get("groups")
    if test_groups is not None and isinstance(prior_groups, list):
        overlap_groups = sorted(set(test_groups) & {str(item) for item in prior_groups})
        report["verified_by_group"] = True
        report["overlap_groups"] = len(overlap_groups)
        report["example_group"] = overlap_groups[0] if overlap_groups else None
    else:
        report["verified_by_group"] = False
        report["unverified"] = ["group"]
    return report


def pair_records(
    pairs: Sequence[tuple[Selection, Selection]]
) -> list[dict[str, Any]]:
    """Report what was actually compared, including unverified identity types."""
    records = []
    for first, second in pairs:
        check = inspect_role_pair(first, second)
        records.append(
            {
                "roles": [first.role, second.role],
                "verified_by_id": check.verified_by_id,
                "verified_by_group": check.verified_by_group,
                "overlap_ids": len(check.overlap_ids),
                "overlap_groups": len(check.overlap_groups),
                "unverified": list(check.unverified),
            }
        )
    return records


def rows_for(table: FeatureTable, sel: Selection):
    """Matrix rows in the selection's order, failing on a missing id."""
    index = table.row_index()
    missing = [sample_id for sample_id in sel.ids if sample_id not in index]
    if missing:
        raise ValueError(
            f"selection {sel.path} has {len(missing)} id(s) the feature table "
            f"{table.path} does not contain (e.g. {missing[0]!r})"
        )
    return table.matrix[[index[sample_id] for sample_id in sel.ids]]


__all__ = [
    "CALIBRATION_FILE",
    "declared_feature_identity",
    "EVIDENCE_FILE",
    "HEAD_FILE",
    "METRICS_FILE",
    "PREDICTIONS_FILE",
    "RANKING_FILE",
    "RUN_RECORD_FILE",
    "feature_identity",
    "feature_mode",
    "load_feature_table",
    "load_features",
    "overlap_report",
    "pair_records",
    "role_record",
    "rows_for",
    "selection",
    "sha256_file",
]