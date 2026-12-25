"""Selection, feature-source and role helpers shared by the leaf commands.

Kept separate from the operations themselves so a leaf's file reads as its
behaviour, not its plumbing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from .artifacts import sha256_file
from .data import FeatureTable, Selection, inspect_role_pair, validate_selection
from .features import FeatureBatch, extract_final_cls, prepare_encoder

PREDICTIONS_FILE = "predictions.csv"
EVIDENCE_FILE = "evidence.csv"
RANKING_FILE = "ranking.csv"
HEAD_FILE = "head.pth"
ENCODER_FILE = "encoder.pth"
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
        **(table.identity if table is not None and table.identity else {"source_verification": "user_declared_unverified"}),
        "mode": "embedding_csv",
        "feature_id": values.get("feature_id"),
    }
    if table is not None:
        identity["width"] = table.dimensions
        identity["sha256"] = table.sha256
    if values.get("_feature_identity"):
        from .data import merge_feature_sources

        identity.update(merge_feature_sources([identity, values["_feature_identity"]]))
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
    prepared_roles = values.get("_prepared_roles", {})
    if key in prepared_roles:
        return prepared_roles[key]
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
        input_columns=(values.get("include_input_column") or [])
        if "include_input_column" in values and role in ("input", "query") else None,
    )


def prepare_features(values: Mapping[str, Any], *, classification: bool = False):
    """Read a feature source once and resolve its identity before execution."""
    raw_tta = values.get("tta_scales") or ()
    if raw_tta and not values.get("checkpoint"):
        raise ValueError(
            "--tta-scales requires --checkpoint with --input-images-dir; "
            "pure table ranking does not acquire multi-scale inference"
        )
    if values.get("checkpoint"):
        prepared_encoder = prepare_encoder(
            Path(values["checkpoint"]),
            branch=str(values.get("feature_branch", "teacher")),
            eval_transform=str(values.get("eval_transform", "center-crop")),
            model_name="vit_tiny_patch16_224",
            image_size=None,
            branch_explicit=bool(values.get("_branch_explicit")),
        )
        identity = prepared_encoder.identity.as_record()
        identity["feature_id"] = values.get("feature_id")
        result = {
            "_encoder": prepared_encoder,
            "_feature_identity": identity,
            "_encoder_binding": prepared_encoder.binding,
        }
        from .features import readout_choice_from_values, readout_contract_for_encoder
        from otuformer.vision.features import cls_feature_contract_sha256
        from otuformer.constants import EVAL_TRANSFORM_CHOICES

        choice = readout_choice_from_values(values)
        if not choice.is_default_final_cls:
            eval_transform = str(values.get("eval_transform", "center-crop"))
            size = int(prepared_encoder.identity.image_size)
            contract = readout_contract_for_encoder(
                prepared_encoder, size, eval_transform, choice
            )
            descriptor = contract.representation_paths[0]
            identity.update(
                width=int(contract.representations[0].channels),
                layer="backbone.readout.global_cls",
                norm="backbone final norm, readout aggregation",
                cls_feature_contract_sha256=cls_feature_contract_sha256(contract),
                readout_descriptor=descriptor,
            )
            result["_feature_identity"] = identity
            result["_readout_choice"] = choice
            result["_readout_contract"] = contract
        if raw_tta:
            from .features import _normalize_classify_tta_scales
            from otuformer.vision.inference_views import plan_inference_sizes
            from otuformer.vision.global_multiscale import descriptor_inference_recipe
            from otuformer.utils.size import resolve_backbone_patch_size

            requested = _normalize_classify_tta_scales(raw_tta)
            patch_size = resolve_backbone_patch_size(prepared_encoder.encoder)
            if patch_size is None:
                raise ValueError(
                    "--tta-scales cannot adapt a source without a declared patch size"
                )
            base_size = int(prepared_encoder.identity.image_size)
            sizes = plan_inference_sizes(
                base_size, requested, patch_size=int(patch_size)
            )
            recipe = descriptor_inference_recipe(
                base_size,
                sizes,
                str(values.get("eval_transform", "center-crop")),
            )
            if classification:
                result["_classification_sizes"] = sizes
            else:
                identity["inference_recipe"] = dict(recipe)
                result["_feature_identity"] = identity
                result["_inference_recipe"] = recipe
                result["_tta_sizes"] = sizes
        else:
            result["_classification_sizes"] = (
                int(prepared_encoder.identity.image_size),
            ) if classification else None
        return result
    entries = values["embeddings"]
    paths = entries if isinstance(entries, (list, tuple)) else [entries]
    table = load_feature_tables([Path(p) for p in paths])
    return {"_prepared_feature_table": table, "_feature_identity": feature_identity(values, table)}


def requested_values(values: Mapping[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in values.items() if not name.startswith("_")}


def load_features(
    values: Mapping[str, Any],
    *,
    role_selection: Selection,
    epoch: int | None = None,
    on_batch=None,
) -> tuple[FeatureTable, dict[str, Any]]:
    """Load one role's features in whichever mode the invocation selected."""
    recovered = values.get("_recovered_features", {}).get(role_selection.role)
    if recovered is not None:
        return recovered
    if values.get("checkpoint") and values.get("_readout_artifact") is not None:
        from .features import extract_cls_readout_features

        batch = extract_cls_readout_features(
            role_selection,
            prepared=values["_encoder"],
            contract=values["_readout_contract"],
            artifact=values["_readout_artifact"],
            readout=values.get("_readout_module"),
            batch_size=int(values.get("batch_size", 32)),
            device=str(values.get("device", "auto")),
            eval_transform=str(values.get("eval_transform", "center-crop")),
            num_workers=int(values.get("num_workers", 4)),
            progress=values.get("_encoder") is not None,
            tta_scales=tuple(values.get("tta_scales") or ()),
        )
        return batch.table, batch.settings
    if values.get("checkpoint") and values.get("_batch_resume") is not None:
        from .recovery import load_feature_rows
        return load_feature_rows(values, role_selection, values["_batch_resume"])
    if values.get("checkpoint"):
        batch: FeatureBatch = extract_final_cls(
            Path(values["checkpoint"]),
            role_selection,
            branch=str(values.get("feature_branch", "teacher")),
            batch_size=int(values.get("batch_size", 32)),
            device=str(values.get("device", "auto")),
            eval_transform=str(values.get("eval_transform", "center-crop")),
            num_workers=int(values.get("num_workers", 4)),
            prepared=values.get("_encoder"),
            progress=values.get("_encoder") is not None,
            augmentation=values.get("augmentation", "none") if epoch is not None else "none",
            seed=int(values.get("seed", 42)), epoch=epoch,
            on_batch=on_batch,
            tta_scales=tuple(values.get("tta_scales") or ()),
        )
        return batch.table, batch.settings
    entries = values["embeddings"]
    table = values.get("_prepared_feature_table")
    if table is None:
        paths = [Path(item) for item in entries] if isinstance(entries, (list, tuple)) else [Path(entries)]
        table = load_feature_tables(paths)
        rows_for(table, role_selection)
    return table, {
        "feature_mode": "embedding_csv",
        "feature_id": values.get("feature_id"),
        "feature_tables": [str(Path(item)) for item in (entries if isinstance(entries, (list, tuple)) else [entries])],
        "feature_table_sha256": table.sha256,
        "feature_width": table.dimensions,
        "feature_identity": feature_identity(values, table),
        "rows": len(table.ids),
    }


def load_feature_table(path: Path) -> FeatureTable:
    from .data import load_feature_table as _load

    return _load(path)


def load_feature_tables(paths):
    from .data import load_feature_tables as _load

    return _load(paths)


def _encode_classification_view(values, selection, size):
    prepared = values["_encoder"]
    batch_size = int(values.get("batch_size", 32))
    device = str(values.get("device", "auto"))
    eval_transform = str(values.get("eval_transform", "center-crop"))
    num_workers = int(values.get("num_workers", 4))
    progress = values.get("_encoder") is not None
    artifact = values.get("_readout_artifact")
    if artifact is not None:
        from .features import _view_cls_readout_contract, extract_cls_readout_features

        contract = _view_cls_readout_contract(values["_readout_contract"], int(size))
        batch = extract_cls_readout_features(
            selection,
            prepared=prepared,
            contract=contract,
            artifact=artifact,
            readout=None if artifact is not None else values.get("_readout_module"),
            batch_size=batch_size,
            device=device,
            eval_transform=eval_transform,
            num_workers=num_workers,
            progress=progress,
        )
    else:
        from .features import extract_final_cls_views

        batch = extract_final_cls_views(
            selection,
            prepared=prepared,
            sizes=[int(size)],
            batch_size=batch_size,
            device=device,
            eval_transform=eval_transform,
            num_workers=num_workers,
            progress=progress,
        )[0]
    settings = dict(batch.settings)
    settings.update(
        {
            "checkpoint": str(values.get("checkpoint", "")),
            "branch": str(values.get("feature_branch", "teacher")),
            "feature_identity": prepared.identity.as_record(),
        }
    )
    return batch.table, settings, batch.table.identity or prepared.identity.as_record()


def classification_base_identity(values) -> dict[str, Any]:
    """The feature identity shared by every multi-view row for this request."""
    prepared = values["_encoder"]
    base_identity = prepared.identity.as_record()
    readout_contract = values.get("_readout_contract")
    if readout_contract is not None:
        from otuformer.vision.features import cls_feature_contract_sha256

        base_identity.update(
            {
                "width": int(readout_contract.representations[0].channels),
                "layer": "backbone.readout.global_cls",
                "norm": "backbone final norm, readout aggregation",
                "cls_feature_contract_sha256": cls_feature_contract_sha256(
                    readout_contract
                ),
                "readout_descriptor": readout_contract.representation_paths[0],
            }
        )
    return base_identity


def validate_classification_view_cache(
    journal, role_selection, sizes, recipe, *, identity=None
) -> None:
    """Reject incompatible recovered view metadata before any output mutation."""
    if journal is None:
        return
    for raw_size in sizes:
        size = int(raw_size)
        stage = f"feature:view:{size}"
        for key in role_selection.ids:
            value = journal.read_unit(stage, f"{role_selection.role}:{key}")
            if not value:
                continue
            if value.get("view_size") != size:
                raise ValueError(
                    "recovered multi-view feature rows were encoded at a "
                    "different view size; use a new output directory"
                )
            if value.get("inference_recipe") != recipe:
                raise ValueError(
                    "recovered multi-view feature rows were encoded with a "
                    "different inference recipe; use a new output directory"
                )
            if identity is not None and value.get("identity") not in (None, identity):
                raise ValueError(
                    "recovered multi-view feature rows were encoded with a "
                    "different feature identity, readout or position policy; "
                    "use a new output directory"
                )


def load_classification_view_tables(
    values: Mapping[str, Any],
    role_selection: Selection,
    sizes: Sequence[int],
    *,
    journal=None,
    staged=None,
) -> tuple[list[FeatureTable], dict[str, Any]]:
    """Encode/recover each classification view independently."""
    import numpy as np

    from .features import build_feature_table
    from .recovery import commit_feature, feature_row_generation, subset

    recipe = values.get("_classification_recipe")
    prepared = values["_encoder"]
    base_identity = classification_base_identity(values)
    source_path = (
        Path(role_selection.image_root)
        if role_selection.image_root is not None
        else Path("features")
    )
    tables: list[FeatureTable] = []
    first_settings: dict[str, Any] = {}
    for raw_size in sizes:
        size = int(raw_size)
        stage = f"feature:view:{size}"
        recovered: dict[str, np.ndarray] = {}
        cached_settings = None
        if journal is not None:
            for key in role_selection.ids:
                value = journal.read_unit(stage, f"{role_selection.role}:{key}")
                if not value:
                    continue
                if value.get("view_size") != size:
                    raise ValueError(
                        "recovered multi-view feature rows were encoded at a "
                        "different view size; use a new output directory"
                    )
                if value.get("inference_recipe") != recipe:
                    raise ValueError(
                        "recovered multi-view feature rows were encoded with a "
                        "different inference recipe; use a new output directory"
                    )
                if value.get("identity") not in (None, base_identity):
                    raise ValueError(
                        "recovered multi-view feature rows were encoded with a "
                        "different feature identity, readout or position policy; "
                        "use a new output directory"
                    )
                try:
                    vector = np.load(
                        journal._safe_path(value["path"]), allow_pickle=False
                    )
                    if (
                        vector.ndim != 1
                        or not np.isfinite(vector).all()
                        or vector.dtype.kind != "f"
                    ):
                        raise ValueError("invalid recovered view feature")
                    if vector.shape[0] != int(value["width"]) or feature_row_generation(
                        role_selection.role, key, vector
                    ) != value["generation"]:
                        raise ValueError("recovered view feature identity mismatch")
                    recovered[key] = vector
                    if cached_settings is None and isinstance(
                        value.get("settings"), dict
                    ):
                        cached_settings = dict(value["settings"])
                except (ValueError, OSError, KeyError):
                    pass
        missing = [key for key in role_selection.ids if key not in recovered]
        if missing:
            missing_selection = subset(role_selection, missing)
            table, settings, _identity = _encode_classification_view(
                values, missing_selection, size
            )
            if cached_settings is None:
                cached_settings = dict(settings)
            by_id = {
                str(key): np.asarray(vector, dtype=np.float64)
                for key, vector in zip(table.ids, table.matrix)
            }
            if set(by_id) != set(missing):
                raise ValueError(
                    "multi-scale encoder returned features for the wrong selection"
                )
            for key in missing:
                vector = by_id[key]
                if not np.isfinite(vector).all():
                    raise ValueError(
                        "multi-scale encoder returned a nonfinite feature"
                    )
                recovered[key] = vector
                value = {
                    "view_size": size,
                    "inference_recipe": recipe,
                    "settings": settings,
                    "identity": base_identity,
                }
                if staged is not None:
                    staged.append(
                        (stage, role_selection.role, key, vector, value)
                    )
                elif journal is not None:
                    commit_feature(
                        journal,
                        role_selection.role,
                        key,
                        vector,
                        value,
                        stage=stage,
                    )
        widths = {int(value.shape[0]) for value in recovered.values()}
        if len(widths) > 1:
            raise ValueError("multi-scale view features disagree on width")
        matrix = np.stack(
            [recovered[key] for key in role_selection.ids], axis=0
        )
        table = build_feature_table(
            matrix,
            list(role_selection.ids),
            source_path,
            identity=base_identity,
        )
        tables.append(table)
        if cached_settings is not None and not first_settings:
            first_settings = dict(cached_settings)
    if not tables:
        raise ValueError("classification requires at least one feature view")
    if not first_settings:
        first_settings = {"checkpoint": str(values.get("checkpoint", ""))}
    first_settings.update(
        {
            "effective_image_size": int(sizes[0]),
            "view_image_sizes": [int(size) for size in sizes],
            "tta_scales": [int(size) for size in sizes[1:]],
        }
    )
    if recipe is not None:
        first_settings["inference_recipe"] = dict(recipe)
    return tables, first_settings


def fused_descriptor_table(tables, role_selection, *, source_path, identity=None):
    """Task 9 mean-l2 reduction over already encoded classification views."""
    import numpy as np
    import torch
    from otuformer.vision.global_multiscale import mean_l2_descriptors
    from .features import build_feature_table

    if len(tables) == 1:
        return tables[0]
    matrices = [
        torch.from_numpy(np.ascontiguousarray(table.matrix, dtype=np.float64))
        for table in tables
    ]
    fused = mean_l2_descriptors(matrices).numpy()
    return build_feature_table(
        fused,
        list(role_selection.ids),
        Path(source_path),
        identity=identity,
    )


def gallery_identity(table: FeatureTable, sel: Selection) -> dict[str, Any]:
    """Identity of only the ordered gallery rows and their consumed values."""
    import hashlib
    import numpy as np

    index = table.row_index()
    positions = [index[sample_id] for sample_id in sel.ids]
    digest = hashlib.sha256()
    for sample_id in sel.ids:
        encoded = sample_id.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    values = np.ascontiguousarray(table.matrix[positions], dtype=np.float64)
    digest.update(values.tobytes())
    return {
        "gallery_sha256": digest.hexdigest(),
        "gallery_selection_sha256": sel.source_sha256,
    }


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
    *, group_column: str | None = None,
) -> dict[str, Any]:
    """Compare one test selection with a recorded prior role, without guessing.

    A record that predates id evidence cannot be verified; the report says which
    identity type was unavailable instead of returning a pass (design §4.1).
    """
    prior_ids = prior.get("ids")
    ids_present = isinstance(prior_ids, list)
    prior_ids = prior_ids if ids_present else []
    valid_ids = [item for item in prior_ids if isinstance(item, str) and item.strip()]
    valid = (ids_present and bool(valid_ids) and len(valid_ids) == len(prior_ids) == len(set(valid_ids))
             and type(prior.get("rows")) is int and prior["rows"] == len(valid_ids))
    overlap_ids = sorted(set(test_ids) & set(valid_ids))
    report: dict[str, Any] = {
        "verified_by_id": valid,
        "overlap_ids": len(overlap_ids),
        "example_id": overlap_ids[0] if overlap_ids else None,
    }
    if not valid:
        report["unverified"] = ["id_inventory"]
    prior_groups = prior.get("groups")
    groups_present = isinstance(prior_groups, list)
    valid_groups = [item for item in (prior_groups if groups_present else []) if isinstance(item, str) and item.strip()]
    if (test_groups is not None and groups_present
            and group_column is not None and group_column == prior.get("group_column")):
        overlap_groups = sorted(set(test_groups) & set(valid_groups))
        report["verified_by_group"] = (bool(valid_groups) and len(valid_groups) == len(prior_groups)
                                       and bool(test_groups) and all(isinstance(item, str) and item.strip() for item in test_groups))
        if not report["verified_by_group"]:
            report.setdefault("unverified", []).append("group_inventory")
        report["overlap_groups"] = len(overlap_groups)
        report["example_group"] = overlap_groups[0] if overlap_groups else None
    else:
        report["verified_by_group"] = False
        report.setdefault("unverified", []).append("group")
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
                "overlap_images": len(check.overlap_images),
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
    "gallery_identity",
    "load_feature_table",
    "load_features",
    "overlap_report",
    "pair_records",
    "role_record",
    "rows_for",
    "selection",
    "sha256_file",
]