"""Operation dispatch for ``otuformer downstream classify`` leaves.

The CLI validates inputs and output safety first; this module maps an operation
name to the function that implements it. Imports are deferred so the leaf
callbacks stay light and an unknown name fails loudly instead of writing a half
artifact.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


def prepare(operation: str, values: Mapping[str, Any], *, explicit=frozenset()) -> dict[str, Any]:
    """Read and validate semantic inputs before the final output is mutated."""
    if operation == "evaluate":
        from .commands import prepare_evaluate

        return prepare_evaluate(values)

    from itertools import combinations

    from .commands import _calibration_artifact, _head_identity, _role_reuse_checks
    from .context import gallery_identity, prepare_features, selection
    from .data import check_role_pair, merge_feature_sources
    from .head import _validate_support, load_head
    from .neighbors import normalized_rows

    role_keys = {
        "train": (("train_data", "train"), ("val_data", "val")),
        "predict": (("input_data", "input"),),
        "retrieve": (("gallery_data", "gallery"), ("query_data", "query")),
        "knn": (("gallery_data", "gallery"), ("query_data", "query")),
        "calibrate": (("known_data", "known"),),
    }[operation]
    artifact = _calibration_artifact(Path(values["calibration"])) if values.get("calibration") else None
    cosine = (
        operation in ("retrieve", "knn")
        or values.get("reject_gallery_cosine") is not None
        or (artifact.method if artifact else values.get("score_method")) in ("gallery-cosine", "both")
    )
    if operation == "calibrate" and values.get("unknown_data"):
        role_keys += (("unknown_data", "unknown"),)
    if cosine and operation in ("calibrate", "predict"):
        role_keys += (("gallery_data", "gallery"),)

    roles = {key: selection(values, key, role) for key, role in role_keys}
    for first, second in combinations(roles.values(), 2):
        check_role_pair(first, second)
    if operation == "calibrate" and "unknown_data" in roles:
        from .commands import _check_calibration_classes

        _check_calibration_classes(roles["known_data"], roles["unknown_data"], roles["known_data"].ordered_labels)
    if "gallery_data" in roles and operation != "retrieve":
        gallery = roles["gallery_data"]
        if len(gallery.labels) != gallery.row_count:
            raise ValueError(f"gallery {gallery.path} must be labeled for {operation}")
    if operation == "train":
        train, val = roles["train_data"], roles["val_data"]
        if len(train.ordered_labels) < 2:
            raise ValueError("the closed-set head needs at least two classes in the training selection")
        _validate_support(train.ordered_labels, val.ordered_labels, train.ordered_labels)
    prepared = prepare_features(values)
    identity = prepared["_feature_identity"]
    table = prepared.get("_prepared_feature_table")
    if table is not None:
        index = table.row_index()
        for role in roles.values():
            missing = [sample_id for sample_id in role.ids if sample_id not in index]
            if missing:
                raise ValueError(f"selection {role.path} contains IDs absent from the feature table: {missing[:3]}")
        if cosine:
            from .data import FeatureTable

            for role in roles.values():
                selected_rows = [index[sample_id] for sample_id in role.ids]
                normalized_rows(FeatureTable(
                    path=table.path,
                    ids=tuple(role.ids),
                    matrix=table.matrix[selected_rows],
                    dimensions=table.dimensions,
                    metadata=table.metadata,
                    sha256=table.sha256,
                ))
    if operation in ("predict", "calibrate"):
        head_path = Path(values["head"])
        head = load_head(head_path, feature_identity=identity)
        sources = [identity, head.feature_identity]
        if artifact is not None:
            sources.append(artifact.feature_identity)
        identity = {**identity, **merge_feature_sources(sources)}
        prepared["_feature_identity"] = identity
        prepared["_head"] = head
        if operation == "calibrate":
            from .commands import _check_calibration_classes

            _check_calibration_classes(roles["known_data"], roles.get("unknown_data"), head.classes)
            _role_reuse_checks(head, roles["known_data"], roles.get("unknown_data"))
        if artifact is not None:
            gallery = roles.get("gallery_data")
            gallery_record = None if gallery is None else (
                gallery_identity(table, gallery) if table is not None
                else {"gallery_selection_sha256": gallery.source_sha256}
            )
            artifact.check_compatible(
                head_identity=_head_identity(head_path, head),
                feature_identity={name: value for name, value in identity.items() if name != "sha256"},
                gallery_identity=gallery_record,
                scoring_algorithm="exact-cosine",
            )
            prepared["_calibration"] = artifact
    if operation == "train":
        from .commands import training_binding
        from .snapshots import prepare_resume

        binding = training_binding(identity, roles["train_data"], roles["val_data"])
        prepared["_training_binding"] = binding
        if values.get("resume"):
            prepared["_resume"] = prepare_resume(values["resume"], values["out_dir"], values, explicit, binding)
            binding = prepared["_resume"]["binding"]
            prepared["_training_binding"] = binding
            prepared["_feature_identity"] = binding["feature_identity"]
    prepared["_prepared_roles"] = roles
    prepared["_protected_paths"] = [record.access_path for role in roles.values() for record in role.records]
    if table is not None:
        prepared["_protected_paths"].extend(table.source_paths)
    return prepared


def execute(
    operation: str, command: str, values: Mapping[str, Any], out_dir: Path,
    prepared: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one leaf operation using its preflight-prepared inputs."""
    from . import commands

    handlers = {
        "train": commands.run_train, "predict": commands.run_predict,
        "retrieve": commands.run_retrieve, "knn": commands.run_knn,
        "calibrate": commands.run_calibrate, "evaluate": commands.run_evaluate,
    }
    if operation not in handlers:
        raise ValueError(f"unknown downstream operation {operation!r} for '{command}'")
    if operation == "evaluate":
        return commands.run_evaluate(values, out_dir, prepared=prepared)
    return handlers[operation]({**values, **(prepared or {})}, out_dir)
