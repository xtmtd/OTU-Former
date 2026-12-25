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
    """Run strict preflight feature repair inside the strict runtime context."""
    from otuformer.utils.reproducibility import deterministic_context

    with deterministic_context(
        bool(values.get("deterministic", False)),
        device=values.get("device", "auto") or "auto",
    ):
        return _prepare(operation, values, explicit=explicit)


def _prepare(operation: str, values: Mapping[str, Any], *, explicit=frozenset()) -> dict[str, Any]:
    """Read and validate semantic inputs before the final output is mutated."""
    if operation == "evaluate":
        from .commands import prepare_evaluate

        return prepare_evaluate(values)

    from itertools import combinations

    from .commands import validate_training_controls

    resolved_warmup = None
    if operation == "train":
        resolved_warmup = validate_training_controls(values, explicit)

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
    journal = None
    batch_binding = None
    feature_values = values
    if operation == "train" and values.get("resume"):
        from .snapshots import peek_snapshot_settings

        try:
            saved_settings = peek_snapshot_settings(Path(values["resume"]))
        except Exception:
            saved_settings = None
        if isinstance(saved_settings, dict):
            feature_values = {
                **values,
                "feature_layer_preset": saved_settings.get("feature_layer_preset"),
                "feature_aggregation": saved_settings.get("feature_aggregation"),
                "feature_patch_pool": bool(
                    saved_settings.get("feature_patch_pool", False)
                ),
            }
    prepared = prepare_features(
        feature_values, classification=operation in ("predict", "calibrate")
    )
    if resolved_warmup is not None:
        prepared["_resolved_warmup_epochs"] = resolved_warmup
    classification_recipe = None
    if operation in ("predict", "calibrate") and prepared.get("_encoder") is not None:
        from .multiscale import classification_inference_recipe

        sizes = tuple(prepared.get("_classification_sizes") or ())
        if not sizes:
            sizes = (int(prepared["_encoder"].identity.image_size),)
        classification_recipe = classification_inference_recipe(
            int(sizes[0]),
            sizes,
            eval_transform=str(values.get("eval_transform", "center-crop")),
            gallery=bool(cosine),
        )
        prepared["_classification_sizes"] = list(sizes)
        prepared["_classification_recipe"] = classification_recipe
    identity = prepared["_feature_identity"]
    prepared_encoder = prepared.get("_encoder")
    if operation in ("predict", "calibrate") and values.get("head"):
        from .head import peek_head_readout_binding
        from otuformer.vision.readout_artifact import (
            load_readout_artifact,
            load_readout_artifact_path,
        )
        from .features import readout_feature_context
        from otuformer.vision.features import cls_feature_contract_sha256
        from otuformer.vision.cls_readout import ClsReadout

        head_path = Path(values["head"])
        raw_binding = peek_head_readout_binding(head_path)
        if raw_binding is not None:
            if values.get("embeddings") or prepared_encoder is None:
                raise ValueError(
                    "a readout head requires --checkpoint with "
                    "--input-images-dir; --embeddings is not a readout input"
                )
            eval_transform = str(values.get("eval_transform", "center-crop"))
            readout_artifact = load_readout_artifact(
                head_path.parent, raw_binding,
            )
            contract = readout_artifact.contract
            actual_context = readout_feature_context(
                prepared_encoder,
                contract,
                eval_transform=eval_transform,
            )
            for field in ("encoder_sha256", "encoder_format", "branch", "input_hw", "eval_transform", "patch_hw", "patch_grid_hw", "prefix_tokens", "register_tokens", "adapted_backbone_sha256"):
                if readout_artifact.feature_context.get(field) != actual_context.get(field):
                    raise ValueError(
                        f"readout artifact feature_context {field} does not match the loaded encoder"
                    )
            # Source checkpoint provenance is checked when the encoder records it.
            if prepared_encoder.identity.source_kind != "final-cls-encoder" and readout_artifact.feature_context.get("source_checkpoint_sha256") != actual_context.get("source_checkpoint_sha256"):
                raise ValueError(
                    "readout artifact feature_context source_checkpoint_sha256 does not match the source checkpoint"
                )
            descriptor = contract.representation_paths[0]
            identity.update(
                width=int(contract.representations[0].channels),
                layer="backbone.readout.global_cls",
                norm="backbone final norm, readout aggregation",
                cls_feature_contract_sha256=cls_feature_contract_sha256(contract),
                readout_descriptor=descriptor,
            )
            prepared["_feature_identity"] = identity
            prepared["_readout_artifact"] = readout_artifact
            prepared["_readout_contract"] = contract
            prepared["_readout_module"] = ClsReadout(contract, readout_artifact.fitted_state or None)
    if operation in ("retrieve", "knn") and values.get("readout_artifact"):
        from otuformer.vision.readout_artifact import load_readout_artifact_path
        from .features import readout_feature_context
        from otuformer.vision.features import cls_feature_contract_sha256
        from otuformer.vision.cls_readout import ClsReadout

        if values.get("embeddings") or prepared_encoder is None:
            raise ValueError(
                "--readout-artifact requires --checkpoint with --input-images-dir"
            )
        eval_transform = str(values.get("eval_transform", "center-crop"))
        readout_artifact = load_readout_artifact_path(Path(values["readout_artifact"]))
        contract = readout_artifact.contract
        actual_context = readout_feature_context(
            prepared_encoder, contract, eval_transform=eval_transform
        )
        for field in ("encoder_sha256", "encoder_format", "branch", "input_hw", "eval_transform", "patch_hw", "patch_grid_hw", "prefix_tokens", "register_tokens", "adapted_backbone_sha256"):
            if readout_artifact.feature_context.get(field) != actual_context.get(field):
                raise ValueError(
                    f"readout artifact feature_context {field} does not match the loaded encoder"
                )
        if prepared_encoder.identity.source_kind != "final-cls-encoder" and readout_artifact.feature_context.get("source_checkpoint_sha256") != actual_context.get("source_checkpoint_sha256"):
            raise ValueError(
                "readout artifact feature_context source_checkpoint_sha256 does not match the source checkpoint"
            )
        identity.update(
            width=int(contract.representations[0].channels),
            layer="backbone.readout.global_cls",
            norm="backbone final norm, readout aggregation",
            cls_feature_contract_sha256=cls_feature_contract_sha256(contract),
            readout_descriptor=contract.representation_paths[0],
        )
        prepared["_feature_identity"] = identity
        prepared["_readout_artifact"] = readout_artifact
        prepared["_readout_contract"] = contract
        prepared["_readout_module"] = ClsReadout(contract, readout_artifact.fitted_state or None)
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
        head = load_head(
            head_path,
            feature_identity=identity,
            encoder_binding=prepared.get("_encoder_binding"),
            readout_root=head_path.parent if prepared.get("_readout_artifact") is not None else None,
            readout_contract=prepared.get("_readout_contract"),
            readout_context=(
                prepared["_readout_artifact"].feature_context
                if prepared.get("_readout_artifact") is not None
                else None
            ),
        )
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
            gallery_pending = gallery is not None and table is None and operation == "predict"
            gallery_record = None if gallery is None else (
                gallery_identity(table, gallery) if table is not None
                else {"gallery_selection_sha256": gallery.source_sha256}
            )
            artifact.check_compatible(
                head_identity=_head_identity(head_path, head),
                feature_identity={name: value for name, value in identity.items() if name != "sha256"},
                gallery_identity=gallery_record,
                scoring_algorithm="exact-cosine",
                inference_recipe=classification_recipe,
                gallery_pending=gallery_pending,
            )
            if gallery_pending and not values.get("resume"):
                from .context import (
                    fused_descriptor_table,
                    load_classification_view_tables,
                    load_features,
                )

                full_values = {**values, **prepared}
                staged = []
                if (
                    classification_recipe is not None
                    and len(classification_recipe["sizes"]) > 1
                ):
                    gallery_tables, _ = load_classification_view_tables(
                        full_values,
                        gallery,
                        classification_recipe["sizes"],
                        staged=staged,
                    )
                    gallery_table = fused_descriptor_table(
                        gallery_tables,
                        gallery,
                        source_path=Path(values["checkpoint"]),
                        identity=prepared["_encoder"].identity.as_record(),
                    )
                else:
                    gallery_table, gallery_settings = load_features(
                        full_values, role_selection=gallery
                    )
                    for key, vector in zip(
                        gallery.ids, gallery_table.matrix, strict=True
                    ):
                        staged.append(
                            (
                                gallery.role,
                                key,
                                vector,
                                {
                                    "settings": gallery_settings,
                                    "identity": gallery_table.identity,
                                },
                            )
                        )
                prepared.setdefault("_staged_features", []).extend(staged)
                artifact.check_compatible(
                    head_identity=_head_identity(head_path, head),
                    feature_identity={
                        name: value for name, value in identity.items() if name != "sha256"
                    },
                    gallery_identity=gallery_identity(gallery_table, gallery),
                    scoring_algorithm="exact-cosine",
                    inference_recipe=classification_recipe,
                )
            prepared["_calibration"] = artifact
    if operation in ("predict", "retrieve", "knn"):
        from .recovery import binding, validate_prediction_journal
        from ..batch_resume import BatchJournal

        batch_binding = binding(
            values,
            roles,
            operation=operation,
            inference_recipe=classification_recipe,
        )
        if values.get("resume"):
            journal = BatchJournal.open(
                Path(values["out_dir"]),
                operation=operation,
                binding=batch_binding,
                resume=True,
            )
            for name in (
                "predictions.csv", "probabilities.csv", "log_probabilities.csv",
                "logits.csv", "ranking.csv", "evidence.csv", "summary.json",
                "run_provenance.json", "logs",
            ):
                journal._safe_path(name)
            if operation == "predict":
                validate_prediction_journal(journal, classification_recipe)
            if (
                operation == "predict"
                and classification_recipe is not None
                and len(classification_recipe["sizes"]) > 1
            ):
                from .context import (
                    classification_base_identity,
                    validate_classification_view_cache,
                )

                for role in roles.values():
                    validate_classification_view_cache(
                        journal,
                        role,
                        classification_recipe["sizes"],
                        classification_recipe,
                        identity=classification_base_identity(prepared),
                    )
    if operation == "train":
        from .commands import preflight_training_scope, training_binding
        from .snapshots import prepare_resume

        binding = training_binding(identity, roles["train_data"], roles["val_data"])
        prepared["_training_binding"] = binding
        if values.get("resume"):
            prepared["_resume"] = prepare_resume(values["resume"], values["out_dir"], values, explicit, binding)
            binding = prepared["_resume"]["binding"]
            prepared["_training_binding"] = binding
            prepared["_feature_identity"] = binding["feature_identity"]
            if prepared["_resume"].get("reproducibility_options"):
                prepared["_reproducibility_overrides"] = dict(
                    prepared["_resume"]["reproducibility_options"]
                )
            # The recorded LR groups must describe this invocation's trainable
            # set before cleanup or optimizer loading.
            preflight_training_scope(values, prepared)
        # Omitted controls inherit the saved values, so the effective scope
        # (never the raw call-site default) drives the remaining checks.
        effective_blocks = int(
            (prepared.get("_resume") or {}).get("settings", {}).get(
                "trainable_blocks", values.get("trainable_blocks")
            )
            or 0
        )
        if effective_blocks > 0:
            backbone = getattr(prepared["_encoder"].encoder, "backbone", None)
            blocks = getattr(backbone, "blocks", None)
            available = 0 if blocks is None else len(blocks)
            if effective_blocks > available:
                raise ValueError(
                    f"--trainable-blocks={effective_blocks} exceeds the "
                    f"{available} transformer blocks of the resolved backbone"
                )
        from .commands import validate_deployment_destinations

        validate_deployment_destinations(
            Path(values["out_dir"]), online=effective_blocks > 0
        )
    prepared["_prepared_roles"] = roles
    if batch_binding is not None:
        prepared["_batch_binding"] = batch_binding
        prepared["_batch_resume"] = journal
        # Stage repairs until saved calibration compatibility is proved.
        if journal is not None and values.get("checkpoint") and artifact is not None:
            from .context import fused_descriptor_table, load_classification_view_tables
            from .recovery import load_feature_rows
            recovered = {}
            staged = []
            if (
                operation == "predict"
                and classification_recipe is not None
                and len(classification_recipe["sizes"]) > 1
            ):
                gallery = roles.get("gallery_data")
                gallery_record = None
                if gallery is not None:
                    gallery_tables, _ = load_classification_view_tables(
                        {**values, **prepared},
                        gallery,
                        classification_recipe["sizes"],
                        journal=journal,
                        staged=staged,
                    )
                    gallery_table = fused_descriptor_table(
                        gallery_tables,
                        gallery,
                        source_path=Path(values["checkpoint"]),
                    )
                    gallery_record = gallery_identity(gallery_table, gallery)
                artifact.check_compatible(
                    head_identity=_head_identity(Path(values["head"]), prepared["_head"]),
                    feature_identity={k: v for k, v in identity.items() if k != "sha256"},
                    gallery_identity=gallery_record,
                    scoring_algorithm="exact-cosine",
                    inference_recipe=classification_recipe,
                )
                prepared["_staged_features"] = staged
            else:
                for role in roles.values():
                    recovered[role.role] = load_feature_rows({**values, **prepared}, role, journal, staged=staged)
                gallery = roles.get("gallery_data")
                artifact.check_compatible(
                    head_identity=_head_identity(Path(values["head"]), prepared["_head"]),
                    feature_identity={k: v for k, v in identity.items() if k != "sha256"},
                    gallery_identity=gallery_identity(recovered["gallery"][0], gallery) if gallery else None,
                    scoring_algorithm="exact-cosine",
                    inference_recipe=classification_recipe,
                )
                prepared["_recovered_features"] = recovered
                prepared["_staged_features"] = staged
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
    merged = {**values, **(prepared or {})}
    if prepared and prepared.get("_reproducibility_overrides"):
        merged.update(prepared["_reproducibility_overrides"])
    journal = merged.get("_batch_resume")
    if operation in ("predict", "retrieve", "knn"):
        from ..batch_resume import BatchJournal
        from .context import RUN_RECORD_FILE
        from .recovery import commit_feature, verify_sources
        if journal is None:
            journal = BatchJournal.open(out_dir, operation=operation, binding=merged["_batch_binding"], resume=False)
        merged["_batch_resume"] = journal
        verify_sources(journal)
        journal.invalidate_publication()
        (out_dir / RUN_RECORD_FILE).unlink(missing_ok=True)
        for item in merged.get("_staged_features", []):
            if len(item) == 5:
                stage, role, key, vector, metadata = item
            else:
                role, key, vector, metadata = item
                stage = "feature"
            commit_feature(journal, role, key, vector, metadata, stage=stage)
    record = _run_handler(operation, handlers, merged, out_dir)
    if journal is not None:
        verify_sources(journal)
        files = [out_dir / item["path"] for item in record.get("artifacts", [])]
        journal.commit_publication(record=out_dir / RUN_RECORD_FILE, files=files)
    return record


def _run_handler(operation, handlers, merged, out_dir):
    from ...utils.reproducibility import deterministic_context

    with deterministic_context(
        bool(merged.get("deterministic")), device=merged.get("device") or "auto"
    ):
        return handlers[operation](merged, out_dir)
