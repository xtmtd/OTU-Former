"""Finetune orchestration: the supervised finetune step sequence."""

from __future__ import annotations

import os

from otuformer.utils.checkpoint import (
    prune_numbered_checkpoints,
    ARCFACE_EMBEDDING_HEAD,
    PROJECTION_EMBEDDING_HEAD,
    recorded_register_count,
    resolve_checkpoint,
    resolve_checkpoint_embedding_head,
    resolve_projector_out_dim,
    save_checkpoint,
)
from typing import Any, Callable, Mapping, NamedTuple
from torch.utils.data import DataLoader
from pathlib import Path
import argparse
import copy
import json
import time
from otuformer.utils.logging import log_block
from otuformer.utils.progress import progress
from otuformer.utils.size import (
    _positive_int,
    resolve_backbone_native_size,
    resolve_training_image_size,
    validate_input_size,
)
import shutil
import torch
from .augmentation import (
    _finetune_register_plan,
    _select_augmentation_profile,
    _select_orientation_policy,
    _validate_augmentation_config,
)
from .dataset import (
    IndexedDataset,
    MetricDataset,
    build_finetune_augmentation_config,
)
from .finetune_support import (
    _apply_backbone_freeze,
    _resolve_trainable_blocks,
    # Kept importable from this module: existing tests patch/call
    # ``finetune_loop._freeze_backbone_blocks`` directly.
    _freeze_backbone_blocks,
    _validate_finetune_block_freeze,
)
from .finetune_support import (
    BatchIdTraceLogger,
    CB_DRW_BETA,
    CB_DRW_MAX_CLASS_WEIGHT,
    CB_DRW_RAMP_FRACTION,
    CB_DRW_START_FRACTION,
    LossDiagnosticsLogger,
    _accumulate_loss_diagnostics,
    _assert_pseudo_source_identity,
    _build_finetune_loss,
    _build_finetune_optimizer_for_layout,
    _declared_readout_width,
    _cb_drw_class_weights,
    _cb_drw_r_bar,
    _center_direction_cosine,
    _class_row_counts,
    _classify_finetune_source,
    _compact_hinge_stats,
    _compact_penalty_value,
    _compact_postfix,
    _effective_number_class_weights,
    _empty_loss_diagnostic_counts,
    _expert_path_identity,
    _expert_rows_from_csv,
    _finetune_optimizer_layout,
    _has_compact_penalty,
    _loss_report_lines,
    _prototype_centers,
    _prototype_k,
    _pseudo_source_status,
    _resolve_finetune_loss_config,
    _resolve_finetune_ssl_source,
    _resolved_finetune_identity,
    _rows_sha256,
    _select_finetune_embedding_head,
    _sha256_file,
    _train_manifest_sha256,
    _validate_finetune_embedding_dim,
    _validate_finetune_resume,
    _validate_finetune_resume_source,
    _warn_pseudo_resume_drift,
    finetune_lr_descriptors,
    resolve_finetune_lr_controls,
    saved_finetune_lr_descriptors,
    _weighted_ce,
    _UNLOADED,
    _write_pseudo_outputs,
    finetune_payload_for,
    preflight_finetune_source,
    resolve_pseudo_ssl_source,
    take_finetune_handoff,
)
from otuformer.training.lr_ledger import (
    apply_group_lr,
    build_group_lr_state,
    extend_group_lr_state,
    validate_group_lr_state,
)
from otuformer.vision.model import (
    ArcFaceEmbeddingHead,
    OTUFormerEncoder,
)
from .reporting import (
    EnhancedMetricsLogger,
    InstantMetricsLogger,
    _compute_and_log_all_metrics,
    _compute_grad_norm,
    _compute_instant_metrics,
    csv_data_row_count,
    prepare_evaluation_manifest,
    protected_evaluation_inputs,
)
from .epoch_reporting import (
    EpochSummary,
    format_epoch_summary,
    format_training_end,
    format_training_start,
)
from .runtime import (
    _phase_done,
    _phase_start,
    _resolve_device,
    _set_cpus,
    _set_seed,
    warn_if_mps_fallback_unarmed,
)
from ..utils.reproducibility import (
    capture_rng_state,
    deterministic_context,
    inherit_replay_options,
    loader_generator,
    make_reproducibility_settings,
    resolve_deterministic_device,
    restore_rng_state,
    seed_dataloader_worker,
    prepare_runtime_rng_state_for_target,
    validate_resume_reproducibility,
)


def resolve_finetune_resume_options(
    ckpt: Mapping[str, Any],
    *,
    requested: Mapping[str, Any],
    explicit: frozenset[str] | set[str],
    label: str = "finetune resume",
) -> tuple[dict[str, Any], torch.Tensor | None, Mapping[str, Any] | None]:
    """Resolve omitted replay options and validate complete resume state."""
    cfg = ckpt.get("config")
    saved_repro = cfg.get("reproducibility") if isinstance(cfg, Mapping) else None
    effective = inherit_replay_options(
        saved_repro, requested=requested, explicit=explicit
    )
    resolved_device = (
        resolve_deterministic_device(effective["device"])
        if effective["deterministic"]
        else _resolve_device(str(effective["device"]))
    )
    current = make_reproducibility_settings(
        seed=int(effective["seed"]),
        deterministic=bool(effective["deterministic"]),
        backend=resolved_device.type,
        batch_size=int(effective["batch_size"]),
        num_workers=int(effective["num_workers"]),
        cpu_threads=int(effective["cpu_threads"]),
    )
    saved, loader_state = validate_resume_reproducibility(
        saved_repro,
        ckpt.get("loader_rng_state"),
        current_settings=current,
        label=label,
    )
    strict = bool(
        current["deterministic"]
        or (isinstance(saved, Mapping) and saved.get("deterministic") is True)
    )
    saved_rng = ckpt.get("rng_state")
    saved_runtime_rng: dict[str, object] | None = None
    if saved_rng is None:
        if strict:
            raise ValueError(f"{label} strict replay requires saved rng_state")
        if saved is not None:
            raise ValueError(
                f"{label} has reproducibility settings but no runtime rng_state"
            )
        print(
            f"[Warning] {label} has no saved rng_state; continuing best-effort."
        )
    else:
        saved_runtime_rng = prepare_runtime_rng_state_for_target(
            saved_rng,
            label=f"{label} rng_state",
            target_backend=resolved_device.type,
            saved_backend=(saved or {}).get("backend"),
        )
    effective["backend"] = resolved_device.type
    return effective, loader_state, saved_runtime_rng


def run_finetune(
    args: argparse.Namespace,
    *,
    explicit_options: frozenset[str] | set[str] | None = None,
    source_checkpoint: dict[str, Any] | None = None,
) -> None:
    if explicit_options is None:
        explicit_options = {"deterministic"} if bool(getattr(args, "deterministic", False)) else set()
    handoff = take_finetune_handoff(args)
    if getattr(args, "resume", None):
        if handoff.source_checkpoint is not _UNLOADED or source_checkpoint is None:
            source_checkpoint, _ = finetune_payload_for(handoff, Path(args.resume))
        from .finetune_support import preflight_finetune_reports, validate_finetune_resume_progress

        preflight_finetune_reports(Path(args.out_dir), source_checkpoint)
        resolve_finetune_lr_controls(
            schedule=getattr(args, "lr_schedule", None),
            warmup_epochs=getattr(args, "warmup_epochs", None),
            schedule_explicit=bool(getattr(args, "lr_schedule_explicit", False)),
            warmup_explicit=bool(getattr(args, "warmup_epochs_explicit", False)),
            saved_state=(source_checkpoint.get("config") or {}).get("lr_schedule_state"),
            resuming=True,
        )
        validate_finetune_resume_progress(source_checkpoint, int(args.finetune_epochs))
        effective, _, _ = resolve_finetune_resume_options(
            source_checkpoint,
            requested={
                "seed": int(args.seed),
                "deterministic": bool(getattr(args, "deterministic", False)),
                "batch_size": int(getattr(args, "batch_size", 32)),
                "num_workers": int(getattr(args, "num_workers", 4)),
                "device": str(args.device),
                "cpu_threads": int(args.cpus) if args.cpus > 0 else torch.get_num_threads(),
            },
            explicit=set(explicit_options),
        )
        for key in ("seed", "deterministic", "batch_size", "num_workers", "device"):
            setattr(args, key, effective[key])
        args.cpus = int(effective["cpu_threads"])
    with deterministic_context(bool(getattr(args, "deterministic", False)), device=args.device):
        return _run_finetune(args, explicit_options=explicit_options,
                             source_checkpoint=source_checkpoint, handoff=handoff)


def _run_finetune(args, *, explicit_options, source_checkpoint, handoff):
    # Take this invocation's private handoff before any check can raise, so a
    # rejected call never leaves an answer behind for a retry.
    if not hasattr(args, "batch_size"):
        args.batch_size = 32
    if not hasattr(args, "num_workers"):
        args.num_workers = 4
    _set_seed(args.seed)
    _set_cpus(args.cpus)
    device = _resolve_device(args.device)
    warn_if_mps_fallback_unarmed(device)
    print(f"Resolved device: {device}")

    current_reproducibility = make_reproducibility_settings(
        seed=int(args.seed),
        deterministic=bool(getattr(args, "deterministic", False)),
        backend=device.type,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        cpu_threads=torch.get_num_threads(),
    )
    saved_loader_state = None
    saved_runtime_rng = None

    resume_path = (
        Path(getattr(args, "resume", "")) if getattr(args, "resume", "") else None
    )
    trace_batch_ids = bool(getattr(args, "trace_batch_ids", False))
    pseudo_data = getattr(args, "pseudo_round_data", None)
    if resume_path is not None:
        ckpt_path = resume_path
    elif pseudo_data is not None:
        ckpt_path = Path(pseudo_data["ssl_checkpoint"])
    else:
        ckpt_path = Path(args.checkpoint)
    if handoff.source_checkpoint is not _UNLOADED:
        # The private handoff is path-bound and wins: a changed request reloads
        # instead of serving a payload read from another file.
        ckpt, bound = finetune_payload_for(handoff, ckpt_path)
    elif source_checkpoint is not None:
        # Independent callers may preload a payload themselves. Without the path
        # it came from, only the payload is reusable, never the decisions.
        ckpt, bound = source_checkpoint, False
    else:
        ckpt, bound = finetune_payload_for(handoff, ckpt_path)
    cfg = ckpt.get("config", {})
    if resume_path is not None:
        requested_options = {
            "seed": int(args.seed),
            "deterministic": bool(getattr(args, "deterministic", False)),
            "batch_size": int(args.batch_size),
            "num_workers": int(args.num_workers),
            "device": str(args.device),
            "cpu_threads": (
                int(args.cpus) if int(getattr(args, "cpus", 0)) > 0 else torch.get_num_threads()
            ),
        }
        effective, saved_loader_state, saved_runtime_rng = (
            resolve_finetune_resume_options(
                ckpt,
                requested=requested_options,
                explicit=set(explicit_options),
            )
        )
        changed = any(
            getattr(args, name, None) != value
            for name, value in (
                ("seed", effective["seed"]),
                ("deterministic", effective["deterministic"]),
                ("batch_size", effective["batch_size"]),
                ("num_workers", effective["num_workers"]),
                ("device", effective["device"]),
            )
        )
        args.seed = int(effective["seed"])
        args.deterministic = bool(effective["deterministic"])
        args.batch_size = int(effective["batch_size"])
        args.num_workers = int(effective["num_workers"])
        args.device = str(effective["device"])
        if changed:
            _set_seed(args.seed)
            _set_cpus(args.cpus)
            device = _resolve_device(args.device)
        current_reproducibility = make_reproducibility_settings(
            seed=int(args.seed),
            deterministic=bool(args.deterministic),
            backend=device.type,
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
            cpu_threads=torch.get_num_threads(),
        )
    source_kind = _classify_finetune_source(ckpt)
    previous_centers: torch.Tensor | None = None
    if resume_path is not None:
        _validate_finetune_resume_source(ckpt)
    # Identity/lineage validation happens before the output directory can be
    # created or cleared, for direct callers as well as the CLI. The CLI already
    # did it for this bound path and handed the result over, so the projector
    # validation model is not built twice.
    if not (bound and handoff.source_preflighted):
        preflight_finetune_source(
            ckpt, str(cfg.get("model_name") or args.model_name)
        )
    # Resume preserves the pair recorded in its own config; a new run derives it
    # from the loaded SSL/metric payload. Neither path reopens the SSL file.
    ssl_source_identity = _resolve_finetune_ssl_source(ckpt)
    if pseudo_data is not None and resume_path is None:
        # A new pseudo round cross-checks finetune#1's optional pair against the
        # original SSL payload this run actually initializes from.
        ssl_source_identity = resolve_pseudo_ssl_source(
            ckpt, pseudo_data.get("source_config") or {}
        )

    # The LR mode is settled before the output directory exists: an inactive or
    # contradictory control must not clear a previous run first.
    saved_lr_state = (
        cfg.get("lr_schedule_state") if resume_path is not None else None
    )
    lr_schedule, lr_warmup_epochs = resolve_finetune_lr_controls(
        schedule=getattr(args, "lr_schedule", None),
        warmup_epochs=getattr(args, "warmup_epochs", None),
        schedule_explicit=bool(getattr(args, "lr_schedule_explicit", False)),
        warmup_explicit=bool(getattr(args, "warmup_epochs_explicit", False)),
        saved_state=saved_lr_state,
        resuming=resume_path is not None,
    )
    print(
        f"LR schedule: {lr_schedule}"
        + (
            f" (warmup {lr_warmup_epochs:g} epoch(s))"
            if lr_schedule == "warmup-cosine"
            else ""
        )
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_name = cfg.get("model_name", args.model_name)
    # ``encoder_out_dim`` sizes the pretrained projector; the fine-tune
    # embedding width (``out_dim``) is resolved separately below so
    # ``--metric-embed-dim`` can resize the ArcFace head independently.
    encoder_out_dim = int(
        cfg.get("out_dim") or cfg.get("metric_embed_dim") or args.metric_embed_dim or 256
    )
    out_dim = getattr(args, "metric_embed_dim", None)
    if out_dim is None:
        out_dim = cfg.get("metric_embed_dim") or cfg.get("out_dim") or encoder_out_dim
    out_dim = int(out_dim)
    if resume_path is not None:
        _validate_finetune_embedding_dim(cfg, out_dim)
    finetune_image_size = resolve_training_image_size(ckpt)

    requested_profile = getattr(args, "augmentation", None)
    requested_policy = getattr(args, "orientation_policy", None)
    # ``--checkpoint`` starts a new run: the pretraining augmentation profile is
    # never inherited, but an omitted orientation policy still inherits the
    # pretraining checkpoint's saved policy.
    resume_ckpt = ckpt if resume_path is not None else None
    profile = _select_augmentation_profile(
        requested_profile, resume_ckpt, stage="finetune"
    )
    policy = _select_orientation_policy(
        requested_policy,
        ckpt,
        stage="finetune",
        resume=resume_path is not None,
    )
    augmentation_config = build_finetune_augmentation_config(
        profile, finetune_image_size, orientation_policy=policy
    )
    augmentation_config = _validate_augmentation_config(
        profile, augmentation_config, resume_ckpt, stage="finetune"
    )
    args.augmentation = profile
    args.orientation_policy = policy
    print(f"Augmentation profile: {profile}")
    print(
        "Augmentation config: "
        + json.dumps(augmentation_config, indent=2, sort_keys=True)
    )

    finetune_register_mode, fine_tune_register_tokens = _finetune_register_plan(
        ckpt, model_name, finetune_image_size, encoder_out_dim
    )
    model_kwargs: dict[str, Any] = {
        "model_name": model_name,
        "out_dim": encoder_out_dim,
        "img_size": finetune_image_size,
    }
    if finetune_register_mode == "added":
        model_kwargs.update(pretrained=False, reg_tokens=4)
    elif finetune_register_mode == "native":
        model_kwargs.update(pretrained=False)
    phase = _phase_start("model construction and device placement")
    model = OTUFormerEncoder(**model_kwargs).to(device)
    _phase_done("model construction and device placement", phase)
    validate_input_size(finetune_image_size, model, model_name)
    embedding_head = _select_finetune_embedding_head(ckpt)
    used_arcface_head = embedding_head == ARCFACE_EMBEDDING_HEAD
    if "model_state_dict" not in ckpt:
        raise ValueError(
            "Fine-tune checkpoint must contain 'model_state_dict'; "
            "ref-script checkpoints are readable by extract/export/cam only."
        )
    state_dict = ckpt["model_state_dict"]
    # ``center`` is SSL-only training state and is never read by fine-tuning;
    # dropping it keeps a resized embedding head loadable.
    state_dict = {key: value for key, value in state_dict.items() if key != "center"}
    if used_arcface_head:
        model.projector = ArcFaceEmbeddingHead(
            model.backbone.num_features, out_dim
        ).to(device)
        # ``center`` is SSL-only state and is never read by fine-tuning, but it
        # is saved with every checkpoint; size it to the metadata so readers
        # can rebuild the model.
        model.center = torch.zeros(1, out_dim, device=device)
    elif embedding_head == PROJECTION_EMBEDDING_HEAD:
        # A historical ProjectionHead feeds the loss directly, so the fine-tune
        # embedding width is fixed by the pretrained projector.
        if out_dim != encoder_out_dim:
            raise ValueError(
                f"--metric-embed-dim {out_dim} cannot be applied to a "
                f"ProjectionHead checkpoint whose projector outputs "
                f"{encoder_out_dim} dims; omit the flag to inherit it."
            )
    else:
        raise ValueError(f"Unsupported embedding head: {embedding_head}")

    # Reuse the saved projector only when it matches the head being trained.
    source_head = resolve_checkpoint_embedding_head(ckpt, state_dict)
    source_dim = resolve_projector_out_dim(state_dict)
    projector_replaced = source_head != embedding_head or (
        source_dim is not None and source_dim != out_dim
    )
    if projector_replaced:
        state_dict = {
            key: value for key, value in state_dict.items() if not key.startswith("projector.")
        }
    if resume_path is not None and isinstance(cfg, dict) and "cls_feature_schema_version" in cfg:
        raise ValueError(
            "Cannot resume: checkpoint config carries a legacy versioned CLS "
            "feature contract; regenerate or retrain the readout instead."
        )
    _saved_readout_width = (
        _declared_readout_width(ckpt) if resume_path is not None else None
    )
    if _saved_readout_width is not None and _saved_readout_width != int(encoder_out_dim):
        if used_arcface_head:
            model.projector = ArcFaceEmbeddingHead(
                _saved_readout_width, out_dim
            ).to(device)
        else:
            from otuformer.vision.model import ProjectionHead

            hidden = int(model.projector.net[0].out_features)
            model.projector = ProjectionHead(
                _saved_readout_width, hidden, out_dim
            ).to(device)
    load_result = model.load_state_dict(state_dict, strict=False)
    # Only a deliberate head replacement (a new run whose source head or width
    # does not match) may leave the projector uninitialized; every other case,
    # and every resume, must load the trained projector instead of silently
    # re-initializing it underneath a restored optimizer state.
    needs_projector = resume_path is not None or not projector_replaced
    missing_encoder = [
        key
        for key in load_result.missing_keys
        if key.startswith("backbone.")
        or (needs_projector and key.startswith("projector."))
    ]
    if missing_encoder:
        raise ValueError(
            "Checkpoint does not provide complete encoder weights: "
            f"{len(missing_encoder)} parameter(s) are missing (for example "
            f"'{missing_encoder[0]}'). Refusing to train from a partially "
            "loaded model; the trained projector is required unless the head "
            "is deliberately replaced."
        )

    # A legacy checkpoint records only ``freeze_ratio``; resume it through that
    # control instead of forcing the new integer default onto its trainable set.
    trainable_blocks = _resolve_trainable_blocks(
        getattr(args, "trainable_blocks", None),
        explicit=bool(getattr(args, "trainable_blocks_explicit", False)),
        resumed_config=cfg if resume_path is not None else None,
    )
    _apply_backbone_freeze(
        model,
        freeze_ratio=args.freeze_ratio,
        trainable_blocks=trainable_blocks,
    )

    readout_mode = False
    readout_choice = None
    readout_contract = None
    readout_module = None
    readout_patch_spec = None
    try:
        from otuformer.vision.features import (
            cls_feature_contract_sha256,
            resolve_cls_readout_choice,
            resolve_cls_readout_contract,
        )
        from otuformer.vision.cls_readout import ClsReadout
        from otuformer.training.dataset import build_eval_transform
        from otuformer.embedding.extractor import _transform_normalization

        saved_choice = cfg if resume_path is not None else {}
        preset = getattr(args, "feature_layer_preset", None)
        aggregation = getattr(args, "feature_aggregation", None)
        patch_pool = bool(getattr(args, "feature_patch_pool", False))
        if preset is None and saved_choice.get("feature_layer_preset") is not None:
            preset = saved_choice.get("feature_layer_preset")
        if aggregation is None and saved_choice.get("feature_aggregation") is not None:
            aggregation = saved_choice.get("feature_aggregation")
        if not patch_pool and saved_choice.get("feature_patch_pool"):
            patch_pool = bool(saved_choice.get("feature_patch_pool"))
        readout_choice = resolve_cls_readout_choice(preset, aggregation, patch_pool)
        if not readout_choice.is_default_final_cls:
            readout_mode = True
            normalization = _transform_normalization(
                build_eval_transform("center-crop", int(finetune_image_size))
            )
            readout_contract = resolve_cls_readout_contract(
                model,
                int(finetune_image_size),
                readout_choice,
                normalization=normalization,
                model_identity={"model_name": str(model_name)},
            )
            readout_module = ClsReadout(readout_contract).to(device)
            fused_width = int(readout_contract.representations[0].channels)
            if fused_width != int(encoder_out_dim) and _saved_readout_width is None:
                if used_arcface_head:
                    model.projector = ArcFaceEmbeddingHead(
                        fused_width, out_dim
                    ).to(device)
                else:
                    from otuformer.vision.model import ProjectionHead

                    model.projector = ProjectionHead(
                        fused_width, 512, out_dim
                    ).to(device)
            if getattr(readout_contract, "patch_pool", None) is not None:
                readout_patch_spec = (
                    (
                        int(readout_contract.input_hw[0]) // int(readout_contract.patch_hw[0]),
                        int(readout_contract.input_hw[1]) // int(readout_contract.patch_hw[1]),
                    ),
                    tuple(readout_contract.patch_hw),
                )
    except ValueError:
        if resume_path is None:
            raise
        raise

    pseudo_rows = None
    pseudo_class_labels = None
    if pseudo_data is not None:
        pseudo_rows = pseudo_data["rows"]
        pseudo_class_labels = pseudo_data["class_labels"]
    elif resume_path is not None and int(cfg.get("pseudo_round", 0)) == 1:
        pseudo_rows = _expert_rows_from_csv(Path(args.train_data)) + [
            {"image": row["image"], "label": row["label"], "source": "known-pseudo"}
            for row in cfg.get("accepted_pseudo_rows", [])
        ]
        # ``class_order`` (actual row order) is preferred over the historical
        # sorted-string ``class_labels``; both are top-level checkpoint fields.
        pseudo_class_labels = [
            str(label)
            for label in (
                ckpt.get("class_order") or ckpt.get("class_labels") or []
            )
        ]
    phase = _phase_start("dataset indexing and loader")
    # CSV/path resolution happens inside the dataset constructor.
    if pseudo_rows is not None:
        ds = MetricDataset(
            images_dir=Path(args.input_images_dir),
            image_size=finetune_image_size,
            augmentation_profile=profile,
            orientation_policy=policy,
            rows=pseudo_rows,
            class_labels=pseudo_class_labels,
            prepared_images=handoff.training_images,
            patch_support_spec=readout_patch_spec if readout_mode else None,
        )
    else:
        ds = MetricDataset(
            csv_path=Path(args.train_data),
            images_dir=Path(args.input_images_dir),
            image_size=finetune_image_size,
            augmentation_profile=profile,
            orientation_policy=policy,
            # The CLI may already have resolved this manifest for overwrite
            # protection; the row references prove it is still the same one.
            prepared_images=handoff.training_images,
            patch_support_spec=readout_patch_spec if readout_mode else None,
        )
    expert_label_indices = (
        [
            ds.class_to_idx[row["label"]]
            for row in pseudo_rows
            if row.get("source") == "expert"
        ]
        if pseudo_rows is not None
        else None
    )
    # Pseudo rounds save the class table in its actual insertion order so the
    # numeric-label order (2 before 10) survives save -> resume; ordinary
    # finetune keeps the historical sorted-string behaviour.
    saved_class_labels = (
        [str(label) for label in ds.class_to_idx]
        if pseudo_rows is not None
        else sorted(str(label) for label in ds.class_to_idx)
    )
    pseudo_config: dict[str, object] = {}
    if pseudo_data is not None:
        accepted_rows = [
            {"image": row["image"], "label": row["label"]}
            for row in pseudo_data["rows"]
            if row.get("source") == "known-pseudo"
        ]
        pseudo_config = {
            "pseudo_round": 1,
            "pseudo_source_checkpoint_sha256": _sha256_file(
                Path(pseudo_data["source_checkpoint"])
            ),
            "accepted_pseudo_rows": accepted_rows,
            "accepted_pseudo_rows_sha256": _rows_sha256(accepted_rows),
            "pseudo_rule": pseudo_data["summary"].get("thresholds"),
            "pseudo_candidate_pool_sha256": pseudo_data["summary"].get(
                "candidate_pool_sha256"
            ),
            "preprocessing": {
                "eval_transform": "center-crop",
                "image_size": int(finetune_image_size),
            },
        }
        _write_pseudo_outputs(
            out_dir, pseudo_data["diagnostics"], pseudo_data["summary"]
        )
        pseudo_config["pseudo_labels_sha256"] = _sha256_file(
            Path(out_dir) / "pseudo_labels.csv"
        )
    elif resume_path is not None and int(cfg.get("pseudo_round", 0)) == 1:
        pseudo_config = {
            "pseudo_round": 1,
            **{
                key: cfg[key]
                for key in (
                    "pseudo_source_checkpoint_sha256",
                    "accepted_pseudo_rows",
                    "accepted_pseudo_rows_sha256",
                    "pseudo_rule",
                    "pseudo_candidate_pool_sha256",
                    "pseudo_labels_sha256",
                    "preprocessing",
                )
                if key in cfg
            },
        }
    loader = DataLoader(
        IndexedDataset(ds) if trace_batch_ids else ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=loader_generator(int(args.seed), state=saved_loader_state),
        worker_init_fn=seed_dataloader_worker,
    )
    _phase_done("dataset indexing and loader", phase)
    initialization_sha = _sha256_file(ckpt_path)
    if resume_path is None:
        # State the initialization source explicitly: pseudo mode starts from
        # the original SSL checkpoint, never from finetune#1.
        origin = (
            "the original SSL checkpoint"
            if pseudo_data is not None
            else "checkpoint"
        )
        print(
            f"[Info] Initializing from {origin}: "
            f"{Path(ckpt_path).resolve()} (sha256 {initialization_sha[:12]})"
        )
    ssl_initialization_sha = (
        initialization_sha
        if source_kind == "ssl"
        else cfg.get("ssl_initialization_checkpoint_sha256")
    )
    manifest_sha = _train_manifest_sha256(
        ds.image_refs, ds.label_names, Path(args.input_images_dir)
    )
    if resume_path is not None and int(cfg.get("pseudo_round", 0)) == 1:
        # Finetune#2 resume gates: the expert+accepted training rows must be the
        # recorded ones, and the checkpointed accepted rows must be unaltered.
        if cfg.get("train_manifest_sha256") != manifest_sha:
            raise ValueError(
                "Cannot resume finetune#2: expert/accepted training rows changed "
                "(training manifest hash mismatch)."
            )
        recorded_hash = cfg.get("accepted_pseudo_rows_sha256")
        if not recorded_hash:
            raise ValueError(
                "Cannot resume finetune#2: checkpoint lacks the accepted "
                "pseudo-row hash."
            )
        if _rows_sha256(cfg.get("accepted_pseudo_rows", [])) != recorded_hash:
            raise ValueError(
                "Cannot resume finetune#2: checkpointed accepted pseudo rows were "
                "altered."
            )
        _warn_pseudo_resume_drift(cfg, args, out_dir)

    n_classes = len(ds.class_to_idx)
    loss_config = (
        handoff.loss_config
        if bound and handoff.loss_config is not None
        else _resolve_finetune_loss_config(
            args,
            ckpt if resume_path is not None else None,
            explicit_options=explicit_options,
        )
    )
    # Building the loss allocates prototypes/centers on the device; it is part
    # of the preparation block, so its cost must not land outside every phase.
    phase = _phase_start("loss, optimizer and recovery")
    loss_fn = _build_finetune_loss(loss_config, out_dim, n_classes).to(device)
    # Only the compact mode carries a second loss addend to display per epoch.
    has_compact = _has_compact_penalty(loss_fn)
    log_block("Effective loss config", loss_config)
    optimizer_layout = _finetune_optimizer_layout(
        ckpt,
        resume_path is not None,
        str(loss_config["loss"]),
        readout=bool(readout_mode and list(readout_module.parameters())),
    )

    # Pseudo-source provenance: resolved identity plus an expert-only path
    # check. Ordinary manifest validation already ran (and keeps its hard
    # failures); this only records whether the checkpoint can seed one round.
    requested_long_tail = str(getattr(args, "long_tail", "none"))
    if resume_path is not None and "long_tail" in cfg:
        if (
            "long_tail" in set(explicit_options)
            and requested_long_tail != str(cfg["long_tail"])
        ):
            raise ValueError(
                "Cannot resume: --long-tail differs from the recorded strategy "
                f"{cfg['long_tail']!r}."
            )
        long_tail = str(cfg["long_tail"])
    else:
        long_tail = requested_long_tail
    if long_tail == "cb-drw" and str(loss_config["loss"]) == "supcon":
        raise ValueError(
            "--long-tail cb-drw is rejected for SupCon: it has no class-level "
            "cross-entropy term."
        )
    identity_extras = _resolved_finetune_identity(
        optimizer_layout=optimizer_layout,
        finetune_lr=float(args.finetune_lr),
        metric_head_lr=getattr(args, "metric_head_lr", None),
        weight_decay=float(getattr(args, "weight_decay", 1e-4)),
        orientation_policy=policy,
        batch_size=int(args.batch_size),
        finetune_epochs=int(args.finetune_epochs),
        long_tail=long_tail,
    )
    if resume_path is not None:
        # A resume must not rewrite recorded identity with inert CLI values; old
        # checkpoints that lack a key stay incomplete rather than looking fresh.
        identity_extras = {
            key: value for key, value in identity_extras.items() if key in cfg
        }
    expert_ok, expert_reason = _expert_path_identity(
        ds.image_refs, Path(args.input_images_dir)
    )
    pseudo_round = int(cfg.get("pseudo_round", 0)) if resume_path is not None else 0
    eligible, ineligible_reason = _pseudo_source_status(
        loss=str(loss_config["loss"]),
        ssl_initialization_sha256=ssl_initialization_sha,
        expert_reason=expert_reason,
    )
    if resume_path is not None and "pseudo_source_eligible" in cfg:
        eligible = bool(cfg["pseudo_source_eligible"])
        ineligible_reason = cfg.get("pseudo_source_ineligible_reason")
    ssl_source_path = (
        str(Path(ckpt_path).resolve())
        if source_kind == "ssl"
        else str(cfg.get("ssl_initialization_checkpoint_path") or "")
    )
    print(
        "[Info] Pseudo-source eligibility: "
        + ("eligible" if eligible else f"ineligible ({ineligible_reason})")
    )
    pseudo_identity_cfg = None
    if pseudo_data is not None:
        pseudo_identity_cfg = pseudo_data.get("source_config") or {}
    elif resume_path is not None and int(cfg.get("pseudo_round", 0)) == 1:
        # A finetune#2 resume must also fix every experiment key, not only the
        # training rows; operational keys stay free.
        pseudo_identity_cfg = cfg
    if pseudo_identity_cfg is not None:
        _assert_pseudo_source_identity(
            pseudo_identity_cfg,
            {
                "model_name": model_name,
                "metric_embed_dim": int(out_dim),
                "embedding_head": embedding_head,
                "loss": str(loss_config["loss"]),
                "subcenters": loss_config["subcenters"],
                "compact_weight": loss_config["compact_weight"],
                "compact_cap": loss_config["compact_cap"],
                "supcon_temperature": loss_config["supcon_temperature"],
                "freeze_ratio": float(args.freeze_ratio),
                **(
                    {"trainable_blocks": int(trainable_blocks)}
                    if trainable_blocks is not None
                    else {}
                ),
                "weight_decay": float(getattr(args, "weight_decay", 1e-4)),
                "batch_size": int(args.batch_size),
                "seed": int(args.seed),
                "finetune_epochs": int(args.finetune_epochs),
                "image_size": int(finetune_image_size),
                "augmentation_profile": profile,
                "augmentation_config": augmentation_config,
                "orientation_policy": policy,
                "long_tail": long_tail,
                "class_labels": saved_class_labels,
                "register_tokens": int(fine_tune_register_tokens),
                **identity_extras,
                # These are genuinely CLI-driven on resume, so compare the actual
                # values rather than the preserved checkpoint copies.
                "batch_size": int(args.batch_size),
                "seed": int(args.seed),
            },
            # Resume may extend the epoch budget; _validate_finetune_resume
            # owns that rule, so it is not an identity mismatch here.
            ignore=(
                frozenset({"finetune_epochs"}) if pseudo_data is None else frozenset()
            ),
        )

    if resume_path is not None:
        _validate_finetune_block_freeze(
            ckpt,
            freeze_ratio=args.freeze_ratio,
            trainable_blocks=trainable_blocks,
        )
    optimizer = _build_finetune_optimizer_for_layout(
        optimizer_layout,
        model,
        loss_fn,
        args.finetune_lr,
        getattr(args, "metric_head_lr", None),
        getattr(args, "weight_decay", 1e-4),
        readout=readout_module,
    )

    updates_per_epoch = max(1, len(loader))
    saved_lr_descriptors = None
    if saved_lr_state is not None:
        # Group identity/order and the update plan are proven before the
        # optimizer state can be loaded into a different layout.
        saved_lr_descriptors = saved_finetune_lr_descriptors(
            saved_lr_state, optimizer, model, loss_fn, readout_module
        )
        recorded_updates = int(
            saved_lr_state["groups"][0]["ledger"]["updates_per_epoch"]
        )
        if recorded_updates != updates_per_epoch:
            raise ValueError(
                "resume requires the recorded DataLoader length of "
                f"{recorded_updates} update(s) per epoch, got {updates_per_epoch}; "
                "start a new run to change the batch schedule."
            )

    use_cb_drw = long_tail == "cb-drw"
    cb_drw_record: dict[str, object] | None = None
    if use_cb_drw:
        training_counts = torch.bincount(
            torch.as_tensor(ds.labels, dtype=torch.long), minlength=n_classes
        ).double()
        # Class weights come from expert rows only; pseudo rows still change the
        # manifest-wide denominator (r_bar) through training_counts.
        expert_counts = (
            torch.bincount(
                torch.as_tensor(expert_label_indices, dtype=torch.long),
                minlength=n_classes,
            ).double()
            if expert_label_indices is not None
            else training_counts
        )
        # Keep the target weights on CPU in float64 (device-agnostic); the
        # per-step loss reduction casts the small (C,) vector to the batch
        # device/dtype, so MPS never sees float64.
        target_weights = _effective_number_class_weights(expert_counts)
        recorded = (cfg.get("cb_drw") or {}) if resume_path is not None else {}
        if recorded.get("total_steps"):
            # Resume restores the original horizon T (design: restore t and T).
            # Extra epochs continue at the target weights, since lambda is
            # clamped to 1 past the original ramp end.
            total_steps = int(recorded["total_steps"])
        else:
            total_steps = max(1, len(loader) * int(args.finetune_epochs))
        # start/ramp must come from the final T, so the recorded schedule and
        # the schedule the training loop actually applies cannot diverge.
        start_step = int(total_steps * CB_DRW_START_FRACTION)
        ramp_steps = int(total_steps * CB_DRW_RAMP_FRACTION)
        r_bar_points = {
            name: _cb_drw_r_bar(
                _cb_drw_class_weights(target_weights, step, total_steps),
                training_counts,
            )
            for name, step in (
                ("r_bar_step0", 0),
                ("r_bar_ramp_start", start_step),
                ("r_bar_ramp_end", start_step + ramp_steps),
            )
        }
        cb_drw_record = {
            "beta": CB_DRW_BETA,
            "max_class_weight": CB_DRW_MAX_CLASS_WEIGHT,
            "start_step": start_step,
            "ramp_steps": ramp_steps,
            "total_steps": total_steps,
            "expert_counts": [int(v) for v in expert_counts.tolist()],
            "target_weights": [round(float(v), 6) for v in target_weights.tolist()],
            **{name: round(value, 6) for name, value in r_bar_points.items()},
            "effective_max_step0": round(
                float(target_weights.max())
                / max(r_bar_points["r_bar_step0"], 1e-12),
                6,
            ),
        }
        # Event line: summary scalars only. The per-class arrays stay in the
        # checkpoint config (`cb_drw`), which resume identity compares.
        print(
            "[Info] CB-DRW: "
            + json.dumps(
                {
                    key: cb_drw_record[key]
                    for key in (
                        "beta",
                        "max_class_weight",
                        "start_step",
                        "ramp_steps",
                        "total_steps",
                        "effective_max_step0",
                    )
                },
                sort_keys=True,
            )
        )
    if "iteration" not in ckpt and saved_lr_state is not None:
        # Successful updates bound an unknown historical attempt count from below.
        global_step = int(saved_lr_state["completed_updates"])
        print("[Warning] Resume checkpoint lacks iteration; using saved successful "
              "updates as a best-effort lower bound, not an exact historical count.")
    else:
        global_step = int(ckpt.get("iteration", 0))
    start_epoch = 0
    if resume_path is not None:
        _validate_finetune_resume(ckpt, saved_class_labels, args.finetune_epochs)
        saved_loss = ckpt.get("loss_state_dict")
        if isinstance(saved_loss, dict) and "head.weight" in saved_loss:
            saved_classes = saved_loss["head.weight"].shape[0]
            if saved_classes != n_classes:
                raise ValueError(
                    "Cannot resume: checkpoint class count differs from training data."
                )
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if readout_mode and isinstance(ckpt.get("readout_state_dict"), dict):
            readout_module.load_state_dict(ckpt["readout_state_dict"])
        if readout_mode and resume_path is not None:
            recorded_sha = cfg.get("cls_feature_contract_sha256")
            if recorded_sha != cls_feature_contract_sha256(readout_contract):
                raise ValueError(
                    "Cannot resume: saved CLS readout contract differs from the "
                    "resolved readout"
                )
        if isinstance(saved_loss, dict):
            loss_fn.load_state_dict(saved_loss, strict=False)
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        if start_epoch > 0:
            # Continue the center-direction chain from the checkpoint's
            # post-epoch centers instead of restarting it.
            previous_centers = _prototype_centers(loss_fn)
        print(
            f"[Info] Resume from {resume_path} at epoch {start_epoch}, iteration {global_step}"
        )
    if saved_runtime_rng is not None:
        restore_rng_state(saved_runtime_rng)

    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    instant_logger = InstantMetricsLogger(
        logs_dir / "instant_metrics.finetune.csv", mode="finetune"
    )
    diagnostics_logger = LossDiagnosticsLogger(
        logs_dir / "loss_diagnostics.finetune.csv"
    )
    trace_logger = (
        BatchIdTraceLogger(logs_dir / "batch_ids.finetune.jsonl")
        if trace_batch_ids
        else None
    )

    compute_embedding_metrics = bool(getattr(args, "compute_embedding_metrics", True))
    from .finetune_support import FINETUNE_LR_GROUP_NAMES

    lr_group_names = FINETUNE_LR_GROUP_NAMES[optimizer_layout]
    if len(lr_group_names) != len(optimizer.param_groups):
        raise ValueError(
            f"finetune optimizer layout {optimizer_layout!r} produced "
            f"{len(optimizer.param_groups)} groups, expected {len(lr_group_names)}"
        )
    epoch_logger = EnhancedMetricsLogger(
        logs_dir / "metrics.finetune.csv",
        mode="finetune",
        lr_group_names=lr_group_names,
    )

    eval_image_size = (
        int(args.extract_size)
        if getattr(args, "extract_size", None) is not None
        else finetune_image_size
    )
    # One evaluation snapshot per invocation, prepared after the tee is active
    # and before any save can decode images. A manifest that cannot be prepared
    # disables periodic evaluation for this run without stopping training.
    evaluation_manifest = handoff.manifest
    manifest_unavailable = False
    evaluation_csv = getattr(args, "visualize_data", "") or getattr(
        args, "train_data", ""
    )
    if compute_embedding_metrics and evaluation_manifest is None and evaluation_csv:
        # A separate timer: the enclosing recovery phase is still open here.
        manifest_phase = _phase_start("evaluation manifest")
        # The training dataset already resolved this CSV when evaluation reads the
        # same manifest; reuse its ordered rows and paths instead of resolving a
        # second time.
        reuse_training = (
            pseudo_rows is None
            and evaluation_csv == str(getattr(args, "train_data", "") or "")
            and bool(getattr(ds, "image_refs", None))
        )
        try:
            if handoff.evaluation_images is not None:
                inputs = protected_evaluation_inputs(
                    handoff.evaluation_images, evaluation_csv, args.input_images_dir
                )
            else:
                inputs = {
                    "image_paths": tuple(ds.image_paths) if reuse_training else None,
                    "refs": tuple(ds.image_refs) if reuse_training else None,
                }
            evaluation_manifest = prepare_evaluation_manifest(
                Path(evaluation_csv),
                Path(args.input_images_dir),
                max_samples=int(getattr(args, "metrics_sample_size", 10000)),
                seed=int(args.seed),
                **inputs,
            )
        except (ValueError, OSError, KeyError) as exc:
            manifest_unavailable = True
            print(
                "[Warning] Periodic embedding evaluation is disabled for this "
                f"invocation: {exc}"
            )
        _phase_done("evaluation manifest", manifest_phase)
    validate_input_size(eval_image_size, model, model_name)
    if args.extract_size is None:
        print(f"[Info] Auto eval crop size from model img_size: {eval_image_size}")

    # The LR cursor is independent of that inherited counter and of the CB-DRW
    # step index: it counts applied optimizer updates only.
    if saved_lr_state is not None:
        lr_state = dict(saved_lr_state)
        validate_group_lr_state(lr_state, saved_lr_descriptors)
        recorded_max_epochs = int(lr_state["groups"][0]["ledger"]["max_epochs"])
        if int(args.finetune_epochs) > recorded_max_epochs:
            lr_state = extend_group_lr_state(
                lr_state, max_epochs=int(args.finetune_epochs)
            )
    else:
        if resume_path is not None:
            print(
                "[Info] LR schedule: historical constant (no recorded LR state)."
            )
        lr_state = build_group_lr_state(
            finetune_lr_descriptors(optimizer, model, loss_fn, readout_module),
            schedule=lr_schedule,
            updates_per_epoch=updates_per_epoch,
            max_epochs=int(args.finetune_epochs),
            warmup_epochs=lr_warmup_epochs,
        )
    _phase_done("loss, optimizer and recovery", phase)

    if start_epoch < int(args.finetune_epochs):
        print(format_training_start(
            "Finetune",
            resuming=resume_path is not None,
            start_epoch=start_epoch + 1,
            total_epochs=int(args.finetune_epochs),
            optimizer_update=int(lr_state["completed_updates"]),
            schedule=str(lr_schedule),
            warmup_epochs=float(lr_warmup_epochs),
            validation_every=(
                int(args.save_every_epochs)
                if compute_embedding_metrics
                and epoch_logger is not None
                and not manifest_unavailable
                else None
            ),
            monitor=None,
            direction=None,
            selection="final_latest",
            stopping_policy="horizon",
            patience_epochs=None,
        ))
    instant_history_rows = csv_data_row_count(instant_logger.path)
    evaluation_history_rows = csv_data_row_count(epoch_logger.path)
    epoch_history: list[dict[str, object]] = []
    for epoch in range(start_epoch, args.finetune_epochs):
        epoch_started = time.monotonic()
        embedding_metrics = None
        model.train()
        loss_fn.train()
        running = 0.0
        running_compact = 0.0
        batches = 0
        usable = 0
        skipped = 0
        valid_anchors = 0
        counts = _empty_loss_diagnostic_counts(n_classes, _prototype_k(loss_fn))

        pbar = progress(
            loader, desc=f"Finetune Epoch {epoch + 1}/{args.finetune_epochs}"
        )
        for step, batch in enumerate(pbar):
            batches += 1
            batch_support = None
            if trace_logger is not None:
                if len(batch) == 4:
                    imgs, labels, batch_support, dataset_indices = batch
                elif len(batch) == 3 and readout_mode:
                    imgs, labels, batch_support = batch
                    dataset_indices = None
                else:
                    imgs, labels, dataset_indices = batch
                if dataset_indices is not None:
                    indices = [int(index) for index in dataset_indices.tolist()]
                    trace_logger.log(
                        epoch=epoch,
                        step=step,
                        indices=indices,
                        refs=[ds.image_refs[index] for index in indices],
                    )
            else:
                if len(batch) == 3:
                    imgs, labels, batch_support = batch
                else:
                    imgs, labels = batch
            imgs = imgs.to(device)
            labels = labels.to(device)

            if readout_mode:
                from otuformer.vision.cls_readout import capture_cls_readout_sources

                support = None if batch_support is None else batch_support.to(device)
                sources = capture_cls_readout_sources(
                    model, readout_contract, imgs, patch_support=support
                )
                fused = readout_module(sources)
                emb = model.projector(fused)
            else:
                fused = None
                emb = model(imgs)
            if use_cb_drw:
                class_weights_t = _cb_drw_class_weights(
                    target_weights, global_step, total_steps
                )
                r_bar = _cb_drw_r_bar(class_weights_t, training_counts)
                per_row = loss_fn.unreduced(emb, labels)
                loss = _weighted_ce(
                    per_row,
                    labels,
                    class_weights_t.to(device=per_row.device, dtype=per_row.dtype),
                    r_bar,
                )
                if hasattr(loss_fn, "compact_penalty"):
                    loss = loss + loss_fn.compact_penalty()
            else:
                loss = loss_fn(emb, labels)
            if loss is None:
                # SupCon: no valid positive anchor, or no different-species
                # pair. Nothing to backpropagate; count it and move on.
                skipped += 1
                continue

            # Read the compact term from the weights that produced this loss,
            # before the optimizer step: only then does total = main + compact.
            compact_value = _compact_penalty_value(loss_fn)
            optimizer.zero_grad()
            loss.backward()
            # Indexed immediately before the update; skipped batches never reach
            # this point, so they cannot consume LR progress.
            apply_group_lr(lr_state, optimizer)
            optimizer.step()
            lr_state["completed_updates"] += 1

            usable += 1
            # One host value feeds the epoch total, the progress bar and the log
            # row; the epoch accumulation keeps its per-step synchronization.
            loss_value = float(loss.item())
            running += loss_value
            running_compact += compact_value
            valid_anchors += int(getattr(loss_fn, "last_valid_anchors", 0))
            _accumulate_loss_diagnostics(counts, loss_fn, emb, labels)

            pbar.set_postfix(
                loss=f"{loss_value:.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                **_compact_postfix(compact_value, has_compact),
            )

            # Log instant metrics every N steps (mirrors ref per-iteration logging)
            if global_step % max(1, args.log_every_n_steps) == 0:
                # The norm only feeds this row; a non-logged step skips the
                # readback entirely.
                grad_norm = _compute_grad_norm(model)
                with torch.no_grad():
                    if readout_mode:
                        instant_metrics = {
                            "feature_std": (
                                float(fused.std(dim=0).mean().item())
                                if fused.shape[0] >= 2
                                else None
                            ),
                            "embedding_norm_mean": float(emb.norm(dim=1).mean().item()),
                            "cls_token_norm_mean": float(fused.norm(dim=1).mean().item()),
                        }
                    else:
                        instant_metrics = _compute_instant_metrics(model, imgs, device)
                instant_logger.log(
                    iteration=global_step,
                    epoch=epoch,
                    step=step,
                    loss=loss_value,
                    loss_main=(loss_value - compact_value) if has_compact else "",
                    loss_compact=compact_value if has_compact else "",
                    lr=float(optimizer.param_groups[0]["lr"]),
                    grad_norm=float(grad_norm),
                    **instant_metrics,
                )

            global_step += 1

        if usable == 0:
            raise ValueError(
                f"No usable batches in epoch {epoch + 1} for loss "
                f"'{loss_config['loss']}': every batch had no valid positive "
                "anchor or no different-species pair. Refusing to save a "
                "checkpoint trained on an empty signal."
            )
        avg_loss = running / usable
        avg_compact = running_compact / usable
        for line in _loss_report_lines(
            epoch=epoch + 1,
            total_epochs=args.finetune_epochs,
            mean_loss=avg_loss,
            mean_compact=avg_compact,
            has_compact=has_compact,
        ):
            print(line)
        if loss_config["loss"] == "supcon":
            # Only SupCon can skip a batch; every other mode has usable == batches
            # with skipped/valid_anchors always 0, so this line would be noise.
            print(
                f"[Finetune] Epoch {epoch + 1} batches: {batches} "
                f"usable={usable} skipped={skipped} valid_anchors={valid_anchors}"
            )
        # Snapshot the prototypes at the post-epoch boundary, after every
        # optimizer step, so this row describes the epoch that just finished.
        centers = _prototype_centers(loss_fn)
        compact_fraction, compact_penalty = _compact_hinge_stats(loss_fn)
        center_cosines = _center_direction_cosine(previous_centers, centers)
        diagnostics_logger.log(
            epoch=epoch,
            mode=loss_config["loss"],
            usable_batches=usable,
            skipped_batches=skipped,
            valid_anchors=valid_anchors,
            margin_satisfied_fraction=(
                counts["margin_hits"] / counts["samples"]
                if n_classes >= 2 and counts["samples"]
                else ""
            ),
            compact_hinge_fraction=(
                "" if compact_fraction is None else compact_fraction
            ),
            compact_mean_penalty=(
                "" if compact_penalty is None else compact_penalty
            ),
            local_assignments=(
                json.dumps(counts["local"]) if centers is not None else ""
            ),
            argmax_hits=json.dumps(counts["global"]) if centers is not None else "",
            center_direction_cosine=(
                json.dumps(center_cosines) if center_cosines else ""
            ),
        )
        previous_centers = centers

        # Save checkpoint per --save-every-epochs (mirrors ref arcface_epoch_XXXX.pth)
        should_save = (epoch + 1) % max(1, args.save_every_epochs) == 0 or (
            epoch + 1
        ) == args.finetune_epochs
        if should_save:
            ckpt_payload = {
                "epoch": epoch,
                "iteration": global_step,
                "model_state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "loss_state_dict": loss_fn.state_dict(),
                "config": {
                    "model_name": model_name,
                    "metric_embed_dim": out_dim,
                    "out_dim": out_dim,
                    "embedding_head": embedding_head,
                    "register_tokens": fine_tune_register_tokens,
                    # Recorded optimizer policy: required to tell a v0.8.0
                    # two-group SupCon checkpoint from a legacy two-group one.
                    "loss": loss_config["loss"],
                    "subcenters": loss_config["subcenters"],
                    "compact_weight": loss_config["compact_weight"],
                    "compact_cap": loss_config["compact_cap"],
                    "supcon_temperature": loss_config["supcon_temperature"],
                    "seed": int(args.seed),
                    "reproducibility": current_reproducibility,
                    "initialization_checkpoint_sha256": initialization_sha,
                    "train_manifest_sha256": manifest_sha,
                    "optimizer_groups": optimizer_layout,
                    "lr_schedule_state": copy.deepcopy(lr_state),
                    "prototype_weight_decay": (
                        0.0 if optimizer_layout == "v080_prototype" else None
                    ),
                    **(
                        {
                            "ssl_initialization_checkpoint_sha256": ssl_initialization_sha
                        }
                        if ssl_initialization_sha
                        else {}
                    ),
                    # Source lineage only: never active ssl_method/ssl_head, and
                    # never a pair without its SHA anchor.
                    **(
                        {
                            "ssl_source_method": ssl_source_identity[0],
                            "ssl_source_head": ssl_source_identity[1],
                        }
                        if ssl_source_identity is not None
                        and ssl_initialization_sha
                        else {}
                    ),
                    "freeze_ratio": args.freeze_ratio,
                    **(
                        {"trainable_blocks": int(trainable_blocks)}
                        if trainable_blocks is not None
                        else {}
                    ),
                    "image_size": finetune_image_size,
                    "input_images_dir": str(Path(args.input_images_dir).resolve()),
                    "augmentation_profile": profile,
                    "augmentation_config": augmentation_config,
                    "pseudo_round": pseudo_round,
                    **pseudo_config,
                    **(
                        {
                            "pseudo_training_summary": {
                                "epochs": int(args.finetune_epochs),
                                "training_rows": len(ds),
                                "batches_per_epoch": len(loader),
                                "completed_optimizer_steps": int(global_step),
                                "expert_counts_by_class": _class_row_counts(
                                    pseudo_rows, ds.class_to_idx, "expert"
                                ),
                                "pseudo_counts_by_class": _class_row_counts(
                                    pseudo_rows, ds.class_to_idx, "known-pseudo"
                                ),
                            }
                        }
                        if pseudo_rows is not None
                        else {}
                    ),
                    "pseudo_source_eligible": bool(eligible),
                    "pseudo_source_ineligible_reason": ineligible_reason,
                    "ssl_initialization_checkpoint_path": ssl_source_path,
                    **({"cb_drw": cb_drw_record} if cb_drw_record else {}),
                    **identity_extras,
                },
                "class_labels": saved_class_labels,
                # The actual classifier row order used by this run. ``class_labels``
                # keeps its historical sorted-string value; for numeric labels the
                # two differ, and pseudo rounds must inherit the real order.
                "class_order": [str(label) for label in ds.class_to_idx],
                "loader_rng_state": loader.generator.get_state().clone(),
                "rng_state": capture_rng_state(device),
            }
            save_path = out_dir / f"finetune_epoch_{epoch + 1:04d}.pth"
            if readout_mode:
                from otuformer.vision.readout_artifact import (
                    backbone_state_sha256,
                    build_readout_artifact,
                    build_readout_feature_context,
                    save_readout_artifact,
                )

                backbone_state = model.backbone.state_dict()
                backbone_digest = backbone_state_sha256(backbone_state)
                any_trainable = any(p.requires_grad for p in model.backbone.parameters())
                register_tokens = int(
                    getattr(model.backbone, "num_reg_tokens", 0) or 0
                )
                context = build_readout_feature_context(
                    readout_contract,
                    encoder_sha256=backbone_digest,
                    encoder_format="otuformer.backbone-state.v1",
                    branch=str(source_kind),
                    eval_transform="center-crop",
                    register_tokens=register_tokens,
                    source_checkpoint_sha256=initialization_sha,
                    adapted_backbone_sha256=backbone_digest if any_trainable else None,
                )
                fitted = readout_module.fitted_state()
                artifact = build_readout_artifact(
                    readout_contract,
                    run_id=str(Path(args.out_dir).name),
                    selected_epoch=epoch + 1,
                    update_count=global_step,
                    feature_context=context,
                    fitted_state=fitted if readout_contract.aggregation == "weighted-sum" else None,
                )
                _, binding = save_readout_artifact(Path(args.out_dir), artifact)
                ckpt_payload["readout_state_dict"] = readout_module.state_dict()
                ckpt_payload["readout_binding"] = binding
                ckpt_payload["config"].update(
                    cls_feature_contract=readout_contract.to_json(),
                    cls_feature_contract_sha256=cls_feature_contract_sha256(readout_contract),
                    feature_layer_preset=readout_choice.preset,
                    feature_aggregation=readout_choice.aggregation,
                    feature_patch_pool=readout_choice.patch_pool,
                )
            save_checkpoint(ckpt_payload, save_path)
            shutil.copy(str(save_path), out_dir / "finetune_latest.pth")
            print(f"[Info] Saved checkpoint {save_path}")

            prune_numbered_checkpoints(
                save_path, prefix="finetune", epoch=epoch + 1,
                keep=args.keep_last_checkpoints,
            )

        # Compute embedding metrics at save epochs (mirrors ref compute_and_log_all_metrics)
        if (
            should_save
            and compute_embedding_metrics
            and epoch_logger is not None
            and not manifest_unavailable
        ):
            embedding_metrics = _compute_and_log_all_metrics(
                args=args,
                model=model,
                device=device,
                epoch=epoch,
                logs_dir=logs_dir,
                metrics_logger=epoch_logger,
                eval_image_size=eval_image_size,
                force_linear_probe=True,
                manifest=evaluation_manifest,
                readout_contract=readout_contract if readout_mode else None,
                readout_module=readout_module if readout_mode else None,
                patch_support_spec=readout_patch_spec if readout_mode else None,
                emit_csv=False,
            )

        elapsed_seconds = time.monotonic() - epoch_started
        completed_update = int(lr_state["completed_updates"])
        lr_groups = {
            name: float(group["lr"])
            for name, group in zip(
                lr_group_names, optimizer.param_groups, strict=True
            )
        }
        epoch_fields = {
            "total_epochs": int(args.finetune_epochs),
            "optimizer_update": completed_update,
            "train_loss": avg_loss,
            "loss_main": avg_loss - avg_compact if has_compact else "",
            "loss_compact": avg_compact if has_compact else "",
            "elapsed_seconds": elapsed_seconds,
            **lr_groups,
        }
        if embedding_metrics is not None:
            epoch_logger.log(
                epoch + 1,
                "train",
                {**embedding_metrics, **epoch_fields},
            )
        epoch_history.append(
            {
                "epoch": epoch + 1,
                "split": "training_epoch",
                **epoch_fields,
            }
        )
        summary = EpochSummary(
            task="Finetune",
            epoch=epoch + 1,
            total_epochs=int(args.finetune_epochs),
            optimizer_update=completed_update,
            train_loss=avg_loss,
            components=(
                {
                    "loss_main": avg_loss - avg_compact,
                    "loss_compact": avg_compact,
                }
                if has_compact
                else {}
            ),
            validation={},
            monitor=None,
            monitor_value=None,
            best_epoch=None,
            best_value=None,
            lr_groups=lr_groups,
            elapsed_seconds=elapsed_seconds,
        )
        print(format_epoch_summary(summary), flush=True)

    instant_logger.plot(
        logs_dir,
        epoch_logger.path if epoch_logger is not None else None,
        epoch_rows=epoch_history,
        resume_epoch=start_epoch if resume_path is not None else None,
        instant_history_rows=instant_history_rows,
        evaluation_history_rows=evaluation_history_rows,
    )
    print(format_training_end(
        "Finetune",
        status="completed",
        reason="horizon",
        epoch=int(args.finetune_epochs),
        optimizer_update=int(lr_state["completed_updates"]),
        selection="final_latest",
        monitor=None,
        best_epoch=None,
        best_value=None,
    ))
    print(f"[Info] ArcFace fine-tuning complete. Logs: {logs_dir}")
