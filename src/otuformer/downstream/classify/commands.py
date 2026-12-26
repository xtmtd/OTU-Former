"""Implementations of the ``downstream classify`` leaves.

Each function turns one validated invocation into artifacts. Two rules hold
everywhere: the closed-set candidate class always comes from the linear head
(rejection adds a decision and never replaces the classifier, design §5.3), and
the run record is written last, after every artifact it lists exists.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from otuformer.constants import (
    DOWNSTREAM_FIT_OPTIONS,
    FINAL_CLS_ENCODER_FORMAT,
)

from .artifacts import sha256_file, write_csv_table, write_json, write_rows
from .context import (
    CALIBRATION_FILE,
    ENCODER_FILE,
    EVIDENCE_FILE,
    declared_feature_identity,
    HEAD_FILE,
    METRICS_FILE,
    PREDICTIONS_FILE,
    RANKING_FILE,
    RUN_RECORD_FILE,
    feature_identity,
    gallery_identity,
    load_features,
    overlap_report,
    pair_records,
    role_record,
    requested_values,
    rows_for,
    selection,
)
from .data import check_role_pair
from .features import augmentation_config
from .snapshots import (
    AUGMENTATION_RNG_POLICY,
    current_fit_state,
)
from otuformer.training.epoch_reporting import (
    EpochSummary,
    format_epoch_summary,
    format_selection,
    format_training_end,
    format_training_start,
)
from otuformer.training.lr_ledger import LR_SCHEDULES

from .head import EpochRecord, fit_cls_readout_head, fit_linear_head, load_head, save_head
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
from .snapshots import LATEST, RUN_ID, begin_run, save_snapshot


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
    "total_epochs",
    "selected_epoch",
    "monitor",
    "monitor_value",
    "best_value",
    "elapsed_seconds",
    "head_lr",
    "backbone_lr",
    "readout_lr",
)


def _epoch_cell(record, name: str):
    """Unavailable or inapplicable values stay blank, never a fabricated zero."""
    value = getattr(record, name)
    if isinstance(value, bool) or value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return value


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


def _render_training_curves(
    path: Path, result, rows: list[Mapping[str, Any]] | None = None
) -> bool:
    """Render the numeric history to one headless PDF page (skip without matplotlib)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except ImportError:
        print("[Warning] matplotlib is missing -> skip downstream training curves.")
        return False
    if rows is None:
        def row_value(row, key):
            return getattr(row, key, None)
        rows = list(result.history)
    else:
        def row_value(row, key):
            return row.get(key)
    def number(row, key):
        value = row_value(row, key)
        if value is None or value == "":
            return np.nan
        return float(value)
    def integer(row, key):
        value = row_value(row, key)
        if value is None or value == "":
            return None
        return int(float(value))

    epochs = [integer(row, "epoch") for row in rows]
    previous_steps = 0
    losses = []
    for row in rows:
        steps = integer(row, "completed_steps")
        updated = steps is None or steps > previous_steps
        if steps is not None:
            previous_steps = steps
        loss = number(row, "mean_loss")
        losses.append(loss if updated else np.nan)
    figure, (loss_axis, metric_axis, lr_axis) = plt.subplots(
        3, 1, figsize=(8, 9), sharex=True
    )
    loss_axis.plot(epochs, losses, label="mean training loss")
    loss_axis.set_ylabel("mean training loss")
    metric_axis.plot(epochs, [number(row, "accuracy") for row in rows], label="validation Top-1")
    metric_axis.plot(
        epochs,
        [number(row, "balanced_accuracy") for row in rows],
        label="validation balanced accuracy",
    )
    for field, label in (
        ("mean_class_recall_1_9", "band 1-9"),
        ("mean_class_recall_10_19", "band 10-19"),
        ("mean_class_recall_20_plus", "band 20+"),
    ):
        values = [number(row, field) for row in rows]
        if not np.isnan(values).all():
            metric_axis.plot(epochs, values, label=f"mean class recall {label}")
    drw_start = next(
        (integer(row, "epoch") for row in rows if (number(row, "last_lambda") or 0.0) > 0),
        None,
    )
    drw_full = next(
        (integer(row, "epoch") for row in rows if number(row, "last_lambda") == 1.0),
        None,
    )
    for field, label in (
        ("head_lr", "head LR"),
        ("backbone_lr", "backbone LR"),
        ("readout_lr", "readout LR"),
    ):
        values = [number(row, field) for row in rows]
        if not np.isnan(values).all():
            lr_axis.plot(epochs, values, label=label)
    lr_axis.set_ylabel("learning rate")
    lr_axis.set_xlabel("epoch")
    selected_epoch = int(result.selected_epoch)
    monitor = getattr(result, "effective", {}).get("monitor") if hasattr(result, "effective") else None
    best_score = getattr(result, "effective", {}).get("best_score") if hasattr(result, "effective") else None
    if rows:
        if monitor is None:
            monitor = row_value(rows[-1], "monitor")
        if best_score is None:
            candidate = row_value(rows[-1], "best_value")
            if candidate not in (None, ""):
                best_score = float(candidate)
    marker = f"selected epoch {selected_epoch}"
    if monitor:
        marker += f" monitor={monitor}"
    if best_score is not None:
        marker += f" value={float(best_score):.6g}"
    for axis in (loss_axis, metric_axis, lr_axis):
        if drw_start is not None and drw_start != drw_full:
            axis.axvline(drw_start, color="gray", linestyle=":", label="CB-DRW active")
        if drw_full is not None:
            axis.axvline(drw_full, color="gray", linestyle=":", label="CB-DRW full weight")
        axis.axvline(selected_epoch, color="black", linestyle="--", label=marker)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7)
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


def training_binding(identity, train, val):
    return {
        "feature_identity": identity,
        "classes": list(train.ordered_labels),
        "roles": {role.role: [role.source_sha256, role.data_content_sha256, role.group_column]
                  for role in (train, val)},
    }



def _checked_stage(out_dir: Path, name: str) -> tuple[Path, Path]:
    """Resolve a deployment destination and its fixed ``.part`` sibling."""
    root = Path(out_dir).resolve()
    target = out_dir / name
    part = out_dir / f"{name}.part"
    for candidate in (target, part):
        if candidate.is_symlink():
            raise ValueError(
                f"refusing to publish through the symlink {candidate}; "
                "deployment products stay inside the run directory"
            )
        if candidate.resolve(strict=False).parent != root:
            raise ValueError(
                f"deployment product {candidate} resolves outside the run directory"
            )
    return target, part


def _selected_encoder_payload(
    result,
    prepared,
    *,
    identity,
    run_id,
    trainable_blocks,
    block_names,
    image_size,
    eval_transform,
):
    """Serialize the selected epoch's backbone as a final-CLS encoder product."""
    from otuformer.vision.checkpoint import build_final_cls_payload
    from otuformer.vision.model import OTUFormerEncoder
    from otuformer.utils.position import adapt_absolute_position, encoder_position_identity

    if result.best_backbone is None:
        raise ValueError("an online fit must expose its selected backbone state")
    architecture = prepared.architecture
    encoder = OTUFormerEncoder(
        model_name=architecture.model_name,
        out_dim=int(identity["width"]),
        pretrained=False,
        img_size=int(image_size),
        reg_tokens=4 if int(architecture.added_register_tokens or 0) else None,
    )
    encoder.backbone.load_state_dict(result.best_backbone, strict=True)
    position_identity = encoder_position_identity(prepared.encoder)
    if position_identity is None:
        # Verify and record the file's own materialized lattice; a native
        # request is a verified no-op and never interpolates twice.
        position_identity = adapt_absolute_position(
            encoder,
            native_input_hw=(int(image_size), int(image_size)),
            target_input_hw=(int(image_size), int(image_size)),
        )
    from otuformer.embedding.extractor import _transform_normalization
    from otuformer.training.dataset import build_eval_transform

    width = int(identity["width"])
    input_sha = str(identity.get("checkpoint_sha256") or "")
    source_kind = identity.get("source_kind")
    return build_final_cls_payload(
        encoder,
        config={
            "model_name": str(architecture.model_name),
            "image_size": int(image_size),
            "register_tokens": int(architecture.actual_register_tokens or 0),
            "added_register_tokens": int(architecture.added_register_tokens or 0),
            "position_identity": position_identity,
        },
        feature_contract={
            "width": width,
            "image_size": int(image_size),
            "layer": "backbone.final_norm.cls_token_0",
            "eval_transform": eval_transform,
            "normalization": _transform_normalization(
                build_eval_transform(eval_transform, int(image_size))
            ),
            "norm": "backbone",
            "l2_normalize": False,
            "use_projector_output": False,
        },
        adaptation={
            "task": "classify",
            "selected_epoch": int(result.selected_epoch),
            "run_id": run_id,
            "trainable_blocks": int(trainable_blocks),
            "block_names": list(block_names),
            "source_branch": (
                "final-cls" if source_kind == "final-cls-encoder"
                else str(architecture.source_key)
            ),
            "dtype": "float32",
            "encoder_mode": "eval",
        },
        source={
            "sha256": input_sha,
            "lineage": {
                "source_kind": source_kind or "legacy-checkpoint",
                "checkpoint_sha256": input_sha,
                "source_key": str(architecture.source_key),
            },
        },
    )


def _publish_deployment(
    out_dir: Path,
    *,
    result,
    identity,
    online,
    trainable_blocks,
    block_names,
    prepared,
    run_id,
    image_size,
    eval_transform,
    train,
    val,
    input_binding,
    readout_contract=None,
    readout_state=None,
    readout_context_factory=None,
):
    """Stage, validate and publish the deployment pair (encoder then head)."""
    from otuformer.utils.checkpoint import final_cls_encoder_binding
    from .snapshots import save_snapshot

    def _publish_readout(context):
        from otuformer.vision.readout_artifact import (
            build_readout_artifact,
            save_readout_artifact,
        )

        artifact = build_readout_artifact(
            readout_contract,
            run_id=run_id,
            selected_epoch=result.selected_epoch,
            update_count=int(result.best_completed_steps),
            feature_context=context,
            fitted_state=(
                readout_state
                if readout_contract.aggregation == "weighted-sum"
                else None
            ),
        )
        _, binding = save_readout_artifact(out_dir, artifact)
        return binding

    head_identity = dict(identity)
    if not online:
        readout_binding = None
        if readout_contract is not None:
            readout_binding = _publish_readout(
                readout_context_factory(prepared.identity.checkpoint_sha256)
            )
        head_record = save_head(
            out_dir / HEAD_FILE,
            result,
            feature_identity=head_identity,
            label_schema=result.classes,
            fit_roles={"train": role_record(train), "val": role_record(val)},
            # N=0 over an adapted input binds that protected external file; a
            # legacy/declared-CSV source keeps writing a head without a binding.
            encoder_binding=input_binding,
            readout_binding=readout_binding,
        )
        return {"head": head_record, "encoder": None}

    encoder_target, encoder_part = _checked_stage(out_dir, ENCODER_FILE)
    head_target, head_part = _checked_stage(out_dir, HEAD_FILE)
    encoder_payload = _selected_encoder_payload(
        result,
        prepared,
        identity=identity,
        run_id=run_id,
        trainable_blocks=trainable_blocks,
        block_names=block_names,
        image_size=image_size,
        eval_transform=eval_transform,
    )
    import torch

    torch.save(encoder_payload, encoder_part)
    encoder_digest = sha256_file(encoder_part)
    binding = final_cls_encoder_binding(encoder_payload, encoder_digest)
    head_identity.update(
        mode="checkpoint",
        checkpoint_sha256=encoder_digest,
        branch="final-cls",
        source_kind="final-cls-encoder",
        embedding_head=None,
        image_size=int(image_size),
    )
    readout_binding = None
    if readout_contract is not None:
        readout_binding = _publish_readout(
            readout_context_factory(encoder_digest)
        )
    head_record = save_head(
        head_part,
        result,
        feature_identity=head_identity,
        label_schema=result.classes,
        fit_roles={"train": role_record(train), "val": role_record(val)},
        encoder_binding=binding,
        readout_binding=readout_binding,
    )
    # Publish the encoder first: a crash before the head rename leaves no
    # silently mixed pair, and the head's binding cannot verify a missing file.
    encoder_part.replace(encoder_target)
    head_part.replace(head_target)
    head_record = {
        **head_record,
        "path": HEAD_FILE,
        "sha256": sha256_file(head_target),
        "encoder_sha256": binding["sha256"],
    }
    encoder_record = {
        "path": ENCODER_FILE,
        "sha256": encoder_digest,
        "sha256_verified": sha256_file(encoder_target) == encoder_digest,
    }
    return {"head": head_record, "encoder": encoder_record}

def validate_training_controls(values: Mapping[str, Any], explicit) -> float | None:
    """Reject inactive or contradictory classify training controls before output."""
    import math

    from otuformer.training.lr_ledger import (
        resolve_new_run_warmup,
        validate_warmup_epochs,
    )

    schedule = str(values.get("lr_schedule") or "constant").lower()
    if schedule not in LR_SCHEDULES:
        raise ValueError(
            f"--lr-schedule must be constant or warmup-cosine, got {schedule!r}"
        )
    if values.get("resume"):
        validate_warmup_epochs(values.get("warmup_epochs"))
        resolved_warmup = None
    else:
        resolved_warmup = resolve_new_run_warmup(
            schedule,
            values.get("warmup_epochs"),
            explicit="warmup_epochs" in set(explicit),
        )
    blocks = values.get("trainable_blocks")
    blocks = 0 if blocks is None else int(blocks)
    if blocks < 0:
        raise ValueError("--trainable-blocks must be non-negative")
    backbone_lr = values.get("backbone_learning_rate")
    if backbone_lr is not None and blocks == 0:
        raise ValueError(
            "--backbone-learning-rate requires --trainable-blocks > 0; the "
            "frozen head path trains no encoder parameter."
        )
    if backbone_lr is not None and (
        not math.isfinite(float(backbone_lr)) or float(backbone_lr) <= 0
    ):
        raise ValueError("--backbone-learning-rate must be finite and positive")
    if blocks > 0:
        if values.get("embeddings"):
            raise ValueError(
                "--trainable-blocks > 0 needs --checkpoint with "
                "--input-images-dir; a fixed feature CSV cannot train the backbone."
            )
        if not values.get("checkpoint") or not values.get("input_images_dir"):
            raise ValueError(
                "--trainable-blocks > 0 requires --checkpoint and --input-images-dir."
            )
    return resolved_warmup



def validate_deployment_destinations(out_dir: Path, *, online: bool) -> None:
    """Check the mode-owned deployment targets and staging siblings early.

    Runs from semantic prepare, before in-place cleanup or overwrite: a
    symlinked or escaping head/encoder destination (or its fixed ``.part``)
    must not be discovered only during publication.
    """
    names = [HEAD_FILE, ENCODER_FILE] if online else [HEAD_FILE]
    for name in names:
        _checked_stage(out_dir, name)

def preflight_training_scope(values: Mapping[str, Any], prepared: Mapping[str, Any]) -> None:
    """Prove a resumed LR ledger still describes this trainable set.

    Runs from semantic prepare, before in-place cleanup or optimizer loading:
    the recorded group names/order, their resolved base LRs and the group count
    must match the scope this invocation would actually train.
    """
    import math

    resume = prepared.get("_resume") or values.get("_resume")
    if not resume:
        return
    state = (resume.get("fit") or {}).get("lr_schedule_state")
    if not isinstance(state, dict):
        return
    groups = state.get("groups") or []
    settings = resume.get("settings") or {}
    head_lr = float(settings.get("learning_rate"))
    blocks = int(settings.get("trainable_blocks") or 0)
    expected = [
        {
            "name": "head",
            "parameter_names": ["head.weight", "head.bias"],
            "base_lr": head_lr,
        }
    ]
    if blocks > 0:
        encoder = prepared["_encoder"].encoder
        backbone_blocks = list(encoder.backbone.blocks)
        selected = {
            id(parameter)
            for block in backbone_blocks[len(backbone_blocks) - blocks :]
            for parameter in block.parameters()
        }
        backbone_names = [
            name
            for name, parameter in encoder.named_parameters()
            if id(parameter) in selected
        ]
        backbone_lr = settings.get("backbone_learning_rate")
        expected.append(
            {
                "name": "backbone",
                "parameter_names": backbone_names,
                "base_lr": (
                    head_lr * 0.1 if backbone_lr is None else float(backbone_lr)
                ),
            }
        )
    saved_readout = (resume.get("fit") or {}).get("readout")
    if isinstance(saved_readout, dict) and "layer_weight_logits" in saved_readout:
        expected.append(
            {
                "name": "readout",
                "parameter_names": ["readout.layer_weight_logits"],
                "base_lr": head_lr,
            }
        )
    if len(groups) != len(expected):
        raise ValueError(
            f"resume requires the recorded {len(groups)} LR group(s); this "
            f"invocation trains {len(expected)}"
        )
    for stored, wanted in zip(groups, expected):
        if stored.get("name") != wanted["name"] or list(
            stored.get("parameter_names") or []
        ) != wanted["parameter_names"]:
            raise ValueError(
                "resume requires the recorded trainable parameter set; the "
                f"saved {wanted['name']!r} group does not match this invocation"
            )
        if not math.isclose(
            float(stored["base_lr"]), float(wanted["base_lr"]), rel_tol=1e-9
        ):
            raise ValueError(
                f"resume requires the recorded {wanted['name']!r} base LR "
                f"{wanted['base_lr']!r}, the ledger records {stored['base_lr']!r}"
            )

def run_train(values: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir = Path(out_dir)
    values = dict(values)
    train = selection(values, "train_data", "train")
    val = selection(values, "val_data", "val")
    check_role_pair(train, val)

    resume = values.get("_resume")
    if not resume and values.get("_resolved_warmup_epochs") is not None:
        values["warmup_epochs"] = float(values["_resolved_warmup_epochs"])
    fit_settings = (
        dict(resume["settings"])
        if resume
        else {name: values.get(name) for name in DOWNSTREAM_FIT_OPTIONS}
    )
    if not resume:
        from otuformer.utils.reproducibility import seed_rngs

        seed_rngs(int(fit_settings.get("seed", 42)))
    import torch

    from otuformer.utils.device import resolve_device
    from otuformer.utils.reproducibility import (
        loader_generator,
        make_reproducibility_settings,
    )

    resolved_device = resolve_device(str(values.get("device") or "auto"))
    current_reproducibility = make_reproducibility_settings(
        seed=int(fit_settings.get("seed", 42)),
        deterministic=bool(values.get("deterministic", False)),
        backend=resolved_device.type,
        batch_size=int(fit_settings.get("batch_size") or 32),
        num_workers=int(values.get("num_workers", 0) or 0),
        cpu_threads=torch.get_num_threads(),
    )
    loader_rng = loader_generator(
        int(fit_settings.get("seed", 42)),
        state=(resume["fit"].get("loader_rng") if resume else None),
    )
    from .features import readout_choice_from_values, readout_contract_for_encoder
    from otuformer.vision.features import cls_feature_contract_sha256
    from otuformer.vision.cls_readout import ClsReadout
    from otuformer.vision.readout_artifact import (
        backbone_state_sha256,
        build_readout_artifact,
        save_readout_artifact,
    )

    choice_values = {
        **values,
        "feature_layer_preset": fit_settings.get("feature_layer_preset"),
        "feature_aggregation": fit_settings.get("feature_aggregation"),
        "feature_patch_pool": fit_settings.get("feature_patch_pool"),
    }
    choice = readout_choice_from_values(choice_values)
    readout_mode = not choice.is_default_final_cls
    if not resume:
        if readout_mode:
            fit_settings = {
                **fit_settings,
                "feature_layer_preset": values.get("feature_layer_preset"),
                "feature_aggregation": values.get("feature_aggregation"),
                "feature_patch_pool": bool(values.get("feature_patch_pool", False)),
            }
        else:
            fit_settings = {
                **fit_settings,
                "feature_layer_preset": None,
                "feature_aggregation": None,
                "feature_patch_pool": False,
            }
    trainable_blocks = int(fit_settings.get("trainable_blocks") or 0)
    online = trainable_blocks > 0
    prepared_encoder = values.get("_encoder")
    contract = values.get("_readout_contract")
    readout_module = None
    if readout_mode:
        if prepared_encoder is None:
            raise ValueError("global CLS readout requires checkpoint plus images")
        size = int(prepared_encoder.identity.image_size)
        eval_transform = str(values.get("eval_transform", "center-crop"))
        contract = readout_contract_for_encoder(
            prepared_encoder, size, eval_transform, choice
        )
        if resume:
            recorded_sha = (resume["fit"].get("readout_binding") or {}).get(
                "feature_contract_sha256"
            )
            if recorded_sha != cls_feature_contract_sha256(contract):
                raise ValueError(
                    "resume requires the recorded CLS readout contract; explicit "
                    "conflicting readout options are not allowed"
                )
        readout_module = ClsReadout(contract)
    if online and fit_settings.get("backbone_learning_rate") is None:
        # Recorded resolved value: the default is part of the saved recipe.
        fit_settings = {
            **fit_settings,
            "backbone_learning_rate": 0.1 * float(fit_settings["learning_rate"]),
        }
    if online:
        if prepared_encoder is None or values.get("embeddings"):
            raise ValueError(
                "--trainable-blocks > 0 needs --checkpoint with --input-images-dir: "
                "a fixed feature table cannot train the backbone"
            )
    if resume and resume["in_place"]:
        for name in (RUN_RECORD_FILE, HEAD_FILE, "head.pt", "training.json", "validation.json", TRAINING_CURVES_FILE):
            (out_dir / name).unlink(missing_ok=True)
    run_id = begin_run(out_dir, resume)
    run_values = {**values, **fit_settings}
    profile = fit_settings["augmentation"]
    encode_epoch = None
    train_matrix = None
    val_table = None
    train_table = None
    block_names: list[str] = []
    if online:
        from .features import CLS_LAYER, enable_last_blocks, online_batches

        encoder = prepared_encoder.encoder.to(resolved_device)
        block_names = enable_last_blocks(encoder, trainable_blocks)
        size = int(prepared_encoder.identity.image_size)
        identity = prepared_encoder.identity.as_record()
        identity["feature_id"] = values.get("feature_id")
        identity["image_size"] = size
        eval_transform = str(values.get("eval_transform", "center-crop"))
        train_batch_size = int(fit_settings["batch_size"] or 32)
        run_values["seed"] = int(fit_settings["seed"])
        worker_count = int(values.get("num_workers", 0) or 0)
        patch_spec = None
        if readout_mode and getattr(contract, "patch_pool", None) is not None:
            patch_spec = (
                (
                    int(contract.input_hw[0]) // int(contract.patch_hw[0]),
                    int(contract.input_hw[1]) // int(contract.patch_hw[1]),
                ),
                tuple(contract.patch_hw),
            )

        def make_train_batches():
            def batches(epoch, indices):
                return online_batches(
                    train,
                    indices,
                    image_size=size,
                    augmentation=profile,
                    seed=int(fit_settings["seed"]),
                    epoch=epoch,
                    batch_size=train_batch_size,
                    num_workers=worker_count,
                    eval_transform=eval_transform,
                    patch_support_spec=patch_spec,
                    generator=loader_rng,
                )

            return batches

        def make_val_batches():
            def batches():
                return online_batches(
                    val,
                    range(len(val.ids)),
                    image_size=size,
                    augmentation="none",
                    seed=int(fit_settings["seed"]),
                    epoch=0,
                    batch_size=train_batch_size,
                    num_workers=worker_count,
                    eval_transform=eval_transform,
                    patch_support_spec=patch_spec,
                    generator=loader_rng,
                )

            return batches

        train_batches = make_train_batches()
        val_batches = make_val_batches()
        val_settings = {
            "checkpoint_image_size": size,
            "effective_image_size": size,
            "feature_mode": "online",
            "online": True,
            "trainable_blocks": trainable_blocks,
            "block_names": block_names,
        }
        train_settings = dict(val_settings)
        width = int(identity["width"])
        train_features = np.zeros((len(train.ids), width), dtype=np.float64)
        val_features = np.zeros((len(val.ids), width), dtype=np.float64)
        if readout_mode:
            identity.update(
                width=int(contract.representations[0].channels),
                cls_feature_contract_sha256=cls_feature_contract_sha256(contract),
                readout_descriptor=contract.representation_paths[0],
            )
    elif readout_mode:
        eval_transform = str(values.get("eval_transform", "center-crop"))
        size = int(prepared_encoder.identity.image_size)
        identity = prepared_encoder.identity.as_record()
        identity.update(
            feature_id=values.get("feature_id"),
            image_size=size,
            width=int(contract.representations[0].channels),
            layer="backbone.readout.global_cls",
            norm="backbone final norm, readout aggregation",
            cls_feature_contract_sha256=cls_feature_contract_sha256(contract),
            readout_descriptor=contract.representation_paths[0],
        )
        train_settings = {
            "feature_mode": "checkpoint",
            "readout": True,
            "effective_image_size": size,
        }
        val_settings = dict(train_settings)
        train_features = np.zeros((len(train.ids), identity["width"]), dtype=np.float64)
        val_features = np.zeros((len(val.ids), identity["width"]), dtype=np.float64)
    else:
        val_table, val_settings = load_features(run_values, role_selection=val)
        identity = feature_identity(values, val_table)
        if profile == "none":
            train_table, train_settings = load_features(run_values, role_selection=train)
            train_matrix = rows_for(train_table, train)
            identity = feature_identity(values, train_table)
        else:
            config = augmentation_config(profile, val_settings["effective_image_size"])
            train_settings = {**val_settings, "augmentation": config, "training_rows_per_epoch": train.row_count}
            def encode_epoch(epoch):
                table, _ = load_features(run_values, role_selection=train, epoch=epoch)
                return rows_for(table, train)
        train_features = train_matrix
        val_features = rows_for(val_table, val)

    binding = values.get("_training_binding") or training_binding(identity, train, val)
    check_role_pair(train, val)
    train_labels = [train.labels[s] for s in train.ids]
    val_labels = [val.labels[s] for s in val.ids]
    if not train_labels or not val_labels:
        raise ValueError(
            "training and validation need labelled rows present in the feature table"
        )

    image_size = int(identity.get("image_size") or 0)
    if readout_mode and image_size <= 0:
        image_size = int(prepared_encoder.identity.image_size)
    augmentation_state = {
        "version": 1,
        "profile": profile,
        "config": augmentation_config(profile, image_size),
        "eval_transform": str(values.get("eval_transform", "center-crop")),
        "image_size": image_size,
        "seed": int(fit_settings["seed"]),
        "rng_policy": AUGMENTATION_RNG_POLICY,
        "num_workers": int(values.get("num_workers", 0) or 0),
    }
    fit_input = {**fit_settings, "augmentation_state": augmentation_state}
    epoch_path = out_dir / EPOCH_METRICS_FILE
    epoch_handle, append_epoch = _open_epoch_metrics(epoch_path)
    if resume:
        for row in resume["fit"]["history"]:
            append_epoch(EpochRecord(**row))

    lr_group_names = ["head"]
    if online:
        lr_group_names.append("backbone")
    if readout_mode and getattr(contract, "aggregation", None) == "weighted-sum":
        lr_group_names.append("readout")
    last_completed_steps = (
        int(resume["fit"]["completed_steps"]) if resume else 0
    )

    def epoch_summary(record: EpochRecord) -> EpochSummary:
        updated = record.completed_steps > last_completed_steps
        validation = {
            "accuracy": record.accuracy,
            "balanced_accuracy": record.balanced_accuracy,
        }
        for field in (
            "mean_class_recall_1_9",
            "mean_class_recall_10_19",
            "mean_class_recall_20_plus",
        ):
            value = getattr(record, field)
            if value is not None:
                validation[field] = value
        lr_groups = {
            name: (
                getattr(record, f"{name}_lr") if updated else None
            )
            for name in lr_group_names
        }
        return EpochSummary(
            "Classify",
            record.epoch,
            int(fit_settings["max_epochs"]),
            record.completed_steps,
            record.mean_loss if updated else None,
            {},
            validation,
            record.monitor,
            record.monitor_value,
            record.selected_epoch,
            record.best_value,
            lr_groups,
            float(record.elapsed_seconds or 0.0),
        )

    patience = fit_settings.get("early_stopping_patience")
    print(format_training_start(
        "Classify",
        resuming=resume is not None,
        start_epoch=(int(resume["fit"]["epoch"]) + 1) if resume else 1,
        total_epochs=int(fit_settings["max_epochs"]),
        optimizer_update=last_completed_steps,
        schedule=str(fit_settings.get("lr_schedule") or "constant"),
        warmup_epochs=float(fit_settings.get("warmup_epochs") or 0.0),
        validation_every=1,
        monitor=str(fit_settings.get("monitor") or "accuracy"),
        direction="max",
        selection="monitor",
        stopping_policy="patience" if patience is not None else "horizon",
        patience_epochs=patience,
    ))

    def write_epoch(record):
        nonlocal last_completed_steps
        append_epoch(record)
        print(format_epoch_summary(epoch_summary(record)))
        last_completed_steps = record.completed_steps

    snapshots = []
    eval_transform = str(values.get("eval_transform", "center-crop"))

    def _make_readout_context(encoder_sha: str, encoder_format: str, adapted_sha):
        from .features import readout_feature_context

        return readout_feature_context(
            prepared_encoder,
            contract,
            eval_transform=eval_transform,
            encoder_sha256=encoder_sha,
            encoder_format=encoder_format,
            adapted_backbone_sha256=adapted_sha,
            source_checkpoint_sha256=prepared_encoder.identity.checkpoint_sha256,
            branch="final-cls" if online else None,
        )

    source_cache_identity = {}
    frozen_train_sources = None
    frozen_val_sources = None
    if readout_mode:
        source_cache_identity = {
            "version": 1,
            "contract_sha256": cls_feature_contract_sha256(contract),
            "encoder_sha256": prepared_encoder.identity.checkpoint_sha256,
            "eval_transform": eval_transform,
            "augmentation": profile,
            "seed": int(fit_settings["seed"]),
            "ordered_sources": list(contract.layer_paths),
            "patch_pool": getattr(contract, "patch_pool", None) is not None,
        }
        if not online:
            from .features import extract_cls_readout_source_tensors

            source_cache = {}

            def _sources(selection_obj, epoch):
                key = (selection_obj.role, epoch if profile != "none" else None)
                if key not in source_cache:
                    source_cache[key] = extract_cls_readout_source_tensors(
                        prepared_encoder,
                        contract,
                        selection_obj,
                        augmentation=profile if key[0] == "train" else "none",
                        seed=int(fit_settings["seed"]),
                        epoch=epoch,
                        eval_transform=eval_transform,
                        batch_size=int(fit_settings["batch_size"] or 32),
                        num_workers=int(values.get("num_workers", 0) or 0),
                        device=str(values.get("device") or "auto"),
                    )
                return source_cache[key]

            frozen_train_sources = lambda epoch: _sources(train, epoch)
            frozen_val_sources = lambda: _sources(val, None)

    def publish(state):
        epoch = state["epoch"]
        state["reproducibility"] = dict(current_reproducibility)
        state["loader_rng"] = loader_rng.get_state().clone()
        if readout_mode:
            weighted = contract.aggregation == "weighted-sum"
            if online:
                cur_backbone = state["backbone"]
                best_backbone_state = state["best_backbone"]
                cur_digest = backbone_state_sha256(cur_backbone)
                best_digest = backbone_state_sha256(best_backbone_state)
                cur_context = _make_readout_context(
                    cur_digest, "otuformer.backbone-state.v1", cur_digest
                )
                best_context = _make_readout_context(
                    best_digest, "otuformer.backbone-state.v1", best_digest
                )
            else:
                fixed_sha = prepared_encoder.identity.checkpoint_sha256
                fixed_format = (
                    FINAL_CLS_ENCODER_FORMAT
                    if prepared_encoder.identity.source_kind == "final-cls-encoder"
                    else "legacy-checkpoint"
                )
                cur_context = best_context = _make_readout_context(
                    fixed_sha, fixed_format, None
                )
            cur_artifact = build_readout_artifact(
                contract,
                run_id=run_id,
                selected_epoch=epoch,
                update_count=state["completed_steps"],
                feature_context=cur_context,
                fitted_state=(
                    state["readout"] if weighted else None
                ),
            )
            _, cur_binding = save_readout_artifact(out_dir, cur_artifact)
            best_artifact = build_readout_artifact(
                contract,
                run_id=run_id,
                selected_epoch=state["selected_epoch"],
                update_count=state["best_completed_steps"],
                feature_context=best_context,
                fitted_state=(
                    state["best_readout"] if weighted else None
                ),
            )
            _, best_binding = save_readout_artifact(out_dir, best_artifact)
            state["readout_binding"] = cur_binding
            state["best_readout_binding"] = best_binding
        payload = dict(
            run_id=run_id,
            binding=binding,
            settings=fit_settings,
            fit=current_fit_state(state, readout=readout_mode),
            lineage=resume["lineage"] if resume else None,
        )
        name = f"head_epoch_{epoch:04d}.pth"
        save_snapshot(out_dir / name, payload)
        save_snapshot(out_dir / LATEST, payload)
        snapshots.append(name)
        print(f"[Saved training snapshot] {out_dir / name}")

    try:
        if readout_mode:
            result = fit_cls_readout_head(
                train_labels,
                val_labels,
                fit_input,
                contract=contract,
                readout_module=readout_module,
                online_encoder=prepared_encoder.encoder if online else None,
                train_batches=train_batches if online else None,
                val_batches=val_batches if online else None,
                frozen_train_sources=frozen_train_sources,
                frozen_val_sources=frozen_val_sources,
                source_cache_identity=source_cache_identity,
                on_epoch=write_epoch,
                resume_state=resume["fit"] if resume else None,
                on_snapshot=publish,
                snapshot_interval=fit_settings["save_every_epochs"],
                strict_device_rng=bool(current_reproducibility["deterministic"]),
            )
        else:
            result = fit_linear_head(
                train_features,
                train_labels,
                val_features,
                val_labels,
                fit_input,
                long_tail=fit_settings["long_tail"],
                on_epoch=write_epoch,
                resume_state=resume["fit"] if resume else None,
                on_snapshot=publish,
                snapshot_interval=fit_settings["save_every_epochs"],
                epoch_features=encode_epoch,
                online_encoder=prepared_encoder.encoder if online else None,
                train_batches=train_batches if online else None,
                val_batches=val_batches if online else None,
                strict_device_rng=bool(current_reproducibility["deterministic"]),
            )
    finally:
        epoch_handle.close()

    published = _publish_deployment(
        out_dir,
        result=result,
        identity=identity,
        online=online,
        trainable_blocks=trainable_blocks,
        block_names=block_names,
        prepared=values.get("_encoder"),
        run_id=run_id,
        image_size=image_size,
        eval_transform=str(values.get("eval_transform", "center-crop")),
        train=train,
        val=val,
        input_binding=values.get("_encoder_binding"),
        readout_contract=contract if readout_mode else None,
        readout_state=(
            result.best_readout_state if readout_mode else None
        ),
        readout_context_factory=(
            (
                lambda encoder_digest: _make_readout_context(
                    encoder_digest,
                    (
                        FINAL_CLS_ENCODER_FORMAT
                        if online
                        else (
                            FINAL_CLS_ENCODER_FORMAT
                            if prepared_encoder.identity.source_kind == "final-cls-encoder"
                            else "legacy-checkpoint"
                        )
                    ),
                    backbone_state_sha256(result.best_backbone)
                    if result.best_backbone is not None
                    else None,
                )
            )
            if readout_mode
            else None
        ),
    )
    head_record = published["head"]
    encoder_record = published["encoder"]
    monitor_name = str(result.effective["monitor"])
    print(format_selection(
        "Classify",
        epoch=result.selected_epoch,
        monitor=monitor_name,
        direction="max",
        value=float(result.effective["best_score"]),
        checkpoint=out_dir / HEAD_FILE,
    ))
    artifacts = [
        *(([encoder_record] if encoder_record is not None else [])),
        head_record,
        *(_log_artifact(out_dir, out_dir / name) for name in [RUN_ID, *snapshots, LATEST]),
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
                        "total_epochs": row.total_epochs,
                        "selected_epoch": row.selected_epoch,
                        "monitor": row.monitor,
                        "monitor_value": row.monitor_value,
                        "best_value": row.best_value,
                        "elapsed_seconds": row.elapsed_seconds,
                        "head_lr": row.head_lr,
                        "backbone_lr": row.backbone_lr,
                        "readout_lr": row.readout_lr,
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
                "balanced_accuracy": result.history[result.selected_epoch - 1].balanced_accuracy,
                "monitor": result.effective["monitor"],
                "best_score": result.effective["best_score"],
                "stop_reason": result.effective["stop_reason"],
                "cb_drw": (
                    {
                        "used_non_uniform_weights": result.cb_drw.used_non_uniform_weights,
                        "any_non_uniform_weights": result.cb_drw.any_non_uniform_weights,
                        "uniform_class_weights": result.cb_drw.uniform_class_weights,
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
    with epoch_path.open(newline="", encoding="utf-8") as handle:
        epoch_rows = list(csv.DictReader(handle))
    if _render_training_curves(curves_path, result, epoch_rows):
        artifacts.append(_log_artifact(out_dir, curves_path))
    if result.cb_drw is not None and not result.cb_drw.used_non_uniform_weights:
        cause = (
            "these training counts give every class the same effective weight"
            if result.cb_drw.uniform_class_weights
            else "the selected head predates the reweighting ramp"
        )
        print(
            f"[Warning] CB-DRW was requested but {cause}; this checkpoint has "
            "uniform effective weights and is not evidence of CB-DRW behaviour."
        )

    record = build_downstream_record(
        command="downstream classify train",
        operation="train",
        artifact_type="linear_head",
        requested=requested_values(values),
        effective={
            "feature": train_settings,
            "class_order": list(result.classes),
            "fit": result.effective,
            "run_id": run_id,
            "resume": resume["lineage"] if resume else None,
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
            "feature_identity": identity,
            "fit_roles": {
                "train": role_record(train),
                "val": role_record(val),
            },
        },
        diagnostics={"role_pairs": pair_records([(train, val)])},
    )
    write_record(out_dir / RUN_RECORD_FILE, record)
    reason = (
        "early-stop"
        if result.effective.get("stop_reason") == "patience"
        else "horizon"
    )
    print(format_training_end(
        "Classify",
        status="completed",
        reason=reason,
        epoch=result.history[-1].epoch,
        optimizer_update=int(result.effective["completed_steps"]),
        selection="monitor",
        monitor=monitor_name,
        best_epoch=result.selected_epoch,
        best_value=float(result.effective["best_score"]),
    ))
    return record


# --------------------------------------------------------------- predict


def _head_identity(path: Path, head=None) -> dict[str, Any]:
    return {"head_sha256": head.source_sha256 if head is not None else sha256_file(Path(path))}


def _load_classification_views(values, selection):
    from .context import load_classification_view_tables, load_features

    sizes = tuple(values.get("_classification_sizes") or ())
    if (
        values.get("checkpoint")
        and len(sizes) > 1
        and values.get("_encoder") is not None
    ):
        return load_classification_view_tables(
            values, selection, sizes, journal=values.get("_batch_resume")
        )
    table, settings = load_features(values, role_selection=selection)
    return [table], settings


def _classification_fused_scores(values, head, tables, selection, *, use_cache=True):
    from .context import rows_for
    from .multiscale import mean_view_log_probabilities, stable_log_softmax
    from .recovery import cached_logits, cached_view_logits

    journal = values.get("_batch_resume") if use_cache else None
    if len(tables) > 1:
        if journal is not None:
            logits_views = cached_view_logits(values, head, tables, selection)
        else:
            logits_views = [
                head.logits(rows_for(table, selection)) for table in tables
            ]
    else:
        if journal is not None:
            logits = cached_logits(values, head, tables[0], selection)
        else:
            logits = head.logits(rows_for(tables[0], selection))
        logits_views = [logits]
    log_probabilities = [stable_log_softmax(logits) for logits in logits_views]
    fused_log_probabilities = (
        log_probabilities[0]
        if len(log_probabilities) == 1
        else mean_view_log_probabilities(log_probabilities)
    )
    ranking_scores = (
        fused_log_probabilities
        if len(log_probabilities) > 1
        else logits_views[0]
    )
    if len(logits_views) == 1:
        # Preserve historical single-view calibration thresholds bit-for-bit.
        matrix = np.asarray(logits_views[0], dtype=np.float64)
        exponentiated = np.exp(matrix - matrix.max(axis=1, keepdims=True))
        probabilities = exponentiated / exponentiated.sum(axis=1, keepdims=True)
    else:
        probabilities = np.exp(fused_log_probabilities)
    return fused_log_probabilities, probabilities, ranking_scores


def _descriptor_tables(values, tables, selection):
    from .context import fused_descriptor_table

    if len(tables) <= 1:
        return tables[0]
    source = (
        Path(values["checkpoint"])
        if values.get("checkpoint")
        else Path(selection.image_root)
    )
    return fused_descriptor_table(
        tables, selection, source_path=source, identity=tables[0].identity
    )


def _softmax_scores(head, table, sel) -> np.ndarray:
    return known_score(head.logits(rows_for(table, sel)))


def _top_labels(classes, log_probabilities: np.ndarray, position: int) -> str:
    """Rank fused log probabilities so extreme probabilities keep their order."""
    order = np.argsort(-log_probabilities[position], kind="stable")[:5]
    return json.dumps([str(classes[index]) for index in order], ensure_ascii=False)


def _cosine_scores(gallery, gallery_table, sel, table) -> np.ndarray:
    ranking = rank_gallery(
        gallery_table, gallery, table, sel, requested_k=1
    )
    per_query = gallery_scores(ranking)
    return gallery_score([per_query[s] for s in sel.ids])


def run_predict(values: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir = Path(out_dir)
    recipe = values.get("_classification_recipe")
    input_selection = selection(values, "input_data", "input")
    input_tables, settings = _load_classification_views(values, input_selection)
    head_path = Path(values["head"])
    head = values.get("_head") or load_head(
        head_path,
        feature_identity=feature_identity(values, input_tables[0]),
        encoder_binding=values.get("_encoder_binding"),
    )

    from .recovery import (
        cached_cosine,
        feature_row_generation,
        gallery_feature_generation,
        validate_prediction_journal,
    )
    policy: ThresholdPolicy | None = None
    calibration_record: dict[str, Any] | None = None
    threshold_record: dict[str, Any] = {
        "status": "not_provided",
        "reason": "no rejection requested",
    }

    artifact = (
        (values.get("_calibration") or _calibration_artifact(Path(values["calibration"])))
        if values.get("calibration") is not None
        else None
    )
    method = artifact.method if artifact is not None else None
    uses_gallery = values.get("reject_gallery_cosine") is not None or method in (
        "gallery-cosine",
        "both",
    )
    gallery_sel = gallery_table = gallery_descriptor = query_descriptor = None
    if uses_gallery:
        gallery_sel = selection(values, "gallery_data", "gallery")
        gallery_tables, _ = _load_classification_views(values, gallery_sel)
        gallery_descriptor = _descriptor_tables(values, gallery_tables, gallery_sel)
        query_descriptor = _descriptor_tables(values, input_tables, input_selection)
        gallery_table = gallery_descriptor

    if artifact is not None:
        artifact.check_compatible(
            head_identity=_head_identity(head_path, head),
            feature_identity=declared_feature_identity(values, input_tables[0]),
            gallery_identity=(
                gallery_identity(gallery_descriptor, gallery_sel)
                if uses_gallery
                else None
            ),
            scoring_algorithm="exact-cosine",
            inference_recipe=recipe,
        )
        payload = artifact.record
        policy = _policy_from_record(payload["policy"], method)
        calibration_record = {
            "status": "applied",
            "artifact": str(values["calibration"]),
            "artifact_sha256": payload["_consumed_sha256"],
            "protocol": payload.get("protocol"),
            "method": method,
            "roles": payload.get("roles") or {},
        }
        if recipe is not None:
            calibration_record["inference_recipe"] = dict(recipe)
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
        if recipe is not None:
            threshold_record["inference_recipe"] = dict(recipe)

    journal = values.get("_batch_resume")
    if journal is not None:
        validate_prediction_journal(journal, recipe)
    log_probabilities, probabilities, ranking_scores = _classification_fused_scores(
        values, head, input_tables, input_selection
    )
    candidates = [
        head.classes[int(index)]
        for index in np.argmax(ranking_scores, axis=1)
    ]
    rows_out: list[dict[str, Any]] = []
    if policy is None:
        for position, sample_id in enumerate(input_selection.ids):
            rows_out.append(
                {
                    "sample_id": sample_id,
                    "candidate": candidates[position],
                    "final_label": candidates[position],
                    "max_softmax": float(probabilities[position].max()),
                    "top5": _top_labels(head.classes, ranking_scores, position),
                    "candidate_encoding": "json",
                }
            )
        decisions = None
    else:
        softmax_scores = (
            probabilities.max(axis=1)
            if policy.method in ("max-softmax", "both")
            else None
        )
        cosine_scores = (
            cached_cosine(
                values,
                gallery_sel,
                gallery_descriptor,
                input_selection,
                query_descriptor,
            )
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
                "threshold_policy": json.dumps(decision.policy, sort_keys=True, separators=(",", ":")),
                "candidate_encoding": "json",
                "max_softmax": float(probabilities[position].max()),
                "top5": _top_labels(head.classes, ranking_scores, position),
            }
            for name, value in decision.scores.items():
                row[name.replace("-", "_")] = value
            rows_out.append(row)

    for row in rows_out:
        row.update(input_selection.input_metadata.get(row["sample_id"], {}))
    if journal is not None:
        from .context import rows_for

        view_vectors = [
            rows_for(table, input_selection) for table in input_tables
        ]
        vectors = (
            rows_for(query_descriptor, input_selection)
            if query_descriptor is not None
            else view_vectors[0]
        )
        gallery_generation = (
            gallery_feature_generation(gallery_descriptor, gallery_sel)
            if uses_gallery
            else None
        )
        for position, row in enumerate(rows_out):
            key = row["sample_id"]
            dependencies = {
                "row": feature_row_generation(
                    input_selection.role, key, vectors[position]
                )
            }
            if len(view_vectors) > 1:
                dependencies["views"] = [
                    feature_row_generation(
                        input_selection.role, key, matrix[position]
                    )
                    for matrix in view_vectors
                ]
            if uses_gallery:
                dependencies["gallery"] = gallery_generation
            result: dict[str, Any] = {
                "prediction": row,
                "score_product_contract": "probabilities-and-log-probabilities",
                "inference_recipe": (
                    dict(recipe) if isinstance(recipe, Mapping) else None
                ),
            }
            if values.get("save_probabilities"):
                result["probabilities"] = probabilities[position].tolist()
                result["log_probabilities"] = log_probabilities[position].tolist()
            saved = journal.read_unit("prediction", key)
            expected = {"dependencies": dependencies, "result": result}
            if saved != expected:
                journal.commit_unit(
                    "prediction", key, expected, files=[]
                )
    (out_dir / "logits.csv").unlink(missing_ok=True)
    if not values.get("save_probabilities"):
        for stale in ("probabilities.csv", "log_probabilities.csv"):
            (out_dir / stale).unlink(missing_ok=True)
    artifacts = [write_rows(out_dir / PREDICTIONS_FILE, rows_out)]
    probability_columns = None
    log_probability_columns = None
    if values.get("save_probabilities"):
        probability_columns = {
            label: f"prob_{label}" for label in head.classes
        }
        log_probability_columns = {
            label: f"log_prob_{label}" for label in head.classes
        }
        artifacts.append(write_rows(out_dir / "probabilities.csv", [
            {
                "sample_id": sample_id,
                **dict(
                    zip(
                        probability_columns.values(),
                        map(float, row),
                        strict=True,
                    )
                ),
            }
            for sample_id, row in zip(
                input_selection.ids, probabilities, strict=True
            )
        ]))
        artifacts.append(write_rows(out_dir / "log_probabilities.csv", [
            {
                "sample_id": sample_id,
                **dict(
                    zip(
                        log_probability_columns.values(),
                        map(float, row),
                        strict=True,
                    )
                ),
            }
            for sample_id, row in zip(
                input_selection.ids, log_probabilities, strict=True
            )
        ]))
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
        "feature_identity": feature_identity(values, input_tables[0]),
        "head_identity": _head_identity(head_path, head),
    }
    if probability_columns is not None:
        summary["probability_columns"] = probability_columns
        summary["log_probability_columns"] = log_probability_columns
    if recipe is not None:
        summary["inference_recipe"] = dict(recipe)
    artifacts.append(write_json(out_dir / "summary.json", summary))
    roles = {"input": role_record(input_selection)}
    if gallery_sel is not None:
        roles["gallery"] = role_record(gallery_sel)
    effective_feature = dict(settings)
    if recipe is not None:
        effective_feature["inference_recipe"] = dict(recipe)
        if len(recipe.get("sizes") or ()) > 1:
            effective_feature["view_image_sizes"] = list(recipe["sizes"])
            effective_feature["tta_scales"] = list(recipe["sizes"][1:])
    effective = {
        "feature": effective_feature,
        "candidate_counts": summary["candidate_count"],
    }
    if recipe is not None:
        effective["inference_recipe"] = dict(recipe)
    record = build_downstream_record(
        command="downstream classify predict",
        operation="predict",
        artifact_type=(
            "predictions_with_rejection" if decisions is not None else "closed_set_predictions"
        ),
        requested=requested_values(values),
        effective=effective,
        roles=roles,
        artifacts=artifacts,
        task_head={
            "artifact": head_path.name,
            "classes": len(head.classes),
            "class_order": list(head.classes),
            "identity": _head_identity(head_path, head),
            "fit_roles": head.fit_roles,
        },
        calibration=calibration_record,
        thresholds=threshold_record,
    )
    write_record(out_dir / RUN_RECORD_FILE, record)
    return record


def _calibration_artifact(path: Path) -> CalibrationArtifact:
    """Rebuild a saved artifact so its own compatibility rule can be applied."""
    try:
        raw = Path(path).read_bytes()
        payload = json.loads(raw)
        import hashlib

        payload["_consumed_sha256"] = hashlib.sha256(raw).hexdigest()
        method = str(payload["method"])
        policy = _policy_from_record(payload["policy"], method)
        if policy.method != method:
            raise ValueError(
                f"calibration method {method!r} conflicts with policy method {policy.method!r}"
            )
        recipe = payload.get("inference_recipe")
        if recipe is not None:
            from .multiscale import validate_classification_inference_recipe

            recipe = validate_classification_inference_recipe(
                recipe, gallery=method in ("gallery-cosine", "both")
            )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid calibration artifact {path}: {error}") from error
    return CalibrationArtifact(
        method=method,
        policy=policy,
        head_identity=payload.get("head_identity"),
        feature_identity=payload.get("feature_identity"),
        gallery_identity=payload.get("gallery_identity"),
        scoring_algorithm=str(payload.get("scoring_algorithm") or "exact-cosine"),
        protocol=str(payload.get("protocol") or "known_only"),
        record=payload,
        inference_recipe=recipe,
    )


def _policy_from_record(record: Mapping[str, Any], method: str) -> ThresholdPolicy:
    from .rejection import policy_from_record

    return policy_from_record(record, method)


def _role_overlap(sel, record: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    """ID and group overlap of one selection with a recorded prior role."""
    overlap_ids = set(sel.ids) & set(record.get("ids") or [])
    overlap_groups: set[str] = set()
    if sel.grouping_verified and sel.group_column == record.get("group_column"):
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
    unverified = []
    checks: list[dict[str, Any]] = []
    for name, sel in (("known", known), ("unknown", unknown)):
        if sel is None:
            continue
        for prior_name, prior in (("train", train), ("val", val)):
            if not isinstance(prior, Mapping):
                unverified.append(f"head:{prior_name}")
                continue
            evidence = overlap_report(sel.ids, None, prior)
            if not evidence["verified_by_id"]:
                unverified.append(f"head:{prior_name}:id_inventory")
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
    reuse_ids, reuse_groups = _role_overlap(known, val) if isinstance(val, Mapping) else (set(), set())
    reuse = bool(reuse_ids or reuse_groups) if isinstance(val, Mapping) else None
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
    if known.grouping_verified and (not isinstance(val, Mapping) or not val.get("groups") or known.group_column != val.get("group_column")):
        unverified.append("group")
    if unverified:
        record["unverified"] = sorted(set(unverified))
    return reuse, record


# -------------------------------------------------------------- calibrate


def _check_calibration_classes(known, unknown, modeled_classes) -> None:
    outside = set(known.ordered_labels) - set(modeled_classes)
    if outside:
        raise ValueError(
            "known calibration classes must belong to the modeled vocabulary; "
            "unmodeled species: " + ", ".join(sorted(outside))
        )
    if unknown is None:
        return
    overlapping = set(modeled_classes) & set(unknown.ordered_labels)
    if overlapping:
        raise ValueError(
            "unknown calibration must be class-disjoint from the known "
            "universe; overlapping species: " + ", ".join(sorted(overlapping))
        )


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

    known_features, _known_settings = _load_classification_views(values, known)
    head_path = Path(values["head"])
    head = values.get("_head") or load_head(
        head_path,
        feature_identity=feature_identity(values, known_features[0]),
        encoder_binding=values.get("_encoder_binding"),
    )
    _check_calibration_classes(known, unknown, head.classes)
    method = str(values["score_method"])
    recipe = values.get("_classification_recipe")

    gallery_sel = None
    gallery_table = None
    if method in ("gallery-cosine", "both"):
        gallery_sel = selection(values, "gallery_data", "gallery")
        check_role_pair(known, gallery_sel)
        if unknown is not None:
            check_role_pair(unknown, gallery_sel)
        gallery_tables, _ = _load_classification_views(values, gallery_sel)
        gallery_table = _descriptor_tables(values, gallery_tables, gallery_sel)

    _known_validation_reuse, head_role_checks = _role_reuse_checks(
        head, known, unknown
    )

    if method in ("max-softmax", "both"):
        _known_logp, known_probs, _known_ranking = _classification_fused_scores(
            values, head, known_features, known, use_cache=False
        )
        known_softmax = known_probs.max(axis=1)
    else:
        known_softmax = None
    if method in ("gallery-cosine", "both"):
        known_descriptor = _descriptor_tables(values, known_features, known)
        known_cosine = _cosine_scores(
            gallery_sel, gallery_table, known, known_descriptor
        )
    else:
        known_cosine = None
    unknown_softmax = unknown_cosine = None
    if unknown is not None:
        unknown_tables, _ = _load_classification_views(values, unknown)
        if method in ("max-softmax", "both"):
            _unknown_logp, unknown_probs, _unknown_ranking = _classification_fused_scores(
                values, head, unknown_tables, unknown, use_cache=False
            )
            unknown_softmax = unknown_probs.max(axis=1)
        if method in ("gallery-cosine", "both"):
            unknown_descriptor = _descriptor_tables(values, unknown_tables, unknown)
            unknown_cosine = _cosine_scores(
                gallery_sel, gallery_table, unknown, unknown_descriptor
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

    gallery_identity_record = None
    if gallery_sel is not None:
        gallery_identity_record = gallery_identity(gallery_table, gallery_sel)
    if calibration.insufficient_resolution:
        print(
            "[Warning] the requested cap is finer than the empirical "
            f"resolution 1/{calibration.unknown_total or calibration.known_total}; "
            "the operating point cannot be distinguished at this sample size."
        )

    artifact = CalibrationArtifact(
        method=method,
        policy=calibration.policy,
        head_identity=_head_identity(head_path, head),
        feature_identity=feature_identity(values, known_features[0]),
        gallery_identity=gallery_identity_record,
        scoring_algorithm="exact-cosine",
        protocol=calibration.protocol,
        record=calibration.as_record(),
        inference_recipe=recipe,
    )
    calibration_record = calibration.as_record()
    if unknown is not None:
        decisions = apply_threshold(unknown.ids, [head.classes[0]] * len(unknown.ids),
                                    policy=calibration.policy, softmax_scores=unknown_softmax, cosine_scores=unknown_cosine)
        per_species = {}
        for decision in decisions.decisions:
            label = unknown.labels[decision.sample_id]
            counts = per_species.setdefault(label, {"label": label, "accepted": 0, "total": 0})
            counts["total"] += 1
            counts["accepted"] += int(decision.accepted)
        calibration_record["unknown_species"] = list(sorted(per_species.values(), key=lambda row: row["label"]))
        calibration_record["species_equal_unknown_false_acceptance"] = float(np.mean([
            row["accepted"] / row["total"] for row in per_species.values()
        ]))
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
        **({"inference_recipe": dict(recipe)} if recipe is not None else {}),
        "calibration": calibration_record,
        "roles": {
            "known": role_record(known),
            **(
                {"unknown": role_record(unknown)}
                if unknown is not None
                else {}
            ),
            **(
                {"gallery": role_record(gallery_sel)}
                if gallery_sel is not None
                else {}
            ),
        },
    }
    artifacts = [write_json(out_dir / CALIBRATION_FILE, payload)]

    record = build_downstream_record(
        command="downstream classify calibrate",
        operation="calibrate",
        artifact_type="threshold_calibration",
        requested=requested_values(values),
        effective={
            "feature": _known_settings,
            "calibration": calibration.as_record(),
            **({"inference_recipe": dict(recipe)} if recipe is not None else {}),
        },
        roles={
            "known": role_record(known),
            **({"unknown": role_record(unknown)} if unknown is not None else {}),
            **(
                {"gallery": role_record(gallery_sel)}
                if gallery_sel is not None
                else {}
            ),
        },
        artifacts=artifacts,
        split={
            "status": "declared",
            "roles": {
                "known": str(known.path),
                **({"unknown": str(unknown.path)} if unknown is not None else {}),
                **(
                    {"gallery": str(gallery_sel.path)}
                    if gallery_sel is not None
                    else {}
                ),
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
    from .recovery import recovered_ranking
    ranking = recovered_ranking(
        values, gallery_table,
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
        requested=requested_values(values),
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

    from .recovery import recovered_ranking, recovered_knn
    ranking = recovered_ranking(values, gallery_table, gallery, query_table, query,
                                requested_k=int(values["k"]), gallery_labels=gallery.labels)
    result = recovered_knn(values, ranking, gallery)
    prediction_rows = [
        {
            "sample_id": prediction.query_id,
            "predicted": prediction.predicted,
            "candidates": len(prediction.candidates),
            "candidate_labels": json.dumps([candidate.label for candidate in prediction.candidates], ensure_ascii=False),
            "candidate_encoding": "json",
            **query.input_metadata.get(prediction.query_id, {}),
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
        "classes": len(gallery.ordered_labels),
        "fraction_queries_with_five_candidates": sum(len(prediction.candidates) >= 5 for prediction in result.predictions) / len(result.predictions) if result.predictions else None,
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
        requested=requested_values(values),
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
    recorded = next(
        (item for item in record.get("artifacts", []) if item.get("path") == base.name),
        None,
    )
    if recorded is None or recorded.get("sha256") != sha256_file(base):
        return {}, [f"{RUN_RECORD_FILE} does not authenticate {base.name}"]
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
    required = []
    operation = record.get("operation")
    if operation == "predict":
        required.extend(("head:train", "head:val"))
        method = (record.get("thresholds") or {}).get("method")
        if method in ("gallery-cosine", "both"):
            required.append("predict:gallery")
        calibration = record.get("calibration") or {}
        if calibration.get("status") == "applied":
            required.append("calibration:known")
            if calibration.get("protocol") == "known_plus_unknown":
                required.append("calibration:unknown")
            if method in ("gallery-cosine", "both"):
                required.append("calibration:gallery")
    elif operation in ("retrieve", "knn"):
        required.append(f"{operation}:gallery")
    missing = [f"missing required role evidence: {name}" for name in required if name not in prior]
    return prior, missing


def _held_out_check(
    selections: Sequence[tuple[str, Any]], prior: Mapping[str, Any], unverified: list[str]
) -> dict[str, Any]:
    """Report test-vs-prior overlap without claiming an unverified pass."""
    checks: list[dict[str, Any]] = []
    reasons = list(unverified)
    overlapped = False
    if any(name.startswith("predict:") or name.startswith("head:") for name in prior):
        for name in ("head:train", "head:val"):
            if name not in prior:
                reasons.append(f"missing required role evidence: {name}")
    missing_roles = sorted({reason.split(": ", 1)[1] for reason in reasons if reason.startswith("missing required role evidence: ")})
    for test_name, sel in selections:
        checks.extend({"test": test_name, "prior": name, "status": "missing_evidence", "verified_by_id": False}
                      for name in missing_roles)
        groups = (
            sorted(set(sel.groups.values())) if sel.grouping_verified else None
        )
        for prior_name, role in prior.items():
            report = overlap_report(sel.ids, groups, role, group_column=sel.group_column)
            status = "overlap" if report.get("overlap_ids") or report.get("overlap_groups") else (
                "verified" if report.get("verified_by_id") else "missing_evidence")
            checks.append({"test": test_name, "prior": prior_name, "status": status, **report})
            overlapped = overlapped or bool(
                report.get("overlap_ids") or report.get("overlap_groups")
            )
            if not report.get("verified_by_id"):
                reasons.append(f"{prior_name} has missing or invalid sample-id inventory")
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


CLASSIFICATION_METRIC_ORDER = (
    "classes", "samples", "known_samples", "out_of_vocabulary_samples",
    "top1_accuracy", "top5_accuracy", "known_top1_accuracy", "known_top5_accuracy",
    "balanced_accuracy", "macro_precision", "weighted_precision", "weighted_recall",
    "macro_f1", "weighted_f1", "mcc", "known_false_rejection",
    "correct_known_acceptance", "unknown_false_acceptance",
    "species_equal_unknown_false_acceptance", "auroc_max_softmax", "auroc_gallery_cosine",
)


def _metric_rows(evaluation: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Aggregate metrics as rows; an unavailable metric keeps a blank value."""
    metrics = {
        str(name): value
        for name, value in (evaluation.get("metrics") or {}).items()
        if not isinstance(value, (dict, list))
    }
    unavailable = evaluation.get("unavailable_metrics") or {}
    rows = [
        {"metric": name, "value": metrics.get(name, ""), "unavailable_reason": unavailable.get(name, "")}
        for name in metrics.keys() | unavailable.keys()
    ]
    order = {name: index for index, name in enumerate(CLASSIFICATION_METRIC_ORDER)}
    rows.sort(key=lambda row: (order.get(row["metric"], len(order)), row["metric"]))
    return rows


def _render_confusion_matrix(path: Path, classes, normalized) -> None:
    """Render the CSV's row-normalized matrix without hiding large vocabularies."""
    from otuformer.utils.confusion import render_confusion_matrix

    render_confusion_matrix(
        path,
        classes,
        normalized,
        title="Row-normalized confusion matrix (known truth)",
    )


def prepare_evaluate(values: Mapping[str, Any]) -> dict[str, Any]:
    """Load and validate saved evidence before a requested output is cleared."""
    from .evaluation import evaluate_artifact, resolve_prediction_path, require_complete_batch_product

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
    predictions = Path(values["predictions"])
    publication = require_complete_batch_product(predictions)
    consumed_predictions = resolve_prediction_path(predictions)
    prediction_digest = sha256_file(consumed_predictions)
    result = evaluate_artifact(predictions, truth=truth, query=query, gallery=gallery)
    prior_roles, missing_evidence = _prior_role_evidence(predictions)
    if require_complete_batch_product(predictions) != publication:
        raise ValueError("publication changed while preparing evaluation")
    if sha256_file(consumed_predictions) != prediction_digest:
        raise ValueError("saved predictions changed while preparing evaluation")
    if query is not None and gallery is not None:
        check_role_pair(query, gallery)
        recorded_gallery = prior_roles.get("retrieve:gallery") or prior_roles.get("knn:gallery")
        if recorded_gallery is not None and (
            list(gallery.ids) != recorded_gallery.get("ids")
            or gallery.source_sha256 != recorded_gallery.get("sha256")
        ):
            raise ValueError(
                "the supplied gallery selection differs from the gallery recorded by the saved run; "
                "use the original file byte-for-byte, including row order and formatting"
            )
    evidence_dir = predictions if predictions.is_dir() else predictions.parent
    protected = [consumed_predictions, *[
        evidence_dir / name for name in (RUN_RECORD_FILE, "summary.json", EVIDENCE_FILE)
        if (evidence_dir / name).is_file()
    ]]
    if publication is not None:
        protected.extend([evidence_dir / ".batch-resume", evidence_dir / ".batch-resume/final.json"])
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
    return dict(truth=truth, query=query, gallery=gallery, result=result, prior_roles=prior_roles,
                missing_evidence=missing_evidence, held_out=held_out, species_check=species_check,
                prediction_digest=prediction_digest, _protected_paths=protected)


def run_evaluate(
    values: Mapping[str, Any], out_dir: Path, *, prepared: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    prepared = prepared or prepare_evaluate(values)
    truth, query, gallery = (prepared[name] for name in ("truth", "query", "gallery"))
    result = prepared["result"]
    prior_roles = prepared["prior_roles"]
    missing_evidence = prepared["missing_evidence"]
    held_out = prepared["held_out"]
    species_check = prepared["species_check"]
    metric_rows = _metric_rows(result)
    ordered_metrics = {row["metric"]: result["metrics"][row["metric"]]
                       for row in metric_rows if row["metric"] in result["metrics"]}
    artifacts = [
        write_json(out_dir / METRICS_FILE, ordered_metrics, sort_keys=False),
        write_rows(out_dir / "metrics.csv", metric_rows),
    ]
    if result.get("per_class"):
        artifacts.append(write_rows(out_dir / "per_class.csv", result["per_class"]))
    if result.get("coverage"):
        coverage = result["coverage"]
        artifacts.append(write_rows(out_dir / "confusion.csv", coverage))
        classes = [row["label"] for row in result["per_class"]]
        by_pair = {(row["true"], row["predicted"]): row["count"] for row in coverage}
        counts = []
        normalized = []
        for label in classes:
            cells = [by_pair[label, prediction] for prediction in classes]
            total = sum(cells)
            counts.append([label, *cells])
            normalized.append([label, *(count / total if total else None for count in cells)])
        artifacts.extend([
            write_csv_table(out_dir / "confusion_matrix.csv", ["label", *classes], counts),
            write_csv_table(out_dir / "confusion_matrix_normalized.csv", ["label", *classes], normalized),
        ])
        pdf_path = out_dir / "confusion.pdf"
        _render_confusion_matrix(pdf_path, classes, [row[1:] for row in normalized])
        artifacts.append(_log_artifact(out_dir, pdf_path))
        artifacts.append(write_json(out_dir / "summary.json", {
            "task": result["task"],
            "metrics": result["metrics"],
            "unavailable_metrics": result["unavailable_metrics"],
            "confusion": {
                "classes": classes,
                "truth": "known modeled classes only",
                "prediction": "predicted" if result["task"] == "knn" else "candidate",
                "excluded_out_of_vocabulary_samples": result["metrics"]["out_of_vocabulary_samples"],
            },
        }))
    if result.get("per_species"):
        artifacts.append(write_rows(out_dir / "per_species.csv", result["per_species"]))

    record = build_downstream_record(
        command="downstream classify evaluate",
        operation="evaluate",
        artifact_type=f"{result['task']}_evaluation",
        requested=requested_values(values),
        effective={"task": result["task"], "predictions_sha256": prepared["prediction_digest"]},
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
            "unavailable_metrics": result.get("unavailable_metrics", {}),
            "prior_roles": sorted(prior_roles),
            "held_out_unverified": list(missing_evidence),
            "unknown_species": species_check,
        },
    )
    write_record(out_dir / RUN_RECORD_FILE, record)
    return record
