"""pretrain command - SSL self-supervised pre-training."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import typer

from otuformer.cli import (
    SIZE_EXAMPLES,
    _parse_size,
    _validate_augmentation,
    _validate_orientation_policy,
    docs_url,
    format_user_command,
    orientation_policy_choices,
    pretrain_augmentation_choices,
    relational_center_source_choices,
    relational_pairing_choices,
    relational_teacher_view_choices,
    requested_display,
    source_is_commandline as _source_is_commandline,
)
from otuformer.cli.constraints import (
    validate_mask_ratio,
    validate_patch_options,
)
from otuformer.constants import (
    DINO_CENTERING_MODES,
    DINO_PROTOTYPES_MIN,
    IBOT_PROTOTYPES_MIN,
    MASKING_STRATEGIES,
    PATCH_LOSS_MODES,
    REGISTER_TOKEN_CHOICES,
    SSL_METHODS,
)

def _pretrain_loader_steps(
    ns,
    resume_state,
    relational_queue_preparation,
    *,
    batch_size: int,
    image_paths=None,
) -> int:
    """Predict ``len(loader)`` for the training loader before it exists.

    The loader drops the last partial batch and reads one row per selected image,
    so the count is a pure function of the resolved selection and batch size.
    Returning the true count (rather than a "unknown" placeholder) lets a saved
    ``steps_per_epoch`` be checked before any output is cleared.
    """
    if relational_queue_preparation is not None and relational_queue_preparation.active:
        rows = len(relational_queue_preparation.data.image_keys)
    elif image_paths is not None:
        rows = len(image_paths)
    else:
        from otuformer.training.dataset import resolve_dataset_image_paths

        rows = len(
            resolve_dataset_image_paths(ns.train_data, ns.input_images_dir)
        )
    # The training loader is ``drop_last=True``, so a selection smaller than one
    # batch yields **zero** steps. Flooring that to 1 would let a resume that the
    # real loader cannot serve reach output preparation.
    steps = rows // int(batch_size)
    if steps < 1:
        raise ValueError(
            f"The training loader would yield 0 steps: {rows} selected row(s) "
            f"with --batch-size {int(batch_size)} and drop_last=True. Select at "
            "least one full batch."
        )
    return steps


#! In-memory handoffs on the CLI namespace: never printed as parameters and
#! never saved in the checkpoint ``args`` record.
_CLI_HANDOFF_ARGS = frozenset(
    {
        "pretrain_initialization_prepared",
        "pretrain_dense_settings",
        "pretrain_dense_dependency",
        "pretrain_resolved_images",
        "pretrain_evaluation_images",
    }
)


app = typer.Typer(
    help=(
        "SSL self-supervised pre-training (DINO/iBOT style).\n\n"
        "Trains a student-teacher ViT backbone using global/local crops and a\n"
        "patch-level objective (none | consistency | masked-feature | ibot).\n"
        "Outputs checkpoints that can be used for fine-tuning or direct\n"
        "embedding extraction.\n\n"
        "Quick example:\n\n"
        "  otuformer pretrain --train-data images.csv --input-images-dir ./images\n"
        "  otuformer pretrain --input-images-dir ./images --model-name vit_small_patch16_224 --max-epochs 100\n"
        "\nDocs:\n"
        f"  {docs_url('pretrain')}\n"
        f"  {docs_url('training-augmentation')}\n"
    )
)


def _parse_mask_ratio(value: object) -> object:
    """Parse ``auto`` or a float in ``(0, 1)``; return ``"auto"`` or the float."""
    try:
        return validate_mask_ratio(value)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None


# Canonical values shared with the training code and the schema export. The
# imported names are used directly; no local copy is kept.
PATCH_LOSS_CHOICES = PATCH_LOSS_MODES
MASKING_STRATEGY_CHOICES = MASKING_STRATEGIES


def _validate_patch_options(
    patch_loss: str,
    masking_strategy: str,
    ibot_prototypes: int,
    patch_target_preset: str | None = None,
) -> None:
    """Reject unknown enum values before any output directory is touched."""
    try:
        validate_patch_options(
            patch_loss, masking_strategy, ibot_prototypes, patch_target_preset
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None


@app.callback(invoke_without_command=True)
def pretrain(
    ctx: typer.Context,
    train_data: Path | None = typer.Option(
        None,
        "--train-data",
        help=(
            "Optional CSV with an 'image' column (paths relative to --input-images-dir). "
            "If omitted, all images under --input-images-dir are used recursively."
        ),
        rich_help_panel='Input and identity',
    ),
    input_images_dir: Path = typer.Option(
        ..., "--input-images-dir", help="Root image directory.",
        rich_help_panel='Input and identity',
    ),
    init_checkpoint: str = typer.Option(
        "",
        "--init-checkpoint",
        help=(
            "Start a NEW run from a recognized OTU SSL checkpoint, transferring "
            "only the selected backbone branch. Mutually exclusive with --resume; "
            "heads, optimizer, schedules and history all start fresh, and the "
            "source file is hashed but never modified."
        ),
        rich_help_panel='Feature source',
    ),
    init_source: str = typer.Option(
        "teacher",
        "--init-source",
        help=(
            "Branch to transfer from --init-checkpoint: teacher (EMA) or student. "
            "The selected branch must exist; the other is never substituted."
        ),
        rich_help_panel='Feature source',
    ),
    model_name: str = typer.Option(
        "vit_tiny_patch16_224",
        "--model-name",
        help="timm backbone name used for student/teacher encoders.",
        rich_help_panel="Model",
    ),
    register_tokens: str = typer.Option(
        "none",
        "--register-tokens",
        help=(
            "Register tokens for an eligible single-CLS timm VisionTransformer: "
            "'none' (default), '0' or '4'. 'none' keeps the backbone's own "
            "architecture (no registers on a plain ViT, or a native-register "
            "model's own count) and is recorded as null in the saved args. An "
            "explicit '0' is not the same as 'none': it is rejected on a "
            "CLS-free backbone. Explicit values are rejected on native-register "
            "backbones."
        ),
        rich_help_panel="Model",
    ),
    out_dim: int = typer.Option(
        256,
        "--out-dim",
        help=(
            "SSL projector output dimension D. In relational it is the "
            "projection width; in DINO it is the bottleneck width that "
            "--use-projector-output extracts, never the prototype count K."
        ),
        rich_help_panel="Model",
    ),
    ssl_method: str = typer.Option(
        "relational",
        "--ssl-method",
        help=(
            "CLS objective for global-to-global and local-to-global pairs: "
            "relational (default; weak teacher targets, cross/full pairing) or "
            "dino (prototype distillation). Not a complete training recipe. "
            "Select --patch-loss independently; both share the encoder and "
            "teacher temperature (ibot). On --resume, omit to inherit; "
            "switching methods is rejected."
        ),
        rich_help_panel="CLS objective",
    ),
    lambda_local: float = typer.Option(
        1.5, "--lambda-local", help="Weight for local-crop SSL loss term.",
        rich_help_panel='CLS objective',
    ),
    relational_teacher_views: str | None = typer.Option(
        None,
        "--relational-teacher-views",
        help=(
            "Teacher images used for relational target features: weak or "
            "ordinary. Effective default for a new run: weak. Omit to inherit "
            "the saved value on --resume."
        ),
        autocompletion=relational_teacher_view_choices,
        rich_help_panel="Relational targets",
    ),
    relational_center_source: str | None = typer.Option(
        None,
        "--relational-center-source",
        help=(
            "Teacher feature population that updates the running CLS center: "
            "weak or ordinary. Omit to inherit the saved value on --resume; a "
            "new run defaults to the teacher-view source, and ordinary teacher "
            "views require an ordinary center."
        ),
        autocompletion=relational_center_source_choices,
        rich_help_panel="Relational targets",
    ),
    relational_pairing: str | None = typer.Option(
        None,
        "--relational-pairing",
        help=(
            "Relational global pairs: cross (A-to-B and B-to-A; new-run "
            "default) or full (all four). On --resume, omit to inherit. "
            "Replaces the removed disable-cross-view-loss switch."
        ),
        autocompletion=relational_pairing_choices,
        rich_help_panel="Relational targets",
    ),
    relational_queue_size: int | None = typer.Option(
        None,
        "--relational-queue-size",
        help=(
            "Optional relational FIFO capacity, a count of image records "
            "(minimum 0). Omit for a new run to keep the batch-only loss; a "
            "positive integer keeps the current batch candidates and adds that "
            "many recent teacher observations. On --resume, omit to inherit the "
            "saved capacity (a checkpoint without queue state stays disabled), "
            "and pass the recorded value to confirm it; any other value is "
            "rejected. Relational-only: rejected with --ssl-method dino. "
            "Enabled runs hash the whole selected dataset before any probe, "
            "require one CSV row per in-root image identity, and need a "
            "queue-capable version for training resume."
        ),
        rich_help_panel="Relational targets",
    ),
    dino_prototypes: int = typer.Option(
        64,
        "--dino-prototypes",
        help=(
            f"Prototype dictionary size K for --ssl-method dino: any integer >= "
            f"{DINO_PROTOTYPES_MIN}, default 64. Independent of "
            "--ibot-prototypes (default 512) and never inferred from image, "
            "species or OTU counts; prototype indices are not OTUs. DINO-only: "
            "rejected under relational. Not applicable to other methods."
        ),
        rich_help_panel="DINO targets",
    ),
    dino_centering: str = typer.Option(
        "ema",
        "--dino-centering",
        help=(
            "DINO teacher-target mechanism: 'ema' (default; exponential moving "
            "average center) or 'sinkhorn-knopp' (three fixed iterations of "
            "balanced assignment over both teacher global crops, no EMA CLS "
            "center). These are alternatives, never two stacked operations. "
            "DINO-only and not switchable on resume."
        ),
        rich_help_panel="DINO targets",
    ),
    koleo_weight: float = typer.Option(
        0.0,
        "--koleo-weight",
        help=(
            "Shared relational/DINO KoLeo weight on normalized backbone CLS; "
            "finite and >= 0. Default 0 skips neighbor search; batches < 2 skip "
            "KoLeo. Experimental: also repels same-species/near-duplicate "
            "samples; repeats can dominate. On --resume, omit to inherit; "
            "changing the weight requires a new run."
        ),
        rich_help_panel="Shared regularization",
    ),
    patch_loss: str = typer.Option(
        "consistency",
        "--patch-loss",
        help=(
            "Patch objective: none; consistency (default; visible "
            "same-position cosine regression, no input masking); "
            "masked-feature (masked input, teacher feature targets chosen by "
            "--patch-target-preset, the four trailing blocks by default); or "
            "ibot (experimental prototype prediction). Select "
            "--ssl-method independently; both share the encoder and teacher "
            "temperature (ibot)."
        ),
        rich_help_panel="Patch objectives",
    ),
    masking_strategy: str = typer.Option(
        "random",
        "--masking-strategy",
        help=(
            "Masking geometry for masked-feature/ibot only. 'random' samples "
            "independent patch positions; 'blockwise' merges bounded rectangular "
            "regions; 'hybrid' takes half blockwise and half random positions. "
            "Not applicable to none/consistency; the exact geometry limits are "
            f"documented at {docs_url('pretrain')}."
        ),
        rich_help_panel="Patch objectives",
    ),
    patch_target_preset: str | None = typer.Option(
        None,
        "--patch-target-preset",
        help=(
            "Ordered teacher block sources for masked-feature/ibot: last, "
            "last4 (four trailing blocks) or distributed4 (four evenly spaced "
            "blocks). Omitted defaults to last4 for masked-feature and last "
            "for ibot. Not applicable to none/consistency."
        ),
        rich_help_panel="Patch objectives",
    ),
    mask_ratio: str = typer.Option(
        "auto",
        "--mask-ratio",
        help=(
            "'auto' or a float in (0, 1). Fraction of patch positions used by "
            "the selected patch objective. A new run resolves 'auto' to 0.30 "
            "(v0.6.x used a 0.50 default). Used as the visible same-position "
            "share for consistency and as the masked student-input fraction "
            "for masked-feature/ibot."
        ),
        rich_help_panel="Patch objectives",
    ),
    ibot_prototypes: int = typer.Option(
        512,
        "--ibot-prototypes",
        help=(
            "Prototype dictionary size for the experimental ibot mode: any "
            "integer >= 2, default 512. Larger dictionaries suit larger "
            "datasets (for example 4096 or 16384); powers of two are a "
            "convenient habit, not a requirement. Not applicable to other "
            "patch modes."
        ),
        rich_help_panel="Patch objectives",
    ),
    lambda_mask: float = typer.Option(
        1.0,
        "--lambda-mask",
        help=(
            "Weight for the patch-loss term. ibot's cross-entropy is on a "
            "different scale from the cosine patch losses, so lower it (for "
            "example 0.25-0.5) when using --patch-loss ibot."
        ),
        rich_help_panel="Patch objectives",
    ),
    coordinate_weight: float = typer.Option(
        0.0,
        "--coordinate-weight",
        help=(
            "Weight for the cross-view Coordinate consistency term. 0 (default) "
            "disables it. Finite and non-negative; fixed for the whole run. A "
            "positive weight enables the dense objectives, which add to (never "
            "replace) the selected --patch-loss mode."
        ),
        rich_help_panel="Patch objectives",
    ),
    dense_query_points: int = typer.Option(
        49,
        "--dense-query-points",
        help=(
            "Upper bound on correspondence query points per image and ordered "
            "view pair (1..49). A view with fewer eligible centres uses all of "
            "them and consumes no sampling draw."
        ),
        rich_help_panel="Patch objectives",
    ),
    ranking_weight: float = typer.Option(
        0.0,
        "--ranking-weight",
        help=(
            "Weight for the NeCo-style neighbour-ranking term. 0 (default) "
            "disables it and imports no optional package. A positive weight "
            "enables the ranking objective, which adds to (never replaces) the "
            "selected --patch-loss mode and needs the qualified 'ranking' extra."
        ),
        rich_help_panel="Patch objectives",
    ),
    ranking_reference_points: int = typer.Option(
        16,
        "--ranking-reference-points",
        help=(
            "Reference-list size per sample for the ranking objective (2..49). "
            "Part of the saved recipe identity, so changing it requires a new run."
        ),
        rich_help_panel="Patch objectives",
    ),
    max_epochs: int = typer.Option(
        50, "--max-epochs", help="Total SSL pretraining epochs.",
        rich_help_panel='Optimization',
    ),
    lr: float = typer.Option(
        5e-4,
        "--learning-rate",
        "--lr",
        help=(
            "Base student learning rate; --lr-schedule builds the per-update "
            "trajectory from it."
        ),
        rich_help_panel='Optimization',
    ),
    weight_decay: float = typer.Option(
        0.05, "--weight-decay", help="AdamW weight decay coefficient.",
        rich_help_panel='Optimization',
    ),
    no_norm_bias_weight_decay: bool = typer.Option(
        False,
        "--no-norm-bias-weight-decay",
        help=(
            "Skip weight decay for biases and normalization affine parameters. "
            "Omitted keeps the historical uniform --weight-decay on every "
            "trainable parameter. Applies to both SSL methods and keeps one "
            "joint gradient-norm clipping. Omit to inherit the saved policy on "
            "--resume; a different requested --weight-decay is not applied, and "
            "a changed policy is rejected."
        ),
        rich_help_panel='Optimization',
    ),
    warmup_epochs: float = typer.Option(
        3.0,
        "--warmup-epochs",
        help=(
            "Warmup length in epochs before the cosine decay; finite, "
            "non-negative and fractional, warmup-cosine only. Omitted resolves "
            "to 3 for warmup-cosine and 0 for constant; explicit 0 disables "
            "warmup. Converted as floor(warmup_epochs x updates per epoch), so a "
            "very small value may warm up for zero updates. An explicit nonzero "
            "value is rejected with --lr-schedule constant; a resumed run keeps "
            "its saved warmup."
        ),
        rich_help_panel='Optimization',
    ),
    lr_schedule: str = typer.Option(
        "warmup-cosine",
        "--lr-schedule",
        help=(
            "Learning-rate schedule: warmup-cosine (default) or constant. "
            "warmup-cosine keeps the historical 0.1x linear warmup and discrete "
            "cosine decay to 0.01x; constant holds --learning-rate. Only the "
            "student LR changes; momentum and teacher-temperature schedules are "
            "unchanged. A resumed run keeps its saved mode."
        ),
        rich_help_panel='Optimization',
    ),
    teacher_momentum: float = typer.Option(
        0.995, "--teacher-momentum", help="Initial EMA momentum.",
        rich_help_panel='Optimization',
    ),
    teacher_momentum_end: float = typer.Option(
        0.999, "--teacher-momentum-end", help="Final EMA momentum.",
        rich_help_panel='Optimization',
    ),
    student_temp: float = typer.Option(
        0.1, "--student-temp", help="Student temperature.",
        rich_help_panel='Optimization',
    ),
    teacher_temp_start: float | None = typer.Option(
        None,
        "--teacher-temp-start",
        help=(
            "Initial teacher temperature. Effective default for a new run: 0.08. "
            "Omit to inherit the saved value on --resume. Shared by the global "
            "and local relational losses and by ibot target sharpening."
        ),
        rich_help_panel='Optimization',
    ),
    teacher_temp_end: float | None = typer.Option(
        None,
        "--teacher-temp-end",
        help=(
            "Final teacher temperature. Effective default for a new run: 0.11. "
            "Omit to inherit the saved value on --resume."
        ),
        rich_help_panel='Optimization',
    ),
    teacher_temp_warmup_ratio: float = typer.Option(
        0.7,
        "--teacher-temp-warmup-ratio",
        help=(
            "Fraction of the planned steps spent ramping the teacher temperature "
            "from start to end, in the closed range [0, 1]. 0 disables the ramp "
            "and 1 leaves no plateau. Omit to inherit the saved value on --resume."
        ),
        rich_help_panel='Optimization',
    ),
    augmentation: str | None = typer.Option(
        None,
        "--augmentation",
        autocompletion=pretrain_augmentation_choices,
        help=(
            "Augmentation profile: global-barcode, color-robust, or legacy. "
            "Default for a new run: global-barcode. Omit to inherit the saved "
            "profile on --resume. color-robust may suppress diagnostic color, "
            "pattern, or metallic sheen; legacy reproduces 0.2.1 and keeps its "
            f"historical transforms. See {docs_url('training-augmentation')}."
        ),
        rich_help_panel='Augmentation',
    ),
    orientation_policy: str | None = typer.Option(
        None,
        "--orientation-policy",
        autocompletion=orientation_policy_choices,
        help=(
            "Orientation policy for every global and local view: invariant or "
            "sensitive. Default for a new run: sensitive. Omit to inherit the "
            f"saved policy on --resume. See {docs_url('training-augmentation')}."
        ),
        rich_help_panel='Augmentation',
    ),
    global_crop_size: str = typer.Option(
        "auto",
        "--global-crop-size",
        help=(
            "Global crop resolution. 'auto' resolves to the backbone's native "
            "input size on a new run, or the checkpoint's recorded size on "
            f"--resume. {SIZE_EXAMPLES}"
        ),
        rich_help_panel='Augmentation',
    ),
    local_crop_size: int | None = typer.Option(
        None,
        "--local-crop-size",
        help=(
            "Local crop resolution. Omit to use 96 for a new run or inherit "
            "the checkpoint value on --resume. Must be divisible by the "
            "backbone patch size (e.g. 98 or 112 for patch-14 models)."
        ),
        rich_help_panel='Augmentation',
    ),
    local_crops: int | None = typer.Option(
        None,
        "--local-crops",
        help=(
            "Number of local crops. Omit to use 6 for a new run or inherit "
            "the checkpoint value on --resume."
        ),
        rich_help_panel='Augmentation',
    ),
    save_every_epochs: int = typer.Option(
        10, "--save-every-epochs", help="Save checkpoint every N epochs.",
        rich_help_panel='Validation and checkpoints',
    ),
    keep_last_checkpoints: int = typer.Option(
        10, "--keep-last-checkpoints", help="Keep only last N checkpoints.",
        rich_help_panel='Validation and checkpoints',
    ),
    log_every_n_steps: int = typer.Option(
        5, "--log-every-n-steps", help="Log metrics every N iterations.",
        rich_help_panel="Evaluation and reporting",
    ),
    visualize_data: Path | None = typer.Option(
        None,
        "--visualize-data",
        help=(
            "CSV with an 'image' column and optional 'label' for periodic embedding metrics/UMAP. "
            "Without labels, only UMAP is generated. If omitted, --train-data is reused when available."
        ),
        rich_help_panel="Evaluation and reporting",
    ),
    extract_size: str = typer.Option(
        "auto",
        "--extract-size",
        help=(
            "Image size for periodic metrics/UMAP embedding extraction. "
            "'auto' uses the model's img_size. "
            f"{SIZE_EXAMPLES}"
        ),
        rich_help_panel="Evaluation and reporting",
    ),
    metrics_sample_size: int = typer.Option(
        10000,
        "--metrics-sample-size",
        help="Max samples for periodic metrics and UMAP (<=0 means no cap).",
        rich_help_panel="Evaluation and reporting",
    ),
    umap_n_neighbors: int = typer.Option(
        15, "--umap-n-neighbors", help="UMAP n_neighbors.",
        rich_help_panel="Evaluation and reporting",
    ),
    umap_min_dist: float = typer.Option(0.1, "--umap-min-dist", help="UMAP min_dist.",
        rich_help_panel="Evaluation and reporting",),
    umap_metric: str = typer.Option(
        "cosine",
        "--umap-metric",
        help=(
            "Distance metric for UMAP projection. Common choices: cosine, euclidean."
        ),
        rich_help_panel="Evaluation and reporting",
    ),
    visualize_class_number: int = typer.Option(
        20,
        "--visualize-class-number",
        help="Max classes to show in UMAP plot.",
        rich_help_panel="Evaluation and reporting",
    ),
    disable_embedding_metrics: bool = typer.Option(
        False,
        "--disable-embedding-metrics",
        help=(
            "Disable periodic embedding metrics + UMAP generation during pretraining "
            "to reduce runtime overhead."
        ),
        rich_help_panel="Evaluation and reporting",
    ),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size.",
        rich_help_panel="Runtime and reproducibility",),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers.",
        rich_help_panel="Runtime and reproducibility",),
    cpus: int = typer.Option(8, "--cpus", help="CPU threads for PyTorch/MKL.",
        rich_help_panel="Runtime and reproducibility",),
    device: str = typer.Option(
        "auto", "--device", help="Device: auto | cpu | cuda | mps.",
        rich_help_panel="Runtime and reproducibility",
    ),
    seed: int = typer.Option(42, "--seed", help="Random seed.",
        rich_help_panel="Runtime and reproducibility",),
    deterministic: bool = typer.Option(
        False,
        "--deterministic",
        help=(
            "Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay."
        ),
        rich_help_panel="Runtime and reproducibility",
    ),
    out_dir: Path = typer.Option(
        Path("runs/pretrain"), "--out-dir", help="Output directory.",
        rich_help_panel='Output and safety',
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help=(
            "Clear an existing non-empty output directory after preflight. "
            "Execution failures leave partial output in place; it cannot be "
            "combined with --resume."
        ),
        rich_help_panel='Output and safety',
    ),
    resume: str = typer.Option(
        "",
        "--resume",
        help=(
            "Checkpoint path for resuming interrupted pretraining. The same "
            "output directory and the recorded data/settings are required: a "
            "changed or missing snapshot is rejected instead of partially "
            "restored, and omitted settings inherit the saved values."
        ),
        rich_help_panel='Output and safety',
    ),
) -> None:
    if ctx.invoked_subcommand is not None:
        return

    from otuformer.utils.logging import TeeLogger
    from otuformer.utils.io import prepare_output_dir

    if resume and overwrite:
        raise typer.BadParameter("--resume and --overwrite cannot be used together.")
    if resume and not Path(resume).is_file():
        raise typer.BadParameter(f"Resume checkpoint not found: {resume}")
    _validate_augmentation(augmentation, stage="pretrain")
    _validate_orientation_policy(orientation_policy)
    _validate_patch_options(
        patch_loss, masking_strategy, ibot_prototypes, patch_target_preset
    )
    if register_tokens not in REGISTER_TOKEN_CHOICES:
        raise typer.BadParameter(
            "--register-tokens must be one of "
            f"{', '.join(REGISTER_TOKEN_CHOICES)}, got '{register_tokens}'"
        )
    # 'none' is the user-facing spelling of the internal ``None``: it keeps the
    # backbone's own architecture and is recorded as null in the saved args.
    requested_register_tokens = (
        None if register_tokens == "none" else int(register_tokens)
    )
    model_name_explicit = _source_is_commandline(
        ctx.get_parameter_source("model_name")
    )
    if lr_schedule not in ("warmup-cosine", "constant"):
        raise typer.BadParameter(
            "--lr-schedule must be 'warmup-cosine' or 'constant', got "
            f"'{lr_schedule}'"
        )
    requested_mask_ratio = _parse_mask_ratio(mask_ratio)
    explicit_sources = {
        name: _source_is_commandline(ctx.get_parameter_source(name))
        for name in (
            "lr_schedule",
            "warmup_epochs",
            "patch_loss",
            "masking_strategy",
            "mask_ratio",
            "ibot_prototypes",
            "lambda_mask",
            "relational_teacher_views",
            "relational_center_source",
            "relational_pairing",
            "teacher_temp_start",
            "teacher_temp_end",
            "teacher_temp_warmup_ratio",
            "out_dim",
            "ssl_method",
            "dino_prototypes",
            "dino_centering",
            "koleo_weight",
            "no_norm_bias_weight_decay",
            "relational_queue_size",
            "batch_size",
            "coordinate_weight",
            "dense_query_points",
            "ranking_weight",
            "ranking_reference_points",
            "init_source",
            "deterministic",
            "seed",
            "num_workers",
            "device",
            "cpus",
        )
    }
    requested_global_crop_size = _parse_size(
        global_crop_size, stage="--global-crop-size"
    )
    requested_extract_size = _parse_size(extract_size, stage="--extract-size")
    # Load the resume checkpoint once, before any output file exists, so a
    # broken or registered-beyond-this-option source is rejected without
    # creating or truncating logs. The object is handed to run_pretrain through
    # ``resume_state`` after the parameter JSON has been printed, because
    # json.dumps cannot serialise tensors.
    resume_state: dict | None = None
    if resume:
        from otuformer.utils.checkpoint import load_checkpoint

        try:
            resume_state = load_checkpoint(Path(resume))
        except Exception as exc:
            raise typer.BadParameter(
                f"Could not read resume checkpoint {resume}: {exc}"
            ) from exc
        try:
            import torch

            from otuformer.training.pretrain_loop import (
                resolve_pretrain_resume_options,
            )

            effective_reproducibility, _ = resolve_pretrain_resume_options(
                resume_state,
                requested={
                    "seed": int(seed),
                    "deterministic": bool(deterministic),
                    "batch_size": int(batch_size),
                    "num_workers": int(num_workers),
                    "device": str(device),
                    "cpu_threads": (
                        int(cpus) if int(cpus) > 0 else torch.get_num_threads()
                    ),
                },
                explicit=frozenset(
                    name for name, flag in explicit_sources.items() if flag
                ),
            )
        except (ValueError, RuntimeError, OSError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        seed = int(effective_reproducibility["seed"])
        deterministic = bool(effective_reproducibility["deterministic"])
        batch_size = int(effective_reproducibility["batch_size"])
        num_workers = int(effective_reproducibility["num_workers"])
        device = str(effective_reproducibility["device"])
        cpus = int(effective_reproducibility["cpu_threads"])
    # The queue request is model-free, so it is resolved from the already-loaded
    # payload before any probe: enabled data identity, the batch/steps locks and
    # the applicability of a DINO request are all settled here. Queue-off runs
    # prepare nothing and keep their original probe order.
    from otuformer.training.pretrain_recipe import (
        prepare_pretrain_relational_queue,
    )

    early_request = argparse.Namespace(
        train_data=str(train_data) if train_data is not None else "",
        input_images_dir=str(input_images_dir),
        resume=resume,
        init_checkpoint=init_checkpoint,
        init_source=init_source,
        init_source_explicit=explicit_sources["init_source"],
        ssl_method=ssl_method,
        ssl_method_explicit=explicit_sources["ssl_method"],
        relational_queue_size=relational_queue_size,
        relational_queue_size_explicit=explicit_sources["relational_queue_size"],
        batch_size=batch_size,
        batch_size_explicit=explicit_sources["batch_size"],
        device=device,
        max_epochs=max_epochs,
        # The enabled queue preflight validates the schedule endpoints,
        # including the requested optimizer coefficients, before output changes.
        lr=lr,
        weight_decay=weight_decay,
        warmup_epochs=warmup_epochs,
    )
    try:
        relational_queue_preparation = prepare_pretrain_relational_queue(
            early_request, resume_state
        )
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if resume:
        from otuformer.training.pretrain_recipe import preflight_pretrain_resume

        try:
            preflight_pretrain_resume(
                resume_state, model_name, requested_register_tokens, model_name_explicit
            )
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            raise typer.BadParameter(str(exc)) from exc
    ns = argparse.Namespace(
        reproducibility_explicit=[name for name, flag in explicit_sources.items() if flag],
        train_data=str(train_data) if train_data is not None else "",
        input_images_dir=str(input_images_dir),
        out_dir=str(out_dir),
        overwrite=overwrite,
        model_name=model_name,
        register_tokens=requested_register_tokens,
        model_name_explicit=model_name_explicit,
        out_dim=out_dim,
        out_dim_explicit=explicit_sources["out_dim"],
        ssl_method=ssl_method,
        ssl_method_explicit=explicit_sources["ssl_method"],
        dino_prototypes=dino_prototypes,
        dino_prototypes_explicit=explicit_sources["dino_prototypes"],
        dino_centering=dino_centering,
        dino_centering_explicit=explicit_sources["dino_centering"],
        koleo_weight=koleo_weight,
        koleo_weight_explicit=explicit_sources["koleo_weight"],
        no_norm_bias_weight_decay=no_norm_bias_weight_decay,
        no_norm_bias_weight_decay_explicit=explicit_sources[
            "no_norm_bias_weight_decay"
        ],
        max_epochs=max_epochs,
        lr=lr,
        weight_decay=weight_decay,
        warmup_epochs=warmup_epochs,
        warmup_epochs_explicit=explicit_sources["warmup_epochs"],
        lr_schedule=lr_schedule,
        lr_schedule_explicit=explicit_sources["lr_schedule"],
        augmentation=augmentation,
        orientation_policy=orientation_policy,
        global_crop_size=requested_global_crop_size,
        local_crop_size=local_crop_size,
        local_crops=local_crops,
        mask_ratio=requested_mask_ratio,
        lambda_local=lambda_local,
        lambda_mask=lambda_mask,
        coordinate_weight=coordinate_weight,
        coordinate_weight_explicit=explicit_sources["coordinate_weight"],
        dense_query_points=dense_query_points,
        dense_query_points_explicit=explicit_sources["dense_query_points"],
        ranking_weight=ranking_weight,
        ranking_weight_explicit=explicit_sources["ranking_weight"],
        ranking_reference_points=ranking_reference_points,
        ranking_reference_points_explicit=explicit_sources[
            "ranking_reference_points"
        ],
        patch_loss=patch_loss,
        patch_loss_explicit=explicit_sources["patch_loss"],
        patch_target_preset=patch_target_preset,
        masking_strategy=masking_strategy,
        masking_strategy_explicit=explicit_sources["masking_strategy"],
        mask_ratio_explicit=explicit_sources["mask_ratio"],
        ibot_prototypes=ibot_prototypes,
        ibot_prototypes_explicit=explicit_sources["ibot_prototypes"],
        lambda_mask_explicit=explicit_sources["lambda_mask"],
        teacher_momentum=teacher_momentum,
        teacher_momentum_end=teacher_momentum_end,
        student_temp=student_temp,
        teacher_temp_start=teacher_temp_start,
        teacher_temp_end=teacher_temp_end,
        teacher_temp_warmup_ratio=teacher_temp_warmup_ratio,
        teacher_temp_start_explicit=explicit_sources["teacher_temp_start"],
        teacher_temp_end_explicit=explicit_sources["teacher_temp_end"],
        teacher_temp_warmup_ratio_explicit=explicit_sources[
            "teacher_temp_warmup_ratio"
        ],
        relational_teacher_views=relational_teacher_views,
        relational_center_source=relational_center_source,
        relational_pairing=relational_pairing,
        relational_teacher_views_explicit=explicit_sources[
            "relational_teacher_views"
        ],
        relational_center_source_explicit=explicit_sources[
            "relational_center_source"
        ],
        relational_pairing_explicit=explicit_sources["relational_pairing"],
        resume=resume,
        log_every_n_steps=log_every_n_steps,
        save_every_epochs=save_every_epochs,
        keep_last_checkpoints=keep_last_checkpoints,
        visualize_data=str(visualize_data) if visualize_data is not None else "",
        extract_size=requested_extract_size,
        metrics_sample_size=metrics_sample_size,
        umap_n_neighbors=umap_n_neighbors,
        umap_min_dist=umap_min_dist,
        umap_metric=umap_metric,
        visualize_class_number=visualize_class_number,
        compute_embedding_metrics=not disable_embedding_metrics,
        relational_queue_size=relational_queue_size,
        relational_queue_size_explicit=explicit_sources["relational_queue_size"],
        batch_size=batch_size,
        batch_size_explicit=explicit_sources["batch_size"],
        num_workers=num_workers,
        cpus=cpus,
        device=device,
        seed=seed,
        deterministic=deterministic,
    )
    from otuformer.training.pretrain_recipe import resolve_pretrain_ssl_config

    # Resolve through the loop module: it owns the run and is where a caller
    # patches these three, so a direct alias would bypass the patch.
    from otuformer.training import pretrain_loop as pretrain_loop_module

    # The initialization source is loaded and hashed before anything can clear
    # the output directory, and its architecture/size/register layout is what
    # the omitted requests inherit. A malformed source therefore fails before
    # --overwrite can destroy the source file or the previous results.
    prepared_initialization = None
    if str(init_checkpoint or ""):
        from otuformer.training.pretrain_init import prepare_pretrain_initialization

        try:
            prepared_initialization = prepare_pretrain_initialization(
                Path(str(init_checkpoint)),
                source_key=str(init_source or "teacher"),
                default_model_name=str(model_name or ""),
            )
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        ns.pretrain_initialization_prepared = prepared_initialization

    try:
        # One resolution feeds the preflight, the run and the saved recipe.
        # The LR mode is settled first: an inactive or contradictory control
        # must fail before --overwrite can clear anything.
        from otuformer.training.pretrain_recipe import (
            preflight_pretrain_lr_controls,
        )

        preflight_pretrain_lr_controls(
            ns,
            (resume_state or {}).get("schedule")
            if resume_state is not None
            else None,
        )
        settings = pretrain_loop_module.resolve_pretrain_settings(
            ns, resume_state, initialization=prepared_initialization
        )
        pretrain_loop_module.preflight_pretrain_run(
            ns, settings, initialization=prepared_initialization
        )
        recipe = pretrain_loop_module._resolve_pretrain_recipe(
            ns,
            resume_state,
            settings=settings,
            relational_queue_preparation=relational_queue_preparation,
        )
        # The SSL recipe is resolved before --overwrite can clear anything.
        ssl_config_effective = resolve_pretrain_ssl_config(
            ns,
            resume_state,
            relational_queue_preparation=relational_queue_preparation,
        )
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    # Dense resolution and every fail-fast check that can be decided without the
    # loader run here, before --overwrite may clear anything: a negative weight,
    # an out-of-range cap or an unqualified sorter must not destroy old results.
    dense_settings = None
    dense_dependency = None
    # One training selection feeds loader-step preflight, overwrite protection
    # and dataset construction; a queue-enabled run already carries its own.
    resolved_training_images = None
    try:
        from otuformer.training import dense_recipe as dense_recipe_module
        from otuformer.training.runtime import _resolve_device

        dense_settings = dense_recipe_module.resolve_dense_settings(
            ns, resume_state
        )
        if dense_settings.ranking_enabled:
            from otuformer.training.neighbor_ranking import (
                probe_ranking_dependency,
            )

            dense_dependency = probe_ranking_dependency(
                _resolve_device(str(device or "auto"))
            )
        queue_active = (
            relational_queue_preparation is not None
            and relational_queue_preparation.active
        )
        if not queue_active and (
            resume_state is not None or dense_settings.enabled
        ):
            from otuformer.training.dataset import resolve_training_images

            resolved_training_images = resolve_training_images(
                ns.train_data, input_images_dir
            )
        if resume_state is not None:
            resolved_batch = int(
                relational_queue_preparation.effective_batch_size
                if relational_queue_preparation is not None
                and relational_queue_preparation.active
                else ns.batch_size
            )
            # The loader length is deterministic here: the training loader is
            # ``drop_last=True`` over one row per selected image. Resolving it
            # now means a saved steps_per_epoch mismatch fails *before*
            # --overwrite, not after the output directory was prepared.
            dense_recipe_module.validate_dense_resume(
                (resume_state.get("config") or {}).get(
                    dense_recipe_module.CONFIG_KEY
                ),
                resume_state.get(dense_recipe_module.STATE_KEY),
                iteration=int(resume_state.get("iteration", -1)),
                batch_size=resolved_batch,
                steps_per_epoch=_pretrain_loader_steps(
                    ns,
                    resume_state,
                    relational_queue_preparation,
                    batch_size=resolved_batch,
                    image_paths=(
                        None
                        if resolved_training_images is None
                        else resolved_training_images.paths
                    ),
                ),
                dependency=dense_dependency,
            )
        elif dense_settings is not None and dense_settings.enabled:
            # A new enabled run needs at least one full batch too: the startup
            # probe takes one batch, so zero steps would fail after the output
            # directory and log files already exist.
            _pretrain_loader_steps(
                ns,
                resume_state,
                relational_queue_preparation,
                batch_size=int(
                    relational_queue_preparation.effective_batch_size
                    if relational_queue_preparation is not None
                    and relational_queue_preparation.active
                    else ns.batch_size
                ),
                image_paths=(
                    None
                    if resolved_training_images is None
                    else resolved_training_images.paths
                ),
            )
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    ns.pretrain_dense_settings = dense_settings
    ns.pretrain_dense_dependency = dense_dependency
    evaluation_images = None
    try:
        from otuformer.utils.reproducibility import preflight_deterministic_runtime

        preflight_deterministic_runtime(bool(deterministic), device=device)
    except (ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    try:
        from otuformer.training.dataset import resolve_training_images

        protected = [input_images_dir, train_data, resume]
        if prepared_initialization is not None:
            # A source inside the output directory is input, not output: clearing
            # it before the transfer would lose the weights it was selected for.
            protected.append(prepared_initialization.path)
        elif str(init_checkpoint or ""):
            protected.append(str(init_checkpoint))
        if (
            overwrite
            and out_dir.exists()
            and relational_queue_preparation.active
            and relational_queue_preparation.data is not None
        ):
            # The enabled run protects exactly the selection it identity-checked,
            # never a second, possibly different resolution.
            protected.extend(relational_queue_preparation.data.image_paths)
        elif overwrite and out_dir.exists() and (train_data is None or train_data.exists()):
            if resolved_training_images is None:
                resolved_training_images = resolve_training_images(
                    train_data, input_images_dir
                )
            protected.extend(resolved_training_images.paths)
        if (
            overwrite and out_dir.exists() and not disable_embedding_metrics
            and visualize_data is not None
        ):
            protected.append(visualize_data)
            if (
                str(visualize_data) == str(train_data)
                and (
                    resolved_training_images is not None
                    or (
                        relational_queue_preparation.active
                        and relational_queue_preparation.data is not None
                    )
                )
            ):
                # Same source: the selection already resolved for it is already
                # protected (queue or ordinary), so nothing is resolved again.
                if resolved_training_images is not None:
                    protected.extend(resolved_training_images.paths)
            else:
                try:
                    selection = resolve_training_images(visualize_data, input_images_dir)
                except (ValueError, OSError) as exc:
                    # Report invalid optional inputs at startup, without retrying
                    # the selection after overwrite. The CSV itself stays protected.
                    evaluation_images = exc
                else:
                    evaluation_images = selection
                    protected.extend(selection.paths)
        if resume_state is not None:
            from otuformer.training.reporting import preflight_pretrain_reports
            preflight_pretrain_reports(
                out_dir, resume_state,
                dense_enabled=bool(dense_settings and dense_settings.enabled),
            )
        prepare_output_dir(
            out_dir, overwrite=overwrite, allow_existing=bool(resume),
            protected_paths=protected,
        )
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    ns.pretrain_resolved_images = resolved_training_images
    ns.pretrain_evaluation_images = evaluation_images
    tee = TeeLogger(
        out_dir / "logs" / "pretrain.log",
        append=bool(resume),
    )
    original_stderr = sys.stderr
    sys.stdout = tee
    sys.stderr = tee
    try:
        params = {
            key: value
            for key, value in vars(ns).items()
            if key not in _CLI_HANDOFF_ARGS
        }
        # ``Parameters:`` records the request, so an auto/none default reads as
        # the word the user used instead of the internal ``None`` placeholder.
        displayed = {
            **params,
            "global_crop_size": requested_display(
                global_crop_size, requested_global_crop_size
            ),
            "extract_size": requested_display(extract_size, requested_extract_size),
            "register_tokens": requested_display(
                register_tokens, requested_register_tokens
            ),
        }
        cli_command = format_user_command(
            ctx,
            # The CLI option, not its inverted core argument, is what reruns.
            {**displayed, "disable_embedding_metrics": disable_embedding_metrics},
            "pretrain",
        )
        print(f"Command: {cli_command}")
        print("Parameters:")
        print(json.dumps(displayed, ensure_ascii=False, indent=2, sort_keys=True))
        print("-" * 80)

        if resume_state is not None:
            # The entry only accepts the payload for the path it was loaded from,
            # so the path travels with it; otherwise it reloads and validates
            # against a possibly different file.
            ns.resume_state = resume_state
            ns.resume_state_path = str(resume)
        ns.pretrain_settings = settings
        # In-memory handoffs, added after ``Parameters:`` so they are never saved.
        ns.relational_queue_preparation = relational_queue_preparation
        ns.ssl_config_effective = ssl_config_effective
        pretrain_loop_module.run_pretrain(ns, pretrain_recipe=recipe)
    except Exception:
        traceback.print_exc(file=tee)
        raise
    finally:
        sys.stdout = tee.terminal
        sys.stderr = original_stderr
        tee.close()
