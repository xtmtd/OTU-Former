"""finetune command - supervised metric-learning fine-tuning."""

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
    finetune_augmentation_choices,
    format_user_command,
    orientation_policy_choices,
    requested_display,
)
from otuformer.cli.constraints import validate_pseudo_options


def prepare_pseudo_round(*args, **kwargs):
    """Resolve the pseudo round lazily so the CLI stays importable without torch.

    The training dependency is imported at call time (schema export must not pull
    torch in), while the name stays on this module so a caller can patch it here,
    where the call happens.
    """
    from otuformer.training.finetune_support import prepare_pseudo_round as impl

    return impl(*args, **kwargs)
from otuformer.constants import ARCFACE_FAMILY_LOSSES, MAX_SUBCENTERS, MIN_SUBCENTERS

# Every finetune CLI parameter is classified so that pseudo-mode inheritance and
# cross-run identity cannot silently drift as options are added. A test fails
# when a parameter has no classification here.
PARAM_CLASSIFICATION: dict[str, str] = {
    # experiment: part of the resolved cross-run identity
    "model_name": "experiment",
    "metric_embed_dim": "experiment",
    "finetune_epochs": "experiment",
    "finetune_lr": "experiment",
    "metric_head_lr": "experiment",
    "weight_decay": "experiment",
    "freeze_ratio": "experiment",
    "trainable_blocks": "experiment",
    "loss": "experiment",
    "subcenters": "experiment",
    "compact_weight": "experiment",
    "supcon_temperature": "experiment",
    "augmentation": "experiment",
    "orientation_policy": "experiment",
    "batch_size": "experiment",
    "seed": "experiment",
    "long_tail": "experiment",
    "feature_layer_preset": "experiment",
    "feature_aggregation": "experiment",
    "feature_patch_pool": "experiment",
    # operational: no cross-run identity key
    "out_dir": "operational",
    "device": "operational",
    "deterministic": "operational",
    "cpus": "operational",
    "num_workers": "operational",
    "trace_batch_ids": "operational",
    "log_every_n_steps": "operational",
    "save_every_epochs": "operational",
    "keep_last_checkpoints": "operational",
    "visualize_data": "operational",
    "extract_size": "operational",
    "metrics_sample_size": "operational",
    "umap_n_neighbors": "operational",
    "umap_min_dist": "operational",
    "umap_metric": "operational",
    "visualize_class_number": "operational",
    "disable_embedding_metrics": "operational",
    "overwrite": "operational",
    # control: validated and recorded by its own flow
    "lr_schedule": "control",
    "warmup_epochs": "control",
    "train_data": "control",
    "input_images_dir": "control",
    "checkpoint": "control",
    "resume": "control",
    "pseudo_label_from": "control",
    "pseudo_similarity_floor": "control",
    "pseudo_min_gap": "control",
    "pseudo_neighbors": "control",
    "pseudo_cap_multiplier": "control",
    "pseudo_absolute_cap": "control",
}

EXPERIMENT_IDENTITY_KEYS: dict[str, tuple[str, ...]] = {
    "model_name": ("model_name",),
    "metric_embed_dim": ("metric_embed_dim", "embedding_head"),
    "finetune_epochs": ("finetune_epochs",),
    "finetune_lr": ("finetune_lr",),
    "metric_head_lr": ("effective_metric_head_lr",),
    "weight_decay": ("weight_decay",),
    "freeze_ratio": ("freeze_ratio",),
    "trainable_blocks": ("trainable_blocks",),
    "loss": ("loss",),
    "subcenters": ("subcenters",),
    "compact_weight": ("compact_weight",),
    "supcon_temperature": ("supcon_temperature",),
    "augmentation": ("augmentation_profile", "augmentation_config"),
    "orientation_policy": ("orientation_policy",),
    "batch_size": ("batch_size",),
    "seed": ("seed",),
    "long_tail": ("long_tail",),
    "feature_layer_preset": ("feature_layer_preset",),
    "feature_aggregation": ("feature_aggregation",),
    "feature_patch_pool": ("feature_patch_pool",),
}

# Derived identity keys without a direct CLI parameter; the fixed values are
# recorded so cross-run comparison never depends on an unrecorded constant.
DERIVED_IDENTITY_KEYS: tuple[str, ...] = (
    "image_size",
    "class_labels",
    "optimizer_name",
    "optimizer_groups",
    "arcface_scale",
    "arcface_margin",
    "compact_cap",
    # The patch set of the initialized backbone. Two runs can agree on every
    # other identity value and still train on different tokens (zero versus four
    # registers, or a CLS-free backbone), which would make finetune#1's pseudo
    # labels meaningless for finetune#2. For every supported model the prefix
    # count follows from ``(model_name, register_tokens)``, so this one key pins
    # the patch set without a second field. A pre-v0.10.0 source records no such
    # key and is therefore not compared.
    "register_tokens",
)

FIXED_IDENTITY_VALUES: dict[str, object] = {
    "optimizer_name": "adamw",
    "arcface_scale": 64.0,
    "arcface_margin": 0.5,
    "compact_cap": 0.5,
}

PSEUDO_RULE_OPTIONS: tuple[str, ...] = (
    "pseudo_similarity_floor",
    "pseudo_min_gap",
    "pseudo_neighbors",
    "pseudo_cap_multiplier",
    "pseudo_absolute_cap",
)


def _pseudo_round_summary_lines(data: dict) -> list[str]:
    """Concise per-class expert/pseudo counts for the run log.

    The full per-candidate diagnostics stay in ``pseudo_labels.csv`` and
    ``pseudo_summary.json``; dumping them into the log buries the training
    output, so the log only reports the per-class totals.
    """
    rows = data.get("rows") or []
    order: list[str] = []
    seeds: dict[str, int] = {}
    added: dict[str, int] = {}
    for row in rows:
        label = str(row.get("label"))
        if label not in order:
            order.append(label)
        if row.get("source") == "expert":
            seeds[label] = seeds.get(label, 0) + 1
        elif row.get("source") == "known-pseudo":
            added[label] = added.get(label, 0) + 1
    summary = data.get("summary") or {}
    total_seeds = sum(seeds.values())
    total_added = sum(added.values())
    lines = [
        "[Info] Pseudo round: "
        f"{summary.get('accepted_count', total_added)} accepted from "
        f"{summary.get('candidate_count', 0)} candidates "
        f"({float(summary.get('acceptance_rate', 0.0)) * 100:.1f}%)"
    ]
    lines.append(f"[Info]   {'class':<34}{'expert':>7}{'+pseudo':>9}{'total':>8}")
    for label in order:
        expert_count = seeds.get(label, 0)
        added_count = added.get(label, 0)
        lines.append(
            f"[Info]   {label:<34}{expert_count:>7}{added_count:>9}"
            f"{expert_count + added_count:>8}"
        )
    lines.append(
        f"[Info]   {'TOTAL':<34}{total_seeds:>7}{total_added:>9}"
        f"{total_seeds + total_added:>8}"
    )
    reasons = summary.get("rejection_reason_counts") or {}
    if reasons:
        lines.append(
            "[Info]   rejections: "
            + ", ".join(f"{key}={value}" for key, value in sorted(reasons.items()))
        )
    lines.append(
        "[Info]   full per-candidate diagnostics: pseudo_labels.csv; "
        "summary: pseudo_summary.json"
    )
    return lines


def _validate_pseudo_options(
    *,
    long_tail: str,
    loss: str,
    pseudo_label_from: str,
    resume: str,
    similarity_floor: float,
    min_gap: float,
    neighbors: int,
    cap_multiplier: int,
    absolute_cap: int,
    explicit_options: frozenset[str],
) -> None:
    """Reject invalid pseudo/long-tail settings before any output exists."""
    try:
        validate_pseudo_options(
            long_tail=long_tail,
            loss=loss,
            pseudo_label_from=pseudo_label_from,
            similarity_floor=similarity_floor,
            min_gap=min_gap,
            neighbors=neighbors,
            cap_multiplier=cap_multiplier,
            absolute_cap=absolute_cap,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None
    supplied = set(explicit_options) & set(PSEUDO_RULE_OPTIONS)
    if supplied and not pseudo_label_from and not resume:
        raise typer.BadParameter(
            "Pseudo rule options require --pseudo-label-from or a finetune#2 "
            f"--resume: {', '.join(sorted(supplied))}."
        )
    if supplied and resume:
        raise typer.BadParameter(
            "Resume takes the pseudo rule constants from its checkpoint; do "
            f"not resupply: {', '.join(sorted(supplied))}."
        )


app = typer.Typer(
    help=(
        "Supervised metric-learning fine-tuning.\n\n"
        "Fine-tunes a pretrained backbone with a selectable supervised objective to\n"
        "produce discriminative embeddings for OTU clustering. --loss chooses arcface\n"
        "(default), supcon, subcenter-arcface, or subcenter-arcface-compact. Requires a\n"
        "pretrain checkpoint and labeled data.\n\n"
        "Quick examples:\n\n"
        "  # ordinary fine-tune\n"
        "  otuformer finetune --checkpoint runs/pretrain/SSL_latest.pth \\\n"
        "      --train-data labels.csv --input-images-dir DATA_ROOT/dorsal \\\n"
        "      --out-dir RUN_ROOT/finetune1 --max-epochs 50\n"
        "\n"
        "  # two-round sparse-label feedback: round 1 is the pseudo source, round 2\n"
        "  # adds one automatic known-class pseudo-label round and still starts from\n"
        "  # the same original SSL checkpoint. Candidates are the images under\n"
        "  # --input-images-dir that are not in labels.csv.\n"
        "  otuformer finetune --checkpoint runs/pretrain/SSL_latest.pth \\\n"
        "      --train-data labels.csv --input-images-dir DATA_ROOT/dorsal \\\n"
        "      --out-dir RUN_ROOT/finetune1 --max-epochs 50\n"
        "  otuformer finetune --train-data labels.csv --input-images-dir DATA_ROOT/dorsal \\\n"
        "      --pseudo-label-from RUN_ROOT/finetune1/finetune_latest.pth \\\n"
        "      --out-dir RUN_ROOT/finetune2 --max-epochs 50\n"
        "\nDocs:\n"
        f"  {docs_url('finetune')}\n"
        f"  {docs_url('training-augmentation')}\n"
    )
)


@app.callback(invoke_without_command=True)
def finetune(
    ctx: typer.Context,
    train_data: Path = typer.Option(
        ..., "--train-data", help="CSV with 'image' and 'label' columns.",
        rich_help_panel='Input and identity',
    ),
    input_images_dir: Path = typer.Option(
        ..., "--input-images-dir", help="Root image directory.",
        rich_help_panel='Input and identity',
    ),
    checkpoint: str = typer.Option(
        "",
        "--checkpoint",
        help=(
            "Initialization when not using --resume: SSL installs a fresh "
            "embedding head; a matching fine-tune head keeps its projector. "
            "See --pseudo-label-from for round 2 initialization."
        ),
        rich_help_panel='Feature source',
    ),
    feature_layer_preset: str | None = typer.Option(
        None, "--feature-layer-preset",
        help="Global CLS source preset: last, last4, or distributed4. Default is none (omitted); omitted resolves to the default final-CLS path (last + per-layer, no patch). Explicitly passing last selects the same default path.",
        rich_help_panel='Feature source',
    ),
    feature_aggregation: str | None = typer.Option(
        None, "--feature-aggregation",
        help="CLS aggregation: per-layer (last only), mean, concat, or weighted-sum (multi-source presets; must be explicit).",
        rich_help_panel='Feature source',
    ),
    feature_patch_pool: bool = typer.Option(
        False, "--feature-patch-pool",
        help="Append the coverage-weighted final-block patch mean to the CLS vector (selects global CLS readout mode).",
        rich_help_panel='Feature source',
    ),
    model_name: str = typer.Option(
        "vit_tiny_patch16_224",
        "--model-name",
        help="timm backbone name for metric-learning encoder.",
        rich_help_panel="Model",
    ),
    metric_embed_dim: int | None = typer.Option(
        None,
        "--metric-embed-dim",
        help=(
            "Fine-tune embedding dimension (the metric-embedding head output, not "
            "the raw "
            "CLS dimension). Default: the checkpoint's recorded metric "
            "dimension, else the pretrained projector dimension."
        ),
        rich_help_panel="Model",
    ),
    loss: str = typer.Option(
        "arcface",
        "--loss",
        help=(
            "Metric loss: arcface adds an angular margin over class prototypes "
            "and is the default for well-separated classes; supcon is supervised "
            "contrastive learning over positive/negative pairs, useful when "
            "classes overlap; subcenter-arcface keeps several centers per class "
            "for high intra-class variance; subcenter-arcface-compact uses a "
            "compact center set to cut memory when classes are numerous. Unknown "
            "names fail before output setup. On --resume, omit to inherit; "
            "explicit conflicts fail."
        ),
        rich_help_panel="Metric objective",
    ),
    subcenters: int = typer.Option(
        2,
        "--subcenters",
        help=(
            "Centers per class (K) for --loss subcenter-arcface or "
            f"subcenter-arcface-compact: an integer from {MIN_SUBCENTERS} to "
            f"{MAX_SUBCENTERS}. arcface and supcon reject this flag."
        ),
        rich_help_panel="Metric objective",
    ),
    compact_weight: float = typer.Option(
        0.1,
        "--compact-weight",
        help=(
            "Same-class center-distance hinge weight for --loss "
            "subcenter-arcface-compact (cap is fixed at 0.5). Rejected for other "
            "loss modes."
        ),
        rich_help_panel="Metric objective",
    ),
    supcon_temperature: float = typer.Option(
        0.07,
        "--supcon-temperature",
        help=(
            "Temperature for --loss supcon; must be > 0. Rejected for other loss "
            "modes."
        ),
        rich_help_panel="Metric objective",
    ),
    long_tail: str = typer.Option(
        "none",
        "--long-tail",
        help=(
            "Long-tail strategy: none (default) or cb-drw (Class-Balanced Deferred "
            "Reweighting over the ArcFace-family cross-entropy term). Rejected for "
            "--loss supcon, and must match between pseudo rounds."
        ),
        rich_help_panel="Metric objective",
    ),
    pseudo_label_from: str = typer.Option(
        "",
        "--pseudo-label-from",
        help=(
            "Completed finetune#1 ArcFace-family checkpoint used to generate one "
            "automatic known-class pseudo-label round. Finetune#2 still initializes "
            "from the same original SSL checkpoint; in that mode --checkpoint only "
            "locates that SSL file if it moved. Omitted experiment options inherit "
            "finetune#1 resolved values instead of the new-run defaults; explicit "
            f"conflicts fail. See {docs_url('finetune')}."
        ),
        rich_help_panel="Pseudo-label round",
    ),
    pseudo_similarity_floor: float = typer.Option(
        0.75,
        "--pseudo-similarity-floor",
        help=(
            "Uncalibrated winning top-three-mean raw-CLS cosine class score floor "
            "in [-1, 1]. This is not a probability. Higher rejects more; lower "
            "accepts more. [default: 0.75]"
        ),
        rich_help_panel="Pseudo-label round",
    ),
    pseudo_min_gap: float = typer.Option(
        0.10,
        "--pseudo-min-gap",
        help=(
            "Minimum winning-score minus runner-up-score gap in [0, 2]. Higher "
            "rejects more ambiguous candidates; lower accepts more. [default: 0.10]"
        ),
        rich_help_panel="Pseudo-label round",
    ),
    pseudo_neighbors: int = typer.Option(
        15,
        "--pseudo-neighbors",
        help=(
            "Neighbor count k for the asymmetric own-class-excluded mutual-kNN "
            "check. Smaller is usually more local and stricter; larger is usually "
            "broader and more permissive (data-dependent). [default: 15]"
        ),
        rich_help_panel="Pseudo-label round",
    ),
    pseudo_cap_multiplier: int = typer.Option(
        3,
        "--pseudo-cap-multiplier",
        help=(
            "Per-class pseudo-label safety cap multiplier: a class accepts at "
            "most min(multiplier * expert_seed_count, absolute_cap) rows after the "
            "floor/gap/mutual-kNN rules. Must be >= 1. [default: 3]"
        ),
        rich_help_panel="Pseudo-label round",
    ),
    pseudo_absolute_cap: int = typer.Option(
        50,
        "--pseudo-absolute-cap",
        help=(
            "Absolute per-class pseudo-label cap, applied after the multiplier. "
            "Must be >= 1. [default: 50]"
        ),
        rich_help_panel="Pseudo-label round",
    ),
    trace_batch_ids: bool = typer.Option(
        False,
        "--trace-batch-ids",
        help=(
            "Opt in to logs/batch_ids.finetune.jsonl, recording the ordered "
            "image IDs of every training batch. Can be large; morphology is "
            "never read."
        ),
        rich_help_panel="Pseudo-label round",
    ),
    finetune_epochs: int = typer.Option(
        20, "--max-epochs", "--finetune-epochs", help="Total fine-tuning epochs.",
        rich_help_panel="Optimization",
    ),
    finetune_lr: float = typer.Option(
        1e-4,
        "--backbone-learning-rate",
        "--finetune-lr",
        help="Learning rate for the fine-tuned backbone.",
        rich_help_panel="Optimization",
    ),
    metric_head_lr: float | None = typer.Option(
        None,
        "--head-learning-rate",
        "--metric-head-lr",
        help=(
            "Learning rate for the embedding head and, for prototype losses, the "
            "classifier; defaults to --backbone-learning-rate."
        ),
        rich_help_panel="Optimization",
    ),
    lr_schedule: str = typer.Option(
        "constant",
        "--lr-schedule",
        help=(
            "Learning-rate schedule: constant (default) or warmup-cosine. "
            "constant holds each group's resolved LR; warmup-cosine warms up "
            "linearly from 0.1x then decays on the discrete cosine kernel to "
            "0.01x over the planned updates. One multiplier applies to every "
            "group, so group ratios are preserved. A resumed run keeps its "
            "saved mode."
        ),
        rich_help_panel="Optimization",
    ),
    warmup_epochs: float = typer.Option(
        0.0,
        "--warmup-epochs",
        help=(
            "Warmup length in epochs for --lr-schedule warmup-cosine; finite, "
            "non-negative and fractional. Omitted resolves to 3 with "
            "warmup-cosine and 0 with constant; explicit 0 disables warmup. An "
            "explicit nonzero value is rejected with constant; a resumed run "
            "keeps its saved warmup."
        ),
        rich_help_panel="Optimization",
    ),
    weight_decay: float = typer.Option(
        1e-4,
        "--weight-decay",
        help="AdamW weight decay for fine-tuning; pass 0.05 for the legacy script's setting.",
        rich_help_panel="Optimization",
    ),
    freeze_ratio: float = typer.Option(
        0.7,
        "--freeze-ratio",
        help=(
            "Deprecated: fraction of backbone blocks to freeze (0.0=none, "
            "1.0=all). Prefer --trainable-blocks; passing both is an error. "
            "Must match the saved value on --resume."
        ),
        rich_help_panel="Optimization",
    ),
    trainable_blocks: int | None = typer.Option(
        4,
        "--trainable-blocks",
        help=(
            "Train the last N transformer blocks (0=none). Exact alternative to "
            "--freeze-ratio. Must match the saved value on --resume."
        ),
        rich_help_panel="Optimization",
    ),
    augmentation: str | None = typer.Option(
        None,
        "--augmentation",
        autocompletion=finetune_augmentation_choices,
        help=(
            "Augmentation profile: none or conservative. Default for a new "
            "run: none. `conservative` is experimental and not proven superior "
            "to `none`. Omit to inherit the saved profile on --resume. See "
            f"{docs_url('training-augmentation')}."
        ),
        rich_help_panel='Augmentation',
    ),
    orientation_policy: str | None = typer.Option(
        None,
        "--orientation-policy",
        autocompletion=orientation_policy_choices,
        help=(
            "Orientation policy: invariant or sensitive. Default for a new "
            "run: sensitive. Affects conservative; a no-op for none. Omit on "
            "initialization to inherit the checkpoint policy. See "
            f"{docs_url('training-augmentation')}."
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
            "CSV with an 'image' column and optional 'label' for periodic metrics + UMAP. "
            "Without labels, only UMAP is generated. If omitted, --train-data is reused."
        ),
        rich_help_panel="Evaluation and reporting",
    ),
    # Visualisation / embedding metrics (mirror pretrain)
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
        help="Distance metric for UMAP projection. Common choices: cosine, euclidean.",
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
            "Disable periodic embedding metrics + UMAP generation during fine-tuning "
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
        Path("runs/finetune"), "--out-dir", help="Output directory.",
        rich_help_panel='Output and safety',
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Clear an existing non-empty output directory.",
        rich_help_panel='Output and safety',
    ),
    resume: str = typer.Option(
        "",
        "--resume",
        help=(
            "Fine-tune checkpoint path to resume from (restores model/optimizer "
            "state; saved optimizer settings override the LR and weight-decay "
            "options)."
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
    explicit_blocks = (
        getattr(ctx.get_parameter_source("trainable_blocks"), "name", None)
        == "COMMANDLINE"
    )
    explicit_ratio = (
        getattr(ctx.get_parameter_source("freeze_ratio"), "name", None)
        == "COMMANDLINE"
    )
    if explicit_blocks and explicit_ratio:
        raise typer.BadParameter(
            "--trainable-blocks and --freeze-ratio cannot be used together; "
            "--freeze-ratio is deprecated, prefer --trainable-blocks."
        )
    if trainable_blocks is not None and trainable_blocks < 0:
        raise typer.BadParameter("--trainable-blocks must be non-negative.")
    if explicit_ratio:
        # The deprecated control wins only when it is the one that was given.
        trainable_blocks = None
    if lr_schedule not in ("constant", "warmup-cosine"):
        raise typer.BadParameter(
            "--lr-schedule must be 'constant' or 'warmup-cosine', got "
            f"'{lr_schedule}'"
        )
    lr_explicit = frozenset(
        key
        for key in ("lr_schedule", "warmup_epochs")
        if getattr(ctx.get_parameter_source(key), "name", None) == "COMMANDLINE"
    )
    if resume and not Path(resume).is_file():
        raise typer.BadParameter(f"Resume checkpoint not found: {resume}")
    _validate_augmentation(augmentation, stage="finetune")
    _validate_orientation_policy(orientation_policy)
    # v0.8.0 loss settings are validated read-only before any output directory
    # or log file exists, so a rejected run leaves no trace on disk.
    explicit_options = frozenset(
        key
        for key in (
            "loss",
            "subcenters",
            "compact_weight",
            "supcon_temperature",
            "long_tail",
            *PSEUDO_RULE_OPTIONS,
            "deterministic",
            "seed",
            "batch_size",
            "num_workers",
            "device",
            "cpus",
        )
        if getattr(ctx.get_parameter_source(key), "name", None) == "COMMANDLINE"
    )
    _validate_pseudo_options(
        long_tail=long_tail,
        loss=loss,
        pseudo_label_from=pseudo_label_from,
        resume=resume,
        similarity_floor=pseudo_similarity_floor,
        min_gap=pseudo_min_gap,
        neighbors=pseudo_neighbors,
        cap_multiplier=pseudo_cap_multiplier,
        absolute_cap=pseudo_absolute_cap,
        explicit_options=explicit_options,
    )
    from otuformer.training.finetune_support import (
        _FinetuneHandoff,
        _assert_pseudo_source_identity,
        _classify_finetune_source,
        _resolve_finetune_loss_config,
        _sha256_file,
        _validate_finetune_resume_source,
        preflight_finetune_source,
        pseudo_cli_identity,
        resolve_backbone_block_count,
        _resolve_trainable_blocks,
        resolve_finetune_lr_controls,
        resolve_pseudo_ssl_source,
    )
    from otuformer.utils.checkpoint import load_checkpoint

    loss_preflight = argparse.Namespace(
        loss=loss,
        subcenters=subcenters,
        compact_weight=compact_weight,
        supcon_temperature=supcon_temperature,
    )
    # Pseudo mode resolves the whole round in memory before any output exists;
    # an empty or invalid round leaves no directory or file behind.
    pseudo_round_data = None
    progress_lines: list[str] = []
    inherit_cfg: dict | None = None
    resume_payload: dict | None = None
    if pseudo_label_from and not resume:
        try:
            pseudo_source_cfg = (
                load_checkpoint(Path(pseudo_label_from)).get("config") or {}
            )
        except OSError as exc:
            raise typer.BadParameter(str(exc)) from exc
        if "long_tail" not in explicit_options:
            long_tail = str(pseudo_source_cfg.get("long_tail", "none"))
        if "loss" not in explicit_options:
            loss_preflight.loss = pseudo_source_cfg.get("loss", loss_preflight.loss)
        if "subcenters" not in explicit_options:
            loss_preflight.subcenters = pseudo_source_cfg.get("subcenters")
        if "compact_weight" not in explicit_options:
            loss_preflight.compact_weight = pseudo_source_cfg.get("compact_weight")
        if "supcon_temperature" not in explicit_options:
            loss_preflight.supcon_temperature = pseudo_source_cfg.get(
                "supcon_temperature"
            )
        # An inherited loss parameter is a deliberate choice, so mark the
        # applicable non-null ones explicit; otherwise the resolver would fall
        # back to the new-run default instead of the source's value.
        explicit_options = explicit_options | {
            key
            for key in ("subcenters", "compact_weight", "supcon_temperature")
            if key not in explicit_options
            and getattr(loss_preflight, key, None) is not None
        }
        inherit_cfg = pseudo_source_cfg
    elif resume:
        # Resume takes accepted rows and settings from its own checkpoint;
        # --pseudo-label-from only validates the recorded source SHA-256.
        try:
            resume_payload = load_checkpoint(Path(resume))
            resume_cfg = resume_payload.get("config") or {}
        except OSError as exc:
            raise typer.BadParameter(str(exc)) from exc
        if pseudo_label_from:
            recorded = resume_cfg.get("pseudo_source_checkpoint_sha256")
            if not recorded:
                raise typer.BadParameter(
                    "resumed checkpoint records no pseudo-source SHA-256, so "
                    "--pseudo-label-from cannot be validated"
                )
            if recorded != _sha256_file(Path(pseudo_label_from)):
                raise typer.BadParameter(
                    "--pseudo-label-from file SHA-256 does not match the resumed "
                    "checkpoint"
                )
        if int(resume_cfg.get("pseudo_round", 0)) == 1:
            # A finetune#2 resume fixes every experiment key; omitted options
            # inherit the checkpoint's resolved values rather than new-run
            # defaults, so the identity gate sees no spurious difference.
            inherit_cfg = resume_cfg
            if "long_tail" not in explicit_options:
                long_tail = str(resume_cfg.get("long_tail", long_tail))

    # Omitted experiment options inherit the relevant source's resolved values
    # rather than the ordinary new-run defaults; explicit conflicts are then
    # caught by the identity check before any output directory is created.
    explicit_experiment = {
        key
        for key in EXPERIMENT_IDENTITY_KEYS
        if getattr(ctx.get_parameter_source(key), "name", None) == "COMMANDLINE"
    }
    if inherit_cfg is not None:

        def _inherit(name: str, current, key: str | None = None):
            if name in explicit_experiment:
                return current
            value = inherit_cfg.get(key or name)
            return current if value is None else value

        model_name = _inherit("model_name", model_name)
        metric_embed_dim = _inherit("metric_embed_dim", metric_embed_dim)
        finetune_epochs = _inherit("finetune_epochs", finetune_epochs)
        finetune_lr = _inherit("finetune_lr", finetune_lr)
        metric_head_lr = _inherit(
            "metric_head_lr", metric_head_lr, key="effective_metric_head_lr"
        )
        weight_decay = _inherit("weight_decay", weight_decay)
        freeze_ratio = _inherit("freeze_ratio", freeze_ratio)
        trainable_blocks = _inherit("trainable_blocks", trainable_blocks)
        # A source that recorded only freeze_ratio keeps that policy: the new
        # integer default must not silently take over an inherited ratio run.
        trainable_blocks = _resolve_trainable_blocks(
            trainable_blocks, explicit=explicit_blocks, resumed_config=inherit_cfg
        )
        feature_layer_preset = _inherit("feature_layer_preset", feature_layer_preset)
        feature_aggregation = _inherit("feature_aggregation", feature_aggregation)
        feature_patch_pool = _inherit("feature_patch_pool", feature_patch_pool)
        feature_aggregation = _inherit("feature_aggregation", feature_aggregation)
        feature_patch_pool = _inherit("feature_patch_pool", feature_patch_pool)
        augmentation = _inherit(
            "augmentation", augmentation, key="augmentation_profile"
        )
        orientation_policy = _inherit("orientation_policy", orientation_policy)
        batch_size = _inherit("batch_size", batch_size)
        seed = _inherit("seed", seed)

    if pseudo_label_from and not resume:
        def _progress(message: str) -> None:
            # Live console feedback: the round runs before the log exists.
            progress_lines.append(message)
            print(message, flush=True)

        try:
            from otuformer.utils.reproducibility import deterministic_context

            with deterministic_context(bool(deterministic), device=device):
                pseudo_round_data = prepare_pseudo_round(
                    pseudo_label_from=Path(pseudo_label_from),
                    train_data=Path(train_data),
                    input_images_dir=Path(input_images_dir),
                    out_dir=Path(out_dir),
                    similarity_floor=pseudo_similarity_floor,
                    min_gap=pseudo_min_gap,
                    neighbors=pseudo_neighbors,
                    cap_multiplier=pseudo_cap_multiplier,
                    absolute_cap=pseudo_absolute_cap,
                    long_tail=long_tail,
                    loss=loss if "loss" in explicit_options else None,
                    checkpoint=Path(checkpoint) if checkpoint else None,
                    device=device,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    visualize_data=(
                        Path(visualize_data) if visualize_data is not None else None
                    ),
                    progress=_progress,
                )
        except (ValueError, OSError, RuntimeError) as exc:
            raise typer.BadParameter(str(exc)) from exc

    # Validate the initialization or resume source before any output exists.
    # An empty --checkpoint is left to run_finetune, which reports it in place.
    if pseudo_round_data is not None:
        source_path = Path(pseudo_round_data["ssl_checkpoint"])
    else:
        source_path = (
            Path(resume) if resume else (Path(checkpoint) if checkpoint else None)
        )
    try:
        if resume_payload is not None:
            # Inheritance and source preflight share one read of the checkpoint.
            source_checkpoint = resume_payload
        else:
            source_checkpoint = (
                load_checkpoint(source_path) if source_path is not None else None
            )
        if resume and source_checkpoint is not None:
            import torch

            from otuformer.training.finetune_loop import (
                resolve_finetune_resume_options,
            )

            effective_reproducibility, _, _ = resolve_finetune_resume_options(
                source_checkpoint,
                requested={
                    "seed": int(seed),
                    "deterministic": bool(deterministic),
                    "batch_size": int(batch_size),
                    "num_workers": int(num_workers),
                    "device": str(device),
                    "cpu_threads": int(cpus) if int(cpus) > 0 else torch.get_num_threads(),
                },
                explicit=explicit_options,
            )
            seed = int(effective_reproducibility["seed"])
            deterministic = bool(effective_reproducibility["deterministic"])
            batch_size = int(effective_reproducibility["batch_size"])
            num_workers = int(effective_reproducibility["num_workers"])
            device = str(effective_reproducibility["device"])
            cpus = int(effective_reproducibility["cpu_threads"])
        resolved_loss = _resolve_finetune_loss_config(
            loss_preflight,
            source_checkpoint if resume else None,
            explicit_options=explicit_options,
        )
        # The training namespace must carry the same resolved loss settings the
        # preflight used, otherwise pseudo-mode inheritance is silently lost.
        loss = str(resolved_loss["loss"])
        subcenters = resolved_loss["subcenters"]
        compact_weight = resolved_loss["compact_weight"]
        supcon_temperature = resolved_loss["supcon_temperature"]
        # Full experiment-identity check before any output directory is created
        # or cleared, so an explicit conflict cannot destroy a prior run first.
        if pseudo_round_data is not None:
            _assert_pseudo_source_identity(
                pseudo_round_data["source_config"],
                pseudo_cli_identity(
                    ssl_checkpoint=source_checkpoint,
                    source_cfg=pseudo_round_data["source_config"],
                    resolved_loss=resolved_loss,
                    model_name=model_name,
                    metric_embed_dim=metric_embed_dim,
                    finetune_epochs=finetune_epochs,
                    finetune_lr=finetune_lr,
                    metric_head_lr=metric_head_lr,
                    weight_decay=weight_decay,
                    freeze_ratio=freeze_ratio,
                    trainable_blocks=trainable_blocks,
                    augmentation=augmentation,
                    orientation_policy=orientation_policy,
                    batch_size=batch_size,
                    seed=seed,
                    long_tail=long_tail,
                    source_class_labels=pseudo_round_data.get(
                        "source_class_labels"
                    ),
                ),
            )
        if pseudo_round_data is not None and not resume and source_checkpoint is not None:
            # Validate the original SSL lineage from the payload this run really
            # initializes from, before any output directory exists. The value is
            # re-derived (not stored) by run_finetune for direct callers.
            resolve_pseudo_ssl_source(
                source_checkpoint, pseudo_round_data.get("source_config") or {}
            )
        if source_checkpoint is not None:
            if resume:
                _validate_finetune_resume_source(
                    source_checkpoint, str(resolved_loss["loss"])
                )
            else:
                _classify_finetune_source(source_checkpoint)
            # Register-layout preflight before --overwrite can clear an existing
            # output directory.
            preflight_finetune_source(source_checkpoint, model_name)
            if explicit_blocks and trainable_blocks is not None:
                depth = resolve_backbone_block_count(source_checkpoint, model_name)
                if trainable_blocks > depth:
                    raise ValueError(
                        f"--trainable-blocks={trainable_blocks} exceeds the "
                        f"{depth} transformer blocks of the resolved backbone."
                    )
        if resume:
            from otuformer.training.finetune_support import (
                preflight_finetune_reports, validate_finetune_resume_progress,
            )

            validate_finetune_resume_progress(source_checkpoint, int(finetune_epochs))
            preflight_finetune_reports(Path(out_dir), source_checkpoint)
        # LR controls are settled before --overwrite can clear anything.
        resolve_finetune_lr_controls(
            schedule=lr_schedule,
            warmup_epochs=warmup_epochs,
            schedule_explicit="lr_schedule" in lr_explicit,
            warmup_explicit="warmup_epochs" in lr_explicit,
            saved_state=(
                ((source_checkpoint or {}).get("config") or {}).get(
                    "lr_schedule_state"
                )
                if resume
                else None
            ),
            resuming=bool(resume),
        )
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if feature_layer_preset is not None or feature_aggregation is not None or feature_patch_pool:
        try:
            from otuformer.vision.features import resolve_cls_readout_choice
            resolve_cls_readout_choice(feature_layer_preset, feature_aggregation, bool(feature_patch_pool))
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    requested_extract_size = _parse_size(extract_size, stage="--extract-size")
    try:
        from otuformer.utils.reproducibility import preflight_deterministic_runtime

        preflight_deterministic_runtime(bool(deterministic), device=device)
    except (ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    resolved_training_images = None
    evaluation_images = None
    try:
        from otuformer.training.dataset import (
            ResolvedTrainingImages,
            resolve_dataset_image_paths,
            resolve_training_images,
        )

        protected = [input_images_dir, train_data, source_path, pseudo_label_from]
        if overwrite and out_dir.exists():
            if pseudo_round_data is not None:
                refs = [str(row["image"]) for row in pseudo_round_data["rows"]]
                paths = resolve_dataset_image_paths(None, input_images_dir, refs=refs)
                resolved_training_images = ResolvedTrainingImages(
                    "", str(input_images_dir), tuple(paths), tuple(refs)
                )
                protected.extend(paths)
            elif train_data.exists():
                # Resolved once here and handed to the runner's dataset, so the
                # manifest is not resolved again for the same rows.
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
                resolved_training_images is not None
                and resolved_training_images.csv_path == str(visualize_data)
            ):
                protected.extend(resolved_training_images.paths)
            else:
                try:
                    selection = resolve_training_images(visualize_data, input_images_dir)
                except (ValueError, OSError) as exc:
                    evaluation_images = exc
                else:
                    evaluation_images = selection
                    protected.extend(selection.paths)
        prepare_output_dir(
            out_dir, overwrite=overwrite, allow_existing=bool(resume),
            protected_paths=protected,
        )
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    tee = TeeLogger(
        out_dir / "logs" / "finetune.log",
        append=bool(resume),
    )
    if progress_lines:
        # The pseudo round ran before this log existed; record its progress so
        # the log explains what happened before the header block.
        for line in progress_lines:
            tee.log.write(TeeLogger._timestamp_prefix() + line + "\n")
        tee.log.flush()
    original_stderr = sys.stderr
    sys.stdout = tee
    sys.stderr = tee
    try:
        ns = argparse.Namespace(
            checkpoint=checkpoint,
            resume=resume,
            train_data=str(train_data),
            input_images_dir=str(input_images_dir),
            out_dir=str(out_dir),
            overwrite=overwrite,
            model_name=model_name,
            metric_embed_dim=metric_embed_dim,
            finetune_epochs=finetune_epochs,
            finetune_lr=finetune_lr,
            metric_head_lr=metric_head_lr,
            lr_schedule=lr_schedule,
            lr_schedule_explicit="lr_schedule" in lr_explicit,
            warmup_epochs=warmup_epochs,
            warmup_epochs_explicit="warmup_epochs" in lr_explicit,
            weight_decay=weight_decay,
            freeze_ratio=freeze_ratio,
            trainable_blocks=trainable_blocks,
            trainable_blocks_explicit=explicit_blocks,
            feature_layer_preset=feature_layer_preset,
            feature_aggregation=feature_aggregation,
            feature_patch_pool=bool(feature_patch_pool),
            loss=loss,
            subcenters=subcenters,
            compact_weight=compact_weight,
            supcon_temperature=supcon_temperature,
            long_tail=long_tail,
            pseudo_label_from=pseudo_label_from,
            pseudo_similarity_floor=pseudo_similarity_floor,
            pseudo_min_gap=pseudo_min_gap,
            pseudo_neighbors=pseudo_neighbors,
            pseudo_cap_multiplier=pseudo_cap_multiplier,
            pseudo_absolute_cap=pseudo_absolute_cap,
            pseudo_round_data=pseudo_round_data,
            trace_batch_ids=trace_batch_ids,
            augmentation=augmentation,
            orientation_policy=orientation_policy,
            batch_size=batch_size,
            num_workers=num_workers,
            cpus=cpus,
            device=device,
            seed=seed,
            deterministic=deterministic,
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
        )
        params = vars(ns)
        # Echo the effective loss settings so an inapplicable flag reads null
        # instead of its CLI default, matching the recorded checkpoint config.
        displayed = {
            **params,
            "loss": resolved_loss["loss"],
            "subcenters": resolved_loss["subcenters"],
            "compact_weight": resolved_loss["compact_weight"],
            "supcon_temperature": resolved_loss["supcon_temperature"],
            "extract_size": requested_display(extract_size, requested_extract_size),
        }
        # The pseudo diagnostics payload can be thousands of rows; it is
        # summarized below and written to the output files instead of the log.
        displayed.pop("pseudo_round_data", None)
        displayed.pop("finetune_handoff", None)
        cli_command = format_user_command(
            ctx,
            # The CLI option, not its inverted core argument, is what reruns.
            {**displayed, "disable_embedding_metrics": disable_embedding_metrics},
            "finetune",
        )
        print(f"Command: {cli_command}")
        print("Parameters:")
        print(json.dumps(displayed, ensure_ascii=False, indent=2, sort_keys=True))
        if pseudo_round_data is not None:
            for line in _pseudo_round_summary_lines(pseudo_round_data):
                print(line)
        print("-" * 80)

        # Import the module, not the function: tests and callers patch the run
        # entry point on its owner, and a direct alias would bypass that.
        from otuformer.training import finetune_loop as finetune_loop_module

        # Hand over the payload the preflight already read, bound to the path it
        # came from, plus the loss decision resolved from it.
        ns.finetune_handoff = _FinetuneHandoff(
            source_path="" if source_path is None else str(source_path),
            source_checkpoint=source_checkpoint,
            loss_config=resolved_loss,
            source_preflighted=True,
            evaluation_images=evaluation_images,
            training_images=resolved_training_images,
        )
        # The handoff is the only channel for the CLI's payload: the runner binds
        # it to the requested path, so a patched path cannot serve a stale read.
        finetune_loop_module.run_finetune(ns, explicit_options=explicit_options)
    except Exception:
        traceback.print_exc(file=tee)
        raise
    finally:
        sys.stdout = tee.terminal
        sys.stderr = original_stderr
        tee.close()
