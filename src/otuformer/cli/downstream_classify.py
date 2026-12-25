"""``otuformer downstream classify`` - image identification leaves.

This module owns parsing and orchestration only. Task behaviour lives in
``otuformer.downstream.classify.*``; no leaf imports another command's orchestration and
no leaf writes anything before its inputs are validated (design §3, §8).

Log stems follow the master design §2.3 naming rule with one documented
extension: a nested CLI path replaces its spaces with hyphens, so
``downstream classify predict`` logs to ``logs/downstream-classify-predict.log``.
"""

from __future__ import annotations

from pathlib import Path

import typer

from otuformer.cli import docs_url
from otuformer.constants import (
    DOWNSTREAM_DEVICE_CHOICES,
    DOWNSTREAM_FEATURE_BRANCHES,
    DOWNSTREAM_SCORE_METHODS,
    EVAL_TRANSFORM_CHOICES,
    LONG_TAIL_MODES,
)

#: Parent group: navigation only.
app = typer.Typer(
    help=(
        "Image identification: closed-set classification, retrieval, kNN and\n"
        "optional open-set rejection on frozen features.\n\n"
        "Six independent operations, each with its own output directory:\n\n"
        "  otuformer downstream classify train     --help\n"
        "  otuformer downstream classify predict   --help\n"
        "  otuformer downstream classify retrieve  --help\n"
        "  otuformer downstream classify knn       --help\n"
        "  otuformer downstream classify calibrate --help\n"
        "  otuformer downstream classify evaluate  --help\n"
        "\nDocs:\n"
        f"  {docs_url('downstream-classify')}\n"
    ),
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)

_LOG_PREFIX = "downstream-classify"
_DEVICE_HELP = "Device: " + " | ".join(DOWNSTREAM_DEVICE_CHOICES) + "."
_EVAL_TRANSFORM_HELP = (
    "Evaluation preprocessing protocol: center-crop (Resize + CenterCrop) "
    "or whole-specimen-pad (aspect-preserving square padding). Checkpoint mode only."
)


def log_path(out_dir: Path, operation: str) -> Path:
    """``<out_dir>/logs/downstream-classify-<operation>.log`` for a leaf."""
    return Path(out_dir) / "logs" / f"{_LOG_PREFIX}-{operation}.log"


# --------------------------------------------------------------- shared cards


def _reject_extra(option: Path | None, images: Path | None, feature_id: str | None) -> None:
    """Placeholder replaced by the CLI-level validation in ``validate_downstream``."""
    return None


# ------------------------------------------------------------------- leaves


@app.command(
    "train",
    help=(
        "Fit a linear classifier on frozen image features. Training labels define its\n"
        "classes; validation selects the best head.\n\n"
        "Example:\n\n"
        "  otuformer downstream classify train --checkpoint m.pth \\\n"
        "      --input-images-dir ./images --train-data train.csv \\\n"
        "      --val-data val.csv --out-dir runs/d/train\n"
        "\nDocs:\n"
        f"  {docs_url('downstream-classify')}#train"
    ),
)
def train_command(
    ctx: typer.Context,
    train_data: Path = typer.Option(..., "--train-data", help="CSV with 'image' (or 'id' in feature CSV mode) and 'label' columns. Use non-empty labels from at least two classes.", path_type=Path, rich_help_panel='Input and identity'),
    val_data: Path = typer.Option(..., "--val-data", help="CSV with 'image' (or 'id' in feature CSV mode) and 'label' columns. Use non-empty labels covering exactly the training classes.", path_type=Path, rich_help_panel='Input and identity'),
    group_column: str | None = typer.Option(None, "--group-column", help="Specimen or group column. If supplied, every participating selection CSV must contain it with a non-empty value in every row.", rich_help_panel='Input and identity'),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", help="OTU-Former SSL or fine-tune checkpoint. Requires --input-images-dir and excludes --embeddings.", path_type=Path, rich_help_panel="Feature source"),
    embeddings: list[Path] | None = typer.Option(None, "--embeddings", help="Feature CSV with unique 'id' and consecutive numeric columns dim_0, dim_1, etc. Repeat to cover all selection IDs. Requires --feature-id.", path_type=Path, rich_help_panel="Feature source"),
    feature_id: str | None = typer.Option(None, "--feature-id", help="Declared feature-space name for CSV mode.", rich_help_panel="Feature source"),
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", help="Root image directory. Required with --checkpoint. In this mode every selection CSV needs an 'image' column.", path_type=Path, rich_help_panel="Feature source"),
    feature_branch: str = typer.Option("teacher", "--feature-branch", help="Checkpoint branch to read: the EMA teacher (default) or the student.", case_sensitive=False, rich_help_panel="Feature source"),
    eval_transform: str = typer.Option("center-crop", "--eval-transform", help=_EVAL_TRANSFORM_HELP, case_sensitive=False, rich_help_panel="Feature source"),
    feature_layer_preset: str | None = typer.Option(None, "--feature-layer-preset", help="Global CLS source preset: last, last4, or distributed4. Default is none (omitted); omitted resolves to the default final-CLS path (last + per-layer, no patch). Explicitly passing last selects the same default path.", rich_help_panel="Feature source"),
    feature_aggregation: str | None = typer.Option(None, "--feature-aggregation", help="CLS aggregation: per-layer (last only), mean, concat, or weighted-sum (multi-source presets; must be explicit).", rich_help_panel="Feature source"),
    feature_patch_pool: bool = typer.Option(False, "--feature-patch-pool", help="Append the coverage-weighted final-block patch mean to the CLS vector (selects global CLS readout mode).", rich_help_panel="Feature source"),
    max_epochs: int = typer.Option(50, "--max-epochs", help="Total head-training epochs, including completed epochs on resume. Must be positive.", rich_help_panel="Optimization"),
    learning_rate: float = typer.Option(1e-3, "--learning-rate", help="AdamW learning rate for the classifier head.", rich_help_panel="Optimization"),
    lr_schedule: str = typer.Option("constant", "--lr-schedule", help="Learning-rate schedule: constant (default) or warmup-cosine. warmup-cosine warms up linearly from 0.1x then decays on the discrete cosine kernel to 0.01x; the same trajectory applies to both groups. CB-DRW keeps its own horizon. A resumed run keeps its saved mode.", case_sensitive=False, rich_help_panel="Optimization"),
    warmup_epochs: float = typer.Option(0.0, "--warmup-epochs", help="Warmup length in epochs for --lr-schedule warmup-cosine; finite, non-negative and fractional. Omitted resolves to 3 with warmup-cosine and 0 with constant; explicit 0 disables warmup. An explicit nonzero value is rejected with constant; a resumed run keeps its saved warmup.", rich_help_panel="Optimization"),
    trainable_blocks: int = typer.Option(0, "--trainable-blocks", help="Train the last N transformer blocks online with the head; 0 (default) keeps the frozen CPU float64 feature path. N > 0 requires --checkpoint with --input-images-dir.", rich_help_panel="Optimization"),
    backbone_learning_rate: float | None = typer.Option(None, "--backbone-learning-rate", help="AdamW learning rate for the selected blocks; default 0.1x --learning-rate. Rejected with --trainable-blocks 0.", rich_help_panel="Optimization"),
    weight_decay: float = typer.Option(1e-4, "--weight-decay", help="AdamW weight decay for the linear head. Must be finite and nonnegative.", rich_help_panel="Optimization"),
    long_tail: str = typer.Option("none", "--long-tail", help="Loss weighting: none (ordinary cross-entropy) or cb-drw (class-balanced deferred reweighting).", case_sensitive=False, rich_help_panel="Optimization"),
    drw_start_fraction: float = typer.Option(0.2, "--drw-start-fraction", help="Fraction of planned optimizer updates before the CB-DRW ramp. Both fractions must be in [0, 1] and sum to at most 1.", rich_help_panel="Optimization"),
    drw_ramp_fraction: float = typer.Option(0.1, "--drw-ramp-fraction", help="Fraction of planned optimizer updates for the CB-DRW ramp. Zero applies full weights at the start. Both fractions require --long-tail cb-drw.", rich_help_panel="Optimization"),
    augmentation: str = typer.Option("none", "--augmentation", help="Training image augmentation: none, conservative, or global-barcode. Augmented views require --checkpoint.", rich_help_panel='Augmentation'),
    monitor: str = typer.Option("accuracy", "--select-by",
        "--monitor", help="Validation metric for best-head selection and early stopping: accuracy or balanced-accuracy (mean class recall).", rich_help_panel="Validation and checkpoints"),
    early_stopping_patience: int | None = typer.Option(None, "--early-stopping-patience", help="Stop after this many epochs without validation improvement. Use a positive integer or omit to disable.", rich_help_panel="Validation and checkpoints"),
    save_every_epochs: int = typer.Option(10, "--save-every-epochs", help="Save checkpoint every N epochs. Also save the final training snapshot.", rich_help_panel="Validation and checkpoints"),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size. Used for head updates and checkpoint encoding.", rich_help_panel="Runtime and reproducibility"),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers. Used for checkpoint image loading.", rich_help_panel="Runtime and reproducibility"),
    device: str = typer.Option("auto", "--device", help=_DEVICE_HELP + " Used for checkpoint encoding. The linear head trains on CPU.", rich_help_panel="Runtime and reproducibility"),
    seed: int = typer.Option(42, "--seed", help="Random seed. Must be nonnegative.", rich_help_panel="Runtime and reproducibility"),
    deterministic: bool = typer.Option(
        False,
        "--deterministic",
        help=(
            "Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay."
        ),
        rich_help_panel="Runtime and reproducibility",
    ),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory.", path_type=Path, rich_help_panel="Output and safety"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Clear an existing non-empty output directory after preflight. Execution failures leave partial output.", rich_help_panel="Output and safety"),
    resume: Path | None = typer.Option(None, "--resume", help="Training snapshot (.pth). Resupply matching inputs. Only the same run’s head_latest.pth can resume in place. Incompatible with --overwrite.", path_type=Path, rich_help_panel="Output and safety"),
) -> None:
    from otuformer.cli.downstream_support import run_leaf

    run_leaf(
        ctx,
        "train",
        log_path(out_dir, "train"),
        dict(
            train_data=train_data, val_data=val_data, checkpoint=checkpoint,
            embeddings=embeddings, feature_id=feature_id,
            input_images_dir=input_images_dir, feature_branch=feature_branch,
            eval_transform=eval_transform, max_epochs=max_epochs,
            learning_rate=learning_rate, weight_decay=weight_decay,
            lr_schedule=lr_schedule, warmup_epochs=warmup_epochs,
            trainable_blocks=trainable_blocks,
            backbone_learning_rate=backbone_learning_rate,
            feature_layer_preset=feature_layer_preset,
            feature_aggregation=feature_aggregation,
            feature_patch_pool=feature_patch_pool,
            monitor=monitor, early_stopping_patience=early_stopping_patience,
            save_every_epochs=save_every_epochs, resume=resume,
            drw_start_fraction=drw_start_fraction, drw_ramp_fraction=drw_ramp_fraction,
            augmentation=augmentation, long_tail=long_tail, batch_size=batch_size, num_workers=num_workers,
            device=device, seed=seed, deterministic=deterministic, group_column=group_column,
            out_dir=out_dir, overwrite=overwrite,
        ),
    )


@app.command(
    "predict",
    help=(
        "Apply a trained head to matching feature rows, with optional rejection\n"
        "using calibrated or manual thresholds.\n\n"
        "Example:\n\n"
        "  otuformer downstream classify predict --head runs/d/train/head.pth \\\n"
        "      --checkpoint m.pth --input-images-dir ./images \\\n"
        "      --input-data query.csv --out-dir runs/d/predict\n"
        "\nDocs:\n"
        f"  {docs_url('downstream-classify')}#predict"
    ),
)
def predict_command(
    ctx: typer.Context,
    input_data: Path = typer.Option(..., "--input-data", help="Prediction CSV with 'image' or 'id'. Labels are optional.", path_type=Path, rich_help_panel='Input and identity'),
    gallery_data: Path | None = typer.Option(None, "--gallery-data", help="Gallery CSV with 'image' or 'id' and non-empty 'label' for cosine rejection. IDs must be disjoint from input IDs.", path_type=Path, rich_help_panel='Input and identity'),
    group_column: str | None = typer.Option(None, "--group-column", help="Specimen or group column. If supplied, every participating selection CSV must contain it with a non-empty value in every row.", rich_help_panel='Input and identity'),
    head: Path = typer.Option(..., "--head", help="Trained linear-head checkpoint; its feature identity must match the supplied features.", path_type=Path, rich_help_panel='Feature source'),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", help="OTU-Former SSL or fine-tune checkpoint. Requires --input-images-dir and excludes --embeddings.", path_type=Path, rich_help_panel="Feature source"),
    embeddings: list[Path] | None = typer.Option(None, "--embeddings", help="Feature CSV with unique 'id' and consecutive numeric columns dim_0, dim_1, etc. Repeat to cover all selection IDs. Requires --feature-id.", path_type=Path, rich_help_panel="Feature source"),
    feature_id: str | None = typer.Option(None, "--feature-id", help="Declared feature-space name for CSV mode. Must match the trained head.", rich_help_panel="Feature source"),
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", help="Root image directory. Required with --checkpoint. In this mode every selection CSV needs an 'image' column.", path_type=Path, rich_help_panel="Feature source"),
    feature_branch: str = typer.Option("teacher", "--feature-branch", help="Checkpoint branch to read: the EMA teacher (default) or the student.", case_sensitive=False, rich_help_panel="Feature source"),
    eval_transform: str = typer.Option("center-crop", "--eval-transform", help=_EVAL_TRANSFORM_HELP, case_sensitive=False, rich_help_panel="Feature source"),
    tta_scales: list[int] | None = typer.Option(None, "--tta-scales", help="Additional absolute square input side lengths for equal-mean probability-fused classification. Applies only to online --checkpoint encoding; the base size is always encoded first, followed by these unique positive patch-compatible sizes in request order. Each view is encoded with the same eval transform and head; probabilities are softly averaged and Top-1/Top-5/rejection use the fused distribution. Pure --embeddings prediction does not acquire TTA.", rich_help_panel="Inference"),
    calibration: Path | None = typer.Option(None, "--calibration", help="calibration.json from calibrate. Match the feature space, the head for softmax, and the gallery for cosine. Incompatible with manual thresholds.", path_type=Path, rich_help_panel="Rejection"),
    reject_max_softmax: float | None = typer.Option(None, "--reject-max-softmax-threshold", help="Reject if the largest softmax probability is below this threshold (0 to 1).", rich_help_panel="Rejection"),
    reject_gallery_cosine: float | None = typer.Option(None, "--reject-gallery-cosine-threshold", help="Reject if the best gallery cosine is below this threshold (-1 to 1). Requires --gallery-data. With both scores, acceptance requires both to pass.", rich_help_panel="Rejection"),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size. Used for checkpoint encoding.", rich_help_panel="Runtime and reproducibility"),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers. Used for checkpoint image loading.", rich_help_panel="Runtime and reproducibility"),
    device: str = typer.Option("auto", "--device", help=_DEVICE_HELP + " Used for checkpoint encoding.", rich_help_panel="Runtime and reproducibility"),
    seed: int = typer.Option(42, "--seed", help="Random seed.", rich_help_panel="Runtime and reproducibility"),
    deterministic: bool = typer.Option(
        False,
        "--deterministic",
        help=(
            "Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay."
        ),
        rich_help_panel="Runtime and reproducibility",
    ),
    include_input_column: list[str] | None = typer.Option(None, "--include-input-column", help="Copy named columns from the selection CSV into predictions.csv as input_<name>; repeatable.", rich_help_panel="Output and safety"),
    save_probabilities: bool = typer.Option(False, "--save-probabilities", help="Also save fused mean-softmax probabilities in probabilities.csv and their natural log in log_probabilities.csv (one column per head class); no raw-logit product is written.", rich_help_panel="Output and safety"),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory.", path_type=Path, rich_help_panel="Output and safety"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Clear an existing non-empty output directory after preflight. Execution failures leave partial output.", rich_help_panel="Output and safety"),
    resume: bool = typer.Option(False, "--resume", help="Continue the same request in --out-dir; excludes --overwrite. Single writer only.", rich_help_panel="Output and safety"),
) -> None:
    from otuformer.cli.downstream_support import run_leaf

    run_leaf(
        ctx,
        "predict",
        log_path(out_dir, "predict"),
        dict(
            resume=resume, head=head, input_data=input_data, checkpoint=checkpoint,
            embeddings=embeddings, feature_id=feature_id,
            input_images_dir=input_images_dir, gallery_data=gallery_data,
            calibration=calibration, reject_max_softmax=reject_max_softmax,
            include_input_column=include_input_column, save_probabilities=save_probabilities,
            reject_gallery_cosine=reject_gallery_cosine,
            feature_branch=feature_branch, eval_transform=eval_transform,
            **(({"tta_scales": tta_scales}) if tta_scales else {}),
            batch_size=batch_size, num_workers=num_workers, device=device,
            seed=seed, deterministic=deterministic, group_column=group_column, out_dir=out_dir,
            overwrite=overwrite,
        ),
    )


@app.command(
    "retrieve",
    help=(
        "Rank gallery items for each query by cosine similarity.\n\n"
        "Example:\n\n"
        "  otuformer downstream classify retrieve --embeddings gallery.features.csv \\\n"
        "      --embeddings query.features.csv --feature-id f1 \\\n"
        "      --gallery-data gallery.csv --query-data query.csv \\\n"
        "      --top-k 10 --out-dir runs/d/retrieve\n\n"
        "Docs:\n"
        f"  {docs_url('downstream-classify')}#retrieve"
    ),
)
def retrieve_command(
    ctx: typer.Context,
    gallery_data: Path = typer.Option(..., "--gallery-data", help="Gallery CSV with 'image' or 'id'. IDs must be disjoint from query IDs. Labels are optional for ranking.", path_type=Path, rich_help_panel='Input and identity'),
    query_data: Path = typer.Option(..., "--query-data", help="Query CSV with 'image' or 'id'. Supply labels to score retrieval.", path_type=Path, rich_help_panel='Input and identity'),
    group_column: str | None = typer.Option(None, "--group-column", help="Specimen or group column. If supplied, every participating selection CSV must contain it with a non-empty value in every row.", rich_help_panel='Input and identity'),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", help="OTU-Former SSL or fine-tune checkpoint. Requires --input-images-dir and excludes --embeddings.", path_type=Path, rich_help_panel="Feature source"),
    embeddings: list[Path] | None = typer.Option(None, "--embeddings", help="Feature CSV with unique 'id' and consecutive numeric columns dim_0, dim_1, etc. Repeat to cover all selection IDs. Requires --feature-id.", path_type=Path, rich_help_panel="Feature source"),
    feature_id: str | None = typer.Option(None, "--feature-id", help="Declared feature-space name for CSV mode.", rich_help_panel="Feature source"),
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", help="Root image directory. Required with --checkpoint. In this mode every selection CSV needs an 'image' column.", path_type=Path, rich_help_panel="Feature source"),
    feature_branch: str = typer.Option("teacher", "--feature-branch", help="Checkpoint branch to read: the EMA teacher (default) or the student.", case_sensitive=False, rich_help_panel="Feature source"),
    eval_transform: str = typer.Option("center-crop", "--eval-transform", help=_EVAL_TRANSFORM_HELP, case_sensitive=False, rich_help_panel="Feature source"),
    readout_artifact: Path | None = typer.Option(None, "--readout-artifact", help="Immutable otuformer.global-readout artifact for headless CLS retrieval or kNN. Requires --checkpoint with --input-images-dir.", path_type=Path, rich_help_panel="Feature source"),
    tta_scales: list[int] | None = typer.Option(None, "--tta-scales", help="Additional absolute square input side lengths for deterministic multi-scale global descriptor retrieval or kNN. Applies only to online --checkpoint encoding; the base size is always encoded first, followed by these unique positive patch-compatible sizes in request order. Pure --embeddings ranking does not acquire TTA.", rich_help_panel="Inference"),
    top_k: int = typer.Option(10, "--top-k", help="Maximum ranking rows saved per query; positive integer, capped at gallery size.", rich_help_panel="Ranking"),
    full_ranking: bool = typer.Option(False, "--full-ranking", help="Save every gallery match; mutually exclusive with explicitly passing --top-k.", rich_help_panel="Ranking"),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size. Used for checkpoint encoding.", rich_help_panel="Runtime and reproducibility"),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers. Used for checkpoint image loading.", rich_help_panel="Runtime and reproducibility"),
    device: str = typer.Option("auto", "--device", help=_DEVICE_HELP + " Used for checkpoint encoding.", rich_help_panel="Runtime and reproducibility"),
    seed: int = typer.Option(42, "--seed", help="Random seed.", rich_help_panel="Runtime and reproducibility"),
    deterministic: bool = typer.Option(
        False,
        "--deterministic",
        help=(
            "Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay."
        ),
        rich_help_panel="Runtime and reproducibility",
    ),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory.", path_type=Path, rich_help_panel="Output and safety"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Clear an existing non-empty output directory after preflight. Execution failures leave partial output.", rich_help_panel="Output and safety"),
    resume: bool = typer.Option(False, "--resume", help="Continue the same request in --out-dir; excludes --overwrite. Single writer only.", rich_help_panel="Output and safety"),
) -> None:
    from otuformer.cli.downstream_support import run_leaf

    run_leaf(
        ctx,
        "retrieve",
        log_path(out_dir, "retrieve"),
        dict(
            resume=resume, gallery_data=gallery_data, query_data=query_data,
            checkpoint=checkpoint, embeddings=embeddings, feature_id=feature_id,
            input_images_dir=input_images_dir, top_k=top_k,
            **(({"tta_scales": tta_scales}) if tta_scales else {}),
            readout_artifact=readout_artifact,
            full_ranking=full_ranking, feature_branch=feature_branch,
            eval_transform=eval_transform, batch_size=batch_size,
            num_workers=num_workers, device=device, seed=seed, deterministic=deterministic,
            group_column=group_column, out_dir=out_dir, overwrite=overwrite,
        ),
    )


@app.command(
    "knn",
    help=(
        "Classify each query by voting among its nearest labeled gallery items.\n\n"
        "Example:\n\n"
        "  otuformer downstream classify knn --embeddings gallery.features.csv \\\n"
        "      --embeddings query.features.csv --feature-id f1 \\\n"
        "      --gallery-data gallery.csv --query-data query.csv --k 5 \\\n"
        "      --out-dir runs/d/knn\n\n"
        "Docs:\n"
        f"  {docs_url('downstream-classify')}#knn"
    ),
)
def knn_command(
    ctx: typer.Context,
    gallery_data: Path = typer.Option(..., "--gallery-data", help="Gallery CSV with 'image' or 'id' and non-empty 'label' for voting. IDs must be disjoint from query IDs.", path_type=Path, rich_help_panel='Input and identity'),
    query_data: Path = typer.Option(..., "--query-data", help="Query CSV with 'image' or 'id'. Supply labels to evaluate predictions.", path_type=Path, rich_help_panel='Input and identity'),
    group_column: str | None = typer.Option(None, "--group-column", help="Specimen or group column. If supplied, every participating selection CSV must contain it with a non-empty value in every row.", rich_help_panel='Input and identity'),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", help="OTU-Former SSL or fine-tune checkpoint. Requires --input-images-dir and excludes --embeddings.", path_type=Path, rich_help_panel="Feature source"),
    embeddings: list[Path] | None = typer.Option(None, "--embeddings", help="Feature CSV with unique 'id' and consecutive numeric columns dim_0, dim_1, etc. Repeat to cover all selection IDs. Requires --feature-id.", path_type=Path, rich_help_panel="Feature source"),
    feature_id: str | None = typer.Option(None, "--feature-id", help="Declared feature-space name for CSV mode.", rich_help_panel="Feature source"),
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", help="Root image directory. Required with --checkpoint. In this mode every selection CSV needs an 'image' column.", path_type=Path, rich_help_panel="Feature source"),
    feature_branch: str = typer.Option("teacher", "--feature-branch", help="Checkpoint branch to read: the EMA teacher (default) or the student.", case_sensitive=False, rich_help_panel="Feature source"),
    eval_transform: str = typer.Option("center-crop", "--eval-transform", help=_EVAL_TRANSFORM_HELP, case_sensitive=False, rich_help_panel="Feature source"),
    readout_artifact: Path | None = typer.Option(None, "--readout-artifact", help="Immutable otuformer.global-readout artifact for headless CLS retrieval or kNN. Requires --checkpoint with --input-images-dir.", path_type=Path, rich_help_panel="Feature source"),
    tta_scales: list[int] | None = typer.Option(None, "--tta-scales", help="Additional absolute square input side lengths for deterministic multi-scale global descriptor retrieval or kNN. Applies only to online --checkpoint encoding; the base size is always encoded first, followed by these unique positive patch-compatible sizes in request order. Pure --embeddings ranking does not acquire TTA.", rich_help_panel="Inference"),
    k: int = typer.Option(..., "--k", help="Positive number of labeled gallery neighbors to vote; capped at gallery size.", rich_help_panel="Ranking"),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size. Used for checkpoint encoding.", rich_help_panel="Runtime and reproducibility"),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers. Used for checkpoint image loading.", rich_help_panel="Runtime and reproducibility"),
    device: str = typer.Option("auto", "--device", help=_DEVICE_HELP + " Used for checkpoint encoding.", rich_help_panel="Runtime and reproducibility"),
    seed: int = typer.Option(42, "--seed", help="Random seed.", rich_help_panel="Runtime and reproducibility"),
    deterministic: bool = typer.Option(
        False,
        "--deterministic",
        help=(
            "Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay."
        ),
        rich_help_panel="Runtime and reproducibility",
    ),
    include_input_column: list[str] | None = typer.Option(None, "--include-input-column", help="Copy named columns from the selection CSV into predictions.csv as input_<name>; repeatable.", rich_help_panel="Output and safety"),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory.", path_type=Path, rich_help_panel="Output and safety"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Clear an existing non-empty output directory after preflight. Execution failures leave partial output.", rich_help_panel="Output and safety"),
    resume: bool = typer.Option(False, "--resume", help="Continue the same request in --out-dir; excludes --overwrite. Single writer only.", rich_help_panel="Output and safety"),
) -> None:
    from otuformer.cli.downstream_support import run_leaf

    run_leaf(
        ctx,
        "knn",
        log_path(out_dir, "knn"),
        dict(
            resume=resume, gallery_data=gallery_data, query_data=query_data, k=k, include_input_column=include_input_column,
            checkpoint=checkpoint, embeddings=embeddings, feature_id=feature_id,
            input_images_dir=input_images_dir, feature_branch=feature_branch,
            readout_artifact=readout_artifact,
            **(({"tta_scales": tta_scales}) if tta_scales else {}),
            eval_transform=eval_transform, batch_size=batch_size,
            num_workers=num_workers, device=device, seed=seed, deterministic=deterministic,
            group_column=group_column, out_dir=out_dir, overwrite=overwrite,
        ),
    )


@app.command(
    "calibrate",
    help=(
        "Choose rejection thresholds on calibration data. Do not tune on final test\n"
        "data.\n\n"
        "Example:\n\n"
        "  otuformer downstream classify calibrate \\\n"
        "      --head runs/d/train/head.pth --checkpoint m.pth \\\n"
        "      --input-images-dir ./images --known-data val.csv \\\n"
        "      --score-method max-softmax --max-known-frr 0.05 \\\n"
        "      --out-dir runs/d/calibration\n\n"
        "Docs:\n"
        f"  {docs_url('downstream-classify')}#calibrate"
    ),
)
def calibrate_command(
    ctx: typer.Context,
    known_data: Path = typer.Option(..., "--known-data", help="Known calibration CSV with 'image' or 'id' and non-empty 'label' from the head's classes.", path_type=Path, rich_help_panel='Input and identity'),
    unknown_data: Path | None = typer.Option(None, "--unknown-data", help="Unknown calibration CSV with 'image' or 'id' and non-empty 'label' outside the modeled classes. Required with --max-unknown-far.", path_type=Path, rich_help_panel='Input and identity'),
    gallery_data: Path | None = typer.Option(None, "--gallery-data", help="Gallery CSV with 'image' or 'id' and non-empty 'label'. Required for gallery-cosine and both.", path_type=Path, rich_help_panel='Input and identity'),
    group_column: str | None = typer.Option(None, "--group-column", help="Specimen or group column. If supplied, every participating selection CSV must contain it with a non-empty value in every row.", rich_help_panel='Input and identity'),
    head: Path = typer.Option(..., "--head", help="Linear-head checkpoint from train.", path_type=Path, rich_help_panel='Feature source'),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", help="OTU-Former SSL or fine-tune checkpoint. Requires --input-images-dir and excludes --embeddings.", path_type=Path, rich_help_panel="Feature source"),
    embeddings: list[Path] | None = typer.Option(None, "--embeddings", help="Feature CSV with unique 'id' and consecutive numeric columns dim_0, dim_1, etc. Repeat to cover all selection IDs. Requires --feature-id.", path_type=Path, rich_help_panel="Feature source"),
    feature_id: str | None = typer.Option(None, "--feature-id", help="Declared feature-space name for CSV mode. Must match the trained head.", rich_help_panel="Feature source"),
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", help="Root image directory. Required with --checkpoint. In this mode every selection CSV needs an 'image' column.", path_type=Path, rich_help_panel="Feature source"),
    feature_branch: str = typer.Option("teacher", "--feature-branch", help="Checkpoint branch to read: the EMA teacher (default) or the student.", case_sensitive=False, rich_help_panel="Feature source"),
    eval_transform: str = typer.Option("center-crop", "--eval-transform", help=_EVAL_TRANSFORM_HELP, case_sensitive=False, rich_help_panel="Feature source"),
    tta_scales: list[int] | None = typer.Option(None, "--tta-scales", help="Additional absolute square input side lengths for equal-mean probability-fused calibration. Applies only to online --checkpoint encoding; the base size is always encoded first, followed by these unique positive patch-compatible sizes in request order. Known/unknown/gallery roles use the same recipe and fused probability scores.", rich_help_panel="Inference"),
    score_method: str = typer.Option(..., "--score-method", help="Score to calibrate: max-softmax, gallery-cosine, or both (joint AND threshold). Supply exactly one rate cap.", case_sensitive=False, rich_help_panel="Calibration"),
    max_known_frr: float | None = typer.Option(None, "--max-known-frr", help="Known-only calibration cap for false rejection (0–1); excludes --unknown-data and --max-unknown-far.", rich_help_panel="Calibration"),
    max_unknown_far: float | None = typer.Option(None, "--max-unknown-far", help="Known+unknown calibration cap for false acceptance (0–1); requires --unknown-data and excludes --max-known-frr.", rich_help_panel="Calibration"),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size. Used for checkpoint encoding.", rich_help_panel="Runtime and reproducibility"),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers. Used for checkpoint image loading.", rich_help_panel="Runtime and reproducibility"),
    device: str = typer.Option("auto", "--device", help=_DEVICE_HELP + " Used for checkpoint encoding.", rich_help_panel="Runtime and reproducibility"),
    seed: int = typer.Option(42, "--seed", help="Random seed.", rich_help_panel="Runtime and reproducibility"),
    deterministic: bool = typer.Option(
        False,
        "--deterministic",
        help=(
            "Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay."
        ),
        rich_help_panel="Runtime and reproducibility",
    ),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory.", path_type=Path, rich_help_panel="Output and safety"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Clear an existing non-empty output directory after preflight. Execution failures leave partial output.", rich_help_panel="Output and safety"),
) -> None:
    from otuformer.cli.downstream_support import run_leaf

    run_leaf(
        ctx,
        "calibrate",
        log_path(out_dir, "calibrate"),
        dict(
            head=head, known_data=known_data, unknown_data=unknown_data,
            score_method=score_method, max_known_frr=max_known_frr,
            max_unknown_far=max_unknown_far, gallery_data=gallery_data,
            checkpoint=checkpoint, embeddings=embeddings, feature_id=feature_id,
            input_images_dir=input_images_dir, feature_branch=feature_branch,
            eval_transform=eval_transform,
            **(({"tta_scales": tta_scales}) if tta_scales else {}),
            batch_size=batch_size,
            num_workers=num_workers, device=device, seed=seed, deterministic=deterministic,
            group_column=group_column, out_dir=out_dir, overwrite=overwrite,
        ),
    )


@app.command(
    "evaluate",
    help=(
        "Compute metrics from saved predictions or rankings; no inference is run.\n"
        "Write ordered metrics CSV/JSON and, when class matrices are available, a normalized confusion.pdf.\n\n"
        "Example:\n\n"
        "  otuformer downstream classify evaluate --predictions runs/d/predict \\\n"
        "      --truth-data test.csv --out-dir runs/d/evaluation\n\n"
        "Docs:\n"
        f"  {docs_url('downstream-classify')}#evaluate"
    ),
)
def evaluate_command(
    ctx: typer.Context,
    predictions: Path = typer.Option(..., "--predictions", help="Saved predictions.csv or ranking.csv, or a run directory containing one. For kNN, pass predictions.csv or its run directory.", path_type=Path, rich_help_panel='Input and identity'),
    truth_data: Path | None = typer.Option(None, "--truth-data", help="Truth CSV with 'image' or 'id' and non-empty 'label'. Required for classification or rejection. IDs must match the predictions exactly.", path_type=Path, rich_help_panel='Input and identity'),
    query_data: Path | None = typer.Option(None, "--query-data", help="Original query CSV with 'image' or 'id' and ground-truth labels. Required with --gallery-data for retrieval or kNN.", path_type=Path, rich_help_panel='Input and identity'),
    gallery_data: Path | None = typer.Option(None, "--gallery-data", help="Original gallery CSV with 'image' or 'id' and labels for scoring. Required with --query-data for retrieval or kNN.", path_type=Path, rich_help_panel='Input and identity'),
    group_column: str | None = typer.Option(None, "--group-column", help="Specimen or group column. If supplied, every participating selection CSV must contain it with a non-empty value in every row.", rich_help_panel='Input and identity'),
    seed: int = typer.Option(42, "--seed", help="Random seed.", rich_help_panel="Runtime and reproducibility"),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory.", path_type=Path, rich_help_panel="Output and safety"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Clear an existing non-empty output directory after preflight. Execution failures leave partial output.", rich_help_panel="Output and safety"),
) -> None:
    from otuformer.cli.downstream_support import run_leaf

    run_leaf(
        ctx,
        "evaluate",
        log_path(out_dir, "evaluate"),
        dict(
            predictions=predictions, truth_data=truth_data,
            query_data=query_data, gallery_data=gallery_data,
            group_column=group_column, seed=seed, out_dir=out_dir,
            overwrite=overwrite,
        ),
    )


__all__ = [
    "app",
    "log_path",
    "train_command",
    "predict_command",
    "retrieve_command",
    "knn_command",
    "calibrate_command",
    "evaluate_command",
    "DOWNSTREAM_SCORE_METHODS",
    "DOWNSTREAM_FEATURE_BRANCHES",
    "EVAL_TRANSFORM_CHOICES",
    "LONG_TAIL_MODES",
]
