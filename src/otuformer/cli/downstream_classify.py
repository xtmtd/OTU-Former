"""``otuformer downstream classify`` - image identification leaves.

This module owns parsing and orchestration only. Task behaviour lives in
``otuformer.downstream.*``; no leaf imports another command's orchestration and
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


def log_path(out_dir: Path, operation: str) -> Path:
    """``<out_dir>/logs/downstream-classify-<operation>.log`` for a leaf."""
    return Path(out_dir) / "logs" / f"{_LOG_PREFIX}-{operation}.log"


# --------------------------------------------------------------- shared cards


def _feature_options() -> list:
    """Options shared by every leaf that consumes a feature source."""
    return [
        typer.Option(
            None,
            "--checkpoint",
            help=(
                "OTU-Former SSL or fine-tune checkpoint; requires "
                "--input-images-dir and is mutually exclusive with --embeddings."
            ),
            path_type=Path,
        ),
        typer.Option(
            None,
            "--embeddings",
            help=(
                "Feature table (id,dim_0,...). Repeat for several files covering "
                "different selections; requires --feature-id."
            ),
            path_type=Path,
        ),
        typer.Option(
            None,
            "--feature-id",
            help=(
                "Declared identity shared by every feature table in this run. Two "
                "equal widths do not prove equal features."
            ),
        ),
        typer.Option(
            None,
            "--input-images-dir",
            help="Image root for checkpoint mode only; CSV feature mode never reads images.",
            path_type=Path,
        ),
        typer.Option(
            "teacher",
            "--feature-branch",
            help="Checkpoint branch to read: the EMA teacher (default) or the student.",
            case_sensitive=False,
        ),
        typer.Option(
            "center-crop",
            "--eval-transform",
            help="Deterministic evaluation preprocessing for checkpoint mode.",
            case_sensitive=False,
        ),
    ]


def _runtime_options() -> list:
    return [
        typer.Option(32, "--batch-size", help="Batch size for checkpoint-mode encoding."),
        typer.Option(4, "--num-workers", help="DataLoader workers in checkpoint mode."),
        typer.Option("auto", "--device", help="Compute device; 'auto' follows the project rule."),
        typer.Option(42, "--seed", help="Random seed recorded with the run."),
        typer.Option(
            None,
            "--group-column",
            help=(
                "Explicit specimen/group column in the participating selections. "
                "Without it, specimen disjointness is recorded as unverified."
            ),
        ),
    ]


def _io_options() -> list:
    return [
        typer.Option(..., "--out-dir", help="Output directory for this operation.", path_type=Path),
        typer.Option(
            False,
            "--overwrite",
            help="Replace an existing output directory after the input-safety check.",
        ),
    ]


def _reject_extra(option: Path | None, images: Path | None, feature_id: str | None) -> None:
    """Placeholder replaced by the CLI-level validation in ``validate_downstream``."""
    return None


# ------------------------------------------------------------------- leaves


@app.command(
    "train",
    help=(
        "Fit one frozen-feature linear head and save it as an independent checkpoint.\n\n"
        "Selects the head by known-validation balanced accuracy (earlier epoch wins an\n"
        "exact tie) and writes per-epoch validation records.\n\n"
        "Example:\n\n"
        "  otuformer downstream classify train --checkpoint m.pth --input-images-dir ./images\n"
        "      --train-data train.csv --val-data val.csv --max-epochs 50 --out-dir runs/d\n"
        "\nDocs:\n"
        f"  {docs_url('downstream-classify')}#train"
    ),
)
def train_command(
    ctx: typer.Context,
    train_data: Path = typer.Option(..., "--train-data", help="Training selection (image or id, label).", path_type=Path),
    val_data: Path = typer.Option(..., "--val-data", help="Known-validation selection covering the training classes.", path_type=Path),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", help="Feature checkpoint (checkpoint mode).", path_type=Path),
    embeddings: list[Path] | None = typer.Option(None, "--embeddings", help="Feature table (id,dim_0,...). Repeat for several files; requires --feature-id.", path_type=Path),
    feature_id: str | None = typer.Option(None, "--feature-id", help="Declared identity shared by every feature table in this run."),
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", help="Image root for checkpoint mode only.", path_type=Path),
    feature_branch: str = typer.Option("teacher", "--feature-branch", help="Checkpoint branch: teacher (default) or student.", case_sensitive=False),
    eval_transform: str = typer.Option("center-crop", "--eval-transform", help="Deterministic evaluation preprocessing.", case_sensitive=False),
    max_epochs: int = typer.Option(50, "--max-epochs", help="Maximum head epochs."),
    learning_rate: float = typer.Option(1e-3, "--learning-rate", help="Learning rate for the linear head."),
    weight_decay: float = typer.Option(1e-4, "--weight-decay", help="Weight decay for the linear head."),
    long_tail: str = typer.Option("none", "--long-tail", help="Loss option: ordinary CE (none) or opt-in cb-drw.", case_sensitive=False),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size for checkpoint-mode encoding."),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers in checkpoint mode."),
    device: str = typer.Option("auto", "--device", help="Compute device; 'auto' follows the project rule."),
    seed: int = typer.Option(42, "--seed", help="Random seed recorded with the run."),
    group_column: str | None = typer.Option(None, "--group-column", help="Explicit specimen/group column in the selections."),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory for this operation.", path_type=Path),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing output directory after the input-safety check."),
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
            long_tail=long_tail, batch_size=batch_size, num_workers=num_workers,
            device=device, seed=seed, group_column=group_column,
            out_dir=out_dir, overwrite=overwrite,
        ),
    )


@app.command(
    "predict",
    help=(
        "Apply a saved head to matching features and optionally reject weak evidence.\n\n"
        "No rejection option means closed-set prediction. One manual threshold enables\n"
        "that score; both enable AND. --calibration applies a saved threshold artifact.\n\n"
        "Example:\n\n"
        "  otuformer downstream classify predict --head runs/d/head.pt --embeddings q.csv\n"
        "      --feature-id f1 --input-data query.csv --out-dir runs/d/predict\n"
        "\nDocs:\n"
        f"  {docs_url('downstream-classify')}#predict"
    ),
)
def predict_command(
    ctx: typer.Context,
    head: Path = typer.Option(..., "--head", help="Linear-head checkpoint from 'train'.", path_type=Path),
    input_data: Path = typer.Option(..., "--input-data", help="Prediction selection (image or id).", path_type=Path),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", help="Feature checkpoint (checkpoint mode).", path_type=Path),
    embeddings: list[Path] | None = typer.Option(None, "--embeddings", help="Feature table (id,dim_0,...). Repeat for several files; requires --feature-id.", path_type=Path),
    feature_id: str | None = typer.Option(None, "--feature-id", help="Declared identity shared by every feature table in this run."),
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", help="Image root for checkpoint mode only.", path_type=Path),
    gallery_data: Path | None = typer.Option(None, "--gallery-data", help="Labeled reference gallery for cosine scoring.", path_type=Path),
    calibration: Path | None = typer.Option(None, "--calibration", help="Saved threshold artifact from 'calibrate'.", path_type=Path),
    reject_max_softmax: float | None = typer.Option(None, "--reject-max-softmax-threshold", help="Manual max-softmax threshold in [0,1]."),
    reject_gallery_cosine: float | None = typer.Option(None, "--reject-gallery-cosine-threshold", help="Manual gallery-cosine threshold in [-1,1]."),
    feature_branch: str = typer.Option("teacher", "--feature-branch", help="Checkpoint branch: teacher (default) or student.", case_sensitive=False),
    eval_transform: str = typer.Option("center-crop", "--eval-transform", help="Deterministic evaluation preprocessing.", case_sensitive=False),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size for checkpoint-mode encoding."),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers in checkpoint mode."),
    device: str = typer.Option("auto", "--device", help="Compute device; 'auto' follows the project rule."),
    seed: int = typer.Option(42, "--seed", help="Random seed recorded with the run."),
    group_column: str | None = typer.Option(None, "--group-column", help="Explicit specimen/group column in the selections."),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory for this operation.", path_type=Path),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing output directory after the input-safety check."),
) -> None:
    from otuformer.cli.downstream_support import run_leaf

    run_leaf(
        ctx,
        "predict",
        log_path(out_dir, "predict"),
        dict(
            head=head, input_data=input_data, checkpoint=checkpoint,
            embeddings=embeddings, feature_id=feature_id,
            input_images_dir=input_images_dir, gallery_data=gallery_data,
            calibration=calibration, reject_max_softmax=reject_max_softmax,
            reject_gallery_cosine=reject_gallery_cosine,
            feature_branch=feature_branch, eval_transform=eval_transform,
            batch_size=batch_size, num_workers=num_workers, device=device,
            seed=seed, group_column=group_column, out_dir=out_dir,
            overwrite=overwrite,
        ),
    )


@app.command(
    "retrieve",
    help=(
        "Rank the gallery by descending cosine similarity for every query.\n\n"
        "Saves a bounded Top-k by default (10); --full-ranking saves the complete\n"
        "ranking. Ties break by stable gallery sample id.\n\n"
        "Docs:\n"
        f"  {docs_url('downstream-classify')}#retrieve"
    ),
)
def retrieve_command(
    ctx: typer.Context,
    gallery_data: Path = typer.Option(..., "--gallery-data", help="Reference gallery selection.", path_type=Path),
    query_data: Path = typer.Option(..., "--query-data", help="Query selection, disjoint from the gallery.", path_type=Path),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", help="Feature checkpoint (checkpoint mode).", path_type=Path),
    embeddings: list[Path] | None = typer.Option(None, "--embeddings", help="Feature table (id,dim_0,...). Repeat for several files; requires --feature-id.", path_type=Path),
    feature_id: str | None = typer.Option(None, "--feature-id", help="Declared identity shared by every feature table in this run."),
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", help="Image root for checkpoint mode only.", path_type=Path),
    top_k: int = typer.Option(10, "--top-k", help="Requested ranking depth; capped to the gallery size."),
    full_ranking: bool = typer.Option(False, "--full-ranking", help="Save the complete ranking instead of a bounded depth."),
    feature_branch: str = typer.Option("teacher", "--feature-branch", help="Checkpoint branch: teacher (default) or student.", case_sensitive=False),
    eval_transform: str = typer.Option("center-crop", "--eval-transform", help="Deterministic evaluation preprocessing.", case_sensitive=False),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size for checkpoint-mode encoding."),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers in checkpoint mode."),
    device: str = typer.Option("auto", "--device", help="Compute device; 'auto' follows the project rule."),
    seed: int = typer.Option(42, "--seed", help="Random seed recorded with the run."),
    group_column: str | None = typer.Option(None, "--group-column", help="Explicit specimen/group column in the selections."),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory for this operation.", path_type=Path),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing output directory after the input-safety check."),
) -> None:
    from otuformer.cli.downstream_support import run_leaf

    run_leaf(
        ctx,
        "retrieve",
        log_path(out_dir, "retrieve"),
        dict(
            gallery_data=gallery_data, query_data=query_data,
            checkpoint=checkpoint, embeddings=embeddings, feature_id=feature_id,
            input_images_dir=input_images_dir, top_k=top_k,
            full_ranking=full_ranking, feature_branch=feature_branch,
            eval_transform=eval_transform, batch_size=batch_size,
            num_workers=num_workers, device=device, seed=seed,
            group_column=group_column, out_dir=out_dir, overwrite=overwrite,
        ),
    )


@app.command(
    "knn",
    help=(
        "Classify queries by equal-vote kNN over the labeled gallery.\n\n"
        "Order classes by vote count, then by the similarity of the closest voting\n"
        "neighbor, then by stable class order. Zero-vote classes are never padded.\n\n"
        "Docs:\n"
        f"  {docs_url('downstream-classify')}#knn"
    ),
)
def knn_command(
    ctx: typer.Context,
    gallery_data: Path = typer.Option(..., "--gallery-data", help="Labeled reference gallery selection.", path_type=Path),
    query_data: Path = typer.Option(..., "--query-data", help="Query selection, disjoint from the gallery.", path_type=Path),
    k: int = typer.Option(..., "--k", help="Requested neighbor count; capped to the gallery size."),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", help="Feature checkpoint (checkpoint mode).", path_type=Path),
    embeddings: list[Path] | None = typer.Option(None, "--embeddings", help="Feature table (id,dim_0,...). Repeat for several files; requires --feature-id.", path_type=Path),
    feature_id: str | None = typer.Option(None, "--feature-id", help="Declared identity shared by every feature table in this run."),
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", help="Image root for checkpoint mode only.", path_type=Path),
    feature_branch: str = typer.Option("teacher", "--feature-branch", help="Checkpoint branch: teacher (default) or student.", case_sensitive=False),
    eval_transform: str = typer.Option("center-crop", "--eval-transform", help="Deterministic evaluation preprocessing.", case_sensitive=False),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size for checkpoint-mode encoding."),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers in checkpoint mode."),
    device: str = typer.Option("auto", "--device", help="Compute device; 'auto' follows the project rule."),
    seed: int = typer.Option(42, "--seed", help="Random seed recorded with the run."),
    group_column: str | None = typer.Option(None, "--group-column", help="Explicit specimen/group column in the selections."),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory for this operation.", path_type=Path),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing output directory after the input-safety check."),
) -> None:
    from otuformer.cli.downstream_support import run_leaf

    run_leaf(
        ctx,
        "knn",
        log_path(out_dir, "knn"),
        dict(
            gallery_data=gallery_data, query_data=query_data, k=k,
            checkpoint=checkpoint, embeddings=embeddings, feature_id=feature_id,
            input_images_dir=input_images_dir, feature_branch=feature_branch,
            eval_transform=eval_transform, batch_size=batch_size,
            num_workers=num_workers, device=device, seed=seed,
            group_column=group_column, out_dir=out_dir, overwrite=overwrite,
        ),
    )


@app.command(
    "calibrate",
    help=(
        "Search one score (or a joint AND pair) for a threshold artifact.\n\n"
        "Known-only calibration caps empirical known false rejection; known+unknown\n"
        "calibration adds a cap on empirical unknown false acceptance. Final test\n"
        "partitions are never used for tuning.\n\n"
        "Docs:\n"
        f"  {docs_url('downstream-classify')}#calibrate"
    ),
)
def calibrate_command(
    ctx: typer.Context,
    head: Path = typer.Option(..., "--head", help="Linear-head checkpoint from 'train'.", path_type=Path),
    known_data: Path = typer.Option(..., "--known-data", help="Known calibration selection.", path_type=Path),
    unknown_data: Path | None = typer.Option(None, "--unknown-data", help="Class-disjoint unknown calibration selection.", path_type=Path),
    score_method: str = typer.Option(..., "--score-method", help="Score to calibrate: max-softmax, gallery-cosine or both.", case_sensitive=False),
    max_known_frr: float | None = typer.Option(None, "--max-known-frr", help="Known-only cap on known false rejection, a fraction in [0,1]."),
    max_unknown_far: float | None = typer.Option(None, "--max-unknown-far", help="Known+unknown cap on unknown false acceptance, a fraction in [0,1]."),
    gallery_data: Path | None = typer.Option(None, "--gallery-data", help="Labeled gallery required for cosine scores.", path_type=Path),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", help="Feature checkpoint (checkpoint mode).", path_type=Path),
    embeddings: list[Path] | None = typer.Option(None, "--embeddings", help="Feature table (id,dim_0,...). Repeat for several files; requires --feature-id.", path_type=Path),
    feature_id: str | None = typer.Option(None, "--feature-id", help="Declared identity shared by every feature table in this run."),
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", help="Image root for checkpoint mode only.", path_type=Path),
    feature_branch: str = typer.Option("teacher", "--feature-branch", help="Checkpoint branch: teacher (default) or student.", case_sensitive=False),
    eval_transform: str = typer.Option("center-crop", "--eval-transform", help="Deterministic evaluation preprocessing.", case_sensitive=False),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size for checkpoint-mode encoding."),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers in checkpoint mode."),
    device: str = typer.Option("auto", "--device", help="Compute device; 'auto' follows the project rule."),
    seed: int = typer.Option(42, "--seed", help="Random seed recorded with the run."),
    group_column: str | None = typer.Option(None, "--group-column", help="Explicit specimen/group column in the selections."),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory for this operation.", path_type=Path),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing output directory after the input-safety check."),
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
            eval_transform=eval_transform, batch_size=batch_size,
            num_workers=num_workers, device=device, seed=seed,
            group_column=group_column, out_dir=out_dir, overwrite=overwrite,
        ),
    )


@app.command(
    "evaluate",
    help=(
        "Score saved evidence against truth without running inference.\n\n"
        "Reads a prediction/evidence artifact plus the matching truth selection and\n"
        "writes task-specific metrics. No model, image or feature input is accepted.\n\n"
        "Docs:\n"
        f"  {docs_url('downstream-classify')}#evaluate"
    ),
)
def evaluate_command(
    ctx: typer.Context,
    predictions: Path = typer.Option(..., "--predictions", help="Saved prediction/evidence artifact from predict, retrieve or knn.", path_type=Path),
    truth_data: Path | None = typer.Option(None, "--truth-data", help="Truth selection for classification or rejection metrics.", path_type=Path),
    query_data: Path | None = typer.Option(None, "--query-data", help="Query selection for retrieval metrics.", path_type=Path),
    gallery_data: Path | None = typer.Option(None, "--gallery-data", help="Pinned gallery selection for retrieval denominators.", path_type=Path),
    group_column: str | None = typer.Option(None, "--group-column", help="Explicit specimen/group column in the truth selections."),
    seed: int = typer.Option(42, "--seed", help="Random seed recorded with the run."),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory for this operation.", path_type=Path),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing output directory after the input-safety check."),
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