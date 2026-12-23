"""``otuformer downstream detect`` - axis-aligned box detection workflow.

Navigation and option parsing only; task behavior lives in
``otuformer.downstream.detect.runtime``. Help and schema export stay light.
"""

from __future__ import annotations

from pathlib import Path

import typer
from typer.core import TyperGroup

from otuformer.cli import docs_url

COMMAND = "downstream detect"


class _DetectGroup(TyperGroup):
    def list_commands(self, ctx):
        commands = super().list_commands(ctx)
        order = {"train": 0, "predict": 1, "evaluate": 2}
        return sorted(commands, key=lambda name: order.get(name, len(order)))


app = typer.Typer(
    help=(
        "Axis-aligned object detection with OTU-Former spatial features.\n\n"
        "  train     fit a detection head with shared controls, EMA and snapshots\n"
        "  predict   publish recoverable boxes and optional overlays\n"
        "  evaluate  score saved predictions offline (no encoder)\n\n"
        "Docs:\n"
        f"  {docs_url('downstream-detect')}"
    ),
    no_args_is_help=True,
    cls=_DetectGroup,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _explicit(ctx: typer.Context) -> frozenset[str]:
    return frozenset(
        name for name in ctx.params
        if getattr(ctx.get_parameter_source(name), "name", "") == "COMMANDLINE"
    )


def _run(operation: str, values: dict, ctx: typer.Context) -> None:
    from otuformer.cli import format_user_command
    from otuformer.downstream.detect import runtime

    explicit = _explicit(ctx)
    command = f"{COMMAND} {operation}"
    try:
        if operation == "train":
            runtime.run_detect_train(
                values, explicit_options=explicit,
                command_line=format_user_command(ctx, values, command),
            )
            status = "complete"
        elif operation == "predict":
            result = runtime.run_detect_predict(
                values, explicit_options=explicit,
                command_line=format_user_command(ctx, values, command),
            )
            status = str(result.get("status", "complete"))
        else:
            result = runtime.run_detect_evaluate(
                values, explicit_options=explicit,
                command_line=format_user_command(ctx, values, command),
            )
            status = str(result.metrics.get("status", "complete"))
    except (ValueError, OSError, FileExistsError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from None
    typer.echo(f"detect {operation}: {status}")
    if status != "complete":
        raise typer.Exit(code=1)


@app.command(
    "train",
    help=(
        "Fit a detection head on explicit train/validation selections and an\n"
        "online checkpoint or compatible fixed spatial source.\n\n"
        "Example:\n\n"
        "  otuformer downstream detect train --checkpoint ssl.pth \\\n"
        "      --input-images-dir images --train-data train.csv \\\n"
        "      --val-data val.csv --coco-instances instances.json \\\n"
        "      --assume-annotations-complete --out-dir runs/detect/train\n"
        "\nDocs:\n"
        f"  {docs_url('downstream-detect')}#train"
    ),
)
def train_command(
    ctx: typer.Context,
    train_data: Path = typer.Option(..., "--train-data", path_type=Path, help="Training selection CSV with relative 'image' references and optional 'id', completeness and metadata columns.", rich_help_panel="Input data"),
    val_data: Path = typer.Option(..., "--val-data", path_type=Path, help="Validation selection CSV using exactly the training category vocabulary and disjoint images/groups.", rich_help_panel="Input data"),
    coco_instances: Path = typer.Option(..., "--coco-instances", path_type=Path, help="COCO instance JSON supplying declared bbox annotations and named categories for both selections.", rich_help_panel="Input data"),
    categories: list[str] | None = typer.Option(None, "--categories", help="Repeatable exact COCO category name defining the fitted class vocabulary; omitted selects every declared category in ID order.", rich_help_panel="Input data"),
    assume_annotations_complete: bool = typer.Option(False, "--assume-annotations-complete", help="Confirm selected-category annotations are complete when rows lack annotation_status=complete; explicit partial/unknown rows still fail.", rich_help_panel="Input data"),
    input_bbox_format: str = typer.Option("xywh", "--input-bbox-format", help="Declared COCO bbox convention: xywh (default), xyxy or auto with ambiguity checks.", rich_help_panel="Input data"),
    group_column: str | None = typer.Option(None, "--group-column", help="Specimen or group CSV column; train/validation groups must be disjoint when supplied.", rich_help_panel="Input data"),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", path_type=Path, help="OTU-Former SSL/checkpoint source. Requires --input-images-dir and excludes --spatial-input.", rich_help_panel="Feature source"),
    spatial_input: Path | None = typer.Option(None, "--spatial-input", path_type=Path, help="Completed compatible per-layer spatial product. Excludes --checkpoint and rejects augmentation or encoder tuning.", rich_help_panel="Feature source"),
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", path_type=Path, help="Original image root. Required with --checkpoint and for online image preparation.", rich_help_panel="Feature source"),
    feature_branch: str = typer.Option("teacher", "--feature-branch", help="Checkpoint branch to read: teacher (default) or student.", rich_help_panel="Feature source"),
    feature_layers: str | None = typer.Option(None, "--feature-layers", help="Ordered complete transformer block paths, e.g. blocks.2,blocks.11. Mutually exclusive with --feature-layer-preset.", rich_help_panel="Feature source"),
    feature_layer_preset: str | None = typer.Option(None, "--feature-layer-preset", help="Spatial source preset: last, last4, or distributed4. Mutually exclusive with --feature-layers.", rich_help_panel="Feature source"),
    feature_norm: str = typer.Option("backbone", "--feature-norm", help="Feature normalization: backbone (default) or none.", rich_help_panel="Feature source"),
    feature_aggregation: str | None = typer.Option(None, "--feature-aggregation", help="Fusion aggregation: per-layer, mean, concat, or weighted-sum; compatibility follows the selected fusion mode.", rich_help_panel="Feature source"),
    feature_fusion: str = typer.Option("single-stage", "--feature-fusion", help="Spatial fusion mode: single-stage (default), same-grid, or multi-scale.", rich_help_panel="Feature source"),
    extract_size: str = typer.Option("auto", "--extract-size", help="Network input side or auto; must be accepted by the native patch-grid validator.", rich_help_panel="Feature source"),
    detection_level_policy: str = typer.Option("selected", "--detection-level-policy", help="Detection level reading: all levels, selected stages (default), or budget with deterministic pooling.", rich_help_panel="Detection model"),
    detection_levels: list[int] | None = typer.Option(None, "--detection-levels", help="Repeatable ordered stage indices; active only with --detection-level-policy selected.", rich_help_panel="Detection model"),
    detection_token_budget: int = typer.Option(4096, "--detection-token-budget", help="Total spatial-position budget across selected levels; active only with --detection-level-policy budget.", rich_help_panel="Detection model"),
    num_queries: int = typer.Option(300, "--num-queries", help="One-to-one query capacity; training one-to-many capacity is fixed at 1500.", rich_help_panel="Detection model"),
    learn_query_content: bool = typer.Option(True, "--learn-query-content/--no-learn-query-content", help="Learn query content banks (default) or use selected candidate memory activations as detached content.", rich_help_panel="Detection model"),
    learning_rate: float = typer.Option(1e-4, "--learning-rate", help="AdamW learning rate for the detection head and fusion; finite and positive.", rich_help_panel="Optimization"),
    weight_decay: float = typer.Option(1e-4, "--weight-decay", help="AdamW weight decay; finite and nonnegative.", rich_help_panel="Optimization"),
    max_epochs: int = typer.Option(50, "--max-epochs", help="Total training epochs including completed epochs on resume; positive.", rich_help_panel="Optimization"),
    lr_schedule: str = typer.Option("constant", "--lr-schedule", help="Shared LR schedule: constant (default) or warmup-cosine.", rich_help_panel="Optimization"),
    warmup_epochs: float = typer.Option(0.0, "--warmup-epochs", help="Linear warmup length as a finite fractional epoch count; active only with --lr-schedule cosine.", rich_help_panel="Optimization"),
    trainable_blocks: int = typer.Option(0, "--trainable-blocks", help="Tune the last N complete blocks ending at the last consumed source block; 0 freezes the encoder and requires an online checkpoint for positive values.", rich_help_panel="Optimization"),
    backbone_learning_rate: float | None = typer.Option(None, "--backbone-learning-rate", help="AdamW learning rate for tuned backbone blocks; defaults to one tenth of --learning-rate and requires positive --trainable-blocks.", rich_help_panel="Optimization"),
    select_by: str = typer.Option("ap", "--select-by", help="Validation selection metric: ap (default) or ap50 using fixed EMA decoding and official COCO bbox AP.", rich_help_panel="Optimization"),
    early_stopping_patience: int | None = typer.Option(None, "--early-stopping-patience", help="Stop after this many consecutive non-improving validation epochs; omit to disable.", rich_help_panel="Optimization"),
    save_every_epochs: int = typer.Option(10, "--save-every-epochs", help="Periodic snapshot interval in epochs; paired live/EMA snapshots also save every completion.", rich_help_panel="Optimization"),
    augmentation: str = typer.Option("none", "--augmentation", help="Training image augmentation: none (default) or conservative with detection-order flips and photometric factors; requires online checkpoint.", rich_help_panel="Optimization"),
    long_tail: str = typer.Option("none", "--long-tail", help="Long-tail loss weighting: none (default) or cb-drw applied to matched positive VFL terms.", rich_help_panel="Optimization"),
    drw_start_fraction: float = typer.Option(0.2, "--drw-start-fraction", help="Fraction of planned updates before the CB-DRW ramp; requires --long-tail cb-drw.", rich_help_panel="Optimization"),
    drw_ramp_fraction: float = typer.Option(0.1, "--drw-ramp-fraction", help="Fraction of planned updates for the CB-DRW ramp; requires --long-tail cb-drw.", rich_help_panel="Optimization"),
    batch_size: int = typer.Option(32, "--batch-size", help="Training batch size in images; positive.", rich_help_panel="Runtime and reproducibility"),
    num_workers: int = typer.Option(4, "--num-workers", help="Image preparation workers; nonnegative.", rich_help_panel="Runtime and reproducibility"),
    device: str = typer.Option("auto", "--device", help="Device request: auto | cpu | cuda | mps. Detection fitting currently requires a resolved CPU device.", rich_help_panel="Runtime and reproducibility"),
    seed: int = typer.Option(42, "--seed", help="Nonnegative random seed for initialization, ordering, denoising and augmentation.", rich_help_panel="Runtime and reproducibility"),
    cpus: int = typer.Option(8, "--cpus", help="CPU thread budget for numerical operations; separate from image workers.", rich_help_panel="Runtime and reproducibility"),
    resume: Path | None = typer.Option(None, "--resume", path_type=Path, help="Detection training snapshot to continue; matching source/data/settings are required and --overwrite is incompatible.", rich_help_panel="Output and safety"),
    out_dir: Path = typer.Option(..., "--out-dir", path_type=Path, help="Output directory for head, snapshots, history, logs and curves.", rich_help_panel="Output and safety"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Clear an existing non-empty output directory after preflight; incompatible with --resume.", rich_help_panel="Output and safety"),
) -> None:
    _run("train", dict(
        train_data=train_data, val_data=val_data, coco_instances=coco_instances,
        categories=tuple(categories or ()), assume_annotations_complete=assume_annotations_complete,
        input_bbox_format=input_bbox_format, group_column=group_column,
        checkpoint=checkpoint, spatial_input=spatial_input, input_images_dir=input_images_dir,
        feature_branch=feature_branch, feature_layers=feature_layers,
        feature_layer_preset=feature_layer_preset, feature_norm=feature_norm,
        feature_aggregation=feature_aggregation, feature_fusion=feature_fusion,
        extract_size=extract_size, detection_level_policy=detection_level_policy,
        detection_levels=None if detection_levels is None else tuple(detection_levels),
        detection_token_budget=detection_token_budget, num_queries=num_queries,
        learn_query_content=learn_query_content, learning_rate=learning_rate,
        weight_decay=weight_decay, max_epochs=max_epochs, lr_schedule=lr_schedule,
        warmup_epochs=warmup_epochs, trainable_blocks=trainable_blocks,
        backbone_learning_rate=backbone_learning_rate, select_by=select_by,
        early_stopping_patience=early_stopping_patience, save_every_epochs=save_every_epochs,
        resume=resume, augmentation=augmentation, long_tail=long_tail,
        drw_start_fraction=drw_start_fraction, drw_ramp_fraction=drw_ramp_fraction,
        batch_size=batch_size, num_workers=num_workers, device=device, seed=seed,
        cpus=cpus, out_dir=out_dir, overwrite=overwrite,
    ), ctx)


@app.command(
    "predict",
    help=(
        "Publish recoverable axis-aligned detections with optional per-scale TTA,\n"
        "category filtering and overlays.\n\n"
        "Example:\n\n"
        "  otuformer downstream detect predict --head runs/detect/train/head.pth \\\n"
        "      --checkpoint ssl.pth --input-images-dir images \\\n"
        "      --input-data test.csv --out-dir runs/detect/predict\n"
        "\nDocs:\n"
        f"  {docs_url('downstream-detect')}#predict"
    ),
)
def predict_command(
    ctx: typer.Context,
    head: Path = typer.Option(..., "--head", path_type=Path, help="Fitted detection head.pth; its recipe, categories, feature contract and fusion binding are enforced.", rich_help_panel="Input data"),
    input_data: Path | None = typer.Option(None, "--input-data", path_type=Path, help="Optional prediction selection CSV with relative 'image' references; omitted scans --input-images-dir in sorted relative order.", rich_help_panel="Input data"),
    categories: list[str] | None = typer.Option(None, "--categories", help="Repeatable exact trained category name applied after the global cap and score floor without replenishment.", rich_help_panel="Input data"),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", path_type=Path, help="Matching online checkpoint source; requires --input-images-dir and excludes --spatial-input.", rich_help_panel="Feature source"),
    spatial_input: Path | None = typer.Option(None, "--spatial-input", path_type=Path, help="Compatible fixed spatial product for single-view prediction; excludes TTA and tuned heads.", rich_help_panel="Feature source"),
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", path_type=Path, help="Root of original prediction images.", rich_help_panel="Feature source"),
    feature_branch: str = typer.Option("teacher", "--feature-branch", help="Checkpoint branch to read; omitted/inherited values must match the fitted head contract.", rich_help_panel="Feature source"),
    feature_layers: str | None = typer.Option(None, "--feature-layers", help="Ordered complete transformer block paths; must match the fitted head contract when supplied.", rich_help_panel="Feature source"),
    feature_layer_preset: str | None = typer.Option(None, "--feature-layer-preset", help="Spatial source preset; must match the fitted head contract when supplied.", rich_help_panel="Feature source"),
    feature_norm: str = typer.Option("backbone", "--feature-norm", help="Feature normalization: backbone (default) or none; must match the fitted head when supplied.", rich_help_panel="Feature source"),
    feature_aggregation: str | None = typer.Option(None, "--feature-aggregation", help="Fusion aggregation override; must resolve to the fitted head fusion recipe when supplied.", rich_help_panel="Feature source"),
    feature_fusion: str = typer.Option("single-stage", "--feature-fusion", help="Fusion mode override; must resolve to the fitted head fusion recipe when supplied.", rich_help_panel="Feature source"),
    tta_scales: list[int] | None = typer.Option(None, "--tta-scales", help="Repeatable extra native-patch side lengths for serial multi-scale TTA; duplicates and base size are rejected.", rich_help_panel="Prediction"),
    min_score: float = typer.Option(0.001, "--min-score", help="Inclusive persistence score floor in [0,1]; default 0.001.", rich_help_panel="Prediction"),
    max_detections: int = typer.Option(100, "--max-detections", help="Final per-image output cap applied before the category filter; positive integer.", rich_help_panel="Prediction"),
    nms_iou: float = typer.Option(0.5, "--nms-iou", help="Class-aware hard NMS IoU threshold in [0,1] for multi-scale TTA only.", rich_help_panel="Prediction"),
    save_overlay: str = typer.Option("none", "--save-overlay", help="Overlay export: none (default) or color source-coordinate boxes using original RGB.", rich_help_panel="Prediction"),
    output_bbox_format: str = typer.Option("xywh", "--output-bbox-format", help="Display box format in detections.csv: xywh (default) or xyxy; canonical COCO output stays xywh.", rich_help_panel="Prediction"),
    device: str = typer.Option("auto", "--device", help="Device request: auto | cpu | cuda | mps. Online detection prediction currently requires resolved CPU.", rich_help_panel="Runtime and reproducibility"),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size recorded for API compatibility; prediction processes images serially.", rich_help_panel="Runtime and reproducibility"),
    num_workers: int = typer.Option(4, "--num-workers", help="Image preparation workers for online feature views; nonnegative.", rich_help_panel="Runtime and reproducibility"),
    cpus: int = typer.Option(8, "--cpus", help="CPU thread budget for numerical operations; positive.", rich_help_panel="Runtime and reproducibility"),
    seed: int = typer.Option(42, "--seed", help="Nonnegative seed recorded for reproducible provenance.", rich_help_panel="Runtime and reproducibility"),
    resume: bool = typer.Option(False, "--resume", help="Continue the same prediction request in --out-dir, reusing healthy numeric units; incompatible with --overwrite.", rich_help_panel="Output and safety"),
    out_dir: Path = typer.Option(..., "--out-dir", path_type=Path, help="Prediction product directory for numeric units, CSV/COCO exports, manifest and overlays.", rich_help_panel="Output and safety"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Clear an existing non-empty output directory after preflight; incompatible with --resume.", rich_help_panel="Output and safety"),
) -> None:
    _run("predict", dict(
        head=head, input_data=input_data, categories=tuple(categories or ()),
        checkpoint=checkpoint, spatial_input=spatial_input,
        input_images_dir=input_images_dir, feature_branch=feature_branch,
        feature_layers=feature_layers, feature_layer_preset=feature_layer_preset,
        feature_norm=feature_norm, feature_aggregation=feature_aggregation,
        feature_fusion=feature_fusion, tta_scales=tuple(tta_scales or ()),
        min_score=min_score, max_detections=max_detections, nms_iou=nms_iou,
        save_overlay=save_overlay, output_bbox_format=output_bbox_format,
        device=device, batch_size=batch_size, num_workers=num_workers,
        cpus=cpus, seed=seed, resume=resume, out_dir=out_dir, overwrite=overwrite,
    ), ctx)


@app.command(
    "evaluate",
    help=(
        "Score a saved detection prediction product offline against exact truth\n"
        "without loading an encoder.\n\n"
        "Example:\n\n"
        "  otuformer downstream detect evaluate \\\n"
        "      --predictions runs/detect/predict --truth-data test.csv \\\n"
        "      --coco-instances instances.json --assume-annotations-complete \\\n"
        "      --out-dir runs/detect/evaluate\n"
        "\nDocs:\n"
        f"  {docs_url('downstream-detect')}#evaluate"
    ),
)
def evaluate_command(
    ctx: typer.Context,
    predictions: Path = typer.Option(..., "--predictions", path_type=Path, help="Saved detection prediction product directory; no encoder or spatial source is opened.", rich_help_panel="Evaluation and reporting"),
    truth_data: Path = typer.Option(..., "--truth-data", path_type=Path, help="Truth selection CSV naming the exact ordered evaluation images.", rich_help_panel="Evaluation and reporting"),
    coco_instances: Path = typer.Option(..., "--coco-instances", path_type=Path, help="COCO instance JSON supplying declared bbox truth and categories for the selected truth rows.", rich_help_panel="Evaluation and reporting"),
    categories: list[str] | None = typer.Option(None, "--categories", help="Repeatable exact fitted category name; must match the saved product category vocabulary.", rich_help_panel="Evaluation and reporting"),
    assume_annotations_complete: bool = typer.Option(False, "--assume-annotations-complete", help="Confirm selected-category annotations are complete when rows lack annotation_status=complete; explicit partial/unknown rows still fail.", rich_help_panel="Evaluation and reporting"),
    input_bbox_format: str = typer.Option("xywh", "--input-bbox-format", help="Declared COCO bbox convention: xywh (default), xyxy or auto.", rich_help_panel="Evaluation and reporting"),
    score_threshold: float = typer.Option(0.5, "--score-threshold", help="Diagnostic operating-point score threshold in [0,1]; never changes official COCO AP or selects a threshold.", rich_help_panel="Evaluation and reporting"),
    iou_threshold: float = typer.Option(0.5, "--iou-threshold", help="Diagnostic operating-point IoU threshold in [0,1]; official AP uses COCO 0.50:0.95.", rich_help_panel="Evaluation and reporting"),
    max_detections: int = typer.Option(100, "--max-detections", help="Diagnostic per-image detection cap after score filtering; positive integer.", rich_help_panel="Evaluation and reporting"),
    max_dets: list[int] | None = typer.Option(None, "--max-dets", help="Repeatable official COCO maxDets, three ascending positive integers; omitted defaults to 1,10,100.", rich_help_panel="Evaluation and reporting"),
    cpus: int = typer.Option(8, "--cpus", help="CPU thread budget for numerical operations; positive.", rich_help_panel="Runtime and reproducibility"),
    out_dir: Path = typer.Option(..., "--out-dir", path_type=Path, help="Evaluation report directory, separate from the prediction product.", rich_help_panel="Output and safety"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Clear an existing non-empty output directory after preflight.", rich_help_panel="Output and safety"),
) -> None:
    _run("evaluate", dict(
        predictions=predictions, truth_data=truth_data, coco_instances=coco_instances,
        categories=tuple(categories or ()), assume_annotations_complete=assume_annotations_complete,
        input_bbox_format=input_bbox_format, score_threshold=score_threshold,
        iou_threshold=iou_threshold, max_detections=max_detections,
        max_dets=None if max_dets is None else tuple(max_dets),
        cpus=cpus, out_dir=out_dir, overwrite=overwrite,
    ), ctx)
