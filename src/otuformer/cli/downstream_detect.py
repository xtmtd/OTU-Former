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

_SOURCE_OPTIONS = dict(
    checkpoint=typer.Option(
        None,
        "--checkpoint",
        path_type=Path,
        help=(
            "OTU-Former SSL checkpoint used for online spatial encoding. Requires "
            "--input-images-dir and excludes --spatial-input."
        ),
        rich_help_panel="Feature source",
    ),
    spatial_input=typer.Option(
        None,
        "--spatial-input",
        path_type=Path,
        help=(
            "Completed spatial-feature product; excludes --checkpoint. Cached views "
            "must match the requested features; augmentation, encoder tuning and "
            "multi-scale TTA are rejected."
        ),
        rich_help_panel="Feature source",
    ),
    feature_branch=typer.Option(
        "teacher",
        "--feature-branch",
        help=(
            "SSL branch: teacher (EMA teacher) | student. Prediction inherits the fitted "
            "head branch when omitted; explicit values must match."
        ),
        rich_help_panel="Feature source",
    ),
    feature_layers=typer.Option(
        None,
        "--feature-layers",
        help=(
            "Ordered complete transformer block paths, e.g. blocks.2,blocks.11. "
            "Mutually exclusive with --feature-layer-preset. Omitted: last block "
            "for train, fitted head layers for prediction."
        ),
        rich_help_panel="Feature source",
    ),
    feature_layer_preset=typer.Option(
        None,
        "--feature-layer-preset",
        help=(
            "Spatial source preset: last | last4 | distributed4. Mutually exclusive "
            "with --feature-layers; omitted defaults to last for train and inherits "
            "the fitted selector for prediction; explicit conflicts fail."
        ),
        rich_help_panel="Feature source",
    ),
    feature_norm=typer.Option(
        "backbone",
        "--feature-norm",
        help=(
            "Feature normalization: backbone (checkpoint final norm) | none. Prediction "
            "inherits the fitted head setting when omitted; explicit values must match."
        ),
        rich_help_panel="Feature source",
    ),
    feature_aggregation=typer.Option(
        None,
        "--feature-aggregation",
        help=(
            "Spatial fusion aggregation: per-layer, mean, concat, or weighted-sum; "
            "compatibility follows the selected fusion mode. Prediction inherits "
            "the fitted recipe when omitted; explicit conflicts fail."
        ),
        rich_help_panel="Feature source",
    ),
    feature_fusion=typer.Option(
        "single-stage",
        "--feature-fusion",
        help=(
            "Spatial fusion mode: single-stage (aggregate layers once), same-grid "
            "(progressive fusion at the original patch grid), or multi-scale "
            "(progressive fusion on bounded scales). Prediction inherits the fitted "
            "recipe when omitted; explicit conflicts fail."
        ),
        rich_help_panel="Feature source",
    ),
)

_PREDICT_SOURCE_OPTIONS = {
    **_SOURCE_OPTIONS,
    "feature_fusion": typer.Option(
        None,
        "--feature-fusion",
        help=(
            "Spatial fusion mode: single-stage (aggregate layers once), same-grid "
            "(progressive fusion at the original patch grid), or multi-scale "
            "(progressive fusion on bounded scales). Prediction inherits the fitted "
            "recipe when omitted; explicit conflicts fail."
        ),
        rich_help_panel="Feature source",
    ),
}

_DEVICE_CHOICES = "Device: auto | cpu | cuda | mps."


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
    command_line = format_user_command(ctx, values, command)
    try:
        if operation == "train":
            request = dict(values)
            raw_content = request.get("learn_query_content", "true")
            if isinstance(raw_content, str):
                from otuformer.cli.constraints import validate_bool_literal

                request["learn_query_content"] = validate_bool_literal(
                    "learn-query-content", raw_content
                )
            runtime.run_detect_train(
                request, explicit_options=explicit,
                command_line=command_line,
            )
            status = "complete"
        elif operation == "predict":
            result = runtime.run_detect_predict(
                values, explicit_options=explicit,
                command_line=command_line,
            )
            status = str(result.get("status", "complete"))
        else:
            result = runtime.run_detect_evaluate(
                values, explicit_options=explicit,
                command_line=command_line,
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
    train_data: Path = typer.Option(
        ..., "--train-data", path_type=Path,
        help="Training selection CSV. Required column: image (relative path); optional id, annotation_status, confirmed_empty, coco_image_id and metadata columns.",
        rich_help_panel='Input and identity',
    ),
    val_data: Path = typer.Option(
        ..., "--val-data", path_type=Path,
        help="Validation selection CSV with the same required columns; must use the training category vocabulary and disjoint images/groups.",
        rich_help_panel='Input and identity',
    ),
    coco_instances: Path = typer.Option(
        ..., "--coco-instances", path_type=Path,
        help="COCO instance JSON supplying declared bbox truth and named categories for the selected rows.",
        rich_help_panel='Input and identity',
    ),
    categories: list[str] | None = typer.Option(
        None, "--categories",
        help="Repeatable exact COCO category name defining the fitted class order; omitted selects every named category in COCO ID order.",
        rich_help_panel='Input and identity',
    ),
    assume_annotations_complete: bool = typer.Option(
        False, "--assume-annotations-complete",
        help="Confirm selected-category annotations are complete for rows without annotation_status. CSV annotation_status=complete is read automatically; explicit partial/unknown rows fail.",
        rich_help_panel='Input and identity',
    ),
    input_bbox_format: str = typer.Option(
        "xywh", "--input-bbox-format",
        help="COCO box format: xywh (x,y,width,height) | xyxy (corner coordinates) | auto (requires one uniquely valid interpretation across selected boxes; ambiguous boxes fail).",
        rich_help_panel='Input and identity',
    ),
    group_column: str | None = typer.Option(
        None, "--group-column",
        help="Non-empty specimen or group CSV column; train and validation groups must be disjoint when supplied.",
        rich_help_panel='Input and identity',
    ),
    checkpoint: Path | None = _SOURCE_OPTIONS["checkpoint"],
    spatial_input: Path | None = _SOURCE_OPTIONS["spatial_input"],
    input_images_dir: Path | None = typer.Option(
        None, "--input-images-dir", path_type=Path,
        help="Root of the original images. Required with --checkpoint and for online image preparation.",
        rich_help_panel="Feature source",
    ),
    feature_branch: str = _SOURCE_OPTIONS["feature_branch"],
    feature_layers: str | None = _SOURCE_OPTIONS["feature_layers"],
    feature_layer_preset: str | None = _SOURCE_OPTIONS["feature_layer_preset"],
    feature_norm: str = _SOURCE_OPTIONS["feature_norm"],
    feature_aggregation: str | None = _SOURCE_OPTIONS["feature_aggregation"],
    feature_fusion: str = _SOURCE_OPTIONS["feature_fusion"],
    extract_size: str = typer.Option(
        "auto", "--extract-size",
        help="Network side: auto (checkpoint training size) or a positive patch-compatible integer.",
        rich_help_panel="Feature source",
    ),
    detection_level_policy: str = typer.Option(
        "selected", "--detection-level-policy",
        help="Detection level policy: all reads every fused level; selected uses --detection-levels; budget pools levels within --detection-token-budget.",
        rich_help_panel='Model',
    ),
    detection_levels: list[int] | None = typer.Option(
        None, "--detection-levels",
        help="Repeatable ordered stage indices; active only with --detection-level-policy selected.",
        rich_help_panel='Model',
    ),
    detection_token_budget: int = typer.Option(
        4096, "--detection-token-budget",
        help="Total spatial-position budget across selected levels; active only with --detection-level-policy budget.",
        rich_help_panel='Model',
    ),
    one_to_one_queries: int = typer.Option(
        300, "--one-to-one-queries",
        help="One-to-one query capacity of the fitted head and prediction decoder.",
        rich_help_panel='Model',
    ),
    one_to_many_queries: int = typer.Option(
        0, "--one-to-many-queries",
        help="Training-only one-to-many query capacity; 0 disables the one-to-many branch.",
        rich_help_panel='Model',
    ),
    num_denoising: int = typer.Option(
        100, "--num-denoising",
        help="Contrastive denoising query budget; 0 disables CDN construction and loss.",
        rich_help_panel='Model',
    ),
    rpe_hidden_dim: int = typer.Option(
        224, "--rpe-hidden-dim",
        help="Hidden width of the x/y RPE MLPs in every decoder layer; must be positive.",
        rich_help_panel='Model',
    ),
    learn_query_content: str = typer.Option(
        "true", "--learn-query-content",
        help="Query content source: true uses learned query banks; false uses detached selected candidate memory activations.",
        rich_help_panel='Model',
    ),
    learning_rate: float = typer.Option(
        1e-4, "--learning-rate",
        help="AdamW learning rate for the detection head and active fusion; tuned backbone blocks use --backbone-learning-rate.",
        rich_help_panel="Optimization",
    ),
    weight_decay: float = typer.Option(
        1e-4, "--weight-decay",
        help="AdamW weight decay for the detection head, active fusion and tuned backbone blocks.",
        rich_help_panel="Optimization",
    ),
    max_epochs: int = typer.Option(
        50, "--max-epochs",
        help="Total training epochs, including completed epochs on resume; must be positive.",
        rich_help_panel="Optimization",
    ),
    lr_schedule: str = typer.Option(
        "constant", "--lr-schedule",
        help="Learning-rate schedule: constant (hold the initial rate) | warmup-cosine (linear 0.1x warmup then cosine decay); cosine is accepted as an alias. A resumed run keeps its saved mode.",
        rich_help_panel="Optimization",
    ),
    warmup_epochs: float = typer.Option(
        0.0, "--warmup-epochs",
        help="Warmup length in epochs; finite, non-negative and fractional. Active only with --lr-schedule warmup-cosine (or cosine). Omitted resolves to 3 with warmup-cosine and 0 with constant; explicit 0 disables warmup. An explicit nonzero value is rejected with constant; a resumed run keeps its saved warmup.",
        rich_help_panel="Optimization",
    ),
    trainable_blocks: int = typer.Option(
        0, "--trainable-blocks",
        help="Tune the last N complete blocks ending at the last consumed source block; 0 freezes the encoder. Positive values require an online checkpoint.",
        rich_help_panel="Optimization",
    ),
    backbone_learning_rate: float | None = typer.Option(
        None, "--backbone-learning-rate",
        help="AdamW learning rate for tuned backbone blocks; omitted defaults to one tenth of --learning-rate. Requires positive --trainable-blocks.",
        rich_help_panel="Optimization",
    ),
    long_tail: str = typer.Option(
        "none", "--long-tail",
        help="Long-tail loss weighting: none | cb-drw. cb-drw applies class-balanced deferred reweighting to matched positive VFL terms.",
        rich_help_panel="Optimization",
    ),
    drw_start_fraction: float = typer.Option(
        0.2, "--drw-start-fraction",
        help="Fraction of planned optimizer updates before the CB-DRW ramp; requires --long-tail cb-drw. Both fractions must lie in [0,1] and sum to at most 1.",
        rich_help_panel="Optimization",
    ),
    drw_ramp_fraction: float = typer.Option(
        0.1, "--drw-ramp-fraction",
        help="Fraction of planned optimizer updates for the CB-DRW ramp; 0 applies full weights at the start. Requires --long-tail cb-drw.",
        rich_help_panel="Optimization",
    ),
    augmentation: str = typer.Option(
        "none", "--augmentation",
        help="Training image augmentation: none | conservative. conservative applies detection-order flips and photometric jitter; requires an online checkpoint.",
        rich_help_panel="Augmentation",
    ),
    select_by: str = typer.Option(
        "ap", "--select-by",
        help="Best-epoch validation metric on fixed EMA decoding: ap (official COCO AP@[0.50:0.95]) | ap50 (AP50). Validation uses score floor 0, cap 100 and no NMS.",
        rich_help_panel="Validation and checkpoints",
    ),
    early_stopping_patience: int | None = typer.Option(
        None, "--early-stopping-patience",
        help="Stop after this many consecutive non-improving validation epochs; omit to disable. Must be positive.",
        rich_help_panel="Validation and checkpoints",
    ),
    save_every_epochs: int = typer.Option(
        10, "--save-every-epochs",
        help="Save a periodic snapshot every N epochs; the paired latest/EMA snapshot still updates every completed epoch.",
        rich_help_panel="Validation and checkpoints",
    ),
    batch_size: int = typer.Option(
        4, "--batch-size",
        help="Batch size for head updates and online spatial encoding; must be positive. Combined one-to-many/CDN queries (when enabled) make memory scale with batch size; lower it if the device runs out of memory.",
        rich_help_panel="Runtime and reproducibility",
    ),
    num_workers: int = typer.Option(
        4, "--num-workers",
        help="DataLoader workers for online image loading and preparation; 0 loads on the caller. Cached spatial inputs need no workers.",
        rich_help_panel="Runtime and reproducibility",
    ),
    device: str = typer.Option(
        "auto", "--device",
        help=f"{_DEVICE_CHOICES} Used for online spatial encoding and fitting. auto prefers CUDA, then MPS, then CPU; unavailable explicit devices fail.",
        rich_help_panel="Runtime and reproducibility",
    ),
    seed: int = typer.Option(
        42, "--seed",
        help="Random seed for initialization, ordering, denoising and augmentation. Must be nonnegative.",
        rich_help_panel="Runtime and reproducibility",
    ),
    deterministic: bool = typer.Option(
        False,
        "--deterministic",
        help=(
            "Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay."
        ),
        rich_help_panel="Runtime and reproducibility",
    ),
    cpus: int = typer.Option(
        8, "--cpus",
        help="CPU threads for PyTorch and numerical operations; separate from image workers.",
        rich_help_panel="Runtime and reproducibility",
    ),
    out_dir: Path = typer.Option(
        ..., "--out-dir", path_type=Path,
        help="Directory for the trained head, snapshots, logs and curves.",
        rich_help_panel="Output and safety",
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite",
        help="Clear an existing non-empty output directory after preflight. Incompatible with --resume; execution failures leave partial output.",
        rich_help_panel="Output and safety",
    ),
    resume: Path | None = typer.Option(
        None, "--resume", path_type=Path,
        help="Detection training snapshot to resume. Resupply matching inputs; only the same run's current paired snapshot in its output directory can resume in place. Incompatible with --overwrite.",
        rich_help_panel="Output and safety",
    ),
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
        detection_token_budget=detection_token_budget,
        one_to_one_queries=one_to_one_queries,
        one_to_many_queries=one_to_many_queries, num_denoising=num_denoising,
        rpe_hidden_dim=rpe_hidden_dim,
        learn_query_content=learn_query_content, learning_rate=learning_rate,
        weight_decay=weight_decay, max_epochs=max_epochs, lr_schedule=lr_schedule,
        warmup_epochs=warmup_epochs, trainable_blocks=trainable_blocks,
        backbone_learning_rate=backbone_learning_rate, select_by=select_by,
        early_stopping_patience=early_stopping_patience, save_every_epochs=save_every_epochs,
        resume=resume, augmentation=augmentation, long_tail=long_tail,
        drw_start_fraction=drw_start_fraction, drw_ramp_fraction=drw_ramp_fraction,
        batch_size=batch_size, num_workers=num_workers, device=device, seed=seed, deterministic=deterministic,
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
    head: Path = typer.Option(
        ..., "--head", path_type=Path,
        help="Fitted detection head.pth. Its recipe, categories, feature contract and fusion binding are enforced.",
        rich_help_panel='Input and identity',
    ),
    input_data: Path | None = typer.Option(
        None, "--input-data", path_type=Path,
        help="Optional prediction selection CSV. Required column: image (path relative to --input-images-dir); optional id and metadata columns. Omitted: all images in --input-images-dir in sorted relative order.",
        rich_help_panel='Input and identity',
    ),
    categories: list[str] | None = typer.Option(
        None, "--categories",
        help="Repeatable exact trained category name applied after the global cap and score floor without replenishment; omitted keeps all fitted classes.",
        rich_help_panel='Input and identity',
    ),
    checkpoint: Path | None = _PREDICT_SOURCE_OPTIONS["checkpoint"],
    spatial_input: Path | None = _PREDICT_SOURCE_OPTIONS["spatial_input"],
    input_images_dir: Path | None = typer.Option(
        None, "--input-images-dir", path_type=Path,
        help="Root directory of prediction images; required to load the image inventory, online encoding and RGB overlays.",
        rich_help_panel="Feature source",
    ),
    feature_branch: str = _PREDICT_SOURCE_OPTIONS["feature_branch"],
    feature_layers: str | None = _PREDICT_SOURCE_OPTIONS["feature_layers"],
    feature_layer_preset: str | None = _PREDICT_SOURCE_OPTIONS["feature_layer_preset"],
    feature_norm: str = _PREDICT_SOURCE_OPTIONS["feature_norm"],
    feature_aggregation: str | None = _PREDICT_SOURCE_OPTIONS["feature_aggregation"],
    feature_fusion: str | None = _PREDICT_SOURCE_OPTIONS["feature_fusion"],
    tta_scales: list[int] | None = typer.Option(
        None, "--tta-scales",
        help="Repeatable extra native-patch side lengths for serial multi-scale TTA; the fitted base size is always included, while duplicates and base size are rejected. Requires --checkpoint.",
        rich_help_panel='Inference',
    ),
    min_score: float = typer.Option(
        0.001, "--min-score",
        help="Inclusive score floor in [0,1] applied after source clipping; boxes below it are dropped.",
        rich_help_panel='Inference',
    ),
    max_detections: int = typer.Option(
        100, "--max-detections",
        help="Per-image output cap applied before category filtering; must be a positive integer.",
        rich_help_panel='Inference',
    ),
    nms_iou: float = typer.Option(
        0.5, "--nms-iou",
        help="Class-aware hard NMS IoU threshold in [0,1] for multi-scale TTA; rejected when TTA is not requested.",
        rich_help_panel='Inference',
    ),
    device: str = typer.Option(
        "auto", "--device",
        help=f"{_DEVICE_CHOICES} Used for online spatial encoding and head inference. auto prefers CUDA, then MPS, then CPU; unavailable explicit devices fail.",
        rich_help_panel="Runtime and reproducibility",
    ),
    batch_size: int = typer.Option(
        4, "--batch-size",
        help="Batch size recorded for provenance; prediction processes images serially; must be positive.",
        rich_help_panel="Runtime and reproducibility",
    ),
    num_workers: int = typer.Option(
        4, "--num-workers",
        help="DataLoader workers for online image loading and preparation; 0 loads on the caller. Cached spatial inputs need no workers.",
        rich_help_panel="Runtime and reproducibility",
    ),
    cpus: int = typer.Option(
        8, "--cpus",
        help="CPU threads for PyTorch and numerical operations; separate from image workers.",
        rich_help_panel="Runtime and reproducibility",
    ),
    seed: int = typer.Option(
        42, "--seed",
        help="Random seed recorded for reproducible provenance. Must be nonnegative.",
        rich_help_panel="Runtime and reproducibility",
    ),
    deterministic: bool = typer.Option(
        False,
        "--deterministic",
        help=(
            "Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay."
        ),
        rich_help_panel="Runtime and reproducibility",
    ),
    out_dir: Path = typer.Option(
        ..., "--out-dir", path_type=Path,
        help="Directory for the prediction product.",
        rich_help_panel="Output and safety",
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite",
        help="Clear an existing non-empty output directory after preflight. Incompatible with --resume; execution failures leave partial output.",
        rich_help_panel="Output and safety",
    ),
    resume: bool = typer.Option(
        False, "--resume",
        help="Continue the same prediction request in --out-dir, reusing healthy numeric units; incompatible with --overwrite; single writer only.",
        rich_help_panel="Output and safety",
    ),
    save_overlay: str = typer.Option(
        "none", "--save-overlay",
        help="Overlay export on original RGB: none | color (box contours) | color-fill (translucent class fill) | monochrome (black/white outlines). Uses source-relative names under overlay/.",
        rich_help_panel="Output and safety",
    ),
    save_object_crops: str = typer.Option(
        "none", "--save-object-crops",
        help="Box crop export: none | separate (one RGB crop per detection under crops/) | sheet (union box of all detections per image). Uses source-relative names.",
        rich_help_panel="Output and safety",
    ),
    save_masked_image: str = typer.Option(
        "none", "--save-masked-image",
        help="Box-masked RGB export: none | black (blank box interiors) | binary (white boxes on black) | color (class-colored boxes on black). Uses source-relative names under masked/.",
        rich_help_panel="Output and safety",
    ),
    output_bbox_format: str = typer.Option(
        "xywh", "--output-bbox-format",
        help="Detection CSV box format: xywh (x,y,width,height) | xyxy (corner coordinates). Stored numeric and COCO outputs always keep xywh.",
        rich_help_panel="Output and safety",
    ),
) -> None:
    _run("predict", dict(
        head=head, input_data=input_data, categories=tuple(categories or ()),
        checkpoint=checkpoint, spatial_input=spatial_input,
        input_images_dir=input_images_dir, feature_branch=feature_branch,
        feature_layers=feature_layers, feature_layer_preset=feature_layer_preset,
        feature_norm=feature_norm, feature_aggregation=feature_aggregation,
        feature_fusion=feature_fusion, tta_scales=tuple(tta_scales or ()),
        min_score=min_score, max_detections=max_detections, nms_iou=nms_iou,
        save_overlay=save_overlay, save_object_crops=save_object_crops,
        save_masked_image=save_masked_image, output_bbox_format=output_bbox_format,
        device=device, batch_size=batch_size, num_workers=num_workers,
        cpus=cpus, seed=seed, deterministic=deterministic, resume=resume, out_dir=out_dir, overwrite=overwrite,
    ), ctx)


@app.command(
    "evaluate",
    help=(
        "Score a saved detection prediction product offline against exact truth\n"
        "without loading an encoder. Official AP metrics use every saved detection\n"
        "and fixed COCO IoU thresholds. The diagnostic operating point\n"
        "(--score-threshold, --iou-threshold, --max-detections) only filters the\n"
        "report's confusion/error tables and never changes official AP. Unlike\n"
        "predict --min-score, which drops boxes before saving, evaluate\n"
        "--score-threshold cannot recover boxes below the predict floor.\n\n"
        "Example:\n\n"
        "  otuformer downstream detect evaluate \\\n"
        "      --predictions runs/detect/predict --truth-data test.csv \\\n"
        "      --coco-instances instances.json --assume-annotations-complete \\\n"
        "      --out-dir runs/detect/evaluate\n"
        "\nDocs:\n"
        f"  {docs_url('downstream-detect')}#evaluate"
    ),
    short_help="score saved predictions offline (no encoder)",
)
def evaluate_command(
    ctx: typer.Context,
    predictions: Path = typer.Option(
        ..., "--predictions", path_type=Path,
        help="Saved detection prediction product directory for offline evaluation; no checkpoint or spatial source is opened. Keep --out-dir separate from this product.",
        rich_help_panel='Input and identity',
    ),
    truth_data: Path = typer.Option(
        ..., "--truth-data", path_type=Path,
        help="Truth selection CSV selecting the exact ordered evaluation images. Required column: image (relative path); optional id, annotation_status, confirmed_empty and metadata columns.",
        rich_help_panel='Input and identity',
    ),
    coco_instances: Path = typer.Option(
        ..., "--coco-instances", path_type=Path,
        help="COCO instance JSON supplying declared bbox truth and named categories for the selected rows.",
        rich_help_panel='Input and identity',
    ),
    categories: list[str] | None = typer.Option(
        None, "--categories",
        help="Repeatable exact saved category names; when supplied, must match the fitted vocabulary in order. Omitted uses all saved classes.",
        rich_help_panel='Input and identity',
    ),
    assume_annotations_complete: bool = typer.Option(
        False, "--assume-annotations-complete",
        help="Confirm selected-category annotations are complete for rows without annotation_status. CSV annotation_status=complete is read automatically; explicit partial/unknown rows fail.",
        rich_help_panel='Input and identity',
    ),
    input_bbox_format: str = typer.Option(
        "xywh", "--input-bbox-format",
        help="COCO box format: xywh (x,y,width,height) | xyxy (corner coordinates) | auto (requires one uniquely valid interpretation across selected boxes; ambiguous boxes fail).",
        rich_help_panel='Input and identity',
    ),
    score_threshold: float = typer.Option(
        0.5, "--score-threshold",
        help="Diagnostic operating-point score threshold in [0,1] applied only to confusion/error/operating-point tables; official COCO AP still uses all saved detections, and boxes dropped earlier by predict --min-score cannot be recovered.",
        rich_help_panel="Evaluation and reporting",
    ),
    iou_threshold: float = typer.Option(
        0.5, "--iou-threshold",
        help="Diagnostic operating-point IoU threshold in [0,1] for confusion/error matching tables; official AP uses fixed COCO IoU 0.50:0.95 and is unaffected.",
        rich_help_panel="Evaluation and reporting",
    ),
    max_detections: int = typer.Option(
        100, "--max-detections",
        help="Diagnostic per-image detection cap applied in operating-point tables after score filtering; must be positive; official AP uses --max-dets instead.",
        rich_help_panel="Evaluation and reporting",
    ),
    max_dets: list[int] | None = typer.Option(
        None, "--max-dets",
        help="Repeatable official COCO maxDets: three strictly ascending positive integers; omitted uses 1,10,100. Applies to official AP and the last value must not exceed --max-detections.",
        rich_help_panel="Evaluation and reporting",
    ),
    cpus: int = typer.Option(
        8, "--cpus",
        help="CPU threads for PyTorch and numerical operations; separate from image workers.",
        rich_help_panel="Runtime and reproducibility",
    ),
    out_dir: Path = typer.Option(
        ..., "--out-dir", path_type=Path,
        help="Directory for the evaluation report; must be separate from the prediction product.",
        rich_help_panel="Output and safety",
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite",
        help="Clear an existing non-empty output directory after preflight. Execution failures leave partial output.",
        rich_help_panel="Output and safety",
    ),
) -> None:
    _run("evaluate", dict(
        predictions=predictions, truth_data=truth_data, coco_instances=coco_instances,
        categories=tuple(categories or ()), assume_annotations_complete=assume_annotations_complete,
        input_bbox_format=input_bbox_format, score_threshold=score_threshold,
        iou_threshold=iou_threshold, max_detections=max_detections,
        max_dets=None if max_dets is None else tuple(max_dets),
        cpus=cpus, out_dir=out_dir, overwrite=overwrite,
    ), ctx)
