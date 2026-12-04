"""``otuformer downstream segment`` - foreground discovery and semantic masks.

Navigation and parameter parsing only: task behaviour lives in
``otuformer.downstream.segment``. ``--help`` and schema export stay import-light.
"""

from __future__ import annotations

from pathlib import Path

import typer

from otuformer.cli import docs_url

app = typer.Typer(
    help=(
        "Foreground discovery and frozen-backbone semantic masks.\n\n"
        "  discover  find foreground candidates without fitting a model\n"
        "  semantic  train, predict or evaluate one linear pixel head\n\n"
        "Docs:\n"
        f"  {docs_url('downstream-segment')}"
    ),
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)
semantic_app = typer.Typer(
    help="One frozen-backbone linear head: train, predict, evaluate.",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)
app.add_typer(semantic_app, name="semantic")

COMMAND = "downstream segment"


def _explicit(ctx: typer.Context) -> frozenset[str]:
    names = set()
    for name in ctx.params:
        source = ctx.get_parameter_source(name)
        if source is not None and source.name == "COMMANDLINE":
            names.add(name)
    return frozenset(names)


def _run(operation: str, values: dict, ctx: typer.Context) -> None:
    from otuformer.downstream.segment.inputs import SegmentInputError
    from otuformer.downstream.segment.runtime import (
        EXIT_INVALID,
        run_discover,
        run_evaluate,
        run_predict,
        run_train,
        validate_request,
    )

    runner = {
        "discover": run_discover,
        "train": run_train,
        "predict": run_predict,
        "evaluate": run_evaluate,
    }[operation]
    explicit = _explicit(ctx)
    try:
        validate_request(operation, values, explicit_options=explicit)
    except (SegmentInputError, ValueError) as exc:
        typer.echo(f"segment {operation} rejected: {exc}", err=True)
        raise typer.Exit(EXIT_INVALID) from None
    try:
        outcome = runner(values, explicit_options=explicit)
    except (SegmentInputError, FileExistsError) as exc:
        # Input-dependent preflight still runs before any output mutation.
        typer.echo(f"segment {operation} rejected: {exc}", err=True)
        raise typer.Exit(EXIT_INVALID) from None
    typer.echo(
        f"segment {operation}: {outcome.status} (exit {outcome.exit_code})"
    )
    raise typer.Exit(outcome.exit_code)


_SOURCE_OPTIONS = dict(
    checkpoint=typer.Option(None, "--checkpoint", path_type=Path, help="SSL checkpoint.", rich_help_panel="Source"),
    spatial_input=typer.Option(None, "--spatial-input", path_type=Path, help="Completed spatial product.", rich_help_panel="Source"),
    feature_branch=typer.Option("teacher", "--feature-branch", help="SSL branch: teacher (default) or student.", rich_help_panel="Source"),
    feature_layers=typer.Option(None, "--feature-layers", help="One complete block, e.g. blocks.11. Default: the last.", rich_help_panel="Source"),
    feature_norm=typer.Option("backbone", "--feature-norm", help="backbone (default) or none.", rich_help_panel="Source"),
    extract_size=typer.Option("auto", "--extract-size", help="auto (checkpoint size) or a positive network size.", rich_help_panel="Source"),
)


def discover_command(
    ctx: typer.Context,
    out_dir: Path = typer.Option(..., "--out-dir", path_type=Path, help="Run/product directory.", rich_help_panel="Output"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace a non-empty output directory.", rich_help_panel="Output"),
    checkpoint: Path | None = _SOURCE_OPTIONS["checkpoint"],
    spatial_input: Path | None = _SOURCE_OPTIONS["spatial_input"],
    feature_branch: str = _SOURCE_OPTIONS["feature_branch"],
    feature_layers: str | None = _SOURCE_OPTIONS["feature_layers"],
    feature_norm: str = _SOURCE_OPTIONS["feature_norm"],
    extract_size: str = _SOURCE_OPTIONS["extract_size"],
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", path_type=Path, help="Root of original images.", rich_help_panel="Input"),
    input_data: Path | None = typer.Option(None, "--input-data", path_type=Path, help="CSV selecting images to predict.", rich_help_panel="Input"),
    predictions: Path | None = typer.Option(None, "--predictions", path_type=Path, help="Existing discovery product for offline evaluation only.", rich_help_panel="Input"),
    truth_data: Path | None = typer.Option(None, "--truth-data", path_type=Path, help="CSV of explicit truth rows; enables evaluation.", rich_help_panel="Truth"),
    coco_instances: Path | None = typer.Option(None, "--coco-instances", path_type=Path, help="COCO truth masks.", rich_help_panel="Truth"),
    categories: list[str] | None = typer.Option(None, "--categories", help="Reference category for discovery evaluation (exactly one when the source is multi-category).", rich_help_panel="Truth"),
    annotations_complete: bool = typer.Option(False, "--annotations-complete", help="Attest every participating truth list complete for the selected categories.", rich_help_panel="Truth"),
    input_bbox_format: str = typer.Option("xywh", "--input-bbox-format", help="Declared COCO box convention: xywh (default), xyxy or auto.", rich_help_panel="Truth"),
    boundary_tolerance_px: int | None = typer.Option(None, "--boundary-tolerance-px", help="Boundary matching tolerance in original pixels.", rich_help_panel="Truth"),
    feature_source: str = typer.Option("block-grid", "--feature-source", help="block-grid (default) or attention-k.", rich_help_panel="Algorithm"),
    max_candidates: int | None = typer.Option(None, "--max-candidates", help="Upper bound on retained candidates.", rich_help_panel="Algorithm"),
    seed: int = typer.Option(42, "--seed", help="Run seed.", rich_help_panel="Algorithm"),
    device: str = typer.Option("auto", "--device", help="auto, cpu, cuda or mps.", rich_help_panel="Compute"),
    batch_size: int = typer.Option(32, "--batch-size", help="Encoding batch size.", rich_help_panel="Compute"),
    num_workers: int = typer.Option(4, "--num-workers", help="Loader workers (0 = caller loads).", rich_help_panel="Compute"),
    cpus: int = typer.Option(8, "--cpus", help="Per-stage numerical/postprocessing CPU budget.", rich_help_panel="Compute"),
    save_object_crops: bool = typer.Option(False, "--save-object-crops", help="Write one tight RGBA crop per candidate.", rich_help_panel="Exports"),
    save_masked_image: bool = typer.Option(False, "--save-masked-image", help="Write a transparent foreground cutout.", rich_help_panel="Exports"),
    save_overlay: bool = typer.Option(False, "--save-overlay", help="Write class/ID overlays for inspection.", rich_help_panel="Exports"),
    output_bbox_format: str = typer.Option("xywh", "--output-bbox-format", help="Object CSV box columns: xywh (default) or xyxy.", rich_help_panel="Exports"),
) -> None:
    _run(
        "discover",
        {
            "out_dir": out_dir,
            "overwrite": overwrite,
            "checkpoint": checkpoint,
            "spatial_input": spatial_input,
            "feature_branch": feature_branch,
            "feature_layers": feature_layers,
            "feature_norm": feature_norm,
            "extract_size": extract_size,
            "input_images_dir": input_images_dir,
            "input_data": input_data,
            "predictions": predictions,
            "truth_data": truth_data,
            "coco_instances": coco_instances,
            "categories": tuple(categories or ()),
            "annotations_complete": annotations_complete,
            "input_bbox_format": input_bbox_format,
            "boundary_tolerance_px": boundary_tolerance_px,
            "feature_source": feature_source,
            "max_candidates": max_candidates,
            "seed": seed,
            "device": device,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "cpus": cpus,
            "save_object_crops": save_object_crops,
            "save_masked_image": save_masked_image,
            "save_overlay": save_overlay,
            "output_bbox_format": output_bbox_format,
        },
        ctx,
    )


def semantic_train_command(
    ctx: typer.Context,
    out_dir: Path = typer.Option(..., "--out-dir", path_type=Path, help="Fit directory.", rich_help_panel="Output"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace a non-empty output directory.", rich_help_panel="Output"),
    checkpoint: Path | None = _SOURCE_OPTIONS["checkpoint"],
    spatial_input: Path | None = _SOURCE_OPTIONS["spatial_input"],
    feature_branch: str = _SOURCE_OPTIONS["feature_branch"],
    feature_layers: str | None = _SOURCE_OPTIONS["feature_layers"],
    feature_norm: str = _SOURCE_OPTIONS["feature_norm"],
    extract_size: str = _SOURCE_OPTIONS["extract_size"],
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", path_type=Path, help="Root of original images.", rich_help_panel="Input"),
    train_data: Path = typer.Option(..., "--train-data", path_type=Path, help="CSV of supervised training rows.", rich_help_panel="Input"),
    val_data: Path = typer.Option(..., "--val-data", path_type=Path, help="CSV of explicit validation rows (disjoint).", rich_help_panel="Input"),
    coco_instances: Path = typer.Option(..., "--coco-instances", path_type=Path, help="COCO pixel truth.", rich_help_panel="Truth"),
    categories: list[str] | None = typer.Option(None, "--categories", help="Repeatable exact category name; default all named.", rich_help_panel="Truth"),
    annotations_complete: bool = typer.Option(False, "--annotations-complete", help="Attest both supervised lists complete for the selected categories.", rich_help_panel="Truth"),
    input_bbox_format: str = typer.Option("xywh", "--input-bbox-format", help="Declared COCO box convention.", rich_help_panel="Truth"),
    group_column: str | None = typer.Option(None, "--group-column", help="CSV column checked for group-disjoint splits.", rich_help_panel="Truth"),
    learning_rate: float = typer.Option(1e-3, "--learning-rate", help="AdamW base learning rate.", rich_help_panel="Optimization"),
    weight_decay: float = typer.Option(1e-4, "--weight-decay", help="AdamW weight decay.", rich_help_panel="Optimization"),
    max_epochs: int = typer.Option(50, "--max-epochs", help="Cumulative epoch target.", rich_help_panel="Optimization"),
    early_stopping_patience: int | None = typer.Option(None, "--early-stopping-patience", help="Epochs without improvement before stopping.", rich_help_panel="Optimization"),
    lr_schedule: str = typer.Option("constant", "--lr-schedule", help="constant (default) or warmup-cosine.", rich_help_panel="Optimization"),
    warmup_epochs: float = typer.Option(0.0, "--warmup-epochs", help="Warmup length in epochs (warmup-cosine only).", rich_help_panel="Optimization"),
    long_tail: str = typer.Option("none", "--long-tail", help="none (default) or ce inverse-sqrt pixel weights.", rich_help_panel="Optimization"),
    augmentation: str = typer.Option("none", "--augmentation", help="none (default) or conservative.", rich_help_panel="Optimization"),
    seed: int = typer.Option(42, "--seed", help="Run seed.", rich_help_panel="Optimization"),
    save_every_epochs: int = typer.Option(10, "--save-every-epochs", help="Interval for resumable epoch snapshots.", rich_help_panel="Recovery"),
    resume: Path | None = typer.Option(None, "--resume", path_type=Path, help="Verified latest/epoch snapshot to continue.", rich_help_panel="Recovery"),
    device: str = typer.Option("auto", "--device", help="Device for the frozen encoder.", rich_help_panel="Compute"),
    batch_size: int = typer.Option(32, "--batch-size", help="Rows per optimizer update.", rich_help_panel="Compute"),
    num_workers: int = typer.Option(4, "--num-workers", help="Loader workers (0 = caller loads).", rich_help_panel="Compute"),
    cpus: int = typer.Option(8, "--cpus", help="Per-stage numerical CPU budget.", rich_help_panel="Compute"),
) -> None:
    _run(
        "train",
        {
            "out_dir": out_dir,
            "overwrite": overwrite,
            "checkpoint": checkpoint,
            "spatial_input": spatial_input,
            "feature_branch": feature_branch,
            "feature_layers": feature_layers,
            "feature_norm": feature_norm,
            "extract_size": extract_size,
            "input_images_dir": input_images_dir,
            "train_data": train_data,
            "val_data": val_data,
            "coco_instances": coco_instances,
            "categories": tuple(categories or ()),
            "annotations_complete": annotations_complete,
            "input_bbox_format": input_bbox_format,
            "group_column": group_column,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "max_epochs": max_epochs,
            "early_stopping_patience": early_stopping_patience,
            "lr_schedule": lr_schedule,
            "warmup_epochs": warmup_epochs,
            "long_tail": long_tail,
            "augmentation": augmentation,
            "seed": seed,
            "save_every_epochs": save_every_epochs,
            "resume": resume,
            "device": device,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "cpus": cpus,
        },
        ctx,
    )


def semantic_predict_command(
    ctx: typer.Context,
    out_dir: Path = typer.Option(..., "--out-dir", path_type=Path, help="Prediction product directory.", rich_help_panel="Output"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace a non-empty output directory.", rich_help_panel="Output"),
    head: Path = typer.Option(..., "--head", path_type=Path, help="Fitted head.pth.", rich_help_panel="Input"),
    checkpoint: Path | None = _SOURCE_OPTIONS["checkpoint"],
    spatial_input: Path | None = _SOURCE_OPTIONS["spatial_input"],
    feature_branch: str = _SOURCE_OPTIONS["feature_branch"],
    feature_layers: str | None = _SOURCE_OPTIONS["feature_layers"],
    feature_norm: str = _SOURCE_OPTIONS["feature_norm"],
    extract_size: str = _SOURCE_OPTIONS["extract_size"],
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", path_type=Path, help="Root of original images (required for online encoding).", rich_help_panel="Input"),
    input_data: Path | None = typer.Option(None, "--input-data", path_type=Path, help="CSV selecting images; default the whole source.", rich_help_panel="Input"),
    inference_mode: str = typer.Option("whole", "--inference-mode", help="whole (default) or sliding.", rich_help_panel="Inference"),
    tile_size: int | None = typer.Option(None, "--tile-size", help="Square tile side in original pixels (sliding only).", rich_help_panel="Inference"),
    tile_overlap: float = typer.Option(0.25, "--tile-overlap", help="Sliding overlap in [0,1).", rich_help_panel="Inference"),
    connectivity: int = typer.Option(8, "--connectivity", help="Region connectivity: 8 (default) or 4.", rich_help_panel="Inference"),
    save_object_crops: bool = typer.Option(False, "--save-object-crops", help="Write one tight RGBA crop per region.", rich_help_panel="Exports"),
    save_masked_image: bool = typer.Option(False, "--save-masked-image", help="Write a transparent foreground cutout.", rich_help_panel="Exports"),
    save_overlay: bool = typer.Option(False, "--save-overlay", help="Write class/ID overlays for inspection.", rich_help_panel="Exports"),
    output_bbox_format: str = typer.Option("xywh", "--output-bbox-format", help="Object CSV box columns: xywh (default) or xyxy.", rich_help_panel="Exports"),
    device: str = typer.Option("auto", "--device", help="Device for the frozen encoder.", rich_help_panel="Compute"),
    batch_size: int = typer.Option(32, "--batch-size", help="Encoding/window batch size.", rich_help_panel="Compute"),
    num_workers: int = typer.Option(4, "--num-workers", help="Loader workers (0 = caller loads).", rich_help_panel="Compute"),
    cpus: int = typer.Option(8, "--cpus", help="Per-stage numerical CPU budget.", rich_help_panel="Compute"),
) -> None:
    if input_images_dir is not None and spatial_input is not None:
        pass  # a cache may be paired with images for exports; validate below
    _run(
        "predict",
        {
            "out_dir": out_dir,
            "overwrite": overwrite,
            "head": head,
            "checkpoint": checkpoint,
            "spatial_input": spatial_input,
            "feature_branch": feature_branch,
            "feature_layers": feature_layers,
            "feature_norm": feature_norm,
            "extract_size": extract_size,
            "input_images_dir": input_images_dir,
            "input_data": input_data,
            "inference_mode": inference_mode,
            "tile_size": tile_size,
            "tile_overlap": tile_overlap,
            "connectivity": connectivity,
            "save_object_crops": save_object_crops,
            "save_masked_image": save_masked_image,
            "save_overlay": save_overlay,
            "output_bbox_format": output_bbox_format,
            "device": device,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "cpus": cpus,
        },
        ctx,
    )


def semantic_evaluate_command(
    ctx: typer.Context,
    out_dir: Path = typer.Option(..., "--out-dir", path_type=Path, help="Evaluation report directory (separate from the product).", rich_help_panel="Output"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace a non-empty report directory.", rich_help_panel="Output"),
    predictions: Path = typer.Option(..., "--predictions", path_type=Path, help="Prediction product root.", rich_help_panel="Input"),
    truth_data: Path = typer.Option(..., "--truth-data", path_type=Path, help="Explicit truth rows.", rich_help_panel="Input"),
    coco_instances: Path = typer.Option(..., "--coco-instances", path_type=Path, help="COCO pixel truth.", rich_help_panel="Input"),
    categories: list[str] | None = typer.Option(None, "--categories", help="Category names; default: the product's class schema.", rich_help_panel="Input"),
    annotations_complete: bool = typer.Option(False, "--annotations-complete", help="Attest the truth list complete for the scored categories.", rich_help_panel="Truth"),
    input_bbox_format: str = typer.Option("xywh", "--input-bbox-format", help="Declared COCO box convention.", rich_help_panel="Truth"),
    group_column: str | None = typer.Option(None, "--group-column", help="CSV column recorded with the truth identity.", rich_help_panel="Truth"),
    connectivity: int | None = typer.Option(None, "--connectivity", help="Region connectivity override for counts.", rich_help_panel="Metrics"),
    boundary_tolerance_px: int | None = typer.Option(None, "--boundary-tolerance-px", help="Boundary tolerance in original pixels.", rich_help_panel="Metrics"),
    cpus: int = typer.Option(8, "--cpus", help="Metric CPU budget.", rich_help_panel="Compute"),
) -> None:
    _run(
        "evaluate",
        {
            "out_dir": out_dir,
            "overwrite": overwrite,
            "predictions": predictions,
            "truth_data": truth_data,
            "coco_instances": coco_instances,
            "categories": tuple(categories or ()),
            "annotations_complete": annotations_complete,
            "input_bbox_format": input_bbox_format,
            "group_column": group_column,
            "connectivity": connectivity,
            "boundary_tolerance_px": boundary_tolerance_px,
            "cpus": cpus,
        },
        ctx,
    )


app.command("discover")(discover_command)
semantic_app.command("train")(semantic_train_command)
semantic_app.command("predict")(semantic_predict_command)
semantic_app.command("evaluate")(semantic_evaluate_command)
