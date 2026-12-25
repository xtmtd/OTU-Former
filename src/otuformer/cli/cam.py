"""Generate CAM heatmaps for OTU-Former models."""

from __future__ import annotations

import json
import logging
import sys
import traceback
from pathlib import Path

import typer

from otuformer.cli import docs_url, format_user_command
from otuformer.cli.constraints import validate_cam_options
from otuformer.constants import (
    CAM_ARCH_CHOICES,
    CAM_DEVICE_CHOICES,
    CAM_FIG_FORMAT_CHOICES,
    CAM_METHOD_CHOICES,
    CAM_SAVE_NPY_CHOICES,
    EVAL_TRANSFORM_CHOICES,
)

app = typer.Typer(
    help=(
        "Generate CAM heatmaps for visualizing model attention on images.\n\n"
        "Supports multiple CAM algorithms (Grad-CAM, Grad-CAM++, LayerCAM, Score-CAM,\n"
        "Eigen-CAM, Ablation-CAM) for both CNN and ViT architectures. Outputs overlay\n"
        "images showing which image regions the model focuses on.\n\n"
        "Quick example:\n\n"
        "  otuformer cam --checkpoint runs/finetune/best.pt --input-images-dir ./images\n"
        "  otuformer cam --checkpoint best.pt --input-images-dir ./images --cam-method gradcampp --save-npy raw\n"
        "  otuformer cam --checkpoint best.pt --input-images-dir ./images --dump-model-structure  # list layers first\n"
        "\nDocs:\n"
        f"  {docs_url('cam')}\n"
    ),
)


_CAM_METHOD_CHOICES = CAM_METHOD_CHOICES
_ARCH_CHOICES = CAM_ARCH_CHOICES
_FIG_FORMAT_CHOICES = CAM_FIG_FORMAT_CHOICES
_SAVE_NPY_CHOICES = CAM_SAVE_NPY_CHOICES
_EVAL_TRANSFORM_CHOICES = EVAL_TRANSFORM_CHOICES
_DEVICE_CHOICES = CAM_DEVICE_CHOICES


def _validate_cam_options(
    *,
    cam_method: str,
    arch: str | None,
    fig_format: str,
    save_npy: str,
    eval_transform: str,
    device: str,
) -> None:
    """Reject CAM options outside their enumerated values before any output.

    Uses Typer-native validation instead of a Click-specific choice type so
    Typer builds commands the same way whether Click is installed or vendored
    by Typer.
    """
    try:
        validate_cam_options(
            cam_method=cam_method,
            arch=arch,
            fig_format=fig_format,
            save_npy=save_npy,
            eval_transform=eval_transform,
            device=device,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None


@app.callback(invoke_without_command=True)
def cam(
    ctx: typer.Context,
    images_dir: Path = typer.Option(
        ...,
        "--input-images-dir",
        "--images-dir",
        help="Directory containing images to generate CAM heatmaps for.",
        rich_help_panel="Input and identity",
    ),
    label_csv: Path | None = typer.Option(
        None,
        "--input-data",
        "--label-csv",
        help="Optional CSV with 'image' and 'label' columns. If omitted, all images in --input-images-dir are used.",
        rich_help_panel="Input and identity",
    ),
    checkpoint: Path = typer.Option(
        ..., "--checkpoint", help="Path to the OTU-Former checkpoint (.ckpt or .pth).",
        rich_help_panel='Feature source',
    ),
    eval_transform: str = typer.Option(
        "center-crop",
        "--eval-transform",
        help=(
            "Evaluation preprocessing protocol: center-crop (Resize + CenterCrop; "
            "heatmap confined to the model's field of view) or whole-specimen-pad "
            "(aspect-preserving square padding; heatmap covers the whole specimen). "
            "Default: center-crop."
        ),
        rich_help_panel='Feature source',
    ),
    arch: str | None = typer.Option(
        None,
        "--arch",
        help="Force architecture type (cnn, vit; auto-detected from model name if not set).",
        rich_help_panel='Model',
    ),
    model_name: str = typer.Option(
        "vit_tiny_patch16_224",
        "--model-name",
        help=(
            "Fallback timm backbone for checkpoints that record no model name "
            "(ref-script fine-tune checkpoints store neither config nor args)."
        ),
        rich_help_panel='Model',
    ),
    cam_method: str = typer.Option(
        "gradcam",
        "--cam-method",
        help="CAM algorithm: gradcam, gradcampp, layercam, scorecam, eigencam, ablationcam",
        rich_help_panel="CAM generation",
    ),
    target_layer_name: str | None = typer.Option(
        None,
        "--target-layer-name",
        help="Specific model layer for CAM (auto-selected when omitted).",
        rich_help_panel="CAM generation",
    ),
    image_weight: float = typer.Option(
        0.5,
        "--image-weight",
        help="Blend weight of original image in CAM overlay (0-1).",
        rich_help_panel="CAM generation",
    ),
    max_images: int | None = typer.Option(
        None,
        "--max-images",
        help="Maximum number of images to process (None = all).",
        rich_help_panel="CAM generation",
    ),
    cam_batch_size: int = typer.Option(
        32,
        "--cam-batch-size",
        help="Batch size for CAM inference.",
        rich_help_panel="CAM generation",
    ),
    num_workers: int = typer.Option(
        4,
        "--num-workers",
        help="Number of dataloader worker processes (reserved).",
        rich_help_panel='Runtime and reproducibility',
    ),
    device: str = typer.Option(
        "auto",
        "--device",
        help="Compute device for CAM generation: auto, cpu, cuda, mps.",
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
        Path("runs/cam"),
        "--out-dir",
        help="Directory to write CAM visualizations and artifacts.",
        rich_help_panel="Output and safety",
    ),
    fig_format: str = typer.Option(
        "png",
        "--fig-format",
        help="Output format for CAM figures: png, jpg, pdf.",
        rich_help_panel="Output and safety",
    ),
    save_npy: str = typer.Option(
        "none",
        "--save-npy",
        help=(
            "Save CAM arrays: none (default), raw (positive unnormalized CAM), "
            "or normalized (per-image min-max [0, 1])."
        ),
        rich_help_panel="Output and safety",
    ),
    dump_model_structure: bool = typer.Option(
        False,
        "--dump-model-structure",
        help="Write model layer names to out-dir/model_layers.txt for --target-layer-name reference.",
        rich_help_panel="Output and safety",
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Clear an existing non-empty output directory.",
        rich_help_panel="Output and safety",
    ),
) -> None:
    if ctx.invoked_subcommand is not None:
        return

    _validate_cam_options(
        cam_method=cam_method,
        arch=arch,
        fig_format=fig_format,
        save_npy=save_npy,
        eval_transform=eval_transform,
        device=device,
    )

    from otuformer.utils.logging import TeeLogger, log_block
    from otuformer.utils.io import prepare_output_dir

    try:
        from otuformer.utils.reproducibility import preflight_deterministic_runtime

        preflight_deterministic_runtime(bool(deterministic), device=device)
    except (ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    try:
        from otuformer.vision.cam import collect_image_rows, selected_image_paths

        # One ordered selection serves overwrite protection and execution: the
        # rows are collected once and the selector reuses them.
        selection_rows = collect_image_rows(images_dir, label_csv)
        selection_paths = selected_image_paths(
            images_dir, label_csv, max_images, rows=selection_rows
        )
        if max_images is not None:
            selection_rows = selection_rows.head(max_images)
        protected = [checkpoint, images_dir, label_csv]
        protected.extend(selection_paths)
        prepare_output_dir(out_dir, overwrite=overwrite, protected_paths=protected)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    tee = TeeLogger(out_dir / "logs" / "cam.log")
    original_stderr = sys.stderr
    sys.stdout = tee
    sys.stderr = tee

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        stream=tee,
        force=True,
    )
    try:
        params = {
            "checkpoint": str(checkpoint),
            "images_dir": str(images_dir),
            "label_csv": str(label_csv) if label_csv is not None else "",
            "out_dir": str(out_dir),
            "overwrite": overwrite,
            "cam_method": cam_method,
            "arch": arch or "",
            "target_layer_name": target_layer_name or "",
            "image_weight": image_weight,
            "fig_format": fig_format,
            "save_npy": save_npy,
            "dump_model_structure": dump_model_structure,
            "max_images": max_images if max_images is not None else "",
            "cam_batch_size": cam_batch_size,
            "num_workers": num_workers,
            "model_name": model_name,
            "device": device,
            "deterministic": deterministic,
            "eval_transform": eval_transform,
        }
        print(f"Command: {format_user_command(ctx, params, 'cam')}")
        log_block("Parameters", params)
        print("-" * 80)

        from otuformer.vision.cam import run_cam

        run_cam(
            checkpoint=checkpoint,
            images_dir=images_dir,
            out_dir=out_dir,
            model_name=model_name,
            label_csv=label_csv,
            cam_method=cam_method,
            arch=arch,
            target_layer_name=target_layer_name,
            image_weight=image_weight,
            fig_format=fig_format,
            save_npy=save_npy,
            dump_model_structure=dump_model_structure,
            max_images=max_images,
            cam_batch_size=max(1, min(cam_batch_size, 8)),
            device=device,
            deterministic=deterministic,
            eval_transform=eval_transform,
            selection=(selection_rows, selection_paths),
        )
        # cam_summary.csv is written only when at least one image succeeded.
        produced = [
            path
            for path in (
                out_dir / "figures",
                out_dir / "arrays",
                out_dir / "cam_summary.csv",
                out_dir / "model_layers.txt",
            )
            if (path.is_dir() and any(path.iterdir())) or path.is_file()
        ]
        for path in produced:
            typer.echo(f"[Saved] {path}{'/' if path.is_dir() else ''}")
        if not produced:
            typer.echo(
                "[Warning] CAM produced no artifacts: every selected image failed "
                "or none was readable; per-image errors are in the log above"
            )
    except Exception:
        traceback.print_exc(file=tee)
        raise
    finally:
        root_logger = logging.getLogger()
        for handler in list(root_logger.handlers):
            root_logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass
        sys.stdout = tee.terminal
        sys.stderr = original_stderr
        tee.close()
