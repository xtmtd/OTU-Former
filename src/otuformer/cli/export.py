"""export command stub with full options."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import typer

from otuformer.cli import (
    SIZE_EXAMPLES,
    _parse_size,
    docs_url,
    format_user_command,
    resolve_feature_branch,
)

app = typer.Typer(
    help=(
        "Export a PyTorch checkpoint to ONNX format.\n\n"
        "Converts a trained model checkpoint into a portable ONNX encoder that can be\n"
        "used with ONNX Runtime for faster inference. The exported model outputs\n"
        "embedding vectors directly from image inputs.\n\n"
        "Quick example:\n\n"
        "  otuformer export --checkpoint runs/finetune/best.pt\n"
        "  otuformer export --checkpoint best.pt --imgsz 224 --opset 17\n"
        "\nDocs:\n"
        f"  {docs_url('export')}\n"
    )
)


@app.callback(invoke_without_command=True)
def export(
    ctx: typer.Context,
    checkpoint: Path = typer.Option(..., "--checkpoint", help="Checkpoint path.", rich_help_panel="Input and identity"),
    output_kind: str = typer.Option(
        "embedding",
        "--output-kind",
        help=(
            "Graph product: 'embedding' keeps the existing encoder+projector graph "
            "with one 'embedding' output; 'spatial' exports one named output per "
            "selected complete backbone block plus a fixed feature contract."
        ),
        rich_help_panel="Input and output",
    ),
    feature_layers: str | None = typer.Option(
        None,
        "--feature-layers",
        help=(
            "Complete backbone blocks, in request order. Spatial: one named grid "
            "output per block. Explicit embedding feature controls: complete-block "
            "CLS outputs with the fixed aggregation/normalization contract. "
            "Omitted: spatial exports the last complete block; embedding keeps the "
            "legacy encoder+projector graph unless another feature option is "
            "explicit, in which case the last block is used."
        ),
        rich_help_panel="Model and feature source",
    ),
    feature_norm: str = typer.Option(
        "backbone",
        "--feature-norm",
        help=(
            "Apply the backbone's final norm to each exported block ('backbone') "
            "or export the raw block output ('none'). Applies to spatial grids and "
            "explicit complete-block CLS feature graphs."
        ),
        rich_help_panel="Model and feature source",
    ),
    feature_l2_normalize: bool = typer.Option(
        False,
        "--feature-l2-normalize",
        help=(
            "L2-normalize each token or CLS vector after the backbone norm and "
            "export that representation."
        ),
        rich_help_panel="Model and feature source",
    ),
    feature_aggregation: str = typer.Option(
        "per-layer",
        "--feature-aggregation",
        help=(
            "How selected layers become graph outputs. per-layer keeps one output "
            "per block; concat joins channel vectors in request order; mean "
            "averages them. concat and mean need at least two distinct blocks."
        ),
        rich_help_panel="Model and feature source",
    ),
    feature_norm_order: str = typer.Option(
        "per-layer",
        "--feature-norm-order",
        help=(
            "Where the backbone final norm applies. per-layer normalizes each "
            "source before aggregation; after-aggregation normalizes the mean "
            "output and is only valid with --feature-aggregation mean."
        ),
        rich_help_panel="Model and feature source",
    ),
    feature_l2_normalize_order: str = typer.Option(
        "per-layer",
        "--feature-l2-normalize-order",
        help=(
            "Where L2 applies. per-layer normalizes each source before "
            "aggregation; after-aggregation normalizes the concat or mean output."
        ),
        rich_help_panel="Model and feature source",
    ),
    feature_branch: str = typer.Option(
        "teacher",
        "--feature-branch",
        help=(
            "Checkpoint branch to read: teacher (default) or student."
        ),
        rich_help_panel="Model and feature source",
    ),
    imgsz: str = typer.Option(
        "auto",
        "--imgsz",
        help=(
            "Input image size for ONNX export. 'auto' uses the checkpoint's "
            "recorded training size. "
            f"{SIZE_EXAMPLES}"
        ),
        rich_help_panel="Export contract",
    ),
    opset: int = typer.Option(18, "--opset", help="ONNX opset version.", rich_help_panel="Export contract"),
    model_name: str = typer.Option(
        "vit_tiny_patch16_224",
        "--model-name",
        help=(
            "Fallback timm backbone for checkpoints that record no model name "
            "(ref-script fine-tune checkpoints store neither config nor args)."
        ),
        rich_help_panel="Export contract",
    ),
    out_dir: Path = typer.Option(
        Path("runs/export"), "--out-dir", help="Output directory.",
        rich_help_panel="Output and safety",
    ),
    readout_artifact: Path | None = typer.Option(
        None, "--readout-artifact",
        help="Immutable otuformer.global-readout.v1 artifact selecting a v2 CLS readout ONNX export.",
        path_type=Path, rich_help_panel="Model and feature source",
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Clear an existing non-empty output directory.",
        rich_help_panel="Output and safety",
    ),
) -> None:
    if ctx.invoked_subcommand is not None:
        return

    use_student = resolve_feature_branch(ctx, feature_branch)

    from otuformer.vision.export import export_to_onnx
    from otuformer.utils.io import prepare_output_dir

    from otuformer.cli import source_is_commandline

    # Explicit values matter here: an embedding graph must reject a spatial-only
    # option even when the value equals the declared default.
    explicit = {
        name
        for name in (
            "feature_layers",
            "feature_aggregation",
            "feature_norm",
            "feature_norm_order",
            "feature_l2_normalize",
            "feature_l2_normalize_order",
            "use_student",
            "feature_branch",
        )
        if source_is_commandline(ctx.get_parameter_source(name))
    }
    if "feature_branch" in explicit:
        explicit.add("use_student")
    try:
        from otuformer.spatial.request import validate_export_mode_options

        validate_export_mode_options(
            {
                "output_kind": output_kind,
                "feature_layers": feature_layers,
                "feature_aggregation": (
                    feature_aggregation
                    if "feature_aggregation" in explicit else None
                ),
                "feature_norm": feature_norm if "feature_norm" in explicit else None,
                "feature_norm_order": (
                    feature_norm_order if "feature_norm_order" in explicit else None
                ),
                "feature_l2_normalize": (
                    feature_l2_normalize
                    if "feature_l2_normalize" in explicit else None
                ),
                "feature_l2_normalize_order": (
                    feature_l2_normalize_order
                    if "feature_l2_normalize_order" in explicit else None
                ),
                "use_student": use_student,
            },
            explicit_options=frozenset(explicit),
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    # Resolve the checkpoint's spatial capability and layer contract *before* the
    # output is prepared: a rejected layer list must not have already deleted an
    # existing graph.
    prepared_spatial = None
    prepared_embedding = None
    prepared_cls_features = None
    prepared_cls_readout = None
    if readout_artifact is not None:
        if output_kind != "embedding":
            raise typer.BadParameter("--readout-artifact requires --output-kind embedding")
        from otuformer.vision.export import _prepare_cls_readout_export

        try:
            prepared_cls_readout = _prepare_cls_readout_export(
                checkpoint,
                readout_artifact,
                imgsz=_parse_size(imgsz, stage="--imgsz"),
                model_name=model_name,
                use_student=use_student,
            )
        except (ValueError, OSError, FileNotFoundError) as exc:
            raise typer.BadParameter(str(exc)) from None
    explicit_features = any(
        name in explicit
        for name in (
            "feature_layers",
            "feature_aggregation",
            "feature_norm",
            "feature_norm_order",
            "feature_l2_normalize",
            "feature_l2_normalize_order",
        )
    )
    if output_kind == "spatial":
        from otuformer.vision.export import _prepare_spatial_export

        try:
            prepared_spatial = _prepare_spatial_export(
                checkpoint,
                imgsz=_parse_size(imgsz, stage="--imgsz"),
                model_name=model_name,
                feature_layers=feature_layers or None,
                feature_norm=feature_norm,
                feature_l2_normalize=feature_l2_normalize,
                use_student=use_student,
                feature_aggregation=(
                    feature_aggregation
                    if "feature_aggregation" in explicit else None
                ),
                feature_norm_order=(
                    feature_norm_order if "feature_norm_order" in explicit else None
                ),
                feature_l2_normalize_order=(
                    feature_l2_normalize_order
                    if "feature_l2_normalize_order" in explicit else None
                ),
            )
        except (ValueError, OSError, FileNotFoundError) as exc:
            raise typer.BadParameter(str(exc)) from None
    elif explicit_features and readout_artifact is None:
        from otuformer.vision.export import _prepare_cls_feature_export

        try:
            prepared_cls_features = _prepare_cls_feature_export(
                checkpoint,
                imgsz=_parse_size(imgsz, stage="--imgsz"),
                model_name=model_name,
                feature_layers=feature_layers or None,
                feature_norm=feature_norm if "feature_norm" in explicit else None,
                feature_l2_normalize=(
                    feature_l2_normalize
                    if "feature_l2_normalize" in explicit else None
                ),
                feature_aggregation=(
                    feature_aggregation
                    if "feature_aggregation" in explicit else None
                ),
                feature_norm_order=(
                    feature_norm_order if "feature_norm_order" in explicit else None
                ),
                feature_l2_normalize_order=(
                    feature_l2_normalize_order
                    if "feature_l2_normalize_order" in explicit else None
                ),
                use_student=use_student,
            )
        except (ValueError, OSError, FileNotFoundError) as exc:
            raise typer.BadParameter(str(exc)) from None
    elif readout_artifact is None:
        # Same boundary for the embedding graph: a checkpoint or size that cannot
        # be exported must not clear an existing publication first.
        from otuformer.vision.export import _prepare_embedding_export

        try:
            prepared_embedding = _prepare_embedding_export(
                checkpoint,
                imgsz=_parse_size(imgsz, stage="--imgsz"),
                model_name=model_name,
            )
        except (ValueError, OSError, FileNotFoundError) as exc:
            raise typer.BadParameter(str(exc)) from None
    try:
        prepare_output_dir(
            out_dir, overwrite=overwrite,
            protected_paths=[checkpoint, *([readout_artifact] if readout_artifact is not None else [])],
        )
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    from otuformer.utils.logging import TeeLogger, log_block

    tee = TeeLogger(out_dir / "logs" / "export.log")
    original_stderr = sys.stderr
    sys.stdout = tee
    sys.stderr = tee
    try:
        params = {
            "checkpoint": str(checkpoint),
            "out_dir": str(out_dir),
            "overwrite": overwrite,
            "imgsz": imgsz,
            "opset": opset,
            "model_name": model_name,
            "output_kind": output_kind,
            "feature_layers": feature_layers or "",
            "feature_aggregation": feature_aggregation,
            "feature_norm": feature_norm,
            "feature_norm_order": feature_norm_order,
            "feature_l2_normalize": feature_l2_normalize,
            "feature_l2_normalize_order": feature_l2_normalize_order,
            "use_student": use_student,
            "readout_artifact": str(readout_artifact) if readout_artifact is not None else "",
        }
        # The logged line must stay copy-runnable: the explicit branch selector
        # is echoed even though the persisted field is the resolved boolean.
        command_params = {**params, "feature_branch": feature_branch}
        print(f"Command: {format_user_command(ctx, command_params, 'export')}")
        log_block("Parameters", params)
        print("-" * 80)

        onnx_path = out_dir / "encoder.onnx"
        report = export_to_onnx(
            checkpoint_path=checkpoint,
            out_path=onnx_path,
            imgsz=_parse_size(imgsz, stage="--imgsz"),
            opset=opset,
            model_name=model_name,
            output_kind=output_kind,
            feature_layers=feature_layers or None,
            feature_norm=(
                feature_norm
                if output_kind == "spatial" or explicit_features else None
            ),
            feature_l2_normalize=(
                feature_l2_normalize
                if output_kind == "spatial" or explicit_features else None
            ),
            feature_aggregation=(
                feature_aggregation if explicit_features else None
            ),
            feature_norm_order=(
                feature_norm_order if explicit_features else None
            ),
            feature_l2_normalize_order=(
                feature_l2_normalize_order if explicit_features else None
            ),
            use_student=use_student,
            prepared_spatial=prepared_spatial,
            prepared_embedding=prepared_embedding,
            prepared_cls_features=prepared_cls_features,
            readout_artifact=readout_artifact,
            prepared_cls_readout=prepared_cls_readout,
        )
        typer.echo(f"[Saved] {onnx_path}")
        typer.echo(f"[Info] Model: {report['model_name']}")
        if report.get("output_kind") == "spatial":
            contract = report["spatial"]["feature_contract"]
            typer.echo(
                "[Info] Layers: "
                + ", ".join(layer["path"] for layer in contract["layers"])
            )
            typer.echo(f"[Info] Grid: {contract['layers'][0]['grid_hw']}")
            typer.echo(f"[Info] Outputs: {', '.join(report['spatial']['output_names'])}")
        elif report.get("metadata_key"):
            typer.echo(
                f"[Info] CLS outputs: {', '.join(report['output_names'])}"
            )
            typer.echo(
                f"[Info] Feature dims: {report['output_dims']}"
            )
        else:
            typer.echo(f"[Info] Embed dim: {report['out_dim']}")
        typer.echo(f"[Info] Validated: {report['validated']}")
    except Exception:
        traceback.print_exc(file=tee)
        raise
    finally:
        sys.stdout = tee.terminal
        sys.stderr = original_stderr
        tee.close()
