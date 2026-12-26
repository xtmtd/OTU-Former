"""extract command - embeddings extraction."""

from __future__ import annotations

import json
import os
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
from otuformer.cli.constraints import (
    validate_eval_transform,
    validate_extract_data_options,
    validate_size_option,
)
from otuformer.constants import EVAL_TRANSFORM_CHOICES
from otuformer.embedding.similarity import (
    DEFAULT_HEATMAP_MAX_IMAGES,
    DEFAULT_MAX_SIMILARITY_IMAGES,
    HEATMAP_ORDER_MODES,
)

app = typer.Typer(
    help=(
        "Extract embedding vectors or spatial patch grids; re-read saved spatial products.\n\n"
        "Modes: embedding (default) needs images + checkpoint/ONNX; spatial image mode\n"
        "needs images + one model; spatial read needs only --spatial-input.\n\n"
        "Minimal examples:\n\n"
        "  otuformer extract --checkpoint model.pt --input-images-dir ./images --out-dir runs/vectors\n"
        "  otuformer extract --output-kind spatial --checkpoint model.pt --input-images-dir ./images --spatial-eval --out-dir runs/spatial\n"
        "  otuformer extract --output-kind spatial --spatial-input runs/spatial --spatial-eval --out-dir runs/report\n"
        "\nDocs:\n"
        f"  {docs_url('extract')}\n"
    )
)


_EVAL_TRANSFORM_CHOICES = EVAL_TRANSFORM_CHOICES


def _validate_extract_options(
    *,
    eval_transform: str,
    topk_patches: int = 20,
    attention_pooling_epochs: int = 20,
    similarity_max_images: int = DEFAULT_MAX_SIMILARITY_IMAGES,
    similarity_heatmap_order: str = "input",
    similarity_heatmap_max_images: int = DEFAULT_HEATMAP_MAX_IMAGES,
) -> None:
    """Reject extract options outside their accepted values before any output.

    Uses Typer-native validation instead of a Click-specific choice type so
    Typer builds commands the same way whether Click is installed or vendored
    by Typer. The size guards mirror otuformer.embedding.extractor; running them
    here keeps a bad --topk-patches/--attention-pooling-epochs proposal from
    clearing an overwritten --out-dir before the core rejects it.
    """
    if similarity_max_images < 0:
        raise typer.BadParameter(
            "--similarity-max-images must be 0 (disabled) or a positive image count"
        )
    if similarity_heatmap_max_images < 0:
        raise typer.BadParameter(
            "--similarity-heatmap-max-images must be zero or a positive count"
        )
    if similarity_heatmap_order not in HEATMAP_ORDER_MODES:
        raise typer.BadParameter(
            "--similarity-heatmap-order must be one of "
            + ", ".join(HEATMAP_ORDER_MODES)
        )
    try:
        validate_eval_transform(eval_transform)
        validate_size_option(topk_patches, stage="--topk-patches")
        validate_size_option(
            attention_pooling_epochs, stage="--attention-pooling-epochs"
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None


SPATIAL_LOG_PARAMETERS = (
    "output_kind",
    "spatial_input",
    "checkpoint",
    "onnx_path",
    "input_images_dir",
    "out_dir",
    "model_name",
    "feature_branch",
    "use_student",
    "feature_layers",
    "feature_aggregation",
    "feature_norm",
    "feature_norm_order",
    "feature_l2_normalize",
    "feature_l2_normalize_order",
    "spatial_layout",
    "spatial_eval",
    "spatial_eval_sample_size",
    "spatial_pca_map",
    "spatial_query_csv",
    "spatial_attention_map",
    "spatial_masks",
    "spatial_mask_geometry",
    "spatial_mask_categories",
    "spatial_mask_display",
    "spatial_map_space",
    "cpus",
    "deterministic",
    "dump_model_structure",
    "extract_size",
    "eval_transform",
    "label_csv",
    "coco_instances",
    "coco_keypoints",
    "coco_panoptic",
    "panoptic_masks_dir",
    "batch_size",
    "num_workers",
    "device",
    "seed",
    "overwrite",
)


def _cli_explicit_options(ctx: typer.Context, values: dict) -> frozenset[str]:
    """Option names the user actually typed, never parser defaults."""
    from otuformer.cli import source_is_commandline

    explicit = {
        name
        for name in values
        if source_is_commandline(ctx.get_parameter_source(name))
    }
    # --feature-branch is the canonical spelling of the legacy --use-student
    # selector, so downstream mode rules must see the same explicit signal.
    if "feature_branch" in explicit:
        explicit.add("use_student")
    return frozenset(explicit)


def _spatial_log_values(values: dict) -> dict:
    """Requested values as written: raw strings, no resolved substitution."""
    logged: dict = {}
    for name in SPATIAL_LOG_PARAMETERS:
        value = values.get(name)
        if value is None:
            logged[name] = ""
        elif isinstance(value, Path):
            logged[name] = str(value)
        else:
            logged[name] = value
    return logged


def _log_spatial_settings(request) -> None:
    contract = request.contract
    resolved = {
        "mode": request.mode,
        "input_size": request.image_size,
        "feature_layers": list(contract.layer_paths),
        "feature_aggregation": contract.aggregation,
        "feature_outputs": list(contract.representation_paths),
        "feature_norm": contract.norm,
        "feature_norm_order": contract.norm_order,
        "feature_l2_normalize": contract.l2,
        "feature_l2_normalize_order": contract.l2_order,
        "layout": request.layout,
    }
    if request.reader is not None:
        resolved.update(request.source_product, images=len(request.reader.image_keys))
    else:
        resolved.update(images=len(request.samples), eval_transform=request.eval_transform,
                        device=request.device, batch_size=request.batch_size)
        for key in ("architecture", "weight_source"):
            if key in contract.model_identity:
                resolved[key] = contract.model_identity[key]
    print("Resolved:")
    print(json.dumps(resolved, ensure_ascii=False, sort_keys=True, indent=2))


def _log_spatial_outputs(out_dir: Path, result: dict) -> None:
    from collections import Counter
    from otuformer.spatial.records import (
        FILENAME_DIAGNOSTICS, FILENAME_EVALUATION, FILENAME_MANIFEST, FILENAME_MATCHES, FILENAME_RESULTS,
    )
    from otuformer.spatial.visualization import FILENAME_MANIFEST as MAP_MANIFEST

    if manifest := result.get("manifest"):
        print(f"Features saved: {manifest['samples']} images, {manifest['views']} views "
              f"-> {out_dir / FILENAME_MANIFEST}")
        print(f"Product id: {manifest['product_id']}")
    print(f"Reports saved: {out_dir / FILENAME_RESULTS}, {out_dir / FILENAME_DIAGNOSTICS}")
    if result.get("evaluation"):
        print(f"Evaluation saved: {out_dir / FILENAME_EVALUATION}, {out_dir / FILENAME_MATCHES}")
    maps = result["envelope"].get("visualizations")
    if maps and maps["status"] == "completed":
        counts = Counter(entry["status"] for entry in maps["maps"])
        statuses = dict.fromkeys(("written", "unavailable", "failed"), 0) | counts
        totals = ", ".join(f"{count} {status}" for status, count in statuses.items())
        print(f"Maps saved: {totals} -> {out_dir / MAP_MANIFEST}")
    elif maps:
        print(f"Maps not saved: {maps.get('reason', maps['status'])}")
    print(f"Output: {out_dir}")


def _run_spatial(ctx: typer.Context, values: dict) -> None:
    """Orchestrate one spatial extraction or artifact read.

    Request resolution happens before the output directory is touched, the
    requested/resolved records are logged separately, and the completed run
    envelope is published only after the log is closed and every artifact byte
    is final.
    """
    from otuformer.cli_schema import (
        check_inputs_survive_cleanup,
        input_identities,
        verify_inputs_unchanged,
    )
    from otuformer.data.paths import is_within
    from otuformer.spatial.extractor import (
        SpatialRequestError,
        extract_spatial,
        prepare_spatial_request,
        publish_spatial_run,
        reevaluate_spatial,
    )
    from otuformer.utils.io import prepare_output_dir
    from otuformer.utils.logging import TeeLogger

    # Explicitness is judged over every declared parameter, not only the values
    # this branch forwards: a rejected embedding-only option must still be seen.
    explicit = _cli_explicit_options(ctx, ctx.params)
    log_values = _spatial_log_values(values)
    requested_params = dict(log_values)
    cli_command = format_user_command(
        ctx,
        {**requested_params, "feature_branch": values.get("feature_branch", "teacher")},
        "extract",
    )
    out_dir = Path(values.get("out_dir") or "runs/extract").expanduser()

    # Resolve the request before anything is written: a rejected mode/applicability
    # combination must not clear an existing output directory.
    try:
        request = prepare_spatial_request(
            {**values, "out_dir": out_dir}, explicit_options=explicit
        )
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from None

    protected = [snapshot.path for snapshot in request.protected_files]
    written_inputs = [*protected]
    if values.get("input_images_dir") is not None:
        written_inputs.append(Path(values["input_images_dir"]))
    if values.get("label_csv") is not None:
        written_inputs.append(Path(values["label_csv"]))
    out_target = out_dir.expanduser().resolve()
    for path in protected:
        try:
            candidate = Path(path).expanduser().resolve()
        except OSError:  # pragma: no cover - defensive
            continue
        if is_within(root=out_target, candidate=candidate):
            request.close()
            raise typer.BadParameter(
                f"--out-dir {out_target} contains the input {candidate}; choose a "
                "directory that cannot clear model, image, annotation or product data"
            )
    identities = input_identities(written_inputs)
    try:
        if bool(values.get("overwrite")):
            check_inputs_survive_cleanup(out_dir, written_inputs)
        prepare_output_dir(
            out_dir,
            overwrite=bool(values.get("overwrite")),
            protected_paths=written_inputs,
        )
        verify_inputs_unchanged(identities)
    except (ValueError, OSError) as error:
        request.close()
        raise typer.BadParameter(str(error)) from None

    from datetime import datetime, timezone
    from otuformer.data.provenance import build_spatial_run_record

    started = datetime.now(timezone.utc).isoformat()
    original_stdout, original_stderr = sys.stdout, sys.stderr
    tee = None
    failure: dict | None = None
    result: dict | None = None
    try:
        try:
            tee = TeeLogger(out_dir / "logs" / "extract.log")
            sys.stdout = tee
            sys.stderr = tee
            print(f"Command: {cli_command}")
            print("Parameters:")
            print(json.dumps(log_values, ensure_ascii=False, indent=2, sort_keys=True))
            print("-" * 80)
            cpus = int(values.get("cpus") or 0)
            if cpus > 0:
                import torch

                torch.set_num_threads(cpus)
            _log_spatial_settings(request)
            runner = reevaluate_spatial if request.mode == "read" else extract_spatial
            result = runner(request, defer_publication=True)
            _log_spatial_outputs(out_dir, result)
        except (Exception, KeyboardInterrupt) as error:
            failure = {"reason": str(error), "type": type(error).__name__}
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            if tee is not None:
                try:
                    tee.close()
                except (Exception, KeyboardInterrupt) as error:
                    if failure is None:
                        failure = {"reason": str(error), "type": type(error).__name__}

        if result is not None and failure is None:
            try:
                publish_spatial_run(out_dir, result["envelope"], include_log=True)
            except (Exception, KeyboardInterrupt) as error:
                failure = {"reason": str(error), "type": type(error).__name__}
            else:
                print(f"Run record saved: {out_dir / 'run_provenance.json'}")
                return

        status = "interrupted" if (failure or {}).get("type") == "KeyboardInterrupt" else "failed"
        record = build_spatial_run_record(
            requested={"cli_command": cli_command, **log_values},
            bundle=None,
            source_product=request.source_product,
            effective={"status": status, "mode": request.mode},
            used_files=request.protected_files,
            evaluation=None,
            status=status,
            started_at=started,
            ended_at=datetime.now(timezone.utc).isoformat(),
            artifacts=[],
            failure=failure,
        )
        publish_spatial_run(out_dir, record, include_log=True)
        if status == "interrupted":
            raise typer.Exit(code=130)
        message = (failure or {}).get("reason", "spatial extraction failed")
        raise typer.BadParameter(message)
    finally:
        request.close()

@app.callback(invoke_without_command=True)
def extract(
    ctx: typer.Context,
    input_images_dir: Path | None = typer.Option(
        None,
        "--input-images-dir",
        help=(
            "Image directory or parent directory. Required for embedding and "
            "spatial image extraction; optional in spatial artifact read mode, "
            "where it only supplies images for report overlays."
        ),
        rich_help_panel='Input and identity',
    ),
    label_csv: Path | None = typer.Option(
        None,
        "--input-data",
        "--label-csv",
        help=(
            "CSV with a required 'image' column plus optional 'label' and any other "
            "metadata. Supplying it selects the shared, strictly validated data path; "
            "it is the selector, the metadata source, and the metrics/UMAP label "
            "source. In attention-pool mode it must include labels when cached "
            "pooling weights are missing."
        ),
        rich_help_panel='Input and identity',
    ),
    coco_instances: Path | None = typer.Option(
        None,
        "--coco-instances",
        help="COCO instance annotations (boxes, polygons, RLE).",
        rich_help_panel='Input and identity',
    ),
    coco_keypoints: Path | None = typer.Option(
        None,
        "--coco-keypoints",
        help="COCO keypoint annotations.",
        rich_help_panel='Input and identity',
    ),
    coco_panoptic: Path | None = typer.Option(
        None,
        "--coco-panoptic",
        help=(
            "COCO panoptic JSON. Requires --panoptic-masks-dir."
        ),
        rich_help_panel='Input and identity',
    ),
    panoptic_masks_dir: Path | None = typer.Option(
        None,
        "--panoptic-masks-dir",
        help=(
            "Root for panoptic segment-ID PNGs, resolved from each annotation's "
            "file_name as written. Requires --coco-panoptic."
        ),
        rich_help_panel='Input and identity',
    ),
    model_name: str = typer.Option(
        "vit_tiny_patch16_224", "--model-name", help="timm backbone.",
        rich_help_panel='Input and identity',
    ),
    checkpoint: Path | None = typer.Option(
        None,
        "--checkpoint",
        help="Pretrain/finetune checkpoint. Image extraction requires a checkpoint or ONNX; spatial read needs neither.",
        rich_help_panel='Feature source',
    ),
    onnx_path: Path | None = typer.Option(
        None,
        "--onnx-path",
        help=(
            'Exported ONNX graph. Embedding: CLS graph output, legacy checkpoint override, or a fixed CLS feature graph that an explicit feature request must match exactly. Spatial: fixed multi-layer contract; cannot combine with checkpoint/model-name/feature-branch/dump overrides. Not used in spatial read.'
        ),
        rich_help_panel='Feature source',
    ),
    feature_branch: str = typer.Option(
        "teacher",
        "--feature-branch",
        help=(
            "Checkpoint branch to read: teacher (default) or student."
        ),
        rich_help_panel='Feature source',
    ),
    feature_layers: str | None = typer.Option(
        None,
        "--feature-layers",
        help=(
            "Complete backbone blocks, in request order. Omitted means the last "
            "complete block. Spatial writes one grid per requested block. Explicit "
            "checkpoint embedding selects complete-block CLS features (token zero, "
            "before prefix removal, never a projector) and combines them with "
            "--feature-aggregation and the normalization orders. Multi-layer "
            "per-layer embedding writes one table per block under "
            "layers/<block>/embeddings.csv; single, concat and mean output keep "
            "embeddings.csv. Omitted feature options keep the legacy embedding "
            "path unchanged."
        ),
        rich_help_panel='Feature source',
    ),
    feature_aggregation: str = typer.Option(
        "per-layer",
        "--feature-aggregation",
        help=(
            "How selected layers become outputs. per-layer keeps one output per "
            "complete block; concat joins the channel vectors in request order; "
            "mean averages them. concat and mean need at least two distinct "
            "resolved blocks, so a single layer uses per-layer. Spatial and "
            "feature-aware export use the same choice."
        ),
        rich_help_panel='Feature source',
    ),
    feature_norm: str = typer.Option(
        "backbone",
        "--feature-norm",
        help=(
            "Apply the backbone's final norm to each selected block ('backbone') "
            "or keep the raw block output ('none'). Applies to spatial grids and "
            "explicit complete-block CLS features, following --feature-norm-order."
        ),
        rich_help_panel='Feature source',
    ),
    feature_norm_order: str = typer.Option(
        "per-layer",
        "--feature-norm-order",
        help=(
            "Where the backbone final norm applies. per-layer normalizes each "
            "source before aggregation; after-aggregation normalizes the mean "
            "output and is only valid with --feature-aggregation mean, because "
            "concat changes the fixed norm width. Explicitly supplying it while "
            "--feature-norm none is rejected."
        ),
        rich_help_panel='Feature source',
    ),
    feature_l2_normalize: bool = typer.Option(
        False,
        "--feature-l2-normalize",
        help=(
            "L2-normalize each channel vector (epsilon 1e-12), independently of "
            "the backbone norm and of CAM heatmap min-max scaling. The enabled "
            "flag does not make the final vector unit length: per-layer L2 "
            "followed by a mean is not normalized again."
        ),
        rich_help_panel='Feature source',
    ),
    feature_l2_normalize_order: str = typer.Option(
        "per-layer",
        "--feature-l2-normalize-order",
        help=(
            "Where L2 applies. per-layer normalizes each source before "
            "aggregation; after-aggregation normalizes the concat or mean output. "
            "Explicitly supplying it while --feature-l2-normalize is disabled is "
            "rejected."
        ),
        rich_help_panel='Feature source',
    ),
    spatial_input: Path | None = typer.Option(
        None,
        "--spatial-input",
        help=(
            "Existing completed spatial product to read. Requires "
            "--output-kind spatial; no model or images are needed for numeric "
            "diagnostics, and the source product is never modified."
        ),
        rich_help_panel='Feature source',
    ),
    readout_artifact: Path | None = typer.Option(
        None, "--readout-artifact",
        help="Immutable otuformer.global-readout artifact. Requires --checkpoint and image input; writes fused_readout.csv.",
        path_type=Path, rich_help_panel="Feature source",
    ),
    extract_size: str = typer.Option(
        "auto",
        "--extract-size",
        help=(
            "Resize/crop size for extraction. 'auto' uses the checkpoint's "
            "recorded training size. "
            f"{SIZE_EXAMPLES}"
        ),
        rich_help_panel='Feature source',
    ),
    eval_transform: str = typer.Option(
        "center-crop",
        "--eval-transform",
        help=(
            "Evaluation preprocessing protocol: center-crop (Resize + CenterCrop) "
            "or whole-specimen-pad (aspect-preserving square padding). "
            "Default: center-crop for embedding output, whole-specimen-pad for "
            "spatial output; an explicit value wins in both modes."
        ),
        # The conditional default is stated above; the bare parser default would
        # read as if it applied to spatial output too.
        show_default=False,
        rich_help_panel='Feature source',
    ),
    tta_scales: list[int] = typer.Option(
        [],
        "--tta-scales",
        help=(
            "Additional absolute square input side lengths for deterministic "
            "multi-scale global descriptor extraction. The base size is always "
            "encoded first, followed by these values in request order; each value "
            "must be unique, positive and divisible by the model patch size. "
            "Each view is rebuilt from the decoded source image with the same "
            "eval transform, then normalized and mean-L2 fused. PyTorch "
            "embedding extraction only; no scales retains single-view output."
        ),
        rich_help_panel='Feature source',
    ),
    token_mode: str = typer.Option(
        "cls",
        "--token-mode",
        help=(
            "Embedding token mode. cls=raw CLS token (the comparison baseline for "
            "unseen classes, cross-dataset transfer, and general morphology); "
            "patch-topk=top-K patch tokens + PCA; attention-pool=learned query pooling "
            "over patch tokens."
        ),
        rich_help_panel='Embedding output and evaluation',
    ),
    topk_patches: int = typer.Option(
        20,
        "--topk-patches",
        help="Top-K patch tokens for patch-topk mode (common: 10/20/30).",
        rich_help_panel='Embedding output and evaluation',
    ),
    use_projector_output: bool = typer.Option(
        False,
        "--use-projector-output",
        help=(
            "Use SSL projector output for SSL checkpoints, or the ArcFace embedding "
            "for fine-tune checkpoints; useful for fine-tuned-class retrieval and "
            "closed-set clustering."
        ),
        rich_help_panel='Embedding output and evaluation',
    ),
    attention_pooling_type: str = typer.Option(
        "lightweight",
        "--attention-pooling-type",
        help=(
            "Attention pooling type: lightweight uses one attention query per "
            "class over patch tokens and needs the fewest labelled rows; "
            "multihead runs several attention heads for more capacity and needs "
            "more rows; gated learns a gate between pooled patch evidence and "
            "the CLS token."
        ),
        rich_help_panel='Embedding output and evaluation',
    ),
    attention_pooling_epochs: int = typer.Option(
        20,
        "--attention-pooling-epochs",
        help=(
            "Epochs to finetune attention query when no cached pooling checkpoint is found."
        ),
        rich_help_panel='Embedding output and evaluation',
    ),
    metrics_sample_size: int = typer.Option(
        10000,
        "--metrics-sample-size",
        help="Max samples for metrics and UMAP evaluation (<=0 means no cap).",
        rich_help_panel='Embedding output and evaluation',
    ),
    umap_n_neighbors: int = typer.Option(
        15, "--umap-n-neighbors", help="UMAP n_neighbors.",
        rich_help_panel='Embedding output and evaluation',
    ),
    umap_min_dist: float = typer.Option(0.1, "--umap-min-dist", help="UMAP min_dist.",
        rich_help_panel='Embedding output and evaluation',
    ),
    umap_metric: str = typer.Option(
        "cosine",
        "--umap-metric",
        help="Distance metric for UMAP projection. Common choices: cosine, euclidean.",
        rich_help_panel='Embedding output and evaluation',
    ),
    visualize_class_number: int = typer.Option(
        20,
        "--visualize-class-number",
        help="Max classes to show in UMAP plot.",
        rich_help_panel='Embedding output and evaluation',
    ),
    disable_umap: bool = typer.Option(
        False,
        "--disable-umap",
        help="Skip UMAP generation even when --input-data is provided.",
        rich_help_panel='Embedding output and evaluation',
    ),
    similarity_max_images: int = typer.Option(
        DEFAULT_MAX_SIMILARITY_IMAGES,
        "--similarity-max-images",
        help=(
            "Embedding only. 0 (default) disables the all-pairs cosine matrix and "
            "heatmap; a positive value enables them and bounds the selected image "
            "count, checked before allocation. Above the bound both products are "
            "unavailable and embeddings.csv is kept."
        ),
        rich_help_panel='Embedding output and evaluation',
    ),
    similarity_heatmap_order: str = typer.Option(
        "input",
        "--similarity-heatmap-order",
        help=(
            "Embedding only; requires a positive --similarity-max-images. Heatmap "
            "display order: input (embeddings.csv row order) or hierarchical "
            "(average-linkage cosine distance). Display only; the matrix values and "
            "stored order are unchanged."
        ),
        rich_help_panel='Embedding output and evaluation',
    ),
    similarity_heatmap_max_images: int = typer.Option(
        DEFAULT_HEATMAP_MAX_IMAGES,
        "--similarity-heatmap-max-images",
        help=(
            "Embedding only; requires a positive --similarity-max-images. Skip the "
            "heatmap above this selected image count; the complete matrix is still "
            "written. No subset is ever displayed."
        ),
        rich_help_panel='Embedding output and evaluation',
    ),
    spatial_layout: str = typer.Option(
        "per-image",
        "--spatial-layout",
        help=(
            "Spatial extraction only. 'per-image' writes one uncompressed NPZ per "
            "sample; 'sharded' writes bounded NPY shards. Both share one reader."
        ),
        rich_help_panel='Spatial output and diagnostics',
    ),
    spatial_eval: bool = typer.Option(
        False,
        "--spatial-eval",
        help=(
            "Spatial only: evaluate frozen same-image cross-view correspondence "
            "(spatial-geometry-v1). Image mode saves paired views; read mode reuses "
            "the saved plan without model inference."
        ),
        rich_help_panel='Spatial output and diagnostics',
    ),
    spatial_eval_sample_size: int = typer.Option(
        100,
        "--spatial-eval-sample-size",
        help=(
            "Spatial evaluation only. Maximum number of deterministically selected "
            "images for correspondence. Rejected in read mode; use --input-data there."
        ),
        rich_help_panel='Spatial output and diagnostics',
    ),
    spatial_pca_map: bool = typer.Option(
        False,
        "--spatial-pca-map",
        help=(
            "Spatial only. Per-image, per-selected-layer PCA RGB map of that image's "
            "patch features; each component is scaled independently to [0,1]."
        ),
        rich_help_panel='Spatial output and diagnostics',
    ),
    spatial_query_csv: Path | None = typer.Option(
        None,
        "--spatial-query-csv",
        help=(
            "Spatial only. Coordinate CSV with image,x,y rows (at most one per "
            "selected image, integer original-image pixel indices: (0,0) is the center of the upper-left pixel). Requests a "
            "query-patch cosine similarity map per image and layer."
        ),
        rich_help_panel='Spatial output and diagnostics',
    ),
    spatial_attention_map: bool = typer.Option(
        False,
        "--spatial-attention-map",
        help=(
            "Spatial only. CLS-to-patch attention map averaged over heads for each "
            "selected layer. Available for checkpoint extraction; ONNX graphs and "
            "stored-product reads report it unavailable, and no substitute signal "
            "is rendered."
        ),
        rich_help_panel='Spatial output and diagnostics',
    ),
    spatial_map_space: str = typer.Option(
        "source",
        "--spatial-map-space",
        help=(
            "Spatial only. Coordinate frame of rendered maps: source renders on "
            "the original image canvas through the recorded geometry (outside the "
            "view support stays transparent), view renders the preprocessed "
            "square view, both writes each figure twice."
        ),
        rich_help_panel='Spatial output and diagnostics',
    ),
    spatial_masks: bool = typer.Option(
        False,
        "--spatial-masks",
        help=(
            "Spatial only. Overlay or filter rendered maps with stored COCO "
            "annotation masks (union of all valid instances unless categories are "
            "selected). Requires an annotation source."
        ),
        rich_help_panel='Spatial output and diagnostics',
    ),
    spatial_mask_geometry: str = typer.Option(
        "segmentation",
        "--spatial-mask-geometry",
        help=(
            "Spatial mask source: segmentation (polygon/RLE, default) or bbox. "
            "Bbox is never used as a fallback for missing or invalid segmentation."
        ),
        rich_help_panel='Spatial output and diagnostics',
    ),
    spatial_mask_categories: str | None = typer.Option(
        None,
        "--spatial-mask-categories",
        help=(
            "Optional comma-separated category ids or names; annotations are "
            "filtered before the union mask is built."
        ),
        rich_help_panel='Spatial output and diagnostics',
    ),
    spatial_mask_display: str = typer.Option(
        "overlay",
        "--spatial-mask-display",
        help=(
            "Spatial mask display: overlay outlines the mapped support, filter "
            "neutralizes unsupported patches. Neither changes feature values."
        ),
        rich_help_panel='Spatial output and diagnostics',
    ),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size.",
        rich_help_panel="Runtime and reproducibility",
    ),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers.",
        rich_help_panel="Runtime and reproducibility",
    ),
    cpus: int = typer.Option(
        8,
        "--cpus",
        help=(
            "CPU threads for PyTorch/MKL in every extraction mode; for spatial "
            "output it also bounds the per-image/layer visualization workers. "
            "<=0 leaves PyTorch's thread count unchanged and uses one "
            "visualization worker."
        ),
        rich_help_panel="Runtime and reproducibility",
    ),
    device: str = typer.Option(
        "auto", "--device", help="Device: auto | cpu | cuda | mps.",
        rich_help_panel="Runtime and reproducibility",
    ),
    seed: int = typer.Option(42, "--seed", help="Random seed.",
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
        Path("runs/extract"), "--out-dir", help="Output directory.",
        rich_help_panel='Output and safety',
    ),
    output_kind: str = typer.Option(
        "embedding",
        "--output-kind",
        help=(
            "Product to write: 'embedding' keeps the existing vector output; "
            "'spatial' writes complete backbone-block feature grids with "
            "geometry and diagnostics. No option switches it implicitly."
        ),
        rich_help_panel='Output and safety',
    ),
    dump_model_structure: bool = typer.Option(
        False,
        "--dump-model-structure",
        help=(
            "Checkpoint structure discovery: write module paths and block eligibility "
            "to model_layers.txt. With images it continues extraction; with no image "
            "or data input it stops after the report (CPU, no inference). Rejected "
            "for ONNX/read."
        ),
        rich_help_panel='Output and safety',
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Clear an existing non-empty output directory.",
        rich_help_panel='Output and safety',
    ),
) -> None:
    if ctx.invoked_subcommand is not None:
        return

    use_student = resolve_feature_branch(ctx, feature_branch)

    # A checkpoint plus --dump-model-structure and no image/data input is a
    # structure-only report: no images, no inference, no extraction products.
    structure_only = (
        dump_model_structure
        and input_images_dir is None
        and label_csv is None
        and coco_instances is None
        and coco_keypoints is None
        and coco_panoptic is None
        and panoptic_masks_dir is None
        and spatial_input is None
    )
    if deterministic and (
        structure_only or spatial_input is not None or onnx_path is not None
    ):
        raise typer.BadParameter(
            "--deterministic is not supported for structure-only reports, cached "
            "spatial reads or ONNX execution; use a PyTorch checkpoint image mode"
        )
    if tta_scales and (structure_only or spatial_input is not None or output_kind != "embedding"):
        raise typer.BadParameter(
            "--tta-scales is supported only for PyTorch online embedding "
            "extraction; spatial output/read, structure-only reports, ONNX and "
            "offline table operations do not acquire multi-scale inference"
        )
    if deterministic:
        try:
            from otuformer.utils.reproducibility import preflight_deterministic_runtime

            preflight_deterministic_runtime(True, device=device)
        except (ValueError, RuntimeError) as exc:
            raise typer.BadParameter(str(exc)) from exc
    if structure_only:
        _run_model_structure_dump(
            ctx,
            checkpoint=checkpoint,
            onnx_path=onnx_path,
            model_name=model_name,
            use_student=use_student,
            out_dir=out_dir,
            overwrite=overwrite,
            device=device,
            output_kind=output_kind,
        )
        return

    if readout_artifact is not None:
        if input_images_dir is None:
            raise typer.BadParameter(
                "--readout-artifact requires --input-images-dir"
            )
        if onnx_path is None and checkpoint is None:
            raise typer.BadParameter(
                "--readout-artifact requires --checkpoint unless --onnx-path is supplied"
            )
        if output_kind != "embedding":
            raise typer.BadParameter(
                "--readout-artifact selects a CLS image extraction; it cannot be "
                "combined with --output-kind spatial"
            )
        if token_mode != "cls" or use_projector_output:
            raise typer.BadParameter(
                "--readout-artifact requires --token-mode cls without "
                "--use-projector-output"
            )
        explicit_readout = _cli_explicit_options(ctx, ctx.params)
        if explicit_readout.intersection(
            {
                "feature_layers", "feature_aggregation", "feature_norm",
                "feature_norm_order", "feature_l2_normalize",
                "feature_l2_normalize_order",
            }
        ):
            raise typer.BadParameter(
                "--readout-artifact uses the artifact's fixed contract; explicit "
                "feature controls are not accepted"
            )

    if output_kind != "spatial":
        from otuformer.spatial.request import validate_extract_mode_options

        try:
            explicit = _cli_explicit_options(ctx, ctx.params)
            validate_extract_mode_options(
                dict(output_kind=output_kind, spatial_input=spatial_input,
                     feature_layers=feature_layers, onnx_path=onnx_path,
                     token_mode=token_mode, use_projector_output=use_projector_output,
                     feature_aggregation=(
                         feature_aggregation
                         if "feature_aggregation" in explicit else None
                     ),
                     feature_norm=feature_norm if "feature_norm" in explicit else None,
                     feature_norm_order=(
                         feature_norm_order
                         if "feature_norm_order" in explicit else None
                     ),
                     feature_l2_normalize=(
                         feature_l2_normalize
                         if "feature_l2_normalize" in explicit else None
                     ),
                     feature_l2_normalize_order=(
                         feature_l2_normalize_order
                         if "feature_l2_normalize_order" in explicit else None
                     )),
                explicit_options=explicit,
            )
        except ValueError as error:
            raise typer.BadParameter(str(error)) from None
        if input_images_dir is None:
            raise typer.BadParameter(
                "--input-images-dir is required for embedding extraction; a "
                "structure-only report needs --dump-model-structure with no image "
                "or data input"
            )

    if spatial_input is not None and output_kind != "spatial":
        raise typer.BadParameter(
            "--spatial-input reads an existing spatial product and requires "
            "--output-kind spatial; add it, or drop --spatial-input for the "
            "default embedding extraction"
        )

    if output_kind == "spatial":
        _run_spatial(
            ctx,
            {
                "output_kind": output_kind,
                "spatial_input": spatial_input,
                "checkpoint": checkpoint,
                "onnx_path": onnx_path,
                "input_images_dir": input_images_dir,
                "out_dir": out_dir,
                "model_name": model_name,
                "use_student": use_student,
                "feature_layers": feature_layers,
                "feature_aggregation": feature_aggregation,
                "feature_norm": feature_norm,
                "feature_norm_order": feature_norm_order,
                "feature_l2_normalize": feature_l2_normalize,
                "feature_l2_normalize_order": feature_l2_normalize_order,
                "spatial_layout": spatial_layout,
                "spatial_eval": spatial_eval,
                "spatial_eval_sample_size": spatial_eval_sample_size,
                "spatial_pca_map": spatial_pca_map,
                "spatial_query_csv": spatial_query_csv,
                "spatial_attention_map": spatial_attention_map,
                "spatial_masks": spatial_masks,
                "spatial_mask_geometry": spatial_mask_geometry,
                "spatial_mask_categories": spatial_mask_categories,
                "spatial_mask_display": spatial_mask_display,
                "spatial_map_space": spatial_map_space,
                "cpus": cpus,
                "dump_model_structure": dump_model_structure,
                "extract_size": extract_size,
                "eval_transform": eval_transform,
                "token_mode": token_mode,
                "topk_patches": topk_patches,
                "use_projector_output": use_projector_output,
                "attention_pooling_type": attention_pooling_type,
                "attention_pooling_epochs": attention_pooling_epochs,
                "metrics_sample_size": metrics_sample_size,
                "umap_n_neighbors": umap_n_neighbors,
                "umap_min_dist": umap_min_dist,
                "umap_metric": umap_metric,
                "visualize_class_number": visualize_class_number,
                "disable_umap": disable_umap,
                "label_csv": label_csv,
                "coco_instances": coco_instances,
                "coco_keypoints": coco_keypoints,
                "coco_panoptic": coco_panoptic,
                "panoptic_masks_dir": panoptic_masks_dir,
                "batch_size": batch_size,
                "num_workers": num_workers,
                "device": device,
                "seed": seed,
                "deterministic": deterministic,
                "overwrite": overwrite,
            },
        )
        return

    _validate_extract_options(
        eval_transform=eval_transform,
        topk_patches=topk_patches,
        attention_pooling_epochs=attention_pooling_epochs,
        similarity_max_images=similarity_max_images,
        similarity_heatmap_order=similarity_heatmap_order,
        similarity_heatmap_max_images=similarity_heatmap_max_images,
    )
    if similarity_max_images == 0 and _cli_explicit_options(
        ctx, ctx.params
    ) & {"similarity_heatmap_order", "similarity_heatmap_max_images"}:
        raise typer.BadParameter(
            "--similarity-heatmap-order and --similarity-heatmap-max-images need "
            "the matrix enabled: pass --similarity-max-images N (positive)"
        )

    try:
        validate_extract_data_options(
            label_csv=label_csv,
            coco_instances=coco_instances,
            coco_keypoints=coco_keypoints,
            coco_panoptic=coco_panoptic,
            panoptic_masks_dir=panoptic_masks_dir,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None

    readout_onnx = False
    if onnx_path is not None:
        try:
            import onnx as _onnx_mod
            from otuformer.constants import GLOBAL_READOUT_BINDING_METADATA_KEY
            _proto_keys = {
                entry.key
                for entry in _onnx_mod.load(
                    str(Path(onnx_path)), load_external_data=False
                ).metadata_props
            }
            readout_onnx = GLOBAL_READOUT_BINDING_METADATA_KEY in _proto_keys
        except Exception:
            readout_onnx = False
    new_data = _new_data_inputs(
        label_csv=label_csv,
        coco_instances=coco_instances,
        coco_keypoints=coco_keypoints,
        coco_panoptic=coco_panoptic,
        panoptic_masks_dir=panoptic_masks_dir,
    )
    if new_data or readout_artifact is not None or readout_onnx or tta_scales:
        reader_inputs = dict(new_data) if new_data else {}
        new_params = dict(
            output_kind=output_kind,
            cpus=cpus,
            checkpoint=str(checkpoint) if checkpoint is not None else "",
            input_images_dir=str(input_images_dir),
            out_dir=str(out_dir),
            overwrite=overwrite,
            model_name=model_name,
            extract_size=extract_size,
            eval_transform=eval_transform,
            use_projector_output=use_projector_output,
            use_student=use_student,
            token_mode=token_mode,
            readout_artifact=str(readout_artifact) if readout_artifact is not None else "",
            feature_layers=feature_layers,
            feature_aggregation=feature_aggregation,
            feature_norm=feature_norm,
            feature_norm_order=feature_norm_order,
            feature_l2_normalize=feature_l2_normalize,
            feature_l2_normalize_order=feature_l2_normalize_order,
            dump_model_structure=dump_model_structure,
            topk_patches=topk_patches,
            attention_pooling_type=attention_pooling_type,
            attention_pooling_epochs=attention_pooling_epochs,
            metrics_sample_size=metrics_sample_size,
            umap_n_neighbors=umap_n_neighbors,
            umap_min_dist=umap_min_dist,
            umap_metric=umap_metric,
            visualize_class_number=visualize_class_number,
            disable_umap=disable_umap,
            similarity_max_images=similarity_max_images,
            similarity_heatmap_order=similarity_heatmap_order,
            similarity_heatmap_max_images=similarity_heatmap_max_images,
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
            seed=seed,
            deterministic=deterministic,
            onnx_path=str(onnx_path) if onnx_path is not None else "",
            label_csv=str(label_csv) if label_csv is not None else "",
            coco_instances=str(coco_instances) if coco_instances is not None else "",
            coco_keypoints=str(coco_keypoints) if coco_keypoints is not None else "",
            coco_panoptic=str(coco_panoptic) if coco_panoptic is not None else "",
            panoptic_masks_dir=(
                str(panoptic_masks_dir) if panoptic_masks_dir is not None else ""
            ),
            tta_scales=list(tta_scales),
        )
        settings = dict(new_params)
        # One CSV is the selector and the metadata source on this path.
        settings["manifest"] = label_csv
        settings["label_csv"] = label_csv
        settings["checkpoint"] = checkpoint
        settings["onnx_path"] = onnx_path
        settings["readout_artifact"] = (
            str(readout_artifact) if readout_artifact is not None else None
        )
        settings["extract_size"] = _parse_size(extract_size, stage="--extract-size")
        explicit = _cli_explicit_options(ctx, ctx.params)
        for name in (
            "feature_aggregation",
            "feature_norm",
            "feature_norm_order",
            "feature_l2_normalize",
            "feature_l2_normalize_order",
        ):
            if name not in explicit:
                settings[name] = None
        settings["cli_command"] = format_user_command(
            ctx, {**new_params, "feature_branch": feature_branch}, "extract"
        )
        _run_new_data_path(
            settings=settings, inputs=reader_inputs, params=new_params
        )
        return

    from otuformer.cli_schema import (
        check_inputs_survive_cleanup,
        input_identities,
        verify_inputs_unchanged,
    )
    from otuformer.embedding.extractor import extract_embeddings, extraction_image_paths
    from otuformer.utils.io import prepare_output_dir, write_csv

    # CSV/COCO inputs already returned through the strict records path above.
    # Legacy extraction permits output below the image root, never clearing it.
    from otuformer.data.paths import is_within

    # The entry the user typed is what must survive: `--input-images-dir out/via`
    # stays unusable once cleanup removes `out/via`, even though the directory it
    # pointed at is untouched. Both are recorded, so the post-check sees either loss.
    # The model inputs are read by this run too. Enumerated before anything is
    # cleared, with the same helpers the shared path uses, so a checkpoint, graph,
    # external tensor or reusable pooling file inside the output directory is
    # refused instead of deleted.
    pool_stem = checkpoint.stem if checkpoint is not None else "model"
    attention_pooling_checkpoint = (
        out_dir / "checkpoints" / f"{pool_stem}.{attention_pooling_type}_pooling.pth"
    )
    model_inputs: list[Path] = []
    try:
        requested_size = _parse_size(extract_size, stage="--extract-size")
        explicit = _cli_explicit_options(ctx, ctx.params)
        _preflight_extract_model({
            "checkpoint": checkpoint, "onnx_path": onnx_path,
            "token_mode": token_mode, "attention_pooling_type": attention_pooling_type,
            "extract_size": requested_size,
            "tta_scales": list(tta_scales),
            "output_kind": output_kind,
            "eval_transform": eval_transform,
            "feature_layers": feature_layers,
            "feature_aggregation": (
                feature_aggregation if "feature_aggregation" in explicit else None
            ),
            "feature_norm": feature_norm if "feature_norm" in explicit else None,
            "feature_norm_order": (
                feature_norm_order if "feature_norm_order" in explicit else None
            ),
            "feature_l2_normalize": (
                feature_l2_normalize if "feature_l2_normalize" in explicit else None
            ),
            "feature_l2_normalize_order": (
                feature_l2_normalize_order
                if "feature_l2_normalize_order" in explicit
                else None
            ),
            "use_projector_output": use_projector_output,
            "use_student": use_student,
            "model_name": model_name,
        })
        selected_images = extraction_image_paths(input_images_dir, label_csv)
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from None
    if checkpoint is not None:
        model_inputs.append(Path(checkpoint))
    if onnx_path is not None:
        model_inputs.extend(_onnx_input_paths(Path(onnx_path)))
    if token_mode == "attention-pool":
        model_inputs.extend(
            _pool_candidate_paths(
                out_dir,
                {
                    "attention_pooling_type": attention_pooling_type,
                    "checkpoint": checkpoint,
                },
            )
        )
    written_inputs = [
        input_images_dir,
        *([label_csv] if label_csv is not None else []),
        *model_inputs,
        *selected_images,
    ]
    identities = input_identities(written_inputs)
    # The written entries are checked, not only their targets, so an input reached
    # through a link inside the output directory is refused before anything is
    # cleared. An --out-dir inside the image root stays supported, because checking
    # the entry there finds nothing inside the output directory.
    try:
        if overwrite:
            check_inputs_survive_cleanup(out_dir, written_inputs)
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from None
    out_target = Path(out_dir).expanduser().resolve()
    images_root = Path(input_images_dir).expanduser().resolve()
    # Reject output equal to or containing the image root, not output below it.
    if is_within(root=out_target, candidate=images_root):
        raise typer.BadParameter(
            f"--out-dir {out_target} would clear the image root {images_root}; "
            "choose a directory outside it"
        )
    try:
        prepare_output_dir(out_dir, overwrite=overwrite, protected_paths=written_inputs)
        verify_inputs_unchanged(identities)
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from None

    from otuformer.utils.logging import TeeLogger

    tee = TeeLogger(out_dir / "logs" / "extract.log")
    original_stderr = sys.stderr
    sys.stdout = tee
    sys.stderr = tee
    try:
        params = dict(
            output_kind=output_kind,
            cpus=cpus,
            checkpoint=str(checkpoint) if checkpoint is not None else "",
            input_images_dir=str(input_images_dir),
            out_dir=str(out_dir),
            overwrite=overwrite,
            model_name=model_name,
            extract_size=extract_size,
            eval_transform=eval_transform,
            use_projector_output=use_projector_output,
            use_student=use_student,
            token_mode=token_mode,
            readout_artifact=str(readout_artifact) if readout_artifact is not None else "",
            feature_layers=feature_layers,
            feature_aggregation=feature_aggregation,
            feature_norm=feature_norm,
            feature_norm_order=feature_norm_order,
            feature_l2_normalize=feature_l2_normalize,
            feature_l2_normalize_order=feature_l2_normalize_order,
            dump_model_structure=dump_model_structure,
            topk_patches=topk_patches,
            attention_pooling_type=attention_pooling_type,
            attention_pooling_epochs=attention_pooling_epochs,
            label_csv=str(label_csv) if label_csv is not None else "",
            metrics_sample_size=metrics_sample_size,
            umap_n_neighbors=umap_n_neighbors,
            umap_min_dist=umap_min_dist,
            umap_metric=umap_metric,
            visualize_class_number=visualize_class_number,
            disable_umap=disable_umap,
            similarity_max_images=similarity_max_images,
            similarity_heatmap_order=similarity_heatmap_order,
            similarity_heatmap_max_images=similarity_heatmap_max_images,
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
            seed=seed,
            deterministic=deterministic,
            onnx_path=str(onnx_path) if onnx_path is not None else "",
            tta_scales=list(tta_scales),
        )
        params["attention_pooling_checkpoint"] = str(attention_pooling_checkpoint)
        cli_command = format_user_command(ctx, params, "extract")
        print(f"Command: {cli_command}")
        print("Parameters:")
        print(json.dumps(params, ensure_ascii=False, indent=2, sort_keys=True))
        print("-" * 80)
        if cpus > 0:
            import torch

            torch.set_num_threads(cpus)

        explicit = _cli_explicit_options(ctx, ctx.params)
        outputs: dict = {}
        feature_controls = {
            name: value
            for name, value in (
                ("feature_aggregation", feature_aggregation),
                ("feature_norm", feature_norm),
                ("feature_norm_order", feature_norm_order),
                ("feature_l2_normalize", feature_l2_normalize),
                ("feature_l2_normalize_order", feature_l2_normalize_order),
            )
            if name in explicit
        }
        model_structure = (
            {"model_structure_path": out_dir / "model_layers.txt"}
            if dump_model_structure
            else {}
        )
        if feature_controls or feature_layers is not None:
            from otuformer.embedding.extractor import _extract_embeddings_result

            result = _extract_embeddings_result(
                checkpoint_path=checkpoint,
                images_dir=input_images_dir,
                model_name=model_name,
                extract_size=requested_size,
                batch_size=batch_size,
                device=device,
                num_workers=num_workers,
                use_projector_output=use_projector_output,
                use_student=use_student,
                token_mode=token_mode,
                topk_patches=topk_patches,
                attention_pooling_type=attention_pooling_type,
                attention_pooling_epochs=attention_pooling_epochs,
                attention_train_csv=label_csv,
                seed=seed,
                extract_csv=label_csv,
                attention_pooling_checkpoint_path=attention_pooling_checkpoint,
                onnx_path=onnx_path,
                eval_transform=eval_transform,
                deterministic=deterministic,
                tta_scales=list(tta_scales),
                **(
                    {"feature_layers": feature_layers}
                    if feature_layers is not None
                    else {}
                ),
                **feature_controls,
                **model_structure,
            )
            outputs = result.effective.get("feature_outputs") or {}
            if result.frames is not None:
                tables = {
                    outputs[identifier]["table"]: frame
                    for identifier, frame in result.frames.items()
                }
            elif result.frame is not None:
                tables = {"embeddings.csv": result.frame}
            else:  # pragma: no cover - the core never returns nothing
                raise ValueError("extraction returned no feature table")
        else:
            tables = {
                "embeddings.csv": extract_embeddings(
                    checkpoint_path=checkpoint,
                    images_dir=input_images_dir,
                    model_name=model_name,
                    extract_size=requested_size,
                    batch_size=batch_size,
                    device=device,
                    num_workers=num_workers,
                    use_projector_output=use_projector_output,
                    use_student=use_student,
                    token_mode=token_mode,
                    topk_patches=topk_patches,
                    attention_pooling_type=attention_pooling_type,
                    attention_pooling_epochs=attention_pooling_epochs,
                    attention_train_csv=label_csv,
                    seed=seed,
                    extract_csv=label_csv,
                    attention_pooling_checkpoint_path=attention_pooling_checkpoint,
                    onnx_path=onnx_path,
                    eval_transform=eval_transform,
                    deterministic=deterministic,
                    tta_scales=list(tta_scales),
                    **(
                        {"model_structure_path": out_dir / "model_layers.txt"}
                        if dump_model_structure
                        else {}
                    ),
                )
            }
        table_labels = {
            entry["table"]: identifier
            for identifier, entry in (outputs or {}).items()
            if isinstance(entry, dict)
        }
        for relative, table in tables.items():
            table_path = out_dir / relative
            table_path.parent.mkdir(parents=True, exist_ok=True)
            write_csv(table, table_path)
            print(
                f"Embeddings saved to: {table_path} ({len(table)} samples, "
                f"{table_labels.get(relative) or 'legacy embedding'})"
            )
            _write_embedding_table_products(
                table_path.parent,
                table,
                label=table_labels.get(relative),
                label_csv=label_csv,
                similarity_max_images=similarity_max_images,
                similarity_heatmap_order=similarity_heatmap_order,
                similarity_heatmap_max_images=similarity_heatmap_max_images,
                metrics_sample_size=metrics_sample_size,
                seed=seed,
                visualize_class_number=visualize_class_number,
                disable_umap=disable_umap,
                umap_n_neighbors=umap_n_neighbors,
                umap_min_dist=umap_min_dist,
                umap_metric=umap_metric,
            )

    except Exception:
        traceback.print_exc(file=tee)
        raise
    finally:
        sys.stdout = tee.terminal
        sys.stderr = original_stderr
        tee.close()


def _run_model_structure_dump(
    ctx: typer.Context,
    *,
    checkpoint: Path | None,
    onnx_path: Path | None,
    model_name: str,
    use_student: bool,
    out_dir: Path,
    overwrite: bool,
    device: str,
    output_kind: str,
) -> None:
    """Write model_layers.txt for a checkpoint without images or inference.

    The report is mode-independent (both eligibility columns are always listed),
    so ``--output-kind`` only describes the run that was requested; the resolved
    device is CPU because structure discovery reads no pixels.
    """
    from otuformer.cli_schema import (
        check_inputs_survive_cleanup,
        input_identities,
        verify_inputs_unchanged,
    )
    from otuformer.data.paths import is_within
    from otuformer.utils.io import prepare_output_dir
    from otuformer.utils.logging import TeeLogger

    if onnx_path is not None:
        raise typer.BadParameter(
            "--dump-model-structure requires --checkpoint, not --onnx-path: an "
            "ONNX graph already declares its exported layers"
        )
    if checkpoint is None:
        raise typer.BadParameter(
            "--dump-model-structure needs --checkpoint; add the model path"
        )
    checkpoint = Path(checkpoint).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    out_dir = Path(out_dir).expanduser()
    try:
        out_target = out_dir.resolve()
        checkpoint_target = checkpoint.resolve()
    except OSError as error:  # pragma: no cover - defensive
        raise typer.BadParameter(str(error)) from None
    if is_within(root=out_target, candidate=checkpoint_target):
        raise typer.BadParameter(
            f"--out-dir {out_target} contains the checkpoint {checkpoint}; choose a "
            "directory that cannot clear model data"
        )
    identities = input_identities([checkpoint])
    try:
        if overwrite:
            check_inputs_survive_cleanup(out_dir, [checkpoint])
        prepare_output_dir(out_dir, overwrite=overwrite, protected_paths=[checkpoint])
        verify_inputs_unchanged(identities)
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from None

    params = {
        "mode": "model_structure",
        "output_kind": output_kind,
        "checkpoint": str(checkpoint),
        "model_name": model_name,
        "use_student": use_student,
        "dump_model_structure": True,
        "device": device,
        "out_dir": str(out_dir),
        "overwrite": overwrite,
    }
    tee = TeeLogger(out_dir / "logs" / "extract.log")
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = tee
    sys.stderr = tee
    try:
        print(f"Command: {format_user_command(ctx, params, 'extract')}")
        print("Parameters:")
        print(json.dumps(params, ensure_ascii=False, indent=2, sort_keys=True))
        print("-" * 80)
        from otuformer.embedding.extractor import _load_model
        from otuformer.vision.features import write_model_layers
        import torch

        model, _ = _load_model(
            checkpoint, model_name, torch.device("cpu"), use_student=use_student
        )
        path = write_model_layers(out_dir / "model_layers.txt", model.backbone)
        from otuformer.utils.logging import log_block

        log_block("Resolved", {"mode": "model_structure", "device": "cpu"})
        print(f"Model layers written to: {path}")
    except BaseException:
        traceback.print_exc(file=tee)
        raise
    finally:
        sys.stdout, sys.stderr = original_stdout, original_stderr
        tee.close()


# --- shared v2 data path --------------------------------------------------

class _RecordedFailure(Exception):
    """A failure whose run record was already written by the caller."""


def _new_data_inputs(*, label_csv=None, **values) -> dict[str, Path]:
    """Reader inputs for the shared path; the CSV is the ``manifest`` selector."""
    merged = {"manifest": label_csv, **values}
    return {name: Path(value) for name, value in merged.items() if value is not None}


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _artifact_entry(out_dir: Path, path: Path, rows: int | None = None) -> dict:
    import hashlib

    entry = {
        "path": Path(path).relative_to(out_dir).as_posix(),
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "bytes": Path(path).stat().st_size,
    }
    if rows is not None:
        entry["rows"] = int(rows)
    return entry


def _write_similarity_products(
    out_dir: Path,
    frame,
    *,
    max_images: int,
    heatmap_order: str,
    heatmap_max_images: int,
    label: str | None = None,
) -> dict:
    """Publish the auxiliary similarity products; never fail the extraction."""
    from otuformer.embedding.similarity import write_similarity_outputs

    try:
        status = write_similarity_outputs(
            out_dir,
            frame,
            heatmap_order=heatmap_order,
            heatmap_max_images=heatmap_max_images,
            max_images=max_images,
        )
    except Exception as error:  # noqa: BLE001 - auxiliary product
        print(f"[Warning] similarity products failed: {error}")
        return {
            "status": "unavailable",
            "reason": str(error)[:200],
            "samples": len(frame),
            "max_images": max_images,
        }
    prefix = _table_label(label)
    if status["status"] == "written":
        print(
            f"Similarity matrix saved to: {out_dir / status['matrix']['path']}"
            f"{' (' + label + ')' if label else ''}"
        )
        if status["heatmap"]["status"] == "written":
            print(
                f"Similarity heatmap saved to: {out_dir / status['heatmap']['path']}"
                f"{' (' + label + ')' if label else ''}"
            )
        else:
            print(f"[Info] Similarity heatmap skipped: {status['heatmap']['reason']}")
    elif status["status"] == "not_requested":
        print(
            f"[Info] {prefix}Similarity matrix not requested; pass "
            "--similarity-max-images N (positive) to enable it."
        )
    else:
        print(f"[Info] {prefix}Similarity products unavailable: {status['reason']}")
    return status


def _table_label(label: str | None) -> str:
    """Prefix a table's log lines with its representation id, when it has one."""
    return f"{label}: " if label else ""


def _write_embedding_table_products(
    directory: Path,
    df,
    *,
    label: str | None = None,
    label_csv: Path | None,
    similarity_max_images: int,
    similarity_heatmap_order: str,
    similarity_heatmap_max_images: int,
    metrics_sample_size: int,
    seed: int,
    visualize_class_number: int,
    disable_umap: bool,
    umap_n_neighbors: int,
    umap_min_dist: float,
    umap_metric: str,
) -> None:
    """Write one table's similarity/metrics/UMAP products into its directory.

    Each output table owns its own products, so a multi-layer run repeats this
    work once per representation instead of claiming one global diagnostic.
    """
    prefix = _table_label(label)
    similarity_status = _write_similarity_products(
        directory,
        df,
        max_images=similarity_max_images,
        heatmap_order=similarity_heatmap_order,
        heatmap_max_images=similarity_heatmap_max_images,
        label=label,
    )
    try:
        (directory / "similarity_status.json").write_text(
            json.dumps(similarity_status, indent=2, sort_keys=True), encoding="utf-8"
        )
    except OSError as error:
        print(f"[Warning] similarity status could not be saved: {error}")

    if label_csv is not None:
        import numpy as np
        import pandas as pd

        from otuformer.embedding.evaluator import (
            compute_clustering_metrics,
            compute_knn_accuracy,
            compute_linear_probing_metrics,
            compute_map,
            compute_recall_at_k,
            run_umap,
        )

        label_df = pd.read_csv(label_csv, dtype={"image": str})
        if "image" not in label_df.columns:
            raise ValueError("--label-csv must contain an 'image' column")

        # Align labels to embedding rows by filename (id column).
        emb_ids = df["id"].tolist()
        emb_id_set = set(emb_ids)
        label_df = label_df[label_df["image"].isin(emb_id_set)].copy()
        duplicate_images = (
            label_df["image"][label_df["image"].duplicated()].unique().tolist()
        )
        if duplicate_images:
            raise ValueError(
                "--label-csv contains duplicate 'image' rows: "
                f"{', '.join(str(name) for name in duplicate_images[:5])}"
            )
        label_indexed = label_df.set_index("image")
        valid_ids = [x for x in emb_ids if x in label_indexed.index]
        emb_mask = df["id"].isin(set(valid_ids))
        dim_cols = [c for c in df.columns if c.startswith("dim_")]
        embeddings = df.loc[emb_mask, dim_cols].values
        labels = (
            label_indexed.loc[df.loc[emb_mask, "id"].tolist(), "label"].values
            if "label" in label_df.columns
            else None
        )

        n = len(embeddings)
        if metrics_sample_size > 0 and n > metrics_sample_size:
            from otuformer.embedding.sampling import sorted_sample_indices

            # The shared seeded, sorted rule keeps this path and the trainer's
            # evaluation on the same rows in the same order.
            idx = sorted_sample_indices(n, metrics_sample_size, seed)
            embeddings = embeddings[idx]
            if labels is not None:
                labels = labels[idx]
            print(
                f"[Info] {prefix}Visualization subsample: {len(idx)}/{n} "
                f"samples (seed={seed})"
            )

        if labels is not None and len(np.unique(labels)) >= 2:
            print(
                f"[Metrics] {prefix}Computing metrics on {len(embeddings)} "
                "samples ..."
            )
            metrics: dict[str, object] = {}

            try:
                metrics.update(compute_recall_at_k(embeddings, labels))
            except Exception as e:
                print(f"[Warning] {prefix}Recall@K failed: {e}")
            try:
                metrics.update(compute_knn_accuracy(embeddings, labels))
            except Exception as e:
                print(f"[Warning] {prefix}kNN accuracy failed: {e}")
            try:
                probing = compute_linear_probing_metrics(embeddings, labels)
                metrics["Linear_Probing_Acc"] = probing["Linear_Probing_Acc"]
                metrics["Linear_Probing_Balanced_Acc"] = probing[
                    "Linear_Probing_Balanced_Acc"
                ]
            except Exception as e:
                print(f"[Warning] {prefix}Linear probing failed: {e}")
            try:
                metrics["mAP"] = compute_map(embeddings, labels)
            except Exception as e:
                print(f"[Warning] {prefix}mAP failed: {e}")
            try:
                metrics.update(compute_clustering_metrics(embeddings, labels))
            except Exception as e:
                print(f"[Warning] {prefix}Clustering metrics failed: {e}")

            metrics_path = directory / "metrics.csv"
            metrics_rows = [
                {"metric": k, "value": "" if v is None else v}
                for k, v in metrics.items()
            ]
            pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False)
            print(f"[Metrics] {prefix}Results saved to: {metrics_path}")
            for k, v in metrics.items():
                if v != "" and v is not None:
                    try:
                        print(f"  {prefix}{k}: {float(v):.4f}")
                    except (TypeError, ValueError):
                        print(f"  {prefix}{k}: {v}")
        elif labels is not None:
            print(
                f"[Info] {prefix}Skipping supervised metrics: label-csv contains "
                "fewer than two classes."
            )

        if disable_umap:
            pass
        elif len(embeddings) >= 10:
            umap_path = directory / "umap.pdf"
            print(f"[UMAP] {prefix}Generating UMAP projection -> {umap_path}")
            try:
                run_umap(
                    embeddings,
                    labels,
                    umap_path,
                    n_neighbors=umap_n_neighbors,
                    min_dist=umap_min_dist,
                    metric=umap_metric,
                    max_classes=visualize_class_number,
                )
                print(f"[UMAP] {prefix}Saved to: {umap_path}")
            except Exception as e:
                print(f"[Warning] {prefix}UMAP failed: {e}")
        else:
            print(
                f"[Info] {prefix}Skipping UMAP: fewer than 10 samples after "
                "sampling."
            )


def _evaluate_records(
    bundle,
    frame,
    *,
    label: str | None = None,
    sample_size: int,
    seed: int,
    enable_visualization: bool,
    disable_umap: bool,
    out_dir: Path,
    umap_n_neighbors: int,
    umap_min_dist: float,
    umap_metric: str,
    visualize_class_number: int,
) -> tuple[dict, dict]:
    """Metrics and optional UMAP derived from the parsed records, never a CSV."""
    import numpy as np
    import pandas as pd

    from otuformer.embedding.evaluator import evaluate_labeled_embeddings, run_umap

    dim_cols = [column for column in frame.columns if column.startswith("dim_")]
    embeddings = frame[dim_cols].to_numpy()
    raw_labels = [record.metadata.get("label", "") for record in bundle.records]
    total = len(embeddings)

    from otuformer.embedding.sampling import sorted_sample_indices

    sampled = list(range(total))
    excluded: list[int] = []
    if sample_size > 0 and total > sample_size:
        sampled = sorted_sample_indices(total, sample_size, seed).tolist()
        # The excluded complement belongs to this consumer, not to the rule.
        excluded = sorted(set(range(total)) - set(sampled))
        print(
            f"[Info] Visualization subsample: {len(sampled)}/{total} samples (seed={seed})"
        )

    feats = embeddings[sampled]
    labels = np.array([raw_labels[index] for index in sampled])
    labelled_mask = np.array([label != "" for label in labels])
    labelled_feats = feats[labelled_mask]
    labelled = labels[labelled_mask]

    outcomes, skipped_reason = evaluate_labeled_embeddings(labelled_feats, labelled)

    metrics_path = None
    if outcomes:
        metrics_path = out_dir / "metrics.csv"
        rows = [
            {"metric": name, "value": "" if outcome.value is None else outcome.value}
            for name, outcome in outcomes.items()
        ]
        pd.DataFrame(rows).to_csv(metrics_path, index=False)
        prefix = _table_label(label)
        print(f"[Metrics] {prefix}Results saved to: {metrics_path}")
        for name, outcome in outcomes.items():
            if outcome.value is not None:
                print(f"  {prefix}{name}: {float(outcome.value):.4f}")

    umap_path = None
    if not enable_visualization:
        visualization = {
            "status": "not_applicable",
            "reason": "no CSV selector; UMAP is only generated for CSV-selected runs",
        }
    elif disable_umap:
        visualization = {"status": "not_applicable", "reason": "disabled by --disable-umap"}
    elif len(feats) < 10:
        visualization = {
            "status": "not_applicable",
            "reason": "fewer than 10 samples after sampling",
        }
        print(
            f"[Info] {_table_label(label)}Skipping UMAP: fewer than 10 samples "
            "after sampling."
        )
    else:
        umap_path = out_dir / "umap.pdf"
        print(f"[UMAP] {_table_label(label)}Generating UMAP projection -> {umap_path}")
        try:
            run_umap(
                feats,
                labels if bool(labelled_mask.any()) else None,
                umap_path,
                n_neighbors=umap_n_neighbors,
                min_dist=umap_min_dist,
                metric=umap_metric,
                max_classes=visualize_class_number,
            )
            visualization = {"status": "written", "path": umap_path.name}
        except Exception as exc:  # noqa: BLE001 - visualization is optional
            print(f"[Warning] {_table_label(label)}UMAP failed: {exc}")
            umap_path = None
            visualization = {"status": "failed", "reason": str(exc)[:200]}

    from otuformer.data.provenance import serialize_metric_outcomes

    evaluation = serialize_metric_outcomes(outcomes)
    evaluation["samples_considered"] = total
    evaluation["sampled_rows"] = len(sampled)
    evaluation["evaluated_rows"] = int(labelled_mask.sum())
    evaluation["evaluated_image_keys"] = [
        bundle.records[index].image_key for index in np.array(sampled)[labelled_mask]
    ]
    evaluation["unlabeled_image_keys"] = [
        bundle.records[index].image_key for index in np.array(sampled)[~labelled_mask]
    ]
    evaluation["excluded_by_sampling"] = [
        bundle.records[index].image_key for index in excluded
    ]
    evaluation["seed"] = int(seed)
    if skipped_reason is not None:
        evaluation["skipped"] = {"status": "not_applicable", "reason": skipped_reason}
    evaluation["visualization"] = {"umap": visualization}
    return metrics_path, evaluation


def _pool_candidate_paths(out_dir: Path, settings: dict) -> list[Path]:
    """Attention-pool files this run could load instead of writing its own.

    The loader searches the output directory *and* the backbone checkpoint's
    directory, with tagged variants of both, so any existing pooling checkpoint in
    either place is a reusable input. Enumerated by pattern because the tagged name
    depends on a backbone that is not loaded yet at protection time.
    """
    pooling_type = settings["attention_pooling_type"]
    checkpoint = settings["checkpoint"]
    directories = [out_dir / "checkpoints"]
    if checkpoint is not None:
        directories.append(Path(checkpoint).expanduser().parent)
    candidates: list[Path] = []
    for directory in directories:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob(f"*{pooling_type}_pooling.pth")):
            if not path.is_file():
                continue
            for entry in (path, path.resolve()):
                if entry not in candidates:
                    candidates.append(entry)
    return candidates


def _onnx_input_paths(onnx_path: Path) -> list[Path]:
    """The graph plus the external tensor files it currently references."""
    from otuformer.embedding.extractor import _onnx_external_files

    paths = [Path(onnx_path)]
    paths.extend(_onnx_external_files(Path(onnx_path)))
    return [path for path in paths if path.exists()]


def _feature_settings(settings: dict) -> dict:
    """Explicit feature controls carried by this request (None means omitted)."""
    controls = {
        name: settings.get(name)
        for name in (
            "feature_aggregation",
            "feature_norm",
            "feature_norm_order",
            "feature_l2_normalize",
            "feature_l2_normalize_order",
        )
        if settings.get(name) is not None
    }
    if settings.get("feature_layers") is not None:
        controls["feature_layers"] = settings["feature_layers"]
    return controls


def _preflight_features(settings: dict, graph: Path | None, model=None, size=None) -> None:
    """Resolve the requested representation before the output directory is touched.

    A rejected layer list, aggregation or order must not delete an existing
    publication, so the same resolution the core performs runs here first.
    """
    controls = _feature_settings(settings)
    if not controls:
        return
    if graph is not None:
        from otuformer.embedding.extractor import match_onnx_feature_request
        from otuformer.vision.export import OnnxCLSFeatureForward

        forward = OnnxCLSFeatureForward(graph)
        match_onnx_feature_request(forward.contract, **controls)
        return
    from otuformer.vision.features import (
        resolve_cls_feature_contract,
        resolve_feature_layers,
    )

    if settings["token_mode"] != "cls" or settings.get("use_projector_output"):
        raise ValueError(
            "explicit CLS feature options require --token-mode cls without "
            "--use-projector-output"
        )
    if getattr(model.backbone, "cls_token", None) is None:
        raise ValueError("embedding --feature-layers requires a backbone CLS token")
    layers = resolve_feature_layers(model.backbone, settings.get("feature_layers"))
    resolve_cls_feature_contract(
        model,
        int(size),
        layers,
        norm=str(settings.get("feature_norm") or "backbone"),
        l2=bool(settings.get("feature_l2_normalize")),
        aggregation=str(settings.get("feature_aggregation") or "per-layer"),
        norm_order=settings.get("feature_norm_order"),
        l2_order=settings.get("feature_l2_normalize_order"),
    )


def _preflight_extract_model(settings: dict, *, check_size: bool = True) -> None:
    """Reject deterministic model-source errors before any output mutation."""
    from otuformer.constants import ATTENTION_POOLING_TYPES, TOKEN_MODES

    if settings["token_mode"] not in TOKEN_MODES:
        raise ValueError(f"Unsupported --token-mode: {settings['token_mode']}")
    if settings["attention_pooling_type"] not in ATTENTION_POOLING_TYPES:
        raise ValueError("Unsupported --attention-pooling-type")
    tta_scales = settings.get("tta_scales") or []
    if tta_scales:
        from otuformer.embedding.extractor import _load_model, _normalize_tta_scales
        from otuformer.vision.inference_views import plan_inference_sizes
        from otuformer.vision.global_multiscale import descriptor_inference_recipe
        import torch

        raw_tta = _normalize_tta_scales(tta_scales)
        if settings.get("token_mode", "cls") != "cls":
            raise ValueError(
                "--tta-scales supports token_mode 'cls' only"
            )
        if _feature_settings(settings):
            raise ValueError(
                "--tta-scales does not support explicit feature controls; "
                "use the default CLS, projector/metric embedding or readout path"
            )
        if settings.get("output_kind") not in (None, "embedding"):
            raise ValueError(
                "--tta-scales is supported only for --output-kind embedding"
            )
        if settings.get("onnx_path") is not None:
            raise ValueError(
                "--tta-scales requires PyTorch online image-vector encoding; "
                "ONNX graphs are not supported"
            )
        if settings.get("readout_artifact") is not None:
            from otuformer.vision.readout_artifact import load_readout_artifact_path

            if settings.get("token_mode", "cls") != "cls" or settings.get(
                "use_projector_output", False
            ):
                raise ValueError(
                    "fused readout extraction requires --token-mode cls without "
                    "--use-projector-output"
                )
            artifact = load_readout_artifact_path(
                Path(settings["readout_artifact"])
            )
            base_size = int(artifact.contract.input_hw[0])
            patch_size = int(artifact.contract.patch_hw[0])
            requested = settings.get("extract_size")
            if requested not in (None, "auto") and int(requested) != base_size:
                raise ValueError(
                    f"--extract-size {requested} does not match the readout "
                    f"contract input size {base_size}"
                )
            if settings.get("feature_layers") or any(
                settings.get(name) is not None
                for name in (
                    "feature_aggregation",
                    "feature_norm",
                    "feature_norm_order",
                    "feature_l2_normalize",
                    "feature_l2_normalize_order",
                )
            ):
                raise ValueError(
                    "fused readout extraction does not accept explicit feature controls"
                )
            sizes = plan_inference_sizes(
                base_size, raw_tta, patch_size=patch_size
            )
            descriptor_inference_recipe(
                base_size, sizes, settings.get("eval_transform", "center-crop")
            )
            checkpoint = settings.get("checkpoint")
            if checkpoint is None or not Path(checkpoint).is_file():
                raise ValueError(
                    "--tta-scales with a readout artifact requires a checkpoint file"
                )
            from otuformer.embedding.cls_readout_extractor import (
                validate_readout_against_model,
            )
            from otuformer.embedding.extractor import _load_model
            from otuformer.data.provenance import sha256_bytes
            from otuformer.utils.checkpoint import (
                is_final_cls_payload,
                load_checkpoint,
            )

            payload = load_checkpoint(Path(checkpoint))
            model, _ = _load_model(
                Path(checkpoint),
                settings.get("model_name", "vit_tiny_patch16_224"),
                torch.device("cpu"),
                use_student=settings.get("use_student", False),
                payload=payload,
            )
            cfg = payload.get("config") if isinstance(payload, dict) else None
            source_sha = (
                cfg.get("initialization_checkpoint_sha256")
                if isinstance(cfg, dict)
                and cfg.get("initialization_checkpoint_sha256")
                else None
            )
            validate_readout_against_model(
                model,
                artifact.contract,
                artifact,
                checkpoint_sha256=sha256_bytes(Path(checkpoint).read_bytes()),
                checkpoint_is_final_cls=bool(is_final_cls_payload(payload)),
                eval_transform=settings.get("eval_transform", "center-crop"),
                source_checkpoint_sha256=source_sha,
            )
        elif settings.get("checkpoint") is not None:
            requested = settings.get("extract_size")
            if requested in ("auto", "", "None"):
                requested = None
            probe, checkpoint_size = _load_model(
                Path(settings["checkpoint"]),
                settings.get("model_name", "vit_tiny_patch16_224"),
                torch.device("cpu"),
                use_student=settings.get("use_student", False),
            )
            from otuformer.utils.size import resolve_backbone_patch_size

            patch_size = resolve_backbone_patch_size(probe)
            if patch_size is None:
                raise ValueError(
                    "--tta-scales cannot adapt a source without a declared patch size"
                )
            from otuformer.vision.checkpoint import FinalCLSEncoder

            if isinstance(probe, FinalCLSEncoder):
                recorded = getattr(probe, "feature_contract", {}) or {}
                eval_transform = settings.get("eval_transform", "center-crop")
                if eval_transform != recorded.get("eval_transform"):
                    raise ValueError(
                        "the final-CLS encoder product records the preprocessing "
                        f"{recorded.get('eval_transform')!r}; got --eval-transform "
                        f"{eval_transform!r}"
                    )
                if settings.get("use_projector_output", False):
                    raise ValueError(
                        "the final-CLS encoder product supports only raw final CLS "
                        "extraction: use --token-mode cls without "
                        "--use-projector-output"
                    )
            base_size = checkpoint_size if requested is None else int(requested)
            sizes = plan_inference_sizes(
                base_size, raw_tta, patch_size=patch_size
            )
            descriptor_inference_recipe(
                base_size, sizes, settings.get("eval_transform", "center-crop")
            )
    graph = settings.get("onnx_path")
    if graph is not None:
        from otuformer.utils.size import resolve_onnx_input_size
        from otuformer.embedding.extractor import (
            match_onnx_feature_request,
            preflight_onnx_feature_metadata,
        )

        if settings["token_mode"] != "cls":
            raise ValueError("ONNX inference only supports token-mode 'cls'")
        graph_path = Path(graph)
        _onnx_input_paths(graph_path)
        route = (
            preflight_onnx_feature_metadata(graph_path)
            if graph_path.is_file()
            else "legacy"
        )
        if route == "spatial":
            raise ValueError(
                "this ONNX graph declares a spatial feature contract; use the "
                "spatial extraction path (`extract --output-kind spatial "
                "--onnx-path ...`)"
            )
        readout_artifact = settings.get("readout_artifact")
        if route == "cls-features":
            if readout_artifact is not None:
                raise ValueError(
                    "--readout-artifact requires a graph carrying a global readout "
                    "binding; this graph is a plain CLS feature graph"
                )
            if not _feature_settings(settings):
                raise ValueError(
                    "this ONNX graph declares a CLS feature contract; pass matching "
                    "explicit feature options (for example --feature-layers) to "
                    "extract CLS features; it is never read as a legacy embedding "
                    "graph"
                )
            if check_size:
                size = resolve_onnx_input_size(graph_path)
                requested = settings.get("extract_size")
                if requested is not None and requested != size:
                    raise ValueError("--extract-size does not match ONNX input size")
                _preflight_features(settings, graph_path)
        elif route == "cls-readout":
            if settings.get("use_projector_output"):
                raise ValueError(
                    "CLS readout ONNX extraction requires --token-mode cls without "
                    "--use-projector-output"
                )
            from otuformer.vision.export import read_cls_readout_onnx_contract

            validated = read_cls_readout_onnx_contract(graph_path)
            contract = validated["contract"]
            if readout_artifact is not None:
                explicit = Path(readout_artifact).expanduser().resolve()
                bound = (
                    graph_path.parent / validated["binding"]["artifact_path"]
                ).resolve()
                if explicit != bound:
                    raise ValueError(
                        "--readout-artifact must resolve to the graph's bound sidecar"
                    )
            controls = _feature_settings(settings)
            if controls:
                match_onnx_feature_request(contract, **controls)
            if check_size:
                requested = settings.get("extract_size")
                if requested is not None and int(requested) != int(contract.input_hw[0]):
                    raise ValueError(
                        "--extract-size does not match the readout graph input size "
                        f"{contract.input_hw[0]}"
                    )
        elif route == "legacy":
            if readout_artifact is not None:
                raise ValueError(
                    "--readout-artifact requires an ONNX graph declaring a global "
                    "readout binding; this graph has none"
                )
            if check_size:
                size = resolve_onnx_input_size(graph_path)
                requested = settings.get("extract_size")
                if requested is not None and requested != size:
                    raise ValueError("--extract-size does not match ONNX input size")
                if _feature_settings(settings):
                    _preflight_features(settings, graph_path)
    else:
        checkpoint = settings.get("checkpoint")
        if checkpoint is None:
            raise ValueError("--checkpoint is required when --onnx-path is not provided.")
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        if _feature_settings(settings) and check_size:
            from otuformer.embedding.extractor import _load_model
            import torch

            requested = settings.get("extract_size")
            if requested in ("auto", "", "None"):
                requested = None
            model, checkpoint_size = _load_model(
                Path(checkpoint), settings.get("model_name", "vit_tiny_patch16_224"),
                torch.device("cpu"), use_student=settings.get("use_student", False),
            )
            _preflight_features(
                settings,
                None,
                model=model,
                size=checkpoint_size if requested is None else requested,
            )


def _run_new_data_path(*, settings: dict, inputs: dict[str, Path], params: dict) -> None:
    """Orchestrate the shared data path: safety, validation, extraction, publication."""

    import shutil

    from otuformer.cli_schema import (
        check_output_safety,
        default_protected_paths,
        input_identities,
        verify_inputs_unchanged,
    )
    from otuformer.data.provenance import (
        build_data_records,
        build_run_record,
        build_validation_record,
    )
    from otuformer.data.reader import read_dataset
    from otuformer.data.records import DataBundle
    from otuformer.embedding.extractor import _extract_embeddings_result
    from otuformer.utils.io import prepare_output_dir, write_csv, write_json_atomic
    from otuformer.utils.logging import TeeLogger

    out_dir = Path(settings["out_dir"])
    images_dir = Path(settings["input_images_dir"])
    started_at = _utc_now()
    params = dict(params)
    params["data_path"] = "shared_records"
    params["csv_parsing"] = (
        "strict" if (settings.get("manifest") or settings.get("label_csv")) else "none"
    )

    bundle = None
    read_options = {
        "manifest": inputs.get("manifest"),
        "coco_instances": inputs.get("coco_instances"),
        "coco_keypoints": inputs.get("coco_keypoints"),
        "coco_panoptic": inputs.get("coco_panoptic"),
        "panoptic_masks_dir": inputs.get("panoptic_masks_dir"),
    }
    try:
        _preflight_extract_model(settings, check_size=False)
        # Only destructive reuse needs eager validation and image protection.
        # Fresh runs read once after logging and provenance are initialized.
        if settings["overwrite"] and out_dir.exists():
            bundle = read_dataset(images_dir, **read_options)
            bundle.raise_for_errors()
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from None

    # Every file this run reads is protected before anything can be cleared,
    # including inputs derived from an explicitly passed path.
    protected = [*default_protected_paths(), images_dir, *inputs.values()]
    for key in ("checkpoint", "onnx_path", "readout_artifact"):
        value = settings.get(key)
        if value is not None:
            protected.append(Path(value))
    if settings.get("onnx_path") is not None:
        protected.extend(_onnx_input_paths(Path(settings["onnx_path"])))
    if settings["token_mode"] == "attention-pool":
        protected.extend(_pool_candidate_paths(out_dir, settings))
    for image in bundle.records if bundle is not None else ():
        protected.extend([images_dir / image.image_key, image.access_path, image.image_file.path])
        if image.selector_reference is not None:
            protected.append(images_dir / Path(image.selector_reference).expanduser())
        for reference in image.coco_images:
            source = bundle.sources[reference.source_id]
            declared = source.images_by_id[reference.image_id]
            protected.append(images_dir / Path(declared["file_name"]).expanduser())
            mask = source.mask_files.get(reference.image_id)
            if mask is not None:
                protected.append(mask.path)
                for annotation in source.annotations_by_image.get(reference.image_id, ()):
                    if "file_name" in annotation:
                        protected.append(inputs["panoptic_masks_dir"] / Path(annotation["file_name"]).expanduser())
    # Snapshot the inputs before the check, so the baseline is the state the check
    # judged rather than whatever it looks like afterwards.
    identities = input_identities(protected)
    try:
        conditions = check_output_safety(
            out_dir,
            protected_paths=protected,
            overwrite=settings["overwrite"],
        )
        _preflight_extract_model(settings)
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from None
    for condition in conditions:
        print(f"[Info] {condition}")

    # The check above is decided before anything is cleared. Whatever a cleanup did
    # to those paths -- including a directory entry swapped by another process in
    # between -- has to be visible before the run continues.
    try:
        prepare_output_dir(out_dir, overwrite=settings["overwrite"], protected_paths=protected)
        verify_inputs_unchanged(identities)
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from None

    tee = TeeLogger(out_dir / "logs" / "extract.log")
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = tee
    sys.stderr = tee

    run_path = out_dir / "run_provenance.json"
    staging = out_dir / ".staging"
    created: list[Path] = []
    empty_bundle = DataBundle(images_dir=images_dir, records=())
    # Latest real state; a later failure must keep it rather than claim nothing ran.
    state: dict = {"bundle": empty_bundle, "execution": None, "evaluation": None}

    def record(bundle, status, *, execution=None, evaluation=None, artifacts=(), failure=None):
        return build_run_record(
            requested=params,
            bundle=bundle,
            execution=execution,
            evaluation=evaluation or {},
            status=status,
            started_at=started_at,
            ended_at=None if status == "running" else _utc_now(),
            artifacts=list(artifacts),
            failure=failure,
        )

    try:
        print(
            f"[Info] data path: shared_records (strict CSV parsing: "
            f"{params['csv_parsing']})"
        )
        print(f"Command: {settings['cli_command']}")
        print("Parameters:")
        print(json.dumps(params, ensure_ascii=False, indent=2, sort_keys=True))
        print("-" * 80)
        cpus = int(settings.get("cpus") or 0)
        if cpus > 0:
            import torch

            torch.set_num_threads(cpus)
        write_json_atomic(record(empty_bundle, "running"), run_path)
        created.append(run_path)

        if bundle is None:
            bundle = read_dataset(images_dir, **read_options)
        state["bundle"] = bundle
        validation_path = out_dir / "data_validation.json"
        write_json_atomic(build_validation_record(bundle), validation_path)
        created.append(validation_path)
        print(
            f"[Info] Selected {len(bundle.records)} image(s); "
            f"selection rule: {bundle.selection_rule}"
        )
        if not bundle.validation.valid:
            errors = bundle.validation.by_severity("error")
            print(f"[Error] data validation failed with {len(errors)} error(s):")
            for issue in errors[:10]:
                print(f"  - {issue.code}: {issue.message}")
            failure = {
                "status": "failed",
                "kind": "data_validation",
                "error_count": len(errors),
                "codes": sorted({issue.code for issue in errors}),
            }
            write_json_atomic(
                record(
                    bundle,
                    "failed",
                    failure=failure,
                    artifacts=[_artifact_entry(out_dir, validation_path)],
                ),
                run_path,
            )
            raise _RecordedFailure()

        pool_path = out_dir / "checkpoints" / "model.pooling.pth"
        if settings["checkpoint"] is not None:
            pool_path = (
                out_dir
                / "checkpoints"
                / f"{Path(settings['checkpoint']).stem}."
                f"{settings['attention_pooling_type']}_pooling.pth"
            )
        result = _extract_embeddings_result(
            checkpoint_path=settings["checkpoint"],
            images_dir=images_dir,
            model_name=settings["model_name"],
            extract_size=settings["extract_size"],
            batch_size=settings["batch_size"],
            device=settings["device"],
            num_workers=settings["num_workers"],
            deterministic=bool(settings.get("deterministic", False)),
            use_projector_output=settings["use_projector_output"],
            use_student=settings["use_student"],
            token_mode=settings["token_mode"],
            topk_patches=settings["topk_patches"],
            attention_pooling_type=settings["attention_pooling_type"],
            attention_pooling_epochs=settings["attention_pooling_epochs"],
            attention_train_csv=None,
            seed=settings["seed"],
            extract_csv=None,
            attention_pooling_checkpoint_path=pool_path,
            onnx_path=settings["onnx_path"],
            readout_artifact=(
                Path(settings["readout_artifact"])
                if settings.get("readout_artifact")
                else None
            ),
            eval_transform=settings["eval_transform"],
            tta_scales=list(settings.get("tta_scales") or []),
            records=bundle,
            **({"feature_layers": settings["feature_layers"]} if settings.get("feature_layers") is not None else {}),
            **{
                name: settings[name]
                for name in (
                    "feature_aggregation",
                    "feature_norm",
                    "feature_norm_order",
                    "feature_l2_normalize",
                    "feature_l2_normalize_order",
                )
                if settings.get(name) is not None
            },
            **({"model_structure_path": out_dir / "model_layers.txt"} if settings.get("dump_model_structure") else {}),
        )
        outputs = result.effective.get("feature_outputs") or {}
        if result.effective.get("output_kind") == "fused-readout":
            _frame = result.frame
            if _frame is None and result.frames is not None:
                _frame = next(iter(result.frames.values()))
            tables = {"fused_readout.csv": _frame}
        elif result.frames is not None:
            tables = {
                outputs[identifier]["table"]: frame
                for identifier, frame in result.frames.items()
            }
        else:
            tables = {"embeddings.csv": result.frame}
        frame = next(iter(tables.values()))
        state["execution"] = result
        model_report = result.effective.get("model_structure")
        if model_report:
            created.append(Path(model_report))
        # A pooling checkpoint written by this run is an output, not an input. It is
        # registered as created (so a failure removes it) and published in the final
        # provenance, which is the only record of which reusable weights this run
        # produced. A checkpoint reused from disk is never added here.
        written_pool = (result.effective.get("attention_pooling") or {}).get(
            "written_file"
        )
        pooling_created = bool(written_pool) and Path(written_pool).is_file()
        if pooling_created:
            created.append(Path(written_pool))

        def table_directory(relative: str) -> Path:
            parent = Path(relative).parent
            return out_dir if parent == Path(".") else out_dir / parent

        table_labels = {
            entry["table"]: identifier
            for identifier, entry in outputs.items()
            if isinstance(entry, dict)
        }
        metrics_paths: list[Path] = []
        evaluations: dict[str, dict] = {}
        for relative, table in tables.items():
            directory = table_directory(relative)
            directory.mkdir(parents=True, exist_ok=True)
            metrics_path, table_evaluation = _evaluate_records(
                bundle,
                table,
                label=table_labels.get(relative),
                sample_size=settings["metrics_sample_size"],
                seed=settings["seed"],
                # Metrics/UMAP are CSV-selected behaviour; COCO-only input never
                # opts in.
                enable_visualization=(
                    settings.get("manifest") is not None
                    or settings.get("label_csv") is not None
                ),
                disable_umap=settings["disable_umap"],
                out_dir=directory,
                umap_n_neighbors=settings["umap_n_neighbors"],
                umap_min_dist=settings["umap_min_dist"],
                umap_metric=settings["umap_metric"],
                visualize_class_number=settings["visualize_class_number"],
            )
            if metrics_path is not None:
                metrics_paths.append(Path(metrics_path))
            for produced in (metrics_path, directory / "umap.pdf"):
                if produced is not None and Path(produced).exists():
                    created.append(Path(produced))
            evaluations[relative] = table_evaluation
        _first_table = next(iter(tables))
        evaluation = (
            evaluations[_first_table]
            if len(evaluations) == 1
            else {"outputs": evaluations}
        )
        state["evaluation"] = evaluation

        # Stage the mapping and the root table, check their pairing, then promote
        # together. A nested per-representation table owns its own directory.
        staging.mkdir(parents=True, exist_ok=True)
        staged_mapping = staging / "data_records.jsonl"
        mapping = build_data_records(bundle, frame)
        with staged_mapping.open("w", encoding="utf-8") as handle:
            for row in mapping:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        embedding_paths: list[Path] = []
        for relative, table in tables.items():
            destination = out_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if relative == "embeddings.csv":
                staged = staging / "embeddings.csv"
                write_csv(table, staged)
                os.replace(staged, destination)
            else:
                write_csv(table, destination)
            embedding_paths.append(destination)
            created.append(destination)
        mapping_path = out_dir / "data_records.jsonl"
        os.replace(staged_mapping, mapping_path)
        created.append(mapping_path)
        shutil.rmtree(staging, ignore_errors=True)

        similarity_statuses: dict[str, dict] = {}
        for relative, table in tables.items():
            directory = table_directory(relative)
            status = _write_similarity_products(
                directory,
                table,
                max_images=settings["similarity_max_images"],
                heatmap_order=settings["similarity_heatmap_order"],
                heatmap_max_images=settings["similarity_heatmap_max_images"],
                label=table_labels.get(relative),
            )
            similarity_statuses[relative] = status
            created.extend(directory / name for name in status.get("files", ()))
        evaluation["similarity"] = (
            similarity_statuses[_first_table]
            if len(similarity_statuses) == 1
            else similarity_statuses
        )
        embeddings_path = embedding_paths[0]

        table_rows = {
            path: len(table) for path, table in zip(embedding_paths, tables.values())
        }
        final_files = [
            path
            for path in (
                *embedding_paths,
                mapping_path,
                validation_path,
                *metrics_paths,
                *(
                    directory / "umap.pdf"
                    for directory in {table_directory(relative) for relative in tables}
                    if (directory / "umap.pdf").exists()
                ),
                Path(written_pool) if pooling_created else None,
                Path(model_report) if model_report else None,
                *(
                    table_directory(relative) / name
                    for relative, status in similarity_statuses.items()
                    for name in status.get("files", ())
                ),
            )
            if path is not None and Path(path).exists()
        ]
        artifacts = [
            _artifact_entry(
                out_dir,
                path,
                rows=table_rows.get(path, len(frame) if path == mapping_path else None),
            )
            for path in final_files
        ]
        # Close the log before publishing "completed": a log failure must be able
        # to fail the run, and the record must not outlive the final state.
        sys.stdout, sys.stderr = original_stdout, original_stderr
        tee.close()
        write_json_atomic(
            record(
                bundle,
                "completed",
                execution=result,
                evaluation=evaluation,
                artifacts=artifacts,
            ),
            run_path,
        )
        print(f"Embeddings saved to: {embeddings_path} ({len(frame)} samples)")
        print(f"Row mapping saved to: {mapping_path}")
        print(f"Run provenance saved to: {run_path}")
        print(f"Validation report saved to: {validation_path}")
        return
    except BaseException as error:
        sys.stdout, sys.stderr = original_stdout, original_stderr
        if isinstance(error, _RecordedFailure):
            _cleanup_created(created)
            raise typer.Exit(code=1) from None
        interrupted = isinstance(error, KeyboardInterrupt)
        status = "interrupted" if interrupted else "failed"
        failure = {
            "status": status,
            "kind": type(error).__name__,
            "message": str(error)[:500],
        }
        try:
            # Keep what actually ran: an empty bundle here would claim the
            # extraction never happened.
            write_json_atomic(
                record(
                    state["bundle"],
                    status,
                    execution=state["execution"],
                    evaluation=state["evaluation"],
                    failure=failure,
                ),
                run_path,
            )
        except Exception as record_error:  # pragma: no cover - defensive
            print(f"[Error] could not write the {status} run record: {record_error}")
        _cleanup_created(created)
        if not isinstance(error, typer.Exit):
            print(f"[Error] {status}: {error}")
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        sys.stdout, sys.stderr = original_stdout, original_stderr
        try:
            tee.close()
        except Exception as close_error:  # pragma: no cover - defensive
            print(f"[Warning] log close failed: {close_error}")


def _cleanup_created(paths: list[Path], *, keep_provenance: bool = True) -> None:
    """Remove only destinations created by this invocation.

    Best effort per entry: one failing removal must not stop the rest of the
    rollback, and must never replace the error that triggered it.
    """
    failed: list[Path] = []
    for path in paths:
        if keep_provenance and path.name in {"run_provenance.json", "data_validation.json"}:
            continue
        try:
            Path(path).unlink(missing_ok=True)
        except OSError as error:
            failed.append(Path(path))
            print(f"[Warning] could not remove {path}: {error}")
    if failed:
        print(
            f"[Warning] rollback left {len(failed)} file(s) in place: "
            + ", ".join(str(path) for path in failed)
        )
