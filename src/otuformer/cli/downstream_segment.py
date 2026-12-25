"""``otuformer downstream segment`` - foreground discovery and semantic masks.

Navigation and parameter parsing only: task behaviour lives in
``otuformer.downstream.segment``. ``--help`` and schema export stay import-light.
"""

from __future__ import annotations

from pathlib import Path

import typer
from typer.core import TyperGroup

from otuformer.cli import docs_url


class _SegmentGroup(TyperGroup):
    def list_commands(self, ctx):
        commands = super().list_commands(ctx)
        order = {"discover": 0, "semantic": 1, "regions": 2, "exemplar": 3}
        return sorted(commands, key=lambda name: order.get(name, len(order)))


app = typer.Typer(
    help=(
        "Foreground discovery and frozen-backbone semantic masks.\n\n"
        "  discover  find foreground candidates without fitting a model\n"
        "  semantic  train, predict or evaluate one linear pixel head\n"
        "  regions   cluster frozen patch or Part-DINO-style regions\n"
        "  exemplar  match a reference concept across target images\n\n"
        "Docs:\n"
        f"  {docs_url('downstream-segment-discover')}\n"
        f"  {docs_url('downstream-segment-semantic')}\n"
        f"  {docs_url('downstream-segment-regions')}\n"
        f"  {docs_url('downstream-segment-exemplar')}"
    ),
    no_args_is_help=True,
    cls=_SegmentGroup,
    context_settings={"help_option_names": ["-h", "--help"]},
)
semantic_app = typer.Typer(
    help=(
        "One frozen-backbone linear head: train, predict, evaluate.\n\n"
        "Docs:\n"
        f"  {docs_url('downstream-segment-semantic')}"
    ),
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
        EXIT_COMPLETE,
        EXIT_INVALID,
        run_discover,
        run_evaluate,
        run_predict,
        run_train,
        validate_request,
    )

    explicit = _explicit(ctx)
    if operation == "regions":
        from otuformer.downstream.segment.region_discovery.inputs import (
            RegionInputError,
            resolve_region_request,
        )
        from otuformer.downstream.segment.region_discovery.runtime import run_regions

        try:
            request = resolve_region_request(values, explicit)
        except (RegionInputError, ValueError) as exc:
            typer.echo(f"segment regions rejected: {exc}", err=True)
            raise typer.Exit(EXIT_INVALID) from None
        try:
            from otuformer.cli import format_user_command

            command_line = format_user_command(ctx, values, f"{COMMAND} regions")
            runtime_explicit = set(explicit)
            if "watershed_min_distance" in explicit:
                runtime_explicit.add("seed_distance")
            if "coco_foreground" in explicit:
                runtime_explicit.add("foreground_coco")
            outcome = run_regions(
                request,
                explicit_options=frozenset(runtime_explicit),
                command_line=command_line,
            )
        except (ValueError, FileExistsError) as exc:
            typer.echo(f"segment regions rejected: {exc}", err=True)
            raise typer.Exit(EXIT_INVALID) from None
        typer.echo(f"segment regions: {outcome.status}")
        raise typer.Exit(outcome.exit_code)

    if operation == "exemplar":
        from otuformer.downstream.segment.exemplar.inputs import (
            ExemplarInputError,
            resolve_exemplar_request,
        )
        from otuformer.downstream.segment.exemplar.recovery import ExemplarRecovery
        from otuformer.downstream.segment.exemplar.runtime import run_exemplar

        try:
            request = resolve_exemplar_request(values, explicit)
        except (ExemplarInputError, ValueError) as exc:
            typer.echo(f"segment exemplar rejected: {exc}", err=True)
            raise typer.Exit(EXIT_INVALID) from None
        try:
            from otuformer.cli import format_user_command

            command_line = format_user_command(ctx, values, f"{COMMAND} exemplar")
            if request.offline:
                from otuformer.downstream.segment.exemplar.evaluation import (
                    evaluate_exemplar_request,
                )

                outcome = evaluate_exemplar_request(
                    request,
                    command_line=command_line,
                    explicit_options=explicit,
                )
            else:
                port = ExemplarRecovery()
                try:
                    outcome = run_exemplar(
                        request,
                        recovery=port,
                        command_line=command_line,
                        explicit_options=explicit,
                    )
                finally:
                    port.close()
        except (ValueError, FileExistsError) as exc:
            typer.echo(f"segment exemplar rejected: {exc}", err=True)
            raise typer.Exit(EXIT_INVALID) from None
        typer.echo(f"segment exemplar: {outcome.status}")
        raise typer.Exit(outcome.exit_code)

    runner = {
        "discover": run_discover,
        "train": run_train,
        "predict": run_predict,
        "evaluate": run_evaluate,
    }[operation]
    try:
        validate_request(operation, values, explicit_options=explicit)
    except (SegmentInputError, ValueError) as exc:
        typer.echo(f"segment {operation} rejected: {exc}", err=True)
        raise typer.Exit(EXIT_INVALID) from None
    try:
        from otuformer.cli import format_user_command

        command = f"{COMMAND} {operation}" if operation == "discover" else f"{COMMAND} semantic {operation}"
        outcome = runner(values, explicit_options=explicit,
                         command_line=format_user_command(ctx, values, command))
    except (ValueError, FileExistsError) as exc:
        # Input-dependent preflight still runs before any output mutation.
        typer.echo(f"segment {operation} rejected: {exc}", err=True)
        raise typer.Exit(EXIT_INVALID) from None
    # Terminal mirror of the log's terminal record; the exit code stays in the
    # process status, not in user-facing text.
    typer.echo(f"segment {operation}: {outcome.status}")
    raise typer.Exit(outcome.exit_code)


_SOURCE_OPTIONS = dict(
    checkpoint=typer.Option(None, "--checkpoint", path_type=Path, help="OTU-Former SSL checkpoint. Online runs require exactly one of --checkpoint or --spatial-input.", rich_help_panel="Feature source"),
    spatial_input=typer.Option(None, "--spatial-input", path_type=Path, help="Completed spatial-feature product; mutually exclusive with --checkpoint. Cached views must match the requested features.", rich_help_panel="Feature source"),
    feature_branch=typer.Option("teacher", "--feature-branch", help="SSL branch: teacher | student. Predict inherits the fitted head branch when omitted; explicit values must match.", rich_help_panel="Feature source"),
    feature_layers=typer.Option(None, "--feature-layers", help="One complete transformer block, e.g. blocks.11. Omitted: last block for discover/train, fitted head block for predict.", rich_help_panel="Feature source"),
    feature_norm=typer.Option("backbone", "--feature-norm", help="Feature normalization: backbone | none. Predict inherits the fitted head setting when omitted; explicit values must match.", rich_help_panel="Feature source"),
    extract_size=typer.Option("auto", "--extract-size", help="Network side: auto (checkpoint training size) or a positive patch-compatible integer. Predict inherits the fitted head size; explicit values must match.", rich_help_panel="Feature source"),
)


def discover_command(
    ctx: typer.Context,
    input_data: Path | None = typer.Option(None, "--input-data", path_type=Path, help="Selection CSV with an image column. Omitted: truth images when --truth-data is given, otherwise all source images.", rich_help_panel='Input and identity'),
    predictions: Path | None = typer.Option(None, "--predictions", path_type=Path, help="Saved prediction product for offline evaluation, with no checkpoint or spatial input. Keep --out-dir separate from this product.", rich_help_panel='Input and identity'),
    truth_data: Path | None = typer.Option(None, "--truth-data", path_type=Path, help="Truth CSV selecting the exact evaluation images. Online prediction with truth also evaluates; failures cannot silently reduce this truth set.", rich_help_panel='Input and identity'),
    coco_instances: Path | None = typer.Option(None, "--coco-instances", path_type=Path, help="COCO JSON supplying instance masks and named categories for the selected truth rows.", rich_help_panel='Input and identity'),
    categories: list[str] | None = typer.Option(None, "--categories", help="Exact reference category name. Discovery uses one class; required for multi-category COCO input.", rich_help_panel='Input and identity'),
    annotations_complete: bool = typer.Option(False, "--assume-annotations-complete", help="Confirm no selected-category annotations are missing. CSV annotation_status=complete is read automatically; an explicit partial/unknown row wins; annotation presence alone cannot prove completeness.", rich_help_panel='Input and identity'),
    input_bbox_format: str = typer.Option("xywh", "--input-bbox-format", help="COCO box format: xywh (default), xyxy or auto.", rich_help_panel='Input and identity'),
    checkpoint: Path | None = _SOURCE_OPTIONS["checkpoint"],
    spatial_input: Path | None = _SOURCE_OPTIONS["spatial_input"],
    feature_branch: str = _SOURCE_OPTIONS["feature_branch"],
    feature_layers: str | None = _SOURCE_OPTIONS["feature_layers"],
    feature_norm: str = _SOURCE_OPTIONS["feature_norm"],
    extract_size: str = _SOURCE_OPTIONS["extract_size"],
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", path_type=Path, help="Root of original images. Required with --checkpoint and for RGB exports from a cache.", rich_help_panel="Feature source"),
    feature_source: str = typer.Option("block-grid", "--feature-source", help="Descriptor source: block-grid (default) or attention-k.", rich_help_panel="Discovery"),
    max_candidates: int | None = typer.Option(None, "--max-candidates", help="Maximum retained candidates per image; default: uncapped.", rich_help_panel="Discovery"),
    graph_threshold: float = typer.Option(0.2, "--graph-threshold", help="Cosine graph edge threshold in [0,1). Higher may split groups; not an object confidence threshold. Inactive for offline evaluation.", rich_help_panel="Discovery"),
    min_candidate_area_fraction: float = typer.Option(0.0, "--min-candidate-area-fraction", help="Reject candidates smaller than this fraction of the full source image, in [0,1]; 0 disables size filtering. Can remove small insects; not a background-confidence filter.", rich_help_panel="Discovery"),
    megaregion_distance_px: float = typer.Option(5.0, "--megaregion-distance-px", help="Inclusive original-pixel foreground distance for transitive spatial groups; finite and >=0 (default 5). Does not change masks or region counts.", rich_help_panel='Discovery'),
    boundary_tolerance_px: int | None = typer.Option(None, "--boundary-tolerance-px", help="Positive boundary tolerance in original pixels. Omitted: max(1, floor(0.0025 * image diagonal + 0.5)).", rich_help_panel="Evaluation and reporting"),
    counts_reference: str | None = typer.Option(None, "--counts-reference", help="Truth CSV count column with matching object semantics, e.g. placed_count. Compares retained candidates, not union components.", rich_help_panel="Evaluation and reporting"),
    seed: int = typer.Option(42, "--seed", help="Random seed.", rich_help_panel="Runtime and reproducibility"),
    deterministic: bool = typer.Option(
        False,
        "--deterministic",
        help=(
            "Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay."
        ),
        rich_help_panel="Runtime and reproducibility",
    ),
    device: str = typer.Option("auto", "--device", help="Device: auto | cpu | cuda | mps. Used for checkpoint encoding; the linear head trains on CPU and a spatial cache needs no encoder.", rich_help_panel="Runtime and reproducibility"),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size. Used for checkpoint encoding.", rich_help_panel="Runtime and reproducibility"),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers. Used for checkpoint image loading and image preparation; 0 loads on the caller.", rich_help_panel="Runtime and reproducibility"),
    cpus: int = typer.Option(8, "--cpus", help="CPU threads for PyTorch and numerical operations; separate from image workers.", rich_help_panel="Runtime and reproducibility"),
    out_dir: Path = typer.Option(..., "--out-dir", path_type=Path, help="Output directory for the product. With truth evaluation, writes predictions/ and evaluation/ children.", rich_help_panel="Output and safety"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Clear an existing non-empty output directory after preflight. Execution failures leave partial output.", rich_help_panel="Output and safety"),
    resume: bool = typer.Option(False, "--resume", help="Continue this same request in --out-dir. Incompatible with --overwrite; single writer only.", rich_help_panel="Output and safety"),
    save_object_crops: str = typer.Option("none", "--save-object-crops", help="Crop export: none | separate (per object) | sheet (source-position union) | megacrops (source-position union per distance group). Native RGBA; RGB needed; explicit value required.", rich_help_panel="Output and safety"),
    save_masked_image: str = typer.Option("none", "--save-masked-image", help="Masked image: none (default, no export) | black (foreground black, RGB background) | binary (white foreground, black background) | color (solid class-colored foreground on black; no RGB needed).", rich_help_panel="Output and safety"),
    save_overlay: str = typer.Option("none", "--save-overlay", help="Overlay on original RGB: none (default, no export) | color (class contour colors) | color-fill (semi-transparent class fill plus contours) | monochrome (black/white double contours and IDs).", rich_help_panel="Output and safety"),
    output_bbox_format: str = typer.Option("xywh", "--output-bbox-format", help="Object CSV box format: xywh (default) or xyxy; stored RLE and COCO boxes keep xywh.", rich_help_panel="Output and safety"),
    coco_representation: str = typer.Option("both", "--coco-representation", help="Additive COCO instances export: merged | components | both (default). Offline evaluation rejects an explicit value.", rich_help_panel="Output and safety"),
    coco_mask_format: str = typer.Option("rle", "--coco-mask-format", help="COCO mask representation: rle (default, lossless) | polygon | both. Polygon fills interior holes deterministically with fidelity metadata; online prediction only; offline evaluation rejects an explicit value.", rich_help_panel="Output and safety")
) -> None:
    """Find class-agnostic foreground candidates without fitting a model.

    Publishes a binary foreground union, retained candidates, counts and stop
    reasons; with --truth-data and --coco-instances it also evaluates, and
    --predictions switches to offline evaluation of an existing product.

    Example:
      otuformer downstream segment discover --checkpoint ssl.pth --input-images-dir images --out-dir discovery
    """
    _run(
        "discover",
        {
            "resume": resume,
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
            "counts_reference": counts_reference,
            "feature_source": feature_source,
            "max_candidates": max_candidates,
            "graph_threshold": graph_threshold,
            "min_candidate_area_fraction": min_candidate_area_fraction,
            "seed": seed,
            "deterministic": deterministic,
            "device": device,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "cpus": cpus,
            "megaregion_distance_px": megaregion_distance_px,
            "save_object_crops": save_object_crops,
            "save_masked_image": save_masked_image,
            "save_overlay": save_overlay,
            "output_bbox_format": output_bbox_format,
            "coco_representation": coco_representation,
            "coco_mask_format": coco_mask_format,
        },
        ctx,
    )


def regions_command(
    ctx: typer.Context,
    input_data: Path | None = typer.Option(None, "--input-data", path_type=Path, help="Selection CSV with an image column. Omitted: all source images.", rich_help_panel='Input and identity'),
    reference_data: Path | None = typer.Option(None, "--reference-data", path_type=Path, help="Reference CSV selecting cross-image prototype fitting rows; mutually exclusive with --prototypes.", rich_help_panel='Input and identity'),
    n_reference: int = typer.Option(6000, "--n-reference", help="Absolute number of reference images to sample (default 6000; capped at availability). Requires reference mode.", rich_help_panel='Input and identity'),
    prototypes: Path | None = typer.Option(None, "--prototypes", path_type=Path, help="Saved prototypes.npz to load; never auto-reused from an output directory.", rich_help_panel='Input and identity'),
    predictions: Path | None = typer.Option(None, "--predictions", path_type=Path, help="Saved region prediction product for offline evaluation; no checkpoint, source, reference or prototypes.", rich_help_panel='Input and identity'),
    checkpoint: Path | None = _SOURCE_OPTIONS["checkpoint"],
    spatial_input: Path | None = _SOURCE_OPTIONS["spatial_input"],
    feature_branch: str = _SOURCE_OPTIONS["feature_branch"],
    feature_layers: str | None = typer.Option(None, "--feature-layers", help="Ordered complete transformer block paths, e.g. blocks.2,blocks.11. Mutually exclusive with --feature-layer-preset.", rich_help_panel="Feature source"),
    feature_layer_preset: str | None = typer.Option(None, "--feature-layer-preset", help="Spatial source preset: last, last4, or distributed4. Mutually exclusive with --feature-layers.", rich_help_panel="Feature source"),
    feature_norm: str = typer.Option("backbone", "--feature-norm", help="Feature normalization: backbone (default) | none. Omitted with --prototypes inherits the artifact.", rich_help_panel="Feature source"),
    feature_aggregation: str | None = typer.Option(None, "--feature-aggregation", help="Fixed fusion aggregation: per-layer | mean | concat. Omitted resolves from the source count or inherited recipe; weighted-sum and learned fusion are unsupported.", rich_help_panel="Feature source"),
    feature_fusion: str = typer.Option("single-stage", "--feature-fusion", help="Fusion mode: single-stage (default only). same-grid/multi-scale are unsupported.", rich_help_panel="Feature source"),
    extract_size: str = typer.Option("auto", "--extract-size", help="Network side: auto (default) or a positive patch-compatible integer. Omitted with --prototypes inherits the artifact.", rich_help_panel="Feature source"),
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", path_type=Path, help="Root of original images. Required with --checkpoint, for alpha foreground, and for Part-DINO RAMP pixels.", rich_help_panel="Feature source"),
    method: str = typer.Option("patch", "--method", help="Discovery method: patch (default) | part-dino. Omitted with --prototypes inherits the artifact.", rich_help_panel="Region discovery"),
    k: int = typer.Option(8, "--k", help="Number of clusters (default 8; positive). Omitted with --prototypes inherits the artifact.", rich_help_panel="Region discovery"),
    foreground_source: str = typer.Option("alpha", "--foreground-source", help="Foreground source: alpha (default, online RGBA) | coco_truth | full_image (patch only; rejected by part-dino).", rich_help_panel="Foreground"),
    coco_foreground: Path | None = typer.Option(None, "--coco-foreground", path_type=Path, help="COCO instances JSON supplying oracle non-crowd foreground masks for coco_truth (requires --foreground-source coco_truth; evaluation truth uses --coco-instances).", rich_help_panel="Foreground"),
    foreground_categories: list[str] | None = typer.Option(None, "--foreground-categories", help="Repeatable exact COCO foreground category name for coco_truth; omitted uses all named categories.", rich_help_panel="Foreground"),
    region_resolution: str = typer.Option("model-view", "--region-resolution", help="Part-DINO only. Region working resolution: model-view (default) | original. Original uses defaults (5/2/10) or explicit pixel parameters.", rich_help_panel="Region generation"),
    ramp_width: int = typer.Option(5, "--ramp-width", help="Part-DINO only. RAMP 1-D filter width in working pixels (default 5).", rich_help_panel="Region generation"),
    watershed_min_distance: int = typer.Option(2, "--watershed-min-distance", help="Part-DINO only. Minimum seed distance in working pixels (default 2).", rich_help_panel="Region generation"),
    min_region_area: int = typer.Option(10, "--min-region-area", help="Part-DINO only. Absorb regions smaller than this many working pixels (default 10; 0 disables).", rich_help_panel="Region generation"),
    megaregion_distance_px: float = typer.Option(5.0, "--megaregion-distance-px", help="Inclusive original-pixel foreground distance for transitive spatial groups; finite and >=0 (default 5). Does not change masks or region counts.", rich_help_panel='Region generation'),
    truth_data: Path | None = typer.Option(None, "--truth-data", path_type=Path, help="Truth CSV selecting the exact evaluation images. Online prediction with truth also evaluates; failures cannot silently reduce this truth set.", rich_help_panel="Evaluation and reporting"),
    coco_instances: Path | None = typer.Option(None, "--coco-instances", path_type=Path, help="COCO instances JSON supplying truth masks; required with --truth-data.", rich_help_panel="Evaluation and reporting"),
    categories: list[str] | None = typer.Option(None, "--categories", help="Repeatable exact truth COCO category name, in truth-class order; required when truth COCO has multiple categories.", rich_help_panel="Evaluation and reporting"),
    assume_annotations_complete: bool = typer.Option(False, "--assume-annotations-complete", help="Confirm no selected-category annotations are missing. CSV annotation_status=complete is read automatically; an explicit partial/unknown row wins; annotation presence alone cannot prove completeness.", rich_help_panel="Evaluation and reporting"),
    input_bbox_format: str = typer.Option("xywh", "--input-bbox-format", help="COCO truth/foreground box format: xywh (default), xyxy or auto.", rich_help_panel="Evaluation and reporting"),
    seed: int = typer.Option(42, "--seed", help="Random seed (default 42; non-negative).", rich_help_panel="Runtime and reproducibility"),
    deterministic: bool = typer.Option(
        False,
        "--deterministic",
        help=(
            "Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay."
        ),
        rich_help_panel="Runtime and reproducibility",
    ),
    device: str = typer.Option("auto", "--device", help="Device: auto | cpu | cuda | mps. Used for checkpoint encoding; the linear head trains on CPU and a spatial cache needs no encoder.", rich_help_panel="Runtime and reproducibility"),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size. Used for checkpoint encoding.", rich_help_panel="Runtime and reproducibility"),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers. Used for checkpoint image loading and image preparation; 0 loads on the caller.", rich_help_panel="Runtime and reproducibility"),
    cpus: int = typer.Option(8, "--cpus", help="CPU threads for PyTorch and numerical operations; separate from image workers.", rich_help_panel="Runtime and reproducibility"),
    out_dir: Path = typer.Option(..., "--out-dir", path_type=Path, help="Output directory.", rich_help_panel="Output and safety"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Clear an existing non-empty output directory after preflight. Execution failures leave partial output.", rich_help_panel="Output and safety"),
    resume: bool = typer.Option(False, "--resume", help="Continue this same request in --out-dir. Incompatible with --overwrite; single writer only.", rich_help_panel="Output and safety"),
    save_object_crops: str = typer.Option("none", "--save-object-crops", help="Crop export: none | separate (per object) | sheet (source-position union) | megacrops (source-position union per distance group). Native RGBA; RGB needed; explicit value required.", rich_help_panel="Output and safety"),
    save_masked_image: str = typer.Option("none", "--save-masked-image", help="Masked image: none (default, no export) | black (foreground black, RGB background) | binary (white foreground, black background) | color (solid class-colored foreground on black; no RGB needed).", rich_help_panel="Output and safety"),
    save_overlay: str = typer.Option("none", "--save-overlay", help="Overlay on original RGB: none (default, no export) | color (class contour colors) | color-fill (semi-transparent class fill plus contours) | monochrome (black/white double contours and IDs).", rich_help_panel="Output and safety"),
    output_bbox_format: str = typer.Option("xywh", "--output-bbox-format", help="Object CSV box format: xywh (default) or xyxy; stored RLE and COCO boxes keep xywh.", rich_help_panel="Output and safety"),
    coco_representation: str = typer.Option("both", "--coco-representation", help="Additive COCO instances export: merged | components | both (default). Offline evaluation rejects an explicit value.", rich_help_panel="Output and safety"),
    coco_mask_format: str = typer.Option("rle", "--coco-mask-format", help="COCO mask representation: rle (default, lossless) | polygon | both. Polygon fills interior holes deterministically with fidelity metadata; online prediction only; offline evaluation rejects an explicit value.", rich_help_panel="Output and safety"),
) -> None:
    """Cluster frozen patch descriptors or discover Part-DINO-style regions.

    One invocation fits single-image local clustering, fits cross-image
    prototypes from --reference-data, reuses saved --prototypes, or evaluates
    an existing product offline with --predictions. Full-image patch clustering
    is exploratory and not object discovery; clusters are not anatomical part
    labels.

    Example:
      otuformer downstream segment regions --checkpoint ssl.pth --input-images-dir images --foreground-source alpha --k 8 --out-dir regions
    """
    _run(
        "regions",
        {
            "method": method,
            "k": k,
            "seed": seed,
            "deterministic": deterministic,
            "out_dir": out_dir,
            "overwrite": overwrite,
            "resume": resume,
            "save_object_crops": save_object_crops,
            "megaregion_distance_px": megaregion_distance_px,
            "save_masked_image": save_masked_image,
            "save_overlay": save_overlay,
            "output_bbox_format": output_bbox_format,
            "checkpoint": checkpoint,
            "spatial_input": spatial_input,
            "feature_branch": feature_branch,
            "feature_layers": feature_layers,
            "feature_layer_preset": feature_layer_preset,
            "feature_norm": feature_norm,
            "feature_aggregation": feature_aggregation,
            "feature_fusion": feature_fusion,
            "extract_size": extract_size,
            "input_images_dir": input_images_dir,
            "input_data": input_data,
            "reference_data": reference_data,
            "n_reference": n_reference,
            "prototypes": prototypes,
            "foreground_source": {
                "full-image": "full_image",
                "coco-truth": "coco_truth",
            }.get(foreground_source, foreground_source),
            "coco_foreground": coco_foreground,
            "foreground_categories": tuple(foreground_categories or ()),
            "region_resolution": region_resolution,
            "ramp_width": ramp_width,
            "watershed_min_distance": watershed_min_distance,
            "min_region_area": min_region_area,
            "truth_data": truth_data,
            "coco_instances": coco_instances,
            "categories": tuple(categories or ()),
            "assume_annotations_complete": assume_annotations_complete,
            "input_bbox_format": input_bbox_format,
            "predictions": predictions,
            "coco_representation": coco_representation,
            "coco_mask_format": coco_mask_format,
            "device": device,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "cpus": cpus,
        },
        ctx,
    )


def semantic_train_command(
    ctx: typer.Context,
    train_data: Path = typer.Option(..., "--train-data", path_type=Path, help="CSV of supervised training rows.", rich_help_panel='Input and identity'),
    val_data: Path = typer.Option(..., "--val-data", path_type=Path, help="CSV of disjoint validation rows.", rich_help_panel='Input and identity'),
    coco_instances: Path = typer.Option(..., "--coco-instances", path_type=Path, help="COCO JSON supplying instance masks and named categories for the selected truth rows.", rich_help_panel='Input and identity'),
    categories: list[str] | None = typer.Option(None, "--categories", help="Repeatable exact COCO category name, in class order. Omitted: all named categories; background is class 0.", rich_help_panel='Input and identity'),
    annotations_complete: bool = typer.Option(False, "--assume-annotations-complete", help="Confirm no selected-category annotations are missing. CSV annotation_status=complete is read automatically; an explicit partial/unknown row wins; annotation presence alone cannot prove completeness.", rich_help_panel='Input and identity'),
    input_bbox_format: str = typer.Option("xywh", "--input-bbox-format", help="COCO box format: xywh (default), xyxy or auto.", rich_help_panel='Input and identity'),
    group_column: str | None = typer.Option(None, "--group-column", help="Non-empty specimen/group CSV column. Train checks group-disjoint splits; evaluate records group identity only.", rich_help_panel='Input and identity'),
    checkpoint: Path | None = _SOURCE_OPTIONS["checkpoint"],
    spatial_input: Path | None = _SOURCE_OPTIONS["spatial_input"],
    feature_branch: str = _SOURCE_OPTIONS["feature_branch"],
    feature_layers: str | None = typer.Option(None, "--feature-layers", help="Ordered complete transformer block paths, e.g. blocks.2,blocks.11. Mutually exclusive with --feature-layer-preset. Default is none (omitted): last block.", rich_help_panel="Feature source"),
    feature_layer_preset: str | None = typer.Option(None, "--feature-layer-preset", help="Spatial source preset: last, last4, or distributed4. Default is none (omitted); omitted defaults to last. Mutually exclusive with --feature-layers; explicit paths record no preset.", rich_help_panel="Feature source"),
    feature_aggregation: str | None = typer.Option(None, "--feature-aggregation", help="Spatial fusion aggregation: per-layer (single-source single-stage or same-grid/multi-scale), mean, concat, or weighted-sum (multi-source single-stage). Default is none (omitted); omitted resolves per fusion and source count.", rich_help_panel="Feature source"),
    feature_fusion: str | None = typer.Option(None, "--feature-fusion", help="Spatial fusion mode: single-stage (aggregate layers once), same-grid (progressive fusion at the original patch grid), or multi-scale (progressive fusion on bounded scales). Default is none (omitted); new train uses single-stage.", rich_help_panel="Feature source"),
    feature_norm: str = _SOURCE_OPTIONS["feature_norm"],
    extract_size: str = _SOURCE_OPTIONS["extract_size"],
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", path_type=Path, help="Root of original images. Required with --checkpoint and for RGB exports from a cache.", rich_help_panel="Feature source"),
    arch: str = typer.Option("decoder", "--head-arch", help="Pixel head: decoder (sub-patch convolutional decoder, default) | linear (1x1 probe).", rich_help_panel='Model'),
    upsample: int | None = typer.Option(None, "--head-upsample", help="Sub-patch factor for the decoder: 2 | 4 (default 4 when --head-arch decoder, forced 1 for linear).", rich_help_panel='Model'),
    learning_rate: float = typer.Option(1e-3, "--learning-rate", help="AdamW learning rate for the head; the encoder stays frozen unless --trainable-blocks is positive.", rich_help_panel="Optimization"),
    weight_decay: float = typer.Option(1e-4, "--weight-decay", help="AdamW weight decay for the linear head.", rich_help_panel="Optimization"),
    trainable_blocks: int = typer.Option(0, "--trainable-blocks", help="Unfreeze the last N transformer blocks (decoder only, requires the last block as the read layer and online encoding).", rich_help_panel="Optimization"),
    backbone_learning_rate: float | None = typer.Option(None, "--backbone-learning-rate", help="AdamW learning rate for the unfrozen blocks; default 0.1 x --learning-rate. Rejected when --trainable-blocks is 0.", rich_help_panel="Optimization"),
    max_epochs: int = typer.Option(100, "--max-epochs", help="Total head-training epochs, including completed epochs on resume. Must be positive.", rich_help_panel="Optimization"),
    lr_schedule: str = typer.Option("constant", "--lr-schedule", help="Learning-rate schedule: constant or warmup-cosine.", rich_help_panel="Optimization"),
    warmup_epochs: float = typer.Option(0.0, "--warmup-epochs", help="Warmup length in epochs (warmup-cosine only); finite, non-negative and fractional. Omitted resolves to 3 with warmup-cosine and 0 with constant; explicit 0 disables warmup. An explicit nonzero value is rejected with constant; a resumed run keeps its saved warmup.", rich_help_panel="Optimization"),
    long_tail: str = typer.Option("none", "--long-tail", help="Long-tail weighting: none | ce. ce weights cross-entropy by eligible pixel area; Dice remains unweighted.", rich_help_panel="Optimization"),
    boundary_weight: float = typer.Option(0.0, "--boundary-weight", help="Extra cross-entropy weight on the one-cell inner boundary of the augmented truth: 0 disables. Dice and selection are unchanged.", rich_help_panel="Optimization"),
    augmentation: str = typer.Option("none", "--augmentation", help="Training views: none | conservative | native (experimental). conservative adds photometric jitter and flips; native also crops at the inference tile scale. Both require checkpoint encoding and original RGB; a cache supports none only.", rich_help_panel="Augmentation"),
    early_stopping_patience: int | None = typer.Option(None, "--early-stopping-patience", help="Epochs without improvement of the selection metric before stopping; omit to disable.", rich_help_panel="Validation and checkpoints"),
    select_by: str = typer.Option("miou", "--select-by", help="Best-epoch metric: miou (default) | boundary-iou. Validation always records both; the choice is part of the resume identity.", rich_help_panel="Validation and checkpoints"),
    save_every_epochs: int = typer.Option(10, "--save-every-epochs", help="Save a recovery snapshot every N epochs.", rich_help_panel="Validation and checkpoints"),
    seed: int = typer.Option(42, "--seed", help="Random seed. Must be nonnegative.", rich_help_panel="Runtime and reproducibility"),
    deterministic: bool = typer.Option(
        False,
        "--deterministic",
        help=(
            "Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay."
        ),
        rich_help_panel="Runtime and reproducibility",
    ),
    device: str = typer.Option("auto", "--device", help="Device: auto | cpu | cuda | mps. Used for checkpoint encoding; the linear head trains on CPU and a spatial cache needs no encoder.", rich_help_panel="Runtime and reproducibility"),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size. Used for head updates and checkpoint encoding.", rich_help_panel="Runtime and reproducibility"),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers. Used for checkpoint image loading and image preparation; 0 loads on the caller.", rich_help_panel="Runtime and reproducibility"),
    cpus: int = typer.Option(8, "--cpus", help="CPU threads for PyTorch and numerical operations; separate from image workers.", rich_help_panel="Runtime and reproducibility"),
    out_dir: Path = typer.Option(..., "--out-dir", path_type=Path, help="Output directory.", rich_help_panel="Output and safety"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Clear an existing non-empty output directory after preflight. Execution failures leave partial output.", rich_help_panel="Output and safety"),
    resume: Path | None = typer.Option(None, "--resume", path_type=Path, help="Training snapshot. Resupply matching inputs. Only the same run's head_latest.pth can resume in place. Incompatible with --overwrite.", rich_help_panel="Output and safety")
) -> None:
    """Train one frozen-backbone 1x1 linear head for mutually exclusive classes.

    Selects the best head by foreground validation mIoU and writes a portable
    head.pth plus resumable latest/periodic snapshots. The encoder stays frozen;
    missing prediction support on a validation pixel aborts the epoch.
    Frozen checkpoint training with augmentation=none automatically extracts
    train/validation features into feature_cache/ before fitting. Extraction uses
    --device and --num-workers; the cached head needs no encoder. All training
    routes reject a busy destination. Before the first local committed snapshot,
    retry the original command; a branch keeps --resume PARENT_SNAPSHOT. After
    that pair commits, use --resume head_latest.pth, including after interruption
    of a later replacement. Training boundary validation omits unused HD95;
    offline evaluation retains it.

    Example:
      otuformer downstream segment semantic train --checkpoint ssl.pth --input-images-dir images --train-data train.csv --val-data val.csv --coco-instances masks.json --assume-annotations-complete --out-dir fit
    """
    _run(
        "train",
        {
            "out_dir": out_dir,
            "overwrite": overwrite,
            "checkpoint": checkpoint,
            "spatial_input": spatial_input,
            "feature_branch": feature_branch,
            "feature_layers": feature_layers,
            "feature_layer_preset": feature_layer_preset,
            "feature_aggregation": feature_aggregation,
            "feature_fusion": feature_fusion,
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
            "boundary_weight": boundary_weight,
            "arch": arch,
            "upsample": upsample,
            "trainable_blocks": trainable_blocks,
            "backbone_learning_rate": backbone_learning_rate,
            "select_by": select_by,
            "augmentation": augmentation,
            "seed": seed,
            "deterministic": deterministic,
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
    head: Path = typer.Option(..., "--head", path_type=Path, help="Fitted inference head (head.pth).", rich_help_panel='Input and identity'),
    input_data: Path | None = typer.Option(None, "--input-data", path_type=Path, help="Selection CSV with an image column. Omitted: all source images.", rich_help_panel='Input and identity'),
    categories: list[str] | None = typer.Option(None, "--categories", help="Repeatable exact trained category name. Omitted: all classes. Filters final outputs after full-model prediction; keeps original IDs and class map.", rich_help_panel='Input and identity'),
    checkpoint: Path | None = _SOURCE_OPTIONS["checkpoint"],
    spatial_input: Path | None = _SOURCE_OPTIONS["spatial_input"],
    feature_branch: str = _SOURCE_OPTIONS["feature_branch"],
    feature_layers: str | None = typer.Option(None, "--feature-layers", help="Ordered complete transformer block paths, e.g. blocks.2,blocks.11. Mutually exclusive with --feature-layer-preset. Default is none (omitted): inherits the fitted head layers.", rich_help_panel="Feature source"),
    feature_layer_preset: str | None = typer.Option(None, "--feature-layer-preset", help="Spatial source preset: last, last4, or distributed4. Default is none (omitted); omitted inherits the fitted selector identity. Mutually exclusive with --feature-layers; explicit conflicts fail.", rich_help_panel="Feature source"),
    feature_aggregation: str | None = typer.Option(None, "--feature-aggregation", help="Spatial fusion aggregation: per-layer (single-source single-stage or same-grid/multi-scale), mean, concat, or weighted-sum (multi-source single-stage). Default is none (omitted); omitted inherits the fitted recipe and explicit conflicts fail.", rich_help_panel="Feature source"),
    feature_fusion: str | None = typer.Option(None, "--feature-fusion", help="Spatial fusion mode: single-stage (aggregate layers once), same-grid (progressive fusion at the original patch grid), or multi-scale (progressive fusion on bounded scales). Default is none (omitted); omitted inherits the fitted recipe and explicit conflicts fail.", rich_help_panel="Feature source"),
    feature_norm: str = _SOURCE_OPTIONS["feature_norm"],
    # Prediction can only use the fitted head size, so the value is hidden and
    # any explicit use is rejected instead of silently matching the head.
    extract_size: str = typer.Option("auto", "--extract-size", hidden=True, help="Prediction uses the fitted head size; an explicit value must match it, so removing the option is required.", rich_help_panel="Feature source"),
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", path_type=Path, help="Root of original images. Required with --checkpoint and for RGB exports from a cache.", rich_help_panel="Feature source"),
    inference_mode: str = typer.Option("whole", "--inference-mode", help="Inference: whole | sliding. Sliding requires checkpoint encoding, original RGB and --tile-size; a cache supports whole only.", rich_help_panel="Inference"),
    tile_size: int | None = typer.Option(None, "--tile-size", help="Square tile side in original-image pixels; required for sliding. Network input size stays fixed by the fitted head.", rich_help_panel="Inference"),
    tile_overlap: float = typer.Option(0.25, "--tile-overlap", help="Sliding-window overlap in [0,1); overlapping logits are averaged. Do not set explicitly in whole mode.", rich_help_panel="Inference"),
    tta_scales: list[int] | None = typer.Option(None, "--tta-scales", help="Extra network sizes for multi-scale TTA; the fitted head size is always included. Per-scale probabilities are averaged over supporting scales. Needs a checkpoint, not a cache.", rich_help_panel="Inference"),
    refine_boundaries: str = typer.Option("guided", "--refine-boundaries", help="Boundary refinement before argmax: guided (default; RGB-luma guided filter; needs original pixels) | none (cache-only opt-out). Changes published masks, counts and scores.", rich_help_panel="Inference"),
    min_region_score: float = typer.Option(0.5, "--min-region-score", help="Drop predicted regions whose mean class probability is below this value in [0,1] (default 0.5); 0 keeps every region. Rejected region pixels become background.", rich_help_panel="Inference"),
    min_region_area_fraction: float = typer.Option(0.0, "--min-region-area-fraction", help="Drop predicted regions smaller than this fraction of the full source image, in [0,1]; 0 keeps every region. Rejected region pixels become background.", rich_help_panel="Inference"),
    megaregion_distance_px: float = typer.Option(5.0, "--megaregion-distance-px", help="Inclusive original-pixel foreground distance for transitive spatial groups; finite and >=0 (default 5). Does not change masks or region counts.", rich_help_panel='Inference'),
    connectivity: int = typer.Option(8, "--connectivity", help="Connectivity: 4 | 8 for same-class regions and components. Changes counts only, not saved scored regions, class masks or pixel metrics.", rich_help_panel="Evaluation and reporting"),
    device: str = typer.Option("auto", "--device", help="Device: auto | cpu | cuda | mps. Used for checkpoint encoding; the linear head trains on CPU and a spatial cache needs no encoder.", rich_help_panel="Runtime and reproducibility"),
    deterministic: bool = typer.Option(
        False,
        "--deterministic",
        help=(
            "Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay."
        ),
        rich_help_panel="Runtime and reproducibility",
    ),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size. Used for checkpoint encoding.", rich_help_panel="Runtime and reproducibility"),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers. Used for checkpoint image loading and image preparation; 0 loads on the caller.", rich_help_panel="Runtime and reproducibility"),
    cpus: int = typer.Option(8, "--cpus", help="CPU threads for PyTorch and numerical operations; separate from image workers.", rich_help_panel="Runtime and reproducibility"),
    out_dir: Path = typer.Option(..., "--out-dir", path_type=Path, help="Output directory.", rich_help_panel="Output and safety"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Clear an existing non-empty output directory after preflight. Execution failures leave partial output.", rich_help_panel="Output and safety"),
    resume: bool = typer.Option(False, "--resume", help="Continue this same request in --out-dir. Incompatible with --overwrite; single writer only.", rich_help_panel="Output and safety"),
    save_object_crops: str = typer.Option("none", "--save-object-crops", help="Crop export: none | separate (per object) | sheet (source-position union) | megacrops (source-position union per distance group). Native RGBA; RGB needed; explicit value required.", rich_help_panel="Output and safety"),
    save_masked_image: str = typer.Option("none", "--save-masked-image", help="Masked image: none (default, no export) | black (foreground black, RGB background) | binary (white foreground, black background) | color (solid class-colored foreground on black; no RGB needed).", rich_help_panel="Output and safety"),
    save_overlay: str = typer.Option("none", "--save-overlay", help="Overlay on original RGB: none (default, no export) | color (class contour colors) | color-fill (semi-transparent class fill plus contours) | monochrome (black/white double contours and IDs).", rich_help_panel="Output and safety"),
    output_bbox_format: str = typer.Option("xywh", "--output-bbox-format", help="Object CSV box format: xywh (default) or xyxy; stored RLE and COCO boxes keep xywh.", rich_help_panel="Output and safety"),
    coco_representation: str = typer.Option("both", "--coco-representation", help="Additive COCO instances export: merged | components | both (default). Offline evaluation rejects an explicit value.", rich_help_panel="Output and safety"),
    coco_mask_format: str = typer.Option("rle", "--coco-mask-format", help="COCO mask representation: rle (default, lossless) | polygon | both. Polygon fills interior holes deterministically with fidelity metadata; online prediction only; offline evaluation rejects an explicit value.", rich_help_panel="Output and safety")
) -> None:
    """Predict class masks from a fitted head at its trained network size.

    Publishes lossless class PNGs with their prediction support, scored regions
    and provenance. Use --inference-mode sliding with --tile-size for large
    images; a completed cache supports whole-image prediction only.

    Example:
      otuformer downstream segment semantic predict --head fit/head.pth --spatial-input cache --out-dir predictions
    """
    _run(
        "predict",
        {
            "resume": resume,
            "out_dir": out_dir,
            "overwrite": overwrite,
            "head": head,
            "checkpoint": checkpoint,
            "spatial_input": spatial_input,
            "feature_branch": feature_branch,
            "feature_layers": feature_layers,
            "feature_layer_preset": feature_layer_preset,
            "feature_aggregation": feature_aggregation,
            "feature_fusion": feature_fusion,
            "feature_norm": feature_norm,
            "extract_size": extract_size,
            "input_images_dir": input_images_dir,
            "input_data": input_data,
            "categories": tuple(categories or ()),
            "inference_mode": inference_mode,
            "tile_size": tile_size,
            "tile_overlap": tile_overlap,
            "connectivity": connectivity,
            "min_region_score": min_region_score,
            "min_region_area_fraction": min_region_area_fraction,
            "refine_boundaries": refine_boundaries,
            "tta_scales": tuple(tta_scales or ()),
            "megaregion_distance_px": megaregion_distance_px,
            "save_object_crops": save_object_crops,
            "save_masked_image": save_masked_image,
            "save_overlay": save_overlay,
            "output_bbox_format": output_bbox_format,
            "coco_representation": coco_representation,
            "coco_mask_format": coco_mask_format,
            "device": device,
            "deterministic": deterministic,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "cpus": cpus,
        },
        ctx,
    )


def semantic_evaluate_command(
    ctx: typer.Context,
    predictions: Path = typer.Option(..., "--predictions", path_type=Path, help="Saved prediction product for offline evaluation, with no checkpoint or spatial input. Keep --out-dir separate from this product.", rich_help_panel='Input and identity'),
    truth_data: Path = typer.Option(..., "--truth-data", path_type=Path, help="Truth CSV selecting the exact evaluation images. Online prediction with truth also evaluates; failures cannot silently reduce this truth set.", rich_help_panel='Input and identity'),
    coco_instances: Path = typer.Option(..., "--coco-instances", path_type=Path, help="COCO JSON supplying instance masks and named categories for the selected truth rows.", rich_help_panel='Input and identity'),
    categories: list[str] | None = typer.Option(None, "--categories", help="Repeatable exact saved category name to report. Omitted: all saved classes. Loads full truth so cross-class errors still count; IDs and full confusion axes are preserved.", rich_help_panel='Input and identity'),
    annotations_complete: bool = typer.Option(False, "--assume-annotations-complete", help="Confirm no selected-category annotations are missing. CSV annotation_status=complete is read automatically; an explicit partial/unknown row wins; annotation presence alone cannot prove completeness.", rich_help_panel='Input and identity'),
    input_bbox_format: str = typer.Option("xywh", "--input-bbox-format", help="COCO box format: xywh (default), xyxy or auto.", rich_help_panel='Input and identity'),
    group_column: str | None = typer.Option(None, "--group-column", help="Non-empty specimen/group CSV column. Train checks group-disjoint splits; evaluate records group identity only.", rich_help_panel='Input and identity'),
    counts_reference: str | None = typer.Option(None, "--counts-reference", help="Truth CSV count column matching the selected semantic regions; part counts are not specimen counts.", rich_help_panel="Evaluation and reporting"),
    connectivity: int | None = typer.Option(None, "--connectivity", help="Connectivity: 4 | 8 for same-class regions and components. Changes counts only, not saved scored regions, class masks or pixel metrics.", rich_help_panel="Evaluation and reporting"),
    boundary_tolerance_px: int | None = typer.Option(None, "--boundary-tolerance-px", help="Positive boundary tolerance in original pixels. Omitted: max(1, floor(0.0025 * image diagonal + 0.5)).", rich_help_panel="Evaluation and reporting"),
    cpus: int = typer.Option(8, "--cpus", help="CPU threads for PyTorch and numerical operations; separate from image workers.", rich_help_panel="Runtime and reproducibility"),
    out_dir: Path = typer.Option(..., "--out-dir", path_type=Path, help="Evaluation report directory; separate from the prediction product.", rich_help_panel="Output and safety"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Clear an existing non-empty output directory after preflight. Execution failures leave partial output.", rich_help_panel="Output and safety")
) -> None:
    """Score a saved prediction product offline against explicit truth rows.

    Builds no model and opens no RGB. Missing prediction support or a truth image
    without a prediction makes formal coverage incomplete instead of shrinking
    the denominator.

    Example:
      otuformer downstream segment semantic evaluate --predictions predictions --truth-data test.csv --coco-instances masks.json --assume-annotations-complete --out-dir evaluation
    """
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
            "counts_reference": counts_reference,
            "boundary_tolerance_px": boundary_tolerance_px,
            "cpus": cpus,
        },
        ctx,
    )


def exemplar_command(
    ctx: typer.Context,
    input_data: Path | None = typer.Option(None, "--input-data", path_type=Path, help="Selection CSV with an image column. Omitted: all source images.", rich_help_panel='Input and identity'),
    predictions: Path | None = typer.Option(None, "--predictions", path_type=Path, help="Saved prediction product for offline evaluation, with no checkpoint or spatial input. Keep --out-dir separate from this product.", rich_help_panel='Input and identity'),
    reference_data: Path | None = typer.Option(None, "--reference-data", path_type=Path, help="Human reference CSV (one row per reference; supports mask/box/point/alpha/full-image; extra metadata columns are ignored). Mutually exclusive with --reference-manifest; online inference requires one reference source.", rich_help_panel='Input and identity'),
    reference_manifest: Path | None = typer.Option(None, "--reference-manifest", path_type=Path, help="Advanced frozen otuformer.exemplar.references.v1 JSON manifest; mutually exclusive with --reference-data.", rich_help_panel='Input and identity'),
    foreground_source: str = typer.Option("auto", "--foreground-source", help="Reference foreground source: auto (default: explicit support data -> annotation; matching COCO annotations -> annotation mask/box; RGBA alpha -> alpha; never guesses plain RGB), annotation | alpha | full-image.", rich_help_panel='Input and identity'),
    coco_instances: Path | None = typer.Option(None, "--coco-instances", path_type=Path, help="COCO JSON supplying instance masks and named categories for the selected truth rows; also supplies reference mask/box annotations for --reference-data with the single concept when no inline support is present.", rich_help_panel='Input and identity'),
    truth_data: Path | None = typer.Option(None, "--truth-data", path_type=Path, help="Truth CSV selecting the exact evaluation images. Online prediction with truth also evaluates; failures cannot silently reduce this truth set.", rich_help_panel='Input and identity'),
    categories: list[str] | None = typer.Option(None, "--categories", help="Repeatable exact truth COCO category name, in truth-class order; --reference-data requires one concept name unless inferred from a single COCO category.", rich_help_panel='Input and identity'),
    assume_annotations_complete: bool = typer.Option(False, "--assume-annotations-complete", help="Confirm no selected-category annotations are missing. CSV annotation_status=complete is read automatically; an explicit partial/unknown row wins; annotation presence alone cannot prove completeness.", rich_help_panel='Input and identity'),
    input_bbox_format: str = typer.Option("xywh", "--input-bbox-format", help="COCO box format: xywh (default), xyxy or auto.", rich_help_panel='Input and identity'),
    checkpoint: Path | None = _SOURCE_OPTIONS["checkpoint"],
    spatial_input: Path | None = _SOURCE_OPTIONS["spatial_input"],
    feature_branch: str = _SOURCE_OPTIONS["feature_branch"],
    feature_layers: str | None = typer.Option(None, "--feature-layers", help="Ordered complete transformer block paths, e.g. blocks.2,blocks.11. Mutually exclusive with --feature-layer-preset.", rich_help_panel="Feature source"),
    feature_layer_preset: str | None = typer.Option(None, "--feature-layer-preset", help="Spatial source preset: last, last4, or distributed4. Mutually exclusive with --feature-layers.", rich_help_panel="Feature source"),
    feature_norm: str = _SOURCE_OPTIONS["feature_norm"],
    feature_aggregation: str | None = typer.Option(None, "--feature-aggregation", help="Fixed fusion aggregation: per-layer | mean | concat. Omitted resolves from the source count or inherited recipe; weighted-sum and learned fusion are unsupported.", rich_help_panel="Feature source"),
    feature_fusion: str = typer.Option("single-stage", "--feature-fusion", help="Fusion mode: single-stage (default only). same-grid/multi-scale are unsupported.", rich_help_panel="Feature source"),
    extract_size: str = _SOURCE_OPTIONS["extract_size"],
    input_images_dir: Path | None = typer.Option(None, "--input-images-dir", path_type=Path, help="Root of original images. Required with --checkpoint and for RGB exports from a cache.", rich_help_panel="Feature source"),
    basis_artifact: Path | None = typer.Option(None, "--basis-artifact", path_type=Path, help="Compatible positional-basis NPZ for spatial-input debiased inference.", rich_help_panel="Feature source"),
    support_type: str | None = typer.Option(None, "--support-type", help="Annotation reference support: mask | box | point (only with foreground-source annotation; inferred from unambiguous CSV or COCO mask/box).", rich_help_panel="Exemplar"),
    reference_mode: str = typer.Option("multi-shot", "--reference-mode", help="Reference prompt mode: one-shot | multi-shot (default).", rich_help_panel="Exemplar"),
    fusion_mode: str = typer.Option("prototype", "--fusion-mode", help="Official prototype averaging (default) or operator-approved score-fusion extension.", rich_help_panel="Exemplar"),
    feature_view: str = typer.Option("raw", "--feature-view", help="Feature view: raw (default) | debiased.", rich_help_panel="Exemplar"),
    calibration_data: Path | None = typer.Option(None, "--calibration-data", path_type=Path, help="Calibration selection CSV; must be paired with --calibration-coco-instances.", rich_help_panel="Exemplar"),
    calibration_coco_instances: Path | None = typer.Option(None, "--calibration-coco-instances", path_type=Path, help="Calibration COCO instances JSON.", rich_help_panel="Exemplar"),
    megaregion_distance_px: float = typer.Option(5.0, "--megaregion-distance-px", help="Inclusive original-pixel foreground distance for transitive spatial groups; finite and >=0 (default 5). Does not change masks or region counts.", rich_help_panel='Exemplar'),
    boundary_tolerance_px: int | None = typer.Option(None, "--boundary-tolerance-px", help="Positive boundary tolerance in original pixels. Omitted: max(1, floor(0.0025 * image diagonal + 0.5)).", rich_help_panel="Evaluation and reporting"),
    connectivity: int = typer.Option(8, "--connectivity", help="Connectivity: 4 | 8 for same-class regions and components. Changes counts only, not saved scored regions, class masks or pixel metrics.", rich_help_panel="Evaluation and reporting"),
    counts_reference: str | None = typer.Option(None, "--counts-reference", help="Truth CSV count column for candidate-component counts only; fixed candidate-components semantics, auto-enables component export online.", rich_help_panel="Evaluation and reporting"),
    device: str = typer.Option("auto", "--device", help="Device: auto | cpu | cuda | mps. Used for checkpoint encoding; the linear head trains on CPU and a spatial cache needs no encoder.", rich_help_panel="Runtime and reproducibility"),
    deterministic: bool = typer.Option(
        False,
        "--deterministic",
        help=(
            "Enable strict deterministic PyTorch kernels where this mode executes a PyTorch model. Rejects unsupported operations, unmet CUDA prerequisites and non-PyTorch cached, table-only, ONNX-only or offline modes. Does not disable random augmentation or promise cross-device replay."
        ),
        rich_help_panel="Runtime and reproducibility",
    ),
    batch_size: int = typer.Option(32, "--batch-size", help="Batch size. Used for checkpoint encoding.", rich_help_panel="Runtime and reproducibility"),
    num_workers: int = typer.Option(4, "--num-workers", help="DataLoader workers. Used for checkpoint image loading and image preparation; 0 loads on the caller.", rich_help_panel="Runtime and reproducibility"),
    cpus: int = typer.Option(8, "--cpus", help="CPU threads for PyTorch and numerical operations; separate from image workers.", rich_help_panel="Runtime and reproducibility"),
    out_dir: Path = typer.Option(..., "--out-dir", path_type=Path, help="Output directory.", rich_help_panel="Output and safety"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Clear an existing non-empty output directory after preflight. Execution failures leave partial output.", rich_help_panel="Output and safety"),
    resume: bool = typer.Option(False, "--resume", help="Continue this same request in --out-dir. Incompatible with --overwrite; single writer only.", rich_help_panel="Output and safety"),
    save_object_crops: str = typer.Option("none", "--save-object-crops", help="Crop export: none | separate (per object) | sheet (source-position union) | megacrops (source-position union per distance group). Native RGBA; RGB needed; explicit value required.", rich_help_panel="Output and safety"),
    save_masked_image: str = typer.Option("none", "--save-masked-image", help="Masked image: none (default, no export) | black (foreground black, RGB background) | binary (white foreground, black background) | color (solid class-colored foreground on black; no RGB needed).", rich_help_panel="Output and safety"),
    save_overlay: str = typer.Option("none", "--save-overlay", help="Overlay on original RGB: none (default, no export) | color (class contour colors) | color-fill (semi-transparent class fill plus contours) | monochrome (black/white double contours and IDs).", rich_help_panel="Output and safety"),
    save_support: str = typer.Option("none", "--save-support", help="Support PNG export: none (default, no export) | png (0/255 support image saved next to its label as labels/<stem>.support.png).", rich_help_panel="Output and safety"),
    output_bbox_format: str = typer.Option("xywh", "--output-bbox-format", help="Object CSV box format: xywh (default) or xyxy; stored RLE and COCO boxes keep xywh.", rich_help_panel="Output and safety"),
    coco_representation: str = typer.Option("both", "--coco-representation", help="Additive COCO instances export: merged | components | both (default). Offline evaluation rejects an explicit value.", rich_help_panel="Output and safety"),
    coco_mask_format: str = typer.Option("rle", "--coco-mask-format", help="COCO mask representation: rle (default, lossless) | polygon | both. Polygon fills interior holes deterministically with fidelity metadata; online prediction only; offline evaluation rejects an explicit value.", rich_help_panel="Output and safety"),
    export_components: bool = typer.Option(False, "--export-components", help="Explicitly export connected candidate component regions derived from the merged mask (auto-enabled by --counts-reference online).", rich_help_panel="Output and safety"),
    save_basis: Path | None = typer.Option(None, "--save-basis", path_type=Path, help="Write the computed positional-basis NPZ for checkpoint debiased inference.", rich_help_panel="Output and safety"),
) -> None:
    """Match a reference concept across target images with frozen spatial features.

    Use a human reference CSV (one row per reference; annotation supports, RGBA
    alpha, or explicit full-image) or an advanced frozen JSON manifest. Frozen
    inference research only; not a detector or instance segmenter.

    Example:
      otuformer downstream segment exemplar --checkpoint ssl.pth --input-images-dir images --categories Head --reference-data refs.csv --input-data targets.csv --out-dir matching
    """
    _run(
        "exemplar",
        {
            "input_data": input_data,
            "predictions": predictions,
            "reference_data": reference_data,
            "reference_manifest": reference_manifest,
            "foreground_source": foreground_source,
            "coco_instances": coco_instances,
            "checkpoint": checkpoint,
            "spatial_input": spatial_input,
            "feature_branch": feature_branch,
            "feature_layers": feature_layers,
            "feature_layer_preset": feature_layer_preset,
            "feature_norm": feature_norm,
            "feature_aggregation": feature_aggregation,
            "feature_fusion": feature_fusion,
            "extract_size": extract_size,
            "input_images_dir": input_images_dir,
            "basis_artifact": basis_artifact,
            "support_type": support_type,
            "reference_mode": reference_mode,
            "fusion_mode": fusion_mode,
            "feature_view": feature_view,
            "calibration_data": calibration_data,
            "calibration_coco_instances": calibration_coco_instances,
            "truth_data": truth_data,
            "categories": tuple(categories or ()),
            "assume_annotations_complete": assume_annotations_complete,
            "input_bbox_format": input_bbox_format,
            "boundary_tolerance_px": boundary_tolerance_px,
            "connectivity": connectivity,
            "counts_reference": counts_reference,
            "device": device,
            "deterministic": deterministic,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "cpus": cpus,
            "out_dir": out_dir,
            "overwrite": overwrite,
            "resume": resume,
            "save_object_crops": save_object_crops,
            "megaregion_distance_px": megaregion_distance_px,
            "save_masked_image": save_masked_image,
            "save_overlay": save_overlay,
            "save_support": save_support,
            "output_bbox_format": output_bbox_format,
            "coco_representation": coco_representation,
            "coco_mask_format": coco_mask_format,
            "export_components": export_components,
            "save_basis": save_basis,
        },
        ctx,
    )


app.command("discover", help=f"{discover_command.__doc__}\nDocs:\n  {docs_url('downstream-segment-discover')}")(discover_command)
app.command("regions", help=f"{regions_command.__doc__}\nDocs:\n  {docs_url('downstream-segment-regions')}")(regions_command)
app.command("exemplar", help=f"{exemplar_command.__doc__}\nDocs:\n  {docs_url('downstream-segment-exemplar')}")(exemplar_command)
semantic_app.command("train", help=f"{semantic_train_command.__doc__}\nDocs:\n  {docs_url('downstream-segment-semantic') + '#train'}")(semantic_train_command)
semantic_app.command("predict", help=f"{semantic_predict_command.__doc__}\nDocs:\n  {docs_url('downstream-segment-semantic') + '#predict'}")(semantic_predict_command)
semantic_app.command("evaluate", help=f"{semantic_evaluate_command.__doc__}\nDocs:\n  {docs_url('downstream-segment-semantic') + '#evaluate'}")(semantic_evaluate_command)
