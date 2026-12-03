"""``otuformer downstream measure`` - deterministic mask geometry.

The leaf parses, validates and renders only. Task behaviour lives in
``otuformer.downstream.measure``; no numerical package is imported for
``--help`` or schema export.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from otuformer.cli import docs_url, format_user_command
from otuformer.cli.constraints import validate_measure_options

COMMAND = "downstream measure"
LOG_STEM = "downstream-measure"


def measure_command(
    ctx: typer.Context,
    input_images_dir: Path | None = typer.Option(
        None,
        "--input-images-dir",
        help="Root of the original images. Required with --coco-instances; "
        "unavailable with --mask-dir, where figures draw on the mask itself.",
        path_type=Path,
        rich_help_panel="Input",
    ),
    coco_instances: Path | None = typer.Option(
        None,
        "--coco-instances",
        help="COCO instance annotations. Exactly one of this and --mask-dir. "
        "Every selected annotation needs a decodable segmentation mask.",
        path_type=Path,
        rich_help_panel="Input",
    ),
    categories: list[str] | None = typer.Option(
        None,
        "--categories",
        help="Repeatable exact COCO category name. Default: every category. "
        "Image coverage always keeps the full selected image denominator.",
        rich_help_panel="Input",
    ),
    mask_dir: Path | None = typer.Option(
        None,
        "--mask-dir",
        help="Directory of existing PNG masks, scanned recursively. Exactly one of "
        "this and --coco-instances.",
        path_type=Path,
        rich_help_panel="Input",
    ),
    mask_kind: str = typer.Option(
        "alpha",
        "--mask-kind",
        help="PNG mask encoding: alpha (binary RGBA alpha, the default for cutout "
        "exports), binary (0/1 or 0/255 grayscale), or labels (integer ids). "
        "Mask mode only.",
        case_sensitive=False,
        rich_help_panel="Input",
    ),
    section_step_px: float = typer.Option(
        1.0,
        "--section-step-px",
        help="Scan-offset spacing in original pixels. Coarser steps can miss narrow "
        "raw peaks and reduce local filter references.",
        rich_help_panel="Sections and filtering",
    ),
    section_interval_policy: str = typer.Option(
        "longest",
        "--section-interval-policy",
        help="Per-section length used for filtering and summaries: longest single "
        "interval (default) or legacy outer span across intervals.",
        case_sensitive=False,
        rich_help_panel="Sections and filtering",
    ),
    section_cross_axis_policy: str = typer.Option(
        "none", "--section-cross-axis-policy", case_sensitive=False,
        help="none (default) skips dual-axis support; diagnose reports exact dual-axis support; either/both additionally measure derived support without replacing originals.",
        rich_help_panel="Sections and filtering",
    ),
    filter_low_valley_ratio: float | None = typer.Option(
        None, "--filter-low-valley-ratio", help="Enable low-tail screening with valley ratio in (0,1); smaller is stricter. Disabled by default.",
        rich_help_panel="Sections and filtering",
    ),
    filter_high_valley_ratio: float | None = typer.Option(
        None, "--filter-high-valley-ratio", help="Independent rare-high valley ratio in (0,1), using 64/128-bin smoothed histogram consensus. Disabled by default.",
        rich_help_panel="Sections and filtering",
    ),
    section_filter: str = typer.Option(
        "continuity",
        "--section-filter",
        help="continuity (default) excludes short local upward sections on a robust "
        "local baseline; none keeps raw sections only.",
        case_sensitive=False,
        rich_help_panel="Sections and filtering",
    ),
    filter_window_fraction: float = typer.Option(
        0.10,
        "--filter-window-fraction",
        help="Local baseline window as a fraction of the scan-offset support span.",
        rich_help_panel="Sections and filtering",
    ),
    filter_mad_multiplier: float = typer.Option(
        3.0,
        "--filter-mad-multiplier",
        help="Upward threshold in scaled median absolute deviations.",
        rich_help_panel="Sections and filtering",
    ),
    filter_max_excursion_fraction: float = typer.Option(
        0.05,
        "--filter-max-excursion-fraction",
        help="Maximum consecutive flagged scan extent as a fraction of the "
        "scan-offset support span. It limits scan positions, not appendage length.",
        rich_help_panel="Sections and filtering",
    ),
    axes_file: Path | None = typer.Option(
        None,
        "--axes-file",
        help="Per-object angle corrections exported by a previous run. "
        "override_angle_deg is in degrees from image +x toward image +y (clockwise "
        "on screen), normalized modulo 180, so 10 and 190 name the same line. "
        "Blank keeps the automatic PCA direction; the angle sets section-line axis "
        "1 and axis 2 is perpendicular.",
        path_type=Path,
        rich_help_panel="Axes and calibration",
    ),
    pixel_size_um: float | None = typer.Option(
        None,
        "--pixel-size-um",
        help="Isotropic micrometres per pixel for this input resolution.",
        rich_help_panel="Axes and calibration",
    ),
    calibration_file: Path | None = typer.Option(
        None,
        "--calibration-file",
        help="CSV with image_key,pixel_size_um; per-image values override "
        "--pixel-size-um.",
        path_type=Path,
        rich_help_panel="Axes and calibration",
    ),
    skeleton_length: bool = typer.Option(
        False,
        "--skeleton-length",
        help="Measure a skeleton main path on the largest foreground component: "
        "skeletonize it, build a weighted 8-neighbour pixel graph, and report the "
        "endpoint pair with the greatest shortest-path distance, its chord, the "
        "path/chord ratio, endpoint and junction counts, and ignored component "
        "area. A centre-line estimate, not anatomical body length.",
        rich_help_panel="Skeleton",
    ),
    skeleton_prune_length_px: float | None = typer.Option(
        None,
        "--skeleton-prune-length-px",
        help="Remove terminal skeleton branches (endpoint to first junction) no "
        "longer than this pixel length in one simultaneous pass, keeping junctions, "
        "then report the pruned path beside the raw one. Implies --skeleton-length; "
        "no threshold is guessed.",
        rich_help_panel="Skeleton",
    ),
    cpus: int = typer.Option(
        8,
        "--cpus",
        help="Image-level worker processes, capped by the selected image count. "
        "1 runs serially.",
        rich_help_panel="Runtime and output",
    ),
    visualise: bool = typer.Option(
        False,
        "--visualise",
        help="Write mask/section overlays plus unfiltered position profiles and "
        "span histograms.",
        rich_help_panel="Runtime and output",
    ),
    save_sections: bool = typer.Option(
        False,
        "--save-sections",
        help="Write the long per-section table (sections.csv) and the interval JSONL. "
        "Off by default: they are the largest outputs and are only needed for "
        "interval-level review.",
        rich_help_panel="Runtime and output",
    ),
    out_dir: Path = typer.Option(
        ...,
        "--out-dir",
        help="New run directory. Never overlaps an input directory.",
        path_type=Path,
        rich_help_panel="Runtime and output",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Clear an existing non-empty output directory after preflight. "
        "Execution failures leave partial output.",
        rich_help_panel="Runtime and output",
    ),
) -> None:
    """Measure existing masks without a backbone, checkpoint or GPU.

    Reference axes are geometric PCA directions, not anatomical axes; a
    whole-mask span is a projection, not a body length. Default continuity
    filtering flags short local upward sections and is a heuristic, never
    appendage removal.

    Examples:

      otuformer downstream measure --mask-dir masks --out-dir runs/measure

      otuformer downstream measure --coco-instances ann/instances.json \
          --input-images-dir images --categories Head --categories Elytron \
          --pixel-size-um 0.5 --visualise --out-dir runs/measure

    Docs:
      https://github.com/zf-meng/OTU-Former/blob/main/docs/commands/downstream-measure.md
    """
    from otuformer.downstream.measure.inputs import MeasureInputError, prepare_measure
    from otuformer.downstream.measure.records import MeasureOptions

    values: dict[str, object] = {
        "input_images_dir": input_images_dir,
        "coco_instances": coco_instances,
        "categories": categories,
        "mask_dir": mask_dir,
        "mask_kind": mask_kind,
        "section_step_px": section_step_px,
        "section_interval_policy": section_interval_policy,
        "section_cross_axis_policy": section_cross_axis_policy,
        "filter_low_valley_ratio": filter_low_valley_ratio,
        "filter_high_valley_ratio": filter_high_valley_ratio,
        "section_filter": section_filter,
        "filter_window_fraction": filter_window_fraction,
        "filter_mad_multiplier": filter_mad_multiplier,
        "filter_max_excursion_fraction": filter_max_excursion_fraction,
        "axes_file": axes_file,
        "pixel_size_um": pixel_size_um,
        "calibration_file": calibration_file,
        "skeleton_length": skeleton_length,
        "skeleton_prune_length_px": skeleton_prune_length_px,
        "cpus": cpus,
        "visualise": visualise,
        "save_sections": save_sections,
        "out_dir": out_dir,
        "overwrite": overwrite,
    }
    explicit = frozenset(_explicit(ctx, values))
    options = MeasureOptions(
        input_images_dir=input_images_dir,
        coco_instances=coco_instances,
        categories=tuple(categories or ()),
        mask_dir=mask_dir,
        mask_kind=mask_kind.lower(),
        section_step_px=section_step_px,
        section_interval_policy=section_interval_policy.lower(),
        section_cross_axis_policy=section_cross_axis_policy.lower(),
        filter_low_valley_ratio=filter_low_valley_ratio,
        filter_high_valley_ratio=filter_high_valley_ratio,
        section_filter=section_filter.lower(),
        filter_window_fraction=filter_window_fraction,
        filter_mad_multiplier=filter_mad_multiplier,
        filter_max_excursion_fraction=filter_max_excursion_fraction,
        axes_file=axes_file,
        pixel_size_um=pixel_size_um,
        calibration_file=calibration_file,
        skeleton_length=skeleton_length,
        skeleton_prune_length_px=skeleton_prune_length_px,
        cpus=cpus,
        visualise=visualise,
        save_sections=save_sections,
        out_dir=out_dir,
        overwrite=overwrite,
    )
    try:
        validate_measure_options(values, explicit_options=explicit)
        prepared = prepare_measure(
            options,
            explicit=explicit,
            requested=_requested(ctx, values),
        )
        # Imported only after the dependency preflight so a missing optional extra
        # reports its install hint instead of a bare ModuleNotFoundError.
        from otuformer.downstream.measure.runtime import run_measure

        outcome = run_measure(
            prepared,
            command_line=format_user_command(ctx, values, COMMAND),
            parameter_block=_settings(ctx, values),
        )
    except (MeasureInputError, ValueError, OSError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    raise typer.Exit(code=outcome.exit_code)


def _explicit(ctx: typer.Context, values: dict[str, object]) -> list[str]:
    explicit: list[str] = []
    for name in values:
        source = ctx.get_parameter_source(name)
        if source is not None and getattr(source, "name", "") == "COMMANDLINE":
            explicit.append(name)
    return explicit


def _requested(ctx: typer.Context, values: dict[str, object]) -> dict[str, object]:
    requested: dict[str, object] = {}
    for name, value in values.items():
        source = ctx.get_parameter_source(name)
        if source is not None and getattr(source, "name", "") in ("DEFAULT", "DEFAULT_MAP"):
            continue
        requested[name] = str(value) if isinstance(value, Path) else value
    return requested


def _settings(ctx: typer.Context, values: dict[str, object]) -> str:
    """Requested and effective blocks; defaults stay visible as effective only."""
    requested: dict[str, object] = {}
    effective: dict[str, object] = {}
    for name, value in values.items():
        source = ctx.get_parameter_source(name)
        explicit = source is not None and getattr(source, "name", "") == "COMMANDLINE"
        rendered = str(value) if isinstance(value, Path) else value
        effective[name] = rendered
        if explicit:
            requested[name] = rendered
    return (
        "Requested settings:\n"
        + json.dumps(requested, sort_keys=True, default=str, ensure_ascii=False, indent=2)
        + "\nEffective settings:\n"
        + json.dumps(effective, sort_keys=True, default=str, ensure_ascii=False, indent=2)
    )


__all__ = ["measure_command", "COMMAND", "LOG_STEM"]
