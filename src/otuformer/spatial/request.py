"""Stdlib-only mode/applicability rules for the spatial product selector.

Shared by the CLI constraints, the schema and the core preparation step so an
explicitly supplied option is judged the same way everywhere. An explicitly
supplied option counts even when its value equals the CLI default; an omitted
default for another mode is inactive, not a conflict.
"""

from __future__ import annotations

from typing import Mapping

from ..constants import (
    FEATURE_AGGREGATION_CHOICES,
    FEATURE_NORM_CHOICES,
    FEATURE_ORDER_CHOICES,
    OUTPUT_KIND_CHOICES,
    SPATIAL_EVAL_SAMPLE_SIZE,
    SPATIAL_LAYOUT_CHOICES,
    SPATIAL_MAP_SPACE_CHOICES,
    SPATIAL_MASK_DISPLAY_CHOICES,
    SPATIAL_MASK_GEOMETRY_CHOICES,
)

#: Options that only ever describe an embedding vector or its evaluation.
EMBEDDING_ONLY_OPTIONS = (
    "readout_artifact",
    "tta_scales",
    "token_mode",
    "topk_patches",
    "attention_pooling_type",
    "attention_pooling_epochs",
    "use_projector_output",
    "metrics_sample_size",
    "umap_n_neighbors",
    "umap_min_dist",
    "umap_metric",
    "visualize_class_number",
    "disable_umap",
    "similarity_max_images",
    "similarity_heatmap_order",
    "similarity_heatmap_max_images",
)

#: The shared representation controls: legal for explicit CLS features, spatial
#: extraction and feature-aware export, and rejected in artifact read mode.
FEATURE_CONTROL_OPTIONS = (
    "feature_aggregation",
    "feature_norm",
    "feature_norm_order",
    "feature_l2_normalize",
    "feature_l2_normalize_order",
)

#: Options that only ever describe a spatial product.
SPATIAL_ONLY_OPTIONS = (
    "spatial_input",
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
)

#: Rejected in artifact read mode: a stored product fixes these contracts.
READ_REJECTED_OPTIONS = (
    "checkpoint",
    "onnx_path",
    "model_name",
    "use_student",
    "feature_layers",
    "feature_aggregation",
    "feature_norm",
    "feature_norm_order",
    "feature_l2_normalize",
    "feature_l2_normalize_order",
    "spatial_layout",
    "extract_size",
    "eval_transform",
    "coco_instances",
    "coco_keypoints",
    "coco_panoptic",
    "panoptic_masks_dir",
    "dump_model_structure",
    "spatial_eval_sample_size",
)

MODE_EMBEDDING = "embedding"
MODE_CHECKPOINT = "checkpoint"
MODE_ONNX = "onnx"
MODE_READ = "read"


def spatial_mode(values: Mapping[str, object]) -> str:
    """Resolve the run mode from the request itself, never from a default."""
    output_kind = values.get("output_kind") or "embedding"
    if output_kind == "embedding":
        return MODE_EMBEDDING
    if values.get("spatial_input"):
        return MODE_READ
    if values.get("onnx_path"):
        return MODE_ONNX
    return MODE_CHECKPOINT


def _given(values: Mapping[str, object], name: str) -> bool:
    value = values.get(name)
    if value is None:
        return False
    if isinstance(value, str) and value == "":
        return False
    return True


def _explicit(explicit_options: frozenset[str] | set[str], name: str) -> bool:
    return name in explicit_options


def _option(name: str) -> str:
    return f"--{name.replace('_', '-')}"


_MASK_OPTIONS = (
    "spatial_mask_geometry",
    "spatial_mask_categories",
    "spatial_mask_display",
)


def _validate_feature_pipeline(values: Mapping[str, object], explicit_options: frozenset[str]) -> None:
    """Check one explicit aggregation/normalization-order request."""
    from ..vision.features import resolve_feature_pipeline

    aggregation = values.get("feature_aggregation") or "per-layer"
    if aggregation not in FEATURE_AGGREGATION_CHOICES:
        raise ValueError(
            f"unknown --feature-aggregation {aggregation!r}; expected one of "
            f"{FEATURE_AGGREGATION_CHOICES}"
        )
    for name, option in (
        ("feature_norm_order", "--feature-norm-order"),
        ("feature_l2_normalize_order", "--feature-l2-normalize-order"),
    ):
        value = values.get(name)
        if value is not None and value not in FEATURE_ORDER_CHOICES:
            raise ValueError(
                f"unknown {option} {value!r}; expected one of {FEATURE_ORDER_CHOICES}"
            )
    norm = values.get("feature_norm")
    if norm is not None and norm not in FEATURE_NORM_CHOICES:
        raise ValueError(
            f"unknown --feature-norm {norm!r}; expected one of {FEATURE_NORM_CHOICES}"
        )
    resolve_feature_pipeline(
        aggregation=aggregation,
        norm=str(norm or "backbone"),
        norm_order=(
            values.get("feature_norm_order")
            if _explicit(explicit_options, "feature_norm_order")
            else None
        ),
        l2=bool(values.get("feature_l2_normalize")),
        l2_order=(
            values.get("feature_l2_normalize_order")
            if _explicit(explicit_options, "feature_l2_normalize_order")
            else None
        ),
    )


def _validate_visualization_options(
    values: Mapping[str, object], explicit_options: frozenset[str]
) -> list[str]:
    """Applicability of the spatial visualization switches."""
    from pathlib import Path

    notes: list[str] = []
    geometry = values.get("spatial_mask_geometry") or "segmentation"
    if geometry not in SPATIAL_MASK_GEOMETRY_CHOICES:
        raise ValueError(
            f"unknown --spatial-mask-geometry {geometry!r}; expected one of "
            f"{SPATIAL_MASK_GEOMETRY_CHOICES}"
        )
    display = values.get("spatial_mask_display") or "overlay"
    if display not in SPATIAL_MASK_DISPLAY_CHOICES:
        raise ValueError(
            f"unknown --spatial-mask-display {display!r}; expected one of "
            f"{SPATIAL_MASK_DISPLAY_CHOICES}"
        )
    space = values.get("spatial_map_space") or "source"
    if space not in SPATIAL_MAP_SPACE_CHOICES:
        raise ValueError(
            f"unknown --spatial-map-space {space!r}; expected one of "
            f"{SPATIAL_MAP_SPACE_CHOICES}"
        )
    mask_options = [name for name in _MASK_OPTIONS if _explicit(explicit_options, name)]
    if mask_options and not bool(values.get("spatial_masks")):
        raise ValueError(
            "these options only describe mask display and need --spatial-masks: "
            + ", ".join(_option(name) for name in mask_options)
        )
    maps = (
        bool(values.get("spatial_pca_map")),
        values.get("spatial_query_csv") is not None,
        bool(values.get("spatial_attention_map")),
    )
    if _explicit(explicit_options, "spatial_map_space") and not any(maps):
        raise ValueError(
            "--spatial-map-space describes rendered maps; add --spatial-pca-map, "
            "--spatial-query-csv or --spatial-attention-map"
        )
    if bool(values.get("spatial_masks")):
        if not any(maps):
            raise ValueError(
                "--spatial-masks annotates a rendered map; add --spatial-pca-map, "
                "--spatial-query-csv or --spatial-attention-map"
            )
        if spatial_mode(values) == MODE_READ:
            notes.append(
                "mask support comes from the stored annotations; a product without "
                "annotations reports masks unavailable"
            )
        elif not (values.get("coco_instances") or values.get("coco_panoptic")):
            raise ValueError(
                "--spatial-masks needs an annotation source for image extraction: "
                "--coco-instances or --coco-panoptic"
            )
    query = values.get("spatial_query_csv")
    if query is not None:
        path = Path(str(query))
        if not path.is_file():
            raise ValueError(f"--spatial-query-csv does not exist: {query}")
        import csv

        with path.open("r", encoding="utf-8", newline="") as handle:
            header = next(csv.reader(handle), [])
        header = [cell.strip() for cell in header]
        if any(header.count(name) > 1 for name in ("image", "x", "y")):
            raise ValueError("--spatial-query-csv has duplicate required columns after trimming whitespace")
        if not {"image", "x", "y"} <= set(header):
            raise ValueError(
                "--spatial-query-csv needs image,x,y columns; found "
                f"{', '.join(header) or 'an empty file'}"
            )
    return notes


def validate_extract_mode_options(
    values: Mapping[str, object], *, explicit_options: frozenset[str]
) -> list[str]:
    """Check one extract request against design §3's applicability matrix.

    Returns unresolved notes (conditions that can only be decided against real
    inputs) and raises ``ValueError`` for a deterministic conflict, so a bad
    request is rejected before any output directory is prepared.
    """
    output_kind = values.get("output_kind") or "embedding"
    if output_kind not in OUTPUT_KIND_CHOICES:
        raise ValueError(
            f"unknown --output-kind {output_kind!r}; expected one of "
            f"{OUTPUT_KIND_CHOICES}"
        )
    notes: list[str] = []
    mode = spatial_mode(values)

    if mode == MODE_EMBEDDING:
        if _explicit(explicit_options, "spatial_input"):
            raise ValueError(
                "--spatial-input reads an existing spatial product and requires "
                "--output-kind spatial; add it, or drop --spatial-input for the "
                "default embedding extraction"
            )
        rejected = [
            name for name in SPATIAL_ONLY_OPTIONS if _explicit(explicit_options, name)
        ]
        if rejected:
            raise ValueError(
                "these options are spatial-only and cannot be used with "
                "--output-kind embedding: "
                + ", ".join(_option(name) for name in rejected)
            )
        feature_controls = [
            name for name in FEATURE_CONTROL_OPTIONS if _explicit(explicit_options, name)
        ]
        layer = values.get("feature_layers")
        if _explicit(explicit_options, "feature_layers") or layer is not None:
            feature_controls.append("feature_layers")
        if feature_controls:
            # One family: explicit complete-block CLS features, never a silent
            # modification of the legacy projector/patch or pool paths.
            _validate_feature_pipeline(values, explicit_options)
            if (
                values.get("token_mode") or "cls"
            ) != "cls" or values.get("use_projector_output"):
                raise ValueError(
                    "explicit CLS feature options require --token-mode cls without "
                    "--use-projector-output"
                )
        if values.get("onnx_path") and _explicit(explicit_options, "dump_model_structure"):
            raise ValueError("--dump-model-structure requires a checkpoint, not ONNX")
        return notes

    # Spatial modes: embedding-vector machinery has no meaning here.
    rejected = [
        name for name in EMBEDDING_ONLY_OPTIONS if _explicit(explicit_options, name)
    ]
    if rejected:
        raise ValueError(
            "spatial output reads complete backbone-block grids, so these "
            "embedding-only options cannot be used: "
            + ", ".join(_option(name) for name in rejected)
        )

    layout = values.get("spatial_layout") or "per-image"
    if layout not in SPATIAL_LAYOUT_CHOICES:
        raise ValueError(
            f"unknown --spatial-layout {layout!r}; expected one of "
            f"{SPATIAL_LAYOUT_CHOICES}"
        )
    notes.extend(_validate_visualization_options(values, explicit_options))
    _validate_feature_pipeline(values, explicit_options)

    if mode == MODE_READ:
        rejected = [
            name for name in READ_REJECTED_OPTIONS if _explicit(explicit_options, name)
        ]
        if rejected:
            raise ValueError(
                "artifact read mode inherits the stored representation, so these "
                "options cannot be supplied: "
                + ", ".join(_option(name) for name in rejected)
                + "; the stored product fixes the model, layers, normalization, "
                "size, layout and transform"
            )
        if _explicit(explicit_options, "spatial_eval_sample_size"):
            raise ValueError(
                "--spatial-eval-sample-size cannot be used in read mode; select a "
                "subset with --input-data instead, which cannot expand the stored "
                "evaluation plan"
            )
        notes.append(
            "read mode inherits the stored evaluation seed; an explicitly "
            "matching --seed is checked against the saved plan"
        )
        return notes

    has_checkpoint = _given(values, "checkpoint")
    has_onnx = _given(values, "onnx_path")
    if has_checkpoint and has_onnx:
        raise ValueError(
            "spatial image extraction runs one backend: pass either --checkpoint "
            "or --onnx-path, not both"
        )
    if not has_checkpoint and not has_onnx:
        raise ValueError(
            "--output-kind spatial needs a feature source: --checkpoint for "
            "checkpoint extraction, --onnx-path for a spatial graph, or "
            "--spatial-input to read an existing product"
        )
    if not _given(values, "input_images_dir"):
        raise ValueError(
            "--input-images-dir is required for embedding and spatial image "
            "extraction; only spatial artifact read mode can omit it"
        )
    if _explicit(explicit_options, "spatial_eval_sample_size") and not _given(
        values, "spatial_eval"
    ):
        raise ValueError(
            "--spatial-eval-sample-size only applies with --spatial-eval"
        )
    if bool(values.get("spatial_eval")):
        # The evaluation subset decides which base grids are kept; validating the
        # limit now keeps a rejected request from clearing an existing output.
        limit = values.get("spatial_eval_sample_size")
        if limit is None:
            limit = SPATIAL_EVAL_SAMPLE_SIZE
        try:
            resolved_limit = int(limit)
        except (TypeError, ValueError):
            raise ValueError(
                f"--spatial-eval-sample-size must be a positive integer, got {limit!r}"
            ) from None
        # The frozen protocol caps the evaluated sample at the stored-plan bound;
        # accepting a larger value here would only defer the same rejection to the
        # reader, after payloads were written.
        if resolved_limit <= 0 or resolved_limit > SPATIAL_EVAL_SAMPLE_SIZE:
            raise ValueError(
                "--spatial-eval-sample-size must be an integer in "
                f"1..{SPATIAL_EVAL_SAMPLE_SIZE} (the frozen evaluation budget), "
                f"got {resolved_limit}"
            )
    if mode == MODE_ONNX:
        for name, why in (
            (
                "dump_model_structure",
                "lists checkpoint modules; a spatial graph already declares its "
                "exported layers",
            ),
            (
                "model_name",
                "cannot relabel a graph; the exported contract fixes the model",
            ),
            (
                "use_student",
                "cannot choose weights in a graph; the exported contract fixes the "
                "weight source",
            ),
        ):
            if _explicit(explicit_options, name):
                raise ValueError(f"{_option(name)} {why}")
    if mode == MODE_CHECKPOINT and _explicit(explicit_options, "use_student"):
        notes.append("--feature-branch student selects the student weights of the checkpoint")
    if mode == MODE_ONNX:
        notes.append(
            "a spatial ONNX graph fixes its layers, normalization and size; an "
            "explicit exact match is verified, a conflict fails"
        )
    return notes


EXPORT_SPATIAL_OPTIONS = ("use_student",)


def validate_export_mode_options(
    values: Mapping[str, object], *, explicit_options: frozenset[str]
) -> list[str]:
    """Apply design §3's export matrix before any output is prepared.

    ``output_kind="embedding"`` keeps its historical graph, so a spatial-only
    option is rejected as soon as it was supplied — including a value that equals
    the spatial default, which would otherwise look like it took effect.
    """
    output_kind = values.get("output_kind") or "embedding"
    if output_kind not in OUTPUT_KIND_CHOICES:
        raise ValueError(
            f"unknown --output-kind {output_kind!r}; expected one of "
            f"{OUTPUT_KIND_CHOICES}"
        )
    notes: list[str] = []
    if output_kind == "spatial":
        norm = values.get("feature_norm")
        if norm is not None and norm not in FEATURE_NORM_CHOICES:
            raise ValueError(
                f"unknown --feature-norm {norm!r}; expected one of "
                f"{FEATURE_NORM_CHOICES}"
            )
        notes.append(
            "a spatial graph fixes the model, layers, normalization and size; the "
            "export validates every declared output against CPU PyTorch"
        )
        return notes
    supplied = [
        name for name in EXPORT_SPATIAL_OPTIONS if name in explicit_options
    ]
    if supplied:
        raise ValueError(
            "--output-kind embedding cannot accept these spatial-only options: "
            + ", ".join(_option(name) for name in supplied)
            + "; add --output-kind spatial or drop them"
        )
    # The aggregation/normalization family selects the CLS feature graph here;
    # with none of it supplied the legacy encoder/projector export is unchanged.
    if any(name in explicit_options for name in (*FEATURE_CONTROL_OPTIONS, "feature_layers")):
        _validate_feature_pipeline(values, explicit_options)
    return notes
