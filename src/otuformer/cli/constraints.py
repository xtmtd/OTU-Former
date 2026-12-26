"""Shared, framework-free CLI restrictions used by the CLI and the schema export.

Everything here is import-light (no torch, no training import, no CLI framework),
so the read-only schema path can annotate supplemental restrictions without
loading heavy modules or running option callbacks.

Two audiences:

* the CLI keeps its own wrappers, which convert the ``ValueError`` raised here
  into the same ``typer.BadParameter`` boundary and message as before;
* the workflow Skill uses :func:`parameter_constraints` and
  :func:`validate_constraints` to show and check every accepted value without
  keeping a second copy of them.

Values are keyed by the real internal parameter names. Core/checkpoint-dependent
rules are reported as unresolved conditions instead of guessed enums.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Mapping

from otuformer.constants import (
    ATTENTION_POOLING_TYPES,
    CAM_ARCH_CHOICES,
    CAM_DEVICE_CHOICES,
    CAM_FIG_FORMAT_CHOICES,
    CAM_METHOD_CHOICES,
    CAM_SAVE_NPY_CHOICES,
    DINO_CENTERING_MODES,
    DINO_PROTOTYPES_MIN,
    DOWNSTREAM_DEVICE_CHOICES,
    DOWNSTREAM_FEATURE_BRANCHES,
    DOWNSTREAM_SCORE_METHODS,
    EVAL_TRANSFORM_CHOICES,
    FINETUNE_AUGMENTATIONS,
    IBOT_PROTOTYPES_MIN,
    LONG_TAIL_MODES,
    LOSS_CHOICES,
    MASKING_STRATEGIES,
    MASK_RATIO_BOUNDS,
    MAX_SUBCENTERS,
    MIN_SUBCENTERS,
    ORIENTATION_POLICIES,
    PATCH_LOSS_MODES,
    PATCH_TARGET_PRESETS,
    PRETRAIN_AUGMENTATIONS,
    PSEUDO_MIN_GAP_BOUNDS,
    PSEUDO_SIMILARITY_BOUNDS,
    REGISTER_TOKEN_CHOICES,
    RELATIONAL_CENTER_SOURCE_CHOICES,
    RELATIONAL_PAIRING_CHOICES,
    RELATIONAL_TEACHER_VIEW_CHOICES,
    SSL_METHODS,
    TOKEN_MODES,
)

_LEGACY_EMBEDDINGS_NOTE = (
    "diversity --embeddings and --tree may be combined; --embeddings takes "
    "precedence for NJ tree construction and --tree stays legacy input"
)

_CONSTRAINTS: dict[str, dict[str, dict[str, Any]]] = {
    "pretrain": {
        "train_data": {"path_role": "label_csv"},
        "input_images_dir": {"path_role": "images_dir"},
        "out_dir": {"path_role": "output_dir"},
        "resume": {
            "path_role": "resume_checkpoint",
            "unresolved": [
                "resume checkpoint compatibility and inheritance are verified by "
                "the CLI preflight when the run starts, not before approval",
            ],
        },
        "augmentation": {"choices": list(PRETRAIN_AUGMENTATIONS)},
        "orientation_policy": {"choices": list(ORIENTATION_POLICIES)},
        "relational_teacher_views": {"choices": list(RELATIONAL_TEACHER_VIEW_CHOICES)},
        "relational_center_source": {
            "choices": list(RELATIONAL_CENTER_SOURCE_CHOICES)
        },
        "relational_pairing": {"choices": list(RELATIONAL_PAIRING_CHOICES)},
        "relational_queue_size": {
            "numeric": "int",
            "bounds": {"min": 0},
            "applies_to": ["relational"],
            "unresolved": [
                "an omitted --relational-queue-size is inherited from a resume "
                "checkpoint that records a positive capacity, and stays disabled "
                "when it records none; the saved queue state is only read at "
                "execution",
            ],
        },
        "teacher_temp_warmup_ratio": {
            "numeric": "float",
            "bounds": {"min": 0.0, "max": 1.0},
        },
        "patch_loss": {"choices": list(PATCH_LOSS_MODES)},
        "masking_strategy": {"choices": list(MASKING_STRATEGIES)},
        "patch_target_preset": {
            "choices": list(PATCH_TARGET_PRESETS),
            "applies_to": ["masked-feature", "ibot"],
            "unresolved": [
                "an omitted --patch-target-preset resolves to last4 for "
                "masked-feature and last for ibot on a new run, and is inherited "
                "from the resume checkpoint when its recipe records one",
            ],
        },
        "ssl_method": {
            "choices": list(SSL_METHODS),
            "unresolved": [
                "an omitted --ssl-method is inherited from a recognized resume "
                "checkpoint; the saved method is not known before execution",
            ],
        },
        "out_dim": {
            "numeric": "int",
            "bounds": {"min": 1},
            "unresolved": [
                "an omitted --out-dim is inherited only on a DINO resume; "
                "relational resume keeps the requested/default width",
            ],
        },
        "dino_prototypes": {
            "numeric": "int",
            "bounds": {"min": DINO_PROTOTYPES_MIN},
            "applies_to": ["dino"],
            "unresolved": [
                "an omitted --dino-prototypes is inherited if the saved method "
                "matches; a static card cannot confirm the checkpoint's method",
            ],
        },
        "dino_centering": {
            "choices": list(DINO_CENTERING_MODES),
            "applies_to": ["dino"],
            "unresolved": [
                "an omitted --dino-centering is inherited if the saved method "
                "matches; a static card cannot confirm the checkpoint's method",
            ],
        },
        "koleo_weight": {
            "numeric": "float",
            "bounds": {"min": 0.0},
            # Shared pretrain regularizer: applies to both methods, but is not
            # a fine-tune option.
            "applies_to": ["relational", "dino"],
            "unresolved": [
                "an omitted --koleo-weight is inherited from a resume "
                "checkpoint; relational checkpoints without the four-key "
                "bundle stay disabled, which a static card cannot confirm",
            ],
        },
        "teacher_temp_warmup_ratio": {
            "numeric": "float",
            "bounds": {"min": 0.0, "max": 1.0},
            "unresolved": [
                "an omitted --teacher-temp-warmup-ratio is inherited from a "
                "resume checkpoint that records it; a payload without it is "
                "assumed to be the historical 0.7",
            ],
        },
        "no_norm_bias_weight_decay": {
            "unresolved": [
                "an omitted --no-norm-bias-weight-decay inherits the recorded "
                "policy from a resume checkpoint; a payload without it is "
                "assumed to be the historical single-group decaying policy",
            ],
        },
        "register_tokens": {"choices": list(REGISTER_TOKEN_CHOICES)},
        "mask_ratio": {
            "keyword_values": ["auto"],
            "numeric": "float",
            "bounds": {
                "min": MASK_RATIO_BOUNDS[0],
                "max": MASK_RATIO_BOUNDS[1],
                "exclusive": True,
            },
        },
        "ibot_prototypes": {"numeric": "int", "bounds": {"min": IBOT_PROTOTYPES_MIN}},
        "global_crop_size": {
            "keyword_values": ["auto"],
            "numeric": "int",
            "bounds": {"min": 1},
        },
        "local_crop_size": {"numeric": "int", "bounds": {"min": 1}},
        "extract_size": {"keyword_values": ["auto"], "numeric": "int", "bounds": {"min": 1}},
        "device": {
            "unresolved": [
                "accepted device spellings beyond auto/cpu/cuda/mps are decided "
                "by the core device resolver",
            ]
        },
    },
    "finetune": {
        "checkpoint": {
            "path_role": "checkpoint",
            "unresolved": ["checkpoint layout and architecture are verified at execution"],
        },
        "train_data": {"path_role": "label_csv"},
        "input_images_dir": {"path_role": "images_dir"},
        "out_dir": {"path_role": "output_dir"},
        "resume": {
            "path_role": "resume_checkpoint",
            "unresolved": [
                "resume checkpoint compatibility, loss and inheritance are "
                "verified by the CLI preflight when the run starts",
            ],
        },
        "pseudo_label_from": {
            "path_role": "pseudo_source",
            "unresolved": [
                "pseudo-label source eligibility and SSL provenance are verified "
                "against the checkpoint at execution",
            ],
        },
        "augmentation": {"choices": list(FINETUNE_AUGMENTATIONS)},
        "orientation_policy": {"choices": list(ORIENTATION_POLICIES)},
        "loss": {"choices": list(LOSS_CHOICES)},
        "long_tail": {"choices": list(LONG_TAIL_MODES)},
        "subcenters": {
            "numeric": "int",
            "bounds": {"min": MIN_SUBCENTERS, "max": MAX_SUBCENTERS},
            "applies_to": ["subcenter-arcface", "subcenter-arcface-compact"],
        },
        # Bounds mirror the core validator in otuformer.training.loss.
        "compact_weight": {
            "numeric": "float",
            "bounds": {"min": 0.0},
            "applies_to": ["subcenter-arcface-compact"],
        },
        # Mirrors otuformer.training.trainer._validate_temperature: finite > 0.
        "supcon_temperature": {
            "numeric": "float",
            "bounds": {"min": 0.0, "exclusive": True},
            "applies_to": ["supcon"],
        },
        "pseudo_similarity_floor": {
            "numeric": "float",
            "bounds": {
                "min": PSEUDO_SIMILARITY_BOUNDS[0],
                "max": PSEUDO_SIMILARITY_BOUNDS[1],
            },
        },
        "pseudo_min_gap": {
            "numeric": "float",
            "bounds": {"min": PSEUDO_MIN_GAP_BOUNDS[0], "max": PSEUDO_MIN_GAP_BOUNDS[1]},
        },
        "pseudo_neighbors": {"numeric": "int", "bounds": {"min": 1}},
        "pseudo_cap_multiplier": {"numeric": "int", "bounds": {"min": 1}},
        "pseudo_absolute_cap": {"numeric": "int", "bounds": {"min": 1}},
        "extract_size": {"keyword_values": ["auto"], "numeric": "int", "bounds": {"min": 1}},
        "device": {
            "unresolved": [
                "accepted device spellings beyond auto/cpu/cuda/mps are decided "
                "by the core device resolver",
            ]
        },
    },
    "extract": {
        "checkpoint": {
            "path_role": "checkpoint",
            "unresolved": [
                "checkpoint layout and architecture are verified at execution",
            ],
        },
        "onnx_path": {
            "path_role": "onnx_model",
            "unresolved": [
                "ONNX input size and graph layout are verified at execution",
                "ONNX takes precedence over --checkpoint when both are supplied",
            ],
        },
        "input_images_dir": {"path_role": "images_dir"},
        "out_dir": {"path_role": "output_dir"},
        "label_csv": {
            "path_role": "label_csv",
            "unresolved": [
                "the shared reader decides selection, strict CSV semantics and identity",
            ],
        },
        "coco_instances": {"path_role": "annotation_source"},
        "coco_keypoints": {"path_role": "annotation_source"},
        "coco_panoptic": {"path_role": "annotation_source"},
        "panoptic_masks_dir": {
            "path_role": "annotation_source",
            "unresolved": ["the panoptic JSON and mask root must be supplied together"],
        },
        "eval_transform": {"choices": list(EVAL_TRANSFORM_CHOICES)},
        "token_mode": {"choices": list(TOKEN_MODES)},
        "attention_pooling_type": {"choices": list(ATTENTION_POOLING_TYPES)},
        # Mirrors the core guards in otuformer.embedding.extractor, which run
        # after the CLI has already cleared an overwritten --out-dir.
        "topk_patches": {"numeric": "int", "bounds": {"min": 1}},
        "attention_pooling_epochs": {"numeric": "int", "bounds": {"min": 1}},
        "extract_size": {"keyword_values": ["auto"], "numeric": "int", "bounds": {"min": 1}},
        "device": {
            "unresolved": [
                "accepted device spellings beyond auto/cpu/cuda/mps are decided "
                "by the core device resolver",
            ]
        },
    },
    "cluster": {
        "embeddings": {"path_role": "embeddings"},
        "out_dir": {"path_role": "output_dir"},
        "label_csv": {"path_role": "label_csv"},
        "pca_whitening": {"boolean_literal": True},
        "local_scaling": {"boolean_literal": True},
        "save_bootstrap_trees": {"boolean_literal": True},
        "save_distances": {"boolean_literal": True},
        "distance": {
            "unresolved": [
                "supported distance metrics are decided by the core delineation "
                "code, not by the parser",
            ]
        },
        "custom_cutoffs": {
            "unresolved": ["cutoff values are parsed and checked by the core"],
        },
    },
    "annotate": {
        "raw_assignments": {"path_role": "assignments"},
        "corrections": {
            "path_role": "corrections",
            "unresolved": [
                "correction fields and ID mapping are verified against the "
                "selected partition at execution",
            ],
        },
        "embeddings": {"path_role": "embeddings"},
        "out_dir": {"path_role": "output_dir"},
    },
    "diversity": {
        "assignments": {"path_role": "assignments"},
        "otu_table_csv": {"path_role": "otu_table"},
        "out_dir": {"path_role": "output_dir"},
        "embeddings": {"path_role": "embeddings"},
        "tree": {"path_role": "tree"},
        "nj_bootstrap_mode": {
            "unresolved": [
                "documented as 'subsample' or 'bootstrap'; the parser and shared "
                "validators do not enforce this value, the core does",
            ]
        },
        "min_abundance": {
            "unresolved": ["comma-separated thresholds are parsed by the core"],
        },
    },
    "cam": {
        "checkpoint": {
            "path_role": "checkpoint",
            "unresolved": ["checkpoint layout and architecture are verified at execution"],
        },
        "images_dir": {"path_role": "images_dir"},
        "label_csv": {"path_role": "label_csv"},
        "out_dir": {"path_role": "output_dir"},
        "cam_method": {"choices": list(CAM_METHOD_CHOICES)},
        "arch": {"choices": list(CAM_ARCH_CHOICES)},
        "fig_format": {"choices": list(CAM_FIG_FORMAT_CHOICES)},
        "save_npy": {"choices": list(CAM_SAVE_NPY_CHOICES)},
        "eval_transform": {"choices": list(EVAL_TRANSFORM_CHOICES)},
        "device": {"choices": list(CAM_DEVICE_CHOICES)},
    },
    "export": {
        "checkpoint": {
            "path_role": "checkpoint",
            "unresolved": ["checkpoint layout and architecture are verified at execution"],
        },
        "out_dir": {"path_role": "output_dir"},
        "imgsz": {"keyword_values": ["auto"], "numeric": "int", "bounds": {"min": 1}},
    },
    "doctor": {},
    "update": {
        "yes": {
            "unresolved": [
                "network access is required; --yes does not install without "
                "separate environment-change approval",
            ]
        }
    },
}

# Commands whose output is a directory that must exist or be created.
_OUTPUT_DIR_COMMANDS = (
    "pretrain",
    "finetune",
    "extract",
    "cluster",
    "annotate",
    "diversity",
    "cam",
    "export",
)

TRAINING_COMMANDS = ("pretrain", "finetune")

# Downstream leaves (design 2026-11-24 §3.1). Each maps its own participating
# selections to shared path roles; help-only parents stay unregistered so an
# unknown path keeps failing loudly.
_DOWNSTREAM_LEAVES: dict[str, dict[str, dict[str, Any]]] = {
    "downstream classify train": {
        "train_data": {"path_role": "label_csv"},
        "resume": {"path_role": "resume_checkpoint"},
        "monitor": {"choices": ["accuracy", "balanced-accuracy"]},
        "augmentation": {"choices": ["none", "conservative", "global-barcode"]},
        "val_data": {"path_role": "label_csv"},
        "input_images_dir": {"path_role": "images_dir"},
        "checkpoint": {"path_role": "checkpoint"},
        "embeddings": {"path_role": "feature_table"},
        "out_dir": {"path_role": "output_dir"},
        "feature_branch": {"choices": list(DOWNSTREAM_FEATURE_BRANCHES)},
        "eval_transform": {"choices": list(EVAL_TRANSFORM_CHOICES)},
        "long_tail": {"choices": list(LONG_TAIL_MODES)},
    },
    "downstream classify predict": {
        "input_data": {"path_role": "label_csv"},
        "gallery_data": {"path_role": "label_csv"},
        "input_images_dir": {"path_role": "images_dir"},
        "head": {"path_role": "head_checkpoint"},
        "calibration": {"path_role": "calibration"},
        "checkpoint": {"path_role": "checkpoint"},
        "embeddings": {"path_role": "feature_table"},
        "out_dir": {"path_role": "output_dir"},
        "feature_branch": {"choices": list(DOWNSTREAM_FEATURE_BRANCHES)},
        "eval_transform": {"choices": list(EVAL_TRANSFORM_CHOICES)},
    },
    "downstream classify retrieve": {
        "gallery_data": {"path_role": "label_csv"},
        "query_data": {"path_role": "label_csv"},
        "input_images_dir": {"path_role": "images_dir"},
        "checkpoint": {"path_role": "checkpoint"},
        "embeddings": {"path_role": "feature_table"},
        "out_dir": {"path_role": "output_dir"},
        "feature_branch": {"choices": list(DOWNSTREAM_FEATURE_BRANCHES)},
        "eval_transform": {"choices": list(EVAL_TRANSFORM_CHOICES)},
    },
    "downstream classify knn": {
        "gallery_data": {"path_role": "label_csv"},
        "query_data": {"path_role": "label_csv"},
        "input_images_dir": {"path_role": "images_dir"},
        "checkpoint": {"path_role": "checkpoint"},
        "embeddings": {"path_role": "feature_table"},
        "out_dir": {"path_role": "output_dir"},
        "feature_branch": {"choices": list(DOWNSTREAM_FEATURE_BRANCHES)},
        "eval_transform": {"choices": list(EVAL_TRANSFORM_CHOICES)},
    },
    "downstream classify calibrate": {
        "known_data": {"path_role": "label_csv"},
        "unknown_data": {"path_role": "label_csv"},
        "gallery_data": {"path_role": "label_csv"},
        "input_images_dir": {"path_role": "images_dir"},
        "head": {"path_role": "head_checkpoint"},
        "checkpoint": {"path_role": "checkpoint"},
        "embeddings": {"path_role": "feature_table"},
        "out_dir": {"path_role": "output_dir"},
        "score_method": {"choices": list(DOWNSTREAM_SCORE_METHODS)},
        "feature_branch": {"choices": list(DOWNSTREAM_FEATURE_BRANCHES)},
        "eval_transform": {"choices": list(EVAL_TRANSFORM_CHOICES)},
    },
    "downstream classify evaluate": {
        "predictions": {"path_role": "prediction_artifact"},
        "truth_data": {"path_role": "label_csv"},
        "query_data": {"path_role": "label_csv"},
        "gallery_data": {"path_role": "label_csv"},
        "out_dir": {"path_role": "output_dir"},
    },
}
for leaf, parameters in _DOWNSTREAM_LEAVES.items():
    if leaf != "downstream classify evaluate":
        parameters["device"] = {"choices": list(DOWNSTREAM_DEVICE_CHOICES)}
#: The measurement leaf is not a classify operation: no model, feature mode or
#: split applies, so it keeps its own restriction table and validator.
MEASURE_COMMAND = "downstream measure"
_CONSTRAINTS[MEASURE_COMMAND] = {
    "input_images_dir": {"path_role": "images_dir"},
    "coco_instances": {"path_role": "annotation_source"},
    "mask_dir": {"path_role": "images_dir"},
    "mask_kind": {"choices": ["binary", "labels", "alpha"]},
    "section_filter": {"choices": ["none", "continuity"]},
    "section_cross_axis_policy": {"choices": ["none", "diagnose", "either", "both"]},
    "filter_low_valley_ratio": {"gt": 0, "lt": 1},
    "filter_high_valley_ratio": {"gt": 0, "lt": 1},
    "axes_file": {"path_role": "corrections"},
    "calibration_file": {"path_role": "corrections"},
    "out_dir": {"path_role": "output_dir"},
}

_CONSTRAINTS.update(_DOWNSTREAM_LEAVES)

_SEGMENT_LEAVES = {
    "downstream segment discover": "discover",
    "downstream segment semantic train": "train",
    "downstream segment semantic predict": "predict",
    "downstream segment semantic evaluate": "evaluate",
}
for leaf in _SEGMENT_LEAVES:
    _CONSTRAINTS[leaf] = {
        "out_dir": {"path_role": "output_dir"},
        "coco_instances": {"path_role": "annotation_source"},
        "predictions": {"path_role": "prediction_artifact"},
        "input_images_dir": {"path_role": "images_dir"},
        "checkpoint": {"path_role": "checkpoint"},
        "head": {"path_role": "head_checkpoint"},
        "resume": {"path_role": "resume_checkpoint"},
        **{name: {"path_role": "label_csv"} for name in ("train_data", "val_data", "truth_data", "input_data")},
    }

_DETECT_LEAVES = {
    "downstream detect train": {
        "train_data": {"path_role": "label_csv"},
        "val_data": {"path_role": "label_csv"},
        "coco_instances": {"path_role": "annotation_source"},
        "input_images_dir": {"path_role": "images_dir"},
        "checkpoint": {"path_role": "checkpoint"},
        "spatial_input": {"path_role": "feature_table"},
        "resume": {"path_role": "resume_checkpoint"},
        "learn_query_content": {"boolean_literal": True},
        "out_dir": {"path_role": "output_dir"},
    },
    "downstream detect predict": {
        "head": {"path_role": "head_checkpoint"},
        "input_data": {"path_role": "label_csv"},
        "input_images_dir": {"path_role": "images_dir"},
        "checkpoint": {"path_role": "checkpoint"},
        "spatial_input": {"path_role": "feature_table"},
        "out_dir": {"path_role": "output_dir"},
    },
    "downstream detect evaluate": {
        "predictions": {"path_role": "prediction_artifact"},
        "truth_data": {"path_role": "label_csv"},
        "coco_instances": {"path_role": "annotation_source"},
        "out_dir": {"path_role": "output_dir"},
    },
}
_CONSTRAINTS.update(_DETECT_LEAVES)

#: Leaves whose output is a directory that must exist or be created.
_OUTPUT_DIR_COMMANDS = (
    *_OUTPUT_DIR_COMMANDS,
    *_DOWNSTREAM_LEAVES,
    *_SEGMENT_LEAVES,
    *_DETECT_LEAVES,
    MEASURE_COMMAND,
)

#: Downstream leaf -> the operation name its log and payload use.
_DOWNSTREAM_OPERATION = {
    leaf: leaf.rsplit(" ", 1)[1] for leaf in _DOWNSTREAM_LEAVES
}


def command_names() -> tuple[str, ...]:
    """Commands that carry shared restrictions."""
    return tuple(_CONSTRAINTS)


def parameter_constraints(command: str) -> dict[str, dict[str, Any]]:
    """Supplemental restrictions for one command, keyed by internal parameter name."""
    if command not in _CONSTRAINTS:
        raise ValueError(f"unknown command: {command!r}")
    return {name: dict(rule) for name, rule in _CONSTRAINTS[command].items()}


# ------------------------------------------------------------------ validators


def validate_size_option(value: object, *, stage: str) -> int | None:
    """``auto`` or a positive integer; ``None`` means auto."""
    if value is None or value == "auto":
        return None
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        parsed = 0
    if parsed <= 0:
        raise ValueError(f"{stage} must be 'auto' or a positive integer, got '{value}'")
    return parsed


def validate_mask_ratio(value: object) -> float | str:
    """``auto`` or a float in ``(0, 1)``."""
    if value is None or value == "auto":
        return "auto"
    try:
        ratio = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(
            f"--mask-ratio must be 'auto' or a float in (0, 1), got '{value}'"
        ) from None
    if not 0.0 < ratio < 1.0:
        raise ValueError(
            f"--mask-ratio must be 'auto' or a float in (0, 1), got '{value}'"
        )
    return ratio


def validate_patch_options(
    patch_loss: str,
    masking_strategy: str,
    ibot_prototypes: int,
    patch_target_preset: str | None = None,
) -> None:
    """Reject unknown patch-option values before any output directory is touched."""
    if patch_loss not in PATCH_LOSS_MODES:
        raise ValueError(
            f"--patch-loss must be one of {', '.join(PATCH_LOSS_MODES)}, "
            f"got '{patch_loss}'"
        )
    if masking_strategy not in MASKING_STRATEGIES:
        raise ValueError(
            f"--masking-strategy must be one of {', '.join(MASKING_STRATEGIES)}, "
            f"got '{masking_strategy}'"
        )
    if ibot_prototypes < IBOT_PROTOTYPES_MIN:
        raise ValueError(
            f"--ibot-prototypes must be an integer >= {IBOT_PROTOTYPES_MIN}, "
            f"got '{ibot_prototypes}'"
        )
    if (
        patch_target_preset is not None
        and patch_target_preset not in PATCH_TARGET_PRESETS
    ):
        raise ValueError(
            "--patch-target-preset must be one of "
            f"{', '.join(PATCH_TARGET_PRESETS)}, got '{patch_target_preset}'"
        )


def validate_pretrain_patch_applicability(
    values: Mapping[str, object], *, explicit_options: frozenset[str]
) -> None:
    """Reject pretrain patch options that do not apply to the chosen mode.

    Mirrors the applicability half of ``_resolve_new_patch_config`` in
    ``otuformer.training.trainer`` for a fresh run: the module is import-heavy,
    so the pure rules are restated here for the read-only schema path. Resumed
    runs defer to the checkpoint's saved mode and are handled by the caller.
    """
    mode = str(values.get("patch_loss") or "consistency")
    ratio = values.get("mask_ratio")
    ratio_explicit = "mask_ratio" in explicit_options or ratio not in (None, "auto")
    strategy_explicit = "masking_strategy" in explicit_options
    prototypes_explicit = "ibot_prototypes" in explicit_options
    preset = values.get("patch_target_preset")
    preset_explicit = "patch_target_preset" in explicit_options or preset not in (
        None,
        "",
    )
    if preset_explicit:
        if preset not in PATCH_TARGET_PRESETS:
            raise ValueError(
                "--patch-target-preset must be one of "
                f"{', '.join(PATCH_TARGET_PRESETS)}, got '{preset}'"
            )
        if mode in ("none", "consistency"):
            raise ValueError(
                "--patch-target-preset is not applicable to "
                f"patch_loss='{mode}'; omit it or choose masked-feature/ibot."
            )
    if mode == "none":
        for option, supplied in (
            ("--mask-ratio", ratio_explicit),
            ("--masking-strategy", strategy_explicit),
            ("--ibot-prototypes", prototypes_explicit),
        ):
            if supplied:
                raise ValueError(
                    f"{option} is not applicable to patch_loss='none'; omit it or "
                    "choose a masking patch loss."
                )
        if "lambda_mask" in explicit_options and float(
            values.get("lambda_mask", 1.0)
        ) != 1.0:
            raise ValueError(
                "--lambda-mask is not applicable to patch_loss='none'; omit it or "
                "reset it to 1.0."
            )
    elif mode == "consistency":
        if strategy_explicit:
            raise ValueError(
                "--masking-strategy is not applicable to patch_loss='consistency'; "
                "consistency selects visible positions and never masks input."
            )
        if prototypes_explicit:
            raise ValueError(
                "--ibot-prototypes is not applicable to patch_loss='consistency'; "
                "omit it or choose ibot."
            )
    elif mode == "masked-feature" and prototypes_explicit:
        raise ValueError(
            "--ibot-prototypes is not applicable to patch_loss='masked-feature'; "
            "omit it or choose ibot."
        )


def validate_pretrain_ssl_applicability(
    values: Mapping[str, object], *, explicit_options: frozenset[str]
) -> list[str]:
    """Reject SSL options that cannot apply to the requested method.

    Mirrors ``resolve_pretrain_ssl_config`` for the static schema path: an
    omitted method on a resume is unresolved because only the checkpoint knows
    it, so method-dependent acceptance is deferred instead of assuming the
    new-run relational default.
    """
    method = str(values.get("ssl_method") or "relational")
    method_explicit = "ssl_method" in explicit_options
    if values.get("resume") and not method_explicit:
        return [
            "DINO-only SSL options apply only if the resumed checkpoint uses "
            "--ssl-method dino; the saved method is not known before execution"
        ]
    # KoLeo is shared; only these two remain DINO-exclusive.
    dino_only = ("dino_prototypes", "dino_centering")
    if method == "relational":
        for name in dino_only:
            if name in explicit_options:
                raise ValueError(
                    f"--{name.replace('_', '-')} is not applicable to "
                    "--ssl-method relational; omit it or use --ssl-method dino."
                )
        return []
    relational_only = (
        "relational_teacher_views",
        "relational_center_source",
        "relational_pairing",
        # Any explicit queue value, including an explicit zero, is a relational
        # request: DINO has no queue state at all, so "inactive" is omission.
        "relational_queue_size",
    )
    for name in relational_only:
        if name in explicit_options:
            raise ValueError(
                f"--{name.replace('_', '-')} is not applicable to "
                "--ssl-method dino; omit it or use --ssl-method relational."
            )
    return []


def validate_augmentation_profile(value: str | None, *, stage: str) -> None:
    """Reject an unknown augmentation profile before any training starts."""
    if value is None:
        return
    allowed = PRETRAIN_AUGMENTATIONS if stage == "pretrain" else FINETUNE_AUGMENTATIONS
    if value not in allowed:
        raise ValueError(
            f"Unknown {stage} augmentation profile '{value}'. "
            f"Choose one of: {', '.join(allowed)}."
        )


def validate_orientation_policy(value: str | None) -> None:
    """Reject an unknown orientation policy before any training starts."""
    if value is None:
        return
    if value not in ORIENTATION_POLICIES:
        raise ValueError(
            f"Unknown orientation policy '{value}'. "
            f"Choose one of: {', '.join(ORIENTATION_POLICIES)}."
        )


def validate_eval_transform(eval_transform: str) -> None:
    """Reject eval-transform values outside the canonical set."""
    if eval_transform not in EVAL_TRANSFORM_CHOICES:
        raise ValueError(
            "--eval-transform must be one of: "
            f"{', '.join(EVAL_TRANSFORM_CHOICES)}; got {eval_transform!r}"
        )


def validate_downstream(
    operation: str,
    values: Mapping[str, object],
    *,
    explicit_options: frozenset[str] = frozenset(),
) -> None:
    """Check a downstream leaf's option combination (design §3.1).

    Only deterministic, input-independent rejections live here: one feature mode,
    paired image root, mutually exclusive ranking depths and so on. Data-dependent
    checks belong to the task modules that can see real rows.
    """
    operations = tuple(_DOWNSTREAM_OPERATION.values())
    if operation not in operations:
        raise ValueError(
            f"unknown downstream operation {operation!r}; expected one of "
            f"{', '.join(operations)}"
        )

    if operation in ("predict", "retrieve", "knn") and values.get("resume") and values.get("overwrite"):
        raise ValueError("--resume and --overwrite cannot be used together")
    if operation == "evaluate":
        return  # saved evidence only: no feature mode, no runtime options

    def given(name: str) -> bool:
        value = values.get(name)
        return value is not None and value != "" and value is not False

    checkpoint = given("checkpoint")
    embeddings = given("embeddings")
    if values.get("deterministic") is True and operation in (
        "predict", "retrieve", "knn", "calibrate"
    ) and not checkpoint:
        raise ValueError(
            "--deterministic requires --checkpoint online image encoding; CSV "
            "feature/table mode has no model execution to make deterministic"
        )
    if checkpoint and embeddings:
        raise ValueError(
            "--checkpoint and --embeddings are mutually exclusive: one feature "
            "mode is active per run"
        )
    if not checkpoint and not embeddings:
        raise ValueError(
            "a feature source is required: pass --checkpoint with "
            "--input-images-dir, or --embeddings with --feature-id"
        )
    if checkpoint:
        if not given("input_images_dir"):
            raise ValueError(
                "--checkpoint requires --input-images-dir; checkpoint feature mode "
                "reads images"
            )
        if given("feature_id"):
            raise ValueError(
                "--feature-id describes a CSV feature table; it does not apply to "
                "checkpoint features"
            )
    else:
        if given("input_images_dir"):
            raise ValueError(
                "--input-images-dir does not apply to CSV feature mode; that mode "
                "never opens images"
            )
        if not given("feature_id"):
            raise ValueError(
                "--embeddings requires --feature-id so every role in the run shares "
                "one declared feature identity"
            )

    if checkpoint:
        validate_eval_transform(str(values.get("eval_transform", "center-crop")))
        if str(values.get("device", "auto")).lower() not in DOWNSTREAM_DEVICE_CHOICES:
            raise ValueError(f"--device must be one of: {', '.join(DOWNSTREAM_DEVICE_CHOICES)}")
        if int(values.get("num_workers", 4)) < 0:
            raise ValueError("--num-workers must be nonnegative")
    if checkpoint or operation == "train":
        if int(values.get("batch_size", 32)) <= 0:
            raise ValueError("--batch-size must be positive")
    if operation == "train":
        if int(values.get("max_epochs", 50)) <= 0:
            raise ValueError("--max-epochs must be a positive integer")
        if int(values.get("seed", 42)) < 0:
            raise ValueError("--seed must be nonnegative")
        learning_rate = float(values.get("learning_rate", 0.001))
        weight_decay = float(values.get("weight_decay", 0.0001))
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("--learning-rate must be finite and positive")
        if not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("--weight-decay must be finite and nonnegative")
        if given("resume") and given("overwrite"):
            raise ValueError("--resume and --overwrite cannot be used together")
        if values.get("monitor", "accuracy") not in ("accuracy", "balanced-accuracy"):
            raise ValueError("--select-by must be accuracy or balanced-accuracy")
        if int(values.get("save_every_epochs", 10)) < 1:
            raise ValueError("--save-every-epochs must be positive")
        if given("early_stopping_patience") and int(values["early_stopping_patience"]) < 1:
            raise ValueError("--early-stopping-patience must be positive")
        augmentation = values.get("augmentation", "none")
        if augmentation not in ("none", "conservative", "global-barcode"):
            raise ValueError("--augmentation must be none, conservative, or global-barcode")
        if not checkpoint and augmentation != "none":
            raise ValueError("--augmentation needs checkpoint-image input")
        fractions = (float(values.get("drw_start_fraction", 0.2)), float(values.get("drw_ramp_fraction", 0.1)))
        if not all(0 <= f <= 1 for f in fractions) or (not given("resume") and sum(fractions) > 1):
            raise ValueError("CB-DRW fractions must be in [0, 1] and sum to at most one")
        if (not given("resume") and values.get("long_tail") != "cb-drw"
                and explicit_options.intersection({"drw_start_fraction", "drw_ramp_fraction"})):
            raise ValueError("CB-DRW fraction overrides require --long-tail cb-drw")

    if operation == "train":
        from otuformer.vision.features import resolve_cls_readout_choice

        preset = values.get("feature_layer_preset")
        aggregation = values.get("feature_aggregation")
        patch_pool = bool(values.get("feature_patch_pool", False))
        if preset is not None or aggregation is not None or patch_pool:
            if not checkpoint:
                raise ValueError(
                    "global CLS feature readout requires --checkpoint with "
                    "--input-images-dir; --embeddings cannot select block presets, "
                    "aggregation, or patch pooling"
                )
            resolve_cls_readout_choice(preset, aggregation, patch_pool)

    if operation in ("retrieve", "knn") and given("readout_artifact"):
        if not checkpoint:
            raise ValueError(
                "--readout-artifact requires --checkpoint with --input-images-dir"
            )
    if operation in ("retrieve", "knn") and given("tta_scales"):
        if not checkpoint:
            raise ValueError(
                "--tta-scales requires --checkpoint with --input-images-dir; "
                "pure table ranking does not acquire multi-scale inference"
            )
    if operation in ("predict", "calibrate") and given("tta_scales"):
        if not checkpoint:
            raise ValueError(
                "--tta-scales requires --checkpoint with --input-images-dir; "
                "feature-table prediction/calibration does not acquire multi-scale inference"
            )

    if operation == "train" and given("long_tail"):
        if values.get("long_tail") not in LONG_TAIL_MODES:
            raise ValueError(
                f"--long-tail must be one of: {', '.join(LONG_TAIL_MODES)}; "
                f"got {values.get('long_tail')!r}"
            )

    if operation == "retrieve":
        if given("full_ranking") and "top_k" in explicit_options:
            raise ValueError(
                "--full-ranking and an explicit --top-k are mutually exclusive"
            )
        if given("top_k") and int(values["top_k"]) <= 0:
            raise ValueError("--top-k must be a positive integer")

    if operation == "knn":
        k = values.get("k")
        if k is None or int(k) <= 0:
            raise ValueError("--k must be a positive integer")

    if operation == "predict":
        manual = [
            name for name in ("reject_max_softmax", "reject_gallery_cosine") if given(name)
        ]
        if manual and given("calibration"):
            raise ValueError(
                "manual rejection thresholds cannot be combined with --calibration; "
                "apply one threshold source per run"
            )
        if given("reject_max_softmax"):
            _check_fraction("--reject-max-softmax-threshold", values["reject_max_softmax"], 0.0, 1.0)
        if given("reject_gallery_cosine"):
            _check_fraction("--reject-gallery-cosine-threshold", values["reject_gallery_cosine"], -1.0, 1.0)
        cosine = given("reject_gallery_cosine") or (
            given("calibration") and values.get("score_method") == "gallery-cosine"
        )
        if cosine and not given("gallery_data"):
            raise ValueError(
                "gallery cosine scoring requires --gallery-data with a labeled gallery"
            )

    if operation == "calibrate":
        method = values.get("score_method")
        if method not in DOWNSTREAM_SCORE_METHODS:
            raise ValueError(
                f"--score-method must be one of: {', '.join(DOWNSTREAM_SCORE_METHODS)}; "
                f"got {method!r}"
            )
        known_cap = given("max_known_frr")
        unknown_cap = given("max_unknown_far")
        if known_cap == unknown_cap:
            raise ValueError(
                "exactly one calibration cap is required: --max-known-frr for "
                "known-only calibration, or --max-unknown-far for known+unknown"
            )
        if known_cap:
            _check_fraction("--max-known-frr", values["max_known_frr"], 0.0, 1.0)
            if given("unknown_data"):
                raise ValueError(
                    "--max-known-frr selects known-only calibration; drop "
                    "--unknown-data or use --max-unknown-far"
                )
        if unknown_cap:
            _check_fraction("--max-unknown-far", values["max_unknown_far"], 0.0, 1.0)
            if not given("unknown_data"):
                raise ValueError(
                    "--max-unknown-far needs --unknown-data for the unknown "
                    "calibration selection"
                )
        if method in ("gallery-cosine", "both") and not given("gallery_data"):
            raise ValueError(
                f"--score-method {method} requires --gallery-data"
            )



def validate_measure_options(
    values: Mapping[str, object],
    *,
    explicit_options: frozenset[str] = frozenset(),
) -> None:
    """Deterministic, input-independent checks for ``downstream measure``.

    Data-dependent checks (category names, mask encodings, output overlap) belong
    to the measurement input adapter, which can see the real sources. These
    checks only reject combinations the command can never satisfy.
    """
    def given(name: str) -> bool:
        value = values.get(name)
        return value is not None and value != "" and value is not False

    coco = given("coco_instances")
    masks = given("mask_dir")
    if coco and masks:
        raise ValueError(
            "--coco-instances and --mask-dir are mutually exclusive: one input "
            "mode per run"
        )
    if not coco and not masks:
        raise ValueError(
            "an input mode is required: pass --coco-instances with "
            "--input-images-dir, or --mask-dir"
        )
    if coco:
        if not given("input_images_dir"):
            raise ValueError(
                "--coco-instances requires --input-images-dir so masks decode "
                "against the measured images"
            )
        if "mask_kind" in explicit_options:
            raise ValueError(
                "--mask-kind describes PNG masks; it does not apply to "
                "--coco-instances"
            )
    else:
        if given("input_images_dir"):
            raise ValueError(
                "--input-images-dir does not apply to --mask-dir; figures draw on "
                "the mask itself"
            )
        if given("categories"):
            raise ValueError(
                "--categories filters COCO category names; --mask-dir has no "
                "category schema"
            )

    kind = str(values.get("mask_kind") or "binary").lower()
    if kind not in ("binary", "labels", "alpha"):
        raise ValueError(
            "--mask-kind must be one of: binary, labels, alpha; got "
            f"{values.get('mask_kind')!r}"
        )
    interval_policy = str(values.get("section_interval_policy") or "longest").lower()
    if interval_policy not in ("longest", "outer-span"):
        raise ValueError(
            "--section-interval-policy must be one of: longest, outer-span; got "
            f"{values.get('section_interval_policy')!r}"
        )
    cross = str(values.get("section_cross_axis_policy") or "none").lower()
    if cross not in ("none", "diagnose", "either", "both"):
        raise ValueError("--section-cross-axis-policy must be none, diagnose, either or both")
    if interval_policy == "outer-span" and cross in ("either", "both"):
        raise ValueError("either/both require --section-interval-policy longest")
    for name in ("filter_low_valley_ratio", "filter_high_valley_ratio"):
        value = values.get(name)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value < 1):
            raise ValueError(f"--{name.replace('_', '-')} must be finite in (0, 1)")
    mode = str(values.get("section_filter") or "continuity").lower()
    if mode not in ("none", "continuity"):
        raise ValueError(
            "--section-filter must be one of: none, continuity; got "
            f"{values.get('section_filter')!r}"
        )
    if mode == "none":
        inactive = [
            name
            for name in (
                "filter_window_fraction",
                "filter_mad_multiplier",
                "filter_max_excursion_fraction",
            )
            if name in explicit_options
        ]
        if inactive:
            options = ", ".join("--" + name.replace("_", "-") for name in inactive)
            raise ValueError(
                f"--section-filter none makes {options} inactive; drop the option "
                "or enable continuity filtering"
            )

    _check_measure_positive(values.get("section_step_px", 1.0), "--section-step-px")
    _check_measure_positive(
        values.get("filter_mad_multiplier", 3.0), "--filter-mad-multiplier"
    )
    _check_measure_fraction(
        values.get("filter_window_fraction", 0.10), "--filter-window-fraction"
    )
    _check_measure_fraction(
        values.get("filter_max_excursion_fraction", 0.05),
        "--filter-max-excursion-fraction",
    )
    if given("pixel_size_um"):
        _check_measure_positive(values["pixel_size_um"], "--pixel-size-um")
    if given("skeleton_prune_length_px"):
        _check_measure_positive(
            values["skeleton_prune_length_px"], "--skeleton-prune-length-px"
        )
    cpus = values.get("cpus", 8)
    if not isinstance(cpus, int) or isinstance(cpus, bool) or cpus < 1:
        raise ValueError("--cpus must be a positive integer")


def _check_measure_positive(value: object, option: str) -> None:
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{option} must be a finite number; got {value!r}") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{option} must be finite and positive; got {value!r}")


def _check_measure_fraction(value: object, option: str) -> None:
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{option} must be a finite number; got {value!r}") from exc
    if not math.isfinite(parsed) or not 0 < parsed <= 1:
        raise ValueError(f"{option} must be a finite number in (0, 1]; got {value!r}")


def _check_fraction(option: str, value: object, low: float, high: float) -> None:
    """A finite rate/fraction inside the score's documented range."""
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{option} must be a finite number; got {value!r}") from exc
    if not math.isfinite(parsed) or not (low <= parsed <= high):
        raise ValueError(
            f"{option} must be a finite number in [{low}, {high}]; got {value!r}"
        )


def validate_cam_options(
    *,
    cam_method: str,
    arch: str | None,
    fig_format: str,
    save_npy: str,
    eval_transform: str,
    device: str,
) -> None:
    """Reject CAM options outside their canonical value sets."""
    for option, value, allowed in (
        ("--cam-method", cam_method, CAM_METHOD_CHOICES),
        ("--arch", arch, CAM_ARCH_CHOICES),
        ("--fig-format", fig_format, CAM_FIG_FORMAT_CHOICES),
        ("--save-npy", save_npy, CAM_SAVE_NPY_CHOICES),
        ("--eval-transform", eval_transform, EVAL_TRANSFORM_CHOICES),
        ("--device", device, CAM_DEVICE_CHOICES),
    ):
        if value is None:
            continue
        if value not in allowed:
            raise ValueError(f"{option} must be one of: {', '.join(allowed)}; got {value!r}")


def validate_pseudo_options(
    *,
    long_tail: str,
    loss: str,
    pseudo_label_from: str,
    similarity_floor: float,
    min_gap: float,
    neighbors: int,
    cap_multiplier: int,
    absolute_cap: int,
) -> None:
    """Reject invalid pseudo/long-tail settings before any output exists."""
    if long_tail not in LONG_TAIL_MODES:
        raise ValueError(f"--long-tail must be none or cb-drw, got {long_tail!r}.")
    if not math.isfinite(similarity_floor) or not (
        PSEUDO_SIMILARITY_BOUNDS[0] <= similarity_floor <= PSEUDO_SIMILARITY_BOUNDS[1]
    ):
        raise ValueError(
            "--pseudo-similarity-floor must be a finite value in [-1, 1], "
            f"got {similarity_floor}."
        )
    if not math.isfinite(min_gap) or not (
        PSEUDO_MIN_GAP_BOUNDS[0] <= min_gap <= PSEUDO_MIN_GAP_BOUNDS[1]
    ):
        raise ValueError(
            f"--pseudo-min-gap must be a finite value in [0, 2], got {min_gap}."
        )
    if neighbors < 1:
        raise ValueError(
            f"--pseudo-neighbors must be a positive integer, got {neighbors}."
        )
    if cap_multiplier < 1:
        raise ValueError(
            "--pseudo-cap-multiplier must be a positive integer, got "
            f"{cap_multiplier}."
        )
    if absolute_cap < 1:
        raise ValueError(
            f"--pseudo-absolute-cap must be a positive integer, got {absolute_cap}."
        )
    check_loss_option_combinations(
        long_tail=long_tail, loss=loss, pseudo_label_from=pseudo_label_from
    )


def check_loss_option_combinations(
    *, long_tail: str, loss: str, pseudo_label_from: str
) -> None:
    """Cross-option loss rules shared by the CLI validator and proposal checks."""
    if long_tail == "cb-drw" and loss == "supcon":
        raise ValueError(
            "--long-tail cb-drw is rejected for --loss supcon: SupCon has no "
            "class-level cross-entropy term."
        )
    if pseudo_label_from and loss == "supcon":
        raise ValueError(
            "Pseudo-label feedback supports only ArcFace-family losses; a SupCon "
            "checkpoint cannot be a --pseudo-label-from source."
        )


def validate_diversity_sources(
    assignments: object, otu_table_csv: object
) -> None:
    """Exactly one of ``--assignments`` or ``--otu-table-csv``."""
    if (assignments is None) == (otu_table_csv is None):
        raise ValueError("Provide exactly one of --assignments or --otu-table-csv")


def validate_bool_literal(name: str, value: str) -> bool:
    """Parse the cluster command's string-valued booleans exactly as before."""
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Invalid value for --{name}: {value!r}. Use true or false.")


# ------------------------------------------------------- constraint validation


def _check_bounds(option: str, value: Any, bounds: Mapping[str, Any]) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{option} must be a number, got {value!r}")
    if not math.isfinite(float(value)):
        raise ValueError(f"{option} must be finite, got {value!r}")
    lower = bounds.get("min")
    upper = bounds.get("max")
    exclusive = bool(bounds.get("exclusive"))
    if lower is not None:
        if value < lower or (exclusive and value == lower):
            limit = "greater than" if exclusive else "at least"
            raise ValueError(f"{option} must be {limit} {lower}, got {value!r}")
    if upper is not None:
        if value > upper or (exclusive and value == upper):
            limit = "less than" if exclusive else "at most"
            raise ValueError(f"{option} must be {limit} {upper}, got {value!r}")


def _coerce_numeric(option: str, value: Any, numeric: str) -> Any:
    """Parse a declared numeric option value, rejecting non-numbers and bools."""
    if isinstance(value, bool):
        raise ValueError(f"{option} expects a number, got {value!r}")
    suffix = "an integer" if numeric == "int" else "a number"
    if numeric == "int":
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            try:
                return int(value.strip())
            except ValueError:
                raise ValueError(
                    f"{option} must be 'auto' or {suffix}, got {value!r}"
                ) from None
        raise ValueError(f"{option} must be 'auto' or {suffix}, got {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            raise ValueError(
                f"{option} must be 'auto' or {suffix}, got {value!r}"
            ) from None
    raise ValueError(f"{option} must be 'auto' or {suffix}, got {value!r}")


def _check_rule(option: str, value: Any, rule: Mapping[str, Any]) -> None:
    """Check one value against its rule.

    ``keyword_values`` add accepted literal spellings (for example ``auto``) to a
    numeric option; they are never a closed enum. Declared numbers are parsed
    before the bounds check, exactly as the CLI parses them.
    """
    choices = list(rule.get("choices") or ())
    keywords = list(rule.get("keyword_values") or ())
    if keywords and value in keywords:
        return
    if choices:
        if value not in choices:
            allowed = choices + keywords
            raise ValueError(
                f"{option} must be one of: {', '.join(map(str, allowed))}; got {value!r}"
            )
        return
    numeric = rule.get("numeric")
    parsed = _coerce_numeric(option, value, numeric) if numeric else value
    bounds = rule.get("bounds")
    if bounds is not None:
        _check_bounds(option, parsed, bounds)


# New-run policy band for the teacher temperature endpoints. It is project
# policy about plannable signal, not part of the numerical safety argument, and
# it never applies to a checkpoint-recorded value.
TEACHER_TEMP_POLICY_BAND = (0.001, 100.0)


def validate_relational_endpoints(
    values: Mapping[str, object], explicit_options: frozenset[str] | set[str]
) -> None:
    """Reject unusable teacher temperatures, then the fresh-only policy band.

    Finite positive is a numerical requirement and applies in every track; the
    ``0.001..100`` band is project policy for a fresh request only, so a resume
    proposal carrying ``0.0009`` stays acceptable pending checkpoint matching.
    """
    low, high = TEACHER_TEMP_POLICY_BAND
    fresh = values.get("resume") in (None, "", False)
    for name in ("teacher_temp_start", "teacher_temp_end"):
        if name not in explicit_options:
            continue
        value = values.get(name)
        if value is None:
            continue
        option = f"--{name.replace('_', '-')}"
        number = _coerce_numeric(name.replace("_", "-"), value, "float")
        if not math.isfinite(number) or number <= 0.0:
            raise ValueError(
                f"{option} must be finite and positive, got {value!r}"
            )
        if fresh and not low <= number <= high:
            raise ValueError(
                f"{option} must be inside the new-run policy band [{low}, {high}], "
                f"got {value!r}; a checkpoint may record a value outside this band, "
                "a fresh request may not"
            )


def validate_relational_combination(values: Mapping[str, object]) -> None:
    """Reject a request combination that can never resolve."""
    views = values.get("relational_teacher_views")
    center = values.get("relational_center_source")
    if views == "ordinary" and center == "weak":
        raise ValueError(
            "--relational-center-source weak needs ordinary teacher views to have "
            "weak features; use --relational-teacher-views weak or an ordinary "
            "center"
        )


def validate_extract_data_options(
    *,
    label_csv: object = None,
    coco_instances: object = None,
    coco_keypoints: object = None,
    coco_panoptic: object = None,
    panoptic_masks_dir: object = None,
) -> None:
    """Purely structural rules for the v2 data path options.

    Only the panoptic JSON/root pairing is structural; geometry, label eligibility
    and file contents belong to the shared reader.
    """
    if (coco_panoptic is None) != (panoptic_masks_dir is None):
        raise ValueError(
            "--coco-panoptic and --panoptic-masks-dir require each other"
        )


FEATURE_BRANCH_CHOICES = ("teacher", "student")


def normalize_feature_branch(
    values: Mapping[str, object], explicit_options: frozenset[str]
) -> tuple[dict[str, object], frozenset[str]]:
    """Resolve the canonical ``--feature-branch`` onto the legacy boolean.

    Shared by the CLI and the schema so both accept and reject exactly the same
    inputs: an unknown branch value, an explicit pair of selectors, and the mode
    restrictions that read the resolved ``use_student`` flag.
    """
    explicit = set(explicit_options)
    if "feature_branch" not in values and "use_student" not in values:
        return dict(values), frozenset(explicit)
    branch = values.get("feature_branch", "teacher")
    if branch not in FEATURE_BRANCH_CHOICES:
        raise ValueError("--feature-branch must be teacher or student")
    branch_explicit = "feature_branch" in explicit
    legacy_explicit = "use_student" in explicit
    if branch_explicit and legacy_explicit:
        raise ValueError("use either --feature-branch or --use-student, not both")
    resolved = dict(values)
    resolved["use_student"] = (
        branch == "student" if branch_explicit else bool(values.get("use_student"))
    )
    if branch_explicit:
        explicit.add("use_student")
    return resolved, frozenset(explicit)


def validate_constraints(
    command: str,
    values: Mapping[str, object],
    *,
    explicit_options: frozenset[str],
) -> list[str]:
    """Pure check of known-invalid inputs; returns unresolved condition strings.

    Raises ``ValueError`` for input the CLI/core rejects deterministically.
    Data-, checkpoint-, and file-dependent checks are returned as unresolved
    strings because they can only be decided against real inputs.
    """
    if command not in _CONSTRAINTS:
        raise ValueError(f"unknown command: {command!r}")
    rules = _CONSTRAINTS[command]
    known = set(rules) | set(_command_parameter_names().get(command, ()))
    unknown = sorted(key for key in values if key not in known)
    if unknown:
        raise ValueError(f"unknown parameters for {command}: {', '.join(unknown)}")

    unresolved: list[str] = []
    if command in ("extract", "export"):
        values, explicit_options = normalize_feature_branch(values, explicit_options)

    if command in _SEGMENT_LEAVES:
        from otuformer.downstream.segment.runtime import validate_request

        validate_request(_SEGMENT_LEAVES[command], values, explicit_options=explicit_options)
        unresolved.append("segment source identity, supervision and output safety require file preflight")

    if command == "pretrain":
        unresolved.extend(
            validate_pretrain_ssl_applicability(
                values, explicit_options=explicit_options
            )
        )

    if command == "export":
        from otuformer.spatial.request import validate_export_mode_options

        unresolved.extend(
            validate_export_mode_options(values, explicit_options=explicit_options)
        )

    if command == "extract":
        validate_extract_data_options(
            label_csv=values.get("label_csv"),
            coco_instances=values.get("coco_instances"),
            coco_keypoints=values.get("coco_keypoints"),
            coco_panoptic=values.get("coco_panoptic"),
            panoptic_masks_dir=values.get("panoptic_masks_dir"),
        )
        from otuformer.spatial.request import validate_extract_mode_options

        # One shared applicability matrix: the CLI, the schema and spatial
        # preparation must agree on what an explicit option means.
        unresolved.extend(
            validate_extract_mode_options(values, explicit_options=explicit_options)
        )

    for name, value in values.items():
        rule = rules.get(name)
        if rule is None:
            continue
        option = f"--{name.replace('_', '-')}"
        if value is None:
            continue
        _check_rule(option, value, rule)
        if rule.get("boolean_literal") and isinstance(value, str):
            validate_bool_literal(name.replace("_", "-"), value)
        unresolved.extend(str(item) for item in rule.get("unresolved", ()))

    def given(name: str) -> bool:
        return values.get(name) not in (None, "", False)

    if command in TRAINING_COMMANDS:
        if given("resume") and values.get("overwrite"):
            raise ValueError("--resume and --overwrite cannot be used together.")
        if given("resume"):
            unresolved.append(
                "resume runs reuse recorded settings unless an option is explicit"
            )

    if command == "pretrain":
        validate_relational_endpoints(values, explicit_options)
        validate_relational_combination(values)
        if given("resume"):
            unresolved.append(
                "patch-option applicability follows the resumed checkpoint's saved "
                "patch mode, which is only known at execution"
            )
        else:
            validate_pretrain_patch_applicability(
                values, explicit_options=explicit_options
            )

    if command == "finetune":
        loss = str(values.get("loss") or "")
        loss_explicit = "loss" in explicit_options
        # A resumed run or a pseudo-label round takes the loss from its source
        # checkpoint; only then is an omitted loss genuinely unresolved. A fresh
        # run uses the declared default, so applicability is checkable here.
        inherited_loss = not loss_explicit and (
            given("resume") or given("pseudo_label_from")
        )
        strict_loss = bool(loss) and not inherited_loss
        for name in ("subcenters", "compact_weight", "supcon_temperature"):
            applies = rules[name]["applies_to"]
            option = f"--{name.replace('_', '-')}"
            if name not in explicit_options:
                continue
            if strict_loss:
                if loss not in applies:
                    raise ValueError(f"{option} does not apply to --loss {loss}.")
            else:
                unresolved.append(
                    f"{option} applicability depends on the effective loss, which "
                    "is inherited from the checkpoint at execution"
                )
        if strict_loss and (
            "subcenters" not in explicit_options
            and loss in rules["subcenters"]["applies_to"]
        ):
            unresolved.append(
                "subcenters defaults to the recorded or declared value at execution"
            )
        if not loss_explicit and inherited_loss:
            unresolved.append(
                "the effective --loss is inherited from the resumed or pseudo-label "
                "source checkpoint, so loss-specific applicability stays unresolved"
            )
        if not loss_explicit and not loss:
            unresolved.append(
                "the effective --loss is not fixed by this proposal, so "
                "loss-specific applicability stays unresolved until the run resolves it"
            )
        check_loss_option_combinations(
            long_tail=str(values.get("long_tail") or "none"),
            loss=loss,
            pseudo_label_from=str(values.get("pseudo_label_from") or ""),
        )
        # Mirrors the CLI wrapper in otuformer.cli.finetune: these two cases are
        # rejected outright, not silently ignored.
        from otuformer.cli.finetune import PSEUDO_RULE_OPTIONS

        supplied = sorted(set(explicit_options) & set(PSEUDO_RULE_OPTIONS))
        if supplied and not given("pseudo_label_from") and not given("resume"):
            raise ValueError(
                "Pseudo rule options require --pseudo-label-from or a finetune#2 "
                f"--resume: {', '.join(supplied)}."
            )
        if supplied and given("resume"):
            raise ValueError(
                "Resume takes the pseudo rule constants from its checkpoint; do "
                f"not resupply: {', '.join(supplied)}."
            )

    if command == "extract":
        checkpoint = values.get("checkpoint")
        onnx_path = values.get("onnx_path")
        if checkpoint in (None, "") and onnx_path in (None, ""):
            raise ValueError(
                "extract requires --checkpoint or --onnx-path."
            )
        if onnx_path not in (None, ""):
            if values.get("deterministic"):
                raise ValueError("--deterministic is not supported for ONNX inference.")
            if values.get("tta_scales"):
                raise ValueError("--tta-scales is not supported for ONNX inference.")
            if values.get("token_mode") not in (None, "cls"):
                raise ValueError("ONNX inference only supports --token-mode cls.")

    if command == "diversity":
        validate_diversity_sources(
            values.get("assignments"), values.get("otu_table_csv")
        )
        if given("embeddings") and given("tree"):
            unresolved.append(_LEGACY_EMBEDDINGS_NOTE)

    if command == "cam" and given("checkpoint"):
        unresolved.append("CAM target-layer selection depends on the checkpoint")

    if command == "annotate":
        unresolved.append(
            "annotate requires a selected partition and an approved correction table"
        )

    if command in _OUTPUT_DIR_COMMANDS and not values.get("out_dir"):
        unresolved.append("an explicit --out-dir is required in every proposal")

    if command == "update":
        unresolved.extend(
            str(item) for item in rules.get("yes", {}).get("unresolved", ())
        )

    if command == MEASURE_COMMAND:
        validate_measure_options(values, explicit_options=explicit_options)
    elif command in _DOWNSTREAM_LEAVES:
        validate_downstream(
            _DOWNSTREAM_OPERATION[command], values, explicit_options=explicit_options
        )
    elif command in _DETECT_LEAVES:
        from otuformer.downstream.detect.runtime import validate_detect_request

        validate_detect_request(
            command.rsplit(" ", 1)[1], values, explicit_options=explicit_options
        )

    return unresolved


# Parameter names per command, used only to reject unknown keys. Derived lazily
# from the runtime registry so a new CLI option never becomes an unknown-key
# error here, and so importing this module stays free of CLI-framework setup.
@lru_cache(maxsize=1)
def _command_parameter_names() -> dict[str, tuple[str, ...]]:
    from otuformer.cli_schema import export_cli_schema

    schema = export_cli_schema()
    return {
        command: tuple(item["name"] for item in entry["parameters"])
        for command, entry in schema["commands"].items()
    }
