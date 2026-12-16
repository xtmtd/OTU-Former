"""Constants shared by the CLI and the training code.

Kept import-light so the CLI stays torch-free at import time.
"""

# Sub-center capacity bound, shared by both Sub-center modes. The compact
# penalty averages over K(K-1)/2 same-class pairs, so the bound keeps that
# quadratic term and the (C, K, D) head modest. K=1 is excluded because it is
# numerically ArcFace, which already has its own mode.
MIN_SUBCENTERS = 2
MAX_SUBCENTERS = 8

# Supervised losses with a class-level cross-entropy term. CB-DRW and pseudo
# feedback apply only to these; SupCon rejects both.
ARCFACE_FAMILY_LOSSES = (
    "arcface",
    "subcenter-arcface",
    "subcenter-arcface-compact",
)

# ---------------------------------------------------------------------------
# Torch encoder product discriminators. These are payload values, not ONNX
# metadata keys; each producer and reader imports the one shared constant.
# ---------------------------------------------------------------------------

FINAL_CLS_ENCODER_FORMAT = "otuformer.encoder.final-cls.v1"

# ---------------------------------------------------------------------------
# Canonical finite values shared by option declarations, CLI/core validators,
# and the read-only schema export. They live here (import-light, torch-free) so
# the CLI and the schema never keep a second copy of an accepted value set.
# ---------------------------------------------------------------------------

PATCH_LOSS_MODES = ("none", "consistency", "masked-feature", "ibot")
PATCH_TARGET_PRESETS = ("last", "last4", "distributed4")
MASKING_STRATEGIES = ("random", "blockwise", "hybrid")
IBOT_PROTOTYPES_MIN = 2

# SSL training identity, kept separate from the inference embedding layout: a
# DINO checkpoint trains a prototype head but still extracts the same normalized
# 2048-hidden MLP bottleneck as relational.
SSL_METHODS = ("relational", "dino")
SSL_HEADS = ("projection_mlp_2048", "dino_mlp_2048")
SSL_HEAD_BY_METHOD = {"relational": "projection_mlp_2048", "dino": "dino_mlp_2048"}
DINO_CENTERING_MODES = ("ema", "sinkhorn-knopp")
DINO_PROTOTYPES_MIN = 2

REGISTER_TOKEN_CHOICES = ("none", "0", "4")

PRETRAIN_AUGMENTATIONS: tuple[str, ...] = ("global-barcode", "color-robust", "legacy")
FINETUNE_AUGMENTATIONS: tuple[str, ...] = ("none", "conservative")
ORIENTATION_POLICIES: tuple[str, ...] = ("invariant", "sensitive")

# Relational target selectors. ``LEGACY_RELATIONAL_PAIRING`` is decode-only: it
# carries a historical ``--disable-cross-view-loss=true`` checkpoint forward and
# is never a request choice.
RELATIONAL_TEACHER_VIEW_CHOICES: tuple[str, ...] = ("weak", "ordinary")
RELATIONAL_CENTER_SOURCE_CHOICES: tuple[str, ...] = ("weak", "ordinary")
RELATIONAL_PAIRING_CHOICES: tuple[str, ...] = ("cross", "full")
LEGACY_RELATIONAL_PAIRING = "same"

EVAL_TRANSFORM_CHOICES = ("center-crop", "whole-specimen-pad")

# ---------------------------------------------------------------------------
# Spatial geometry and feature reading (design 2026-11-12). Version-1 products
# keep these identifiers fixed: they name a stored representation contract, not
# a tunable.
# ---------------------------------------------------------------------------

# Input normalization applied once after every geometric operation.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

OUTPUT_KIND_CHOICES = ("embedding", "spatial")
FEATURE_NORM_CHOICES = ("backbone", "none")
FEATURE_AGGREGATION_CHOICES = ("per-layer", "concat", "mean")
FEATURE_ORDER_CHOICES = ("per-layer", "after-aggregation")
SPATIAL_LAYOUT_CHOICES = ("per-image", "sharded")
SPATIAL_MASK_GEOMETRY_CHOICES = ("segmentation", "bbox")
SPATIAL_MASK_DISPLAY_CHOICES = ("overlay", "filter")
SPATIAL_MAP_SPACE_CHOICES = ("source", "view", "both")
SPATIAL_VIEW_ROLES = ("base", "eval-reference", "eval-transform")

# Product serialization versions are separate from the protocol/report version
# above and from the graph envelope versions further down: per-layer products
# keep schema 1 byte-for-byte, fused products are the only version-2 writers.
SPATIAL_SCHEMA_VERSION = 1
SPATIAL_PER_LAYER_PRODUCT_SCHEMA_VERSION = 1
SPATIAL_FUSED_PRODUCT_SCHEMA_VERSION = 2
SPATIAL_PRODUCT_READ_VERSIONS = (1, 2)
SPATIAL_PROTOCOL = "spatial-geometry-v1"
SPATIAL_SUPPORT_VERSION = "conservative-resampling-v1"
SPATIAL_COORDINATE_ADAPTER = "coco-pixel-index-to-edge-v1"
SPATIAL_MASK_SAMPLING = "categorical-nearest-neighbour-v1"
SPATIAL_KEY_RULE = "artifact-key-resolution-v1"
SPATIAL_ONNX_METADATA_KEY = "otuformer.spatial.v1"
SPATIAL_ONNX_FUSED_METADATA_KEY = "otuformer.spatial.v2"
EMBEDDING_FEATURE_ONNX_METADATA_KEY = "otuformer.embedding.features.v1"
EMBEDDING_FEATURE_SCHEMA_VERSION = 1

# Global CLS readout contract-v2 domain (design 2026-12-15). Kept separate
# from spatial product versions and from the legacy CLS v1 serialization.
CLS_READOUT_PRESETS = PATCH_TARGET_PRESETS
CLS_READOUT_AGGREGATIONS = ("per-layer", "mean", "concat", "weighted-sum")
CLS_FEATURE_SCHEMA_VERSION = 2
CLS_FEATURE_METADATA_KEYS = (
    "otuformer.embedding.features.v1",
    "otuformer.embedding.features.v2",
)
READOUT_ARTIFACT_FORMAT = "otuformer.global-readout.v1"
EMBEDDING_FEATURE_READOUT_ONNX_METADATA_KEY = "otuformer.embedding.features.v2"
GLOBAL_READOUT_BINDING_METADATA_KEY = "otuformer.global-readout.binding.v1"

SPATIAL_L2_EPSILON = 1e-12
SPATIAL_EVAL_SAMPLE_SIZE = 100
SPATIAL_QUERY_LIMIT = 64
SPATIAL_PCK_THRESHOLDS = (0.01, 0.02, 0.05)
SPATIAL_EVAL_VIEW_IDS = (
    "reference",
    "crop075",
    "tx10",
    "ty10",
    "scale090",
    "scale110",
    "rot-15",
    "rot15",
    "rot90",
    "hflip",
    "vflip",
    "combo",
)
SPATIAL_ATTENTION_LIMITATION = (
    "Fully valid patches exclude direct fill contamination, but ViT global "
    "attention can still propagate influence from invalid tokens."
)
TOKEN_MODES = ("cls", "patch-topk", "attention-pool")
ATTENTION_POOLING_TYPES = ("lightweight", "multihead", "gated")

CAM_METHOD_CHOICES = (
    "gradcam",
    "gradcampp",
    "layercam",
    "scorecam",
    "eigencam",
    "ablationcam",
)
CAM_ARCH_CHOICES = ("cnn", "vit")
CAM_FIG_FORMAT_CHOICES = ("png", "jpg", "pdf")
CAM_SAVE_NPY_CHOICES = ("none", "raw", "normalized")
CAM_DEVICE_CHOICES = ("auto", "cpu", "cuda", "mps")

LOSS_CHOICES = (
    "arcface",
    "subcenter-arcface",
    "subcenter-arcface-compact",
    "supcon",
)
LONG_TAIL_MODES = ("none", "cb-drw")

# Downstream classification leaf contract (design 2026-11-24 §3.1).
DOWNSTREAM_SCORE_METHODS = ("max-softmax", "gallery-cosine", "both")
DOWNSTREAM_FEATURE_BRANCHES = ("teacher", "student")
DOWNSTREAM_DEVICE_CHOICES = ("auto", "cpu", "cuda", "mps")
DOWNSTREAM_FIT_OPTIONS = (
    "max_epochs", "learning_rate", "weight_decay", "seed", "batch_size", "long_tail",
    "monitor", "early_stopping_patience", "drw_start_fraction", "drw_ramp_fraction",
    "augmentation", "save_every_epochs", "device",
)

#: Training controls a v2 classify snapshot records in addition to the
#: historical v1 settings. A v1 continuation keeps the historical set.
DOWNSTREAM_FIT_CONTROL_OPTIONS = (
    "lr_schedule", "warmup_epochs", "trainable_blocks", "backbone_learning_rate",
)
DOWNSTREAM_FIT_OPTIONS_V2 = DOWNSTREAM_FIT_OPTIONS + DOWNSTREAM_FIT_CONTROL_OPTIONS
CLS_READOUT_FIT_OPTIONS = (
    "feature_layer_preset", "feature_aggregation", "feature_patch_pool",
)
DOWNSTREAM_FIT_OPTIONS_V3 = DOWNSTREAM_FIT_OPTIONS_V2 + CLS_READOUT_FIT_OPTIONS

# Supplemental numeric bounds checked by shared validators, not by the parser.
MASK_RATIO_BOUNDS = (0.0, 1.0)  # exclusive on both ends; "auto" is allowed
PSEUDO_SIMILARITY_BOUNDS = (-1.0, 1.0)  # inclusive
PSEUDO_MIN_GAP_BOUNDS = (0.0, 2.0)  # inclusive
