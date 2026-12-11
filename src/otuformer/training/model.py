"""Compatibility surface: the model definitions live in ``otuformer.vision.model``.

They moved so the shared checkpoint layer no longer imports a domain package
(migration-plan X-01). ``otuformer.training.model`` stays importable for
historical callers; new code imports from ``otuformer.vision.model``.
"""

from __future__ import annotations

from otuformer.vision.model import (
    PATCH_TARGET_LAYERS,
    ArcFaceEmbeddingHead,
    ArcFaceHead,
    OTUFormerEncoder,
    PatchObjective,
    PretrainForward,
    ProjectionHead,
    SubCenterArcFaceHead,
    has_class_token,
    is_standard_vision_transformer,
    native_register_count,
)

__all__ = [
    "PATCH_TARGET_LAYERS",
    "ArcFaceEmbeddingHead",
    "ArcFaceHead",
    "OTUFormerEncoder",
    "PatchObjective",
    "PretrainForward",
    "ProjectionHead",
    "SubCenterArcFaceHead",
    "has_class_token",
    "is_standard_vision_transformer",
    "native_register_count",
]
