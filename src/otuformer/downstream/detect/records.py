"""Import-light records shared by the downstream detection workflow."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pathlib import Path as PathType

    from ...data.records import FileSnapshot
    from ...vision.geometry import GeometryTrace

    Tensor = Any


def _exact_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


@dataclass(frozen=True)
class CategoryMap:
    """Contiguous fitted foreground classes; model indices are 0..C-1."""

    names: tuple[str, ...]
    source_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        names = tuple(str(name).strip() for name in self.names)
        if any(not name for name in names):
            raise ValueError("category names must be nonempty")
        if len(set(names)) != len(names):
            raise ValueError("categories repeat a name")
        source_ids = tuple(
            _exact_int(value, "category source id") for value in self.source_ids
        )
        if not names:
            raise ValueError("category map must contain at least one class")
        if len(names) != len(source_ids):
            raise ValueError("category names and source ids must align")
        if len(set(source_ids)) != len(source_ids):
            raise ValueError("categories repeat a source id")
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "source_ids", source_ids)

    @property
    def class_count(self) -> int:
        return len(self.names)

    def model_index(self, source_id: int) -> int:
        try:
            return self.source_ids.index(_exact_int(source_id, "category source id"))
        except ValueError as exc:
            raise ValueError(f"source category {source_id!r} is not selected") from exc

    def to_json(self) -> dict[str, Any]:
        return {
            "names": list(self.names),
            "source_ids": list(self.source_ids),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "CategoryMap":
        if not isinstance(payload, Mapping) or set(payload) != {"names", "source_ids"}:
            raise ValueError("category map must hold exactly names and source_ids")
        names, source_ids = payload["names"], payload["source_ids"]
        if not isinstance(names, (list, tuple)) or not isinstance(source_ids, (list, tuple)):
            raise ValueError("category names and source ids must be sequences")
        return cls(tuple(names), tuple(source_ids))


@dataclass(frozen=True)
class DetectionRow:
    """One selected image and its original-space COCO annotations."""

    image_key: str
    image_ref: str
    path: "PathType | None"
    width: int
    height: int
    image_sha256: str
    image_snapshot: "FileSnapshot | None"
    coco_image_id: int
    annotations: tuple[Mapping[str, object], ...]
    identity: Mapping[str, object]

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("image dimensions must be positive")
        if not str(self.image_key).strip() or not str(self.image_ref).strip():
            raise ValueError("image key and reference must be nonempty")


@dataclass(frozen=True)
class DetectionSelection:
    rows: tuple[DetectionRow, ...]
    categories: CategoryMap
    identity: Mapping[str, object]
    protected_paths: tuple[Path, ...] = ()


@dataclass(frozen=True)
class DetectionTarget:
    """View-space targets: normalized cxcywh positives and xyxy ignores."""

    boxes: "Tensor[T,4]"
    labels: "Tensor[T]"
    ignore_boxes: "Tensor[I,4]"
    annotation_ids: tuple[int, ...]


@dataclass(frozen=True)
class DetectionBatch:
    rows: tuple[DetectionRow, ...]
    levels: "tuple[tuple[Any,...],...]"
    targets: "tuple[DetectionTarget,...] | None"


@dataclass(frozen=True)
class BranchOutput:
    logits: "Tensor[B,Q,C]"
    boxes: "Tensor[B,Q,4]"
    active: "Tensor[B,Q]"


@dataclass(frozen=True)
class DetectorOutput:
    one_to_one: tuple[BranchOutput, ...]
    one_to_many: tuple[BranchOutput, ...]
    proposals: BranchOutput
    denoising: tuple[BranchOutput, ...]
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class DetectionPrediction:
    image_key: str
    boxes_xywh: np.ndarray
    scores: np.ndarray
    class_indices: np.ndarray
    order: tuple[tuple[int, int, int], ...]
    clipped: np.ndarray

    def __post_init__(self) -> None:
        boxes = np.asarray(self.boxes_xywh, dtype=np.float32)
        scores = np.asarray(self.scores, dtype=np.float32)
        classes = np.asarray(self.class_indices, dtype=np.int64)
        clipped = np.asarray(self.clipped, dtype=bool)
        if boxes.shape == (0,):
            boxes = boxes.reshape(0, 4)
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError("prediction boxes must have shape (N, 4)")
        count = boxes.shape[0]
        if scores.shape != (count,) or classes.shape != (count,) or clipped.shape != (count,):
            raise ValueError("prediction arrays must align")
        if len(self.order) != count:
            raise ValueError("prediction order must align")
        object.__setattr__(self, "boxes_xywh", boxes)
        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "class_indices", classes)
        object.__setattr__(self, "clipped", clipped)


@dataclass(frozen=True)
class FitResult:
    head_path: Path
    latest_path: Path
    best_epoch: int
    stop_reason: str = "horizon"


@dataclass(frozen=True)
class EvaluationResult:
    metrics: Mapping[str, float | None]
    files: tuple[Path, ...]


__all__ = [
    "BranchOutput",
    "CategoryMap",
    "DetectionBatch",
    "DetectionPrediction",
    "DetectionRow",
    "DetectionSelection",
    "DetectionTarget",
    "DetectorOutput",
    "EvaluationResult",
    "FitResult",
]
