"""Small records shared by every downstream-segment task.

Import-light on purpose: the CLI help, selection validation and pure metrics
must not pull in a model. Tensors and geometry traces appear only as type
annotations of records that the fitting/prediction tasks construct.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch

    from ..vision.geometry import GeometryTrace
    from ..data.records import FileSnapshot

CLASS_ENCODINGS = ("uint8", "uint16")
#: Highest output id each PNG encoding can represent losslessly.
ENCODING_CAPACITY = {"uint8": 255, "uint16": 65535}


@dataclass(frozen=True)
class ClassSchema:
    """Contiguous output ids: background 0, then foreground names in order.

    ``source_ids`` are the COCO category ids the names were resolved from and
    align with ``names``; they are never used as pixel values. The committed
    explicit mapping is what lets a prediction product be scored offline.
    """

    names: tuple[str, ...]
    source_ids: tuple[int, ...]
    encoding: str

    def __post_init__(self) -> None:
        names = tuple(str(name) for name in self.names)
        source_ids = tuple(int(value) for value in self.source_ids)
        if len(names) != len(source_ids):
            raise ValueError("class schema names and source ids must align")
        if len(set(names)) != len(names):
            raise ValueError("class schema repeats a category name")
        if self.encoding not in CLASS_ENCODINGS:
            raise ValueError(f"unknown class encoding {self.encoding!r}")
        if self.class_count - 1 > ENCODING_CAPACITY[self.encoding]:
            raise ValueError(
                f"{len(names)} class(es) do not fit {self.encoding} output ids"
            )
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "source_ids", source_ids)

    @classmethod
    def build(cls, names: tuple[str, ...], source_ids: tuple[int, ...]) -> "ClassSchema":
        """Derive the lossless encoding from the class count."""
        count = len(names)
        if count > ENCODING_CAPACITY["uint16"]:
            raise ValueError(
                f"{count} foreground classes cannot be encoded in one PNG; "
                "split the selection instead of wrapping pixel values"
            )
        encoding = "uint8" if count <= ENCODING_CAPACITY["uint8"] else "uint16"
        return cls(names=tuple(names), source_ids=tuple(source_ids), encoding=encoding)

    @property
    def class_count(self) -> int:
        """Total output ids including background."""
        return len(self.names) + 1

    def name_for(self, output_id: int) -> str:
        if output_id == 0:
            return "background"
        return self.names[int(output_id) - 1]

    def to_json(self) -> dict[str, Any]:
        return {
            "names": list(self.names),
            "source_ids": [int(value) for value in self.source_ids],
            "encoding": self.encoding,
            "background_id": 0,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "ClassSchema":
        required = {"names", "source_ids", "encoding"}
        if not isinstance(payload, Mapping) or not required <= set(payload):
            raise ValueError("class schema must hold names, source_ids and encoding")
        names = payload["names"]
        source_ids = payload["source_ids"]
        if not isinstance(names, (list, tuple)) or not isinstance(
            source_ids, (list, tuple)
        ):
            raise ValueError("class schema names/source_ids must be sequences")
        for value in source_ids:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("class schema source ids must be integers")
        return cls(
            names=tuple(str(name) for name in names),
            source_ids=tuple(int(value) for value in source_ids),
            encoding=str(payload["encoding"]),
        )


def category_ids(schema: ClassSchema, categories: tuple[str, ...] = ()) -> tuple[int, ...]:
    """Resolve exact foreground names in saved schema order without renumbering."""
    unknown = set(categories) - set(schema.names)
    if unknown:
        raise ValueError(f"unknown categories: {sorted(unknown)}; expected names from {schema.names}")
    selected = set(categories or schema.names)
    return tuple(index for index, name in enumerate(schema.names, 1) if name in selected)


@dataclass(frozen=True)
class SegmentRow:
    """One selected source image and its original-space truth inputs."""

    image_key: str
    width: int
    height: int
    image_sha256: str
    image_snapshot: "FileSnapshot | None"
    metadata: Mapping[str, str]
    annotations: tuple[dict[str, Any], ...]
    void_snapshot: "FileSnapshot | None" = None


@dataclass(frozen=True)
class SegmentSelection:
    rows: tuple[SegmentRow, ...]
    schema: ClassSchema
    identity: Mapping[str, object]
    protected_paths: tuple[Path, ...] = ()


@dataclass(frozen=True)
class PredictionInventory:
    """Every requested prediction identity, before any decoding happens."""

    requested_keys: tuple[str, ...]
    rows: tuple[SegmentRow, ...]
    failures: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    protected_paths: tuple[Path, ...] = ()


@dataclass(frozen=True)
class SemanticTruth:
    """Original-space truth: contiguous ids, eligibility instead of a void id."""

    labels: np.ndarray
    eligible: np.ndarray
    instances: tuple[dict[str, Any], ...]
    identity: str = ""

    def __post_init__(self) -> None:
        labels = np.asarray(self.labels)
        eligible = np.asarray(self.eligible)
        if labels.ndim != 2 or eligible.shape != labels.shape:
            raise ValueError("semantic truth labels and eligibility must be 2-D and equal")
        if eligible.dtype is not np.dtype(bool):
            raise ValueError("semantic truth eligibility must be Boolean")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "eligible", eligible)


@dataclass(frozen=True)
class ViewRequest:
    """One image view to prepare: a source rectangle plus optional augmentation."""

    row: SegmentRow
    source_rect: tuple[int, int, int, int] | None = None
    augmentation: str = "none"
    augmentation_seed: int | None = None


@dataclass(frozen=True)
class PreparedSegmentView:
    """The exact view handed to the encoder and replayed on every target."""

    image_key: str
    rgb: "torch.Tensor"
    trace: "GeometryTrace"
    coverage: "torch.Tensor"
    conservative_valid: "torch.Tensor"
    source_rect: tuple[int, int, int, int]


@dataclass(frozen=True)
class SegmentGrid:
    """One frozen feature grid with the evidence needed to reconstruct it."""

    image_key: str
    descriptors: "torch.Tensor"
    trace: "GeometryTrace"
    coverage: "torch.Tensor"
    conservative_valid: "torch.Tensor"
    identity: Mapping[str, object] = field(default_factory=dict)
    layer_descriptors: "tuple[torch.Tensor, ...] | None" = None


def segment_grid_inputs(
    grid: SegmentGrid, *, device: "torch.device | None" = None
) -> "tuple[torch.Tensor, ...]":
    """Return ordered per-source CHW tensors without detaching gradients."""
    sources = (
        tuple(grid.layer_descriptors)
        if grid.layer_descriptors is not None
        else (grid.descriptors,)
    )
    if device is None:
        return sources
    return tuple(tensor.to(device) for tensor in sources)


@dataclass(frozen=True)
class Reconstruction:
    """Query-space reconstruction: values, support and the geometric weight D.

    ``weight`` is the coverage-weighted interpolation denominator, not a model
    confidence; unsupported queries carry storage fill zero without an invalid
    division ever being evaluated.
    """

    values: "torch.Tensor"
    support: "torch.Tensor"
    weight: "torch.Tensor"


@dataclass(frozen=True)
class MaskObject:
    object_id: str
    class_id: int
    mask_rle: Mapping[str, object]
    bbox_xywh: tuple[int, int, int, int]
    area: int
    score: float
    score_basis: str


@dataclass(frozen=True)
class ImagePrediction:
    image_key: str
    labels: np.ndarray
    support: np.ndarray
    objects: tuple[MaskObject, ...] = ()
    diagnostics: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        labels = np.asarray(self.labels)
        support = np.asarray(self.support)
        if labels.ndim != 2 or support.shape != labels.shape:
            raise ValueError("prediction labels and support must be 2-D and equal")
        if support.dtype is not np.dtype(bool):
            raise ValueError("prediction support must be Boolean")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "support", support)


@dataclass(frozen=True)
class RunOutcome:
    status: str
    exit_code: int
    record: Mapping[str, object] = field(default_factory=dict)
