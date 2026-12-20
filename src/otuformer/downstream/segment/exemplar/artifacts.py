"""Task-owned exemplar prediction product schema, writer and reader."""

from __future__ import annotations

import hashlib
import json
import math
import os
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .inputs import ExemplarRequest

__all__ = [
    "PRODUCT_TASK_TYPE",
    "PRODUCT_SCHEMA_VERSION",
    "PRODUCT_ARTIFACT_VERSION",
    "ExemplarComponent",
    "ExemplarPrediction",
    "ExemplarProduct",
    "build_exemplar_manifest",
    "build_components",
    "write_record_files",
    "finalize_exemplar_product",
    "write_exemplar_product",
    "open_exemplar_product",
    "read_record_row",
    "product_manifest_sha256",
    "write_exemplar_coco_exports",
    "record_row_json",
]

PRODUCT_TASK_TYPE = "exemplar"
PRODUCT_SCHEMA_VERSION = "otuformer.segment.exemplar.v1"
PRODUCT_ARTIFACT_VERSION = 1
_PREDICTIONS = "predictions"
_LABELS = "predictions/labels"
_SUPPORT = "predictions/support"
_MANIFEST_REQUIRED = frozenset(
    {
        "task_type",
        "schema_version",
        "artifact_version",
        "source",
        "feature_identity",
        "feature_recipe",
        "concept",
        "dataset_id",
        "species_condition",
        "references",
        "reference_manifest",
        "condition",
        "feature_view",
        "method",
        "basis",
        "rank_selection",
        "component_export",
        "counts_declaration",
        "output_settings",
        "provenance",
    }
)
_ROW_REQUIRED = frozenset(
    {
        "image_key",
        "width",
        "height",
        "mask_path",
        "support_path",
        "status",
        "score",
        "score_basis",
        "components",
    }
)
_COMPONENT_REQUIRED = frozenset(
    {
        "component_id",
        "rle",
        "bbox_xywh",
        "area",
        "score",
        "rank",
        "score_basis",
    }
)


def _json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("exemplar product metadata must contain finite JSON values") from exc


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("exemplar product metadata must be finite")
        return value
    raise ValueError(f"value of type {type(value).__name__} is not JSON-serializable")


def _atomic_write(path: Path, data: bytes) -> None:
    from ...batch_resume import atomic_bytes

    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_bytes(path, data)


def _stem(image_key: str) -> str:
    relative = Path(image_key)
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or "\\" in image_key
        or not image_key
        or any(not part for part in image_key.split("/"))
    ):
        raise ValueError("image_key must be a safe relative path")
    return relative.with_suffix("").as_posix()


def _validate_stems(keys: Iterable[str]) -> dict[str, str]:
    stems: dict[str, str] = {}
    for key in keys:
        stem = unicodedata.normalize("NFC", _stem(key)).casefold()
        if stem in stems:
            raise ValueError(
                f"artifact name collision: {stems[stem]!r} and {key!r} share {stem!r}"
            )
        stems[stem] = key
    return stems


def _decode_png(path: Path, *, what: str) -> np.ndarray:
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as opened:
            opened.load()
            array = np.asarray(opened)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"cannot read {what} {path}: {exc}") from exc
    if array.ndim != 2:
        raise ValueError(f"{what} must be a single-channel PNG")
    return array


def _encode_png(array: np.ndarray) -> bytes:
    import io
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8), mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def _rle_encode(mask: np.ndarray) -> dict[str, Any]:
    from ....data.masks import require_pycocotools

    mask_utils = require_pycocotools()
    encoded = mask_utils.encode(np.asfortranarray(np.asarray(mask, dtype=np.uint8)))
    counts = encoded["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": str(counts)}


def _rle_decode(rle: Mapping[str, Any], *, width: int, height: int) -> np.ndarray:
    from ....data.masks import require_pycocotools

    if not isinstance(rle, Mapping):
        raise ValueError("component rle must be a mapping")
    keys = set(rle)
    if not {"size", "counts"} <= keys:
        raise ValueError("component rle needs size and counts")
    size = rle.get("size")
    if (
        not isinstance(size, (list, tuple))
        or len(size) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) for value in size)
    ):
        raise ValueError("component rle size must be two integers")
    if (int(size[0]), int(size[1])) != (int(height), int(width)):
        raise ValueError("component rle size disagrees with image dimensions")
    counts = rle.get("counts")
    if not isinstance(counts, str):
        raise ValueError("component rle counts must be text")
    mask_utils = require_pycocotools()
    from ....data.masks import quiet_pycocotools_decode

    with quiet_pycocotools_decode():
        decoded = mask_utils.decode(
            {"size": [int(size[0]), int(size[1])], "counts": counts.encode("ascii")}
        )
    return np.asarray(decoded, dtype=bool)


@dataclass(frozen=True)
class ExemplarComponent:
    component_id: str
    rle: Mapping[str, Any]
    bbox_xywh: tuple[int, int, int, int]
    area: int
    score: float | None
    rank: int | None
    score_basis: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.component_id, str) or not self.component_id:
            raise ValueError("component_id must be non-empty text")
        if not isinstance(self.rle, Mapping):
            raise ValueError("component rle must be a mapping")
        object.__setattr__(self, "rle", dict(_json_safe(self.rle)))
        bbox = self.bbox_xywh
        if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
            raise ValueError("bbox_xywh must have four integers")
        cleaned = []
        for value in bbox:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("bbox_xywh entries must be integers")
            cleaned.append(int(value))
        if cleaned[2] < 0 or cleaned[3] < 0:
            raise ValueError("bbox_xywh extent must be nonnegative")
        object.__setattr__(self, "bbox_xywh", tuple(cleaned))
        if isinstance(self.area, bool) or not isinstance(self.area, int) or self.area < 0:
            raise ValueError("component area must be a nonnegative integer")
        if self.score is not None:
            if isinstance(self.score, bool) or not isinstance(self.score, (int, float)) or not math.isfinite(float(self.score)):
                raise ValueError("component score must be finite or null")
            object.__setattr__(self, "score", float(self.score))
        if self.rank is not None:
            if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank <= 0:
                raise ValueError("component rank must be a positive integer or null")
        if self.score_basis is not None and not isinstance(self.score_basis, str):
            raise ValueError("component score_basis must be text or null")
        if self.score is None and self.rank is not None:
            raise ValueError("null-score components cannot have a rank")

    def to_json(self) -> dict[str, Any]:
        return {
            "component_id": self.component_id,
            "rle": dict(self.rle),
            "bbox_xywh": list(self.bbox_xywh),
            "area": int(self.area),
            "score": None if self.score is None else float(self.score),
            "rank": None if self.rank is None else int(self.rank),
            "score_basis": self.score_basis,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "ExemplarComponent":
        if not isinstance(payload, Mapping) or not _COMPONENT_REQUIRED <= set(payload):
            raise ValueError("exemplar component is missing required fields")
        return cls(
            component_id=payload["component_id"],
            rle=payload["rle"],
            bbox_xywh=tuple(payload["bbox_xywh"]) if isinstance(payload["bbox_xywh"], (list, tuple)) else payload["bbox_xywh"],
            area=payload["area"],
            score=payload["score"],
            rank=payload["rank"],
            score_basis=payload["score_basis"],
        )


@dataclass(frozen=True)
class ExemplarPrediction:
    image_key: str
    width: int
    height: int
    prediction: Any  # ImagePrediction
    status: str
    score: float | None
    score_basis: str | None
    components: tuple[ExemplarComponent, ...]
    mask_path: str
    support_path: str
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    reference_results: tuple[Mapping[str, Any], ...] = ()
    exports: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExemplarProduct:
    root: Path
    manifest: Mapping[str, Any]
    records: Mapping[str, ExemplarPrediction]
    requested_keys: tuple[str, ...]
    manifest_sha256: str

    @property
    def image_keys(self) -> tuple[str, ...]:
        return self.requested_keys

    def __getitem__(self, key: str) -> ExemplarPrediction:
        return self.records[key]


def product_manifest_sha256(root: Path) -> str:
    manifest_path = Path(root) / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("exemplar product has no manifest.json")
    return hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def _require_relative_path(
    root: Path, value: Any, *, directory: str, key: str
) -> Path:
    text = str(value or "")
    if not text:
        raise ValueError(f"prediction row {key!r} has an empty artifact path")
    relative = Path(text)
    if relative.is_absolute() or ".." in relative.parts or "\\" in text:
        raise ValueError(f"prediction row {key!r} names an escaping artifact path {text!r}")
    if not text.startswith(directory + "/"):
        raise ValueError(f"prediction row {key!r} path {text!r} is outside {directory}/")
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"prediction artifact {text!r} traverses a symlink")
    candidate = (root / relative).resolve(strict=False)
    base = (root / directory).resolve()
    if root.resolve() not in base.parents or (candidate != base and base not in candidate.parents):
        raise ValueError(f"prediction artifact {text!r} resolves outside {directory}/")
    return root / relative


def _label_and_support_paths(image_key: str) -> tuple[str, str]:
    if Path(image_key).suffix:
        name = _stem(image_key)
    else:
        name = _stem(image_key)
    label = f"{_LABELS}/{name}.png"
    support = f"{_SUPPORT}/{name}.png"
    return label, support


def record_row_json(
    record: Any,
    *,
    mask_path: str,
    support_path: str,
    components: Sequence[ExemplarComponent],
    reference_results: Sequence[Mapping[str, Any]] = (),
    diagnostics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return _json_safe(
        {
            "image_key": str(record.image_key),
            "width": int(record.width),
            "height": int(record.height),
            "mask_path": mask_path,
            "support_path": support_path,
            "status": str(record.status),
            "score": record.score,
            "score_basis": record.score_basis,
            "components": [component.to_json() for component in components],
            "diagnostics": {} if diagnostics is None else diagnostics,
            "reference_results": [dict(item) for item in reference_results],
        }
    )


def build_components(
    labels: np.ndarray,
    *,
    connectivity: int,
    score: float | None,
    score_basis: str | None,
    fallback: bool = False,
    component_clusters: Sequence[Mapping[str, Any]] = (),
) -> tuple[ExemplarComponent, ...]:
    labels = np.asarray(labels)
    if labels.ndim != 2 or labels.dtype not in (np.dtype(np.uint8), np.dtype(bool)):
        raise ValueError("labels must be a 2-D uint8/bool mask")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    mask = labels.astype(bool)
    if not bool(mask.any()):
        return ()
    from scipy.ndimage import label as label_components

    structure = (
        np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
        if connectivity == 4
        else np.ones((3, 3), dtype=np.int8)
    )
    component_map, count = label_components(mask, structure=structure)
    base_components: list[tuple[str, bool, np.ndarray, dict[str, Any], tuple[int, int, int, int], int]] = []
    for index in range(1, int(count) + 1):
        component_mask = component_map == index
        if not bool(component_mask.any()):
            continue
        ys, xs = np.nonzero(component_mask)
        x0, y0 = int(xs.min()), int(ys.min())
        x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
        bbox = (x0, y0, x1 - x0, y1 - y0)
        area = int(component_mask.sum())
        component_id = f"component-{index:04d}"
        rle = _rle_encode(component_mask)
        base_components.append((component_id, component_mask, rle, bbox, area))
        # stored tuple type ordering: normalize to dict later
    entries = []
    clusters = list(component_clusters or ())
    for component_id, component_mask, rle, bbox, area in base_components:
        if fallback or score is None:
            entries.append(
                ExemplarComponent(
                    component_id=component_id,
                    rle=rle,
                    bbox_xywh=bbox,
                    area=area,
                    score=None,
                    rank=None,
                    score_basis="candidate-support-fallback",
                )
            )
            continue
        contributing = []
        for contribution in clusters:
            cluster_mask = contribution.get("mask")
            if cluster_mask is None:
                continue
            if bool(np.asarray(cluster_mask, dtype=bool).shape != mask.shape):
                continue
            if bool((np.asarray(cluster_mask, dtype=bool) & component_mask).any()):
                contributing.append(float(contribution["score"]))
        if contributing:
            entries.append(
                ExemplarComponent(
                    component_id=component_id,
                    rle=rle,
                    bbox_xywh=bbox,
                    area=area,
                    score=max(contributing),
                    rank=None,
                    score_basis="max-accepted-cluster-combined",
                )
            )
        else:
            entries.append(
                ExemplarComponent(
                    component_id=component_id,
                    rle=rle,
                    bbox_xywh=bbox,
                    area=area,
                    score=None,
                    rank=None,
                    score_basis="candidate-support-fallback",
                )
            )
    scored = [entry for entry in entries if entry.score is not None]
    fallback_entries = [entry for entry in entries if entry.score is None]
    scored.sort(key=lambda entry: (-float(entry.score or 0.0), entry.component_id))
    ordered: list[ExemplarComponent] = []
    for rank, entry in enumerate(scored, 1):
        ordered.append(
            ExemplarComponent(
                component_id=entry.component_id,
                rle=entry.rle,
                bbox_xywh=entry.bbox_xywh,
                area=entry.area,
                score=entry.score,
                rank=rank,
                score_basis=entry.score_basis,
            )
        )
    fallback_entries.sort(key=lambda entry: entry.component_id)
    ordered.extend(fallback_entries)
    return tuple(ordered)


def _encode_labels(labels: np.ndarray) -> bytes:
    array = np.asarray(labels)
    if array.ndim != 2 or not np.isin(array, (0, 1)).all():
        raise ValueError("exemplar mask labels must hold 0/1 values")
    return _encode_png(array.astype(np.uint8))


def _encode_support(support: np.ndarray) -> bytes:
    array = np.asarray(support)
    if array.ndim != 2 or array.dtype is not np.dtype(bool):
        raise ValueError("exemplar support must be a Boolean 2-D array")
    return _encode_png(array.astype(np.uint8) * 255)


def _render_exports(
    root: Path,
    record: Any,
    labels: np.ndarray,
    support: np.ndarray,
    components: Sequence[ExemplarComponent],
    rgb: np.ndarray | None,
    *,
    save_object_crops: str,
    megaregion_distance_px: float,
    save_masked_image: str,
    save_overlay: str,
) -> tuple[dict[str, Any], list[Path]]:
    stem = _stem(record.image_key)
    outputs: list[Path] = []
    exports: dict[str, Any] = {
        "crops": [],
        "masked_image": None,
        "overlay": None,
    }
    if save_object_crops not in ("none", "separate", "sheet", "megacrops"):
        raise ValueError("save_object_crops must be none, separate, sheet or megacrops")
    if save_masked_image not in ("none", "black", "binary", "color"):
        raise ValueError("save_masked_image mode is invalid")
    if save_overlay not in ("none", "color", "color-fill", "monochrome"):
        raise ValueError("save_overlay mode is invalid")
    needs_rgb = (
        save_object_crops != "none"
        or save_overlay != "none"
        or save_masked_image == "black"
    )
    if needs_rgb and rgb is None:
        raise ValueError(
            "RGB exports need the original image pixels; none were supplied"
        )
    if rgb is not None:
        rgb_array = np.asarray(rgb)
        if rgb_array.shape[:2] != labels.shape or rgb_array.ndim != 3 or rgb_array.shape[2] < 3:
            raise ValueError("RGB export pixels disagree with prediction dimensions")
        if rgb_array.dtype != np.uint8:
            rgb_array = np.clip(rgb_array, 0, 255).astype(np.uint8)
        rgb_array = np.ascontiguousarray(rgb_array[..., :3])
    else:
        rgb_array = None
    from PIL import Image

    prediction = None
    if save_masked_image != "none" or save_overlay != "none" or save_object_crops != "none":
        from ..records import ImagePrediction

        prediction = ImagePrediction(
            image_key=record.image_key,
            labels=labels,
            support=support,
            objects=(),
            diagnostics={},
        )
    if save_object_crops != "none" and components:
        assert rgb_array is not None
        decoded = []
        for component in components:
            mask = _rle_decode(component.rle, width=int(labels.shape[1]), height=int(labels.shape[0]))
            ys, xs = np.nonzero(mask)
            if not bool(ys.size):
                continue
            x0, y0 = int(xs.min()), int(ys.min())
            x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
            decoded.append((component, mask, (x0, y0, x1, y1)))
        if save_object_crops == "separate":
            for component, mask, bbox in decoded:
                x0, y0, x1, y1 = bbox
                path = root / _PREDICTIONS / "crops" / f"{stem}-{component.component_id}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                rgba = np.dstack(
                    [
                        rgb_array[y0:y1, x0:x1],
                        (mask[y0:y1, x0:x1].astype(np.uint8) * 255),
                    ]
                )
                Image.fromarray(rgba, mode="RGBA").save(path)
                outputs.append(path)
                exports["crops"].append(
                    {
                        "component_id": component.component_id,
                        "path": path.relative_to(root).as_posix(),
                        "offset_x": x0,
                        "offset_y": y0,
                        "width": x1 - x0,
                        "height": y1 - y0,
                    }
                )
        else:
            groups: list[list[tuple[ExemplarComponent, np.ndarray, tuple[int, int, int, int]]]] = []
            if save_object_crops == "sheet":
                groups = [list(decoded)] if decoded else []
            else:
                parent = list(range(len(decoded)))

                def find(index: int) -> int:
                    while parent[index] != index:
                        parent[index] = parent[parent[index]]
                        index = parent[index]
                    return index

                def union(a: int, b: int) -> None:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)

                for i in range(len(decoded)):
                    ai = decoded[i][2]
                    for j in range(i + 1, len(decoded)):
                        bj = decoded[j][2]
                        gap_x = max(0, ai[0] - bj[2], bj[0] - ai[2])
                        gap_y = max(0, ai[1] - bj[3], bj[1] - ai[3])
                        if float((gap_x * gap_x + gap_y * gap_y) ** 0.5) <= float(megaregion_distance_px):
                            union(i, j)
                by_root: dict[int, list[tuple[ExemplarComponent, np.ndarray, tuple[int, int, int, int]]]] = {}
                for index, item in enumerate(decoded):
                    by_root.setdefault(find(index), []).append(item)
                groups = [by_root[key] for key in sorted(by_root)]
            for number, group in enumerate(groups, 1):
                x0 = min(item[2][0] for item in group)
                y0 = min(item[2][1] for item in group)
                x1 = max(item[2][2] for item in group)
                y1 = max(item[2][3] for item in group)
                union_mask = np.zeros(labels.shape, dtype=bool)
                for item in group:
                    union_mask |= item[1]
                suffix = "" if save_object_crops == "sheet" else f"-megaregion-{number:04d}"
                path = root / _PREDICTIONS / "crops" / f"{stem}{suffix}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                rgba = np.dstack(
                    [
                        rgb_array[y0:y1, x0:x1],
                        (union_mask[y0:y1, x0:x1].astype(np.uint8) * 255),
                    ]
                )
                Image.fromarray(rgba, mode="RGBA").save(path)
                outputs.append(path)
                for component, _mask, bbox in group:
                    item: dict[str, Any] = {
                        "component_id": component.component_id,
                        "path": path.relative_to(root).as_posix(),
                        "offset_x": x0,
                        "offset_y": y0,
                        "sheet_bbox_xywh": [
                            bbox[0] - x0,
                            bbox[1] - y0,
                            bbox[2] - bbox[0],
                            bbox[3] - bbox[1],
                        ],
                    }
                    if save_object_crops == "megacrops":
                        item["megaregion_id"] = f"megaregion-{number:04d}"
                    exports["crops"].append(item)
    if save_masked_image != "none":
        from ..visualization import render_masked_image

        path = root / _PREDICTIONS / "masked" / f"{stem}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        assert prediction is not None
        render_masked_image(path, prediction, rgb_array, mode=save_masked_image)
        outputs.append(path)
        exports["masked_image"] = path.relative_to(root).as_posix()
    if save_overlay != "none":
        assert prediction is not None and rgb_array is not None
        from PIL import ImageDraw
        from scipy.ndimage import binary_dilation, binary_erosion

        from ..visualization import _class_color

        base = rgb_array.astype(np.float32)
        color = np.asarray(_class_color(1), dtype=np.float32)
        if save_overlay == "color-fill":
            alpha = np.float32(0.45)
            base[labels > 0] = base[labels > 0] * (1.0 - alpha) + color * alpha
        shown = Image.fromarray(np.clip(np.rint(base), 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(shown)
        for component in components:
            mask = _rle_decode(component.rle, width=int(labels.shape[1]), height=int(labels.shape[0]))
            if not bool(mask.any()):
                continue
            outline = mask & ~binary_erosion(mask, border_value=0)
            rows, columns = np.nonzero(outline)
            line_color = (0, 0, 0) if save_overlay == "monochrome" else tuple(int(v) for v in color)
            if save_overlay == "monochrome":
                outer = binary_dilation(outline) & ~outline
                outer_rows, outer_columns = np.nonzero(outer)
                for row, column in zip(outer_rows.tolist(), outer_columns.tolist()):
                    draw.point((column, row), fill=(255, 255, 255))
            for row, column in zip(rows.tolist(), columns.tolist()):
                draw.point((column, row), fill=line_color)
            x, y, _w, _h = component.bbox_xywh
            draw.text((int(x) + 2, int(y) + 1), component.component_id, fill=line_color)
        path = root / _PREDICTIONS / "overlay" / f"{stem}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        shown.save(path)
        outputs.append(path)
        exports["overlay"] = path.relative_to(root).as_posix()
    return exports, outputs


def write_record_files(
    root: Path,
    record: Any,
    *,
    export_components: bool,
    connectivity: int,
    rgb: np.ndarray | None = None,
    save_object_crops: str = "none",
    megaregion_distance_px: float = 5.0,
    save_masked_image: str = "none",
    save_overlay: str = "none",
) -> tuple[dict[str, Any], tuple[ExemplarComponent, ...], list[Path]]:
    root = Path(root)
    labels = np.asarray(record.labels)
    support = np.asarray(record.support)
    if labels.shape != (int(record.height), int(record.width)):
        raise ValueError("record labels shape disagrees with dimensions")
    if support.shape != labels.shape or support.dtype is not np.dtype(bool):
        raise ValueError("record support must match labels and be Boolean")
    if record.status == "not_found":
        if bool(labels.any()) or not bool(support.all()) or record.score is not None or record.score_basis is not None:
            raise ValueError("not_found record must have empty labels, full support and null score")
    elif record.status == "found":
        if not bool(labels.any()):
            raise ValueError("found record needs a non-empty foreground mask")
    else:
        raise ValueError("record status must be found or not_found")
    mask_relative, support_relative = _label_and_support_paths(record.image_key)
    mask_path = _require_relative_path(root, mask_relative, directory=_LABELS, key=record.image_key)
    support_path = _require_relative_path(root, support_relative, directory=_SUPPORT, key=record.image_key)
    components = (
        build_components(
            labels,
            connectivity=connectivity,
            score=record.score,
            score_basis=record.score_basis,
            fallback=bool(record.diagnostics.get("fallback"))
            or (record.score is None and record.score_basis == "candidate-support-fallback"),
            component_clusters=getattr(record, "component_clusters", ()),
        )
        if export_components and record.status == "found"
        else ()
    )
    mask_bytes = _encode_labels(labels)
    support_bytes = _encode_support(support)
    _atomic_write(mask_path, mask_bytes)
    _atomic_write(support_path, support_bytes)
    reference_masks = tuple(getattr(record, "reference_masks", ()) or ())
    persisted_refs: list[dict[str, Any]] = []
    reference_files: list[Path] = []
    stem = _stem(record.image_key)
    for index, item in enumerate(reference_masks, 1):
        if not isinstance(item, Mapping):
            raise ValueError("reference result masks must be mappings")
        reference_id = item.get("reference_id")
        if not isinstance(reference_id, str) or not reference_id:
            raise ValueError("reference result needs a non-empty reference_id")
        status = item.get("status")
        if status not in ("found", "not_found"):
            raise ValueError("reference result status must be found or not_found")
        ref_labels = np.asarray(item.get("mask"), dtype=bool)
        if ref_labels.shape != labels.shape:
            raise ValueError("reference result mask shape disagrees with row dimensions")
        score = item.get("score")
        if score is not None:
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                raise ValueError("reference result score must be finite or null")
            score = float(score)
        basis = item.get("score_basis")
        if basis is not None and not isinstance(basis, str):
            raise ValueError("reference result score_basis must be text or null")
        if status == "not_found":
            if bool(ref_labels.any()) or score is not None or basis is not None:
                raise ValueError("not_found reference result must have an empty mask and null score/basis")
        else:
            if not bool(ref_labels.any()):
                raise ValueError("found reference result must have a non-empty mask")
            if basis is None:
                raise ValueError("found reference result needs a score_basis")
            if basis == "max-accepted-cluster-combined" and score is None:
                raise ValueError("max-accepted-cluster-combined reference result needs a score")
            if basis == "candidate-support-fallback" and score is not None:
                raise ValueError("candidate-support-fallback reference result score must be null")
        ref_path = root / _PREDICTIONS / "reference_results" / f"{stem}-reference-{index:04d}.png"
        _atomic_write(ref_path, _encode_labels(ref_labels.astype(np.uint8)))
        reference_files.append(ref_path)
        persisted_refs.append(
            {
                "reference_id": reference_id,
                "status": status,
                "score": score,
                "score_basis": basis,
                "mask_path": ref_path.relative_to(root).as_posix(),
                "support": "full_canvas",
            }
        )
    row = record_row_json(
        record,
        mask_path=mask_relative,
        support_path=support_relative,
        components=components,
        reference_results=persisted_refs,
        diagnostics=getattr(record, "diagnostics", {}),
    )
    render_components = components
    if (
        not render_components
        and record.status == "found"
        and (save_object_crops != "none" or save_overlay != "none")
    ):
        render_components = build_components(
            labels,
            connectivity=connectivity,
            score=record.score,
            score_basis=record.score_basis,
            fallback=bool(record.diagnostics.get("fallback"))
            or (record.score is None and record.score_basis == "candidate-support-fallback"),
            component_clusters=getattr(record, "component_clusters", ()),
        )
    exports, export_files = _render_exports(
        root,
        record,
        labels,
        support,
        render_components,
        rgb,
        save_object_crops=save_object_crops,
        megaregion_distance_px=megaregion_distance_px,
        save_masked_image=save_masked_image,
        save_overlay=save_overlay,
    )
    row["exports"] = exports
    return row, components, [mask_path, support_path, *reference_files, *export_files]


def build_exemplar_manifest(
    request: ExemplarRequest,
    *,
    resolution: Mapping[str, Any],
    implementation_identity: Mapping[str, Any],
) -> dict[str, Any]:
    if request.manifest is None or request.condition is None:
        raise ValueError("inference request is missing manifest or condition")
    manifest = request.manifest
    method = dict(resolution.get("method") or {})
    if not {"name", "official", "extension"} <= set(method):
        if request.fusion_mode == "score":
            method = {
                "name": "otuformer-arithmetic-mean-score-fusion",
                "official": False,
                "extension": True,
            }
        else:
            method = {
                "name": "insid3-style-prototype-averaging",
                "official": True,
                "extension": False,
            }
    method.setdefault("implementation_version", str(implementation_identity.get("version", "exemplar-v1")))
    return _json_safe(
        {
            "task_type": PRODUCT_TASK_TYPE,
            "schema_version": PRODUCT_SCHEMA_VERSION,
            "artifact_version": PRODUCT_ARTIFACT_VERSION,
            "source": {
                "checkpoint_sha256": request.checkpoint_sha256,
                "spatial_input": None if request.spatial_input is None else str(request.spatial_input),
                "basis_artifact": None if request.basis_artifact is None else str(request.basis_artifact),
                "basis_artifact_sha256": request.basis_sha256,
                "save_basis": None if request.save_basis is None else str(request.save_basis),
            },
            "feature_identity": resolution.get("feature_identity", {}),
            "feature_recipe": resolution.get("feature_recipe", {}),
            "concept": manifest.concept,
            "dataset_id": manifest.dataset_id,
            "species_condition": manifest.species_condition,
            "references": manifest.identity()["references"],
            "reference_manifest": {
                "path": str(manifest.path),
                "sha256": manifest.sha256,
                "identity_digest": manifest.identity_digest,
            },
            "condition": request.condition.to_json(),
            "feature_view": request.feature_view,
            "method": method,
            "basis": resolution.get("basis"),
            "rank_selection": resolution.get("rank_selection"),
            "component_export": {
                "enabled": bool(request.export_components),
                "connectivity": int(request.connectivity),
            },
            "counts_declaration": (
                None
                if request.counts_reference is None
                else {
                    "column": request.counts_reference,
                    "semantics": request.counts_reference_semantics,
                }
            ),
            "output_settings": {
                "coco_representation": request.coco_representation,
                "coco_mask_format": request.coco_mask_format,
                "save_object_crops": request.save_object_crops,
                "megaregion_distance_px": float(request.megaregion_distance_px),
                "save_masked_image": request.save_masked_image,
                "save_overlay": request.save_overlay,
                "output_bbox_format": request.output_bbox_format,
            },
            "provenance": {
                "implementation_identity": implementation_identity,
                "removed_invalid_references": resolution.get(
                    "removed_invalid_references", []
                ),
                "reference_ids": resolution.get("reference_ids", []),
                "excluded_calibration_image_ids": resolution.get(
                    "excluded_calibration_image_ids", []
                ),
                "binding": resolution.get("binding"),
            },
        }
    )


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    lines = [_json_bytes(row) for row in rows]
    _atomic_write(path, b"\n".join(lines) + (b"\n" if lines else b""))


def finalize_exemplar_product(
    root: Path,
    manifest: Mapping[str, Any],
    ordered_rows: Sequence[Mapping[str, Any]],
) -> ExemplarProduct:
    root = Path(root)
    _validate_product_manifest(manifest)
    keys = [row["image_key"] for row in ordered_rows]
    _validate_stems(keys)
    if len(set(keys)) != len(keys):
        raise ValueError("exemplar product repeats an image_key")
    _atomic_write(root / "manifest.json", _json_bytes(manifest))
    _write_jsonl(root / _PREDICTIONS / "predictions.jsonl", ordered_rows)
    return open_exemplar_product(root)


def write_exemplar_product(
    root: Path,
    manifest: Mapping[str, Any],
    records: Sequence[Any],
    *,
    export_components: bool | None = None,
    connectivity: int | None = None,
) -> ExemplarProduct:
    root = Path(root)
    _validate_product_manifest(manifest)
    export = (
        bool(manifest["component_export"]["enabled"])
        if export_components is None
        else bool(export_components)
    )
    conn = (
        int(manifest["component_export"]["connectivity"])
        if connectivity is None
        else int(connectivity)
    )
    rows = []
    for record in records:
        row, _components, _files = write_record_files(
            root, record, export_components=export, connectivity=conn
        )
        rows.append(row)
    product = finalize_exemplar_product(root, manifest, rows)
    write_exemplar_coco_exports(root, manifest, product)
    return product


def _validate_product_manifest(manifest: Mapping[str, Any]) -> None:
    if not isinstance(manifest, Mapping):
        raise ValueError("exemplar manifest must be a mapping")
    missing = _MANIFEST_REQUIRED - set(manifest)
    if missing:
        raise ValueError(f"exemplar manifest is missing required field(s): {sorted(missing)}")
    if manifest.get("task_type") != PRODUCT_TASK_TYPE:
        raise ValueError(f"exemplar product task_type must be {PRODUCT_TASK_TYPE!r}")
    if manifest.get("schema_version") != PRODUCT_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported exemplar product schema_version {manifest.get('schema_version')!r}"
        )
    if manifest.get("artifact_version") != PRODUCT_ARTIFACT_VERSION:
        raise ValueError(
            f"unsupported exemplar product artifact_version {manifest.get('artifact_version')!r}"
        )
    if not isinstance(manifest.get("references"), list):
        raise ValueError("exemplar manifest references must be a list")
    condition = manifest.get("condition")
    if not isinstance(condition, Mapping) or set(condition) != {
        "support_type",
        "reference_mode",
        "fusion_mode",
    }:
        raise ValueError("exemplar manifest condition is malformed")
    method = manifest.get("method")
    if not isinstance(method, Mapping):
        raise ValueError("exemplar manifest method is malformed")
    for name in ("name", "implementation_version"):
        if not isinstance(method.get(name), str) or not method.get(name):
            raise ValueError(f"exemplar manifest method {name} is missing")
    if not isinstance(method.get("official"), bool) or not isinstance(method.get("extension"), bool):
        raise ValueError("exemplar manifest method official/extension flags must be Boolean")
    if method["official"] == method["extension"]:
        raise ValueError("exemplar manifest method must be exactly one of official or extension")
    export = manifest.get("component_export")
    if not isinstance(export, Mapping) or not isinstance(export.get("enabled"), bool):
        raise ValueError("exemplar manifest component_export is malformed")
    if export.get("connectivity") not in (4, 8):
        raise ValueError("exemplar manifest component_export connectivity must be 4 or 8")
    declaration = manifest.get("counts_declaration")
    if declaration is not None:
        if not isinstance(declaration, Mapping) or set(declaration) != {"column", "semantics"}:
            raise ValueError("exemplar manifest counts_declaration is malformed")
        if not isinstance(declaration.get("column"), str) or not declaration["column"]:
            raise ValueError("exemplar manifest counts_declaration column is missing")
        if declaration.get("semantics") != "candidate-components":
            raise ValueError("exemplar manifest counts_declaration semantics is unsupported")
        if not export["enabled"]:
            raise ValueError("counts_declaration requires component export")
    if manifest.get("feature_view") not in ("raw", "debiased"):
        raise ValueError("exemplar manifest feature_view is unsupported")


def _validate_export_file(
    root: Path,
    value: Any,
    *,
    directory: str,
    key: str,
    what: str,
    expected_size: tuple[int, int] | None = None,
) -> tuple[str, Path, tuple[int, int]]:
    if not isinstance(value, str) or not value:
        raise ValueError(f"prediction row {key!r} {what} path must be non-empty text")
    path = _require_relative_path(root, value, directory=directory, key=key)
    if not path.is_file() or path.is_symlink():
        raise ValueError(
            f"prediction row {key!r} declared {what} is missing: {value}"
        )
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as opened:
            opened.load()
            size = (int(opened.size[0]), int(opened.size[1]))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(
            f"prediction row {key!r} declared {what} is unreadable: {value}"
        ) from exc
    if expected_size is not None and size != (int(expected_size[0]), int(expected_size[1])):
        raise ValueError(
            f"prediction row {key!r} {what} dimensions {size} disagree with the prediction"
        )
    return (value, path, size)


def _validate_reference_results(
    root: Path, row: Mapping[str, Any], key: str, width: int, height: int
) -> tuple[dict[str, Any], ...]:
    if "reference_results" not in row:
        return ()
    values = row.get("reference_results")
    if not isinstance(values, list):
        raise ValueError(f"prediction row {key!r} reference_results must be a list")
    normalized = []
    seen = set()
    for entry in values:
        if not isinstance(entry, Mapping):
            raise ValueError(f"prediction row {key!r} reference_results entries must be mappings")
        required = {"reference_id", "status", "score", "score_basis", "mask_path", "support"}
        if not required <= set(entry):
            raise ValueError(f"prediction row {key!r} reference result is missing required fields")
        reference_id = entry.get("reference_id")
        if not isinstance(reference_id, str) or not reference_id or reference_id in seen:
            raise ValueError(f"prediction row {key!r} reference result has an invalid reference_id")
        seen.add(reference_id)
        status = entry.get("status")
        if status not in ("found", "not_found"):
            raise ValueError(f"prediction row {key!r} reference status is invalid")
        score = entry.get("score")
        if score is not None:
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                raise ValueError(f"prediction row {key!r} reference score must be finite or null")
            score = float(score)
        basis = entry.get("score_basis")
        if basis is not None and not isinstance(basis, str):
            raise ValueError(f"prediction row {key!r} reference score_basis must be text or null")
        if entry.get("support") != "full_canvas":
            raise ValueError(f"prediction row {key!r} reference result must carry full support")
        mask_path = _require_relative_path(
            root,
            entry.get("mask_path"),
            directory="predictions/reference_results",
            key=key,
        )
        if not mask_path.is_file() or mask_path.is_symlink():
            raise ValueError(f"prediction row {key!r} reference mask is missing")
        labels = _decode_png(mask_path, what="reference result mask")
        if labels.shape != (height, width) or not np.isin(labels, (0, 1)).all():
            raise ValueError(f"prediction row {key!r} reference mask is invalid")
        foreground = labels.astype(bool)
        if status == "not_found":
            if bool(foreground.any()) or score is not None or basis is not None:
                raise ValueError(f"not_found reference result {reference_id!r} is inconsistent")
        else:
            if not bool(foreground.any()):
                raise ValueError(f"found reference result {reference_id!r} has an empty mask")
            if basis is None:
                raise ValueError(f"found reference result {reference_id!r} needs a score_basis")
            if basis == "max-accepted-cluster-combined" and score is None:
                raise ValueError(f"reference result {reference_id!r} lacks its score")
            if basis == "candidate-support-fallback" and score is not None:
                raise ValueError(f"reference result {reference_id!r} fallback score must be null")
        normalized.append(
            {
                "reference_id": reference_id,
                "status": status,
                "score": score,
                "score_basis": basis,
                "mask_path": str(entry.get("mask_path")),
                "support": "full_canvas",
            }
        )
    return tuple(normalized)


def _validate_exports(
    root: Path,
    row: Mapping[str, Any],
    key: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    if "exports" not in row:
        return {"crops": [], "masked_image": None, "overlay": None}
    exports = row.get("exports")
    if not isinstance(exports, Mapping):
        raise ValueError(f"prediction row {key!r} exports must be a mapping")
    if set(exports) != {"crops", "masked_image", "overlay"}:
        raise ValueError(f"prediction row {key!r} exports is malformed")
    crops = exports.get("crops")
    if not isinstance(crops, list):
        raise ValueError(f"prediction row {key!r} export crops must be a list")
    normalized_crops = []
    seen_ids = set()
    for entry in crops:
        if not isinstance(entry, Mapping):
            raise ValueError(f"prediction row {key!r} crop export entries must be mappings")
        component_id = entry.get("component_id")
        if not isinstance(component_id, str) or not component_id or component_id in seen_ids:
            raise ValueError(f"prediction row {key!r} crop export has an invalid component_id")
        seen_ids.add(component_id)
        relative, path, size = _validate_export_file(
            root,
            entry.get("path"),
            directory="predictions/crops",
            key=key,
            what="crop export",
        )
        for name in ("offset_x", "offset_y"):
            value = entry.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"prediction row {key!r} crop export {name} is invalid")
        if "width" in entry or "height" in entry:
            w, h = entry.get("width"), entry.get("height")
            if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in (w, h)):
                raise ValueError(f"prediction row {key!r} crop export dimensions are invalid")
            if size != (int(w), int(h)):
                raise ValueError(f"prediction row {key!r} crop export dimensions disagree")
        if "sheet_bbox_xywh" in entry:
            bbox = entry["sheet_bbox_xywh"]
            if (
                not isinstance(bbox, (list, tuple))
                or len(bbox) != 4
                or any(isinstance(v, bool) or not isinstance(v, int) for v in bbox)
            ):
                raise ValueError(f"prediction row {key!r} crop sheet bbox is invalid")
        normalized_crops.append(dict(entry))
    masked = exports.get("masked_image")
    if masked is not None:
        _validate_export_file(
            root,
            masked,
            directory="predictions/masked",
            key=key,
            what="masked image export",
            expected_size=(width, height),
        )
    overlay = exports.get("overlay")
    if overlay is not None:
        _validate_export_file(
            root,
            overlay,
            directory="predictions/overlay",
            key=key,
            what="overlay export",
            expected_size=(width, height),
        )
    return {"crops": normalized_crops, "masked_image": masked, "overlay": overlay}


def _decode_row(
    root: Path, row: Mapping[str, Any]
) -> ExemplarPrediction:
    from ..records import ImagePrediction

    if not isinstance(row, Mapping):
        raise ValueError("exemplar prediction row must be a mapping")
    missing = _ROW_REQUIRED - set(row)
    if missing:
        raise ValueError(f"exemplar prediction row is missing field(s): {sorted(missing)}")
    key = row["image_key"]
    if not isinstance(key, str) or not key:
        raise ValueError("prediction row image_key must be non-empty text")
    width, height = row["width"], row["height"]
    for value, name in ((width, "width"), (height, "height")):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"prediction row {key!r} {name} must be a positive integer")
    _validate_stems([key])
    status = row["status"]
    if status not in ("found", "not_found"):
        raise ValueError(f"prediction row {key!r} status must be found or not_found")
    score = row["score"]
    if score is not None:
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
            raise ValueError(f"prediction row {key!r} score must be finite or null")
    score_basis = row["score_basis"]
    if score_basis is not None and not isinstance(score_basis, str):
        raise ValueError(f"prediction row {key!r} score_basis must be text or null")
    mask_path = _require_relative_path(root, row["mask_path"], directory=_LABELS, key=key)
    support_path = _require_relative_path(root, row["support_path"], directory=_SUPPORT, key=key)
    if not mask_path.is_file() or not support_path.is_file():
        raise ValueError(f"prediction row {key!r} is missing managed mask/support files")
    labels = _decode_png(mask_path, what="exemplar mask")
    support_array = _decode_png(support_path, what="exemplar support")
    if labels.shape != (height, width) or support_array.shape != (height, width):
        raise ValueError(f"prediction row {key!r} PNG dimensions disagree with record")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError(f"prediction row {key!r} mask must hold only 0/1 values")
    if set(np.unique(support_array).tolist()) - {0, 255}:
        raise ValueError(f"prediction row {key!r} support PNG must hold 0/255 values")
    support = support_array > 0
    foreground = labels.astype(bool)
    if status == "not_found":
        if bool(foreground.any()):
            raise ValueError(f"not_found row {key!r} has foreground pixels")
        if not bool(support.all()):
            raise ValueError(f"not_found row {key!r} must carry full support")
        if score is not None or score_basis is not None:
            raise ValueError(f"not_found row {key!r} must have null score and score_basis")
    else:
        if not bool(foreground.any()):
            raise ValueError(f"found row {key!r} has an empty foreground mask")
        if foreground.any() and bool((~support & foreground).any()):
            raise ValueError(f"prediction row {key!r} has foreground outside support")
    components_payload = row["components"]
    if not isinstance(components_payload, list):
        raise ValueError(f"prediction row {key!r} components must be a list")
    components = tuple(ExemplarComponent.from_json(item) for item in components_payload)
    if status == "not_found" and components:
        raise ValueError(f"not_found row {key!r} must not carry components")
    _validate_components(components, labels.shape, foreground)
    if score_basis == "candidate-support-fallback":
        if score is not None:
            raise ValueError(f"row {key!r} fallback score must be null")
    elif score_basis == "max-accepted-cluster-combined":
        if score is None:
            raise ValueError(f"row {key!r} accepted-cluster score is missing")
    elif score_basis is not None:
        raise ValueError(f"row {key!r} score_basis {score_basis!r} is unsupported")
    if status == "found" and score_basis is None:
        raise ValueError(f"found row {key!r} needs a score_basis")
    diagnostics = row.get("diagnostics", {})
    if not isinstance(diagnostics, Mapping):
        raise ValueError(f"prediction row {key!r} diagnostics must be a mapping")
    reference_results = _validate_reference_results(
        root, row, key, int(width), int(height)
    )
    exports = _validate_exports(root, row, key, int(width), int(height))
    prediction = ImagePrediction(
        image_key=key,
        labels=labels.astype(np.uint8),
        support=support,
        objects=(),
        diagnostics=dict(diagnostics),
    )
    return ExemplarPrediction(
        image_key=key,
        width=int(width),
        height=int(height),
        prediction=prediction,
        status=str(status),
        score=None if score is None else float(score),
        score_basis=score_basis,
        components=components,
        mask_path=str(row["mask_path"]),
        support_path=str(row["support_path"]),
        diagnostics=dict(diagnostics),
        reference_results=reference_results,
        exports=exports,
    )


def read_record_row(root: Path, row: Mapping[str, Any]) -> ExemplarPrediction:
    return _decode_row(Path(root), row)


def _validate_components(
    components: tuple[ExemplarComponent, ...], shape: tuple[int, int], foreground: np.ndarray
) -> None:
    if not components:
        return
    keys = [component.component_id for component in components]
    if len(set(keys)) != len(keys):
        raise ValueError("components repeat a component_id")
    height, width = shape
    union = np.zeros(shape, dtype=bool)
    scored = []
    unscored = []
    for index, component in enumerate(components):
        mask = _rle_decode(component.rle, width=width, height=height)
        if not bool(mask.any()):
            raise ValueError(f"component {component.component_id!r} decodes to an empty mask")
        area = int(mask.sum())
        if area != component.area:
            raise ValueError(f"component {component.component_id!r} area disagrees with its rle")
        ys, xs = np.nonzero(mask)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) - int(xs.min()) + 1, int(ys.max()) - int(ys.min()) + 1)
        if tuple(component.bbox_xywh) != bbox:
            raise ValueError(f"component {component.component_id!r} bbox disagrees with its rle")
        if bool((mask & ~foreground).any()):
            raise ValueError(f"component {component.component_id!r} lies outside foreground mask")
        union |= mask
        if component.score is None:
            unscored.append(component)
            if component.rank is not None:
                raise ValueError("unscored component cannot have a rank")
            if component.score_basis != "candidate-support-fallback":
                raise ValueError("unscored component must record candidate-support-fallback")
        else:
            scored.append((index, component))
    if not np.array_equal(union, foreground):
        raise ValueError("components do not partition the prediction foreground mask")
    # Scored components come first, descending score with stable component id ties.
    seen_unscored = False
    scored_scores = []
    for component in components:
        if component.score is None:
            seen_unscored = True
        else:
            if seen_unscored:
                raise ValueError("scored components must precede unscored components")
            scored_scores.append((-float(component.score), component.component_id))
    if scored_scores != sorted(scored_scores):
        raise ValueError("scored components are not ordered by descending score and id")
    expected_ranks = list(range(1, len(scored_scores) + 1))
    actual_ranks = [component.rank for component in components if component.score is not None]
    if actual_ranks != expected_ranks:
        raise ValueError("scored component ranks must be consecutive one-based values")
    fallback_ids = [component.component_id for component in unscored]
    if fallback_ids != sorted(fallback_ids):
        raise ValueError("unscored components must follow stable component order")


def write_exemplar_coco_exports(
    root: Path, manifest: Mapping[str, Any], product: ExemplarProduct
) -> list[Path]:
    """Write additive COCO instance exports under predictions/coco/."""
    root = Path(root)
    settings = manifest.get("output_settings") or {}
    representation = str(settings.get("coco_representation") or "both")
    mask_format = str(settings.get("coco_mask_format") or "rle")
    if representation not in ("merged", "components", "both"):
        raise ValueError("invalid coco_representation")
    if mask_format not in ("rle", "polygon", "both"):
        raise ValueError("invalid coco_mask_format")
    from ....data.coco_export import (
        CocoExportError,
        build_coco_document,
        encode_polygon_mask,
        encode_rle_mask,
        mask_bbox_area,
        write_coco_document,
    )
    from ....data.masks import decode_instance_mask

    images = []
    merged_annotations = []
    component_annotations = []
    for index, key in enumerate(product.requested_keys, 1):
        record = product.records[key]
        images.append(
            {
                "id": index,
                "file_name": key,
                "width": int(record.width),
                "height": int(record.height),
            }
        )
        if record.status != "found":
            continue
        labels = np.asarray(record.prediction.labels, dtype=np.uint8)
        mask = labels > 0
        if bool(mask.any()):
            rle = encode_rle_mask(mask)
            bbox, area = mask_bbox_area(mask)
            annotation: dict[str, Any] = {
                "image_id": index,
                "category_id": 1,
                "segmentation": rle,
                "bbox": [int(value) for value in bbox],
                "area": int(area),
                "iscrowd": 0,
            }
            if record.score is not None:
                annotation["score"] = float(record.score)
                annotation["score_basis"] = record.score_basis
            merged_annotations.append(annotation)
        for component in record.components:
            annotation = {
                "image_id": index,
                "category_id": 1,
                "segmentation": dict(component.rle),
                "bbox": [int(value) for value in component.bbox_xywh],
                "area": int(component.area),
                "iscrowd": 0,
                "component_id": component.component_id,
            }
            if component.score is not None:
                annotation["score"] = float(component.score)
                annotation["score_basis"] = component.score_basis
            if component.rank is not None:
                annotation["rank"] = int(component.rank)
            component_annotations.append(annotation)
    categories = [
        {"id": 1, "name": str(manifest.get("concept") or "exemplar"), "supercategory": "exemplar"}
    ]
    selected_representations = {
        "both": ("merged", "components"),
        "merged": ("merged",),
        "components": ("components",),
    }[representation]
    selected_formats = {
        "rle": ("rle",),
        "polygon": ("polygon",),
        "both": ("rle", "polygon"),
    }[mask_format]
    filenames = {
        ("merged", "rle"): "coco_instances.merged.json",
        ("components", "rle"): "coco_instances.components.json",
        ("merged", "polygon"): "coco_instances.merged.polygon.json",
        ("components", "polygon"): "coco_instances.components.polygon.json",
    }
    written: list[Path] = []
    for name in selected_representations:
        source = merged_annotations if name == "merged" else component_annotations
        for file_format in selected_formats:
            annotations: list[dict[str, Any]] = []
            for annotation in source:
                if file_format == "rle":
                    annotations.append(dict(annotation))
                    continue
                width = int(images[int(annotation["image_id"]) - 1]["width"])
                height = int(images[int(annotation["image_id"]) - 1]["height"])
                mask = decode_instance_mask(
                    {"segmentation": annotation["segmentation"]},
                    width,
                    height,
                ).astype(bool)
                polygons, filled = encode_polygon_mask(mask)
                converted = {
                    **annotation,
                    "segmentation": polygons,
                }
                if filled:
                    filled_mask = decode_instance_mask(
                        {"segmentation": polygons}, width, height
                    ).astype(bool)
                    bbox, area = mask_bbox_area(filled_mask)
                    converted.update(
                        {
                            "bbox": [int(value) for value in bbox],
                            "area": int(area),
                            "polygon_fidelity": "holes_filled",
                            "filled_hole_pixels": int(filled),
                        }
                    )
                annotations.append(converted)
            ordered = [{"id": i, **annotation} for i, annotation in enumerate(annotations, 1)]
            document = build_coco_document(
                images=images,
                categories=categories,
                annotations=ordered,
                info={
                    "task_type": PRODUCT_TASK_TYPE,
                    "representation": name,
                    "mask_format": file_format,
                },
            )
            target = root / _PREDICTIONS / "coco" / filenames[(name, file_format)]
            target.parent.mkdir(parents=True, exist_ok=True)
            write_coco_document(target, document)
            written.append(target)
    return written


def open_exemplar_product(root: Path) -> ExemplarProduct:
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError(f"not a finalized exemplar product: {manifest_path} is missing")
    try:
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"exemplar manifest is malformed: {exc}") from exc
    _validate_product_manifest(manifest)
    index_path = root / _PREDICTIONS / "predictions.jsonl"
    if not index_path.is_file() or index_path.is_symlink():
        raise ValueError("exemplar product is missing predictions/predictions.jsonl")
    try:
        lines = [line for line in index_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read exemplar predictions index: {exc}") from exc
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"exemplar predictions index is malformed: {exc}") from exc
        rows.append(row)
    keys = [str(row.get("image_key")) for row in rows]
    if any(not isinstance(row, Mapping) for row in rows):
        raise ValueError("exemplar prediction rows must be JSON objects")
    _validate_stems(keys)
    if len(set(keys)) != len(keys):
        raise ValueError("exemplar predictions index repeats an image_key")
    # Reject unexpected payloads outside the managed top-level directories.
    allowed_tops = {"labels", "support", "components", "coco", "crops", "masked", "overlay", "reference_results"}
    predictions_root = root / _PREDICTIONS
    if predictions_root.exists():
        for entry in predictions_root.iterdir():
            if entry.name == "predictions.jsonl":
                continue
            if entry.name not in allowed_tops:
                raise ValueError(f"unexpected exemplar payload entry {entry.name!r}")
    records = {key: _decode_row(root, row) for key, row in zip(keys, rows)}
    if not bool(manifest["component_export"]["enabled"]):
        for record in records.values():
            if record.components:
                raise ValueError("components present while manifest component export is disabled")
    else:
        for record in records.values():
            if record.status == "found" and not record.components:
                raise ValueError(
                    f"component export enabled but found row {record.image_key!r} has no components"
                )
    condition = manifest.get("condition") or {}
    if condition.get("reference_mode") == "one-shot":
        removed_ids = {
            str(item.get("reference_id"))
            for item in ((manifest.get("provenance") or {}).get("removed_invalid_references") or [])
            if isinstance(item, Mapping)
        }
        expected_references = [
            str(entry.get("image_key"))
            for entry in manifest.get("references", [])
            if str(entry.get("image_key")) not in removed_ids
        ]
        if not expected_references:
            raise ValueError("one-shot exemplar product has no valid references")
        for record in records.values():
            actual = tuple(entry["reference_id"] for entry in record.reference_results)
            if actual != tuple(expected_references):
                raise ValueError(
                    f"one-shot prediction row {record.image_key!r} reference results do not match the manifest reference set"
                )
    else:
        for record in records.values():
            if record.reference_results:
                raise ValueError("multi-shot exemplar row must not carry one-shot reference results")
    settings = manifest.get("output_settings") or {}
    for record in records.values():
        if (
            settings.get("save_object_crops") not in (None, "none")
            and record.status == "found"
            and not record.exports.get("crops")
        ):
            raise ValueError(
                f"declared crop export is missing from row {record.image_key!r}"
            )
        if (
            settings.get("save_masked_image") not in (None, "none")
            and record.exports.get("masked_image") is None
        ):
            raise ValueError(
                f"declared masked image export is missing from row {record.image_key!r}"
            )
        if (
            settings.get("save_overlay") not in (None, "none")
            and record.exports.get("overlay") is None
        ):
            raise ValueError(
                f"declared overlay export is missing from row {record.image_key!r}"
            )
    return ExemplarProduct(
        root=root.resolve(),
        manifest=manifest,
        records=records,
        requested_keys=tuple(keys),
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
    )
