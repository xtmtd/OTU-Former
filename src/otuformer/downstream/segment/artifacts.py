"""Verified prediction products: lossless masks, support, RLE regions and CSV.

A product is an inseparable pair of a mask PNG and its prediction support: a
pixel stored as 0 is predicted background only where support is true. The writer
publishes each image through temporary owned files and commits its index row only
after every artifact closed successfully, so a failed image never looks complete.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from .records import ClassSchema, ImagePrediction, MaskObject

__all__ = [
    "PRODUCT_FORMAT",
    "PredictionProduct",
    "PredictionWriter",
    "open_predictions",
    "write_prediction",
]

PRODUCT_FORMAT = "segment-prediction-product-v1"
SUPPORT_RULE_VERSION = "segment-prediction-support-v1"
MANIFEST = "prediction_manifest.json"
CLASS_MAP = "class_map.json"
PER_IMAGE = "per_image.csv"
OBJECTS = "objects.csv"
MASKS_DIR = "masks"
REGIONS_DIR = "regions"
PROVENANCE = "run_provenance.json"
_OBJECT_COLUMNS = {
    "xywh": ["bbox_x", "bbox_y", "bbox_w", "bbox_h"],
    "xyxy": ["bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1"],
}


def _key_id(image_key: str) -> str:
    return hashlib.sha256(image_key.encode("utf-8")).hexdigest()[:24]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _json(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")


def encode_support(support: np.ndarray) -> dict[str, Any]:
    """Compressed RLE, or an explicit ``full_canvas`` for all-true support."""
    support = np.asarray(support)
    if support.ndim != 2 or support.dtype is not np.dtype(bool):
        raise ValueError("support must be a Boolean 2-D array")
    height, width = support.shape
    if support.all():
        return {
            "kind": "full_canvas",
            "width": int(width),
            "height": int(height),
            "rule_version": SUPPORT_RULE_VERSION,
        }
    from ...data.masks import require_pycocotools

    mask_utils = require_pycocotools()
    packed = mask_utils.encode(np.asfortranarray(support.astype(np.uint8)))
    return {
        "kind": "rle",
        "size": [int(height), int(width)],
        "counts": packed["counts"].decode("ascii"),
        "rule_version": SUPPORT_RULE_VERSION,
    }


def decode_support(payload: Mapping[str, Any]) -> np.ndarray:
    if payload.get("rule_version") != SUPPORT_RULE_VERSION:
        raise ValueError(
            f"unsupported prediction support rule {payload.get('rule_version')!r}"
        )
    if payload.get("kind") == "full_canvas":
        height, width = int(payload["height"]), int(payload["width"])
        return np.ones((height, width), dtype=bool)
    if payload.get("kind") != "rle":
        raise ValueError(f"unknown prediction support kind {payload.get('kind')!r}")
    from ...data.masks import require_pycocotools

    mask_utils = require_pycocotools()
    counts = payload["counts"].encode("ascii")
    decoded = mask_utils.decode(
        {"size": [int(payload["size"][0]), int(payload["size"][1])], "counts": counts}
    )
    return np.asarray(decoded, dtype=bool)


def _encode_png(labels: np.ndarray, encoding: str) -> bytes:
    from PIL import Image

    dtype = np.uint8 if encoding == "uint8" else np.uint16
    if labels.max(initial=0) > np.iinfo(dtype).max:
        raise ValueError(
            f"label ids exceed the {encoding} PNG capacity; the committed class "
            "schema must already have refused this"
        )
    buffer = io.BytesIO()
    Image.fromarray(labels.astype(dtype)).save(buffer, format="PNG")
    return buffer.getvalue()


def write_prediction(
    root: Path,
    prediction: ImagePrediction,
    *,
    schema: ClassSchema,
    rgb: np.ndarray | None = None,
    output_bbox_format: str = "xywh",
    save_object_crops: bool = False,
    save_masked_image: bool = False,
    save_overlay: bool = False,
) -> Mapping[str, Any]:
    """Write one image's mask/support/regions and optional RGB exports."""
    root = Path(root)
    key_id = _key_id(prediction.image_key)
    mask_path = root / MASKS_DIR / f"{key_id}.png"
    support_path = root / MASKS_DIR / f"{key_id}.support.json"
    regions_path = root / REGIONS_DIR / f"{key_id}.json"
    if output_bbox_format not in _OBJECT_COLUMNS:
        raise ValueError("output_bbox_format must be xywh or xyxy")
    labels = np.asarray(prediction.labels)
    support = np.asarray(prediction.support)
    if labels.shape != support.shape:
        raise ValueError("prediction labels and support disagree")
    if int(labels[~support].max(initial=0)) != 0:
        raise ValueError("unsupported prediction pixels must carry storage fill 0")
    if labels.max(initial=0) >= schema.class_count:
        raise ValueError("prediction ids exceed the committed class schema")
    _atomic_write(mask_path, _encode_png(labels, schema.encoding))
    support_payload = encode_support(support)
    _atomic_write(support_path, _json(support_payload))
    regions = {
        "image_key": prediction.image_key,
        "class_map": schema.to_json(),
        "objects": [
            {
                "object_id": obj.object_id,
                "class_id": int(obj.class_id),
                "cls": schema.name_for(int(obj.class_id)),
                "bbox": [int(value) for value in obj.bbox_xywh],
                "area": int(obj.area),
                "score": float(obj.score),
                "score_basis": obj.score_basis,
                "segmentation": dict(obj.mask_rle),
            }
            for obj in prediction.objects
        ],
    }
    _atomic_write(regions_path, _json(regions))
    exports = _exports(
        root,
        prediction,
        key_id=key_id,
        rgb=rgb,
        save_object_crops=save_object_crops,
        save_masked_image=save_masked_image,
        save_overlay=save_overlay,
    )
    return {
        "image_key": prediction.image_key,
        "key_id": key_id,
        "mask_path": mask_path.relative_to(root).as_posix(),
        "support_path": support_path.relative_to(root).as_posix(),
        "regions_path": regions_path.relative_to(root).as_posix(),
        "mask_sha256": _sha256(mask_path),
        "support_sha256": _sha256(support_path),
        "regions_sha256": _sha256(regions_path),
        "support_kind": support_payload["kind"],
        "region_count": len(prediction.objects),
        "exports": exports,
    }


def _exports(
    root: Path,
    prediction: ImagePrediction,
    *,
    key_id: str,
    rgb: np.ndarray | None,
    save_object_crops: bool,
    save_masked_image: bool,
    save_overlay: bool,
) -> dict[str, Any]:
    from .visualization import render_crops, render_masked_image, render_overlay

    exports: dict[str, Any] = {"crops": [], "masked_image": None, "overlay": None}
    if not (save_object_crops or save_masked_image or save_overlay):
        return exports
    if rgb is None:
        raise ValueError(
            "RGB exports need the original image pixels; none were supplied"
        )
    if save_object_crops:
        exports["crops"] = render_crops(
            root / "exports" / "crops", prediction, rgb, key_id=key_id
        )
    if save_masked_image:
        path = root / "exports" / "masked" / f"{key_id}.png"
        render_masked_image(path, prediction, rgb)
        exports["masked_image"] = path.relative_to(root).as_posix()
    if save_overlay:
        path = root / "exports" / "overlay" / f"{key_id}.png"
        render_overlay(path, prediction, rgb)
        exports["overlay"] = path.relative_to(root).as_posix()
    return exports


class PredictionWriter:
    """Incremental, verifiable prediction-product writer."""

    def __init__(
        self,
        root: Path,
        *,
        task: str,
        schema: ClassSchema,
        provenance: Mapping[str, Any],
        output_bbox_format: str = "xywh",
        requested_keys: Iterable[str] = (),
        images: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        if task not in ("discovery", "semantic"):
            raise ValueError(f"unknown prediction task {task!r}")
        if output_bbox_format not in _OBJECT_COLUMNS:
            raise ValueError("output_bbox_format must be xywh or xyxy")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.task = task
        self.schema = schema
        self.provenance = dict(provenance)
        self.output_bbox_format = output_bbox_format
        self.requested_keys = tuple(requested_keys)
        self.images = {key: dict(value) for key, value in (images or {}).items()}
        self.rows: dict[str, dict[str, Any]] = {}
        self.objects: list[dict[str, Any]] = []
        _atomic_write(self.root / CLASS_MAP, _json(schema.to_json()))

    def add(self, prediction: ImagePrediction) -> dict[str, Any]:
        if prediction.image_key in self.rows:
            raise ValueError(f"{prediction.image_key!r} is already published")
        written = write_prediction(
            self.root,
            prediction,
            schema=self.schema,
            output_bbox_format=self.output_bbox_format,
        )
        identity = self.images.get(prediction.image_key, {})
        row = {
            "image_key": prediction.image_key,
            "status": "success",
            "width": int(identity.get("width", prediction.labels.shape[1])),
            "height": int(identity.get("height", prediction.labels.shape[0])),
            "image_sha256": str(identity.get("image_sha256", "")),
            **{
                key: written[key]
                for key in (
                    "key_id",
                    "mask_path",
                    "support_path",
                    "regions_path",
                    "mask_sha256",
                    "support_sha256",
                    "regions_sha256",
                    "support_kind",
                    "region_count",
                )
            },
            "error": "",
        }
        self.rows[prediction.image_key] = row
        for obj in prediction.objects:
            self.objects.append(_object_row(prediction.image_key, obj, self.schema))
        return row

    def finalize(
        self,
        *,
        status: str,
        failures: Mapping[str, Iterable[str]] | None = None,
    ) -> Mapping[str, Any]:
        if status not in ("complete", "partial"):
            raise ValueError("final prediction status must be complete or partial")
        failures = {key: tuple(value) for key, value in (failures or {}).items()}
        for key, codes in failures.items():
            self.rows[key] = {
                "image_key": key,
                "status": "failed",
                "error": ",".join(str(code) for code in codes),
                "key_id": "",
                "mask_path": "",
                "support_path": "",
                "regions_path": "",
                "mask_sha256": "",
                "support_sha256": "",
                "regions_sha256": "",
                "support_kind": "",
                "region_count": 0,
                "width": 0,
                "height": 0,
                "image_sha256": "",
            }
        ordered = [
            self.rows[key]
            for key in (self.requested_keys or tuple(self.rows))
            if key in self.rows
        ]
        _write_per_image(self.root / PER_IMAGE, ordered)
        _write_objects(self.root / OBJECTS, self.objects, self.output_bbox_format, self.rows)
        retry = [key for key in self.requested_keys if key in failures]
        if retry:
            temporary = self.root / "retry.csv"
            with temporary.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["image"])
                for key in retry:
                    writer.writerow([key])
        manifest = {
            "format": PRODUCT_FORMAT,
            "task": self.task,
            "status": status,
            "support_rule_version": SUPPORT_RULE_VERSION,
            "class_map": dict(self.schema.to_json()),
            "output_bbox_format": self.output_bbox_format,
            "provenance": {
                **self.provenance,
                "class_map_sha256": _sha256(self.root / CLASS_MAP),
            },
            "requested_keys": list(self.requested_keys),
            "failures": {key: list(codes) for key, codes in failures.items()},
            "retry": retry,
            "images": ordered,
            "objects_sha256": _sha256(self.root / OBJECTS),
            "per_image_sha256": _sha256(self.root / PER_IMAGE),
        }
        _atomic_write(self.root / MANIFEST, _json(manifest))
        return manifest


def _object_row(
    image_key: str, obj: MaskObject, schema: ClassSchema
) -> dict[str, Any]:
    x, y, width, height = obj.bbox_xywh
    return {
        "image_key": image_key,
        "object_id": obj.object_id,
        "class_id": int(obj.class_id),
        "class_name": schema.name_for(int(obj.class_id)),
        "bbox_x": int(x),
        "bbox_y": int(y),
        "bbox_w": int(width),
        "bbox_h": int(height),
        "bbox_x0": int(x),
        "bbox_y0": int(y),
        "bbox_x1": int(x) + int(width),
        "bbox_y1": int(y) + int(height),
        "area": int(obj.area),
        "score": float(obj.score),
        "score_basis": obj.score_basis,
        "crop_path": None,
        "offset_x": None,
        "offset_y": None,
    }


def _write_per_image(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "image_key",
        "status",
        "width",
        "height",
        "mask_path",
        "mask_sha256",
        "support_path",
        "support_sha256",
        "support_kind",
        "regions_path",
        "regions_sha256",
        "region_count",
        "error",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    _atomic_write(path, buffer.getvalue().encode("utf-8"))


def _write_objects(
    path: Path,
    objects: list[dict[str, Any]],
    output_bbox_format: str,
    rows: Mapping[str, Mapping[str, Any]],
) -> None:
    bbox_columns = _OBJECT_COLUMNS[output_bbox_format]
    columns = [
        "image_key",
        "object_id",
        "class_id",
        "class_name",
        *bbox_columns,
        "area",
        "score",
        "score_basis",
        "offset_x",
        "offset_y",
        "crop_path",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for entry in objects:
        writer.writerow({column: entry.get(column) for column in columns})
    _atomic_write(path, buffer.getvalue().encode("utf-8"))


@dataclass(frozen=True)
class PredictionProduct:
    root: Path
    manifest: Mapping[str, Any]
    schema: ClassSchema
    index: Mapping[str, Mapping[str, Any]]

    @property
    def task(self) -> str:
        return str(self.manifest["task"])

    @property
    def status(self) -> str:
        return str(self.manifest["status"])

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(
            row["image_key"] for row in self.index.values() if row.get("status") == "success"
        )

    def protection_paths(self) -> tuple[Path, ...]:
        return (self.root.resolve(),)

    def read(self, image_key: str) -> ImagePrediction:
        row = self.index.get(str(image_key))
        if row is None or row.get("status") != "success":
            raise ValueError(f"{image_key!r} has no successful prediction")
        mask_path = self.root / row["mask_path"]
        support_path = self.root / row["support_path"]
        regions_path = self.root / row["regions_path"]
        for path, expected in (
            (mask_path, row["mask_sha256"]),
            (support_path, row["support_sha256"]),
            (regions_path, row["regions_sha256"]),
        ):
            if not path.is_file() or _sha256(path) != expected:
                raise ValueError(
                    f"prediction artifact {path.name} of {image_key!r} does not "
                    "match the committed digest; edited products are not evaluated"
                )
        from PIL import Image

        encoding = self.schema.encoding
        with Image.open(mask_path) as image:
            labels = np.asarray(image)
        if labels.dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
            raise ValueError("prediction PNG must hold 8- or 16-bit integer ids")
        support = decode_support(json.loads(support_path.read_text(encoding="utf-8")))
        if support.shape != labels.shape:
            raise ValueError(
                f"support {support.shape} and PNG {labels.shape} disagree for "
                f"{image_key!r}"
            )
        if int(labels[~support].max(initial=0)) != 0:
            raise ValueError("unsupported pixels must carry storage fill 0")
        regions = json.loads(regions_path.read_text(encoding="utf-8"))
        objects = tuple(
            MaskObject(
                object_id=str(item["object_id"]),
                class_id=int(item["class_id"]),
                mask_rle=dict(item["segmentation"]),
                bbox_xywh=tuple(int(value) for value in item["bbox"]),
                area=int(item["area"]),
                score=float(item["score"]),
                score_basis=str(item["score_basis"]),
            )
            for item in regions.get("objects", [])
        )
        _ = encoding
        return ImagePrediction(
            image_key=image_key,
            labels=labels.astype(np.int32),
            support=support,
            objects=objects,
            diagnostics={"support_kind": row["support_kind"]},
        )

    def require_full_support(self, image_key: str) -> None:
        """Refuse a mask-only handoff for a product with partial support."""
        row = self.index.get(str(image_key))
        if row is None or row.get("status") != "success":
            raise ValueError(f"{image_key!r} has no successful prediction")
        if row.get("support_kind") != "full_canvas":
            raise ValueError(
                f"{image_key!r} has partial prediction support; a PNG-only consumer "
                "must consume the published support or decline the handoff"
            )


def open_predictions(root: Path, *, expected_task: str | None = None) -> PredictionProduct:
    """Open and verify a finalized prediction product."""
    root = Path(root)
    manifest_path = root / MANIFEST
    if not manifest_path.is_file():
        raise ValueError(f"not a finalized prediction product: {manifest_path} is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != PRODUCT_FORMAT:
        raise ValueError("unsupported prediction product format")
    if expected_task is not None and manifest.get("task") != expected_task:
        raise ValueError(
            f"prediction product task {manifest.get('task')!r} is not {expected_task!r}"
        )
    schema = ClassSchema.from_json(manifest["class_map"])
    for name, expected in (
        (CLASS_MAP, manifest["provenance"]["class_map_sha256"]),
        (OBJECTS, manifest["objects_sha256"]),
        (PER_IMAGE, manifest["per_image_sha256"]),
    ):
        path = root / name
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"prediction product {name} does not match its digest")
    index: dict[str, Mapping[str, Any]] = {}
    for row in manifest["images"]:
        key = row["image_key"]
        if key in index:
            raise ValueError(f"prediction product repeats {key!r}")
        if row.get("status") == "success" and not str(row.get("mask_path", "")).startswith(
            MASKS_DIR + "/"
        ):
            raise ValueError(f"prediction row {key!r} points outside {MASKS_DIR}/")
        index[key] = row
    return PredictionProduct(
        root=root.resolve(), manifest=manifest, schema=schema, index=index
    )


def write_product_manifest(root: Path, manifest: Mapping[str, Any]) -> None:
    _atomic_write(Path(root) / MANIFEST, _json(dict(manifest)))
