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
LABELS_DIR = "labels"
REGIONS_DIR = "regions"
PROVENANCE = "run_provenance.json"
_OBJECT_COLUMNS = {
    "xywh": ["bbox_x", "bbox_y", "bbox_w", "bbox_h"],
    "xyxy": ["bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1"],
}


def _artifact_stem(image_key: str) -> str:
    relative = Path(image_key)
    if (relative.is_absolute() or ".." in relative.parts or "\\" in image_key
            or not image_key or any(not part for part in image_key.split("/"))):
        raise ValueError("source path must be a safe relative image path")
    return relative.with_suffix("").as_posix()


def validate_artifact_names(image_keys: Iterable[str], *, save_object_crops: str = "none") -> None:
    """Refuse duplicate or file/directory output paths before any publication."""
    import unicodedata

    files: dict[str, str] = {}
    directories: set[str] = set()
    stems: dict[str, str] = {}
    for key in image_keys:
        # Portable product names must not alias on case-insensitive filesystems.
        stem = unicodedata.normalize("NFC", _artifact_stem(key)).casefold()
        if stem in stems:
            raise ValueError(f"artifact name collision: {stems[stem]!r} and {key!r} share {stem!r}")
        stems[stem] = key
        paths = [f"labels/{stem}.png", f"labels/{stem}.support.json",
                 f"regions/{stem}.json", f"masked/{stem}.png", f"overlay/{stem}.png"]
        if save_object_crops == "sheet":
            paths.append(f"crops/{stem}.png")
        for relative in paths:
            path = Path(relative)
            parents = {parent.as_posix() for parent in path.parents if parent != Path(".")}
            conflict = relative in files or relative in directories or any(parent in files for parent in parents)
            if conflict:
                raise ValueError(f"artifact name collision for {key!r}: {relative}")
            files[relative] = key
            directories.update(parents)
    # Reserve generated filenames only for the enabled crop mode.
    import re

    suffix = {"megacrops": r"megaregion-[0-9]{4,}",
              "separate": r"(?:class[0-9]+-[0-9]{4,}|candidate-[0-9]{4,})"}.get(save_object_crops)
    if suffix:
        for stem in stems:
            for index, part in enumerate((Path(stem), *Path(stem).parents)):
                if part == Path("."):
                    continue
                if index and part.suffix != ".png":
                    continue
                candidate = part.as_posix() if index == 0 else part.with_suffix("").as_posix()
                match = re.fullmatch(rf"(.+)-{suffix}", candidate)
                if match and match.group(1) in stems:
                    raise ValueError(f"artifact name collision: generated crop {part}")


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
    from ...data.masks import quiet_pycocotools_decode

    with quiet_pycocotools_decode():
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
    save_object_crops: str = "none",
    megaregion_distance_px: float = 5.0,
    save_masked_image: str = "none",
    save_overlay: str = "none",
    journal=None,
) -> Mapping[str, Any]:
    """Write one image's mask/support/regions and optional RGB exports."""
    root = Path(root)
    key_id = _key_id(prediction.image_key)
    source_name = _artifact_stem(prediction.image_key)
    mask_path = root / LABELS_DIR / f"{source_name}.png"
    support_path = root / LABELS_DIR / f"{source_name}.support.json"
    regions_path = root / REGIONS_DIR / f"{source_name}.json"
    for directory, path in ((LABELS_DIR, mask_path), (LABELS_DIR, support_path),
                            (REGIONS_DIR, regions_path)):
        _require_product_path(root, path.relative_to(root).as_posix(), directory, source_name)
    if save_object_crops not in ("none", "separate", "sheet", "megacrops"):
        raise ValueError("invalid crop mode; expected none, separate, sheet or megacrops")
    from .regions import group_regions

    groups = group_regions(prediction.objects, distance_px=megaregion_distance_px)
    megaregions = []
    for number, indices in enumerate(groups, 1):
        boxes = [prediction.objects[index].bbox_xywh for index in indices]
        x0, y0 = min(box[0] for box in boxes), min(box[1] for box in boxes)
        x1, y1 = max(x+w for x,y,w,h in boxes), max(y+h for x,y,w,h in boxes)
        megaregions.append({"megaregion_id": f"megaregion-{number:04d}",
                            "object_ids": [prediction.objects[index].object_id for index in indices],
                            "bbox": [x0, y0, x1-x0, y1-y0]})
    if save_masked_image not in ("none", "black", "binary", "color") or save_overlay not in ("none", "color", "color-fill", "monochrome"):
        raise ValueError("invalid masked image or overlay value")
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
    if save_object_crops != "none" or save_masked_image != "none" or save_overlay != "none":
        if rgb is None and (save_object_crops != "none" or save_overlay != "none" or save_masked_image == "black"):
            raise ValueError("RGB exports need the original image pixels; none were supplied")
        for enabled, directory in ((save_object_crops != "none", "crops"), (save_masked_image != "none", "masked"), (save_overlay != "none", "overlay")):
            if enabled:
                _require_product_path(root, f"{directory}/{source_name}.png", directory, source_name)
        if save_object_crops == "separate":
            for obj in prediction.objects:
                if not obj.object_id or Path(obj.object_id).name != obj.object_id or "\\" in obj.object_id:
                    raise ValueError("object ID must be a safe filename component")
                _require_product_path(root, f"crops/{source_name}-{obj.object_id}.png", "crops", source_name)
    if save_object_crops == "megacrops":
        for group in megaregions:
            _require_product_path(root, f"crops/{source_name}-{group['megaregion_id']}.png", "crops", source_name)
    _atomic_write(mask_path, _encode_png(labels, schema.encoding))
    support_payload = encode_support(support)
    _atomic_write(support_path, _json(support_payload))
    regions = {
        "image_key": prediction.image_key,
        "class_map": schema.to_json(),
        "diagnostics": dict(prediction.diagnostics),
        "megaregion_distance_px": float(megaregion_distance_px),
        "megaregions": megaregions,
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
    numeric = {
        "image_key": prediction.image_key, "status": "success", "key_id": key_id,
        "width": int(labels.shape[1]), "height": int(labels.shape[0]),
        "mask_path": mask_path.relative_to(root).as_posix(),
        "support_path": support_path.relative_to(root).as_posix(),
        "regions_path": regions_path.relative_to(root).as_posix(),
        "mask_sha256": _sha256(mask_path), "support_sha256": _sha256(support_path),
        "regions_sha256": _sha256(regions_path), "support_kind": support_payload["kind"],
        "region_count": len(prediction.objects), "megaregion_count": len(groups),
        "megaregion_distance_px": float(megaregion_distance_px),
    }
    if journal is not None:
        source_key = journal.alias_source(prediction.image_key) or prediction.image_key
        source_sha256 = journal.source_digest(source_key)
        if source_sha256 is None:
            raise ValueError("numeric prediction requires a bound source digest")
        numeric.update(source_key=source_key, source_sha256=source_sha256)
        journal.commit_unit("segment-numeric", prediction.image_key, numeric,
                            files=[mask_path, support_path, regions_path])
    exports = _exports(
        root,
        prediction,
        key_id=source_name,
        rgb=rgb,
        save_object_crops=save_object_crops,
        megaregion_distance_px=megaregion_distance_px,
        save_masked_image=save_masked_image,
        save_overlay=save_overlay,
    )
    if journal is not None:
        commit_exports(journal, root, prediction.image_key, numeric, exports)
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
        "megaregion_count": len(groups),
        "megaregion_distance_px": float(megaregion_distance_px),
        "exports": exports,
    }


def export_files(root: Path, exports: Mapping[str, Any]) -> list[Path]:
    paths = [root / exports[name] for name in ("masked_image", "overlay") if exports.get(name)]
    paths.extend(Path(item["path"]) for item in exports.get("crops", []))
    return paths


def commit_exports(journal, root, key, numeric, exports):
    old = journal.unit_value("segment-exports", key)
    files = export_files(root, exports)
    if old:
        current = {journal.relative_path(path) for path in files}
        for path in export_files(root, old["exports"]):
            relative = journal.relative_path(path)
            if relative not in current:
                managed = journal._safe_path(relative)
                product_relative = managed.relative_to(Path(root).resolve())
                if product_relative.parts[0] not in {"crops", "masked", "overlay"}:
                    raise ValueError("invalid managed export ownership")
                managed.unlink(missing_ok=True)
    value = {"generation": [numeric[k] for k in ("mask_sha256", "support_sha256", "regions_sha256")],
             "exports": dict(exports)}
    journal.commit_unit("segment-exports", key, value, files=files)
    return value


def read_saved_prediction(root: Path, item: Mapping[str, Any], *, schema: ClassSchema) -> ImagePrediction:
    for field, directory in (("mask_path", LABELS_DIR), ("support_path", LABELS_DIR), ("regions_path", REGIONS_DIR)):
        _require_product_path(root, item[field], directory, item["image_key"])
    return PredictionProduct(root, {"task": "semantic"}, schema, {item["image_key"]: item}).read(item["image_key"])


def _exports(
    root: Path,
    prediction: ImagePrediction,
    *,
    key_id: str,
    rgb: np.ndarray | None,
    save_object_crops: str,
    megaregion_distance_px: float,
    save_masked_image: str,
    save_overlay: str,
) -> dict[str, Any]:
    from .visualization import render_crops, render_masked_image, render_overlay

    exports: dict[str, Any] = {"crops": [], "masked_image": None, "overlay": None}
    if not (save_object_crops != "none" or save_masked_image != "none" or save_overlay != "none"):
        return exports
    if rgb is None and (save_object_crops != "none" or save_overlay != "none" or save_masked_image == "black"):
        raise ValueError("RGB exports need the original image pixels; none were supplied")
    if save_object_crops != "none":
        exports["crops"] = render_crops(
            root / "crops", prediction, rgb, key_id=key_id, mode=save_object_crops,
            megaregion_distance_px=megaregion_distance_px
        )
    if save_masked_image != "none":
        path = root / "masked" / f"{key_id}.png"
        render_masked_image(path, prediction, rgb, mode=save_masked_image)
        exports["masked_image"] = path.relative_to(root).as_posix()
    if save_overlay != "none":
        path = root / "overlay" / f"{key_id}.png"
        render_overlay(path, prediction, rgb, mode=save_overlay)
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
        if task not in ("discovery", "semantic", "regions"):
            raise ValueError(f"unknown prediction task {task!r}")
        if output_bbox_format not in _OBJECT_COLUMNS:
            raise ValueError("output_bbox_format must be xywh or xyxy")
        requested_keys = tuple(requested_keys)
        crop_mode = str(provenance.get("save_object_crops", "none"))
        validate_artifact_names(requested_keys, save_object_crops=crop_mode)
        self._validated_modes = {crop_mode}
        self._known_keys = set(requested_keys)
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

    def add(
        self,
        prediction: ImagePrediction,
        *,
        rgb: np.ndarray | None = None,
        output_bbox_format: str | None = None,
        save_object_crops: str = "none",
        megaregion_distance_px: float = 5.0,
        save_masked_image: str = "none",
        save_overlay: str = "none",
        journal=None,
    ) -> dict[str, Any]:
        if prediction.image_key in self.rows:
            raise ValueError(f"{prediction.image_key!r} is already published")
        if prediction.image_key not in self._known_keys or save_object_crops not in self._validated_modes:
            keys = tuple(dict.fromkeys((*self._known_keys, prediction.image_key)))
            validate_artifact_names(keys, save_object_crops=save_object_crops)
            if prediction.image_key not in self._known_keys:
                self._validated_modes.clear()
            self._known_keys.add(prediction.image_key)
            self._validated_modes.add(save_object_crops)
        written = write_prediction(
            self.root,
            prediction,
            schema=self.schema,
            rgb=rgb,
            output_bbox_format=output_bbox_format or self.output_bbox_format,
            save_object_crops=save_object_crops,
            megaregion_distance_px=megaregion_distance_px,
            save_masked_image=save_masked_image,
            save_overlay=save_overlay,
            journal=journal,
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
                    "megaregion_count",
                    "megaregion_distance_px",
                )
            },
            "error": "",
            "exports": written.get("exports") or {},
        }
        self.rows[prediction.image_key] = row
        crops = {
            item["object_id"]: item for item in (written.get("exports") or {}).get("crops", [])
        }
        for obj in prediction.objects:
            entry = _object_row(prediction.image_key, obj, self.schema)
            crop = crops.get(obj.object_id)
            if crop is not None:
                entry["crop_path"] = Path(crop["path"]).resolve().relative_to(self.root.resolve()).as_posix()
                entry["offset_x"] = int(crop["offset_x"])
                entry["offset_y"] = int(crop["offset_y"])
            self.objects.append(entry)
        return row

    def add_saved(self, image_key: str, *, numeric: Mapping[str, Any], exports: Mapping[str, Any]) -> None:
        prediction = read_saved_prediction(self.root, numeric, schema=self.schema)
        row = {**dict(numeric), **self.images.get(image_key, {}), "status": "success", "error": "",
               "exports": exports.get("exports", {})}
        self.rows[image_key] = row
        self._known_keys.add(image_key)
        crops = {item["object_id"]: item for item in row["exports"].get("crops", [])}
        for obj in prediction.objects:
            entry = _object_row(image_key, obj, self.schema)
            crop = crops.get(obj.object_id)
            if crop is not None:
                entry["crop_path"] = Path(crop["path"]).resolve().relative_to(self.root.resolve()).as_posix()
                entry["offset_x"] = int(crop["offset_x"])
                entry["offset_y"] = int(crop["offset_y"])
            self.objects.append(entry)

    def finalize(
        self,
        *,
        status: str,
        failures: Mapping[str, Iterable[str]] | None = None,
        alias_sources: Mapping[str, str] | None = None,
        coco_representation: str = "both",
        coco_mask_format: str = "rle",
    ) -> Mapping[str, Any]:
        if status not in ("complete", "partial"):
            raise ValueError("final prediction status must be complete or partial")
        from .coco_exports import publish_coco_exports

        if coco_representation not in ("merged", "components", "both"):
            raise ValueError("coco_representation must be merged, components or both")
        if coco_mask_format not in ("rle", "polygon", "both"):
            raise ValueError("coco_mask_format must be rle, polygon or both")
        failures = {key: tuple(value) for key, value in (failures or {}).items()}
        if status == "complete":
            unsuccessful = set(failures) | (set(self.requested_keys) - self.rows.keys())
            unsuccessful.update(key for key, row in self.rows.items() if row["status"] != "success")
            if unsuccessful:
                raise ValueError(f"cannot publish a complete product; unsuccessful images: {sorted(unsuccessful)}")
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
        extra_rows = self.rows.keys() - set(self.requested_keys)
        if alias_sources:
            source_order = {key: index for index, key in enumerate(self.requested_keys)}
            extras = sorted(extra_rows, key=lambda key: (source_order[alias_sources[key]], key))
            requested_keys = (*self.requested_keys, *extras)
        else:
            requested_keys = tuple(dict.fromkeys((*self.requested_keys, *self.rows)))
        ordered = [self.rows[key] for key in requested_keys if key in self.rows]
        _write_per_image(self.root / PER_IMAGE, ordered)
        image_order = {key: index for index, key in enumerate(requested_keys)}
        ordered_objects = sorted(self.objects, key=lambda obj: image_order[obj["image_key"]])
        _write_objects(self.root / OBJECTS, ordered_objects, self.output_bbox_format, self.rows)
        retry = [key for key in requested_keys if key in failures]
        retry_path = self.root / "retry.csv"
        if retry_path.is_symlink():
            raise ValueError("retry.csv must be a managed file, not a symlink")
        if retry:
            import io
            buffer = io.StringIO(newline="")
            writer = csv.writer(buffer)
            writer.writerow(["image"])
            for key in retry:
                writer.writerow([key])
            _atomic_write(retry_path, buffer.getvalue().encode("utf-8"))
        else:
            retry_path.unlink(missing_ok=True)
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
            "requested_keys": list(requested_keys),
            "failures": {key: list(codes) for key, codes in failures.items()},
            "retry": retry,
            "images": ordered,
            "objects_sha256": _sha256(self.root / OBJECTS),
            "per_image_sha256": _sha256(self.root / PER_IMAGE),
        }
        manifest["coco_exports"] = publish_coco_exports(
            self.root,
            task=self.task,
            manifest=manifest,
            representation=coco_representation,
            mask_format=coco_mask_format,
        )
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
        "megaregion_count",
        "megaregion_distance_px",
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
        if labels.shape != (int(row["height"]), int(row["width"])):
            raise ValueError("prediction PNG dimensions disagree with the image identity")
        support = decode_support(json.loads(support_path.read_text(encoding="utf-8")))
        if support.shape != labels.shape:
            raise ValueError(
                f"support {support.shape} and PNG {labels.shape} disagree for "
                f"{image_key!r}"
            )
        if int(labels[~support].max(initial=0)) != 0:
            raise ValueError("unsupported pixels must carry storage fill 0")
        regions = json.loads(regions_path.read_text(encoding="utf-8"))
        if int(labels.max(initial=0)) >= self.schema.class_count:
            raise ValueError(
                f"prediction {image_key!r} holds an id outside the class map"
            )
        if int(row.get("region_count", 0)) != len(regions.get("objects", [])):
            raise ValueError(
                f"prediction {image_key!r} region_count does not match its regions"
            )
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
        from ...data.masks import require_pycocotools

        mask_utils = require_pycocotools()
        height, width = labels.shape
        union = np.zeros_like(support)
        object_ids = set()
        for obj in objects:
            if obj.object_id in object_ids or not np.isfinite(obj.score) or not 0 <= obj.score <= 1:
                raise ValueError("region IDs must be unique and scores finite in [0,1]")
            object_ids.add(obj.object_id)
            if not 1 <= obj.class_id < self.schema.class_count:
                raise ValueError(
                    f"region {obj.object_id!r} of {image_key!r} uses an unknown class id"
                )
            rle = dict(obj.mask_rle)
            if [int(v) for v in rle.get("size", [])] != [int(height), int(width)]:
                raise ValueError(
                    f"region {obj.object_id!r} of {image_key!r} has the wrong RLE size"
                )
            counts = rle.get("counts")
            if isinstance(counts, str):
                counts = counts.encode("ascii")
            from ...data.masks import quiet_pycocotools_decode

            with quiet_pycocotools_decode():
                decoded = np.asarray(
                    mask_utils.decode({"size": [height, width], "counts": counts}),
                    dtype=bool,
                )
            if int(decoded.sum()) != obj.area:
                raise ValueError(
                    f"region {obj.object_id!r} of {image_key!r} declares area "
                    f"{obj.area} but decodes to {int(decoded.sum())}"
                )
            if not decoded.any() or bool((decoded & ~support).any()):
                raise ValueError("region must be nonempty and inside prediction support")
            if bool((decoded & (labels != obj.class_id)).any()):
                raise ValueError("region RLE disagrees with prediction class labels")
            union |= decoded
            ys, xs = np.nonzero(decoded)
            tight_box = (int(xs.min()), int(ys.min()), int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1))
            if tuple(obj.bbox_xywh) != tight_box:
                raise ValueError("region bbox does not match the RLE bounds")
            x, y, box_w, box_h = obj.bbox_xywh
            if box_w <= 0 or box_h <= 0 or x < 0 or y < 0 or x + box_w > width or y + box_h > height:
                raise ValueError(
                    f"region {obj.object_id!r} of {image_key!r} has a bbox outside the image"
                )
        if not np.array_equal(union, (labels > 0) & support):
            raise ValueError("region union disagrees with prediction foreground")
        if row["support_kind"] == "full_canvas" and not support.all():
            raise ValueError("full_canvas tag disagrees with decoded support")
        _ = encoding
        return ImagePrediction(
            image_key=image_key,
            labels=labels.astype(np.int32),
            support=support,
            objects=objects,
            diagnostics={
                "support_kind": row["support_kind"],
                **(regions.get("diagnostics") or {}),
            },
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


def _require_product_path(root: Path, value: Any, directory: str, key: str) -> None:
    """A published artifact path is relative, contained and symlink-safe."""
    text = str(value or "")
    if not text:
        raise ValueError(f"prediction row {key!r} has an empty artifact path")
    relative = Path(text)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(
            f"prediction row {key!r} names an escaping artifact path {text!r}"
        )
    if not text.startswith(directory + "/"):
        raise ValueError(f"prediction row {key!r} points outside {directory}/")
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"prediction artifact {text!r} traverses a symlink")
    candidate = (root / relative).resolve(strict=False)
    base = (root / directory).resolve()
    if root.resolve() not in base.parents:
        raise ValueError("artifact directory resolves outside the product")
    if candidate != base and base not in candidate.parents:
        raise ValueError(
            f"prediction artifact {text!r} of {key!r} resolves outside {directory}/"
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
        if row.get("status") == "success":
            for name, directory in (
                ("mask_path", ("labels", "masks")),
                ("support_path", ("labels", "masks")),
                ("regions_path", (REGIONS_DIR,)),
            ):
                value = str(row.get(name) or "")
                base = next((part for part in directory if value.startswith(part + "/")), directory[0])
                _require_product_path(root, value, base, key)
        index[key] = row
    from .coco_exports import validate_manifest_coco_exports

    validate_manifest_coco_exports(root, manifest)
    return PredictionProduct(
        root=root.resolve(), manifest=manifest, schema=schema, index=index
    )


def write_product_manifest(root: Path, manifest: Mapping[str, Any]) -> None:
    _atomic_write(Path(root) / MANIFEST, _json(dict(manifest)))
