"""Recoverable detection prediction product writer."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from ...data.provenance import canonical_digest
from ...downstream.batch_resume import BatchJournal, atomic_bytes, digest_file, json_bytes
from .records import CategoryMap, DetectionPrediction, DetectionRow
from .exports import (
    artifact_stem,
    render_crops,
    render_masked,
    render_overlay,
    validate_export_names,
)

__all__ = [
    "DetectionProductWriter",
    "numeric_unit_payload",
    "validate_numeric_unit_payload",
    "validate_prediction",
]

IMAGES_HEADER = [
    "image_key", "image", "coco_image_id", "source_coco_image_id",
    "width", "height", "status", "detection_count",
]
DETECTIONS_HEADER = [
    "image_key", "detection_id", "category_id", "category", "score",
    "bbox_x", "bbox_y", "bbox_width", "bbox_height", "clipped",
]


def _fmt(value: float) -> str:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("CSV numeric values must be finite")
    return format(number, ".17g")


def _safe_key_filename(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest() + ".json"


def _numeric_path(root: Path, key: str) -> str:
    return "predictions/" + _safe_key_filename(key)


def _prediction_equal(left: DetectionPrediction, right: DetectionPrediction) -> bool:
    return (
        left.image_key == right.image_key
        and np.array_equal(left.boxes_xywh, right.boxes_xywh)
        and np.array_equal(left.scores, right.scores)
        and np.array_equal(left.class_indices, right.class_indices)
        and left.order == right.order
        and np.array_equal(left.clipped, right.clipped)
    )


def request_bounds(request: Mapping[str, Any]) -> tuple[int | None, int | None]:
    scale_limit = None
    for key in ("scale_count", "scales"):
        if key in request:
            value = request[key]
            if key == "scale_count" and not isinstance(value, bool) and isinstance(value, int):
                scale_limit = value
            elif key == "scales":
                if isinstance(value, int) and not isinstance(value, bool):
                    scale_limit = value
                elif isinstance(value, (list, tuple)):
                    scale_limit = len(value)
            break
    if scale_limit is None and isinstance(request.get("tta_scales"), (list, tuple)):
        scale_limit = len(request["tta_scales"]) + 1
    query_limit = None
    for key in ("query_capacity", "num_queries", "max_queries", "q1_capacity"):
        if key in request:
            value = request[key]
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                query_limit = value
            break
    return scale_limit, query_limit


def validate_prediction(
    prediction: DetectionPrediction, *, category_count: int,
    scale_limit: int | None = None, query_limit: int | None = None,
    image_wh: tuple[int, int] | None = None,
) -> None:
    if not isinstance(prediction, DetectionPrediction):
        raise ValueError("prediction must be DetectionPrediction")
    count = int(prediction.scores.shape[0])
    if prediction.boxes_xywh.shape != (count, 4):
        raise ValueError("prediction boxes must align")
    if prediction.class_indices.shape != (count,) or prediction.clipped.shape != (count,):
        raise ValueError("prediction arrays must align")
    if len(prediction.order) != count:
        raise ValueError("prediction order must align")
    for index in range(count):
        score = float(prediction.scores[index])
        box = prediction.boxes_xywh[index]
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("prediction score must be finite in [0,1]")
        if not np.isfinite(box).all() or box[2] <= 0 or box[3] <= 0:
            raise ValueError("prediction boxes must be finite and positive")
        class_index = int(prediction.class_indices[index])
        if class_index < 0 or class_index >= category_count:
            raise ValueError("prediction class index is out of range")
        box_x, box_y, box_w, box_h = (float(v) for v in box)
        if box_x < -1e-4 or box_y < -1e-4 or box_w <= 0 or box_h <= 0:
            raise ValueError("prediction box lies outside source geometry")
        if image_wh is not None:
            image_w, image_h = float(image_wh[0]), float(image_wh[1])
            if box_x + box_w > image_w + 1e-4 or box_y + box_h > image_h + 1e-4:
                raise ValueError("prediction box lies outside source geometry")
        order = prediction.order[index]
        if len(order) != 3 or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in order):
            raise ValueError("prediction order must be [scale,query,class] integers")
        if int(order[2]) != class_index:
            raise ValueError("prediction order class must equal class_index")
        if scale_limit is not None and int(order[0]) >= scale_limit:
            raise ValueError("prediction order scale index exceeds request bound")
        if query_limit is not None and int(order[1]) >= query_limit:
            raise ValueError("prediction order query index exceeds request bound")


def numeric_unit_payload(
    prediction: DetectionPrediction,
    *,
    row: DetectionRow,
    model_sha256: str,
    request_sha256: str,
    category_count: int | None = None,
    scale_limit: int | None = None,
    query_limit: int | None = None,
) -> dict[str, Any]:
    if category_count is None:
        category_count = int(prediction.class_indices.max()) + 1 if prediction.class_indices.size else 1
    validate_prediction(
        prediction, category_count=category_count,
        scale_limit=scale_limit, query_limit=query_limit,
        image_wh=(row.width, row.height),
    )
    if prediction.image_key != row.image_key:
        raise ValueError("prediction image_key must match row")
    detections = []
    for index in range(int(prediction.scores.shape[0])):
        detections.append({
            "bbox_xywh": [float(v) for v in prediction.boxes_xywh[index]],
            "score": float(prediction.scores[index]),
            "class_index": int(prediction.class_indices[index]),
            "order": [int(v) for v in prediction.order[index]],
            "clipped": bool(prediction.clipped[index]),
        })
    return {
        "artifact_type": "detection-image",
        "image_key": row.image_key,
        "source_sha256": row.image_sha256,
        "model_sha256": model_sha256,
        "request_sha256": request_sha256,
        "width": int(row.width),
        "height": int(row.height),
        "detections": detections,
    }


def validate_numeric_unit_payload(
    payload: Mapping[str, Any], *, category_count: int,
    scale_limit: int | None = None, query_limit: int | None = None,
) -> DetectionPrediction:
    required = {
        "artifact_type", "image_key", "source_sha256", "model_sha256",
        "request_sha256", "width", "height", "detections",
    }
    if not isinstance(payload, Mapping) or set(payload) != required:
        raise ValueError("numeric unit has invalid keys")
    if payload["artifact_type"] != "detection-image":
        raise ValueError("wrong numeric unit artifact_type")
    for key in ("image_key", "source_sha256", "model_sha256", "request_sha256"):
        if not isinstance(payload[key], str) or not payload[key]:
            raise ValueError(f"numeric unit {key} is invalid")
    width, height = payload["width"], payload["height"]
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (width, height)):
        raise ValueError("numeric unit dimensions are invalid")
    if not isinstance(payload["detections"], list):
        raise ValueError("numeric unit detections must be a list")
    boxes, scores, classes, orders, clipped = [], [], [], [], []
    for item in payload["detections"]:
        if not isinstance(item, Mapping) or set(item) != {"bbox_xywh", "score", "class_index", "order", "clipped"}:
            raise ValueError("numeric detection keys are invalid")
        box = item["bbox_xywh"]
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError("numeric detection boxes are invalid")
        box_values = [float(v) for v in box]
        if not all(math.isfinite(v) for v in box_values) or box_values[2] <= 0 or box_values[3] <= 0:
            raise ValueError("numeric detection box is invalid")
        score = float(item["score"])
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("numeric detection score is invalid")
        class_index = item["class_index"]
        if isinstance(class_index, bool) or not isinstance(class_index, int) or not 0 <= class_index < category_count:
            raise ValueError("numeric detection class index is invalid")
        order = item["order"]
        if not isinstance(order, (list, tuple)) or len(order) != 3 or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in order):
            raise ValueError("numeric detection order is invalid")
        if not isinstance(item["clipped"], bool):
            raise ValueError("numeric detection clipped must be boolean")
        x, y, width_box, height_box = box_values
        if x < -1e-4 or y < -1e-4 or x + width_box > float(width) + 1e-4 or y + height_box > float(height) + 1e-4:
            raise ValueError("numeric detection box lies outside image geometry")
        if int(order[2]) != class_index:
            raise ValueError("numeric detection order class differs from class_index")
        if scale_limit is not None and int(order[0]) >= scale_limit:
            raise ValueError("numeric detection scale exceeds request bound")
        if query_limit is not None and int(order[1]) >= query_limit:
            raise ValueError("numeric detection query exceeds request bound")
        boxes.append(box_values)
        scores.append(score)
        classes.append(class_index)
        orders.append(tuple(order))
        clipped.append(bool(item["clipped"]))
    prediction = DetectionPrediction(
        image_key=payload["image_key"],
        boxes_xywh=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        scores=np.asarray(scores, dtype=np.float32),
        class_indices=np.asarray(classes, dtype=np.int64),
        order=tuple(orders),
        clipped=np.asarray(clipped, dtype=bool),
    )
    return prediction


class DetectionProductWriter:
    def __init__(
        self,
        root: Path,
        *,
        binding: Mapping[str, Any],
        rows: Sequence[DetectionRow],
        categories: CategoryMap,
        request: Mapping[str, Any],
        model_sha256: str,
        model_identity: Mapping[str, Any] | None = None,
        overlay_settings: Mapping[str, Any] | None = None,
        resume: bool = False,
        bbox_format: str = "xywh",
    ) -> None:
        self.root = Path(root)
        if bbox_format not in ("xywh", "xyxy"):
            raise ValueError("bbox_format must be xywh or xyxy")
        self.bbox_format = bbox_format
        self.rows = tuple(rows)
        if not isinstance(categories, CategoryMap):
            raise ValueError("DetectionProductWriter needs CategoryMap")
        self.categories = categories
        self.request = dict(request)
        self.request_sha256 = canonical_digest(_jsonable(self.request))
        self.scale_limit, self.query_limit = request_bounds(self.request)
        self.model_sha256 = str(model_sha256)
        if len(self.model_sha256) != 64:
            raise ValueError("model_sha256 must be a 64-hex digest")
        self.model_identity = dict(model_identity or {"model_sha256": self.model_sha256})
        settings = dict(overlay_settings or {})
        self.save_overlay = str(settings.get("save_overlay", "none"))
        self.save_object_crops = str(settings.get("save_object_crops", "none"))
        self.save_masked_image = str(settings.get("save_masked_image", "none"))
        self.overlay_settings = dict(settings)
        self.requested_keys = tuple(row.image_key for row in self.rows)
        if len(set(self.requested_keys)) != len(self.requested_keys):
            raise ValueError("rows repeat image_key")
        if any(
            mode != "none"
            for mode in (self.save_overlay, self.save_object_crops, self.save_masked_image)
        ):
            validate_export_names(
                self.requested_keys,
                save_object_crops=self.save_object_crops,
                save_masked_image=self.save_masked_image,
                save_overlay=self.save_overlay,
            )
        if "requested_keys" in binding and tuple(binding["requested_keys"]) != self.requested_keys:
            raise ValueError("binding requested_keys must follow row order")
        bound = dict(binding)
        bound.setdefault("requested_keys", list(self.requested_keys))
        bound.setdefault("ids", list(self.requested_keys))
        self.journal = BatchJournal.open(
            self.root, operation="detection-predict", binding=bound, resume=resume
        )
        self._rows = {row.image_key: row for row in self.rows}
        self._numeric: dict[str, tuple[DetectionPrediction, str, str]] = {}
        self._exports: dict[str, tuple[str, ...]] = {}
        for key in self.requested_keys:
            record = self.journal.read_unit("predict", key)
            if record is not None:
                prediction = self._read_healthy_numeric(key, record)
                if prediction is not None:
                    rel = _numeric_path(self.root, key)
                    self._numeric[key] = (prediction, rel, digest_file(self.root / rel))
            self._restore_owned_exports(key)

    def _restore_owned_exports(self, key: str) -> None:
        """Restore authenticated per-row export ownership even if payloads need repair."""
        value = self.journal.unit_value("overlay", key)
        if value is None:
            return
        if not isinstance(value, Mapping) or value.get("image_key") != key:
            raise ValueError("invalid export ownership metadata")
        exports = value.get("exports")
        if exports is None:
            return
        if not isinstance(exports, list) or any(
            not isinstance(rel, str) or not rel for rel in exports
        ):
            raise ValueError("invalid export ownership metadata")
        restored: list[str] = []
        root = self.root.resolve()
        for rel in exports:
            relative = Path(rel)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or not relative.parts
                or relative.parts[0] not in ("overlay", "crops", "masked")
            ):
                raise ValueError("unexpected export ownership path")
            target = self.root / relative
            if not target.resolve().is_relative_to(root):
                raise ValueError("escaping export ownership path")
            current = self.root
            for part in relative.parts:
                current = current / part
                if current.is_symlink():
                    raise ValueError("symlink export ownership path")
            restored.append(relative.as_posix())
        self._exports[key] = tuple(dict.fromkeys(restored))

    @staticmethod
    def _json(value: Any) -> bytes:
        return json_bytes(value)

    def _read_healthy_numeric(self, key: str, record: Mapping[str, Any]):
        try:
            value = record
            rel = value.get("numeric_path")
            if not isinstance(rel, str):
                return None
            path = self.root / rel
            if not path.is_file():
                return None
            if digest_file(path) != value.get("numeric_sha256"):
                return None
            payload = json.loads(path.read_text())
            prediction = validate_numeric_unit_payload(
                payload, category_count=self.categories.class_count,
                scale_limit=self.scale_limit, query_limit=self.query_limit,
            )
            if prediction.image_key != key:
                return None
            if payload["model_sha256"] != self.model_sha256 or payload["request_sha256"] != self.request_sha256:
                return None
            row = self._rows[key]
            if payload["source_sha256"] != row.image_sha256:
                return None
            return prediction
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def _relative_numeric_path(self, key: str) -> Path:
        rel = _numeric_path(self.root, key)
        return self.root / rel

    def write_numeric(self, prediction: DetectionPrediction) -> str:
        validate_prediction(
            prediction, category_count=self.categories.class_count,
            scale_limit=self.scale_limit, query_limit=self.query_limit,
        )
        key = prediction.image_key
        if key not in self._rows:
            raise ValueError("prediction image_key is outside the fixed request")
        row = self._rows[key]
        if prediction.image_key != row.image_key:
            raise ValueError("prediction row mismatch")
        validate_prediction(
            prediction, category_count=self.categories.class_count,
            scale_limit=self.scale_limit, query_limit=self.query_limit,
            image_wh=(row.width, row.height),
        )
        payload = numeric_unit_payload(
            prediction, row=row, model_sha256=self.model_sha256,
            request_sha256=self.request_sha256,
            category_count=self.categories.class_count,
            scale_limit=self.scale_limit, query_limit=self.query_limit,
        )
        data = self._json(payload)
        rel = _numeric_path(self.root, key)
        existing_record = self.journal.read_unit("predict", key)
        if existing_record is not None:
            healthy = self._read_healthy_numeric(key, existing_record)
            if healthy is not None:
                if not _prediction_equal(healthy, prediction):
                    raise ValueError("healthy numeric unit differs from requested prediction")
                sha = digest_file(self.root / rel)
                self._numeric[key] = (healthy, rel, sha)
                return sha
        path = self.root / rel
        atomic_bytes(path, data)
        sha = hashlib.sha256(data).hexdigest()
        value = {
            "image_key": key,
            "numeric_path": rel,
            "numeric_sha256": sha,
            "source_sha256": row.image_sha256,
            "model_sha256": self.model_sha256,
            "request_sha256": self.request_sha256,
        }
        self.journal.commit_unit("predict", key, value, files=[path])
        self._numeric[key] = (prediction, rel, sha)
        return sha

    def _cleanup_export_paths(self, relative_paths: Sequence[str]) -> None:
        for rel in relative_paths:
            path = self.root / rel
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            for parent in path.parents:
                if parent == self.root:
                    break
                try:
                    parent.rmdir()
                except OSError:
                    break

    def discard_numeric(self, key: str) -> None:
        """Remove a committed numeric unit so a failed image carries no unit."""
        exports = self._exports.pop(key, ())
        self._cleanup_export_paths(exports)
        entry = self._numeric.pop(key, None)
        if entry is None:
            return
        _prediction, rel, _sha = entry
        path = self.root / rel
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    def write_exports(self, prediction: DetectionPrediction, rgb: Any) -> list[str]:
        validate_prediction(
            prediction, category_count=self.categories.class_count,
            scale_limit=self.scale_limit, query_limit=self.query_limit,
        )
        key = prediction.image_key
        if key not in self._rows:
            raise ValueError("export image_key is outside the fixed request")
        row = self._rows[key]
        validate_prediction(
            prediction, category_count=self.categories.class_count,
            scale_limit=self.scale_limit, query_limit=self.query_limit,
            image_wh=(row.width, row.height),
        )
        if key not in self._numeric:
            record = self.journal.read_unit("predict", key)
            if record is None:
                raise ValueError("export requires a committed numeric unit")
            healthy = self._read_healthy_numeric(key, record)
            if healthy is None:
                raise ValueError("export requires a healthy numeric unit")
            rel = _numeric_path(self.root, key)
            self._numeric[key] = (healthy, rel, digest_file(self.root / rel))
        stored_prediction, numeric_rel, numeric_sha = self._numeric[key]
        if not _prediction_equal(stored_prediction, prediction):
            raise ValueError("export prediction differs from committed numeric unit")
        enabled = (
            self.save_overlay != "none"
            or self.save_masked_image != "none"
            or self.save_object_crops != "none"
        )
        if not enabled:
            self._exports[key] = ()
            return []
        previous_exports = self._exports.get(key, ())
        export_paths: list[Path] = []
        try:
            if rgb is None:
                raise ValueError("inspection exports require original RGB pixels")
            image = _rgb_image(rgb)
            if image.size != (int(self._rows[key].width), int(self._rows[key].height)):
                raise ValueError("export RGB dimensions differ from row")
            stem = artifact_stem(key)
            image_index = self.requested_keys.index(key) + 1
            if self.save_overlay != "none":
                path = self.root / "overlay" / f"{stem}.png"
                render_overlay(
                    path, prediction, image, categories=self.categories,
                    mode=self.save_overlay,
                )
                export_paths.append(path)
            if self.save_masked_image != "none":
                path = self.root / "masked" / f"{stem}.png"
                render_masked(
                    path, prediction, image, categories=self.categories,
                    mode=self.save_masked_image,
                )
                export_paths.append(path)
            if self.save_object_crops != "none":
                rendered = render_crops(
                    self.root / "crops", prediction, image, stem=stem,
                    image_index=image_index, categories=self.categories,
                    mode=self.save_object_crops,
                )
                export_paths.extend(
                    self.root / Path(item).relative_to(self.root) for item in rendered
                )
            relative_paths = [path.relative_to(self.root).as_posix() for path in export_paths]
            value = {
                "image_key": key,
                "source_sha256": self._rows[key].image_sha256,
                "numeric_path": numeric_rel,
                "numeric_sha256": numeric_sha,
                "numeric_generation": self.journal.unit_record("predict", key)["content_sha256"],
                "overlay_settings": self.overlay_settings,
                "exports": relative_paths,
            }
            self.journal.commit_unit("overlay", key, value, files=export_paths)
        except Exception:
            # A failed renderer or journal commit must leave no partial/stale
            # exports that a later retry or manifest could pick up.
            new_relative = [path.relative_to(self.root).as_posix() for path in export_paths]
            self._cleanup_export_paths([*previous_exports, *new_relative])
            self._exports.pop(key, None)
            raise
        self._exports[key] = tuple(relative_paths)
        return relative_paths

    def write_overlay(self, prediction: DetectionPrediction, rgb: Any) -> str:
        modes = (self.save_overlay, self.save_object_crops, self.save_masked_image)
        changed = all(mode == "none" for mode in modes)
        if changed:
            self.save_overlay = "color"
        try:
            paths = self.write_exports(prediction, rgb)
        finally:
            if changed:
                self.save_overlay = "none"
        return next((path for path in paths if path.startswith("overlay/")), "")

    def finalize(self, status: str, failures: Any) -> dict[str, Any]:
        if status not in ("complete", "partial", "failed"):
            raise ValueError("invalid product status")
        if isinstance(failures, Mapping):
            failure_items = []
            for key, value in failures.items():
                if not isinstance(key, str) or not key:
                    raise ValueError("failure image_key must be a nonempty string")
                failure_items.append({"image_key": key, "error": str(value)})
        elif isinstance(failures, (list, tuple)):
            failure_items = []
            for item in failures:
                if not isinstance(item, Mapping) or "image_key" not in item:
                    raise ValueError("failure records need image_key")
                failure_items.append(dict(item))
        else:
            raise ValueError("failures must be a mapping or list")
        failure_keys_list = [item["image_key"] for item in failure_items]
        if any(not isinstance(k, str) or not k for k in failure_keys_list):
            raise ValueError("failure image_key must be a nonempty string")
        if len(set(failure_keys_list)) != len(failure_keys_list):
            raise ValueError("duplicate failure image_key")
        failure_keys = set(failure_keys_list)
        if not failure_keys <= set(self.requested_keys):
            raise ValueError("failure image_key is foreign to the fixed request")
        product_rows = []
        detection_rows = []
        coco_results = []
        coco_images = []
        coco_annotations = []
        annotation_id = 0
        detections_by_key = {}
        for position, row in enumerate(self.rows, start=1):
            key = row.image_key
            prediction = self._numeric[key][0] if key in self._numeric else None
            status_row = "success" if prediction is not None and key not in failure_keys else "failed"
            count = int(prediction.scores.shape[0]) if prediction is not None and status_row == "success" else 0
            source_coco_id = "" if row.coco_image_id is None else str(row.coco_image_id)
            product_rows.append([
                key, row.image_ref, position, source_coco_id, row.width, row.height,
                status_row, count,
            ])
            coco_images.append({
                "id": position,
                "file_name": row.image_ref,
                "width": int(row.width),
                "height": int(row.height),
            })
            if prediction is not None and status_row == "success":
                detections_by_key[key] = prediction
                for detection_id in range(1, count + 1):
                    index = detection_id - 1
                    class_index = int(prediction.class_indices[index])
                    source_id = int(self.categories.source_ids[class_index])
                    category_name = self.categories.names[class_index]
                    box = prediction.boxes_xywh[index]
                    score = float(prediction.scores[index])
                    display_box = (
                        box if self.bbox_format == "xywh"
                        else [box[0], box[1], box[0] + box[2], box[1] + box[3]]
                    )
                    detection_rows.append([
                        key, detection_id, source_id, category_name, _fmt(score),
                        _fmt(display_box[0]), _fmt(display_box[1]),
                        _fmt(display_box[2]), _fmt(display_box[3]),
                        "true" if bool(prediction.clipped[index]) else "false",
                    ])
                    coco_results.append({
                        "image_id": position,
                        "category_id": source_id,
                        "bbox": [float(v) for v in box],
                        "score": score,
                    })
                    annotation_id += 1
                    coco_annotations.append({
                        "id": annotation_id,
                        "image_id": position,
                        "category_id": source_id,
                        "bbox": [float(v) for v in box],
                        "area": float(box[2]) * float(box[3]),
                        "iscrowd": 0,
                        "score": score,
                        "detection_id": detection_id,
                    })
        failed_keys_from_rows = {
            row[0] for row in product_rows if row[6] == "failed"
        }
        if failed_keys_from_rows != failure_keys:
            raise ValueError("failure inventory must exactly match failed image rows")
        success = len(self.requested_keys) - len(failed_keys_from_rows)
        failed = len(failed_keys_from_rows)
        empty = sum(
            1 for key in self.requested_keys
            if key in detections_by_key and int(detections_by_key[key].scores.shape[0]) == 0
        )
        derived_status = (
            "complete" if failed == 0
            else "failed" if failed == len(self.requested_keys)
            else "partial"
        )
        if status != derived_status:
            raise ValueError(
                f"contradictory product status {status!r}; failed rows require {derived_status!r}"
            )
        images_csv = self.root / "images.csv"
        detections_csv = self.root / "detections.csv"
        coco_json = self.root / "coco_results.json"
        coco_instances_json = self.root / "coco_instances.json"
        _write_csv(images_csv, IMAGES_HEADER, product_rows)
        _write_csv(detections_csv, DETECTIONS_HEADER, detection_rows)
        atomic_bytes(coco_json, json_bytes(coco_results))
        coco_document = {
            "info": {
                "description": "otuformer downstream detect predictions",
                "version": "1.0",
            },
            "images": coco_images,
            "annotations": coco_annotations,
            "categories": [
                {"id": int(source_id), "name": name}
                for source_id, name in zip(
                    self.categories.source_ids, self.categories.names
                )
            ],
        }
        atomic_bytes(coco_instances_json, json_bytes(coco_document))
        prediction_files = []
        export_files = []
        for key in self.requested_keys:
            if key not in self._numeric:
                continue
            prediction, rel, sha = self._numeric[key]
            path = self.root / rel
            if path.is_file() and digest_file(path) == sha:
                prediction_files.append({
                    "path": rel, "bytes": path.stat().st_size, "sha256": sha,
                })
            for export_rel in self._exports.get(key, ()):
                export_path = self.root / export_rel
                if export_path.is_file():
                    export_files.append(_file_entry(self.root, export_path))
        files = [
            _file_entry(self.root, images_csv),
            _file_entry(self.root, detections_csv),
            _file_entry(self.root, coco_json),
            _file_entry(self.root, coco_instances_json),
            *prediction_files,
            *export_files,
        ]
        manifest = {
            "artifact_type": "detection-predictions",
            "status": status,
            "model_identity": self.model_identity,
            "categories": self.categories.to_json(),
            "request": self.request,
            "requested_keys": list(self.requested_keys),
            "files": files,
            "counts": {
                "requested": len(self.requested_keys),
                "success": success,
                "empty": empty,
                "failed": failed,
            },
            "failures": failure_items,
        }
        manifest_path = self.root / "prediction_manifest.json"
        atomic_bytes(manifest_path, json_bytes(manifest))
        self.journal.commit_publication(
            record=manifest_path,
            files=[
                images_csv, detections_csv, coco_json, coco_instances_json,
                *[self.root / item["path"] for item in export_files],
            ],
        )
        return manifest


def _file_entry(root: Path, path: Path) -> dict[str, Any]:
    relative = path.relative_to(root).as_posix()
    return {"path": relative, "bytes": path.stat().st_size, "sha256": digest_file(path)}


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    import csv
    import io

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    atomic_bytes(path, buffer.getvalue().encode("utf-8"))


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("request contains non-finite float")
        return value
    return str(value)


def _rgb_image(rgb: Any) -> Image.Image:
    if isinstance(rgb, Image.Image):
        return rgb.convert("RGB").copy()
    if hasattr(rgb, "detach"):
        array = rgb.detach().cpu().numpy()
    else:
        array = np.asarray(rgb)
    if array.ndim == 3 and array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
        array = np.transpose(array, (1, 2, 0))
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")
