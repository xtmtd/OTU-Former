"""Strict offline reader for committed detection prediction products."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from typing import Any, Mapping

from ...downstream.batch_resume import digest_file
from .artifacts import (
    DETECTIONS_HEADER,
    IMAGES_HEADER,
    request_bounds,
    validate_numeric_unit_payload,
)
from .records import CategoryMap, DetectionPrediction

__all__ = ["open_detection_predictions", "read_numeric_units"]

MANIFEST_KEYS = {
    "artifact_type", "status", "model_identity", "categories", "request",
    "requested_keys", "files", "counts", "failures",
}


def _safe_file(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("unsafe product path")
    target = root / path
    resolved_root = root.resolve()
    if not target.resolve().is_relative_to(resolved_root):
        raise ValueError("escaping product path")
    if any(parent.is_symlink() for parent in (target, *target.parents) if parent.is_relative_to(root)):
        raise ValueError("symlink product path")
    return target


def _load_json(path: Path) -> Any:
    try:
        value = json.loads(
            path.read_text(),
            object_pairs_hook=lambda pairs: _unique(pairs),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, ValueError, TypeError) as error:
        raise ValueError(f"malformed product JSON: {path.name}") from error
    return value


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _validate_manifest(root: Path, manifest: Any) -> dict[str, Any]:
    if not isinstance(manifest, Mapping) or set(manifest) != MANIFEST_KEYS:
        raise ValueError("prediction manifest keys are invalid")
    if manifest["artifact_type"] != "detection-predictions":
        raise ValueError("wrong prediction manifest artifact_type")
    if manifest["status"] not in ("complete", "partial", "failed"):
        raise ValueError("prediction manifest status is invalid")
    if not isinstance(manifest["model_identity"], Mapping) or not manifest["model_identity"]:
        raise ValueError("prediction manifest model_identity is invalid")
    CategoryMap.from_json(manifest["categories"])
    if not isinstance(manifest["request"], Mapping):
        raise ValueError("prediction manifest request must be a mapping")
    requested = manifest["requested_keys"]
    if not isinstance(requested, list) or any(not isinstance(k, str) or not k for k in requested):
        raise ValueError("requested_keys must be nonempty strings")
    if len(set(requested)) != len(requested):
        raise ValueError("requested_keys repeat an image")
    files = manifest["files"]
    if not isinstance(files, list):
        raise ValueError("manifest files must be a list")
    listed = {}
    for entry in files:
        if not isinstance(entry, Mapping) or set(entry) != {"path", "bytes", "sha256"}:
            raise ValueError("manifest file entry keys are invalid")
        path = _safe_file(root, entry["path"])
        if not path.is_file():
            raise ValueError(f"manifest file missing: {entry['path']}")
        data = path.read_bytes()
        if len(data) != entry["bytes"] or digest_file(path) != entry["sha256"]:
            raise ValueError(f"manifest file checksum mismatch: {entry['path']}")
        if entry["path"] in listed:
            raise ValueError("manifest repeats a file")
        listed[entry["path"]] = entry
    for required in ("images.csv", "detections.csv", "coco_results.json"):
        if required not in listed:
            raise ValueError(f"manifest missing required file {required}")
    counts = manifest["counts"]
    if not isinstance(counts, Mapping) or set(counts) != {"requested", "success", "empty", "failed"}:
        raise ValueError("manifest counts keys are invalid")
    for key, value in counts.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("manifest counts must be non-negative integers")
    if counts["requested"] != len(requested) or counts["success"] + counts["failed"] != counts["requested"]:
        raise ValueError("manifest counts do not add up")
    if not isinstance(manifest["failures"], list):
        raise ValueError("manifest failures must be a list")
    failure_keys = []
    for failure in manifest["failures"]:
        if not isinstance(failure, Mapping) or "image_key" not in failure:
            raise ValueError("manifest failure record is invalid")
        key = failure["image_key"]
        if not isinstance(key, str) or not key:
            raise ValueError("manifest failure image_key is invalid")
        failure_keys.append(key)
    if len(set(failure_keys)) != len(failure_keys):
        raise ValueError("manifest failures repeat an image_key")
    if not set(failure_keys) <= set(requested):
        raise ValueError("manifest failure key is foreign to requested_keys")
    if counts["requested"] != len(requested) or counts["success"] + counts["failed"] != counts["requested"]:
        raise ValueError("manifest counts do not add up")
    return dict(manifest)


def _read_csv(path: Path, header: list[str]) -> list[list[str]]:
    text = path.read_text(encoding="utf-8")
    reader = csv.reader(io.StringIO(text))
    rows = list(reader)
    if not rows or rows[0] != header:
        raise ValueError(f"unexpected CSV header in {path.name}")
    for row in rows[1:]:
        if len(row) != len(header):
            raise ValueError(f"malformed CSV row in {path.name}")
    return rows[1:]


def open_detection_predictions(root: Path) -> Mapping[str, object]:
    """Validate an Appendix C product and yield typed image predictions."""
    root = Path(root)
    if not root.is_dir():
        raise ValueError("prediction product directory is missing")
    manifest_path = _safe_file(root, "prediction_manifest.json")
    if not manifest_path.is_file():
        raise ValueError("prediction manifest is missing")
    manifest = _validate_manifest(root, _load_json(manifest_path))
    categories = CategoryMap.from_json(manifest["categories"])
    request = manifest["request"]
    model_sha = manifest["model_identity"].get("model_sha256") or manifest["model_identity"].get("semantic_sha256")
    if not isinstance(model_sha, str) or len(model_sha) != 64:
        raise ValueError("prediction manifest model_identity lacks a model sha256")
    images_rows = _read_csv(root / "images.csv", IMAGES_HEADER)
    detections_rows = _read_csv(root / "detections.csv", DETECTIONS_HEADER)
    coco_results = _load_json(root / "coco_results.json")
    if not isinstance(coco_results, list):
        raise ValueError("coco_results.json must be a list")
    requested = manifest["requested_keys"]
    if [row[0] for row in images_rows] != requested:
        raise ValueError("images.csv does not follow requested image order")
    if len(requested) != int(manifest["counts"]["requested"]):
        raise ValueError("requested key count mismatch")
    image_meta = {}
    for position, row in enumerate(images_rows, start=1):
        image_key, image_ref, product_id, source_id, width, height, status, count = row
        try:
            product_int = int(product_id)
            width_int, height_int, count_int = int(width), int(height), int(count)
        except ValueError as error:
            raise ValueError("malformed images.csv integer field") from error
        if product_int != position or width_int <= 0 or height_int <= 0:
            raise ValueError("images.csv product ID/dimensions invalid")
        if status not in ("success", "failed"):
            raise ValueError("images.csv status invalid")
        if status == "failed" and count_int != 0:
            raise ValueError("failed image cannot have detections")
        if count_int < 0:
            raise ValueError("negative detection count")
        image_meta[image_key] = {
            "image": image_ref, "coco_image_id": product_int,
            "source_coco_image_id": source_id, "width": width_int,
            "height": height_int, "status": status, "detection_count": count_int,
        }
    predictions_by_key: dict[str, DetectionPrediction] = {}
    scale_limit, query_limit = request_bounds(request)
    file_paths = {entry["path"] for entry in manifest["files"]}
    numeric_files = [path for path in file_paths if path.startswith("predictions/") and path.endswith(".json")]
    for relative in sorted(numeric_files):
        payload = _load_json(_safe_file(root, relative))
        prediction = validate_numeric_unit_payload(
            payload, category_count=categories.class_count,
            scale_limit=scale_limit, query_limit=query_limit,
        )
        key = prediction.image_key
        if key not in image_meta or key in predictions_by_key:
            raise ValueError("numeric unit key is foreign or duplicated")
        if payload["model_sha256"] != model_sha:
            raise ValueError("numeric unit model identity differs from manifest")
        if payload["width"] != image_meta[key]["width"] or payload["height"] != image_meta[key]["height"]:
            raise ValueError("numeric unit dimensions differ from images.csv")
        if image_meta[key]["status"] != "success":
            raise ValueError("failed image cannot carry a numeric unit")
        if int(prediction.scores.shape[0]) != image_meta[key]["detection_count"]:
            raise ValueError("numeric unit detection count differs from images.csv")
        predictions_by_key[key] = prediction
    predictions = {
        key: predictions_by_key[key] for key in requested if key in predictions_by_key
    }
    failed_rows = {
        key for key, meta in image_meta.items() if meta["status"] == "failed"
    }
    success_rows = {
        key for key, meta in image_meta.items() if meta["status"] == "success"
    }
    manifest_failures = {item["image_key"] for item in manifest["failures"]}
    if failed_rows != manifest_failures:
        raise ValueError("manifest failure keys must equal failed image rows")
    if len(success_rows) != manifest["counts"]["success"]:
        raise ValueError("manifest success count differs from images.csv")
    if len(failed_rows) != manifest["counts"]["failed"]:
        raise ValueError("manifest failed count differs from images.csv")
    empty_rows = {
        key for key in success_rows
        if int(image_meta[key]["detection_count"]) == 0
    }
    if len(empty_rows) != manifest["counts"]["empty"]:
        raise ValueError("manifest empty count differs from images.csv")
    derived_status = (
        "complete" if len(failed_rows) == 0
        else "failed" if len(failed_rows) == len(requested)
        else "partial"
    )
    if manifest["status"] != derived_status:
        raise ValueError("manifest status contradicts failed image rows")
    for key, meta in image_meta.items():
        if meta["status"] == "success" and key not in predictions:
            raise ValueError("successful image is missing its numeric unit")
        if meta["status"] == "failed" and key not in manifest_failures:
            raise ValueError("failed image is missing from manifest failures")
    # Detections CSV and COCO results must agree exactly with numeric units.
    by_key = {key: [] for key in requested}
    for row in detections_rows:
        key, det_id, category_id, category, score, x, y, w, h, clipped = row
        if key not in by_key:
            raise ValueError("detections.csv references a foreign image")
        if category_id not in {str(v) for v in categories.source_ids}:
            raise ValueError("detections.csv category id is not selected")
        if clipped not in ("true", "false"):
            raise ValueError("detections.csv clipped must be true/false")
        by_key[key].append(row)
    expected_coco = []
    for position, key in enumerate(requested, start=1):
        prediction = predictions.get(key)
        count = int(prediction.scores.shape[0]) if prediction is not None else 0
        if len(by_key[key]) != count:
            raise ValueError("detections.csv count differs from numeric unit")
        if prediction is None:
            continue
        for index in range(count):
            row = by_key[key][index]
            if int(row[1]) != index + 1:
                raise ValueError("detection_id must be contiguous 1-based in retained order")
            class_index = int(prediction.class_indices[index])
            source_id = int(categories.source_ids[class_index])
            if int(row[2]) != source_id or row[3] != categories.names[class_index]:
                raise ValueError("detections.csv category differs from numeric unit")
            if not math.isclose(float(row[4]), float(prediction.scores[index]), rel_tol=0, abs_tol=1e-12):
                raise ValueError("detections.csv score differs from numeric unit")
            box_values = [float(v) for v in prediction.boxes_xywh[index]]
            expected_coco.append({
                "image_id": position,
                "category_id": source_id,
                "bbox": box_values,
                "score": float(prediction.scores[index]),
                "area": box_values[2] * box_values[3],
                "detection_id": index + 1,
            })
    if len(coco_results) != len(expected_coco):
        raise ValueError("coco_results.json count differs from numeric units")
    for actual, expected in zip(coco_results, expected_coco):
        if not isinstance(actual, Mapping) or set(actual) != {"image_id", "category_id", "bbox", "score"}:
            raise ValueError("coco result row keys are invalid")
        if (
            actual["image_id"] != expected["image_id"]
            or actual["category_id"] != expected["category_id"]
            or actual["score"] != expected["score"]
            or len(actual["bbox"]) != 4
            or any(abs(float(a) - b) > 1e-12 for a, b in zip(actual["bbox"], expected["bbox"]))
        ):
            raise ValueError("coco_results.json differs from numeric units")
    if "coco_instances.json" in file_paths:
        coco_document = _load_json(root / "coco_instances.json")
        if (
            not isinstance(coco_document, Mapping)
            or set(coco_document) != {"info", "images", "annotations", "categories"}
        ):
            raise ValueError("coco_instances.json document keys are invalid")
        if not isinstance(coco_document["info"], Mapping):
            raise ValueError("coco_instances.json info is invalid")
        expected_images = [
            {
                "id": position,
                "file_name": image_meta[key]["image"],
                "width": image_meta[key]["width"],
                "height": image_meta[key]["height"],
            }
            for position, key in enumerate(requested, start=1)
        ]
        images = coco_document["images"]
        if not isinstance(images, list) or len(images) != len(expected_images):
            raise ValueError("coco_instances.json images differ from images.csv")
        for actual_image, expected_image in zip(images, expected_images):
            if (
                not isinstance(actual_image, Mapping)
                or set(actual_image) != {"id", "file_name", "width", "height"}
                or not _is_int(actual_image["id"])
                or actual_image["id"] != expected_image["id"]
                or not isinstance(actual_image["file_name"], str)
                or actual_image["file_name"] != expected_image["file_name"]
                or not _is_int(actual_image["width"])
                or actual_image["width"] != expected_image["width"]
                or not _is_int(actual_image["height"])
                or actual_image["height"] != expected_image["height"]
            ):
                raise ValueError("coco_instances.json images differ from images.csv")
        expected_categories = [
            {"id": int(source_id), "name": name}
            for source_id, name in zip(categories.source_ids, categories.names)
        ]
        category_entries = coco_document["categories"]
        if not isinstance(category_entries, list) or len(category_entries) != len(expected_categories):
            raise ValueError("coco_instances.json categories differ from manifest")
        for actual_category, expected_category in zip(category_entries, expected_categories):
            if (
                not isinstance(actual_category, Mapping)
                or set(actual_category) != {"id", "name"}
                or not _is_int(actual_category["id"])
                or actual_category["id"] != expected_category["id"]
                or not isinstance(actual_category["name"], str)
                or actual_category["name"] != expected_category["name"]
            ):
                raise ValueError("coco_instances.json categories differ from manifest")
        annotations = coco_document["annotations"]
        if not isinstance(annotations, list) or len(annotations) != len(expected_coco):
            raise ValueError("coco_instances.json count differs from numeric units")
        annotation_keys = {
            "id", "image_id", "category_id", "bbox", "area",
            "iscrowd", "score", "detection_id",
        }
        for index, (actual, expected) in enumerate(zip(annotations, expected_coco), start=1):
            if not isinstance(actual, Mapping) or set(actual) != annotation_keys:
                raise ValueError("coco_instances.json annotation keys are invalid")
            bbox = actual["bbox"]
            if (
                not _is_int(actual["id"])
                or actual["id"] != index
                or not _is_int(actual["image_id"])
                or actual["image_id"] != expected["image_id"]
                or not _is_int(actual["category_id"])
                or actual["category_id"] != expected["category_id"]
                or not _is_int(actual["detection_id"])
                or actual["detection_id"] != expected["detection_id"]
                or not isinstance(bbox, list)
                or len(bbox) != 4
                or any(not _is_number(value) for value in bbox)
                or any(abs(float(value) - target) > 1e-12 for value, target in zip(bbox, expected["bbox"]))
                or not _is_number(actual["area"])
                or not math.isclose(
                    float(actual["area"]),
                    float(expected["area"]),
                    rel_tol=0,
                    abs_tol=1e-12,
                )
                or not math.isclose(
                    float(actual["area"]),
                    float(bbox[2]) * float(bbox[3]),
                    rel_tol=0,
                    abs_tol=1e-12,
                )
                or not _is_int(actual["iscrowd"])
                or actual["iscrowd"] != 0
                or not _is_number(actual["score"])
                or actual["score"] != expected["score"]
            ):
                raise ValueError("coco_instances.json differs from numeric units")
    return {
        "manifest": manifest,
        "categories": categories,
        "request": request,
        "images": image_meta,
        "predictions": predictions,
        "detections": by_key,
        "coco_results": list(coco_results),
    }


def read_numeric_units(root: Path) -> dict[str, DetectionPrediction]:
    return dict(open_detection_predictions(root)["predictions"])
