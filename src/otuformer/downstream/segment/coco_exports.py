"""Task-specific COCO instances adapters for semantic and discovery products.

Adapters read only already-published mask/support/region records. They never
recompute model masks or alter the private prediction product; COCO files are
additive exports with deterministic IDs and lossless compressed RLE masks.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ...data.coco_export import (
    CocoExportError,
    build_coco_document,
    encode_polygon_mask,
    encode_rle_mask,
    mask_bbox_area,
    write_coco_document,
)
from ...data.masks import decode_instance_mask, quiet_pycocotools_decode, require_pycocotools

COCO_REPRESENTATIONS = ("merged", "components", "both")
COCO_MASK_FORMATS = ("rle", "polygon", "both")
COCO_FILENAMES = {
    "merged": "coco_instances.merged.json",
    "components": "coco_instances.components.json",
}
COCO_POLYGON_FILENAMES = {
    "merged": "coco_instances.merged.polygon.json",
    "components": "coco_instances.components.polygon.json",
}
COCO_TASKS = ("semantic", "discovery", "regions")


def _representation(value: str) -> str:
    if value not in COCO_REPRESENTATIONS:
        raise ValueError(
            f"coco_representation must be one of {COCO_REPRESENTATIONS}, got {value!r}"
        )
    return value


def _mask_format(value: str) -> str:
    if value not in COCO_MASK_FORMATS:
        raise ValueError(
            f"coco_mask_format must be one of {COCO_MASK_FORMATS}, got {value!r}"
        )
    return value


def preflight_coco_export(
    representation: str = "both", mask_format: str = "rle"
) -> None:
    """Fail with the existing optional-decoder message before output mutation."""
    _representation(representation)
    _mask_format(mask_format)
    require_pycocotools()


def _task(value: str) -> str:
    if value not in COCO_TASKS:
        raise ValueError(f"unknown COCO export task {value!r}")
    return value


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _published_path(root: Path, row: Mapping[str, Any], field: str) -> Path:
    from .artifacts import _require_product_path

    value = str(row.get(field) or "")
    if field in ("mask_path", "support_path"):
        base = "masks" if value.startswith("masks/") else "labels"
    else:
        base = "regions"
    _require_product_path(root, value, base, str(row.get("image_key", "")))
    path = root / value
    digest = str(row.get(f"{field.removesuffix('_path')}_sha256") or "")
    if not path.is_file() or not digest or _sha256(path) != digest:
        raise ValueError(
            f"published prediction artifact {value!r} of {row.get('image_key')!r} "
            "does not match its committed digest"
        )
    return path


def _read_published(root: Path, row: Mapping[str, Any], *, regions: bool = True):
    from PIL import Image
    from .artifacts import decode_support

    mask_path = _published_path(root, row, "mask_path")
    support_path = _published_path(root, row, "support_path")
    with Image.open(mask_path) as image:
        labels = np.asarray(image)
    if labels.dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        raise ValueError("published prediction PNG must hold 8- or 16-bit ids")
    support = decode_support(json.loads(support_path.read_text(encoding="utf-8")))
    if labels.shape != support.shape:
        raise ValueError("published prediction support and PNG disagree")
    if int(labels[~support].max(initial=0)) != 0:
        raise ValueError("unsupported prediction pixels must carry storage fill 0")
    region_payload = None
    if regions:
        region_path = _published_path(root, row, "regions_path")
        region_payload = json.loads(region_path.read_text(encoding="utf-8"))
        if not isinstance(region_payload, Mapping):
            raise ValueError("published region record must be an object")
    return labels.astype(np.int32), support.astype(bool), region_payload


def _decode_rle(rle: Mapping[str, Any], width: int, height: int) -> np.ndarray:
    size = rle.get("size")
    if not isinstance(size, (list, tuple)) or list(size) != [height, width]:
        raise ValueError("published region RLE dimensions disagree with its image")
    counts = rle.get("counts")
    if isinstance(counts, str):
        counts = counts.encode("ascii")
    with quiet_pycocotools_decode():
        return np.asarray(
            require_pycocotools().decode({"size": [height, width], "counts": counts}),
            dtype=bool,
        )


def _rle_bbox_area(mask: np.ndarray) -> tuple[list[int], int]:
    return mask_bbox_area(mask)


def _schema(manifest: Mapping[str, Any], task: str):
    from .records import ClassSchema

    return ClassSchema.from_json(manifest["class_map"])


def _semantic_categories(schema) -> list[dict[str, Any]]:
    return [
        {"id": int(schema.source_ids[index - 1]), "name": schema.name_for(index)}
        for index in range(1, schema.class_count)
    ]


def _semantic_category_id(schema, class_id: int) -> int:
    if not 1 <= int(class_id) < schema.class_count:
        raise ValueError(f"semantic class id {class_id!r} is outside the class map")
    return int(schema.source_ids[int(class_id) - 1])


def _component_objects(regions: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    objects = regions.get("objects", [])
    if not isinstance(objects, list) or not all(isinstance(item, Mapping) for item in objects):
        raise ValueError("published region record objects must be an array of objects")
    return objects


def _score_for_mask(
    objects: list[Mapping[str, Any]], class_id: int | None = None
) -> tuple[float, str] | None:
    matching = [
        item
        for item in objects
        if class_id is None or int(item.get("class_id", 0)) == int(class_id)
    ]
    if not matching:
        return None
    bases = {str(item.get("score_basis", "")) for item in matching}
    if len(bases) != 1:
        return None
    basis = next(iter(bases))
    total = 0.0
    weight = 0
    for item in matching:
        area = int(item.get("area", 0))
        score = float(item.get("score", 0.0))
        total += score * area
        weight += area
    if weight <= 0:
        return None
    return total / weight, basis


def _annotation(
    *,
    image_id: int,
    category_id: int,
    segmentation: Mapping[str, Any],
    bbox: list[int],
    area: int,
    score: tuple[float, str] | None,
    extensions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "image_id": int(image_id),
        "category_id": int(category_id),
        "segmentation": copy.deepcopy(dict(segmentation)),
        "bbox": [int(value) for value in bbox],
        "area": int(area),
        "iscrowd": 0,
    }
    if score is not None:
        payload["score"] = float(score[0])
        payload["score_basis"] = str(score[1])
    if extensions:
        payload.update(copy.deepcopy(dict(extensions)))
    return payload


def _semantic_entries(
    labels: np.ndarray,
    support: np.ndarray,
    regions: Mapping[str, Any],
    schema,
):
    height, width = labels.shape
    objects = _component_objects(regions)
    merged: list[dict[str, Any]] = []
    components: list[dict[str, Any]] = []
    for class_id in sorted(int(value) for value in np.unique(labels[support])):
        if class_id == 0:
            continue
        mask = support & (labels == class_id)
        if not mask.any():
            continue
        rle = encode_rle_mask(mask)
        bbox, area = _rle_bbox_area(mask)
        merged.append(
            _annotation(
                image_id=0,
                category_id=_semantic_category_id(schema, class_id),
                segmentation=rle,
                bbox=bbox,
                area=area,
                score=_score_for_mask(objects, class_id),
            )
        )
    for obj in objects:
        class_id = int(obj.get("class_id", 0))
        category_id = _semantic_category_id(schema, class_id)
        rle = dict(obj["segmentation"])
        bbox = [int(value) for value in obj["bbox"]]
        area = int(obj["area"])
        components.append(
            _annotation(
                image_id=0,
                category_id=category_id,
                segmentation=rle,
                bbox=bbox,
                area=area,
                score=(float(obj["score"]), str(obj.get("score_basis", ""))),
                extensions={"component_id": str(obj.get("object_id", ""))},
            )
        )
    return merged, components


def _discovery_entries(
    labels: np.ndarray,
    support: np.ndarray,
    regions: Mapping[str, Any],
    schema,
):
    height, width = labels.shape
    objects = _component_objects(regions)
    merged: list[dict[str, Any]] = []
    components: list[dict[str, Any]] = []
    for obj in objects:
        candidate_id = str(obj.get("object_id", ""))
        rle = dict(obj["segmentation"])
        score = (float(obj["score"]), str(obj.get("score_basis", "")))
        merged.append(
            _annotation(
                image_id=0,
                category_id=1,
                segmentation=rle,
                bbox=[int(value) for value in obj["bbox"]],
                area=int(obj["area"]),
                score=score,
                extensions={"candidate_id": candidate_id},
            )
        )
        mask = _decode_rle(rle, width, height)
        from scipy.ndimage import label as label_components

        component_map, count = label_components(
            mask, structure=np.ones((3, 3), dtype=np.uint8)
        )
        for component_index in range(1, int(count) + 1):
            component_mask = component_map == component_index
            if not component_mask.any():
                continue
            bbox, area = _rle_bbox_area(component_mask)
            components.append(
                _annotation(
                    image_id=0,
                    category_id=1,
                    segmentation=encode_rle_mask(component_mask),
                    bbox=bbox,
                    area=area,
                    score=score,
                    extensions={
                        "candidate_id": candidate_id,
                        "component_id": f"{candidate_id}-component-{component_index:04d}",
                    },
                )
            )
    return merged, components


def _region_is_cross_image(manifest: Mapping[str, Any], schema) -> bool:
    provenance = manifest.get("provenance") or {}
    for key in ("mode", "region_mode", "prototype_mode"):
        value = str(provenance.get(key, ""))
        if value in ("cross-image", "cross_image", "prototype", "cross"):
            return True
        if value in ("single-image", "single_image", "local", "image-local"):
            return False
    names = tuple(schema.names)
    if names and all(name.startswith("cluster-") for name in names):
        suffixes = [name.removeprefix("cluster-") for name in names]
        if all(suffix.isdigit() for suffix in suffixes):
            return all(len(suffix) >= 4 for suffix in suffixes)
    return False


def _region_entries(
    labels: np.ndarray,
    support: np.ndarray,
    regions: Mapping[str, Any],
    schema,
    *,
    cross_image: bool,
):
    objects = _component_objects(regions)
    merged: list[dict[str, Any]] = []
    components: list[dict[str, Any]] = []
    extensions_for = (
        (lambda class_id: {"prototype_id": _semantic_category_id(schema, class_id)})
        if cross_image
        else (lambda class_id: {"image_local_cluster_id": int(class_id)})
    )
    category_for = (
        (lambda class_id: _semantic_category_id(schema, class_id))
        if cross_image
        else (lambda class_id: 1)
    )
    for class_id in sorted(int(value) for value in np.unique(labels[support])):
        if class_id == 0:
            continue
        mask = support & (labels == class_id)
        if not mask.any():
            continue
        bbox, area = _rle_bbox_area(mask)
        merged.append(
            _annotation(
                image_id=0,
                category_id=category_for(class_id),
                segmentation=encode_rle_mask(mask),
                bbox=bbox,
                area=area,
                score=_score_for_mask(objects, class_id),
                extensions=extensions_for(class_id),
            )
        )
    for obj in objects:
        class_id = int(obj.get("class_id", 0))
        components.append(
            _annotation(
                image_id=0,
                category_id=category_for(class_id),
                segmentation=dict(obj["segmentation"]),
                bbox=[int(value) for value in obj["bbox"]],
                area=int(obj["area"]),
                score=(float(obj["score"]), str(obj.get("score_basis", ""))),
                extensions={
                    **extensions_for(class_id),
                    "component_id": str(obj.get("object_id", "")),
                },
            )
        )
    return merged, components


def _info(
    task: str,
    representation: str,
    mask_format: str,
    polygon_stats: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    otuformer: dict[str, Any] = {
        "format": "otuformer-coco-instances",
        "task": task,
        "representation": representation,
        "mask_format": mask_format,
        "support_manifest": "prediction_manifest.json",
    }
    if mask_format == "polygon":
        stats = polygon_stats or {
            "hole_annotation_count": 0,
            "filled_hole_pixels": 0,
        }
        otuformer.update(
            {
                "polygon_fidelity": "exact_or_holes_filled",
                "hole_annotation_count": int(stats["hole_annotation_count"]),
                "filled_hole_pixels": int(stats["filled_hole_pixels"]),
            }
        )
    return {"otuformer": otuformer}


def publish_coco_exports(
    root: Path,
    *,
    task: str,
    manifest: Mapping[str, Any],
    representation: str = "both",
    mask_format: str = "rle",
) -> dict[str, Any]:
    """Write selected COCO instances files and return the manifest record."""
    representation = _representation(representation)
    mask_format = _mask_format(mask_format)
    task = _task(task)
    root = Path(root)
    schema = _schema(manifest, task)
    rows = [
        row
        for row in (manifest.get("images") or [])
        if isinstance(row, Mapping) and row.get("status") == "success"
    ]
    images: list[dict[str, Any]] = []
    categories: list[dict[str, Any]]
    region_cross_image = False
    if task == "semantic":
        categories = _semantic_categories(schema)
    elif task == "discovery":
        categories = [{"id": 1, "name": "foreground-candidate"}]
    else:
        region_cross_image = _region_is_cross_image(manifest, schema)
        categories = (
            [
                {"id": int(schema.source_ids[index - 1]), "name": schema.name_for(index)}
                for index in range(1, schema.class_count)
            ]
            if region_cross_image
            else [{"id": 1, "name": "discovered-region"}]
        )
    merged_annotations: list[dict[str, Any]] = []
    component_annotations: list[dict[str, Any]] = []
    for image_id, row in enumerate(rows, 1):
        labels, support, regions = _read_published(root, row)
        images.append(
            {
                "id": image_id,
                "file_name": str(row.get("image_key", "")),
                "width": int(labels.shape[1]),
                "height": int(labels.shape[0]),
                "support_path": str(row["support_path"]),
            }
        )
        if task == "semantic":
            merged, components = _semantic_entries(labels, support, regions, schema)
        elif task == "discovery":
            merged, components = _discovery_entries(labels, support, regions, schema)
        else:
            merged, components = _region_entries(
                labels,
                support,
                regions,
                schema,
                cross_image=region_cross_image,
            )
        for item in merged:
            item["image_id"] = image_id
        for item in components:
            item["image_id"] = image_id
        merged_annotations.extend(merged)
        component_annotations.extend(components)

    selected = {
        "both": ("merged", "components"),
        "merged": ("merged",),
        "components": ("components",),
    }[representation]
    selected_formats = {
        "rle": ("rle",),
        "polygon": ("polygon",),
        "both": ("rle", "polygon"),
    }[mask_format]
    dimensions = {
        int(image["id"]): (int(image["width"]), int(image["height"]))
        for image in images
    }

    def annotations_for(
        name: str, file_format: str
    ) -> tuple[list[dict[str, Any]], dict[str, int] | None]:
        source = merged_annotations if name == "merged" else component_annotations
        if file_format == "rle":
            return [dict(annotation) for annotation in source], None
        image_names = {
            int(image["id"]): str(image["file_name"]) for image in images
        }
        converted: list[dict[str, Any]] = []
        hole_annotation_count = 0
        filled_hole_pixels = 0
        for annotation in source:
            width, height = dimensions[int(annotation["image_id"])]
            mask = _decode_rle(
                annotation["segmentation"], width=width, height=height
            )
            try:
                polygons, filled_pixels = encode_polygon_mask(mask)
            except CocoExportError as exc:
                identity = ", ".join(
                    f"{key}={annotation[key]}"
                    for key in (
                        "candidate_id",
                        "component_id",
                        "image_local_cluster_id",
                        "prototype_id",
                    )
                    if key in annotation
                )
                suffix = f" ({identity})" if identity else ""
                raise CocoExportError(
                    exc.code,
                    f"{task} {name} polygon export failed for image "
                    f"{image_names[int(annotation['image_id'])]!r}{suffix}: "
                    f"{exc}; use --coco-mask-format rle to avoid polygon conversion",
                ) from exc
            if filled_pixels:
                filled_mask = decode_instance_mask(
                    {"segmentation": polygons}, width, height
                ).astype(bool)
                bbox, area = mask_bbox_area(filled_mask)
                updated = {
                    **annotation,
                    "segmentation": polygons,
                    "bbox": bbox,
                    "area": int(area),
                    "polygon_fidelity": "holes_filled",
                    "filled_hole_pixels": int(filled_pixels),
                }
                hole_annotation_count += 1
                filled_hole_pixels += int(filled_pixels)
            else:
                updated = {
                    **annotation,
                    "segmentation": polygons,
                }
            converted.append(updated)
        return converted, {
            "hole_annotation_count": hole_annotation_count,
            "filled_hole_pixels": filled_hole_pixels,
        }

    exports: dict[str, Any] = {}
    for name in selected:
        for file_format in selected_formats:
            annotations, polygon_stats = annotations_for(name, file_format)
            ordered_annotations = []
            for index, annotation in enumerate(annotations, 1):
                item = {"id": index, **annotation}
                ordered_annotations.append(item)
            document = build_coco_document(
                images=images,
                categories=categories,
                annotations=ordered_annotations,
                info=_info(task, name, file_format, polygon_stats),
            )
            if file_format == "rle":
                key = name
                filename = COCO_FILENAMES[name]
            else:
                key = f"{name}.polygon"
                filename = COCO_POLYGON_FILENAMES[name]
            metadata = write_coco_document(root / filename, document)
            entry: dict[str, Any] = {
                "path": filename,
                "sha256": metadata["sha256"],
                "annotation_count": metadata["annotation_count"],
                "category_count": metadata["category_count"],
            }
            if file_format == "polygon":
                assert polygon_stats is not None
                entry.update(
                    {
                        "hole_annotation_count": int(
                            polygon_stats["hole_annotation_count"]
                        ),
                        "filled_hole_pixels": int(
                            polygon_stats["filled_hole_pixels"]
                        ),
                    }
                )
            exports[key] = entry
    record: dict[str, Any] = {
        "representation": representation,
        "mask_format": mask_format,
        "exports": exports,
    }
    if mask_format in ("polygon", "both"):
        record["polygon_fidelity"] = "exact_or_holes_filled"
    return record


def validate_manifest_coco_exports(root: Path, manifest: Mapping[str, Any]) -> None:
    """Validate present additive COCO exports; historical manifests may omit them."""
    if "coco_exports" not in manifest:
        return
    payload = manifest.get("coco_exports")
    if not isinstance(payload, Mapping):
        raise ValueError("prediction manifest coco_exports must be an object")
    representation = payload.get("representation")
    if representation not in COCO_REPRESENTATIONS:
        raise ValueError("prediction manifest coco_exports representation is invalid")
    mask_format = payload.get("mask_format", "rle")
    if mask_format not in COCO_MASK_FORMATS:
        raise ValueError("prediction manifest coco_exports mask_format is invalid")
    selected = {
        "both": ("merged", "components"),
        "merged": ("merged",),
        "components": ("components",),
    }[representation]
    expected_paths: dict[str, str] = {}
    if mask_format in ("rle", "both"):
        for name in selected:
            expected_paths[name] = COCO_FILENAMES[name]
    if mask_format in ("polygon", "both"):
        if payload.get("polygon_fidelity") != "exact_or_holes_filled":
            raise ValueError("prediction manifest coco_exports polygon_fidelity is invalid")
        for name in selected:
            expected_paths[f"{name}.polygon"] = COCO_POLYGON_FILENAMES[name]
    elif "polygon_fidelity" in payload:
        raise ValueError("prediction manifest coco_exports polygon_fidelity is invalid")
    exports = payload.get("exports")
    if not isinstance(exports, Mapping) or set(exports) != set(expected_paths):
        raise ValueError("prediction manifest coco_exports inventory is incomplete")
    root = Path(root).resolve()
    for name in sorted(expected_paths):
        entry = exports.get(name)
        if not isinstance(entry, Mapping):
            raise ValueError(f"coco export {name!r} metadata must be an object")
        filename = expected_paths[name]
        if entry.get("path") != filename:
            raise ValueError(f"coco export {name!r} has an unexpected path")
        annotation_count = entry.get("annotation_count")
        category_count = entry.get("category_count")
        sha256 = entry.get("sha256")
        if (
            isinstance(annotation_count, bool)
            or not isinstance(annotation_count, int)
            or annotation_count < 0
            or isinstance(category_count, bool)
            or not isinstance(category_count, int)
            or category_count < 0
            or not isinstance(sha256, str)
            or len(sha256) != 64
        ):
            raise ValueError(f"coco export {name!r} has malformed metadata")
        if name.endswith(".polygon"):
            for field in ("hole_annotation_count", "filled_hole_pixels"):
                value = entry.get(field)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                ):
                    raise ValueError(f"coco export {name!r} has malformed metadata")
        path = root / filename
        if any(parent.is_symlink() for parent in (path, *path.parents) if parent.is_relative_to(root)):
            raise ValueError(f"coco export {name!r} traverses a symlink")
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"coco export {name!r} escapes the prediction product")
        if not path.is_file() or _sha256(path) != sha256:
            raise ValueError(
                f"coco export {filename} does not match its committed digest"
            )
