"""Shared fixtures for exemplar matching tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from otuformer.data.provenance import snapshot_bytes
from otuformer.downstream.segment.records import SegmentRow
from tests.downstream.segment.support.fixtures import (
    annotation,
    coco_source,
    image_entry,
    polygon,
    rle_mask,
    write_csv,
    write_image,
    write_json,
)


def write_mask(path: Path, *, size=(16, 16), box=(2, 2, 10, 10)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.zeros((size[1], size[0]), dtype=np.uint8)
    x0, y0, x1, y1 = box
    values[y0:y1, x0:x1] = 255
    Image.fromarray(values, mode="L").save(path)
    return path


def build_reference_manifest(
    root: Path,
    *,
    keys=("ref-a", "ref-b"),
    supports=("mask", "box", "point"),
    species=("spA", "spA"),
    species_condition="same-species",
    concept="Head",
    dataset_id="Lucaninae-v2",
    conditions=None,
    annotations=None,
    extra=None,
    size=(16, 16),
) -> tuple[Path, dict]:
    root.mkdir(parents=True, exist_ok=True)
    conditions = conditions or [
        {"support_type": "mask", "reference_mode": "multi-shot", "fusion_mode": "prototype"}
    ]
    references = []
    for index, key in enumerate(keys):
        image_relative = f"images/{key}.png"
        image_path = root / image_relative
        write_image(image_path, size=size, color=(30 + index * 20, 80, 150))
        entry = {
            "image_key": key,
            "image": image_relative,
            "annotation_id": annotations[index] if annotations is not None else index + 1,
            "width": size[0],
            "height": size[1],
        }
        if species is not None and index < len(species) and species[index] is not None:
            entry["species"] = species[index]
        if "mask" in supports:
            mask_relative = f"masks/{key}.png"
            write_mask(
                root / mask_relative,
                size=size,
                box=(2 + index, 2, size[0] - 4, size[1] - 4),
            )
            entry["mask"] = mask_relative
        if "box" in supports:
            entry["box_xyxy"] = [1.0, 1.0, float(size[0] - 2), float(size[1] - 2)]
        if "point" in supports:
            entry["point_xy"] = [float(size[0] / 2), float(size[1] / 2)]
        if extra and key in extra:
            entry.update(extra[key])
        references.append(entry)
    payload = {
        "schema_version": "otuformer.exemplar.references.v1",
        "dataset_id": dataset_id,
        "concept": concept,
        "species_condition": species_condition,
        "selection": {"rule": "manifest-order"},
        "references": references,
        "exclusions": [],
        "calibration_conditions": conditions,
    }
    path = root / "manifest.json"
    write_json(path, payload)
    return path, payload


def write_target_images(
    images_root: Path,
    keys=("t1.png", "t2.png"),
    *,
    size=(16, 16),
    species: dict[str, str] | None = None,
    selection_name: str | None = "targets.csv",
) -> tuple[Path | None, dict[str, Path]]:
    images_root.mkdir(parents=True, exist_ok=True)
    paths = {}
    for index, key in enumerate(keys):
        path = images_root / key
        write_image(path, size=size, color=(40 + index * 30, 90, 140))
        paths[key] = path
    selection = None
    if selection_name:
        header = ["image", "species"] if species is not None else ["image"]
        rows = []
        for key in keys:
            row = [key]
            if species is not None:
                row.append(species.get(key, ""))
            rows.append(row)
        selection = write_csv(images_root / selection_name, header, rows)
    return selection, paths


def write_calibration_fixture(
    images_root: Path,
    *,
    concept="Head",
    keys=("cal1.png", "cal2.png"),
    size=(16, 16),
    species: dict[str, str] | None = None,
    category_name: str | None = None,
    positive: dict[str, bool] | None = None,
    statuses: dict[str, str] | None = None,
    prefix: str = "calibration",
) -> tuple[Path, Path]:
    images = []
    annotations = []
    selection_rows = []
    category_name = category_name or concept
    for index, key in enumerate(keys):
        write_image(images_root / key, size=size, color=(120, 30 + index * 20, 60))
        images.append(image_entry(index + 1, key, size[0], size[1]))
        is_positive = True if positive is None else positive.get(key, True)
        if is_positive:
            annotations.append(
                annotation(
                    index + 1,
                    index + 1,
                    1,
                    [polygon(2, 2, size[0] - 4, size[1] - 4)],
                    bbox=(2, 2, size[0] - 4, size[1] - 4),
                    area=float((size[0] - 4) * (size[1] - 4)),
                )
            )
        row = [key, (statuses or {}).get(key, "complete")]
        if species is not None:
            row.append(species.get(key, ""))
        selection_rows.append(row)
    header = ["image", "annotation_status"] + (["species"] if species is not None else [])
    selection = write_csv(images_root.parent / f"{prefix}.csv", header, selection_rows)
    coco = write_json(
        images_root.parent / f"{prefix}.coco.json",
        coco_source(
            images,
            annotations,
            categories=[{"id": 1, "name": category_name}],
        ),
    )
    return selection, coco


def rows_for_paths(paths: dict[str, Path], *, keys: dict[str, str] | None = None) -> list[SegmentRow]:
    rows = []
    for key, path in paths.items():
        data, snapshot = snapshot_bytes(path)
        from PIL import Image
        import io

        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
        rows.append(
            SegmentRow(
                image_key=(keys or {}).get(key, key),
                width=width,
                height=height,
                image_sha256=snapshot.sha256,
                image_snapshot=snapshot,
                metadata={},
                annotations=(),
            )
        )
    return rows
