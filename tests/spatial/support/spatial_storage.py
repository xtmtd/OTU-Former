"""Shared helpers extracted from `spatial_storage` tests."""

from __future__ import annotations

from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from otuformer.data.provenance import sha256_bytes
from otuformer.spatial.records import (
    FILENAME_MANIFEST,
    FILENAME_PROVENANCE,
    PATCH_COVERAGE,
    PATCH_VALID,
    PIXEL_COVERAGE,
    PIXEL_VALID,
    SpatialRecordError,
    SpatialSample,
    SpatialView,
    samples_from_records,
)
from otuformer.spatial.storage import (
    SpatialReader,
    SpatialWriter,
    open_spatial_product,
    read_selector_keys,
    resolve_stored_key,
)
from otuformer.vision.features import FeatureContract, LayerSpec
from otuformer.vision.geometry import GeometryOp, trace_operations


def _index_lines(root: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (root / "spatial_index.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]



def _tamper_array(root: Path, entry: dict, name: str, array: np.ndarray) -> None:
    """Rewrite one stored array and keep the descriptor/file hashes consistent."""
    from otuformer.spatial.storage import array_digest

    ref = entry["refs"][name]
    payload = root / ref["path"]
    with np.load(payload, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays[ref["key"]] = array
    import io

    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    payload.write_bytes(buffer.getvalue())
    entry["arrays"][name]["digest"] = array_digest(entry["arrays"][name]["role"], array)
    manifest_path = root / FILENAME_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for item in manifest["files"]:
        if item["path"] == ref["path"]:
            item["sha256"] = sha256_bytes(payload.read_bytes())
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")



def _rewrite_index(root: Path, entries: list[dict]) -> None:
    payload = b"".join(
        __import__("json").dumps(entry, sort_keys=True, separators=(",", ":")).encode()
        + b"\n"
        for entry in entries
    )
    (root / "spatial_index.jsonl").write_bytes(payload)
    manifest_path = root / FILENAME_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["index"]["sha256"] = sha256_bytes(payload)
    manifest["index"]["bytes"] = len(payload)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    write_envelope(root)


def write_envelope(root: Path, *, status: str = "completed") -> None:
    manifest = (root / FILENAME_MANIFEST).read_bytes()
    record = {
        "status": status,
        "artifacts": [
            {"path": FILENAME_MANIFEST, "sha256": sha256_bytes(manifest)},
        ],
    }
    (root / FILENAME_PROVENANCE).write_text(json.dumps(record, indent=2), encoding="utf-8")

