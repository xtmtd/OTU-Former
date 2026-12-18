"""Original-canvas foreground providers for region discovery.

Alpha foreground is available only from original RGBA pixels; COCO truth
foreground is a union of non-crowd, non-ignored selected-category masks with
explicit oracle provenance. Foreground membership never assigns cluster labels.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..records import SegmentRow

__all__ = ["ForegroundError", "ForegroundProvider", "ForegroundSupport"]

FOREGROUND_SOURCES = ("alpha", "coco_truth", "full_image")


class ForegroundError(ValueError):
    """Invalid or missing foreground provider input."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ForegroundSupport:
    mask: np.ndarray
    source: str
    identity: Mapping[str, object]

    def __post_init__(self) -> None:
        mask = np.asarray(self.mask)
        if mask.ndim != 2 or mask.dtype is not np.dtype(bool):
            raise ValueError("ForegroundSupport mask must be a Boolean 2-D array")
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("ForegroundSupport source must be a non-empty string")
        if not isinstance(self.identity, Mapping):
            raise ValueError("ForegroundSupport identity must be a mapping")
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "identity", dict(self.identity))


def _image_bytes(row: SegmentRow, image_root: Path | None) -> bytes:
    if row.image_snapshot is not None:
        from ....data.provenance import read_verified_bytes

        try:
            data = read_verified_bytes(row.image_snapshot)
        except Exception as exc:  # noqa: BLE001 - one stable foreground error
            raise ForegroundError(
                "unreadable_image", f"cannot read original image for {row.image_key!r}: {exc}"
            ) from exc
        if row.image_sha256:
            digest = hashlib.sha256(data).hexdigest()
            if digest != row.image_sha256:
                raise ForegroundError(
                    "image_identity_mismatch",
                    f"original image bytes for {row.image_key!r} do not match its identity",
                )
        return data
    if image_root is None:
        raise ForegroundError(
            "missing_original_image",
            f"original RGB/RGBA pixels are required for {row.image_key!r}; "
            "pass --input-images-dir or a bound image snapshot",
        )
    from ....data.paths import ReferenceError, resolve_reference
    from ....data.provenance import snapshot_bytes

    try:
        _key, path = resolve_reference(
            Path(image_root), row.image_key, basename_fallback=False
        )
    except ReferenceError as exc:
        raise ForegroundError("missing_original_image", str(exc)) from exc
    try:
        data, snapshot = snapshot_bytes(path)
    except OSError as exc:
        raise ForegroundError(
            "unreadable_image", f"cannot read original image for {row.image_key!r}: {exc}"
        ) from exc
    if row.image_sha256 and snapshot.sha256 != row.image_sha256:
        raise ForegroundError(
            "image_identity_mismatch",
            f"original image bytes for {row.image_key!r} do not match its identity",
        )
    return data


def _mask_digest(mask: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def _is_explicit_ignore(annotation: Mapping[str, Any]) -> bool:
    for key in ("ignore", "ignored"):
        value = annotation.get(key)
        if value is True:
            return True
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and int(value) != 0:
            return True
        if isinstance(value, str) and value.strip().lower() in ("1", "true", "yes"):
            return True
    return False


class ForegroundProvider:
    """Prepared foreground source returning one original-space mask per row."""

    def __init__(
        self,
        *,
        source: str,
        image_root: Path | None = None,
        identity: Mapping[str, object],
        coco_images: Mapping[str, tuple[int, int, Sequence[Mapping[str, Any]]]] | None = None,
        category_ids: frozenset[int] | None = None,
    ) -> None:
        self.source = source
        self.image_root = None if image_root is None else Path(image_root)
        self.identity = dict(identity)
        self._coco_images = dict(coco_images or {})
        self._category_ids = category_ids

    @classmethod
    def prepare(
        cls,
        source: str,
        *,
        image_root: Path | None = None,
        coco_foreground: Path | None = None,
        categories: Sequence[str] = (),
        input_bbox_format: str = "xywh",
    ) -> "ForegroundProvider":
        if source not in ("alpha", "coco_truth"):
            raise ForegroundError(
                "unsupported_foreground",
                f"foreground provider source must be alpha or coco_truth, got {source!r}",
            )
        if source == "alpha":
            identity = {
                "source": "alpha",
                "rule": "alpha>0",
                "policy": "alpha-gt-zero-v1",
            }
            return cls(
                source="alpha",
                image_root=image_root,
                identity=identity,
            )
        if coco_foreground is None:
            raise ForegroundError(
                "missing_coco_foreground",
                "coco_truth foreground requires a foreground COCO path",
            )
        from ....data.coco import CocoSourceError, index_coco, load_coco_source

        try:
            payload, snapshot = load_coco_source(Path(coco_foreground))
            index = index_coco(
                "instances",
                payload,
                snapshot,
                input_bbox_format=input_bbox_format,
            )
        except CocoSourceError as exc:
            raise ForegroundError(
                "invalid_foreground_coco",
                exc.issues[0].message if exc.issues else "foreground COCO source is invalid",
            ) from exc
        names_by_id: dict[int, str] = {}
        for category_id, category in index.categories_by_id.items():
            name = category.get("name")
            if isinstance(name, str) and name.strip():
                names_by_id[int(category_id)] = name.strip()
        selected_names = tuple(dict.fromkeys(str(name).strip() for name in categories))
        if selected_names:
            missing = sorted(set(selected_names) - set(names_by_id.values()))
            if missing:
                raise ForegroundError(
                    "invalid_categories",
                    f"unknown foreground categor(y/ies): {missing}",
                )
            selected_ids = frozenset(
                category_id
                for category_id, name in names_by_id.items()
                if name in selected_names
            )
        else:
            selected_ids = frozenset(names_by_id)
        key_map: dict[str, tuple[int, int, Sequence[Mapping[str, Any]]]] = {}
        from ....data.paths import normalize_key

        for image_id, image in index.images_by_id.items():
            file_name = image.get("file_name")
            if not isinstance(file_name, str) or not file_name.strip():
                continue
            # COCO sources are often supersets of a run's selection. Index by
            # normalized identity without requiring every unrelated file to exist;
            # an actually loaded row still has to resolve to one of these keys.
            key = normalize_key(file_name)
            if key in key_map:
                raise ForegroundError(
                    "duplicate_coco_image",
                    f"two COCO images resolve to the same key {key!r}",
                )
            key_map[key] = (
                int(image.get("width") or 0),
                int(image.get("height") or 0),
                tuple(index.annotations_by_image.get(int(image_id), ())),
            )
        identity = {
            "source": "coco_truth",
            "rule": "non-crowd-selected-category-union-v1",
            "oracle": True,
            "coco_sha256": snapshot.sha256,
            "categories": list(selected_names)
            if selected_names
            else sorted(names_by_id.values()),
            "selected_category_ids": sorted(int(value) for value in selected_ids),
            "input_bbox_format": str(input_bbox_format),
        }
        return cls(
            source="coco_truth",
            image_root=image_root,
            identity=identity,
            coco_images=key_map,
            category_ids=selected_ids,
        )

    def load(self, row: SegmentRow) -> ForegroundSupport:
        if self.source == "alpha":
            data = _image_bytes(row, self.image_root)
            from PIL import Image, UnidentifiedImageError

            try:
                with Image.open(BytesIO(data)) as image:
                    if "A" not in image.getbands():
                        raise ForegroundError(
                            "missing_alpha",
                            f"original image {row.image_key!r} has no alpha band; "
                            "alpha foreground requires RGBA pixels",
                        )
                    alpha = np.asarray(image.convert("RGBA"), dtype=np.uint8)[:, :, 3]
            except ForegroundError:
                raise
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                raise ForegroundError(
                    "unreadable_image",
                    f"cannot decode original image for {row.image_key!r}: {exc}",
                ) from exc
            if alpha.shape != (int(row.height), int(row.width)):
                raise ForegroundError(
                    "image_dimensions_mismatch",
                    f"decoded image shape {alpha.shape} does not match row identity",
                )
            mask = alpha > 0
            if not mask.any():
                raise ForegroundError(
                    "empty_foreground",
                    f"alpha foreground is empty for {row.image_key!r}",
                )
            identity = {
                **self.identity,
                "image_sha256": row.image_sha256,
                "mask_sha256": _mask_digest(mask),
            }
            return ForegroundSupport(mask=mask, source="alpha", identity=identity)

        if row.image_key in self._coco_images:
            entry = self._coco_images[row.image_key]
        else:
            from ....data.paths import normalize_key

            key = normalize_key(row.image_key)
            if key not in self._coco_images:
                raise ForegroundError(
                    "missing_foreground_image",
                    f"image {row.image_key!r} is not present in the foreground COCO source",
                )
            entry = self._coco_images[key]
        width, height, annotations = entry
        if (width, height) != (int(row.width), int(row.height)):
            raise ForegroundError(
                "conflicting_dimensions",
                f"foreground COCO declares {width}x{height} for {row.image_key!r}, "
                f"but the row is {row.width}x{row.height}",
            )
        mask = np.zeros((height, width), dtype=bool)
        selected = self._category_ids or frozenset()
        from ....data.masks import MaskDecodeError, decode_instance_mask

        for annotation in annotations:
            if int(annotation.get("iscrowd") or 0) == 1:
                continue
            if _is_explicit_ignore(annotation):
                continue
            if int(annotation.get("category_id", -1)) not in selected:
                continue
            try:
                decoded = decode_instance_mask(
                    dict(annotation), width, height
                ).astype(bool)
            except MaskDecodeError as exc:
                raise ForegroundError(
                    "invalid_foreground_mask",
                    f"cannot decode foreground annotation for {row.image_key!r}: {exc}",
                ) from exc
            mask |= decoded
        if not mask.any():
            raise ForegroundError(
                "empty_foreground",
                f"selected foreground union is empty for {row.image_key!r}",
            )
        identity = {
            **self.identity,
            "image_sha256": row.image_sha256,
            "mask_sha256": _mask_digest(mask),
        }
        return ForegroundSupport(mask=mask, source="coco_truth", identity=identity)
