"""Descriptor normalization, disk-backed pools, K-means and prototype artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import zipfile
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from ....vision.spatial_fusion import SpatialFusionRecipe, fusion_output_channels

__all__ = [
    "DescriptorPool",
    "PrototypeArtifact",
    "assign_descriptors",
    "create_descriptor_pool",
    "fit_prototypes",
    "load_prototypes",
    "normalize_descriptors",
    "save_prototypes",
    "validate_prototype_compatibility",
]

METADATA_KEYS = frozenset(
    {
        "format",
        "method",
        "k",
        "descriptor",
        "feature_identity",
        "aggregation_recipe",
        "output_width",
        "region_resolution",
        "region_params",
        "foreground_policy",
        "reference",
        "implementation",
    }
)
PROTOTYPE_FORMAT = "segment-region-prototypes"
_MAPPING_METADATA = (
    "feature_identity",
    "aggregation_recipe",
    "region_params",
    "reference",
    "implementation",
)


class DescriptorPool:
    """Append-only float32 row store backed by a mapped file."""

    def __init__(self, path: Path, width: int) -> None:
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError("descriptor pool width must be a positive integer")
        self.path = Path(path)
        self.width = int(width)
        self._count = 0
        self._closed = False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row_bytes = self.width * np.dtype(np.float32).itemsize
        self._row_bytes = row_bytes
        self._handle = open(self.path, "w+b")
        self._handle.seek(0)

    @property
    def count(self) -> int:
        return self._count

    def append(self, values: np.ndarray) -> None:
        if self._closed:
            raise ValueError("descriptor pool is closed")
        array = np.asarray(values)
        if array.ndim != 2 or array.shape[1] != self.width:
            raise ValueError(
                f"descriptor rows must have shape [N, {self.width}]"
            )
        if array.dtype != np.dtype(np.float32):
            raise ValueError("descriptor rows must have dtype float32")
        if not array.flags.c_contiguous:
            raise ValueError("descriptor rows must be C-contiguous")
        rows = int(array.shape[0])
        if rows == 0:
            return
        self._handle.seek(self._count * self._row_bytes)
        self._handle.write(array.tobytes(order="C"))
        self._count += rows
        self._handle.flush()

    def array(self) -> np.memmap:
        """Return a C-order read-only memmap over exactly the appended rows."""
        if self._count == 0 and self.path.stat().st_size < self._row_bytes:
            # numpy needs a non-empty backing file even for shape (0, width).
            # This placeholder is overwritten by the first real append.
            placeholder = np.zeros(self.width, dtype=np.float32).tobytes()
            if self._handle is not None and not self._handle.closed:
                self._handle.seek(0)
                self._handle.write(placeholder)
                self._handle.flush()
            else:
                with open(self.path, "r+b") as handle:
                    handle.seek(0)
                    handle.write(placeholder)
        if self._handle is not None and not self._handle.closed:
            self._handle.flush()
        return np.memmap(
            self.path,
            dtype=np.float32,
            mode="r",
            shape=(self._count, self.width),
            order="C",
        )

    def close(self) -> None:
        if self._handle is not None and not self._handle.closed:
            self._handle.flush()
            self._handle.close()
        self._closed = True

    def __enter__(self) -> "DescriptorPool":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def create_descriptor_pool(path: Path, width: int) -> DescriptorPool:
    """Create a fresh disk-backed descriptor pool, truncating any old file."""
    return DescriptorPool(path, width)


@dataclass(frozen=True)
class PrototypeArtifact:
    centers: np.ndarray
    metadata: Mapping[str, Any]


def _normalized_float64(values: Any, what: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim not in (1, 2):
        raise ValueError(f"{what} must be a 1-D or 2-D array")
    if np.iscomplexobj(array) or array.dtype == np.dtype(bool):
        raise ValueError(f"{what} must hold real numbers")
    try:
        floating = array.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} must hold real numbers") from exc
    if not np.isfinite(floating).all():
        raise ValueError(f"{what} contains non-finite values")
    norms = np.linalg.norm(floating, axis=-1)
    if not np.isfinite(norms).all() or (norms <= 0.0).any():
        raise ValueError(f"{what} contains a zero or non-finite norm")
    return floating / norms[..., None]


def normalize_descriptors(values: np.ndarray) -> np.ndarray:
    """L2-normalize each descriptor and return C-order float32 rows."""
    normalized = _normalized_float64(values, "descriptors")
    return np.ascontiguousarray(normalized, dtype=np.float32)


def _validate_descriptor_array(descriptors: Any) -> np.ndarray:
    if isinstance(descriptors, np.memmap):
        array: np.ndarray = descriptors
    else:
        array = np.asarray(descriptors)
        if not np.issubdtype(array.dtype, np.floating):
            array = array.astype(np.float32)
    if array.ndim != 2:
        raise ValueError("descriptors must be a 2-D [N, D] array")
    if array.shape[1] <= 0:
        raise ValueError("descriptors need at least one channel")
    return array


def _validate_pool_blocks(array: np.ndarray) -> None:
    rows = int(array.shape[0])
    chunk = 4096
    for start in range(0, rows, chunk):
        block = np.asarray(array[start : start + chunk], dtype=np.float64)
        if not np.isfinite(block).all():
            raise ValueError("descriptors contain non-finite values")
        norms = np.linalg.norm(block, axis=1)
        if not np.isfinite(norms).all() or (norms <= 0.0).any():
            raise ValueError("descriptors contain a zero or non-finite norm")
        if not np.allclose(norms, 1.0, rtol=1e-4, atol=1e-5):
            raise ValueError(
                "prototype fitting requires L2-normalized descriptor rows; "
                "normalize the pool before fitting"
            )


def _occupied_cluster_count(
    model: Any,
    array: np.ndarray,
    centers: np.ndarray,
    *,
    k: int,
) -> int:
    labels = getattr(model, "labels_", None)
    rows = int(array.shape[0])
    if labels is not None:
        labels_array = np.asarray(labels)
        if labels_array.ndim == 1 and labels_array.shape[0] == rows:
            return len(np.unique(labels_array))
    # A test double or older estimator may omit labels_; verify occupancy by
    # nearest-center assignment without materializing the full distance matrix.
    occupied: set[int] = set()
    centers64 = np.asarray(centers, dtype=np.float64)
    for start in range(0, rows, 4096):
        block = np.asarray(array[start : start + 4096], dtype=np.float64)
        distances = (
            (block * block).sum(axis=1)[:, None]
            + (centers64 * centers64).sum(axis=1)[None, :]
            - 2.0 * (block @ centers64.T)
        )
        occupied.update(int(value) for value in np.unique(np.argmin(distances, axis=1)))
    return len(occupied)


def fit_prototypes(
    descriptors: np.ndarray,
    *,
    k: int,
    seed: int,
) -> np.ndarray:
    """Fit complete-pool Euclidean MiniBatchKMeans and return normalized centers."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    array = _validate_descriptor_array(descriptors)
    n_units = int(array.shape[0])
    if n_units < k:
        raise ValueError(
            f"prototype fitting needs at least k={k} eligible units, got {n_units}"
        )
    _validate_pool_blocks(array)
    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=seed,
        n_init=10,
        batch_size=min(4096, n_units),
        max_iter=300,
    )
    model.fit(array)
    centers = np.asarray(model.cluster_centers_, dtype=np.float64)
    if centers.ndim != 2 or centers.shape != (k, int(array.shape[1])):
        raise ValueError("K-means returned centers with an unexpected shape")
    if not np.isfinite(centers).all():
        raise ValueError("K-means returned non-finite centers")
    occupied = _occupied_cluster_count(
        model, array, centers, k=k
    )
    if occupied != k:
        raise ValueError(
            f"K-means produced {occupied} occupied cluster(s), expected {k}; "
            "empty clusters are rejected"
        )
    norms = np.linalg.norm(centers, axis=1)
    if not np.isfinite(norms).all() or (norms <= 0.0).any():
        raise ValueError("K-means returned a zero or non-finite center norm")
    normalized = centers / norms[:, None]
    return np.ascontiguousarray(normalized, dtype=np.float32)


def assign_descriptors(
    descriptors: np.ndarray,
    centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign rows by maximum cosine similarity; return 1-based ids and scores."""
    descriptors_array = _validate_descriptor_array(descriptors)
    centers_array = np.asarray(centers)
    if centers_array.ndim != 2 or centers_array.shape[0] < 1:
        raise ValueError("centers must be a non-empty 2-D [K, D] array")
    if descriptors_array.shape[1] != centers_array.shape[1]:
        raise ValueError("descriptors and centers disagree on channel count")
    if isinstance(centers_array, np.memmap):
        centers_typed = centers_array
    elif not np.issubdtype(centers_array.dtype, np.floating):
        centers_typed = centers_array.astype(np.float32)
    else:
        centers_typed = centers_array
    centers_norm = _normalized_float64(centers_typed, "centers")
    rows = int(descriptors_array.shape[0])
    labels = np.empty(rows, dtype=np.int32)
    scores = np.empty(rows, dtype=np.float64)
    if rows == 0:
        return labels, scores
    for start in range(0, rows, 4096):
        block = _normalized_float64(
            np.asarray(descriptors_array[start : start + 4096], dtype=np.float64),
            "descriptors",
        )
        similarity = block @ centers_norm.T
        winners = np.argmax(similarity, axis=1)
        labels[start : start + len(block)] = winners + 1
        scores[start : start + len(block)] = similarity[
            np.arange(len(block)), winners
        ]
    return labels, scores


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"metadata value of type {type(value).__name__} is not JSON serializable")


def _json_metadata(metadata: Mapping[str, Any]) -> bytes:
    try:
        text = json.dumps(
            dict(metadata),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
            default=_json_default,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"prototype metadata is not finite JSON: {exc}") from exc
    return text.encode("utf-8")


def _validate_json_values(value: Any, path: str) -> None:
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"prototype metadata {path} contains a non-finite number")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_json_values(item, f"{path}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"prototype metadata {path} has a non-string key")
            _validate_json_values(item, f"{path}.{key}")
        return
    raise ValueError(
        f"prototype metadata {path} has non-JSON value type {type(value).__name__}"
    )


def _positive_pair(value: Any, field: str) -> None:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in value)
    ):
        raise ValueError(f"prototype metadata feature_identity.{field} must be two positive integers")


def _validate_feature_identity(identity: Any) -> None:
    from ..model_io import FEATURE_IDENTITY_FIELDS

    if not isinstance(identity, Mapping) or not identity:
        raise ValueError("prototype metadata feature_identity must be a non-empty object")
    unknown = set(identity) - set(FEATURE_IDENTITY_FIELDS)
    if unknown:
        raise ValueError(
            f"prototype metadata feature_identity has unknown fields: {sorted(unknown)}"
        )
    if "mode" in identity and identity["mode"] not in ("checkpoint", "spatial-product"):
        raise ValueError("feature_identity.mode must be checkpoint or spatial-product")
    if "product_id" in identity and identity["product_id"] is not None and not isinstance(
        identity["product_id"], str
    ):
        raise ValueError("feature_identity.product_id must be text or null")
    if "layers" in identity:
        layers = identity["layers"]
        if (
            not isinstance(layers, (list, tuple))
            or not layers
            or any(not isinstance(path, str) or not path for path in layers)
        ):
            raise ValueError("feature_identity.layers must be a non-empty list of block paths")
    if "source_widths" in identity:
        widths = identity["source_widths"]
        if (
            not isinstance(widths, (list, tuple))
            or not widths
            or any(isinstance(w, bool) or not isinstance(w, int) or w <= 0 for w in widths)
        ):
            raise ValueError("feature_identity.source_widths must be positive integers")
        if "layers" in identity and len(widths) != len(identity["layers"]):
            raise ValueError("feature_identity.source_widths must align with layers")
    for field in ("checkpoint_sha256", "branch", "model_name"):
        if field in identity and (
            not isinstance(identity[field], str) or not identity[field]
        ):
            raise ValueError(f"feature_identity.{field} must be non-empty text")
    if "source_preset" in identity and identity["source_preset"] is not None and (
        not isinstance(identity["source_preset"], str)
    ):
        raise ValueError("feature_identity.source_preset must be text or null")
    if "norm" in identity and identity["norm"] not in ("backbone", "none"):
        raise ValueError("feature_identity.norm must be backbone or none")
    for field in ("input_hw", "patch_hw", "grid_hw"):
        if field in identity:
            _positive_pair(identity[field], field)
    if "norm_module" in identity and identity["norm_module"] is not None and not isinstance(
        identity["norm_module"], Mapping
    ):
        raise ValueError("feature_identity.norm_module must be an object or null")
    if "epsilon" in identity:
        epsilon = identity["epsilon"]
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not math.isfinite(float(epsilon))
            or float(epsilon) <= 0
        ):
            raise ValueError("feature_identity.epsilon must be a positive finite number")
    if "l2" in identity and identity["l2"] is not False:
        raise ValueError("feature_identity.l2 must be false")
    for field in ("norm_order", "l2_order"):
        if field in identity and identity[field] != "per-layer":
            raise ValueError(f"feature_identity.{field} must be per-layer")
    if "eval_transform" in identity and identity["eval_transform"] != "whole-specimen-pad":
        raise ValueError("feature_identity.eval_transform must be whole-specimen-pad")
    for field in ("normalization", "position"):
        if field in identity and identity[field] is not None and not isinstance(
            identity[field], Mapping
        ):
            raise ValueError(f"feature_identity.{field} must be an object")
    for field in ("prefix_tokens", "register_tokens", "added_register_tokens"):
        if field in identity and (
            isinstance(identity[field], bool)
            or not isinstance(identity[field], int)
            or identity[field] < 0
        ):
            raise ValueError(f"feature_identity.{field} must be a non-negative integer")


def _validate_region_params(value: Any) -> None:
    if not isinstance(value, Mapping):
        raise ValueError("prototype metadata region_params must be an object")
    allowed = {"ramp_width", "seed_distance", "min_region_area", "max_atomic_regions"}
    required = {"ramp_width", "seed_distance", "min_region_area"}
    if set(value) - allowed or not required <= set(value):
        raise ValueError("prototype metadata region_params fields are invalid")
    for field, minimum in (
        ("ramp_width", 1),
        ("seed_distance", 0),
        ("min_region_area", 0),
        ("max_atomic_regions", 1),
    ):
        if field in value:
            item = value[field]
            if isinstance(item, bool) or not isinstance(item, int) or item < minimum:
                raise ValueError(
                    f"prototype metadata region_params.{field} must be an integer >= {minimum}"
                )


def _validate_reference(value: Any) -> None:
    if not isinstance(value, Mapping):
        raise ValueError("prototype metadata reference must be an object")
    required = {
        "requested",
        "actual",
        "seed",
        "keys",
        "image_sha256",
        "foreground_identities",
    }
    if set(value) != required:
        raise ValueError("prototype metadata reference fields are invalid")
    requested, actual, seed = value["requested"], value["actual"], value["seed"]
    if (
        isinstance(requested, bool)
        or not isinstance(requested, int)
        or requested < 1
        or isinstance(actual, bool)
        or not isinstance(actual, int)
        or actual < 0
        or actual > requested
        or isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed < 0
    ):
        raise ValueError("prototype metadata reference counts/seed are invalid")
    for field in ("keys", "image_sha256", "foreground_identities"):
        item = value[field]
        if not isinstance(item, (list, tuple)) or len(item) != actual:
            raise ValueError(
                f"prototype metadata reference.{field} must be a list of actual={actual} entries"
            )
    if any(not isinstance(item, str) or not item for item in value["keys"]):
        raise ValueError("prototype metadata reference.keys must be non-empty strings")
    if any(not isinstance(item, str) or not item for item in value["image_sha256"]):
        raise ValueError("prototype metadata reference.image_sha256 must be non-empty strings")


def _validate_implementation(value: Any) -> None:
    if not isinstance(value, Mapping) or not value:
        raise ValueError("prototype metadata implementation must be a non-empty object")
    _validate_json_values(value, "implementation")

    def has_text(item: Any) -> bool:
        if isinstance(item, str):
            return bool(item)
        if isinstance(item, Mapping):
            return any(has_text(child) for child in item.values())
        if isinstance(item, (list, tuple)):
            return any(has_text(child) for child in item)
        return False

    if not has_text(value):
        raise ValueError("prototype metadata implementation has no text identifiers")


def _validate_metadata(
    metadata: Any,
    *,
    centers_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    if not isinstance(metadata, Mapping):
        raise ValueError("prototype metadata must be a JSON object")
    keys = set(metadata)
    if keys != METADATA_KEYS:
        missing = sorted(METADATA_KEYS - keys)
        unknown = sorted(keys - METADATA_KEYS)
        raise ValueError(
            "prototype metadata fields do not match the exact format"
            + (f"; missing {missing}" if missing else "")
            + (f"; unknown {unknown}" if unknown else "")
        )
    _validate_json_values(metadata, "metadata")
    if metadata["format"] != PROTOTYPE_FORMAT:
        raise ValueError(
            f"prototype format must be {PROTOTYPE_FORMAT!r}, got {metadata['format']!r}"
        )
    if metadata["method"] not in ("patch", "part-dino"):
        raise ValueError("prototype method must be patch or part-dino")
    k = metadata["k"]
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("prototype k must be a positive integer")
    if not isinstance(metadata["descriptor"], str) or not metadata["descriptor"]:
        raise ValueError("prototype descriptor must be a non-empty string")
    for field in _MAPPING_METADATA:
        if not isinstance(metadata[field], Mapping):
            raise ValueError(f"prototype metadata {field} must be an object")
    _validate_feature_identity(metadata["feature_identity"])
    recipe_payload = metadata["aggregation_recipe"]
    try:
        recipe = SpatialFusionRecipe.from_json(recipe_payload)
    except ValueError as exc:
        raise ValueError(
            f"prototype metadata aggregation_recipe is not a valid SpatialFusionRecipe: {exc}"
        ) from exc
    if recipe.kind != "single-stage" or recipe.aggregation not in (
        "per-layer",
        "mean",
        "concat",
    ):
        raise ValueError(
            "prototype aggregation_recipe must be a supported fixed single-stage recipe"
        )
    _validate_region_params(metadata["region_params"])
    _validate_reference(metadata["reference"])
    _validate_implementation(metadata["implementation"])
    output_width = metadata["output_width"]
    if (
        isinstance(output_width, bool)
        or not isinstance(output_width, int)
        or output_width <= 0
    ):
        raise ValueError("prototype output_width must be a positive integer")
    if output_width != int(fusion_output_channels(recipe)):
        raise ValueError(
            "prototype output_width must equal the aggregation recipe's fused width"
        )
    if metadata["region_resolution"] not in ("model-view", "original"):
        raise ValueError(
            "prototype region_resolution must be model-view or original"
        )
    if metadata["foreground_policy"] not in ("masked", "full_image"):
        raise ValueError("prototype foreground_policy must be masked or full_image")
    if centers_shape is not None:
        if centers_shape[0] != k:
            raise ValueError(
                f"prototype centers have {centers_shape[0]} rows but metadata k={k}"
            )
        if centers_shape[1] <= 0:
            raise ValueError("prototype centers need at least one channel")
        if centers_shape[1] != output_width:
            raise ValueError(
                "prototype centers width must equal the aggregation recipe's fused "
                f"output_width ({output_width}), got {centers_shape[1]}"
            )
    return dict(metadata)


def _validate_centers(centers: Any) -> np.ndarray:
    array = np.asarray(centers)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError("prototype centers must be a non-empty 2-D array")
    if array.dtype != np.dtype(np.float32):
        raise ValueError("prototype centers must have dtype float32")
    floating = array.astype(np.float64, copy=False)
    if not np.isfinite(floating).all():
        raise ValueError("prototype centers contain non-finite values")
    norms = np.linalg.norm(floating, axis=1)
    if not np.isfinite(norms).all() or (norms <= 0.0).any():
        raise ValueError("prototype centers contain a zero or non-finite norm")
    if not np.allclose(norms, 1.0, rtol=1e-4, atol=1e-5):
        raise ValueError("prototype centers must be L2-normalized rows")
    return np.ascontiguousarray(array, dtype=np.float32)


def save_prototypes(path: Path, artifact: PrototypeArtifact) -> None:
    """Validate and atomically write exactly centers + UTF-8 JSON metadata."""
    if not isinstance(artifact, PrototypeArtifact):
        raise ValueError("artifact must be a PrototypeArtifact")
    centers = _validate_centers(artifact.centers)
    metadata = _validate_metadata(artifact.metadata, centers_shape=centers.shape)
    payload = _json_metadata(metadata)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez_compressed(
                handle,
                centers=centers,
                metadata=np.asarray(payload),
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_prototypes(path: Path) -> PrototypeArtifact:
    """Read, validate and return one prototype .npz without pickle."""
    target = Path(path)
    try:
        archive = np.load(target, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("prototype artifact must be an .npz archive")
        try:
            files = set(archive.files)
            if files != {"centers", "metadata"}:
                missing = sorted({"centers", "metadata"} - files)
                unknown = sorted(files - {"centers", "metadata"})
                raise ValueError(
                    "prototype archive fields must be exactly centers and metadata"
                    + (f"; missing {missing}" if missing else "")
                    + (f"; unknown {unknown}" if unknown else "")
                )
            centers = np.array(
                archive["centers"], dtype=archive["centers"].dtype, copy=True
            )
            raw_metadata = np.array(archive["metadata"], copy=True)
        finally:
            archive.close()
    except ValueError:
        raise
    except (OSError, EOFError, zipfile.BadZipFile, KeyError) as exc:
        raise ValueError(f"cannot read prototype artifact: {exc}") from exc
    centers = _validate_centers(centers)
    if raw_metadata.dtype == np.dtype(np.uint8) and raw_metadata.ndim == 1:
        raw_bytes = raw_metadata.tobytes()
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("prototype metadata is not UTF-8") from exc
    else:
        if raw_metadata.ndim != 0:
            raise ValueError("prototype metadata must be one UTF-8 JSON scalar")
        if raw_metadata.dtype.kind == "S":
            raw = raw_metadata.item()
            try:
                text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
            except UnicodeDecodeError as exc:
                raise ValueError("prototype metadata is not UTF-8") from exc
        elif raw_metadata.dtype.kind == "U":
            text = str(raw_metadata.item())
        else:
            raise ValueError("prototype metadata must be UTF-8 JSON bytes or text")
    try:
        def reject_constant(value: str):
            raise ValueError(f"non-finite JSON number {value}")

        def unique_pairs(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"duplicate JSON key {key!r}")
                result[key] = value
            return result

        metadata = json.loads(
            text, parse_constant=reject_constant, object_pairs_hook=unique_pairs
        )
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"prototype metadata is not valid JSON: {exc}") from exc
    metadata = _validate_metadata(metadata, centers_shape=centers.shape)
    return PrototypeArtifact(centers=centers, metadata=metadata)


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if hasattr(value, "to_json") and callable(getattr(value, "to_json")):
        return _plain(value.to_json())
    if is_dataclass(value) and not isinstance(value, type):
        return _plain(asdict(value))
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _strip_provenance_feature(identity: Any) -> Any:
    if not isinstance(identity, Mapping):
        return identity
    return {
        key: value
        for key, value in identity.items()
        if key not in ("mode", "product_id")
    }


def validate_prototype_compatibility(
    artifact: PrototypeArtifact | Mapping[str, Any],
    *,
    method: str | None,
    k: int | None,
    feature_identity: Mapping[str, Any],
    aggregation_recipe: Mapping[str, Any],
    output_width: int,
    region_resolution: str | None,
    region_params: Mapping[str, Any],
    foreground_policy: str,
) -> None:
    """Compare prototype metadata with the resolved numerical configuration."""
    metadata = (
        artifact.metadata
        if isinstance(artifact, PrototypeArtifact)
        else artifact
    )
    metadata = _validate_metadata(metadata)
    mismatches: list[str] = []
    expected_pairs = (
        ("method", metadata.get("method"), method),
        ("k", metadata.get("k"), k),
        (
            "feature_identity",
            _strip_provenance_feature(metadata.get("feature_identity")),
            _strip_provenance_feature(feature_identity),
        ),
        (
            "aggregation_recipe",
            _plain(metadata.get("aggregation_recipe")),
            _plain(aggregation_recipe),
        ),
        ("output_width", metadata.get("output_width"), output_width),
        ("region_resolution", metadata.get("region_resolution"), region_resolution),
        (
            "region_params",
            _plain(metadata.get("region_params")),
            _plain(region_params),
        ),
        ("foreground_policy", metadata.get("foreground_policy"), foreground_policy),
    )
    for field, expected, actual in expected_pairs:
        if expected != actual:
            mismatches.append(f"{field}: stored {expected!r} != requested {actual!r}")
    if mismatches:
        raise ValueError(
            "prototype compatibility mismatch: " + "; ".join(mismatches)
        )
