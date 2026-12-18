"""Descriptor normalization, disk pools, K-means and prototype artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from otuformer.downstream.segment.region_discovery import clustering
from otuformer.downstream.segment.region_discovery.clustering import (
    DescriptorPool,
    PrototypeArtifact,
    assign_descriptors,
    create_descriptor_pool,
    fit_prototypes,
    load_prototypes,
    normalize_descriptors,
    save_prototypes,
    validate_prototype_compatibility,
)
from otuformer.downstream.segment.region_discovery.part_dino import (
    RegionParams,
    pool_region_features,
)
from otuformer.vision.spatial_fusion import (
    fusion_output_channels,
    resolve_spatial_fusion,
)


def _metadata():
    recipe = resolve_spatial_fusion(
        ("blocks.0", "blocks.1"),
        (192, 192),
        kind="single-stage",
        aggregation="concat",
    )
    return {
        "format": "segment-region-prototypes",
        "method": "patch",
        "k": 2,
        "descriptor": "patch-descriptor",
        "feature_identity": {
            "mode": "checkpoint",
            "product_id": None,
            "layers": ["blocks.0", "blocks.1"],
            "source_widths": [192, 192],
            "norm": "backbone",
        },
        "aggregation_recipe": recipe.to_json(),
        "output_width": fusion_output_channels(recipe),
        "region_resolution": "model-view",
        "region_params": asdict(RegionParams()),
        "foreground_policy": "masked",
        "reference": {
            "requested": 2,
            "actual": 2,
            "seed": 42,
            "keys": ["a.png", "b.png"],
            "image_sha256": ["a" * 64, "b" * 64],
            "foreground_identities": [
                {"source": "alpha", "rule": "alpha>0"},
                {"source": "alpha", "rule": "alpha>0"},
            ],
        },
        "implementation": {
            "package_version": "0.12.0",
            "algorithm": "segment-region-clustering-v1",
        },
    }


def _artifact():
    metadata = _metadata()
    centers = np.zeros((2, metadata["output_width"]), dtype=np.float32)
    centers[0, 0] = 1.0
    centers[1, 1] = 1.0
    return PrototypeArtifact(centers=centers, metadata=metadata)


def test_normalize_descriptors_row_norms_and_rejects_bad_values():
    normalized = normalize_descriptors(
        np.array([[3.0, 4.0], [0.0, -5.0]], dtype=np.float32)
    )
    assert normalized.dtype == np.dtype(np.float32)
    assert normalized.flags.c_contiguous
    assert np.allclose(np.linalg.norm(normalized, axis=1), 1.0)
    assert np.allclose(normalized, [[0.6, 0.8], [0.0, -1.0]])
    single = normalize_descriptors(np.array([6.0, 8.0], dtype=np.float32))
    assert single.shape == (2,) and np.allclose(single, [0.6, 0.8])
    empty = normalize_descriptors(np.zeros((0, 3), dtype=np.float32))
    assert empty.shape == (0, 3)

    with pytest.raises(ValueError, match="zero"):
        normalize_descriptors(np.array([[0.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        normalize_descriptors(np.array([[np.nan, 1.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        normalize_descriptors(np.array([[np.inf, 1.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        normalize_descriptors(np.zeros((2, 2, 2), dtype=np.float32))


def test_assign_descriptors_returns_one_based_ids_and_cosine_scores():
    centers = np.array([[1.0, 0.0], [0.0, 1.0]])
    labels, scores = assign_descriptors(np.array([[0.8, 0.6]]), centers)
    assert labels.tolist() == [1]
    assert np.isclose(scores[0], 0.8)
    labels, scores = assign_descriptors(
        np.array([[0.0, 2.0], [2.0, 0.0], [-1.0, 0.0]]), centers
    )
    assert labels.tolist() == [2, 1, 2]
    assert np.allclose(scores, [1.0, 1.0, 0.0])
    labels, scores = assign_descriptors(np.array([[-1.0, -1.0]]), centers)
    assert labels.tolist() == [1]
    assert np.isclose(scores[0], -1.0 / np.sqrt(2.0))
    with pytest.raises(ValueError, match="zero"):
        assign_descriptors(np.array([[0.0, 0.0]]), centers)
    with pytest.raises(ValueError, match="channel"):
        assign_descriptors(np.ones((1, 3)), centers)
    with pytest.raises(ValueError):
        assign_descriptors(np.ones((0, 2)), np.zeros((1, 2)))


def test_descriptor_pool_is_disk_backed_chunked_and_complete(tmp_path):
    path = Path(tmp_path) / "pool.bin"
    pool = create_descriptor_pool(path, 3)
    assert isinstance(pool, DescriptorPool)
    assert pool.count == 0
    empty = pool.array()
    assert isinstance(empty, np.memmap)
    assert empty.shape == (0, 3)
    assert path.is_file()

    rows = normalize_descriptors(
        np.arange(18, dtype=np.float32).reshape(6, 3) + 1.0
    )
    pool.append(rows[:2])
    pool.append(rows[2:5])
    pool.append(rows[5:])
    mapped = pool.array()
    assert isinstance(mapped, np.memmap)
    assert mapped.shape == (6, 3)
    assert mapped.dtype == np.dtype(np.float32)
    assert mapped.flags.c_contiguous
    assert np.array_equal(mapped, rows)
    assert pool.count == 6
    assert path.read_bytes() == rows.tobytes(order="C")

    with pytest.raises(ValueError):
        pool.append(rows[:, :2])
    with pytest.raises(ValueError):
        pool.append(rows.astype(np.float64))
    noncontiguous = rows[:, ::1][:, ::-1]
    with pytest.raises(ValueError):
        pool.append(noncontiguous)
    pool.close()
    pool.close()
    assert np.array_equal(pool.array(), rows)
    with pytest.raises(ValueError):
        pool.append(rows)
    with create_descriptor_pool(path, 2) as replacement:
        assert replacement.count == 0 and replacement.array().shape == (0, 2)


def test_fit_prototypes_is_deterministic_complete_and_normalized(tmp_path, monkeypatch):
    rows = normalize_descriptors(
        np.array(
            [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]], dtype=np.float32
        )
    )
    centers = fit_prototypes(rows, k=2, seed=7)
    assert centers.shape == (2, 2)
    assert centers.dtype == np.dtype(np.float32)
    assert np.isfinite(centers).all()
    assert np.allclose(np.linalg.norm(centers, axis=1), 1.0)
    assert np.array_equal(centers, fit_prototypes(rows, k=2, seed=7))

    with pytest.raises(ValueError, match="at least"):
        fit_prototypes(rows, k=5, seed=1)
    with pytest.raises(ValueError, match="zero"):
        fit_prototypes(np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32), k=1, seed=1)
    with pytest.raises(ValueError, match="non-finite"):
        fit_prototypes(
            np.array([[np.nan, 0.0], [1.0, 0.0]], dtype=np.float32), k=1, seed=1
        )
    with pytest.raises(ValueError, match="normalized"):
        fit_prototypes(
            np.array([[100.0, 0.0], [0.0, 1.0]], dtype=np.float32), k=1, seed=1
        )
    one = fit_prototypes(
        normalize_descriptors(
            np.array([[100.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        ),
        k=1,
        seed=1,
    )
    assert np.allclose(np.linalg.norm(one, axis=1), 1.0)
    assert one[0, 0] > 0.5 and one[0, 1] > 0.5  # equalized inputs, not raw axis dominance

    pool = create_descriptor_pool(Path(tmp_path) / "fit.bin", 2)
    pool.append(rows)
    mapped = pool.array()
    captured: dict[str, object] = {}

    class FakeKMeans:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def fit(self, values):
            captured["input"] = values
            captured["rows"] = int(values.shape[0])
            self.cluster_centers_ = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
            self.labels_ = np.array([0, 0, 1, 1])
            return self

    monkeypatch.setattr(clustering, "MiniBatchKMeans", FakeKMeans)
    result = fit_prototypes(mapped, k=2, seed=9)
    assert captured["input"] is mapped
    assert captured["rows"] == 4
    assert captured["kwargs"] == {
        "n_clusters": 2,
        "random_state": 9,
        "n_init": 10,
        "batch_size": 4,
        "max_iter": 300,
    }
    assert np.array_equal(result, [[1.0, 0.0], [0.0, 1.0]])
    pool.close()

    class EmptyKMeans(FakeKMeans):
        def fit(self, values):
            self.cluster_centers_ = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
            self.labels_ = np.zeros(int(values.shape[0]), dtype=np.int32)
            return self

    monkeypatch.setattr(clustering, "MiniBatchKMeans", EmptyKMeans)
    with pytest.raises(ValueError, match="empty"):
        fit_prototypes(rows, k=2, seed=3)


def test_region_and_local_descriptor_normalization_contract():
    from otuformer.downstream.segment.region_discovery.geometry import FeatureBand

    local = normalize_descriptors(
        np.array([[10.0, 0.0], [1.0, 0.0], [0.0, 4.0]], dtype=np.float32)
    )
    assert np.allclose(np.linalg.norm(local, axis=1), 1.0)

    band = FeatureBand(
        y0=0,
        y1=1,
        values=np.array([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32),
        valid=np.ones((1, 2), dtype=bool),
    )
    regions, ids = pool_region_features(np.array([[1, 1]]), [band])
    assert ids == (1,)
    assert np.allclose(regions[0], np.array([1.0, 1.0]) / np.sqrt(2.0))
    assert np.allclose(np.linalg.norm(regions, axis=1), 1.0)
    assert np.array_equal(normalize_descriptors(regions), regions)


def test_prototype_npz_round_trip_exact_arrays_and_metadata(tmp_path):
    artifact = _artifact()
    path = tmp_path / "prototypes.npz"
    save_prototypes(path, artifact)
    loaded = load_prototypes(path)
    assert isinstance(loaded, PrototypeArtifact)
    assert loaded.centers.dtype == np.dtype(np.float32)
    assert np.array_equal(loaded.centers, artifact.centers)
    assert loaded.metadata == artifact.metadata
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {"centers", "metadata"}
        assert archive["centers"].dtype == np.dtype(np.float32)
        assert isinstance(json.loads(archive["metadata"].item().decode("utf-8")), dict)
    assert not list(tmp_path.glob("*.tmp"))


def test_prototype_loader_rejects_malformed_archive_and_metadata(tmp_path):
    artifact = _artifact()
    good = tmp_path / "good.npz"
    save_prototypes(good, artifact)
    metadata_bytes = np.load(good, allow_pickle=False)["metadata"].item()

    missing = tmp_path / "missing.npz"
    np.savez_compressed(missing, centers=artifact.centers)
    with pytest.raises(ValueError, match="exactly centers and metadata"):
        load_prototypes(missing)

    extra = tmp_path / "extra.npz"
    np.savez_compressed(extra, centers=artifact.centers, metadata=metadata_bytes, extra=1)
    with pytest.raises(ValueError, match="unknown"):
        load_prototypes(extra)

    wrong_dtype = tmp_path / "dtype.npz"
    np.savez_compressed(
        wrong_dtype,
        centers=artifact.centers.astype(np.float64),
        metadata=metadata_bytes,
    )
    with pytest.raises(ValueError, match="float32"):
        load_prototypes(wrong_dtype)

    wrong_shape = tmp_path / "shape.npz"
    np.savez_compressed(
        wrong_shape, centers=artifact.centers[0], metadata=metadata_bytes
    )
    with pytest.raises(ValueError, match="2-D"):
        load_prototypes(wrong_shape)

    mismatched_k = tmp_path / "mismatch.npz"
    np.savez_compressed(
        mismatched_k,
        centers=np.vstack([artifact.centers, artifact.centers[:1]]).astype(np.float32),
        metadata=metadata_bytes,
    )
    with pytest.raises(ValueError, match="metadata k"):
        load_prototypes(mismatched_k)

    for name, bad_centers in (
        ("nan", np.array([[np.nan, 1.0], [0.0, 1.0]], dtype=np.float32)),
        ("zero", np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32)),
    ):
        path = tmp_path / f"{name}.npz"
        np.savez_compressed(path, centers=bad_centers, metadata=metadata_bytes)
        with pytest.raises(ValueError):
            load_prototypes(path)

    corrupt = tmp_path / "corrupt.npz"
    np.savez_compressed(corrupt, centers=artifact.centers, metadata=np.asarray(b"{"))
    with pytest.raises(ValueError, match="JSON"):
        load_prototypes(corrupt)

    bad_metadata = _metadata()
    bad_metadata["extra"] = 1
    bad_path = tmp_path / "bad-meta.npz"
    payload = json.dumps(bad_metadata).encode("utf-8")
    np.savez_compressed(
        bad_path, centers=artifact.centers, metadata=np.asarray(payload)
    )
    with pytest.raises(ValueError, match="unknown"):
        load_prototypes(bad_path)
    with pytest.raises(ValueError, match="exact format"):
        save_prototypes(tmp_path / "bad-save.npz", PrototypeArtifact(artifact.centers, bad_metadata))


def test_centers_must_be_l2_normalized_in_save_and_load(tmp_path):
    artifact = _artifact()
    bad = PrototypeArtifact(artifact.centers * 10.0, artifact.metadata)
    with pytest.raises(ValueError, match="normalized"):
        save_prototypes(tmp_path / "bad.npz", bad)
    payload = json.dumps(artifact.metadata, separators=(",", ":")).encode("utf-8")
    path = tmp_path / "unnormalized.npz"
    np.savez_compressed(
        path, centers=artifact.centers * 10.0, metadata=np.asarray(payload)
    )
    with pytest.raises(ValueError, match="normalized"):
        load_prototypes(path)


def test_centers_width_must_match_recipe_output_width(tmp_path):
    artifact = _artifact()
    narrow = np.zeros((2, 2), dtype=np.float32)
    narrow[0, 0] = narrow[1, 1] = 1.0
    payload = json.dumps(artifact.metadata, separators=(",", ":")).encode("utf-8")
    with pytest.raises(ValueError, match="output_width"):
        save_prototypes(
            tmp_path / "narrow-save.npz",
            PrototypeArtifact(centers=narrow, metadata=artifact.metadata),
        )
    path = tmp_path / "narrow.npz"
    np.savez_compressed(path, centers=narrow, metadata=np.asarray(payload))
    with pytest.raises(ValueError, match="output_width"):
        load_prototypes(path)


def test_malformed_structured_metadata_and_overflow_numbers_are_rejected(tmp_path):
    artifact = _artifact()
    payload = np.load(_save_tmp(tmp_path, artifact), allow_pickle=False)["metadata"].item()
    mutations = {
        "recipe": lambda m: m.update({"aggregation_recipe": {}}),
        "resolution": lambda m: m.update({"region_resolution": "garbage"}),
        "params": lambda m: m.update({"region_params": {}}),
        "reference": lambda m: m.update({"reference": {}}),
        "implementation": lambda m: m.update({"implementation": {}}),
        "feature_identity": lambda m: m.update({"feature_identity": {}}),
        "output_width": lambda m: m.update({"output_width": m["output_width"] + 1}),
    }
    for name, mutate in mutations.items():
        metadata = json.loads(payload.decode("utf-8"))
        mutate(metadata)
        path = tmp_path / f"{name}.npz"
        np.savez_compressed(
            path,
            centers=artifact.centers,
            metadata=np.asarray(json.dumps(metadata).encode("utf-8")),
        )
        with pytest.raises(ValueError):
            load_prototypes(path)
        with pytest.raises(ValueError):
            save_prototypes(
                tmp_path / f"{name}-save.npz",
                PrototypeArtifact(artifact.centers, metadata),
            )

    overflow = payload.decode("utf-8").replace('"requested":2', '"requested":1e999')
    assert "1e999" in overflow
    path = tmp_path / "overflow.npz"
    np.savez_compressed(
        path, centers=artifact.centers, metadata=np.asarray(overflow.encode("utf-8"))
    )
    with pytest.raises(ValueError, match="non-finite"):
        load_prototypes(path)


def test_prototype_compatibility_accepts_provenance_only_changes_and_rejects_numerical(
    tmp_path,
):
    artifact = _artifact()
    metadata = artifact.metadata
    recipe = metadata["aggregation_recipe"]
    params = RegionParams()

    validate_prototype_compatibility(
        artifact,
        method="patch",
        k=2,
        feature_identity={
            "mode": "spatial-product",
            "product_id": "product-abc",
            "layers": ["blocks.0", "blocks.1"],
            "source_widths": [192, 192],
            "norm": "backbone",
        },
        aggregation_recipe=recipe,
        output_width=metadata["output_width"],
        region_resolution="model-view",
        region_params=params,
        foreground_policy="masked",
    )

    base = dict(
        method="patch",
        k=2,
        feature_identity={
            "mode": "checkpoint",
            "product_id": None,
            "layers": ["blocks.0", "blocks.1"],
            "source_widths": [192, 192],
            "norm": "backbone",
        },
        aggregation_recipe=recipe,
        output_width=metadata["output_width"],
        region_resolution="model-view",
        region_params=params,
        foreground_policy="masked",
    )
    mutations = {
        "method": {"method": "part-dino"},
        "k": {"k": 3},
        "foreground_policy": {"foreground_policy": "full_image"},
        "region_resolution": {"region_resolution": "original"},
        "region_params": {"region_params": {**asdict(params), "seed_distance": 3}},
        "feature_identity": {
            "feature_identity": {**base["feature_identity"], "norm": "none"}
        },
        "aggregation_recipe": {
            "aggregation_recipe": {**recipe, "aggregation": "mean"}
        },
        "output_width": {"output_width": base["output_width"] + 1},
    }
    for field, change in mutations.items():
        with pytest.raises(ValueError, match=field):
            validate_prototype_compatibility(artifact, **{**base, **change})

    loaded = load_prototypes(_save_tmp(tmp_path, artifact))
    validate_prototype_compatibility(
        loaded, **{**base}
    )


def _save_tmp(tmp_path: Path, artifact: PrototypeArtifact) -> Path:
    path = tmp_path / "loaded.npz"
    save_prototypes(path, artifact)
    return path
