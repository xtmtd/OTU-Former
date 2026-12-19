"""Positional basis estimation, debiased view math and basis artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from otuformer.constants import IMAGENET_MEAN, IMAGENET_STD
from otuformer.downstream.segment.exemplar.positional import (
    POSITIONAL_BASIS_SCHEMA_VERSION,
    ZERO_INPUT_RULE,
    PositionalBasis,
    SpatialFeatureModule,
    apply_positional_view,
    basis_feature_identity,
    build_positional_basis,
    load_basis,
    normalize_spatial_features,
    normalized_zero_input,
    numerical_rank,
    write_basis,
)
from otuformer.vision.spatial_fusion import resolve_spatial_fusion


def _identity(
    *,
    channels: int,
    input_hw: tuple[int, int],
    grid_hw: tuple[int, int],
    layers: tuple[str, ...] | None = None,
    widths: tuple[int, ...] | None = None,
    checkpoint_sha256: str = "a" * 64,
    branch: str = "teacher",
) -> dict:
    layers = layers or ("blocks.11",)
    widths = widths or (channels,)
    return {
        "mode": "checkpoint",
        "product_id": None,
        "checkpoint_sha256": checkpoint_sha256,
        "branch": branch,
        "model_name": "vit_tiny_patch16_224",
        "source_preset": "last" if len(layers) == 1 else None,
        "layers": list(layers),
        "source_widths": list(widths),
        "norm": "backbone",
        "norm_module": {"path": "norm", "qualname": "LayerNorm"},
        "epsilon": 1e-6,
        "l2": False,
        "norm_order": "per-layer",
        "l2_order": "per-layer",
        "input_hw": list(input_hw),
        "patch_hw": [
            input_hw[0] // grid_hw[0],
            input_hw[1] // grid_hw[1],
        ],
        "grid_hw": list(grid_hw),
        "position": None,
        "normalization": {
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "space": "rgb01",
        },
        "prefix_tokens": 1,
        "register_tokens": 0,
        "added_register_tokens": 0,
        "eval_transform": "whole-specimen-pad",
    }


class _FakeSource:
    def __init__(self, features: torch.Tensor, *, online: bool = True, seed: int = 1):
        self.features = features
        self.online = online
        self.calls: list[torch.Tensor] = []
        self.identity = _identity(
            channels=int(features.shape[1]),
            input_hw=(int(features.shape[2]) * 16, int(features.shape[3]) * 16),
            grid_hw=(int(features.shape[2]), int(features.shape[3])),
            widths=(int(features.shape[1]),),
        )
        self.recipe = resolve_spatial_fusion(
            tuple(self.identity["layers"]),
            tuple(int(value) for value in self.identity["source_widths"]),
            kind="single-stage",
            aggregation="per-layer",
        )
        self._seed = seed

    @property
    def channels(self) -> int:
        return int(self.features.shape[1])

    @property
    def grid_hw(self) -> tuple[int, int]:
        return (int(self.features.shape[2]), int(self.features.shape[3]))

    @property
    def input_hw(self) -> tuple[int, int]:
        return (int(self.identity["input_hw"][0]), int(self.identity["input_hw"][1]))

    def basis_feature_identity(self) -> dict:
        return basis_feature_identity(self.identity, self.recipe.to_json())

    def encode_normalized(self, images: torch.Tensor) -> torch.Tensor:
        self.calls.append(images.detach().clone())
        return self.features.clone()


def _random_features(channels: int, grid: tuple[int, int], *, seed: int = 7) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(1, channels, grid[0], grid[1], generator=generator)


def _small_basis() -> tuple[_FakeSource, PositionalBasis]:
    source = _FakeSource(_random_features(32, (6, 6)))
    basis = build_positional_basis(source, image_size=96)
    return source, basis


def _save_raw(path: Path, *, metadata, vectors, singular_values) -> Path:
    np.savez(
        path,
        vectors=vectors,
        singular_values=singular_values,
        metadata=metadata,
    )
    return path


def _base_payload(basis: PositionalBasis) -> tuple[dict, np.ndarray, np.ndarray]:
    return (
        json.loads(json.dumps(basis.metadata)),
        basis.vectors.numpy().copy(),
        basis.singular_values.numpy().copy(),
    )


def test_normalized_zero_input_matches_official_imagenet_formula():
    tensor = normalized_zero_input(16)
    assert tensor.shape == (1, 3, 16, 16)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    assert torch.equal(tensor, torch.zeros_like(tensor).sub(mean).div(std))
    # Values are the already-normalized zero image; a second ImageNet
    # normalization would produce a different tensor.
    double_normalized = (tensor - mean) / std
    assert not torch.allclose(tensor, double_normalized)
    with pytest.raises(ValueError, match="image_size"):
        normalized_zero_input(0)
    with pytest.raises(ValueError, match="image_size"):
        normalized_zero_input((4, 0))
    with pytest.raises(ValueError, match="dtype"):
        normalized_zero_input(8, dtype=torch.int64)


def test_numerical_rank_uses_strict_tolerance_scale():
    # D=P=16, sigma_max=1.0; float32 tolerance = 16 * eps(float32).
    eps = float(torch.finfo(torch.float32).eps)
    tol = 16 * eps
    diagonal = torch.zeros(16, dtype=torch.float32)
    diagonal[:5] = torch.tensor([1.0, 1e-5, tol * 0.5, tol * 4.0, 0.0], dtype=torch.float32)
    matrix = torch.diag(diagonal)
    # Strict comparison counts 1.0, 1e-5 and 4*tol but not 0.5*tol.
    assert numerical_rank(matrix, dtype=torch.float32) == 3
    zero = torch.zeros((5, 5), dtype=torch.float32)
    assert numerical_rank(zero, dtype=torch.float32) == 0
    # Exact tolerance equality is excluded by the strict comparison: with
    # sigma_max=1, D=P=4, tolerance is 4*eps(dtype).
    for dtype in (torch.float32, torch.float64):
        tolerance = 4 * float(torch.finfo(dtype).eps)
        boundary = torch.zeros(4, 4, dtype=dtype)
        boundary[0, 0] = 1.0
        boundary[1, 1] = tolerance * 2.0
        boundary[2, 2] = tolerance
        boundary[3, 3] = tolerance / 2.0
        singular = torch.linalg.svdvals(boundary)
        assert int((singular > tolerance).sum()) == 2
        assert int((singular >= tolerance).sum()) == 3
        assert numerical_rank(boundary, dtype=dtype) == 2
    with pytest.raises(ValueError, match="2-D"):
        numerical_rank(torch.zeros(4, dtype=torch.float32), dtype=torch.float32)
    with pytest.raises(ValueError, match="dtype"):
        numerical_rank(torch.zeros((2, 2)), dtype=torch.float16)
    with pytest.raises(ValueError, match="non-finite"):
        numerical_rank(torch.tensor([[float("nan"), 0.0]]), dtype=torch.float32)


def test_build_basis_passes_already_normalized_zero_to_shared_boundary():
    features = _random_features(32, (6, 6))
    source = _FakeSource(features)
    basis = build_positional_basis(source, image_size=96)
    assert len(source.calls) == 1
    assert torch.equal(source.calls[0], normalized_zero_input(96))
    assert basis.metadata["schema_version"] == POSITIONAL_BASIS_SCHEMA_VERSION
    assert basis.metadata["zero_input"]["rule"] == ZERO_INPUT_RULE
    assert basis.metadata["channels"] == 32
    assert basis.metadata["positions"] == 36
    assert basis.metadata["candidate_ranks"] == [4, 8, 16]
    assert basis.channels == 32 and basis.max_candidate == 16
    # The basis is computed once and reused across many feature batches.
    tokens = torch.randn(5, 11, 32)
    first = apply_positional_view(tokens, basis, rank=8)
    second = apply_positional_view(tokens, basis, rank=8)
    assert torch.equal(first, second)
    assert len(source.calls) == 1


def test_build_basis_matches_real_left_singular_subspace_and_orientation():
    features = _random_features(32, (6, 6), seed=11)
    source = _FakeSource(features)
    basis = build_positional_basis(source, image_size=96)
    flat = features[0].reshape(32, 36)
    normalized = torch.nn.functional.normalize(flat, p=2, dim=0, eps=1e-12)
    centered = normalized - normalized.mean(dim=1, keepdim=True)
    u, singular, _wh = torch.linalg.svd(centered, full_matrices=False)
    # The SVD sign convention is not fixed; compare the spanned subspace and
    # channel-space orientation (D rows, not positions).
    assert basis.vectors.shape == (32, 16)
    overlap = basis.vectors.T @ u[:, :16]
    singular_overlap = torch.linalg.svdvals(overlap)
    assert torch.allclose(singular_overlap, torch.ones(16), atol=1e-5)
    assert torch.allclose(basis.singular_values, singular, atol=1e-5)
    rank = int((singular > max(32, 36) * torch.finfo(torch.float32).eps * singular[0]).sum())
    assert basis.numerical_rank == rank
    assert basis.candidates == (4, 8, 16)
    # Column orthonormality in channel space.
    gram = basis.vectors.T @ basis.vectors
    assert torch.allclose(gram, torch.eye(16), atol=1e-5)
    assert basis.metadata["input_hw"] == [96, 96]
    assert basis.metadata["grid_hw"] == [6, 6]
    assert basis.metadata["svd"] == {
        "method": "torch.linalg.svd",
        "dtype": "float32",
        "full_matrices": False,
    }
    tol_record = basis.metadata["numerical_rank_tolerance"]
    assert tol_record["formula"] == "max(D,P)*eps(dtype)*sigma_max"
    assert abs(tol_record["value"] - max(32, 36) * torch.finfo(torch.float32).eps * float(singular[0])) < 1e-12


def test_candidate_filtering_and_no_candidate_failure():
    # 768 channels and a 24x24 grid admit the official s=500 candidate.
    source = _FakeSource(_random_features(768, (24, 24)))
    basis = build_positional_basis(source, image_size=384)
    assert basis.candidates == (96, 192, 384, 500)
    assert basis.vectors.shape == (768, 500)
    assert basis.numerical_rank <= 575
    assert 500 in basis.candidates

    # 192 channels on a 2x2 grid have no legal candidate at all.
    tiny = _FakeSource(_random_features(192, (2, 2)))
    with pytest.raises(ValueError, match="no legal positional basis rank candidate"):
        build_positional_basis(tiny, image_size=32)

    # 192 channels on a 6x6 grid keep only floor(D/8)=24.
    medium = _FakeSource(_random_features(192, (6, 6)))
    medium_basis = build_positional_basis(medium, image_size=96)
    assert medium_basis.candidates == (24,)
    assert medium_basis.vectors.shape == (192, 24)

    # 100 channels on a 6x6 grid keep 12 and 25 but not 50 (> rank bound 35).
    half = _FakeSource(_random_features(100, (6, 6)))
    half_basis = build_positional_basis(half, image_size=96)
    assert half_basis.candidates == (12, 25)

    # Tiny channel counts drop non-positive and duplicate candidates.
    few = _FakeSource(_random_features(2, (6, 6)))
    few_basis = build_positional_basis(few, image_size=96)
    assert few_basis.candidates == (1,)


def test_build_rejects_offline_source_and_mismatched_size():
    offline = _FakeSource(_random_features(32, (6, 6)), online=False)
    with pytest.raises(ValueError, match="online checkpoint"):
        build_positional_basis(offline, image_size=96)
    source = _FakeSource(_random_features(32, (6, 6)))
    with pytest.raises(ValueError, match="image_size"):
        build_positional_basis(source, image_size=64)


def test_apply_positional_view_projects_and_renormalizes():
    _source, basis = _small_basis()
    generator = torch.Generator().manual_seed(3)
    features = torch.randn(4, 7, 32, generator=generator)
    rank = 8
    result = apply_positional_view(features, basis, rank=rank)
    columns = basis.vectors[:, :rank]
    normalized = torch.nn.functional.normalize(features, p=2, dim=-1)
    expected = normalized - (normalized @ columns) @ columns.T
    expected = torch.nn.functional.normalize(expected, p=2, dim=-1)
    assert torch.allclose(result, expected, atol=1e-5)
    assert torch.allclose(torch.linalg.vector_norm(result, dim=-1), torch.ones(4, 7), atol=1e-5)
    # Projection onto the retained subspace is (numerically) zero.
    residual = result @ columns
    assert torch.allclose(residual, torch.zeros_like(residual), atol=1e-5)
    # A different legal rank changes the projection; illegal ranks are rejected.
    assert not torch.allclose(apply_positional_view(features, basis, rank=4), result)
    for bad in (0, 5, 32, -8, True, 2.0):
        with pytest.raises(ValueError, match="rank"):
            apply_positional_view(features, basis, rank=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="channel"):
        apply_positional_view(torch.randn(2, 31), basis, rank=4)
    with pytest.raises(ValueError, match="non-finite"):
        apply_positional_view(torch.tensor([[float("inf")] * 32]), basis, rank=4)


def test_normalize_spatial_features_validates_and_normalizes():
    values = torch.tensor([[3.0, 4.0], [0.0, 2.0]])
    normalized = normalize_spatial_features(values)
    assert torch.allclose(normalized, torch.tensor([[0.6, 0.8], [0.0, 1.0]]))
    zeros = normalize_spatial_features(torch.zeros(2, 2))
    assert torch.equal(zeros, torch.zeros(2, 2))
    with pytest.raises(ValueError, match="non-finite"):
        normalize_spatial_features(torch.tensor([[float("nan"), 1.0]]))
    for bad_epsilon in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="epsilon"):
            normalize_spatial_features(torch.zeros(1, 2), epsilon=bad_epsilon)
    assert torch.isfinite(normalize_spatial_features(torch.zeros(1, 2))).all()


def test_basis_artifact_round_trip_and_metadata(tmp_path):
    source, basis = _small_basis()
    path = tmp_path / "basis.npz"
    write_basis(path, basis)
    loaded = load_basis(path, expected_feature_identity=source.basis_feature_identity())
    assert torch.equal(loaded.vectors, basis.vectors)
    assert torch.equal(loaded.singular_values, basis.singular_values)
    assert loaded.numerical_rank == basis.numerical_rank
    assert loaded.candidates == basis.candidates
    assert loaded.metadata == basis.metadata
    assert loaded.identity() == source.basis_feature_identity()
    # The stored file is readable with allow_pickle=False and holds the
    # proposed keys plus UTF-8 JSON metadata scalar.
    with np.load(path, allow_pickle=False) as payload:
        assert set(payload.files) == {"vectors", "singular_values", "metadata"}
        metadata_array = payload["metadata"]
        assert metadata_array.ndim == 0
        decoded = json.loads(str(metadata_array.item()))
        assert decoded["schema_version"] == POSITIONAL_BASIS_SCHEMA_VERSION
        assert decoded["source_snapshot"]["checkpoint_sha256"] == "a" * 64
        assert decoded["zero_input"]["mean"] == list(IMAGENET_MEAN)
        assert decoded["zero_input"]["std"] == list(IMAGENET_STD)
        assert decoded["candidate_ranks"] == [4, 8, 16]


def test_load_basis_rejects_wrong_expected_identity_and_recipe(tmp_path):
    source, basis = _small_basis()
    path = tmp_path / "basis.npz"
    write_basis(path, basis)
    expected = source.basis_feature_identity()
    wrong_identity = json.loads(json.dumps(expected))
    wrong_identity["feature_identity"]["checkpoint_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="feature identity"):
        load_basis(path, expected_feature_identity=wrong_identity)
    wrong_branch = json.loads(json.dumps(expected))
    wrong_branch["feature_identity"]["branch"] = "student"
    with pytest.raises(ValueError, match="feature identity"):
        load_basis(path, expected_feature_identity=wrong_branch)
    wrong_recipe = json.loads(json.dumps(expected))
    wrong_recipe["feature_recipe"]["aggregation"] = "mean"
    with pytest.raises(ValueError, match="feature recipe"):
        load_basis(path, expected_feature_identity=wrong_recipe)
    with pytest.raises(ValueError, match="feature_identity"):
        load_basis(path, expected_feature_identity={})


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda m, v, s: m.update(schema_version="otuformer.exemplar.positional-basis.v2"), "schema_version"),
        (lambda m, v, s: m.update(checkpoint_sha256="b" * 64), "checkpoint_sha256"),
        (lambda m, v, s: m.update(branch="student"), "branch"),
        (lambda m, v, s: m.update(channels=31), "channels"),
        (lambda m, v, s: m.update(positions=12), "positions"),
        (lambda m, v, s: m.update(input_hw=[64, 64]), "input_hw"),
        (lambda m, v, s: m.update(grid_hw=[5, 6]), "grid_hw"),
        (lambda m, v, s: m["svd"].update(dtype="float64"), "dtype"),
        (lambda m, v, s: m["zero_input"].update(rule="other"), "zero_input"),
        (lambda m, v, s: m["zero_input"].update(mean=[0.5, 0.5, 0.5]), "zero_input"),
        (lambda m, v, s: m["numerical_rank_tolerance"].update(value=1.0), "tolerance"),
        (lambda m, v, s: m.update(numerical_rank=99), "numerical_rank"),
        (lambda m, v, s: m.update(candidate_ranks=[4, 8]), "candidate_ranks"),
        (lambda m, v, s: m.update(candidate_ranks=[4, 8, 16, 32]), "candidate_ranks"),
        (lambda m, v, s: m.update(extra="field"), "schema"),
        (lambda m, v, s: m.pop("source_snapshot"), "schema"),
    ],
)
def test_load_basis_rejects_malformed_metadata(tmp_path, mutate, match):
    source, basis = _small_basis()
    metadata, vectors, singular = _base_payload(basis)
    mutate(metadata, vectors, singular)
    path = tmp_path / "bad.npz"
    _save_raw(
        path,
        metadata=json.dumps(metadata),
        vectors=vectors,
        singular_values=singular,
    )
    with pytest.raises(ValueError, match=match):
        load_basis(path, expected_feature_identity=source.basis_feature_identity())


def test_load_basis_rejects_malformed_arrays_and_pickle(tmp_path):
    source, basis = _small_basis()
    expected = source.basis_feature_identity()
    metadata, vectors, singular = _base_payload(basis)

    def _write(name, **overrides):
        values = {
            "metadata": json.dumps(metadata),
            "vectors": vectors,
            "singular_values": singular,
        }
        values.update(overrides)
        return _save_raw(tmp_path / name, **values)

    path = _write("shape.npz", vectors=vectors[:, :8].copy())
    with pytest.raises(ValueError, match="shape"):
        load_basis(path, expected_feature_identity=expected)

    bad = vectors.copy()
    bad[0, 0] = np.nan
    path = _write("nan.npz", vectors=bad)
    with pytest.raises(ValueError, match="finite"):
        load_basis(path, expected_feature_identity=expected)

    bad = vectors.copy()
    bad[:, 0] = 0.0
    bad[:, 1] = 1.0
    path = _write("ortho.npz", vectors=bad)
    with pytest.raises(ValueError, match="orthonormal"):
        load_basis(path, expected_feature_identity=expected)

    bad_singular = singular.copy()
    bad_singular[0] = -1.0
    path = _write("singular.npz", singular_values=bad_singular)
    with pytest.raises(ValueError, match="singular_values"):
        load_basis(path, expected_feature_identity=expected)

    path = _write("dtype.npz", vectors=vectors.astype(np.float64))
    with pytest.raises(ValueError, match="dtype"):
        load_basis(path, expected_feature_identity=expected)

    path = tmp_path / "pickle.npz"
    np.savez(
        path,
        vectors=vectors,
        singular_values=singular,
        metadata=np.array({"schema_version": "x"}, dtype=object),
    )
    with pytest.raises(ValueError):
        load_basis(path, expected_feature_identity=expected)

    path = tmp_path / "not-object.npz"
    path.write_bytes(b"not an npz")
    with pytest.raises(ValueError, match="cannot read"):
        load_basis(path, expected_feature_identity=expected)

    path = tmp_path / "extra.npz"
    np.savez(
        path,
        vectors=vectors,
        singular_values=singular,
        metadata=json.dumps(metadata),
        extra=vectors,
    )
    with pytest.raises(ValueError, match="keys"):
        load_basis(path, expected_feature_identity=expected)

    path = tmp_path / "scalar.npz"
    _save_raw(
        path,
        metadata=np.array(["x", "y"]),
        vectors=vectors,
        singular_values=singular,
    )
    with pytest.raises(ValueError, match="0-d"):
        load_basis(path, expected_feature_identity=expected)


def test_write_basis_validates_payload_and_path_safety(tmp_path):
    source, basis = _small_basis()
    expected = source.basis_feature_identity()

    bad_vectors = basis.vectors.clone()
    bad_vectors[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        write_basis(
            tmp_path / "bad.npz",
            PositionalBasis(
                vectors=bad_vectors,
                singular_values=basis.singular_values,
                numerical_rank=basis.numerical_rank,
                candidates=basis.candidates,
                metadata=basis.metadata,
            ),
        )
    assert not (tmp_path / "bad.npz").exists()

    missing = tmp_path / "missing" / "basis.npz"
    with pytest.raises(ValueError, match="parent"):
        write_basis(missing, basis)

    target_dir = tmp_path / "as_dir"
    target_dir.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        write_basis(target_dir, basis)

    real = tmp_path / "real.npz"
    write_basis(real, basis)
    link = tmp_path / "link.npz"
    link.symlink_to(real)
    with pytest.raises(ValueError, match="symlink"):
        load_basis(link, expected_feature_identity=expected)
    with pytest.raises(ValueError, match="symlink"):
        write_basis(link, basis)

    link_dir = tmp_path / "linkdir"
    link_dir.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symlink"):
        write_basis(link_dir / "from_link.npz", basis)
    with pytest.raises(ValueError, match="symlink"):
        load_basis(link_dir / "real.npz", expected_feature_identity=expected)

    with pytest.raises(ValueError, match="\\.\\."):
        write_basis(tmp_path / ".." / "escape.npz", basis)
    with pytest.raises(ValueError, match="readable file|parent"):
        load_basis(tmp_path / "absent.npz", expected_feature_identity=expected)


def test_shared_feature_module_estimates_basis_from_zero_checkpoint_input(tmp_path):
    from tests.downstream.segment.support.segment_features import _checkpoint, _state
    from otuformer.downstream.segment.features import prepare_source

    size = 96
    checkpoint = _checkpoint(
        tmp_path / "ssl.pth", {"teacher": _state(2, size=size)}, size=size
    )
    with prepare_source(
        checkpoint=checkpoint,
        purpose="regions",
        extract_size=size,
        device="cpu",
        layer_preset="last",
    ) as source:
        recipe = resolve_spatial_fusion(
            tuple(source.layers),
            tuple(int(value) for value in source.source_widths),
            kind="single-stage",
            aggregation="per-layer",
        )
        module = SpatialFeatureModule(source, recipe)
        zero = normalized_zero_input(size)
        features = module.encode_normalized(zero)
        assert features.shape == (1, int(source.source_widths[0]), 6, 6)
        assert torch.isfinite(features).all()
        basis = build_positional_basis(module, image_size=size)
        assert basis.channels == int(source.source_widths[0])
        assert basis.positions == 36
        assert basis.candidates == (24,)
        assert basis.vectors.shape == (basis.channels, 24)
        assert torch.allclose(
            basis.vectors.T @ basis.vectors,
            torch.eye(24),
            atol=1e-5,
        )
        assert basis.metadata["checkpoint_sha256"] == source.identity["checkpoint_sha256"]
        assert basis.metadata["feature_identity"] == json.loads(
            json.dumps(source.identity)
        )
        assert basis.metadata["source_snapshot"]["branch"] == "teacher"
        # The module rejects learned or non-single-stage fusion.
        learned = resolve_spatial_fusion(
            ("blocks.10", "blocks.11"),
            (int(source.source_widths[0]), int(source.source_widths[0])),
            kind="single-stage",
            aggregation="weighted-sum",
        )
        with pytest.raises(ValueError, match="weighted-sum"):
            SpatialFeatureModule(source, learned)
        with pytest.raises(ValueError, match="single-stage"):
            SpatialFeatureModule(
                source,
                resolve_spatial_fusion(
                    ("blocks.10", "blocks.11"),
                    (int(source.source_widths[0]), int(source.source_widths[0])),
                    kind="same-grid",
                    aggregation="per-layer",
                ),
            )
