"""Shared spatial source transport parity and online-frozen behavior."""

from __future__ import annotations

import torch

from otuformer.vision.spatial_source import (
    SpatialFeatureError,
    SpatialSource,
    SpatialViewRequest,
    prepare_spatial_source,
)


def test_online_cached_source_tensor_and_geometry_parity(tmp_path):
    from tests.downstream.segment.test_segment_multilayer_features import (
        _extract_product,
    )

    product, checkpoint, rows = _extract_product(tmp_path)
    with prepare_spatial_source(
        checkpoint=checkpoint,
        extract_size=32,
        device="cpu",
        purpose="detect",
    ) as online:
        online_grids = list(
            online.iter_grids(rows, feature_source="block-grid", batch_size=2, num_workers=0)
        )
    with prepare_spatial_source(
        spatial_input=product,
        extract_size=32,
        device="cpu",
        purpose="detect",
    ) as cached:
        cached_grids = list(
            cached.iter_grids(rows, feature_source="block-grid", batch_size=2, num_workers=0)
        )
    assert len(online_grids) == len(cached_grids) == len(rows)
    for online_grid, cached_grid in zip(online_grids, cached_grids):
        torch.testing.assert_close(online_grid.descriptors, cached_grid.descriptors)
        torch.testing.assert_close(online_grid.coverage, cached_grid.coverage)
        torch.testing.assert_close(
            online_grid.conservative_valid.long(), cached_grid.conservative_valid.long()
        )
        assert online_grid.trace.to_json() == cached_grid.trace.to_json()
        assert online_grid.identity["layers"] == cached_grid.identity["layers"]


def test_online_frozen_augmentation_keeps_source_frozen(tmp_path):
    from tests.downstream.segment.support.segment_features import _checkpoint, _row, _state

    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(3)})
    row = _row(tmp_path)
    with prepare_spatial_source(
        checkpoint=checkpoint, extract_size=32, device="cpu", purpose="detect"
    ) as source:
        request = SpatialViewRequest(row, augmentation="conservative", augmentation_seed=3)
        views = list(source.prepare_views([request], num_workers=0))
        assert views[0].trace.source_wh == (64, 48)
        grids = source.encode_views(views, feature_source="block-grid", requires_grad=False)
        assert grids[0].descriptors.requires_grad is False
        assert all(not parameter.requires_grad for parameter in source._prepared.encoder.parameters())


def test_semantic_prepare_source_delegates_to_shared_owner(tmp_path, monkeypatch):
    from tests.downstream.segment.support.segment_features import _checkpoint, _state
    from otuformer.downstream.segment import features as semantic

    checkpoint = _checkpoint(tmp_path / "ssl.pth", {"teacher": _state(3)})
    called = []
    original = semantic.prepare_spatial_source

    def spy(*args, **kwargs):
        called.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(semantic, "prepare_spatial_source", spy)
    with semantic.prepare_source(
        checkpoint=checkpoint, extract_size=32, device="cpu"
    ) as source:
        assert source.identity["mode"] == "checkpoint"
    assert len(called) == 1
    assert called[0]["purpose"] == "discover"


def test_spatial_source_rejects_bad_arguments_before_work(tmp_path):
    try:
        prepare_spatial_source()
    except SpatialFeatureError as exc:
        assert "exactly one" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected source validation failure")
    try:
        prepare_spatial_source(spatial_input=tmp_path / "missing")
    except SpatialFeatureError as exc:
        assert "cannot open" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected cache validation failure")
    assert SpatialSource.__name__ == "SpatialSource"
