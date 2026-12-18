"""Alpha/COCO foreground providers and working-view region geometry."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from otuformer.data.provenance import snapshot_bytes
from otuformer.downstream.segment.records import SegmentGrid, SegmentRow
from otuformer.downstream.segment.region_discovery.geometry import (
    FeatureBand,
    foreground_on_view,
    iter_working_feature_bands,
    patch_center_foreground,
    prediction_support_from_trace,
    project_patch_labels,
    project_region_labels,
    working_hw,
    working_rgb,
)
from otuformer.downstream.segment.region_discovery.masks import (
    ForegroundError,
    ForegroundProvider,
    ForegroundSupport,
)
from otuformer.vision.geometry import GeometryOp, GeometryTrace, apply_geometry


def _row(tmp_path: Path, image: Image.Image, name: str = "a.png", *, snapshot: bool = True):
    path = tmp_path / name
    image.save(path)
    _data, file_snapshot = snapshot_bytes(path)
    return SegmentRow(
        image_key=name,
        width=image.width,
        height=image.height,
        image_sha256=file_snapshot.sha256,
        image_snapshot=file_snapshot if snapshot else None,
        metadata={},
        annotations=(),
    )


def _row_from_array(tmp_path: Path, array: np.ndarray, name: str = "a.png", *, snapshot: bool = True):
    mode = "RGBA" if array.ndim == 3 and array.shape[2] == 4 else "RGB"
    return _row(tmp_path, Image.fromarray(array, mode=mode), name=name, snapshot=snapshot)


def _identity_trace(width: int, height: int) -> GeometryTrace:
    return GeometryTrace(
        source_wh=(width, height),
        view_wh=(width, height),
        operations=(),
        source_to_view=np.eye(3),
        view_to_source=np.eye(3),
    )


def _grid(trace: GeometryTrace, descriptors: np.ndarray, *, patch_hw=(1, 1), coverage=None):
    values = np.asarray(descriptors, dtype=np.float32)
    channels, grid_h, grid_w = values.shape
    coverage_array = (
        np.ones((grid_h, grid_w), dtype=np.float32)
        if coverage is None
        else np.asarray(coverage, dtype=np.float32)
    )
    view_h, view_w = trace.view_wh[1], trace.view_wh[0]
    return SegmentGrid(
        image_key="a.png",
        descriptors=torch.from_numpy(values),
        trace=trace,
        coverage=torch.from_numpy(coverage_array),
        conservative_valid=torch.ones((view_h, view_w), dtype=torch.bool),
        identity={"patch_hw": [int(patch_hw[0]), int(patch_hw[1])]},
    )


def _write_coco(path: Path) -> Path:
    payload = {
        "images": [
            {"id": 1, "file_name": "a.png", "width": 4, "height": 4},
            {"id": 2, "file_name": "b.png", "width": 4, "height": 4},
        ],
        "categories": [
            {"id": 1, "name": "Head"},
            {"id": 2, "name": "Thorax"},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0, 0, 2, 2],
                "area": 4,
                "iscrowd": 0,
                "segmentation": [[0, 0, 2, 0, 2, 2, 0, 2]],
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0, 0, 4, 4],
                "area": 16,
                "iscrowd": 1,
                "segmentation": [[0, 0, 4, 0, 4, 4, 0, 4]],
            },
            {
                "id": 3,
                "image_id": 1,
                "category_id": 2,
                "bbox": [1, 1, 2, 2],
                "area": 4,
                "iscrowd": 0,
                "ignore": 1,
                "segmentation": [[1, 1, 3, 1, 3, 3, 1, 3]],
            },
            {
                "id": 4,
                "image_id": 1,
                "category_id": 2,
                "bbox": [2, 2, 2, 2],
                "area": 4,
                "iscrowd": 0,
                "segmentation": [[2, 2, 4, 2, 4, 4, 2, 4]],
            },
            {
                "id": 5,
                "image_id": 2,
                "category_id": 1,
                "bbox": [0, 0, 4, 4],
                "area": 16,
                "iscrowd": 1,
                "segmentation": [[0, 0, 4, 0, 4, 4, 0, 4]],
            },
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_spatial_input_alpha_is_rejected(tmp_path):
    from otuformer.downstream.segment.region_discovery.inputs import (
        RegionInputError,
        resolve_region_request,
    )

    spatial = tmp_path / "spatial"
    spatial.mkdir()
    with pytest.raises(RegionInputError) as exc:
        resolve_region_request(
            {"out_dir": tmp_path / "out", "spatial_input": spatial}
        )
    assert exc.value.code == "spatial_input_alpha"
    assert not (tmp_path / "out").exists()


def test_alpha_provider_uses_antialiased_alpha_and_rejects_missing_or_empty(tmp_path):
    array = np.zeros((2, 3, 4), dtype=np.uint8)
    array[..., 3] = [[0, 1, 128], [255, 0, 0]]
    row = _row_from_array(tmp_path, array)
    provider = ForegroundProvider.prepare("alpha")
    support = provider.load(row)
    assert isinstance(support, ForegroundSupport)
    assert support.source == "alpha"
    assert support.mask.dtype is np.dtype(bool)
    assert support.mask.tolist() == [[False, True, True], [True, False, False]]
    assert support.identity["rule"] == "alpha>0"
    assert support.identity["mask_sha256"]
    with pytest.raises(ValueError):
        ForegroundSupport(np.zeros((2, 2), dtype=np.uint8), "alpha", {})

    rgb = _row_from_array(tmp_path, np.zeros((2, 3, 3), dtype=np.uint8), name="rgb.png")
    with pytest.raises(ForegroundError) as exc:
        provider.load(rgb)
    assert exc.value.code == "missing_alpha"

    empty = _row_from_array(tmp_path, np.zeros((2, 3, 4), dtype=np.uint8), name="empty.png")
    with pytest.raises(ForegroundError) as exc:
        provider.load(empty)
    assert exc.value.code == "empty_foreground"

    cached = _row_from_array(tmp_path, array, name="cached.png", snapshot=False)
    with pytest.raises(ForegroundError) as exc:
        provider.load(cached)
    assert exc.value.code == "missing_original_image"
    root_provider = ForegroundProvider.prepare("alpha", image_root=tmp_path)
    assert root_provider.load(cached).mask.tolist() == support.mask.tolist()


def test_coco_foreground_unions_selected_non_crowd_non_ignored_masks_and_marks_oracle(tmp_path):
    coco = _write_coco(tmp_path / "coco.json")
    row = _row_from_array(
        tmp_path, np.zeros((4, 4, 3), dtype=np.uint8)
    )
    other = _row_from_array(
        tmp_path, np.zeros((4, 4, 3), dtype=np.uint8), name="b.png"
    )
    # A selected row resolves even when unrelated COCO files are absent locally.
    selected_only = tmp_path / "selected-only"
    selected_only.mkdir()
    import shutil

    shutil.copyfile(tmp_path / "a.png", selected_only / "a.png")
    selected_row = _row_from_array(
        selected_only, np.zeros((4, 4, 3), dtype=np.uint8), snapshot=False
    )
    selected_row = SegmentRow(
        image_key="a.png",
        width=4,
        height=4,
        image_sha256=selected_row.image_sha256,
        image_snapshot=None,
        metadata={},
        annotations=(),
    )
    superset_provider = ForegroundProvider.prepare(
        "coco_truth",
        image_root=selected_only,
        coco_foreground=coco,
        categories=("Head",),
    )
    expected_head = np.zeros((4, 4), dtype=bool)
    expected_head[:2, :2] = True
    assert np.array_equal(superset_provider.load(selected_row).mask, expected_head)
    provider = ForegroundProvider.prepare(
        "coco_truth",
        coco_foreground=coco,
        categories=("Head",),
    )
    support = provider.load(row)
    expected = np.zeros((4, 4), dtype=bool)
    expected[:2, :2] = True
    assert support.source == "coco_truth"
    assert np.array_equal(support.mask, expected)  # crowd/ignore/other category excluded
    assert support.identity["oracle"] is True
    assert support.identity["rule"].startswith("non-crowd")
    assert support.identity["categories"] == ["Head"]
    assert support.identity["coco_sha256"]
    assert support.identity["mask_sha256"]

    both = ForegroundProvider.prepare("coco_truth", coco_foreground=coco).load(row)
    expected[2:, 2:] = True
    assert np.array_equal(both.mask, expected)
    assert both.identity["categories"] == ["Head", "Thorax"]

    with pytest.raises(ForegroundError) as exc:
        provider.load(other)
    assert exc.value.code == "empty_foreground"

    with pytest.raises(ForegroundError) as exc:
        ForegroundProvider.prepare(
            "coco_truth", coco_foreground=coco, categories=("Missing",)
        )
    assert exc.value.code == "invalid_categories"

    with pytest.raises(ForegroundError) as exc:
        ForegroundProvider.prepare("full_image")
    assert exc.value.code == "unsupported_foreground"


def test_foreground_on_view_uses_nearest_categorical_mapping_for_pad_and_resize(tmp_path):
    image = Image.new("RGB", (2, 2), (10, 20, 30))
    _, pad_trace = apply_geometry(
        image,
        [
            GeometryOp(
                "pad",
                {"canvas_wh": [4, 4], "offset": [1, 1], "fill": [0, 0, 0]},
            )
        ],
        track=True,
    )
    source_mask = np.array([[True, False], [False, True]], dtype=bool)
    padded = foreground_on_view(source_mask, pad_trace)
    expected_pad = np.zeros((4, 4), dtype=bool)
    expected_pad[1:3, 1:3] = source_mask
    assert np.array_equal(padded, expected_pad)

    _, resize_trace = apply_geometry(
        image,
        [
            GeometryOp(
                "resize",
                {
                    "from_wh": [2, 2],
                    "to_wh": [4, 4],
                    "interpolation": "bilinear",
                },
            )
        ],
        track=True,
    )
    resized = foreground_on_view(source_mask, resize_trace)
    expected_resize = np.repeat(np.repeat(source_mask, 2, axis=0), 2, axis=1)
    assert np.array_equal(resized, expected_resize)  # categorical nearest, no smoothing


def test_patch_center_eligibility_and_projection_keep_background_separate_from_unsupported(tmp_path):
    trace = _identity_trace(4, 4)
    descriptors = np.zeros((1, 2, 2), dtype=np.float32)
    grid = _grid(trace, descriptors, patch_hw=(2, 2))
    foreground_view = np.zeros((4, 4), dtype=bool)
    foreground_view[1, 1] = True
    foreground_view[3, 3] = True
    assert patch_center_foreground(grid, foreground_view).tolist() == [
        [True, False],
        [False, True],
    ]
    assert working_hw(grid, resolution="model-view") == (4, 4)
    assert working_hw(grid, resolution="original") == (4, 4)
    with pytest.raises(ValueError):
        working_hw(grid, resolution="other")

    labels = np.array([[1, 0], [0, 2]], dtype=np.int32)
    projected = project_patch_labels(labels, grid)
    assert projected.shape == (4, 4)
    assert np.all(projected[:2, :2] == 1)
    assert np.all(projected[2:, 2:] == 2)
    assert np.all(projected[:2, 2:] == 0)
    assert np.all(projected[2:, :2] == 0)

    source = Image.new("RGB", (4, 4), (10, 20, 30))
    _, crop_trace = apply_geometry(
        source,
        [GeometryOp("crop", {"left": 1, "top": 1, "width": 2, "height": 2})],
        track=True,
    )
    crop_grid = _grid(
        crop_trace, np.zeros((1, 2, 2), dtype=np.float32), patch_hw=(1, 1)
    )
    support = prediction_support_from_trace(crop_trace, (1, 1))
    expected_support = np.zeros((4, 4), dtype=bool)
    expected_support[1:3, 1:3] = True
    assert np.array_equal(support, expected_support)
    crop_labels = np.array([[1, 1], [1, 1]], dtype=np.int32)
    foreground = np.ones((4, 4), dtype=bool)
    foreground[1, 1] = False  # supported foreground gap must stay background 0
    result = project_patch_labels(crop_labels, crop_grid, foreground=foreground)
    assert result[1, 2] == 1 and result[2, 1] == 1 and result[2, 2] == 1
    assert result[1, 1] == 0
    assert np.all(result[~expected_support] == 0)
    assert np.all(result[support & ~foreground] == 0)

    region_labels = np.array([[1, 2], [2, 1]], dtype=np.int32)
    projected_regions = project_region_labels(
        region_labels, crop_grid, resolution="model-view"
    )
    assert set(np.unique(projected_regions)).issubset({0, 1, 2})
    assert np.all(projected_regions[~expected_support] == 0)
    # Categorical region values are never averaged/interpolated.
    assert set(np.unique(projected_regions[support])).issubset({1, 2})

    identity_grid = _grid(
        _identity_trace(2, 2), np.zeros((1, 2, 2), dtype=np.float32), patch_hw=(1, 1)
    )
    original_labels = np.array([[1, 2], [2, 1]], dtype=np.int32)
    assert np.array_equal(
        project_region_labels(original_labels, identity_grid, resolution="original"),
        original_labels,
    )
    with pytest.raises(ValueError, match="source canvas"):
        project_region_labels(region_labels, crop_grid, resolution="original")


def test_equal_size_nonidentity_trace_requires_explicit_projection_space(tmp_path):
    source = Image.new("RGB", (4, 4), (20, 30, 40))
    _, trace = apply_geometry(
        source,
        [
            GeometryOp("crop", {"left": 1, "top": 1, "width": 2, "height": 2}),
            GeometryOp(
                "resize",
                {"from_wh": [2, 2], "to_wh": [4, 4], "interpolation": "nearest"},
            ),
        ],
        track=True,
    )
    assert trace.source_wh == trace.view_wh == (4, 4)
    grid = _grid(trace, np.zeros((1, 4, 4), dtype=np.float32), patch_hw=(1, 1))
    labels = np.arange(1, 17, dtype=np.int32).reshape(4, 4)
    support = np.zeros((4, 4), dtype=bool)
    support[1:3, 1:3] = True

    original = project_region_labels(labels, grid, resolution="original")
    expected_original = np.zeros((4, 4), dtype=np.int32)
    expected_original[1:3, 1:3] = [[6, 7], [10, 11]]
    assert np.array_equal(original, expected_original)

    model_view = project_region_labels(labels, grid, resolution="model-view")
    expected_view = np.zeros((4, 4), dtype=np.int32)
    expected_view[1:3, 1:3] = [[6, 8], [14, 16]]
    assert np.array_equal(model_view, expected_view)
    assert not np.array_equal(original, model_view)


def test_model_and_original_feature_bands_agree_and_normalize_per_pixel(tmp_path):
    trace = _identity_trace(6, 4)
    descriptors = np.zeros((2, 2, 3), dtype=np.float32)
    descriptors[:, 0, 0] = [10.0, 0.0]
    descriptors[:, 0, 1] = [0.0, 4.0]
    descriptors[:, 0, 2] = [8.0, 6.0]
    descriptors[:, 1, 0] = [3.0, 4.0]
    descriptors[:, 1, 1] = [1.0, 1.0]
    descriptors[:, 1, 2] = [5.0, 0.0]
    grid = _grid(trace, descriptors, patch_hw=(2, 2))

    full_model = list(
        iter_working_feature_bands(
            grid, resolution="model-view", max_band_bytes=1024 * 1024
        )
    )
    assert len(full_model) == 1
    band = full_model[0]
    assert (band.y0, band.y1) == (0, 4)
    assert band.values.shape == (4, 6, 2)
    assert band.valid.all()
    assert np.allclose(np.linalg.norm(band.values, axis=-1), 1.0, atol=1e-5)
    expected = torch.nn.functional.interpolate(
        torch.from_numpy(descriptors)[None],
        size=(4, 6),
        mode="bilinear",
        align_corners=False,
    )[0].permute(1, 2, 0).numpy()
    expected = expected / np.linalg.norm(expected, axis=-1, keepdims=True)
    assert np.allclose(band.values, expected, atol=1e-5)

    original_bands = list(
        iter_working_feature_bands(
            grid, resolution="original", max_band_bytes=1024 * 1024
        )
    )
    assert len(original_bands) == 1
    assert np.allclose(original_bands[0].values, band.values, atol=1e-5)
    assert np.array_equal(original_bands[0].valid, band.valid)

    per_row = 6 * 2 * 4 + 6
    split = list(
        iter_working_feature_bands(
            grid, resolution="model-view", max_band_bytes=per_row * 2
        )
    )
    assert [item.y0 for item in split] == [0, 2]
    assert [item.y1 for item in split] == [2, 4]
    for item in split:
        assert item.values.nbytes + item.valid.nbytes <= per_row * 2
    stitched = np.concatenate([item.values for item in split], axis=0)
    assert np.allclose(stitched, band.values, atol=1e-6)
    with pytest.raises(ValueError):
        list(
            iter_working_feature_bands(
                grid, resolution="model-view", max_band_bytes=per_row - 1
            )
        )


def test_feature_bands_reject_zero_or_nonfinite_pixels_and_validate_bands(tmp_path):
    trace = _identity_trace(2, 2)
    zero = np.array(
        [[[0.0, 0.0], [1.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]],
        dtype=np.float32,
    )
    with pytest.raises(ValueError, match="zero"):
        list(
            iter_working_feature_bands(
                _grid(trace, zero, patch_hw=(1, 1)), resolution="model-view"
            )
        )
    nonfinite = np.ones((2, 2, 2), dtype=np.float32)
    nonfinite[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        list(
            iter_working_feature_bands(
                _grid(trace, nonfinite, patch_hw=(1, 1)),
                resolution="model-view",
            )
        )
    with pytest.raises(ValueError, match="zero"):
        list(
            iter_working_feature_bands(
                _grid(trace, zero, patch_hw=(1, 1)), resolution="original"
            )
        )

    valid = np.ones((1, 2), dtype=bool)
    with pytest.raises(ValueError):
        FeatureBand(0, 1, np.ones((1, 2, 2), dtype=np.float64), valid)
    with pytest.raises(ValueError):
        FeatureBand(0, 1, np.ones((1, 2, 2), dtype=np.float32), np.ones((2,), bool))
    with pytest.raises(ValueError):
        FeatureBand(1, 1, np.ones((0, 2, 2), dtype=np.float32), np.ones((0, 2), bool))


def test_working_rgb_replays_resize_and_pad_and_requires_rgb_for_cached_rows(tmp_path):
    colors = np.zeros((2, 2, 3), dtype=np.uint8)
    colors[0, 0] = [255, 0, 0]
    colors[0, 1] = [0, 255, 0]
    colors[1, 0] = [0, 0, 255]
    colors[1, 1] = [255, 255, 255]
    image = Image.fromarray(colors, mode="RGB")
    row = _row(tmp_path, image, snapshot=False)

    _, resize_trace = apply_geometry(
        image,
        [
            GeometryOp(
                "resize",
                {
                    "from_wh": [2, 2],
                    "to_wh": [4, 4],
                    "interpolation": "nearest",
                },
            )
        ],
        track=True,
    )
    viewed = working_rgb(
        row, resize_trace, resolution="model-view", input_images_dir=tmp_path
    )
    assert viewed.dtype == np.dtype(np.float32)
    assert viewed.shape == (4, 4, 3)
    assert 0.0 <= float(viewed.min()) <= float(viewed.max()) <= 1.0
    assert np.allclose(viewed[0, 0], np.array([1, 0, 0]))
    assert np.allclose(viewed[3, 3], np.array([1, 1, 1]))

    _, pad_trace = apply_geometry(
        image,
        [
            GeometryOp(
                "pad",
                {"canvas_wh": [4, 4], "offset": [1, 1], "fill": [0, 0, 0]},
            )
        ],
        track=True,
    )
    padded = working_rgb(
        row, pad_trace, resolution="model-view", input_images_dir=tmp_path
    )
    assert padded.shape == (4, 4, 3)
    assert np.allclose(padded[0, 0], np.array([0, 0, 0]))
    assert np.allclose(padded[1, 1], np.array([1, 0, 0]))
    original = working_rgb(
        row, resize_trace, resolution="original", input_images_dir=tmp_path
    )
    assert np.allclose(original, colors / 255.0)

    with pytest.raises(ValueError, match="input-images-dir"):
        working_rgb(row, pad_trace, resolution="model-view", input_images_dir=None)

    bound = _row(tmp_path, image, name="bound.png")
    from_bound = working_rgb(
        bound, pad_trace, resolution="model-view", input_images_dir=None
    )
    assert np.allclose(from_bound[1, 1], np.array([1, 0, 0]))
