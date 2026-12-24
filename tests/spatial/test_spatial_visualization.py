"""Spatial feature visualization: PCA, query cosine, attention and masks."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from otuformer.spatial import visualization
from otuformer.spatial.records import SpatialView
from otuformer.vision.geometry import (
    GeometryOp,
    apply_geometry,
    build_eval_view,
    patch_support,
    pixel_support,
    transform_annotations,
)

LAYER = "blocks.0"
SOURCE = (40, 20)


def asymmetric_image(width: int, height: int) -> Image.Image:
    payload = bytearray()
    for y in range(height):
        for x in range(width):
            payload += bytes(((x * 7) % 256, (y * 11) % 256, (x * 3 + y * 5) % 256))
    return Image.frombytes("RGB", (width, height), bytes(payload))


CROP_THEN_PAD = (
    GeometryOp(
        "crop",
        {"from_wh": [40, 20], "left": 8, "top": 0, "width": 24, "height": 20},
    ),
    GeometryOp(
        "pad",
        {
            "from_wh": [24, 20],
            "canvas_wh": [32, 32],
            "offset": [4, 6],
            "fill": [0, 0, 0],
        },
    ),
)


def make_view(
    *,
    key: str = "plate/000.png",
    view_id: str = "base",
    source: tuple[int, int] = SOURCE,
    size: int = 32,
    grid: int = 4,
    channels: int = 6,
    seed: int = 0,
    ops=None,
) -> SpatialView:
    image = asymmetric_image(*source)
    if ops is None:
        _, trace = build_eval_view(image, name="whole-specimen-pad", size=size)
    else:
        _, trace = apply_geometry(image, list(ops), track=True)
    coverage, pixel_valid = pixel_support(trace)
    patch_cov, patch_valid = patch_support(
        trace,
        pixel_sampling_valid=pixel_valid,
        grid_hw=(grid, grid),
        patch_hw=(trace.view_wh[1] // grid, trace.view_wh[0] // grid),
    )
    rng = np.random.default_rng(seed)
    return SpatialView(
        image_key=key,
        view_id=view_id,
        role="base",
        trace=trace,
        features={LAYER: rng.normal(size=(grid, grid, channels)).astype(np.float32)},
        pixel_geometric_coverage=coverage,
        pixel_sampling_valid=pixel_valid,
        geometric_coverage=patch_cov,
        patch_sampling_valid=patch_valid,
    )


def annotation(segmentation=None, *, bbox=None, category_id=4, annotation_id=1):
    payload = {"id": annotation_id, "image_id": 17, "category_id": category_id}
    if segmentation is not None:
        payload["segmentation"] = segmentation
    if bbox is not None:
        payload["bbox"] = bbox
    return payload


class FakeReader:
    """The reader surface visualization uses, without a product directory."""

    def __init__(self, views, annotations=None):
        self._views = list(views)
        self._annotations = annotations or {}
        self.product_id = "fake-product"
        self.manifest = {"layout": "per-image"}
        self.overlay = None

    @property
    def image_keys(self):
        seen = []
        for view in self._views:
            if view.image_key not in seen:
                seen.append(view.image_key)
        return tuple(seen)

    def iter_views(self, keys=None):
        selection = set(keys) if keys is not None else set(self.image_keys)
        for view in self._views:
            if view.image_key in selection:
                yield view

    def view_ids(self, key):
        return tuple(v.view_id for v in self._views if v.image_key == key)

    def annotations_for_view(self, key, view_id):
        return list(self._annotations.get((key, view_id), []))

    def sample_metadata(self, key):
        return {}


def write_coordinates(path, rows):
    lines = ["image,x,y"] + [f"{image},{x},{y}" for image, x, y in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --- PCA -----------------------------------------------------------------


def test_pca_rgb_scales_each_component_independently():
    grid = np.array(
        [
            [[0.0, 3.0, 0.0], [1.0, 2.0, 2.0]],
            [[2.0, 1.0, 1.0], [3.0, 0.0, 3.0]],
        ],
        dtype=np.float32,
    )

    rgb = visualization.pca_rgb(grid)

    assert rgb.shape == (2, 2, 3)
    assert rgb.dtype == np.float32
    assert np.isfinite(rgb).all()
    for channel in range(2):
        assert float(rgb[..., channel].min()) == pytest.approx(0.0)
        assert float(rgb[..., channel].max()) == pytest.approx(1.0)
    np.testing.assert_array_equal(rgb[..., 2], 0.5)


@pytest.mark.parametrize("value", [1., 0.1])
def test_pca_identical_patches_are_unavailable(value):
    with pytest.raises(visualization.VisualizationUnavailable, match="rank"):
        visualization.pca_rgb(np.full((14, 14, 3), value, dtype=np.float64))


def test_zero_norm_gallery_patch_is_undefined():
    grid = np.array([[[1., 0.], [0., 0.]], [[0., 1.], [1., 1.]]])
    values = visualization.query_patch_similarity(grid, row=0, column=0)
    assert np.isnan(values[0, 1])
    assert values[1, 0] == 0


@pytest.mark.parametrize("size", [32, 64])
def test_query_pixel_indices_include_first_column(size):
    view = make_view(source=(size, size))
    assert visualization.map_query_point(view, (0, 8))["status"] == "mapped"
    assert visualization.map_query_point(view, (size - 1, 8))["status"] == "mapped"


def test_pca_rgb_constant_component_is_neutral_grey():
    grid = np.zeros((2, 2, 3), dtype=np.float32)
    grid[..., 0] = np.arange(4).reshape(2, 2)
    grid[..., 1] = np.arange(4).reshape(2, 2)[::-1]

    rgb = visualization.pca_rgb(grid)

    assert np.allclose(rgb[..., 2], 0.5)
    assert not np.allclose(rgb[..., 0], 0.5)


def test_pca_rgb_reports_too_few_patches():
    grid = np.zeros((1, 2, 4), dtype=np.float32)

    with pytest.raises(visualization.VisualizationUnavailable):
        visualization.pca_rgb(grid)


def test_pca_rgb_rejects_non_finite_features():
    grid = np.zeros((2, 2, 4), dtype=np.float32)
    grid[0, 0, 0] = np.nan

    with pytest.raises(visualization.VisualizationUnavailable):
        visualization.pca_rgb(grid)


# --- query similarity ----------------------------------------------------


def test_pca_minmax_is_invariant_to_small_feature_scale():
    grid = np.random.default_rng(5).normal(size=(3, 3, 3))
    np.testing.assert_allclose(visualization.pca_rgb(grid * 1e-20),
                               visualization.pca_rgb(grid), atol=1e-6)


def test_query_png_undefined_patch_has_exact_alpha_boundary(tmp_path):
    view = make_view(source=(32, 32))
    grid = np.ones_like(view.features[LAYER])
    grid[1, 1] = 0
    path = tmp_path / "query.png"
    visualization._write_query_map(path, view, LAYER, grid,
        {"row": 0, "column": 0, "x": 0, "y": 0}, space="source")
    with Image.open(path) as image:
        alpha = np.asarray(image)[..., 3]
    expected = np.full((32, 32), 255, dtype=np.uint8)
    expected[8:16, 8:16] = 0
    np.testing.assert_array_equal(alpha, expected)


def test_attention_filter_preserves_retained_pixel_colors(tmp_path):
    view = make_view(source=(32, 32))
    weights = np.arange(16, dtype=float).reshape(4, 4) / 100
    support = np.zeros((4,4), dtype=bool)
    support[1:3, 1:3] = True
    plain, filtered = tmp_path / "plain.png", tmp_path / "filtered.png"
    visualization._write_attention_map(plain, view, LAYER, weights, space="source")
    visualization._write_attention_map(filtered, view, LAYER, weights, space="source",
        masks={"status": "mapped", "support": support}, mask_display="filter")
    with Image.open(plain) as image:
        a = np.asarray(image).copy()
    with Image.open(filtered) as image:
        b = np.asarray(image).copy()
    retained = b[..., 3] != 0
    np.testing.assert_array_equal(a[retained], b[retained])


@pytest.mark.parametrize("source", [(47,53), (64,64), (40,20)])
def test_every_source_pixel_selects_same_patch_as_query(source):
    view = make_view(source=source)
    values = np.arange(16, dtype=float).reshape(4,4)
    sampled = visualization._sample_source_grid(values, view)
    width, height = source
    for y in range(height):
        for x in range(width):
            point = visualization.map_query_point(view, (x,y))
            if point["status"] == "mapped":
                assert sampled[y,x] == values[point["row"],point["column"]], (x,y,point)
            else:
                assert np.isnan(sampled[y,x])


@pytest.mark.parametrize("source,center", [((49, 49), (24, 24)), ((47, 53), (23, 26))])
def test_exact_half_open_patch_boundary(source, center):
    view = make_view(source=source)
    x, y = center
    # The padded square's middle pixel center maps to exactly (16, 16).
    labels = np.arange(16).reshape(4, 4)
    sampled = visualization._sample_source_grid(labels, view)
    for dx, dy, row, col in [(-1, -1, 1, 1), (0, 0, 2, 2), (1, 1, 2, 2)]:
        point = visualization.map_query_point(view, (x + dx, y + dy))
        assert (point["row"], point["column"]) == (row, col)
        assert sampled[y + dy, x + dx] == labels[row, col]


def test_fractional_pixel_index_is_invalid(tmp_path):
    view = make_view(source=(32, 32))
    csv = tmp_path / "query.csv"
    csv.write_text(f"image,x,y\n{view.image_key},7.75,11\n", encoding="utf-8")
    parsed = visualization.read_query_coordinates(csv, [view.image_key])
    for entry in (parsed["images"][view.image_key], visualization.map_query_point(view, (7.75, 11))):
        assert entry["status"] == "invalid"
        assert "integer" in entry["reason"]


def test_source_attention_without_visible_patches_is_not_published(tmp_path):
    view = make_view(source=(64, 20))
    assert view.pixel_sampling_valid.any() and not view.patch_sampling_valid.any()
    out, manifest = render(tmp_path, FakeReader([view]), attention_map=True, map_space="both",
                           attention_maps={(view.image_key, "base", LAYER): np.ones((4, 4))})
    maps = {m["space"]: m for m in manifest["maps"]}
    assert maps["source"]["status"] == "unavailable"
    assert "no visible" in maps["source"]["reason"]
    assert maps["source"]["path"] is None and not list(out.rglob("*_source.png"))
    assert maps["view"]["status"] == "written"
    layer = manifest["attention"]["layers"][LAYER]
    assert (layer["status"], layer["written"], layer["unavailable"]) == ("available", 1, 1)


def test_query_source_noninteger_scale_uses_selected_patch(tmp_path, monkeypatch):
    view = make_view(source=(47,53))
    selected = visualization.map_query_point(view, (23,26))
    grid = np.ones_like(view.features[LAYER])
    grid[:,2:] = -1
    captured = []
    monkeypatch.setattr(visualization, "_save_scalar_source", lambda path, values, **kw: captured.append(values))
    visualization._write_query_map(tmp_path / "query.png", view, LAYER, grid,
        {"row":selected["row"],"column":selected["column"],"x":23,"y":26}, space="source")
    assert captured[0][26,23] == pytest.approx(1.)


def test_query_source_keeps_exact_patch_values_after_resize(tmp_path, monkeypatch):
    view = make_view(source=(64,64))
    grid = np.ones_like(view.features[LAYER])
    grid[:,2:] = -1
    shown = []
    def capture(path, values, **kwargs):
        shown.append(values.copy())
    monkeypatch.setattr(visualization, "_save_scalar_source", capture)
    visualization._write_query_map(tmp_path / "query.png", view, LAYER, grid,
        {"row":0,"column":0,"x":0,"y":0}, space="source")
    np.testing.assert_array_equal(shown[0][20,30:34], [1,1,-1,-1])


def test_query_csv_header_whitespace_matches_preflight(tmp_path):
    path = tmp_path / "query.csv"
    path.write_text("image, x,y\na.png,2,3\n")
    coordinates = visualization.read_query_coordinates(path, ["a.png"])
    assert coordinates["images"]["a.png"]["x"] == 2


def test_query_similarity_matches_cosine_values():
    grid = np.array(
        [
            [[1.0, 0.0], [0.0, 2.0]],
            [[1.0, 0.0], [1.0, 1.0]],
        ],
        dtype=np.float32,
    )

    values = visualization.query_patch_similarity(grid, row=0, column=0)

    assert values.shape == (2, 2)
    assert values[0, 0] == pytest.approx(1.0)
    assert values[0, 1] == pytest.approx(0.0)
    assert values[1, 1] == pytest.approx(1.0 / np.sqrt(2))


def test_query_similarity_rejects_a_zero_norm_query():
    grid = np.zeros((2, 2, 3), dtype=np.float32)
    grid[0, 0] = [1.0, 0.0, 0.0]

    with pytest.raises(visualization.VisualizationUnavailable):
        visualization.query_patch_similarity(grid, row=1, column=1)


def test_query_point_maps_through_crop_and_pad_geometry():
    view = make_view(ops=CROP_THEN_PAD)

    inside = visualization.map_query_point(view, (20, 10))
    assert inside["status"] == "mapped"
    assert inside["row"] == 2 and inside["column"] == 2
    assert inside["view_xy"] == pytest.approx([16.5, 16.5])

    # Cropped away: a direct resize would have mapped this to a live pixel.
    assert visualization.map_query_point(view, (0, 10))["status"] == "out_of_view"
    # Padded region beyond the view edge.
    assert visualization.map_query_point(view, (39, 19))["status"] == "out_of_view"
    # Outside the source image is invalid, not a view result.
    assert visualization.map_query_point(view, (-1, 5))["status"] == "invalid"
    assert visualization.map_query_point(view, (float("nan"), 5))["status"] == "invalid"


# --- masks ---------------------------------------------------------------


def transformed(tmp_path, payloads, view, categories=None):
    return transform_annotations(
        payloads, categories or {}, view.trace, role="instances"
    )


def test_bbox_mask_uses_explicit_bbox_instead_of_segmentation_enclosure():
    view = make_view(source=(32, 32))
    records = transformed(
        None, [annotation([[8, 8, 16, 8, 16, 16, 8, 16]], bbox=[0, 0, 32, 32])], view
    )
    result = visualization.annotation_mask_on_grid(view, records, geometry="bbox")
    np.testing.assert_array_equal(result["support"], np.ones((4, 4), dtype=bool))
    records[0]["source"].pop("bbox")
    assert visualization.annotation_mask_on_grid(view, records, geometry="bbox")["status"] == "invalid_segmentation"


def test_bbox_mask_follows_crop_and_pad_geometry():
    view = make_view(ops=CROP_THEN_PAD)
    records = transformed(None, [annotation(bbox=[0, 0, 20, 16])], view)
    result = visualization.annotation_mask_on_grid(view, records, geometry="bbox")
    expected = np.zeros((4, 4), dtype=bool)
    expected[1:3, 1] = True
    np.testing.assert_array_equal(result["support"], expected)


@pytest.mark.parametrize("category", [None, "4", "head", "99"])
def test_panoptic_mask_uses_segments_and_category_names(tmp_path, category):
    view = make_view(source=(32, 32))
    raster = np.zeros((32, 32), dtype=np.int32)
    raster[:, :16] = 11
    raster[:, 16:] = 22
    schema = {"panoptic:4": {"id": 4, "name": "Head"}, "panoptic:7": {"id": 7, "name": "Body"}}
    records = transform_annotations(
        [{"id": 1, "raster": raster, "segments_info": [
            {"id": 11, "category_id": 4, "bbox": [0, 0, 16, 32]},
            {"id": 22, "category_id": 7, "bbox": [16, 0, 16, 32]},
        ]}], schema, view.trace, role="panoptic",
    )
    result = visualization.annotation_mask_on_grid(
        view, records, categories=category, category_schema=schema
    )
    if category == "head":
        reader = FakeReader([view], {(view.image_key, view.view_id): records})
        reader.annotations = {"categories": schema}
        # Exercise propagation of the stored names through the renderer too.
        manifest = visualization.render_spatial_visualizations(
            reader, tmp_path,
            {"pca_map": True, "masks": True, "mask_categories": category, "cpus": 1},
        )
        assert manifest["maps"][0]["mask_status"] == "mapped"
        bbox = visualization.annotation_mask_on_grid(
            view, records, categories=category, category_schema=schema, geometry="bbox"
        )
        np.testing.assert_array_equal(bbox["support"], result["support"])
    if category == "99":
        assert result["status"] == "no_matching_annotation"
    else:
        expected = np.ones((4, 4), dtype=bool)
        if category is not None:
            expected[:, 2:] = False
        np.testing.assert_array_equal(result["support"], expected)
        assert {record["annotation_id"] for record in result["records"]} == ({11, 22} if category is None else {11})


def test_bbox_and_polygon_rectangle_have_identical_patch_support():
    view = make_view(source=(32, 32))
    records = transformed(None, [annotation([[0, 0, 4, 0, 4, 8, 0, 8]], bbox=[0, 0, 4, 8])], view)
    for geometry in ("segmentation", "bbox"):
        result = visualization.annotation_mask_on_grid(view, records, geometry=geometry)
        assert result["status"] == "empty_mapped_support"


def test_equivalent_polygon_and_rle_have_identical_patch_support():
    from pycocotools import mask as coco_mask
    from otuformer.data.masks import decode_instance_mask

    view = make_view(source=(32, 32))
    polygon = [[0, 0, 4, 0, 4, 8, 0, 8]]
    raster = decode_instance_mask({"segmentation": polygon}, 32, 32)
    rle = coco_mask.encode(np.asfortranarray(raster))
    rle["counts"] = rle["counts"].decode("ascii")
    results = [visualization.annotation_mask_on_grid(
        view, transformed(None, [annotation(seg)], view)
    ) for seg in (polygon, rle)]
    assert results[0]["status"] == results[1]["status"] == "empty_mapped_support"


@pytest.mark.parametrize("kind", ["query", "attention"])
def test_source_png_is_original_canvas_with_transparent_crop(tmp_path, kind):
    view = make_view(ops=CROP_THEN_PAD)
    path = tmp_path / "source.png"
    if kind == "query":
        visualization._write_query_map(path, view, LAYER, view.features[LAYER],
            {"x": 16, "y": 6, "row": 1, "column": 1}, space="source")
    else:
        visualization._write_attention_map(path, view, LAYER, np.ones((4,4)), space="source")
    with Image.open(path) as image:
        assert image.size == (40, 20)
        rgba = np.asarray(image.convert("RGBA"))
    assert rgba[8, 5, 3] == 0
    assert rgba[8, 16, 3] == 255


def test_mask_statuses_are_distinct():
    view = make_view(ops=CROP_THEN_PAD)
    usable = transformed(None, [annotation([[0, 0, 20, 0, 20, 16, 0, 16]])], view)

    assert (
        visualization.annotation_mask_on_grid(view, [])["status"]
        == "no_matching_annotation"
    )

    mismatched = transformed(
        None,
        [annotation({"size": [30, 30], "counts": "abc"})],
        view,
    )
    assert (
        visualization.annotation_mask_on_grid(view, mismatched)["status"]
        == "dimension_mismatch"
    )

    malformed = transformed(
        None,
        [annotation({"size": [20, 40], "counts": "not-an-rle"})],
        view,
    )
    assert (
        visualization.annotation_mask_on_grid(view, malformed)["status"]
        == "invalid_segmentation"
    )

    discarded = transformed(
        None, [annotation([[0, 0, 5, 0, 5, 16, 0, 16]])], view
    )
    assert (
        visualization.annotation_mask_on_grid(view, discarded)["status"]
        == "empty_mapped_support"
    )

    assert visualization.annotation_mask_on_grid(view, usable)["status"] == "mapped"


def test_mask_support_follows_crop_and_pad_geometry():
    view = make_view(ops=CROP_THEN_PAD)
    # Source x 0..20 crosses the discarded crop (x < 8); source y 0..16 lands
    # inside the padded canvas (offset y=6).
    records = transformed(None, [annotation([[0, 0, 20, 0, 20, 16, 0, 16]])], view)

    result = visualization.annotation_mask_on_grid(view, records)

    assert result["status"] == "mapped"
    # Patch rows 1..2 and column 1 are the only fully valid cells; the polygon
    # covers the discarded crop, the padded canvas, and column 1 only.
    assert result["support"].tolist() == [
        [False, False, False, False],
        [False, True, False, False],
        [False, True, False, False],
        [False, False, False, False],
    ]


def test_category_filter_selects_annotations():
    view = make_view(ops=CROP_THEN_PAD)
    payloads = [
        annotation([[0, 0, 20, 0, 20, 16, 0, 16]], category_id=4),
        annotation([[30, 0, 40, 0, 40, 20, 30, 20]], category_id=7, annotation_id=2),
    ]
    records = transformed(None, payloads, view)

    wrong = visualization.annotation_mask_on_grid(view, records, categories="99")
    assert wrong["status"] == "no_matching_annotation"

    chosen = visualization.annotation_mask_on_grid(view, records, categories="7")
    assert chosen["status"] == "empty_mapped_support"


def test_category_names_match_case_insensitively():
    view = make_view(ops=CROP_THEN_PAD)
    payloads = [annotation([[0, 0, 20, 0, 20, 16, 0, 16]], category_id=3)]
    records = transformed(None, payloads, view)
    records[0]["category"] = {"id": 3, "name": "Pronotum"}

    assert (
        visualization.annotation_mask_on_grid(view, records, categories="pronotum")[
            "status"
        ]
        == "mapped"
    )
    assert (
        visualization.annotation_mask_on_grid(view, records, categories="PRONOTUM")[
            "status"
        ]
        == "mapped"
    )
    unmatched = visualization.annotation_mask_on_grid(
        view, records, categories="elytron"
    )
    assert unmatched["status"] == "no_matching_annotation"
    assert "Pronotum" in unmatched["reason"]
    assert unmatched["available_categories"] == ["Pronotum"]


def test_render_reports_progress_with_tqdm(tmp_path, monkeypatch):
    views = [make_view(key=f"plate/{index:03d}.png", seed=index) for index in range(3)]
    calls: list[dict] = []

    class Recorder:
        def __init__(self, iterable=None, **kwargs):
            self._items = list(iterable or ())
            calls.append(kwargs)
            self.n = 0
            self.total = kwargs.get("total")

        def __iter__(self):
            for item in self._items:
                self.n += 1
                yield item

        def update(self, step=1):
            self.n += step

        def close(self):
            pass

    monkeypatch.setattr(visualization, "_progress", Recorder)

    out, manifest = render(tmp_path, FakeReader(views), pca_map=True, cpus=2)

    assert calls and calls[0]["desc"] == "Spatial maps"
    assert calls[0]["total"] == len(views)
    assert manifest["status"] == "completed"
    assert len(manifest["maps"]) == len(views)


def test_bbox_is_only_used_when_explicitly_requested():
    view = make_view(ops=CROP_THEN_PAD)
    records = transformed(None, [annotation(bbox=[0, 0, 20, 16])], view)

    assert (
        visualization.annotation_mask_on_grid(view, records)["status"]
        == "invalid_segmentation"
    )

    result = visualization.annotation_mask_on_grid(
        view, records, geometry="bbox"
    )
    assert result["status"] == "mapped"
    assert result["support"].tolist() == [
        [False, False, False, False],
        [False, True, False, False],
        [False, True, False, False],
        [False, False, False, False],
    ]


# --- attention and orchestration ----------------------------------------


def test_attention_average_is_over_heads_only():
    weights = np.array(
        [
            [[1.0, 0.0], [0.0, 0.0]],
            [[0.0, 0.0], [0.0, 2.0]],
        ],
        dtype=np.float32,
    )

    averaged = visualization.attention_grid(weights)

    assert averaged.shape == (2, 2)
    assert averaged.tolist() == [[0.5, 0.0], [0.0, 1.0]]
    # Checkpoint capture returns an already head-averaged grid.
    already = np.arange(4, dtype=np.float32).reshape(2, 2)
    assert visualization.attention_grid(already).tolist() == already.tolist()


def render(tmp_path, reader, **settings):
    out = tmp_path / "out"
    out.mkdir(parents=True, exist_ok=True)
    manifest = visualization.render_spatial_visualizations(reader, out, settings)
    return out, manifest


def test_render_records_coordinate_statuses_and_map_order(tmp_path):
    views = [
        make_view(key="plate/000.png", seed=1, ops=CROP_THEN_PAD),
        make_view(key="plate/001.png", seed=2, ops=CROP_THEN_PAD),
        make_view(key="plate/002.png", seed=3, ops=CROP_THEN_PAD),
    ]
    coordinates = write_coordinates(
        tmp_path / "points.csv",
        [("plate/000.png", 20, 10), ("plate/001.png", 0, 10), ("plate/000.png", 5, 5)],
    )

    out, manifest = render(
        tmp_path,
        FakeReader(views),
        pca_map=True,
        query_csv=str(coordinates),
        cpus=1,
    )

    assert manifest["status"] == "completed"
    statuses = {key: entry["status"] for key, entry in manifest["coordinates"]["images"].items()}
    assert statuses == {
        "plate/000.png": "invalid",  # duplicate row
        "plate/001.png": "out_of_view",
        "plate/002.png": "missing",
    }
    assert {entry["image_key"]: entry["status"] for entry in manifest["maps"]
            if entry["kind"] == "query_similarity"} == statuses
    assert [entry["image_key"] for entry in manifest["maps"]] == [
        "plate/000.png",
        "plate/000.png",
        "plate/001.png",
        "plate/001.png",
        "plate/002.png",
        "plate/002.png",
    ]
    for entry in manifest["maps"]:
        if entry["status"] == "written":
            assert (out / entry["path"]).is_file()
        else:
            assert entry["path"] is None
    assert all(
        entry["status"]
        in {"written", "unavailable", "failed", "missing", "invalid", "out_of_view"}
        for entry in manifest["maps"]
    )


def test_parallel_and_single_worker_runs_agree(tmp_path):
    views = [make_view(key=f"plate/{index:03d}.png", seed=index) for index in range(3)]

    single_dir, single = render(tmp_path / "a", FakeReader(views), pca_map=True, cpus=1)
    many_dir, many = render(tmp_path / "b", FakeReader(views), pca_map=True, cpus=4)

    assert many["resolved"]["workers"] == 4
    assert single["resolved"]["workers"] == 1
    assert [entry["path"] for entry in many["maps"]] == [
        entry["path"] for entry in single["maps"]
    ]
    for entry in single["maps"]:
        assert (many_dir / entry["path"]).read_bytes() == (
            single_dir / entry["path"]
        ).read_bytes()


def test_one_failed_job_does_not_cancel_the_others(tmp_path, monkeypatch):
    views = [make_view(key=f"plate/{index:03d}.png", seed=index) for index in range(3)]
    real = visualization._write_pca_map

    def explode(
        path, view, layer, grid, *, masks=None, mask_display="overlay", space="view"
    ):
        if view.image_key == "plate/001.png":
            raise RuntimeError("render exploded")
        return real(
            path, view, layer, grid, masks=masks, mask_display=mask_display, space=space
        )

    monkeypatch.setattr(visualization, "_write_pca_map", explode)

    out, manifest = render(tmp_path, FakeReader(views), pca_map=True, cpus=2)

    assert manifest["status"] == "completed"
    statuses = {entry["image_key"]: entry["status"] for entry in manifest["maps"]}
    assert statuses == {
        "plate/000.png": "written",
        "plate/001.png": "failed",
        "plate/002.png": "written",
    }
    assert manifest["errors"][0]["reason"] == "render exploded"


def test_attention_unavailable_still_renders_other_maps(tmp_path):
    views = [make_view(seed=1, ops=CROP_THEN_PAD)]
    coordinates = write_coordinates(tmp_path / "points.csv", [("plate/000.png", 20, 10)])

    out, manifest = render(
        tmp_path,
        FakeReader(views),
        pca_map=True,
        query_csv=str(coordinates),
        attention_map=True,
        cpus=1,
    )

    assert manifest["attention"]["status"] == "unavailable"
    assert manifest["attention"]["layers"][LAYER]["status"] == "unavailable"
    kinds = {entry["kind"]: entry["status"] for entry in manifest["maps"]}
    assert kinds["pca"] == "written"
    assert kinds["query_similarity"] == "written"
    assert kinds["attention"] == "unavailable"


def test_mixed_attention_availability_keeps_other_layers(tmp_path):
    view = make_view(seed=1, ops=CROP_THEN_PAD)
    view = SpatialView(
        image_key=view.image_key,
        view_id=view.view_id,
        role=view.role,
        trace=view.trace,
        features={**view.features, "blocks.1": view.features[LAYER].copy()},
        pixel_geometric_coverage=view.pixel_geometric_coverage,
        pixel_sampling_valid=view.pixel_sampling_valid,
        geometric_coverage=view.geometric_coverage,
        patch_sampling_valid=view.patch_sampling_valid,
    )

    _, manifest = render(
        tmp_path,
        FakeReader([view]),
        pca_map=True,
        attention_map=True,
        layers=(LAYER, "blocks.1"),
        attention_maps={(view.image_key, view.view_id, LAYER): np.ones((2, 4, 4))},
        cpus=1,
    )

    assert manifest["attention"]["status"] == "available"
    assert manifest["attention"]["layers"][LAYER]["status"] == "available"
    assert manifest["attention"]["layers"]["blocks.1"]["status"] == "unavailable"
    statuses = {
        (entry["layer"], entry["kind"]): entry["status"] for entry in manifest["maps"]
    }
    assert statuses[(LAYER, "attention")] == "written"
    assert statuses[("blocks.1", "attention")] == "unavailable"
    assert statuses[(LAYER, "pca")] == "written"
    assert statuses[("blocks.1", "pca")] == "written"


def test_masks_do_not_change_pca_values(tmp_path):
    views = [make_view(seed=1, ops=CROP_THEN_PAD)]
    records = transformed(None, [annotation([[0, 0, 20, 0, 20, 16, 0, 16]])], views[0])
    reader = FakeReader(views, {("plate/000.png", "base"): records})

    plain_dir, _ = render(tmp_path / "plain", reader, pca_map=True, cpus=1)
    overlay_dir, overlay = render(
        tmp_path / "overlay",
        reader,
        pca_map=True,
        masks=True,
        cpus=1,
    )
    filter_dir, _ = render(
        tmp_path / "filter",
        reader,
        pca_map=True,
        masks=True,
        mask_display="filter",
        cpus=1,
    )

    plain = next((plain_dir / e["path"] for e in overlay["maps"] if e["kind"] == "pca"))
    overlay_file = overlay_dir / next(
        e["path"] for e in overlay["maps"] if e["kind"] == "pca"
    )
    filtered_file = filter_dir / next(
        e["path"] for e in overlay["maps"] if e["kind"] == "pca"
    )
    assert overlay["masks"]["images"]["plate/000.png"]["base"]["status"] == "mapped"
    assert plain.read_bytes() != overlay_file.read_bytes()
    assert overlay_file.read_bytes() != filtered_file.read_bytes()


def test_masks_apply_to_query_and_attention_maps(tmp_path):
    view = make_view(seed=1, ops=CROP_THEN_PAD)
    records = transformed(None, [annotation([[0, 0, 20, 0, 20, 16, 0, 16]])], view)
    reader = FakeReader([view], {("plate/000.png", "base"): records})
    coordinates = write_coordinates(tmp_path / "points.csv", [("plate/000.png", 20, 10)])
    attention = {(view.image_key, view.view_id, LAYER): np.ones((2, 4, 4))}
    settings = dict(
        pca_map=True,
        query_csv=str(coordinates),
        attention_map=True,
        masks=True,
        cpus=1,
    )

    plain_dir, plain = render(
        tmp_path / "plain", reader, **{**settings, "masks": False}
    )
    masked_dir, masked = render(tmp_path / "masked", reader, **settings)

    assert masked["maps"] and plain["maps"]
    assert all(entry["mask_status"] == "mapped" for entry in masked["maps"])
    for entry in masked["maps"]:
        if entry["kind"] == "pca" or entry["status"] != "written":
            continue
        plain_file = plain_dir / next(
            item["path"]
            for item in plain["maps"]
            if (item["image_key"], item["kind"], item["space"])
            == (entry["image_key"], entry["kind"], entry["space"])
        )
        assert (masked_dir / entry["path"]).read_bytes() != plain_file.read_bytes(), (
            entry["kind"],
            entry["space"],
        )


def test_mask_decode_failure_keeps_independent_views_and_maps(tmp_path):
    good, bad = make_view(key="good.png"), make_view(key="bad.png")

    class Reader(FakeReader):
        def annotations_for_view(self, key, view_id):
            if key == bad.image_key:
                raise ValueError("annotation decode failed")
            return []

    out, manifest = render(
        tmp_path, Reader([good, bad]), pca_map=True, masks=True, cpus=1
    )
    assert all(entry["status"] == "written" for entry in manifest["maps"])
    mask = manifest["masks"]["images"][bad.image_key][bad.view_id]
    assert mask["status"] == "failed"
    assert "annotation decode failed" in mask["reason"]
    assert (out / visualization.FILENAME_MANIFEST).exists()
    assert all((out / entry["path"]).exists() for entry in manifest["maps"])


def test_view_stream_failure_removes_already_rendered_figures(tmp_path):
    class Reader(FakeReader):
        def iter_views(self, keys=None):
            yield from super().iter_views(keys)
            raise ValueError("view read failed")

    out = tmp_path / "out"
    with pytest.raises(ValueError, match="view read failed"):
        visualization.render_spatial_visualizations(
            Reader([make_view()]), out, {"pca_map": True, "cpus": 1, "layers": [LAYER]}
        )
    assert not list(out.rglob("*.png"))
    assert not (out / visualization.FILENAME_MANIFEST).exists()


def test_attention_files_are_loaded_and_removed_per_view(tmp_path):
    from otuformer.spatial.extractor import _render_visualizations
    from types import SimpleNamespace
    view = make_view(source=(32, 32))
    path = tmp_path / "weights.npy"
    np.save(path, np.ones((4, 4), dtype=np.float32))
    attention = {(view.image_key, view.view_id, LAYER): path}
    manifest = _render_visualizations(
        SimpleNamespace(values={"spatial_attention_map": True, "cpus": 1}),
        FakeReader([view]), tmp_path, attention,
    )
    assert manifest["maps"][0]["status"] == "written"
    assert not path.exists()
    assert not attention


def test_attention_file_is_cleaned_if_rendering_aborts_after_pop(tmp_path, monkeypatch):
    from otuformer.spatial.extractor import _render_visualizations
    from types import SimpleNamespace

    path = tmp_path / "weights.npy"
    np.save(path, np.ones((4, 4)))
    attention = {("a.png", "base", LAYER): path}
    def abort(reader, out, settings):
        settings["attention_maps"].pop(("a.png", "base", LAYER))
        raise RuntimeError("aborted")
    monkeypatch.setattr(visualization, "render_spatial_visualizations", abort)
    status = _render_visualizations(
        SimpleNamespace(values={"spatial_attention_map": True}), None, tmp_path, attention,
    )
    assert status["status"] == "failed"
    assert not path.exists()


def test_attention_is_released_through_extractor_wrapper(tmp_path):
    import gc
    import weakref
    from types import SimpleNamespace
    from otuformer.spatial.extractor import _render_visualizations

    view = make_view(source=(32, 32))
    attention = {(view.image_key, view.view_id, LAYER): np.ones((4, 4), dtype=np.float32)}
    reference = weakref.ref(next(iter(attention.values())))
    manifest = _render_visualizations(
        SimpleNamespace(values={"spatial_attention_map": True, "cpus": 1}),
        FakeReader([view]), tmp_path, attention,
    )
    assert manifest["maps"][0]["status"] == "written"
    assert attention == {}
    gc.collect()
    assert reference() is None


def test_failed_job_leaves_no_partial_figure(tmp_path, monkeypatch):
    view = make_view(seed=1)

    def explode(
        path, view, layer, grid, *, masks=None, mask_display="overlay", space="view"
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"partial")
        raise RuntimeError("render exploded halfway")

    monkeypatch.setattr(visualization, "_write_pca_map", explode)

    out, manifest = render(tmp_path, FakeReader([view]), pca_map=True, cpus=1)

    assert manifest["maps"][0]["status"] == "failed"
    assert not [p for p in (out / "visualizations").rglob("*.png") if p.is_file()]


def test_render_loads_views_lazily_with_a_bounded_window(tmp_path, monkeypatch):
    workers = 2
    produced: list[str] = []
    completed: list[str] = []
    failures: list[str] = []

    class LazyReader(FakeReader):
        def iter_views(self, keys=None):
            for view in self._views:
                if produced and len(produced) - len(completed) >= workers:
                    failures.append(
                        f"{len(produced)} views produced with only "
                        f"{len(completed)} jobs finished"
                    )
                produced.append(view.image_key)
                yield view

    views = [make_view(key=f"plate/{index:03d}.png", seed=index) for index in range(6)]

    def record(
        path, view, layer, grid, *, masks=None, mask_display="overlay", space="view"
    ):
        completed.append(view.image_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"png")

    monkeypatch.setattr(visualization, "_write_pca_map", record)

    out, manifest = render(tmp_path, LazyReader(views), pca_map=True, cpus=workers, layers=[LAYER])

    assert failures == []
    assert manifest["status"] == "completed"
    assert len(manifest["maps"]) == len(views)


def test_manifest_failure_removes_figures_this_attempt_wrote(tmp_path, monkeypatch):
    view = make_view(seed=1, ops=CROP_THEN_PAD)
    out = tmp_path / "out"
    out.mkdir()

    def explode(path, manifest):
        raise OSError("disk full")

    monkeypatch.setattr(visualization, "_write_manifest", explode)

    with pytest.raises(OSError, match="disk full"):
        visualization.render_spatial_visualizations(
            FakeReader([view]), out, {"pca_map": True, "cpus": 1}
        )

    assert not (out / visualization.FILENAME_MANIFEST).exists()
    assert not list((out / visualization.DIRECTORY).rglob("*.png"))


def test_manifest_records_requested_and_resolved_settings(tmp_path):
    views = [make_view(seed=1)]

    _, manifest = render(
        tmp_path,
        FakeReader(views),
        pca_map=True,
        cpus=0,
        layers=(LAYER,),
    )

    assert manifest["requested"]["cpus"] == 0
    assert manifest["requested"]["layers"] == [LAYER]
    assert manifest["resolved"]["workers"] == 1
    assert manifest["resolved"]["layers"] == [LAYER]
    assert manifest["requested"]["pca_map"] is True
    json.dumps(manifest)  # the whole record is publishable


def test_source_warp_uses_xy_geometry_in_array_axis_order():
    view = make_view(ops=CROP_THEN_PAD)
    values = np.arange(32 * 32, dtype=float).reshape(32, 32)
    warped = visualization._warp(values, view, (20, 40), order=0, cval=-1)
    assert warped[8, 10] == values[14, 6]

    support = np.zeros((4, 4), dtype=bool)
    support[1, 1] = True
    expected = np.zeros((20, 40), dtype=bool)
    expected[2:10, 12:20] = True
    np.testing.assert_array_equal(visualization._warp_support(support, view), expected)

    rgb = np.repeat(values[..., None], 3, axis=-1)
    actual, valid = visualization._warp_rgb(rgb, view)
    assert actual[8, 10, 0] == values[14, 6]
    assert valid[8, 10]
    assert not valid[8, 0]  # source pixels removed by the crop
    assert not valid[8, 5]  # maps onto padding, not surviving source content


@pytest.mark.parametrize("kind", ["query", "attention"])
def test_source_scalar_maps_hide_cropped_content(tmp_path, monkeypatch, kind):
    view = make_view(ops=CROP_THEN_PAD)
    shown = []
    original = visualization._save_scalar_source

    def capture(path, values, **kwargs):
        shown.append(np.asarray(values).copy())
        return original(path, values, **kwargs)

    monkeypatch.setattr(visualization, "_save_scalar_source", capture)
    path = tmp_path / "map.png"
    if kind == "query":
        visualization._write_query_map(
            path, view, LAYER, view.features[LAYER],
            {"x": 16, "y": 6, "row": 1, "column": 1}, space="source",
        )
    else:
        visualization._write_attention_map(path, view, LAYER, np.ones((4, 4)), space="source")
    assert np.isnan(shown[0][8, 5])
    assert np.isfinite(shown[0][8, 16])


def test_source_warp_keeps_valid_resize_border_pixels():
    view = make_view(source=(64, 64))
    rgb, valid = visualization._warp_rgb(np.ones((4, 4, 3)), view)
    assert valid.all()
    np.testing.assert_allclose(rgb, 1)


def test_source_warp_maps_pixel_centers_through_resize():
    view = make_view(source=(64, 32))
    values = np.arange(32 * 32, dtype=float).reshape(32, 32)
    # Whole-specimen pad scales by 0.5 and adds 8 rows of padding. Source
    # center (10.5, 8.5) maps to view index (4.75, 11.75).
    warped = visualization._warp(values, view, (32, 64), order=1, cval=-1)
    assert warped[8, 10] == pytest.approx(11.75 * 32 + 4.75)


def test_map_space_controls_the_output_canvas(tmp_path):
    view = make_view(seed=1, ops=CROP_THEN_PAD)  # source 40x20, view 32x32

    source_dir, source = render(tmp_path / "src", FakeReader([view]), pca_map=True, cpus=1)
    source_pca = next(entry for entry in source["maps"] if entry["kind"] == "pca")
    assert source_pca["space"] == "source"
    with Image.open(source_dir / source_pca["path"]) as image:
        assert image.size == (40, 20)
    assert source["resolved"]["map_space"] == ["source"]

    view_dir, view_manifest = render(
        tmp_path / "view", FakeReader([view]), pca_map=True, map_space="view", cpus=1
    )
    view_pca = next(entry for entry in view_manifest["maps"] if entry["kind"] == "pca")
    assert view_pca["space"] == "view"
    with Image.open(view_dir / view_pca["path"]) as image:
        assert image.size == (32, 32)

    both_dir, both = render(
        tmp_path / "both", FakeReader([view]), pca_map=True, map_space="both", cpus=1
    )
    pcas = [entry for entry in both["maps"] if entry["kind"] == "pca"]
    assert {entry["space"] for entry in pcas} == {"source", "view"}
    assert both["resolved"]["map_space"] == ["source", "view"]
    for entry in pcas:
        assert (both_dir / entry["path"]).is_file()


def test_full_mask_view_pca_preserves_patch_colors_and_draws_thin_outline(tmp_path):
    view = make_view(source=(32,32), grid=2)
    path = tmp_path / "pca.png"
    visualization._write_pca_map(path, view, LAYER, view.features[LAYER],
        masks={"status":"mapped", "support":np.ones((2,2),dtype=bool)}, space="view")
    expected = visualization._upscale(visualization.pca_rgb(view.features[LAYER]), (32,32))
    with Image.open(path) as image:
        actual = np.asarray(image)
    np.testing.assert_array_equal(actual[1:-1,1:-1], (expected[1:-1,1:-1]*255).round().astype(np.uint8))
    assert (actual[0] == 0).all()


@pytest.mark.parametrize("size", [1, 2])
@pytest.mark.parametrize("kind", ["query", "attention"])
def test_full_mask_view_scalar_png_keeps_colors_and_visible_outline(tmp_path, size, kind):
    view = make_view(source=(32,32), grid=size)
    plain, overlay = tmp_path / "plain.png", tmp_path / "overlay.png"
    masks = {"status":"mapped", "support":np.ones((size,size),dtype=bool)}
    for path, selected in ((plain, None), (overlay, masks)):
        if kind == "query":
            visualization._write_query_map(path, view, LAYER, view.features[LAYER],
                {"row":0,"column":0,"x":0,"y":0}, masks=selected, space="view")
        else:
            visualization._write_attention_map(path, view, LAYER,
                np.arange(size*size).reshape(size,size)/10, masks=selected, space="view")
    with Image.open(plain) as image:
        original = np.asarray(image).copy()
    with Image.open(overlay) as image:
        actual = np.asarray(image).copy()
    assert actual.shape == original.shape
    assert np.any(actual != original)
    # The thin outline must leave the report's colored interior intact.
    np.testing.assert_array_equal(actual[180:220,180:220], original[180:220,180:220])


@pytest.mark.parametrize("size", [1,2])
def test_full_mask_contour_has_vertices_even_on_single_patch(size):
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots()
    try:
        visualization._outline_support(axes, np.ones((size,size),dtype=bool), "overlay")
        edges = np.concatenate(axes.collections[-1].get_segments())
        expected_corners = {(-0.5,-0.5), (-0.5,size-0.5), (size-0.5,-0.5), (size-0.5,size-0.5)}
        assert expected_corners <= {tuple(point) for point in edges}
    finally:
        plt.close(figure)


def test_mask_is_mapped_once_per_view_not_once_per_map(tmp_path, monkeypatch):
    views = [make_view(key=f"plate/{index:03d}.png", seed=index) for index in range(3)]
    calls: list[tuple[str, str]] = []
    real = visualization.annotation_mask_on_grid

    def count(view, records, **kwargs):
        calls.append((view.image_key, view.view_id))
        return real(view, records, **kwargs)

    monkeypatch.setattr(visualization, "annotation_mask_on_grid", count)
    coordinates = write_coordinates(
        tmp_path / "points.csv",
        [(view.image_key, 20, 10) for view in views],
    )
    attention = {
        (view.image_key, view.view_id, LAYER): np.ones((4, 4)) for view in views
    }

    out, manifest = render(
        tmp_path,
        FakeReader(views),
        pca_map=True,
        query_csv=str(coordinates),
        attention_map=True,
        masks=True,
        map_space="both",
        attention_maps=attention,
        cpus=2,
    )

    # Six figures per view (three kinds times two spaces) but one mask mapping.
    assert len(calls) == len(views)
    assert len(manifest["maps"]) == len(views) * 6
    # Attention grids are released as their views render.
    assert attention == {}


def test_attention_layer_summary_retains_partial_failure_details(tmp_path):
    views = [make_view(key=f"{index}.png", source=(32, 32)) for index in range(2)]
    attention = {(views[0].image_key,"base",LAYER): np.ones((4,4)),
                 (views[1].image_key,"base",LAYER): {"reason":"spool: no space"}}
    _, manifest = render(tmp_path, FakeReader(views), attention_map=True, attention_maps=attention, cpus=1)
    layer = manifest["attention"]["layers"][LAYER]
    assert layer["status"] == "available"
    assert layer["written"] == 1
    assert layer["unavailable"] == 1
    assert "spool: no space" in layer["reasons"]


def test_query_csv_rejects_duplicate_normalized_required_headers(tmp_path):
    path = tmp_path / "query.csv"
    path.write_text("image,x, x,y\na.png,1,23,8\n")
    with pytest.raises(visualization.VisualizationUnavailable, match="duplicate"):
        visualization.read_query_coordinates(path, ["a.png"])


def test_attention_availability_survives_per_view_release(tmp_path):
    views = [make_view(key=f"plate/{index:03d}.png", source=(32, 32), seed=index) for index in range(2)]
    attention = {
        (view.image_key, view.view_id, LAYER): np.ones((4, 4)) for view in views
    }

    out, manifest = render(
        tmp_path, FakeReader(views), attention_map=True, attention_maps=attention, cpus=1
    )

    assert manifest["attention"]["status"] == "available"
    assert manifest["attention"]["layers"][LAYER]["status"] == "available"
    assert all(entry["status"] == "written" for entry in manifest["maps"])
    assert attention == {}
