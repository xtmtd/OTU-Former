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
    for channel in range(3):
        assert float(rgb[..., channel].min()) == pytest.approx(0.0)
        assert float(rgb[..., channel].max()) == pytest.approx(1.0)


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
    assert inside["view_xy"] == pytest.approx([16.0, 16.0])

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

    def explode(path, view, layer, grid, *, masks=None, mask_display="overlay"):
        if view.image_key == "plate/001.png":
            raise RuntimeError("render exploded")
        return real(path, view, layer, grid, masks=masks, mask_display=mask_display)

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
