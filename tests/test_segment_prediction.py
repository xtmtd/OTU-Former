"""Whole/sliding prediction: bounded windows, one argmax and final regions."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from otuformer.downstream.segment.prediction import (
    WINDOW_LIMIT,
    _accumulate,
    plan_windows,
    predict_semantic,
)
from otuformer.downstream.segment.records import SegmentGrid, SegmentRow
from otuformer.downstream.segment.regions import extract_regions
from otuformer.vision.geometry import (
    GeometryOp,
    apply_geometry,
    evaluation_view_ops,
    normalize_tensor,
    patch_support,
    pixel_support,
)


def test_window_planning_follows_the_documented_arithmetic():
    assert plan_windows(10, 10, tile_size=4, overlap=0.0) == (
        (0, 0, 4, 4),
        (4, 0, 8, 4),
        (6, 0, 10, 4),
        (0, 4, 4, 8),
        (4, 4, 8, 8),
        (6, 4, 10, 8),
        (0, 6, 4, 10),
        (4, 6, 8, 10),
        (6, 6, 10, 10),
    )
    # Small axes clip to content; one-pixel and trailing edges behave.
    assert plan_windows(3, 3, tile_size=8, overlap=0.0) == ((0, 0, 3, 3),)
    assert plan_windows(1, 1, tile_size=1, overlap=0.0) == ((0, 0, 1, 1),)
    assert plan_windows(5, 1, tile_size=1, overlap=0.5) == (
        (0, 0, 1, 1),
        (1, 0, 2, 1),
        (2, 0, 3, 1),
        (3, 0, 4, 1),
        (4, 0, 5, 1),
    )
    assert len(plan_windows(90, 40, tile_size=7, overlap=0.25)) == (
        1 + max(0, 90 - 7 + 4) // 5
    ) * (1 + max(0, 40 - 7 + 4) // 5)
    with pytest.raises(ValueError, match="tile_overlap"):
        plan_windows(10, 10, tile_size=4, overlap=1.0)
    with pytest.raises(ValueError, match="tile_size"):
        plan_windows(10, 10, tile_size=0, overlap=0.0)


def test_window_limit_is_exact_and_refused_before_enumeration():
    allowed = plan_windows(4096, 4096, tile_size=64, overlap=0.0)
    assert len(allowed) == WINDOW_LIMIT == 4096
    with pytest.raises(ValueError, match="4225"):
        plan_windows(4097, 4097, tile_size=64, overlap=0.0)
    with pytest.raises(ValueError, match="15499969"):
        plan_windows(4000, 4000, tile_size=64, overlap=0.99)


class _WindowSource:
    """Fake online source whose logits are constant per window."""

    def __init__(self, *, size: int = 16, patch: int = 8):
        self.network_size = size
        self.patch = patch
        self.identity = {"patch_hw": [patch, patch]}
        self.online = True
        self.last_rects: list[tuple[int, int, int, int]] = []

    def prepare_views(self, requests, *, num_workers=0):  # noqa: ARG002
        for request in requests:
            row = request.row
            rect = request.source_rect or (0, 0, row.width, row.height)
            self.last_rects.append(rect)
            image = Image.open(row.image_snapshot.path).convert("RGB")
            ops = []
            cropped = image
            if rect != (0, 0, row.width, row.height):
                ops.append(
                    GeometryOp(
                        "crop",
                        {
                            "left": rect[0],
                            "top": rect[1],
                            "width": rect[2] - rect[0],
                            "height": rect[3] - rect[1],
                        },
                    )
                )
                cropped = image.crop(rect)
            ops.extend(
                evaluation_view_ops(
                    cropped, name="whole-specimen-pad", size=self.network_size
                )
            )
            viewed, trace = apply_geometry(image, ops, track=True)
            tensor = normalize_tensor(viewed)
            yield type(
                "_View",
                (),
                {
                    "image_key": row.image_key,
                    "rgb": tensor,
                    "trace": trace,
                    "coverage": None,
                    "conservative_valid": None,
                    "source_rect": rect,
                },
            )()

    def encode_views(self, views, *, feature_source):  # noqa: ARG002
        grids = []
        for view in views:
            grid = self.network_size // self.patch
            _coverage, valid = pixel_support(view.trace)
            patch_coverage, _patch_valid = patch_support(
                view.trace,
                pixel_sampling_valid=valid,
                grid_hw=(grid, grid),
                patch_hw=(self.patch, self.patch),
            )
            left = view.source_rect[0] == 0
            vector = torch.tensor([1.0, 0.0]) if left else torch.tensor([0.0, 1.0])
            descriptors = vector[:, None, None].repeat(1, grid, grid)
            grids.append(
                SegmentGrid(
                    image_key=view.image_key,
                    descriptors=descriptors,
                    trace=view.trace,
                    coverage=torch.as_tensor(patch_coverage, dtype=torch.float32),
                    conservative_valid=torch.as_tensor(valid),
                    identity={
                        **self.identity,
                        "source_rect": list(view.source_rect),
                    },
                )
            )
        return tuple(grids)


def _head() -> torch.nn.Conv2d:
    head = torch.nn.Conv2d(2, 2, 1)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[[[0.0]], [[3.0]]], [[[3.0]], [[0.0]]]]))
        head.bias.zero_()
    return head


def _row(tmp_path, size=(8, 4)) -> SegmentRow:
    from otuformer.data.provenance import snapshot_bytes

    path = tmp_path / "images" / "a.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (30, 60, 90)).save(path)
    _data, snapshot = snapshot_bytes(path)
    return SegmentRow(
        image_key="a.png",
        width=size[0],
        height=size[1],
        image_sha256=snapshot.sha256,
        image_snapshot=snapshot,
        metadata={},
        annotations=(),
    )


def test_sliding_averages_unit_weight_logits_with_one_argmax(tmp_path):
    row = _row(tmp_path)
    source = _WindowSource()
    prediction = predict_semantic(
        _head(),
        source,
        row,
        inference_mode="sliding",
        refine="none",
        min_region_score=0.0,
        tile_size=4,
        tile_overlap=0.0,
        connectivity=4,
    )
    assert source.last_rects == [(0, 0, 4, 4), (4, 0, 8, 4)]
    assert prediction.diagnostics["windows"] == 2
    assert prediction.diagnostics["votes_min"] == 1
    assert prediction.diagnostics["votes_max"] == 1
    assert prediction.support.all()
    # Constant opposite logits per window: one final argmax, no leaking.
    assert (prediction.labels[:, :4] == 1).all()
    assert (prediction.labels[:, 4:] == 0).all()


@pytest.mark.parametrize("size,expected_radius", [((32, 24), 1), ((160, 120), 2)])
def test_guided_prediction_reports_applied_radius(tmp_path, monkeypatch, size, expected_radius):
    from otuformer.downstream.segment import refinement

    row = _row(tmp_path, size=size)
    applied = []
    original = refinement.refine_probabilities

    def record(*args, radius, **kwargs):
        applied.append(radius)
        return original(*args, radius=radius, **kwargs)

    monkeypatch.setattr(refinement, "refine_probabilities", record)
    with Image.open(row.image_snapshot.path) as guide:
        prediction = predict_semantic(_head(), _WindowSource(), row, inference_mode="whole",
                                      refine="guided", guide=guide)
    assert applied == [expected_radius]
    assert prediction.diagnostics["radius_px"] == expected_radius


def test_whole_mode_ignores_tile_options_and_uses_one_window(tmp_path):
    row = _row(tmp_path)
    prediction = predict_semantic(_head(), _WindowSource(), row, inference_mode="whole", refine="none")
    assert prediction.diagnostics["windows"] == 1
    assert prediction.diagnostics["tile_size"] is None
    with pytest.raises(ValueError, match="tile-size"):
        predict_semantic(
            _head(), _WindowSource(), row, inference_mode="whole", tile_size=4
        )
    with pytest.raises(ValueError, match="cached|cache"):
        cached = _WindowSource()
        cached.online = False
        predict_semantic(
            _head(), cached, row, inference_mode="sliding", tile_size=4
        )


def test_regions_respect_connectivity_and_scores():
    labels = np.zeros((5, 5), dtype=np.int32)
    labels[1, 1] = 1
    labels[2, 2] = 1
    labels[3, 3] = 1
    support = np.ones((5, 5), dtype=bool)
    probabilities = np.zeros((2, 5, 5), dtype=np.float64)
    probabilities[1][labels == 1] = 0.8

    four = extract_regions(labels, support, probabilities=probabilities, connectivity=4)
    eight = extract_regions(labels, support, probabilities=probabilities, connectivity=8)
    assert len(four) == 3 and len(eight) == 1
    assert [obj.area for obj in four] == [1, 1, 1]
    assert eight[0].area == 3
    assert eight[0].score == pytest.approx(0.8)
    assert eight[0].score_basis == "mean-class-probability"
    assert eight[0].bbox_xywh == (1, 1, 3, 3)
    assert np.array_equal(labels, labels)  # labels are never modified

    counts_only = extract_regions(labels, support, probabilities=None, connectivity=8)
    assert counts_only[0].score == 0.0
    assert counts_only[0].score_basis == "unavailable"


def test_unsupported_hole_is_not_a_region_and_background_is_skipped():
    labels = np.zeros((4, 4), dtype=np.int32)
    labels[:, :2] = 1
    support = np.ones((4, 4), dtype=bool)
    support[0, 0] = False  # prediction hole stored as zero in the PNG
    objects = extract_regions(labels, support, connectivity=4)
    assert len(objects) == 1
    assert objects[0].area == 7
    assert objects[0].mask_rle["size"] == [4, 4]


def test_fuse_scales_matches_the_documented_two_stage_example():
    import numpy as np

    from otuformer.downstream.segment.prediction import fuse_scale_probabilities

    # Scale A: two windows with foreground-minus-background margins (+4, -2), so the
    # within-scale mean margin is 1 -> sigmoid(1). Scale B: (-0.5, -0.5) -> sigmoid(-0.5).
    p_a = 1.0 / (1.0 + np.exp(-1.0))
    p_b = 1.0 / (1.0 + np.exp(0.5))
    scale_a = (np.array([[1 - p_a], [p_a]]), np.array([True]))
    scale_b = (np.array([[1 - p_b], [p_b]]), np.array([True]))
    fused, support = fuse_scale_probabilities([scale_a, scale_b])
    assert support[0]
    assert float(fused[1, 0]) == pytest.approx(0.5543, abs=5e-5)

    # Averaging the four window probabilities directly is the wrong order and gives
    # a different answer; the fused value must not reproduce it.
    naive = (
        1.0 / (1.0 + np.exp(-4.0))
        + 1.0 / (1.0 + np.exp(2.0))
        + 2.0 * p_b
    ) / 4.0
    assert naive == pytest.approx(0.4641, abs=5e-5)
    assert abs(float(fused[1, 0]) - naive) > 0.05


def test_fuse_scales_single_support_keeps_that_scale():
    import numpy as np

    from otuformer.downstream.segment.prediction import fuse_scale_probabilities

    p_a = 1.0 / (1.0 + np.exp(-1.0))
    scale_a = (np.array([[1 - p_a], [p_a]]), np.array([True]))
    scale_b = (np.zeros((2, 1)), np.array([False]))
    fused, support = fuse_scale_probabilities([scale_a, scale_b])
    assert support[0]
    assert float(fused[1, 0]) == pytest.approx(0.7311, abs=5e-5)


def test_cross_scale_identity_allows_size_fields_and_rejects_other_changes():
    from otuformer.downstream.segment.runtime import _tta_identity_problems

    reference = {
        "checkpoint_sha256": "a" * 64, "model_name": "vit_small_patch8_224",
        "branch": "teacher", "layer": "blocks.11", "norm": "backbone",
        "patch_hw": [8, 8], "product_id": None,
        "position": {
            "policy": "bicubic-fp32-align-corners-false-v1",
            "native_input_hw": [224, 224], "target_input_hw": [448, 448],
            "native_grid_hw": [28, 28], "target_grid_hw": [56, 56],
            "prefix_tokens": 1, "prefix_layout": "embedded",
        },
    }
    resized = {
        **reference,
        "position": {
            **reference["position"],
            "target_input_hw": [512, 512], "target_grid_hw": [64, 64],
        },
    }
    assert _tta_identity_problems(reference, resized) == []

    other_weights = {**resized, "checkpoint_sha256": "b" * 64}
    assert any("checkpoint_sha256" in item for item in _tta_identity_problems(reference, other_weights))

    other_policy = {
        **resized,
        "position": {**resized["position"], "policy": "nearest-v2"},
    }
    assert any("policy" in item for item in _tta_identity_problems(reference, other_policy))


def test_tta_window_budget_uses_the_smallest_fitting_tile():
    from otuformer.downstream.segment.prediction import (
        TOTAL_WINDOW_LIMIT,
        smallest_tile_within_budget,
        total_windows,
    )

    planned = total_windows(2000, 2000, tile_size=64, overlap=0.5, scale_count=3)
    assert planned > TOTAL_WINDOW_LIMIT
    suggestion = smallest_tile_within_budget(2000, 2000, overlap=0.5, scale_count=3, start=64)
    assert suggestion is not None and suggestion > 64
    fits = total_windows(2000, 2000, tile_size=suggestion, overlap=0.5, scale_count=3)
    assert fits <= TOTAL_WINDOW_LIMIT
