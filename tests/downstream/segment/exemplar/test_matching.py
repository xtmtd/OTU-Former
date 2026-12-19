"""INSID3-style exemplar matching core and reference support rasterization."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from otuformer.downstream.segment.exemplar.matching import (
    DISTANCE_THRESHOLD,
    MERGE_THRESHOLD,
    TAU,
    ExemplarMaskResult,
    InvalidReferenceError,
    ReferenceSample,
    ReferenceSupport,
    TargetSample,
    finalize_feature_mask,
    match_target,
    rasterize_reference_support,
)
from otuformer.vision.geometry import (
    GeometryOp,
    GeometryTrace,
    apply_geometry,
    evaluation_view_ops,
)


def _identity_trace(width: int, height: int) -> GeometryTrace:
    return GeometryTrace(
        source_wh=(width, height),
        view_wh=(width, height),
        operations=(),
        source_to_view=np.eye(3, dtype=np.float64),
        view_to_source=np.eye(3, dtype=np.float64),
    )


def _resize_trace(image: Image.Image, size: int) -> GeometryTrace:
    ops = [GeometryOp("resize", {"to_wh": [size, size], "interpolation": "nearest"})]
    _viewed, trace = apply_geometry(image, ops, track=True)
    assert trace is not None
    return trace


def _pad_trace(image: Image.Image, size: int) -> GeometryTrace:
    ops = evaluation_view_ops(image, name="whole-specimen-pad", size=size)
    _viewed, trace = apply_geometry(image, ops, track=True)
    assert trace is not None
    return trace


def _expected_downsample(view_mask: np.ndarray, grid: tuple[int, int]):
    mask = torch.as_tensor(np.asarray(view_mask, dtype=bool))
    h, w = mask.shape
    gh, gw = grid
    m4 = mask.float().view(1, 1, h, w)
    bilinear = (
        F.interpolate(m4, size=(gh, gw), mode="bilinear", align_corners=False)[0, 0]
        > 0.5
    )
    if bilinear.any():
        return bilinear, "none"
    nearest = F.interpolate(m4, size=(gh, gw), mode="nearest")[0, 0] > 0.5
    if nearest.any():
        return nearest, "nearest"
    center = torch.argwhere(mask).float().mean(dim=0)
    scale = w // gw
    down = torch.zeros((gh, gw), dtype=torch.bool)
    down[int(center[0]) // scale, int(center[1]) // scale] = True
    return down, "centroid"


def _grid(values: list[list[float]], rows: int, cols: int) -> torch.Tensor:
    tensor = torch.tensor(values, dtype=torch.float64)
    channels = tensor.shape[-1]
    return tensor.reshape(rows, cols, channels).permute(2, 0, 1).contiguous()


def _support(mask: torch.Tensor, *, support_type: str = "mask") -> ReferenceSupport:
    from otuformer.downstream.segment.exemplar.matching import _support_hash

    return ReferenceSupport(
        support_type=support_type,
        status="valid",
        reason=None,
        mask=mask,
        transform={},
        support_sha256=_support_hash(mask, support_type),
    )


def _invalid(support_type: str = "box", reason: str = "invalid reference") -> ReferenceSupport:
    return ReferenceSupport(
        support_type=support_type,
        status="invalid_reference",
        reason=reason,
        mask=None,
        transform={},
        support_sha256=None,
    )


def test_mask_rasterization_nearest_source_to_image_bilinear_and_fallbacks():
    image = Image.new("RGB", (4, 4))
    trace = _identity_trace(4, 4)
    # A mask supplied at 2x2 is resized to the 4x4 source image with nearest.
    small = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    support = rasterize_reference_support(
        image, small, support_type="mask", geometry=trace, grid_shape=(2, 2)
    )
    assert support.valid and support.status == "valid"
    source_view_mask = np.kron(small, np.ones((2, 2), dtype=np.uint8)) > 0.5
    expected, fallback = _expected_downsample(source_view_mask, (2, 2))
    assert torch.equal(support.mask, expected)
    assert support.transform["rasterization"]["view_to_grid"]["fallback"] == fallback
    assert support.transform["source_mask_wh"] == [2, 2]
    assert support.transform["source_to_original_resize"] == "nearest-threshold-0.5"
    assert len(support.support_sha256) == 64
    assert support.transform["grid_hw"] == [2, 2]
    assert support.transform["geometry"]["source_wh"] == [4, 4]

    # Nearest fallback: a single view pixel where bilinear downsampling is empty
    # but nearest resampling keeps the token.
    view8 = Image.new("RGB", (8, 8))
    mask = np.zeros((8, 8), dtype=bool)
    mask[0, 0] = True
    nearest_support = rasterize_reference_support(
        view8, mask, support_type="mask", geometry=_identity_trace(8, 8), grid_shape=(2, 2)
    )
    assert nearest_support.valid
    assert nearest_support.mask.tolist() == [[True, False], [False, False]]
    assert nearest_support.transform["rasterization"]["view_to_grid"]["fallback"] == "nearest"

    # Foreground-centroid fallback: bilinear and nearest are both empty.
    centroid_mask = np.zeros((8, 8), dtype=bool)
    centroid_mask[0, 1] = True
    centroid_support = rasterize_reference_support(
        view8,
        centroid_mask,
        support_type="mask",
        geometry=_identity_trace(8, 8),
        grid_shape=(2, 2),
    )
    assert centroid_support.valid
    assert centroid_support.mask.tolist() == [[True, False], [False, False]]
    fallback_record = centroid_support.transform["rasterization"]["view_to_grid"]
    assert fallback_record["fallback"] == "centroid"
    assert fallback_record["centroid_yx"] == [0, 0]
    assert fallback_record["scale_yx"] == [4, 4]

    # Source-to-image nearest resize (4x4 mask into an 8x8 view) keeps the
    # expected block before the image-to-grid downsample.
    mask4 = np.zeros((4, 4), dtype=bool)
    mask4[1:3, 2:4] = True
    resized = rasterize_reference_support(
        Image.new("RGB", (4, 4)),
        mask4,
        support_type="mask",
        geometry=_resize_trace(Image.new("RGB", (4, 4)), 8),
        grid_shape=(2, 2),
    )
    assert resized.valid
    expected_view = np.kron(mask4.astype(np.uint8), np.ones((2, 2), dtype=np.uint8)) > 0.5
    expected_grid, expected_fallback = _expected_downsample(expected_view, (2, 2))
    assert torch.equal(resized.mask, expected_grid)
    assert resized.transform["rasterization"]["view_to_grid"]["fallback"] == expected_fallback


def test_mask_rasterization_uses_shared_padded_geometry_and_rejects_empty_mask():
    # 4x2 image padded to a square 4x4 then mapped to the 2x2 feature grid.
    image = Image.new("RGB", (4, 2))
    trace = _pad_trace(image, 4)
    mask = np.ones((2, 4), dtype=bool)
    support = rasterize_reference_support(
        image, mask, support_type="mask", geometry=trace, grid_shape=(2, 2)
    )
    assert support.valid
    # The padded rows are zero in the view mask, unlike a direct stretch.
    view_expected = np.zeros((4, 4), dtype=bool)
    view_expected[1:3, :] = True
    expected, fallback = _expected_downsample(view_expected, (2, 2))
    assert torch.equal(support.mask, expected)
    assert support.transform["rasterization"]["view_to_grid"]["fallback"] == fallback

    with pytest.raises(ValueError, match="no foreground"):
        rasterize_reference_support(
            image,
            np.zeros((2, 4), dtype=bool),
            support_type="mask",
            geometry=trace,
            grid_shape=(2, 2),
        )
    with pytest.raises(ValueError, match="GeometryTrace"):
        rasterize_reference_support(
            image, mask, support_type="mask", geometry=object(), grid_shape=(2, 2)
        )
    with pytest.raises(ValueError, match="disagrees"):
        rasterize_reference_support(
            image,
            mask,
            support_type="mask",
            geometry=_identity_trace(4, 4),
            grid_shape=(2, 2),
        )


def test_box_rasterization_half_open_pixel_centers_and_invalid_cases():
    image = Image.new("RGB", (4, 4))
    trace = _identity_trace(4, 4)
    # [0,0,2,2] includes centers (0.5,0.5),(1.5,0.5),(0.5,1.5),(1.5,1.5).
    support = rasterize_reference_support(
        image, [0.0, 0.0, 2.0, 2.0], support_type="box", geometry=trace, grid_shape=(2, 2)
    )
    assert support.valid
    assert support.transform["source_mask_pixels"] == 4
    assert support.transform["clipped_xyxy"] == [0.0, 0.0, 2.0, 2.0]
    expected_view = np.zeros((4, 4), dtype=bool)
    expected_view[:2, :2] = True
    expected, _ = _expected_downsample(expected_view, (2, 2))
    assert torch.equal(support.mask, expected)

    # Half-open boundary excludes the pixel centered at x=2.5 / y=2.5.
    shifted = rasterize_reference_support(
        image, [1.0, 1.0, 3.0, 3.0], support_type="box", geometry=trace, grid_shape=(2, 2)
    )
    assert shifted.valid and shifted.transform["source_mask_pixels"] == 4
    expected_view = np.zeros((4, 4), dtype=bool)
    expected_view[1:3, 1:3] = True
    expected, _ = _expected_downsample(expected_view, (2, 2))
    assert torch.equal(shifted.mask, expected)

    # Out-of-image clipping is allowed before pixel-center inclusion.
    clipped = rasterize_reference_support(
        image, [-5.0, -2.0, 1.0, 1.0], support_type="box", geometry=trace, grid_shape=(2, 2)
    )
    assert clipped.valid
    assert clipped.transform["clipped_xyxy"] == [0.0, 0.0, 1.0, 1.0]
    assert clipped.transform["source_mask_pixels"] == 1
    # A fractional edge excludes a pixel center lying exactly at the boundary.
    tiny = rasterize_reference_support(
        image, [0.0, 0.0, 0.5, 1.0], support_type="box", geometry=trace, grid_shape=(2, 2)
    )
    assert tiny.status == "invalid_reference"
    assert tiny.mask is None and tiny.support_sha256 is None
    assert "pixel centers" in tiny.reason
    # Completely outside or zero/negative extent is invalid_reference.
    for box in ([5.0, 5.0, 8.0, 8.0], [2.0, 0.0, 2.0, 4.0], [0.0, 2.0, 4.0, 1.0], [float("nan"), 0.0, 2.0, 2.0], [0, 0, 1]):
        result = rasterize_reference_support(
            image, box, support_type="box", geometry=trace, grid_shape=(2, 2)
        )
        assert result.status == "invalid_reference"
        assert result.mask is None and result.reason


def test_point_rasterization_round_half_up_clamp_bounds_and_geometry_mapping():
    image = Image.new("RGB", (4, 4))
    trace = _identity_trace(4, 4)
    # x=1.0 scales to 0.5 on a 2-wide grid: floor(0.5+0.5)=1, round half up.
    point = rasterize_reference_support(
        image, [1.0, 1.0], support_type="point", geometry=trace, grid_shape=(2, 2)
    )
    assert point.valid
    assert point.mask.tolist() == [[False, False], [False, True]]
    assert point.transform["scaled_grid_xy"] == [0.5, 0.5]
    assert point.transform["grid_xy"] == [1, 1]
    assert point.transform["rounding"] == "floor(value+0.5)-clamp"

    low = rasterize_reference_support(
        image, [0.0, 0.0], support_type="point", geometry=trace, grid_shape=(2, 2)
    )
    assert low.mask.tolist() == [[True, False], [False, False]]
    # Out-of-range right/bottom coordinates clamp to the last grid token.
    edge = rasterize_reference_support(
        image, [3.999, 3.999], support_type="point", geometry=trace, grid_shape=(2, 2)
    )
    assert edge.valid and edge.transform["grid_xy"] == [1, 1]
    for bad in ([-0.1, 0.0], [4.0, 0.0], [0.0, 4.0], [float("inf"), 1.0], [1.0], "x"):
        result = rasterize_reference_support(
            image, bad, support_type="point", geometry=trace, grid_shape=(2, 2)
        )
        assert result.status == "invalid_reference"
        assert result.mask is None and result.reason

    # Shared geometry mapping moves the point through whole-specimen-pad before
    # the official view-to-grid rescale.
    padded_image = Image.new("RGB", (4, 2))
    padded_trace = _pad_trace(padded_image, 4)
    mapped = rasterize_reference_support(
        padded_image, [2.0, 0.0], support_type="point", geometry=padded_trace, grid_shape=(2, 2)
    )
    assert mapped.valid
    assert mapped.transform["view_xy"] == [2.0, 1.0]
    assert mapped.transform["grid_xy"] == [1, 1]
    direct = rasterize_reference_support(
        padded_image, [2.0, 0.0], support_type="point", geometry=_identity_trace(4, 2), grid_shape=(2, 2)
    )
    # Direct 4x2 image mapping would have produced the other row; the padded
    # shared geometry result is pinned above.
    assert direct.valid
    assert direct.transform["grid_xy"] != mapped.transform["grid_xy"]

    # A point whose content was discarded by a crop maps outside the surviving
    # view polygon and is invalid_reference instead of being clamped inward.
    cropped_image = Image.new("RGB", (4, 4))
    crop_ops = [GeometryOp("crop", {"left": 2, "top": 0, "width": 2, "height": 4})]
    _viewed, crop_trace = apply_geometry(cropped_image, crop_ops, track=True)
    assert crop_trace is not None
    discarded = rasterize_reference_support(
        cropped_image,
        [0.0, 1.0],
        support_type="point",
        geometry=crop_trace,
        grid_shape=(2, 2),
    )
    assert discarded.status == "invalid_reference"
    assert discarded.mask is None and discarded.support_sha256 is None
    assert "surviving view content" in discarded.reason
    assert discarded.transform["view_xy"] == [-2.0, 1.0]
    # A point surviving the crop is still valid, with clamping only for grid
    # boundary rounding of an in-view point.
    retained = rasterize_reference_support(
        cropped_image,
        [3.0, 1.0],
        support_type="point",
        geometry=crop_trace,
        grid_shape=(2, 2),
    )
    assert retained.valid
    assert retained.transform["view_xy"] == [1.0, 1.0]
    assert retained.mask.tolist() == [[False, False], [False, True]]


def test_finalize_feature_mask_bilinear_strict_threshold():
    mask = torch.zeros((2, 2), dtype=torch.bool)
    mask[0, 0] = True
    view_hw = (3, 3)
    finalized = finalize_feature_mask(mask, view_hw=view_hw)
    expected = (
        F.interpolate(
            mask.float().view(1, 1, 2, 2),
            size=view_hw,
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        > 0.5
    )
    assert torch.equal(finalized, expected)
    raw = F.interpolate(
        mask.float().view(1, 1, 2, 2),
        size=view_hw,
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    assert bool((raw == 0.5).any())
    assert not bool(finalized[0, 1]) and not bool(finalized[1, 0])
    assert torch.equal(mask, finalize_feature_mask(mask, view_hw=(2, 2)))
    with pytest.raises(ValueError, match="Boolean"):
        finalize_feature_mask(torch.zeros((2, 2)), view_hw=(4, 4))
    with pytest.raises(ValueError, match="view_hw"):
        finalize_feature_mask(mask, view_hw=(4, 0))


def test_forward_positive_threshold_and_only_when_empty_quantile_fallback():
    t = math.sqrt
    # Reference prototype is [1, 0]; target similarities are their x-coords.
    ref_features = _grid([[1.0, 0.0]], 1, 1)
    reference = ReferenceSample("ref", ref_features, torch.ones((1, 1), dtype=torch.bool))
    xs = [0.8, 0.3, -0.2, -0.7]
    target_features = _grid(
        [[x, t(max(0.0, 1.0 - x * x))] for x in xs], 1, 4
    )
    target = TargetSample("tgt", target_features)
    result = match_target(
        [reference], target, feature_view="raw", fusion_mode="prototype"
    )
    assert result.forward_support.tolist() == [[True, True, False, False]]
    assert result.diagnostics["forward_fallback"] is False
    assert result.diagnostics["forward_quantile"] is None
    # The single reference support is all-true, so input support bounds the
    # backward vote and candidate support equals the forward mask.
    assert result.backward_support.tolist() == [[True, True, True, True]]
    assert result.candidate_support.tolist() == [[True, True, False, False]]

    # No positive similarity: fall back to the strict > 90th percentile.
    negative_xs = [-0.2, -0.4, -0.6, -0.8]
    negative_target = TargetSample(
        "tgt-neg",
        _grid([[x, t(1.0 - x * x)] for x in negative_xs], 1, 4),
    )
    fallback = match_target(
        [reference], negative_target, feature_view="raw", fusion_mode="prototype"
    )
    sims = torch.tensor(negative_xs, dtype=torch.float64)
    threshold = float(torch.quantile(sims, 0.9).item())
    expected = (sims > threshold).tolist()
    assert fallback.diagnostics["forward_fallback"] is True
    assert fallback.diagnostics["forward_quantile"] == pytest.approx(threshold)
    assert fallback.forward_support.tolist() == [expected]
    assert fallback.candidate_support.tolist() == [expected]


def test_backward_nearest_reference_votes_majority_for_odd_and_even_references():
    target = TargetSample("tgt", _grid([[1.0, 0.0], [0.0, 1.0]], 1, 2))

    def _ref(name, mask):
        features = _grid([[1.0, 0.0], [0.0, 1.0]], 1, 2)
        return ReferenceSample(name, features, torch.tensor([mask], dtype=torch.bool))

    # Odd S=3: ceil(3/2)=2 votes. token0 gets 2, token1 gets 1.
    odd_refs = [
        _ref("r1", [True, False]),
        _ref("r2", [True, False]),
        _ref("r3", [False, True]),
    ]
    odd = match_target(odd_refs, target, feature_view="raw", fusion_mode="prototype")
    assert odd.diagnostics["backward_vote_majority"] == 2
    assert odd.backward_support.tolist() == [[True, False]]
    assert odd.reference_ids == ("r1", "r2", "r3")

    # Even S=2: ceil(2/2)=1 vote; strict > S/2 would have failed both.
    even_refs = [_ref("e1", [True, False]), _ref("e2", [False, True])]
    even = match_target(even_refs, target, feature_view="raw", fusion_mode="prototype")
    assert even.diagnostics["backward_vote_majority"] == 1
    assert even.backward_support.tolist() == [[True, True]]

    # No votes below the majority are retained.
    none_refs = [_ref("n1", [False, False]), _ref("n2", [False, False])]
    # Empty reference support is rejected before matching.
    with pytest.raises(ValueError, match="at least one token"):
        match_target(none_refs, target, feature_view="raw", fusion_mode="prototype")


def test_target_clustering_uses_raw_normalized_tokens_average_linkage_and_tau():
    from sklearn.cluster import AgglomerativeClustering

    # Four raw tokens in two tight groups; debiased tokens are all orthogonal,
    # which would produce four clusters if clustering used the wrong view.
    raw_values = [
        [1.0, 0.0, 0.0],
        [math.cos(0.05), math.sin(0.05), 0.0],
        [0.5, math.sqrt(0.75), 0.0],
        [
            0.5 * math.cos(0.05) - math.sqrt(0.75) * math.sin(0.05),
            0.5 * math.sin(0.05) + math.sqrt(0.75) * math.cos(0.05),
            0.0,
        ],
    ]
    debiased_values = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    raw_target = _grid(raw_values, 1, 4)
    deb_target = _grid(debiased_values, 1, 4)
    # Reference: all-true support, features matching target in both views.
    ref_raw = ReferenceSample("ref", raw_target, torch.ones((1, 4), dtype=torch.bool))
    ref_deb = ReferenceSample(
        "ref",
        raw_target,
        torch.ones((1, 4), dtype=torch.bool),
        debiased_features=deb_target,
    )
    target = TargetSample("tgt", raw_target, debiased_features=deb_target)
    result = match_target(
        [ref_deb], target, feature_view="debiased", fusion_mode="prototype"
    )
    raw_norm = F.normalize(raw_target.reshape(3, 4).T, p=2, dim=-1).double()
    expected_labels = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=1.0 - TAU,
    ).fit_predict((1.0 - (raw_norm @ raw_norm.T).clamp(-1.0, 1.0)).numpy())
    assert result.cluster_labels is not None
    actual_labels = result.cluster_labels.reshape(-1).tolist()
    assert actual_labels == expected_labels.tolist()
    deb_norm = F.normalize(deb_target.reshape(4, 4).T, p=2, dim=-1)
    deb_labels = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=DISTANCE_THRESHOLD,
    ).fit_predict((1.0 - (deb_norm @ deb_norm.T).clamp(-1.0, 1.0)).numpy())
    assert len(set(deb_labels.tolist())) == 4
    assert len(set(actual_labels)) == 2
    assert abs(TAU - 0.6) < 1e-12 and abs(DISTANCE_THRESHOLD - 0.4) < 1e-12


def test_cluster_aggregation_area_weights_seed_scores_and_strict_threshold():
    # Two clusters from raw 1x4 tokens; candidate support is the backward mask.
    # Reference support includes positions 0, 2, 3 so cluster A has area 1/2
    # while cluster B has area 1 and a full forward similarity on every token.
    a0 = [1.0, 0.0, 0.0]
    a1 = [math.cos(0.08), math.sin(0.08), 0.0]
    b0 = [0.5, math.sqrt(0.75), 0.0]
    b1 = [
        0.5 * math.cos(0.04) - math.sqrt(0.75) * math.sin(0.04),
        0.5 * math.sin(0.04) + math.sqrt(0.75) * math.cos(0.04),
        0.0,
    ]
    raw_values = [a0, a1, b0, b1]
    target_features = _grid(raw_values, 1, 4)
    # Use the same raw features for the reference tokens; nearest reference
    # token is unique enough for each target token.
    ref_features = _grid(raw_values, 1, 4)
    support_mask = torch.tensor([[True, False, True, True]])
    reference = ReferenceSample("ref", ref_features, support_mask)
    target = TargetSample("tgt", target_features)
    result = match_target(
        [reference], target, feature_view="raw", fusion_mode="prototype"
    )
    # Reference support full prototype drives every token positive; backward
    # maps target token i to reference token i for a1/b1 (distinct tokens) but
    # all tokens get enough support. Candidate support is checked through the
    # actual result rather than assumed.
    assert result.cluster_labels is not None
    labels = result.cluster_labels.reshape(-1).tolist()
    assert labels == [0, 0, 1, 1]
    assert result.seed_cluster == 1
    assert result.accepted_clusters == (1,)
    assert result.cluster_scores[0]["area"] == pytest.approx(0.5)
    assert result.cluster_scores[1]["area"] == pytest.approx(1.0)
    assert result.cluster_scores[0]["intra"] < 1.0
    assert result.cluster_scores[0]["combined"] < MERGE_THRESHOLD
    # The seed was forced to area one and passes the strict threshold.
    assert result.cluster_scores[1]["intra"] == pytest.approx(1.0)
    assert result.cluster_scores[1]["combined"] > MERGE_THRESHOLD
    assert result.final_mask.reshape(-1).tolist() == [False, False, True, True]
    assert result.score == pytest.approx(result.cluster_scores[1]["combined"])
    assert result.score_basis == "max-accepted-cluster-combined"
    assert result.status == "found" and not result.not_found

    # The seed is subject to the same strict threshold: a candidate support
    # whose single cluster scores exactly 0.2 is rejected -> not_found.
    exact_ref = ReferenceSample(
        "ref",
        _grid([[1.0, 0.0]], 1, 1),
        torch.ones((1, 1), dtype=torch.bool),
    )
    exact_target = TargetSample(
        "tgt",
        _grid([[0.2, math.sqrt(1.0 - 0.04)]], 1, 1),
    )
    boundary = match_target(
        [exact_ref], exact_target, feature_view="raw", fusion_mode="prototype"
    )
    assert boundary.candidate_support.tolist() == [[True]]
    assert boundary.cluster_scores[0]["cross"] == 0.2
    assert boundary.cluster_scores[0]["combined"] == 0.2
    assert boundary.final_mask.tolist() == [[False]]
    assert boundary.status == "not_found" and boundary.not_found
    assert boundary.score is None and boundary.score_basis is None


def test_no_matched_cluster_returns_candidate_support_and_empty_candidate_is_not_found(monkeypatch):
    reference = ReferenceSample(
        "ref", _grid([[1.0, 0.0]], 1, 1), torch.ones((1, 1), dtype=torch.bool)
    )
    target = TargetSample("tgt", _grid([[1.0, 0.0], [0.0, 1.0]], 1, 2))
    # Simulate an implementation returning no valid cluster labels: candidate
    # support must be returned unchanged with a null-score fallback basis.
    class _NoLabels:
        def __init__(self, *args, **kwargs):
            pass

        def fit_predict(self, distances):
            return np.full(distances.shape[0], -1, dtype=np.int64)

    monkeypatch.setattr("sklearn.cluster.AgglomerativeClustering", _NoLabels)
    fallback = match_target(
        [reference], target, feature_view="raw", fusion_mode="prototype"
    )
    assert fallback.candidate_support.any()
    assert torch.equal(fallback.final_mask, fallback.candidate_support)
    assert fallback.fallback is True
    assert fallback.fallback_reason == "no-matched-cluster"
    assert fallback.score is None
    assert fallback.score_basis == "candidate-support-fallback"
    assert fallback.status == "found"
    monkeypatch.undo()

    # Empty candidate support (no positive forward similarity and fallback
    # quantile still empty) finalizes as not_found.
    negative_ref = ReferenceSample(
        "ref", _grid([[1.0, 0.0]], 1, 1), torch.ones((1, 1), dtype=torch.bool)
    )
    negative_target = TargetSample(
        "tgt", _grid([[-1.0, 0.0], [-1.0, 0.0]], 1, 2)
    )
    empty = match_target(
        [negative_ref], negative_target, feature_view="raw", fusion_mode="prototype"
    )
    assert not empty.candidate_support.any()
    assert not empty.final_mask.any()
    assert empty.status == "not_found" and empty.not_found
    assert empty.cluster_labels is None
    assert empty.score is None and empty.score_basis is None


def test_raw_and_debiased_role_split_uses_raw_clustering_and_debiased_cross_scores():
    raw_target = _grid([[1.0, 0.0], [1.0, 0.0]], 1, 2)
    deb_target = _grid([[0.6, 0.8], [0.6, 0.8]], 1, 2)
    raw_ref = _grid([[1.0, 0.0]], 1, 1)
    deb_ref = _grid([[1.0, 0.0]], 1, 1)
    reference = ReferenceSample(
        "ref",
        raw_ref,
        torch.ones((1, 1), dtype=torch.bool),
        debiased_features=deb_ref,
    )
    target = TargetSample("tgt", raw_target, debiased_features=deb_target)
    raw_result = match_target(
        [reference], target, feature_view="raw", fusion_mode="prototype"
    )
    deb_result = match_target(
        [reference], target, feature_view="debiased", fusion_mode="prototype"
    )
    # Raw cross similarity = dot([1,0], [1,0]) = 1.0; debiased = 0.6.
    assert raw_result.cluster_scores[0]["cross"] == pytest.approx(1.0)
    assert deb_result.cluster_scores[0]["cross"] == pytest.approx(0.6)
    assert raw_result.score == pytest.approx(1.0)
    assert deb_result.score == pytest.approx(0.6)
    assert raw_result.method["official"] is True and deb_result.method["official"] is True

    # Intra-image similarity stays in raw space even in the debiased view: two
    # raw clusters are orthogonal (intra 0), while debiased cluster prototypes
    # would be similar. A debiased result must reject the second cluster.
    raw_two = _grid([[1.0, 0.0], [0.0, 1.0]], 1, 2)
    deb_two = _grid([[1.0, 0.0], [0.0, 1.0]], 1, 2)
    ref_two = ReferenceSample(
        "ref",
        _grid([[1.0, 0.0], [0.5, 0.5]], 1, 2),
        torch.ones((1, 2), dtype=torch.bool),
        debiased_features=_grid([[1.0, 0.0], [0.5, 0.5]], 1, 2),
    )
    two = match_target(
        [ref_two],
        TargetSample("tgt", raw_two, debiased_features=deb_two),
        feature_view="debiased",
        fusion_mode="prototype",
    )
    # The two raw tokens form two clusters at distance 1; raw intra similarity
    # between them is 0, so only the seed can pass.
    assert two.cluster_labels is not None
    labels = two.cluster_labels.reshape(-1).tolist()
    assert len(set(labels)) == 2
    non_seed = [label for label in labels if label != two.seed_cluster][0]
    assert two.cluster_scores[non_seed]["intra"] == pytest.approx(0.0)
    assert two.cluster_scores[non_seed]["combined"] == pytest.approx(0.0)
    assert non_seed not in two.accepted_clusters
    assert two.final_mask.reshape(-1).tolist() == [
        label == two.seed_cluster for label in labels
    ]


def test_official_prototype_averaging_and_score_fusion_are_distinct_and_identified():
    # Reference 1 foreground mean is [0.5,0.5] (norm sqrt(1/2)); reference 2
    # mean is [1,0] (norm 1). Official averaging normalizes after averaging;
    # score fusion normalizes each prototype before averaging similarity maps.
    ref1 = ReferenceSample(
        "r1",
        _grid([[1.0, 0.0], [0.0, 1.0]], 1, 2),
        torch.ones((1, 2), dtype=torch.bool),
    )
    ref2 = ReferenceSample(
        "r2",
        _grid([[1.0, 0.0]], 1, 1),
        torch.ones((1, 1), dtype=torch.bool),
    )
    target = TargetSample("tgt", _grid([[1.0, 0.0], [1.0, 0.0]], 1, 2))
    prototype = match_target(
        [ref1, ref2], target, feature_view="raw", fusion_mode="prototype"
    )
    score = match_target(
        [ref1, ref2], target, feature_view="raw", fusion_mode="score"
    )
    official_proto = torch.tensor([1.5, 0.5], dtype=torch.float64)
    official_proto = official_proto / torch.linalg.vector_norm(official_proto)
    expected_prototype = float((official_proto * torch.tensor([1.0, 0.0], dtype=torch.float64)).sum())
    p1 = torch.tensor([0.5, 0.5], dtype=torch.float64)
    p1 = p1 / torch.linalg.vector_norm(p1)
    p2 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    expected_score = float((0.5 * (p1[0] + p2[0])))
    assert prototype.score == pytest.approx(expected_prototype, abs=1e-7)
    assert score.score == pytest.approx(expected_score, abs=1e-7)
    assert prototype.score != pytest.approx(score.score, abs=1e-4)
    assert prototype.fusion_mode == "prototype" and score.fusion_mode == "score"
    assert prototype.method == {
        "name": "insid3-style-prototype-averaging",
        "official": True,
        "extension": False,
    }
    assert score.method == {
        "name": "otuformer-arithmetic-mean-score-fusion",
        "official": False,
        "extension": True,
    }
    assert prototype.reference_ids == ("r1", "r2") == score.reference_ids
    assert prototype.diagnostics["prototype_order"] == ["r1", "r2"]
    assert prototype.diagnostics["tau"] == TAU
    assert prototype.diagnostics["distance_threshold"] == DISTANCE_THRESHOLD
    assert prototype.diagnostics["merge_threshold"] == MERGE_THRESHOLD


def test_invalid_reference_removal_rules_in_multireference_prompt():
    valid = ReferenceSample(
        "valid", _grid([[1.0, 0.0]], 1, 1), torch.ones((1, 1), dtype=torch.bool)
    )
    invalid = ReferenceSample("bad", _grid([[1.0, 0.0]], 1, 1), _invalid("point", "outside"))
    target = TargetSample("tgt", _grid([[1.0, 0.0]], 1, 1))
    result = match_target(
        [invalid, valid], target, feature_view="raw", fusion_mode="prototype"
    )
    assert result.reference_ids == ("valid",)
    assert result.removed_invalid_references == (
        {"reference_id": "bad", "status": "invalid_reference", "reason": "outside"},
    )
    assert result.diagnostics["reference_count"] == 1
    with pytest.raises(InvalidReferenceError) as exc:
        match_target(
            [invalid], target, feature_view="raw", fusion_mode="prototype"
        )
    assert exc.value.code == "invalid_reference"
    assert "bad" in str(exc.value) and "outside" in str(exc.value)

    # Rasterized invalid box/point supports carry status/reason and follow the
    # same single-vs-multi removal rule.
    image = Image.new("RGB", (4, 4))
    bad_box = rasterize_reference_support(
        image,
        [5.0, 5.0, 6.0, 6.0],
        support_type="box",
        geometry=_identity_trace(4, 4),
        grid_shape=(2, 2),
    )
    assert bad_box.status == "invalid_reference" and bad_box.reason
    bad_point = rasterize_reference_support(
        image,
        [4.0, 4.0],
        support_type="point",
        geometry=_identity_trace(4, 4),
        grid_shape=(2, 2),
    )
    assert bad_point.status == "invalid_reference" and bad_point.reason
    good = ReferenceSample(
        "good", _grid([[1.0, 0.0]], 1, 1), torch.ones((1, 1), dtype=torch.bool)
    )
    box_sample = ReferenceSample("box", _grid([[1.0, 0.0]], 1, 1), bad_box)
    point_sample = ReferenceSample("pt", _grid([[1.0, 0.0]], 1, 1), bad_point)
    multi = match_target(
        [box_sample, point_sample, good],
        TargetSample("tgt", _grid([[1.0, 0.0]], 1, 1)),
        feature_view="raw",
        fusion_mode="prototype",
    )
    assert multi.reference_ids == ("good",)
    assert [item["reference_id"] for item in multi.removed_invalid_references] == ["box", "pt"]


def test_match_target_input_validation():
    ref = ReferenceSample("ref", _grid([[1.0, 0.0]], 1, 1), torch.ones((1, 1), dtype=torch.bool))
    target = TargetSample("tgt", _grid([[1.0, 0.0]], 1, 1))
    with pytest.raises(ValueError, match="feature_view"):
        match_target([ref], target, feature_view="other", fusion_mode="prototype")
    with pytest.raises(ValueError, match="fusion_mode"):
        match_target([ref], target, feature_view="raw", fusion_mode="other")
    with pytest.raises(ValueError, match="at least one reference"):
        match_target([], target, feature_view="raw", fusion_mode="prototype")
    with pytest.raises(ValueError, match="debiased_features"):
        match_target([ref], target, feature_view="debiased", fusion_mode="prototype")
    with pytest.raises(ValueError, match="ReferenceSample"):
        match_target(["ref"], target, feature_view="raw", fusion_mode="prototype")  # type: ignore[list-item]
    with pytest.raises(ValueError, match="TargetSample"):
        match_target([ref], {"target_id": "tgt"}, feature_view="raw", fusion_mode="prototype")  # type: ignore[arg-type]
    bad_shape = ReferenceSample("bad", _grid([[1.0, 0.0]], 1, 1), torch.ones((2, 2), dtype=torch.bool))
    with pytest.raises(ValueError, match="shape"):
        match_target([bad_shape], target, feature_view="raw", fusion_mode="prototype")
    empty_mask = ReferenceSample("empty", _grid([[1.0, 0.0]], 1, 1), torch.zeros((1, 1), dtype=torch.bool))
    with pytest.raises(ValueError, match="at least one token"):
        match_target([empty_mask], target, feature_view="raw", fusion_mode="prototype")
    nan_features = TargetSample("tgt", torch.tensor([[[float("nan")]]]))
    with pytest.raises(ValueError, match="non-finite"):
        match_target([ref], nan_features, feature_view="raw", fusion_mode="prototype")
