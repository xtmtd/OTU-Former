"""Task 9 decoding, support geometry and TTA merge tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from otuformer.downstream.detect.prediction import (
    decode_detections,
    merge_detection_scales,
    preflight_tta_scales,
    predict_detection,
)
from otuformer.downstream.detect.records import BranchOutput, DetectionPrediction, DetectionRow
from otuformer.vision.geometry import GeometryTrace


def row(key="a", width=100, height=80):
    return DetectionRow(
        image_key=key, image_ref=key + ".jpg", path=None, width=width,
        height=height, image_sha256="a" * 64, image_snapshot=None,
        coco_image_id=7, annotations=(), identity={},
    )


def trace(width=100, height=80):
    return GeometryTrace(
        source_wh=(width, height), view_wh=(width, height), operations=(),
        source_to_view=np.eye(3), view_to_source=np.eye(3),
    )


def padded_trace():
    matrix = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 10.0], [0.0, 0.0, 1.0]])
    inverse = np.linalg.inv(matrix)
    return GeometryTrace(
        source_wh=(100, 80), view_wh=(120, 100), operations=(),
        source_to_view=matrix, view_to_source=inverse,
    )


def branch(logits, boxes, active=None):
    logs = torch.tensor(logits, dtype=torch.float32)
    if logs.ndim == 2:
        logs = logs.unsqueeze(0)
    bx = torch.tensor(boxes, dtype=torch.float32)
    if bx.ndim == 2:
        bx = bx.unsqueeze(0)
    if active is None:
        act = torch.ones(logs.shape[:2], dtype=torch.bool)
    else:
        act = torch.tensor(active, dtype=torch.bool)
        if act.ndim == 1:
            act = act.unsqueeze(0)
    return BranchOutput(logits=logs, boxes=bx, active=act)


def test_flat_query_class_topk_and_filter_order():
    # One query, two classes: both survive when cap allows, same geometry.
    out = branch([[0.0, 0.0]], [[[0.5, 0.5, 0.2, 0.2]]])
    decoded = decode_detections(
        out, row(), trace(), min_score=0.001, max_detections=2
    )
    assert decoded.class_indices.tolist() == [0, 1]
    assert decoded.order == ((0, 0, 0), (0, 0, 1))
    # Cap=1 then category filter excludes retained class0: no replenishment.
    filtered = decode_detections(
        out, row(), trace(), min_score=0.001, max_detections=1,
        category_indices=(1,),
    )
    assert filtered.scores.shape[0] == 0
    # Ties stable by query then class.
    tied = branch([[0.0, 0.0], [0.0, 0.0]], [[[0.3, 0.3, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2]]])
    decoded = decode_detections(tied, row(), trace(), min_score=0.001, max_detections=4)
    assert decoded.order == ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1))


def test_decode_floor_cap_category_order():
    # Highest score class0 excluded; cap1 consumes it and does not refill.
    logits = [[[4.0, 2.0]]]
    out = branch(logits, [[[0.5, 0.5, 0.2, 0.2]]])
    assert decode_detections(
        out, row(), trace(), min_score=0.0, max_detections=1,
        category_indices=(1,),
    ).scores.shape[0] == 0
    # Inclusive score floor retains exact equality and drop below floor.
    equal = decode_detections(
        branch([[0.0]], [[[0.5, 0.5, 0.2, 0.2]]]),
        row(), trace(), min_score=0.5, max_detections=10,
    )
    assert equal.scores.tolist() == [0.5]
    below = decode_detections(
        branch([[-0.1]], [[[0.5, 0.5, 0.2, 0.2]]]),
        row(), trace(), min_score=0.5, max_detections=10,
    )
    assert below.scores.shape[0] == 0
    # Post-cap category filter preserves stable tie order and IDs contiguous.
    ties = decode_detections(
        branch([[0.0, 0.0]], [[[0.5, 0.5, 0.2, 0.2]]]),
        row(), trace(), min_score=0.5, max_detections=2,
        category_indices=(1,),
    )
    assert ties.order == ((0, 0, 1),)
    assert ties.class_indices.tolist() == [1]


def test_prediction_support_domain_and_clipping():
    geometry = padded_trace()
    image_row = row()
    # Box centre at source edge maps into padded view and clips at all edges.
    for view_box, expected_clipped in (
        ([0.12, 0.14, 0.2, 0.2], True),
        ([0.88, 0.14, 0.2, 0.2], True),
        ([0.12, 0.86, 0.2, 0.2], True),
        ([0.88, 0.86, 0.2, 0.2], True),
        ([0.5, 0.5, 0.2, 0.2], False),
    ):
        out = branch([[2.0]], [[view_box]])
        decoded = decode_detections(out, image_row, geometry, min_score=0.0, max_detections=10)
        assert decoded.scores.shape[0] == 1
        assert bool(decoded.clipped[0]) is expected_clipped
        x, y, w, h = decoded.boxes_xywh[0]
        assert 0 <= x and 0 <= y and x + w <= 100 + 1e-4 and y + h <= 80 + 1e-4
    # A box whose centre lies in view padding (outside source D) is rejected.
    out = branch([[2.0]], [[[0.02, 0.5, 0.05, 0.05]]])
    assert decode_detections(out, image_row, geometry, min_score=0.0, max_detections=10).scores.shape[0] == 0
    # Zero/inactive/nonfinite queries are discarded without consuming cap.
    bad = branch([[10.0], [5.0]], [[float("nan"), 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]], active=[True, True])
    decoded = decode_detections(bad, image_row, trace(), min_score=0.0, max_detections=1)
    assert decoded.order == ((0, 1, 0),)
    # Invalid centre at padding edge is not eligible pre-cap; lower valid survives.
    edge = branch([[5.0], [2.0]], [[0.02, 0.5, 0.05, 0.05], [0.5, 0.5, 0.2, 0.2]])
    decoded = decode_detections(edge, image_row, geometry, min_score=0.0, max_detections=1)
    assert decoded.order == ((0, 1, 0),)


def test_tta_bound_is_q_times_classes():
    out = branch([[0.0, 0.0], [0.0, 0.0]], [[[0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]]])
    decoded = decode_detections(out, row(), trace(), min_score=0.0, max_detections=None, scale_index=0)
    assert decoded.scores.shape[0] == 4  # q1*C without per-scale truncation
    second = decode_detections(
        branch([[0.0, 0.0]], [[[0.21, 0.21, 0.1, 0.1]]]),
        row(), trace(), min_score=0.0, max_detections=None, scale_index=1,
    )
    merged = merge_detection_scales((decoded, second), nms_iou=0.5, max_detections=2)
    assert merged.scores.shape[0] == 2
    # Different classes do not suppress each other even with identical boxes.
    class_overlap = decode_detections(
        branch([[0.0, 0.0]], [[[0.5, 0.5, 0.2, 0.2]]]),
        row(), trace(), min_score=0.0, max_detections=None,
    )
    same_class_overlap = decode_detections(
        branch([[0.0]], [[[0.5, 0.5, 0.2, 0.2]]]),
        row(), trace(), min_score=0.0, max_detections=None, scale_index=1,
    )
    merged_same = merge_detection_scales((same_class_overlap, same_class_overlap), nms_iou=0.5, max_detections=10)
    assert merged_same.scores.shape[0] == 1
    assert merged.class_indices.tolist().count(0) <= 1
    # Final cap before category filter does not refill.
    category_filtered = merge_detection_scales(
        (class_overlap,), nms_iou=0.5, max_detections=1, category_indices=(1,)
    )
    assert category_filtered.scores.shape[0] == 0


def test_tta_preflight_resource_boundary():
    base = (64, 64)
    valid = preflight_tta_scales(
        [(32, 32), (96, 64)], base_wh=base, patch_hw=(16, 16),
        token_budget=4096,
    )
    assert valid["scale_count"] == 3 and valid["per_view_token_budget"] == 4096
    assert valid["aggregate_cap"] is None and valid["serial"] is True
    assert len(valid["scales"]) == 2
    refusals = [
        None,
        [],
    ]
    for bad in (generator(), "64", (True,), [True], [1.5], [0], [2**31], [63, 63], [64], [64], [32, 32]):
        if bad is None or bad == []:
            continue
        with pytest.raises(ValueError):
            preflight_tta_scales(bad, base_wh=base, patch_hw=(16, 16))
    with pytest.raises(ValueError, match="finite explicit"):
        preflight_tta_scales(generator(), base_wh=base, patch_hw=(16, 16))
    with pytest.raises(ValueError, match="duplicate"):
        preflight_tta_scales([32, 32], base_wh=base, patch_hw=(16, 16))
    with pytest.raises(ValueError, match="duplicate"):
        preflight_tta_scales([64], base_wh=base, patch_hw=(16, 16))
    with pytest.raises(ValueError, match="native patch"):
        preflight_tta_scales([40], base_wh=base, patch_hw=(16, 16))
    with pytest.raises(ValueError, match="1..2\\^31-1"):
        preflight_tta_scales([0], base_wh=base, patch_hw=(16, 16))
    # Invalid TTA refuses before source feature preparation or model invocation.
    class Source:
        contract = type("C", (), {"input_hw": (64, 64), "patch_hw": (16, 16)})()
        def __getattr__(self, name):
            raise AssertionError("source must not be touched")
    with pytest.raises(ValueError, match="finite explicit"):
        predict_detection(
            object(), Source(), row(), settings={
                "fusion_recipe": object(), "level_plan": object(),
                "tta_scales": generator(),
            },
        )


def generator():
    yield 32


def _feature_trace(image_row, view_size=4):
    sx = float(view_size) / image_row.width
    sy = float(view_size) / image_row.height
    forward = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]])
    return GeometryTrace(
        source_wh=(image_row.width, image_row.height),
        view_wh=(view_size, view_size),
        operations=(),
        source_to_view=forward,
        view_to_source=np.linalg.inv(forward),
    )


def _test_feature_recipe():
    from otuformer.vision.spatial_fusion import resolve_spatial_fusion

    return resolve_spatial_fusion(
        ("blocks.0", "blocks.2"), (2, 2),
        kind="same-grid", aggregation=None, width=2,
    )


class _BatchSource:
    layers = ("blocks.0", "blocks.2")
    online = False

    def __init__(self, view_size=4):
        self.view_size = int(view_size)
        self.contract = type("C", (), {
            "input_hw": (self.view_size, self.view_size),
            "patch_hw": (2, 2),
        })()
        self.iter_calls = []
        self.prepare_threads = []
        self.prepared_batch_sizes = []

    def _grid(self, image_row):  # noqa: PLR0913
        from otuformer.vision.spatial_source import SpatialGrid

        trace = _feature_trace(image_row, self.view_size)
        offset = 0.0 if image_row.image_key == "a" else 0.5
        layer_a = (torch.arange(8, dtype=torch.float32) + offset).reshape(2, 2, 2)
        layer_b = (torch.arange(8, 16, dtype=torch.float32) + offset).reshape(2, 2, 2)
        return SpatialGrid(
            image_key=image_row.image_key, descriptors=layer_a, trace=trace,
            coverage=torch.ones(2, 2),
            conservative_valid=torch.ones(2, 2, dtype=torch.bool),
            identity={}, layer_descriptors=(layer_a, layer_b),
        )

    def iter_grids(self, rows, *, feature_source, batch_size, num_workers):
        rows = tuple(rows)
        self.iter_calls.append((tuple(r.image_key for r in rows), batch_size, num_workers))
        for image_row in rows:
            yield self._grid(image_row)


class _OnlineBatchSource(_BatchSource):
    online = True

    def prepare_views(self, requests, *, num_workers=0):
        from types import SimpleNamespace
        import threading

        self.prepare_threads.append(threading.get_ident())
        self.prepared_batch_sizes.append(len(requests))
        return [SimpleNamespace(row=request.row) for request in requests]

    def encode_views(self, views, *, feature_source, requires_grad):
        return [self._grid(view.row) for view in views]


class _BatchModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("dummy", torch.zeros(1))
        self.batch_sizes = []
        self.forward_threads = []
        self.forward_device_types = []

    def forward(self, batch):
        import threading

        self.batch_sizes.append(len(batch.rows))
        self.forward_threads.append(threading.get_ident())
        self.forward_device_types.append(str(torch.tensor(0).device))
        size = len(batch.rows)
        logits = torch.zeros(size, 2, 2, dtype=torch.float32)
        boxes = torch.zeros(size, 2, 4, dtype=torch.float32)
        active = torch.ones(size, 2, dtype=torch.bool)
        for index, image_row in enumerate(batch.rows):
            if image_row.image_key == "bad":
                if size == 1:
                    raise ValueError("bad row")
                raise RuntimeError("bad batch")
            if image_row.image_key == "b":
                logits[index] = torch.tensor([[0.8, -0.8], [0.1, 0.1]])
                boxes[index] = torch.tensor([[0.05, 0.05, 0.4, 0.4], [0.8, 0.7, 0.25, 0.25]])
            else:
                logits[index] = torch.tensor([[0.2, 0.2], [0.1, -0.1]])
                boxes[index] = torch.tensor([[0.4, 0.4, 0.3, 0.3], [0.7, 0.6, 0.2, 0.2]])
        return type("Out", (), {"one_to_one": (BranchOutput(logits=logits, boxes=boxes, active=active),)})()


def _batch_settings(recipe, plan, **overrides):
    settings = {
        "fusion_recipe": recipe,
        "level_plan": plan,
        "min_score": 0.0,
        "max_detections": 2,
        "nms_iou": 0.5,
        "category_indices": None,
        "num_workers": 0,
        "batch_size": 2,
        "prefetch": False,
    }
    settings.update(overrides)
    return settings


def test_decode_detections_batch_matches_serial_with_order_and_filtering():
    from otuformer.downstream.detect.prediction import decode_detections_batch

    rows = [row("a"), row("b", width=100, height=80), row("c", width=120, height=60)]
    traces = [trace(), padded_trace(), trace(120, 60)]
    logits = torch.tensor([
        [[0.0, 0.0], [0.0, 0.0]],
        [[-5.0, 4.0], [2.0, -2.0]],
        [[3.0, 1.0], [1.0, 3.0]],
    ])
    boxes = torch.tensor([
        [[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]],
        [[0.02, 0.5, 0.05, 0.05], [0.5, 0.5, 1.4, 1.2]],
        [[0.5, 0.5, 0.4, 0.4], [0.55, 0.5, 0.3, 0.3]],
    ])
    active = torch.ones(3, 2, dtype=torch.bool)
    active[0, 1] = False
    output = BranchOutput(logits=logits, boxes=boxes, active=active)
    for max_detections in (0, 1, 2, 10, None):
        for categories in (None, (1,), (0, 1)):
            batched = decode_detections_batch(
                output, rows, traces, min_score=0.0,
                max_detections=max_detections, category_indices=categories,
            )
            serial = tuple(
                decode_detections(
                    BranchOutput(logits=logits[index:index + 1], boxes=boxes[index:index + 1], active=active[index:index + 1]),
                    rows[index], traces[index], min_score=0.0,
                    max_detections=max_detections, category_indices=categories,
                )
                for index in range(3)
            )
            for expected, actual in zip(serial, batched):
                assert actual.image_key == expected.image_key
                assert actual.order == expected.order
                np.testing.assert_allclose(actual.boxes_xywh, expected.boxes_xywh, atol=1e-5)
                np.testing.assert_allclose(actual.scores, expected.scores, atol=1e-7)
                assert actual.class_indices.tolist() == expected.class_indices.tolist()
                assert actual.clipped.tolist() == expected.clipped.tolist()


def test_predict_detection_batch_uses_true_batches_and_matches_serial():
    from otuformer.downstream.detect.levels import plan_detection_levels
    from otuformer.downstream.detect.prediction import predict_detection_batch

    recipe = _test_feature_recipe()
    plan = plan_detection_levels(recipe, (2, 2), policy="all")
    rows = (row("a"), row("b", width=100, height=80))
    serial_model = _BatchModel()
    batch_model = _BatchModel()
    serial_source = _BatchSource()
    batch_source = _BatchSource()
    settings = _batch_settings(recipe, plan)
    serial = tuple(
        predict_detection(serial_model, serial_source, image_row, settings=settings)
        for image_row in rows
    )
    outcomes = predict_detection_batch(batch_model, batch_source, rows, settings=settings)
    assert [error for _, error in outcomes] == [None, None]
    assert batch_model.batch_sizes == [2]
    assert serial_model.batch_sizes == [1, 1]
    assert batch_source.iter_calls == [(("a", "b"), 2, 0)]
    for expected, (actual, _error) in zip(serial, outcomes):
        assert actual.image_key == expected.image_key
        assert actual.order == expected.order
        assert actual.class_indices.tolist() == expected.class_indices.tolist()
        np.testing.assert_allclose(actual.boxes_xywh, expected.boxes_xywh, atol=1e-5)
        np.testing.assert_allclose(actual.scores, expected.scores, atol=1e-7)
        assert actual.clipped.tolist() == expected.clipped.tolist()


def test_predict_detection_batch_prefetch_overlaps_preparation_and_isolates_failures():
    from otuformer.downstream.detect.levels import plan_detection_levels
    import threading
    from otuformer.downstream.detect.prediction import predict_detection_batch

    recipe = _test_feature_recipe()
    plan = plan_detection_levels(recipe, (2, 2), policy="all")
    rows = (row("a"), row("bad"), row("b"))
    model = _BatchModel()
    source = _OnlineBatchSource()
    settings = _batch_settings(recipe, plan, prefetch=True)
    outcomes = predict_detection_batch(model, source, rows, settings=settings)
    assert outcomes[0][0] is not None and outcomes[0][1] is None
    assert outcomes[1][0] is None and isinstance(outcomes[1][1], ValueError)
    assert outcomes[2][0] is not None and outcomes[2][1] is None
    assert outcomes[2][0].image_key == "b"
    main_thread = threading.get_ident()
    assert source.prepare_threads and all(thread_id != main_thread for thread_id in source.prepare_threads)
    serial_source = _OnlineBatchSource()
    serial_model = _BatchModel()
    outcomes_serial = predict_detection_batch(
        serial_model, serial_source, rows,
        settings=_batch_settings(recipe, plan, prefetch=False),
    )
    assert serial_source.prepare_threads
    assert all(thread_id == main_thread for thread_id in serial_source.prepare_threads)
    assert outcomes_serial[1][0] is None and isinstance(outcomes_serial[1][1], ValueError)


def test_predict_detection_batch_prefetch_preserves_chunk_order():
    from otuformer.downstream.detect.levels import plan_detection_levels
    from otuformer.downstream.detect.prediction import predict_detection_batch

    recipe = _test_feature_recipe()
    plan = plan_detection_levels(recipe, (2, 2), policy="all")
    rows = tuple(row(key) for key in ("a", "b", "c", "d", "e"))
    model = _BatchModel()
    source = _OnlineBatchSource()
    settings = _batch_settings(recipe, plan, prefetch=True, batch_size=2)
    outcomes = predict_detection_batch(model, source, rows, settings=settings)
    assert [error for _, error in outcomes] == [None] * 5
    assert [prediction.image_key for prediction, _ in outcomes] == [r.image_key for r in rows]
    assert model.batch_sizes == [2, 2, 1]


def test_predict_detection_batch_tta_parity_with_serial():
    from otuformer.downstream.detect.levels import plan_detection_levels
    from otuformer.downstream.detect.prediction import predict_detection_batch

    recipe = _test_feature_recipe()
    plan = plan_detection_levels(recipe, (2, 2), policy="all")
    rows = (row("a"), row("b"))
    common = {
        "fusion_recipe": recipe, "level_plan": plan,
        "min_score": 0.0, "max_detections": 2, "nms_iou": 0.5,
        "category_indices": None, "num_workers": 0, "batch_size": 2,
        "prefetch": False, "tta_scales": (8,),
    }
    serial_base = _BatchSource(4)
    serial_scale = _BatchSource(8)
    serial_model = _BatchModel()
    serial_settings = _batch_settings(recipe, plan, **common)
    serial_settings["scale_sources"] = (serial_scale,)
    serial = tuple(
        predict_detection(serial_model, serial_base, image_row, settings=serial_settings)
        for image_row in rows
    )
    batch_base = _BatchSource(4)
    batch_scale = _BatchSource(8)
    batch_model = _BatchModel()
    batch_settings = _batch_settings(recipe, plan, **common)
    batch_settings["scale_sources"] = (batch_scale,)
    outcomes = predict_detection_batch(
        batch_model, batch_base, rows, settings=batch_settings,
    )
    assert [error for _, error in outcomes] == [None, None]
    for expected, (actual, _error) in zip(serial, outcomes):
        assert actual.order == expected.order
        assert actual.class_indices.tolist() == expected.class_indices.tolist()
        assert actual.clipped.tolist() == expected.clipped.tolist()
        np.testing.assert_allclose(actual.boxes_xywh, expected.boxes_xywh, atol=1e-5)
        np.testing.assert_allclose(actual.scores, expected.scores, atol=1e-7)


def test_decode_detections_sync_free_single_transfer(monkeypatch):
    from otuformer.downstream.detect.prediction import decode_detections_batch

    rows = (row("a"), row("b"))
    traces = (trace(), padded_trace())
    logits = torch.tensor([[[0.0, 0.0]], [[1.0, -1.0]]])
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]], [[0.3, 0.4, 0.2, 0.2]]])
    active = torch.ones(2, 1, dtype=torch.bool)
    calls = []
    original_cpu = torch.Tensor.cpu

    def cpu_spy(self, *args, **kwargs):
        calls.append(int(self.numel()))
        return original_cpu(self, *args, **kwargs)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("decode must not synchronize via item/tolist")

    monkeypatch.setattr(torch.Tensor, "cpu", cpu_spy)
    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    monkeypatch.setattr(torch.Tensor, "tolist", forbidden)
    batch = decode_detections_batch(
        BranchOutput(logits=logits, boxes=boxes, active=active),
        rows, traces, min_score=0.0, max_detections=10,
    )
    assert len(calls) == 1
    single = decode_detections(
        BranchOutput(logits=logits[:1], boxes=boxes[:1], active=active[:1]),
        rows[0], traces[0], min_score=0.0, max_detections=10,
    )
    assert len(calls) == 2
    assert single.image_key == rows[0].image_key
    assert batch[0].image_key == rows[0].image_key


def test_iter_predict_detection_batch_is_lazy_and_bounded():
    from otuformer.downstream.detect.levels import plan_detection_levels
    from otuformer.downstream.detect.prediction import iter_predict_detection_batch

    recipe = _test_feature_recipe()
    plan = plan_detection_levels(recipe, (2, 2), policy="all")
    rows = tuple(row(key) for key in ("a", "b", "c", "d", "e", "f"))
    model = _BatchModel()
    source = _OnlineBatchSource()
    settings = _batch_settings(recipe, plan, prefetch=True, batch_size=2)
    iterator = iter_predict_detection_batch(
        model, source, rows, settings=settings,
    )
    try:
        first_prediction, first_error = next(iterator)
        assert first_error is None and first_prediction.image_key == "a"
        assert model.batch_sizes == [2]
        assert source.prepared_batch_sizes
        assert max(source.prepared_batch_sizes) <= 2
        assert len(source.prepared_batch_sizes) <= 2
        rest = list(iterator)
        assert [error for _, error in rest] == [None] * 5
        assert [prediction.image_key for prediction, _ in rest] == [
            "b", "c", "d", "e", "f",
        ]
        assert model.batch_sizes == [2, 2, 2]
    finally:
        iterator.close()


def test_mps_decode_near_floor_and_exact_boundary_clipping_single_and_batch():
    import pytest

    if not (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and getattr(torch.backends.mps, "is_built", lambda: True)()
    ):
        pytest.skip("MPS is unavailable on this host")
    from otuformer.downstream.detect.prediction import decode_detections_batch
    from otuformer.downstream.detect.targets import map_detection_box_to_source

    device = torch.device("mps")
    image_row = row()
    geometry = padded_trace()
    logits = torch.zeros((1, 1, 1), device=device)
    boxes = torch.tensor(
        [[[0.5, 0.5, 0.2, 0.2]]], device=device, dtype=torch.float32,
    )
    active = torch.ones((1, 1), dtype=torch.bool, device=device)
    output = BranchOutput(logits=logits, boxes=boxes, active=active)
    near_floor = decode_detections(
        BranchOutput(logits=logits[0], boxes=boxes[0], active=active[0]),
        image_row, geometry, min_score=0.50000001, max_detections=10,
    )
    near_floor_batch = decode_detections_batch(
        output, (image_row,), (geometry,), min_score=0.50000001,
        max_detections=10,
    )
    assert near_floor.scores.shape[0] == 0
    assert near_floor_batch[0].scores.shape[0] == 0
    equal_floor = decode_detections_batch(
        output, (image_row,), (geometry,), min_score=0.5, max_detections=10,
    )
    assert equal_floor[0].scores.shape[0] == 1

    box_values = np.array(
        [0.6925426721572876, 0.5, 0.4482480585575104, 0.20000000298023224],
        dtype=np.float32,
    )
    view_boxes = (
        box_values * np.array([120.0, 100.0, 120.0, 100.0], dtype=np.float32)
    ).astype(np.float64)
    baseline = map_detection_box_to_source(view_boxes.tolist(), geometry)
    assert baseline is not None and baseline[1] is True
    edge_boxes = torch.tensor(
        [[[float(box_values[0]), float(box_values[1]),
           float(box_values[2]), float(box_values[3])]]],
        device=device, dtype=torch.float32,
    )
    edge_output = BranchOutput(logits=logits, boxes=edge_boxes, active=active)
    single = decode_detections(
        BranchOutput(logits=logits[0], boxes=edge_boxes[0], active=active[0]),
        image_row, geometry, min_score=0.0, max_detections=1,
    )
    batch = decode_detections_batch(
        edge_output, (image_row,), (geometry,), min_score=0.0, max_detections=1,
    )[0]
    assert single.clipped.tolist() == [True]
    assert batch.clipped.tolist() == [True]
    assert batch.order == single.order
    np.testing.assert_allclose(
        single.boxes_xywh, np.asarray([baseline[0]], dtype=np.float32),
        atol=1e-5, rtol=0.0,
    )


def test_non_affine_projective_decode_is_sync_free_and_preserves_degeneracy(monkeypatch):
    import pytest
    import otuformer.downstream.detect.prediction as prediction

    decode_detections_batch = prediction.decode_detections_batch
    image_row = row("projective", width=10, height=10)
    forward = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0001, 0.0, 1.0]],
        dtype=np.float64,
    )
    inverse = np.linalg.inv(forward)
    projective = GeometryTrace(
        source_wh=(10, 10), view_wh=(10, 10), operations=(),
        source_to_view=forward, view_to_source=inverse,
    )
    monkeypatch.setattr(
        prediction, "validate_detection_support_domain",
        lambda trace: (0.0, 0.0, 10.0, 10.0),
    )
    logits = torch.tensor([[[0.0]]])
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]]])
    active = torch.ones((1, 1), dtype=torch.bool)
    output = BranchOutput(logits=logits, boxes=boxes, active=active)
    calls = []
    original_cpu = torch.Tensor.cpu

    def cpu_spy(self, *args, **kwargs):
        calls.append(int(self.numel()))
        return original_cpu(self, *args, **kwargs)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("non-affine decode attempted a device sync")

    monkeypatch.setattr(torch.Tensor, "cpu", cpu_spy)
    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    monkeypatch.setattr(torch.Tensor, "tolist", forbidden)
    monkeypatch.setattr(torch.Tensor, "__bool__", forbidden)
    single = decode_detections(
        BranchOutput(logits=logits[0], boxes=boxes[0], active=active[0]),
        image_row, projective, min_score=0.0, max_detections=1,
    )
    assert calls == [1 * 8 + 1]
    batch = decode_detections_batch(
        output, (image_row,), (projective,), min_score=0.0, max_detections=1,
    )
    assert calls == [1 * 8 + 1, 1 * (1 * 8 + 1)]
    assert batch[0].order == single.order
    np.testing.assert_allclose(batch[0].boxes_xywh, single.boxes_xywh, atol=1e-7)

    degenerate_inverse = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.1, 0.0, 1.0]],
        dtype=np.float64,
    )
    degenerate = GeometryTrace(
        source_wh=(10, 10), view_wh=(10, 10), operations=(),
        source_to_view=np.linalg.inv(degenerate_inverse),
        view_to_source=degenerate_inverse,
    )
    edge_boxes = torch.tensor([[[1.0, 0.5, 0.2, 0.2]]])
    edge_active = torch.ones((1, 1), dtype=torch.bool)
    edge_output = BranchOutput(logits=logits, boxes=edge_boxes, active=edge_active)
    with pytest.raises(ValueError, match="degenerate geometry map"):
        decode_detections(
            BranchOutput(logits=logits[0], boxes=edge_boxes[0], active=edge_active[0]),
            image_row, degenerate, min_score=0.0, max_detections=1,
        )
    with pytest.raises(ValueError, match="degenerate geometry map"):
        decode_detections_batch(
            edge_output, (image_row,), (degenerate,), min_score=0.0,
            max_detections=1,
        )


def test_mps_affine_decode_reduces_candidates_to_bounded_payload(monkeypatch):
    import pytest

    if not (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and getattr(torch.backends.mps, "is_built", lambda: True)()
    ):
        pytest.skip("MPS is unavailable on this host")
    from otuformer.downstream.detect.prediction import decode_detections_batch

    device = torch.device("mps")
    image_row = row()
    geometry = padded_trace()
    queries, classes, cap = 64, 3, 5
    logits = torch.zeros((2, queries, classes), device=device)
    boxes = torch.full((2, queries, 4), 0.25, device=device)
    boxes[..., 0] = 0.5
    boxes[..., 1] = 0.5
    active = torch.ones((2, queries), dtype=torch.bool, device=device)
    calls = []
    original_cpu = torch.Tensor.cpu

    def cpu_spy(self, *args, **kwargs):
        calls.append(int(self.numel()))
        return original_cpu(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", cpu_spy)
    single = decode_detections(
        BranchOutput(logits=logits[0], boxes=boxes[0], active=active[0]),
        image_row, geometry, min_score=0.0, max_detections=cap,
    )
    assert calls == [cap * 8 + 1]
    batch = decode_detections_batch(
        BranchOutput(logits=logits, boxes=boxes, active=active),
        (image_row, row("b")), (geometry, geometry),
        min_score=0.0, max_detections=cap,
    )
    assert calls == [cap * 8 + 1, 2 * (cap * 8 + 1)]
    assert single.scores.shape[0] == cap
    assert batch[0].scores.shape[0] == cap
    assert batch[1].scores.shape[0] == cap


def test_mps_exact_affine_source_edge_eligibility_refills_cap_single_and_batch():
    import pytest

    if not (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and getattr(torch.backends.mps, "is_built", lambda: True)()
    ):
        pytest.skip("MPS is unavailable on this host")
    from otuformer.downstream.detect.prediction import decode_detections_batch

    device = torch.device("mps")
    sx = 204.0 / 101.0
    sy = 204.0 / 80.0
    forward = np.array(
        [[sx, 0.0, 10.0], [0.0, sy, 10.0], [0.0, 0.0, 1.0]], dtype=np.float64,
    )
    geometry = GeometryTrace(
        source_wh=(101, 80), view_wh=(224, 224), operations=(),
        source_to_view=forward, view_to_source=np.linalg.inv(forward),
    )
    image_row = row("edge", width=101, height=80)
    boxes = torch.tensor(
        [[[0.9553571939468384, 0.5, 0.2, 0.2],
          [0.5, 0.5, 0.2, 0.2]]],
        dtype=torch.float32, device=device,
    )
    logits = torch.tensor(
        [[[[5.0], [4.0]]]], dtype=torch.float32, device=device,
    )
    active = torch.ones((1, 2), dtype=torch.bool, device=device)
    output = BranchOutput(logits=logits[0], boxes=boxes, active=active)
    single = decode_detections(
        BranchOutput(logits=logits[0, 0], boxes=boxes[0], active=active[0]),
        image_row, geometry, min_score=0.0, max_detections=1,
    )
    batch = decode_detections_batch(
        output, (image_row,), (geometry,), min_score=0.0, max_detections=1,
    )[0]
    assert single.order == ((0, 1, 0),)
    assert batch.order == ((0, 1, 0),)
    assert single.scores.tolist() == pytest.approx([0.9820137619972229])
    assert batch.scores.tolist() == pytest.approx([0.9820137619972229])
    np.testing.assert_allclose(
        single.boxes_xywh,
        np.asarray([[39.40980529785156, 31.215686798095703,
                     22.180391311645508, 17.568626403808594]], dtype=np.float32),
        atol=1e-5, rtol=0.0,
    )
    np.testing.assert_allclose(batch.boxes_xywh, single.boxes_xywh, atol=1e-7)


def test_mps_non_affine_projective_decode_is_bounded_and_preserves_degeneracy():
    import pytest
    import otuformer.downstream.detect.prediction as prediction

    if not (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and getattr(torch.backends.mps, "is_built", lambda: True)()
    ):
        pytest.skip("MPS is unavailable on this host")
    decode_detections_batch = prediction.decode_detections_batch
    monkeypatch = pytest.MonkeyPatch()
    image_row = row("projective-mps", width=10, height=10)
    forward = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0001, 0.0, 1.0]],
        dtype=np.float64,
    )
    inverse = np.linalg.inv(forward)
    projective = GeometryTrace(
        source_wh=(10, 10), view_wh=(10, 10), operations=(),
        source_to_view=forward, view_to_source=inverse,
    )
    monkeypatch.setattr(
        prediction, "validate_detection_support_domain",
        lambda trace: (0.0, 0.0, 10.0, 10.0),
    )
    device = torch.device("mps")
    logits = torch.tensor([[[0.0]]], dtype=torch.float32, device=device)
    boxes = torch.tensor(
        [[[0.5, 0.5, 0.2, 0.2]]], dtype=torch.float32, device=device,
    )
    active = torch.ones((1, 1), dtype=torch.bool, device=device)
    output = BranchOutput(logits=logits, boxes=boxes, active=active)
    calls = []
    original_cpu = torch.Tensor.cpu

    def cpu_spy(self, *args, **kwargs):
        calls.append(int(self.numel()))
        return original_cpu(self, *args, **kwargs)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("non-affine MPS decode attempted a device sync")

    monkeypatch.setattr(torch.Tensor, "cpu", cpu_spy)
    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    monkeypatch.setattr(torch.Tensor, "tolist", forbidden)
    monkeypatch.setattr(torch.Tensor, "__bool__", forbidden)
    try:
        single = decode_detections(
            BranchOutput(logits=logits[0], boxes=boxes[0], active=active[0]),
            image_row, projective, min_score=0.0, max_detections=1,
        )
        assert calls == [1 * 8 + 1]
        batch = decode_detections_batch(
            output, (image_row,), (projective,), min_score=0.0, max_detections=1,
        )
        assert calls == [1 * 8 + 1, 1 * (1 * 8 + 1)]
        assert batch[0].order == single.order
        np.testing.assert_allclose(batch[0].boxes_xywh, single.boxes_xywh, atol=1e-5)
        degenerate_inverse = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.1, 0.0, 1.0]],
            dtype=np.float64,
        )
        degenerate = GeometryTrace(
            source_wh=(10, 10), view_wh=(10, 10), operations=(),
            source_to_view=np.linalg.inv(degenerate_inverse),
            view_to_source=degenerate_inverse,
        )
        edge_boxes = torch.tensor(
            [[[1.0, 0.5, 0.2, 0.2]]], dtype=torch.float32, device=device,
        )
        with pytest.raises(ValueError, match="degenerate geometry map"):
            decode_detections(
                BranchOutput(
                    logits=logits[0], boxes=edge_boxes[0], active=active[0],
                ),
                image_row, degenerate, min_score=0.0, max_detections=1,
            )
    finally:
        monkeypatch.undo()
