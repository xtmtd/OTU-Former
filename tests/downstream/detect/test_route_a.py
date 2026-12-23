"""Route A revision tests: recipe defaults, RPE/SDPA, caching and diagnostics."""

from __future__ import annotations

import copy
import io
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from otuformer.downstream.detect import runtime, training
from otuformer.downstream.detect.criterion import detection_losses
from otuformer.downstream.detect.decoder import DecoderLayer, _attend, _attend_sdpa
from otuformer.downstream.detect.denoising import build_denoising_inputs
from otuformer.downstream.detect.features import prepare_detection_features
from otuformer.downstream.detect.levels import plan_detection_levels
from otuformer.downstream.detect.model import (
    DetectionBatch, DetectionModel, DetectionRecipe, build_detector,
)
from otuformer.downstream.detect.records import (
    CategoryMap, DetectionSelection, DetectionTarget,
)
from otuformer.downstream.detect.runtime import validate_detect_request
from otuformer.downstream.detect.snapshots import DetectionPersistence
from otuformer.downstream.detect.training import fit_detection
from otuformer.utils.logging import TeeLogger
from otuformer.vision.spatial_fusion import SpatialFusion, resolve_spatial_fusion

from tests.downstream.detect.test_model import _level
from tests.downstream.detect.test_training import (
    RecordingMetrics, RecordingPersistence, make_rows, make_settings, make_source,
    fusion_recipe,
)
from tests.downstream.detect.test_training_integration import _setup


def _model(recipe):
    return build_detector(
        recipe,
        resolve_spatial_fusion(
            ("blocks.11",), (recipe.hidden_dim,), kind="single-stage", aggregation=None
        ),
        categories=CategoryMap(("Head",), (7,)),
        executed_prefix=1,
        device=torch.device("cpu"),
    )


def _small_recipe(**overrides):
    values = dict(
        hidden_dim=8, encoder_layers=1, decoder_layers=1, heads=2,
        ffn_dim=16, rpe_hidden_dim=4, num_queries=20,
        one_to_many_queries=0, cdn_num_denoising=0,
    )
    values.update(overrides)
    return DetectionRecipe(**values)


def _target():
    return DetectionTarget(
        boxes=torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
        labels=torch.tensor([0], dtype=torch.int64),
        ignore_boxes=torch.zeros((0, 4)),
        annotation_ids=(1,),
    )


# --- R1: configurable recipe and disabled branches -------------------------


def test_recipe_defaults_zero_branch_semantics_and_validation():
    recipe = DetectionRecipe()
    assert recipe.num_queries == 300
    assert recipe.one_to_many_queries == 0
    assert recipe.cdn_num_denoising == 100
    assert recipe.rpe_hidden_dim == 224
    assert _small_recipe(one_to_many_queries=0, cdn_num_denoising=0).one_to_many_queries == 0
    with pytest.raises(ValueError, match="non-negative integer"):
        DetectionRecipe(one_to_many_queries=-1)
    with pytest.raises(ValueError, match="non-negative integer"):
        DetectionRecipe(cdn_num_denoising=-1)
    with pytest.raises(ValueError, match="positive integer"):
        DetectionRecipe(rpe_hidden_dim=0)
    with pytest.raises(ValueError, match="positive integer"):
        DetectionRecipe(num_queries=0)

    recipe = _small_recipe()
    model = _model(recipe)
    assert hasattr(model, "query_content_1")
    assert not hasattr(model, "query_content_m")
    assert all("query_content_m" not in name for name, _ in model.named_parameters())
    batch = DetectionBatch(
        rows=(SimpleNamespace(image_key="a"),),
        levels=((_level(4, 4, 64, recipe.hidden_dim),),),
        targets=(_target(),),
    )
    output = model(batch)
    assert output.one_to_many
    assert all(branch.logits.shape[1] == 0 for branch in output.one_to_many)
    losses = detection_losses(output, (batch.targets[0],), recipe=recipe)
    assert not any(name.startswith("one_to_many_") for name in losses)
    assert not any(name.startswith("denoising_") for name in losses)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_default_disabled_o2m_tiny_grid_trains_with_q1_targets():
    recipe = _small_recipe(num_queries=300, decoder_layers=1)
    model = _model(recipe)
    batch = DetectionBatch(
        rows=(SimpleNamespace(image_key="a"),),
        levels=((_level(7, 7, 224, recipe.hidden_dim),),),
        targets=(_target(),),
    )
    output = model(batch)
    assert int(output.one_to_one[0].active[0].sum()) >= 1
    assert output.one_to_many[0].logits.shape[1] == 0


def test_cdn_disabled_construction_and_query_alias_resolution():
    target = _target()
    embed = torch.nn.Embedding(2, 8)
    recipe = _small_recipe(cdn_num_denoising=0)
    assert build_denoising_inputs(
        (target,), recipe=recipe, class_embed=embed, view_wh=((64, 64),)
    ) is None

    base = {
        "train_data": "t.csv", "val_data": "v.csv", "coco_instances": "c.json",
        "checkpoint": "m.pth", "input_images_dir": "images", "out_dir": "out",
    }
    values = validate_detect_request("train", base)
    assert values["one_to_one_queries"] == 300
    assert values["one_to_many_queries"] == 0
    assert values["num_denoising"] == 100
    assert values["rpe_hidden_dim"] == 224

    canonical = validate_detect_request(
        "train", {
            **base, "one_to_one_queries": 80,
            "one_to_many_queries": 30, "num_denoising": 0, "rpe_hidden_dim": 64,
        },
        explicit_options=frozenset({"one_to_one_queries"}),
    )
    assert canonical["one_to_one_queries"] == 80
    assert "num_queries" not in canonical
    assert canonical["one_to_many_queries"] == 30
    assert canonical["num_denoising"] == 0
    assert canonical["rpe_hidden_dim"] == 64
    with pytest.raises(ValueError, match="no longer supported"):
        validate_detect_request("train", {**base, "num_queries": 120})
    with pytest.raises(ValueError, match="non-negative"):
        validate_detect_request("train", {**base, "one_to_many_queries": -1})
    with pytest.raises(ValueError, match="non-negative"):
        validate_detect_request("train", {**base, "num_denoising": -1})
    with pytest.raises(ValueError, match="positive"):
        validate_detect_request("train", {**base, "rpe_hidden_dim": 0})
    predict = {
        "head": "head.pth", "checkpoint": "m.pth",
        "input_images_dir": "images", "out_dir": "out",
    }
    with pytest.raises(ValueError, match="active only for train"):
        validate_detect_request("predict", {**predict, "rpe_hidden_dim": 128})


# --- R2: exact RPE axis decomposition and SDPA -----------------------------


def _grid_centres(height, width, xs, ys):
    x = torch.as_tensor(xs, dtype=torch.float32)
    y = torch.as_tensor(ys, dtype=torch.float32)
    return torch.stack(
        (x[None, :].expand(height, width), y[:, None].expand(height, width)), dim=-1
    ).reshape(-1, 2)


def test_rpe_axis_decomposition_parity_gradients_and_fallback():
    torch.manual_seed(0)
    layer = DecoderLayer(hidden_dim=8, heads=2, ffn_dim=16, rpe_hidden_dim=4)
    boxes = torch.tensor(
        [[[40.0, 35.0, 20.0, 30.0], [70.0, 50.0, 50.0, 25.0]]], requires_grad=True
    )
    c1 = _grid_centres(3, 4, [5.0, 17.0, 29.0, 41.0], [7.0, 19.0, 31.0])
    c2 = _grid_centres(2, 2, [12.0, 36.0], [14.0, 38.0])
    centres = torch.cat((c1, c2), dim=0).unsqueeze(0)
    general = layer.rpe_bias(boxes, centres)
    decomposed = layer.rpe_bias(
        boxes, centres, key_grid_shapes=(((3, 4), (2, 2)),)
    )
    torch.testing.assert_close(decomposed, general, atol=1e-6, rtol=1e-6)
    grads_general = torch.autograd.grad(general.sum(), boxes, retain_graph=True)[0]
    grads_decomposed = torch.autograd.grad(decomposed.sum(), boxes, retain_graph=True)[0]
    torch.testing.assert_close(
        grads_decomposed, grads_general, atol=2e-5, rtol=2e-5
    )
    params = [p for p in layer.parameters() if p.requires_grad]
    param_grads_general = torch.autograd.grad(
        general.sum(), params, retain_graph=True, allow_unused=True
    )
    param_grads_decomposed = torch.autograd.grad(
        decomposed.sum(), params, allow_unused=True
    )
    for left, right in zip(param_grads_decomposed, param_grads_general):
        if left is None or right is None:
            assert left is None and right is None
        else:
            torch.testing.assert_close(left, right, atol=2e-5, rtol=2e-5)
    # Multi-batch rows with different per-row key padding and different grids.
    centres2 = torch.zeros((2, 17, 2))
    centres2[0, :16] = torch.cat((c1, c2), dim=0)
    centres2[1, :16] = torch.cat((c1, c2), dim=0) + torch.tensor([1.0, -1.0])
    boxes2 = boxes.expand(2, -1, -1).detach().clone().requires_grad_(True)
    general2 = layer.rpe_bias(boxes2, centres2)
    decomposed2 = layer.rpe_bias(
        boxes2, centres2,
        key_grid_shapes=(((3, 4), (2, 2)), ((3, 4), (2, 2))),
    )
    torch.testing.assert_close(decomposed2[..., :16], general2[..., :16], atol=1e-6, rtol=1e-6)
    assert torch.count_nonzero(decomposed2[..., 16:]) == 0
    # Non-Cartesian centres must use the general path byte-for-byte.
    non_cart = centres.clone()
    non_cart[0, 5, 0] += 3.5
    torch.testing.assert_close(
        layer.rpe_bias(boxes.detach(), non_cart),
        layer.rpe_bias(
            boxes.detach(), non_cart, key_grid_shapes=(((3, 4), (2, 2)),)
        ),
        atol=0, rtol=0,
    )
    # Requiring centre gradients falls back to preserve all input gradients.
    centres_req = centres.detach().clone().requires_grad_(True)
    out_req = layer.rpe_bias(
        boxes.detach(), centres_req, key_grid_shapes=(((3, 4), (2, 2)),)
    )
    grad_req = torch.autograd.grad(out_req.sum(), centres_req)[0]
    assert torch.isfinite(grad_req).all() and bool((grad_req != 0).any())


def test_rpe_axis_decomposition_broadcasts_shared_key_centres():
    torch.manual_seed(5)
    layer = DecoderLayer(hidden_dim=8, heads=2, ffn_dim=16, rpe_hidden_dim=4)
    boxes = torch.rand(2, 3, 4, requires_grad=True) * 50 + 10
    keys_2d = _grid_centres(2, 2, [12.0, 30.0], [10.0, 28.0])
    grids = (((2, 2),), ((2, 2),))
    params = [p for p in layer.parameters() if p.requires_grad]
    for keys in (keys_2d, keys_2d.unsqueeze(0)):
        general = layer.rpe_bias(boxes, keys)
        decomposed = layer.rpe_bias(boxes, keys, key_grid_shapes=grids)
        assert decomposed.shape == (2, 2, 3, 4) == general.shape
        torch.testing.assert_close(decomposed, general, atol=1e-6, rtol=1e-6)
        box_general = torch.autograd.grad(general.sum(), boxes, retain_graph=True)[0]
        box_decomposed = torch.autograd.grad(decomposed.sum(), boxes, retain_graph=True)[0]
        torch.testing.assert_close(
            box_decomposed, box_general, atol=2e-5, rtol=2e-5
        )
        param_general = torch.autograd.grad(
            general.sum(), params, retain_graph=True, allow_unused=True
        )
        param_decomposed = torch.autograd.grad(
            decomposed.sum(), params, allow_unused=True
        )
        for left, right in zip(param_decomposed, param_general):
            if left is None or right is None:
                assert left is None and right is None
            else:
                torch.testing.assert_close(left, right, atol=2e-5, rtol=2e-5)


def test_rpe_axis_decomposition_chunked_path_matches_direct(monkeypatch):
    import otuformer.downstream.detect.decoder as decoder_module

    torch.manual_seed(4)
    layer = DecoderLayer(hidden_dim=8, heads=2, ffn_dim=16, rpe_hidden_dim=4)
    boxes = torch.tensor(
        [[[40.0, 35.0, 20.0, 30.0], [70.0, 50.0, 50.0, 25.0]]], requires_grad=True
    )
    centres = _grid_centres(2, 3, [5.0, 15.0, 25.0], [8.0, 18.0]).unsqueeze(0)
    keys = (((2, 3),),)
    direct = layer.rpe_bias(boxes, centres, key_grid_shapes=keys)
    grads_direct = torch.autograd.grad(direct.sum(), boxes, retain_graph=True)[0]
    monkeypatch.setattr(decoder_module, "_RPE_DIRECT_ELEMENT_LIMIT", 1)
    monkeypatch.setattr(decoder_module, "_RPE_CHUNK_ELEMENT_LIMIT", 8)
    chunked = layer.rpe_bias(boxes, centres, key_grid_shapes=keys)
    grads_chunked = torch.autograd.grad(chunked.sum(), boxes)[0]
    torch.testing.assert_close(chunked, direct, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(grads_chunked, grads_direct, atol=2e-5, rtol=2e-5)


def test_cross_attention_sdpa_parity_masks_and_gradients():
    torch.manual_seed(1)
    batch, queries, keys, dim, heads = 2, 5, 9, 8, 2
    q = torch.randn(batch, queries, dim, requires_grad=True)
    k = torch.randn(batch, keys, dim, requires_grad=True)
    v = torch.randn(batch, keys, dim, requires_grad=True)
    bias = torch.randn(batch, heads, queries, keys, requires_grad=True)
    valid = torch.tensor([[True] * 9, [True] * 5 + [False] * 4])
    active = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    reference = _attend(
        q, k, v, heads=heads, bias=bias, key_valid=valid, active=active
    )
    actual = _attend_sdpa(
        q, k, v, heads=heads, bias=bias, key_valid=valid, active=active
    )
    torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)
    assert torch.count_nonzero(actual[1, 3:]) == 0
    assert torch.isfinite(actual).all()
    grads_ref = torch.autograd.grad(reference.sum(), (q, k, v, bias), retain_graph=True)
    grads_act = torch.autograd.grad(actual.sum(), (q, k, v, bias))
    for left, right in zip(grads_act, grads_ref):
        torch.testing.assert_close(left, right, atol=5e-5, rtol=5e-5)


# --- R3: frozen online feature caching -------------------------------------


class _CountingSource:
    online = True
    layers = ("blocks.0", "blocks.2")

    def __init__(self):
        self.prepare_calls = []
        self.encode_calls = []
        self.identity = {"checkpoint_sha256": "abc"}
        self.contract = SimpleNamespace(to_json=lambda: {"contract": "v1"})
        self.branch = "teacher"
        self.norm = "backbone"

    def prepare_views(self, requests, *, num_workers=0):
        self.prepare_calls.append(len(requests))
        for request in requests:
            yield SimpleNamespace(
                image_key=request.row.image_key,
                rgb=torch.zeros(3, 4, 4),
                trace=None,
            )

    def prepare_detection_views(self, requests, *, num_workers=0):
        self.prepare_calls.append(len(requests))
        for request in requests:
            yield SimpleNamespace(
                image_key=request.row.image_key,
                rgb=torch.zeros(3, 4, 4),
                trace=None,
            )

    def encode_views(self, views, *, feature_source, requires_grad=False):
        self.encode_calls.append((len(views), requires_grad))
        from otuformer.vision.geometry import GeometryTrace
        from otuformer.vision.spatial_source import SpatialGrid

        trace = GeometryTrace(
            source_wh=(4, 4), view_wh=(4, 4), operations=(),
            source_to_view=np.eye(3), view_to_source=np.eye(3),
        )
        for view in views:
            a = torch.ones(2, 2, 2)
            b = torch.ones(2, 2, 2) * 2
            yield SpatialGrid(
                image_key=view.image_key, descriptors=a, trace=trace,
                coverage=torch.ones(2, 2),
                conservative_valid=torch.ones(2, 2, dtype=torch.bool),
                identity={}, layer_descriptors=(a, b),
            )


def _feature_rows():
    return tuple(
        SimpleNamespace(image_key=f"row{i}.png", image_sha256=f"sha{i}", width=4, height=4)
        for i in range(3)
    )


def test_frozen_feature_cache_batches_once_and_bypasses_grad_or_augmentation():
    source = _CountingSource()
    recipe = resolve_spatial_fusion(
        ("blocks.0", "blocks.2"), (2, 2), kind="same-grid",
        aggregation=None, width=2,
    )
    plan = plan_detection_levels(recipe, (2, 2), policy="all")
    rows = _feature_rows()
    cache = {}
    fusion = SpatialFusion(recipe, executed_prefix=plan.executed_prefix)
    first = prepare_detection_features(
        source, rows, recipe=recipe, plan=plan, requires_grad=False,
        fusion=fusion, grid_cache=cache, cache_batch_size=2,
    )
    assert source.prepare_calls == [3]
    assert source.encode_calls == [(2, False), (1, False)]
    assert len(cache) == 3
    first_tensor = first[0][0].tensor.detach().clone()
    second = prepare_detection_features(
        source, rows, recipe=recipe, plan=plan, requires_grad=False,
        fusion=fusion, grid_cache=cache, cache_batch_size=2,
    )
    assert source.prepare_calls == [3]
    assert source.encode_calls == [(2, False), (1, False)]
    torch.testing.assert_close(second[0][0].tensor, first_tensor)
    # Grad-requiring or augmented calls bypass the cache.
    prepare_detection_features(
        source, rows[:1], recipe=recipe, plan=plan, requires_grad=True,
        fusion=fusion, grid_cache=cache, cache_batch_size=2,
    )
    assert source.encode_calls[-1] == (1, True)
    conservative = prepare_detection_features(
        source, rows[:1], recipe=recipe, plan=plan, requires_grad=False,
        fusion=fusion, augmentation="conservative", augmentation_seed=3,
        grid_cache=cache, cache_batch_size=2,
    )
    assert source.encode_calls[-1][0] == 1
    assert len(cache) == 3
    assert conservative
    # A different source identity uses a distinct cache namespace.
    other = _CountingSource()
    other.identity = {"checkpoint_sha256": "another"}
    prepare_detection_features(
        other, rows[:1], recipe=recipe, plan=plan, requires_grad=False,
        fusion=fusion, grid_cache=cache, cache_batch_size=2,
    )
    assert other.prepare_calls == [1] and other.encode_calls == [(1, False)]
    assert len(cache) == 4


def test_fit_reuses_frozen_cache_across_epochs(tmp_path):
    checkpoint, source, rows, train, val, fusion, plan = _setup(tmp_path)
    settings = {
        "detection_recipe": _small_recipe().to_json(),
        "fusion_recipe": fusion, "level_plan": plan,
        "feature_contract": source.contract.to_json(),
        "learning_rate": 1e-3, "max_epochs": 2, "batch_size": 2,
        "seed": 11, "save_every_epochs": 1, "device": "cpu", "run_id": "cache",
        "trainable_blocks": 0, "augmentation": "none",
    }
    original_encode = source.encode_views
    calls = []

    def spy(views, *, feature_source, requires_grad=False, keep_device=False):
        calls.append((len(views), bool(requires_grad)))
        return original_encode(
            views, feature_source=feature_source,
            requires_grad=requires_grad, keep_device=keep_device,
        )

    source.encode_views = spy
    with source:
        result = fit_detection(
            train, val, source, settings=settings, out_dir=tmp_path / "out",
            persistence=RecordingPersistence(), metrics=RecordingMetrics(),
        )
    assert result.best_epoch >= 1
    # Train batch of 2 rows is encoded once and validation reuses row0 from cache.
    assert calls == [(2, False)]


# --- R4: blank-free logs and durable diagnostics ---------------------------


def test_tee_logger_drops_progress_close_blank_lines(tmp_path):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    log_path = tmp_path / "train.log"
    logger = TeeLogger(log_path)
    terminal = Terminal()
    logger.terminal = terminal
    logger.write("\rprogress 50%")
    logger.write("\rprogress 100%")
    logger.write("\n")
    logger.write("[Info] event\n")
    logger.flush()
    logger.close()
    log = log_path.read_text(encoding="utf-8")
    assert "[Info] event" in log
    assert "progress" not in log
    lines = log.splitlines()
    assert lines and all(line.strip() for line in lines)
    assert terminal.getvalue().strip() != ""
    # A normal explicit blank print is not silently stripped outside progress.
    log_path2 = tmp_path / "normal.log"
    logger2 = TeeLogger(log_path2)
    logger2.write("first\n\nsecond\n")
    logger2.close()
    log2_lines = log_path2.read_text(encoding="utf-8").splitlines()
    assert any(line == "" for line in log2_lines)
    _ = np


def _tiny_fit_inputs(tmp_path, *, max_epochs=2):
    rows = make_rows()
    categories = CategoryMap(("Head", "Pronotum"), (7, 9))
    train = DetectionSelection(tuple(rows), categories, {"fold": "train"})
    val = DetectionSelection((rows[0],), categories, {"fold": "val"})
    source = make_source(rows)
    settings = make_settings(source, max_epochs=max_epochs)
    settings["detection_recipe"] = _small_recipe(cdn_num_denoising=4).to_json()
    return train, val, source, settings


def test_pair_is_committed_before_diagnostics_and_recovery_truncates(tmp_path, monkeypatch):
    train, val, source, settings = _tiny_fit_inputs(tmp_path, max_epochs=1)

    class OrderedPersistence(RecordingPersistence):
        def __init__(self):
            super().__init__()
            self.events = []

        def save_live_snapshot(self, state):
            self.events.append(("pair", state["snapshot"]["cursor"]["epoch"]))
            super().save_live_snapshot(state)

    persistence = OrderedPersistence()
    diag_events = []
    fit_detection(
        train, val, source, settings=settings, out_dir=tmp_path / "ordered",
        persistence=persistence, metrics=RecordingMetrics(),
        diagnostics=lambda history: diag_events.append(("diag", [r["epoch"] for r in history])),
    )
    assert persistence.events[0] == ("pair", 1)
    assert diag_events == [("diag", [1])]

    # Real pair + diagnostic faults: pair remains authoritative at each stage.
    fault_stages = ("after_pair", "after_csv")
    settings = copy.deepcopy(settings)
    settings["max_epochs"] = 2
    for stage_index, stage in enumerate(fault_stages):
        out = tmp_path / f"fault-{stage}"
        real_diag = runtime._write_training_diagnostics
        real_csv = runtime._history_csv

        def diagnostics_with_fault(history):
            if stage == "after_pair":
                raise RuntimeError("injected after pair")
            if stage == "after_csv":
                def fail_csv(path, rows):
                    raise RuntimeError("injected csv failure")
                runtime._history_csv = fail_csv
            try:
                return real_diag(out, history)
            finally:
                runtime._history_csv = real_csv

        with pytest.raises((RuntimeError, ValueError)):
            fit_detection(
                train, val, source, settings=settings, out_dir=out,
                persistence=DetectionPersistence(out),
                metrics=RecordingMetrics(),
                diagnostics=diagnostics_with_fault,
            )
        marker = json.loads((out / "training_pair.json").read_text())
        assert marker["status"] == "complete"
        assert (out / "head_latest.pth").is_file() and (out / "head.pth").is_file()
        # Add stale derived content, then explicit resume rebuilds CSV to the
        # committed pair history; the curve remains finalization-owned and is
        # not regenerated by an interrupted fit.
        (out / "logs").mkdir(parents=True, exist_ok=True)
        (out / "logs" / "epoch_metrics.detect.csv").write_text("stale\n", encoding="utf-8")
        (out / "logs" / "training_curves_detect.pdf").write_bytes(b"stale-pdf")
        snapshot = torch.load(out / "head_latest.pth", map_location="cpu", weights_only=False)
        class StopAfterValidation:
            def __init__(self):
                self.calls = []
            def __call__(self, predictions, truth):
                self.calls.append(tuple(predictions))
                raise RuntimeError("stop after epoch2 validation")

        metrics = StopAfterValidation()
        with pytest.raises(RuntimeError, match="stop after epoch2"):
            fit_detection(
                train, val, source, settings=settings, out_dir=out,
                persistence=DetectionPersistence(out), metrics=metrics,
                resume=snapshot,
                diagnostics=lambda hist: runtime._write_training_diagnostics(out, list(hist)),
            )
        # Recovery rebuilt CSV to pair epoch1 before epoch2 ran; metrics ran
        # only for the new epoch, never to recompute epoch1.
        csv_lines = (out / "logs" / "epoch_metrics.detect.csv").read_text().splitlines()
        assert len(csv_lines) == 2 and csv_lines[0].startswith("epoch,optimizer_update")
        assert (out / "logs" / "training_curves_detect.pdf").read_bytes() == b"stale-pdf"
        assert len(metrics.calls) == 1
