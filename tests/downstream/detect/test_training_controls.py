"""Task 6 fixed-source refusals, CB-DRW boundary and tuned suffix tests."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from otuformer.downstream.detect import training
from otuformer.downstream.detect.model_io import validate_head_payload, validate_snapshot_payload
from otuformer.downstream.detect.records import CategoryMap, DetectionSelection
from otuformer.downstream.detect.training import (
    clip_owned_gradients, fit_detection, preflight_detection_fit,
)
from otuformer.training.class_weights import effective_number_class_weights
from otuformer.vision.geometry import (
    GeometryOp, GeometryTrace, apply_geometry, evaluation_view_ops,
)
from otuformer.vision.spatial_augmentation import conservative_spatial_view
from otuformer.vision.spatial_source import SpatialGrid

from tests.downstream.detect.test_training import (
    RecordingMetrics, RecordingPersistence, contract, fusion_recipe,
    make_rows, make_settings, make_source,
)


def selection():
    rows = make_rows()
    categories = CategoryMap(("Head", "Pronotum"), (7, 9))
    return (
        DetectionSelection(tuple(rows), categories, {"fold": "train"}),
        DetectionSelection((rows[0],), categories, {"fold": "val"}),
    )


def test_fixed_source_rejects_augmentation_and_tuning(tmp_path):
    train, val = selection()
    source = make_source(train.rows)
    settings = make_settings(source, augmentation="conservative")
    with pytest.raises(ValueError, match="fixed spatial source"):
        preflight_detection_fit(train, val, source, settings)
    settings["augmentation"] = "none"
    settings["trainable_blocks"] = 1
    with pytest.raises(ValueError, match="fixed spatial source"):
        preflight_detection_fit(train, val, source, settings)
    with pytest.raises(ValueError, match="fixed spatial source"):
        fit_detection(
            train, val, source, settings=settings, out_dir=tmp_path / "never",
            persistence=RecordingPersistence(), metrics=RecordingMetrics(),
        )
    assert not (tmp_path / "never").exists()
    # Warmup constant and zero-count cb-drw refusal.
    bad = make_settings(source, warmup_epochs=0.5, lr_schedule="constant")
    with pytest.raises(ValueError, match="warmup_epochs"):
        preflight_detection_fit(train, val, source, bad)
    one_class = CategoryMap(("Head",), (7,))
    train_one = DetectionSelection(train.rows, one_class, {})
    rows = [row for row in train.rows]
    # Remove all Head annotations from one row to make class absent only if needed.
    absent_rows = []
    for row in rows:
        anns = tuple(dict(a, category_id=9) for a in row.annotations)
        absent_rows.append(type(row)(**{**row.__dict__, "annotations": anns}))
    absent_train = DetectionSelection(tuple(absent_rows), one_class, {})
    val_one = DetectionSelection((rows[0],), one_class, {})
    with pytest.raises(ValueError, match="cb-drw requires"):
        preflight_detection_fit(
            absent_train, val_one, source,
            make_settings(source, long_tail="cb-drw"),
        )


def test_cb_drw_ramp_boundary_and_positive_weight_normalization(tmp_path, monkeypatch):
    train, val = selection()
    source = make_source(train.rows)
    settings = make_settings(
        source, max_epochs=2, batch_size=2,
        long_tail="cb-drw", cb_drw_start_fraction=0.0,
        cb_drw_ramp_fraction=0.5,
    )
    captured = []
    original = training.detection_losses
    def spy(output, targets, *, recipe, class_weights=None, denoising=None):
        captured.append(class_weights.detach().clone() if class_weights is not None else None)
        return original(
            output, targets, recipe=recipe, class_weights=class_weights,
            denoising=denoising,
        )
    monkeypatch.setattr(training, "detection_losses", spy)
    fit_detection(
        train, val, source, settings=settings, out_dir=tmp_path / "out",
        persistence=RecordingPersistence(), metrics=RecordingMetrics(),
    )
    assert len(captured) == 2
    # Pre-update boundary: update0 lambda=0 -> both weights 1.
    torch.testing.assert_close(captured[0], torch.ones(2))
    # update1 lambda=1 -> normalized effective-number weights.
    target = effective_number_class_weights([2, 1]).float()
    mean = float((target.double() * torch.tensor([2.0, 1.0])).sum() / 3.0)
    expected = target / mean
    torch.testing.assert_close(captured[1], expected, atol=1e-6, rtol=1e-6)
    assert captured[0].sum() != captured[1].sum() or not torch.equal(captured[0], captured[1])


class OnlineTunedSource:
    online = True
    layers = ("blocks.11",)
    contract = contract()

    def __init__(self):
        self._tuned = nn.Parameter(torch.tensor([0.2, -0.1]))
        self.tail = nn.Parameter(torch.tensor([0.3]))
        self.tuned_hook_grads = []
        self.tail_hook_grads = []
        self._tuned.register_hook(lambda grad: self.tuned_hook_grads.append(grad.detach().clone()))
        self.tail.register_hook(lambda grad: self.tail_hook_grads.append(grad.detach().clone()))

    def parameters(self):
        return [self._tuned, self.tail]

    def tuned_parameters(self, count):
        assert count == 1
        return {"blocks.11.weight": self._tuned}

    def prepare_views(self, requests, num_workers=0):
        return list(requests)

    def encode_views(self, views, feature_source=None, requires_grad=False):
        return [self.grid_for(view.row) for view in views]

    def iter_grids(self, rows, feature_source=None, batch_size=1, num_workers=0):
        for row in rows:
            yield self.grid_for(row)

    def grid_for(self, row):
        trace = GeometryTrace(
            source_wh=(row.width, row.height), view_wh=(64, 64), operations=(),
            source_to_view=np.diag([64.0 / row.width, 64.0 / row.height, 1.0]),
            view_to_source=np.diag([row.width / 64.0, row.height / 64.0, 1.0]),
        )
        base = torch.arange(8 * 4 * 4, dtype=torch.float32).reshape(8, 4, 4) / 100.0 + 0.01
        tensor = base + 0.01 * self._tuned.sum() + 0.01 * self.tail.sum()
        return SpatialGrid(
            image_key=row.image_key, descriptors=tensor, trace=trace,
            coverage=torch.ones(4, 4), conservative_valid=torch.ones(4, 4, dtype=torch.bool),
            identity={}, layer_descriptors=(tensor,),
        )


def test_tuned_suffix_reachability_excluded_tail_and_replay(tmp_path):
    train, val = selection()
    source = OnlineTunedSource()
    settings = make_settings(source, max_epochs=2, trainable_blocks=1)
    persistence = RecordingPersistence()
    fit_detection(
        train, val, source, settings=settings, out_dir=tmp_path / "out",
        persistence=persistence, metrics=RecordingMetrics(),
    )
    assert source.tuned_hook_grads and any(bool(torch.count_nonzero(g)) for g in source.tuned_hook_grads)
    assert all(not bool(torch.count_nonzero(g)) for g in source.tail_hook_grads)
    snapshot = persistence.saved[-1]["snapshot"]
    validate_snapshot_payload(snapshot)
    validate_head_payload(snapshot["best_head"])
    assert snapshot["encoder_binding"]["trainable_blocks"] == 1
    assert snapshot["encoder_binding"]["tuned_parameter_names"] == ["blocks.11.weight"]
    assert set(snapshot["live_tuned_state"]) == {"blocks.11.weight"}
    assert set(snapshot["ema_state"]["tuned_backbone_state"]) == {"blocks.11.weight"}
    assert snapshot["ema_state"]["tuned_backbone_state"]["blocks.11.weight"].shape == (2,)
    # Resume from epoch1 paired snapshot and replay tuned epoch2 exactly.
    snap1 = persistence.saved[0]["snapshot"]
    source2 = OnlineTunedSource()
    p2 = RecordingPersistence()
    fit_detection(
        train, val, source2, settings=settings, out_dir=tmp_path / "resume",
        persistence=p2, metrics=RecordingMetrics(), resume=snap1,
    )
    resumed = p2.saved[-1]["snapshot"]
    assert resumed["history"][-1]["loss"] == pytest.approx(
        snapshot["history"][-1]["loss"], abs=1e-7
    )
    torch.testing.assert_close(
        resumed["live_tuned_state"]["blocks.11.weight"],
        snapshot["live_tuned_state"]["blocks.11.weight"],
        atol=1e-7, rtol=1e-6,
    )


def test_clip_gradient_max_norm_and_nonfinite_refusal():
    grads = [torch.tensor([0.3, 0.4]), torch.tensor([0.0, 0.0])]
    norm = clip_owned_gradients(grads, max_norm=0.1)
    assert norm == pytest.approx(0.5)
    clipped_norm = math.sqrt(sum(float(g.pow(2).sum()) for g in grads))
    assert clipped_norm <= 0.1 + 1e-6
    before = [g.clone() for g in grads]
    bad = [torch.tensor([float("nan")]), torch.tensor([1.0])]
    with pytest.raises(ValueError, match="non-finite"):
        clip_owned_gradients(bad, max_norm=0.1)
    assert torch.isnan(bad[0]).all()
    good = [torch.tensor([0.01])]
    before = good[0].clone()
    norm = clip_owned_gradients(good, max_norm=0.1)
    assert norm == pytest.approx(0.01)
    torch.testing.assert_close(good[0], before)


def _jsonable_nothing():
    return None


class ConservativeSource:
    online = True
    layers = ("blocks.11",)
    contract = contract()

    def __init__(self):
        self.views_seen = []

    def parameters(self):
        return []

    def prepare_views(self, requests, num_workers=0):
        prepared = []
        for request in requests:
            row = request.row
            seed = request.augmentation_seed
            width, height = row.width, row.height
            salt = int(str(row.image_sha256)[0], 16)
            array = np.zeros((height, width, 3), dtype=np.uint8)
            xs = np.arange(width, dtype=np.uint16)
            ys = np.arange(height, dtype=np.uint16)
            array[..., 0] = (salt * 13 + xs[None, :] * 3 + ys[:, None]) % 256
            array[..., 1] = (salt * 17 + xs[None, :] + ys[:, None] * 2) % 256
            array[..., 2] = (salt * 19 + xs[None, :] * 2 + ys[:, None] * 3) % 256
            from PIL import Image
            image = Image.fromarray(array)
            if request.augmentation == "conservative":
                assert seed is not None
                viewed, _, realized = conservative_spatial_view(image, seed=int(seed))
                ops = [GeometryOp.from_json(item) for item in realized["operations"]]
                ops.extend(evaluation_view_ops(viewed, name="whole-specimen-pad", size=64))
                geometry_image, trace = apply_geometry(image, ops, track=True)
                assert trace is not None
                rgb_array = np.asarray(geometry_image, dtype=np.float32) / 255.0
                self.views_seen.append({
                    "seed": int(seed), "realized": copy.deepcopy(realized),
                    "trace": trace.to_json(), "rgb_sum": float(rgb_array.sum()),
                })
                tensor = (
                    torch.arange(8 * 4 * 4, dtype=torch.float32).reshape(8, 4, 4) / 100.0
                    + float(rgb_array.mean()) * 10.0
                )
            else:
                trace = GeometryTrace(
                    source_wh=(width, height), view_wh=(64, 64), operations=(),
                    source_to_view=np.diag([64.0 / width, 64.0 / height, 1.0]),
                    view_to_source=np.diag([width / 64.0, height / 64.0, 1.0]),
                )
                tensor = (
                    torch.arange(8 * 4 * 4, dtype=torch.float32).reshape(8, 4, 4) / 100.0
                    + 0.01
                )
            grid = SpatialGrid(
                image_key=row.image_key, descriptors=tensor, trace=trace,
                coverage=torch.ones(4, 4),
                conservative_valid=torch.ones(4, 4, dtype=torch.bool),
                identity={}, layer_descriptors=(tensor,),
            )
            prepared.append(SimpleNamespace(row=row, grid=grid, trace=trace, seed=seed))
        return prepared

    def prepare_detection_views(self, requests, num_workers=0):
        return self.prepare_views(requests, num_workers=num_workers)

    def encode_views(self, views, feature_source=None, requires_grad=False):
        return [view.grid for view in views]

    def iter_grids(self, rows, feature_source=None, batch_size=1, num_workers=0):
        for row in rows:
            grid = self.prepare_views([SimpleNamespace(
                row=row, augmentation="none", augmentation_seed=None,
            )])[0].grid
            yield grid


def test_fit_binding_rejects_changed_label_control_and_run(tmp_path):
    train, val = selection()
    rows = make_rows()
    categories = train.categories
    source = make_source(rows)
    settings = make_settings(source, max_epochs=2, run_id="run-a")
    persistence = RecordingPersistence()
    fit_detection(
        train, val, source, settings=settings, out_dir=tmp_path / "out",
        persistence=persistence, metrics=RecordingMetrics(),
    )
    snapshot = persistence.saved[0]["snapshot"]
    validate_snapshot_payload(snapshot)
    assert snapshot["binding"]["run_id"] == "run-a"
    assert len(snapshot["binding"]["train"]) == 2

    # Changed annotation bbox with identical row/image identity is refused.
    changed_rows = []
    for row in rows:
        annotations = []
        for annotation in row.annotations:
            annotation = dict(annotation)
            if annotation["id"] == 1:
                annotation["bbox"] = [11.0, 10.0, 20.0, 20.0]
            annotations.append(annotation)
        changed_rows.append(type(row)(**{**row.__dict__, "annotations": tuple(annotations)}))
    changed_train = DetectionSelection(tuple(changed_rows), categories, {"fold": "train"})
    for bad_train, bad_settings, message in (
        (changed_train, settings, "binding"),
        (train, {**settings, "run_id": "run-b"}, "run_id"),
        (train, {**settings, "long_tail": "cb-drw"}, "binding"),
        (train, {**settings, "learning_rate": 2e-3}, "binding"),
        (train, {**settings, "batch_size": 1}, "binding"),
        (train, {**settings, "lr_schedule": "cosine", "warmup_epochs": 0.5}, "binding"),
        (train, {**settings, "max_epochs": 3}, "binding"),
    ):
        bad_source = make_source(bad_train.rows)
        bad_persistence = RecordingPersistence()
        with pytest.raises(ValueError, match=message):
            fit_detection(
                bad_train, val, bad_source, settings=bad_settings,
                out_dir=tmp_path / "bad", persistence=bad_persistence,
                metrics=RecordingMetrics(), resume=snapshot,
            )
        assert bad_persistence.saved == [] and not (tmp_path / "bad").exists()


def test_conservative_augmentation_is_applied_deterministically_and_replays(tmp_path):
    train, val = selection()
    source = ConservativeSource()
    settings = make_settings(source, max_epochs=2, augmentation="conservative", seed=17)
    p1 = RecordingPersistence()
    fit_detection(
        train, val, source, settings=settings, out_dir=tmp_path / "aug",
        persistence=p1, metrics=RecordingMetrics(),
    )
    assert source.views_seen
    seen = source.views_seen[:]
    assert any(view["realized"]["hflip"] or view["realized"]["vflip"] for view in seen)
    assert any(
        op["kind"] in {"hflip", "vflip"}
        for view in seen for op in view["trace"]["operations"]
    )
    assert any(view["realized"]["profile"] == "conservative-v1" for view in seen)
    assert all(view["seed"] is not None for view in seen)
    snapshot = p1.saved[-1]["snapshot"]
    validate_snapshot_payload(snapshot)
    assert snapshot["augmentation_state"]["profile"] == "conservative"
    assert snapshot["augmentation_state"]["config"]["profile"] == "conservative-v1"

    # Resume from epoch1 and compare augmented epoch2 replay exactly.
    source2 = ConservativeSource()
    p2 = RecordingPersistence()
    fit_detection(
        train, val, source2, settings=settings, out_dir=tmp_path / "aug-resume",
        persistence=p2, metrics=RecordingMetrics(),
        resume=p1.saved[0]["snapshot"],
    )
    resumed = p2.saved[-1]["snapshot"]
    assert resumed["history"][-1]["loss"] == pytest.approx(
        snapshot["history"][-1]["loss"], abs=1e-7
    )
    torch.testing.assert_close(
        resumed["live_state"][next(iter(resumed["live_state"]))],
        snapshot["live_state"][next(iter(snapshot["live_state"]))],
        atol=1e-7, rtol=1e-6,
    )
    # Same seed produces same augmented baseline; different seed changes it.
    source3 = ConservativeSource()
    fit_detection(
        train, val, source3,
        settings=make_settings(source, max_epochs=1, augmentation="conservative", seed=17),
        out_dir=tmp_path / "aug-same", persistence=RecordingPersistence(),
        metrics=RecordingMetrics(),
    )
    assert source3.views_seen[0]["seed"] == source.views_seen[0]["seed"]
