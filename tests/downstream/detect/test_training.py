"""Task 6 fit wiring, deterministic replay and tiny training tests."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from otuformer.downstream.detect import training
from otuformer.downstream.detect.levels import plan_detection_levels
from otuformer.downstream.detect.model_io import (
    validate_head_payload,
    validate_snapshot_payload,
)
from otuformer.downstream.detect.records import (
    CategoryMap, DetectionRow, DetectionSelection,
)
from otuformer.downstream.detect.training import (
    fit_detection, preflight_detection_fit,
)
from otuformer.downstream.detect.model import DetectionRecipe
from otuformer.vision.features import FeatureContract, LayerSpec
from otuformer.vision.geometry import GeometryTrace
from otuformer.vision.spatial_fusion import resolve_spatial_fusion
from otuformer.vision.spatial_source import SpatialGrid


def contract():
    return FeatureContract(
        layers=(LayerSpec(path="blocks.11", block_index=11, grid_hw=(4, 4), channels=8),),
        input_hw=(64, 64), patch_hw=(16, 16), prefix_tokens=1, norm="backbone",
        norm_module={"path": "norm", "qualname": "timm.layers.norm.LayerNorm"},
        l2=False, epsilon=1e-12,
        normalization={"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        model_identity={"architecture": "test-detection"},
    )


def fusion_recipe():
    return resolve_spatial_fusion(("blocks.11",), (8,), kind="single-stage", aggregation=None)


def make_rows():
    rows = []
    for index, (key, annotations) in enumerate((
        ("train1", [(1, 7, [10.0, 10.0, 20.0, 20.0]), (2, 9, [40.0, 25.0, 15.0, 15.0])]),
        ("train2", [(3, 7, [30.0, 15.0, 20.0, 20.0])]),
    )):
        rows.append(DetectionRow(
            image_key=key, image_ref=key + ".jpg", path=None, width=80, height=60,
            image_sha256=str(index + 1) * 64, image_snapshot=None,
            coco_image_id=index + 1,
            annotations=tuple({
                "id": aid, "category_id": cid, "bbox": bbox,
                "area": bbox[2] * bbox[3], "iscrowd": 0, "ignore": 0,
                "segmentation": [],
            } for aid, cid, bbox in annotations),
            identity={},
        ))
    return rows


def make_source(rows):
    class Source:
        online = False
        layers = ("blocks.11",)
        contract = globals()["contract"]()
        def iter_grids(self, rows_arg, feature_source, batch_size, num_workers):
            for row in rows_arg:
                trace = GeometryTrace(
                    source_wh=(row.width, row.height), view_wh=(64, 64), operations=(),
                    source_to_view=np.diag([64.0 / row.width, 64.0 / row.height, 1.0]),
                    view_to_source=np.diag([row.width / 64.0, row.height / 64.0, 1.0]),
                )
                tensor = (torch.arange(8 * 4 * 4, dtype=torch.float32).reshape(1, 8, 4, 4) / 100.0 + 0.01)
                yield SpatialGrid(
                    image_key=row.image_key, descriptors=tensor[0], trace=trace,
                    coverage=torch.ones(4, 4), conservative_valid=torch.ones(4, 4, dtype=torch.bool),
                    identity={}, layer_descriptors=(tensor[0],),
                )
    return Source()


def make_settings(source, **overrides):
    recipe = fusion_recipe()
    plan = plan_detection_levels(recipe, (4, 4), policy="selected")
    settings = {
        "detection_recipe": DetectionRecipe(
            hidden_dim=8, encoder_layers=1, decoder_layers=1, heads=2,
            ffn_dim=16, rpe_hidden_dim=4, num_queries=20,
            one_to_many_queries=60, cdn_num_denoising=4,
        ).to_json(),
        "fusion_recipe": recipe,
        "level_plan": plan,
        "feature_contract": contract().to_json(),
        "learning_rate": 1e-3, "max_epochs": 2, "batch_size": 2, "seed": 11,
        "save_every_epochs": 1, "device": "cpu",
    }
    settings.update(overrides)
    return settings


class RecordingPersistence:
    def __init__(self):
        self.saved = []
        self.published = []
    def save_live_snapshot(self, state):
        self.saved.append(copy.deepcopy(state))
    def publish_selected_head(self, state):
        self.published.append(copy.deepcopy(state))
        return Path("head.pth")
    def load_detection_snapshot(self, path, *, expected):
        raise AssertionError("not used")


class RecordingMetrics:
    def __init__(self, values=None):
        self.calls = []
        self.values = values
    def __call__(self, predictions, truth):
        self.calls.append(tuple(predictions))
        assert tuple(p.image_key for p in predictions) == tuple(r.image_key for r in truth.rows)
        for prediction in predictions:
            assert prediction.image_key in {r.image_key for r in truth.rows}
        if self.values is not None:
            return self.values(len(self.calls))
        return {"ap": 0.5, "ap50": 0.6}


def test_device_rng_state_roundtrips_and_rejects_device_mismatch():
    for device in [torch.device("cpu")] + (
        [torch.device("mps")] if torch.backends.mps.is_available() else []
    ):
        if device.type == "mps":
            torch.mps.manual_seed(123)
        else:
            torch.manual_seed(123)
        state = training._encode_rng_state(device)
        assert state["device"]["kind"] == device.type
        expected = torch.rand(4, device=device)
        torch.rand(4, device=device)
        training._decode_rng_state(state, device)
        torch.testing.assert_close(torch.rand(4, device=device), expected, rtol=0, atol=0)
    cpu_state = training._encode_rng_state(torch.device("cpu"))
    with pytest.raises(ValueError, match="does not match"):
        training._decode_rng_state(cpu_state, torch.device("mps"))


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS is unavailable"
)
def test_mps_tiny_fit_records_device_rng_and_cpu_snapshots(tmp_path):
    rows = make_rows()
    categories = CategoryMap(("Head", "Pronotum"), (7, 9))
    train = DetectionSelection(tuple(rows), categories, {"fold": "train"})
    val = DetectionSelection((rows[0],), categories, {"fold": "val"})
    source = make_source(rows)
    persistence = RecordingPersistence()
    settings = make_settings(source, max_epochs=1, device="mps")
    fit_detection(
        train, val, source, settings=settings, out_dir=tmp_path / "mps-fit",
        persistence=persistence, metrics=RecordingMetrics(),
    )
    snapshot = persistence.saved[-1]["snapshot"]
    validate_snapshot_payload(snapshot)
    assert snapshot["numeric_mode"] == "mps-float32"
    assert snapshot["rng_state"]["device"]["kind"] == "mps"
    assert all(tensor.device.type == "cpu" for tensor in snapshot["live_state"].values())
    optimizer_state = next(iter(snapshot["optimizer_state"]["state"].values()))
    assert optimizer_state["exp_avg"].device.type == "cpu"


def test_training_progress_is_displayed_only_on_terminal(tmp_path, monkeypatch, capsys):
    import sys

    rows = make_rows()
    categories = CategoryMap(("Head", "Pronotum"), (7, 9))
    train = DetectionSelection(tuple(rows), categories, {"fold": "train"})
    val = DetectionSelection((rows[0],), categories, {"fold": "val"})
    source = make_source(rows)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    fit_detection(
        train, val, source,
        settings=make_settings(source, max_epochs=1),
        out_dir=tmp_path / "out", persistence=RecordingPersistence(),
        metrics=RecordingMetrics(),
    )
    captured = capsys.readouterr()
    for label in ("Detect train", "Detect epoch 1", "Detect validation 1"):
        assert label in captured.err
    assert "[Info] Detect train: epoch_complete" in captured.out
    assert "\r" not in captured.out and "\x1b" not in captured.out


def test_final_epoch_patience_retains_actual_stop_reason(tmp_path):
    rows = make_rows()
    categories = CategoryMap(("Head", "Pronotum"), (7, 9))
    train = DetectionSelection(tuple(rows), categories, {"fold": "train"})
    val = DetectionSelection((rows[0],), categories, {"fold": "val"})
    source = make_source(rows)
    result = fit_detection(
        train, val, source,
        settings=make_settings(source, max_epochs=2, early_stopping_patience=1),
        out_dir=tmp_path / "out", persistence=RecordingPersistence(),
        metrics=RecordingMetrics(),
    )
    assert result.stop_reason == "early-stop"


def test_fit_wires_paired_persistence_and_validation_metric(tmp_path):
    rows = make_rows()
    categories = CategoryMap(("Head", "Pronotum"), (7, 9))
    train = DetectionSelection(tuple(rows), categories, {"fold": "train"})
    val = DetectionSelection((rows[0],), categories, {"fold": "val"})
    source = make_source(rows)
    persistence = RecordingPersistence()
    metrics_cb = RecordingMetrics()
    settings = make_settings(source, max_epochs=2)
    result = fit_detection(
        train, val, source, settings=settings, out_dir=tmp_path / "out",
        persistence=persistence, metrics=metrics_cb,
    )
    assert result.best_epoch == 1
    assert len(persistence.saved) == 2
    assert len(persistence.published) == 1
    assert len(metrics_cb.calls) == 2
    for saved in persistence.saved:
        state = saved
        snapshot = state["snapshot"]
        validate_snapshot_payload(snapshot)
        assert state["head"] == snapshot["best_head"]
        validate_head_payload(snapshot["best_head"])
        assert snapshot["validation_settings"] == {
            "min_score": 0.0, "max_detections": 100, "no_nms": True,
            "weight_source": "ema", "official_iou_type": "bbox",
            "official_max_dets": [1, 10, 100],
        }
        assert snapshot["ema_state"]["updates"] == snapshot["cursor"]["optimizer_update"]
        assert snapshot["best_head"]["selection"]["weight_source"] == "ema"
    # EMA differs from live after updates, and best head came from epoch1 EMA.
    final = persistence.saved[-1]["snapshot"]
    assert any(
        not torch.equal(final["live_state"][name], final["ema_state"]["model_state"][name])
        for name in final["live_state"]
    )
    assert final["best_head"]["selection"]["epoch"] == 1


def test_real_tiny_fit_has_finite_changed_loss_and_exact_resume_replay(tmp_path):
    rows = make_rows()
    categories = CategoryMap(("Head", "Pronotum"), (7, 9))
    train = DetectionSelection(tuple(rows), categories, {"fold": "train"})
    val = DetectionSelection((rows[0],), categories, {"fold": "val"})
    for content in (True, False):
        source = make_source(rows)
        base_settings = make_settings(source, max_epochs=2)
        recipe_obj = DetectionRecipe.from_json(base_settings["detection_recipe"])
        recipe_dict = recipe_obj.to_json()
        recipe_dict["learn_query_content"] = content
        base_settings["detection_recipe"] = recipe_dict
        settings = base_settings
        p1 = RecordingPersistence()
        m1 = RecordingMetrics()
        result = fit_detection(
            train, val, source, settings=settings, out_dir=tmp_path / f"full-{content}",
            persistence=p1, metrics=m1,
        )
        history = p1.saved[-1]["snapshot"]["history"]
        assert len(history) == 2
        assert all(torch.isfinite(torch.tensor(item["loss"])) for item in history)
        assert history[0]["loss"] != history[1]["loss"]
        # Interrupt after epoch1: resume from paired snapshot and replay epoch2.
        snapshot1 = p1.saved[0]["snapshot"]
        p2 = RecordingPersistence()
        m2 = RecordingMetrics()
        fit_detection(
            train, val, source, settings=settings, out_dir=tmp_path / f"resume-{content}",
            persistence=p2, metrics=m2, resume=snapshot1,
        )
        resumed = p2.saved[-1]["snapshot"]
        assert resumed["cursor"]["epoch"] == 2
        assert resumed["history"][-1]["epoch"] == 2
        assert resumed["history"][-1]["loss"] == pytest.approx(history[-1]["loss"], abs=1e-7)
        for name in resumed["live_state"]:
            torch.testing.assert_close(
                resumed["live_state"][name], p1.saved[-1]["snapshot"]["live_state"][name],
                atol=1e-7, rtol=1e-6,
            )
        for name in resumed["ema_state"]["model_state"]:
            torch.testing.assert_close(
                resumed["ema_state"]["model_state"][name],
                p1.saved[-1]["snapshot"]["ema_state"]["model_state"][name],
                atol=1e-7, rtol=1e-6,
            )


def test_clip_nonfinite_refuses_update(tmp_path, monkeypatch):
    rows = make_rows()
    categories = CategoryMap(("Head", "Pronotum"), (7, 9))
    train = DetectionSelection(tuple(rows), categories, {"fold": "train"})
    val = DetectionSelection((rows[0],), categories, {"fold": "val"})
    source = make_source(rows)
    persistence = RecordingPersistence()
    def nan_loss(*args, **kwargs):
        return {"loss": torch.tensor(float("nan"))}
    monkeypatch.setattr(training, "detection_losses", nan_loss)
    with pytest.raises(ValueError, match="non-finite detection loss"):
        fit_detection(
            train, val, source, settings=make_settings(source, max_epochs=1),
            out_dir=tmp_path / "out", persistence=persistence,
            metrics=RecordingMetrics(),
        )
    assert persistence.saved == [] and persistence.published == []
    assert not (tmp_path / "out" / "history.json").exists()
    assert not list((tmp_path / "out").glob("head_epoch_*.pth"))
