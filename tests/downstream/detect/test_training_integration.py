"""Task 6 connected gates: real tiny encoder, detection-order augmentation,
paired-writer interruption/recovery, exact replay and tuned-prefix gradients."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from otuformer.data.provenance import read_verified_bytes
from otuformer.downstream.detect import snapshots, training
from otuformer.downstream.detect.features import prepare_detection_features
from otuformer.downstream.detect.levels import plan_detection_levels
from otuformer.downstream.detect.model import DetectionRecipe
from otuformer.downstream.detect.records import (
    CategoryMap, DetectionRow, DetectionSelection,
)
from otuformer.downstream.detect.snapshots import DetectionPersistence
from otuformer.downstream.detect.targets import build_detection_target
from otuformer.downstream.detect.training import fit_detection, preflight_detection_fit
from otuformer.vision.geometry import (
    GeometryTrace, apply_geometry, evaluation_view_ops, map_points,
    normalize_tensor,
)
from otuformer.vision.spatial_augmentation import conservative_spatial_view
from otuformer.vision.spatial_fusion import resolve_spatial_fusion
from otuformer.vision.spatial_source import (
    SpatialViewRequest, prepare_spatial_source,
)

from tests.downstream.detect.test_training import RecordingPersistence, RecordingMetrics
from tests.downstream.segment.support.segment_features import (
    _checkpoint, _row, _state,
)


def _setup(tmp_path: Path, *, layer: str = "blocks.0", size: int = 64, device: str = "cpu"):
    checkpoint = _checkpoint(
        tmp_path / "ssl.pth", {"teacher": _state(3, size=size)}, size=size
    )
    source = prepare_spatial_source(
        checkpoint=checkpoint, extract_size=size, device=device,
        purpose="detect", layer=layer,
    )
    rows = []
    specs = (
        ("a.png", 7, [10.0, 10.0, 20.0, 20.0], None),
        ("b.png", 7, [5.0, 5.0, 15.0, 15.0], [40.0, 30.0, 10.0, 10.0]),
    )
    for index, (name, category_id, bbox, ignore_bbox) in enumerate(specs):
        segment_row = _row(tmp_path, name=name)
        annotations = [{
            "id": index * 2 + 1, "category_id": category_id,
            "bbox": bbox, "area": bbox[2] * bbox[3],
            "iscrowd": 0, "ignore": 0, "segmentation": [],
        }]
        if ignore_bbox is not None:
            annotations.append({
                "id": index * 2 + 2, "category_id": 7,
                "bbox": ignore_bbox, "area": ignore_bbox[2] * ignore_bbox[3],
                "iscrowd": 0, "ignore": 1, "segmentation": [],
            })
        rows.append(DetectionRow(
            image_key=name, image_ref=name, path=None,
            width=segment_row.width, height=segment_row.height,
            image_sha256=segment_row.image_sha256,
            image_snapshot=segment_row.image_snapshot,
            coco_image_id=index + 1,
            annotations=tuple(annotations), identity={},
        ))
    categories = CategoryMap(("Head",), (7,))
    train = DetectionSelection(tuple(rows), categories, {"fold": "train"})
    val = DetectionSelection((rows[0],), categories, {"fold": "val"})
    fusion = resolve_spatial_fusion(
        source.layers, tuple(layer_spec.channels for layer_spec in source.contract.layers),
        kind="single-stage", aggregation=None,
    )
    grid = (
        source.contract.input_hw[0] // source.contract.patch_hw[0],
        source.contract.input_hw[1] // source.contract.patch_hw[1],
    )
    plan = plan_detection_levels(fusion, grid, policy="selected")
    return checkpoint, source, rows, train, val, fusion, plan


def _settings(source, fusion, plan, *, content: bool = True, max_epochs: int = 2,
              trainable_blocks: int = 0, augmentation: str = "conservative",
              run_id: str = "real-replay", device: str = "cpu") -> dict:
    recipe = DetectionRecipe(
        hidden_dim=8, encoder_layers=1, decoder_layers=1, heads=2,
        ffn_dim=16, rpe_hidden_dim=4, num_queries=20,
        one_to_many_queries=60, cdn_num_denoising=4,
    ).to_json()
    recipe["learn_query_content"] = bool(content)
    return {
        "detection_recipe": recipe, "fusion_recipe": fusion, "level_plan": plan,
        "feature_contract": source.contract.to_json(),
        "learning_rate": 1e-3, "max_epochs": max_epochs, "batch_size": 2,
        "seed": 11, "save_every_epochs": 1, "device": device, "run_id": run_id,
        "trainable_blocks": trainable_blocks, "augmentation": augmentation,
    }


def _assert_exact_equal(left, right, path="root"):
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor), path
        assert left.dtype == right.dtype and left.shape == right.shape, path
        assert torch.equal(left, right), f"tensor differs at {path}"
        return
    if isinstance(left, dict):
        assert isinstance(right, dict) and set(left) == set(right), path
        for key in left:
            _assert_exact_equal(left[key], right[key], f"{path}.{key}")
        return
    if isinstance(left, (list, tuple)):
        assert isinstance(right, (list, tuple)) and len(left) == len(right), path
        for index, (a, b) in enumerate(zip(left, right)):
            _assert_exact_equal(a, b, f"{path}[{index}]")
        return
    if isinstance(left, float):
        assert right == left, f"float differs at {path}: {left} != {right}"
        return
    assert left == right, f"value differs at {path}: {left!r} != {right!r}"


def _comparable_snapshot(snapshot: dict) -> dict:
    cleaned = {key: value for key, value in snapshot.items() if key != "identity"}
    history = []
    for record in cleaned["history"]:
        history.append({k: v for k, v in record.items() if k != "elapsed_seconds"})
    # history also appears inside best_head? no; replace
    cleaned["history"] = history
    return cleaned


def test_real_source_detection_order_conservative_rgb_and_geometry(tmp_path):
    _checkpoint_path, source, rows, _train, _val, _fusion, _plan = _setup(tmp_path)
    row = rows[1]
    seed = 3
    with source:
        legacy_request = SpatialViewRequest(
            row, augmentation="conservative", augmentation_seed=seed
        )
        legacy = list(source.prepare_views([legacy_request], num_workers=0))[0]
        request = SpatialViewRequest(
            row, augmentation="conservative", augmentation_seed=seed
        )
        view = list(source.prepare_detection_views([request], num_workers=0))[0]
        assert legacy.trace.to_json() != view.trace.to_json()
        image_bytes = read_verified_bytes(row.image_snapshot)
        import io
        with Image.open(io.BytesIO(image_bytes)) as opened:
            original = opened.convert("RGB")
        viewed, primitive_trace, _realized = conservative_spatial_view(
            original, seed=seed
        )
        pad_ops = evaluation_view_ops(
            viewed, name="whole-specimen-pad", size=source.network_size
        )
        expected_padded, pad_trace = apply_geometry(viewed, pad_ops, track=True)
        expected_trace = GeometryTrace(
            source_wh=(row.width, row.height),
            view_wh=(source.network_size, source.network_size),
            operations=tuple(primitive_trace.operations) + tuple(pad_trace.operations),
            source_to_view=pad_trace.source_to_view @ primitive_trace.source_to_view,
            view_to_source=primitive_trace.view_to_source @ pad_trace.view_to_source,
        )
        assert view.trace.to_json() == expected_trace.to_json()
        assert torch.equal(view.rgb, normalize_tensor(expected_padded))
        assert tuple(view.trace.operations[: len(primitive_trace.operations)]) == tuple(
            primitive_trace.operations
        )
        # Positive bbox and ignore/crowd corners follow the same primitive trace.
        import numpy as np
        corners = []
        for annotation in row.annotations:
            x, y, w, h = annotation["bbox"]
            corners.append([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
        for box in corners:
            np.testing.assert_allclose(
                map_points(view.trace, np.asarray(box, dtype=float)),
                map_points(expected_trace, np.asarray(box, dtype=float)),
                atol=1e-9,
            )
        levels = prepare_detection_features(
            source, (row,), recipe=_fusion, plan=_plan, requires_grad=False,
        )
        target = build_detection_target(row, _train.categories, view.trace)
        assert target.labels.tolist() == [0]
        assert target.annotation_ids == (3,)
        assert target.ignore_boxes.shape[0] >= 1


def test_real_tuned_suffix_reachable_backward_and_excessive_rejected(tmp_path):
    checkpoint, source, rows, train, val, fusion, plan = _setup(tmp_path)
    settings = _settings(source, fusion, plan, max_epochs=1, trainable_blocks=1)
    with source:
        selected = training._tuned_parameters(
            source, 1, fusion_recipe=fusion, plan=plan
        )
        assert selected and all(name.startswith("blocks.0.") for name in selected)
        assert not any(name.startswith("blocks.11.") for name in selected)
        training._freeze_encoder(source, selected)
        levels = prepare_detection_features(
            source, (rows[0],), recipe=fusion, plan=plan, requires_grad=True,
        )
        assert levels[0][0].tensor.requires_grad is True
        loss = sum(level.tensor.sum() for level in levels[0])
        loss.backward()
        for name, parameter in selected.items():
            assert parameter.requires_grad is True, name
            assert parameter.grad is not None, name
            assert bool(torch.count_nonzero(parameter.grad)), name
        frozen = [
            parameter
            for name, parameter in source._prepared.encoder.named_parameters()
            if "blocks.0." not in name
        ]
        assert all(parameter.requires_grad is False for parameter in frozen)
        assert all(parameter.grad is None for parameter in frozen)
        bad = _settings(source, fusion, plan, max_epochs=1, trainable_blocks=2)
        with pytest.raises(ValueError, match="reachable consumed suffix"):
            preflight_detection_fit(train, val, source, bad)
    # Truncated fusion prefix selects the last consumed block, not absolute tail.
    multi = resolve_spatial_fusion(
        ("blocks.0", "blocks.2"), (192, 192), kind="multi-scale",
        aggregation="per-layer", width=8,
    )
    from otuformer.downstream.detect.training import _reachable_tuned_blocks
    truncated_plan = plan_detection_levels(multi, (4, 4), policy="selected", indices=(0,))
    selected_indices, last = _reachable_tuned_blocks(multi, truncated_plan, 1)
    assert last == 2 and selected_indices == [2]
    with pytest.raises(ValueError, match="reachable consumed suffix"):
        _reachable_tuned_blocks(multi, truncated_plan, 4)


def _run_replay_case(tmp_path: Path, *, content: bool, trainable_blocks: int,
                     augmentation: str):
    checkpoint_a, source_full, rows, train, val, fusion, plan = _setup(
        tmp_path / "full"
    )
    settings = _settings(
        source_full, fusion, plan, content=content, max_epochs=2,
        trainable_blocks=trainable_blocks, augmentation=augmentation,
        run_id=f"replay-{content}-{trainable_blocks}",
    )
    full_dir = tmp_path / "full-out"
    with source_full:
        full_hooks = []
        if trainable_blocks:
            for block in ("blocks.0", "blocks.11"):
                module = source_full._prepared.encoder.backbone.get_submodule(block)
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
                    parameter.register_hook(
                        lambda grad, tag=block: full_hooks.append((tag, grad.detach().clone()))
                    )
        fit_detection(
            train, val, source_full, settings=settings, out_dir=full_dir,
            persistence=DetectionPersistence(full_dir), metrics=RecordingMetrics(),
        )
    full_snapshot = DetectionPersistence(full_dir).load_detection_snapshot(
        full_dir / "head_latest.pth", expected={}
    )
    if trainable_blocks:
        assert any(tag == "blocks.0" and bool(torch.count_nonzero(grad)) for tag, grad in full_hooks)
        assert not any(tag == "blocks.11" for tag, _ in full_hooks)
        assert all(
            name.startswith("blocks.0.")
            for name in full_snapshot["live_tuned_state"]
        )
    # Interrupt the first paired publication after its writing marker/stage,
    # recover only the owned stage, load the recovered snapshot, and replay
    # epoch 2 through a fresh real encoder and real paired writer.
    _ckpt_b, source_interrupt, _rows_b, _train_b, val_b, fusion_b, plan_b = _setup(
        tmp_path / "interrupt"
    )
    interrupt_dir = tmp_path / "interrupt-out"
    original_publish = snapshots._publish_finals
    calls = {"count": 0}

    def fail_first(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("simulated interrupted pair publication")
        return original_publish(*args, **kwargs)

    snapshots._publish_finals = fail_first
    try:
        with source_interrupt:
            with pytest.raises(RuntimeError, match="interrupted pair publication"):
                fit_detection(
                    train, val_b, source_interrupt, settings=settings,
                    out_dir=interrupt_dir,
                    persistence=DetectionPersistence(interrupt_dir),
                    metrics=RecordingMetrics(),
                )
    finally:
        snapshots._publish_finals = original_publish
    assert (interrupt_dir / "training_pair.json").is_file()
    recovered_marker = DetectionPersistence(interrupt_dir).recover()
    assert recovered_marker is not None and recovered_marker["status"] == "complete"
    recovered_snapshot = DetectionPersistence(interrupt_dir).load_detection_snapshot(
        interrupt_dir / "head_latest.pth", expected={}
    )
    assert recovered_snapshot["cursor"]["epoch"] == 1
    _ckpt_c, source_resume, _rows_c, _train_c, _val_c, _fusion_c, _plan_c = _setup(
        tmp_path / "resume"
    )
    resume_dir = tmp_path / "resume-out"
    with source_resume:
        fit_detection(
            train, val_b, source_resume, settings=settings, out_dir=resume_dir,
            persistence=DetectionPersistence(resume_dir),
            metrics=RecordingMetrics(), resume=recovered_snapshot,
        )
    resumed_snapshot = DetectionPersistence(resume_dir).load_detection_snapshot(
        resume_dir / "head_latest.pth", expected={}
    )
    assert len(resumed_snapshot["history"]) == 2
    _assert_exact_equal(
        _comparable_snapshot(resumed_snapshot),
        _comparable_snapshot(full_snapshot),
    )


def test_real_tiny_encoder_paired_interrupted_replay_both_content_modes(tmp_path):
    _run_replay_case(
        tmp_path / "content-true", content=True, trainable_blocks=0,
        augmentation="conservative",
    )
    _run_replay_case(
        tmp_path / "content-false", content=False, trainable_blocks=0,
        augmentation="none",
    )


def test_real_tiny_encoder_paired_interrupted_replay_tuned_suffix(tmp_path):
    _run_replay_case(
        tmp_path / "tuned", content=True, trainable_blocks=1,
        augmentation="conservative",
    )


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS is unavailable"
)
def test_mps_online_source_fit_publishes_valid_head_and_snapshot(tmp_path):
    from otuformer.downstream.detect.model_io import validate_head_payload

    checkpoint, source, rows, train, val, fusion, plan = _setup(
        tmp_path, device="mps"
    )
    settings = _settings(
        source, fusion, plan, max_epochs=1, augmentation="none", device="mps"
    )
    contract = source.contract.to_json()
    out_dir = tmp_path / "fit"
    with source:
        result = fit_detection(
            train, val, source, settings=settings, out_dir=out_dir,
            persistence=DetectionPersistence(out_dir),
            metrics=RecordingMetrics(),
        )
    head = torch.load(result.head_path, map_location="cpu", weights_only=False)
    validate_head_payload(head)
    latest = torch.load(result.latest_path, map_location="cpu", weights_only=False)
    assert latest["numeric_mode"] == "mps-float32"
    assert latest["rng_state"]["device"]["kind"] == "mps"
    assert latest["feature_contract"] == contract


def test_conservative_seed_is_batch_independent_and_stable(tmp_path):
    _checkpoint_path, source, rows, _train, _val, fusion, plan = _setup(
        tmp_path / "batch"
    )
    with source:
        together = prepare_detection_features(
            source, rows, recipe=fusion, plan=plan, requires_grad=False,
            augmentation="conservative", augmentation_seed=11,
        )
        split = []
        for row in rows:
            split.extend(prepare_detection_features(
                source, (row,), recipe=fusion, plan=plan, requires_grad=False,
                augmentation="conservative", augmentation_seed=11,
            ))
        for batched, single in zip(together, split):
            assert batched[0].trace.to_json() == single[0].trace.to_json()
            assert torch.equal(batched[0].tensor, single[0].tensor)
            assert torch.equal(batched[0].coverage, single[0].coverage)
            assert torch.equal(
                batched[0].conservative_valid, single[0].conservative_valid
            )


@pytest.mark.parametrize("decoder_layers", [1, 2])
def test_history_aggregates_captured_criterion_components(
    tmp_path, monkeypatch, decoder_layers
):
    from tests.downstream.detect.test_training import (
        make_rows, make_settings, make_source,
    )
    from otuformer.downstream.detect import training as train_module

    rows = make_rows()
    categories = CategoryMap(("Head", "Pronotum"), (7, 9))
    train = DetectionSelection(tuple(rows), categories, {"fold": "train"})
    val = DetectionSelection((rows[0],), categories, {"fold": "val"})
    source = make_source(rows)
    base = make_settings(source, max_epochs=1, batch_size=2)
    recipe = DetectionRecipe.from_json(base["detection_recipe"])
    recipe_dict = recipe.to_json()
    recipe_dict["decoder_layers"] = decoder_layers
    base["detection_recipe"] = recipe_dict
    captured = []
    original = train_module.detection_losses

    def spy(output, targets, **kwargs):
        result = original(output, targets, **kwargs)
        captured.append({key: float(value.detach()) for key, value in result.items()})
        return result

    monkeypatch.setattr(train_module, "detection_losses", spy)
    persistence = RecordingPersistence()
    fit_detection(
        train, val, source, settings=base, out_dir=tmp_path / "out",
        persistence=persistence, metrics=RecordingMetrics(),
    )
    history = persistence.saved[-1]["snapshot"]["history"][-1]
    count = len(captured)
    assert count >= 1
    names = set.intersection(*(set(item) for item in captured))
    averages = {
        key: sum(item[key] for item in captured) / count for key in names
    }
    expected_vfl = sum(v for k, v in averages.items() if k.endswith("_vfl"))
    expected_l1 = sum(v for k, v in averages.items() if k.endswith("_bbox"))
    expected_giou = sum(v for k, v in averages.items() if k.endswith("_giou"))
    expected_proposal = sum(v for k, v in averages.items() if k.startswith("proposal_"))
    expected_many = sum(v for k, v in averages.items() if k.startswith("one_to_many_"))
    expected_one = sum(v for k, v in averages.items() if k.startswith("one_to_one_"))
    expected_denoising = sum(v for k, v in averages.items() if k.startswith("denoising_"))
    one_layers = {}
    for key, value in averages.items():
        parts = key.split("_")
        if key.startswith("one_to_one_") and len(parts) == 5 and parts[4] in {"vfl", "bbox", "giou"}:
            layer = int(parts[3])
            one_layers[layer] = one_layers.get(layer, 0.0) + value
    final_layer = max(one_layers)
    expected_aux = sum(v for layer, v in one_layers.items() if layer != final_layer)
    assert history["loss"] == pytest.approx(averages["loss"], abs=1e-12)
    assert history["vfl"] == pytest.approx(expected_vfl, abs=1e-12)
    assert history["l1"] == pytest.approx(expected_l1, abs=1e-12)
    assert history["giou"] == pytest.approx(expected_giou, abs=1e-12)
    assert history["proposal_loss"] == pytest.approx(expected_proposal, abs=1e-12)
    assert history["one_to_one_loss"] == pytest.approx(expected_one, abs=1e-12)
    assert history["one_to_many_loss"] == pytest.approx(expected_many, abs=1e-12)
    assert history["denoising_loss"] == pytest.approx(expected_denoising, abs=1e-12)
    assert history["auxiliary_loss"] == pytest.approx(expected_aux, abs=1e-12)
    if decoder_layers == 1:
        assert history["auxiliary_loss"] == 0.0
    else:
        assert history["auxiliary_loss"] > 0.0
        assert history["auxiliary_loss"] < history["one_to_one_loss"]
