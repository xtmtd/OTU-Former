"""Fusion optimization, paired best state and current-format recovery."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch

import otuformer.downstream.segment.head as training
from otuformer.downstream.segment.features import prepare_source
from otuformer.downstream.segment.inputs import load_supervision
from otuformer.downstream.segment.model import build_segment_model
from otuformer.downstream.segment.model_io import validate_segment_feature
from otuformer.downstream.segment.snapshots import publish_training_pair
from otuformer.vision.model import OTUFormerEncoder
from otuformer.vision.spatial_fusion import (
    resolve_spatial_fusion,
    validate_fusion_fitted_state,
)
from tests.downstream.segment.support.segment_head import _training_fixture

MODEL = "vit_tiny_patch16_224"


def _checkpoint(tmp_path: Path, seed: int = 1):
    torch.manual_seed(seed)
    model = OTUFormerEncoder(
        model_name=MODEL,
        out_dim=8,
        return_patch_tokens=True,
        img_size=32,
        pretrained=False,
    )
    path = tmp_path / "ssl.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {"model_name": MODEL, "out_dim": 8, "image_size": 32},
        },
        path,
    )
    return path


def _inputs(tmp_path: Path):
    root, coco, training_csv, validation_csv = _training_fixture(tmp_path)
    train = load_supervision(training_csv, coco_instances=coco, image_root=root)
    val = load_supervision(validation_csv, coco_instances=coco, image_root=root)
    return train, val


def _fit_settings(**changes):
    settings = {
        "learning_rate": 0.01,
        "weight_decay": 0.0,
        "max_epochs": 1,
        "seed": 7,
        "batch_size": 2,
        "save_every_epochs": 1,
        "augmentation": "none",
        "long_tail": "none",
        "lr_schedule": "constant",
        "arch": "linear",
        "upsample": 1,
        "trainable_blocks": 0,
    }
    settings.update(changes)
    return settings


def _recipe(source, kind, aggregation=None, width=64):
    return resolve_spatial_fusion(
        tuple(source.layers),
        tuple(source.source_widths),
        kind=kind,
        aggregation=aggregation,
        width=width,
    )


def test_frozen_backbone_trains_fusion(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    train, val = _inputs(tmp_path)
    layer_selector = "blocks.8,blocks.11"
    for kind, aggregation in (
        ("single-stage", "weighted-sum"),
        ("same-grid", "per-layer"),
        ("multi-scale", "per-layer"),
    ):
        out = tmp_path / f"fit-{kind}"
        with prepare_source(
            checkpoint=checkpoint,
            branch="teacher",
            extract_size=32,
            feature_norm="backbone",
            layer=layer_selector,
            purpose="semantic",
            device="cpu",
        ) as source:
            assert not any(
                parameter.requires_grad
                for parameter in source._prepared.encoder.parameters()
            )
            recipe = _recipe(source, kind, aggregation)
            torch.manual_seed(7)
            initial_model = build_segment_model(
                recipe,
                3,
                arch="linear",
                upsample=1,
                device=torch.device("cpu"),
            )
            initial_fusion = initial_model.fusion.fitted_state()
            result = training.fit_head(
                source,
                train,
                val,
                out_dir=out,
                settings=_fit_settings(seed=7),
                fusion_recipe=recipe,
            )
            assert result["status"] == "completed"
            assert not any(
                parameter.requires_grad
                for parameter in source._prepared.encoder.parameters()
            )
        payload = torch.load(out / "head.pth", map_location="cpu", weights_only=True)
        assert payload["format"] == "segment-head"
        assert payload["feature"]["layers"] == ["blocks.8", "blocks.11"]
        fusion_payload = payload["fusion"]
        assert fusion_payload["recipe"]["kind"] == kind
        assert list(fusion_payload["state"]) == sorted(fusion_payload["state"])
        validate_fusion_fitted_state(recipe, fusion_payload["state"])
        # Fusion parameters trained even with the encoder frozen.
        assert any(
            not torch.equal(initial_fusion[key], fusion_payload["state"][key])
            for key in initial_fusion
        )
        latest = torch.load(out / "head_latest.pth", weights_only=True)
        assert latest["identity"]["fusion"]["kind"] == kind
        assert latest["optimizer_param_names"][0][-len(fusion_payload["state"]):] == [
            f"fusion.{name}" for name in sorted(fusion_payload["state"])
        ] if fusion_payload["state"] else True
        assert len(latest["optimizer"]["param_groups"]) == 1
        assert list(latest["fusion"]["state"]) == sorted(latest["fusion"]["state"])
        assert payload["head"].keys() == {"weight", "bias"}
        # Wrapper load keeps the fitted fusion and head together.
        loaded, schema, metadata = training.load_head(
            out / "head.pth", expected_feature=payload["feature"]
        )
        assert metadata["format"] == "segment-head"
        assert loaded.in_channels == loaded.fusion.output_channels
        assert loaded.out_channels == 3


def test_tuned_suffix_receives_all_gradients(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    train, val = _inputs(tmp_path)
    out = tmp_path / "fit"
    with prepare_source(
        checkpoint=checkpoint,
        branch="teacher",
        extract_size=32,
        feature_norm="backbone",
        layer="blocks.10,blocks.11",
        purpose="semantic",
        device="cpu",
    ) as source:
        initial = {
            name: {
                key: value.detach().clone()
                for key, value in source._prepared.encoder.backbone.blocks[index].state_dict().items()
            }
            for index, name in ((10, "blocks.10"), (11, "blocks.11"))
        }
        recipe = _recipe(source, "single-stage", "concat")
        result = training.fit_head(
            source,
            train,
            val,
            out_dir=out,
            settings=_fit_settings(
                arch="decoder",
                upsample=2,
                trainable_blocks=2,
                max_epochs=1,
                batch_size=2,
            ),
            fusion_recipe=recipe,
        )
        assert result["status"] == "completed"
        latest = torch.load(out / "head_latest.pth", weights_only=True)
        assert set(latest["tuned"]) == {"blocks.10", "blocks.11"}
        assert latest["optimizer_param_names"][1]
        assert all(
            name.startswith("backbone.blocks.10.")
            or name.startswith("backbone.blocks.11.")
            for name in latest["optimizer_param_names"][1]
        )
        # Every tuned suffix parameter received an optimizer state entry and
        # updated the real blocks, while earlier blocks stayed frozen.
        assert len(latest["optimizer"]["param_groups"]) == 2
        assert len(latest["optimizer"]["param_groups"][1]["params"]) == len(
            latest["optimizer_param_names"][1]
        )
        for name in ("blocks.10", "blocks.11"):
            assert any(
                not torch.equal(initial[name][key], value)
                for key, value in latest["tuned"][name].items()
            )

    # Unreachable suffix and linear-backbone combinations fail before output.
    for layer_selector, settings in (
        (
            "blocks.2,blocks.5",
            _fit_settings(arch="decoder", upsample=2, trainable_blocks=1),
        ),
        (
            "blocks.10,blocks.11",
            _fit_settings(arch="linear", upsample=1, trainable_blocks=1),
        ),
    ):
        refused = tmp_path / f"refused-{abs(hash((layer_selector, settings['arch'])))}"
        with prepare_source(
            checkpoint=checkpoint,
            branch="teacher",
            extract_size=32,
            feature_norm="backbone",
            layer=layer_selector,
            purpose="semantic",
            device="cpu",
        ) as source:
            recipe = _recipe(
                source,
                "single-stage",
                "concat" if len(source.layers) > 1 else None,
            )
            with pytest.raises(ValueError):
                training.fit_head(
                    source,
                    train,
                    val,
                    out_dir=refused,
                    settings=settings,
                    fusion_recipe=recipe,
                )
        assert not refused.exists()


def test_best_head_fusion_backbone_same_boundary(tmp_path, monkeypatch):
    checkpoint = _checkpoint(tmp_path)
    train, val = _inputs(tmp_path)
    out = tmp_path / "fit"
    original_validate = training._validate
    calls = {"count": 0}

    def validate(source, model, *args, **kwargs):
        metrics = dict(original_validate(source, model, *args, **kwargs))
        calls["count"] += 1
        metrics["foreground_miou"] = 1.0 / calls["count"]
        return metrics

    monkeypatch.setattr(training, "_validate", validate)
    with prepare_source(
        checkpoint=checkpoint,
        branch="teacher",
        extract_size=32,
        feature_norm="backbone",
        layer="blocks.10,blocks.11",
        purpose="semantic",
        device="cpu",
    ) as source:
        recipe = _recipe(source, "same-grid", "per-layer")
        training.fit_head(
            source,
            train,
            val,
            out_dir=out,
            settings=_fit_settings(
                arch="decoder",
                upsample=2,
                trainable_blocks=1,
                max_epochs=2,
                save_every_epochs=1,
            ),
            fusion_recipe=recipe,
        )
    payload = torch.load(out / "head.pth", weights_only=True)
    latest = torch.load(out / "head_latest.pth", weights_only=True)
    first = torch.load(out / "head_epoch_0001.pth", weights_only=True)
    second = torch.load(out / "head_epoch_0002.pth", weights_only=True)
    assert payload["selected_epoch"] == 1
    assert latest["best"]["epoch"] == 1
    for key, value in payload["head"].items():
        assert torch.equal(value, first["head"][key])
        assert torch.equal(value, latest["best"]["head"][key])
    for key, value in payload["fusion"]["state"].items():
        assert torch.equal(value, first["fusion"]["state"][key])
        assert torch.equal(value, latest["best"]["fusion"]["state"][key])
        assert not torch.equal(value, second["fusion"]["state"][key])
    for source_tuned in (latest["best"]["tuned"], first["tuned"]):
        assert set(payload["tuned"]) == set(source_tuned)
        for block, state in payload["tuned"].items():
            assert set(state) == set(source_tuned[block])
            for key, value in state.items():
                assert torch.equal(value, source_tuned[block][key])
    assert payload["fusion"]["input_grid_hw"] == latest["fusion"]["input_grid_hw"]
    assert payload["fusion"]["stage_grid_hw"] == latest["best"]["fusion"]["stage_grid_hw"]


def test_fusion_resume_exact_cpu(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    train, val = _inputs(tmp_path)
    settings = _fit_settings(
        learning_rate=0.02,
        weight_decay=0.01,
        max_epochs=2,
        seed=11,
        batch_size=1,
        save_every_epochs=1,
        lr_schedule="warmup-cosine",
        warmup_epochs=1.0,
        arch="decoder",
        upsample=2,
    )

    def run(out: Path, *, max_epochs: int, resume=None):
        with prepare_source(
            checkpoint=checkpoint,
            branch="teacher",
            extract_size=32,
            feature_norm="backbone",
            layer="blocks.8,blocks.11",
            purpose="semantic",
            device="cpu",
        ) as source:
            recipe = _recipe(source, "same-grid", "per-layer")
            return training.fit_head(
                source,
                train,
                val,
                out_dir=out,
                settings={**settings, "max_epochs": max_epochs},
                resume=resume,
                fusion_recipe=recipe,
            )

    straight = run(tmp_path / "straight", max_epochs=2)
    partial = run(tmp_path / "partial", max_epochs=1)
    resumed = run(
        tmp_path / "partial",
        max_epochs=2,
        resume=Path(partial["latest"]),
    )
    assert resumed["best_epoch"] == straight["best_epoch"]
    assert [row["lr"] for row in resumed["history"]] == [
        row["lr"] for row in straight["history"]
    ]
    straight_meta = torch.load(straight["head"], weights_only=True)
    resumed_meta = torch.load(resumed["head"], weights_only=True)
    for key, value in straight_meta["head"].items():
        torch.testing.assert_close(
            value, resumed_meta["head"][key], rtol=0, atol=0
        )
    for key, value in straight_meta["fusion"]["state"].items():
        torch.testing.assert_close(
            value, resumed_meta["fusion"]["state"][key], rtol=0, atol=0
        )
    assert straight_meta["fusion"]["recipe"] == resumed_meta["fusion"]["recipe"]
    assert straight_meta["fusion"]["input_grid_hw"] == resumed_meta["fusion"]["input_grid_hw"]
    assert straight_meta["fusion"]["stage_grid_hw"] == resumed_meta["fusion"]["stage_grid_hw"]


def _valid_run(tmp_path: Path):
    checkpoint = _checkpoint(tmp_path)
    train, val = _inputs(tmp_path)
    out = tmp_path / "fit"
    with prepare_source(
        checkpoint=checkpoint,
        branch="teacher",
        extract_size=32,
        feature_norm="backbone",
        layer="blocks.10,blocks.11",
        purpose="semantic",
        device="cpu",
    ) as source:
        recipe = _recipe(source, "single-stage", "weighted-sum")
        training.fit_head(
            source,
            train,
            val,
            out_dir=out,
            settings=_fit_settings(seed=4),
            fusion_recipe=recipe,
        )
    return out


def test_incompatible_structure_refused_before_mutation(tmp_path):
    out = _valid_run(tmp_path)
    payload = torch.load(out / "head.pth", weights_only=True)
    latest = torch.load(out / "head_latest.pth", weights_only=True)
    train, val = _inputs(tmp_path)
    checkpoint = tmp_path / "ssl.pth"
    root, coco, training_csv, validation_csv = _training_fixture(tmp_path / "refusal")
    train = load_supervision(training_csv, coco_instances=coco, image_root=root)
    val = load_supervision(validation_csv, coco_instances=coco, image_root=root)
    investigated = [
        {**payload, "format": "segment-head-v2"},
        {**payload, "unknown": 1},
        {**payload, "feature": {**payload["feature"], "layer": "blocks.11"}},
        {**payload, "fusion": {**payload["fusion"], "version": 1}},
        {**payload, "head": {f"task_head.{k}": v for k, v in payload["head"].items()}},
    ]
    for index, damaged in enumerate(investigated):
        path = tmp_path / f"damaged-head-{index}.pth"
        torch.save(damaged, path)
        with pytest.raises(ValueError, match="segmentation model does not match"):
            training.load_head(path, expected_feature=payload["feature"])
    snapshot_mutations = [
        {**latest, "format": "segment-training-snapshot-v1"},
        {**latest, "unknown": 1},
        {**latest, "identity": {**latest["identity"], "extra": 1}},
        {**latest, "best": {**latest["best"], "extra": 1}},
        {**latest, "fusion": {**latest["fusion"], "state": {}}},
        {**latest, "optimizer_param_names": [["wrong"]]},
        {**latest, "head": {"wrong": torch.zeros(1)}},
    ]
    for index, damaged in enumerate(snapshot_mutations):
        path = tmp_path / f"damaged-snapshot-{index}.pth"
        torch.save(damaged, path)
        with pytest.raises(
            ValueError, match="segmentation training snapshot does not match"
        ):
            training.load_head  # keep import used
            from otuformer.downstream.segment.snapshots import (
                load_training_snapshot,
            )

            load_training_snapshot(
                path, expected=latest["identity"], out_dir=tmp_path / f"fresh-{index}"
            )
        assert not (tmp_path / f"fresh-{index}").exists()


def test_mixed_formats_and_optimizer_names_fail_before_mutation(tmp_path):
    out = _valid_run(tmp_path)
    latest = torch.load(out / "head_latest.pth", weights_only=True)
    train, val = _inputs(tmp_path / "second")
    root, coco, training_csv, validation_csv = _training_fixture(tmp_path / "third")
    train = load_supervision(training_csv, coco_instances=coco, image_root=root)
    val = load_supervision(validation_csv, coco_instances=coco, image_root=root)
    checkpoint = _checkpoint(tmp_path)
    # Mixed old/new feature fields and optimizer names fail on resume before
    # the output directory is created or mutated.
    damaged = deepcopy(latest)
    damaged["identity"]["feature"]["layer"] = "blocks.11"
    path = tmp_path / "mixed.pth"
    torch.save(damaged, path)
    refused = tmp_path / "refused"
    with prepare_source(
        checkpoint=checkpoint,
        branch="teacher",
        extract_size=32,
        feature_norm="backbone",
        layer="blocks.10,blocks.11",
        purpose="semantic",
        device="cpu",
    ) as source:
        recipe = _resolve_recipe(source)
        with pytest.raises(ValueError, match="segmentation training snapshot"):
            training.fit_head(
                source,
                train,
                val,
                out_dir=refused,
                settings=_fit_settings(seed=4),
                resume=path,
                fusion_recipe=recipe,
            )
        assert not refused.exists()

    # A malformed successor in the atomic pair path is refused before the
    # latest snapshot or marker changes.
    pair_dir = tmp_path / "pair"
    pair_dir.mkdir()
    good = deepcopy(latest)
    publish_training_pair(pair_dir, good)
    before = {
        name: (pair_dir / name).read_bytes()
        for name in ("head_latest.pth", "run_marker.json")
    }
    bad = deepcopy(good)
    bad["optimizer_param_names"][0] = list(reversed(bad["optimizer_param_names"][0]))
    with pytest.raises(ValueError, match="optimizer group 0"):
        publish_training_pair(pair_dir, bad)
    after = {
        name: (pair_dir / name).read_bytes()
        for name in ("head_latest.pth", "run_marker.json")
    }
    assert before == after


def _resolve_recipe(source):
    return _recipe(source, "single-stage", "weighted-sum")


def test_malformed_optimizer_state_refused_before_overwrite(tmp_path):
    from otuformer.downstream.segment.model_io import (
        validate_segment_snapshot_payload,
    )
    from otuformer.downstream.segment.runtime import run_train
    from otuformer.downstream.segment.snapshots import save_training_snapshot

    root, coco, train_csv, val_csv = _training_fixture(tmp_path / "runtime")
    checkpoint = _checkpoint(tmp_path / "runtime")
    out = tmp_path / "fit"
    request = {
        "out_dir": out,
        "checkpoint": checkpoint,
        "input_images_dir": root,
        "train_data": train_csv,
        "val_data": val_csv,
        "coco_instances": coco,
        "annotations_complete": True,
        "categories": ("Head", "Pronotum"),
        "feature_layers": "blocks.10,blocks.11",
        "feature_fusion": "single-stage",
        "feature_aggregation": "weighted-sum",
        "learning_rate": 0.01,
        "weight_decay": 0.0,
        "max_epochs": 1,
        "seed": 5,
        "batch_size": 2,
        "save_every_epochs": 1,
        "augmentation": "none",
        "long_tail": "none",
        "lr_schedule": "constant",
        "arch": "linear",
        "upsample": 1,
        "device": "cpu",
        "num_workers": 0,
        "cpus": 1,
    }
    assert run_train(request).exit_code == 0
    latest = torch.load(out / "head_latest.pth", weights_only=True)
    validate_segment_snapshot_payload(latest)
    names = latest["optimizer_param_names"][0]
    fusion_index = names.index("fusion.layer_weight_logits")
    fusion_id = latest["optimizer"]["param_groups"][0]["params"][fusion_index]
    assert fusion_id in latest["optimizer"]["state"]
    entry = latest["optimizer"]["state"][fusion_id]
    assert tuple(entry["exp_avg"].shape) == (2,)

    variants = []
    bad = deepcopy(latest)
    bad["optimizer"]["state"][fusion_id]["exp_avg"] = torch.zeros(1000)
    variants.append(bad)
    bad = deepcopy(latest)
    bad["optimizer"]["state"][fusion_id]["exp_avg"] = torch.zeros(2, dtype=torch.float64)
    variants.append(bad)
    bad = deepcopy(latest)
    bad["optimizer"]["state"][fusion_id]["exp_avg"][0] = float("nan")
    variants.append(bad)
    bad = deepcopy(latest)
    bad["optimizer"]["state"][fusion_id].pop("step")
    variants.append(bad)
    bad = deepcopy(latest)
    bad["optimizer"]["state"][999999] = deepcopy(entry)
    variants.append(bad)
    bad = deepcopy(latest)
    bad["optimizer"]["param_groups"][0]["params"][1] = bad["optimizer"][
        "param_groups"
    ][0]["params"][0]
    variants.append(bad)
    bad = deepcopy(latest)
    bad["optimizer"]["param_groups"][0]["eps"] = 0.0
    variants.append(bad)
    bad = deepcopy(latest)
    bad["optimizer"]["state"][fusion_id]["step"] = torch.tensor([1.0])
    variants.append(bad)
    bad = deepcopy(latest)
    bad["optimizer"]["state"][fusion_id]["exp_avg_sq"].fill_(-1)
    variants.append(bad)
    for damaged in variants:
        with pytest.raises(ValueError, match="segmentation training snapshot"):
            validate_segment_snapshot_payload(damaged)

    overwrite_damages = (
        ("wrong_shape", lambda payload: payload["optimizer"]["state"][fusion_id].__setitem__(
            "exp_avg", torch.zeros(1000)
        )),
        ("negative_second_moment", lambda payload: payload["optimizer"]["state"][fusion_id][
            "exp_avg_sq"
        ].fill_(-1)),
    )
    for label, mutate in overwrite_damages:
        damaged = deepcopy(latest)
        mutate(damaged)
        bad_path = tmp_path / f"damaged-{label}.pth"
        with pytest.raises(ValueError, match="segmentation training snapshot"):
            save_training_snapshot(bad_path, damaged)
        assert not bad_path.exists()
        # Simulate a malformed snapshot already on disk (bypass the validating
        # writer) and resume through overwrite into an existing output.
        torch.save(damaged, bad_path)
        destination = tmp_path / f"existing-{label}"
        destination.mkdir()
        sentinel = destination / "prior-result.txt"
        sentinel.write_bytes(b"do not delete")
        before = {p.name: p.read_bytes() for p in destination.iterdir()}
        with pytest.raises(ValueError, match="segmentation training snapshot"):
            run_train(
                {
                    **request,
                    "out_dir": destination,
                    "overwrite": True,
                    "resume": bad_path,
                }
            )
        assert {p.name: p.read_bytes() for p in destination.iterdir()} == before
