"""Training review regressions: per-group LR and paired best-epoch weights."""

from dataclasses import replace
from types import SimpleNamespace
from copy import deepcopy

import pytest
import torch

import otuformer.downstream.segment.head as training
from otuformer.downstream.segment.features import set_tuned_blocks, tuned_blocks_state
from otuformer.downstream.segment.inputs import load_supervision
from otuformer.downstream.segment.snapshots import lr_at
from tests.downstream.segment.support.segment_head import _FakeSource, _training_fixture
from tests.downstream.segment.support.segment_training_review import _fit_inputs


class _TunedSource(_FakeSource):
    """Small online encoder with one frozen and one trainable real block."""

    online = True
    layer = "blocks.1"

    def __init__(self, device="cpu"):
        super().__init__(patch=8, size=32)
        selected = "blocks.1"
        self.identity["layers"] = [selected]
        self.identity["source_preset"] = None
        self.identity["source_widths"] = [8]
        self.layers = (selected,)
        self.layer = selected
        self.source_preset = None
        self.source_widths = (8,)
        self.torch_device = torch.device(device)
        backbone = torch.nn.Module()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)  # every source represents the same checkpoint
            backbone.blocks = torch.nn.ModuleList([
                torch.nn.Conv2d(8, 8, 1), torch.nn.Conv2d(8, 8, 1),
            ])
        backbone.to(self.torch_device).requires_grad_(False).eval()
        self._prepared = SimpleNamespace(encoder=SimpleNamespace(backbone=backbone))

    def prepare_views(self, requests, *, num_workers=0):
        from PIL import Image
        from otuformer.vision.geometry import GeometryOp, apply_geometry, evaluation_view_ops, normalize_tensor

        for request in requests:
            if request.augmentation != "native":
                yield from super().prepare_views([request], num_workers=num_workers)
                continue
            image = Image.open(request.row.image_snapshot.path).convert("RGB")
            crop = GeometryOp("crop", {"left": 0, "top": 0, "width": 20, "height": 20})
            cropped, _ = apply_geometry(image, [crop])
            viewed, trace = apply_geometry(image, [crop, *evaluation_view_ops(
                cropped, name="whole-specimen-pad", size=self.network_size
            )], track=True)
            yield SimpleNamespace(image_key=request.row.image_key, rgb=normalize_tensor(viewed), trace=trace)

    def encode_views(self, views, *, feature_source, requires_grad=False, keep_device=False):
        grids = super().encode_views(views, feature_source=feature_source)
        result = []
        with torch.set_grad_enabled(requires_grad):
            for grid in grids:
                descriptors = grid.descriptors.to(self.torch_device)
                for block in self._prepared.encoder.backbone.blocks:
                    descriptors = block(descriptors)
                if not keep_device:
                    descriptors = descriptors.detach().cpu()
                result.append(replace(grid, descriptors=descriptors))
        return tuple(result)




def test_trainable_blocks_cannot_exceed_actual_backbone_depth(tmp_path):
    train, val = _fit_inputs(tmp_path)
    source = _TunedSource()
    out = tmp_path / "fit"
    with pytest.raises(ValueError, match=r"3.*2"):
        training.fit_head(source, train, val, out_dir=out,
                          settings=_settings(trainable_blocks=3, max_epochs=1))
    assert not out.exists()
    assert not any(parameter.requires_grad for parameter in source._prepared.encoder.backbone.parameters())


def _settings(**changes):
    return {
        "arch": "decoder", "upsample": 4, "trainable_blocks": 1,
        "learning_rate": 0.01, "backbone_learning_rate": 0.002,
        "max_epochs": 4, "batch_size": 1, "save_every_epochs": 1,
        "lr_schedule": "warmup-cosine", "warmup_epochs": 1,
        **changes,
    }


@pytest.mark.parametrize("schedule", ["constant", "warmup-cosine"])
def test_backbone_lr_keeps_ratio_at_first_middle_and_resumed_updates(tmp_path, monkeypatch, schedule):
    train, val = _fit_inputs(tmp_path)
    rates = []
    original_step = torch.optim.AdamW.step

    def step(optimizer, *args, **kwargs):
        rates.append([group["lr"] for group in optimizer.param_groups])
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    out = tmp_path / "fit"
    settings = _settings(lr_schedule=schedule, warmup_epochs=1 if schedule == "warmup-cosine" else 0)
    training.fit_head(_TunedSource(), train, val, out_dir=out, settings=settings)
    state = torch.load(out / "head_latest.pth", weights_only=True)
    expected = [[lr_at(state["lr_ledger"], index), 0.2 * lr_at(state["lr_ledger"], index)]
                for index in range(4)]
    assert torch.tensor(rates) == pytest.approx(torch.tensor(expected))
    rates.clear()
    training.fit_head(
        _TunedSource(), train, val, out_dir=out, settings=settings,
        resume=out / "head_epoch_0002.pth",
    )
    assert torch.tensor(rates) == pytest.approx(torch.tensor(expected[2:]))


def test_best_epoch_restores_decoder_and_tuned_blocks_after_resume(tmp_path, monkeypatch):
    train, val = _fit_inputs(tmp_path)
    source = _TunedSource()
    frozen = {key: value.clone() for key, value in source._prepared.encoder.backbone.blocks[0].state_dict().items()}
    initial_tuned = tuned_blocks_state(source, 1)
    original_validate = training._validate
    epoch_outputs = []

    def validate(source, head, *args, **kwargs):
        metrics = dict(original_validate(source, head, *args, **kwargs))
        grid = training._base_grid(source, val.rows[0])
        epoch_outputs.append(head((grid.descriptors,)).detach().cpu())
        metrics["foreground_miou"] = 1.0 / len(epoch_outputs)
        return metrics

    monkeypatch.setattr(training, "_validate", validate)
    out = tmp_path / "fit"
    settings = _settings(max_epochs=3)
    training.fit_head(source, train, val, out_dir=out, settings=settings)
    latest = torch.load(out / "head_latest.pth", weights_only=True)
    first = torch.load(out / "head_epoch_0001.pth", weights_only=True)
    payload = torch.load(out / "head.pth", weights_only=True)
    assert payload["selected_epoch"] == 1
    for key, value in frozen.items():
        assert torch.equal(value, source._prepared.encoder.backbone.blocks[0].state_dict()[key])
    assert any(not torch.equal(value, first["tuned"]["blocks.1"][key])
               for key, value in initial_tuned["blocks.1"].items())
    assert any(not torch.equal(value, latest["tuned"]["blocks.1"][key])
               for key, value in first["tuned"]["blocks.1"].items())
    for artifact in (payload, latest["best"]):
        for key, value in first["tuned"]["blocks.1"].items():
            assert torch.equal(artifact["tuned"]["blocks.1"][key], value)

    for mutation in ("empty", "missing", "extra", "names", "count", "empty_block", "non_tensor", "missing_metadata", "frozen_digest", "missing_tuned", "missing_names", "missing_count", "missing_digest"):
        damaged = deepcopy(payload)
        if mutation == "missing_metadata":
            for key in ("tuned", "tuned_names", "tuned_blocks"):
                damaged.pop(key)
        elif mutation == "frozen_digest":
            damaged.update(tuned={}, tuned_names=[], tuned_blocks=0)
        elif mutation.startswith("missing_"):
            damaged.pop({"missing_tuned": "tuned", "missing_names": "tuned_names",
                         "missing_count": "tuned_blocks", "missing_digest": "tuned_digest"}[mutation])
        elif mutation == "empty":
            damaged["tuned"] = {}
        elif mutation == "missing":
            damaged["tuned"].pop("blocks.1")
        elif mutation == "extra":
            damaged["tuned"]["blocks.0"] = deepcopy(damaged["tuned"]["blocks.1"])
        elif mutation == "names":
            damaged["tuned_names"] = ["blocks.0"]
        elif mutation == "count":
            damaged["tuned_blocks"] = 0
        elif mutation == "empty_block":
            damaged["tuned"]["blocks.1"] = {}
        else:
            damaged["tuned"]["blocks.1"]["weight"] = "missing tensor"
        torch.save(damaged, tmp_path / "damaged_head.pth")
        with pytest.raises(ValueError, match="tuned"):
            training.load_head(tmp_path / "damaged_head.pth", expected_feature=source.identity)

    for slot in ("tuned", "best"):
        damaged = deepcopy(latest)
        if slot == "tuned":
            damaged["tuned"] = {}
        else:
            damaged["best"]["tuned"]["blocks.1"] = {}
        torch.save(damaged, tmp_path / "damaged_snapshot.pth")
        with pytest.raises(ValueError, match="tuned"):
            training.fit_head(
                _TunedSource(), train, val, out_dir=tmp_path / "refused", settings=settings,
                resume=tmp_path / "damaged_snapshot.pth",
            )
        assert not (tmp_path / "refused").exists()

    resumed_source = _TunedSource()
    training.fit_head(
        resumed_source, train, val, out_dir=out, settings=settings,
        resume=out / "head_epoch_0002.pth",
    )
    head, _, metadata = training.load_head(out / "head.pth", expected_feature=source.identity)
    set_tuned_blocks(resumed_source, metadata["tuned"])
    grid = training._base_grid(resumed_source, val.rows[0])
    assert torch.equal(head((grid.descriptors,)).detach().cpu(), epoch_outputs[0])

    legacy = torch.load(out / "head_epoch_0002.pth", weights_only=True)
    legacy["best"].pop("tuned", None)
    torch.save(legacy, tmp_path / "legacy.pth")
    with pytest.raises(ValueError, match="best.*tuned"):
        training.fit_head(
            _TunedSource(), train, val, out_dir=tmp_path / "rejected", settings=settings,
            resume=tmp_path / "legacy.pth",
        )
    assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware is unavailable")
)])
def test_native_empty_crop_fallback_updates_tuned_block(tmp_path, monkeypatch, device):
    train, val = _fit_inputs(tmp_path)
    source = _TunedSource(device)
    initial = tuned_blocks_state(source, 1)
    original_batches = training._batch_grids
    original_eligibility = training._eligibility_mask
    empty_crop = set()

    def batches(*args, **kwargs):
        grids = original_batches(*args, **kwargs)
        if kwargs["augmentation"] == "native":
            empty_crop.update(id(grid) for grid in grids)
        return grids

    def eligibility(truth, grid):
        labels, valid = original_eligibility(truth, grid)
        if id(grid) in empty_crop:
            empty_crop.remove(id(grid))
            valid = torch.zeros_like(valid)
        return labels, valid

    monkeypatch.setattr(training, "_batch_grids", batches)
    monkeypatch.setattr(training, "_eligibility_mask", eligibility)
    out = tmp_path / "fit"
    result = training.fit_head(source, train, val, out_dir=out,
                               settings=_settings(max_epochs=1, augmentation="native"))
    epoch = result["history"][0]
    assert epoch["aug_fallback_rate"] == 1.0
    assert epoch["aug_foreground_rate"] == 0.0
    assert epoch["aug_crop_sides"] == [20]
    from otuformer.downstream.segment.targets import build_truth
    base = training._base_grid(source, train.rows[0])
    labels, valid = original_eligibility(build_truth(train.rows[0], train.schema), base)
    expected_counts = torch.bincount(labels[valid].long(), minlength=train.schema.class_count).tolist()
    assert epoch["eligible_class_pixels"] == expected_counts
    import csv
    import json
    with (out / "logs/epoch_metrics.segment.csv").open() as handle:
        saved_epoch = list(csv.DictReader(handle))[0]
    assert json.loads(saved_epoch["aug_crop_sides"]) == [20]
    assert json.loads(saved_epoch["eligible_class_pixels"]) == expected_counts
    snapshot = torch.load(out / "head_latest.pth", weights_only=True)
    assert snapshot["history"][0]["eligible_class_pixels"] == expected_counts
    assert "eligible_class_pixels" not in (out / "logs/downstream-segment-train.log").read_text()
    block = source._prepared.encoder.backbone.blocks[1]
    assert block.weight.grad is not None and block.weight.grad.abs().sum() > 0
    assert any(not torch.equal(value, block.state_dict()[key].cpu())
               for key, value in initial["blocks.1"].items())


def test_native_sample_statistics_without_fallback(tmp_path, monkeypatch):
    from otuformer.downstream.segment.targets import build_truth

    train, val = _fit_inputs(tmp_path)
    source = _TunedSource()
    original_batches = training._batch_grids
    sampled_counts = []

    def batches(*args, **kwargs):
        grids = original_batches(*args, **kwargs)
        for grid in grids:
            labels, valid = training._eligibility_mask(build_truth(train.rows[0], train.schema), grid)
            sampled_counts.append(torch.bincount(labels[valid].long(), minlength=train.schema.class_count).tolist())
        return grids

    monkeypatch.setattr(training, "_batch_grids", batches)
    result = training.fit_head(source, train, val, out_dir=tmp_path / "fit",
                               settings=_settings(max_epochs=1, augmentation="native"))
    epoch = result["history"][0]
    assert epoch["aug_fallback_rate"] == 0.0
    assert epoch["aug_foreground_rate"] == 1.0
    assert epoch["aug_crop_sides"] == [20]
    assert epoch["eligible_class_pixels"] == sampled_counts[0]
    assert sum(epoch["eligible_class_pixels"]) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware is unavailable")
def test_cuda_tuned_update_validation_and_reload(tmp_path):
    train, val = _fit_inputs(tmp_path)
    source = _TunedSource("cuda")
    initial = tuned_blocks_state(source, 1)
    out = tmp_path / "fit"
    result = training.fit_head(source, train, val, out_dir=out, settings=_settings(max_epochs=1))
    assert result["status"] == "completed"
    head, schema, metadata = training.load_head(out / "head.pth", expected_feature=source.identity)
    assert any(not torch.equal(value, metadata["tuned"]["blocks.1"][key])
               for key, value in initial["blocks.1"].items())
    reloaded_source = _TunedSource("cuda")
    set_tuned_blocks(reloaded_source, metadata["tuned"])
    metrics = training._validate(reloaded_source, head.cuda(), val.rows, schema, schema.class_count,
                                 upsample=4, device=reloaded_source.torch_device)
    assert metrics["foreground_miou"] == pytest.approx(metadata["score"])
