"""Fresh-run reproducibility, loader workers and strict runtime entry wiring."""

from __future__ import annotations

import random
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from otuformer.training import finetune_loop, pretrain_loop, reporting
from otuformer.utils.reproducibility import (
    loader_generator,
    seed_dataloader_worker,
    seed_rngs,
)
from tests.training.test_dino_resume import _args as _pretrain_args
from tests.training.test_dino_resume import _images
from tests.training.test_finetune_lr_controls import _args as _finetune_args
from tests.training.test_finetune_lr_controls import _dataset, _ssl_checkpoint


class _DatasetWithStreams(Dataset):
    def __len__(self):
        return 12

    def __getitem__(self, index):
        return (
            index,
            random.random(),
            float(np.random.rand()),
            float(torch.rand(1)),
        )


def _assert_tree_equal(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_tree_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _assert_tree_equal(a, b)
    else:
        assert left == right


def _strip_timing(value):
    if isinstance(value, dict):
        return {
            key: _strip_timing(item)
            for key, item in value.items()
            if key not in ("elapsed_seconds", "elapsed", "run_id")
        }
    if isinstance(value, list):
        return [_strip_timing(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_strip_timing(item) for item in value)
    return value


def test_pretrain_fresh_cpu_runs_match(tmp_path):
    _images(tmp_path)
    payloads = []
    for name in ("run1", "run2"):
        args = _pretrain_args(
            tmp_path,
            out_dir=str(tmp_path / name),
            device="cpu",
            seed=13,
            max_epochs=1,
        )
        args.deterministic = True
        pretrain_loop.run_pretrain(args)
        payloads.append(
            torch.load(
                tmp_path / name / "SSL_latest.pth",
                map_location="cpu",
                weights_only=False,
            )
        )
    first, second = payloads
    for key in ("student", "teacher", "optimizer", "rng_state"):
        _assert_tree_equal(first[key], second[key])
    assert first["epoch"] == second["epoch"]
    assert first["iteration"] == second["iteration"]


def test_finetune_fresh_cpu_runs_match(tmp_path):
    ssl = _ssl_checkpoint(tmp_path)
    csv, images = _dataset(tmp_path, ["a", "a", "b", "b"])
    payloads = []
    for name in ("ft1", "ft2"):
        args = _finetune_args(
            tmp_path,
            name,
            ssl,
            csv,
            images,
            seed=17,
            deterministic=True,
        )
        finetune_loop.run_finetune(args)
        payloads.append(
            torch.load(
                tmp_path / name / "finetune_latest.pth",
                map_location="cpu",
                weights_only=False,
            )
        )
    first, second = payloads
    for key in ("model_state_dict", "optimizer", "rng_state"):
        if key in first:
            _assert_tree_equal(first[key], second[key])
    _assert_tree_equal(first["config"]["lr_schedule_state"], second["config"]["lr_schedule_state"])


def test_classify_fresh_cpu_runs_match(tmp_path):
    from tests.downstream.test_classify_training_controls import (
        _checkpoint,
        _dataset as _classify_dataset,
        _train as _classify_train,
        _values as _classify_values,
    )

    root = tmp_path / "classify"
    root.mkdir()
    ckpt = _checkpoint(root)
    train_csv, val_csv, images = _classify_dataset(root)
    snapshots = []
    for name in ("run1", "run2"):
        _classify_train(
            root,
            _classify_values(
                root,
                ckpt,
                train_csv,
                val_csv,
                images,
                name=name,
                max_epochs=1,
                trainable_blocks=1,
                lr_schedule="warmup-cosine",
                warmup_epochs=1.0,
                deterministic=True,
            ),
            explicit=frozenset(
                {"lr_schedule", "warmup_epochs", "trainable_blocks"}
            ),
        )
        snapshots.append(
            torch.load(root / name / "head_latest.pth", weights_only=False)
        )
    _assert_tree_equal(_strip_timing(snapshots[0]), _strip_timing(snapshots[1]))


def test_segment_semantic_fresh_cpu_runs_match(tmp_path):
    from otuformer.downstream.segment.runtime import run_train
    from tests.downstream.segment.support.segment_cli import _cache_and_truth
    from tests.downstream.segment.support.segment_runtime import _train_request

    cache, coco, train, val = _cache_and_truth(tmp_path)
    snapshots = []
    for name in ("fit1", "fit2"):
        out_dir = tmp_path / name
        outcome = run_train(
            _train_request(
                tmp_path,
                cache,
                coco,
                train,
                val,
                out_dir=out_dir,
                deterministic=True,
            )
        )
        assert outcome.status == "complete"
        snapshots.append(
            torch.load(out_dir / "head_latest.pth", weights_only=False)
        )
    _assert_tree_equal(_strip_timing(snapshots[0]), _strip_timing(snapshots[1]))


def test_detect_fresh_cpu_runs_match(tmp_path):
    from tests.downstream.detect.cli_helpers import dataset, invoke, train_args

    root = tmp_path / "detect"
    data = dataset(root)
    heads = []
    for name in ("fit1", "fit2"):
        fit = root / name
        result = invoke(
            train_args(
                data,
                fit,
                extra=["--max-epochs", "1", "--deterministic"],
            )
        )
        assert result.exit_code == 0, result.output
        heads.append(torch.load(fit / "head.pth", weights_only=False))
    _assert_tree_equal(_strip_timing(heads[0]), _strip_timing(heads[1]))


def test_loader_workers_are_repeatable_for_each_configuration():
    def collect(workers: int):
        seed_rngs(23)
        generator = loader_generator(23)
        loader = DataLoader(
            _DatasetWithStreams(),
            batch_size=3,
            shuffle=True,
            num_workers=workers,
            generator=generator,
            worker_init_fn=seed_dataloader_worker,
        )
        return [
            tuple(list(batch[index]) for index in range(4))
            for batch in loader
        ]

    for workers in (0, 2):
        first = collect(workers)
        second = collect(workers)
        assert len(first) == 4
        _assert_tree_equal(first, second)


def test_optional_diagnostics_do_not_change_training(monkeypatch, tmp_path):
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)

    model = DummyModel()
    model.train()
    args = SimpleNamespace(
        visualize_data="labels.csv",
        train_data="labels.csv",
        input_images_dir=tmp_path,
        batch_size=2,
        num_workers=0,
        seed=11,
        umap_n_neighbors=2,
        umap_min_dist=0.1,
        umap_metric="cosine",
        visualize_class_number=2,
        metrics_sample_size=10,
    )

    def failing_report(**kwargs):
        random.random()
        np.random.rand()
        torch.rand(10)
        kwargs["model"].eval()
        raise RuntimeError("report backend failed")

    monkeypatch.setattr(reporting, "_compute_embeddings_from_csv", failing_report)
    seed_rngs(61)
    before = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    reporting._compute_and_log_all_metrics(
        args,
        model,
        torch.device("cpu"),
        0,
        tmp_path,
        SimpleNamespace(log=lambda *a, **k: None),
        32,
    )
    assert model.training is True
    after = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    assert after[0] == before[0]
    assert after[1][0] == before[1][0]
    assert np.array_equal(after[1][1], before[1][1])
    assert after[1][2:] == before[1][2:]
    assert torch.equal(after[2], before[2])


def test_spatial_backend_context_uses_strict_runtime(monkeypatch):
    from otuformer.spatial import extractor

    recorded = []

    @contextmanager
    def fake_context(enabled, *, device):
        recorded.append((enabled, str(device)))
        yield

    monkeypatch.setattr(extractor, "deterministic_context", fake_context)
    model = torch.nn.Linear(2, 2)
    model.train()
    prepared = SimpleNamespace(
        mode="checkpoint",
        values={"deterministic": True},
        device="cpu",
        encoder=model,
    )
    with extractor._backend_context(prepared):
        assert model.training is False
    assert recorded == [(True, "cpu")]
    assert model.training is True


def test_attention_pool_fresh_extraction_repeats_and_is_isolated(tmp_path):
    import pandas as pd

    from otuformer.embedding.extractor import _extract_embeddings_result
    from tests.embedding.test_extractor import make_checkpoint, make_images

    results = []
    for name, ambient_seed in (("pool1", 101), ("pool2", 303)):
        root = tmp_path / name
        root.mkdir()
        checkpoint = make_checkpoint(root, name="ckpt.pt")
        images = root / "images"
        make_images(images, n=2)
        labels = root / "labels.csv"
        pd.DataFrame({"image": ["img_0.jpg", "img_1.jpg"], "label": [0, 1]}).to_csv(
            labels, index=False
        )
        seed_rngs(ambient_seed)
        result = _extract_embeddings_result(
            checkpoint_path=checkpoint,
            images_dir=images,
            device="cpu",
            num_workers=0,
            batch_size=1,
            token_mode="attention-pool",
            attention_train_csv=labels,
            attention_pooling_epochs=1,
            seed=1,
            deterministic=True,
        )
        results.append(result)

    first, second = results
    assert list(first.frame.columns) == list(second.frame.columns)
    assert np.array_equal(np.asarray(first.frame), np.asarray(second.frame))
    paths = [
        Path(result.effective["attention_pooling"]["written_file"])
        for result in results
    ]
    payloads = [
        torch.load(path, map_location="cpu", weights_only=False) for path in paths
    ]
    states = [
        {
            key: value
            for key, value in payload["teacher"].items()
            if key.startswith("attention_pool.")
        }
        for payload in payloads
    ]
    assert states[0]
    assert states[0].keys() == states[1].keys()
    for key in states[0]:
        assert torch.equal(states[0][key], states[1][key]), key


def test_spatial_backend_context_rejects_unavailable_strict_device(monkeypatch):
    from otuformer.spatial import extractor

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class SpyLinear(torch.nn.Linear):
        moved = False

        def to(self, *args, **kwargs):
            self.moved = True
            return super().to(*args, **kwargs)

    model = SpyLinear(2, 2)
    model.train()
    prepared = SimpleNamespace(
        mode="checkpoint",
        values={"deterministic": True},
        device="cuda",
        encoder=model,
    )
    with pytest.raises(RuntimeError, match="available CUDA"):
        with extractor._backend_context(prepared):
            pass
    assert model.moved is False
    assert model.training is True


def test_spatial_backend_context_rejects_strict_onnx(monkeypatch):
    from otuformer.spatial import extractor

    prepared = SimpleNamespace(
        mode="onnx",
        values={"deterministic": True},
        device="cpu",
        encoder=None,
    )
    with pytest.raises(ValueError, match="ONNX"):
        with extractor._backend_context(prepared):
            pass
