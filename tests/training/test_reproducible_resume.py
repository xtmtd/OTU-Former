"""Recovery boundaries keep paired model state, RNG and reproducibility metadata."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _tree_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert right.shape == left.shape and right.dtype == left.dtype
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _tree_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _tree_equal(a, b)
    else:
        assert left == right


def _strip_elapsed(value):
    if isinstance(value, dict):
        return {
            key: _strip_elapsed(item)
            for key, item in value.items()
            if key not in {"elapsed_seconds", "elapsed", "run_id"}
        }
    if isinstance(value, list):
        return [_strip_elapsed(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_strip_elapsed(item) for item in value)
    return value


def _pretrain_args(tmp_path, name, **overrides):
    from tests.training.test_dino_resume import _args

    return _args(tmp_path / name, **overrides)


def test_pretrain_resume_preserves_loader_rng_and_accepted_updates(tmp_path, monkeypatch):
    import shutil

    from tests.training.test_dino_resume import _images
    from otuformer.training import pretrain_loop

    _images(tmp_path / "straight", rows=2)
    pretrain_loop.run_pretrain(
        _pretrain_args(
            tmp_path, "straight", rows=2, max_epochs=2, device="cpu"
        )
    )
    reference = _load(tmp_path / "straight" / "out" / "SSL_latest.pth")

    _images(tmp_path / "split", rows=2)
    real_copy = shutil.copy
    interrupted = RuntimeError("stop after first epoch")

    def copy_spy(source, destination):
        result = real_copy(source, destination)
        if str(source).endswith("SSL_epoch_0001.pth"):
            raise interrupted
        return result

    monkeypatch.setattr(shutil, "copy", copy_spy)
    with pytest.raises(RuntimeError, match="stop after first epoch"):
        pretrain_loop.run_pretrain(
            _pretrain_args(
                tmp_path, "split", rows=2, max_epochs=2, device="cpu"
            )
        )
    monkeypatch.setattr(shutil, "copy", real_copy)
    partial = _load(tmp_path / "split" / "out" / "SSL_latest.pth")
    assert partial["config"]["reproducibility"]["recovery_boundary"] == "epoch"
    assert torch.is_tensor(partial["rng_state"]["loader"])
    assert partial["accepted_updates"] == reference["accepted_updates"] // 2

    pretrain_loop.run_pretrain(
        _pretrain_args(
            tmp_path,
            "split",
            rows=2,
            max_epochs=2,
            device="cpu",
            resume=str(tmp_path / "split" / "out" / "SSL_latest.pth"),
        )
    )
    resumed = _load(tmp_path / "split" / "out" / "SSL_latest.pth")
    for key in ("student", "teacher", "optimizer", "dino_objective"):
        _tree_equal(reference[key], resumed[key])
    _tree_equal(reference["rng_state"], resumed["rng_state"])
    assert resumed["accepted_updates"] == reference["accepted_updates"]
    assert reference["config"]["reproducibility"] == resumed["config"]["reproducibility"]


def _copy_tree(source: Path, target: Path) -> Path:
    import shutil

    shutil.copytree(source, target)
    return target


def test_pretrain_legacy_warning_strict_rejection_and_invalidation(tmp_path, capsys):
    from tests.training.test_dino_resume import _images
    from otuformer.training import pretrain_loop

    _images(tmp_path / "base", rows=2)
    base = _pretrain_args(tmp_path, "base", rows=2, max_epochs=1, device="cpu")
    pretrain_loop.run_pretrain(base)
    source = tmp_path / "base" / "out"
    import copy as _copy

    def resume_args(directory, latest, *, deterministic=False, **overrides):
        args = _copy.copy(base)
        args.out_dir = str(directory)
        args.resume = str(latest)
        args.max_epochs = 2
        args.deterministic = deterministic
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    legacy_dir = _copy_tree(source, tmp_path / "legacy")
    legacy_latest = legacy_dir / "SSL_latest.pth"
    payload = _load(legacy_latest)
    payload["config"].pop("reproducibility")
    payload["rng_state"].pop("loader")
    torch.save(payload, legacy_latest)
    pretrain_loop.run_pretrain(resume_args(legacy_dir, legacy_latest))
    output = capsys.readouterr().out
    assert "no saved reproducibility settings or loader RNG state" in output

    strict_dir = _copy_tree(source, tmp_path / "strict")
    strict_latest = strict_dir / "SSL_latest.pth"
    payload = _load(strict_latest)
    payload["config"].pop("reproducibility")
    payload["rng_state"].pop("loader")
    torch.save(payload, strict_latest)
    before = {p: p.read_bytes() for p in strict_dir.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="strict replay requires saved reproducibility"):
        pretrain_loop.run_pretrain(
            resume_args(strict_dir, strict_latest, deterministic=True)
        )
    assert before == {p: p.read_bytes() for p in strict_dir.rglob("*") if p.is_file()}

    invalid_dir = _copy_tree(source, tmp_path / "invalid")
    invalid_latest = invalid_dir / "SSL_latest.pth"
    payload = _load(invalid_latest)
    payload["config"]["reproducibility"]["unexpected"] = True
    torch.save(payload, invalid_latest)
    with pytest.raises(ValueError, match="reproducibility settings"):
        pretrain_loop.run_pretrain(resume_args(invalid_dir, invalid_latest))

    conflict_dir = _copy_tree(source, tmp_path / "conflict")
    conflict_latest = conflict_dir / "SSL_latest.pth"
    before = {p: p.read_bytes() for p in conflict_dir.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="strict replay conflicts"):
        pretrain_loop.run_pretrain(
            resume_args(
                conflict_dir, conflict_latest, deterministic=True, batch_size=3
            )
        )
    assert before == {p: p.read_bytes() for p in conflict_dir.rglob("*") if p.is_file()}

    missing_loader_dir = _copy_tree(source, tmp_path / "missing-loader")
    missing_loader_latest = missing_loader_dir / "SSL_latest.pth"
    payload = _load(missing_loader_latest)
    payload["rng_state"].pop("loader")
    torch.save(payload, missing_loader_latest)
    with pytest.raises(ValueError, match="no loader RNG state"):
        pretrain_loop.run_pretrain(
            resume_args(missing_loader_dir, missing_loader_latest)
        )


def test_pretrain_accepted_updates_legacy_is_unavailable_not_seeded(tmp_path):
    from tests.training.test_dino_resume import _images
    from otuformer.training import pretrain_loop

    _images(tmp_path / "legacy", rows=2)
    pretrain_loop.run_pretrain(
        _pretrain_args(tmp_path, "legacy", rows=2, max_epochs=1, device="cpu")
    )
    latest = tmp_path / "legacy" / "out" / "SSL_latest.pth"
    payload = _load(latest)
    payload.pop("accepted_updates")
    torch.save(payload, latest)
    pretrain_loop.run_pretrain(
        _pretrain_args(
            tmp_path,
            "legacy",
            rows=2,
            max_epochs=2,
            device="cpu",
            resume=str(latest),
        )
    )
    resumed = _load(latest)
    assert "accepted_updates" not in resumed
    assert resumed["iteration"] > resumed["epoch"]


def test_pretrain_cross_device_non_strict_accepts_strict_rejects(tmp_path):
    from tests.training.test_dino_resume import _images
    from otuformer.training import pretrain_loop

    _images(tmp_path / "base", rows=2)
    base = _pretrain_args(tmp_path, "base", rows=2, max_epochs=1, device="cpu")
    pretrain_loop.run_pretrain(base)
    source = tmp_path / "base" / "out"
    import copy as _copy

    def resume_args(directory, latest, *, deterministic=False):
        args = _copy.copy(base)
        args.out_dir = str(directory)
        args.resume = str(latest)
        args.max_epochs = 2
        args.deterministic = deterministic
        return args

    non_strict_dir = _copy_tree(source, tmp_path / "non-strict")
    non_strict_latest = non_strict_dir / "SSL_latest.pth"
    payload = _load(non_strict_latest)
    payload["rng_state"]["cuda"] = [torch.zeros(16, dtype=torch.uint8)]
    torch.save(payload, non_strict_latest)
    pretrain_loop.run_pretrain(resume_args(non_strict_dir, non_strict_latest))
    assert _load(non_strict_dir / "SSL_latest.pth")["epoch"] == 1

    strict_base_dir = tmp_path / "strict-base"
    _images(strict_base_dir, rows=2)
    strict_base = _pretrain_args(
        tmp_path, "strict-base", rows=2, max_epochs=1, device="cpu"
    )
    strict_base.deterministic = True
    pretrain_loop.run_pretrain(strict_base)
    strict_dir = _copy_tree(strict_base_dir / "out", tmp_path / "strict-cross")
    strict_latest = strict_dir / "SSL_latest.pth"
    payload = _load(strict_latest)
    payload["rng_state"]["cuda"] = [torch.zeros(16, dtype=torch.uint8)]
    payload["config"]["reproducibility"]["backend"] = "cuda"
    torch.save(payload, strict_latest)
    before = {p: p.read_bytes() for p in strict_dir.rglob("*") if p.is_file()}
    strict_args = _copy.copy(strict_base)
    strict_args.out_dir = str(strict_dir)
    strict_args.resume = str(strict_latest)
    strict_args.max_epochs = 2
    with pytest.raises(ValueError, match="strict replay conflicts"):
        pretrain_loop.run_pretrain(strict_args)
    assert before == {p: p.read_bytes() for p in strict_dir.rglob("*") if p.is_file()}


def test_direct_finetune_strict_request_conflicts_with_ordinary_checkpoint(tmp_path):
    from otuformer.training import finetune_loop
    from tests.training.test_finetune_lr_controls import _args, _dataset, _ssl_checkpoint

    ssl = _ssl_checkpoint(tmp_path)
    csv, images = _dataset(tmp_path, ["a", "a", "b", "b"])
    finetune_loop.run_finetune(
        _args(tmp_path, "ordinary", ssl, csv, images, finetune_epochs=1)
    )
    args = _args(
        tmp_path, "strict", ssl, csv, images, finetune_epochs=2,
        deterministic=True,
        resume=str(tmp_path / "ordinary/finetune_latest.pth"),
    )
    with pytest.raises(ValueError, match="strict replay conflicts.*deterministic"):
        finetune_loop.run_finetune(args)
    assert not (tmp_path / "strict").exists()


def test_finetune_resume_matches_uninterrupted_and_keeps_reproducibility(tmp_path):
    from tests.training.test_finetune_lr_controls import (
        _args as _finetune_args,
        _dataset,
        _ssl_checkpoint,
    )
    from otuformer.training import finetune_loop

    ssl = _ssl_checkpoint(tmp_path)
    csv, images = _dataset(tmp_path, ["a", "a", "b", "b"])
    finetune_loop.run_finetune(
        _finetune_args(tmp_path, "straight", ssl, csv, images, finetune_epochs=2, deterministic=True)
    )
    reference = _load(tmp_path / "straight" / "finetune_latest.pth")
    finetune_loop.run_finetune(
        _finetune_args(tmp_path, "split", ssl, csv, images, finetune_epochs=1, deterministic=True)
    )
    partial = _load(tmp_path / "split" / "finetune_epoch_0001.pth")
    assert partial["config"]["reproducibility"]["recovery_boundary"] == "epoch"
    assert torch.is_tensor(partial["loader_rng_state"])
    assert partial["rng_state"]["torch"].shape
    finetune_loop.run_finetune(
        _finetune_args(
            tmp_path,
            "split",
            ssl,
            csv,
            images,
            finetune_epochs=2,
            deterministic=True,
            resume=str(tmp_path / "split" / "finetune_epoch_0001.pth"),
        )
    )
    resumed = _load(tmp_path / "split" / "finetune_latest.pth")
    for key in ("model_state_dict", "optimizer", "rng_state", "loader_rng_state"):
        _tree_equal(reference[key], resumed[key])
    _tree_equal(
        reference["config"]["lr_schedule_state"]["completed_updates"],
        resumed["config"]["lr_schedule_state"]["completed_updates"],
    )
    assert reference["config"]["reproducibility"] == resumed["config"]["reproducibility"]


def test_finetune_legacy_warning_and_strict_rejection(tmp_path, capsys):
    from tests.training.test_finetune_lr_controls import (
        _args as _finetune_args,
        _dataset,
        _ssl_checkpoint,
    )
    from otuformer.training import finetune_loop

    ssl = _ssl_checkpoint(tmp_path)
    csv, images = _dataset(tmp_path, ["a", "a", "b", "b"])
    finetune_loop.run_finetune(
        _finetune_args(
            tmp_path, "base", ssl, csv, images, finetune_epochs=1, deterministic=True
        )
    )
    legacy = _load(tmp_path / "base" / "finetune_epoch_0001.pth")
    legacy["config"].pop("reproducibility")
    legacy.pop("loader_rng_state")
    legacy.pop("rng_state")
    legacy_path = tmp_path / "legacy.pth"
    torch.save(legacy, legacy_path)

    non_strict = _finetune_args(
        tmp_path,
        "non-strict",
        ssl,
        csv,
        images,
        finetune_epochs=2,
        resume=str(legacy_path),
    )
    finetune_loop.run_finetune(non_strict)
    assert "no saved reproducibility settings or loader RNG state" in capsys.readouterr().out

    strict_out = tmp_path / "strict"
    strict_out.mkdir()
    sentinel = strict_out / "sentinel.txt"
    sentinel.write_text("keep")
    strict = _finetune_args(
        tmp_path,
        "strict",
        ssl,
        csv,
        images,
        finetune_epochs=2,
        deterministic=True,
        resume=str(legacy_path),
    )
    before = {p: p.read_bytes() for p in strict_out.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="strict replay requires saved reproducibility"):
        finetune_loop.run_finetune(strict)
    assert before == {p: p.read_bytes() for p in strict_out.rglob("*") if p.is_file()}


def test_classify_resume_matches_uninterrupted_and_strict_validation(tmp_path, capsys):
    from tests.downstream.test_classify_training_controls import (
        _checkpoint,
        _dataset,
        _train,
        _values,
    )

    root = tmp_path / "classify"
    root.mkdir()
    checkpoint = _checkpoint(root)
    train_csv, val_csv, images = _dataset(root)

    def values(name, max_epochs, **overrides):
        options = {
            "name": name,
            "max_epochs": max_epochs,
            "trainable_blocks": 1,
            "deterministic": True,
            "seed": 7,
        }
        options.update(overrides)
        return _values(root, checkpoint, train_csv, val_csv, images, **options)

    explicit = frozenset({"trainable_blocks", "max_epochs"})
    _train(root, values("straight", 2), explicit=explicit)
    reference = _load(root / "straight" / "head_latest.pth")
    _train(root, values("first", 1), explicit=explicit)
    partial = _load(root / "first" / "head_epoch_0001.pth")
    assert partial["fit"]["reproducibility"]["recovery_boundary"] == "epoch"
    assert torch.is_tensor(partial["fit"]["loader_rng"])
    _train(
        root,
        values(
            "second",
            2,
            resume=str(root / "first" / "head_epoch_0001.pth"),
        ),
        explicit=explicit,
    )
    resumed = _load(root / "second" / "head_latest.pth")
    for key in (
        "linear",
        "best_weight",
        "best_bias",
        "optimizer",
        "rng",
        "device_rng",
        "backbone",
        "best_backbone",
        "loader_rng",
    ):
        _tree_equal(_strip_elapsed(reference["fit"][key]), _strip_elapsed(resumed["fit"][key]))
    assert reference["fit"]["selected_epoch"] == resumed["fit"]["selected_epoch"]
    assert reference["fit"]["reproducibility"] == resumed["fit"]["reproducibility"]

    legacy = _load(root / "first" / "head_epoch_0001.pth")
    legacy["fit"].pop("reproducibility")
    legacy["fit"].pop("loader_rng")
    legacy_path = root / "legacy.pth"
    torch.save(legacy, legacy_path)
    out = root / "legacy-resume"
    out.mkdir()
    non_strict = values("legacy-out", 2, resume=str(legacy_path), deterministic=False)
    non_strict["out_dir"] = str(out)
    _train(root, non_strict, explicit=explicit)
    assert "no saved reproducibility settings or loader RNG state" in capsys.readouterr().out

    strict_out = root / "strict-resume"
    strict_out.mkdir()
    sentinel = strict_out / "sentinel.txt"
    sentinel.write_text("keep")
    strict_values = values("strict-out", 2, resume=str(legacy_path))
    strict_values["out_dir"] = str(strict_out)
    before = {p: p.read_bytes() for p in strict_out.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="strict replay requires saved reproducibility"):
        _train(root, strict_values, explicit=explicit)
    assert before == {p: p.read_bytes() for p in strict_out.rglob("*") if p.is_file()}

    conflict_out = root / "conflict-resume"
    conflict_out.mkdir()
    sentinel = conflict_out / "sentinel.txt"
    sentinel.write_text("keep")
    conflict_values = values("conflict-out", 2, resume=str(root / "first" / "head_epoch_0001.pth"))
    conflict_values["out_dir"] = str(conflict_out)
    conflict_values["num_workers"] = 2
    before = {p: p.read_bytes() for p in conflict_out.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="strict replay conflicts"):
        _train(root, conflict_values, explicit=explicit | {"num_workers"})
    assert before == {p: p.read_bytes() for p in conflict_out.rglob("*") if p.is_file()}


def test_segment_resume_matches_uninterrupted_and_strict_validation(tmp_path, capsys):
    from tests.downstream.segment.support.segment_head import (
        _FakeSource,
        _training_fixture,
    )
    from otuformer.downstream.segment.head import fit_head
    from otuformer.downstream.segment.inputs import load_supervision

    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    settings = {
        "learning_rate": 0.02,
        "weight_decay": 0.01,
        "max_epochs": 2,
        "seed": 11,
        "batch_size": 1,
        "save_every_epochs": 1,
        "augmentation": "none",
        "long_tail": "none",
        "lr_schedule": "warmup-cosine",
        "warmup_epochs": 1.0,
    }
    straight = fit_head(
        _FakeSource(), train, val, out_dir=tmp_path / "straight", settings=settings,
        deterministic=True,
    )
    partial = fit_head(
        _FakeSource(), train, val, out_dir=tmp_path / "split",
        settings={**settings, "max_epochs": 1}, deterministic=True,
    )
    partial_state = _load(partial["latest"])
    assert partial_state["reproducibility"]["recovery_boundary"] == "epoch"
    assert torch.is_tensor(partial_state["loader_rng"])
    resumed = fit_head(
        _FakeSource(), train, val, out_dir=tmp_path / "split",
        settings=settings, resume=Path(partial["latest"]), deterministic=True,
    )
    straight_head = _load(straight["head"])["head"]
    resumed_head = _load(resumed["head"])["head"]
    for key in straight_head:
        _tree_equal(straight_head[key], resumed_head[key])
    straight_state = _load(straight["latest"])
    resumed_state = _load(resumed["latest"])
    assert torch.equal(straight_state["loader_rng"], resumed_state["loader_rng"])
    assert straight_state["reproducibility"] == resumed_state["reproducibility"]
    _tree_equal(_strip_elapsed(straight_state["best"]), _strip_elapsed(resumed_state["best"]))

    # A legacy snapshot has no new fields and needs a strict rejection.
    legacy = _load(partial["latest"])
    legacy.pop("reproducibility")
    legacy.pop("loader_rng")
    legacy_path = tmp_path / "split" / "legacy.pth"
    torch.save(legacy, legacy_path)
    out = tmp_path / "legacy-resume"
    out.mkdir()
    fit_head(
        _FakeSource(), train, val, out_dir=out, settings=settings,
        resume=legacy_path, deterministic=False,
    )
    assert "no saved reproducibility settings or loader RNG state" in capsys.readouterr().out

    strict_out = tmp_path / "strict-resume"
    strict_out.mkdir()
    sentinel = strict_out / "sentinel.txt"
    sentinel.write_text("keep")
    before = {p: p.read_bytes() for p in strict_out.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="strict replay requires saved reproducibility"):
        fit_head(
            _FakeSource(), train, val, out_dir=strict_out, settings=settings,
            resume=legacy_path, deterministic=True,
        )
    assert before == {p: p.read_bytes() for p in strict_out.rglob("*") if p.is_file()}


def test_detect_snapshot_fields_and_strict_legacy_rejection(tmp_path, capsys):
    from tests.downstream.detect.cli_helpers import dataset, invoke, train_args

    data = dataset(tmp_path / "data")
    fit = tmp_path / "fit"
    result = invoke(
        train_args(data, fit, extra=["--max-epochs", "1", "--deterministic"])
    )
    assert result.exit_code == 0, result.output
    snapshot = _load(fit / "head_latest.pth")
    assert snapshot["reproducibility"]["recovery_boundary"] == "epoch"
    assert torch.is_tensor(snapshot["rng_state"]["loader"])

    legacy = dict(snapshot)
    legacy["rng_state"] = {
        key: value
        for key, value in snapshot["rng_state"].items()
        if key != "loader"
    }
    legacy = {key: value for key, value in legacy.items() if key != "reproducibility"}
    legacy_path = tmp_path / "legacy.pth"
    torch.save(legacy, legacy_path)
    out = tmp_path / "resume"
    out.mkdir()
    sentinel = out / "sentinel.txt"
    sentinel.write_text("keep")
    args = train_args(data, out, extra=["--max-epochs", "1", "--deterministic"])
    args += ["--resume", str(legacy_path)]
    strict_result = invoke(args)
    assert strict_result.exit_code == 2
    assert "strict replay requires saved reproducibility" in strict_result.output
    assert {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()} == {
        "sentinel.txt": b"keep"
    }

    non_strict_out = tmp_path / "non-strict-resume"
    non_strict_out.mkdir()
    non_strict_args = train_args(
        data, non_strict_out, extra=["--max-epochs", "1"]
    )
    non_strict_args += ["--resume", str(legacy_path)]
    non_strict_result = invoke(non_strict_args)
    assert non_strict_result.exit_code == 0, non_strict_result.output
    assert (
        "no saved reproducibility settings or loader RNG state"
        in non_strict_result.output
    )


def _cli_runner():
    from typer.testing import CliRunner

    return CliRunner()


def test_finetune_cli_omitted_replay_options_inherit_and_conflicts_preserve_logs(
    tmp_path,
):
    from otuformer.cli.main import app
    from tests.support.downstream import write_downstream_fixture

    fx = write_downstream_fixture(tmp_path / "fx")
    out = tmp_path / "ft"
    runner = _cli_runner()
    command = [
        "finetune",
        "--checkpoint", str(fx["checkpoint"]),
        "--input-images-dir", str(fx["images"]),
        "--train-data", str(fx["train"]),
        "--out-dir", str(out),
        "--max-epochs", "1",
        "--batch-size", "2",
        "--num-workers", "0",
        "--device", "cpu",
        "--cpus", "1",
        "--seed", "7",
        "--save-every-epochs", "1",
        "--disable-embedding-metrics",
        "--deterministic",
    ]
    first = runner.invoke(app, command)
    assert first.exit_code == 0, (first.output, first.exception)
    log = out / "logs" / "finetune.log"
    assert log.is_file()
    resume_base = [
        "finetune",
        "--resume", str(out / "finetune_latest.pth"),
        "--input-images-dir", str(fx["images"]),
        "--train-data", str(fx["train"]),
        "--out-dir", str(out),
        "--max-epochs", "2",
        "--save-every-epochs", "1",
        "--disable-embedding-metrics",
    ]
    resumed = runner.invoke(app, resume_base)
    assert resumed.exit_code == 0, (resumed.output, resumed.exception)
    latest = _load(out / "finetune_latest.pth")
    assert latest["config"]["reproducibility"]["deterministic"] is True
    assert latest["config"]["reproducibility"]["seed"] == 7
    assert latest["config"]["reproducibility"]["num_workers"] == 0

    before = log.read_bytes()
    conflict = runner.invoke(
        app,
        resume_base
        + ["--max-epochs", "3", "--num-workers", "1", "--deterministic"],
    )
    assert conflict.exit_code == 2, (conflict.output, conflict.exception)
    assert log.read_bytes() == before


def _pretrain_cli(tmp_path, out, extra=()):
    return [
        "pretrain",
        "--input-images-dir", str(tmp_path / "images"),
        "--train-data", str(tmp_path / "data.csv"),
        "--out-dir", str(out),
        "--out-dim", "8",
        "--ssl-method", "dino",
        "--dino-prototypes", "11",
        "--dino-centering", "ema",
        "--max-epochs", "1",
        "--save-every-epochs", "1",
        *extra,
    ]


def test_pretrain_cli_omitted_replay_options_inherit_and_conflicts_preserve_logs(
    tmp_path,
):
    from otuformer.cli.main import app
    from tests.training.test_dino_resume import _images

    _images(tmp_path, rows=2)
    out = tmp_path / "out"
    runner = _cli_runner()
    first = runner.invoke(
        app,
        _pretrain_cli(
            tmp_path,
            out,
            [
                "--batch-size", "2",
                "--num-workers", "0",
                "--device", "cpu",
                "--cpus", "1",
                "--seed", "7",
                "--deterministic",
            ],
        ),
    )
    assert first.exit_code == 0, (first.output, first.exception)
    log = out / "logs" / "pretrain.log"
    assert log.is_file()
    resume = _pretrain_cli(
        tmp_path,
        out,
        ["--resume", str(out / "SSL_latest.pth"), "--max-epochs", "2"],
    )
    resumed = runner.invoke(app, resume)
    assert resumed.exit_code == 0, (resumed.output, resumed.exception)
    latest = _load(out / "SSL_latest.pth")
    assert latest["config"]["reproducibility"]["deterministic"] is True
    assert latest["config"]["reproducibility"]["seed"] == 7
    assert latest["config"]["reproducibility"]["num_workers"] == 0

    before = log.read_bytes()
    conflict = runner.invoke(
        app,
        _pretrain_cli(
            tmp_path,
            out,
            [
                "--resume", str(out / "SSL_latest.pth"),
                "--max-epochs", "3",
                "--num-workers", "1",
                "--deterministic",
            ],
        ),
    )
    assert conflict.exit_code == 2, (conflict.output, conflict.exception)
    assert log.read_bytes() == before


def test_classify_cli_omitted_replay_options_inherit_and_conflicts_preserve_logs(
    tmp_path,
):
    from otuformer.cli.main import app
    from tests.support.downstream import write_downstream_fixture

    fx = write_downstream_fixture(tmp_path / "fx")
    out = tmp_path / "cls"
    runner = _cli_runner()
    base = [
        "downstream", "classify", "train",
        "--checkpoint", str(fx["checkpoint"]),
        "--input-images-dir", str(fx["images"]),
        "--train-data", str(fx["train"]),
        "--val-data", str(fx["val"]),
        "--out-dir", str(out),
        "--max-epochs", "1",
        "--batch-size", "2",
        "--num-workers", "0",
        "--device", "cpu",
        "--seed", "7",
        "--save-every-epochs", "1",
        "--deterministic",
    ]
    first = runner.invoke(app, base)
    assert first.exit_code == 0, (first.output, first.exception)
    log = out / "logs" / "downstream-classify-train.log"
    assert log.is_file()
    resume = [
        "downstream", "classify", "train",
        "--checkpoint", str(fx["checkpoint"]),
        "--input-images-dir", str(fx["images"]),
        "--train-data", str(fx["train"]),
        "--val-data", str(fx["val"]),
        "--resume", str(out / "head_latest.pth"),
        "--out-dir", str(out),
        "--max-epochs", "2",
        "--save-every-epochs", "1",
    ]
    resumed = runner.invoke(app, resume)
    assert resumed.exit_code == 0, (resumed.output, resumed.exception)
    latest = _load(out / "head_latest.pth")
    assert latest["fit"]["reproducibility"]["deterministic"] is True
    assert latest["fit"]["reproducibility"]["seed"] == 7
    assert latest["fit"]["reproducibility"]["num_workers"] == 0

    before = log.read_bytes()
    conflict = runner.invoke(
        app,
        resume + ["--max-epochs", "3", "--num-workers", "1", "--deterministic"],
    )
    assert conflict.exit_code == 2, (conflict.output, conflict.exception)
    assert log.read_bytes() == before


def test_segment_and_detect_cli_omitted_replay_options_inherit(tmp_path):
    from otuformer.cli.main import app
    from tests.downstream.detect.cli_helpers import dataset
    from tests.downstream.segment.support.segment_cli import _cache_and_truth

    runner = _cli_runner()
    cache, coco, train, val = _cache_and_truth(tmp_path / "seg-data")
    seg_out = tmp_path / "seg"
    seg_base = [
        "downstream", "segment", "semantic", "train",
        "--spatial-input", str(cache),
        "--train-data", str(train),
        "--val-data", str(val),
        "--coco-instances", str(coco),
        "--categories", "Head",
        "--assume-annotations-complete",
        "--max-epochs", "1",
        "--batch-size", "1",
        "--num-workers", "0",
        "--device", "cpu",
        "--cpus", "1",
        "--seed", "7",
        "--save-every-epochs", "1",
        "--deterministic",
        "--out-dir", str(seg_out),
    ]
    seg_first = runner.invoke(app, seg_base)
    assert seg_first.exit_code == 0, (seg_first.output, seg_first.exception)
    seg_resume = [
        "downstream", "segment", "semantic", "train",
        "--spatial-input", str(cache),
        "--train-data", str(train),
        "--val-data", str(val),
        "--coco-instances", str(coco),
        "--categories", "Head",
        "--assume-annotations-complete",
        "--max-epochs", "2",
        "--save-every-epochs", "1",
        "--resume", str(seg_out / "head_latest.pth"),
        "--out-dir", str(seg_out),
    ]
    seg_resumed = runner.invoke(app, seg_resume)
    assert seg_resumed.exit_code == 0, (seg_resumed.output, seg_resumed.exception)
    seg_snapshot = _load(seg_out / "head_latest.pth")
    assert seg_snapshot["reproducibility"]["deterministic"] is True
    assert seg_snapshot["reproducibility"]["seed"] == 7
    assert seg_snapshot["reproducibility"]["num_workers"] == 0

    seg_log = seg_out / "logs" / "downstream-segment-train.log"
    before = seg_log.read_bytes()
    seg_conflict = runner.invoke(
        app, seg_resume + ["--max-epochs", "3", "--num-workers", "2"]
    )
    assert seg_conflict.exit_code == 2, (seg_conflict.output, seg_conflict.exception)
    assert seg_log.read_bytes() == before

    data = dataset(tmp_path / "det-data")
    det_out = tmp_path / "det"
    det_base = [
        "downstream", "detect", "train",
        "--input-images-dir", str(data["images"]),
        "--train-data", str(data["train_csv"]),
        "--val-data", str(data["val_csv"]),
        "--coco-instances", str(data["coco"]),
        "--checkpoint", str(data["checkpoint"]),
        "--extract-size", "64",
        "--feature-layers", "blocks.0",
        "--one-to-one-queries", "8",
        "--max-epochs", "1",
        "--batch-size", "3",
        "--num-workers", "0",
        "--device", "cpu",
        "--cpus", "1",
        "--seed", "7",
        "--deterministic",
        "--out-dir", str(det_out),
    ]
    det_first = runner.invoke(app, det_base)
    assert det_first.exit_code == 0, (det_first.output, det_first.exception)
    det_resume = [
        "downstream", "detect", "train",
        "--input-images-dir", str(data["images"]),
        "--train-data", str(data["train_csv"]),
        "--val-data", str(data["val_csv"]),
        "--coco-instances", str(data["coco"]),
        "--checkpoint", str(data["checkpoint"]),
        "--extract-size", "64",
        "--feature-layers", "blocks.0",
        "--one-to-one-queries", "8",
        "--max-epochs", "1",
        "--resume", str(det_out / "head_latest.pth"),
        "--out-dir", str(det_out),
    ]
    det_resumed = runner.invoke(app, det_resume)
    assert det_resumed.exit_code == 0, (det_resumed.output, det_resumed.exception)
    det_snapshot = _load(det_out / "head_latest.pth")
    assert det_snapshot["reproducibility"]["deterministic"] is True
    assert det_snapshot["reproducibility"]["seed"] == 7
    assert det_snapshot["reproducibility"]["num_workers"] == 0

    det_log = det_out / "logs" / "downstream-detect-train.log"
    before = det_log.read_bytes()
    det_conflict = runner.invoke(
        app, det_resume + ["--num-workers", "1"]
    )
    assert det_conflict.exit_code == 2, (det_conflict.output, det_conflict.exception)
    assert det_log.read_bytes() == before


def test_pretrain_persistent_workers_only_disabled_for_strict_deterministic(
    tmp_path, monkeypatch
):
    from tests.training.test_dino_resume import _images
    from otuformer.training import pretrain_loop

    original_loader = pretrain_loop.DataLoader
    seen: list[bool] = []

    def recording_loader(*args, **kwargs):
        seen.append(bool(kwargs.get("persistent_workers", False)))
        return original_loader(*args, **kwargs)

    monkeypatch.setattr(pretrain_loop, "DataLoader", recording_loader)
    for name, deterministic, expected in (
        ("ordinary", False, True),
        ("strict", True, False),
    ):
        _images(tmp_path / name, rows=2)
        pretrain_loop.run_pretrain(
            _pretrain_args(
                tmp_path,
                name,
                rows=2,
                max_epochs=1,
                device="cpu",
                num_workers=2,
                deterministic=deterministic,
            )
        )
        assert seen and seen[-1] is expected, (name, seen[-1], expected)


def test_pretrain_multiworker_resume_matches_uninterrupted(tmp_path, monkeypatch):
    import shutil

    from tests.training.test_dino_resume import _images
    from otuformer.training import pretrain_loop

    shared = dict(rows=2, max_epochs=2, device="cpu", num_workers=2, deterministic=True)
    _images(tmp_path / "straight", rows=2)
    pretrain_loop.run_pretrain(_pretrain_args(tmp_path, "straight", **shared))
    reference = _load(tmp_path / "straight" / "out" / "SSL_latest.pth")

    _images(tmp_path / "split", rows=2)
    real_copy = shutil.copy

    def copy_spy(source, destination):
        result = real_copy(source, destination)
        if str(source).endswith("SSL_epoch_0001.pth"):
            raise RuntimeError("stop worker replay")
        return result

    monkeypatch.setattr(shutil, "copy", copy_spy)
    with pytest.raises(RuntimeError, match="stop worker replay"):
        pretrain_loop.run_pretrain(_pretrain_args(tmp_path, "split", **shared))
    monkeypatch.setattr(shutil, "copy", real_copy)
    pretrain_loop.run_pretrain(
        _pretrain_args(
            tmp_path,
            "split",
            **shared,
            resume=str(tmp_path / "split" / "out" / "SSL_latest.pth"),
        )
    )
    resumed = _load(tmp_path / "split" / "out" / "SSL_latest.pth")
    for key in ("student", "teacher", "optimizer", "dino_objective"):
        _tree_equal(reference[key], resumed[key])
    _tree_equal(reference["rng_state"], resumed["rng_state"])
    assert resumed["accepted_updates"] == reference["accepted_updates"]


def test_detect_interrupted_resume_matches_uninterrupted(tmp_path, monkeypatch):
    from otuformer.downstream.detect import training as detect_training
    from tests.downstream.detect.cli_helpers import dataset, invoke, train_args

    data = dataset(tmp_path / "data")
    extra = ["--max-epochs", "2", "--deterministic", "--seed", "7"]
    reference_dir = tmp_path / "straight"
    reference_result = invoke(train_args(data, reference_dir, extra=extra))
    assert reference_result.exit_code == 0, reference_result.output
    reference = _load(reference_dir / "head_latest.pth")

    split_dir = tmp_path / "split"
    real_log = detect_training._log_event

    def interrupted_log(message):
        if "epoch_complete epoch=1/2" in message:
            raise RuntimeError("stop detect replay")
        return real_log(message)

    monkeypatch.setattr(detect_training, "_log_event", interrupted_log)
    first = invoke(train_args(data, split_dir, extra=extra))
    assert first.exit_code != 0
    assert (split_dir / "head_latest.pth").is_file()
    assert (split_dir / "training_pair.json").is_file()
    monkeypatch.setattr(detect_training, "_log_event", real_log)

    resumed_result = invoke(
        train_args(
            data,
            split_dir,
            extra=[*extra, "--resume", str(split_dir / "head_latest.pth")],
        )
    )
    assert resumed_result.exit_code == 0, resumed_result.output
    resumed = _load(split_dir / "head_latest.pth")
    for key in (
        "live_state",
        "live_tuned_state",
        "ema_state",
        "optimizer_state",
        "lr_state",
        "cursor",
        "best_head",
        "sampler_state",
        "rng_state",
        "reproducibility",
    ):
        _tree_equal(_strip_elapsed(reference[key]), _strip_elapsed(resumed[key]))
    _tree_equal(
        _strip_elapsed(reference["history"]), _strip_elapsed(resumed["history"])
    )


def test_classify_preflight_rejects_malformed_device_rng_before_output(tmp_path):
    from otuformer.downstream.classify.operations import prepare
    from tests.downstream.test_classify_training_controls import (
        _checkpoint,
        _dataset,
        _train,
        _values,
    )

    root = tmp_path / "classify"
    root.mkdir()
    checkpoint = _checkpoint(root)
    train_csv, val_csv, images = _dataset(root)
    _train(
        root,
        _values(
            root,
            checkpoint,
            train_csv,
            val_csv,
            images,
            name="base",
            max_epochs=1,
            trainable_blocks=1,
            deterministic=True,
            seed=7,
        ),
        explicit=frozenset({"trainable_blocks"}),
    )
    snapshot_path = root / "base" / "head_latest.pth"
    snapshot = _load(snapshot_path)
    snapshot["fit"]["device_rng"]["cpu"] = torch.zeros(1, dtype=torch.uint8)
    malformed = root / "malformed.pth"
    torch.save(snapshot, malformed)
    out = root / "resume"
    out.mkdir()
    sentinel = out / "sentinel.txt"
    sentinel.write_text("keep")
    values = _values(
        root,
        checkpoint,
        train_csv,
        val_csv,
        images,
        name="resume",
        max_epochs=2,
        trainable_blocks=1,
        resume=str(malformed),
    )
    values["out_dir"] = str(out)
    with pytest.raises(ValueError, match="device RNG state cpu"):
        prepare("train", values, explicit=frozenset({"max_epochs"}))
    assert {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()} == {
        "sentinel.txt": b"keep"
    }


def test_segment_snapshot_rejects_malformed_rng_payloads():
    from otuformer.downstream.segment.model_io import (
        validate_segment_snapshot_payload,
    )
    from tests.downstream.segment.support.segment_formats import (
        make_segment_snapshot,
    )

    snapshot = make_segment_snapshot(run_id="rng-check", epoch=1)
    invalid_torch = {**snapshot, "torch_rng": torch.zeros(1, dtype=torch.uint8)}
    with pytest.raises(ValueError, match="torch_rng"):
        validate_segment_snapshot_payload(invalid_torch)
    invalid_python = {**snapshot, "python_rng": ("bad", (), None)}
    with pytest.raises(ValueError, match="python_rng"):
        validate_segment_snapshot_payload(invalid_python)


def test_pretrain_resume_rejects_malformed_runtime_rng_before_output(tmp_path):
    from tests.training.test_dino_resume import _images
    from otuformer.training import pretrain_loop

    _images(tmp_path / "base", rows=2)
    base = _pretrain_args(tmp_path, "base", rows=2, max_epochs=1, device="cpu")
    pretrain_loop.run_pretrain(base)
    source = tmp_path / "base" / "out"
    broken_dir = _copy_tree(source, tmp_path / "broken")
    broken_latest = broken_dir / "SSL_latest.pth"
    payload = _load(broken_latest)
    payload["rng_state"]["torch"] = torch.zeros(1, dtype=torch.uint8)
    torch.save(payload, broken_latest)
    before = {p: p.read_bytes() for p in broken_dir.rglob("*") if p.is_file()}
    import copy

    args = copy.copy(base)
    args.out_dir = str(broken_dir)
    args.resume = str(broken_latest)
    args.max_epochs = 2
    with pytest.raises(ValueError, match="rng_state"):
        pretrain_loop.run_pretrain(args)
    assert before == {p: p.read_bytes() for p in broken_dir.rglob("*") if p.is_file()}


def test_pretrain_dense_generators_resume_matches_uninterrupted(tmp_path, monkeypatch):
    pytest.importorskip("diffsort")
    import shutil

    from otuformer.training import pretrain_loop
    from otuformer.training.dense_recipe import STATE_KEY
    from tests.training.test_dense_pretrain import _args as _dense_args

    shared = dict(
        max_epochs=2,
        device="cpu",
        batch_size=2,
        num_workers=0,
        coordinate_weight=0.3,
        coordinate_weight_explicit=True,
        dense_query_points=4,
        dense_query_points_explicit=True,
        ranking_weight=0.3,
        ranking_weight_explicit=True,
        ranking_reference_points=8,
        ranking_reference_points_explicit=True,
        deterministic=True,
        seed=7,
    )
    straight = tmp_path / "straight"
    straight.mkdir()
    pretrain_loop.run_pretrain(_dense_args(straight, "run", **shared))
    reference = _load(straight / "run" / "SSL_latest.pth")
    assert STATE_KEY in reference

    split = tmp_path / "split"
    split.mkdir()
    real_copy = shutil.copy

    def copy_spy(source, destination):
        result = real_copy(source, destination)
        if str(source).endswith("SSL_epoch_0001.pth"):
            raise RuntimeError("stop dense replay")
        return result

    monkeypatch.setattr(shutil, "copy", copy_spy)
    with pytest.raises(RuntimeError, match="stop dense replay"):
        pretrain_loop.run_pretrain(_dense_args(split, "run", **shared))
    monkeypatch.setattr(shutil, "copy", real_copy)
    pretrain_loop.run_pretrain(
        _dense_args(
            split,
            "run",
            **shared,
            resume=str(split / "run" / "SSL_latest.pth"),
        )
    )
    resumed = _load(split / "run" / "SSL_latest.pth")
    for key in ("student", "teacher", "optimizer", "rng_state", STATE_KEY):
        _tree_equal(reference[key], resumed[key])
    for key in ("dino_objective", "center"):
        if key in reference:
            _tree_equal(reference[key], resumed[key])
    assert resumed["config"]["reproducibility"] == reference["config"]["reproducibility"]


@pytest.mark.parametrize("report_enabled", [False, True])
def test_pretrain_report_toggle_resume_matches_uninterrupted(
    tmp_path, monkeypatch, report_enabled
):
    import csv
    import shutil

    from tests.training.test_dino_resume import _images
    from otuformer.training import pretrain_loop

    def prepare(root):
        _images(root, rows=4)
        manifest = root / "data.csv"
        with manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image", "label"])
            for index in range(4):
                writer.writerow(
                    [f"{index}.png", "a" if index < 2 else "b"]
                )

    shared = dict(
        rows=4,
        max_epochs=2,
        device="cpu",
        num_workers=0,
        seed=7,
        compute_embedding_metrics=report_enabled,
        metrics_sample_size=100,
    )
    straight = tmp_path / "straight" / "run"
    straight.mkdir(parents=True)
    prepare(straight)
    pretrain_loop.run_pretrain(_pretrain_args(tmp_path / "straight", "run", **shared))
    reference = _load(straight / "out" / "SSL_latest.pth")
    if report_enabled:
        assert (straight / "out" / "logs" / "metrics.pretrain.csv").is_file()

    split = tmp_path / "split" / "run"
    split.mkdir(parents=True)
    prepare(split)
    real_copy = shutil.copy

    def copy_spy(source, destination):
        result = real_copy(source, destination)
        if str(source).endswith("SSL_epoch_0001.pth"):
            raise RuntimeError("stop report replay")
        return result

    monkeypatch.setattr(shutil, "copy", copy_spy)
    with pytest.raises(RuntimeError, match="stop report replay"):
        pretrain_loop.run_pretrain(_pretrain_args(tmp_path / "split", "run", **shared))
    monkeypatch.setattr(shutil, "copy", real_copy)
    pretrain_loop.run_pretrain(
        _pretrain_args(
            tmp_path / "split",
            "run",
            **shared,
            resume=str(split / "out" / "SSL_latest.pth"),
        )
    )
    resumed = _load(split / "out" / "SSL_latest.pth")
    for key in ("student", "teacher", "optimizer", "dino_objective", "rng_state"):
        _tree_equal(reference[key], resumed[key])


def _segment_repro_fixture(tmp_path):
    from tests.downstream.segment.support.segment_head import (
        _FakeSource,
        _training_fixture,
    )
    from otuformer.downstream.segment.head import fit_head
    from otuformer.downstream.segment.inputs import load_supervision

    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    settings = {
        "learning_rate": 0.02,
        "weight_decay": 0.01,
        "max_epochs": 1,
        "seed": 11,
        "batch_size": 1,
        "save_every_epochs": 1,
        "augmentation": "none",
        "long_tail": "none",
        "lr_schedule": "warmup-cosine",
        "warmup_epochs": 1.0,
    }
    base = tmp_path / "base"
    fit_head(
        _FakeSource(),
        train,
        val,
        out_dir=base,
        settings=settings,
        deterministic=False,
    )
    return root, train, val, settings, _load(base / "head_latest.pth")


def test_segment_accelerator_rng_structural_contract(tmp_path):
    from otuformer.downstream.segment.model_io import (
        validate_segment_snapshot_payload,
    )

    _, _, _, _, snapshot = _segment_repro_fixture(tmp_path)
    validated = validate_segment_snapshot_payload(snapshot)
    assert "accelerator_rng" not in validated

    cuda_snapshot = {
        **snapshot,
        "reproducibility": {**snapshot["reproducibility"], "backend": "cuda"},
        "accelerator_rng": {"cuda": [torch.zeros(16, dtype=torch.uint8)]},
    }
    accepted = validate_segment_snapshot_payload(cuda_snapshot)
    assert torch.equal(
        accepted["accelerator_rng"]["cuda"][0],
        torch.zeros(16, dtype=torch.uint8),
    )

    mps_snapshot = {
        **snapshot,
        "reproducibility": {**snapshot["reproducibility"], "backend": "mps"},
        "accelerator_rng": {"mps": torch.zeros(44, dtype=torch.uint8)},
    }
    assert torch.equal(
        validate_segment_snapshot_payload(mps_snapshot)["accelerator_rng"]["mps"],
        torch.zeros(44, dtype=torch.uint8),
    )

    malformed = [
        (
            {
                **{key: value for key, value in snapshot.items() if key != "reproducibility"},
                "accelerator_rng": {"cuda": [torch.zeros(16, dtype=torch.uint8)]},
            },
            "accelerator_rng requires saved reproducibility",
        ),
        (
            {
                **cuda_snapshot,
                "reproducibility": snapshot["reproducibility"],
            },
            "must be omitted",
        ),
        (
            {**cuda_snapshot, "accelerator_rng": {"mps": torch.zeros(16, dtype=torch.uint8)}},
            "exactly the 'cuda'",
        ),
        ({**cuda_snapshot, "accelerator_rng": {"cuda": []}}, "nonempty"),
        (
            {**cuda_snapshot, "accelerator_rng": {"cuda": [torch.zeros(16, dtype=torch.int64)]}},
            "uint8",
        ),
        (
            {**mps_snapshot, "accelerator_rng": {"cuda": [torch.zeros(16, dtype=torch.uint8)]}},
            "exactly the 'mps'",
        ),
        (
            {**mps_snapshot, "accelerator_rng": {"mps": torch.zeros(44, dtype=torch.int64)}},
            "uint8",
        ),
    ]
    for payload, pattern in malformed:
        with pytest.raises(ValueError, match=pattern):
            validate_segment_snapshot_payload(payload)


def test_segment_foreign_backend_snapshot_loads_and_skips_ordinary(
    tmp_path, capsys
):
    from tests.downstream.segment.support.segment_head import _FakeSource
    from otuformer.downstream.segment.head import fit_head
    from otuformer.downstream.segment.model_io import (
        validate_segment_snapshot_payload,
    )

    root, train, val, settings, snapshot = _segment_repro_fixture(tmp_path)
    foreign = {
        **snapshot,
        "reproducibility": {**snapshot["reproducibility"], "backend": "cuda"},
        "accelerator_rng": {"cuda": [torch.zeros(16, dtype=torch.uint8)]},
    }
    validate_segment_snapshot_payload(foreign)
    path = tmp_path / "cuda_slot.pth"
    torch.save(foreign, path)
    out = tmp_path / "foreign-resume"
    out.mkdir()
    sentinel = out / "sentinel.txt"
    sentinel.write_text("keep")
    fit_head(
        _FakeSource(),
        train,
        val,
        out_dir=out,
        settings={**settings, "max_epochs": 2},
        resume=path,
        deterministic=False,
    )
    output = capsys.readouterr().out
    assert "skipping incompatible accelerator RNG state" in output
    assert sentinel.read_text() == "keep"
    resumed = _load(out / "head_latest.pth")
    assert resumed["reproducibility"]["backend"] == "cpu"
    assert "accelerator_rng" not in resumed


def test_segment_accelerator_missing_state_policy(tmp_path, monkeypatch, capsys):
    from otuformer.downstream.segment import head as segment_head

    settings = {
        "seed": 11,
        "deterministic": False,
        "backend": "cuda",
        "torch_version": torch.__version__,
        "batch_size": 1,
        "num_workers": 0,
        "cpu_threads": torch.get_num_threads(),
        "recovery_boundary": "epoch",
    }
    device = torch.device("cuda")
    state = {}
    assert (
        segment_head._resume_accelerator_state(
            state, settings, settings, device, warn=True
        )
        is None
    )
    assert "has no saved accelerator RNG state" in capsys.readouterr().out
    with pytest.raises(ValueError, match="strict replay requires saved accelerator"):
        segment_head._resume_accelerator_state(
            state,
            settings,
            {**settings, "deterministic": True},
            device,
            warn=False,
        )


def test_segment_strict_accelerator_missing_or_malformed_rejects_before_output(
    tmp_path, monkeypatch
):
    from otuformer.downstream.segment.snapshots import resolve_resume_replay_options

    _, _, _, _, snapshot = _segment_repro_fixture(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_rng_state_all",
        lambda: [torch.zeros(8, dtype=torch.uint8)],
    )
    saved = {
        **snapshot["reproducibility"],
        "backend": "cuda",
        "deterministic": True,
    }
    request_base = {
        "trainable_blocks": 1,
        "seed": saved["seed"],
        "batch_size": saved["batch_size"],
        "num_workers": saved["num_workers"],
        "cpus": saved["cpu_threads"],
        "device": "auto",
    }
    for slot, pattern in (
        (None, "strict replay requires saved accelerator RNG state"),
        ({"cuda": [torch.zeros(4, dtype=torch.uint8)]}, "wrong size"),
    ):
        payload = {**snapshot, "reproducibility": saved}
        if slot is not None:
            payload["accelerator_rng"] = slot
        path = tmp_path / f"slot-{pattern.split()[0]}.pth"
        torch.save(payload, path)
        out = tmp_path / f"out-{pattern.split()[0]}"
        out.mkdir()
        sentinel = out / "sentinel.txt"
        sentinel.write_text("keep")
        before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
        with pytest.raises(ValueError, match=pattern):
            resolve_resume_replay_options(
                {"resume": str(path), **request_base}, frozenset()
            )
        assert before == {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}


def test_segment_direct_fit_validates_accelerator_before_model_mutation(
    tmp_path, monkeypatch
):
    from tests.downstream.segment.support.segment_head import _FakeSource
    from otuformer.downstream.segment import features as segment_features
    from otuformer.downstream.segment import head as segment_head

    root, train, val, settings, snapshot = _segment_repro_fixture(tmp_path)
    snapshot["reproducibility"]["backend"] = "cuda"
    snapshot["accelerator_rng"] = {"cuda": [torch.zeros(4, dtype=torch.uint8)]}
    source = _FakeSource()
    source.torch_device = torch.device("cuda")
    source.resume_state = snapshot
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_rng_state_all",
        lambda: [torch.zeros(8, dtype=torch.uint8)],
    )
    monkeypatch.setattr(
        segment_features, "block_names", lambda source: ["blocks.11"]
    )
    calls: list[str] = []
    monkeypatch.setattr(
        segment_head,
        "_make_fit_model",
        lambda *args, **kwargs: calls.append("model"),
    )
    monkeypatch.setattr(
        segment_head,
        "_make_optimizer",
        lambda *args, **kwargs: calls.append("optimizer"),
    )
    out = tmp_path / "direct-malformed"
    out.mkdir()
    sentinel = out / "sentinel.txt"
    sentinel.write_text("keep")
    with pytest.raises(ValueError, match="wrong size"):
        segment_head.fit_head(
            source,
            train,
            val,
            out_dir=out,
            settings={**settings, "trainable_blocks": 1},
            resume=tmp_path / "unused.pth",
            deterministic=False,
        )
    assert calls == []
    assert sentinel.read_text() == "keep"


def _saved_rng_sample():
    import random

    return (
        random.Random(5).getstate(),
        np.random.default_rng(5).bit_generator.state,
        torch.Generator().manual_seed(5).get_state(),
    )


def test_segment_restore_training_rng_transactional_mocked_cuda(monkeypatch):
    import random

    from otuformer.downstream.segment import head as segment_head

    outer_python = random.getstate()
    outer_torch = torch.get_rng_state()
    saved_python, saved_numpy, saved_torch = _saved_rng_sample()
    prior_cuda = [
        torch.full((16,), 3, dtype=torch.uint8),
        torch.full((16,), 4, dtype=torch.uint8),
    ]
    saved_cuda = [
        torch.full((16,), 7, dtype=torch.uint8),
        torch.full((16,), 8, dtype=torch.uint8),
    ]
    live = [item.clone() for item in prior_cuda]
    calls = 0

    def get_all():
        return [item.clone() for item in live]

    def set_all(values):
        nonlocal calls
        calls += 1
        live[0] = values[0].clone()
        if calls == 1:
            raise RuntimeError("partial cuda setter failure")
        live[:] = [item.clone() for item in values]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", get_all)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", set_all)
    numpy_rng = np.random.default_rng()
    try:
        with pytest.raises(RuntimeError, match="partial cuda setter failure"):
            segment_head._restore_training_rng(
                python_state=saved_python,
                numpy_state=saved_numpy,
                torch_state=saved_torch,
                numpy_rng=numpy_rng,
                device=torch.device("cuda"),
                accelerator_state={"cuda": saved_cuda},
            )
        assert calls == 2
        assert torch.equal(live[0], prior_cuda[0])
        assert torch.equal(live[1], prior_cuda[1])
        assert random.getstate() == outer_python
        assert torch.equal(torch.get_rng_state(), outer_torch)

        live[:] = [item.clone() for item in prior_cuda]
        calls = 0
        monkeypatch.setattr(
            torch.cuda,
            "set_rng_state_all",
            lambda values: live.__setitem__(
                slice(None), [item.clone() for item in values]
            ),
        )
        segment_head._restore_training_rng(
            python_state=saved_python,
            numpy_state=saved_numpy,
            torch_state=saved_torch,
            numpy_rng=numpy_rng,
            device=torch.device("cuda"),
            accelerator_state={"cuda": saved_cuda},
        )
        assert random.getstate() == saved_python
        assert numpy_rng.bit_generator.state == saved_numpy
        assert torch.equal(torch.get_rng_state(), saved_torch)
        assert torch.equal(live[0], saved_cuda[0])
        assert torch.equal(live[1], saved_cuda[1])
    finally:
        random.setstate(outer_python)
        torch.set_rng_state(outer_torch)
        torch.mps.set_rng_state(torch.mps.get_rng_state())


def test_segment_restore_training_rng_reports_rollback_failure(monkeypatch):
    import random

    from otuformer.downstream.segment import head as segment_head

    outer_python = random.getstate()
    outer_torch = torch.get_rng_state()
    saved_python, saved_numpy, saved_torch = _saved_rng_sample()
    live = [torch.zeros(16, dtype=torch.uint8)]
    calls = 0

    def get_all():
        return [item.clone() for item in live]

    def set_all(values):
        nonlocal calls
        calls += 1
        if calls >= 1:
            raise RuntimeError(f"cuda setter failure {calls}")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", get_all)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", set_all)
    try:
        with pytest.raises(RuntimeError, match="rollback failed.*cuda setter failure 2"):
            segment_head._restore_training_rng(
                python_state=saved_python,
                numpy_state=saved_numpy,
                torch_state=saved_torch,
                numpy_rng=np.random.default_rng(),
                device=torch.device("cuda"),
                accelerator_state={
                    "cuda": [torch.ones(16, dtype=torch.uint8)]
                },
            )
        assert random.getstate() == outer_python
        assert torch.equal(torch.get_rng_state(), outer_torch)
    finally:
        random.setstate(outer_python)
        torch.set_rng_state(outer_torch)


def test_segment_restore_training_rng_available_mps_not_training_qualification():
    pymps = pytest.importorskip("torch.mps")
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("MPS is unavailable; no accelerator qualification claimed")
    import random

    from otuformer.downstream.segment import head as segment_head

    outer_python = random.getstate()
    outer_torch = torch.get_rng_state()
    outer_mps = torch.mps.get_rng_state().clone()
    saved_python, saved_numpy, saved_torch = _saved_rng_sample()
    numpy_rng = np.random.default_rng()
    try:
        torch.mps.manual_seed(101)
        saved_mps = torch.mps.get_rng_state().clone()
        torch.mps.manual_seed(202)
        assert not torch.equal(torch.mps.get_rng_state(), saved_mps)
        assert torch.equal(segment_head._capture_accelerator_rng(torch.device("mps"))["mps"], torch.mps.get_rng_state())
        segment_head._validate_accelerator_rng_runtime(
            {"mps": saved_mps}, torch.device("mps")
        )
        segment_head._restore_training_rng(
            python_state=saved_python,
            numpy_state=saved_numpy,
            torch_state=saved_torch,
            numpy_rng=numpy_rng,
            device=torch.device("mps"),
            accelerator_state={"mps": saved_mps},
        )
        assert torch.equal(torch.mps.get_rng_state(), saved_mps)
        assert random.getstate() == saved_python
        assert numpy_rng.bit_generator.state == saved_numpy
        assert torch.equal(torch.get_rng_state(), saved_torch)
    finally:
        torch.mps.set_rng_state(outer_mps)
        random.setstate(outer_python)
        torch.set_rng_state(outer_torch)


def test_training_runtime_restores_mps_state_and_next_draw():
    if not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        pytest.skip("MPS is unavailable; runtime MPS restore not claimed")
    import random

    from otuformer.training.runtime import _capture_rng_state, _restore_rng_state

    outer_python = random.getstate()
    outer_torch = torch.get_rng_state()
    outer_mps = torch.mps.get_rng_state().clone()
    try:
        torch.mps.manual_seed(17)
        saved = _capture_rng_state(torch.device("mps"))
        assert "mps" in saved
        first_draw = torch.rand(4, device="mps")
        torch.mps.manual_seed(99)
        assert not torch.equal(torch.mps.get_rng_state(), saved["mps"])
        _restore_rng_state(saved)
        assert torch.equal(torch.mps.get_rng_state(), saved["mps"])
        second_draw = torch.rand(4, device="mps")
        assert torch.equal(first_draw, second_draw)
    finally:
        torch.mps.set_rng_state(outer_mps)
        torch.set_rng_state(outer_torch)
        random.setstate(outer_python)


def test_pretrain_rng_target_matrix_carries_mps_and_filters_foreign():
    from otuformer.training import pretrain_recipe

    if not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        pytest.skip("MPS is unavailable")
    import random

    base = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "mps": torch.mps.get_rng_state().clone(),
    }
    before_mps = torch.mps.get_rng_state().clone()
    on_mps = pretrain_recipe._validate_fifo_rng_state(
        base, target_device=torch.device("mps"), label="mps pretrain"
    )
    assert "mps" in on_mps
    assert torch.equal(torch.mps.get_rng_state(), before_mps)
    on_cpu = pretrain_recipe._validate_fifo_rng_state(
        base, target_device=torch.device("cpu"), label="cpu pretrain"
    )
    assert "mps" not in on_cpu
    with pytest.raises(ValueError, match="malformed rng_state.mps"):
        pretrain_recipe._validate_fifo_rng_state(
            {**base, "mps": torch.zeros(1, dtype=torch.float32)},
            target_device=torch.device("mps"),
            label="mps pretrain",
        )


def test_classify_device_rng_separates_structure_from_target_policy():
    if not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        pytest.skip("MPS is unavailable")
    from otuformer.downstream.classify.head import _restore_device_rng

    cpu_state = torch.get_rng_state().clone()
    other_cpu = torch.Generator().manual_seed(123).get_state()
    torch.set_rng_state(other_cpu)
    try:
        # Ordinary CPU-origin state to an MPS target warns and applies CPU only.
        _restore_device_rng({"cpu": cpu_state}, torch.device("mps"), strict=False)
        assert torch.equal(torch.get_rng_state(), cpu_state)
        torch.set_rng_state(other_cpu)
        with pytest.raises(ValueError, match="missing the MPS generator"):
            _restore_device_rng(
                {"cpu": cpu_state}, torch.device("mps"), strict=True
            )
        assert torch.equal(torch.get_rng_state(), other_cpu)
        with pytest.raises(ValueError, match="wrong size"):
            _restore_device_rng(
                {
                    "cpu": cpu_state,
                    "mps": torch.zeros(1, dtype=torch.uint8),
                },
                torch.device("mps"),
                strict=False,
            )
        assert torch.equal(torch.get_rng_state(), other_cpu)
        # A malformed present stream rejects even for a CPU target.
        with pytest.raises(ValueError, match="uint8"):
            _restore_device_rng(
                {
                    "cpu": cpu_state,
                    "mps": torch.zeros(1, dtype=torch.int64),
                },
                torch.device("cpu"),
                strict=False,
            )
    finally:
        torch.set_rng_state(other_cpu)
        torch.set_rng_state(cpu_state)


def test_classify_prepare_cpu_online_snapshot_to_mps_ordinary_and_strict(
    tmp_path, capsys
):
    if not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        pytest.skip("MPS is unavailable")
    from tests.downstream.test_classify_training_controls import (
        _checkpoint,
        _dataset,
        _train,
        _values,
    )
    from otuformer.downstream.classify.operations import prepare

    root = tmp_path / "classify"
    root.mkdir()
    checkpoint = _checkpoint(root)
    train_csv, val_csv, images = _dataset(root)
    base_values = _values(
        root,
        checkpoint,
        train_csv,
        val_csv,
        images,
        name="base",
        trainable_blocks=1,
        deterministic=False,
        max_epochs=1,
        seed=42,
    )
    _train(
        root,
        base_values,
        explicit=frozenset({"trainable_blocks", "max_epochs"}),
    )
    base = root / "base" / "head_epoch_0001.pth"
    payload = _load(base)
    assert payload["fit"]["reproducibility"]["backend"] == "cpu"
    assert "mps" not in payload["fit"]["device_rng"]

    # A legacy/mixed snapshot whose recorded target is MPS but whose saved
    # device streams are CPU-only: ordinary continuation must warn and continue.
    ordinary_payload = _load(base)
    ordinary_payload["settings"]["device"] = "mps"
    ordinary_path = root / "cpu-stream-mps-target.pth"
    torch.save(ordinary_payload, ordinary_path)
    ordinary = _values(
        root,
        checkpoint,
        train_csv,
        val_csv,
        images,
        name="mps-ordinary",
        trainable_blocks=1,
        deterministic=False,
        max_epochs=2,
        seed=42,
        device="mps",
        resume=str(ordinary_path),
    )
    ordinary["out_dir"] = str(root / "mps-ordinary")
    Path(ordinary["out_dir"]).mkdir()
    prepare(
        "train", ordinary, explicit=frozenset({"device", "max_epochs"})
    )
    output = capsys.readouterr().out
    assert "no MPS generator" in output
    assert "target-device RNG policy" in output

    import copy as _copy

    strict_payload = _copy.deepcopy(ordinary_payload)
    strict_payload["fit"]["reproducibility"] = {
        **strict_payload["fit"]["reproducibility"],
        "deterministic": True,
        "backend": "mps",
    }
    strict_path = root / "strict-cpu-origin.pth"
    torch.save(strict_payload, strict_path)
    strict = _values(
        root,
        checkpoint,
        train_csv,
        val_csv,
        images,
        name="mps-strict",
        trainable_blocks=1,
        deterministic=True,
        max_epochs=2,
        seed=42,
        device="mps",
        resume=str(strict_path),
    )
    strict["out_dir"] = str(root / "mps-strict")
    Path(strict["out_dir"]).mkdir()
    strict_files = {
        p: p.read_bytes() for p in Path(strict["out_dir"]).rglob("*") if p.is_file()
    }
    capsys.readouterr()
    with pytest.raises(ValueError, match="missing the MPS generator"):
        prepare("train", strict, explicit=frozenset({"device", "max_epochs"}))
    assert strict_files == {
        p: p.read_bytes() for p in Path(strict["out_dir"]).rglob("*") if p.is_file()
    }

    invalid_payload = _copy.deepcopy(ordinary_payload)
    invalid_payload["fit"]["device_rng"]["mps"] = torch.zeros(1, dtype=torch.uint8)
    invalid_path = root / "invalid-mps.pth"
    torch.save(invalid_payload, invalid_path)
    invalid = _values(
        root,
        checkpoint,
        train_csv,
        val_csv,
        images,
        name="mps-invalid",
        trainable_blocks=1,
        deterministic=False,
        max_epochs=2,
        seed=42,
        device="mps",
        resume=str(invalid_path),
    )
    invalid["out_dir"] = str(root / "mps-invalid")
    Path(invalid["out_dir"]).mkdir()
    with pytest.raises(ValueError, match="wrong size"):
        prepare("train", invalid, explicit=frozenset({"device", "max_epochs"}))


def _same_numpy_state(left, right):
    return (
        left[0] == right[0]
        and np.array_equal(left[1], right[1])
        and left[2:] == right[2:]
    )


def test_pretrain_finetune_foreign_mps_to_unavailable_cpu_host(monkeypatch):
    if not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        pytest.skip("MPS is unavailable; cannot capture real MPS bytes")
    import random

    from otuformer.training.finetune_loop import resolve_finetune_resume_options
    from otuformer.training.pretrain_loop import resolve_pretrain_resume_options
    from otuformer.training.pretrain_recipe import _verify_restorable_rng_state
    from otuformer.training.runtime import _restore_rng_state
    from otuformer.utils.reproducibility import (
        capture_rng_state,
        loader_generator,
        make_reproducibility_settings,
        restore_rng_state,
    )

    outer_python = random.getstate()
    outer_torch = torch.get_rng_state()
    outer_mps = torch.mps.get_rng_state().clone()
    torch.mps.manual_seed(31)
    rng_state = capture_rng_state(torch.device("mps"))
    assert "mps" in rng_state
    rng_state["loader"] = loader_generator(7).get_state().clone()
    settings = make_reproducibility_settings(
        seed=7,
        deterministic=False,
        backend="mps",
        batch_size=2,
        num_workers=0,
        cpu_threads=torch.get_num_threads(),
    )
    requested = {
        "seed": 7,
        "deterministic": False,
        "batch_size": 2,
        "num_workers": 0,
        "device": "cpu",
        "cpu_threads": torch.get_num_threads(),
    }
    pretrain_ckpt = {
        "config": {"reproducibility": settings},
        "rng_state": rng_state,
    }
    finetune_ckpt = {
        "config": {"reproducibility": settings},
        "loader_rng_state": rng_state["loader"],
        "rng_state": {
            key: rng_state[key]
            for key in ("python", "numpy", "torch", "mps")
        },
    }
    # Turn the host into a CPU-only target after capturing real MPS bytes.
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.get_rng_state().clone()
    mps_before = torch.mps.get_rng_state().clone()
    try:
        effective, loader = resolve_pretrain_resume_options(
            pretrain_ckpt, requested=requested, explicit={"device"}
        )
        assert effective["backend"] == "cpu"
        assert torch.is_tensor(loader)
        effective_ft, loader_ft, filtered_ft = resolve_finetune_resume_options(
            finetune_ckpt, requested=requested, explicit={"device"}
        )
        assert effective_ft["backend"] == "cpu"
        assert torch.is_tensor(loader_ft)
        assert filtered_ft is not None and "mps" not in filtered_ft
        assert random.getstate() == python_before
        assert _same_numpy_state(np.random.get_state(), numpy_before)
        assert torch.equal(torch.get_rng_state(), torch_before)
        assert torch.equal(torch.mps.get_rng_state(), mps_before)

        filtered_pretrain = _verify_restorable_rng_state(
            pretrain_ckpt,
            label="pretrain resume",
            target_device=torch.device("cpu"),
        )
        assert "mps" not in filtered_pretrain
        restore_rng_state(filtered_ft)
        assert random.getstate() == rng_state["python"]
        assert _same_numpy_state(np.random.get_state(), rng_state["numpy"])
        assert torch.equal(torch.get_rng_state(), rng_state["torch"])
        assert torch.equal(torch.mps.get_rng_state(), mps_before)
        _restore_rng_state(filtered_pretrain)
        assert random.getstate() == rng_state["python"]
        assert torch.equal(torch.get_rng_state(), rng_state["torch"])
        assert torch.equal(torch.mps.get_rng_state(), mps_before)
    finally:
        torch.mps.set_rng_state(outer_mps)
        torch.set_rng_state(outer_torch)
        random.setstate(outer_python)


def test_pretrain_finetune_ordinary_cpu_origin_to_mps_target_allowed():
    if not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        pytest.skip("MPS is unavailable; cannot exercise MPS target policy")
    import random

    from otuformer.training.finetune_loop import resolve_finetune_resume_options
    from otuformer.training.pretrain_loop import resolve_pretrain_resume_options
    from otuformer.utils.reproducibility import (
        capture_rng_state,
        loader_generator,
        make_reproducibility_settings,
    )

    outer_python = random.getstate()
    outer_torch = torch.get_rng_state()
    outer_mps = torch.mps.get_rng_state().clone()
    try:
        rng_state = capture_rng_state()
        assert "mps" not in rng_state
        rng_state["loader"] = loader_generator(7).get_state().clone()
        settings = make_reproducibility_settings(
            seed=7,
            deterministic=False,
            backend="cpu",
            batch_size=2,
            num_workers=0,
            cpu_threads=torch.get_num_threads(),
        )
        requested = {
            "seed": 7,
            "deterministic": False,
            "batch_size": 2,
            "num_workers": 0,
            "device": "mps",
            "cpu_threads": torch.get_num_threads(),
        }
        pretrain_ckpt = {
            "config": {"reproducibility": settings},
            "rng_state": rng_state,
        }
        finetune_ckpt = {
            "config": {"reproducibility": settings},
            "loader_rng_state": rng_state["loader"],
            "rng_state": {
                key: rng_state[key] for key in ("python", "numpy", "torch")
            },
        }
        effective, _ = resolve_pretrain_resume_options(
            pretrain_ckpt, requested=requested, explicit={"device"}
        )
        assert effective["backend"] == "mps"
        effective_ft, _, filtered_ft = resolve_finetune_resume_options(
            finetune_ckpt, requested=requested, explicit={"device"}
        )
        assert effective_ft["backend"] == "mps"
        assert filtered_ft is not None
        assert "mps" not in filtered_ft
    finally:
        torch.mps.set_rng_state(outer_mps)
        torch.set_rng_state(outer_torch)
        random.setstate(outer_python)
