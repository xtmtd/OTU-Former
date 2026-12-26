"""Direct-entry replay uses effective runtime settings before any computation."""

from __future__ import annotations

import copy

import torch
import pytest


@pytest.mark.parametrize("entry", ["cli", "direct"])
@pytest.mark.parametrize("corruption", ["instant", "metrics", "migration"])
def test_pretrain_resume_report_preflight_preserves_output(tmp_path, entry, corruption):
    import csv
    from typer.testing import CliRunner
    from otuformer.cli.main import app
    from otuformer.training import pretrain_loop, reporting
    from tests.training.test_dino_resume import _images
    from tests.training.test_reproducible_resume import _pretrain_args

    _images(tmp_path / "source", rows=2)
    args = _pretrain_args(tmp_path, "source", max_epochs=1, device="cpu")
    pretrain_loop.run_pretrain(args)
    out = tmp_path / "source/out"
    if corruption == "migration":
        with (out / "logs/metrics.pretrain.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=reporting._LEGACY_TASK3_PRETRAIN_FIELDS)
            writer.writeheader()
            writer.writerow({"epoch": 1, "monitor": "cannot-drop"})
    else:
        name = "instant_metrics" if corruption == "instant" else "metrics"
        (out / f"logs/{name}.pretrain.csv").write_text("bad,header\n1,2\n")
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    dirs = {p.relative_to(out) for p in out.rglob("*") if p.is_dir()}
    expected = "losslessly" if corruption == "migration" else "schema"
    args.resume = str(out / "SSL_latest.pth")
    args.max_epochs = 2
    if entry == "direct":
        with pytest.raises(ValueError, match=expected):
            pretrain_loop.run_pretrain(args)
    else:
        result = CliRunner().invoke(app, [
            "pretrain", "--resume", args.resume, "--train-data", args.train_data,
            "--input-images-dir", args.input_images_dir, "--out-dir", str(out),
            "--max-epochs", "2", "--device", "cpu", "--num-workers", "0",
        ])
        assert result.exit_code != 0
        assert expected in result.output, result.output
    assert before == {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert dirs == {p.relative_to(out) for p in out.rglob("*") if p.is_dir()}


@pytest.mark.parametrize("accepted", [0, 1, 2])
def test_accepted_updates_may_be_less_than_attempted_iterations(accepted):
    from otuformer.training.pretrain_recipe import _validate_saved_progress_basics

    _validate_saved_progress_basics({"epoch": 0, "iteration": 2, "accepted_updates": accepted}, "Resume")


@pytest.mark.parametrize("entry", ["cli", "direct"])
@pytest.mark.parametrize("accepted", [-1, True, None, 1000])
def test_pretrain_malformed_progress_preserves_output(tmp_path, entry, accepted):
    from typer.testing import CliRunner
    from otuformer.cli.main import app
    from otuformer.training import pretrain_loop
    from tests.training.test_dino_resume import _images
    from tests.training.test_reproducible_resume import _pretrain_args

    _images(tmp_path / "source", rows=2)
    args = _pretrain_args(tmp_path, "source", max_epochs=1, device="cpu")
    pretrain_loop.run_pretrain(args)
    path = tmp_path / "source/out/SSL_latest.pth"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["accepted_updates"] = accepted
    torch.save(payload, path)
    out = path.parent
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    dirs = {p.relative_to(out) for p in out.rglob("*") if p.is_dir()}
    if entry == "direct":
        args.resume = str(path)
        args.max_epochs = 2
        with pytest.raises(ValueError, match="accepted_updates"):
            pretrain_loop.run_pretrain(args)
    else:
        result = CliRunner().invoke(app, [
            "pretrain", "--resume", str(path), "--train-data", args.train_data,
            "--input-images-dir", args.input_images_dir, "--out-dir", str(out),
            "--max-epochs", "2", "--device", "cpu", "--num-workers", "0",
        ])
        assert result.exit_code != 0
        assert "accepted_updates" in result.output, result.output
    assert before == {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert dirs == {p.relative_to(out) for p in out.rglob("*") if p.is_dir()}


def test_pretrain_cli_explicit_defaults_reach_runtime_and_saved_state(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from otuformer.cli.main import app
    from otuformer.training import pretrain_loop
    from tests.training.test_dino_resume import _images
    from tests.training.test_reproducible_resume import _pretrain_args

    old_threads = torch.get_num_threads()
    try:
        _images(tmp_path / "source", rows=2)
        args = _pretrain_args(tmp_path, "source", max_epochs=1, device="cpu", seed=7, cpus=2)
        pretrain_loop.run_pretrain(args)
        observed = []
        real_loader = pretrain_loop.DataLoader

        def loader(*a, **kw):
            observed.append((kw.get("num_workers"), torch.get_num_threads()))
            return real_loader(*a, **kw)

        monkeypatch.setattr(pretrain_loop, "DataLoader", loader)
        result = CliRunner().invoke(app, [
            "pretrain", "--resume", str(tmp_path / "source/out/SSL_latest.pth"),
            "--train-data", args.train_data, "--input-images-dir", args.input_images_dir,
            "--out-dir", str(tmp_path / "source/out"), "--max-epochs", "2",
            "--device", "cpu", "--seed", "42", "--num-workers", "4", "--cpus", "8",
            "--disable-embedding-metrics",
        ])
        assert result.exit_code == 0, result.output
        saved = torch.load(tmp_path / "source/out/SSL_latest.pth", map_location="cpu", weights_only=False)
        repro = saved["config"]["reproducibility"]
        assert (repro["seed"], repro["num_workers"], repro["cpu_threads"]) == (42, 4, 8)
        assert observed and all(item == (4, 8) for item in observed)
    finally:
        torch.set_num_threads(old_threads)


def test_reused_pretrain_namespace_does_not_cache_inferred_explicitness(tmp_path):
    from otuformer.training import pretrain_loop
    from tests.training.test_dino_resume import _images
    from tests.training.test_reproducible_resume import _pretrain_args

    _images(tmp_path / "source", rows=2)
    args = _pretrain_args(tmp_path, "source", max_epochs=1, device="cpu")
    pretrain_loop.run_pretrain(args)
    args.resume = str(tmp_path / "source/out/SSL_latest.pth")
    args.max_epochs = 2
    pretrain_loop.run_pretrain(args)
    args.max_epochs = 3
    args.deterministic = True
    with pytest.raises(ValueError, match="strict replay conflicts.*deterministic"):
        pretrain_loop.run_pretrain(args)


@pytest.mark.parametrize("entry", ["cli", "direct"])
@pytest.mark.parametrize("corruption", ["epoch", "epoch_bool", "iteration", "iteration_negative", "lr_cursor", "completed_target"])
def test_finetune_invalid_progress_rejects_before_output(tmp_path, entry, corruption):
    from typer.testing import CliRunner
    from otuformer.cli.main import app
    from otuformer.training import finetune_loop
    from tests.training.test_finetune_lr_controls import _args, _dataset, _ssl_checkpoint

    ssl = _ssl_checkpoint(tmp_path)
    csv, images = _dataset(tmp_path, ["a", "a", "b", "b"])
    args = _args(tmp_path, "run", ssl, csv, images)
    finetune_loop.run_finetune(args)
    out = tmp_path / "run"
    checkpoint = out / "finetune_latest.pth"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if corruption == "epoch":
        payload["epoch"] = -2
    elif corruption == "epoch_bool":
        payload["epoch"] = True
    elif corruption == "iteration":
        payload["iteration"] = "invalid"
    elif corruption == "iteration_negative":
        payload["iteration"] = -1
    elif corruption == "lr_cursor":
        payload["iteration"] = 0
    torch.save(payload, checkpoint)
    target = 1 if corruption == "completed_target" else 2
    expected = "completed checkpoint epoch" if corruption == "completed_target" else (
        "epoch" if corruption.startswith("epoch") else "iteration")
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    dirs = {p.relative_to(out) for p in out.rglob("*") if p.is_dir()}
    if entry == "direct":
        args.resume = str(checkpoint)
        args.finetune_epochs = target
        with pytest.raises(ValueError, match=expected):
            finetune_loop.run_finetune(args)
    else:
        result = CliRunner().invoke(app, [
            "finetune", "--resume", str(checkpoint), "--train-data", str(csv),
            "--input-images-dir", str(images), "--out-dir", str(out),
            "--max-epochs", str(target), "--device", "cpu", "--num-workers", "0",
        ])
        assert result.exit_code != 0
        assert expected in result.output, result.output
    assert before == {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert dirs == {p.relative_to(out) for p in out.rglob("*") if p.is_dir()}


@pytest.mark.parametrize("progress", [{}, {"epoch": 0}, {"iteration": 2}])
def test_finetune_progress_preserves_missing_legacy_cursors(progress):
    from otuformer.training.finetune_support import validate_finetune_resume_progress

    validate_finetune_resume_progress(progress, 2)


def test_missing_finetune_iteration_with_lr_state_can_save_and_resume_twice(tmp_path):
    from otuformer.training import finetune_loop
    from otuformer.training.finetune_support import validate_finetune_resume_progress
    from tests.training.test_finetune_lr_controls import _args, _dataset, _ssl_checkpoint

    ssl = _ssl_checkpoint(tmp_path)
    csv, images = _dataset(tmp_path, ["a", "a", "b", "b"])
    args = _args(tmp_path, "run", ssl, csv, images)
    finetune_loop.run_finetune(args)
    path = tmp_path / "run/finetune_latest.pth"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["config"]["lr_schedule_state"]["completed_updates"] == 2
    del payload["iteration"]
    torch.save(payload, path)
    args.resume = str(path)
    args.finetune_epochs = 2
    finetune_loop.run_finetune(args)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    validate_finetune_resume_progress(saved, 3)
    assert saved["iteration"] >= saved["config"]["lr_schedule_state"]["completed_updates"] == 4
    args.finetune_epochs = 3
    finetune_loop.run_finetune(args)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert saved["iteration"] >= saved["config"]["lr_schedule_state"]["completed_updates"] == 6


@pytest.mark.parametrize("first_strict", [False, True])
def test_reused_pretrain_namespace_does_not_reuse_inherited_replay_fields(tmp_path, monkeypatch, first_strict):
    from argparse import Namespace
    from otuformer.training import pretrain_loop
    from otuformer.utils.reproducibility import capture_rng_state, loader_generator, make_reproducibility_settings

    checkpoints = []
    for name, seed, strict in (("a", 7, first_strict), ("b", 13, False)):
        rng = capture_rng_state()
        rng["loader"] = loader_generator(seed).get_state()
        path = tmp_path / f"{name}.pth"
        torch.save({"config": {"reproducibility": make_reproducibility_settings(
            seed=seed, deterministic=strict, backend="cpu", batch_size=2,
            num_workers=0, cpu_threads=2)}, "rng_state": rng}, path)
        checkpoints.append(path)
    observed = []
    monkeypatch.setattr(pretrain_loop, "_run_pretrain", lambda args, **kw: observed.append(
        (args.seed, args.deterministic, args.batch_size, args.num_workers, args.cpus)))
    args = Namespace(seed=42, deterministic=False, batch_size=32, num_workers=4,
                     device="auto", cpus=8, out_dir=str(tmp_path / "out"), resume=str(checkpoints[0]))
    pretrain_loop.run_pretrain(args)
    assert (args.seed, args.deterministic, args.batch_size, args.num_workers, args.cpus) == (42, False, 32, 4, 8)
    args.resume = str(checkpoints[1])
    pretrain_loop.run_pretrain(args)
    assert observed == [(7, first_strict, 2, 0, 2), (13, False, 2, 0, 2)]


def test_cpu_strict_resume_allows_incidental_cuda_rng(monkeypatch):
    from otuformer.training.pretrain_loop import resolve_pretrain_resume_options
    from otuformer.utils.reproducibility import (
        capture_rng_state, loader_generator, make_reproducibility_settings,
    )

    settings = make_reproducibility_settings(
        seed=42, deterministic=True, backend="cpu", batch_size=2,
        num_workers=0, cpu_threads=torch.get_num_threads(),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [torch.get_rng_state()])
    rng = capture_rng_state()
    rng["loader"] = loader_generator(42).get_state()
    effective, _ = resolve_pretrain_resume_options(
        {"config": {"reproducibility": settings}, "rng_state": rng},
        requested={**settings, "device": "cpu"}, explicit=set(),
    )
    assert effective["backend"] == "cpu"


@pytest.mark.parametrize("entry", ["cli", "direct"])
@pytest.mark.parametrize("corruption", ["instant", "metrics", "diagnostics", "migration"])
def test_finetune_resume_report_preflight_preserves_output(tmp_path, entry, corruption):
    import csv
    import shutil
    from typer.testing import CliRunner
    from otuformer.cli.main import app
    from tests.training.test_finetune_lr_controls import _args, _dataset, _ssl_checkpoint
    from otuformer.training import finetune_loop, reporting

    ssl = _ssl_checkpoint(tmp_path)
    train_csv, images = _dataset(tmp_path, ["a", "a", "b", "b"])
    finetune_loop.run_finetune(_args(tmp_path, "source", ssl, train_csv, images))
    out = tmp_path / "resume"
    shutil.copytree(tmp_path / "source", out)
    if corruption == "migration":
        with (out / "logs/metrics.finetune.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=reporting._LEGACY_TASK3_FINETUNE_FIELDS)
            writer.writeheader()
            writer.writerow({"epoch": 1, "monitor": "cannot-drop"})
    else:
        name = {"instant": "instant_metrics", "metrics": "metrics",
                "diagnostics": "loss_diagnostics"}[corruption]
        (out / f"logs/{name}.finetune.csv").write_text("bad,header\n1,2\n")
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    directories = {p.relative_to(out) for p in out.rglob("*") if p.is_dir()}
    expected = "losslessly" if corruption == "migration" else "schema"
    if entry == "cli":
        result = CliRunner().invoke(app, [
            "finetune", "--resume", str(out / "finetune_latest.pth"),
            "--train-data", str(train_csv), "--input-images-dir", str(images),
            "--out-dir", str(out), "--finetune-epochs", "2",
            "--device", "cpu", "--num-workers", "0",
        ])
        assert result.exit_code != 0
        assert expected in result.output, result.output
    else:
        with pytest.raises(ValueError, match=expected):
            finetune_loop.run_finetune(_args(
                tmp_path, "resume", ssl, train_csv, images, finetune_epochs=2,
                resume=str(out / "finetune_latest.pth"),
            ))
    assert before == {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert directories == {p.relative_to(out) for p in out.rglob("*") if p.is_dir()}


def test_direct_pretrain_resume_enters_inherited_strict_runtime(tmp_path, monkeypatch):
    from otuformer.training import pretrain_loop
    from tests.training.test_dino_resume import _images
    from tests.training.test_reproducible_resume import _pretrain_args

    _images(tmp_path / "source", rows=2)
    args = _pretrain_args(tmp_path, "source", rows=2, max_epochs=1, device="cpu")
    args.deterministic = True
    pretrain_loop.run_pretrain(args)
    resumed = copy.copy(args)
    resumed.resume = str(tmp_path / "source/out/SSL_latest.pth")
    resumed.max_epochs = 2
    resumed.deterministic = False
    # Omitted API options must inherit even when different from saved values.
    resumed.seed = 42
    resumed.reproducibility_explicit = set()
    real_loader = pretrain_loop.DataLoader
    observed = []

    def loader(*a, **kw):
        observed.append(torch.are_deterministic_algorithms_enabled())
        return real_loader(*a, **kw)

    monkeypatch.setattr(pretrain_loop, "DataLoader", loader)
    pretrain_loop.run_pretrain(resumed)
    assert observed and all(observed)
    assert not torch.are_deterministic_algorithms_enabled()


def test_direct_finetune_resume_enters_inherited_strict_runtime(tmp_path, monkeypatch):
    from otuformer.training import finetune_loop
    from tests.training.test_finetune_lr_controls import _args, _dataset, _ssl_checkpoint

    ssl = _ssl_checkpoint(tmp_path)
    csv, images = _dataset(tmp_path, ["a", "a", "b", "b"])
    finetune_loop.run_finetune(_args(
        tmp_path, "first", ssl, csv, images, finetune_epochs=1, deterministic=True,
    ))
    observed = []
    real_loader = finetune_loop.DataLoader

    def loader(*a, **kw):
        observed.append(torch.are_deterministic_algorithms_enabled())
        return real_loader(*a, **kw)

    monkeypatch.setattr(finetune_loop, "DataLoader", loader)
    finetune_loop.run_finetune(_args(
        tmp_path, "second", ssl, csv, images, finetune_epochs=2,
        resume=str(tmp_path / "first/finetune_latest.pth"),
    ))
    assert observed and all(observed)
    assert not torch.are_deterministic_algorithms_enabled()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pseudo_label_preparation_is_strict_before_encoding(tmp_path, monkeypatch, device):
    from typer.testing import CliRunner
    from otuformer.cli.main import app
    from otuformer.training import finetune_support
    from tests.cli.test_cli_smoke import _write_init_checkpoint

    source = _write_init_checkpoint(tmp_path / "ft.pth")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    observed = []

    def prepare(**kwargs):
        observed.append(torch.are_deterministic_algorithms_enabled())
        raise ValueError("encoding probe reached")

    monkeypatch.setattr(finetune_support, "prepare_pseudo_round", prepare)
    result = CliRunner().invoke(app, [
        "finetune", "--train-data", str(tmp_path / "labels.csv"),
        "--input-images-dir", str(tmp_path), "--out-dir", str(tmp_path / "out"),
        "--pseudo-label-from", str(source), "--device", device, "--deterministic",
    ])
    assert result.exit_code != 0
    if device == "cpu":
        assert observed == [True]
        assert "encoding probe reached" in result.output
    else:
        assert observed == []
        assert "available CUDA" in result.output
    assert not (tmp_path / "out").exists()
    assert not torch.are_deterministic_algorithms_enabled()


@pytest.mark.parametrize("saved_threads,current_threads", [(1, 2), (2, 1)])
def test_classify_strict_resume_rejects_actual_thread_drift(
    tmp_path, saved_threads, current_threads,
):
    from tests.downstream.test_classify_training_controls import (
        _checkpoint, _dataset, _train, _values,
    )

    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(saved_threads)
        checkpoint = _checkpoint(tmp_path)
        csv, val, images = _dataset(tmp_path)
        options = _values(tmp_path, checkpoint, csv, val, images,
                          name="first", max_epochs=1, deterministic=True)
        _train(tmp_path, options, explicit=frozenset({"max_epochs"}))
        torch.set_num_threads(current_threads)
        out = tmp_path / "second"
        out.mkdir()
        (out / "prior.txt").write_text("preserve")
        options.update(out_dir=str(out), max_epochs=2,
                       resume=str(tmp_path / "first/head_latest.pth"))
        before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
        with pytest.raises(ValueError, match="strict replay conflicts.*cpu_threads"):
            _train(tmp_path, options, explicit=frozenset({"max_epochs"}))
        assert before == {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    finally:
        torch.set_num_threads(old_threads)
