"""Pretrain LR controls: constant mode touches only the student LR array."""

from __future__ import annotations

import argparse

import numpy as np
import pytest

from otuformer.training.pretrain_recipe import (
    _build_pretrain_schedules,
    _build_teacher_temp_schedule,
    preflight_pretrain_lr_controls,
    resolve_pretrain_lr_schedule,
)
from otuformer.training.step_schedule import cosine_schedule


def _args(**overrides):
    values = dict(
        max_epochs=2,
        lr=0.001,
        warmup_epochs=3,
        warmup_epochs_explicit=False,
        lr_schedule="warmup-cosine",
        lr_schedule_explicit=False,
        teacher_momentum=0.995,
        teacher_momentum_end=0.999,
        teacher_temp_start=0.08,
        teacher_temp_end=0.11,
        teacher_temp_warmup_ratio=0.7,
        student_temp=0.1,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def _build(args, schedule_state=None, *, steps_per_epoch=4, global_step=0, completed=0,
           original_max_epochs=None):
    return _build_pretrain_schedules(
        args,
        schedule_state,
        steps_per_epoch=steps_per_epoch,
        global_step=global_step,
        completed_epochs=completed,
        original_max_epochs=original_max_epochs,
    )


def test_default_warmup_cosine_is_unchanged():
    lr, momentum, student_temp, teacher_temp, metadata = _build(_args())
    np.testing.assert_array_equal(
        lr,
        cosine_schedule(0.001, 0.00001, 2, 4, warmup_epochs=3, start_warmup_value=0.0001),
    )
    np.testing.assert_array_equal(
        momentum, cosine_schedule(0.995, 0.999, 2, 4)
    )
    np.testing.assert_array_equal(
        teacher_temp,
        _build_teacher_temp_schedule(8, 0.08, 0.11, 0.7),
    )
    np.testing.assert_array_equal(student_temp, np.full(8, 0.1, dtype=np.float32))
    assert metadata["version"] == 1
    assert metadata["lr_schedule"] == "warmup-cosine"
    # Warmup longer than the plan is clamped to the planned horizon; the LR
    # array itself is unchanged because the kernel already caps its warmup.
    assert metadata["warmup_steps"] == 8
    assert metadata["final_lr"] == pytest.approx(0.00001)
    # Historical field set is retained; only the two identity fields are new.
    assert set(metadata) == {
        "version", "lr_schedule", "original_max_epochs", "total_steps",
        "steps_per_epoch", "warmup_steps", "last_lr", "final_lr",
    }


def test_constant_changes_only_lr():
    cosine = _build(_args(lr_schedule="warmup-cosine"))
    constant = _build(_args(lr_schedule="constant"))
    lr, momentum, student_temp, teacher_temp, metadata = constant
    assert np.all(lr == np.float32(0.001))
    for index in (1, 2, 3):
        np.testing.assert_array_equal(constant[index], cosine[index])
    assert metadata["lr_schedule"] == "constant"
    assert metadata["version"] == 1
    assert metadata["warmup_steps"] == 0
    assert metadata["final_lr"] == pytest.approx(0.001)
    assert metadata["total_steps"] == cosine[4]["total_steps"]


def test_constant_omitted_warmup_does_not_use_default_three():
    # The CLI default is 3 epochs; an omitted option is not an explicit request.
    lr, _, _, _, metadata = _build(
        _args(lr_schedule="constant", warmup_epochs=3, warmup_epochs_explicit=False)
    )
    assert metadata["warmup_steps"] == 0
    assert np.all(lr == np.float32(0.001))
    assert resolve_pretrain_lr_schedule(
        None,
        requested="constant",
        requested_explicit=True,
        warmup_epochs=3,
        warmup_explicit=False,
    ) == "constant"


def test_explicit_warmup_with_constant_fails_before_output(tmp_path):
    with pytest.raises(ValueError, match="warmup"):
        _build(
            _args(lr_schedule="constant", warmup_epochs=1, warmup_epochs_explicit=True)
        )
    with pytest.raises(ValueError, match="warmup"):
        preflight_pretrain_lr_controls(
            _args(lr_schedule="constant", warmup_epochs=1, warmup_epochs_explicit=True),
            None,
        )

    from typer.testing import CliRunner

    from otuformer.cli.main import app

    out_dir = tmp_path / "pretrain_out"
    result = CliRunner().invoke(
        app,
        [
            "pretrain",
            "--train-data", str(tmp_path / "images.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir),
            "--lr-schedule", "constant",
            "--warmup-epochs", "1",
        ],
    )
    assert result.exit_code != 0
    assert "warmup" in result.output.lower()
    assert not out_dir.exists()


LEGACY = {
    "original_max_epochs": 2,
    "total_steps": 8,
    "steps_per_epoch": 4,
    "warmup_steps": 4,
    "last_lr": 0.001,
    "final_lr": 0.00001,
}


def test_legacy_schedule_resume_and_extension_unchanged():
    lr, momentum, student_temp, teacher_temp, metadata = _build(_args(), dict(LEGACY))
    np.testing.assert_array_equal(
        lr,
        cosine_schedule(0.001, 0.00001, 2, 4, warmup_epochs=1.0, start_warmup_value=0.0001),
    )
    np.testing.assert_array_equal(momentum, cosine_schedule(0.995, 0.999, 2, 4))
    np.testing.assert_array_equal(
        teacher_temp, _build_teacher_temp_schedule(8, 0.08, 0.11, 0.7)
    )
    assert metadata["version"] == 1
    assert metadata["lr_schedule"] == "warmup-cosine"
    for key, value in LEGACY.items():
        assert metadata[key] == value

    lr, momentum, student_temp, teacher_temp, metadata = _build(
        _args(max_epochs=4),
        dict(LEGACY),
        global_step=8,
        completed=2,
        original_max_epochs=2,
    )
    extension = cosine_schedule(0.001, 0.00001, 1, 8)
    np.testing.assert_array_equal(
        lr.astype(np.float32),
        np.concatenate([np.full(8, 0.001, dtype=np.float32), extension]),
    )
    assert metadata["total_steps"] == 16
    assert metadata["lr_schedule"] == "warmup-cosine"
    np.testing.assert_array_equal(momentum, np.full(16, 0.999, dtype=np.float32))


def test_unknown_or_conflicting_schedule_fails_before_restore():
    bad_version = dict(LEGACY, version=2, lr_schedule="warmup-cosine")
    with pytest.raises(ValueError, match="version"):
        _build(_args(), bad_version)

    unknown_mode = dict(LEGACY, version=1, lr_schedule="exponential")
    with pytest.raises(ValueError, match="schedule"):
        _build(_args(), unknown_mode)

    contradictory = dict(LEGACY, version=1, lr_schedule="constant")
    with pytest.raises(ValueError, match="constant"):
        _build(_args(), contradictory)

    constant = dict(
        LEGACY, version=1, lr_schedule="constant", warmup_steps=0,
        final_lr=0.001, last_lr=0.001,
    )
    lr, *_ = _build(_args(), constant)
    assert np.all(lr == np.float32(0.001))
    with pytest.raises(ValueError, match="new run"):
        _build(_args(lr_schedule="warmup-cosine", lr_schedule_explicit=True), constant)

    with pytest.raises(ValueError, match="lr-schedule"):
        _build(_args(lr_schedule="exponential"))


def test_fractional_warmup_uses_floored_updates():
    lr, _, _, _, metadata = _build(
        _args(warmup_epochs=0.5, warmup_epochs_explicit=True), steps_per_epoch=4
    )
    np.testing.assert_array_equal(
        lr,
        cosine_schedule(0.001, 0.00001, 2, 4, warmup_epochs=0.5, start_warmup_value=0.0001),
    )
    assert metadata["warmup_steps"] == 2
    # An integer request still means exactly the same warmup updates.
    integer_lr, _, _, _, integer_metadata = _build(
        _args(warmup_epochs=1, warmup_epochs_explicit=True), steps_per_epoch=4
    )
    assert integer_metadata["warmup_steps"] == 4
    np.testing.assert_array_equal(
        integer_lr,
        cosine_schedule(0.001, 0.00001, 2, 4, warmup_epochs=1, start_warmup_value=0.0001),
    )


def test_tiny_fraction_may_warm_up_for_zero_updates():
    lr, _, _, _, metadata = _build(
        _args(warmup_epochs=0.1, warmup_epochs_explicit=True), steps_per_epoch=4
    )
    assert metadata["warmup_steps"] == 0
    np.testing.assert_array_equal(
        lr,
        cosine_schedule(0.001, 0.00001, 2, 4, warmup_epochs=0.0, start_warmup_value=0.0001),
    )


def test_fractional_warmup_resume_keeps_the_saved_steps():
    # A saved fractional warmup is replayed through its recorded update count,
    # never recomputed from today's option default.
    legacy = dict(LEGACY, warmup_steps=2, total_steps=8, steps_per_epoch=4, max_epochs=2)
    lr, _, _, _, metadata = _build(_args(warmup_epochs=3), legacy, steps_per_epoch=4)
    expected = cosine_schedule(
        0.001, 0.00001, 2, 4, warmup_epochs=0.5, start_warmup_value=0.0001
    )
    np.testing.assert_array_equal(lr, expected)
    assert metadata["warmup_steps"] == 2


def test_warmup_rejects_nonfinite_negative_and_boolean_values():
    for value in (float("nan"), float("inf"), -0.5, True):
        with pytest.raises(ValueError, match="warmup-epochs"):
            _build(_args(warmup_epochs=value))
    with pytest.raises(ValueError, match="warmup-epochs"):
        preflight_pretrain_lr_controls(_args(warmup_epochs=float("nan")), None)


def test_cli_accepts_fractional_warmup_and_rejects_nonfinite(tmp_path):
    from typer.testing import CliRunner

    from otuformer.cli.main import app

    runner = CliRunner()
    base = [
        "pretrain",
        "--train-data", str(tmp_path / "images.csv"),
        "--input-images-dir", str(tmp_path),
        "--out-dir", str(tmp_path / "out"),
    ]
    # 0.5 is a valid count; this invocation is rejected only by the constant
    # conflict, not by the value itself.
    result = runner.invoke(app, [*base, "--lr-schedule", "constant", "--warmup-epochs", "0.5"])
    assert result.exit_code != 0
    assert "cannot be combined" in result.output
    assert not (tmp_path / "out").exists()

    result = runner.invoke(app, [*base, "--warmup-epochs", "nan"])
    assert result.exit_code != 0
    assert "finite" in result.output
    assert not (tmp_path / "out").exists()
