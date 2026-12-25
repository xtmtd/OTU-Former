"""Segment logs use sibling command replay and readable settings conventions."""

import json
import re
import shlex

from tests.downstream.segment.support.segment_cli import _cache_and_truth, _invoke


def test_epoch_console_is_compact_and_clears_active_progress(tmp_path, monkeypatch, capsys):
    from contextlib import contextmanager
    from tqdm import tqdm
    from otuformer.downstream.segment.runtime import _log_run

    calls = []

    @contextmanager
    def cleared(**kwargs):
        calls.append(kwargs)
        yield

    monkeypatch.setattr(tqdm, "external_write_mode", cleared)
    _log_run(tmp_path, "train", {"status": "epoch_complete", "epoch": 2, "lr": 0.001,
                               "ce": 0.2, "dice": 0.3, "total": 0.5,
                               "foreground_miou": 0.6, "aug_fallback_rate": 0.1,
                               "aug_crop_sides": [100, 200], "eligible_class_pixels": [10, 20]})
    output = capsys.readouterr().out
    assert "epoch_complete" in output and "epoch=2" in output and "foreground_miou=0.6" in output
    assert "aug_" not in output and "eligible_class_pixels" not in output
    assert calls  # Uses tqdm's clear/write/redraw boundary, not a raw print over its bar.


def test_epoch_summary_record_uses_shared_renderer(tmp_path, capsys):
    from otuformer.downstream.segment.runtime import _log_run
    from otuformer.training.epoch_reporting import EpochSummary

    summary = EpochSummary(
        "Segment", 2, 3, 4, 0.5, {"ce": 0.2, "dice": 0.3},
        {"foreground_miou": 0.6, "foreground_mdice": 0.62,
         "foreground_boundary_iou": 0.4},
        "miou", 0.6, 2, 0.6, {"head": 0.001}, 1.25,
    )
    _log_run(tmp_path, "train", {"status": "epoch_complete", "summary": summary})
    output = capsys.readouterr().out.strip()
    expected = (
        "[Info] Segment train: epoch_complete epoch=2/3 update=4 loss=0.5 "
        "ce=0.2 dice=0.3 foreground_miou=0.6 foreground_mdice=0.62 "
        "foreground_boundary_iou=0.4 monitor=miou monitor_value=0.6 "
        "best_epoch=2 best_value=0.6 head_lr=0.001 elapsed=1.25s"
    )
    assert expected in output


def test_all_segment_cli_logs_have_replayable_commands_and_plain_settings(tmp_path):
    cache, coco, train, val = _cache_and_truth(tmp_path)
    root = tmp_path / "output with spaces"
    base = ["downstream", "segment"]
    invocations = [
        ("discovery", ["discover", "--spatial-input", str(cache), "--save-masked-image", "binary"]),
        ("fit", ["semantic", "train", "--spatial-input", str(cache), "--train-data", str(train),
                 "--val-data", str(val), "--coco-instances", str(coco), "--categories", "Head",
                 "--assume-annotations-complete", "--max-epochs", "1", "--batch-size", "1"]),
        ("prediction", ["semantic", "predict", "--head", str(root / "fit/head.pth"), "--spatial-input", str(cache), "--refine-boundaries", "none"]),
        ("evaluation", ["semantic", "evaluate", "--predictions", str(root / "prediction"),
                        "--truth-data", str(val), "--coco-instances", str(coco), "--assume-annotations-complete"]),
    ]
    for name, args in invocations:
        operation = {"discovery": "discover", "fit": "train", "prediction": "predict", "evaluation": "evaluate"}[name]
        argv = [*base, *args, "--out-dir", str(root / name), "--cpus", "1"]
        result = _invoke(argv)
        assert result.exit_code == 0, result.output
        content = (root / name / "logs" / f"downstream-segment-{operation}.log").read_text()
        assert content.count("Command: ") == 1
        command = next(line.split("Command: ", 1)[1] for line in content.splitlines() if "Command: " in line)
        tokens = shlex.split(command)
        assert tokens[:len(base) + (2 if args[0] == "semantic" else 1) + 1] == ["otuformer", *base, *args[:2 if args[0] == "semantic" else 1]]
        assert tokens[tokens.index("--out-dir") + 1] == str(root / name)
        assert "--overwrite" not in tokens
        if "--assume-annotations-complete" in argv:
            assert "--assume-annotations-complete" in tokens
            assert "--annotations-complete" not in tokens
        assert "Requested settings:" in content and "Effective settings:" in content
        # Canonical block form: title line alone, JSON starting on the next line.
        assert "Requested settings: {" not in content
        assert "Effective settings: {" not in content
        plain = re.sub(r"(?m)^\[\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}\] ", "", content)
        requested = json.loads(plain.split("Requested settings:\n", 1)[1].split("Effective settings:", 1)[0])
        assert requested["out_dir"] == str(root / name)
        assert "overwrite" not in requested
        assert '"out_dir": "' in content
        assert "PosixPath(" not in content and "WindowsPath(" not in content
        assert "[Saved]" in content and "[Info]" in content
        assert "\x1b" not in content and "\r" not in content
        if name == "fit":
            assert "epoch_complete" in content and "start_epoch" in content

    offline = root / "offline discovery"
    evaluated = _invoke([*base, "discover", "--predictions", str(root / "discovery"),
        "--truth-data", str(val), "--coco-instances", str(coco), "--categories", "Head",
        "--out-dir", str(offline), "--cpus", "1"])
    assert evaluated.exit_code == 0, evaluated.output
    offline_log = (offline / "logs" / "downstream-segment-discover.log").read_text()
    offline_command = next(line.split("Command: ", 1)[1] for line in offline_log.splitlines() if "Command: " in line)
    offline_tokens = shlex.split(offline_command)
    assert offline_tokens[:4] == ["otuformer", "downstream", "segment", "discover"]
    assert offline_tokens[offline_tokens.index("--predictions") + 1] == str(root / "discovery")
    assert "PosixPath(" not in offline_log and "foreground_miou" in offline_log

    # Resume appends a distinct command, preserving the original invocation.
    resumed = _invoke([*base, "semantic", "train", "--spatial-input", str(cache),
        "--train-data", str(train), "--val-data", str(val), "--coco-instances", str(coco),
        "--categories", "Head", "--assume-annotations-complete", "--max-epochs", "2", "--batch-size", "1", "--cpus", "1",
        "--resume", str(root / "fit/head_latest.pth"), "--out-dir", str(root / "fit")])
    assert resumed.exit_code == 0, resumed.output
    content = (root / "fit" / "logs" / "downstream-segment-train.log").read_text()
    assert content.count("Command: ") == 2
    assert "[Resume]" in content


def test_direct_runtime_records_do_not_show_python_path_reprs(tmp_path):
    from otuformer.downstream.segment.runtime import run_discover
    cache, *_ = _cache_and_truth(tmp_path)
    out = tmp_path / "direct"
    run_discover({"spatial_input": cache, "out_dir": out, "cpus": 1})
    content = (out / "logs" / "downstream-segment-discover.log").read_text()
    assert "PosixPath(" not in content
    assert "Effective settings:" in content
