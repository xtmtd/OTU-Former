import argparse
import csv
import functools
import inspect
import json
import re
import pytest
import pandas as pd

def _logged_block(text: str, title: str) -> dict:
    """Return the JSON object of the ``title:`` block, timestamps stripped."""
    lines = [re.sub(r"^\[[^\]]*\] ", "", line) for line in text.splitlines()]
    start = next(i for i, line in enumerate(lines) if line == f"{title}:")
    body, depth = [], 0
    for line in lines[start + 1:]:
        body.append(line)
        depth += line.count("{") - line.count("}")
        if depth == 0:
            break
    return json.loads("\n".join(body))
from PIL import Image
import torch
import os
import logging
import types
from pathlib import Path
import typer
from typer.testing import CliRunner

from otuformer.cli import README_URL, docs_url
from otuformer.cli.main import app

from tests.support.docs import TOKEN_RE, all_docs, cn_docs, en_docs
import otuformer.training.finetune_loop as finetune_loop_module
import otuformer.training.dataset as dataset_module
import otuformer.cli.finetune as finetune_module
import otuformer.vision.model as model_module
import otuformer.training.pretrain_loop as pretrain_loop_module
import otuformer.training.pretrain_recipe as pretrain_recipe_module
import otuformer.training.trainer as trainer_module
import otuformer.cli.update as update_module
import otuformer.training.augmentation as augmentation_module
import otuformer.training.finetune_support as finetune_support_module
import otuformer.training.patch_objective as patch_objective_module

runner = CliRunner()


def _docs_corpus(pairs) -> str:
    return "\n".join(text for _, text in pairs)


def _update_section(text: str) -> str:
    """Body of the README Update section, located by its explicit anchor.

    Bounded by the anchor's own level-2 heading and the next level-2 heading, so
    one rule serves both languages and neither the heading text nor a
    translated title is matched.
    """
    lines = text[text.index('<a id="update-command"></a>'):].splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("## "))
    for i in range(start + 1, len(lines)):
        if lines[i].startswith("## "):
            return "\n".join(lines[start + 1:i])
    return "\n".join(lines[start + 1:])


ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


@pytest.fixture(autouse=True)
def _plain_help_rendering(monkeypatch):
    """Render help without ANSI styling, whatever the terminal env says.

    Rich decides colour from FORCE_COLOR/NO_COLOR/TERM when a Console is built,
    so a help assertion could pass locally and fail in CI. The contract under
    test is the wording; colour is terminal presentation, so it is pinned here
    instead of being normalised away differently per environment.
    """
    import rich.console

    real_init = rich.console.Console.__init__

    def init(self, *args, **kwargs):
        kwargs["no_color"] = True
        kwargs["force_terminal"] = False
        kwargs["color_system"] = None
        return real_init(self, *args, **kwargs)

    monkeypatch.setattr(rich.console.Console, "__init__", init)
    for name in ("FORCE_COLOR", "CLICOLOR_FORCE", "PY_COLORS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("TERM", "dumb")


def flat_help(text: str) -> str:
    """Help text that is independent of terminal styling.

    Rich emits ANSI escapes when color is forced, and those escapes sit inside
    words. Stripping them first and box borders second makes the assertion
    depend on wording only.
    """
    plain = ANSI_RE.sub("", text)
    for char in "\u2502\u2500\u256d\u256e\u2570\u256f":
        plain = plain.replace(char, " ")
    return " ".join(plain.split()).lower()


def test_training_help_renders_every_declared_option_exactly_once():
    """Exactly-once coverage over the whole declaration set, not a sample.

    A grouped panel can silently drop or duplicate an option; a sample of five
    flags would not notice. The rendered text is compared against the declared
    Typer options, independent of styling.
    """
    from typer.main import get_command

    for command_name in ("pretrain", "finetune"):
        result = runner.invoke(app, [command_name, "--help"], terminal_width=400)
        assert result.exit_code == 0
        # Canonical spellings only: retained aliases are documented in the
        # manual's alias line and a long list can be truncated in --help.
        declared = [
            parameter.opts[0]
            for parameter in get_command(app).commands[command_name].params
            if parameter.opts
        ]
        assert declared, command_name
        # Count declarations, not every mention: help prose and the usage
        # example also name flags. A declaration line starts a cell with the
        # flag, so the column position is what the panel owns.
        declared_flags = _help_declaration_column(result.output).split("\n")
        for flag in declared:
            # Exact equality, not substring: ``--teacher-momentum`` is a prefix
            # of ``--teacher-momentum-end``.
            assert declared_flags.count(flag) == 1, (command_name, flag)

        # Safety order survives grouping.
        assert (
            declared_flags.index("--out-dir")
            < declared_flags.index("--resume")
            < declared_flags.index("--overwrite")
        )


def _help_declaration_column(text: str) -> str:
    """The option column of a rendered Rich help table, styling stripped.

    Counting every occurrence would also count the usage example and prose that
    names a flag, so this keeps only lines whose first cell is the option.
    """
    plain = ANSI_RE.sub("", text)
    flags = []
    for line in plain.splitlines():
        cell = line.lstrip("\u2502\u2500\u256d\u256e\u2570\u256f ").rstrip("\u2502 ").strip()
        # A declaration puts the flag in its own column, followed by the
        # metavar or description after a gap. Wrapped prose that happens to
        # begin with a flag continues with a single space, so it is skipped;
        # a required option is prefixed by the panel's "*" marker.
        cell = cell.lstrip("* ")
        first = cell.split()[0] if cell.split() else ""
        match = re.match(r"-[\w-]+(?:,-[\w-]+)*", first)
        if not match:
            continue
        if not re.search(r"\s{2,}\S", cell[len(first):]):
            continue
        flags.extend(match.group(0).split(","))
    return "\n".join(flags)


ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def test_help():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "otu-former" in result.output.lower() or "otuformer" in result.output.lower()
    # Documentation conventions 5.1: the root help links the README.
    assert README_URL in "".join(result.output.split())


def _declaration_index(text: str, option: str) -> int:
    """Position of the option's declaration row, ignoring prose mentions.

    Help text may cross-reference another option ("cannot be combined with
    --resume"), so a plain ``rfind`` would report the prose position.
    """
    match = re.search(r"(?m)^[\u2502|]?\s*" + re.escape(option) + r"(?:,|\s{2,})", text)
    return match.start() if match else -1


@pytest.mark.parametrize(
    "command,options",
    [
        ("pretrain", ["--resume", "--overwrite"]),
        ("finetune", ["--resume", "--overwrite"]),
        ("extract", ["--overwrite"]),
        ("cluster", ["--overwrite"]),
        ("annotate", ["--overwrite"]),
        ("diversity", ["--overwrite"]),
        ("cam", ["--overwrite"]),
        ("export", ["--overwrite"]),
    ],
)
def test_help_lists_safety_options_after_out_dir(command, options):
    result = runner.invoke(app, [command, "--help"])

    assert result.exit_code == 0
    # Raw rows keep the option column, so a declaration is distinguishable from
    # prose that mentions the same flag.
    rendered = ANSI_RE.sub("", result.output)
    positions = [_declaration_index(rendered, option) for option in options]
    assert all(position >= 0 for position in positions)
    assert positions == sorted(positions)
    assert positions[-1] > _declaration_index(rendered, "--out-dir")


def test_doctor():
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "Python" in result.output
    assert "torch" in result.output.lower()


@pytest.mark.parametrize(
    "cmd",
    [
        ["pretrain", "--help"],
        ["finetune", "--help"],
        ["extract", "--help"],
        ["cluster", "--help"],
        ["annotate", "--help"],
        ["diversity", "--help"],
        ["cam", "--help"],
        ["export", "--help"],
    ],
)
def test_subcommand_help(cmd):
    result = runner.invoke(app, cmd)
    assert result.exit_code == 0


@pytest.mark.parametrize(
    ("cmd", "expected_flags"),
    [
        ("pretrain", ["--train-data", "--model-name", "--mask-ratio"]),
        ("finetune", ["--checkpoint", "--freeze-ratio", "--loss"]),
        (
            "extract",
            [
                "--checkpoint",
                "--token-mode",
                "--topk-patches",
                "--umap-metric",
                "--disable-umap",
            ],
        ),
        ("cluster", ["--embeddings", "--distance", "--custom-cutoffs"]),
        (
            "annotate",
            [
                "--raw-assignments",
                "--corrections",
                "--embeddings",
                "--support-display-cutoff",
                "--annotate-bar-width",
                "--out-dir",
            ],
        ),
        ("diversity", ["--assignments", "--min-abundance", "--phylo"]),
        ("cam", ["--checkpoint", "--input-images-dir", "--cam-method"]),
        ("export", ["--checkpoint", "--imgsz", "--opset"]),
    ],
)
def test_subcommand_help_includes_key_flags(cmd, expected_flags):
    result = runner.invoke(app, [cmd, "--help"])
    assert result.exit_code == 0
    for flag in expected_flags:
        assert flag in result.output


def test_cluster_help_includes_save_bootstrap_trees_and_detailed_text():
    result = runner.invoke(app, ["cluster", "--help"])
    assert result.exit_code == 0
    assert "save-bootstrap" in result.output
    assert "--support-replicates" in result.output
    assert "--support-mode" in result.output
    assert "subsample" in result.output
    assert "bootstrap" in result.output
    assert "local-k-strategy" in result.output
    assert "adaptive" in result.output
    output = result.output.lower()
    assert "bootstrap" in output
    assert "partition" in output


def test_extract_help_lists_attention_pooling_type_choices():
    result = runner.invoke(app, ["extract", "--help"])
    assert result.exit_code == 0
    assert "--attention-pooling-type" in result.output
    assert "lightweight" in result.output
    assert "multihead" in result.output
    assert "gated" in result.output


def _make_tiny_pretrain_data(tmp_path):
    for i in range(4):
        Image.new("RGB", (224, 224), color=(i * 60, 20, 10)).save(
            tmp_path / f"img_{i}.jpg"
        )
    df = pd.DataFrame({"image": [f"img_{i}.jpg" for i in range(4)]})
    csv_path = tmp_path / "images.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def _make_resume_pretrain_csv(tmp_path, rows=32):
    """Readable training CSV for resume preflight; image files need not exist."""
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({"image": [f"img_{i}.jpg" for i in range(rows)]}).to_csv(
        csv_path, index=False
    )
    return csv_path


def _make_tiny_finetune_data(tmp_path):
    for i in range(4):
        Image.new("RGB", (224, 224), color=(i * 60, 20, 10)).save(
            tmp_path / f"img_{i}.jpg"
        )
    df = pd.DataFrame(
        {
            "image": [f"img_{i}.jpg" for i in range(4)],
            "label": ["classA", "classA", "classB", "classB"],
        }
    )
    csv_path = tmp_path / "labels.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def test_pretrain_runs_one_epoch(tmp_path):
    csv_path = _make_tiny_pretrain_data(tmp_path)
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(csv_path),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out"),
            "--model-name",
            "vit_tiny_patch16_224",
            "--out-dim",
            "64",
            "--max-epochs",
            "1",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--global-crop-size",
            "224",
            "--local-crop-size",
            "96",
            "--local-crops",
            "2",
            "--disable-embedding-metrics",
            "--device",
            "cpu",
        ],
    )
    assert result.exit_code == 0
    assert not (tmp_path / "pretrain_out" / "last.pt").exists()
    assert (tmp_path / "pretrain_out" / "SSL_epoch_0001.pth").exists()
    assert (tmp_path / "pretrain_out" / "SSL_latest.pth").exists()
    assert (
        tmp_path / "pretrain_out" / "logs" / "instant_metrics.pretrain.csv"
    ).exists()
    assert not (tmp_path / "pretrain_out" / "logs" / "metrics_instant.jsonl").exists()
    assert not (tmp_path / "pretrain_out" / "best.pt").exists()
    saved = torch.load(
        tmp_path / "pretrain_out" / "SSL_latest.pth",
        map_location="cpu",
        weights_only=False,
    )
    assert saved["config"]["augmentation_profile"] == "global-barcode"
    assert saved["config"]["augmentation_config"]["profile"] == "global-barcode"
    assert saved["config"]["augmentation_config"]["orientation_policy"] == "sensitive"
    assert "orientation_policy" not in saved["config"]


def test_pretrain_manifest_failure_warns_once_in_terminal_and_log(tmp_path):
    csv_path = _make_tiny_pretrain_data(tmp_path)
    bad = tmp_path / "bad_eval.csv"
    pd.DataFrame({"image": ["missing.png"]}).to_csv(bad, index=False)
    out_dir = tmp_path / "pretrain_manifest_out"

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(csv_path),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir),
            "--model-name", "vit_tiny_patch16_224",
            "--out-dim", "64",
            "--max-epochs", "1",
            "--batch-size", "2",
            "--num-workers", "0",
            "--global-crop-size", "224",
            "--local-crop-size", "96",
            "--local-crops", "2",
            "--visualize-data", str(bad),
            "--device", "cpu",
        ],
    )

    assert result.exit_code == 0, result.output
    log_text = (out_dir / "logs" / "pretrain.log").read_text(encoding="utf-8")
    for text in (result.output, log_text):
        assert "[Phase] evaluation manifest: start" in text
        assert "[Phase] evaluation manifest: done in " in text
        assert text.count("[Warning] Periodic embedding evaluation is disabled") == 1


def test_pretrain_cli_resolves_the_training_selection_once(tmp_path, monkeypatch):
    """Loader-step preflight and dataset construction share one resolution."""
    import otuformer.training.dataset as dataset_module

    _make_resume_pretrain_csv(tmp_path)
    checkpoint = _make_ckpt(tmp_path)
    calls = []
    real_resolve = dataset_module.resolve_dataset_image_paths

    def counting_resolve(*args, **kwargs):
        calls.append(1)
        return real_resolve(*args, **kwargs)

    monkeypatch.setattr(
        dataset_module, "resolve_dataset_image_paths", counting_resolve
    )
    seen = {}

    def spy(args, **kwargs):
        seen["carrier"] = getattr(args, "pretrain_resolved_images", None)

    monkeypatch.setattr(pretrain_loop_module, "run_pretrain", spy)

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--resume", str(checkpoint),
            "--train-data", str(tmp_path / "data.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "once_out"),
            "--out-dim", "64",
            "--device", "cpu",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert seen["carrier"] is not None
    assert len(seen["carrier"].paths) == 32
    assert len(seen["carrier"].refs) == 32


def test_pretrain_runs_one_epoch_without_train_data(tmp_path):
    _make_tiny_pretrain_data(tmp_path)
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out_no_csv"),
            "--model-name",
            "vit_tiny_patch16_224",
            "--out-dim",
            "64",
            "--max-epochs",
            "1",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--global-crop-size",
            "224",
            "--local-crop-size",
            "96",
            "--local-crops",
            "2",
            "--disable-embedding-metrics",
            "--device",
            "cpu",
        ],
    )
    assert result.exit_code == 0
    assert not (tmp_path / "pretrain_out_no_csv" / "last.pt").exists()
    assert (tmp_path / "pretrain_out_no_csv" / "SSL_latest.pth").exists()


@pytest.mark.parametrize("command", ["pretrain", "finetune"])
def test_training_rejects_resume_with_overwrite(tmp_path, command):
    args = [
        command,
        "--resume",
        str(tmp_path / "missing.pth"),
        "--overwrite",
        "--out-dir",
        str(tmp_path / "out"),
        "--input-images-dir",
        str(tmp_path),
        "--train-data",
        str(tmp_path / "data.csv"),
    ]
    result = runner.invoke(app, args)

    assert result.exit_code != 0
    assert "cannot be used together" in result.output


def test_pretrain_resume_allows_existing_output_and_appends_log(tmp_path, monkeypatch):
    _make_resume_pretrain_csv(tmp_path)
    checkpoint = _make_ckpt(tmp_path)
    out_dir = tmp_path / "pretrain_out"
    log_path = out_dir / "logs" / "pretrain.log"
    log_path.parent.mkdir(parents=True)
    log_path.write_text("old run\n", encoding="utf-8")
    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain",
        lambda _args, **kwargs: None,)

    result = runner.invoke(
        app,
        [
            "pretrain", "--resume", str(checkpoint), "--train-data", str(tmp_path / "data.csv"),
            "--input-images-dir", str(tmp_path), "--out-dir", str(out_dir),
            "--out-dim", "64",
        ],
    )

    assert result.exit_code == 0
    assert log_path.read_text(encoding="utf-8").startswith("old run\n")


def test_pretrain_register_tokens_rejects_invalid_value(tmp_path):
    out_dir = tmp_path / "pretrain_out"
    result = runner.invoke(
        app,
        [
            "pretrain", "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir), "--register-tokens", "2",
        ],
    )

    assert result.exit_code != 0
    assert "none, 0, 4" in result.output
    assert not out_dir.exists()


def test_pretrain_register_tokens_none_matches_omission(tmp_path, monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(
        "otuformer.training.pretrain_loop.run_pretrain",
        lambda args, **kwargs: seen.update(vars(args)),
    )

    result = runner.invoke(
        app,
        [
            "pretrain", "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out_none"), "--register-tokens", "none",
        ],
    )

    assert result.exit_code == 0
    assert seen["register_tokens"] is None


def test_pretrain_register_option_provenance_reaches_the_trainer(tmp_path, monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(
        "otuformer.training.pretrain_loop.run_pretrain",
        lambda args, **kwargs: seen.update(vars(args)),
    )
    out_dir = tmp_path / "pretrain_out"

    omitted = runner.invoke(
        app,
        ["pretrain", "--input-images-dir", str(tmp_path), "--out-dir", str(out_dir)],
    )
    assert omitted.exit_code == 0
    assert seen["register_tokens"] is None
    assert seen["model_name_explicit"] is False

    explicit_zero = runner.invoke(
        app,
        [
            "pretrain", "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "pretrain_out_zero"),
            "--register-tokens", "0",
            "--model-name", "vit_tiny_patch16_224",
        ],
    )
    assert explicit_zero.exit_code == 0
    assert seen["register_tokens"] == 0
    assert seen["model_name_explicit"] is True


def test_pretrain_new_run_rejects_an_impossible_register_option_before_overwrite(
    tmp_path, monkeypatch
):
    """--overwrite must not clear an existing output before rejecting the flag."""
    import timm as timm_module
    from timm.models.vision_transformer import VisionTransformer

    def factory(_model_name, **kwargs):
        return VisionTransformer(
            img_size=32, patch_size=16, in_chans=3, embed_dim=16, depth=2,
            num_heads=2, num_classes=0, global_pool="", class_token=False,
            reg_tokens=4, dynamic_img_size=True,
        )

    monkeypatch.setattr(timm_module, "create_model", factory)
    out_dir = tmp_path / "pretrain_out"
    out_dir.mkdir()
    sentinel = out_dir / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain",
        lambda _args, **kwargs: None,)

    result = runner.invoke(
        app,
        [
            "pretrain", "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir), "--overwrite",
            "--model-name", "tiny-gap-reg4",
        ],
    )

    assert result.exit_code != 0
    # Rich wraps the message, so match a substring that survives rendering.
    assert "CLS token" in result.output
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_extract_rejects_an_invalid_patch_count_before_overwrite(tmp_path):
    """--overwrite must not clear an existing output before rejecting a bad size."""
    out_dir = tmp_path / "extract_out"
    out_dir.mkdir()
    sentinel = out_dir / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "extract", "--input-images-dir", str(tmp_path),
            "--checkpoint", str(tmp_path / "missing.pth"),
            "--out-dir", str(out_dir), "--overwrite",
            "--topk-patches", "0",
        ],
    )

    assert result.exit_code != 0
    assert "topk" in result.output.lower() or "top-k" in result.output.lower()
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_pretrain_registered_resume_preflight_preserves_existing_output(tmp_path, monkeypatch):
    from otuformer.vision.model import OTUFormerEncoder

    source = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224", out_dim=8, pretrained=False
    )
    checkpoint = tmp_path / "registered.pth"
    torch.save(
        {
            "model_state_dict": {
                "backbone.reg_token": torch.zeros(
                    1, 4, source.backbone.num_features
                )
            },
            "config": {
                "model_name": "vit_tiny_patch16_224",
                "out_dim": 8,
                "register_tokens": 4,
            },
        },
        checkpoint,
    )
    out_dir = tmp_path / "pretrain_out"
    (out_dir / "logs").mkdir(parents=True)
    sentinel = out_dir / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain",
        lambda _args, **kwargs: None,)

    result = runner.invoke(
        app,
        [
            "pretrain", "--resume", str(checkpoint),
            "--input-images-dir", str(tmp_path), "--out-dir", str(out_dir),
        ],
    )

    assert result.exit_code != 0
    assert "Registered resume requires explicit 'student'" in result.output
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert not (out_dir / "logs" / "pretrain.log").exists()


def test_pretrain_resume_cannot_add_registers_to_a_zero_register_checkpoint(tmp_path):
    checkpoint = _make_ckpt(tmp_path)
    out_dir = tmp_path / "pretrain_out"

    result = runner.invoke(
        app,
        [
            "pretrain", "--resume", str(checkpoint),
            "--input-images-dir", str(tmp_path), "--out-dir", str(out_dir),
            "--register-tokens", "4",
        ],
    )

    assert result.exit_code != 0
    assert "start a new run" in result.output
    assert not out_dir.exists()


def test_finetune_checkpoint_initialization_requires_empty_or_overwrite(tmp_path, monkeypatch):
    checkpoint = _write_init_checkpoint(tmp_path / "pretrained.pth")
    out_dir = tmp_path / "finetune_out"
    out_dir.mkdir()
    stale = out_dir / "stale.txt"
    stale.write_text("stale", encoding="utf-8")
    monkeypatch.setattr("otuformer.training.finetune_loop.run_finetune", lambda _args, **_kw: None)
    args = [
        "finetune", "--checkpoint", str(checkpoint), "--train-data", str(tmp_path / "labels.csv"),
        "--input-images-dir", str(tmp_path), "--out-dir", str(out_dir),
    ]

    rejected = runner.invoke(app, args)
    assert rejected.exit_code != 0
    assert stale.exists()

    overwritten = runner.invoke(app, [*args, "--overwrite"])
    assert overwritten.exit_code == 0
    assert not stale.exists()


def test_finetune_registered_source_preflight_precedes_overwrite(tmp_path, monkeypatch):
    from otuformer.vision.model import OTUFormerEncoder

    source = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224", out_dim=8, pretrained=False
    )
    state = dict(source.state_dict())
    state["backbone.reg_token"] = torch.zeros(1, 3, source.backbone.num_features)
    checkpoint = tmp_path / "broken_register.pth"
    torch.save(
        {
            "model_state_dict": state,
            "config": {
                "model_name": "vit_tiny_patch16_224",
                "out_dim": 8,
                "register_tokens": 4,
            },
        },
        checkpoint,
    )
    out_dir = tmp_path / "finetune_out"
    out_dir.mkdir()
    sentinel = out_dir / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(
        "otuformer.training.finetune_loop.run_finetune", lambda _args, **_kw: None
    )

    result = runner.invoke(
        app,
        [
            "finetune", "--checkpoint", str(checkpoint),
            "--train-data", str(tmp_path / "labels.csv"),
            "--input-images-dir", str(tmp_path), "--out-dir", str(out_dir),
            "--overwrite",
        ],
    )

    assert result.exit_code != 0
    assert "reg_token" in result.output
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_finetune_visualize_images_are_protected_from_overwrite(tmp_path, monkeypatch):
    """The periodic metrics open the visualisation CSV, so its pixels are inputs."""
    checkpoint = _write_init_checkpoint(tmp_path / "pretrained.pth")
    out_dir = tmp_path / "finetune_out"
    out_dir.mkdir()
    Image.new("RGB", (32, 32), (9, 9, 9)).save(out_dir / "validation.png")
    pd.DataFrame(
        {"image": [str(out_dir / "validation.png")], "label": ["a"]}
    ).to_csv(tmp_path / "evaluation.csv", index=False)
    monkeypatch.setattr(
        "otuformer.training.finetune_loop.run_finetune", lambda _args, **_kw: None
    )

    result = runner.invoke(
        app,
        [
            "finetune", "--checkpoint", str(checkpoint),
            "--train-data", str(tmp_path / "labels.csv"),
            "--input-images-dir", str(tmp_path), "--out-dir", str(out_dir),
            "--visualize-data", str(tmp_path / "evaluation.csv"),
            "--overwrite",
        ],
    )

    assert result.exit_code != 0
    assert "--overwrite would clear" in result.output
    assert (out_dir / "validation.png").exists()


def test_readmes_document_update_and_continued_training():
    for corpus in (_docs_corpus(en_docs()), _docs_corpus(cn_docs())):
        assert "otuformer update" in corpus
        assert "--overwrite" in corpus
        assert "--resume" in corpus
        assert "HF_TOKEN" in corpus

    # The inline Update surface must list every option the CLI defines.
    from otuformer.cli import update as update_module

    callback = update_module.app.registered_callback.callback
    expected = set()
    for parameter in inspect.signature(callback).parameters.values():
        expected.update(parameter.default.param_decls or ())
    for name in ("README.md", "README.cn.md"):
        section = _update_section(Path(name).read_text(encoding="utf-8"))
        flags = set(TOKEN_RE.findall(section))
        assert flags == expected, (
            f"{name}: Update section documents {sorted(flags)}, "
            f"expected {sorted(expected)}"
        )


def test_finetune_optimizer_arguments_are_forwarded(monkeypatch, tmp_path):
    seen = {}
    _write_init_checkpoint(tmp_path / "source.pth")

    def fake_run_finetune(args, *, explicit_options=frozenset(), source_checkpoint=None):
        seen.update(vars(args))

    monkeypatch.setattr("otuformer.training.finetune_loop.run_finetune", fake_run_finetune)
    result = runner.invoke(
        app,
        [
            "finetune",
            "--checkpoint", str(tmp_path / "source.pth"),
            "--train-data", str(tmp_path / "labels.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["metric_head_lr"] is None
    assert seen["weight_decay"] == 1e-4

    result = runner.invoke(
        app,
        [
            "finetune",
            "--checkpoint", str(tmp_path / "source.pth"),
            "--train-data", str(tmp_path / "labels.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out-override"),
            "--finetune-lr", "3e-5",
            "--metric-head-lr", "1e-4",
            "--weight-decay", "0.05",
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["finetune_lr"] == 3e-5
    assert seen["metric_head_lr"] == 1e-4
    assert seen["weight_decay"] == 0.05


def test_extract_help_explains_cls_and_task_embedding_use_cases():
    result = runner.invoke(app, ["extract", "--help"])
    assert result.exit_code == 0
    # Rich wraps long help text inside the panel, so compare on collapsed,
    # ANSI-free text: a wrapped phrase is still the documented meaning.
    import re

    # A panel border can also land between two words of one phrase, so keep only
    # letters and digits before matching.
    output = re.sub(r"[^a-z0-9]+", "", result.output.lower())
    assert "rawcls" in output
    assert "arcfaceembedding" in output
    assert "unseenclasses" in output


def test_finetune_runs_one_epoch(tmp_path):
    pretrain_csv = _make_tiny_pretrain_data(tmp_path)
    pretrain_result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(pretrain_csv),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out"),
            "--model-name",
            "vit_tiny_patch16_224",
            "--out-dim",
            "64",
            "--max-epochs",
            "1",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--global-crop-size",
            "224",
            "--local-crop-size",
            "96",
            "--local-crops",
            "2",
            "--disable-embedding-metrics",
            "--device",
            "cpu",
        ],
    )
    assert pretrain_result.exit_code == 0

    labels_csv = _make_tiny_finetune_data(tmp_path)
    ckpt = tmp_path / "pretrain_out" / "SSL_latest.pth"
    result = runner.invoke(
        app,
        [
            "finetune",
            "--checkpoint",
            str(ckpt),
            "--train-data",
            str(labels_csv),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "finetune_out"),
            "--model-name",
            "vit_tiny_patch16_224",
            "--metric-embed-dim",
            "64",
            "--finetune-epochs",
            "1",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--device",
            "cpu",
        ],
    )
    assert result.exit_code == 0
    assert (tmp_path / "finetune_out" / "finetune_latest.pth").exists()
    instant = pd.read_csv(tmp_path / "finetune_out" / "logs" / "instant_metrics.finetune.csv")
    assert instant["loss"].notna().all()
    # ArcFace has no second addend, so the split stays blank rather than zero.
    assert instant["loss_main"].isna().all() and instant["loss_compact"].isna().all()
    saved = torch.load(
        tmp_path / "finetune_out" / "finetune_latest.pth",
        map_location="cpu",
        weights_only=False,
    )
    assert saved["config"]["augmentation_profile"] == "none"
    assert saved["config"]["embedding_head"] == "arcface_mlp_512"
    assert saved["config"]["augmentation_config"]["profile"] == "none"
    assert saved["config"]["augmentation_config"]["orientation_policy"] == "sensitive"
    # Additive experiment identity recorded for later cross-run comparison.
    assert saved["config"]["orientation_policy"] == "sensitive"
    assert saved["config"]["pseudo_round"] == 0
    assert saved["config"]["pseudo_source_eligible"] is True
    assert saved["config"]["pseudo_source_ineligible_reason"] is None
    assert saved["config"]["finetune_lr"] == 1e-4
    assert saved["config"]["effective_metric_head_lr"] == 1e-4
    assert saved["config"]["weight_decay"] == 1e-4
    assert saved["config"]["finetune_epochs"] == 1
    assert saved["config"]["long_tail"] == "none"
    assert saved["config"]["arcface_scale"] == 64.0
    assert saved["config"]["arcface_margin"] == 0.5
    assert saved["config"]["optimizer_name"] == "adamw"
    assert saved["config"]["ssl_initialization_checkpoint_path"] == str(ckpt)
    assert saved["config"]["ssl_initialization_checkpoint_sha256"]


def test_finetune_compact_run_writes_the_loss_split(tmp_path):
    """`loss` stays the total; the split columns are filled only in compact mode."""
    pretrain_csv = _make_tiny_pretrain_data(tmp_path)
    assert runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(pretrain_csv),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out"),
            "--model-name",
            "vit_tiny_patch16_224",
            "--out-dim",
            "64",
            "--max-epochs",
            "1",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--global-crop-size",
            "224",
            "--local-crop-size",
            "96",
            "--local-crops",
            "2",
            "--disable-embedding-metrics",
            "--device",
            "cpu",
        ],
    ).exit_code == 0

    labels_csv = _make_tiny_finetune_data(tmp_path)
    out_dir = tmp_path / "finetune_compact"
    result = runner.invoke(
        app,
        [
            "finetune",
            "--checkpoint",
            str(tmp_path / "pretrain_out" / "SSL_latest.pth"),
            "--train-data",
            str(labels_csv),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(out_dir),
            "--model-name",
            "vit_tiny_patch16_224",
            "--metric-embed-dim",
            "64",
            "--loss",
            "subcenter-arcface-compact",
            "--subcenters",
            "2",
            "--compact-weight",
            "0.1",
            "--finetune-epochs",
            "1",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--device",
            "cpu",
            "--log-every-n-steps",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "loss split: main=" in result.output

    frame = pd.read_csv(out_dir / "logs" / "instant_metrics.finetune.csv")
    assert {"loss", "loss_main", "loss_compact"} <= set(frame.columns)
    row = frame.iloc[-1]
    # Both addends come from the pre-step weights, so the split must reconcile
    # exactly rather than merely within a loose tolerance.
    assert row["loss"] == pytest.approx(row["loss_main"] + row["loss_compact"], rel=1e-12)
    assert row["loss_compact"] > 0.0


def _make_ckpt(tmp_path, out_dim=64):
    from otuformer.vision.model import OTUFormerEncoder

    m = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224", out_dim=out_dim, pretrained=False, img_size=224
    )
    ckpt = {
        "model_state_dict": m.state_dict(),
        "config": {"model_name": "vit_tiny_patch16_224", "out_dim": out_dim},
    }
    p = tmp_path / "ckpt.pt"
    torch.save(ckpt, p)
    return p


def test_extract_command(tmp_path):
    ckpt = _make_ckpt(tmp_path)
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (224, 224)).save(img_dir / "test.jpg")
    result = runner.invoke(
        app,
        [
            "extract",
            "--checkpoint",
            str(ckpt),
            "--input-images-dir",
            str(img_dir),
            "--out-dir",
            str(tmp_path / "extract_out"),
            "--model-name",
            "vit_tiny_patch16_224",
            "--extract-size",
            "224",
            "--batch-size",
            "1",
            "--num-workers",
            "0",
            "--device",
            "cpu",
        ],
    )
    assert result.exit_code == 0
    assert (tmp_path / "extract_out" / "embeddings.csv").exists()


def test_extract_image_only_csv_generates_umap_without_metrics(tmp_path, monkeypatch):
    ckpt = _make_ckpt(tmp_path)
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for i in range(10):
        Image.new("RGB", (224, 224), color=(i * 10, 0, 0)).save(
            img_dir / f"img_{i}.jpg"
        )
    csv_path = tmp_path / "images.csv"
    pd.DataFrame({"image": [f"img_{i}.jpg" for i in range(10)]}).to_csv(
        csv_path, index=False
    )

    def fake_umap(embeddings, labels, out_path, **kwargs):
        assert len(embeddings) == 10
        assert labels is None
        out_path.write_text("umap")

    monkeypatch.setattr("otuformer.embedding.evaluator.run_umap", fake_umap)
    result = runner.invoke(
        app,
        [
            "extract",
            "--checkpoint",
            str(ckpt),
            "--input-images-dir",
            str(img_dir),
            "--label-csv",
            str(csv_path),
            "--out-dir",
            str(tmp_path / "extract_image_only"),
            "--extract-size",
            "224",
            "--batch-size",
            "10",
            "--num-workers",
            "0",
            "--device",
            "cpu",
        ],
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "extract_image_only" / "umap.pdf").exists()
    assert not (tmp_path / "extract_image_only" / "metrics.csv").exists()


def test_extract_small_visualization_sample_reports_skipped_umap(
    tmp_path, monkeypatch
):
    ckpt = _make_ckpt(tmp_path)
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for i in range(10):
        Image.new("RGB", (224, 224), color=(i * 20, 20, 10)).save(
            img_dir / f"img_{i}.jpg"
        )
    csv_path = tmp_path / "images.csv"
    pd.DataFrame({"image": [f"img_{i}.jpg" for i in range(10)]}).to_csv(
        csv_path, index=False
    )

    monkeypatch.setattr(
        "otuformer.embedding.evaluator.run_umap",
        lambda *args, **kwargs: pytest.fail("UMAP should be skipped"),
    )
    result = runner.invoke(
        app,
        [
            "extract",
            "--checkpoint",
            str(ckpt),
            "--input-images-dir",
            str(img_dir),
            "--label-csv",
            str(csv_path),
            "--out-dir",
            str(tmp_path / "extract_small_sample"),
            "--metrics-sample-size",
            "5",
            "--extract-size",
            "224",
            "--batch-size",
            "10",
            "--num-workers",
            "0",
            "--device",
            "cpu",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Skipping UMAP: fewer than 10 samples after sampling" in result.output
    assert not (tmp_path / "extract_small_sample" / "umap.pdf").exists()


def test_extract_single_class_csv_skips_metrics_but_generates_umap(
    tmp_path, monkeypatch
):
    ckpt = _make_ckpt(tmp_path)
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for i in range(10):
        Image.new("RGB", (224, 224), color=(i * 20, 20, 10)).save(
            img_dir / f"img_{i}.jpg"
        )
    csv_path = tmp_path / "single_class.csv"
    pd.DataFrame(
        {
            "image": [f"img_{i}.jpg" for i in range(10)],
            "label": ["one"] * 10,
        }
    ).to_csv(csv_path, index=False)

    def fake_umap(embeddings, labels, out_path, **kwargs):
        assert len(embeddings) == 10
        assert set(labels) == {"one"}
        out_path.write_text("umap")

    monkeypatch.setattr("otuformer.embedding.evaluator.run_umap", fake_umap)
    result = runner.invoke(
        app,
        [
            "extract",
            "--checkpoint",
            str(ckpt),
            "--input-images-dir",
            str(img_dir),
            "--label-csv",
            str(csv_path),
            "--out-dir",
            str(tmp_path / "extract_single_class"),
            "--extract-size",
            "224",
            "--batch-size",
            "10",
            "--num-workers",
            "0",
            "--device",
            "cpu",
        ],
    )

    out = tmp_path / "extract_single_class"
    assert result.exit_code == 0, result.output
    # --label-csv now selects the shared path: the skip is a recorded fact with a
    # reason, not a printed aside, and the visualization still runs.
    import json as _json

    record = _json.loads((out / "run_provenance.json").read_text())
    assert record["metrics"]["skipped"]["status"] == "not_applicable"
    assert "fewer than two label classes" in record["metrics"]["skipped"]["reason"]
    assert record["metrics"]["visualization"]["umap"]["status"] == "written"
    assert (out / "umap.pdf").exists()
    assert not (out / "metrics.csv").exists()


def test_export_command(tmp_path):
    ckpt = _make_ckpt(tmp_path)
    result = runner.invoke(
        app,
        [
            "export",
            "--checkpoint",
            str(ckpt),
            "--out-dir",
            str(tmp_path / "export_out"),
            "--imgsz",
            "224",
            "--opset",
            "17",
        ],
    )
    assert result.exit_code == 0
    assert (tmp_path / "export_out" / "encoder.onnx").exists()
    assert (tmp_path / "export_out" / "logs" / "export.log").exists()


def _make_embeddings_and_labels(tmp_path):
    emb = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "dim_0": [1.0, 0.9, -1.0, -0.9],
            "dim_1": [0.1, 0.0, -0.1, 0.0],
            "dim_2": [0.2, 0.2, -0.2, -0.2],
        }
    )
    labels = pd.DataFrame({"id": ["a", "b", "c", "d"], "label": ["x", "x", "y", "y"]})
    emb_path = tmp_path / "embeddings.csv"
    labels_path = tmp_path / "labels.csv"
    emb.to_csv(emb_path, index=False)
    labels.to_csv(labels_path, index=False)
    return emb_path, labels_path


def _make_embeddings_with_sample_and_labels(tmp_path):
    emb = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "sample": ["s1", "s1", "s2", "s2"],
            "dim_0": [1.0, 0.9, -1.0, -0.9],
            "dim_1": [0.1, 0.0, -0.1, 0.0],
            "dim_2": [0.2, 0.2, -0.2, -0.2],
        }
    )
    labels = pd.DataFrame({"id": ["a", "b", "c", "d"], "label": ["x", "x", "y", "y"]})
    emb_path = tmp_path / "embeddings_with_sample.csv"
    labels_path = tmp_path / "labels_with_sample.csv"
    emb.to_csv(emb_path, index=False)
    labels.to_csv(labels_path, index=False)
    return emb_path, labels_path


def test_cluster_command(tmp_path):
    emb_path, labels_path = _make_embeddings_and_labels(tmp_path)
    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(tmp_path / "cluster_out"),
            "--labels",
            str(labels_path),
            "--custom-cutoffs",
            "0.2,0.5",
            "--distance",
            "cosine",
        ],
    )
    assert result.exit_code == 0
    assert any(
        (tmp_path / "cluster_out" / "UPGMA" / "partitions" / "tables").glob(
            "partition_*_assignments.csv"
        )
    )


@pytest.mark.parametrize(
    "flags, fragment",
    [
        (["--cutoff-step", "0"], "--cutoff-step must be positive"),
        (["--cutoff-step", "-0.1"], "--cutoff-step must be positive"),
        (["--cutoff-step", "nan"], "--cutoff-step must be a finite number"),
        (["--cutoff-step", "1e-20"], "Maximum allowed size exceeded"),
        (["--cutoff-step", "inf"], "--cutoff-step must be a finite number"),
        (["--cutoff-min", "nan"], "--cutoff-min must be a finite number"),
        (["--cutoff-max", "inf"], "--cutoff-max must be a finite number"),
        (["--cutoff-min", "0.8", "--cutoff-max", "0.2"], "must not exceed"),
    ],
)
def test_cluster_rejects_unusable_scan_parameters(tmp_path, flags, fragment):
    """Scan parameters fail as argument errors before any output exists."""
    emb_path, _ = _make_embeddings_and_labels(tmp_path)
    out_dir = tmp_path / "cluster_out_bad_scan"

    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
            *flags,
        ],
    )

    assert result.exit_code == 2
    assert fragment in " ".join(result.output.split())
    assert not out_dir.exists()


def test_cluster_zero_cutoff_writes_a_named_table(tmp_path):
    """A zero cutoff is a real threshold and keeps the tag `0`."""
    emb_path, _ = _make_embeddings_and_labels(tmp_path)
    out_dir = tmp_path / "cluster_out_zero"

    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
            "--custom-cutoffs",
            "0",
        ],
    )

    assert result.exit_code == 0, result.output
    tables = out_dir / "UPGMA" / "partitions" / "tables"
    assert (tables / "partition_0_assignments.csv").exists()
    assert (tables / "partition_0_summary.csv").exists()
    assert not list(tables.glob("partition__*"))


@pytest.mark.parametrize(
    "cutoffs, fragment",
    [
        ("not-a-number", "could not parse a cutoff"),
        (",", "at least one cutoff"),
        ("nan", "not a finite number"),
        ("inf", "not a finite number"),
        ("-0.1", "must be >= 0"),
    ],
)
def test_cluster_rejects_unusable_cutoffs_before_any_output(
    tmp_path, cutoffs, fragment
):
    """Malformed or non-finite cutoffs are argument errors, not tracebacks."""
    emb_path, _ = _make_embeddings_and_labels(tmp_path)
    out_dir = tmp_path / "cluster_out_bad_cutoffs"

    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
            "--custom-cutoffs",
            cutoffs,
        ],
    )

    assert result.exit_code == 2
    assert fragment in " ".join(result.output.split())
    assert not out_dir.exists()


def test_cluster_rejects_cutoffs_that_share_a_file_tag(tmp_path):
    """Distinct cutoffs must not silently overwrite the same partition table."""
    emb_path, _ = _make_embeddings_and_labels(tmp_path)
    out_dir = tmp_path / "cluster_out_collision"
    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
            "--custom-cutoffs",
            "0.0000001,0.0000002",
        ],
    )

    assert result.exit_code != 0
    # Typer re-wraps and may truncate the panel, so match the stable tail.
    assert "1e-6 apart" in " ".join(result.output.split())
    # Rejected while parsing: no output directory, tree, distance or plot at all.
    assert not out_dir.exists()

    # The same rejection must not clear an earlier run under --overwrite.
    kept = out_dir / "UPGMA" / "UPGMA_Cosine.nwk"
    kept.parent.mkdir(parents=True)
    kept.write_text("earlier result", encoding="utf-8")
    overwrite_result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
            "--overwrite",
            "--custom-cutoffs",
            "0.0000001,0.0000002",
        ],
    )
    assert overwrite_result.exit_code != 0
    assert kept.read_text(encoding="utf-8") == "earlier result"


def test_cluster_accepts_label_csv_with_image_column(tmp_path):
    emb_path, _ = _make_embeddings_and_labels(tmp_path)
    label_csv = tmp_path / "labels_image.csv"
    pd.DataFrame(
        {
            "image": ["a", "b", "c", "d"],
            "label": ["x", "x", "y", "y"],
        }
    ).to_csv(label_csv, index=False)

    out_dir = tmp_path / "cluster_out_label_csv"
    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
            "--label-csv",
            str(label_csv),
            "--custom-cutoffs",
            "0.5",
        ],
    )
    assert result.exit_code == 0
    assert (out_dir / "UPGMA" / "metrics.csv").exists()
    assert (out_dir / "logs" / "cluster.log").exists()


def test_cluster_bool_options_accept_true_false(tmp_path):
    emb_path, labels_path = _make_embeddings_and_labels(tmp_path)
    out_dir = tmp_path / "cluster_out_bools"
    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
            "--labels",
            str(labels_path),
            "--custom-cutoffs",
            "0.5",
            "--distance",
            "cosine",
            "--pca-whitening",
            "true",
            "--local-scaling",
            "false",
            "--save-distances",
            "true",
        ],
    )
    assert result.exit_code == 0
    assert (out_dir / "distance_statistics" / "distance_matrix.csv").exists()


def test_cluster_bool_options_reject_invalid_values(tmp_path):
    emb_path, _ = _make_embeddings_and_labels(tmp_path)
    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(tmp_path / "cluster_out_invalid_bool"),
            "--custom-cutoffs",
            "0.5",
            "--pca-whitening",
            "maybe",
        ],
    )
    assert result.exit_code != 0
    output = result.output.lower()
    assert "use true or" in output
    assert "false" in output


def test_cluster_respects_max_distance_pairs(tmp_path):
    emb_path, _ = _make_embeddings_and_labels(tmp_path)
    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(tmp_path / "cluster_out_limited"),
            "--distance",
            "cosine",
            "--max-distance-pairs",
            "2",
        ],
    )
    assert result.exit_code != 0
    assert "max-distance-pairs" in result.output.lower()


def test_cluster_uses_one_metrics_linkage_and_fixed_tree_monophyly(tmp_path, monkeypatch):
    import numpy as np
    import otuformer.delineation.tree as tree_module
    from otuformer.delineation.distance import compute_cosine_distances
    from otuformer.delineation.partition import (
        build_partitions_from_linkage,
        compute_partition_metrics,
    )

    emb_path, labels_path = _make_embeddings_and_labels(tmp_path)
    x = pd.read_csv(emb_path).filter(like="dim_").to_numpy()
    y = pd.read_csv(labels_path)["label"].to_numpy()
    distances = compute_cosine_distances(x)
    calls = []
    real_build = tree_module.build_upgma

    def counting_build(matrix):
        calls.append(matrix.copy())
        return real_build(matrix)

    monkeypatch.setattr(tree_module, "build_upgma", counting_build)

    values = {}
    trees = []
    for label, sample_size, seed in (("capped", 2, 42), ("other", 3, 7), ("full", 0, 42)):
        out_dir = tmp_path / f"cluster_mono_{label}"
        result = runner.invoke(
            app,
            [
                "cluster",
                "--embeddings", str(emb_path),
                "--out-dir", str(out_dir),
                "--labels", str(labels_path),
                "--custom-cutoffs", "0.15,0.5",
                "--metrics-sample-size", str(sample_size),
                "--random-state", str(seed),
            ],
        )
        assert result.exit_code == 0, result.output
        # Independent original sampling/linkage rule; labels and x must follow it.
        idx = (
            np.sort(np.random.default_rng(seed).choice(len(x), sample_size, replace=False))
            if sample_size else np.arange(len(x))
        )
        cohort = distances[np.ix_(idx, idx)]
        assert len(calls) == 2
        np.testing.assert_array_equal(calls[0], distances)
        np.testing.assert_array_equal(calls[1], cohort)
        calls.clear()
        by_cutoff = compute_partition_metrics(
            build_partitions_from_linkage(real_build(cohort), [0.15, 0.5]), y[idx], x=x[idx],
        )
        expected = pd.DataFrame.from_dict(by_cutoff, orient="index").rename_axis("cutoff")
        expected = expected.drop(columns="monophyly_proportion")
        metrics = pd.read_csv(out_dir / "UPGMA" / "metrics.csv")
        pd.testing.assert_frame_equal(metrics.set_index("cutoff")[expected.columns], expected, check_dtype=False)
        values[label] = set(metrics["monophyly_proportion"])
        trees.append((out_dir / "UPGMA" / "UPGMA_Cosine.nwk").read_text())

    assert len(set(trees)) == 1
    assert values["capped"] == values["other"] == values["full"] == {1.0}


def test_cluster_without_label_csv_skips_partition_metrics(tmp_path):
    emb_path, _ = _make_embeddings_and_labels(tmp_path)
    out_dir = tmp_path / "cluster_out_no_labels"
    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
            "--custom-cutoffs",
            "0.5",
        ],
    )
    assert result.exit_code == 0
    assert not (out_dir / "partition_metrics.csv").exists()


def test_cluster_writes_ref_like_structure_and_csv_stats(tmp_path):
    emb_path, labels_path = _make_embeddings_and_labels(tmp_path)
    out_dir = tmp_path / "cluster_out_ref_like"
    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
            "--labels",
            str(labels_path),
            "--distance",
            "cosine",
            "--cutoff-min",
            "0.2",
            "--cutoff-max",
            "0.4",
            "--cutoff-step",
            "0.02",
            "--num-replicates",
            "5",
            "--support-mode",
            "subsample",
            "--subsample-ratio",
            "0.8",
        ],
    )
    assert result.exit_code == 0

    root_dirs = sorted(p.name for p in out_dir.iterdir() if p.is_dir())
    assert root_dirs == ["UPGMA", "distance_statistics", "logs"]
    assert not (out_dir / "logs" / "log.txt").exists()
    assert (out_dir / "logs" / "cluster.log").exists()

    assert (out_dir / "distance_statistics" / "distance_stats.csv").exists()
    assert (out_dir / "distance_statistics" / "distance_hist_raw_cosine.pdf").exists()
    assert (out_dir / "distance_statistics" / "distance_cum_raw_cosine.pdf").exists()
    assert (
        out_dir / "distance_statistics" / "distance_hist_raw_cosine_log.pdf"
    ).exists()
    assert not (out_dir / "distance_statistics" / "distance_stats.json").exists()

    assert (out_dir / "UPGMA" / "UPGMA_Cosine.nwk").exists()
    assert (out_dir / "UPGMA" / "UPGMA_Cosine_bootstrap.nwk").exists()
    assert (out_dir / "UPGMA" / "metrics_dashboard.pdf").exists()
    assert (out_dir / "UPGMA" / "partitions" / "partition_scan.csv").exists()
    assert (out_dir / "UPGMA" / "partitions" / "partition_scan.pdf").exists()
    assert (out_dir / "UPGMA" / "partitions" / "UPGMA_tree_partitions.pdf").exists()
    assert any(
        (out_dir / "UPGMA" / "partitions" / "tables").glob(
            "partition_*_assignments.csv"
        )
    )
    assert (
        out_dir / "UPGMA" / "partitions" / "tables" / "partition_0.4_assignments.csv"
    ).exists()
    assert (
        out_dir / "UPGMA" / "partitions" / "tables" / "partition_0.4_summary.csv"
    ).exists()
    assert (out_dir / "UPGMA" / "metrics.csv").exists()
    assert not (out_dir / "UPGMA" / "partition_metrics.json").exists()

    bootstrap_newick = (out_dir / "UPGMA" / "UPGMA_Cosine_bootstrap.nwk").read_text(
        encoding="utf-8"
    )
    assert ")" in bootstrap_newick
    assert any(ch.isdigit() for ch in bootstrap_newick.split(")")[-2])

    cluster_log = (out_dir / "logs" / "cluster.log").read_text(encoding="utf-8")
    assert "[2/7] SKIP PCA whitening" in cluster_log
    assert "[4/7] SKIP local scaling" in cluster_log

    metrics_df = pd.read_csv(out_dir / "UPGMA" / "metrics.csv")
    expected_cutoffs = [
        0.2,
        0.22,
        0.24,
        0.26,
        0.28,
        0.3,
        0.32,
        0.34,
        0.36,
        0.38,
        0.4,
    ]
    assert [round(v, 2) for v in metrics_df["cutoff"].tolist()] == expected_cutoffs
    for col in [
        "BCubed_precision",
        "BCubed_recall",
        "BCubed_fscore",
        "monophyly_proportion",
        "v_measure",
    ]:
        assert col in metrics_df.columns


def test_cluster_old_bootstrap_flag_is_rejected(tmp_path):
    emb_path, labels_path = _make_embeddings_and_labels(tmp_path)
    out_dir = tmp_path / "cluster_out_reject_old_bootstrap"
    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
            "--labels",
            str(labels_path),
            "--distance",
            "cosine",
            "--cutoff-min",
            "0.2",
            "--cutoff-max",
            "0.4",
            "--cutoff-step",
            "0.02",
            "--num-bootstraps",
            "5",
        ],
    )
    assert result.exit_code != 0


def test_cluster_rejects_old_outputs_without_overwrite(tmp_path):
    emb_path, labels_path = _make_embeddings_and_labels(tmp_path)
    out_dir = tmp_path / "cluster_out_cleanup"
    out_dir.mkdir(parents=True, exist_ok=True)
    stale = out_dir / "old_should_disappear.txt"
    stale.write_text("stale", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
            "--label-csv",
            str(labels_path),
            "--custom-cutoffs",
            "0.5",
        ],
    )
    assert result.exit_code == 2, (result.output, repr(result.exception))
    assert isinstance(result.exception, SystemExit)
    output = " ".join(result.output.replace("│", " ").split())
    assert "Output directory already contains files" in output
    assert "pass --overwrite" in output
    assert "Traceback" not in output
    assert stale.read_text(encoding="utf-8") == "stale"
    assert set(out_dir.iterdir()) == {stale}


def test_cluster_overwrite_cleans_old_outputs_before_writing(tmp_path):
    emb_path, labels_path = _make_embeddings_and_labels(tmp_path)
    out_dir = tmp_path / "cluster_out_cleanup"
    out_dir.mkdir(parents=True, exist_ok=True)
    stale = out_dir / "old_should_disappear.txt"
    stale.write_text("stale", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
            "--label-csv",
            str(labels_path),
            "--custom-cutoffs",
            "0.5",
            "--overwrite",
        ],
    )
    assert result.exit_code == 0
    assert not stale.exists()


def test_cluster_save_bootstrap_trees_option(tmp_path):
    emb_path, labels_path = _make_embeddings_and_labels(tmp_path)
    out_dir = tmp_path / "cluster_out_bootstrap_trees"

    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
            "--label-csv",
            str(labels_path),
            "--custom-cutoffs",
            "0.5",
            "--num-replicates",
            "3",
            "--support-mode",
            "subsample",
            "--subsample-ratio",
            "0.8",
            "--save-bootstrap-trees",
            "true",
        ],
    )
    assert result.exit_code == 0
    assert (out_dir / "UPGMA" / "bootstrap_trees.nwk").exists()


def test_cluster_partition_tables_include_sample_column(tmp_path):
    emb_path, labels_path = _make_embeddings_with_sample_and_labels(tmp_path)
    out_dir = tmp_path / "cluster_out_sample_columns"
    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
            "--label-csv",
            str(labels_path),
            "--custom-cutoffs",
            "0.5",
        ],
    )
    assert result.exit_code == 0

    assign_path = (
        out_dir / "UPGMA" / "partitions" / "tables" / "partition_0.5_assignments.csv"
    )
    summary_path = (
        out_dir / "UPGMA" / "partitions" / "tables" / "partition_0.5_summary.csv"
    )
    assert assign_path.exists()
    assert summary_path.exists()

    assign_df = pd.read_csv(assign_path)
    summary_df = pd.read_csv(summary_path)
    assert "sample" in assign_df.columns
    assert "sample" in summary_df.columns
    assert set(assign_df["sample"]) == {"s1", "s2"}


def test_cluster_euclidean_uses_l2_normalized_embeddings(tmp_path):
    emb = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "dim_0": [100.0, 0.0, -100.0],
            "dim_1": [0.0, 100.0, 0.0],
        }
    )
    labels = pd.DataFrame({"id": ["a", "b", "c"], "label": ["x", "y", "z"]})
    emb_path = tmp_path / "emb.csv"
    labels_path = tmp_path / "lbl.csv"
    emb.to_csv(emb_path, index=False)
    labels.to_csv(labels_path, index=False)

    out_dir = tmp_path / "cluster_out_euclidean_norm"
    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
            "--distance",
            "euclidean",
            "--custom-cutoffs",
            "0.2",
            "--label-csv",
            str(labels_path),
            "--save-distances",
            "true",
        ],
    )
    assert result.exit_code == 0
    dist = pd.read_csv(
        out_dir / "distance_statistics" / "distance_matrix.csv", index_col=0
    )
    vals = dist.to_numpy()
    assert vals.max() <= 2.000001


def test_annotate_command(tmp_path):
    runs_dir = tmp_path / "runs"
    cluster_dir = runs_dir / "cluster"
    tables_dir = cluster_dir / "UPGMA" / "partitions" / "tables"
    logs_dir = cluster_dir / "logs"
    extract_dir = runs_dir / "extract"
    tables_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)

    assignments = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "cluster": ["OTU_1", "OTU_1", "OTU_2"],
            "sample": ["S1", "S1", "S2"],
        }
    )
    assign_path = tables_dir / "partition_0.2_assignments.csv"
    assignments.to_csv(assign_path, index=False)
    assignments.to_csv(tables_dir / "partition_0.25_assignments.csv", index=False)

    emb = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "dim_0": [0.1, 0.2, 0.8],
            "dim_1": [0.2, 0.1, 0.9],
        }
    )
    emb.to_csv(extract_dir / "embeddings.csv", index=False)

    cluster_log = "\n".join(
        [
            "[2026-04-01 00:00:00] Parameters:",
            "[2026-04-01 00:00:00] {",
            '[2026-04-01 00:00:00]   "distance": "cosine",',
            '[2026-04-01 00:00:00]   "embeddings": "runs/extract/embeddings.csv",',
            '[2026-04-01 00:00:00]   "pca_whitening": false,',
            '[2026-04-01 00:00:00]   "pca_components": 256,',
            '[2026-04-01 00:00:00]   "local_scaling": false,',
            '[2026-04-01 00:00:00]   "local_k": 0,',
            '[2026-04-01 00:00:00]   "local_k_strategy": "adaptive"',
            "[2026-04-01 00:00:00] }",
        ]
    )
    (logs_dir / "cluster.log").write_text(cluster_log, encoding="utf-8")

    corrections = pd.DataFrame({"id": ["b"], "cluster": ["OTU_2"]})
    corr_path = tmp_path / "corrections.csv"
    corrections.to_csv(corr_path, index=False)

    result = runner.invoke(
        app,
        [
            "annotate",
            "--raw-assignments",
            str(assign_path),
            "--corrections",
            str(corr_path),
            "--embeddings",
            str(extract_dir / "embeddings.csv"),
            "--out-dir",
            str(tmp_path / "annotate_out"),
        ],
    )
    assert result.exit_code == 0
    assert (tmp_path / "annotate_out" / "partition_0.2_assignments.csv").exists()
    assert (tmp_path / "annotate_out" / "logs" / "annotate.log").exists()


def test_diversity_command(tmp_path):
    assignments = pd.DataFrame(
        {
            "id": [f"img{i}" for i in range(10)],
            "cluster": ["OTU_1"] * 6 + ["OTU_2"] * 4,
        }
    )
    assign_path = tmp_path / "assignments.csv"
    assignments.to_csv(assign_path, index=False)
    result = runner.invoke(
        app,
        [
            "diversity",
            "--assignments",
            str(assign_path),
            "--out-dir",
            str(tmp_path / "diversity_out"),
            "--min-abundance",
            "0,2",
        ],
    )
    assert result.exit_code == 0
    assert (tmp_path / "diversity_out" / "diversity_indices.csv").exists()
    assert (tmp_path / "diversity_out" / "logs" / "diversity.log").exists()


def test_diversity_log_command_uses_flag_style_for_bools(tmp_path):
    ids = ["1", "01", "001", "NA"]
    assignments = pd.DataFrame(
        {
            " Image ": ids,
            "cluster": ["OTU_1", "OTU_1", "OTU_2", "OTU_3"],
        }
    )
    embeddings = pd.DataFrame(
        {
            "id": ids,
            "dim_0": [1.0, 0.9, 0.0, 0.0],
            "dim_1": [0.0, 0.1, 1.0, 0.9],
        }
    )
    assign_path = tmp_path / "assignments.csv"
    emb_path = tmp_path / "embeddings.csv"
    out_dir = tmp_path / "diversity_out_flags"
    assignments.to_csv(assign_path, index=False)
    embeddings.to_csv(emb_path, index=False)

    result = runner.invoke(
        app,
        [
            "diversity",
            "--assignments",
            str(assign_path),
            "--out-dir",
            str(out_dir),
            "--min-abundance",
            "0",
            "--phylo",
            "--embeddings",
            str(emb_path),
            "--save-nj-tree",
            "--save-nj-centroids",
        ],
    )

    assert result.exit_code == 0
    log_text = (out_dir / "logs" / "diversity.log").read_text(encoding="utf-8")
    command_line = next(
        (line for line in log_text.splitlines() if "Command:" in line), ""
    )
    assert "--phylo" in command_line
    assert "--save-nj-tree" in command_line
    plain = [re.sub(r"^\[[^\]]*\] ", "", line) for line in log_text.splitlines()]
    assert plain.count("Parameters:") == 1
    assert plain[plain.index("Parameters:") + 1] == "{"
    saved = [line for line in plain if line.startswith("[Saved] ")]
    assert any(line.endswith("diversity_indices.csv") for line in saved)
    assert "--phylo true" not in command_line
    assert "--save-nj-tree true" not in command_line
    centroids = pd.read_csv(out_dir / "NJ_OTU_centroids.csv").set_index("cluster")
    assert centroids.loc["OTU_2", ["dim_0", "dim_1"]].tolist() == [0.0, 1.0]
    assert centroids.loc["OTU_3", ["dim_0", "dim_1"]].tolist() == [0.0, 1.0]


def test_cam_command(tmp_path):
    pytest.importorskip("pytorch_grad_cam")
    pytest.importorskip("cv2")

    ckpt = _make_ckpt(tmp_path)
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (224, 224)).save(img_dir / "test.jpg")

    result = runner.invoke(
        app,
        [
            "cam",
            "--checkpoint",
            str(ckpt),
            "--images-dir",
            str(img_dir),
            "--out-dir",
            str(tmp_path / "cam_out"),
            "--cam-method",
            "eigencam",
            "--max-images",
            "1",
            "--cam-batch-size",
            "1",
            "--device",
            "cpu",
        ],
    )
    assert result.exit_code == 0
    assert (tmp_path / "cam_out" / "cam_summary.csv").exists()
    assert (tmp_path / "cam_out" / "logs" / "cam.log").exists()


def test_cam_selects_images_once_for_protection_and_execution(tmp_path, monkeypatch):
    pytest.importorskip("pytorch_grad_cam")
    pytest.importorskip("cv2")
    import otuformer.vision.cam as cam_module

    ckpt = _make_ckpt(tmp_path)
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (224, 224)).save(img_dir / "test.jpg")

    calls = []
    real_select = cam_module.selected_image_paths

    def counting_select(*args, **kwargs):
        calls.append(1)
        return real_select(*args, **kwargs)

    monkeypatch.setattr(cam_module, "selected_image_paths", counting_select)

    result = runner.invoke(
        app,
        [
            "cam",
            "--checkpoint", str(ckpt),
            "--images-dir", str(img_dir),
            "--out-dir", str(tmp_path / "cam_once"),
            "--cam-method", "eigencam",
            "--max-images", "1",
            "--cam-batch-size", "1",
            "--device", "cpu",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert (tmp_path / "cam_once" / "cam_summary.csv").exists()


def test_cam_command_does_not_leave_closed_logging_stream(monkeypatch, tmp_path):
    from otuformer.utils.logging import TeeLogger

    def fake_run_cam(**kwargs):
        out_dir = kwargs["out_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"image": "x", "status": "ok"}]).to_csv(
            out_dir / "cam_summary.csv", index=False
        )

    monkeypatch.setattr("otuformer.vision.cam.run_cam", fake_run_cam)

    ckpt = _make_ckpt(tmp_path)
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (224, 224)).save(img_dir / "test.jpg")

    result = runner.invoke(
        app,
        [
            "cam",
            "--checkpoint",
            str(ckpt),
            "--images-dir",
            str(img_dir),
            "--out-dir",
            str(tmp_path / "cam_out_cleanup"),
            "--cam-method",
            "eigencam",
            "--max-images",
            "1",
            "--cam-batch-size",
            "1",
            "--device",
            "cpu",
        ],
    )
    assert result.exit_code == 0

    for handler in logging.getLogger().handlers:
        stream = getattr(handler, "stream", None)
        assert not isinstance(stream, TeeLogger)
    log = (tmp_path / "cam_out_cleanup" / "logs" / "cam.log").read_text(
        encoding="utf-8"
    )
    plain = [re.sub(r"^\[[^\]]*\] ", "", line) for line in log.splitlines()]
    assert plain.count("Parameters:") == 1
    # Regression: these lines used to be printed after the log closed.
    assert any(
        line.startswith("[Saved] ") and line.endswith("cam_summary.csv")
        for line in plain
    )
    # run_cam created no figures directory here: it must not be claimed.
    assert not any("figures" in line for line in plain if line.startswith("[Saved] "))


def test_pretrain_default_model_name_and_device_auto(tmp_path, monkeypatch):
    seen = {}

    def fake_run_pretrain(args, *, pretrain_recipe=None):
        seen["model_name"] = args.model_name
        seen["device"] = args.device
        seen["extract_size"] = args.extract_size
        seen["augmentation"] = args.augmentation
        seen["orientation_policy"] = args.orientation_policy
        seen["local_crop_size"] = args.local_crop_size
        seen["local_crops"] = args.local_crops

    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain", fake_run_pretrain)

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out"),
        ],
    )
    assert result.exit_code == 0
    assert seen["model_name"] == "vit_tiny_patch16_224"
    assert seen["device"] == "auto"
    assert seen["extract_size"] is None
    assert seen["augmentation"] is None
    assert seen["orientation_policy"] is None
    assert seen["local_crop_size"] is None
    assert seen["local_crops"] is None


def test_pretrain_forwards_patch_defaults_and_implicit_sources(tmp_path, monkeypatch):
    seen = {}

    def fake_run_pretrain(args, *, pretrain_recipe=None):
        seen.update(vars(args))

    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain", fake_run_pretrain)

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out"),
        ],
    )
    assert result.exit_code == 0
    assert seen["patch_loss"] == "consistency"
    assert seen["masking_strategy"] == "random"
    assert seen["mask_ratio"] == "auto"
    assert seen["ibot_prototypes"] == 512
    for name in ("mask_ratio", "masking_strategy", "ibot_prototypes", "lambda_mask"):
        assert seen[f"{name}_explicit"] is False


def test_pretrain_records_commandline_patch_sources(tmp_path, monkeypatch):
    seen = {}

    def fake_run_pretrain(args, *, pretrain_recipe=None):
        seen.update(vars(args))

    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain", fake_run_pretrain)

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out"),
            "--patch-loss",
            "ibot",
            "--mask-ratio",
            "0.4",
            "--masking-strategy",
            "blockwise",
            "--ibot-prototypes",
            "256",
            "--lambda-mask",
            "0.5",
        ],
    )
    assert result.exit_code == 0
    assert seen["patch_loss"] == "ibot"
    assert seen["mask_ratio"] == 0.4
    assert seen["masking_strategy"] == "blockwise"
    assert seen["ibot_prototypes"] == 256
    assert seen["lambda_mask"] == 0.5
    for name in ("mask_ratio", "masking_strategy", "ibot_prototypes", "lambda_mask"):
        assert seen[f"{name}_explicit"] is True


@pytest.mark.parametrize("value", ["0", "1", "1.5", "-0.2", "half", ""])
def test_pretrain_mask_ratio_rejects_invalid_values_before_output_dir(tmp_path, value):
    out_dir = tmp_path / "pretrain_out"
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(out_dir),
            "--mask-ratio",
            value,
        ],
    )
    assert result.exit_code != 0
    assert "mask-ratio" in result.output.lower()
    assert not out_dir.exists()


def test_pretrain_patch_target_preset_is_recorded_and_mode_checked(tmp_path, monkeypatch):
    seen = {}

    def fake_run_pretrain(args, *, pretrain_recipe=None):
        seen.update(vars(args))

    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain", fake_run_pretrain)

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out"),
            "--patch-loss",
            "masked-feature",
            "--patch-target-preset",
            "distributed4",
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["patch_target_preset"] == "distributed4"

    # An omitted option stays unresolved so a resume can inherit the recipe.
    seen.clear()
    implied = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out_omitted"),
            "--patch-loss",
            "masked-feature",
        ],
    )
    assert implied.exit_code == 0, implied.output
    assert seen["patch_target_preset"] is None

    for extra in (
        ("--patch-loss", "consistency", "--patch-target-preset", "last4"),
        ("--patch-loss", "bot", "--patch-target-preset", "last4"),
        ("--patch-loss", "ibot", "--patch-target-preset", "trailing"),
    ):
        out_dir = tmp_path / "rejected_out"
        rejected = runner.invoke(
            app,
            [
                "pretrain",
                "--train-data",
                str(tmp_path / "images.csv"),
                "--input-images-dir",
                str(tmp_path),
                "--out-dir",
                str(out_dir),
                *extra,
            ],
        )
        assert rejected.exit_code != 0, extra
        assert not out_dir.exists(), extra


def test_pretrain_forwards_large_ibot_prototype_counts(tmp_path, monkeypatch):
    seen = {}

    def fake_run_pretrain(args, *, pretrain_recipe=None):
        seen.update(vars(args))

    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain", fake_run_pretrain)

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out"),
            "--patch-loss",
            "ibot",
            "--ibot-prototypes",
            "4096",
        ],
    )

    assert result.exit_code == 0
    assert seen["ibot_prototypes"] == 4096


@pytest.mark.parametrize("value", ["0", "1", "-5"])
def test_pretrain_rejects_non_positive_ibot_prototypes(tmp_path, value):
    out_dir = tmp_path / "pretrain_out"
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(out_dir),
            "--patch-loss",
            "ibot",
            "--ibot-prototypes",
            value,
        ],
    )

    assert result.exit_code != 0
    assert "ibot-prototypes" in result.output.lower()
    assert not out_dir.exists()


def test_pretrain_invalid_patch_combo_preserves_existing_output_dir(tmp_path):
    """A semantic patch-option conflict must fail before --overwrite clears out-dir."""
    out_dir = tmp_path / "pretrain_out"
    out_dir.mkdir()
    keep = out_dir / "keep.txt"
    keep.write_text("keep", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(out_dir),
            "--overwrite",
            "--patch-loss",
            "none",
            "--mask-ratio",
            "0.3",
        ],
    )

    assert result.exit_code != 0
    assert keep.exists(), "the semantic conflict was detected after the output dir was cleared"


def test_pretrain_help_documents_patch_modes_and_mask_migration():
    import re

    result = runner.invoke(app, ["pretrain", "--help"])
    assert result.exit_code == 0
    output = result.output
    normalized = flat_help(output)
    assert "masked-feature" in normalized
    assert "ibot" in normalized
    assert "experimental" in normalized
    assert "auto" in normalized
    assert "0.30" in normalized
    # Target the patch objective's own wording; a bare "selected" also matches
    # unrelated --mask-ratio prose, so it proves nothing on its own.
    assert "visible same-position cosine regression" in normalized
    assert "no input masking" in normalized
    assert "A+" not in output
    assert "lower it" in normalized  # ibot lambda-mask guidance
    for flag in (
        "--patch-loss",
        "--masking-strategy",
        "--mask-ratio",
        "--ibot-prototypes",
        "--lambda-mask",
    ):
        assert flag in output


def test_pretrain_help_distinguishes_cls_and_patch_objectives():
    from typer.main import get_command

    command = get_command(app).commands["pretrain"]
    options = {parameter.name: parameter for parameter in command.params}
    cls_help = options["ssl_method"].help
    patch_help = options["patch_loss"].help

    assert options["ssl_method"].opts == ["--ssl-method"]
    assert options["ssl_method"].default == "relational"
    assert "global-to-global and local-to-global" in cls_help
    assert "Not a complete training recipe" in cls_help
    assert "--patch-loss" in cls_help
    assert "Select --patch-loss independently" in cls_help
    assert "share the encoder and teacher temperature" in cls_help
    assert "--ssl-method" in patch_help
    assert "Select --ssl-method independently" in patch_help
    assert "share the encoder and teacher temperature" in patch_help


def test_pretrain_help_links_the_full_contract_document():
    result = runner.invoke(app, ["pretrain", "--help"])
    assert result.exit_code == 0
    assert "Patch-loss contract" not in result.output
    compact = "".join(result.output.split())
    assert docs_url("pretrain") in compact
    assert docs_url("training-augmentation") in compact


def test_readmes_document_v07_patch_loss_contract():
    for text in (_docs_corpus(en_docs()), _docs_corpus(cn_docs())):
        for token in ("--patch-loss", "--masking-strategy", "--ibot-prototypes"):
            assert token in text, token
        for token in ("none", "consistency", "masked-feature", "ibot"):
            assert token in text, token
        for token in ("random", "blockwise", "hybrid"):
            assert token in text, token
        assert "A+" not in text
        assert (
            "continuous masked feature prediction" in text
            or "连续掩码特征预测" in text
        ), text[:80]
        assert "experimental" in text.lower() or "实验" in text
        # New-run migration notice and legacy resume rule.
        assert "0.50" in text and "0.30" in text and "auto" in text
        assert "0.7.0" in text


def test_pretrain_help_mentions_umap_metric_choices_and_extract_auto():
    result = runner.invoke(app, ["pretrain", "--help"])
    assert result.exit_code == 0
    assert "cosine" in result.output
    assert "euclidean" in result.output
    assert "backbone" in result.output.lower()
    assert "--no-disable-cross-view-loss" not in result.output
    assert "--no-compute-embedding-metrics" not in result.output


def test_pretrain_save_every_epochs_and_console_progress(tmp_path):
    csv_path = _make_tiny_pretrain_data(tmp_path)
    out_dir = tmp_path / "pretrain_save_every"
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(csv_path),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(out_dir),
            "--model-name",
            "vit_tiny_patch16_224",
            "--out-dim",
            "64",
            "--max-epochs",
            "2",
            "--save-every-epochs",
            "1",
            "--log-every-n-steps",
            "1",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--global-crop-size",
            "224",
            "--local-crop-size",
            "96",
            "--local-crops",
            "2",
            "--disable-embedding-metrics",
            "--device",
            "cpu",
        ],
    )
    assert result.exit_code == 0
    assert "[Info] Pretrain train: epoch_complete epoch=1/2" in result.output
    # Progress bars are terminal-only: nothing may reach the run log.
    assert "\r" not in (out_dir / "logs" / "pretrain.log").read_text(encoding="utf-8")
    assert (out_dir / "SSL_epoch_0001.pth").exists()
    assert (out_dir / "SSL_epoch_0002.pth").exists()
    assert (out_dir / "SSL_latest.pth").exists()


def test_pretrain_embedding_metrics_and_umap_toggle(tmp_path):
    records = []
    for i in range(10):
        Image.new("RGB", (224, 224), color=(i * 20, 30, 10)).save(
            tmp_path / f"img_{i}.jpg"
        )
        records.append({"image": f"img_{i}.jpg", "label": f"class_{i % 2}"})
    labeled_csv = tmp_path / "labeled.csv"
    pd.DataFrame(records).to_csv(labeled_csv, index=False)

    out_dir = tmp_path / "pretrain_metrics_on"
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(labeled_csv),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(out_dir),
            "--model-name",
            "vit_tiny_patch16_224",
            "--out-dim",
            "64",
            "--max-epochs",
            "1",
            "--save-every-epochs",
            "1",
            "--log-every-n-steps",
            "1",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--global-crop-size",
            "224",
            "--local-crop-size",
            "96",
            "--local-crops",
            "2",
            "--device",
            "cpu",
        ],
    )
    assert result.exit_code == 0
    assert (out_dir / "logs" / "metrics.pretrain.csv").exists()
    rows = list(csv.DictReader((out_dir / "logs" / "metrics.pretrain.csv").open(encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["split"] == "train"
    assert rows[0]["NMI"] != "" and rows[0]["train_loss"] != ""
    assert "lr" in rows[0] and "monitor" not in rows[0]
    assert "global_loss=" in result.output and "monitor=n/a" not in result.output
    assert "cos=" in result.output and "mom=" in result.output
    curves_path = out_dir / "logs" / "training_curves_pretrain.pdf"
    assert curves_path.exists() or "skip training curves" in result.output
    assert "unexpected keyword argument" not in result.output
    umap_epoch = out_dir / "logs" / "umap.train.epoch_0001.pdf"
    assert (
        umap_epoch.exists()
        or "Missing optional dependency 'umap-learn'" in result.output
    )

    out_dir_off = tmp_path / "pretrain_metrics_off"
    result_off = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(labeled_csv),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(out_dir_off),
            "--model-name",
            "vit_tiny_patch16_224",
            "--out-dim",
            "64",
            "--max-epochs",
            "1",
            "--save-every-epochs",
            "1",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--global-crop-size",
            "224",
            "--local-crop-size",
            "96",
            "--local-crops",
            "2",
            "--disable-embedding-metrics",
            "--device",
            "cpu",
        ],
    )
    assert result_off.exit_code == 0
    metrics_off = out_dir_off / "logs" / "metrics.pretrain.csv"
    assert metrics_off.exists()
    rows = list(csv.DictReader(metrics_off.open(encoding="utf-8")))
    assert rows == []


def test_pretrain_log_contains_command_params_and_stderr_on_error(
    tmp_path, monkeypatch
):
    def fake_run_pretrain(_args, *, pretrain_recipe=None):
        print("stdout-line")
        import sys

        sys.stderr.write("\x1b[31mstderr-line\x1b[0m\n")
        raise RuntimeError("boom")

    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain", fake_run_pretrain)

    out_dir = tmp_path / "pretrain_out"
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(out_dir),
        ],
    )
    assert result.exit_code != 0

    log_path = out_dir / "logs" / "pretrain.log"
    assert log_path.exists()
    log_text = log_path.read_text(encoding="utf-8")
    command_line = next(
        (line for line in log_text.splitlines() if line.startswith("Command:")), ""
    )
    assert "Command:" in log_text
    assert "otuformer pretrain" in log_text
    assert "--model-name" not in command_line
    assert "Parameters:" in log_text
    assert "model_name" in log_text
    assert "stdout-line" in log_text
    assert "stderr-line" in log_text
    assert "Traceback (most recent call last):" in log_text
    assert "RuntimeError: boom" in log_text


# The MPS CPU-fallback switch is armed by the package import, not by a command
# function: a late ``setdefault`` cannot take effect, so the CLI no longer sets
# it. tests/test_mps_fallback_timing.py proves the import-order contract against
# the real missing kernel, and it also asserts that no entry point sets it.


# ---- Resolution & preprocessing consistency (2026-09-07 plan) ----


@pytest.mark.parametrize("cmd", ["pretrain", "finetune", "extract", "export"])
def test_size_options_document_auto_and_examples(cmd):
    result = runner.invoke(app, [cmd, "--help"])
    assert result.exit_code == 0
    assert "auto" in result.output
    for example in ["224", "384", "448"]:
        assert example in result.output


def test_size_options_qualify_518_as_patch14_example():
    for cmd in ["pretrain", "finetune", "extract", "export"]:
        result = runner.invoke(app, [cmd, "--help"])
        assert result.exit_code == 0
        if "518" in result.output:
            assert "patch-14" in result.output


def test_extract_size_auto_and_explicit_parse(tmp_path, monkeypatch):
    seen = {}

    def fake_extract(**kwargs):
        seen["extract_size"] = kwargs["extract_size"]
        return pd.DataFrame({"id": [], "dim_0": []})

    monkeypatch.setattr("otuformer.embedding.extractor.extract_embeddings", fake_extract)

    _make_tiny_pretrain_data(tmp_path)
    checkpoint = _write_init_checkpoint(tmp_path / "source.pth")
    for flag in ["auto", "224"]:
        result = runner.invoke(
            app,
            [
                "extract",
                "--input-images-dir",
                str(tmp_path),
                "--out-dir",
                str(tmp_path / f"out_{flag}"),
                "--checkpoint",
                str(checkpoint),
                "--extract-size",
                flag,
            ],
        )
        assert result.exit_code == 0
        expected = None if flag == "auto" else 224
        assert seen["extract_size"] == expected


@pytest.mark.parametrize("flag", ["0", "abc", "-8"])
def test_extract_size_rejects_invalid_before_execution(tmp_path, flag):
    result = runner.invoke(
        app,
        [
            "extract",
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--extract-size",
            flag,
        ],
    )
    assert result.exit_code != 0
    assert "positive integer" in result.output


def test_global_crop_size_rejects_non_divisible_patch16(tmp_path):
    csv_path = _make_tiny_pretrain_data(tmp_path)
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(csv_path),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out"),
            "--global-crop-size",
            "518",
            "--max-epochs",
            "1",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--device",
            "cpu",
            "--disable-embedding-metrics",
        ],
    )
    assert result.exit_code != 0
    assert "518 is not divisible by patch size 16" in result.output
    assert "vit_tiny_patch16_224" in result.output


def test_pretrain_resume_rejects_changed_input_size(tmp_path):
    ckpt = _make_ckpt(tmp_path)  # 224 checkpoint
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--resume",
            str(ckpt),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out"),
            "--train-data",
            str(tmp_path / "data.csv"),
            "--global-crop-size",
            "384",
            "--out-dim",
            "64",
        ],
    )
    assert result.exit_code != 0
    assert "resume cannot change the input size" in result.output


def test_pretrain_resume_allows_equal_input_size(tmp_path, monkeypatch):
    _make_resume_pretrain_csv(tmp_path)
    ckpt = _make_ckpt(tmp_path)  # 224 checkpoint
    seen = {}

    def fake_run_pretrain(args, *, pretrain_recipe=None):
        seen["global_crop_size"] = args.global_crop_size

    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain", fake_run_pretrain)

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--resume",
            str(ckpt),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out"),
            "--train-data",
            str(tmp_path / "data.csv"),
            "--global-crop-size",
            "224",
            "--out-dim",
            "64",
        ],
    )
    assert result.exit_code == 0
    assert seen["global_crop_size"] == 224


def test_pretrain_auto_global_crop_size_forwards_none(tmp_path, monkeypatch):
    seen = {}

    def fake_run_pretrain(args, *, pretrain_recipe=None):
        seen["global_crop_size"] = args.global_crop_size
        seen["extract_size"] = args.extract_size

    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain", fake_run_pretrain)

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out"),
        ],
    )
    assert result.exit_code == 0
    assert seen["global_crop_size"] is None
    assert seen["extract_size"] is None


def test_export_imgsz_auto_and_explicit(tmp_path):
    ckpt = _make_ckpt(tmp_path)
    result = runner.invoke(
        app,
        [
            "export",
            "--checkpoint",
            str(ckpt),
            "--out-dir",
            str(tmp_path / "export_auto"),
            "--imgsz",
            "auto",
        ],
    )
    assert result.exit_code == 0
    assert (tmp_path / "export_auto" / "encoder.onnx").exists()

    result = runner.invoke(
        app,
        [
            "export",
            "--checkpoint",
            str(ckpt),
            "--out-dir",
            str(tmp_path / "export_224"),
            "--imgsz",
            "224",
        ],
    )
    assert result.exit_code == 0


def test_extract_help_documents_eval_transform():
    result = runner.invoke(app, ["extract", "--help"])
    assert result.exit_code == 0
    assert "eval-transform" in result.output
    assert "center-crop" in result.output
    assert "whole-specimen-pad" in result.output


def test_cam_help_documents_eval_transform():
    result = runner.invoke(app, ["cam", "--help"])
    assert result.exit_code == 0
    assert "eval-transform" in result.output
    assert "center-crop" in result.output
    assert "whole-specimen-pad" in result.output


def test_extract_rejects_invalid_eval_transform(tmp_path):
    out_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "extract",
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(out_dir),
            "--eval-transform",
            "bogus",
        ],
    )
    assert result.exit_code != 0
    assert "bogus" in result.output
    assert not out_dir.exists()


def test_cam_rejects_invalid_eval_transform(tmp_path):
    ckpt = _make_ckpt(tmp_path)
    result = runner.invoke(
        app,
        [
            "cam",
            "--checkpoint",
            str(ckpt),
            "--images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--eval-transform",
            "bogus",
        ],
    )
    assert result.exit_code != 0
    assert "bogus" in result.output


def test_extract_forwards_eval_transform(monkeypatch, tmp_path):
    seen = {}
    _write_init_checkpoint(tmp_path / "source.pth")

    def fake_extract(**kwargs):
        seen["eval_transform"] = kwargs["eval_transform"]
        return pd.DataFrame({"id": [], "dim_0": []})

    monkeypatch.setattr("otuformer.embedding.extractor.extract_embeddings", fake_extract)

    _make_tiny_pretrain_data(tmp_path)
    result = runner.invoke(
        app,
        [
            "extract",
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--eval-transform",
            "whole-specimen-pad",
            "--checkpoint",
            str(tmp_path / "source.pth"),
        ],
    )
    assert result.exit_code == 0
    assert seen["eval_transform"] == "whole-specimen-pad"


def test_extract_default_eval_transform_is_center_crop(monkeypatch, tmp_path):
    seen = {}

    def fake_extract(**kwargs):
        seen["eval_transform"] = kwargs["eval_transform"]
        return pd.DataFrame({"id": [], "dim_0": []})

    monkeypatch.setattr("otuformer.embedding.extractor.extract_embeddings", fake_extract)

    _make_tiny_pretrain_data(tmp_path)
    result = runner.invoke(
        app,
        [
            "extract",
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--checkpoint",
            str(_write_init_checkpoint(tmp_path / "source.pth")),
        ],
    )
    assert result.exit_code == 0
    assert seen["eval_transform"] == "center-crop"


def test_cam_forwards_eval_transform(monkeypatch, tmp_path):
    seen = {}

    def fake_run_cam(**kwargs):
        seen["eval_transform"] = kwargs["eval_transform"]
        (kwargs["out_dir"] / "figures").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("otuformer.vision.cam.run_cam", fake_run_cam)

    ckpt = _make_ckpt(tmp_path)
    result = runner.invoke(
        app,
        [
            "cam",
            "--checkpoint",
            str(ckpt),
            "--images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--eval-transform",
            "whole-specimen-pad",
        ],
    )
    assert result.exit_code == 0
    assert seen["eval_transform"] == "whole-specimen-pad"


def test_cam_forwards_save_npy_mode(monkeypatch, tmp_path):
    seen = []

    def fake_run_cam(**kwargs):
        seen.append(kwargs["save_npy"])

    monkeypatch.setattr("otuformer.vision.cam.run_cam", fake_run_cam)

    ckpt = _make_ckpt(tmp_path)
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    Image.new("RGB", (32, 32), (200, 200, 200)).save(images_dir / "one.png")

    default_result = runner.invoke(
        app,
        [
            "cam",
            "--checkpoint",
            str(ckpt),
            "--images-dir",
            str(images_dir),
            "--out-dir",
            str(tmp_path / "cam_default"),
        ],
    )
    raw_result = runner.invoke(
        app,
        [
            "cam",
            "--checkpoint",
            str(ckpt),
            "--images-dir",
            str(images_dir),
            "--out-dir",
            str(tmp_path / "cam_raw"),
            "--save-npy",
            "raw",
        ],
    )

    assert default_result.exit_code == 0
    assert raw_result.exit_code == 0
    assert seen == ["none", "raw"]


def test_cam_rejects_bare_or_unknown_save_npy(monkeypatch, tmp_path):
    def fake_run_cam(**_kwargs):
        raise AssertionError("run_cam must not be called for invalid --save-npy")

    monkeypatch.setattr("otuformer.vision.cam.run_cam", fake_run_cam)

    ckpt = _make_ckpt(tmp_path)
    base = [
        "cam",
        "--checkpoint",
        str(ckpt),
        "--images-dir",
        str(tmp_path),
        "--out-dir",
        str(tmp_path / "cam_invalid"),
    ]

    bare_result = runner.invoke(app, base + ["--save-npy"])
    unknown_result = runner.invoke(app, base + ["--save-npy", "bogus"])

    assert bare_result.exit_code != 0
    assert unknown_result.exit_code != 0
    assert "save-npy" in bare_result.output.lower()
    assert "save-npy" in unknown_result.output.lower()


def test_pretrain_local_crop_size_validated_against_patch(tmp_path):
    csv_path = _make_tiny_pretrain_data(tmp_path)
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(csv_path),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out"),
            "--local-crop-size",
            "97",
            "--max-epochs",
            "1",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--device",
            "cpu",
            "--disable-embedding-metrics",
        ],
    )
    assert result.exit_code != 0
    assert "97 is not divisible by patch size 16" in result.output
    assert "vit_tiny_patch16_224" in result.output


def test_pretrain_local_crops_zero_skips_local_size_validation(tmp_path):
    """--local-crops 0 never uses local_crop_size, so an invalid local size
    must not be rejected (mirrors the patch-14 + local_crops=0 config)."""
    csv_path = _make_tiny_pretrain_data(tmp_path)
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(csv_path),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out"),
            "--global-crop-size",
            "224",
            "--local-crop-size",
            "97",  # invalid for patch-16, but unused when local_crops=0
            "--local-crops",
            "0",
            "--max-epochs",
            "1",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--device",
            "cpu",
            "--disable-embedding-metrics",
        ],
    )
    assert result.exit_code == 0
    assert (tmp_path / "pretrain_out" / "SSL_latest.pth").exists()


# ---- Training augmentation CLI contract (2026-09-07 plan) ----


@pytest.mark.parametrize(
    ("command", "profiles", "default"),
    [
        ("pretrain", ["global-barcode", "color-robust", "legacy"], "global-barcode"),
        ("finetune", ["none", "conservative"], "none"),
    ],
)
def test_training_help_documents_augmentation_contract(command, profiles, default):
    result = runner.invoke(app, [command, "--help"])
    assert result.exit_code == 0
    output = result.output.lower()
    # Option help renders inside a bordered table, so a phrase can be split by a
    # border or a line wrap; normalize before matching the longer phrases.
    flat = " ".join(output.replace("│", " ").split())
    assert "--augmentation" in output
    assert "--orientation-policy" in output
    assert "invariant" in output and "sensitive" in output
    assert all(profile in output for profile in profiles)
    assert f"default for a new run: {default}" in flat
    assert "default for a new run: sensitive" in flat


def test_augmentation_completion_choices_match_dataset_constants():
    from otuformer.cli import (
        _FINETUNE_AUGMENTATION_CHOICES,
        _ORIENTATION_POLICY_CHOICES,
        _PRETRAIN_AUGMENTATION_CHOICES,
    )
    from otuformer.training.dataset import (
        FINETUNE_AUGMENTATIONS,
        ORIENTATION_POLICIES,
        PRETRAIN_AUGMENTATIONS,
    )

    assert _PRETRAIN_AUGMENTATION_CHOICES == PRETRAIN_AUGMENTATIONS
    assert _FINETUNE_AUGMENTATION_CHOICES == FINETUNE_AUGMENTATIONS
    assert _ORIENTATION_POLICY_CHOICES == ORIENTATION_POLICIES


def test_shell_completion_suggests_augmentation_values():
    from click.shell_completion import ShellComplete
    from typer.main import get_command

    complete = ShellComplete(
        get_command(app), {}, "otuformer", "_OTUFORMER_COMPLETE"
    ).get_completions

    def values(args):
        return [item.value for item in complete(args, "")]

    assert values(["pretrain", "--augmentation"]) == [
        "global-barcode",
        "color-robust",
        "legacy",
    ]
    assert values(["finetune", "--augmentation"]) == ["none", "conservative"]
    assert values(["pretrain", "--orientation-policy"]) == [
        "invariant",
        "sensitive",
    ]
    assert values(["finetune", "--orientation-policy"]) == [
        "invariant",
        "sensitive",
    ]


def test_pretrain_help_warns_about_color_robust_and_legacy():
    output = runner.invoke(app, ["pretrain", "--help"]).output.lower()
    assert "diagnostic" in output
    assert "metallic" in output
    assert "0.2.1" in output
    assert "new run" in output


def test_finetune_help_marks_conservative_experimental():
    output = runner.invoke(app, ["finetune", "--help"]).output.lower()
    assert "experimental" in output
    assert "new run" in output


def _write_augmented_pretrain_checkpoint(
    tmp_path,
    *,
    local_crop_size,
    local_crops,
    profile="global-barcode",
    policy="invariant",
    image_size=224,
    model_name="vit_tiny_patch16_224",
    patch_config=None,
):
    from otuformer.training.dataset import build_pretrain_augmentation_config
    from otuformer.vision.model import OTUFormerEncoder

    config = build_pretrain_augmentation_config(
        profile,
        image_size,
        local_crop_size,
        local_crops,
        orientation_policy=policy,
    )
    encoder = OTUFormerEncoder(
        model_name=model_name,
        out_dim=64,
        pretrained=False,
        img_size=image_size,
    )
    path = tmp_path / "augmented_resume.pth"
    torch.save(
        {
            "model_state_dict": encoder.state_dict(),
            "config": {
                "model_name": model_name,
                "out_dim": 64,
                "augmentation_profile": profile,
                "augmentation_config": config,
                **(patch_config or {}),
            },
            "args": {
                "global_crop_size": image_size,
                "local_crop_size": local_crop_size,
                "local_crops": local_crops,
            },
        },
        path,
    )
    return path


def test_pretrain_augmentation_argument_forwarding_defaults_to_none(
    tmp_path, monkeypatch
):
    seen = {}

    def fake_run_pretrain(args, *, pretrain_recipe=None):
        seen["augmentation"] = args.augmentation
        seen["orientation_policy"] = args.orientation_policy
        seen["local_crop_size"] = args.local_crop_size
        seen["local_crops"] = args.local_crops

    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain", fake_run_pretrain)

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen == {
        "augmentation": None,
        "orientation_policy": None,
        "local_crop_size": None,
        "local_crops": None,
    }


def test_pretrain_augmentation_argument_forwarding_explicit_values(
    tmp_path, monkeypatch
):
    seen = {}

    def fake_run_pretrain(args, *, pretrain_recipe=None):
        seen["augmentation"] = args.augmentation
        seen["orientation_policy"] = args.orientation_policy
        seen["local_crop_size"] = args.local_crop_size
        seen["local_crops"] = args.local_crops

    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain", fake_run_pretrain)

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_out"),
            "--augmentation",
            "legacy",
            "--orientation-policy",
            "sensitive",
            "--local-crop-size",
            "112",
            "--local-crops",
            "0",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen == {
        "augmentation": "legacy",
        "orientation_policy": "sensitive",
        "local_crop_size": 112,
        "local_crops": 0,
    }


def test_format_user_command_omits_unset_augmentation_flags(tmp_path, monkeypatch):
    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain",
        lambda _args, **kwargs: None,)

    def command_line(out_dir):
        log_text = (out_dir / "logs" / "pretrain.log").read_text(encoding="utf-8")
        return next(line for line in log_text.splitlines() if "Command:" in line)

    default_out = tmp_path / "format_default"
    default_result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(default_out),
        ],
    )
    assert default_result.exit_code == 0, default_result.output
    default_line = command_line(default_out)
    assert "--augmentation" not in default_line
    assert "--orientation-policy" not in default_line

    explicit_out = tmp_path / "format_explicit"
    explicit_result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(explicit_out),
            "--augmentation",
            "color-robust",
            "--orientation-policy",
            "invariant",
        ],
    )
    assert explicit_result.exit_code == 0, explicit_result.output
    explicit_line = command_line(explicit_out)
    assert "--augmentation color-robust" in explicit_line
    assert "--orientation-policy invariant" in explicit_line


def test_finetune_augmentation_argument_forwarding_defaults_to_none(
    tmp_path, monkeypatch
):
    seen = {}

    def fake_run_finetune(args, *, explicit_options=frozenset(), source_checkpoint=None):
        seen["augmentation"] = args.augmentation
        seen["orientation_policy"] = args.orientation_policy

    monkeypatch.setattr("otuformer.training.finetune_loop.run_finetune", fake_run_finetune)

    result = runner.invoke(
        app,
        [
            "finetune",
            "--train-data",
            str(tmp_path / "labels.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "finetune_out"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen == {"augmentation": None, "orientation_policy": None}


def test_finetune_augmentation_argument_forwarding_explicit_values(
    tmp_path, monkeypatch
):
    seen = {}

    def fake_run_finetune(args, *, explicit_options=frozenset(), source_checkpoint=None):
        seen["augmentation"] = args.augmentation
        seen["orientation_policy"] = args.orientation_policy

    monkeypatch.setattr("otuformer.training.finetune_loop.run_finetune", fake_run_finetune)

    result = runner.invoke(
        app,
        [
            "finetune",
            "--train-data",
            str(tmp_path / "labels.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "finetune_out"),
            "--augmentation",
            "conservative",
            "--orientation-policy",
            "sensitive",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen == {"augmentation": "conservative", "orientation_policy": "sensitive"}


def test_finetune_initialization_inherits_policy_but_not_profile(
    tmp_path, monkeypatch
):
    from otuformer.training import trainer

    ckpt = _write_augmented_pretrain_checkpoint(
        tmp_path,
        local_crop_size=96,
        local_crops=2,
        profile="color-robust",
        policy="sensitive",
    )
    seen = {}

    def fake_run_finetune(args, *, explicit_options=frozenset(), source_checkpoint=None):
        loaded = torch.load(ckpt, map_location="cpu", weights_only=False)
        seen["augmentation"] = args.augmentation
        seen["orientation_policy"] = args.orientation_policy
        seen["profile"] = finetune_loop_module._select_augmentation_profile(
            args.augmentation, None, stage="finetune"
        )
        seen["policy"] = finetune_loop_module._select_orientation_policy(
            args.orientation_policy, loaded, stage="finetune", resume=False
        )

    monkeypatch.setattr("otuformer.training.finetune_loop.run_finetune", fake_run_finetune)

    result = runner.invoke(
        app,
        [
            "finetune",
            "--checkpoint",
            str(ckpt),
            "--train-data",
            str(tmp_path / "labels.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "finetune_out"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["augmentation"] is None
    assert seen["orientation_policy"] is None
    assert seen["profile"] == "none"
    assert seen["policy"] == "sensitive"


@pytest.mark.parametrize(
    ("command", "flag", "value"),
    [
        ("pretrain", "--augmentation", "bogus"),
        ("pretrain", "--orientation-policy", "bogus"),
        ("finetune", "--augmentation", "bogus"),
        ("finetune", "--orientation-policy", "bogus"),
    ],
)
def test_training_augmentation_argument_rejects_invalid_before_training(
    tmp_path, monkeypatch, command, flag, value
):
    called = []
    monkeypatch.setattr(
        "otuformer.training.pretrain_loop.run_pretrain", lambda _args: called.append("p")
    )
    monkeypatch.setattr(
        "otuformer.training.finetune_loop.run_finetune", lambda _args, **_kw: called.append("f")
    )
    out_dir = tmp_path / "augmentation_out"

    result = runner.invoke(
        app,
        [
            command,
            "--train-data",
            str(tmp_path / "data.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(out_dir),
            flag,
            value,
        ],
    )

    assert result.exit_code != 0
    assert value in result.output
    assert called == []
    assert not out_dir.exists()


def test_pretrain_resume_inherits_saved_local_views_without_explicit_flags(
    tmp_path, monkeypatch
):
    from otuformer.training import trainer

    _make_resume_pretrain_csv(tmp_path)
    ckpt = _write_augmented_pretrain_checkpoint(
        tmp_path, local_crop_size=112, local_crops=0
    )
    seen = {}

    def fake_run_pretrain(args, *, pretrain_recipe=None):
        loaded = torch.load(ckpt, map_location="cpu", weights_only=False)
        seen["local_crop_size"] = args.local_crop_size
        seen["local_crops"] = args.local_crops
        seen["resolved"] = pretrain_recipe_module._resolve_pretrain_local_views(
            args.local_crop_size, args.local_crops, loaded
        )

    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain", fake_run_pretrain)

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--resume",
            str(ckpt),
            "--train-data",
            str(tmp_path / "data.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "resume_out"),
            "--out-dim",
            "64",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["local_crop_size"] is None
    assert seen["local_crops"] is None
    assert seen["resolved"] == (112, 0)


def test_pretrain_resume_rejects_conflicting_local_views(tmp_path):
    ckpt = _write_augmented_pretrain_checkpoint(
        tmp_path, local_crop_size=112, local_crops=0
    )

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--resume",
            str(ckpt),
            "--train-data",
            str(tmp_path / "data.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "resume_out"),
            "--local-crops",
            "6",
            "--out-dim",
            "64",
        ],
    )

    assert result.exit_code != 0
    # The conflict is a CLI parameter error raised before any output setup.
    assert isinstance(result.exception, (ValueError, SystemExit))
    assert "Cannot resume" in result.output
    assert not (tmp_path / "resume_out" / "SSL_latest.pth").exists()


class _DatasetCaptured(Exception):
    """Stop run_pretrain right after dataset construction."""


def test_run_pretrain_resume_inherits_new_style_augmentation_into_dataset(
    tmp_path, monkeypatch
):
    """run_pretrain must forward the profile, policy, and local-view settings
    inherited from a new-style checkpoint to the pretrain dataset."""
    from otuformer.training import trainer

    _make_resume_pretrain_csv(tmp_path)
    ckpt = _write_augmented_pretrain_checkpoint(
        tmp_path,
        local_crop_size=112,
        local_crops=3,
        profile="color-robust",
        policy="sensitive",
    )
    seen = {}

    def capturing_multi_crop_dataset(**kwargs):
        seen.update(kwargs)
        raise _DatasetCaptured

    monkeypatch.setattr(pretrain_loop_module, "MultiCropDataset", capturing_multi_crop_dataset)

    args = argparse.Namespace(
        seed=42,
        cpus=1,
        device="cpu",
        out_dir=str(tmp_path / "resume_out"),
        resume=str(ckpt),
        train_data=str(tmp_path / "data.csv"),
        input_images_dir=str(tmp_path),
        model_name="vit_tiny_patch16_224",
        out_dim=64,
        global_crop_size=None,
        augmentation=None,
        orientation_policy=None,
        local_crop_size=None,
        local_crops=None,
        batch_size=2,
        num_workers=0,
    )
    with pytest.raises(_DatasetCaptured):
        pretrain_loop_module.run_pretrain(args)

    assert seen["augmentation_profile"] == "color-robust"
    assert seen["orientation_policy"] == "sensitive"
    assert seen["local_crop_size"] == 112
    assert seen["local_crops"] == 3
    assert seen["global_crop_size"] == 224


def test_export_forwards_model_name(monkeypatch, tmp_path):
    seen = {}

    def fake_export(**kwargs):
        seen.update(kwargs)
        return {"model_name": kwargs["model_name"], "out_dim": 8, "validated": False}

    monkeypatch.setattr("otuformer.vision.export.export_to_onnx", fake_export)
    # The pre-output preparation reads the checkpoint; this test owns forwarding.
    monkeypatch.setattr(
        "otuformer.vision.export._prepare_embedding_export", lambda *a, **k: {}
    )
    result = runner.invoke(
        app,
        [
            "export",
            "--checkpoint", str(tmp_path / "source.pth"),
            "--out-dir", str(tmp_path / "out"),
            "--model-name", "vit_small_patch16_224",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["model_name"] == "vit_small_patch16_224"


def test_cam_forwards_model_name(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr("otuformer.vision.cam.run_cam", lambda **kwargs: seen.update(kwargs))
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    result = runner.invoke(
        app,
        [
            "cam",
            "--checkpoint", str(tmp_path / "source.pth"),
            "--images-dir", str(images_dir),
            "--out-dir", str(tmp_path / "out"),
            "--device", "cpu",
            "--model-name", "vit_small_patch16_224",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["model_name"] == "vit_small_patch16_224"


class _ForeignCommandlineSource:
    """Mimics a foreign (vendored-Click) ParameterSource enum member."""

    name = "COMMANDLINE"


class _ForeignContext:
    """Duck-typed context whose source object is not click.core.ParameterSource."""

    def __init__(self, commandline_names):
        self._commandline_names = set(commandline_names)

    def get_parameter_source(self, name):
        return _ForeignCommandlineSource() if name in self._commandline_names else None


def test_format_user_command_accepts_foreign_parameter_source():
    from otuformer.cli import format_user_command

    ctx = _ForeignContext(["train_data", "out_dir"])
    command = format_user_command(
        ctx,
        {"train_data": "images.csv", "out_dir": "runs/x", "max_epochs": 5},
        "pretrain",
    )

    assert "--train-data images.csv" in command
    assert "--out-dir runs/x" in command
    assert "--max-epochs" not in command


def test_format_user_command_renders_boolean_flags_without_a_value():
    """A copied log command must not contain ``--flag true``."""
    from otuformer.cli import format_user_command

    ctx = _ForeignContext(["overwrite", "resume"])
    command = format_user_command(
        ctx, {"overwrite": True, "resume": False, "out_dir": "runs/x"}, "extract"
    )

    assert command.startswith("otuformer extract ")
    assert "--overwrite" in command.split()
    assert "--overwrite true" not in command
    assert "--resume" not in command


def test_format_user_command_quotes_values_a_shell_would_split():
    from otuformer.cli import format_user_command

    ctx = _ForeignContext(["input_images_dir"])
    command = format_user_command(
        ctx, {"input_images_dir": "/tmp/images with spaces"}, "pretrain"
    )

    assert command == "otuformer pretrain --input-images-dir '/tmp/images with spaces'"


def test_source_helper_recognizes_foreign_commandline_enum():
    from otuformer.cli import source_is_commandline

    assert source_is_commandline(_ForeignCommandlineSource()) is True
    assert source_is_commandline(None) is False

    class DefaultSource:
        name = "DEFAULT"

    assert source_is_commandline(DefaultSource()) is False


def test_cli_modules_do_not_couple_to_external_click():
    package_root = Path(__file__).resolve().parents[2] / "src" / "otuformer"
    cli_dir = package_root / "cli"
    # The runtime schema module shares the CLI's framework-independence contract.
    candidates = sorted(cli_dir.glob("*.py")) + [package_root / "cli_schema.py"]
    offenders = {}
    for path in candidates:
        text = path.read_text(encoding="utf-8")
        if (
            re.search(r"^\s*(?:import click|from click\b)", text, re.MULTILINE)
            or "click.Choice" in text
            or "click.core" in text
        ):
            offenders[path.name] = text.count("click")
    assert offenders == {}


def test_cam_help_lists_native_choice_values():
    result = runner.invoke(app, ["cam", "--help"])
    assert result.exit_code == 0, result.output
    # Typer's rich help inserts box-drawing column separators mid-phrase.
    flat = " ".join(re.sub(r"[\u2500-\u257f]", " ", result.output).split())
    assert "cnn, vit" in flat
    assert "png, jpg, pdf" in flat
    assert "auto, cpu, cuda, mps" in flat


def test_cam_option_validator_accepts_valid_values():
    from otuformer.cli.cam import _validate_cam_options

    _validate_cam_options(
        cam_method="gradcam",
        arch=None,
        fig_format="png",
        save_npy="none",
        eval_transform="center-crop",
        device="auto",
    )
    _validate_cam_options(
        cam_method="eigencam",
        arch="vit",
        fig_format="pdf",
        save_npy="normalized",
        eval_transform="whole-specimen-pad",
        device="mps",
    )


@pytest.mark.parametrize(
    "overrides, offending",
    [
        ({"cam_method": "bogus"}, "bogus"),
        ({"arch": "bogus"}, "bogus"),
        ({"fig_format": "bogus"}, "bogus"),
        ({"save_npy": "bogus"}, "bogus"),
        ({"eval_transform": "bogus"}, "bogus"),
        ({"device": "bogus"}, "bogus"),
    ],
)
def test_cam_option_validator_rejects_invalid_values(overrides, offending):
    from otuformer.cli.cam import _validate_cam_options

    kwargs = {
        "cam_method": "gradcam",
        "arch": "cnn",
        "fig_format": "png",
        "save_npy": "none",
        "eval_transform": "center-crop",
        "device": "auto",
    }
    kwargs.update(overrides)

    with pytest.raises(typer.BadParameter) as excinfo:
        _validate_cam_options(**kwargs)

    assert offending in str(excinfo.value)


def test_cam_invalid_native_choice_fails_before_output_dir(tmp_path):
    ckpt = _make_ckpt(tmp_path)
    out_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "cam",
            "--checkpoint",
            str(ckpt),
            "--images-dir",
            str(tmp_path),
            "--out-dir",
            str(out_dir),
            "--device",
            "bogus",
        ],
    )

    assert result.exit_code != 0
    assert "bogus" in result.output
    assert not out_dir.exists()


def test_extract_option_validator_rejects_invalid_eval_transform():
    from otuformer.cli.extract import _validate_extract_options

    _validate_extract_options(eval_transform="center-crop")
    _validate_extract_options(eval_transform="whole-specimen-pad")

    with pytest.raises(typer.BadParameter) as excinfo:
        _validate_extract_options(eval_transform="bogus")

    assert "bogus" in str(excinfo.value)


def _write_extract_fixture(tmp_path, labels):
    ckpt = _make_ckpt(tmp_path)
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    names = sorted({name for name in labels})
    for index, name in enumerate(names):
        Image.new("RGB", (224, 224), color=(index * 30, 20, 10)).save(img_dir / name)
    csv_path = tmp_path / "labels.csv"
    pd.DataFrame(
        {"image": list(labels), "label": ["a" if i % 2 == 0 else "b" for i in range(len(labels))]}
    ).to_csv(csv_path, index=False)
    return ckpt, img_dir, csv_path


def test_extract_metrics_include_balanced_probe_and_empty_unavailable_values(tmp_path):
    labels = [f"img_{i}.jpg" for i in range(6)]
    ckpt, img_dir, csv_path = _write_extract_fixture(tmp_path, labels)

    result = runner.invoke(
        app,
        [
            "extract",
            "--checkpoint",
            str(ckpt),
            "--input-images-dir",
            str(img_dir),
            "--label-csv",
            str(csv_path),
            "--out-dir",
            str(tmp_path / "extract_metrics"),
            "--extract-size",
            "224",
            "--batch-size",
            "6",
            "--num-workers",
            "0",
            "--device",
            "cpu",
            "--disable-umap",
        ],
    )
    assert result.exit_code == 0, result.output

    metrics = pd.read_csv(tmp_path / "extract_metrics" / "metrics.csv")
    values = dict(zip(metrics["metric"], metrics["value"]))

    from otuformer.training.reporting import EnhancedMetricsLogger

    trainer_logger = EnhancedMetricsLogger(tmp_path / "trainer_fields.csv")
    from otuformer.training.reporting import _ENHANCED_METRIC_FIELDS

    expected_keys = set(_ENHANCED_METRIC_FIELDS)
    assert expected_keys <= set(values)

    assert float(values["Linear_Probing_Acc"]) >= 0.0
    assert float(values["Linear_Probing_Balanced_Acc"]) >= 0.0
    assert pd.isna(values["kNN_Acc_k20"])
    assert pd.isna(values["Recall@10"])


def test_extract_rejects_duplicate_label_images(tmp_path):
    labels = ["img_0.jpg", "img_0.jpg", "img_1.jpg"]
    ckpt, img_dir, csv_path = _write_extract_fixture(tmp_path, labels)

    result = runner.invoke(
        app,
        [
            "extract",
            "--checkpoint",
            str(ckpt),
            "--input-images-dir",
            str(img_dir),
            "--label-csv",
            str(csv_path),
            "--out-dir",
            str(tmp_path / "extract_dupes"),
            "--extract-size",
            "224",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--device",
            "cpu",
            "--disable-umap",
        ],
    )

    assert result.exit_code != 0
    # The shared reader names the duplicate key itself rather than a generic message.
    assert "duplicate_image_key" in result.output


# --- v0.8.0 loss CLI validation ---------------------------------------------


def _write_init_checkpoint(path, *, model_name="vit_tiny_patch16_224", out_dim=16):
    """A minimal but genuine SSL initialization checkpoint.

    The encoder state is a real ``OTUFormerEncoder`` state dict (built once and
    cached), so the fixture is loadable by the real trainer and cannot make a
    mocked test pass on metadata the trainer would reject.
    """
    torch.save(
        {
            "model_state_dict": {
                key: value.clone() for key, value in _init_checkpoint_state().items()
            },
            "config": {
                "model_name": model_name,
                "out_dim": out_dim,
                "image_size": 32,
            },
        },
        path,
    )
    return path


@functools.lru_cache(maxsize=1)
def _init_checkpoint_state():
    from otuformer.vision.model import OTUFormerEncoder

    return OTUFormerEncoder(
        model_name="vit_tiny_patch16_224", out_dim=16, pretrained=False, img_size=32
    ).state_dict()


@functools.lru_cache(maxsize=1)
def _arcface_checkpoint_state():
    """A real fine-tune encoder state: backbone plus an ArcFaceEmbeddingHead."""
    from otuformer.vision.model import ArcFaceEmbeddingHead, OTUFormerEncoder

    encoder = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224", out_dim=16, pretrained=False, img_size=32
    )
    encoder.projector = ArcFaceEmbeddingHead(encoder.backbone.num_features, 16)
    return encoder.state_dict()


@functools.lru_cache(maxsize=1)
def _supcon_resume_optimizer_state():
    """A real v0.8.0 SupCon optimizer state: frozen backbone plus projector.

    Built through the production layout so the fixture restores with
    ``optimizer.load_state_dict`` instead of merely declaring a group count.
    """
    from otuformer.training import trainer
    from otuformer.training.loss import SupConLoss
    from otuformer.vision.model import ArcFaceEmbeddingHead, OTUFormerEncoder

    encoder = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224", out_dim=16, pretrained=False, img_size=32
    )
    encoder.projector = ArcFaceEmbeddingHead(encoder.backbone.num_features, 16)
    finetune_loop_module._freeze_backbone_blocks(encoder, 0.7)
    optimizer = finetune_loop_module._build_finetune_optimizer_for_layout(
        "v080_supcon",
        encoder,
        SupConLoss(temperature=0.07),
        3e-5,
        None,
        1e-4,
    )
    return optimizer.state_dict()


def _write_supcon_resume_checkpoint(path):
    """A genuinely resumable v0.8.0 SupCon checkpoint: arcface head, no classifier."""
    torch.save(
        {
            "model_state_dict": {
                key: value.clone()
                for key, value in _arcface_checkpoint_state().items()
            },
            "config": {
                "model_name": "vit_tiny_patch16_224",
                "out_dim": 16,
                "metric_embed_dim": 16,
                "image_size": 32,
                "embedding_head": "arcface_mlp_512",
                "loss": "supcon",
                "supcon_temperature": 0.07,
                "optimizer_groups": "v080_supcon",
                "freeze_ratio": 0.7,
            },
            "loss_state_dict": {},
            "optimizer": _supcon_resume_optimizer_state(),
            "epoch": 0,
        },
        path,
    )
    return path


def test_supcon_resume_fixture_is_a_real_resumable_source(tmp_path):
    from otuformer.training import trainer
    from otuformer.training.loss import SupConLoss
    from otuformer.vision.model import ArcFaceEmbeddingHead, OTUFormerEncoder

    path = _write_supcon_resume_checkpoint(tmp_path / "supcon.pth")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    encoder = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224", out_dim=16, pretrained=False, img_size=32
    )
    encoder.projector = ArcFaceEmbeddingHead(encoder.backbone.num_features, 16)
    # strict=True proves the fixture is a complete, loadable fine-tune source.
    encoder.load_state_dict(checkpoint["model_state_dict"], strict=True)
    assert finetune_loop_module._classify_finetune_source(checkpoint) == "v080"
    assert (
        finetune_loop_module._finetune_optimizer_layout(checkpoint, True, "supcon")
        == "v080_supcon"
    )
    # The recorded optimizer must actually restore into the rebuilt layout;
    # the real resume path calls exactly this load.
    finetune_loop_module._freeze_backbone_blocks(encoder, 0.7)
    optimizer = finetune_loop_module._build_finetune_optimizer_for_layout(
        "v080_supcon",
        encoder,
        SupConLoss(temperature=0.07),
        3e-5,
        None,
        1e-4,
    )
    optimizer.load_state_dict(checkpoint["optimizer"])


def test_init_checkpoint_fixture_is_a_loadable_ssl_source(tmp_path):
    from otuformer.vision.model import OTUFormerEncoder

    path = _write_init_checkpoint(tmp_path / "init.pth")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    assert checkpoint["model_state_dict"]
    # strict=True proves the fixture is a complete, real encoder checkpoint
    # rather than metadata that only the preflight accepts.
    OTUFormerEncoder(
        model_name="vit_tiny_patch16_224", out_dim=16, pretrained=False, img_size=32
    ).load_state_dict(checkpoint["model_state_dict"], strict=True)


def _finetune_cli_argv(tmp_path, *extra, out_dir=None, checkpoint=None):
    if checkpoint is None:
        # The preflight now reads --checkpoint before creating any output, so a
        # valid initialization source must exist for the default invocation.
        checkpoint = _write_init_checkpoint(tmp_path / "source.pth")
    return [
        "finetune",
        "--checkpoint",
        str(checkpoint),
        "--train-data",
        str(tmp_path / "labels.csv"),
        "--input-images-dir",
        str(tmp_path),
        "--out-dir",
        str(out_dir if out_dir is not None else tmp_path / "ft_out"),
        *extra,
    ]


@pytest.mark.parametrize(
    "extra",
    [
        ["--loss", "bogus"],
        ["--loss", "supcon", "--subcenters", "3"],
        ["--loss", "arcface", "--supcon-temperature", "0.1"],
        ["--loss", "subcenter-arcface", "--compact-weight", "0.2"],
        ["--loss", "subcenter-arcface", "--subcenters", "9"],
        ["--loss", "subcenter-arcface-compact", "--subcenters", "9"],
        ["--loss", "subcenter-arcface", "--subcenters", "0"],
        ["--loss", "supcon", "--supcon-temperature", "0"],
        ["--loss", "subcenter-arcface-compact", "--compact-weight", "-0.1"],
    ],
)
def test_finetune_loss_option_rejects_invalid_before_creating_output(tmp_path, extra):
    out_dir = tmp_path / "ft_out"
    result = runner.invoke(app, _finetune_cli_argv(tmp_path, *extra, out_dir=out_dir))

    assert result.exit_code != 0, result.output
    assert not out_dir.exists()
    assert not (out_dir / "logs" / "finetune.log").exists()


def test_finetune_compact_accepts_k_above_two(tmp_path, monkeypatch):
    seen = {}

    def fake_run_finetune(args, *, explicit_options=frozenset(), source_checkpoint=None):
        seen["subcenters"] = args.subcenters

    monkeypatch.setattr("otuformer.training.finetune_loop.run_finetune", fake_run_finetune)
    result = runner.invoke(
        app,
        _finetune_cli_argv(
            tmp_path, "--loss", "subcenter-arcface-compact", "--subcenters", "3"
        ),
    )

    assert result.exit_code == 0, result.output
    assert seen["subcenters"] == 3


def test_finetune_loss_mode_forwards_explicit_options_without_namespace_markers(
    tmp_path, monkeypatch
):
    seen = {}

    def fake_run_finetune(args, *, explicit_options=frozenset(), source_checkpoint=None):
        seen["args"] = args
        seen["explicit"] = set(explicit_options)

    monkeypatch.setattr("otuformer.training.finetune_loop.run_finetune", fake_run_finetune)
    result = runner.invoke(
        app,
        _finetune_cli_argv(
            tmp_path, "--loss", "supcon", "--supcon-temperature", "0.1"
        ),
    )

    assert result.exit_code == 0, result.output
    assert seen["explicit"] == {"loss", "supcon_temperature"}
    assert "explicit_options" not in vars(seen["args"])
    dumped = result.output.split("Parameters:", 1)[1]
    assert "explicit_options" not in dumped
    assert "supcon_temperature" in dumped


def test_pretrain_log_records_requested_auto_and_none_keywords(tmp_path, monkeypatch):
    """An auto/none default must read as its keyword, not as the internal None."""
    seen = {}

    def fake_run_pretrain(ns, *, pretrain_recipe=None):
        seen.update(vars(ns))

    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain", fake_run_pretrain)

    out_dir = tmp_path / "pretrain_auto"
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0, result.output

    log_text = (out_dir / "logs" / "pretrain.log").read_text(encoding="utf-8")
    assert '"global_crop_size": "auto"' in log_text
    assert '"extract_size": "auto"' in log_text
    assert '"register_tokens": "none"' in log_text
    # The core layer keeps the normalized form that resolution depends on.
    assert seen["global_crop_size"] is None
    assert seen["extract_size"] is None
    assert seen["register_tokens"] is None


def test_finetune_loss_mode_defaults_to_no_explicit_options(tmp_path, monkeypatch):
    seen = {}

    def fake_run_finetune(args, *, explicit_options=frozenset(), source_checkpoint=None):
        seen["explicit"] = set(explicit_options)

    monkeypatch.setattr("otuformer.training.finetune_loop.run_finetune", fake_run_finetune)
    result = runner.invoke(app, _finetune_cli_argv(tmp_path))

    assert result.exit_code == 0, result.output
    assert seen["explicit"] == set()
    dumped = result.output.split("Parameters:", 1)[1]
    assert '"extract_size": "auto"' in dumped


def test_pretrain_command_replay_keeps_the_disable_metrics_switch(tmp_path, monkeypatch):
    """The replay line must show the CLI switch, not its inverted core argument."""
    monkeypatch.setattr("otuformer.training.pretrain_loop.run_pretrain",
        lambda _ns, **kwargs: None,)

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data",
            str(tmp_path / "images.csv"),
            "--input-images-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "pretrain_no_metrics"),
            "--disable-embedding-metrics",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "--disable-embedding-metrics" in result.output


def test_finetune_command_replay_keeps_explicit_auto_extract_size(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "otuformer.training.finetune_loop.run_finetune", lambda *_a, **_k: None
    )
    result = runner.invoke(
        app, _finetune_cli_argv(tmp_path, "--extract-size", "auto")
    )

    assert result.exit_code == 0, result.output
    assert "--extract-size auto" in result.output


def test_finetune_cli_reads_a_resume_checkpoint_once(tmp_path, monkeypatch):
    """Inheritance and source preflight share one deserialization of the file."""
    import otuformer.utils.checkpoint as checkpoint_module

    _make_tiny_finetune_data(tmp_path)
    first = runner.invoke(
        app,
        [
            "finetune",
            "--checkpoint", str(_write_init_checkpoint(tmp_path / "source.pth")),
            "--train-data", str(tmp_path / "labels.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "ft_first"),
            "--model-name", "vit_tiny_patch16_224",
            "--metric-embed-dim", "16",
            "--finetune-epochs", "1",
            "--batch-size", "2",
            "--num-workers", "0",
            "--device", "cpu",
            "--disable-embedding-metrics",
        ],
    )
    assert first.exit_code == 0, first.output
    resume = tmp_path / "ft_first" / "finetune_latest.pth"
    saved = torch.load(resume, map_location="cpu", weights_only=False)
    saved["epoch"] = 0
    saved["config"]["finetune_epochs"] = 2
    torch.save(saved, resume)

    loads = []
    real_load = checkpoint_module.load_checkpoint

    def counting_load(path):
        loads.append(str(path))
        return real_load(path)

    monkeypatch.setattr(checkpoint_module, "load_checkpoint", counting_load)
    monkeypatch.setattr(
        "otuformer.training.finetune_loop.run_finetune", lambda *a, **k: None
    )

    result = runner.invoke(
        app,
        [
            "finetune",
            "--resume", str(resume),
            "--train-data", str(tmp_path / "labels.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "ft_second"),
            "--device", "cpu",
        ],
    )

    assert result.exit_code == 0, result.output
    assert loads.count(str(resume)) == 1


def test_finetune_resume_rejects_legacy_compact_k_conflict_before_output(tmp_path):
    """A compact checkpoint with subcenters=None was trained at the fixed K=2.

    An explicit conflicting --subcenters must be rejected by the CLI preflight,
    before prepare_output_dir creates anything on disk.
    """
    checkpoint = tmp_path / "legacy_compact.pth"
    torch.save(
        {
            "model_state_dict": {
                key: value.clone()
                for key, value in _arcface_checkpoint_state().items()
            },
            "config": {
                "model_name": "vit_tiny_patch16_224",
                "out_dim": 16,
                "metric_embed_dim": 16,
                "image_size": 32,
                "embedding_head": "arcface_mlp_512",
                "loss": "subcenter-arcface-compact",
                "compact_weight": 0.1,
                "compact_cap": 0.5,
                "optimizer_groups": "v080_prototype",
                "freeze_ratio": 0.7,
            },
            "loss_state_dict": {"head.weight": torch.zeros(2, 2, 16)},
            "optimizer": {"state": {}, "param_groups": [{}, {}, {}]},
            "epoch": 0,
        },
        checkpoint,
    )

    out_dir = tmp_path / "legacy_compact_out"
    result = runner.invoke(
        app,
        _finetune_cli_argv(
            tmp_path,
            "--resume",
            str(checkpoint),
            "--subcenters",
            "3",
            out_dir=out_dir,
        ),
    )

    assert result.exit_code != 0, result.output
    assert "subcenters" in result.output
    assert not out_dir.exists()
    assert not (out_dir / "logs" / "finetune.log").exists()


def test_finetune_loss_mode_supcon_resume_requires_matching_temperature(
    tmp_path, monkeypatch
):
    checkpoint = _write_supcon_resume_checkpoint(tmp_path / "supcon_ft.pth")
    calls = []

    def fake_run_finetune(
        args, *, explicit_options=frozenset(), source_checkpoint=None
    ):
        calls.append(set(explicit_options))

    monkeypatch.setattr("otuformer.training.finetune_loop.run_finetune", fake_run_finetune)

    equal_out = tmp_path / "equal_out"
    equal = runner.invoke(
        app,
        _finetune_cli_argv(
            tmp_path, "--resume", str(checkpoint), "--supcon-temperature", "0.07",
            out_dir=equal_out,
        ),
    )
    assert equal.exit_code == 0, equal.output
    assert calls == [{"supcon_temperature"}]

    conflict_out = tmp_path / "conflict_out"
    conflict = runner.invoke(
        app,
        _finetune_cli_argv(
            tmp_path, "--resume", str(checkpoint), "--supcon-temperature", "0.1",
            out_dir=conflict_out,
        ),
    )
    assert conflict.exit_code != 0, conflict.output
    assert not conflict_out.exists()


def test_finetune_loss_mode_resume_preflight_rejects_bad_sources_before_output(
    tmp_path,
):
    ssl = tmp_path / "SSL_latest.pth"
    torch.save(
        {
            "model_state_dict": {"projector.net.0.weight": torch.zeros(4, 4)},
            "optimizer": {"state": {}, "param_groups": [{}]},
            "epoch": 3,
            "args": {"model_name": "m"},
            "config": {"model_name": "m", "out_dim": 16},
        },
        ssl,
    )
    ref_script = tmp_path / "ref_script.pth"
    torch.save({"model": {}, "loss_func": {}}, ref_script)
    bad_layout = tmp_path / "bad_layout.pth"
    torch.save(
        {
            "model_state_dict": _init_checkpoint_state(),
            "config": {"loss": "arcface", "embedding_head": "arcface_mlp_512"},
            "loss_state_dict": {"head.weight": torch.zeros(2, 16)},
            "optimizer": {"state": {}, "param_groups": [{}]},
        },
        bad_layout,
    )
    # A v0.8.0 source without any model state must fail before any output too.
    no_model_state = tmp_path / "no_model_state.pth"
    torch.save(
        {
            "config": {"loss": "supcon", "embedding_head": "arcface_mlp_512"},
            "loss_state_dict": {},
            "optimizer": {"state": {}, "param_groups": [{}, {}]},
        },
        no_model_state,
    )

    for index, source in enumerate(
        (ssl, ref_script, bad_layout, no_model_state)
    ):
        out_dir = tmp_path / f"preflight_out_{index}"
        result = runner.invoke(
            app,
            _finetune_cli_argv(tmp_path, "--resume", str(source), out_dir=out_dir),
        )

        assert result.exit_code != 0, result.output
        assert not out_dir.exists()
        assert not (out_dir / "logs" / "finetune.log").exists()


def test_finetune_loss_mode_resume_hands_the_preloaded_checkpoint_to_the_trainer(
    tmp_path, monkeypatch
):
    source = tmp_path / "preloaded.pth"
    torch.save(
        {
            "model_state_dict": {
                key: value.clone()
                for key, value in _arcface_checkpoint_state().items()
            },
            "config": {
                "model_name": "vit_tiny_patch16_224",
                "out_dim": 16,
                "metric_embed_dim": 16,
                "image_size": 32,
                "embedding_head": "arcface_mlp_512",
                "loss": "arcface",
                "optimizer_groups": "v080_prototype",
            },
            "loss_state_dict": {"head.weight": torch.zeros(2, 16)},
            "optimizer": {"state": {}, "param_groups": [{}, {}, {}]},
        },
        source,
    )
    seen = {}

    def fake_run_finetune(
        args, *, explicit_options=frozenset(), source_checkpoint=None
    ):
        # The handoff is the only channel now: it carries the payload and the
        # path it came from, so the runner can bind it.
        seen["handoff"] = args.finetune_handoff

    monkeypatch.setattr("otuformer.training.finetune_loop.run_finetune", fake_run_finetune)
    result = runner.invoke(app, _finetune_cli_argv(tmp_path, "--resume", str(source)))

    assert result.exit_code == 0, result.output
    # The preflight read is handed over instead of being repeated in the trainer.
    handoff = seen["handoff"]
    assert handoff.source_path == str(source)
    assert "model_state_dict" in handoff.source_checkpoint
    assert handoff.loss_config["loss"]


def test_finetune_loss_mode_checkpoint_preflight_rejects_bad_sources_before_output(
    tmp_path,
):
    """The decision table also applies to new-run --checkpoint sources."""
    ambiguous = tmp_path / "ambiguous.pth"
    torch.save({"loss_state_dict": {}}, ambiguous)
    ref_script = tmp_path / "init_ref_script.pth"
    torch.save({"model": {}, "loss_func": {}}, ref_script)

    for index, source in enumerate((ambiguous, ref_script, tmp_path / "missing.pth")):
        out_dir = tmp_path / f"init_preflight_out_{index}"
        result = runner.invoke(
            app,
            _finetune_cli_argv(tmp_path, out_dir=out_dir, checkpoint=source),
        )

        assert result.exit_code != 0, result.output
        assert not out_dir.exists()
        assert not (out_dir / "logs" / "finetune.log").exists()


def test_finetune_loss_mode_preflight_rejects_weightless_init_source(tmp_path):
    """A checkpoint without encoder weights is not a valid SSL initialization."""
    weightless = tmp_path / "weightless.pth"
    torch.save({}, weightless)
    empty_state = tmp_path / "empty_state.pth"
    torch.save({"model_state_dict": {}}, empty_state)

    for index, source in enumerate((weightless, empty_state)):
        out_dir = tmp_path / f"weightless_out_{index}"
        result = runner.invoke(
            app,
            _finetune_cli_argv(
                tmp_path, out_dir=out_dir, checkpoint=source
            ),
        )

        assert result.exit_code != 0, result.output
        assert not out_dir.exists()
        assert not (out_dir / "logs" / "finetune.log").exists()


def test_finetune_help_names_loss_modes_and_flag_applicability():
    result = runner.invoke(app, ["finetune", "--help"])

    assert result.exit_code == 0
    output = result.output
    for mode in (
        "arcface",
        "supcon",
        "subcenter-arcface",
        "subcenter-arcface-compact",
    ):
        assert mode in output
    for flag in ("--subcenters", "--compact-weight", "--supcon-temperature"):
        assert flag in output
    # The rendered help wraps inside a bordered panel, so drop borders and
    # normalize spaces before matching the K range.
    from otuformer.constants import MAX_SUBCENTERS, MIN_SUBCENTERS

    normalized = " ".join(output.replace("│", " ").split())
    assert f"an integer from {MIN_SUBCENTERS} to {MAX_SUBCENTERS}" in normalized
    # The command description is not ArcFace-only anymore.
    assert "Supervised metric-learning fine-tuning" in normalized
    assert "ArcFace metric learning fine-tuning" not in normalized
    assert "benchmark" not in output.lower()


def _finetune_param_names() -> set[str]:
    import inspect

    from otuformer.cli import finetune as finetune_module

    callback = finetune_module.app.registered_callback.callback
    return {
        name for name in inspect.signature(callback).parameters if name != "ctx"
    }


def test_finetune_help_documents_pseudo_and_long_tail_options():
    result = runner.invoke(app, ["finetune", "--help"])
    assert result.exit_code == 0
    for flag in (
        "--long-tail",
        "--pseudo-label-from",
        "--pseudo-similarity-floor",
        "--pseudo-min-gap",
        "--pseudo-neighbors",
        "--pseudo-cap-multiplier",
        "--pseudo-absolute-cap",
    ):
        assert flag in result.output
    assert "[default: 0.75]" in result.output
    assert "[default: 15]" in result.output
    assert "[default: 50]" in result.output
    # Typer/rich hard-wraps help text with panel borders; normalize before matching.
    normalized = " ".join(result.output.replace("│", " ").split()).lower()
    assert "not a probability" in normalized
    assert "higher rejects more" in normalized
    assert "asymmetric own-class-excluded mutual-knn" in normalized
    assert "omitted experiment options inherit finetune#1 resolved values" in normalized

def test_finetune_param_classification_is_complete():
    from otuformer.cli.finetune import (
        DERIVED_IDENTITY_KEYS,
        EXPERIMENT_IDENTITY_KEYS,
        PARAM_CLASSIFICATION,
    )

    names = _finetune_param_names()
    assert names == set(PARAM_CLASSIFICATION)
    assert set(PARAM_CLASSIFICATION.values()) <= {
        "experiment",
        "operational",
        "control",
    }
    experiment = {n for n, kind in PARAM_CLASSIFICATION.items() if kind == "experiment"}
    assert experiment == set(EXPERIMENT_IDENTITY_KEYS)
    mapped = {k for keys in EXPERIMENT_IDENTITY_KEYS.values() for k in keys}
    assert mapped.isdisjoint(DERIVED_IDENTITY_KEYS)


@pytest.mark.parametrize(
    "extra",
    [
        ["--long-tail", "bogus"],
        ["--pseudo-similarity-floor", "1.5"],
        ["--pseudo-similarity-floor", "nan"],
        ["--pseudo-min-gap", "-0.1"],
        ["--pseudo-min-gap", "2.5"],
        ["--pseudo-neighbors", "0"],
        ["--pseudo-cap-multiplier", "0"],
        ["--pseudo-absolute-cap", "0"],
        ["--pseudo-similarity-floor", "0.5"],
        ["--loss", "supcon", "--long-tail", "cb-drw"],
        ["--loss", "supcon", "--pseudo-label-from", "ft1.pth"],
    ],
)
def test_finetune_rejects_invalid_pseudo_options(tmp_path, extra):
    out_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "finetune",
            "--checkpoint", str(tmp_path / "source.pth"),
            "--train-data", str(tmp_path / "labels.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir),
            *extra,
        ],
    )

    assert result.exit_code != 0
    assert not out_dir.exists()


def test_readmes_document_sparse_label_workflow():
    for corpus in (_docs_corpus(en_docs()), _docs_corpus(cn_docs())):
        assert "--pseudo-label-from" in corpus
        assert "--long-tail" in corpus
        assert "--pseudo-cap-multiplier" in corpus
        assert "--pseudo-absolute-cap" in corpus
        assert "HELDOUT_ROOT" in corpus
        assert "center-crop" in corpus
        assert "pseudo_labels.csv" in corpus
    # Options removed from the final design must not be documented anywhere.
    corpus = _docs_corpus(all_docs())
    assert "--on-empty-pseudo" not in corpus
    assert "--allow-config-diff" not in corpus
    assert "--pseudo-weight" not in corpus


def test_finetune_pseudo_overwrite_is_allowed(monkeypatch, tmp_path):
    from otuformer.training import trainer as trainer_module

    ft1 = _write_init_checkpoint(tmp_path / "ft1.pth")
    ssl = _write_init_checkpoint(tmp_path / "ssl.pth")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    stale = out_dir / "stale.txt"
    stale.write_text("old", encoding="utf-8")

    monkeypatch.setattr(
        finetune_support_module,
        "prepare_pseudo_round",
        lambda **kwargs: {
            "source_config": {"loss": "arcface", "long_tail": "none"},
            "source_class_labels": ["classA"],
            "ssl_checkpoint": str(ssl),
            "rows": [],
            "accepted": [],
            "diagnostics": [],
            "summary": {},
            "class_labels": ["classA"],
            "source_checkpoint": str(ft1),
        },
    )
    monkeypatch.setattr(finetune_loop_module, "run_finetune", lambda args, **kwargs: None)

    result = runner.invoke(
        app,
        [
            "finetune",
            "--train-data", str(tmp_path / "labels.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir),
            "--pseudo-label-from", str(ft1),
            "--overwrite",
        ],
    )

    # Overwrite is allowed; a required input inside out_dir would still be
    # rejected by the input-protection check before anything is cleared.
    assert result.exit_code == 0, result.output
    assert not stale.exists()


def test_finetune_pseudo_identity_conflict_fails_before_output(monkeypatch, tmp_path):
    from otuformer.training import trainer as trainer_module

    ft1 = _write_init_checkpoint(tmp_path / "ft1.pth")
    ssl = _write_init_checkpoint(tmp_path / "ssl.pth")
    monkeypatch.setattr(
        finetune_support_module,
        "prepare_pseudo_round",
        lambda **kwargs: {
            "source_config": {
                "loss": "arcface",
                "freeze_ratio": 0.7,
                "long_tail": "none",
                "class_labels": ["classA", "classB"],
            },
            "ssl_checkpoint": str(ssl),
            "rows": [],
            "diagnostics": [],
            "summary": {},
            "class_labels": ["classA", "classB"],
            "source_checkpoint": str(ft1),
        },
    )
    out_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "finetune",
            "--train-data", str(tmp_path / "labels.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir),
            "--pseudo-label-from", str(ft1),
            "--freeze-ratio", "0.5",
        ],
    )

    assert result.exit_code != 0
    assert "freeze_ratio" in result.output
    assert not out_dir.exists()


def test_finetune_pseudo_inherits_nondefault_loss_params(monkeypatch, tmp_path):
    from otuformer.training import trainer as trainer_module

    ft1 = tmp_path / "ft1.pth"
    torch.save(
        {
            "model_state_dict": _init_checkpoint_state(),
            "config": {
                "model_name": "vit_tiny_patch16_224",
                "out_dim": 16,
                "metric_embed_dim": 16,
                "image_size": 32,
                "loss": "subcenter-arcface",
                "subcenters": 3,
                "compact_weight": None,
                "compact_cap": None,
                "supcon_temperature": None,
                "freeze_ratio": 0.7,
                "long_tail": "none",
                "pseudo_round": 0,
                "pseudo_source_eligible": True,
            },
        },
        ft1,
    )
    ssl = _write_init_checkpoint(tmp_path / "ssl.pth")
    source_cfg = torch.load(ft1, map_location="cpu", weights_only=False)["config"]
    monkeypatch.setattr(
        finetune_support_module,
        "prepare_pseudo_round",
        lambda **kwargs: {
            "source_config": source_cfg,
            "source_class_labels": ["classA", "classB"],
            "ssl_checkpoint": str(ssl),
            "rows": [],
            "diagnostics": [],
            "summary": {},
            "class_labels": ["classA", "classB"],
            "source_checkpoint": str(ft1),
        },
    )
    seen = {}
    monkeypatch.setattr(
        finetune_loop_module,
        "run_finetune",
        lambda args, **kwargs: seen.update(vars(args)),
    )

    result = runner.invoke(
        app,
        [
            "finetune",
            "--train-data", str(tmp_path / "labels.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out"),
            "--pseudo-label-from", str(ft1),
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["loss"] == "subcenter-arcface"
    assert seen["subcenters"] == 3


def test_finetune_pseudo_resume_requires_recorded_source_sha(tmp_path):
    resume = _write_init_checkpoint(tmp_path / "resume.pth")
    other = _write_init_checkpoint(tmp_path / "other.pth")

    result = runner.invoke(
        app,
        [
            "finetune",
            "--resume", str(resume),
            "--train-data", str(tmp_path / "labels.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out"),
            "--pseudo-label-from", str(other),
        ],
    )

    assert result.exit_code != 0
    assert "records no pseudo-source SHA-256" in result.output


def test_finetune_resume_rejects_explicit_pseudo_rule_options(tmp_path):
    resume = _write_init_checkpoint(tmp_path / "resume.pth")

    result = runner.invoke(
        app,
        [
            "finetune",
            "--resume", str(resume),
            "--train-data", str(tmp_path / "labels.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out"),
            "--pseudo-neighbors", "5",
        ],
    )

    assert result.exit_code != 0
    assert "do not resupply" in result.output


def test_finetune_pseudo_log_is_concise_per_class_summary(monkeypatch, tmp_path):
    from otuformer.training import trainer as trainer_module

    ft1 = _write_init_checkpoint(tmp_path / "ft1.pth")
    ssl = _write_init_checkpoint(tmp_path / "ssl.pth")
    rows = [
        {"image": "a1.jpg", "label": "classA", "source": "expert"},
        {"image": "a2.jpg", "label": "classA", "source": "expert"},
        {"image": "a3.jpg", "label": "classA", "source": "expert"},
        {"image": "b1.jpg", "label": "classB", "source": "expert"},
        {"image": "b2.jpg", "label": "classB", "source": "expert"},
        {"image": "b3.jpg", "label": "classB", "source": "expert"},
        {"image": "c1.jpg", "label": "classA", "source": "known-pseudo"},
        {"image": "c2.jpg", "label": "classA", "source": "known-pseudo"},
    ]
    diagnostics = [
        {
            "image": "c1.jpg",
            "accepted": True,
            "candidate_neighbor_refs": ["a1.jpg", "a2.jpg"],
            "rejection_reasons": [],
        },
        {
            "image": "c2.jpg",
            "accepted": True,
            "candidate_neighbor_refs": ["a2.jpg", "a3.jpg"],
            "rejection_reasons": [],
        },
    ]
    def fake_prepare(**kwargs):
        progress = kwargs.get("progress")
        if progress is not None:
            progress("[Info] Pseudo round: 4 candidates discovered; extracting raw CLS ...")
        return {
            "source_config": {
                "loss": "arcface",
                "long_tail": "none",
                "class_labels": ["classA", "classB"],
            },
            "source_class_labels": ["classA", "classB"],
            "ssl_checkpoint": str(ssl),
            "rows": rows,
            "accepted": [
                {"image": "c1.jpg", "label": "classA"},
                {"image": "c2.jpg", "label": "classA"},
            ],
            "diagnostics": diagnostics,
            "summary": {
                "candidate_count": 4,
                "accepted_count": 2,
                "acceptance_rate": 0.5,
                "rejection_reason_counts": {"floor": 2},
            },
            "class_labels": ["classA", "classB"],
            "source_checkpoint": str(ft1),
        }

    monkeypatch.setattr(finetune_support_module, "prepare_pseudo_round", fake_prepare)
    monkeypatch.setattr(finetune_loop_module, "run_finetune", lambda args, **kwargs: None)

    result = runner.invoke(
        app,
        [
            "finetune",
            "--train-data", str(tmp_path / "labels.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out"),
            "--pseudo-label-from", str(ft1),
        ],
    )

    assert result.exit_code == 0, result.output
    output = result.output
    assert "Pseudo round: 2 accepted from 4 candidates (50.0%)" in output
    assert "classA" in output and "classB" in output
    assert "rejections: floor=2" in output
    # The large diagnostics payload must not be dumped into the log.
    assert "candidate_neighbor_refs" not in output
    assert "pseudo_round_data" not in output
    # Progress is echoed live so the run does not look stuck.
    assert "4 candidates discovered; extracting raw CLS" in output


def test_finetune_pseudo_cap_options_are_forwarded(monkeypatch, tmp_path):
    from otuformer.training import trainer as trainer_module

    ft1 = _write_init_checkpoint(tmp_path / "ft1.pth")
    ssl = _write_init_checkpoint(tmp_path / "ssl.pth")
    seen = {}

    def fake_prepare(**kwargs):
        seen.update(kwargs)
        return {
            "source_config": {"loss": "arcface", "long_tail": "none"},
            "source_class_labels": ["classA"],
            "ssl_checkpoint": str(ssl),
            "rows": [],
            "accepted": [],
            "diagnostics": [],
            "summary": {},
            "class_labels": ["classA"],
            "source_checkpoint": str(ft1),
        }

    monkeypatch.setattr(finetune_support_module, "prepare_pseudo_round", fake_prepare)
    monkeypatch.setattr(finetune_loop_module, "run_finetune", lambda args, **kwargs: None)

    result = runner.invoke(
        app,
        [
            "finetune",
            "--train-data", str(tmp_path / "labels.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out"),
            "--pseudo-label-from", str(ft1),
            "--pseudo-cap-multiplier", "5",
            "--pseudo-absolute-cap", "80",
            "--pseudo-similarity-floor", "0.7",
            "--pseudo-neighbors", "20",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["cap_multiplier"] == 5
    assert seen["absolute_cap"] == 80
    assert seen["similarity_floor"] == 0.7
    assert seen["neighbors"] == 20


# --- pretrain preflight consistency -----------------------------------------

def _pretrain_preflight_args(tmp_path, out_dir, *extra):
    """Minimal CPU pretrain invocation, plus test-specific options."""
    return [
        "pretrain",
        "--input-images-dir", str(tmp_path),
        "--out-dir", str(out_dir),
        "--model-name", "vit_tiny_patch16_224",
        "--out-dim", "16",
        "--max-epochs", "1",
        "--batch-size", "2",
        "--num-workers", "0",
        "--disable-embedding-metrics",
        "--device", "cpu",
        *extra,
    ]


def _sentinel_output_dir(tmp_path, name):
    out_dir = tmp_path / name
    out_dir.mkdir()
    sentinel = out_dir / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    return out_dir, sentinel


class _StudentCaptured(Exception):
    """Stop run_pretrain the moment the real student is built."""


def _capture_initial_student(monkeypatch, seen):
    """Record the student's initial weights and abort before any training."""
    from otuformer.training import trainer
    from otuformer.vision.model import OTUFormerEncoder

    class TaggedEncoder(OTUFormerEncoder):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Only the preflight's throwaway probe is built while preflighting.
            self.is_probe = bool(seen.get("in_preflight"))

    real_preflight = pretrain_loop_module.preflight_pretrain_run

    def marking_preflight(args, settings, initialization=None):
        seen["in_preflight"] = True
        try:
            return real_preflight(args, settings, initialization=initialization)
        finally:
            seen["in_preflight"] = False

    monkeypatch.setattr(pretrain_loop_module, "preflight_pretrain_run", marking_preflight)
    real_validate = OTUFormerEncoder.validate_pretrain_backbone

    def capturing_validate(self, require_intermediates=False):
        if getattr(self, "is_probe", False):
            return real_validate(self, require_intermediates=require_intermediates)
        seen["model_name"] = self.model_name
        seen["require_intermediates"] = require_intermediates
        seen["state_dict"] = {
            key: value.detach().clone() for key, value in self.state_dict().items()
        }
        raise _StudentCaptured

    monkeypatch.setattr(pretrain_loop_module, "OTUFormerEncoder", TaggedEncoder)
    monkeypatch.setattr(
        OTUFormerEncoder, "validate_pretrain_backbone", capturing_validate
    )


def _pretrain_run_namespace(tmp_path, **overrides):
    """Namespace for a direct run_pretrain call with the CLI's defaults."""
    fields = {
        "seed": 42,
        "cpus": 8,
        "device": "cpu",
        "out_dir": str(tmp_path / "direct_out"),
        "register_tokens": None,
        "resume": "",
        "model_name": "vit_tiny_patch16_224",
        "global_crop_size": None,
        "local_crop_size": None,
        "local_crops": None,
        "augmentation": None,
        "orientation_policy": None,
        "train_data": str(tmp_path / "images.csv"),
        "input_images_dir": str(tmp_path),
        "out_dim": 16,
        "batch_size": 2,
        "num_workers": 0,
        "patch_loss": "consistency",
        "patch_loss_explicit": False,
        "masking_strategy": "random",
        "masking_strategy_explicit": False,
        "mask_ratio": "auto",
        "mask_ratio_explicit": False,
        "ibot_prototypes": 512,
        "ibot_prototypes_explicit": False,
        "lambda_mask": 1.0,
        "lambda_mask_explicit": False,
    }
    fields.update(overrides)
    return argparse.Namespace(**fields)


def test_pretrain_preflight_probes_do_not_consume_the_seed(tmp_path, monkeypatch):
    """auto and an explicit equal size must start from identical student weights.

    Compares the CLI and a direct ``run_pretrain`` call on the weights captured
    before training. This does not by itself prove the probes leave the RNG
    alone: ``_set_seed`` runs after the preflight, so a probe that advanced the
    stream would be overwritten. That property is pinned by
    ``test_resolve_pretrain_settings_is_pure_and_single_valued``.
    """
    from otuformer.training import trainer

    _make_tiny_pretrain_data(tmp_path)
    seen = {}
    _capture_initial_student(monkeypatch, seen)
    states = {}

    result = runner.invoke(
        app,
        _pretrain_preflight_args(
            tmp_path, tmp_path / "seed_auto", "--seed", "7", "--local-crops", "0"
        ),
    )
    assert isinstance(result.exception, _StudentCaptured), result.output
    states["auto"] = seen.pop("state_dict")

    direct = _pretrain_run_namespace(
        tmp_path,
        out_dir=str(tmp_path / "seed_explicit"),
        seed=7,
        local_crops=0,
        global_crop_size=224,
    )
    with pytest.raises(_StudentCaptured):
        pretrain_loop_module.run_pretrain(direct)
    states["explicit"] = seen.pop("state_dict")

    assert states["auto"].keys() == states["explicit"].keys()
    for key, tensor in states["auto"].items():
        assert torch.equal(tensor, states["explicit"][key]), key


def test_pretrain_re_resolves_a_reused_namespace(tmp_path, monkeypatch):
    """The handoff is a one-shot input: a retried Namespace is resolved again.

    Notebooks and parameter sweeps reuse one Namespace. A cached resolution
    would silently keep training the first request's sizes and patch mode.
    """
    from otuformer.training import trainer

    real_dataset = pretrain_loop_module.MultiCropDataset
    real_objective = pretrain_loop_module.PatchObjective
    captured = {"datasets": []}
    stop = {"at": "dataset"}

    class _Stopped(Exception):
        """Stop the run at the step under test."""

    def capturing_dataset(**kwargs):
        captured["datasets"].append(kwargs)
        if stop["at"] == "dataset":
            raise _Stopped
        return real_dataset(**kwargs)

    class RecordingObjective(real_objective):
        def __init__(self, patch_mode, *args, **kwargs):
            captured["patch_mode"] = patch_mode
            raise _Stopped

    monkeypatch.setattr(pretrain_loop_module, "MultiCropDataset", capturing_dataset)
    monkeypatch.setattr(pretrain_loop_module, "PatchObjective", RecordingObjective)

    _make_tiny_pretrain_data(tmp_path)
    args = _pretrain_run_namespace(
        tmp_path,
        global_crop_size=224,
        local_crop_size=96,
        local_crops=0,
        patch_loss="consistency",
    )
    with pytest.raises(_Stopped):
        pretrain_loop_module.run_pretrain(args)
    assert captured["datasets"][-1]["global_crop_size"] == 224
    assert captured["datasets"][-1]["local_crops"] == 0

    stop["at"] = "objective"
    args.global_crop_size = 112
    args.local_crop_size = 80
    args.local_crops = 2
    args.patch_loss = "none"
    args.out_dir = str(tmp_path / "retry_out")

    with pytest.raises(_Stopped):
        pretrain_loop_module.run_pretrain(args)

    assert captured["datasets"][-1]["global_crop_size"] == 112
    assert captured["datasets"][-1]["local_crop_size"] == 80
    assert captured["datasets"][-1]["local_crops"] == 2
    assert captured["patch_mode"] == "none"


def test_pretrain_resume_trains_the_checkpoint_backbone(tmp_path, monkeypatch):
    """The real CLI-to-trainer path keeps the checkpoint backbone and patch mode.

    A patch-14 checkpoint records a local size (98) that is illegal for the
    invocation's default patch-16 backbone, and a masked-feature patch mode that
    the command line never repeats.
    """
    from otuformer.training import trainer

    _make_tiny_pretrain_data(tmp_path)
    patch_config = pretrain_recipe_module._resolve_patch_config(
        argparse.Namespace(
            patch_loss="masked-feature",
            masking_strategy="random",
            mask_ratio="auto",
            ibot_prototypes=512,
            lambda_mask=1.0,
        ),
        None,
        # A real run resolves the paths against its own depth; this fixture
        # models a 12-block checkpoint.
        depth=12,
    )
    ckpt = _write_augmented_pretrain_checkpoint(
        tmp_path,
        local_crop_size=98,
        local_crops=2,
        model_name="vit_small_patch14_dinov2",
        patch_config=patch_config,
    )
    resolutions = []
    original_resolve = pretrain_loop_module.resolve_pretrain_settings

    def counting_resolve(*args, **kwargs):
        resolutions.append(1)
        return original_resolve(*args, **kwargs)

    monkeypatch.setattr(pretrain_loop_module, "resolve_pretrain_settings", counting_resolve)
    seen = {}
    _capture_initial_student(monkeypatch, seen)

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--resume", str(ckpt),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "resume_backbone_out"),
            # The checkpoint records out_dim 64, so the resume must rebuild it.
            "--out-dim", "64",
            # Four-row fixture: the default batch size 32 would yield zero steps.
            "--batch-size", "2",
        ],
    )

    assert isinstance(result.exception, _StudentCaptured), result.output
    assert seen["model_name"] == "vit_small_patch14_dinov2"
    assert seen["require_intermediates"] is True
    assert len(resolutions) == 1


def test_pretrain_preflight_rejects_a_bad_local_size_before_overwrite(tmp_path):
    out_dir, sentinel = _sentinel_output_dir(tmp_path, "bad_local_out")

    result = runner.invoke(
        app,
        _pretrain_preflight_args(
            tmp_path,
            out_dir,
            "--overwrite",
            "--local-crops", "2",
            "--local-crop-size", "100",
        ),
    )

    assert result.exit_code != 0
    assert "divisible" in result.output
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_pretrain_preflight_rejects_an_infeasible_blockwise_grid_before_overwrite(
    tmp_path,
):
    out_dir, sentinel = _sentinel_output_dir(tmp_path, "bad_grid_out")

    result = runner.invoke(
        app,
        _pretrain_preflight_args(
            tmp_path,
            out_dir,
            "--overwrite",
            "--local-crops", "0",
            "--global-crop-size", "32",
            "--patch-loss", "ibot",
            "--masking-strategy", "blockwise",
        ),
    )

    assert result.exit_code != 0
    assert "blockwise" in result.output
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_pretrain_preflight_rejects_a_short_backbone_before_overwrite(
    tmp_path, monkeypatch
):
    import timm

    real_create_model = timm.create_model

    def three_block_model(name, **kwargs):
        model = real_create_model(name, **kwargs)
        model.blocks = model.blocks[:3]
        return model

    monkeypatch.setattr("timm.create_model", three_block_model)
    out_dir, sentinel = _sentinel_output_dir(tmp_path, "short_backbone_out")

    result = runner.invoke(
        app,
        _pretrain_preflight_args(
            tmp_path,
            out_dir,
            "--overwrite",
            "--local-crops", "0",
            "--global-crop-size", "224",
            "--patch-loss", "masked-feature",
        ),
    )

    assert result.exit_code != 0
    assert "transformer blocks" in result.output
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_pretrain_resume_preflight_validates_the_checkpoint_backbone_local_size(
    tmp_path,
):
    """96 is divisible by 16 but not by 14: the checkpoint backbone decides."""
    ckpt = _write_augmented_pretrain_checkpoint(
        tmp_path,
        local_crop_size=96,
        local_crops=2,
        model_name="vit_small_patch14_dinov2",
    )
    out_dir = tmp_path / "resume_out"
    (out_dir / "logs").mkdir(parents=True)
    log = out_dir / "logs" / "pretrain.log"
    log.write_text("existing\n", encoding="utf-8")
    existing = out_dir / "SSL_latest.pth"
    existing.write_bytes(b"weights")

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--resume", str(ckpt),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir),
        ],
    )

    assert result.exit_code != 0
    assert "divisible" in result.output
    assert log.read_text(encoding="utf-8") == "existing\n"
    assert existing.read_bytes() == b"weights"


def test_pretrain_preflight_auto_probes_the_resolved_native_size(tmp_path, monkeypatch):
    import timm

    _make_tiny_pretrain_data(tmp_path)
    out_dir = tmp_path / "auto_native_out"
    real_create_model = timm.create_model
    probes = []

    def ninety_six_model(name, **kwargs):
        model = real_create_model(name, **kwargs)
        probes.append((out_dir.exists(), kwargs.get("img_size")))
        return model

    def ninety_six_cfg(name, **kwargs):
        # The native size comes from the registered config, not a built model.
        return types.SimpleNamespace(input_size=(3, 96, 96))

    monkeypatch.setattr("timm.create_model", ninety_six_model)
    monkeypatch.setattr("timm.get_pretrained_cfg", ninety_six_cfg)

    result = runner.invoke(
        app,
        _pretrain_preflight_args(
            tmp_path, out_dir, "--local-crops", "0", "--seed", "3"
        ),
    )

    assert result.exit_code == 0, result.output
    sizes = [size for _, size in probes if size is not None]
    assert set(sizes) == {96}
    # The architecture probe is built before the output directory exists.
    assert any(not created and size == 96 for created, size in probes)

    saved = torch.load(
        out_dir / "SSL_latest.pth", map_location="cpu", weights_only=False
    )
    assert saved["args"]["global_crop_size"] == 96
    assert "pretrain_settings" not in saved["args"]
    assert "resume_state" not in saved["args"]
    assert saved["config"]["image_size"] == 96
    assert saved["config"]["augmentation_config"]["global_crop"]["size"] == 96


def test_pretrain_preflight_reports_an_unbuildable_backbone_as_a_parameter_error(
    tmp_path,
):
    out_dir = tmp_path / "bad_model_out"

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir),
            "--model-name", "vit_tiny_patch16-224",
        ],
    )

    assert result.exit_code == 2
    assert "Could not load" in result.output or "not supported" in result.output
    assert not isinstance(result.exception, RuntimeError)
    assert not out_dir.exists()


# --- relational recipe CLI contract ----------------------------------------

def _relational_resume_checkpoint(tmp_path, *, bundle=None, drift_weak=False):
    """A versioned pretrain checkpoint carrying a canonical relational bundle."""
    from otuformer.training.dataset import (
        build_pretrain_augmentation_config,
        build_weak_teacher_augmentation_config,
    )
    from otuformer.vision.model import OTUFormerEncoder
    from otuformer.training.pretrain_recipe import RELATIONAL_TARGET_CONFIG_KEY

    ordinary = build_pretrain_augmentation_config("global-barcode", 224, 96, 2)
    weak = build_weak_teacher_augmentation_config(ordinary)
    if drift_weak:
        weak["normalize"] = {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]}
    resolved = bundle or {
        "version": 1,
        "relational_teacher_views": "weak",
        "relational_pairing": "cross",
        "relational_center_source": "weak",
        "teacher_temp_start": 0.08,
        "teacher_temp_end": 0.11,
        "weak_teacher_augmentation_config": weak,
    }
    encoder = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224",
        out_dim=64,
        pretrained=False,
        img_size=224,
    )
    path = tmp_path / "relational_resume.pth"
    torch.save(
        {
            "epoch": 0,
            "iteration": 1,
            "model_state_dict": encoder.state_dict(),
            "config": {
                "model_name": "vit_tiny_patch16_224",
                "out_dim": 64,
                "image_size": 224,
                "augmentation_profile": "global-barcode",
                "augmentation_config": ordinary,
                "patch_loss": "none",
                "masking_strategy": None,
                "mask_ratio_requested": None,
                "mask_ratio_resolved": None,
                "ibot_prototypes": None,
                "patch_target_layers": None,
                "patch_center_momentum": None,
                RELATIONAL_TARGET_CONFIG_KEY: resolved,
            },
            "args": {
                "global_crop_size": 224,
                "local_crop_size": 96,
                "local_crops": 2,
                "max_epochs": 1,
                "relational_teacher_views": resolved["relational_teacher_views"],
                "relational_pairing": resolved["relational_pairing"],
                "relational_center_source": resolved["relational_center_source"],
                "teacher_temp_start": resolved["teacher_temp_start"],
                "teacher_temp_end": resolved["teacher_temp_end"],
                "teacher_temp_warmup_ratio": 0.7,
            },
        },
        path,
    )
    return path


def test_pretrain_relational_public_choices():
    result = runner.invoke(app, ["pretrain", "--help"])
    assert result.exit_code == 0
    for flag in (
        "--relational-teacher-views",
        "--relational-center-source",
        "--relational-pairing",
        "--teacher-temp-warmup-ratio",
    ):
        assert flag in result.output
    assert "--disable-cross-view-loss" not in result.output

    from otuformer.cli import (
        relational_center_source_choices,
        relational_pairing_choices,
        relational_teacher_view_choices,
    )
    from otuformer.cli.constraints import _CONSTRAINTS

    assert relational_teacher_view_choices() == ["weak", "ordinary"]
    assert relational_center_source_choices() == ["weak", "ordinary"]
    assert relational_pairing_choices() == ["cross", "full"]
    rules = _CONSTRAINTS["pretrain"]
    assert rules["relational_pairing"]["choices"] == ["cross", "full"]
    assert rules["relational_teacher_views"]["choices"] == ["weak", "ordinary"]
    assert rules["relational_center_source"]["choices"] == ["weak", "ordinary"]
    # the internal historical pairing is never advertised
    assert "same" not in rules["relational_pairing"]["choices"]

    from otuformer.cli_schema import _PRETRAIN_RESUME_INHERITED

    for name in (
        "relational_pairing",
        "relational_teacher_views",
        "relational_center_source",
        "teacher_temp_start",
        "teacher_temp_end",
        "teacher_temp_warmup_ratio",
    ):
        assert name in _PRETRAIN_RESUME_INHERITED
    assert "disable_cross_view_loss" not in _PRETRAIN_RESUME_INHERITED


def test_pretrain_relational_rejects_unknown_choices(tmp_path):
    for flag, value in (
        ("--relational-pairing", "same"),
        ("--relational-pairing", "zip"),
        ("--relational-teacher-views", "strong"),
        ("--relational-center-source", "mixed"),
    ):
        result = runner.invoke(
            app,
            [
                "pretrain",
                "--train-data", str(tmp_path / "images.csv"),
                "--input-images-dir", str(tmp_path),
                "--out-dir", str(tmp_path / "out"),
                flag, value,
                "--device", "cpu",
            ],
        )
        assert result.exit_code != 0, (flag, value)

    # the removed flag is an unknown option now
    removed = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(tmp_path / "images.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out"),
            "--disable-cross-view-loss",
            "--device", "cpu",
        ],
    )
    assert removed.exit_code != 0
    assert "No such option" in removed.output or "no such option" in removed.output.lower()


def test_pretrain_invalid_relational_recipe_preserves_overwrite_output(tmp_path):
    out_dir, sentinel = _sentinel_output_dir(tmp_path, "protected")
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(tmp_path / "images.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir),
            "--overwrite",
            "--relational-teacher-views", "ordinary",
            "--relational-center-source", "weak",
            "--device", "cpu",
        ],
    )
    assert result.exit_code != 0
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert sorted(p.name for p in out_dir.iterdir()) == ["keep.txt"]

    endpoint = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(tmp_path / "images.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir),
            "--overwrite",
            "--teacher-temp-start", "0.0009",
            "--device", "cpu",
        ],
    )
    assert endpoint.exit_code != 0
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_pretrain_disabled_metrics_do_not_preread_the_visualize_csv(tmp_path):
    """A CSV the disabled metrics never open must not decide the run.

    The guard follows the run: with ``--disable-embedding-metrics`` nothing reads
    the visualisation CSV, so a label-only file is a legal combination with and
    without ``--overwrite``.
    """
    _make_tiny_pretrain_data(tmp_path)
    pd.DataFrame({"label": ["a", "b"]}).to_csv(
        tmp_path / "labels_only.csv", index=False
    )
    out_dir, sentinel = _sentinel_output_dir(tmp_path, "metrics_off_out")

    result = runner.invoke(
        app,
        _pretrain_preflight_args(
            tmp_path,
            out_dir,
            "--overwrite",
            "--train-data", str(tmp_path / "images.csv"),
            "--visualize-data", str(tmp_path / "labels_only.csv"),
        ),
    )

    assert result.exit_code == 0, result.output
    assert not sentinel.exists()
    assert (out_dir / "SSL_latest.pth").exists()


def test_pretrain_visualize_images_are_protected_from_overwrite(tmp_path):
    """The periodic metrics open the visualisation CSV, so its pixels are inputs.

    A run whose validation images live inside --out-dir used to clear them and
    then train on with metrics that silently could not find the files.
    """
    _make_tiny_pretrain_data(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    validation = Image.new("RGB", (224, 224), (9, 9, 9))
    validation.save(out_dir / "validation.png")
    pd.DataFrame(
        {"image": [str(out_dir / "validation.png")], "label": ["a"]}
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir),
            "--overwrite",
            "--train-data", str(tmp_path / "images.csv"),
            "--visualize-data", str(tmp_path / "evaluation.csv"),
            "--device", "cpu",
        ],
    )

    assert result.exit_code != 0
    assert "--overwrite would clear" in result.output
    assert (out_dir / "validation.png").exists()


def test_pretrain_relational_drift_preserves_resume_outputs(tmp_path):
    checkpoint = _relational_resume_checkpoint(tmp_path, drift_weak=True)
    out_dir = tmp_path / "drift_out"
    (out_dir / "logs").mkdir(parents=True)
    log = out_dir / "logs" / "pretrain.log"
    log.write_text("existing log\n", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(tmp_path / "images.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir),
            "--resume", str(checkpoint),
            "--device", "cpu",
        ],
    )
    assert result.exit_code != 0
    assert "weak teacher augmentation" in result.output
    assert log.read_text(encoding="utf-8") == "existing log\n"


def test_pretrain_marked_v2_resume_preserves_outputs(tmp_path):
    """A malformed v2-marked payload is rejected before any output is written.

    v2 payloads are no longer cross-branch, but a marker without a usable SSL
    head is still damaged metadata and must fail before --overwrite can act.
    """
    from otuformer.vision.model import OTUFormerEncoder

    encoder = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224", out_dim=64, pretrained=False, img_size=224
    )
    out_dir, sentinel = _sentinel_output_dir(tmp_path, "v2_out")
    for markers in (
        {"ssl_method": "dino"},
        {"ssl_head": "dino"},
    ):
        path = tmp_path / "v2.pth"
        torch.save(
            {
                "model_state_dict": encoder.state_dict(),
                "config": {
                    "model_name": "vit_tiny_patch16_224",
                    "out_dim": 64,
                    "image_size": 224,
                    **markers,
                },
                "args": {"max_epochs": 1},
            },
            path,
        )
        result = runner.invoke(
            app,
            [
                "pretrain",
                "--train-data", str(tmp_path / "images.csv"),
                "--input-images-dir", str(tmp_path),
                "--out-dir", str(out_dir),
                "--resume", str(path),
                "--device", "cpu",
            ],
        )
        assert result.exit_code != 0
        assert "SSL" in result.output
        assert sentinel.read_text(encoding="utf-8") == "keep"


def test_pretrain_cli_hands_over_the_resume_payload_and_its_path(
    tmp_path, monkeypatch
):
    """The CLI must hand over the payload *and* the path it came from.

    The entry only accepts a payload for the path it was loaded from; without the
    path it reloads the file and can then validate one checkpoint while restoring
    another. The resolution steps are stubbed: this test is about the handoff.
    """
    import otuformer.utils.checkpoint as checkpoint_module

    csv_path = tmp_path / "images.csv"
    pd.DataFrame({"image": ["img_0.jpg"]}).to_csv(csv_path, index=False)
    Image.new("RGB", (64, 64)).save(tmp_path / "img_0.jpg")
    resume = tmp_path / "source.pth"
    resume.write_bytes(b"payload")
    payload = {"config": {"model_name": "vit_tiny_patch16_224"}, "epoch": 0}
    loads = []

    monkeypatch.setattr(
        checkpoint_module, "load_checkpoint",
        lambda path: loads.append(str(path)) or payload,
    )
    monkeypatch.setattr(
        pretrain_recipe_module, "preflight_pretrain_resume", lambda *a, **k: None
    )
    settings = pretrain_recipe_module.PretrainSettings(
        model_name="vit_tiny_patch16_224",
        global_crop_size=224,
        local_crop_size=96,
        local_crops=0,
        patch_config={
            "patch_loss": "none",
            "masking_strategy": None,
            "mask_ratio_requested": None,
            "mask_ratio_resolved": None,
            "ibot_prototypes": None,
            "patch_target_layers": None,
            "patch_center_momentum": None,
        },
    )
    monkeypatch.setattr(
        pretrain_loop_module, "resolve_pretrain_settings", lambda *a, **k: settings
    )
    monkeypatch.setattr(
        pretrain_loop_module, "preflight_pretrain_run", lambda *a, **k: None
    )
    monkeypatch.setattr(
        pretrain_loop_module, "_resolve_pretrain_recipe",
        lambda *a, **k: types.SimpleNamespace(settings=settings),
    )
    monkeypatch.setattr(
        pretrain_recipe_module, "resolve_pretrain_ssl_config",
        lambda *a, **k: {
            "ssl_method": "relational",
            "ssl_head": "projection_mlp_2048",
            "out_dim": 256,
            "koleo_weight": 0.0,
            **pretrain_recipe_module.KOLEO_FIXED_CONFIG,
            "teacher_temp_warmup_ratio": 0.7,
            "norm_bias_weight_decay": True,
        },
    )
    seen = {}

    def spy(args, *, pretrain_recipe=None):
        handoff = pretrain_recipe_module.take_pretrain_handoff(args)
        seen["payload"] = pretrain_recipe_module.resume_payload_for(args, handoff)
        seen["path_slot"] = handoff.resume_state_path
        seen["settings_slot"] = handoff.settings is settings

    monkeypatch.setattr(pretrain_loop_module, "run_pretrain", spy)

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(csv_path),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out"),
            "--resume", str(resume),
            "--batch-size", "1",
            "--device", "cpu",
        ],
    )
    assert result.exit_code == 0, result.output
    # One read during preflight, none afterwards: the handoff is used as-is.
    assert loads == [str(resume)]
    assert seen["path_slot"] == str(resume)
    assert seen["payload"] is payload
    assert seen["settings_slot"] is True


def test_pretrain_relational_preflight_handoff(tmp_path, monkeypatch):
    from otuformer.training import trainer
    from otuformer.training.dataset import MultiCropDataset

    calls = {"settings": 0, "patch": 0, "recipe": 0, "preflight": 0, "dataset": 0}
    real_settings = pretrain_loop_module.resolve_pretrain_settings
    real_patch = pretrain_recipe_module._resolve_patch_config
    real_recipe = pretrain_loop_module._resolve_pretrain_recipe
    real_preflight = pretrain_loop_module.preflight_pretrain_run
    real_dataset = MultiCropDataset.__init__
    seen = {}

    def counting_settings(*a, **k):
        calls["settings"] += 1
        return real_settings(*a, **k)

    def counting_patch(*a, **k):
        calls["patch"] += 1
        return real_patch(*a, **k)

    def counting_recipe(*a, **k):
        calls["recipe"] += 1
        seen["recipe"] = real_recipe(*a, **k)
        return seen["recipe"]

    def counting_preflight(*a, **k):
        calls["preflight"] += 1
        return real_preflight(*a, **k)

    def counting_dataset(self, *a, **k):
        calls["dataset"] += 1
        seen["dataset_kwargs"] = k
        return real_dataset(self, *a, **k)

    def fake_run_pretrain(args, *, pretrain_recipe=None):
        seen["handoff"] = pretrain_recipe
        seen["settings"] = args.pretrain_settings
        seen["prepared"] = calls["recipe"] == 1

    monkeypatch.setattr(pretrain_loop_module, "resolve_pretrain_settings", counting_settings)
    monkeypatch.setattr(pretrain_recipe_module, "_resolve_patch_config", counting_patch)
    monkeypatch.setattr(pretrain_loop_module, "_resolve_pretrain_recipe", counting_recipe)
    monkeypatch.setattr(pretrain_loop_module, "preflight_pretrain_run", counting_preflight)
    monkeypatch.setattr(MultiCropDataset, "__init__", counting_dataset)
    monkeypatch.setattr(pretrain_loop_module, "run_pretrain", fake_run_pretrain)

    csv_path = tmp_path / "images.csv"
    pd.DataFrame({"image": ["img_0.jpg"]}).to_csv(csv_path, index=False)
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(tmp_path / "img_0.jpg")

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(csv_path),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out"),
            "--model-name", "vit_tiny_patch16_224",
            "--global-crop-size", "auto",
            "--local-crops", "0",
            "--device", "cpu",
        ],
    )
    assert result.exit_code == 0, result.output
    assert calls == {"settings": 1, "patch": 1, "recipe": 1, "preflight": 1, "dataset": 0}
    assert seen["handoff"] is seen["recipe"]
    assert seen["handoff"].settings is seen["settings"]
    assert seen["handoff"].relational_target_config["relational_teacher_views"] == "weak"


def test_pretrain_relational_saved_recipe_matches_preflight_and_log(tmp_path, monkeypatch):
    """The preflight bundle, the log line and the saved payload agree."""
    from otuformer.training import trainer

    csv_path = tmp_path / "images.csv"
    names = [f"img_{i}.jpg" for i in range(4)]
    pd.DataFrame({"image": names}).to_csv(csv_path, index=False)
    for index, name in enumerate(names):
        Image.new("RGB", (64, 64), color=(30, 60, 90 + index)).save(tmp_path / name)
    out_dir = tmp_path / "recipe_out"
    seen = {}
    real = pretrain_loop_module._resolve_pretrain_recipe

    def capture(*a, **k):
        seen["recipe"] = real(*a, **k)
        return seen["recipe"]

    monkeypatch.setattr(pretrain_loop_module, "_resolve_pretrain_recipe", capture)
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(csv_path),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir),
            "--model-name", "vit_tiny_patch16_224",
            "--global-crop-size", "64",
            "--local-crop-size", "16",
            "--local-crops", "0",
            "--max-epochs", "1",
            "--batch-size", "2",
            "--num-workers", "0",
            "--disable-embedding-metrics",
            "--device", "cpu",
        ],
    )
    assert result.exit_code == 0, result.output
    bundle = seen["recipe"].relational_target_config
    saved = torch.load(
        out_dir / "SSL_epoch_0001.pth", map_location="cpu", weights_only=False
    )
    assert saved["config"][pretrain_loop_module.RELATIONAL_TARGET_CONFIG_KEY] == bundle

    log = (out_dir / "logs" / "pretrain.log").read_text(encoding="utf-8")
    assert _logged_block(log, "Relational target config") == bundle
    schedule = _logged_block(log, "Teacher temperature schedule")
    # Canonical block form: structured records never keep payload on the title line.
    for title in (
        "Resolved dense config",
        "Patch config",
        "SSL config",
        "Relational target config",
        "Relational queue config",
        "Teacher temperature schedule",
    ):
        assert f"{title}: {{" not in log
    assert schedule == {
        "start": bundle["teacher_temp_start"],
        "end": bundle["teacher_temp_end"],
        "warmup_ratio": seen["recipe"].teacher_temp_warmup_ratio,
    }
    # provenance stays in args, not in the bundle
    assert "teacher_temp_warmup_ratio" not in bundle
    assert saved["args"]["teacher_temp_warmup_ratio"] == pytest.approx(0.7)


def test_pretrain_relational_log_separates_requests_and_resolved_recipe(tmp_path):
    from otuformer.training import trainer

    csv_path = tmp_path / "images.csv"
    pd.DataFrame({"image": ["img_0.jpg"]}).to_csv(csv_path, index=False)
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(tmp_path / "img_0.jpg")

    monkeypatch_env = {}
    from unittest import mock

    def fake_preflight(*a, **k):
        return None

    out_dir = tmp_path / "logged"
    with mock.patch.object(
        pretrain_loop_module, "preflight_pretrain_run", fake_preflight
    ):
        with mock.patch.object(
            pretrain_loop_module,
            "run_pretrain",
            lambda args, *, pretrain_recipe=None: None,
        ):
            result = runner.invoke(
                app,
                [
                    "pretrain",
                    "--train-data", str(csv_path),
                    "--input-images-dir", str(tmp_path),
                    "--out-dir", str(out_dir),
                    "--local-crops", "0",
                    "--device", "cpu",
                ],
            )
    assert result.exit_code == 0, result.output
    log = (out_dir / "logs" / "pretrain.log").read_text(encoding="utf-8")
    assert "Relational target config: " not in log  # the trainer prints it

    # Log lines carry a timestamp prefix, so assert on the rendered JSON fields.
    for name in (
        "relational_teacher_views",
        "relational_center_source",
        "relational_pairing",
        "teacher_temp_start",
        "teacher_temp_end",
    ):
        assert f'"{name}": null' in log, name
    # the ratio is a declared default, not a null request
    assert '"teacher_temp_warmup_ratio": 0.7' in log
    assert '"include_weak_teacher_views"' not in log
    assert '"pretrain_recipe"' not in log


# --- Relational FIFO: CLI option, ordering and schema provenance ------------


def _fifo_cli_payload(tmp_path, *, capacity=2, batch=2, ssl_method="relational"):
    """A minimal enabled queue checkpoint: identity plus one epoch of state."""
    import random

    import numpy as np

    from otuformer.vision.model import OTUFormerEncoder

    model = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224", out_dim=8, pretrained=False, img_size=64
    )
    names = [f"img_{index}.jpg" for index in range(4)]
    for index, name in enumerate(names):
        Image.new("RGB", (64, 64), color=(index * 20, 5, 5)).save(tmp_path / name)
    csv = tmp_path / "images.csv"
    pd.DataFrame({"image": names}).to_csv(csv, index=False)
    from otuformer.data.provenance import canonical_digest, snapshot_bytes

    rows = []
    for name in names:
        _data, snapshot = snapshot_bytes(tmp_path / name)
        rows.append(
            {
                "image_key": name,
                "size_bytes": int(snapshot.size_bytes),
                "sha256": snapshot.sha256,
            }
        )
    schedule = {
        "steps_per_epoch": len(names) // batch,
        "total_steps": len(names) // batch,
        "warmup_steps": 0,
        "original_max_epochs": 1,
        "last_lr": 0.001,
        "final_lr": 0.0001,
    }
    iteration = schedule["steps_per_epoch"]
    keys = names[: min(capacity, batch)]
    payload = {
        "config": {
            "model_name": "vit_tiny_patch16_224",
            "out_dim": 8,
            "image_size": 64,
            "ssl_method": ssl_method,
            "ssl_head": (
                "projection_mlp_2048"
                if ssl_method == "relational"
                else "dino_mlp_2048"
            ),
            "relational_queue_config": {"version": 1, "capacity": capacity},
        },
        "epoch": 0,
        "iteration": iteration,
        "schedule": schedule,
        "args": {
            "batch_size": batch,
            "max_epochs": 1,
            "relational_queue_size": capacity,
            "requested_relational_queue_size": None,
        },
        "optimizer": {"param_groups": [{"params": [], "lr": 0.001}], "state": {}},
        "student": model.state_dict(),
        "teacher": model.state_dict(),
        "center": torch.zeros(1, 8),
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        },
        "relational_queue": {
            "version": 1,
            "keys": list(keys),
            "features": torch.zeros(len(keys), 2, 8),
            "observed_steps": [iteration - 1] * len(keys),
            "completed_steps": iteration,
            "data_fingerprint": canonical_digest(rows),
            "data_image_count": len(names),
            "data_size_bytes": sum(
                (tmp_path / name).stat().st_size for name in names
            ),
        },
    }
    path = tmp_path / "queue_source.pth"
    torch.save(payload, path)
    return path, csv, names


def test_fifo_cli_resume_preparation_precedes_register_probe(tmp_path, monkeypatch):
    from otuformer.training.dataset import MultiCropDataset

    checkpoint, csv, _names = _fifo_cli_payload(tmp_path)
    order: list[str] = []
    real_prepare = pretrain_recipe_module.prepare_relational_data

    def prepare(*args, **kwargs):
        result = real_prepare(*args, **kwargs)
        order.append("prepare")
        return result

    monkeypatch.setattr(pretrain_recipe_module, "prepare_relational_data", prepare)
    monkeypatch.setattr(
        pretrain_recipe_module,
        "preflight_pretrain_resume",
        lambda *a, **k: order.append("register") or ("new", 0),
    )
    settings = pretrain_recipe_module.PretrainSettings(
        model_name="vit_tiny_patch16_224",
        global_crop_size=64,
        local_crop_size=16,
        local_crops=0,
        patch_config={
            "patch_loss": "none",
            "masking_strategy": None,
            "mask_ratio_requested": None,
            "mask_ratio_resolved": None,
            "ibot_prototypes": None,
            "patch_target_layers": None,
            "patch_center_momentum": None,
        },
    )
    monkeypatch.setattr(
        pretrain_loop_module, "resolve_pretrain_settings", lambda *a, **k: settings
    )
    monkeypatch.setattr(
        pretrain_loop_module,
        "preflight_pretrain_run",
        lambda *a, **k: order.append("architecture"),
    )
    monkeypatch.setattr(
        pretrain_loop_module,
        "_resolve_pretrain_recipe",
        lambda *a, **k: types.SimpleNamespace(
            settings=settings,
            relational_target_config={
                "version": 1,
                "relational_teacher_views": "weak",
                "relational_pairing": "cross",
                "relational_center_source": "weak",
                "teacher_temp_start": 0.08,
                "teacher_temp_end": 0.11,
                "weak_teacher_augmentation_config": None,
            },
            teacher_temp_warmup_ratio=0.7,
            augmentation_config={},
            warnings=(),
            relational_queue_preparation=k.get("relational_queue_preparation"),
        ),
    )
    monkeypatch.setattr(
        pretrain_recipe_module,
        "resolve_pretrain_ssl_config",
        lambda *a, **k: {
            "ssl_method": "relational",
            "ssl_head": "projection_mlp_2048",
            "out_dim": 8,
            "koleo_weight": 0.0,
            **pretrain_recipe_module.KOLEO_FIXED_CONFIG,
            "teacher_temp_warmup_ratio": 0.7,
            "norm_bias_weight_decay": True,
        },
    )
    seen = {}

    def spy(args, *, pretrain_recipe=None):
        handoff = pretrain_recipe_module.take_pretrain_handoff(args)
        seen["preparation"] = handoff.relational_queue_preparation
        seen["recipe_preparation"] = pretrain_recipe.relational_queue_preparation

    monkeypatch.setattr(pretrain_loop_module, "run_pretrain", spy)

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(csv),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out"),
            "--resume", str(checkpoint),
            "--device", "cpu",
            "--batch-size", "2",
        ],
    )
    assert result.exit_code == 0, result.output
    # The enabled data preparation finishes before the register-layout probe and
    # before the architecture probe.
    assert order == ["prepare", "register", "architecture"]
    preparation = seen["preparation"]
    assert preparation.active and preparation.capacity == 2
    assert preparation.batch_size_source == "explicit"
    assert seen["recipe_preparation"] is preparation
    # The trainer emits the resolved record; the CLI prints only the raw request.
    assert "Relational queue config:" not in result.output


def test_fifo_cli_rejects_a_non_finite_schedule_lr(tmp_path, monkeypatch):
    """Both real entry paths validate --lr before any output change."""
    checkpoint, csv, names = _fifo_cli_payload(tmp_path)

    # Fresh enabled run: --lr is the schedule base.
    fresh_out = tmp_path / "out_fresh_lr"
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(csv),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(fresh_out),
            "--relational-queue-size", "2",
            "--batch-size", "2",
            "--lr", "1e100",
            "--device", "cpu",
        ],
    )
    assert result.exit_code != 0
    assert "survive the float32 schedule precision" in result.output
    assert not fresh_out.exists()

    # Same-plan resume: the rebuilt cosine schedule starts from --lr again.
    resume_out = tmp_path / "out_resume_lr"
    resume_out.mkdir()
    keep = resume_out / "keep.txt"
    keep.write_text("keep", encoding="utf-8")
    (resume_out / "logs").mkdir()
    log = resume_out / "logs" / "pretrain.log"
    log.write_text("existing log\n", encoding="utf-8")
    before = {
        path.relative_to(resume_out).as_posix(): path.read_bytes()
        for path in resume_out.rglob("*")
        if path.is_file()
    }
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(csv),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(resume_out),
            "--resume", str(checkpoint),
            "--relational-queue-size", "2",
            "--batch-size", "2",
            "--out-dim", "8",
            "--max-epochs", "1",
            "--lr", "1e100",
            "--device", "cpu",
        ],
    )
    assert result.exit_code != 0
    assert "survive the float32 schedule precision" in result.output
    assert keep.read_text(encoding="utf-8") == "keep"
    assert {
        path.relative_to(resume_out).as_posix(): path.read_bytes()
        for path in resume_out.rglob("*")
        if path.is_file()
    } == before

    # With a legal zero learning rate the LR gate does not fire; this fixture's
    # minimal optimizer envelope is what rejects next, which is the proof that
    # zero is allowed. The full acceptance path for a zero-LR writer state is
    # covered by test_fifo_resume_accepts_a_zero_learning_rate_writer_state.
    zero = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(csv),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out_zero_lr"),
            "--resume", str(checkpoint),
            "--relational-queue-size", "2",
            "--batch-size", "2",
            "--out-dim", "8",
            "--max-epochs", "1",
            "--lr", "0",
            "--device", "cpu",
            "--disable-embedding-metrics",
        ],
    )
    assert "survive the float32 schedule precision" not in zero.output
    assert "AdamW parameter group" in zero.output


def test_fifo_cli_rejects_conflicts_before_any_encoder(tmp_path, monkeypatch):
    calls: list[str] = []

    def spy_encoder(*args, **kwargs):
        calls.append("encoder")
        raise AssertionError("no encoder may be constructed")

    for module in (
        pretrain_recipe_module,
        pretrain_loop_module,
        augmentation_module,
        dataset_module,
    ):
        if hasattr(module, "OTUFormerEncoder"):
            monkeypatch.setattr(module, "OTUFormerEncoder", spy_encoder)
    for module in (pretrain_recipe_module, augmentation_module):
        if hasattr(module, "_resume_register_plan"):
            monkeypatch.setattr(
                module,
                "_resume_register_plan",
                lambda *a, **k: calls.append("register") or ("new", 0),
            )

    # A saved DINO payload with an explicit queue option is rejected up front.
    dino_checkpoint, csv, _names = _fifo_cli_payload(tmp_path, ssl_method="dino")
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(csv),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out_dino"),
            "--resume", str(dino_checkpoint),
            "--relational-queue-size", "0",
            "--device", "cpu",
        ],
    )
    assert result.exit_code != 0
    assert "relational" in result.output
    assert calls == []

    # A fingerprint conflict is rejected before any encoder construction too.
    checkpoint, csv2, names = _fifo_cli_payload(tmp_path)
    Image.new("RGB", (64, 64), color=(1, 2, 3)).save(tmp_path / names[0])
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(csv2),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out_conflict"),
            "--resume", str(checkpoint),
            "--device", "cpu",
        ],
    )
    assert result.exit_code != 0
    assert "data_fingerprint" in result.output
    assert calls == []
    assert not (tmp_path / "out_conflict").exists()


def test_fifo_cli_option_and_explicit_sources(tmp_path, monkeypatch):
    csv = tmp_path / "images.csv"
    pd.DataFrame({"image": ["img_0.jpg"]}).to_csv(csv, index=False)
    Image.new("RGB", (64, 64)).save(tmp_path / "img_0.jpg")
    seen = {}

    def spy(args, **kwargs):
        seen["queue"] = args.relational_queue_size
        seen["queue_explicit"] = args.relational_queue_size_explicit
        seen["batch_explicit"] = args.batch_size_explicit

    monkeypatch.setattr(pretrain_loop_module, "run_pretrain", spy)
    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(csv),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out"),
            "--device", "cpu",
            "--relational-queue-size", "0",
            "--disable-embedding-metrics",
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["queue"] == 0
    assert seen["queue_explicit"] is True

    negative = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(csv),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out_negative"),
            "--device", "cpu",
            "--relational-queue-size", "-1",
        ],
    )
    assert negative.exit_code != 0
    assert "--relational-queue-size" in negative.output


def test_fifo_schema_conditional_resume_and_argv(tmp_path):
    from otuformer import cli_schema as schema_module

    schema = schema_module.export_cli_schema("pretrain")
    entry = {
        item["name"]: item for item in schema["commands"]["pretrain"]["parameters"]
    }["relational_queue_size"]
    assert entry["opts"] == ["--relational-queue-size"]
    # Declared omission is not the effective fresh zero.
    assert entry["default"] == {"kind": "null"}
    assert entry["bounds"] is None
    assert entry["shared_bounds"] == {"min": 0}

    validation = schema_module.validate_parameters(
        "pretrain",
        {
            "train_data": "e.csv",
            "input_images_dir": "images",
            "out_dir": "runs/x",
            "resume": "runs/x/SSL_latest.pth",
        },
    )
    card = validation["provenance"]
    assert card["relational_queue_size"] == "omitted-conditional"
    assert card["batch_size"] == "omitted-conditional"
    assert any("relational-queue-size" in note for note in validation["unresolved"])
    argv = schema_module.build_argv(
        "pretrain",
        {"train_data": "e.csv", "input_images_dir": "images", "out_dir": "runs/x"},
        executable=["otuformer"],
    )
    # An omitted request never materializes as an inferred effective value.
    assert "--relational-queue-size" not in argv
    assert "--batch-size" not in argv

    with pytest.raises(ValueError, match="relational"):
        schema_module.validate_parameters(
            "pretrain",
            {
                "train_data": "e.csv",
                "input_images_dir": "images",
                "out_dir": "runs/x",
                "ssl_method": "dino",
                "relational_queue_size": 0,
            },
        )


def test_cam_collects_the_manifest_once_for_directory_and_csv(tmp_path, monkeypatch):
    pytest.importorskip("pytorch_grad_cam")
    pytest.importorskip("cv2")
    import otuformer.vision.cam as cam_module

    ckpt = _make_ckpt(tmp_path)
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for name in ("a.jpg", "b.jpg"):
        Image.new("RGB", (224, 224)).save(img_dir / name)
    labels = tmp_path / "labels.csv"
    pd.DataFrame({"image": ["a.jpg", "b.jpg"], "label": ["x", "y"]}).to_csv(
        labels, index=False
    )

    real_collect = cam_module.collect_image_rows
    real_rglob = Path.rglob
    for index, extra in enumerate(([], ["--label-csv", str(labels)])):
        collects = []
        walks = []

        def counting_collect(*args, **kwargs):
            collects.append(1)
            return real_collect(*args, **kwargs)

        def counting_rglob(self, pattern):
            walks.append(1)
            return real_rglob(self, pattern)

        monkeypatch.setattr(cam_module, "collect_image_rows", counting_collect)
        monkeypatch.setattr(Path, "rglob", counting_rglob)
        result = runner.invoke(
            app,
            [
                "cam",
                "--checkpoint", str(ckpt),
                "--images-dir", str(img_dir),
                "--out-dir", str(tmp_path / f"cam_once_{index}"),
                "--cam-method", "eigencam",
                "--max-images", "1",
                "--cam-batch-size", "1",
                "--device", "cpu",
                *extra,
            ],
        )
        assert result.exit_code == 0, result.output
        assert len(collects) == 1, extra
        assert len(walks) == 1, extra


def test_cluster_skips_blank_labels_and_one_labeled_row(tmp_path):
    emb_path, _ = _make_embeddings_and_labels(tmp_path)
    labels = tmp_path / "blank_labels.csv"
    pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "label": ["A", "", "A", None],
        }
    ).to_csv(labels, index=False)

    out_dir = tmp_path / "cluster_blank"
    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings", str(emb_path),
            "--out-dir", str(out_dir),
            "--labels", str(labels),
            "--custom-cutoffs", "0.5",
        ],
    )
    assert result.exit_code == 0, result.output
    metrics = pd.read_csv(out_dir / "UPGMA" / "metrics.csv")
    # Only the two labeled rows (a, c) are scored; the blank and missing labels
    # are not classes of their own.
    assert metrics["monophyly_proportion"].nunique() == 1

    single = tmp_path / "single_label.csv"
    pd.DataFrame({"id": ["a", "b", "c", "d"], "label": ["A", "", "", None]}).to_csv(
        single, index=False
    )
    out_single = tmp_path / "cluster_single"
    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings", str(emb_path),
            "--out-dir", str(out_single),
            "--labels", str(single),
            "--custom-cutoffs", "0.5",
        ],
    )
    assert result.exit_code == 0, result.output
    assert not (out_single / "UPGMA" / "metrics.csv").exists()
    assert "Fewer than two labeled embeddings" in result.output


def test_pretrain_overwrite_protection_reuses_the_training_selection(tmp_path, monkeypatch):
    """--visualize-data equal to --train-data must not be resolved again."""
    import otuformer.training.dataset as dataset_module

    csv_path = _make_resume_pretrain_csv(tmp_path)
    out_dir = tmp_path / "protect_out"
    (out_dir / "logs").mkdir(parents=True)
    calls = []
    real_resolve = dataset_module.resolve_dataset_image_paths
    monkeypatch.setattr(
        dataset_module,
        "resolve_dataset_image_paths",
        lambda *a, **k: calls.append(1) or real_resolve(*a, **k),
    )
    monkeypatch.setattr(
        pretrain_loop_module, "run_pretrain", lambda args, **kwargs: None
    )

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(csv_path),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir),
            "--overwrite",
            "--visualize-data", str(csv_path),
            "--device", "cpu",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(calls) == 1


@pytest.mark.parametrize("command", ["pretrain", "finetune"])
@pytest.mark.parametrize("invalid", [False, True])
def test_overwrite_binds_independent_evaluation_to_protected_rows(tmp_path, monkeypatch, command, invalid):
    """A post-cleanup edit cannot select unprotected evaluation inputs."""
    from otuformer.training import finetune_support, pretrain_recipe, reporting
    from otuformer.utils import io

    _make_tiny_finetune_data(tmp_path)
    train = tmp_path / "labels.csv"
    eval_csv = tmp_path / "eval.csv"
    frame = pd.read_csv(train)
    if invalid:
        eval_csv.write_text("not_image\nbroken\n", encoding="utf-8")
    else:
        frame.iloc[:2].to_csv(eval_csv, index=False)
    out_dir = tmp_path / "prior"
    out_dir.mkdir()
    real_prepare = io.prepare_output_dir

    def rewrite_after_cleanup(*args, **kwargs):
        assert eval_csv in kwargs["protected_paths"]
        real_prepare(*args, **kwargs)
        frame.iloc[2:].to_csv(eval_csv, index=False)

    def check_handoff(args, **kwargs):
        handoff = (
            pretrain_recipe.take_pretrain_handoff(args)
            if command == "pretrain"
            else finetune_support.take_finetune_handoff(args)
        )
        protected = handoff.evaluation_images
        if invalid:
            with pytest.raises(ValueError, match="missing required 'image' column"):
                reporting.protected_evaluation_inputs(protected, eval_csv, tmp_path)
            return
        assert protected.refs == tuple(frame["image"].iloc[:2])
        with pytest.raises(ValueError, match="changed while it was being prepared"):
            reporting.prepare_evaluation_manifest(
                eval_csv, tmp_path, max_samples=1, seed=42,
                image_paths=protected.paths, refs=protected.refs,
            )

    monkeypatch.setattr(io, "prepare_output_dir", rewrite_after_cleanup)
    monkeypatch.setattr(f"otuformer.training.{command}_loop.run_{command}", check_handoff)
    extra = []
    if command == "finetune":
        extra = ["--checkpoint", str(_write_init_checkpoint(tmp_path / "source.pth"))]
    result = runner.invoke(app, [
        command, "--train-data", str(train), "--visualize-data", str(eval_csv),
        "--input-images-dir", str(tmp_path), "--out-dir", str(out_dir),
        "--overwrite", "--device", "cpu", *extra,
    ])
    assert result.exit_code == 0, (result.output, result.exception)


def test_cluster_rejects_conflicting_duplicate_labels_and_dedupes_identical_ones(tmp_path):
    emb_path, _ = _make_embeddings_and_labels(tmp_path)

    identical = tmp_path / "same_labels.csv"
    pd.DataFrame(
        {"id": ["a", "a", "b", "b"], "label": ["A", "A", "B", "B"]}
    ).to_csv(identical, index=False)
    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings", str(emb_path),
            "--out-dir", str(tmp_path / "cluster_same"),
            "--labels", str(identical),
            "--custom-cutoffs", "0.5",
        ],
    )
    assert result.exit_code == 0, result.output
    metrics = pd.read_csv(tmp_path / "cluster_same" / "UPGMA" / "metrics.csv")
    # One row per id, so each species is represented once in the denominator.
    assert metrics["n_true_species"].iloc[0] == 2

    conflicting = tmp_path / "conflicting_labels.csv"
    pd.DataFrame(
        {"id": ["a", "a", "b", "c"], "label": ["A", "B", "A", "B"]}
    ).to_csv(conflicting, index=False)
    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings", str(emb_path),
            "--out-dir", str(tmp_path / "cluster_conflict"),
            "--labels", str(conflicting),
            "--custom-cutoffs", "0.5",
        ],
    )
    assert result.exit_code != 0
    assert "more than one label to the same id" in result.output


def test_finetune_overwrite_protection_resolves_the_training_manifest_once(
    tmp_path, monkeypatch
):
    """Protection and the runner's dataset share one resolution."""
    import otuformer.training.dataset as dataset_module

    _make_tiny_finetune_data(tmp_path)
    out_dir = tmp_path / "ft_protect"
    (out_dir / "logs").mkdir(parents=True)
    checkpoint = _write_init_checkpoint(tmp_path / "source.pth")
    calls = []
    real_resolve = dataset_module.resolve_dataset_image_paths
    monkeypatch.setattr(
        dataset_module,
        "resolve_dataset_image_paths",
        lambda *a, **k: calls.append(1) or real_resolve(*a, **k),
    )
    seen = {}
    monkeypatch.setattr(
        "otuformer.training.finetune_loop.run_finetune",
        lambda args, **kwargs: seen.setdefault(
            "carrier", args.finetune_handoff.training_images
        ),
    )

    result = runner.invoke(
        app,
        [
            "finetune",
            "--checkpoint", str(checkpoint),
            "--train-data", str(tmp_path / "labels.csv"),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir),
            "--overwrite",
            "--device", "cpu",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert seen["carrier"] is not None
    assert len(seen["carrier"].paths) == 4


def test_pseudo_dataset_reuses_matching_protected_rows(tmp_path, monkeypatch):
    from otuformer.training import dataset as dataset_module

    _make_tiny_finetune_data(tmp_path)
    rows = pd.read_csv(tmp_path / "labels.csv").to_dict("records")
    refs = tuple(row["image"] for row in rows)
    paths = tuple(dataset_module.resolve_dataset_image_paths(None, tmp_path, refs=list(refs)))
    carrier = dataset_module.ResolvedTrainingImages("", str(tmp_path), paths, refs)
    monkeypatch.setattr(
        dataset_module, "resolve_dataset_image_paths",
        lambda *a, **k: pytest.fail("Pseudo rows were resolved after overwrite protection"),
    )
    ds = dataset_module.MetricDataset(images_dir=tmp_path, rows=rows, prepared_images=carrier)
    assert ds.image_paths == list(paths)
    with pytest.raises(ValueError, match="changed after overwrite protection"):
        dataset_module.MetricDataset(
            images_dir=tmp_path, rows=rows[::-1], prepared_images=carrier,
        )


def test_dataset_ignores_a_carrier_for_different_rows(tmp_path, monkeypatch):
    import otuformer.training.dataset as dataset_module

    _make_tiny_finetune_data(tmp_path)
    carrier = dataset_module.resolve_training_images(
        tmp_path / "labels.csv", tmp_path
    )
    calls = []
    real_resolve = dataset_module.resolve_dataset_image_paths
    monkeypatch.setattr(
        dataset_module,
        "resolve_dataset_image_paths",
        lambda *a, **k: calls.append(1) or real_resolve(*a, **k),
    )

    # Matching identity: reused.
    dataset_module.MetricDataset(
        csv_path=tmp_path / "labels.csv",
        images_dir=tmp_path,
        prepared_images=carrier,
    )
    assert calls == []

    # Rows that disagree with the carrier: resolved again.
    dataset_module.MetricDataset(
        rows=[{"image": "img_0.jpg", "label": "classA"}],
        images_dir=tmp_path,
        class_labels=["classA"],
        prepared_images=carrier,
    )
    assert calls == [1]


def test_queue_overwrite_protection_reuses_the_queue_selection(tmp_path, monkeypatch):
    """A queue run never resolves the same CSV again for --visualize-data."""
    import otuformer.training.dataset as dataset_module

    # Queue-enabled data preparation decodes the selected images and needs one
    # complete batch under the locked batch size.
    csv_path = _make_resume_pretrain_csv(tmp_path)
    for index in range(32):
        Image.new("RGB", (224, 224), (index * 5 % 255, 10, 20)).save(
            tmp_path / f"img_{index}.jpg"
        )
    out_dir = tmp_path / "queue_protect"
    (out_dir / "logs").mkdir(parents=True)
    calls = []
    real_resolve = dataset_module.resolve_dataset_image_paths
    monkeypatch.setattr(
        dataset_module,
        "resolve_dataset_image_paths",
        lambda *a, **k: calls.append(1) or real_resolve(*a, **k),
    )
    monkeypatch.setattr(
        pretrain_loop_module, "run_pretrain", lambda args, **kwargs: None
    )

    result = runner.invoke(
        app,
        [
            "pretrain",
            "--train-data", str(csv_path),
            "--input-images-dir", str(tmp_path),
            "--out-dir", str(out_dir),
            "--overwrite",
            "--relational-queue-size", "2",
            "--visualize-data", str(csv_path),
            "--batch-size", "32",
            "--device", "cpu",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(calls) == 1


def test_cluster_label_conflict_is_rejected_before_overwrite(tmp_path):
    """A conflicting label file must not clear an existing report first."""
    emb_path, _ = _make_embeddings_and_labels(tmp_path)
    out_dir = tmp_path / "cluster_existing"
    (out_dir / "UPGMA").mkdir(parents=True)
    sentinel = out_dir / "UPGMA" / "metrics.csv"
    sentinel.write_text("keep", encoding="utf-8")
    conflicting = tmp_path / "conflicting_before_overwrite.csv"
    pd.DataFrame(
        {"id": ["a", "a", "b", "c"], "label": ["A", "B", "A", "B"]}
    ).to_csv(conflicting, index=False)

    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings", str(emb_path),
            "--out-dir", str(out_dir),
            "--labels", str(conflicting),
            "--overwrite",
            "--custom-cutoffs", "0.5",
        ],
    )

    assert result.exit_code != 0
    assert "more than one label to the same id" in result.output
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_cluster_partition_cohort_has_one_row_per_deduplicated_id(tmp_path, monkeypatch):
    """Deduplication must reach the partition metrics, not only the tree."""
    import otuformer.delineation.partition as partition_module

    seen = []
    real = partition_module.compute_partition_metrics

    def spy(partitions, labels_true, *, x, monophyly_proportion):
        seen.append((len(labels_true), x.shape[0]))
        return real(partitions, labels_true, x=x, monophyly_proportion=monophyly_proportion)

    monkeypatch.setattr(partition_module, "compute_partition_metrics", spy)
    emb_path, _ = _make_embeddings_and_labels(tmp_path)
    duplicated = tmp_path / "duplicated.csv"
    pd.DataFrame(
        {"id": ["a", "a", "b", "b"], "label": ["A", "A", "B", "B"]}
    ).to_csv(duplicated, index=False)
    deduped = tmp_path / "deduped.csv"
    pd.DataFrame({"id": ["a", "b"], "label": ["A", "B"]}).to_csv(deduped, index=False)

    frames = {}
    for name, table in (("duplicated", duplicated), ("deduped", deduped)):
        out_dir = tmp_path / f"cluster_{name}"
        result = runner.invoke(
            app,
            [
                "cluster",
                "--embeddings", str(emb_path),
                "--out-dir", str(out_dir),
                "--labels", str(table),
                "--custom-cutoffs", "0.5",
            ],
        )
        assert result.exit_code == 0, result.output
        frames[name] = pd.read_csv(out_dir / "UPGMA" / "metrics.csv")

    assert seen == [(2, 2), (2, 2)]
    # Identical label rows collapse to the same cohort, not a doubled one.
    shared = ["n_true_species", "n_OTUs", "ARI", "monophyly_proportion", "BCubed_fscore"]
    pd.testing.assert_frame_equal(
        frames["duplicated"][shared], frames["deduped"][shared]
    )


def test_finetune_refuses_a_manifest_changed_after_protection(tmp_path, monkeypatch):
    """Training must consume the protected selection, not a re-resolved one."""
    import otuformer.training.dataset as dataset_module

    _make_tiny_finetune_data(tmp_path)
    carrier = dataset_module.resolve_training_images(
        tmp_path / "labels.csv", tmp_path
    )
    # Same file, reordered rows: the protected selection no longer matches.
    frame = pd.read_csv(tmp_path / "labels.csv")
    frame.iloc[::-1].to_csv(tmp_path / "labels.csv", index=False)

    with pytest.raises(ValueError, match="changed after overwrite protection"):
        dataset_module.MetricDataset(
            csv_path=tmp_path / "labels.csv",
            images_dir=tmp_path,
            prepared_images=carrier,
        )


@pytest.mark.parametrize("queue", [False, True])
def test_resolve_training_images_reads_an_empty_csv_once(tmp_path, monkeypatch, queue):
    """A header-only CSV is an empty selection, not a reason to read it twice."""
    import otuformer.training.dataset as dataset_module

    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("image\n", encoding="utf-8")
    reads = []
    real_read = dataset_module.pd.read_csv
    monkeypatch.setattr(
        dataset_module.pd,
        "read_csv",
        lambda *a, **k: reads.append(1) or real_read(*a, **k),
    )

    if queue:
        with pytest.raises(ValueError, match="at least one selected image"):
            dataset_module.prepare_relational_data(csv_path, tmp_path, batch_size=1)
    else:
        carrier = dataset_module.resolve_training_images(csv_path, tmp_path)
        assert carrier.paths == ()
        assert carrier.refs == ()
    assert len(reads) == 1


def test_cluster_rejects_duplicate_embedding_ids_before_overwrite(tmp_path):
    emb_path, labels = _make_embeddings_and_labels(tmp_path)
    frame = pd.read_csv(emb_path)
    frame.loc[1, "id"] = frame.loc[0, "id"]
    frame.to_csv(emb_path, index=False)
    out_dir = tmp_path / "prior_cluster"
    out_dir.mkdir()
    sentinel = out_dir / "prior.csv"
    sentinel.write_text("keep", encoding="utf-8")

    result = runner.invoke(app, [
        "cluster", "--embeddings", str(emb_path), "--labels", str(labels),
        "--out-dir", str(out_dir), "--overwrite", "--custom-cutoffs", "0.5",
    ])

    assert result.exit_code == 2, result.output
    assert "duplicate embedding ID" in result.output
    assert sentinel.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("ids", [["1", "2", "3", "4"], ["1", "01", "001", "0001"]])
def test_cluster_accepts_purely_numeric_ids(tmp_path, ids):
    """Numeric-looking IDs are text, including significant leading zeros."""
    emb_path = tmp_path / "numeric_embeddings.csv"
    pd.DataFrame(
        {
            "id": ids,
            "dim_0": [0.1, 0.1, 0.9, 0.8],
            "dim_1": [0.1, 0.2, 0.8, 0.9],
        }
    ).to_csv(emb_path, index=False)
    labels = tmp_path / "numeric_labels.csv"
    pd.DataFrame({"id": ids, "label": ["01", "01", "1", "1"]}).to_csv(
        labels, index=False
    )

    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings", str(emb_path),
            "--out-dir", str(tmp_path / "cluster_numeric"),
            "--labels", str(labels),
            "--custom-cutoffs", "0.5",
        ],
    )

    assert result.exit_code == 0, result.output
    metrics = pd.read_csv(tmp_path / "cluster_numeric" / "UPGMA" / "metrics.csv")
    assert metrics["n_true_species"].iloc[0] == 2
    assert metrics["monophyly_proportion"].nunique() == 1


def test_cam_with_no_successful_images_claims_no_artifact(monkeypatch, tmp_path):
    """A run that produces nothing must not log an empty figures directory."""
    from otuformer.utils.logging import TeeLogger

    def fail_image(**_kwargs):
        raise RuntimeError("injected image failure")

    monkeypatch.setattr("otuformer.vision.cam.process_image", fail_image)
    ckpt = _make_ckpt(tmp_path)
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (224, 224)).save(img_dir / "test.jpg")
    out_dir = tmp_path / "cam_empty"

    result = runner.invoke(
        app,
        [
            "cam",
            "--checkpoint", str(ckpt),
            "--images-dir", str(img_dir),
            "--out-dir", str(out_dir),
            "--cam-method", "eigencam",
            "--max-images", "1",
            "--cam-batch-size", "1",
            "--device", "cpu",
        ],
    )
    assert result.exit_code == 0, result.output
    log = (out_dir / "logs" / "cam.log").read_text(encoding="utf-8")
    plain = [re.sub(r"^\[[^\]]*\] ", "", line) for line in log.splitlines()]
    assert not [line for line in plain if line.startswith("[Saved] ")]
    assert (out_dir / "figures").is_dir()  # run_cam eagerly creates this empty directory
    assert any("produced no artifacts" in line for line in plain)
    for handler in logging.getLogger().handlers:
        assert not isinstance(getattr(handler, "stream", None), TeeLogger)


# --- integrated multi-layer feature acceptance (plan 2026-12-12 Task 6) ---


def _feature_checkpoint(tmp_path: Path) -> Path:
    from otuformer.vision.model import OTUFormerEncoder

    torch.manual_seed(0)
    model = OTUFormerEncoder(out_dim=2, pretrained=False, img_size=32)
    path = tmp_path / "tiny.ckpt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {"model_name": "vit_tiny_patch16_224", "out_dim": 2},
            "args": {"global_crop_size": 32},
        },
        path,
    )
    return path


def _feature_images(tmp_path: Path, rows: int = 4):
    images = tmp_path / "images"
    for index in range(rows):
        path = images / "plate1" / f"{index:03d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), (index * 7, 0, 0)).save(path)
    selector = tmp_path / "selector.csv"
    selector.write_text(
        "image,label\n"
        + "".join(
            f"plate1/{index:03d}.png,{'NA' if index % 2 == 0 else '001'}\n"
            for index in range(rows)
        ),
        encoding="utf-8",
    )
    return images, selector


def _run_extract(tmp_path, images, selector, checkpoint, *extra, out_name="out"):
    runner = CliRunner()
    return runner.invoke(
        app,
        [
            "extract",
            "--checkpoint", str(checkpoint),
            "--input-images-dir", str(images),
            "--label-csv", str(selector),
            "--out-dir", str(tmp_path / out_name),
            "--num-workers", "0",
            *extra,
        ],
    )


def test_multilayer_feature_acceptance_contract(tmp_path):
    """Integrated acceptance: IDs, artifacts, preflight, log and graph pairs."""
    import hashlib
    import onnxruntime as ort

    pytest.importorskip("onnxruntime")
    from otuformer.vision.export import OnnxCLSFeatureForward, OnnxSpatialForward

    images, selector = _feature_images(tmp_path)
    checkpoint = _feature_checkpoint(tmp_path)
    expected_ids = [f"plate1/{index:03d}.png" for index in range(4)]

    # 1. Multi-layer per-layer CLS: one table per layer, one shared mapping.
    result = _run_extract(
        tmp_path,
        images,
        selector,
        checkpoint,
        "--feature-layers", "blocks.11,blocks.5",
    )
    assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    parameters = _logged_block(result.output, "Parameters")
    assert parameters["feature_layers"] == "blocks.11,blocks.5"
    assert parameters["feature_aggregation"] == "per-layer"
    assert parameters["feature_norm_order"] == "per-layer"
    assert parameters["feature_l2_normalize_order"] == "per-layer"
    provenance = json.loads((out / "run_provenance.json").read_text())
    assert provenance["status"] == "completed"
    effective = provenance["effective"]
    assert list(effective["feature_outputs"]) == ["blocks.11", "blocks.5"]
    tables = []
    for index, name in enumerate(("blocks.11", "blocks.5")):
        table_path = out / "layers" / name / "embeddings.csv"
        assert table_path.is_file()
        frame = pd.read_csv(table_path)
        assert frame["id"].tolist() == expected_ids
        tables.append(frame)
    # Stable ID alignment across every table and the shared image mapping.
    mapping = [
        json.loads(line)
        for line in (out / "data_records.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [row["image_key"] for row in mapping] == expected_ids
    assert [row["output_id"] for row in mapping] == expected_ids
    # Published artifacts hash the bytes actually on disk (completion last).
    artifacts = {entry["path"]: entry for entry in provenance["artifacts"]}
    for relative in (
        "layers/blocks.11/embeddings.csv",
        "layers/blocks.5/embeddings.csv",
        "data_records.jsonl",
    ):
        entry = artifacts[relative]
        digest = hashlib.sha256((out / relative).read_bytes()).hexdigest()
        assert entry["sha256"] == digest, relative
    assert "embeddings.csv" not in artifacts
    assert provenance["feature_dimensions"]["status"] == "per_representation"
    # Progress is terminal-only: the log carries directory summaries, never a
    # tqdm bar and never one line per image.
    extract_log = (out / "logs" / "extract.log").read_text()
    assert "\r" not in extract_log
    assert "it/s" not in extract_log and "%|" not in extract_log
    assert extract_log.count("metrics.csv") == 2
    # Every per-table result line names the representation it belongs to.
    assert extract_log.count("[Metrics] blocks.11:") == 1
    assert extract_log.count("[Metrics] blocks.5:") == 1
    assert "[Info] CLS feature outputs (per-layer): blocks.11, blocks.5" in extract_log
    assert "plate1/000.png" not in extract_log

    # 2. Fused CLS: root table, sole output, no layers directory.
    fused = _run_extract(
        tmp_path,
        images,
        selector,
        checkpoint,
        "--feature-layers", "blocks.11,blocks.5",
        "--feature-aggregation", "mean",
        out_name="fused",
    )
    assert fused.exit_code == 0, fused.output
    fused_out = tmp_path / "fused"
    assert (fused_out / "embeddings.csv").is_file()
    assert not (fused_out / "layers").exists()
    fused_effective = json.loads(
        (fused_out / "run_provenance.json").read_text()
    )["effective"]
    assert list(fused_effective["feature_outputs"]) == ["mean"]
    assert fused_effective["feature_outputs"]["mean"]["sources"] == [
        "blocks.11",
        "blocks.5",
    ]

    # 3. Option preflight: a rejected request never touches an existing output.
    guarded = tmp_path / "guarded"
    guarded.mkdir()
    sentinel = guarded / "keep.txt"
    sentinel.write_text("previous")
    rejected = _run_extract(
        tmp_path,
        images,
        selector,
        checkpoint,
        "--feature-layers", "blocks.5",
        "--feature-aggregation", "concat",
        "--overwrite",
        out_name="guarded",
    )
    assert rejected.exit_code != 0
    assert sentinel.read_text() == "previous"
    assert not (guarded / "embeddings.csv").exists()

    # 4. Fused spatial product and its read: schema 2, final grid, frozen read.
    spatial_out = tmp_path / "spatial"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "extract", "--output-kind", "spatial",
            "--checkpoint", str(checkpoint),
            "--input-images-dir", str(images),
            "--out-dir", str(spatial_out),
            "--feature-layers", "blocks.11,blocks.5",
            "--feature-aggregation", "mean",
            "--num-workers", "0",
        ],
    )
    assert result.exit_code == 0, result.output
    resolved = _logged_block(result.output, "Resolved")
    assert resolved["feature_aggregation"] == "mean"
    assert resolved["feature_outputs"] == ["mean"]
    manifest = json.loads((spatial_out / "spatial_manifest.json").read_text())
    assert "schema_version" not in manifest
    assert manifest["feature_contract"]["representations"][0]["id"] == "mean"
    read_out = tmp_path / "spatial-read"
    result = runner.invoke(
        app,
        [
            "extract", "--output-kind", "spatial",
            "--spatial-input", str(spatial_out),
            "--out-dir", str(read_out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads((read_out / "spatial_diagnostics.json").read_text())[
        "layers"
    ] == ["mean"]
    # Completion is published last over hashed, already-final bytes: the record
    # hashes the closed log and the manifest, and re-reading changes nothing.
    spatial_provenance = json.loads(
        (spatial_out / "run_provenance.json").read_text()
    )
    assert spatial_provenance["status"] == "completed"
    spatial_artifacts = {
        entry["path"]: entry for entry in spatial_provenance["artifacts"]
    }
    assert "run_provenance.json" not in spatial_artifacts
    assert "logs/extract.log" in spatial_artifacts
    spatial_log = spatial_out / "logs" / "extract.log"
    spatial_log_bytes = spatial_log.read_bytes()
    assert spatial_artifacts["logs/extract.log"]["sha256"] == hashlib.sha256(
        spatial_log_bytes
    ).hexdigest()
    assert spatial_artifacts["spatial_manifest.json"]["sha256"] == hashlib.sha256(
        (spatial_out / "spatial_manifest.json").read_bytes()
    ).hexdigest()
    assert spatial_log.read_bytes() == spatial_log_bytes
    assert not list(spatial_out.glob("*.part"))
    spatial_log_text = spatial_log_bytes.decode()
    assert "\r" not in spatial_log_text
    assert "Features saved:" in spatial_log_text
    blocked = runner.invoke(
        app,
        [
            "extract", "--output-kind", "spatial",
            "--spatial-input", str(spatial_out),
            "--out-dir", str(tmp_path / "spatial-blocked"),
            "--feature-aggregation", "concat",
        ],
    )
    assert blocked.exit_code != 0
    assert not (tmp_path / "spatial-blocked" / "spatial_manifest.json").exists()

    # 5. Fixed ONNX counterparts: every declared output is read and aligned.
    from otuformer.vision.export import export_to_onnx

    cls_graph = tmp_path / "cls" / "encoder.onnx"
    export_to_onnx(
        checkpoint, cls_graph, imgsz=32,
        feature_layers="blocks.11,blocks.5", feature_aggregation="mean",
    )
    cls_forward = OnnxCLSFeatureForward(cls_graph)
    session = ort.InferenceSession(str(cls_graph), providers=["CPUExecutionProvider"])
    assert [item.name for item in session.get_outputs()] == list(
        cls_forward.output_names
    )
    onnx_result = _run_extract(
        tmp_path,
        images,
        selector,
        checkpoint,
        "--onnx-path", str(cls_graph),
        "--feature-aggregation", "mean",
        out_name="onnx-cls",
    )
    assert onnx_result.exit_code == 0, onnx_result.output
    onnx_table = pd.read_csv(tmp_path / "onnx-cls" / "embeddings.csv")
    assert onnx_table["id"].tolist() == expected_ids
    torch_table = pd.read_csv(fused_out / "embeddings.csv")
    pd.testing.assert_frame_equal(
        torch_table.filter(like="dim_"), onnx_table.filter(like="dim_"),
        check_exact=False, atol=1e-4, rtol=1e-3,
    )
    spatial_graph = tmp_path / "spatial-onnx" / "encoder.onnx"
    export_to_onnx(
        checkpoint, spatial_graph, imgsz=32, output_kind="spatial",
        feature_layers="blocks.11,blocks.5", feature_aggregation="mean",
    )
    spatial_forward = OnnxSpatialForward(spatial_graph)
    assert spatial_forward.contract.representation_paths == ("mean",)
    spatial_result = runner.invoke(
        app,
        [
            "extract", "--output-kind", "spatial",
            "--onnx-path", str(spatial_graph),
            "--input-images-dir", str(images),
            "--out-dir", str(tmp_path / "spatial-onnx-out"),
            "--feature-aggregation", "mean",
            "--num-workers", "0",
        ],
    )
    assert spatial_result.exit_code == 0, spatial_result.output
    onnx_manifest = json.loads(
        (tmp_path / "spatial-onnx-out" / "spatial_manifest.json").read_text()
    )
    assert "schema_version" not in onnx_manifest
    assert onnx_manifest["feature_contract"]["representations"][0]["sources"] == [
        "blocks.11",
        "blocks.5",
    ]

    # 6. Help widths keep the live parameter record ANSI-safe and complete.
    cli = CliRunner()
    for columns in ("80", "120"):
        for command in ("extract", "export"):
            helped = cli.invoke(
                app, [command, "--help"],
                env={"FORCE_COLOR": "1", "COLUMNS": columns},
            )
            assert helped.exit_code == 0
            plain = re.sub(r"\x1b\[[0-9;]*m", "", helped.output)
            for flag in (
                "--feature-aggregation",
                "--feature-norm-order",
                "--feature-l2-normalize-order",
            ):
                assert flag in plain, (command, columns, flag)


def test_embedding_table_products_labels_every_line(tmp_path, capsys, monkeypatch):
    """The ordinary table writer names the representation on every result line."""
    import numpy as np
    import pandas as pd

    from otuformer.cli.extract import _write_embedding_table_products

    directory = tmp_path / "layers" / "blocks.11"
    directory.mkdir(parents=True)
    generator = np.random.default_rng(3)
    frame = pd.DataFrame(generator.normal(size=(10, 4)), columns=[f"dim_{i}" for i in range(4)])
    frame.insert(0, "id", [f"img_{index}.png" for index in range(10)])
    selector = tmp_path / "labels.csv"
    selector.write_text(
        "image,label\n"
        + "".join(
            f"img_{index}.png,{'NA' if index % 2 == 0 else '001'}\n"
            for index in range(10)
        ),
        encoding="utf-8",
    )
    _write_embedding_table_products(
        directory,
        frame,
        label="blocks.11",
        label_csv=selector,
        similarity_max_images=10,
        similarity_heatmap_order="input",
        similarity_heatmap_max_images=10,
        metrics_sample_size=100,
        seed=0,
        visualize_class_number=10,
        disable_umap=False,
        umap_n_neighbors=5,
        umap_min_dist=0.1,
        umap_metric="euclidean",
    )
    printed = capsys.readouterr().out
    assert "Similarity matrix saved to:" in printed
    assert "(blocks.11)" in printed
    assert "[Metrics] blocks.11: Results saved to:" in printed
    assert "  blocks.11: " in printed  # a labelled metric value line
    assert "[Metrics] blocks.11: Computing metrics" in printed
    assert "[UMAP] blocks.11: Generating UMAP projection" in printed
    assert "[UMAP] blocks.11: Saved to:" in printed

    # The optional-failure path is labelled too, not just the success line.
    import otuformer.embedding.evaluator as evaluator

    def refuse(*_args, **_kwargs):
        raise RuntimeError("umap unavailable")

    monkeypatch.setattr(evaluator, "run_umap", refuse)
    (tmp_path / "layers" / "blocks.5").mkdir(parents=True, exist_ok=True)
    _write_embedding_table_products(
        tmp_path / "layers" / "blocks.5",
        frame,
        label="blocks.5",
        label_csv=selector,
        similarity_max_images=0,
        similarity_heatmap_order="input",
        similarity_heatmap_max_images=0,
        metrics_sample_size=100,
        seed=0,
        visualize_class_number=10,
        disable_umap=False,
        umap_n_neighbors=5,
        umap_min_dist=0.1,
        umap_metric="euclidean",
    )
    failed = capsys.readouterr().out
    assert "[Warning] blocks.5: UMAP failed: umap unavailable" in failed
