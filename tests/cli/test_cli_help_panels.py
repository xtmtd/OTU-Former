"""Canonical help-panel layouts and semantic option invariants."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from typer.main import get_command
from typer.testing import CliRunner

from otuformer.cli.main import app
from otuformer.cli_schema import export_cli_schema

RUNTIME = "Runtime and reproducibility"
OUTPUT = "Output and safety"
INPUT = "Input and identity"
FEATURE = "Feature source"
MODEL = "Model"
OPTIMIZATION = "Optimization"
AUGMENTATION = "Augmentation"
VALIDATION = "Validation and checkpoints"
EVALUATION = "Evaluation and reporting"
INFERENCE = "Inference"
DISCOVERY = "Discovery"
EXEMPLAR = "Exemplar"

EXPECTED_LAYOUTS = {
    "pretrain": (
        INPUT, FEATURE, MODEL, "CLS objective", "Relational targets", "DINO targets",
        "Shared regularization", "Patch objectives", OPTIMIZATION, AUGMENTATION,
        VALIDATION, EVALUATION, RUNTIME, OUTPUT,
    ),
    "finetune": (
        INPUT, FEATURE, MODEL, "Metric objective", "Pseudo-label round",
        OPTIMIZATION, AUGMENTATION, VALIDATION, EVALUATION, RUNTIME, OUTPUT,
    ),
    "extract": (
        INPUT, FEATURE, "Embedding output and evaluation",
        "Spatial output and diagnostics", RUNTIME, OUTPUT,
    ),
    "cluster": (INPUT, "Clustering", "Support estimation", RUNTIME, OUTPUT),
    "annotate": (INPUT, EVALUATION, OUTPUT),
    "diversity": (INPUT, "Diversity metrics", "Support estimation", RUNTIME, OUTPUT),
    "cam": (INPUT, FEATURE, MODEL, "CAM generation", RUNTIME, OUTPUT),
    "export": (FEATURE, MODEL, OUTPUT),
    "downstream measure": (
        INPUT, "Sections and filtering", "Axes and calibration", "Skeleton", RUNTIME, OUTPUT,
    ),
    "downstream classify train": (
        INPUT, FEATURE, OPTIMIZATION, AUGMENTATION, VALIDATION, RUNTIME, OUTPUT,
    ),
    "downstream classify predict": (INPUT, FEATURE, INFERENCE, "Rejection", RUNTIME, OUTPUT),
    "downstream classify retrieve": (INPUT, FEATURE, INFERENCE, "Ranking", RUNTIME, OUTPUT),
    "downstream classify knn": (INPUT, FEATURE, INFERENCE, "Ranking", RUNTIME, OUTPUT),
    "downstream classify calibrate": (
        INPUT, FEATURE, INFERENCE, "Calibration", RUNTIME, OUTPUT,
    ),
    "downstream classify evaluate": (INPUT, RUNTIME, OUTPUT),
    "downstream segment discover": (
        INPUT, FEATURE, DISCOVERY, EVALUATION, RUNTIME, OUTPUT,
    ),
    "downstream segment regions": (
        INPUT, FEATURE, "Region discovery", "Foreground", "Region generation",
        EVALUATION, RUNTIME, OUTPUT,
    ),
    "downstream segment exemplar": (
        INPUT, FEATURE, EXEMPLAR, EVALUATION, RUNTIME, OUTPUT,
    ),
    "downstream segment semantic train": (
        INPUT, FEATURE, MODEL, OPTIMIZATION, AUGMENTATION, VALIDATION, RUNTIME, OUTPUT,
    ),
    "downstream segment semantic predict": (
        INPUT, FEATURE, INFERENCE, EVALUATION, RUNTIME, OUTPUT,
    ),
    "downstream segment semantic evaluate": (
        INPUT, EVALUATION, RUNTIME, OUTPUT,
    ),
    "downstream detect train": (
        INPUT, FEATURE, MODEL, OPTIMIZATION, AUGMENTATION, VALIDATION, RUNTIME, OUTPUT,
    ),
    "downstream detect predict": (INPUT, FEATURE, INFERENCE, RUNTIME, OUTPUT),
    "downstream detect evaluate": (INPUT, EVALUATION, RUNTIME, OUTPUT),
}

COMMON_PLACEMENTS = {
    ("pretrain", "--out-dir"): OUTPUT,
    ("pretrain", "--init-checkpoint"): FEATURE,
    ("pretrain", "--init-source"): FEATURE,
    ("pretrain", "--augmentation"): AUGMENTATION,
    ("pretrain", "--lambda-local"): "CLS objective",
    ("pretrain", "--save-every-epochs"): VALIDATION,
    ("pretrain", "--log-every-n-steps"): EVALUATION,
    ("finetune", "--checkpoint"): FEATURE,
    ("finetune", "--out-dir"): OUTPUT,
    ("finetune", "--feature-layer-preset"): FEATURE,
    ("finetune", "--trainable-blocks"): OPTIMIZATION,
    ("extract", "--model-name"): INPUT,
    ("extract", "--extract-size"): FEATURE,
    ("extract", "--tta-scales"): FEATURE,
    ("extract", "--token-mode"): "Embedding output and evaluation",
    ("extract", "--spatial-layout"): "Spatial output and diagnostics",
    ("extract", "--output-kind"): OUTPUT,
    ("extract", "--out-dir"): OUTPUT,
    ("cam", "--arch"): MODEL,
    ("cam", "--model-name"): MODEL,
    ("cam", "--checkpoint"): FEATURE,
    ("cam", "--eval-transform"): FEATURE,
    ("cam", "--num-workers"): RUNTIME,
    ("export", "--model-name"): MODEL,
    ("export", "--imgsz"): FEATURE,
    ("export", "--opset"): OUTPUT,
    ("export", "--output-kind"): OUTPUT,
    ("downstream classify train", "--augmentation"): AUGMENTATION,
    ("downstream classify train", "--out-dir"): OUTPUT,
    ("downstream classify predict", "--head"): FEATURE,
    ("downstream classify predict", "--save-probabilities"): OUTPUT,
    ("downstream classify calibrate", "--head"): FEATURE,
    ("downstream segment discover", "--megaregion-distance-px"): DISCOVERY,
    ("downstream segment exemplar", "--connectivity"): EVALUATION,
    ("downstream segment semantic predict", "--megaregion-distance-px"): INFERENCE,
    ("downstream classify retrieve", "--tta-scales"): INFERENCE,
    ("downstream classify knn", "--tta-scales"): INFERENCE,
    ("downstream classify predict", "--tta-scales"): INFERENCE,
    ("downstream classify calibrate", "--tta-scales"): INFERENCE,
    ("downstream detect train", "--augmentation"): AUGMENTATION,
    ("downstream detect predict", "--save-overlay"): OUTPUT,
    ("downstream segment semantic train", "--head-arch"): MODEL,
    ("downstream segment semantic train", "--early-stopping-patience"): VALIDATION,
}


def _leaves():
    root = get_command(app)
    found = {}

    def walk(command, path=()):
        subcommands = getattr(command, "commands", None)
        if subcommands:
            for name, child in subcommands.items():
                walk(child, path + (name,))
            return
        found[" ".join(path)] = command

    walk(root)
    return found


LEAVES = _leaves()


def _panel_options(command):
    return [p for p in command.params if getattr(p, "rich_help_panel", None) is not None]


def _panel_layout(command):
    ordered = []
    for parameter in _panel_options(command):
        panel = parameter.rich_help_panel
        if panel not in ordered:
            ordered.append(panel)
    return tuple(ordered)


def test_help_panel_layouts_cover_registered_leaves():
    actual = set(LEAVES) - {"doctor", "update"}
    assert set(EXPECTED_LAYOUTS) == actual


@pytest.mark.parametrize("leaf", sorted(EXPECTED_LAYOUTS))
def test_canonical_panel_sequence_per_leaf(leaf):
    assert _panel_layout(LEAVES[leaf]) == EXPECTED_LAYOUTS[leaf]


def test_common_role_option_panels():
    actual = {}
    for leaf, command in LEAVES.items():
        for parameter in command.params:
            for option in getattr(parameter, "opts", []):
                actual[(leaf, option)] = getattr(parameter, "rich_help_panel", None)
    mismatches = {
        key: (expected, actual.get(key))
        for key, expected in COMMON_PLACEMENTS.items()
        if actual.get(key) != expected
    }
    assert not mismatches


@pytest.mark.parametrize("leaf", sorted(EXPECTED_LAYOUTS))
def test_rendered_help_panels_and_options(leaf, monkeypatch):
    import typer.rich_utils

    monkeypatch.setattr(typer.rich_utils, "MAX_WIDTH", 240)
    result = CliRunner().invoke(
        app,
        [*leaf.split(), "--help"],
        env={"COLUMNS": "240", "NO_COLOR": "1", "TERM": "dumb"},
        terminal_width=240,
    )
    assert result.exit_code == 0, result.output
    headings = []
    for match in re.finditer(r"╭─\s+(.+?)\s+─+╮", result.output):
        title = match.group(1).strip()
        if title != "Options":
            headings.append(title)
    assert tuple(headings) == EXPECTED_LAYOUTS[leaf]
    for parameter in _panel_options(LEAVES[leaf]):
        if parameter.hidden:
            continue
        canonical = next(o for o in parameter.opts if o.startswith("--"))
        visible = canonical in result.output
        if not visible and len(canonical) > 12:
            prefix = canonical[:10]
            visible = re.search(re.escape(prefix) + r"[^\s│…]*…", result.output) is not None
        assert visible, (leaf, canonical)


def test_panel_regrouping_preserves_option_contracts():
    baseline = json.loads(Path(__file__).with_name("help_panel_contract.json").read_text())
    current = {k: v["parameters"] for k, v in export_cli_schema()["commands"].items()}
    baseline = {k: {p["name"]: p for p in v} for k, v in baseline.items()}
    current = {k: {p["name"]: p for p in v} for k, v in current.items()}
    assert current == baseline
