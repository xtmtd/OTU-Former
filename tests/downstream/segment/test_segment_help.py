"""Segment help describes choices, mode differences and shared panel meanings."""

from pathlib import Path
import re

import pytest
from typer.main import get_command
from typer.testing import CliRunner

from otuformer.cli import docs_url
from otuformer.cli.downstream_segment import app
from otuformer.cli.main import app as root_app


def _section(document: str, title: str) -> str:
    match = re.search(rf"(?m)^## {re.escape(title)}$", document)
    assert match is not None, title
    rest = document[match.end():]
    next_heading = re.search(r"(?m)^## ", rest)
    return rest[: next_heading.start()] if next_heading else rest


def _leaf(operation):
    root = get_command(app)
    return root.commands[operation] if operation == "discover" else root.commands["semantic"].commands[operation]


@pytest.mark.parametrize("operation", ["discover", "train", "predict", "evaluate"])
def test_shared_panel_meanings_and_reference_pointer(operation):
    command = _leaf(operation)
    options = {p.name: p for p in command.params}
    for name in ("out_dir", "overwrite"):
        assert options[name].rich_help_panel == "Output and safety"
    for name in ("device", "batch_size", "num_workers", "cpus", "seed"):
        if name in options:
            assert options[name].rich_help_panel == "Runtime and reproducibility"
    for name in ("checkpoint", "spatial_input", "feature_branch", "feature_layers", "feature_norm", "extract_size", "input_images_dir"):
        if name in options:
            assert options[name].rich_help_panel == "Feature source"
    expected = {
        "discover": "downstream-segment-discover",
        "train": "downstream-segment-semantic",
        "predict": "downstream-segment-semantic",
        "evaluate": "downstream-segment-semantic",
    }[operation]
    assert docs_url(expected) in command.help


def test_train_checkpoint_controls_share_one_panel():
    options = {p.name: p for p in _leaf("train").params}
    for name in ("early_stopping_patience", "save_every_epochs"):
        assert options[name].rich_help_panel == "Validation and checkpoints"
    for name in ("out_dir", "overwrite", "resume"):
        assert options[name].rich_help_panel == "Output and safety"
    panels = {p.rich_help_panel for p in _leaf("train").params if p.rich_help_panel}
    assert "Recovery and safety" not in panels


def test_help_explains_invocation_choices_and_mode_specific_defaults():
    def help_for(operation, name):
        return next(p.help.lower() for p in _leaf(operation).params if p.name == name)

    required = {
        ("discover", "checkpoint"): ("exactly one", "--spatial-input"),
        ("discover", "input_data"): ("image", "truth", "all"),
        ("discover", "categories"): ("one", "multi-category"),
        ("discover", "boundary_tolerance_px"): ("0.0025", "floor", "max(1"),
        ("train", "max_epochs"): ("total head-training", "completed epochs", "resume"),
        ("train", "long_tail"): ("ce", "dice"),
        ("train", "augmentation"): ("experimental", "rgb", "cache"),
        ("train", "resume"): ("head_latest.pth", "--overwrite"),
        ("train", "batch_size"): ("head", "encoding"),
        ("train", "num_workers"): ("preparation", "0"),
        ("predict", "extract_size"): ("head", "match"),
        ("predict", "feature_layers"): ("head", "preset", "complete"),
        ("train", "feature_layer_preset"): ("last", "last4", "distributed4", "mutually exclusive"),
        ("train", "feature_aggregation"): ("per-layer", "mean", "concat", "weighted-sum"),
        ("train", "feature_fusion"): ("single-stage", "same-grid", "multi-scale"),
        ("predict", "inference_mode"): ("sliding", "cache", "rgb"),
        ("predict", "categories"): ("trained", "filters", "ids"),
        ("evaluate", "categories"): ("saved", "report", "full truth"),
        ("evaluate", "connectivity"): ("saved", "counts"),
    }
    for (operation, name), terms in required.items():
        description = help_for(operation, name)
        for term in terms:
            assert term in description, (operation, name, term)


@pytest.mark.parametrize("operation", ["discover", "train", "predict", "evaluate"])
def test_output_and_safety_panel_is_rendered_last(operation):
    from typer.testing import CliRunner

    args = ["discover"] if operation == "discover" else ["semantic", operation]
    result = CliRunner().invoke(app, [*args, "--help"], terminal_width=160)
    output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert result.exit_code == 0
    panels = {p.rich_help_panel for p in _leaf(operation).params if p.rich_help_panel}
    for panel in panels:
        assert panel in output
    assert output.rfind("Output and safety") > max(
        output.find(panel) for panel in panels - {"Output and safety"}
    )


@pytest.mark.parametrize("suffix", [".md", ".cn.md"])
def test_command_reference_explains_modes_and_contracts_beyond_help(suffix):
    root = Path(__file__).resolve().parents[3]
    leaves = ("discover", "semantic", "regions", "exemplar")
    texts = {
        leaf: (root / f"docs/commands/downstream-segment-{leaf}{suffix}").read_text()
        for leaf in leaves
    }
    text = "\n".join(texts.values())
    for term in ("annotation_status=complete", "confirmed_empty=true", "void_mask",
                 "head_latest.pth", "prediction_manifest.json", "retry.csv",
                 "0.0025", "maxDets=1,10,100", "single-stage", "same-grid", "multi-scale",
                 "--inference-mode sliding", "--resume parts-fit/head_latest.pth"):
        assert term in text, term
    for leaf, doc in texts.items():
        params = _section(doc, "Parameters" if suffix == ".md" else "参数")
        blocks = params.split("### `--")[1:]
        assert blocks, leaf
        for block in blocks:
            parameter = block.split("`", 1)[0]
            paragraphs = [part for part in block.split("\n\n") if part.strip()]
            assert len(paragraphs) >= 4, (leaf, parameter)
            assert ("**Type / default / values:**" if suffix == ".md" else "**类型/默认值/取值:**") in block, (leaf, parameter)
        names = re.findall(r"^### `--([^`]+)`", params, flags=re.MULTILINE)
        assert len(set(names)) == len(names), leaf
    exemplar = texts["exemplar"]
    assert "--reference-data" in exemplar and "--foreground-source" in exemplar
    assert "Quick Start" in exemplar or "快速开始" in exemplar
    assert "--categories" in exemplar


@pytest.mark.parametrize("operation", ["discover", "predict"])
def test_crop_distance_option_immediately_follows_mode(operation):
    options = _leaf(operation).params
    names = [option.name for option in options]
    index = names.index("save_object_crops")
    panel = {"discover": "Discovery", "predict": "Inference"}[operation]
    megaregion = next(option for option in options if option.name == "megaregion_distance_px")
    assert megaregion.rich_help_panel == panel
    assert megaregion.default == 5.0


def test_documentation_landing_plan_was_moved_without_losing_steps():
    root = Path(__file__).resolve().parents[3] / "docs/superpowers"
    spec = (root / "specs/2026-09-29-otuformer-documentation-conventions-design.md").read_text()
    plan = root / "plans/2026-09-29-otuformer-documentation-conventions.md"
    assert "## 8. Landing plan for v0.10.1" not in spec
    headings = re.findall(r"^## (\d+)\. ", spec, flags=re.MULTILINE)
    assert headings == [str(number) for number in range(1, 12)]
    assert "allowe\nd values" not in spec
    assert f"../plans/{plan.name}" in spec
    text = plan.read_text()
    for title in ("8.1 README outline", "8.2 Document inventory", "8.3 Help edits", "8.4 Test retargeting", "8.5 Master design edits", "8.6 Version bump"):
        assert title in text
    assert "../specs/2026-09-29-otuformer-documentation-conventions-design.md" in text
    assert "design.md#9-verification-and-acceptance" in text
    assert "design.md#8-deliberately-not-done" in text
    assert "Section 10.8" not in text
    for suffix, heading in ((".md", "## Version Notes"), (".cn.md", "## 版本注记")):
        root_docs = Path(__file__).resolve().parents[3] / "docs/commands"
        for leaf in ("discover", "semantic", "regions", "exemplar"):
            command_doc = (root_docs / f"downstream-segment-{leaf}{suffix}").read_text()
            assert heading not in command_doc

def test_group_help_command_box_uses_workflow_order():
    runner = CliRunner()
    segment = runner.invoke(root_app, ["downstream", "segment", "--help"])
    assert segment.exit_code == 0
    text = segment.output
    assert text.index("discover") < text.index("semantic") < text.index("regions")
    downstream = runner.invoke(root_app, ["downstream", "--help"])
    assert downstream.exit_code == 0
    downstream_text = downstream.output
    assert (
        downstream_text.index("classify")
        < downstream_text.index("measure")
        < downstream_text.index("segment")
    )


def test_exemplar_shared_option_help_and_panels_align_with_sibling_leaves():
    from typer.main import get_command as _get

    root = _get(root_app)
    segment = root.commands["downstream"].commands["segment"]
    leaves = {
        "discover": segment.commands["discover"],
        "regions": segment.commands["regions"],
        "exemplar": segment.commands["exemplar"],
        "train": segment.commands["semantic"].commands["train"],
        "predict": segment.commands["semantic"].commands["predict"],
        "evaluate": segment.commands["semantic"].commands["evaluate"],
    }
    tables = {
        leaf: {
            p.opts[0]: (p.help or "", getattr(p, "rich_help_panel", None))
            for p in command.params
            if p.opts and p.opts[0].startswith("--") and p.name not in ("ctx", "context", "help")
        }
        for leaf, command in leaves.items()
    }
    exemplar = tables["exemplar"]
    role_specific = {
        "--categories",
        "--coco-instances",
        "--counts-reference",
        "--foreground-source",
        "--reference-data",
        "--megaregion-distance-px",
    }
    for option, (help_text, panel) in exemplar.items():
        siblings = {
            leaf: table[option]
            for leaf, table in tables.items()
            if leaf != "exemplar" and option in table
        }
        if not siblings:
            continue
        if option not in role_specific:
            assert any(other_help == help_text for other_help, _ in siblings.values()), option
            assert any(other_panel == panel for _, other_panel in siblings.values()), option
        else:
            assert help_text
    for option in ("--truth-data", "--categories", "--assume-annotations-complete", "--input-bbox-format", "--coco-instances"):
        assert exemplar[option][1] == "Input and identity", option


@pytest.mark.parametrize("suffix", [".md", ".cn.md"])
def test_segment_semantic_manual_coco_contract_is_truth_only(suffix):
    root = Path(__file__).resolve().parents[3]
    text = (root / f"docs/commands/downstream-segment-semantic{suffix}").read_text(encoding="utf-8")
    params = _section(text, "Parameters" if suffix == ".md" else "参数")
    block = params.split("### `--coco-instances`", 1)[1].split("\n### ", 1)[0]
    for forbidden in (
        "--reference-data",
        "--foreground-source",
        "--calibration-data",
        "--calibration-coco-instances",
        "annotation_id",
        "concept category",
        "参考注释",
    ):
        assert forbidden not in block, forbidden
    assert "`train`" in block and "`evaluate`" in block
    assert "`predict`" in block


@pytest.mark.parametrize("suffix", [".md", ".cn.md"])
def test_segment_semantic_manual_summary_supports_trainable_fusion_routes(suffix):
    root = Path(__file__).resolve().parents[3]
    text = (root / f"docs/commands/downstream-segment-semantic{suffix}").read_text(encoding="utf-8")
    summary = _section(text, "Inputs" if suffix == ".md" else "输入")
    stale = (
        "nonlinear/unsupported",
        "single-stage` is the only supported fusion recipe",
        "unsupported and must not be described as fixed linear probes",
        "not silently accepted as linear prediction",
        "非线性/不支持的 trainable 路线",
        "唯一支持的融合配方",
        "不支持，不能描述为固定线性 probe",
        "不会被静默当作线性预测接受",
    )
    for phrase in stale:
        assert phrase not in summary, phrase
    for term in ("same-grid", "multi-scale", "weighted-sum"):
        assert term in summary, term
    assert ("nonlinear" in summary and "fitted fusion" in summary) if suffix == ".md" else (
        "非线性" in summary and "拟合融合" in summary
    )
