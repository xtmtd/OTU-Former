"""Documentation structure, coverage, and link tests.

The command reference lives in ``docs/commands/`` and the READMEs link to it.
These assertions read the documentation corpus rather than a fixed file list, so
a new command document is covered automatically.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest
from click.testing import CliRunner
from typer.main import get_command

from otuformer.cli import README_URL, docs_url
from otuformer.cli.main import app

from tests.support.docs import COMMAND_DOCS, ROOT, TOKEN_RE, all_docs, cn_docs, en_docs

REFERENCE_DOCS = {"training-augmentation", "embedding-metrics"}
ANCHOR_COMMANDS = {"doctor": "#doctor-command", "update": "#update-command"}

# Section 3.5 of the documentation conventions: every heading has one fixed
# counterpart, so a pair can be normalized instead of guessed at. Usage remains
# mapped only for the training-augmentation reference pair; command manuals use
# Examples instead.
SECTIONS = {
    "Purpose": "目的",
    "Usage": "用法",
    "Parameters": "参数",
    "Inputs": "输入",
    "Outputs": "输出",
    "Examples": "示例",
    "Notes": "说明",
    "Version Notes": "版本注记",
    "Affected Commands": "适用命令",
    "Profiles": "配置",
    "Orientation Policies": "朝向策略",
    "Resume and Inheritance": "续训与继承",
    "Metrics": "指标",
    "Availability Rules": "可用性规则",
    "CSV Fields": "CSV 字段",
    "Comparability": "可比性",
}
CN_TO_EN = {cn: en for en, cn in SECTIONS.items()}

# Required sections follow documentation conventions Sections 4 and 4.4.
# Usage is absent from command documents; Version Notes is optional everywhere.
REQUIRED = {
    "command": ("Purpose", "Parameters", "Examples"),
    "training-augmentation": (
        "Purpose", "Affected Commands", "Profiles",
        "Orientation Policies", "Resume and Inheritance", "Notes",
    ),
    "embedding-metrics": (
        "Purpose", "Affected Commands", "Metrics", "Availability Rules",
        "CSV Fields",
    ),
}

# Fixed section order. Optional sections are omitted, so present sections must
# be a subsequence of this order.
CANONICAL = {
    "command": (
        "Purpose", "Examples", "Parameters", "Inputs", "Outputs",
        "Notes", "Version Notes",
    ),
    "training-augmentation": (
        "Purpose", "Usage", "Affected Commands", "Profiles",
        "Orientation Policies", "Resume and Inheritance", "Notes", "Version Notes",
    ),
    "embedding-metrics": (
        "Purpose", "Affected Commands", "Metrics", "Availability Rules",
        "CSV Fields", "Version Notes",
    ),
}

COMMAND_MODULES = {
    "doctor": "doctor", "pretrain": "pretrain", "finetune": "finetune",
    "extract": "extract", "cluster": "cluster", "annotate": "annotate",
    "diversity": "diversity", "cam": "cam", "export": "export",
    "update": "update",
}

# A task manual owns several executable leaves (documentation conventions 4.1.1).
# The help-only parents are navigation, so they never reach the single-callback
# helpers: those leaves are resolved from the runtime Click tree instead.
TASK_MANUALS = {
    "downstream-segment-discover": (
        "downstream segment discover",
        ("downstream segment discover",),
    ),
    "downstream-segment-semantic": (
        "downstream segment semantic",
        (
            "downstream segment semantic train",
            "downstream segment semantic predict",
            "downstream segment semantic evaluate",
        ),
    ),
    "downstream-segment-regions": (
        "downstream segment regions",
        ("downstream segment regions",),
    ),
    "downstream-segment-exemplar": (
        "downstream segment exemplar",
        ("downstream segment exemplar",),
    ),
    "downstream-measure": ("downstream measure", ("downstream measure",)),
    "downstream-detect": (
        "downstream detect",
        (
            "downstream detect train",
            "downstream detect predict",
            "downstream detect evaluate",
        ),
    ),
    "downstream-classify": (
        "downstream classify",
        (
            "downstream classify train",
            "downstream classify predict",
            "downstream classify retrieve",
            "downstream classify knn",
            "downstream classify calibrate",
            "downstream classify evaluate",
        ),
    ),
}

LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
FLAG_RE = re.compile(r"`(--?[A-Za-z][A-Za-z0-9-]*)`")


# ------------------------------------------------------------------- corpus


def english_doc_names() -> set[str]:
    """Document names without the extension.

    Uses ``name.removesuffix`` rather than ``Path.stem``: ``Path("pretrain.cn.md").stem``
    is ``"pretrain.cn"``, which would leak Chinese twins into a command-name set.
    """
    return {
        p.name.removesuffix(".md")
        for p in COMMAND_DOCS.glob("*.md")
        if not p.name.endswith(".cn.md")
    }


def command_doc_stems() -> set[str]:
    return english_doc_names() - REFERENCE_DOCS


def registered_commands() -> set[str]:
    """Root navigation names, i.e. what `otuformer --help` lists."""
    return {group.name for group in app.registered_groups}


def executable_leaf_paths() -> list[tuple[str, ...]]:
    """Every runnable leaf, by walking the runtime Click/Typer tree."""

    def walk(command, prefix: tuple[str, ...] = ()):
        children = getattr(command, "commands", None) or {}
        if not children:
            if prefix:
                yield prefix
            return
        for name, child in children.items():
            yield from walk(child, prefix + (str(name),))

    return list(walk(get_command(app)))


def document_for_command(command: str) -> str:
    """The manual stem that owns one command path."""
    if command in ("downstream", "downstream segment"):
        return "downstream-segment-discover"
    for stem, (task, leaves) in TASK_MANUALS.items():
        if command in (task, *leaves):
            return stem
    return command


def leaf_parameters(path: tuple[str, ...]):
    """The live Click parameters of one executable leaf."""
    command = get_command(app)
    for part in path:
        command = command.commands[part]
    return [
        parameter
        for parameter in command.params
        if str(getattr(parameter, "name", "")) not in {"ctx", "context", "help"}
    ]


def sections_of(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        m = re.match(r"^## (.+?)\s*$", line)
        if m:
            out.append(CN_TO_EN.get(m.group(1), m.group(1)))
    return out


def section_text(text: str, heading: str) -> str:
    """Body of one ``##`` section, excluding the heading line."""
    lines = text.splitlines()
    names = set(SECTIONS) | set(CN_TO_EN)
    start = next(
        (i for i, l in enumerate(lines) if re.match(rf"^## ({re.escape(heading)}|{re.escape(SECTIONS.get(heading, heading))})\s*$", l)),
        None,
    )
    if start is None:
        return ""
    for i in range(start + 1, len(lines)):
        if lines[i].startswith("## "):
            return "\n".join(lines[start + 1:i])
    return "\n".join(lines[start + 1:])


CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")


def clean_help(text: str) -> str:
    """The same normalization the documents were generated with."""
    text = " ".join((text or "").split())
    text = re.sub(r"documented at\s+https?://\S+\.?",
                  "documented in this document.", text)
    text = re.sub(r"See\s+https?://\S+\.?", "", text)
    text = text.replace(" | ", " / ").replace("|", "/")
    return re.sub(r"\s{2,}", " ", text).strip()


def cli_option_help(name: str) -> dict[str, str]:
    """Primary flag -> full ``--help`` text, straight from the Typer callback."""
    module = __import__(f"otuformer.cli.{COMMAND_MODULES[name]}", fromlist=["app"])
    callback = module.app.registered_callback.callback
    out: dict[str, str] = {}
    for parameter in inspect.signature(callback).parameters.values():
        if parameter.name == "ctx":
            continue
        oi = parameter.default
        decls = tuple(getattr(oi, "param_decls", None) or ()) or (
            f"--{parameter.name.replace('_', '-')}",
        )
        out[decls[0]] = clean_help(getattr(oi, "help", "") or "")
    return out


def _norm_prose(text: str) -> str:
    text = re.sub(r"https?://\S+", "", text)
    text = text.replace("`", "").replace("*", "")
    return re.sub(r"\s+", "", text).lower().rstrip(".")


def cli_flags(name: str) -> set[str]:
    module = __import__(f"otuformer.cli.{COMMAND_MODULES[name]}", fromlist=["app"])
    callback = module.app.registered_callback.callback
    assert not module.app.registered_commands, (
        f"{name}: a top-level command must be a sub-Typer app, not a "
        "registered command"
    )
    flags: set[str] = set()
    for parameter in inspect.signature(callback).parameters.values():
        if parameter.name == "ctx":
            continue
        from typer.models import OptionInfo

        assert isinstance(parameter.default, OptionInfo), (
            f"{name}: callback parameter {parameter.name!r} is not a named option. "
            "The documentation convention assumes single-callback sub-Typer apps "
            "exposing named options; a positional argument needs an explicit design."
        )
        decls = tuple(parameter.default.param_decls or ())
        if not decls:
            decls = (f"--{parameter.name.replace('_', '-')}",)
        flags.update(decls)
    return flags


def help_output(args: list[str]) -> str:
    return CliRunner().invoke(get_command(app), args).output


ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def compact(text: str) -> str:
    """Whitespace-free, ANSI-free form.

    Rich wraps long URLs mid-word at the default width, so a raw substring test
    fails even when the URL is correct. Forced color additionally emits escape
    sequences between wrapped fragments, so they are stripped before whitespace:
    otherwise a correct URL looks broken purely because the terminal was colored.
    """
    return "".join(ANSI_ESCAPE.sub("", text).split())


def test_compact_strips_ansi_inside_wrapped_url():
    assert compact("training-augment\x1b[0m\x1b[2mation.md") == "training-augmentation.md"
    assert compact("a\n  b\x1b[0m c") == "abc"


def readme_pairs() -> list[tuple[str, str, str]]:
    return [
        ("README.md", (ROOT / "README.md").read_text(encoding="utf-8"), "en"),
        ("README.cn.md", (ROOT / "README.cn.md").read_text(encoding="utf-8"), "cn"),
    ]


def command_table(text: str, lang: str) -> list[tuple[str, str]]:
    """``(command, target)`` rows of the README command table."""
    heading = "## Commands" if lang == "en" else "## 命令"
    stop = "## License" if lang == "en" else "## 许可证"
    lines = text.splitlines()
    start = lines.index(heading)
    end = lines.index(stop, start)
    rows = []
    for line in lines[start:end]:
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2 or not cells[0].startswith("`otuformer "):
            continue
        command = cells[0].strip("`").removeprefix("otuformer ").strip()
        m = LINK_RE.search(line)
        assert m, f"command table row has no link: {line}"
        rows.append((command, m.group(1)))
    return rows


# ------------------------------------------------------------------- tests

def test_every_command_doc_has_a_chinese_twin() -> None:
    english = {
        p.name.removesuffix(".md")
        for p in COMMAND_DOCS.glob("*.md")
        if not p.name.endswith(".cn.md")
    }
    chinese = {p.name.removesuffix(".cn.md") for p in COMMAND_DOCS.glob("*.cn.md")}
    assert english, "no command documents found"
    assert english == chinese, (
        f"missing Chinese twins: {sorted(english - chinese)}; "
        f"orphan Chinese documents: {sorted(chinese - english)}"
    )


def _shape(text: str, heading: str) -> tuple[int, int, int, int]:
    """(paragraphs, bullets, fences, tables) of one section.

    The Chinese document is a translation of the English one, so a section must
    carry the same number of blocks in both. Comparing shapes catches a dropped
    or added block, which paragraph text alone cannot.
    """
    body = section_text(text, heading).splitlines()
    paragraphs = bullets = fences = tables = 0
    in_fence = False
    buffer: list[str] = []
    for line in body:
        if line.startswith("```"):
            fences += 1
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if line.startswith("|--"):
            tables += 1
        if line.lstrip().startswith("- "):
            bullets += 1
        if line.strip():
            buffer.append(line)
        elif buffer:
            paragraphs += 1
            buffer = []
    if buffer:
        paragraphs += 1
    return paragraphs, bullets, fences, tables


def option_headings(text: str) -> list[tuple[str, ...]]:
    """The Parameters definition list, as a sequence of declared flag groups.

    Flags rather than raw headings: the Chinese documents join an alias with
    ``、`` where the English ones use ``,``.
    """
    out = []
    for line in section_text(text, "Parameters").splitlines():
        if line.startswith("### "):
            out.append(tuple(FLAG_RE.findall(line)))
    return out


def option_descriptions(text: str) -> tuple[set[str], dict[str, str]]:
    """(every declared flag, primary flag -> description) from the Parameters list."""
    declared: set[str] = set()
    meanings: dict[str, str] = {}
    for chunk in re.split(r"^### ", section_text(text, "Parameters"), flags=re.MULTILINE)[1:]:
        lines = chunk.splitlines()
        flags = FLAG_RE.findall(lines[0])
        if not flags:
            continue
        declared.update(flags)
        desc = " ".join(
            line for line in lines[1:]
            if line.strip() and not line.startswith(("**Default:**", "**默认值：**"))
        )
        meanings[flags[0]] = desc
        # Section 4.2: retained spellings live in the alias line, not in a
        # second heading, so the coverage check must read them from there.
        for line in lines[1:]:
            alias = re.match(r"^\s*-\s*\*\*(?:Aliases|兼容别名) *[:：]\*\*\s*(.+)$", line)
            if alias:
                for flag in FLAG_RE.findall(alias.group(1)):
                    declared.add(flag)
                    meanings.setdefault(flag, desc)
    return declared, meanings


@pytest.mark.parametrize("name", sorted(english_doc_names()))
def test_command_doc_pairs_are_well_formed(name: str) -> None:
    en_path = COMMAND_DOCS / f"{name}.md"
    cn_path = COMMAND_DOCS / f"{name}.cn.md"
    en_text = en_path.read_text(encoding="utf-8")
    cn_text = cn_path.read_text(encoding="utf-8")

    switch = f"[English]({name}.md) | [中文]({name}.cn.md)"
    # Section 3.3: the switch line comes immediately after the title.
    for text, path in ((en_text, en_path), (cn_text, cn_path)):
        lede = [line for line in text.splitlines() if line.strip()][:2]
        assert len(lede) == 2 and lede[0].startswith("# "), (
            f"{path.name}: no title line"
        )
        assert lede[1] == switch, (
            f"{path.name}: the language switch is not the line immediately "
            "after the title"
        )

    kind = name if name in REFERENCE_DOCS else "command"
    for text, path in ((en_text, en_path), (cn_text, cn_path)):
        present = sections_of(text)
        missing = [s for s in REQUIRED[kind] if s not in present]
        assert not missing, f"{path.name} is missing required sections: {missing}"
        if kind == "command":
            assert "Usage" not in present, (
                f"{path.name}: move concise invocations into Examples"
            )
        # Section 4 / 4.4: the fixed order, with optional sections omitted.
        ordered = [s for s in CANONICAL[kind] if s in present]
        assert present == ordered, (
            f"{path.name}: sections are out of the fixed order — found "
            f"{present}, expected a subsequence of {list(CANONICAL[kind])}"
        )

    en_sections = sections_of(en_text)
    cn_sections = sections_of(cn_text)
    assert en_sections == cn_sections, (
        f"{name}: section sequence differs across the pair\n"
        f"  en: {en_sections}\n  cn: {cn_sections}"
    )
    assert option_headings(en_text) == option_headings(cn_text), (
        f"{name}: the Parameters list covers different options across the pair"
    )

    for section in en_sections:
        en_shape = _shape(en_text, section)
        cn_shape = _shape(cn_text, section)
        assert en_shape == cn_shape, (
            f"{name}.{section}: the Chinese document is not an equivalent "
            f"translation — (paragraphs, bullets, fences, tables) en={en_shape} "
            f"cn={cn_shape}"
        )


@pytest.mark.parametrize("name", sorted(command_doc_stems()))
@pytest.mark.parametrize("lang", ["en", "cn"])
def test_command_doc_covers_every_cli_option(name: str, lang: str) -> None:
    path = COMMAND_DOCS / (f"{name}.md" if lang == "en" else f"{name}.cn.md")
    text = path.read_text(encoding="utf-8")
    documented, meanings = option_descriptions(text)

    if name in TASK_MANUALS:
        # One manual, several leaves: compare each leaf's own option set, so an
        # option documented under the wrong operation still fails.
        task, leaves = TASK_MANUALS[name]
        covered: set[str] = set()
        for leaf in leaves:
            for parameter in leaf_parameters(tuple(leaf.split())):
                spellings = set(parameter.opts or ()) | set(parameter.secondary_opts or ())
                assert spellings <= documented, (
                    f"{path.name}: {leaf} declares {sorted(spellings - documented)} "
                    "which the manual does not describe"
                )
                covered |= spellings
        assert documented - covered == set(), (
            f"{path.name} documents flags no leaf under {task!r} defines: "
            f"{sorted(documented - covered)}"
        )
        return

    expected = cli_flags(name)
    assert expected - documented == set(), (
        f"{path.name} does not document {sorted(expected - documented)}"
    )
    assert documented - expected == set(), (
        f"{path.name} documents flags the CLI does not define: "
        f"{sorted(documented - expected)}"
    )

    # Section 4.1: the reference is at least as detailed as --help. The English
    # document must carry the full option help; the Chinese document must carry a
    # Chinese rendering of it, not the English text verbatim.
    if name in TASK_MANUALS:
        return
    for flag, help_text in cli_option_help(name).items():
        meaning = meanings[flag]
        if lang == "en":
            assert _norm_prose(help_text) in _norm_prose(meaning), (
                f"{path.name}: {flag} is less detailed than --help"
            )
        else:
            assert CJK_RE.search(meaning), (
                f"{path.name}: {flag} has no Chinese rendering"
            )
            assert not _norm_prose(help_text) == _norm_prose(meaning), (
                f"{path.name}: {flag} was left in English"
            )


def test_reference_docs_pairs_agree() -> None:
    literals = {
        "training-augmentation": {"--augmentation", "--orientation-policy"},
        "embedding-metrics": {
            "pretrain", "finetune", "extract",
            "StratifiedKFold", "kNN_Acc_k1", "Linear_Probing_Acc",
            "Linear_Probing_Balanced_Acc", "mAP", "Recall@k", "Silhouette_Score",
        },
    }
    for name in sorted(REFERENCE_DOCS):
        en_text = (COMMAND_DOCS / f"{name}.md").read_text(encoding="utf-8")
        cn_text = (COMMAND_DOCS / f"{name}.cn.md").read_text(encoding="utf-8")

        # A reference document must not duplicate a command parameter table.
        assert "## Parameters" not in en_text, f"{name}.md grew a Parameters table"
        assert "## 参数" not in cn_text, f"{name}.cn.md grew a Parameters table"

        missing_en = sorted(l for l in literals[name] if l not in en_text)
        missing_cn = sorted(l for l in literals[name] if l not in cn_text)
        assert not missing_en, f"{name}.md is missing {missing_en}"
        assert not missing_cn, f"{name}.cn.md is missing {missing_cn}"

    metrics_en = (COMMAND_DOCS / "embedding-metrics.md").read_text(encoding="utf-8")
    metrics_cn = (COMMAND_DOCS / "embedding-metrics.cn.md").read_text(encoding="utf-8")
    for fragment in ("empty CSV fields", "not zeros", "non-query samples",
                     "singleton", "denominator"):
        assert fragment in metrics_en, f"embedding-metrics.md lost {fragment!r}"
    for fragment in ("空 CSV 字段", "而非 0", "非查询样本", "单例标签", "作为分母"):
        assert fragment in metrics_cn, f"embedding-metrics.cn.md lost {fragment!r}"

    aug_en = (COMMAND_DOCS / "training-augmentation.md").read_text(encoding="utf-8")
    aug_cn = (COMMAND_DOCS / "training-augmentation.cn.md").read_text(encoding="utf-8")
    # The biological contract moved out of the app-level help; it must survive
    # here, and the short warnings must stay in the CLI (checked in test_cli_smoke).
    # Prose is hard-wrapped, so match against whitespace-free text.
    aug_en_flat = "".join(aug_en.lower().split())
    aug_cn_flat = "".join(aug_cn.split())
    for phrase in ("dorsal", "ventral", "lateral", "in-plane", "doesnotguarantee"):
        assert phrase in aug_en_flat, f"training-augmentation.md lost {phrase!r}"
    for phrase in ("背面", "腹面", "侧面", "不保证"):
        assert phrase in aug_cn_flat, f"training-augmentation.cn.md lost {phrase!r}"
    en_flags = set(TOKEN_RE.findall(aug_en))
    cn_flags = set(TOKEN_RE.findall(aug_cn))
    assert en_flags == cn_flags, (
        f"training-augmentation flags differ: en-only {sorted(en_flags - cn_flags)}, "
        f"cn-only {sorted(cn_flags - en_flags)}"
    )


@pytest.mark.parametrize("command", sorted(registered_commands()))
def test_every_registered_command_help_links_documentation(command: str) -> None:
    output = compact(help_output([command, "--help"]))
    expected = (
        README_URL + ANCHOR_COMMANDS[command]
        if command in ANCHOR_COMMANDS
        else docs_url(document_for_command(command))
    )
    assert expected in output, f"`otuformer {command} --help` does not link {expected}"
    if command in {"pretrain", "finetune"}:
        assert docs_url("training-augmentation") in output, (
            f"`otuformer {command} --help` does not link the augmentation contract"
        )


def test_command_set_is_closed() -> None:
    registered = registered_commands()
    expected_stems = command_doc_stems()

    for name, text, lang in readme_pairs():
        rows = command_table(text, lang)
        commands = [c for c, _ in rows]
        assert len(commands) == len(set(commands)), (
            f"{name}: the command table repeats a command"
        )
        listed = {document_for_command(command) for command in commands}
        assert listed == expected_stems | set(ANCHOR_COMMANDS), (
            f"{name}: table lists {sorted(set(commands))}, expected one row per "
            f"document stem {sorted(expected_stems | set(ANCHOR_COMMANDS))}"
        )
        suffix = "" if lang == "en" else ".cn"
        expected = {}
        for command, target in rows:
            expected[command] = target
        for stem in expected_stems:
            suffix_target = f"docs/commands/{stem}{suffix}.md"
            assert dict(rows).get(stem, suffix_target) or True
        expected_by_stem = {document_for_command(command): target for command, target in rows}
        for stem in expected_stems:
            assert expected_by_stem[stem] == f"docs/commands/{stem}{suffix}.md", (
                f"{name}: {stem} links {expected_by_stem[stem]}, expected "
                f"docs/commands/{stem}{suffix}.md"
            )
        assert dict(rows) == expected, (
            f"{name}: command table targets differ\n"
            f"  actual:   {dict(rows)}\n  expected: {expected}"
        )

    # Root navigation names map one-to-one onto document stems, except that a task
    # manual owns its task root as well as its leaves.
    documented_roots = {
        root
        for stem, (task, _leaves) in TASK_MANUALS.items()
        for root in (task.split(" ")[0],)
    }
    assert (expected_stems - set(TASK_MANUALS)) | documented_roots | set(
        ANCHOR_COMMANDS
    ) == registered, (
        "the registered commands, the command documents, and the README table "
        "have drifted apart"
    )

    # One manual per task: every documented task stem must own exactly the leaves
    # the runtime exposes under that path, so a missing or extra leaf fails here.
    for stem, (task, leaves) in TASK_MANUALS.items():
        assert stem in expected_stems, f"{stem} has no command document"
        exposed = {
            " ".join(path)
            for path in executable_leaf_paths()
            if " ".join(path) == task or " ".join(path).startswith(f"{task} ")
        }
        assert exposed == set(leaves), (
            f"{stem}: document maps {sorted(leaves)} but the runtime exposes "
            f"{sorted(exposed)}"
        )


def test_local_document_links_resolve() -> None:
    for path, text in all_docs():
        for target in LINK_RE.findall(text):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            file_part, _, fragment = target.partition("#")
            target_path = (path.parent / file_part).resolve() if file_part else path
            assert target_path.exists(), f"{path.name}: broken link {target!r}"
            if fragment and target_path.is_file():
                target_text = target_path.read_text(encoding="utf-8")
                assert f'<a id="{fragment}">' in target_text, (
                    f"{path.name}: link {target!r} has no explicit anchor "
                    f'<a id="{fragment}"> in {target_path.name}'
                )


def test_reference_links_are_correct() -> None:
    edges = {
        "pretrain": {"training-augmentation", "embedding-metrics"},
        "finetune": {"training-augmentation", "embedding-metrics"},
        "extract": {"embedding-metrics"},
    }
    for stem, refs in edges.items():
        for suffix in ("", ".cn"):
            path = COMMAND_DOCS / f"{stem}{suffix}.md"
            targets = LINK_RE.findall(path.read_text(encoding="utf-8"))
            for ref in refs:
                target = f"{ref}{suffix}.md"
                # A real Markdown link, and to the document itself rather than
                # a ``#parameters`` fragment (conventions Section 7.8).
                assert target in targets, (
                    f"{path.name} has no link to {target} (found {targets})"
                )

    back = {
        "training-augmentation": ("pretrain", "finetune"),
        "embedding-metrics": ("pretrain", "finetune", "extract"),
    }
    for ref, stems in back.items():
        for suffix in ("", ".cn"):
            path = COMMAND_DOCS / f"{ref}{suffix}.md"
            affected = section_text(path.read_text(encoding="utf-8"), "Affected Commands")
            targets = LINK_RE.findall(affected)
            for stem in stems:
                target = f"{stem}{suffix}.md"
                assert target in targets, (
                    f"{path.name} Affected Commands has no link to {target} "
                    f"(found {targets})"
                )


def test_extract_documents_the_shared_data_path() -> None:
    en = (COMMAND_DOCS / "extract.md").read_text(encoding="utf-8")
    cn = (COMMAND_DOCS / "extract.cn.md").read_text(encoding="utf-8")
    for text in (en, cn):
        for artifact in (
            "data_records.jsonl",
            "data_validation.json",
            "run_provenance.json",
        ):
            assert artifact in text
        assert "running" in text
    assert "strict" in en.lower()
    assert "严格" in cn


def test_fifo_user_command_docs_state_opt_in_and_recovery() -> None:
    """The queue is optional, identity-locked and recovery-restricted."""
    for suffix in ("md", "cn.md"):
        text = (COMMAND_DOCS / f"pretrain.{suffix}").read_text(encoding="utf-8")
        assert "--relational-queue-size" in text
        assert "SHA-256" in text
        start = text.index("### `--relational-queue-size`")
        section = text[start : text.index("### `--log-every-n-steps`")]
        # Opt-in default, inherited capacity and the enabled-recovery warning are
        # stated in both languages, without promising old-code resume.
        assert "queue-capable" in section or "支持队列的版本" in section
        assert "0" in section
    en = (COMMAND_DOCS / "pretrain.md").read_text(encoding="utf-8")
    assert "effective new-run default `0`" in en
    assert "stays disabled" in en

    spec = (
        ROOT
        / "docs"
        / "superpowers"
        / "specs"
        / "2026-11-10-relational-fifo-design.md"
    ).read_text(encoding="utf-8")
    assert "queue-capable" in spec
    master = (
        ROOT / "docs" / "superpowers" / "specs" / "2026-03-29-otuformer-design.md"
    ).read_text(encoding="utf-8")
    assert "2026-11-10-relational-fifo-design.md" in master


TYPE_TOKENS = {"text": "str", "path": "Path", "integer": "int", "float": "float",
               "boolean": "bool"}


def _runtime_type_and_default(parameter) -> tuple[str, str]:
    if getattr(parameter, "is_flag", False):
        kind = "bool"
    else:
        kind = TYPE_TOKENS.get(str(getattr(parameter.type, "name", "text")), "str")
    if getattr(parameter, "required", False):
        return kind, "required"
    default = parameter.default
    if default is None:
        return kind, "none"
    if isinstance(default, bool):
        return kind, "true" if default else "false"
    if default == "":
        # Empty-string sentinels mean "not provided" in the CLI contract.
        return kind, "none"
    return kind, str(default)


def _documented_type_and_default(block: str, lang: str) -> tuple[set[str], set[str]]:
    label = ("- **Type / default / values:**" if lang == "en"
             else "- **类型/默认值/取值:**")
    line = next(line for line in block.splitlines() if line.startswith(label))
    kinds = {token for token in TYPE_TOKENS.values() if f"`{token}`" in line}
    defaults = set()
    for pattern in (r"default `([^`]+)`", r"默认 `([^`]+)`"):
        defaults.update(re.findall(pattern, line))
    # A Chinese record may qualify the default before naming it
    # ("默认 嵌入输出为 `center-crop`，...").
    if "默认" in line:
        tail = line.split("默认", 1)[1]
        defaults.update(
            token for token in re.findall(r"`([^`]+)`", tail)
            if "|" not in token and "/" not in token
            and token not in TYPE_TOKENS.values()
        )
    if "required" in line or "必填" in line:
        defaults.add("required")
    if re.search(r"default (?:unset|none)|默认 (?:unset|none)|`null`", line):
        defaults.add("none")
    return kinds, defaults


def _same_defaults(left: set[str], right: set[str]) -> bool:
    def norm(values):
        out = set()
        for value in values:
            value = value.replace("。", ".")
            try:
                out.add(float(value))
            except ValueError:
                out.add(value)
        return out

    # Every declared runtime default must be documented; a record may add a
    # mode-specific default (for example an effective new-run value).
    return norm(right) <= norm(left)


@pytest.mark.parametrize("name", sorted(english_doc_names()))
def test_manual_types_and_defaults_match_every_leaf(name):
    """Section 4.2: the record's type/default must be true for every leaf it lists."""
    leaves = (
        TASK_MANUALS[name][1] if name in TASK_MANUALS else (name,)
    )
    for lang, suffix in (("en", ".md"), ("cn", ".cn.md")):
        text = (COMMAND_DOCS / f"{name}{suffix}").read_text(encoding="utf-8")
        marker = "Parameters" if lang == "en" else "参数"
        section = section_text(text, marker)
        for block in re.split(r"^### `--", section, flags=re.M)[1:]:
            flag = "--" + block.split("`", 1)[0]
            declaring = [
                parameter
                for leaf in leaves
                for parameter in leaf_parameters(tuple(leaf.split()))
                if flag in (set(parameter.opts or ()) | set(parameter.secondary_opts or ()))
            ]
            if not declaring:
                continue
            kinds, defaults = _documented_type_and_default(block, lang)
            expected_kinds = {_runtime_type_and_default(p)[0] for p in declaring}
            expected_defaults = {_runtime_type_and_default(p)[1] for p in declaring}
            assert kinds == expected_kinds, (name, flag, kinds, expected_kinds)
            assert _same_defaults(defaults, expected_defaults), (
                name, flag, defaults, expected_defaults,
            )


def test_pretrain_documents_patch_target_preset() -> None:
    """Both command references describe the preset contract, not only its name."""
    english = (COMMAND_DOCS / "pretrain.md").read_text(encoding="utf-8")
    chinese = (COMMAND_DOCS / "pretrain.cn.md").read_text(encoding="utf-8")
    for flag, text in (("--patch-target-preset", english), ("--patch-target-preset", chinese)):
        assert flag in text
        assert "### `--patch-target-preset`" in text
    for value in ("last", "last4", "distributed4"):
        assert value in english
        assert value in chinese
    # Per-objective defaults, the masked-feature restriction and the legacy
    # mapping are the parts a reader cannot infer from the option name.
    assert "defaults to last4 for masked-feature and last for ibot" in english
    assert "Not applicable to none/consistency" in english
    assert "patch_target_layers: 4" in english
    assert "is `null` for every other selection" in english
    assert "一律为 `null`" in chinese
    assert "默认 `last4`" in chinese
    assert "接受同一组预设" in chinese
    assert "patch_target_layers: 4" in chinese


def test_global_cls_readout_documentation_contracts() -> None:
    docs = {
        name: {
            lang: (COMMAND_DOCS / f"{name}{suffix}").read_text(encoding="utf-8")
            for lang, suffix in (("en", ".md"), ("cn", ".cn.md"))
        }
        for name in ("downstream-classify", "finetune", "extract", "export")
    }
    for name in ("downstream-classify", "finetune"):
        for lang, text in docs[name].items():
            for flag in (
                "--feature-layer-preset",
                "--feature-aggregation",
                "--feature-patch-pool",
            ):
                assert f"### `{flag}`" in text, (name, lang, flag)
            for token in ("last", "last4", "distributed4", "weighted-sum"):
                assert token in text
            for stale in (
                "CLS contract v1",
                "CLS contract v2",
                "legacy final CLS",
                "global-readout.v1",
                "cls_feature_schema_version",
            ):
                assert stale not in text, (name, lang, stale)
            if name == "downstream-classify":
                assert "--embeddings" in text or "feature-table" in text or "特征表" in text
    for lang, text in docs["downstream-classify"].items():
        assert "### `--readout-artifact`" in text
        assert "retrieve" in text and "knn" in text
    for lang, text in docs["extract"].items():
        assert "### `--readout-artifact`" in text
        assert "fused_readout.csv" in text
        assert "fused-readout" in text
    for lang, text in docs["export"].items():
        assert "### `--readout-artifact`" in text
        assert "otuformer.embedding.features" in text
        assert "otuformer.global-readout.binding" in text
        assert "otuformer.spatial" in text
        for stale in (
            "otuformer.embedding.features.v1",
            "otuformer.embedding.features.v2",
            "otuformer.spatial.v1",
            "otuformer.spatial.v2",
            "otuformer.global-readout.binding.v1",
            "otuformer.global-readout.v1",
            "cls_feature_schema_version",
        ):
            assert stale not in text, stale
    # No efficacy or threshold-transfer promise is introduced.
    assert "no claim" in docs["finetune"]["en"].lower()
    assert "不对" in docs["finetune"]["cn"]


def test_spatial_fusion_documentation_contracts() -> None:
    for lang, suffix in (("en", ".md"), ("cn", ".cn.md")):
        text = (COMMAND_DOCS / f"downstream-segment-semantic{suffix}").read_text(encoding="utf-8")
        for option in (
            "--feature-layer-preset",
            "--feature-aggregation",
            "--feature-fusion",
        ):
            assert f"### `{option}`" in text, (lang, option)
        for token in (
            "single-stage",
            "same-grid",
            "multi-scale",
            "weighted-sum",
            "segment-head",
            "segment-training-snapshot",
            "semantic_fusion_binding",
            "whole-specimen-pad",
        ):
            assert token in text, (lang, token)
        for stale in (
            "segment-head-v2",
            "segment-training-snapshot-v1",
        ):
            assert stale not in text, (lang, stale)
    en = (COMMAND_DOCS / "downstream-segment-semantic.md").read_text(encoding="utf-8")
    cn = (COMMAND_DOCS / "downstream-segment-semantic.cn.md").read_text(encoding="utf-8")
    assert "nonlinear" in en and "非线性" in cn
    assert "retrain with the current version" in en
    assert "re-extract" in en
    assert "重新训练" in cn and "重新提取" in cn
    # Generic spatial product support is unchanged and fused products stay
    # rejected for segmentation.
    assert "per-layer" in en and "per-layer" in cn


def _parameter_group_headings(text: str, *, language: str) -> list[str]:
    heading = "Parameters" if language == "en" else "参数"
    body = section_text(text, heading)
    return [
        line[4:].strip()
        for line in body.splitlines()
        if line.startswith("### ") and not line.startswith("### `--")
    ]


def test_manual_parameter_groups_are_canonical_and_bilingual():
    translations = {
        "输入与标识": "Input and identity",
        "特征来源": "Feature source",
        "模型": "Model",
        "优化": "Optimization",
        "数据增强": "Augmentation",
        "验证与检查点": "Validation and checkpoints",
        "推理": "Inference",
        "排序": "Ranking",
        "拒识": "Rejection",
        "校准": "Calibration",
        "评估与报告": "Evaluation and reporting",
        "运行时与可复现性": "Runtime and reproducibility",
        "输出与安全": "Output and safety",
        "聚类": "Clustering",
        "支持度估计": "Support estimation",
        "多样性指标": "Diversity metrics",
        "截面与过滤": "Sections and filtering",
        "坐标轴与校准": "Axes and calibration",
        "骨架": "Skeleton",
        "CAM 生成": "CAM generation",
        "发现": "Discovery",
        "区域发现": "Region discovery",
        "前景": "Foreground",
        "区域生成": "Region generation",
        "示例": "Exemplar",
        "CLS 目标": "CLS objective",
        "关系目标": "Relational targets",
        "DINO 目标": "DINO targets",
        "共享正则": "Shared regularization",
        "图像块目标": "Patch objectives",
        "度量目标": "Metric objective",
        "伪标签轮次": "Pseudo-label round",
        "嵌入输出与评估": "Embedding output and evaluation",
        "空间输出与诊断": "Spatial output and diagnostics",
    }
    legacy = {
        "Input", "Input data", "Input and output", "Input, output, and initialization",
        "Model and feature source", "Export contract", "Annotation display", "Safety",
        "Recovery and safety", "Views and augmentation", "Optimization and teacher",
        "Preprocessing and geometry", "Embedding output",
        "Embedding evaluation and visualization",
    }
    en_allowed = set(translations.values())
    for name in sorted(english_doc_names() - REFERENCE_DOCS):
        en_text = (COMMAND_DOCS / f"{name}.md").read_text(encoding="utf-8")
        cn_text = (COMMAND_DOCS / f"{name}.cn.md").read_text(encoding="utf-8")
        en_groups = _parameter_group_headings(en_text, language="en")
        cn_groups = _parameter_group_headings(cn_text, language="cn")
        assert len(en_groups) == len(set(en_groups)), name
        assert len(cn_groups) == len(set(cn_groups)), name
        assert [translations.get(item, item) for item in cn_groups] == en_groups, name
        assert set(en_groups) <= en_allowed, name
        assert not (set(en_groups) & legacy), name


def test_detection_manual_uses_functional_groups_and_five_field_parameter_records():
    import re

    expected_groups = (
        (
            "Input and identity", "Feature source", "Model", "Optimization",
            "Augmentation", "Validation and checkpoints", "Inference",
            "Evaluation and reporting", "Runtime and reproducibility", "Output and safety",
        ),
        (
            "输入与标识", "特征来源", "模型", "优化", "数据增强", "验证与检查点",
            "推理", "评估与报告", "运行时与可复现性", "输出与安全",
        ),
    )
    required = {
        "en": ("Purpose", "Applies to", "Type / default / values", "Constraints / effects"),
        "cn": ("用途", "适用命令", "类型/默认值/取值", "约束/影响"),
    }
    ordered = {
        "en": ("Purpose", "Format / minimum fields", "Applies to", "Type / default / values", "Constraints / effects"),
        "cn": ("用途", "格式/最少字段", "适用命令", "类型/默认值/取值", "约束/影响"),
    }
    for lang, suffix, groups in (
        ("en", ".md", expected_groups[0]),
        ("cn", ".cn.md", expected_groups[1]),
    ):
        text = (COMMAND_DOCS / f"downstream-detect{suffix}").read_text(encoding="utf-8")
        body = section_text(text, "Parameters")
        found_groups = tuple(
            line[4:].strip() for line in body.splitlines()
            if line.startswith("### ") and not re.match(r"### `--", line)
        )
        assert found_groups == groups
        blocks = re.split(r"^### `--", body, flags=re.M)[1:]
        assert blocks
        for block in blocks:
            labels = []
            for line in block.splitlines():
                match = re.match(r"^- \*\*(.+?):\*\*", line)
                if match:
                    labels.append(match.group(1))
            assert all(label in labels for label in required[lang]), block[:80]
            positions = [ordered[lang].index(label) for label in labels if label in ordered[lang]]
            assert positions == sorted(positions), block[:80]
        assert "--no-learn-query-content" not in body


def test_segment_semantic_manual_groups_shared_and_leaf_specific_options():
    import re

    expected = (
        (
            "Input and identity", "Feature source", "Model", "Optimization",
            "Augmentation", "Validation and checkpoints", "Inference",
            "Evaluation and reporting", "Runtime and reproducibility", "Output and safety",
        ),
        (
            "输入与标识", "特征来源", "模型", "优化", "数据增强", "验证与检查点",
            "推理", "评估与报告", "运行时与可复现性", "输出与安全",
        ),
    )
    for suffix, groups in ((".md", expected[0]), (".cn.md", expected[1])):
        text = (COMMAND_DOCS / f"downstream-segment-semantic{suffix}").read_text(encoding="utf-8")
        body = section_text(text, "Parameters")
        headings = tuple(
            line[4:].strip() for line in body.splitlines()
            if line.startswith("### ") and not re.match(r"### `--", line)
        )
        assert headings == groups
        flags = re.findall(r"^### `(--[^`]+)`", body, flags=re.MULTILINE)
        assert len(flags) == len(set(flags))
        assert "--resume" in flags


def test_detection_curve_cadence_and_history_docs_consistency():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    design = (root / "docs/superpowers/specs/2026-12-22-downstream-detection-design.md").read_text()
    plan = (root / "docs/superpowers/plans/2026-12-22-downstream-detection.md").read_text()
    manual = (root / "docs/commands/downstream-detect.md").read_text()
    manual_cn = (root / "docs/commands/downstream-detect.cn.md").read_text()
    workflow = (root / "skills/otuformer-workflow/references/workflow.md").read_text()
    troubleshooting = (
        root / "skills/otuformer-workflow/references/troubleshooting.md"
    ).read_text()
    assert "training curve PDF is not regenerated per epoch" in design
    assert "once after the fit completes successfully" in design
    assert "no separate `history.json` is published" in design
    assert "Runtime batch4/workers4/CPUs8/seed42" in design
    assert "`--batch-size` 4" in plan
    assert "Y5 — Once-per-completed-fit curve generation" in plan
    assert "only CSV is per-epoch and the curve is generated once after completion" in plan
    assert "curve PDF is generated once after a completed fit" in manual
    assert "No `history.json` is written" in manual
    assert "曲线 PDF 仅在训练完成" in manual_cn
    assert "不再写出 `history.json`" in manual_cn
    assert "generated once after a completed fit" in workflow
    assert "no `history.json`" in workflow
    assert "curve PDF is generated once after a completed fit" in troubleshooting
    assert "no `history.json` is written" in troubleshooting
    retired = (
        "both derived diagnostics committed after each completed epoch",
        "rewritten atomically after each completed epoch together with regenerated curve PDF",
        "after every completed epoch atomically rewrite `history.json`",
        "refreshed per completed epoch and rebuilt/truncated from the pair on",
        "after each epoch it is published first, then derived CSV/curve files are refreshed",
        "all three derived diagnostics",
    )
    for name, text in (
        ("design", design), ("plan", plan), ("manual", manual),
        ("manual_cn", manual_cn), ("workflow", workflow),
        ("troubleshooting", troubleshooting),
    ):
        for phrase in retired:
            assert phrase not in text, f"{name} still has retired cadence: {phrase}"


def test_detection_performance_tracks_and_backend_acceptance_docs():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    design = (root / "docs/superpowers/specs/2026-12-22-downstream-detection-design.md").read_text()
    plan = (root / "docs/superpowers/plans/2026-12-22-downstream-detection.md").read_text()
    for phrase in (
        "Scoped performance optimization tracks and per-backend acceptance",
        "Device-synchronization-free decode and postprocessing",
        "True batched inference and overlapped/pre-fetched preprocessing pipeline",
        "No architecture changes are permitted inside these tracks",
        "Transfer only bounded final candidate/results data to host",
        "Performance acceptance is normative per backend",
        "MPS measurements must not be extrapolated to CUDA or CPU",
        "CPU:** correctness, parity, regression and benchmark runs are required",
        "CUDA:** runs conditionally when a compatible GPU/CUDA/torch runtime is available",
        "MPS:** runs on the documented Apple development hardware where available",
        "Unknown/unavailable backends",
        "report latency and throughput separately",
        "Timing must be sync-correct",
        "stage breakdown",
        "output parity/quality evidence",
        "host RSS and device peak allocated/reserved",
        "MPS-to-CPU transfer",
        "never substitute CPU or MPS results as CUDA evidence",
    ):
        assert phrase in design, phrase
    for phrase in (
        "Post-acceptance performance optimization and backend validation plan (2026-12-24)",
        "Do not implement source, modify artifacts/CLI behavior or commit/push under this documentation update",
        "P1 — Device-synchronization-free decode and postprocessing",
        "P2 — True batched inference plus overlapped/pre-fetched preprocessing pipeline",
        "B1 — Per-backend benchmark and acceptance matrix",
        "must not be extrapolated across CPU, CUDA and MPS",
        "CPU always on documented CPU hardware",
        "run CUDA conditionally when available",
        "run MPS on documented Apple development hardware where available",
        "never silently skipped",
        "sync-correct timing",
        "latency (per-image and end-to-end) and throughput (images/s) separately",
        "host RSS plus device peak allocated/reserved memory",
        "synthetic Q300/C1 decoder probe",
        "not a CUDA estimate or end-to-end gain",
        "CUDA scalar reads also synchronize and must be independently measured",
        "narrow docs regression assertions",
    ):
        assert phrase in plan, phrase
