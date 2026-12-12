"""Documentation corpus helpers shared by documentation and version tests."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMMAND_DOCS = ROOT / "docs" / "commands"
TOKEN_RE = re.compile(r"(?<![\w-])--?[a-z][a-z0-9-]*")


def en_docs() -> list[tuple[Path, str]]:
    """README.md plus every command document that is not a ``.cn.md`` twin."""
    paths = [ROOT / "README.md"] + [
        p for p in sorted(COMMAND_DOCS.glob("*.md"))
        if not p.name.endswith(".cn.md")
    ]
    return [(p, p.read_text(encoding="utf-8")) for p in paths]


def cn_docs() -> list[tuple[Path, str]]:
    """README.cn.md plus every ``.cn.md`` twin."""
    paths = [ROOT / "README.cn.md"] + sorted(COMMAND_DOCS.glob("*.cn.md"))
    return [(p, p.read_text(encoding="utf-8")) for p in paths]


def all_docs() -> list[tuple[Path, str]]:
    return en_docs() + cn_docs()
