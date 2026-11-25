"""Downstream task modules: classification, retrieval, kNN and rejection.

The CLI in :mod:`otuformer.cli.downstream_classify` validates and orchestrates;
task behaviour lives here. Each module owns one contract and exposes narrow
entry points, so the parent design's layering rule (CLI parses, core behaves)
holds for the first downstream consumer.
"""

from __future__ import annotations

__all__ = ["data"]