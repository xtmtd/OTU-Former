"""``otuformer downstream`` - help-only navigation for downstream tasks.

This group owns no behaviour and no parameters. It exists so
``downstream classify`` can grow sibling tasks without the root command list
mixing training with task workflows (design §2).
"""

from __future__ import annotations

import typer
from typer.core import TyperGroup

from otuformer.cli import docs_url


class _DownstreamGroup(TyperGroup):
    def list_commands(self, ctx):
        commands = super().list_commands(ctx)
        order = {"classify": 0, "measure": 1, "segment": 2, "detect": 3}
        return sorted(commands, key=lambda name: order.get(name, len(order)))


app = typer.Typer(
    help=(
        "Downstream task workflows built on existing representations.\n\n"
        "Run 'otuformer downstream classify --help' for the image identification\n"
        "workflow (train, predict, retrieve, knn, calibrate, evaluate).\n\n"
        "Run 'otuformer downstream measure --help' for deterministic geometry of\n"
        "existing COCO instances or explicit PNG masks.\n\n"
        "Run 'otuformer downstream segment --help' for foreground discovery and\n"
        "frozen-backbone semantic masks.\n\n"
        "Run 'otuformer downstream detect --help' for axis-aligned box detection\n"
        "training, recoverable prediction and offline evaluation.\n\n"
        "This group is navigation only; it never runs an analysis by itself.\n\n"
        "Docs:\n"
        f"  {docs_url('downstream-classify')}\n"
        f"  {docs_url('downstream-measure')}\n"
        f"  {docs_url('downstream-segment-discover')}\n"
        f"  {docs_url('downstream-segment-semantic-train')}\n"
        f"  {docs_url('downstream-segment-semantic-predict')}\n"
        f"  {docs_url('downstream-segment-semantic-evaluate')}\n"
        f"  {docs_url('downstream-segment-regions')}\n"
        f"  {docs_url('downstream-segment-exemplar')}\n"
        f"  {docs_url('downstream-detect')}"
    ),
    no_args_is_help=True,
    cls=_DownstreamGroup,
    context_settings={"help_option_names": ["-h", "--help"]},
)