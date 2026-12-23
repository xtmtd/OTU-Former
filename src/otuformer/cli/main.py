"""OTU-Former CLI main entry point."""

from __future__ import annotations

import sys

import typer

from otuformer import __version__
from otuformer.cli import README_URL, docs_url


def detect_removed_no_phylo(argv: list[str]) -> bool:
    return "diversity" in argv and "--no-phylo" in argv


if detect_removed_no_phylo(sys.argv[1:]):
    import typer as _typer

    _typer.echo("Error: --no-phylo is removed; use --phylo to enable MPD.")
    raise _typer.Exit(code=2)

from otuformer.cli import annotate as _annotate_mod
from otuformer.cli import cam as _cam_mod
from otuformer.cli import cluster as _cluster_mod
from otuformer.cli import diversity as _diversity_mod
from otuformer.cli import downstream as _downstream_mod
from otuformer.cli import downstream_classify as _downstream_classify_mod
from otuformer.cli import downstream_detect as _downstream_detect_mod
from otuformer.cli import downstream_measure as _downstream_measure_mod
from otuformer.cli import downstream_segment as _downstream_segment_mod
from otuformer.cli import doctor as _doctor_mod
from otuformer.cli import export as _export_mod
from otuformer.cli import extract as _extract_mod
from otuformer.cli import finetune as _finetune_mod
from otuformer.cli import pretrain as _pretrain_mod
from otuformer.cli import update as _update_mod

app = typer.Typer(
    help=(
        "OTU-Former: image-based morphological OTU delineation toolkit.\n\n"
        "Quick start:\n\n"
        "  otuformer pretrain --train-data images.csv --input-images-dir ./images\n\n"
        "  otuformer finetune --checkpoint runs/pretrain/SSL_latest.pth --train-data labels.csv\n\n"
        "  otuformer extract --checkpoint runs/finetune/finetune_latest.pth --input-images-dir ./images\n\n"
        "  otuformer cluster --embeddings embeddings.csv\n\n"
        "  otuformer doctor\n"
        "\nDocs:\n"
        f"  {README_URL}\n"
    ),
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"otuformer {__version__}")
        raise typer.Exit()


@app.callback()
def main_callback(
    version: bool = typer.Option(
        False,
        "--version",
        "-v",
        callback=_version_callback,
        is_eager=True,
        help="Show version and exit.",
    ),
) -> None:
    pass


app.add_typer(_doctor_mod.app, name="doctor")
app.add_typer(_pretrain_mod.app, name="pretrain")
app.add_typer(_finetune_mod.app, name="finetune")
app.add_typer(_extract_mod.app, name="extract")
app.add_typer(_cluster_mod.app, name="cluster")
app.add_typer(_annotate_mod.app, name="annotate")
app.add_typer(_diversity_mod.app, name="diversity")
app.add_typer(_cam_mod.app, name="cam")
app.add_typer(_export_mod.app, name="export")
app.add_typer(_downstream_mod.app, name="downstream")
app.add_typer(_update_mod.app, name="update")
_downstream_mod.app.add_typer(_downstream_classify_mod.app, name="classify")
_downstream_mod.app.command(
    "measure",
    help=(
        f"{_downstream_measure_mod.measure_command.__doc__}\n"
        f"Docs:\n  {docs_url('downstream-measure')}"
    ),
)(_downstream_measure_mod.measure_command)
_downstream_mod.app.add_typer(_downstream_segment_mod.app, name="segment")
_downstream_mod.app.add_typer(_downstream_detect_mod.app, name="detect")
