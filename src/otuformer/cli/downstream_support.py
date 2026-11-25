"""Shared leaf runtime for ``otuformer downstream classify``.

Parsing, input validation, output safety and the run log live here so each leaf
callback stays thin: it declares options and names its operation. No leaf writes
an artifact before :func:`validate_downstream` accepted the invocation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import typer

from otuformer.cli import format_user_command
from otuformer.cli.constraints import validate_downstream
from otuformer.utils import io as io_utils
from otuformer.utils.logging import TeeLogger

#: Operations that accept a feature source at all.
FEATURE_OPERATIONS = ("train", "predict", "retrieve", "knn", "calibrate")
#: Options whose value is a filesystem path an output must never overwrite.
PROTECTED_INPUTS = (
    "train_data",
    "val_data",
    "input_data",
    "gallery_data",
    "query_data",
    "known_data",
    "unknown_data",
    "truth_data",
    "checkpoint",
    "embeddings",
    "head",
    "calibration",
    "predictions",
)


def _present(values: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: value
        for name, value in values.items()
        if value not in (None, "", False) or name == "out_dir"
    }


def run_leaf(
    ctx: typer.Context, operation: str, log_file: Path, values: Mapping[str, Any]
) -> None:
    """Validate, then hand the invocation to the operation implementation."""
    out_dir = Path(values["out_dir"])
    supplied = _present(values)
    try:
        validate_downstream(
            operation, supplied, explicit_options=frozenset(_explicit(ctx, values))
        )
        io_utils.prepare_output_dir(
            out_dir,
            overwrite=bool(values.get("overwrite")),
            protected_paths=[Path(supplied[name]) for name in PROTECTED_INPUTS if name in supplied],
        )
    except ValueError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    except OSError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error

    command = f"downstream classify {operation}"
    tee = TeeLogger(log_file)
    with tee:
        tee.write(f"Command: {format_user_command(ctx, dict(values), command)}\n")
        tee.write("Parameters: " + _parameters(ctx, values) + "\n")
        from otuformer.downstream.operations import execute

        execute(operation, command, dict(values), out_dir)


def _explicit(ctx: typer.Context, values: Mapping[str, Any]) -> list[str]:
    from typer.core import TyperOption  # noqa: F401  (documentation-only import)

    explicit: list[str] = []
    for name in values:
        source = ctx.get_parameter_source(name)
        if source is None:
            continue
        if str(source).endswith("COMMANDLINE"):
            explicit.append(name)
    return explicit


def _parameters(ctx: typer.Context, values: Mapping[str, Any]) -> str:
    import json

    requested = {}
    for name, value in values.items():
        source = ctx.get_parameter_source(name)
        if source is not None and "DEFAULT" in str(source):
            continue
        if isinstance(value, Path):
            requested[name] = str(value)
        elif value in (None,):
            requested[name] = None
        else:
            requested[name] = value
    return json.dumps(requested, sort_keys=True, default=str)