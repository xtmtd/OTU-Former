"""Shared leaf runtime for ``otuformer downstream classify``.

Parsing, input validation, output safety and the run log live here so each leaf
callback stays thin: it declares options and names its operation. No leaf writes
an artifact before :func:`validate_downstream` accepted the invocation.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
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
    "input_images_dir",
)


def _present(values: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: value
        for name, value in values.items()
        if value not in (None, "", False) or name == "out_dir"
    }


def _staging_dir(out_dir: Path) -> Path:
    """A sibling directory the run writes into before the target is touched."""
    out_dir = Path(out_dir).expanduser()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.tmp-", dir=out_dir.parent))


def _staged_log(log_file: Path, out_dir: Path, staging: Path) -> Path:
    """Keep the log in the same relative place under the staging directory."""
    try:
        return staging / Path(log_file).relative_to(out_dir)
    except ValueError:
        return staging / "logs" / Path(log_file).name


def run_leaf(
    ctx: typer.Context, operation: str, log_file: Path, values: Mapping[str, Any]
) -> None:
    """Validate, run into a staging directory and only then replace the output.

    Nothing under ``--out-dir`` is cleared before the operation read and joined
    its real inputs, so a validation failure leaves previous results intact.
    """
    out_dir = Path(values["out_dir"])
    supplied = _present(values)
    explicit = frozenset(_explicit(ctx, values))
    overwrite = bool(values.get("overwrite"))
    try:
        validate_downstream(operation, supplied, explicit_options=explicit)
        io_utils.check_output_dir(
            out_dir,
            overwrite=overwrite,
            protected_paths=_protected(supplied),
        )
    except ValueError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    except OSError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error

    try:
        staging = _staging_dir(out_dir)
    except OSError as error:
        typer.echo(f"Error: cannot create a staging directory beside {out_dir}: {error}", err=True)
        raise typer.Exit(code=2) from error
    command = f"downstream classify {operation}"
    # Same log handover as the existing commands: TeeLogger is installed as
    # sys.stdout/stderr for the duration of the run and closed in `finally`.
    tee = TeeLogger(_staged_log(log_file, out_dir, staging))
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = tee
    sys.stderr = tee
    try:
        tee.write(f"Command: {format_user_command(ctx, dict(values), command)}\n")
        tee.write("Parameters: " + _parameters(ctx, values) + "\n")
        from otuformer.downstream.operations import execute

        execute(operation, command, dict(values), staging)
        io_utils.replace_output_dir(staging, out_dir, overwrite=overwrite)
    except ValueError as error:
        # An input or identity problem discovered against real data is still a
        # user-facing CLI error, not a traceback.
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        tee.close()
        # After a successful swap ``staging`` has moved; a failed run leaves no
        # partial artifacts and no removed target behind.
        shutil.rmtree(staging, ignore_errors=True)


def _protected(supplied: Mapping[str, Any]) -> list[Path]:
    """Every input path this invocation reads, including repeated ones."""
    paths: list[Path] = []
    for name in PROTECTED_INPUTS:
        if name not in supplied:
            continue
        value = supplied[name]
        entries = value if isinstance(value, (list, tuple)) else [value]
        paths.extend(Path(item) for item in entries if item not in (None, ""))
    return paths


def _explicit(ctx: typer.Context, values: Mapping[str, Any]) -> list[str]:
    """Option names the user actually typed.

    Click reports this as ``ParameterSource.COMMANDLINE``; comparing the enum by
    name keeps this free of a direct Click import, which the schema-export
    coupling guard covers.
    """
    explicit: list[str] = []
    for name in values:
        source = ctx.get_parameter_source(name)
        if source is not None and getattr(source, "name", "") == "COMMANDLINE":
            explicit.append(name)
    return explicit


def _parameters(ctx: typer.Context, values: Mapping[str, Any]) -> str:
    import json

    requested = {}
    for name, value in values.items():
        source = ctx.get_parameter_source(name)
        if source is not None and getattr(source, "name", "") in ("DEFAULT", "DEFAULT_MAP"):
            continue
        if isinstance(value, Path):
            requested[name] = str(value)
        elif value in (None,):
            requested[name] = None
        else:
            requested[name] = value
    return json.dumps(requested, sort_keys=True, default=str)