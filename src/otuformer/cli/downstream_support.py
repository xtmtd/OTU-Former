"""Shared leaf runtime for ``otuformer downstream classify``.

Parsing, input validation, output safety and the run log live here so each leaf
callback stays thin: it declares options and names its operation. No leaf writes
an artifact before :func:`validate_downstream` accepted the invocation.
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

import typer

from otuformer.cli import format_user_command
from otuformer.cli.constraints import validate_downstream
from otuformer.utils import io as io_utils
from otuformer.utils.logging import TeeLogger, log_block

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
    "resume",
    "input_images_dir",
    "readout_artifact",
)


def _present(values: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: value
        for name, value in values.items()
        if (value is not None and value != "" and value is not False) or name == "out_dir"
    }


def run_leaf(
    ctx: typer.Context, operation: str, log_file: Path, values: Mapping[str, Any]
) -> None:
    """Preflight safely, then run directly into the final output directory."""
    values = dict(values)
    explicit = frozenset(_explicit(ctx, values))
    if operation == "train" and values.get("resume") and not isinstance(
        values.get("resume"), bool
    ):
        try:
            import torch

            from otuformer.downstream.classify.snapshots import (
                peek_resume_reproducibility,
            )
            from otuformer.utils.reproducibility import inherit_replay_options

            saved_settings, _ = peek_resume_reproducibility(Path(values["resume"]))
            if isinstance(saved_settings, Mapping):
                effective = inherit_replay_options(
                    saved_settings,
                    requested={
                        "seed": int(values.get("seed", 42)),
                        "deterministic": bool(values.get("deterministic", False)),
                        "batch_size": int(values.get("batch_size", 32)),
                        "num_workers": int(values.get("num_workers", 0) or 0),
                        "device": str(values.get("device") or "auto"),
                        "cpu_threads": torch.get_num_threads(),
                    },
                    explicit=explicit,
                )
                for key in (
                    "seed",
                    "deterministic",
                    "batch_size",
                    "num_workers",
                    "device",
                ):
                    values[key] = effective[key]
        except Exception:
            # The full snapshot validation runs in prepare() before any output.
            pass
    out_dir = Path(values["out_dir"])
    supplied = _present(values)
    overwrite = bool(values.get("overwrite"))
    try:
        validate_downstream(operation, supplied, explicit_options=explicit)
        from otuformer.utils.reproducibility import preflight_deterministic_runtime

        try:
            preflight_deterministic_runtime(
                bool(values.get("deterministic")),
                device=values.get("device") or "auto",
            )
        except (ValueError, RuntimeError) as exc:
            raise ValueError(str(exc)) from exc
        io_utils.check_output_dir(
            out_dir,
            overwrite=overwrite,
            protected_paths=_protected(supplied),
            allow_existing=bool(values.get("resume")),
        )
    except ValueError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    except OSError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error

    from otuformer.downstream.classify.operations import execute, prepare

    try:
        prepared = prepare(operation, values, explicit=explicit)
        training_in_place = bool((prepared.get("_resume") or {}).get("in_place"))
        batch_in_place = operation in ("predict", "retrieve", "knn") and values.get("resume") is True and prepared.get("_batch_resume") is not None
        in_place = training_in_place or batch_in_place
        protected = [*_protected(supplied), *prepared.get("_protected_paths", ())]
        if training_in_place:
            # Resume rewrites files in place; only its verified latest snapshot
            # may also be an input from this output directory.
            other_inputs = {name: value for name, value in supplied.items() if name != "resume"}
            io_utils.check_output_dir(
                out_dir, overwrite=True,
                protected_paths=[*_protected(other_inputs), *prepared.get("_protected_paths", ())],
            )
        io_utils.prepare_output_dir(
            out_dir, overwrite=overwrite, allow_existing=in_place, protected_paths=protected,
        )
    except (ValueError, OSError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    command = f"downstream classify {operation}"
    started = time.monotonic()
    # Log and artifacts are live in the final directory as soon as execution starts.
    tee = TeeLogger(log_file, append=in_place)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = tee
    sys.stderr = tee
    try:
        if prepared.get("_resume"):
            tee.write(f"[Resume] from {values['resume']}\n")
        tee.write(f"Command: {format_user_command(ctx, dict(values), command)}\n")
        log_block("Parameters", _parameters(ctx, values))
        tee.write("[Stage] execution started\n")
        if values.get("checkpoint"):
            from otuformer.utils.device import resolve_device

            effective = {**values, **(prepared.get("_resume") or {}).get("settings", {})}
            requested_device = str(effective.get("device") or "auto").lower()
            resolved_device = str(resolve_device(requested_device))
            tee.write(
                f"[Info] Device requested={requested_device} resolved={resolved_device}"
                + (" (fallback)" if requested_device != "auto" and requested_device != resolved_device else "")
                + f"; batch_size={effective['batch_size']}; num_workers={effective['num_workers']}\n"
            )
        record = execute(operation, command, dict(values), out_dir, prepared)
        for artifact in record.get("artifacts", []):
            tee.write(f"[Saved] {out_dir / artifact['path']}\n")
        # Final record for the run segment.
        tee.write(f"[Stage] completed in {time.monotonic() - started:.2f}s\n")
    except (Exception, KeyboardInterrupt) as error:
        if isinstance(error, KeyboardInterrupt):
            tee.write("[Error] interrupted\n")
        elif isinstance(error, (ValueError, OSError)):
            # Expected input/validation failure stays concise.
            tee.write(f"[Error] {error or type(error).__name__}\n")
        else:
            # Unexpected execution exception: keep the stack in the run log.
            tee.write(f"[Error] {type(error).__name__}: {error}\n")
            tee.write(traceback.format_exc())
        status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        tee.write(f"[Stage] {status} after {time.monotonic() - started:.2f}s\n")
        if isinstance(error, (ValueError, OSError)):
            raise typer.Exit(code=2) from error
        raise
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        tee.close()


def _protected(supplied: Mapping[str, Any]) -> list[Path]:
    """Every input path this invocation reads, including repeated ones."""
    paths: list[Path] = []
    for name in PROTECTED_INPUTS:
        if name not in supplied:
            continue
        value = supplied[name]
        entries = value if isinstance(value, (list, tuple)) else [value]
        paths.extend(Path(item) for item in entries if item not in (None, "") and not isinstance(item, bool))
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


def _parameters(ctx: typer.Context, values: Mapping[str, Any]) -> dict[str, Any]:
    """Requested values only: parser defaults are omitted, not rendered."""
    requested = {}
    for name, value in values.items():
        source = ctx.get_parameter_source(name)
        if source is not None and getattr(source, "name", "") in ("DEFAULT", "DEFAULT_MAP"):
            continue
        requested[name] = _log_value(value)
    return requested


def _log_value(value: Any) -> Any:
    """JSON-compatible form: paths become strings, also inside repeatable lists."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_log_value(item) for item in value]
    return value
