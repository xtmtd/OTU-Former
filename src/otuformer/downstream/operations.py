"""Operation dispatch for ``otuformer downstream classify`` leaves.

The CLI validates inputs and output safety first; this module maps an operation
name to the function that implements it. Imports are deferred so the leaf
callbacks stay light and an unknown name fails loudly instead of writing a half
artifact.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping


def execute(
    operation: str, command: str, values: Mapping[str, Any], out_dir: Path
) -> None:
    """Run one leaf operation."""
    handler = _HANDLERS.get(operation)
    if handler is None:
        raise ValueError(
            f"unknown downstream operation {operation!r} for '{command}'; expected "
            f"one of {', '.join(sorted(_HANDLERS))}"
        )
    handler(command, values, Path(out_dir))


def _train(command: str, values: Mapping[str, Any], out_dir: Path) -> None:
    from .commands import run_train

    run_train(values, out_dir)


def _predict(command: str, values: Mapping[str, Any], out_dir: Path) -> None:
    from .commands import run_predict

    run_predict(values, out_dir)


def _calibrate(command: str, values: Mapping[str, Any], out_dir: Path) -> None:
    from .commands import run_calibrate

    run_calibrate(values, out_dir)


def _retrieve(command: str, values: Mapping[str, Any], out_dir: Path) -> None:
    from .commands import run_retrieve

    run_retrieve(values, out_dir)


def _knn(command: str, values: Mapping[str, Any], out_dir: Path) -> None:
    from .commands import run_knn

    run_knn(values, out_dir)


def _evaluate(command: str, values: Mapping[str, Any], out_dir: Path) -> None:
    from .commands import run_evaluate

    run_evaluate(values, out_dir)


_HANDLERS: dict[str, Callable[[str, Mapping[str, Any], Path], None]] = {
    "train": _train,
    "predict": _predict,
    "retrieve": _retrieve,
    "knn": _knn,
    "calibrate": _calibrate,
    "evaluate": _evaluate,
}