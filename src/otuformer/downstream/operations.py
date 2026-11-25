"""Operation dispatch for ``otuformer downstream classify`` leaves.

The CLI validates inputs and output safety first; this module maps an operation
name to the task module that implements it. Each branch is added by the task
that owns it, so an unimplemented operation fails loudly instead of writing a
half artifact.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

#: Operations whose implementation arrives with a later plan task.
_PENDING: dict[str, str] = {}


def execute(
    operation: str, command: str, values: Mapping[str, Any], out_dir: Path
) -> None:
    """Run one leaf operation."""
    handler = _HANDLERS.get(operation)
    if handler is None:
        pending = _PENDING.get(operation, "a later task")
        raise RuntimeError(
            f"'{command}' has no implementation yet ({pending}); the CLI, schema "
            "and validation contracts are in place, and this operation is wired "
            "by its own plan task"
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