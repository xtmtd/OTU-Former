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
_PENDING = {
    "train": "Task 3",
    "predict": "Task 5",
    "retrieve": "Task 4",
    "knn": "Task 4",
    "calibrate": "Task 5",
    "evaluate": "Task 6",
}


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


_HANDLERS: dict[str, Callable[[str, Mapping[str, Any], Path], None]] = {}