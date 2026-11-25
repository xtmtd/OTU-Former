"""Versioned downstream run records on the existing provenance envelope.

``extract`` already writes ``run_provenance.json`` with the fields a downstream
run needs (``split``, ``held_out_test``, ``task_head``, ``calibration``,
``thresholds``). Downstream reuses those keys and never redefines them; this
module only fills them with task content and adds the leaf identity.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = 1

#: Envelope fields this module promises to fill (design §6).
ENVELOPE_FIELDS = ("split", "held_out_test", "task_head", "calibration", "thresholds")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _not_provided(reason: str) -> dict[str, str]:
    return {"status": "not_provided", "reason": reason}


def build_downstream_record(
    *,
    command: str,
    operation: str,
    artifact_type: str,
    requested: Mapping[str, Any],
    effective: Mapping[str, Any],
    roles: Mapping[str, Mapping[str, Any]],
    artifacts: Sequence[Mapping[str, Any]],
    split: Mapping[str, Any] | None = None,
    held_out_test: Mapping[str, Any] | None = None,
    task_head: Mapping[str, Any] | None = None,
    calibration: Mapping[str, Any] | None = None,
    thresholds: Mapping[str, Any] | None = None,
    diagnostics: Mapping[str, Any] | None = None,
    status: str = "completed",
) -> dict[str, Any]:
    """Assemble one leaf run record with requested/effective kept separate."""
    if status not in ("running", "completed", "failed", "interrupted"):
        raise ValueError(f"unknown run status {status!r}")
    if not command.startswith("downstream "):
        raise ValueError(
            f"downstream records use the full leaf path as command identity, got {command!r}"
        )
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "command": command,
        "operation": operation,
        "artifact_type": artifact_type,
        "started_at": _utc_now(),
        "ended_at": None if status == "running" else _utc_now(),
        "package": _package_identity(),
        "requested": dict(requested),
        "effective": dict(effective),
        "roles": {name: dict(role) for name, role in roles.items()},
        "artifacts": [dict(item) for item in artifacts],
    }
    record["split"] = dict(split) if split is not None else _not_provided(
        "this operation does not declare a split protocol"
    )
    record["held_out_test"] = (
        dict(held_out_test)
        if held_out_test is not None
        else _not_provided("no held-out test selection was used")
    )
    record["task_head"] = (
        dict(task_head)
        if task_head is not None
        else _not_provided("no task head is trained or applied by this operation")
    )
    record["calibration"] = (
        dict(calibration)
        if calibration is not None
        else _not_provided("no calibration procedure was applied")
    )
    record["thresholds"] = (
        dict(thresholds)
        if thresholds is not None
        else _not_provided("no threshold was selected")
    )
    record["diagnostics"] = dict(diagnostics or {})
    return record


def _package_identity() -> dict[str, Any]:
    from otuformer.utils.logging import _git_commit
    import otuformer

    return {
        "name": "otuformer",
        "version": str(otuformer.__version__),
        "git": {"commit": _git_commit()},
    }


def write_record(path: Path, record: Mapping[str, Any]) -> Path:
    """Write the record last, after every artifact it lists already exists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(record, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return path