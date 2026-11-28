"""Artifact writers shared by the downstream leaves.

Every file is written to a ``.part`` sibling and renamed at the end, so a failed
run leaves no half-written artifact beside a completion record.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_rows(
    path: Path, rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Write CSV rows, keeping first-seen column order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or ["sample_id"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    temporary.replace(path)
    return {"path": path.name, "rows": len(rows), "sha256": sha256_file(path)}


def write_csv_table(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """Write positional cells so a modeled class named 'label' is not lost."""
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    temporary.replace(path)
    return {"path": path.name, "rows": len(rows), "sha256": sha256_file(path)}


def write_json(path: Path, payload: Mapping[str, Any], *, sort_keys: bool = True) -> dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=sort_keys, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return {"path": path.name, "sha256": sha256_file(path)}