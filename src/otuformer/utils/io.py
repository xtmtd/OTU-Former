"""CSV and JSON read/write helpers."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from otuformer.utils.paths import input_dependency_positions


def check_output_dir(
    out_dir: Path,
    *,
    overwrite: bool = False,
    allow_existing: bool = False,
    protected_paths: Sequence[object] = (),
) -> None:
    """Refuse an unsafe output target without changing anything on disk."""
    if out_dir.exists() and overwrite:
        _refuse_clearing_inputs(out_dir, protected_paths)
    elif out_dir.exists() and not allow_existing and any(out_dir.iterdir()):
        raise FileExistsError(
            f"Output directory already contains files: {out_dir}. "
            "Choose another --out-dir or pass --overwrite."
        )


def prepare_output_dir(
    out_dir: Path,
    *,
    overwrite: bool = False,
    allow_existing: bool = False,
    protected_paths: Sequence[object] = (),
) -> Path:
    """Create an output directory without silently replacing existing results.

    ``protected_paths`` are this run's inputs. Clearing a directory that holds
    one of them would delete the data the run is about to read, so that overlap
    is refused before ``rmtree`` runs. Every symlink hop is checked, including
    directory entries inside a link target.
    """
    check_output_dir(
        out_dir,
        overwrite=overwrite,
        allow_existing=allow_existing,
        protected_paths=protected_paths,
    )
    if out_dir.exists() and overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def replace_output_dir(
    staging: Path, out_dir: Path, *, overwrite: bool = False
) -> Path:
    """Swap a completed staging run into place, clearing the target only now.

    A run that fails while reading its inputs leaves the previous output intact,
    because the target is not touched until every artifact exists.
    """
    check_output_dir(out_dir, overwrite=overwrite)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    staging.rename(out_dir)
    return out_dir


def _refuse_clearing_inputs(out_dir: Path, protected_paths: Sequence[object]) -> None:
    """Reject an --overwrite target that is, or holds, one of the inputs."""
    targets = {out_dir, out_dir.expanduser().resolve()}
    for value in protected_paths:
        if not value:
            continue
        for candidate in input_dependency_positions(Path(str(value))):
            for target in targets:
                if candidate == target or target in candidate.parents:
                    raise ValueError(
                        f"--overwrite would clear {target}, which holds the input "
                        f"{candidate}; choose another --out-dir or drop --overwrite."
                    )


def read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(path, **kwargs)


def write_csv(df: pd.DataFrame, path: Path, index: bool = False, **kwargs: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, **kwargs)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(data: dict[str, Any], path: Path, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent)


def write_json_atomic(data: dict[str, Any], path: Path, indent: int = 2) -> None:
    """Same-directory atomic replacement; the previous file survives a failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=indent, allow_nan=False)
            handle.flush()
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
