"""All-pairs cosine similarity products for embedding extraction.

The matrix is computed from exactly the vectors written to ``embeddings.csv``:
same rows, same stable IDs, same order. Nothing here can fail an extraction -
callers keep ``embeddings.csv`` and record an unavailable status instead.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# Opt-in by default: 0 disables the products. A positive bound is a conservative
# dense budget (2000 images is 4e6 float64 cells, ~32 MB), checked before
# allocation so a larger selection cannot exhaust memory.
DEFAULT_MAX_SIMILARITY_IMAGES = 0
DEFAULT_HEATMAP_MAX_IMAGES = 200
HEATMAP_ORDER_MODES = ("input", "hierarchical")
MATRIX_FILE = "similarity_matrix.npy"
CSV_FILE = "similarity_matrix.csv"
HEATMAP_FILE = "similarity_heatmap.pdf"
HEATMAP_ORDER_FILE = "similarity_heatmap_order.csv"


class SimilarityUnavailable(RuntimeError):
    """The selected vectors cannot produce a publishable similarity product."""


def _vectors(frame) -> np.ndarray:
    columns = [column for column in frame.columns if column.startswith("dim_")]
    return frame[columns].to_numpy(dtype=np.float64)


def compute_cosine_similarity(frame) -> tuple[list[str], np.ndarray]:
    """Return ``(ids, matrix)`` in frame order; raises on unusable vectors."""
    ids = [str(value) for value in frame["id"].tolist()]
    if len(set(ids)) != len(ids):
        raise SimilarityUnavailable("duplicate embedding IDs make matrix axes ambiguous")
    values = _vectors(frame)
    invalid = ~np.isfinite(values).all(axis=1)
    norms = np.linalg.norm(values, axis=1)
    invalid |= np.isfinite(values).all(axis=1) & (norms == 0)
    if invalid.any():
        names = ", ".join(ids[index] for index in np.flatnonzero(invalid)[:5])
        raise SimilarityUnavailable(
            f"selected embedding vector unavailable, non-finite or zero-norm: {names}"
        )
    unit = values / norms[:, None]
    matrix = unit @ unit.T
    np.clip(matrix, -1.0, 1.0, out=matrix)
    np.fill_diagonal(matrix, 1.0)
    return ids, matrix


def hierarchical_order(matrix: np.ndarray) -> list[int]:
    """Average-linkage leaf order on cosine distance (``1 - cosine``)."""
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    count = len(matrix)
    if count < 2:
        return list(range(count))
    distance = np.clip(1.0 - matrix, 0.0, 2.0)
    np.fill_diagonal(distance, 0.0)
    merged = linkage(squareform(distance, checks=False), method="average")
    return _canonical_leaves(merged, count)


def _canonical_leaves(merged: np.ndarray, count: int) -> list[int]:
    """Orient every subtree by its smallest input index.

    scipy breaks equal merge heights by array position, which is stable for one
    input but mirrors tied subtrees depending on row order. Orienting by input
    index keeps tied groups in stable input-ID order across repeated runs.
    """
    children = {
        count + row: (int(left), int(right))
        for row, (left, right, *_rest) in enumerate(merged)
    }
    smallest = {index: index for index in range(count)}
    for node in range(count, count + len(merged)):
        left, right = children[node]
        smallest[node] = min(smallest[left], smallest[right])

    order: list[int] = []
    stack = [count + len(merged) - 1]
    while stack:
        node = stack.pop()
        if node < count:
            order.append(node)
            continue
        left, right = children[node]
        if smallest[left] > smallest[right]:
            left, right = right, left
        stack.extend([right, left])
    return order


def _write_matrix_csv(path: Path, ids: list[str], matrix: np.ndarray) -> None:
    """Wide CSV with an ``id`` column; both axes follow this file's order."""
    import pandas as pd

    pd.DataFrame(matrix, index=ids, columns=ids).rename_axis("id").to_csv(
        path, float_format="%.6f"
    )


def _write_order(path: Path, ids: list[str], order: list[int]) -> None:
    import pandas as pd

    pd.DataFrame(
        {"position": range(len(order)), "id": [ids[index] for index in order]}
    ).to_csv(path, index=False)


def _render_heatmap(matrix, ids, order, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = matrix[np.ix_(order, order)]
    labels = [ids[index] for index in order]
    side = 6.0 + min(len(order), 200) * 0.02
    figure, axes = plt.subplots(figsize=(side, side))
    try:
        # Explicit extent keeps a single-image matrix from autoscaling to
        # identical limits, which matplotlib reports as a singular transform.
        extent = (-0.5, len(order) - 0.5, len(order) - 0.5, -0.5)
        image = axes.imshow(
            ordered, cmap="viridis", vmin=-1.0, vmax=1.0, extent=extent
        )
        if len(order) <= 30:
            axes.set_xticks(range(len(order)), labels, rotation=90)
            axes.set_yticks(range(len(order)), labels)
        axes.set_title(f"Global cosine similarity (n={len(order)})")
        figure.colorbar(image, ax=axes, label="cosine similarity")
        figure.tight_layout()
        figure.savefig(path, bbox_inches="tight")
    finally:
        plt.close(figure)


def write_similarity_outputs(
    out_dir: Path,
    frame,
    *,
    heatmap_order: str = "input",
    heatmap_max_images: int = DEFAULT_HEATMAP_MAX_IMAGES,
    max_images: int = DEFAULT_MAX_SIMILARITY_IMAGES,
) -> dict:
    """Stage, then promote the matrix/ID files and the eligible heatmap.

    Returns the resolved status; data problems are reported rather than raised.
    Write failures clean up their own staged and promoted files and re-raise.
    """
    if heatmap_order not in HEATMAP_ORDER_MODES:
        raise ValueError(
            f"--similarity-heatmap-order must be one of {', '.join(HEATMAP_ORDER_MODES)}"
        )
    out_dir = Path(out_dir)
    samples = len(frame)
    if max_images <= 0:
        return {
            "status": "not_requested",
            "reason": (
                "similarity diagnostics are opt-in; pass --similarity-max-images N "
                "(positive) to enable the matrix and heatmap"
            ),
            "samples": samples,
            "max_images": max_images,
        }
    if samples > max_images:
        return {
            "status": "unavailable",
            "reason": (
                f"selected {samples} image(s) exceeds the supported all-pairs "
                f"similarity bound of {max_images}"
            ),
            "samples": samples,
            "max_images": max_images,
        }
    try:
        ids, matrix = compute_cosine_similarity(frame)
    except SimilarityUnavailable as error:
        return {
            "status": "unavailable",
            "reason": str(error),
            "samples": samples,
            "max_images": max_images,
        }

    staging = out_dir / ".staging-similarity"
    staging.mkdir(parents=True, exist_ok=True)
    files = [CSV_FILE, MATRIX_FILE]
    if samples < 2:
        # A 1x1 (or empty) display is not a pairwise comparison; the matrix is
        # still written, but the heatmap is reported skipped instead of drawn.
        heatmap = {
            "status": "skipped",
            "reason": "at least two images are needed for a pairwise heatmap",
            "count": samples,
            "cap": heatmap_max_images,
            "order": heatmap_order,
        }
    elif samples > heatmap_max_images:
        heatmap = {
            "status": "skipped",
            "reason": (
                f"{samples} images exceed the heatmap display cap of "
                f"{heatmap_max_images}"
            ),
            "count": samples,
            "cap": heatmap_max_images,
            "order": heatmap_order,
        }
    else:
        order = (
            list(range(samples))
            if heatmap_order == "input"
            else hierarchical_order(matrix)
        )
        files += [HEATMAP_ORDER_FILE, HEATMAP_FILE]
        heatmap = {
            "status": "written",
            "path": HEATMAP_FILE,
            "order": heatmap_order,
            # Pins the ordering procedure, so the figure can be reproduced.
            "linkage": "average" if heatmap_order == "hierarchical" else None,
            "distance": (
                "1 - cosine similarity" if heatmap_order == "hierarchical" else None
            ),
        }

    promoted: list[Path] = []
    try:
        _write_matrix_csv(staging / CSV_FILE, ids, matrix)
        np.save(staging / MATRIX_FILE, matrix)
        if heatmap["status"] == "written":
            _write_order(staging / HEATMAP_ORDER_FILE, ids, order)
            _render_heatmap(matrix, ids, order, staging / HEATMAP_FILE)
        for name in files:
            os.replace(staging / name, out_dir / name)
            promoted.append(out_dir / name)
    except BaseException:
        for path in promoted:
            path.unlink(missing_ok=True)
        raise
    finally:
        for path in staging.glob("*"):
            path.unlink(missing_ok=True)
        staging.rmdir()

    observed = (
        {
            "min": float(matrix.min()),
            "max": float(matrix.max()),
            "mean": float(matrix.mean()),
        }
        if matrix.size
        else None
    )
    return {
        "status": "written",
        "reason": None,
        "samples": samples,
        "max_images": max_images,
        # Both files share this order; the CSV carries the stable ids.
        "matrix": {
            "path": MATRIX_FILE,
            "csv": CSV_FILE,
            "shape": [samples, samples],
            "dtype": "float64",
            "observed": observed,
        },
        "heatmap": heatmap,
        "files": files,
    }
