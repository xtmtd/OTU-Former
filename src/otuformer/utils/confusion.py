"""Importable confusion-matrix renderer shared by classify and segment.

``bounded=False`` reproduces classify's existing layout exactly; segment passes
``bounded=True`` so a very large vocabulary still renders without allocating an
enormous canvas or thousands of tick labels. The bound is presentation only: the
numeric matrices and CSVs always stay complete.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

__all__ = ["render_confusion_matrix"]

MAX_BOUNDED_CLASSES_LABELLED = 32


def _ticks(count: int) -> list[int]:
    if count <= MAX_BOUNDED_CLASSES_LABELLED:
        return list(range(count))
    step = (count - 1) / (MAX_BOUNDED_CLASSES_LABELLED - 1)
    positions = sorted({int(round(index * step)) for index in range(MAX_BOUNDED_CLASSES_LABELLED)})
    positions[-1] = count - 1
    return positions


def render_confusion_matrix(
    path: Path,
    classes: Sequence[str],
    normalized: np.ndarray,
    *,
    title: str,
    bounded: bool = False,
) -> None:
    """Write the row-normalized confusion matrix as a PDF."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    count = len(classes)
    matrix = np.ma.masked_invalid(np.asarray(normalized, dtype=float))
    if not bounded:
        figure, axis = plt.subplots(
            figsize=(max(6, count * 0.45 + 3), max(5, count * 0.45 + 1.5))
        )
    else:
        figure, axis = plt.subplots(figsize=(12, 10))
    try:
        image = axis.imshow(matrix, cmap="Blues", aspect="equal", vmin=0, vmax=1)
        if bounded:
            positions = _ticks(count)
            axis.set_xticks(positions, [classes[index] for index in positions], rotation=45, ha="right")
            axis.set_yticks(positions, [classes[index] for index in positions])
        else:
            axis.set_xticks(range(count), classes, rotation=45, ha="right")
            axis.set_yticks(range(count), classes)
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("True label")
        axis.set_title(title)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        if not bounded:
            figure.tight_layout()
        else:
            figure.subplots_adjust(left=0.18, right=0.92, top=0.92, bottom=0.18)
        figure.savefig(path, format="pdf")
    finally:
        plt.close(figure)
