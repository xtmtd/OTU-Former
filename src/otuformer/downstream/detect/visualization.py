"""Vector PDF plots for detection numeric reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ...utils.confusion import render_confusion_matrix

__all__ = [
    "render_confusion_pdf",
    "render_pr_curve_pdf",
    "render_ap_by_iou_pdf",
    "render_ap_per_class_pdf",
    "render_threshold_curves_pdf",
]


def _save(figure, path: Path, plt) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, format="pdf")
    plt.close(figure)


def render_confusion_pdf(path: Path, metrics: Mapping[str, Any]) -> None:
    labels = list(metrics["confusion"]["labels"])
    matrix = np.asarray(metrics["confusion_normalized"]["matrix"], dtype=float)
    render_confusion_matrix(path, labels, matrix, title="Detection confusion (row-normalized)", bounded=True)


def render_pr_curve_pdf(path: Path, metrics: Mapping[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = metrics["pr_curve"]
    figure, axis = plt.subplots(figsize=(8, 5))
    grouped: dict[str, dict[str, float]] = {}
    for row in rows:
        key = row["category"]
        grouped.setdefault(key, {})[str(row["recall"])] = row["precision"]
    for name, points in sorted(grouped.items()):
        recalls = sorted(float(k) for k in points)
        axis.plot(recalls, [points[str(r)] for r in recalls], label=name)
    axis.set_xlabel("Recall")
    axis.set_ylabel("Interpolated precision")
    axis.set_title(f"PR curve IoU={metrics['settings']['pr_iou']}")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.05)
    if grouped:
        axis.legend(fontsize=7)
    _save(figure, path, plt)


def render_ap_by_iou_pdf(path: Path, metrics: Mapping[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = metrics["ap_by_iou"]
    xs = [row["iou"] for row in rows]
    ys = [np.nan if row["ap"] is None else row["ap"] for row in rows]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(xs, ys, marker="o")
    axis.set_xlabel("IoU threshold")
    axis.set_ylabel("AP")
    axis.set_title("AP by COCO IoU")
    axis.set_ylim(0, 1.02)
    _save(figure, path, plt)


def render_ap_per_class_pdf(path: Path, metrics: Mapping[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = metrics["per_class"]
    names = [row["category"] for row in rows]
    ap = [np.nan if row["ap"] is None else row["ap"] for row in rows]
    ap50 = [np.nan if row["ap50"] is None else row["ap50"] for row in rows]
    positions = np.arange(len(names))
    figure, axis = plt.subplots(figsize=(max(7, len(names) * 0.7 + 2), 4.5))
    width = 0.35
    axis.bar(positions - width / 2, ap, width, label="AP")
    axis.bar(positions + width / 2, ap50, width, label="AP50")
    axis.set_xticks(positions, names, rotation=35, ha="right")
    axis.set_ylabel("AP")
    axis.set_title("Per-class AP / AP50")
    axis.set_ylim(0, 1.02)
    axis.legend()
    _save(figure, path, plt)


def render_threshold_curves_pdf(path: Path, metrics: Mapping[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = metrics["threshold_metrics"]
    available = [row for row in rows if row["available"]]
    figure, axis = plt.subplots(figsize=(8, 5))
    thresholds = [row["score_threshold"] for row in available]
    for key, label in (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")):
        values = [np.nan if row[key] is None else row[key] for row in available]
        axis.plot(thresholds, values, label=label)
    axis.set_xlabel("Score threshold")
    axis.set_ylabel("Operating-point value")
    axis.set_title("Measured diagnostic threshold sweep")
    axis.set_ylim(0, 1.02)
    axis.legend()
    _save(figure, path, plt)
