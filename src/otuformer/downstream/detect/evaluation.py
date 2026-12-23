"""Offline detection evaluation, CSV reports and vector figures."""

from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path
from typing import Any, Callable, Mapping

from ...downstream.batch_resume import atomic_bytes, json_bytes
from .metrics import compute_detection_metrics
from .records import CategoryMap, DetectionPrediction, DetectionSelection, EvaluationResult
from .visualization import (
    render_ap_by_iou_pdf,
    render_ap_per_class_pdf,
    render_confusion_pdf,
    render_pr_curve_pdf,
    render_threshold_curves_pdf,
)

__all__ = [
    "evaluate_detection_product",
    "write_detection_reports",
    "EvaluationResult",
]

_PER_CLASS = [
    "category_id", "category", "truth_count", "prediction_count", "ap", "ap50",
    "ap75", "tp", "fp", "fn", "precision", "recall", "f1",
]
_PER_IMAGE = [
    "image_key", "status", "truth_count", "prediction_count", "tp", "fp", "fn",
    "count_error", "absolute_count_error", "squared_count_error", "exact_count",
    "empty_false_positives",
]
_PR_CURVE = ["category_id", "category", "iou", "area", "max_detections", "recall", "precision"]
_AP_IOU = ["iou", "ap"]
_THRESHOLD = [
    "score_threshold", "iou_threshold", "max_detections", "tp", "fp", "fn",
    "precision", "recall", "f1", "available",
]
_ERRORS = [
    "image_key", "error", "annotation_id", "detection_id", "true_category_id",
    "predicted_category_id", "score", "iou",
]


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return format(value, ".17g")
    return str(value)


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow([_cell(value) for value in row])
    atomic_bytes(path, buffer.getvalue().encode("utf-8"))


def _file_entry(root: Path, path: Path) -> dict[str, Any]:
    relative = path.relative_to(root).as_posix()
    data = path.read_bytes()
    return {
        "path": relative,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def write_detection_reports(out_dir: Path, metrics: Mapping[str, Any]) -> tuple[Path, ...]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    metrics_rows = [["coverage", "requested", metrics["coverage"]["requested"]]]
    for key in ("success", "empty", "failed"):
        metrics_rows.append(["coverage", key, metrics["coverage"][key]])
    for key, value in metrics["official"].items():
        metrics_rows.append(["AP" if key.startswith("AP") else "AR", key, value])
    for key, value in metrics["operating"].items():
        metrics_rows.append(["operating", key, value])
    for key, value in metrics["counts"].items():
        metrics_rows.append(["counts", key, value])
    path = out_dir / "metrics.csv"
    _write_csv(path, ["group", "metric", "value"], metrics_rows)
    written.append(path)

    per_class_rows = [
        [row.get(key) for key in _PER_CLASS] for row in metrics["per_class"]
    ]
    path = out_dir / "per_class.csv"
    _write_csv(path, _PER_CLASS, per_class_rows)
    written.append(path)

    per_image_rows = [
        [row.get(key) for key in _PER_IMAGE] for row in metrics["per_image"]
    ]
    path = out_dir / "per_image.csv"
    _write_csv(path, _PER_IMAGE, per_image_rows)
    written.append(path)

    path = out_dir / "pr_curve.csv"
    _write_csv(path, _PR_CURVE, [[row.get(k) for k in _PR_CURVE] for row in metrics["pr_curve"]])
    written.append(path)

    path = out_dir / "ap_by_iou.csv"
    _write_csv(path, _AP_IOU, [[row.get(k) for k in _AP_IOU] for row in metrics["ap_by_iou"]])
    written.append(path)

    path = out_dir / "threshold_metrics.csv"
    _write_csv(path, _THRESHOLD, [[row.get(k) for k in _THRESHOLD] for row in metrics["threshold_metrics"]])
    written.append(path)

    path = out_dir / "errors.csv"
    _write_csv(path, _ERRORS, [[row.get(k) for k in _ERRORS] for row in metrics["errors"]])
    written.append(path)

    labels = metrics["confusion"]["labels"]
    confusion_header = ["true_label", *labels]
    for name, key in (("confusion.csv", "confusion"), ("confusion_normalized.csv", "confusion_normalized")):
        rows = [
            [label, *matrix_row]
            for label, matrix_row in zip(labels, metrics[key]["matrix"])
        ]
        path = out_dir / name
        _write_csv(path, confusion_header, rows)
        written.append(path)

    plot_failed = None
    plot_paths = {
        "confusion.pdf": render_confusion_pdf,
        "pr_curve.pdf": render_pr_curve_pdf,
        "ap_by_iou.pdf": render_ap_by_iou_pdf,
        "ap_per_class.pdf": render_ap_per_class_pdf,
        "threshold_curves.pdf": render_threshold_curves_pdf,
    }
    # Transactional owned plot inventory: never leave an old complete figure
    # alongside an incomplete report.
    for name in plot_paths:
        (out_dir / name).unlink(missing_ok=True)
    from ...utils.progress import progress

    for name, renderer in progress(
        plot_paths.items(), desc="Detect evaluate plots", unit="figure", leave=False,
    ):
        target = out_dir / name
        try:
            renderer(target, metrics)
            if not target.is_file() or not target.read_bytes().startswith(b"%PDF"):
                raise ValueError(f"plot writer did not produce a PDF: {name}")
            written.append(target)
        except Exception as error:  # numeric evidence stays intact
            for owned in plot_paths:
                (out_dir / owned).unlink(missing_ok=True)
            plot_failed = f"{name}: {error}"
            break
    status = "complete" if plot_failed is None else "incomplete"
    evaluation_payload = {
        "artifact_type": "detection-evaluation",
        "status": status,
        "settings": metrics["settings"],
        "coverage": metrics["coverage"],
        "input_identity": metrics.get("input_identity", {}),
        "category_mapping": metrics["category_mapping"],
        "unavailable": metrics["unavailable"],
        "files": [_file_entry(out_dir, item) for item in written],
    }
    if plot_failed is not None:
        evaluation_payload["failure"] = plot_failed
    eval_path = out_dir / "evaluation.json"
    atomic_bytes(eval_path, json_bytes(evaluation_payload))
    written.append(eval_path)
    return tuple(written)


def evaluate_detection_product(
    product_dir: Path,
    truth: DetectionSelection,
    *,
    out_dir: Path,
    settings: Mapping[str, Any],
    product_reader: Callable[[Path], Mapping[str, Any]],
) -> EvaluationResult:
    if not isinstance(truth, DetectionSelection):
        raise ValueError("truth must be a DetectionSelection")
    loaded = product_reader(Path(product_dir))
    if not isinstance(loaded, Mapping) or "predictions" not in loaded:
        raise ValueError("product_reader must return predictions mapping")
    manifest = loaded.get("manifest", {})
    if isinstance(manifest, Mapping):
        product_categories = manifest.get("categories")
        if product_categories is not None and product_categories != truth.categories.to_json():
            raise ValueError("product categories differ from truth categories")
        request = manifest.get("request", {})
        requested_keys = manifest.get("requested_keys")
    else:
        request = {}
        requested_keys = None
    local_settings = dict(settings)
    if isinstance(request, Mapping):
        if "min_score" in request and "persistence_floor" not in local_settings:
            local_settings["persistence_floor"] = request["min_score"]
        if "max_detections" in request and "prediction_cap" not in local_settings:
            local_settings["prediction_cap"] = request["max_detections"]
        if "scale_count" in request or "tta_scales" in request:
            local_settings.setdefault("scale_count", request.get("scale_count"))
    if requested_keys is not None:
        local_settings["requested_keys"] = tuple(requested_keys)
    local_settings.setdefault(
        "input_identity",
        {
            "model_identity": manifest.get("model_identity", {}) if isinstance(manifest, Mapping) else {},
            "request": request,
            "product_manifest_status": manifest.get("status") if isinstance(manifest, Mapping) else None,
        },
    )
    predictions = loaded["predictions"]
    if isinstance(predictions, Mapping):
        ordered_keys = list(requested_keys) if requested_keys is not None else list(predictions)
        predictions_tuple = tuple(predictions[key] for key in ordered_keys if key in predictions)
        # Missing requested keys must fail coverage through compute metrics.
        missing = [key for key in ordered_keys if key not in predictions]
        if missing:
            raise ValueError(f"missing requested image(s): {missing}")
    else:
        predictions_tuple = tuple(predictions)
    metrics = compute_detection_metrics(predictions_tuple, truth, settings=local_settings)
    files = write_detection_reports(Path(out_dir), metrics)
    evaluation_path = Path(out_dir) / "evaluation.json"
    import json
    status = json.loads(evaluation_path.read_text())["status"]
    metrics = {**metrics, "status": status}
    return EvaluationResult(metrics=metrics, files=files)
