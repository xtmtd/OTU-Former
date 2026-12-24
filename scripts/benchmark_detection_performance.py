"""Per-backend, sync-correct detection performance benchmark and parity probe.

This is a synthetic measurement harness for the scoped P1/P2 performance tracks.
It never treats one backend's result as evidence for another and records
explicit unavailable/not-run rows for the CPU/CUDA/MPS matrix.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from otuformer.downstream.detect.artifacts import DetectionProductWriter
from otuformer.downstream.detect.features import prepare_detection_features
from otuformer.downstream.detect.levels import plan_detection_levels
from otuformer.downstream.detect.model import (
    DetectionBatch,
    DetectionRecipe,
    build_detector,
)
from otuformer.downstream.detect.prediction import (
    decode_detections,
    decode_detections_batch,
    iter_predict_detection_batch,
    predict_detection,
)
from otuformer.downstream.detect.records import (
    BranchOutput,
    CategoryMap,
    DetectionRow,
)
from otuformer.vision.geometry import GeometryTrace
from otuformer.vision.spatial_fusion import resolve_spatial_fusion
from otuformer.vision.spatial_source import SpatialGrid


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _device_memory(
    device: torch.device, *, mps_peak_allocated: int | None = None,
) -> dict[str, object]:
    if device.type == "cpu":
        return {"status": "not_applicable", "peak_allocated_bytes": None, "peak_reserved_bytes": None}
    if device.type == "cuda":
        return {
            "status": "measured",
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
    if device.type == "mps":
        return {
            "status": "measured",
            "current_allocated_bytes": int(torch.mps.current_allocated_memory())
            if hasattr(torch.mps, "current_allocated_memory") else None,
            "driver_allocated_bytes": int(torch.mps.driver_allocated_memory())
            if hasattr(torch.mps, "driver_allocated_memory") else None,
            "peak_allocated_bytes": mps_peak_allocated,
            "peak_allocated_scope": "max of current_allocated_memory sampled after measured stages",
            "peak_reserved_bytes": None,
            "peak_reserved_status": "unavailable in torch.mps API",
        }
    return {"status": "unavailable", "peak_allocated_bytes": None, "peak_reserved_bytes": None}


def _statistics(values: list[float], *, batch_size: int, warmup: int) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    mean_ms = float(array.mean())
    ordered = np.sort(array)
    return {
        "warmup": int(warmup),
        "iterations": int(array.shape[0]),
        "batch_size": int(batch_size),
        "mean_ms": mean_ms,
        "median_ms": float(np.median(array)),
        "min_ms": float(ordered[0]),
        "max_ms": float(ordered[-1]),
        "p95_ms": float(ordered[min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))]),
        "per_image_ms": float(mean_ms / max(1, batch_size)),
        "latency_ms": mean_ms,
        "throughput_images_per_s": float(batch_size * 1000.0 / mean_ms) if mean_ms > 0 else None,
    }


def _measure(
    fn,
    *,
    device: torch.device,
    warmup: int,
    iterations: int,
    batch_size: int,
) -> dict[str, float]:
    for _ in range(warmup):
        fn()
        _sync(device)
    samples: list[float] = []
    for _ in range(iterations):
        _sync(device)
        start = time.perf_counter()
        fn()
        _sync(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    return _statistics(samples, batch_size=batch_size, warmup=warmup)


def _make_rows(batch_size: int, *, view_size: int) -> tuple[DetectionRow, ...]:
    return tuple(
        DetectionRow(
            image_key=f"synthetic-{index:03d}.png",
            image_ref=f"synthetic-{index:03d}.png",
            path=None,
            width=view_size,
            height=view_size,
            image_sha256=("a" * 63) + str(index % 10),
            image_snapshot=None,
            coco_image_id=index + 1,
            annotations=(),
            identity={},
        )
        for index in range(batch_size)
    )


def _trace(view_size: int) -> GeometryTrace:
    return GeometryTrace(
        source_wh=(view_size, view_size),
        view_wh=(view_size, view_size),
        operations=(),
        source_to_view=np.eye(3),
        view_to_source=np.eye(3),
    )


def _decode_probe(
    device: torch.device,
    *,
    batch_size: int,
    query_count: int,
    classes: int,
    grid_size: int,
    warmup: int,
    iterations: int,
) -> tuple[dict[str, object], list[torch.Tensor]]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20261224)
    logits = torch.randn((batch_size, query_count, classes), generator=generator) .to(device)
    boxes = torch.empty((batch_size, query_count, 4), dtype=torch.float32)
    boxes[..., 0] = 0.5
    boxes[..., 1] = 0.5
    boxes[..., 2] = 0.2
    boxes[..., 3] = 0.2
    boxes = boxes.to(device)
    active = torch.ones((batch_size, query_count), dtype=torch.bool, device=device)
    output = BranchOutput(logits=logits, boxes=boxes, active=active)
    rows = _make_rows(batch_size, view_size=grid_size)
    traces = tuple(_trace(grid_size) for _ in range(batch_size))

    def serial_reference():
        return tuple(
            decode_detections(
                BranchOutput(
                    logits=logits[index:index + 1],
                    boxes=boxes[index:index + 1],
                    active=active[index:index + 1],
                ),
                rows[index], traces[index], min_score=0.001,
                max_detections=100, scale_index=0, category_indices=None,
            )
            for index in range(batch_size)
        )

    def batched():
        return decode_detections_batch(
            output, rows, traces, min_score=0.001,
            max_detections=100, scale_index=0, category_indices=None,
        )

    reference = serial_reference()
    actual = batched()
    parity = all(
        left.order == right.order
        and left.class_indices.tolist() == right.class_indices.tolist()
        and left.clipped.tolist() == right.clipped.tolist()
        and np.allclose(left.scores, right.scores, atol=1e-6, rtol=0.0)
        and np.allclose(left.boxes_xywh, right.boxes_xywh, atol=1e-5, rtol=0.0)
        for left, right in zip(reference, actual)
    )
    timing = _measure(
        batched, device=device, warmup=warmup, iterations=iterations,
        batch_size=batch_size,
    )
    return {
        "query_count": query_count,
        "classes": classes,
        "parity_serial_vs_batch": bool(parity),
        "timing": timing,
    }, actual


def _sync_audit(device: torch.device, batch_size: int, query_count: int, classes: int) -> dict[str, object]:
    rows = _make_rows(batch_size, view_size=16)
    traces = tuple(_trace(16) for _ in range(batch_size))
    output = BranchOutput(
        logits=torch.zeros((batch_size, query_count, classes), device=device),
        boxes=torch.full((batch_size, query_count, 4), 0.2, device=device),
        active=torch.ones((batch_size, query_count), dtype=torch.bool, device=device),
    )
    original_cpu = torch.Tensor.cpu
    original_item = torch.Tensor.item
    original_tolist = torch.Tensor.tolist
    original_bool = torch.Tensor.__bool__
    cpu_calls: list[int] = []

    def cpu_spy(self, *args, **kwargs):
        cpu_calls.append(int(self.numel()))
        return original_cpu(self, *args, **kwargs)

    def forbidden_item(self, *args, **kwargs):
        raise AssertionError("decode attempted per-scalar .item() synchronization")

    def forbidden_tolist(self, *args, **kwargs):
        raise AssertionError("decode attempted .tolist() synchronization")

    def forbidden_bool(self):
        raise AssertionError("decode attempted device tensor bool synchronization")

    import otuformer.downstream.detect.prediction as prediction_module

    original_validate = prediction_module.validate_detection_support_domain
    torch.Tensor.cpu = cpu_spy
    torch.Tensor.item = forbidden_item
    torch.Tensor.tolist = forbidden_tolist
    torch.Tensor.__bool__ = forbidden_bool
    try:
        before_batch = len(cpu_calls)
        batched = decode_detections_batch(
            output, rows, traces, min_score=0.0,
            max_detections=100, scale_index=0, category_indices=None,
        )
        after_batch = len(cpu_calls)
        before_single = len(cpu_calls)
        single = decode_detections(
            BranchOutput(
                logits=output.logits[:1], boxes=output.boxes[:1], active=output.active[:1],
            ),
            rows[0], traces[0], min_score=0.0,
            max_detections=100, scale_index=0, category_indices=None,
        )
        after_single = len(cpu_calls)
        batch_calls = cpu_calls[before_batch:after_batch]
        single_calls = cpu_calls[before_single:after_single]

        prediction_module.validate_detection_support_domain = (
            lambda trace: (0.0, 0.0, float(trace.source_wh[0]), float(trace.source_wh[1]))
        )
        projective_forward = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0001, 0.0, 1.0]],
            dtype=np.float64,
        )
        projective_trace = GeometryTrace(
            source_wh=(16, 16), view_wh=(16, 16), operations=(),
            source_to_view=projective_forward,
            view_to_source=np.linalg.inv(projective_forward),
        )
        projective_rows = _make_rows(1, view_size=16)
        projective_output = BranchOutput(
            logits=torch.zeros((1, query_count, classes), device=device),
            boxes=torch.full((1, query_count, 4), 0.2, device=device),
            active=torch.ones((1, query_count), dtype=torch.bool, device=device),
        )
        before_projective_batch = len(cpu_calls)
        projection_batch = decode_detections_batch(
            projective_output, projective_rows, (projective_trace,),
            min_score=0.0, max_detections=100, scale_index=0,
            category_indices=None,
        )
        after_projective_batch = len(cpu_calls)
        before_projective_single = len(cpu_calls)
        projection_single = decode_detections(
            BranchOutput(
                logits=projective_output.logits[0],
                boxes=projective_output.boxes[0],
                active=projective_output.active[0],
            ),
            projective_rows[0], projective_trace, min_score=0.0,
            max_detections=100, scale_index=0, category_indices=None,
        )
        after_projective_single = len(cpu_calls)
        projective_batch_calls = cpu_calls[
            before_projective_batch:after_projective_batch
        ]
        projective_single_calls = cpu_calls[
            before_projective_single:after_projective_single
        ]
        return {
            "item_calls": 0,
            "tolist_calls": 0,
            "bool_calls": 0,
            "transition_cpu_calls_batch": len(batch_calls),
            "transition_cpu_calls_single": len(single_calls),
            "transition_elements_batch": batch_calls[0] if batch_calls else None,
            "transition_elements_single": single_calls[0] if single_calls else None,
            "non_affine_cpu_calls_batch": len(projective_batch_calls),
            "non_affine_cpu_calls_single": len(projective_single_calls),
            "non_affine_elements_batch": (
                projective_batch_calls[0] if projective_batch_calls else None
            ),
            "non_affine_elements_single": (
                projective_single_calls[0] if projective_single_calls else None
            ),
            "batch_rows": len(batched),
            "single_rows": int(single.scores.shape[0]),
            "non_affine_batch_rows": len(projection_batch),
            "non_affine_single_rows": int(projection_single.scores.shape[0]),
            "pass": (
                len(batch_calls) == 1 and len(single_calls) == 1
                and len(projective_batch_calls) == 1
                and len(projective_single_calls) == 1
            ),
            "note": (
                "one bounded .cpu() transfer per affine/non-affine decode call; "
                "item/tolist/bool fail fast"
            ),
        }
    finally:
        prediction_module.validate_detection_support_domain = original_validate
        torch.Tensor.cpu = original_cpu
        torch.Tensor.item = original_item
        torch.Tensor.tolist = original_tolist
        torch.Tensor.__bool__ = original_bool


class _SyntheticSource:
    online = True
    layers = ("blocks.11",)

    def __init__(self, *, hidden_dim: int, grid_size: int, view_size: int):
        self.hidden_dim = hidden_dim
        self.grid_size = grid_size
        self.view_size = view_size
        self.contract = SimpleNamespace(
            input_hw=(view_size, view_size),
            patch_hw=(max(1, view_size // grid_size), max(1, view_size // grid_size)),
        )

    def _grid(self, image_row: DetectionRow) -> SpatialGrid:
        base = torch.arange(
            self.hidden_dim * self.grid_size * self.grid_size,
            dtype=torch.float32,
        ).reshape(self.hidden_dim, self.grid_size, self.grid_size)
        offset = float((int(image_row.image_sha256[-1]) if image_row.image_sha256[-1].isdigit() else 0) % 7) / 10.0
        descriptor = (base + offset) / 100.0
        trace = _trace(self.view_size)
        return SpatialGrid(
            image_key=image_row.image_key,
            descriptors=descriptor,
            trace=trace,
            coverage=torch.ones(self.grid_size, self.grid_size),
            conservative_valid=torch.ones(self.grid_size, self.grid_size, dtype=torch.bool),
            identity={},
            layer_descriptors=(descriptor,),
        )

    def prepare_views(self, requests, *, num_workers=0):
        # Synthetic in-memory image work: fixed shape allocation + conversion.
        return [
            SimpleNamespace(
                row=request.row,
                pixels=np.ones(
                    (self.view_size, self.view_size, 3), dtype=np.float32,
                ),
            )
            for request in requests
        ]

    def encode_views(self, views, *, feature_source, requires_grad=False):
        del feature_source, requires_grad
        return [self._grid(view.row) for view in views]

    def iter_grids(self, rows, *, feature_source, batch_size, num_workers):
        del feature_source, batch_size, num_workers
        for image_row in rows:
            yield self._grid(image_row)


def _build_model(
    device: torch.device, *, hidden_dim: int, query_count: int, classes: int,
    grid_size: int,
):
    recipe = DetectionRecipe(
        hidden_dim=hidden_dim,
        encoder_layers=1,
        decoder_layers=1,
        heads=max(1, hidden_dim // 8),
        ffn_dim=max(16, hidden_dim * 2),
        rpe_hidden_dim=max(4, hidden_dim // 2),
        num_queries=query_count,
        one_to_many_queries=0,
        cdn_num_denoising=0,
    )
    fusion_recipe = resolve_spatial_fusion(
        ("blocks.11",), (hidden_dim,), kind="single-stage", aggregation=None,
    )
    categories = CategoryMap(
        tuple(f"class-{index}" for index in range(classes)),
        tuple(100 + index for index in range(classes)),
    )
    model = build_detector(
        recipe, fusion_recipe, categories=categories,
        executed_prefix=1, device=device,
    )
    model.to(device)
    plan = plan_detection_levels(fusion_recipe, (grid_size, grid_size), policy="all")
    return recipe, fusion_recipe, categories, model, plan


def _export_probe(
    device: torch.device,
    rows: tuple[DetectionRow, ...],
    predictions,
    categories: CategoryMap,
    *,
    query_count: int,
    warmup: int,
    iterations: int,
) -> dict[str, object]:
    request = {
        "min_score": 0.001,
        "max_detections": 100,
        "nms_iou": 0.5,
        "categories": [],
        "category_indices": None,
        "tta_scales": [],
        "scale_count": 1,
        "query_capacity": int(query_count),
        "output_bbox_format": "xywh",
        "overlay": "none",
        "persistence_floor": 0.001,
        "prediction_cap": 100,
    }

    def export_once():
        root = Path(tempfile.gettempdir()) / f"otuformer-detect-bench-{uuid.uuid4().hex}"
        binding = {
            "operation": "detection-predict",
            "rows": [
                {
                    "image_key": row.image_key,
                    "image_sha256": row.image_sha256,
                    "width": row.width,
                    "height": row.height,
                }
                for row in rows
            ],
            "head_identity": {"semantic_sha256": "b" * 64},
            "request": request,
            "requested_keys": [row.image_key for row in rows],
        }
        try:
            writer = DetectionProductWriter(
                root,
                binding=binding,
                rows=rows,
                categories=categories,
                request=request,
                model_sha256="b" * 64,
                model_identity={"model_sha256": "b" * 64},
                overlay_settings={
                    "save_overlay": "none",
                    "save_object_crops": "none",
                    "save_masked_image": "none",
                },
            )
            for prediction in predictions:
                writer.write_numeric(prediction)
            writer.finalize("complete", {})
        finally:
            shutil.rmtree(root, ignore_errors=True)

    return _measure(
        export_once, device=device, warmup=warmup, iterations=iterations,
        batch_size=len(rows),
    )


def _run_backend(
    backend: str,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, object]:
    if backend == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(42)
    np.random.seed(42)
    view_size = args.grid_size * 16
    rows = _make_rows(args.batch_size, view_size=view_size)
    recipe, fusion_recipe, categories, model, plan = _build_model(
        device, hidden_dim=args.hidden_dim,
        query_count=args.query_count, classes=args.classes,
        grid_size=args.grid_size,
    )
    mps_samples: list[int] = []

    def sample_device_memory() -> None:
        if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
            mps_samples.append(int(torch.mps.current_allocated_memory()))

    sample_device_memory()
    decode_result, decoded_predictions = _decode_probe(
        device, batch_size=args.batch_size, query_count=args.query_count,
        classes=args.classes, grid_size=view_size, warmup=args.warmup,
        iterations=args.iterations,
    )
    sample_device_memory()
    sync_audit = _sync_audit(
        device, args.batch_size, args.query_count, args.classes,
    )
    source = _SyntheticSource(
        hidden_dim=args.hidden_dim, grid_size=args.grid_size, view_size=view_size,
    )

    # Stage breakdown (each stage measured independently with sync boundaries).
    def input_preprocess():
        source.prepare_views(
            [SimpleNamespace(row=row) for row in rows], num_workers=args.workers,
        )

    input_timing = _measure(
        input_preprocess, device=device, warmup=args.warmup,
        iterations=args.iterations, batch_size=len(rows),
    )

    views = source.prepare_views(
        [SimpleNamespace(row=row) for row in rows], num_workers=args.workers,
    )

    def source_encode_fusion():
        with torch.no_grad():
            prepare_detection_features(
                source, rows, recipe=fusion_recipe, plan=plan,
                requires_grad=False, device=device, num_workers=args.workers,
                feature_batch_size=len(rows), prepared_views=views,
            )

    source_timing = _measure(
        source_encode_fusion, device=device, warmup=args.warmup,
        iterations=args.iterations, batch_size=len(rows),
    )
    levels = prepare_detection_features(
        source, rows, recipe=fusion_recipe, plan=plan,
        requires_grad=False, device=device, num_workers=args.workers,
        feature_batch_size=len(rows), prepared_views=views,
    )

    def model_forward():
        with torch.no_grad():
            return model(DetectionBatch(rows=rows, levels=tuple(levels), targets=None))

    model_timing = _measure(
        model_forward, device=device, warmup=args.warmup,
        iterations=args.iterations, batch_size=len(rows),
    )
    with torch.no_grad():
        model_output = model(DetectionBatch(rows=rows, levels=tuple(levels), targets=None))
    branch = model_output.one_to_one[-1]
    traces = tuple(levels[index][0].trace for index in range(len(rows)))

    def decode_stage():
        return decode_detections_batch(
            branch, rows, traces, min_score=0.001,
            max_detections=100, scale_index=0, category_indices=None,
        )

    decode_stage_timing = _measure(
        decode_stage, device=device, warmup=args.warmup,
        iterations=args.iterations, batch_size=len(rows),
    )
    sample_device_memory()
    export_timing = _export_probe(
        device, rows, decoded_predictions, categories,
        query_count=args.query_count, warmup=args.warmup,
        iterations=args.iterations,
    )
    sample_device_memory()

    settings = {
        "fusion_recipe": fusion_recipe,
        "level_plan": plan,
        "min_score": 0.001,
        "max_detections": 100,
        "nms_iou": 0.5,
        "category_indices": None,
        "num_workers": args.workers,
        "batch_size": args.batch_size,
        "prefetch": True,
    }
    serial_predictions = tuple(
        predict_detection(model, source, row, settings=settings) for row in rows
    )
    batched_outcomes = tuple(
        iter_predict_detection_batch(model, source, rows, settings=settings)
    )
    predict_parity = (
        len(serial_predictions) == len(batched_outcomes)
        and all(
            error is None and prediction is not None
            and serial.order == prediction.order
            and serial.class_indices.tolist() == prediction.class_indices.tolist()
            and serial.clipped.tolist() == prediction.clipped.tolist()
            and np.allclose(serial.scores, prediction.scores, atol=1e-6, rtol=0.0)
            and np.allclose(serial.boxes_xywh, prediction.boxes_xywh, atol=1e-5, rtol=0.0)
            for serial, (prediction, error) in zip(serial_predictions, batched_outcomes)
        )
    )
    def consume_stream():
        count = 0
        for prediction, error in iter_predict_detection_batch(
            model, source, rows, settings=settings,
        ):
            if error is not None:
                raise error
            assert prediction is not None
            count += 1
        return count

    prefetch_timing = _measure(
        consume_stream,
        device=device, warmup=args.warmup, iterations=args.iterations,
        batch_size=len(rows),
    )
    sample_device_memory()
    settings["prefetch"] = False
    no_prefetch_timing = _measure(
        consume_stream,
        device=device, warmup=args.warmup, iterations=args.iterations,
        batch_size=len(rows),
    )
    sample_device_memory()
    stage_sum_ms = (
        input_timing["mean_ms"] + source_timing["mean_ms"]
        + model_timing["mean_ms"] + decode_stage_timing["mean_ms"]
    )
    pipeline_mean_ms = prefetch_timing["mean_ms"]
    return {
        "status": "run",
        "device": str(device),
        "device_memory": _device_memory(
            device, mps_peak_allocated=max(mps_samples) if mps_samples else None,
        ),
        "host_rss_bytes": _rss_bytes(),
        "p1_decode": decode_result,
        "p1_sync_audit": sync_audit,
        "p2_pipeline": {
            "serial_vs_batched_parity": bool(predict_parity),
            "prefetch_enabled": prefetch_timing,
            "prefetch_disabled": no_prefetch_timing,
            "prefetch_enabled_vs_disabled_mean_ratio": (
                float(no_prefetch_timing["mean_ms"] / prefetch_timing["mean_ms"])
                if prefetch_timing["mean_ms"] > 0 else None
            ),
        },
        "stage_breakdown_ms": {
            "input_load_preprocess": input_timing,
            "source_encode_fusion": source_timing,
            "model_forward": model_timing,
            "decode_postprocessing": decode_stage_timing,
            "export_write": export_timing,
            "accounted_stage_sum_mean_ms": stage_sum_ms,
            "end_to_end_pipeline_mean_ms": pipeline_mean_ms,
            "accounted_overhead_ms": pipeline_mean_ms - stage_sum_ms,
            "note": (
                "Stages are measured independently on synthetic inputs; "
                "accounted_overhead_ms is reported separately from stage sums."
            ),
        },
        "recipe_summary": {
            "hidden_dim": args.hidden_dim,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "rpe_hidden_dim": max(4, args.hidden_dim // 2),
            "query_count": args.query_count,
            "one_to_many_queries": 0,
            "cdn_num_denoising": 0,
            "classes": args.classes,
            "tta_scales": [],
            "tta_mode": "single-view",
            "precision": "scratch-fp32",
            "grid_size": args.grid_size,
            "view_size": view_size,
        },
    }


def _availability() -> dict[str, dict[str, object]]:
    cuda_available = bool(torch.cuda.is_available())
    mps_available = bool(
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and getattr(torch.backends.mps, "is_built", lambda: True)()
    )
    return {
        "cpu": {"available": True, "reason": None},
        "cuda": {
            "available": cuda_available,
            "reason": None if cuda_available else "torch.cuda.is_available() is false",
        },
        "mps": {
            "available": mps_available,
            "reason": None if mps_available else "torch.backends.mps is unavailable",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--query-count", type=int, default=300)
    parser.add_argument("--classes", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--grid-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.iterations <= 0 or args.batch_size <= 0:
        parser.error("warmup must be >=0; iterations and batch-size must be >0")
    if args.query_count <= 0 or args.classes <= 0 or args.hidden_dim <= 0 or args.grid_size <= 0:
        parser.error("dimension options must be positive")
    availability = _availability()
    requested = ["cpu", "cuda", "mps"] if args.backend == "auto" else [args.backend]
    matrix: dict[str, dict[str, object]] = {}
    results: dict[str, object] = {}
    for backend in ("cpu", "cuda", "mps"):
        info = availability[backend]
        if backend not in requested:
            status = "not_run" if info["available"] else "unavailable"
            matrix[backend] = {
                "status": status,
                "available": bool(info["available"]),
                "reason": info["reason"] if not info["available"] else "not selected by --backend",
            }
            continue
        if not info["available"]:
            matrix[backend] = {
                "status": "unavailable",
                "available": False,
                "reason": info["reason"],
            }
            continue
        device = torch.device(backend)
        try:
            results[backend] = _run_backend(backend, device, args)
            matrix[backend] = {
                "status": "run",
                "available": True,
                "reason": None,
                "track_status": {
                    "p1_decode": "run",
                    "p1_sync_free": "run",
                    "p2_batched_prefetch": "run",
                },
            }
        except Exception as error:  # noqa: BLE001 - backend availability matrix must record failures
            matrix[backend] = {
                "status": "fail",
                "available": True,
                "reason": f"{type(error).__name__}: {error}",
            }
    payload = {
        "schema_version": 1,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": [sys.executable, *sys.argv],
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "mps_available": availability["mps"]["available"],
            "cuda_available": availability["cuda"]["available"],
        },
        "settings": {
            "warmup": args.warmup,
            "iterations": args.iterations,
            "batch_size": args.batch_size,
            "query_count": args.query_count,
            "classes": args.classes,
            "hidden_dim": args.hidden_dim,
            "grid_size": args.grid_size,
            "workers": args.workers,
            "backend": args.backend,
            "synthetic_inputs": True,
            "precision": "scratch-fp32",
            "tta_scales": [],
            "timing": "sync-correct per backend; latency and throughput reported separately",
        },
        "backend_matrix": matrix,
        "results": results,
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    if any(
        payload["backend_matrix"][backend]["status"] == "fail"
        for backend in requested
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
