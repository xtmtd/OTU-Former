"""Performance-track contract tests: sync-free decode and per-backend evidence."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "benchmark_detection_performance.py"


def _run_benchmark(tmp_path: Path, *args: str) -> tuple[int, dict, str]:
    output = tmp_path / "benchmark.json"
    command = [
        sys.executable, str(SCRIPT),
        "--warmup", "0", "--iterations", "1",
        "--batch-size", "2", "--query-count", "24", "--classes", "2",
        "--hidden-dim", "8", "--grid-size", "4", "--workers", "0",
        *args, "--output", str(output),
    ]
    completed = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, timeout=180,
    )
    if output.exists():
        payload = json.loads(output.read_text(encoding="utf-8"))
    else:
        payload = {}
    return completed.returncode, payload, completed.stderr


def test_benchmark_script_cpu_evidence_contract(tmp_path):
    code, payload, stderr = _run_benchmark(tmp_path, "--backend", "cpu")
    assert code == 0, stderr
    assert payload["schema_version"] == 1
    assert set(payload["backend_matrix"]) == {"cpu", "cuda", "mps"}
    for backend, row in payload["backend_matrix"].items():
        assert row["status"] in {"run", "unavailable", "not_run", "fail"}
        if row["status"] in {"unavailable", "not_run"}:
            assert row["reason"]
        if backend != "cpu":
            assert backend not in payload["results"]
    cpu_row = payload["backend_matrix"]["cpu"]
    assert cpu_row["status"] == "run"
    assert cpu_row["track_status"] == {
        "p1_decode": "run",
        "p1_sync_free": "run",
        "p2_batched_prefetch": "run",
    }
    if not torch.cuda.is_available():
        assert payload["backend_matrix"]["cuda"]["status"] == "unavailable"
        assert "cuda" in payload["backend_matrix"]["cuda"]["reason"].lower()
    cpu = payload["results"]["cpu"]
    assert cpu["status"] == "run"
    assert cpu["p1_sync_audit"]["pass"] is True
    assert cpu["p1_sync_audit"]["item_calls"] == 0
    assert cpu["p1_sync_audit"]["tolist_calls"] == 0
    assert cpu["p1_sync_audit"]["bool_calls"] == 0
    assert cpu["p1_sync_audit"]["transition_cpu_calls_batch"] == 1
    assert cpu["p1_sync_audit"]["transition_cpu_calls_single"] == 1
    assert cpu["p1_sync_audit"]["non_affine_cpu_calls_batch"] == 1
    assert cpu["p1_sync_audit"]["non_affine_cpu_calls_single"] == 1
    assert cpu["p1_sync_audit"]["non_affine_elements_batch"] == min(100, 24 * 2) * 8 + 1
    assert cpu["p1_sync_audit"]["pass"] is True
    assert cpu["p1_decode"]["parity_serial_vs_batch"] is True
    assert cpu["p2_pipeline"]["serial_vs_batched_parity"] is True
    for timing in (
        cpu["p1_decode"]["timing"],
        cpu["p2_pipeline"]["prefetch_enabled"],
        cpu["p2_pipeline"]["prefetch_disabled"],
    ):
        assert timing["latency_ms"] == timing["mean_ms"]
        assert timing["per_image_ms"] > 0
        assert timing["throughput_images_per_s"] > 0
        assert timing["iterations"] == 1
        assert timing["warmup"] == 0
        assert timing["batch_size"] == 2
    stages = cpu["stage_breakdown_ms"]
    for key in (
        "input_load_preprocess",
        "source_encode_fusion",
        "model_forward",
        "decode_postprocessing",
        "export_write",
    ):
        assert key in stages
        assert stages[key]["per_image_ms"] > 0
    assert "accounted_stage_sum_mean_ms" in stages
    assert "end_to_end_pipeline_mean_ms" in stages
    assert "accounted_overhead_ms" in stages
    assert cpu["host_rss_bytes"] > 0
    assert cpu["device_memory"]["status"] == "not_applicable"
    assert payload["settings"]["synthetic_inputs"] is True
    assert payload["settings"]["tta_scales"] == []
    assert payload["environment"]["torch"] == torch.__version__


def test_benchmark_script_marks_unavailable_cuda_explicitly(tmp_path):
    if torch.cuda.is_available():
        return
    code, payload, stderr = _run_benchmark(tmp_path, "--backend", "cuda")
    assert code == 0, stderr
    assert payload["results"] == {}
    cuda = payload["backend_matrix"]["cuda"]
    assert cuda["status"] == "unavailable"
    assert cuda["available"] is False
    assert "cuda" in cuda["reason"].lower()
    assert payload["backend_matrix"]["cpu"]["status"] == "not_run"


def test_benchmark_script_mps_conditional_on_development_host(tmp_path):
    import pytest

    available = bool(
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and getattr(torch.backends.mps, "is_built", lambda: True)()
    )
    if not available:
        pytest.skip("MPS is unavailable on this host")
    code, payload, stderr = _run_benchmark(tmp_path, "--backend", "mps")
    assert code == 0, stderr
    assert payload["backend_matrix"]["mps"]["status"] == "run"
    mps = payload["results"]["mps"]
    assert mps["status"] == "run"
    assert mps["p1_sync_audit"]["pass"] is True
    assert mps["p1_decode"]["parity_serial_vs_batch"] is True
    assert mps["p2_pipeline"]["serial_vs_batched_parity"] is True
    assert mps["device_memory"]["status"] == "measured"
