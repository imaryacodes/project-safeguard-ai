"""Detailed, reproducible Phase 8 runtime benchmark.

Uses fixed synthetic messages only. It does not read the dataset, retrain a
model, or evaluate the consumed holdout. Raw timing observations are saved so
the accompanying report can be checked against the measurements.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
BASELINE_PATH = ROOT / "models" / "archive" / "baseline_v1_mnb_word_a1.0" / "spam_classifier.joblib"
BASELINE_METADATA_PATH = BASELINE_PATH.with_name("model_metadata.json")
CANDIDATE_PATH = ROOT / "models" / "spam_classifier.joblib"
CANDIDATE_METADATA_PATH = ROOT / "models" / "model_metadata.json"
OUTPUT_PATH = ROOT / "experiments" / "phase8_runtime_detailed.json"
MESSAGES = [
    "Congratulations! Claim your cash prize now at example.test/claim",
    "Hi, are we still meeting at 3pm tomorrow?",
    "Your package has shipped. Track it in the app.",
    "URGENT: claim your free reward by replying YES.",
]


def percentile_summary(values: list[float]) -> dict[str, float]:
    samples = np.asarray(values, dtype=float)
    return {
        "p50_ms": round(float(np.percentile(samples, 50)), 4),
        "p95_ms": round(float(np.percentile(samples, 95)), 4),
        "p99_ms": round(float(np.percentile(samples, 99)), 4),
        "mean_ms": round(float(np.mean(samples)), 4),
    }


def time_ms(call: Callable[[], object]) -> float:
    started = time.perf_counter_ns()
    call()
    return (time.perf_counter_ns() - started) / 1_000_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def process_rss_bytes() -> int:
    """Current process working set on Windows; peak RSS on POSIX systems."""
    if sys.platform == "win32":
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        psapi = ctypes.WinDLL("Psapi.dll")
        kernel32 = ctypes.WinDLL("kernel32.dll")
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.restype = wintypes.HANDLE
        get_process_memory_info = psapi.GetProcessMemoryInfo
        get_process_memory_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        get_process_memory_info.restype = wintypes.BOOL
        ok = get_process_memory_info(
            get_current_process(),
            ctypes.byref(counters),
            counters.cb,
        )
        if not ok:
            raise OSError("GetProcessMemoryInfo failed")
        return int(counters.WorkingSetSize)

    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def isolated_memory_probe(path: Path) -> dict[str, int | str]:
    before = process_rss_bytes()
    loaded = joblib.load(path)
    after = process_rss_bytes()
    result = {
        "measurement": "current process working set" if sys.platform == "win32" else "process peak RSS",
        "before_load_bytes": before,
        "after_load_bytes": after,
        "delta_bytes": after - before,
        "artifact_bytes": path.stat().st_size,
    }
    del loaded
    return result


def model_measurements(name: str, path: Path, pipeline: Pipeline) -> dict:
    load_samples = [time_ms(lambda: joblib.load(path)) for _ in range(20)]
    message = MESSAGES[0]
    for _ in range(30):
        pipeline.predict([message])
        pipeline.predict_proba([message])

    predict_samples = [time_ms(lambda: pipeline.predict([message])) for _ in range(500)]
    predict_and_proba_samples = [
        time_ms(lambda: (pipeline.predict([message]), pipeline.predict_proba([message])))
        for _ in range(500)
    ]

    batches = []
    for size in (1, 10, 100, 1000):
        batch = (MESSAGES * ((size + len(MESSAGES) - 1) // len(MESSAGES)))[:size]
        samples = [time_ms(lambda: pipeline.predict(batch)) for _ in range(30)]
        median = statistics.median(samples)
        batches.append(
            {
                "batch_size": size,
                "latency": percentile_summary(samples),
                "throughput_messages_per_second": round(size / (median / 1000), 2),
                "raw_latency_ms": samples,
            }
        )

    tracemalloc.start()
    loaded = joblib.load(path)
    python_current, python_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del loaded

    isolated_memory = json.loads(
        subprocess.check_output(
            [sys.executable, str(Path(__file__).resolve()), "--memory-probe", str(path)],
            text=True,
        )
    )
    return {
        "name": name,
        "artifact_bytes": path.stat().st_size,
        "artifact_sha256": sha256(path),
        "load_latency": percentile_summary(load_samples),
        "raw_load_latency_ms": load_samples,
        "single_predict_latency": percentile_summary(predict_samples),
        "raw_single_predict_latency_ms": predict_samples,
        "predict_plus_predict_proba_latency": percentile_summary(predict_and_proba_samples),
        "raw_predict_plus_predict_proba_latency_ms": predict_and_proba_samples,
        "batches": batches,
        "python_tracemalloc_one_loaded_pipeline": {
            "current_bytes": python_current,
            "peak_bytes": python_peak,
            "note": "Python traced allocations; excludes some native allocations.",
        },
        "isolated_process_memory": isolated_memory,
    }


def api_measurements(name: str, flask_app, requests_per_level: int = 160) -> dict:
    warmup_statuses = []
    for index in range(20):
        with flask_app.test_client() as client:
            response = client.post(
                "/predict",
                json={"text": MESSAGES[index % len(MESSAGES)]},
                environ_base={"REMOTE_ADDR": f"198.51.100.{index + 1}"},
            )
            warmup_statuses.append(response.status_code)

    def request_once(index: int) -> tuple[int, float]:
        with flask_app.test_client() as client:
            started = time.perf_counter_ns()
            response = client.post(
                "/predict",
                json={"text": MESSAGES[index % len(MESSAGES)]},
                environ_base={"REMOTE_ADDR": f"198.51.100.{index % 200 + 1}"},
            )
            return response.status_code, (time.perf_counter_ns() - started) / 1_000_000

    sequential_started = time.perf_counter_ns()
    sequential = [request_once(i) for i in range(requests_per_level)]
    sequential_wall = (time.perf_counter_ns() - sequential_started) / 1_000_000_000

    concurrent_levels = []
    for workers in (1, 4, 16):
        started = time.perf_counter_ns()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            observations = list(
                pool.map(request_once, range(requests_per_level, requests_per_level * 2))
            )
        wall_seconds = (time.perf_counter_ns() - started) / 1_000_000_000
        statuses = [status for status, _ in observations]
        if any(status != 200 for status in statuses):
            raise RuntimeError(f"Unexpected API statuses during {workers}-worker run: {statuses}")
        latencies = [latency for _, latency in observations]
        concurrent_levels.append(
            {
                "workers": workers,
                "request_count": len(observations),
                "status_counts": {"200": statuses.count(200)},
                "latency": percentile_summary(latencies),
                "raw_latency_ms": latencies,
                "wall_seconds": wall_seconds,
                "throughput_requests_per_second": round(len(observations) / wall_seconds, 2),
            }
        )

    sequential_statuses = [status for status, _ in sequential]
    if any(status != 200 for status in sequential_statuses) or any(s != 200 for s in warmup_statuses):
        raise RuntimeError("Unexpected non-200 response in sequential API benchmark.")
    sequential_latencies = [latency for _, latency in sequential]
    return {
        "name": name,
        "warmup_count": len(warmup_statuses),
        "warmup_status_counts": {"200": warmup_statuses.count(200)},
        "sequential_count": len(sequential),
        "sequential_status_counts": {"200": sequential_statuses.count(200)},
        "sequential_latency": percentile_summary(sequential_latencies),
        "sequential_raw_latency_ms": sequential_latencies,
        "sequential_wall_seconds": sequential_wall,
        "sequential_throughput_requests_per_second": round(len(sequential) / sequential_wall, 2),
        "concurrent_levels": concurrent_levels,
        "measurement_boundary": "Flask test_client only; excludes TCP, TLS, network, reverse proxy, and production WSGI server.",
    }


def rate_limit_measurement(create_app, limit: int = 30, request_count: int = 50) -> dict:
    limited_app = create_app(rate_limit_max_requests=limit, rate_limit_window_seconds=60)
    statuses = []
    latencies = []
    retry_after_values = []
    for _ in range(request_count):
        with limited_app.test_client() as client:
            started = time.perf_counter_ns()
            response = client.post(
                "/predict",
                json={"text": MESSAGES[0]},
                environ_base={"REMOTE_ADDR": "203.0.113.42"},
            )
            latencies.append((time.perf_counter_ns() - started) / 1_000_000)
            statuses.append(response.status_code)
            if response.status_code == 429:
                retry_after_values.append(response.headers.get("Retry-After"))
    counts = {str(status): statuses.count(status) for status in sorted(set(statuses))}
    return {
        "configured_limit": limit,
        "window_seconds": 60,
        "request_count": request_count,
        "status_counts": counts,
        "retry_after_values": retry_after_values,
        "latency": percentile_summary(latencies),
        "raw_status_codes": statuses,
        "raw_latency_ms": latencies,
    }


def main() -> None:
    baseline_model = joblib.load(BASELINE_PATH)
    candidate_model = joblib.load(CANDIDATE_PATH)
    models = {
        "baseline": model_measurements("baseline_word_mnb_a1.0", BASELINE_PATH, baseline_model),
        "candidate": model_measurements("candidate_charwb_mnb_a0.2", CANDIDATE_PATH, candidate_model),
    }

    # Importing app creates its default production app once; both comparison apps
    # below are then created with identical route code and high benchmark limits.
    from app import create_app

    with tempfile.TemporaryDirectory(prefix="safeguard-phase8-") as temp_dir:
        # The archived baseline predates the required top-level threshold field.
        # A temporary metadata copy adds the historical default 0.50 solely to
        # satisfy the current factory schema; the archived file/artifact is not changed.
        baseline_metadata = json.loads(BASELINE_METADATA_PATH.read_text(encoding="utf-8"))
        baseline_metadata["decision_threshold"] = 0.50
        compatible_baseline_metadata = Path(temp_dir) / "baseline_metadata.json"
        compatible_baseline_metadata.write_text(
            json.dumps(baseline_metadata), encoding="utf-8"
        )
        apps = {
            "baseline": create_app(
                model_path=BASELINE_PATH,
                metadata_path=compatible_baseline_metadata,
                rate_limit_max_requests=10000,
                rate_limit_window_seconds=60,
            ),
            "candidate": create_app(
                model_path=CANDIDATE_PATH,
                metadata_path=CANDIDATE_METADATA_PATH,
                rate_limit_max_requests=10000,
                rate_limit_window_seconds=60,
            ),
        }
        api = {label: api_measurements(label, app) for label, app in apps.items()}
        rate_limit = rate_limit_measurement(create_app)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
            "flask": version("Flask"),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
        },
        "methodology": {
            "dataset_accessed": False,
            "training_performed": False,
            "holdout_used": False,
            "fixed_messages": MESSAGES,
            "warmup_model_inference_calls": 30,
            "model_load_runs_per_artifact": 20,
            "single_predict_runs_per_model": 500,
            "predict_plus_predict_proba_runs_per_model": 500,
            "batch_run_count_per_size": 30,
            "batch_sizes": [1, 10, 100, 1000],
            "api_warmup_requests_per_model": 20,
            "sequential_api_requests_per_model": 160,
            "concurrent_requests_per_worker_level_per_model": 160,
            "concurrent_worker_levels": [1, 4, 16],
            "rate_limit_configured_requests": 30,
            "rate_limit_window_seconds": 60,
            "rate_limit_probe_requests": 50,
            "api_boundary": "Flask test_client; no network or production WSGI server",
            "memory_boundary": "Python tracemalloc plus an isolated child-process RSS/working-set delta",
            "baseline_api_metadata_compatibility": "Temporary copy of archived baseline metadata adds decision_threshold=0.50 required by current app factory; baseline backup files remain unchanged.",
        },
        "models": models,
        "api_test_client": api,
        "rate_limit_test_client": rate_limit,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--memory-probe":
        print(json.dumps(isolated_memory_probe(Path(sys.argv[2]))))
    else:
        main()
