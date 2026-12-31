"""Repeatable local benchmarks for model and Flask test-client performance.

This benchmark uses only synthetic messages and the existing training split.
It does not inspect or score holdout messages.
"""

from __future__ import annotations

import json
import platform
import statistics
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from app import create_app
from ml_utils import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    deduplicate_dataset,
    load_dataset,
    split_dataset,
)
from train_model import build_approved_candidate

ROOT = Path(__file__).resolve().parent
BASELINE_PATH = ROOT / "models" / "archive" / "baseline_v1_mnb_word_a1.0" / "spam_classifier.joblib"
OUTPUT_PATH = ROOT / "experiments" / "phase8_runtime_results.json"
SAMPLE = "Congratulations! Claim your cash prize now by visiting example.test/claim"
MESSAGES = [
    SAMPLE,
    "Hi, are we still meeting at 3pm tomorrow?",
    "Your package has shipped. Track it in the app.",
    "URGENT: claim your free reward by replying YES.",
]


def percentile_summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "p50_ms": round(float(np.percentile(array, 50)), 4),
        "p95_ms": round(float(np.percentile(array, 95)), 4),
        "p99_ms": round(float(np.percentile(array, 99)), 4),
        "mean_ms": round(float(np.mean(array)), 4),
    }


def time_ms(call: Callable[[], object]) -> float:
    start = time.perf_counter_ns()
    call()
    return (time.perf_counter_ns() - start) / 1_000_000


def model_measurements(label: str, path: Path, pipeline: Pipeline, X_train, y_train) -> dict:
    load_ms = [time_ms(lambda: joblib.load(path)) for _ in range(20)]
    fit_ms = [time_ms(lambda: pipeline.__class__(steps=pipeline.steps).fit(X_train, y_train)) for _ in range(5)]
    for _ in range(30):
        pipeline.predict([SAMPLE])
        pipeline.predict_proba([SAMPLE])
    inference_ms = [
        time_ms(lambda: (pipeline.predict([SAMPLE]), pipeline.predict_proba([SAMPLE])))
        for _ in range(500)
    ]

    batch_results = []
    for size in (1, 10, 100, 1000):
        batch = (MESSAGES * ((size + len(MESSAGES) - 1) // len(MESSAGES)))[:size]
        elapsed = [time_ms(lambda: pipeline.predict(batch)) for _ in range(30)]
        median = statistics.median(elapsed)
        batch_results.append(
            {
                "batch_size": size,
                "latency": percentile_summary(elapsed),
                "throughput_messages_per_second": round(size / (median / 1000), 1),
            }
        )

    tracemalloc.start()
    loaded = joblib.load(path)
    current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del loaded
    return {
        "name": label,
        "artifact_bytes": path.stat().st_size,
        "load_latency_20_runs": percentile_summary(load_ms),
        "fit_latency_5_runs_training_split_only": percentile_summary(fit_ms),
        "predict_plus_predict_proba_500_runs": percentile_summary(inference_ms),
        "batch_results": batch_results,
        "python_tracemalloc_one_loaded_pipeline": {
            "current_bytes": current_bytes,
            "peak_bytes": peak_bytes,
            "note": "Python traced allocations, not process RSS or total native library memory.",
        },
    }


def main() -> None:
    raw, _ = load_dataset(DEFAULT_DATASET_PATH)
    clean, _ = deduplicate_dataset(raw)
    X_train, _X_holdout, y_train, _y_holdout = split_dataset(clean)

    baseline = joblib.load(BASELINE_PATH)
    candidate = joblib.load(DEFAULT_MODEL_PATH)
    baseline_result = model_measurements("baseline_word_mnb_a1.0", BASELINE_PATH, baseline, X_train, y_train)
    candidate_result = model_measurements("candidate_charwb_mnb_a0.2", DEFAULT_MODEL_PATH, candidate, X_train, y_train)

    app = create_app(rate_limit_max_requests=1000, rate_limit_window_seconds=60)

    def request_once(index: int) -> tuple[int, float]:
        with app.test_client() as client:
            start = time.perf_counter_ns()
            response = client.post(
                "/predict",
                json={"text": MESSAGES[index % len(MESSAGES)]},
                environ_base={"REMOTE_ADDR": f"198.51.100.{index % 200 + 1}"},
            )
            elapsed = (time.perf_counter_ns() - start) / 1_000_000
            return response.status_code, elapsed

    sequential = [request_once(i) for i in range(300)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        concurrent = list(pool.map(request_once, range(300, 460)))

    limited = create_app(rate_limit_max_requests=1, rate_limit_window_seconds=60)
    with limited.test_client() as client:
        first_status = client.post("/predict", json={"text": SAMPLE}).status_code
        rejected = client.post("/predict", json={"text": SAMPLE})
        rejected_status = rejected.status_code
        retry_after = rejected.headers.get("Retry-After")

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "platform": platform.platform()},
        "methodology": {
            "holdout_used": False,
            "training_split_rows": int(len(X_train)),
            "warmup_inference_calls": 30,
            "load_runs": 20,
            "fit_runs": 5,
            "inference_runs": 500,
            "batch_runs_per_size": 30,
            "sequential_api_requests": 300,
            "concurrent_api_requests": 160,
            "concurrent_workers": 16,
            "api_measurement": "Flask test_client; excludes TCP, TLS, reverse proxy and network latency",
            "memory_measurement": "tracemalloc; excludes total process RSS and some native allocations",
        },
        "models": {"baseline": baseline_result, "candidate": candidate_result},
        "api_test_client": {
            "sequential_status_counts": {"200": sum(status == 200 for status, _ in sequential)},
            "sequential_latency": percentile_summary([elapsed for _, elapsed in sequential]),
            "concurrent_status_counts": {"200": sum(status == 200 for status, _ in concurrent)},
            "concurrent_latency": percentile_summary([elapsed for _, elapsed in concurrent]),
            "rate_limit_check": {"first_status": first_status, "rejected_status": rejected_status, "retry_after": retry_after},
        },
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
