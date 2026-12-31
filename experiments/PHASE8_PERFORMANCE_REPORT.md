# Phase 8 — Runtime Performance and Reproducible Benchmarks

## Scope and provenance

The detailed run was generated at `2026-12-31T00:53:20.761111+00:00` by `benchmark_runtime_detailed.py`. Its complete raw observations, environment record, artifact hashes, summaries, and run settings are in [`phase8_runtime_detailed.json`](phase8_runtime_detailed.json). Re-run it with:

```bash
python benchmark_runtime_detailed.py
```

The existing [`phase8_runtime_results.json`](phase8_runtime_results.json) and its prior results were preserved. Its five-run training-fit summaries (baseline p50 161.9703 ms; candidate p50 1,289.0652 ms) were not repeated because this detailed run focuses on inference and API serving. That earlier script used only the 4,125-row training split for fitting and did not evaluate the holdout.

This detailed run accessed no dataset, performed no training, and did not load or evaluate the consumed holdout. Inputs were the four fixed synthetic messages recorded in the raw JSON. The models were the archived word-unigram MultinomialNB baseline and the promoted `char_wb` candidate at its production threshold of `0.50`.

Environment: Windows 10 (`Windows-10-10.0.26300-SP0`), Intel64 Family 6 Model 186 Stepping 2, 12 logical CPUs, Python 3.11.9, scikit-learn 1.8.0, NumPy 2.4.3, joblib 1.5.3, Flask 3.1.3. These figures describe one local host and one run.

## Model-only results

Each model received 30 warm-up calls, then 500 single `predict` timings, 500 `predict` + `predict_proba` timings, and 30 timing samples for each batch size. Load time has 20 timed `joblib.load` samples. Percentiles are calculated over the raw observations; batch throughput is batch size divided by median batch latency.

| Measurement | Baseline | Promoted candidate |
|---|---:|---:|
| Artifact size | 506,833 B | 1,324,321 B |
| `joblib.load`, p50 / p95 / p99 | 88.0138 / 88.9399 / 89.1502 ms | 232.2353 / 235.6111 / 235.6451 ms |
| One-message `predict`, p50 / p95 / p99 | 1.0454 / 1.3215 / 1.5154 ms | 1.4177 / 1.7444 / 2.0051 ms |
| One-message `predict` + `predict_proba`, p50 / p95 / p99 | 2.3605 / 2.7602 / 3.0537 ms | 3.1755 / 3.8344 / 5.6807 ms |
| Batch 100, p50 latency / throughput | 3.2130 ms / 31,124.04 msg/s | 13.6291 ms / 7,337.24 msg/s |
| Batch 1,000, p50 latency / throughput | 18.3322 ms / 54,548.83 msg/s | 121.2285 ms / 8,248.88 msg/s |

The promoted artifact is 2.61× the archived baseline size. In this run its single `predict` p50 was 0.3723 ms higher, and the production-style `predict` + `predict_proba` p50 was 0.8150 ms higher. Batch throughput was lower: about 4.24× lower for 100 messages and 6.61× lower for 1,000 messages. These trade-offs accompany the promoted model’s previously measured classification improvement; this report does not reevaluate classification quality.

## Memory observations

| Measurement | Baseline | Promoted candidate |
|---|---:|---:|
| `tracemalloc` current bytes after one load | 1,094,915 B | 2,765,567 B |
| `tracemalloc` peak bytes during one load | 3,974,500 B | 9,730,227 B |
| Isolated child-process working-set delta | 4,554,752 B | 9,715,712 B |

The Windows working-set measurements came from separate child processes after importing benchmark dependencies. They measure the difference between process working set immediately before and after loading one artifact (baseline: 134,012,928 → 138,567,680 B; candidate: 133,799,936 → 143,515,648 B). They are not a total serving-process memory budget. `tracemalloc` covers Python-traced allocations and misses some native allocations; both measures can vary with allocator state and OS caching.

## Flask API test-client results

API timings include Flask route dispatch, JSON validation/serialization, rate limiter lookup, and classifier calls through `Flask.test_client`. They exclude TCP, TLS, network, reverse proxy, and production WSGI server overhead. For each model there were 20 warm-ups, 160 sequential requests, then 160 requests at each of 1, 4, and 16 worker threads. The throughput denominator is the measured wall time around the whole run, including thread-pool startup for concurrent runs. Each worker request used a separate test client; per-client benchmark limits were set high enough not to reject these requests. Every request in these runs returned HTTP 200.

| Model / run | Requests | p50 / p95 / p99 latency | Aggregate throughput |
|---|---:|---:|---:|
| Baseline sequential | 160 | 3.7080 / 4.2588 / 4.6225 ms | 255.58 req/s |
| Baseline, 1 worker | 160 | 3.9642 / 4.9690 / 6.3428 ms | 229.53 req/s |
| Baseline, 4 workers | 160 | 14.6595 / 28.0858 / 34.7102 ms | 238.88 req/s |
| Baseline, 16 workers | 160 | 24.2115 / 96.5999 / 151.6814 ms | 232.59 req/s |
| Candidate sequential | 160 | 4.4217 / 6.1566 / 12.2225 ms | 203.24 req/s |
| Candidate, 1 worker | 160 | 4.5567 / 5.2138 / 6.1177 ms | 203.73 req/s |
| Candidate, 4 workers | 160 | 17.2889 / 29.8728 / 34.5744 ms | 211.56 req/s |
| Candidate, 16 workers | 160 | 41.0013 / 130.2637 / 164.5215 ms | 207.55 req/s |

The 16-worker run completed all 160 requests for each model, but latency increased and aggregate throughput did not scale with worker count. This in-process threaded test-client result is not a production capacity estimate and does not establish behavior under real network traffic or a multi-process WSGI server.

The archived baseline metadata predates the current app factory’s required top-level `decision_threshold` field. For API comparison only, the script creates a temporary metadata copy with the baseline’s historical standard `predict()` threshold `0.50`; it verifies the original artifact hash and does not alter the archived metadata or model. The active candidate uses its production metadata unchanged.

## Rate-limit probe

A separate candidate-backed test app was configured for 30 requests per 60 seconds. Fifty sequential requests from one client address produced **30 HTTP 200** and **20 HTTP 429** responses. All 20 rejected responses carried `Retry-After: 60`. Combined accepted/rejected request latency was p50 / p95 / p99 **4.3340 / 5.4259 / 6.0123 ms**. Raw statuses and all 50 timings are in the JSON output.

## Reproducibility and limits

- The runner saves every timed sample used for percentiles and batch throughput, plus request statuses, per-run wall durations, artifact byte counts, hashes, and software/host metadata.
- Timings are one run on one host. Percentiles describe within-run samples, not confidence intervals across independent runs.
- Joblib loading is measured 20 times per artifact after imports and an initial untimed model load; OS file cache state is not reset or controlled.
- Concurrency figures use Flask’s in-process test client with Python threads. They do not represent production WSGI, network, cloud, or multi-host performance.
- No external dataset or classification evaluation was used in this phase.
- Exact baseline and candidate artifact hashes are stored with the raw measurements. No model, metadata, or threshold was changed.
