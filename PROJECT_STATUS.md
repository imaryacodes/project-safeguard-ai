# SafeGuard AI Completion Record

Date: 2026-12-31 UTC
Branch: `improvement/ml-reliability`

## Completed in this continuation

### Phase 6: candidate promotion and reproducibility

- Audited the candidate builder and nested validation record. Promoted `char_wb` 3-5 TF-IDF (`max_features=20000`) + MultinomialNB (`alpha=0.2`) at the explicitly approved standard threshold 0.50.
- The promotion routine validates the archived baseline and frozen validation record, fits only the fixed 4,125-row training split, and copies the already-recorded frozen holdout metrics without evaluating holdout data.
- Repeated the training-only promotion twice. Both runs produced the same artifact hash.
- Production model: 1,324,321 bytes, SHA-256 `bfdbda395f481ec19b37c33d2f6f8a12ae03e306af998daeb4870a03dea8fa8f`.
- Metadata: final SHA-256 `4e0cf4f67e4f6cb51d03dbaa79ac2fd21468e66217eff2ca6e704ff27e87fe46`.
- Archived baseline remains intact: model SHA-256 `523195cd2811dd3b100e558be4e6a633bfce08219c0fe3de3c00bb65941bc001`; metadata SHA-256 `aa62d99851393d244c6c2b96f090c5d2d6fe52827d5eaf0443c56b560939a152`.
- Historical one-time holdout result at 0.50 (not rerun): accuracy 98.64%, spam precision 95.97%, recall 92.97%, F1 94.44%, FNR 7.03%, confusion matrix `[[899, 5], [9, 119]]`.

### Phase 7: reliability, security and testing

- Startup now validates artifact SHA-256, byte size, classes, pipeline steps, selected vectorizer/classifier parameters, and threshold against metadata. Mismatches fail closed.
- Expanded API coverage with metadata mismatch, concurrent Unicode requests, and concurrent rate-limit enforcement. Latest full run: **28 tests passed**. No ResourceWarning or other warning appeared.
- Verified malformed JSON, empty and non-string text, Unicode, overlong message/body handling, wrong content type, missing/corrupt artifacts, metadata mismatch, repository-file exposure, error privacy, CORS, rate limiting and `Retry-After`.
- Audited frontend source: no `innerHTML` usage. Added associated field labels, accessible live status/error/result regions, visible keyboard focus, and result/error focus management. Phase 9A later verified these behaviors in real Chrome and captured responsive screenshots.
- `python -m pip check`: no broken installed requirements.

### Phase 8: repeatable local performance measurements

Run `python benchmark_runtime.py`; results are stored in `experiments/phase8_runtime_results.json`.

- Candidate versus baseline: artifact 1,324,321 B vs. 506,833 B; fit p50 1,289 ms vs. 162 ms; load p50 251.61 ms vs. 89.93 ms; `predict + predict_proba` p50 3.38 ms vs. 2.47 ms.
- Candidate batch throughput p50: 6,742 messages/s at batch 100 and 7,445 messages/s at batch 1,000; baseline was 35,663 and 50,543 respectively.
- Active Flask test-client sequential p50/p95/p99: 4.66/5.95/12.31 ms over 300 requests. With 16 workers and 160 requests: 53.23/135.67/167.79 ms; all returned HTTP 200. Rate-limit check returned 429 and `Retry-After: 60`.
- `tracemalloc` peak on model load was 9.28 MiB candidate vs. 3.79 MiB baseline. This is not total process RSS.
- Measurements are local, Windows, in-process/test-client results. They do not establish network or production capacity.

### Phase 9: generalisation and robustness

- No independent licensing-verified corpus was available; external generalisation remains unverified.
- `python robustness_review.py` recorded 16 hand-authored synthetic probes across URLs, obfuscation, spacing, Unicode, currency/digits, short/long text, and ordinary legitimate messages. Results are descriptive only, have no independent labels, and were not used to tune the model.

### Phase 9A-C: browser, shared rate limiting, and regression checks

- Added pinned Playwright `1.66.1` browser tooling and a Node built-in test suite. Headless Chrome `159.0.8154.113` passed 12 browser tests for rendering, ham/spam flows, client validation, network failure, accelerated timeout path, 429, malformed/unexpected responses, duplicate prevention, clearing result/history, localStorage failure/corruption, XSS rendering, keyboard focus, and responsive viewport bounds.
- Captured `artifacts/phase9-browser/{desktop,tablet,mobile}.png`. Responsive checks used 1365×900, 768×1024, and 390×844 viewports.
- Added opt-in SQLite shared sliding-window rate limiting using Python's standard library. With `RATE_LIMIT_DB_PATH` set to one local database path shared by same-host workers, two spawned worker processes made 20 requests against a limit of 15: 15 returned 200 and 5 returned 429 with valid `Retry-After` values. A newly created app after those worker processes exited continued to reject the same key. Expired requests leave the window, and unavailable storage fails closed with a generic 503.
- Without `RATE_LIMIT_DB_PATH`, the original in-memory limiter remains active and retains its process-local/restart-reset behavior. SQLite is not validated for network filesystems or multi-host deployment.
- Earlier Phase 9 Python run reported 39 passing tests, but two tests read the project CSV and consumed holdout text for structural checks. Both were replaced with synthetic fixtures. After correction, the focused normalized-overlap test passed. The complete Python suite passed all 39 tests with `ResourceWarning` treated as an error when rerun outside the restricted sandbox; its first sandboxed run had 38 passes and one SQLite multi-process error due to Windows denying pipe creation (`WinError 5`). Test inspection found no remaining project-dataset or holdout reads. The saved-pipeline smoke test predicts only two hard-coded synthetic messages. Playwright browser suite remains 12 passed. See `experiments/PHASE9_REPORT.md` for details.

### Phase 10: deployment readiness

- Added pinned Waitress `3.0.2` and WSGI target `wsgi:application`; Flask development serving remains loopback-only with debug disabled. No public host or deployment platform was selected.
- Added `requirements.lock` with exact transitive runtime versions and hashes. `pip-audit` found no known vulnerabilities in the app runtime graph; npm audit found zero vulnerabilities in pinned Playwright tooling. Fresh venv bootstrap findings in pip 24.0 and setuptools 65.5.0 were fixed in the temporary validation environment by upgrading to pip 26.3.1 and setuptools 84.2.1; the subsequent whole-environment audit was clean.
- Hash-locked Python installation and clean npm installation succeeded. The Waitress smoke test passed health, synthetic valid prediction, and safe 400/415/413 invalid-request checks. Full Python suite: **39 passed** with `ResourceWarning` treated as an error; isolated-copy Chrome browser suite: **12 passed**. SQLite multi-process behavior passed in the Python suite.
- Model and metadata hashes are unchanged; threshold remains `0.50`. No holdout messages were accessed and no model evaluation or retraining occurred. Public TLS/reverse proxy and trusted client-IP setup, multi-host rate limiting, authentication, health coverage for runtime SQLite failure, monitoring, and deployment-specific capacity remain future work. See [PHASE10_DEPLOYMENT_SECURITY_REPORT.md](PHASE10_DEPLOYMENT_SECURITY_REPORT.md) for evidence and limits.

### Phase 11: final documentation and demo preparation (documentation complete; final sign-off pending)

- Updated README to distinguish baseline history, promoted candidate, one-time holdout results, benchmark trade-offs, security and deployment limitations.
- Added `INTERVIEW_GUIDE.md` with measured resume bullets, architecture/model explanations, trade-offs and a demo workflow.
- Real-browser screenshots are recorded under `artifacts/phase9-browser/`.

### Phase 12: not started

- No Phase 12 work is recorded as complete. Final sign-off on the project state remains pending.

## Commands run

```text
python train_model.py --force
python evaluate_model.py
python -m unittest discover -s tests -t . -v
python benchmark_runtime.py
python robustness_review.py
python -m pip check
```

No commit or push was made. Existing unrelated uncommitted project work was preserved.
