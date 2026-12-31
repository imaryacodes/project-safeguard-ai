# Phase 9 — Browser, Shared Rate Limiting, and Regression Audit

Date: 2026-12-31
Branch: `improvement/ml-reliability`

The repository did not contain a standalone Phase 7 report. I reviewed the Phase 7 record in `PROJECT_STATUS.md`, along with the README, Phase 8 performance report, tests, `app.py`, and `index.html` before implementation. Existing reports, benchmark outputs, model files, and prior uncommitted changes were preserved.

## Phase 9A — Real-browser testing

### Setup

- Added pinned Playwright `1.66.1` as an npm dev dependency with `package-lock.json`.
- `npm ci --offline=false --no-audit --no-fund` completed successfully.
- The environment had Chrome `159.0.8154.113`; Playwright launched it headlessly with the `chrome` channel. No browser download was needed.
- Run with `npm ci` followed by `npm run test:browser`. The test runner starts a local Flask app on a free loopback port and stops it after the suite.

### Browser tests

The final browser run passed **12/12 tests** in Chrome 159. It exercised:

- Initial page and live backend-ready status.
- Ham and spam predictions against the actual Flask model API.
- Empty, whitespace-only, and oversized client inputs, confirming no request is sent for invalid input.
- Network failure, request abort timeout, HTTP 429/`Retry-After`, invalid JSON, and a success response with an invalid shape.
- Repeated submission while a request is in flight; exactly one prediction request was sent.
- Clearing the visible result through the existing example-selection action and clearing history through its two-step confirmation.
- Unavailable localStorage and malformed stored history; malformed original data was left untouched.
- User-controlled message and API-note XSS payloads displayed as text without creating executable DOM elements.
- Keyboard tab order and visible focus, plus horizontal-overflow checks at 1365×900, 768×1024, and 390×844.

The timeout test uses an init script to accelerate only the frontend’s 15-second timer to 40 ms. It verifies the AbortController and timeout error path, but does not wait 15 real seconds. No frontend implementation defect surfaced in these tests. Chrome reported a 3px computed outline in one run where the test first expected exactly 2px; the assertion was corrected to require a visible outline at least 2px wide.

Screenshots captured from the running app:

- [`desktop.png`](../artifacts/phase9-browser/desktop.png)
- [`tablet.png`](../artifacts/phase9-browser/tablet.png)
- [`mobile.png`](../artifacts/phase9-browser/mobile.png)

Browser coverage is Chrome-only and headless. Firefox, WebKit, headed use, and assistive-technology behavior were not tested. The screenshots show the scanner view at each viewport; the layout assertions check viewport/document width, not every scroll position or visual detail.

## Phase 9B — Multi-worker rate-limit behavior

### Existing behavior

Without shared storage, `SlidingWindowRateLimiter` keeps locked deques in one Python process. Threads in that process share counters. Separate WSGI worker processes each construct independent state, so they can each admit up to the configured limit. A restart clears the state. The project still has no production WSGI deployment configured.

### Shared implementation

Added `SQLiteSlidingWindowRateLimiter` using Python’s standard-library `sqlite3`; no Redis, external service, or new Python dependency was added. It is opt-in through `RATE_LIMIT_DB_PATH` (or the `create_app(rate_limit_db_path=...)` argument). When unset, the existing in-memory behavior remains unchanged.

All same-host workers must use the same absolute path on a local filesystem and the same max-request/window settings. SQLite `BEGIN IMMEDIATE` serializes check-and-insert operations so concurrent workers cannot race past the limit. Keys are SHA-256 hashed before storage; only a hash and timestamps are stored. Expired entries are cleaned for the current key on each request, swept globally periodically, and purged on initialization.

If the configured database cannot initialize, app startup fails. If it becomes unavailable after startup, `/predict` fails closed with JSON HTTP 503 and does not reveal the filesystem path. A database lock or I/O error follows the same path after SQLite’s five-second busy timeout. A healthy shared store retains active-window state across worker and app restarts.

### Multi-process test results

The regression test spawned two independent Python worker processes, both using one temporary SQLite path and the same client key. Across 20 requests at a configured limit of 15 per 60 seconds, **15 returned HTTP 200 and 5 returned HTTP 429**. Rejected requests carried valid `Retry-After` values from 1 through 60, matching the JSON value. After both worker processes exited, a newly created app using that database still returned 429 for the same client. Tests also cover concurrent in-process use, expiry, environment-path configuration, startup storage failure, and runtime storage failure.

### Limits

SQLite sharing is scoped to multiple processes on one host using a supported local filesystem. Network filesystems and multi-host deployments are unverified; multi-host deployments still need a dedicated shared service. Writes serialize through SQLite and add disk I/O to each limited request; no Phase 9 performance benchmark was run for that optional mode. Persisted expiry uses wall-clock time, so large system-clock changes can shorten or extend an active window. The database file must be protected from deletion or corruption: a later first startup at a missing configured path initializes a new empty store. The default in-memory mode still resets on restart and is not shared across workers.

## Phase 9C — Regression and security checks

Final commands and results:

```text
npm ci --offline=false --no-audit --no-fund                         PASS
npm run test:browser                                                PASS — 12 tests
python -W error::ResourceWarning -m unittest discover -s tests -t . -v  POST-CORRECTION: 39 passed (full rerun outside sandbox)
git diff --check                                                    PASS (existing LF/CRLF notices only)
```

The Python suite rechecked malformed/invalid/oversized API input, safe errors, XSS-relevant text handling at the source/test layer, private file exposure, CORS/security headers, model metadata integrity, rate limiting, and concurrency. Real-browser tests exercised frontend request/error flows, localStorage, keyboard focus, responsive bounds, and XSS payload handling.

The active production model SHA-256 remains `bfdbda395f481ec19b37c33d2f6f8a12ae03e306af998daeb4870a03dea8fa8f`; production metadata remains `4e0cf4f67e4f6cb51d03dbaa79ac2fd21468e66217eff2ca6e704ff27e87fe46`. The archived baseline model and metadata remain `523195cd2811dd3b100e558be4e6a633bfce08219c0fe3de3c00bb65941bc001` and `aa62d99851393d244c6c2b96f090c5d2d6fe52827d5eaf0443c56b560939a152`.

### Holdout test correction

The earlier Phase 9 Python run did not calculate holdout metrics, generate holdout prediction results, tune a model, or perform model evaluation. It did nevertheless access consumed holdout text in two structural/data-integrity tests: `test_no_normalized_overlap_across_train_test_split` loaded the project CSV, rebuilt the deterministic split, and compared train/test text for normalized overlap; `test_real_spam_csv_reconstructs_all_50_malformed_rows` loaded the entire project CSV, including rows later assigned to the holdout, to check CSV reconstruction. The prior suite's literal no-holdout-access condition was therefore not met.

Both dependencies have been replaced with small, explicitly synthetic fixtures. The normalized-overlap test now checks duplicate collapse on synthetic rows and checks that a manually specified synthetic train/test pair detects a case/whitespace-normalized overlap. The malformed-row test now builds a temporary synthetic CSV containing 50 malformed rows and one ordinary row. Neither test loads `spam.csv`, invokes `split_dataset`, or uses consumed holdout messages.

Inspection of all files under `tests/` found no other test reading the real project dataset or the consumed holdout. The saved-pipeline smoke test still loads the approved production artifact and predicts two hard-coded synthetic messages; it does not load holdout messages, compute holdout metrics, tune, or retrain. App tests exercise synthetic request texts. Post-correction verification: the focused synthetic overlap test passed (`Ran 1 test`, `OK`). The complete Python suite was first attempted in the restricted sandbox: 38 tests passed and the multi-process SQLite test errored because Windows denied multiprocessing pipe creation (`WinError 5`). The same complete suite was rerun outside the sandbox and passed all 39 tests with `ResourceWarning` treated as an error. Static inspection found no test reading the project dataset or consumed holdout. No commit or push was made.
