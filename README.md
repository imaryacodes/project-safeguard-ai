# SafeGuard AI — SMS Spam Classifier

An SMS/text spam classification web application built with **scikit-learn**, **Flask**, and a single-page **HTML/CSS/JavaScript** frontend. It classifies short messages as **`spam`** or **`ham`** (legitimate) using a verified TF-IDF + Multinomial Naive Bayes pipeline.

> **Scope note:** Although legacy copy framed this project as an email/phishing defense tool, the model is trained exclusively on the **SMS Spam Collection dataset** (`spam.csv`). Treat outputs as statistical estimates on SMS-style text, not verified security verdicts.

---

## 1. Problem Statement & Features

Short-message spam wastes time and exposes users to scams and unwanted solicitations. SafeGuard AI demonstrates a clean, reproducible ML pipeline paired with a hardened local REST API and XSS-safe web interface:

- **Reproducible dataset pipeline** (`ml_utils.py`): `latin-1` decoding, malformed comma-split CSV row reconstruction, label validation, normalization, conflicting-label checks, and deduplication before splitting.
- **Training-only candidate validation** (`benchmark_experiments.py`, `validate_candidate.py`): candidate performance was assessed using nested cross-validation on training data only. The Phase 6 record also discloses that aggregate patterns in holdout false negatives influenced the hypothesis to try character n-grams; the historical holdout is not fully independent of model-selection diagnostics. `train_model.py` fits the approved candidate on the fixed training split; `evaluate_model.py` does not rerun the consumed holdout.
- **Integrity-verified Flask API** (`app.py`): SHA-256 check on startup (no silent fallback to legacy `.pkl` files), strict JSON/type/length validation, restricted CORS, security headers, per-client rate limiting on `POST /predict` (in-memory by default, optional SQLite sharing across same-host workers), and consistent JSON error responses.
- **Hardened frontend** (`index.html`): Zero `innerHTML` usage (pure DOM APIs / `textContent`), configurable API base URL, live `/health` status indicator, ordered and resilient `localStorage` history, inline error handling (including HTTP `429`), and responsive navigation.
- **Automated test suites**: Python `unittest` covers dataset reconstruction, model integrity, API validation/security, and in-memory/SQLite rate limiting; Playwright exercises the real frontend in Chrome, including failure paths, XSS, keyboard focus, and responsive viewports.

---

## 2. Technology Stack

| Layer | Technology |
|---|---|
| Language | Python `3.11.9` |
| ML & Data | `scikit-learn==1.8.0`, `numpy==2.4.3`, `pandas==3.0.1`, `joblib==1.5.3` |
| Backend API / WSGI | `Flask==3.1.3`, `flask-cors==6.0.2`, `waitress==3.0.2` |
| Frontend | Vanilla HTML, CSS, JavaScript (no frontend build step) |
| Testing | Python `unittest`; Playwright browser tests (pinned npm dev dependency) |

---

## 3. Architecture & Request Flow

```text
Browser (index.html)
  ├─ On load / logout ──► GET /health ──► Model readiness JSON
  └─ On submit        ──► POST /predict {"text": "..."}
                             │
                             ▼
                    Flask API (app.py)
                    ├─ In-memory limiter by default; optional SQLite shared limiter (429 if exceeded)
                    ├─ Content-Type, JSON, type, empty & length checks
                    ├─ Verified joblib Pipeline (models/spam_classifier.joblib)
                    │    ├─ TfidfVectorizer (analyzer="char_wb", ngram_range=(3,5), max_features=20000)
                    │    └─ MultinomialNB (alpha=0.2; predict() threshold=0.50)
                    └─ JSON response (label, estimated probabilities, note)
```

- `static_folder=None` prevents Flask from exposing repository files; only `index.html` is served explicitly on `GET /`.
- `index.html` uses same-origin requests by default when served by `app.py`, `http://127.0.0.1:5000` if opened over `file://`, and supports overriding via `window.SAFEGUARD_API_BASE_URL`.

---

## 4. Dataset, Preprocessing & Leakage Prevention

**Source:** [SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) (`spam.csv`, SHA-256 `440e6ea9fa825578abfdd7b7932ef8393d72ef86c0c33f64676705ce40b1dfc2`).

### Malformed CSV Row Reconstruction
`spam.csv` contains 5,572 data rows encoded in `latin-1` (fails UTF-8 decoding) across 5 CSV columns (`v1`, `v2`, and 3 unnamed trailing columns). **50 rows** have corrupted quoting that pushes message tails into unnamed columns 3–5. Rather than dropping those tails with `usecols=[0, 1]`, `load_dataset()` trims trailing empty columns and joins `row[1 : last_nonempty + 1]` with `","`, preserving message content. All labels are validated against `{"ham", "spam"}`.

### Normalization & Duplicate Handling
- **Policy:** Collapse consecutive whitespace (spaces, tabs, newlines) to a single space, trim ends, and apply Unicode `casefold()`. Punctuation, digits, and URLs are preserved.
- **Conflicting labels:** Any normalized message mapped to multiple labels is dropped entirely (`0` conflicts found in `spam.csv`).
- **Deduplication:** Duplicates are removed **before** train/test splitting (keeping the first occurrence's original text and label).

| Stage | Total Rows | `ham` | `spam` | Notes |
|---|---:|---:|---:|---|
| Raw `spam.csv` (excl. header) | `5,572` | `4,825` | `747` | `50` malformed rows reconstructed; `0` dropped; `0` label errors |
| After normalized deduplication | `5,157` | `4,515` | `642` | `415` normalized duplicates removed (`403` exact); `0` label conflicts |
| Training split (`80%`, `random_state=42`) | `4,125` | `3,611` | `514` | Stratified |
| Holdout test split (`20%`, `random_state=42`) | `1,032` | `904` | `128` | Stratified; **`0` exact & `0` normalized overlap** with train |

*(Prior to deduplication, an identical 80/20 split leaked 129/1,115 test rows — including 30/149 spam rows — verbatim into training.)*

---

## 5. Historical Baseline Results and Candidate Promotion

The following CV and holdout values document the original baseline selection before Phase 6 experimentation. The active candidate and its one-time holdout result are documented below; `evaluate_model.py` now verifies the artifact without rescoring the holdout.

### 5-Fold Stratified CV (Training Split Only)

| Model | Accuracy | Precision (`spam`) | Recall (`spam`) | F1 (`spam`) | Selected |
|---|---:|---:|---:|---:|---|
| `multinomial_nb` (`alpha=1.0`) | `96.19% ± 0.51` | `100.00% ± 0.00` | `69.44% ± 4.23` | **`81.89% ± 3.02`** | **Yes** |
| `logistic_regression` (`max_iter=1000`, `random_state=42`) | `95.15% ± 0.85` | `97.55% ± 2.09` | `62.63% ± 6.49` | `76.11% ± 4.99` | No |

### Historical Baseline Holdout Metrics (pre-promotion)

Source: the archived baseline metadata (`models/archive/baseline_v1_mnb_word_a1.0/model_metadata.json`; baseline SHA-256 `523195cd2811dd3b100e558be4e6a633bfce08219c0fe3de3c00bb65941bc001`).

- **Accuracy:** `96.41%`
- **Precision (`spam`):** `100.00%`
- **Recall (`spam`):** `71.09%`
- **F1-score (`spam`):** `83.11%`
- **False-negative rate:** **`28.91%`** (`37` of `128` spam messages missed)

```text
Confusion Matrix (rows=actual, cols=predicted):
                 Pred HAM   Pred SPAM
  Actual HAM     904        0
  Actual SPAM    37         91

              precision    recall  f1-score   support
         ham       0.96      1.00      0.98       904
        spam       1.00      0.71      0.83       128
    accuracy                           0.96      1032
   macro avg       0.98      0.86      0.91      1032
weighted avg       0.97      0.96      0.96      1032
```

These are historical baseline results; the baseline is retained only as an archived recovery artifact.

### Promoted Candidate at the Approved 0.50 Threshold

The selected pipeline uses character-level TF-IDF with `char_wb` n-grams of lengths **3–5** (up to 20,000 features), followed by `MultinomialNB(alpha=0.2)`. Candidate performance was assessed using training-only nested cross-validation, where it achieved **94.27% ± 0.96% spam F1**. This cross-validation result is distinct from the historical holdout result below.

The historical candidate result at threshold `0.50` was **98.64% accuracy**, **95.97% spam precision**, **92.97% spam recall**, **94.44% spam F1**, and a **7.03% false-negative rate**. Confusion matrix: `[[899, 5], [9, 119]]` (`TN,FP,FN,TP`). Compared with the baseline, spam recall rose by 21.88 percentage points and precision fell by 4.03 points.

**Holdout methodology caveat:** Aggregate patterns in the holdout false negatives influenced the hypothesis to include character n-grams. According to the recorded Phase 6 report, no individual holdout rows or holdout metrics were used to tune the model or threshold. The consumed holdout must not be described as untouched or fully independent of model-selection diagnostics. Its recorded metrics are historical; no subsequent retraining, holdout evaluation, or tuning is permitted. The active pipeline uses its standard `predict()` behavior at the approved threshold `0.50`. Predicted probabilities are model estimates, not certainty.

The character model costs more to serve than the archived word model. In the single local Phase 8 run, its artifact was **2.61× larger** (1,324,321 B vs 506,833 B), Python-traced peak load memory was **9.28 MiB vs 3.79 MiB**, and one-message `predict + predict_proba` p50 was **3.18 ms vs 2.36 ms**. Batch throughput was also lower (about **8,249 vs 54,549 messages/s** for batches of 1,000). These local measurements describe a trade-off for improved measured classification behavior, not production capacity. Details and limits are in [the Phase 8 report](experiments/PHASE8_PERFORMANCE_REPORT.md).

---

## 6. API Documentation

### `GET /health`
Reports startup model/artifact integrity and readiness without exposing filesystem paths or internals. It does not check ongoing SQLite rate-limit database availability. Not rate-limited.

**Example `200 OK`:**
```json
{
  "integrity_verified": true,
  "model_loaded": true,
  "model_name": "mnb_a0.2_charwb_3_5",
  "status": "ok"
}
```

### `POST /predict`
Classifies a single message.

**Request (`Content-Type: application/json`):**
```json
{
  "text": "CONGRATULATIONS! You have WON a FREE £1000 prize! Call 0800-123-4567 to claim now!"
}
```

**Example `200 OK`:**
```json
{
  "confidence": 96.2,
  "ham_prob": 3.8,
  "label": "spam",
  "note": "Scores are estimated class probabilities from the model, not absolute certainty.",
  "spam_prob": 96.2
}
```

**Error Responses (all JSON):**

| Status | Cause | Example Body |
|---:|---|---|
| `400` | Malformed JSON, non-object payload, missing/non-string/empty `text`, or `len(text) > 10000` | `{"error": "Empty text."}` |
| `404` | Unknown route (including blocked repo paths such as `/app.py`, `/spam.csv`) | `{"error": "Resource not found."}` |
| `405` | Unsupported HTTP method | `{"error": "Method not allowed."}` |
| `413` | Request body exceeds `64 KiB` | `{"error": "Request payload is too large."}` |
| `415` | `Content-Type` is not `application/json` | `{"error": "Content-Type must be application/json."}` |
| `429` | Per-client rate limit exceeded (`Retry-After` header included) | `{"error": "Rate limit exceeded. Please wait before submitting another request.", "retry_after_seconds": 60}` |
| `500` | Unexpected internal error (no tracebacks or paths returned) | `{"error": "Prediction failed due to an internal error."}` |

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `ALLOWED_ORIGINS` | `http://localhost:5000,http://127.0.0.1:5000` | Comma-separated allowed CORS origins |
| `RATE_LIMIT_MAX_REQUESTS` | `30` | Max `POST /predict` requests per client per window (positive int) |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Sliding window duration in seconds (positive int) |
| `RATE_LIMIT_DB_PATH` | *(unset)* | Optional local SQLite file shared by multiple workers on one host; unset keeps in-memory behavior |
| `AUTO_OPEN_BROWSER` | *(unset)* | Set to `1` to auto-open `http://localhost:5000` on startup |
| `LOG_LEVEL` | `INFO` | Python logging level |

Invalid or non-positive rate-limit env values log a warning and fall back to defaults.

---

## 7. Installation, Execution & Testing

```bash
# 1. Clone and enter repository
git clone https://github.com/imaryacodes/project-safeguard-ai.git
cd project-safeguard-ai

# 2. Create a Python 3.11 virtual environment
python -m venv .venv

# 3. Activate it (use the command for your shell)
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux (POSIX shell):
source .venv/bin/activate

# 4. Update the virtualenv installer tools and install the hash-locked runtime set
python -m pip install --upgrade pip==26.3.1 setuptools==84.2.1
python -m pip install --require-hashes -r requirements.lock

# 5. (Optional) Verify artifact metadata without retraining or evaluating holdout data
python evaluate_model.py

# 6. Run the local development server (binds to http://127.0.0.1:5000)
python app.py

# Or run the WSGI server locally (loopback only)
waitress-serve --listen=127.0.0.1:8080 wsgi:application

# 7. Run Python regression tests, treating ResourceWarnings as errors
python -W error::ResourceWarning -m unittest discover -s tests -t . -v

# 8. Install browser-test tooling and run real Chrome UI tests (Node.js 20+ required)
npm ci
npm run test:browser
```

The browser suite uses the pinned Playwright npm dependency and the installed Chrome browser; the verified run used headless Chrome 159.0.8154.113.

To retrain from scratch (existing artifacts in `models/` are protected unless `--force` is passed):
```bash
python train_model.py --force
```

---

## 8. Local Performance Benchmarks

The detailed Phase 8 benchmark is reproducible with `python benchmark_runtime_detailed.py`. Its raw per-sample timings, statuses, artifact hashes, environment, methodology, and summaries are in [`experiments/phase8_runtime_detailed.json`](experiments/phase8_runtime_detailed.json); interpretation and limitations are in [`experiments/PHASE8_PERFORMANCE_REPORT.md`](experiments/PHASE8_PERFORMANCE_REPORT.md). It uses fixed synthetic messages and does not read data or retrain models.

| Measurement | Baseline | Candidate |
|---|---:|---:|
| Artifact size | 506,833 B | 1,324,321 B (2.61×) |
| Load p50 (20 runs) | 88.01 ms | 232.24 ms |
| Single `predict` p50 (500 runs) | 1.05 ms | 1.42 ms |
| `predict + predict_proba` p50 (500 runs) | 2.36 ms | 3.18 ms |
| Batch 100 throughput (p50) | 31,124 msg/s | 7,337 msg/s |
| Batch 1,000 throughput (p50) | 54,549 msg/s | 8,249 msg/s |
| Python traced peak on load | 3.79 MiB | 9.28 MiB |

The Flask `test_client` candidate results were sequential p50/p95/p99 **4.42/6.16/12.22 ms** over 160 requests and **41.00/130.26/164.52 ms** at 16 workers over 160 requests; all returned 200. These local in-process measurements are not production capacity claims. A separate 50-request rate-limit probe returned 30 successes and 20 HTTP 429 responses with `Retry-After: 60`. The earlier [`benchmark_runtime.py`](benchmark_runtime.py) output remains preserved, including its training-fit measurement using only the training split.

---

## 9. Security Measures Implemented

- **Model integrity verification:** `app.py` verifies `models/spam_classifier.joblib` SHA-256 against `models/model_metadata.json` at startup, validates it is an `sklearn.pipeline.Pipeline`, and fails closed (never falls back to legacy `.pkl` files).
- **No repository static exposure:** `Flask(__name__, static_folder=None)` blocks access to source code, dataset, artifacts, and metadata over HTTP.
- **XSS prevention:** All dynamic content in `index.html` is rendered via `textContent`, `createElement()`, and `createElementNS()` (zero `innerHTML` writes).
- **Restricted CORS:** Explicitly limited to configured origins (`ALLOWED_ORIGINS`), routes (`/predict`, `/health`), methods (`GET`/`POST`/`OPTIONS`), and `Content-Type` header (`Retry-After` exposed).
- **Security headers:** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Cache-Control: no-store` on API routes.
- **Input & size bounds:** `64 KiB` HTTP payload limit, `10,000`-char text limit, strict JSON/type validation, and generic `500` errors without tracebacks returned to callers. Request text is not deliberately logged. Prediction exceptions are logged with a traceback, so server log access and retention need appropriate controls because exception details can contain sensitive context.
- **Rate limiting:** Thread-safe per-process sliding-window limiter by default; configure `RATE_LIMIT_DB_PATH` to share a transactional SQLite sliding window across same-host workers. Storage failures reject predictions with `503` rather than bypassing limits.

---

## 10. Known Limitations & Unverified Areas

- **Rate limiting:** Without `RATE_LIMIT_DB_PATH`, state remains per-process and resets on restart. SQLite sharing is opt-in, same-host only, and should use a local filesystem (not an unverified network filesystem); protect the DB from deletion/corruption and use an external shared service for multi-host coordination. The limiter keys on `request.remote_addr`, so proxy deployments need trusted client-IP configuration.
- **No real authentication:** The frontend login screen is a **cosmetic demo profile selector** with no server-side auth, sessions, or access control. History is stored in plaintext browser `localStorage`.
- **Probabilities ≠ certainty:** Model scores are uncalibrated class probability estimates; the one-time holdout result at threshold `0.50` was `92.97%` spam recall and `7.03%` false-negative rate.
- **Domain gap:** Trained on 2005–2011 UK SMS messages, not modern email HTML bodies, headers, attachments, or phishing URLs. Some `latin-1` mojibake and backslash-escaped quotes remain in the reconstructed text.
- **Deployment boundary:** `python app.py` runs Flask's development server on `127.0.0.1:5000` (`debug=False`). A pinned Waitress WSGI entry point is available as `wsgi:application`; production TLS termination, reverse proxy configuration, trusted client-IP handling, monitoring, and deployment-specific capacity remain unverified.
- **Browser scope:** The Playwright suite has been run in headless Chrome 159 at desktop, tablet, and mobile viewport sizes. Other browser engines, headed interactions, and assistive-technology behavior remain unverified.
- **External generalisation unverified:** No independent, licensing-verified SMS corpus was available; quality metrics are from internal CV and the single consumed holdout.
- **Performance is local only:** Benchmark figures below use one Windows host and Flask's test client. They do not represent network, TLS, cloud, or production WSGI behavior.
- **Legacy repository files retained:** `model.pkl`, `vectorizer.pkl`, `safeguard_model.pkl`, `archive.zip` (duplicate of `spam.csv`), and `SafeGuard AI PPT.pdf` are unreferenced by the active code but retained pending explicit cleanup approval.

## 11. Synthetic Robustness Probes

`python robustness_review.py` reproduces hand-authored probes for URL spelling, digit and spacing obfuscation, Unicode, currency, short and long messages, and common legitimate text. The candidate flagged the digit-obfuscated example as spam where the baseline labeled it ham. These examples have no independently verified labels and are descriptive only; they do not establish robustness or external generalisation. Full outputs are in `experiments/phase9_robustness_results.json`.

## 12. Deployment Readiness

The app factory is `app.create_app`; the WSGI target is `wsgi:application`. Waitress is pinned for the cross-platform WSGI server and can bind to loopback behind a same-host TLS reverse proxy. `requirements.txt` lists direct runtime dependencies; `requirements.lock` pins the resolved transitive runtime set with hashes. Python virtualenv bootstrap tools are updated to audited versions before installing the lock. The optional SQLite limiter is for a local filesystem on one host; multi-host coordination needs a dedicated shared service. Public TLS, proxy/client-IP configuration, monitoring, deployment capacity, and a real authentication policy still need deployment-specific design. No public deployment has been performed.

Phase 10 ran `pip-audit` against the resolved runtime requirements and installed locked environment, with no known vulnerabilities in application dependencies. A first audit of a fresh venv also found vulnerable bundled `pip` and `setuptools`; those tools were upgraded to `pip==26.3.1` and `setuptools==84.2.1`, then the environment audit passed. `npm audit` reported zero vulnerabilities in Playwright and its transitive dependency. Details are in [`PHASE10_DEPLOYMENT_SECURITY_REPORT.md`](PHASE10_DEPLOYMENT_SECURITY_REPORT.md). Joblib artifacts use pickle-based deserialization; only load the trusted, repository-controlled artifact.

## 13. Demonstration and Interview Notes

The following classification captures use synthetic messages submitted to the real local application. The responsive images show scanner layouts at their named viewport sizes; they are layout captures, not classification-result screenshots.

| Real app classification | Scanner layout |
|---|---|
| [Synthetic spam classification](artifacts/phase11-demo/spam-classification.png) | [Desktop scanner layout](artifacts/phase9-browser/desktop.png) |
| [Synthetic ham classification](artifacts/phase11-demo/ham-classification.png) | [Tablet scanner layout](artifacts/phase9-browser/tablet.png) |
|  | [Mobile scanner layout](artifacts/phase9-browser/mobile.png) |

See [INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md) for truthful resume bullets, technical explanations, trade-offs, and a short demonstration flow. Phase 9 screenshots and browser checks are recorded in `artifacts/phase9-browser/`; Phase 10 reran the browser suite in a disposable copy to preserve those existing artifacts.
