# Phase 6 Follow-Up — Candidate Validation & Promotion Assessment

> **Historical status (before promotion):** The original baseline was retained while candidate validation was reviewed. The approved candidate was later promoted at threshold `0.50`; current artifact identity and SHA-256 are recorded in `models/model_metadata.json`. This report's tables remain the one-time validation record and are not being recomputed.
>
> **The holdout test split (`1,032` rows) has been consumed and MUST NOT be reused for retraining, evaluation, further tuning, model selection, or threshold selection. It is not untouched or fully independent of model-selection diagnostics.**

Reproducible script: [validate_candidate.py](file:///C:/Users/aryap/project-safeguard-ai/validate_candidate.py) (`random_state=42`). Machine-readable results: [phase6_candidate_validation.json](file:///C:/Users/aryap/project-safeguard-ai/experiments/phase6_candidate_validation.json).

---

## 1. Methodology Audit Findings (Pre-Validation)

Inspected `benchmark_experiments.py`, `experiments/phase6_results.json`, `experiments/PHASE6_REPORT.md`, `ml_utils.py`, `train_model.py`, `evaluate_model.py`, and `models/model_metadata.json`:

- **Fold isolation:** Confirmed. Every candidate in `benchmark_experiments.py` is an `sklearn.pipeline.Pipeline([("tfidf", ...), ("clf", ...)])`. Both `cross_validate` and `cross_val_predict` fit the vectorizer and classifier strictly inside each CV training fold — zero vocabulary/IDF leakage from validation folds.
- **Holdout exclusion:** Confirmed during CV and threshold runs (`X_test, y_test` were passed only to `verify_baseline` and read-only `analyze_false_negatives`).
- **Metric consistency:** Verified consistent `pos_label="spam"`, `labels=["ham", "spam"]`, and zero exact/normalized train-test overlap.
- **Candidate reproducibility:** Confirmed deterministic (`TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000)` + `MultinomialNB(alpha=0.2)`, `random_state=42`).
- **Methodological caveats identified and addressed:**
  1. Pooled OOF threshold selection in Phase 6 could exhibit slight threshold-selection optimism → addressed here with **5×4 nested stratified CV** on `X_train` only.
  2. `benchmark_experiments.py` used a hardcoded `spam_col = 1` assumption → `validate_candidate.py` resolves `list(pipeline.classes_).index("spam")` explicitly.
  3. **Disclosure:** Because Phase 6 inspected summary patterns of the 37 holdout FNs (showing ~2× higher OOV rate and frequent digits/obfuscation), the hypothesis to include `char_wb` n-grams had **indirect diagnostic influence** from those aggregate observations, though no individual holdout rows or metrics were used for tuning or threshold selection.

Candidate performance was assessed using 5×4 nested stratified cross-validation on the training split only. The aggregate holdout false-negative patterns influenced the hypothesis to include character n-grams, so the consumed holdout must not be described as untouched or fully independent of model-selection diagnostics. According to this recorded Phase 6 report, no individual holdout rows or holdout metrics were used to tune the model or threshold. No subsequent retraining, holdout evaluation, or tuning is permitted. The currently approved production threshold is `0.50`; historical validation results at other thresholds in this report are retained as records and must not drive further changes.

---

## 2. Nested 5×4 Stratified CV Threshold Validation (`X_train` Only)

- **Protocol:** 5 outer folds × 4 inner folds on `X_train` (`4,125` rows).
- **Inner selection rule:** Maximize recall subject to inner OOF `precision >= 0.95` over grid `[0.20 .. 0.70]`.
- **Inner-selected thresholds per outer fold:** `[0.30, 0.25, 0.25, 0.25, 0.30]`.
- **Frozen operating threshold (median, locked before touching `X_test`):** **`0.25`**.

| Setting (Outer CV, `n=5`) | Accuracy | Precision | Recall | F1 | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|
| **Nested CV (inner-tuned)** | `98.59% ± 0.27` | `95.00% ± 2.83` | `93.77% ± 1.70` | `94.34% ± 1.02` | `0.72% ± 0.43` | `6.23% ± 1.70` |
| **Outer CV @ default `0.50`** | `98.62% ± 0.21` | `97.36% ± 1.55` | `91.43% ± 2.44` | `94.27% ± 0.96` | `0.36% ± 0.23` | `8.57% ± 2.44` |

Fixed-threshold stability across outer folds (`X_train` only, diagnostic):

| Threshold | Prec (%) | Rec (%) | F1 (%) | FPR (%) | FNR (%) |
|---:|---:|---:|---:|---:|---:|
| `0.20` | 93.38 ± 2.86 | 94.16 ± 1.37 | 93.72 ± 0.93 | 0.97 | 5.84 |
| `0.25` | 94.62 ± 2.58 | 93.97 ± 1.67 | 94.25 ± 0.87 | 0.78 | 6.03 |
| `0.30` | 95.33 ± 2.51 | 93.58 ± 1.58 | 94.41 ± 1.09 | 0.66 | 6.42 |
| `0.35` | 96.42 ± 1.77 | 93.19 ± 1.38 | **94.76 ± 0.73** | 0.50 | 6.81 |
| `0.50` | 97.36 ± 1.55 | 91.43 ± 2.44 | 94.27 ± 0.96 | 0.36 | 8.57 |
| `0.60` | 98.15 ± 1.12 | 91.05 ± 2.36 | 94.43 ± 0.94 | 0.25 | 8.95 |

---

## 3. Head-to-Head Benchmark (Same Process & Sample)

| Metric | Baseline (`word 1-gram, α=1.0`) | Candidate (`char_wb 3-5, α=0.2`) | Difference |
|---|---:|---:|---:|
| Artifact size | `495.0 KiB` (`506,833 B`) | `1,293.3 KiB` (`1,324,337 B`) | **`2.61×`** (`+798 KiB`) |
| Training time (`p50 / p95 / p99`, 10×) | `124.2 / 149.3 / 154.3 ms` | `1,064.4 / 1,119.7 / 1,121.8 ms` | `8.57×` (`~1.06 s`) |
| `joblib.load()` (`p50 / p95 / p99`, 15×) | `81.3 / 93.5 / 94.0 ms` | `221.5 / 244.4 / 265.2 ms` | `2.73×` (startup only) |
| `tracemalloc` current / peak (1 load) | `1.04 / 3.79 MiB` | `2.64 / 9.28 MiB` | `+5.49 MiB` peak |
| Single `predict` (`p50 / p95 / p99`, 500×) | `1.084 / 1.788 / 2.295 ms` | `1.286 / 1.840 / 2.380 ms` | **`+0.20 ms` p50** |
| `predict + predict_proba` (`p50 / p95 / p99`, 500×) | `2.383 / 3.515 / 4.139 ms` | `2.639 / 3.708 / 4.574 ms` | **`+0.26 ms` p50** |
| Batch `10` throughput (`p50`) | `7,990 msg/s` (`1.25 ms`) | `3,439 msg/s` (`2.91 ms`) | `0.43×` |
| Batch `100` throughput (`p50`) | `24,908 msg/s` (`4.01 ms`) | `5,373 msg/s` (`18.61 ms`) | `0.22×` |
| Batch `1000` throughput (`p50`) | `38,730 msg/s` (`25.82 ms`) | `5,475 msg/s` (`182.64 ms`) | `0.14×` |

---

## 4. Final One-Time Holdout Evaluation (Config & Threshold Frozen)

| Model | Acc | Prec (`spam`) | Rec (`spam`) | F1 (`spam`) | FPR | FNR | CM `[[TN,FP],[FN,TP]]` |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline (`prod @ 0.50`) | `96.41%` | `100.00%` | `71.09%` | `83.11%` | `0.00%` | `28.91%` | `[[904, 0], [37, 91]]` |
| **Candidate (`@ frozen 0.25`)** | **`98.64%`** | `93.85%` | **`95.31%`** | **`94.57%`** | `0.88%` | **`4.69%`** | `[[896, 8], [6, 122]]` |
| *Δ vs. baseline (pp)* | **`+2.23`** | `-6.15` | **`+24.22`** | **`+11.47`** | `+0.88` | **`-24.22`** | — |
| Candidate *(ref `@ 0.50`, not tuned)* | `98.64%` | `95.97%` | `92.97%` | `94.44%` | `0.55%` | `7.03%` | `[[899, 5], [9, 119]]` |
| *Δ ref `@ 0.50` vs. baseline (pp)* | `+2.23` | `-4.03` | `+21.88` | `+11.34` | `+0.55` | `-21.88` | — |

---

## 5. Error Transition & False-Negative Comparison (Frozen `0.25`, No Raw Text)

| Transition Group | Count | Mean Chars / Words | Baseline OOV | Digits | ALL-CAPS | Phone/Code | Currency/Offer | Alphanum Obfuscation | URL/Domain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Recovered FN** (`base FN → cand TP`) | **`31`** | `129.8 / 24.0` | `20.3%` | `29/31` | `22/31` | `19/31` | `16/31` | `16/31` | `3/31` |
| Remaining FN (both FN) | **`6`** | `132.7 / 25.5` | `18.0%` | `3/6` | `2/6` | `1/6` | `3/6` | `1/6` | `2/6` |
| **New FN** (`base TP → cand FN`) | **`0`** | — | — | — | — | — | — | — | — |
| **New FP** (`base TN → cand FP`) | **`8`** | `39.5 / 6.2` | `20.0%` | `2/8` | `1/8` | `0/8` | `1/8` | `0/8` | `0/8` |
| Both TP | `91` | `142.3 / 23.9` | `10.2%` | `90/91` | `72/91` | `81/91` | `59/91` | `61/91` | `13/91` |
| Both TN | `896` | `73.3 / 14.7` | `13.0%` | `121/896` | `77/896` | `0/896` | `103/896` | `39/896` | `3/896` |

- **83.8% of baseline misses (`31 / 37`) recovered with `0` regressions.**
- Strongest gains came precisely on digit-heavy (`29/31`), ALL-CAPS (`22/31`), phone/shortcode (`19/31`), obfuscated (`16/31`), and high-OOV (`20.3%`) messages.
- **False-positive trade-off:** All `8` new FPs are **short everyday messages** (mean `39.5` chars / `6.2` words vs. `73.3` / `14.7` for true negatives) with zero URLs, zero phone numbers, and zero obfuscation.

---

## 6. Historical Promotion Recommendation (superseded)

**At report creation, recommendation: `A. Candidate is suitable for production promotion`.** The subsequent explicit approval selected threshold `0.50`; the candidate is now promoted. The active metadata and artifact hash are authoritative for current production identity.

Reasoning:
- **Massive, consistent error reduction:** Holdout FNR dropped from **`28.91%` → `4.69%`** (at frozen nested-CV `0.25`) or **`7.03%`** (at default `0.50`), lifting F1 by **`+11.47 pp`** (`+11.34 pp` at `0.50`) with **zero** new false negatives.
- **Negligible API impact:** Single-message `predict + predict_proba` adds only **`+0.26 ms`** median (`2.38 → 2.64 ms`), artifact size stays small (`1.26 MiB`), peak load memory is `9.28 MiB`, and full retrain is `~1.06 s`. Bulk batch throughput drops (`38.7k → 5.5k msg/s`) — irrelevant for single-message REST calls, worth noting only for massive batch pipelines.
- **Threshold note:** At the frozen nested-CV threshold **`0.25`**, holdout precision (`93.85%`) landed slightly below the `95%` target (nested-CV mean was `95.00% ± 2.83%`, so this sits well inside 1 std dev). Because the holdout set must **not** be used for further tuning, if promoted choose between **`0.50`** (default `predict()`, zero custom threshold logic in `app.py`, nested-CV `97.36%` prec / `91.43%` rec) or **`0.25`** (nested-CV tuned, prioritizing recall) based strictly on product false-positive tolerance.
- **Remaining caveat:** External generalization on a modern independent SMS corpus remains unverified offline.
