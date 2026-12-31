# Phase 6 — Benchmarking, False-Negative Analysis & Inference Performance Report

> Historical record: this report predates promotion. Its baseline and promotion recommendations below describe the state at experiment time; the approved candidate is now active at threshold 0.50. See `PHASE6_CANDIDATE_VALIDATION.md` and `models/model_metadata.json` for the frozen candidate results and current artifact identity. The holdout must not be reused.

> **Integrity Statement:** The production model (`models/spam_classifier.joblib`, SHA-256 `523195cd2811dd3b100e558be4e6a633bfce08219c0fe3de3c00bb65941bc001`) and `models/model_metadata.json` were **not** modified or replaced. The holdout test split was used **strictly** for baseline verification and read-only false-negative diagnostics — **never** for hyperparameter tuning, model selection, or threshold selection. All reproducible machine-readable outputs are saved in [phase6_results.json](file:///C:/Users/aryap/project-safeguard-ai/experiments/phase6_results.json) via [benchmark_experiments.py](file:///C:/Users/aryap/project-safeguard-ai/benchmark_experiments.py).


> **Retrospective methodological clarification (added 2026-12-31):** The
> original statement above was too absolute. Although individual holdout
> rows and holdout metrics were not used to tune the candidate model or
> select its threshold, aggregate patterns in the 37 holdout false negatives
> (including OOV frequency and digits/obfuscation) indirectly influenced
> the hypothesis to investigate character n-grams. Therefore, the holdout
> must not be described as untouched or fully independent of model-selection
> diagnostics. The later
> [candidate validation report](PHASE6_CANDIDATE_VALIDATION.md) documents
> this limitation. The holdout is consumed and must not be reused for
> retraining, evaluation, tuning, model selection, or threshold selection.
---

## 1. Baseline Verification (Pre-promotion Model)

- **Artifact:** `models/spam_classifier.joblib` (`506,833` bytes)
- **SHA-256:** `523195cd2811dd3b100e558be4e6a633bfce08219c0fe3de3c00bb65941bc001` (`matches_metadata = True`)
- **Split:** `4,125` train / `1,032` holdout (`random_state=42`, stratified, `0` exact / `0` normalized overlap)
- **Verified holdout metrics:**
  - Accuracy: **`96.41%`**
  - Spam precision: **`100.00%`**
  - Spam recall: **`71.09%`**
  - Spam F1: **`83.11%`**
  - False-negative rate (FNR): **`28.91%`**
  - Confusion matrix: **`[[904, 0], [37, 91]]`** (`TN=904, FP=0, FN=37, TP=91`)

---

## 2. False-Negative Diagnostic Analysis (37 Missed Spam, Read-Only)

Comparing the `37` missed spam messages (`FN`) against the `91` caught spam messages (`TP`) on the holdout set (no raw message text exported):

| Signal | False Negatives (`n=37`) | True Positives (`n=91`) | Diagnostic Insight |
|---|---:|---:|---|
| Mean char length / word count | `130.2` chars / `24.2` words | `142.3` chars / `23.9` words | Length is **not** the primary cause (only 3/37 ≤ 12 words) |
| Mean known vocab tokens | `11.54` (median `13`) | `14.71` (median `15`) | Fewer in-vocabulary signal words |
| **Mean OOV rate** | **`19.9%`** | **`10.2%`** | **Nearly 2× higher OOV rate** in missed spam |
| Stop-word removal share | `36.2%` | `30.6%` | Slightly more words stripped by English stop list |
| Mean / median `p(spam)` | `0.2389` / `0.2470` | `0.8369` / `0.8809` | Max FN `p(spam)` is `0.4926` |
| `0.30 <= p(spam) < 0.50` | **`15 / 37` (40.5%)** | `0` | Large cluster sits just below the `0.50` boundary |
| `0.15 <= p(spam) < 0.30` | `10 / 37` (27.0%) | `0` | Moderately suppressed spam probabilities |
| `p(spam) < 0.15` | `12 / 37` (32.4%) | `0` | Hard misses (low word-level overlap) |
| Contains any digit | `32 / 37` (86.5%) | `90 / 91` (98.9%) | Numeric cues are ubiquitous in SMS spam |
| Contains ALL-CAPS word | `24 / 37` (64.9%) | `72 / 91` (79.1%) | Lost by `lowercase=True` |
| Contains phone/shortcode | `20 / 37` (54.1%) | `81 / 91` (89.0%) | Less frequent exact-match codes |
| Contains currency/offer term | `19 / 37` (51.4%) | `59 / 91` (64.8%) | Offer terms still present in over half of FNs |
| Contains alphanumeric obfuscation | `17 / 37` (45.9%) | `61 / 91` (67.0%) | Subword/char n-grams can target these tokens |
| Contains URL/domain | `5 / 37` (13.5%) | `13 / 91` (14.3%) | Similar share in both groups |

Notable spam-relevant words present in scikit-learn's `ENGLISH_STOP_WORDS`: `back`, `call`, `find`, `get`, `have`, `inc`, `ltd`, `no`, `now`, `only`, `over`, `per`, `please`, `show`, `up`, `via`, `you`, `your`. *(CV testing below showed removing stop words was actually slightly **better** than keeping all of them.)*

---

## 3. 5-Fold Stratified CV Experiments (Training Split Only)

All 15 curated experiments ran on `X_train` (`4,125` rows) with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Sorted by mean CV `F1` (`spam`):

| Experiment | Acc (%) | Prec (%) | Rec (%) | F1 (%) | FNR (%) | CV Time |
|---|---:|---:|---:|---:|---:|---:|
| **`mnb_a0.2_charwb_3_5`** | **98.62 ± 0.21** | 97.36 ± 1.55 | 91.43 ± 2.44 | **94.27 ± 0.96** | **8.57** | 2.56s |
| `mnb_a0.2` | 98.35 ± 0.29 | 98.90 ± 0.71 | 87.74 ± 2.03 | 92.97 ± 1.33 | 12.26 | 0.43s |
| `mnb_a0.2_sublinear` | 98.35 ± 0.29 | 98.90 ± 0.71 | 87.74 ± 2.03 | 92.97 ± 1.33 | 12.26 | 0.42s |
| `linear_svc_balanced` | 98.18 ± 0.50 | 94.03 ± 2.82 | 91.24 ± 1.40 | 92.61 ± 2.01 | 8.76 | 0.77s |
| `mnb_a0.1` | 98.23 ± 0.36 | 96.62 ± 1.19 | 88.91 ± 2.53 | 92.58 ± 1.59 | 11.09 | 0.42s |
| `mnb_a0.2_ngram12` | 98.21 ± 0.46 | 99.76 ± 0.49 | 85.79 ± 3.36 | 92.22 ± 2.17 | 14.21 | 0.69s |
| `mnb_a0.2_max5k` | 98.06 ± 0.32 | 97.41 ± 1.52 | 86.76 ± 2.62 | 91.75 ± 1.46 | 13.24 | 0.43s |
| `mnb_a0.2_keep_stopwords` | 98.06 ± 0.47 | 99.75 ± 0.49 | 84.62 ± 3.51 | 91.53 ± 2.27 | 15.38 | 0.44s |
| `logreg_balanced_ngram12_sublinear` | 97.72 ± 0.53 | 90.97 ± 3.48 | 90.85 ± 1.49 | 90.88 ± 2.06 | 9.15 | 1.07s |
| `logreg_balanced` | 97.62 ± 0.67 | 90.40 ± 3.78 | 90.66 ± 1.61 | 90.51 ± 2.61 | 9.34 | 0.54s |
| `cnb_a0.5_sublinear` | 97.50 ± 0.44 | 87.77 ± 2.42 | **93.00 ± 1.55** | 90.29 ± 1.60 | **7.00** | 0.71s |
| `mnb_a0.5` | 97.58 ± 0.55 | 100.00 ± 0.00 | 80.53 ± 4.48 | 89.15 ± 2.80 | 19.47 | 0.43s |
| `cnb_a1.0` | 96.19 ± 0.56 | 80.04 ± 3.20 | 92.80 ± 1.31 | 85.90 ± 1.81 | 7.20 | 0.41s |
| `mnb_baseline_a1.0` *(current prod)* | 96.19 ± 0.51 | 100.00 ± 0.00 | 69.44 ± 4.23 | 81.89 ± 3.02 | 30.56 | 0.45s |
| `logreg_default` | 95.15 ± 0.85 | 97.55 ± 2.09 | 62.63 ± 6.49 | 76.11 ± 4.99 | 37.37 | 0.54s |

**Key scientific findings:**
1. **Default Laplace smoothing (`alpha=1.0`) was the largest single bottleneck:** lowering `alpha` from `1.0` → `0.2` alone lifted CV F1 by **`+11.08` pp** (`81.89%` → `92.97%`) and cut FNR by **`-18.30` pp** (`30.56%` → `12.26%`), while retaining **`98.90%` precision**.
2. **Character n-grams (`char_wb` 3–5, `max_features=20000`) + `alpha=0.2` achieved the best overall F1 (`94.27% ± 0.96%`):** directly addresses the ~2× higher OOV rate and alphanumeric/numeric SMS spam patterns (`+12.38` pp F1 and `-21.99` pp FNR vs. baseline).
3. **Hypothesis refuted:** keeping all English stop words (`mnb_a0.2_keep_stopwords`) **lowered** CV F1 (`92.97%` → `91.53%`) and recall (`87.74%` → `84.62%`). Sublinear TF had negligible effect (`92.97%` identical to `mnb_a0.2`).

---

## 4. Decision Threshold Analysis (5-Fold OOF on Training Split Only)

### Baseline: `mnb_baseline_a1.0` — OOF PR-AUC = **`0.9562`**
| Threshold | Prec | Rec | F1 | FNR | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|
| `0.15` | 0.8727 | 0.9066 | 0.8893 | 0.0934 | 68 | 48 |
| `0.20` | 0.9408 | 0.8658 | 0.9017 | 0.1342 | 28 | 69 |
| **`0.25`** *(best F1 & ≥95% prec)* | **0.9689** | **0.8482** | **0.9046** | **0.1518** | **14** | **78** |
| `0.35` | 1.0000 | 0.7938 | 0.8850 | 0.2062 | 0 | 106 |
| `0.50` *(current default)* | 1.0000 | 0.6946 | 0.8197 | 0.3054 | 0 | 157 |

### Best CV Probabilistic Candidate: `mnb_a0.2_charwb_3_5` — OOF PR-AUC = **`0.9742`**
| Threshold | Prec | Rec | F1 | FNR | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|
| `0.20` | 0.9326 | 0.9416 | 0.9371 | 0.0584 | 35 | 30 |
| `0.30` *(best rec @ ≥95% prec)* | 0.9525 | 0.9358 | 0.9441 | 0.0642 | 24 | 33 |
| **`0.35`** *(best F1)* | **0.9638** | **0.9319** | **0.9476** | **0.0681** | **18** | **35** |
| `0.50` | 0.9731 | 0.9144 | 0.9428 | 0.0856 | 13 | 44 |
| `0.60` | 0.9811 | 0.9105 | 0.9445 | 0.0895 | 9 | 46 |

---

## 5. External Generalisation

- **Status:** `unavailable_offline` (not fabricated).
- **Reason:** No independent SMS spam dataset exists locally in the repository, and the execution environment operates without network access to download and verify the license of an external corpus.

---

## 6. Inference Performance Benchmarks (Existing Saved Model, Local Only)

| Benchmark | Samples | p50 (Median) | p95 | p99 | Throughput / Notes |
|---|---:|---:|---:|---:|---|
| Model artifact size | — | — | — | — | `506,833` bytes (`495 KiB`) |
| `joblib.load()` time | 15 | `39.64 ms` | `43.21 ms` | `43.58 ms` | `min=38.33 ms, max=43.68 ms` |
| `tracemalloc` delta (1 load) | 1 | — | — | — | current `1.09 MiB`, peak `3.97 MiB` |
| `pipeline.predict([msg])` | 500 | `0.467 ms` | `0.745 ms` | `0.879 ms` | Pure model inference |
| `predict` + `predict_proba` | 500 | `0.981 ms` | `1.474 ms` | `1.660 ms` | Matches `app.py` inference calls |
| Batch `predict` (size 1 / 10 / 100 / 1000) | 50/50/50/20 | `0.418 / 0.573 / 1.781 / 12.938 ms` | `0.611 / 0.756 / 2.793 / 15.157 ms` | — | `2,394 / 17,463 / 56,145 / 77,293 msgs/sec` |
| Flask `test_client` `POST /predict` | 300 | `1.635 ms` | `2.169 ms` | `2.653 ms` | Adds ~`0.65 ms` routing/JSON/rate-limit overhead |
| Local HTTP loopback `POST /predict` | 100 | `9.052 ms` | `30.943 ms` | `32.181 ms` | Flask dev server + `Connection: close` TCP overhead |

*Caveat:* Single-machine local measurements on Flask's development server; not indicative of multi-user production traffic, TLS, or cloud network latency.

---

## 7. Historical Recommendations (superseded by approved promotion)

1. **Primary candidate for Phase 7 validation:** **`mnb_a0.2_charwb_3_5`** (`TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000)` + `MultinomialNB(alpha=0.2)`).
   - Improves 5-fold CV F1 from **`81.89% ± 3.02%` → `94.27% ± 0.96%`** (`+12.38` pp — more than **4× baseline std dev**, both practically and statistically substantial).
   - Cuts CV FNR from **`30.56%` → `8.57%`** while keeping **`97.36%`** precision (vs. `100%` baseline — a modest ~`2.6` pp precision trade-off, ~`13` false positives across `3,611` training ham messages at threshold `0.50`).
   - Recommended operating threshold to test once (only upon approval): **`0.50`** (conservative, `13` FP / `44` FN) or **`0.35`** (best F1 `94.76%`, `18` FP / `35` FN).
2. **Low-complexity runner-up:** **`mnb_a0.2`** (changes only `alpha` from `1.0` → `0.2`, keeps exact same word vectorizer and fast `0.43s` CV runtime, jumps to `92.97%` F1 and **`98.90%` precision**).
3. **Additional verification needed before replacing production:** Historical recommendation, superseded by the subsequent candidate validation: the holdout was consumed and must not be evaluated again. Candidate validation and inference benchmarking were subsequently recorded in the later Phase 6 and Phase 8 reports. Evaluation on a genuinely independent modern SMS dataset remains future work. The approved production artifact is documented in `models/model_metadata.json`.
