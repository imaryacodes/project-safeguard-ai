"""Phase 6 reproducible benchmarking, false-negative diagnostics, CV & latency analysis.

Strictly read-only with respect to production artifacts:
- Never modifies models/spam_classifier.joblib or models/model_metadata.json.
- Never uses the holdout test set for hyperparameter, model, or threshold selection.
- Writes experimental outputs solely to experiments/.
"""

from __future__ import annotations

import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ml_utils import (
    DEFAULT_CV_FOLDS,
    DEFAULT_DATASET_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    LABELS,
    POSITIVE_LABEL,
    compute_metrics,
    compute_sha256,
    deduplicate_dataset,
    load_dataset,
    split_dataset,
    verify_no_split_leakage,
)

REPO_ROOT = Path(__file__).resolve().parent
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
RESULTS_JSON_PATH = EXPERIMENTS_DIR / "phase6_results.json"

URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b[a-z0-9-]+\.(com|co\.uk|net|org|info|biz|tv)\b)", re.I)
PHONE_RE = re.compile(r"\b(?:\+?\d[\d\s\-()]{6,}\d|\d{5,6})\b")
CURRENCY_RE = re.compile(r"([£$€]|gbp|usd|rs\.?|prize|cash|won|free|claim|urgent)", re.I)
OBFUSCATED_RE = re.compile(r"\b(?:[a-z]+\d+[a-z\d]*|\d+[a-z]+[a-z\d]*)\b", re.I)
UPPER_WORD_RE = re.compile(r"\b[A-Z]{2,}\b")


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = int(np.floor(k))
    hi = int(np.ceil(k))
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo))


def summarize_timings_ms(samples_ms: list[float]) -> dict[str, float]:
    return {
        "n_samples": len(samples_ms),
        "min_ms": round(min(samples_ms), 4),
        "p50_median_ms": round(statistics.median(samples_ms), 4),
        "mean_ms": round(statistics.mean(samples_ms), 4),
        "p95_ms": round(percentile(samples_ms, 95), 4),
        "p99_ms": round(percentile(samples_ms, 99), 4),
        "max_ms": round(max(samples_ms), 4),
    }


def verify_baseline(
    pipeline: Pipeline,
    metadata: dict[str, Any],
    X_test: Any,
    y_test: Any,
) -> dict[str, Any]:
    actual_sha = compute_sha256(DEFAULT_MODEL_PATH)
    expected_sha = metadata["selected_model"]["artifact_sha256"]
    if actual_sha != expected_sha:
        raise ValueError(f"Production model SHA-256 mismatch: {actual_sha} != {expected_sha}")

    y_pred = pipeline.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    meta_metrics = metadata["holdout_metrics"]

    matches_metadata = (
        abs(metrics["accuracy"] - meta_metrics["accuracy"]) < 1e-12
        and abs(metrics["precision"] - meta_metrics["precision"]) < 1e-12
        and abs(metrics["recall"] - meta_metrics["recall"]) < 1e-12
        and abs(metrics["f1"] - meta_metrics["f1"]) < 1e-12
        and abs(metrics["false_negative_rate"] - meta_metrics["false_negative_rate"]) < 1e-12
        and metrics["confusion_matrix"]["matrix"] == meta_metrics["confusion_matrix"]["matrix"]
    )
    return {
        "model_sha256": actual_sha,
        "matches_metadata": matches_metadata,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "false_negative_rate": metrics["false_negative_rate"],
        "confusion_matrix": metrics["confusion_matrix"],
        "y_pred": y_pred,
    }


def analyze_false_negatives(
    pipeline: Pipeline,
    X_test: Any,
    y_test: Any,
    y_pred: Any,
) -> dict[str, Any]:
    """Diagnostic-only pattern analysis of holdout false negatives (no raw text dumped)."""
    tfidf: TfidfVectorizer = pipeline.named_steps["tfidf"]
    analyzer = tfidf.build_analyzer()
    vocab = tfidf.vocabulary_
    classes = [str(c) for c in pipeline.classes_]
    spam_idx = classes.index("spam")

    probas = pipeline.predict_proba(X_test)[:, spam_idx]

    fn_mask = (np.asarray(y_test) == "spam") & (np.asarray(y_pred) == "ham")
    tp_mask = (np.asarray(y_test) == "spam") & (np.asarray(y_pred) == "spam")

    fn_texts = list(X_test[fn_mask])
    tp_texts = list(X_test[tp_mask])
    fn_probs = probas[fn_mask]
    tp_probs = probas[tp_mask]

    def summarize_group(texts: list[str], group_probs: np.ndarray) -> dict[str, Any]:
        char_lens = [len(t) for t in texts]
        word_lens = [len(t.split()) for t in texts]
        oov_rates = []
        known_counts = []
        stopword_removed = 0
        total_raw_alpha = 0
        has_url = 0
        has_phone_or_code = 0
        has_currency_or_offer = 0
        has_obfuscated = 0
        has_allcaps_word = 0
        has_digit = 0
        all_oov = 0
        low_known_le3 = 0
        very_short_le12w = 0
        near_boundary_030_050 = 0
        moderate_prob_015_030 = 0
        very_low_prob_lt015 = 0

        for t, p in zip(texts, group_probs):
            raw_tokens = re.findall(r"(?u)\b\w\w+\b", t.lower())
            total_raw_alpha += len(raw_tokens)
            stopword_removed += sum(1 for tok in raw_tokens if tok in ENGLISH_STOP_WORDS)

            # Analyzer returns tokens after stop-word removal; compare against train vocab.
            analyzed = analyzer(t)
            if not analyzed:
                oov_rate = 1.0
                known = 0
            else:
                known = sum(1 for tok in analyzed if tok in vocab)
                oov_rate = 1.0 - (known / len(analyzed))
            oov_rates.append(oov_rate)
            known_counts.append(known)
            if known == 0:
                all_oov += 1
            if known <= 3:
                low_known_le3 += 1
            if len(t.split()) <= 12:
                very_short_le12w += 1

            if URL_RE.search(t):
                has_url += 1
            if PHONE_RE.search(t):
                has_phone_or_code += 1
            if CURRENCY_RE.search(t):
                has_currency_or_offer += 1
            if OBFUSCATED_RE.search(t):
                has_obfuscated += 1
            if UPPER_WORD_RE.search(t):
                has_allcaps_word += 1
            if any(ch.isdigit() for ch in t):
                has_digit += 1

            if 0.30 <= p < 0.50:
                near_boundary_030_050 += 1
            elif 0.15 <= p < 0.30:
                moderate_prob_015_030 += 1
            elif p < 0.15:
                very_low_prob_lt015 += 1

        n = len(texts)
        return {
            "count": n,
            "char_length": {
                "mean": round(statistics.mean(char_lens), 1),
                "median": round(statistics.median(char_lens), 1),
                "min": min(char_lens),
                "max": max(char_lens),
            },
            "word_count": {
                "mean": round(statistics.mean(word_lens), 1),
                "median": round(statistics.median(word_lens), 1),
                "min": min(word_lens),
                "max": max(word_lens),
            },
            "known_vocab_tokens": {
                "mean": round(statistics.mean(known_counts), 2),
                "median": round(statistics.median(known_counts), 1),
            },
            "oov_rate_mean": round(statistics.mean(oov_rates), 3),
            "stopword_removal_share": round(stopword_removed / total_raw_alpha, 3) if total_raw_alpha else 0.0,
            "spam_prob": {
                "mean": round(float(np.mean(group_probs)), 4),
                "median": round(float(np.median(group_probs)), 4),
                "min": round(float(np.min(group_probs)), 4),
                "max": round(float(np.max(group_probs)), 4),
            },
            "pattern_counts": {
                "all_tokens_oov": all_oov,
                "few_known_tokens_le_3": low_known_le3,
                "short_message_le_12_words": very_short_le12w,
                "contains_url_or_domain": has_url,
                "contains_phone_or_shortcode": has_phone_or_code,
                "contains_currency_or_offer_term": has_currency_or_offer,
                "contains_alphanumeric_obfuscation": has_obfuscated,
                "contains_allcaps_word": has_allcaps_word,
                "contains_any_digit": has_digit,
                "prob_0.30_to_0.50_near_boundary": near_boundary_030_050,
                "prob_0.15_to_0.30_moderate": moderate_prob_015_030,
                "prob_lt_0.15_low": very_low_prob_lt015,
            },
        }

    # Diagnostic summary of which SMS spam stop-words exist in sklearn's stop list.
    notable_stopwords = sorted(
        w for w in ("call", "get", "now", "free", "claim", "your", "you", "have", "please", "find", "show", "only", "no", "over", "back", "up", "via", "per", "inc", "ltd")
        if w in ENGLISH_STOP_WORDS
    )

    return {
        "purpose": "diagnostic_only_not_used_for_tuning",
        "false_negatives": summarize_group(fn_texts, fn_probs),
        "true_positives_comparison": summarize_group(tp_texts, tp_probs),
        "notable_spam_relevant_words_in_sklearn_stopwords": notable_stopwords,
    }


def build_experiments(random_state: int = DEFAULT_RANDOM_STATE) -> list[tuple[str, str, Pipeline, bool]]:
    """Curated, hypothesis-driven candidate pipelines (supports_proba flag included)."""
    return [
        (
            "mnb_baseline_a1.0",
            "Baseline: TF-IDF(word 1-gram, stop=english, max=10k) + MultinomialNB(alpha=1.0)",
            Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", max_features=10000)),
                ("clf", MultinomialNB(alpha=1.0)),
            ]),
            True,
        ),
        (
            "mnb_a0.5",
            "Lower Laplace smoothing (alpha=0.5) to reduce majority-prior over-smoothing",
            Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", max_features=10000)),
                ("clf", MultinomialNB(alpha=0.5)),
            ]),
            True,
        ),
        (
            "mnb_a0.2",
            "Lower Laplace smoothing (alpha=0.2)",
            Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", max_features=10000)),
                ("clf", MultinomialNB(alpha=0.2)),
            ]),
            True,
        ),
        (
            "mnb_a0.1",
            "Stronger sensitivity to rare spam terms (alpha=0.1)",
            Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", max_features=10000)),
                ("clf", MultinomialNB(alpha=0.1)),
            ]),
            True,
        ),
        (
            "mnb_a0.2_ngram12",
            "Unigrams + bigrams (max=20k) with alpha=0.2 to capture spam phrases",
            Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=20000)),
                ("clf", MultinomialNB(alpha=0.2)),
            ]),
            True,
        ),
        (
            "mnb_a0.2_sublinear",
            "Sublinear TF scaling with alpha=0.2",
            Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", sublinear_tf=True, max_features=10000)),
                ("clf", MultinomialNB(alpha=0.2)),
            ]),
            True,
        ),
        (
            "mnb_a0.2_keep_stopwords",
            "Retain English stop words (e.g., call/get/now/your) with alpha=0.2",
            Pipeline([
                ("tfidf", TfidfVectorizer(stop_words=None, max_features=10000)),
                ("clf", MultinomialNB(alpha=0.2)),
            ]),
            True,
        ),
        (
            "mnb_a0.2_max5k",
            "Smaller vocab cap (max=5k) with alpha=0.2",
            Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", max_features=5000)),
                ("clf", MultinomialNB(alpha=0.2)),
            ]),
            True,
        ),
        (
            "mnb_a0.2_charwb_3_5",
            "Char n-grams (char_wb 3-5, max=20k) for obfuscated/numeric SMS spam",
            Pipeline([
                ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000)),
                ("clf", MultinomialNB(alpha=0.2)),
            ]),
            True,
        ),
        (
            "cnb_a1.0",
            "ComplementNB(alpha=1.0) designed for imbalanced text classification",
            Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", max_features=10000)),
                ("clf", ComplementNB(alpha=1.0)),
            ]),
            True,
        ),
        (
            "cnb_a0.5_sublinear",
            "ComplementNB(alpha=0.5) + sublinear TF + unigrams/bigrams",
            Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, max_features=20000)),
                ("clf", ComplementNB(alpha=0.5)),
            ]),
            True,
        ),
        (
            "logreg_default",
            "LogisticRegression(C=1.0, default weights)",
            Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", max_features=10000)),
                ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]),
            True,
        ),
        (
            "logreg_balanced",
            "LogisticRegression(C=1.0, class_weight='balanced')",
            Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", max_features=10000)),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
            ]),
            True,
        ),
        (
            "logreg_balanced_ngram12_sublinear",
            "LogisticRegression(C=2.0, class_weight='balanced') + 1-2 grams + sublinear TF",
            Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, max_features=20000)),
                ("clf", LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=random_state)),
            ]),
            True,
        ),
        (
            "linear_svc_balanced",
            "LinearSVC(class_weight='balanced') linear margin baseline (no native predict_proba)",
            Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, max_features=20000)),
                ("clf", LinearSVC(class_weight="balanced", random_state=random_state)),
            ]),
            False,
        ),
    ]


def run_cv_experiments(X_train: Any, y_train: Any) -> tuple[list[dict[str, Any]], dict[str, Pipeline]]:
    cv = StratifiedKFold(n_splits=DEFAULT_CV_FOLDS, shuffle=True, random_state=DEFAULT_RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, pos_label=POSITIVE_LABEL, zero_division=0),
        "recall": make_scorer(recall_score, pos_label=POSITIVE_LABEL, zero_division=0),
        "f1": make_scorer(f1_score, pos_label=POSITIVE_LABEL, zero_division=0),
    }

    results: list[dict[str, Any]] = []
    pipelines_by_name: dict[str, Pipeline] = {}

    for name, rationale, pipe, supports_proba in build_experiments():
        pipelines_by_name[name] = pipe
        t0 = time.perf_counter()
        cv_out = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, return_train_score=False)
        elapsed_s = time.perf_counter() - t0

        rec_folds = cv_out["test_recall"]
        fnr_folds = 1.0 - rec_folds

        results.append({
            "name": name,
            "rationale": rationale,
            "supports_proba": supports_proba,
            "accuracy_mean": float(np.mean(cv_out["test_accuracy"])),
            "accuracy_std": float(np.std(cv_out["test_accuracy"])),
            "precision_mean": float(np.mean(cv_out["test_precision"])),
            "precision_std": float(np.std(cv_out["test_precision"])),
            "recall_mean": float(np.mean(rec_folds)),
            "recall_std": float(np.std(rec_folds)),
            "f1_mean": float(np.mean(cv_out["test_f1"])),
            "f1_std": float(np.std(cv_out["test_f1"])),
            "fnr_mean": float(np.mean(fnr_folds)),
            "fnr_std": float(np.std(fnr_folds)),
            "cv_total_time_s": round(elapsed_s, 3),
            "fit_time_mean_s": round(float(np.mean(cv_out["fit_time"])), 4),
        })

    return results, pipelines_by_name


def run_threshold_analysis(
    name: str,
    pipe: Pipeline,
    X_train: Any,
    y_train: Any,
) -> dict[str, Any]:
    """Evaluate decision thresholds strictly on out-of-fold CV probabilities (training set)."""
    cv = StratifiedKFold(n_splits=DEFAULT_CV_FOLDS, shuffle=True, random_state=DEFAULT_RANDOM_STATE)
    y_binary = (np.asarray(y_train) == POSITIVE_LABEL).astype(int)

    # Fit class order check on first fold via cross_val_predict; classes_ sorted alphabetically -> ['ham', 'spam'].
    oof_probs = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")
    spam_col = 1  # 'ham' < 'spam' lexicographically in scikit-learn LabelBinarizer/classes_
    spam_probs = oof_probs[:, spam_col]
    pr_auc = float(average_precision_score(y_binary, spam_probs))

    thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]
    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        preds = np.where(spam_probs >= thr, 1, 0)
        cm = confusion_matrix(y_binary, preds, labels=[0, 1])
        tn, fp, fn, tp = (int(v) for v in cm.ravel())
        prec = precision_score(y_binary, preds, zero_division=0)
        rec = recall_score(y_binary, preds, zero_division=0)
        f1 = f1_score(y_binary, preds, zero_division=0)
        fnr = fn / (fn + tp) if (fn + tp) else 0.0
        rows.append({
            "threshold": thr,
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "fnr": round(float(fnr), 4),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        })

    best_f1_row = max(rows, key=lambda r: (r["f1"], r["recall"], -r["fp"]))
    high_prec_row = max(
        (r for r in rows if r["precision"] >= 0.95),
        key=lambda r: (r["recall"], r["f1"]),
        default=best_f1_row,
    )
    return {
        "model_name": name,
        "evaluated_on": "5-fold OOF predictions on training split only",
        "pr_auc_oof": round(pr_auc, 4),
        "thresholds": rows,
        "best_f1_threshold": best_f1_row,
        "best_recall_at_ge95_precision": high_prec_row,
    }


def benchmark_inference(pipeline: Pipeline, sample_texts: list[str]) -> dict[str, Any]:
    """Measure model load time, memory delta, single/batch inference, and Flask API latency."""
    # 1. Model load time & single-load tracemalloc memory delta
    load_times_ms: list[float] = []
    for _ in range(15):
        t0 = time.perf_counter_ns()
        tmp_loaded = joblib.load(DEFAULT_MODEL_PATH)
        load_times_ms.append((time.perf_counter_ns() - t0) / 1e6)
        del tmp_loaded

    tracemalloc.start()
    loaded = joblib.load(DEFAULT_MODEL_PATH)
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del loaded

    # 2. Single-message pipeline inference (warm-up + 500 calls)
    for msg in sample_texts[:20]:
        pipeline.predict([msg])
        pipeline.predict_proba([msg])

    single_predict_ms: list[float] = []
    single_predict_proba_ms: list[float] = []
    for i in range(500):
        msg = sample_texts[i % len(sample_texts)]
        t0 = time.perf_counter_ns()
        pipeline.predict([msg])
        single_predict_ms.append((time.perf_counter_ns() - t0) / 1e6)

        t1 = time.perf_counter_ns()
        pipeline.predict([msg])
        pipeline.predict_proba([msg])
        single_predict_proba_ms.append((time.perf_counter_ns() - t1) / 1e6)

    # 3. Batch throughput
    batch_results: list[dict[str, Any]] = []
    for batch_size in (1, 10, 100, 1000):
        batch = [sample_texts[i % len(sample_texts)] for i in range(batch_size)]
        # Warm-up
        pipeline.predict(batch)
        times_ms: list[float] = []
        repeats = 50 if batch_size <= 100 else 20
        for _ in range(repeats):
            t0 = time.perf_counter_ns()
            pipeline.predict(batch)
            times_ms.append((time.perf_counter_ns() - t0) / 1e6)
        med_ms = statistics.median(times_ms)
        batch_results.append({
            "batch_size": batch_size,
            "repeats": repeats,
            "median_batch_ms": round(med_ms, 4),
            "p95_batch_ms": round(percentile(times_ms, 95), 4),
            "throughput_msgs_per_sec": round((batch_size / (med_ms / 1000.0)), 1),
        })

    # 4. Flask test_client API overhead (isolated app instance with high rate limit)
    from app import create_app

    api_app = create_app(rate_limit_max_requests=10000, rate_limit_window_seconds=60)
    api_client = api_app.test_client()
    for i in range(20):
        api_client.post("/predict", json={"text": sample_texts[i % len(sample_texts)]})
    api_test_client_ms: list[float] = []
    for i in range(300):
        msg = sample_texts[i % len(sample_texts)]
        t0 = time.perf_counter_ns()
        resp = api_client.post("/predict", json={"text": msg})
        api_test_client_ms.append((time.perf_counter_ns() - t0) / 1e6)
        if resp.status_code != 200:
            raise RuntimeError(f"Unexpected status {resp.status_code} during API benchmark")

    # 5. Real local loopback HTTP request latency (dev server subprocess)
    env_override = dict(**__import__("os").environ)
    env_override["RATE_LIMIT_MAX_REQUESTS"] = "10000"
    env_override["RATE_LIMIT_WINDOW_SECONDS"] = "60"
    proc = subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "app.py")],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env_override,
    )
    http_loopback_ms: list[float] = []
    try:
        base = "http://127.0.0.1:5000"
        for _ in range(40):
            try:
                with urllib.request.urlopen(base + "/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.2)
        else:
            raise RuntimeError("Loopback server did not start for HTTP benchmark")

        # Warm-up
        for i in range(10):
            req = urllib.request.Request(
                base + "/predict",
                data=json.dumps({"text": sample_texts[i % len(sample_texts)]}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Connection": "close"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                r.read()

        for i in range(100):
            req = urllib.request.Request(
                base + "/predict",
                data=json.dumps({"text": sample_texts[i % len(sample_texts)]}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Connection": "close"},
                method="POST",
            )
            t0 = time.perf_counter_ns()
            with urllib.request.urlopen(req, timeout=5) as r:
                r.read()
            http_loopback_ms.append((time.perf_counter_ns() - t0) / 1e6)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    return {
        "model_artifact_bytes": DEFAULT_MODEL_PATH.stat().st_size,
        "load_time_ms": summarize_timings_ms(load_times_ms),
        "tracemalloc_current_bytes": current_mem,
        "tracemalloc_peak_bytes": peak_mem,
        "single_predict_only_ms": summarize_timings_ms(single_predict_ms),
        "single_predict_plus_proba_ms": summarize_timings_ms(single_predict_proba_ms),
        "batch_throughput": batch_results,
        "flask_test_client_ms": summarize_timings_ms(api_test_client_ms),
        "local_http_loopback_ms": summarize_timings_ms(http_loopback_ms),
        "note": (
            "Measured locally on a single machine using Flask's development server. "
            "Not representative of multi-user production traffic or cloud latency."
        ),
    }


def main() -> None:
    metadata = json.loads(DEFAULT_METADATA_PATH.read_text(encoding="utf-8"))
    pipeline = joblib.load(DEFAULT_MODEL_PATH)

    raw_df, _ = load_dataset(DEFAULT_DATASET_PATH)
    clean_df, _ = deduplicate_dataset(raw_df)
    X_train, X_test, y_train, y_test = split_dataset(
        clean_df,
        test_size=DEFAULT_TEST_SIZE,
        random_state=DEFAULT_RANDOM_STATE,
    )
    leakage = verify_no_split_leakage(X_train, X_test)
    if leakage["normalized_overlap_count"] != 0:
        raise RuntimeError(f"Unexpected leakage detected: {leakage}")

    print("=== TASK 1: BASELINE VERIFICATION ===")
    baseline = verify_baseline(pipeline, metadata, X_test, y_test)
    print(f"SHA-256: {baseline['model_sha256']} | matches_metadata={baseline['matches_metadata']}")
    print(
        f"Acc={baseline['accuracy']*100:.2f}% | Prec={baseline['precision']*100:.2f}% | "
        f"Rec={baseline['recall']*100:.2f}% | F1={baseline['f1']*100:.2f}% | "
        f"FNR={baseline['false_negative_rate']*100:.2f}% | CM={baseline['confusion_matrix']['matrix']}"
    )

    print("\n=== TASK 2: FALSE-NEGATIVE DIAGNOSTICS (HOLDOUT, READ-ONLY) ===")
    fn_analysis = analyze_false_negatives(pipeline, X_test, y_test, baseline["y_pred"])
    print(json.dumps(fn_analysis, indent=2))

    print("\n=== TASK 3: 5-FOLD STRATIFIED CV EXPERIMENTS (TRAINING SPLIT ONLY) ===")
    cv_results, pipelines_by_name = run_cv_experiments(X_train, y_train)
    cv_sorted = sorted(cv_results, key=lambda r: (r["f1_mean"], r["recall_mean"]), reverse=True)
    for r in cv_sorted:
        print(
            f"{r['name']:32s} | Acc={r['accuracy_mean']*100:5.2f}±{r['accuracy_std']*100:4.2f} | "
            f"Prec={r['precision_mean']*100:6.2f}±{r['precision_std']*100:4.2f} | "
            f"Rec={r['recall_mean']*100:5.2f}±{r['recall_std']*100:4.2f} | "
            f"F1={r['f1_mean']*100:5.2f}±{r['f1_std']*100:4.2f} | "
            f"FNR={r['fnr_mean']*100:5.2f}% | t={r['cv_total_time_s']:.2f}s"
        )

    best_proba_candidate = next(r["name"] for r in cv_sorted if r["supports_proba"])
    print(f"\n=== TASK 4: OOF THRESHOLD ANALYSIS (TRAINING SPLIT ONLY) ===")
    thr_baseline = run_threshold_analysis(
        "mnb_baseline_a1.0", pipelines_by_name["mnb_baseline_a1.0"], X_train, y_train
    )
    thr_best = run_threshold_analysis(
        best_proba_candidate, pipelines_by_name[best_proba_candidate], X_train, y_train
    )
    for thr_res in (thr_baseline, thr_best):
        print(f"\nModel: {thr_res['model_name']} | PR-AUC (OOF) = {thr_res['pr_auc_oof']:.4f}")
        print(f"  Best F1 threshold: {thr_res['best_f1_threshold']}")
        print(f"  Best recall @ >=95% precision: {thr_res['best_recall_at_ge95_precision']}")

    print("\n=== TASK 6: INFERENCE PERFORMANCE BENCHMARK ===")
    sample_texts = list(X_train.iloc[:100])
    perf = benchmark_inference(pipeline, sample_texts)
    print(json.dumps(perf, indent=2))

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": DEFAULT_RANDOM_STATE,
        "cv_folds": DEFAULT_CV_FOLDS,
        "split_leakage_check": leakage,
        "baseline_verification": {k: v for k, v in baseline.items() if k != "y_pred"},
        "false_negative_analysis": fn_analysis,
        "cv_experiments_sorted_by_f1": cv_sorted,
        "threshold_analysis": {
            "baseline": thr_baseline,
            "best_proba_candidate": thr_best,
        },
        "external_validation": {
            "status": "unavailable_offline",
            "reason": (
                "No independent SMS spam dataset exists locally in the repository, "
                "and the execution environment operates without network access to fetch "
                "external datasets with verifiable licensing."
            ),
        },
        "inference_benchmark": perf,
    }

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 6 results to {RESULTS_JSON_PATH}")

    final_sha = compute_sha256(DEFAULT_MODEL_PATH)
    print(f"Production model SHA-256 unchanged: {final_sha == baseline['model_sha256']} ({final_sha})")


if __name__ == "__main__":
    main()
