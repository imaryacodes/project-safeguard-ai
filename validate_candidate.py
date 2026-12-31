"""Phase 6 follow-up: nested-CV threshold validation, head-to-head benchmarking,
and single one-time holdout evaluation of mnb_a0.2_charwb_3_5.

Safety guarantees:
- Never modifies models/spam_classifier.joblib, models/model_metadata.json,
  app.py, index.html, or spam.csv.
- Freezes model config and operating threshold strictly from nested CV on X_train
  BEFORE touching X_test.
- Never dumps raw message text into output reports.
"""

from __future__ import annotations

import json
import statistics
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from benchmark_experiments import (
    CURRENCY_RE,
    OBFUSCATED_RE,
    PHONE_RE,
    UPPER_WORD_RE,
    URL_RE,
    percentile,
    summarize_timings_ms,
)
from ml_utils import (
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
OUT_JSON_PATH = EXPERIMENTS_DIR / "phase6_candidate_validation.json"

THRESHOLD_GRID = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
OUTER_FOLDS = 5
INNER_FOLDS = 4


def build_candidate() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=20000,
                ),
            ),
            ("clf", MultinomialNB(alpha=0.2)),
        ]
    )


def get_spam_proba(pipeline: Pipeline, texts: Any) -> np.ndarray:
    classes = [str(c) for c in pipeline.classes_]
    spam_idx = classes.index(POSITIVE_LABEL)
    return np.asarray(pipeline.predict_proba(texts)[:, spam_idx], dtype=float)


def eval_binary_metrics(y_true_bin: np.ndarray, y_pred_bin: np.ndarray) -> dict[str, Any]:
    cm = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    acc = (tn + tp) / (tn + fp + fn + tp) if (tn + fp + fn + tp) else 0.0
    prec = precision_score(y_true_bin, y_pred_bin, zero_division=0)
    rec = recall_score(y_true_bin, y_pred_bin, zero_division=0)
    f1 = f1_score(y_true_bin, y_pred_bin, zero_division=0)
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "confusion_matrix": {
            "labels": LABELS,
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def select_threshold_from_probs(
    y_true_bin: np.ndarray,
    probs: np.ndarray,
    min_precision: float = 0.95,
) -> tuple[float, list[dict[str, Any]]]:
    """Select threshold maximizing recall subject to precision >= min_precision."""
    grid_rows: list[dict[str, Any]] = []
    for thr in THRESHOLD_GRID:
        preds = (probs >= thr).astype(int)
        m = eval_binary_metrics(y_true_bin, preds)
        grid_rows.append({"threshold": thr, **m})

    feasible = [r for r in grid_rows if r["precision"] >= min_precision]
    if feasible:
        chosen = max(feasible, key=lambda r: (r["recall"], r["f1"], r["threshold"]))
    else:
        chosen = max(grid_rows, key=lambda r: (r["f1"], r["recall"]))
    return float(chosen["threshold"]), grid_rows


def nested_cv_threshold_validation(X_train: Any, y_train: Any) -> dict[str, Any]:
    """5x4 nested stratified CV on training split only for unbiased threshold validation."""
    X_arr = np.asarray(X_train, dtype=object)
    y_arr = np.asarray(y_train, dtype=object)
    y_bin = (y_arr == POSITIVE_LABEL).astype(int)

    outer_cv = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=DEFAULT_RANDOM_STATE)
    fold_results_tuned: list[dict[str, Any]] = []
    fold_results_default050: list[dict[str, Any]] = []
    fixed_threshold_summary: dict[float, list[dict[str, Any]]] = {t: [] for t in THRESHOLD_GRID}
    chosen_thresholds: list[float] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(outer_cv.split(X_arr, y_bin), start=1):
        X_tr, y_tr_str, y_tr_bin = X_arr[tr_idx], y_arr[tr_idx], y_bin[tr_idx]
        X_val, y_val_bin = X_arr[val_idx], y_bin[val_idx]

        # Inner CV generates strictly out-of-fold probabilities on X_tr only.
        inner_cv = StratifiedKFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=DEFAULT_RANDOM_STATE + fold_idx,
        )
        inner_oof_probs = np.zeros(len(X_tr), dtype=float)
        for in_tr, in_val in inner_cv.split(X_tr, y_tr_bin):
            in_pipe = build_candidate()
            in_pipe.fit(X_tr[in_tr], y_tr_str[in_tr])
            inner_oof_probs[in_val] = get_spam_proba(in_pipe, X_tr[in_val])

        selected_thr, _ = select_threshold_from_probs(y_tr_bin, inner_oof_probs, min_precision=0.95)
        chosen_thresholds.append(selected_thr)

        # Fit outer fold candidate on full X_tr, evaluate once on X_val.
        outer_pipe = build_candidate()
        outer_pipe.fit(X_tr, y_tr_str)
        val_probs = get_spam_proba(outer_pipe, X_val)

        m_tuned = eval_binary_metrics(y_val_bin, (val_probs >= selected_thr).astype(int))
        fold_results_tuned.append({"fold": fold_idx, "selected_threshold": selected_thr, **m_tuned})

        m_def = eval_binary_metrics(y_val_bin, (val_probs >= 0.50).astype(int))
        fold_results_default050.append({"fold": fold_idx, "threshold": 0.50, **m_def})

        for thr in THRESHOLD_GRID:
            fixed_threshold_summary[thr].append(
                eval_binary_metrics(y_val_bin, (val_probs >= thr).astype(int))
            )

    def agg(rows: list[dict[str, Any]]) -> dict[str, float]:
        out: dict[str, float] = {}
        for key in ("accuracy", "precision", "recall", "f1", "fpr", "fnr"):
            vals = [r[key] for r in rows]
            out[f"{key}_mean"] = round(float(np.mean(vals)), 4)
            out[f"{key}_std"] = round(float(np.std(vals)), 4)
        return out

    # Also summarize each fixed threshold across outer folds (diagnostic comparison table).
    fixed_table: list[dict[str, Any]] = []
    for thr in THRESHOLD_GRID:
        s = agg(fixed_threshold_summary[thr])
        fixed_table.append({"threshold": thr, **s})

    # Freeze single operating threshold as median of inner-selected outer-fold thresholds.
    frozen_threshold = float(statistics.median(chosen_thresholds))

    return {
        "protocol": f"{OUTER_FOLDS}x{INNER_FOLDS} nested StratifiedKFold on X_train only",
        "selection_rule": "maximize recall subject to inner OOF precision >= 0.95",
        "threshold_grid": THRESHOLD_GRID,
        "inner_selected_thresholds_per_outer_fold": chosen_thresholds,
        "frozen_threshold_median": frozen_threshold,
        "nested_cv_tuned_summary": agg(fold_results_tuned),
        "nested_cv_default_0.50_summary": agg(fold_results_default050),
        "outer_folds_tuned": fold_results_tuned,
        "outer_folds_default_0.50": fold_results_default050,
        "outer_folds_fixed_threshold_table": fixed_table,
    }


def benchmark_pipeline_pair(
    baseline_pipe: Pipeline,
    candidate_builder: Any,
    X_train: Any,
    y_train: Any,
    sample_texts: list[str],
) -> dict[str, Any]:
    """Benchmark baseline and candidate identically in the same runtime environment."""
    def measure_one(label: str, fitted_pipe: Pipeline, fit_factory: Any) -> dict[str, Any]:
        # 1. Training time (10 repeats)
        fit_times_ms: list[float] = []
        for _ in range(10):
            fresh = fit_factory()
            t0 = time.perf_counter_ns()
            fresh.fit(X_train, y_train)
            fit_times_ms.append((time.perf_counter_ns() - t0) / 1e6)

        # 2. Artifact size, load time (15 repeats), and single-load tracemalloc memory
        with tempfile.TemporaryDirectory() as tmp_dir:
            art_path = Path(tmp_dir) / f"{label}.joblib"
            joblib.dump(fitted_pipe, art_path)
            artifact_bytes = art_path.stat().st_size

            load_times_ms: list[float] = []
            for _ in range(15):
                t0 = time.perf_counter_ns()
                tmp_obj = joblib.load(art_path)
                load_times_ms.append((time.perf_counter_ns() - t0) / 1e6)
                del tmp_obj

            tracemalloc.start()
            loaded_mem = joblib.load(art_path)
            mem_current, mem_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            del loaded_mem

        # 3. Single-message inference (warm-up + 500 calls)
        for msg in sample_texts[:20]:
            fitted_pipe.predict([msg])
            fitted_pipe.predict_proba([msg])

        single_pred_ms: list[float] = []
        single_both_ms: list[float] = []
        for i in range(500):
            msg = sample_texts[i % len(sample_texts)]
            t0 = time.perf_counter_ns()
            fitted_pipe.predict([msg])
            single_pred_ms.append((time.perf_counter_ns() - t0) / 1e6)

            t1 = time.perf_counter_ns()
            fitted_pipe.predict([msg])
            fitted_pipe.predict_proba([msg])
            single_both_ms.append((time.perf_counter_ns() - t1) / 1e6)

        # 4. Batch throughput
        batch_rows: list[dict[str, Any]] = []
        for bsz in (1, 10, 100, 1000):
            batch = [sample_texts[i % len(sample_texts)] for i in range(bsz)]
            fitted_pipe.predict(batch)
            repeats = 50 if bsz <= 100 else 20
            times: list[float] = []
            for _ in range(repeats):
                t0 = time.perf_counter_ns()
                fitted_pipe.predict(batch)
                times.append((time.perf_counter_ns() - t0) / 1e6)
            med_ms = statistics.median(times)
            batch_rows.append({
                "batch_size": bsz,
                "repeats": repeats,
                "median_batch_ms": round(med_ms, 4),
                "p95_batch_ms": round(percentile(times, 95), 4),
                "p99_batch_ms": round(percentile(times, 99), 4),
                "throughput_msgs_per_sec": round(bsz / (med_ms / 1000.0), 1),
            })

        return {
            "label": label,
            "artifact_bytes": int(artifact_bytes),
            "artifact_kib": round(artifact_bytes / 1024.0, 1),
            "training_time_ms": summarize_timings_ms(fit_times_ms),
            "load_time_ms": summarize_timings_ms(load_times_ms),
            "tracemalloc_current_bytes": int(mem_current),
            "tracemalloc_peak_bytes": int(mem_peak),
            "single_predict_only_ms": summarize_timings_ms(single_pred_ms),
            "single_predict_plus_proba_ms": summarize_timings_ms(single_both_ms),
            "batch_throughput": batch_rows,
        }

    cand_fitted = candidate_builder().fit(X_train, y_train)
    baseline_bench = measure_one(
        "baseline_mnb_word_a1.0",
        baseline_pipe,
        lambda: clone(baseline_pipe),
    )
    candidate_bench = measure_one(
        "candidate_mnb_charwb_3_5_a0.2",
        cand_fitted,
        candidate_builder,
    )
    return {
        "baseline": baseline_bench,
        "candidate": candidate_bench,
        "environment_note": (
            "Both pipelines benchmarked sequentially in the same Python process and dataset sample. "
            "Single-machine local measurements only."
        ),
    }


def compare_errors_no_raw_text(
    baseline_pipe: Pipeline,
    X_test: Any,
    y_test: Any,
    base_pred: np.ndarray,
    cand_pred: np.ndarray,
) -> dict[str, Any]:
    """Compare error transitions without exporting raw message text."""
    tfidf: TfidfVectorizer = baseline_pipe.named_steps["tfidf"]
    analyzer = tfidf.build_analyzer()
    vocab = tfidf.vocabulary_

    texts = list(X_test)
    y_true = np.asarray(y_test)

    groups: dict[str, list[str]] = {
        "recovered_fn_baseline_fn_cand_tp": [],
        "remaining_fn_both_fn": [],
        "new_fn_baseline_tp_cand_fn": [],
        "new_fp_baseline_tn_cand_fp": [],
        "both_tp": [],
        "both_tn": [],
    }

    for t, yt, bp, cp in zip(texts, y_true, base_pred, cand_pred):
        if yt == "spam" and bp == "ham" and cp == "spam":
            groups["recovered_fn_baseline_fn_cand_tp"].append(t)
        elif yt == "spam" and bp == "ham" and cp == "ham":
            groups["remaining_fn_both_fn"].append(t)
        elif yt == "spam" and bp == "spam" and cp == "ham":
            groups["new_fn_baseline_tp_cand_fn"].append(t)
        elif yt == "ham" and bp == "ham" and cp == "spam":
            groups["new_fp_baseline_tn_cand_fp"].append(t)
        elif yt == "spam" and bp == "spam" and cp == "spam":
            groups["both_tp"].append(t)
        elif yt == "ham" and bp == "ham" and cp == "ham":
            groups["both_tn"].append(t)

    def summarize(items: list[str]) -> dict[str, Any]:
        if not items:
            return {"count": 0}
        oov_rates = []
        for t in items:
            toks = analyzer(t)
            if not toks:
                oov_rates.append(1.0)
            else:
                known = sum(1 for tok in toks if tok in vocab)
                oov_rates.append(1.0 - (known / len(toks)))
        return {
            "count": len(items),
            "char_length_mean": round(statistics.mean(len(t) for t in items), 1),
            "word_count_mean": round(statistics.mean(len(t.split()) for t in items), 1),
            "baseline_oov_rate_mean": round(statistics.mean(oov_rates), 3),
            "contains_url_or_domain": sum(1 for t in items if URL_RE.search(t)),
            "contains_phone_or_shortcode": sum(1 for t in items if PHONE_RE.search(t)),
            "contains_currency_or_offer": sum(1 for t in items if CURRENCY_RE.search(t)),
            "contains_alphanumeric_obfuscation": sum(1 for t in items if OBFUSCATED_RE.search(t)),
            "contains_allcaps_word": sum(1 for t in items if UPPER_WORD_RE.search(t)),
            "contains_any_digit": sum(1 for t in items if any(ch.isdigit() for ch in t)),
        }

    return {name: summarize(items) for name, items in groups.items()}


def pp_delta(new_val: float, old_val: float) -> float:
    return round((new_val - old_val) * 100.0, 2)


def main() -> None:
    baseline_sha_before = compute_sha256(DEFAULT_MODEL_PATH)
    meta_sha_before = compute_sha256(DEFAULT_METADATA_PATH)
    metadata = json.loads(DEFAULT_METADATA_PATH.read_text(encoding="utf-8"))
    baseline_pipe: Pipeline = joblib.load(DEFAULT_MODEL_PATH)

    raw_df, _ = load_dataset(DEFAULT_DATASET_PATH)
    clean_df, _ = deduplicate_dataset(raw_df)
    X_train, X_test, y_train, y_test = split_dataset(
        clean_df,
        test_size=DEFAULT_TEST_SIZE,
        random_state=DEFAULT_RANDOM_STATE,
    )
    leakage = verify_no_split_leakage(X_train, X_test)
    if leakage["normalized_overlap_count"] != 0:
        raise RuntimeError(f"Leakage detected: {leakage}")

    print("=== TASK 2: NESTED 5x4 STRATIFIED CV THRESHOLD VALIDATION (X_train ONLY) ===")
    nested_res = nested_cv_threshold_validation(X_train, y_train)
    frozen_thr = nested_res["frozen_threshold_median"]
    print(f"Inner-selected thresholds per outer fold: {nested_res['inner_selected_thresholds_per_outer_fold']}")
    print(f"Frozen operating threshold (median)     : {frozen_thr}")
    print(f"Nested CV tuned summary  : {nested_res['nested_cv_tuned_summary']}")
    print(f"Nested CV @0.50 summary  : {nested_res['nested_cv_default_0.50_summary']}")
    print("\nOuter-fold fixed threshold table (diagnostic, training split only):")
    for row in nested_res["outer_folds_fixed_threshold_table"]:
        print(
            f"  t={row['threshold']:.2f} | "
            f"Prec={row['precision_mean']*100:5.2f}±{row['precision_std']*100:4.2f} | "
            f"Rec={row['recall_mean']*100:5.2f}±{row['recall_std']*100:4.2f} | "
            f"F1={row['f1_mean']*100:5.2f}±{row['f1_std']*100:4.2f} | "
            f"FPR={row['fpr_mean']*100:4.2f}% | FNR={row['fnr_mean']*100:5.2f}%"
        )

    print("\n=== TASK 3: HEAD-TO-HEAD BENCHMARK (SAME ENVIRONMENT) ===")
    sample_texts = list(X_train.iloc[:100])
    bench = benchmark_pipeline_pair(baseline_pipe, build_candidate, X_train, y_train, sample_texts)
    for k in ("baseline", "candidate"):
        b = bench[k]
        print(
            f"{b['label']:30s} | size={b['artifact_kib']:6.1f} KiB | "
            f"fit_p50={b['training_time_ms']['p50_median_ms']:6.1f} ms | "
            f"load_p50={b['load_time_ms']['p50_median_ms']:5.1f} ms | "
            f"pred_p50={b['single_predict_only_ms']['p50_median_ms']:.3f} ms | "
            f"both_p50={b['single_predict_plus_proba_ms']['p50_median_ms']:.3f} ms | "
            f"batch1000={b['batch_throughput'][-1]['throughput_msgs_per_sec']:.0f} msg/s | "
            f"mem_peak={b['tracemalloc_peak_bytes']/1048576:.2f} MiB"
        )

    print("\n=== TASK 4: FINAL ONE-TIME HOLDOUT EVALUATION (CONFIG & THRESHOLD FROZEN) ===")
    cand_final = build_candidate()
    cand_final.fit(X_train, y_train)

    y_test_bin = (np.asarray(y_test) == POSITIVE_LABEL).astype(int)
    base_pred_str = np.asarray(baseline_pipe.predict(X_test), dtype=object)
    base_metrics = eval_binary_metrics(y_test_bin, (base_pred_str == POSITIVE_LABEL).astype(int))

    cand_test_probs = get_spam_proba(cand_final, X_test)
    cand_frozen_bin = (cand_test_probs >= frozen_thr).astype(int)
    cand_frozen_str = np.where(cand_frozen_bin == 1, "spam", "ham")
    cand_frozen_metrics = eval_binary_metrics(y_test_bin, cand_frozen_bin)

    cand_def_bin = (cand_test_probs >= 0.50).astype(int)
    cand_def_metrics = eval_binary_metrics(y_test_bin, cand_def_bin)

    deltas_frozen = {
        k: pp_delta(cand_frozen_metrics[k], base_metrics[k])
        for k in ("accuracy", "precision", "recall", "f1", "fpr", "fnr")
    }
    deltas_def050 = {
        k: pp_delta(cand_def_metrics[k], base_metrics[k])
        for k in ("accuracy", "precision", "recall", "f1", "fpr", "fnr")
    }

    print(
        f"Baseline (prod @0.50)       : "
        f"Acc={base_metrics['accuracy']*100:.2f}% Prec={base_metrics['precision']*100:.2f}% "
        f"Rec={base_metrics['recall']*100:.2f}% F1={base_metrics['f1']*100:.2f}% "
        f"FPR={base_metrics['fpr']*100:.2f}% FNR={base_metrics['fnr']*100:.2f}% "
        f"CM={base_metrics['confusion_matrix']['matrix']}"
    )
    print(
        f"Candidate (@frozen {frozen_thr:.2f})    : "
        f"Acc={cand_frozen_metrics['accuracy']*100:.2f}% Prec={cand_frozen_metrics['precision']*100:.2f}% "
        f"Rec={cand_frozen_metrics['recall']*100:.2f}% F1={cand_frozen_metrics['f1']*100:.2f}% "
        f"FPR={cand_frozen_metrics['fpr']*100:.2f}% FNR={cand_frozen_metrics['fnr']*100:.2f}% "
        f"CM={cand_frozen_metrics['confusion_matrix']['matrix']}"
    )
    print(f"Delta (@frozen {frozen_thr:.2f} vs base)  : {deltas_frozen} (percentage points)")
    print(
        f"Candidate (ref @0.50)       : "
        f"Acc={cand_def_metrics['accuracy']*100:.2f}% Prec={cand_def_metrics['precision']*100:.2f}% "
        f"Rec={cand_def_metrics['recall']*100:.2f}% F1={cand_def_metrics['f1']*100:.2f}% "
        f"FPR={cand_def_metrics['fpr']*100:.2f}% FNR={cand_def_metrics['fnr']*100:.2f}% "
        f"CM={cand_def_metrics['confusion_matrix']['matrix']}"
    )
    print(f"Delta (ref @0.50 vs base)   : {deltas_def050} (percentage points)")

    print("\n=== TASK 5: ERROR TRANSITION COMPARISON (FROZEN THRESHOLD, NO RAW TEXT) ===")
    error_comp = compare_errors_no_raw_text(
        baseline_pipe, X_test, y_test, base_pred_str, cand_frozen_str
    )
    print(json.dumps(error_comp, indent=2))

    baseline_sha_after = compute_sha256(DEFAULT_MODEL_PATH)
    meta_sha_after = compute_sha256(DEFAULT_METADATA_PATH)
    assert baseline_sha_before == baseline_sha_after, "Production model SHA-256 changed!"
    assert meta_sha_before == meta_sha_after, "Production metadata SHA-256 changed!"

    output = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": DEFAULT_RANDOM_STATE,
        "candidate_config": {
            "name": "mnb_a0.2_charwb_3_5",
            "tfidf": {
                "analyzer": "char_wb",
                "ngram_range": [3, 5],
                "max_features": 20000,
            },
            "classifier": {"type": "MultinomialNB", "alpha": 0.2},
        },
        "integrity_check": {
            "production_model_sha256_before": baseline_sha_before,
            "production_model_sha256_after": baseline_sha_after,
            "production_model_unchanged": baseline_sha_before == baseline_sha_after,
            "production_metadata_sha256_before": meta_sha_before,
            "production_metadata_sha256_after": meta_sha_after,
            "production_metadata_unchanged": meta_sha_before == meta_sha_after,
            "split_leakage_check": leakage,
        },
        "nested_cv_threshold_validation": nested_res,
        "head_to_head_benchmark": bench,
        "final_holdout_evaluation": {
            "notice": (
                "The holdout test split has now been used for final one-time candidate evaluation "
                "and must not be reused for further tuning."
            ),
            "frozen_threshold_used": frozen_thr,
            "baseline_at_0.50": base_metrics,
            "candidate_at_frozen_threshold": cand_frozen_metrics,
            "delta_pp_frozen_vs_baseline": deltas_frozen,
            "candidate_reference_at_0.50": cand_def_metrics,
            "delta_pp_ref_0.50_vs_baseline": deltas_def050,
        },
        "error_transition_comparison_frozen_threshold": error_comp,
    }

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON_PATH}")
    print(f"Production model SHA-256 unchanged   : {baseline_sha_before == baseline_sha_after}")
    print(f"Production metadata SHA-256 unchanged: {meta_sha_before == meta_sha_after}")


if __name__ == "__main__":
    main()
