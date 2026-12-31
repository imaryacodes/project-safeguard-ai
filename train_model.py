"""Reproducible dataset cleaning, CV model comparison, and pipeline persistence."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from ml_utils import (
    DEFAULT_CV_FOLDS,
    DEFAULT_DATASET_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_MODELS_DIR,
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

APPROVED_CANDIDATE = "mnb_a0.2_charwb_3_5"
APPROVED_THRESHOLD = 0.50
PROMOTION_VERSION = "safeguard-sms-charwb-mnb-v1"
VALIDATION_RESULTS_PATH = Path(__file__).resolve().parent / "experiments" / "phase6_candidate_validation.json"
BASELINE_ARCHIVE_DIR = Path(__file__).resolve().parent / "models" / "archive" / "baseline_v1_mnb_word_a1.0"


def build_candidate_pipelines(random_state: int = DEFAULT_RANDOM_STATE) -> dict[str, Pipeline]:
    """Construct identical TF-IDF preprocessing pipelines for candidate models."""
    return {
        "multinomial_nb": Pipeline(
            steps=[
                ("tfidf", TfidfVectorizer(stop_words="english", max_features=10000)),
                ("classifier", MultinomialNB()),
            ]
        ),
        "logistic_regression": Pipeline(
            steps=[
                ("tfidf", TfidfVectorizer(stop_words="english", max_features=10000)),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, random_state=random_state),
                ),
            ]
        ),
    }


def evaluate_candidates_cv(
    candidates: dict[str, Pipeline],
    X_train: pd.Series,
    y_train: pd.Series,
    n_splits: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, dict[str, float]]:
    """Run stratified cross-validation strictly on the training split."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, pos_label=POSITIVE_LABEL, zero_division=0),
        "recall": make_scorer(recall_score, pos_label=POSITIVE_LABEL, zero_division=0),
        "f1": make_scorer(f1_score, pos_label=POSITIVE_LABEL, zero_division=0),
    }

    results: dict[str, dict[str, float]] = {}
    for name, pipeline in candidates.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
        )
        results[name] = {
            "accuracy_mean": float(np.mean(scores["test_accuracy"])),
            "accuracy_std": float(np.std(scores["test_accuracy"])),
            "precision_mean": float(np.mean(scores["test_precision"])),
            "precision_std": float(np.std(scores["test_precision"])),
            "recall_mean": float(np.mean(scores["test_recall"])),
            "recall_std": float(np.std(scores["test_recall"])),
            "f1_mean": float(np.mean(scores["test_f1"])),
            "f1_std": float(np.std(scores["test_f1"])),
        }
    return results


def select_best_model(cv_results: dict[str, dict[str, float]]) -> str:
    """Select the model with highest mean CV F1 (tie-break by mean CV recall)."""
    return max(
        cv_results.keys(),
        key=lambda name: (cv_results[name]["f1_mean"], cv_results[name]["recall_mean"]),
    )


def get_dependency_versions() -> dict[str, str]:
    """Capture runtime dependency versions for reproducibility metadata."""
    return {
        "python": sys.version.split()[0],
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
    }


def serialize_params(params: dict[str, Any]) -> dict[str, Any]:
    """Convert estimator parameters into JSON-serializable values."""
    serialized: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            serialized[key] = value
        elif isinstance(value, (list, tuple)):
            serialized[key] = [
                v if isinstance(v, (str, int, float, bool)) or v is None else repr(v)
                for v in value
            ]
        else:
            serialized[key] = repr(value)
    return serialized


def train(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    force: bool = False,
) -> dict[str, Any]:
    """Train the approved candidate from the fixed training split only."""
    return promote_approved_candidate(
        dataset_path=dataset_path,
        models_dir=models_dir,
        model_path=model_path,
        metadata_path=metadata_path,
        force=force,
    )


def build_approved_candidate() -> Pipeline:
    """Construct the frozen Phase 6 model approved for threshold 0.50."""
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000)),
            ("classifier", MultinomialNB(alpha=0.2)),
        ]
    )


def promote_approved_candidate(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    force: bool = False,
) -> dict[str, Any]:
    """Train approved candidate on X_train only and atomically promote it.

    The one-time holdout results are copied from the frozen validation record;
    this function never predicts against or tunes on X_test.
    """
    if not force and (model_path.exists() or metadata_path.exists()):
        raise FileExistsError(f"Refusing to overwrite existing artifacts in {models_dir}. Pass --force to overwrite.")

    baseline_model = BASELINE_ARCHIVE_DIR / "spam_classifier.joblib"
    baseline_metadata = BASELINE_ARCHIVE_DIR / "model_metadata.json"
    if not baseline_model.is_file() or not baseline_metadata.is_file():
        raise RuntimeError("Recoverable baseline archive is missing.")
    archived_metadata = json.loads(baseline_metadata.read_text(encoding="utf-8"))
    archived_sha256 = compute_sha256(baseline_model)
    if archived_sha256 != archived_metadata["selected_model"]["artifact_sha256"]:
        raise RuntimeError("Archived baseline artifact does not match its metadata.")
    if model_path.is_file() and compute_sha256(model_path) != archived_sha256:
        if not metadata_path.is_file():
            raise RuntimeError("Active non-baseline model has no metadata; refusing replacement.")
        active_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            active_metadata.get("selected_model", {}).get("name") != APPROVED_CANDIDATE
            or active_metadata.get("selected_model", {}).get("artifact_sha256")
            != compute_sha256(model_path)
        ):
            raise RuntimeError("Active model is neither archived baseline nor verified approved candidate.")

    validation = json.loads(VALIDATION_RESULTS_PATH.read_text(encoding="utf-8"))
    if validation.get("candidate_config", {}).get("name") != APPROVED_CANDIDATE:
        raise RuntimeError("Frozen validation record does not match the approved candidate.")
    if validation["final_holdout_evaluation"].get("candidate_reference_at_0.50") is None:
        raise RuntimeError("Frozen validation record has no candidate result at threshold 0.50.")

    dataset_sha256 = compute_sha256(dataset_path)
    raw_df, load_stats = load_dataset(dataset_path)
    clean_df, dedup_stats = deduplicate_dataset(raw_df)
    X_train, X_test, y_train, y_test = split_dataset(clean_df, DEFAULT_TEST_SIZE, DEFAULT_RANDOM_STATE)
    leakage = verify_no_split_leakage(X_train, X_test)
    if leakage["normalized_overlap_count"] != 0:
        raise RuntimeError(f"Data leakage detected: {leakage}")

    pipeline = build_approved_candidate()
    pipeline.fit(X_train, y_train)

    models_dir.mkdir(parents=True, exist_ok=True)
    temp_model_path = model_path.with_name(model_path.name + ".promotion.tmp")
    temp_metadata_path = metadata_path.with_name(metadata_path.name + ".promotion.tmp")
    try:
        joblib.dump(pipeline, temp_model_path)
        artifact_sha256 = compute_sha256(temp_model_path)
        artifact_bytes = temp_model_path.stat().st_size
        tfidf_step = pipeline.named_steps["tfidf"]
        clf_step = pipeline.named_steps["classifier"]
        validation_split = archived_metadata["split"]
        holdout_metrics = validation["final_holdout_evaluation"]["candidate_reference_at_0.50"]
        metadata: dict[str, Any] = {
            "version": PROMOTION_VERSION,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "decision_threshold": APPROVED_THRESHOLD,
            "promotion": {
                "status": "approved_candidate_promoted",
                "candidate": APPROVED_CANDIDATE,
                "threshold_source": "explicit user approval; standard predict() threshold",
                "holdout_reused": False,
                "validation_record": "experiments/phase6_candidate_validation.json",
            },
            "dataset": {
                "filename": dataset_path.name,
                "sha256": dataset_sha256,
                "load_stats": load_stats,
                "dedup_stats": dedup_stats,
            },
            "split": {
                **validation_split,
                "train_rows": int(len(X_train)),
                "leakage_check": leakage,
            },
            "cv": {
                "strategy": validation["nested_cv_threshold_validation"]["protocol"],
                "evaluated_on": "training_split_only",
                "threshold": APPROVED_THRESHOLD,
                "positive_label": POSITIVE_LABEL,
                "metrics": validation["nested_cv_threshold_validation"]["nested_cv_default_0.50_summary"],
            },
            "selected_model": {
                "name": APPROVED_CANDIDATE,
                "classifier_class": f"{clf_step.__class__.__module__}.{clf_step.__class__.__name__}",
                "pipeline_steps": [name for name, _ in pipeline.steps],
                "tfidf_params": serialize_params(tfidf_step.get_params()),
                "vocabulary_size": int(len(tfidf_step.vocabulary_)),
                "classifier_params": serialize_params(clf_step.get_params()),
                "classes": [str(c) for c in pipeline.classes_],
                "artifact_filename": model_path.name,
                "artifact_bytes": int(artifact_bytes),
                "artifact_sha256": artifact_sha256,
                "serialization": "joblib",
            },
            "holdout_metrics": {
                "source": "experiments/phase6_candidate_validation.json; frozen one-time evaluation",
                "threshold": APPROVED_THRESHOLD,
                **holdout_metrics,
            },
            "dependencies": get_dependency_versions(),
        }
        temp_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        temp_model_path.replace(model_path)
        temp_metadata_path.replace(metadata_path)
    finally:
        temp_model_path.unlink(missing_ok=True)
        temp_metadata_path.unlink(missing_ok=True)

    print(f"Promoted {APPROVED_CANDIDATE} at threshold {APPROVED_THRESHOLD:.2f}")
    print(f"Training split: {len(X_train)} rows; normalized overlap: {leakage['normalized_overlap_count']}")
    print(f"Artifact: {artifact_bytes} bytes; SHA-256 {artifact_sha256}")
    return metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce and promote the approved SafeGuard AI candidate.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow replacement of the active artifact after validating the archived baseline.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run the CLI through the same approved training wrapper as Python callers."""
    args = parse_args(argv)
    return train(force=args.force)


if __name__ == "__main__":
    main()
