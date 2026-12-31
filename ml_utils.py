"""Shared dataset loading, cleaning, deduplication, and evaluation utilities."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = REPO_ROOT / "spam.csv"
DEFAULT_MODELS_DIR = REPO_ROOT / "models"
DEFAULT_MODEL_PATH = DEFAULT_MODELS_DIR / "spam_classifier.joblib"
DEFAULT_METADATA_PATH = DEFAULT_MODELS_DIR / "model_metadata.json"

LABELS = ["ham", "spam"]
VALID_LABELS = frozenset(LABELS)
POSITIVE_LABEL = "spam"

DEFAULT_ENCODING = "latin-1"
DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_STATE = 42
DEFAULT_CV_FOLDS = 5

NORMALIZATION_POLICY = (
    "Collapse consecutive whitespace (spaces, tabs, newlines) to a single space "
    "and trim leading/trailing whitespace, then apply Unicode casefold(). "
    "Punctuation, numbers, and URLs are preserved so semantically distinct "
    "messages remain distinguishable."
)


def compute_sha256(file_path: Path | str) -> str:
    """Return the hex-encoded SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    """Normalize message text strictly for duplicate detection."""
    return " ".join(text.split()).casefold()


def load_dataset(csv_path: Path | str = DEFAULT_DATASET_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load spam.csv using latin-1, reconstructing comma-split malformed rows.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        DataFrame with columns ``['label', 'text']`` and a stats summary dict.

    Raises
    ------
    ValueError
        If any row contains an unexpected label outside ``{'ham', 'spam'}``
        or the CSV header is missing required columns.
    """
    path = Path(csv_path)
    records: list[tuple[str, str]] = []
    malformed_reconstructed = 0
    dropped_invalid = 0
    unexpected_labels: list[tuple[int, str]] = []
    raw_rows = 0

    with open(path, "r", encoding=DEFAULT_ENCODING, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header or len(header) < 2:
            raise ValueError(f"Invalid CSV header in {path}: {header!r}")

        for line_num, row in enumerate(reader, start=2):
            raw_rows += 1
            if len(row) < 2:
                dropped_invalid += 1
                continue

            label = row[0].strip()
            if not label:
                dropped_invalid += 1
                continue

            if label not in VALID_LABELS:
                unexpected_labels.append((line_num, label))
                continue

            # Preserve interior fields and join all fields up to the last non-empty column.
            text_parts = list(row[1:])
            has_extra_nonempty = any(cell.strip() != "" for cell in text_parts[1:])
            while text_parts and text_parts[-1] == "":
                text_parts.pop()

            if has_extra_nonempty:
                malformed_reconstructed += 1

            text = ",".join(text_parts)
            if not text.strip():
                dropped_invalid += 1
                continue

            records.append((label, text))

    if unexpected_labels:
        sample = unexpected_labels[:5]
        raise ValueError(
            f"Found {len(unexpected_labels)} row(s) with unexpected labels: {sample}"
        )

    df = pd.DataFrame(records, columns=["label", "text"])
    label_counts = {
        lbl: int((df["label"] == lbl).sum()) for lbl in LABELS
    }

    stats: dict[str, Any] = {
        "encoding": DEFAULT_ENCODING,
        "header": header,
        "raw_rows": raw_rows,
        "loaded_rows": int(len(df)),
        "malformed_reconstructed_rows": malformed_reconstructed,
        "dropped_invalid_rows": dropped_invalid,
        "unexpected_label_rows": 0,
        "original_label_counts": label_counts,
    }
    return df, stats


def deduplicate_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove duplicate messages using normalized text and check label conflicts.

    Any normalized message associated with conflicting labels is dropped entirely
    so no ambiguous label is retained. Among consistent duplicates, the first
    occurrence (preserving original label and message text) is kept.
    """
    working = df[["label", "text"]].copy()
    working["_norm"] = working["text"].map(normalize_text)

    label_sets = working.groupby("_norm", sort=False)["label"].nunique()
    conflicting_keys = set(label_sets[label_sets > 1].index)
    conflicting_rows_mask = working["_norm"].isin(conflicting_keys)
    conflicting_rows_dropped = int(conflicting_rows_mask.sum())

    if conflicting_rows_dropped:
        working = working.loc[~conflicting_rows_mask].copy()

    before_dedup = len(working)
    exact_duplicates = int(working.duplicated(subset=["text"], keep="first").sum())
    deduped = working.drop_duplicates(subset=["_norm"], keep="first").copy()
    normalized_duplicates_removed = int(before_dedup - len(deduped))

    cleaned = deduped[["label", "text"]].reset_index(drop=True)
    cleaned_label_counts = {
        lbl: int((cleaned["label"] == lbl).sum()) for lbl in LABELS
    }

    stats: dict[str, Any] = {
        "normalization_policy": NORMALIZATION_POLICY,
        "rows_before_dedup": int(len(df)),
        "conflicting_label_groups": int(len(conflicting_keys)),
        "conflicting_label_rows_dropped": conflicting_rows_dropped,
        "exact_duplicate_rows_within_non_conflicting": exact_duplicates,
        "normalized_duplicates_removed": normalized_duplicates_removed,
        "rows_after_dedup": int(len(cleaned)),
        "cleaned_label_counts": cleaned_label_counts,
    }
    return cleaned, stats


def split_dataset(
    df: pd.DataFrame,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Create a reproducible stratified train/test split."""
    return train_test_split(
        df["text"],
        df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )


def verify_no_split_leakage(X_train: pd.Series, X_test: pd.Series) -> dict[str, int]:
    """Measure exact and normalized message overlap across train and test splits."""
    train_exact = set(X_train)
    exact_overlap = int(X_test.isin(train_exact).sum())

    train_norm = {normalize_text(t) for t in X_train}
    norm_overlap = int(X_test.map(normalize_text).isin(train_norm).sum())

    return {
        "exact_overlap_count": exact_overlap,
        "normalized_overlap_count": norm_overlap,
    }


def compute_metrics(y_true: Any, y_pred: Any) -> dict[str, Any]:
    """Compute classification metrics, confusion matrix, FNR, and report."""
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        target_names=LABELS,
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)),
        "false_negative_rate": fnr,
        "confusion_matrix": {
            "labels": LABELS,
            "matrix": cm.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
    }
