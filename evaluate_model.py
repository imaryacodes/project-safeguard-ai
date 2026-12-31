"""Verify the promoted artifact without re-evaluating the consumed holdout split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from ml_utils import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    compute_sha256,
)


def evaluate(
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> dict[str, Any]:
    """Verify hash, configuration and inference smoke cases using synthetic messages only."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. Run train_model.py first."
        )
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found at {metadata_path}. Run train_model.py first."
        )

    with open(metadata_path, "r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    actual_sha256 = compute_sha256(model_path)
    expected_sha256 = metadata["selected_model"]["artifact_sha256"]
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {model_path}: expected {expected_sha256}, got {actual_sha256}"
        )

    pipeline = joblib.load(model_path)
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Production artifact is not a scikit-learn Pipeline.")
    if metadata.get("selected_model", {}).get("name") != "mnb_a0.2_charwb_3_5":
        raise ValueError("Production metadata does not identify the approved candidate.")
    if metadata.get("decision_threshold") != 0.50:
        raise ValueError("Production threshold is not the approved 0.50 default.")

    # Sanity check predictions on representative synthetic examples.
    sample_texts = [
        "CONGRATULATIONS! You have WON a FREE £1000 cash prize! Claim NOW by calling 0800-123-4567!",
        "Hi, are we still meeting at 3pm tomorrow to review the project slides?",
    ]
    sample_preds = pipeline.predict(sample_texts)
    sample_probas = pipeline.predict_proba(sample_texts)
    classes = [str(c) for c in pipeline.classes_]

    print("=== ARTIFACT VERIFICATION ===")
    print(f"Model artifact       : {model_path}")
    print(f"SHA-256 verified     : {actual_sha256}")
    print(f"Selected algorithm   : {metadata['selected_model']['name']}")
    print(f"Pipeline steps       : {metadata['selected_model']['pipeline_steps']}")
    print(f"Threshold           : {metadata['decision_threshold']:.2f} (pipeline predict() default)")
    print("Holdout evaluation  : not rerun; consumed once in Phase 6")
    print("=== SYNTHETIC INFERENCE SMOKE CHECKS ===")
    for text, pred, proba in zip(sample_texts, sample_preds, sample_probas):
        probs_str = ", ".join(f"{cls}={p:.4f}" for cls, p in zip(classes, proba))
        print(f"  [{pred}] ({probs_str}) | {text[:70]}")

    return {
        "artifact_sha256": actual_sha256,
        "artifact_bytes": model_path.stat().st_size,
        "model_name": metadata["selected_model"]["name"],
        "threshold": metadata["decision_threshold"],
        "holdout_metrics": metadata["holdout_metrics"],
    }


if __name__ == "__main__":
    evaluate()
