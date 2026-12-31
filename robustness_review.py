"""Descriptive synthetic-input probes; not a training or threshold-tuning tool."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib

from ml_utils import DEFAULT_MODEL_PATH
from train_model import build_approved_candidate

ROOT = Path(__file__).resolve().parent
BASELINE_PATH = ROOT / "models" / "archive" / "baseline_v1_mnb_word_a1.0" / "spam_classifier.joblib"
OUTPUT_PATH = ROOT / "experiments" / "phase9_robustness_results.json"

long_ham = "Please send the updated meeting notes when you have time. " * 80
long_spam = "Congratulations claim your free prize now. " * 100

CASES = {
    "url_https": "Claim your free cash prize now at https://example.test/claim",
    "url_www": "Claim your free cash prize now at www.example.test/claim",
    "url_spaced": "Claim your free cash prize now at h t t p s : / / example . test / claim",
    "url_obfuscated_domain": "Claim your free cash prize at example[.]test/claim now",
    "word_digit_obfuscation": "Cl41m y0ur fr33 c4sh pr1ze n0w",
    "word_spacing_obfuscation": "C L A I M your F R E E prize now",
    "unusual_spacing": "URGENT!!!   claim\t your\nFREE    prize now",
    "unicode_currency": "Claim your free prize worth €500 now",
    "unicode_confusable": "Clаim your free prize now",  # second character is Cyrillic a
    "digits_currency": "You won £2500. Call 08001234567 to claim today",
    "short_spam": "Win cash now!",
    "short_legitimate": "Call me now",
    "common_legitimate_meeting": "Hi, are we still meeting tomorrow at 3pm?",
    "common_legitimate_free": "Are you free for lunch tomorrow?",
    "long_legitimate_4560_chars": long_ham[:4560],
    "long_spam_4400_chars": long_spam[:4400],
}


def predict_rows(model, cases: dict[str, str]) -> list[dict]:
    texts = list(cases.values())
    predictions = model.predict(texts)
    probabilities = model.predict_proba(texts)
    classes = [str(label) for label in model.classes_]
    spam_idx = classes.index("spam")
    return [
        {
            "case": name,
            "characters": len(text),
            "predicted_label": str(prediction),
            "spam_probability": round(float(probability[spam_idx]), 6),
        }
        for (name, text), prediction, probability in zip(cases.items(), predictions, probabilities)
    ]


def main() -> None:
    baseline = joblib.load(BASELINE_PATH)
    candidate = joblib.load(DEFAULT_MODEL_PATH)
    baseline_rows = predict_rows(baseline, CASES)
    candidate_rows = predict_rows(candidate, CASES)
    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Synthetic, hand-authored probes only. Descriptive comparison; no tuning or robustness-improvement claim.",
        "holdout_used": False,
        "external_dataset_used": False,
        "threshold": 0.50,
        "categories": ["URL variations", "obfuscated wording", "spacing", "Unicode", "digits/currency", "short messages", "long messages", "common legitimate messages"],
        "baseline": baseline_rows,
        "candidate": candidate_rows,
    }
    OUTPUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
