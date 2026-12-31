"""Focused unit and integration tests for dataset cleaning and ML pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import pandas as pd

from ml_utils import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    compute_sha256,
    deduplicate_dataset,
    load_dataset,
    normalize_text,
    verify_no_split_leakage,
)

from train_model import main as training_main, train as train_approved

class TestApprovedTrainingEntrypoints(unittest.TestCase):
    def test_train_wrapper_delegates_to_candidate_promoter(self) -> None:
        with patch("train_model.promote_approved_candidate", return_value={"ok": True}) as promote:
            result = train_approved(force=True)

        self.assertEqual(result, {"ok": True})
        self.assertTrue(promote.call_args.kwargs["force"])

    def test_cli_uses_approved_training_wrapper(self) -> None:
        with patch("train_model.promote_approved_candidate", return_value={"ok": True}) as promote:
            result = training_main(["--force"])

        self.assertEqual(result, {"ok": True})
        self.assertTrue(promote.call_args.kwargs["force"])

class TestDatasetReconstruction(unittest.TestCase):
    def _write_temp_csv(self, content: str) -> Path:
        tmp = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="latin-1",
            suffix=".csv",
            delete=False,
            newline="",
        )
        tmp.write(content)
        tmp.close()
        path = Path(tmp.name)
        self.addCleanup(lambda: path.unlink(missing_ok=True))
        return path

    def test_reconstructs_malformed_extra_columns_without_data_loss(self) -> None:
        csv_text = (
            "v1,v2,,,\n"
            'spam,"Win a FREE ringtone, reply MIX", PO Box 5249, MK17 92H,\n'
            'ham,"Hello, world",,,\n'
            'ham,"Part A"," Part B",""," Part D"\n'
        )
        path = self._write_temp_csv(csv_text)
        df, stats = load_dataset(path)

        self.assertEqual(stats["raw_rows"], 3)
        self.assertEqual(stats["loaded_rows"], 3)
        self.assertEqual(stats["malformed_reconstructed_rows"], 2)
        self.assertEqual(stats["dropped_invalid_rows"], 0)
        self.assertEqual(
            df.iloc[0]["text"],
            "Win a FREE ringtone, reply MIX, PO Box 5249, MK17 92H",
        )
        self.assertEqual(df.iloc[0]["label"], "spam")
        self.assertEqual(df.iloc[1]["text"], "Hello, world")
        self.assertEqual(df.iloc[2]["text"], "Part A, Part B,, Part D")

    def test_rejects_unexpected_labels(self) -> None:
        csv_text = (
            "v1,v2,,,\n"
            'ham,"Valid message",,,\n'
            'phishing,"Unexpected label message",,,\n'
        )
        path = self._write_temp_csv(csv_text)
        with self.assertRaisesRegex(ValueError, "unexpected labels"):
            load_dataset(path)

    def test_drops_and_counts_invalid_or_blank_rows(self) -> None:
        csv_text = (
            "v1,v2,,,\n"
            'ham,"Valid message",,,\n'
            ',Missing label,,,\n'
            'spam,   ,,,\n'
            'only_one_column\n'
        )
        path = self._write_temp_csv(csv_text)
        df, stats = load_dataset(path)

        self.assertEqual(stats["raw_rows"], 4)
        self.assertEqual(stats["loaded_rows"], 1)
        self.assertEqual(stats["dropped_invalid_rows"], 3)
        self.assertEqual(df.iloc[0]["text"], "Valid message")

    def test_reconstructs_malformed_rows_in_synthetic_fixture(self) -> None:
        rows = ["v1,v2,,,"]
        rows.extend(
            f'{"spam" if index % 2 else "ham"},"Synthetic message {index}", PO Box {index}, MK17 {index:03d},'
            for index in range(50)
        )
        rows.append('ham,"Simple synthetic message",,,')
        path = self._write_temp_csv("\n".join(rows) + "\n")

        df, stats = load_dataset(path)

        self.assertEqual(stats["raw_rows"], 51)
        self.assertEqual(stats["loaded_rows"], 51)
        self.assertEqual(stats["malformed_reconstructed_rows"], 50)
        self.assertEqual(stats["dropped_invalid_rows"], 0)
        self.assertEqual(stats["original_label_counts"], {"ham": 26, "spam": 25})
        self.assertEqual(
            df.iloc[0]["text"],
            "Synthetic message 0, PO Box 0, MK17 000",
        )


class TestDuplicateHandling(unittest.TestCase):
    def test_normalize_text_collapses_whitespace_and_casefolds(self) -> None:
        self.assertEqual(
            normalize_text("  Hello\t\n  WORLD!!  "),
            "hello world!!",
        )
        # Distinct numbers/punctuation must remain distinct.
        self.assertNotEqual(normalize_text("Call 123"), normalize_text("Call 456"))

    def test_removes_exact_and_normalized_duplicates(self) -> None:
        df = pd.DataFrame(
            [
                ("ham", "Sorry, I'll call later"),
                ("ham", "Sorry, I'll call later"),
                ("ham", "  sorry,\tI'll   CALL later\n"),
                ("spam", "Free prize now!"),
            ],
            columns=["label", "text"],
        )
        cleaned, stats = deduplicate_dataset(df)

        self.assertEqual(len(cleaned), 2)
        self.assertEqual(stats["rows_before_dedup"], 4)
        self.assertEqual(stats["rows_after_dedup"], 2)
        self.assertEqual(stats["conflicting_label_groups"], 0)
        self.assertEqual(stats["normalized_duplicates_removed"], 2)
        # Keeps first occurrence's original text.
        self.assertEqual(cleaned.iloc[0]["text"], "Sorry, I'll call later")

    def test_drops_conflicting_label_groups(self) -> None:
        df = pd.DataFrame(
            [
                ("ham", "Call me now"),
                ("spam", "call   me NOW"),
                ("ham", "Meeting at 2pm"),
                ("spam", "Win cash prize"),
            ],
            columns=["label", "text"],
        )
        cleaned, stats = deduplicate_dataset(df)

        self.assertEqual(stats["conflicting_label_groups"], 1)
        self.assertEqual(stats["conflicting_label_rows_dropped"], 2)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(list(cleaned["text"]), ["Meeting at 2pm", "Win cash prize"])


class TestSyntheticLeakageAndSavedPipeline(unittest.TestCase):
    def test_synthetic_normalized_duplicate_and_partition_overlap_detection(self) -> None:
        synthetic = pd.DataFrame(
            [
                ("ham", "Hello friend"),
                ("ham", "  HELLO\tfriend  "),
                ("ham", "Train only"),
                ("spam", "Synthetic prize"),
            ],
            columns=["label", "text"],
        )
        deduplicated, stats = deduplicate_dataset(synthetic)

        self.assertEqual(stats["normalized_duplicates_removed"], 1)
        self.assertEqual(len(deduplicated), 3)
        self.assertEqual(deduplicated["text"].map(normalize_text).nunique(), 3)

        # Explicit synthetic partitions verify that spacing/case variants are
        # detected as normalized overlap without touching the project split.
        synthetic_train = pd.Series(["Hello friend", "Train only"])
        synthetic_test = pd.Series(["  HELLO\tFRIEND  ", "Test only"])
        leakage = verify_no_split_leakage(synthetic_train, synthetic_test)

        self.assertEqual(leakage["exact_overlap_count"], 0)
        self.assertEqual(leakage["normalized_overlap_count"], 1)

    def test_saved_pipeline_loads_matches_metadata_and_predicts(self) -> None:
        self.assertTrue(DEFAULT_MODEL_PATH.exists(), "Run train_model.py before testing artifacts.")
        self.assertTrue(DEFAULT_METADATA_PATH.exists(), "Missing models/model_metadata.json.")

        metadata = json.loads(DEFAULT_METADATA_PATH.read_text(encoding="utf-8"))
        self.assertEqual(
            compute_sha256(DEFAULT_MODEL_PATH),
            metadata["selected_model"]["artifact_sha256"],
        )
        self.assertEqual(metadata["selected_model"]["name"], "mnb_a0.2_charwb_3_5")
        self.assertEqual(metadata["decision_threshold"], 0.50)
        self.assertEqual(metadata["selected_model"]["tfidf_params"]["analyzer"], "char_wb")
        self.assertEqual(metadata["selected_model"]["classifier_params"]["alpha"], 0.2)
        self.assertEqual(metadata["split"]["leakage_check"]["normalized_overlap_count"], 0)

        pipeline = joblib.load(DEFAULT_MODEL_PATH)
        texts = [
            "URGENT! You have won a FREE prize of £1000. Call now to claim!",
            "Hey, please send me the updated notes after lunch.",
        ]
        preds = pipeline.predict(texts)
        probas = pipeline.predict_proba(texts)

        self.assertEqual(len(preds), 2)
        self.assertTrue(all(p in {"ham", "spam"} for p in preds))
        self.assertEqual(preds[0], "spam")
        self.assertEqual(preds[1], "ham")
        for row in probas:
            self.assertAlmostEqual(float(sum(row)), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
