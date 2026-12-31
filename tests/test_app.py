"""Unit and integration tests for the SafeGuard AI Flask backend."""

from __future__ import annotations

import json
import multiprocessing
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from app import (
    DEFAULT_RATE_LIMIT_MAX_REQUESTS,
    DEFAULT_RATE_LIMIT_WINDOW_SECONDS,
    MAX_TEXT_LENGTH,
    ModelLoadError,
    RateLimitStorageError,
    SlidingWindowRateLimiter,
    SQLiteSlidingWindowRateLimiter,
    create_app,
)


class _FailingPipeline:
    classes_ = ["ham", "spam"]

    def predict(self, _texts):
        raise RuntimeError("sensitive internal path C:/secret/model.joblib")


def _sqlite_rate_limit_worker(database_path: str, request_count: int, result_queue) -> None:
    """Exercise one app worker process against a shared SQLite limiter."""
    worker_app = create_app(
        rate_limit_max_requests=15,
        rate_limit_window_seconds=60,
        rate_limit_db_path=Path(database_path),
    )
    statuses = []
    retry_after = []
    with worker_app.test_client() as client:
        for _ in range(request_count):
            response = client.post(
                "/predict",
                json={"text": "Concurrent requests shared across worker processes."},
                environ_base={"REMOTE_ADDR": "203.0.113.77"},
            )
            statuses.append(response.status_code)
            if response.status_code == 429:
                retry_after.append(response.headers.get("Retry-After"))
    result_queue.put((statuses, retry_after))


class TestBackendApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()

    def test_index_serves_html(self) -> None:
        with self.client.get("/") as res:
            self.assertEqual(res.status_code, 200)
            self.assertIn(b"SafeGuard", res.data)
            self.assertEqual(res.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertEqual(res.headers.get("X-Frame-Options"), "DENY")

    def test_repo_files_are_not_exposed_as_static_assets(self) -> None:
        for path in (
            "/app.py",
            "/spam.csv",
            "/models/spam_classifier.joblib",
            "/models/model_metadata.json",
            "/./app.py",
            "/./spam.csv",
            "/static/app.py",
        ):
            res = self.client.get(path)
            self.assertEqual(res.status_code, 404, f"Expected 404 for {path}")
            self.assertTrue(res.is_json)

    def test_health_endpoint_ok_without_paths(self) -> None:
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["model_loaded"])
        self.assertTrue(data["integrity_verified"])
        self.assertIn("model_name", data)
        self.assertNotIn("C:\\", res.get_data(as_text=True))
        self.assertNotIn(".joblib", res.get_data(as_text=True))
        self.assertEqual(res.headers.get("Cache-Control"), "no-store")

    def test_cors_restricts_unlisted_origin(self) -> None:
        res = self.client.post(
            "/predict",
            json={"text": "Hello team, meeting tomorrow at 10am."},
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertIsNone(res.headers.get("Access-Control-Allow-Origin"))

        allowed = self.client.post(
            "/predict",
            json={"text": "Hello team, meeting tomorrow at 10am."},
            headers={"Origin": "http://localhost:5000"},
        )
        self.assertEqual(
            allowed.headers.get("Access-Control-Allow-Origin"),
            "http://localhost:5000",
        )

    def test_predict_spam_success(self) -> None:
        res = self.client.post(
            "/predict",
            json={
                "text": (
                    "CONGRATULATIONS! You have won a FREE £1000 prize! "
                    "Claim urgently by calling 0800-123-4567 now!"
                )
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["label"], "spam")
        self.assertIn("confidence", data)
        self.assertIn("spam_prob", data)
        self.assertIn("ham_prob", data)
        self.assertIn("note", data)
        self.assertNotIn("certainty guaranteed", data["note"].lower())
        self.assertGreater(data["spam_prob"], data["ham_prob"])
        self.assertEqual(data["confidence"], data["spam_prob"])

    def test_predict_ham_success(self) -> None:
        res = self.client.post(
            "/predict",
            json={
                "text": "Hi, are we still meeting tomorrow at 3pm to review the report?"
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["label"], "ham")
        self.assertGreater(data["ham_prob"], data["spam_prob"])
        self.assertEqual(data["confidence"], data["ham_prob"])

    def test_predict_accepts_unicode_and_exact_text_length_limit(self) -> None:
        prefix = "Caf\u00e9 \U0001f4ac "
        text = prefix + ("a" * (MAX_TEXT_LENGTH - len(prefix)))
        res = self.client.post("/predict", json={"text": text})

        self.assertEqual(len(text), MAX_TEXT_LENGTH)
        self.assertEqual(res.status_code, 200)
        self.assertIn(res.get_json()["label"], {"ham", "spam"})

    def test_predict_empty_and_whitespace_text(self) -> None:
        for bad_text in ("", "   \t\n  "):
            res = self.client.post("/predict", json={"text": bad_text})
            self.assertEqual(res.status_code, 400)
            self.assertEqual(res.get_json(), {"error": "Empty text."})

    def test_predict_missing_text_field(self) -> None:
        res = self.client.post("/predict", json={"message": "hello"})
        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.get_json(), {"error": "No text provided."})

    def test_predict_non_string_text_field(self) -> None:
        for bad_val in (None, 123, True, ["hello"], {"nested": "text"}):
            res = self.client.post("/predict", json={"text": bad_val})
            self.assertEqual(res.status_code, 400)
            self.assertEqual(res.get_json(), {"error": "Text must be a string."})

    def test_predict_non_object_json_payload(self) -> None:
        for payload in (["text"], "just a string", 42):
            res = self.client.post(
                "/predict",
                data=json.dumps(payload),
                content_type="application/json",
            )
            self.assertEqual(res.status_code, 400)
            self.assertEqual(res.get_json(), {"error": "JSON payload must be an object."})

    def test_predict_invalid_json_and_wrong_content_type(self) -> None:
        bad_json = self.client.post(
            "/predict",
            data="{not valid json",
            content_type="application/json",
        )
        self.assertEqual(bad_json.status_code, 400)
        self.assertEqual(bad_json.get_json(), {"error": "Malformed JSON payload."})

        wrong_ct = self.client.post(
            "/predict",
            data="text=hello",
            content_type="text/plain",
        )
        self.assertEqual(wrong_ct.status_code, 415)
        self.assertTrue(wrong_ct.is_json)

    def test_predict_extremely_long_input(self) -> None:
        too_long = "a" * (MAX_TEXT_LENGTH + 1)
        res = self.client.post("/predict", json={"text": too_long})
        self.assertEqual(res.status_code, 400)
        self.assertIn("maximum length", res.get_json()["error"].lower())

        huge_body = "x" * (70 * 1024)
        res_413 = self.client.post(
            "/predict",
            data=huge_body,
            content_type="application/json",
        )
        self.assertEqual(res_413.status_code, 413)
        self.assertTrue(res_413.is_json)

    def test_predict_internal_model_error_hides_sensitive_details(self) -> None:
        original = self.app.config["MODEL_PIPELINE"]
        self.app.config["MODEL_PIPELINE"] = _FailingPipeline()
        try:
            with self.assertLogs("safeguard_ai", level="ERROR"):
                res = self.client.post("/predict", json={"text": "test message"})
        finally:
            self.app.config["MODEL_PIPELINE"] = original

        self.assertEqual(res.status_code, 500)
        body = res.get_json()
        self.assertEqual(body, {"error": "Prediction failed due to an internal error."})
        raw = res.get_data(as_text=True)
        self.assertNotIn("Traceback", raw)
        self.assertNotIn("secret", raw)
        self.assertNotIn("joblib", raw)

    def test_startup_fails_safely_on_missing_or_corrupt_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            missing_model = tmp / "missing.joblib"
            missing_meta = tmp / "missing.json"

            with self.assertRaisesRegex(ModelLoadError, "metadata file is missing"):
                create_app(model_path=missing_model, metadata_path=missing_meta)

            meta_path = tmp / "model_metadata.json"
            meta_path.write_text(
                json.dumps(
                    {
                        "selected_model": {
                            "name": "test_model",
                            "artifact_sha256": "0" * 64,
                        }
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ModelLoadError, "artifact file is missing"):
                create_app(model_path=missing_model, metadata_path=meta_path)

            bad_model = tmp / "bad.joblib"
            bad_model.write_bytes(b"corrupted bytes")
            with self.assertRaisesRegex(ModelLoadError, "integrity check"):
                create_app(model_path=bad_model, metadata_path=meta_path)

            # Corrupt joblib file that passes SHA-256 must still raise ModelLoadError.
            import hashlib

            digest = hashlib.sha256(b"corrupted bytes").hexdigest()
            meta_path.write_text(
                json.dumps(
                    {
                        "selected_model": {
                            "name": "test_model",
                            "artifact_sha256": digest,
                        }
                    }
                ),
                encoding="utf-8",
            )
            with patch("app.joblib.load", side_effect=OSError("bad pickle")):
                with self.assertRaisesRegex(ModelLoadError, "failed to deserialize"):
                    create_app(model_path=bad_model, metadata_path=meta_path)

    def test_startup_rejects_model_metadata_configuration_mismatch(self) -> None:
        from app import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH

        metadata = json.loads(DEFAULT_METADATA_PATH.read_text(encoding="utf-8"))
        metadata["selected_model"]["classifier_params"]["alpha"] = 0.3
        with tempfile.TemporaryDirectory() as tmp_dir:
            meta_path = Path(tmp_dir) / "metadata.json"
            meta_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ModelLoadError, "alpha.*does not match metadata"):
                create_app(model_path=DEFAULT_MODEL_PATH, metadata_path=meta_path)

    def test_startup_rejects_non_object_parameter_metadata(self) -> None:
        from app import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH

        for key, invalid_value in (("tfidf_params", None), ("classifier_params", [])):
            with self.subTest(key=key):
                metadata = json.loads(DEFAULT_METADATA_PATH.read_text(encoding="utf-8"))
                metadata["selected_model"][key] = invalid_value
                with tempfile.TemporaryDirectory() as tmp_dir:
                    meta_path = Path(tmp_dir) / "metadata.json"
                    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
                    with self.assertRaisesRegex(ModelLoadError, "invalid .*_params"):
                        create_app(model_path=DEFAULT_MODEL_PATH, metadata_path=meta_path)


    def test_startup_rejects_classifier_class_metadata_mismatch(self) -> None:
        from app import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH

        metadata = json.loads(DEFAULT_METADATA_PATH.read_text(encoding="utf-8"))
        metadata["selected_model"]["classifier_class"] = "sklearn.naive_bayes.ComplementNB"
        with tempfile.TemporaryDirectory() as tmp_dir:
            meta_path = Path(tmp_dir) / "metadata.json"
            meta_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ModelLoadError, "classifier class does not match metadata"):
                create_app(model_path=DEFAULT_MODEL_PATH, metadata_path=meta_path)

    def test_startup_accepts_promoted_classifier_class(self) -> None:
        accepted_app = create_app()
        self.assertEqual(
            accepted_app.config["MODEL_INFO"]["classifier_class"],
            "sklearn.naive_bayes.MultinomialNB",
        )

class TestRateLimiting(unittest.TestCase):
    def test_sqlite_limit_is_shared_across_workers_and_survives_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "shared-rate-limit.sqlite3"
            context = multiprocessing.get_context("spawn")
            result_queue = context.Queue()
            workers = [
                context.Process(
                    target=_sqlite_rate_limit_worker,
                    args=(str(db_path), 10, result_queue),
                )
                for _ in range(2)
            ]
            for worker in workers:
                worker.start()

            results = [result_queue.get(timeout=60) for _ in workers]
            for worker in workers:
                worker.join(timeout=60)
                self.assertEqual(worker.exitcode, 0)

            statuses = [status for worker_statuses, _ in results for status in worker_statuses]
            retry_values = [value for _, worker_retries in results for value in worker_retries]
            self.assertEqual(statuses.count(200), 15)
            self.assertEqual(statuses.count(429), 5)
            self.assertEqual(len(retry_values), 5)
            self.assertTrue(
                all(value is not None and 1 <= int(value) <= 60 for value in retry_values)
            )

            # A newly created app in the parent process sees state left by both
            # exited workers, which exercises persistence across process restart.
            restarted_app = create_app(
                rate_limit_max_requests=15,
                rate_limit_window_seconds=60,
                rate_limit_db_path=db_path,
            )
            with restarted_app.test_client() as client:
                response = client.post(
                    "/predict",
                    json={"text": "Request after worker restart."},
                    environ_base={"REMOTE_ADDR": "203.0.113.77"},
                )
            self.assertEqual(response.status_code, 429)
            retry_after = int(response.headers["Retry-After"])
            self.assertGreaterEqual(retry_after, 1)
            self.assertLessEqual(retry_after, 60)
            self.assertEqual(response.get_json()["retry_after_seconds"], retry_after)

    def test_sqlite_expired_entries_leave_the_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            limiter = SQLiteSlidingWindowRateLimiter(
                Path(tmp_dir) / "expiry.sqlite3", max_requests=1, window_seconds=5
            )
            allowed, retry = limiter.allow("192.0.2.10")
            self.assertTrue(allowed)
            self.assertEqual(retry, 0)
            now = __import__("time").time()
            with patch("app.time.time", return_value=now + 6):
                allowed_after_window, retry_after_window = limiter.allow("192.0.2.10")
            self.assertTrue(allowed_after_window)
            self.assertEqual(retry_after_window, 0)

    def test_sqlite_unavailable_storage_fails_closed_without_leaking_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "rate-limit.sqlite3"
            limited_app = create_app(
                rate_limit_max_requests=2,
                rate_limit_window_seconds=60,
                rate_limit_db_path=db_path,
            )
            db_path.unlink()
            db_path.mkdir()

            with self.assertLogs("safeguard_ai", level="ERROR"):
                with limited_app.test_client() as client:
                    response = client.post(
                        "/predict",
                        json={"text": "Fail closed if limiter storage disappears."},
                    )

            self.assertEqual(response.status_code, 503)
            self.assertEqual(
                response.get_json(),
                {"error": "Rate limiting is temporarily unavailable."},
            )
            self.assertNotIn(tmp_dir, response.get_data(as_text=True))

    def test_sqlite_startup_rejects_unavailable_database_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            database_path_is_directory = Path(tmp_dir) / "not-a-database-file"
            database_path_is_directory.mkdir()
            with self.assertRaisesRegex(RateLimitStorageError, "storage is unavailable"):
                create_app(rate_limit_db_path=database_path_is_directory)

    def test_sqlite_rate_limit_path_can_be_configured_by_environment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "environment.sqlite3"
            with patch.dict(
                "os.environ",
                {"RATE_LIMIT_DB_PATH": str(db_path)},
                clear=False,
            ):
                configured_app = create_app()
            self.assertEqual(configured_app.config["RATE_LIMIT_STORAGE"], "sqlite")
            self.assertIsInstance(
                configured_app.config["RATE_LIMITER"], SQLiteSlidingWindowRateLimiter
            )

    def test_concurrent_prediction_requests_are_successful(self) -> None:
        concurrent_app = create_app(
            rate_limit_max_requests=200,
            rate_limit_window_seconds=60,
        )

        def submit(index: int) -> int:
            with concurrent_app.test_client() as client:
                response = client.post(
                    "/predict",
                    json={"text": f"Unicode check: café message {index} ☕"},
                    environ_base={"REMOTE_ADDR": f"192.0.2.{index % 200 + 1}"},
                )
                return response.status_code

        with ThreadPoolExecutor(max_workers=16) as pool:
            statuses = list(pool.map(submit, range(64)))

        self.assertEqual(statuses, [200] * 64)

    def test_concurrent_requests_enforce_shared_client_rate_limit(self) -> None:
        limited_app = create_app(rate_limit_max_requests=10, rate_limit_window_seconds=60)

        def submit(_index: int) -> int:
            with limited_app.test_client() as client:
                response = client.post(
                    "/predict",
                    json={"text": "A concurrent rate limit check."},
                    environ_base={"REMOTE_ADDR": "203.0.113.9"},
                )
                return response.status_code

        with ThreadPoolExecutor(max_workers=16) as pool:
            statuses = list(pool.map(submit, range(64)))

        self.assertEqual(statuses.count(200), 10)
        self.assertEqual(statuses.count(429), 54)

    def test_predict_enforces_limit_per_client_and_keeps_health_open(self) -> None:
        limited_app = create_app(rate_limit_max_requests=2, rate_limit_window_seconds=60)
        limited_app.config["TESTING"] = True
        client = limited_app.test_client()

        client_a = {"REMOTE_ADDR": "10.0.0.1"}
        client_b = {"REMOTE_ADDR": "10.0.0.2"}
        payload = {"text": "Hi, are we meeting at 3pm?"}

        r1 = client.post("/predict", json=payload, environ_base=client_a)
        r2 = client.post("/predict", json=payload, environ_base=client_a)
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)

        blocked = client.post("/predict", json=payload, environ_base=client_a)
        self.assertEqual(blocked.status_code, 429)
        self.assertTrue(blocked.is_json)
        data = blocked.get_json()
        self.assertIn("error", data)
        self.assertIn("retry_after_seconds", data)
        self.assertGreaterEqual(data["retry_after_seconds"], 1)
        self.assertEqual(blocked.headers.get("Retry-After"), str(data["retry_after_seconds"]))

        # Separate client must not share client_a's exhausted quota.
        other_client = client.post("/predict", json=payload, environ_base=client_b)
        self.assertEqual(other_client.status_code, 200)

        # /health must remain unaffected even after /predict is rate-limited.
        health = client.get("/health", environ_base=client_a)
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.get_json()["status"], "ok")

    def test_invalid_and_missing_rate_limit_config(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowRateLimiter(max_requests=0, window_seconds=60)
        with self.assertRaises(ValueError):
            SlidingWindowRateLimiter(max_requests=5, window_seconds=-1)
        with self.assertRaises(ValueError):
            SlidingWindowRateLimiter(max_requests=True, window_seconds=60)

        with patch.dict(
            "os.environ",
            {"RATE_LIMIT_MAX_REQUESTS": "not-a-number", "RATE_LIMIT_WINDOW_SECONDS": "-5"},
            clear=False,
        ):
            with self.assertLogs("safeguard_ai", level="WARNING"):
                fallback_app = create_app()
            limiter = fallback_app.config["RATE_LIMITER"]
            self.assertEqual(limiter.max_requests, DEFAULT_RATE_LIMIT_MAX_REQUESTS)
            self.assertEqual(limiter.window_seconds, DEFAULT_RATE_LIMIT_WINDOW_SECONDS)

        with patch.dict("os.environ", {}, clear=False):
            import os

            os.environ.pop("RATE_LIMIT_MAX_REQUESTS", None)
            os.environ.pop("RATE_LIMIT_WINDOW_SECONDS", None)
            default_app = create_app()
            limiter = default_app.config["RATE_LIMITER"]
            self.assertEqual(limiter.max_requests, DEFAULT_RATE_LIMIT_MAX_REQUESTS)
            self.assertEqual(limiter.window_seconds, DEFAULT_RATE_LIMIT_WINDOW_SECONDS)


if __name__ == "__main__":
    unittest.main()
