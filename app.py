"""SafeGuard AI Flask backend serving the verified joblib ML pipeline."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sqlite3
import sys
import threading
import time
import webbrowser
from collections import deque
from pathlib import Path
from typing import Any

import joblib
from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS
from sklearn.pipeline import Pipeline
from werkzeug.exceptions import HTTPException

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "spam_classifier.joblib"
DEFAULT_METADATA_PATH = MODELS_DIR / "model_metadata.json"

MAX_CONTENT_LENGTH = 64 * 1024  # 64 KiB HTTP request body limit
MAX_TEXT_LENGTH = 10_000  # Maximum accepted characters in request['text']
DEFAULT_ALLOWED_ORIGINS = ("http://localhost:5000", "http://127.0.0.1:5000")
DEFAULT_RATE_LIMIT_MAX_REQUESTS = 30
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60
REQUIRED_CLASSES = ("ham", "spam")
PROBABILITY_NOTE = (
    "Scores are estimated class probabilities from the model, not absolute certainty."
)

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("safeguard_ai")


class ModelLoadError(RuntimeError):
    """Raised when the verified model artifact or metadata cannot be loaded."""


class RateLimitStorageError(RuntimeError):
    """Raised when configured shared rate-limit storage is unavailable."""


class SlidingWindowRateLimiter:
    """Lightweight, thread-safe in-memory sliding-window rate limiter per client.

    Note: State is kept in process memory only. Limits reset on server restart
    and are not shared across multiple worker processes.
    """

    def __init__(self, max_requests: int, window_seconds: int) -> None:
        if not isinstance(max_requests, int) or isinstance(max_requests, bool) or max_requests <= 0:
            raise ValueError("max_requests must be a positive integer.")
        if not isinstance(window_seconds, int) or isinstance(window_seconds, bool) or window_seconds <= 0:
            raise ValueError("window_seconds must be a positive integer.")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def allow(self, client_key: str) -> tuple[bool, int]:
        """Record a request if within limit.

        Returns ``(allowed, retry_after_seconds)``.
        """
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits.get(client_key)
            if bucket is None:
                bucket = deque()
                self._hits[client_key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, math.ceil(self.window_seconds - (now - bucket[0])))
                return False, retry_after

            bucket.append(now)

            # Periodically prune idle client buckets to bound memory usage.
            if len(self._hits) > 1024:
                stale_keys = [
                    key for key, timestamps in self._hits.items()
                    if not timestamps or timestamps[-1] <= cutoff
                ]
                for key in stale_keys:
                    del self._hits[key]

            return True, 0


class SQLiteSlidingWindowRateLimiter:
    """Atomic sliding-window limiter shared by same-host worker processes.

    The database must be on a local filesystem shared by all workers on one
    host. Request keys are hashed before persistence; message text is never
    stored. Expired entries are removed on access and during periodic sweeps.
    """

    def __init__(self, database_path: Path, max_requests: int, window_seconds: int) -> None:
        # Reuse the in-memory implementation's positive-integer validation.
        SlidingWindowRateLimiter(max_requests=max_requests, window_seconds=window_seconds)
        self.database_path = Path(database_path).expanduser().resolve()
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._cleanup_lock = threading.Lock()
        self._calls_since_sweep = 0
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database_path, timeout=5.0)

    def _initialize(self) -> None:
        connection: sqlite3.Connection | None = None
        try:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            connection = self._connect()
            connection.execute(
                """CREATE TABLE IF NOT EXISTS rate_limit_hits (
                    client_key_hash TEXT NOT NULL,
                    hit_time REAL NOT NULL
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_rate_limit_client_time "
                "ON rate_limit_hits (client_key_hash, hit_time)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_rate_limit_hit_time "
                "ON rate_limit_hits (hit_time)"
            )
            connection.execute(
                "DELETE FROM rate_limit_hits WHERE hit_time <= ?",
                (time.time() - self.window_seconds,),
            )
            connection.commit()
        except (OSError, sqlite3.Error) as exc:
            if connection is not None:
                connection.rollback()
            raise RateLimitStorageError("Shared rate-limit storage is unavailable.") from exc
        finally:
            if connection is not None:
                connection.close()

    def _needs_sweep(self) -> bool:
        with self._cleanup_lock:
            self._calls_since_sweep += 1
            if self._calls_since_sweep >= 128:
                self._calls_since_sweep = 0
                return True
            return False

    def allow(self, client_key: str) -> tuple[bool, int]:
        """Atomically check and record a request across all database-sharing workers."""
        key_hash = hashlib.sha256(client_key.encode("utf-8", errors="replace")).hexdigest()
        now = time.time()
        cutoff = now - self.window_seconds
        connection: sqlite3.Connection | None = None
        try:
            connection = self._connect()
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "DELETE FROM rate_limit_hits WHERE client_key_hash = ? AND hit_time <= ?",
                (key_hash, cutoff),
            )
            if self._needs_sweep():
                connection.execute(
                    "DELETE FROM rate_limit_hits WHERE hit_time <= ?", (cutoff,)
                )
            row = connection.execute(
                "SELECT COUNT(*), MIN(hit_time) FROM rate_limit_hits "
                "WHERE client_key_hash = ? AND hit_time > ?",
                (key_hash, cutoff),
            ).fetchone()
            hit_count = int(row[0])
            oldest_hit = float(row[1]) if row[1] is not None else now
            if hit_count >= self.max_requests:
                retry_after = max(
                    1, math.ceil(self.window_seconds - (now - oldest_hit))
                )
                connection.commit()
                return False, retry_after

            connection.execute(
                "INSERT INTO rate_limit_hits (client_key_hash, hit_time) VALUES (?, ?)",
                (key_hash, now),
            )
            connection.commit()
            return True, 0
        except (OSError, sqlite3.Error) as exc:
            if connection is not None:
                try:
                    connection.rollback()
                except sqlite3.Error:
                    pass
            raise RateLimitStorageError("Shared rate-limit storage is unavailable.") from exc
        finally:
            if connection is not None:
                connection.close()


def _parse_positive_int_env(var_name: str, default: int) -> int:
    raw = os.environ.get(var_name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning("Invalid %s=%r; falling back to default %d", var_name, raw, default)
        return default
    if value <= 0:
        logger.warning("Non-positive %s=%d; falling back to default %d", var_name, value, default)
        return default
    return value


def _compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_allowed_origins() -> list[str]:
    raw = os.environ.get("ALLOWED_ORIGINS", "")
    if not raw.strip():
        return list(DEFAULT_ALLOWED_ORIGINS)
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or list(DEFAULT_ALLOWED_ORIGINS)


def load_verified_pipeline(
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> tuple[Pipeline, dict[str, Any]]:
    """Load the joblib sklearn Pipeline after verifying metadata and SHA-256."""
    if not metadata_path.is_file():
        raise ModelLoadError("Model metadata file is missing.")
    if not model_path.is_file():
        raise ModelLoadError("Model artifact file is missing.")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelLoadError("Model metadata file could not be parsed.") from exc

    if not isinstance(metadata, dict):
        raise ModelLoadError("Model metadata must be a JSON object.")

    selected = metadata.get("selected_model")
    if not isinstance(selected, dict):
        raise ModelLoadError("Model metadata is missing 'selected_model' section.")

    expected_sha256 = selected.get("artifact_sha256")
    if not isinstance(expected_sha256, str) or not expected_sha256.strip():
        raise ModelLoadError("Model metadata is missing a valid 'artifact_sha256'.")

    try:
        actual_sha256 = _compute_sha256(model_path)
    except OSError as exc:
        raise ModelLoadError("Model artifact could not be read.") from exc

    if actual_sha256 != expected_sha256:
        raise ModelLoadError("Model artifact integrity check (SHA-256) failed.")
    expected_bytes = selected.get("artifact_bytes")
    if expected_bytes is not None:
        if (
            not isinstance(expected_bytes, int)
            or isinstance(expected_bytes, bool)
            or expected_bytes <= 0
        ):
            raise ModelLoadError("Model metadata contains an invalid 'artifact_bytes'.")
        try:
            actual_bytes = model_path.stat().st_size
        except OSError as exc:
            raise ModelLoadError("Model artifact could not be read.") from exc
        if expected_bytes != actual_bytes:
            raise ModelLoadError("Model artifact size does not match metadata.")

    try:
        pipeline = joblib.load(model_path)
    except Exception as exc:
        raise ModelLoadError("Model artifact failed to deserialize.") from exc

    if not isinstance(pipeline, Pipeline):
        raise ModelLoadError("Loaded artifact is not a scikit-learn Pipeline.")
    if not callable(getattr(pipeline, "predict", None)):
        raise ModelLoadError("Loaded pipeline does not implement predict().")

    classes = getattr(pipeline, "classes_", None)
    if classes is None:
        raise ModelLoadError("Loaded pipeline does not expose classes_.")
    class_list = [str(c) for c in classes]
    if any(required not in class_list for required in REQUIRED_CLASSES):
        raise ModelLoadError("Loaded pipeline classes do not include 'ham' and 'spam'.")

    expected_classes = selected.get("classes")
    if expected_classes is not None and expected_classes != class_list:
        raise ModelLoadError("Model classes do not match metadata.")
    expected_steps = selected.get("pipeline_steps")
    actual_steps = [name for name, _ in pipeline.steps]
    if expected_steps is not None and expected_steps != actual_steps:
        raise ModelLoadError("Model pipeline steps do not match metadata.")
    if len(pipeline.steps) != 2 or pipeline.steps[0][0] != "tfidf":
        raise ModelLoadError("Model pipeline does not contain the expected TF-IDF step.")
    tfidf = pipeline.named_steps["tfidf"]
    classifier = pipeline.steps[-1][1]
    expected_classifier_class = selected.get("classifier_class")
    actual_classifier_class = f"{type(classifier).__module__}.{type(classifier).__name__}"
    if (
        not isinstance(expected_classifier_class, str)
        or actual_classifier_class != expected_classifier_class
    ):
        raise ModelLoadError("Model classifier class does not match metadata.")
    expected_tfidf = selected.get("tfidf_params", {})
    if not isinstance(expected_tfidf, dict):
        raise ModelLoadError("Model metadata contains invalid 'tfidf_params'.")
    for key in ("analyzer", "ngram_range", "max_features"):
        if key in expected_tfidf:
            actual_value = tfidf.get_params().get(key)
            expected_value = expected_tfidf[key]
            if isinstance(actual_value, tuple):
                actual_value = list(actual_value)
            if actual_value != expected_value:
                raise ModelLoadError(f"Model TF-IDF parameter '{key}' does not match metadata.")
    expected_classifier = selected.get("classifier_params", {})
    if not isinstance(expected_classifier, dict):
        raise ModelLoadError("Model metadata contains invalid 'classifier_params'.")
    if "alpha" in expected_classifier:
        if getattr(classifier, "alpha", None) != expected_classifier["alpha"]:
            raise ModelLoadError("Model classifier parameter 'alpha' does not match metadata.")
    if metadata.get("decision_threshold") != 0.50:
        raise ModelLoadError("Model decision threshold is not the supported default of 0.50.")

    model_info = {
        "model_name": str(selected.get("name", "unknown")),
        "classifier_class": actual_classifier_class,
        "integrity_verified": True,
        "classes": class_list,
    }
    return pipeline, model_info


def create_app(
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    allowed_origins: list[str] | None = None,
    rate_limit_max_requests: int | None = None,
    rate_limit_window_seconds: int | None = None,
    rate_limit_db_path: Path | str | None = None,
) -> Flask:
    """Create and configure the Flask application with a verified model pipeline."""
    pipeline, model_info = load_verified_pipeline(
        model_path=Path(model_path),
        metadata_path=Path(metadata_path),
    )

    max_reqs = (
        rate_limit_max_requests
        if rate_limit_max_requests is not None
        else _parse_positive_int_env("RATE_LIMIT_MAX_REQUESTS", DEFAULT_RATE_LIMIT_MAX_REQUESTS)
    )
    window_secs = (
        rate_limit_window_seconds
        if rate_limit_window_seconds is not None
        else _parse_positive_int_env("RATE_LIMIT_WINDOW_SECONDS", DEFAULT_RATE_LIMIT_WINDOW_SECONDS)
    )
    if rate_limit_db_path is None:
        configured_db_path = os.environ.get("RATE_LIMIT_DB_PATH", "").strip()
        shared_db_path = Path(configured_db_path) if configured_db_path else None
    else:
        shared_db_path = Path(rate_limit_db_path)

    if shared_db_path is None:
        rate_limiter = SlidingWindowRateLimiter(
            max_requests=max_reqs, window_seconds=window_secs
        )
        rate_limit_storage = "memory"
    else:
        rate_limiter = SQLiteSlidingWindowRateLimiter(
            database_path=shared_db_path,
            max_requests=max_reqs,
            window_seconds=window_secs,
        )
        rate_limit_storage = "sqlite"

    # Disable implicit static folder so repository files are never served over HTTP.
    flask_app = Flask(__name__, static_folder=None)
    flask_app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
    flask_app.config["MODEL_PIPELINE"] = pipeline
    flask_app.config["MODEL_INFO"] = model_info
    flask_app.config["RATE_LIMITER"] = rate_limiter
    flask_app.config["RATE_LIMIT_STORAGE"] = rate_limit_storage

    origins = allowed_origins if allowed_origins is not None else _parse_allowed_origins()
    CORS(
        flask_app,
        resources={
            r"/predict": {"origins": origins, "methods": ["POST", "OPTIONS"]},
            r"/health": {"origins": origins, "methods": ["GET", "OPTIONS"]},
        },
        allow_headers=["Content-Type"],
        expose_headers=["Retry-After"],
    )

    @flask_app.after_request
    def apply_security_headers(response: Response) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        if request.path in ("/predict", "/health"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @flask_app.errorhandler(400)
    def handle_bad_request(_exc: HTTPException) -> tuple[Response, int]:
        return jsonify({"error": "Invalid request payload."}), 400

    @flask_app.errorhandler(404)
    def handle_not_found(_exc: HTTPException) -> tuple[Response, int]:
        return jsonify({"error": "Resource not found."}), 404

    @flask_app.errorhandler(405)
    def handle_method_not_allowed(_exc: HTTPException) -> tuple[Response, int]:
        return jsonify({"error": "Method not allowed."}), 405

    @flask_app.errorhandler(413)
    def handle_payload_too_large(_exc: HTTPException) -> tuple[Response, int]:
        return jsonify({"error": "Request payload is too large."}), 413

    @flask_app.errorhandler(415)
    def handle_unsupported_media_type(_exc: HTTPException) -> tuple[Response, int]:
        return jsonify({"error": "Content-Type must be application/json."}), 415

    @flask_app.errorhandler(429)
    def handle_too_many_requests(_exc: HTTPException) -> tuple[Response, int]:
        return (
            jsonify(
                {"error": "Rate limit exceeded. Please wait before submitting another request."}
            ),
            429,
        )

    @flask_app.errorhandler(500)
    def handle_internal_error(_exc: Exception) -> tuple[Response, int]:
        return jsonify({"error": "An internal server error occurred."}), 500

    @flask_app.route("/", methods=["GET"])
    def index() -> Response:
        return send_from_directory(BASE_DIR, "index.html")

    @flask_app.route("/health", methods=["GET"])
    def health() -> tuple[Response, int]:
        info = flask_app.config["MODEL_INFO"]
        return (
            jsonify(
                {
                    "status": "ok",
                    "model_loaded": True,
                    "model_name": info["model_name"],
                    "integrity_verified": info["integrity_verified"],
                }
            ),
            200,
        )

    @flask_app.route("/predict", methods=["POST"])
    def predict() -> tuple[Response, int]:
        client_key = request.remote_addr or "unknown"
        try:
            allowed, retry_after = flask_app.config["RATE_LIMITER"].allow(client_key)
        except RateLimitStorageError:
            # Fail closed to prevent a shared-store outage from bypassing limits.
            logger.error("Shared rate-limit storage unavailable; prediction request rejected")
            return (
                jsonify({"error": "Rate limiting is temporarily unavailable."}),
                503,
            )
        if not allowed:
            resp = jsonify(
                {
                    "error": (
                        "Rate limit exceeded. Please wait before submitting another request."
                    ),
                    "retry_after_seconds": retry_after,
                }
            )
            resp.headers["Retry-After"] = str(retry_after)
            return resp, 429

        if not request.is_json:
            return jsonify({"error": "Content-Type must be application/json."}), 415

        data = request.get_json(silent=True)
        if data is None:
            return jsonify({"error": "Malformed JSON payload."}), 400
        if not isinstance(data, dict):
            return jsonify({"error": "JSON payload must be an object."}), 400

        if "text" not in data:
            return jsonify({"error": "No text provided."}), 400

        raw_text = data["text"]
        if not isinstance(raw_text, str):
            return jsonify({"error": "Text must be a string."}), 400

        text = raw_text.strip()
        if not text:
            return jsonify({"error": "Empty text."}), 400

        if len(text) > MAX_TEXT_LENGTH:
            return (
                jsonify(
                    {
                        "error": (
                            f"Text exceeds maximum length of {MAX_TEXT_LENGTH} characters."
                        )
                    }
                ),
                400,
            )

        active_pipeline: Pipeline = flask_app.config["MODEL_PIPELINE"]
        try:
            prediction = str(active_pipeline.predict([text])[0])
            response_body: dict[str, Any] = {
                "label": prediction,
                "note": PROBABILITY_NOTE,
            }

            if callable(getattr(active_pipeline, "predict_proba", None)):
                proba = active_pipeline.predict_proba([text])[0]
                classes = [str(c) for c in active_pipeline.classes_]
                spam_idx = classes.index("spam")
                ham_idx = classes.index("ham")

                spam_prob = round(float(proba[spam_idx]) * 100.0, 1)
                ham_prob = round(float(proba[ham_idx]) * 100.0, 1)
                confidence = spam_prob if prediction == "spam" else ham_prob

                response_body.update(
                    {
                        "confidence": confidence,
                        "spam_prob": spam_prob,
                        "ham_prob": ham_prob,
                    }
                )
        except Exception:
            # Never log raw message contents or leak tracebacks/paths to callers.
            logger.exception("Prediction failed (text_length=%d)", len(text))
            return jsonify({"error": "Prediction failed due to an internal error."}), 500

        return jsonify(response_body), 200

    logger.info(
        "Initialized SafeGuard AI app (model=%s, integrity_verified=%s)",
        model_info["model_name"],
        model_info["integrity_verified"],
    )
    return flask_app


def open_browser() -> None:
    webbrowser.open("http://localhost:5000")


app = create_app()


if __name__ == "__main__":
    if os.environ.get("AUTO_OPEN_BROWSER") == "1":
        threading.Timer(1.5, open_browser).start()
    try:
        app.run(host="127.0.0.1", port=5000, debug=False)
    except ModelLoadError as exc:
        logger.error("Startup failed: %s", exc)
        sys.exit(1)
