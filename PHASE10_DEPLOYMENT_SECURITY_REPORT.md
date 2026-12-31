# Phase 10 - Deployment and Security Report

Date: 2026-12-31
Branch: `improvement/ml-reliability`

## Scope and outcome

Phase 10 reviewed dependency security, deployment structure, configuration, clean installation, API security, model integrity, and regression behavior. The approved model and threshold were not changed. No training or holdout evaluation occurred. No commit or push was made.

The app now has a pinned cross-platform WSGI server and an explicit WSGI target. It installs from a hash-locked Python runtime dependency set. This is a verified local deployment path, not evidence of a publicly production-ready service.

## 10A - Dependency security

### Python runtime dependencies

`requirements.txt` pins the direct runtime packages. `requirements.lock` resolves and pins the complete runtime graph with hashes. The runtime graph contains:

| Package | Version | Role |
|---|---:|---|
| Flask | 3.1.3 | HTTP application |
| flask-cors | 6.0.2 | CORS policy |
| joblib | 1.5.3 | Trusted model artifact loading |
| numpy | 2.4.3 | ML array dependency |
| pandas | 3.0.1 | Existing data pipeline dependency |
| scikit-learn | 1.8.0 | Model pipeline and inference |
| waitress | 3.0.2 | WSGI server |
| blinker | 1.9.0 | Flask transitive dependency |
| click | 8.5.1 | Flask transitive dependency |
| itsdangerous | 2.2.0 | Flask transitive dependency |
| Jinja2 | 3.1.6 | Flask transitive dependency |
| MarkupSafe | 3.0.4 | Jinja2 transitive dependency |
| python-dateutil | 4.0.0 | pandas transitive dependency |
| scipy | 1.17.1 | scikit-learn transitive dependency |
| threadpoolctl | 3.8.0 | scikit-learn transitive dependency |
| tzdata | 2026.6 | pandas transitive dependency |
| Werkzeug | 3.1.9 | Flask transitive dependency |

The reproducible audit environment used Python 3.11.9. `pip-audit` ran against both the resolved lock and the installed locked environment. After virtualenv bootstrap tools were updated, both scans reported **no known vulnerabilities** in the app runtime dependencies. The initial `pip-audit -r requirements.txt` scan before Waitress was added also found no issues; the final lock scan includes Waitress.

### Python installer bootstrap findings

A fresh Python 3.11 virtual environment initially supplied `pip 24.0` and `setuptools 65.5.0`. A whole-environment `pip-audit --path` reported 21 rows across these two tools; rows repeat aliases from advisory sources. Grouped into unique advisories:

| Package/version found | Advisory | Severity | Fixed version reported | Disposition |
|---|---|---|---:|---|
| pip 24.0 | [PYSEC-2026-1795 / CVE-2025-8869](https://github.com/advisories/GHSA-4xh5-x5gv-qwph) | Moderate, CVSS 5.9 | 25.3 | Updated temporary clean environment to pip 26.3.1 |
| pip 24.0 | [PYSEC-2026-1796 / CVE-2026-1703](https://github.com/advisories/GHSA-6vgw-5pg2-w6jp) | Low, CVSS 2.0 | 26.0 | Updated temporary clean environment to pip 26.3.1 |
| pip 24.0 | [PYSEC-2026-2875 / CVE-2026-3219](https://github.com/advisories/GHSA-58qw-9mgm-455v) | Medium, CVSS 4.6 | 26.1 | Updated temporary clean environment to pip 26.3.1 |
| pip 24.0 | [PYSEC-2026-2876 / CVE-2026-6357](https://github.com/advisories/GHSA-jp4c-xjxw-mgf9) | Moderate, CVSS 5.3 | 26.1 | Updated temporary clean environment to pip 26.3.1 |
| pip 24.0 | [PYSEC-2026-196 / CVE-2026-8643](https://github.com/advisories/GHSA-wf93-45jw-7689) | Medium, CVSS 5.5 | 26.1.2 | Updated temporary clean environment to pip 26.3.1 |
| pip 24.0 | [PYSEC-2026-3721 / CVE-2026-13346](https://github.com/advisories/GHSA-qwm4-qh6w-59xr) | Medium, CVSS 6.5 | 26.2 | Updated temporary clean environment to pip 26.3.1 |
| setuptools 65.5.0 | [PYSEC-2022-43012 / CVE-2022-40897](https://github.com/advisories/GHSA-r9hx-vwmv-q579) | High, CVSS 7.5 | 65.5.1 | Updated temporary clean environment to setuptools 84.2.1 |
| setuptools 65.5.0 | [PYSEC-2025-49 / CVE-2025-47273](https://github.com/advisories/GHSA-5rjg-fvgr-3xxf) | High, CVSS 8.8 | 78.1.1 | Updated temporary clean environment to setuptools 84.2.1 |
| setuptools 65.5.0 | [PYSEC-2026-1918 / CVE-2024-6345](https://github.com/advisories/GHSA-cx63-2mw6-8hw5) | High, CVSS 8.8 | 70.0.0 | Updated temporary clean environment to setuptools 84.2.1 |
| setuptools 65.5.0 | [PYSEC-2026-3447 / CVE-2026-59890](https://github.com/advisories/GHSA-h35f-9h28-mq5c) | Medium, CVSS 6.1 | 83.0.0 | Updated temporary clean environment to setuptools 84.2.1 |
| setuptools 65.5.0 | [GHSA-xmj3-9gf7-h52w](https://github.com/advisories/GHSA-xmj3-9gf7-h52w) | Low (GitHub severity) | 84.1.0 | Updated temporary clean environment to setuptools 84.2.1 |

The resulting clean validation environment used `pip 26.3.1` and `setuptools 84.2.1`; its whole-environment audit then reported **no known vulnerabilities**. These are installer/build tools, not app runtime dependencies. The repository install instructions now upgrade the venv bootstrap tools to these audited versions before installing the hash lock. No global Python packages were changed.

### npm dependencies

The application has no npm runtime dependency. `playwright 1.66.1` is a pinned development/test dependency; `playwright-core 1.66.1` is its locked transitive dependency. `npm audit --json` reported **0 vulnerabilities**: 0 info, low, moderate, high, or critical. A clean `npm ci` in a disposable project copy installed both locked packages successfully.

## 10B - Deployment architecture

### WSGI server and application entry

`app.create_app` is the application factory. `app.py` still exposes its local `app` object for the development workflow and existing browser suite. New `wsgi.py` exports that factory-created Flask object as `application`, making `wsgi:application` the WSGI target. `waitress==3.0.2` is pinned because the current development and validation environment is Windows and Waitress supports CPython on Windows and Unix; Flask's built-in server is explicitly not for production. See [Flask's production deployment guidance](https://flask.palletsprojects.com/en/stable/deploying/) and [Waitress platform and usage documentation](https://docs.pylonsproject.org/projects/waitress/en/stable/).

Verified local WSGI command:

```text
waitress-serve --listen=127.0.0.1:8080 wsgi:application
```

This serves loopback only. A reasonable single-host deployment shape is Waitress behind a TLS-terminating reverse proxy. No hosting platform was selected. Public binding, TLS, proxy routing, process supervision, and capacity settings remain deployment-specific and unverified.

### Configuration and security review

| Area | Verified behavior and remaining boundary |
|---|---|
| Debug and host | `python app.py` explicitly uses `debug=False` and `127.0.0.1:5000`. Waitress has its own explicit `--listen` setting; use loopback behind a same-host proxy or make public binding an intentional deployment decision. |
| Environment configuration | `ALLOWED_ORIGINS`, positive integer rate-limit settings, `RATE_LIMIT_DB_PATH`, `LOG_LEVEL`, and `AUTO_OPEN_BROWSER` are the available settings. Invalid rate-limit integers fall back to documented defaults. `AUTO_OPEN_BROWSER` is only for the development entry. |
| Secrets | No app secret is required for the current stateless API. No `.env`, key/certificate file, API token, or credential material was found by the source/config scan. The front-end password field is a demo-only profile selector, not authentication. |
| CORS | Only `/health` and `/predict` receive CORS policy; default origins are local, methods and allowed headers are narrow. Deployment must set exact browser origins. CORS is not authentication or API access control. |
| Headers | Existing response headers include `nosniff`, `DENY`, strict-origin referrer policy, and `no-store` for API paths. There is no app-level HSTS or Content-Security-Policy. HTTPS/HSTS belongs at the TLS edge; a useful CSP needs deliberate treatment of existing inline UI code. |
| Request bounds | Flask enforces 64 KiB request bodies and 10,000-character text, JSON object/type/content-type checks, and generic JSON errors. Existing API tests cover malformed, wrong-type, oversized, and error paths. |
| Rate limiting | Default is a thread-safe in-memory per-process sliding window: 30 requests per 60 seconds; restart clears it. Optional SQLite uses transactions and hashed client keys, fails closed with 503 when unavailable, and is intended for a local file shared by same-host workers. |
| Proxy/client IP | The limiter keys directly on `request.remote_addr`. A reverse proxy without explicitly trusted client-IP handling makes the proxy address the shared client key. Do not trust forwarded headers globally; define and test a specific trusted-proxy boundary before deployment. |
| Health | `/health` returns model-loaded/integrity status after startup; it is not rate limited. It does not check ongoing SQLite availability, so it is a model-readiness signal, not a full dependency health check. |
| Logging/errors | Request text is not intentionally logged; prediction failures return generic errors. Prediction exceptions are logged with a traceback, so production log access/retention must be restricted and reviewed for exception content. |
| Static exposure | Flask's implicit static folder is disabled; only the index route and API routes are exposed. Existing tests verify source, dataset, model, and metadata paths return 404. |
| Artifact trust | Startup verifies model hash/size and metadata configuration. Joblib uses pickle-based loading; artifact and metadata files must remain trusted and access-controlled. |

### Dependency installation

Python direct runtime dependencies are pinned in `requirements.txt`; `requirements.lock` contains the fully resolved runtime dependency graph with package hashes. Install using `pip install --require-hashes -r requirements.lock`. npm's Playwright development dependency and transitive package are pinned in `package-lock.json` and install with `npm ci`. Python `unittest` uses the standard library; it does not add a Python test package.

## 10C - Clean installation

A new Python 3.11.9 virtual environment installed all 17 packages from `requirements.lock` using `--require-hashes`; `pip check` reported no broken requirements. The fresh venv's bundled installer tools were upgraded to the audited versions above, and `pip-audit` then reported no known vulnerabilities. Installing the lock retained the requested Flask, CORS, model-library versions and threshold metadata.

Using that isolated environment, the Waitress WSGI process started from `wsgi:application` and passed these synthetic smoke checks:

| Request | Result |
|---|---|
| `GET /health` | 200; status `ok`, `integrity_verified=true` |
| Valid synthetic `POST /predict` | 200; expected response fields present |
| JSON object missing `text` | 400; generic JSON error |
| Wrong content type | 415; generic JSON error |
| Request body over 64 KiB | 413; generic JSON error |

The local server was bound to `127.0.0.1` and stopped after the smoke test. No request used a project-dataset or holdout message.

## 10D - Security and regression checks

| Check | Result |
|---|---|
| `pip-audit` on locked runtime dependency set | No known vulnerabilities |
| `pip-audit` on installed clean environment after bootstrap upgrade | No known vulnerabilities |
| npm audit | 0 vulnerabilities |
| `pip check` in clean environment | No broken requirements |
| Python suite, `-W error::ResourceWarning` | 39 tests passed |
| Browser suite in disposable project copy, clean npm install | 12 tests passed in Chrome 159.0.8154.113 |
| Existing SQLite shared-limiter regression | Passed as part of Python suite, including multi-process enforcement and restart persistence |
| Model and metadata integrity | Hashes below unchanged; clean `/health` reported integrity verified |
| `git diff --check` | Passed; existing line-ending notices only |

The Python suite was run from the isolated locked Python environment. The browser test was run in a disposable copy containing only the app, verified model/metadata, frontend, and browser test; its screenshots went to that temporary copy, leaving existing repository screenshots untouched. Test inventory inspection confirmed no test reads `spam.csv`, calls the project's actual `split_dataset`, or accesses consumed holdout messages. Existing synthetic smoke tests may run the approved model on hard-coded synthetic text; they do not calculate evaluation metrics or tune the model.

## 10E - Integrity and remaining limitations

- Approved model `models/spam_classifier.joblib`: SHA-256 `bfdbda395f481ec19b37c33d2f6f8a12ae03e306af998daeb4870a03dea8fa8f` (unchanged).
- Approved metadata `models/model_metadata.json`: SHA-256 `4e0cf4f67e4f6cb51d03dbaa79ac2fd21468e66217eff2ca6e704ff27e87fe46` (unchanged).
- Approved decision threshold remains `0.50`.
- No consumed holdout messages were accessed. No model retraining or holdout evaluation was performed.
- No commit or push was made; existing uncommitted project work was preserved.

Remaining limitations: no public deployment or hosting platform was tested; TLS/reverse-proxy and trusted client-IP configuration are not set up; the SQLite limiter is not validated for network filesystems or multi-host use; `/health` does not detect post-start limiter database failures; no authentication is implemented; browser testing is Chrome-only; deployment load, monitoring, backup, and log-retention controls need a concrete operating environment. These results do not justify a production-ready claim.
