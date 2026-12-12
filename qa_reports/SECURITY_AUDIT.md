# Application Security Audit Report (Phase 7.6)

## 1. Local Non-Destructive Security Checks
- **Path Traversal Probes** (`GET /../predict.py`, `/../../etc/passwd`, `/static/../model.bin`): All returned **HTTP 404** (PASS).
- **Debug Mode**: `predict.py` runs with `Debug mode: off` (PASS).
- **Secrets / Credentials**: No hardcoded API keys, tokens, or credentials found in `predict.py`, `src/`, or `templates/` (PASS).
- **Trusted Model Deserialization**: `pickle.load` is used only on local repository artifacts (`model.bin`, `catboost_*.pkl`); never accepts user-uploaded model files.
- **Reflected XSS Vector (DEF-003 — FAIL)**: `evaluate_optional_facing()` echoes raw `facing` input into `exp.reason`, and `templates/index.html` renders `exp.reason` via `innerHTML`.
- **Request Size & Rate Limiting (DEF-004 — FAIL)**: `MAX_CONTENT_LENGTH` is unset (1.5 MB JSON payload accepted with HTTP 200) and no rate limiting is configured.
- **Security Headers (DEF-006 — FAIL)**: Missing `X-Content-Type-Options`, `X-Frame-Options`, `Content-Security-Policy`, and `Referrer-Policy`.
- **WSGI Server (DEF-002 — FAIL)**: `waitress` is not installed in the active environment; running on Werkzeug dev server (`Server: Werkzeug/3.1.3 Python/3.13.3`).

## 2. Dependency & Tooling Status
- **Installed Versions**: `flask 3.1.0`, `werkzeug 3.1.3`, `xgboost 3.4.1`, `catboost 1.2.10`, `shap 0.52.0`, `scikit-learn 1.9.0`, `pandas 3.0.1`, `numpy 2.3.5`, `requests 2.32.5`.
- **Missing in Environment**: `waitress` (NOT INSTALLED), `flask-cors` (NOT INSTALLED).
- **Automated SAST / CVE Tools**: `bandit` and `pip-audit` are **NOT INSTALLED** — automated CVE and SAST scanning is reported as **Not Tested**.
