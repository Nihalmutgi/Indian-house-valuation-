# Bug & Defect Report — Phase 7 Audit

## DEF-001 — Dockerfile & Pipfile Out of Sync with Phase 5–6 Architecture
- **Severity**: **P0 — Critical Release Blocker**
- **Affected Component**: `Dockerfile`, `Pipfile`, `Pipfile.lock`
- **Reproduction Steps**: Inspect `Dockerfile` lines 6–12 and `Pipfile` lines 6–17.
- **Expected Result**: Docker build copies `src/`, `experiments/direction_model_catboost/`, `experiments/direction_fallback/`, and installs `catboost==1.2.10` and `shap`.
- **Actual Result**: `Dockerfile` only copies `predict.py`, `model.bin`, and `templates/`. `Pipfile` omits `catboost` and `shap`.
- **Root Cause**: Deployment files were not updated during Phases 5–6 (deployment was deferred).
- **Recommended Fix**: Update `Dockerfile` to copy `src/` and required `.pkl`/`.json` artifacts, and regenerate `Pipfile`/`Pipfile.lock` (or install from pinned `requirements.txt`).

## DEF-002 — Production WSGI Server (`waitress`) Not Installed in Environment
- **Severity**: **P1 — Major**
- **Affected Component**: `predict.py`, local runtime environment
- **Reproduction Steps**: Run `python3 predict.py` and inspect startup logs and `Server` response header.
- **Expected Result**: Waitress WSGI server serves traffic.
- **Actual Result**: `waitress` is not installed (`has_waitress = False`), falling back to Flask's Werkzeug development server (`Server: Werkzeug/3.1.3 Python/3.13.3`).
- **Root Cause**: `waitress` is listed in `requirements.txt` but missing in the active Python 3.13 environment.
- **Recommended Fix**: Install `waitress` in the runtime environment and enforce WSGI (`waitress-serve`) in production.

## DEF-003 — Reflected Input in `exp.reason` Rendered via `innerHTML`
- **Severity**: **P1 — Major (Application Security / XSS)**
- **Affected Component**: `src/direction_experimental.py` (`evaluate_optional_facing`), `templates/index.html` (`expBody.innerHTML`)
- **Reproduction Steps**: Send `POST /predict` with `facing: "<script>alert(1)</script>"`.
- **Expected Result**: User input is HTML-escaped or rendered via `.textContent`.
- **Actual Result**: API returns `Unsupported facing direction '<script>alert(1)</script>'...` and `templates/index.html` injects `exp.reason` into `expBody.innerHTML`.
- **Root Cause**: Error/reason strings containing raw user input are concatenated into template literals assigned to `innerHTML`.
- **Recommended Fix**: Escape HTML in JS (`escapeHtml()`) or build DOM nodes with `.textContent` instead of `innerHTML`.

## DEF-004 — Missing Request Size Limit (`MAX_CONTENT_LENGTH`) & Rate Limiting
- **Severity**: **P1 — Major (Security / DoS)**
- **Affected Component**: `predict.py`
- **Reproduction Steps**: Send a 1.5 MB JSON payload to `/predict`.
- **Expected Result**: Oversized payloads (> 64 KB) rejected with HTTP 413; endpoints rate-limited.
- **Actual Result**: 1.5 MB payload is accepted and parsed (HTTP 200).
- **Root Cause**: `app.config['MAX_CONTENT_LENGTH']` and rate-limiting middleware are not configured.
- **Recommended Fix**: Set `app.config['MAX_CONTENT_LENGTH'] = 64 * 1024` and add rate limiting (e.g., `Flask-Limiter` or reverse-proxy limits).

## DEF-005 — Real-Browser E2E & Automated Security/Coverage Tooling Unavailable
- **Severity**: **P1 — Major (QA Gate Blocked)**
- **Affected Component**: Local QA environment
- **Reproduction Steps**: Attempt to import `playwright`, `bandit`, `pip_audit`, `pytest`, or connect via Chrome DevTools (`DevToolsActivePort`).
- **Expected Result**: Real-browser E2E across Chrome/Safari/Firefox and automated CVE/SAST scans complete.
- **Actual Result**: Tools are not installed and Chrome remote debugging is inactive.
- **Root Cause**: QA dependencies not installed in environment.
- **Recommended Fix**: Install `pytest`, `pytest-cov`, `playwright`, `bandit`, and `pip-audit` in CI/local QA env and execute full browser + CVE suites before release.

## DEF-006 — Missing HTTP Security Headers & `/health` Endpoint
- **Severity**: **P2 — Moderate**
- **Affected Component**: `predict.py`
- **Actual Result**: Responses lack `X-Content-Type-Options`, `X-Frame-Options`, `Content-Security-Policy`, and `GET /health` returns 404.
- **Recommended Fix**: Add `@app.after_request` security headers and a lightweight `GET /health` endpoint.

## DEF-007 — Unpinned Dependencies & Untracked 101 MB Candidate Dataset
- **Severity**: **P2 — Moderate**
- **Affected Component**: `requirements.txt`, `.gitignore`, `data/candidate/house_prices.csv`
- **Actual Result**: Only `catboost==1.2.10` is pinned in `requirements.txt`; `data/candidate/house_prices.csv` (101 MB) is not explicitly ignored in `.gitignore`.
- **Recommended Fix**: Pin all versions in `requirements.txt` and add `data/candidate/` to `.gitignore`.

## DEF-008 — Line Coverage Below 85% Target (52.22%)
- **Severity**: **P2 — Moderate**
- **Affected Component**: `src/uncertainty.py`, `src/explainability.py`, `src/transformers.py`, `predict.py`, `src/direction_experimental.py`
- **Actual Result**: `611 / 1170` executable lines (`52.22%`) covered during runtime QA suite.
- **Recommended Fix**: Add unit tests for offline calibration/plotting helpers or separate offline training helpers from runtime inference modules.
