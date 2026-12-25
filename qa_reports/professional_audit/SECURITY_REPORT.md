# Security Audit Report (Phase 8)

## 1. Controls Verified (Non-Destructive)
- **Input Validation:** Strict server-side type, range, and physical-consistency checks (`100–50,000 sqft`, `1–20 BHK`, `total_sqft / bhk >= 150`).
- **XSS Resistance:** `escapeHtml()` escapes `&`, `<`, `>`, `"`, `'` for all dynamic strings inserted into DOM.
- **Security Headers:** Verified `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Content-Security-Policy` on responses.
- **Oversized Payload Protection:** `MAX_CONTENT_LENGTH = 64 KB` returns `HTTP 413`.
- **Rate Limiting:** Sliding-window rate limiter (`120 req / 60s` per IP) returns `HTTP 429`. Waitress strips untrusted `X-Forwarded-For` headers by default.
- **Debug Mode & Secrets:** `debug=False` in `predict.py`; `0` hardcoded secrets/API keys found in source files.

## 2. Security Risks & Remediations
- **Wildcard CORS (`DEF-03`, Resolved):** Restricted `CORS(app, origins=allowed_origins)` in `predict.py` using `CORS_ORIGINS` (defaulting to localhost/127.0.0.1 ports `9696` and `9697`). Verified `Origin: https://evil.example.com` receives no `Access-Control-Allow-Origin` header, while same-origin `http://127.0.0.1:9697` is allowed.
- **Pickle Deserialization (`DEF-05`, Low):** `pickle.load()` is used on local `.bin` and `.pkl` artifacts without startup SHA-256 verification; `model.bin` emits `InconsistentVersionWarning` (`scikit-learn 1.6.1` vs `1.9.0`) and XGBoost pickle deprecation warning.
- **Process-Local Rate Limiter (`DEF-04`, Medium):** `_rate_buckets` is in-memory per process; multi-worker public deployments should enforce rate limiting at a reverse proxy.
- **Dependency Scanning:** `bandit` and `pip-audit` are not installed in this local environment (so automated CVE/SAST re-scan was not executed here).
