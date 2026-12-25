# Defect & Bug Report

| ID | Severity | Title | Status |
| :--- | :---: | :--- | :--- |
| **DEF-01** | **High** | Legacy `train.py` overwrites `model.bin` with rejected synthetic model | **Resolved** (Execution blocked via `SystemExit` guard; preserved for academic documentation) |
| **DEF-02** | **Medium** | `scikit-learn` (`1.6.1` vs `1.9.0`) and XGBoost pickle version warnings | Open (Model preserved unchanged) |
| **DEF-03** | **Medium** | Wildcard `CORS(app)` enabled when `flask_cors` is installed | **Resolved** (`CORS_ORIGINS` allowlist enforced in `predict.py`) |
| **DEF-04** | **Medium** | Process-local rate limiter & `X-Forwarded-For` header trust | Open |
| **DEF-05** | **Low** | `pickle.load()` without startup SHA-256 verification | Open |
| **DEF-06** | **Low** | Non-monotonic tree predictions on BHK/balconies & rare-location fallback | Open (Model Characteristic) |
| **DEF-07** | **Low** | Docker & Firefox unverified locally; Python `3.11` vs `3.13` mismatch | Open (Env Gap) |

---

### DEF-01 (High): Legacy `train.py` Overwrites `model.bin` with Rejected Synthetic Dataset
- **Reproduction:** Inspect `train.py` lines 20 and 118–119 (`pd.read_csv("data/india_housing_prices.csv")` ... `with open('model.bin', 'wb') as file: pickle.dump((dv, xgb), file)`).
- **Expected:** Training script should target `data/bengaluru_house_prices.csv` or be archived as `legacy_train.py` so `model.bin` cannot be accidentally overwritten.
- **Actual:** Running `python train.py` overwrites the production `model.bin` pipeline with a legacy `(DictVectorizer, XGBRegressor)` tuple trained on synthetic random data.
- **Remediation:** Archive/rename `train.py` or add an explicit guard before overwriting `model.bin` (requires user approval).

### DEF-02 (Medium): Scikit-Learn & XGBoost Serialization Version Warnings
- **Reproduction:** Load `model.bin` or `model_legacy_backup.bin` under `scikit-learn==1.9.0` and `xgboost==3.4.1`.
- **Expected:** Clean model loading without serialization version warnings.
- **Actual:** Emits `InconsistentVersionWarning` (`1.6.1` vs `1.9.0`) and XGBoost `Booster.save_model` deprecation warning.
- **Remediation:** Keep `model.bin` unchanged for submission integrity; for future releases, serialize XGBoost booster with `.json`/`.ubj` and align `scikit-learn` version.

### DEF-03 (Medium): Wildcard CORS Configuration
- **Reproduction:** `predict.py` lines 47–48 (`if has_cors: CORS(app)`).
- **Expected:** Public deployments should restrict `origins` via an allowlist environment variable.
- **Actual:** All origins are allowed (`*`).
- **Remediation:** Configure `CORS(app, origins=os.environ.get("CORS_ORIGINS", "http://localhost:9696").split(","))`.

### DEF-04 (Medium): Process-Local Rate Limiter & `X-Forwarded-For` Handling
- **Reproduction:** `predict.py` lines 51–74. Waitress strips untrusted `X-Forwarded-For` (good), but Flask dev server or unconfigured proxies would allow header spoofing; multi-worker deployments do not share `_rate_buckets`.
- **Expected:** Shared/external rate limiting (e.g., Nginx/Redis) and explicit `ProxyFix` when behind a trusted reverse proxy.
- **Actual:** In-memory `defaultdict(deque)` per process.
- **Remediation:** Use reverse-proxy rate limiting for public deployments.

### DEF-05 (Low): `pickle.load()` Without Startup Integrity Check
- **Reproduction:** `src/uncertainty.py`, `src/explainability.py`, `src/direction_experimental.py` call `pickle.load(f)` directly.
- **Expected:** Optional SHA-256 verification against expected hashes before unpickling.
- **Actual:** Loads local `.bin`/`.pkl` files unconditionally.
- **Remediation:** Add optional startup SHA-256 verification for production deployments.

### DEF-06 (Low): Non-Monotonic Tree Splits & Rare-Location Fallback (Model Limitation)
- **Reproduction:** Whitefield `1500 sqft`: `2 BHK = ₹84.79L` vs `3 BHK = ₹82.87L`; `1 balcony = ₹86.23L` vs `2 balconies = ₹82.87L`; `UnlistedRareArea = ₹87.37L` vs `Electronic City = ₹82.87L`.
- **Expected:** Strictly monotonic increases with bedrooms/balconies (not guaranteed in unconstrained gradient-boosted trees).
- **Actual:** Reflects empirical correlations in the 12,025-row Bengaluru dataset and `'other'` rare-category grouping.
- **Remediation:** Documented as a known ML model limitation (monotonic constraints would require retraining, which is out of scope).

### DEF-07 (Low): Local Environment Gaps (Docker, Firefox, `pip-audit`, `bandit`)
- **Reproduction:** `which docker firefox bandit pip-audit` returned not found.
- **Expected:** Container build, Firefox E2E, and SAST/CVE tools available for full public-deployment sign-off.
- **Actual:** Docker, Firefox, `bandit`, and `pip-audit` were not present on this host.
- **Remediation:** Run `docker build`, `pip-audit`, and `bandit` in CI before any public deployment.
