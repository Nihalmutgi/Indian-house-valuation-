# Changelog

All notable changes to **Intelligent Residential Property Valuation Using Machine Learning** are documented in this file.

## [1.1.0] - 2026-12-25

### Changed
- **Controlled QA Remediation (`train.py`, `predict.py`, `qa_reports/professional_audit/`):**
  - Added an execution-blocking `SystemExit` guard and historical deprecation header to `train.py` so the legacy synthetic-dataset script is preserved for academic documentation without risking accidental overwrite of `model.bin` or CatBoost models.
  - Replaced wildcard `CORS(app)` in `predict.py` with an explicit `CORS_ORIGINS` allowlist (defaulting to `localhost`/`127.0.0.1` ports `9696` and `9697`).
  - Documented the ML evaluation split discrepancy (`12,025` vs `11,493` rows, `79.6%` index overlap) in `qa_reports/professional_audit/ML_VALIDATION_REPORT.md`, retaining the original held-out metrics (`R² = 0.6465`, `MAE = ₹34.93L`, `RMSE = ₹102.28L`).
- **Relative Valuation Influence & Monetary Allocation (`src/explainability.py`, `src/direction_experimental.py`, `predict.py`, `templates/index.html`):**
  - Added `compute_relative_influence()` to normalize absolute grouped TreeSHAP magnitudes by total attribution magnitude and round via the largest-remainder method so displayed percentages sum to exactly `100.0%`.
  - Added explicit zero-total SHAP handling (`zero_total_shap = True`, `relative_influence_pct = None`) without inventing percentages.
  - Grouped CatBoost TreeSHAP attributions (`city` + `neighbourhood` into `Location` for Tier 1; `city` into `Location: Bengaluru (City-Level)` for Tier 2) alongside `Total Area`, `Area Type`, `Bathrooms`, `Bedrooms`, `Balconies`, and `Facing Direction`.
- **Clean Key Valuation Factors Frontend (`templates/index.html`):**
  - Replaced signed monetary SHAP contributions, baseline price rows, green/red directional indicators, and technical evaluation metrics (`R²`, `MAE`, `OOF quantile`, `ΔR²`, `p-value`) with a clean two-column **Key Valuation Factors** table (`Property Feature` and `Relative Influence`).
  - Removed all influence bars so only feature names and percentages (summing to `100.0%`) are displayed alongside the ML-predicted price and estimated price range.
- **Verification & Environment:**
  - Configured `venv` with `--system-site-packages`, installed `pytest`, `waitress`, and `flask-cors`, and added `qa_reports/run_20_property_verification.py`.

### Preserved
- Core **XGBoost** (`model.bin`) and **CatBoost** (`experiments/direction_model_catboost/catboost_direction_model.pkl`, `experiments/direction_fallback/catboost_city_direction_model.pkl`) engines, preprocessing pipelines, prediction intervals, TreeSHAP calculations, and `data/bengaluru_house_prices.csv` remain completely unmodified.

## [1.0.0] - 2026-12-12

### Added
- **Two-Tier Experimental Direction-Aware Valuation (`src/direction_experimental.py`):**
  - Tier 1 (`neighbourhood_aware`): CatBoost Regressor covering 239 verified Bengaluru localities plus 7 verified spelling aliases (`56.85%` of frequent XGBoost localities).
  - Tier 2 (`city_level_fallback`): City-level CatBoost Regressor (without `neighbourhood`) covering the remaining `43.15%` of frequent Bengaluru localities (100% two-tier coverage for eligible Ready-to-Move apartments).
  - Strict eligibility guardrails: Ready-to-Move apartments only, `Carpet Area` and `Super Area` / `Super built-up Area` only (`Plot Area`, `Built-up Area`, and `Under Construction` fall back to Production XGBoost).
- **8-Direction Comparison Mode (`POST /predict-directions` & UI Tab 3):**
  - Runs genuine batch CatBoost inference across all 8 canonical compass directions, displaying predicted prices, differences vs. mean, Bengaluru sample counts, low-sample badges, and statistical reliability warnings.
- **Model-Switching & Inline Explorer in Single Property Valuation (`POST /predict` & UI Tab 1):**
  - Displays Production XGBoost as primary when facing is `Not Specified` (with optional inline 8-direction explorer), and switches primary display to CatBoost (with CatBoost-native TreeSHAP and OOF interval) when an eligible direction is selected, retaining XGBoost as a secondary reference.
- **Direction-Aware Two-Property Comparison (`POST /compare` & UI Tab 2):**
  - Independent facing direction dropdowns for Property A and Property B, automatic Tier 2 alignment when properties require different CatBoost tiers, absolute & percentage differences, and single-side experimental estimate display when only one direction is specified.
- **Production Hardening & Health Check (`predict.py`, `Dockerfile`, `.dockerignore`):**
  - Added `GET /health` readiness endpoint, 64 KB `MAX_CONTENT_LENGTH` (`HTTP 413`), configurable sliding-window rate limiting (`HTTP 429`), HTTP security headers (`CSP`, `X-Frame-Options`, `X-Content-Type-Options`, `Referrer-Policy`), and XSS-safe `escapeHtml()` DOM rendering.
  - Pinned all 12 dependencies in `requirements.txt` (`flask==3.1.3`, `requests==2.33.0`, `waitress==3.0.2`, `catboost==1.2.10`, `xgboost==3.4.1`, `shap==0.52.0`) with 0 known CVEs via `pip-audit`.
- **Quality Assurance Artifacts (`qa_reports/`):**
  - Added Phase 7 baseline audit, Phase 8 hardening/E2E/sustained-load certification, and Phase 8B final release gate reports (`90%` pytest coverage, `832` ML checks, `1,100` sustained Waitress requests).

### Preserved
- Original Production XGBoost pipeline (`model.bin`, SHA-256 `10b928b5c624b67f39269705ab808fa101d8146f5c71379cfbe2d39497586df4`) and `data/bengaluru_house_prices.csv` (SHA-256 `23ddf71be7d79a259b62e125b9d56cb531f9d051b0da650c0fe7cc82365a1015`) verified unmodified.
