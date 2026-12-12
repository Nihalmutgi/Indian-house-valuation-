# Changelog

All notable changes to **Intelligent Residential Property Valuation Using Machine Learning** are documented in this file.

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
