# QA Master Report

**Audit Date:** 2026-12-25  
**Auditor Role:** Senior QA Automation, ML Validation, Security & Software Architecture Audit  
**Application:** Intelligent Residential Property Valuation Using Machine Learning (Bengaluru)  
**Server Verified:** Waitress WSGI (`predict.py`, `http://127.0.0.1:9697/`)  

## Executive Summary
A comprehensive 12-phase quality assurance audit was executed without modifying any trained models, datasets, preprocessing pipelines, or prediction logic. All automated test suites passed (`26/26` Phase 8 & 8B pytest tests, `8/8` `predict_test.py` tests, `104` profiles × `8` directions ML validation, `20`-property verification, and `17/17` new professional audit checks including **105-property frontend JS allocation reconciliation** in Node.js). All 6 model and dataset SHA-256 hashes match their archived baselines identically.

## Phase-by-Phase Summary
1. **Repository Integrity:** 6/6 SHA-256 hashes verified identical; `model.bin` confirmed as Scikit-Learn Pipeline + XGBoost; legacy `train.py` flagged as `DEF-01` (High).
2. **ML Validation:** XGBoost and CatBoost confirmed as core engines; deterministic inference verified; area sensitivity monotonic; tree non-monotonicity on BHK/balcony documented (`DEF-06`).
3. **Explainable AI:** TreeSHAP unrounded additivity verified (`max_err = 0.0213L` for XGBoost; `< 1e-13L` for CatBoost Tier 1 & 2); zero-total SHAP handled cleanly.
4. **Monetary Allocation (105 Configs in Node.js):** Actual `renderValuationBreakdown` JS executed; 105 XGBoost + 26 CatBoost allocations reconciled **exactly** to the predicted price in `₹0.01 L` units with zero progress bars and no baseline price.
5. **API & Boundary Testing:** All 6 endpoints verified; malformed JSON, null/negative values, `>64 KB` (`413`), and unsupported direction requests (`400`) handled with zero `500`s or stack traces.
6. **Performance & Load Testing:** Saturated Waitress throughput measured at `~52–54 RPS` (`/predict`), `~26 RPS` (`/compare`), `~326 RPS` (`/predict-directions`) with `0` errors unthrottled and stable RSS (`240.0 → 245.5 MB`). Rate limiter enforces `429` after `120 req / 60s`.
7. **Security Audit:** XSS escaping (`escapeHtml`), CSP/XFO/nosniff/Referrer-Policy headers, `debug=False`, and `0` hardcoded secrets verified. Wildcard CORS (`DEF-03`) and process-local rate limiting (`DEF-04`) logged.
8. **Browser & Deployment:** Live rendering verified in Chrome and Safari; `Dockerfile` audited (Docker daemon, Firefox, `bandit`, and `pip-audit` not installed locally).

See [FINAL_RELEASE_DECISION.md](file:///Users/nihalpmutgi/Downloads/ML-Indian-House-Prediction-main/qa_reports/professional_audit/FINAL_RELEASE_DECISION.md) for formal GO / CONDITIONAL GO / NO-GO decisions.
