# API & Functional Test Report (Phases 5 & 6)

## 1. Endpoints Audited
All 6 endpoints were tested via Flask `test_client()` and live Waitress HTTP requests (`http://127.0.0.1:9697`):
- `GET /`: Returns HTTP `200`, renders 3-tab valuation interface with `Property Valuation Breakdown` and `renderValuationBreakdown`.
- `GET /health`: Returns HTTP `200` with `{"status": "ok", "wsgi_server": "waitress", "xgboost_ready": true, "catboost_tier1_ready": true, "catboost_tier2_ready": true}`.
- `GET /locations`: Returns HTTP `200` with `count: 197` frequent Bengaluru localities.
- `POST /predict`: Returns HTTP `200` with `prediction`, `lower_bound`, `upper_bound`, `shap_explanation` (`relative_influence_factors` summing to `100.0%`), and `experimental_direction_valuation`.
- `POST /compare`: Returns HTTP `200` with `property_a`, `property_b`, `comparison`, and `direction_comparison` (including automatic Tier 2 alignment for mixed-tier localities).
- `POST /predict-directions`: Returns HTTP `200` with all 8 canonical compass directions for eligible Ready-to-Move apartments.

## 2. Negative, Boundary & Error-Handling Results
- Malformed JSON (`{bad json`): HTTP `400`, clean JSON error, no stack trace.
- Missing `location`, null `total_sqft`, negative `total_sqft`, whitespace-only `location`: HTTP `400`.
- Oversized payload (`70 KB > 64 KB`): HTTP `413` (`Request payload too large`).
- Unsupported `Plot Area` on `/predict-directions`: HTTP `400`.
- Missing `property_b` on `/compare`: HTTP `400`.
- Duplicate comparison (`property_a == property_b`): HTTP `200`, `difference_b_minus_a_lakhs = 0.0`.
- Extreme valid upper boundary (`50,000 sqft`, `20 BHK`, `20 bath`, `10 balcony`): HTTP `200`, finite prediction.
- Zero unhandled HTTP `500` errors or stack traces exposed across all negative tests.
