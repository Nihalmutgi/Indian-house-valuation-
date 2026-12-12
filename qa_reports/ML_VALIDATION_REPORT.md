# Machine Learning Validation Report (Phase 7.5)

## 1. Model & Dataset Integrity
- **`model.bin` (Production XGBoost)**: SHA-256 `10b928b5c624b67f39269705ab808fa101d8146f5c71379cfbe2d39497586df4` — **VERIFIED UNMODIFIED**.
- **`data/bengaluru_house_prices.csv`**: SHA-256 `23ddf71be7d79a259b62e125b9d56cb531f9d051b0da650c0fe7cc82365a1015` — **VERIFIED UNMODIFIED**.
- **Experimental Artifacts Loaded**:
  - Tier 1: `experiments/direction_model_catboost/catboost_direction_model.pkl`
  - Tier 2: `experiments/direction_fallback/catboost_city_direction_model.pkl`

## 2. Schema, Routing & Large-Scale Inference Validation
- **197 Original Bengaluru Localities**: `112` routed to Tier 1 (`56.85%`, including `7` verified spelling aliases) + `85` routed to Tier 2 (`43.15%`) = `197 / 197` (**100.0%**).
- **104 Diverse Property Profiles × 8 Directions (`832` total predictions)**:
  - Tier 1 profiles: `61` | Tier 2 profiles: `43`
  - `NaN` or `Inf` predictions: `0`
  - Non-positive (`<= 0`) predictions: `0`
  - Reproducibility mismatches across repeated runs: `0`
- **Extreme Valid Boundary Profiles** (`150 sqft 1BHK` & `15000 sqft 10BHK`): All 16 predictions finite and positive.
- **Direct Inference vs. API Parity**: Exact 2-decimal match verified across `/predict`, `/compare`, and `/predict-directions` for both Tier 1 and Tier 2.

## 3. Data Leakage, CV Integrity & Statistical Limitations
- **Grouped CV Integrity**: Both Tier 1 and Tier 2 training pipelines (`experiments/direction_model_catboost/train_and_evaluate.py`, `experiments/direction_fallback/train_and_evaluate.py`) use `StratifiedGroupKFold` grouped by `project_group` with `train_test_group_overlap = 0`.
- **Verified Evaluation Metrics**:
  - **Production XGBoost**: Test `R² = 0.6465`, `MAE = ₹34.93L`, empirical 90% margin `±₹69.00L` (89.23% test coverage).
  - **Tier 1 CatBoost (Neighbourhood-Aware)**: 5-fold CV `ΔR² = +0.01664` (`p = 0.19831`, not statistically significant); Bengaluru test `R² = 0.7077`, `MAE = ₹48.41L`; 90% OOF margin `±₹75.96L` (83.13% Bengaluru test coverage).
  - **Tier 2 CatBoost (City-Level Fallback)**: 5-fold CV `ΔR² = +0.00566` (`p = 0.78799`, not statistically significant); Bengaluru test `R² = 0.6456`, `MAE = ₹46.86L`; 90% OOF margin `±₹75.65L` (82.27% Bengaluru test coverage).
- **Explainability & Guardrails**:
  - CatBoost predictions use CatBoost-native TreeSHAP and CatBoost OOF intervals (never XGBoost SHAP/intervals).
  - No hardcoded direction premiums or synthetic adjustments exist.
  - Sparse Bengaluru directions (`South n=36`, `North-West n=26`, `South-East n=15`, `South-West n=14`) carry low-sample warning badges.
