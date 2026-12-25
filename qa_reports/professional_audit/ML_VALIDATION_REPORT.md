# Machine Learning Validation Report (Phases 2 & 3)

## 1. Core ML Engines Confirmed
- **Primary Production Engine:** XGBoost Regressor (`model.bin`) wrapped in a Scikit-Learn `Pipeline` (`RareCategoryGrouper` + `ColumnTransformer`).
- **Experimental Direction Engines:** Two isolated CatBoost Regressors:
  - Tier 1 (Neighbourhood-Aware): `experiments/direction_model_catboost/catboost_direction_model.pkl`
  - Tier 2 (City-Level Fallback): `experiments/direction_fallback/catboost_city_direction_model.pkl`
- **Legacy Model Isolation:** `model_legacy_backup.bin` (tuple `(DictVectorizer, XGBRegressor)` trained on rejected synthetic data) is **not** loaded by `predict.py`.

## 2. Reproducibility & Evaluation Metrics Discrepancy Investigation
- **Original Documented Held-Out Evaluation (`12,025` cleaned rows: `9,620` train / `2,405` test):**
  - **Test:** $R^2 = 0.6465$, $\text{MAE} = ₹34.93\text{L}$, $\text{RMSE} = ₹102.28\text{L}$
- **Audit Script Split (`11,493` cleaned rows: `9,194` train / `2,299` test at `random_state=42`):**
  - **Train:** $R^2 = 0.7626$, $\text{MAE} = ₹27.15\text{L}$, $\text{RMSE} = ₹65.83\text{L}$
  - **Test (Exploratory Only):** $R^2 = 0.7779$, $\text{MAE} = ₹25.63\text{L}$, $\text{RMSE} = ₹64.56\text{L}$
- **Exact Root Cause of Discrepancy:**
  - The audit script dropped rows with missing `balcony` or non-numeric unit strings (`11,493` rows) instead of retaining/imputing them (`12,025` rows).
  - Because `train_test_split(random_state=42)` shuffles by row count, changing the dataset size shifted the index permutation. Direct index comparison confirmed **1,831 / 2,299 (79.6%)** of the audit's `2,299`-row "test set" overlapped with the original `9,620`-row training split.
  - **Conclusion:** The `0.7779` $R^2$ is **not** an improvement and **not** an independent test score; it is classified as exploratory due to train-set overlap. The original documented held-out metrics ($R^2 = 0.6465$, $\text{MAE} = ₹34.93\text{L}$, $\text{RMSE} = ₹102.28\text{L}$) are retained as the authoritative generalization benchmark.
- **CatBoost Held-Out Bengaluru Test Metrics (from archived `evaluation_report.json`):**
  - Tier 1 (`n=332`): $R^2 = 0.7077$, $\text{MAE} = ₹48.41\text{L}$, $\text{RMSE} = ₹78.76\text{L}$
  - Tier 2 (`n=282`): $R^2 = 0.6456$, $\text{MAE} = ₹46.86\text{L}$, $\text{RMSE} = ₹71.18\text{L}$

## 3. Determinism, Sensitivity & Model Limitations
- **Determinism:** Identical repeated predictions (`sum = 891.3123` across 10 test rows).
- **Area Sensitivity (Whitefield 3 BHK, 900–3500 sqft):** Strictly monotonic (`45.97L → 60.43L → 82.87L → 129.82L → 159.67L → 270.40L`).
- **Location Sensitivity:** `Indiranagar` (`87.37L`) > `Whitefield` (`82.87L`) = `Electronic City` (`82.87L`) > `Kengeri` (`78.42L`); unlisted rare locations map to `'other'` (`87.37L`).
- **Non-Monotonic Tree Splits (Genuine Model Limitation, Not Bug):** Holding area fixed at `1500 sqft` in Whitefield, `2 BHK` (`₹84.79L`) > `3 BHK` (`₹82.87L`) and `1 balcony` (`₹86.23L`) > `2 balconies` (`₹82.87L`) due to historical data correlations in tree splits.

## 4. TreeSHAP Verification (Phase 3)
- **XGBoost Unrounded Additivity:** Max error $|(\text{base} + \sum \text{SHAP}) - \hat{y}| = 0.021300$ Lakhs (within float32 tolerance).
- **CatBoost Tier 1 & Tier 2 Additivity:** Max errors $1.42 \times 10^{-14}$ and $9.95 \times 10^{-14}$ Lakhs.
- **Zero-Total SHAP Handling:** Verified `compute_relative_influence()` returns `zero_total_shap = True` and `None` percentages without inventing allocations.
