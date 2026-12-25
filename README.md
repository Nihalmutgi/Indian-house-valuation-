# Intelligent Residential Property Valuation Using Machine Learning

An academically rigorous, end-to-end Machine Learning property appraisal system built for Bengaluru real estate. Features validated gradient boosting regression, out-of-fold calibrated empirical prediction intervals, and TreeSHAP feature-level explainability.

---

## 1. Project Overview

Predicting residential property prices requires accounting for spatial premiums, physical dimensions, structural configurations, and market uncertainty. This project implements an intelligent, transparent valuation engine:
* **Point Valuation (Production):** Predicts expected property prices in **Lakhs (INR)** using an optimized **XGBoost Regressor** (`model.bin`).
* **Experimental Two-Tier Direction-Aware Valuation (CatBoost):** Optional facing-direction analysis across 8 compass directions (`North` through `North-West`) for ready-to-move apartments (`Carpet Area` / `Super built-up Area`), using a **Tier 1 Neighbourhood-Aware CatBoost** model (239 verified Bengaluru localities + 7 verified spelling aliases) and a **Tier 2 City-Level CatBoost Fallback** (all other Bengaluru localities).
* **Three Interactive Modes:**
  1. **Single Property Valuation** (XGBoost primary when direction is `Not Specified`; CatBoost primary + XGBoost secondary reference when an eligible direction is selected, plus inline 8-direction explorer).
  2. **Compare Two Properties** (supports independent facing directions, same-tier CatBoost alignment for mixed-tier localities, absolute & percentage differences, and XGBoost fallback/secondary reference).
  3. **8-Direction Comparison (Experimental)** (batch CatBoost inference across all 8 directions with sample counts and reliability warnings).
* **Empirical Prediction Interval & TreeSHAP:** Model-specific uncertainty intervals and TreeSHAP attributions (never mixing XGBoost and CatBoost explanations or intervals).
* **Production Web Interface:** Interactive Flask + Waitress application with XSS-safe DOM rendering, security headers, rate limiting, and `/health` readiness checks.

---

## 2. Dataset & Target Leakage Audit

### Dataset Transition
The project utilizes the authentic **Bengaluru House Price Dataset** (`data/bengaluru_house_prices.csv`, 13,320 listings from real-world 99acres and Housing.com transactions).

### Rejection of Original Synthetic Dataset
The repository previously included a 250,000-row synthetic dataset (`data/india_housing_prices.csv`) which was formally audited and rejected:
1. **Severe Target Leakage:** The original feature matrix $X$ retained `Price_per_SqFt`. Because $\text{Price} \approx \text{Size} \times \text{Price\_per\_SqFt}$, tree models trivially learned arithmetic multiplication, artificially inflating $R^2$ to 99.6%.
2. **Synthetic Random Noise:** Removing `Price_per_SqFt` caused all ML models to score $R^2 < 0$. Statistical tests (Kolmogorov-Smirnov $p = 0.019$, kurtosis = -1.20) confirmed that `Price_in_Lakhs` was purely uniform random noise ($U(10, 500)$) with zero correlation to any property feature.
3. **Physical Contradictions:** 46.5% of rows featured $\text{Floor\_No} > \text{Total\_Floors}$ (e.g., Floor 22 in a 1-story building).

The original CSV is preserved solely as an audit reference demonstrating why it was rejected.

---

## 3. Data Preprocessing Architecture

Data cleaning and preprocessing follow a reproducible Scikit-Learn pipeline without manual dataset tampering:

1. **Deduplication:** Removed 529 exact duplicate listings ($13,320 \to 12,791$).
2. **Missing Value Handling:** Dropped 17 records with missing core location/size.
3. **Square Footage Normalization:** Handled ranged entries (e.g. `'2100 - 2850'` $\to 2,475$) and converted units (`Sq. Meter`, `Sq. Yards`, `Acres`, `Guntha`, `Cent`).
4. **Physical Inconsistency Removal:**
   * Removed 738 records with $\frac{\text{total\_sqft}}{\text{bhk}} < 300\text{ sqft}$ (unrealistic layout error).
   * Removed 9 records where $\text{bath} > \text{bhk} + 2$.
5. **Final Cleaned Dataset:** **12,025 rows** (Train: 9,620 | Held-out Test: 2,405).
6. **Feature Exclusion:** Dropped `society` due to **41.31% missingness** (5,502 missing) and extreme cardinality (2,688 societies).
7. **Rare Category Grouping:** Locations with fewer than 10 training listings are grouped into `'other'` via a custom `RareCategoryGrouper` to prevent overfitting on long-tail neighborhoods.

---

## 4. Model Benchmarking & Selection

Across identical 5-fold cross-validation splits and an untouched 2,405-row test set:

| Model | 5-Fold CV Mean $R^2$ | Test $R^2$ Score | Test MAE (Lakhs) | Test RMSE (Lakhs) |
| :--- | :---: | :---: | :---: | :---: |
| **Dummy Regressor (Mean)** | -0.0007 | -0.0006 | ₹77.63 L | ₹172.07 L |
| **Ridge Regression** | 0.3917 | 0.2981 | ₹51.86 L | ₹144.12 L |
| **Decision Tree Regressor** | 0.4076 | 0.4642 | ₹39.42 L | ₹125.92 L |
| **Random Forest Regressor** | 0.5676 | 0.5998 | ₹36.16 L | ₹108.83 L |
| **Gradient Boosting Regressor**| 0.5776 | 0.6248 | ₹35.27 L | ₹105.37 L |
| **XGBoost Regressor (Champion)**| **0.5839** | **0.6465** | **₹34.93 L** | **₹102.28 L** |

### Champion Model Specification
* **Algorithm:** Extreme Gradient Boosting (`XGBRegressor`)
* **Hyperparameters:** `n_estimators=100`, `max_depth=6`, `learning_rate=0.1`, `random_state=42`
* **Artifact:** Saved as a complete self-contained pipeline in `model.bin` (293 KB).

---

## 5. Explainable AI (TreeSHAP)

The explainer computes Shapley values from cooperative game theory:
$$\hat{y}(x) \approx E[f(X)] + \sum_{i=1}^{M} \phi_i(x)$$
where $E[f(X)] = \mathbf{₹111.71\text{ Lakhs}}$ represents the citywide baseline expected model output.

### Global Market Drivers (Mean Absolute SHAP Magnitude)
1. **Total Area (Square Feet):** ₹56.89 Lakhs
2. **Location Premium:** ₹17.61 Lakhs
3. **Area Type (Plot vs. Built-up):** ₹10.35 Lakhs
4. **Bathrooms:** ₹7.44 Lakhs
5. **Bedrooms (BHK):** ₹5.32 Lakhs
6. **Balconies:** ₹1.58 Lakhs
7. **Availability Status:** ₹1.18 Lakhs

### Relative Valuation Influence Methodology (Frontend Presentation)
To provide an intuitive, non-technical breakdown alongside the ML-predicted price and estimated price range, the web interface presents **Key Valuation Factors** as **Relative Influence (%)**:
1. **Grouped TreeSHAP Attribution:** One-hot encoded feature attributions are summed by domain attribute (`Location`, `Total Area`, `Area Type`, `Bathrooms`, `Bedrooms`, `Balconies`, `Availability` for XGBoost; `Location`, `Total Area`, `Area Type`, `Bathrooms`, `Bedrooms`, `Balconies`, `Facing Direction` for CatBoost).
2. **Absolute Magnitude Normalization:** For each feature $i$, relative influence is computed from the absolute grouped TreeSHAP value $|\phi_i|$ normalized by the total attribution magnitude $\sum_j |\phi_j|$:
   $$\text{Relative Influence}_i (\%) = 100 \times \frac{|\phi_i|}{\sum_j |\phi_j|}$$
3. **Exact 100% Rounding:** Percentages are rounded to 1 decimal place using the largest-remainder (Hamilton) method so displayed values sum to exactly **100.0%**.
4. **Zero-Total Edge Case:** If $\sum_j |\phi_j| = 0$, the system displays `N/A` rather than inventing percentages.

#### Scientific Limitations of Relative Valuation Influence
* **Not a Percentage of Property Cost:** Influence percentages measure each feature's share of total *model attribution*, not a percentage of the property's actual market price or construction cost.
* **Magnitude Only (No Directionality):** Using $|\phi_i|$ deliberately omits whether a feature pushed the prediction above or below the model's expected baseline $E[f(X)]$, avoiding misinterpretation of SHAP baselines as citywide market averages.
* **Non-Causal Attribution:** TreeSHAP reflects how the trained XGBoost or CatBoost model relies on correlated features in historical data and does not establish real-world market causality.

> **Academic Note on Causality:** SHAP values represent mathematical feature attribution within the trained ML model, not causal real-world market impact.

---

## 6. Uncertainty Calibration (Empirical Prediction Interval)

Instead of assuming parametric normality ($y \pm 1.96 \times \text{RMSE}$), the system calculates non-parametric empirical intervals:
* **Calibration Source:** 9,620 out-of-fold training residuals from 5-fold cross-validation.
* **Frozen 90% Margin:** $\delta = \mathbf{\pm ₹69.00\text{ Lakhs}}$
* **Independent Test Evaluation (2,405 rows):** **89.23% actual coverage** (2,146 / 2,405 covered).
* **Non-Negativity:** $\text{Lower Bound} = \max(0.0, \; \hat{y} - 69.00)$.

### Price Segment Coverage (Heteroscedasticity Analysis)
* **Budget (< ₹60L, $n=916$):** 99.67% test coverage (Mean error: ₹11.61L)
* **Mid-Market (₹60L–₹120L, $n=868$):** 97.00% test coverage (Mean error: ₹18.87L)
* **Premium (₹120L–₹250L, $n=419$):** 75.89% test coverage (Mean error: ₹53.76L)
* **Luxury (> ₹250L, $n=202$):** 36.14% test coverage (Mean error: ₹170.69L)

*A single global residual interval provides conservative over-coverage on standard homes, but under-covers high-value luxury properties due to expanding variance.*

---

## 6A. Experimental Two-Tier Direction-Aware Architecture (CatBoost)

To evaluate facing direction without altering the production XGBoost pipeline, two isolated **CatBoost Regressor** models (`600` iterations, `depth=6`, `learning_rate=0.08`) were trained on genuine direction-labelled Indian residential listings (`30,565` train / `7,641` held-out test, grouped by `project_group` with `0` overlap):

* **Tier 1 — Neighbourhood-Aware CatBoost (`experiments/direction_model_catboost/catboost_direction_model.pkl`):**
  * Covers `239` verified Bengaluru localities plus `7` verified spelling aliases (`112 / 197` = **56.85%** of XGBoost frequent localities).
  * Bengaluru held-out test (`n=332`): $R^2 = 0.7077$, $\text{MAE} = ₹48.41\text{L}$, 90% OOF quantile margin $\pm ₹75.96\text{L}$ (`83.13%` Bengaluru coverage).
* **Tier 2 — City-Level CatBoost Fallback (`experiments/direction_fallback/catboost_city_direction_model.pkl`):**
  * Trained without `neighbourhood` to cover the remaining `85 / 197` (**43.15%**) Bengaluru localities (e.g., `1st Phase JP Nagar`, `Electronic City Phase II`), bringing combined two-tier coverage to **100%** of the `197` Bengaluru localities.
  * Bengaluru held-out test (`n=282`): $R^2 = 0.6456$, $\text{MAE} = ₹46.86\text{L}$, 90% OOF quantile margin $\pm ₹75.65\text{L}$ (`82.27%` Bengaluru coverage).
  * **Limitation:** City-level predictions do not account for the selected neighbourhood's individual price characteristics.

### Known Statistical Limitations (Direction-Aware Models)
* **Non-Significant Overall Gain:** In 5-fold grouped CV, adding `facing` did not produce a statistically significant accuracy improvement (Tier 1: $\Delta R^2 = +0.0166, p = 0.198$; Tier 2: $\Delta R^2 = +0.0057, p = 0.788$).
* **Sparse Bengaluru Directions:** Sample counts in Bengaluru (`n=1,410`) are heavily skewed toward `East` (`690`), `North` (`290`), `West` (`208`), and `North-East` (`131`), while `South` (`36`), `North-West` (`26`), `South-East` (`15`), and `South-West` (`14`) carry higher estimation variance.
* **Non-Causal Correlation:** Directional differences are exploratory model outputs, not proven causal market premiums or investment advice.
* **Strict Eligibility:** Restricted to `Ready To Move` apartments in `Carpet Area` or `Super Area` / `Super built-up Area`. `Plot Area`, `Built-up Area`, and `Under Construction` properties fall back to Production XGBoost.

---

## 7. API Documentation

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/` | `GET` | Serves the interactive 3-tab valuation web interface. |
| `/health` | `GET` | Readiness check returning `xgboost_ready`, `catboost_tier1_ready`, `catboost_tier2_ready`, and `wsgi_server`. |
| `/locations` | `GET` | Returns the 197 frequent Bengaluru localities. |
| `/predict` | `POST` | Single property valuation (XGBoost + optional CatBoost direction-aware estimate & model-specific SHAP/intervals). |
| `/compare` | `POST` | Two-property comparison (supports independent facing directions, automatic Tier 2 alignment for mixed tiers, absolute & percentage differences). |
| `/predict-directions` | `POST` | Runs genuine CatBoost inference across all 8 canonical directions for eligible Ready-to-Move apartments. |

---

## 7A. Quality Assurance & Production Readiness Summary (Phase 8B)
* **Automated Test Coverage (`pytest-cov`):** **90%** overall (`15/15` passed; `src/transformers.py` 100%, `src/direction_experimental.py` 97%, `src/explainability.py` 95%, `predict.py` 84%, `src/uncertainty.py` 82%).
* **ML Validation:** `104` diverse profiles × `8` directions (`832` predictions, `0` NaN/Inf/negative, `0` reproducibility mismatches) and all `197` locality routing checks passed.
* **Security:** `pip-audit` confirmed **0 CVEs** in `requirements.txt`; XSS-safe `escapeHtml()` rendering, `64 KB` payload limit (`HTTP 413`), sliding-window rate limiting (`HTTP 429`), and security headers (`CSP`, `X-Frame-Options`, `X-Content-Type-Options`, `Referrer-Policy`) verified.
* **Performance (Waitress WSGI):** `1,100` sustained requests at concurrency 10 completed with `0` HTTP 500s, `0` failed requests, and stabilized RSS memory (`255.55 MB → 263.63 MB`).
* **Real-Browser E2E (Playwright Chromium):** All 3 tabs verified across Desktop (`1440×900`), Tablet (`768×1024`), and Mobile (`390×844`) with `0` console errors and `0` horizontal overflow. *(Safari & Firefox cross-browser automation not tested locally.)*

---

## 7. How to Run the Application

### Prerequisites
* Python 3.10+
* Virtual environment (recommended)

### Installation
```bash
git clone https://github.com/Nihalmutgi/Indian-house-valuation-.git
cd Indian-house-valuation-
pip install -r requirements.txt
```

### Running the Web Service
```bash
# Development / local Waitress startup (reads PORT env var, defaults to 9696)
python predict.py

# Production WSGI startup
waitress-serve --host=0.0.0.0 --port=${PORT:-9696} predict:app
```
Open your browser and navigate to `http://localhost:9696`.

### Docker Deployment
```bash
docker build -t bengaluru-house-valuation:1.0.0 .
docker run -p 9696:9696 -e PORT=9696 -e CORS_ORIGINS=https://your-domain.example bengaluru-house-valuation:1.0.0
```

> **Public Deployment Requirements:** Configure `CORS_ORIGINS` to your production domain(s) (defaults to localhost/127.0.0.1), place Waitress behind a TLS-terminating reverse proxy with shared rate limiting, and run `pip-audit` + `bandit` in CI. Legacy `train.py` is execution-blocked to protect `model.bin`.

### Running the API Test Suite
In a separate terminal:
```bash
python predict_test.py
```

---

## 8. Project Structure

```
.
├── data/
│   ├── bengaluru_house_prices.csv   # Primary authentic Bengaluru dataset (13,320 rows)
│   ├── india_housing_prices.csv       # Rejected synthetic reference dataset (250,000 rows)
│   └── README.md
├── img/
│   ├── shap_global_summary.png        # Global feature importance chart
│   ├── shap_local_whitefield.png      # Local explanation breakdown (Whitefield)
│   └── shap_local_indiranagar.png    # Local explanation breakdown (Indiranagar)
├── src/
│   ├── __init__.py
│   ├── transformers.py                # RareCategoryGrouper custom transformer
│   ├── explainability.py              # TreeSHAP explainer engine & visualizer
│   ├── uncertainty.py                 # Out-of-fold calibrated uncertainty engine
│   └── direction_experimental.py      # Two-tier CatBoost 8-direction inference engine
├── experiments/
│   ├── direction_model_catboost/      # Tier 1 Neighbourhood-Aware CatBoost & report
│   └── direction_fallback/            # Tier 2 City-Level CatBoost fallback & report
├── qa_reports/                        # Phase 7, 8, and 8B QA & certification reports
├── templates/
│   └── index.html                     # Web valuation interface (3 modes)
├── model.bin                          # Production XGBoost pipeline artifact (293 KB)
├── predict.py                         # Flask + Waitress backend application
├── predict_test.py                    # Regression & ML integrity test suite
├── Dockerfile                         # Production container definition
├── .dockerignore                      # Excludes datasets & dev/QA artifacts from image
├── requirements.txt                   # Pinned production dependencies (0 CVEs)
├── CHANGELOG.md                       # Release history
└── README.md                          # Project documentation
```

---

## 9. Academic Disclaimer

The valuation point estimates and empirical prediction intervals generated by this system are machine learning outputs trained on historical Bengaluru real estate transactions. They serve as statistical guidance and do not constitute a formal legal appraisal, bank lending guarantee, or commercial selling price commitment.
