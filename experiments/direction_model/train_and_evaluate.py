"""
Phase 2: Isolated Experimental Direction-Aware Apartment Valuation Model
------------------------------------------------------------------------
Strictly isolated inside experiments/direction_model/.
Does NOT touch model.bin, train.py, data/bengaluru_house_prices.csv,
predict.py, or templates/index.html.
"""

import json
import os
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

# Paths (relative to project root or script location)
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "candidate" / "house_prices.csv"
OUT_DIR = Path(__file__).resolve().parent

CANONICAL_DIRECTIONS = [
    "North",
    "North-East",
    "East",
    "South-East",
    "South",
    "South-West",
    "West",
    "North-West",
]

FACING_MAP = {
    "north": "North",
    "north - east": "North-East",
    "north-east": "North-East",
    "east": "East",
    "south - east": "South-East",
    "south-east": "South-East",
    "south": "South",
    "south - west": "South-West",
    "south -west": "South-West",
    "south-west": "South-West",
    "west": "West",
    "north - west": "North-West",
    "north-west": "North-West",
}

AREA_TO_SQFT = {
    "sqft": 1.0,
    "sqm": 10.7639,
    "sqyrd": 9.0,
    "marla": 272.25,
    "acre": 43560.0,
    "kanal": 5445.0,
    "bigha": 27000.0,
    "ground": 2400.0,
    "gunta": 1089.0,
    "cent": 435.6,
}

BASELINE_FEATURES = ["city", "area_type", "total_sqft", "bhk", "bath", "balcony"]
DIRECTION_FEATURES = ["city", "area_type", "total_sqft", "bhk", "bath", "balcony", "facing"]


def normalize_facing(val):
    if pd.isna(val):
        return np.nan
    key = re.sub(r"\s+", " ", str(val).strip().lower())
    return FACING_MAP.get(key, np.nan)


def parse_price_lakhs(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    m = re.match(r"^([\d.,]+)\s*(Lac|Lakh|Cr|Crore)\b", s, flags=re.IGNORECASE)
    if not m:
        return np.nan
    num = float(m.group(1).replace(",", ""))
    unit = m.group(2).lower()
    return num * 100.0 if unit.startswith("cr") else num


def parse_area_sqft(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    m = re.match(r"^([\d.,]+)\s*([a-zA-Z]+)?", s)
    if not m:
        return np.nan
    num = float(m.group(1).replace(",", ""))
    unit = (m.group(2) or "sqft").lower()
    factor = AREA_TO_SQFT.get(unit)
    if factor is None:
        return np.nan
    return num * factor


def parse_count_field(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s == "> 10":
        return 11.0
    try:
        return float(s)
    except ValueError:
        return np.nan


def clean_dataset(csv_path: Path):
    """Load and clean candidate dataset with step-by-step audit counts."""
    counts = {}
    df = pd.read_csv(csv_path, low_memory=False)
    counts["raw_rows"] = int(len(df))

    # 1. Exact deduplication excluding Index
    cols_no_idx = [c for c in df.columns if c != "Index"]
    df = df.drop_duplicates(subset=cols_no_idx, keep="first").copy()
    counts["after_exact_dedup"] = int(len(df))

    # 2. Genuine facing-labelled records only + 8-direction normalization
    df["facing_norm"] = df["facing"].apply(normalize_facing)
    df = df[df["facing_norm"].notna()].copy()
    counts["after_facing_filter"] = int(len(df))

    # 3. Parse total property price into Lakhs INR (drop Call for Price / unparseable)
    df["price_lakhs"] = df["Amount(in rupees)"].apply(parse_price_lakhs)
    df = df[df["price_lakhs"].notna()].copy()
    counts["after_price_parse"] = int(len(df))

    # 4. Preserve Carpet vs Super Area definition & normalize area units to sqft
    has_carpet = df["Carpet Area"].notna()
    has_super = df["Super Area"].notna()
    df["area_type"] = np.where(
        has_carpet, "Carpet Area", np.where(has_super, "Super Area", None)
    )
    df["total_sqft"] = np.where(
        has_carpet,
        df["Carpet Area"].apply(parse_area_sqft),
        df["Super Area"].apply(parse_area_sqft),
    )
    df = df[df["area_type"].notna() & df["total_sqft"].notna()].copy()
    counts["after_area_parse"] = int(len(df))

    # 5. Extract BHK from property titles
    df["bhk"] = df["Title"].str.extract(r"(\d+)\s*BHK", flags=re.IGNORECASE)[0].astype(float)
    df = df[df["bhk"].notna()].copy()
    counts["after_bhk_extract"] = int(len(df))

    # 6. Parse bath & balcony (leave missing for inside-pipeline median imputation)
    df["bath"] = df["Bathroom"].apply(parse_count_field)
    df["balcony"] = df["Balcony"].apply(parse_count_field)
    df["city"] = df["location"].astype(str).str.strip().str.lower()
    df["facing"] = df["facing_norm"]

    # 7. Physical plausibility & outlier filtering
    # Compute temporary ppsf_check ONLY to catch obvious price/unit entry typos, then drop it.
    ppsf_check = (df["price_lakhs"] * 100000.0) / df["total_sqft"]
    plausible_mask = (
        (df["total_sqft"] >= 150.0)
        & (df["total_sqft"] <= 15000.0)
        & (df["bhk"] >= 1.0)
        & (df["bhk"] <= 10.0)
        & ((df["total_sqft"] / df["bhk"]) >= 150.0)
        & (df["bath"].isna() | ((df["bath"] >= 1.0) & (df["bath"] <= 10.0) & (df["bath"] <= df["bhk"] + 3.0)))
        & (df["balcony"].isna() | ((df["balcony"] >= 0.0) & (df["balcony"] <= 10.0)))
        & (df["price_lakhs"] >= 5.0)
        & (df["price_lakhs"] <= 6000.0)
        & (ppsf_check >= 1000.0)
        & (ppsf_check <= 100000.0)
    )
    df = df[plausible_mask].copy()
    counts["after_outlier_filter"] = int(len(df))

    # 8. Address near-duplicate leakage prior to any data split
    df = df.drop_duplicates(
        subset=["city", "Title", "price_lakhs", "area_type", "total_sqft", "facing"],
        keep="first",
    ).copy()
    counts["after_title_near_dedup"] = int(len(df))

    has_desc = df["Description"].notna()
    df_desc = df[has_desc].drop_duplicates(
        subset=["city", "Description", "price_lakhs", "total_sqft", "facing"],
        keep="first",
    )
    df = pd.concat([df_desc, df[~has_desc]], ignore_index=True)
    counts["after_desc_near_dedup"] = int(len(df))

    # Final schema: strictly drop Price (in rupees), Furnishing, Description, Title, etc.
    keep_cols = ["city", "area_type", "total_sqft", "bhk", "bath", "balcony", "facing", "price_lakhs"]
    df_clean = df[keep_cols].reset_index(drop=True)
    counts["final_cleaned_rows"] = int(len(df_clean))
    return df_clean, counts


def build_pipeline(use_facing: bool) -> Pipeline:
    cat_cols = ["city", "area_type", "facing"] if use_facing else ["city", "area_type"]
    num_cols = ["total_sqft", "bhk", "bath", "balcony"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    model = XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def regression_metrics(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"r2": round(r2, 4), "mae": round(mae, 2), "rmse": round(rmse, 2), "n": int(len(y_true))}


def stratified_split(df_clean: pd.DataFrame):
    """Stratify by (city, facing) when stratum >= 5, else fallback to facing."""
    combo = df_clean["city"] + "__" + df_clean["facing"]
    vc = combo.value_counts()
    strat_key = np.where(combo.map(vc) >= 5, combo, df_clean["facing"])
    train_idx, test_idx = train_test_split(
        df_clean.index, test_size=0.2, random_state=42, stratify=strat_key
    )
    return df_clean.loc[train_idx].reset_index(drop=True), df_clean.loc[test_idx].reset_index(drop=True)


def run_experiment():
    print("1. Cleaning dataset...")
    df_clean, counts = clean_dataset(DATA_PATH)
    print("Cleaning pipeline counts:", json.dumps(counts, indent=2))

    # Split identically for Model A and Model B
    train_df, test_df = stratified_split(df_clean)
    y_train = train_df["price_lakhs"].values
    y_test = test_df["price_lakhs"].values

    X_train_a = train_df[BASELINE_FEATURES]
    X_test_a = test_df[BASELINE_FEATURES]
    X_train_b = train_df[DIRECTION_FEATURES]
    X_test_b = test_df[DIRECTION_FEATURES]

    print(f"\nSplit sizes: Train={len(train_df)}, Test={len(test_df)}")
    print(f"Bengaluru counts: Train={(train_df['city']=='bangalore').sum()}, Test={(test_df['city']=='bangalore').sum()}")

    # 2. 5-Fold Stratified Cross-Validation (identical splits on train_df)
    print("\n2. Running 5-Fold Stratified CV on training set...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_pred_a = np.zeros(len(train_df))
    oof_pred_b = np.zeros(len(train_df))
    fold_metrics_a = []
    fold_metrics_b = []
    fold_blr_a = []
    fold_blr_b = []
    fold_models_b = []

    for fold_idx, (tr_i, val_i) in enumerate(skf.split(train_df, train_df["facing"]), start=1):
        pipe_a = build_pipeline(use_facing=False)
        pipe_b = build_pipeline(use_facing=True)

        pipe_a.fit(X_train_a.iloc[tr_i], y_train[tr_i])
        pipe_b.fit(X_train_b.iloc[tr_i], y_train[tr_i])

        val_pred_a = pipe_a.predict(X_train_a.iloc[val_i])
        val_pred_b = pipe_b.predict(X_train_b.iloc[val_i])

        oof_pred_a[val_i] = val_pred_a
        oof_pred_b[val_i] = val_pred_b

        fold_metrics_a.append(regression_metrics(y_train[val_i], val_pred_a))
        fold_metrics_b.append(regression_metrics(y_train[val_i], val_pred_b))

        val_blr_mask = (train_df.iloc[val_i]["city"] == "bangalore").values
        if val_blr_mask.sum() > 0:
            fold_blr_a.append(regression_metrics(y_train[val_i][val_blr_mask], val_pred_a[val_blr_mask]))
            fold_blr_b.append(regression_metrics(y_train[val_i][val_blr_mask], val_pred_b[val_blr_mask]))

        fold_models_b.append(pipe_b)

    # Paired fold-level t-tests
    r2_a = [m["r2"] for m in fold_metrics_a]
    r2_b = [m["r2"] for m in fold_metrics_b]
    mae_a = [m["mae"] for m in fold_metrics_a]
    mae_b = [m["mae"] for m in fold_metrics_b]
    rmse_a = [m["rmse"] for m in fold_metrics_a]
    rmse_b = [m["rmse"] for m in fold_metrics_b]

    t_r2, p_r2 = stats.ttest_rel(r2_b, r2_a)
    t_mae, p_mae = stats.ttest_rel(mae_b, mae_a)
    t_rmse, p_rmse = stats.ttest_rel(rmse_b, rmse_a)

    # 3. Fit final Model A & Model B on full training set
    print("\n3. Training final Model A (Baseline) and Model B (Direction-Aware)...")
    model_a = build_pipeline(use_facing=False)
    model_b = build_pipeline(use_facing=True)
    model_a.fit(X_train_a, y_train)
    model_b.fit(X_train_b, y_train)

    with open(OUT_DIR / "baseline_model.pkl", "wb") as f:
        pickle.dump(model_a, f)
    with open(OUT_DIR / "direction_model.pkl", "wb") as f:
        pickle.dump(model_b, f)

    test_pred_a = model_a.predict(X_test_a)
    test_pred_b = model_b.predict(X_test_b)

    # Overall test metrics
    test_overall_a = regression_metrics(y_test, test_pred_a)
    test_overall_b = regression_metrics(y_test, test_pred_b)

    # Bengaluru test & OOF metrics
    test_blr_mask = (test_df["city"] == "bangalore").values
    train_blr_mask = (train_df["city"] == "bangalore").values
    test_blr_a = regression_metrics(y_test[test_blr_mask], test_pred_a[test_blr_mask])
    test_blr_b = regression_metrics(y_test[test_blr_mask], test_pred_b[test_blr_mask])
    oof_blr_a = regression_metrics(y_train[train_blr_mask], oof_pred_a[train_blr_mask])
    oof_blr_b = regression_metrics(y_train[train_blr_mask], oof_pred_b[train_blr_mask])

    # Per-direction test metrics (All-India test & All-India OOF, plus Bengaluru OOF+Test combined)
    per_dir_test = {}
    per_dir_oof = {}
    for d in CANONICAL_DIRECTIONS:
        m_test = (test_df["facing"] == d).values
        m_oof = (train_df["facing"] == d).values
        per_dir_test[d] = {
            "model_a": regression_metrics(y_test[m_test], test_pred_a[m_test]),
            "model_b": regression_metrics(y_test[m_test], test_pred_b[m_test]),
        }
        per_dir_oof[d] = {
            "model_a": regression_metrics(y_train[m_oof], oof_pred_a[m_oof]),
            "model_b": regression_metrics(y_train[m_oof], oof_pred_b[m_oof]),
        }

    # Bengaluru per-direction (report OOF + Test separately, and sample counts)
    blr_all_eval_df = pd.concat(
        [
            train_df[train_blr_mask].assign(y_true=y_train[train_blr_mask], pred_a=oof_pred_a[train_blr_mask], pred_b=oof_pred_b[train_blr_mask]),
            test_df[test_blr_mask].assign(y_true=y_test[test_blr_mask], pred_a=test_pred_a[test_blr_mask], pred_b=test_pred_b[test_blr_mask]),
        ],
        ignore_index=True,
    )
    blr_per_dir = {}
    for d in CANONICAL_DIRECTIONS:
        sub = blr_all_eval_df[blr_all_eval_df["facing"] == d]
        n_tr = int(((train_df["city"] == "bangalore") & (train_df["facing"] == d)).sum())
        n_te = int(((test_df["city"] == "bangalore") & (test_df["facing"] == d)).sum())
        if len(sub) >= 15:
            blr_per_dir[d] = {
                "train_n": n_tr,
                "test_n": n_te,
                "total_n": int(len(sub)),
                "model_a_out_of_sample": regression_metrics(sub["y_true"], sub["pred_a"]),
                "model_b_out_of_sample": regression_metrics(sub["y_true"], sub["pred_b"]),
                "sufficient_for_r2": True,
            }
        else:
            blr_per_dir[d] = {
                "train_n": n_tr,
                "test_n": n_te,
                "total_n": int(len(sub)),
                "mae_a": round(float(mean_absolute_error(sub["y_true"], sub["pred_a"])), 2) if len(sub) else None,
                "mae_b": round(float(mean_absolute_error(sub["y_true"], sub["pred_b"])), 2) if len(sub) else None,
                "sufficient_for_r2": False,
                "note": "Too few Bengaluru records (n < 15) for reliable per-direction R2.",
            }

    # 4. Empirical 90% OOF Prediction Interval Calibration & Test Coverage
    abs_res_a = np.abs(y_train - oof_pred_a)
    abs_res_b = np.abs(y_train - oof_pred_b)
    q90_a = float(np.quantile(abs_res_a, 0.90))
    q90_b = float(np.quantile(abs_res_b, 0.90))

    cov_test_a = float(np.mean(np.abs(y_test - test_pred_a) <= q90_a))
    cov_test_b = float(np.mean(np.abs(y_test - test_pred_b) <= q90_b))
    cov_blr_a = float(np.mean(np.abs(y_test[test_blr_mask] - test_pred_a[test_blr_mask]) <= q90_a))
    cov_blr_b = float(np.mean(np.abs(y_test[test_blr_mask] - test_pred_b[test_blr_mask]) <= q90_b))

    # 5. SHAP Analysis on Model B (held-out test set)
    print("\n4. Running TreeSHAP analysis on Model B...")
    pre_b = model_b.named_steps["preprocessor"]
    xgb_b = model_b.named_steps["model"]
    feat_names = pre_b.get_feature_names_out()

    X_test_b_trans = pre_b.transform(X_test_b)
    explainer = shap.TreeExplainer(xgb_b)
    shap_vals_test = explainer.shap_values(X_test_b_trans)

    group_map = {
        "City": [i for i, n in enumerate(feat_names) if n.startswith("cat__city_")],
        "Total SqFt": [i for i, n in enumerate(feat_names) if n == "num__total_sqft"],
        "Bathrooms": [i for i, n in enumerate(feat_names) if n == "num__bath"],
        "BHK": [i for i, n in enumerate(feat_names) if n == "num__bhk"],
        "Area Type": [i for i, n in enumerate(feat_names) if n.startswith("cat__area_type_")],
        "Balconies": [i for i, n in enumerate(feat_names) if n == "num__balcony"],
        "Facing Direction": [i for i, n in enumerate(feat_names) if n.startswith("cat__facing_")],
    }

    global_shap = {}
    global_shap_blr = {}
    for gname, idxs in group_map.items():
        group_sum = np.sum(shap_vals_test[:, idxs], axis=1)
        global_shap[gname] = round(float(np.mean(np.abs(group_sum))), 3)
        global_shap_blr[gname] = round(float(np.mean(np.abs(group_sum[test_blr_mask]))), 3)

    # Net facing SHAP contribution per direction on test set (all-India & Bengaluru)
    facing_idxs = group_map["Facing Direction"]
    test_facing_shap = np.sum(shap_vals_test[:, facing_idxs], axis=1)
    shap_by_dir_all = {}
    shap_by_dir_blr = {}
    for d in CANONICAL_DIRECTIONS:
        m_all = (test_df["facing"] == d).values
        m_blr = m_all & test_blr_mask
        shap_by_dir_all[d] = {
            "n": int(m_all.sum()),
            "mean_shap_lakhs": round(float(np.mean(test_facing_shap[m_all])), 3),
            "std_shap_lakhs": round(float(np.std(test_facing_shap[m_all])), 3),
        }
        shap_by_dir_blr[d] = {
            "n": int(m_blr.sum()),
            "mean_shap_lakhs": round(float(np.mean(test_facing_shap[m_blr])), 3) if m_blr.sum() > 0 else None,
        }

    # 6. Counterfactual 8-Direction Predictions (holding all other features constant)
    print("\n5. Evaluating 8-direction counterfactual predictions & fold stability...")
    test_profiles = {
        "bengaluru_3bhk_1500_super": {
            "city": "bangalore", "area_type": "Super Area", "total_sqft": 1500.0, "bhk": 3.0, "bath": 3.0, "balcony": 2.0
        },
        "bengaluru_2bhk_1000_carpet": {
            "city": "bangalore", "area_type": "Carpet Area", "total_sqft": 1000.0, "bhk": 2.0, "bath": 2.0, "balcony": 1.0
        },
        "mumbai_2bhk_850_carpet": {
            "city": "mumbai", "area_type": "Carpet Area", "total_sqft": 850.0, "bhk": 2.0, "bath": 2.0, "balcony": 1.0
        },
        "gurgaon_3bhk_1800_super": {
            "city": "gurgaon", "area_type": "Super Area", "total_sqft": 1800.0, "bhk": 3.0, "bath": 3.0, "balcony": 2.0
        },
    }

    counterfactuals = {}
    for pname, prof in test_profiles.items():
        base_pred_a = float(model_a.predict(pd.DataFrame([prof]))[0])
        dir_preds = {}
        for d in CANONICAL_DIRECTIONS:
            row = {**prof, "facing": d}
            dir_preds[d] = round(float(model_b.predict(pd.DataFrame([row]))[0]), 2)
        spread = round(max(dir_preds.values()) - min(dir_preds.values()), 2)
        counterfactuals[pname] = {
            "baseline_model_a_pred_lakhs": round(base_pred_a, 2),
            "model_b_predictions_lakhs": dir_preds,
            "max_direction": max(dir_preds, key=dir_preds.get),
            "min_direction": min(dir_preds, key=dir_preds.get),
            "spread_lakhs": spread,
        }

    # Fold-to-fold stability on bengaluru_3bhk_1500_super and gurgaon_3bhk_1800_super
    fold_stability = {}
    for pname in ["bengaluru_3bhk_1500_super", "gurgaon_3bhk_1800_super"]:
        prof = test_profiles[pname]
        rows = [{**prof, "facing": d} for d in CANONICAL_DIRECTIONS]
        df_prof = pd.DataFrame(rows)
        fold_preds = np.array([fm.predict(df_prof) for fm in fold_models_b])  # shape (5, 8)
        # Centered relative to each fold's mean across 8 directions
        fold_centered = fold_preds - fold_preds.mean(axis=1, keepdims=True)
        # Pairwise rank correlation across folds (Spearman between fold i and fold j)
        corrs = []
        for i in range(5):
            for j in range(i + 1, 5):
                r, _ = stats.spearmanr(fold_preds[i], fold_preds[j])
                corrs.append(float(r) if not np.isnan(r) else 0.0)
        fold_stability[pname] = {
            "per_direction_mean_pred": {
                d: round(float(fold_preds[:, idx].mean()), 2) for idx, d in enumerate(CANONICAL_DIRECTIONS)
            },
            "per_direction_centered_effect_mean_std": {
                d: {
                    "mean_diff_from_8dir_avg": round(float(fold_centered[:, idx].mean()), 2),
                    "std_across_folds": round(float(fold_centered[:, idx].std(ddof=1)), 2),
                }
                for idx, d in enumerate(CANONICAL_DIRECTIONS)
            },
            "fold_spreads_lakhs": [round(float(fp.max() - fp.min()), 2) for fp in fold_preds],
            "mean_pairwise_rank_spearman": round(float(np.mean(corrs)), 3),
        }

    # Local SHAP explanation for Bengaluru 3 BHK 1500 sqft East vs South-West
    local_shap_examples = {}
    for d in ["East", "North", "South-West"]:
        row = {**test_profiles["bengaluru_3bhk_1500_super"], "facing": d}
        Xt = pre_b.transform(pd.DataFrame([row]))
        sv = explainer.shap_values(Xt)[0]
        base_v = float(explainer.expected_value[0] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value)
        local_shap_examples[d] = {
            "predicted_lakhs": round(float(xgb_b.predict(Xt)[0]), 2),
            "base_value_lakhs": round(base_v, 2),
            "contributions": {
                gname: round(float(np.sum(sv[idxs])), 2) for gname, idxs in group_map.items()
            },
        }

    # City-level distribution summary
    city_counts = df_clean["city"].value_counts()
    facing_counts_all = df_clean["facing"].value_counts().reindex(CANONICAL_DIRECTIONS).to_dict()
    facing_counts_blr = (
        df_clean[df_clean["city"] == "bangalore"]["facing"]
        .value_counts()
        .reindex(CANONICAL_DIRECTIONS, fill_value=0)
        .to_dict()
    )

    report = {
        "cleaning_pipeline_counts": counts,
        "dataset_summary": {
            "unique_cities": int(df_clean["city"].nunique()),
            "top_10_cities": {k: int(v) for k, v in city_counts.head(10).items()},
            "area_type_counts": {k: int(v) for k, v in df_clean["area_type"].value_counts().items()},
            "facing_counts_all_india": {k: int(v) for k, v in facing_counts_all.items()},
            "facing_counts_bengaluru": {k: int(v) for k, v in facing_counts_blr.items()},
            "balcony_missing_count": int(df_clean["balcony"].isna().sum()),
            "bath_missing_count": int(df_clean["bath"].isna().sum()),
            "price_lakhs_describe": {
                k: round(float(v), 2) for k, v in df_clean["price_lakhs"].describe().items()
            },
        },
        "split_info": {
            "train_n": int(len(train_df)),
            "test_n": int(len(test_df)),
            "train_blr_n": int(train_blr_mask.sum()),
            "test_blr_n": int(test_blr_mask.sum()),
        },
        "cv_5fold_all_india": {
            "folds_model_a": fold_metrics_a,
            "folds_model_b": fold_metrics_b,
            "mean_model_a": {
                "r2": round(float(np.mean(r2_a)), 4),
                "mae": round(float(np.mean(mae_a)), 2),
                "rmse": round(float(np.mean(rmse_a)), 2),
            },
            "mean_model_b": {
                "r2": round(float(np.mean(r2_b)), 4),
                "mae": round(float(np.mean(mae_b)), 2),
                "rmse": round(float(np.mean(rmse_b)), 2),
            },
            "oof_model_a": regression_metrics(y_train, oof_pred_a),
            "oof_model_b": regression_metrics(y_train, oof_pred_b),
            "paired_ttest_b_minus_a": {
                "delta_r2_mean": round(float(np.mean(np.array(r2_b) - np.array(r2_a))), 5),
                "r2_t_stat": round(float(t_r2), 3),
                "r2_p_value": round(float(p_r2), 5),
                "delta_mae_mean": round(float(np.mean(np.array(mae_b) - np.array(mae_a))), 3),
                "mae_t_stat": round(float(t_mae), 3),
                "mae_p_value": round(float(p_mae), 5),
                "delta_rmse_mean": round(float(np.mean(np.array(rmse_b) - np.array(rmse_a))), 3),
                "rmse_t_stat": round(float(t_rmse), 3),
                "rmse_p_value": round(float(p_rmse), 5),
            },
        },
        "held_out_test_all_india": {
            "model_a": test_overall_a,
            "model_b": test_overall_b,
        },
        "bengaluru_performance": {
            "cv_5fold_mean_a": {
                "r2": round(float(np.mean([m["r2"] for m in fold_blr_a])), 4),
                "mae": round(float(np.mean([m["mae"] for m in fold_blr_a])), 2),
                "rmse": round(float(np.mean([m["rmse"] for m in fold_blr_a])), 2),
            },
            "cv_5fold_mean_b": {
                "r2": round(float(np.mean([m["r2"] for m in fold_blr_b])), 4),
                "mae": round(float(np.mean([m["mae"] for m in fold_blr_b])), 2),
                "rmse": round(float(np.mean([m["rmse"] for m in fold_blr_b])), 2),
            },
            "oof_model_a": oof_blr_a,
            "oof_model_b": oof_blr_b,
            "test_model_a": test_blr_a,
            "test_model_b": test_blr_b,
            "per_direction_out_of_sample": blr_per_dir,
        },
        "per_direction_test_all_india": per_dir_test,
        "per_direction_oof_all_india": per_dir_oof,
        "uncertainty_90pct_oof": {
            "q90_margin_lakhs_model_a": round(q90_a, 2),
            "q90_margin_lakhs_model_b": round(q90_b, 2),
            "test_coverage_model_a": round(cov_test_a, 4),
            "test_coverage_model_b": round(cov_test_b, 4),
            "bengaluru_test_coverage_model_a": round(cov_blr_a, 4),
            "bengaluru_test_coverage_model_b": round(cov_blr_b, 4),
        },
        "shap_analysis": {
            "global_mean_abs_shap_all_test": global_shap,
            "global_mean_abs_shap_blr_test": global_shap_blr,
            "net_facing_shap_by_direction_test_all": shap_by_dir_all,
            "net_facing_shap_by_direction_test_blr": shap_by_dir_blr,
            "local_bengaluru_examples": local_shap_examples,
        },
        "counterfactual_8dir_predictions": counterfactuals,
        "fold_stability_analysis": fold_stability,
    }

    report_path = OUT_DIR / "evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved artifacts to {OUT_DIR}:")
    print(f"  - baseline_model.pkl")
    print(f"  - direction_model.pkl")
    print(f"  - evaluation_report.json")
    print("\n=== SUMMARY ===")
    print("All-India CV Mean  A:", report["cv_5fold_all_india"]["mean_model_a"], "| B:", report["cv_5fold_all_india"]["mean_model_b"])
    print("All-India Test     A:", test_overall_a, "| B:", test_overall_b)
    print("Bengaluru Test     A:", test_blr_a, "| B:", test_blr_b)
    print("Bengaluru OOF      A:", oof_blr_a, "| B:", oof_blr_b)
    print("Global SHAP (All):", global_shap)
    print("Fold Stability (BLR 3BHK):", fold_stability["bengaluru_3bhk_1500_super"]["mean_pairwise_rank_spearman"])


if __name__ == "__main__":
    run_experiment()
