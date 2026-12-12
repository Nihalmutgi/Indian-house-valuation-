"""
Phase 6: Experimental City-Level CatBoost Fallback Model & Locality Coverage Audit
----------------------------------------------------------------------------------
Strictly isolated inside experiments/direction_fallback/.
Does NOT modify model.bin, train.py, predict.py, templates/index.html, or
experiments/direction_model_catboost/.
"""

import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from experiments.direction_model_catboost.train_and_evaluate import (
    CANONICAL_DIRECTIONS,
    load_and_prepare_dataset,
)
from src.direction_experimental import VERIFIED_BENGALURU_NEIGHBOURHOODS

CITY_BASELINE_FEATURES = ["city", "area_type", "total_sqft", "bhk", "bath", "balcony"]
CITY_DIRECTION_FEATURES = ["city", "area_type", "total_sqft", "bhk", "bath", "balcony", "facing"]
CAT_COLS_A = ["city", "area_type"]
CAT_COLS_B = ["city", "area_type", "facing"]

# Strictly verified spelling/whitespace variants (never substituting distinct localities)
SAFE_LOCALITY_ALIASES = {
    "battarahalli": "Bhattarahalli",
    "dodda nekkundi": "Doddanekundi",
    "kankpura road": "kanakapura road",
    "kanakpura road": "kanakapura road",
    "kodigehaali": "Kodigehalli",
    "kothannur": "Kothanur",
    "margondanahalli": "Maragondanahalli",
    "raja rajeshwari nagar": "Rajarajeshwari nagar",
    "sarjapur road": "Sarjapur Road",
}


def regression_metrics(y_true, y_pred):
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "n": int(len(y_true)),
    }


def build_catboost():
    return CatBoostRegressor(
        iterations=600,
        depth=6,
        learning_rate=0.08,
        loss_function="RMSE",
        random_seed=42,
        verbose=0,
        allow_writing_files=False,
    )


def audit_locality_coverage():
    with open(BASE_DIR / "model.bin", "rb") as f:
        xgb_pipe = pickle.load(f)
    xgb_frequent = sorted(
        list(xgb_pipe.named_steps["preprocessor"].named_steps["rare_grouper"].frequent_categories_)
    )

    cb_lower = {loc.lower(): loc for loc in VERIFIED_BENGALURU_NEIGHBOURHOODS}

    exact_matches = []
    alias_matches = {}
    fallback_needed = []

    for loc in xgb_frequent:
        norm = re.sub(r"\s+", " ", loc.strip()).lower()
        if norm in cb_lower:
            exact_matches.append(loc)
        elif norm in SAFE_LOCALITY_ALIASES and SAFE_LOCALITY_ALIASES[norm].lower() in cb_lower:
            alias_matches[loc] = SAFE_LOCALITY_ALIASES[norm]
        else:
            fallback_needed.append(loc)

    n_total = len(xgb_frequent)
    n_exact = len(exact_matches)
    n_alias = len(alias_matches)
    n_neighbourhood = n_exact + n_alias
    n_fallback = len(fallback_needed)

    return {
        "xgboost_frequent_total": n_total,
        "catboost_verified_total": len(VERIFIED_BENGALURU_NEIGHBOURHOODS),
        "exact_matches_count": n_exact,
        "exact_matches_pct": round(100.0 * n_exact / n_total, 2),
        "safe_alias_matches_count": n_alias,
        "safe_alias_matches": alias_matches,
        "neighbourhood_tier_total_count": n_neighbourhood,
        "neighbourhood_tier_pct": round(100.0 * n_neighbourhood / n_total, 2),
        "city_fallback_tier_count": n_fallback,
        "city_fallback_tier_pct": round(100.0 * n_fallback / n_total, 2),
        "combined_two_tier_coverage_pct": 100.0,
        "sample_fallback_localities": fallback_needed[:25],
    }


def main():
    print("1. Auditing locality coverage between XGBoost (model.bin) and CatBoost...")
    locality_audit = audit_locality_coverage()
    print(
        f"   XGBoost frequent: {locality_audit['xgboost_frequent_total']} | "
        f"Exact: {locality_audit['exact_matches_count']} | "
        f"Safe aliases: {locality_audit['safe_alias_matches_count']} | "
        f"Neighbourhood tier: {locality_audit['neighbourhood_tier_pct']}% | "
        f"City fallback tier: {locality_audit['city_fallback_tier_pct']}%"
    )

    print("2. Loading cleaned candidate dataset & applying identical grouped split...")
    df = load_and_prepare_dataset()

    # Reconstruct exact same 80/20 StratifiedGroupKFold split as direction_model_catboost
    df["strat_key"] = df["city"].astype(str) + "_" + df["facing"].astype(str)
    vc = df["strat_key"].value_counts()
    df["strat_key_safe"] = np.where(df["strat_key"].map(vc) >= 5, df["strat_key"], "other")

    sgkf_split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(sgkf_split.split(df, df["strat_key_safe"], groups=df["project_group"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    y_train = train_df["price_lakhs"].values
    y_test = test_df["price_lakhs"].values

    print(f"   Train: {len(train_df)} | Test: {len(test_df)} | Group overlap: {len(set(train_df['project_group']) & set(test_df['project_group']))}")

    print("3. Running 5-fold grouped CV for City-Level Model A (no facing) vs Model B (with facing)...")
    vc_tr = train_df["strat_key"].value_counts()
    train_df["strat_key_cv"] = np.where(train_df["strat_key"].map(vc_tr) >= 5, train_df["strat_key"], "other")
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    oof_a = np.zeros(len(train_df))
    oof_b = np.zeros(len(train_df))
    fold_a, fold_b = [], []
    fold_blr_a, fold_blr_b = [], []
    fold_models_b = []

    for fold, (tr_i, val_i) in enumerate(cv.split(train_df, train_df["strat_key_cv"], groups=train_df["project_group"]), 1):
        tr_sub = train_df.iloc[tr_i]
        val_sub = train_df.iloc[val_i]

        cb_a = build_catboost()
        cb_b = build_catboost()
        cb_a.fit(Pool(tr_sub[CITY_BASELINE_FEATURES], y_train[tr_i], cat_features=CAT_COLS_A))
        cb_b.fit(Pool(tr_sub[CITY_DIRECTION_FEATURES], y_train[tr_i], cat_features=CAT_COLS_B))

        p_a = cb_a.predict(Pool(val_sub[CITY_BASELINE_FEATURES], cat_features=CAT_COLS_A))
        p_b = cb_b.predict(Pool(val_sub[CITY_DIRECTION_FEATURES], cat_features=CAT_COLS_B))

        oof_a[val_i] = p_a
        oof_b[val_i] = p_b
        fold_a.append(regression_metrics(y_train[val_i], p_a))
        fold_b.append(regression_metrics(y_train[val_i], p_b))

        blr_val = (val_sub["city"] == "bangalore").values
        if blr_val.sum() > 0:
            fold_blr_a.append(regression_metrics(y_train[val_i][blr_val], p_a[blr_val]))
            fold_blr_b.append(regression_metrics(y_train[val_i][blr_val], p_b[blr_val]))

        fold_models_b.append(cb_b)

    r2_a = [m["r2"] for m in fold_a]
    r2_b = [m["r2"] for m in fold_b]
    mae_a = [m["mae"] for m in fold_a]
    mae_b = [m["mae"] for m in fold_b]
    t_r2, p_r2 = stats.ttest_rel(r2_b, r2_a)
    t_mae, p_mae = stats.ttest_rel(mae_b, mae_a)

    print("4. Fitting final City-Level CatBoost models on full grouped training set...")
    final_a = build_catboost().fit(Pool(train_df[CITY_BASELINE_FEATURES], y_train, cat_features=CAT_COLS_A))
    final_b = build_catboost().fit(Pool(train_df[CITY_DIRECTION_FEATURES], y_train, cat_features=CAT_COLS_B))

    with open(OUT_DIR / "catboost_city_baseline_model.pkl", "wb") as f:
        pickle.dump(final_a, f)
    with open(OUT_DIR / "catboost_city_direction_model.pkl", "wb") as f:
        pickle.dump(final_b, f)

    test_pred_a = final_a.predict(Pool(test_df[CITY_BASELINE_FEATURES], cat_features=CAT_COLS_A))
    test_pred_b = final_b.predict(Pool(test_df[CITY_DIRECTION_FEATURES], cat_features=CAT_COLS_B))

    test_blr_mask = (test_df["city"] == "bangalore").values
    train_blr_mask = (train_df["city"] == "bangalore").values

    # 90% OOF uncertainty margin
    abs_res_b = np.abs(y_train - oof_b)
    q90_margin_b = float(np.quantile(abs_res_b, 0.90))
    cov_all_b = float(np.mean(np.abs(y_test - test_pred_b) <= q90_margin_b))
    cov_blr_b = float(np.mean(np.abs(y_test[test_blr_mask] - test_pred_b[test_blr_mask]) <= q90_margin_b))

    # Bengaluru OOS per direction
    blr_eval_df = pd.concat([
        train_df[train_blr_mask].assign(y_true=y_train[train_blr_mask], pred_a=oof_a[train_blr_mask], pred_b=oof_b[train_blr_mask]),
        test_df[test_blr_mask].assign(y_true=y_test[test_blr_mask], pred_a=test_pred_a[test_blr_mask], pred_b=test_pred_b[test_blr_mask]),
    ], ignore_index=True)

    per_dir_blr = {}
    for d in CANONICAL_DIRECTIONS:
        sub = blr_eval_df[blr_eval_df["facing"] == d]
        n = len(sub)
        if n >= 15:
            per_dir_blr[d] = {
                "total_n": int(n),
                "sufficient_for_r2": True,
                "catboost_city_a": regression_metrics(sub["y_true"], sub["pred_a"]),
                "catboost_city_b": regression_metrics(sub["y_true"], sub["pred_b"]),
            }
        else:
            per_dir_blr[d] = {
                "total_n": int(n),
                "sufficient_for_r2": False,
                "mae_a": round(float(mean_absolute_error(sub["y_true"], sub["pred_a"])), 2),
                "mae_b": round(float(mean_absolute_error(sub["y_true"], sub["pred_b"])), 2),
            }

    # SHAP on Bengaluru test set
    blr_test_pool = Pool(test_df[test_blr_mask][CITY_DIRECTION_FEATURES], cat_features=CAT_COLS_B)
    shap_blr = final_b.get_feature_importance(blr_test_pool, type="ShapValues")[:, :-1]
    mean_abs_shap_blr = {
        feat: round(float(np.mean(np.abs(shap_blr[:, i]))), 3)
        for i, feat in enumerate(CITY_DIRECTION_FEATURES)
    }

    # Counterfactual 8-direction stability across 5 folds for Bengaluru profiles
    profiles = {
        "blr_2bhk_1000_carpet": {"city": "bangalore", "area_type": "Carpet Area", "total_sqft": 1000.0, "bhk": 2.0, "bath": 2.0, "balcony": 1.0},
        "blr_3bhk_1500_super": {"city": "bangalore", "area_type": "Super Area", "total_sqft": 1500.0, "bhk": 3.0, "bath": 2.0, "balcony": 2.0},
    }
    stability = {}
    for pname, base_row in profiles.items():
        cf_df = pd.DataFrame([{**base_row, "facing": d} for d in CANONICAL_DIRECTIONS], columns=CITY_DIRECTION_FEATURES)
        cf_pool = Pool(cf_df, cat_features=CAT_COLS_B)
        fold_preds = np.array([m.predict(cf_pool) for m in fold_models_b])  # shape (5, 8)
        spreads = [round(float(fp.max() - fp.min()), 2) for fp in fold_preds]
        corrs = []
        for i in range(len(fold_preds)):
            for j in range(i + 1, len(fold_preds)):
                rho, _ = stats.spearmanr(fold_preds[i], fold_preds[j])
                corrs.append(float(rho))
        stability[pname] = {
            "fold_spreads_lakhs": spreads,
            "mean_spread_lakhs": round(float(np.mean(spreads)), 2),
            "mean_pairwise_spearman": round(float(np.mean(corrs)), 3),
        }

    report = {
        "locality_coverage_audit": locality_audit,
        "city_fallback_5fold_cv": {
            "mean_model_a_no_facing": {
                "r2": round(float(np.mean(r2_a)), 4),
                "mae": round(float(np.mean(mae_a)), 2),
                "rmse": round(float(np.mean([m["rmse"] for m in fold_a])), 2),
            },
            "mean_model_b_with_facing": {
                "r2": round(float(np.mean(r2_b)), 4),
                "mae": round(float(np.mean(mae_b)), 2),
                "rmse": round(float(np.mean([m["rmse"] for m in fold_b])), 2),
            },
            "paired_ttest_b_minus_a": {
                "delta_r2_mean": round(float(np.mean(np.array(r2_b) - np.array(r2_a))), 5),
                "r2_p_value": round(float(p_r2), 5),
                "delta_mae_mean": round(float(np.mean(np.array(mae_b) - np.array(mae_a))), 3),
                "mae_p_value": round(float(p_mae), 5),
            },
        },
        "held_out_grouped_test": {
            "all_india_a": regression_metrics(y_test, test_pred_a),
            "all_india_b": regression_metrics(y_test, test_pred_b),
            "bengaluru_a": regression_metrics(y_test[test_blr_mask], test_pred_a[test_blr_mask]),
            "bengaluru_b": regression_metrics(y_test[test_blr_mask], test_pred_b[test_blr_mask]),
        },
        "bengaluru_oof_performance": {
            "oof_a": regression_metrics(y_train[train_blr_mask], oof_a[train_blr_mask]),
            "oof_b": regression_metrics(y_train[train_blr_mask], oof_b[train_blr_mask]),
            "per_direction_oos": per_dir_blr,
        },
        "uncertainty_90pct_oof": {
            "q90_margin_lakhs_b": round(q90_margin_b, 2),
            "test_coverage_all_b": round(cov_all_b, 4),
            "test_coverage_blr_b": round(cov_blr_b, 4),
        },
        "shap_bengaluru_test_mean_abs": mean_abs_shap_blr,
        "counterfactual_stability_5fold": stability,
    }

    with open(OUT_DIR / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("5. Saved evaluation_report.json and models in experiments/direction_fallback/!")


if __name__ == "__main__":
    main()

