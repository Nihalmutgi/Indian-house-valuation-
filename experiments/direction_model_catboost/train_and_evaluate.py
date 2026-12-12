"""
Phase 3: Final Direction-Aware Model Feasibility Experiment (CatBoost + Grouped CV)
---------------------------------------------------------------------------------
Strictly isolated inside experiments/direction_model_catboost/.
Does NOT touch model.bin, train.py, data/bengaluru_house_prices.csv,
predict.py, templates/index.html, or experiments/direction_model/.
"""

import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parents[2]
CANDIDATE_DATA_PATH = BASE_DIR / "data" / "candidate" / "house_prices.csv"
ORIG_BLR_DATA_PATH = BASE_DIR / "data" / "bengaluru_house_prices.csv"
PHASE2_REPORT_PATH = BASE_DIR / "experiments" / "direction_model" / "evaluation_report.json"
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

# Canonical spelling variants of known Bengaluru localities in bengaluru_house_prices.csv
BLR_SPELLING_ALIASES = {
    "electronics city": "electronic city",
    "rajajinagar": "rajaji nagar",
    "yeswanthpur": "yeshwanthpur",
    "j p nagar": "jp nagar",
    "sahakar nagar": "sahakara nagar",
    "kanakpura": "kanakapura",
    "kanakapura road": "kanakpura road",
    "krishnarajapura": "kr puram",
    "bannerughatta": "bannerghatta",
}

BASELINE_FEATURES = ["city", "neighbourhood", "area_type", "total_sqft", "bhk", "bath", "balcony"]
DIRECTION_FEATURES = ["city", "neighbourhood", "area_type", "total_sqft", "bhk", "bath", "balcony", "facing"]
CAT_COLS_A = ["city", "neighbourhood", "area_type"]
CAT_COLS_B = ["city", "neighbourhood", "area_type", "facing"]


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
    return num * 100.0 if m.group(2).lower().startswith("cr") else num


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
    return num * factor if factor is not None else np.nan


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


def build_bengaluru_locality_matcher():
    """
    Build word-boundary regex matchers strictly from known Bengaluru locality
    names in data/bengaluru_house_prices.csv (never fabricating new names).
    """
    orig = pd.read_csv(ORIG_BLR_DATA_PATH)
    raw_locs = [
        re.sub(r"\s+", " ", str(x).strip())
        for x in orig["location"].dropna().unique()
        if str(x).strip().lower() not in ("other", "") and len(str(x).strip()) >= 3
    ]
    # Map normalized lowercase -> canonical name (preferring exact canonical spelling)
    canon_map = {}
    for loc in sorted(set(raw_locs), key=len, reverse=True):
        canon_map[loc.lower()] = loc

    # Add verified spelling aliases pointing strictly to existing canonical entries
    search_terms = list(canon_map.keys())
    for alias, target_lower in BLR_SPELLING_ALIASES.items():
        if target_lower in canon_map and alias not in canon_map:
            canon_map[alias] = canon_map[target_lower]
            search_terms.append(alias)

    search_terms = sorted(set(search_terms), key=len, reverse=True)
    patterns = [(canon_map[term], re.compile(r"\b" + re.escape(term) + r"\b")) for term in search_terms]
    return patterns


def extract_bengaluru_neighbourhood(title: str, patterns) -> str:
    t = re.sub(r"\s+", " ", str(title).lower())
    for canonical_loc, pat in patterns:
        if pat.search(t):
            return canonical_loc
    return "Unknown"


def extract_project_group(row) -> str:
    city = row["city"]
    soc = str(row["Society"]).strip().lower() if pd.notna(row["Society"]) else ""
    if soc:
        return f"{city}__soc__{re.sub(r'\\s+', ' ', soc)}"
    t = str(row["Title"]).lower()
    stem = re.sub(r"^.*?for\s+sale\s*(in\s+)?", "", t).strip()
    stem = re.sub(r"\s+", " ", stem)
    return f"{city}__title__{stem}" if stem else f"{city}__row__{row.name}"


def load_and_prepare_dataset():
    """Reuse exact Phase 2 cleaning methodology + extract neighbourhood & project_group."""
    df = pd.read_csv(CANDIDATE_DATA_PATH, low_memory=False)
    cols_no_idx = [c for c in df.columns if c != "Index"]
    df = df.drop_duplicates(subset=cols_no_idx, keep="first").copy()

    df["facing_norm"] = df["facing"].apply(normalize_facing)
    df = df[df["facing_norm"].notna()].copy()

    df["price_lakhs"] = df["Amount(in rupees)"].apply(parse_price_lakhs)
    df = df[df["price_lakhs"].notna()].copy()

    has_carpet = df["Carpet Area"].notna()
    has_super = df["Super Area"].notna()
    df["area_type"] = np.where(has_carpet, "Carpet Area", np.where(has_super, "Super Area", None))
    df["total_sqft"] = np.where(
        has_carpet,
        df["Carpet Area"].apply(parse_area_sqft),
        df["Super Area"].apply(parse_area_sqft),
    )
    df = df[df["area_type"].notna() & df["total_sqft"].notna()].copy()

    df["bhk"] = df["Title"].str.extract(r"(\d+)\s*BHK", flags=re.IGNORECASE)[0].astype(float)
    df = df[df["bhk"].notna()].copy()

    df["bath"] = df["Bathroom"].apply(parse_count_field)
    df["balcony"] = df["Balcony"].apply(parse_count_field)
    df["city"] = df["location"].astype(str).str.strip().str.lower()
    df["facing"] = df["facing_norm"]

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

    df = df.drop_duplicates(
        subset=["city", "Title", "price_lakhs", "area_type", "total_sqft", "facing"],
        keep="first",
    ).copy()

    has_desc = df["Description"].notna()
    df_desc = df[has_desc].drop_duplicates(
        subset=["city", "Description", "price_lakhs", "total_sqft", "facing"],
        keep="first",
    )
    df = pd.concat([df_desc, df[~has_desc]], ignore_index=True)

    # Neighbourhood extraction strictly for Bengaluru using known locality names
    patterns = build_bengaluru_locality_matcher()
    is_blr = df["city"] == "bangalore"
    df["neighbourhood"] = "Not_Bengaluru"
    df.loc[is_blr, "neighbourhood"] = df.loc[is_blr, "Title"].apply(
        lambda t: extract_bengaluru_neighbourhood(t, patterns)
    )

    # Group identifier for grouped validation (prevents project/listing leakage)
    df["project_group"] = df.apply(extract_project_group, axis=1)

    keep_cols = [
        "city",
        "neighbourhood",
        "area_type",
        "total_sqft",
        "bhk",
        "bath",
        "balcony",
        "facing",
        "price_lakhs",
        "project_group",
    ]
    return df[keep_cols].reset_index(drop=True)


def build_catboost(cat_cols):
    return CatBoostRegressor(
        iterations=600,
        depth=6,
        learning_rate=0.08,
        loss_function="RMSE",
        random_seed=42,
        verbose=0,
        allow_writing_files=False,
    )


def build_xgb_pipeline(use_facing: bool) -> Pipeline:
    cat_cols = CAT_COLS_B if use_facing else CAT_COLS_A
    num_cols = ["total_sqft", "bhk", "bath", "balcony"]
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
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
    return Pipeline([("preprocessor", pre), ("model", model)])


def regression_metrics(y_true, y_pred):
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "n": int(len(y_true)),
    }


def analyze_comparable_properties(df: pd.DataFrame):
    """
    Investigate whether direction differences are supported by comparable properties
    (same project/society or same city/neighbourhood + BHK + area_type + 100-sqft band)
    rather than isolated outliers.
    """
    df_c = df.copy()
    df_c["sqft_band"] = (np.round(df_c["total_sqft"] / 100.0) * 100.0).astype(int)
    df_c["ppsf"] = (df_c["price_lakhs"] * 100000.0) / df_c["total_sqft"]

    def cohort_stats(sub_df: pd.DataFrame, group_cols):
        grp = sub_df.groupby(group_cols)
        n_cohorts = grp.ngroups
        multi_dir = 0
        four_plus_dir = 0
        all_eight_dir = 0
        within_spreads = []
        east_vs_non_east_diffs = []
        east_vs_west_diffs = []
        east_vs_south_diffs = []

        for _, g in grp:
            n_dirs = g["facing"].nunique()
            if n_dirs >= 2:
                multi_dir += 1
                dir_medians = g.groupby("facing")["price_lakhs"].median()
                within_spreads.append(float(dir_medians.max() - dir_medians.min()))
                if "East" in dir_medians.index:
                    non_east = dir_medians.drop(labels=["East"])
                    if len(non_east) > 0:
                        east_vs_non_east_diffs.append(float(dir_medians["East"] - non_east.median()))
                    if "West" in dir_medians.index:
                        east_vs_west_diffs.append(float(dir_medians["East"] - dir_medians["West"]))
                    if "South" in dir_medians.index:
                        east_vs_south_diffs.append(float(dir_medians["East"] - dir_medians["South"]))
            if n_dirs >= 4:
                four_plus_dir += 1
            if n_dirs == 8:
                all_eight_dir += 1

        def summarize_diffs(vals):
            if not vals:
                return {"n_pairs": 0}
            arr = np.array(vals)
            _, p_w = stats.wilcoxon(arr) if len(arr) >= 10 and np.any(arr != 0) else (np.nan, np.nan)
            return {
                "n_pairs": int(len(arr)),
                "mean_diff_lakhs": round(float(np.mean(arr)), 2),
                "median_diff_lakhs": round(float(np.median(arr)), 2),
                "std_diff_lakhs": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 2),
                "wilcoxon_p": round(float(p_w), 5) if not np.isnan(p_w) else None,
            }

        return {
            "total_cohorts": int(n_cohorts),
            "cohorts_ge_2_directions": int(multi_dir),
            "cohorts_ge_4_directions": int(four_plus_dir),
            "cohorts_all_8_directions": int(all_eight_dir),
            "median_within_cohort_max_min_spread_lakhs": round(float(np.median(within_spreads)), 2) if within_spreads else None,
            "east_minus_non_east_same_cohort": summarize_diffs(east_vs_non_east_diffs),
            "east_minus_west_same_cohort": summarize_diffs(east_vs_west_diffs),
            "east_minus_south_same_cohort": summarize_diffs(east_vs_south_diffs),
        }

    blr_df = df_c[df_c["city"] == "bangalore"]
    blr_matched = blr_df[blr_df["neighbourhood"] != "Unknown"]

    return {
        "all_india_same_project_bhk_areatype": cohort_stats(df_c, ["project_group", "bhk", "area_type"]),
        "all_india_same_city_bhk_areatype_sqft100": cohort_stats(df_c, ["city", "bhk", "area_type", "sqft_band"]),
        "bengaluru_same_project_bhk_areatype": cohort_stats(blr_df, ["project_group", "bhk", "area_type"]),
        "bengaluru_matched_loc_bhk_areatype_sqft100": cohort_stats(
            blr_matched, ["neighbourhood", "bhk", "area_type", "sqft_band"]
        ),
    }


def run_experiment():
    print("1. Loading cleaned dataset + extracting Bengaluru neighbourhoods & project groups...")
    df = load_and_prepare_dataset()
    blr = df[df["city"] == "bangalore"]
    n_matched = int((blr["neighbourhood"] != "Unknown").sum())
    n_unique_locs = int(blr[blr["neighbourhood"] != "Unknown"]["neighbourhood"].nunique())
    print(f"Total cleaned rows: {len(df)} | Unique project groups: {df['project_group'].nunique()}")
    print(f"Bengaluru rows: {len(blr)} | Matched known localities: {n_matched} ({n_matched/len(blr)*100:.2f}%) across {n_unique_locs} localities")

    # 2. Grouped outer 80/20 split using StratifiedGroupKFold (zero project/listing leakage)
    sgkf_outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    outer_splits = list(sgkf_outer.split(df, df["facing"], groups=df["project_group"]))
    train_idx, test_idx = outer_splits[0]
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    y_train = train_df["price_lakhs"].values
    y_test = test_df["price_lakhs"].values

    train_groups = set(train_df["project_group"])
    test_groups = set(test_df["project_group"])
    assert len(train_groups & test_groups) == 0, "Group leakage detected!"

    print(f"Grouped Split: Train={len(train_df)} (BLR={(train_df['city']=='bangalore').sum()}), Test={len(test_df)} (BLR={(test_df['city']=='bangalore').sum()})")

    # 3. 5-Fold Grouped Cross-Validation inside Train
    print("\n2. Running 5-Fold StratifiedGroupKFold CV for CatBoost A, CatBoost B, and grouped XGBoost...")
    sgkf_inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_cb_a = np.zeros(len(train_df))
    oof_cb_b = np.zeros(len(train_df))
    oof_xgb_a = np.zeros(len(train_df))
    oof_xgb_b = np.zeros(len(train_df))

    fold_cb_a, fold_cb_b = [], []
    fold_blr_cb_a, fold_blr_cb_b = [], []
    fold_models_cb_b = []

    for fold_i, (tr_i, val_i) in enumerate(
        sgkf_inner.split(train_df, train_df["facing"], groups=train_df["project_group"]), start=1
    ):
        tr_sub = train_df.iloc[tr_i]
        val_sub = train_df.iloc[val_i]

        cb_a = build_catboost(CAT_COLS_A)
        cb_b = build_catboost(CAT_COLS_B)

        cb_a.fit(Pool(tr_sub[BASELINE_FEATURES], y_train[tr_i], cat_features=CAT_COLS_A))
        cb_b.fit(Pool(tr_sub[DIRECTION_FEATURES], y_train[tr_i], cat_features=CAT_COLS_B))

        p_a = cb_a.predict(Pool(val_sub[BASELINE_FEATURES], cat_features=CAT_COLS_A))
        p_b = cb_b.predict(Pool(val_sub[DIRECTION_FEATURES], cat_features=CAT_COLS_B))

        oof_cb_a[val_i] = p_a
        oof_cb_b[val_i] = p_b
        fold_cb_a.append(regression_metrics(y_train[val_i], p_a))
        fold_cb_b.append(regression_metrics(y_train[val_i], p_b))

        blr_val = (val_sub["city"] == "bangalore").values
        if blr_val.sum() > 0:
            fold_blr_cb_a.append(regression_metrics(y_train[val_i][blr_val], p_a[blr_val]))
            fold_blr_cb_b.append(regression_metrics(y_train[val_i][blr_val], p_b[blr_val]))

        fold_models_cb_b.append(cb_b)

        # Identical-split XGBoost reference
        xgb_a = build_xgb_pipeline(use_facing=False)
        xgb_b = build_xgb_pipeline(use_facing=True)
        xgb_a.fit(tr_sub[BASELINE_FEATURES], y_train[tr_i])
        xgb_b.fit(tr_sub[DIRECTION_FEATURES], y_train[tr_i])
        oof_xgb_a[val_i] = xgb_a.predict(val_sub[BASELINE_FEATURES])
        oof_xgb_b[val_i] = xgb_b.predict(val_sub[DIRECTION_FEATURES])

    # Paired fold-level t-tests (CatBoost B vs CatBoost A)
    r2_a = [m["r2"] for m in fold_cb_a]
    r2_b = [m["r2"] for m in fold_cb_b]
    mae_a = [m["mae"] for m in fold_cb_a]
    mae_b = [m["mae"] for m in fold_cb_b]
    rmse_a = [m["rmse"] for m in fold_cb_a]
    rmse_b = [m["rmse"] for m in fold_cb_b]
    t_r2, p_r2 = stats.ttest_rel(r2_b, r2_a)
    t_mae, p_mae = stats.ttest_rel(mae_b, mae_a)
    t_rmse, p_rmse = stats.ttest_rel(rmse_b, rmse_a)

    # 4. Fit final CatBoost Model A, Model B, and grouped XGBoost references on full grouped train set
    print("\n3. Training final CatBoost Model A & Model B on full grouped training set...")
    final_cb_a = build_catboost(CAT_COLS_A)
    final_cb_b = build_catboost(CAT_COLS_B)
    final_cb_a.fit(Pool(train_df[BASELINE_FEATURES], y_train, cat_features=CAT_COLS_A))
    final_cb_b.fit(Pool(train_df[DIRECTION_FEATURES], y_train, cat_features=CAT_COLS_B))

    with open(OUT_DIR / "catboost_baseline_model.pkl", "wb") as f:
        pickle.dump(final_cb_a, f)
    with open(OUT_DIR / "catboost_direction_model.pkl", "wb") as f:
        pickle.dump(final_cb_b, f)

    test_pred_cb_a = final_cb_a.predict(Pool(test_df[BASELINE_FEATURES], cat_features=CAT_COLS_A))
    test_pred_cb_b = final_cb_b.predict(Pool(test_df[DIRECTION_FEATURES], cat_features=CAT_COLS_B))

    # Identical grouped-split XGBoost reference (in-memory comparison)
    final_xgb_a = build_xgb_pipeline(use_facing=False).fit(train_df[BASELINE_FEATURES], y_train)
    final_xgb_b = build_xgb_pipeline(use_facing=True).fit(train_df[DIRECTION_FEATURES], y_train)
    test_pred_xgb_a = final_xgb_a.predict(test_df[BASELINE_FEATURES])
    test_pred_xgb_b = final_xgb_b.predict(test_df[DIRECTION_FEATURES])

    test_blr_mask = (test_df["city"] == "bangalore").values
    train_blr_mask = (train_df["city"] == "bangalore").values

    # Per-direction test & OOF metrics
    per_dir_test = {}
    for d in CANONICAL_DIRECTIONS:
        m = (test_df["facing"] == d).values
        per_dir_test[d] = {
            "catboost_a": regression_metrics(y_test[m], test_pred_cb_a[m]),
            "catboost_b": regression_metrics(y_test[m], test_pred_cb_b[m]),
        }

    # Bengaluru out-of-sample (OOF + Test) per direction
    blr_eval_df = pd.concat(
        [
            train_df[train_blr_mask].assign(
                y_true=y_train[train_blr_mask], pred_a=oof_cb_a[train_blr_mask], pred_b=oof_cb_b[train_blr_mask]
            ),
            test_df[test_blr_mask].assign(
                y_true=y_test[test_blr_mask], pred_a=test_pred_cb_a[test_blr_mask], pred_b=test_pred_cb_b[test_blr_mask]
            ),
        ],
        ignore_index=True,
    )
    blr_per_dir = {}
    for d in CANONICAL_DIRECTIONS:
        sub = blr_eval_df[blr_eval_df["facing"] == d]
        n_tr = int(((train_df["city"] == "bangalore") & (train_df["facing"] == d)).sum())
        n_te = int(((test_df["city"] == "bangalore") & (test_df["facing"] == d)).sum())
        if len(sub) >= 15:
            blr_per_dir[d] = {
                "train_n": n_tr,
                "test_n": n_te,
                "total_n": int(len(sub)),
                "catboost_a_oos": regression_metrics(sub["y_true"], sub["pred_a"]),
                "catboost_b_oos": regression_metrics(sub["y_true"], sub["pred_b"]),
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
            }

    # 5. Native CatBoost TreeSHAP on held-out test set
    print("\n4. Computing CatBoost native TreeSHAP values...")
    shap_matrix = final_cb_b.get_feature_importance(
        Pool(test_df[DIRECTION_FEATURES], cat_features=CAT_COLS_B), type="ShapValues"
    )
    # Last column is expected base value; first 8 columns match DIRECTION_FEATURES
    shap_vals = shap_matrix[:, :-1]
    base_value = float(shap_matrix[0, -1])

    global_shap_all = {
        feat: round(float(np.mean(np.abs(shap_vals[:, idx]))), 3)
        for idx, feat in enumerate(DIRECTION_FEATURES)
    }
    global_shap_blr = {
        feat: round(float(np.mean(np.abs(shap_vals[test_blr_mask, idx]))), 3)
        for idx, feat in enumerate(DIRECTION_FEATURES)
    }

    facing_col_idx = DIRECTION_FEATURES.index("facing")
    facing_shap_test = shap_vals[:, facing_col_idx]
    shap_by_dir_all = {}
    shap_by_dir_blr = {}
    for d in CANONICAL_DIRECTIONS:
        m_all = (test_df["facing"] == d).values
        m_blr = m_all & test_blr_mask
        shap_by_dir_all[d] = {
            "n": int(m_all.sum()),
            "mean_shap_lakhs": round(float(np.mean(facing_shap_test[m_all])), 3),
            "std_shap_lakhs": round(float(np.std(facing_shap_test[m_all])), 3),
        }
        shap_by_dir_blr[d] = {
            "n": int(m_blr.sum()),
            "mean_shap_lakhs": round(float(np.mean(facing_shap_test[m_blr])), 3) if m_blr.sum() > 0 else None,
        }

    # 6. Counterfactual 8-Direction Predictions & Fold Stability
    print("\n5. Testing 8-direction counterfactual predictions & CV fold stability...")
    profiles = {
        "bengaluru_whitefield_3bhk_1500_super": {
            "city": "bangalore", "neighbourhood": "Whitefield", "area_type": "Super Area", "total_sqft": 1500.0, "bhk": 3.0, "bath": 3.0, "balcony": 2.0
        },
        "bengaluru_ecity_2bhk_1000_carpet": {
            "city": "bangalore", "neighbourhood": "Electronic City", "area_type": "Carpet Area", "total_sqft": 1000.0, "bhk": 2.0, "bath": 2.0, "balcony": 1.0
        },
        "bengaluru_unknown_3bhk_1500_super": {
            "city": "bangalore", "neighbourhood": "Unknown", "area_type": "Super Area", "total_sqft": 1500.0, "bhk": 3.0, "bath": 3.0, "balcony": 2.0
        },
        "mumbai_2bhk_850_carpet": {
            "city": "mumbai", "neighbourhood": "Not_Bengaluru", "area_type": "Carpet Area", "total_sqft": 850.0, "bhk": 2.0, "bath": 2.0, "balcony": 1.0
        },
        "gurgaon_3bhk_1800_super": {
            "city": "gurgaon", "neighbourhood": "Not_Bengaluru", "area_type": "Super Area", "total_sqft": 1800.0, "bhk": 3.0, "bath": 3.0, "balcony": 2.0
        },
    }

    counterfactuals = {}
    fold_stability = {}
    for pname, prof in profiles.items():
        base_a = float(final_cb_a.predict(Pool(pd.DataFrame([prof])[BASELINE_FEATURES], cat_features=CAT_COLS_A))[0])
        rows_b = pd.DataFrame([{**prof, "facing": d} for d in CANONICAL_DIRECTIONS])[DIRECTION_FEATURES]
        preds_b = final_cb_b.predict(Pool(rows_b, cat_features=CAT_COLS_B))
        dir_preds = {d: round(float(p), 2) for d, p in zip(CANONICAL_DIRECTIONS, preds_b)}
        counterfactuals[pname] = {
            "catboost_a_pred_lakhs": round(base_a, 2),
            "catboost_b_predictions_lakhs": dir_preds,
            "max_direction": max(dir_preds, key=dir_preds.get),
            "min_direction": min(dir_preds, key=dir_preds.get),
            "spread_lakhs": round(max(dir_preds.values()) - min(dir_preds.values()), 2),
        }

        # Fold-to-fold stability across 5 CV models
        fold_preds = np.array(
            [fm.predict(Pool(rows_b, cat_features=CAT_COLS_B)) for fm in fold_models_cb_b]
        )  # shape (5, 8)
        fold_centered = fold_preds - fold_preds.mean(axis=1, keepdims=True)
        corrs = []
        for i in range(5):
            for j in range(i + 1, 5):
                r, _ = stats.spearmanr(fold_preds[i], fold_preds[j])
                corrs.append(float(r) if not np.isnan(r) else 0.0)
        fold_stability[pname] = {
            "fold_spreads_lakhs": [round(float(fp.max() - fp.min()), 2) for fp in fold_preds],
            "mean_pairwise_rank_spearman": round(float(np.mean(corrs)), 3),
            "centered_effect_by_dir": {
                d: {
                    "mean_diff_lakhs": round(float(fold_centered[:, idx].mean()), 2),
                    "std_across_folds_lakhs": round(float(fold_centered[:, idx].std(ddof=1)), 2),
                }
                for idx, d in enumerate(CANONICAL_DIRECTIONS)
            },
        }

    # 7. Empirical 90% OOF Uncertainty Calibration
    q90_a = float(np.quantile(np.abs(y_train - oof_cb_a), 0.90))
    q90_b = float(np.quantile(np.abs(y_train - oof_cb_b), 0.90))
    cov_all_a = float(np.mean(np.abs(y_test - test_pred_cb_a) <= q90_a))
    cov_all_b = float(np.mean(np.abs(y_test - test_pred_cb_b) <= q90_b))
    cov_blr_a = float(np.mean(np.abs(y_test[test_blr_mask] - test_pred_cb_a[test_blr_mask]) <= q90_a))
    cov_blr_b = float(np.mean(np.abs(y_test[test_blr_mask] - test_pred_cb_b[test_blr_mask]) <= q90_b))

    # 8. Comparable Properties Audit
    print("\n6. Investigating comparable property cohorts...")
    comparable_audit = analyze_comparable_properties(df)

    # Load Phase 2 XGBoost results for comparison
    with open(PHASE2_REPORT_PATH, "r", encoding="utf-8") as f:
        phase2_rep = json.load(f)

    report = {
        "neighbourhood_extraction_bengaluru": {
            "bengaluru_total": int(len(blr)),
            "matched_known_localities_count": n_matched,
            "matched_pct": round(n_matched / len(blr) * 100.0, 2),
            "unmatched_kept_as_unknown": int(len(blr) - n_matched),
            "unique_matched_localities": n_unique_locs,
            "top_15_matched": {
                k: int(v) for k, v in blr["neighbourhood"].value_counts().head(15).items()
            },
        },
        "grouped_split_info": {
            "unique_project_groups_total": int(df["project_group"].nunique()),
            "train_n": int(len(train_df)),
            "test_n": int(len(test_df)),
            "train_blr_n": int(train_blr_mask.sum()),
            "test_blr_n": int(test_blr_mask.sum()),
            "train_test_group_overlap": 0,
        },
        "catboost_5fold_grouped_cv": {
            "folds_model_a": fold_cb_a,
            "folds_model_b": fold_cb_b,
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
            "oof_model_a": regression_metrics(y_train, oof_cb_a),
            "oof_model_b": regression_metrics(y_train, oof_cb_b),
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
        "catboost_held_out_grouped_test": {
            "all_india_a": regression_metrics(y_test, test_pred_cb_a),
            "all_india_b": regression_metrics(y_test, test_pred_cb_b),
            "bengaluru_a": regression_metrics(y_test[test_blr_mask], test_pred_cb_a[test_blr_mask]),
            "bengaluru_b": regression_metrics(y_test[test_blr_mask], test_pred_cb_b[test_blr_mask]),
        },
        "grouped_xgb_same_split_reference": {
            "oof_all_india_a": regression_metrics(y_train, oof_xgb_a),
            "oof_all_india_b": regression_metrics(y_train, oof_xgb_b),
            "test_all_india_a": regression_metrics(y_test, test_pred_xgb_a),
            "test_all_india_b": regression_metrics(y_test, test_pred_xgb_b),
            "oof_bengaluru_a": regression_metrics(y_train[train_blr_mask], oof_xgb_a[train_blr_mask]),
            "oof_bengaluru_b": regression_metrics(y_train[train_blr_mask], oof_xgb_b[train_blr_mask]),
            "test_bengaluru_a": regression_metrics(y_test[test_blr_mask], test_pred_xgb_a[test_blr_mask]),
            "test_bengaluru_b": regression_metrics(y_test[test_blr_mask], test_pred_xgb_b[test_blr_mask]),
        },
        "phase2_xgboost_comparison_summary": {
            "phase2_cv_mean_a": phase2_rep["cv_5fold_all_india"]["mean_model_a"],
            "phase2_cv_mean_b": phase2_rep["cv_5fold_all_india"]["mean_model_b"],
            "phase2_test_all_a": phase2_rep["held_out_test_all_india"]["model_a"],
            "phase2_test_all_b": phase2_rep["held_out_test_all_india"]["model_b"],
            "phase2_blr_oof_a": phase2_rep["bengaluru_performance"]["oof_model_a"],
            "phase2_blr_oof_b": phase2_rep["bengaluru_performance"]["oof_model_b"],
            "phase2_blr_test_a": phase2_rep["bengaluru_performance"]["test_model_a"],
            "phase2_blr_test_b": phase2_rep["bengaluru_performance"]["test_model_b"],
        },
        "catboost_bengaluru_performance": {
            "cv_5fold_mean_a": {
                "r2": round(float(np.mean([m["r2"] for m in fold_blr_cb_a])), 4),
                "mae": round(float(np.mean([m["mae"] for m in fold_blr_cb_a])), 2),
                "rmse": round(float(np.mean([m["rmse"] for m in fold_blr_cb_a])), 2),
            },
            "cv_5fold_mean_b": {
                "r2": round(float(np.mean([m["r2"] for m in fold_blr_cb_b])), 4),
                "mae": round(float(np.mean([m["mae"] for m in fold_blr_cb_b])), 2),
                "rmse": round(float(np.mean([m["rmse"] for m in fold_blr_cb_b])), 2),
            },
            "oof_a": regression_metrics(y_train[train_blr_mask], oof_cb_a[train_blr_mask]),
            "oof_b": regression_metrics(y_train[train_blr_mask], oof_cb_b[train_blr_mask]),
            "per_direction_oos": blr_per_dir,
        },
        "catboost_per_direction_test_all_india": per_dir_test,
        "uncertainty_90pct_oof": {
            "q90_margin_lakhs_a": round(q90_a, 2),
            "q90_margin_lakhs_b": round(q90_b, 2),
            "test_coverage_all_a": round(cov_all_a, 4),
            "test_coverage_all_b": round(cov_all_b, 4),
            "test_coverage_blr_a": round(cov_blr_a, 4),
            "test_coverage_blr_b": round(cov_blr_b, 4),
        },
        "shap_analysis_catboost_b": {
            "base_value_lakhs": round(base_value, 2),
            "global_mean_abs_shap_all_test": global_shap_all,
            "global_mean_abs_shap_blr_test": global_shap_blr,
            "net_facing_shap_by_direction_test_all": shap_by_dir_all,
            "net_facing_shap_by_direction_test_blr": shap_by_dir_blr,
        },
        "counterfactual_8dir_predictions": counterfactuals,
        "fold_stability_analysis": fold_stability,
        "comparable_properties_audit": comparable_audit,
    }

    with open(OUT_DIR / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== PHASE 3 CATBOOST SUMMARY ===")
    print("CatBoost Grouped CV Mean A:", report["catboost_5fold_grouped_cv"]["mean_model_a"], "| B:", report["catboost_5fold_grouped_cv"]["mean_model_b"])
    print("CatBoost Grouped Test    A:", report["catboost_held_out_grouped_test"]["all_india_a"], "| B:", report["catboost_held_out_grouped_test"]["all_india_b"])
    print("CatBoost BLR OOF         A:", report["catboost_bengaluru_performance"]["oof_a"], "| B:", report["catboost_bengaluru_performance"]["oof_b"])
    print("CatBoost BLR Test        A:", report["catboost_held_out_grouped_test"]["bengaluru_a"], "| B:", report["catboost_held_out_grouped_test"]["bengaluru_b"])
    print("CatBoost Global SHAP:", global_shap_all)


if __name__ == "__main__":
    run_experiment()
