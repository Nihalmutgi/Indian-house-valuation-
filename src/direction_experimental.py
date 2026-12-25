"""
Experimental Two-Tier 8-Direction CatBoost Valuation Module (Phase 6B)
-----------------------------------------------------------------------
Strictly isolated from the production XGBoost pipeline (model.bin).
Tier 1 (Neighbourhood-Aware): experiments/direction_model_catboost/catboost_direction_model.pkl
Tier 2 (City-Level Fallback): experiments/direction_fallback/catboost_city_direction_model.pkl
"""

import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from catboost import Pool

from src.explainability import compute_relative_influence

BASE_DIR = Path(__file__).resolve().parents[1]
TIER1_MODEL_PATH = BASE_DIR / "experiments" / "direction_model_catboost" / "catboost_direction_model.pkl"
TIER1_REPORT_PATH = BASE_DIR / "experiments" / "direction_model_catboost" / "evaluation_report.json"

TIER2_MODEL_PATH = BASE_DIR / "experiments" / "direction_fallback" / "catboost_city_direction_model.pkl"
TIER2_REPORT_PATH = BASE_DIR / "experiments" / "direction_fallback" / "evaluation_report.json"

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
DIRECTION_LOOKUP = {d.lower(): d for d in CANONICAL_DIRECTIONS}

TIER1_FEATURES = [
    "city",
    "neighbourhood",
    "area_type",
    "total_sqft",
    "bhk",
    "bath",
    "balcony",
    "facing",
]
TIER1_CAT_FEATURES = ["city", "neighbourhood", "area_type", "facing"]

TIER2_FEATURES = [
    "city",
    "area_type",
    "total_sqft",
    "bhk",
    "bath",
    "balcony",
    "facing",
]
TIER2_CAT_FEATURES = ["city", "area_type", "facing"]

SUPPORTED_AREA_TYPE_MAP = {
    "Carpet Area": "Carpet Area",
    "Carpet  Area": "Carpet Area",
    "Super Area": "Super Area",
    "Super built-up Area": "Super Area",
    "Super built-up  Area": "Super Area",
}

UNSUPPORTED_AREA_TYPES = {
    "Plot Area",
    "Plot  Area",
    "Built-up Area",
    "Built-up  Area",
}

# Verified 239 Bengaluru neighbourhoods matched in Tier 1 CatBoost training
VERIFIED_BENGALURU_NEIGHBOURHOODS = [
    "7th Phase JP Nagar", "A Narayanapura", "AGS Layout", "Aavalahalli", "Abbigere",
    "Agara Village", "Aishwarya Crystal Layout", "Akshaya Vana", "Akshayanagara West",
    "Allalasandra", "Ambalipura", "Ananth Nagar", "Andrahalli", "Anekal", "Anjanapura",
    "Annapurneshwari Nagar", "Arekere", "Ashirvad Colony", "Attibele", "BEL Road",
    "BEML Layout", "BTM Layout", "Bagalur Main Road", "Balagere", "Banashankari",
    "Banaswadi", "Banjara Layout", "Bannerghatta", "Basapura", "Basavanna Nagar",
    "Begur", "Begur Road", "Belathur", "Bellandur", "Bennigana Halli", "Bhattarahalli",
    "Bhuvaneshwari Nagar", "Bikasipura", "Binny Pete", "Bommanahalli", "Bommasandra",
    "Brookefield", "Budigere", "Byadarahalli", "Byappanahalli", "Cambridge road",
    "Carmelaram", "Chandapura", "Chandra Layout", "Channasandra", "Chikka Banaswadi",
    "Chikkakannalli", "Chikkalasandra", "Chikkathoguru", "Cholanayakanahalli",
    "Choodasandra", "Cooke Town", "Cox Town", "Crimson Layout", "Cunningham Road",
    "Dasanapura", "Devanahalli", "Devarabisanahalli", "Dinnur", "Dodda Nekkundi Extension",
    "Doddaballapur", "Doddagubbi", "Doddakallasandra", "Doddakannelli", "Doddanekundi",
    "Dollars Colony", "Domlur", "Dommasandra", "Ejipura", "Electronic City", "GKW Layout",
    "Garden Layout", "Gokula Extension", "Gottigere", "Green Glen Layout", "Gunjur",
    "HAL 2nd Stage", "HBR Layout", "HMT Layout", "HRBR Layout", "HSR Layout", "Hagadur",
    "Hal old airport road", "Halanayakanahalli", "Harlur", "Harohalli", "Hebbal",
    "Hebbal Kempapura", "Hegde Nagar", "Hennur", "Hennur Gardens", "Hommadevanahalli",
    "Hongasandra", "Hoodi", "Hoodi Layout", "Horamavu Agara", "Hosa Road",
    "Hosakerehalli", "Hoskote", "Hosur Road", "Hulimavu", "ISRO Layout", "Immadihalli",
    "Infantry Road", "JP Nagar", "Jakkur", "Jakkuru Layout", "Jalahalli",
    "Jalahalli West", "Janatha Colony", "Jayanagar", "Jigani", "Judicial Layout",
    "KPC Layout", "KR Puram", "Kadubeesanahalli", "Kadugodi", "Kaggadasapura",
    "Kaggalipura", "Kaikondrahalli", "Kalena Agrahara", "Kalkere", "Kalyan nagar",
    "Kamakya Layout", "Kammanahalli", "Kannamangala", "Kasturi Nagar", "Kengeri",
    "Kengeri Satellite Town", "Kodathi", "Kodigehalli", "Kodihalli", "Kogilu",
    "Konanakunte", "Koramangala", "Kothanur", "Kothnoor Dinne", "Kothnur Narayanapura",
    "Krishna Reddy Layout", "Kudlu", "Kudlu Gate", "Kumara Park", "Kundalahalli",
    "Langford Town", "Lavelle Road", "Lingarajapuram", "MM Layout", "Mailasandra",
    "Malleshwaram", "Manayata Tech Park", "Manjunath Nagar", "Maragondanahalli",
    "Marathahalli", "Maruthi Layout", "Maruthi Nagar", "Maruthi Sevanagar", "Medahalli",
    "Millers Road", "Munnekollal", "Mysore Road", "NRI Layout", "Naganathapura",
    "Nagavara", "Nagondanahalli", "Nandi Durga Road", "Narayanapura", "Neeladri Nagar",
    "New Gurappana Palya", "Nyanappana Halli", "OMBR Layout", "Old Madras Road",
    "Padmanabhanagar", "Panduranga Nagar", "Pattandur Agrahara", "Peenya",
    "Poorna Pragna Layout", "Prakruthi Nagar", "Prestige Sunrise", "Pulikeshi Nagar",
    "RBI Layout", "RMV", "RR Nagar", "Rajaji Nagar", "Rajarajeshwari nagar",
    "Ramagondanahalli", "Ramamurthy Nagar", "Richards Town", "Richmond Road",
    "Richmond Town", "Roopena Agrahara", "Sadashiva Nagar", "Sahakara Nagar",
    "Sampigehalli", "Saptagiri Layout", "Sarjapur Road", "Sarvabhouma Nagar",
    "Sector 2 HSR Layout", "Sector 6 HSR Layout", "Seshadripuram", "Shanti Nagar",
    "Shivaji Nagar", "Silk Board", "Sindhi Colony", "Singasandra", "Soundarya Layout",
    "Subramanyapura", "Surabhi Layout", "T Dasarahalli", "Talaghattapura", "Thanisandra",
    "Thanisandra main road", "Thigalarapalya", "Thubarahalli", "Tumkur Road",
    "Uttarahalli", "Vajarahalli", "Varthur", "Vasanth nagar", "Vidyaranyapura",
    "Vijaya Bank Colony", "Vijaya Bank Layout", "Vijayanagar", "Vinayaka Layout",
    "Vinayaka Nagar", "Virupakshapura", "Viviani Road", "West of Chord Road",
    "Whitefield", "Yelahanka", "Yelahanka New Town", "Yelenahalli", "Yeshwanthpur",
    "kanakapura road", "manyata",
]

NEIGHBOURHOOD_LOOKUP = {loc.lower(): loc for loc in VERIFIED_BENGALURU_NEIGHBOURHOODS}

# Strictly verified spelling/whitespace aliases (never substituting distinct localities)
SAFE_LOCALITY_ALIASES = {
    "battarahalli": "Bhattarahalli",
    "dodda nekkundi": "Doddanekundi",
    "kanakpura road": "kanakapura road",
    "kodigehaali": "Kodigehalli",
    "kothannur": "Kothanur",
    "margondanahalli": "Maragondanahalli",
    "raja rajeshwari nagar": "Rajarajeshwari nagar",
}


class ExperimentalDirectionEngine:
    """
    Two-tier experimental CatBoost 8-direction inference engine:
      - Tier 1 (neighbourhood_aware): 239 verified Bengaluru localities + 7 spelling aliases
      - Tier 2 (city_level_fallback): All other Bengaluru localities (city-level model without neighbourhood)
    """

    def __init__(
        self,
        tier1_model_path: Optional[Path] = None,
        tier1_report_path: Optional[Path] = None,
        tier2_model_path: Optional[Path] = None,
        tier2_report_path: Optional[Path] = None,
    ):
        self.tier1_model_path = Path(tier1_model_path) if tier1_model_path else TIER1_MODEL_PATH
        self.tier1_report_path = Path(tier1_report_path) if tier1_report_path else TIER1_REPORT_PATH
        self.tier2_model_path = Path(tier2_model_path) if tier2_model_path else TIER2_MODEL_PATH
        self.tier2_report_path = Path(tier2_report_path) if tier2_report_path else TIER2_REPORT_PATH

        self.tier1_model = None
        self.tier1_report: Dict[str, Any] = {}
        if self.tier1_model_path.exists() and self.tier1_report_path.exists():
            with open(self.tier1_model_path, "rb") as f:
                self.tier1_model = pickle.load(f)
            with open(self.tier1_report_path, "r", encoding="utf-8") as f:
                self.tier1_report = json.load(f)

        self.tier2_model = None
        self.tier2_report: Dict[str, Any] = {}
        if self.tier2_model_path.exists() and self.tier2_report_path.exists():
            with open(self.tier2_model_path, "rb") as f:
                self.tier2_model = pickle.load(f)
            with open(self.tier2_report_path, "r", encoding="utf-8") as f:
                self.tier2_report = json.load(f)

        if self.tier1_model is None and self.tier2_model is None:
            raise FileNotFoundError(
                "Neither Tier 1 nor Tier 2 experimental CatBoost models could be loaded."
            )

        self.per_dir_oos_t1 = (
            self.tier1_report.get("catboost_bengaluru_performance", {}).get("per_direction_oos", {})
        )
        self.per_dir_oos_t2 = (
            self.tier2_report.get("bengaluru_oof_performance", {}).get("per_direction_oos", {})
        )

    @staticmethod
    def resolve_locality_tier(location_raw: str) -> Tuple[str, str, str]:
        """
        Determine routing tier for a Bengaluru locality.
        Returns (tier, resolved_name, match_type):
          - tier: 'neighbourhood_aware' or 'city_level_fallback'
          - resolved_name: canonical Tier 1 locality name or trimmed input
          - match_type: 'exact', 'alias', or 'city_fallback'
        """
        norm = re.sub(r"\s+", " ", str(location_raw).strip()).lower()
        if norm in NEIGHBOURHOOD_LOOKUP:
            return "neighbourhood_aware", NEIGHBOURHOOD_LOOKUP[norm], "exact"
        if norm in SAFE_LOCALITY_ALIASES:
            return "neighbourhood_aware", SAFE_LOCALITY_ALIASES[norm], "alias"
        return "city_level_fallback", str(location_raw).strip(), "city_fallback"

    def validate_input(self, data: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """
        Validate property inputs for experimental CatBoost direction analysis.
        """
        if not isinstance(data, dict):
            return None, "Invalid payload format. Expected a JSON object."

        # 1. Availability: Restricted strictly to Ready To Move apartments
        availability_raw = str(data.get("availability", "")).strip()
        if availability_raw != "Ready To Move":
            return None, (
                "Experimental direction analysis is restricted to Ready To Move apartments. "
                "Under Construction and other availability statuses are not supported."
            )

        # 2. Locality: Any non-empty Bengaluru locality (routed to Tier 1 or Tier 2)
        loc_raw = str(data.get("location", "")).strip()
        if not loc_raw:
            return None, "Neighborhood / locality is required."
        tier, resolved_loc, match_type = self.resolve_locality_tier(loc_raw)

        # Check model availability for the resolved tier
        if tier == "neighbourhood_aware" and self.tier1_model is None:
            if self.tier2_model is not None:
                tier, match_type = "city_level_fallback", "city_fallback"
            else:
                return None, "Tier 1 CatBoost model is unavailable."
        if tier == "city_level_fallback" and self.tier2_model is None:
            return None, (
                f"Neighborhood '{loc_raw}' requires the City-Level CatBoost Fallback model, "
                "which is currently unavailable."
            )

        # 3. Area Type: Only Carpet Area and Super Area (or Super built-up Area)
        area_raw = str(data.get("area_type", "")).strip()
        if area_raw in UNSUPPORTED_AREA_TYPES:
            return None, (
                f"Area type '{area_raw}' is not supported by the experimental direction model. "
                "Only Carpet Area and Super Area (equivalent to Super built-up Area for apartments) are supported."
            )
        mapped_area = SUPPORTED_AREA_TYPE_MAP.get(area_raw)
        if mapped_area is None:
            return None, "Invalid area type. Choose Carpet Area, Super Area, or Super built-up Area."

        # 4. Total Square Feet (150 - 15,000 sqft)
        try:
            total_sqft = float(data.get("total_sqft", 0))
            if total_sqft < 150 or total_sqft > 15000:
                return None, "Total square feet must be between 150 and 15,000 sqft for experimental direction analysis."
        except (ValueError, TypeError):
            return None, "Total square feet must be a valid numeric value."

        # 5. BHK (1 - 10)
        try:
            bhk_val = data.get("bhk", 0)
            bhk = int(bhk_val)
            if float(bhk_val) != bhk or bhk < 1 or bhk > 10:
                return None, "Number of bedrooms (BHK) must be an integer between 1 and 10."
        except (ValueError, TypeError):
            return None, "Bedrooms (BHK) must be a valid integer."

        if (total_sqft / bhk) < 150.0:
            return None, (
                f"Physical layout warning: {total_sqft:.0f} sqft is unusually small for a {bhk} BHK "
                "apartment (less than 150 sqft per bedroom)."
            )

        # 6. Bathrooms (1 - 10, <= bhk + 3)
        try:
            bath = float(data.get("bath", 0))
            if bath < 1 or bath > 10:
                return None, "Number of bathrooms must be between 1 and 10."
            if bath > bhk + 3:
                return None, f"Number of bathrooms ({bath:g}) exceeds plausible limit for a {bhk} BHK apartment (max {bhk + 3})."
        except (ValueError, TypeError):
            return None, "Bathrooms must be a valid numeric value."

        # 7. Balconies (0 - 10)
        try:
            balcony = float(data.get("balcony", 0))
            if balcony < 0 or balcony > 10:
                return None, "Number of balconies must be between 0 and 10."
        except (ValueError, TypeError):
            return None, "Balconies must be a valid numeric value."

        cleaned = {
            "city": "bangalore",
            "location_input": loc_raw,
            "neighbourhood": resolved_loc,
            "resolved_tier": tier,
            "match_type": match_type,
            "area_type_input": area_raw,
            "area_type": mapped_area,
            "availability": availability_raw,
            "total_sqft": total_sqft,
            "bhk": float(bhk),
            "bath": bath,
            "balcony": balcony,
        }
        return cleaned, None

    def _get_tier_context(self, tier: str) -> Dict[str, Any]:
        if tier == "neighbourhood_aware":
            oof_unc = self.tier1_report.get("uncertainty_90pct_oof", {})
            cv_t = self.tier1_report.get("catboost_5fold_grouped_cv", {}).get("paired_ttest_b_minus_a", {})
            blr_test = self.tier1_report.get("catboost_held_out_grouped_test", {}).get("bengaluru_b", {})
            return {
                "model": self.tier1_model,
                "features": TIER1_FEATURES,
                "cat_features": TIER1_CAT_FEATURES,
                "per_dir_oos": self.per_dir_oos_t1,
                "tier_label": "Tier 1: Neighbourhood-Aware CatBoost",
                "scope_note": (
                    "Evaluated with locality-level CatBoost using verified Bengaluru neighbourhood pricing patterns."
                ),
                "margin": oof_unc.get("q90_margin_lakhs_b", 75.96),
                "blr_cov": oof_unc.get("test_coverage_blr_b", 0.8313),
                "blr_mae": blr_test.get("mae", 48.41),
                "blr_r2": blr_test.get("r2", 0.7077),
                "delta_r2": cv_t.get("delta_r2_mean", 0.01664),
                "r2_p": cv_t.get("r2_p_value", 0.19831),
                "delta_mae": cv_t.get("delta_mae_mean", -0.004),
                "mae_p": cv_t.get("mae_p_value", 0.98797),
                "algo": "CatBoost Regressor — Neighbourhood-Aware (600 trees, depth 6)",
            }
        oof_unc = self.tier2_report.get("uncertainty_90pct_oof", {})
        cv_t = self.tier2_report.get("city_fallback_5fold_cv", {}).get("paired_ttest_b_minus_a", {})
        blr_test = self.tier2_report.get("held_out_grouped_test", {}).get("bengaluru_b", {})
        return {
            "model": self.tier2_model,
            "features": TIER2_FEATURES,
            "cat_features": TIER2_CAT_FEATURES,
            "per_dir_oos": self.per_dir_oos_t2,
            "tier_label": "Tier 2: City-Level CatBoost Fallback",
            "scope_note": (
                "Evaluated using the Bengaluru city-level CatBoost model (without neighbourhood). "
                "City-level predictions do not account for the selected neighbourhood's individual price characteristics."
            ),
            "margin": oof_unc.get("q90_margin_lakhs_b", 75.65),
            "blr_cov": oof_unc.get("test_coverage_blr_b", 0.8227),
            "blr_mae": blr_test.get("mae", 46.86),
            "blr_r2": blr_test.get("r2", 0.6456),
            "delta_r2": cv_t.get("delta_r2_mean", 0.00566),
            "r2_p": cv_t.get("r2_p_value", 0.78799),
            "delta_mae": cv_t.get("delta_mae_mean", 0.078),
            "mae_p": cv_t.get("mae_p_value", 0.55224),
            "algo": "CatBoost Regressor — City-Level Fallback (600 trees, depth 6)",
        }

    def predict_all_directions(
        self, cleaned_data: Dict[str, Any], force_tier: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Run genuine CatBoost inference across all 8 canonical facing directions.
        """
        tier = force_tier or cleaned_data["resolved_tier"]
        ctx = self._get_tier_context(tier)
        if ctx["model"] is None:
            raise RuntimeError(f"Requested CatBoost model tier '{tier}' is not loaded.")

        rows = []
        for direction in CANONICAL_DIRECTIONS:
            row = {
                "city": cleaned_data["city"],
                "area_type": cleaned_data["area_type"],
                "total_sqft": cleaned_data["total_sqft"],
                "bhk": cleaned_data["bhk"],
                "bath": cleaned_data["bath"],
                "balcony": cleaned_data["balcony"],
                "facing": direction,
            }
            if tier == "neighbourhood_aware":
                row["neighbourhood"] = cleaned_data["neighbourhood"]
            rows.append(row)

        df = pd.DataFrame(rows, columns=ctx["features"])
        pool = Pool(df, cat_features=ctx["cat_features"])
        raw_preds = ctx["model"].predict(pool)

        preds = [round(float(p), 2) for p in raw_preds]
        mean_pred = round(sum(preds) / len(preds), 2)
        min_pred = min(preds)
        max_pred = max(preds)
        spread = round(max_pred - min_pred, 2)

        highest_idx = preds.index(max_pred)
        lowest_idx = preds.index(min_pred)

        direction_results: List[Dict[str, Any]] = []
        low_sample_directions: List[str] = []

        for direction, pred in zip(CANONICAL_DIRECTIONS, preds):
            diff = round(pred - mean_pred, 2)
            pct_diff = round((diff / mean_pred) * 100.0, 2) if mean_pred != 0 else 0.0
            oos_info = ctx["per_dir_oos"].get(direction, {})
            total_n = int(oos_info.get("total_n", 0))
            sufficient_r2 = bool(oos_info.get("sufficient_for_r2", False))
            low_sample = total_n < 50 or not sufficient_r2
            if low_sample:
                low_sample_directions.append(f"{direction} (n={total_n})")

            direction_results.append({
                "direction": direction,
                "predicted_price_lakhs": pred,
                "diff_from_mean_lakhs": diff,
                "pct_diff_from_mean": pct_diff,
                "bengaluru_sample_count": total_n,
                "sufficient_for_r2": sufficient_r2,
                "low_sample_warning": low_sample,
            })

        return {
            "experimental": True,
            "model_tier": tier,
            "model_tier_label": ctx["tier_label"],
            "model_scope_note": ctx["scope_note"],
            "match_type": cleaned_data["match_type"],
            "property_summary": {
                "location_input": cleaned_data["location_input"],
                "neighbourhood": cleaned_data["neighbourhood"],
                "area_type_input": cleaned_data["area_type_input"],
                "model_area_type": cleaned_data["area_type"],
                "availability": cleaned_data["availability"],
                "total_sqft": cleaned_data["total_sqft"],
                "bhk": int(cleaned_data["bhk"]),
                "bath": cleaned_data["bath"],
                "balcony": cleaned_data["balcony"],
            },
            "directions": direction_results,
            "numerical_observations": {
                "mean_prediction_lakhs": mean_pred,
                "min_prediction_lakhs": min_pred,
                "max_prediction_lakhs": max_pred,
                "spread_lakhs": spread,
                "highest_direction": CANONICAL_DIRECTIONS[highest_idx],
                "lowest_direction": CANONICAL_DIRECTIONS[lowest_idx],
                "observation_note": (
                    "Highest and lowest directions are raw CatBoost numerical outputs for this input only — "
                    "not investment recommendations or causal facing premiums."
                ),
            },
            "reliability_warnings": {
                "overall_prediction_uncertainty": {
                    "oof_90pct_margin_lakhs": ctx["margin"],
                    "bengaluru_test_coverage": ctx["blr_cov"],
                    "bengaluru_test_mae_lakhs": ctx["blr_mae"],
                    "bengaluru_test_r2": ctx["blr_r2"],
                    "description": (
                        f"Overall point-prediction error margin is ±{ctx['margin']} Lakhs (90% OOF quantile; "
                        f"Bengaluru test coverage {ctx['blr_cov']*100:.1f}%, MAE ₹{ctx['blr_mae']}L, R² {ctx['blr_r2']})."
                    ),
                },
                "direction_difference_uncertainty": {
                    "cv_delta_r2_mean": ctx["delta_r2"],
                    "cv_r2_p_value": ctx["r2_p"],
                    "cv_delta_mae_mean": ctx["delta_mae"],
                    "cv_mae_p_value": ctx["mae_p"],
                    "low_sample_directions": low_sample_directions,
                    "description": (
                        f"Direction differences are not statistically significant across 5-fold grouped CV "
                        f"(ΔR²={ctx['delta_r2']:+.4f}, p={ctx['r2_p']:.3f}). Sparse Bengaluru directions "
                        "(South n=36, North-West n=26, South-East n=15, South-West n=14) carry higher variance."
                    ),
                },
                "area_type_compatibility_note": (
                    "Super built-up Area is evaluated as 'Super Area' (carpet area + proportionate common areas). "
                    "Plot Area and Built-up Area are excluded."
                ),
            },
            "model_metadata": {
                "algorithm": ctx["algo"],
                "training_scope": "All-India grouped split (30,565 train / 7,641 test; 1,410 Bengaluru records)",
                "production_model_preserved": True,
            },
        }

    def evaluate_optional_facing(
        self, payload: Dict[str, Any], force_tier: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate a single optional facing direction for Single Valuation or Compare modes.
        """
        if not isinstance(payload, dict):
            return {"requested": False, "eligible": False, "status": "not_specified"}

        facing_raw = str(payload.get("facing", "")).strip()
        if not facing_raw or facing_raw.lower() in ("not specified", "none", "unspecified"):
            return {"requested": False, "eligible": False, "status": "not_specified"}

        canonical_facing = DIRECTION_LOOKUP.get(facing_raw.lower())
        if canonical_facing is None:
            return {
                "requested": True,
                "eligible": False,
                "status": "unsupported_direction",
                "facing_input": facing_raw,
                "reason": f"Unsupported facing direction '{facing_raw}'. Choose one of the 8 compass directions.",
            }

        cleaned, error = self.validate_input(payload)
        if error:
            return {
                "requested": True,
                "eligible": False,
                "status": "ineligible",
                "facing": canonical_facing,
                "reason": error,
            }

        tier = force_tier or cleaned["resolved_tier"]
        ctx = self._get_tier_context(tier)
        if ctx["model"] is None:
            return {
                "requested": True,
                "eligible": False,
                "status": "unavailable",
                "facing": canonical_facing,
                "reason": f"CatBoost model tier '{tier}' is unavailable.",
            }

        row = {
            "city": cleaned["city"],
            "area_type": cleaned["area_type"],
            "total_sqft": cleaned["total_sqft"],
            "bhk": cleaned["bhk"],
            "bath": cleaned["bath"],
            "balcony": cleaned["balcony"],
            "facing": canonical_facing,
        }
        if tier == "neighbourhood_aware":
            row["neighbourhood"] = cleaned["neighbourhood"]

        df = pd.DataFrame([row], columns=ctx["features"])
        pool = Pool(df, cat_features=ctx["cat_features"])
        pred_price = round(float(ctx["model"].predict(pool)[0]), 2)

        # CatBoost-native TreeSHAP values (never using XGBoost SHAP)
        shap_raw = ctx["model"].get_feature_importance(pool, type="ShapValues")[0]
        base_value = round(float(shap_raw[-1]), 2)
        raw_shap_map = {
            feat_name: float(shap_val)
            for feat_name, shap_val in zip(ctx["features"], shap_raw[:-1])
        }

        location_label = (
            f"Location: {cleaned['neighbourhood']}"
            if tier == "neighbourhood_aware"
            else "Location: Bengaluru (City-Level)"
        )
        location_shap = raw_shap_map.get("city", 0.0) + raw_shap_map.get("neighbourhood", 0.0)

        sqft_disp = int(cleaned["total_sqft"]) if float(cleaned["total_sqft"]).is_integer() else cleaned["total_sqft"]
        bhk_disp = int(cleaned["bhk"])
        bath_disp = int(cleaned["bath"]) if float(cleaned["bath"]).is_integer() else cleaned["bath"]
        balc_disp = int(cleaned["balcony"]) if float(cleaned["balcony"]).is_integer() else cleaned["balcony"]

        grouped_shap = {
            f"Total Area ({sqft_disp} sqft)": raw_shap_map.get("total_sqft", 0.0),
            location_label: location_shap,
            f"Area Type: {cleaned['area_type_input']}": raw_shap_map.get("area_type", 0.0),
            f"Bathrooms ({bath_disp})": raw_shap_map.get("bath", 0.0),
            f"Bedrooms ({bhk_disp} BHK)": raw_shap_map.get("bhk", 0.0),
            f"Balconies ({balc_disp})": raw_shap_map.get("balcony", 0.0),
            f"Facing Direction: {canonical_facing}": raw_shap_map.get("facing", 0.0),
        }

        influence_factors, zero_total_shap, total_abs_shap = compute_relative_influence(grouped_shap, decimals=1)

        feature_contribs = []
        for feat_name, shap_val in zip(ctx["features"], shap_raw[:-1]):
            val = round(float(shap_val), 2)
            feature_contribs.append({
                "feature": f"{feat_name} = {row[feat_name]}",
                "shap_value": val,
                "impact": "positive" if val >= 0 else "negative",
            })
        feature_contribs.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

        margin = float(ctx["margin"])
        lower_bound = round(max(0.0, pred_price - margin), 2)
        upper_bound = round(pred_price + margin, 2)

        oos_info = ctx["per_dir_oos"].get(canonical_facing, {})
        total_n = int(oos_info.get("total_n", 0))
        sufficient_r2 = bool(oos_info.get("sufficient_for_r2", False))
        low_sample = total_n < 50 or not sufficient_r2

        return {
            "requested": True,
            "eligible": True,
            "status": "evaluated",
            "model_tier": tier,
            "model_tier_label": ctx["tier_label"],
            "model_scope_note": ctx["scope_note"],
            "match_type": cleaned["match_type"],
            "model_name": ctx["algo"],
            "facing": canonical_facing,
            "predicted_price_lakhs": pred_price,
            "oof_margin_lakhs": margin,
            "lower_bound_lakhs": lower_bound,
            "upper_bound_lakhs": upper_bound,
            "bengaluru_test_coverage": ctx["blr_cov"],
            "bengaluru_test_mae_lakhs": ctx["blr_mae"],
            "bengaluru_test_r2": ctx["blr_r2"],
            "shap_explanation": {
                "base_value_lakhs": base_value,
                "feature_contributions": feature_contribs,
                "relative_influence_factors": influence_factors,
                "zero_total_shap": zero_total_shap,
                "total_abs_shap": total_abs_shap,
            },
            "location_input": cleaned["location_input"],
            "neighbourhood": cleaned["neighbourhood"],
            "area_type_mapped": cleaned["area_type"],
            "bengaluru_sample_count": total_n,
            "sufficient_for_r2": sufficient_r2,
            "low_sample_warning": low_sample,
            "reliability_warnings": {
                "overall_prediction_uncertainty": (
                    f"±{ctx['margin']} Lakhs (90% OOF quantile; Bengaluru test MAE ₹{ctx['blr_mae']}L, R² {ctx['blr_r2']})"
                ),
                "direction_difference_uncertainty": (
                    f"Direction differences are not statistically significant in CV "
                    f"(ΔR²={ctx['delta_r2']:+.4f}, p={ctx['r2_p']:.3f}). Numerical observation only."
                ),
            },
        }
