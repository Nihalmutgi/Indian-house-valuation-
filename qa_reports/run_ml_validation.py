"""
Phase 7.5 Machine Learning Validation Script
Tests 104 diverse valid Bengaluru property profiles x 8 directions (832 predictions),
plus extreme OOD inputs, reproducibility, NaN/inf/negative checks, and artifact integrity.
"""

import hashlib
import json
import math
import pickle
import sys
from pathlib import Path

import pandas as pd
from catboost import Pool

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from predict import FREQUENT_LOCATIONS, app
from src.direction_experimental import CANONICAL_DIRECTIONS, ExperimentalDirectionEngine

EXPECTED_HASHES = {
    "model.bin": "10b928b5c624b67f39269705ab808fa101d8146f5c71379cfbe2d39497586df4",
    "data/bengaluru_house_prices.csv": "23ddf71be7d79a259b62e125b9d56cb531f9d051b0da650c0fe7cc82365a1015",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def main():
    integrity = {}
    for rel, exp in EXPECTED_HASHES.items():
        cur = sha256(BASE_DIR / rel)
        integrity[rel] = {"expected": exp, "current": cur, "match": cur == exp}
        assert cur == exp, f"Hash mismatch on {rel}"

    engine = ExperimentalDirectionEngine()
    assert engine.tier1_model is not None and engine.tier2_model is not None

    # Build 104 diverse valid property profiles across FREQUENT_LOCATIONS
    locs = FREQUENT_LOCATIONS[:104]
    profiles = []
    configs = [
        ("Super built-up Area", 650, 1, 1, 1),
        ("Carpet Area", 950, 2, 2, 1),
        ("Super built-up Area", 1450, 3, 2, 2),
        ("Carpet Area", 1850, 3, 3, 2),
        ("Super built-up Area", 2800, 4, 4, 2),
    ]
    for idx, loc in enumerate(locs):
        area, sqft, bhk, bath, balc = configs[idx % len(configs)]
        profiles.append({
            "location": loc,
            "area_type": area,
            "availability": "Ready To Move",
            "total_sqft": sqft,
            "bhk": bhk,
            "bath": bath,
            "balcony": balc,
        })

    nan_or_inf = 0
    non_positive = 0
    tier1_profiles = 0
    tier2_profiles = 0
    total_preds = 0
    repro_mismatches = 0

    for p in profiles:
        cleaned, err = engine.validate_input(p)
        assert err is None, f"Unexpected validation error for {p}: {err}"
        res1 = engine.predict_all_directions(cleaned)
        res2 = engine.predict_all_directions(cleaned)
        if res1["model_tier"] == "neighbourhood_aware":
            tier1_profiles += 1
        else:
            tier2_profiles += 1

        for d1, d2 in zip(res1["directions"], res2["directions"]):
            val = d1["predicted_price_lakhs"]
            total_preds += 1
            if math.isnan(val) or math.isinf(val):
                nan_or_inf += 1
            if val <= 0:
                non_positive += 1
            if val != d2["predicted_price_lakhs"]:
                repro_mismatches += 1

    # Extreme valid boundary inputs
    extremes = [
        {"location": "Whitefield", "area_type": "Carpet Area", "availability": "Ready To Move", "total_sqft": 150, "bhk": 1, "bath": 1, "balcony": 0},
        {"location": "1st Phase JP Nagar", "area_type": "Super built-up Area", "availability": "Ready To Move", "total_sqft": 15000, "bhk": 10, "bath": 10, "balcony": 10},
    ]
    extreme_ok = True
    for ex in extremes:
        c, err = engine.validate_input(ex)
        assert err is None
        r = engine.predict_all_directions(c)
        for item in r["directions"]:
            if not (math.isfinite(item["predicted_price_lakhs"]) and item["predicted_price_lakhs"] > 0):
                extreme_ok = False

    # All 197 locality routing
    t1_197 = sum(1 for loc in FREQUENT_LOCATIONS if engine.resolve_locality_tier(loc)[0] == "neighbourhood_aware")
    t2_197 = len(FREQUENT_LOCATIONS) - t1_197

    summary = {
        "integrity": integrity,
        "profiles_tested": len(profiles),
        "total_direction_predictions": total_preds,
        "tier1_profiles": tier1_profiles,
        "tier2_profiles": tier2_profiles,
        "nan_or_inf_count": nan_or_inf,
        "non_positive_count": non_positive,
        "reproducibility_mismatches": repro_mismatches,
        "extreme_boundary_ok": extreme_ok,
        "all_197_routing": {"tier1": t1_197, "tier2": t2_197, "total": len(FREQUENT_LOCATIONS)},
    }
    Path(BASE_DIR / "qa_reports" / "ml_validation_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    assert nan_or_inf == 0 and non_positive == 0 and repro_mismatches == 0 and extreme_ok


if __name__ == "__main__":
    main()
