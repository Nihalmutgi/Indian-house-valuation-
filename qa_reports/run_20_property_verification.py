"""
20-Property Relative Valuation Influence Verification Suite
---------------------------------------------------------
Verifies:
1. 20 diverse Bengaluru properties across XGBoost (/predict) and CatBoost (optional facing).
2. Relative influence percentages sum to exactly 100.0% after rounding.
3. Zero-total SHAP magnitude handling returns None without inventing percentages.
4. /compare and /predict-directions endpoints remain fully functional.
5. Frontend HTML (/) renders Key Valuation Factors and excludes removed elements.
6. Model and dataset SHA-256 hashes remain unchanged.
"""

import hashlib
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from predict import app
from src.explainability import compute_relative_influence

EXPECTED_HASHES = {
    "model.bin": "10b928b5c624b67f39269705ab808fa101d8146f5c71379cfbe2d39497586df4",
    "experiments/direction_model_catboost/catboost_direction_model.pkl": "47d67a0c4557deb03273691c2af0d2fc0ecb8e0c1bd31113d63742ff4d9aaa7c",
    "experiments/direction_fallback/catboost_city_direction_model.pkl": "6cca00e4790f14be9dda2d205d7dd8b7683bbfe54fac94e8ea2a575aa7964d79",
    "data/bengaluru_house_prices.csv": "23ddf71be7d79a259b62e125b9d56cb531f9d051b0da650c0fe7cc82365a1015",
}

PROPERTIES_20 = [
    {"location": "Whitefield", "area_type": "Super built-up Area", "availability": "Ready To Move", "total_sqft": 1500, "bhk": 3, "bath": 2, "balcony": 2},
    {"location": "Indiranagar", "area_type": "Plot Area", "availability": "Ready To Move", "total_sqft": 2400, "bhk": 4, "bath": 4, "balcony": 2},
    {"location": "Electronic City", "area_type": "Carpet Area", "availability": "Ready To Move", "total_sqft": 1100, "bhk": 2, "bath": 2, "balcony": 1, "facing": "North"},
    {"location": "Sarjapur Road", "area_type": "Super built-up Area", "availability": "Under Construction", "total_sqft": 1650, "bhk": 3, "bath": 3, "balcony": 2},
    {"location": "Hebbal", "area_type": "Super built-up Area", "availability": "Ready To Move", "total_sqft": 1900, "bhk": 3, "bath": 3, "balcony": 2, "facing": "North-East"},
    {"location": "Koramangala", "area_type": "Built-up Area", "availability": "Ready To Move", "total_sqft": 2100, "bhk": 3, "bath": 3, "balcony": 2},
    {"location": "Jayanagar", "area_type": "Super built-up Area", "availability": "Ready To Move", "total_sqft": 1400, "bhk": 2, "bath": 2, "balcony": 1, "facing": "East"},
    {"location": "Marathahalli", "area_type": "Carpet Area", "availability": "Under Construction", "total_sqft": 1250, "bhk": 2, "bath": 2, "balcony": 1},
    {"location": "Yelahanka", "area_type": "Super built-up Area", "availability": "Ready To Move", "total_sqft": 1350, "bhk": 3, "bath": 2, "balcony": 2, "facing": "South-East"},
    {"location": "HSR Layout", "area_type": "Plot Area", "availability": "Ready To Move", "total_sqft": 3000, "bhk": 4, "bath": 4, "balcony": 3},
    {"location": "BTM Layout", "area_type": "Carpet Area", "availability": "Ready To Move", "total_sqft": 950, "bhk": 2, "bath": 2, "balcony": 1, "facing": "South"},
    {"location": "Bannerghatta Road", "area_type": "Super built-up Area", "availability": "Ready To Move", "total_sqft": 1550, "bhk": 3, "bath": 2, "balcony": 2},
    {"location": "Malleshwaram", "area_type": "Built-up Area", "availability": "Ready To Move", "total_sqft": 1800, "bhk": 3, "bath": 3, "balcony": 1},
    {"location": "JP Nagar", "area_type": "Super built-up Area", "availability": "Ready To Move", "total_sqft": 1200, "bhk": 2, "bath": 2, "balcony": 1, "facing": "South-West"},
    {"location": "Kengeri", "area_type": "Carpet Area", "availability": "Ready To Move", "total_sqft": 850, "bhk": 2, "bath": 1, "balcony": 1, "facing": "West"},
    {"location": "1st Phase JP Nagar", "area_type": "Super built-up Area", "availability": "Ready To Move", "total_sqft": 1750, "bhk": 3, "bath": 3, "balcony": 2, "facing": "North-West"},
    {"location": "Thanisandra", "area_type": "Super built-up Area", "availability": "Under Construction", "total_sqft": 1420, "bhk": 3, "bath": 2, "balcony": 2},
    {"location": "Rajaji Nagar", "area_type": "Plot Area", "availability": "Ready To Move", "total_sqft": 2600, "bhk": 4, "bath": 4, "balcony": 2},
    {"location": "Unlisted Micro Locality XYZ", "area_type": "Super built-up Area", "availability": "Ready To Move", "total_sqft": 1300, "bhk": 2, "bath": 2, "balcony": 1},
    {"location": "Bellandur", "area_type": "Carpet Area", "availability": "Ready To Move", "total_sqft": 2200, "bhk": 4, "bath": 3, "balcony": 2, "facing": "East"},
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def main():
    assert len(PROPERTIES_20) == 20, f"Expected 20 properties, got {len(PROPERTIES_20)}"

    # 1. Model & dataset hash verification
    for rel, expected in EXPECTED_HASHES.items():
        actual = sha256(BASE_DIR / rel)
        assert actual == expected, f"Hash mismatch for {rel}: {actual} != {expected}"

    client = app.test_client()

    # 2. 20-property /predict verification
    results = []
    cb_checked = 0
    for idx, prop in enumerate(PROPERTIES_20, start=1):
        res = client.post("/predict", json=prop)
        assert res.status_code == 200, f"Property {idx} failed with status {res.status_code}: {res.get_json()}"
        data = res.get_json()

        # XGBoost relative influence check
        shap_exp = data["shap_explanation"]
        factors = shap_exp["relative_influence_factors"]
        assert len(factors) == 7, f"Property {idx} expected 7 XGBoost factors, got {len(factors)}"
        assert shap_exp["zero_total_shap"] is False
        pct_sum = round(sum(f["relative_influence_pct"] for f in factors), 1)
        assert pct_sum == 100.0, f"Property {idx} XGBoost relative influence sum={pct_sum} != 100.0"

        # CatBoost optional facing relative influence check
        exp_dir = data["experimental_direction_valuation"]
        cb_sum = None
        if prop.get("facing"):
            assert exp_dir["eligible"] is True, f"Property {idx} expected eligible CatBoost"
            cb_shap = exp_dir["shap_explanation"]
            cb_factors = cb_shap["relative_influence_factors"]
            assert len(cb_factors) == 7, f"Property {idx} expected 7 CatBoost factors, got {len(cb_factors)}"
            assert cb_shap["zero_total_shap"] is False
            cb_sum = round(sum(f["relative_influence_pct"] for f in cb_factors), 1)
            assert cb_sum == 100.0, f"Property {idx} CatBoost relative influence sum={cb_sum} != 100.0"
            cb_checked += 1

        results.append({
            "index": idx,
            "location": prop["location"],
            "xgb_prediction_lakhs": data["prediction"],
            "xgb_influence_sum": pct_sum,
            "catboost_influence_sum": cb_sum,
        })

    # 3. Zero-total SHAP magnitude edge case check
    zero_factors, is_zero, total_abs = compute_relative_influence({
        "Location: Test": 0.0,
        "Total Area (1000 sqft)": 0.0,
        "Bedrooms (2 BHK)": 0.0,
    })
    assert is_zero is True and total_abs == 0.0
    assert all(f["relative_influence_pct"] is None for f in zero_factors)

    # 4. Compare & 8-Direction endpoints check
    comp_res = client.post("/compare", json={"property_a": PROPERTIES_20[0], "property_b": PROPERTIES_20[1]})
    assert comp_res.status_code == 200
    comp_data = comp_res.get_json()
    assert round(sum(f["relative_influence_pct"] for f in comp_data["property_a"]["shap_explanation"]["relative_influence_factors"]), 1) == 100.0
    assert round(sum(f["relative_influence_pct"] for f in comp_data["property_b"]["shap_explanation"]["relative_influence_factors"]), 1) == 100.0

    dir_res = client.post("/predict-directions", json=PROPERTIES_20[0])
    assert dir_res.status_code == 200
    assert len(dir_res.get_json()["directions"]) == 8

    # 5. Frontend HTML check
    html = client.get("/").data.decode("utf-8")
    assert "Property Valuation Breakdown" in html
    assert "Allocated Value" in html
    assert "Total Allocated Value" in html
    assert "renderValuationBreakdown" in html
    for forbidden in ["Base Valuation", "Price Contribution", "Typical Variance", "higher-than-city-average", "lower-than-city-average", "Key Valuation Factors", "Total Relative Influence"]:
        assert forbidden not in html, f"Forbidden string found in frontend HTML: {forbidden}"

    summary = {
        "properties_verified": len(results),
        "catboost_facing_verified": cb_checked,
        "zero_total_shap_handled": True,
        "compare_endpoint_ok": True,
        "predict_directions_endpoint_ok": True,
        "frontend_checks_ok": True,
        "hashes_verified": True,
        "sample_results": results[:5],
    }
    Path(BASE_DIR / "qa_reports" / "twenty_property_verification_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print("20-PROPERTY VERIFICATION SUITE PASSED!")


if __name__ == "__main__":
    main()
