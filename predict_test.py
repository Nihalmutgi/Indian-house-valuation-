import hashlib
import json
import os
import sys
import requests

HOST = "127.0.0.1"
PORT = int(os.environ.get("PORT", 9696))
PREDICT_URL = f"http://{HOST}:{PORT}/predict"
COMPARE_URL = f"http://{HOST}:{PORT}/compare"

BASELINE_HASHES = {
    "model.bin": "10b928b5c624b67f39269705ab808fa101d8146f5c71379cfbe2d39497586df4",
    "data/bengaluru_house_prices.csv": "23ddf71be7d79a259b62e125b9d56cb531f9d051b0da650c0fe7cc82365a1015"
}

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def test_model_integrity():
    print("\n==========================================")
    print(" TEST 5: Model & Dataset Integrity Verification")
    print("==========================================")
    all_ok = True
    for filepath, expected_hash in BASELINE_HASHES.items():
        if not os.path.exists(filepath):
            print(f"  [FAIL] Missing file: {filepath}")
            all_ok = False
            continue
        current_hash = compute_sha256(filepath)
        print(f"File: {filepath}")
        print(f"  Expected SHA-256: {expected_hash}")
        print(f"  Current  SHA-256: {current_hash}")
        if current_hash == expected_hash:
            print("  Status: IDENTICAL (Verified Unmodified)")
        else:
            print("  Status: [ALERT] HASH MISMATCH! File was altered!")
            all_ok = False
    assert all_ok, "Model or dataset integrity check failed!"
    print("  >>> Integrity check PASSED successfully.")

def run_tests_with_client(client_runner):
    """
    client_runner: callable(endpoint, payload) returning (status_code, json_data)
    """
    # ----------------------------------------------------
    # TEST 4: Single-Property /predict Regression Test
    # ----------------------------------------------------
    print("\n==========================================")
    print(" TEST 4: Existing Single-Property /predict Regression")
    print("==========================================")
    payload_a = {
        "location": "Whitefield",
        "area_type": "Super built-up Area",
        "availability": "Ready To Move",
        "total_sqft": 1500,
        "bhk": 3,
        "bath": 2,
        "balcony": 2
    }
    status, data = client_runner("/predict", payload_a)
    print(f"HTTP Status: {status}")
    assert status == 200, f"Expected status 200, got {status}"
    pred_val = data["prediction"]
    print(f"Estimated Valuation: ₹{pred_val:.2f} Lakhs (Expected ~₹82.87L)")
    print(f"Empirical Interval:  ₹{data['lower_bound']:.2f}L – ₹{data['upper_bound']:.2f}L (Width: ₹{data['interval_width']:.2f}L)")
    print(f"Disclaimers intact:  {'disclaimer' in data}")
    print(f"SHAP features:       {len(data['shap_explanation']['feature_contributions'])} features")
    assert abs(pred_val - 82.87) < 0.1, f"Expected 82.87, got {pred_val}"
    print("  >>> TEST 4 Regression PASSED.")

    # ----------------------------------------------------
    # TEST 1: Property A vs Property B Comparison
    # ----------------------------------------------------
    print("\n==========================================")
    print(" TEST 1: ML Property Comparison (Known Configs)")
    print("==========================================")
    payload_b = {
        "location": "Indiranagar",
        "area_type": "Plot Area",
        "availability": "Ready To Move",
        "total_sqft": 2400,
        "bhk": 4,
        "bath": 4,
        "balcony": 2
    }
    comp_payload = {
        "property_a": payload_a,
        "property_b": payload_b
    }
    status, data = client_runner("/compare", comp_payload)
    print(f"HTTP Status: {status}")
    assert status == 200, f"Expected status 200, got {status}"
    prop_a = data["property_a"]
    prop_b = data["property_b"]
    comp = data["comparison"]
    print(f"Property A (Whitefield 1500 sqft 3BHK):   ₹{prop_a['prediction']:.2f} Lakhs (Interval: ₹{prop_a['lower_bound']:.2f}L – ₹{prop_a['upper_bound']:.2f}L)")
    print(f"Property B (Indiranagar 2400 sqft 4BHK):  ₹{prop_b['prediction']:.2f} Lakhs (Interval: ₹{prop_b['lower_bound']:.2f}L – ₹{prop_b['upper_bound']:.2f}L)")
    print(f"Model-Estimated Difference:             ₹{comp['difference_b_minus_a_lakhs']:.2f} Lakhs")
    print(f"Absolute Difference:                    ₹{comp['absolute_difference_lakhs']:.2f} Lakhs")
    print(f"Statement:                              {comp['comparison_statement']}")
    print(f"SHAP A contributions count:             {len(prop_a['shap_explanation']['feature_contributions'])}")
    print(f"SHAP B contributions count:             {len(prop_b['shap_explanation']['feature_contributions'])}")
    
    expected_diff = round(prop_b["prediction"] - prop_a["prediction"], 2)
    assert comp["difference_b_minus_a_lakhs"] == expected_diff
    assert comp["absolute_difference_lakhs"] == round(abs(expected_diff), 2)
    assert len(prop_a["shap_explanation"]["feature_contributions"]) == 7
    assert len(prop_b["shap_explanation"]["feature_contributions"]) == 7
    print("  >>> TEST 1 PASSED.")

    # ----------------------------------------------------
    # TEST 2: Rare Location Handling in Comparison
    # ----------------------------------------------------
    print("\n==========================================")
    print(" TEST 2: Comparison with Rare/Unknown Locality")
    print("==========================================")
    rare_b = {
        "location": "NonExistent Sector 999",
        "area_type": "Super built-up Area",
        "availability": "Under Construction",
        "total_sqft": 1200,
        "bhk": 2,
        "bath": 2,
        "balcony": 1
    }
    status, data = client_runner("/compare", {"property_a": payload_a, "property_b": rare_b})
    print(f"HTTP Status: {status}")
    assert status == 200, f"Expected status 200, got {status}"
    assert data["property_b"]["is_rare_location"] is True
    print(f"Property B is_rare_location: {data['property_b']['is_rare_location']}")
    print(f"Property B location_note:    {data['property_b']['location_note']}")
    print(f"Property B valuation:        ₹{data['property_b']['prediction']:.2f} Lakhs")
    print(f"Difference:                  ₹{data['comparison']['difference_b_minus_a_lakhs']:.2f} Lakhs")
    print("  >>> TEST 2 Rare Location PASSED.")

    # ----------------------------------------------------
    # TEST 3: Invalid Input Validation Rejection
    # ----------------------------------------------------
    print("\n==========================================")
    print(" TEST 3: Input Validation Error Rejection")
    print("==========================================")
    invalid_b = payload_b.copy()
    invalid_b["total_sqft"] = -500
    status, data = client_runner("/compare", {"property_a": payload_a, "property_b": invalid_b})
    print(f"HTTP Status (Negative Sqft): {status}")
    print(f"Error Message: {data.get('error')}")
    assert status == 400, f"Expected 400, got {status}"
    assert "positive" in data.get("error", "").lower()

    # Layout violation
    invalid_layout_a = payload_a.copy()
    invalid_layout_a["total_sqft"] = 200
    invalid_layout_a["bhk"] = 3
    status, data = client_runner("/compare", {"property_a": invalid_layout_a, "property_b": payload_b})
    print(f"HTTP Status (Physical layout): {status}")
    print(f"Error Message: {data.get('error')}")
    assert status == 400, f"Expected 400, got {status}"
    print("  >>> TEST 3 Validation PASSED.")

    # ----------------------------------------------------
    # TEST 6: Experimental /predict-directions & Direct CatBoost Verification
    # ----------------------------------------------------
    print("\n==========================================")
    print(" TEST 6: Experimental 8-Direction CatBoost Endpoint")
    print("==========================================")
    dir_payload = {
        "location": "Whitefield",
        "area_type": "Super built-up Area",
        "availability": "Ready To Move",
        "total_sqft": 1500,
        "bhk": 3,
        "bath": 2,
        "balcony": 2
    }
    status, data = client_runner("/predict-directions", dir_payload)
    print(f"HTTP Status: {status}")
    assert status == 200, f"Expected status 200, got {status}"
    assert data.get("experimental") is True
    assert len(data["directions"]) == 8, f"Expected 8 directions, got {len(data['directions'])}"
    assert "overall_prediction_uncertainty" in data["reliability_warnings"]
    assert "direction_difference_uncertainty" in data["reliability_warnings"]

    # Direct CatBoost inference cross-check for all 8 directions
    import pickle
    import pandas as pd
    from catboost import Pool
    with open("experiments/direction_model_catboost/catboost_direction_model.pkl", "rb") as f:
        cb_model = pickle.load(f)
    cols = ["city", "neighbourhood", "area_type", "total_sqft", "bhk", "bath", "balcony", "facing"]
    cat_cols = ["city", "neighbourhood", "area_type", "facing"]
    for item in data["directions"]:
        df_row = pd.DataFrame([{
            "city": "bangalore",
            "neighbourhood": "Whitefield",
            "area_type": "Super Area",
            "total_sqft": 1500.0,
            "bhk": 3.0,
            "bath": 2.0,
            "balcony": 2.0,
            "facing": item["direction"],
        }], columns=cols)
        direct_pred = round(float(cb_model.predict(Pool(df_row, cat_features=cat_cols))[0]), 2)
        assert abs(item["predicted_price_lakhs"] - direct_pred) < 1e-6, (
            f"Mismatch for {item['direction']}: endpoint={item['predicted_price_lakhs']} vs direct={direct_pred}"
        )
    print("  >>> Direct CatBoost 8-direction cross-check PASSED (exact match).")

    # Carpet Area support check
    carpet_payload = {**dir_payload, "area_type": "Carpet Area"}
    status, _ = client_runner("/predict-directions", carpet_payload)
    assert status == 200, f"Expected 200 for Carpet Area, got {status}"

    # Validation rejections (unsupported area types, under construction, out-of-range sqft)
    for label, bad_patch in [
        ("Plot Area", {"area_type": "Plot Area"}),
        ("Built-up Area", {"area_type": "Built-up Area"}),
        ("Under Construction", {"availability": "Under Construction"}),
        ("Out-of-range Sqft", {"total_sqft": 20000}),
    ]:
        bad_payload = {**dir_payload, **bad_patch}
        status, err_data = client_runner("/predict-directions", bad_payload)
        print(f"  Rejection [{label}]: HTTP {status} -> {err_data.get('error')}")
        assert status == 400, f"Expected 400 for {label}, got {status}"

    # Tier 1 alias check: Battarahalli -> Bhattarahalli
    alias_payload = {**dir_payload, "location": "Battarahalli"}
    status, alias_data = client_runner("/predict-directions", alias_payload)
    assert status == 200
    assert alias_data["model_tier"] == "neighbourhood_aware"
    assert alias_data["match_type"] == "alias"
    assert alias_data["property_summary"]["neighbourhood"] == "Bhattarahalli"
    print("  >>> Tier 1 alias routing (Battarahalli -> Bhattarahalli) PASSED.")

    # Tier 2 fallback check: 1st Phase JP Nagar & Electronic City Phase II + direct CatBoost cross-check
    with open("experiments/direction_fallback/catboost_city_direction_model.pkl", "rb") as f:
        cb_city_model = pickle.load(f)
    t2_cols = ["city", "area_type", "total_sqft", "bhk", "bath", "balcony", "facing"]
    t2_cats = ["city", "area_type", "facing"]

    for t2_loc in ["1st Phase JP Nagar", "Electronic City Phase II"]:
        t2_payload = {**dir_payload, "location": t2_loc}
        status, t2_data = client_runner("/predict-directions", t2_payload)
        assert status == 200, f"Expected 200 for {t2_loc}, got {status}"
        assert t2_data["model_tier"] == "city_level_fallback"
        assert len(t2_data["directions"]) == 8
        for item in t2_data["directions"]:
            df_row = pd.DataFrame([{
                "city": "bangalore",
                "area_type": "Super Area",
                "total_sqft": 1500.0,
                "bhk": 3.0,
                "bath": 2.0,
                "balcony": 2.0,
                "facing": item["direction"],
            }], columns=t2_cols)
            direct_pred = round(float(cb_city_model.predict(Pool(df_row, cat_features=t2_cats))[0]), 2)
            assert abs(item["predicted_price_lakhs"] - direct_pred) < 1e-6
    print("  >>> Tier 2 City-Level Fallback (1st Phase JP Nagar, Electronic City Phase II) & direct cross-check PASSED.")

    print("  >>> TEST 6 Experimental 8-Direction & Validations PASSED.")

    # ----------------------------------------------------
    # TEST 7: Single Valuation & Compare with Optional Facing
    # ----------------------------------------------------
    print("\n==========================================")
    print(" TEST 7: Optional Facing in /predict & /compare")
    print("==========================================")
    single_facing_payload = {**dir_payload, "facing": "East"}
    status, s_data = client_runner("/predict", single_facing_payload)
    assert status == 200
    assert abs(s_data["prediction"] - 82.87) < 0.1, "XGBoost prediction altered!"
    exp_val = s_data["experimental_direction_valuation"]
    assert exp_val["eligible"] is True and exp_val["facing"] == "East"
    assert "shap_explanation" in exp_val and len(exp_val["shap_explanation"]["feature_contributions"]) == 8
    assert "oof_margin_lakhs" in exp_val and "lower_bound_lakhs" in exp_val
    print(f"  /predict XGBoost: ₹{s_data['prediction']:.2f}L | CatBoost (East): ₹{exp_val['predicted_price_lakhs']:.2f}L")

    # Verify all 8 directions in /predict exactly match /predict-directions (Tier 1 Whitefield)
    _, dir8_data = client_runner("/predict-directions", dir_payload)
    dir8_map = {item["direction"]: item["predicted_price_lakhs"] for item in dir8_data["directions"]}
    for d_name, expected_p in dir8_map.items():
        st_d, d_res = client_runner("/predict", {**dir_payload, "facing": d_name})
        assert st_d == 200
        assert d_res["experimental_direction_valuation"]["predicted_price_lakhs"] == expected_p
    print("  /predict all 8 directions exactly match /predict-directions (Tier 1 Whitefield).")

    # Ineligible for CatBoost (Under Construction) -> XGBoost still 200
    inelig_payload = {**dir_payload, "availability": "Under Construction", "facing": "East"}
    status, inelig_data = client_runner("/predict", inelig_payload)
    assert status == 200
    assert inelig_data["experimental_direction_valuation"]["eligible"] is False
    print(f"  /predict ineligible CatBoost fallback: HTTP 200, eligible=False")

    # Identical properties with different facing directions (East vs West) + pct diff + direct check
    comp_identical_diff_dir = {
        "property_a": {**dir_payload, "facing": "East"},
        "property_b": {**dir_payload, "facing": "West"},
    }
    status, c_data = client_runner("/compare", comp_identical_diff_dir)
    assert status == 200
    assert c_data["comparison"]["difference_b_minus_a_lakhs"] == 0.0
    dc = c_data["direction_comparison"]
    assert dc["eligible_for_comparison"] is True
    assert dc["facing_a"] == "East" and dc["facing_b"] == "West"
    assert dc["prediction_a_lakhs"] == dir8_map["East"]
    assert dc["prediction_b_lakhs"] == dir8_map["West"]
    assert "percentage_difference_b_vs_a" in dc and "absolute_percentage_difference" in dc
    print(f"  /compare identical props (East vs West): XGBoost diff=₹0.00L | CatBoost diff=₹{dc['difference_b_minus_a_lakhs']:.2f}L ({dc['percentage_difference_b_vs_a']:.2f}%)")

    # Different properties with different facing directions (Whitefield East vs Hebbal North-West, both Tier 1)
    comp_diff_props = {
        "property_a": {**dir_payload, "location": "Whitefield", "facing": "East"},
        "property_b": {"location": "Hebbal", "area_type": "Super built-up Area", "availability": "Ready To Move", "total_sqft": 1800, "bhk": 3, "bath": 3, "balcony": 2, "facing": "North-West"},
    }
    status, dp_data = client_runner("/compare", comp_diff_props)
    assert status == 200
    dpdc = dp_data["direction_comparison"]
    assert dpdc["eligible_for_comparison"] is True and dpdc["model_tier"] == "neighbourhood_aware"
    heb_row = pd.DataFrame([{"city": "bangalore", "neighbourhood": "Hebbal", "area_type": "Super Area", "total_sqft": 1800.0, "bhk": 3.0, "bath": 3.0, "balcony": 2.0, "facing": "North-West"}], columns=cols)
    heb_direct = round(float(cb_model.predict(Pool(heb_row, cat_features=cat_cols))[0]), 2)
    assert dpdc["prediction_b_lakhs"] == heb_direct
    print(f"  /compare different props (Whitefield East vs Hebbal NW): CatBoost diff=₹{dpdc['difference_b_minus_a_lakhs']:.2f}L ({dpdc['percentage_difference_b_vs_a']:.2f}%) [direct verified]")

    # Mixed eligibility (one specified, one Not Specified) -> XGBoost primary + single_available_estimate
    comp_mixed = {
        "property_a": {**dir_payload, "facing": "East"},
        "property_b": {**dir_payload, "facing": "Not Specified"},
    }
    status, m_data = client_runner("/compare", comp_mixed)
    assert status == 200
    assert m_data["direction_comparison"]["eligible_for_comparison"] is False
    sae = m_data["direction_comparison"]["single_available_estimate"]
    assert sae is not None and sae["property_label"] == "Property A" and sae["detail"]["predicted_price_lakhs"] == dir8_map["East"]
    print("  /compare one direction specified: XGBoost primary + single_available_estimate for Property A")

    # Both Not Specified -> XGBoost primary, status=not_requested
    comp_none = {
        "property_a": {**dir_payload, "facing": "Not Specified"},
        "property_b": {**dir_payload, "facing": "Not Specified"},
    }
    status, n_data = client_runner("/compare", comp_none)
    assert status == 200
    assert n_data["direction_comparison"]["eligible_for_comparison"] is False
    assert n_data["direction_comparison"]["status"] == "not_requested"
    print("  /compare both Not Specified: XGBoost primary, status=not_requested")

    # Mixed CatBoost tiers (Whitefield Tier 1 vs 1st Phase JP Nagar Tier 2) -> align both to Tier 2
    comp_mixed_tiers = {
        "property_a": {**dir_payload, "location": "Whitefield", "facing": "East"},
        "property_b": {**dir_payload, "location": "1st Phase JP Nagar", "facing": "West"},
    }
    status, mt_data = client_runner("/compare", comp_mixed_tiers)
    assert status == 200
    mtdc = mt_data["direction_comparison"]
    assert mtdc["eligible_for_comparison"] is True
    assert mtdc["aligned_to_city_fallback"] is True
    assert mtdc["model_tier"] == "city_level_fallback"
    print(f"  /compare mixed tiers (Whitefield vs 1st Phase JP Nagar): aligned_to_city_fallback=True, diff=₹{mtdc['difference_b_minus_a_lakhs']:.2f}L")

    # Single /predict with Not Specified facing on eligible property -> can_run_8_directions=True
    status, ns_data = client_runner("/predict", {**dir_payload, "facing": "Not Specified"})
    assert status == 200
    assert ns_data["experimental_direction_valuation"]["can_run_8_directions"] is True
    print("  /predict Not Specified facing: can_run_8_directions=True")

    print("  >>> TEST 7 Optional Facing in /predict & /compare PASSED.")

    # ----------------------------------------------------
    # TEST 8: All 197 Frequent XGBoost Locality Routing Decisions
    # ----------------------------------------------------
    print("\n==========================================")
    print(" TEST 8: All 197 Locality Routing Audit")
    print("==========================================")
    from src.direction_experimental import ExperimentalDirectionEngine
    with open("model.bin", "rb") as f:
        xgb_pipe = pickle.load(f)
    xgb_locs = sorted(list(xgb_pipe.named_steps["preprocessor"].named_steps["rare_grouper"].frequent_categories_))
    assert len(xgb_locs) == 197
    t1_count = 0
    t2_count = 0
    for loc in xgb_locs:
        tier, _, _ = ExperimentalDirectionEngine.resolve_locality_tier(loc)
        if tier == "neighbourhood_aware":
            t1_count += 1
        elif tier == "city_level_fallback":
            t2_count += 1
        else:
            raise AssertionError(f"Unexpected tier {tier} for {loc}")
    assert t1_count == 112 and t2_count == 85, f"Expected 112/85, got {t1_count}/{t2_count}"
    print(f"  All 197 localities routed cleanly: Tier 1={t1_count} (56.85%), Tier 2={t2_count} (43.15%), Total=197 (100.0%)")
    print("  >>> TEST 8 All 197 Locality Routing PASSED.")

def main():
    # Always check model and dataset hashes first
    test_model_integrity()

    # Check if server is running
    server_online = False
    try:
        r = requests.get(f"http://{HOST}:{PORT}/locations", timeout=1.5)
        if r.status_code == 200:
            server_online = True
    except Exception:
        server_online = False

    if server_online:
        print(f"\n[INFO] Connected to active valuation server at http://{HOST}:{PORT}/")
        def http_runner(endpoint, payload):
            url = f"http://{HOST}:{PORT}{endpoint}"
            res = requests.post(url, json=payload)
            return res.status_code, res.json()
        run_tests_with_client(http_runner)
    else:
        print(f"\n[INFO] Standalone mode: Testing in-process via Flask test client...")
        from predict import app
        test_client = app.test_client()
        def inprocess_runner(endpoint, payload):
            res = test_client.post(endpoint, json=payload)
            return res.status_code, res.get_json()
        run_tests_with_client(inprocess_runner)

    print("\n==========================================")
    print(" ALL 5 PHASE 6A VERIFICATION TESTS COMPLETED SUCCESSFULLY!")
    print("==========================================")

if __name__ == "__main__":
    main()
