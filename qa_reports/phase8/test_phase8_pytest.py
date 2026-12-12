"""
Phase 8 Comprehensive Pytest Suite (Unit, API, Security, Routing, & Coverage)
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

import predict as app_mod
from src.direction_experimental import (
    CANONICAL_DIRECTIONS,
    SAFE_LOCALITY_ALIASES,
    ExperimentalDirectionEngine,
)
from src.explainability import PropertyValuationExplainer
from src.transformers import RareCategoryGrouper
from src.uncertainty import PropertyValuationUncertainty

BASE_PROP = {
    "location": "Whitefield",
    "area_type": "Super built-up Area",
    "availability": "Ready To Move",
    "total_sqft": 1500,
    "bhk": 3,
    "bath": 2,
    "balcony": 2,
}


@pytest.fixture(scope="module")
def client():
    return app_mod.app.test_client()


@pytest.fixture(scope="module")
def engine():
    return ExperimentalDirectionEngine()


def test_health_and_security_headers(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.get_json()
    assert data["status"] == "ok"
    assert data["xgboost_ready"] is True
    assert data["catboost_tier1_ready"] is True
    assert data["catboost_tier2_ready"] is True
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    assert r.headers.get("X-Frame-Options") == "DENY"
    assert "Content-Security-Policy" in r.headers
    assert r.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"


def test_get_index_and_locations(client):
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert b"escapeHtml" in r_idx.data
    r_loc = client.get("/locations")
    assert r_loc.status_code == 200
    assert r_loc.get_json()["count"] == 197


def test_payload_too_large_413(client):
    oversized = {**BASE_PROP, "blob": "X" * (70 * 1024)}
    r = client.post("/predict", json=oversized)
    assert r.status_code == 413
    assert "too large" in r.get_json()["error"].lower()


def test_rate_limiter_429(client, monkeypatch):
    monkeypatch.setattr(app_mod, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(app_mod, "RATE_LIMIT_MAX_REQUESTS", 3)
    monkeypatch.setattr(app_mod, "RATE_LIMIT_WINDOW_SEC", 60)
    app_mod._rate_buckets.clear()
    headers = {"X-Forwarded-For": "10.99.99.99"}
    for _ in range(3):
        assert client.post("/predict", json=BASE_PROP, headers=headers).status_code == 200
    r4 = client.post("/predict", json=BASE_PROP, headers=headers)
    assert r4.status_code == 429
    assert "rate limit" in r4.get_json()["error"].lower()
    app_mod._rate_buckets.clear()


def test_rare_category_grouper():
    df = pd.DataFrame({"loc": ["A", "A", "A", "B"], "x": [1, 2, 3, 4]})
    g = RareCategoryGrouper(min_frequency=2, column="loc")
    out = g.fit_transform(df)
    assert list(out["loc"]) == ["A", "A", "A", "other"]


def test_uncertainty_and_explainer_direct():
    unc = PropertyValuationUncertainty(model_path=str(BASE_DIR / "model.bin"))
    res = unc.predict_with_interval({
        "location": "Whitefield",
        "area_type": "Super built-up  Area",
        "availability": "Ready To Move",
        "total_sqft": 1500,
        "bhk": 3,
        "bath": 2,
        "balcony": 2,
    })
    assert abs(res["prediction"] - 82.87) < 0.1
    assert res["upper_bound"] > res["lower_bound"]

    with pytest.raises(FileNotFoundError):
        PropertyValuationUncertainty(model_path="nonexistent_model.bin")
    with pytest.raises(FileNotFoundError):
        PropertyValuationExplainer(model_path="nonexistent_model.bin")


def test_direction_engine_routing_and_missing_models(engine):
    for alias, target in SAFE_LOCALITY_ALIASES.items():
        t, res, mt = engine.resolve_locality_tier(alias)
        assert (t, res, mt) == ("neighbourhood_aware", target, "alias")

    with pytest.raises(FileNotFoundError):
        ExperimentalDirectionEngine(
            tier1_model_path=Path("missing1.pkl"),
            tier1_report_path=Path("missing1.json"),
            tier2_model_path=Path("missing2.pkl"),
            tier2_report_path=Path("missing2.json"),
        )


def test_direction_engine_validations_and_optional(engine):
    assert engine.evaluate_optional_facing("not_dict")["status"] == "not_specified"
    assert engine.evaluate_optional_facing({**BASE_PROP, "facing": "Not Specified"})["status"] == "not_specified"
    assert engine.evaluate_optional_facing({**BASE_PROP, "facing": "BadDir"})["status"] == "unsupported_direction"
    assert engine.evaluate_optional_facing({**BASE_PROP, "facing": "East", "area_type": "Plot Area"})["status"] == "ineligible"

    for bad in [
        "bad",
        {**BASE_PROP, "availability": "Under Construction"},
        {**BASE_PROP, "location": ""},
        {**BASE_PROP, "area_type": "Plot Area"},
        {**BASE_PROP, "area_type": "Invalid"},
        {**BASE_PROP, "total_sqft": 50},
        {**BASE_PROP, "total_sqft": "nan_str"},
        {**BASE_PROP, "bhk": 0},
        {**BASE_PROP, "bhk": "x"},
        {**BASE_PROP, "total_sqft": 200, "bhk": 3},
        {**BASE_PROP, "bath": 0},
        {**BASE_PROP, "bath": 8, "bhk": 3},
        {**BASE_PROP, "bath": "x"},
        {**BASE_PROP, "balcony": -1},
        {**BASE_PROP, "balcony": "x"},
    ]:
        cleaned, err = engine.validate_input(bad)
        assert cleaned is None and err is not None


def test_predict_validation_branches(client):
    bad_payloads = [
        {**BASE_PROP, "location": ""},
        {**BASE_PROP, "area_type": "Bad"},
        {**BASE_PROP, "availability": "Bad"},
        {**BASE_PROP, "total_sqft": -10},
        {**BASE_PROP, "total_sqft": 99999},
        {**BASE_PROP, "total_sqft": "bad"},
        {**BASE_PROP, "bhk": 0},
        {**BASE_PROP, "bhk": "bad"},
        {**BASE_PROP, "bath": -1},
        {**BASE_PROP, "bath": "bad"},
        {**BASE_PROP, "balcony": -1},
        {**BASE_PROP, "balcony": "bad"},
        {**BASE_PROP, "total_sqft": 200, "bhk": 3},
    ]
    for bp in bad_payloads:
        r = client.post("/predict", json=bp)
        assert r.status_code == 400
    assert client.post("/predict", data="{bad", content_type="application/json").status_code == 400
    assert client.post("/predict", json=[1, 2]).status_code == 400


def test_compare_flat_nested_and_error_branches(client):
    # Missing property_a/b
    assert client.post("/compare", json={"foo": "bar"}).status_code == 400
    assert client.post("/compare", json=[1]).status_code == 400
    # Flat a_ / b_ prefix support
    flat = {f"a_{k}": v for k, v in BASE_PROP.items()}
    flat.update({f"b_{k}": v for k, v in BASE_PROP.items()})
    flat["a_facing"] = "East"
    flat["b_facing"] = "West"
    r = client.post("/compare", json=flat)
    assert r.status_code == 200
    dc = r.get_json()["direction_comparison"]
    assert dc["eligible_for_comparison"] is True
    assert dc["percentage_difference_b_vs_a"] < 0

    # Invalid property A & B
    assert client.post("/compare", json={"property_a": {**BASE_PROP, "total_sqft": -1}, "property_b": BASE_PROP}).status_code == 400
    assert client.post("/compare", json={"property_a": BASE_PROP, "property_b": {**BASE_PROP, "total_sqft": -1}}).status_code == 400


def test_predict_directions_tier1_tier2_and_errors(client):
    r1 = client.post("/predict-directions", json=BASE_PROP)
    assert r1.status_code == 200
    assert r1.get_json()["model_tier"] == "neighbourhood_aware"

    r2 = client.post("/predict-directions", json={**BASE_PROP, "location": "1st Phase JP Nagar"})
    assert r2.status_code == 200
    assert r2.get_json()["model_tier"] == "city_level_fallback"

    assert client.post("/predict-directions", json={**BASE_PROP, "area_type": "Plot Area"}).status_code == 400
    assert client.post("/predict-directions", json={**BASE_PROP, "availability": "Under Construction"}).status_code == 400
