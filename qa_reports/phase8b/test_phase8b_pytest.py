"""
Phase 8B Expanded Pytest Suite (targets >=85% meaningful coverage)
Imports Phase 8 tests and adds coverage for explainability plots, form payloads,
and unavailable-engine / error-handler branches without altering ML behaviour.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "qa_reports" / "phase8"))

from test_phase8_pytest import *  # noqa: F401,F403
import predict as app_mod
from src.explainability import PropertyValuationExplainer
from src.transformers import RareCategoryGrouper


def test_rare_category_grouper_non_dataframe():
    arr = {"loc": ["A", "A", "B"]}
    g = RareCategoryGrouper(min_frequency=2, column="loc").fit(arr)
    out = g.transform(arr)
    assert list(out["loc"]) == ["A", "A", "other"]


def test_explainer_plot_generation_to_tmp(tmp_path):
    exp = PropertyValuationExplainer(model_path=str(BASE_DIR / "model.bin"))
    sample_df = pd.DataFrame([
        {
            "location": "Whitefield",
            "area_type": "Super built-up  Area",
            "availability": "Ready To Move",
            "total_sqft": 1500.0,
            "bhk": 3,
            "bath": 2.0,
            "balcony": 2.0,
        },
        {
            "location": "Indiranagar",
            "area_type": "Plot  Area",
            "availability": "Under Construction",
            "total_sqft": 2400.0,
            "bhk": 4,
            "bath": 4.0,
            "balcony": 2.0,
        },
    ])
    global_out = tmp_path / "global_shap.png"
    local_out = tmp_path / "local_shap.png"
    explanation = exp.explain_prediction(sample_df.iloc[0].to_dict(), top_n=5)
    exp.plot_local_explanation(explanation, title="Whitefield Test", save_path=str(local_out))
    exp.generate_global_summary(sample_df, save_path=str(global_out), max_display=5)
    assert global_out.exists() and global_out.stat().st_size > 0
    assert local_out.exists() and local_out.stat().st_size > 0


def test_form_payloads_and_unavailable_direction_engine(client, monkeypatch):
    # Form-encoded POST fallback
    r_form = client.post("/predict", data=BASE_PROP)
    assert r_form.status_code == 200

    # Unavailable direction engine -> /predict still 200, /predict-directions 503, /health 200
    monkeypatch.setattr(app_mod, "direction_engine", None)
    r_pred = client.post("/predict", json={**BASE_PROP, "facing": "East"})
    assert r_pred.status_code == 200
    assert r_pred.get_json()["experimental_direction_valuation"]["status"] == "unavailable"

    r_dir = client.post("/predict-directions", json=BASE_PROP)
    assert r_dir.status_code == 503

    r_hlth = client.get("/health")
    assert r_hlth.status_code == 200
    assert r_hlth.get_json()["catboost_tier1_ready"] is False


def test_internal_500_handlers_without_stack_trace(client, monkeypatch):
    with patch.object(app_mod, "evaluate_single_property", side_effect=RuntimeError("boom")):
        r1 = client.post("/predict", json=BASE_PROP)
        assert r1.status_code == 500
        assert "boom" not in r1.get_json()["error"]

        r2 = client.post("/compare", json={"property_a": BASE_PROP, "property_b": BASE_PROP})
        assert r2.status_code == 500
        assert "boom" not in r2.get_json()["error"]
