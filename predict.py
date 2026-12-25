import os
import time
import threading
import logging
from collections import defaultdict, deque
from flask import Flask, request, jsonify, render_template
from werkzeug.exceptions import HTTPException
import pandas as pd

from src.transformers import RareCategoryGrouper
from src.uncertainty import PropertyValuationUncertainty
from src.explainability import PropertyValuationExplainer

try:
    from src.direction_experimental import (
        ExperimentalDirectionEngine,
        VERIFIED_BENGALURU_NEIGHBOURHOODS,
    )
    has_direction_module = True
except Exception as e:
    has_direction_module = False
    VERIFIED_BENGALURU_NEIGHBOURHOODS = []
    logging.getLogger('bengaluru_valuation').warning(
        "Experimental direction module unavailable: %s", str(e)
    )

# Optional CORS support if installed
try:
    from flask_cors import CORS
    has_cors = True
except ImportError:
    has_cors = False

# Optional Waitress WSGI server support if installed
try:
    from waitress import serve
    has_waitress = True
except ImportError:
    has_waitress = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('bengaluru_valuation')

app = Flask(__name__, template_folder='templates')
app.config['MAX_CONTENT_LENGTH'] = int(os.environ.get('MAX_CONTENT_LENGTH_BYTES', 64 * 1024))
if has_cors:
    allowed_origins = [
        origin.strip()
        for origin in os.environ.get(
            "CORS_ORIGINS",
            "http://localhost:9696,http://127.0.0.1:9696,http://localhost:9697,http://127.0.0.1:9697",
        ).split(",")
        if origin.strip()
    ]
    CORS(app, origins=allowed_origins)

# Thread-safe sliding-window rate limiter for ML inference endpoints
RATE_LIMIT_ENABLED = os.environ.get("RATE_LIMIT_ENABLED", "true").strip().lower() == "true"
RATE_LIMIT_MAX_REQUESTS = int(os.environ.get("RATE_LIMIT_MAX_REQUESTS", 120))
RATE_LIMIT_WINDOW_SEC = int(os.environ.get("RATE_LIMIT_WINDOW_SEC", 60))
_rate_lock = threading.Lock()
_rate_buckets = defaultdict(deque)
_RATE_LIMITED_PATHS = {"/predict", "/compare", "/predict-directions"}


@app.before_request
def enforce_rate_limit():
    if not RATE_LIMIT_ENABLED or request.method != "POST" or request.path not in _RATE_LIMITED_PATHS:
        return None
    client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "local").split(",")[0].strip()
    now = time.monotonic()
    with _rate_lock:
        bucket = _rate_buckets[client_ip]
        cutoff = now - RATE_LIMIT_WINDOW_SEC
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= RATE_LIMIT_MAX_REQUESTS:
            return jsonify({
                "error": "Rate limit exceeded. Please wait before sending more valuation requests."
            }), 429
        bucket.append(now)
    return None


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com https://cdn.jsdelivr.net; "
        "img-src 'self' data:;",
    )
    return response


@app.errorhandler(413)
def request_entity_too_large(_err):
    return jsonify({
        "error": "Request payload too large. Maximum allowed size is 64 KB."
    }), 413

# Load model pipeline, uncertainty engine, and SHAP explainer once at startup
MODEL_PATH = "model.bin"
logger.info("Initializing ML valuation engines from %s...", MODEL_PATH)

uncertainty_engine = PropertyValuationUncertainty(model_path=MODEL_PATH, default_coverage=0.90)
explainer_engine = PropertyValuationExplainer(model_path=MODEL_PATH)

# Extract learned frequent locations from the pipeline
rare_grouper = uncertainty_engine.pipeline.named_steps['preprocessor'].named_steps['rare_grouper']
FREQUENT_LOCATIONS = sorted(list(rare_grouper.frequent_categories_))
logger.info("Loaded %d frequent locations for Bengaluru.", len(FREQUENT_LOCATIONS))

# Load experimental CatBoost 8-direction engine separately (graceful fallback if unavailable)
direction_engine = None
direction_engine_error = None
if has_direction_module:
    try:
        direction_engine = ExperimentalDirectionEngine()
        logger.info(
            "Loaded experimental CatBoost 8-direction engine (%d verified Bengaluru localities).",
            len(VERIFIED_BENGALURU_NEIGHBOURHOODS),
        )
    except Exception as e:
        direction_engine_error = str(e)
        logger.warning("Experimental CatBoost direction engine failed to load: %s", direction_engine_error)
else:
    direction_engine_error = "Experimental direction module could not be imported."

VALID_AREA_TYPES = {
    'Super built-up Area': 'Super built-up  Area',
    'Super built-up  Area': 'Super built-up  Area',
    'Built-up Area': 'Built-up  Area',
    'Built-up  Area': 'Built-up  Area',
    'Plot Area': 'Plot  Area',
    'Plot  Area': 'Plot  Area',
    'Carpet Area': 'Carpet  Area',
    'Carpet  Area': 'Carpet  Area'
}

VALID_AVAILABILITIES = ['Ready To Move', 'Under Construction']

def validate_property_input(data):
    """
    Server-side validation for incoming property inputs.
    Returns (cleaned_dict, error_message).
    """
    if not isinstance(data, dict):
        return None, "Invalid payload format. Expected a JSON object."

    # Location
    location_raw = data.get("location")
    if not location_raw or not str(location_raw).strip():
        return None, "Location is required. Please specify a neighborhood or area name."
    location = str(location_raw).strip()

    # Area Type
    area_type_raw = data.get("area_type")
    if not area_type_raw or str(area_type_raw).strip() not in VALID_AREA_TYPES:
        return None, f"Invalid area type. Choose from: Super built-up Area, Built-up Area, Plot Area, Carpet Area."
    area_type = VALID_AREA_TYPES[str(area_type_raw).strip()]

    # Availability
    availability_raw = data.get("availability")
    if not availability_raw or str(availability_raw).strip() not in VALID_AVAILABILITIES:
        return None, f"Invalid availability status. Choose from: Ready To Move, Under Construction."
    availability = str(availability_raw).strip()

    # Total Square Feet
    try:
        total_sqft = float(data.get("total_sqft", 0))
        if total_sqft <= 0:
            return None, "Total square feet must be a positive number greater than 0."
        if total_sqft < 100 or total_sqft > 50000:
            return None, "Total square feet must be between 100 and 50,000 sqft."
    except (ValueError, TypeError):
        return None, "Total square feet must be a valid numeric value."

    # BHK
    try:
        bhk = int(data.get("bhk", 0))
        if bhk < 1 or bhk > 20:
            return None, "Number of bedrooms (BHK) must be an integer between 1 and 20."
    except (ValueError, TypeError):
        return None, "Bedrooms (BHK) must be an integer."

    # Bathrooms
    try:
        bath = float(data.get("bath", 0))
        if bath < 0 or bath > 20:
            return None, "Number of bathrooms must be between 0 and 20."
    except (ValueError, TypeError):
        return None, "Bathrooms must be a valid number."

    # Balconies
    try:
        balcony = float(data.get("balcony", 0))
        if balcony < 0 or balcony > 10:
            return None, "Number of balconies must be between 0 and 10."
    except (ValueError, TypeError):
        return None, "Balconies must be a valid number."

    # Physical consistency check
    if (total_sqft / bhk) < 150:
        return None, f"Physical layout warning: {total_sqft} sqft is unusually small for a {bhk} BHK property (less than 150 sqft per bedroom)."

    cleaned = {
        'location': location,
        'area_type': area_type,
        'availability': availability,
        'total_sqft': total_sqft,
        'bhk': bhk,
        'bath': bath,
        'balcony': balcony
    }
    return cleaned, None

def evaluate_single_property(cleaned_data, raw_payload=None):
    """
    Evaluates a single validated property through the uncertainty engine and SHAP explainer.
    Optionally evaluates experimental CatBoost direction-aware valuation if facing is provided.
    Returns a standardized dictionary without modifying model state.
    """
    # Check if the requested location is frequent or rare
    is_rare = cleaned_data['location'] not in rare_grouper.frequent_categories_

    # 1. Point Prediction & Empirical Prediction Interval
    uncertainty_res = uncertainty_engine.predict_with_interval(cleaned_data, coverage_level=0.90)

    # 2. Local SHAP Explanation
    shap_res = explainer_engine.explain_prediction(cleaned_data, top_n=5)

    # 3. Optional Experimental CatBoost Direction-Aware Valuation
    facing_raw = str((raw_payload or {}).get("facing", "")).strip()
    dir_eligible_without_facing = False
    if direction_engine is not None and raw_payload is not None:
        _, dir_err = direction_engine.validate_input(raw_payload)
        dir_eligible_without_facing = (dir_err is None)

    if not facing_raw or facing_raw.lower() in ("not specified", "none", "unspecified"):
        exp_dir_res = {
            "requested": False,
            "eligible": False,
            "status": "not_specified",
            "can_run_8_directions": dir_eligible_without_facing,
        }
    elif direction_engine is None:
        exp_dir_res = {
            "requested": True,
            "eligible": False,
            "status": "unavailable",
            "reason": "Experimental CatBoost direction engine is unavailable. Production XGBoost valuation remains operational.",
        }
    else:
        exp_dir_res = direction_engine.evaluate_optional_facing(raw_payload)

    return {
        "prediction": uncertainty_res["prediction"],
        "lower_bound": uncertainty_res["lower_bound"],
        "upper_bound": uncertainty_res["upper_bound"],
        "interval_width": uncertainty_res["interval_width"],
        "uncertainty_delta": uncertainty_res["uncertainty_delta_lakhs"],
        "coverage_level": 0.90,
        "is_rare_location": is_rare,
        "location_input": cleaned_data["location"],
        "location_note": (
            "Location is not frequently represented in the training data (less than 10 historical records); "
            "the model evaluated this property using the generalized citywide location category."
            if is_rare else "Location recognized in primary training distribution."
        ),
        "shap_explanation": {
            "base_value_lakhs": shap_res["base_value_lakhs"],
            "reconstructed_price_lakhs": shap_res["reconstructed_price_lakhs"],
            "top_positive_contributors": shap_res["top_positive_contributors"],
            "top_negative_contributors": shap_res["top_negative_contributors"],
            "feature_contributions": shap_res["feature_contributions"],
            "relative_influence_factors": shap_res["relative_influence_factors"],
            "zero_total_shap": shap_res["zero_total_shap"],
            "total_abs_shap": shap_res["total_abs_shap"],
        },
        "model_metadata": {
            "algorithm": "XGBoost Regressor (100 estimators, max_depth=6)",
            "dataset": "Bengaluru House Prices (12,025 cleaned records)",
            "test_r2": 0.6465,
            "test_mae_lakhs": 34.93,
            "uncertainty_calibration": "Out-of-fold cross-validation on 9,620 training records (89.23% independent test coverage)"
        },
        "experimental_direction_valuation": exp_dir_res,
        "disclaimer": uncertainty_res["disclaimer"]
    }

if direction_engine is not None:
    ALL_DIRECTION_LOCATIONS = sorted(set(FREQUENT_LOCATIONS) | set(VERIFIED_BENGALURU_NEIGHBOURHOODS))
else:
    ALL_DIRECTION_LOCATIONS = []

@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        locations=FREQUENT_LOCATIONS,
        direction_locations=ALL_DIRECTION_LOCATIONS,
        direction_available=(direction_engine is not None),
    )

@app.route("/health", methods=["GET"])
def health():
    xgb_ready = (uncertainty_engine is not None) and (explainer_engine is not None)
    t1_ready = (direction_engine is not None) and (direction_engine.tier1_model is not None)
    t2_ready = (direction_engine is not None) and (direction_engine.tier2_model is not None)
    status_code = 200 if xgb_ready else 503
    return jsonify({
        "status": "ok" if xgb_ready else "degraded",
        "xgboost_ready": xgb_ready,
        "catboost_tier1_ready": t1_ready,
        "catboost_tier2_ready": t2_ready,
        "wsgi_server": "waitress" if has_waitress else "flask_dev",
    }), status_code

@app.route("/locations", methods=["GET"])
def get_locations():
    return jsonify({
        "frequent_locations": FREQUENT_LOCATIONS,
        "count": len(FREQUENT_LOCATIONS)
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(force=True, silent=True)
        if payload is None:
            payload = request.form.to_dict()

        cleaned_data, error = validate_property_input(payload)
        if error:
            logger.warning("Validation failure: %s", error)
            return jsonify({"error": error}), 400

        response = evaluate_single_property(cleaned_data, raw_payload=payload)
        return jsonify(response), 200

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Unhandled prediction error: %s", str(e), exc_info=True)
        return jsonify({
            "error": "An internal server error occurred while processing the valuation request. Please verify inputs."
        }), 500

@app.route("/compare", methods=["POST"])
def compare():
    try:
        payload = request.get_json(force=True, silent=True)
        if payload is None:
            payload = request.form.to_dict()

        if not isinstance(payload, dict):
            return jsonify({
                "error": "Invalid payload format. Expected a JSON object with property_a and property_b."
            }), 400

        # Support nested {"property_a": {...}, "property_b": {...}} or flat prefixes
        raw_a = payload.get("property_a")
        raw_b = payload.get("property_b")

        if raw_a is None or raw_b is None:
            has_a_fields = any(k.startswith("a_") for k in payload.keys())
            has_b_fields = any(k.startswith("b_") for k in payload.keys())
            if has_a_fields and has_b_fields:
                raw_a = {k[2:]: v for k, v in payload.items() if k.startswith("a_")}
                raw_b = {k[2:]: v for k, v in payload.items() if k.startswith("b_")}
            else:
                return jsonify({
                    "error": "Missing property specifications. Please provide both 'property_a' and 'property_b' objects."
                }), 400

        # Validate Property A
        cleaned_a, error_a = validate_property_input(raw_a)
        if error_a:
            logger.warning("Property A validation failure: %s", error_a)
            return jsonify({"error": f"Property A: {error_a}"}), 400

        # Validate Property B
        cleaned_b, error_b = validate_property_input(raw_b)
        if error_b:
            logger.warning("Property B validation failure: %s", error_b)
            return jsonify({"error": f"Property B: {error_b}"}), 400

        # Pass both properties through the existing validated ML pipeline
        result_a = evaluate_single_property(cleaned_a, raw_payload=raw_a)
        result_b = evaluate_single_property(cleaned_b, raw_payload=raw_b)

        # Simple arithmetic comparison between the two XGBoost model predictions
        pred_a = result_a["prediction"]
        pred_b = result_b["prediction"]
        diff_b_minus_a = round(pred_b - pred_a, 2)
        abs_diff = round(abs(pred_b - pred_a), 2)

        if diff_b_minus_a > 0:
            comparison_statement = f"Property B is estimated ₹{abs_diff:.2f} Lakhs higher than Property A by the valuation model."
            higher_property = "Property B"
        elif diff_b_minus_a < 0:
            comparison_statement = f"Property A is estimated ₹{abs_diff:.2f} Lakhs higher than Property B by the valuation model."
            higher_property = "Property A"
        else:
            comparison_statement = "Both properties have identical model valuation estimates."
            higher_property = "Equal"

        # Separate CatBoost experimental direction-aware comparison (only when BOTH are eligible)
        exp_a = result_a["experimental_direction_valuation"]
        exp_b = result_b["experimental_direction_valuation"]
        if exp_a.get("eligible") and exp_b.get("eligible"):
            tier_a = exp_a["model_tier"]
            tier_b = exp_b["model_tier"]
            aligned_to_city = False
            if tier_a != tier_b:
                # Never compare Tier 1 vs Tier 2 directly: align both to Tier 2 (city_level_fallback)
                aligned_to_city = True
                if tier_a != "city_level_fallback":
                    exp_a = direction_engine.evaluate_optional_facing(raw_a, force_tier="city_level_fallback")
                if tier_b != "city_level_fallback":
                    exp_b = direction_engine.evaluate_optional_facing(raw_b, force_tier="city_level_fallback")

            tier_used = exp_a["model_tier"]
            tier_label = exp_a["model_tier_label"]
            cb_a = exp_a["predicted_price_lakhs"]
            cb_b = exp_b["predicted_price_lakhs"]
            cb_diff = round(cb_b - cb_a, 2)
            cb_abs = round(abs(cb_diff), 2)
            cb_pct_diff = round((cb_diff / cb_a) * 100.0, 2) if cb_a != 0 else 0.0
            cb_abs_pct = round(abs(cb_pct_diff), 2)
            if cb_diff > 0:
                cb_stmt = (
                    f"Property B ({exp_b['facing']}) is estimated ₹{cb_abs:.2f} Lakhs ({cb_abs_pct:.2f}%) higher than "
                    f"Property A ({exp_a['facing']}) by the {tier_label} model "
                    "(numerical observation only — not an investment recommendation)."
                )
            elif cb_diff < 0:
                cb_stmt = (
                    f"Property A ({exp_a['facing']}) is estimated ₹{cb_abs:.2f} Lakhs ({cb_abs_pct:.2f}%) higher than "
                    f"Property B ({exp_b['facing']}) by the {tier_label} model "
                    "(numerical observation only — not an investment recommendation)."
                )
            else:
                cb_stmt = (
                    f"Both Property A ({exp_a['facing']}) and Property B ({exp_b['facing']}) have identical "
                    f"experimental {tier_label} estimates."
                )

            alignment_note = (
                "One or both localities required the City-Level Fallback; both properties were evaluated using "
                "the same City-Level CatBoost model so the comparison is apples-to-apples (does not account for individual neighbourhood pricing)."
                if aligned_to_city
                else exp_a["model_scope_note"]
            )
            direction_comparison = {
                "eligible_for_comparison": True,
                "model_tier": tier_used,
                "model_tier_label": tier_label,
                "aligned_to_city_fallback": aligned_to_city,
                "model_name": exp_a["model_name"],
                "prediction_a_lakhs": cb_a,
                "prediction_b_lakhs": cb_b,
                "facing_a": exp_a["facing"],
                "facing_b": exp_b["facing"],
                "difference_b_minus_a_lakhs": cb_diff,
                "absolute_difference_lakhs": cb_abs,
                "percentage_difference_b_vs_a": cb_pct_diff,
                "absolute_percentage_difference": cb_abs_pct,
                "comparison_statement": cb_stmt,
                "model_scope_note": alignment_note,
                "reliability_note": (
                    f"Both estimates come from the exact same {tier_label} model. "
                    "Never compare XGBoost and CatBoost estimates directly."
                ),
                "property_a_detail": exp_a,
                "property_b_detail": exp_b,
            }
        elif exp_a.get("requested") or exp_b.get("requested"):
            single_available = None
            if exp_a.get("eligible") and not exp_b.get("eligible"):
                single_available = {"property_label": "Property A", "detail": exp_a}
            elif exp_b.get("eligible") and not exp_a.get("eligible"):
                single_available = {"property_label": "Property B", "detail": exp_b}
            direction_comparison = {
                "eligible_for_comparison": False,
                "reason": (
                    "CatBoost direction-aware comparison requires both Property A and Property B to specify "
                    "a facing direction and meet experimental eligibility (Ready To Move apartment, Carpet/Super Area). "
                    "Production XGBoost is active as the primary comparison; XGBoost and CatBoost estimates are never compared against each other."
                ),
                "single_available_estimate": single_available,
            }
        else:
            direction_comparison = {
                "eligible_for_comparison": False,
                "status": "not_requested",
            }

        response = {
            "property_a": result_a,
            "property_b": result_b,
            "comparison": {
                "prediction_a": pred_a,
                "prediction_b": pred_b,
                "difference_b_minus_a_lakhs": diff_b_minus_a,
                "absolute_difference_lakhs": abs_diff,
                "higher_valuation_property": higher_property,
                "comparison_statement": comparison_statement,
                "interval_a": {
                    "lower_bound": result_a["lower_bound"],
                    "upper_bound": result_a["upper_bound"],
                    "interval_width": result_a["interval_width"]
                },
                "interval_b": {
                    "lower_bound": result_b["lower_bound"],
                    "upper_bound": result_b["upper_bound"],
                    "interval_width": result_b["interval_width"]
                },
                "explanation": (
                    "Both properties were evaluated independently by the same trained XGBoost "
                    "valuation model. The comparison shows the difference between the model's "
                    "estimated prices and does not represent a guaranteed market price."
                )
            },
            "direction_comparison": direction_comparison,
            "disclaimer": result_a["disclaimer"]
        }
        return jsonify(response), 200

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Unhandled comparison error: %s", str(e), exc_info=True)
        return jsonify({
            "error": "An internal server error occurred while processing the property comparison. Please verify inputs."
        }), 500

@app.route("/predict-directions", methods=["POST"])
def predict_directions():
    if direction_engine is None:
        return jsonify({
            "error": "Experimental 8-direction CatBoost engine is currently unavailable. Production valuation remains operational.",
            "detail": direction_engine_error,
        }), 503

    try:
        payload = request.get_json(force=True, silent=True)
        if payload is None:
            payload = request.form.to_dict()

        cleaned_data, error = direction_engine.validate_input(payload)
        if error:
            logger.warning("Experimental direction validation failure: %s", error)
            return jsonify({"error": error}), 400

        response = direction_engine.predict_all_directions(cleaned_data)
        return jsonify(response), 200

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Unhandled experimental direction prediction error: %s", str(e), exc_info=True)
        return jsonify({
            "error": "An internal server error occurred while processing the experimental 8-direction comparison."
        }), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 9696))
    logger.info("Starting Bengaluru Property Valuation Server on port %d...", port)
    if has_waitress:
        serve(app, host='0.0.0.0', port=port)
    else:
        app.run(host='0.0.0.0', port=port, debug=False)
