"""
Phase 7.2, 7.3, 7.4 Automated QA Test Suite with Exact Line Coverage
Does NOT modify any production code or model artifacts.
"""

import ast
import csv
import json
import sys
import trace
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from predict import app
from src.direction_experimental import (
    CANONICAL_DIRECTIONS,
    SAFE_LOCALITY_ALIASES,
    ExperimentalDirectionEngine,
)

RESULTS = []


def record_case(tc_id, category, title, status, detail=""):
    RESULTS.append({
        "id": tc_id,
        "category": category,
        "title": title,
        "status": status,
        "detail": detail,
    })


class TestUnitAndValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ExperimentalDirectionEngine()
        cls.base = {
            "location": "Whitefield",
            "area_type": "Super built-up Area",
            "availability": "Ready To Move",
            "total_sqft": 1500,
            "bhk": 3,
            "bath": 2,
            "balcony": 2,
        }

    def test_01_all_seven_locality_aliases(self):
        for alias, expected in SAFE_LOCALITY_ALIASES.items():
            tier, resolved, mtype = ExperimentalDirectionEngine.resolve_locality_tier(alias)
            self.assertEqual(tier, "neighbourhood_aware")
            self.assertEqual(resolved, expected)
            self.assertEqual(mtype, "alias")
        record_case("TC-U01", "Unit", "All 7 verified locality aliases resolve to Tier 1", "PASS")

    def test_02_tier1_and_tier2_routing(self):
        t1, r1, m1 = ExperimentalDirectionEngine.resolve_locality_tier("  Whitefield  ")
        self.assertEqual((t1, r1, m1), ("neighbourhood_aware", "Whitefield", "exact"))
        t2, r2, m2 = ExperimentalDirectionEngine.resolve_locality_tier("1st Phase JP Nagar")
        self.assertEqual((t2, r2, m2), ("city_level_fallback", "1st Phase JP Nagar", "city_fallback"))
        record_case("TC-U02", "Unit", "Tier 1 exact & Tier 2 fallback routing", "PASS")

    def test_03_all_eight_directions_and_not_specified(self):
        for d in CANONICAL_DIRECTIONS:
            res = self.engine.evaluate_optional_facing({**self.base, "facing": d.lower()})
            self.assertTrue(res["eligible"])
            self.assertEqual(res["facing"], d)
            self.assertEqual(len(res["shap_explanation"]["feature_contributions"]), 8)
            self.assertGreater(res["upper_bound_lakhs"], res["lower_bound_lakhs"])
        ns = self.engine.evaluate_optional_facing({**self.base, "facing": "Not Specified"})
        self.assertFalse(ns["requested"])
        self.assertEqual(ns["status"], "not_specified")
        record_case("TC-U03", "Unit", "All 8 directions normalized & Not Specified handled", "PASS")

    def test_04_unsupported_area_and_availability(self):
        for bad_area in ["Plot Area", "Built-up Area", "Unknown Area"]:
            cleaned, err = self.engine.validate_input({**self.base, "area_type": bad_area})
            self.assertIsNone(cleaned)
            self.assertIsNotNone(err)
        cleaned, err = self.engine.validate_input({**self.base, "availability": "Under Construction"})
        self.assertIsNone(cleaned)
        self.assertIn("Ready To Move", err)
        record_case("TC-U04", "Unit", "Unsupported area types & Under Construction rejected", "PASS")

    def test_05_numeric_bounds_and_malformed_inputs(self):
        bad_cases = [
            "not_a_dict",
            {**self.base, "location": ""},
            {**self.base, "total_sqft": 100},
            {**self.base, "total_sqft": 20000},
            {**self.base, "total_sqft": "abc"},
            {**self.base, "bhk": 0},
            {**self.base, "bhk": 15},
            {**self.base, "bhk": 2.5},
            {**self.base, "bhk": "x"},
            {**self.base, "total_sqft": 200, "bhk": 3},  # <150 sqft/bhk
            {**self.base, "bath": 0},
            {**self.base, "bath": 12},
            {**self.base, "bath": 7, "bhk": 3},  # > bhk + 3
            {**self.base, "bath": "x"},
            {**self.base, "balcony": -1},
            {**self.base, "balcony": 12},
            {**self.base, "balcony": "x"},
        ]
        for bc in bad_cases:
            cleaned, err = self.engine.validate_input(bc)
            self.assertIsNone(cleaned)
            self.assertIsNotNone(err)
        record_case("TC-U05", "Unit", "Numeric bounds & malformed inputs rejected cleanly", "PASS")

    def test_06_invalid_facing_and_ineligible_optional(self):
        bad_f = self.engine.evaluate_optional_facing({**self.base, "facing": "North-North-East"})
        self.assertTrue(bad_f["requested"])
        self.assertFalse(bad_f["eligible"])
        self.assertEqual(bad_f["status"], "unsupported_direction")
        inelig = self.engine.evaluate_optional_facing({**self.base, "facing": "East", "area_type": "Plot Area"})
        self.assertFalse(inelig["eligible"])
        self.assertEqual(inelig["status"], "ineligible")
        record_case("TC-U06", "Unit", "Invalid facing & ineligible optional facing handled", "PASS")

    def test_07_8dir_inference_and_tier2_fallback(self):
        c1, e1 = self.engine.validate_input(self.base)
        self.assertIsNone(e1)
        r1 = self.engine.predict_all_directions(c1)
        self.assertEqual(len(r1["directions"]), 8)
        self.assertEqual(r1["model_tier"], "neighbourhood_aware")

        c2, e2 = self.engine.validate_input({**self.base, "location": "1st Phase JP Nagar"})
        self.assertIsNone(e2)
        r2 = self.engine.predict_all_directions(c2)
        self.assertEqual(r2["model_tier"], "city_level_fallback")
        self.assertIn("do not account for the selected neighbourhood", r2["model_scope_note"])
        record_case("TC-U07", "Unit", "8-direction Tier 1 & Tier 2 inference outputs verified", "PASS")


class TestAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        cls.valid = {
            "location": "Whitefield",
            "area_type": "Super built-up Area",
            "availability": "Ready To Move",
            "total_sqft": 1500,
            "bhk": 3,
            "bath": 2,
            "balcony": 2,
        }

    def test_08_get_endpoints(self):
        r1 = self.client.get("/")
        self.assertEqual(r1.status_code, 200)
        r2 = self.client.get("/locations")
        self.assertEqual(r2.status_code, 200)
        data = r2.get_json()
        self.assertEqual(data["count"], 197)
        record_case("TC-A01", "API", "GET / and GET /locations return 200 & 197 locations", "PASS")

    def test_09_unsupported_http_methods(self):
        for ep in ["/predict", "/compare", "/predict-directions"]:
            self.assertEqual(self.client.get(ep).status_code, 405)
            self.assertEqual(self.client.put(ep, json={}).status_code, 405)
            self.assertEqual(self.client.delete(ep).status_code, 405)
        record_case("TC-A02", "API", "Unsupported HTTP methods return 405", "PASS")

    def test_10_malformed_empty_and_oversized_requests(self):
        for ep in ["/predict", "/compare", "/predict-directions"]:
            r_empty = self.client.post(ep, json={})
            self.assertEqual(r_empty.status_code, 400)
            r_mal = self.client.post(ep, data="{bad json", content_type="application/json")
            self.assertEqual(r_mal.status_code, 400)
            r_arr = self.client.post(ep, json=[1, 2, 3])
            self.assertEqual(r_arr.status_code, 400)
            # Oversized payload (~1.5 MB)
            big = {**self.valid, "extra_blob": "A" * 1500000}
            r_big = self.client.post(ep, json=big)
            self.assertIn(r_big.status_code, (200, 400, 413))
            self.assertNotEqual(r_big.status_code, 500)
        record_case("TC-A03", "API", "Empty, malformed JSON, non-dict & oversized payloads never 500", "PASS")

    def test_11_predict_edge_cases(self):
        edge_inputs = [
            {**self.valid, "total_sqft": -500},
            {**self.valid, "total_sqft": 0},
            {**self.valid, "total_sqft": 1e12},
            {**self.valid, "bhk": 0},
            {**self.valid, "bath": -1},
            {**self.valid, "balcony": 99},
            {**self.valid, "location": ""},
            {**self.valid, "area_type": "Invalid"},
            {**self.valid, "availability": "Invalid"},
        ]
        for bad in edge_inputs:
            res = self.client.post("/predict", json=bad)
            self.assertEqual(res.status_code, 400)
            self.assertIn("error", res.get_json())

        # Unexpected extra fields should be ignored cleanly
        res_ok = self.client.post("/predict", json={**self.valid, "unexpected_field": "xyz"})
        self.assertEqual(res_ok.status_code, 200)
        self.assertAlmostEqual(res_ok.get_json()["prediction"], 82.87, places=2)
        record_case("TC-A04", "API", "/predict edge cases & extra fields handled cleanly", "PASS")

    def test_12_compare_all_81_direction_combinations(self):
        options = ["Not Specified"] + CANONICAL_DIRECTIONS
        count = 0
        for fa in options:
            for fb in options:
                payload = {
                    "property_a": {**self.valid, "facing": fa},
                    "property_b": {**self.valid, "facing": fb},
                }
                res = self.client.post("/compare", json=payload)
                self.assertEqual(res.status_code, 200)
                data = res.get_json()
                dc = data["direction_comparison"]
                if fa != "Not Specified" and fb != "Not Specified":
                    self.assertTrue(dc["eligible_for_comparison"])
                    self.assertIn("percentage_difference_b_vs_a", dc)
                elif fa == "Not Specified" and fb == "Not Specified":
                    self.assertFalse(dc["eligible_for_comparison"])
                    self.assertEqual(dc["status"], "not_requested")
                else:
                    self.assertFalse(dc["eligible_for_comparison"])
                    self.assertIsNotNone(dc["single_available_estimate"])
                count += 1
        self.assertEqual(count, 81)
        record_case("TC-F01", "Functional", "All 81 Compare direction combinations verified", "PASS")


def compute_executable_lines(filepath: Path):
    """Count non-blank, non-comment source lines using tokenize/AST approximation."""
    lines = filepath.read_text(encoding="utf-8").splitlines()
    exec_lines = set()
    in_doc = False
    for idx, line in enumerate(lines, 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith('"""') or s.startswith("'''"):
            if s.count('"""') == 1 or s.count("'''") == 1:
                in_doc = not in_doc
            continue
        if in_doc:
            continue
        exec_lines.add(idx)
    return exec_lines


def main():
    tracer = trace.Trace(count=1, trace=0)
    suite = unittest.TestSuite()
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestUnitAndValidation))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestAPIEndpoints))

    runner = unittest.TextTestRunner(verbosity=2)
    test_result = tracer.runfunc(runner.run, suite)

    results = tracer.results()
    targets = [
        BASE_DIR / "src" / "direction_experimental.py",
        BASE_DIR / "src" / "uncertainty.py",
        BASE_DIR / "src" / "explainability.py",
        BASE_DIR / "src" / "transformers.py",
        BASE_DIR / "predict.py",
    ]
    cov_summary = {}
    total_exec = 0
    total_hit = 0
    for t in targets:
        t_str = str(t.resolve())
        hit_lines = {lineno for (fname, lineno), cnt in results.counts.items() if Path(fname).resolve() == Path(t_str) and cnt > 0}
        exec_lines = compute_executable_lines(t)
        hit_in_exec = hit_lines & exec_lines
        pct = round(100.0 * len(hit_in_exec) / len(exec_lines), 2) if exec_lines else 100.0
        cov_summary[str(t.relative_to(BASE_DIR))] = {
            "executable_lines": len(exec_lines),
            "executed_lines": len(hit_in_exec),
            "coverage_pct": pct,
        }
        total_exec += len(exec_lines)
        total_hit += len(hit_in_exec)

    overall_pct = round(100.0 * total_hit / total_exec, 2) if total_exec else 0.0
    out = {
        "tests_run": test_result.testsRun,
        "failures": len(test_result.failures),
        "errors": len(test_result.errors),
        "overall_coverage_pct": overall_pct,
        "file_coverage": cov_summary,
        "cases": RESULTS,
    }
    Path(BASE_DIR / "qa_reports" / "unit_api_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== COVERAGE SUMMARY ===")
    for k, v in cov_summary.items():
        print(f"  {k:35s}: {v['executed_lines']}/{v['executable_lines']} ({v['coverage_pct']}%)")
    print(f"  OVERALL: {total_hit}/{total_exec} ({overall_pct}%)")
    assert test_result.wasSuccessful(), "QA Unit/API suite had failures!"


if __name__ == "__main__":
    main()
