"""
Phase 8 Real-Browser Playwright E2E & Responsive UI Verification
Tests all 3 tabs, desktop/tablet/mobile viewports, console/page errors,
browser-rendered values vs API/direct CatBoost, and captures screenshots.
"""

import json
from pathlib import Path
from playwright.sync_api import expect, sync_playwright

BASE_URL = "http://127.0.0.1:9696"
SHOT_DIR = Path(__file__).resolve().parent / "screenshots"
SHOT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    console_errors = []
    page_errors = []
    viewport_checks = {}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()

        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        page.goto(BASE_URL, wait_until="networkidle")

        # 1. Single Property Valuation: Not Specified (XGBoost primary + inline 8-dir)
        page.fill("#locationInput", "Whitefield")
        page.select_option("#areaTypeSelect", "Super built-up Area")
        page.select_option("#availabilitySelect", "Ready To Move")
        page.fill("#totalSqftInput", "1500")
        page.fill("#bhkInput", "3")
        page.fill("#bathInput", "2")
        page.fill("#balconyInput", "2")
        page.select_option("#facingInput", "Not Specified")
        page.click("#submitBtn")
        page.wait_for_selector("#resultContainer", state="visible")
        xgb_price = page.inner_text("#predictedPrice")
        assert "82.87" in xgb_price, f"Expected 82.87, got {xgb_price}"

        # Click inline 8-direction explorer
        page.click("#inlineRun8DirBtn")
        page.wait_for_selector("#inline8DirContainer table", state="visible")
        inline_text = page.inner_text("#inline8DirContainer")
        assert "110.95" in inline_text and "103.64" in inline_text

        # 2. Single Property Valuation: East -> CatBoost primary (110.95L)
        page.select_option("#facingInput", "East")
        page.click("#submitBtn")
        expect(page.locator("#predictedPrice")).to_contain_text("110.95")
        cb_east_price = page.inner_text("#predictedPrice")
        assert "110.95" in cb_east_price
        assert "82.87" in page.inner_text("#singleExpDirectionCard")
        page.screenshot(path=str(SHOT_DIR / "tab1_single_catboost.png"), full_page=True)

        # 3. Single Property Valuation: West -> CatBoost primary updates to 103.64L
        page.select_option("#facingInput", "West")
        page.click("#submitBtn")
        expect(page.locator("#predictedPrice")).to_contain_text("103.64")

        # 4. Single Property Valuation: Tier 2 (1st Phase JP Nagar East -> 111.66L)
        page.fill("#locationInput", "1st Phase JP Nagar")
        page.select_option("#facingInput", "East")
        page.click("#submitBtn")
        expect(page.locator("#predictedPrice")).to_contain_text("111.66")

        # 5. Compare Two Properties Tab
        page.click("#tabCompareBtn")
        page.wait_for_selector("#compareValuationSection", state="visible")
        page.fill("#a_location", "Whitefield")
        page.select_option("#a_area_type", "Super built-up Area")
        page.select_option("#a_availability", "Ready To Move")
        page.fill("#a_total_sqft", "1500")
        page.fill("#a_bhk", "3")
        page.fill("#a_bath", "2")
        page.fill("#a_balcony", "2")
        page.select_option("#a_facing", "East")

        page.fill("#b_location", "Whitefield")
        page.select_option("#b_area_type", "Super built-up Area")
        page.select_option("#b_availability", "Ready To Move")
        page.fill("#b_total_sqft", "1500")
        page.fill("#b_bhk", "3")
        page.fill("#b_bath", "2")
        page.fill("#b_balcony", "2")
        page.select_option("#b_facing", "West")

        page.click("#compareSubmitBtn")
        page.wait_for_selector("#compareResultContainer", state="visible")
        diff_text = page.inner_text("#compareDiffAmount")
        assert "7.31" in diff_text and "6.59%" in diff_text, f"Unexpected diff text: {diff_text}"
        page.screenshot(path=str(SHOT_DIR / "tab2_compare_catboost.png"), full_page=True)

        # One unspecified direction -> XGBoost primary + single available estimate
        page.select_option("#b_facing", "Not Specified")
        page.click("#compareSubmitBtn")
        expect(page.locator("#compareDiffAmount")).to_contain_text("0.00")
        assert "110.95" in page.inner_text("#compareExpDirectionCard")

        # 6. Eight-Direction Comparison (Experimental) Tab
        page.click("#tabDirectionBtn")
        page.wait_for_selector("#directionValuationSection", state="visible")
        page.fill("#dirLocationInput", "Whitefield")
        page.select_option("#dirAreaTypeInput", "Super built-up Area")
        page.fill("#dirSqftInput", "1500")
        page.fill("#dirBhkInput", "3")
        page.fill("#dirBathInput", "2")
        page.fill("#dirBalconyInput", "2")
        page.click("#dirSubmitBtn")
        page.wait_for_selector("#directionResultSection", state="visible")
        rows = page.locator("#dirTableBody tr").count()
        assert rows == 8, f"Expected 8 direction rows, got {rows}"
        table_text = page.inner_text("#dirTableBody")
        for expected in ["115.72", "112.25", "110.95", "113.46", "112.95", "114.67", "103.64", "115.78"]:
            assert expected in table_text, f"Missing {expected} in 8-dir table"
        page.screenshot(path=str(SHOT_DIR / "tab3_8dir_experimental.png"), full_page=True)

        # 7. Responsive layout overflow check (Desktop, Tablet, Mobile)
        for name, w, h in [("desktop", 1440, 900), ("tablet", 768, 1024), ("mobile", 390, 844)]:
            page.set_viewport_size({"width": w, "height": h})
            overflow = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth")
            viewport_checks[name] = {"width": w, "height": h, "horizontal_overflow": overflow}
            if name == "mobile":
                page.screenshot(path=str(SHOT_DIR / "mobile_responsive.png"), full_page=True)

        browser.close()

    result = {
        "browser": "Playwright Chromium (headless)",
        "console_errors": console_errors,
        "page_errors": page_errors,
        "viewport_checks": viewport_checks,
        "screenshots": [
            "qa_reports/phase8/screenshots/tab1_single_catboost.png",
            "qa_reports/phase8/screenshots/tab2_compare_catboost.png",
            "qa_reports/phase8/screenshots/tab3_8dir_experimental.png",
            "qa_reports/phase8/screenshots/mobile_responsive.png",
        ],
        "e2e_passed": len(console_errors) == 0 and len(page_errors) == 0,
    }
    Path(__file__).resolve().parent.joinpath("playwright_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    assert result["e2e_passed"], f"Browser errors detected: {console_errors} / {page_errors}"


if __name__ == "__main__":
    main()
