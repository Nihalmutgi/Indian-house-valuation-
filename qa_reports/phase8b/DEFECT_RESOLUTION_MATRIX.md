# Phase 8B Defect Resolution Matrix (Final)

| Defect ID | Severity | Description | Status | Resolution & Evidence |
| :--- | :---: | :--- | :---: | :--- |
| **DEF-001** | **P0** | `Dockerfile` & `Pipfile` out of sync | **RESOLVED** | `Dockerfile` installs pinned `requirements.txt` and copies `src/`, `templates/`, `predict.py`, `model.bin`, and CatBoost `.pkl`/`.json` artifacts. `Pipfile.lock` not regenerated (`pipenv` not installed; superseded by `requirements.txt` in `Dockerfile`). |
| **DEF-002** | **P1** | `waitress` WSGI missing | **RESOLVED** | `waitress==3.0.2` verified via `predict.py` on `:9696` and `waitress-serve` on `:9697`. |
| **DEF-003** | **P1** | Reflected input in `innerHTML` (XSS) | **RESOLVED** | `escapeHtml()` applied to all dynamic `innerHTML` in `templates/index.html`. |
| **DEF-004** | **P1** | Missing `MAX_CONTENT_LENGTH` & rate limit | **RESOLVED** | 64 KB limit (`413` `HTTPException` pass-through) + configurable rate limiter (`429`) verified in `pytest`. |
| **DEF-005** | **P1** | Blocked browser E2E & CVE/SAST scans | **RESOLVED (Chromium)** | Playwright Chromium E2E passed (`0` console/page errors, `0` overflow). `pip-audit` = `0` CVEs (`flask==3.1.3`, `requests==2.33.0`). Safari/Firefox `Not Tested`. |
| **DEF-006** | **P2** | Missing security headers & `/health` | **RESOLVED** | Added CSP, `X-Frame-Options`, `X-Content-Type-Options`, `Referrer-Policy`, and `GET /health`. |
| **DEF-007** | **P2** | Unpinned `requirements.txt` & 101 MB CSV | **RESOLVED** | All `12` packages pinned in `requirements.txt`; `data/candidate/` in `.gitignore` (`git ls-files` empty). |
| **DEF-008** | **P2** | Line coverage below `85%` (`52.22%`) | **RESOLVED** | Expanded `pytest-cov` suite (`15/15` passed) → **90%** total coverage (`601/666` statements). |
| **DEF-009** | **P1** | `data/bengaluru_house_prices.csv` SHA-256 mismatch (line 7587) | **RESOLVED** | Backed up modified CSV to `/tmp/bengaluru_house_prices_modified_backup.csv`, verified `git show HEAD` SHA-256 (`23ddf71b...`), restored file, and re-passed `predict_test.py` `TEST 5`. |
