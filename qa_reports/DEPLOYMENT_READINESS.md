# Deployment Readiness Audit (Phase 7.10)

## 1. Repository & Artifact Audit
- **Total Workspace Size**: `167 MB` (`data/`: `141 MB`, of which `data/candidate/house_prices.csv` is `101 MB`; `experiments/`: `6.8 MB`).
- **GitHub 100 MB Limit Risk (DEF-007)**: `data/candidate/house_prices.csv` (`101 MB`) is untracked and NOT listed in `.gitignore`. Must be excluded before any `git add`/`push`.
- **Required Runtime Artifacts**: `model.bin` (300 KB), `experiments/direction_model_catboost/catboost_direction_model.pkl` (1.59 MB) + `evaluation_report.json`, `experiments/direction_fallback/catboost_city_direction_model.pkl` + `evaluation_report.json`, `src/*.py`, `templates/index.html`.

## 2. Deployment Blockers
- **Dockerfile (DEF-001 — P0)**: Currently only copies `predict.py`, `model.bin`, and `templates/`. Missing `src/` and `experiments/` model/JSON files.
- **Pipfile / Pipfile.lock (DEF-001 — P0)**: Missing `catboost==1.2.10` and `shap`.
- **requirements.txt (DEF-007 — P2)**: Only `catboost==1.2.10` is pinned; remaining 10 packages are unpinned.
- **WSGI Server (DEF-002 — P1)**: `waitress` is not installed in the current environment (`Dockerfile` entrypoint `waitress-serve` works only when installed via Pipenv/pip).
- **Health Check (DEF-006 — P2)**: No dedicated `/health` endpoint (currently `GET /` serves full HTML).
- **PORT Handling**: `predict.py` properly reads `os.environ.get("PORT", 9696)` (PASS).
