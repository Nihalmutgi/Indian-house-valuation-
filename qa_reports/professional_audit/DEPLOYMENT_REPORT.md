# Deployment & Reproducibility Report (Phase 10)

## 1. Environment & Dependency Verification
- **Python Version:** Verified locally on Python `3.13.3` inside `./venv` configured with `--system-site-packages` + `pytest==9.2.0`, `waitress==3.0.2`, `flask-cors==6.0.5`.
- **`requirements.txt`:** All 12 production dependencies pinned (`pandas==3.0.1`, `numpy==2.3.5`, `scikit-learn==1.9.0`, `xgboost==3.4.1`, `catboost==1.2.10`, `shap==0.52.0`, `flask==3.1.3`, `waitress==3.0.2`, `flask-cors==6.0.5`, `matplotlib==3.10.8`, `seaborn==0.13.2`, `requests==2.33.0`).
- **Configurable `PORT` & Startup:** Verified Waitress binds cleanly to configurable `PORT` (`9697`, `9698`) and serves `/health` (`HTTP 200`). Startup with missing `direction_engine` degrades gracefully (`/predict` remains `200`, `/predict-directions` returns `503`).

## 2. Dockerfile & Container Audit
- **`Dockerfile` Inspection:** Copies `requirements.txt`, `predict.py`, `model.bin`, `src/`, `templates/`, and both CatBoost model directories; exposes `9696`; runs `waitress-serve --host=0.0.0.0 --port=${PORT:-9696} predict:app`.
- **Observations:**
  - `Dockerfile` uses `FROM python:3.11-slim` while local verification used Python `3.13.3`.
  - Docker CLI/daemon is **not installed** on this host, so `docker build` and `docker run` were **not** executed.
  - `model.bin` and `model_legacy_backup.bin` emit `InconsistentVersionWarning` (`scikit-learn 1.6.1` vs `1.9.0`) on load.
