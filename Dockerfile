FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY predict.py model.bin ./
COPY src/ src/
COPY templates/ templates/
COPY experiments/direction_model_catboost/catboost_direction_model.pkl experiments/direction_model_catboost/
COPY experiments/direction_model_catboost/evaluation_report.json experiments/direction_model_catboost/
COPY experiments/direction_fallback/catboost_city_direction_model.pkl experiments/direction_fallback/
COPY experiments/direction_fallback/evaluation_report.json experiments/direction_fallback/

EXPOSE 9696

CMD ["sh", "-c", "waitress-serve --host=0.0.0.0 --port=${PORT:-9696} predict:app"]
