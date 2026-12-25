# Performance & Load Test Report (Phase 7)

## 1. Local Environment & Methodology
- **Target:** Waitress WSGI server (`predict.py`, default `threads=4`) on `http://127.0.0.1:9698` (with `RATE_LIMIT_ENABLED=false` to measure raw server capacity) and `http://127.0.0.1:9697` (with `RATE_LIMIT_ENABLED=true`).
- **Host:** Local macOS (Apple Silicon / Intel MacBook, Python `3.13.3`).

## 2. Unthrottled Waitress Throughput (`RATE_LIMIT_ENABLED=false`)

| Endpoint | Concurrency | Requests | Errors | RPS | Avg (ms) | Median (ms) | P95 (ms) | P99 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `POST /predict` | 1 | 10 | 0 | 33.42 | 29.79 | 20.94 | 108.00 | 108.00 |
| `POST /predict` | 5 | 25 | 0 | 52.09 | 92.51 | 85.65 | 123.36 | 125.49 |
| `POST /predict` | 10 | 40 | 0 | 53.70 | 171.33 | 176.78 | 214.65 | 214.71 |
| `POST /predict` | 25 | 75 | 0 | 53.68 | 396.99 | 448.61 | 483.32 | 496.78 |
| `POST /predict` | 50 | 100 | 0 | 52.49 | 723.52 | 912.65 | 966.52 | 984.75 |
| `POST /compare` | 10 | 30 | 0 | 26.19 | 342.88 | 344.79 | 446.85 | 455.96 |
| `POST /predict-directions` | 10 | 30 | 0 | 326.58 | 23.23 | 22.97 | 30.22 | 33.06 |

- **Memory Utilization:** RSS remained stable (`240.00 MB → 245.54 MB`, `+5.54 MB`).
- **CPU Utilization:** Peak `611.8%` across multi-core XGBoost/OpenMP threads.
- **Throttled Behavior (`RATE_LIMIT_ENABLED=true` on `:9697`):** Waitress strips untrusted `X-Forwarded-For` headers by default and enforces `HTTP 429` cleanly after `120` requests per `60s` from a single IP.

## 3. Capacity Assessment
- Saturated single-process Waitress throughput on this MacBook is **~52–54 RPS** for `/predict` (XGBoost + TreeSHAP), **~26 RPS** for `/compare`, and **~326 RPS** for `/predict-directions`. Latency scales linearly with concurrency beyond Waitress's 4 worker threads.
