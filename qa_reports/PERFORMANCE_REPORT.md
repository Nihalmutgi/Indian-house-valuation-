# Performance & Load Test Report (Phase 7.7)

## 1. Test Environment & Hardware
- **OS**: macOS 15.7.9 (`x86_64`) | **CPU**: 12 cores | **RAM**: 16.0 GB | **Python**: 3.13.3
- **Server**: Local Flask/Werkzeug (`http://127.0.0.1:9696`)
- **Cold Import & Model Load Time**: **3.617 seconds**
- **Memory Footprint**: `246.95 MB` RSS before load → `371.89 MB` RSS after `644` concurrent requests (`+124.94 MB` delta).
- **Error Rate**: **0 HTTP 500 errors** across all `644` benchmark requests.

## 2. Measured Endpoint Latency & Throughput
| Endpoint | Concurrency | Requests | Avg (ms) | Median (ms) | p95 (ms) | p99 (ms) | RPS | Target (p95) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `POST /predict` | 1 | 4 | 37.73 | 36.44 | 43.94 | 43.94 | 26.40 | < 2000 ms | PASS |
| `POST /predict` | 5 | 20 | 107.89 | 109.30 | 125.18 | 125.98 | 45.00 | < 2000 ms | PASS |
| `POST /predict` | 10 | 40 | 199.53 | 203.64 | 261.96 | 272.37 | 48.30 | < 2000 ms | PASS |
| `POST /predict` | 25 | 100 | 485.29 | 503.44 | 572.38 | 626.68 | 47.27 | < 2000 ms | PASS |
| `POST /predict` | 50 | 200 | 998.46 | 1059.35 | 1288.67 | 1315.23 | 44.48 | < 2000 ms | PASS |
| `POST /compare` | 1 | 4 | 98.45 | 97.50 | 105.52 | 105.52 | 10.15 | < 3000 ms | PASS |
| `POST /compare` | 10 | 40 | 468.12 | 460.57 | 579.05 | 732.42 | 20.29 | < 3000 ms | PASS |
| `POST /compare` | 25 | 100 | 1246.62 | 1297.50 | 1674.99 | 1792.18 | 18.97 | < 3000 ms | PASS |
| `POST /predict-directions` | 1 | 4 | 4.19 | 4.14 | 4.44 | 4.44 | 233.31 | < 3000 ms | PASS |
| `POST /predict-directions` | 10 | 40 | 23.94 | 24.80 | 28.37 | 28.81 | 364.49 | < 3000 ms | PASS |
| `POST /predict-directions` | 25 | 100 | 62.94 | 69.55 | 76.35 | 78.18 | 334.72 | < 3000 ms | PASS |
