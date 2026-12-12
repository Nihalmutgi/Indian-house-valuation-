"""
Phase 7.7 Local Performance & Load Benchmark Script
Measures cold startup/model load time, per-endpoint latency percentiles (avg, median, p95, p99),
throughput (RPS), error rates, and server CPU/RSS memory under 1, 5, 10, 25, 50 concurrent workers.
"""

import json
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import psutil
import requests

BASE_URL = "http://127.0.0.1:9696"
BASE_DIR = Path(__file__).resolve().parents[1]

PAYLOAD_SINGLE = {
    "location": "Whitefield",
    "area_type": "Super built-up Area",
    "availability": "Ready To Move",
    "total_sqft": 1500,
    "bhk": 3,
    "bath": 2,
    "balcony": 2,
    "facing": "East",
}
PAYLOAD_COMPARE = {
    "property_a": {**PAYLOAD_SINGLE, "facing": "East"},
    "property_b": {**PAYLOAD_SINGLE, "location": "1st Phase JP Nagar", "facing": "West"},
}
PAYLOAD_8DIR = {
    "location": "Whitefield",
    "area_type": "Super built-up Area",
    "availability": "Ready To Move",
    "total_sqft": 1500,
    "bhk": 3,
    "bath": 2,
    "balcony": 2,
}


def find_server_proc():
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        cmd = " ".join(proc.info.get("cmdline") or [])
        if "predict.py" in cmd:
            return proc
    return None


def measure_cold_load():
    t0 = time.perf_counter()
    res = subprocess.run(
        ["python3", "-c", "import predict; print('loaded')"],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
        timeout=60,
    )
    dt = time.perf_counter() - t0
    return {"cold_import_load_sec": round(dt, 3), "exit_code": res.returncode}


def percentile(sorted_vals, pct):
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def bench_endpoint(endpoint, payload, concurrency, requests_per_worker=4):
    total_reqs = concurrency * requests_per_worker
    latencies_ms = []
    errors_500 = 0
    other_errors = 0

    def worker():
        s = requests.Session()
        local_lats = []
        e500 = 0
        eoth = 0
        for _ in range(requests_per_worker):
            t0 = time.perf_counter()
            try:
                r = s.post(f"{BASE_URL}{endpoint}", json=payload, timeout=15)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                local_lats.append(dt_ms)
                if r.status_code >= 500:
                    e500 += 1
                elif r.status_code != 200:
                    eoth += 1
            except Exception:
                eoth += 1
        return local_lats, e500, eoth

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(worker) for _ in range(concurrency)]
        for f in as_completed(futs):
            lats, e500, eoth = f.result()
            latencies_ms.extend(lats)
            errors_500 += e500
            other_errors += eoth
    elapsed = time.perf_counter() - t_start

    latencies_ms.sort()
    return {
        "endpoint": endpoint,
        "concurrency": concurrency,
        "total_requests": total_reqs,
        "elapsed_sec": round(elapsed, 3),
        "rps": round(total_reqs / elapsed, 2) if elapsed > 0 else 0.0,
        "avg_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
        "median_ms": round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0,
        "p95_ms": round(percentile(latencies_ms, 95), 2),
        "p99_ms": round(percentile(latencies_ms, 99), 2),
        "http_500_count": errors_500,
        "other_error_count": other_errors,
    }


def main():
    cold = measure_cold_load()
    proc = find_server_proc()
    mem_before_mb = round(proc.memory_info().rss / (1024 * 1024), 2) if proc else None
    if proc:
        proc.cpu_percent(interval=None)

    benchmarks = []
    for c in [1, 5, 10, 25, 50]:
        benchmarks.append(bench_endpoint("/predict", PAYLOAD_SINGLE, c, requests_per_worker=4))
    for c in [1, 10, 25]:
        benchmarks.append(bench_endpoint("/compare", PAYLOAD_COMPARE, c, requests_per_worker=4))
        benchmarks.append(bench_endpoint("/predict-directions", PAYLOAD_8DIR, c, requests_per_worker=4))

    cpu_after = proc.cpu_percent(interval=0.2) if proc else None
    mem_after_mb = round(proc.memory_info().rss / (1024 * 1024), 2) if proc else None

    out = {
        "cold_startup": cold,
        "server_memory_before_mb": mem_before_mb,
        "server_memory_after_mb": mem_after_mb,
        "server_memory_delta_mb": round(mem_after_mb - mem_before_mb, 2) if (mem_before_mb and mem_after_mb) else None,
        "server_cpu_pct_sample": cpu_after,
        "benchmarks": benchmarks,
    }
    Path(BASE_DIR / "qa_reports" / "performance_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
