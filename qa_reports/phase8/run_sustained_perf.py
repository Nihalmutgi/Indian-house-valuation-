"""
Phase 8 Sustained-Load & Memory Stabilization Test on Waitress WSGI
Runs warm-up + 4 sustained batches of 250 requests (1,000 total) at concurrency=10,
recording RSS memory after each batch to verify memory stabilization.
"""

import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import psutil
import requests

BASE_URL = "http://127.0.0.1:9696"
PAYLOAD = {
    "location": "Whitefield",
    "area_type": "Super built-up Area",
    "availability": "Ready To Move",
    "total_sqft": 1500,
    "bhk": 3,
    "bath": 2,
    "balcony": 2,
    "facing": "East",
}


def find_waitress_proc():
    for proc in psutil.process_iter(["pid", "cmdline"]):
        cmd = " ".join(proc.info.get("cmdline") or [])
        if "predict.py" in cmd:
            return proc
    return None


def percentile(vals, pct):
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_batch(n_requests, concurrency=10):
    per_w = n_requests // concurrency
    lats = []
    err_500 = 0
    err_other = 0

    def worker():
        s = requests.Session()
        local = []
        e5, eo = 0, 0
        for _ in range(per_w):
            t0 = time.perf_counter()
            r = s.post(f"{BASE_URL}/predict", json=PAYLOAD, timeout=15)
            local.append((time.perf_counter() - t0) * 1000.0)
            if r.status_code >= 500:
                e5 += 1
            elif r.status_code != 200:
                eo += 1
        return local, e5, eo

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        for f in as_completed([ex.submit(worker) for _ in range(concurrency)]):
            l, e5, eo = f.result()
            lats.extend(l)
            err_500 += e5
            err_other += eo
    dt = time.perf_counter() - t0
    return {
        "requests": len(lats),
        "elapsed_sec": round(dt, 3),
        "rps": round(len(lats) / dt, 2),
        "p50_ms": round(statistics.median(lats), 2),
        "p95_ms": round(percentile(lats, 95), 2),
        "p99_ms": round(percentile(lats, 99), 2),
        "http_500_count": err_500,
        "other_errors": err_other,
    }


def main():
    proc = find_waitress_proc()
    rss_initial = round(proc.memory_info().rss / (1024 * 1024), 2) if proc else None

    warmup = run_batch(100, concurrency=10)
    rss_after_warmup = round(proc.memory_info().rss / (1024 * 1024), 2) if proc else None

    batches = []
    for i in range(1, 5):
        b = run_batch(250, concurrency=10)
        b["batch"] = i
        b["rss_mb_after"] = round(proc.memory_info().rss / (1024 * 1024), 2) if proc else None
        batches.append(b)

    out = {
        "wsgi_server": "waitress 3.0.2",
        "rss_initial_mb": rss_initial,
        "rss_after_warmup_mb": rss_after_warmup,
        "warmup": warmup,
        "sustained_batches": batches,
    }
    Path(__file__).resolve().parent.joinpath("sustained_perf_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
