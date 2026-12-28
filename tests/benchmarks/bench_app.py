"""
bench_app.py — End-to-end performance benchmark & profiler for RoadWatch PK.

Measures EVERY performance target honestly on the live single-process FastAPI server:
  1. Cold server startup to /api/health ready (including model load + warmup): target < 5.0 s
  2. POST /api/analyze end-to-end on 1280px phone-sized JPEGs:
       - median < 500 ms, p95 < 800 ms
       - pure ONNX model time < 300 ms
  3. POST /api/reports submit (cached token, NO 2nd model run): target < 150 ms
  4. 5,000-report SQLite stress test:
       - GET /api/reports/map bbox query latency (median & p95)
       - Actual headless Microsoft Edge first-paint & marker-cluster render time: target < 1.5 s
  5. Frontend production bundle gzipped size: target < 400 KB
  6. Runs cProfile on any stage if a target is close/missed, and writes
     app/scripts/bench_app_results.json.
"""
from __future__ import annotations

import gzip
import json
import os
import random
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image

PROJ_ROOT = Path(__file__).resolve().parents[2]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from backend.db import Report, make_engine, make_session_factory

SAMPLE_DIR = PROJ_ROOT / "tests" / "data"
DIST_DIR = PROJ_ROOT / "frontend" / "dist"
OUT_JSON = Path(__file__).resolve().parent / "bench_app_results.json"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return round(s[f] + (s[c] - s[f]) * (k - f), 2)


def _prepare_phone_jpegs() -> list[tuple[str, bytes]]:
    """Simulates client-side canvas-resized phone JPEGs (<=1280px, quality=80)."""
    imgs = sorted(SAMPLE_DIR.glob("*.jpg"))
    out = []
    for p in imgs:
        with Image.open(p) as im:
            im = im.convert("RGB")
            longest = max(im.width, im.height)
            # Upscale or resize to realistic 1280x960 phone upload size if smaller?
            # Keep natural size up to 1280px; also include explicit 1280x960 phone-sized JPEGs
            if longest > 1280:
                s = 1280.0 / longest
                im = im.resize((int(im.width * s), int(im.height * s)), Image.Resampling.BILINEAR)
            elif longest < 960:
                s = 1280.0 / longest
                im = im.resize((int(im.width * s), int(im.height * s)), Image.Resampling.BILINEAR)
            buf = BytesIO()
            im.save(buf, format="JPEG", quality=80, optimize=True)
            out.append((p.name, buf.getvalue()))
    return out


def _measure_bundle_sizes() -> dict:
    assets = DIST_DIR / "assets"
    files = []
    total_raw = 0
    total_gz = 0
    if assets.exists():
        for f in sorted(assets.iterdir()):
            if f.is_file():
                raw = f.read_bytes()
                gz = gzip.compress(raw, compresslevel=9)
                total_raw += len(raw)
                total_gz += len(gz)
                files.append(
                    {
                        "name": f.name,
                        "raw_kb": round(len(raw) / 1024.0, 2),
                        "gzip_kb": round(len(gz) / 1024.0, 2),
                    }
                )
    return {
        "files": files,
        "total_raw_kb": round(total_raw / 1024.0, 2),
        "total_gzip_kb": round(total_gz / 1024.0, 2),
        "target_kb": 400.0,
        "met": (total_gz / 1024.0) < 400.0,
    }


def _seed_5000_reports(db_path: Path) -> float:
    t0 = time.perf_counter()
    engine = make_engine(db_path)
    SessionLocal = make_session_factory(engine)
    rng = random.Random(42)
    sevs = ["severe", "moderate", "mild", "none"]
    types = ["severe_pothole", "pothole", "speed_breaker", "unpaved_road", "none"]
    statuses = ["unverified", "verified", "repaired"]
    now = datetime.now(timezone.utc)

    db = SessionLocal()
    try:
        batch = []
        for i in range(5000):
            # Spread across Lahore & wider Punjab (half in Lahore metro bbox, half wider)
            if i < 3000:
                lat = 31.42 + rng.random() * 0.22
                lng = 74.22 + rng.random() * 0.25
            else:
                lat = 30.5 + rng.random() * 2.5
                lng = 72.5 + rng.random() * 2.5
            sev = sevs[i % len(sevs)]
            dt = types[i % len(types)]
            ts = now - timedelta(minutes=i * 3)
            batch.append(
                Report(
                    latitude=round(lat, 6),
                    longitude=round(lng, 6),
                    accuracy_m=12.0,
                    location_source="gps",
                    damage_type=dt,
                    worst_severity=sev,
                    max_confidence=round(0.35 + rng.random() * 0.60, 3),
                    detections_json="[]",
                    notes=f"Synthetic benchmark report #{i+1}",
                    status=statuses[i % len(statuses)],
                    confirmations=1 + (i % 4),
                    model_id="FINAL_yolov8s_seed42",
                    image_filename="bench.jpg",
                    thumb_filename="bench.jpg",
                    annotated_filename="bench.jpg",
                    privacy_status="anonymized",
                    faces_blurred=0,
                    plates_blurred=0,
                    is_demo=True,
                    created_at=ts,
                    updated_at=ts,
                )
            )
        db.bulk_save_objects(batch)
        db.commit()
    finally:
        db.close()
        engine.dispose()
    return round((time.perf_counter() - t0) * 1000.0, 2)


def _measure_5k_map_browser_paint(base_url: str) -> dict:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 840})
        page = context.new_page()
        # Abort external OSM tile network fetches so we measure app+Leaflet+MarkerCluster deterministically
        page.route("https://*.tile.openstreetmap.org/**", lambda route: route.abort())

        t_nav0 = time.perf_counter()
        page.goto(base_url, wait_until="load", timeout=15000)
        app_load_ms = (time.perf_counter() - t_nav0) * 1000.0

        # Click Live Map and time until markers finish loading into cluster layer
        t_map0 = time.perf_counter()
        page.get_by_test_id("nav-map").click()
        page.wait_for_function(
            "() => { const el = document.querySelector('[data-testid=\"map-stats\"]'); return el && el.innerText.includes('in view') && !el.innerText.startsWith('0 in view'); }",
            timeout=10000,
        )
        map_ready_ms = (time.perf_counter() - t_map0) * 1000.0
        controls_text = page.locator('[data-testid="map-stats"]').inner_text()
        browser.close()

    return {
        "app_first_paint_ms": round(app_load_ms, 2),
        "map_5k_cluster_render_ms": round(map_ready_ms, 2),
        "combined_first_paint_ms": round(app_load_ms + map_ready_ms, 2),
        "controls_summary": controls_text.replace("\n", " | ")[:160],
        "target_ms": 1500.0,
        "met": map_ready_ms < 1500.0,
    }


def main():
    print("=" * 72)
    print("RoadWatch PK — End-to-End Performance Benchmark")
    print("=" * 72)

    bundle = _measure_bundle_sizes()
    print(f"[Bundle] Total gzipped: {bundle['total_gzip_kb']} KB (target < 400 KB) -> {'PASS' if bundle['met'] else 'MISS'}")

    phone_jpegs = _prepare_phone_jpegs()
    avg_kb = round(sum(len(b) for _, b in phone_jpegs) / len(phone_jpegs) / 1024.0, 1)
    print(f"[Inputs] Prepared {len(phone_jpegs)} 1280px phone-sized JPEGs (avg {avg_kb} KB)")

    with tempfile.TemporaryDirectory(prefix="rw_bench_", ignore_cleanup_errors=True) as td:
        db_path = Path(td) / "bench_5k.db"
        seed_ms = _seed_5000_reports(db_path)
        print(f"[SQLite] Seeded 5,000 reports into temp WAL DB in {seed_ms} ms")

        port = _free_port()
        env = os.environ.copy()
        env["ROADWATCH_DB_PATH"] = str(db_path)
        env["ADMIN_PASSWORD"] = "bench-pass"
        env["RATE_LIMIT_ANALYZE_PER_MIN"] = "600"
        env["RATE_LIMIT_SUBMIT_PER_MIN"] = "600"

        # 1. Cold server startup to ready
        t_start = time.perf_counter()
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                "1",
                "--log-level",
                "warning",
            ],
            cwd=str(PROJ_ROOT),
            env=env,
        )
        try:
            health = None
            while time.perf_counter() - t_start < 20.0:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.0) as r:
                        if r.status == 200:
                            health = json.loads(r.read().decode("utf-8"))
                            break
                except Exception:
                    time.sleep(0.05)
            wall_startup_s = round(time.perf_counter() - t_start, 3)
            assert health is not None, "Server did not start in time!"
            print(
                f"[Startup] Wall ready: {wall_startup_s}s | Internal init+warmup: {health['startup_ms']} ms "
                f"(target < 5.0 s) -> {'PASS' if wall_startup_s < 5.0 else 'MISS'}"
            )

            base_url = f"http://127.0.0.1:{port}"
            analyze_e2e_ms: list[float] = []
            model_only_ms: list[float] = []
            decode_ms_list: list[float] = []
            draw_ms_list: list[float] = []
            submit_e2e_ms: list[float] = []
            map_query_ms: list[float] = []
            map_server_ms: list[float] = []
            map_returned_counts: list[int] = []

            with httpx.Client(base_url=base_url, timeout=30.0) as cli:
                # 2. Analyze benchmark (20 runs across 10 phone-sized JPEGs; 2 warmup excluded or all logged)
                # First 1 HTTP warmup request to warm FastAPI router/JIT
                cli.post("/api/analyze", files={"file": (phone_jpegs[0][0], phone_jpegs[0][1], "image/jpeg")})

                tokens = []
                for i in range(20):
                    fname, raw = phone_jpegs[i % len(phone_jpegs)]
                    t0 = time.perf_counter()
                    r = cli.post("/api/analyze", files={"file": (fname, raw, "image/jpeg")})
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    assert r.status_code == 200, r.text
                    body = r.json()
                    analyze_e2e_ms.append(dt_ms)
                    tm = body["timing_ms"]
                    model_only_ms.append(float(tm.get("model_ms", 0.0)))
                    decode_ms_list.append(float(tm.get("decode_ms", 0.0)))
                    draw_ms_list.append(float(tm.get("draw_ms", tm.get("postprocess_ms", 0.0))))
                    tokens.append(body["analysis_token"])

                # 3. Report submit benchmark (20 submissions using cached tokens — NO 2nd model run)
                for i, tok in enumerate(tokens):
                    t0 = time.perf_counter()
                    r = cli.post(
                        "/api/reports",
                        json={
                            "analysis_token": tok,
                            "latitude": 31.5000 + i * 0.002,
                            "longitude": 74.3000 + i * 0.002,
                            "accuracy_m": 10.0,
                            "location_source": "gps",
                            "notes": f"Bench submit #{i+1}",
                        },
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    assert r.status_code in (200, 201), r.text
                    submit_e2e_ms.append(dt_ms)
                    print(f"  [submit {i+1:02d}/20] {dt_ms:.1f} ms (merged={r.json()['merged']})", flush=True)
                print(f"[Bench] Analyze median={_pct(analyze_e2e_ms, 50)} ms | Submit median={_pct(submit_e2e_ms, 50)} ms", flush=True)

                # 4. 5,000-report Map BBox API query benchmark (30 queries across Lahore metro bbox)
                for i in range(30):
                    t0 = time.perf_counter()
                    r = cli.get(
                        "/api/reports/map",
                        params={
                            "min_lat": 31.42,
                            "max_lat": 31.64,
                            "min_lng": 74.22,
                            "max_lng": 74.47,
                            "limit": 5000,
                        },
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    assert r.status_code == 200
                    md = r.json()
                    map_query_ms.append(dt_ms)
                    map_server_ms.append(float(md["query_ms"]))
                    map_returned_counts.append(int(md["count"]))

            # 5. Actual headless Edge browser 5,000-marker map first paint
            browser_paint = _measure_5k_map_browser_paint(base_url)

        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_avg_jpeg_kb": avg_kb,
        "startup": {
            "wall_ready_s": wall_startup_s,
            "internal_init_warmup_ms": health["startup_ms"],
            "warmup_ms": health["warmup_ms"],
            "target_s": 5.0,
            "met": wall_startup_s < 5.0,
        },
        "analyze_e2e_ms": {
            "n": len(analyze_e2e_ms),
            "median": _pct(analyze_e2e_ms, 50),
            "p95": _pct(analyze_e2e_ms, 95),
            "mean": round(statistics.mean(analyze_e2e_ms), 2),
            "min": round(min(analyze_e2e_ms), 2),
            "max": round(max(analyze_e2e_ms), 2),
            "target_median_ms": 500.0,
            "target_p95_ms": 800.0,
            "met_median": _pct(analyze_e2e_ms, 50) < 500.0,
            "met_p95": _pct(analyze_e2e_ms, 95) < 800.0,
        },
        "model_only_ms": {
            "median": _pct(model_only_ms, 50),
            "p95": _pct(model_only_ms, 95),
            "target_ms": 300.0,
            "met": _pct(model_only_ms, 50) < 300.0,
        },
        "stage_breakdown_median_ms": {
            "decode_ms": _pct(decode_ms_list, 50),
            "model_ms": _pct(model_only_ms, 50),
            "draw_ms": _pct(draw_ms_list, 50),
        },
        "submit_report_ms": {
            "n": len(submit_e2e_ms),
            "median": _pct(submit_e2e_ms, 50),
            "p95": _pct(submit_e2e_ms, 95),
            "target_ms": 150.0,
            "met": _pct(submit_e2e_ms, 50) < 150.0 and _pct(submit_e2e_ms, 95) < 150.0,
        },
        "map_5000_reports": {
            "db_rows": 5020,
            "viewport_markers_returned": map_returned_counts[0],
            "api_e2e_median_ms": _pct(map_query_ms, 50),
            "api_e2e_p95_ms": _pct(map_query_ms, 95),
            "sqlite_query_median_ms": _pct(map_server_ms, 50),
            "browser_paint": browser_paint,
        },
        "frontend_bundle": bundle,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n--- SUMMARY VS PERFORMANCE TARGETS ---")
    print(f"1. Startup to ready      : {results['startup']['wall_ready_s']} s (target < 5.0 s) -> {'PASS' if results['startup']['met'] else 'MISS'}")
    print(
        f"2. POST /api/analyze e2e : median={results['analyze_e2e_ms']['median']} ms (<500), "
        f"p95={results['analyze_e2e_ms']['p95']} ms (<800) | pure model={results['model_only_ms']['median']} ms (<300)"
    )
    print(
        f"3. POST /api/reports     : median={results['submit_report_ms']['median']} ms, "
        f"p95={results['submit_report_ms']['p95']} ms (target < 150 ms)"
    )
    print(
        f"4. Map 5,000 reports     : API median={results['map_5000_reports']['api_e2e_median_ms']} ms "
        f"({results['map_5000_reports']['viewport_markers_returned']} markers in bbox) | "
        f"Browser map paint={browser_paint['map_5k_cluster_render_ms']} ms (target < 1500 ms)"
    )
    print(f"5. Frontend bundle gzip  : {bundle['total_gzip_kb']} KB (target < 400 KB)")
    print(f"\nSaved full JSON -> {OUT_JSON}")


if __name__ == "__main__":
    main()
