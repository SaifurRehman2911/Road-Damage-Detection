"""
capture_demo_shots.py — Starts the live RoadWatch PK server (seeded with the 10 Lahore
DEMO SAMPLE reports) and captures 5 crisp desktop/mobile screenshots into app/DEMO/
using Playwright + system Microsoft Edge.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

PROJ_ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = PROJ_ROOT / "docs" / "demo"
SAMPLE_DIR = PROJ_ROOT / "tests" / "data"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    env = os.environ.copy()
    env["ADMIN_PASSWORD"] = "roadwatch-admin-demo"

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
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 15.0:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.0) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.15)

        base_url = f"http://127.0.0.1:{port}"
        # Pick a sample image with a clear severe_pothole detection for Screenshot 1
        sample_imgs = sorted(SAMPLE_DIR.glob("demo_*.jpg")) + sorted(SAMPLE_DIR.glob("ext_*.jpg"))
        chosen_img = sample_imgs[0]

        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            context = browser.new_context(
                viewport={"width": 1366, "height": 860},
                device_scale_factor=1.5,
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0"
                ),
                geolocation={"latitude": 31.5790, "longitude": 74.3562, "accuracy": 12},
                permissions=["geolocation"],
            )
            page = context.new_page()
            page.goto(base_url, wait_until="domcontentloaded", timeout=15000)
            page.wait_for_timeout(1500)

            # Wait for GPS lock on Report tab
            page.wait_for_function(
                "() => document.querySelector('[data-testid=\"loc-status\"]')?.innerText?.includes('GPS locked')",
                timeout=8000,
            )

            # 1. Analyze a sample photo -> capture Report + AI detection preview
            # Try images until we get at least one detection (for an informative screenshot)
            for cand in sample_imgs:
                page.get_by_test_id("photo-input").set_input_files(str(cand))
                page.get_by_test_id("annotated-preview").wait_for(state="visible", timeout=15000)
                if page.locator('[data-testid="no-damage-msg"]').count() == 0:
                    chosen_img = cand
                    break
            try:
                page.wait_for_selector("img.leaflet-tile-loaded", timeout=6000)
            except Exception:
                pass
            page.wait_for_timeout(1500)
            s1 = DEMO_DIR / "01_report_analyzed.png"
            page.screenshot(path=str(s1), full_page=False)
            print(f"[SHOT 1] {s1.name} (using {chosen_img.name})")

            # 2. Live Map with 10 Lahore DEMO SAMPLE markers
            page.get_by_test_id("nav-map").click()
            page.wait_for_function(
                "() => { const el = document.querySelector('[data-testid=\"map-stats\"]'); return el && el.innerText.includes('in view') && !el.innerText.startsWith('0 in view'); }",
                timeout=10000,
            )
            try:
                page.wait_for_selector(".full-map-box img.leaflet-tile-loaded", timeout=7000)
            except Exception:
                pass
            page.wait_for_timeout(2000)  # allow OSM tiles to render cleanly
            s2 = DEMO_DIR / "02_live_map_lahore.png"
            page.screenshot(path=str(s2), full_page=False)
            print(f"[SHOT 2] {s2.name}")

            # 3. Dashboard with KPI cards, filters, exports & thumbnails
            page.get_by_test_id("nav-dashboard").click()
            page.locator("table.data-table tbody tr").first.wait_for(state="visible", timeout=8000)
            page.wait_for_timeout(800)
            s3 = DEMO_DIR / "03_dashboard.png"
            page.screenshot(path=str(s3), full_page=False)
            print(f"[SHOT 3] {s3.name}")

            # 4. Admin Moderation Panel (signed in)
            page.get_by_test_id("nav-admin").click()
            page.fill('input[type="password"]', "roadwatch-admin-demo")
            page.click('button[type="submit"]')
            page.locator("table.data-table tbody tr").first.wait_for(state="visible", timeout=8000)
            page.wait_for_timeout(600)
            s4 = DEMO_DIR / "04_admin_panel.png"
            page.screenshot(path=str(s4), full_page=False)
            print(f"[SHOT 4] {s4.name}")

            # 5. How It Works & Model Card (honest limitations)
            page.get_by_test_id("nav-about").click()
            page.get_by_text("FINAL_yolov8s_seed42", exact=True).wait_for(state="visible", timeout=5000)
            page.wait_for_timeout(500)
            s5 = DEMO_DIR / "05_about_how_it_works.png"
            page.screenshot(path=str(s5), full_page=False)
            print(f"[SHOT 5] {s5.name}")

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
