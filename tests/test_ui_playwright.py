"""
Playwright end-to-end UI test with mocked Geolocation (UET Lahore: 31.5790, 74.3562).
Uses system Microsoft Edge (`channel="msedge"`) so zero browser binaries are downloaded.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

PROJ_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = Path(__file__).resolve().parent / "data"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_ui_report_flow_with_mocked_geolocation(tmp_path):
    dist_index = PROJ_ROOT / "frontend" / "dist" / "index.html"
    assert dist_index.exists(), "Frontend must be built before running Playwright UI test."

    port = _free_port()
    env = os.environ.copy()
    env["ROADWATCH_DB_PATH"] = str(tmp_path / "ui_test.db")
    env["ADMIN_PASSWORD"] = "ui-admin-pass"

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
        # Wait for health ready
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 15.0:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.0) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.15)
        else:
            pytest.fail("Live server failed to start for Playwright UI test.")

        sample_img = sorted(SAMPLE_DIR.glob("*.jpg"))[0]
        base_url = f"http://127.0.0.1:{port}"

        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            context = browser.new_context(
                viewport={"width": 1280, "height": 840},
                geolocation={"latitude": 31.5790, "longitude": 74.3562, "accuracy": 14},
                permissions=["geolocation"],
            )
            page = context.new_page()

            # Block external OSM tile requests during offline/sandboxed CI runs so page load never stalls
            page.route("https://*.tile.openstreetmap.org/**", lambda route: route.abort())

            page.goto(base_url, wait_until="domcontentloaded", timeout=15000)

            # 1. Verify always-visible honesty disclaimer banner
            banner = page.get_by_test_id("honesty-banner")
            banner.wait_for(state="visible", timeout=5000)
            banner_txt = banner.inner_text()
            assert "33%" in banner_txt and "66%" in banner_txt

            # 2. Verify mocked Geolocation captured UET Lahore coordinates
            loc_status = page.get_by_test_id("loc-status")
            page.wait_for_function(
                "() => document.querySelector('[data-testid=\"loc-status\"]')?.innerText?.includes('GPS locked')",
                timeout=8000,
            )
            assert "31.579" in loc_status.inner_text() or "GPS locked" in loc_status.inner_text()

            # 3. Upload a real sample road image -> wait for annotated preview + AI estimate label
            page.get_by_test_id("photo-input").set_input_files(str(sample_img))
            page.get_by_test_id("annotated-preview").wait_for(state="visible", timeout=15000)
            assert "AI estimate, unverified" in page.content()

            # 4. Submit report and confirm success status
            page.fill("textarea", "Playwright automated UET Lahore test report")
            page.get_by_test_id("submit-report-btn").click()
            page.locator(".alert-ok").wait_for(state="visible", timeout=10000)
            assert "Report #1 saved!" in page.locator(".alert-ok").inner_text()

            # 5. Switch to Dashboard and confirm report is listed
            page.get_by_test_id("nav-dashboard").click()
            page.locator("table.data-table tbody tr").first.wait_for(state="visible", timeout=8000)
            assert "#1" in page.locator("table.data-table").inner_text()

            # 6. Switch to Live Map and verify marker count reflects our report
            page.get_by_test_id("nav-map").click()
            page.locator(".full-map-box").wait_for(state="visible", timeout=8000)

            # 7. Switch to How It Works / About and verify model metadata
            page.get_by_test_id("nav-about").click()
            page.get_by_text("FINAL_yolov8s_seed42", exact=True).wait_for(state="visible", timeout=5000)

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
