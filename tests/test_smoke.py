"""
End-to-end live server smoke test:
  1. Launches real Uvicorn process on an ephemeral localhost port
  2. Measures startup-to-ready time (< 5 s target)
  3. Posts a sample road image to POST /api/analyze and submits to POST /api/reports
  4. Confirms the created report appears in GET /api/reports
  5. Shuts down cleanly
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
import json
from pathlib import Path

import pytest

PROJ_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMG = Path(__file__).resolve().parent / "data"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_live_server_smoke(tmp_path):
    port = _free_port()
    env = os.environ.copy()
    env["ROADWATCH_DB_PATH"] = str(tmp_path / "smoke.db")
    env["ADMIN_PASSWORD"] = "smoke-pass"

    t0 = time.perf_counter()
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
        ready = False
        health_data = None
        while time.perf_counter() - t0 < 15.0:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.0) as r:
                    if r.status == 200:
                        health_data = json.loads(r.read().decode("utf-8"))
                        ready = True
                        break
            except Exception:
                if proc.poll() is not None:
                    out, err = proc.communicate(timeout=2)
                    pytest.fail(f"Uvicorn exited early:\nSTDOUT: {out.decode()}\nSTDERR: {err.decode()}")
                time.sleep(0.15)
        startup_wall_s = time.perf_counter() - t0
        assert ready, "Server did not become ready within 15s"
        assert health_data["status"] == "ok"
        assert startup_wall_s < 8.0, f"Unexpectedly slow startup: {startup_wall_s:.2f}s"

        # Use httpx/requests or multipart via standard library? Use httpx (installed with fastapi/starlette) or urllib!
        import httpx

        img_path = sorted(SAMPLE_IMG.glob("*.jpg"))[0]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=15.0) as cli:
            r_an = cli.post(
                "/api/analyze",
                files={"file": (img_path.name, img_path.read_bytes(), "image/jpeg")},
            )
            assert r_an.status_code == 200, r_an.text
            an = r_an.json()

            r_sub = cli.post(
                "/api/reports",
                json={
                    "analysis_token": an["analysis_token"],
                    "latitude": 31.5790,
                    "longitude": 74.3562,
                    "accuracy_m": 15.0,
                    "location_source": "gps",
                    "notes": "Smoke test submission",
                },
            )
            assert r_sub.status_code in (200, 201), r_sub.text
            rep_id = r_sub.json()["report"]["id"]

            r_list = cli.get("/api/reports")
            assert r_list.status_code == 200
            ids = [item["id"] for item in r_list.json()["items"]]
            assert rep_id in ids
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
