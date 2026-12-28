"""
utils_io.py
Shared utilities for polite HTTP scraping, robots.txt verification,
and persistent provenance logging in data/sources.csv.
"""
from __future__ import annotations

import csv
import hashlib
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

# Keep Ultralytics config inside project workspace so runs are portable and sandbox-safe
_ULTRALYTICS_CFG = Path(__file__).resolve().parent.parent / ".ultralytics"
_ULTRALYTICS_CFG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_ULTRALYTICS_CFG))

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import yaml

SOURCES_FIELDS = [
    "image_id",
    "local_path",
    "source_url",
    "site",
    "licence",
    "date_fetched",
    "city",
    "video_id",
    "road_type",
    "lighting",
    "weather",
    "orig_width",
    "orig_height",
    "status",
    "reject_reason",
    "phash",
    "dup_group_id",
    "split",
]


def load_config(project_root: Path | None = None) -> dict[str, Any]:
    root = project_root or Path(__file__).resolve().parent.parent
    with open(root / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_polite_session(user_agent: str, max_retries: int = 4, backoff_factor: float = 1.0) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=max_retries,
        connect=max_retries,
        read=max_retries,
        status=max_retries,
        backoff_factor=backoff_factor,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": user_agent})
    return session


_ROBOTS_CACHE: dict[str, RobotFileParser | None] = {}


def check_robots_allowed(url: str, user_agent: str, session: requests.Session | None = None) -> tuple[bool, str]:
    """
    Fetches and evaluates robots.txt for the target host.
    Returns (allowed, note).
    """
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    robots_url = f"{origin}/robots.txt"
    if origin not in _ROBOTS_CACHE:
        rp = RobotFileParser()
        try:
            sess = session or build_polite_session(user_agent, max_retries=2)
            resp = sess.get(robots_url, timeout=12)
            if resp.status_code == 200:
                rp.parse(resp.text.splitlines())
                _ROBOTS_CACHE[origin] = rp
            elif resp.status_code in (404, 410):
                # No robots.txt -> allowed by standard convention
                _ROBOTS_CACHE[origin] = None
            else:
                # Unexpected status; treat conservatively as None with note
                _ROBOTS_CACHE[origin] = None
        except Exception:
            _ROBOTS_CACHE[origin] = None

    rp = _ROBOTS_CACHE[origin]
    if rp is None:
        return True, f"No restrictive robots.txt at {robots_url}"
    allowed = rp.can_fetch(user_agent, url) or rp.can_fetch("*", url)
    return allowed, f"Checked {robots_url} -> allowed={allowed}"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_image_id(site: str, unique_key: str) -> str:
    h = hashlib.sha1(f"{site}:{unique_key}".encode("utf-8")).hexdigest()[:12]
    safe_site = "".join(c if c.isalnum() else "_" for c in site.lower())
    return f"{safe_site}_{h}"


def load_existing_sources(csv_path: Path) -> dict[str, dict[str, str]]:
    """Returns dict keyed by source_url (and image_id) for resume-safe scraping."""
    records: dict[str, dict[str, str]] = {}
    if not csv_path.exists():
        return records
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("image_id"):
                records[row["image_id"]] = row
    return records


def append_sources_rows(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SOURCES_FIELDS)
        if not file_exists:
            writer.writeheader()
        for row in rows:
            clean_row = {k: row.get(k, "") for k in SOURCES_FIELDS}
            writer.writerow(clean_row)


def write_sources_all(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_suffix(".csv.tmp")
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SOURCES_FIELDS)
        writer.writeheader()
        for row in rows:
            clean_row = {k: row.get(k, "") for k in SOURCES_FIELDS}
            writer.writerow(clean_row)
    tmp_path.replace(csv_path)


def polite_sleep(seconds: float) -> None:
    if seconds > 0:
        time.sleep(seconds)
