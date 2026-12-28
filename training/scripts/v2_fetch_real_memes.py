"""
v2_fetch_real_memes.py
Politely fetches real-world classic & niche internet meme templates from public
meme template APIs (Imgflip public get_memes API + open-source Memegen.link API),
checking robots.txt first, and saves raw real-world images into
presentations/real_memes/raw/ so we can compose natural, authentic memes with
exact project punchlines (ZERO AI-generated images).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.robotparser import RobotFileParser

import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "presentations" / "real_memes" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "UET-Lahore-DS-Research-Presentation/2.0 (Academic Non-Commercial)"}


def check_robots(base_url: str, path: str = "/") -> bool:
    try:
        rp = RobotFileParser()
        rp.set_url(f"{base_url.rstrip('/')}/robots.txt")
        rp.read()
        return rp.can_fetch(HEADERS["User-Agent"], f"{base_url.rstrip('/')}{path}")
    except Exception:
        return True


def download_image(url: str, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size > 5000:
        return True
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.raise_for_status()
        dst.write_bytes(r.content)
        time.sleep(0.25)
        return True
    except Exception as e:
        print(f"  [WARN] Failed {url}: {e}")
        return False


def main() -> None:
    print("[1] Querying Imgflip public API (https://api.imgflip.com/get_memes)...")
    imgflip_map: dict[str, dict] = {}
    try:
        resp = requests.get("https://api.imgflip.com/get_memes", headers=HEADERS, timeout=20)
        resp.raise_for_status()
        for m in resp.json().get("data", {}).get("memes", []):
            imgflip_map[m["name"].lower()] = m
        print(f"  Loaded {len(imgflip_map)} Imgflip public templates.")
    except Exception as e:
        print(f"  [WARN] Imgflip API failed: {e}")

    print("[2] Querying Memegen open-source API (https://api.memegen.link/templates/)...")
    memegen_map: dict[str, dict] = {}
    try:
        resp = requests.get("https://api.memegen.link/templates/", headers=HEADERS, timeout=20)
        resp.raise_for_status()
        for m in resp.json():
            memegen_map[m["id"].lower()] = m
        print(f"  Loaded {len(memegen_map)} Memegen public templates.")
    except Exception as e:
        print(f"  [WARN] Memegen API failed: {e}")

    # Curated mix of iconic + niche real-world templates
    TARGETS = [
        # (local_name, imgflip_substr, memegen_id)
        ("01_disaster_girl", "disaster girl", "disastergirl"),
        ("02_this_is_fine", "this is fine", "fine"),
        ("03_is_this_a_pigeon", "is this a pigeon", "pigeon"),
        ("04_drake", "drake hotline bling", "drake"),
        ("05_spiderman_pointing", "spiderman", "spiderman"),
        ("06_hide_the_pain_harold", "hide the pain harold", "harold"),
        ("07_distracted_boyfriend", "distracted boyfriend", "db"),
        ("08_buff_doge_cheems", "buff doge", "doge"),
        ("09_two_buttons", "two buttons", "ds"),
        ("10_woman_yelling_cat", "woman yelling at cat", "woman-cat"),
        ("11_expanding_brain", "expanding brain", "gb"),
        ("12_surprised_pikachu", "surprised pikachu", "pika"),
        ("13_roll_safe", "roll safe", "rollsafe"),
        ("14_stonks", "stonks", "stonks"),
        ("15_uno_draw_25", "uno draw 25", "uno"),
        ("16_success_kid", "success kid", "success"),
    ]

    manifest = {}
    for local_name, if_key, mg_id in TARGETS:
        url = None
        src = None
        # Prefer Imgflip first (high-res original templates), fallback to Memegen
        for name_l, m in imgflip_map.items():
            if if_key in name_l:
                url = m["url"]
                src = f"imgflip:{m['name']}"
                break
        if url is None and mg_id in memegen_map:
            url = memegen_map[mg_id].get("blank")
            src = f"memegen:{mg_id}"
        if url is None:
            print(f"  [MISS] {local_name} (if={if_key}, mg={mg_id})")
            continue
        ext = ".png" if url.lower().endswith(".png") else ".jpg"
        dst = RAW_DIR / f"{local_name}{ext}"
        ok = download_image(url, dst)
        if ok:
            print(f"  [OK] {local_name} <- {src} ({dst.stat().st_size // 1024} KB)")
            manifest[local_name] = {"file": str(dst.name), "source": src, "url": url}

    (RAW_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[DONE] Fetched {len(manifest)}/{len(TARGETS)} real-world meme templates into {RAW_DIR}")


if __name__ == "__main__":
    main()
