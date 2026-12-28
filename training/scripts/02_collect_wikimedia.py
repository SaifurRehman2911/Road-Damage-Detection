"""
02_collect_wikimedia.py
Politely collects openly licensed (CC-BY-SA / CC-BY / CC0 / Public Domain)
Pakistani road, street, highway, and rural road images from Wikimedia Commons API.

- Checks robots.txt first.
- Filters strictly to open licences and photographic MIME types (JPEG/PNG).
- Downloads reasonably sized thumbnails (<=1280px wide) to respect bandwidth and disk.
- Logs every file with full licence and URL provenance in data/sources.csv.
"""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from utils_io import (
    append_sources_rows,
    build_polite_session,
    check_robots_allowed,
    load_config,
    load_existing_sources,
    make_image_id,
    polite_sleep,
    utc_now_iso,
)

WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"
ALLOWED_LICENCE_KEYWORDS = (
    "cc-by",
    "cc by",
    "cc0",
    "public domain",
    "pd-",
    "gfdl",
    "attribution",
    "open",
)
SKIP_TITLE_KEYWORDS = (
    "map",
    "logo",
    "flag",
    "diagram",
    "coat of arms",
    "sign",
    "shield",
    "route",
    "locator",
    "icon",
    "seal",
    "stamp",
    "portrait",
    "building",
    "mosque",
    "tomb",
    "fort",
    "grave",
    "monument",
    "statue",
    "blueprint",
    "chart",
    "plan",
)


def is_open_licence(licence_str: str) -> bool:
    low = licence_str.lower()
    return any(k in low for k in ALLOWED_LICENCE_KEYWORDS)


def title_looks_non_road(title: str) -> bool:
    low = title.lower()
    if any(low.endswith(ext) for ext in (".svg", ".pdf", ".tif", ".tiff", ".ogv", ".webm", ".gif", ".webp")):
        return True
    return any(k in low for k in SKIP_TITLE_KEYWORDS)


def fetch_category_files(
    session, category: str, max_width: int, rate_limit: float, timeout: int, limit: int = 80
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    cmcontinue = None
    while len(results) < limit:
        params = {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": category,
            "gcmtype": "file",
            "gcmlimit": min(50, limit - len(results)),
            "prop": "imageinfo",
            "iiprop": "url|mime|size|extmetadata",
            "iiurlwidth": max_width,
            "format": "json",
        }
        if cmcontinue:
            params["gcmcontinue"] = cmcontinue
        try:
            resp = session.get(WIKIMEDIA_API, params=params, timeout=timeout)
            polite_sleep(rate_limit)
            if resp.status_code != 200:
                break
            data = resp.json()
        except Exception as e:
            print(f"  [WARN] Wikimedia category error ({category}): {e}")
            break

        pages = data.get("query", {}).get("pages", {})
        for p in pages.values():
            results.append(p)
        cmcontinue = data.get("continue", {}).get("gcmcontinue")
        if not cmcontinue:
            break
    return results


def fetch_search_files(
    session, query: str, max_width: int, rate_limit: float, timeout: int, limit: int = 50
) -> list[dict[str, Any]]:
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 6,  # File namespace
        "gsrlimit": min(50, limit),
        "prop": "imageinfo",
        "iiprop": "url|mime|size|extmetadata",
        "iiurlwidth": max_width,
        "format": "json",
    }
    try:
        resp = session.get(WIKIMEDIA_API, params=params, timeout=timeout)
        polite_sleep(rate_limit)
        if resp.status_code != 200:
            return []
        data = resp.json()
        return list(data.get("query", {}).get("pages", {}).values())
    except Exception as e:
        print(f"  [WARN] Wikimedia search error ({query}): {e}")
        return []


def extract_candidate(page: dict[str, Any], city: str, road_type: str, group_tag: str) -> dict[str, Any] | None:
    title = page.get("title", "")
    if not title or title_looks_non_road(title):
        return None
    infos = page.get("imageinfo") or []
    if not infos:
        return None
    info = infos[0]
    mime = info.get("mime", "")
    if mime not in ("image/jpeg", "image/png"):
        return None
    width = int(info.get("width") or 0)
    height = int(info.get("height") or 0)
    if width < 360 or height < 240:
        return None

    extmeta = info.get("extmetadata") or {}
    lic_short = (extmeta.get("LicenseShortName") or {}).get("value", "")
    lic_url = (extmeta.get("LicenseUrl") or {}).get("value", "")
    licence = lic_short.strip() or lic_url.strip() or "Unknown"
    if not is_open_licence(licence):
        return None

    img_url = info.get("thumburl") or info.get("url")
    desc_url = info.get("descriptionurl") or img_url
    if not img_url:
        return None

    return {
        "image_id": make_image_id("wikimedia", title),
        "title": title,
        "download_url": img_url,
        "source_url": desc_url,
        "licence": licence,
        "city": city,
        "road_type": road_type,
        "video_id": f"wm_{group_tag}",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect Pakistani road images from Wikimedia Commons API.")
    parser.add_argument("--target", type=int, default=None, help="Override target count.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    wm_cfg = cfg["scraping"]["wikimedia"]
    user_agent = cfg["scraping"]["user_agent"]
    timeout = cfg["scraping"]["timeout_sec"]
    rate_limit = wm_cfg["rate_limit_sec"]
    max_width = wm_cfg["max_width_px"]
    target_total = args.target if args.target is not None else wm_cfg["target_images"]

    raw_dir = project_root / cfg["paths"]["raw_dir"] / "wikimedia"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sources_csv = project_root / cfg["paths"]["sources_csv"]

    session = build_polite_session(
        user_agent=user_agent,
        max_retries=cfg["scraping"]["max_retries"],
        backoff_factor=cfg["scraping"]["backoff_factor"],
    )

    allowed, note = check_robots_allowed(WIKIMEDIA_API, user_agent, session)
    print(f"[Wikimedia] robots.txt check: {note}")
    if not allowed:
        print("[Wikimedia] Disallowed by robots.txt. Skipping.")
        return 0

    existing = load_existing_sources(sources_csv)
    already_wm = sum(1 for r in existing.values() if r.get("site") == "wikimedia")
    print(f"[Wikimedia] Existing records: {already_wm} | Target: {target_total}")
    if already_wm >= target_total:
        print("[Wikimedia] Target already met.")
        return 0

    candidates: dict[str, dict[str, Any]] = {}

    # 1. Category crawl
    for entry in wm_cfg["categories"]:
        cat = entry["category"]
        city = entry["city"]
        road_type = entry["road_type"]
        group_tag = "".join(c if c.isalnum() else "_" for c in cat.replace("Category:", ""))[:40]
        pages = fetch_category_files(session, cat, max_width=max_width, rate_limit=rate_limit, timeout=timeout, limit=60)
        kept = 0
        for p in pages:
            cand = extract_candidate(p, city, road_type, group_tag)
            if cand and cand["image_id"] not in existing and cand["image_id"] not in candidates:
                candidates[cand["image_id"]] = cand
                kept += 1
        print(f"  [Wikimedia] {cat}: {len(pages)} files -> {kept} open-licensed road candidates")

    # 2. Targeted search queries (potholes, damaged/flooded/unpaved/dusty Pakistani roads)
    for sq in wm_cfg["search_queries"]:
        q = sq["query"]
        city = sq["city"]
        road_type = sq["road_type"]
        group_tag = "search_" + "".join(c if c.isalnum() else "_" for c in q)[:32]
        pages = fetch_search_files(session, q, max_width=max_width, rate_limit=rate_limit, timeout=timeout, limit=40)
        kept = 0
        for p in pages:
            cand = extract_candidate(p, city, road_type, group_tag)
            if cand and cand["image_id"] not in existing and cand["image_id"] not in candidates:
                candidates[cand["image_id"]] = cand
                kept += 1
        print(f"  [Wikimedia] Search '{q}': {len(pages)} files -> {kept} open-licensed candidates")

    cand_list = list(candidates.values())
    print(f"\n[Wikimedia] Total unique candidates: {len(cand_list)}")

    need = target_total - already_wm
    downloaded = 0
    failed = 0
    batch_rows: list[dict[str, Any]] = []

    for c in cand_list:
        if downloaded >= need:
            break
        city_dir = raw_dir / c["city"].replace(" ", "_")
        city_dir.mkdir(parents=True, exist_ok=True)
        out_path = city_dir / f"{c['image_id']}.jpg"

        try:
            resp = session.get(c["download_url"], timeout=timeout)
            polite_sleep(rate_limit)
            if resp.status_code != 200 or not resp.content:
                failed += 1
                continue
            with Image.open(BytesIO(resp.content)) as im:
                im = im.convert("RGB")
                w, h = im.size
                im.save(out_path, format="JPEG", quality=92)

            rel_path = out_path.relative_to(project_root).as_posix()
            batch_rows.append(
                {
                    "image_id": c["image_id"],
                    "local_path": rel_path,
                    "source_url": c["source_url"],
                    "site": "wikimedia",
                    "licence": c["licence"],
                    "date_fetched": utc_now_iso(),
                    "city": c["city"],
                    "video_id": c["video_id"],
                    "road_type": c["road_type"],
                    "lighting": "",
                    "weather": "",
                    "orig_width": w,
                    "orig_height": h,
                    "status": "raw",
                    "reject_reason": "",
                    "phash": "",
                    "dup_group_id": "",
                    "split": "",
                }
            )
            downloaded += 1
            if len(batch_rows) >= 20:
                append_sources_rows(sources_csv, batch_rows)
                batch_rows.clear()
                print(f"  [Wikimedia] Downloaded {downloaded}/{need} (failed: {failed})")
        except Exception:
            failed += 1
            continue

    if batch_rows:
        append_sources_rows(sources_csv, batch_rows)
    print(f"[Wikimedia] Done! Newly downloaded: {downloaded}, Failed: {failed}, Total Wikimedia: {already_wm + downloaded}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
