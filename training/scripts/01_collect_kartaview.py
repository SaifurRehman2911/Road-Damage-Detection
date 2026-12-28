"""
01_collect_kartaview.py
Politely collects openly licensed (CC-BY-SA 4.0) street-level Pakistani road imagery
from the public KartaView API 2.0 using:
  1. GET https://api.kartaview.org/2.0/sequence/?countryCode=PK&page=<p>
  2. GET https://api.kartaview.org/2.0/sequence/<sequence_id>/photos

Design highlights:
  - Checks robots.txt before making requests.
  - Enforces polite rate limits, retries, and descriptive academic User-Agent.
  - Parses Pakistani city & road_type from sequence address + GPS coordinates.
  - Samples strided frames across MANY distinct Pakistani sequences (max_per_sequence)
    to maximize geographic/lighting/road diversity and give 100+ independent sequence
    groups for zero-leakage train/val/test splitting.
  - Uses KartaView CDN sharp large-thumbnail URLs (imageLthUrl / imageProcUrl) so
    images are crisp (>=800px), bandwidth-friendly, and valid-SSL.
  - Logs every downloaded file in data/sources.csv (resume-safe).
"""
from __future__ import annotations

import argparse
import math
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

KARTAVIEW_SEQ_API = "https://api.kartaview.org/2.0/sequence/"

# Major Pakistani cities / regions with reference centroids for coordinate fallback
PAK_CITIES = [
    ("Lahore", 31.5204, 74.3587),
    ("Karachi", 24.8607, 67.0011),
    ("Islamabad", 33.6844, 73.0479),
    ("Rawalpindi", 33.5651, 73.0169),
    ("Peshawar", 34.0151, 71.5249),
    ("Faisalabad", 31.4504, 73.1350),
    ("Multan", 30.1575, 71.5249),
    ("Quetta", 30.1798, 66.9750),
    ("Sialkot", 32.4945, 74.5229),
    ("Gujranwala", 32.1877, 74.1945),
    ("Hyderabad", 25.3960, 68.3578),
    ("Abbottabad", 34.1688, 73.2215),
    ("Bahawalpur", 29.3956, 71.6836),
    ("Sargodha", 32.0836, 72.6711),
    ("Sukkur", 27.7052, 68.8574),
    ("Gujrat", 32.5731, 74.0750),
    ("Sahiwal", 30.6682, 73.1114),
    ("Jhelum", 32.9425, 73.7257),
    ("Mardan", 34.1986, 72.0404),
    ("Swat", 34.7717, 72.3602),
    ("Gilgit", 35.9208, 74.3089),
    ("Murree", 33.9070, 73.3943),
    ("Wah_Taxila", 33.7715, 72.7511),
    ("Sheikhupura", 31.7167, 73.9850),
    ("Kasur", 31.1179, 74.4467),
    ("Okara", 30.8081, 73.4458),
]


def infer_city_and_road_type(address: str, lat: float | None, lng: float | None) -> tuple[str, str]:
    addr_low = (address or "").lower()

    # 1. City extraction from address text first
    matched_city = None
    for cname, _, _ in PAK_CITIES:
        key = cname.lower().split("_")[0]
        if key in addr_low:
            matched_city = cname
            break

    # 2. Coordinate nearest-city fallback (within ~45 km)
    if matched_city is None and lat is not None and lng is not None:
        best_dist = 1e9
        best_city = None
        for cname, clat, clng in PAK_CITIES:
            d = math.hypot((lat - clat) * 111.0, (lng - clng) * 95.0)
            if d < best_dist:
                best_dist = d
                best_city = cname
        if best_dist <= 45.0 and best_city:
            matched_city = best_city
        elif "punjab" in addr_low:
            matched_city = "Punjab_Rural_Highway"
        elif "sindh" in addr_low:
            matched_city = "Sindh_Rural_Highway"
        elif "khyber" in addr_low or "kpk" in addr_low:
            matched_city = "KPK_Mountain_Highway"
        elif "balochistan" in addr_low:
            matched_city = "Balochistan_Highway"
        elif "gilgit" in addr_low or "azad" in addr_low or "kashmir" in addr_low:
            matched_city = "Northern_Areas"
        else:
            matched_city = "Pakistan_Other"
    if matched_city is None:
        matched_city = "Pakistan_Other"

    # 3. Road type inference from address keywords
    if any(k in addr_low for k in ("motorway", "m-1", "m-2", "m-3", "m-4", "m-5", "highway", "expressway", "gt road", "g.t.", "n-5", "n-35", "karakoram", "bypass", "ring road")):
        road_type = "highway"
    elif any(k in addr_low for k in ("village", "chak ", "rural", "kacha", "valley", "mountain", "pass", "gilgit", "swat", "murree", "balochistan")):
        road_type = "rural_unpaved"
    elif any(k in addr_low for k in ("road", "street", "avenue", "boulevard", "bazaar", "chowk", "sector", "block", "colony", "town", "dha", "cantt", "saddar", "clifton", "gulshan", "johar", "model")):
        road_type = "urban_street"
    elif "rural" in matched_city.lower() or "highway" in matched_city.lower() or "northern" in matched_city.lower():
        road_type = "highway"
    else:
        road_type = "urban_street"

    return matched_city, road_type


def pick_best_cdn_url(photo: dict[str, Any]) -> str | None:
    """Uses KartaView CDN sharp large-thumbnail URL (fast, valid SSL, 1280x720 crisp resolution)."""
    for key in ("imageLthUrl", "imageProcUrl"):
        val = photo.get(key)
        if isinstance(val, str) and val.startswith("https://cdn.kartaview.org"):
            return val
    return None


def fetch_pakistan_sequences(session, max_pages: int, rate_limit: float, timeout: int) -> list[dict[str, Any]]:
    all_seqs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for page in range(1, max_pages + 1):
        try:
            resp = session.get(
                KARTAVIEW_SEQ_API,
                params={"countryCode": "PK", "page": page, "itemsPerPage": 100},
                timeout=timeout,
            )
            polite_sleep(rate_limit)
            if resp.status_code != 200:
                print(f"  [WARN] Sequence page {page} HTTP {resp.status_code}")
                break
            payload = resp.json()
        except Exception as e:
            print(f"  [WARN] Sequence page {page} error: {e}")
            break

        data = payload.get("result", {}).get("data", [])
        if not data:
            break
        added = 0
        for s in data:
            sid = str(s.get("id", ""))
            if not sid or sid in seen_ids:
                continue
            active = int(s.get("countActivePhotos") or 0)
            if active < 3:
                continue
            seen_ids.add(sid)
            all_seqs.append(s)
            added += 1
        has_more = payload.get("result", {}).get("hasMoreData", False)
        print(f"  [KartaView] Sequence page {page}: +{added} sequences (total {len(all_seqs)}, hasMore={has_more})")
        if not has_more:
            break
    return all_seqs


def fetch_sequence_photos(session, seq_id: str, rate_limit: float, timeout: int) -> list[dict[str, Any]]:
    url = f"{KARTAVIEW_SEQ_API}{seq_id}/photos"
    try:
        resp = session.get(url, timeout=timeout)
        polite_sleep(rate_limit)
        if resp.status_code != 200:
            return []
        return resp.json().get("result", {}).get("data", []) or []
    except Exception:
        return []


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect Pakistani road images from KartaView API 2.0.")
    parser.add_argument("--target", type=int, default=None, help="Target total KartaView images.")
    parser.add_argument("--max-seq-pages", type=int, default=8, help="Max sequence listing pages to query (100 seqs/page).")
    parser.add_argument("--max-per-seq", type=int, default=12, help="Max frames sampled per sequence for diversity.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    kv_cfg = cfg["scraping"]["kartaview"]
    user_agent = cfg["scraping"]["user_agent"]
    timeout = cfg["scraping"]["timeout_sec"]
    rate_limit = kv_cfg["rate_limit_sec"]
    target_total = args.target if args.target is not None else kv_cfg["target_images"]

    raw_dir = project_root / cfg["paths"]["raw_dir"] / "kartaview"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sources_csv = project_root / cfg["paths"]["sources_csv"]

    session = build_polite_session(
        user_agent=user_agent,
        max_retries=cfg["scraping"]["max_retries"],
        backoff_factor=cfg["scraping"]["backoff_factor"],
    )

    allowed, note = check_robots_allowed(KARTAVIEW_SEQ_API, user_agent, session)
    print(f"[KartaView] robots.txt check: {note}")
    if not allowed:
        print("[KartaView] Disallowed by robots.txt. Skipping.")
        return 0

    existing = load_existing_sources(sources_csv)
    already_kv = sum(1 for r in existing.values() if r.get("site") == "kartaview")
    print(f"[KartaView] Existing KartaView records: {already_kv} | Target: {target_total}")
    if already_kv >= target_total:
        print("[KartaView] Target already met.")
        return 0

    # Step 1: Discover Pakistani sequences
    seqs = fetch_pakistan_sequences(session, max_pages=args.max_seq_pages, rate_limit=rate_limit, timeout=timeout)
    if not seqs:
        print("[KartaView] No Pakistani sequences returned.")
        return 0

    # Group sequences by inferred city so we interleave across all Pakistani cities evenly
    by_city: dict[str, list[dict[str, Any]]] = {}
    for s in seqs:
        try:
            lat = float(s.get("currentLat")) if s.get("currentLat") else None
            lng = float(s.get("currentLng")) if s.get("currentLng") else None
        except ValueError:
            lat, lng = None, None
        city, rtype = infer_city_and_road_type(str(s.get("address") or ""), lat, lng)
        s["_city"] = city
        s["_road_type"] = rtype
        by_city.setdefault(city, []).append(s)

    print(f"[KartaView] Discovered {len(seqs)} Pakistani sequences across {len(by_city)} cities/regions:")
    for cname, slist in sorted(by_city.items(), key=lambda kv: len(kv[1]), reverse=True)[:15]:
        print(f"  - {cname}: {len(slist)} sequences")

    if args.dry_run:
        return 0

    # Sort newest sequences first within each city (recent 2020-2026 imagery is sharper and more reliable on CDN)
    for cname in by_city:
        by_city[cname].sort(key=lambda x: str(x.get("dateAdded") or ""), reverse=True)

    # Round-robin interleave sequences across cities for geographic diversity
    ordered_seqs: list[dict[str, Any]] = []
    city_names = sorted(by_city.keys(), key=lambda c: len(by_city[c]), reverse=True)
    idx = 0
    while len(ordered_seqs) < len(seqs):
        progressed = False
        for cn in city_names:
            if idx < len(by_city[cn]):
                ordered_seqs.append(by_city[cn][idx])
                progressed = True
        if not progressed:
            break
        idx += 1

    # Step 2: Iterate through sequences, stride-sample photos, download politely (bounded 4 workers)
    from concurrent.futures import ThreadPoolExecutor, as_completed

    need = target_total - already_kv
    downloaded = 0
    failed = 0
    seqs_used = 0
    batch_rows: list[dict[str, Any]] = []

    def _download_one(task: dict[str, Any]) -> dict[str, Any] | None:
        url = task["url"]
        out_path: Path = task["out_path"]
        try:
            resp = session.get(url, timeout=18)
            polite_sleep(rate_limit * 0.4)
            if resp.status_code != 200 or not resp.content:
                return None
            with Image.open(BytesIO(resp.content)) as im:
                im = im.convert("RGB")
                w, h = im.size
                if w < 320 or h < 240:
                    return None
                im.save(out_path, format="JPEG", quality=90)
            return {
                "image_id": task["image_id"],
                "local_path": out_path.relative_to(project_root).as_posix(),
                "source_url": url,
                "site": "kartaview",
                "licence": "CC-BY-SA-4.0 (KartaView)",
                "date_fetched": utc_now_iso(),
                "city": task["city"],
                "video_id": task["video_id"],
                "road_type": task["road_type"],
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
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        for s in ordered_seqs:
            if downloaded >= need:
                break
            sid = str(s["id"])
            city = s["_city"]
            road_type = s["_road_type"]
            photos = fetch_sequence_photos(session, sid, rate_limit=rate_limit * 0.6, timeout=timeout)
            if not photos:
                continue

            # Sort by sequenceIndex and stride evenly to minimize near-duplicates within a sequence
            photos.sort(key=lambda x: int(x.get("sequenceIndex") or 0))
            stride = max(2, len(photos) // args.max_per_seq) if len(photos) > args.max_per_seq else max(1, len(photos) // 4)
            sampled = photos[::stride][: args.max_per_seq]

            city_dir = raw_dir / city.replace(" ", "_")
            city_dir.mkdir(parents=True, exist_ok=True)
            tasks = []
            for p in sampled:
                if downloaded + len(tasks) >= need:
                    break
                pid = str(p.get("id", ""))
                if not pid:
                    continue
                img_id = make_image_id("kartaview", pid)
                if img_id in existing:
                    continue
                url = pick_best_cdn_url(p)
                if not url:
                    continue
                tasks.append(
                    {
                        "image_id": img_id,
                        "url": url,
                        "out_path": city_dir / f"{img_id}.jpg",
                        "city": city,
                        "video_id": f"kv_seq_{sid}",
                        "road_type": road_type,
                    }
                )

            if not tasks:
                continue

            got_here = 0
            futs = [pool.submit(_download_one, t) for t in tasks]
            for fut in as_completed(futs):
                row = fut.result()
                if row is not None:
                    existing[row["image_id"]] = row
                    batch_rows.append(row)
                    downloaded += 1
                    got_here += 1
                else:
                    failed += 1
            if got_here > 0:
                seqs_used += 1
            if len(batch_rows) >= 25:
                append_sources_rows(sources_csv, batch_rows)
                batch_rows.clear()
                print(f"  [KartaView] Downloaded {downloaded}/{need} across {seqs_used} sequences (failed={failed}, latest={city})")

    if batch_rows:
        append_sources_rows(sources_csv, batch_rows)
    print(f"[KartaView] Complete! Newly downloaded: {downloaded} across {seqs_used} sequences (failed={failed}, total={already_kv + downloaded})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
