"""
v2_02_expand_data.py
STEP 2 — IMPROVE DATA (Strictly additive/versioned in v2; NEVER overwrites v1 or touches val/test!):
  Part A: Collect ~1,000 additional Pakistani KartaView images (CC-BY-SA-4.0) strictly from
          sequences NOT present in val or test, rejecting cabin/non-dashcam frames, blur,
          darkness, and cross-split pHash duplicates (d <= 8) up front, with YuNet face + plate
          anonymization and full provenance appended to data/sources.csv (split='train_v2').
  Part B: Download a compact ~400-image South Asian ground-level dashcam subset (rdd_India,
          CC-BY-4.0, ~35 MB) from Hugging Face `0ceanya/CracksAndPotholes` strictly for the
          Step 2 public-dataset mixing ablation on train (logged in data/v2/external_sources.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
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

# Import helpers from v1 scripts cleanly
import importlib.util

def _load_mod(name: str, filename: str):
    sp = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / filename)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def hex_to_pm(h_str: str) -> np.ndarray:
    val = int(str(h_str), 16)
    return np.array([(val >> i) & 1 for i in range(64)], dtype=np.float32) * 2.0 - 1.0


def map_rdd_id_to_target(cls_id: int, xc: float, yc: float, w: float, h: float, cfg: dict) -> int | None:
    # 0ceanya/CracksAndPotholes data.yaml: 0=D00, 1=D10, 2=D20, 3=D40
    if cls_id in (0, 1, 2):
        return 2  # crack
    if cls_id == 3:
        rule = cfg["severe_pothole_rule"]
        area = w * h
        if area >= rule["min_rel_area"] or w >= rule["min_rel_width"] or (yc >= rule["foreground_y_min"] and area >= rule["foreground_rel_area"]):
            return 1  # severe_pothole
        return 0  # pothole
    return None


def collect_extra_pakistani_kartaview(project_root: Path, cfg: dict, target_new: int = 1000) -> dict[str, Any]:
    kv_mod = _load_mod("kv01", "01_collect_kartaview.py")
    clean_mod = _load_mod("cl05", "05_clean_and_dedup.py")
    priv_mod = _load_mod("pr06", "06_anonymize_privacy.py")
    diag_mod = _load_mod("dg01", "v2_01_diagnose_v1.py")

    sources_csv = project_root / cfg["paths"]["sources_csv"]
    raw_dir = project_root / "data" / "raw" / "kartaview_v2"
    clean_dir = project_root / "data" / "v2" / "pak_train_extra" / "images"
    raw_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    existing = load_existing_sources(sources_csv)
    already_v2 = sum(1 for r in existing.values() if r.get("split") == "train_v2" and r.get("status") == "usable")
    print(f"[v2 KartaView] Existing train_v2 usable images: {already_v2} | Target new: {target_new}")
    if already_v2 >= target_new:
        return {"already_met": True, "usable_added": already_v2}

    # Strictly forbid ANY sequence already assigned to val or test!
    forbidden_seqs = {r.get("video_id", "") for r in existing.values() if r.get("split") in ("val", "test") and r.get("video_id")}
    # Load existing pHashes for cross-split + global deduplication
    existing_hashes = [hex_to_pm(r["phash"]) for r in existing.values() if r.get("phash") and len(str(r["phash"])) == 16]
    hash_mat = np.vstack(existing_hashes) if existing_hashes else np.zeros((0, 64), dtype=np.float32)

    session = build_polite_session(cfg["scraping"]["user_agent"], max_retries=4, backoff_factor=1.0)
    allowed, note = check_robots_allowed(kv_mod.KARTAVIEW_SEQ_API, cfg["scraping"]["user_agent"], session)
    print(f"[v2 KartaView] robots.txt: {note}")
    if not allowed:
        return {"error": "disallowed_by_robots"}

    face_detector = priv_mod.load_yunet_detector(project_root, score_threshold=0.55)
    c_cfg = cfg["cleaning"]
    p_cfg = cfg["privacy"]
    rate_limit = cfg["scraping"]["kartaview"]["rate_limit_sec"]

    # Fetch all Pakistani sequences (up to 20 pages) and exclude val/test sequences + already heavily sampled v1 sequences
    v1_seq_counts: dict[str, int] = {}
    for r in existing.values():
        vid = r.get("video_id", "")
        if vid:
            v1_seq_counts[vid] = v1_seq_counts.get(vid, 0) + 1

    seqs = kv_mod.fetch_pakistan_sequences(session, max_pages=20, rate_limit=rate_limit, timeout=25)
    by_city: dict[str, list[dict[str, Any]]] = {}
    for s in seqs:
        sid = str(s["id"])
        seq_key = f"kv_seq_{sid}"
        if seq_key in forbidden_seqs:
            continue
        # Prefer brand-new sequences never used in v1!
        try:
            lat = float(s.get("currentLat")) if s.get("currentLat") else None
            lng = float(s.get("currentLng")) if s.get("currentLng") else None
        except ValueError:
            lat, lng = None, None
        city, rtype = kv_mod.infer_city_and_road_type(str(s.get("address") or ""), lat, lng)
        s["_city"] = city
        s["_road_type"] = rtype
        s["_used_before"] = v1_seq_counts.get(seq_key, 0)
        by_city.setdefault(city, []).append(s)

    # Sort each city: unused sequences first, then newest dateAdded
    for cname in by_city:
        by_city[cname].sort(key=lambda x: (x["_used_before"] > 0, "" if x.get("dateAdded") is None else str(x.get("dateAdded"))), reverse=False)
        unused = [x for x in by_city[cname] if x["_used_before"] == 0]
        used = [x for x in by_city[cname] if x["_used_before"] > 0]
        unused.sort(key=lambda x: str(x.get("dateAdded") or ""), reverse=True)
        used.sort(key=lambda x: str(x.get("dateAdded") or ""), reverse=True)
        by_city[cname] = unused + used

    # Prioritize underrepresented major cities (Lahore, Islamabad, Multan, Faisalabad, Karachi, Rawalpindi, Peshawar, etc.)
    priority_cities = [
        "Lahore", "Islamabad", "Multan", "Faisalabad", "Rawalpindi", "Karachi", "Peshawar",
        "Quetta", "Sukkur", "Bahawalpur", "Swat", "Abbottabad", "Murree", "Gilgit", "Hyderabad",
    ]
    city_order = [c for c in priority_cities if c in by_city] + [c for c in sorted(by_city.keys()) if c not in priority_cities]

    ordered_seqs: list[dict[str, Any]] = []
    idx = 0
    while len(ordered_seqs) < sum(len(v) for v in by_city.values()):
        progressed = False
        for cn in city_order:
            if idx < len(by_city[cn]):
                ordered_seqs.append(by_city[cn][idx])
                progressed = True
        if not progressed:
            break
        idx += 1

    print(f"[v2 KartaView] Eligible non-val/test Pakistani sequences: {len(ordered_seqs)} across {len(by_city)} cities")

    need = target_new - already_v2
    accepted = 0
    rejected_stats = {"download_fail": 0, "blur": 0, "exposure": 0, "non_road": 0, "cabin": 0, "duplicate": 0}
    faces_blurred = 0
    plates_blurred = 0
    new_hashes_list: list[np.ndarray] = []
    batch_rows: list[dict[str, Any]] = []

    def _fetch_bytes(url: str) -> bytes | None:
        try:
            r = session.get(url, timeout=18)
            polite_sleep(rate_limit * 0.35)
            if r.status_code == 200 and r.content:
                return r.content
        except Exception:
            pass
        return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        for s in ordered_seqs:
            if accepted >= need:
                break
            sid = str(s["id"])
            seq_key = f"kv_seq_{sid}"
            if seq_key in forbidden_seqs:
                continue
            city = s["_city"]
            road_type = s["_road_type"]
            photos = kv_mod.fetch_sequence_photos(session, sid, rate_limit=rate_limit * 0.5, timeout=22)
            if not photos:
                continue
            photos.sort(key=lambda x: int(x.get("sequenceIndex") or 0))
            max_take = 10
            stride = max(3, len(photos) // max_take) if len(photos) > max_take else max(1, len(photos) // 3)
            sampled = photos[::stride][:max_take]

            tasks = []
            for p in sampled:
                pid = str(p.get("id", ""))
                if not pid:
                    continue
                img_id = make_image_id("kartaview", pid)
                if img_id in existing:
                    continue
                url = kv_mod.pick_best_cdn_url(p)
                if not url:
                    continue
                tasks.append((img_id, url))
            if not tasks:
                continue

            futs = {pool.submit(_fetch_bytes, url): (img_id, url) for img_id, url in tasks}
            for fut in as_completed(futs):
                if accepted >= need:
                    break
                img_id, url = futs[fut]
                raw_bytes = fut.result()
                if raw_bytes is None:
                    rejected_stats["download_fail"] += 1
                    continue
                try:
                    with Image.open(BytesIO(raw_bytes)) as pil_im:
                        pil_rgb = pil_im.convert("RGB")
                        w, h = pil_rgb.size
                    if w < c_cfg["min_width"] or h < c_cfg["min_height"]:
                        continue
                    bgr = cv2.cvtColor(np.array(pil_rgb), cv2.COLOR_RGB2BGR)
                except Exception:
                    rejected_stats["download_fail"] += 1
                    continue

                # Quality + cabin filter UP FRONT
                scale = 640.0 / max(w, h)
                resized = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                mean_b = float(np.mean(gray))
                if mean_b < c_cfg["min_mean_brightness"] or mean_b > c_cfg["max_mean_brightness"]:
                    rejected_stats["exposure"] += 1
                    continue
                if lap_var < c_cfg["min_laplacian_var"]:
                    rejected_stats["blur"] += 1
                    continue
                rscore, _ = clean_mod.compute_road_scene_score(resized)
                if rscore < c_cfg["min_road_score"]:
                    rejected_stats["non_road"] += 1
                    continue
                is_cab, _ = diag_mod.detect_cabin_or_nondashcam(resized)
                if is_cab:
                    rejected_stats["cabin"] += 1
                    continue

                # 64-bit pHash check against ALL existing train/val/test + newly accepted v2 images (Hamming <= 8)
                ph = imagehash.phash(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)), hash_size=8)
                ph_str = str(ph)
                ph_pm = hex_to_pm(ph_str)
                is_dup = False
                if len(hash_mat) > 0:
                    d_exist = np.rint((64.0 - (hash_mat @ ph_pm)) * 0.5)
                    if float(d_exist.min()) <= c_cfg["phash_hamming_threshold"]:
                        is_dup = True
                if not is_dup and new_hashes_list:
                    d_new = np.rint((64.0 - (np.vstack(new_hashes_list) @ ph_pm)) * 0.5)
                    if float(d_new.min()) <= c_cfg["phash_hamming_threshold"]:
                        is_dup = True
                if is_dup:
                    rejected_stats["duplicate"] += 1
                    continue

                # Privacy blur (YuNet faces + Pakistani license plates)
                f_boxes = priv_mod.detect_faces_yunet(face_detector, bgr)
                p_boxes = priv_mod.detect_pakistani_plate_contours(bgr)
                for fb in f_boxes:
                    priv_mod.blur_region(bgr, fb, p_cfg["box_pad_ratio"], p_cfg["blur_kernel_size"])
                for pb in p_boxes:
                    priv_mod.blur_region(bgr, pb, p_cfg["box_pad_ratio"], p_cfg["blur_kernel_size"])
                faces_blurred += len(f_boxes)
                plates_blurred += len(p_boxes)

                # Save raw & cleaned anonymized image
                city_raw_dir = raw_dir / city.replace(" ", "_")
                city_raw_dir.mkdir(parents=True, exist_ok=True)
                raw_out = city_raw_dir / f"{img_id}.jpg"
                pil_rgb.save(raw_out, format="JPEG", quality=90)

                clean_out = clean_dir / f"{img_id}.jpg"
                cv2.imwrite(str(clean_out), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

                lighting, weather = clean_mod.classify_conditions(resized)
                row = {
                    "image_id": img_id,
                    "local_path": raw_out.relative_to(project_root).as_posix(),
                    "source_url": url,
                    "site": "kartaview_v2",
                    "licence": "CC-BY-SA-4.0 (KartaView)",
                    "date_fetched": utc_now_iso(),
                    "city": city,
                    "video_id": seq_key,
                    "road_type": road_type,
                    "lighting": lighting,
                    "weather": weather,
                    "orig_width": w,
                    "orig_height": h,
                    "status": "usable",
                    "reject_reason": "",
                    "phash": ph_str,
                    "dup_group_id": "",
                    "split": "train_v2",
                }
                existing[img_id] = row
                batch_rows.append(row)
                new_hashes_list.append(ph_pm)
                accepted += 1

                if len(batch_rows) >= 25:
                    append_sources_rows(sources_csv, batch_rows)
                    batch_rows.clear()
                    print(f"  [v2 KartaView] Accepted {accepted}/{need} clean/anonymized Pakistani images (latest={city}, rej={rejected_stats})")

    if batch_rows:
        append_sources_rows(sources_csv, batch_rows)

    return {
        "usable_added": already_v2 + accepted,
        "newly_accepted": accepted,
        "rejected_stats": rejected_stats,
        "faces_blurred": faces_blurred,
        "plates_blurred": plates_blurred,
    }


def collect_rdd_india_mixing_subset(project_root: Path, cfg: dict, target_count: int = 400) -> dict[str, Any]:
    """
    Downloads a compact ~400-image ground-level South Asian (rdd_India) subset from
    Hugging Face `0ceanya/CracksAndPotholes` (CC-BY-4.0), prioritizing D40 potholes &
    severe_potholes plus cracks, strictly for Step 2 public-dataset train mixing ablation.
    """
    ext_dir = project_root / "data" / "v2" / "external_rdd_india"
    img_out = ext_dir / "images"
    lbl_out = ext_dir / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    ext_csv = project_root / "data" / "v2" / "external_sources.csv"

    existing_imgs = list(img_out.glob("*.jpg"))
    if len(existing_imgs) >= target_count:
        print(f"[v2 External RDD-India] Already have {len(existing_imgs)} images; skipping download.")
        return {"count": len(existing_imgs), "already_met": True}

    session = build_polite_session(cfg["scraping"]["user_agent"], max_retries=4, backoff_factor=1.0)
    repo = "0ceanya/CracksAndPotholes"
    print(f"[v2 External RDD-India] Listing ground-level rdd_India files from HF {repo} (CC-BY-4.0)...")
    sibs = session.get(f"https://huggingface.co/api/datasets/{repo}", timeout=30).json().get("siblings", [])
    india_imgs = [
        x["rfilename"] for x in sibs
        if x["rfilename"].startswith("images/train/")
        and "india" in x["rfilename"].lower()
        and "drone" not in x["rfilename"].lower()
    ]
    print(f"  -> Found {len(india_imgs)} rdd_India train images")

    # Deterministically shuffle and inspect ~750 label files (~100B each) to select pothole-rich + crack-rich mix
    rng = random.Random(42)
    rng.shuffle(india_imgs)
    probe_pool = india_imgs[:850]

    def _fetch_label(img_rel: str) -> tuple[str, list[tuple[int, float, float, float, float]]] | None:
        lbl_rel = img_rel.replace("images/train/", "labels/train/").rsplit(".", 1)[0] + ".txt"
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{lbl_rel}"
        try:
            r = session.get(url, timeout=15)
            if r.status_code != 200:
                return None
            boxes = []
            for ln in r.text.strip().splitlines():
                parts = ln.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
                mapped = map_rdd_id_to_target(cid, xc, yc, w, h, cfg)
                if mapped is not None:
                    boxes.append((mapped, xc, yc, w, h))
            return (img_rel, boxes)
        except Exception:
            return None

    print(f"[v2 External RDD-India] Scanning {len(probe_pool)} tiny label files to prioritize potholes & severe_potholes...")
    pothole_rich = []
    crack_only = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_fetch_label, p) for p in probe_pool]
        for fut in as_completed(futs):
            res = fut.result()
            if res is None:
                continue
            img_rel, boxes = res
            if not boxes:
                continue
            has_pot = any(b[0] in (0, 1) for b in boxes)
            if has_pot:
                pothole_rich.append((img_rel, boxes))
            else:
                crack_only.append((img_rel, boxes))

    print(f"  -> Label scan found: {len(pothole_rich)} pothole/severe_pothole images, {len(crack_only)} crack-only images")
    # Take up to 260 pothole-rich + fill rest up to target_count with crack-only
    selected = pothole_rich[: min(260, len(pothole_rich))] + crack_only[: max(0, target_count - min(260, len(pothole_rich)))]
    selected = selected[:target_count]

    cls_counts = {0: 0, 1: 0, 2: 0}
    csv_rows = []
    downloaded = 0

    def _download_img(item: tuple[str, list[tuple[int, float, float, float, float]]]):
        img_rel, boxes = item
        stem = Path(img_rel).stem
        out_jpg = img_out / f"ext_{stem}.jpg"
        out_txt = lbl_out / f"ext_{stem}.txt"
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{img_rel}"
        try:
            r = session.get(url, timeout=25)
            if r.status_code != 200 or not r.content:
                return None
            with Image.open(BytesIO(r.content)) as im:
                im = im.convert("RGB")
                w, h = im.size
                im.save(out_jpg, format="JPEG", quality=90)
            lines = [f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for c, xc, yc, bw, bh in boxes]
            out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return (stem, url, out_jpg, boxes, w, h)
        except Exception:
            return None

    print(f"[v2 External RDD-India] Downloading {len(selected)} selected ground-level images (~35 MB)...")
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_download_img, item) for item in selected]
        for fut in as_completed(futs):
            res = fut.result()
            if res is None:
                continue
            stem, url, out_jpg, boxes, w, h = res
            downloaded += 1
            for b in boxes:
                cls_counts[b[0]] += 1
            csv_rows.append(
                {
                    "image_id": f"ext_{stem}",
                    "local_path": out_jpg.relative_to(project_root).as_posix(),
                    "source_url": url,
                    "site": f"huggingface:{repo}",
                    "licence": "CC-BY-4.0 (RDD2022 India via 0ceanya/CracksAndPotholes)",
                    "date_fetched": utc_now_iso(),
                    "region": "India_SouthAsia_GroundLevel",
                    "orig_width": w,
                    "orig_height": h,
                    "num_boxes": len(boxes),
                }
            )
            if downloaded % 50 == 0:
                print(f"  [v2 External RDD-India] Downloaded {downloaded}/{len(selected)} (boxes: P={cls_counts[0]}, S={cls_counts[1]}, C={cls_counts[2]})")

    with open(ext_csv, "w", encoding="utf-8", newline="") as f:
        fields = ["image_id", "local_path", "source_url", "site", "licence", "date_fetched", "region", "orig_width", "orig_height", "num_boxes"]
        w_csv = csv.DictWriter(f, fieldnames=fields)
        w_csv.writeheader()
        w_csv.writerows(csv_rows)

    return {
        "count": downloaded,
        "class_counts": {"pothole": cls_counts[0], "severe_pothole": cls_counts[1], "crack": cls_counts[2]},
        "licence": "CC-BY-4.0",
        "source": repo,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 2: Expand Pakistani KartaView train set and download compact RDD-India mixing subset.")
    parser.add_argument("--pak-target", type=int, default=1000)
    parser.add_argument("--ext-target", type=int, default=400)
    parser.add_argument("--skip-pak", action="store_true")
    parser.add_argument("--skip-ext", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    out_dir = project_root / "results" / "v2" / "step2_data"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    if not args.skip_ext:
        summary["external_rdd_india"] = collect_rdd_india_mixing_subset(project_root, cfg, target_count=args.ext_target)
    if not args.skip_pak:
        summary["extra_pakistani_kartaview"] = collect_extra_pakistani_kartaview(project_root, cfg, target_new=args.pak_target)

    (out_dir / "data_expansion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STEP 2 DATA EXPANSION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
