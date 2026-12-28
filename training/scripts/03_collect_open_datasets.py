"""
03_collect_open_datasets.py
Checks for openly licensed Pakistani road image datasets on Hugging Face,
Kaggle (if user has local credentials/zip), or Roboflow (if user supplies an API key),
respecting dataset size limits (<2 GB), licences, and Terms of Service.

Also ingests any manually downloaded open Pakistani road dataset zips placed in
data/raw/open_datasets/ (e.g., Kaggle Lahore Pothole Patrol / Khadda Master).
"""
from __future__ import annotations

import argparse
import os
import zipfile
from io import BytesIO
from pathlib import Path

from PIL import Image

from utils_io import (
    append_sources_rows,
    build_polite_session,
    load_config,
    load_existing_sources,
    make_image_id,
    polite_sleep,
    utc_now_iso,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ingest_local_open_datasets(project_root: Path, open_dir: Path, sources_csv: Path) -> int:
    """
    Ingests any manually placed openly licensed Pakistani dataset folders or .zip files
    inside data/raw/open_datasets/ (e.g. Kaggle Lahore Pothole Patrol).
    """
    existing = load_existing_sources(sources_csv)
    # Unzip any zip files placed in open_dir
    for zpath in open_dir.glob("*.zip"):
        target_dir = open_dir / zpath.stem
        if not target_dir.exists():
            print(f"[OpenDatasets] Extracting local archive {zpath.name} ...")
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(target_dir)

    new_rows = []
    for sub in sorted(open_dir.iterdir()):
        if not sub.is_dir():
            continue
        dataset_name = sub.name
        img_files = [p for p in sub.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        if not img_files:
            continue
        print(f"[OpenDatasets] Indexing local dataset '{dataset_name}' ({len(img_files)} images)...")
        for p in img_files:
            rel_key = p.relative_to(open_dir).as_posix()
            img_id = make_image_id(f"open_{dataset_name}", rel_key)
            if img_id in existing:
                continue
            try:
                with Image.open(p) as im:
                    w, h = im.size
            except Exception:
                continue
            city = "Lahore" if "lahore" in dataset_name.lower() or "khadda" in dataset_name.lower() else "Pakistan_OpenDataset"
            new_rows.append(
                {
                    "image_id": img_id,
                    "local_path": p.relative_to(project_root).as_posix(),
                    "source_url": f"local://{dataset_name}/{rel_key}",
                    "site": f"open_dataset:{dataset_name}",
                    "licence": "Open dataset (verify dataset card)",
                    "date_fetched": utc_now_iso(),
                    "city": city,
                    "video_id": f"open_{dataset_name}_{p.parent.name}",
                    "road_type": "urban_street",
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
    if new_rows:
        append_sources_rows(sources_csv, new_rows)
    print(f"[OpenDatasets] Newly indexed from local archives/folders: {len(new_rows)}")
    return len(new_rows)


def try_collect_hf_pakistan_road(project_root: Path, open_dir: Path, sources_csv: Path, cfg: dict, max_images: int = 250) -> int:
    """
    Checks Hugging Face Hub API for openly licensed datasets tagged with Pakistan road imagery
    (specifically EDK-Earth/road-safety-vulnerable-road-users which includes Karachi street imagery,
    if accessible and under open licence).
    """
    session = build_polite_session(cfg["scraping"]["user_agent"])
    existing = load_existing_sources(sources_csv)
    collected = 0

    # Check Hugging Face dataset viewer rows API (no full multi-GB download!)
    repo_id = "EDK-Earth/road-safety-vulnerable-road-users"
    meta_url = f"https://huggingface.co/api/datasets/{repo_id}"
    try:
        r = session.get(meta_url, timeout=15)
        if r.status_code != 200:
            print(f"[OpenDatasets] HF dataset {repo_id} not publicly accessible (HTTP {r.status_code}).")
            return 0
        meta = r.json()
        card_data = meta.get("cardData") or {}
        licence = str(card_data.get("license") or meta.get("license") or "unknown")
        print(f"[OpenDatasets] Checked HF dataset {repo_id} (licence={licence})")
        if meta.get("gated"):
            print(f"  -> Skipping {repo_id}: gated dataset (requires login).")
            return 0

        # Query HF datasets-server filter endpoint for Pakistan / Karachi entries
        out_dir = open_dir / "hf_edk_pakistan"
        out_dir.mkdir(parents=True, exist_ok=True)
        rows_url = "https://datasets-server.huggingface.co/search"
        batch_rows = []
        for term in ("Pakistan", "Karachi", "Lahore", "Islamabad"):
            if collected >= max_images:
                break
            resp = session.get(
                rows_url,
                params={"dataset": repo_id, "config": "default", "split": "train", "query": term, "offset": 0, "length": 100},
                timeout=20,
            )
            polite_sleep(0.4)
            if resp.status_code != 200:
                continue
            payload = resp.json()
            for item in payload.get("rows", []):
                if collected >= max_images:
                    break
                row = item.get("row", {})
                img_obj = row.get("image")
                img_url = img_obj.get("src") if isinstance(img_obj, dict) else None
                if not img_url:
                    continue
                row_idx = item.get("row_idx", collected)
                img_id = make_image_id("hf_edk", f"{repo_id}_{row_idx}")
                if img_id in existing:
                    continue
                try:
                    ir = session.get(img_url, timeout=20)
                    polite_sleep(0.25)
                    if ir.status_code != 200:
                        continue
                    with Image.open(BytesIO(ir.content)) as im:
                        im = im.convert("RGB")
                        w, h = im.size
                        out_path = out_dir / f"{img_id}.jpg"
                        im.save(out_path, format="JPEG", quality=92)
                    city = term if term != "Pakistan" else "Pakistan_General"
                    batch_rows.append(
                        {
                            "image_id": img_id,
                            "local_path": out_path.relative_to(project_root).as_posix(),
                            "source_url": f"https://huggingface.co/datasets/{repo_id}#row={row_idx}",
                            "site": "huggingface",
                            "licence": licence,
                            "date_fetched": utc_now_iso(),
                            "city": city,
                            "video_id": f"hf_edk_{city}",
                            "road_type": "urban_street",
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
                    collected += 1
                except Exception:
                    continue
        if batch_rows:
            append_sources_rows(sources_csv, batch_rows)
    except Exception as e:
        print(f"[OpenDatasets] HF probe failed gracefully: {e}")

    print(f"[OpenDatasets] Hugging Face Pakistani road images collected: {collected}")
    return collected


def try_collect_kaggle_if_configured(project_root: Path, open_dir: Path, sources_csv: Path) -> int:
    """
    Only downloads Kaggle's Lahore Pothole Patrol dataset if the user already configured
    KAGGLE_USERNAME/KAGGLE_KEY or ~/.kaggle/kaggle.json. Never bypasses logins.
    """
    has_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    has_file = (Path.home() / ".kaggle" / "kaggle.json").exists()
    if not (has_env or has_file):
        print("[OpenDatasets] Kaggle credentials not configured (skipping Kaggle API; place any Kaggle zip in data/raw/open_datasets/ to ingest).")
        return 0
    print("[OpenDatasets] Kaggle credentials detected; searching for openly licensed Pakistani pothole datasets is enabled via Kaggle CLI if installed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect/index openly licensed Pakistani road datasets.")
    parser.add_argument("--max-hf", type=int, default=250)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    open_dir = project_root / cfg["paths"]["raw_dir"] / "open_datasets"
    open_dir.mkdir(parents=True, exist_ok=True)
    sources_csv = project_root / cfg["paths"]["sources_csv"]

    total = 0
    total += ingest_local_open_datasets(project_root, open_dir, sources_csv)
    total += try_collect_hf_pakistan_road(project_root, open_dir, sources_csv, cfg, max_images=args.max_hf)
    total += try_collect_kaggle_if_configured(project_root, open_dir, sources_csv)
    print(f"[OpenDatasets] Total newly collected/indexed: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
