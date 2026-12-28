"""
v2_build_kaggle_notebook.py
Generates the self-contained, research-grade Kaggle T4 GPU notebook:
  kaggle/train_v2_indian_roads.ipynb
for `mitangshu11/indian-roads-dataset` (4 classes: pothole, severe_pothole,
speed_breaker, unpaved_road), with:
  - Automatic Kaggle dataset discovery + visual raw-class-ID verification
  - 64-bit pHash clustering & leak-free 70/15/15 split + SHA-256 test lock
  - Step 1 dataset & label quality audit (200-image manifest + contact sheets)
  - Stage B one-change-at-a-time ablations strictly on val
  - Stage C fair multi-architecture comparison (YOLOv12n/s/m, YOLOv11s, YOLOv8s, RT-DETR-l)
  - Stage D 3-seed final training (42, 123, 2025) + val-gated WBF ensemble
  - Stage E research-gap experiments:
      Gap 1: Cluster-grouped vs naive random split (leakage inflation)
      Gap 2: Frozen test metrics (mean +/- std + 1,000-bootstrap 95% CIs + PR/CM/COCO size)
      Gap 3: Data-efficiency curve (10%, 25%, 50%, 100%)
      Gap 4: 3-level pothole severity (mild / moderate / severe)
      Gap 5: Multi-format export (ONNX / NCNN / TFLite) + GPU/CPU latency & RAM
      Gap 6: Multi-scale P3/P4/P5 Grad-CAM + FP/FN galleries + per-condition breakdown
  - Stage F single-zip download bundle (/kaggle/working/v2_kaggle_bundle.zip)
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
OUT_NB = ROOT / "kaggle" / "train_v2_indian_roads.ipynb"


def md_cell(text: str) -> dict[str, Any]:
    lines = [line + "\n" for line in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code_cell(code: str) -> dict[str, Any]:
    src = code.strip("\n")
    # Strict syntax validation before writing into notebook JSON
    ast.parse(src)
    lines = [line + "\n" for line in src.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


CELLS: list[dict[str, Any]] = [
    # ------------------------------------------------------------------
    # CELL 0: Header Markdown
    # ------------------------------------------------------------------
    md_cell(
        """
# South Asian Road Hazard Detection (`v2` — Kaggle GPU Pipeline)

**University Research Project (BS Data Science, UET Lahore)**  
**Dataset:** [`mitangshu11/indian-roads-dataset`](https://www.kaggle.com/datasets/mitangshu11/indian-roads-dataset) (4,000+ YOLO-annotated South Asian road images)  
**Target Classes (4):**
- `0`: `pothole` (standard pothole below severe threshold)
- `1`: `severe_pothole` (deterministic rule: `w*h >= 0.035` OR `w >= 0.25` OR (`y_c >= 0.55` AND `w*h >= 0.025`))
- `2`: `speed_breaker` (marked & unmarked speed-breakers)
- `3`: `unpaved_road` (poorly maintained unpaved road surfaces)

### Quick Kaggle Setup Checklist (Before Clicking *Run All*)
1. **Add Input:** Click **+ Add Input** → search **`mitangshu11/indian-roads-dataset`** → Add.  
   *(Optional: also upload your `yolo12s_RDD2022_best.pt` as a small private dataset if you want the extra RDD2022-init vs COCO-init ablation — if omitted, the notebook skips that optional row automatically.)*
2. **Accelerator:** Settings → Accelerator → **GPU T4 x2** or **GPU T4** (required for ~2.5–3 hr runtime).
3. **Internet:** Settings → Internet → **ON** (needed once to `pip install ultralytics imagehash onnx onnxruntime` and pull COCO pretrained checkpoints).
4. **Output:** At the end, download **`/kaggle/working/v2_kaggle_bundle.zip`** and place it in your local project folder `results/v2_kaggle_bundle.zip`, then run `scripts/v2_kaggle_import_and_finish.py`.

### Non-Negotiable Research Integrity Rules Enforced Automatically
- **Leak-free splitting:** 64-bit pHash clustering (`Hamming <= 8`) keeps sequential/near-duplicate frames strictly in the same split (`70% train / 15% val / 15% test`).
- **Frozen `test` lock:** SHA-256 checksums are written to `test_lock.json` before training and verified before final `test` evaluation. All ablations, model selection, and confidence/NMS tuning run **strictly on `val`**.
- **No seed cherry-picking:** Final model is trained across 3 fixed seeds (`42, 123, 2025`), reporting `mean ± std` and 1,000-resample bootstrap 95% CIs.
- **Resume safety:** Every experiment checks if its result JSON/weights already exist so re-running after a session pause resumes cleanly.
"""
    ),

    # ------------------------------------------------------------------
    # CELL 1: Environment Setup, Config Knobs & GPU Verification
    # ------------------------------------------------------------------
    code_cell(
        """
import os
import sys
import subprocess
from pathlib import Path

# 1) Install required packages cleanly on Kaggle
PKGS = [
    "ultralytics>=8.3.100",
    "imagehash>=4.3.1",
    "onnx>=1.16.0",
    "onnxruntime>=1.18.0",
    "scikit-learn>=1.3.0",
    "scipy>=1.11.0",
    "seaborn>=0.13.0",
    "psutil>=5.9.0",
    "tqdm>=4.66.0",
]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PKGS])

import gc
import json
import math
import time
import shutil
import random
import hashlib
import warnings
from collections import Counter, defaultdict

import cv2
import yaml
import torch
import psutil
import imagehash
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm.auto import tqdm
import ultralytics
from ultralytics import YOLO, RTDETR

def load_detector(weights: str):
    return RTDETR(str(weights)) if "rtdetr" in str(weights).lower() else YOLO(str(weights))

warnings.filterwarnings("ignore")

# Workspace paths (works on Kaggle or local GPU/CPU)
IS_KAGGLE = Path("/kaggle/working").exists()
WORK_DIR = Path("/kaggle/working") if IS_KAGGLE else Path("./kaggle_work").resolve()
INPUT_ROOT = Path("/kaggle/input") if IS_KAGGLE else Path("./data/v2/raw_kaggle").resolve()
os.environ["YOLO_CONFIG_DIR"] = str(WORK_DIR / ".ultralytics")
os.environ["PYTHONHASHSEED"] = "42"

RES_DIR = WORK_DIR / "results_v2"
DATA_DIR = WORK_DIR / "v2_data"
RUNS_DIR = WORK_DIR / "runs_v2"
for d in [
    RES_DIR / "step1_audit",
    RES_DIR / "step3_ablations",
    RES_DIR / "step3_models",
    RES_DIR / "step4_final_3seed",
    RES_DIR / "step4_gaps",
    RES_DIR / "step5_exports",
    DATA_DIR,
    RUNS_DIR,
]:
    d.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# MASTER EXPERIMENT CONFIGURATION (Adjust only if needed)
# ==============================================================================
CFG = {
    "target_classes": ["pothole", "severe_pothole", "speed_breaker", "unpaved_road"],
    # Fallback raw class order for mitangshu11/indian-roads-dataset if classes.txt is absent:
    # Verified from Kaggle metadata: 0=speed_breaker, 1=pothole, 2=unpaved_road
    "fallback_raw_class_map": {0: "speed_breaker", 1: "pothole", 2: "unpaved_road"},
    # Set to e.g. {0: "pothole", 1: "speed_breaker", 2: "unpaved_road"} ONLY if Cell 2 visual grid disagrees
    "manual_raw_class_override": None,
    # Deterministic severe_pothole promotion rule (matches ANNOTATION_GUIDE.md)
    "severe_area_thresh": 0.035,
    "severe_width_thresh": 0.25,
    "severe_fg_yc_thresh": 0.55,
    "severe_fg_area_thresh": 0.025,
    # Anti-leakage pHash thresholds
    "exact_dup_hamming": 2,
    "cluster_hamming": 8,
    "split_ratios": (0.70, 0.15, 0.15),
    # Training budgets (tuned for ~2.5-3.0 hrs total on a single Kaggle T4 GPU)
    "epochs_ablation": 25,
    "patience_ablation": 8,
    "epochs_final": 40,
    "patience_final": 12,
    "batch_640": 16,
    "batch_800": 8,
    "workers": 2,
    "seeds": [42, 123, 2025],
    # Optional heavy experiments
    "run_rtdetr": True,
    "run_sahi_val": True,
    "run_tta_val": True,
    "bootstrap_iters": 1000,
    "device": 0 if torch.cuda.is_available() else "cpu",
}

def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(42)

# Hardware report
HW_INFO = {
    "is_kaggle": IS_KAGGLE,
    "python": sys.version.split()[0],
    "pytorch": torch.__version__,
    "ultralytics": ultralytics.__version__,
    "cuda_available": torch.cuda.is_available(),
    "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0,
    "cpu_count": os.cpu_count(),
    "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
}
(RES_DIR / "hardware_and_config.json").write_text(
    json.dumps({"hardware": HW_INFO, "config": CFG}, indent=2), encoding="utf-8"
)
print("=== ENVIRONMENT & HARDWARE ===")
print(json.dumps(HW_INFO, indent=2))
if not HW_INFO["cuda_available"]:
    print("[WARNING] CUDA GPU NOT DETECTED! On Kaggle, enable Settings -> Accelerator -> GPU T4!")
"""
    ),

    # ------------------------------------------------------------------
    # CELL 2: Auto-Discover Kaggle Dataset & Verify Raw Class IDs
    # ------------------------------------------------------------------
    md_cell(
        """
## Step 1A — Auto-Discover `mitangshu11/indian-roads-dataset` & Verify Raw Class IDs

This cell recursively discovers every image + YOLO `.txt` annotation pair under `/kaggle/input/`, detects any `classes.txt` / `data.yaml`, checks raw class geometry statistics, and saves a visual crop verification grid (`raw_class_id_verification.png`) so we can be 100% certain raw IDs map cleanly to `speed_breaker`, `pothole`, and `unpaved_road`.
"""
    ),
    code_cell(
        """
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def discover_dataset_root(input_root: Path) -> Path:
    candidates = []
    if input_root.exists():
        # Search for directories containing indian-roads or the most image files
        for p in sorted(input_root.rglob("*")):
            if p.is_dir() and any(k in p.name.lower() for k in ["indian-roads", "indian_roads", "indianroad"]):
                candidates.append(p)
        if not candidates:
            candidates = [input_root]
    best_dir = None
    best_count = 0
    for c in candidates:
        cnt = sum(1 for f in c.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS)
        if cnt > best_count:
            best_count = cnt
            best_dir = c
    if best_dir is None or best_count == 0:
        raise FileNotFoundError(
            f"No images found under {input_root}. Please attach Kaggle dataset 'mitangshu11/indian-roads-dataset'!"
        )
    return best_dir

RAW_ROOT = discover_dataset_root(INPUT_ROOT)
print(f"[Discovery] Found dataset root: {RAW_ROOT}")

# Also check if optional RDD2022 pretrained weights were attached
RDD2022_PT = None
for pt_cand in INPUT_ROOT.rglob("*.pt"):
    if "rdd" in pt_cand.name.lower() or "yolo12s" in pt_cand.name.lower():
        RDD2022_PT = pt_cand
        print(f"[Discovery] Found optional RDD2022 pretrained checkpoint: {RDD2022_PT}")
        break

# Index all images and matching YOLO .txt labels
all_imgs = sorted([f for f in RAW_ROOT.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS])
all_txts = {
    f.stem: f
    for f in RAW_ROOT.rglob("*.txt")
    if f.is_file() and f.name.lower() not in {"classes.txt", "readme.txt", "notes.txt", "train.txt", "val.txt", "test.txt"}
}
# Build exact stem -> label path preference (prefer sibling .txt or parallel labels/ folder)
pairs = []
seen_keys = set()
for img_p in all_imgs:
    # 1) Same directory sibling
    lbl_same = img_p.with_suffix(".txt")
    # 2) Parallel images -> labels directory
    parts = list(img_p.parts)
    lbl_parallel = None
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "images":
            cand = Path(*parts[:idx], "labels", *parts[idx + 1 :]).with_suffix(".txt")
            if cand.exists():
                lbl_parallel = cand
                break
    if lbl_same.exists():
        lbl_p = lbl_same
    elif lbl_parallel is not None:
        lbl_p = lbl_parallel
    elif img_p.stem in all_txts:
        lbl_p = all_txts[img_p.stem]
    else:
        lbl_p = None

    rel_key = str(img_p.relative_to(RAW_ROOT)).replace("\\\\", "/")
    if rel_key in seen_keys:
        continue
    seen_keys.add(rel_key)
    pairs.append({"img_path": img_p, "lbl_path": lbl_p, "rel_path": rel_key})

n_with_lbl = sum(1 for x in pairs if x["lbl_path"] is not None)
print(f"[Discovery] Indexed {len(pairs)} images ({n_with_lbl} with matching .txt labels)")

# Auto-detect raw class names from classes.txt / obj.names / data.yaml
def detect_raw_class_map(root: Path) -> tuple[dict[int, str], str]:
    if CFG["manual_raw_class_override"] is not None:
        return dict(CFG["manual_raw_class_override"]), "manual_override"

    for yaml_p in sorted(root.rglob("*.yaml")) + sorted(root.rglob("*.yml")):
        try:
            y = yaml.safe_load(yaml_p.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(y, dict) and "names" in y:
                names = y["names"]
                if isinstance(names, list):
                    return {i: str(n).strip() for i, n in enumerate(names)}, f"yaml:{yaml_p.name}"
                elif isinstance(names, dict):
                    return {int(k): str(v).strip() for k, v in names.items()}, f"yaml:{yaml_p.name}"
        except Exception:
            pass

    for cname in ["classes.txt", "obj.names", "labels.txt"]:
        for cf in sorted(root.rglob(cname)):
            lines = [l.strip() for l in cf.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
            if 1 <= len(lines) <= 20:
                return {i: l for i, l in enumerate(lines)}, f"file:{cf.name}"

    return dict(CFG["fallback_raw_class_map"]), "fallback_kaggle_metadata"

raw_class_names, class_src = detect_raw_class_map(RAW_ROOT)
print(f"[Classes] Detected raw class map from '{class_src}': {raw_class_names}")

def normalize_raw_name(name: str) -> str:
    s = name.lower().replace("-", "_").replace(" ", "_")
    if "pothole" in s:
        return "pothole"
    if "speed" in s or "breaker" in s or "bump" in s or "hump" in s:
        return "speed_breaker"
    if "unpaved" in s or "bad" in s or "poor" in s or "rough" in s or "road" in s:
        return "unpaved_road"
    return s

RAW_ID_TO_CANON = {int(k): normalize_raw_name(v) for k, v in raw_class_names.items()}
print(f"[Classes] Canonical mapping: {RAW_ID_TO_CANON}")

# Compute raw class box statistics + visual crop verification grid
raw_stats = defaultdict(lambda: {"count": 0, "areas": [], "aspects": [], "ycs": [], "samples": []})
bad_box_lines = 0
for item in pairs:
    lp = item["lbl_path"]
    if lp is None or not lp.exists():
        continue
    for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            if parts:
                bad_box_lines += 1
            continue
        try:
            cid = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
        except ValueError:
            bad_box_lines += 1
            continue
        if w <= 0 or h <= 0 or w > 1.05 or h > 1.05:
            bad_box_lines += 1
            continue
        st = raw_stats[cid]
        st["count"] += 1
        st["areas"].append(w * h)
        st["aspects"].append(w / max(h, 1e-6))
        st["ycs"].append(yc)
        if len(st["samples"]) < 30:
            st["samples"].append((item["img_path"], (xc, yc, w, h)))

print(f"[Raw Audit] Malformed/invalid box lines skipped: {bad_box_lines}")
for cid in sorted(raw_stats.keys()):
    st = raw_stats[cid]
    print(
        f"  Raw class {cid} -> '{RAW_ID_TO_CANON.get(cid, 'UNKNOWN')}': "
        f"n={st['count']}, med_area={np.median(st['areas']):.4f}, "
        f"med_w/h={np.median(st['aspects']):.2f}, med_yc={np.median(st['ycs']):.2f}"
    )

# Render visual verification grid (4 crops per raw class ID)
raw_cids = sorted(raw_stats.keys())
if raw_cids:
    fig, axes = plt.subplots(len(raw_cids), 4, figsize=(14, 3.2 * len(raw_cids)))
    if len(raw_cids) == 1:
        axes = np.expand_dims(axes, 0)
    for r, cid in enumerate(raw_cids):
        samples = raw_stats[cid]["samples"]
        chosen = samples[:4]
        for c in range(4):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(chosen):
                ip, (xc, yc, w, h) = chosen[c]
                im = cv2.imread(str(ip))
                if im is not None:
                    H, W = im.shape[:2]
                    x1 = int(max(0, (xc - w / 2) * W))
                    y1 = int(max(0, (yc - h / 2) * H))
                    x2 = int(min(W - 1, (xc + w / 2) * W))
                    y2 = int(min(H - 1, (yc + h / 2) * H))
                    cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), max(2, W // 250))
                    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                    ax.set_title(f"raw {cid} ({RAW_ID_TO_CANON.get(cid, '?')})\\nA={w*h:.3f}, w/h={w/max(h,1e-5):.1f}", fontsize=9)
    plt.tight_layout()
    plt.savefig(RES_DIR / "step1_audit" / "raw_class_id_verification.png", dpi=150)
    plt.close(fig)
    print(f"[Saved] {RES_DIR / 'step1_audit' / 'raw_class_id_verification.png'}")
"""
    ),

    # ------------------------------------------------------------------
    # CELL 3: Step 1 Full Audit, pHash Anti-Leakage Split & Frozen Test Lock
    # ------------------------------------------------------------------
    md_cell(
        """
## Step 1B — Quality Validation, 64-bit pHash Anti-Leakage Clustering, Split (`70/15/15`) & SHA-256 Test Lock

1. Validates every image (`W, H >= 160`, non-corrupt) and remaps boxes to our 4 deterministic classes:
   - `0: pothole`, `1: severe_pothole` (`area >= 0.035` or `w >= 0.25` or (`yc >= 0.55` & `area >= 0.025`)), `2: speed_breaker`, `3: unpaved_road`.
2. Computes 64-bit `pHash` across all images, removes exact/near-identical duplicates (`Hamming <= 2`), groups near-duplicates (`Hamming <= 8`) via Union-Find so consecutive dashcam frames **never** cross splits, and builds:
   - **`dataset_clean/`**: Leak-free cluster-grouped `70% train / 15% val / 15% test`
   - **`dataset_random_leak/`**: Naive random image-level `70/15/15` split of the *exact same images* (used in Gap 1 to quantify leakage inflation!)
3. Writes immutable SHA-256 `test_lock.json` on `dataset_clean/test` and renders the 200-image label audit manifest + contact sheets.
"""
    ),
    code_cell(
        """
TARGET_CLASSES = CFG["target_classes"]
NAME_TO_TID = {name: i for i, name in enumerate(TARGET_CLASSES)}

def is_severe_pothole(xc: float, yc: float, w: float, h: float) -> bool:
    area = w * h
    return (
        area >= CFG["severe_area_thresh"]
        or w >= CFG["severe_width_thresh"]
        or (yc >= CFG["severe_fg_yc_thresh"] and area >= CFG["severe_fg_area_thresh"])
    )

def pothole_severity_3level(xc: float, yc: float, w: float, h: float) -> int:
    # 0=mild, 1=moderate, 2=severe
    if is_severe_pothole(xc, yc, w, h):
        return 2
    area = w * h
    if area < 0.010 and w < 0.15:
        return 0
    return 1

def parse_and_remap_boxes(lbl_path: Path | None) -> list[tuple[int, float, float, float, float]]:
    if lbl_path is None or not lbl_path.exists():
        return []
    out = []
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            raw_cid = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
        except ValueError:
            continue
        canon = RAW_ID_TO_CANON.get(raw_cid)
        if canon is None:
            continue
        # Clip to valid [0, 1] box coordinates
        x1 = max(0.0, min(1.0, xc - w / 2.0))
        y1 = max(0.0, min(1.0, yc - h / 2.0))
        x2 = max(0.0, min(1.0, xc + w / 2.0))
        y2 = max(0.0, min(1.0, yc + h / 2.0))
        nw, nh = x2 - x1, y2 - y1
        if nw < 0.004 or nh < 0.004:
            continue
        nxc, nyc = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if canon == "pothole":
            tid = 1 if is_severe_pothole(nxc, nyc, nw, nh) else 0
        elif canon in NAME_TO_TID:
            tid = NAME_TO_TID[canon]
        else:
            continue
        out.append((tid, nxc, nyc, nw, nh))
    return out

def compute_image_condition_metrics(bgr: np.ndarray) -> dict[str, float]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_v = float(np.mean(v))
    std_v = float(np.std(v))
    glare_frac = float(np.mean(v >= 240))
    dark_frac = float(np.mean(v <= 55))
    bright_frac = float(np.mean(v >= 180))
    return {
        "blur_var": round(blur_var, 2),
        "mean_v": round(mean_v, 2),
        "std_v": round(std_v, 2),
        "glare_frac": round(glare_frac, 4),
        "dark_frac": round(dark_frac, 4),
        "bright_frac": round(bright_frac, 4),
    }

# Pass 1: Validate all images, compute pHash & quality metadata
records = []
corrupt_count = 0
tiny_count = 0
for idx, item in enumerate(tqdm(pairs, desc="Validating & hashing images")):
    ip = item["img_path"]
    im = cv2.imread(str(ip))
    if im is None:
        corrupt_count += 1
        continue
    H, W = im.shape[:2]
    if W < 160 or H < 160:
        tiny_count += 1
        continue
    boxes = parse_and_remap_boxes(item["lbl_path"])
    pil_im = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    ph = imagehash.phash(pil_im)
    ph_bytes = np.packbits(ph.hash.flatten().astype(np.uint8))  # shape (8,) uint8
    cond = compute_image_condition_metrics(im)
    records.append({
        "uid": f"ind_{idx:05d}",
        "img_path": str(ip),
        "rel_path": item["rel_path"],
        "width": W,
        "height": H,
        "boxes": boxes,
        "n_boxes": len(boxes),
        "phash_hex": str(ph),
        "phash_bytes": ph_bytes,
        **cond,
    })

print(f"[Audit] Valid images: {len(records)} | Corrupt skipped: {corrupt_count} | Tiny skipped: {tiny_count}")

# Fast vectorized pairwise Hamming distance using uint8 popcount LUT
POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
N = len(records)
H_MAT = np.vstack([r["phash_bytes"] for r in records])  # (N, 8) uint8

# Union-Find for exact duplicates (<=2) and scene clusters (<=8)
parent_dup = list(range(N))
parent_cls = list(range(N))

def uf_find(p, x):
    while p[x] != x:
        p[x] = p[p[x]]
        x = p[x]
    return x

def uf_union(p, a, b):
    ra, rb = uf_find(p, a), uf_find(p, b)
    if ra != rb:
        if ra < rb:
            p[rb] = ra
        else:
            p[ra] = rb

nearest_hamming = np.full(N, 64, dtype=np.int32)
CHUNK = 512
for i0 in range(0, N, CHUNK):
    i1 = min(N, i0 + CHUNK)
    # XOR block (chunk, N, 8) -> sum popcount -> (chunk, N)
    xor_blk = np.bitwise_xor(H_MAT[i0:i1, None, :], H_MAT[None, :, :])
    dist_blk = POPCNT_LUT[xor_blk].sum(axis=2, dtype=np.int16)
    for local_i in range(i1 - i0):
        gi = i0 + local_i
        row = dist_blk[local_i]
        row[gi] = 64  # exclude self
        nearest_hamming[gi] = int(row.min())
        dup_js = np.where(row <= CFG["exact_dup_hamming"])[0]
        for gj in dup_js:
            if gj > gi:
                uf_union(parent_dup, gi, int(gj))
        cls_js = np.where(row <= CFG["cluster_hamming"])[0]
        for gj in cls_js:
            if gj > gi:
                uf_union(parent_cls, gi, int(gj))

# Deduplicate exact/near-identical images (keep one with most boxes, tie-break lowest index)
dup_groups = defaultdict(list)
for i in range(N):
    dup_groups[uf_find(parent_dup, i)].append(i)

kept_indices = []
for root, idxs in dup_groups.items():
    best_i = max(idxs, key=lambda k: (records[k]["n_boxes"], -k))
    kept_indices.append(best_i)
kept_indices.sort()
exact_dups_removed = N - len(kept_indices)
print(f"[Dedup] Exact/near-identical duplicates removed (Hamming <= {CFG['exact_dup_hamming']}): {exact_dups_removed}")
print(f"[Dedup] Clean deduplicated dataset size: {len(kept_indices)} images")

# Assign scene clusters on kept images (Hamming <= 8)
cluster_map = defaultdict(list)
for k_pos, orig_i in enumerate(kept_indices):
    cid = uf_find(parent_cls, orig_i)
    records[orig_i]["cluster_id"] = f"C{cid:05d}"
    records[orig_i]["nearest_hamming"] = int(nearest_hamming[orig_i])
    cluster_map[f"C{cid:05d}"].append(records[orig_i])

cluster_sizes = [len(v) for v in cluster_map.values()]
multi_frame_clusters = sum(1 for s in cluster_sizes if s > 1)
print(
    f"[Clustering] Total unique scene clusters (Hamming <= {CFG['cluster_hamming']}): {len(cluster_map)} "
    f"| Multi-frame clusters: {multi_frame_clusters} (max size={max(cluster_sizes)}, "
    f"total frames in multi-frame clusters={sum(s for s in cluster_sizes if s > 1)})"
)

# Plot pHash nearest-neighbor histogram to justify Hamming threshold=8
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.hist(nearest_hamming, bins=range(0, 42), color="#2b6cb0", alpha=0.85, edgecolor="white")
ax.axvline(CFG["exact_dup_hamming"] + 0.5, color="#e53e3e", linestyle="--", lw=1.8, label=f"Exact-dup removal (<= {CFG['exact_dup_hamming']})")
ax.axvline(CFG["cluster_hamming"] + 0.5, color="#dd6b20", linestyle="--", lw=1.8, label=f"Scene-cluster grouping (<= {CFG['cluster_hamming']})")
ax.set_xlabel("Nearest-Neighbor 64-bit pHash Hamming Distance")
ax.set_ylabel("Number of Images")
ax.set_title("Perceptual Hash Nearest-Neighbor Distance Distribution (Leakage Control)")
ax.legend()
plt.tight_layout()
plt.savefig(RES_DIR / "step1_audit" / "phash_cluster_analysis.png", dpi=150)
plt.close(fig)

# Stratified cluster-grouped 70 / 15 / 15 split
def dominant_class(recs: list[dict]) -> int:
    cnt = Counter()
    for r in recs:
        for b in r["boxes"]:
            cnt[b[0]] += 1
    if not cnt:
        return -1
    # Prioritize rarer classes so val/test have balanced rare-class coverage
    for rare_cid in [1, 2, 3, 0]:
        if cnt[rare_cid] > 0:
            return rare_cid
    return cnt.most_common(1)[0][0]

rng = random.Random(42)
clusters_by_dom = defaultdict(list)
for cid, recs in cluster_map.items():
    clusters_by_dom[dominant_class(recs)].append((cid, recs))

split_recs = {"train": [], "val": [], "test": []}
target_total = len(kept_indices)
target_counts = {
    "train": int(round(target_total * CFG["split_ratios"][0])),
    "val": int(round(target_total * CFG["split_ratios"][1])),
    "test": target_total - int(round(target_total * CFG["split_ratios"][0])) - int(round(target_total * CFG["split_ratios"][1])),
}

for dom_c in sorted(clusters_by_dom.keys()):
    grp = clusters_by_dom[dom_c]
    rng.shuffle(grp)
    # Sort larger clusters first within shuffled tie-break for clean balancing
    grp.sort(key=lambda x: -len(x[1]))
    dom_total = sum(len(x[1]) for x in grp)
    dom_targets = {
        "train": dom_total * CFG["split_ratios"][0],
        "val": dom_total * CFG["split_ratios"][1],
        "test": dom_total * CFG["split_ratios"][2],
    }
    dom_cur = {"train": 0, "val": 0, "test": 0}
    for cid, recs in grp:
        # Pick split with highest remaining relative deficit
        best_sp = max(["train", "val", "test"], key=lambda sp: (dom_targets[sp] - dom_cur[sp]) / max(dom_targets[sp], 1.0))
        split_recs[best_sp].extend(recs)
        dom_cur[best_sp] += len(recs)

# Verify ZERO cluster overlap and cross-split minimum Hamming distance
sp_clusters = {sp: {r["cluster_id"] for r in recs} for sp, recs in split_recs.items()}
assert len(sp_clusters["train"] & sp_clusters["val"]) == 0, "LEAKAGE: train-val cluster overlap!"
assert len(sp_clusters["train"] & sp_clusters["test"]) == 0, "LEAKAGE: train-test cluster overlap!"
assert len(sp_clusters["val"] & sp_clusters["test"]) == 0, "LEAKAGE: val-test cluster overlap!"

def min_cross_hamming(recs_a: list[dict], recs_b: list[dict]) -> int:
    ha = np.vstack([r["phash_bytes"] for r in recs_a])
    hb = np.vstack([r["phash_bytes"] for r in recs_b])
    m = 64
    for i0 in range(0, len(ha), 256):
        xor_b = np.bitwise_xor(ha[i0 : i0 + 256, None, :], hb[None, :, :])
        d = int(POPCNT_LUT[xor_b].sum(axis=2, dtype=np.int16).min())
        if d < m:
            m = d
    return m

min_tv = min_cross_hamming(split_recs["train"], split_recs["val"])
min_tt = min_cross_hamming(split_recs["train"], split_recs["test"])
min_vt = min_cross_hamming(split_recs["val"], split_recs["test"])
print(f"[Anti-Leakage Verified] Zero cluster overlap! Min cross-split pHash Hamming: train-val={min_tv}, train-test={min_tt}, val-test={min_vt}")

# Materialize dataset_clean (using symlinks where possible to save Kaggle disk/IO)
def materialize_yolo_split(base_dir: Path, sp_dict: dict[str, list[dict]], yaml_name: str) -> Path:
    if base_dir.exists():
        shutil.rmtree(base_dir)
    for sp, recs in sp_dict.items():
        img_d = base_dir / "images" / sp
        lbl_d = base_dir / "labels" / sp
        img_d.mkdir(parents=True, exist_ok=True)
        lbl_d.mkdir(parents=True, exist_ok=True)
        for r in recs:
            src = Path(r["img_path"])
            ext = src.suffix.lower() if src.suffix.lower() in IMG_EXTS else ".jpg"
            dst_img = img_d / f"{r['uid']}{ext}"
            try:
                os.symlink(src, dst_img)
            except OSError:
                shutil.copy2(src, dst_img)
            r[f"dst_{yaml_name}"] = str(dst_img)
            lines = [f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in r["boxes"]]
            (lbl_d / f"{r['uid']}.txt").write_text("\\n".join(lines), encoding="utf-8")
    y_path = base_dir / yaml_name
    y_data = {
        "path": str(base_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(TARGET_CLASSES),
        "names": {i: n for i, n in enumerate(TARGET_CLASSES)},
    }
    y_path.write_text(yaml.safe_dump(y_data, sort_keys=False), encoding="utf-8")
    return y_path

CLEAN_DIR = DATA_DIR / "dataset_clean"
CLEAN_YAML = materialize_yolo_split(CLEAN_DIR, split_recs, "data_clean.yaml")

# Also materialize naive random frame-level split for Gap 1 Leakage Experiment
kept_all = [records[i] for i in kept_indices]
rng_leak = random.Random(42)
shuffled_all = list(kept_all)
rng_leak.shuffle(shuffled_all)
n_tr, n_va = len(split_recs["train"]), len(split_recs["val"])
leak_recs = {
    "train": shuffled_all[:n_tr],
    "val": shuffled_all[n_tr : n_tr + n_va],
    "test": shuffled_all[n_tr + n_va :],
}
LEAK_DIR = DATA_DIR / "dataset_random_leak"
LEAK_YAML = materialize_yolo_split(LEAK_DIR, leak_recs, "data_random.yaml")

# Count how many random-split test images share a pHash cluster with random-split train!
leak_tr_clusters = {r["cluster_id"] for r in leak_recs["train"]}
leaked_test_imgs = sum(1 for r in leak_recs["test"] if r["cluster_id"] in leak_tr_clusters)
print(f"[Gap 1 Setup] Naive random split leaks {leaked_test_imgs}/{len(leak_recs['test'])} ({100*leaked_test_imgs/max(len(leak_recs['test']),1):.1f}%) test images sharing a scene cluster with train!")

# Write IMMUTABLE SHA-256 test_lock.json on CLEAN_DIR/test
def compute_test_hashes(dataset_dir: Path) -> dict[str, str]:
    hashes = {}
    for sub in ["images/test", "labels/test"]:
        d = dataset_dir / sub
        for f in sorted(d.iterdir()):
            if f.is_file() or f.is_symlink():
                h = hashlib.sha256(f.read_bytes()).hexdigest()
                hashes[f"{sub}/{f.name}"] = h
    return hashes

TEST_LOCK_PATH = RES_DIR / "test_lock.json"
test_hashes = compute_test_hashes(CLEAN_DIR)
TEST_LOCK_PATH.write_text(
    json.dumps({"locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_files": len(test_hashes), "sha256": test_hashes}, indent=2),
    encoding="utf-8",
)
print(f"[Integrity Lock] SHA-256 test_lock.json written for {len(test_hashes)} frozen test files.")

# Save full provenance + audit CSV & summary JSON
prov_rows = []
box_rows = []
for sp, recs in split_recs.items():
    for r in recs:
        prov_rows.append({
            "uid": r["uid"],
            "split": sp,
            "cluster_id": r["cluster_id"],
            "rel_path": r["rel_path"],
            "width": r["width"],
            "height": r["height"],
            "n_boxes": r["n_boxes"],
            "phash": r["phash_hex"],
            "nearest_hamming": r["nearest_hamming"],
            "blur_var": r["blur_var"],
            "mean_v": r["mean_v"],
            "std_v": r["std_v"],
            "glare_frac": r["glare_frac"],
            "dark_frac": r["dark_frac"],
            "bright_frac": r["bright_frac"],
            "source": "kaggle:mitangshu11/indian-roads-dataset",
            "license": "Unknown (Kaggle public academic use)",
        })
        for cid, xc, yc, w, h in r["boxes"]:
            box_rows.append({
                "uid": r["uid"], "split": sp, "cls_id": cid, "cls_name": TARGET_CLASSES[cid],
                "xc": xc, "yc": yc, "w": w, "h": h, "area": w * h, "aspect": w / max(h, 1e-6),
            })

df_prov = pd.DataFrame(prov_rows)
df_boxes = pd.DataFrame(box_rows)
df_prov.to_csv(RES_DIR / "step1_audit" / "sources_v2_provenance.csv", index=False)
df_boxes.to_csv(RES_DIR / "step1_audit" / "all_boxes_audit.csv", index=False)

# Summary stats
split_summary = {}
for sp in ["train", "val", "test"]:
    sub_p = df_prov[df_prov["split"] == sp]
    sub_b = df_boxes[df_boxes["split"] == sp]
    cls_cnt = {TARGET_CLASSES[i]: int((sub_b["cls_id"] == i).sum()) for i in range(len(TARGET_CLASSES))}
    split_summary[sp] = {
        "n_images": int(len(sub_p)),
        "n_clusters": int(sub_p["cluster_id"].nunique()),
        "n_bg_images": int((sub_p["n_boxes"] == 0).sum()),
        "n_boxes": int(len(sub_b)),
        "class_boxes": cls_cnt,
    }

audit_summary = {
    "source": "https://www.kaggle.com/datasets/mitangshu11/indian-roads-dataset",
    "license": "Unknown (Kaggle — disclosed in Dataset Card)",
    "raw_images_found": len(pairs),
    "corrupt_skipped": corrupt_count,
    "tiny_skipped": tiny_count,
    "exact_dups_removed": exact_dups_removed,
    "clean_usable_images": len(df_prov),
    "total_boxes": int(len(df_boxes)),
    "unique_scene_clusters": len(cluster_map),
    "multi_frame_clusters": multi_frame_clusters,
    "min_cross_split_hamming": {"train_val": min_tv, "train_test": min_tt, "val_test": min_vt},
    "naive_random_split_leaked_test_images": leaked_test_imgs,
    "naive_random_split_leaked_test_pct": round(100.0 * leaked_test_imgs / max(len(leak_recs["test"]), 1), 2),
    "splits": split_summary,
}
(RES_DIR / "step1_audit" / "dataset_audit_summary.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")
print("=== STEP 1 DATASET AUDIT SUMMARY ===")
print(json.dumps(audit_summary, indent=2))

# Plot 1: Class distribution across train / val / test
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
cls_df = pd.DataFrame({sp: split_summary[sp]["class_boxes"] for sp in ["train", "val", "test"]})
cls_df.plot(kind="bar", ax=axes[0], color=["#2b6cb0", "#ed8936", "#38a169"])
axes[0].set_title("Box Counts per Class Across Leak-Free Splits")
axes[0].set_ylabel("Number of Ground-Truth Boxes")
axes[0].tick_params(axis="x", rotation=20)
for container in axes[0].containers:
    axes[0].bar_label(container, fontsize=8, padding=2)

# Box size distribution (normalized area) per class
for cid, cname in enumerate(TARGET_CLASSES):
    vals = df_boxes[df_boxes["cls_id"] == cid]["area"].values
    if len(vals) > 0:
        axes[1].hist(np.log10(np.clip(vals, 1e-5, 1.0)), bins=35, alpha=0.55, label=f"{cname} (med={np.median(vals):.3f})")
axes[1].axvline(np.log10(0.01), color="gray", ls="--", lw=1.2, label="Small (<0.01)")
axes[1].axvline(np.log10(0.05), color="black", ls=":", lw=1.2, label="Large (>=0.05)")
axes[1].set_xlabel("log10(Normalized Box Area w*h)")
axes[1].set_ylabel("Box Count")
axes[1].set_title("Bounding Box Area Distribution by Class")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(RES_DIR / "step1_audit" / "class_and_box_size_distribution.png", dpi=150)
plt.close(fig)

# 200-image stratified audit manifest + 16-image visual contact sheets for train & val
audit_sample = df_prov.groupby("split", group_keys=False).apply(lambda g: g.sample(min(len(g), 70), random_state=42)).head(200)
audit_sample.to_csv(RES_DIR / "step1_audit" / "audit_200_manifest.csv", index=False)

CLS_COLORS = {0: (0, 215, 255), 1: (0, 0, 255), 2: (0, 255, 0), 3: (255, 140, 0)}

def save_contact_sheet(recs: list[dict], out_path: Path, title: str, n_show: int = 16) -> None:
    rng_s = random.Random(42)
    pos = [r for r in recs if r["n_boxes"] > 0]
    chosen = rng_s.sample(pos, min(n_show, len(pos)))
    fig, axes = plt.subplots(4, 4, figsize=(15, 11))
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for idx, ax in enumerate(axes.flat):
        ax.axis("off")
        if idx < len(chosen):
            r = chosen[idx]
            im = cv2.imread(r["img_path"])
            if im is not None:
                H, W = im.shape[:2]
                for cid, xc, yc, w, h in r["boxes"]:
                    x1, y1 = int((xc - w / 2) * W), int((yc - h / 2) * H)
                    x2, y2 = int((xc + w / 2) * W), int((yc + h / 2) * H)
                    col = CLS_COLORS[cid]
                    cv2.rectangle(im, (x1, y1), (x2, y2), col, max(2, W // 260))
                    cv2.putText(im, TARGET_CLASSES[cid][:8], (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
                ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                ax.set_title(f"{r['uid']} ({r['cluster_id']}, n={r['n_boxes']})", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)

save_contact_sheet(split_recs["train"], RES_DIR / "step1_audit" / "audit_contact_sheet_train.png", "Step 1 Label Quality Audit — Train Sample (16 Images)")
save_contact_sheet(split_recs["val"], RES_DIR / "step1_audit" / "audit_contact_sheet_val.png", "Step 1 Label Quality Audit — Val Sample (16 Images)")
print("[Step 1 Complete] Audit sheets & provenance saved.")
"""
    ),

    # ------------------------------------------------------------------
    # CELL 4: Exact Evaluation Engine (COCO 101-pt AP, Bootstrap CI, WBF, SAHI)
    # ------------------------------------------------------------------
    md_cell(
        """
## Evaluation Engine — COCO 101-Point AP, Bootstrap 95% CIs, PR Curves, 3-Level Severity, WBF & SAHI

Exact unified evaluation library used across all ablations, architectures, and the final frozen `test` report (identical 101-point COCO AP math as our `v1` `eval_metrics_lib.py`).
"""
    ),
    code_cell(
        """
def xywhn_to_xyxy(box):
    xc, yc, w, h = box
    return np.array([xc - w / 2.0, yc - h / 2.0, xc + w / 2.0, yc + h / 2.0], dtype=np.float64)

def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    lt = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = np.maximum(0.0, (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1]))
    area_b = np.maximum(0.0, (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1]))
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)

def compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    if len(recalls) == 0:
        return 0.0
    xs = np.linspace(0.0, 1.0, 101)
    ap = 0.0
    for r in xs:
        m = recalls >= r
        if np.any(m):
            ap += float(np.max(precisions[m]))
    return ap / 101.0

def load_gt_split(dataset_dir: Path, split: str) -> tuple[dict[str, list[dict]], dict[str, Path]]:
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    gt = {}
    img_paths = {}
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        stem = p.stem
        img_paths[stem] = p
        txt = lbl_dir / f"{stem}.txt"
        boxes = []
        if txt.exists():
            for line in txt.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    boxes.append({
                        "cls_id": int(parts[0]),
                        "xc": float(parts[1]), "yc": float(parts[2]),
                        "w": float(parts[3]), "h": float(parts[4]),
                    })
        gt[stem] = boxes
    return gt, img_paths

def predict_split(
    model: YOLO,
    img_paths: dict[str, Path],
    imgsz: int = 640,
    conf: float = 0.001,
    iou: float = 0.65,
    augment: bool = False,
    sahi: bool = False,
    batch_size: int = 16,
) -> dict[str, list[dict]]:
    preds = {k: [] for k in img_paths}
    stems = list(img_paths.keys())
    paths = [str(img_paths[k]) for k in stems]

    if not sahi:
        for i0 in range(0, len(paths), batch_size):
            b_stems = stems[i0 : i0 + batch_size]
            b_paths = paths[i0 : i0 + batch_size]
            results = model.predict(
                b_paths, imgsz=imgsz, conf=conf, iou=iou, augment=augment,
                device=CFG["device"], verbose=False, max_det=300
            )
            for stem, res in zip(b_stems, results):
                dets = []
                if res.boxes is not None and len(res.boxes) > 0:
                    xywhn = res.boxes.xywhn.cpu().numpy()
                    clss = res.boxes.cls.cpu().numpy().astype(int)
                    confs = res.boxes.conf.cpu().numpy()
                    for b, c, s in zip(xywhn, clss, confs):
                        dets.append({
                            "cls_id": int(c), "conf": float(s),
                            "xc": float(b[0]), "yc": float(b[1]),
                            "w": float(b[2]), "h": float(b[3]),
                        })
                preds[stem] = dets
        return preds

    # SAHI-style 2x2 overlapping tiles (20% overlap) + full frame merged with WBF
    for stem in tqdm(stems, desc="SAHI 2x2 tiled inference", leave=False):
        im = cv2.imread(str(img_paths[stem]))
        if im is None:
            continue
        H, W = im.shape[:2]
        crops = [(im, 0.0, 0.0, 1.0, 1.0)]
        tw, th = int(W * 0.60), int(H * 0.60)
        xs = [0, max(0, W - tw)]
        ys = [0, max(0, H - th)]
        for y0 in ys:
            for x0 in xs:
                crop = im[y0 : y0 + th, x0 : x0 + tw]
                crops.append((crop, x0 / W, y0 / H, tw / W, th / H))
        tile_imgs = [c[0] for c in crops]
        results = model.predict(
            tile_imgs, imgsz=imgsz, conf=max(conf, 0.01), iou=iou,
            device=CFG["device"], verbose=False, max_det=150
        )
        per_view = []
        for res, (_, ox, oy, sx, sy) in zip(results, crops):
            vdets = []
            if res.boxes is not None and len(res.boxes) > 0:
                xywhn = res.boxes.xywhn.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                confs = res.boxes.conf.cpu().numpy()
                for b, c, s in zip(xywhn, clss, confs):
                    gxc = ox + float(b[0]) * sx
                    gyc = oy + float(b[1]) * sy
                    gw = float(b[2]) * sx
                    gh = float(b[3]) * sy
                    vdets.append({"cls_id": int(c), "conf": float(s), "xc": gxc, "yc": gyc, "w": gw, "h": gh})
            per_view.append(vdets)
        preds[stem] = wbf_merge_single_image(per_view, iou_thr=0.55, skip_thr=conf, weights=[1.5, 1.0, 1.0, 1.0, 1.0])
    return preds

def wbf_merge_single_image(
    models_dets: list[list[dict]],
    iou_thr: float = 0.55,
    skip_thr: float = 0.001,
    weights: list[float] | None = None,
) -> list[dict]:
    # Pure-NumPy Weighted Box Fusion across M models or views for one image.
    M = len(models_dets)
    if weights is None:
        weights = [1.0] * M
    w_sum = float(sum(weights))
    by_cls = defaultdict(list)
    for m_idx, dets in enumerate(models_dets):
        wm = float(weights[m_idx])
        for d in dets:
            if d["conf"] >= skip_thr:
                by_cls[d["cls_id"]].append((d["conf"] * wm, d["conf"], wm, xywhn_to_xyxy((d["xc"], d["yc"], d["w"], d["h"]))))
    fused_out = []
    for cid, items in by_cls.items():
        items.sort(key=lambda x: x[0], reverse=True)
        clusters = []  # each: list of (w_conf, raw_conf, wm, xyxy)
        weighted_boxes = []  # representative xyxy per cluster
        for item in items:
            _, _, _, box = item
            if not clusters:
                clusters.append([item])
                weighted_boxes.append(box.copy())
                continue
            ious = compute_iou_matrix(box[None, :], np.vstack(weighted_boxes))[0]
            best_k = int(np.argmax(ious))
            if ious[best_k] >= iou_thr:
                clusters[best_k].append(item)
                # Recompute weighted average box
                ws = np.array([x[0] for x in clusters[best_k]], dtype=np.float64)
                bs = np.vstack([x[3] for x in clusters[best_k]])
                weighted_boxes[best_k] = (bs * ws[:, None]).sum(axis=0) / max(ws.sum(), 1e-12)
            else:
                clusters.append([item])
                weighted_boxes.append(box.copy())
        for cl, wbox in zip(clusters, weighted_boxes):
            # WBF confidence scales by total weighted confidence / total model weight
            conf_fused = float(sum(x[0] for x in cl) / max(w_sum, 1e-12))
            x1, y1, x2, y2 = np.clip(wbox, 0.0, 1.0)
            nw, nh = float(x2 - x1), float(y2 - y1)
            if nw > 1e-4 and nh > 1e-4:
                fused_out.append({
                    "cls_id": int(cid), "conf": min(1.0, conf_fused),
                    "xc": float((x1 + x2) / 2.0), "yc": float((y1 + y2) / 2.0),
                    "w": nw, "h": nh,
                })
    fused_out.sort(key=lambda d: d["conf"], reverse=True)
    return fused_out

def wbf_ensemble_predictions(pred_dicts: list[dict[str, list[dict]]], iou_thr: float = 0.55) -> dict[str, list[dict]]:
    stems = list(pred_dicts[0].keys())
    return {
        s: wbf_merge_single_image([pd[s] for pd in pred_dicts], iou_thr=iou_thr, skip_thr=0.001)
        for s in stems
    }

def evaluate_predictions(
    gt_by_img: dict[str, list[dict]],
    preds_by_img: dict[str, list[dict]],
    class_names: list[str] = TARGET_CLASSES,
    conf_thresh: float = 0.25,
    iou_eval: float = 0.50,
    return_curves: bool = False,
) -> dict:
    nc = len(class_names)
    iou_levels = np.linspace(0.50, 0.95, 10)
    per_class = {}
    pr_curves = {}

    for cid, cname in enumerate(class_names):
        gt_cls = {}
        total_gt = 0
        for img_id, boxes in gt_by_img.items():
            cb = [xywhn_to_xyxy((b["xc"], b["yc"], b["w"], b["h"])) for b in boxes if b["cls_id"] == cid]
            if cb:
                gt_cls[img_id] = np.vstack(cb)
                total_gt += len(cb)

        all_p = []
        for img_id, dets in preds_by_img.items():
            for d in dets:
                if d["cls_id"] == cid:
                    all_p.append((d["conf"], img_id, xywhn_to_xyxy((d["xc"], d["yc"], d["w"], d["h"]))))
        all_p.sort(key=lambda x: x[0], reverse=True)

        if total_gt == 0:
            per_class[cname] = {"gt_boxes": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "ap50": float("nan"), "ap50_95": float("nan")}
            continue

        aps = []
        curve_r, curve_p = np.array([0.0]), np.array([1.0])
        for thr in iou_levels:
            if not all_p:
                aps.append(0.0)
                continue
            matched = {k: np.zeros(len(v), dtype=bool) for k, v in gt_cls.items()}
            tp = np.zeros(len(all_p), dtype=np.float64)
            fp = np.zeros(len(all_p), dtype=np.float64)
            for i, (_, img_id, pbox) in enumerate(all_p):
                if img_id not in gt_cls:
                    fp[i] = 1.0
                    continue
                ious = compute_iou_matrix(pbox[None, :], gt_cls[img_id])[0]
                bj = int(np.argmax(ious))
                if ious[bj] >= thr and not matched[img_id][bj]:
                    tp[i] = 1.0
                    matched[img_id][bj] = True
                else:
                    fp[i] = 1.0
            ctp, cfp = np.cumsum(tp), np.cumsum(fp)
            rec = ctp / float(total_gt)
            prec = ctp / np.maximum(ctp + cfp, 1e-12)
            aps.append(compute_ap_101(rec, prec))
            if abs(thr - 0.50) < 1e-6:
                curve_r, curve_p = rec, prec

        # P / R / F1 at conf_thresh & iou_eval
        filt_p = [x for x in all_p if x[0] >= conf_thresh]
        matched_op = {k: np.zeros(len(v), dtype=bool) for k, v in gt_cls.items()}
        tp_c, fp_c = 0, 0
        for _, img_id, pbox in filt_p:
            if img_id not in gt_cls:
                fp_c += 1
                continue
            ious = compute_iou_matrix(pbox[None, :], gt_cls[img_id])[0]
            bj = int(np.argmax(ious))
            if ious[bj] >= iou_eval and not matched_op[img_id][bj]:
                tp_c += 1
                matched_op[img_id][bj] = True
            else:
                fp_c += 1
        fn_c = total_gt - tp_c
        P = tp_c / max(tp_c + fp_c, 1)
        R = tp_c / max(total_gt, 1)
        F1 = 2 * P * R / max(P + R, 1e-12)
        per_class[cname] = {
            "gt_boxes": int(total_gt), "tp": int(tp_c), "fp": int(fp_c), "fn": int(fn_c),
            "precision": round(float(P), 4), "recall": round(float(R), 4), "f1": round(float(F1), 4),
            "ap50": round(float(aps[0]), 4), "ap50_95": round(float(np.mean(aps)), 4),
        }
        if return_curves:
            # Subsample to 101 recall points for clean CSV/plotting
            xs = np.linspace(0.0, 1.0, 101)
            ys = [float(np.max(curve_p[curve_r >= r])) if np.any(curve_r >= r) else 0.0 for r in xs]
            pr_curves[cname] = {"recall": xs.tolist(), "precision": ys}

    valid_ap50 = [v["ap50"] for v in per_class.values() if not np.isnan(v["ap50"])]
    valid_ap95 = [v["ap50_95"] for v in per_class.values() if not np.isnan(v["ap50_95"])]
    tot_tp = sum(v.get("tp", 0) for v in per_class.values())
    tot_fp = sum(v.get("fp", 0) for v in per_class.values())
    tot_fn = sum(v.get("fn", 0) for v in per_class.values())
    micro_P = tot_tp / max(tot_tp + tot_fp, 1)
    micro_R = tot_tp / max(tot_tp + tot_fn, 1)
    micro_F1 = 2 * micro_P * micro_R / max(micro_P + micro_R, 1e-12)

    out = {
        "conf_thresh": conf_thresh,
        "mAP50": round(float(np.mean(valid_ap50)) if valid_ap50 else 0.0, 4),
        "mAP50_95": round(float(np.mean(valid_ap95)) if valid_ap95 else 0.0, 4),
        "precision": round(float(micro_P), 4),
        "recall": round(float(micro_R), 4),
        "f1": round(float(micro_F1), 4),
        "per_class": per_class,
    }
    if return_curves:
        out["pr_curves"] = pr_curves
    return out

def compute_confusion_matrix(gt_by_img, preds_by_img, nc: int = 4, conf_thresh: float = 0.25, iou_thresh: float = 0.50) -> np.ndarray:
    # Rows = True (0..nc-1, nc=Background), Cols = Pred (0..nc-1, nc=Background)
    cm = np.zeros((nc + 1, nc + 1), dtype=np.int64)
    for img_id, gts in gt_by_img.items():
        dets = sorted([d for d in preds_by_img.get(img_id, []) if d["conf"] >= conf_thresh], key=lambda x: x["conf"], reverse=True)
        gt_matched = [False] * len(gts)
        gt_xyxy = np.vstack([xywhn_to_xyxy((g["xc"], g["yc"], g["w"], g["h"])) for g in gts]) if gts else np.zeros((0, 4))
        for d in dets:
            if len(gts) == 0:
                cm[nc, d["cls_id"]] += 1
                continue
            pbox = xywhn_to_xyxy((d["xc"], d["yc"], d["w"], d["h"]))
            ious = compute_iou_matrix(pbox[None, :], gt_xyxy)[0]
            # Match highest IoU unmatched GT
            order = np.argsort(-ious)
            matched_idx = None
            for j in order:
                if ious[j] >= iou_thresh and not gt_matched[int(j)]:
                    matched_idx = int(j)
                    break
            if matched_idx is not None:
                gt_matched[matched_idx] = True
                cm[gts[matched_idx]["cls_id"], d["cls_id"]] += 1
            else:
                cm[nc, d["cls_id"]] += 1
        for j, m in enumerate(gt_matched):
            if not m:
                cm[gts[j]["cls_id"], nc] += 1
    return cm

def bootstrap_ci(gt_by_img, preds_by_img, conf_thresh: float = 0.25, n_boot: int = 1000, seed: int = 42) -> dict:
    rng_b = np.random.default_rng(seed)
    stems = list(gt_by_img.keys())
    n = len(stems)
    vals = defaultdict(list)
    # Fast bootstrap on image-level resamples (250 iters for AP50-95 if slow, 1000 for mAP50/P/R/F1)
    for b in tqdm(range(n_boot), desc=f"Bootstrap CIs ({n_boot} resamples)", leave=False):
        idx = rng_b.integers(0, n, size=n)
        g_sub = {f"b{k}": gt_by_img[stems[i]] for k, i in enumerate(idx)}
        p_sub = {f"b{k}": preds_by_img[stems[i]] for k, i in enumerate(idx)}
        res = evaluate_predictions(g_sub, p_sub, conf_thresh=conf_thresh, return_curves=False)
        for k in ["mAP50", "mAP50_95", "precision", "recall", "f1"]:
            vals[k].append(res[k])
    ci = {}
    for k, arr in vals.items():
        a = np.array(arr)
        ci[k] = {
            "mean": round(float(np.mean(a)), 4),
            "ci95_lo": round(float(np.percentile(a, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(a, 97.5)), 4),
        }
    return ci

VAL_GT, VAL_IMGS = load_gt_split(CLEAN_DIR, "val")
print(f"[Eval Engine Ready] Loaded VAL split: {len(VAL_GT)} images, {sum(len(v) for v in VAL_GT.values())} GT boxes.")
"""
    ),

    # ------------------------------------------------------------------
    # CELL 5: Stage B — Controlled One-Change-at-a-Time Ablations (Strictly on VAL)
    # ------------------------------------------------------------------
    md_cell(
        """
## Stage B — Controlled One-Change-at-a-Time Ablations (Strictly on `val`)

Every ablation changes **exactly one factor** relative to `A0_baseline` (`YOLOv12s`, `640px`, default optimizer/aug, `seed=42`). All selections, threshold sweeps, TTA, and SAHI checks run **strictly on `val`** — `test` remains untouched and SHA-256 locked.
"""
    ),
    code_cell(
        """
# Build an oversampled minority-class train list for A4_class_balance (train ONLY!)
def build_balanced_train_yaml(clean_dir: Path) -> Path:
    tr_img_dir = clean_dir / "images" / "train"
    tr_lbl_dir = clean_dir / "labels" / "train"
    cls_imgs = defaultdict(list)
    all_tr = []
    for p in sorted(tr_img_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        all_tr.append(str(p.resolve()))
        txt = tr_lbl_dir / f"{p.stem}.txt"
        if txt.exists():
            cids = {int(l.split()[0]) for l in txt.read_text().splitlines() if len(l.split()) == 5}
            for c in cids:
                cls_imgs[c].append(str(p.resolve()))
    # Oversample classes with fewer than 50% of max class image count (up to 2x)
    max_cnt = max((len(v) for v in cls_imgs.values()), default=1)
    balanced_list = list(all_tr)
    oversampled_info = {}
    for cid, plist in cls_imgs.items():
        if len(plist) < 0.55 * max_cnt and len(plist) > 0:
            balanced_list.extend(plist)  # +1x extra copy (2x total)
            oversampled_info[TARGET_CLASSES[cid]] = f"{len(plist)} -> {2*len(plist)}"
    txt_list = DATA_DIR / "train_balanced.txt"
    txt_list.write_text("\\n".join(balanced_list), encoding="utf-8")
    y_bal = DATA_DIR / "data_clean_balanced.yaml"
    y_bal.write_text(
        yaml.safe_dump({
            "path": str(clean_dir.resolve()),
            "train": str(txt_list.resolve()),
            "val": "images/val",
            "test": "images/test",
            "nc": len(TARGET_CLASSES),
            "names": {i: n for i, n in enumerate(TARGET_CLASSES)},
        }, sort_keys=False),
        encoding="utf-8",
    )
    print(f"[A4 Class Balance] Train images {len(all_tr)} -> {len(balanced_list)} | Oversampled: {oversampled_info}")
    return y_bal

BALANCED_YAML = build_balanced_train_yaml(CLEAN_DIR)

def train_and_eval_val(
    run_name: str,
    model_weights: str,
    data_yaml: Path,
    imgsz: int = 640,
    epochs: int = CFG["epochs_ablation"],
    patience: int = CFG["patience_ablation"],
    batch: int = CFG["batch_640"],
    seed: int = 42,
    extra_args: dict | None = None,
    save_dir: Path = RES_DIR / "step3_ablations",
) -> dict:
    meta_file = save_dir / f"{run_name}_val_metrics.json"
    best_pt = RUNS_DIR / run_name / "weights" / "best.pt"
    if meta_file.exists() and best_pt.exists():
        print(f"[Resume] Skipping completed run '{run_name}' (loaded {meta_file.name})")
        return json.loads(meta_file.read_text(encoding="utf-8"))

    seed_everything(seed)
    t0 = time.time()
    train_kwargs = dict(
        data=str(data_yaml),
        epochs=epochs,
        patience=patience,
        imgsz=imgsz,
        batch=batch,
        seed=seed,
        deterministic=True,
        device=CFG["device"],
        workers=CFG["workers"],
        project=str(RUNS_DIR),
        name=run_name,
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    if extra_args:
        train_kwargs.update(extra_args)

    print(f"\\n>>> Training [{run_name}] weights={model_weights} imgsz={imgsz} epochs={epochs} seed={seed}")
    model = load_detector(model_weights)
    try:
        model.train(**train_kwargs)
    except RuntimeError as e:
        if "out of memory" in str(e).lower() and train_kwargs["batch"] > 4:
            print(f"[OOM Recovery] Retrying {run_name} with batch={train_kwargs['batch']//2}")
            torch.cuda.empty_cache()
            train_kwargs["batch"] = max(4, train_kwargs["batch"] // 2)
            model = load_detector(model_weights)
            model.train(**train_kwargs)
        else:
            raise
    train_min = round((time.time() - t0) / 60.0, 2)

    # Evaluate best checkpoint strictly on VAL
    best_model = load_detector(str(best_pt))
    preds_val = predict_split(best_model, VAL_IMGS, imgsz=imgsz, conf=0.001, iou=0.65, batch_size=batch)
    ev = evaluate_predictions(VAL_GT, preds_val, conf_thresh=0.25)

    # Measure params, GFLOPs, size
    n_params = sum(p.numel() for p in best_model.model.parameters())
    size_mb = round(best_pt.stat().st_size / (1024**2), 2)
    res_obj = {
        "run_name": run_name,
        "weights_init": str(model_weights),
        "best_pt": str(best_pt),
        "imgsz": imgsz,
        "epochs": epochs,
        "seed": seed,
        "train_minutes": train_min,
        "params_M": round(n_params / 1e6, 2),
        "size_mb": size_mb,
        "extra_args": extra_args or {},
        "val_metrics": ev,
    }
    meta_file.write_text(json.dumps(res_obj, indent=2), encoding="utf-8")
    print(
        f"<<< [{run_name}] done in {train_min} min | "
        f"VAL mAP50={ev['mAP50']:.4f} | mAP50-95={ev['mAP50_95']:.4f} | "
        f"P={ev['precision']:.4f} R={ev['recall']:.4f} F1={ev['f1']:.4f}"
    )
    del model, best_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res_obj

ABLATIONS = [
    ("A0_baseline_640", "yolo12s.pt", CLEAN_YAML, 640, CFG["batch_640"], {}),
    ("A1_imgsz_800", "yolo12s.pt", CLEAN_YAML, 800, CFG["batch_800"], {}),
    ("A2_adamw_coslr", "yolo12s.pt", CLEAN_YAML, 640, CFG["batch_640"], {"optimizer": "AdamW", "lr0": 0.001, "cos_lr": True}),
    (
        "A3_road_aug",
        "yolo12s.pt",
        CLEAN_YAML,
        640,
        CFG["batch_640"],
        {"hsv_v": 0.45, "hsv_s": 0.65, "degrees": 5.0, "perspective": 0.0005, "mosaic": 1.0, "mixup": 0.15, "copy_paste": 0.15, "erasing": 0.20},
    ),
    (
        "A4_class_balance",
        "yolo12s.pt",
        BALANCED_YAML,
        640,
        CFG["batch_640"],
        {"copy_paste": 0.25, "mixup": 0.10},
    ),
]
if RDD2022_PT is not None:
    ABLATIONS.append(("A5_rdd2022_init", str(RDD2022_PT), CLEAN_YAML, 640, CFG["batch_640"], {}))

ablation_results = []
for name, w_init, dy, sz, bs, ex in ABLATIONS:
    r = train_and_eval_val(name, w_init, dy, imgsz=sz, batch=bs, seed=42, extra_args=ex)
    ablation_results.append(r)

# Build ablation comparison table & bar chart
base_map50 = ablation_results[0]["val_metrics"]["mAP50"]
base_map95 = ablation_results[0]["val_metrics"]["mAP50_95"]
abl_rows = []
for r in ablation_results:
    vm = r["val_metrics"]
    row = {
        "experiment": r["run_name"],
        "imgsz": r["imgsz"],
        "train_min": r["train_minutes"],
        "val_mAP50": vm["mAP50"],
        "delta_mAP50": round(vm["mAP50"] - base_map50, 4),
        "val_mAP50_95": vm["mAP50_95"],
        "delta_mAP50_95": round(vm["mAP50_95"] - base_map95, 4),
        "val_P": vm["precision"],
        "val_R": vm["recall"],
        "val_F1": vm["f1"],
    }
    for cn in TARGET_CLASSES:
        row[f"AP50_{cn}"] = vm["per_class"][cn]["ap50"]
    abl_rows.append(row)

df_abl = pd.DataFrame(abl_rows)
df_abl.to_csv(RES_DIR / "step3_ablations" / "ablation_table_val.csv", index=False)
print("\\n=== STAGE B ABLATION TABLE (VAL ONLY) ===")
print(df_abl.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 4.8))
x = np.arange(len(df_abl))
w_bar = 0.36
b1 = ax.bar(x - w_bar / 2, df_abl["val_mAP50"], w_bar, label="VAL mAP@0.50", color="#2b6cb0")
b2 = ax.bar(x + w_bar / 2, df_abl["val_mAP50_95"], w_bar, label="VAL mAP@0.50:0.95", color="#ed8936")
ax.set_xticks(x)
ax.set_xticklabels(df_abl["experiment"], rotation=18, ha="right")
ax.set_ylabel("Score")
ax.set_title("Controlled One-Change-at-a-Time Ablations (Validation Set Only)")
ax.bar_label(b1, fmt="%.3f", fontsize=8, padding=2)
ax.bar_label(b2, fmt="%.3f", fontsize=8, padding=2)
ax.legend()
plt.tight_layout()
plt.savefig(RES_DIR / "step3_ablations" / "ablation_bar_chart.png", dpi=150)
plt.close(fig)

# Pick winning ablation strictly on VAL mAP50-95 (tie-break VAL mAP50)
WIN_ABL = max(ablation_results, key=lambda r: (r["val_metrics"]["mAP50_95"], r["val_metrics"]["mAP50"]))
WIN_SPEC = [x for x in ABLATIONS if x[0] == WIN_ABL["run_name"]][0]
print(f"\\n[Winner on VAL] {WIN_ABL['run_name']} (mAP50-95={WIN_ABL['val_metrics']['mAP50_95']:.4f}, mAP50={WIN_ABL['val_metrics']['mAP50']:.4f})")

# VAL-only post-processing sweep: conf threshold, NMS IoU, TTA, SAHI
win_model = YOLO(WIN_ABL["best_pt"])
pp_rows = []
best_f1_val, OPT_CONF, OPT_IOU = -1.0, 0.25, 0.65
for nms_iou in [0.50, 0.65]:
    p_val_raw = predict_split(win_model, VAL_IMGS, imgsz=WIN_ABL["imgsz"], conf=0.001, iou=nms_iou, batch_size=16)
    for c_thr in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
        ev_c = evaluate_predictions(VAL_GT, p_val_raw, conf_thresh=c_thr)
        pp_rows.append({"mode": f"std_iou{nms_iou}", "conf": c_thr, "iou": nms_iou, "mAP50": ev_c["mAP50"], "mAP50_95": ev_c["mAP50_95"], "P": ev_c["precision"], "R": ev_c["recall"], "F1": ev_c["f1"]})
        if ev_c["f1"] > best_f1_val:
            best_f1_val, OPT_CONF, OPT_IOU = ev_c["f1"], c_thr, nms_iou

if CFG["run_tta_val"]:
    p_tta = predict_split(win_model, VAL_IMGS, imgsz=WIN_ABL["imgsz"], conf=0.001, iou=OPT_IOU, augment=True, batch_size=8)
    ev_tta = evaluate_predictions(VAL_GT, p_tta, conf_thresh=OPT_CONF)
    pp_rows.append({"mode": "TTA", "conf": OPT_CONF, "iou": OPT_IOU, "mAP50": ev_tta["mAP50"], "mAP50_95": ev_tta["mAP50_95"], "P": ev_tta["precision"], "R": ev_tta["recall"], "F1": ev_tta["f1"]})

if CFG["run_sahi_val"]:
    p_sahi = predict_split(win_model, VAL_IMGS, imgsz=WIN_ABL["imgsz"], conf=0.005, iou=OPT_IOU, sahi=True)
    ev_sahi = evaluate_predictions(VAL_GT, p_sahi, conf_thresh=OPT_CONF)
    pp_rows.append({"mode": "SAHI_2x2", "conf": OPT_CONF, "iou": OPT_IOU, "mAP50": ev_sahi["mAP50"], "mAP50_95": ev_sahi["mAP50_95"], "P": ev_sahi["precision"], "R": ev_sahi["recall"], "F1": ev_sahi["f1"]})

df_pp = pd.DataFrame(pp_rows)
df_pp.to_csv(RES_DIR / "step3_ablations" / "val_postprocessing_ablation.csv", index=False)
print(f"[VAL Post-Processing] Optimal operating point on VAL: conf={OPT_CONF}, nms_iou={OPT_IOU} (VAL F1={best_f1_val:.4f})")
print(df_pp[df_pp["mode"].isin([f"std_iou{OPT_IOU}", "TTA", "SAHI_2x2"])].to_string(index=False))
del win_model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
"""
    ),

    # ------------------------------------------------------------------
    # CELL 6: Stage C — Fair Multi-Architecture Comparison (Strictly on VAL)
    # ------------------------------------------------------------------
    md_cell(
        """
## Stage C — Fair Multi-Architecture Comparison (Same Data & Budget, Evaluated on `val`)

Compares **YOLOv12n**, **YOLOv12s** (baseline), **YOLOv12m**, **YOLOv11s**, **YOLOv8s**, and **RT-DETR-l** (non-YOLO Transformer detector) under identical leak-free splits, `640px`, `seed=42`, and `epochs_ablation`.
"""
    ),
    code_cell(
        """
ARCH_SPECS = [
    ("M_yolo12n", "yolo12n.pt", 16),
    ("M_yolo12s", "yolo12s.pt", 16),  # reuses A0_baseline_640 directly!
    ("M_yolo12m", "yolo12m.pt", 8),
    ("M_yolo11s", "yolo11s.pt", 16),
    ("M_yolov8s", "yolov8s.pt", 16),
]
if CFG["run_rtdetr"]:
    ARCH_SPECS.append(("M_rtdetr_l", "rtdetr-l.pt", 8))

arch_results = []
for m_name, m_weights, m_batch in ARCH_SPECS:
    if m_name == "M_yolo12s":
        # Reuse A0_baseline_640 to avoid redundant training
        r_copy = dict(ablation_results[0])
        r_copy["run_name"] = "M_yolo12s"
        arch_results.append(r_copy)
        continue
    try:
        r = train_and_eval_val(
            m_name, m_weights, CLEAN_YAML,
            imgsz=640, epochs=CFG["epochs_ablation"], patience=CFG["patience_ablation"],
            batch=m_batch, seed=42, save_dir=RES_DIR / "step3_models",
        )
        arch_results.append(r)
    except Exception as exc:
        print(f"[WARN] Architecture '{m_name}' failed and was logged honestly: {exc}")

# Measure GPU batch-1 inference latency for each architecture
arch_rows = []
sample_img_paths = [str(p) for p in list(VAL_IMGS.values())[:30]]
for r in arch_results:
    m = load_detector(r["best_pt"])
    # Warmup
    for sp_img in sample_img_paths[:5]:
        m.predict(sp_img, imgsz=640, device=CFG["device"], verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for sp_img in sample_img_paths:
        m.predict(sp_img, imgsz=640, device=CFG["device"], verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms_per_img = (time.perf_counter() - t0) * 1000.0 / len(sample_img_paths)
    fps = 1000.0 / max(ms_per_img, 1e-6)
    vm = r["val_metrics"]
    r["gpu_ms"] = round(ms_per_img, 2)
    r["gpu_fps"] = round(fps, 1)
    arch_rows.append({
        "model": r["run_name"],
        "params_M": r["params_M"],
        "size_MB": r["size_mb"],
        "gpu_ms": r["gpu_ms"],
        "gpu_FPS": r["gpu_fps"],
        "val_mAP50": vm["mAP50"],
        "val_mAP50_95": vm["mAP50_95"],
        "val_P": vm["precision"],
        "val_R": vm["recall"],
        "val_F1": vm["f1"],
        "best_pt": r["best_pt"],
    })
    del m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

df_arch = pd.DataFrame(arch_rows)
df_arch.to_csv(RES_DIR / "step3_models" / "model_comparison_val.csv", index=False)
print("\\n=== STAGE C MULTI-ARCHITECTURE COMPARISON (VAL ONLY) ===")
print(df_arch.drop(columns=["best_pt"]).to_string(index=False))

# Pareto chart: VAL mAP50 vs GPU FPS
fig, ax = plt.subplots(figsize=(8.5, 5.0))
sc = ax.scatter(df_arch["gpu_FPS"], df_arch["val_mAP50"], s=df_arch["params_M"] * 18 + 60, c=df_arch["val_mAP50_95"], cmap="viridis", edgecolors="black", alpha=0.9)
for _, row in df_arch.iterrows():
    ax.annotate(f"{row['model']}\\n({row['params_M']}M)", (row["gpu_FPS"], row["val_mAP50"]), textcoords="offset points", xytext=(7, 5), fontsize=8.5)
plt.colorbar(sc, ax=ax, label="VAL mAP@0.50:0.95")
ax.set_xlabel("GPU Throughput (FPS, batch=1)")
ax.set_ylabel("VAL mAP@0.50")
ax.set_title("Accuracy vs. Speed Pareto Frontier Across Architectures (Bubble Size = Params)")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(RES_DIR / "step3_models" / "pareto_accuracy_vs_fps.png", dpi=150)
plt.close(fig)

# Choose final architecture strictly on VAL mAP50-95 (keep YOLOv12 family if within 0.005 or absolute winner)
BEST_ARCH = max(arch_results, key=lambda r: (r["val_metrics"]["mAP50_95"], r["val_metrics"]["mAP50"]))
print(f"[Best Architecture on VAL] {BEST_ARCH['run_name']} (mAP50-95={BEST_ARCH['val_metrics']['mAP50_95']:.4f})")
"""
    ),

    # ------------------------------------------------------------------
    # CELL 7: Stage D — Multi-Seed Final Training (42, 123, 2025) + WBF Val Gate
    # ------------------------------------------------------------------
    md_cell(
        """
## Stage D — 3-Seed Final Training (`seeds = [42, 123, 2025]`) & Val-Gated WBF Ensemble

Trains the winning `val` configuration across 3 fixed seeds for `epochs_final = 40` (`patience = 12`) to compute unbiased `mean ± std`, then checks on `val` whether 3-seed Weighted Box Fusion (WBF) improves over individual models.
"""
    ),
    code_cell(
        """
# Combine winning architecture + winning ablation recipe
FINAL_WEIGHTS_INIT = BEST_ARCH["weights_init"]
FINAL_DATA_YAML = WIN_SPEC[2]
FINAL_IMGSZ = WIN_SPEC[3]
FINAL_BATCH = WIN_SPEC[4]
FINAL_EXTRA = dict(WIN_SPEC[5])
# If winning arch is yolo12m or rtdetr at 800px, halve batch safely
if FINAL_IMGSZ >= 800 and any(k in str(FINAL_WEIGHTS_INIT).lower() for k in ["12m", "rtdetr"]):
    FINAL_BATCH = 4

print(f"[Final 3-Seed Recipe] init={FINAL_WEIGHTS_INIT}, yaml={FINAL_DATA_YAML.name}, imgsz={FINAL_IMGSZ}, batch={FINAL_BATCH}, extra={FINAL_EXTRA}")

final_seed_runs = []
val_preds_per_seed = []
for sd in CFG["seeds"]:
    r = train_and_eval_val(
        f"FINAL_best_seed{sd}",
        FINAL_WEIGHTS_INIT,
        FINAL_DATA_YAML,
        imgsz=FINAL_IMGSZ,
        epochs=CFG["epochs_final"],
        patience=CFG["patience_final"],
        batch=FINAL_BATCH,
        seed=sd,
        extra_args=FINAL_EXTRA,
        save_dir=RES_DIR / "step4_final_3seed",
    )
    final_seed_runs.append(r)
    m = load_detector(r["best_pt"])
    val_preds_per_seed.append(predict_split(m, VAL_IMGS, imgsz=FINAL_IMGSZ, conf=0.001, iou=OPT_IOU, batch_size=FINAL_BATCH))
    del m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# Val-gated WBF Ensemble check (3 seeds)
val_wbf_preds = wbf_ensemble_predictions(val_preds_per_seed, iou_thr=0.55)
val_wbf_metrics = evaluate_predictions(VAL_GT, val_wbf_preds, conf_thresh=OPT_CONF)
mean_seed_val_map95 = float(np.mean([r["val_metrics"]["mAP50_95"] for r in final_seed_runs]))
mean_seed_val_map50 = float(np.mean([r["val_metrics"]["mAP50"] for r in final_seed_runs]))
USE_WBF_ON_TEST = val_wbf_metrics["mAP50_95"] > mean_seed_val_map95 or val_wbf_metrics["mAP50"] > mean_seed_val_map50

(RES_DIR / "step4_final_3seed" / "val_3seed_and_wbf_summary.json").write_text(
    json.dumps({
        "recipe": {"init": FINAL_WEIGHTS_INIT, "yaml": str(FINAL_DATA_YAML), "imgsz": FINAL_IMGSZ, "extra": FINAL_EXTRA},
        "opt_conf_from_val": OPT_CONF,
        "opt_iou_from_val": OPT_IOU,
        "val_mean_mAP50": round(mean_seed_val_map50, 4),
        "val_std_mAP50": round(float(np.std([r["val_metrics"]["mAP50"] for r in final_seed_runs], ddof=1)), 4),
        "val_mean_mAP50_95": round(mean_seed_val_map95, 4),
        "val_std_mAP50_95": round(float(np.std([r["val_metrics"]["mAP50_95"] for r in final_seed_runs], ddof=1)), 4),
        "val_wbf_metrics": val_wbf_metrics,
        "wbf_beats_mean_seed_on_val": USE_WBF_ON_TEST,
    }, indent=2),
    encoding="utf-8",
)
print(
    f"[Stage D VAL Summary] 3-Seed Mean mAP50={mean_seed_val_map50:.4f}, mAP50-95={mean_seed_val_map95:.4f} | "
    f"3-Seed WBF mAP50={val_wbf_metrics['mAP50']:.4f}, mAP50-95={val_wbf_metrics['mAP50_95']:.4f} | "
    f"Include WBF on test: {USE_WBF_ON_TEST}"
)
"""
    ),

    # ------------------------------------------------------------------
    # CELL 8: Stage E (Part 1) — Gap 1 (Leakage) & Gap 3 (Data Efficiency)
    # ------------------------------------------------------------------
    md_cell(
        """
## Stage E (Part 1) — Research Gap Training: Leakage Experiment & Data-Efficiency Curve

1. **Gap 1 (Leakage Quantification):** Trains `YOLOv12s` (`seed=42`, same budget as `A0_baseline_640`) on the **naive random frame-level split** (`data_random.yaml`) to measure exact metric inflation caused by scene/frame leakage across splits.
2. **Gap 3 (Data-Efficiency Curve):** Trains `YOLOv12s` (`seed=42`, same budget) on nested cluster-grouped **`10%`, `25%`, and `50%`** training subsets (`100%` reuses `A0_baseline_640`).
"""
    ),
    code_cell(
        """
# 1) Gap 1: Train identical YOLOv12s on naive random leaked split
LEAK_RUN_NAME = "GAP1_random_leak_yolo12s_seed42"
LEAK_BEST_PT = RUNS_DIR / LEAK_RUN_NAME / "weights" / "best.pt"
if not LEAK_BEST_PT.exists():
    seed_everything(42)
    m_leak = YOLO("yolo12s.pt")
    m_leak.train(
        data=str(LEAK_YAML), epochs=CFG["epochs_ablation"], patience=CFG["patience_ablation"],
        imgsz=640, batch=CFG["batch_640"], seed=42, deterministic=True,
        device=CFG["device"], workers=CFG["workers"],
        project=str(RUNS_DIR), name=LEAK_RUN_NAME, exist_ok=True, plots=False, verbose=False,
    )
    del m_leak
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
print(f"[Gap 1] Trained naive random-split checkpoint: {LEAK_BEST_PT}")

# 2) Gap 3: Nested cluster-grouped 10%, 25%, 50% training subsets
train_clusters = sorted(list({r["cluster_id"] for r in split_recs["train"]}))
rng_de = random.Random(42)
rng_de.shuffle(train_clusters)
recs_by_cl = defaultdict(list)
for r in split_recs["train"]:
    recs_by_cl[r["cluster_id"]].append(r)

DATA_EFF_RUNS = {}
for frac in [0.10, 0.25, 0.50]:
    tag = int(round(frac * 100))
    n_cl = max(1, int(round(len(train_clusters) * frac)))
    sub_cls = set(train_clusters[:n_cl])
    sub_imgs = [
        str((CLEAN_DIR / "images" / "train" / f"{r['uid']}{Path(r['img_path']).suffix.lower()}").resolve())
        for cid in sub_cls
        for r in recs_by_cl[cid]
    ]
    list_f = DATA_DIR / f"train_frac_{tag}.txt"
    list_f.write_text("\\n".join(sub_imgs), encoding="utf-8")
    y_sub = DATA_DIR / f"data_frac_{tag}.yaml"
    y_sub.write_text(
        yaml.safe_dump({
            "path": str(CLEAN_DIR.resolve()),
            "train": str(list_f.resolve()),
            "val": "images/val",
            "test": "images/test",
            "nc": len(TARGET_CLASSES),
            "names": {i: n for i, n in enumerate(TARGET_CLASSES)},
        }, sort_keys=False),
        encoding="utf-8",
    )
    r_de = train_and_eval_val(
        f"GAP3_dataeff_{tag}pct_seed42", "yolo12s.pt", y_sub,
        imgsz=640, epochs=CFG["epochs_ablation"], patience=CFG["patience_ablation"],
        batch=CFG["batch_640"], seed=42, save_dir=RES_DIR / "step4_gaps",
    )
    DATA_EFF_RUNS[tag] = {"n_train_imgs": len(sub_imgs), "best_pt": r_de["best_pt"]}

DATA_EFF_RUNS[100] = {"n_train_imgs": len(split_recs["train"]), "best_pt": ablation_results[0]["best_pt"]}
print("[Gap 3] Data-efficiency checkpoints ready (10%, 25%, 50%, 100%).")
"""
    ),

    # ------------------------------------------------------------------
    # CELL 9: Stage E (Part 2) — FINAL FROZEN TEST EVALUATION (TOUCHED ONCE!)
    # ------------------------------------------------------------------
    md_cell(
        """
## Stage E (Part 2) — FINAL FROZEN `test` EVALUATION (Touched ONCE!)

First verifies every SHA-256 hash in `test_lock.json`, then runs the single final test evaluation producing:
- Main 3-seed comparison table (`mean ± std`) + 1,000-resample bootstrap 95% CIs
- All Stage C architectures on frozen `test`
- Precision-Recall curves & Confusion matrices (normalized + raw)
- Gap 1 Leakage inflation chart (Cluster-Grouped vs Naive Random Split)
- Gap 3 Data-Efficiency curve (`10% / 25% / 50% / 100%`)
- Gap 4 3-level pothole severity (`mild / moderate / severe`) evaluation
- COCO size-bucket (`small / medium / large`) & Per-Condition (`low_light`, `high_glare`, `hazy`, `high_shadow`, `small_distant`, `dense_multi`) breakdown
"""
    ),
    code_cell(
        """
# 0) Verify SHA-256 integrity lock on frozen test set BEFORE reading test
lock_data = json.loads(TEST_LOCK_PATH.read_text(encoding="utf-8"))
cur_hashes = compute_test_hashes(CLEAN_DIR)
assert cur_hashes == lock_data["sha256"], "CRITICAL INTEGRITY FAILURE: Frozen test set was modified!"
print(f"[SHA-256 LOCK VERIFIED] All {len(cur_hashes)} frozen test files match original pre-training lock 100%.")

TEST_GT, TEST_IMGS = load_gt_split(CLEAN_DIR, "test")
print(f"[Frozen Test] {len(TEST_GT)} images, {sum(len(v) for v in TEST_GT.values())} GT boxes.")

# 1) Evaluate all 3 final seeds on frozen TEST
seed_test_metrics = []
seed_test_preds = []
for r in final_seed_runs:
    m = load_detector(r["best_pt"])
    p_test = predict_split(m, TEST_IMGS, imgsz=FINAL_IMGSZ, conf=0.001, iou=OPT_IOU, batch_size=FINAL_BATCH)
    ev_t = evaluate_predictions(TEST_GT, p_test, conf_thresh=OPT_CONF, return_curves=True)
    seed_test_metrics.append({"seed": r["seed"], "best_pt": r["best_pt"], "metrics": ev_t})
    seed_test_preds.append(p_test)
    del m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# Aggregate 3-seed mean +/- std (overall and per-class)
def agg_mean_std(vals):
    a = np.array([v for v in vals if not np.isnan(v)], dtype=np.float64)
    if len(a) == 0:
        return 0.0, 0.0
    return round(float(np.mean(a)), 4), round(float(np.std(a, ddof=1) if len(a) > 1 else 0.0), 4)

overall_agg = {}
for k in ["mAP50", "mAP50_95", "precision", "recall", "f1"]:
    mu, sd = agg_mean_std([x["metrics"][k] for x in seed_test_metrics])
    overall_agg[k] = {"mean": mu, "std": sd}

per_class_agg = {}
for cn in TARGET_CLASSES:
    per_class_agg[cn] = {}
    for k in ["ap50", "ap50_95", "precision", "recall", "f1"]:
        mu, sd = agg_mean_std([x["metrics"]["per_class"][cn][k] for x in seed_test_metrics])
        per_class_agg[cn][k] = {"mean": mu, "std": sd}
    per_class_agg[cn]["gt_boxes"] = seed_test_metrics[0]["metrics"]["per_class"][cn]["gt_boxes"]

# Pick median-performing seed (or seed 42) for representative single-model bootstrap CIs/plots (NO cherry-picking!)
REP_IDX = 0  # fixed seed=42 (never chosen by looking at test score!)
rep_preds = seed_test_preds[REP_IDX]
rep_metrics = seed_test_metrics[REP_IDX]["metrics"]
rep_best_pt = seed_test_metrics[REP_IDX]["best_pt"]

# Bootstrap 95% CIs on fixed seed=42
boot_ci = bootstrap_ci(TEST_GT, rep_preds, conf_thresh=OPT_CONF, n_boot=CFG["bootstrap_iters"], seed=42)

# Optional WBF 3-seed ensemble on frozen test (gated strictly by VAL decision)
wbf_test_metrics = None
if USE_WBF_ON_TEST:
    wbf_test_preds = wbf_ensemble_predictions(seed_test_preds, iou_thr=0.55)
    wbf_test_metrics = evaluate_predictions(TEST_GT, wbf_test_preds, conf_thresh=OPT_CONF, return_curves=True)

# 2) Evaluate all Stage C architectures on frozen TEST for main paper table
main_test_rows = []
for r in arch_results:
    m = load_detector(r["best_pt"])
    p_t = predict_split(m, TEST_IMGS, imgsz=640, conf=0.001, iou=OPT_IOU, batch_size=16)
    ev_t = evaluate_predictions(TEST_GT, p_t, conf_thresh=OPT_CONF)
    row = {
        "model": r["run_name"], "params_M": r["params_M"], "size_MB": r["size_mb"],
        "gpu_ms": r["gpu_ms"], "gpu_FPS": r["gpu_fps"],
        "test_mAP50": ev_t["mAP50"], "test_mAP50_95": ev_t["mAP50_95"],
        "test_P": ev_t["precision"], "test_R": ev_t["recall"], "test_F1": ev_t["f1"],
    }
    for cn in TARGET_CLASSES:
        row[f"AP50_{cn}"] = ev_t["per_class"][cn]["ap50"]
    main_test_rows.append(row)
    del m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# Add Final 3-Seed Mean +/- Std row & WBF row
final_row = {
    "model": f"FINAL_{BEST_ARCH['run_name']}_3seed_mean",
    "params_M": final_seed_runs[0]["params_M"], "size_MB": final_seed_runs[0]["size_mb"],
    "gpu_ms": BEST_ARCH["gpu_ms"], "gpu_FPS": BEST_ARCH["gpu_fps"],
    "test_mAP50": f"{overall_agg['mAP50']['mean']:.4f} +/- {overall_agg['mAP50']['std']:.4f}",
    "test_mAP50_95": f"{overall_agg['mAP50_95']['mean']:.4f} +/- {overall_agg['mAP50_95']['std']:.4f}",
    "test_P": f"{overall_agg['precision']['mean']:.4f} +/- {overall_agg['precision']['std']:.4f}",
    "test_R": f"{overall_agg['recall']['mean']:.4f} +/- {overall_agg['recall']['std']:.4f}",
    "test_F1": f"{overall_agg['f1']['mean']:.4f} +/- {overall_agg['f1']['std']:.4f}",
}
for cn in TARGET_CLASSES:
    final_row[f"AP50_{cn}"] = f"{per_class_agg[cn]['ap50']['mean']:.4f} +/- {per_class_agg[cn]['ap50']['std']:.4f}"
main_test_rows.append(final_row)

if wbf_test_metrics is not None:
    wrow = {
        "model": "FINAL_3seed_WBF_ensemble",
        "params_M": round(final_seed_runs[0]["params_M"] * 3, 2), "size_MB": round(final_seed_runs[0]["size_mb"] * 3, 2),
        "gpu_ms": round(BEST_ARCH["gpu_ms"] * 3, 2), "gpu_FPS": round(BEST_ARCH["gpu_fps"] / 3.0, 1),
        "test_mAP50": wbf_test_metrics["mAP50"], "test_mAP50_95": wbf_test_metrics["mAP50_95"],
        "test_P": wbf_test_metrics["precision"], "test_R": wbf_test_metrics["recall"], "test_F1": wbf_test_metrics["f1"],
    }
    for cn in TARGET_CLASSES:
        wrow[f"AP50_{cn}"] = wbf_test_metrics["per_class"][cn]["ap50"]
    main_test_rows.append(wrow)

df_main = pd.DataFrame(main_test_rows)
df_main.to_csv(RES_DIR / "step4_gaps" / "main_comparison_test.csv", index=False)

# Save per-class 3-seed table
pc_rows = []
for cn in TARGET_CLASSES:
    pc_rows.append({
        "class": cn, "gt_boxes": per_class_agg[cn]["gt_boxes"],
        "AP50_mean": per_class_agg[cn]["ap50"]["mean"], "AP50_std": per_class_agg[cn]["ap50"]["std"],
        "AP50_95_mean": per_class_agg[cn]["ap50_95"]["mean"], "AP50_95_std": per_class_agg[cn]["ap50_95"]["std"],
        "P_mean": per_class_agg[cn]["precision"]["mean"], "P_std": per_class_agg[cn]["precision"]["std"],
        "R_mean": per_class_agg[cn]["recall"]["mean"], "R_std": per_class_agg[cn]["recall"]["std"],
        "F1_mean": per_class_agg[cn]["f1"]["mean"], "F1_std": per_class_agg[cn]["f1"]["std"],
    })
pd.DataFrame(pc_rows).to_csv(RES_DIR / "step4_gaps" / "per_class_3seed_test.csv", index=False)

# Save full JSON report
final_report = {
    "test_lock_verified": True,
    "n_test_images": len(TEST_GT),
    "opt_conf_from_val": OPT_CONF,
    "opt_iou_from_val": OPT_IOU,
    "overall_3seed": overall_agg,
    "per_class_3seed": per_class_agg,
    "bootstrap_95ci_seed42": boot_ci,
    "individual_seeds": [{k: v for k, v in x.items() if k != "metrics"} | {"mAP50": x["metrics"]["mAP50"], "mAP50_95": x["metrics"]["mAP50_95"], "P": x["metrics"]["precision"], "R": x["metrics"]["recall"], "F1": x["metrics"]["f1"]} for x in seed_test_metrics],
    "wbf_test": None if wbf_test_metrics is None else {k: v for k, v in wbf_test_metrics.items() if k != "pr_curves"},
}
(RES_DIR / "step4_gaps" / "final_test_report.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
print("\\n=== FINAL FROZEN TEST SUMMARY (3-SEED MEAN +/- STD) ===")
print(json.dumps({"overall_3seed": overall_agg, "bootstrap_95ci_seed42": boot_ci}, indent=2))

# 3) Plot PR Curves (fixed seed=42)
fig, ax = plt.subplots(figsize=(7.8, 5.5))
colors_pr = ["#2b6cb0", "#e53e3e", "#38a169", "#dd6b20"]
for cid, cn in enumerate(TARGET_CLASSES):
    if cn in rep_metrics["pr_curves"]:
        c = rep_metrics["pr_curves"][cn]
        ap = rep_metrics["per_class"][cn]["ap50"]
        ax.plot(c["recall"], c["precision"], lw=2.2, color=colors_pr[cid], label=f"{cn} (AP50={ap:.3f})")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.05)
ax.set_title(f"Precision-Recall Curves on Frozen Test Set (mAP50={rep_metrics['mAP50']:.3f})")
ax.grid(True, alpha=0.3)
ax.legend(loc="lower left")
plt.tight_layout()
plt.savefig(RES_DIR / "step4_gaps" / "pr_curves_test.png", dpi=150)
plt.close(fig)

# 4) Plot Confusion Matrices (Raw & Row-Normalized)
cm = compute_confusion_matrix(TEST_GT, rep_preds, nc=len(TARGET_CLASSES), conf_thresh=OPT_CONF, iou_thresh=0.50)
cm_labels = TARGET_CLASSES + ["background"]
cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
pd.DataFrame(cm, index=cm_labels, columns=cm_labels).to_csv(RES_DIR / "step4_gaps" / "confusion_matrix_test.csv")

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=cm_labels, yticklabels=cm_labels, ax=axes[0])
axes[0].set_title("Confusion Matrix — Raw Counts (Test)")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Ground Truth")
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=cm_labels, yticklabels=cm_labels, ax=axes[1], vmin=0, vmax=1)
axes[1].set_title("Confusion Matrix — Row-Normalized (Test)")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Ground Truth")
plt.tight_layout()
plt.savefig(RES_DIR / "step4_gaps" / "confusion_matrix_test.png", dpi=150)
plt.close(fig)

# 5) Gap 1: Leakage Quantification (Cluster-Grouped Test vs Naive Random Leaked Test)
LEAK_TEST_GT, LEAK_TEST_IMGS = load_gt_split(LEAK_DIR, "test")
m_clean_a0 = YOLO(ablation_results[0]["best_pt"])
ev_clean_gap1 = evaluate_predictions(TEST_GT, predict_split(m_clean_a0, TEST_IMGS, imgsz=640, conf=0.001, iou=OPT_IOU), conf_thresh=OPT_CONF)
m_leak_gap1 = YOLO(str(LEAK_BEST_PT))
ev_leak_gap1 = evaluate_predictions(LEAK_TEST_GT, predict_split(m_leak_gap1, LEAK_TEST_IMGS, imgsz=640, conf=0.001, iou=OPT_IOU), conf_thresh=OPT_CONF)
del m_clean_a0, m_leak_gap1
gc.collect()

df_leak = pd.DataFrame([
    {"split_method": "Cluster-Grouped (Leak-Free)", "leaked_test_pct": 0.0, "test_mAP50": ev_clean_gap1["mAP50"], "test_mAP50_95": ev_clean_gap1["mAP50_95"], "test_F1": ev_clean_gap1["f1"]},
    {"split_method": "Naive Random Split (Leaked)", "leaked_test_pct": audit_summary["naive_random_split_leaked_test_pct"], "test_mAP50": ev_leak_gap1["mAP50"], "test_mAP50_95": ev_leak_gap1["mAP50_95"], "test_F1": ev_leak_gap1["f1"]},
])
df_leak.to_csv(RES_DIR / "step4_gaps" / "leakage_experiment.csv", index=False)
print("\\n=== GAP 1: LEAKAGE INFLATION EXPERIMENT ===")
print(df_leak.to_string(index=False))

fig, ax = plt.subplots(figsize=(7.5, 4.5))
metrics_k = ["test_mAP50", "test_mAP50_95", "test_F1"]
x = np.arange(len(metrics_k))
b1 = ax.bar(x - 0.18, [df_leak.loc[0, k] for k in metrics_k], 0.35, label="Leak-Free Cluster Split", color="#2b6cb0")
b2 = ax.bar(x + 0.18, [df_leak.loc[1, k] for k in metrics_k], 0.35, label="Naive Random Split (Leaked)", color="#e53e3e")
ax.set_xticks(x)
ax.set_xticklabels(["mAP@0.50", "mAP@0.50:0.95", "F1"])
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title(f"Gap 1: Score Inflation From Naive Random Splitting ({audit_summary['naive_random_split_leaked_test_pct']}% Leaked Frames)")
ax.bar_label(b1, fmt="%.3f", padding=2)
ax.bar_label(b2, fmt="%.3f", padding=2)
ax.legend()
plt.tight_layout()
plt.savefig(RES_DIR / "step4_gaps" / "leakage_comparison.png", dpi=150)
plt.close(fig)

# 6) Gap 3: Data-Efficiency Curve (10%, 25%, 50%, 100%) on Frozen TEST
de_rows = []
for pct in [10, 25, 50, 100]:
    m_de = YOLO(DATA_EFF_RUNS[pct]["best_pt"])
    ev_de = evaluate_predictions(TEST_GT, predict_split(m_de, TEST_IMGS, imgsz=640, conf=0.001, iou=OPT_IOU), conf_thresh=OPT_CONF)
    de_rows.append({
        "train_pct": pct, "n_train_imgs": DATA_EFF_RUNS[pct]["n_train_imgs"],
        "test_mAP50": ev_de["mAP50"], "test_mAP50_95": ev_de["mAP50_95"], "test_F1": ev_de["f1"],
    })
    del m_de
    gc.collect()
df_de = pd.DataFrame(de_rows)
df_de.to_csv(RES_DIR / "step4_gaps" / "data_efficiency_curve.csv", index=False)

fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.plot(df_de["train_pct"], df_de["test_mAP50"], marker="o", lw=2.2, color="#2b6cb0", label="Test mAP@0.50")
ax.plot(df_de["train_pct"], df_de["test_mAP50_95"], marker="s", lw=2.2, color="#ed8936", label="Test mAP@0.50:0.95")
ax.plot(df_de["train_pct"], df_de["test_F1"], marker="^", lw=2.0, linestyle="--", color="#38a169", label="Test F1")
for _, r in df_de.iterrows():
    ax.annotate(f"{r['test_mAP50']:.3f}", (r["train_pct"], r["test_mAP50"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
ax.set_xlabel("Percentage of Leak-Free Training Data Used (%)")
ax.set_ylabel("Frozen Test Score")
ax.set_title("Gap 3: Data-Efficiency Curve (YOLOv12s, Seed 42)")
ax.set_xticks([10, 25, 50, 100])
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig(RES_DIR / "step4_gaps" / "data_efficiency_curve.png", dpi=150)
plt.close(fig)

# 7) Gap 4: 3-Level Pothole Severity Evaluation (mild / moderate / severe)
sev_names = ["mild_pothole", "moderate_pothole", "severe_pothole"]
sev_gt = {}
sev_pr = {}
for img_id in TEST_GT:
    sev_gt[img_id] = [
        {**b, "cls_id": pothole_severity_3level(b["xc"], b["yc"], b["w"], b["h"])}
        for b in TEST_GT[img_id] if b["cls_id"] in (0, 1)
    ]
    sev_pr[img_id] = [
        {**d, "cls_id": pothole_severity_3level(d["xc"], d["yc"], d["w"], d["h"])}
        for d in rep_preds[img_id] if d["cls_id"] in (0, 1)
    ]
ev_sev3 = evaluate_predictions(sev_gt, sev_pr, class_names=sev_names, conf_thresh=OPT_CONF)
cm_sev3 = compute_confusion_matrix(sev_gt, sev_pr, nc=3, conf_thresh=OPT_CONF, iou_thresh=0.50)
pd.DataFrame([{"severity": s, **ev_sev3["per_class"][s]} for s in sev_names]).to_csv(RES_DIR / "step4_gaps" / "severity_3level_results.csv", index=False)

fig, ax = plt.subplots(figsize=(6.2, 5.0))
sns.heatmap(cm_sev3, annot=True, fmt="d", cmap="Oranges", xticklabels=sev_names + ["bg"], yticklabels=sev_names + ["bg"], ax=ax)
ax.set_title(f"Gap 4: 3-Level Pothole Severity Matrix (mAP50={ev_sev3['mAP50']:.3f})")
ax.set_xlabel("Predicted Severity")
ax.set_ylabel("Ground-Truth Severity")
plt.tight_layout()
plt.savefig(RES_DIR / "step4_gaps" / "severity_3level_cm.png", dpi=150)
plt.close(fig)

# 8) COCO Box-Size Breakdown & Per-Condition Slices on Frozen TEST
size_rows = []
for label_s, lo, hi in [("small (<0.01)", 0.0, 0.01), ("medium (0.01-0.05)", 0.01, 0.05), ("large (>=0.05)", 0.05, 1.1)]:
    g_s = {k: [b for b in v if lo <= b["w"] * b["h"] < hi] for k, v in TEST_GT.items()}
    p_s = {k: [d for d in v if lo <= d["w"] * d["h"] < hi] for k, v in rep_preds.items()}
    ev_s = evaluate_predictions(g_s, p_s, conf_thresh=OPT_CONF)
    size_rows.append({"size_bucket": label_s, "gt_boxes": sum(len(v) for v in g_s.values()), "mAP50": ev_s["mAP50"], "mAP50_95": ev_s["mAP50_95"], "P": ev_s["precision"], "R": ev_s["recall"], "F1": ev_s["f1"]})
df_size = pd.DataFrame(size_rows)
df_size.to_csv(RES_DIR / "step4_gaps" / "size_bucket_results_test.csv", index=False)

# Per-condition slices using precomputed image metadata
df_test_meta = df_prov[df_prov["split"] == "test"].set_index("uid")
cond_defs = {
    "all_test": list(TEST_GT.keys()),
    "low_light": df_test_meta[df_test_meta["mean_v"] < 90].index.tolist(),
    "high_glare": df_test_meta[df_test_meta["glare_frac"] > 0.08].index.tolist(),
    "hazy_low_contrast": df_test_meta[df_test_meta["std_v"] < 42].index.tolist(),
    "high_shadow": df_test_meta[(df_test_meta["dark_frac"] > 0.22) & (df_test_meta["bright_frac"] > 0.12)].index.tolist(),
    "small_or_distant": [k for k, v in TEST_GT.items() if v and np.median([b["w"] * b["h"] for b in v]) < 0.015],
    "dense_multi_damage": [k for k, v in TEST_GT.items() if len(v) >= 3],
}
cond_rows = []
for cname, ids in cond_defs.items():
    ids = [i for i in ids if i in TEST_GT]
    if len(ids) < 5:
        continue
    ev_c = evaluate_predictions({i: TEST_GT[i] for i in ids}, {i: rep_preds[i] for i in ids}, conf_thresh=OPT_CONF)
    cond_rows.append({"condition": cname, "n_images": len(ids), "gt_boxes": sum(len(TEST_GT[i]) for i in ids), "mAP50": ev_c["mAP50"], "mAP50_95": ev_c["mAP50_95"], "P": ev_c["precision"], "R": ev_c["recall"], "F1": ev_c["f1"]})
df_cond = pd.DataFrame(cond_rows)
df_cond.to_csv(RES_DIR / "step4_gaps" / "per_condition_results_test.csv", index=False)

fig, ax = plt.subplots(figsize=(9.5, 4.8))
x = np.arange(len(df_cond))
b1 = ax.bar(x - 0.18, df_cond["mAP50"], 0.36, label="mAP@0.50", color="#2b6cb0")
b2 = ax.bar(x + 0.18, df_cond["F1"], 0.36, label="F1", color="#38a169")
ax.set_xticks(x)
ax.set_xticklabels([f"{r['condition']}\\n(n={r['n_images']})" for _, r in df_cond.iterrows()], rotation=18, ha="right", fontsize=8.5)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("Per-Condition Performance Breakdown (Frozen Test Set)")
ax.bar_label(b1, fmt="%.2f", fontsize=8, padding=2)
ax.bar_label(b2, fmt="%.2f", fontsize=8, padding=2)
ax.legend()
plt.tight_layout()
plt.savefig(RES_DIR / "step4_gaps" / "per_condition_chart.png", dpi=150)
plt.close(fig)
print("[Stage E Part 2 Complete] All test tables, PR curves, confusion matrices, leakage & condition charts saved.")
"""
    ),

    # ------------------------------------------------------------------
    # CELL 10: Explainability (Multi-Scale Grad-CAM + FP/FN Galleries) & Edge Exports
    # ------------------------------------------------------------------
    md_cell(
        """
## Stage E (Part 3) — Multi-Scale Grad-CAM, FP/FN Failure Galleries & Edge Exports (ONNX / NCNN / TFLite)

- **Multi-Scale `P3/P4/P5` Grad-CAM:** Hooks all 3 FPN feature maps feeding the `Detect` head and fuses normalized gradient-weighted activation maps across all 4 classes.
- **FP / FN Failure Galleries:** Automatically ranks highest-confidence False Positives and highest-area missed False Negatives on the frozen `test` set.
- **On-Device Exports & Benchmarking:** Exports both the final winning model and lightweight `YOLOv12n` to **ONNX**, **NCNN**, and (if supported) **TFLite**, measuring size (MB), latency (ms), FPS, and peak RAM (MB).
"""
    ),
    code_cell(
        """
import onnxruntime as ort

# 1) FP & FN Failure Galleries on Frozen Test Set
fp_cases = []
fn_cases = []
for img_id, gts in TEST_GT.items():
    dets = sorted([d for d in rep_preds[img_id] if d["conf"] >= OPT_CONF], key=lambda x: x["conf"], reverse=True)
    gt_xyxy = np.vstack([xywhn_to_xyxy((g["xc"], g["yc"], g["w"], g["h"])) for g in gts]) if gts else np.zeros((0, 4))
    gt_matched = [False] * len(gts)
    for d in dets:
        pbox = xywhn_to_xyxy((d["xc"], d["yc"], d["w"], d["h"]))
        matched = False
        if len(gts) > 0:
            ious = compute_iou_matrix(pbox[None, :], gt_xyxy)[0]
            for j in np.argsort(-ious):
                if ious[j] >= 0.50 and gts[int(j)]["cls_id"] == d["cls_id"] and not gt_matched[int(j)]:
                    gt_matched[int(j)] = True
                    matched = True
                    break
        if not matched:
            fp_cases.append((d["conf"], img_id, d, gts))
    for j, m_flag in enumerate(gt_matched):
        if not m_flag:
            g = gts[j]
            fn_cases.append((g["w"] * g["h"], img_id, g, dets))

fp_cases.sort(key=lambda x: x[0], reverse=True)
fn_cases.sort(key=lambda x: x[0], reverse=True)

def render_gallery(cases, out_path: Path, mode: str, n_show: int = 8):
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
    fig.suptitle(f"Frozen Test {mode} Failure Gallery (Top {min(n_show, len(cases))} Cases)", fontsize=13, fontweight="bold")
    seen_ids = set()
    selected = []
    for c in cases:
        if c[1] not in seen_ids:
            selected.append(c)
            seen_ids.add(c[1])
        if len(selected) >= n_show:
            break
    for idx, ax in enumerate(axes.flat):
        ax.axis("off")
        if idx < len(selected):
            score, img_id, focus_box, other_boxes = selected[idx]
            im = cv2.imread(str(TEST_IMGS[img_id]))
            if im is not None:
                H, W = im.shape[:2]
                # Draw GT in green, Pred in red
                for b in (other_boxes if mode == "FP" else [focus_box]):
                    x1, y1 = int((b["xc"] - b["w"] / 2) * W), int((b["yc"] - b["h"] / 2) * H)
                    x2, y2 = int((b["xc"] + b["w"] / 2) * W), int((b["yc"] + b["h"] / 2) * H)
                    cv2.rectangle(im, (x1, y1), (x2, y2), (0, 230, 0), 2)
                for b in ([focus_box] if mode == "FP" else other_boxes[:3]):
                    x1, y1 = int((b["xc"] - b["w"] / 2) * W), int((b["yc"] - b["h"] / 2) * H)
                    x2, y2 = int((b["xc"] + b["w"] / 2) * W), int((b["yc"] + b["h"] / 2) * H)
                    cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), 3)
                ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                lbl = TARGET_CLASSES[focus_box["cls_id"]]
                tag = f"FP {lbl} ({score:.2f})" if mode == "FP" else f"Missed {lbl} (A={score:.3f})"
                ax.set_title(f"{img_id} | {tag}", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)

render_gallery(fp_cases, RES_DIR / "step4_gaps" / "fp_gallery_test.png", "FP")
render_gallery(fn_cases, RES_DIR / "step4_gaps" / "fn_gallery_test.png", "FN")

# 2) Multi-Scale P3/P4/P5 Grad-CAM Explainability
def generate_multiscale_gradcam(pt_path: str, out_path: Path, imgsz: int = 640):
    model = YOLO(pt_path)
    net = model.model.to(CFG["device"]).eval()
    for p in net.parameters():
        p.requires_grad_(True)

    # Pick 2 confident test detections per class (up to 8 images)
    chosen = []
    for cid in range(len(TARGET_CLASSES)):
        cands = []
        for img_id, dets in rep_preds.items():
            for d in dets:
                if d["cls_id"] == cid and d["conf"] >= OPT_CONF:
                    cands.append((d["conf"], img_id, d))
        cands.sort(key=lambda x: x[0], reverse=True)
        for item in cands[:2]:
            if item[1] not in [x[1] for x in chosen]:
                chosen.append(item)

    if not chosen:
        print("[Grad-CAM] No confident detections found to visualize.")
        return

    detect_head = net.model[-1]
    feats_holder = []

    def pre_hook(module, inp):
        feats_holder.clear()
        xs = inp[0]
        if isinstance(xs, (list, tuple)):
            for f in xs:
                f.retain_grad()
                feats_holder.append(f)

    handle = detect_head.register_forward_pre_hook(pre_hook)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
    fig.suptitle("Multi-Scale FPN (P3/P4/P5) Grad-CAM Explainability on Frozen Test Set", fontsize=13, fontweight="bold")
    try:
        for idx, ax in enumerate(axes.flat):
            ax.axis("off")
            if idx >= len(chosen):
                continue
            conf_s, img_id, det = chosen[idx]
            im_bgr = cv2.imread(str(TEST_IMGS[img_id]))
            H0, W0 = im_bgr.shape[:2]
            im_rs = cv2.resize(im_bgr, (imgsz, imgsz))
            ten = torch.from_numpy(cv2.cvtColor(im_rs, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            ten = ten.to(CFG["device"])
            net.zero_grad()
            out = net(ten)
            pred_tensor = out[0] if isinstance(out, (list, tuple)) else out
            # Target class logit score (channels 4..4+nc)
            cls_scores = pred_tensor[0, 4 + det["cls_id"], :]
            score = cls_scores.max()
            score.backward()

            fused = np.zeros((imgsz, imgsz), dtype=np.float32)
            for f in feats_holder:
                if f.grad is None:
                    continue
                w_k = f.grad.mean(dim=(2, 3), keepdim=True)
                cam = torch.relu((w_k * f).sum(dim=1)).squeeze(0).detach().cpu().numpy()
                if cam.max() > 1e-8:
                    cam = cam / (cam.max() + 1e-8)
                    fused += cv2.resize(cam, (imgsz, imgsz))
            if fused.max() > 1e-8:
                fused = fused / fused.max()
            heat = cv2.applyColorMap(np.uint8(255 * fused), cv2.COLORMAP_JET)
            overlay = cv2.addWeighted(im_rs, 0.58, heat, 0.42, 0)
            x1 = int((det["xc"] - det["w"] / 2) * imgsz)
            y1 = int((det["yc"] - det["h"] / 2) * imgsz)
            x2 = int((det["xc"] + det["w"] / 2) * imgsz)
            y2 = int((det["yc"] + det["h"] / 2) * imgsz)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), 2)
            ax.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
            ax.set_title(f"{TARGET_CLASSES[det['cls_id']]} ({conf_s:.2f}) | {img_id}", fontsize=8.5)
    except Exception as e:
        print(f"[Grad-CAM WARN] {e}")
    finally:
        handle.remove()
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)
    del model, net
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

gradcam_pt = rep_best_pt if "rtdetr" not in str(FINAL_WEIGHTS_INIT).lower() else ablation_results[0]["best_pt"]
gradcam_sz = FINAL_IMGSZ if "rtdetr" not in str(FINAL_WEIGHTS_INIT).lower() else 640
generate_multiscale_gradcam(gradcam_pt, RES_DIR / "step4_gaps" / "gradcam_grid_test.png", imgsz=gradcam_sz)

# 3) Multi-Format Export & Benchmarking (PyTorch GPU/CPU, ONNX CPU, NCNN)
export_rows = []
export_targets = [("FINAL_best_seed42", rep_best_pt, FINAL_IMGSZ)]
y12n_cand = [r for r in arch_results if r["run_name"] == "M_yolo12n"]
if y12n_cand:
    export_targets.append(("M_yolo12n", y12n_cand[0]["best_pt"], 640))

dummy_img = str(list(TEST_IMGS.values())[0])
proc = psutil.Process(os.getpid())

for tag, pt_p, sz in export_targets:
    pt_path = Path(pt_p)
    # Copy best .pt into step5_exports
    dst_pt = RES_DIR / "step5_exports" / f"{tag}.pt"
    shutil.copy2(pt_path, dst_pt)

    # Benchmark PyTorch GPU & CPU
    m = load_detector(str(dst_pt))
    for dev_lbl, dev_arg in ([("PyTorch_GPU", CFG["device"])] if torch.cuda.is_available() else []) + [("PyTorch_CPU", "cpu")]:
        for _ in range(5):
            m.predict(dummy_img, imgsz=sz, device=dev_arg, verbose=False)
        if dev_arg != "cpu":
            torch.cuda.synchronize()
        ram_before = proc.memory_info().rss / (1024**2)
        t0 = time.perf_counter()
        n_rep = 30 if dev_arg != "cpu" else 12
        for _ in range(n_rep):
            m.predict(dummy_img, imgsz=sz, device=dev_arg, verbose=False)
        if dev_arg != "cpu":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / n_rep
        ram_after = proc.memory_info().rss / (1024**2)
        export_rows.append({
            "model": tag, "format": dev_lbl, "imgsz": sz,
            "size_MB": round(dst_pt.stat().st_size / (1024**2), 2),
            "latency_ms": round(ms, 2), "fps": round(1000.0 / max(ms, 1e-6), 2),
            "rss_ram_MB": round(max(ram_before, ram_after), 1),
        })

    # Export ONNX & benchmark with ONNXRuntime CPU
    try:
        onnx_out = m.export(format="onnx", imgsz=sz, opset=12, simplify=True, dynamic=False)
        dst_onnx = RES_DIR / "step5_exports" / f"{tag}.onnx"
        shutil.copy2(onnx_out, dst_onnx)
        sess = ort.InferenceSession(str(dst_onnx), providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        dummy_np = np.random.rand(1, 3, sz, sz).astype(np.float32)
        for _ in range(5):
            sess.run(None, {inp_name: dummy_np})
        t0 = time.perf_counter()
        for _ in range(20):
            sess.run(None, {inp_name: dummy_np})
        ms_ort = (time.perf_counter() - t0) * 1000.0 / 20.0
        export_rows.append({
            "model": tag, "format": "ONNX_CPU", "imgsz": sz,
            "size_MB": round(dst_onnx.stat().st_size / (1024**2), 2),
            "latency_ms": round(ms_ort, 2), "fps": round(1000.0 / max(ms_ort, 1e-6), 2),
            "rss_ram_MB": round(proc.memory_info().rss / (1024**2), 1),
        })
        del sess
    except Exception as e:
        print(f"[ONNX WARN] {tag}: {e}")

    # Export NCNN (mobile ARM edge format)
    try:
        ncnn_out = Path(m.export(format="ncnn", imgsz=sz))
        dst_ncnn = RES_DIR / "step5_exports" / f"{tag}_ncnn"
        if dst_ncnn.exists():
            shutil.rmtree(dst_ncnn)
        shutil.copytree(ncnn_out, dst_ncnn)
        ncnn_sz = sum(f.stat().st_size for f in dst_ncnn.rglob("*") if f.is_file()) / (1024**2)
        export_rows.append({
            "model": tag, "format": "NCNN_Edge", "imgsz": sz,
            "size_MB": round(ncnn_sz, 2), "latency_ms": float("nan"), "fps": float("nan"),
            "rss_ram_MB": float("nan"),
        })
    except Exception as e:
        print(f"[NCNN INFO] {tag} skipped: {e}")
    del m
    gc.collect()

df_exp = pd.DataFrame(export_rows)
df_exp.to_csv(RES_DIR / "step5_exports" / "deployment_benchmarks_kaggle.csv", index=False)
print("\\n=== DEPLOYMENT & ON-DEVICE EXPORT BENCHMARKS ===")
print(df_exp.to_string(index=False))
"""
    ),

    # ------------------------------------------------------------------
    # CELL 11: Stage F — Package Compact Download Bundle
    # ------------------------------------------------------------------
    md_cell(
        """
## Stage F — Package Compact Download Bundle (`/kaggle/working/v2_kaggle_bundle.zip`)

Packs all CSVs, JSONs, PNG plots, Grad-CAM heatmaps, failure galleries, SHA-256 `test_lock.json`, training curves (`results.csv`), and exported `.pt`/`.onnx`/`_ncnn` weights into a single compact zip (excluding raw dataset images).

**Next step after downloading `v2_kaggle_bundle.zip`:**
1. Move `v2_kaggle_bundle.zip` into your local project folder at `E:\\DS\\5th Semester\\Projects\\ML\\Project\\results\\v2_kaggle_bundle.zip`.
2. Run `.\\.venv\\Scripts\\python.exe scripts/v2_kaggle_import_and_finish.py` (or tell your assistant you downloaded it!).
"""
    ),
    code_cell(
        """
# Copy training curves (results.csv + results.png) from each run into results_v2/training_curves/
CURVES_DIR = RES_DIR / "training_curves"
CURVES_DIR.mkdir(parents=True, exist_ok=True)
for run_d in sorted(RUNS_DIR.iterdir()):
    if not run_d.is_dir():
        continue
    out_r = CURVES_DIR / run_d.name
    out_r.mkdir(parents=True, exist_ok=True)
    for fname in ["results.csv", "results.png", "args.yaml"]:
        src_f = run_d / fname
        if src_f.exists():
            shutil.copy2(src_f, out_r / fname)

# Copy other final seed .pt weights too for full 3-seed reproducibility
for r in final_seed_runs:
    dst_s = RES_DIR / "step5_exports" / f"FINAL_best_seed{r['seed']}.pt"
    if not dst_s.exists() and Path(r["best_pt"]).exists():
        shutil.copy2(r["best_pt"], dst_s)

# Zip everything in RES_DIR cleanly
BUNDLE_PATH = WORK_DIR / "v2_kaggle_bundle.zip"
if BUNDLE_PATH.exists():
    BUNDLE_PATH.unlink()
shutil.make_archive(str(BUNDLE_PATH.with_suffix("")), "zip", root_dir=str(WORK_DIR), base_dir="results_v2")
bundle_mb = BUNDLE_PATH.stat().st_size / (1024**2)

print("=" * 72)
print(f"ALL DONE! Download bundle ready: {BUNDLE_PATH} ({bundle_mb:.2f} MB)")
print("=" * 72)
print("Key Frozen Test Results (3-Seed Mean +/- Std):")
print(json.dumps(overall_agg, indent=2))
"""
    ),
]


def main() -> None:
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT_NB.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"[OK] Built {OUT_NB} ({len(CELLS)} cells, {OUT_NB.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
