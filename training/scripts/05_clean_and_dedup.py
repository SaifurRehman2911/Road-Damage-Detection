"""
05_clean_and_dedup.py
Phase 1 Step 6: Cleans raw Pakistani road images and deduplicates using perceptual hashing (pHash).

Quality filters:
  1. Readable RGB image & minimum resolution (width >= 320, height >= 240, valid aspect ratio)
  2. Sharpness via Laplacian variance (rejects motion-blurred / out-of-focus frames)
  3. Exposure / brightness (rejects too-dark night/black frames and washed-out frames)
  4. Road-scene relevance filter (rejects maps, diagrams, graphics, indoor/non-road photos)

Perceptual hash deduplication (64-bit pHash):
  - Computes Hamming distances across all passing images.
  - Empirically justifies the chosen Hamming threshold by saving a distribution plot
    and a visual montage of real image pairs across distance buckets (0-4, 5-8, 9-12, 13-16).
  - Clusters near-duplicates via Union-Find, keeps duplicate groups together in
    results/phase1/duplicate_groups.csv, and retains the sharpest representative per group.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from utils_io import load_config, write_sources_all


def compute_road_scene_score(bgr: np.ndarray) -> tuple[float, dict[str, float]]:
    """
    Heuristic road-scene relevance score in [0, 1] designed to reject
    maps, icons, solid-color diagrams, indoor portraits, and pure sky/wall shots
    while keeping asphalt, concrete, wet, and unpaved Pakistani roads.
    """
    small = cv2.resize(bgr, (256, 192), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape
    lower = hsv[int(h * 0.55):, :, :]       # lower 45% -> road plane
    lower_gray = gray[int(h * 0.55):, :]
    upper = hsv[:int(h * 0.35), :, :]       # upper 35% -> sky/buildings/horizon

    # 1. Graphic/map/diagram rejection: real outdoor photos have continuous tonal variation
    # Compute fraction of pixels with near-zero local gradient (flat graphic regions)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    flat_ratio = float(np.mean(grad_mag < 3.0))
    # Maps/logos often have very high flat_ratio (> 0.72) AND very low texture variance
    not_flat_graphic = 1.0 if flat_ratio < 0.72 else max(0.0, (0.90 - flat_ratio) / 0.18)

    # 2. Road-surface color profile in lower half: asphalt/concrete/dirt/dust has low-to-mid saturation
    low_sat = lower[:, :, 1].astype(np.float32) / 255.0
    low_val = lower[:, :, 2].astype(np.float32) / 255.0
    # Neutral/asphalt/dirt pixels: saturation < 0.42 and value between 0.10 and 0.90
    road_like_mask = (low_sat < 0.45) & (low_val > 0.08) & (low_val < 0.92)
    road_like_frac = float(np.mean(road_like_mask))

    # 3. Texture presence in lower half (roads have micro-texture/cracks/edges, not blank white)
    lower_grad = grad_mag[int(h * 0.55):, :]
    lower_tex = float(np.mean(lower_grad > 10.0))
    tex_score = min(1.0, lower_tex / 0.18)

    # 4. Outdoor brightness gradient (outdoor road scenes typically brighter in upper third or balanced)
    upper_v = float(np.mean(upper[:, :, 2])) / 255.0
    lower_v = float(np.mean(lower[:, :, 2])) / 255.0
    outdoor_score = 1.0 if (upper_v >= lower_v * 0.65) else 0.5

    # 5. Penalize overly green vegetation-only or blue water-only lower half
    hue = lower[:, :, 0]
    green_frac = float(np.mean((hue >= 35) & (hue <= 85) & (low_sat > 0.35)))
    veg_penalty = max(0.0, 1.0 - max(0.0, green_frac - 0.55) * 2.5)

    score = (
        0.35 * min(1.0, road_like_frac / 0.50)
        + 0.25 * tex_score
        + 0.20 * not_flat_graphic
        + 0.10 * outdoor_score
        + 0.10 * veg_penalty
    )
    metrics = {
        "road_like_frac": round(road_like_frac, 4),
        "flat_ratio": round(flat_ratio, 4),
        "lower_tex": round(lower_tex, 4),
        "green_frac": round(green_frac, 4),
    }
    return float(np.clip(score, 0.0, 1.0)), metrics


def classify_conditions(bgr: np.ndarray) -> tuple[str, str]:
    """
    Infers interpretable lighting and weather/surface conditions from image statistics
    for dataset coverage reporting:
      lighting: day | dusk_lowlight | bright_glare
      weather:  dry_clear | hazy_dusty | wet_reflective
    """
    small = cv2.resize(bgr, (256, 192), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    mean_v = float(np.mean(gray))
    glare_frac = float(np.mean(gray > 235))

    if mean_v < 75.0:
        lighting = "dusk_lowlight"
    elif glare_frac > 0.18 or mean_v > 175.0:
        lighting = "bright_glare"
    else:
        lighting = "day"

    # Weather / surface heuristic:
    # - Hazy/dusty: low contrast + low saturation in upper half + warm/neutral veil
    h = gray.shape[0]
    lower_gray = gray[int(h * 0.55):, :]
    lower_sat = hsv[int(h * 0.55):, :, 1]
    upper_sat = hsv[:int(h * 0.40), :, 1]
    std_all = float(np.std(gray))
    spec_road_frac = float(np.mean((lower_gray > 205) & (lower_sat < 35)))

    if spec_road_frac > 0.08:
        weather = "wet_reflective"
    elif std_all < 44.0 and float(np.mean(upper_sat)) < 50.0:
        weather = "hazy_dusty"
    else:
        weather = "dry_clear"

    return lighting, weather


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def compute_phash_bits(pil_img: Image.Image, hash_size: int = 8) -> tuple[str, np.ndarray]:
    h = imagehash.phash(pil_img, hash_size=hash_size)
    bits = h.hash.flatten().astype(np.uint8)
    return str(h), bits


def save_phash_justification(
    records: list[dict[str, Any]],
    bits_matrix: np.ndarray,
    project_root: Path,
    threshold: int,
    out_dir: Path,
) -> dict[str, Any]:
    """
    Computes exact Hamming distances across all candidate pairs (fast vectorized uint8/bool XOR)
    or a large deterministic sample if > 4000 images, plots the histogram, and renders
    side-by-side image pairs across distance buckets to justify the chosen Hamming threshold.
    """
    n = len(records)
    if n < 2:
        return {}

    # Vectorized pairwise Hamming distance via matrix multiply on {-1, +1} representation!
    # For 64-bit hashes: hamming(a, b) = (64 - dot(2a-1, 2b-1)) / 2
    pm = (bits_matrix.astype(np.float32) * 2.0) - 1.0  # shape (N, 64)
    nbits = bits_matrix.shape[1]

    # Process in chunks to keep memory tiny
    buckets: dict[str, list[tuple[int, int, int]]] = {
        "0-4 (exact/near-exact)": [],
        "5-8 (near-duplicate)": [],
        "9-12 (similar scene)": [],
        "13-16 (distinct)": [],
    }
    dist_hist = np.zeros(nbits + 1, dtype=np.int64)
    dup_edges: list[tuple[int, int, int]] = []

    chunk = 500
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        dots = pm[i0:i1] @ pm.T  # (chunk, N)
        dists = np.rint((nbits - dots) * 0.5).astype(np.int32)
        for local_i in range(i1 - i0):
            gi = i0 + local_i
            row_d = dists[local_i, gi + 1:]
            if row_d.size == 0:
                continue
            counts = np.bincount(np.clip(row_d, 0, nbits), minlength=nbits + 1)
            dist_hist += counts

            # Collect edges <= threshold for Union-Find deduplication
            hits = np.where(row_d <= threshold)[0]
            for h_idx in hits:
                gj = gi + 1 + int(h_idx)
                dup_edges.append((gi, gj, int(row_d[h_idx])))

            # Sample representative pairs per bucket for visual justification
            for label, lo, hi in [
                ("0-4 (exact/near-exact)", 0, 4),
                ("5-8 (near-duplicate)", 5, 8),
                ("9-12 (similar scene)", 9, 12),
                ("13-16 (distinct)", 13, 16),
            ]:
                if len(buckets[label]) < 4:
                    m = np.where((row_d >= lo) & (row_d <= hi))[0]
                    if m.size > 0:
                        gj = gi + 1 + int(m[0])
                        buckets[label].append((gi, gj, int(row_d[m[0]])))

    # Plot 1: Hamming distance histogram + threshold line
    fig, ax = plt.subplots(figsize=(9, 4.5))
    xs = np.arange(nbits + 1)
    ax.bar(xs, dist_hist, color="#3b82f6", alpha=0.85, edgecolor="white")
    ax.axvline(threshold + 0.5, color="#dc2626", linestyle="--", linewidth=2.0, label=f"Chosen threshold = {threshold}")
    ax.set_yscale("log")
    ax.set_xlabel("64-bit pHash Hamming Distance")
    ax.set_ylabel("Pair Count (log scale)")
    ax.set_title("Pairwise pHash Hamming Distance Distribution & Deduplication Threshold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "phash_distance_histogram.png", dpi=150)
    plt.close(fig)

    # Plot 2: Visual sample pair sheet across buckets
    fig, axes = plt.subplots(4, 4, figsize=(14, 11))
    fig.suptitle(f"pHash Threshold Justification (Chosen Threshold <= {threshold})", fontsize=14, fontweight="bold")
    for row_idx, (label, pairs) in enumerate(buckets.items()):
        for pair_slot in range(2):
            ax_l = axes[row_idx, pair_slot * 2]
            ax_r = axes[row_idx, pair_slot * 2 + 1]
            ax_l.axis("off")
            ax_r.axis("off")
            if pair_slot < len(pairs):
                gi, gj, d = pairs[pair_slot]
                p1 = project_root / records[gi]["local_path"]
                p2 = project_root / records[gj]["local_path"]
                try:
                    im1 = np.array(Image.open(p1).convert("RGB").resize((240, 160)))
                    im2 = np.array(Image.open(p2).convert("RGB").resize((240, 160)))
                    ax_l.imshow(im1)
                    ax_r.imshow(im2)
                    decision = "MERGED" if d <= threshold else "KEPT SEPARATE"
                    ax_l.set_title(f"{label}\nPair {pair_slot+1}A (d={d}, {decision})", fontsize=8)
                    ax_r.set_title(f"Pair {pair_slot+1}B ({records[gj]['city']})", fontsize=8)
                except Exception:
                    ax_l.set_title("Load error", fontsize=8)
            else:
                ax_l.set_title(f"{label}\n(no pair found)", fontsize=8)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "phash_threshold_justification.png", dpi=150)
    plt.close(fig)

    return {
        "dup_edges": dup_edges,
        "dist_hist": dist_hist.tolist(),
        "pairs_below_threshold": int(dist_hist[: threshold + 1].sum()),
        "total_pairs": int(dist_hist.sum()),
    }


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    c_cfg = cfg["cleaning"]
    sources_csv = project_root / cfg["paths"]["sources_csv"]
    out_dir = project_root / cfg["paths"]["results_dir"] / "phase1"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not sources_csv.exists():
        print(f"ERROR: {sources_csv} does not exist. Run collection scripts first.")
        return 1

    with open(sources_csv, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    print(f"[Clean&Dedup] Loaded {len(rows)} raw records from sources.csv")

    lap_vars: list[float] = []
    brightnesses: list[float] = []
    road_scores: list[float] = []
    reject_counts: dict[str, int] = {}

    passing_indices: list[int] = []
    passing_lap: dict[int, float] = {}
    passing_bits: list[np.ndarray] = []

    for idx, row in enumerate(rows):
        img_path = project_root / row["local_path"]
        if not img_path.exists():
            row["status"] = "rejected"
            row["reject_reason"] = "missing_file"
            reject_counts["missing_file"] = reject_counts.get("missing_file", 0) + 1
            continue

        bgr = cv2.imread(str(img_path))
        if bgr is None or bgr.size == 0:
            row["status"] = "rejected"
            row["reject_reason"] = "corrupt_image"
            reject_counts["corrupt_image"] = reject_counts.get("corrupt_image", 0) + 1
            continue

        h, w = bgr.shape[:2]
        row["orig_width"] = str(w)
        row["orig_height"] = str(h)

        # 1. Tiny / bad aspect ratio check
        aspect = w / max(h, 1)
        if w < c_cfg["min_width"] or h < c_cfg["min_height"]:
            row["status"] = "rejected"
            row["reject_reason"] = "tiny_image"
            reject_counts["tiny_image"] = reject_counts.get("tiny_image", 0) + 1
            continue
        if aspect < c_cfg["min_aspect_ratio"] or aspect > c_cfg["max_aspect_ratio"]:
            row["status"] = "rejected"
            row["reject_reason"] = "extreme_aspect_ratio"
            reject_counts["extreme_aspect_ratio"] = reject_counts.get("extreme_aspect_ratio", 0) + 1
            continue

        # 2. Blur check (Laplacian variance on normalized 640-wide gray for resolution consistency)
        scale = 640.0 / max(w, h)
        resized = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_b = float(np.mean(gray))
        road_score, _ = compute_road_scene_score(resized)

        lap_vars.append(lap_var)
        brightnesses.append(mean_b)
        road_scores.append(road_score)

        # Condition tagging
        lighting, weather = classify_conditions(resized)
        row["lighting"] = lighting
        row["weather"] = weather

        reason = ""
        if mean_b < c_cfg["min_mean_brightness"]:
            reason = "too_dark"
        elif mean_b > c_cfg["max_mean_brightness"]:
            reason = "overexposed_glare"
        elif lap_var < c_cfg["min_laplacian_var"]:
            reason = "blurry_laplacian"
        elif road_score < c_cfg["min_road_score"]:
            reason = "non_road_scene"

        if reason:
            row["status"] = "rejected"
            row["reject_reason"] = reason
            reject_counts[reason] = reject_counts.get(reason, 0) + 1
            continue

        # Compute 64-bit pHash
        pil_img = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        ph_str, ph_bits = compute_phash_bits(pil_img, hash_size=c_cfg["phash_size"])
        row["phash"] = ph_str
        row["reject_reason"] = ""
        passing_indices.append(idx)
        passing_lap[idx] = lap_var
        passing_bits.append(ph_bits)

        if (idx + 1) % 300 == 0:
            print(f"  [Clean&Dedup] Scanned {idx + 1}/{len(rows)} images (passing quality: {len(passing_indices)})")

    print(f"[Clean&Dedup] Quality pass: {len(passing_indices)}/{len(rows)} | Rejections: {reject_counts}")

    # Plot quality metric histograms
    if lap_vars:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        axes[0].hist(np.clip(lap_vars, 0, 1500), bins=45, color="#2563eb", alpha=0.85)
        axes[0].axvline(c_cfg["min_laplacian_var"], color="#dc2626", ls="--", lw=2, label=f"min={c_cfg['min_laplacian_var']}")
        axes[0].set_title("Sharpness (Laplacian Variance)")
        axes[0].set_xlabel("Laplacian Variance (clipped @ 1500)")
        axes[0].legend()

        axes[1].hist(brightnesses, bins=40, color="#f59e0b", alpha=0.85)
        axes[1].axvline(c_cfg["min_mean_brightness"], color="#dc2626", ls="--", lw=2, label=f"min={c_cfg['min_mean_brightness']}")
        axes[1].axvline(c_cfg["max_mean_brightness"], color="#dc2626", ls="--", lw=2, label=f"max={c_cfg['max_mean_brightness']}")
        axes[1].set_title("Mean Brightness (0-255)")
        axes[1].set_xlabel("Grayscale Mean")
        axes[1].legend()

        axes[2].hist(road_scores, bins=35, color="#10b981", alpha=0.85)
        axes[2].axvline(c_cfg["min_road_score"], color="#dc2626", ls="--", lw=2, label=f"min={c_cfg['min_road_score']}")
        axes[2].set_title("Road-Scene Relevance Score")
        axes[2].set_xlabel("Score [0, 1]")
        axes[2].legend()

        plt.tight_layout()
        fig.savefig(out_dir / "quality_metrics_dist.png", dpi=150)
        plt.close(fig)

    # Stage 2: pHash Deduplication with Union-Find (keeping duplicate groups tracked together)
    threshold = int(c_cfg["phash_hamming_threshold"])
    passing_rows = [rows[i] for i in passing_indices]
    bits_matrix = np.vstack(passing_bits) if passing_bits else np.zeros((0, 64), dtype=np.uint8)

    phash_stats = save_phash_justification(passing_rows, bits_matrix, project_root, threshold, out_dir)
    dup_edges = phash_stats.get("dup_edges", [])

    uf = UnionFind(len(passing_indices))
    for gi, gj, _ in dup_edges:
        uf.union(gi, gj)

    groups: dict[int, list[int]] = {}
    for local_i in range(len(passing_indices)):
        root = uf.find(local_i)
        groups.setdefault(root, []).append(local_i)

    dup_group_records = []
    kept_count = 0
    dup_removed = 0
    multi_member_groups = 0

    for g_num, (_, members) in enumerate(sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True), start=1):
        group_id = f"dg_{g_num:05d}"
        # Pick sharpest image (highest Laplacian variance) as representative
        members_sorted = sorted(members, key=lambda li: passing_lap[passing_indices[li]], reverse=True)
        rep_local = members_sorted[0]
        if len(members) > 1:
            multi_member_groups += 1
        for rank, li in enumerate(members_sorted):
            orig_idx = passing_indices[li]
            rows[orig_idx]["dup_group_id"] = group_id
            if rank == 0:
                rows[orig_idx]["status"] = "kept_pre_privacy"
                rows[orig_idx]["reject_reason"] = ""
                kept_count += 1
            else:
                rows[orig_idx]["status"] = "rejected"
                rows[orig_idx]["reject_reason"] = "near_duplicate_phash"
                dup_removed += 1
            if len(members) > 1:
                dup_group_records.append(
                    {
                        "dup_group_id": group_id,
                        "group_size": len(members),
                        "is_representative": rank == 0,
                        "image_id": rows[orig_idx]["image_id"],
                        "site": rows[orig_idx]["site"],
                        "city": rows[orig_idx]["city"],
                        "video_id": rows[orig_idx]["video_id"],
                        "phash": rows[orig_idx]["phash"],
                        "laplacian_var": round(passing_lap[orig_idx], 2),
                    }
                )

    reject_counts["near_duplicate_phash"] = dup_removed
    write_sources_all(sources_csv, rows)

    # Save duplicate groups table
    with open(out_dir / "duplicate_groups.csv", "w", encoding="utf-8", newline="") as f:
        fields = ["dup_group_id", "group_size", "is_representative", "image_id", "site", "city", "video_id", "phash", "laplacian_var"]
        w_csv = csv.DictWriter(f, fieldnames=fields)
        w_csv.writeheader()
        w_csv.writerows(dup_group_records)

    # Save cleaning funnel summary
    summary = {
        "total_raw": len(rows),
        "passed_quality": len(passing_indices),
        "phash_hamming_threshold": threshold,
        "multi_member_dup_groups": multi_member_groups,
        "near_duplicates_removed": dup_removed,
        "kept_pre_privacy": kept_count,
        "reject_breakdown": reject_counts,
        "pairs_below_threshold": phash_stats.get("pairs_below_threshold", 0),
        "total_pairs_checked": phash_stats.get("total_pairs", 0),
    }
    with open(out_dir / "cleaning_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Plot cleaning funnel bar chart
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = ["Total Raw", "Passed Quality", "After pHash Dedup"] + [f"Rej: {k}" for k in reject_counts.keys()]
    vals = [len(rows), len(passing_indices), kept_count] + list(reject_counts.values())
    colors = ["#1e40af", "#2563eb", "#10b981"] + ["#ef4444"] * len(reject_counts)
    bars = ax.barh(labels[::-1], vals[::-1], color=colors[::-1], alpha=0.88)
    for bar, v in zip(bars, vals[::-1]):
        ax.text(v + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2, str(v), va="center", fontsize=9)
    ax.set_xlabel("Image Count")
    ax.set_title("Phase 1 Data Cleaning & pHash Deduplication Funnel")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "cleaning_funnel.png", dpi=150)
    plt.close(fig)

    print(f"[Clean&Dedup] Summary: {json.dumps(summary, indent=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
