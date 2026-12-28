"""
08_split_and_annotate.py
Phase 2: Group-level 70/15/15 split, RDD2022 pseudo-labeling for train,
CVAT & Label Studio pre-filled manual review packages for val & test,
10% train spot-check sheet with overlays, and YOLO data.yaml generation.

CRITICAL NON-CIRCULARITY GUARANTEE:
  - Test and Val images are NEVER split by single frame; splitting is strictly
    grouped by (video_id / sequence / source album).
  - Model pre-fill labels for val and test are placed ONLY in data/manual_review/
    (CVAT YOLO 1.1 zips + Label Studio JSON) for human correction.
  - A lock file data/manual_review/REVIEW_PENDING.txt is created; Phase 3/4
    evaluation scripts refuse to report test metrics until human-corrected
    labels are imported via scripts/08b_import_verified_labels.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import zipfile
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils_io import load_config, write_sources_all

TARGET_CLASS_TO_ID = {"pothole": 0, "severe_pothole": 1, "crack": 2}
ID_TO_NAME = {0: "pothole", 1: "severe_pothole", 2: "crack"}
CLASS_COLORS_BGR = {
    0: (0, 215, 255),   # pothole: amber/yellow
    1: (0, 0, 255),     # severe_pothole: red
    2: (255, 160, 0),   # crack: blue/cyan
}


def find_pretrained_weights(project_root: Path, configured_path: str) -> Path | None:
    cfg_p = project_root / configured_path
    if cfg_p.exists() and cfg_p.stat().st_size > 1_000_000:
        return cfg_p
    for pattern in ("models/*.pt", "*.pt", "weights/*.pt"):
        hits = [p for p in project_root.glob(pattern) if p.is_file() and "yolo12n" not in p.name.lower()]
        if hits:
            return sorted(hits, key=lambda p: p.stat().st_size, reverse=True)[0]
    return None


def map_rdd_box_to_target(
    rdd_cls_name: str,
    xc: float,
    yc: float,
    w: float,
    h: float,
    cfg: dict[str, Any],
) -> int | None:
    """
    Maps RDD2022 class name to target 3-class schema using the measurable rule
    documented in ANNOTATION_GUIDE.md.
    """
    norm_name = rdd_cls_name.strip().upper()
    # Handle both short codes (D00, D10, D20, D40) and descriptive aliases
    if norm_name.startswith("D00") or norm_name.startswith("D10") or norm_name.startswith("D20") or "CRACK" in norm_name:
        return TARGET_CLASS_TO_ID["crack"]
    if norm_name.startswith("D40") or "POTHOLE" in norm_name:
        rule = cfg["severe_pothole_rule"]
        rel_area = w * h
        is_severe = (
            rel_area >= rule["min_rel_area"]
            or w >= rule["min_rel_width"]
            or (yc >= rule["foreground_y_min"] and rel_area >= rule["foreground_rel_area"])
        )
        return TARGET_CLASS_TO_ID["severe_pothole"] if is_severe else TARGET_CLASS_TO_ID["pothole"]
    return None


def group_level_split(
    usable_rows: list[dict[str, str]],
    ratios: dict[str, float],
    seed: int = 42,
) -> dict[str, str]:
    """
    Assigns train/val/test splits strictly at the group (video_id / sequence / source)
    level using a deterministic stratified greedy bin-packing across cities so:
      1. Zero frames from the same video/sequence/source cross splits.
      2. City & road-type diversity is balanced across train/val/test.
      3. Final image counts closely match 70% / 15% / 15%.
    Returns mapping: image_id -> split ('train' | 'val' | 'test').
    """
    rng = random.Random(seed)
    # Build group key: prefer video_id, fallback to site+city+image_id
    groups: dict[str, list[dict[str, str]]] = {}
    for r in usable_rows:
        gkey = r.get("video_id", "").strip()
        if not gkey:
            gkey = f"{r.get('site', 'unk')}_{r.get('city', 'unk')}_{r['image_id']}"
        groups.setdefault(gkey, []).append(r)

    total_n = len(usable_rows)
    targets = {
        "train": total_n * ratios["train"],
        "val": total_n * ratios["val"],
        "test": total_n * ratios["test"],
    }
    counts = {"train": 0, "val": 0, "test": 0}
    city_counts = {
        "train": {},
        "val": {},
        "test": {},
    }

    # Sort groups by size descending (with deterministic tie-breaking shuffle)
    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(key=lambda kv: len(kv[1]), reverse=True)

    group_to_split: dict[str, str] = {}
    for gkey, members in group_items:
        gsize = len(members)
        primary_city = members[0].get("city", "unknown")

        # Score each split by remaining deficit ratio + mild bonus if city not yet in split
        best_split = None
        best_score = -1e9
        for sp in ("train", "val", "test"):
            deficit = (targets[sp] - counts[sp]) / max(targets[sp], 1.0)
            city_present = city_counts[sp].get(primary_city, 0)
            diversity_bonus = 0.04 if city_present == 0 else 0.0
            score = deficit + diversity_bonus
            if score > best_score:
                best_score = score
                best_split = sp

        assert best_split is not None
        group_to_split[gkey] = best_split
        counts[best_split] += gsize
        city_counts[best_split][primary_city] = city_counts[best_split].get(primary_city, 0) + gsize

    # Verify zero group leakage
    split_groups = {"train": set(), "val": set(), "test": set()}
    img_to_split: dict[str, str] = {}
    for gkey, members in groups.items():
        sp = group_to_split[gkey]
        split_groups[sp].add(gkey)
        for m in members:
            img_to_split[m["image_id"]] = sp

    assert len(split_groups["train"] & split_groups["val"]) == 0
    assert len(split_groups["train"] & split_groups["test"]) == 0
    assert len(split_groups["val"] & split_groups["test"]) == 0
    return img_to_split


def run_rdd_inference(
    model,
    image_paths: list[Path],
    conf_min: float = 0.10,
    iou_nms: float = 0.50,
    imgsz: int = 640,
    batch_size: int = 8,
) -> dict[str, list[dict[str, Any]]]:
    """
    Runs pretrained RDD2022 model once at low conf_min (0.10) on CPU in small batches,
    storing raw detections per image_id so threshold sweeps and mapping are instant.
    """
    preds: dict[str, list[dict[str, Any]]] = {}
    names = model.names
    for i in range(0, len(image_paths), batch_size):
        batch = image_paths[i: i + batch_size]
        results = model.predict(
            source=[str(p) for p in batch],
            conf=conf_min,
            iou=iou_nms,
            imgsz=imgsz,
            device="cpu",
            verbose=False,
        )
        for p, res in zip(batch, results):
            img_id = p.stem
            dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                xywhn = res.boxes.xywhn.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for (xc, yc, w, h), cf, cid in zip(xywhn, confs, clss):
                    dets.append(
                        {
                            "rdd_cls_id": int(cid),
                            "rdd_cls_name": str(names.get(int(cid), f"cls_{cid}")),
                            "conf": float(cf),
                            "xc": float(np.clip(xc, 0.0, 1.0)),
                            "yc": float(np.clip(yc, 0.0, 1.0)),
                            "w": float(np.clip(w, 0.0, 1.0)),
                            "h": float(np.clip(h, 0.0, 1.0)),
                        }
                    )
            preds[img_id] = dets
        if (i + batch_size) % 120 == 0 or (i + batch_size) >= len(image_paths):
            print(f"  [Inference] Processed {min(i + batch_size, len(image_paths))}/{len(image_paths)} images")
    return preds


def filter_and_map_preds(
    raw_dets: list[dict[str, Any]],
    conf_thresh: float,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    mapped = []
    for d in raw_dets:
        if d["conf"] < conf_thresh:
            continue
        target_id = map_rdd_box_to_target(d["rdd_cls_name"], d["xc"], d["yc"], d["w"], d["h"], cfg)
        if target_id is None:
            continue
        mapped.append(
            {
                "cls_id": target_id,
                "cls_name": ID_TO_NAME[target_id],
                "conf": d["conf"],
                "xc": d["xc"],
                "yc": d["yc"],
                "w": d["w"],
                "h": d["h"],
            }
        )
    return mapped


def write_yolo_label_file(path: Path, boxes: list[dict[str, Any]]) -> None:
    lines = [
        f"{b['cls_id']} {b['xc']:.6f} {b['yc']:.6f} {b['w']:.6f} {b['h']:.6f}"
        for b in boxes
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def export_cvat_yolo11_package(
    split_name: str,
    image_paths: list[Path],
    mapped_preds: dict[str, list[dict[str, Any]]],
    review_dir: Path,
) -> Path:
    """
    Creates a CVAT-ready YOLO 1.1 zip package + folder containing images and pre-filled labels.
    """
    pkg_dir = review_dir / f"{split_name}_cvat"
    obj_dir = pkg_dir / "obj_train_data"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    obj_dir.mkdir(parents=True, exist_ok=True)

    # obj.names
    (pkg_dir / "obj.names").write_text("pothole\nsevere_pothole\ncrack\n", encoding="utf-8")
    # obj.data
    (pkg_dir / "obj.data").write_text(
        "classes = 3\ntrain = data/train.txt\nnames = data/obj.names\nbackup = backup/\n",
        encoding="utf-8",
    )

    train_txt_lines = []
    for p in image_paths:
        shutil.copy2(p, obj_dir / p.name)
        write_yolo_label_file(obj_dir / f"{p.stem}.txt", mapped_preds.get(p.stem, []))
        train_txt_lines.append(f"data/obj_train_data/{p.name}")
    (pkg_dir / "train.txt").write_text("\n".join(train_txt_lines) + "\n", encoding="utf-8")

    # Zip annotations-only archive (exact CVAT YOLO 1.1 Upload Annotations format)
    ann_zip = review_dir / f"{split_name}_cvat_preannotations_yolo11.zip"
    with zipfile.ZipFile(ann_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(pkg_dir / "obj.names", "obj.names")
        zf.write(pkg_dir / "obj.data", "obj.data")
        zf.write(pkg_dir / "train.txt", "train.txt")
        for txt in sorted(obj_dir.glob("*.txt")):
            zf.write(txt, f"obj_train_data/{txt.name}")
    return ann_zip


def export_label_studio_package(
    split_name: str,
    image_paths: list[Path],
    mapped_preds: dict[str, list[dict[str, Any]]],
    review_dir: Path,
) -> Path:
    """
    Creates Label Studio XML labeling config + pre-annotated JSON tasks (percent coordinates).
    """
    xml_cfg = """<View>
  <Image name="image" value="$image" zoom="true"/>
  <RectangleLabels name="label" toName="image">
    <Label value="pothole" background="#f59e0b"/>
    <Label value="severe_pothole" background="#dc2626"/>
    <Label value="crack" background="#2563eb"/>
  </RectangleLabels>
</View>
"""
    (review_dir / "label_studio_config.xml").write_text(xml_cfg, encoding="utf-8")

    tasks = []
    for idx, p in enumerate(image_paths):
        im = cv2.imread(str(p))
        ih, iw = (im.shape[:2] if im is not None else (640, 640))
        results = []
        for b_idx, b in enumerate(mapped_preds.get(p.stem, [])):
            x_pct = max(0.0, (b["xc"] - b["w"] / 2.0) * 100.0)
            y_pct = max(0.0, (b["yc"] - b["h"] / 2.0) * 100.0)
            w_pct = min(100.0 - x_pct, b["w"] * 100.0)
            h_pct = min(100.0 - y_pct, b["h"] * 100.0)
            results.append(
                {
                    "id": f"pred_{idx}_{b_idx}",
                    "from_name": "label",
                    "to_name": "image",
                    "type": "rectanglelabels",
                    "original_width": iw,
                    "original_height": ih,
                    "score": round(b["conf"], 4),
                    "value": {
                        "x": round(x_pct, 3),
                        "y": round(y_pct, 3),
                        "width": round(w_pct, 3),
                        "height": round(h_pct, 3),
                        "rotation": 0,
                        "rectanglelabels": [b["cls_name"]],
                    },
                }
            )
        tasks.append(
            {
                "data": {"image": f"/data/local-files/?d=data/dataset/images/{split_name}/{p.name}"},
                "predictions": [{"model_version": "rdd2022_yolo12s_prefill", "result": results}],
            }
        )
    out_json = review_dir / f"{split_name}_label_studio.json"
    out_json.write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    return out_json


def generate_spot_check_sheet(
    train_rows: list[dict[str, str]],
    cleaned_dir: Path,
    mapped_train_preds: dict[str, list[dict[str, Any]]],
    spot_dir: Path,
    fraction: float = 0.10,
    seed: int = 42,
) -> int:
    """
    Samples a random 10% of train images, saves annotated overlay images,
    compiles printable PNG contact sheets, and writes spot_check_review.csv.
    """
    overlays_dir = spot_dir / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    n_sample = max(1, int(round(len(train_rows) * fraction)))
    sampled = rng.sample(train_rows, min(n_sample, len(train_rows)))

    csv_rows = []
    sheet_tiles: list[tuple[np.ndarray, str]] = []

    for row in sampled:
        img_id = row["image_id"]
        img_path = cleaned_dir / f"{img_id}.jpg"
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        ih, iw = bgr.shape[:2]
        boxes = mapped_train_preds.get(img_id, [])
        vis = bgr.copy()
        c_counts = {0: 0, 1: 0, 2: 0}
        for b in boxes:
            cid = b["cls_id"]
            c_counts[cid] += 1
            x1 = int((b["xc"] - b["w"] / 2.0) * iw)
            y1 = int((b["yc"] - b["h"] / 2.0) * ih)
            x2 = int((b["xc"] + b["w"] / 2.0) * iw)
            y2 = int((b["yc"] + b["h"] / 2.0) * ih)
            color = CLASS_COLORS_BGR[cid]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            lbl = f"{b['cls_name']} {b['conf']:.2f}"
            cv2.putText(vis, lbl, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        cv2.imwrite(str(overlays_dir / f"{img_id}_overlay.jpg"), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        rgb_small = cv2.cvtColor(cv2.resize(vis, (360, 240)), cv2.COLOR_BGR2RGB)
        sheet_tiles.append((rgb_small, f"{img_id[:16]} | {row['city']}\nP:{c_counts[0]} S:{c_counts[1]} C:{c_counts[2]}"))

        csv_rows.append(
            {
                "image_id": img_id,
                "city": row["city"],
                "site": row["site"],
                "pred_pothole": c_counts[0],
                "pred_severe_pothole": c_counts[1],
                "pred_crack": c_counts[2],
                "human_tp": "",
                "human_fp": "",
                "human_fn": "",
                "severity_wrong": "",
                "notes": "",
            }
        )

    # Save review CSV
    with open(spot_dir / "spot_check_review.csv", "w", encoding="utf-8", newline="") as f:
        fields = [
            "image_id", "city", "site", "pred_pothole", "pred_severe_pothole", "pred_crack",
            "human_tp", "human_fp", "human_fn", "severity_wrong", "notes",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(csv_rows)

    # Save contact sheets (12 tiles per PNG page)
    per_page = 12
    for page_idx in range(0, len(sheet_tiles), per_page):
        chunk = sheet_tiles[page_idx: page_idx + per_page]
        fig, axes = plt.subplots(3, 4, figsize=(15, 10))
        axes = axes.flatten()
        for ax in axes:
            ax.axis("off")
        for ax, (im, title) in zip(axes, chunk):
            ax.imshow(im)
            ax.set_title(title, fontsize=8)
        page_num = page_idx // per_page + 1
        fig.suptitle(f"Train Pseudo-Label Spot-Check Sheet (Page {page_num}) — Yellow=pothole, Red=severe, Blue=crack", fontsize=11, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(spot_dir / f"spot_check_sheet_{page_num:02d}.png", dpi=140)
        plt.close(fig)

    return len(csv_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2: Group split, pseudo-labeling, manual review export, and spot-check sheet.")
    parser.add_argument("--conf", type=float, default=None, help="Override pseudo-label confidence threshold.")
    parser.add_argument("--split-only", action="store_true", help="Run group-level split and data.yaml even before weights are placed.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    sources_csv = project_root / cfg["paths"]["sources_csv"]
    cleaned_dir = project_root / cfg["paths"]["cleaned_dir"]
    dataset_dir = project_root / cfg["paths"]["dataset_dir"]
    review_dir = project_root / cfg["paths"]["manual_review_dir"]
    spot_dir = project_root / cfg["paths"]["spot_check_dir"]
    phase2_out = project_root / cfg["paths"]["results_dir"] / "phase2"

    for d in (review_dir, spot_dir, phase2_out):
        d.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val", "test"):
        (dataset_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    with open(sources_csv, "r", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))

    usable_rows = [r for r in all_rows if r.get("status") == "usable" and (cleaned_dir / f"{r['image_id']}.jpg").exists()]
    if not usable_rows:
        print("ERROR: No usable anonymized images found. Run Phase 1 scripts first.")
        return 1

    # 1. Leak-free group-level 70/15/15 split
    img_to_split = group_level_split(usable_rows, cfg["annotation"]["split_ratios"], seed=cfg["project"]["random_seed"])
    for r in all_rows:
        if r["image_id"] in img_to_split:
            r["split"] = img_to_split[r["image_id"]]
    write_sources_all(sources_csv, all_rows)

    split_rows = {"train": [], "val": [], "test": []}
    for r in usable_rows:
        sp = img_to_split[r["image_id"]]
        split_rows[sp].append(r)
        src = cleaned_dir / f"{r['image_id']}.jpg"
        dst = dataset_dir / "images" / sp / f"{r['image_id']}.jpg"
        if not dst.exists():
            shutil.copy2(src, dst)

    # Write data.yaml in standard Ultralytics YOLO format
    data_yaml = {
        "path": str(dataset_dir.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 3,
        "names": {0: "pothole", 1: "severe_pothole", 2: "crack"},
    }
    import yaml
    with open(dataset_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    split_summary = {
        sp: {
            "images": len(split_rows[sp]),
            "pct": round(100.0 * len(split_rows[sp]) / len(usable_rows), 2),
            "unique_groups": len({r["video_id"] for r in split_rows[sp]}),
            "unique_cities": len({r["city"] for r in split_rows[sp]}),
        }
        for sp in ("train", "val", "test")
    }
    with open(phase2_out / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(split_summary, f, indent=2)
    print(f"[Phase 2] Leak-free group split complete:\n{json.dumps(split_summary, indent=2)}")

    # Locate pretrained RDD2022 YOLOv12s weights
    weights = find_pretrained_weights(project_root, cfg["paths"]["pretrained_model"])
    if weights is None or args.split_only:
        print(f"\n[Phase 2 PAUSED] Pretrained RDD2022 YOLOv12s weights not found at {project_root / cfg['paths']['pretrained_model']}.")
        print("Place your downloaded .pt file into models/ and re-run scripts/08_split_and_annotate.py.")
        return 2 if weights is None else 0

    print(f"[Phase 2] Loading pretrained RDD2022 model: {weights}")
    from ultralytics import YOLO
    model = YOLO(str(weights))
    print(f"[Phase 2] Pretrained model classes: {model.names}")

    # 2. Confidence threshold sweep on VAL split (never peeking at test!)
    val_paths = [dataset_dir / "images" / "val" / f"{r['image_id']}.jpg" for r in split_rows["val"]]
    print(f"[Phase 2] Running RDD2022 inference on val ({len(val_paths)} images) for confidence threshold calibration...")
    val_raw_preds = run_rdd_inference(model, val_paths, conf_min=0.10, iou_nms=cfg["annotation"]["iou_nms"])

    sweep_rows = []
    for th in cfg["annotation"]["conf_sweep_candidates"]:
        counts = {0: 0, 1: 0, 2: 0}
        pos_imgs = 0
        for p in val_paths:
            m = filter_and_map_preds(val_raw_preds[p.stem], th, cfg)
            if m:
                pos_imgs += 1
            for b in m:
                counts[b["cls_id"]] += 1
        total_boxes = sum(counts.values())
        sweep_rows.append(
            {
                "conf_threshold": th,
                "positive_images": pos_imgs,
                "positive_rate": round(pos_imgs / max(len(val_paths), 1), 4),
                "total_boxes": total_boxes,
                "boxes_per_image": round(total_boxes / max(len(val_paths), 1), 3),
                "pothole": counts[0],
                "severe_pothole": counts[1],
                "crack": counts[2],
            }
        )
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(phase2_out / "conf_threshold_sweep_val.csv", index=False)

    # Plot confidence sweep on val
    fig, ax1 = plt.subplots(figsize=(8.5, 4.5))
    ax1.plot(sweep_df["conf_threshold"], sweep_df["boxes_per_image"], marker="o", color="#2563eb", lw=2, label="Boxes / Image")
    ax1.set_xlabel("Confidence Threshold (evaluated on val split)")
    ax1.set_ylabel("Mean Detections / Image", color="#2563eb")
    ax2 = ax1.twinx()
    ax2.plot(sweep_df["conf_threshold"], sweep_df["positive_rate"] * 100, marker="s", color="#10b981", lw=2, label="% Positive Images")
    ax2.set_ylabel("Images with >=1 Detection (%)", color="#10b981")

    chosen_conf = float(args.conf) if args.conf is not None else float(cfg["annotation"]["default_conf_threshold"])
    ax1.axvline(chosen_conf, color="#dc2626", ls="--", lw=1.8, label=f"Chosen conf={chosen_conf}")
    ax1.set_title("RDD2022 Pseudo-Label Confidence Threshold Sweep on Pakistani Val Split")
    ax1.grid(alpha=0.3)
    fig.legend(loc="upper right", bbox_to_anchor=(0.88, 0.88))
    plt.tight_layout()
    fig.savefig(phase2_out / "conf_threshold_sweep_val.png", dpi=150)
    plt.close(fig)

    print(f"[Phase 2] Selected pseudo-label confidence threshold: {chosen_conf}")
    print(sweep_df.to_string(index=False))

    # 3. Pseudo-label TRAIN split
    train_paths = [dataset_dir / "images" / "train" / f"{r['image_id']}.jpg" for r in split_rows["train"]]
    print(f"\n[Phase 2] Generating pseudo-labels for train ({len(train_paths)} images) at conf={chosen_conf}...")
    train_raw_preds = run_rdd_inference(model, train_paths, conf_min=chosen_conf, iou_nms=cfg["annotation"]["iou_nms"])
    train_mapped = {
        p.stem: filter_and_map_preds(train_raw_preds[p.stem], chosen_conf, cfg)
        for p in train_paths
    }
    train_class_counts = {0: 0, 1: 0, 2: 0}
    train_pos_imgs = 0
    for p in train_paths:
        boxes = train_mapped[p.stem]
        if boxes:
            train_pos_imgs += 1
        for b in boxes:
            train_class_counts[b["cls_id"]] += 1
        write_yolo_label_file(dataset_dir / "labels" / "train" / f"{p.stem}.txt", boxes)

    # 4. Pre-fill VAL and TEST for MANUAL review ONLY (in data/manual_review/, NOT as test ground truth!)
    test_paths = [dataset_dir / "images" / "test" / f"{r['image_id']}.jpg" for r in split_rows["test"]]
    print(f"\n[Phase 2] Generating pre-fill predictions for manual review of val ({len(val_paths)}) and test ({len(test_paths)})...")
    test_raw_preds = run_rdd_inference(model, test_paths, conf_min=chosen_conf, iou_nms=cfg["annotation"]["iou_nms"])

    val_mapped = {p.stem: filter_and_map_preds(val_raw_preds[p.stem], chosen_conf, cfg) for p in val_paths}
    test_mapped = {p.stem: filter_and_map_preds(test_raw_preds[p.stem], chosen_conf, cfg) for p in test_paths}

    val_cvat_zip = export_cvat_yolo11_package("val", val_paths, val_mapped, review_dir)
    test_cvat_zip = export_cvat_yolo11_package("test", test_paths, test_mapped, review_dir)
    val_ls_json = export_label_studio_package("val", val_paths, val_mapped, review_dir)
    test_ls_json = export_label_studio_package("test", test_paths, test_mapped, review_dir)

    # Create human-review lock sentinel so Phase 3/4 cannot accidentally run circular test evaluation
    sentinel = review_dir / "REVIEW_PENDING.txt"
    sentinel.write_text(
        "HUMAN MANUAL REVIEW REQUIRED BEFORE PHASE 3/4 EVALUATION.\n"
        "Val and Test splits have pre-filled predictions inside data/manual_review/.\n"
        "After correcting labels in CVAT or Label Studio, run:\n"
        "  .venv\\Scripts\\python.exe scripts\\08b_import_verified_labels.py --val-labels <dir> --test-labels <dir>\n",
        encoding="utf-8",
    )

    # 5. Generate 10% train spot-check sheet with overlays
    print("\n[Phase 2] Generating 10% train pseudo-label spot-check sheet with overlays...")
    n_spot = generate_spot_check_sheet(
        split_rows["train"],
        cleaned_dir,
        train_mapped,
        spot_dir,
        fraction=cfg["annotation"]["spot_check_fraction"],
        seed=cfg["project"]["random_seed"],
    )

    # Save Phase 2 annotation summary
    ann_summary = {
        "pretrained_weights": str(weights),
        "chosen_conf_threshold": chosen_conf,
        "train_images": len(train_paths),
        "train_positive_images": train_pos_imgs,
        "train_background_images": len(train_paths) - train_pos_imgs,
        "train_pseudo_boxes": {ID_TO_NAME[k]: v for k, v in train_class_counts.items()},
        "val_images_for_manual_review": len(val_paths),
        "test_images_for_manual_review": len(test_paths),
        "spot_check_images": n_spot,
        "cvat_packages": [str(val_cvat_zip), str(test_cvat_zip)],
        "label_studio_packages": [str(val_ls_json), str(test_ls_json)],
        "manual_review_status": "PENDING_HUMAN_VERIFICATION",
    }
    with open(phase2_out / "annotation_summary.json", "w", encoding="utf-8") as f:
        json.dump(ann_summary, f, indent=2)

    print("\n=== PHASE 2 COMPLETE — READY FOR HUMAN REVIEW ===")
    print(json.dumps(ann_summary, indent=2))
    print("\nSTOPPING BEFORE PHASE 3/4 TEST EVALUATION:")
    print("Please manually review/correct val and test labels in CVAT or Label Studio using data/manual_review/,")
    print("then import them with scripts/08b_import_verified_labels.py and confirm so Phase 3 & 4 can run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
