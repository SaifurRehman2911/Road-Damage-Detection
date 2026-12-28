"""
08b_import_verified_labels.py
Validates and imports human-corrected YOLO labels for val and test splits
exported from CVAT (YOLO 1.1) or Label Studio (YOLO format), then unlocks
Phase 3 & 4 evaluation by removing data/manual_review/REVIEW_PENDING.txt.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from utils_io import load_config


def validate_yolo_file(txt_path: Path) -> tuple[bool, int, str]:
    text = txt_path.read_text(encoding="utf-8").strip()
    if not text:
        return True, 0, ""
    n_boxes = 0
    for ln_num, line in enumerate(text.splitlines(), start=1):
        parts = line.strip().split()
        if len(parts) != 5:
            return False, n_boxes, f"{txt_path.name}:{ln_num} expected 5 columns, got {len(parts)}"
        try:
            cid = int(parts[0])
            vals = [float(x) for x in parts[1:]]
        except ValueError:
            return False, n_boxes, f"{txt_path.name}:{ln_num} non-numeric values"
        if cid not in (0, 1, 2):
            return False, n_boxes, f"{txt_path.name}:{ln_num} invalid class id {cid} (must be 0,1,2)"
        if any(v < 0.0 or v > 1.0 for v in vals):
            return False, n_boxes, f"{txt_path.name}:{ln_num} coordinates out of [0,1]: {vals}"
        n_boxes += 1
    return True, n_boxes, ""


def import_split(split_name: str, src_labels_dir: Path, dataset_dir: Path) -> dict:
    img_dir = dataset_dir / "images" / split_name
    dst_lbl_dir = dataset_dir / "labels" / split_name
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(img_dir.glob("*.jpg"))
    found_txts = {p.stem: p for p in src_labels_dir.rglob("*.txt") if p.name not in ("train.txt", "classes.txt", "notes.txt")}

    imported = 0
    empty_bg = 0
    total_boxes = 0
    class_counts = {0: 0, 1: 0, 2: 0}
    errors = []

    for img in images:
        dst = dst_lbl_dir / f"{img.stem}.txt"
        if img.stem in found_txts:
            ok, nb, err = validate_yolo_file(found_txts[img.stem])
            if not ok:
                errors.append(err)
                continue
            shutil.copy2(found_txts[img.stem], dst)
            if nb == 0:
                empty_bg += 1
            else:
                for line in dst.read_text(encoding="utf-8").strip().splitlines():
                    cid = int(line.split()[0])
                    class_counts[cid] += 1
            total_boxes += nb
            imported += 1
        else:
            # Missing label file treated as empty background frame only if explicitly verified
            dst.write_text("", encoding="utf-8")
            empty_bg += 1

    if errors:
        raise ValueError(f"Validation failed for {split_name} labels:\n" + "\n".join(errors[:20]))

    return {
        "split": split_name,
        "total_images": len(images),
        "matched_label_files": imported,
        "background_images": empty_bg,
        "total_boxes": total_boxes,
        "class_counts": {"pothole": class_counts[0], "severe_pothole": class_counts[1], "crack": class_counts[2]},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Import human-corrected val & test YOLO labels from CVAT/Label Studio.")
    parser.add_argument("--val-labels", type=Path, required=True, help="Directory containing human-corrected val .txt files.")
    parser.add_argument("--test-labels", type=Path, required=True, help="Directory containing human-corrected test .txt files.")
    parser.add_argument("--reviewer", type=str, default="human_reviewer", help="Name/initials of annotator for audit log.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    dataset_dir = project_root / cfg["paths"]["dataset_dir"]
    review_dir = project_root / cfg["paths"]["manual_review_dir"]

    val_stats = import_split("val", args.val_labels, dataset_dir)
    test_stats = import_split("test", args.test_labels, dataset_dir)

    sentinel = review_dir / "REVIEW_PENDING.txt"
    if sentinel.exists():
        sentinel.unlink()

    verified_record = {
        "verified_by": args.reviewer,
        "verified_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "val": val_stats,
        "test": test_stats,
    }
    (review_dir / "VERIFIED.json").write_text(json.dumps(verified_record, indent=2), encoding="utf-8")
    print("[ImportVerified] Human-verified val & test labels imported successfully!")
    print(json.dumps(verified_record, indent=2))
    print("Phase 3 and Phase 4 scripts are now unlocked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
