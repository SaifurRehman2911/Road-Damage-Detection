"""
test_pipeline_smoke.py
Unit/sanity tests verifying core scientific invariants of the pipeline:
  1. Group-level 70/15/15 split has ZERO sequence/source leakage across splits.
  2. Measurable severe_pothole promotion rule matches ANNOTATION_GUIDE.md.
  3. COCO AP@0.50 / AP@0.50:0.95 and confusion matrix math return exact expected values.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils_io import load_config
from eval_metrics_lib import compute_coco_and_prf_metrics

# Import functions from 08_split_and_annotate via importlib (filename starts with digit)
import importlib.util

spec = importlib.util.spec_from_file_location("s08", Path(__file__).resolve().parent / "08_split_and_annotate.py")
s08 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s08)


def test_group_split_zero_leakage() -> None:
    rows = []
    for g in range(30):
        city = ["Lahore", "Karachi", "Islamabad", "Peshawar", "Multan"][g % 5]
        for f in range(5):
            rows.append({"image_id": f"img_{g}_{f}", "video_id": f"seq_{g}", "city": city, "site": "kartaview"})
    mapping = s08.group_level_split(rows, {"train": 0.70, "val": 0.15, "test": 0.15}, seed=42)
    assert len(mapping) == len(rows)
    by_group = {}
    for r in rows:
        sp = mapping[r["image_id"]]
        by_group.setdefault(r["video_id"], set()).add(sp)
    for g, splits in by_group.items():
        assert len(splits) == 1, f"Leakage detected for group {g}: {splits}"
    counts = {sp: sum(1 for v in mapping.values() if v == sp) for sp in ("train", "val", "test")}
    print(f"[PASS] Group split zero-leakage verified: {counts}")


def test_severe_pothole_rule() -> None:
    cfg = load_config()
    # Cracks -> 2
    assert s08.map_rdd_box_to_target("D00", 0.5, 0.5, 0.1, 0.2, cfg) == 2
    assert s08.map_rdd_box_to_target("D10", 0.5, 0.5, 0.1, 0.2, cfg) == 2
    assert s08.map_rdd_box_to_target("D20", 0.5, 0.5, 0.2, 0.2, cfg) == 2
    # Repair -> None (dropped)
    assert s08.map_rdd_box_to_target("Repair", 0.5, 0.5, 0.2, 0.2, cfg) is None
    # Small pothole -> 0
    assert s08.map_rdd_box_to_target("D40", 0.5, 0.4, 0.10, 0.10, cfg) == 0
    # Area >= 0.035 -> 1 (severe_pothole)
    assert s08.map_rdd_box_to_target("D40", 0.5, 0.4, 0.20, 0.20, cfg) == 1
    # Width >= 0.25 -> 1 (severe_pothole)
    assert s08.map_rdd_box_to_target("D40", 0.5, 0.4, 0.26, 0.05, cfg) == 1
    # Foreground hazard (yc >= 0.55 and area >= 0.025) -> 1
    assert s08.map_rdd_box_to_target("D40", 0.5, 0.70, 0.16, 0.16, cfg) == 1
    print("[PASS] Severe pothole promotion rule verified.")


def test_metrics_exact() -> None:
    gt = {
        "a": [{"cls_id": 0, "xc": 0.5, "yc": 0.5, "w": 0.2, "h": 0.2}],
        "b": [{"cls_id": 2, "xc": 0.3, "yc": 0.6, "w": 0.2, "h": 0.1}],
    }
    preds = {
        "a": [{"cls_id": 0, "conf": 0.9, "xc": 0.5, "yc": 0.5, "w": 0.2, "h": 0.2}],
        "b": [{"cls_id": 2, "conf": 0.85, "xc": 0.3, "yc": 0.6, "w": 0.2, "h": 0.1}],
    }
    m = compute_coco_and_prf_metrics(gt, preds, {0: "pothole", 1: "severe_pothole", 2: "crack"}, conf_eval=0.25)
    assert m["overall"]["precision_micro"] == 1.0
    assert m["overall"]["recall_micro"] == 1.0
    assert m["overall"]["mAP50"] == 1.0
    assert m["overall"]["mAP50_95"] == 1.0
    print("[PASS] COCO mAP50 / mAP50-95 & PRF metrics verified.")


if __name__ == "__main__":
    test_group_split_zero_leakage()
    test_severe_pothole_rule()
    test_metrics_exact()
    print("ALL PIPELINE INVARIANT TESTS PASSED.")
