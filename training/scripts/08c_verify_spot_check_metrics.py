"""
08c_verify_spot_check_metrics.py
Computes estimated pseudo-label Precision, Recall, F1, and severity-error rate
from the human-completed 10% spot-check audit CSV (data/spot_check/spot_check_review.csv).
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

from utils_io import load_config


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    csv_path = project_root / cfg["paths"]["spot_check_dir"] / "spot_check_review.csv"
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found. Run scripts/08_split_and_annotate.py first.")
        return 1

    df = pd.read_csv(csv_path)
    reviewed = df.dropna(subset=["human_tp", "human_fp", "human_fn"], how="all")
    if len(reviewed) == 0:
        print("No human spot-check rows filled in yet inside data/spot_check/spot_check_review.csv.")
        return 0

    tp = int(reviewed["human_tp"].fillna(0).sum())
    fp = int(reviewed["human_fp"].fillna(0).sum())
    fn = int(reviewed["human_fn"].fillna(0).sum())
    sev_err = int(reviewed["severity_wrong"].fillna(0).sum())

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    summary = {
        "total_spot_check_rows": len(df),
        "reviewed_rows": len(reviewed),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "severity_errors": sev_err,
        "estimated_pseudo_label_precision": round(prec, 4),
        "estimated_pseudo_label_recall": round(rec, 4),
        "estimated_pseudo_label_f1": round(f1, 4),
        "estimated_fp_rate": round(fp / max(tp + fp, 1), 4),
    }
    out_path = project_root / cfg["paths"]["results_dir"] / "phase2" / "spot_check_error_estimate.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
