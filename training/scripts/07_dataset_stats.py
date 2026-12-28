"""
07_dataset_stats.py
Phase 1 Step 8: Generates comprehensive dataset statistics and charts
by source, licence, city, road_type, lighting, and weather/surface condition.
Honestly reports whether the 1,500 usable image target was met.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from utils_io import load_config


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    sources_csv = project_root / cfg["paths"]["sources_csv"]
    out_dir = project_root / cfg["paths"]["results_dir"] / "phase1"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(sources_csv)
    usable = df[df["status"] == "usable"].copy()

    target = int(cfg["project"]["target_images"])
    n_raw = len(df)
    n_usable = len(usable)
    met_target = n_usable >= target

    by_source = usable.groupby(["site", "licence"]).size().reset_index(name="usable_count").sort_values("usable_count", ascending=False)
    by_city = usable.groupby("city").size().reset_index(name="usable_count").sort_values("usable_count", ascending=False)
    by_road = usable.groupby("road_type").size().reset_index(name="usable_count").sort_values("usable_count", ascending=False)
    by_light = usable.groupby("lighting").size().reset_index(name="usable_count").sort_values("usable_count", ascending=False)
    by_weather = usable.groupby("weather").size().reset_index(name="usable_count").sort_values("usable_count", ascending=False)
    by_seq = usable["video_id"].nunique()

    by_source.to_csv(out_dir / "counts_by_source.csv", index=False)
    by_city.to_csv(out_dir / "counts_by_city.csv", index=False)
    by_road.to_csv(out_dir / "counts_by_road_type.csv", index=False)
    pd.concat(
        [
            by_light.rename(columns={"lighting": "condition"}).assign(dimension="lighting"),
            by_weather.rename(columns={"weather": "condition"}).assign(dimension="weather"),
            by_road.rename(columns={"road_type": "condition"}).assign(dimension="road_type"),
        ],
        ignore_index=True,
    ).to_csv(out_dir / "counts_by_condition.csv", index=False)

    summary = {
        "total_raw_fetched": int(n_raw),
        "total_usable": int(n_usable),
        "target_usable": target,
        "target_met": bool(met_target),
        "unique_sequences_or_sources": int(by_seq),
        "unique_cities": int(usable["city"].nunique()),
        "by_site": usable["site"].value_counts().to_dict(),
        "by_city": usable["city"].value_counts().to_dict(),
        "by_road_type": usable["road_type"].value_counts().to_dict(),
        "by_lighting": usable["lighting"].value_counts().to_dict(),
        "by_weather": usable["weather"].value_counts().to_dict(),
        "licences": usable["licence"].value_counts().to_dict(),
    }
    with open(out_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Multi-panel visual chart
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

    # Top-left: Top 15 Cities
    top_cities = by_city.head(15).iloc[::-1]
    axes[0, 0].barh(top_cities["city"], top_cities["usable_count"], color="#2563eb", alpha=0.88)
    axes[0, 0].set_title(f"Usable Images by City / Region (Top 15 of {len(by_city)})")
    axes[0, 0].set_xlabel("Images")
    axes[0, 0].grid(axis="x", alpha=0.3)

    # Top-right: Source / Site
    site_s = usable["site"].value_counts()
    axes[0, 1].bar(site_s.index, site_s.values, color="#10b981", alpha=0.88)
    axes[0, 1].set_title("Usable Images by Source Platform")
    axes[0, 1].set_ylabel("Images")
    axes[0, 1].tick_params(axis="x", rotation=20)
    axes[0, 1].grid(axis="y", alpha=0.3)

    # Bottom-left: Road Type
    axes[1, 0].bar(by_road["road_type"], by_road["usable_count"], color="#f59e0b", alpha=0.88)
    axes[1, 0].set_title("Usable Images by Road Type")
    axes[1, 0].set_ylabel("Images")
    axes[1, 0].tick_params(axis="x", rotation=20)
    axes[1, 0].grid(axis="y", alpha=0.3)

    # Bottom-right: Lighting & Weather conditions
    cond_df = pd.concat(
        [
            by_light.rename(columns={"lighting": "label"}),
            by_weather.rename(columns={"weather": "label"}),
        ],
        ignore_index=True,
    )
    axes[1, 1].barh(cond_df["label"], cond_df["usable_count"], color="#8b5cf6", alpha=0.88)
    axes[1, 1].set_title("Usable Images by Lighting & Surface Condition")
    axes[1, 1].set_xlabel("Images")
    axes[1, 1].grid(axis="x", alpha=0.3)

    fig.suptitle(
        f"Pakistani Road Damage Dataset — Phase 1 Coverage (Usable: {n_usable:,} / Target: {target:,})",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "dataset_distribution.png", dpi=150)
    plt.close(fig)

    print("=== PHASE 1 DATASET SUMMARY ===")
    print(f"Total raw fetched:   {n_raw}")
    print(f"Total usable images: {n_usable} (Target: {target} -> {'MET' if met_target else 'NOT MET'})")
    print(f"Unique sequences/groups: {by_seq} across {usable['city'].nunique()} cities/regions")
    print("\nBy source:")
    print(by_source.to_string(index=False))
    print("\nBy city (top 15):")
    print(by_city.head(15).to_string(index=False))
    print("\nBy road type:")
    print(by_road.to_string(index=False))
    print("\nBy lighting:")
    print(by_light.to_string(index=False))
    print("\nBy weather:")
    print(by_weather.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
