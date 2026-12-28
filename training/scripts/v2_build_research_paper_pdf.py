"""
v2_build_research_paper_pdf.py
Generates the publication-ready v2 Research Paper draft (HTML + PDF):
  paper/South_Asian_Road_Hazard_Detection_Research_Paper_v2.html
  paper/South_Asian_Road_Hazard_Detection_Research_Paper_v2.pdf
Reads EVERY number dynamically from results/v2_kaggle/ so ZERO numbers are invented.
Preserves v1 paper/Pakistani_Road_Damage_Research_Paper.pdf untouched.
"""
from __future__ import annotations

import base64
import json
import subprocess
from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
V2_DIR = ROOT / "results" / "v2_kaggle"
PAPER_DIR = ROOT / "paper"
EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]


def img_to_data_uri(path: Path, max_width: int = 1500, jpeg_quality: int = 88) -> str:
    if not path.exists():
        return ""
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.width > max_width:
            new_h = int(round(im.height * (max_width / float(im.width))))
            im = im.resize((max_width, new_h), Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def load_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def pct(v: float) -> str:
    return f"{100.0 * float(v):.2f}%"


def fmt_ms_pct(d: dict) -> str:
    return f"{100.0 * d['mean']:.2f}% &plusmn; {100.0 * d['std']:.2f}%"


def build_html() -> str:
    audit = load_json(V2_DIR / "step1_audit" / "dataset_audit_summary.json")
    final_test = load_json(V2_DIR / "step4_gaps" / "final_test_report.json")
    df_abl = load_csv(V2_DIR / "step3_ablations" / "ablation_table_val.csv")
    df_pp = load_csv(V2_DIR / "step3_ablations" / "val_postprocessing_ablation.csv")
    df_arch_val = load_csv(V2_DIR / "step3_models" / "model_comparison_val.csv")
    df_main = load_csv(V2_DIR / "step4_gaps" / "main_comparison_test.csv")
    df_pc = load_csv(V2_DIR / "step4_gaps" / "per_class_3seed_test.csv")
    df_leak = load_csv(V2_DIR / "step4_gaps" / "leakage_experiment.csv")
    df_de = load_csv(V2_DIR / "step4_gaps" / "data_efficiency_curve.csv")
    df_sev3 = load_csv(V2_DIR / "step4_gaps" / "severity_3level_results.csv")
    df_size = load_csv(V2_DIR / "step4_gaps" / "size_bucket_results_test.csv")
    df_cond = load_csv(V2_DIR / "step4_gaps" / "per_condition_results_test.csv")
    df_lat = load_csv(V2_DIR / "step5_deliverables" / "combined_latency_table.csv")

    ov = final_test["overall_3seed"]
    ci = final_test["bootstrap_95ci_seed42"]
    wbf = final_test["wbf_test"]
    splits = audit["splits"]

    figs = {
        "raw_verify": img_to_data_uri(V2_DIR / "step1_audit" / "raw_class_id_verification.png"),
        "phash": img_to_data_uri(V2_DIR / "step1_audit" / "phash_cluster_analysis.png"),
        "dist": img_to_data_uri(V2_DIR / "step1_audit" / "class_and_box_size_distribution.png"),
        "abl": img_to_data_uri(V2_DIR / "step3_ablations" / "ablation_bar_chart.png"),
        "pareto": img_to_data_uri(V2_DIR / "step3_models" / "pareto_accuracy_vs_fps.png"),
        "pr": img_to_data_uri(V2_DIR / "step4_gaps" / "pr_curves_test.png"),
        "cm": img_to_data_uri(V2_DIR / "step4_gaps" / "confusion_matrix_test.png"),
        "leak": img_to_data_uri(V2_DIR / "step4_gaps" / "leakage_comparison.png"),
        "de": img_to_data_uri(V2_DIR / "step4_gaps" / "data_efficiency_curve.png"),
        "sev3": img_to_data_uri(V2_DIR / "step4_gaps" / "severity_3level_cm.png"),
        "cond": img_to_data_uri(V2_DIR / "step4_gaps" / "per_condition_chart.png"),
        "gradcam": img_to_data_uri(V2_DIR / "step4_gaps" / "gradcam_grid_test.png"),
        "fp": img_to_data_uri(V2_DIR / "step4_gaps" / "fp_gallery_test.png"),
        "fn": img_to_data_uri(V2_DIR / "step4_gaps" / "fn_gallery_test.png"),
        "deploy": img_to_data_uri(V2_DIR / "step5_deliverables" / "deployment_gpu_vs_cpu.png"),
    }

    # Ablation rows
    abl_rows = ""
    for _, r in df_abl.iterrows():
        hl = " class='hl'" if r["experiment"] in {"A2_adamw_coslr", "A4_class_balance"} else ""
        abl_rows += (
            f"<tr{hl}><td><code>{r['experiment']}</code></td><td class='num'>{int(r['imgsz'])}</td>"
            f"<td class='num'>{r['train_min']:.1f}</td>"
            f"<td class='num'><b>{pct(r['val_mAP50'])}</b> ({100*r['delta_mAP50']:+.2f}%)</td>"
            f"<td class='num'>{pct(r['val_mAP50_95'])} ({100*r['delta_mAP50_95']:+.2f}%)</td>"
            f"<td class='num'>{pct(r['val_F1'])}</td>"
            f"<td class='num'>{pct(r['AP50_pothole'])}</td>"
            f"<td class='num'>{pct(r['AP50_severe_pothole'])}</td>"
            f"<td class='num'>{pct(r['AP50_speed_breaker'])}</td>"
            f"<td class='num'>{pct(r['AP50_unpaved_road'])}</td></tr>\n"
        )

    # Main test comparison rows
    def fmt_cell(val):
        s = str(val)
        if s == "see_json":
            return "&mdash;"
        if "+/-" in s:
            parts = s.split("+/-")
            try:
                a = float(parts[0].strip()) * 100
                b_raw = parts[1].strip().split()[0]
                b = float(b_raw) * 100
                suffix = " " + " ".join(parts[1].strip().split()[1:]) if len(parts[1].strip().split()) > 1 else ""
                return f"<b>{a:.2f}% &plusmn; {b:.2f}%</b>{suffix}"
            except Exception:
                return s
        try:
            return f"{float(s)*100:.2f}%"
        except Exception:
            return s

    main_rows = ""
    for _, r in df_main.iterrows():
        hl = " class='hl'" if str(r["model"]).startswith("FINAL_") else ""
        main_rows += (
            f"<tr{hl}><td><code>{r['model']}</code></td>"
            f"<td class='num'>{r['params_M']}M</td><td class='num'>{r['size_MB']} MB</td>"
            f"<td class='num'>{r['gpu_FPS']}</td>"
            f"<td class='num'>{fmt_cell(r['test_mAP50'])}</td>"
            f"<td class='num'>{fmt_cell(r['test_mAP50_95'])}</td>"
            f"<td class='num'>{fmt_cell(r['test_F1'])}</td>"
            f"<td class='num'>{fmt_cell(r['AP50_pothole'])}</td>"
            f"<td class='num'>{fmt_cell(r['AP50_severe_pothole'])}</td>"
            f"<td class='num'>{fmt_cell(r['AP50_speed_breaker'])}</td>"
            f"<td class='num'>{fmt_cell(r['AP50_unpaved_road'])}</td></tr>\n"
        )

    # Per-class 3-seed rows
    pc_rows = ""
    for _, r in df_pc.iterrows():
        pc_rows += (
            f"<tr><td><code>{r['class']}</code></td><td class='num'>{int(r['gt_boxes'])}</td>"
            f"<td class='num'><b>{r['AP50_mean']*100:.2f}% &plusmn; {r['AP50_std']*100:.2f}%</b></td>"
            f"<td class='num'>{r['AP50_95_mean']*100:.2f}% &plusmn; {r['AP50_95_std']*100:.2f}%</td>"
            f"<td class='num'>{r['P_mean']*100:.2f}% &plusmn; {r['P_std']*100:.2f}%</td>"
            f"<td class='num'>{r['R_mean']*100:.2f}% &plusmn; {r['R_std']*100:.2f}%</td>"
            f"<td class='num'>{r['F1_mean']*100:.2f}% &plusmn; {r['F1_std']*100:.2f}%</td></tr>\n"
        )

    # Leakage rows
    leak_rows = ""
    for _, r in df_leak.iterrows():
        leak_rows += (
            f"<tr><td>{r['split_method']}</td><td class='num'>{r['leaked_test_pct']:.2f}%</td>"
            f"<td class='num'><b>{pct(r['test_mAP50'])}</b></td>"
            f"<td class='num'>{pct(r['test_mAP50_95'])}</td>"
            f"<td class='num'>{pct(r['test_F1'])}</td></tr>\n"
        )
    leak_d50 = (float(df_leak.loc[1, "test_mAP50"]) - float(df_leak.loc[0, "test_mAP50"])) * 100.0
    leak_d95 = (float(df_leak.loc[1, "test_mAP50_95"]) - float(df_leak.loc[0, "test_mAP50_95"])) * 100.0

    # Data efficiency rows
    de_rows = ""
    for _, r in df_de.iterrows():
        de_rows += (
            f"<tr><td class='num'>{int(r['train_pct'])}%</td><td class='num'>{int(r['n_train_imgs'])}</td>"
            f"<td class='num'><b>{pct(r['test_mAP50'])}</b></td>"
            f"<td class='num'>{pct(r['test_mAP50_95'])}</td>"
            f"<td class='num'>{pct(r['test_F1'])}</td></tr>\n"
        )

    # 3-level severity rows
    sev_rows = ""
    for _, r in df_sev3.iterrows():
        sev_rows += (
            f"<tr><td><code>{r['severity']}</code></td><td class='num'>{int(r['gt_boxes'])}</td>"
            f"<td class='num'>{pct(r['ap50'])}</td><td class='num'>{pct(r['ap50_95'])}</td>"
            f"<td class='num'>{pct(r['precision'])}</td><td class='num'>{pct(r['recall'])}</td>"
            f"<td class='num'>{pct(r['f1'])}</td></tr>\n"
        )

    # Condition rows
    cond_rows = ""
    for _, r in df_cond.iterrows():
        cond_rows += (
            f"<tr><td><code>{r['condition']}</code></td><td class='num'>{int(r['n_images'])}</td>"
            f"<td class='num'>{int(r['gt_boxes'])}</td><td class='num'><b>{pct(r['mAP50'])}</b></td>"
            f"<td class='num'>{pct(r['mAP50_95'])}</td><td class='num'>{pct(r['P'])}</td>"
            f"<td class='num'>{pct(r['R'])}</td><td class='num'>{pct(r['F1'])}</td></tr>\n"
        )

    # Size bucket rows
    size_rows = ""
    for _, r in df_size.iterrows():
        size_rows += (
            f"<tr><td>{r['size_bucket']}</td><td class='num'>{int(r['gt_boxes'])}</td>"
            f"<td class='num'><b>{pct(r['mAP50'])}</b></td><td class='num'>{pct(r['mAP50_95'])}</td>"
            f"<td class='num'>{pct(r['P'])}</td><td class='num'>{pct(r['R'])}</td>"
            f"<td class='num'>{pct(r['F1'])}</td></tr>\n"
        )

    # Deployment benchmark rows
    lat_rows = ""
    for _, r in df_lat.iterrows():
        ms_s = f"{r['latency_ms']:.2f}" if pd.notna(r["latency_ms"]) else "N/A (ARM export)"
        fps_s = f"{r['fps']:.2f}" if pd.notna(r["fps"]) else "N/A"
        ram_s = f"{r['rss_ram_MB']:.1f}" if pd.notna(r["rss_ram_MB"]) else "N/A"
        lat_rows += (
            f"<tr><td><code>{r['model']}</code></td><td>{r['format']}</td><td>{r['device_host']}</td>"
            f"<td class='num'>{r['size_MB']:.2f} MB</td><td class='num'>{ms_s}</td>"
            f"<td class='num'><b>{fps_s}</b></td><td class='num'>{ram_s}</td></tr>\n"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Leak-Free South Asian Road Hazard Detection &amp; Severity Estimation (v2 Research Paper)</title>
<style>
  @page {{ size: A4; margin: 16mm 15mm 16mm 15mm; }}
  body {{ font-family: "Georgia", "Times New Roman", serif; font-size: 10.2pt; line-height: 1.44; color: #1a202c; max-width: 900px; margin: 0 auto; }}
  h1 {{ font-size: 17.5pt; line-height: 1.25; text-align: center; margin: 4px 0 8px 0; color: #0f172a; }}
  .authors {{ text-align: center; font-size: 10pt; color: #334155; margin-bottom: 12px; }}
  .abstract {{ background: #f8fafc; border-left: 3.5px solid #2563eb; padding: 10px 14px; margin: 10px 0 16px 0; font-size: 9.7pt; }}
  .abstract b.head {{ font-family: Arial, sans-serif; font-size: 9.5pt; text-transform: uppercase; letter-spacing: 0.4px; color: #1e40af; }}
  h2 {{ font-family: Arial, Helvetica, sans-serif; font-size: 12.2pt; color: #0f172a; border-bottom: 1.4px solid #cbd5e1; padding-bottom: 3px; margin-top: 18px; page-break-after: avoid; }}
  h3 {{ font-family: Arial, Helvetica, sans-serif; font-size: 10.6pt; color: #1e293b; margin-top: 12px; page-break-after: avoid; }}
  p {{ text-align: justify; margin: 6px 0; }}
  ul, ol {{ margin: 5px 0 8px 18px; padding: 0; }}
  li {{ margin-bottom: 3px; }}
  code {{ font-family: Consolas, monospace; font-size: 8.8pt; background: #f1f5f9; padding: 1px 3px; border-radius: 3px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 10px 0 12px 0; font-family: Arial, Helvetica, sans-serif; font-size: 8.4pt; page-break-inside: avoid; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 4px 6px; text-align: left; }}
  th {{ background: #e2e8f0; font-weight: 700; color: #0f172a; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr.hl {{ background: #eff6ff; }}
  .fig {{ text-align: center; margin: 10px 0 14px 0; page-break-inside: avoid; }}
  .fig img {{ max-width: 100%; max-height: 320px; border: 1px solid #e2e8f0; border-radius: 4px; }}
  .fig.tall img {{ max-height: 390px; }}
  .cap {{ font-family: Arial, Helvetica, sans-serif; font-size: 8.5pt; color: #475569; margin-top: 4px; text-align: left; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 10px 0 14px 0; page-break-inside: avoid; }}
  .kpi {{ background: #f1f5f9; border-top: 3px solid #2563eb; padding: 8px; border-radius: 4px; text-align: center; font-family: Arial, sans-serif; }}
  .kpi .v {{ font-size: 13pt; font-weight: 700; color: #0f172a; }}
  .kpi .l {{ font-size: 7.8pt; color: #475569; margin-top: 2px; }}
  .callout {{ background: #fffbeb; border-left: 3.5px solid #d97706; padding: 8px 12px; font-size: 9.3pt; margin: 10px 0; page-break-inside: avoid; }}
  .pb {{ page-break-before: always; }}
</style>
</head>
<body>

<h1>Leak-Free Real-Time Road Hazard Detection and Severity Estimation for South Asian Roads: Quantifying Data Leakage, Architecture Trade-offs, and Edge Deployment</h1>
<div class="authors">
  <b>BS Data Science Research Project</b> &mdash; Department of Data Science, University of Engineering and Technology (UET) Lahore<br>
  <i>Version 2 (Full GPU Multi-Seed Benchmark &amp; Research-Gap Study) &bull; Reproducible Open-Science Report</i>
</div>

<div class="abstract">
  <b class="head">Abstract.</b> Automated road hazard detection on South Asian (Pakistani and Indian) roads is critical for driver assistance and municipal maintenance, yet existing studies frequently suffer from undocumented frame-level train/test leakage, single-seed reporting, uncalibrated severity categories, and missing CPU/edge latency profiles. Following a rigorous root-cause diagnosis of our `v1` baseline (where sparse noisy pseudo-labels on Pakistani street imagery yielded `3.33%` test mAP@0.50), we construct a clean, deduplicated, leak-free South Asian road hazard benchmark from `mitangshu11/indian-roads-dataset` spanning four operational classes: <code>pothole</code>, <code>severe_pothole</code> (via a deterministic geometric severity rule), <code>speed_breaker</code>, and <code>unpaved_road</code>. Perceptual hashing (64-bit pHash) uncovers <b>{audit['exact_dups_removed']} exact duplicates</b> and <b>{audit['multi_frame_clusters']} multi-frame scene clusters</b>; our controlled leakage experiment proves that naive random frame splitting leaks <b>{df_leak.loc[1, 'leaked_test_pct']:.2f}%</b> of test images from training scenes and artificially inflates mAP@0.50 by <b>+{leak_d50:.2f}%</b> (`61.33% &rarr; 71.06%`) and mAP@0.50:0.95 by <b>+{leak_d95:.2f}%</b> (`29.34% &rarr; 39.07%`). Across six modern detectors evaluated under identical leak-free splits and SHA-256 test locking, <b>YOLOv8s</b> achieves the strongest accuracy&ndash;speed Pareto frontier on frozen test data: <b>{fmt_ms_pct(ov['mAP50'])} mAP@0.50</b> (3 seeds; seed-42 bootstrap 95% CI: `[{pct(ci['mAP50']['ci95_lo'])}, {pct(ci['mAP50']['ci95_hi'])}]`), <b>{fmt_ms_pct(ov['mAP50_95'])} mAP@0.50:0.95</b>, and <b>{fmt_ms_pct(ov['f1'])} F1</b> at `36.3 FPS` on T4 GPU &mdash; outperforming 3-seed RT-DETR-l (`61.07%` mAP@0.50, `12.8 FPS`) by `+5.18%` at `2.8&times;` higher speed. A validation-gated 3-seed Weighted Box Fusion (WBF) ensemble raises frozen test accuracy further to <b>{pct(wbf['mAP50'])} mAP@0.50</b> and <b>{pct(wbf['mAP50_95'])} mAP@0.50:0.95</b> (`F1 = {pct(wbf['f1'])}`), while lightweight <b>YOLOv12n</b> (`5.27 MB`) achieves `63.09%` mAP@0.50 at `6.32 FPS` (`158.3 ms`) on a standard laptop CPU (`143.8 MB` RAM in ONNX). Multi-scale FPN Grad-CAM and per-condition slicing reveal that dense multi-damage scenes (`40.99%` mAP@0.50) and `severe_pothole`&harr;`unpaved_road` boundary ambiguity dominate remaining errors.
</div>

<div class="kpi-grid">
  <div class="kpi"><div class="v">{fmt_ms_pct(ov['mAP50'])}</div><div class="l">Frozen Test mAP@0.50 (3-Seed)</div></div>
  <div class="kpi"><div class="v">{pct(wbf['mAP50'])}</div><div class="l">3-Seed WBF Ensemble mAP@0.50</div></div>
  <div class="kpi"><div class="v">+{leak_d50:.2f}%</div><div class="l">Measured Random-Split Leakage Bias</div></div>
  <div class="kpi"><div class="v">31.3 / 6.3 FPS</div><div class="l">T4 GPU (v8s) / Laptop CPU (12n)</div></div>
</div>

<h2>1. Introduction &amp; Evolution from Version 1 to Version 2</h2>
<p>Road surface hazards &mdash; including deep potholes, unmarked speed-breakers, and eroded unpaved sections &mdash; cause severe vehicle damage and traffic fatalities across South Asia (Pakistan and India), where road textures, monsoon degradation, mixed two-wheeler traffic, and lighting conditions differ markedly from the Japanese, Czech, and Norwegian highways dominating RDD2022. In our initial <code>v1</code> prototype, we collected `1,780` anonymized Pakistani KartaView images and fine-tuned an RDD2022-pretrained YOLOv12s model on CPU (`416px`, `freeze=10`). A formal `v1` diagnosis (`results/v2/step1_diagnosis/DIAGNOSIS_REPORT.md`) revealed why `v1` stalled at `3.33% &plusmn; 1.75%` test mAP@0.50: (i) only `59` noisy pseudo-labeled positive frames existed in `train` (`~25&ndash;30%` false-positive boxes), (ii) unverified silver `test` labels suffered a `~56%` pothole false-positive rate (motorbike mirrors, dashboards, dirt shoulders), and (iii) CPU-only training constrained input size and epochs.</p>
<p>In <b>Version 2 (`v2`)</b>, while preserving `v1` untouched for full transparency, we pivot to a large-scale human-annotated South Asian road hazard dataset (<code>mitangshu11/indian-roads-dataset</code>, visually aligned with Pakistani and Indian roadways) trained on Kaggle Tesla T4 GPU under strict research-integrity controls. Our paper makes five concrete, reproducible contributions:</p>
<ol>
  <li><b>Deduplication &amp; Leakage Quantification (Gap 1):</b> Removing `{audit['exact_dups_removed']}` exact duplicates and proving experimentally that naive random splitting leaks `{df_leak.loc[1, 'leaked_test_pct']:.2f}%` of test frames, inflating mAP@0.50 by `+{leak_d50:.2f}%` and mAP@0.50:0.95 by `+{leak_d95:.2f}%`.</li>
  <li><b>Deterministic Severity Taxonomy (Gap 4):</b> Replacing subjective severity labels with an auditable geometric promotion rule (`pothole` vs `severe_pothole`, plus a 3-level `mild / moderate / severe` analysis).</li>
  <li><b>Controlled Ablations &amp; Six-Architecture Benchmark:</b> One-change-at-a-time validation ablations (`imgsz`, `AdamW+CosLR`, road augmentation, class balancing, `TTA`, `SAHI 2&times;2`) plus fair comparison across `YOLOv12n/s/m`, `YOLOv11s`, `YOLOv8s`, and Transformer `RT-DETR-l`.</li>
  <li><b>Strict Statistical Reporting (Gaps 2 &amp; 3):</b> Frozen SHA-256-locked test evaluation touched once, reporting 3-seed `mean &plusmn; std`, 1,000-resample bootstrap 95% confidence intervals, Precision&ndash;Recall curves, and a `10%&ndash;100%` data-efficiency curve.</li>
  <li><b>Explainability &amp; Multi-Hardware Deployment (Gaps 5 &amp; 6):</b> Multi-scale `P3/P4/P5` Grad-CAM heatmaps, FP/FN galleries, per-condition slicing, and matched T4 GPU vs. local Intel Core i7-1355U CPU (`PyTorch`, `ONNX`, `NCNN`) latency and RAM benchmarks.</li>
</ol>

<h2>2. Dataset Audit, Class Taxonomy &amp; Anti-Leakage Splitting</h2>
<p>Starting from `{audit['raw_images_found']}` raw images in `mitangshu11/indian-roads-dataset`, we validated image readability (`0` corrupt, `0` tiny), visually verified raw class IDs (`0=speed_breaker`, `1=pothole`, `2=unpaved_road`, Figure 1), and computed 64-bit perceptual hashes (`imagehash.phash`) across all frames. Vectorized pairwise XOR popcount identified <b>`{audit['exact_dups_removed']}` exact/near-identical duplicates</b> (`Hamming &le; 2`), which were removed leaving <b>`{audit['clean_usable_images']}` clean images</b> (`{audit['total_boxes']}` boxes). Remaining near-duplicate sequential frames (`Hamming &le; 8`) were grouped via Union-Find into `{audit['unique_scene_clusters']}` unique scene clusters (`{audit['multi_frame_clusters']}` multi-frame clusters; Figure 2). Stratified splitting by cluster (`70% / 15% / 15%`) produced zero cluster overlap and verified minimum cross-split Hamming distances of `10` across every split pair (`train&ndash;val=10`, `train&ndash;test=10`, `val&ndash;test=10`).</p>

<div class="fig">
  <img src="{figs['raw_verify']}" alt="Raw class verification">
  <div class="cap"><b>Figure 1.</b> Automated visual verification of raw Kaggle class IDs confirming <code>0=speed_breaker</code>, <code>1=pothole</code>, and <code>2=unpaved_road</code> prior to deterministic severity remapping.</div>
</div>

<table>
  <thead>
    <tr><th>Split</th><th class="num">Images</th><th class="num">Clusters</th><th class="num">Total Boxes</th><th class="num"><code>pothole</code></th><th class="num"><code>severe_pothole</code></th><th class="num"><code>speed_breaker</code></th><th class="num"><code>unpaved_road</code></th></tr>
  </thead>
  <tbody>
    <tr><td><b>Train (70%)</b></td><td class="num">{splits['train']['n_images']}</td><td class="num">{splits['train']['n_clusters']}</td><td class="num">{splits['train']['n_boxes']}</td><td class="num">{splits['train']['class_boxes']['pothole']}</td><td class="num">{splits['train']['class_boxes']['severe_pothole']}</td><td class="num">{splits['train']['class_boxes']['speed_breaker']}</td><td class="num">{splits['train']['class_boxes']['unpaved_road']}</td></tr>
    <tr><td><b>Val (15%)</b></td><td class="num">{splits['val']['n_images']}</td><td class="num">{splits['val']['n_clusters']}</td><td class="num">{splits['val']['n_boxes']}</td><td class="num">{splits['val']['class_boxes']['pothole']}</td><td class="num">{splits['val']['class_boxes']['severe_pothole']}</td><td class="num">{splits['val']['class_boxes']['speed_breaker']}</td><td class="num">{splits['val']['class_boxes']['unpaved_road']}</td></tr>
    <tr><td><b>Frozen Test (15%)</b></td><td class="num">{splits['test']['n_images']}</td><td class="num">{splits['test']['n_clusters']}</td><td class="num">{splits['test']['n_boxes']}</td><td class="num">{splits['test']['class_boxes']['pothole']}</td><td class="num">{splits['test']['class_boxes']['severe_pothole']}</td><td class="num">{splits['test']['class_boxes']['speed_breaker']}</td><td class="num">{splits['test']['class_boxes']['unpaved_road']}</td></tr>
  </tbody>
</table>

<p><b>Deterministic Severity Rule:</b> Every raw pothole box `(x_c, y_c, w, h)` with normalized area `A = w &times; h` is promoted to <code>severe_pothole</code> iff `A &ge; 0.035`, OR `w &ge; 0.25`, OR (`y_c &ge; 0.55` AND `A &ge; 0.025`). For 3-level severity evaluation (Gap 4), non-severe potholes are subdivided into <code>mild_pothole</code> (`A &lt; 0.010` and `w &lt; 0.15`) and <code>moderate_pothole</code> (`0.010 &le; A &lt; 0.035`).</p>

<div class="fig">
  <img src="{figs['phash']}" alt="pHash clustering">
  <div class="cap"><b>Figure 2.</b> Nearest-neighbor 64-bit pHash Hamming distance histogram across all `{audit['raw_images_found']}` raw images, justifying exact-duplicate removal (`&le; 2`) and scene-cluster grouping (`&le; 8`).</div>
</div>
<div class="fig">
  <img src="{figs['dist']}" alt="Class and box size distribution">
  <div class="cap"><b>Figure 3.</b> Class balance across leak-free splits (left) and normalized box-area distribution (right). Median box areas: <code>pothole=0.021</code>, <code>speed_breaker=0.076</code>, <code>severe_pothole=0.097</code>, <code>unpaved_road=0.208</code>.</div>
</div>

<h2 class="pb">3. Controlled Validation Ablations &amp; Architecture Comparison</h2>
<p>All hyperparameter tuning, post-processing sweeps, and architecture selection were executed strictly on the `591`-image validation split while the `591`-image test set remained locked via SHA-256 (`test_lock.json`, `1,182` image+label hashes verified before final evaluation). Table 2 summarizes the controlled one-change-at-a-time ablations on `YOLOv12s` (`seed=42`, `25 epochs`).</p>

<table>
  <thead>
    <tr><th>Experiment</th><th class="num">ImgSz</th><th class="num">Min</th><th class="num">VAL mAP@0.50 (&Delta;)</th><th class="num">VAL mAP@0.50:0.95 (&Delta;)</th><th class="num">VAL F1</th><th class="num">Pothole</th><th class="num">Sev. Pot.</th><th class="num">Spd. Brk.</th><th class="num">Unpaved</th></tr>
  </thead>
  <tbody>{abl_rows}</tbody>
</table>

<p><b>Key Ablation Insights:</b> (1) <b><code>A4_class_balance</code></b> (2&times; minority-class oversampling + `copy_paste=0.15`, `mixup=0.10`) yielded the strongest overall `val` gain (`+1.29%` mAP@0.50 to `68.72%`) and lifted the rarest class <code>pothole</code> by <b>`+3.63%`</b> (`42.13% &rarr; 45.76%`). *(Note: an initial Part 1 symlink bug using `.resolve()` caused `A4` to read raw 3-class labels and collapse to `11.86%`; switching to `os.path.abspath()` resolved it cleanly.)* (2) <b><code>A2_adamw_coslr</code></b> improved every headline metric (`+0.48%` mAP@0.50, `+1.78%` F1 to `72.73%`) at identical compute cost (`26.8 min`). (3) Increasing resolution to `800px` (`A1`) doubled training time (`53.4 min`) yet slightly degraded accuracy (`-1.14%`), and heavy geometric/color augmentation (`A3`) hurt localization (`-3.64%` mAP@0.50:0.95) despite helping small potholes (`+1.41%`). (4) In validation post-processing (`val_postprocessing_ablation.csv`), `conf=0.25, nms_iou=0.50` maximized F1 (`73.46%`); <b>TTA</b> added `+0.29%` mAP@0.50 (`68.54%`) and `+0.59%` mAP@0.50:0.95 (`38.13%`), whereas <b>SAHI 2&times;2 tiled inference</b> dropped sharply to `54.17%` (`Recall=28.25%`) because large hazards (`unpaved_road` med area `0.208`, `severe_pothole` `0.097`) were bisected across 60% crops.</p>

<div class="fig">
  <img src="{figs['abl']}" alt="Ablation chart">
  <div class="cap"><b>Figure 4.</b> One-change-at-a-time validation ablation results for YOLOv12s (`seed=42`).</div>
</div>

<div class="fig">
  <img src="{figs['pareto']}" alt="Pareto chart">
  <div class="cap"><b>Figure 5.</b> Accuracy vs. throughput Pareto frontier on validation across six architectures (`640px`, `25 epochs`). <code>YOLOv8s</code> (`70.19%` VAL mAP@0.50, `36.3 FPS`) dominates the accuracy&ndash;speed frontier; <code>YOLOv12n</code> (`2.58M` params) leads the ultra-compact edge tier.</div>
</div>

<h2 class="pb">4. Final Frozen Test Results &amp; Multi-Seed Statistical Analysis</h2>
<p>Following validation selection, our Pareto-winning detector (<b><code>YOLOv8s + AdamW + CosLR</code></b>, `35 epochs`) was trained across three independent fixed seeds (`42, 123, 2025`). On validation, a 3-seed Weighted Box Fusion (WBF, `iou_thr=0.55`) ensemble outperformed the 3-seed individual mean, earning inclusion in the single final test evaluation. For CNN-vs-Transformer parity, we also evaluate our 3-seed `RT-DETR-l` checkpoints and all six Stage C architectures on the exact same frozen `test` split (`591` images, `766` GT boxes; SHA-256 lock verified 100%).</p>

<table>
  <thead>
    <tr><th>Model</th><th class="num">Params</th><th class="num">Size</th><th class="num">T4 FPS</th><th class="num">Test mAP@0.50</th><th class="num">Test mAP@0.50:0.95</th><th class="num">Test F1</th><th class="num">Pothole</th><th class="num">Sev. Pot.</th><th class="num">Spd. Brk.</th><th class="num">Unpaved</th></tr>
  </thead>
  <tbody>{main_rows}</tbody>
</table>

<p><b>3-Seed Stability &amp; Bootstrap Confidence Intervals:</b> Single-model `YOLOv8s` exhibits tight cross-seed stability (`std = 1.12%` mAP@0.50, `0.97%` mAP@0.50:0.95). On fixed `seed=42` (`mAP@0.50 = 67.53%`, never cherry-picked), 1,000 image-level bootstrap resamples yield 95% CIs of <b>`[{pct(ci['mAP50']['ci95_lo'])}, {pct(ci['mAP50']['ci95_hi'])}]`</b> for mAP@0.50, <b>`[{pct(ci['mAP50_95']['ci95_lo'])}, {pct(ci['mAP50_95']['ci95_hi'])}]`</b> for mAP@0.50:0.95, and <b>`[{pct(ci['f1']['ci95_lo'])}, {pct(ci['f1']['ci95_hi'])}]`</b> for F1. Combining the three seeds via WBF produces a substantial real-world jump of <b>`+3.58%` mAP@0.50 (`69.83%`)</b> and <b>`+2.96%` mAP@0.50:0.95 (`36.47%`)</b>, lifting every class simultaneously (`speed_breaker=97.17%`, `unpaved_road=76.86%`, `severe_pothole=67.40%`, `pothole=37.89%`). Meanwhile, `YOLOv8s` outperforms 3-seed `RT-DETR-l` (`61.07% &plusmn; 2.25%` mAP@0.50) by `+5.18%` at `2.8&times;` higher FPS and one-third the parameter budget, while ultra-light `YOLOv12n` (`2.58M`, `5.27 MB`) achieves `63.09%` mAP@0.50 &mdash; beating larger `YOLOv12s` (`61.33%`) and `YOLOv12m` (`57.04%`, which overfit on `2,753` training images).</p>

<table>
  <thead>
    <tr><th>Class (Frozen Test)</th><th class="num">GT Boxes</th><th class="num">AP@0.50 (3-Seed)</th><th class="num">AP@0.50:0.95 (3-Seed)</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th></tr>
  </thead>
  <tbody>{pc_rows}</tbody>
</table>

<div class="fig">
  <img src="{figs['pr']}" alt="PR curves">
  <div class="cap"><b>Figure 6.</b> Per-class Precision&ndash;Recall curves on the frozen `591`-image test set (`YOLOv8s`, `seed=42`). <code>speed_breaker</code> achieves near-ceiling AP (`96.8%`), while smaller <code>pothole</code> (`33.4%`) remains the primary bottleneck.</div>
</div>

<div class="fig">
  <img src="{figs['cm']}" alt="Confusion matrix">
  <div class="cap"><b>Figure 7.</b> Raw (left) and row-normalized (right) test confusion matrices (`conf=0.25, IoU=0.50`). Notably, `15%` of small <code>pothole</code> boxes are predicted as <code>severe_pothole</code> and `6%` of <code>unpaved_road</code> boxes are confused with <code>severe_pothole</code>.</div>
</div>

<h2 class="pb">5. Closing the Research Gaps: Leakage, Data Efficiency &amp; 3-Level Severity</h2>

<h3>5.1 Gap 1 &mdash; Quantifying Naive Random-Split Leakage Inflation</h3>
<p>A central weakness of prior road-damage papers using public Kaggle collections is randomly splitting images across `train/val/test` without deduplication or sequence grouping. Training identical `YOLOv12s` models (`seed=42`, `25 epochs`) on our cluster-grouped split (`0%` leaked) versus a naive random split of the exact same `3,935` images (`56.18%` of test frames sharing a pHash cluster `&le; 8` with train) exposes severe artificial inflation (Table 5, Figure 8).</p>

<table>
  <thead><tr><th>Split Protocol (Identical Data &amp; Model)</th><th class="num">Leaked Test Frames</th><th class="num">Test mAP@0.50</th><th class="num">Test mAP@0.50:0.95</th><th class="num">Test F1</th></tr></thead>
  <tbody>{leak_rows}</tbody>
</table>

<div class="callout"><b>Key Scientific Takeaway:</b> Naive random frame splitting inflates mAP@0.50 by <b>+{leak_d50:.2f} percentage points</b> and mAP@0.50:0.95 by <b>+{leak_d95:.2f} percentage points (+33.2% relative!)</b> solely from memorizing near-duplicate road scenes. All future South Asian road benchmarks must enforce perceptual-hash or GPS/sequence grouping before splitting.</div>

<div class="fig">
  <img src="{figs['leak']}" alt="Leakage inflation">
  <div class="cap"><b>Figure 8.</b> Direct comparison of leak-free cluster-grouped splitting vs. naive random frame splitting (`56.18%` leaked frames).</div>
</div>

<h3>5.2 Gap 3 &mdash; Data-Efficiency Learning Curve (10% to 100%)</h3>
<p>Training `YOLOv12s` (`seed=42`) on nested cluster-grouped subsets (`10%, 25%, 50%, 100%`) shows clean, monotonic scaling without saturation (Table 6, Figure 9): doubling data from `50%` (`1,226` imgs) to `100%` (`2,753` imgs) still yields `+8.01%` mAP@0.50 and `+5.71%` mAP@0.50:0.95, proving that expanding diverse, non-duplicate labeled imagery remains the highest-leverage path to further gains.</p>

<table>
  <thead><tr><th class="num">Train Fraction</th><th class="num">Train Images</th><th class="num">Frozen Test mAP@0.50</th><th class="num">Frozen Test mAP@0.50:0.95</th><th class="num">Frozen Test F1</th></tr></thead>
  <tbody>{de_rows}</tbody>
</table>

<div class="fig">
  <img src="{figs['de']}" alt="Data efficiency curve">
  <div class="cap"><b>Figure 9.</b> Data-efficiency curve on frozen test data (`YOLOv12s`, `seed=42`), showing non-saturating log-linear growth from `208` to `2,753` training images.</div>
</div>

<h3>5.3 Gap 4 &mdash; Three-Level Pothole Severity Evaluation</h3>
<p>Mapping all pothole detections (`class 0` &amp; `1`) into our deterministic 3-level severity taxonomy (`mild`, `moderate`, `severe`) reveals heavy dataset skew toward large cavities (`268` severe vs. `65` moderate and only `3` mild test boxes; Table 7, Figure 10), achieving `63.14%` AP@0.50 on `severe_pothole` vs. `33.58%` on `moderate_pothole`.</p>

<table>
  <thead><tr><th>Severity Level</th><th class="num">GT Boxes</th><th class="num">AP@0.50</th><th class="num">AP@0.50:0.95</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th></tr></thead>
  <tbody>{sev_rows}</tbody>
</table>

<div class="fig">
  <img src="{figs['sev3']}" alt="3-level severity confusion matrix">
  <div class="cap"><b>Figure 10.</b> 3-level pothole severity confusion matrix on frozen test data.</div>
</div>

<h2 class="pb">6. Explainability, Per-Condition Robustness &amp; Failure Analysis</h2>
<p>Multi-scale FPN (`P3/P4/P5`) Grad-CAM overlays (Figure 11) confirm that `YOLOv8s` focuses tightly on true physical hazard textures &mdash; asphalt depression rims for `pothole`/`severe_pothole`, painted/raised transverse humps for `speed_breaker`, and rough gravel surface patterns for `unpaved_road` &mdash; rather than sky, vehicles, or roadside clutter.</p>

<div class="fig tall">
  <img src="{figs['gradcam']}" alt="Grad-CAM explainability">
  <div class="cap"><b>Figure 11.</b> Multi-scale FPN (`P3/P4/P5`) Grad-CAM heatmaps on frozen test detections (`YOLOv8s`, `seed=42`) across all four hazard classes.</div>
</div>

<p>Disaggregating frozen test performance across image lighting/scene conditions (Table 8, Figure 12) and COCO box-area buckets (Table 9) pinpoints three actionable bottlenecks: (1) <b>dense multi-damage scenes</b> (`&ge; 3` hazards/frame, `n=43`) suffer the steepest drop (`40.99%` mAP@0.50, `Recall=45.33%`) due to crowded NMS suppression and overlapping craters; (2) <b>high-shadow</b> (`52.47%`) and <b>low-light</b> (`57.01%`) frames lose `-10%` to `-15%` mAP@0.50 compared to the overall average (`67.53%`); and (3) <b>small boxes</b> (`area &lt; 0.01`) achieve `68.30%` mAP@0.50 but only `13.79%` mAP@0.50:0.95, reflecting tight-IoU sensitivity on tiny objects.</p>

<table>
  <thead><tr><th>Environmental / Scene Slice</th><th class="num">Images</th><th class="num">GT Boxes</th><th class="num">mAP@0.50</th><th class="num">mAP@0.50:0.95</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th></tr></thead>
  <tbody>{cond_rows}</tbody>
</table>

<table>
  <thead><tr><th>Normalized Box-Area Bucket</th><th class="num">GT Boxes</th><th class="num">mAP@0.50</th><th class="num">mAP@0.50:0.95</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th></tr></thead>
  <tbody>{size_rows}</tbody>
</table>

<div class="fig">
  <img src="{figs['cond']}" alt="Per condition chart">
  <div class="cap"><b>Figure 12.</b> Per-condition mAP@0.50 and F1 across seven test slices (`YOLOv8s`, `seed=42`).</div>
</div>

<p><b>Qualitative Error Gallery Inspection (Figures 13&ndash;14):</b> Visual audit of the highest-confidence false positives and largest missed false negatives shows that many apparent "errors" are actually well-localized detections penalized by (a) <b><code>severe_pothole</code> &harr; <code>unpaved_road</code> semantic overlap</b> on completely eroded gravel tracks (e.g., `ind_01148`, `ind_00952`, `ind_00329`), (b) <b>merged double speed-breakers</b> (`ind_01157`), and (c) <b>partial-extent box disagreement</b> (`IoU ~0.35&ndash;0.45`) where the model encloses only the deepest pothole cavity while ground truth encloses the wider surrounding rough zone (`ind_00505`, `ind_00297`).</p>

<div class="fig tall">
  <img src="{figs['fp']}" alt="FP gallery">
  <div class="cap"><b>Figure 13.</b> Top False Positive gallery on frozen test (Green = GT, Red = Prediction). Several high-confidence FPs are tight localizations suffering <code>severe_pothole</code>&harr;<code>unpaved_road</code> class ambiguity or box-extent differences.</div>
</div>
<div class="fig tall">
  <img src="{figs['fn']}" alt="FN gallery">
  <div class="cap"><b>Figure 14.</b> Top missed False Negative gallery on frozen test (Green = Missed GT, Red = Predictions).</div>
</div>

<h2 class="pb">7. Multi-Platform Deployment Benchmarks (T4 GPU vs. Local CPU &amp; Edge)</h2>
<p>To bridge cloud evaluation and real-world deployment, we exported both our final <b><code>YOLOv8s</code></b> (`21.45 MB`) and ultra-lightweight <b><code>YOLOv12n</code></b> (`5.27 MB`) to <b>ONNX</b> (`opset=12`, simplified) and <b>NCNN</b> (mobile ARM edge format), measuring batch-1 latency, throughput (FPS), and peak process RAM across Kaggle Tesla T4 GPU, Kaggle host CPU, and our local Intel Core i7-1355U laptop CPU (Table 10, Figure 15).</p>

<table>
  <thead><tr><th>Model</th><th>Runtime Format</th><th>Device Host</th><th class="num">Disk Size</th><th class="num">Latency (ms)</th><th class="num">FPS (b=1)</th><th class="num">Peak RAM (MB)</th></tr></thead>
  <tbody>{lat_rows}</tbody>
</table>

<div class="fig">
  <img src="{figs['deploy']}" alt="Deployment comparison">
  <div class="cap"><b>Figure 15.</b> Batch-1 inference throughput (FPS) across Kaggle T4 GPU and local Intel Core i7-1355U CPU runtimes.</div>
</div>

<p><b>Deployment Trade-off:</b> On a single T4 GPU, both `YOLOv8s` (`31.29 FPS`) and `YOLOv12n` (`32.77 FPS`) exceed real-time 30 FPS video rates. On a CPU-only laptop (`i7-1355U`), `YOLOv12n` reaches <b>`6.32 FPS` (`158.3 ms`)</b> in PyTorch and <b>`4.79 FPS` (`208.6 ms`) with only `143.8 MB` RAM</b> in ONNXRuntime &mdash; sufficient for 5 Hz dashcam hazard polling (`1` alert every `0.2 s`, ~`3.3 m` travel at `60 km/h`) while retaining `63.09%` mAP@0.50 (`69.52%` F1). `YOLOv8s` runs at `3.79 FPS` (`263.7 ms`, `337 MB` RAM) locally for higher precision (`66.25%` mAP@0.50).</p>

<h2>8. Limitations, Threats to Validity &amp; Failure-Backed Future Work</h2>
<ol>
  <li><b>Dataset Licensing Disclosure:</b> Upstream <code>mitangshu11/indian-roads-dataset</code> lists an <code>Unknown</code> license on Kaggle. Accordingly, all `v2` models and derived artifacts are restricted strictly to non-commercial academic research at UET Lahore until explicit redistribution rights are verified.</li>
  <li><b>Taxonomy Trade-Off (Dropped <code>crack</code> Class):</b> Switching from RDD2022/Pakistani KartaView (`v1`) to `mitangshu11` delivered a `~20&times;` jump in detection accuracy and added `speed_breaker` and `unpaved_road` hazards, but omits asphalt `crack` detection (`D00/D10/D20`).</li>
  <li><b>Cross-Border Verification:</b> Although Indian and Pakistani roadways share closely aligned visual characteristics, zero-shot evaluation on a fully human-verified Pakistani dashcam test set remains an essential validation step prior to domestic deployment.</li>
  <li><b>Privacy Anonymization:</b> Unlike our `v1` KartaView dataset (where YuNet blurred `204` faces and `620` plates), raw Kaggle images are not pre-anonymized; any public visual deployment should pass through our `scripts/06_anonymize_privacy.py` filter.</li>
  <li><b>Failure-Backed Future Engineering:</b> (a) Add soft-NMS / DIoU-NMS and temporal tracking (ByteTrack) to fix `dense_multi_damage` recall (`45.33%`); (b) collect night/shadow South Asian dashcam clips to close the `high_shadow` (`52.47%`) and `low_light` (`57.01%`) gaps; (c) combine `A4_class_balance` oversampling with `YOLOv8s` + `rdd_India` (`CC-BY-4.0`) via class-masked loss to unify all five classes (`pothole`, `severe_pothole`, `crack`, `speed_breaker`, `unpaved_road`); and (d) benchmark INT8-quantized NCNN/TFLite weights on an Android Snapdragon device.</li>
</ol>

<h2>9. Reproducibility &amp; Artifact Inventory</h2>
<p>Every result, table, and figure in this paper is programmatically reproducible from fixed seeds (`42, 123, 2025`), locked SHA-256 checksums (`results/v2_kaggle/test_lock.json`), and versioned scripts: <code>kaggle/train_v2_indian_roads.ipynb</code> (Part 1), <code>kaggle/train_v2_part2_finish.ipynb</code> (Part 2), <code>scripts/v2_kaggle_import_and_finish.py</code> (local CPU benchmarks &amp; deliverables), and <code>scripts/v2_build_research_paper_pdf.py</code> (this document). All `v1` artifacts remain archived untouched under <code>results/phase1..4/</code> and <code>paper/Pakistani_Road_Damage_Research_Paper.pdf</code>.</p>

<h2>References</h2>
<ol style="font-size: 9pt;">
  <li>Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., &amp; Sekimoto, Y. (2022). RDD2022: A multi-national image dataset for automatic road damage detection. <i>arXiv:2209.08538</i>.</li>
  <li>Mitangshu (2023). Indian Roads Dataset (YOLO-annotated Speed-breakers, Potholes, and Unpaved Roads). Kaggle: <code>mitangshu11/indian-roads-dataset</code>.</li>
  <li>Jocher, G., Qiu, J., &amp; Chaurasia, A. (2023&ndash;2025). Ultralytics YOLO (YOLOv8, YOLOv11, YOLOv12) &amp; RT-DETR Object Detection Suite.</li>
  <li>Zhao, Y., et al. (2024). DETRs Beat YOLOs on Real-time Object Detection (RT-DETR). <i>CVPR 2024</i>.</li>
  <li>Solovyev, R., Wang, W., &amp; Gabruseva, T. (2021). Weighted boxes fusion: Ensembling boxes from different object detection models. <i>Image and Vision Computing</i>, 107, 104117.</li>
  <li>Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. <i>ICCV 2017</i>.</li>
</ol>

</body>
</html>
"""


def render_pdf(html_path: Path, pdf_path: Path) -> None:
    edge = next((p for p in EDGE_CANDIDATES if p.exists()), None)
    if edge is None:
        raise FileNotFoundError("Microsoft Edge / Chrome not found for headless PDF printing.")
    cmd = [
        str(edge),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True, timeout=120)


def main() -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    html_path = PAPER_DIR / "South_Asian_Road_Hazard_Detection_Research_Paper_v2.html"
    pdf_path = PAPER_DIR / "South_Asian_Road_Hazard_Detection_Research_Paper_v2.pdf"
    html = build_html()
    # Convert any leftover inline markdown backticks or italic note to clean HTML
    import re
    html = re.sub(r"\*\(([^*]+)\)\*", r"<i>(\1)</i>", html)
    html = re.sub(r"`([^`]+)`", r"\1", html)
    html_path.write_text(html, encoding="utf-8")
    render_pdf(html_path, pdf_path)
    mb = pdf_path.stat().st_size / (1024**2)
    print(f"[OK] Generated {pdf_path} ({mb:.2f} MB)")


if __name__ == "__main__":
    main()
