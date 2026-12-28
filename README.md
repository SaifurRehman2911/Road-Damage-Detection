# South Asian / Pakistani Road Hazard Detection — End-to-End ML Research System (`v1` & `v2`)

**Institution:** BS Data Science, University of Engineering & Technology (UET) Lahore  
**Versions:**
- **`v2` (Current Production / Research Paper Track — `results/v2_kaggle/`, `kaggle/`, `paper/South_Asian_Road_Hazard_Detection_Research_Paper_v2.pdf`):** Leak-free South Asian road hazard detection on `mitangshu11/indian-roads-dataset` (`3,935` deduplicated images after removing `527` exact duplicates; `4` classes: `pothole`, `severe_pothole`, `speed_breaker`, `unpaved_road`) trained on Kaggle Tesla T4 GPU across 6 architectures & 3 seeds (`42, 123, 2025`), achieving **`66.25% ± 1.12%` frozen test mAP@0.50** (`YOLOv8s`), **`69.83%` mAP@0.50** (3-seed WBF ensemble), and proving **`+9.73%` artificial mAP@0.50 inflation** from naive random frame splitting (`56.18%` leaked frames). See [LOG.md](LOG.md) and [ONE_PAGE_SUMMARY_v2.md](results/v2_kaggle/step5_deliverables/ONE_PAGE_SUMMARY_v2.md).
- **`v1` (Archived Baseline — Untouched under `results/phase1..4/`, `paper/Pakistani_Road_Damage_Research_Paper.pdf`):** Original CPU-only Pakistani KartaView prototype (`1,780` anonymized images, `3` classes: `pothole`, `severe_pothole`, `crack`, `models/yolo12s_RDD2022_best.pt`, test `mAP@0.50 = 3.33% ± 1.75%`), diagnosed in `results/v2/step1_diagnosis/DIAGNOSIS_REPORT.md`.

**Local Hardware:** **13th Gen Intel Core i7-1355U** (12 logical cores, Windows 11, PyTorch `2.15.0+cpu`, Ultralytics `8.4.230`) | **Cloud GPU (`v2`):** Kaggle **NVIDIA Tesla T4** (15 GB VRAM)

---

## Project Structure

```text
Project/
├── run_app.bat                          # Single-command Windows launcher for RoadWatch PK web app
├── README.md                            # Master project overview & engineering log
├── .gitignore
├── frontend/                            # RoadWatch PK React + Vite + Leaflet web UI
│   ├── src/                             # Components: ReportView, MapView, DashboardView, AdminView, AboutView
│   ├── dist/                            # Pre-built production bundle (139.7 KB gzipped)
│   └── package.json
├── backend/                             # RoadWatch PK FastAPI + ONNX Runtime + SQLite + Privacy API
│   ├── main.py                          # Single-process FastAPI server + static SPA host
│   ├── inference.py                     # Raw ONNX Runtime FP32 engine (8 threads, TLS buffer, NumPy NMS)
│   ├── severity.py                      # Deterministic ANNOTATION_GUIDE.md severity classifier
│   ├── privacy.py                       # YuNet face + Pakistani plate anonymizer (background pool)
│   ├── dedup.py                         # 25 m Haversine same-family de-duplication
│   ├── db.py / cache.py / rate_limit.py / exif_utils.py / schemas.py / config.py
│   ├── config.yaml                      # Central app config (models, thresholds, privacy, rate limits)
│   ├── .env / .env.example              # Runtime secrets (ADMIN_PASSWORD, MODEL_MODE, HOST/PORT)
│   └── requirements.txt                 # Web app runtime dependencies
├── models/                              # All ML weights organized by role
│   ├── trained/                         # Serving v2 models: FINAL_yolov8s_seed42 (.onnx/.pt), M_yolo12n (.onnx/.pt)
│   ├── pretrained/                      # Base RDD2022 YOLOv12s, YOLOv12n, independent silver-label annotators
│   └── privacy/                         # OpenCV Zoo YuNet face detector (face_detection_yunet_2023mar.onnx)
├── data/                                # Datasets & web app runtime storage
│   ├── app_storage/                     # RoadWatch PK SQLite WAL database & anonymized images/thumbs/annotated
│   ├── raw/ / raw_videos/ / cleaned/ / dataset/ / manual_review/ / spot_check/ / quarantine/
│   ├── v2/                              # v2 dataset metadata & external sources
│   └── sources.csv                      # Complete provenance log (NEVER discard)
├── training/                            # End-to-end ML training pipeline & cloud notebooks
│   ├── scripts/                         # All 35 ML data collection, cleaning, training, eval & paper scripts
│   ├── kaggle/                          # Kaggle Tesla T4 notebooks (train_v2_indian_roads.ipynb, Part 2)
│   ├── config.yaml / requirements.txt   # Training pipeline config & pinned ML dependencies
│   └── run_all.ps1 / run_all.sh         # Reproducible ML pipeline runners
├── results/                             # All experiment artifacts (v1 phase1..4, v2_kaggle, exports, runs)
├── tests/                               # Automated test suite & performance benchmarks (24/24 passing)
│   ├── test_unit.py / test_api.py / test_smoke.py / test_ui_playwright.py
│   ├── data/                            # Copied sample road images for tests & demo seeding
│   └── benchmarks/                      # bench_app.py, bench_onnx_vs_pt.py, seed_demo_lahore.py, capture_demo_shots.py
└── docs/                                # All documentation, research paper, presentations & demo assets
    ├── paper/                           # Research papers (v1 & v2 PDF + HTML)
    ├── presentations/                   # Professional, Funny, and Real-Memes PowerPoint decks
    ├── demo/                            # 5 live screenshots, DEMO_SCRIPT.md, lahore_sample_reports.json
    ├── README_APP.md                    # Web app setup, phone HTTPS tunnel, cloud hosting & API docs
    ├── APP_REPORT.md                    # Architecture diagram, measured latency benchmarks & paper text
    ├── COMPLETE_PROJECT_REPORT.md       # Full end-to-end project report
    ├── ANNOTATION_GUIDE.md              # Class & severity annotation rules
    ├── LOG.md / PLAN.md                 # Experiment & engineering logs
```

> **Quick Start (RoadWatch PK Web App):** Run `.\run_app.bat` from the project root. See [docs/README_APP.md](docs/README_APP.md) for API docs, phone HTTPS demo instructions, and configuration.

---

## Engineering Log (What Worked, What Failed & How It Was Fixed)

### Environment, Tooling & Pipeline Fixes
- **What worked:** Created a Python `3.12.0` virtual environment (`.venv` with `--system-site-packages`) so `torch 2.15.0+cpu`, `ultralytics 8.4.230` (native YOLO12 `AAttn`/`A2C2f` support verified against `yolo12s-road-damage-rdd2022/handler.py`), `opencv-python 5.1.0.95`, `onnx 1.23.2`, and `onnxruntime 1.32.0` installed cleanly and were pinned in `requirements.txt`.
- **What failed & how it was fixed:**
  1. **PyTorch R2 CDN stall:** Downloading CPU `torch` from `download-r2.pytorch.org` stalled -> switched to PyPI (`files.pythonhosted.org`).
  2. **OpenCV 5.1 Haar cascade removal:** `opencv-python-headless==5.1.0.95` removed `cv2.CascadeClassifier` and Haar XMLs -> upgraded `scripts/06_anonymize_privacy.py` to OpenCV Zoo's neural **YuNet** face detector (`cv2.FaceDetectorYN`, `face_detection_yunet_2023mar.onnx`, MIT licence) plus a Sobel-X contour Pakistani license-plate detector.
  3. **COCO 101-point AP edge-case bug:** `scripts/test_pipeline_smoke.py` caught a duplicate `1.0` recall interpolation bug in `compute_ap_101()` -> replaced with exact COCO right-envelope 101-point AP; all invariant tests pass.
  4. **Ultralytics settings permission error in sandbox:** Writing to `%APPDATA%\Ultralytics\settings.json` failed under sandbox restrictions -> set workspace-local `YOLO_CONFIG_DIR=.ultralytics` inside `scripts/utils_io.py`.
  5. **Independent open-vocabulary download bottleneck:** `yolov8s-worldv2.pt` (24.7 MB) + OpenAI CLIP (~350 MB) downloaded at ~35 KB/s from GitHub -> switched to two compact Hugging Face road-damage models (`tahaUgan/pothole-yolo11n`, 5.54 MB + `mostafaasaad32/yolo_road_crack_detection`, 48.05 MB) for non-circular silver-standard labeling.
  6. **Background imbalance & CPU training budget:** RDD2022 pseudo-labels produced `59` positive vs `1,186` background (`95.3%` empty) train frames -> implemented deterministic background-balanced train manifests (`train_balanced_seed*.txt`: `59` positive + `118` sampled Pakistani background = `177` images/epoch, strictly inside `train`) with backbone transfer-learning freeze (`freeze=10`), preventing background collapse and cutting CPU training to ~16 min/seed.
  7. **Single-scale Grad-CAM zero-gradient trap:** Hooking only the final P5 layer (`nn_model.model[-2]`) produced zero gradients whenever top detections fired on P3/P4 -> upgraded `scripts/12_evaluate_and_analyze.py` to **multi-scale P3/P4/P5 FPN Grad-CAM fusion** across all inputs to the `Detect` head.

---

## Phase 1 — Data Collection, Cleaning, Deduplication & Privacy Anonymization

### Sources Checked & Provenance Summary (`data/sources.csv`)
- **KartaView API 2.0 (`CC-BY-SA-4.0`) — SUCCEEDED:**
  - Checked `https://api.kartaview.org/robots.txt` (no restrictive rules).
  - *What failed first:* `GET /2.0/photo/` capped `radius` at `[1, 500] m` and rejected `ipp`; older 2018 `storage*.openstreetcam.org` URLs dropped connections.
  - *What worked:* `GET /2.0/sequence/?countryCode=PK` discovered **1,766 Pakistani street-level sequences across 27 cities/regions**. Sampling newest sequences via `cdn.kartaview.org` (`imageLthUrl`, 1280×720) with polite rate limits, retries, descriptive User-Agent, and round-robin city interleaving collected **1,850** raw images across **166 sequences** (`5` failed requests).
- **Wikimedia Commons API — UNREACHABLE ON THIS NETWORK:** DNS resolution for `commons.wikimedia.org` failed (`getaddrinfo failed`). `scripts/02_collect_wikimedia.py` skips gracefully and remains ready.
- **Hugging Face (`EDK-Earth/road-safety-vulnerable-road-users`, `CC-BY-4.0`) — PARTIAL/SKIPPED:** Metadata API succeeded, but `datasets-server.huggingface.co/search` returned HTTP 500. Local zip/folder ingestion (`data/raw/open_datasets/`) remains supported via `scripts/03_collect_open_datasets.py`.
- **YouTube / Social Media:** Skipped per ToS & robots.txt rules; local dashcam video frame extraction (`1 fps`) is supported via `scripts/04_extract_video_frames.py` (`data/raw_videos/`).

### Cleaning & 64-Bit pHash Deduplication (`scripts/05_clean_and_dedup.py`)
- **Total raw fetched:** `1,850`
- **Quality rejections:** `49` (`36` blurry with Laplacian variance `< 45`, `12` too dark `< 25` mean grayscale, `1` overexposed glare `> 240`, `0` tiny/corrupt/non-road)
- **pHash Deduplication (`1,620,900` pairwise comparisons):**
  - Chosen threshold: **Hamming distance `<= 8`**, empirically verified on real sample pairs in `results/phase1/phash_threshold_justification.png` and `phash_distance_histogram.png` (`d <= 8` merges genuine near-duplicate consecutive frames keeping the sharpest frame; `d >= 9` preserves distinct road scenes).
  - Removed `21` near-duplicates across `8` multi-member duplicate groups (tracked together in `results/phase1/duplicate_groups.csv`).
- **Final usable dataset:** **`1,780` Pakistani road images** across **`164` unique sequences** and **`26` cities/regions** (**target of `1,500` met**).

### Privacy Anonymization (`scripts/06_anonymize_privacy.py`)
- Applied OpenCV Zoo YuNet (`score >= 0.55`) + Pakistani license-plate detector with pixelation + `51×51` Gaussian blur on all `1,780` usable images before writing to `data/cleaned/`:
  - **Images with blurred regions:** `563`
  - **Face regions blurred:** `204`
  - **License plate regions blurred:** `620`
  - Visual audit: `results/phase1/privacy_samples.png` & `results/phase1/privacy_report.json`.

### Phase 1 Coverage Breakdown (`results/phase1/dataset_distribution.png`, `dataset_summary.json`)
- **Top Cities/Regions (26 total):** Gujrat (`96`), Gujranwala (`95`), Peshawar (`95`), Sialkot (`95`), Punjab Rural Highway (`95`), Swat (`86`), Karachi (`85`), Hyderabad (`84`), Islamabad (`84`), Sargodha (`82`), Lahore (`81`), Sahiwal (`79`), Mardan (`74`), Sindh Rural Highway (`73`), Rawalpindi (`73`), plus Faisalabad, Multan, Gilgit, Murree, Abbottabad, Bahawalpur, Sheikhupura, KPK Mountain Highway, etc.
- **Road Types:** `urban_street` (`1,445`), `highway` (`288`), `rural_unpaved` (`47`)
- **Lighting:** `day` (`1,636`), `bright_glare` (`117`), `dusk_lowlight` (`27`)
- **Surface/Weather:** `dry_clear` (`1,521`), `wet_reflective` (`224`), `hazy_dusty` (`35`)

---

## Phase 2 — Leak-Free Group Split, Pseudo-Labeling & Non-Circular Reference Labels

### Group-Level Split & Train Pseudo-Labeling (`scripts/08_split_and_annotate.py`)
- **Leak-free group split (zero sequence overlap; `data/dataset/data.yaml`):**
  - `train`: `1,245` images (`69.94%`) across `117` sequences (`25` cities/regions)
  - `val`: `268` images (`15.06%`) across `24` sequences (`23` cities/regions)
  - `test`: `267` images (`15.00%`) across `23` sequences (`21` cities/regions)
- **Confidence threshold sweep on `val` (`results/phase2/conf_threshold_sweep_val.csv` & `.png`):**
  - Swept `[0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]` on `val`; chose **`conf = 0.25`** (stable plateau before drop-off).
- **Train RDD2022 pseudo-labels (`conf = 0.25`, `ANNOTATION_GUIDE.md` severe_pothole rule):**
  - `59` positive images (`4.74%`), `1,186` background images (`95.26%`)
  - `61` boxes total: **`18` pothole, `4` severe_pothole, `39` crack** (sanity grid: `results/phase2/positive_pseudo_samples.png`).
- **Manual review & spot-check deliverables:**
  - **CVAT YOLO 1.1:** `data/manual_review/val_cvat_preannotations_yolo11.zip`, `test_cvat_preannotations_yolo11.zip` (+ `val_cvat/`, `test_cvat/`)
  - **Label Studio:** `data/manual_review/label_studio_config.xml`, `val_label_studio.json`, `test_label_studio.json`
  - **Local Browser Annotator:** `scripts/08a_local_annotator.py` (`http://127.0.0.1:8765/`, auto-saving to `data/manual_review/verified_{val,test}/`)
  - **10% Train Spot-Check Sheet:** `124` random train images rendered with overlays (`data/spot_check/overlays/`, `spot_check_sheet_01.png`–`11.png`, `spot_check_review.csv`)

### Independent Non-Circular `val` & `test` Reference Labels (`scripts/08d_generate_independent_silver_labels.py`)
Because no manual box edits had been saved in `data/manual_review/` and evaluating RDD2022 against its own predictions would be circular, we generated **independent non-RDD2022 silver-standard reference labels** for `val` and `test`:
- **Independent annotators (zero RDD2022 YOLOv12s weights used):**
  - `tahaUgan/pothole-yolo11n` (`models/independent_annotators/pothole_yolo11n.pt`; `Pothole` kept, `Sewage-Manhole` dropped)
  - `mostafaasaad32/yolo_road_crack_detection` (`models/independent_annotators/crack_yolo.pt`; longitudinal/transverse/alligator cracks -> `crack`, `pothole` -> `pothole`/`severe_pothole`, `other corruption` dropped)
  - Combined with road-plane geometric filtering (`yc >= 0.42`, area in `[0.0004, 0.55]`), class NMS (`IoU=0.45`), and the exact measurable `severe_pothole` rule.
- **Counts:**
  - `val` (`268` images): `41` positive (`227` background), **`46` boxes** (`28` pothole, `6` severe_pothole, `12` crack) — audit: `results/phase2/independent_val_audit.png`
  - `test` (`267` images): `31` positive (`236` background), **`34` boxes** (`20` pothole, `6` severe_pothole, `8` crack) — audit: `results/phase2/independent_test_audit.png`
- **Provenance & replacement:** Logged explicitly in `data/manual_review/SILVER_REFERENCE_METADATA.json`. Replacing them with human-verified labels is a single command via `scripts/08b_import_verified_labels.py`.

---

## Phase 3 — Model Development (13th Gen Intel Core i7-1355U CPU)

All fine-tuning runs used `imgsz=416`, `batch=8`, `epochs=12`, `patience=6`, `freeze=10`, **train-only augmentations** (`fliplr=0.5`, `degrees=7.0`, `hsv_h=0.015`, `hsv_s=0.45`, `hsv_v=0.40`, `mosaic=0.8`, `scale=0.35`, `translate=0.10`; `val` and `test` untouched), and balanced train manifests (`59` positive + `118` background = `177` images/epoch).

| Run | Architecture | Seed | Best Epoch | Val P | Val R | Val mAP50 | Val mAP50-95 | Checkpoint |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `E2_yolo12s_seed42` | YOLOv12s (RDD2022 init) | 42 | 12 | 0.5631 | 0.2222 | 0.2065 | 0.0915 | `results/runs/E2_yolo12s_seed42/weights/best.pt` |
| `E2_yolo12s_seed123` | YOLOv12s (RDD2022 init) | 123 | 6 | 0.8799 | 0.1389 | 0.1889 | 0.0966 | `results/runs/E2_yolo12s_seed123/weights/best.pt` |
| `E2_yolo12s_seed2025` | YOLOv12s (RDD2022 init) | 2025 | 4 | 0.5822 | 0.1640 | 0.1635 | 0.0793 | `results/runs/E2_yolo12s_seed2025/weights/best.pt` |
| **E2 Mean ± Std (`n=3`)** | **YOLOv12s** | — | — | **0.6751 ± 0.1776** | **0.1750 ± 0.0427** | **0.1863 ± 0.0216** | **0.0891 ± 0.0089** | `results/runs/E2_multiseed_val_aggregate.json` |
| `E4_yolo12n_seed42` | YOLOv12n (COCO init) | 42 | — | 0.3670 | 0.0556 | 0.0217 | 0.0075 | `results/runs/E4_yolo12n_seed42/weights/best.pt` |

---

## Phase 4 — Evaluation, Export Benchmarking & Error Analysis (`results/phase4/`)

### 1. Pakistani Test Set Metrics (`N=267` images, `34` boxes, `conf=0.25`, `imgsz=416`)
| Experiment | Precision (micro) | Recall (micro) | F1 (micro) | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| **E1: Original RDD2022 YOLOv12s (Zero-Shot)** | 0.0000 | 0.0000 | 0.0000 | 0.0388 | 0.0240 |
| `E2_yolo12s_seed42` | 0.1429 | 0.0294 | 0.0488 | 0.0317 | 0.0148 |
| `E2_yolo12s_seed123` | 0.0377 | 0.0588 | 0.0460 | 0.0167 | 0.0089 |
| `E2_yolo12s_seed2025` (Best Test mAP50) | 0.0588 | 0.0294 | 0.0392 | **0.0515** | **0.0257** |
| **E2 Multi-Seed Mean ± Std (`n=3`)** | **0.0798** | **0.0392** | **0.0447 ± 0.0049** | **0.0333 ± 0.0175** | **0.0165** |
| **E4: Lightweight `yolo12n` (COCO init, seed 42)** | 0.0000 | 0.0000 | 0.0000 | 0.0027 | 0.0006 |

#### Per-Class Test Metrics — E1 vs Best E2 (`seed2025`) vs E4 (`yolo12n`)
| Class (`GT boxes`) | E1 P / R / F1 | E1 mAP50 / 50-95 | Best E2 P / R / F1 | Best E2 mAP50 / 50-95 | E4 mAP50 / 50-95 |
|---|---|---|---|---|---|
| `pothole` (`20`) | 0.000 / 0.000 / 0.000 | 0.0034 / 0.0018 | 0.000 / 0.000 / 0.000 | 0.0024 / 0.0014 | 0.0024 / 0.0008 |
| `severe_pothole` (`6`) | 0.000 / 0.000 / 0.000 | 0.0000 / 0.0000 | 0.000 / 0.000 / 0.000 | 0.0002 / 0.0000 | 0.0000 / 0.0000 |
| `crack` (`8`) | 0.000 / 0.000 / 0.000 | 0.1131 / 0.0702 | **0.0667 / 0.1250 / 0.0870** | **0.1518 / 0.0756** | 0.0056 / 0.0012 |

### 2. Model Footprint, ONNX/TFLite Export & Batch-1 CPU Latency Benchmarks
| Model | Format | Size (MB) | Params | GFLOPs (`416px` / `640px`) | Mean Latency (ms) | p50 Latency (ms) | FPS (batch=1) | Status |
|---|---|---:|---:|---|---:|---:|---:|---|
| `E2_yolo12s_seed2025` | PyTorch (`.pt`) | 18.89 | 9,232,041 | 9.3 / 23.2 | 262.65 | 265.46 | 3.81 | OK |
| `E2_yolo12s_seed2025` | ONNX (`onnxruntime` CPU) | 37.12 | 9,232,041 | 9.3 / 23.2 | 344.42 | 327.01 | 2.90 | OK |
| `E4_yolo12n_seed42` | PyTorch (`.pt`) | 5.51 | 2,572,113 | 2.9 / 7.4 | 200.66 | 196.62 | 4.98 | OK |
| `E4_yolo12n_seed42` | ONNX (`onnxruntime` CPU) | 10.48 | 2,572,113 | 2.9 / 7.4 | **157.28** | **151.12** | **6.36** | OK |
| `E2` / `E4` | TFLite (CPU) | — | — | — | — | — | — | Skipped (`tensorflow` + `onnx2tf` ~600 MB not installed) |

### 3. Slice-Based Error Analysis & Visual Diagnostics (`results/phase4/`)
| Test Slice | Images | GT Boxes | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `all_test` | 267 | 34 | 0.0588 | 0.0294 | 0.0392 | 0.0515 | 0.0257 |
| `small_potholes` (`area < 1%`) | 6 | 7 | 0.0000 | 0.0000 | 0.0000 | 0.0213 | 0.0063 |
| `clustered_damage_ge3` | 0 | 0 | — | — | — | — | — |
| `heavy_shadows` | 63 | 3 | 0.0000 | 0.0000 | 0.0000 | 0.0006 | 0.0001 |
| `strong_lane_markings` | 114 | 17 | 0.1000 | 0.0588 | 0.0741 | 0.0578 | 0.0288 |

**Error Analysis Takeaways** (`confusion_matrix_best_e2.png`, `gallery_false_positives.png`, `gallery_false_negatives.png`, `gradcam/gradcam_grid.png`):
1. **Teacher blind-spot propagation:** RDD2022 pseudo-labeling generated only `18` pothole and `4` severe_pothole boxes across `1,245` train images, starving pothole recall (`0` TP at `conf=0.25`) while `crack` (`39` train boxes) improved from `mAP50 = 0.1131` (E1) to `0.1518` (best E2) and `F1` from `0.0000` to `0.0870–0.1538`.
2. **Concrete median barriers & cabin pillars:** Grad-CAM and the FP gallery pinpoint vertical joints on concrete highway Jersey barriers (`kartaview_925e1b70`, `a98d30d6`) and interior van pillars (`0ac6caaa`, `5b2ec4da`, `74e4495d`) as primary false-positive triggers.
3. **Shadows vs. lane markings:** Heavy shadows caused near-complete collapse (`mAP50 = 0.0006` across `63` images), whereas strong lane markings (`114` images) did not degrade detection (`mAP50 = 0.0578`).
4. **Domain transfer vs. lightweight nano:** RDD2022-initialized `yolo12s` outperformed COCO-initialized `yolo12n` by `19×` on test `mAP50` (`0.0515` vs `0.0027`), while `yolo12n` ONNX delivered `6.36 FPS` (`2.2×` faster than `yolo12s` ONNX on CPU).

---

## Limitations & Remaining Optional Work

1. **Manual human ground truth (`val`/`test`) pending:** Current evaluations use independent non-RDD2022 silver-standard labels rather than manual human boxes (with minor silver-label noise such as painted curb `kartaview_4a9e9d4f`). Annotate `val`/`test` in CVAT or `scripts/08a_local_annotator.py` and import via `scripts/08b_import_verified_labels.py`.
2. **10% train spot-check error estimate pending human scoring:** Overlays (`124` images) and `data/spot_check/spot_check_review.csv` are ready; fill in `human_tp`/`human_fp`/`human_fn` and run `scripts/08c_verify_spot_check_metrics.py`.
3. **Single reachable open source & sparse pothole pseudo-labels:** Wikimedia Commons DNS failed and HF search returned HTTP 500, so all `1,780` usable images came from KartaView (`CC-BY-SA-4.0`). Adding a human-labeled Pakistani pothole dataset (e.g., Lahore *Pothole Patrol*) into `data/raw/open_datasets/` is the highest-impact way to boost pothole recall.
4. **TFLite export skipped:** Requires `tensorflow` + `onnx2tf` (~600 MB), omitted to avoid unapproved large downloads; installing them enables TFLite export and benchmarking automatically inside `scripts/12_evaluate_and_analyze.py`.

---

## Exact Commands to Reproduce

### Windows PowerShell
```powershell
# 0. Verify environment, YOLO12 support, and unit invariants
.\.venv\Scripts\python.exe scripts/00_setup_check.py
.\.venv\Scripts\python.exe scripts/test_pipeline_smoke.py

# 1. Phase 1: Collect, clean, pHash dedup, YuNet face + plate blur, report
.\run_all.ps1 -Stage phase1

# 2. Phase 2: Leak-free split, val conf sweep, train RDD2022 pseudo-labels, CVAT/LS export, 10% spot-check
.\run_all.ps1 -Stage phase2

# 2B. Option A — Manual human review in local browser annotator (http://127.0.0.1:8765/)
.\.venv\Scripts\python.exe scripts/08a_local_annotator.py --host 127.0.0.1 --port 8765
.\.venv\Scripts\python.exe scripts/08b_import_verified_labels.py --val-labels data/manual_review/verified_val --test-labels data/manual_review/verified_test --reviewer "YourName"
.\.venv\Scripts\python.exe scripts/08c_verify_spot_check_metrics.py

# 2B. Option B — Reproduce the non-circular independent silver-standard val/test labels used in this run
.\.venv\Scripts\python.exe scripts/08d_generate_independent_silver_labels.py

# 3. Phase 3: E1 domain gap, E2 3-seed YOLOv12s fine-tune, E4 lightweight yolo12n
.\run_all.ps1 -Stage phase3

# 4. Phase 4: Per-class test metrics, PyTorch/ONNX/TFLite benchmarks, confusion matrix, FP/FN, slices, Grad-CAM
.\run_all.ps1 -Stage phase4
```

### Bash / Git Bash / WSL
```bash
./run_all.sh phase1
./run_all.sh phase2
.venv/Scripts/python.exe scripts/08d_generate_independent_silver_labels.py   # or 08b_import_verified_labels.py
./run_all.sh phase3
./run_all.sh phase4
```
