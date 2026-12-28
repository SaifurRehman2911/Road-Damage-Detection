"""
v2_build_real_memes_deck.py
Builds the natural, authentic, real-world-meme Funny & Interactive 15-slide
PowerPoint presentation:
  presentations/South_Asian_Road_Hazard_Detection_RealMemes_Interactive.pptx

Uses 12 REAL-WORLD internet meme templates (Imgflip/Memegen — ZERO AI art!)
paired with 100% identical complete technical metrics, real project charts,
interactive teacher/class prompts, and full alternating speaker notes for:
  - Muhammad Omer Ansar (2024-DS-51)
  - Saif ur Rehman (2024-DS-21)
  BS Data Science, UET Lahore
"""
from __future__ import annotations

from pathlib import Path

from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

# Reuse the clean DeckBuilder primitives & verified figure paths
from v2_build_presentations import FIGS, PRES_DIR, DeckBuilder


REAL_MEMES = PRES_DIR / "real_memes" / "composed"
OUT_PPTX = PRES_DIR / "South_Asian_Road_Hazard_Detection_RealMemes_Interactive.pptx"


class RealMemeDeckBuilder(DeckBuilder):
    def __init__(self) -> None:
        super().__init__("fun")

    def build_real_memes(self, out_path: Path) -> None:
        rm = {
            "uno": REAL_MEMES / "01_uno_speedbreaker.jpg",
            "pigeon": REAL_MEMES / "02_pigeon_v1_tree.jpg",
            "fine": REAL_MEMES / "03_this_is_fine_cpu.jpg",
            "drake": REAL_MEMES / "04_drake_leakfree.jpg",
            "spidey": REAL_MEMES / "05_spiderman_leakage.jpg",
            "harold": REAL_MEMES / "06_harold_symlink_bug.jpg",
            "distracted": REAL_MEMES / "07_distracted_yolov8s.jpg",
            "doge": REAL_MEMES / "08_doge_v1_vs_v2.jpg",
            "stonks": REAL_MEMES / "09_stonks_data_eff.jpg",
            "cat": REAL_MEMES / "10_cat_unpaved_vs_pothole.jpg",
            "rollsafe": REAL_MEMES / "11_rollsafe_onnx_ram.jpg",
            "pikachu": REAL_MEMES / "12_pikachu_sahi.jpg",
        }
        for k, p in rm.items():
            if not p.exists():
                raise FileNotFoundError(f"Missing composed real meme '{k}': {p}")

        # ==================================================================
        # SLIDE 1: TITLE SLIDE (BOTH) — Real UNO Draw 25 Meme
        # ==================================================================
        self.slide_num += 1
        s1 = self.prs.slides.add_slide(self.blank)
        self._set_bg(s1, self.t["cover_bg"])
        self.add_rect(s1, 0, 0, 0.22, 7.5, self.t["accent"], None, rounded=False)

        self.add_text(s1, 0.65, 0.40, 7.2, 0.36, "UET LAHORE  •  BS DATA SCIENCE  •  INTERACTIVE PRESENTATION", size=12, bold=True, color=RGBColor(0xFB, 0xBF, 0x24))
        self.add_text(
            s1, 0.65, 0.85, 7.2, 1.75,
            "Teaching AI to Survive\nSouth Asian Roads",
            size=38, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF),
        )
        self.add_text(
            s1, 0.65, 2.65, 7.1, 0.95,
            "Leak-Free Road Hazard Detection & Severity Estimation\n(Potholes, Severe Potholes, Unmarked Speed-Breakers & Unpaved Roads)",
            size=15, italic=True, color=RGBColor(0xFE, 0xD7, 0xAA),
        )
        # Presenters card
        self.add_rect(s1, 0.65, 3.80, 7.1, 1.48, RGBColor(0x27, 0x27, 0x44), self.t["accent"], border_pt=1.6, rounded=True)
        self.add_text(s1, 0.88, 3.92, 6.6, 0.32, "PRESENTED JOINTLY BY:", size=11, bold=True, color=RGBColor(0xFB, 0xBF, 0x24))
        self.add_text(s1, 0.88, 4.30, 6.6, 0.40, "Muhammad Omer Ansar  (2024-DS-51)", size=17.5, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
        self.add_text(s1, 0.88, 4.74, 6.6, 0.40, "Saif ur Rehman  (2024-DS-21)", size=17.5, bold=True, color=RGBColor(0x67, 0xE8, 0xF9))

        for idx, (kv, kl) in enumerate([("20× Jump", "3.3% -> 69.8% WBF"), ("+9.73%", "Leakage Bias Caught"), ("96.5%", "Speed-Breaker AP")]):
            kx = 0.65 + idx * 2.42
            self.add_rect(s1, kx, 5.55, 2.26, 1.12, RGBColor(0x27, 0x27, 0x44), RGBColor(0xFB, 0x92, 0x3C), border_pt=1.0, rounded=True)
            self.add_text(s1, kx + 0.06, 5.68, 2.14, 0.42, kv, size=18, bold=True, color=RGBColor(0xFB, 0xBF, 0x24), align=PP_ALIGN.CENTER)
            self.add_text(s1, kx + 0.06, 6.16, 2.14, 0.40, kl, size=10, color=RGBColor(0xE2, 0xE8, 0xF0), align=PP_ALIGN.CENTER)

        self.add_picture_fit(s1, rm["uno"], 8.05, 0.65, 4.88, 6.10, frame=False)
        self.add_notes(
            s1,
            "SPEAKERS: BOTH (Omer opens, Saif previews the journey).\n"
            "Omer: Assalam-o-Alaikum Sir/Ma'am and everyone! Point at the UNO Draw 25 meme: 'Raise your hand if you've ever met an unpainted speed-breaker in Lahore at 50 km/h!'\n"
            "Saif: Today we'll walk through what we built, why our v1 model failed honestly at 3.33%, how we caught 56% data leakage, compared 6 modern detectors on Kaggle T4 GPU, and ran it at 6.3 FPS on a normal laptop CPU.",
        )

        # ==================================================================
        # SLIDE 2: THE PROBLEM & 4 TARGET CLASSES (OMER) — Real Is This a Pigeon?
        # ==================================================================
        s2 = self.new_content_slide(
            "1. Why Our Suspensions Need AI (Problem & 4 Target Classes)",
            "Foreign road datasets (Japan/Norway) vs. South Asian reality + deterministic severity rule",
            "OMER",
            "SPEAKER: OMER (2024-DS-51).\n"
            "Explain WHY foreign models (RDD2022) fail on South Asian roads, introduce our 4 target classes, and explain the deterministic severe_pothole geometric rule.\n"
            "Point at the classic 'Is This a Pigeon?' meme: 'In v1, our model literally boxed pine trees and motorbike mirrors thinking they were potholes — we'll show you why on the next slide!'",
        )
        # Left: 4 Target classes + deterministic rule
        self.add_rect(s2, 0.45, 1.32, 7.25, 3.60, self.t["card_bg"], self.t["card_border"], rounded=True)
        self.add_text(s2, 0.65, 1.42, 6.85, 0.34, "Why Existing Models Fail & What We Detect", size=15, bold=True, color=self.t["primary"])
        self.add_bullets(
            s2, 0.65, 1.80, 6.85, 3.05,
            [
                ("Domain Gap:", "RDD2022 trains on Japan/Czechia/Norway highways — clean paint, smooth asphalt, zero rickshaws or monsoon craters."),
                ("Class 0 — pothole:", "Standard localized road depression below severe threshold (med area 2.1%)."),
                ("Class 1 — severe_pothole:", "Deep/wide crater promoted deterministically via geometric rule (med area 9.7%)."),
                ("Class 2 — speed_breaker:", "Marked OR unmarked transverse speed bumps (med area 7.6%)."),
                ("Class 3 — unpaved_road:", "Broken, eroded, or gravel road surfaces (med area 20.8%)."),
            ],
            size=12.2, space_after=6,
        )
        self.add_callout(
            s2, 0.45, 5.05, 7.25, 0.96,
            "Deterministic severe_pothole Rule (No Guesswork!):",
            "Promoted iff  A = w×h ≥ 0.035 (≥3.5% frame),  OR  w ≥ 0.25 (≥25% width),  OR  (yc ≥ 0.55 AND A ≥ 0.025 foreground hazard).",
            accent=self.t["danger"],
        )
        self.add_callout(
            s2, 0.45, 6.12, 7.25, 0.82,
            "LIVE CLASS POLL:",
            "Who here has accidentally tested their bike's suspension on an invisible speed-breaker this week? That's why Class 2 hit 96.5% AP!",
            accent=self.t["accent"],
        )
        self.add_picture_fit(s2, rm["pigeon"], 7.92, 1.32, 4.95, 5.62, frame=True, caption="Actual Step 1 visual audit finding from our v1 prototype!")

        # ==================================================================
        # SLIDE 3: V1 CONFESSION & DIAGNOSIS (SAIF) — Real This Is Fine Dog
        # ==================================================================
        s3 = self.new_content_slide(
            "2. Version 1 Confession: Why Our First Model Scored 3.33%",
            "Building a privacy-safe Pakistani KartaView baseline (1,780 imgs) and diagnosing every root cause",
            "SAIF",
            "SPEAKER: SAIF (2024-DS-21).\n"
            "Walk honestly through v1: 1,850 KartaView Pakistani images -> 1,780 usable across 26 cities, YuNet blurred 204 faces & 620 plates, zero sequence leakage — yet test mAP was only 3.33%!\n"
            "Instead of guessing, we ran a formal 200-image audit and proved metric parity (custom 19.5% vs Ultralytics 20.5%). The problem was 100% data + CPU limits!",
        )
        self.add_rect(s3, 0.45, 1.32, 6.90, 5.62, self.t["card_bg"], self.t["card_border"], rounded=True)
        self.add_text(s3, 0.65, 1.44, 6.50, 0.36, "v1 Pipeline & 200-Image Diagnosis (Archived Untouched)", size=15, bold=True, color=self.t["primary"])
        self.add_bullets(
            s3, 0.65, 1.86, 6.50, 4.95,
            [
                ("v1 Data Collected:", "1,850 Pakistani KartaView images (CC-BY-SA-4.0, 26 cities) -> 1,780 clean (164 sequences), 0 sequence leakage."),
                ("Privacy First:", "OpenCV YuNet blurred 204 faces + 620 vehicle license plates before dataset storage."),
                ("v1 Result (Honest Fail):", "Zero-shot RDD2022 = 3.88% test mAP50; fine-tuned 3-seed YOLOv12s = 3.33% ± 1.75%."),
                ("Cause #1 — Silver Label Noise (~56% FP):", "9/16 sampled silver test potholes were motorbike mirrors, dashboards, wipers, or dirt shoulders."),
                ("Cause #2 — Starved Train Set:", "Only 59 positive train frames (18 pothole, 4 severe, 39 crack) with ~25–30% RDD2022 FPs."),
                ("Cause #3 — Cabin Frames & CPU Bottleneck:", "141 van-cabin frames (0.00% AP) + i7 CPU forced 416px, freeze=10, and 12 epochs."),
            ],
            size=12.0, space_after=6,
        )
        self.add_picture_fit(s3, rm["fine"], 7.58, 1.32, 5.30, 3.85, frame=True, caption="Our i7-1355U laptop fan trying to train YOLO at 3 AM")
        self.add_callout(
            s3, 7.58, 5.32, 5.30, 1.62,
            "Engineering Lesson #1:",
            "Never tune hyperparameters on noisy labels! Custom eval_metrics_lib.py matched Ultralytics model.val() (19.5% vs 20.5%) — proving the failure was 100% DATA + COMPUTE, not code.",
            accent=self.t["danger"],
        )

        # ==================================================================
        # SLIDE 4: V2 PIVOT & DATASET AUDIT (OMER) — Clean Visual Audit Slide
        # ==================================================================
        s4 = self.new_content_slide(
            "3. Version 2 Pivot: South Asian Dataset Audit & GPU Scaling",
            "Same asphalt, same monsoon, same unmarked speed-breakers — 66× more human-labeled boxes!",
            "OMER",
            "SPEAKER: OMER (2024-DS-51).\n"
            "Explain WHY we switched v2 to mitangshu11/indian-roads-dataset (4,462 raw -> 3,935 clean images, 5,012 boxes) on free Kaggle Tesla T4 GPU (~50x faster than CPU!).\n"
            "Highlight raw class verification (top right) and box area distribution (bottom right), plus our transparent disclosure that Kaggle lists license as Unknown (academic use only).",
        )
        self.add_rect(s4, 0.45, 1.32, 5.35, 4.35, self.t["card_bg"], self.t["card_border"], rounded=True)
        self.add_text(s4, 0.65, 1.44, 4.95, 0.36, "How We Fixed Data & Compute in v2", size=15, bold=True, color=self.t["primary"])
        self.add_bullets(
            s4, 0.65, 1.86, 4.95, 3.70,
            [
                ("South Asian Domain Fit:", "Pakistani & Indian roads share asphalt degradation, monsoon craters, unmarked speed-breakers, dust, and mixed traffic."),
                ("66× More Positive Data:", "Jumped from 59 noisy v1 frames to 3,935 deduplicated human-annotated images (5,012 boxes)."),
                ("Visual Class Check:", "Auto-cropped raw classes 0/1/2 verified exact order: 0=speed_breaker, 1=pothole, 2=unpaved_road."),
                ("Kaggle Tesla T4 GPU:", "Cut 640px training from ~18–22 hrs/run on CPU down to ~25 min/run (~50× speedup!)."),
                ("Honest License Note:", "Kaggle lists 'Unknown' license — transparently disclosed & restricted strictly to UET academic research."),
            ],
            size=12.0, space_after=6,
        )
        self.add_callout(
            s4, 0.45, 5.82, 5.35, 1.12,
            "Did We Delete v1?",
            "Nope! All 2,780 Pakistani KartaView images (+1,000 collected in Step 2) and 400 CC-BY-4.0 rdd_India frames stay archived untouched.",
            accent=self.t["accent2"],
        )
        self.add_picture_fit(s4, FIGS["raw_verify"], 6.02, 1.32, 6.85, 2.72, frame=True, caption="Step 1 Audit: Visual confirmation of raw class IDs 0, 1, 2")
        self.add_picture_fit(s4, FIGS["dist"], 6.02, 4.18, 6.85, 2.76, frame=True, caption="Clean split box balance (5,012 boxes) & normalized box-area distribution")

        # ==================================================================
        # SLIDE 5: ANTI-LEAKAGE ENGINEERING (SAIF) — Real Drake Meme
        # ==================================================================
        s5 = self.new_content_slide(
            "4. Catching 527 Clones Before They Ruin Our Science",
            "64-bit pHash deduplication, Union-Find scene clustering, and SHA-256 test_lock.json",
            "SAIF",
            "SPEAKER: SAIF (2024-DS-21).\n"
            "Explain HOW we prevented frame leakage: computed 64-bit pHash across all 4,462 images, deleted 527 exact duplicates (Hamming <= 2), grouped 466 multi-frame video clips (Hamming <= 8) into 2,017 unique scene clusters, split strictly by cluster (min cross-split Hamming = 10), and SHA-256 locked all 1,182 test files!\n"
            "Gesture to real Drake: 'Reject fake 71% random splits — approve honest pHash clustering + SHA-256 locks!'",
        )
        self.add_picture_fit(s5, FIGS["phash"], 0.45, 1.32, 6.45, 3.45, frame=True, caption="pHash nearest-neighbor spike at 0–8: 527 exact clones & 466 video clusters!")
        self.add_table(
            s5, 0.45, 4.92, 6.45, 1.98,
            ["Split", "Images", "Clusters", "Boxes", "Integrity Check"],
            [
                ["Train (70%)", "2,753", "1,407", "3,492", "0 clusters shared"],
                ["Val (15%)", "591", "304", "754", "Min Hamming = 10"],
                ["Frozen Test (15%)", "591", "306", "766", "SHA-256 Locked!"],
            ],
            col_widths=[1.45, 0.88, 0.92, 0.85, 2.35], font_size=10.2, highlight_rows={2},
        )
        self.add_picture_fit(s5, rm["drake"], 7.12, 1.32, 5.75, 4.45, frame=True, caption="Our Data-Splitting Standards vs. Typical Kaggle Notebooks")
        self.add_callout(s5, 7.12, 5.90, 5.75, 1.00, "Cryptographic Lock:", "1,182 test file SHA-256 hashes verified before final evaluation — zero test peeking!", accent=self.t["accent2"])

        # ==================================================================
        # SLIDE 6: GAP 1 LEAKAGE INFLATION (OMER) — Real Spider-Man Pointing
        # ==================================================================
        s6 = self.new_content_slide(
            "5. Caught Red-Handed: The +9.73% Fake Accuracy Trap!",
            "Same dataset, same YOLOv12s, same seed — ONLY changing train_test_split()!",
            "OMER",
            "SPEAKER: OMER (2024-DS-51).\n"
            "Interactive Pop Quiz! Ask the class: 'If you blindly run train_test_split() on road clips and 56% of test images share scenes with train, how much fake mAP boost do you get?'\n"
            "Reveal the proof: +9.73% fake mAP@0.50 (61.33% -> 71.06%) and +9.73% (+33.2% relative!) fake mAP@0.50:0.95 (29.34% -> 39.07%)! Point at Spider-Man pointing at Spider-Man!",
        )
        self.add_picture_fit(s6, FIGS["leak"], 0.45, 1.32, 6.40, 4.15, frame=True, caption="Gap 1 Controlled Experiment (YOLOv12s, Seed 42, 25 epochs, identical 3,935 images)")
        self.add_table(
            s6, 0.45, 5.60, 6.40, 1.35,
            ["Split Protocol", "Leaked Test", "mAP@0.50", "mAP@0.50:95", "F1"],
            [
                ["Cluster-Grouped (Leak-Free)", "0.00%", "61.33%", "29.34%", "67.18%"],
                ["Naive Random Split (Leaked)", "56.18%", "71.06%", "39.07%", "73.78%"],
                ["Artificial Inflation (Delta)", "+56.18%", "+9.73%", "+9.73% (+33%)", "+6.60%"],
            ],
            col_widths=[2.30, 1.00, 1.00, 1.25, 0.85], font_size=10.0, highlight_rows={2},
        )
        self.add_picture_fit(s6, rm["spidey"], 7.08, 1.32, 5.80, 4.25, frame=True, caption="What actually happens inside a naive random road-dataset split")
        self.add_callout(
            s6, 7.08, 5.70, 5.80, 1.24,
            "LIVE CLASS QUIZ:",
            "Why did mAP@0.50:0.95 jump by +33% relative? Because the model memorized exact pixel coordinates of the SAME pothole seen 0.5 seconds earlier!",
            accent=self.t["danger"],
        )

        # ==================================================================
        # SLIDE 7: CONTROLLED ABLATIONS & POST-PROC (SAIF) — Harold + Pikachu!
        # ==================================================================
        s7 = self.new_content_slide(
            "6. One Change at a Time (Plus Two Real ML Bloopers!)",
            "Controlled val-only ablations (A0–A4), the .resolve() symlink bug, and why SAHI 2×2 flopped",
            "SAIF",
            "SPEAKER: SAIF (2024-DS-21).\n"
            "Walk through what worked on val: A4_class_balance (+1.29% mAP50, +3.63% on rare pothole!) and A2_adamw_coslr (72.73% F1), plus optimal NMS conf=0.25/iou=0.50 (73.46% F1) and TTA (+0.59% mAP50-95).\n"
            "Then share our two hilarious real engineering lessons with Hide the Pain Harold (ONE Path.resolve() line dereferenced symlinks back to raw 3-class labels, dropping A4 to 11.8% until we fixed it with os.path.abspath()!) and Surprised Pikachu (SAHI 2x2 sliced huge unpaved roads in half -> recall crashed to 28.3%!).",
        )
        self.add_table(
            s7, 0.45, 1.32, 6.25, 2.55,
            ["Ablation (VAL)", "Min", "mAP50", "mAP50-95", "Pothole AP"],
            [
                ["A0_baseline_640", "27.1", "67.43%", "37.76%", "42.13%"],
                ["A1_imgsz_800", "53.4", "66.29% (-1.1%)", "37.40%", "42.09%"],
                ["A2_adamw_coslr", "26.8", "67.91% (+0.5%)", "38.05%", "41.68%"],
                ["A3_road_aug", "27.0", "66.53% (-0.9%)", "34.12%", "43.54%"],
                ["A4_class_balance", "38.4", "68.72% (+1.3%)", "38.12%", "45.76% (+3.6%)"],
            ],
            col_widths=[1.75, 0.65, 1.45, 1.05, 1.35], font_size=9.5, highlight_rows={2, 4},
        )
        self.add_table(
            s7, 0.45, 4.00, 6.25, 1.85,
            ["Post-Proc (VAL)", "conf / iou", "mAP50", "mAP50-95", "VAL F1"],
            [
                ["Optimal VAL NMS", "0.25 / 0.50", "68.25%", "37.54%", "73.46%"],
                ["TTA (augment=True)", "0.25 / 0.50", "68.54%", "38.13%", "72.52%"],
                ["SAHI 2×2 Tiles", "0.25 / 0.50", "54.17%", "24.54%", "40.57%"],
            ],
            col_widths=[1.85, 1.15, 1.05, 1.15, 1.05], font_size=9.8, highlight_rows={0, 1},
        )
        self.add_callout(
            s7, 0.45, 5.98, 6.25, 0.96,
            "Why We Log Failures Honestly:",
            "Catching the .resolve() symlink bug turned A4 from 11.8% -> 68.7% (#1 ablation!), and SAHI proved tiling hurts large road hazards.",
            accent=self.t["accent2"],
        )
        # Right: Two real niche memes side by side!
        self.add_picture_fit(s7, rm["harold"], 6.92, 1.32, 2.90, 5.62, frame=True, caption="Fixed with os.path.abspath()!")
        self.add_picture_fit(s7, rm["pikachu"], 9.98, 1.32, 2.90, 5.62, frame=True, caption="SAHI sliced unpaved roads in half!")

        # ==================================================================
        # SLIDE 8: 6-ARCHITECTURE BATTLE ROYALE (OMER) — Real Distracted Boyfriend
        # ==================================================================
        s8 = self.new_content_slide(
            "7. Battle Royale: 5 YOLOs vs. 1 Heavy Transformer!",
            "Six detectors under identical splits, 640px, seed=42, and 25 epochs (newer/bigger ≠ always better!)",
            "OMER",
            "SPEAKER: OMER (2024-DS-51).\n"
            "Walk through the 6-architecture fair comparison on val: YOLOv8s won the Pareto frontier (70.19% VAL mAP50, 73.01% F1, 36.3 FPS), compact YOLOv12n (5.3 MB) beat both 12s & 12m (which overfit!), and RT-DETR-l took 121 min/seed and hit Kaggle's 12-hour limit!\n"
            "Point at Distracted Boyfriend: 'Our ML pipeline looking right past 121-min RT-DETR-l straight at 36-FPS YOLOv8s!'",
        )
        self.add_picture_fit(s8, FIGS["pareto"], 0.45, 1.32, 6.10, 3.45, frame=True, caption="Validation Accuracy vs. GPU Throughput Pareto Frontier")
        self.add_table(
            s8, 0.45, 4.90, 6.10, 2.04,
            ["Model", "Size", "FPS", "VAL mAP50", "VAL F1", "Verdict"],
            [
                ["YOLOv8s", "21.5 MB", "36.3", "70.19%", "73.01%", "CHAMPION"],
                ["YOLOv12n", "5.3 MB", "32.1", "67.78%", "70.05%", "Edge Beast"],
                ["YOLOv11s", "18.3 MB", "40.6", "68.22%", "71.72%", "Fastest"],
                ["RT-DETR-l", "63.2 MB", "12.8", "68.98%", "54.08%", "12-hr Timeout"],
                ["YOLOv12m", "38.9 MB", "28.5", "61.85%", "66.76%", "Overfit"],
            ],
            col_widths=[1.10, 0.88, 0.65, 1.02, 0.90, 1.55], font_size=9.5, highlight_rows={0, 1},
        )
        self.add_picture_fit(s8, rm["distracted"], 6.78, 1.32, 6.10, 4.40, frame=True, caption="Actual Part 1 -> Part 2 architecture decision on Kaggle T4")
        self.add_callout(s8, 6.78, 5.86, 6.10, 1.08, "Zero Wasted Compute:", "Part 2 mounted all 10 Part 1 checkpoints directly (0 hrs retrained!) and finished 3-seed YOLOv8s in ~75 min total!", accent=self.t["accent2"])

        # ==================================================================
        # SLIDE 9: FROZEN TEST RESULTS (SAIF) — Real Buff Doge vs Cheems
        # ==================================================================
        s9 = self.new_content_slide(
            "8. The Moment of Truth: Frozen Test Set Glow-Up!",
            "SHA-256 test_lock.json verified 100% — frozen 591-image test split touched ONCE",
            "SAIF",
            "SPEAKER: SAIF (2024-DS-21).\n"
            "Deliver the headline frozen test numbers: 3-seed YOLOv8s achieved 66.25% ± 1.12% mAP@0.50 (1,000-bootstrap 95% CI [63.67%, 72.39%]), beating 3-seed RT-DETR-l (61.07%) by +5.18% at 2.8x speed! And val-gated 3-seed WBF ensemble jumped to 69.83% mAP@0.50 & 72.87% F1!\n"
            "Point at Buff Doge vs Cheems: 'v1 crying over shadows & motorbike mirrors at 3.33% vs v2 flexing 69.83% WBF!'",
        )
        self.add_picture_fit(s9, rm["doge"], 0.45, 1.32, 6.00, 4.45, frame=True, caption="Before & After: 20× accuracy improvement from v1 to v2")
        self.add_callout(
            s9, 0.45, 5.90, 6.00, 1.02,
            "1,000-Bootstrap 95% CI (Fixed Seed 42):",
            "mAP@0.50 [63.67%, 72.39%]  |  mAP@0.50:0.95 [32.39%, 37.89%]  |  F1 [69.07%, 75.46%].",
            accent=self.t["accent2"],
        )
        self.add_picture_fit(s9, FIGS["pr"], 6.68, 1.32, 6.20, 3.15, frame=True, caption="Per-Class Precision-Recall Curves on Frozen Test (YOLOv8s, Seed 42)")
        self.add_table(
            s9, 6.68, 4.60, 6.20, 2.32,
            ["Frozen Test Model", "mAP@0.50", "mAP50-95", "F1", "FPS"],
            [
                ["v1 Old Baseline", "3.33% ± 1.75%", "1.65%", "4.47%", "—"],
                ["YOLOv12n (5.3 MB)", "63.09%", "32.05%", "69.52%", "32.1"],
                ["RT-DETR-l (3-Seed)", "61.07% ± 2.25%", "31.90%", "65.92%", "12.8"],
                ["FINAL YOLOv8s (3-Seed)", "66.25% ± 1.12%", "33.51%", "70.87%", "36.3"],
                ["FINAL 3-Seed WBF", "69.83% (+3.6%)", "36.47%", "72.87%", "12.1"],
            ],
            col_widths=[2.10, 1.50, 0.95, 0.90, 0.75], font_size=9.4, highlight_rows={3, 4},
        )

        # ==================================================================
        # SLIDE 10: PER-CLASS & 3-LEVEL SEVERITY (OMER)
        # ==================================================================
        s10 = self.new_content_slide(
            "9. Class Report Card: Speed-Breakers Can't Hide (96.5%!)",
            "Per-class 3-seed frozen test metrics, confusion matrix & 3-level severity (Gap 4)",
            "OMER",
            "SPEAKER: OMER (2024-DS-51).\n"
            "Ask the audience to guess which class scored 96.5% AP (97.2% WBF!) vs which class was hardest (33.3% small pothole). Explain why clearly using the confusion matrix (15% of small potholes predicted as severe_pothole) and the 3-level severity matrix (268 severe vs 65 moderate vs 3 mild boxes).",
        )
        self.add_table(
            s10, 0.45, 1.32, 7.25, 2.25,
            ["Class (Frozen Test)", "GT", "3-Seed AP@0.50", "WBF AP@0.50", "3-Seed P / R", "3-Seed F1"],
            [
                ["pothole (small/mod)", "68", "33.27% ± 1.53%", "37.89%", "48.1% / 31.4%", "37.97%"],
                ["severe_pothole", "268", "63.68% ± 0.26%", "67.40%", "60.2% / 63.8%", "61.93%"],
                ["speed_breaker", "202", "96.54% ± 0.50%", "97.17%", "92.3% / 96.0%", "94.10%"],
                ["unpaved_road", "228", "71.50% ± 3.83%", "76.86%", "72.4% / 65.4%", "68.68%"],
            ],
            col_widths=[1.65, 0.55, 1.55, 1.15, 1.35, 1.00], font_size=9.8, highlight_rows={2},
        )
        self.add_picture_fit(s10, FIGS["cm"], 0.45, 3.72, 7.25, 3.22, frame=True, caption="Frozen Test Confusion Matrix: 15% of potholes -> severe_pothole; 6% unpaved -> severe_pothole")
        self.add_picture_fit(s10, FIGS["sev3"], 7.92, 1.32, 4.95, 3.70, frame=True, caption="Gap 4: 3-Level Pothole Severity Matrix (severe 63.1%, moderate 33.6%, mild 33.7%)")
        self.add_callout(
            s10, 7.92, 5.18, 4.95, 1.76,
            "INTERACTIVE QUESTION:",
            "Why did speed_breaker hit 96.5% while small pothole got 33.3%? Speed-breakers span the full road width; small potholes only have 261 train boxes and mimic dark shadows!",
            accent=self.t["accent"],
        )

        # ==================================================================
        # SLIDE 11: GAP 3 DATA-EFFICIENCY CURVE (SAIF) — Real Stonks Meme!
        # ==================================================================
        s11 = self.new_content_slide(
            "10. Does More Data Actually Help? (10% → 100% Stonks!)",
            "Nested cluster-grouped training subsets evaluated on frozen test (YOLOv12s, Seed 42)",
            "SAIF",
            "SPEAKER: SAIF (2024-DS-21).\n"
            "Show the smooth, non-saturating data-efficiency curve: 10% (208 imgs) = 34.18% -> 25% (503) = 45.31% -> 50% (1,226) = 53.32% -> 100% (2,753) = 61.33%!\n"
            "Point at Meme Man STONKS: 'Doubling clean data from 50% to 100% gave +8.01% mAP without touching a single hyperparameter!'",
        )
        self.add_picture_fit(s11, FIGS["de"], 0.45, 1.32, 6.65, 4.20, frame=True, caption="Gap 3: Non-saturating log-linear scaling from 208 to 2,753 leak-free train images")
        self.add_table(
            s11, 0.45, 5.65, 6.65, 1.28,
            ["Train %", "Train Imgs", "Test mAP@0.50", "Test mAP@0.50:95", "Test F1"],
            [
                ["10% / 25%", "208 / 503", "34.18% / 45.31%", "11.87% / 18.14%", "40.7% / 55.6%"],
                ["50% / 100%", "1,226 / 2,753", "53.32% / 61.33%", "23.63% / 29.34%", "60.7% / 67.2%"],
            ],
            col_widths=[1.15, 1.35, 1.45, 1.45, 1.25], font_size=10.0, highlight_rows={1},
        )
        self.add_picture_fit(s11, rm["stonks"], 7.32, 1.32, 5.55, 4.30, frame=True, caption="Golden Rule of Applied ML: Clean Data > Fancy Tuning")
        self.add_callout(
            s11, 7.32, 5.76, 5.55, 1.18,
            "Explains v1 Too:",
            "v1 only had 59 noisy positives — below even our 10% (208 clean images) point! Still climbing steeply at 100%.",
            accent=self.t["accent2"],
        )

        # ==================================================================
        # SLIDE 12: GRAD-CAM & PER-CONDITION ROBUSTNESS (OMER)
        # ==================================================================
        s12 = self.new_content_slide(
            "11. Inside the AI's Brain: Grad-CAM & Tough Weather Test",
            "Multi-scale P3/P4/P5 Grad-CAM proof + stress-testing shadows, low light & crowded frames",
            "OMER",
            "SPEAKER: OMER (2024-DS-51).\n"
            "Show the multi-scale P3/P4/P5 Grad-CAM overlays on the left — proving YOLOv8s genuinely locks onto crater rims, painted speed-breakers, and broken gravel (NOT sky or cars!).\n"
            "Then walk through our honest condition stress test: dense_multi_damage drops to 40.99% (45.3% recall due to crowded NMS), high_shadow to 52.47%, and low_light to 57.01%.",
        )
        self.add_picture_fit(s12, FIGS["gradcam"], 0.45, 1.32, 6.75, 4.45, frame=True, caption="Multi-Scale FPN (P3/P4/P5) Grad-CAM on Frozen Test Detections (YOLOv8s Seed 42)")
        self.add_picture_fit(s12, FIGS["cond"], 7.42, 1.32, 5.45, 3.25, frame=True, caption="Performance across 7 lighting & scene conditions")
        self.add_table(
            s12, 7.42, 4.68, 5.45, 2.24,
            ["Box Size Bucket", "GT", "mAP50", "mAP50-95", "F1"],
            [
                ["small (< 0.01)", "9", "17.30%", "1.86%", "13.33%"],
                ["medium (0.01–0.05)", "191", "42.83%", "17.41%", "51.67%"],
                ["large (>= 0.05)", "566", "77.45%", "44.19%", "74.65%"],
            ],
            col_widths=[1.85, 0.65, 1.00, 1.05, 0.90], font_size=10.0, highlight_rows={0, 2},
        )
        self.add_callout(
            s12, 0.45, 5.90, 6.75, 1.02,
            "Brain Scan Verdict:",
            "Zero sky/car shortcuts! Hardest slices: dense_multi_damage (40.99% mAP, crowded NMS), high_shadow (52.47%), and low_light (57.01%).",
            accent=self.t["accent2"],
        )

        # ==================================================================
        # SLIDE 13: FP/FN GALLERIES (SAIF) — Real Woman Yelling at Cat!
        # ==================================================================
        s13 = self.new_content_slide(
            "12. AI vs. Human Annotator: When Both Have a Point!",
            "Inspecting our top False Positives & missed False Negatives reveals real label-boundary debates",
            "SAIF",
            "SPEAKER: SAIF (2024-DS-21).\n"
            "Point directly to the Woman Yelling at Cat meme (Smudge the Cat!) and then point to ind_01148 & ind_00329 in our actual FP/FN galleries:\n"
            "'Look! The red predicted box and green GT box overlap by >90%! The model literally found the exact broken road — it just called it severe_pothole while the human labeled it unpaved_road!'\n"
            "Also note merged double speed-breakers (ind_01157) and tight inner-crater vs wide-perimeter boxes (ind_00505).",
        )
        self.add_picture_fit(s13, FIGS["fp"], 0.45, 1.32, 6.95, 2.75, frame=True, caption="Top FPs (Green=GT, Red=Pred) — >90% box overlap on ind_01148 & ind_00952!")
        self.add_picture_fit(s13, FIGS["fn"], 0.45, 4.18, 6.95, 2.76, frame=True, caption="Top Missed FNs (Green=GT, Red=Pred) — same severe_pothole ↔ unpaved_road debate!")
        self.add_picture_fit(s13, rm["cat"], 7.62, 1.32, 5.25, 3.60, frame=True, caption="Literally ind_01148 & ind_00329 in one picture")
        self.add_rect(s13, 7.62, 5.05, 5.25, 1.88, self.t["card_bg"], self.t["card_border"], rounded=True)
        self.add_bullets(
            s13, 7.76, 5.14, 4.98, 1.72,
            [
                ("Boundary Overlap:", ">90% IoU detections swapping severe_pothole ↔ unpaved_road."),
                ("Merged Humps:", "Double speed-breakers boxed together (ind_01157)."),
                ("Box Extent:", "Tight inner crater vs wider cracked perimeter (IoU ~0.40)."),
            ],
            size=11.0, space_after=4,
        )

        # ==================================================================
        # SLIDE 14: EDGE DEPLOYMENT BENCHMARKS (OMER) — Real Roll Safe Meme!
        # ==================================================================
        s14 = self.new_content_slide(
            "13. Can It Run Without Melting Your Laptop? (GPU vs. CPU!)",
            "Batch-1 latency, FPS, disk size & RAM across Kaggle T4 GPU and local Intel i7-1355U CPU",
            "OMER",
            "SPEAKER: OMER (2024-DS-51).\n"
            "Present our multi-platform benchmarks: Both models exceed 31 FPS on T4 GPU. On our actual Windows Intel i7-1355U laptop CPU, ultra-light YOLOv12n (5.3 MB) runs at 6.32 FPS PyTorch and 4.79 FPS ONNX using only 143.8 MB RAM!\n"
            "Point at Roll Safe tapping his temple: 'Your laptop fan can't take off if YOLOv12n ONNX only uses 143.8 MB RAM!'",
        )
        self.add_picture_fit(s14, FIGS["deploy"], 0.45, 1.32, 6.35, 3.30, frame=True, caption="Throughput (FPS, batch=1): Kaggle T4 GPU vs. Local Intel i7-1355U CPU")
        self.add_table(
            s14, 0.45, 4.76, 6.35, 2.18,
            ["Model", "Runtime / Host", "Size", "ms", "FPS", "RAM"],
            [
                ["YOLOv8s", "PyTorch (T4 GPU)", "21.5 MB", "32.0", "31.3", "4.5 GB"],
                ["YOLOv12n", "PyTorch (T4 GPU)", "5.3 MB", "30.5", "32.8", "4.8 GB"],
                ["YOLOv8s", "PyTorch / ONNX (i7)", "21 / 43M", "264 / 311", "3.8 / 3.2", "329 MB"],
                ["YOLOv12n", "PyTorch (i7 CPU)", "5.3 MB", "158.3", "6.3", "375 MB"],
                ["YOLOv12n", "ONNX (i7 CPU)", "10.1 MB", "208.6", "4.8", "143.8 MB"],
            ],
            col_widths=[1.00, 1.75, 0.92, 0.92, 0.86, 0.90], font_size=9.2, highlight_rows={0, 3, 4},
        )
        self.add_picture_fit(s14, rm["rollsafe"], 7.02, 1.32, 5.85, 3.70, frame=True, caption="Edge deployment without needing a fire extinguisher")
        self.add_callout(
            s14, 7.02, 5.18, 5.85, 1.76,
            "Real-World Dashcam Speed Check:",
            "At 4.8–6.3 FPS on a normal CPU laptop (plus NCNN ARM mobile exports ready at 9.95 MB!), the system scans the road every ~0.18 seconds (~3 meters at 60 km/h) while keeping 63.09% mAP@0.50!",
            accent=self.t["accent2"],
        )

        # ==================================================================
        # SLIDE 15: LIMITATIONS, FUTURE WORK & Q&A (BOTH)
        # ==================================================================
        s15 = self.new_content_slide(
            "14. Honest Limitations, What's Next & Live Q&A!",
            "Ask us anything — except why v1 thought a Lahore pine tree was a pothole!",
            "BOTH",
            "SPEAKERS: BOTH (Saif covers Honest Limitations, Omer covers Failure-Backed Future Work & closes for Q&A).\n"
            "Be proud of our honesty: transparent Kaggle Unknown license, dropped crack class trade-off, need for human-verified Pakistani zero-shot test, and clear next steps (A4+YOLOv8s+ByteTrack, unified 5-class detector using our downloaded CC-BY-4.0 rdd_India cracks, night clips, Android INT8 NCNN).",
        )
        self.add_rect(s15, 0.45, 1.32, 6.05, 4.10, self.t["card_bg"], self.t["card_border"], rounded=True)
        self.add_rect(s15, 0.45, 1.32, 6.05, 0.09, self.t["danger"], None, rounded=False)
        self.add_text(s15, 0.65, 1.50, 5.65, 0.36, "Honest Limitations & Threats to Validity (Saif)", size=15, bold=True, color=self.t["danger"])
        self.add_bullets(
            s15, 0.65, 1.94, 5.65, 3.35,
            [
                ("License Transparency:", "mitangshu11/indian-roads-dataset lists 'Unknown' license on Kaggle -> restricted strictly to non-commercial UET academic research."),
                ("Dropped crack Class:", "Switching to mitangshu11 jumped accuracy 20× and added speed-breakers, but omitted D00/D10/D20 asphalt cracks."),
                ("Cross-Border Field Check:", "Zero-shot evaluation on a human-verified Pakistani dashcam test set is still needed before local deployment."),
                ("Hard-Scene Bottlenecks:", "Crowded scenes (41.0%), heavy shadows (52.5%), low light (57.0%), and upstream privacy blurring."),
            ],
            size=12.0, space_after=7,
        )
        self.add_rect(s15, 6.82, 1.32, 6.05, 4.10, self.t["card_bg"], self.t["card_border"], rounded=True)
        self.add_rect(s15, 6.82, 1.32, 6.05, 0.09, self.t["accent2"], None, rounded=False)
        self.add_text(s15, 7.02, 1.50, 5.65, 0.36, "Failure-Backed Future Roadmap (Omer)", size=15, bold=True, color=self.t["accent2"])
        self.add_bullets(
            s15, 7.02, 1.94, 5.65, 3.35,
            [
                ("Fix Crowded Recall (45.3%):", "Combine A4 class-balanced YOLOv8s with Soft-NMS/DIoU-NMS and ByteTrack temporal multi-frame tracking."),
                ("Unified 5-Class Detector:", "Merge our downloaded CC-BY-4.0 rdd_India cracks + hazard labels using class-masked loss -> all 5 classes in 1 model!"),
                ("Night & Glare Robustness:", "Collect nighttime South Asian dashcam clips + physics-based shadow/glare augmentation."),
                ("Smartphone & GPS Mapping:", "Benchmark INT8 NCNN/TFLite on Android Snapdragon + plot live Lahore/Pakistan GPS hazard heatmaps."),
            ],
            size=12.0, space_after=7,
        )
        self.add_rect(s15, 0.45, 5.62, 12.42, 1.32, self.t["cover_bg"], self.t["accent"], border_pt=1.5, rounded=True)
        self.add_text(s15, 0.65, 5.74, 12.02, 0.42, "Thank You!  Questions, Roasts & Feedback Welcome!", size=20, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF), align=PP_ALIGN.CENTER)
        self.add_text(s15, 0.65, 6.20, 12.02, 0.30, "Muhammad Omer Ansar (2024-DS-51)  •  Saif ur Rehman (2024-DS-21)  •  BS Data Science, UET Lahore", size=11.5, bold=True, color=RGBColor(0xFE, 0xD7, 0xAA), align=PP_ALIGN.CENTER)
        self.add_text(s15, 0.65, 6.50, 12.02, 0.30, "Key Results: 66.25% ± 1.12% (3-Seed YOLOv8s)  |  69.83% (WBF)  |  +9.73% Leakage Proof  |  6.3 FPS Laptop CPU", size=11.0, color=RGBColor(0xCB, 0xD5, 0xE1), align=PP_ALIGN.CENTER)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(out_path))
        print(f"[OK] Saved {out_path} ({out_path.stat().st_size / (1024**2):.2f} MB, {self.slide_num} slides)")


def main() -> None:
    RealMemeDeckBuilder().build_real_memes(OUT_PPTX)


if __name__ == "__main__":
    main()
