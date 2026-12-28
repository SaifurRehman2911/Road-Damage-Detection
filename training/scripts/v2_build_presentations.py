"""
v2_build_presentations.py
Generates TWO complete, 15-slide, 16:9 widescreen PowerPoint presentations (.pptx)
with identical technical depth, 100% real measured metrics, real project charts,
and full alternating speaker notes for:
  - Muhammad Omer Ansar (2024-DS-51)
  - Saif ur Rehman (2024-DS-21)
  BS Data Science, UET Lahore

Outputs:
  1) presentations/South_Asian_Road_Hazard_Detection_Professional.pptx
     (Serious, publication-grade university defense deck)
  2) presentations/South_Asian_Road_Hazard_Detection_Funny_Interactive.pptx
     (Meme-filled, witty, interactive classroom deck with 6 custom Road/ML memes
      + live audience/teacher prompts + identical technical rigor)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent.parent
V2_DIR = ROOT / "results" / "v2_kaggle"
PRES_DIR = ROOT / "presentations"
MEME_DIR = PRES_DIR / "memes"

# Exact chart paths (verified on disk)
FIGS = {
    "raw_verify": V2_DIR / "step1_audit" / "raw_class_id_verification.png",
    "phash": V2_DIR / "step1_audit" / "phash_cluster_analysis.png",
    "dist": V2_DIR / "step1_audit" / "class_and_box_size_distribution.png",
    "abl": V2_DIR / "step3_ablations" / "ablation_bar_chart.png",
    "pareto": V2_DIR / "step3_models" / "pareto_accuracy_vs_fps.png",
    "pr": V2_DIR / "step4_gaps" / "pr_curves_test.png",
    "cm": V2_DIR / "step4_gaps" / "confusion_matrix_test.png",
    "leak": V2_DIR / "step4_gaps" / "leakage_comparison.png",
    "de": V2_DIR / "step4_gaps" / "data_efficiency_curve.png",
    "sev3": V2_DIR / "step4_gaps" / "severity_3level_cm.png",
    "cond": V2_DIR / "step4_gaps" / "per_condition_chart.png",
    "gradcam": V2_DIR / "step4_gaps" / "gradcam_grid_test.png",
    "fp": V2_DIR / "step4_gaps" / "fp_gallery_test.png",
    "fn": V2_DIR / "step4_gaps" / "fn_gallery_test.png",
    "deploy": V2_DIR / "step5_deliverables" / "deployment_gpu_vs_cpu.png",
}


def find_meme(prefix: str) -> Path:
    cands = sorted(MEME_DIR.glob(f"{prefix}*.jpg")) + sorted(MEME_DIR.glob(f"{prefix}*.png"))
    if not cands:
        raise FileNotFoundError(f"Missing meme matching {prefix}* in {MEME_DIR}")
    return cands[-1]  # prefer latest v2 if multiple exist


THEMES = {
    "pro": {
        "bg": RGBColor(0xF8, 0xFA, 0xFC),           # Crisp off-white
        "cover_bg": RGBColor(0x0F, 0x17, 0x2A),     # Deep Oxford Navy
        "primary": RGBColor(0x1E, 0x3A, 0x8A),      # Academic Royal Navy
        "accent": RGBColor(0x25, 0x63, 0xEB),       # Vivid Cobalt Blue
        "accent2": RGBColor(0x0D, 0x94, 0x88),      # Teal
        "warn": RGBColor(0xD9, 0x77, 0x06),         # Amber
        "danger": RGBColor(0xDC, 0x26, 0x26),       # Crimson
        "card_bg": RGBColor(0xFF, 0xFF, 0xFF),      # Pure White
        "card_border": RGBColor(0xCB, 0xD5, 0xE1),  # Cool Slate border
        "text": RGBColor(0x1E, 0x29, 0x3B),         # Charcoal Slate
        "muted": RGBColor(0x47, 0x55, 0x69),        # Muted Slate
        "header_text": RGBColor(0xFF, 0xFF, 0xFF),
        "table_hdr": RGBColor(0x1E, 0x3A, 0x8A),
        "table_alt": RGBColor(0xF1, 0xF5, 0xF9),
        "table_hl": RGBColor(0xDB, 0xEA, 0xFE),
        "badge_omer": RGBColor(0x1D, 0x4E, 0xD8),
        "badge_saif": RGBColor(0x0F, 0x76, 0x6E),
        "badge_both": RGBColor(0x43, 0x38, 0xCA),
        "callout_bg": RGBColor(0xEF, 0xF6, 0xFF),
        "font_title": "Calibri",
        "font_body": "Calibri",
    },
    "fun": {
        "bg": RGBColor(0xFF, 0xFB, 0xF5),           # Warm Cream Canvas
        "cover_bg": RGBColor(0x18, 0x18, 0x2B),     # Vibrant Midnight Indigo
        "primary": RGBColor(0x7C, 0x2D, 0x12),      # Bold Terracotta/Orange-Brown
        "accent": RGBColor(0xEA, 0x58, 0x0C),       # Energetic Sunset Orange
        "accent2": RGBColor(0x08, 0x91, 0xB2),      # Electric Cyan-Teal
        "warn": RGBColor(0xCA, 0x8A, 0x04),         # Gold
        "danger": RGBColor(0xE1, 0x1D, 0x48),       # Vivid Rose-Red
        "card_bg": RGBColor(0xFF, 0xFF, 0xFF),      # White cards
        "card_border": RGBColor(0xFD, 0xBA, 0x74),  # Warm Amber border
        "text": RGBColor(0x1F, 0x29, 0x37),         # Dark Slate
        "muted": RGBColor(0x4B, 0x55, 0x63),        # Warm Gray
        "header_text": RGBColor(0xFF, 0xFF, 0xFF),
        "table_hdr": RGBColor(0xC2, 0x41, 0x0C),    # Deep Orange header
        "table_alt": RGBColor(0xFF, 0xF7, 0xED),    # Soft Peach zebra
        "table_hl": RGBColor(0xFE, 0xF0, 0x8A),     # Bright Highlighter Yellow
        "badge_omer": RGBColor(0xEA, 0x58, 0x0C),   # Sunset Orange
        "badge_saif": RGBColor(0x08, 0x91, 0xB2),   # Cyan-Teal
        "badge_both": RGBColor(0x93, 0x33, 0xEA),   # Electric Purple
        "callout_bg": RGBColor(0xFE, 0xF3, 0xC7),   # Interactive Gold Callout
        "font_title": "Calibri",
        "font_body": "Calibri",
    },
}


class DeckBuilder:
    def __init__(self, mode: str) -> None:
        self.mode = mode  # "pro" or "fun"
        self.t = THEMES[mode]
        self.prs = Presentation()
        self.prs.slide_width = Inches(13.333)
        self.prs.slide_height = Inches(7.5)
        self.blank = self.prs.slide_layouts[6]
        self.slide_num = 0

    def _set_bg(self, slide, color: RGBColor) -> None:
        bg = slide.background
        fill = bg.fill
        fill.solid()
        fill.fore_color.rgb = color

    def add_notes(self, slide, text: str) -> None:
        ns = slide.notes_slide
        ns.notes_text_frame.text = text.strip()

    def add_rect(
        self,
        slide,
        x: float,
        y: float,
        w: float,
        h: float,
        fill_rgb: RGBColor,
        border_rgb: RGBColor | None = None,
        border_pt: float = 1.0,
        rounded: bool = True,
    ):
        shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
        sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill_rgb
        if border_rgb is not None:
            sh.line.color.rgb = border_rgb
            sh.line.width = Pt(border_pt)
        else:
            sh.line.fill.background()
        if rounded:
            try:
                sh.adjustments[0] = 0.04
            except Exception:
                pass
        return sh

    def add_text(
        self,
        slide,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        size: float = 14,
        bold: bool = False,
        italic: bool = False,
        color: RGBColor | None = None,
        align=PP_ALIGN.LEFT,
        valign=MSO_ANCHOR.TOP,
        font_name: str | None = None,
    ):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = valign
        tf.margin_left = Inches(0.05)
        tf.margin_right = Inches(0.05)
        tf.margin_top = Inches(0.03)
        tf.margin_bottom = Inches(0.03)
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.name = font_name or self.t["font_body"]
        run.font.color.rgb = color or self.t["text"]
        return tb

    def add_bullets(
        self,
        slide,
        x: float,
        y: float,
        w: float,
        h: float,
        items: list[tuple[str, str]],
        size: float = 13.5,
        space_after: float = 6,
        bullet_char: str = "• ",
    ):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.06)
        tf.margin_right = Inches(0.06)
        tf.margin_top = Inches(0.04)
        tf.margin_bottom = Inches(0.04)
        for idx, (lead, body) in enumerate(items):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.space_after = Pt(space_after)
            p.line_spacing = 1.15
            if lead:
                r1 = p.add_run()
                r1.text = f"{bullet_char}{lead} "
                r1.font.size = Pt(size)
                r1.font.bold = True
                r1.font.name = self.t["font_body"]
                r1.font.color.rgb = self.t["primary"]
                r2 = p.add_run()
                r2.text = body
                r2.font.size = Pt(size)
                r2.font.name = self.t["font_body"]
                r2.font.color.rgb = self.t["text"]
            else:
                r = p.add_run()
                r.text = f"{bullet_char}{body}"
                r.font.size = Pt(size)
                r.font.name = self.t["font_body"]
                r.font.color.rgb = self.t["text"]
        return tb

    def add_picture_fit(
        self,
        slide,
        img_path: Path,
        x: float,
        y: float,
        max_w: float,
        max_h: float,
        frame: bool = True,
        caption: str | None = None,
    ) -> None:
        if not img_path.exists():
            self.add_text(slide, x, y, max_w, 0.5, f"[Missing image: {img_path.name}]", size=11, color=self.t["danger"])
            return
        with Image.open(img_path) as im:
            iw, ih = im.size
        cap_h = 0.28 if caption else 0.0
        avail_h = max(0.5, max_h - cap_h - 0.10)
        avail_w = max(0.5, max_w - 0.10)
        scale = min(avail_w / iw, avail_h / ih)
        dw, dh = iw * scale, ih * scale
        px = x + (max_w - dw) / 2.0
        py = y + (max_h - cap_h - dh) / 2.0
        if frame:
            self.add_rect(slide, x, y, max_w, max_h, self.t["card_bg"], self.t["card_border"], border_pt=1.0, rounded=True)
        slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(dw), height=Inches(dh))
        if caption:
            self.add_text(
                slide, x + 0.08, y + max_h - cap_h - 0.02, max_w - 0.16, cap_h,
                caption, size=9.5, italic=True, color=self.t["muted"], align=PP_ALIGN.CENTER,
            )

    def add_table(
        self,
        slide,
        x: float,
        y: float,
        w: float,
        h: float,
        headers: list[str],
        rows: list[list[str]],
        col_widths: list[float] | None = None,
        font_size: float = 10.5,
        highlight_rows: set[int] | None = None,
    ):
        n_rows = len(rows) + 1
        n_cols = len(headers)
        tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
        tbl = tbl_shape.table
        if col_widths:
            for j, cw in enumerate(col_widths):
                tbl.columns[j].width = Inches(cw)
        # Header
        for j, h_text in enumerate(headers):
            cell = tbl.cell(0, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = self.t["table_hdr"]
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = h_text
            r.font.bold = True
            r.font.size = Pt(font_size)
            r.font.name = self.t["font_body"]
            r.font.color.rgb = self.t["header_text"]
        # Body rows
        hl_set = highlight_rows or set()
        for i, row in enumerate(rows):
            is_hl = i in hl_set
            bg_c = self.t["table_hl"] if is_hl else (self.t["table_alt"] if i % 2 == 1 else self.t["card_bg"])
            for j, val in enumerate(row):
                cell = tbl.cell(i + 1, j)
                cell.fill.solid()
                cell.fill.fore_color.rgb = bg_c
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                p = cell.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
                r = p.add_run()
                r.text = val
                r.font.bold = is_hl or (j == 0)
                r.font.size = Pt(font_size)
                r.font.name = self.t["font_body"]
                r.font.color.rgb = self.t["text"]
        return tbl_shape

    def add_kpi_card(self, slide, x: float, y: float, w: float, h: float, value: str, label: str, accent: RGBColor | None = None):
        acc = accent or self.t["accent"]
        self.add_rect(slide, x, y, w, h, self.t["card_bg"], self.t["card_border"], border_pt=1.0, rounded=True)
        self.add_rect(slide, x, y, w, 0.08, acc, None, rounded=False)
        self.add_text(slide, x + 0.08, y + 0.14, w - 0.16, 0.45, value, size=20, bold=True, color=acc, align=PP_ALIGN.CENTER)
        self.add_text(slide, x + 0.08, y + 0.58, w - 0.16, h - 0.62, label, size=10.5, color=self.t["muted"], align=PP_ALIGN.CENTER)

    def add_callout(self, slide, x: float, y: float, w: float, h: float, title: str, body: str, accent: RGBColor | None = None):
        acc = accent or self.t["accent"]
        self.add_rect(slide, x, y, w, h, self.t["callout_bg"], acc, border_pt=1.2, rounded=True)
        self.add_rect(slide, x, y, 0.10, h, acc, None, rounded=False)
        tb = slide.shapes.add_textbox(Inches(x + 0.18), Inches(y + 0.06), Inches(w - 0.24), Inches(h - 0.10))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r1 = p.add_run()
        r1.text = f"{title} "
        r1.font.bold = True
        r1.font.size = Pt(11.5)
        r1.font.name = self.t["font_body"]
        r1.font.color.rgb = acc
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(11.5)
        r2.font.name = self.t["font_body"]
        r2.font.color.rgb = self.t["text"]

    def new_content_slide(self, title: str, subtitle: str, speaker: str, notes: str):
        self.slide_num += 1
        slide = self.prs.slides.add_slide(self.blank)
        self._set_bg(slide, self.t["bg"])

        # Top header bar
        self.add_rect(slide, 0, 0, 13.333, 1.05, self.t["cover_bg"], None, rounded=False)
        self.add_rect(slide, 0, 1.05, 13.333, 0.06, self.t["accent"], None, rounded=False)

        # Title & Subtitle
        self.add_text(slide, 0.45, 0.12, 9.6, 0.50, title, size=23, bold=True, color=self.t["header_text"], font_name=self.t["font_title"])
        self.add_text(slide, 0.45, 0.62, 9.6, 0.36, subtitle, size=12.5, italic=(self.mode == "fun"), color=RGBColor(0xCB, 0xD5, 0xE1))

        # Speaker badge (top-right)
        sp_map = {
            "OMER": ("OMER  |  2024-DS-51", self.t["badge_omer"]),
            "SAIF": ("SAIF  |  2024-DS-21", self.t["badge_saif"]),
            "BOTH": ("OMER & SAIF  |  JOINT", self.t["badge_both"]),
        }
        badge_txt, badge_col = sp_map[speaker]
        bsh = self.add_rect(slide, 10.25, 0.28, 2.75, 0.46, badge_col, None, rounded=True)
        tf = bsh.text_frame
        tf.word_wrap = False
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = badge_txt
        r.font.size = Pt(11.5)
        r.font.bold = True
        r.font.name = self.t["font_body"]
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        # Footer
        self.add_text(
            slide, 0.45, 7.16, 10.5, 0.28,
            "UET Lahore • BS Data Science • South Asian Road Hazard Detection (Omer 2024-DS-51 & Saif 2024-DS-21)",
            size=9.0, color=self.t["muted"],
        )
        self.add_text(slide, 12.1, 7.16, 0.85, 0.28, f"{self.slide_num} / 15", size=9.5, bold=True, color=self.t["muted"], align=PP_ALIGN.RIGHT)
        self.add_notes(slide, notes)
        return slide

    def build(self, out_path: Path) -> None:
        is_fun = self.mode == "fun"
        m1 = find_meme("meme_01_pothole_speedbreaker")
        m2 = find_meme("meme_02_v1_cpu_pain")
        m3 = find_meme("meme_03_data_leakage_spiderman")
        m4 = find_meme("meme_04_drake_leakfree")
        m5 = find_meme("meme_05_rtdetr_vs_yolov8s")
        m6 = find_meme("meme_06_v1_to_v2_glowup")

        # ==================================================================
        # SLIDE 1: TITLE SLIDE (BOTH)
        # ==================================================================
        self.slide_num += 1
        s1 = self.prs.slides.add_slide(self.blank)
        self._set_bg(s1, self.t["cover_bg"])
        self.add_rect(s1, 0, 0, 0.22, 7.5, self.t["accent"], None, rounded=False)

        if not is_fun:
            self.add_text(s1, 0.75, 0.65, 11.8, 0.40, "BS DATA SCIENCE RESEARCH PRESENTATION  •  UET LAHORE", size=13, bold=True, color=RGBColor(0x93, 0xC5, 0xFD))
            self.add_text(
                s1, 0.75, 1.20, 11.8, 1.65,
                "Leak-Free Real-Time Road Hazard Detection\n& Severity Estimation for South Asian Roads",
                size=38, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF),
            )
            self.add_text(
                s1, 0.75, 3.00, 11.5, 0.80,
                "Quantifying Data Leakage, Multi-Architecture Trade-Offs (YOLO vs. RT-DETR),\nMulti-Scale Explainability, and CPU/GPU Edge Deployment",
                size=18, color=RGBColor(0xCB, 0xD5, 0xE1),
            )
            # Presenters card
            self.add_rect(s1, 0.75, 4.10, 11.8, 1.15, RGBColor(0x1E, 0x29, 0x3B), self.t["accent"], border_pt=1.5, rounded=True)
            self.add_text(s1, 1.05, 4.24, 5.5, 0.36, "PRESENTED JOINTLY BY:", size=11, bold=True, color=RGBColor(0x93, 0xC5, 0xFD))
            self.add_text(s1, 1.05, 4.62, 5.5, 0.45, "Muhammad Omer Ansar  (2024-DS-51)", size=18, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
            self.add_text(s1, 6.80, 4.62, 5.4, 0.45, "Saif ur Rehman  (2024-DS-21)", size=18, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
            # KPI strip
            kpis = [
                ("66.25% ± 1.12%", "Frozen Test mAP@0.50 (3-Seed)"),
                ("69.83% mAP@0.50", "3-Seed WBF Ensemble"),
                ("+9.73% Bias", "Random-Split Leakage Proven"),
                ("31.3 / 6.3 FPS", "T4 GPU / Laptop CPU"),
            ]
            for idx, (kv, kl) in enumerate(kpis):
                kx = 0.75 + idx * 3.02
                self.add_rect(s1, kx, 5.65, 2.82, 1.15, RGBColor(0x1E, 0x29, 0x3B), RGBColor(0x33, 0x41, 0x55), border_pt=1.0, rounded=True)
                self.add_text(s1, kx + 0.1, 5.78, 2.62, 0.45, kv, size=18, bold=True, color=RGBColor(0x60, 0xA5, 0xFA), align=PP_ALIGN.CENTER)
                self.add_text(s1, kx + 0.1, 6.26, 2.62, 0.45, kl, size=10.5, color=RGBColor(0xCB, 0xD5, 0xE1), align=PP_ALIGN.CENTER)
        else:
            self.add_text(s1, 0.65, 0.42, 7.2, 0.38, "UET LAHORE  •  BS DATA SCIENCE  •  INTERACTIVE DEFENSE EDITION", size=12, bold=True, color=RGBColor(0xFB, 0xBF, 0x24))
            self.add_text(
                s1, 0.65, 0.90, 7.2, 1.80,
                "Teaching AI to Survive\nSouth Asian Roads",
                size=38, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF),
            )
            self.add_text(
                s1, 0.65, 2.72, 7.1, 0.95,
                "From 3.33% 'Is This Tree a Pothole?' to 69.83% Leak-Free Hazard Detection\n(Potholes, Severe Potholes, Unmarked Speed-Breakers & Unpaved Roads)",
                size=15, italic=True, color=RGBColor(0xFE, 0xD7, 0xAA),
            )
            # Presenters card
            self.add_rect(s1, 0.65, 3.85, 7.1, 1.45, RGBColor(0x27, 0x27, 0x44), self.t["accent"], border_pt=1.6, rounded=True)
            self.add_text(s1, 0.88, 3.98, 6.6, 0.34, "CO-DRIVERS & ML ENGINEERS:", size=11, bold=True, color=RGBColor(0xFB, 0xBF, 0x24))
            self.add_text(s1, 0.88, 4.35, 6.6, 0.40, "Muhammad Omer Ansar  (2024-DS-51)", size=17, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
            self.add_text(s1, 0.88, 4.78, 6.6, 0.40, "Saif ur Rehman  (2024-DS-21)", size=17, bold=True, color=RGBColor(0x67, 0xE8, 0xF9))
            # KPI mini strip
            for idx, (kv, kl) in enumerate([("20× Jump", "3.3% -> 69.8%"), ("+9.73%", "Fake Leakage Caught"), ("96.5%", "Speed-Breaker AP")]):
                kx = 0.65 + idx * 2.42
                self.add_rect(s1, kx, 5.55, 2.26, 1.10, RGBColor(0x27, 0x27, 0x44), RGBColor(0xFB, 0x92, 0x3C), border_pt=1.0, rounded=True)
                self.add_text(s1, kx + 0.06, 5.68, 2.14, 0.42, kv, size=18, bold=True, color=RGBColor(0xFB, 0xBF, 0x24), align=PP_ALIGN.CENTER)
                self.add_text(s1, kx + 0.06, 6.14, 2.14, 0.40, kl, size=10, color=RGBColor(0xE2, 0xE8, 0xF0), align=PP_ALIGN.CENTER)
            # Hero Lahore Mehran meme on right!
            self.add_picture_fit(s1, m1, 8.0, 0.70, 4.95, 6.0, frame=False)

        self.add_notes(
            s1,
            "SPEAKERS: BOTH (Omer opens, Saif introduces agenda).\n"
            "Omer: Assalam-o-Alaikum Sir/Ma'am and class! I am Muhammad Omer Ansar (2024-DS-51), joined by my partner Saif ur Rehman (2024-DS-21).\n"
            "Saif: Today we present our end-to-end road hazard detection system for South Asian roads — covering what we built, why our v1 baseline failed, how we fixed data leakage and scaled to 6 architectures on GPU, and how fast it runs on a normal laptop CPU."
            + ("\n[FUNNY HOOK] Point at the flying white Mehran on the right: 'We literally trained an AI so our car suspensions can finally rest!'" if is_fun else ""),
        )

        # ==================================================================
        # SLIDE 2: THE PROBLEM & TARGET TAXONOMY (OMER)
        # ==================================================================
        s2 = self.new_content_slide(
            "1. Why This Problem Matters & What We Detect" if not is_fun else "1. Why Our Suspensions Need AI (Problem & Classes)",
            "South Asian road hazards, foreign-model domain gap, and our 4-class deterministic severity taxonomy"
            if not is_fun else "Unmarked speed-breakers + monsoon craters vs. Japanese highways (RDD2022)",
            "OMER",
            "SPEAKER: OMER (2024-DS-51).\n"
            "Explain WHY we built this: Foreign models (RDD2022 trained on Japan/Czechia/Norway) expect smooth, painted highways. South Asian roads have deep craters, unmarked speed-breakers, mixed bikes/rickshaws, dust, and broken unpaved stretches.\n"
            "Walk through our 4 target classes and emphasize our DETERMINISTIC severe_pothole rule (no subjective guessing!).\n"
            + ("[INTERACTIVE] Ask the class & teacher: 'Raise your hand if you have ever launched into the air over an unpainted speed-breaker in Lahore!' Wait 3 seconds for laughs, then explain how our 4-class taxonomy directly solves this." if is_fun else ""),
        )
        # Left: Why + Problem
        self.add_rect(s2, 0.45, 1.32, 5.95, 3.65, self.t["card_bg"], self.t["card_border"], rounded=True)
        self.add_text(s2, 0.65, 1.44, 5.55, 0.36, "Why Existing Models Fail on South Asian Roads", size=15.5, bold=True, color=self.t["primary"])
        self.add_bullets(
            s2, 0.65, 1.86, 5.55, 3.00,
            [
                ("Real-World Safety Cost:", "Unmarked speed-breakers, deep monsoon potholes, and eroded unpaved stretches cause severe vehicle damage and accidents across Pakistan & India."),
                ("Severe Domain Gap:", "Public RDD2022 benchmarks come mainly from Japan, Czechia, and Norway — clean asphalt, lane lines, and minimal dust/glare."),
                ("Weakness in Prior Papers:", "Many student/Kaggle papers randomly split video frames (leaking 50%+ of test scenes!), report 1 lucky seed, and ignore CPU/edge latency."),
                ("Our Goal:", "Build an honest, leak-free, real-time hazard detector with measurable severity and full GPU + laptop CPU deployment benchmarks."),
            ],
            size=12.5, space_after=7,
        )
        # Right: 4 Target Classes cards
        classes_info = [
            ("Class 0: pothole", "Standard localized road depression / cavity below severe threshold (med area 2.1%).", self.t["accent"]),
            ("Class 1: severe_pothole", "High-risk crater promoted deterministically via geometric rule below (med area 9.7%).", self.t["danger"]),
            ("Class 2: speed_breaker", "Marked OR unmarked transverse speed bumps / humps (med area 7.6%).", self.t["accent2"]),
            ("Class 3: unpaved_road", "Broken, gravel, or poorly maintained unpaved road surface (med area 20.8%).", self.t["warn"]),
        ]
        for idx, (ctitle, cdesc, ccol) in enumerate(classes_info):
            cy = 1.32 + idx * 0.94
            self.add_rect(s2, 6.65, cy, 6.22, 0.84, self.t["card_bg"], self.t["card_border"], rounded=True)
            self.add_rect(s2, 6.65, cy, 0.12, 0.84, ccol, None, rounded=False)
            self.add_text(s2, 6.88, cy + 0.08, 5.85, 0.30, ctitle, size=13.5, bold=True, color=ccol)
            self.add_text(s2, 6.88, cy + 0.39, 5.85, 0.40, cdesc, size=11.5, color=self.t["text"])

        # Bottom rule + Interactive box
        self.add_callout(
            s2, 0.45, 5.20, 12.42, 0.88,
            "Deterministic severe_pothole Rule (No Subjectivity!):",
            "A pothole (xc, yc, w, h) with normalized area A = w × h is promoted to severe_pothole iff  A ≥ 0.035 (≥3.5% frame),  OR  w ≥ 0.25 (≥25% width),  OR  (yc ≥ 0.55 AND A ≥ 0.025 foreground hazard).",
            accent=self.t["danger"],
        )
        if is_fun:
            self.add_callout(
                s2, 0.45, 6.20, 12.42, 0.78,
                "LIVE CLASS POLL:",
                "Raise your hand if your car or bike has ever gone airborne over an unpainted speed-breaker in Lahore! That's literally why Class 2 (speed_breaker) became our highest-accuracy detector (96.5% AP!).",
                accent=self.t["accent"],
            )
        else:
            self.add_callout(
                s2, 0.45, 6.20, 12.42, 0.78,
                "Research Framing:",
                "We also evaluate a finer 3-level pothole severity taxonomy (mild: A < 0.010, moderate: 0.010 ≤ A < 0.035, severe: promoted) to support municipal maintenance prioritization.",
                accent=self.t["accent2"],
            )

        # ==================================================================
        # SLIDE 3: VERSION 1 JOURNEY & HONEST DIAGNOSIS (SAIF)
        # ==================================================================
        s3 = self.new_content_slide(
            "2. Version 1 Baseline & Root-Cause Diagnosis" if not is_fun else "2. Version 1 Confession: Why Our First Model Scored 3.33%",
            "Building a privacy-safe Pakistani KartaView dataset (v1) and diagnosing why test mAP stalled at 3.33%"
            if not is_fun else "Spoiler: Training YOLOv12s on a laptop CPU with 59 noisy images is character-building",
            "SAIF",
            "SPEAKER: SAIF (2024-DS-21).\n"
            "Teachers love honesty! Explain what we did first in v1: scraped 1,850 Pakistani KartaView images across 26 cities (1,780 usable), blurred 204 faces & 620 plates with YuNet, did leak-free sequence splitting, and trained YOLOv12s on laptop CPU.\n"
            "Then explain WHY v1 only got 3.33% test mAP: instead of guessing, we ran a formal 200-image Step 1 diagnosis and found 5 concrete root causes (only 59 noisy positive train images, ~56% silver test FPs like bike mirrors & dashboards, 141 cabin frames, and 416px frozen CPU limits).\n"
            + ("[FUNNY] Gesture to the flaming laptop meme: 'Yes, that was literally Omer's laptop fan at 3 AM showing 3.33% mAP!'" if is_fun else ""),
        )
        left_w = 7.35 if is_fun else 6.15
        self.add_rect(s3, 0.45, 1.32, left_w, 5.60, self.t["card_bg"], self.t["card_border"], rounded=True)
        self.add_text(s3, 0.65, 1.44, left_w - 0.35, 0.36, "v1 Pipeline Built & Audited (Archived Untouched)", size=15, bold=True, color=self.t["primary"])
        self.add_bullets(
            s3, 0.65, 1.85, left_w - 0.35, 4.95,
            [
                ("v1 Data Collected:", "1,850 raw Pakistani KartaView images (CC-BY-SA-4.0) across 26 regions -> 1,780 clean images (164 sequences)."),
                ("Privacy & Anti-Leakage:", "YuNet neural detector blurred 204 faces + 620 number plates; sequence split had 0 leakage."),
                ("v1 Result (Honest Failure):", "Zero-shot RDD2022 E1 = 3.88% test mAP50; fine-tuned 3-seed YOLOv12s E2 = 3.33% ± 1.75% (actually dropped on val vs E1!)."),
                ("Cause #1 — Silver Label Noise (~56% FP):", "200-image audit showed 9/16 sampled test pothole boxes were motorbike mirrors, dashboards, wipers, or dirt shoulders."),
                ("Cause #2 — Extreme Training Starvation:", "Only 59 positive train frames (18 pothole, 4 severe, 39 crack) with ~25–30% RDD2022 FPs (even boxing tree trunks in the sky!)."),
                ("Cause #3 — Cabin Frames & CPU Limits:", "141 non-dashcam van-cabin frames (0.00% AP) + i7 CPU forced 416px, freeze=10, and only 12 epochs."),
            ],
            size=12.0 if is_fun else 12.2, space_after=6,
        )
        if is_fun:
            self.add_picture_fit(s3, m2, 8.00, 1.32, 4.88, 4.45, frame=True, caption="Actual footage of our i7 laptop running v1 at 416px")
            self.add_callout(s3, 8.00, 5.90, 4.88, 1.02, "Key Lesson Learned:", "Never tune hyperparameters on garbage labels! Diagnose the data FIRST before touching the model.", accent=self.t["danger"])
        else:
            # Right side in Pro mode: clean Ranked Root-Cause Table + v1 numbers
            self.add_text(s3, 6.85, 1.32, 6.0, 0.34, "Step 1 Audit: Ranked Root Causes of v1 Failure", size=14.5, bold=True, color=self.t["primary"])
            self.add_table(
                s3, 6.85, 1.72, 6.02, 3.65,
                ["#", "Root Cause", "Measured Audit Evidence"],
                [
                    ["1", "Noisy Silver Labels", "~56% (9/16) test pothole FPs (mirrors, dashboards)"],
                    ["2", "Train Starvation", "Only 59 pos train frames (~25–30% FP noise)"],
                    ["3", "Cabin Frames", "141 interior van/pillar frames (0.00% VAL AP)"],
                    ["4", "Class Imbalance", "39 crack : 18 pothole : 4 severe (95.3% empty)"],
                    ["5", "416px & conf=0.25", "29.5% small boxes; conf=0.15 lifted wet/far F1"],
                    ["6", "Dusk / Dust Gaps", "dusk_lowlight 0.00% AP; hazy_dusty 3.47% AP"],
                    ["7", "CPU 12-ep Freeze", "freeze=10 blocked adaptation; still rising at ep 12"],
                ],
                col_widths=[0.42, 1.85, 3.75], font_size=10.0, highlight_rows={0, 1},
            )
            self.add_callout(
                s3, 6.85, 5.55, 6.02, 1.35,
                "Metric Parity Verified Clean:",
                "Custom eval_metrics_lib.py (19.52% VAL mAP50) matched Ultralytics native model.val() (20.53%). The bug was 100% DATA + COMPUTE — not our evaluation code!",
                accent=self.t["accent2"],
            )

        # ==================================================================
        # SLIDE 4: V2 PIVOT & DATASET AUDIT (OMER)
        # ==================================================================
        s4 = self.new_content_slide(
            "3. Version 2 Pivot: South Asian Dataset Audit & Class Verification" if not is_fun else "3. Version 2 Glow-Up Plan: Better Data + Free GPU!",
            "Adopting mitangshu11/indian-roads-dataset (4,462 raw -> 3,935 clean images, 5,012 human boxes) on Kaggle T4 GPU"
            if not is_fun else "Why Indian roads? Same asphalt, same monsoon, same unmarked speed-breakers — 66× more human boxes!",
            "OMER",
            "SPEAKER: OMER (2024-DS-51).\n"
            "Explain WHY we switched to mitangshu11/indian-roads-dataset for v2 (while keeping v1 archived): South Asian roads (Pakistan & India) share virtually identical road textures, traffic, lighting, and hazard geometry, AND this dataset gives us 4,462 human-annotated YOLO images natively hosted on Kaggle T4 GPU (50-80x faster than laptop CPU!).\n"
            "Point to Figure 1 (top right): Before training a single epoch, we visually audited raw class IDs (0=speed_breaker, 1=pothole, 2=unpaved_road) so zero label swapping could occur, and mapped box sizes (bottom right).",
        )
        self.add_rect(s4, 0.45, 1.32, 5.35, 4.35, self.t["card_bg"], self.t["card_border"], rounded=True)
        self.add_text(s4, 0.65, 1.44, 4.95, 0.36, "How We Fixed Data & Compute in v2", size=15, bold=True, color=self.t["primary"])
        self.add_bullets(
            s4, 0.65, 1.86, 4.95, 3.70,
            [
                ("Domain Alignment:", "Pakistani & Indian roads share asphalt wear, monsoon craters, unmarked speed-breakers, dust, and mixed traffic."),
                ("66× More Positive Data:", "Jumped from 59 noisy v1 train frames to 3,935 clean human-labeled images (5,012 boxes) after deduplication."),
                ("Visual Class Verification:", "Auto-cropped raw classes 0/1/2 confirmed exact order: 0=speed_breaker, 1=pothole, 2=unpaved_road."),
                ("Cloud GPU Scaling:", "Moved from i7 CPU (18–22 hrs/run at 640px) to free Kaggle Tesla T4 GPU (~25 min/run — 50× faster!)."),
                ("Transparent Disclosure:", "Upstream Kaggle license is listed as 'Unknown' — restricted strictly to academic research at UET Lahore."),
            ],
            size=12.0, space_after=6,
        )
        self.add_callout(
            s4, 0.45, 5.82, 5.35, 1.12,
            "Teacher Q&A Check:" if not is_fun else "Wait — Did We Delete v1?",
            "v1 Pakistani KartaView (+1,000 extra frames = 2,780 total) & 400 CC-BY-4.0 rdd_India images remain preserved cleanly for future 5-class unified work."
            if not is_fun else "Nope! All 2,780 Pakistani KartaView images and v1 results are archived untouched — we versioned everything cleanly as v2!",
            accent=self.t["accent2"],
        )
        self.add_picture_fit(s4, FIGS["raw_verify"], 6.02, 1.32, 6.85, 2.72, frame=True, caption="Step 1 Verification: Automated visual check of raw class IDs 0, 1, 2")
        self.add_picture_fit(s4, FIGS["dist"], 6.02, 4.18, 6.85, 2.76, frame=True, caption="Clean split balance (5,012 boxes) & normalized area distribution by class")

        # ==================================================================
        # SLIDE 5: ANTI-LEAKAGE PHASH CLUSTERING & SHA-256 LOCK (SAIF)
        # ==================================================================
        s5 = self.new_content_slide(
            "4. Anti-Leakage Engineering: pHash Clustering & SHA-256 Test Lock" if not is_fun else "4. Catching 527 Clones Before They Ruin Our Science",
            "Eliminating duplicate & sequential frame leakage before splitting (70% / 15% / 15%)"
            if not is_fun else "Because letting the model memorize the test set is basically cheating on the exam",
            "SAIF",
            "SPEAKER: SAIF (2024-DS-21).\n"
            "Walk through HOW we built a truly leak-free split: Most Kaggle datasets come from video clips, so adjacent frames look identical.\n"
            "1) Computed 64-bit perceptual hash (pHash) for all 4,462 images using vectorized XOR popcount.\n"
            "2) Removed 527 exact/near-identical duplicates (Hamming <= 2).\n"
            "3) Grouped remaining consecutive frames (Hamming <= 8) via Union-Find into 2,017 unique scene clusters (466 multi-frame clusters).\n"
            "4) Split strictly BY CLUSTER (0 overlap, min cross-split Hamming = 10) and locked all 1,182 test files with SHA-256 test_lock.json!",
        )
        if not is_fun:
            self.add_picture_fit(s5, FIGS["phash"], 0.45, 1.32, 6.35, 3.65, frame=True, caption="64-bit pHash nearest-neighbor histogram justifying <=2 removal & <=8 grouping")
            self.add_table(
                s5, 0.45, 5.10, 6.35, 1.85,
                ["Split", "Images", "Clusters", "Boxes", "Pothole", "Sev.", "Spd.Brk", "Unpaved"],
                [
                    ["Train (70%)", "2,753", "1,407", "3,492", "261", "1,075", "732", "1,424"],
                    ["Val (15%)", "591", "304", "754", "57", "263", "198", "236"],
                    ["Test (15%)", "591", "306", "766", "68", "268", "202", "228"],
                ],
                col_widths=[1.15, 0.72, 0.78, 0.72, 0.72, 0.72, 0.76, 0.78], font_size=9.5, highlight_rows={2},
            )
            self.add_rect(s5, 7.05, 1.32, 5.82, 5.62, self.t["card_bg"], self.t["card_border"], rounded=True)
            self.add_text(s5, 7.25, 1.46, 5.42, 0.36, "4-Layer Research Integrity Protocol", size=15.5, bold=True, color=self.t["primary"])
            self.add_bullets(
                s5, 7.25, 1.92, 5.42, 4.85,
                [
                    ("Step 1 — Exact Dedup (Hamming ≤ 2):", "Removed 527 exact/near-identical duplicate frames (11.8% of raw Kaggle images)."),
                    ("Step 2 — Scene Clustering (Hamming ≤ 8):", "Union-Find grouped sequential frames into 2,017 unique scene clusters (466 multi-frame clips)."),
                    ("Step 3 — Cluster-Grouped Split:", "Stratified 70/15/15 split by cluster -> ZERO cluster overlap; verified min cross-split Hamming distance = 10 across every pair."),
                    ("Step 4 — Cryptographic SHA-256 Lock:", "Wrote SHA-256 hashes of all 1,182 frozen test files (591 images + 591 labels) to test_lock.json BEFORE training, re-verified before final evaluation."),
                    ("Zero Test Peeking:", "Every ablation, threshold sweep, architecture pick, and WBF ensemble gate ran strictly on val."),
                ],
                size=12.5, space_after=8,
            )
        else:
            self.add_picture_fit(s5, FIGS["phash"], 0.45, 1.32, 6.20, 3.45, frame=True, caption="Massive spike at Hamming 0–8: 527 clones & 466 multi-frame clips!")
            self.add_table(
                s5, 0.45, 4.92, 6.20, 1.98,
                ["Split", "Images", "Clusters", "Boxes", "Leakage"],
                [
                    ["Train (70%)", "2,753", "1,407", "3,492", "0 clusters shared"],
                    ["Val (15%)", "591", "304", "754", "Min Hamming = 10"],
                    ["Frozen Test (15%)", "591", "306", "766", "SHA-256 Locked!"],
                ],
                col_widths=[1.45, 0.90, 0.95, 0.90, 2.00], font_size=10.5, highlight_rows={2},
            )
            self.add_picture_fit(s5, m4, 6.90, 1.32, 5.95, 4.45, frame=True, caption="Our Engineering Standards vs. Typical Kaggle Shortcuts")
            self.add_callout(s5, 6.90, 5.90, 5.95, 1.00, "SHA-256 Vault:", "All 1,182 test files locked before epoch 1 — mathematically impossible to peek or cherry-pick!", accent=self.t["accent2"])

        # ==================================================================
        # SLIDE 6: GAP 1 — QUANTIFYING LEAKAGE INFLATION (OMER)
        # ==================================================================
        s6 = self.new_content_slide(
            "5. Research Contribution #1: Quantifying Data Leakage Inflation" if not is_fun else "5. Caught Red-Handed: The +9.73% Fake Accuracy Trap!",
            "Controlled experiment comparing Cluster-Grouped (0% leaked) vs. Naive Random Split (56.18% leaked)"
            if not is_fun else "Same dataset, same YOLOv12s, same seed — ONLY changing train_test_split()!",
            "OMER",
            "SPEAKER: OMER (2024-DS-51).\n"
            "This is one of our strongest paper contributions! We ran an explicit controlled experiment: trained identical YOLOv12s (seed 42, 25 epochs) on (a) our leak-free cluster split vs (b) a standard random split of the EXACT same 3,935 images.\n"
            "Result: Naive random splitting leaked 56.18% of test frames from training clusters, artificially inflating mAP@0.50 by +9.73 percentage points (61.33% -> 71.06%) and mAP@0.50:0.95 by +9.73 percentage points (+33.2% relative!).\n"
            + ("[INTERACTIVE QUIZ] Before revealing the red bar, ask the class: 'If 56% of test images come from the same road clips as train, how much fake mAP boost do you think you get — 2%, 5%, or 10%?' Answer: Nearly +10%!" if is_fun else ""),
        )
        self.add_picture_fit(s6, FIGS["leak"], 0.45, 1.32, 6.45, 4.15, frame=True, caption="Gap 1 Controlled Experiment (YOLOv12s, Seed 42, 25 epochs, identical 3,935 images)")
        self.add_table(
            s6, 0.45, 5.60, 6.45, 1.35,
            ["Split Protocol", "Leaked Test", "mAP@0.50", "mAP@0.50:95", "F1"],
            [
                ["Cluster-Grouped (Leak-Free)", "0.00%", "61.33%", "29.34%", "67.18%"],
                ["Naive Random Split (Leaked)", "56.18%", "71.06%", "39.07%", "73.78%"],
                ["Artificial Inflation (Delta)", "+56.18%", "+9.73%", "+9.73% (+33%)", "+6.60%"],
            ],
            col_widths=[2.35, 1.00, 1.00, 1.25, 0.85], font_size=10.0, highlight_rows={2},
        )
        if is_fun:
            self.add_picture_fit(s6, m3, 7.12, 1.32, 5.75, 4.30, frame=True, caption="When you use random train_test_split() on road dashcam clips")
            self.add_callout(
                s6, 7.12, 5.76, 5.75, 1.18,
                "POP QUIZ FOR THE CLASS:",
                "Why did random splitting jump mAP@0.50:0.95 by +33% relative? Because the model memorized exact pixel coordinates of the SAME pothole seen 0.5 seconds earlier!",
                accent=self.t["danger"],
            )
        else:
            self.add_rect(s6, 7.12, 1.32, 5.75, 5.62, self.t["card_bg"], self.t["card_border"], rounded=True)
            self.add_text(s6, 7.32, 1.48, 5.35, 0.36, "Why This Result Matters Scientifically", size=15.5, bold=True, color=self.t["primary"])
            self.add_bullets(
                s6, 7.32, 1.94, 5.35, 3.60,
                [
                    ("56.18% Hidden Overlap:", "Over half of randomly split test images share a pHash <= 8 scene cluster with training images."),
                    ("+9.73% Illusory mAP@0.50:", "A naive notebook reports 71.06% instead of true generalization (61.33%) without changing a single layer."),
                    ("+33.2% Relative Localization Bias:", "mAP@0.50:0.95 jumps from 29.34% to 39.07% because memorizing near-duplicate viewpoints artificially tightens IoU boxes."),
                    ("Paper Standard Established:", "Proves perceptual-hash or GPS/sequence grouping is mandatory for credible South Asian road benchmarks."),
                ],
                size=12.5, space_after=8,
            )
            self.add_callout(
                s6, 7.32, 5.65, 5.35, 1.12,
                "Bottom Line for Reviewers:",
                "Our final 69.83% WBF score on a 0%-leaked test set is genuinely stronger than a leaked 71% random-split score.",
                accent=self.t["accent"],
            )

        # ==================================================================
        # SLIDE 7: CONTROLLED ABLATIONS & POST-PROCESSING (SAIF)
        # ==================================================================
        s7 = self.new_content_slide(
            "6. Controlled Validation Ablations & Post-Processing" if not is_fun else "6. One Change at a Time (Plus Our Favorite Bug Story!)",
            "Systematic val-only tuning (A0–A4) + conf/NMS, TTA, and SAHI 2×2 evaluation"
            if not is_fun else "What worked, what flopped (RIP SAHI 2×2), and how ONE .resolve() call broke everything",
            "SAIF",
            "SPEAKER: SAIF (2024-DS-21).\n"
            "Explain our disciplined ablation protocol: changed ONE thing at a time on YOLOv12s (seed 42, 25 epochs) strictly on val.\n"
            "Walk through what HELPED: A4_class_balance (+1.29% mAP50, +3.63% on rare pothole!) and A2_adamw_coslr (+0.48% mAP50, highest F1=72.73% at same speed). TTA added +0.29% mAP50 / +0.59% mAP50-95.\n"
            "Walk through what HURT (honestly!): 800px doubled time (53.4 min) and dropped -1.14%; SAHI 2x2 sliced huge unpaved roads (20.8% frame area) in half, crashing recall to 28.25%!\n"
            "Also share the A4 symlink .resolve() debugging win — teachers love real engineering troubleshooting!",
        )
        self.add_picture_fit(s7, FIGS["abl"], 0.45, 1.32, 6.15, 3.45, frame=True, caption="Controlled one-change-at-a-time ablations on VAL (YOLOv12s, seed=42)")
        self.add_table(
            s7, 0.45, 4.90, 6.15, 2.02,
            ["Post-Proc (VAL)", "conf/iou", "mAP50", "mAP50-95", "F1"],
            [
                ["Baseline NMS", "0.25 / 0.65", "67.91%", "38.05%", "72.73%"],
                ["Optimal VAL NMS", "0.25 / 0.50", "68.25%", "37.54%", "73.46%"],
                ["TTA (augment=True)", "0.25 / 0.50", "68.54%", "38.13%", "72.52%"],
                ["SAHI 2×2 Tiles", "0.25 / 0.50", "54.17%", "24.54%", "40.57%"],
            ],
            col_widths=[1.85, 1.15, 1.05, 1.10, 1.00], font_size=10.0, highlight_rows={1, 2},
        )
        self.add_table(
            s7, 6.82, 1.32, 6.05, 2.72,
            ["Ablation", "Min", "VAL mAP50", "mAP50-95", "Pothole AP"],
            [
                ["A0_baseline_640", "27.1", "67.43%", "37.76%", "42.13%"],
                ["A1_imgsz_800", "53.4", "66.29% (-1.1%)", "37.40%", "42.09%"],
                ["A2_adamw_coslr", "26.8", "67.91% (+0.5%)", "38.05%", "41.68%"],
                ["A3_road_aug", "27.0", "66.53% (-0.9%)", "34.12%", "43.54%"],
                ["A4_class_balance", "38.4", "68.72% (+1.3%)", "38.12%", "45.76% (+3.6%)"],
            ],
            col_widths=[1.75, 0.65, 1.40, 1.00, 1.25], font_size=9.8, highlight_rows={2, 4},
        )
        self.add_callout(
            s7, 6.82, 4.18, 6.05, 1.32,
            "Why SAHI 2×2 & 800px Hurt:" if not is_fun else "Myth Busted: Why SAHI 2×2 Flopped (-14%):",
            "SAHI helps tiny aerial objects, NOT large road hazards! Unpaved roads (median 20.8% area) and severe potholes (9.7%) get cut in half across 60% crop edges, collapsing recall to 28.3%.",
            accent=self.t["warn"],
        )
        self.add_callout(
            s7, 6.82, 5.62, 6.05, 1.30,
            "Engineering Debug Case (A4 Symlink Fix):" if not is_fun else "Blooper Reel — The Million-Dollar .resolve() Bug:",
            "In Part 1, Path.resolve() dereferenced train symlinks back to raw 3-class Kaggle labels, collapsing A4 to 11.86%! Switching to os.path.abspath() restored 4-class labels -> jumped to 68.72% (#1 ablation!).",
            accent=self.t["danger"] if is_fun else self.t["accent2"],
        )

        # ==================================================================
        # SLIDE 8: FAIR 6-ARCHITECTURE COMPARISON (OMER)
        # ==================================================================
        s8 = self.new_content_slide(
            "7. Fair Multi-Architecture Benchmark (CNN vs. Transformer)" if not is_fun else "7. Battle Royale: 5 YOLOs vs. 1 Heavy Transformer!",
            "Six detectors trained under identical leak-free splits, 640px, seed=42, and 25-epoch budget"
            if not is_fun else "Spoiler: Newer/bigger version number ≠ automatically better on 2,753 images!",
            "OMER",
            "SPEAKER: OMER (2024-DS-51).\n"
            "Explain how we compared 6 modern architectures FAIRLY under the exact same split, resolution (640px), seed, and budget: YOLOv12n, YOLOv12s, YOLOv12m, YOLOv11s, YOLOv8s, and Transformer RT-DETR-l.\n"
            "Highlight three surprising scientific findings:\n"
            "1) YOLOv8s won the Pareto frontier (70.19% VAL mAP50, 73.01% F1, 36.3 FPS)!\n"
            "2) Ultra-light YOLOv12n (only 2.58M params / 5.27 MB!) beat YOLOv12s AND YOLOv12m (which overfit on 2,753 images!).\n"
            "3) RT-DETR-l (32.8M params) had high recall (87%) and top VAL mAP50-95 (40.64%), but ran 2.8x slower (12.8 FPS) and took 121 min/seed (hitting Kaggle's 12-hr limit!).",
        )
        if not is_fun:
            self.add_picture_fit(s8, FIGS["pareto"], 0.45, 1.32, 6.45, 5.60, frame=True, caption="Validation Accuracy vs. GPU Throughput Pareto Frontier (Bubble size = Parameters)")
            self.add_table(
                s8, 7.10, 1.32, 5.78, 3.25,
                ["Architecture", "Params", "FPS", "VAL mAP50", "mAP50-95", "VAL F1"],
                [
                    ["YOLOv12n (Edge)", "2.58M", "32.1", "67.78%", "38.21%", "70.05%"],
                    ["YOLOv12s (Base)", "9.25M", "33.1", "67.43%", "37.76%", "70.95%"],
                    ["YOLOv12m", "20.14M", "28.5", "61.85%", "34.64%", "66.76%"],
                    ["YOLOv11s", "9.43M", "40.6", "68.22%", "37.28%", "71.72%"],
                    ["YOLOv8s (Winner)", "11.14M", "36.3", "70.19%", "39.67%", "73.01%"],
                    ["RT-DETR-l (Trans.)", "32.81M", "12.8", "68.98%", "40.64%", "54.08%"],
                ],
                col_widths=[1.55, 0.78, 0.65, 1.00, 0.95, 0.85], font_size=10.0, highlight_rows={0, 4},
            )
            self.add_rect(s8, 7.10, 4.72, 5.78, 2.20, self.t["card_bg"], self.t["card_border"], rounded=True)
            self.add_bullets(
                s8, 7.25, 4.84, 5.48, 2.00,
                [
                    ("Pareto Champion (YOLOv8s):", "Best mAP50 (70.19%) & F1 (73.01%) at 36.3 FPS (2.8× faster than RT-DETR-l)."),
                    ("Capacity Overfitting:", "YOLOv12m (20.1M) overfit on 2,753 images (-5.6% below 12s), while compact YOLOv12n (2.58M) beat 12s!"),
                    ("Transformer Cost:", "RT-DETR-l needed 121 min/seed (3× slower) and suffered low precision (39.2%) at conf=0.25."),
                ],
                size=11.5, space_after=5,
            )
        else:
            self.add_picture_fit(s8, FIGS["pareto"], 0.45, 1.32, 6.20, 3.45, frame=True, caption="Accuracy vs. Speed Pareto Frontier on VAL (6 architectures)")
            self.add_table(
                s8, 0.45, 4.90, 6.20, 2.04,
                ["Model", "Size", "FPS", "VAL mAP50", "VAL F1", "Verdict"],
                [
                    ["YOLOv8s", "21.5 MB", "36.3", "70.19%", "73.01%", "CHAMPION"],
                    ["YOLOv12n", "5.3 MB", "32.1", "67.78%", "70.05%", "Tiny Beast"],
                    ["YOLOv11s", "18.3 MB", "40.6", "68.22%", "71.72%", "Speed Demon"],
                    ["RT-DETR-l", "63.2 MB", "12.8", "68.98%", "54.08%", "Timed Out!"],
                    ["YOLOv12m", "38.9 MB", "28.5", "61.85%", "66.76%", "Overfit"],
                ],
                col_widths=[1.12, 0.88, 0.65, 1.05, 0.90, 1.60], font_size=9.5, highlight_rows={0, 1},
            )
            self.add_picture_fit(s8, m5, 6.90, 1.32, 5.95, 4.45, frame=True, caption="True story from our Kaggle Part 1 run (121 min/seed!)")
            self.add_callout(s8, 6.90, 5.90, 5.95, 1.02, "Engineering Pivot:", "We mounted Part 1's 10 saved models directly into Part 2 (0 hrs wasted!) and ran 3-seed YOLOv8s in 75 min total!", accent=self.t["accent2"])

        # ==================================================================
        # SLIDE 9: FINAL FROZEN TEST RESULTS (SAIF)
        # ==================================================================
        s9 = self.new_content_slide(
            "8. Final Frozen Test Set Results (3 Seeds + WBF Ensemble)" if not is_fun else "8. The Moment of Truth: Frozen Test Set Glow-Up!",
            "SHA-256 test_lock.json verified 100% — frozen 591-image test split touched ONCE"
            if not is_fun else "From 3.33% 'tree trunk detector' to 69.83% leak-free South Asian hazard detection!",
            "SAIF",
            "SPEAKER: SAIF (2024-DS-21).\n"
            "Present the headline frozen TEST results (touched ONCE after verifying SHA-256 lock):\n"
            "- 3-seed YOLOv8s (42, 123, 2025): 66.25% ± 1.12% mAP@0.50, 33.51% ± 0.97% mAP@0.50:0.95, 70.87% ± 1.22% F1. Tight std (~1.1%) shows rock-solid reproducibility!\n"
            "- 1,000-resample bootstrap 95% CI on fixed seed 42: [63.67%, 72.39%] mAP@0.50.\n"
            "- Val-gated 3-seed WBF ensemble jumped another +3.58% to 69.83% mAP@0.50 and 36.47% mAP@0.50:0.95 (F1=72.87%)!\n"
            "- Head-to-head on frozen test: 3-seed YOLOv8s beat 3-seed RT-DETR-l (61.07%) by +5.18% at 2.8x higher FPS!",
        )
        if not is_fun:
            self.add_picture_fit(s9, FIGS["pr"], 0.45, 1.32, 5.65, 4.35, frame=True, caption="Per-class Precision-Recall curves on frozen test set (YOLOv8s, Seed 42)")
            self.add_callout(
                s9, 0.45, 5.80, 5.65, 1.15,
                "1,000-Bootstrap 95% CIs (Fixed Seed 42):",
                "mAP@0.50: [63.67%, 72.39%]  |  mAP@0.50:0.95: [32.39%, 37.89%]  |  F1: [69.07%, 75.46%]  (P=73.1%, R=71.4%).",
                accent=self.t["accent"],
            )
            self.add_table(
                s9, 6.32, 1.32, 6.55, 4.15,
                ["Model (Frozen Test, N=591)", "mAP@0.50", "mAP50-95", "F1", "T4 FPS"],
                [
                    ["v1 Baseline (Pakistani CPU)", "3.33% ± 1.75%", "1.65%", "4.47%", "—"],
                    ["M_yolo12n (5.27 MB Edge)", "63.09%", "32.05%", "69.52%", "32.1"],
                    ["M_yolo12s (Baseline)", "61.33%", "29.34%", "67.18%", "33.1"],
                    ["M_yolo12m (Overfit)", "57.04%", "27.09%", "63.69%", "28.5"],
                    ["M_yolo11s", "63.49%", "30.94%", "68.33%", "40.6"],
                    ["RT-DETR-l (3-Seed, @0.45)", "61.07% ± 2.25%", "31.90%", "65.92%", "12.8"],
                    ["FINAL YOLOv8s (3-Seed Mean)", "66.25% ± 1.12%", "33.51%", "70.87%", "36.3"],
                    ["FINAL YOLOv8s 3-Seed WBF", "69.83% (+3.6%)", "36.47%", "72.87%", "12.1"],
                ],
                col_widths=[2.50, 1.45, 0.95, 0.90, 0.75], font_size=9.5, highlight_rows={6, 7},
            )
            self.add_callout(
                s9, 6.32, 5.60, 6.55, 1.35,
                "CNN vs. Transformer Verdict:",
                "3-seed YOLOv8s outperformed 3-seed RT-DETR-l by +5.18% mAP@0.50 and +4.95% F1 at 2.8× higher FPS and 1/3 the model size (21.5 MB vs 63.2 MB). WBF ensembling lifted every single class simultaneously!",
                accent=self.t["accent2"],
            )
        else:
            self.add_picture_fit(s9, m6, 0.45, 1.32, 5.95, 4.45, frame=True, caption="Actual documented 20× accuracy glow-up from v1 to v2")
            self.add_callout(
                s9, 0.45, 5.90, 5.95, 1.02,
                "95% Bootstrap CI (1,000 Resamples, Seed 42):",
                "mAP@0.50 [63.67%, 72.39%]  |  F1 [69.07%, 75.46%] — zero lucky-seed cherry-picking!",
                accent=self.t["accent2"],
            )
            self.add_picture_fit(s9, FIGS["pr"], 6.62, 1.32, 6.25, 3.15, frame=True, caption="Frozen Test Precision-Recall Curves (YOLOv8s, Seed 42)")
            self.add_table(
                s9, 6.62, 4.60, 6.25, 2.32,
                ["Frozen Test Model", "mAP@0.50", "mAP50-95", "F1", "FPS"],
                [
                    ["v1 Old Baseline", "3.33%", "1.65%", "4.47%", "—"],
                    ["YOLOv12n (5.3 MB)", "63.09%", "32.05%", "69.52%", "32.1"],
                    ["RT-DETR-l (3-Seed)", "61.07% ± 2.25%", "31.90%", "65.92%", "12.8"],
                    ["FINAL YOLOv8s (3-Seed)", "66.25% ± 1.12%", "33.51%", "70.87%", "36.3"],
                    ["FINAL 3-Seed WBF", "69.83%", "36.47%", "72.87%", "12.1"],
                ],
                col_widths=[2.15, 1.45, 0.95, 0.90, 0.80], font_size=9.5, highlight_rows={3, 4},
            )

        # ==================================================================
        # SLIDE 10: PER-CLASS PERFORMANCE & 3-LEVEL SEVERITY (OMER)
        # ==================================================================
        s10 = self.new_content_slide(
            "9. Per-Class Breakdown & 3-Level Pothole Severity (Gap 4)" if not is_fun else "9. Class Report Card: Speed-Breakers Can't Hide (96.5%!)",
            "Frozen test confusion matrix, per-class 3-seed stability, and mild / moderate / severe pothole evaluation"
            if not is_fun else "Easy A+ for speed-breakers, solid B for severe potholes & unpaved roads, tough quiz for tiny potholes",
            "OMER",
            "SPEAKER: OMER (2024-DS-51).\n"
            "Walk the teacher through the per-class frozen test table and confusion matrix:\n"
            "- speed_breaker: 96.54% AP50 (97.17% WBF, 94.1% F1) — near-ceiling accuracy!\n"
            "- unpaved_road: 71.50% AP50 (76.86% WBF)\n"
            "- severe_pothole: 63.68% AP50 (67.40% WBF)\n"
            "- pothole (smaller): 33.27% AP50 (37.89% WBF) — our hardest class because there are only 261 train boxes and 15% get promoted/predicted as severe_pothole.\n"
            "Also show the 3-level severity matrix on the bottom right (268 severe vs 65 moderate vs 3 mild boxes in test).",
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
            "Severity Skew Insight:" if not is_fun else "INTERACTIVE QUESTION:",
            "Dataset heavily skews toward large cavities (268 severe vs 65 moderate vs only 3 mild test boxes). Combining our A4 minority oversampling (+3.6% pothole AP) with YOLOv8s is the cleanest next win."
            if not is_fun else "Guess why speed_breaker hit 96.5% while small pothole got 33.3%? Speed-breakers span the whole road horizontally; small potholes only have 261 training examples and look like shadows!",
            accent=self.t["accent"],
        )

        # ==================================================================
        # SLIDE 11: GAP 3 — DATA-EFFICIENCY LEARNING CURVE (SAIF)
        # ==================================================================
        s11 = self.new_content_slide(
            "10. Research Contribution #3: Data-Efficiency Learning Curve" if not is_fun else "10. Does More Data Actually Help? (10% → 100% Proof)",
            "Nested cluster-grouped training subsets (10%, 25%, 50%, 100%) evaluated on frozen test"
            if not is_fun else "Spoiler: More clean data beats 500 midnight hyperparameter tweaks every single time",
            "SAIF",
            "SPEAKER: SAIF (2024-DS-21).\n"
            "Explain WHY we ran the data-efficiency curve: In applied ML research, teachers want to know whether your model has already plateaued or if collecting more data is worthwhile.\n"
            "We trained YOLOv12s (seed 42) on 10% (208 imgs), 25% (503), 50% (1,226), and 100% (2,753) of leak-free train clusters.\n"
            "Look at the curve: smooth monotonic climb from 34.18% -> 45.31% -> 53.32% -> 61.33%. Even doubling from 50% to 100% still gained +8.01% mAP@0.50 — zero saturation yet!",
        )
        self.add_picture_fit(s11, FIGS["de"], 0.45, 1.32, 7.15, 5.60, frame=True, caption="Gap 3: Non-saturating log-linear scaling from 208 to 2,753 leak-free training images")
        self.add_table(
            s11, 7.82, 1.32, 5.05, 2.35,
            ["Train %", "Train Imgs", "Test mAP50", "mAP50-95", "Test F1"],
            [
                ["10%", "208", "34.18%", "11.87%", "40.74%"],
                ["25%", "503", "45.31%", "18.14%", "55.57%"],
                ["50%", "1,226", "53.32%", "23.63%", "60.69%"],
                ["100%", "2,753", "61.33%", "29.34%", "67.18%"],
            ],
            col_widths=[0.85, 1.00, 1.10, 1.10, 1.00], font_size=10.5, highlight_rows={3},
        )
        self.add_rect(s11, 7.82, 3.85, 5.05, 3.07, self.t["card_bg"], self.t["card_border"], rounded=True)
        self.add_text(s11, 8.02, 3.98, 4.65, 0.34, "Key Scaling Takeaways", size=14.5, bold=True, color=self.t["primary"])
        self.add_bullets(
            s11, 8.02, 4.38, 4.65, 2.45,
            [
                ("Not Yet Saturated:", "Doubling data from 50% (1,226) to 100% (2,753) STILL gave +8.01% mAP@0.50 and +5.71% mAP@0.50:0.95!"),
                ("Explains v1 Failure:", "v1 had only 59 noisy positives — below even our 10% (208 clean images) curve point (34.2%)."),
                ("Actionable ROI:", "Collecting 2,000 more diverse night/pothole frames will out-gain any exotic backbone swap."),
            ],
            size=12.0, space_after=6,
        )

        # ==================================================================
        # SLIDE 12: EXPLAINABILITY (GRAD-CAM) & PER-CONDITION SLICES (OMER)
        # ==================================================================
        s12 = self.new_content_slide(
            "11. Multi-Scale Grad-CAM Explainability & Per-Condition Slices" if not is_fun else "11. Inside the AI's Brain: Grad-CAM & Tough Weather Test",
            "Verifying physical hazard focus (P3/P4/P5 FPN) and stress-testing lighting, shadow, and crowd density"
            if not is_fun else "Making sure the AI is actually looking at the pothole — and NOT memorizing the sky again!",
            "OMER",
            "SPEAKER: OMER (2024-DS-51).\n"
            "Teachers love Grad-CAM because it proves the model isn't cheating with background shortcuts!\n"
            "Left: We hooked all 3 FPN scales (P3, P4, P5) into YOLOv8s's Detect head. Look how tight the red/yellow heatmaps are right inside the pothole craters, painted speed-breakers, and rough gravel — ignoring cars and sky!\n"
            "Right: Per-condition breakdown shows our honest stress-test weaknesses: dense_multi_damage (>=3 hazards in 1 frame) drops to 40.99% mAP50 (45.3% recall), high_shadow drops to 52.47%, and low_light drops to 57.01%.",
        )
        self.add_picture_fit(s12, FIGS["gradcam"], 0.45, 1.32, 6.75, 4.45, frame=True, caption="Multi-Scale FPN (P3/P4/P5) Grad-CAM on Frozen Test Detections (YOLOv8s Seed 42)")
        self.add_picture_fit(s12, FIGS["cond"], 7.42, 1.32, 5.45, 3.25, frame=True, caption="Performance across 7 environmental & scene slices")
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
            "Stress-Test Findings:" if not is_fun else "Brain Scan Verdict:",
            "Heatmaps lock onto true road textures! Hardest slices: dense_multi_damage (40.99% mAP, crowded NMS suppression), high_shadow (52.47%), and low_light (57.01%).",
            accent=self.t["accent2"],
        )

        # ==================================================================
        # SLIDE 13: QUALITATIVE FAILURE ANALYSIS — FP & FN GALLERIES (SAIF)
        # ==================================================================
        s13 = self.new_content_slide(
            "12. Qualitative Failure Analysis: False Positives & Missed Hazards" if not is_fun else "12. AI vs. Human Annotator: When Both Have a Point!",
            "Visual audit of top-confidence FPs and largest missed FNs on the frozen test set"
            if not is_fun else "Inspecting our worst 'mistakes' reveals some hilarious label-boundary debates",
            "SAIF",
            "SPEAKER: SAIF (2024-DS-21).\n"
            "Show BOTH failure galleries honestly (Green = Ground Truth, Red = Model Prediction).\n"
            "Point out the cool qualitative insight: Look at ind_01148 & ind_00952 (FP) and ind_00329 (FN) — the red predicted box overlaps the green GT box by >90%! They were only marked 'wrong' because of severe_pothole vs unpaved_road class ambiguity on totally destroyed gravel tracks!\n"
            "Also point out merged double speed-breakers (ind_01157) and inner-crater vs wide-perimeter boxes (ind_00505).",
        )
        self.add_picture_fit(s13, FIGS["fp"], 0.45, 1.32, 6.10, 3.85, frame=True, caption="Top False Positives (Green=GT, Red=Pred) — notice >90% overlap on ind_01148 & ind_00952!")
        self.add_picture_fit(s13, FIGS["fn"], 6.78, 1.32, 6.10, 3.85, frame=True, caption="Top Missed False Negatives (Green=Missed GT, Red=Pred) — class boundary ambiguity on ind_00329!")

        modes = [
            ("1. Class Boundary Overlap", "On totally eroded gravel roads (ind_01148, ind_00329), YOLOv8s localizes >90% IoU accurately but swaps severe_pothole ↔ unpaved_road.", self.t["danger"]),
            ("2. Merged Adjacent Hazards", "Consecutive double speed-breakers (ind_01157) are occasionally enclosed in one combined bounding box instead of two.", self.t["warn"]),
            ("3. Tight vs. Wide Box Extent", "Model boxes the deep inner crater while human GT spans the wider cracked perimeter (ind_00505, IoU ~0.40 < 0.50).", self.t["accent"]),
        ]
        for idx, (mt, md, mc) in enumerate(modes):
            mx = 0.45 + idx * 4.22
            self.add_rect(s13, mx, 5.34, 4.00, 1.60, self.t["card_bg"], self.t["card_border"], rounded=True)
            self.add_rect(s13, mx, 5.34, 4.00, 0.08, mc, None, rounded=False)
            self.add_text(s13, mx + 0.12, 5.48, 3.76, 0.30, mt, size=12.5, bold=True, color=mc)
            self.add_text(s13, mx + 0.12, 5.80, 3.76, 1.08, md, size=10.8, color=self.t["text"])

        # ==================================================================
        # SLIDE 14: MULTI-HARDWARE DEPLOYMENT BENCHMARKS (OMER)
        # ==================================================================
        s14 = self.new_content_slide(
            "13. On-Device & Cloud Deployment Benchmarks (Gap 5)" if not is_fun else "13. Can It Run Without Melting Your Laptop? (GPU vs. CPU!)",
            "Batch-1 latency, FPS, disk size, and peak RAM across Kaggle T4 GPU & local Intel i7-1355U CPU"
            if not is_fun else "Spoiler: YOLOv12n runs at 6.3 FPS on a normal laptop — and ONNX uses just 143.8 MB RAM!",
            "OMER",
            "SPEAKER: OMER (2024-DS-51).\n"
            "Explain HOW we bridged research to deployment: exported both our best YOLOv8s (21.5 MB) and lightweight YOLOv12n (5.3 MB) to ONNX (opset 12) and NCNN (ARM mobile format), and measured real batch-1 latency, FPS, and RAM on BOTH Kaggle T4 GPU and our actual Windows Intel i7-1355U laptop CPU!\n"
            "Highlight the practical engineering recommendation:\n"
            "- GPU / Jetson ADAS: YOLOv8s at 31.3 FPS (real-time 30+ FPS!).\n"
            "- CPU-only laptop / low-RAM edge: YOLOv12n at 6.32 FPS PyTorch or 4.79 FPS ONNX using only 143.8 MB RAM (1 check every 0.2 sec = every 3.3 meters at 60 km/h!).",
        )
        self.add_picture_fit(s14, FIGS["deploy"], 0.45, 1.32, 6.25, 4.30, frame=True, caption="Throughput (FPS, batch=1) across Kaggle T4 GPU and local Intel i7-1355U CPU")
        self.add_table(
            s14, 6.92, 1.32, 5.95, 3.90,
            ["Model", "Runtime / Host", "Size", "ms", "FPS", "RAM"],
            [
                ["YOLOv8s", "PyTorch (T4 GPU)", "21.5 MB", "32.0", "31.3", "4.5 GB"],
                ["YOLOv12n", "PyTorch (T4 GPU)", "5.3 MB", "30.5", "32.8", "4.8 GB"],
                ["YOLOv8s", "PyTorch (i7 CPU)", "21.5 MB", "263.7", "3.8", "337 MB"],
                ["YOLOv8s", "ONNX (i7 CPU)", "42.7 MB", "310.5", "3.2", "329 MB"],
                ["YOLOv12n", "PyTorch (i7 CPU)", "5.3 MB", "158.3", "6.3", "375 MB"],
                ["YOLOv12n", "ONNX (i7 CPU)", "10.1 MB", "208.6", "4.8", "143.8 MB"],
                ["v8s / 12n", "NCNN ARM Export", "42.6 / 10 MB", "Edge", "Ready", "Mobile"],
            ],
            col_widths=[1.05, 1.65, 0.95, 0.72, 0.68, 0.90], font_size=9.5, highlight_rows={0, 4, 5},
        )
        self.add_callout(
            s14, 0.45, 5.78, 12.42, 1.14,
            "Real-World Deployment Takeaway:" if not is_fun else "No Fire Extinguisher Required:",
            "On GPU, both models run >31 FPS (full real-time video). On a standard CPU laptop, YOLOv12n (5.3 MB) achieves 6.32 FPS PyTorch / 4.79 FPS ONNX using only 143.8 MB RAM — alerting drivers every 0.2s (~3.3 m at 60 km/h) while keeping 63.09% mAP@0.50!",
            accent=self.t["accent2"],
        )

        # ==================================================================
        # SLIDE 15: LIMITATIONS, FUTURE WORK & CONCLUSION (BOTH)
        # ==================================================================
        s15 = self.new_content_slide(
            "14. Limitations, Future Work & Conclusion" if not is_fun else "14. Honest Limitations, What's Next & Q&A!",
            "Transparent threats to validity, failure-backed engineering roadmap, and project summary"
            if not is_fun else "Ask us anything — except why v1 thought a Lahore pine tree was a pothole!",
            "BOTH",
            "SPEAKERS: BOTH (Saif covers Limitations, Omer covers Future Work & Conclusion).\n"
            "Saif: Be completely transparent about our 4 limitations — Kaggle 'Unknown' license (academic use only), dropped asphalt crack class in v2, need for human-verified Pakistani zero-shot field test, and crowded/low-light drop-offs.\n"
            "Omer: Present our 4 failure-backed next steps (combine A4 balancing + YOLOv8s + ByteTrack, add night/shadow clips, merge CC-BY-4.0 rdd_India cracks for a unified 5-class South Asian detector, and INT8 Android Snapdragon benchmarking). Thank the teacher and open the floor for questions!",
        )
        # Left card: Honest Limitations
        self.add_rect(s15, 0.45, 1.32, 6.05, 4.10, self.t["card_bg"], self.t["card_border"], rounded=True)
        self.add_rect(s15, 0.45, 1.32, 6.05, 0.09, self.t["danger"], None, rounded=False)
        self.add_text(s15, 0.65, 1.50, 5.65, 0.36, "Honest Limitations & Threats to Validity (Saif)", size=15, bold=True, color=self.t["danger"])
        self.add_bullets(
            s15, 0.65, 1.94, 5.65, 3.35,
            [
                ("License Disclosure:", "mitangshu11/indian-roads-dataset lists 'Unknown' license on Kaggle -> restricted strictly to non-commercial UET academic research."),
                ("Dropped crack Class:", "Switching to mitangshu11 jumped accuracy 20× and added speed-breakers, but omitted D00/D10/D20 asphalt cracks."),
                ("Cross-Border Verification:", "Zero-shot evaluation on a human-verified Pakistani dashcam test set is still required before domestic field deployment."),
                ("Hard-Scene Bottlenecks:", "Crowded scenes (dense_multi_damage 41.0%), heavy shadows (52.5%), low-light (57.0%), and raw upstream privacy blurring."),
            ],
            size=12.0, space_after=7,
        )
        # Right card: Failure-Backed Future Work
        self.add_rect(s15, 6.82, 1.32, 6.05, 4.10, self.t["card_bg"], self.t["card_border"], rounded=True)
        self.add_rect(s15, 6.82, 1.32, 6.05, 0.09, self.t["accent2"], None, rounded=False)
        self.add_text(s15, 7.02, 1.50, 5.65, 0.36, "Failure-Backed Future Roadmap (Omer)", size=15, bold=True, color=self.t["accent2"])
        self.add_bullets(
            s15, 7.02, 1.94, 5.65, 3.35,
            [
                ("Fix Crowded Recall (45.3%):", "Pair A4 class-balanced YOLOv8s with Soft-NMS/DIoU-NMS and ByteTrack temporal multi-frame tracking."),
                ("Unified 5-Class Detector:", "Merge our downloaded CC-BY-4.0 rdd_India cracks + hazard labels using class-masked loss -> all 5 classes in 1 model!"),
                ("Night & Glare Robustness:", "Collect nighttime South Asian dashcam clips + physics-based shadow/glare augmentation."),
                ("Smartphone & GPS Mapping:", "Benchmark INT8 NCNN/TFLite on Android Snapdragon + plot live Lahore/Pakistan GPS hazard heatmaps."),
            ],
            size=12.0, space_after=7,
        )
        # Bottom thank-you / summary banner
        self.add_rect(s15, 0.45, 5.62, 12.42, 1.32, self.t["cover_bg"], self.t["accent"], border_pt=1.5, rounded=True)
        self.add_text(
            s15, 0.65, 5.74, 12.02, 0.42,
            "Thank You!  Questions & Discussion" if not is_fun else "Thank You!  Questions, Roasts & Feedback Welcome!",
            size=20, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF), align=PP_ALIGN.CENTER,
        )
        self.add_text(
            s15, 0.65, 6.20, 12.02, 0.30,
            "Muhammad Omer Ansar (2024-DS-51)  •  Saif ur Rehman (2024-DS-21)  •  BS Data Science, UET Lahore",
            size=11.5, bold=True, color=RGBColor(0xE2, 0xE8, 0xF0), align=PP_ALIGN.CENTER,
        )
        self.add_text(
            s15, 0.65, 6.50, 12.02, 0.30,
            "Key Results: 66.25% ± 1.12% (3-Seed YOLOv8s)  |  69.83% (WBF)  |  +9.73% Leakage Proof  |  6.3 FPS Laptop CPU",
            size=11.0, color=RGBColor(0xCB, 0xD5, 0xE1), align=PP_ALIGN.CENTER,
        )

        # Save PPTX
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(out_path))
        print(f"[OK] Saved {out_path} ({out_path.stat().st_size / (1024**2):.2f} MB, {self.slide_num} slides)")


def main() -> None:
    pro_path = PRES_DIR / "South_Asian_Road_Hazard_Detection_Professional.pptx"
    fun_path = PRES_DIR / "South_Asian_Road_Hazard_Detection_Funny_Interactive.pptx"
    DeckBuilder("pro").build(pro_path)
    DeckBuilder("fun").build(fun_path)


if __name__ == "__main__":
    main()
