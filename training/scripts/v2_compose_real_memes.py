"""
v2_compose_real_memes.py
Composes 11 authentic, natural-looking real-world memes from the downloaded
Imgflip/Memegen blank templates in presentations/real_memes/raw/ using genuine
Windows Impact & Segoe UI/Arial Bold meme typography (ZERO AI-generated art).
Saves final memes into presentations/real_memes/composed/.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "presentations" / "real_memes" / "raw"
OUT_DIR = ROOT / "presentations" / "real_memes" / "composed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_IMPACT = r"C:\Windows\Fonts\impact.ttf"
FONT_ARIAL_BOLD = r"C:\Windows\Fonts\arialbd.ttf"
FONT_SEGOE_BOLD = r"C:\Windows\Fonts\segoeuib.ttf"


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def draw_outlined_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill=(255, 255, 255),
    stroke_fill=(0, 0, 0),
    stroke_width: int = 3,
    anchor: str = "mm",
    align: str = "center",
) -> None:
    draw.multiline_text(
        xy,
        text,
        font=font,
        fill=fill,
        stroke_width=stroke_width,
        stroke_fill=stroke_fill,
        anchor=anchor,
        align=align,
        spacing=4,
    )


def add_twitter_header(im: Image.Image, caption: str, font_size: int | None = None, wrap_chars: int = 44) -> Image.Image:
    """Adds the classic authentic white-bar caption on top of a real meme photo."""
    W, H = im.size
    fs = font_size or max(20, int(W * 0.046))
    font = load_font(FONT_SEGOE_BOLD, fs)
    lines = textwrap.wrap(caption, width=wrap_chars)
    wrapped = "\n".join(lines)
    tmp = ImageDraw.Draw(im)
    bbox = tmp.multiline_textbbox((0, 0), wrapped, font=font, spacing=6)
    th = bbox[3] - bbox[1]
    pad_y = max(16, int(fs * 0.65))
    bar_h = th + 2 * pad_y

    canvas = Image.new("RGB", (W, H + bar_h), (255, 255, 255))
    canvas.paste(im.convert("RGB"), (0, bar_h))
    d = ImageDraw.Draw(canvas)
    d.multiline_text(
        (int(W * 0.04), pad_y),
        wrapped,
        font=font,
        fill=(15, 20, 25),
        spacing=6,
    )
    return canvas


def draw_centered_in_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font_path: str,
    max_size: int,
    fill=(20, 20, 20),
    stroke_width: int = 0,
    stroke_fill=(0, 0, 0),
) -> None:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    for sz in range(max_size, 12, -2):
        font = load_font(font_path, sz)
        bb = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=6)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        if tw <= bw * 0.94 and th <= bh * 0.92:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            draw.multiline_text(
                (cx, cy), text, font=font, fill=fill,
                stroke_width=stroke_width, stroke_fill=stroke_fill,
                anchor="mm", align="center", spacing=6,
            )
            return
    font = load_font(font_path, 14)
    draw.multiline_text(((x1 + x2) / 2, (y1 + y2) / 2), text, font=font, fill=fill, anchor="mm", align="center")


def build_all() -> None:
    # 1) UNO Draw 25 — Unmarked Lahore speed-breakers
    im = Image.open(RAW_DIR / "15_uno_draw_25.jpg").convert("RGB")
    im = im.resize((900, int(900 * im.height / im.width)), Image.Resampling.LANCZOS)
    W, H = im.size
    d = ImageDraw.Draw(im)
    # Blank oval area of UNO card (left half, upper oval)
    draw_centered_in_box(
        d, (int(W * 0.10), int(H * 0.30), int(W * 0.44), int(H * 0.51)),
        "Paint the\nspeed-breaker\nyellow",
        FONT_ARIAL_BOLD, 34, fill=(20, 20, 20),
    )
    # Label over the guy holding 25 cards (right half bottom/top)
    draw_outlined_text(
        d, (W * 0.74, H * 0.84), "South Asian\nRoads Dept.",
        load_font(FONT_IMPACT, 40), stroke_width=4,
    )
    im = add_twitter_header(im, "Trying to survive a morning commute without launching your car into orbit:", font_size=32, wrap_chars=44)
    im.save(OUT_DIR / "01_uno_speedbreaker.jpg", quality=93)

    # 2) Is This a Pigeon — v1 Model boxing tree trunks / mirrors
    im = Image.open(RAW_DIR / "03_is_this_a_pigeon.jpg").convert("RGB")
    im = im.resize((1000, int(1000 * im.height / im.width)), Image.Resampling.LANCZOS)
    W, H = im.size
    d = ImageDraw.Draw(im)
    draw_outlined_text(d, (W * 0.25, H * 0.77), "v1 Model\n(3.33% mAP)", load_font(FONT_IMPACT, 46), stroke_width=4)
    draw_outlined_text(d, (W * 0.81, H * 0.36), "A pine tree /\nbike mirror", load_font(FONT_IMPACT, 42), stroke_width=4)
    draw_outlined_text(d, (W * 0.50, H * 0.93), "IS THIS A POTHOLE?", load_font(FONT_IMPACT, 54), stroke_width=5)
    im.save(OUT_DIR / "02_pigeon_v1_tree.jpg", quality=93)

    # 3) This Is Fine — Laptop CPU 18 hrs/epoch for 3.33% mAP
    im = Image.open(RAW_DIR / "02_this_is_fine.jpg").convert("RGB")
    im = im.resize((1000, int(1000 * im.height / im.width)), Image.Resampling.LANCZOS)
    im = add_twitter_header(
        im,
        "Me watching my Intel i7 laptop CPU take 18 hrs/epoch at 640px just to score 3.33% mAP in v1:",
        font_size=34, wrap_chars=46,
    )
    im.save(OUT_DIR / "03_this_is_fine_cpu.jpg", quality=93)

    # 4) Drake Hotline Bling — Reject Fake 71% Random Split / Approve Honest 69.8% WBF
    im = Image.open(RAW_DIR / "04_drake.jpg").convert("RGB")
    im = im.resize((960, 960), Image.Resampling.LANCZOS)
    W, H = im.size
    d = ImageDraw.Draw(im)
    draw_centered_in_box(
        d, (int(W * 0.52), int(H * 0.05), int(W * 0.97), int(H * 0.45)),
        "Naive random split\n(Fake 71.1% mAP,\n56% leaked frames)",
        FONT_SEGOE_BOLD, 42, fill=(20, 20, 20),
    )
    draw_centered_in_box(
        d, (int(W * 0.52), int(H * 0.55), int(W * 0.97), int(H * 0.95)),
        "64-bit pHash clustering\n+ SHA-256 test lock\n(Honest 69.8% WBF)",
        FONT_SEGOE_BOLD, 42, fill=(20, 20, 20),
    )
    im.save(OUT_DIR / "04_drake_leakfree.jpg", quality=93)

    # 5) Spider-Man Pointing — 56.18% Leaked Train/Test frames
    im = Image.open(RAW_DIR / "05_spiderman_pointing.jpg").convert("RGB")
    im = im.resize((1000, int(1000 * im.height / im.width)), Image.Resampling.LANCZOS)
    W, H = im.size
    d = ImageDraw.Draw(im)
    draw_outlined_text(d, (W * 0.27, H * 0.65), "TRAIN SET", load_font(FONT_IMPACT, 44), stroke_width=4)
    draw_outlined_text(d, (W * 0.74, H * 0.65), "TEST SET", load_font(FONT_IMPACT, 44), stroke_width=4)
    draw_outlined_text(d, (W * 0.50, H * 0.90), "WAIT... I'VE SEEN THIS POTHOLE BEFORE!", load_font(FONT_IMPACT, 42), stroke_width=4)
    im = add_twitter_header(
        im,
        "Using train_test_split() on road video frames (56.18% leaked -> fake +9.73% mAP):",
        font_size=33, wrap_chars=48,
    )
    im.save(OUT_DIR / "05_spiderman_leakage.jpg", quality=93)

    # 6) Hide the Pain Harold — The ONE Path.resolve() symlink bug
    im = Image.open(RAW_DIR / "06_hide_the_pain_harold.jpg").convert("RGB")
    im = im.resize((820, int(820 * im.height / im.width)), Image.Resampling.LANCZOS)
    im = add_twitter_header(
        im,
        "Smiling through debugging when ONE Path.resolve() line silently loaded raw 3-class labels and dropped A4 from 68.7% to 11.8%:",
        font_size=30, wrap_chars=42,
    )
    im.save(OUT_DIR / "06_harold_symlink_bug.jpg", quality=93)

    # 7) Distracted Boyfriend — YOLOv8s vs RT-DETR-l
    im = Image.open(RAW_DIR / "07_distracted_boyfriend.jpg").convert("RGB")
    im = im.resize((1050, int(1050 * im.height / im.width)), Image.Resampling.LANCZOS)
    W, H = im.size
    d = ImageDraw.Draw(im)
    draw_outlined_text(d, (W * 0.25, H * 0.76), "YOLOv8s\n(21 MB | 36 FPS\n69.8% WBF)", load_font(FONT_IMPACT, 36), stroke_width=4)
    draw_outlined_text(d, (W * 0.59, H * 0.60), "Our ML\nPipeline", load_font(FONT_IMPACT, 36), stroke_width=4)
    draw_outlined_text(d, (W * 0.85, H * 0.76), "RT-DETR-l\n(121 min/seed,\n12-hr timeout)", load_font(FONT_IMPACT, 32), stroke_width=4)
    im.save(OUT_DIR / "07_distracted_yolov8s.jpg", quality=93)

    # 8) Buff Doge vs Cheems — v2 Glow-Up vs v1
    im = Image.open(RAW_DIR / "08_buff_doge_cheems.png").convert("RGB")
    im = im.resize((1040, int(1040 * im.height / im.width)), Image.Resampling.LANCZOS)
    W, H = im.size
    d = ImageDraw.Draw(im)
    draw_centered_in_box(d, (int(W * 0.02), int(H * 0.01), int(W * 0.48), int(H * 0.13)), "v2 YOLOv8s + WBF", FONT_SEGOE_BOLD, 38, fill=(15, 23, 42))
    draw_centered_in_box(d, (int(W * 0.54), int(H * 0.08), int(W * 0.98), int(H * 0.22)), "v1 Model", FONT_SEGOE_BOLD, 38, fill=(15, 23, 42))
    draw_centered_in_box(
        d, (int(W * 0.02), int(H * 0.73), int(W * 0.50), int(H * 0.98)),
        "69.83% mAP | 97.2% speed-breaker\n3 seeds + 1,000-bootstrap CIs\n6.3 FPS on a normal laptop CPU",
        FONT_SEGOE_BOLD, 26, fill=(15, 23, 42),
    )
    draw_centered_in_box(
        d, (int(W * 0.52), int(H * 0.74), int(W * 0.98), int(H * 0.98)),
        "3.33% mAP\npls don't show me shadows\ni think that mirror is a pothole",
        FONT_SEGOE_BOLD, 26, fill=(71, 85, 105),
    )
    im.save(OUT_DIR / "08_doge_v1_vs_v2.jpg", quality=93)

    # 9) Stonks — Data Efficiency 10% -> 100% (crop bottom 24px watermark + add STONKS)
    im = Image.open(RAW_DIR / "14_stonks.jpg").convert("RGB")
    im = im.crop((0, 0, im.width, im.height - 26))
    im = im.resize((920, int(920 * im.height / im.width)), Image.Resampling.LANCZOS)
    W, H = im.size
    d = ImageDraw.Draw(im)
    draw_outlined_text(d, (W * 0.77, H * 0.87), "STONKS", load_font(FONT_IMPACT, 54), stroke_width=4)
    im = add_twitter_header(
        im,
        "Doubling clean training data from 50% (1,226 imgs) to 100% (2,753 imgs) gives +8.01% mAP without touching a single hyperparameter:",
        font_size=31, wrap_chars=46,
    )
    im.save(OUT_DIR / "09_stonks_data_eff.jpg", quality=93)

    # 12) Surprised Pikachu — SAHI 2x2 slicing giant unpaved roads (uses built-in top white bar!)
    im = Image.open(RAW_DIR / "12_surprised_pikachu.jpg").convert("RGB")
    im = im.resize((900, 900), Image.Resampling.LANCZOS)
    W, H = im.size
    d = ImageDraw.Draw(im)
    draw_centered_in_box(
        d, (int(W * 0.04), int(H * 0.03), int(W * 0.96), int(H * 0.37)),
        "Us: Uses SAHI 2x2 tiling on an unpaved\nroad covering 25% of the screen.\n\nRecall: Drops from 71.8% to 28.3%.\n\nUs:",
        FONT_SEGOE_BOLD, 38, fill=(15, 20, 25),
    )
    im.save(OUT_DIR / "12_pikachu_sahi.jpg", quality=93)

    # 10) Woman Yelling at Cat — FP/FN Gallery (unpaved_road vs severe_pothole)
    im = Image.open(RAW_DIR / "10_woman_yelling_cat.jpg").convert("RGB")
    im = im.resize((1020, int(1020 * im.height / im.width)), Image.Resampling.LANCZOS)
    W, H = im.size
    d = ImageDraw.Draw(im)
    # Template already has a crisp white bar across top 0..22%
    draw_centered_in_box(
        d, (int(W * 0.02), int(H * 0.02), int(W * 0.48), int(H * 0.21)),
        "GT Annotator:\n\"That's clearly unpaved_road!\"",
        FONT_SEGOE_BOLD, 30, fill=(15, 20, 25),
    )
    draw_centered_in_box(
        d, (int(W * 0.52), int(H * 0.02), int(W * 0.98), int(H * 0.21)),
        "YOLOv8s (92% IoU):\n\"severe_pothole.\"",
        FONT_SEGOE_BOLD, 30, fill=(15, 20, 25),
    )
    im.save(OUT_DIR / "10_cat_unpaved_vs_pothole.jpg", quality=93)

    # 11) Roll Safe — Edge CPU Deployment (143.8 MB RAM in ONNX)
    im = Image.open(RAW_DIR / "13_roll_safe.jpg").convert("RGB")
    im = im.resize((960, int(960 * im.height / im.width)), Image.Resampling.LANCZOS)
    W, H = im.size
    d = ImageDraw.Draw(im)
    draw_outlined_text(d, (W * 0.50, H * 0.12), "YOUR LAPTOP FAN CAN'T TAKE OFF", load_font(FONT_IMPACT, 44), stroke_width=4)
    draw_outlined_text(d, (W * 0.50, H * 0.84), "IF YOLOv12n ONNX ONLY USES\n143.8 MB RAM AT 4.8 FPS", load_font(FONT_IMPACT, 42), stroke_width=4)
    im.save(OUT_DIR / "11_rollsafe_onnx_ram.jpg", quality=93)

    print(f"[OK] Composed 11 authentic real-world memes in {OUT_DIR}")


if __name__ == "__main__":
    build_all()
