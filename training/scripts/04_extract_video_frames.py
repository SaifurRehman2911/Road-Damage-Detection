"""
04_extract_video_frames.py
Extracts frames at a fixed interval (default: 1 frame per second) from any
local Pakistani dashcam videos placed in data/raw_videos/ (.mp4, .mov, .avi, .mkv).
Records each frame's video_id and provenance in data/sources.csv so that
all frames from a video stay in the same train/val/test split.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import cv2

from utils_io import (
    append_sources_rows,
    load_config,
    load_existing_sources,
    make_image_id,
    utc_now_iso,
)

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract frames from local Pakistani dashcam videos at fixed FPS.")
    parser.add_argument("--interval-sec", type=float, default=1.0, help="Seconds between extracted frames (default 1.0 = 1 fps).")
    parser.add_argument("--max-frames-per-video", type=int, default=300, help="Safety cap per video.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(project_root)
    videos_dir = project_root / cfg["paths"]["raw_videos_dir"]
    out_root = project_root / cfg["paths"]["raw_dir"] / "video_frames"
    out_root.mkdir(parents=True, exist_ok=True)
    sources_csv = project_root / cfg["paths"]["sources_csv"]

    videos = [p for p in videos_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    if not videos:
        print(f"[VideoFrames] No local videos found in {videos_dir}. (Supported: {sorted(VIDEO_EXTS)})")
        return 0

    existing = load_existing_sources(sources_csv)
    total_extracted = 0

    for vpath in sorted(videos):
        vid_id = f"vid_{vpath.stem}"
        city = vpath.parent.name if vpath.parent != videos_dir else "Pakistan_Dashcam"
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            print(f"  [WARN] Could not open video: {vpath}")
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps * args.interval_sec)))
        vid_out = out_root / vpath.stem
        vid_out.mkdir(parents=True, exist_ok=True)

        frame_idx = 0
        saved_here = 0
        rows = []
        while saved_here < args.max_frames_per_video:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                img_id = make_image_id("dashcam", f"{vpath.stem}_f{frame_idx:06d}")
                if img_id not in existing:
                    out_file = vid_out / f"{img_id}.jpg"
                    cv2.imwrite(str(out_file), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    h, w = frame.shape[:2]
                    rows.append(
                        {
                            "image_id": img_id,
                            "local_path": out_file.relative_to(project_root).as_posix(),
                            "source_url": f"local_video://{vpath.name}#frame={frame_idx}",
                            "site": "local_dashcam_video",
                            "licence": "User-supplied research video",
                            "date_fetched": utc_now_iso(),
                            "city": city,
                            "video_id": vid_id,
                            "road_type": "urban_street",
                            "lighting": "",
                            "weather": "",
                            "orig_width": w,
                            "orig_height": h,
                            "status": "raw",
                            "reject_reason": "",
                            "phash": "",
                            "dup_group_id": "",
                            "split": "",
                        }
                    )
                    saved_here += 1
            frame_idx += 1
        cap.release()
        append_sources_rows(sources_csv, rows)
        total_extracted += saved_here
        print(f"  [VideoFrames] {vpath.name}: fps={fps:.1f}, step={step} -> extracted {saved_here} frames")

    print(f"[VideoFrames] Total frames extracted: {total_extracted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
