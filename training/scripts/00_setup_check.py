"""
00_setup_check.py
Verifies Python environment, hardware (CPU/GPU), Ultralytics YOLO12 support,
and locates the pretrained RDD2022 YOLOv12s weights.
"""
import glob
import os
import platform
import sys
from pathlib import Path
import yaml


def find_pretrained_weights(project_root: Path, configured_path: str) -> Path | None:
    cfg_p = project_root / configured_path
    if cfg_p.exists() and cfg_p.stat().st_size > 1_000_000:
        return cfg_p
    # Auto-discover any .pt file placed by user in models/ or project root
    candidates = []
    for pattern in ["models/*.pt", "*.pt", "weights/*.pt"]:
        candidates.extend(project_root.glob(pattern))
    candidates = [p for p in candidates if p.is_file() and "yolo12n" not in p.name.lower()]
    if candidates:
        return sorted(candidates, key=lambda p: p.stat().st_size, reverse=True)[0]
    return None


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    with open(project_root / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print("=== Environment & Hardware Check ===")
    print(f"Python:    {sys.version.split()[0]} ({sys.executable})")
    print(f"OS:        {platform.platform()}")
    print(f"CPU cores: {os.cpu_count()}")

    import torch
    print(f"PyTorch:   {torch.__version__}")
    print(f"CUDA:      {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU:       {torch.cuda.get_device_name(0)}")

    import ultralytics
    print(f"Ultralytics: {ultralytics.__version__}")

    # Check YOLO12 architecture support in installed ultralytics
    from ultralytics.nn.modules import block
    has_aattn = hasattr(block, "AAttn") or hasattr(block, "A2C2f")
    print(f"YOLO12 modules (AAttn/A2C2f) supported: {has_aattn}")
    if not has_aattn:
        print("ERROR: Installed Ultralytics version does not support YOLO12! Run pip install -U ultralytics.")
        return 1

    weights = find_pretrained_weights(project_root, cfg["paths"]["pretrained_model"])
    if weights is None:
        print(f"\n[WAITING FOR WEIGHTS] Pretrained RDD2022 YOLOv12s .pt file not found.")
        print(f"Please copy your downloaded .pt file to: {project_root / cfg['paths']['pretrained_model']}")
        return 2

    print(f"\nPretrained model found: {weights} ({weights.stat().st_size / 1e6:.2f} MB)")
    from ultralytics import YOLO
    model = YOLO(str(weights))
    print(f"Model class names: {model.names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
