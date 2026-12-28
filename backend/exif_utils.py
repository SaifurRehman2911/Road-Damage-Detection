"""
exif_utils.py — Safe server-side EXIF GPS coordinate extraction and upload validation.
Also strips orientation cleanly via ImageOps.exif_transpose before decoding to BGR.
"""
from __future__ import annotations

from io import BytesIO
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

GPS_IFD_TAG = 0x8825


def _ratio_to_float(val: Any) -> float:
    if isinstance(val, tuple) and len(val) == 2:
        num, den = val
        return float(num) / float(den) if den else 0.0
    return float(val)


def _dms_to_decimal(dms: tuple[Any, Any, Any], ref: str) -> float:
    deg = _ratio_to_float(dms[0])
    mins = _ratio_to_float(dms[1])
    secs = _ratio_to_float(dms[2])
    dec = deg + mins / 60.0 + secs / 3600.0
    if str(ref).upper().strip() in ("S", "W"):
        dec = -dec
    return round(dec, 7)


def extract_exif_gps(image_bytes: bytes) -> dict[str, float] | None:
    """Safely extracts {'latitude': ..., 'longitude': ...} from EXIF GPS IFD, or None."""
    try:
        with Image.open(BytesIO(image_bytes)) as im:
            exif = im.getexif()
            if not exif:
                return None
            gps_ifd = exif.get_ifd(GPS_IFD_TAG)
            if not gps_ifd:
                return None
            gps_named = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
            lat_dms = gps_named.get("GPSLatitude")
            lat_ref = gps_named.get("GPSLatitudeRef")
            lng_dms = gps_named.get("GPSLongitude")
            lng_ref = gps_named.get("GPSLongitudeRef")
            if not (lat_dms and lat_ref and lng_dms and lng_ref):
                return None
            lat = _dms_to_decimal(lat_dms, lat_ref)
            lng = _dms_to_decimal(lng_dms, lng_ref)
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0):
                return None
            return {"latitude": lat, "longitude": lng}
    except Exception:
        return None


def validate_and_decode_image(
    raw_bytes: bytes,
    max_bytes: int = 10 * 1024 * 1024,
    max_long_edge: int = 1280,
) -> tuple[np.ndarray, dict[str, float] | None]:
    """
    Validates upload size & magic bytes (JPEG/PNG/WEBP), extracts optional EXIF GPS,
    safely decodes via Pillow (applying EXIF rotation & stripping metadata), resizes
    to max_long_edge if needed, and returns (bgr_ndarray, exif_gps_or_none).
    """
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"File too large ({len(raw_bytes)} bytes > {max_bytes} bytes limit).")

    # Magic-byte header check before decoding
    is_jpeg = raw_bytes[:3] == b"\xff\xd8\xff"
    is_png = raw_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    is_webp = raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP"
    if not (is_jpeg or is_png or is_webp):
        raise ValueError("Unsupported file format. Only JPEG, PNG, and WebP images are allowed.")

    exif_gps = extract_exif_gps(raw_bytes) if is_jpeg else None

    try:
        with Image.open(BytesIO(raw_bytes)) as im:
            im.load()
            if im.width < 32 or im.height < 32 or im.width * im.height > 40_000_000:
                raise ValueError("Image dimensions out of safe bounds.")
            im = ImageOps.exif_transpose(im).convert("RGB")
            longest = max(im.width, im.height)
            if longest > max_long_edge:
                scale = max_long_edge / float(longest)
                im = im.resize(
                    (max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))),
                    Image.Resampling.BILINEAR,
                )
            rgb = np.asarray(im, dtype=np.uint8)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not safely decode image: {exc}") from exc

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr, exif_gps
