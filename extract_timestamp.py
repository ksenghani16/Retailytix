# ══════════════════════════════════════════════════════════════════════════
# extract_timestamp.py
#
# Reads the actual date/time burned into your CCTV footage
# (the "2026 18:3x" text visible in the video frame)
# Uses OCR (pytesseract) to extract it
#
# Run ONCE: python extract_timestamp.py
# Saves:    output/entrance_realtime.csv
#           output/billing_realtime.csv
#
# Install first:
#   pip install pytesseract pillow
#   Download Tesseract from: https://github.com/UB-Mannheim/tesseract/wiki
#   Install it → default path: C:\Program Files\Tesseract-OCR\tesseract.exe
# ══════════════════════════════════════════════════════════════════════════

import cv2
import numpy as np
import pandas as pd
import os
import re
from datetime import datetime, timedelta
from config import *

# ── TESSERACT PATH (Windows) ──────────────────────────────────────────────
# If you installed Tesseract, set this path:
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

try:
    import pytesseract
    from PIL import Image
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
    HAS_OCR = True
    print("✅ Tesseract OCR available")
except ImportError:
    HAS_OCR = False
    print("⚠️  pytesseract not installed — using frame-based timestamps only")
    print("   Install: pip install pytesseract pillow")
    print("   Then download Tesseract from: https://github.com/UB-Mannheim/tesseract/wiki")


def crop_timestamp_region(frame, video_name='entrance'):
    """
    Crops the region where the CCTV timestamp is burned in.
    Looking at your screenshot: date/time is in the TOP-RIGHT area
    "2026 18:3x" visible around x=400-700, y=0-60 area
    Adjust these if needed based on your footage.
    """
    H, W = frame.shape[:2]

    # Based on your screenshot — timestamp is top-right area
    # "2026 18:3x:xx" text region
    x1 = int(W * 0.45)   # start from 45% width
    y1 = 0
    x2 = int(W * 0.90)   # to 90% width
    y2 = int(H * 0.12)   # top 12% height

    return frame[y1:y2, x1:x2]


def parse_cctv_timestamp(text):
    """
    Parses OCR text to extract datetime from CCTV overlay.
    Handles formats like:
      "2026-03-16 18:31:45"
      "2026/03/16 18:31:45"
      "16-03-2026 18:31"
      "2026 18:31:45"
    """
    text = text.strip()

    # Try various date-time patterns
    patterns = [
        r'(\d{4})[/-](\d{2})[/-](\d{2})\s+(\d{2}):(\d{2}):(\d{2})',  # 2026-03-16 18:31:45
        r'(\d{4})[/-](\d{2})[/-](\d{2})\s+(\d{2}):(\d{2})',           # 2026-03-16 18:31
        r'(\d{2})[/-](\d{2})[/-](\d{4})\s+(\d{2}):(\d{2}):(\d{2})',  # 16-03-2026 18:31:45
        r'(\d{4})\s+(\d{2}):(\d{2}):(\d{2})',                          # 2026 18:31:45
        r'(\d{4})\s+(\d{2}):(\d{2})',                                   # 2026 18:31
    ]

    for pat in patterns:
        m = re.search(pat, text)
        if m:
            g = m.groups()
            try:
                if len(g) == 6:
                    if int(g[0]) > 1000:   # year first
                        dt = datetime(int(g[0]),int(g[1]),int(g[2]),
                                      int(g[3]),int(g[4]),int(g[5]))
                    else:                   # day first
                        dt = datetime(int(g[2]),int(g[1]),int(g[0]),
                                      int(g[3]),int(g[4]),int(g[5]))
                elif len(g) == 5:
                    if int(g[0]) > 1000:
                        dt = datetime(int(g[0]),int(g[1]),int(g[2]),
                                      int(g[3]),int(g[4]),0)
                    else:
                        dt = datetime(int(g[2]),int(g[1]),int(g[0]),
                                      int(g[3]),int(g[4]),0)
                elif len(g) == 4:          # year + HH:MM:SS
                    year = int(g[0])
                    dt   = datetime(year, 3, 16, int(g[1]),int(g[2]),int(g[3]))
                elif len(g) == 3:          # year + HH:MM
                    year = int(g[0])
                    dt   = datetime(year, 3, 16, int(g[1]),int(g[2]),0)
                return dt
            except ValueError:
                continue
    return None


def extract_start_time_ocr(video_path, label):
    """
    Samples first 10 frames of video and OCR's the timestamp
    to find the real start time of the CCTV footage.
    """
    print(f"\n  Extracting real timestamp from {label}...")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ❌ Cannot open: {video_path}")
        return None

    found_dt = None
    for fi in range(0, 30, 3):   # try first 10 frames
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ret, frame = cap.read()
        if not ret: break

        crop = crop_timestamp_region(frame)

        # Preprocess for OCR: grayscale + threshold
        gray  = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # Upscale for better OCR
        big   = cv2.resize(gray, (gray.shape[1]*3, gray.shape[0]*3))
        # Threshold: white text on dark background
        _, th = cv2.threshold(big, 150, 255, cv2.THRESH_BINARY)

        # Also try inverted (dark text on bright)
        th_inv = cv2.bitwise_not(th)

        if HAS_OCR:
            from PIL import Image
            for img_arr in [th, th_inv]:
                pil_img = Image.fromarray(img_arr)
                text = pytesseract.image_to_string(
                    pil_img,
                    config='--psm 7 -c tessedit_char_whitelist=0123456789:/-. '
                )
                dt = parse_cctv_timestamp(text)
                if dt:
                    found_dt = dt
                    print(f"  ✅ Found timestamp: {dt.strftime('%Y-%m-%d %H:%M:%S')}")
                    # Save the cropped region for verification
                    cv2.imwrite(
                        os.path.join(OUTPUT_DIR, f'{label}_timestamp_crop.jpg'),
                        crop
                    )
                    break
            if found_dt: break

    cap.release()

    if not found_dt and HAS_OCR:
        print(f"  ⚠️  Could not extract timestamp via OCR")
        print(f"      Check: output/{label}_timestamp_crop.jpg")
        print(f"      You can set it manually below.")

    return found_dt


def build_realtime_csv(video_path, det_csv_path, out_csv_path,
                       label, start_dt_override=None):
    """
    Adds real datetime column to existing detections CSV.
    Uses OCR to find start time, then adds it to each row's time_sec.
    """
    print(f"\n{'='*55}")
    print(f"  REAL-TIME MAPPING — {label}")
    print(f"{'='*55}")

    # Load existing detections
    df = pd.read_csv(det_csv_path)
    print(f"  Loaded {len(df)} rows from {det_csv_path}")

    # Get real start time
    if start_dt_override:
        start_dt = start_dt_override
        print(f"  Using manual start time: {start_dt}")
    else:
        start_dt = extract_start_time_ocr(video_path, label)

    if start_dt is None:
        # FALLBACK: Ask user or use a sensible default
        print(f"\n  ⚠️  Could not auto-detect timestamp.")
        print(f"      Based on your screenshot showing '2026 18:3x'")
        print(f"      Using: 2026-03-16 18:30:00 as default")
        start_dt = datetime(2026, 3, 16, 18, 30, 0)

    print(f"  Start time: {start_dt.strftime('%Y-%m-%d %H:%M:%S')}")

    # Add real datetime column
    df['real_datetime'] = df['time_sec'].apply(
        lambda s: (start_dt + timedelta(seconds=float(s))).strftime('%Y-%m-%d %H:%M:%S')
    )
    df['real_time_str'] = df['time_sec'].apply(
        lambda s: (start_dt + timedelta(seconds=float(s))).strftime('%H:%M:%S')
    )
    df['real_hour']   = df['time_sec'].apply(
        lambda s: (start_dt + timedelta(seconds=float(s))).hour
    )
    df['real_minute'] = df['time_sec'].apply(
        lambda s: (start_dt + timedelta(seconds=float(s))).minute
    )

    df.to_csv(out_csv_path, index=False)
    print(f"  ✅ Saved: {out_csv_path}")
    print(f"  Time range: {df['real_time_str'].iloc[0]} → {df['real_time_str'].iloc[-1]}")

    return df, start_dt


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("""
╔══════════════════════════════════════════════════════╗
║   RETAILYTICS — Real CCTV Timestamp Extractor        ║
║   Reads actual date/time burned into footage         ║
╚══════════════════════════════════════════════════════╝
""")

    # ── ENTRANCE ──────────────────────────────────────────────────────────
    # If OCR fails, manually set the start time here:
    # ENTRANCE_START = datetime(2026, 3, 16, 18, 30, 0)
    ENTRANCE_START = None   # None = auto-detect via OCR

    df_ent, ent_start = build_realtime_csv(
        video_path       = VIDEO_ENTRANCE,
        det_csv_path     = os.path.join(OUTPUT_DIR, 'entrance_clean.csv'),
        out_csv_path     = os.path.join(OUTPUT_DIR, 'entrance_realtime.csv'),
        label            = 'entrance',
        start_dt_override= ENTRANCE_START
    )

    # ── BILLING ───────────────────────────────────────────────────────────
    BILLING_START = None   # None = auto-detect

    df_bill, bill_start = build_realtime_csv(
        video_path       = VIDEO_BILLING,
        det_csv_path     = os.path.join(OUTPUT_DIR, 'billing_queue.csv'),
        out_csv_path     = os.path.join(OUTPUT_DIR, 'billing_realtime.csv'),
        label            = 'billing',
        start_dt_override= BILLING_START
    )

    print(f"""
╔══════════════════════════════════════════════════════╗
║  ✅ DONE                                             ║
║                                                      ║
║  output/entrance_realtime.csv  ← has real_datetime   ║
║  output/billing_realtime.csv   ← has real_datetime   ║
║                                                      ║
║  Now run:  python generate_dashboard_realtime.py     ║
╚══════════════════════════════════════════════════════╝
""")

    # Print sample
    print("Sample entrance data:")
    print(df_ent[['time_sec','real_time_str','count_smooth','is_rush']].head(5).to_string())