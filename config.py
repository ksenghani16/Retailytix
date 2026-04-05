# ══════════════════════════════════════════════════
# config.py — Smart Retail AI Configuration
# ══════════════════════════════════════════════════

# ── YOUR VIDEO PATHS (update these) ──────────────
VIDEO_ENTRANCE = r"C:\Users\KHUSHI SENGHANI\Downloads\20260316153633393_e4387f0b69e249218d8b1b95ca2865f5_L26821879.mp4"
VIDEO_BILLING  = r"C:\Users\KHUSHI SENGHANI\Downloads\20260316152958872_ef4bf6e8c181415ea39e2c2e3b10c48c_L26821879.mp4"

# ── OUTPUT SETTINGS ───────────────────────────────
OUTPUT_DIR         = "output"
OUTPUT_VIDEO_NAME  = "smart_retail_output.mp4"
OUTPUT_FPS         = 24
TARGET_W, TARGET_H = 1280, 720

# ── DETECTION SETTINGS ────────────────────────────
YOLO_MODEL         = "yolov8n.pt"     # downloads automatically ~6MB
PERSON_CONF        = 0.4              # confidence threshold
PROCESS_EVERY_N    = 5               # process every Nth frame (speed vs accuracy)

# ── STORE CAPACITY (adjust to your store size) ───
STORE_CAPACITY     = 30              # assumed max people at once

# ── ALERT THRESHOLDS ─────────────────────────────
RUSH_HOUR_PERCENTILE  = 0.75         # top 25% count = rush hour
QUEUE_ALERT_COUNT     = 5            # billing: alert if >= 5 people in queue
LOW_SHELF_THRESHOLD   = 0.35         # shelf fill below 35% = LOW alert
CRITICAL_SHELF_THRESH = 0.20         # shelf fill below 20% = CRITICAL