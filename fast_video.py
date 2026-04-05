# ══════════════════════════════════════════════════════════════════════════
# fast_video_final.py
# 
# WHAT THIS DOES:
#   - Loads all frames into RAM first (no cap.set() seeking = no crash)
#   - Runs YOLO only every 30 frames (1x per output second) = fast
#   - Interpolates/holds boxes between detections = smooth video
#   - Draws all panels, overlays, alerts from existing CSVs
#   - Saves timestamp map for dashboard sync
#
# HOW TO RUN:
#   python fast_video_final.py
#
# AFTER THIS RUN:
#   python generate_dashboard.py
# ══════════════════════════════════════════════════════════════════════════

import cv2, numpy as np, pandas as pd, os, json, time
from ultralytics import YOLO
from config import *

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── COLORS (BGR) ──────────────────────────────────────────────────────────
CYAN   = (229, 229,   0)
GREEN  = (  0, 255,   0)
RED    = (  0,   0, 255)
YELLOW = (  0, 229, 229)
ORANGE = (  0, 140, 255)
PURPLE = (200,  50, 200)
BLUE   = (255, 100,   0)
WHITE  = (255, 255, 255)
BLACK  = (  0,   0,   0)

# ── LOAD YOLO ONCE ────────────────────────────────────────────────────────
print("Loading YOLOv8...")
model = YOLO('yolov8n.pt')
print("✅ YOLO ready\n")

# ── LOAD CSVs ─────────────────────────────────────────────────────────────
print("Loading CSVs...")
df_ent  = pd.read_csv(os.path.join(OUTPUT_DIR, 'entrance_clean.csv'))
df_bill = pd.read_csv(os.path.join(OUTPUT_DIR, 'billing_queue.csv'))
hm_ent  = cv2.imread(os.path.join(OUTPUT_DIR, 'entrance_detections_heatmap.png'))
hm_bill = cv2.imread(os.path.join(OUTPUT_DIR, 'billing_detections_heatmap.png'))
rush_thresh = df_ent['count_smooth'].quantile(RUSH_HOUR_PERCENTILE)
print(f"  Entrance : {len(df_ent)} rows | Rush ≥ {rush_thresh:.1f} people")
print(f"  Billing  : {len(df_bill)} rows")

# ── DRAWING HELPERS ───────────────────────────────────────────────────────
def alpha_rect(frame, x1, y1, x2, y2, color, alpha=0.5):
    x1,y1 = max(0,x1), max(0,y1)
    x2,y2 = min(frame.shape[1]-1,x2), min(frame.shape[0]-1,y2)
    if x2<=x1 or y2<=y1: return
    sub  = frame[y1:y2, x1:x2]
    rect = np.full_like(sub, color, dtype=np.uint8)
    cv2.addWeighted(rect, alpha, sub, 1-alpha, 0, sub)
    frame[y1:y2, x1:x2] = sub

def txt(frame, text, x, y, color, scale=0.45, thick=1):
    cv2.putText(frame, text, (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thick+2, cv2.LINE_AA)
    cv2.putText(frame, text, (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick,   cv2.LINE_AA)

def panel(frame, x, y, w, h, alpha=0.72, border_col=None):
    alpha_rect(frame, x, y, x+w, y+h, (8,8,8), alpha)
    if border_col:
        cv2.rectangle(frame, (x,y), (x+w,y+h), border_col, 1)

def nearest_row(df, t):
    if df is None or df.empty: return None
    idx = (df['time_sec'] - t).abs().idxmin()
    return df.loc[idx]

# ── BOUNDING BOX DRAWER ───────────────────────────────────────────────────
def draw_person_boxes(frame, boxes, cam_color):
    """
    boxes = list of (x1,y1,x2,y2,conf,person_id)
    Draws each person with:
      - Colored rectangle around body
      - Semi-transparent fill
      - Person number + confidence label
      - Skeleton dot at center
    """
    for i, (x1,y1,x2,y2,conf,pid) in enumerate(boxes):
        x1,y1,x2,y2 = int(x1),int(y1),int(x2),int(y2)
        W = frame.shape[1]

        # Color by confidence
        if conf >= 0.75:
            col = cam_color
        elif conf >= 0.55:
            col = YELLOW
        else:
            col = ORANGE

        # Semi-transparent fill inside box
        alpha_rect(frame, x1,y1,x2,y2, col, 0.08)

        # Main bounding box — thick corners style
        thickness = 2
        corner_len = min(20, (x2-x1)//4, (y2-y1)//4)

        # Draw corner brackets instead of full rectangle (looks more professional)
        # Top-left
        cv2.line(frame, (x1,y1),       (x1+corner_len,y1), col, thickness)
        cv2.line(frame, (x1,y1),       (x1,y1+corner_len), col, thickness)
        # Top-right
        cv2.line(frame, (x2,y1),       (x2-corner_len,y1), col, thickness)
        cv2.line(frame, (x2,y1),       (x2,y1+corner_len), col, thickness)
        # Bottom-left
        cv2.line(frame, (x1,y2),       (x1+corner_len,y2), col, thickness)
        cv2.line(frame, (x1,y2),       (x1,y2-corner_len), col, thickness)
        # Bottom-right
        cv2.line(frame, (x2,y2),       (x2-corner_len,y2), col, thickness)
        cv2.line(frame, (x2,y2),       (x2,y2-corner_len), col, thickness)

        # Full thin border
        cv2.rectangle(frame, (x1,y1), (x2,y2), col, 1)

        # Label: "person #N  82%"
        label   = f"person #{pid}  {conf*100:.0f}%"
        lbl_w   = len(label) * 7 + 8
        lbl_h   = 16
        lbl_x   = x1
        lbl_y   = max(y1 - lbl_h - 2, 0)

        # Label background
        alpha_rect(frame, lbl_x, lbl_y, lbl_x+lbl_w, lbl_y+lbl_h, (0,0,0), 0.75)
        cv2.rectangle(frame, (lbl_x,lbl_y), (lbl_x+lbl_w,lbl_y+lbl_h), col, 1)
        txt(frame, label, lbl_x+3, lbl_y+11, col, 0.32, 1)

        # Center dot (tracking point)
        cx, cy = (x1+x2)//2, (y1+y2)//2
        cv2.circle(frame, (cx,cy), 3, col, -1)

        # Tracking line from center to bottom
        cv2.line(frame, (cx,cy), (cx,y2), col, 1)


# ── ENTRANCE OVERLAY ──────────────────────────────────────────────────────
def draw_entrance(frame, t, boxes):
    row     = nearest_row(df_ent, t)
    W, H    = TARGET_W, TARGET_H

    occ     = int(row['count_smooth'])   if row is not None else 0
    dens    = float(row['density_pct'])  if row is not None else 0.0
    is_rush = bool(row['is_rush'])       if row is not None else False
    flow    = float(row['flow_rate'])    if row is not None else 0.0

    # ── 1. DRAW PERSON BOXES (most important!) ────────────────────────────
    draw_person_boxes(frame, boxes, CYAN)

    # ── 2. RUSH HOUR BORDER ───────────────────────────────────────────────
    if is_rush:
        cv2.rectangle(frame, (0,0), (W-1,H-1), RED, 4)

    # ── 3. F1 PANEL ───────────────────────────────────────────────────────
    panel(frame, 4, 4, 245, 108, border_col=CYAN)
    cv2.line(frame, (4,4), (249,4), CYAN, 2)
    txt(frame, 'F1  FOOTFALL TRACKER',    10,  22, CYAN,   0.44, 1)
    txt(frame, f'People in store:  {occ}', 10, 42, WHITE,  0.42, 1)
    txt(frame, f'Density:  {dens:.0f}%',  10,  60, WHITE,  0.38, 1)
    fc = GREEN if flow >= 0 else RED
    txt(frame, f'Flow: {flow:+.1f}/frame', 10, 78, fc,     0.36, 1)
    rc = RED if is_rush else GREEN
    txt(frame, '⚠ RUSH HOUR' if is_rush else '✓ NORMAL TRAFFIC', 10, 98, rc, 0.40, 1)

    # ── 4. DENSITY BAR ────────────────────────────────────────────────────
    panel(frame, 4, 118, 245, 28, 0.65)
    txt(frame, 'F6 DENSITY', 10, 132, YELLOW, 0.34, 1)
    bw = int(min(dens,100)/100 * 205)
    bc = RED if dens>80 else ORANGE if dens>50 else GREEN
    cv2.rectangle(frame, (38,135), (243,143), (40,40,40), -1)
    if bw > 0:
        cv2.rectangle(frame, (38,135), (38+bw,143), bc, -1)
    txt(frame, f'{dens:.0f}%', 210, 132, bc, 0.34, 1)

    # ── 5. PEOPLE COUNT BADGE (top right) ────────────────────────────────
    m, s = int(t//60), int(t%60)
    panel(frame, W-210, 4, 206, 32)
    txt(frame, f'T+ {m:02d}:{s:02d}', W-200, 24, CYAN, 0.52, 1)

    # Live count badge
    panel(frame, W-210, 40, 206, 30, border_col=CYAN)
    txt(frame, f'👥 {occ} / {STORE_CAPACITY} people', W-200, 60, WHITE, 0.44, 1)

    # ── 6. RUSH LABEL ─────────────────────────────────────────────────────
    if is_rush:
        panel(frame, W-230, 76, 226, 24, 0.8, RED)
        cv2.circle(frame, (W-218, 88), 5, RED, -1)
        txt(frame, '● RUSH HOUR DETECTED', W-208, 92, RED, 0.42, 1)

    # ── 7. MINI HEATMAP ───────────────────────────────────────────────────
    if hm_ent is not None:
        hms = cv2.resize(hm_ent, (180, 100))
        frame[H-100:H, W-180:W] = cv2.addWeighted(
            hms, 0.78, frame[H-100:H, W-180:W], 0.22, 0
        )
        panel(frame, W-182, H-112, 182, 12)
        txt(frame, 'F3: MOVEMENT HEATMAP', W-180, H-103, CYAN, 0.27, 1)

    # ── 8. OCCUPANCY HISTORY BAR CHART ───────────────────────────────────
    hist = df_ent[df_ent['time_sec'] <= t].tail(20)
    if len(hist) > 1:
        panel(frame, 4, H-92, 202, 70, 0.72)
        txt(frame, 'OCCUPANCY HISTORY', 8, H-80, CYAN, 0.27, 1)
        mv = max(hist['count_smooth'].max(), 1)
        for i, (_, rv) in enumerate(hist.iterrows()):
            bh2 = int(rv['count_smooth'] / mv * 48)
            bx  = 6 + i * 9
            bc2 = RED if rv['is_rush'] else CYAN
            if bh2 > 0:
                cv2.rectangle(frame, (bx, H-28), (bx+7, H-28-bh2), bc2, -1)

    # ── 9. FEATURE STRIP ──────────────────────────────────────────────────
    sy = H-22
    alpha_rect(frame, 0, sy-2, W, H, (5,5,5), 0.85)
    cv2.line(frame, (0,sy-2), (W,sy-2), CYAN, 1)
    features = [
        ('F1','FOOTFALL',   CYAN),
        ('F3','HEATMAP',    BLUE),
        ('F6','DENSITY',    RED),
        ('F5','DWELL TIME', PURPLE),
    ]
    bx = 4
    for fn, nm, col in features:
        alpha_rect(frame, bx, sy, bx+128, sy+20, col, 0.7)
        txt(frame, fn, bx+3,  sy+14, BLACK, 0.37, 1)
        txt(frame, nm, bx+20, sy+14, WHITE, 0.29, 1)
        bx += 132

    # ── 10. AI BADGE ──────────────────────────────────────────────────────
    panel(frame, 4, H-44, 210, 18, 0.72)
    cv2.circle(frame, (14, H-35), 4, GREEN, -1)
    txt(frame, 'AI TRACKING ACTIVE', 22, H-30, GREEN, 0.33, 1)

    return frame


# ── BILLING OVERLAY ───────────────────────────────────────────────────────
def draw_billing(frame, t, boxes):
    row    = nearest_row(df_bill, t)
    W, H   = TARGET_W, TARGET_H

    people = int(row['count_smooth'])    if row is not None else 0
    ql     = float(row['queue_length'])  if row is not None else 0.0
    wt     = float(row['wait_time_min']) if row is not None else 0.0
    alert  = bool(row['queue_alert'])    if row is not None else False

    # ── 1. DRAW PERSON BOXES ──────────────────────────────────────────────
    draw_person_boxes(frame, boxes, ORANGE)

    # ── 2. ALERT BORDER ───────────────────────────────────────────────────
    if alert:
        cv2.rectangle(frame, (0,0), (W-1,H-1), YELLOW, 4)

    # ── 3. F4 PANEL ───────────────────────────────────────────────────────
    panel(frame, 4, 4, 258, 130, border_col=ORANGE)
    cv2.line(frame, (4,4), (262,4), ORANGE, 2)
    txt(frame, 'F4  BILLING COUNTER',          10,  22, ORANGE, 0.44, 1)
    txt(frame, f'People at counter:  {people}', 10,  42, WHITE,  0.42, 1)
    qc = RED if ql>=5 else YELLOW if ql>=3 else GREEN
    txt(frame, f'Queue:  {ql:.0f} waiting',     10,  60, qc,     0.42, 1)
    txt(frame, f'Est. wait:  {wt:.1f} min',     10,  78, WHITE,  0.38, 1)

    # Queue bar
    cv2.rectangle(frame, (38,86), (253,96), (40,40,40), -1)
    qbw = int(min(ql,10)/10 * 215)
    if qbw > 0:
        cv2.rectangle(frame, (38,86), (38+qbw,96), qc, -1)
    txt(frame, 'QUEUE', 10, 94, qc, 0.29, 1)

    if alert:
        panel(frame, 10, 102, 242, 20, 0.8, RED)
        txt(frame, '⚠  OPEN MORE COUNTERS NOW', 14, 116, RED, 0.40, 1)

    # ── 4. WAIT TIME GAUGE ────────────────────────────────────────────────
    panel(frame, 4, 130, 258, 46, 0.65)
    txt(frame, 'WAIT TIME GAUGE', 10, 146, YELLOW, 0.33, 1)
    wt_max = 5.0
    wbw = int(min(wt, wt_max)/wt_max * 215)
    cv2.rectangle(frame, (38,150), (253,162), (40,40,40), -1)
    wc = RED if wt>3 else ORANGE if wt>1.5 else GREEN
    if wbw > 0:
        cv2.rectangle(frame, (38,150), (38+wbw,162), wc, -1)
    txt(frame, f'{wt:.1f}m', 214, 146, wc, 0.34, 1)

    # ── 5. TIMESTAMP ──────────────────────────────────────────────────────
    m, s = int(t//60), int(t%60)
    panel(frame, W-210, 4, 206, 32)
    txt(frame, f'T+ {m:02d}:{s:02d}', W-200, 24, ORANGE, 0.52, 1)

    # People count badge
    panel(frame, W-210, 40, 206, 30, border_col=ORANGE)
    txt(frame, f'🧾 Queue: {ql:.0f}  Wait: {wt:.1f}m', W-200, 60, WHITE, 0.40, 1)

    # ── 6. MINI HEATMAP ───────────────────────────────────────────────────
    if hm_bill is not None:
        hms = cv2.resize(hm_bill, (180, 100))
        frame[H-100:H, W-180:W] = cv2.addWeighted(
            hms, 0.78, frame[H-100:H, W-180:W], 0.22, 0
        )
        panel(frame, W-182, H-112, 182, 12)
        txt(frame, 'F3: BILLING HEATMAP', W-180, H-103, ORANGE, 0.27, 1)

    # ── 7. QUEUE HISTORY BAR CHART ────────────────────────────────────────
    hist = df_bill[df_bill['time_sec'] <= t].tail(20)
    if len(hist) > 1:
        panel(frame, 4, H-92, 202, 70, 0.72)
        txt(frame, 'QUEUE HISTORY', 8, H-80, ORANGE, 0.27, 1)
        mv = max(hist['queue_length'].max(), 1)
        for i, (_, rv) in enumerate(hist.iterrows()):
            bh2 = int(rv['queue_length'] / mv * 48)
            bx  = 6 + i * 9
            bc2 = RED if rv['queue_alert'] else ORANGE
            if bh2 > 0:
                cv2.rectangle(frame, (bx, H-28), (bx+7, H-28-bh2), bc2, -1)

    # ── 8. FEATURE STRIP ──────────────────────────────────────────────────
    sy = H-22
    alpha_rect(frame, 0, sy-2, W, H, (5,5,5), 0.85)
    cv2.line(frame, (0,sy-2), (W,sy-2), ORANGE, 1)
    features = [
        ('F4','QUEUE LENGTH', ORANGE),
        ('F4','WAIT TIME',    YELLOW),
        ('F3','HEATMAP',      BLUE),
    ]
    bx = 4
    for fn, nm, col in features:
        alpha_rect(frame, bx, sy, bx+146, sy+20, col, 0.7)
        txt(frame, fn, bx+3,  sy+14, BLACK, 0.37, 1)
        txt(frame, nm, bx+20, sy+14, WHITE, 0.29, 1)
        bx += 150

    # ── 9. AI BADGE ───────────────────────────────────────────────────────
    panel(frame, 4, H-44, 210, 18, 0.72)
    cv2.circle(frame, (14, H-35), 4, GREEN, -1)
    txt(frame, 'AI TRACKING ACTIVE', 22, H-30, GREEN, 0.33, 1)

    return frame


# ══════════════════════════════════════════════════════════════════════════
# CORE VIDEO MAKER
# Strategy:
#   1. Pre-load ALL frames into RAM (avoids cap.set() crash)
#   2. Run YOLO only every YOLO_EVERY frames (e.g. every 1 second)
#   3. Hold/reuse boxes between detections (smooth enough)
#   4. Write output frames with all overlays
# ══════════════════════════════════════════════════════════════════════════

def make_video(video_path, out_name, tsmap_name, draw_fn, cam_color, label):
    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")
    print(f"  Opening: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ❌ Cannot open video. Check path in config.py")
        return

    src_fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    src_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_dur   = src_total / src_fps
    print(f"  {src_W}x{src_H} | {src_fps:.1f}fps | {src_total} frames | {src_dur/60:.1f}min")

    # ── STEP 1: PRE-LOAD ALL FRAMES ───────────────────────────────────────
    # Read every Nth frame to keep RAM usage reasonable
    # For a 30-min 1080p video: reading every 3rd frame ≈ ~6GB RAM
    # For 720p: ≈ ~3GB RAM
    # Adjust READ_EVERY if you run out of RAM
    READ_EVERY = 3   # read every 3rd source frame

    print(f"\n  📥 Pre-loading frames (every {READ_EVERY}th)...")
    print(f"     Estimated RAM: ~{src_total//READ_EVERY * TARGET_W * TARGET_H * 3 // 1024//1024}MB")

    frames_data = []   # list of (orig_time_sec, frame_bgr)
    frame_num   = 0
    t_load      = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_num % READ_EVERY == 0:
            orig_t = frame_num / src_fps
            resized = cv2.resize(frame, (TARGET_W, TARGET_H))
            frames_data.append((orig_t, resized))
        frame_num += 1

        if len(frames_data) % 500 == 0 and len(frames_data) > 0:
            print(f"     Loaded {len(frames_data)} frames... ({frame_num/src_total*100:.0f}%)", end='\r')

    cap.release()
    print(f"\n  ✅ Loaded {len(frames_data)} frames in {time.time()-t_load:.0f}s")

    if not frames_data:
        print("  ❌ No frames loaded. Check video file.")
        return

    # ── STEP 2: SETUP OUTPUT WRITER ───────────────────────────────────────
    out_path  = os.path.join(OUTPUT_DIR, out_name)
    map_path  = os.path.join(OUTPUT_DIR, tsmap_name)
    writer    = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*'mp4v'),
        OUTPUT_FPS,
        (TARGET_W, TARGET_H)
    )

    # ── STEP 3: YOLO DETECTION SETTINGS ───────────────────────────────────
    # Run YOLO every N output frames
    # OUTPUT_FPS=24 → YOLO_EVERY=24 means once per second
    # Faster laptop → lower YOLO_EVERY
    # Slower laptop → higher YOLO_EVERY (boxes held longer)
    YOLO_EVERY = 24   # run YOLO once per output second

    # Detection input size — smaller = faster YOLO
    DETECT_W, DETECT_H = 640, 360

    # ── STEP 4: WRITE OUTPUT ──────────────────────────────────────────────
    print(f"\n  🎬 Writing video (YOLO every {YOLO_EVERY} frames = {YOLO_EVERY/OUTPUT_FPS:.1f}s)...")

    tsmap         = {}
    cached_boxes  = []   # holds last YOLO detections
    out_idx       = 0
    t0            = time.time()

    for (orig_t, frame) in frames_data:
        frame = frame.copy()

        # ── Run YOLO on this frame? ────────────────────────────────────
        if out_idx % YOLO_EVERY == 0:
            # Resize down for faster detection
            small   = cv2.resize(frame, (DETECT_W, DETECT_H))
            results = model(small, classes=[0], conf=0.35, verbose=False)

            cached_boxes = []
            for j, box in enumerate(results[0].boxes):
                x1,y1,x2,y2 = box.xyxy[0].tolist()
                conf         = float(box.conf[0])

                # Scale back to full output resolution
                x1 = x1 / DETECT_W * TARGET_W
                y1 = y1 / DETECT_H * TARGET_H
                x2 = x2 / DETECT_W * TARGET_W
                y2 = y2 / DETECT_H * TARGET_H

                cached_boxes.append((x1, y1, x2, y2, conf, j+1))

        # ── Draw everything ────────────────────────────────────────────
        frame = draw_fn(frame, orig_t, cached_boxes)

        writer.write(frame)

        # Timestamp map: output_second → original_second
        out_t = out_idx / OUTPUT_FPS
        tsmap[round(out_t, 3)] = round(orig_t, 3)

        out_idx += 1

        # Progress every 10 seconds of output
        if out_idx % (OUTPUT_FPS * 10) == 0:
            out_min  = out_idx / OUTPUT_FPS / 60
            orig_min = orig_t / 60
            elapsed  = time.time() - t0
            # Estimate time remaining
            pct      = out_idx / len(frames_data)
            eta      = (elapsed / max(pct,0.01)) * (1-pct) / 60
            print(f"  out={out_min:.1f}min | src={orig_min:.1f}min | {elapsed:.0f}s elapsed | ETA ~{eta:.0f}min")

    writer.release()

    # Save timestamp map
    with open(map_path, 'w') as f:
        json.dump(tsmap, f)

    total_time = time.time() - t0
    print(f"\n  ✅ Video → {out_path}")
    print(f"  ✅ Tsmap → {map_path}  ({len(tsmap)} entries)")
    print(f"  ⏱  Total time: {total_time/60:.1f} min")


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    t_start = time.time()

    print("""
╔══════════════════════════════════════════════════════╗
║   RETAILYTICS — Fast Video Generator with Boxes     ║
║   Preloads frames → YOLO every 1s → draws overlays  ║
╚══════════════════════════════════════════════════════╝
""")

    make_video(
        VIDEO_ENTRANCE,
        'entrance_annotated.mp4',
        'entrance_tsmap.json',
        draw_entrance,
        CYAN,
        'ENTRANCE CAM-01'
    )

    make_video(
        VIDEO_BILLING,
        'billing_annotated.mp4',
        'billing_tsmap.json',
        draw_billing,
        ORANGE,
        'BILLING CAM-02'
    )

    print(f"""
╔══════════════════════════════════════════════════════╗
║  ✅ DONE in {(time.time()-t_start)/60:.1f} min
║
║  output/entrance_annotated.mp4  ← bounding boxes ✓
║  output/billing_annotated.mp4   ← bounding boxes ✓
║  output/entrance_tsmap.json     ← dashboard sync ✓
║  output/billing_tsmap.json      ← dashboard sync ✓
║
║  Now run:  python generate_dashboard.py
╚══════════════════════════════════════════════════════╝
""")