# ══════════════════════════════════════════════════════════════════════════
# fix_billing_video.py
# Fixes the RAM crash for billing video by streaming frame-by-frame
# instead of preloading everything into RAM.
# Run: python fix_billing_video.py
# ══════════════════════════════════════════════════════════════════════════

import cv2, numpy as np, pandas as pd, os, json, time
from ultralytics import YOLO
from config import *

os.makedirs(OUTPUT_DIR, exist_ok=True)

CYAN   = (229, 229,   0)
GREEN  = (  0, 255,   0)
RED    = (  0,   0, 255)
YELLOW = (  0, 229, 229)
ORANGE = (  0, 140, 255)
PURPLE = (200,  50, 200)
BLUE   = (255, 100,   0)
WHITE  = (255, 255, 255)
BLACK  = (  0,   0,   0)

print("Loading YOLO...")
model = YOLO('yolov8n.pt')
print("✅ YOLO ready\n")

print("Loading CSVs...")
df_bill = pd.read_csv(os.path.join(OUTPUT_DIR, 'billing_queue.csv'))
hm_bill = cv2.imread(os.path.join(OUTPUT_DIR, 'billing_detections_heatmap.png'))
print(f"  Billing: {len(df_bill)} rows")

# ── HELPERS ───────────────────────────────────────────────────────────────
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

def draw_person_boxes(frame, boxes, cam_color):
    for i, (x1,y1,x2,y2,conf,pid) in enumerate(boxes):
        x1,y1,x2,y2 = int(x1),int(y1),int(x2),int(y2)
        col = cam_color if conf >= 0.75 else YELLOW if conf >= 0.55 else ORANGE
        alpha_rect(frame, x1,y1,x2,y2, col, 0.08)
        corner_len = min(20, (x2-x1)//4, (y2-y1)//4)
        thickness = 2
        cv2.line(frame, (x1,y1), (x1+corner_len,y1), col, thickness)
        cv2.line(frame, (x1,y1), (x1,y1+corner_len), col, thickness)
        cv2.line(frame, (x2,y1), (x2-corner_len,y1), col, thickness)
        cv2.line(frame, (x2,y1), (x2,y1+corner_len), col, thickness)
        cv2.line(frame, (x1,y2), (x1+corner_len,y2), col, thickness)
        cv2.line(frame, (x1,y2), (x1,y2-corner_len), col, thickness)
        cv2.line(frame, (x2,y2), (x2-corner_len,y2), col, thickness)
        cv2.line(frame, (x2,y2), (x2,y2-corner_len), col, thickness)
        cv2.rectangle(frame, (x1,y1), (x2,y2), col, 1)
        label = f"person #{pid}  {conf*100:.0f}%"
        lbl_w = len(label)*7+8
        lbl_h = 16
        lbl_x = x1
        lbl_y = max(y1-lbl_h-2, 0)
        alpha_rect(frame, lbl_x, lbl_y, lbl_x+lbl_w, lbl_y+lbl_h, (0,0,0), 0.75)
        cv2.rectangle(frame, (lbl_x,lbl_y), (lbl_x+lbl_w,lbl_y+lbl_h), col, 1)
        txt(frame, label, lbl_x+3, lbl_y+11, col, 0.32, 1)
        cx, cy = (x1+x2)//2, (y1+y2)//2
        cv2.circle(frame, (cx,cy), 3, col, -1)
        cv2.line(frame, (cx,cy), (cx,y2), col, 1)

def draw_billing(frame, t, boxes):
    row    = nearest_row(df_bill, t)
    W, H   = TARGET_W, TARGET_H

    people = int(row['count_smooth'])    if row is not None else 0
    ql     = float(row['queue_length'])  if row is not None else 0.0
    wt     = float(row['wait_time_min']) if row is not None else 0.0
    alert  = bool(row['queue_alert'])    if row is not None else False

    draw_person_boxes(frame, boxes, ORANGE)

    if alert:
        cv2.rectangle(frame, (0,0), (W-1,H-1), YELLOW, 4)

    panel(frame, 4, 4, 258, 130, border_col=ORANGE)
    cv2.line(frame, (4,4), (262,4), ORANGE, 2)
    txt(frame, 'F4  BILLING COUNTER',           10,  22, ORANGE, 0.44, 1)
    txt(frame, f'People at counter:  {people}', 10,  42, WHITE,  0.42, 1)
    qc = RED if ql>=5 else YELLOW if ql>=3 else GREEN
    txt(frame, f'Queue:  {ql:.0f} waiting',     10,  60, qc,     0.42, 1)
    txt(frame, f'Est. wait:  {wt:.1f} min',     10,  78, WHITE,  0.38, 1)

    cv2.rectangle(frame, (38,86), (253,96), (40,40,40), -1)
    qbw = int(min(ql,10)/10*215)
    if qbw > 0:
        cv2.rectangle(frame, (38,86), (38+qbw,96), qc, -1)
    txt(frame, 'QUEUE', 10, 94, qc, 0.29, 1)

    if alert:
        panel(frame, 10, 102, 242, 20, 0.8, RED)
        txt(frame, '⚠  OPEN MORE COUNTERS NOW', 14, 116, RED, 0.40, 1)

    panel(frame, 4, 130, 258, 46, 0.65)
    txt(frame, 'WAIT TIME GAUGE', 10, 146, YELLOW, 0.33, 1)
    wt_max = 5.0
    wbw = int(min(wt, wt_max)/wt_max*215)
    cv2.rectangle(frame, (38,150), (253,162), (40,40,40), -1)
    wc = RED if wt>3 else ORANGE if wt>1.5 else GREEN
    if wbw > 0:
        cv2.rectangle(frame, (38,150), (38+wbw,162), wc, -1)
    txt(frame, f'{wt:.1f}m', 214, 146, wc, 0.34, 1)

    m, s = int(t//60), int(t%60)
    panel(frame, W-210, 4, 206, 32)
    txt(frame, f'T+ {m:02d}:{s:02d}', W-200, 24, ORANGE, 0.52, 1)
    panel(frame, W-210, 40, 206, 30, border_col=ORANGE)
    txt(frame, f'Queue: {ql:.0f}  Wait: {wt:.1f}m', W-200, 60, WHITE, 0.40, 1)

    if hm_bill is not None:
        hms = cv2.resize(hm_bill, (180, 100))
        frame[H-100:H, W-180:W] = cv2.addWeighted(
            hms, 0.78, frame[H-100:H, W-180:W], 0.22, 0)
        panel(frame, W-182, H-112, 182, 12)
        txt(frame, 'F3: BILLING HEATMAP', W-180, H-103, ORANGE, 0.27, 1)

    hist = df_bill[df_bill['time_sec'] <= t].tail(20)
    if len(hist) > 1:
        panel(frame, 4, H-92, 202, 70, 0.72)
        txt(frame, 'QUEUE HISTORY', 8, H-80, ORANGE, 0.27, 1)
        mv = max(hist['queue_length'].max(), 1)
        for i, (_, rv) in enumerate(hist.iterrows()):
            bh2 = int(rv['queue_length']/mv*48)
            bx  = 6 + i*9
            bc2 = RED if rv['queue_alert'] else ORANGE
            if bh2 > 0:
                cv2.rectangle(frame, (bx, H-28), (bx+7, H-28-bh2), bc2, -1)

    sy = H-22
    alpha_rect(frame, 0, sy-2, W, H, (5,5,5), 0.85)
    cv2.line(frame, (0,sy-2), (W,sy-2), ORANGE, 1)
    features = [('F4','QUEUE LENGTH',ORANGE),('F4','WAIT TIME',YELLOW),('F3','HEATMAP',BLUE)]
    bx = 4
    for fn, nm, col in features:
        alpha_rect(frame, bx, sy, bx+146, sy+20, col, 0.7)
        txt(frame, fn, bx+3, sy+14, BLACK, 0.37, 1)
        txt(frame, nm, bx+20, sy+14, WHITE, 0.29, 1)
        bx += 150

    panel(frame, 4, H-44, 210, 18, 0.72)
    cv2.circle(frame, (14, H-35), 4, GREEN, -1)
    txt(frame, 'AI TRACKING ACTIVE', 22, H-30, GREEN, 0.33, 1)

    return frame


# ══════════════════════════════════════════════════════════════════════════
# STREAMING VIDEO MAKER — no RAM preload, reads frame by frame
# ══════════════════════════════════════════════════════════════════════════

def make_video_streaming(video_path, out_name, tsmap_name, draw_fn, cam_color, label):
    print(f"\n{'='*55}")
    print(f"  {label}  [STREAMING MODE — no RAM preload]")
    print(f"{'='*55}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ❌ Cannot open: {video_path}")
        return

    src_fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    src_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_dur   = src_total / src_fps
    src_W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  {src_W}x{src_H} | {src_fps:.1f}fps | {src_total} frames | {src_dur/60:.1f}min")

    # How many source frames to skip between output frames
    # OUTPUT_FPS=24, src_fps=25 → write roughly every 1 source frame
    # But to speed things up we skip every SKIP_N source frames
    SKIP_N     = 3       # write 1 output frame per SKIP_N source frames
    YOLO_EVERY = 24      # run YOLO once every 24 OUTPUT frames (= ~1 sec)
    DETECT_W, DETECT_H = 640, 360

    out_path = os.path.join(OUTPUT_DIR, out_name)
    map_path = os.path.join(OUTPUT_DIR, tsmap_name)

    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*'mp4v'),
        OUTPUT_FPS,
        (TARGET_W, TARGET_H)
    )

    print(f"  🎬 Writing video (streaming, YOLO every {YOLO_EVERY} out-frames)...")
    print(f"  ⚠  This takes ~30-40 min. Don't close VSCode.\n")

    tsmap        = {}
    cached_boxes = []
    out_idx      = 0
    src_idx      = 0
    t0           = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Only process every SKIP_N source frames
        if src_idx % SKIP_N != 0:
            src_idx += 1
            continue

        orig_t = src_idx / src_fps
        frame  = cv2.resize(frame, (TARGET_W, TARGET_H))
        frame  = frame.copy()

        # Run YOLO every YOLO_EVERY output frames
        if out_idx % YOLO_EVERY == 0:
            small   = cv2.resize(frame, (DETECT_W, DETECT_H))
            results = model(small, classes=[0], conf=0.35, verbose=False)
            cached_boxes = []
            for j, box in enumerate(results[0].boxes):
                x1,y1,x2,y2 = box.xyxy[0].tolist()
                conf         = float(box.conf[0])
                x1 = x1 / DETECT_W * TARGET_W
                y1 = y1 / DETECT_H * TARGET_H
                x2 = x2 / DETECT_W * TARGET_W
                y2 = y2 / DETECT_H * TARGET_H
                cached_boxes.append((x1,y1,x2,y2,conf,j+1))

        frame = draw_fn(frame, orig_t, cached_boxes)
        writer.write(frame)

        out_t = out_idx / OUTPUT_FPS
        tsmap[round(out_t, 3)] = round(orig_t, 3)

        out_idx += 1
        src_idx += 1

        # Progress every 10 output seconds
        if out_idx % (OUTPUT_FPS * 10) == 0:
            out_min  = out_idx / OUTPUT_FPS / 60
            orig_min = orig_t / 60
            elapsed  = time.time() - t0
            pct      = src_idx / max(src_total, 1)
            eta      = (elapsed / max(pct, 0.01)) * (1-pct) / 60
            print(f"  out={out_min:.1f}min | src={orig_min:.1f}min | "
                  f"{elapsed/60:.1f}min elapsed | ETA ~{eta:.0f}min")

    cap.release()
    writer.release()

    with open(map_path, 'w') as f:
        json.dump(tsmap, f)

    total = time.time() - t0
    print(f"\n  ✅ Video  → {out_path}")
    print(f"  ✅ Tsmap  → {map_path}  ({len(tsmap)} entries)")
    print(f"  ⏱  Time   : {total/60:.1f} min")


# ══════════════════════════════════════════════════════════════════════════
# MAIN — only runs billing (entrance is already done)
# ══════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("""
╔══════════════════════════════════════════════════════╗
║   RETAILYTIX — Billing Video Fix                    ║
║   Streaming mode — no RAM preload                   ║
║   Entrance video already done ✅                    ║
╚══════════════════════════════════════════════════════╝
""")

    make_video_streaming(
        VIDEO_BILLING,
        'billing_annotated.mp4',
        'billing_tsmap.json',
        draw_billing,
        ORANGE,
        'BILLING CAM-02'
    )

    print("""
╔══════════════════════════════════════════════════════╗
║  ✅ BILLING VIDEO DONE                              ║
║                                                     ║
║  output/billing_annotated.mp4   ← bounding boxes ✓ ║
║  output/billing_tsmap.json      ← dashboard sync ✓ ║
║                                                     ║
║  Now run:  python generate_dashboard.py             ║
╚══════════════════════════════════════════════════════╝
""")