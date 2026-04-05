# ══════════════════════════════════════════════════════════════════════════
# billing_zones.py
# 
# WHAT THIS DOES:
#   - Splits billing frame into STAFF ZONE (left) and CUSTOMER ZONE (right)
#   - Staff: tracks how long each person stays = working hours estimate
#   - Customers: queue count, wait time, crowd density
#   - Different colored boxes: GREEN for staff, ORANGE for customers
#
# The dividing line is the counter — set COUNTER_X_RATIO below.
# HOW TO RUN:  python billing_zones.py
# ══════════════════════════════════════════════════════════════════════════

import cv2, numpy as np, pandas as pd, os, json, time
from ultralytics import YOLO
from config import *

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════
# KEY SETTING — where is the counter in the frame?
# Look at your billing video and estimate what fraction
# across the frame the counter sits.
# From your screenshot it looks like roughly 45% from left.
# Adjust this if staff/customer boxes are wrong.
# ══════════════════════════════════════════════════
COUNTER_X_RATIO = 0.45   # counter is at 45% of frame width
                          # LEFT  of this = STAFF zone
                          # RIGHT of this = CUSTOMER zone

# ── COLORS ────────────────────────────────────────
CYAN    = (229, 229,   0)
GREEN   = (  0, 255,   0)   # staff
RED     = (  0,   0, 255)
YELLOW  = (  0, 229, 229)
ORANGE  = (  0, 140, 255)   # customers
PURPLE  = (200,  50, 200)
BLUE    = (255, 100,   0)
WHITE   = (255, 255, 255)
BLACK   = (  0,   0,   0)
TEAL    = (200, 200,   0)

print("Loading YOLO...")
model = YOLO('yolov8n.pt')
print("✅ YOLO ready\n")

print("Loading CSVs...")
df_bill = pd.read_csv(os.path.join(OUTPUT_DIR, 'billing_queue.csv'))
hm_bill = cv2.imread(os.path.join(OUTPUT_DIR, 'billing_detections_heatmap.png'))
print(f"  Billing: {len(df_bill)} rows\n")

# ══════════════════════════════════════════════════
# STAFF TRACKER
# Tracks how long each staff member stays in frame
# Uses simple position-based re-identification:
#   if a new detection is within 80px of a known staff
#   position → it's the same person
# ══════════════════════════════════════════════════
class StaffTracker:
    def __init__(self):
        self.staff = {}        # id → {cx, cy, first_seen, last_seen, total_frames}
        self.next_id = 1
        self.MATCH_DIST = 80   # px — same person if within this distance

    def update(self, staff_boxes, current_time):
        """
        staff_boxes = list of (cx, cy) centroids of people in staff zone
        Returns: list of (cx, cy, staff_id, hours_on_floor)
        """
        matched = []

        for (cx, cy) in staff_boxes:
            best_id   = None
            best_dist = self.MATCH_DIST

            for sid, info in self.staff.items():
                dist = np.sqrt((cx - info['cx'])**2 + (cy - info['cy'])**2)
                if dist < best_dist:
                    best_dist = best_id and best_dist or dist
                    best_dist = dist
                    best_id   = sid

            if best_id is not None:
                # Update existing staff
                self.staff[best_id]['cx']          = cx
                self.staff[best_id]['cy']          = cy
                self.staff[best_id]['last_seen']   = current_time
                self.staff[best_id]['total_frames'] += 1
            else:
                # New staff member detected
                best_id = self.next_id
                self.staff[best_id] = {
                    'cx':           cx,
                    'cy':           cy,
                    'first_seen':   current_time,
                    'last_seen':    current_time,
                    'total_frames': 1,
                }
                self.next_id += 1

            duration = current_time - self.staff[best_id]['first_seen']
            matched.append((cx, cy, best_id, duration))

        return matched

    def get_summary(self):
        """Returns staff working time summary."""
        rows = []
        for sid, info in self.staff.items():
            duration_min = (info['last_seen'] - info['first_seen']) / 60
            rows.append({
                'staff_id':       f'S{sid:02d}',
                'first_seen_sec': round(info['first_seen'], 1),
                'last_seen_sec':  round(info['last_seen'],  1),
                'duration_min':   round(duration_min,       1),
                'duration_hr':    round(duration_min/60,    2),
            })
        return pd.DataFrame(rows)

staff_tracker = StaffTracker()

# ══════════════════════════════════════════════════
# DRAWING HELPERS
# ══════════════════════════════════════════════════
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

def draw_corner_box(frame, x1, y1, x2, y2, col, thickness=2):
    """Draw corner-bracket style bounding box."""
    corner_len = min(20, (x2-x1)//4, (y2-y1)//4)
    cv2.line(frame, (x1,y1), (x1+corner_len,y1), col, thickness)
    cv2.line(frame, (x1,y1), (x1,y1+corner_len), col, thickness)
    cv2.line(frame, (x2,y1), (x2-corner_len,y1), col, thickness)
    cv2.line(frame, (x2,y1), (x2,y1+corner_len), col, thickness)
    cv2.line(frame, (x1,y2), (x1+corner_len,y2), col, thickness)
    cv2.line(frame, (x1,y2), (x1,y2-corner_len), col, thickness)
    cv2.line(frame, (x2,y2), (x2-corner_len,y2), col, thickness)
    cv2.line(frame, (x2,y2), (x2,y2-corner_len), col, thickness)
    cv2.rectangle(frame, (x1,y1), (x2,y2), col, 1)

# ══════════════════════════════════════════════════
# MAIN DRAW FUNCTION
# ══════════════════════════════════════════════════
def draw_billing_zones(frame, t, all_boxes):
    W, H       = TARGET_W, TARGET_H
    counter_x  = int(W * COUNTER_X_RATIO)

    row   = nearest_row(df_bill, t)
    ql    = float(row['queue_length'])  if row is not None else 0.0
    wt    = float(row['wait_time_min']) if row is not None else 0.0
    alert = bool(row['queue_alert'])    if row is not None else False

    # ── ZONE DIVIDER LINE ─────────────────────────
    # Subtle dashed vertical line at counter position
    for dy in range(0, H, 20):
        cv2.line(frame, (counter_x, dy), (counter_x, min(dy+10, H)), WHITE, 1)

    # Zone labels at top
    alpha_rect(frame, 0,          0, counter_x,  22, (0,80,0),   0.6)
    alpha_rect(frame, counter_x,  0, W,           22, (0,60,120), 0.6)
    txt(frame, 'STAFF ZONE',    10,          15, GREEN,  0.40, 1)
    txt(frame, 'CUSTOMER ZONE', counter_x+8, 15, ORANGE, 0.40, 1)

    # ── SEPARATE BOXES INTO STAFF vs CUSTOMER ─────
    staff_boxes    = []   # (x1,y1,x2,y2,conf) — center is LEFT of counter
    customer_boxes = []   # (x1,y1,x2,y2,conf) — center is RIGHT of counter

    for (x1,y1,x2,y2,conf,pid) in all_boxes:
        cx = (x1+x2)/2
        if cx < counter_x:
            staff_boxes.append((x1,y1,x2,y2,conf))
        else:
            customer_boxes.append((x1,y1,x2,y2,conf))

    # ── DRAW STAFF BOXES (GREEN) ──────────────────
    staff_centroids = []
    for i, (x1,y1,x2,y2,conf) in enumerate(staff_boxes):
        x1,y1,x2,y2 = int(x1),int(y1),int(x2),int(y2)
        alpha_rect(frame, x1,y1,x2,y2, GREEN, 0.07)
        draw_corner_box(frame, x1,y1,x2,y2, GREEN)

        cx, cy = (x1+x2)//2, (y1+y2)//2
        staff_centroids.append((cx, cy))
        cv2.circle(frame, (cx,cy), 3, GREEN, -1)

    # Update staff tracker
    tracked_staff = staff_tracker.update(staff_centroids, t)

    # Draw staff labels with time on floor
    for (cx, cy, sid, duration) in tracked_staff:
        dur_min = int(duration // 60)
        dur_sec = int(duration % 60)
        label   = f"Staff S{sid:02d}  {dur_min:02d}:{dur_sec:02d}"
        lbl_w   = len(label)*7+8
        lbl_x   = max(cx - lbl_w//2, 0)
        lbl_y   = max(cy - 40, 22)
        alpha_rect(frame, lbl_x, lbl_y, lbl_x+lbl_w, lbl_y+16, (0,0,0), 0.8)
        cv2.rectangle(frame, (lbl_x,lbl_y), (lbl_x+lbl_w,lbl_y+16), GREEN, 1)
        txt(frame, label, lbl_x+3, lbl_y+11, GREEN, 0.30, 1)

    # ── DRAW CUSTOMER BOXES (ORANGE) ──────────────
    for i, (x1,y1,x2,y2,conf) in enumerate(customer_boxes):
        x1,y1,x2,y2 = int(x1),int(y1),int(x2),int(y2)
        col = RED if conf < 0.5 else YELLOW if conf < 0.65 else ORANGE
        alpha_rect(frame, x1,y1,x2,y2, col, 0.08)
        draw_corner_box(frame, x1,y1,x2,y2, col)

        cx, cy = (x1+x2)//2, (y1+y2)//2
        cv2.circle(frame, (cx,cy), 3, col, -1)

        label = f"Customer #{i+1}  {conf*100:.0f}%"
        lbl_w = len(label)*7+8
        lbl_x = max(cx - lbl_w//2, counter_x)
        lbl_y = max(y1 - 18, 22)
        alpha_rect(frame, lbl_x, lbl_y, lbl_x+lbl_w, lbl_y+16, (0,0,0), 0.8)
        cv2.rectangle(frame, (lbl_x,lbl_y), (lbl_x+lbl_w,lbl_y+16), col, 1)
        txt(frame, label, lbl_x+3, lbl_y+11, col, 0.30, 1)

    # ── STAFF PANEL (top-left) ────────────────────
    n_staff = len(staff_boxes)
    panel(frame, 4, 26, 240, 100, border_col=GREEN)
    cv2.line(frame, (4,26), (244,26), GREEN, 2)
    txt(frame, 'STAFF MONITOR',         10, 44,  GREEN,  0.42, 1)
    txt(frame, f'Staff on floor: {n_staff}', 10, 62,  WHITE,  0.40, 1)

    # Show individual staff times
    y_off = 80
    for (cx, cy, sid, duration) in tracked_staff[:3]:   # max 3 lines
        dur_min = int(duration // 60)
        dur_sec = int(duration % 60)
        col     = YELLOW if duration > 1800 else GREEN   # yellow if >30 min
        txt(frame, f'  S{sid:02d}: {dur_min:02d}:{dur_sec:02d} on floor',
            10, y_off, col, 0.33, 1)
        y_off += 14

    # ── CUSTOMER / QUEUE PANEL (below staff panel) ─
    n_cust = len(customer_boxes)
    qc     = RED if ql>=5 else YELLOW if ql>=3 else GREEN
    panel(frame, 4, 130, 240, 120, border_col=ORANGE)
    cv2.line(frame, (4,130), (244,130), ORANGE, 2)
    txt(frame, 'CUSTOMER QUEUE',             10, 148, ORANGE, 0.42, 1)
    txt(frame, f'Customers visible: {n_cust}', 10, 166, WHITE,  0.40, 1)
    txt(frame, f'Queue length: {ql:.0f}',      10, 184, qc,     0.40, 1)
    txt(frame, f'Est. wait: {wt:.1f} min',     10, 202, WHITE,  0.38, 1)

    # Queue bar
    cv2.rectangle(frame, (10,210), (235,220), (40,40,40), -1)
    qbw = int(min(ql,10)/10*225)
    if qbw > 0:
        cv2.rectangle(frame, (10,210), (10+qbw,220), qc, -1)

    if alert:
        panel(frame, 4, 254, 240, 20, 0.85, RED)
        txt(frame, '⚠ OPEN MORE COUNTERS', 10, 268, RED, 0.40, 1)

    # ── CROWD DENSITY (right side) ────────────────
    total_people = n_staff + n_cust
    density_pct  = min(total_people / STORE_CAPACITY * 100, 100)
    dc = RED if density_pct>80 else ORANGE if density_pct>50 else GREEN

    panel(frame, W-220, 26, 216, 70, border_col=CYAN)
    txt(frame, 'CROWD DENSITY',         W-212, 44, CYAN,  0.40, 1)
    txt(frame, f'Total: {total_people} people', W-212, 62, WHITE, 0.40, 1)
    cv2.rectangle(frame, (W-212,68), (W-12,78), (40,40,40), -1)
    dbw = int(density_pct/100*200)
    if dbw > 0:
        cv2.rectangle(frame, (W-212,68), (W-212+dbw,78), dc, -1)
    txt(frame, f'{density_pct:.0f}%', W-45, 62, dc, 0.36, 1)

    # ── TIMESTAMP ─────────────────────────────────
    m, s = int(t//60), int(t%60)
    panel(frame, W-220, 100, 216, 28)
    txt(frame, f'T+ {m:02d}:{s:02d}', W-210, 118, ORANGE, 0.50, 1)

    # ── MINI HEATMAP ──────────────────────────────
    if hm_bill is not None:
        hms = cv2.resize(hm_bill, (180, 100))
        frame[H-100:H, W-180:W] = cv2.addWeighted(
            hms, 0.78, frame[H-100:H, W-180:W], 0.22, 0)
        panel(frame, W-182, H-112, 182, 12)
        txt(frame, 'F3: MOVEMENT HEATMAP', W-180, H-103, CYAN, 0.27, 1)

    # ── ALERT BORDER ──────────────────────────────
    if alert:
        cv2.rectangle(frame, (0,0), (W-1,H-1), RED, 4)

    # ── QUEUE HISTORY BAR ─────────────────────────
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

    # ── FEATURE STRIP ─────────────────────────────
    sy = H-22
    alpha_rect(frame, 0, sy-2, W, H, (5,5,5), 0.85)
    cv2.line(frame, (0,sy-2), (W,sy-2), ORANGE, 1)
    features = [
        ('F4','QUEUE',        ORANGE),
        ('F4','WAIT TIME',    YELLOW),
        ('F3','HEATMAP',      BLUE),
        ('NEW','STAFF TRACK', GREEN),
        ('NEW','ZONE DETECT', CYAN),
    ]
    bx = 4
    for fn, nm, col in features:
        alpha_rect(frame, bx, sy, bx+130, sy+20, col, 0.7)
        txt(frame, fn, bx+3,  sy+14, BLACK, 0.35, 1)
        txt(frame, nm, bx+22, sy+14, WHITE, 0.28, 1)
        bx += 134

    # ── AI BADGE ──────────────────────────────────
    panel(frame, 4, H-44, 210, 18, 0.72)
    cv2.circle(frame, (14, H-35), 4, GREEN, -1)
    txt(frame, 'ZONE AI ACTIVE', 22, H-30, GREEN, 0.33, 1)

    return frame


# ══════════════════════════════════════════════════
# STREAMING VIDEO MAKER
# ══════════════════════════════════════════════════
def make_billing_zones_video():
    print(f"\n{'='*55}")
    print(f"  BILLING — ZONE DETECTION (Staff + Customer)")
    print(f"{'='*55}")

    cap = cv2.VideoCapture(VIDEO_BILLING)
    if not cap.isOpened():
        print(f"  ❌ Cannot open: {VIDEO_BILLING}")
        return

    src_fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    src_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_dur   = src_total / src_fps
    print(f"  {src_fps:.1f}fps | {src_total} frames | {src_dur/60:.1f}min")
    print(f"  Counter divider at x = {int(TARGET_W * COUNTER_X_RATIO)}px "
          f"({COUNTER_X_RATIO*100:.0f}% of width)\n")

    SKIP_N     = 3
    YOLO_EVERY = 24
    DETECT_W, DETECT_H = 640, 360

    out_path = os.path.join(OUTPUT_DIR, 'billing_zones.mp4')
    map_path = os.path.join(OUTPUT_DIR, 'billing_zones_tsmap.json')

    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*'mp4v'),
        OUTPUT_FPS,
        (TARGET_W, TARGET_H)
    )

    print(f"  Output → {out_path}")
    print(f"  ⚠  Takes ~30 min. Leave it running.\n")

    tsmap        = {}
    cached_boxes = []
    out_idx      = 0
    src_idx      = 0
    t0           = time.time()

    # Log rows for staff summary CSV
    staff_log = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if src_idx % SKIP_N != 0:
            src_idx += 1
            continue

        orig_t = src_idx / src_fps
        frame  = cv2.resize(frame, (TARGET_W, TARGET_H)).copy()

        if out_idx % YOLO_EVERY == 0:
            small   = cv2.resize(frame, (DETECT_W, DETECT_H))
            results = model(small, classes=[0], conf=0.35, verbose=False)
            cached_boxes = []
            for j, box in enumerate(results[0].boxes):
                x1,y1,x2,y2 = box.xyxy[0].tolist()
                conf         = float(box.conf[0])
                x1 = x1/DETECT_W*TARGET_W
                y1 = y1/DETECT_H*TARGET_H
                x2 = x2/DETECT_W*TARGET_W
                y2 = y2/DETECT_H*TARGET_H
                cached_boxes.append((x1,y1,x2,y2,conf,j+1))

            # Log staff count every second
            counter_x = int(TARGET_W * COUNTER_X_RATIO)
            n_staff   = sum(1 for (x1,y1,x2,y2,c,p) in cached_boxes
                           if (x1+x2)/2 < counter_x)
            n_cust    = sum(1 for (x1,y1,x2,y2,c,p) in cached_boxes
                           if (x1+x2)/2 >= counter_x)
            staff_log.append({
                'time_sec':   round(orig_t, 1),
                'n_staff':    n_staff,
                'n_customers': n_cust,
            })

        frame = draw_billing_zones(frame, orig_t, cached_boxes)
        writer.write(frame)

        tsmap[round(out_idx/OUTPUT_FPS, 3)] = round(orig_t, 3)
        out_idx += 1
        src_idx += 1

        if out_idx % (OUTPUT_FPS * 10) == 0:
            out_min = out_idx/OUTPUT_FPS/60
            elapsed = time.time()-t0
            pct     = src_idx/max(src_total,1)
            eta     = (elapsed/max(pct,0.01))*(1-pct)/60
            print(f"  out={out_min:.1f}min | src={orig_t/60:.1f}min | "
                  f"{elapsed/60:.1f}min elapsed | ETA ~{eta:.0f}min")

    cap.release()
    writer.release()

    # Save timestamp map
    with open(map_path, 'w') as f:
        json.dump(tsmap, f)

    # Save staff presence log
    df_slog = pd.DataFrame(staff_log)
    df_slog.to_csv(os.path.join(OUTPUT_DIR, 'staff_presence_log.csv'), index=False)
    print(f"  ✅ Staff presence log saved")

    # Save staff working time summary
    df_summary = staff_tracker.get_summary()
    if not df_summary.empty:
        df_summary.to_csv(os.path.join(OUTPUT_DIR, 'staff_hours_summary.csv'), index=False)
        print(f"\n  ── STAFF HOURS SUMMARY ──────────────────")
        print(df_summary.to_string(index=False))

    total = time.time()-t0
    print(f"\n  ✅ Video  → {out_path}")
    print(f"  ✅ Tsmap  → {map_path}")
    print(f"  ⏱  Time   : {total/60:.1f} min")


# ══════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════
if __name__ == '__main__':
    print("""
╔══════════════════════════════════════════════════════╗
║   RETAILYTIX — Billing Zone Detection               ║
║   Staff (left) vs Customer (right) separation       ║
╚══════════════════════════════════════════════════════╝
""")
    print(f"  ℹ  Counter divider ratio: {COUNTER_X_RATIO}")
    print(f"  ℹ  If wrong, open billing_zones.py and adjust COUNTER_X_RATIO")
    print(f"  ℹ  0.45 = counter is 45% from left edge of frame\n")

    make_billing_zones_video()

    print("""
╔══════════════════════════════════════════════════════╗
║  ✅ DONE                                            ║
║                                                     ║
║  output/billing_zones.mp4        ← zone video      ║
║  output/staff_presence_log.csv   ← per-second log  ║
║  output/staff_hours_summary.csv  ← total hours     ║
║  output/billing_zones_tsmap.json ← dashboard sync  ║
╚══════════════════════════════════════════════════════╝
""")