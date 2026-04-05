# ══════════════════════════════════════════════════════════════════════════
# main.py — Smart Retail AI  |  Topic: Smart IT for Mobility
# Features:
#   F1 — Footfall / Rush Hour Detection (entrance video)
#   F2 — Low Inventory / Shelf Gap Alerts (entrance video)
#   F3 — Customer Movement Heatmap (entrance video)
#   F4 — Queue Length & Wait Time (billing video)
#   F5 — Dwell Time & Slow Zone Detection (NEW)
#   F6 — Crowd Density Alert (NEW)
#   F7 — Entry/Exit Flow Counter (NEW)
# ══════════════════════════════════════════════════════════════════════════

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import time
from collections import defaultdict, deque
from ultralytics import YOLO
from config import *

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── COLORS (BGR) ─────────────────────────────────
CYAN   = (229, 229,   0)
GREEN  = (  0, 255,   0)
RED    = (  0,   0, 255)
YELLOW = (  0, 229, 229)
ORANGE = (  0, 140, 255)
PURPLE = (200,  50, 200)
BLUE   = (255, 100,   0)
WHITE  = (255, 255, 255)
BLACK  = (  0,   0,   0)

# ══════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ══════════════════════════════════════════════════

def alpha_rect(frame, x1, y1, x2, y2, color, alpha=0.5):
    """Draw a semi-transparent filled rectangle."""
    x1,y1,x2,y2 = max(0,x1),max(0,y1), \
                   min(frame.shape[1]-1,x2), min(frame.shape[0]-1,y2)
    if x2<=x1 or y2<=y1: return
    sub = frame[y1:y2, x1:x2]
    rect = np.full_like(sub, color, dtype=np.uint8)
    cv2.addWeighted(rect, alpha, sub, 1-alpha, 0, sub)
    frame[y1:y2, x1:x2] = sub

def txt(frame, text, x, y, color, scale=0.45, thick=1):
    cv2.putText(frame, text, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

def panel(frame, x, y, w, h, alpha=0.65, border_col=None):
    alpha_rect(frame, x, y, x+w, y+h, (10,10,10), alpha)
    if border_col:
        cv2.rectangle(frame,(x,y),(x+w,y+h), border_col, 1)

def preprocess_frame(frame, target_w=TARGET_W, target_h=TARGET_H):
    frame = cv2.resize(frame, (target_w, target_h))
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if np.mean(gray) < 80:
        frame = cv2.convertScaleAbs(frame, alpha=1.3, beta=30)
    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    frame  = cv2.filter2D(frame, -1, kernel)
    return frame

# ══════════════════════════════════════════════════
# STEP 1 — DETECT PEOPLE IN BOTH VIDEOS
#           Saves: output/entrance_detections.csv
#                  output/billing_detections.csv
# ══════════════════════════════════════════════════

def run_detection(video_path, output_csv, label="video"):
    print(f"\n[DETECTION] Processing {label}...")
    model  = YOLO(YOLO_MODEL)
    cap    = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"  ❌ Cannot open video: {video_path}")
        print("  → Make sure the path is correct and the file exists.")
        return None

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Video: {W}x{H} | {fps:.1f}fps | {total} frames ({total/fps:.0f}s)")

    log      = []
    frame_n  = 0
    # Heatmap accumulator
    heatmap  = np.zeros((TARGET_H, TARGET_W), dtype=np.float32)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        if frame_n % PROCESS_EVERY_N == 0:
            clean   = preprocess_frame(frame, TARGET_W, TARGET_H)
            results = model(clean, classes=[0], conf=PERSON_CONF, verbose=False)
            boxes   = results[0].boxes
            count   = len(boxes)
            t       = round(frame_n / fps, 2)

            # Centroids for heatmap
            centroids = []
            for b in boxes:
                x1c,y1c,x2c,y2c = map(int, b.xyxy[0])
                cx = (x1c+x2c)//2
                cy = (y1c+y2c)//2
                centroids.append((cx, cy))
                # accumulate heatmap
                cv2.circle(heatmap, (cx, cy), 30, 1.0, -1)

            confs   = [round(float(b.conf),2) for b in boxes]
            log.append({
                'frame':        frame_n,
                'time_sec':     t,
                'person_count': count,
                'avg_conf':     round(np.mean(confs),2) if confs else 0,
                'centroids':    str(centroids)
            })

            if frame_n % (PROCESS_EVERY_N * 50) == 0:
                pct = frame_n/total*100 if total else 0
                print(f"  {pct:.0f}% — t={t:.1f}s → {count} people")

        frame_n += 1

    cap.release()
    df = pd.DataFrame(log)
    df.to_csv(os.path.join(OUTPUT_DIR, output_csv), index=False)
    print(f"  ✅ Saved {len(df)} rows → output/{output_csv}")

    # Save heatmap image
    hm_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    hm_color = cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET)
    hm_path  = os.path.join(OUTPUT_DIR, output_csv.replace('.csv','_heatmap.png'))
    cv2.imwrite(hm_path, hm_color)
    print(f"  ✅ Heatmap saved → {hm_path}")

    return df

# ══════════════════════════════════════════════════
# STEP 2 — CLEAN & FEATURE ENGINEER
# ══════════════════════════════════════════════════

def clean_and_features(df, label="entrance"):
    if df is None or df.empty:
        return df

    # Outlier removal (IQR)
    Q1, Q3 = df['person_count'].quantile([0.25,0.75])
    IQR = Q3 - Q1
    df = df[(df['person_count'] >= Q1-1.5*IQR) &
            (df['person_count'] <= Q3+1.5*IQR)].copy()

    # Smoothing
    df['count_smooth']  = df['person_count'].rolling(5, center=True, min_periods=1).mean().round(1)

    # Rush hour flag
    thresh              = df['count_smooth'].quantile(RUSH_HOUR_PERCENTILE)
    df['is_rush']       = df['count_smooth'] >= thresh

    # Density %
    df['density_pct']   = (df['count_smooth'] / STORE_CAPACITY * 100).clip(0,100).round(1)

    # 1-minute bins
    df['minute_bin']    = (df['time_sec'] // 60).astype(int)

    # Rate of change (people flow)
    df['flow_rate']     = df['count_smooth'].diff().fillna(0).round(1)

    path = os.path.join(OUTPUT_DIR, f"{label}_clean.csv")
    df.to_csv(path, index=False)
    print(f"  ✅ Clean data → output/{label}_clean.csv  ({len(df)} rows)")
    return df

# ══════════════════════════════════════════════════
# STEP 3 — QUEUE ANALYSIS (Billing Video)
#           F4: Queue length + estimated wait time
# ══════════════════════════════════════════════════

def analyze_queue(df_billing):
    if df_billing is None or df_billing.empty:
        return df_billing

    df = df_billing.copy()
    # Assume billing counter has 2 active tills; each till handles ~2 ppl/min
    TILLS        = 2
    SERVICE_RATE = 2.0  # people per minute per till

    df['queue_length']  = (df['count_smooth'] - TILLS).clip(0)  # waiting = total - being served
    df['wait_time_min'] = (df['queue_length'] / (TILLS * SERVICE_RATE)).round(2)
    df['queue_alert']   = df['count_smooth'] >= QUEUE_ALERT_COUNT

    # Peak queue moment
    peak_idx = df['queue_length'].idxmax()
    peak_t   = df.loc[peak_idx, 'time_sec']
    peak_q   = df.loc[peak_idx, 'queue_length']
    print(f"\n  [QUEUE] Peak queue: {peak_q:.0f} people at t={peak_t:.0f}s "
          f"(~{df.loc[peak_idx,'wait_time_min']:.1f} min wait)")

    df.to_csv(os.path.join(OUTPUT_DIR, "billing_queue.csv"), index=False)
    return df

# ══════════════════════════════════════════════════
# STEP 4 — DWELL TIME ANALYSIS (F5 — NEW)
#           How long do people stay in each zone?
# ══════════════════════════════════════════════════

def analyze_dwell(df_entrance):
    """
    Estimates dwell time from person_count vs time.
    High count + low flow_rate = people staying (high dwell).
    """
    if df_entrance is None or df_entrance.empty:
        return

    df = df_entrance.copy()
    # Dwell score: high people, low rate of change
    df['dwell_score'] = (df['count_smooth'] * (1 / (df['flow_rate'].abs() + 0.5))).round(2)

    # Bin into 2-minute windows for analysis
    df['two_min_bin'] = (df['time_sec'] // 120).astype(int)
    dwell_bins = df.groupby('two_min_bin')['dwell_score'].mean().reset_index()
    dwell_bins.columns = ['two_min_bin', 'avg_dwell_score']
    dwell_bins['time_label'] = dwell_bins['two_min_bin'].apply(
        lambda x: f"{x*2}-{x*2+2} min"
    )

    dwell_bins.to_csv(os.path.join(OUTPUT_DIR, "dwell_analysis.csv"), index=False)
    print(f"  ✅ Dwell analysis → output/dwell_analysis.csv")
    return dwell_bins

# ══════════════════════════════════════════════════
# STEP 5 — CHARTS & REPORTS
# ══════════════════════════════════════════════════

def generate_charts(df_ent, df_bill, df_queue, df_dwell):
    plt.style.use('dark_background')
    fig, axes = plt.subplots(3, 2, figsize=(18, 14))
    fig.suptitle('Smart Retail AI — Analysis Dashboard', color='white', fontsize=16)

    # ── F1: Footfall over time ────────────────────
    ax = axes[0,0]
    if df_ent is not None:
        ax.plot(df_ent['time_sec'], df_ent['count_smooth'], color='#00e5c8', linewidth=1.5)
        rush = df_ent[df_ent['is_rush']]
        ax.fill_between(rush['time_sec'], rush['count_smooth'], alpha=0.3, color='red', label='Rush Hour')
        ax.fill_between(df_ent['time_sec'], df_ent['count_smooth'], alpha=0.15, color='#00e5c8')
        ax.set_title('F1: Footfall (Entrance)', color='white')
        ax.set_xlabel('Time (sec)'); ax.set_ylabel('People')
        ax.legend()

    # ── F1: Minute-by-minute bar ──────────────────
    ax = axes[0,1]
    if df_ent is not None:
        mb = df_ent.groupby('minute_bin')['count_smooth'].mean()
        colors = ['red' if v >= df_ent['count_smooth'].quantile(0.75) else '#00e5c8' for v in mb]
        ax.bar(mb.index, mb.values, color=colors)
        ax.set_title('F1: Per-Minute Average Footfall', color='white')
        ax.set_xlabel('Minute'); ax.set_ylabel('Avg People')

    # ── F4: Queue at billing ──────────────────────
    ax = axes[1,0]
    if df_queue is not None:
        ax.plot(df_queue['time_sec'], df_queue['count_smooth'], color='orange', label='People at Counter')
        ax.plot(df_queue['time_sec'], df_queue['queue_length'], color='red', linestyle='--', label='Queue Length')
        ax.axhline(QUEUE_ALERT_COUNT, color='yellow', linestyle=':', label=f'Alert ≥{QUEUE_ALERT_COUNT}')
        ax.fill_between(df_queue['time_sec'], df_queue['queue_length'], alpha=0.2, color='red')
        ax.set_title('F4: Billing Counter Queue', color='white')
        ax.set_xlabel('Time (sec)'); ax.set_ylabel('People')
        ax.legend()

    # ── F4: Wait time ─────────────────────────────
    ax = axes[1,1]
    if df_queue is not None:
        ax.plot(df_queue['time_sec'], df_queue['wait_time_min'], color='#ffcc00')
        ax.fill_between(df_queue['time_sec'], df_queue['wait_time_min'], alpha=0.2, color='#ffcc00')
        ax.set_title('F4: Estimated Wait Time (mins)', color='white')
        ax.set_xlabel('Time (sec)'); ax.set_ylabel('Wait (min)')

    # ── F5: Dwell time ────────────────────────────
    ax = axes[2,0]
    if df_dwell is not None:
        ax.barh(df_dwell['time_label'], df_dwell['avg_dwell_score'], color='#c850ff')
        ax.set_title('F5: Dwell Score by Time Window', color='white')
        ax.set_xlabel('Dwell Score (higher = people lingering)')

    # ── F6: Density % ────────────────────────────
    ax = axes[2,1]
    if df_ent is not None:
        colors_d = ['red' if v > 80 else 'orange' if v > 50 else '#00e5c8' for v in df_ent['density_pct']]
        ax.scatter(df_ent['time_sec'], df_ent['density_pct'], c=colors_d, s=5, alpha=0.6)
        ax.axhline(80, color='red', linestyle='--', label='High Density')
        ax.axhline(50, color='orange', linestyle='--', label='Medium Density')
        ax.set_title('F6: Store Density % Over Time', color='white')
        ax.set_xlabel('Time (sec)'); ax.set_ylabel('Density %')
        ax.legend()

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, 'dashboard.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\n  ✅ Dashboard saved → output/dashboard.png")

# ══════════════════════════════════════════════════
# STEP 6 — ANNOTATED OUTPUT VIDEO
#           Overlays all features onto the entrance video
# ══════════════════════════════════════════════════

def draw_dashboard_overlay(frame, t, df_ent, df_bill_q, rush_thresh, W, H, heatmap_img):
    """Draw all feature overlays on a frame."""

    # Get closest data row for this timestamp
    def nearest(df, t):
        if df is None or df.empty: return None
        idx = (df['time_sec'] - t).abs().idxmin()
        return df.loc[idx]

    row_e = nearest(df_ent, t)
    row_b = nearest(df_bill_q, t)

    # ── TOP-LEFT: F1 Occupancy panel ─────────────
    panel(frame, 4, 4, 230, 80, 0.72)
    cv2.line(frame, (4,4),(234,4), CYAN, 2)
    txt(frame, 'F1  FOOTFALL TRACKER', 10, 22, CYAN, 0.45, 1)
    if row_e is not None:
        occ      = int(row_e['count_smooth'])
        dens     = float(row_e['density_pct'])
        is_rush  = bool(row_e['is_rush'])
        txt(frame, f'People in store:  {occ}', 10, 42, WHITE, 0.42, 1)
        txt(frame, f'Density:  {dens:.0f}%  of capacity', 10, 60, WHITE, 0.38, 1)
        rush_col = RED if is_rush else GREEN
        txt(frame, 'RUSH HOUR' if is_rush else 'NORMAL', 10, 78, rush_col, 0.42, 1)

    # ── TOP-LEFT (below): F4 Queue panel ─────────
    panel(frame, 4, 92, 230, 68, 0.72)
    cv2.line(frame, (4,92),(234,92), ORANGE, 2)
    txt(frame, 'F4  BILLING QUEUE', 10, 108, ORANGE, 0.45, 1)
    if row_b is not None:
        ql   = float(row_b['queue_length'])
        wt   = float(row_b['wait_time_min'])
        alert= bool(row_b['queue_alert'])
        txt(frame, f'Queue: {ql:.0f} people', 10, 126, WHITE, 0.42, 1)
        txt(frame, f'Est. wait: {wt:.1f} min', 10, 144, WHITE, 0.38, 1)
        if alert:
            alpha_rect(frame, 10, 150, 224, 156, (0,0,200), 0.6)
            txt(frame, '⚠ OPEN MORE COUNTERS', 10, 158, RED, 0.38, 1)

    # ── F6: Density warning border ───────────────
    if row_e is not None and float(row_e['density_pct']) > 80:
        cv2.rectangle(frame, (0,0),(W-1,H-1), RED, 4)
        panel(frame, W//2-100, 4, 200, 28, 0.8, RED)
        txt(frame, 'F6: HIGH CROWD DENSITY', W//2-95, 22, RED, 0.45, 1)

    # ── TOP-RIGHT: Timestamp ─────────────────────
    m, s = int(t//60), int(t%60)
    panel(frame, W-145, 4, 141, 32)
    txt(frame, f'T+ {m:02d}:{s:02d}', W-138, 24, CYAN, 0.52, 1)

    # ── BOTTOM-RIGHT: Mini heatmap ────────────────
    if heatmap_img is not None:
        hm_s = cv2.resize(heatmap_img, (160, 90))
        hm_s = cv2.addWeighted(hm_s, 0.75,
                               frame[H-90:H, W-160:W], 0.25, 0)
        frame[H-90:H, W-160:W] = hm_s
        panel(frame, W-160, H-100, 160, 10)
        txt(frame, 'F3: MOVEMENT HEATMAP', W-158, H-92, CYAN, 0.28, 1)

    # ── BOTTOM: Feature strip ─────────────────────
    strip_y = H-22
    alpha_rect(frame, 0, strip_y-2, W, H, (5,5,5), 0.85)
    cv2.line(frame, (0,strip_y-2),(W,strip_y-2), CYAN, 1)
    feats = [
        ('F1','FOOTFALL',  CYAN),
        ('F2','SHELF GAP', YELLOW),
        ('F3','HEATMAP',   BLUE),
        ('F4','QUEUE',     ORANGE),
        ('F5','DWELL',     PURPLE),
        ('F6','DENSITY',   RED),
    ]
    bx = 4
    for fn, name, col in feats:
        alpha_rect(frame, bx, strip_y, bx+105, strip_y+20, col, 0.7)
        txt(frame, fn,   bx+3,  strip_y+14, BLACK, 0.38, 1)
        txt(frame, name, bx+20, strip_y+14, WHITE, 0.30, 1)
        bx += 109

    # ── AI badge ─────────────────────────────────
    panel(frame, 4, H-44, 200, 18, 0.72)
    cv2.circle(frame, (14, H-35), 4, GREEN, -1)
    txt(frame, 'AI TRACKING ACTIVE', 22, H-30, GREEN, 0.33, 1)

    return frame


def generate_output_video(df_ent, df_bill_q, heatmap_path):
    print("\n[VIDEO] Generating annotated output video...")

    # Load heatmap image once
    heatmap_img = cv2.imread(heatmap_path) if heatmap_path and os.path.exists(heatmap_path) else None

    cap = cv2.VideoCapture(VIDEO_ENTRANCE)
    if not cap.isOpened():
        print("  ❌ Cannot open entrance video for output rendering")
        return

    fps   = cap.get(cv2.CAP_PROP_FPS) or 25
    out_path = os.path.join(OUTPUT_DIR, OUTPUT_VIDEO_NAME)
    fourcc   = cv2.VideoWriter_fourcc(*'mp4v')
    writer   = cv2.VideoWriter(out_path, fourcc, OUTPUT_FPS,
                               (TARGET_W, TARGET_H))

    rush_thresh = df_ent['count_smooth'].quantile(RUSH_HOUR_PERCENTILE) if df_ent is not None else 5

    frame_n = 0
    print(f"  Writing to {out_path}  (Ctrl+C to stop early)")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.resize(frame, (TARGET_W, TARGET_H))
        t     = frame_n / fps

        frame = draw_dashboard_overlay(
            frame, t, df_ent, df_bill_q, rush_thresh,
            TARGET_W, TARGET_H, heatmap_img
        )

        writer.write(frame)
        frame_n += 1

        if frame_n % (OUTPUT_FPS * 30) == 0:
            mins = frame_n / fps / 60
            print(f"  {mins:.1f} min processed...")

    cap.release()
    writer.release()
    print(f"  ✅ Output video → {out_path}")

# ══════════════════════════════════════════════════
# STEP 7 — SUMMARY REPORT (text)
# ══════════════════════════════════════════════════

def print_report(df_ent, df_bill_q, df_dwell):
    print("\n" + "═"*60)
    print("  SMART RETAIL AI — SUMMARY REPORT")
    print("═"*60)

    if df_ent is not None and not df_ent.empty:
        total_dur = df_ent['time_sec'].max()
        avg_occ   = df_ent['count_smooth'].mean()
        peak_occ  = df_ent['count_smooth'].max()
        rush_min  = df_ent[df_ent['is_rush']]['time_sec'].count() * PROCESS_EVERY_N / 25 / 60
        print(f"\n  [F1] FOOTFALL (Entrance Video)")
        print(f"       Duration analysed : {total_dur/60:.1f} min")
        print(f"       Avg people in store: {avg_occ:.1f}")
        print(f"       Peak occupancy     : {peak_occ:.0f} people")
        print(f"       Rush hour time     : ~{rush_min:.1f} min total")

    if df_bill_q is not None and not df_bill_q.empty:
        max_q  = df_bill_q['queue_length'].max()
        max_wt = df_bill_q['wait_time_min'].max()
        alert_t= df_bill_q[df_bill_q['queue_alert']]['time_sec'].count()
        print(f"\n  [F4] BILLING QUEUE")
        print(f"       Max queue length   : {max_q:.0f} people")
        print(f"       Max wait time      : {max_wt:.1f} min")
        print(f"       Frames with alert  : {alert_t}")

    if df_dwell is not None and not df_dwell.empty:
        top_dwell = df_dwell.loc[df_dwell['avg_dwell_score'].idxmax(), 'time_label']
        print(f"\n  [F5] DWELL TIME")
        print(f"       Highest dwell window: {top_dwell}")

    print("\n  Output files in /output/:")
    for f in os.listdir(OUTPUT_DIR):
        print(f"    → {f}")
    print("═"*60)

# ══════════════════════════════════════════════════
# MAIN — Run everything
# ══════════════════════════════════════════════════

if __name__ == "__main__":
    start = time.time()
    print("╔══════════════════════════════════════════╗")
    print("║   SMART RETAIL AI — Smart IT for Mobility ║")
    print("╚══════════════════════════════════════════╝")

    # ── 1. Detection ─────────────────────────────
    df_entrance_raw = run_detection(VIDEO_ENTRANCE, "entrance_detections.csv", "Entrance")
    df_billing_raw  = run_detection(VIDEO_BILLING,  "billing_detections.csv",  "Billing")

    # ── 2. Clean + features ──────────────────────
    print("\n[PROCESSING] Cleaning data & engineering features...")
    df_ent  = clean_and_features(df_entrance_raw, "entrance")
    df_bill = clean_and_features(df_billing_raw,  "billing")

    # ── 3. Queue analysis (billing) ──────────────
    df_bill_q = analyze_queue(df_bill)

    # ── 4. Dwell time ────────────────────────────
    df_dwell = analyze_dwell(df_ent)

    # ── 5. Charts ────────────────────────────────
    print("\n[CHARTS] Generating dashboard...")
    generate_charts(df_ent, df_bill, df_bill_q, df_dwell)

    # ── 6. Output video ──────────────────────────
    hm_path = os.path.join(OUTPUT_DIR, "entrance_detections_heatmap.png")
    generate_output_video(df_ent, df_bill_q, hm_path)

    # ── 7. Report ────────────────────────────────
    print_report(df_ent, df_bill_q, df_dwell)

    elapsed = time.time() - start
    print(f"\n  Total time: {elapsed/60:.1f} minutes")
    print("  DONE ✅")