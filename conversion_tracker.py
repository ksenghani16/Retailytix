# conversion_tracker.py
# Run this script separately to generate conversion.json
# Usage: python conversion_tracker.py

import cv2
import json
import numpy as np
from ultralytics import YOLO# ══════════════════════════════════════════════════════════════════════════
# generate_dashboard.py  —  RETAILYTIX with CONVERSION RATE
# Smart IT for Mobility | Admin Live CCTV Dashboard
# RUN:   python generate_dashboard.py
# OPEN:  http://127.0.0.1:9000/retailytix_FINAL.html
# ══════════════════════════════════════════════════════════════════════════
import subprocess, sys
import pandas as pd, json, numpy as np, os
from config import OUTPUT_DIR

# ── AUTO-RUN ML MODULES ──────────────────────────────────────────
print("\nRunning ML modules...")
for script, desc in [
    ("inventory_module.py", "Inventory + restock prediction"),
    ("ml_predictor.py",     "Rush hour prediction"),
    ("alert_engine.py",     "Anomaly detection + staff alerts"),
]:
    print(f"  -> {desc}...")
    r = subprocess.run([sys.executable, script], capture_output=True, text=True)
    print(f"  {'OK' if r.returncode==0 else 'WARN'} {script}")

def load_csv(*paths):
    for p in paths:
        full = os.path.join(OUTPUT_DIR, p)
        if os.path.exists(full):
            try:
                df = pd.read_csv(full)
                print(f"  OK  {p}  ({len(df)} rows)")
                return df
            except Exception as e:
                print(f"  ERR {p}: {e}")
    print(f"  --- not found: {paths}")
    return pd.DataFrame()

def load_json(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    try:
        with open(path) as f: 
            d = json.load(f)
        if isinstance(d, dict):
            return d
        pairs = sorted([[float(k), float(v)] for k, v in d.items()])
        print(f"  OK  {filename}  ({len(pairs)} entries)")
        return pairs
    except:
        print(f"  --- {filename} not found")
        return [] if filename.endswith('.json') else {}

print("\n" + "="*55)
print("  RETAILYTIX — Loading output/ files")
print("="*55)

df_ent   = load_csv('entrance_realtime.csv',  'entrance_clean.csv')
df_bill  = load_csv('billing_realtime.csv',   'billing_queue.csv')
df_dwl   = load_csv('dwell_analysis.csv')
df_inv   = load_csv('inventory_feed.csv')
df_rest  = load_csv('restock_schedule.csv')
df_sh    = load_csv('staff_hours_summary.csv')
df_sl    = load_csv('staff_presence_log.csv')
df_anom  = load_csv('anomaly_report.csv')
df_rush  = load_csv('rush_predictions.csv')
df_srelo = load_csv('staff_reallocation.csv')
tsmap1   = load_json('entrance_tsmap.json')
tsmap2   = load_json('billing_tsmap.json')
tsmap_bz = load_json('billing_zones_tsmap.json')

# ── LOAD CONVERSION DATA ──────────────────────────────────────────
conv_data = load_json('conversion.json')
if conv_data and isinstance(conv_data, dict):
    conv_rate = conv_data.get('current_conversion', 0)
    conv_entered = conv_data.get('entered_total', 0)
    conv_billed = conv_data.get('billed_total', 0)
    conv_history = conv_data.get('history', [])
    conv_labels = conv_data.get('labels', [])
    conv_timestamps = conv_data.get('timestamps', [])  # raw seconds
    conv_peak = conv_data.get('peak_conversion', 0)
    conv_avg = conv_data.get('avg_conversion', 0)
else:
    conv_rate = 0
    conv_entered = 0
    conv_billed = 0
    conv_history = []
    conv_labels = []
    conv_timestamps = []
    conv_peak = 0
    conv_avg = 0

print("="*55)

def fmt(t):
    t = float(t)
    return f"{int(t//3600):02d}:{int((t%3600)//60):02d}:{int(t%60):02d}"

def safe_col(df, col):
    if df.empty or col not in df.columns: return []
    return [round(float(x), 3) for x in df[col]]

def safe_bool(df, col):
    if df.empty or col not in df.columns: return []
    return [1 if x in [True,'True',1,'1'] else 0 for x in df[col]]

OT  = safe_col(df_ent, 'time_sec')
OC  = safe_col(df_ent, 'count_smooth')
OR_ = safe_bool(df_ent, 'is_rush')
OD  = safe_col(df_ent, 'density_pct')
OF  = safe_col(df_ent, 'flow_rate')
has_rt1 = not df_ent.empty and 'real_time_str' in df_ent.columns
OL = df_ent['real_time_str'].tolist() if has_rt1 else [fmt(t) for t in OT]
START_ENT = OL[0] if OL else '--:--'
END_ENT   = OL[-1] if OL else '--:--'
peak_occ   = int(max(OC, default=0))
avg_occ    = round(sum(OC)/len(OC), 1) if OC else 0
peak_t_idx = OC.index(max(OC)) if OC else 0
peak_lbl   = OL[peak_t_idx] if OL else '--:--'
rush_pct   = round(sum(OR_)/len(OR_)*100, 1) if OR_ else 0
peak_dens  = round(max(OD, default=0), 1)
rush_thresh= sorted(OC)[int(len(OC)*0.75)] if len(OC) > 4 else 5.0

QT  = safe_col(df_bill, 'time_sec')
QC  = safe_col(df_bill, 'count_smooth')
QL  = safe_col(df_bill, 'queue_length')
QW  = safe_col(df_bill, 'wait_time_min')
QA  = safe_bool(df_bill, 'queue_alert')
has_rt2 = not df_bill.empty and 'real_time_str' in df_bill.columns
QLL = df_bill['real_time_str'].tolist() if has_rt2 else [fmt(t) for t in QT]
START_BILL = QLL[0] if QLL else '--:--'
END_BILL   = QLL[-1] if QLL else '--:--'
max_q  = round(max(QL, default=0), 1)
max_wt = round(max(QW, default=0), 1)
avg_q  = round(sum(QL)/len(QL), 1) if QL else 0

DL = df_dwl['time_label'].tolist() if not df_dwl.empty else []
DS = safe_col(df_dwl, 'avg_dwell_score')
top_dwell = (df_dwl.loc[df_dwl['avg_dwell_score'].idxmax(),'time_label'] if not df_dwl.empty else 'N/A')

inv_data = []
if not df_inv.empty:
    for prod in df_inv['product'].unique():
        last = df_inv[df_inv['product']==prod].iloc[-1]
        inv_data.append({'product':str(last['product']),'category':str(last.get('category','--')),
            'fill_pct':round(float(last['fill_pct'])*100,1),'stock':int(last['stock_units']),'status':str(last['status'])})

restock_data = []
if not df_rest.empty:
    for _, r in df_rest.iterrows():
        restock_data.append({'product':str(r['product']),'fill_pct':round(float(r['current_fill_pct']),1),
            'urgency':str(r['restock_urgency']),'empty_min':int(r.get('predicted_empty_min',999))})

staff_data = []
if not df_sh.empty:
    for _, r in df_sh.iterrows():
        staff_data.append({'id':str(r['staff_id']),'dur_min':round(float(r['duration_min']),1),
            'dur_hr':round(float(r['duration_hr']),2),'first':round(float(r['first_seen_sec']),0),'last':round(float(r['last_seen_sec']),0)})

staff_log = []
if not df_sl.empty and 'time_sec' in df_sl.columns:
    for _, r in df_sl.iterrows():
        staff_log.append({'t':round(float(r['time_sec']),2),'ns':int(r.get('n_staff',0)),'nc':int(r.get('n_customers',0))})

n_anom  = int((df_anom['anomaly']==-1).sum())      if not df_anom.empty and 'anomaly' in df_anom.columns else 0
n_rush  = int(df_rush['predicted_rush'].sum())      if not df_rush.empty and 'predicted_rush' in df_rush.columns else 0
n_srelo = int(df_srelo['extra_staff_needed'].sum()) if not df_srelo.empty and 'extra_staff_needed' in df_srelo.columns else 0

rush_acc = 0
if not df_rush.empty and 'predicted_rush' in df_rush.columns and 'is_rush' in df_rush.columns:
    match = (df_rush['predicted_rush'].astype(int) == df_rush['is_rush'].astype(int)).sum()
    rush_acc = round(match / len(df_rush) * 100, 1)

anom_details = []
if not df_anom.empty and 'anomaly' in df_anom.columns:
    for _, r in df_anom[df_anom['anomaly']==-1].head(6).iterrows():
        anom_details.append({'t':round(float(r.get('time_sec',0)),1),'c':round(float(r.get('count_smooth',0)),1),'d':round(float(r.get('density_pct',0)),1)})

initial_alerts = []
if rush_pct > 25:
    initial_alerts.append({'t':'rush','l':'Rush Hour','m':f'High activity: {rush_pct}% of session was rush hour. Peak {peak_occ} people at {peak_lbl}.'})
if max_q >= 5:
    initial_alerts.append({'t':'queue','l':'Queue Alert','m':f'Queue reached {max_q:.0f} people. Max wait time {max_wt} min.'})
if peak_dens > 60:
    initial_alerts.append({'t':'crowd','l':'Overcrowding Alert','m':f'Density exceeded {peak_dens:.0f}% of store capacity.'})
if n_anom > 0:
    initial_alerts.append({'t':'anom','l':'Anomaly Detected','m':f'AI detected {n_anom} unusual footfall patterns in this session.'})
if n_srelo > 0:
    initial_alerts.append({'t':'staff','l':'Staff Reallocation','m':f'Extra staff needed at billing for {n_srelo} minutes this session.'})
if conv_rate < 30 and conv_entered > 10:
    initial_alerts.append({'t':'info','l':'Low Conversion','m':f'Conversion rate at {conv_rate}% — only {conv_billed}/{conv_entered} customers reached billing.'})
for item in inv_data:
    if item['status'] == 'CRITICAL':
        initial_alerts.append({'t':'inv_crit','l':'Restock Now','m':f"{item['product']} critically low — only {item['fill_pct']}% remaining."})
    elif item['status'] == 'LOW':
        initial_alerts.append({'t':'inv_low','l':'Low Stock','m':f"{item['product']} running low — {item['fill_pct']}% remaining."})
if not initial_alerts:
    initial_alerts.append({'t':'ok','l':'All Clear','m':'Store operating normally. No alerts.'})

V1  = 'entrance_web.mp4'
V2  = 'billing_zones_web.mp4'
HV1 = os.path.exists(os.path.join(OUTPUT_DIR, V1))
HV2 = os.path.exists(os.path.join(OUTPUT_DIR, V2))

def vtag(fname, cam_id, exists):
    lbl = f'CAM-0{cam_id} ' + ('ENTRANCE' if cam_id==1 else 'BILLING')
    if exists:
        return (f'<video id="v{cam_id}" muted playsinline controls preload="auto" '
                f'style="position:absolute;top:0;left:0;width:100%;height:100%;object-fit:contain;background:#020608">'
                f'<source src="{fname}" type="video/mp4"></video>')
    return (f'<div style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;'
            f'color:#1e3045;font-size:12px;flex-direction:column;gap:8px">'
            f'<span style="font-size:32px">X</span><span>{lbl} - video not found</span></div>')

D = dict(OT=OT,OC=OC,OR=OR_,OD=OD,OF=OF,OL=OL,QT=QT,QC=QC,QL=QL,QW=QW,QA=QA,QLL=QLL,DL=DL,DS=DS,
    PK=peak_occ,AV=avg_occ,PTL=peak_lbl,RP=rush_pct,PD=peak_dens,RT=rush_thresh,
    MQ=max_q,MW=max_wt,AQ=avg_q,TD=top_dwell,AL=initial_alerts,INV=inv_data,RS=restock_data,
    STAFF=staff_data,SL=staff_log,NA=n_anom,NR=n_rush,NSA=n_srelo,RUSH_ACC=rush_acc,ANOM_D=anom_details,
    TM1=tsmap1,TM2=tsmap2,TMBZ=tsmap_bz,HV1=HV1,HV2=HV2,SE=START_ENT,EE=END_ENT,SB=START_BILL,EB=END_BILL,
    CONV_RATE=conv_rate,CONV_ENTERED=conv_entered,CONV_BILLED=conv_billed,
    CONV_HISTORY=conv_history,CONV_LABELS=conv_labels,CONV_TIMESTAMPS=conv_timestamps,
    CONV_PEAK=conv_peak,CONV_AVG=conv_avg)

V1_HTML = vtag(V1, 1, HV1)
V2_HTML = vtag(V2, 2, HV2)
DATA_JS = json.dumps(D)

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RETAILYTIX - Smart Analytics Dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></script>
<style>
:root{
  --bg:#030810;--panel:#091018;--p2:#0d1825;--b:#0f1923;--b2:#162840;
  --ac:#00e5b0;--ac2:#00b890;--ye:#f5a623;--re:#ff3355;
  --gr:#00d97e;--or:#ff6820;--pu:#9b59ff;--bl:#3d8bff;
  --wh:#cce8ff;--tx:#5a8098;--mu:#1e3248;
}
*{margin:0;padding:0;box-sizing:border-box}
html,body{height:100%;overflow:hidden;background:var(--bg);color:var(--tx);font-family:'Segoe UI',system-ui,sans-serif;letter-spacing:0.3px}

/* ─── TOP BAR ─────────────────────────────────────────────── */
.topbar{display:flex;align-items:center;justify-content:space-between;padding:0 22px;height:52px;flex-shrink:0;
  background:linear-gradient(90deg,#030810 0%,#0d1825 50%,#030810 100%);
  border-bottom:2px solid rgba(0,229,176,.25);box-shadow:0 8px 32px rgba(0,0,0,.8),inset 0 1px 0 rgba(0,229,176,.1)}
.logo{font-size:24px;font-weight:900;letter-spacing:4px;color:var(--wh);text-shadow:0 0 30px rgba(0,229,176,.4)}
.logo b{color:var(--ac);text-shadow:0 0 20px rgba(0,229,176,.6)}
.logo-sub{font-size:7px;color:var(--mu);letter-spacing:2.5px;margin-top:2px;text-transform:uppercase}
.tc{text-align:center}
.tt{font-size:14px;font-weight:700;letter-spacing:2.5px;color:var(--wh);text-shadow:0 0 15px rgba(0,229,176,.2)}
.ts{font-size:8px;color:var(--mu);margin-top:3px;letter-spacing:1px}
.pill{display:flex;align-items:center;gap:7px;background:linear-gradient(135deg,rgba(0,229,176,.12),rgba(0,229,176,.05));
  border:1.5px solid rgba(0,229,176,.4);border-radius:22px;padding:6px 14px;font-size:8px;color:var(--ac);
  box-shadow:0 6px 20px rgba(0,229,176,.15),inset 0 1px 0 rgba(0,229,176,.2)}
.blink{width:7px;height:7px;border-radius:50%;background:var(--gr);box-shadow:0 0 12px rgba(0,217,126,.8);animation:bl 1.4s infinite}
@keyframes bl{0%,100%{opacity:1}50%{opacity:.3}}
.ebtn{padding:8px 18px;background:linear-gradient(135deg,var(--ac),var(--ac2));color:#000;border:none;
  border-radius:8px;font-weight:700;cursor:pointer;font-size:11px;box-shadow:0 8px 20px rgba(0,229,176,.35);
  transition:all .2s;text-shadow:0 1px 2px rgba(0,0,0,.3);letter-spacing:0.5px}
.ebtn:hover{transform:translateY(-2px);box-shadow:0 12px 28px rgba(0,229,176,.45)}
.ml-btn{padding:8px 18px;background:linear-gradient(135deg,rgba(155,89,255,.25),rgba(155,89,255,.12));
  color:var(--pu);border:1.5px solid rgba(155,89,255,.5);border-radius:8px;font-weight:700;cursor:pointer;
  font-size:11px;box-shadow:0 6px 16px rgba(155,89,255,.2);transition:all .2s;letter-spacing:0.5px}
.ml-btn:hover{background:linear-gradient(135deg,rgba(155,89,255,.4),rgba(155,89,255,.25));box-shadow:0 8px 24px rgba(155,89,255,.35)}

/* ─── SESSION BAR ─────────────────────────────────────────── */
.sbar{display:flex;align-items:center;justify-content:center;gap:20px;
  background:linear-gradient(90deg,rgba(0,229,176,.04),rgba(0,229,176,.02));border-bottom:1.5px solid rgba(0,229,176,.2);
  height:28px;flex-shrink:0;font-size:8px;font-family:monospace;padding:0 16px;box-shadow:inset 0 1px 0 rgba(0,229,176,.1)}
.sl{color:var(--mu);text-transform:uppercase;letter-spacing:1px} .sv{color:var(--ac);font-weight:800;font-size:10px} .sv.or{color:var(--or)}
.sp{width:1px;height:14px;background:rgba(0,229,176,.2)}
.rtb{font-size:10px;font-weight:800;font-family:monospace;padding:2px 11px;border-radius:5px;
  background:rgba(0,229,176,.12);border:1px solid rgba(0,229,176,.4);color:var(--ac);box-shadow:0 2px 8px rgba(0,229,176,.1)}
.rtb.or{background:rgba(255,104,32,.12);border-color:rgba(255,104,32,.4);color:var(--or);box-shadow:0 2px 8px rgba(255,104,32,.1)}

/* ─── METRICS BAR ─────────────────────────────────────────── */
.mbar{display:grid;grid-template-columns:repeat(8,1fr);height:72px;
  border-bottom:1.5px solid rgba(0,229,176,.15);flex-shrink:0;gap:2px;background:linear-gradient(180deg,rgba(0,229,176,.03),rgba(0,0,0,.2));box-shadow:inset 0 1px 0 rgba(0,229,176,.08)}
.mc{background:linear-gradient(135deg,#0d1825 0%,#091018 100%);padding:8px 12px;
  display:flex;flex-direction:column;justify-content:center;position:relative;overflow:hidden;
  border:1px solid rgba(0,229,176,.15);border-radius:6px;margin:2px;box-shadow:0 6px 20px rgba(0,0,0,.5),inset 0 1px 0 rgba(0,229,176,.1)}
.mc::before{content:'';position:absolute;top:0;left:0;right:0;height:2.5px;
  background:linear-gradient(90deg,transparent,var(--ac),transparent);opacity:.5}
.mlb{font-size:7px;color:var(--mu);letter-spacing:1.5px;text-transform:uppercase;margin-bottom:3px;font-weight:600}
.mv{font-size:26px;font-weight:800;color:var(--ac);line-height:0.95;text-shadow:0 0 20px rgba(0,229,176,.4)}
.mv .u{font-size:8px;color:var(--mu);font-weight:400;margin-left:2px}
.msub{font-size:7px;color:var(--mu);margin-top:2px;letter-spacing:0.5px}

/* ─── MAIN BODY ───────────────────────────────────────────── */
/* Layout: 3 main cols + right panel. Videos bigger → taller rows */
.body{flex:1;display:grid;overflow:hidden;gap:3px;
  background:linear-gradient(135deg,rgba(3,8,16,.5),rgba(15,25,35,.3));
  grid-template-columns:1fr 1fr 1fr 295px;
  grid-template-rows:1.25fr 1fr;
  padding:3px}

.pn{background:linear-gradient(135deg,#091018,#030810);overflow:hidden;
  display:flex;flex-direction:column;min-height:0;border:1.5px solid rgba(0,229,176,.12);
  border-radius:8px;box-shadow:0 15px 40px rgba(0,0,0,.6),inset 0 1px 0 rgba(0,229,176,.08)}
.ph{display:flex;align-items:center;justify-content:space-between;
  padding:8px 14px;border-bottom:1.5px solid rgba(0,229,176,.1);height:34px;flex-shrink:0;
  background:rgba(0,229,176,.03);border-radius:8px 8px 0 0}
.pt{font-size:8px;font-weight:700;letter-spacing:2px;color:var(--wh);
  text-transform:uppercase;display:flex;align-items:center;gap:7px}
.pd{width:6px;height:6px;border-radius:50%;background:var(--ac);box-shadow:0 0 10px var(--ac)}
.pb{flex:1;overflow:hidden;position:relative;min-height:0}
.vw{position:relative;width:100%;height:100%;background:linear-gradient(135deg,#000 0%,#0a0f14 100%)}
.vfl{position:absolute;inset:0;pointer-events:none;z-index:9;opacity:0;transition:opacity .3s}
.vfl.rush{border:3px solid var(--re);box-shadow:inset 0 0 50px rgba(255,51,85,.25),0 0 30px rgba(255,51,85,.2)}
.vfl.queue{border:3px solid var(--ye);box-shadow:inset 0 0 50px rgba(245,166,35,.2),0 0 30px rgba(245,166,35,.15)}
.vtl{position:absolute;top:10px;left:10px;z-index:10;display:flex;gap:5px}
.vcam{display:flex;align-items:center;gap:5px;background:rgba(0,0,0,.92);
  border:1.5px solid rgba(0,229,176,.5);border-radius:5px;padding:3px 10px;font-size:7px;color:var(--ac);
  box-shadow:0 4px 12px rgba(0,0,0,.8);font-weight:700;letter-spacing:0.5px}
.vcam.or{border-color:rgba(255,104,32,.5);color:var(--or)}
.vbr{position:absolute;bottom:28px;right:10px;z-index:10;display:flex;gap:5px}
.chip{background:rgba(0,0,0,.95);border:1.5px solid rgba(0,229,176,.3);border-radius:6px;padding:4px 10px;text-align:center;min-width:65px;
  box-shadow:0 4px 12px rgba(0,0,0,.7)}
.chip.or{border-color:rgba(255,104,32,.3)}
.cl{font-size:6px;color:var(--mu);margin-bottom:2px;letter-spacing:0.5px;text-transform:uppercase}
.cv{font-size:16px;font-weight:800;color:var(--wh)}
.tsbar{position:absolute;bottom:0;left:0;right:0;z-index:10;background:rgba(0,0,0,.96);
  border-top:1.5px solid rgba(0,229,176,.2);display:flex;align-items:center;padding:0 12px;gap:14px;height:28px;
  box-shadow:0 -6px 20px rgba(0,0,0,.8)}
.tsg{display:flex;align-items:center;gap:6px}
.tsl{font-size:7px;color:var(--mu);font-family:monospace;text-transform:uppercase;letter-spacing:0.5px}
.tsv{font-size:10px;font-weight:700;color:var(--ac);font-family:monospace}
.tsv.or{color:var(--or)} .tss{width:1px;height:12px;background:var(--b2)}
.ov-rush{position:absolute;top:35px;left:7px;z-index:10;display:none;
  background:rgba(255,51,85,.92);color:#fff;font-size:8px;font-weight:700;
  padding:3px 10px;border-radius:4px;letter-spacing:1px}
.ov-queue{position:absolute;top:35px;left:7px;z-index:10;display:none;
  background:rgba(245,166,35,.92);color:#000;font-size:8px;font-weight:700;
  padding:3px 10px;border-radius:4px;letter-spacing:1px}
.stag{display:none;font-size:7px;padding:2px 8px;border-radius:4px;border:1px solid;font-weight:600}
.rush-tag{background:rgba(255,51,85,.15);color:var(--re);border-color:rgba(255,51,85,.4)}
.queue-tag{background:rgba(245,166,35,.12);color:var(--ye);border-color:rgba(245,166,35,.3)}
.cw{position:relative;width:100%;height:100%;padding:7px 10px 5px}
.nlbl{position:absolute;top:5px;right:10px;font-size:8px;font-family:monospace;color:var(--mu);z-index:5}
.nlbl b{color:var(--re)}
.tabs{display:flex;gap:2px}
.tab{padding:2px 9px;font-size:7px;border-radius:4px;cursor:pointer;color:var(--mu);
  border:1px solid transparent;background:transparent;transition:all .15s}
.tab:hover{color:var(--tx)}
.tab.on{background:rgba(0,229,176,.12);color:var(--ac);border-color:rgba(0,229,176,.3)}
.tab.or.on{background:rgba(255,104,32,.1);color:var(--or);border-color:rgba(255,104,32,.3)}

/* ─── RIGHT PANEL (spans 2 rows) ──────────────────────────── */
.rpanel{grid-row:span 2;display:flex;flex-direction:column;
  background:linear-gradient(180deg,#0d1825,#030810);overflow:hidden;border:1.5px solid rgba(0,229,176,.12);
  border-radius:8px;box-shadow:0 15px 40px rgba(0,0,0,.6),inset 0 1px 0 rgba(0,229,176,.08)}
.rh{display:flex;align-items:center;justify-content:space-between;
  padding:8px 13px;border-bottom:1.5px solid rgba(0,229,176,.1);height:36px;flex-shrink:0;background:rgba(0,229,176,.03)}
.rht{font-size:8px;font-weight:700;letter-spacing:2px;text-transform:uppercase;
  color:var(--wh);display:flex;align-items:center;gap:6px}
.rbadge{font-size:7px;padding:2px 9px;border-radius:12px;font-weight:700;
  background:rgba(255,51,85,.18);color:var(--re);border:1px solid rgba(255,51,85,.35)}
.rbadge.ye{background:rgba(245,166,35,.15);color:var(--ye);border-color:rgba(245,166,35,.35)}
.rbadge.gr{background:rgba(0,217,126,.15);color:var(--gr);border-color:rgba(0,217,126,.35)}
.rbadge.pu{background:rgba(155,89,255,.15);color:var(--pu);border-color:rgba(155,89,255,.35)}

/* Alerts */
.alist{overflow-y:auto;padding:6px;display:flex;flex-direction:column;gap:4px;max-height:130px}
.ai{background:linear-gradient(135deg,rgba(14,24,36,.7),rgba(9,16,24,.7));
  border:1.5px solid rgba(0,229,176,.08);border-radius:6px;padding:6px 11px;border-left:3px solid;box-shadow:0 4px 12px rgba(0,0,0,.4)}
.ai.rush{border-left-color:var(--re)} .ai.queue{border-left-color:var(--ye)}
.ai.crowd{border-left-color:var(--or)} .ai.anom{border-left-color:var(--pu)}
.ai.inv_crit{border-left-color:var(--re)} .ai.inv_low{border-left-color:var(--ye)}
.ai.staff{border-left-color:var(--gr)} .ai.ok{border-left-color:var(--gr)} .ai.info{border-left-color:var(--ac)}
.albl{font-size:7px;letter-spacing:1px;text-transform:uppercase;margin-bottom:3px;font-weight:700}
.ai.rush .albl,.ai.inv_crit .albl{color:var(--re)}
.ai.queue .albl,.ai.inv_low .albl{color:var(--ye)}
.ai.crowd .albl{color:var(--or)} .ai.anom .albl{color:var(--pu)}
.ai.staff .albl,.ai.ok .albl{color:var(--gr)} .ai.info .albl{color:var(--ac)}
.amsg{font-size:10px;color:var(--wh);line-height:1.5;font-weight:500}
.atime{font-size:7px;color:var(--mu);margin-top:3px;letter-spacing:0.5px}

/* Inventory — NOW ABOVE CONVERSION in right panel */
.ilist{overflow-y:auto;padding:6px;display:flex;flex-direction:column;gap:4px;max-height:140px}
.ii{background:linear-gradient(135deg,rgba(14,24,36,.65),rgba(9,16,24,.65));
  border:1.5px solid rgba(0,229,176,.08);border-radius:6px;padding:7px 10px;box-shadow:0 4px 12px rgba(0,0,0,.4)}
.ii-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:5px}
.ii-name{font-size:11px;font-weight:700;color:var(--wh)}
.ii-st{font-size:7px;padding:2px 8px;border-radius:8px;font-weight:700;text-transform:uppercase}
.ii-st.CRITICAL{background:rgba(255,51,85,.2);color:var(--re);border:1px solid rgba(255,51,85,.3)}
.ii-st.LOW{background:rgba(245,166,35,.18);color:var(--ye);border:1px solid rgba(245,166,35,.3)}
.ii-st.OK{background:rgba(0,217,126,.15);color:var(--gr);border:1px solid rgba(0,217,126,.25)}
.ii-bg{height:6px;background:rgba(0,0,0,.2);border-radius:4px;overflow:hidden;margin:5px 0}
.ii-bar{height:100%;border-radius:4px;transition:width .6s ease}
.ii-txt{font-size:7px;color:var(--mu);letter-spacing:0.5px}

/* Conversion — NOW BELOW INVENTORY */
.conv-mini{display:grid;grid-template-columns:1fr 1fr;gap:4px;padding:6px;flex-shrink:0}
.mc2{background:linear-gradient(135deg,rgba(14,24,36,.75),rgba(9,16,24,.75));border:1.5px solid rgba(0,229,176,.08);
  border-radius:6px;padding:8px 11px;box-shadow:0 4px 12px rgba(0,0,0,.4)}
.mc2.pu{background:linear-gradient(135deg,rgba(155,89,255,.12),rgba(155,89,255,.06));border-color:rgba(155,89,255,.25)}

/* Conversion sync indicator */
.conv-sync{display:flex;align-items:center;gap:5px;padding:3px 10px;font-size:7px;color:var(--pu);
  background:rgba(155,89,255,.06);border-bottom:1px solid rgba(155,89,255,.12);font-family:monospace}
.conv-sync-dot{width:5px;height:5px;border-radius:50%;background:var(--pu);box-shadow:0 0 6px rgba(155,89,255,.8);animation:bl 1.4s infinite}

/* Staff */
.slist{overflow-y:auto;padding:6px;display:flex;flex-direction:column;gap:4px}
.si{background:linear-gradient(135deg,rgba(14,24,36,.65),rgba(9,16,24,.65));
  border:1.5px solid rgba(0,229,176,.08);border-radius:6px;padding:7px 10px;display:flex;align-items:center;gap:9px;box-shadow:0 4px 12px rgba(0,0,0,.4)}
.sav{width:32px;height:32px;border-radius:50%;background:radial-gradient(circle,rgba(0,229,176,.2),rgba(0,229,176,.08));
  border:1.5px solid rgba(0,229,176,.4);display:flex;align-items:center;justify-content:center;
  font-size:10px;font-weight:800;color:var(--ac);flex-shrink:0;box-shadow:0 0 12px rgba(0,229,176,.15)}
.sinfo{flex:1} .sname{font-size:11px;font-weight:700;color:var(--wh)}
.sdur{font-size:8px;color:var(--mu);margin-top:2px;letter-spacing:0.5px}
.sdot{width:8px;height:8px;border-radius:50%;background:var(--gr);box-shadow:0 0 10px rgba(0,217,126,.8);flex-shrink:0}
.mini2{display:grid;grid-template-columns:1fr 1fr;gap:4px;padding:6px;flex-shrink:0}

/* ─── ML MODAL ───────────────────────────────────────────── */
.ml-overlay{position:fixed;inset:0;background:rgba(0,0,0,.85);backdrop-filter:blur(8px);
  z-index:1000;display:none;align-items:center;justify-content:center}
.ml-overlay.open{display:flex}
.ml-modal{background:linear-gradient(135deg,#0d1825,#091018);border:2px solid rgba(155,89,255,.4);
  border-radius:16px;width:820px;max-height:88vh;overflow:hidden;display:flex;flex-direction:column;
  box-shadow:0 0 100px rgba(155,89,255,.3),0 40px 100px rgba(0,0,0,.85)}
.ml-header{display:flex;align-items:center;justify-content:space-between;
  padding:20px 24px;border-bottom:1.5px solid rgba(155,89,255,.25);background:linear-gradient(90deg,rgba(155,89,255,.08),rgba(155,89,255,.03))}
.ml-title{font-size:15px;font-weight:800;letter-spacing:2.5px;color:var(--wh)}
.ml-title span{color:var(--pu);text-shadow:0 0 15px rgba(155,89,255,.4)}
.ml-subtitle{font-size:9px;color:var(--mu);margin-top:4px;letter-spacing:1.5px;text-transform:uppercase}
.ml-close{width:32px;height:32px;border-radius:50%;background:rgba(255,255,255,.05);border:1.5px solid rgba(255,255,255,.15);color:var(--tx);cursor:pointer;font-size:18px;
  display:flex;align-items:center;justify-content:center;transition:all .2s}
.ml-close:hover{background:rgba(255,51,85,.25);border-color:var(--re);color:var(--re);box-shadow:0 0 16px rgba(255,51,85,.3)}
.ml-body{overflow-y:auto;padding:20px}
.ml-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:18px}
.ml-card{background:linear-gradient(135deg,rgba(16,28,40,.9),rgba(9,16,24,.9));
  border:1.5px solid var(--b2);border-radius:12px;padding:18px;position:relative;overflow:hidden;transition:transform .2s;box-shadow:0 8px 24px rgba(0,0,0,.5)}
.ml-card:hover{transform:translateY(-4px);box-shadow:0 12px 32px rgba(0,0,0,.6)}
.ml-card::before{content:'';position:absolute;top:0;left:0;right:0;height:3.5px}
.ml-card.rf::before{background:linear-gradient(90deg,transparent,var(--re),transparent)}
.ml-card.iso::before{background:linear-gradient(90deg,transparent,var(--pu),transparent)}
.ml-card.lr::before{background:linear-gradient(90deg,transparent,var(--ye),transparent)}
.ml-card.sa::before{background:linear-gradient(90deg,transparent,var(--gr),transparent)}
.ml-card-icon{font-size:26px;margin-bottom:8px}
.ml-card-label{font-size:7px;letter-spacing:2.5px;text-transform:uppercase;margin-bottom:4px;font-weight:800}
.ml-card.rf .ml-card-label{color:var(--re)} .ml-card.iso .ml-card-label{color:var(--pu)}
.ml-card.lr .ml-card-label{color:var(--ye)} .ml-card.sa .ml-card-label{color:var(--gr)}
.ml-card-algo{font-size:9px;color:var(--mu);margin-bottom:14px;line-height:1.4}
.ml-num{font-size:48px;font-weight:900;line-height:0.95;margin-bottom:4px}
.ml-card.rf .ml-num{color:var(--re);text-shadow:0 0 30px rgba(255,51,85,.5)}
.ml-card.iso .ml-num{color:var(--pu);text-shadow:0 0 30px rgba(155,89,255,.5)}
.ml-card.lr .ml-num{color:var(--ye);text-shadow:0 0 30px rgba(245,166,35,.35)}
.ml-card.sa .ml-num{color:var(--gr);text-shadow:0 0 30px rgba(0,217,126,.35)}
.ml-num-sub{font-size:10px;color:var(--mu);margin-bottom:14px;letter-spacing:0.5px}
.ml-bar-wrap{display:flex;align-items:center;gap:11px;margin-bottom:10px}
.ml-bar-bg{flex:1;height:8px;background:rgba(255,255,255,.06);border-radius:5px;overflow:hidden}
.ml-bar-fill{height:100%;border-radius:5px;transition:width 1.2s ease}
.ml-card.rf .ml-bar-fill{background:linear-gradient(90deg,#cc1a38,#ff3355)}
.ml-card.iso .ml-bar-fill{background:linear-gradient(90deg,#7b3fe4,#9b59ff)}
.ml-card.lr .ml-bar-fill{background:linear-gradient(90deg,#c47a0a,#f5a623)}
.ml-card.sa .ml-bar-fill{background:linear-gradient(90deg,#00904e,#00d97e)}
.ml-bar-pct{font-size:11px;font-weight:800;min-width:40px;text-align:right}
.ml-card.rf .ml-bar-pct{color:var(--re)} .ml-card.iso .ml-bar-pct{color:var(--pu)}
.ml-card.lr .ml-bar-pct{color:var(--ye)} .ml-card.sa .ml-bar-pct{color:var(--gr)}
.ml-detail{font-size:8px;color:var(--mu);line-height:1.6}
.ml-rec{margin-top:10px;padding:8px 12px;border-radius:7px;font-size:8px;line-height:1.6;font-weight:500}
.ml-rec.re{background:rgba(255,51,85,.1);color:var(--re);border:1px solid rgba(255,51,85,.2)}
.ml-rec.pu{background:rgba(155,89,255,.1);color:var(--pu);border:1px solid rgba(155,89,255,.2)}
.ml-rec.ye{background:rgba(245,166,35,.08);color:var(--ye);border:1px solid rgba(245,166,35,.2)}
.ml-rec.gr{background:rgba(0,217,126,.08);color:var(--gr);border:1px solid rgba(0,217,126,.2)}
.ml-section-title{font-size:10px;letter-spacing:2.5px;text-transform:uppercase;color:var(--pu);
  margin:0 0 12px;padding-bottom:8px;border-bottom:1.5px solid rgba(155,89,255,.25);font-weight:800}
.ml-anom-list{display:flex;flex-direction:column;gap:6px;margin-bottom:18px}
.ml-anom-item{background:rgba(155,89,255,.06);border:1.5px solid rgba(155,89,255,.18);
  border-radius:7px;padding:10px 14px;display:flex;align-items:center;gap:14px;box-shadow:0 4px 12px rgba(0,0,0,.3)}
.ml-anom-time{font-family:monospace;font-size:9px;color:var(--pu);min-width:55px;font-weight:700}
.ml-anom-stat{font-size:9px;color:var(--tx)}
.ml-anom-stat b{color:var(--wh);font-weight:700}
.ml-inv-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.ml-inv-item{background:rgba(12,21,32,.8);border:1.5px solid rgba(0,229,176,.08);border-radius:8px;padding:11px 12px;box-shadow:0 4px 12px rgba(0,0,0,.4)}
.ml-inv-name{font-size:10px;font-weight:700;color:var(--wh);margin-bottom:6px}
.ml-inv-bar-bg{height:5px;background:rgba(255,255,255,.06);border-radius:3px;overflow:hidden;margin-bottom:5px}
.ml-inv-bar-fill{height:100%;border-radius:3px}
.ml-inv-row{display:flex;justify-content:space-between;align-items:center}
.ml-inv-pct{font-size:9px;font-family:monospace;font-weight:800}
.ml-inv-tag{font-size:6px;padding:2px 7px;border-radius:4px;font-weight:800;letter-spacing:1px;text-transform:uppercase}
.ml-inv-tag.CRITICAL{background:rgba(255,51,85,.2);color:var(--re)}
.ml-inv-tag.LOW{background:rgba(245,166,35,.18);color:var(--ye)}
.ml-inv-tag.OK{background:rgba(0,217,126,.15);color:var(--gr)}
.ml-inv-empty{font-size:7px;color:var(--mu);margin-top:4px;letter-spacing:0.5px}

::-webkit-scrollbar{width:4px}
::-webkit-scrollbar-thumb{background:rgba(0,229,176,.35);border-radius:2px;box-shadow:inset 0 0 6px rgba(0,0,0,.4)}
::-webkit-scrollbar-thumb:hover{background:rgba(0,229,176,.5)}
</style>
</head>
<body style="display:flex;flex-direction:column;height:100vh">

<!-- ML INSIGHTS MODAL -->
<div class="ml-overlay" id="ml-overlay" onclick="if(event.target===this)closeMl()">
  <div class="ml-modal">
    <div class="ml-header">
      <div>
        <div class="ml-title">MACHINE LEARNING <span>INSIGHTS</span></div>
        <div class="ml-subtitle">RANDOMFOREST · ISOLATIONFOREST · LINEARREGRESSION · STAFF AI</div>
      </div>
      <div class="ml-close" onclick="closeMl()">&#x2715;</div>
    </div>
    <div class="ml-body" id="ml-body"></div>
  </div>
</div>

<!-- TOP BAR -->
<div class="topbar">
  <div>
    <div class="logo">RETAIL<b>YTIX</b></div>
    <div class="logo-sub">SMART IT FOR MOBILITY &#8212; LIVE CCTV ANALYTICS</div>
  </div>
  <div class="tc">
    <div class="tt">SMART ANALYTICS DASHBOARD</div>
    <div class="ts">CAM-01 Entrance &nbsp;&#183;&nbsp; CAM-02 Billing &nbsp;&#183;&nbsp; YOLOv8 AI &nbsp;&#183;&nbsp; CONVERSION TRACKING
      <span style="color:var(--ac);font-family:monospace" id="clk">--:--:--</span></div>
  </div>
  <div style="display:flex;align-items:center;gap:8px">
    <div class="pill"><div class="blink"></div>SYSTEM ONLINE</div>
    <button class="ml-btn" onclick="openMl()">&#129302; ML Insights</button>
    <button class="ebtn" onclick="exportReport()">&#8595; Export</button>
  </div>
</div>

<!-- SESSION BAR -->
<div class="sbar">
  <div class="tsg"><span class="sl">CAM-01 SESSION</span><span class="sv" id="s_ent">--</span></div>
  <div class="sp"></div>
  <div class="tsg"><span class="sl">CAM-02 SESSION</span><span class="sv or" id="s_bill">--</span></div>
  <div class="sp"></div>
  <div class="tsg"><span class="sl">CURRENT TIME IN FOOTAGE</span><span class="rtb" id="cur1">--:--:--</span></div>
  <div class="sp"></div>
  <div class="tsg"><span class="sl">BILLING TIME</span><span class="rtb or" id="cur2">--:--:--</span></div>
  <div class="sp"></div>
  <div class="tsg"><span class="sl">CONVERSION</span><span class="rtb" style="background:rgba(155,89,255,.12);border-color:rgba(155,89,255,.4);color:var(--pu)" id="cur-conv">--%</span></div>
</div>

<!-- METRICS BAR -->
<div class="mbar" id="mbar"></div>

<!-- BODY -->
<div class="body">

  <!-- ── CAM-01 (row 1, col 1) ── -->
  <div class="pn">
    <div class="ph">
      <div class="pt"><div class="pd"></div>CAM-01 &#8212; Entrance
        <div class="blink" id="d1" style="background:var(--mu);box-shadow:none"></div></div>
      <span class="stag rush-tag" id="rush-tag">RUSH HOUR</span>
    </div>
    <div class="pb"><div class="vw">
      __V1_HTML__
      <div class="vfl rush" id="rfl"></div>
      <div class="ov-rush" id="ov-rush">RUSH HOUR DETECTED</div>
      <div class="vtl">
        <div class="vcam"><div class="blink"></div>LIVE</div>
        <div style="background:rgba(0,0,0,.75);border:1px solid var(--b2);border-radius:3px;padding:2px 7px;font-size:7px;color:var(--mu)">CAM-01 ENTRANCE</div>
      </div>
      <div class="vbr">
        <div class="chip"><div class="cl">IN STORE</div><div class="cv">&#128101;<span id="v1occ">--</span></div></div>
        <div class="chip"><div class="cl">DENSITY</div><div class="cv" style="color:var(--re)"><span id="v1den">0</span><span style="font-size:8px">%</span></div></div>
        <div class="chip"><div class="cl">FLOW</div><div class="cv" id="v1fl" style="color:var(--gr)">&#8593;0</div></div>
      </div>
      <div class="tsbar">
        <div class="tsg"><span class="tsl">VIDEO</span><span class="tsv" id="vt1">00:00</span></div>
        <div class="tss"></div>
        <div class="tsg"><span class="tsl">REAL TIME</span><span class="tsv" style="color:var(--ye)" id="rt1">--:--:--</span></div>
        <div class="tss"></div>
        <div class="tsg"><span class="tsl">PEOPLE</span><span class="tsv" style="color:var(--gr)" id="tp1">--</span></div>
        <div class="tss"></div>
        <div class="tsg"><span class="tsl">CONV</span><span class="tsv" style="color:var(--pu)" id="tp1-conv">--%</span></div>
      </div>
    </div></div>
  </div>

  <!-- ── FOOTFALL CHART (row 1, col 2) ── -->
  <div class="pn">
    <div class="ph">
      <div class="pt"><div class="pd"></div>F1 Footfall &#8212; Live</div>
      <div class="tabs">
        <button class="tab on" onclick="swF(this,0)">LIVE</button>
        <button class="tab"    onclick="swF(this,1)">FULL</button>
        <button class="tab"    onclick="swF(this,2)">DENSITY</button>
      </div>
    </div>
    <div class="pb">
      <div id="fp0" class="cw"><div class="nlbl">Now: <b id="t1lbl">--:--:--</b></div><canvas id="cLive"></canvas></div>
      <div id="fp1" class="cw" style="display:none"><canvas id="cFull"></canvas></div>
      <div id="fp2" class="cw" style="display:none"><canvas id="cDens"></canvas></div>
    </div>
  </div>

  <!-- ── CAM-02 (row 1, col 3) ── -->
  <div class="pn">
    <div class="ph">
      <div class="pt"><div class="pd" style="background:var(--or);box-shadow:0 0 8px var(--or)"></div>CAM-02 &#8212; Billing
        <div class="blink" id="d2" style="background:var(--mu);box-shadow:none"></div></div>
      <span class="stag queue-tag" id="queue-tag">QUEUE ALERT</span>
    </div>
    <div class="pb"><div class="vw">
      __V2_HTML__
      <div class="vfl queue" id="qfl"></div>
      <div class="ov-queue" id="ov-queue">LONG QUEUE</div>
      <div class="vtl">
        <div class="vcam or"><div class="blink" style="background:var(--or)"></div>LIVE</div>
        <div style="background:rgba(0,0,0,.75);border:1px solid var(--b2);border-radius:3px;padding:2px 7px;font-size:7px;color:var(--mu)">CAM-02 BILLING</div>
      </div>
      <div class="vbr">
        <div class="chip"><div class="cl">QUEUE</div><div class="cv" style="color:var(--ye)">&#128446;<span id="v2ql">0</span></div></div>
        <div class="chip"><div class="cl">WAIT</div><div class="cv" style="color:var(--or)">&#9201;<span id="v2wt">0.0</span><span style="font-size:8px">m</span></div></div>
        <div class="chip"><div class="cl">STAFF</div><div class="cv" style="color:var(--gr)">&#128100;<span id="v2stf">--</span></div></div>
      </div>
      <div class="tsbar">
        <div class="tsg"><span class="tsl">VIDEO</span><span class="tsv or" id="vt2">00:00</span></div>
        <div class="tss"></div>
        <div class="tsg"><span class="tsl">REAL TIME</span><span class="tsv" style="color:var(--ye)" id="rt2">--:--:--</span></div>
        <div class="tss"></div>
        <div class="tsg"><span class="tsl">QUEUE</span><span class="tsv" style="color:var(--or)" id="tq2">0</span></div>
      </div>
    </div></div>
  </div>

  <!-- ── RIGHT PANEL (rows 1+2, col 4) ── -->
  <div class="pn rpanel">

    <!-- Alerts -->
    <div style="border-bottom:1px solid rgba(16,32,48,.8)">
      <div class="rh">
        <div class="rht"><div class="pd" style="background:var(--re);box-shadow:0 0 8px var(--re)"></div>Live Alerts</div>
        <span class="rbadge" id="acnt">0</span>
      </div>
      <div class="alist" id="alist"></div>
    </div>

    <!-- INVENTORY — now above conversion -->
    <div style="border-bottom:1px solid rgba(16,32,48,.8)">
      <div class="rh">
        <div class="rht"><div class="pd" style="background:var(--ye);box-shadow:0 0 8px var(--ye)"></div>Inventory Status</div>
        <span class="rbadge ye" id="inv-badge">--</span>
      </div>
      <div class="ilist" id="inv-list"></div>
    </div>

    <!-- CONVERSION — now below inventory -->
    <div style="border-bottom:1px solid rgba(16,32,48,.8)">
      <div class="rh">
        <div class="rht"><div class="pd" style="background:var(--pu);box-shadow:0 0 8px var(--pu)"></div>Conversion Rate</div>
        <span class="rbadge pu" id="conv-badge">--%</span>
      </div>
      <!-- Live sync strip -->
      <div class="conv-sync">
        <div class="conv-sync-dot"></div>
        <span>SYNCED TO VIDEO &nbsp;|&nbsp; t=<span id="conv-sync-t">--</span>s &nbsp;|&nbsp; idx=<span id="conv-sync-idx">--</span></span>
      </div>
      <div class="conv-mini">
        <div class="mc2 pu"><div class="mlb">Current Conversion</div>
          <div style="font-size:22px;font-weight:700;color:var(--pu);text-shadow:0 0 10px rgba(155,89,255,.3)" id="conv-current">--<span style="font-size:11px">%</span></div>
          <div class="msub"><span id="conv-entered">0</span> entered · <span id="conv-billed">0</span> billed</div>
        </div>
        <div class="mc2 pu"><div class="mlb">Peak / Avg</div>
          <div style="display:flex;justify-content:space-between;margin-top:8px">
            <div><div class="msub" style="color:var(--mu)">PEAK</div><div style="font-size:16px;font-weight:700;color:var(--pu)" id="conv-peak">--<span style="font-size:9px">%</span></div></div>
            <div><div class="msub" style="color:var(--mu)">AVG</div><div style="font-size:16px;font-weight:700;color:var(--pu)" id="conv-avg">--<span style="font-size:9px">%</span></div></div>
          </div>
        </div>
      </div>
      <div style="padding:4px 6px 6px">
        <canvas id="convChart" style="height:90px;width:100%"></canvas>
      </div>
    </div>

    <!-- Staff -->
    <div style="flex:1;display:flex;flex-direction:column;overflow:hidden;min-height:0">
      <div class="rh">
        <div class="rht"><div class="pd" style="background:var(--gr);box-shadow:0 0 8px var(--gr)"></div>Staff Productivity</div>
        <span class="rbadge gr" id="stf-badge">-- on floor</span>
      </div>
      <div class="mini2">
        <div class="mc2"><div class="mlb">Staff on Floor</div>
          <div style="font-size:18px;font-weight:700;color:var(--gr);text-shadow:0 0 10px rgba(0,217,126,.3)" id="live-ns">--</div></div>
        <div class="mc2"><div class="mlb">Customers at Counter</div>
          <div style="font-size:18px;font-weight:700;color:var(--or);text-shadow:0 0 10px rgba(255,104,32,.3)" id="live-nc">--</div></div>
      </div>
      <div class="slist" id="slist" style="flex:1"></div>
    </div>
  </div>

  <!-- ── QUEUE CHART (row 2, col 1) ── -->
  <div class="pn">
    <div class="ph">
      <div class="pt"><div class="pd" style="background:var(--or);box-shadow:0 0 8px var(--or)"></div>F4 Queue &#8212; Live</div>
      <div class="tabs">
        <button class="tab on or" onclick="swQ(this,0)">QUEUE</button>
        <button class="tab or"    onclick="swQ(this,1)">WAIT TIME</button>
        <button class="tab or"    onclick="swQ(this,2)">DWELL</button>
      </div>
    </div>
    <div class="pb">
      <div id="qp0" class="cw"><div class="nlbl">Now: <b id="t2lbl" style="color:var(--or)">--:--:--</b></div><canvas id="qLive"></canvas></div>
      <div id="qp1" class="cw" style="display:none"><canvas id="wtC"></canvas></div>
      <div id="qp2" class="cw" style="display:none"><canvas id="dwC"></canvas></div>
    </div>
  </div>

  <!-- ── STAFF CHART (row 2, col 2) ── -->
  <div class="pn">
    <div class="ph">
      <div class="pt"><div class="pd" style="background:var(--gr);box-shadow:0 0 8px var(--gr)"></div>Staff Activity &#8212; Live</div>
      <span style="font-size:7px;color:var(--mu)" id="t3lbl">Synced to billing video</span>
    </div>
    <div class="pb"><div class="cw"><canvas id="sLive"></canvas></div></div>
  </div>

  <!-- ── CONVERSION CHART (row 2, col 3) ── -->
  <div class="pn">
    <div class="ph">
      <div class="pt"><div class="pd" style="background:var(--pu);box-shadow:0 0 8px var(--pu)"></div>Conversion &#8212; Live Trend</div>
      <div class="tabs">
        <button class="tab on" style="background:rgba(155,89,255,.12);color:var(--pu);border-color:rgba(155,89,255,.3)">RATE</button>
      </div>
    </div>
    <div class="pb"><div class="cw">
      <div class="nlbl">Now: <b id="conv-now-lbl" style="color:var(--pu)">--:--</b></div>
      <canvas id="convLiveChart"></canvas>
    </div></div>
  </div>

</div><!-- .body -->

<script>
const D=__DATA_JS__;
const {OT,OC,OR,OD,OF,OL,QT,QC,QL,QW,QA,QLL,DL,DS,
       PK,AV,PTL,RP,PD,RT,MQ,MW,AQ,TD,AL,INV,RS,STAFF,SL,
       NA,NR,NSA,RUSH_ACC,ANOM_D,TM1,TM2,TMBZ,HV1,HV2,SE,EE,SB,EB,
       CONV_RATE,CONV_ENTERED,CONV_BILLED,CONV_HISTORY,CONV_LABELS,
       CONV_TIMESTAMPS,CONV_PEAK,CONV_AVG}=D;

const fmtSec=s=>{s=Math.max(0,s);return String(Math.floor(s/60)).padStart(2,'0')+':'+String(Math.floor(s%60)).padStart(2,'0');};
function nearestIdx(arr,v){if(!arr.length)return 0;let lo=0,hi=arr.length-1;while(lo<hi){const m=(lo+hi)>>1;if(arr[m]<v)lo=m+1;else hi=m;}if(lo>0&&Math.abs(arr[lo-1]-v)<Math.abs(arr[lo]-v))lo--;return lo;}
function lookupOrig(tm,vt){if(!tm||!tm.length)return vt;let lo=0,hi=tm.length-1;while(lo<hi){const m=(lo+hi)>>1;if(tm[m][0]<vt)lo=m+1;else hi=m;}if(lo>0){const[t0,o0]=tm[lo-1],[t1,o1]=tm[lo];return o0+(vt-t0)/((t1-t0)||1)*(o1-o0);}return tm[0][1];}

// ── Conversion sync: find the latest snapshot at or before current video time ──
function lookupConversion(videoTimeSec){
  if(!CONV_TIMESTAMPS||!CONV_TIMESTAMPS.length) return {rate:CONV_RATE,idx:-1};
  // CONV_TIMESTAMPS are raw seconds from the conversion tracker
  // We find the latest timestamp that is <= current video time
  let idx=0;
  for(let i=0;i<CONV_TIMESTAMPS.length;i++){
    if(CONV_TIMESTAMPS[i]<=videoTimeSec) idx=i;
    else break;
  }
  return {rate:CONV_HISTORY[idx]??CONV_RATE, idx};
}

document.getElementById('s_ent').textContent=SE+' \u2192 '+EE;
document.getElementById('s_bill').textContent=SB+' \u2192 '+EB;

document.getElementById('mbar').innerHTML=`
<div class="mc"><div class="mlb">People in Store</div><div class="mv" id="m-ppl">--<span class="u"></span></div><div class="msub" id="m-ppl-s">&nbsp;</div></div>
<div class="mc"><div class="mlb">Queue Length</div><div class="mv" id="m-q" style="color:var(--or)">--<span class="u"></span></div><div class="msub" id="m-q-s">&nbsp;</div></div>
<div class="mc"><div class="mlb">Avg Wait Time</div><div class="mv" id="m-wt" style="color:var(--ye)">--<span class="u"> min</span></div><div class="msub">&nbsp;</div></div>
<div class="mc"><div class="mlb">Crowd Density</div><div class="mv" id="m-den">--<span class="u">%</span></div><div class="msub" id="m-den-s">&nbsp;</div></div>
<div class="mc"><div class="mlb">Conversion Rate</div><div class="mv" id="m-conv" style="color:var(--pu)">${CONV_RATE}<span class="u">%</span></div><div class="msub">${CONV_BILLED}/${CONV_ENTERED} customers</div></div>
<div class="mc"><div class="mlb">Rush Hour %</div><div class="mv" style="color:${RP>25?'var(--re)':'var(--gr)'}">${RP}<span class="u">%</span></div><div class="msub">session total</div></div>
<div class="mc"><div class="mlb">Staff on Floor</div><div class="mv" id="m-stf" style="color:var(--gr)">--</div><div class="msub" id="m-stf-s">&nbsp;</div></div>
<div class="mc"><div class="mlb">Peak Occupancy</div><div class="mv">${PK}<span class="u"> ppl</span></div><div class="msub">@ ${PTL}</div></div>`;

// Static conversion fields
document.getElementById('conv-current').innerHTML = CONV_RATE+'<span style="font-size:11px">%</span>';
document.getElementById('conv-entered').textContent = CONV_ENTERED;
document.getElementById('conv-billed').textContent = CONV_BILLED;
document.getElementById('conv-peak').innerHTML = CONV_PEAK+'<span style="font-size:9px">%</span>';
document.getElementById('conv-avg').innerHTML = CONV_AVG+'<span style="font-size:9px">%</span>';
document.getElementById('conv-badge').innerHTML = CONV_RATE+'%';
document.getElementById('cur-conv').textContent = CONV_RATE+'%';

// ── Chart.js globals & scrubber plugin ───────────────────────
const WIN=80;
Chart.defaults.color='#2a4060';
Chart.defaults.borderColor='#102030';

const scrub={id:'scrub',afterDraw(ch){
  const{ctx,chartArea:ca,scales}=ch;
  if(ch._si===undefined||!ca||!scales.x)return;
  const xp=scales.x.getPixelForValue(ch._si);
  if(isNaN(xp)||xp<ca.left||xp>ca.right)return;
  ctx.save();
  ctx.beginPath();ctx.moveTo(xp,ca.top);ctx.lineTo(xp,ca.bottom);
  ctx.strokeStyle='rgba(255,51,85,.85)';ctx.lineWidth=1.5;ctx.setLineDash([4,3]);ctx.stroke();
  if(ch._sl){ctx.setLineDash([]);ctx.font='bold 8px monospace';
    const tw=ctx.measureText(ch._sl).width+8;
    const bx=Math.min(Math.max(xp-tw/2,ca.left),ca.right-tw);
    ctx.fillStyle='rgba(255,51,85,.95)';ctx.fillRect(bx,ca.top,tw,15);
    ctx.fillStyle='#fff';ctx.fillText(ch._sl,bx+4,ca.top+11);}
  ctx.restore();
}};
Chart.register(scrub);

// ── Helper: make a gradient fill ─────────────────────────────
function mkGrad(ctx, top, bottom){
  const g=ctx.createLinearGradient(0,0,0,300);
  g.addColorStop(0,top);g.addColorStop(1,bottom);return g;
}

// ── Attractive chart options ──────────────────────────────────
function mkO(yL,mx,accent='#00e5b0'){
  return {
    responsive:true,maintainAspectRatio:false,animation:false,
    interaction:{mode:'index',intersect:false},
    plugins:{
      legend:{labels:{color:'#3a6070',font:{size:8},boxWidth:10,padding:10,
        generateLabels:(ch)=>{
          return ch.data.datasets.map((ds,i)=>({
            text:ds.label,fillStyle:ds.borderColor,strokeStyle:ds.borderColor,
            fontColor:'#4a7090',lineWidth:0,index:i,hidden:false
          }));
        }
      }},
      tooltip:{
        backgroundColor:'rgba(4,10,20,.97)',
        titleColor:'#cce8ff',bodyColor:accent,
        titleFont:{size:8,weight:'bold'},bodyFont:{size:9},
        padding:10,cornerRadius:8,
        borderColor:'rgba(0,229,176,.2)',borderWidth:1,
        callbacks:{title:i=>'Time: '+i[0].label}
      }
    },
    scales:{
      x:{
        ticks:{color:'#2a4565',font:{size:7},maxTicksLimit:6},
        grid:{color:'rgba(0,229,176,.04)',lineWidth:1},
        border:{color:'rgba(0,229,176,.12)'}
      },
      y:{
        beginAtZero:true,
        ticks:{color:'#2a4565',font:{size:8}},
        grid:{color:'rgba(0,229,176,.04)',lineWidth:1},
        border:{color:'rgba(0,229,176,.12)'},
        title:{display:!!yL,text:yL||'',color:'#2a4565',font:{size:8}},
        ...(mx?{suggestedMax:mx}:{})
      }
    }
  };
}

// ── BUILD CHARTS ──────────────────────────────────────────────

// Footfall Live
const chLive=new Chart(document.getElementById('cLive'),{
  type:'line',
  data:{labels:[],datasets:[
    {label:'People in Store',data:[],
      borderColor:'#00e5b0',borderWidth:2,
      backgroundColor:(ctx)=>{const g=ctx.chart.ctx.createLinearGradient(0,0,0,200);g.addColorStop(0,'rgba(0,229,176,.35)');g.addColorStop(1,'rgba(0,229,176,.01)');return g;},
      fill:true,tension:.45,pointRadius:0,pointHoverRadius:5,
      pointHoverBackgroundColor:'#00e5b0',pointHoverBorderColor:'#fff'},
    {label:'Rush Threshold',data:[],
      borderColor:'rgba(255,51,85,.45)',borderWidth:1.5,
      borderDash:[6,4],pointRadius:0,fill:false}
  ]},
  options:{...mkO('People'),plugins:{...mkO('People').plugins}}
});
chLive._si=undefined;chLive._sl=undefined;

// Footfall Full
const chFull=new Chart(document.getElementById('cFull'),{
  type:'line',
  data:{labels:OL,datasets:[
    {label:'People',data:OC,
      borderColor:'#00e5b0',borderWidth:1.5,
      backgroundColor:(ctx)=>{const g=ctx.chart.ctx.createLinearGradient(0,0,0,200);g.addColorStop(0,'rgba(0,229,176,.28)');g.addColorStop(1,'rgba(0,229,176,.01)');return g;},
      fill:true,tension:.4,pointRadius:0},
    {label:'Rush Threshold',data:OC.map(()=>RT),
      borderColor:'rgba(255,51,85,.3)',borderWidth:1.5,borderDash:[5,3],pointRadius:0,fill:false}
  ]},options:mkO('People')
});
chFull._si=undefined;chFull._sl=undefined;

// Density
const chDens=new Chart(document.getElementById('cDens'),{
  type:'line',
  data:{labels:OL,datasets:[{
    label:'Density %',data:OD,
    borderColor:'#ff3355',borderWidth:2,
    backgroundColor:(ctx)=>{const g=ctx.chart.ctx.createLinearGradient(0,0,0,200);g.addColorStop(0,'rgba(255,51,85,.35)');g.addColorStop(1,'rgba(255,51,85,.01)');return g;},
    fill:true,tension:.4,pointRadius:0
  }]},options:mkO('Density %',100,'#ff3355')
});
chDens._si=undefined;chDens._sl=undefined;

// Queue Live
const chQl=new Chart(document.getElementById('qLive'),{
  type:'line',
  data:{labels:[],datasets:[
    {label:'Queue Length',data:[],
      borderColor:'#ff3355',borderWidth:2,
      backgroundColor:(ctx)=>{const g=ctx.chart.ctx.createLinearGradient(0,0,0,180);g.addColorStop(0,'rgba(255,51,85,.35)');g.addColorStop(1,'rgba(255,51,85,.01)');return g;},
      fill:true,tension:.4,pointRadius:0},
    {label:'At Counter',data:[],
      borderColor:'#ff6820',borderWidth:1.5,fill:false,tension:.4,pointRadius:0},
    {label:'Alert (3+)',data:[],
      borderColor:'rgba(245,166,35,.3)',borderWidth:1,borderDash:[4,3],pointRadius:0,fill:false}
  ]},options:mkO('Count',8,'#ff6820')
});
chQl._si=undefined;chQl._sl=undefined;

// Wait Time
const chWt=new Chart(document.getElementById('wtC'),{
  type:'line',
  data:{labels:QLL,datasets:[{
    label:'Wait Time (min)',data:QW,
    borderColor:'#f5a623',borderWidth:2,
    backgroundColor:(ctx)=>{const g=ctx.chart.ctx.createLinearGradient(0,0,0,180);g.addColorStop(0,'rgba(245,166,35,.35)');g.addColorStop(1,'rgba(245,166,35,.01)');return g;},
    fill:true,tension:.4,pointRadius:0
  }]},options:mkO('Minutes','#f5a623')
});
chWt._si=undefined;chWt._sl=undefined;

// Dwell (horizontal bar)
if(DS.length){
  const mx=Math.max(...DS);
  new Chart(document.getElementById('dwC'),{
    type:'bar',
    data:{labels:DL,datasets:[{
      label:'Dwell',data:DS,
      backgroundColor:DS.map(v=>v>mx*.75?'rgba(155,89,255,.8)':'rgba(155,89,255,.3)'),
      borderColor:DS.map(v=>v>mx*.75?'#9b59ff':'rgba(155,89,255,.4)'),
      borderWidth:1,borderRadius:4,
      hoverBackgroundColor:'rgba(155,89,255,.95)'
    }]},
    options:{...mkO(),...{indexAxis:'y'},plugins:{...mkO().plugins,legend:{display:false}}}
  });
}

// Staff Live
const chSt=new Chart(document.getElementById('sLive'),{
  type:'line',
  data:{labels:[],datasets:[
    {label:'Staff on Floor',data:[],
      borderColor:'#00d97e',borderWidth:2,
      backgroundColor:(ctx)=>{const g=ctx.chart.ctx.createLinearGradient(0,0,0,160);g.addColorStop(0,'rgba(0,217,126,.3)');g.addColorStop(1,'rgba(0,217,126,.01)');return g;},
      fill:true,tension:.45,pointRadius:0},
    {label:'Customers at Counter',data:[],
      borderColor:'#ff6820',borderWidth:1.5,
      backgroundColor:(ctx)=>{const g=ctx.chart.ctx.createLinearGradient(0,0,0,160);g.addColorStop(0,'rgba(255,104,32,.2)');g.addColorStop(1,'rgba(255,104,32,.01)');return g;},
      fill:true,tension:.4,pointRadius:0}
  ]},options:mkO(null,6,'#00d97e')
});
chSt._si=undefined;chSt._sl=undefined;

// ── Conversion Chart (right-panel summary) ────────────────────
let convPanelChart=null;
if(CONV_HISTORY&&CONV_HISTORY.length>0){
  convPanelChart=new Chart(document.getElementById('convChart'),{
    type:'line',
    data:{labels:CONV_LABELS,datasets:[{
      label:'Conversion %',data:CONV_HISTORY,
      borderColor:'#9b59ff',borderWidth:2,
      backgroundColor:(ctx)=>{const g=ctx.chart.ctx.createLinearGradient(0,0,0,90);g.addColorStop(0,'rgba(155,89,255,.4)');g.addColorStop(1,'rgba(155,89,255,.02)');return g;},
      fill:true,tension:.35,
      pointRadius:3,pointBackgroundColor:'#9b59ff',
      pointBorderColor:'rgba(0,0,0,.5)',pointBorderWidth:1,
      pointHoverRadius:6,pointHoverBackgroundColor:'#fff',pointHoverBorderColor:'#9b59ff'
    }]},
    options:{
      responsive:true,maintainAspectRatio:false,animation:false,
      plugins:{
        legend:{display:false},
        tooltip:{
          backgroundColor:'rgba(4,10,20,.97)',titleColor:'#cce8ff',bodyColor:'#9b59ff',
          titleFont:{size:8},bodyFont:{size:9},padding:8,cornerRadius:8,
          borderColor:'rgba(155,89,255,.3)',borderWidth:1,
          callbacks:{label:(ctx)=>`${ctx.raw}%`}
        }
      },
      scales:{
        y:{min:0,max:100,
          grid:{color:'rgba(155,89,255,.08)'},
          ticks:{color:'#3a4a6a',font:{size:8}},
          border:{color:'rgba(155,89,255,.15)'}},
        x:{ticks:{color:'#3a4a6a',font:{size:7},maxRotation:40,minRotation:40},
          grid:{color:'rgba(155,89,255,.04)'},
          border:{color:'rgba(155,89,255,.15)'}}
      }
    }
  });
  convPanelChart._si=undefined;convPanelChart._sl=undefined;
}else{
  document.getElementById('convChart').style.display='none';
}

// ── Conversion Live Chart (bottom row col 3) ──────────────────
const chConvLive=new Chart(document.getElementById('convLiveChart'),{
  type:'line',
  data:{labels:[],datasets:[
    {label:'Conversion Rate %',data:[],
      borderColor:'#9b59ff',borderWidth:2.5,
      backgroundColor:(ctx)=>{const g=ctx.chart.ctx.createLinearGradient(0,0,0,200);g.addColorStop(0,'rgba(155,89,255,.5)');g.addColorStop(1,'rgba(155,89,255,.01)');return g;},
      fill:true,tension:.4,
      pointRadius:3,pointBackgroundColor:'#9b59ff',
      pointBorderColor:'rgba(0,0,0,.5)',pointBorderWidth:1,
      pointHoverRadius:6,pointHoverBackgroundColor:'#fff',pointHoverBorderColor:'#9b59ff'},
    {label:'Avg Baseline',data:[],
      borderColor:'rgba(155,89,255,.25)',borderWidth:1,borderDash:[5,4],pointRadius:0,fill:false}
  ]},
  options:{...mkO('Conversion %',100,'#9b59ff')}
});
chConvLive._si=undefined;chConvLive._sl=undefined;

// ── Ring buffers ──────────────────────────────────────────────
const rO={l:[],v:[]},rQ={l:[],ql:[],qc:[],qw:[]},rS={l:[],ns:[],nc:[]},rCV={l:[],v:[]};
let lOI=-1,lQI=-1,lCVI=-1;

function rPush(buf,lbl,vals){
  buf.l.push(lbl);Object.keys(vals).forEach(k=>buf[k].push(vals[k]));
  if(buf.l.length>WIN){buf.l.shift();Object.keys(vals).forEach(k=>buf[k].shift());}
}

// ── Sync CAM-01 ───────────────────────────────────────────────
function syncV1(vt){
  const ot=lookupOrig(TM1,vt),ci=nearestIdx(OT,ot),lbl=OL[ci]||fmtSec(ot);
  const occ=OC[ci]??0,den=OD[ci]??0,fl=OF[ci]??0,rush=occ>=RT;

  document.getElementById('v1occ').textContent=Math.round(occ);
  document.getElementById('v1den').textContent=Math.round(den);
  const fe=document.getElementById('v1fl');fe.textContent=(fl>=0?'\u2191':'\u2193')+Math.abs(fl).toFixed(1);fe.style.color=fl>=0?'var(--gr)':'var(--re)';
  document.getElementById('tp1').textContent=Math.round(occ);
  document.getElementById('vt1').textContent=fmtSec(vt);
  document.getElementById('rt1').textContent=lbl;
  document.getElementById('cur1').textContent=lbl;
  document.getElementById('t1lbl').textContent=lbl;
  document.getElementById('rfl').style.opacity=rush?'1':'0';
  document.getElementById('ov-rush').style.display=rush?'block':'none';
  document.getElementById('rush-tag').style.display=rush?'inline-block':'none';

  const mp=document.getElementById('m-ppl');mp.innerHTML=Math.round(occ)+'<span class="u"> ppl</span>';mp.style.color=rush?'var(--re)':'var(--ac)';
  document.getElementById('m-ppl-s').textContent=rush?'\u26a1 Rush hour':'Normal';
  const md=document.getElementById('m-den');md.innerHTML=Math.round(den)+'<span class="u">%</span>';md.style.color=den>70?'var(--re)':den>40?'var(--or)':'var(--gr)';
  document.getElementById('m-den-s').textContent=den>70?'\u26a0 High density':den>40?'Moderate':'Normal';

  // ── Conversion sync (driven by entrance video time) ────────
  const {rate:convNow, idx:convIdx}=lookupConversion(ot);
  document.getElementById('tp1-conv').textContent=convNow+'%';
  document.getElementById('cur-conv').textContent=convNow+'%';
  document.getElementById('m-conv').innerHTML=convNow+'<span class="u">%</span>';
  document.getElementById('conv-current').innerHTML=convNow+'<span style="font-size:11px">%</span>';
  document.getElementById('conv-badge').innerHTML=convNow+'%';
  document.getElementById('conv-sync-t').textContent=Math.round(ot);
  document.getElementById('conv-sync-idx').textContent=convIdx>=0?convIdx:'--';

  // Update conversion live chart
  if(convIdx>=0&&convIdx!==lCVI){
    lCVI=convIdx;
    const clbl=CONV_LABELS[convIdx]||fmtSec(CONV_TIMESTAMPS[convIdx]||ot);
    rPush(rCV,clbl,{v:convNow});
    chConvLive.data.labels=rCV.l.slice();
    chConvLive.data.datasets[0].data=rCV.v.slice();
    chConvLive.data.datasets[1].data=rCV.v.map(()=>CONV_AVG);
    chConvLive._si=rCV.l.length-1;chConvLive._sl=clbl;
    chConvLive.update('none');
    document.getElementById('conv-now-lbl').textContent=clbl;
    // Sync panel summary chart scrubber
    if(convPanelChart){convPanelChart._si=convIdx;convPanelChart._sl=clbl;convPanelChart.update('none');}
  }

  if(ci!==lOI){
    lOI=ci;
    rPush(rO,lbl,{v:occ});
    chLive.data.labels=rO.l.slice();chLive.data.datasets[0].data=rO.v.slice();chLive.data.datasets[1].data=rO.v.map(()=>RT);
    chLive._si=rO.l.length-1;chLive._sl=lbl;chLive.update('none');
  }
  chFull._si=ci;chFull._sl=lbl;chFull.update('none');
  chDens._si=ci;chDens._sl=lbl;chDens.update('none');

  if(rush)fireAlert({t:'rush',l:'Rush Hour',m:'High footfall at entrance \u2014 '+Math.round(occ)+' people. Open extra counters.'},'rush');
  document.getElementById('d1').style.background='var(--gr)';
  document.getElementById('d1').style.boxShadow='0 0 8px var(--gr)';
}

// ── Sync CAM-02 ───────────────────────────────────────────────
function syncV2(vt){
  const ot=lookupOrig(TM2,vt),ci=nearestIdx(QT,ot),lbl=QLL[ci]||fmtSec(ot);
  const q=QL[ci]??0,wt=QW[ci]??0,qa=QA[ci]??0,qcv=QC[ci]??0;

  document.getElementById('v2ql').textContent=Math.round(q);
  document.getElementById('v2wt').textContent=wt.toFixed(1);
  document.getElementById('tq2').textContent=Math.round(q);
  document.getElementById('vt2').textContent=fmtSec(vt);
  document.getElementById('rt2').textContent=lbl;
  document.getElementById('cur2').textContent=lbl;
  document.getElementById('t2lbl').textContent=lbl;
  document.getElementById('qfl').style.opacity=qa?'1':'0';
  document.getElementById('ov-queue').style.display=qa?'block':'none';
  document.getElementById('queue-tag').style.display=qa?'inline-block':'none';

  const mq=document.getElementById('m-q');mq.innerHTML=Math.round(q)+'<span class="u"> ppl</span>';mq.style.color=q>=5?'var(--re)':q>=3?'var(--ye)':'var(--gr)';
  document.getElementById('m-q-s').textContent=q>=5?'\u26a0 Critical':q>=3?'Alert':'Normal';
  const mwt=document.getElementById('m-wt');mwt.innerHTML=wt.toFixed(1)+'<span class="u"> min</span>';mwt.style.color=wt>3?'var(--re)':wt>1.5?'var(--ye)':'var(--gr)';

  if(SL.length){
    const si=nearestIdx(SL.map(r=>r.t),ot),sr=SL[si];
    if(sr){
      document.getElementById('v2stf').textContent=sr.ns;
      document.getElementById('live-ns').textContent=sr.ns;
      document.getElementById('live-nc').textContent=sr.nc;
      document.getElementById('m-stf').innerHTML=sr.ns+'<span class="u"> active</span>';
      document.getElementById('stf-badge').textContent=sr.ns+' on floor';
      document.getElementById('m-stf-s').textContent=sr.nc+' cust at counter';
      document.getElementById('t3lbl').textContent=lbl;
      if(ci!==lQI){
        rPush(rS,lbl,{ns:sr.ns,nc:sr.nc});
        chSt.data.labels=rS.l.slice();chSt.data.datasets[0].data=rS.ns.slice();chSt.data.datasets[1].data=rS.nc.slice();
        chSt._si=rS.l.length-1;chSt._sl=lbl;chSt.update('none');
      }
    }
  }
  if(ci!==lQI){
    lQI=ci;
    rPush(rQ,lbl,{ql:q,qc:qcv,qw:wt});
    chQl.data.labels=rQ.l.slice();chQl.data.datasets[0].data=rQ.ql.slice();chQl.data.datasets[1].data=rQ.qc.slice();chQl.data.datasets[2].data=rQ.ql.map(()=>3);
    chQl._si=rQ.l.length-1;chQl._sl=lbl;chQl.update('none');
    chWt._si=ci;chWt._sl=lbl;chWt.update('none');
  }
  if(qa)fireAlert({t:'queue',l:'Queue Alert',m:Math.round(q)+' people in queue at billing \u2014 wait ~'+wt.toFixed(1)+' min.'},'queue');
  document.getElementById('d2').style.background='var(--or)';
  document.getElementById('d2').style.boxShadow='0 0 8px var(--or)';
}

if(HV1){const v=document.getElementById('v1');v.addEventListener('timeupdate',()=>syncV1(v.currentTime));v.addEventListener('pause',()=>{document.getElementById('d1').style.background='var(--mu)';document.getElementById('d1').style.boxShadow='none';});}
if(HV2){const v=document.getElementById('v2');v.addEventListener('timeupdate',()=>syncV2(v.currentTime));v.addEventListener('pause',()=>{document.getElementById('d2').style.background='var(--mu)';document.getElementById('d2').style.boxShadow='none';});}

// Tab switchers
function swF(el,i){el.closest('.tabs').querySelectorAll('.tab').forEach(t=>t.classList.remove('on'));el.classList.add('on');['fp0','fp1','fp2'].forEach((id,j)=>document.getElementById(id).style.display=j===i?'block':'none');}
function swQ(el,i){el.closest('.tabs').querySelectorAll('.tab').forEach(t=>t.classList.remove('on'));el.classList.add('on');['qp0','qp1','qp2'].forEach((id,j)=>document.getElementById(id).style.display=j===i?'block':'none');}

// Alerts
const shownAlerts=[],firedKeys=new Set();
function fireAlert(a,key){
  if(key&&firedKeys.has(key))return;if(key)firedKeys.add(key);
  shownAlerts.unshift({...a,ti:new Date().toLocaleTimeString()});
  if(shownAlerts.length>20)shownAlerts.pop();
  document.getElementById('acnt').textContent=shownAlerts.length;
  document.getElementById('alist').innerHTML=shownAlerts.map(x=>`<div class="ai ${x.t}"><div class="albl">\u25cf ${x.l}</div><div class="amsg">${x.m}</div><div class="atime">${x.ti}</div></div>`).join('');
}
AL.forEach((a,i)=>setTimeout(()=>fireAlert(a,'init'+i),i*300));

// Inventory
(function(){
  const crit=INV.filter(i=>i.status==='CRITICAL').length,low=INV.filter(i=>i.status==='LOW').length;
  const ib=document.getElementById('inv-badge');
  if(crit){ib.textContent=crit+' critical';ib.className='rbadge';}
  else if(low){ib.textContent=low+' low';ib.className='rbadge ye';}
  else{ib.textContent='All OK';ib.className='rbadge gr';}
  document.getElementById('inv-list').innerHTML=INV.map(item=>{
    const bc=item.status==='CRITICAL'?'#ff3355':item.status==='LOW'?'#f5a623':'#00d97e';
    const rs=RS.find(r=>r.product===item.product);
    const et=rs&&rs.empty_min<900?` \u00b7 empty ~${rs.empty_min}min`:'';
    return `<div class="ii"><div class="ii-top"><div class="ii-name">${item.product}</div><span class="ii-st ${item.status}">${item.status}</span></div><div class="ii-bg"><div class="ii-bar" style="width:${Math.min(item.fill_pct,100)}%;background:${bc}"></div></div><div class="ii-txt">${item.fill_pct}% \u00b7 ${item.stock} units${et}</div></div>`;
  }).join('');
})();

// Staff list
(function(){
  if(!STAFF.length){document.getElementById('slist').innerHTML='<div style="padding:10px;font-size:10px;color:var(--mu)">Run billing_zones.py to see staff data</div>';return;}
  document.getElementById('slist').innerHTML=STAFF.map(s=>{
    const h=Math.floor(s.dur_min/60),m=Math.round(s.dur_min%60),d=h>0?`${h}h ${m}m on floor`:`${m} min on floor`;
    return `<div class="si"><div class="sav">${s.id.slice(-3)}</div><div class="sinfo"><div class="sname">Staff ${s.id}</div><div class="sdur">${d}</div></div><div class="sdot"></div></div>`;
  }).join('');
})();

// ML Modal
function openMl(){
  const anomPct=OT.length>0?Math.round(NA/OT.length*100):0;
  const critInv=INV.filter(i=>i.status==='CRITICAL');
  const lowInv=INV.filter(i=>i.status==='LOW');
  document.getElementById('ml-body').innerHTML=`
    <div class="ml-grid">
      <div class="ml-card rf">
        <div class="ml-card-icon">&#129302;</div>
        <div class="ml-card-label">RandomForest Classifier</div>
        <div class="ml-card-algo">Rush Hour Prediction \u00b7 100 estimators \u00b7 5-frame lookahead</div>
        <div class="ml-num">${NR}</div>
        <div class="ml-num-sub">rush windows detected this session</div>
        <div class="ml-bar-wrap"><div class="ml-bar-bg"><div class="ml-bar-fill" style="width:${Math.min(RUSH_ACC,100)}%"></div></div><span class="ml-bar-pct">${RUSH_ACC}%</span></div>
        <div class="ml-detail">Model accuracy on test split \u00b7 Features: count_smooth, density_pct, flow_rate, flow_abs, minute_of_v</div>
        ${NR>0?`<div class="ml-rec re">\u26a0 Recommendation: Open extra billing counters during rush windows. Alert floor staff in advance.</div>`:'<div class="ml-rec gr">\u2705 No upcoming rush hour predicted for this session</div>'}
      </div>
      <div class="ml-card iso">
        <div class="ml-card-icon">&#9889;</div>
        <div class="ml-card-label">IsolationForest</div>
        <div class="ml-card-algo">Footfall Anomaly Detection \u00b7 contamination=0.1 \u00b7 3 features</div>
        <div class="ml-num">${NA}</div>
        <div class="ml-num-sub">anomalous moments detected</div>
        <div class="ml-bar-wrap"><div class="ml-bar-bg"><div class="ml-bar-fill" style="width:${Math.min(anomPct*5,100)}%"></div></div><span class="ml-bar-pct">${anomPct}%</span></div>
        <div class="ml-detail">Flagged ${anomPct}% of session as unusual \u00b7 Features: count_smooth, flow_rate, density_pct</div>
        ${NSA>0?`<div class="ml-rec pu">\u26a0 Staff reallocation needed for ${NSA} minutes \u00b7 Send staff to billing counter</div>`:''}
      </div>
      <div class="ml-card lr">
        <div class="ml-card-icon">&#128230;</div>
        <div class="ml-card-label">LinearRegression</div>
        <div class="ml-card-algo">Inventory Depletion Prediction \u00b7 footfall-driven</div>
        <div class="ml-num">${critInv.length}</div>
        <div class="ml-num-sub">products need immediate restock</div>
        <div class="ml-bar-wrap"><div class="ml-bar-bg"><div class="ml-bar-fill" style="width:${Math.min((critInv.length+lowInv.length)/Math.max(INV.length,1)*100,100)}%"></div></div><span class="ml-bar-pct">${critInv.length+lowInv.length} low</span></div>
        <div class="ml-detail">Depletion rate = stock / time, correlated with customer footfall count per minute</div>
        ${critInv.length>0?`<div class="ml-rec ye">&#128308; Critical: ${critInv.map(i=>i.product).join(', ')}</div>`:''}
      </div>
      <div class="ml-card sa">
        <div class="ml-card-icon">&#128101;</div>
        <div class="ml-card-label">Staff AI \u00b7 Anomaly-driven</div>
        <div class="ml-card-algo">Smart Staff Reallocation \u00b7 Real-time recommendations</div>
        <div class="ml-num">${NSA}</div>
        <div class="ml-num-sub">minutes requiring extra billing staff</div>
        <div class="ml-bar-wrap"><div class="ml-bar-bg"><div class="ml-bar-fill" style="width:${Math.min(NSA/30*100,100)}%"></div></div><span class="ml-bar-pct">${STAFF.length} staff</span></div>
        <div class="ml-detail">Triggered by IsolationForest anomaly flags + density &gt;60% threshold \u00b7 auto-reallocates to billing</div>
      </div>
    </div>
    <div class="ml-section-title">&#128202; CONVERSION ANALYSIS</div>
    <div class="ml-anom-list">
      <div class="ml-anom-item">
        <span class="ml-anom-time">CONVERSION</span>
        <span class="ml-anom-stat">Rate: <b style="color:var(--pu)">${CONV_RATE}%</b></span>
        <span class="ml-anom-stat">Entered: <b>${CONV_ENTERED}</b></span>
        <span class="ml-anom-stat">Billed: <b>${CONV_BILLED}</b></span>
        <span class="ml-anom-stat">Peak: <b style="color:var(--pu)">${CONV_PEAK}%</b></span>
        <span class="ml-anom-stat">Avg: <b>${CONV_AVG}%</b></span>
        <span style="font-size:8px;color:var(--pu);margin-left:auto">${CONV_RATE < 30 ? '⚠️ LOW' : CONV_RATE > 70 ? '✓ GOOD' : '● NORMAL'}</span>
      </div>
    </div>
    ${ANOM_D&&ANOM_D.length?`
    <div class="ml-section-title">&#9889; TOP ANOMALOUS MOMENTS \u2014 ISOLATIONFOREST FLAGS</div>
    <div class="ml-anom-list">
      ${ANOM_D.map(a=>`<div class="ml-anom-item">
        <span class="ml-anom-time">t=${a.t}s</span>
        <span class="ml-anom-stat">Count: <b>${a.c}</b></span>
        <span class="ml-anom-stat">Density: <b style="color:var(--re)">${a.d}%</b></span>
        <span style="font-size:8px;color:var(--pu);margin-left:auto">\u26a0 FLAGGED</span>
      </div>`).join('')}
    </div>`:''}
    <div style="margin-top:14px">
    <div class="ml-section-title">&#128230; FULL INVENTORY \u2014 LINEARREGRESSION PREDICTIONS</div>
    <div class="ml-inv-grid">
      ${INV.map(item=>{
        const bc=item.status==='CRITICAL'?'#ff3355':item.status==='LOW'?'#f5a623':'#00d97e';
        const rs=RS.find(r=>r.product===item.product);
        const et=rs&&rs.empty_min<900?`~${rs.empty_min}min`:'\u2014';
        return `<div class="ml-inv-item">
          <div class="ml-inv-name">${item.product}</div>
          <div class="ml-inv-bar-bg"><div class="ml-inv-bar-fill" style="width:${Math.min(item.fill_pct,100)}%;background:${bc}"></div></div>
          <div class="ml-inv-row"><span class="ml-inv-pct" style="color:${bc}">${item.fill_pct}%</span><span class="ml-inv-tag ${item.status}">${item.status}</span></div>
          <div class="ml-inv-empty">empty: ${et}</div>
        </div>`;
      }).join('')}
    </div></div>`;
  document.getElementById('ml-overlay').classList.add('open');
}
function closeMl(){document.getElementById('ml-overlay').classList.remove('open');}
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeMl();});

setInterval(()=>document.getElementById('clk').textContent=new Date().toLocaleTimeString(),1000);

function exportReport(){
  const lines=['RETAILYTIX \u2014 SMART RETAIL MOBILITY REPORT','='.repeat(50),'Generated : '+new Date().toLocaleString(),'','CAM-01 ENTRANCE: '+SE+' \u2192 '+EE,'  Peak: '+PK+' ppl @ '+PTL,'  Rush: '+RP+'%  Density: '+PD+'%','','CAM-02 BILLING: '+SB+' \u2192 '+EB,'  Max queue: '+MQ+'  Max wait: '+MW+' min','','CONVERSION RATE:','  Current: '+CONV_RATE+'%  ('+CONV_BILLED+'/'+CONV_ENTERED+')','  Peak: '+CONV_PEAK+'%  |  Avg: '+CONV_AVG+'%','','AI ANALYSIS:','  Anomalies detected : '+NA,'  Rush mins predicted: '+NR,'  Staff realloc mins : '+NSA,'  Rush model accuracy: '+RUSH_ACC+'%','','INVENTORY:',...INV.map(i=>`  ${i.product.padEnd(20)} ${i.status.padEnd(10)} ${i.fill_pct}%`),'','STAFF:',...STAFF.map(s=>`  ${s.id}  ${s.dur_min} min on floor`),'','ALERTS:',...shownAlerts.map(a=>`  [${a.l}] ${a.m} \u2014 ${a.ti}`)];
  const b=new Blob([lines.join('\n')],{type:'text/plain'});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='retailytix_'+Date.now()+'.txt';a.click();
}
</script>
</body>
</html>"""

HTML = HTML.replace('__V1_HTML__', V1_HTML)
HTML = HTML.replace('__V2_HTML__', V2_HTML)
HTML = HTML.replace('__DATA_JS__', DATA_JS)

out = os.path.join(OUTPUT_DIR, 'retailytix_FINAL.html')
with open(out, 'w', encoding='utf-8') as f:
    f.write(HTML)

print(f"\n{'='*55}")
print(f"  DONE -> output/retailytix_FINAL.html")
print(f"{'='*55}")
print(f"  Entrance  : {START_ENT} -> {END_ENT}")
print(f"  Billing   : {START_BILL} -> {END_BILL}")
print(f"  Inventory : {len(inv_data)} products")
print(f"  Anomalies : {n_anom} | Rush pred: {n_rush} | Staff alerts: {n_srelo}")
print(f"  Conversion: {conv_rate}% ({conv_billed}/{conv_entered})")
print(f"\n  STEPS:")
print(f"  1. cd output")
print(f"  2. python serve.py")
print(f"  3. Open http://127.0.0.1:9000/retailytix_FINAL.html")
print(f"  4. Click 'ML Insights' button for AI analysis popup")
from scipy.spatial.distance import cdist
import os
from config import OUTPUT_DIR

def run_conversion_tracking(entrance_video_path, counter_video_path, output_path):
    """
    Track conversion rate: people who enter vs people who reach billing counter
    """
    
    LINE_X = 250  # Entrance crossing line X coordinate
    DIST_THRESHOLD = 80  # Distance threshold for grouping
    
    # Billing counter ROI coordinates
    COUNTER_1 = (400, 150, 900, 650)
    COUNTER_2 = (900, 150, 1400, 650)
    
    INTERVAL_SEC = 10  # Update interval in seconds
    FRAME_SKIP = 3  # Process every 3rd frame
    
    model = YOLO("yolov8n.pt")
    
    cap_ent = cv2.VideoCapture(entrance_video_path)
    cap_cnt = cv2.VideoCapture(counter_video_path)
    
    if not cap_ent.isOpened() or not cap_cnt.isOpened():
        print(f"Error: Cannot open videos - {entrance_video_path} or {counter_video_path}")
        return None
    
    # Group people who enter together
    def group_people(centroids):
        if len(centroids) == 0:
            return []
        
        D = cdist(centroids, centroids)
        visited = set()
        groups = []
        
        for i in range(len(centroids)):
            if i in visited:
                continue
            
            group = [i]
            visited.add(i)
            
            for j in range(len(centroids)):
                if i != j and D[i][j] < DIST_THRESHOLD:
                    group.append(j)
                    visited.add(j)
            
            groups.append(group)
        
        return groups
    
    # Simple tracker
    class Tracker:
        def __init__(self):
            self.objects = {}
            self.next_id = 0
        
        def update(self, detections):
            new_objects = {}
            
            for x, y in detections:
                matched = False
                
                for obj_id, (ox, oy) in self.objects.items():
                    if np.linalg.norm([x-ox, y-oy]) < 50:
                        new_objects[obj_id] = (x, y)
                        matched = True
                        break
                
                if not matched:
                    new_objects[self.next_id] = (x, y)
                    self.next_id += 1
            
            self.objects = new_objects
            return self.objects
    
    tracker_ent = Tracker()
    tracker_cnt = Tracker()
    
    entered_groups = set()
    billed_ids = set()
    
    history = []
    timestamps = []
    interval_conv = 0
    last_interval_time = 0
    frame_count = 0
    
    print("Starting conversion tracking...")
    
    while True:
        ret1, f1 = cap_ent.read()
        ret2, f2 = cap_cnt.read()
        
        if not ret1 or not ret2:
            break
        
        frame_count += 1
        
        if frame_count % FRAME_SKIP != 0:
            continue
        
        # ENTRANCE processing
        res1 = model(f1)[0]
        det1 = []
        
        for r in res1.boxes.data:
            x1, y1, x2, y2, conf, cls = r
            if int(cls) == 0:  # person class
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                det1.append((cx, cy))
        
        objs1 = tracker_ent.update(det1)
        centroids = list(objs1.values())
        ids = list(objs1.keys())
        
        groups = group_people(np.array(centroids))
        
        for g in groups:
            crossed = any(centroids[i][0] > LINE_X for i in g)
            if crossed:
                gid = tuple(sorted([ids[i] for i in g]))
                entered_groups.add(gid)
        
        # COUNTER processing
        res2 = model(f2)[0]
        det2 = []
        
        for r in res2.boxes.data:
            x1, y1, x2, y2, conf, cls = r
            if int(cls) == 0:
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                det2.append((cx, cy))
        
        objs2 = tracker_cnt.update(det2)
        
        for oid, (cx, cy) in objs2.items():
            if (COUNTER_1[0] < cx < COUNTER_1[2] and COUNTER_1[1] < cy < COUNTER_1[3]) or \
               (COUNTER_2[0] < cx < COUNTER_2[2] and COUNTER_2[1] < cy < COUNTER_2[3]):
                billed_ids.add(oid)
        
        # Calculate conversion
        entered = len(entered_groups)
        billed = len(billed_ids)
        conversion = (billed / entered * 100) if entered > 0 else 0
        
        video_time = cap_ent.get(cv2.CAP_PROP_POS_MSEC) / 1000
        
        if video_time - last_interval_time >= INTERVAL_SEC:
            interval_conv = conversion
            history.append(round(interval_conv, 1))
            timestamps.append(round(video_time))
            last_interval_time = video_time
            
            # Print progress
            print(f"Time: {video_time:.0f}s | Entered: {entered} | Billed: {billed} | Conversion: {conversion:.1f}%")
    
    cap_ent.release()
    cap_cnt.release()
    
    # Save conversion data
    conversion_data = {
        "current_conversion": round(conversion, 1),
        "entered_total": entered,
        "billed_total": billed,
        "history": history,
        "timestamps": timestamps,
        "labels": [f"{t//60}:{t%60:02d}" for t in timestamps],
        "peak_conversion": round(max(history) if history else 0, 1),
        "avg_conversion": round(sum(history) / len(history) if history else 0, 1)
    }
    
    output_file = os.path.join(output_path, "conversion.json")
    with open(output_file, "w") as f:
        json.dump(conversion_data, f, indent=2)
    
    print(f"\n✓ Conversion tracking complete!")
    print(f"  Data saved to: {output_file}")
    print(f"  Final conversion rate: {conversion:.1f}% ({billed}/{entered})")
    
    return conversion_data

if __name__ == "__main__":
    # Update these paths to match your video files
    entrance_video = os.path.join(OUTPUT_DIR, "entrance_web.mp4")
    counter_video = os.path.join(OUTPUT_DIR, "billing_web.mp4")
    
    if os.path.exists(entrance_video) and os.path.exists(counter_video):
        run_conversion_tracking(entrance_video, counter_video, OUTPUT_DIR)
    else:
        print("Video files not found. Please check paths:")
        print(f"  - {entrance_video}")
        print(f"  - {counter_video}")