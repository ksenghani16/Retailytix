# alert_engine.py — Anomaly Detection + Staff Reallocation Alerts
# Reads all output CSVs from main.py
# ML: IsolationForest detects unusual footfall patterns

import pandas as pd
import numpy as np
import os, random, time
from datetime import datetime
from sklearn.ensemble import IsolationForest

OUTPUT_DIR = "output"

def detect_anomalies():
    print("\n[ML] IsolationForest — anomaly detection...")
    path = os.path.join(OUTPUT_DIR, "entrance_clean.csv")
    if not os.path.exists(path):
        print("  ❌ entrance_clean.csv not found — run main.py first")
        return None

    df = pd.read_csv(path)
    X  = df[['count_smooth', 'flow_rate', 'density_pct']].fillna(0).values

    iso = IsolationForest(contamination=0.1, random_state=42)
    df['anomaly'] = iso.fit_predict(X)  # -1 = anomaly, 1 = normal

    anomalies = df[df['anomaly'] == -1]
    df.to_csv(os.path.join(OUTPUT_DIR, "anomaly_report.csv"), index=False)

    print(f"  Found {len(anomalies)} anomalous moments in footfall data")
    print(f"  ✅ anomaly_report.csv saved")

    if len(anomalies) > 0:
        print("\n  ANOMALY ALERTS:")
        for _, row in anomalies.head(5).iterrows():
            print(f"  ⚠ t={row['time_sec']:.0f}s — count={row['count_smooth']:.0f} "
                  f"density={row['density_pct']:.0f}% — UNUSUAL PATTERN")
    return df

def generate_staff_alerts(df_anomaly):
    print("\n[STAFF] Generating reallocation recommendations...")
    random.seed(int(time.time()))

    staff_zones = ['Entrance', 'Billing', 'Staples', 'Dairy', 'Manager']
    rows = []

    for minute in range(30):
        # More staff needed during anomaly or rush minutes
        needs_extra = False
        if df_anomaly is not None:
            minute_data = df_anomaly[df_anomaly['time_sec'].between(
                minute*60, (minute+1)*60)]
            if len(minute_data) > 0:
                needs_extra = (minute_data['anomaly'] == -1).any() or \
                              minute_data['density_pct'].max() > 60

        rows.append({
            'minute':           minute,
            'extra_staff_needed': needs_extra,
            'recommended_zone': 'Billing' if needs_extra else 'Normal',
            'action':           'SEND STAFF TO BILLING' if needs_extra else 'Normal ops'
        })

    df_staff = pd.DataFrame(rows)
    df_staff.to_csv(os.path.join(OUTPUT_DIR, "staff_reallocation.csv"), index=False)
    print(f"  ✅ staff_reallocation.csv saved")

    alerts = df_staff[df_staff['extra_staff_needed']]
    print(f"\n  STAFF ALERTS — {len(alerts)} minutes need extra staff:")
    for _, row in alerts.iterrows():
        print(f"  ⚠ Minute {row['minute']:02d} — {row['action']}")

if __name__ == "__main__":
    print("╔══════════════════════════╗")
    print("║  ALERT ENGINE            ║")
    print("╚══════════════════════════╝")
    df_anomaly = detect_anomalies()
    generate_staff_alerts(df_anomaly)
    print("\n  DONE ✅")