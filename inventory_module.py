# inventory_module.py — Shelf Gap Prediction + Inventory Alerts
# Run this AFTER main.py has finished
# ML used: LinearRegression (predicts when stock hits zero)

import pandas as pd
import numpy as np
import random, time, os
from datetime import datetime
from sklearn.linear_model import LinearRegression

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def generate_inventory(duration_minutes=30):
    random.seed(int(time.time()))
    np.random.seed(int(time.time()) % 9999)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    products = [
        ("Rice 5kg",      "Staples",    50,  0.04),
        ("Milk 1L",       "Dairy",      60,  0.09),
        ("Chips 200g",    "Snacks",    100,  0.10),
        ("Bread Loaf",    "Bakery",     45,  0.11),
        ("Soft Drink",    "Beverages",  90,  0.12),
        ("Detergent 1kg", "Household",  35,  0.03),
    ]

    rows = []
    for name, category, initial, base_rate in products:
        stock = float(initial)
        for minute in range(duration_minutes + 1):
            rush  = 1.8 if 10 <= minute <= 20 else 1.0
            sold  = max(0, np.random.poisson(base_rate * rush))
            stock = max(0, stock - sold)
            fill  = round(stock / initial, 3)
            rows.append({
                'run_id': run_id, 'minute': minute,
                'product': name, 'category': category,
                'stock_units': int(stock), 'fill_pct': fill,
                'status': 'CRITICAL' if fill < 0.20 else
                          'LOW'      if fill < 0.35 else 'OK',
                'restock_needed': fill < 0.35
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "inventory_feed.csv"), index=False)
    print(f"  ✅ inventory_feed.csv saved ({len(df)} rows)")
    return df

def predict_restock(df):
    print("\n[ML] LinearRegression — predicting restock times...")
    schedule = []

    for product in df['product'].unique():
        pdf = df[df['product'] == product].copy()
        X   = pdf['minute'].values.reshape(-1, 1)
        y   = pdf['stock_units'].values

        model = LinearRegression()
        model.fit(X, y)

        # Predict when stock hits 0
        if model.coef_[0] < 0:
            restock_min = int(-model.intercept_ / model.coef_[0])
        else:
            restock_min = 999  # not depleting

        current_fill = pdf.iloc[-1]['fill_pct']
        status       = pdf.iloc[-1]['status']

        schedule.append({
            'product':          product,
            'current_fill_pct': round(current_fill * 100, 1),
            'status':           status,
            'predicted_empty_min': min(restock_min, 999),
            'restock_urgency':  'NOW'    if status == 'CRITICAL' else
                                'SOON'   if status == 'LOW'      else 'LATER'
        })

        print(f"  {product:20s} | fill={current_fill*100:.0f}% "
              f"| status={status:8s} | empties at min ~{min(restock_min,999)}")

    df_sched = pd.DataFrame(schedule)
    df_sched.to_csv(os.path.join(OUTPUT_DIR, "restock_schedule.csv"), index=False)
    print(f"\n  ✅ restock_schedule.csv saved")

    # Print alerts
    print("\n" + "="*50)
    print("  INVENTORY ALERTS")
    print("="*50)
    for _, row in df_sched.iterrows():
        if row['restock_urgency'] == 'NOW':
            print(f"  🔴 CRITICAL — {row['product']} only {row['current_fill_pct']}% left — RESTOCK NOW")
        elif row['restock_urgency'] == 'SOON':
            print(f"  🟡 LOW      — {row['product']} at {row['current_fill_pct']}% — restock soon")

    return df_sched

if __name__ == "__main__":
    print("╔══════════════════════════╗")
    print("║  INVENTORY MODULE        ║")
    print("╚══════════════════════════╝")
    df_inv   = generate_inventory(duration_minutes=30)
    df_sched = predict_restock(df_inv)
    print("\n  DONE ✅")