# ml_predictor.py — Rush Hour Prediction using RandomForest
# Reads: output/entrance_clean.csv  (produced by main.py)
# ML: RandomForest classifies next-5-min as rush or normal

import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

OUTPUT_DIR = "output"

def run_rush_prediction():
    print("╔══════════════════════════╗")
    print("║  ML RUSH PREDICTOR       ║")
    print("╚══════════════════════════╝")

    path = os.path.join(OUTPUT_DIR, "entrance_clean.csv")
    if not os.path.exists(path):
        print("  ❌ entrance_clean.csv not found — run main.py first")
        return

    df = pd.read_csv(path)
    print(f"  Loaded {len(df)} rows from entrance_clean.csv")

    # Feature engineering
    df['hour']        = (df['time_sec'] // 3600).astype(int)
    df['minute_of_v'] = (df['time_sec'] // 60).astype(int)
    df['flow_abs']    = df['flow_rate'].abs()

    # Shift target: predict if rush 5 rows ahead (future rush)
    df['future_rush'] = df['is_rush'].shift(-5).fillna(False).astype(int)

    features = ['count_smooth', 'density_pct', 'flow_rate',
                'flow_abs', 'minute_of_v']
    df = df.dropna(subset=features)

    X = df[features].values
    y = df['future_rush'].values

    if len(X) < 20:
        print("  ❌ Not enough data rows to train. Need more video frames.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)

    print(f"\n  RandomForest trained — accuracy: {acc*100:.1f}%")
    print("\n" + classification_report(y_test, model.predict(X_test),
                                       target_names=['Normal','Rush Hour']))

    # Save predictions
    df['predicted_rush'] = model.predict(X)
    df[['time_sec','minute_of_v','count_smooth',
        'is_rush','predicted_rush']].to_csv(
        os.path.join(OUTPUT_DIR, "rush_predictions.csv"), index=False)

    # Save model
    model_path = os.path.join(OUTPUT_DIR, "retail_model.pkl")
    joblib.dump(model, model_path)

    # Feature importance
    print("\n  Feature importances:")
    for fname, imp in sorted(zip(features, model.feature_importances_),
                             key=lambda x: -x[1]):
        bar = "█" * int(imp * 40)
        print(f"  {fname:20s} {bar} {imp:.3f}")

    print(f"\n  ✅ rush_predictions.csv saved")
    print(f"  ✅ retail_model.pkl saved")

    # Live alerts
    print("\n" + "="*50)
    print("  RUSH HOUR ALERTS (from predictions)")
    print("="*50)
    upcoming = df[df['predicted_rush'] == 1]
    if len(upcoming) > 0:
        first_t = upcoming.iloc[0]['time_sec']
        print(f"  ⚠ Rush hour predicted starting at t={first_t:.0f}s "
              f"(min {int(first_t//60)})")
        print(f"  → Recommendation: open extra counters, alert staff")
    else:
        print("  ✅ No rush hour predicted in remaining video")

if __name__ == "__main__":
    run_rush_prediction()