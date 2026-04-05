# run_all.py — Run the entire Retailytix pipeline
# Step 1: main.py (video detection)
# Step 2: inventory_module.py
# Step 3: ml_predictor.py
# Step 4: alert_engine.py

import subprocess, sys, time

steps = [
    ("main.py",              "Video detection + heatmap + queue"),
    ("inventory_module.py",  "Inventory feed + restock prediction"),
    ("ml_predictor.py",      "Rush hour ML prediction"),
    ("alert_engine.py",      "Anomaly detection + staff alerts"),
]

for script, desc in steps:
    print(f"\n{'='*50}")
    print(f"  RUNNING: {script} — {desc}")
    print(f"{'='*50}")
    start = time.time()
    result = subprocess.run([sys.executable, script])
    elapsed = time.time() - start
    if result.returncode == 0:
        print(f"  ✅ {script} done in {elapsed:.1f}s")
    else:
        print(f"  ❌ {script} failed — check errors above")
        break

print("\n" + "="*50)
print("  ALL MODULES COMPLETE")
print("  Check output/ folder for all results")
print("="*50)
