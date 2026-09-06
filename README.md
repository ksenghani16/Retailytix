# Retailytix

### AI-powered store intelligence from everyday CCTV footage

Retailytix turns supermarket video into practical operating signals: how many people are entering, where the store is getting crowded, whether billing queues need attention, which products need replenishing, and when staff should be reallocated.

Built for **Smart IT for Mobility**, Retailytix combines computer vision, classical machine learning, and an operations dashboard into one store analytics workflow.

> **Project highlight:** Consolation Prize, Colloquium 2026, AI-Powered Software / IT for Smart Mobility, SFIT, April 2026.

## Demo

[Watch the Retailytix demo](https://drive.google.com/file/d/1S5mzj0mYeUaHcOm9bxQtCy0LlRVfJr2Q/view?usp=sharing)

The demo can showcase the complete flow: two CCTV feeds, YOLOv8 detections, queue and heatmap analysis, ML predictions, generated alerts, and the dashboard view.

## Why Retailytix?

Store teams often have cameras but limited time to interpret them. Retailytix acts as an analytics layer over existing footage, helping teams move from passive monitoring to timely action.

| Store question | Retailytix answer |
| --- | --- |
| How busy is the store? | Footfall, density, flow rate, and rush-hour flags |
| Are customers waiting too long? | Queue length, estimated wait time, and billing alerts |
| Where do customers spend time? | Movement heatmaps and dwell analysis |
| When should stock be replenished? | Shelf status and predicted stock-out schedules |
| Is something unusual happening? | Isolation Forest anomaly detection |
| Where is extra staff needed? | Staff reallocation recommendations |

## Feature set

### Computer vision and video analytics

- YOLOv8 person detection on entrance and billing-camera footage
- Frame sampling and preprocessing for a faster analysis pass
- Footfall counts and smoothed occupancy trends
- Entry/exit flow tracking support
- Customer movement heatmaps
- Store density percentage and rush-hour thresholds
- Billing queue length and estimated waiting time
- Dwell-time scoring for slow or high-retention zones
- Annotated output video and chart dashboard generation

### Predictive and operational intelligence

- **Random Forest:** predicts whether the next time window is likely to be rush hour
- **Linear Regression:** estimates when product inventory will reach zero
- **Isolation Forest:** identifies unusual footfall and density patterns
- Inventory statuses: `OK`, `LOW`, and `CRITICAL`
- Staff alerts and recommended zone reallocation
- CSV reports for downstream dashboard and analysis workflows

## Architecture
<img width="431" height="338" alt="image" src="https://github.com/user-attachments/assets/01508b67-94aa-4ff8-94fb-2e81cc18badb" />


```mermaid
flowchart LR
    A[Entrance CCTV] --> B[YOLOv8 detection]
    C[Billing CCTV] --> B
    B --> D[Feature engineering]
    D --> E[Footfall and heatmaps]
    D --> F[Queue and wait time]
    D --> G[Dwell and density]
    D --> H[ML modules]
    H --> H1[Random Forest rush prediction]
    H --> H2[Linear Regression restock forecast]
    H --> H3[Isolation Forest anomalies]
    E --> I[CSV and image outputs]
    F --> I
    G --> I
    H1 --> I
    H2 --> I
    H3 --> I
    I --> J[Generated dashboard]
    I --> K[Flask static server]
```

## Repository layout

```text
.
├── main.py                    # YOLO detection, cleaning, queue, dwell, charts, video
├── inventory_module.py        # Inventory feed and Linear Regression forecast
├── ml_predictor.py            # Random Forest rush-hour prediction
├── alert_engine.py            # Isolation Forest and staff alerts
├── generate_dashboard.py      # Builds the HTML analytics dashboard
├── run_all.py                 # Runs the complete processing pipeline
├── config.py                  # Input videos and analysis thresholds
├── requirements.txt           # Python dependencies
└── output/                    # Generated reports, charts, and dashboard assets
```

## Quick start

### 1. Create an environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\\Scripts\\activate` instead.

### 2. Configure the camera videos

Open `config.py` and set `VIDEO_ENTRANCE` and `VIDEO_BILLING` to local video files. The checked-in defaults are Windows example paths, so they must be changed when running in Linux, macOS, or another machine.

The main configurable controls include:

```python
YOLO_MODEL = "yolov8n.pt"
PERSON_CONF = 0.4
PROCESS_EVERY_N = 5
STORE_CAPACITY = 30
QUEUE_ALERT_COUNT = 5
```

The YOLOv8 model is downloaded by Ultralytics on first use and is intentionally ignored by Git.

### 3. Run the pipeline

```bash
python run_all.py
```

This runs video analysis, inventory forecasting, rush prediction, anomaly detection, and staff alert generation. Results are written to `output/`.

To run individual stages:

```bash
python main.py
python inventory_module.py
python ml_predictor.py
python alert_engine.py
```

### 4. Generate and view the dashboard

After the analysis outputs exist:

```bash
python generate_dashboard.py
cd output
python serve.py
```

Open [http://127.0.0.1:9000/retailytix_FINAL.html](http://127.0.0.1:9000/retailytix_FINAL.html) in a browser.

## Generated outputs

Typical artifacts include:

- `entrance_clean.csv` and `billing_queue.csv`
- `entrance_detections.csv` and `billing_detections.csv`
- `*_heatmap.png` and `dashboard.png`
- `dwell_analysis.csv`
- `inventory_feed.csv` and `restock_schedule.csv`
- `rush_predictions.csv` and `retail_model.pkl`
- `anomaly_report.csv` and `staff_reallocation.csv`
- Generated annotated video and dashboard assets

Generated media and trained model files are ignored where appropriate to keep the repository lightweight.

## Technology stack

`Python` · `OpenCV` · `YOLOv8 / Ultralytics` · `NumPy` · `Pandas` · `scikit-learn` · `Matplotlib` · `Flask`

The wider Retailytix project also includes a role-based portal concept built with React, TypeScript, and PostgreSQL. This repository contains the Python analytics pipeline and generated dashboard implementation.

## Performance snapshot

The project presentation reported:

- **84.2%** accuracy for rush-hour prediction using Random Forest
- **84.34%** accuracy for stock forecasting using Linear Regression
- Real-time analytics workflow designed for **two supermarket cameras**
- **Seven** dashboard analytics modules covering traffic, queues, inventory, dwell, density, predictions, and alerts

These figures depend on the training/evaluation data and video configuration used for the project demonstration.

## Responsible use

Retailytix is designed for aggregate store operations analytics. Use appropriate signage, consent, retention policies, access controls, and local privacy requirements when processing CCTV footage. The pipeline focuses on person counts and movement signals rather than identity recognition.

## Roadmap

- Replace demo video paths with environment-based configuration
- Add persistent PostgreSQL storage for generated metrics
- Connect the analytics outputs to the React/TypeScript portal
- Add automated tests and reproducible evaluation datasets
- Support live camera streams alongside uploaded video

## Author

**Khushi Senghani** · Retailytix, 2025–2026
