# Retail Store Shelf Stockout Detector

Computer vision system for detecting empty shelf spaces (`shelf_void`) in retail stores using **YOLO11**, **shelf-row ROI zone analytics**, **temporal alert debouncing**, and an interactive **Streamlit dashboard**.

---

## Key Features

- **Shelf Void Detection (`YOLO11n`):** Single-class object detector trained at `640×640` on a merged, audited 2,087-image retail shelf dataset.
- **Multi-Source Inference:** Supports single images, image folders, video files (`.mp4`, `.avi`, `.mov`, `.mkv`), webcams, and RTSP/HTTP camera streams.
- **Shelf-Row ROI Zones (`shelf_zones.yaml`):** Optional normalized `[0, 1]` shelf polygons (`top_shelf`, `middle_shelf`, `bottom_shelf`) that filter out-of-shelf false positives, compute union-mask void coverage `%` (preventing double-counting from overlapping boxes), and classify zone severity (`OK`, `LOW_STOCK`, `CRITICAL_STOCKOUT`).
- **Temporal Smoothing & Alerting (`alerts.py`):** $N$-frame persistence (`persistence_frames`) and resolution hysteresis (`resolve_frames`) prevent transient occlusions (e.g., shoppers walking past) from firing false alerts, with per-zone cooldowns, severity escalation, snapshot capture, and SQLite (`logs/alerts.db`) + JSONL (`logs/alerts.jsonl`) persistence.
- **Unified CLI & Streamlit Dashboard:** Run training, evaluation, inference, or launch the web UI from [`main.py`](main.py).

---

## Dataset Summary

Merged and deduplicated (SHA-256) into [`data/merged/data.yaml`](data/merged/data.yaml) with a unified single class (`nc: 1`, `names: ['shelf_void']`) from:
1. [Empty Shelf Detection v15](https://universe.roboflow.com/policenta/empty-shelf-detection/dataset/15) (`Void` → `shelf_void`)
2. [Retail Stockout v2](https://universe.roboflow.com/aras-workspace-raj5c/retail-stockout/dataset/2) (`empty_shelf` → `shelf_void`; `product_cluster` dropped)

| Split | Images | Label Files | `shelf_void` Boxes | Background Images | Median Normalized Box Area |
|---|---:|---:|---:|---:|---:|
| `train` | 1,453 | 1,453 | 7,378 | 6 | 0.0041 |
| `valid` | 420 | 420 | 2,153 | 2 | 0.0041 |
| `test` | 214 | 214 | 1,146 | 0 | 0.0037 |
| **Total** | **2,087** | **2,087** | **10,677** | **8** | — |

---

## Model & Evaluation Metrics

Evaluated on the **214-image holdout `test` split** (`1,146` `shelf_void` instances) using [`models/best.pt`](models/best.pt) (`YOLO11n` fused: `2,597,051` parameters, `6.4 GFLOPs`) at `imgsz=640`, `conf=0.001`, `iou=0.60` (recorded in [`outputs/eval/test_metrics.json`](outputs/eval/test_metrics.json)):

| Metric | Score |
|---|---:|
| **Precision** | **0.7432** |
| **Recall** | **0.6361** |
| **F1 Score** | **0.6855** |
| **mAP@50** | **0.7273** |
| **mAP@50-95** | **0.3774** |

### CPU Inference Latency
Measured on **AMD Ryzen 5 8500G** (`torch-2.15.0+cpu`, `imgsz=640`):

| Stage | Time / Image |
|---|---:|
| Preprocess | 1.59 ms |
| Inference | 31.53 ms |
| Postprocess | 0.59 ms |
| **Total** | **~33.71 ms (~29.7 FPS)** |

Evaluation plots (`BoxPR_curve.png`, `BoxF1_curve.png`, `BoxP_curve.png`, `BoxR_curve.png`, `confusion_matrix.png`, and `val_batch*_pred.jpg`) are generated in `outputs/eval/test_eval/`.

---

## Project Structure

```text
├── main.py                             # Unified CLI (audit-data, package-data, train, evaluate, infer, dashboard)
├── pyproject.toml                      # uv project configuration & dependencies
├── requirements.txt                    # Pip/Colab dependency list
├── configs/
│   ├── train.yaml                      # YOLO11 training hyperparameters (imgsz=640, flipud=0.0, cos_lr=true)
│   ├── infer.yaml                      # Default weights path, imgsz, conf=0.25, iou=0.50
│   └── shelf_zones.yaml                # Normalized shelf ROI polygons & severity thresholds
├── notebooks/
│   └── colab_train.ipynb               # GPU training notebook for Google Colab / Kaggle
├── src/stockout_detector/
│   ├── config.py                       # YAML config loader & path resolution
│   ├── data_utils.py                   # Dataset integrity audit & Colab zip packager
│   ├── train.py                        # Local/CLI YOLO11 training wrapper
│   ├── evaluate.py                     # Holdout split evaluation & JSON metrics export
│   ├── detector.py                     # Image/folder/video/webcam/RTSP inference + RGB visualization
│   ├── shelf_zones.py                  # ROI polygon filtering & union-mask void % calculation
│   ├── alerts.py                       # N-frame persistence, cooldowns, SQLite & JSONL logging
│   └── pipeline.py                     # End-to-end detection -> zone -> alert orchestration
└── app/
    └── dashboard.py                    # Streamlit web interface
```

---

## Setup

Requires Python `>=3.14` (configured in `.python-version`) and [`uv`](https://docs.astral.sh/uv/):

```powershell
uv sync
```

Place trained weights at `models/best.pt` (either trained locally or downloaded from Colab via [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb)).

---

## Usage

### 1. Audit & Package Dataset
```powershell
uv run main.py audit-data
uv run main.py package-data
```

### 2. Train & Evaluate
```powershell
# Train locally using configs/train.yaml (or pass --model yolo11s.pt)
uv run main.py train --config configs/train.yaml

# Evaluate on the 214-image test split
uv run main.py evaluate --weights models/best.pt --split test
```

### 3. Run Inference (Image, Video, Webcam, or RTSP)
```powershell
# Single image with shelf ROI zones enabled
uv run main.py infer --source path\to\shelf.jpg --enable-zones --output outputs\result.jpg --no-alerts

# Video file with N-frame alert persistence and output video
uv run main.py infer --source path\to\aisle.mp4 --enable-zones --persistence 5 --cooldown 300 --output outputs\annotated.mp4

# Live webcam or RTSP camera feed
uv run main.py infer --source 0 --enable-zones --show
```

### 4. Launch Streamlit Dashboard
```powershell
uv run main.py dashboard
```
Provides three tabs: **Image Inspection**, **Video / Live Stream**, and **Alert History** (backed by `logs/alerts.db` with CSV export).

---

## Configuration

- **[`configs/train.yaml`](configs/train.yaml):** Controls base weights (`yolo11n.pt` / `yolo11s.pt`), `epochs=60`, `patience=15`, `imgsz=640`, `cos_lr=true`, and shelf-safe augmentations (`flipud=0.0`).
- **[`configs/infer.yaml`](configs/infer.yaml):** Sets inference defaults (`weights=models/best.pt`, `imgsz=640`, `conf=0.25`, `iou=0.50`, `max_det=300`).
- **[`configs/shelf_zones.yaml`](configs/shelf_zones.yaml):** Defines normalized shelf polygons and `low_stock_pct` (`10.0%`) / `critical_pct` (`25.0%`) thresholds (`enabled: false` by default; falls back to full-frame monitoring unless enabled in config or via `--enable-zones`).
