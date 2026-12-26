# CIFAR-10 Vision Studio

An end-to-end **PyTorch image classification & Grad-CAM explainability project** comparing a custom CNN trained from scratch against ImageNet-pretrained transfer learning models (**ResNet18** and **MobileNetV2**) on **CIFAR-10**, served through an interactive **Flask web dashboard**.

## Key Highlights

- **Strict ML Pipeline (`src/data.py`)**
  - Full integrity audit: shape, dtype, NaN/Inf, invalid labels, blank images, internal exact duplicates, and **MD5 train↔val / train↔test overlap check** (zero overlap).
  - Stratified Train/Validation split (`45,000` / `5,000`, seed `42`) performed **before** computing channel normalization statistics (`mean=[0.4911, 0.4821, 0.4464]`, `std=[0.2469, 0.2434, 0.2616]`).
- **4-Model Benchmark (`src/models.py`, `src/train.py`, `src/evaluate.py`)**
  - **Naive Random Baseline** (balanced prior sanity check)
  - **Custom CIFAR CNN** — lightweight 3-stage residual-style ConvNet (`308,650` params, `1.20 MB`, trained from scratch at `32×32`)
  - **ResNet18 (Transfer)** — ImageNet-pretrained ResNet18 with `layer4` + regularized head fine-tuned at `64×64`
  - **MobileNetV2 (Transfer)** — ImageNet-pretrained MobileNetV2 with final 3 inverted residual blocks + head fine-tuned at `64×64`
- **Comprehensive Evaluation**
  - Top-1 / Top-3 Accuracy, Macro & Weighted Precision / Recall / F1, Log-Loss, Expected Calibration Error (ECE)
  - **Bootstrap 95% confidence intervals** for Accuracy and Macro-F1
  - Confusion matrices, top confused pairs, reliability diagrams, brightness/contrast **slice-based error analysis**, highest-confidence misclassification gallery, and Grad-CAM showcase
- **Interactive Flask Web App (`app.py`)**
  - Drag-and-drop / click / clipboard-paste image upload + 10 bundled CIFAR-10 test samples for one-click testing
  - Model switcher + **Compare All** side-by-side mode
  - **Live pure-PyTorch Grad-CAM** with `Overlay` / `Heatmap` / `Original` toggle and opacity slider
  - Dedicated tabs for **Model Comparison**, **Evaluation & Errors**, and **Data & EDA**

## Benchmark Results (Held-Out Stratified Test Set, `n=2,000`)

| Model | Family | Top-1 Acc | 95% CI | Top-3 Acc | Macro F1 | Log-Loss | ECE | Params | Size | CPU Latency |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Random Baseline | Baseline | 10.15% | 8.80–11.60% | 30.00% | 10.13% | 2.3026 | — | 0 | — | — |
| Custom CIFAR CNN | From Scratch | 52.30% | 50.30–54.55% | 84.10% | 51.80% | 1.3167 | 0.0498 | 308,650 | 1.20 MB | **6.86 ms** |
| MobileNetV2 (Transfer) | Transfer Learning | 73.95% | 72.05–75.80% | 94.15% | 73.86% | 0.7719 | **0.0297** | 2,236,682 | 8.76 MB | 15.23 ms |
| **ResNet18 (Transfer)** ★ | Transfer Learning | **77.75%** | **75.85–79.60%** | **95.00%** | **77.57%** | **0.6861** | 0.0639 | 11,181,642 | 42.73 MB | 12.96 ms |

### Key Error & Slice Findings (Best Model: ResNet18)

- **Strongest classes (F1):** `truck` (85.8%), `automobile` (85.6%), `horse` (82.4%), `ship` (81.5%), `frog` (80.6%)
- **Hardest class (F1):** `cat` (61.3%)
- **Top confusions:** `ship → airplane` (35), `cat → dog` (31), `dog → cat` (27), `cat → frog` (19), `automobile → truck` (18)
- **Brightness slice gap:** Dark Q1 `75.11%` vs Medium Q2 `77.93%` vs Bright Q3 `80.21%` (**+5.1 pts** higher accuracy on brighter images)
- **Operational trade-off:** ResNet18 wins on accuracy (`77.75%`), MobileNetV2 is **~5× smaller** (`8.76 MB`) and **best calibrated** (`ECE=0.0297`), and Custom CNN is the **fastest & tiniest** (`6.86 ms`, `1.20 MB`).

## Project Structure

```text
cifar10-image-classifier/
├── app.py                   # Flask web server & REST API
├── requirements.txt         # Pinned dependencies
├── src/
│   ├── config.py            # Paths, CIFAR-10 classes, model specs, seeds
│   ├── data.py              # Download, MD5 integrity/leakage audit, splits, DataLoaders
│   ├── models.py            # SmallCIFARCNN, ResNet18 & MobileNetV2 transfer wrappers
│   ├── gradcam.py           # Pure-PyTorch Grad-CAM & turbo colormap overlay renderer
│   ├── train.py             # Training & benchmarking CLI
│   ├── evaluate.py          # Metrics, bootstrap CIs, ECE, slices & matplotlib reports
│   └── predictor.py         # Lazy-loading inference service for Flask & CLI
├── models/                  # Trained checkpoints (.pt) & registry.json
├── reports/                 # metrics.json, model_comparison.csv, eda_report.json, PNG charts
├── static/
│   ├── css/style.css        # Modern dark-mode studio UI
│   ├── js/app.js            # Upload/paste, Grad-CAM controls, comparison & EDA tabs
│   └── samples/             # Exported CIFAR-10 test samples for one-click UI testing
├── templates/index.html     # Responsive dashboard template
└── tests/
    ├── test_models.py       # Architecture, split balance, Grad-CAM unit tests
    └── test_app.py          # Flask API & prediction integration tests
```

## Quick Start (Windows PowerShell)

### 1. Create virtual environment & install dependencies

For full local PyTorch training, autograd Grad-CAM, and testing:

```powershell
cd cifar10-image-classifier
python -m venv .venv
.\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip.exe install -r requirements-dev.txt
```

For lightweight inference only (matches Vercel — no PyTorch needed):

```powershell
.\.venv\Scripts\pip.exe install -r requirements.txt
$env:INFERENCE_BACKEND="lite"
.\.venv\Scripts\python.exe app.py
```

### Deploy on Vercel

This repo is pre-configured for **Vercel zero-config Flask deployment** (`.vercelignore` + minimal `requirements.txt` with `flask`, `numpy`, `Pillow` only — no legacy `vercel.json`):
- Trained checkpoints are exported as BN-folded float16 `.npz` bundles (`models/*_fp16.npz`, **24.24 MB total**) via `python -m src.export_lite`.
- Total runtime + weights bundle is **~75 MB unzipped** (well under Vercel's 250 MB limit), with **60/60 exact top-1 prediction parity** against PyTorch across all 3 models and all 20 bundled test samples.
- Simply import `https://github.com/adiba2003/cifar10-image-classifier` in Vercel and click **Deploy** (no extra env vars required — `app.py` auto-selects `cpu-numpy` when PyTorch isn't installed).

### 2. Run the Flask web app

```powershell
.\.venv\Scripts\python.exe app.py
```

Open **http://127.0.0.1:5000** in your browser.

### 3. Re-train models (optional)

Fast stratified CPU benchmark (default — matches the reported metrics above):

```powershell
.\.venv\Scripts\python.exe -m src.train --epochs-cnn 10 --epochs-tl 4 --max-train 4000 --max-val 1000 --max-test 2000
```

Full dataset run (recommended with a GPU for maximum accuracy):

```powershell
.\.venv\Scripts\python.exe -m src.train --full --epochs-cnn 20 --epochs-tl 10
```

### 4. Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## REST API Endpoints

| Endpoint | Method | Description |
| --- | --- | --- |
| `/` | `GET` | Web dashboard UI |
| `/health` | `GET` | Server health, loaded model count, best model & device |
| `/api/models` | `GET` | Registered models, split metadata, class names & emojis |
| `/api/samples` | `GET` | Bundled CIFAR-10 test samples for quick testing |
| `/api/metrics` | `GET` | Full evaluation report (`metrics.json`) |
| `/api/eda` | `GET` | Data integrity, leakage audit & normalization stats (`eda_report.json`) |
| `/api/predict` | `POST` | Multipart (`image` or `sample_id`) + `model`, `compare_all`, `gradcam`, `alpha` |
