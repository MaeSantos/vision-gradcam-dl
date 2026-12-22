<p align="center">
  <img src="assets/banner.png" alt="Vision Grad-CAM" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-6366F1?style=flat-square" alt="Python 3.11+" />
  <a href="https://github.com/MaeSantos/vision-gradcam-dl/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/MaeSantos/vision-gradcam-dl/ci.yml?branch=main&style=flat-square&label=CI" alt="CI" />
  </a>
  <img src="https://img.shields.io/badge/license-MIT-E11D48?style=flat-square" alt="MIT License" />
  <img src="https://img.shields.io/badge/stack-PyTorch%20%7C%20ONNX%20%7C%20FastAPI%20%7C%20Streamlit-1F2937?style=flat-square" alt="PyTorch | ONNX | FastAPI | Streamlit" />
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#architecture-ablation--calibration">Benchmarks</a> ·
  <a href="#onnx-fp32-vs-int8-deployment">ONNX INT8</a> ·
  <a href="#grad-cam-error-analysis">Grad-CAM</a> ·
  <a href="#streamlit-app">Streamlit</a> ·
  <a href="#fastapi-service">API</a> ·
  <a href="#setup--usage">Setup</a> ·
  <a href="#project-layout">Layout</a>
</p>

> [!NOTE]
> PyTorch computer vision pipeline on Fashion-MNIST comparing a plain CNN baseline against a Squeeze-and-Excitation ResNet (`SE-ResNet`), paired with post-hoc Temperature Scaling calibration, Grad-CAM visual saliency overlays, Static QDQ INT8 ONNX Runtime quantization benchmarks, a FastAPI service, and a Streamlit image inspector.

## Overview

- **Architecture ablation:** [`models.py`](src/vision_gradcam/models.py) compares a 3-stage `BaselineCNN` (53K parameters) against a `CompactSEResNet` (399K parameters) with residual skip connections and Squeeze-and-Excitation channel attention blocks while preserving a `7×7` final conv map for spatial Grad-CAM localization.
- **Post-hoc temperature scaling:** [`calibration.py`](src/vision_gradcam/calibration.py) fits a single scalar temperature `T` on validation logits via bounded 1D NLL minimization (Guo et al., ICML 2017) to align confidence scores with empirical accuracy.
- **Grad-CAM saliency:** [`gradcam.py`](src/vision_gradcam/gradcam.py) registers PyTorch forward/backward hooks on the final residual stage to generate upsampled class-discriminative heatmaps and RGB overlays for both correct predictions and error analysis.
- **ONNX FP32 & Static QDQ INT8 deployment:** [`export_onnx.py`](src/vision_gradcam/export_onnx.py) exports the trained model to ONNX FP32, runs static QDQ INT8 quantization calibrated on validation images, checks logit parity and accuracy retention, and profiles single-image (`bs=1`) and batch (`bs=32`) CPU latency.

```mermaid
flowchart LR
    A["Fashion-MNIST Images"] --> B["Train / Val / Test Split"]
    B --> C["PyTorch Ablation (BaselineCNN vs SE-ResNet)"]
    C --> D["Temperature Scaling Calibration"]
    D --> E["Grad-CAM Saliency Hooks"]
    D --> F["ONNX FP32 + Static QDQ INT8"]
    F --> G["FastAPI /predict Service"]
    E --> H["Streamlit Inspector UI"]
```

## Architecture Ablation & Calibration

Trained on Fashion-MNIST (8 epochs, AdamW + CosineAnnealingLR, label smoothing = 0.05, affine + RandomErasing augmentation) and evaluated on the full 10,000-image official test set:

| Architecture | Parameters | Best Val Acc | Test Acc (10k) | Macro F1 | Learned Temp (T) | Uncal ECE | Cal ECE | Uncal NLL | Cal NLL | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`se_resnet`** | 399,058 | **90.05%** | **89.45%** | **0.8935** | 0.7938 | 0.0290 | **0.0144** | 0.3144 | **0.3007** | **0.1537** |
| `baseline_cnn` | 53,362 | 84.70% | 83.96% | 0.8360 | 0.7422 | 0.0571 | 0.0065 | 0.4646 | 0.4395 | 0.2251 |

Adding residual skip connections and SE channel attention lifts test accuracy by **+5.49 percentage points** over the plain CNN baseline. Because label smoothing slightly softens raw probabilities, temperature scaling learns `T = 0.7938`, cutting test ECE in half (`0.0290 -> 0.0144`) and lowering NLL (`0.3144 -> 0.3007`) without altering accuracy.

![Training Curves and Reliability Diagram](reports/figures/training_and_calibration.png)

![Test Confusion Matrix](reports/figures/confusion_matrix.png)

## ONNX FP32 vs INT8 Deployment

Benchmark of the champion `se_resnet` on CPU comparing PyTorch FP32, ONNX Runtime FP32, and Static QDQ INT8 quantization across a 2,000-image test slice:

| Runtime | File Size (KB) | Parity Acc (n=2k) | Max Logit Diff vs PyTorch | Batch=1 p50 (ms) | Batch=1 p95 (ms) | Batch=32 p50 (ms) | Batch=32 p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 | 1,592.4 | 90.70% | 0.000000 | 3.24 | 3.70 | 15.40 | 16.63 |
| ONNX Runtime FP32 | 1,575.5 | 90.70% | 0.000003 | 0.57 | 0.69 | **8.38** | **9.08** |
| **ONNX Runtime INT8** | **459.4** | **90.60%** | 0.5359 | **0.57** | 0.93 | 8.85 | 9.21 |

- **70.8% smaller footprint** (`1,575.5 KB -> 459.4 KB`) with Static QDQ INT8 quantization.
- **5.69× single-image CPU speedup** (`3.24 ms -> 0.57 ms`) and **1.74× batch speedup** over PyTorch eager execution.
- **-0.10% accuracy delta** (`90.70% -> 90.60%`) between FP32 and INT8, with exact (`3e-6`) logit parity on ONNX FP32.

![ONNX FP32 vs INT8 Deployment Benchmark](reports/figures/onnx_quantization_benchmark.png)

## Grad-CAM Error Analysis

Grad-CAM overlays highlight which garment regions drive predictions on both high-confidence successes and real test-set errors (for example, a cinched-waist coat confused with a dress, or a closed-toe sport sandal confused with a sneaker):

![Grad-CAM Saliency and Error Analysis Gallery](reports/figures/gradcam_gallery.png)

## Streamlit App

```bash
streamlit run app/streamlit_app.py
```

Four tabs cover live image classification with selectable PyTorch / ONNX FP32 / ONNX INT8 runtimes and Grad-CAM overlays, architecture ablation and calibration diagnostics, ONNX deployment charts, and the Grad-CAM error gallery.

![Streamlit Vision Grad-CAM Inspector](assets/streamlit_preview.png)

## FastAPI Service

```bash
vision-dl serve --port 8000
# OpenAPI docs at http://localhost:8000/docs
```

Endpoints:
- `GET /health`
- `GET /model-info`
- `POST /predict?runtime=onnx_fp32&include_gradcam=true&top_k=5`

Example image classification request:

```bash
curl -X POST "http://localhost:8000/predict?runtime=onnx_int8&include_gradcam=true" \
  -F "file=@assets/samples/sample_6747_t-shirt_top.png"
```

## Setup & Usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -e ".[dev]"
```

Train both architectures, calibrate temperature, export ONNX FP32/INT8, and regenerate all reports/figures:

```bash
vision-dl train --epochs 8 --batch-size 128 --max-train-samples 20000
```

Lint, tests, and Docker:

```bash
ruff check src tests app
pytest -v

docker build -t vision-gradcam-dl .
docker run -p 8000:8000 vision-gradcam-dl
```

## Project Layout

```text
vision-gradcam-dl/
├── .github/workflows/ci.yml
├── app/streamlit_app.py
├── assets/
│   ├── banner.png
│   ├── streamlit_preview.png
│   └── samples/
├── reports/
│   ├── evaluation_report.json
│   └── figures/
├── src/vision_gradcam/
│   ├── api.py
│   ├── calibration.py
│   ├── cli.py
│   ├── config.py
│   ├── data.py
│   ├── export_onnx.py
│   ├── gradcam.py
│   ├── models.py
│   ├── reporting.py
│   └── train.py
├── tests/
├── Dockerfile
├── Makefile
└── pyproject.toml
```

## License

MIT ([LICENSE](LICENSE))
