# Facial Emotion Recognition (FER) on FER2013Plus

> **Live Online Demo (24/7 In-Browser ONNX AI — All 8 Models + Live Webcam):** [Open Live App](https://yousef511-fer2013plus-emotion-recognition.static.hf.space/) | [Hugging Face Space](https://huggingface.co/spaces/Yousef511/fer2013plus-emotion-recognition)

A deep learning Computer Vision project (**DSC 311 — Basic of AI Programming Skills, Fall 2026**) comparing custom scratch baselines against pretrained Transfer Learning architectures for 8-class Facial Emotion Recognition on the **FER2013Plus** dataset, built with **PyTorch** and **OpenCV**.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset & Fair Evaluation Protocol](#dataset--fair-evaluation-protocol)
- [Preprocessing Pipeline](#preprocessing-pipeline)
- [Model Comparison Benchmark](#model-comparison-benchmark)
- [Key Findings & Error Analysis](#key-findings--error-analysis)
- [Explainability (Grad-CAM)](#explainability-grad-cam)
- [Bonus Features (Quantization, FastAPI, Frontend & Webcam)](#bonus-features-quantization-fastapi-frontend--webcam)
- [Repository Structure](#repository-structure)
- [Saved Models](#saved-models)
- [Team Roles & Architecture Assignments](#team-roles--architecture-assignments)
- [Setup & Usage](#setup--usage)
- [Roadmap & Bonus Features](#roadmap--bonus-features)

---

## Project Overview
Facial Emotion Recognition (FER) from low-resolution grayscale images (`48×48`) is challenging due to subtle expression cues, occlusions, and severe class imbalance. This project establishes a standardized, reproducible experimental pipeline (`SEED = 42`) to fairly compare:
- **2 Custom Baselines (trained from scratch):** Multi-Layer Perceptron (`MLP`) and a VGG-style `Custom CNN`.
- **6 Pretrained Transfer Learning Architectures (CV Architecture Pool):** `MobileNetV2`, `EfficientNetB0`, `DenseNet121`, `ResNet50`, `ConvNeXt-Tiny`, and `VGG16` trained with a unified two-stage strategy (**Stage 1: Feature Extraction** with a frozen backbone followed by **Stage 2: Full Fine-Tuning** with differential learning rates and cosine annealing), evaluated alongside **Grad-CAM** visual explanations.

---

## Dataset & Fair Evaluation Protocol

### Dataset Source
We use the **FER2013Plus (FER+)** dataset — a community-cleaned relabeling of the original **FER2013** dataset by Microsoft Research ([microsoft/FERPlus](https://github.com/microsoft/FERPlus) / Kaggle FER2013Plus) that significantly reduces label noise and expands the task to **8 emotion classes**: `anger`, `contempt`, `disgust`, `fear`, `happiness`, `neutral`, `sadness`, and `surprise` (`35,485` grayscale `48×48` facial images in total).

### Fair Comparison Rules
To guarantee a fair, leakage-free benchmark across every team member's model:
1. **Unified Stratified Split (`SEED = 42`):** 15% of the original training split is partitioned into a stratified validation set and exported to [`data/dataset_splits.csv`](data/dataset_splits.csv). Every model loads the exact same split.
2. **Single-Pass Test Evaluation:** Model selection, learning-rate scheduling, early stopping, and checkpointing rely strictly on the validation set (`val`); the `7,099`-image held-out test set (`test`) is evaluated once at the end.
3. **Comparable Training Budget & Seed:** All transfer learning models fix `SEED = 42`, use `batch_size = 64`, `AdamW` + `CosineAnnealingLR`, and follow the same two-stage budget (**Stage 1:** `5` epochs frozen backbone; **Stage 2:** up to `25` epochs full fine-tuning with early stopping `patience = 7`).

| Split | Image Count | Share | Purpose |
| :--- | :---: | :---: | :--- |
| **Train** | 24,128 | 68.0% | Model training with online data augmentation |
| **Validation** | 4,258 | 12.0% | Model selection, LR scheduling & best checkpointing |
| **Test** | 7,099 | 20.0% | Final unbiased benchmark evaluation |
| **Total** | **35,485** | **100%** | **8 Emotion Classes (Stratified)** |

### Exploratory Data Analysis (EDA)
The dataset exhibits substantial class imbalance (e.g., `12,905` `neutral` vs. `216` `contempt` images overall), making **Macro F1-Score** essential alongside **Test Accuracy**.

<p align="center">
  <img src="docs/class_distribution.png" alt="Class Distribution" width="85%"/>
</p>
<p align="center">
  <img src="docs/sample_images.png" alt="Sample Images" width="85%"/>
</p>

---

## Preprocessing Pipeline
All models share a standardized OpenCV + PyTorch preprocessing pipeline:
1. **Local Contrast Enhancement (OpenCV CLAHE):** Applied with `clipLimit=2.0` and `tileGridSize=(4, 4)` to sharpen subtle facial contours around the eyes, eyebrows, and mouth without amplifying background noise.
2. **Resizing & Normalization:** Bicubic upscaling (`INTER_CUBIC`) to `96×96` (baselines) and `224×224` (pretrained backbones), converted to 3-channel RGB and normalized (`mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]` for scratch baselines; ImageNet `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]` for pretrained models).
3. **Training Augmentations (Train split only):** Random horizontal flip (`p=0.5`, never vertical), random affine transformations (rotation `±12°–15°`, translation `8%`, scale `0.9–1.1`), brightness/contrast jitter (`0.25` for transfer models), and random erasing (`p=0.2–0.25`).
4. **Imbalance & Regularization:** Dampened inverse class weights (`raw_weights ** 0.2`), `CrossEntropyLoss` with `label_smoothing=0.05–0.08`, `AdamW` optimizer, and `CosineAnnealingLR`.

<p align="center">
  <img src="docs/opencv_clahe_comparison.png" alt="OpenCV CLAHE Comparison" width="60%"/>
</p>

---

## Model Comparison Benchmark
All models are evaluated on the exact same `7,099`-image FER2013Plus held-out test set (`SEED = 42`). Baselines, `MobileNetV2`, `EfficientNetB0`, `ResNet50`, `ConvNeXt-Tiny`, and `VGG16` were all trained/benchmarked on an **NVIDIA GeForce RTX 4060 Laptop GPU**, while `DenseNet121` was trained/benchmarked on an **NVIDIA GeForce RTX 2050** (`batch_size = 32`).

| Model | Type | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Parameters | Size (MB) | Train Time (s) | Inference (ms/img) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP Baseline** | Scratch | 54.40% | 0.2972 | 0.2742 | 0.2627 | 7,112,840 | 27.14 | 204.9 | 0.614 |
| **Custom CNN Baseline** | Scratch | 81.57% | 0.7205 | 0.6067 | 0.6244 | 4,820,936 | 18.43 | 1170.6 | 0.758 |
| **MobileNetV2** *(Standard)* | Transfer (2-Stage FT) | 83.86% | 0.7494 | 0.6689 | 0.7012 | **2,234,120** | **8.76** | 1466.8 | **0.608** |
| **MobileNetV2** *(+ TTA)* | Transfer (2-Stage FT) | 84.22% | 0.7527 | 0.6735 | 0.7058 | **2,234,120** | **8.76** | 1466.8 | 0.769 |
| **EfficientNetB0** | Transfer (2-Stage FT) | 84.38% | 0.7785 | 0.6764 | 0.7135 | 4,017,796 | 15.62 | 1446.3 | 1.038 |
| **DenseNet121** | Transfer (2-Stage FT) | 84.87% | 0.7660 | **0.6945** | 0.7225 | 6,962,056 | 27.14 | 6807.4 | 4.087 |
| **ResNet50** *(Standard)* | Transfer (2-Stage FT) | 83.91% | 0.7461 | 0.6674 | 0.6965 | 24,562,248 | 94.01 | 5484.3 | 7.400\* |
| **ResNet50** *(+ TTA)* | Transfer (2-Stage FT) | 84.53% | 0.7687 | 0.6731 | 0.7069 | 24,562,248 | 94.01 | 5484.3 | 14.801\* |
| **ConvNeXt-Tiny** *(Standard)* | Transfer (2-Stage FT) | 85.14% | 0.7822 | 0.6812 | 0.7182 | 27,826,280 | 106.21 | 1584.1 | 1.198 |
| **ConvNeXt-Tiny** *(+ TTA)* | Transfer (2-Stage FT) | **85.31%** | **0.7896** | 0.6891 | **0.7268** | 27,826,280 | 106.21 | 1584.1 | 2.247 |
| **VGG16** | Transfer (2-Stage FT) | 81.39% | 0.7072 | 0.6357 | 0.6536 | 134,293,320 | 512.29 | 3813.9 | 3.359 |

*\*Note: `ResNet50` batched latency includes on-the-fly disk I/O + OpenCV CLAHE (`5.447 ms/img` pure GPU single-image forward pass).*

<p align="center">
  <img src="docs/model_comparison.png" alt="Complete 8-Model Benchmark Comparison" width="100%"/>
</p>

*> **Chart Note:** Panel 3 reports a standardized pure-GPU forward-pass latency benchmark measured under identical conditions (`batch_size = 64`, AMP, CUDA synchronized) on the same **NVIDIA GeForce RTX 4060 Laptop GPU** across all 8 architectures (`MLP: 0.006`, `Custom CNN: 0.278`, `MobileNetV2: 0.321`, `EfficientNetB0: 0.423`, `ResNet50: 0.960`, `DenseNet121: 1.045`, `ConvNeXt-Tiny: 1.119`, `VGG16: 2.128 ms/img`), eliminating DataLoader/hardware variance.*

---

## Key Findings & Error Analysis
- **Spatial Inductive Bias Matters (Baselines):** The VGG-style `Custom CNN` outperformed the `MLP Baseline` by **+27.17% in Test Accuracy** (`81.57%` vs. `54.40%`) and **+0.3617 in Macro F1** (`0.6244` vs. `0.2627`), while using **32% fewer parameters** (`4.82M` vs. `7.11M`). Flattening facial images into 1D vectors destroys critical spatial relationships between eyes, eyebrows, and mouth corners.
- **Which Model Is Best & Why (Accuracy vs. Size vs. Speed Trade-Offs):**
  - **Best Overall Accuracy & TTA Champion (`ConvNeXt-Tiny`):** Achieved the highest overall **Test Accuracy (85.14% Standard / 85.31% + TTA)**, **Macro Precision (0.7822 / 0.7896 TTA)**, and **TTA Macro F1 (0.7268)**, while running at a fast **1.198 ms/img** (`1,584.1 s` total training on RTX 4060 with GPU-side batch resizing + AMP). Its trade-off is checkpoint size (**27.83M params, 106.21 MB**).
  - **Best Compact High-Accuracy Model (`DenseNet121`):** Achieved the highest single-pass **Macro Recall (0.6945)** and **single-pass Macro F1 (0.7225)** alongside **84.87% Test Accuracy** in a compact **6.96M-parameter (27.14 MB)** footprint (`4×` smaller than `ConvNeXt-Tiny`).
  - **Best Accuracy-to-Efficiency Balance (`EfficientNetB0`):** Delivers **84.38% Accuracy**, **0.7135 Macro F1**, and **0.7785 Macro Precision** in just **4.02M parameters (15.62 MB)** and **1.038 ms/img** inference—within `0.76%` of #1 at `1/7` the size of `ConvNeXt-Tiny`.
  - **Best Edge / Real-Time Efficiency (`MobileNetV2`):** Reaches **83.86% Accuracy** (**84.22%** TTA, `0.7058` F1)—virtually matching `ResNet50` (`83.91%`, `94.01 MB`)—in only **2.23M parameters (8.76 MB)** and **0.608 ms/img** (`0.321 ms/img` pure GPU forward pass), making it the fastest and smallest pretrained model for real-time webcam deployment.
  - **Diminishing Returns of Parameter Bloat (`ResNet50` & `VGG16`):** `ResNet50` (**24.56M, 94.01 MB**) reached `83.91%` (`84.53%` TTA) with sharper train–val overfitting (`98.48%` vs. `84.81%`), while `VGG16` (**134.29M, 512.29 MB** — `58×` larger than `MobileNetV2`) reached **81.39% Accuracy / 0.6536 Macro F1**, slightly trailing the `18.43 MB` scratch `Custom CNN` (`81.57%`) in accuracy while marginally improving Macro F1 (`+0.0292`). Heavy fully-connected heads add massive storage/compute cost without improving generalization on `48×48` grayscale faces.
- **Error Analysis & Minority-Class Bottleneck:** Across all evaluated models, confusion matrices show the sharpest performance drop on severely underrepresented classes (`contempt`: 51 test images, `disgust`: 57 test images, `fear`: 167 test images), where subtle facial cues frequently overlap with `anger`, `sadness`, and `neutral`.

### Confusion Matrices
<p align="center">
  <img src="docs/mlp_baseline_confusion_matrix.png" alt="MLP Baseline Confusion Matrix" width="48%"/>
  <img src="docs/custom_cnn_baseline_confusion_matrix.png" alt="Custom CNN Baseline Confusion Matrix" width="48%"/>
</p>
<p align="center">
  <img src="docs/mobilenetv2_confusion_matrix.png" alt="MobileNetV2 Confusion Matrix" width="48%"/>
  <img src="docs/efficientnetb0_confusion_matrix.png" alt="EfficientNetB0 Confusion Matrix" width="48%"/>
</p>
<p align="center">
  <img src="docs/densenet121_confusion_matrix.png" alt="DenseNet121 Confusion Matrix" width="48%"/>
  <img src="docs/resnet50_confusion_matrix.png" alt="ResNet50 Confusion Matrix" width="48%"/>
</p>
<p align="center">
  <img src="docs/convnext_tiny_confusion_matrix.png" alt="ConvNeXt-Tiny Confusion Matrix" width="48%"/>
  <img src="docs/vgg16_confusion_matrix.png" alt="VGG16 Confusion Matrix" width="48%"/>
</p>

### Training & Validation Curves
<p align="center">
  <img src="docs/mobilenetv2_training_curves.png" alt="MobileNetV2 Training Curves" width="48%"/>
  <img src="docs/efficientnetb0_training_curves.png" alt="EfficientNetB0 Training Curves" width="48%"/>
</p>
<p align="center">
  <img src="docs/resnet50_training_curves.png" alt="ResNet50 Training Curves" width="48%"/>
  <img src="docs/convnext_tiny_training_curves.png" alt="ConvNeXt-Tiny Training Curves" width="48%"/>
</p>
<p align="center">
  <img src="docs/vgg16_training_curves.png" alt="VGG16 Training Curves" width="80%"/>
</p>

---

## Explainability (Grad-CAM)
Gradient-weighted Class Activation Mapping (**Grad-CAM**) extracted from the final convolutional layers confirms that all 6 transfer learning models (`MobileNetV2`, `EfficientNetB0`, `DenseNet121`, `ResNet50`, `ConvNeXt-Tiny`, and `VGG16`) attend to expression-defining facial landmarks (eyes, eyebrows, nose bridge, and mouth corners) on correct predictions, while misclassifications primarily occur on ambiguous expressions, partial occlusions, or non-frontal poses.

<p align="center">
  <img src="docs/mobilenetv2_gradcam.png" alt="MobileNetV2 Grad-CAM" width="90%"/>
</p>
<p align="center">
  <img src="docs/efficientnetb0_gradcam.png" alt="EfficientNetB0 Grad-CAM" width="90%"/>
</p>
<p align="center">
  <img src="docs/densenet121_gradcam.png" alt="DenseNet121 Grad-CAM" width="90%"/>
</p>
<p align="center">
  <img src="docs/resnet50_gradcam.png" alt="ResNet50 Grad-CAM" width="90%"/>
</p>
<p align="center">
  <img src="docs/convnext_tiny_gradcam.png" alt="ConvNeXt-Tiny Grad-CAM" width="90%"/>
</p>
<p align="center">
  <img src="docs/vgg16_gradcam.png" alt="VGG16 Grad-CAM" width="90%"/>
</p>

---

## Bonus Features (Quantization, FastAPI, Frontend & Webcam)

All 4 optional project bonus tracks (**+5 pts max**) are implemented and verified under [`api/`](api/):

### 1. Model Quantization & ONNX Export (`ConvNeXt-Tiny`)
Using [`api/quantize_export.py`](api/quantize_export.py), we exported our best-performing model (`ConvNeXt-Tiny`, `106.21 MB` FP32) to **PyTorch Dynamic INT8**, **ONNX Runtime FP32**, and **ONNX Runtime Dynamic INT8** (`MatMul`/`Gemm` linear layers) and benchmarked size, latency, and accuracy on a fixed `1,000`-image stratified held-out test subset (`SEED = 42`, `batch_size = 32`, exported to [`docs/quantization_onnx_results.csv`](docs/quantization_onnx_results.csv)):

| Variant | Model Size (MB) | Size Reduction vs FP32 | Latency (ms/img) | Speedup vs CPU FP32 | Test Accuracy (1k Subset) | Macro F1 | Acc Change (pp) | FP32 Agreement |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32 (RTX 4060 AMP)** | 106.21 | 0.0% | **1.16** | **14.09×** | 83.10% | 0.6854 | 0.00 | 100.0% |
| **PyTorch FP32 (CPU)** | 106.21 | 0.0% | 16.33 | 1.00× | 83.10% | 0.6854 | 0.00 | 100.0% |
| **PyTorch Dynamic INT8 (CPU)** | **32.18** | **69.7%** | 17.72 | 0.92× | **83.10%** | 0.6851 | **0.00** | 99.3% |
| **ONNX Runtime FP32 (CPU)** | 106.23 | 0.0% | 27.96 | 0.58× | 83.10% | 0.6854 | 0.00 | **100.0%** |
| **ONNX Runtime INT8 (CPU)** | **32.26** | **69.6%** | 23.65 | 0.69× | 82.90% | 0.6834 | **-0.20** | 99.6% |

<p align="center">
  <img src="docs/quantization_onnx_comparison.png" alt="ConvNeXt-Tiny Quantization and ONNX Export Benchmark" width="100%"/>
</p>

- **Key Takeaways:** Dynamic INT8 quantization shrinks `ConvNeXt-Tiny` by **~70%** (`106.21 MB → 32.18–32.26 MB`) with virtually zero accuracy degradation (**0.00 pp** for PyTorch INT8, **-0.20 pp** for ONNX INT8, **99.3%–99.6%** prediction agreement). Targeting `MatMul`/`Gemm` ops in ONNX Runtime INT8 speeds up ONNX CPU inference by **15.4%** (`27.96 → 23.65 ms/img`), while ONNX FP32 achieves **100.0%** exact numerical parity with PyTorch for cross-platform deployment.

### 2. FastAPI Inference Backend (`api/app.py`)
A local **FastAPI + Uvicorn** service that loads all available checkpoints (`8/8` models) **once at startup** via FastAPI `lifespan` (never reloading per request) with strict input validation (`400` empty/corrupt image, `404` unknown model, `413` >10 MB payload, `415` non-image media type):

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /` | Serves the interactive HTML/JS Web Front End (`api/index.html`) |
| `GET /health` | Reports API status, active device (`cuda`/`cpu`), GPU name, and loaded model count |
| `GET /models` | Lists all loaded models with benchmark Test Accuracy, Macro F1, parameter count & size |
| `POST /predict` | Accepts an image file + `model_name` + optional `detect_face`, returns **Top-3 emotions**, confidence scores & `inference_ms` |
| `GET /docs` | Auto-generated interactive **Swagger UI** for live endpoint testing |

### 3. Interactive Web Front End (`api/index.html`)
Served directly by FastAPI at `http://127.0.0.1:8000/` with zero extra build steps:
- **Live Model Selector:** Switch between all 8 trained models (`ConvNeXt-Tiny`, `DenseNet121`, `EfficientNetB0`, `ResNet50`, `MobileNetV2`, `VGG16`, `Custom CNN`, `MLP`).
- **Dual Input:** Drag-and-drop/upload any facial photo **or** snap a live photo directly from your browser webcam.
- **Visual Output:** Displays the top predicted emotion, latency in ms, optional face-crop status, and animated **Top-3 confidence bars**, plus a direct link to Swagger UI (`/docs`).

### 4. Real-Time Webcam Emotion Recognition Client (`api/realtime_webcam.py`)
A live OpenCV webcam application with standardized CLAHE preprocessing, cross-version OpenCV face detection (Haar Cascade on OpenCV 4.x / YuNet on OpenCV 5.x), Top-3 confidence bar HUD, FPS counter, and **live hot-switching across all 6 transfer models** via keyboard keys **`[1]`–`[6]`** (`1: ConvNeXt-Tiny`, `2: DenseNet121`, `3: EfficientNetB0`, `4: ResNet50`, `5: MobileNetV2`, `6: VGG16`, `q`/`ESC`: quit). Supports both **Direct GPU/CPU mode** (lowest latency) and **FastAPI Client mode** (sends cropped faces to `/predict`).

---

## Repository Structure

```text
.
├── api/
│   ├── __init__.py
│   ├── assets/
│   │   └── face_detection_yunet_2023mar.onnx          # OpenCV YuNet face detector (OpenCV 4.x & 5.x)
│   ├── model_loader.py                                # Unified registry, CLAHE preprocessing, Top-3 inference & FaceDetector
│   ├── app.py                                         # FastAPI backend (startup loading, /health, /models, /predict, /docs)
│   ├── index.html                                     # Interactive web frontend served at GET /
│   ├── realtime_webcam.py                             # Real-time webcam client (Direct GPU/CPU + FastAPI mode, keys [1-6])
│   ├── run_demo.py                                    # One-command launcher (FastAPI + Web UI + Real-Time Webcam)
│   └── quantize_export.py                             # ConvNeXt-Tiny ONNX FP32/INT8 & PyTorch INT8 export + benchmark
├── data/
│   ├── fer2013plus/                                   # Local dataset directory (gitignored)
│   ├── dataset_splits.csv                             # Unified stratified train/val/test splits (SEED=42)
│   └── ferplus_port.py                                # Dataset utility script
├── docs/
│   ├── baseline_results.csv                           # Exported MLP & Custom CNN metrics
│   ├── mobilenetv2_results.csv                        # Exported MobileNetV2 metrics
│   ├── efficientnetb0_results.csv                     # Exported EfficientNetB0 metrics
│   ├── densenet121_results.csv                        # Exported DenseNet121 metrics
│   ├── resnet50_results.csv                           # Exported ResNet50 metrics
│   ├── convnext_tiny_results.csv                      # Exported ConvNeXt-Tiny metrics
│   ├── vgg16_results.csv                              # Exported VGG16 metrics
│   ├── quantization_onnx_results.csv                  # Exported ConvNeXt-Tiny quantization & ONNX benchmark
│   ├── model_comparison.png                           # Cross-model accuracy, size & speed benchmark chart
│   ├── quantization_onnx_comparison.png               # Size, CPU speed & accuracy comparison (FP32 vs INT8 vs ONNX)
│   ├── class_distribution.png                         # Split-wise emotion distribution plot
│   ├── sample_images.png                              # Sample 48x48 faces per class
│   ├── opencv_clahe_comparison.png                    # Original vs. CLAHE visual comparison
│   ├── mlp_baseline_confusion_matrix.png
│   ├── custom_cnn_baseline_confusion_matrix.png
│   ├── mobilenetv2_training_curves.png
│   ├── mobilenetv2_confusion_matrix.png
│   ├── mobilenetv2_gradcam.png
│   ├── efficientnetb0_training_curves.png
│   ├── efficientnetb0_confusion_matrix.png
│   ├── efficientnetb0_gradcam.png
│   ├── densenet121_confusion_matrix.png
│   ├── densenet121_gradcam.png
│   ├── resnet50_training_curves.png
│   ├── resnet50_confusion_matrix.png
│   ├── resnet50_gradcam.png
│   ├── convnext_tiny_training_curves.png
│   ├── convnext_tiny_confusion_matrix.png
│   ├── convnext_tiny_gradcam.png
│   ├── vgg16_training_curves.png
│   ├── vgg16_confusion_matrix.png
│   ├── vgg16_per_class_f1.png
│   └── vgg16_gradcam.png
├── models/
│   ├── README.md                                      # Model checkpoint table & GitHub Release download links
│   ├── download_models.py                             # Automated script to fetch .pth checkpoints
│   └── *.pth / *.7z                                   # Trained weights (gitignored; hosted on GitHub Releases)
├── notebooks/
│   ├── 00_eda_preprocessing_baselines.ipynb           # Shared EDA, CLAHE preprocessing & MLP/CNN baselines
│   ├── 01_model_mobilenetv2.ipynb                     # MobileNetV2 2-stage transfer learning + Grad-CAM
│   ├── 02_model_efficientnetb0.ipynb                  # EfficientNetB0 2-stage transfer learning + Grad-CAM
│   ├── 03_model_densenet121.ipynb                     # DenseNet121 2-stage transfer learning + Grad-CAM
│   ├── 04_model_resnet50.ipynb                        # ResNet50 2-stage transfer learning + TTA + Grad-CAM
│   ├── 05_model_convnext_tiny.ipynb                   # ConvNeXt-Tiny 2-stage transfer learning + TTA + Grad-CAM
│   └── 06_model_vgg16.ipynb                           # VGG16 2-stage transfer learning + Grad-CAM
├── deploy/
│   ├── deploy_hf_space.py                             # One-command deployer to FREE Hugging Face Static Space (ONNX)
│   ├── export_web_onnx.py                             # Exports all 8 browser-ready ONNX models (+ parity check)
│   ├── hf_space_README.md                             # Hugging Face Static Space metadata header
│   └── static_site/
│       └── index.html                                 # 100% Static In-Browser ONNX Web App (YuNet + CLAHE + Live Webcam)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Saved Models
Trained PyTorch checkpoints (`*.pth`) are excluded from Git tracking via `.gitignore` to keep the repository lightweight and avoid GitHub's 100 MB file limit. All checkpoints are hosted on **GitHub Releases** ([`v1.0-models`](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/tag/v1.0-models)) and documented in [`models/README.md`](models/README.md):

- **Download automatically into `models/`:**
  ```bash
  python models/download_models.py
  ```
- **Direct Download Links (`v1.0-models`):**
  - [`mlp_baseline_best.pth`](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/download/v1.0-models/mlp_baseline_best.pth) (`27.14 MB`)
  - [`custom_cnn_baseline_best.pth`](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/download/v1.0-models/custom_cnn_baseline_best.pth) (`18.43 MB`)
  - [`mobilenetv2_best.pth`](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/download/v1.0-models/mobilenetv2_best.pth) (`8.76 MB`)
  - [`efficientnetb0_best.pth`](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/download/v1.0-models/efficientnetb0_best.pth) (`15.62 MB`)
  - [`densenet121_best.7z`](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/download/v1.0-models/densenet121_best.7z) (`24.76 MB` archive / `27.14 MB` extracted)
  - [`resnet50_best.pth`](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/download/v1.0-models/resnet50_best.pth) (`94.01 MB`)
  - [`convnext_tiny_best.pth`](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/download/v1.0-models/convnext_tiny_best.pth) (`106.21 MB`)
  - [`vgg16_best.pth`](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/download/v1.0-models/vgg16_best.pth) (`512.30 MB`)

---

## Team Roles & Architecture Assignments

> Fill in each team member's name and university ID before final submission. Every team member contributes with their own commits on GitHub.

| # | Team Member (Name / ID) | Primary Role | Assigned Model | Status |
| :---: | :--- | :--- | :--- | :---: |
| 1 | *[Member 1 Name — ID]* | Data acquisition, EDA, preprocessing & baselines | `MobileNetV2` (+ Baselines) | Done |
| 2 | *[Member 2 Name — ID]* | Model building & training | `EfficientNetB0` | Done |
| 3 | *[Member 3 Name — ID]* | Model building & evaluation | `DenseNet121` | Done |
| 4 | *[Member 4 Name — ID]* | Evaluation, visualization & explainability | `ResNet50` | Done |
| 5 | *[Member 5 Name — ID]* | Documentation, report writing & GitHub management | `ConvNeXt-Tiny` | Done |
| 6 | *[Member 6 Name — ID]* | Bonus features (FastAPI, frontend, real-time, quantization) | `VGG16` | Done |

---

## Setup & Usage

### 1. Clone the Repository & Install Dependencies
```bash
git clone https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013.git
cd facial-emotion-recognition-fer2013

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```
*(For CUDA GPU acceleration, install the matching PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/).)*

### 2. Download All Trained Models (One Command)
Fetch all 8 trained checkpoints from GitHub Release [`v1.0-models`](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/tag/v1.0-models) into `models/` (automatically extracts `densenet121_best.7z` too):
```bash
python models/download_models.py
```
*(To run the Live Demo / FastAPI / Webcam immediately, you can skip Step 3 and jump straight to **Step 5: Run the Full Bonus Demo**!)*

### 3. Prepare the Dataset *(Only needed to re-run training notebooks)*
1. Download the **FER2013Plus** dataset (`train/` and `test/` class folders for the 8 emotion classes) and place it at:
   ```text
   data/fer2013plus/fer2013/
   ├── train/{anger,contempt,disgust,fear,happiness,neutral,sadness,surprise}/
   └── test/{anger,contempt,disgust,fear,happiness,neutral,sadness,surprise}/
   ```
2. Use the provided [`data/dataset_splits.csv`](data/dataset_splits.csv) so all experiments share the exact same `train / val / test` split (`SEED = 42`).

### 4. Run the Notebooks
Launch Jupyter and execute the notebooks in order:
```bash
jupyter notebook
```
1. `notebooks/00_eda_preprocessing_baselines.ipynb` — Dataset inspection, EDA plots, OpenCV CLAHE demo, `MLP` and `Custom CNN` baselines.
2. `notebooks/01_model_mobilenetv2.ipynb` — `MobileNetV2` Stage 1 + Stage 2 training, test evaluation (+ TTA), confusion matrix, and Grad-CAM.
3. `notebooks/02_model_efficientnetb0.ipynb` — `EfficientNetB0` Stage 1 + Stage 2 training, test evaluation, confusion matrix, and Grad-CAM.
4. `notebooks/03_model_densenet121.ipynb` — `DenseNet121` Stage 1 + Stage 2 training, test evaluation, confusion matrix, and Grad-CAM.
5. `notebooks/04_model_resnet50.ipynb` — `ResNet50` Stage 1 + Stage 2 training, test evaluation (+ TTA), confusion matrix, and Grad-CAM.
6. `notebooks/05_model_convnext_tiny.ipynb` — `ConvNeXt-Tiny` Stage 1 + Stage 2 training, test evaluation (+ TTA), confusion matrix, and Grad-CAM.
7. `notebooks/06_model_vgg16.ipynb` — `VGG16` Stage 1 + Stage 2 training, test evaluation, confusion matrix, and Grad-CAM.

### 5. Run the Full Bonus Demo (One Command)

Launch **everything at once** — FastAPI server (all 8 models loaded on GPU/CPU), Web Front End (`http://127.0.0.1:8000/`), Swagger UI (`http://127.0.0.1:8000/docs`), and the Real-Time Webcam client — with **one command**:

```bash
python api/run_demo.py
```
- Press keys **`[1]`–`[6]`** inside the webcam window to switch models live, and **`[q]`** to close the webcam window (the Web Front End & Swagger UI stay running until you press `Ctrl+C`).
- Want only the FastAPI + Web Front End without opening the OpenCV webcam window? Run `python api/run_demo.py --no-webcam`.

#### Optional: Run Individual Components
- **FastAPI + Web Front End only:**
  ```bash
  python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
  ```
- **Real-Time Webcam only (standalone direct GPU/CPU mode, no server needed):**
  ```bash
  python api/realtime_webcam.py --model convnext_tiny
  ```
- **Reproduce Quantization & ONNX Benchmark (`docs/quantization_onnx_comparison.png`):**
  ```bash
  python api/quantize_export.py
  ```
- **Optional Free 24/7 Cloud Deployment (Hugging Face Static Space — In-Browser ONNX, All 8 Models + Live Webcam):**
  ```bash
  python deploy/deploy_hf_space.py --repo-id YOUR_HF_USERNAME/YOUR_SPACE_NAME
  ```

---

## Roadmap & Bonus Features
- [x] Unified stratified split (`dataset_splits.csv`, `SEED = 42`) & EDA
- [x] OpenCV CLAHE preprocessing & augmentation pipeline
- [x] Scratch baselines (`MLP` & `Custom CNN`)
- [x] All 6 pretrained models (`MobileNetV2`, `EfficientNetB0`, `DenseNet121`, `ResNet50`, `ConvNeXt-Tiny`, & `VGG16`) trained + Grad-CAM
- [x] Cross-model comparison chart (`docs/model_comparison.png`), full benchmark table & trade-off analysis
- [x] **Bonus (+1 pt):** Model Quantization & ONNX export (`api/quantize_export.py`, `docs/quantization_onnx_comparison.png`)
- [x] **Bonus (+1 pt):** FastAPI backend (`api/app.py` — startup loading of all 8 models, model selector, Top-3 predictions, Swagger UI)
- [x] **Bonus (+1 pt):** Interactive HTML/JS web frontend (`api/index.html`, served at `GET /`)
- [x] **Bonus (+2 pts):** Real-time webcam emotion recognition client (`api/realtime_webcam.py` — direct GPU & FastAPI modes, keys `[1-6]`)
