# Facial Emotion Recognition (FER) on FER2013Plus

A deep learning computer vision benchmark comparing custom baseline networks against Transfer Learning architectures for 8-class Facial Emotion Recognition on the **FER2013Plus** dataset, built with **PyTorch** and **OpenCV**.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset & Fair Evaluation Protocol](#dataset--fair-evaluation-protocol)
- [Preprocessing Pipeline](#preprocessing-pipeline)
- [Model Comparison Benchmark](#model-comparison-benchmark)
- [Key Findings & Analysis](#key-findings--analysis)
- [Explainability (Grad-CAM)](#explainability-grad-cam)
- [Repository Structure](#repository-structure)
- [Team & Architecture Assignments](#team--architecture-assignments)
- [Setup & Usage](#setup--usage)
- [Roadmap](#roadmap)

---

## Project Overview
Facial Emotion Recognition (FER) from low-resolution grayscale images (`48×48`) is challenging due to subtle expression cues and severe class imbalance. This project establishes a standardized, reproducible experimental pipeline (`SEED = 42`) to fairly compare:
- **2 Custom Baselines (trained from scratch):** Multi-Layer Perceptron (`MLP`) and a VGG-style `Custom CNN`.
- **Pretrained Transfer Learning Architectures:** `MobileNetV2`, `EfficientNetB0`, `DenseNet121`, `ResNet50`, `ConvNeXt-Tiny`, and `VGG16` trained with a unified two-stage strategy (**Stage 1: Feature Extraction** with a frozen backbone followed by **Stage 2: Full Fine-Tuning** with cosine annealing), evaluated alongside **Grad-CAM** visual explanations.

---

## Dataset & Fair Evaluation Protocol
We use the **FER2013Plus** dataset (`35,485` grayscale `48×48` facial images across **8 emotion classes**: `anger`, `contempt`, `disgust`, `fear`, `happiness`, `neutral`, `sadness`, and `surprise`).

To guarantee a fair, leakage-free comparison across all models:
1. **Unified Stratified Split (`SEED = 42`):** 15% of the original training split is partitioned into a stratified validation set and saved to [`data/dataset_splits.csv`](data/dataset_splits.csv). Every model loads the exact same split.
2. **Single-Pass Test Evaluation:** Model selection, learning-rate scheduling, and checkpointing rely strictly on the validation set (`val`); the `7,099`-image held-out test set (`test`) is evaluated once at the end.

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
2. **Resizing & Normalization:** Bicubic upscaling (`INTER_CUBIC`) to `96×96` (baselines) and `224×224` (pretrained backbones), converted to 3-channel RGB and normalized with ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
3. **Training Augmentations (Train split only):** Random horizontal flip (`p=0.5`, never vertical), random affine transformations (rotation `±10°–12°`, translation `8%`, scale `0.9–1.1`), brightness/contrast jitter, and random erasing (`p=0.2`).
4. **Imbalance & Regularization:** Dampened inverse class weights (`raw_weights ** 0.2`), `CrossEntropyLoss` with `label_smoothing=0.05–0.08`, `AdamW` optimizer, and `CosineAnnealingLR`.

<p align="center">
  <img src="docs/opencv_clahe_comparison.png" alt="OpenCV CLAHE Comparison" width="60%"/>
</p>

---

## Model Comparison Benchmark
All models are evaluated on the exact same `7,099`-image FER2013Plus held-out test set (`SEED = 42`, NVIDIA GeForce RTX 4060 Laptop GPU).

| Model | Type | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Parameters | Size (MB) | Train Time (s) | Inference (ms/img) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP Baseline** | Scratch | 54.40% | 0.2972 | 0.2742 | 0.2627 | 7,112,840 | 27.14 | 204.9 | 0.614 |
| **Custom CNN Baseline** | Scratch | 81.57% | 0.7205 | 0.6067 | 0.6244 | 4,820,936 | 18.43 | 1170.6 | 0.758 |
| **MobileNetV2** *(Standard)* | Transfer (2-Stage FT) | 83.34% | 0.7621 | 0.6757 | 0.7077 | **2,234,120** | **8.76** | 1222.3 | **0.493** |
| **MobileNetV2** *(+ TTA)* | Transfer (2-Stage FT) | 83.62% | — | — | 0.7115 | **2,234,120** | **8.76** | — | — |
| **EfficientNetB0** | Transfer (2-Stage FT) | **84.38%** | **0.7785** | **0.6764** | **0.7135** | 4,017,796 | 15.62 | 1446.3 | 1.038 |
| **DenseNet121** | Transfer (2-Stage FT) | *TBD* | *TBD* | *TBD* | *TBD* | ~6.96M | *TBD* | *TBD* | *TBD* |
| **ResNet50** | Transfer (2-Stage FT) | *TBD* | *TBD* | *TBD* | *TBD* | ~23.52M | *TBD* | *TBD* | *TBD* |
| **ConvNeXt-Tiny** | Transfer (2-Stage FT) | *TBD* | *TBD* | *TBD* | *TBD* | ~27.83M | *TBD* | *TBD* | *TBD* |
| **VGG16** | Transfer (2-Stage FT) | *TBD* | *TBD* | *TBD* | *TBD* | ~134.29M | *TBD* | *TBD* | *TBD* |

---

## Key Findings & Analysis
- **Spatial Inductive Bias Matters (Baselines):** The VGG-style `Custom CNN` outperformed the `MLP Baseline` by **+27.17% in Test Accuracy** (`81.57%` vs. `54.40%`) and **+0.3617 in Macro F1** (`0.6244` vs. `0.2627`), while using **32% fewer parameters** (`4.82M` vs. `7.11M`). Flattening facial images into 1D vectors destroys critical spatial relationships between eyes, eyebrows, and mouth corners.
- **Accuracy vs. Efficiency Trade-Off (`EfficientNetB0` vs. `MobileNetV2`):**
  - **Best Overall Accuracy:** `EfficientNetB0` achieved the highest performance across all metrics (**84.38% Accuracy**, **0.7135 Macro F1**), excelling on `happiness` (`F1 = 0.9275`), `neutral` (`0.8624`), and `surprise` (`0.8617`).
  - **Best Edge / Real-Time Efficiency:** `MobileNetV2` reached **83.34% Accuracy** (`83.62%` with Test-Time Augmentation) with nearly half the parameters (**2.23M**, **8.76 MB**) and **2.1× faster inference** (**0.493 ms/img**), making it ideal for real-time webcam deployment.
- **Minority-Class Bottleneck:** Across all models, performance drops on severely underrepresented classes (`contempt`: 51 test images, `disgust`: 57 test images, `fear`: 167 test images), where subtle facial cues overlap with `anger` and `sadness`.

### Confusion Matrices
<p align="center">
  <img src="docs/mlp_baseline_confusion_matrix.png" alt="MLP Baseline Confusion Matrix" width="48%"/>
  <img src="docs/custom_cnn_baseline_confusion_matrix.png" alt="Custom CNN Baseline Confusion Matrix" width="48%"/>
</p>
<p align="center">
  <img src="docs/mobilenetv2_confusion_matrix.png" alt="MobileNetV2 Confusion Matrix" width="48%"/>
  <img src="docs/efficientnetb0_confusion_matrix.png" alt="EfficientNetB0 Confusion Matrix" width="48%"/>
</p>

### Training & Validation Curves
<p align="center">
  <img src="docs/mobilenetv2_training_curves.png" alt="MobileNetV2 Training Curves" width="48%"/>
  <img src="docs/efficientnetb0_training_curves.png" alt="EfficientNetB0 Training Curves" width="48%"/>
</p>

---

## Explainability (Grad-CAM)
Gradient-weighted Class Activation Mapping (**Grad-CAM**) extracted from the final convolutional layers confirms that both `MobileNetV2` and `EfficientNetB0` attend to expression-defining facial landmarks (eyes, eyebrows, nose bridge, and mouth corners) on correct predictions, while errors primarily occur on ambiguous expressions, occlusions, or non-frontal poses.

<p align="center">
  <img src="docs/mobilenetv2_gradcam.png" alt="MobileNetV2 Grad-CAM" width="90%"/>
</p>
<p align="center">
  <img src="docs/efficientnetb0_gradcam.png" alt="EfficientNetB0 Grad-CAM" width="90%"/>
</p>

---

## Repository Structure

```text
.
├── api/                                               # FastAPI backend, frontend & real-time webcam client
├── data/
│   ├── fer2013plus/                                   # Local dataset directory (gitignored)
│   ├── dataset_splits.csv                             # Unified stratified train/val/test splits (SEED=42)
│   └── ferplus_port.py                                # Dataset utility script
├── docs/
│   ├── baseline_results.csv                           # Exported MLP & Custom CNN metrics
│   ├── mobilenetv2_results.csv                        # Exported MobileNetV2 metrics
│   ├── efficientnetb0_results.csv                     # Exported EfficientNetB0 metrics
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
│   └── efficientnetb0_gradcam.png
├── models/                                            # Saved PyTorch checkpoints (.pth, gitignored)
├── notebooks/
│   ├── 00_eda_preprocessing_baselines.ipynb
│   ├── 01_model_mobilenetv2.ipynb
│   └── 02_efficientnetb0_fer2013plus_colab.ipynb
├── .gitignore
├── requirements.txt
└── README.md
