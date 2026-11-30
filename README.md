# Facial Emotion Recognition (FER) on FER2013Plus

A deep learning computer vision benchmark comparing custom baseline networks against six Transfer Learning architectures for 8-class Facial Emotion Recognition on the **FER2013Plus** dataset, built with PyTorch and OpenCV.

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
Facial Emotion Recognition (FER) from low-resolution grayscale images is challenging due to subtle expression cues and severe class imbalance. This project establishes a standardized, reproducible experimental pipeline to fairly compare:
- **2 Custom Baselines (trained from scratch):** Multi-Layer Perceptron (`MLP`) and a VGG-style `Custom CNN`.
- **6 Pretrained Transfer Learning Architectures:** `MobileNetV2`, `EfficientNetB0`, `DenseNet121`, `ResNet50`, `ConvNeXt-Tiny`, and `VGG16` using a two-stage training strategy (**Feature Extraction** followed by **Fine-Tuning**), evaluated alongside **Grad-CAM** visual explanations.

---

## Dataset & Fair Evaluation Protocol
We use the **FER2013Plus** dataset (`35,485` grayscale `48x48` facial images across **8 emotion classes**: `anger`, `contempt`, `disgust`, `fear`, `happiness`, `neutral`, `sadness`, and `surprise`).

To guarantee a fair, reproducible evaluation across all 6 team members:
1. **Unified Stratified Split (`SEED = 42`):** 15% of the original training set is split into a stratified validation set and exported to `data/dataset_splits.csv` (Train: `24,128` | Val: `4,258` | Test: `7,099`). Local models load their splits exclusively from this CSV.
2. **MD5 Duplicate & Leakage Audit (Colab Variant):** In the `EfficientNetB0` Colab notebook, an MD5 hash audit removed `1,056` internal duplicates and `688` exact train-to-test leakage images from `train`, producing a leakage-free split (Train: `22,645` | Val: `3,997` | Test: `7,099` untouched).
3. **Single-Pass Test Evaluation:** Hyperparameter tuning and model checkpointing rely solely on the validation set (`val`); the `7,099`-image test set (`test`) is evaluated once at the end.

| Split | Standard Split (`dataset_splits.csv`) | Cleaned Split (No MD5 Leakage) | Purpose |
| :--- | :---: | :---: | :--- |
| **Train** | 24,128 | 22,645 | Model training with data augmentation |
| **Validation** | 4,258 | 3,997 | Model selection, LR scheduling & checkpointing |
| **Test** | 7,099 | 7,099 | Final unbiased benchmark evaluation |
| **Total** | **35,485** | **33,741** | **8 Emotion Classes (Stratified)** |

### Exploratory Data Analysis (EDA)
The dataset exhibits heavy class imbalance (e.g., `8,762` `neutral` vs. `140` `contempt` images in `train`), making **Macro F1-Score** essential alongside **Accuracy**.

<p align="center">
  <img src="docs/class_distribution.png" alt="Class Distribution" width="85%"/>
</p>
<p align="center">
  <img src="docs/sample_images.png" alt="Sample Images" width="85%"/>
</p>

---

## Preprocessing Pipeline
All images pass through an OpenCV + PyTorch preprocessing pipeline:
1. **Local Contrast Enhancement (OpenCV CLAHE):** `clipLimit=2.0`, `tileGridSize=(4, 4)` (or `(8, 8)` in Colab) to sharpen eye, eyebrow, and mouth contours without amplifying background noise.
2. **Resizing & Channel Conversion:** Bicubic upscaling (`INTER_CUBIC`) to `96x96` (baselines) / `224x224` (pretrained backbones) and conversion from grayscale to 3-channel RGB (with ImageNet normalization for pretrained models).
3. **Training Augmentations (Train split only):** Random horizontal flip (`p=0.5`, never vertical), random affine/rotation transforms (`±10°–12°`, translation `8%`, scaling `0.9–1.1`), brightness/contrast jitter, and random erasing (`p=0.2`).
4. **Imbalance Handling:** Dampened inverse class weights (`raw_weights ** 0.2–0.25`, or `sqrt` weighting in `EfficientNetB0`) combined with `CrossEntropyLoss(label_smoothing=0.05)` and `AdamW` + `CosineAnnealingLR`.

<p align="center">
  <img src="docs/opencv_clahe_comparison.png" alt="OpenCV CLAHE Comparison" width="60%"/>
</p>

---

## Model Comparison Benchmark
All models are evaluated on the `7,099`-image FER2013Plus held-out test set (`SEED = 42`).

| Model | Type | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Parameters | Size (MB) | Train Time (s) | Inference (ms/img) | Hardware |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **MLP Baseline** | Scratch | 54.40% | 0.2972 | 0.2742 | 0.2627 | 7,112,840 | 27.14 | 204.9 | 0.614 | RTX 4060 Laptop |
| **Custom CNN Baseline** | Scratch | 81.57% | 0.7205 | 0.6067 | 0.6244 | 4,820,936 | 18.43 | 1170.6 | 0.758 | RTX 4060 Laptop |
| **MobileNetV2** | Transfer (Full FT) | **83.46%** | **0.7529** | **0.6885** | **0.7141** | **2,234,120** | **8.76** | 3056.4 | 2.868 | RTX 4060 Laptop |
| **EfficientNetB0**\* | Transfer (Partial FT) | 79.59% | 0.6510 | 0.6411 | 0.6446 | 4,017,796 | 15.62 | 2216.4 | 8.820† | Colab Tesla T4 |
| **DenseNet121** | Transfer | *TBD* | *TBD* | *TBD* | *TBD* | ~6.96M | *TBD* | *TBD* | *TBD* | *TBD* |
| **ResNet50** | Transfer | *TBD* | *TBD* | *TBD* | *TBD* | ~23.52M | *TBD* | *TBD* | *TBD* | *TBD* |
| **ConvNeXt-Tiny** | Transfer | *TBD* | *TBD* | *TBD* | *TBD* | ~27.83M | *TBD* | *TBD* | *TBD* | *TBD* |
| **VGG16** | Transfer | *TBD* | *TBD* | *TBD* | *TBD* | ~134.29M | *TBD* | *TBD* | *TBD* | *TBD* |

> \* `EfficientNetB0` was trained on the MD5-deduplicated/leakage-free training split (`22,645` train images) with partial fine-tuning (`features[5:]`) and `sqrt` class weighting (Weighted F1: `0.7976`).  
> † `EfficientNetB0` inference time reflects single-image latency (`batch_size=1`) on a Colab Tesla T4 GPU; RTX 4060 figures reflect batched test-loader throughput.

---

## Key Findings & Analysis
- **Spatial Inductive Bias Matters (Baselines):** The VGG-style `Custom CNN` outperformed the `MLP` by **+27.17% in Test Accuracy** (`81.57%` vs. `54.40%`) and **+0.3617 in Macro F1** (`0.6244` vs. `0.2627`), while using **32% fewer parameters** (`4.82M` vs. `7.11M`). Flattening facial images into 1D vectors destroys spatial relationships between eyes, brows, and mouth.
- **Transfer Learning & Minority-Class Gains (`MobileNetV2`):** Full fine-tuning of `MobileNetV2` delivered the strongest benchmark so far (**83.46% Accuracy**, **0.7141 Macro F1** — a **+0.0897** Macro F1 jump over the Custom CNN baseline), using less than half the parameters (**2.23M**, **8.76 MB**). This makes it the leading candidate for real-time webcam inference and model quantization.
- **Leakage-Free Generalization (`EfficientNetB0`):** Even after removing `688` train-to-test duplicate images and freezing early blocks (`features[:5]`), `EfficientNetB0` outperformed the Custom CNN baseline in **Macro F1** (`0.6446` vs. `0.6244`) and **Macro Recall** (`0.6411` vs. `0.6067`). Strongest per-class F1 scores were achieved on `happiness` (`0.9088`), `surprise` (`0.8278`), and `neutral` (`0.8171`), while minority classes (`contempt`, `disgust`, `fear`) remain the most challenging across all architectures.

### Confusion Matrices
<p align="center">
  <img src="docs/mlp_baseline_confusion_matrix.png" alt="MLP Confusion Matrix" width="48%"/>
  <img src="docs/custom_cnn_baseline_confusion_matrix.png" alt="Custom CNN Confusion Matrix" width="48%"/>
</p>
<p align="center">
  <img src="docs/mobilenetv2_confusion_matrix.png" alt="MobileNetV2 Confusion Matrix" width="48%"/>
  <img src="docs/efficientnetb0_ferplus_confusion_matrix.png" alt="EfficientNetB0 Confusion Matrix" width="48%"/>
</p>

### Training Curves
<p align="center">
  <img src="docs/mobilenetv2_training_curves.png" alt="MobileNetV2 Training Curves" width="48%"/>
  <img src="docs/efficientnetb0_ferplus_learning_curves.png" alt="EfficientNetB0 Learning Curves" width="48%"/>
</p>

---

## Explainability (Grad-CAM)
Grad-CAM heatmaps extracted from the final convolutional layer (`model.features[-1]`) confirm that correct predictions focus on expression-defining facial regions (mouth corners, eyes, and eyebrows), while misclassifications typically stem from subtle/ambiguous expressions, occlusions, or extreme head poses.

<p align="center">
  <img src="docs/mobilenetv2_gradcam.png" alt="MobileNetV2 Grad-CAM" width="90%"/>
</p>

---

## Repository Structure

```text
.
├── api/                                           # Deployment API / real-time inference app (planned)
├── data/
│   ├── fer2013plus/                               # Local dataset directory (gitignored)
│   ├── dataset_splits.csv                         # Unified stratified train/val/test splits (SEED=42)
│   └── ferplus_port.py                            # Dataset utility script
├── docs/
│   ├── baseline_results.csv                       # Exported baseline benchmark metrics
│   ├── mobilenetv2_results.csv                    # Exported MobileNetV2 benchmark metrics
│   ├── efficientnetb0_ferplus_metrics.json        # Exported EfficientNetB0 benchmark metrics
│   ├── class_distribution.png                     # Split-wise emotion distribution plot
│   ├── sample_images.png                          # Sample 48x48 faces per class
│   ├── opencv_clahe_comparison.png                # Original vs. CLAHE visual comparison
│   ├── mlp_baseline_confusion_matrix.png
│   ├── custom_cnn_baseline_confusion_matrix.png
│   ├── mobilenetv2_training_curves.png
│   ├── mobilenetv2_confusion_matrix.png
│   ├── mobilenetv2_gradcam.png
│   ├── efficientnetb0_ferplus_learning_curves.png
│   └── efficientnetb0_ferplus_confusion_matrix.png
├── models/                                        # Saved PyTorch checkpoints (.pth, gitignored)
├── notebooks/
│   ├── 01_eda_preprocessing_baselines.ipynb
│   ├── 02_model_mobilenetv2.ipynb
│   └── 03_model_efficientnetb0.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Team & Architecture Assignments

| Member | Assigned Architecture | Notebook | Status |
| :--- | :--- | :--- | :---: |
| **Team (Shared)** | EDA, Preprocessing & Baselines (`MLP`, `Custom CNN`) | `01_eda_preprocessing_baselines.ipynb` | Done |
| **Member 1** | `MobileNetV2` | `02_model_mobilenetv2.ipynb` | Done |
| **Member 2** | `EfficientNetB0` | `03_model_efficientnetb0.ipynb` | Done |
| **Member 3** | `DenseNet121` | `04_model_densenet121.ipynb` | Pending |
| **Member 4** | `ResNet50` | `05_model_resnet50.ipynb` | Pending |
| **Member 5** | `ConvNeXt-Tiny` | `06_model_convnext_tiny.ipynb` | Pending |
| **Member 6** | `VGG16` | `07_model_vgg16.ipynb` | Pending |

---

## Setup & Usage

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```
*(For NVIDIA GPU acceleration, install the CUDA-enabled PyTorch build matching your driver from [pytorch.org](https://pytorch.org/get-started/locally/).)*

### 3. Prepare the Dataset
1. Download the **FER2013Plus** dataset (`subhaditya/fer2013plus` on Kaggle).
2. Extract it into `data/fer2013plus/fer2013/` so that `train/` and `test/` folders sit inside it.
3. Local training notebooks read the fixed splits directly from `data/dataset_splits.csv` (Colab notebooks download the dataset automatically via `kagglehub`).

### 4. Run Notebooks
Open `notebooks/01_eda_preprocessing_baselines.ipynb` in Jupyter / VS Code to reproduce the EDA, preprocessing, and baseline benchmarks, then run any individual transfer-learning model notebook.

---

## Roadmap
- [x] Unified dataset split (`dataset_splits.csv`) & EDA visualizations
- [x] OpenCV CLAHE preprocessing & RAM-cached PyTorch pipeline
- [x] `MLP` (`54.40%`) and `Custom CNN` (`81.57%`) baselines
- [x] `MobileNetV2` fine-tuning (`83.46%` acc, `0.7141` Macro F1) & Grad-CAM explainability
- [x] `EfficientNetB0` fine-tuning (`79.59%` acc, `0.6446` Macro F1, leakage-free split) & Grad-CAM explainability
- [ ] Train & fine-tune remaining 4 Transfer Learning models (`DenseNet121`, `ResNet50`, `ConvNeXt-Tiny`, `VGG16`)
- [ ] Aggregate final comparative analysis notebook & report
- [ ] Model Quantization (`FP32` → `INT8`/`FP16`) benchmark (Bonus)
- [ ] Real-time webcam emotion inference / FastAPI backend & frontend deployment (`api/`) (Bonus)
