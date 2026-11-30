# facial-emotion-recognition-fer2013
# Facial Emotion Recognition (FER) on FER2013Plus

A deep learning computer vision benchmark comparing custom baseline networks against six Transfer Learning architectures for 8-class Facial Emotion Recognition on the **FER2013Plus** dataset, built with PyTorch and OpenCV.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset & Fair Evaluation Protocol](#dataset--fair-evaluation-protocol)
- [Preprocessing Pipeline](#preprocessing-pipeline)
- [Model Comparison Benchmark](#model-comparison-benchmark)
- [Baseline Analysis](#baseline-analysis)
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

To guarantee a strictly fair comparison across all 6 team members:
1. **Unified Stratified Split (`SEED = 42`):** 15% of the original training set is split into a stratified validation set and exported to `data/dataset_splits.csv`. Every model loads its splits exclusively from this CSV.
2. **Single-Pass Test Evaluation:** Hyperparameter tuning and model checkpointing rely solely on the validation set (`val`); the test set (`test`) is evaluated once at the end.

| Split | Images | Purpose |
| :--- | :---: | :--- |
| **Train** | 24,128 | Model training with data augmentation |
| **Validation** | 4,258 | Model selection, LR scheduling & checkpointing |
| **Test** | 7,099 | Final unbiased benchmark evaluation |
| **Total** | **35,485** | **8 Emotion Classes (Stratified)** |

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
All images pass through a unified OpenCV + PyTorch preprocessing pipeline:
1. **Local Contrast Enhancement (OpenCV CLAHE):** `clipLimit=2.0`, `tileGridSize=(4, 4)` to sharpen eye, eyebrow, and mouth contours without amplifying background noise.
2. **Resizing & Channel Conversion:** Bicubic upscaling (`INTER_CUBIC`) to `96x96` (baselines) / `224x224` (pretrained backbones) and conversion from grayscale to 3-channel RGB.
3. **Training Augmentations (Train split only):** Random horizontal flip (`p=0.5`), random affine transforms (rotation `±12°`, translation `8%`, scaling `0.9–1.1`), and random erasing (`p=0.2`).
4. **Imbalance Handling:** Smoothed inverse class weights (`raw_weights ** 0.2`) combined with `CrossEntropyLoss(label_smoothing=0.05)` and `AdamW` + `CosineAnnealingLR`.

<p align="center">
  <img src="docs/opencv_clahe_comparison.png" alt="OpenCV CLAHE Comparison" width="60%"/>
</p>

---

## Model Comparison Benchmark
All models are trained and benchmarked on the exact same `dataset_splits.csv` test set (`7,099` images) using an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM).

| Model | Type | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Parameters | Size (MB) | Train Time (s) | Inference (ms/img) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP Baseline** | Scratch | 54.40% | 0.2972 | 0.2742 | 0.2627 | 7,112,840 | 27.14 | 204.9 | 0.614 |
| **Custom CNN Baseline** | Scratch | **81.57%** | **0.7205** | **0.6067** | **0.6244** | 4,820,936 | 18.43 | 1170.6 | 0.758 |
| **MobileNetV2** | Transfer | *TBD* | *TBD* | *TBD* | *TBD* | ~2.23M | *TBD* | *TBD* | *TBD* |
| **EfficientNetB0** | Transfer | *TBD* | *TBD* | *TBD* | *TBD* | ~4.02M | *TBD* | *TBD* | *TBD* |
| **DenseNet121** | Transfer | *TBD* | *TBD* | *TBD* | *TBD* | ~6.96M | *TBD* | *TBD* | *TBD* |
| **ResNet50** | Transfer | *TBD* | *TBD* | *TBD* | *TBD* | ~23.52M | *TBD* | *TBD* | *TBD* |
| **ConvNeXt-Tiny** | Transfer | *TBD* | *TBD* | *TBD* | *TBD* | ~27.83M | *TBD* | *TBD* | *TBD* |
| **VGG16** | Transfer | *TBD* | *TBD* | *TBD* | *TBD* | ~134.29M | *TBD* | *TBD* | *TBD* |

---

## Baseline Analysis
- **Spatial Inductive Bias Matters:** The VGG-style `Custom CNN` outperformed the `MLP` by **+27.17% in Test Accuracy** (`81.57%` vs. `54.40%`) and **+0.3617 in Macro F1** (`0.6244` vs. `0.2627`), while using **32% fewer parameters** (`4.82M` vs. `7.11M`). Flattening facial images into 1D vectors destroys spatial relationships between eyes, brows, and mouth.
- **Error Patterns:** Confusion matrices show strong separation on dominant classes (`happiness`, `neutral`, `surprise`) while subtle/minority expressions (`contempt`, `disgust`, `fear`) remain the primary target for improvement via pretrained Transfer Learning backbones.

<p align="center">
  <img src="docs/mlp_baseline_confusion_matrix.png" alt="MLP Confusion Matrix" width="48%"/>
  <img src="docs/custom_cnn_baseline_confusion_matrix.png" alt="Custom CNN Confusion Matrix" width="48%"/>
</p>

---

## Repository Structure

```text
.
├── api/                                # Deployment API / real-time inference app (planned)
├── data/
│   ├── fer2013plus/                    # Local dataset directory (gitignored)
│   ├── dataset_splits.csv              # Unified stratified train/val/test splits (SEED=42)
│   └── ferplus_port.py                 # Dataset utility script
├── docs/
│   ├── baseline_results.csv            # Exported baseline benchmark metrics
│   ├── class_distribution.png          # Split-wise emotion distribution plot
│   ├── sample_images.png               # Sample 48x48 faces per class
│   ├── opencv_clahe_comparison.png     # Original vs. CLAHE visual comparison
│   ├── mlp_baseline_confusion_matrix.png
│   └── custom_cnn_baseline_confusion_matrix.png
├── models/                             # Saved PyTorch checkpoints (.pth, gitignored)
├── notebooks/
│   └── 01_eda_preprocessing_baselines.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Team & Architecture Assignments

| Member | Assigned Architecture | Notebook | Status |
| :--- | :--- | :--- | :---: |
| **Team (Shared)** | EDA, Preprocessing & Baselines (`MLP`, `Custom CNN`) | `01_eda_preprocessing_baselines.ipynb` | Done |
| **Member 1** | `MobileNetV2` | `02_model_mobilenetv2.ipynb` | In Progress |
| **Member 2** | `EfficientNetB0` | `03_model_efficientnetb0.ipynb` | Pending |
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
3. All training notebooks read the fixed splits directly from `data/dataset_splits.csv`.

### 4. Run Notebooks
Open `notebooks/01_eda_preprocessing_baselines.ipynb` in Jupyter / VS Code to reproduce the EDA, preprocessing, and baseline benchmarks, or run any individual model notebook.

---

## Roadmap
- [x] Unified dataset split (`dataset_splits.csv`) & EDA visualizations
- [x] OpenCV CLAHE preprocessing & RAM-cached PyTorch pipeline
- [x] `MLP` and `Custom CNN` baselines (`81.57%` test accuracy)
- [ ] Train & fine-tune all 6 Transfer Learning models with Grad-CAM explainability
- [ ] Aggregate final comparative analysis notebook & report
- [ ] Real-time webcam emotion inference / FastAPI deployment (`api/`)
