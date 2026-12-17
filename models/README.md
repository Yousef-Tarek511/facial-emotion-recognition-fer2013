# Saved Model Checkpoints

Trained PyTorch checkpoint files (`*.pth`) are excluded from Git tracking via `.gitignore` to keep the repository lightweight and avoid GitHub's 100 MB file size limit (especially for larger architectures such as `ResNet50`, `ConvNeXt-Tiny`, and `VGG16`).

All checkpoints are hosted on **GitHub Releases**:
- **Release Page:** [v1.0-models](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/tag/v1.0-models)

## Available Checkpoints

| Model | File | Size | Test Accuracy | Macro F1 | Direct Download |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **MLP Baseline** | `mlp_baseline_best.pth` | 27.14 MB | 54.40% | 0.2627 | [Download](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/download/v1.0-models/mlp_baseline_best.pth) |
| **Custom CNN Baseline** | `custom_cnn_baseline_best.pth` | 18.43 MB | 81.57% | 0.6244 | [Download](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/download/v1.0-models/custom_cnn_baseline_best.pth) |
| **MobileNetV2** | `mobilenetv2_best.pth` | 8.76 MB | 83.86% *(84.22% TTA)* | 0.7012 *(0.7058 TTA)* | [Download](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/download/v1.0-models/mobilenetv2_best.pth) |
| **EfficientNetB0** | `efficientnetb0_best.pth` | 15.62 MB | 84.38% | 0.7135 | [Download](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/download/v1.0-models/efficientnetb0_best.pth) |
| **DenseNet121** | `densenet121_best.7z` | 24.76 MB *(27.14 MB extracted)* | 84.87% | 0.7225 | [Download](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/download/v1.0-models/densenet121_best.7z) |
| **ResNet50** | `resnet50_best.pth` | 94.01 MB | 83.91% *(84.53% TTA)* | 0.6965 *(0.7069 TTA)* | [Download](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/download/v1.0-models/resnet50_best.pth) |
| **ConvNeXt-Tiny** | `convnext_tiny_best.pth` | 106.21 MB | **85.14%** *(**85.31%** TTA)* | 0.7182 *(**0.7268** TTA)* | [Download](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/download/v1.0-models/convnext_tiny_best.pth) |
| **VGG16** | `vgg16_best.pth` | 512.30 MB | 81.39% | 0.6536 | [Download](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/download/v1.0-models/vgg16_best.pth) |

## Quick Download

Download all currently released checkpoints into `models/` automatically:

```bash
python models/download_models.py
```

Or download specific models only:

```bash
python models/download_models.py --models efficientnetb0 mobilenetv2
```

If downloading manually from the [GitHub Release](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013/releases/tag/v1.0-models), place the `.pth` files directly inside this `models/` directory.
