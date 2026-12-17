---
title: FER2013Plus Emotion Recognition
emoji: 😊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: 8-model Facial Emotion Recognition (FastAPI + Web UI)
---

# Facial Emotion Recognition (FER2013Plus) — Live Demo

Interactive live demo of our **DSC 311 (Fall 2026)** Computer Vision project comparing **6 pretrained Transfer Learning models** (`ConvNeXt-Tiny`, `DenseNet121`, `EfficientNetB0`, `ResNet50`, `MobileNetV2`, `VGG16`) and **2 scratch baselines** (`Custom CNN`, `MLP`) on 8-class Facial Emotion Recognition (**FER2013Plus**).

- **Web Front End:** `/` (upload/drop an image or capture from your webcam, switch between all 8 models, view Top-3 predictions)
- **Swagger API Docs:** `/docs`
- **Health & Loaded Models:** `/health`, `/models`
- **Source Code & Notebooks:** [Yousef-Tarek511/facial-emotion-recognition-fer2013](https://github.com/Yousef-Tarek511/facial-emotion-recognition-fer2013)
