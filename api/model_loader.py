"""Unified model registry, preprocessing, and inference utilities for all 8 FER2013Plus models."""

from pathlib import Path
import threading
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

CLASS_NAMES = [
    "anger",
    "contempt",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise",
]

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
SCRATCH_MEAN = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32).view(3, 1, 1)
SCRATCH_STD = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32).view(3, 1, 1)

MODEL_SPECS = {
    "convnext_tiny": {
        "display_name": "ConvNeXt-Tiny (Best Overall)",
        "filenames": ["convnext_tiny_best.pth"],
        "img_size": 224,
        "norm": "imagenet",
        "test_accuracy": 85.14,
        "macro_f1": 0.7182,
        "size_mb": 106.21,
        "params": 27826280,
    },
    "densenet121": {
        "display_name": "DenseNet121 (Best Single-Pass F1)",
        "filenames": ["densenet121_best.pth", "densenet121_best/densenet121_best.pth"],
        "img_size": 224,
        "norm": "imagenet",
        "test_accuracy": 84.87,
        "macro_f1": 0.7225,
        "size_mb": 27.14,
        "params": 6962056,
    },
    "efficientnetb0": {
        "display_name": "EfficientNetB0 (Best Balance)",
        "filenames": ["efficientnetb0_best.pth"],
        "img_size": 224,
        "norm": "imagenet",
        "test_accuracy": 84.38,
        "macro_f1": 0.7135,
        "size_mb": 15.62,
        "params": 4017796,
    },
    "resnet50": {
        "display_name": "ResNet50",
        "filenames": ["resnet50_best.pth"],
        "img_size": 224,
        "norm": "imagenet",
        "test_accuracy": 83.91,
        "macro_f1": 0.6965,
        "size_mb": 94.01,
        "params": 24562248,
    },
    "mobilenetv2": {
        "display_name": "MobileNetV2 (Fastest Edge)",
        "filenames": ["mobilenetv2_best.pth"],
        "img_size": 224,
        "norm": "imagenet",
        "test_accuracy": 83.86,
        "macro_f1": 0.7012,
        "size_mb": 8.76,
        "params": 2234120,
    },
    "vgg16": {
        "display_name": "VGG16",
        "filenames": ["vgg16_best.pth"],
        "img_size": 224,
        "norm": "imagenet",
        "test_accuracy": 81.39,
        "macro_f1": 0.6536,
        "size_mb": 512.30,
        "params": 134293320,
    },
    "custom_cnn": {
        "display_name": "Custom CNN Baseline",
        "filenames": ["custom_cnn_baseline_best.pth"],
        "img_size": 96,
        "norm": "scratch",
        "test_accuracy": 81.57,
        "macro_f1": 0.6244,
        "size_mb": 18.43,
        "params": 4820936,
    },
    "mlp": {
        "display_name": "MLP Baseline",
        "filenames": ["mlp_baseline_best.pth"],
        "img_size": 96,
        "norm": "scratch",
        "test_accuracy": 54.40,
        "macro_f1": 0.2627,
        "size_mb": 27.14,
        "params": 7112840,
    },
}


class MLPBaseline(nn.Module):
    def __init__(self, num_classes: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96 * 96 * 3, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CustomCNNBaseline(nn.Module):
    def __init__(self, num_classes: int = 8):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            nn.Conv2d(256, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class FERResNet50(nn.Module):
    def __init__(self, num_classes: int = 8):
        super().__init__()
        self.backbone = models.resnet50(weights=None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=0.45),
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(p=0.30),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def build_model(model_name: str, num_classes: int = 8) -> nn.Module:
    if model_name == "convnext_tiny":
        m = models.convnext_tiny(weights=None)
        m.classifier[2] = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(m.classifier[2].in_features, num_classes))
        return m
    if model_name == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(m.classifier.in_features, num_classes))
        return m
    if model_name == "efficientnetb0":
        m = models.efficientnet_b0(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(p=0.4, inplace=True), nn.Linear(m.classifier[1].in_features, num_classes))
        return m
    if model_name == "resnet50":
        return FERResNet50(num_classes=num_classes)
    if model_name == "mobilenetv2":
        m = models.mobilenet_v2(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(p=0.25), nn.Linear(m.last_channel, num_classes))
        return m
    if model_name == "vgg16":
        m = models.vgg16(weights=None)
        m.classifier[6] = nn.Linear(4096, num_classes)
        return m
    if model_name == "custom_cnn":
        return CustomCNNBaseline(num_classes=num_classes)
    if model_name == "mlp":
        return MLPBaseline(num_classes=num_classes)
    raise ValueError(f"Unknown model architecture: {model_name}")


def find_checkpoint(models_dir: Path, model_name: str) -> Path | None:
    for rel in MODEL_SPECS[model_name]["filenames"]:
        cand = models_dir / rel
        if cand.is_file():
            return cand
    return None


def load_model(model_name: str, models_dir: Path, device: torch.device) -> tuple[nn.Module, Path]:
    ckpt_path = find_checkpoint(models_dir, model_name)
    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found for '{model_name}' under {models_dir}")
    model = build_model(model_name, num_classes=len(CLASS_NAMES))
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model = model.to(device).eval()
    return model, ckpt_path


def preprocess_gray_image(gray: np.ndarray, img_size: int = 224, norm: str = "imagenet") -> torch.Tensor:
    """Applies the standardized FER2013Plus OpenCV CLAHE + bicubic resize + normalization pipeline."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    if gray.shape[0] > 96 or gray.shape[1] > 96:
        gray = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
    enhanced = clahe.apply(gray)
    resized = cv2.resize(enhanced, (img_size, img_size), interpolation=cv2.INTER_CUBIC)
    tensor = torch.from_numpy(resized).float().div(255.0).unsqueeze(0).repeat(3, 1, 1)
    if norm == "scratch":
        tensor = (tensor - SCRATCH_MEAN) / SCRATCH_STD
    else:
        tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
    return tensor.unsqueeze(0)


@torch.no_grad()
def predict_top3(
    model: nn.Module,
    model_name: str,
    gray_img: np.ndarray,
    device: torch.device,
) -> tuple[list[dict], float]:
    spec = MODEL_SPECS[model_name]
    x = preprocess_gray_image(gray_img, img_size=spec["img_size"], norm=spec["norm"]).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    if device.type == "cuda":
        with torch.amp.autocast("cuda"):
            logits = model(x)
    else:
        logits = model(x)
    probs = torch.softmax(logits.float(), dim=1)[0].cpu()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    confs, indices = probs.topk(3)
    top3 = [
        {"label": CLASS_NAMES[int(idx)], "confidence": round(float(conf), 4)}
        for conf, idx in zip(confs, indices)
    ]
    return top3, round(elapsed_ms, 2)


class FaceDetector:
    """Cross-version OpenCV face detector (YuNet FaceDetectorYN preferred + OpenCV 4.x Haar fallback)."""

    def __init__(self, models_dir: Path | None = None):
        self.backend = "none"
        self._cascade = None
        self._yunet = None
        self._lock = threading.Lock()

        # 1. Preferred: OpenCV YuNet (FaceDetectorYN) — fast, accurate, works on OpenCV 4.x & 5.x
        if hasattr(cv2, "FaceDetectorYN"):
            candidates = [Path(__file__).resolve().parent / "assets" / "face_detection_yunet_2023mar.onnx"]
            if models_dir is not None:
                candidates.append(models_dir / "face_detection_yunet_2023mar.onnx")
            for yunet_path in candidates:
                if yunet_path.is_file():
                    self._yunet = cv2.FaceDetectorYN.create(
                        str(yunet_path), "", (320, 320), score_threshold=0.5, nms_threshold=0.3, top_k=5000
                    )
                    self.backend = "yunet"
                    return

        # 2. Fallback: OpenCV 4.x Haar Cascade
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            xml_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(xml_path)
            if not cascade.empty():
                self._cascade = cascade
                self.backend = "haar"

    @property
    def available(self) -> bool:
        return self.backend != "none"

    @staticmethod
    def _to_square_box(x: int, y: int, w: int, h: int, w_img: int, h_img: int, pad: float = 1.08) -> tuple[int, int, int, int]:
        """Expand a tight face box into a centered square matching FER2013Plus framing."""
        cx = x + w / 2.0
        cy = y + h / 2.0
        side = min(max(w, h) * pad, float(min(w_img, h_img)))
        nx = int(round(cx - side / 2.0))
        ny = int(round(cy - side / 2.0))
        side_i = max(1, int(round(side)))
        nx = max(0, min(nx, w_img - side_i))
        ny = max(0, min(ny, h_img - side_i))
        return nx, ny, min(side_i, w_img - nx), min(side_i, h_img - ny)

    def detect_largest(self, img: np.ndarray, min_size: int = 36) -> tuple[int, int, int, int] | None:
        """Return square (x, y, w, h) of the largest detected face, or None if no face found."""
        if img is None or img.size == 0:
            return None
        h_img, w_img = img.shape[:2]

        if self.backend == "yunet" and self._yunet is not None:
            bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
            with self._lock:
                self._yunet.setInputSize((w_img, h_img))
                _, faces = self._yunet.detect(bgr)
            if faces is None or len(faces) == 0:
                return None
            best = max(faces, key=lambda f: float(f[2]) * float(f[3]))
            x, y, w, h = int(best[0]), int(best[1]), int(best[2]), int(best[3])
            if w < min_size or h < min_size:
                return None
            return self._to_square_box(x, y, w, h, w_img, h_img)

        if self.backend == "haar" and self._cascade is not None:
            gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = self._cascade.detectMultiScale(
                gray, scaleFactor=1.15, minNeighbors=5, minSize=(min_size, min_size)
            )
            if len(faces) == 0:
                return None
            x, y, w, h = max(faces, key=lambda b: int(b[2]) * int(b[3]))
            return self._to_square_box(int(x), int(y), int(w), int(h), w_img, h_img)

        return None
