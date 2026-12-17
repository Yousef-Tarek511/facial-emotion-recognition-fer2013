"""FastAPI backend serving all trained FER2013Plus emotion recognition models.

Run from repository root:
    uvicorn api.app:app --host 127.0.0.1 --port 8000

Then open:
    - Web Front End : http://127.0.0.1:8000/
    - Swagger UI    : http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from api.model_loader import (
    CLASS_NAMES,
    MODEL_SPECS,
    FaceDetector,
    load_model,
    predict_top3,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT_DIR / "models"))
FRONTEND_HTML = Path(__file__).resolve().parent / "index.html"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB

REGISTRY: dict[str, torch.nn.Module] = {}
SKIPPED: dict[str, str] = {}
FACE_DETECTOR = FaceDetector(MODELS_DIR)


def _default_model_name() -> str:
    for preferred in ("convnext_tiny", "densenet121", "efficientnetb0", "mobilenetv2"):
        if preferred in REGISTRY:
            return preferred
    return next(iter(REGISTRY), "convnext_tiny")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load all available trained checkpoints ONCE at startup (never per request)."""
    REGISTRY.clear()
    SKIPPED.clear()
    for name in MODEL_SPECS:
        try:
            model, ckpt_path = load_model(name, MODELS_DIR, DEVICE)
            REGISTRY[name] = model
            print(f"[Startup] Loaded {name:<15} from {ckpt_path.name} on {DEVICE}")
        except Exception as exc:
            SKIPPED[name] = str(exc)
            print(f"[Startup] Skipped {name:<15}: {exc}")
    yield
    REGISTRY.clear()


app = FastAPI(
    title="FER2013Plus Facial Emotion Recognition API",
    description=(
        "FastAPI service comparing 6 pretrained CNN/ConvNeXt models and 2 scratch baselines "
        "on 8-class Facial Emotion Recognition (FER2013Plus). Models load once at startup and "
        "return the top-3 predicted emotions with confidence scores."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse, tags=["Frontend"])
def serve_frontend() -> HTMLResponse:
    """Serve the interactive HTML/JS frontend for testing models."""
    if not FRONTEND_HTML.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return HTMLResponse(content=FRONTEND_HTML.read_text(encoding="utf-8"))


@app.get("/health", tags=["Health"])
def health() -> dict[str, Any]:
    """Health check endpoint reporting device status and loaded models."""
    return {
        "status": "ok" if REGISTRY else "degraded",
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None,
        "face_detector": FACE_DETECTOR.backend,
        "default_model": _default_model_name(),
        "models_loaded": list(REGISTRY.keys()),
        "models_count": len(REGISTRY),
        "skipped": SKIPPED,
    }


@app.get("/models", tags=["Models"])
def list_models() -> dict[str, Any]:
    """List all loaded models with their benchmark accuracy, F1, parameter count, and size."""
    available = []
    for name in REGISTRY:
        spec = MODEL_SPECS[name]
        available.append({
            "name": name,
            "display_name": spec["display_name"],
            "test_accuracy": spec["test_accuracy"],
            "macro_f1": spec["macro_f1"],
            "params": spec["params"],
            "size_mb": spec["size_mb"],
            "img_size": spec["img_size"],
        })
    return {
        "default_model": _default_model_name(),
        "classes": CLASS_NAMES,
        "models": available,
    }


@app.post("/predict", tags=["Inference"])
async def predict(
    file: UploadFile = File(..., description="Facial image file (PNG, JPG, JPEG, BMP, WEBP)"),
    model_name: str = Query(
        default="convnext_tiny",
        description="Model architecture to run (see GET /models for available options).",
    ),
    detect_face: bool = Query(
        default=False,
        description="If true, crop the largest detected face via Haar Cascade before classification.",
    ),
) -> dict[str, Any]:
    """Predict the top-3 facial emotion classes with confidence scores for an uploaded image."""
    model_key = model_name.strip().lower()
    if model_key not in REGISTRY:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' is not loaded. Available models: {list(REGISTRY.keys())}",
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type '{file.content_type}'. Please upload an image (image/*).",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds maximum allowed size of {MAX_IMAGE_BYTES // (1024 * 1024)} MB.",
        )

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise HTTPException(status_code=400, detail="Could not decode uploaded file as a valid image.")

    face_detected = False
    if detect_face and FACE_DETECTOR.available:
        box = FACE_DETECTOR.detect_largest(bgr, min_size=36)
        if box is not None:
            x, y, w, h = box
            bgr = bgr[y : y + h, x : x + w]
            face_detected = True

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    top3, inference_ms = predict_top3(REGISTRY[model_key], model_key, gray, DEVICE)
    return {
        "model": model_key,
        "display_name": MODEL_SPECS[model_key]["display_name"],
        "predicted_emotion": top3[0]["label"],
        "confidence": top3[0]["confidence"],
        "top3": top3,
        "face_cropped": face_detected,
        "inference_ms": inference_ms,
    }
