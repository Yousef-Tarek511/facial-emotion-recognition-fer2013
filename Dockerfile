# Hugging Face Spaces (Docker SDK) — FER2013Plus All 8 Models (FastAPI + Web Front End + Swagger UI)
FROM python:3.11-slim-bookworm

# System deps: p7zip-full for extracting densenet121_best.7z, libglib/libgomp for OpenCV & PyTorch CPU
RUN apt-get update && apt-get install -y --no-install-recommends \
        p7zip-full \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (required by Hugging Face Spaces)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR $HOME/app

# Install lightweight CPU-only PyTorch + inference/API dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        torch==2.6.0 torchvision==0.21.0 && \
    pip install --no-cache-dir \
        "numpy>=1.26,<2.3" \
        "opencv-python-headless>=4.10.0,<5.0.0" \
        "fastapi>=0.115.0" \
        "uvicorn[standard]>=0.30.0" \
        "python-multipart>=0.0.9"

# Copy application code, YuNet face detector asset, and model download script
COPY --chown=user api/ ./api/
COPY --chown=user models/download_models.py ./models/download_models.py

# Pre-download YuNet face detector (227 KB) + all 8 checkpoints from GitHub Release v1.0-models
RUN python -c "import urllib.request, pathlib; p = pathlib.Path('api/assets/face_detection_yunet_2023mar.onnx'); p.parent.mkdir(parents=True, exist_ok=True); (not p.exists()) and urllib.request.urlretrieve('https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx', p); print('YuNet ready:', p.stat().st_size, 'bytes')" && \
    python models/download_models.py && \
    7z x models/densenet121_best.7z -omodels -y && \
    rm -f models/densenet121_best.7z && \
    echo "Verified checkpoints:" && \
    find models -name "*.pth" | sort

EXPOSE 7860

CMD ["python", "-m", "uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "7860"]
