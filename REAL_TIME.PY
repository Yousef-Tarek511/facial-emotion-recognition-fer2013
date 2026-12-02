import time
from collections import deque
from pathlib import Path


import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import densenet121

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "densenet121_best.pth"

CLASSES = ['anger', 'contempt', 'disgust', 'fear',
           'happiness', 'neutral', 'sadness', 'surprise']
IMG_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1) Nebni nafs shakl el model, w nehmel el weights elly etdarrabet
model = densenet121(weights=None)
model.classifier = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(model.classifier.in_features, len(CLASSES))
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Mesh la2y el model fi: {MODEL_PATH}")

model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model = model.to(device).eval()

# 2) Face detector (gahez gowa OpenCV, mesh mehtag download)
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

def preprocess_face(gray_face):
    """Nafs pipeline el training bel zabt."""
    face = cv2.resize(gray_face, (48, 48), interpolation=cv2.INTER_AREA)
    face = clahe.apply(face)
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
    face = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
    face = (face - MEAN) / STD
    tensor = torch.from_numpy(face).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)

@torch.no_grad()
def predict(gray_face):
    x = preprocess_face(gray_face)
    with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        logits = model(x)
    return torch.softmax(logits.float(), dim=1)[0].cpu().numpy()

print("Model loaded on", device)

SMOOTH_FRAMES = 5                          # mota-wasset a5er 5 frames 3shan el label mayetz3azza3sh
history = deque(maxlen=SMOOTH_FRAMES)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)   # 0 = awel camera (CAP_DSHOW lel Windows)
if not cap.isOpened():
    raise RuntimeError("Mesh la2y camera. Gareb VideoCapture(1) aw 2afal el apps el tanya.")

prev_time = time.time()
print("Press 'q' to quit")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)                      # mirror zay el mraya
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

    if len(faces) > 0:
        # Nakhod akbar wesh bas (el a2rab lel camera)
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        probs = predict(gray[y:y + h, x:x + w])
        history.append(probs)
        avg = np.mean(history, axis=0)
        idx = int(np.argmax(avg))
        label = f"{CLASSES[idx]} {avg[idx] * 100:.0f}%"

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Bar sgheer le kol emotion 3ala el shemal
        for i, (name, p) in enumerate(zip(CLASSES, avg)):
            yy = 30 + i * 25
            cv2.rectangle(frame, (10, yy), (10 + int(p * 150), yy + 15), (0, 200, 255), -1)
            cv2.putText(frame, f"{name} {p * 100:.0f}%", (170, yy + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    else:
        history.clear()

    now = time.time()
    fps = 1 / (now - prev_time)
    prev_time = now
    cv2.putText(frame, f"FPS: {fps:.0f}", (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("DenseNet121 - Real-Time Emotion Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()