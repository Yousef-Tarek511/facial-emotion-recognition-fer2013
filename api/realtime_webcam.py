"""Real-time webcam facial emotion recognition client (Bonus: 2 pts).

Supports two modes:
  1. Direct mode (loads checkpoint locally on GPU/CPU for maximum FPS):
       python api/realtime_webcam.py --model convnext_tiny
       python api/realtime_webcam.py --model mobilenetv2
  2. FastAPI client mode (sends cropped faces to the running FastAPI server):
       python api/realtime_webcam.py --api http://127.0.0.1:8000 --model convnext_tiny

Controls while running:
  - Press keys [1]-[6] to switch models live (1:ConvNeXt-Tiny, 2:DenseNet121,
    3:EfficientNetB0, 4:ResNet50, 5:MobileNetV2, 6:VGG16)
  - Press [q] or [ESC] to quit.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import requests
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.model_loader import MODEL_SPECS, FaceDetector, load_model, predict_top3  # noqa: E402

HOTKEY_MODELS = [
    "convnext_tiny",
    "densenet121",
    "efficientnetb0",
    "resnet50",
    "mobilenetv2",
    "vgg16",
]

EMOTION_COLORS = {
    "happiness": (60, 220, 100),
    "neutral": (210, 210, 210),
    "surprise": (255, 200, 50),
    "sadness": (235, 130, 60),
    "anger": (60, 60, 240),
    "fear": (200, 80, 220),
    "disgust": (60, 170, 90),
    "contempt": (90, 140, 230),
}


def draw_hud(frame, face_box, top3, model_name: str, fps: float, mode: str) -> None:
    h_img, w_img = frame.shape[:2]
    # Top status banner
    cv2.rectangle(frame, (0, 0), (w_img, 42), (18, 24, 38), -1)
    status = f"Model: {model_name} ({mode}) | FPS: {fps:.1f} | Keys [1-6] switch, [q] quit"
    cv2.putText(frame, status, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 244, 248), 1, cv2.LINE_AA)

    if face_box is not None and top3:
        x, y, w, h = face_box
        top_lbl = top3[0]["label"]
        top_conf = top3[0]["confidence"] * 100.0
        color = EMOTION_COLORS.get(top_lbl, (0, 255, 0))

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        banner = f"{top_lbl.upper()} {top_conf:.1f}%"
        (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        by = max(y - 10, th + 50)
        cv2.rectangle(frame, (x, by - th - 8), (x + tw + 12, by + 4), color, -1)
        cv2.putText(frame, banner, (x + 6, by - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (15, 20, 30), 2, cv2.LINE_AA)

        # Compact Top-3 confidence bars in top-left corner
        panel_x, panel_y = 12, 54
        cv2.rectangle(frame, (panel_x - 4, panel_y - 6), (panel_x + 224, panel_y + 78), (18, 24, 38), -1)
        for idx, item in enumerate(top3[:3]):
            yy = panel_y + idx * 26
            lbl = item["label"]
            pct = item["confidence"]
            bar_w = int(pct * 110)
            c = EMOTION_COLORS.get(lbl, (56, 189, 248))
            cv2.putText(frame, f"{lbl:<9}", (panel_x + 2, yy + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 235, 240), 1, cv2.LINE_AA)
            cv2.rectangle(frame, (panel_x + 88, yy + 4), (panel_x + 198, yy + 16), (45, 55, 72), -1)
            cv2.rectangle(frame, (panel_x + 88, yy + 4), (panel_x + 88 + bar_w, yy + 16), c, -1)
            cv2.putText(frame, f"{pct*100:4.0f}%", (panel_x + 202, yy + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 235, 240), 1, cv2.LINE_AA)


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-time FER2013Plus webcam client.")
    parser.add_argument("--model", default="convnext_tiny", choices=list(MODEL_SPECS.keys()), help="Initial model name.")
    parser.add_argument("--api", default=None, help="FastAPI base URL (e.g. http://127.0.0.1:8000). Omit for direct local inference.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument("--every", type=int, default=2, help="Run inference every N frames (default: 2).")
    args = parser.parse_args()

    models_dir = ROOT_DIR / "models"
    detector = FaceDetector(models_dir)
    if detector.available:
        print(f"[Webcam] Face detector backend: {detector.backend}")
    else:
        print("[Webcam] Face detector unavailable on this OpenCV build; using center ROI box.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded_cache: dict[str, torch.nn.Module] = {}

    active_model = args.model
    mode_label = f"API/{detector.backend}" if args.api else f"Direct-{device.type.upper()}/{detector.backend}"

    def get_local_model(name: str):
        if name not in loaded_cache:
            print(f"[Webcam] Loading {name} on {device}...")
            net, _ = load_model(name, models_dir, device)
            loaded_cache[name] = net
        return loaded_cache[name]

    if not args.api:
        get_local_model(active_model)
    else:
        print(f"[Webcam] Connected to FastAPI at {args.api} (model={active_model})")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Error: Could not open webcam index {args.camera}.")

    frame_idx = 0
    last_top3: list[dict] = []
    t_prev = time.perf_counter()
    fps = 0.0

    print("Webcam running! Press [1-6] to switch models, [q] or [ESC] to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # Natural mirror view
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_box = detector.detect_largest(frame, min_size=48)
            if face_box is None and not detector.available:
                fh, fw = gray.shape[:2]
                side = int(min(fh, fw) * 0.55)
                face_box = ((fw - side) // 2, (fh - side) // 2, side, side)

            if face_box is not None:
                x, y, w, h = face_box
                frame_idx += 1
                if frame_idx % max(args.every, 1) == 0:
                    crop_gray = gray[y : y + h, x : x + w]
                    if args.api:
                        ok_enc, buf = cv2.imencode(".jpg", crop_gray)
                        if ok_enc:
                            try:
                                r = requests.post(
                                    f"{args.api.rstrip('/')}/predict",
                                    params={"model_name": active_model, "detect_face": "false"},
                                    files={"file": ("face.jpg", buf.tobytes(), "image/jpeg")},
                                    timeout=3.0,
                                )
                                if r.ok:
                                    last_top3 = r.json()["top3"]
                                else:
                                    print(f"[Webcam API Error] HTTP {r.status_code}: {r.text[:120]}")
                            except Exception as exc:
                                print(f"[Webcam API Error] {exc}")
                    else:
                        net = get_local_model(active_model)
                        last_top3, _ = predict_top3(net, active_model, crop_gray, device)
            else:
                last_top3 = []

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - t_prev, 1e-6)
            fps = inst_fps if fps == 0.0 else (0.9 * fps + 0.1 * inst_fps)
            t_prev = now

            draw_hud(frame, face_box, last_top3, active_model, fps, mode_label)
            cv2.imshow("FER2013Plus Real-Time Emotion Recognition", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if ord("1") <= key <= ord("6"):
                cand = HOTKEY_MODELS[key - ord("1")]
                if cand != active_model:
                    try:
                        if not args.api:
                            get_local_model(cand)
                        active_model = cand
                        print(f"[Webcam] Switched active model -> {active_model}")
                    except Exception as exc:
                        print(f"[Webcam] Could not switch to {cand}: {exc}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
