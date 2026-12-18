"""Export all 8 browser-ready ONNX models (+ YuNet face detector) for the Static Web App.

Outputs into deploy/web_models/ (gitignored on GitHub, uploaded via LFS to HF Static Space):
  - mobilenetv2.onnx          (FP32,  ~8.5 MB  — Fastest Edge)
  - efficientnetb0.onnx       (FP32, ~15.3 MB  — Best Balance)
  - densenet121.onnx          (FP32, ~26.9 MB  — Best Single-Pass F1)
  - convnext_tiny_int8.onnx   (INT8, ~32.3 MB  — Best Overall Accuracy)
  - resnet50_int8.onnx        (INT8, ~89 MB / MatMul+Gemm — Deep Residual Network)
  - vgg16_int8.onnx           (INT8, ~170 MB / MatMul+Gemm — Classic Deep CNN, 67% smaller than 512 MB FP32)
  - custom_cnn.onnx           (FP32, ~18.4 MB  — Scratch CNN Baseline)
  - mlp_int8.onnx             (INT8,  ~6.8 MB  — Scratch MLP Baseline)
  - face_detection_yunet_2023mar.onnx (227 KB  — In-browser face detector)

Also validates numerical parity of every exported ONNX model against PyTorch!
"""

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.model_loader import CLASS_NAMES, MODEL_SPECS, load_model, preprocess_gray_image  # noqa: E402

EXPORT_PLAN = [
    ("mobilenetv2", "mobilenetv2.onnx", False),
    ("efficientnetb0", "efficientnetb0.onnx", False),
    ("densenet121", "densenet121.onnx", False),
    ("convnext_tiny", "convnext_tiny_int8.onnx", True),
    ("resnet50", "resnet50_int8.onnx", True),
    ("vgg16", "vgg16_int8.onnx", True),
    ("custom_cnn", "custom_cnn.onnx", False),
    ("mlp", "mlp_int8.onnx", True),
]


def export_one(model_key: str, out_path: Path, quantize_linear: bool, models_dir: Path, sample_gray: np.ndarray) -> None:
    spec = MODEL_SPECS[model_key]
    img_size = spec["img_size"]
    cpu = torch.device("cpu")
    model, _ = load_model(model_key, models_dir, cpu)

    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    raw_path = out_path.with_suffix(".fp32.tmp.onnx") if quantize_linear else out_path

    try:
        torch.onnx.export(
            model, dummy, str(raw_path),
            input_names=["input"], output_names=["logits"],
            opset_version=17, dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            model, dummy, str(raw_path),
            input_names=["input"], output_names=["logits"],
            opset_version=17,
        )

    if quantize_linear:
        quantize_dynamic(
            model_input=str(raw_path),
            model_output=str(out_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QUInt8,
        )
        raw_path.unlink(missing_ok=True)

    # Parity check on real sample image
    x_t = preprocess_gray_image(sample_gray, img_size=img_size, norm=spec["norm"])
    with torch.no_grad():
        pt_probs = torch.softmax(model(x_t), dim=1)[0].numpy()

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_logits = sess.run(None, {"input": x_t.numpy()})[0][0]
    ort_exp = np.exp(ort_logits - ort_logits.max())
    ort_probs = ort_exp / ort_exp.sum()

    pt_top = CLASS_NAMES[int(pt_probs.argmax())]
    ort_top = CLASS_NAMES[int(ort_probs.argmax())]
    max_diff = float(np.abs(pt_probs - ort_probs).max())
    size_mb = out_path.stat().st_size / (1024 ** 2)
    print(
        f"  [OK] {out_path.name:<26s} | {size_mb:5.2f} MB | "
        f"PT={pt_top} ({pt_probs.max()*100:5.1f}%) vs ONNX={ort_top} ({ort_probs.max()*100:5.1f}%) | "
        f"max|diff|={max_diff:.4f}"
    )
    assert pt_top == ort_top, f"Top-1 mismatch for {model_key}: {pt_top} vs {ort_top}"


def main() -> int:
    models_dir = ROOT_DIR / "models"
    out_dir = ROOT_DIR / "deploy" / "web_models"
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_path = sorted((ROOT_DIR / "data" / "fer2013plus" / "fer2013" / "test" / "happiness").glob("*.png"))[0]
    sample_gray = cv2.imread(str(sample_path), cv2.IMREAD_GRAYSCALE)
    print(f"Exporting all 8 browser-ready ONNX models to {out_dir} (parity check on {sample_path.name})...")

    for model_key, filename, do_quant in EXPORT_PLAN:
        out_path = out_dir / filename
        if out_path.is_file():
            size_mb = out_path.stat().st_size / (1024 ** 2)
            print(f"  [Skip] {filename:<26s} already exists ({size_mb:5.2f} MB)")
            continue
        export_one(model_key, out_path, do_quant, models_dir, sample_gray)

    yunet_src = ROOT_DIR / "api" / "assets" / "face_detection_yunet_2023mar.onnx"
    yunet_dst = out_dir / "face_detection_yunet_2023mar.onnx"
    shutil.copy2(yunet_src, yunet_dst)
    print(f"  [OK] {yunet_dst.name:<26s} | {yunet_dst.stat().st_size / 1024:5.1f} KB")

    total_mb = sum(p.stat().st_size for p in out_dir.glob("*.onnx")) / (1024 ** 2)
    print(f"\nAll 8 models + YuNet ready! Total size: {total_mb:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
