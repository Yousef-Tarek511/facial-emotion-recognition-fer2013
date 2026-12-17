"""Bonus: Quantization & ONNX Export Benchmark for the Best Model (ConvNeXt-Tiny).

Compares on a stratified held-out test subset (1,000 images, SEED=42):
  1. PyTorch FP32 (CUDA RTX 4060)
  2. PyTorch FP32 (CPU)
  3. PyTorch Dynamic INT8 Quantized (CPU)
  4. ONNX Runtime FP32 (CPU)
  5. ONNX Runtime Dynamic INT8 Quantized (CPU)

Exports:
  - models/convnext_tiny_best.onnx         (gitignored)
  - models/convnext_tiny_best_int8.onnx    (gitignored)
  - docs/quantization_onnx_results.csv
  - docs/quantization_onnx_comparison.png
"""

import copy
import io
import os
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.model_loader import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, load_model  # noqa: E402

SEED = 42
SUBSET_N = 1000
BATCH_SIZE = 32
MODEL_NAME = "convnext_tiny"


def load_test_subset(n_samples: int = SUBSET_N) -> tuple[torch.Tensor, np.ndarray]:
    data_root = ROOT_DIR / "data" / "fer2013plus" / "fer2013"
    splits_csv = ROOT_DIR / "data" / "dataset_splits.csv"
    df = pd.read_csv(splits_csv)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if n_samples < len(test_df):
        sub_df, _ = train_test_split(
            test_df, train_size=n_samples, stratify=test_df["label"], random_state=SEED
        )
        sub_df = sub_df.reset_index(drop=True)
    else:
        sub_df = test_df

    label2idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    xs, ys = [], []
    for _, row in sub_df.iterrows():
        gray = cv2.imread(str(data_root / row["filepath"]), cv2.IMREAD_GRAYSCALE)
        enhanced = clahe.apply(gray)
        resized = cv2.resize(enhanced, (224, 224), interpolation=cv2.INTER_CUBIC)
        t = torch.from_numpy(resized).float().div(255.0).unsqueeze(0).repeat(3, 1, 1)
        t = (t - IMAGENET_MEAN) / IMAGENET_STD
        xs.append(t)
        ys.append(label2idx[row["label"]])
    return torch.stack(xs), np.array(ys)


@torch.no_grad()
def eval_torch(model: nn.Module, X: torch.Tensor, Y: np.ndarray, device: torch.device, use_amp: bool = False):
    model.eval()
    # Warm-up
    with torch.amp.autocast("cuda", enabled=use_amp):
        _ = model(X[:BATCH_SIZE].to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()

    preds = []
    t0 = time.perf_counter()
    for i in range(0, len(X), BATCH_SIZE):
        bx = X[i : i + BATCH_SIZE].to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(bx)
        preds.append(out.argmax(dim=1).cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_img = ((time.perf_counter() - t0) / len(X)) * 1000.0
    p = np.concatenate(preds)
    acc = accuracy_score(Y, p) * 100.0
    _, _, f1, _ = precision_recall_fscore_support(Y, p, average="macro", zero_division=0)
    return acc, f1, ms_per_img, p


def eval_onnx(onnx_path: Path, X_np: np.ndarray, Y: np.ndarray):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = os.cpu_count() or 4
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    # Warm-up
    _ = sess.run(None, {in_name: X_np[:BATCH_SIZE]})
    preds = []
    t0 = time.perf_counter()
    for i in range(0, len(X_np), BATCH_SIZE):
        out = sess.run(None, {in_name: X_np[i : i + BATCH_SIZE]})[0]
        preds.append(out.argmax(axis=1))
    ms_per_img = ((time.perf_counter() - t0) / len(X_np)) * 1000.0
    p = np.concatenate(preds)
    acc = accuracy_score(Y, p) * 100.0
    _, _, f1, _ = precision_recall_fscore_support(Y, p, average="macro", zero_division=0)
    return acc, f1, ms_per_img, p


def state_dict_mb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / (1024 ** 2)


def main() -> int:
    models_dir = ROOT_DIR / "models"
    docs_dir = ROOT_DIR / "docs"
    docs_dir.mkdir(exist_ok=True)

    print(f"Loading stratified test subset ({SUBSET_N} images, SEED={SEED})...")
    X, Y = load_test_subset(SUBSET_N)
    X_np = X.numpy()

    device_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_gpu, ckpt_path = load_model(MODEL_NAME, models_dir, device_gpu)
    fp32_size_mb = ckpt_path.stat().st_size / (1024 ** 2)

    rows = []

    # 1. PyTorch FP32 (CUDA AMP)
    if device_gpu.type == "cuda":
        acc, f1, ms, _ = eval_torch(model_gpu, X, Y, device_gpu, use_amp=True)
        rows.append(["PyTorch FP32 (RTX 4060 AMP)", fp32_size_mb, ms, acc, f1])
        print(f"  [1/5] PyTorch FP32 (CUDA)    | {fp32_size_mb:6.2f} MB | {ms:6.2f} ms/img | Acc {acc:.2f}% | F1 {f1:.4f}")

    # 2. PyTorch FP32 (CPU)
    torch.set_num_threads(os.cpu_count() or 4)
    model_cpu = copy.deepcopy(model_gpu).cpu().float().eval()
    acc_base, f1_base, ms_base, p_base = eval_torch(model_cpu, X, Y, torch.device("cpu"))
    rows.append(["PyTorch FP32 (CPU)", fp32_size_mb, ms_base, acc_base, f1_base])
    print(f"  [2/5] PyTorch FP32 (CPU)     | {fp32_size_mb:6.2f} MB | {ms_base:6.2f} ms/img | Acc {acc_base:.2f}% | F1 {f1_base:.4f}")

    # 3. PyTorch Dynamic INT8 (CPU)
    if "fbgemm" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "fbgemm"
    model_int8 = torch.ao.quantization.quantize_dynamic(model_cpu, {nn.Linear}, dtype=torch.qint8)
    pt_int8_mb = state_dict_mb(model_int8)
    acc_q, f1_q, ms_q, p_q = eval_torch(model_int8, X, Y, torch.device("cpu"))
    rows.append(["PyTorch Dynamic INT8 (CPU)", pt_int8_mb, ms_q, acc_q, f1_q])
    print(f"  [3/5] PyTorch INT8 (CPU)     | {pt_int8_mb:6.2f} MB | {ms_q:6.2f} ms/img | Acc {acc_q:.2f}% | F1 {f1_q:.4f} | agree={(p_q==p_base).mean()*100:.1f}%")

    # 4. ONNX FP32 Export + Runtime (CPU)
    onnx_fp32_path = models_dir / f"{MODEL_NAME}_best.onnx"
    dummy = torch.randn(1, 3, 224, 224)
    try:
        torch.onnx.export(
            model_cpu, dummy, str(onnx_fp32_path),
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17, dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            model_cpu, dummy, str(onnx_fp32_path),
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
        )
    onnx_fp32_mb = onnx_fp32_path.stat().st_size / (1024 ** 2)
    acc_o, f1_o, ms_o, p_o = eval_onnx(onnx_fp32_path, X_np, Y)
    rows.append(["ONNX Runtime FP32 (CPU)", onnx_fp32_mb, ms_o, acc_o, f1_o])
    print(f"  [4/5] ONNX FP32 (CPU)        | {onnx_fp32_mb:6.2f} MB | {ms_o:6.2f} ms/img | Acc {acc_o:.2f}% | F1 {f1_o:.4f} | agree={(p_o==p_base).mean()*100:.1f}%")

    # 5. ONNX Dynamic INT8 Quantization (CPU — MatMul/Gemm linear layers, matching ConvNeXt structure)
    onnx_int8_path = models_dir / f"{MODEL_NAME}_best_int8.onnx"
    quantize_dynamic(
        model_input=str(onnx_fp32_path),
        model_output=str(onnx_int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QUInt8,
    )
    onnx_int8_mb = onnx_int8_path.stat().st_size / (1024 ** 2)
    acc_oi, f1_oi, ms_oi, p_oi = eval_onnx(onnx_int8_path, X_np, Y)
    rows.append(["ONNX Runtime INT8 (CPU)", onnx_int8_mb, ms_oi, acc_oi, f1_oi])
    print(f"  [5/5] ONNX INT8 (CPU)        | {onnx_int8_mb:6.2f} MB | {ms_oi:6.2f} ms/img | Acc {acc_oi:.2f}% | F1 {f1_oi:.4f} | agree={(p_oi==p_base).mean()*100:.1f}%")

    res = pd.DataFrame(rows, columns=["Variant", "Size (MB)", "Latency (ms/img)", "Test Accuracy (%)", "Macro F1"])
    res["Size Reduction vs FP32"] = ((1.0 - res["Size (MB)"] / fp32_size_mb) * 100.0).round(1).astype(str) + "%"
    res["Speedup vs CPU FP32"] = (ms_base / res["Latency (ms/img)"]).round(2).astype(str) + "x"
    res["Acc Change (pp)"] = (res["Test Accuracy (%)"] - acc_base).round(2)
    res["Size (MB)"] = res["Size (MB)"].round(2)
    res["Latency (ms/img)"] = res["Latency (ms/img)"].round(2)
    res["Test Accuracy (%)"] = res["Test Accuracy (%)"].round(2)
    res["Macro F1"] = res["Macro F1"].round(4)

    csv_path = docs_dir / "quantization_onnx_results.csv"
    res.to_csv(csv_path, index=False)
    print("\nSaved:", csv_path)
    print(res.to_string(index=False))

    # Plot 3-panel Size / CPU Speed / Accuracy comparison (CPU variants)
    cpu_df = res[res["Variant"].str.contains("CPU")].reset_index(drop=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    labels = ["PyTorch\nFP32", "PyTorch\nINT8", "ONNX\nFP32", "ONNX\nINT8"]
    colors = ["#64748b", "#0ea5e9", "#6366f1", "#10b981"]

    # Panel 1: Size (MB)
    b1 = axes[0].bar(labels, cpu_df["Size (MB)"], color=colors, edgecolor="white")
    for b in b1:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.1f} MB", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, max(cpu_df["Size (MB)"]) * 1.2)
    axes[0].set_ylabel("Model Size (MB)")
    axes[0].set_title("Model Size Comparison (Smaller is Better)", fontweight="bold")

    # Panel 2: CPU Latency (ms/img)
    b2 = axes[1].bar(labels, cpu_df["Latency (ms/img)"], color=colors, edgecolor="white")
    for b in b2:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + max(cpu_df["Latency (ms/img)"]) * 0.02, f"{b.get_height():.1f} ms", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_ylim(0, max(cpu_df["Latency (ms/img)"]) * 1.2)
    axes[1].set_ylabel("CPU Inference Latency (ms/img)")
    axes[1].set_title("CPU Inference Speed (Lower is Faster)", fontweight="bold")

    # Panel 3: Test Accuracy (%)
    b3 = axes[2].bar(labels, cpu_df["Test Accuracy (%)"], color=colors, edgecolor="white")
    for b in b3:
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.2f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[2].set_ylim(max(0, min(cpu_df["Test Accuracy (%)"]) - 5), min(100, max(cpu_df["Test Accuracy (%)"]) + 4))
    axes[2].set_ylabel("Test Accuracy (%)")
    axes[2].set_title(f"Accuracy Preservation ({SUBSET_N}-Image Stratified Test)", fontweight="bold")

    plt.suptitle("Bonus: ConvNeXt-Tiny Quantization & ONNX Export Benchmark", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig_path = docs_dir / "quantization_onnx_comparison.png"
    plt.savefig(fig_path, dpi=180, bbox_inches="tight")
    print("Saved:", fig_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
