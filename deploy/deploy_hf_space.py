"""One-command deployer for the FREE Hugging Face Static Space (In-Browser ONNX Web App).

Uploads:
  - README.md (sdk: static)
  - index.html (ONNX Runtime Web + YuNet + CLAHE + Live Webcam)
  - models/*.onnx (6 trained models + YuNet 227 KB — auto-handled via HF Git LFS!)

Prerequisites (one-time, 100% FREE):
  1. On https://huggingface.co/new-space create a Space with SDK = "Static" -> "Blank"
  2. Create a Write token at https://huggingface.co/settings/tokens

Run:
  python deploy/deploy_hf_space.py --repo-id Yousef511/fer2013plus-emotion-recognition
"""

import argparse
import getpass
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def ensure_models_exported() -> Path:
    web_models = ROOT_DIR / "deploy" / "web_models"
    expected = [
        "mobilenetv2.onnx",
        "efficientnetb0.onnx",
        "densenet121.onnx",
        "convnext_tiny_int8.onnx",
        "resnet50_int8.onnx",
        "vgg16_int8.onnx",
        "custom_cnn.onnx",
        "mlp_int8.onnx",
        "face_detection_yunet_2023mar.onnx",
    ]
    missing = [f for f in expected if not (web_models / f).is_file()]
    if missing:
        print(f"[HF Static Deploy] Exporting missing ONNX models: {missing} ...")
        res = subprocess.run([sys.executable, str(ROOT_DIR / "deploy" / "export_web_onnx.py")], cwd=str(ROOT_DIR))
        if res.returncode != 0:
            raise SystemExit("Failed to export browser-ready ONNX models.")
    return web_models


def main() -> int:
    parser = argparse.ArgumentParser(description="Deploy Static In-Browser ONNX App to Hugging Face Static Space.")
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target HF Space repo id, e.g. Yousef511/fer2013plus-emotion-recognition",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN"),
        help="Hugging Face Write token (or set HF_TOKEN env var; prompts securely if omitted).",
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import HfApi, get_token
    except ImportError:
        raise SystemExit(
            "Missing package 'huggingface_hub'. Install it once with:\n"
            f'  "{sys.executable}" -m pip install huggingface_hub'
        )

    repo_id = args.repo_id.strip().strip("/")
    if "/" not in repo_id:
        raise SystemExit("Error: --repo-id must be in the format USERNAME/SPACE_NAME")

    web_models = ensure_models_exported()

    token = args.token or get_token() or getpass.getpass("Enter your Hugging Face Write token (hf_...): ").strip()
    if not token:
        raise SystemExit("Error: Hugging Face token is required.")

    with tempfile.TemporaryDirectory(prefix="hf_static_deploy_") as tmp:
        stage_dir = Path(tmp)
        shutil.copy2(ROOT_DIR / "deploy" / "hf_space_README.md", stage_dir / "README.md")
        shutil.copy2(ROOT_DIR / "deploy" / "static_site" / "index.html", stage_dir / "index.html")
        shutil.copytree(web_models, stage_dir / "models")

        print(f"[HF Static Deploy] Uploading static site + all 8 ONNX models + YuNet to {repo_id} ...")
        api = HfApi(token=token)
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy all 8-model In-Browser ONNX FER2013Plus App (Static Space)",
        )

    space_slug = repo_id.lower().replace("/", "-").replace("_", "-")
    print("\n[HF Static Deploy] Upload complete! Your app is LIVE immediately (no Docker build wait!):")
    print(f"  Space Page : https://huggingface.co/spaces/{repo_id}")
    print(f"  Direct URL : https://{space_slug}.static.hf.space/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
