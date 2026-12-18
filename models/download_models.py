"""Download trained FER2013Plus PyTorch checkpoints from GitHub Releases."""

import argparse
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_OWNER = "Yousef-Tarek511"
REPO_NAME = "facial-emotion-recognition-fer2013"
RELEASE_TAG = "v1.0-models"
BASE_URL = f"https://github.com/{REPO_OWNER}/{REPO_NAME}/releases/download/{RELEASE_TAG}"

MODEL_FILES = {
    "mlp": "mlp_baseline_best.pth",
    "custom_cnn": "custom_cnn_baseline_best.pth",
    "mobilenetv2": "mobilenetv2_best.pth",
    "efficientnetb0": "efficientnetb0_best.pth",
    "densenet121": "densenet121_best.7z",
    "resnet50": "resnet50_best.pth",
    "convnext_tiny": "convnext_tiny_best.pth",
    "vgg16": "vgg16_best.pth",
}


def download_file(url: str, dest: Path) -> None:
    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100.0, downloaded * 100.0 / total_size)
            mb_done = downloaded / (1024 ** 2)
            mb_tot = total_size / (1024 ** 2)
            print(f"\r  Downloading {dest.name}: {mb_done:.1f}/{mb_tot:.1f} MB ({pct:.1f}%)", end="", flush=True)
        else:
            mb_done = downloaded / (1024 ** 2)
            print(f"\r  Downloading {dest.name}: {mb_done:.1f} MB", end="", flush=True)

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, tmp_dest, reporthook=_progress)
        tmp_dest.replace(dest)
        print(f"\r  Saved {dest.name} ({dest.stat().st_size / (1024 ** 2):.2f} MB)          ")
    except Exception:
        if tmp_dest.exists():
            tmp_dest.unlink()
        raise


def extract_7z_if_needed(archive_path: Path, models_dir: Path) -> None:
    """Auto-extract densenet121_best.7z so DenseNet121 works out-of-the-box without manual unzipping."""
    extracted_candidates = [
        models_dir / "densenet121_best.pth",
        models_dir / "densenet121_best" / "densenet121_best.pth",
    ]
    if any(p.is_file() for p in extracted_candidates):
        print("  [Skip] densenet121_best.pth already extracted.")
        return

    # 1. Try pure-Python py7zr (installed via requirements.txt)
    try:
        import py7zr  # type: ignore

        print(f"  Extracting {archive_path.name} via py7zr...")
        with py7zr.SevenZipFile(archive_path, mode="r") as zf:
            zf.extractall(path=models_dir)
        print("  [OK] Extracted densenet121_best.pth")
        return
    except ImportError:
        pass

    # 2. Fallback to system 7z CLI if available
    seven_z = shutil.which("7z") or shutil.which("7zz")
    if seven_z:
        print(f"  Extracting {archive_path.name} via 7z...")
        res = subprocess.run([seven_z, "x", str(archive_path), f"-o{models_dir}", "-y"], capture_output=True)
        if res.returncode == 0:
            print("  [OK] Extracted densenet121_best.pth")
            return

    print(
        f"  [Note] {archive_path.name} downloaded. Install 'py7zr' (pip install py7zr) or extract manually with 7-Zip into models/."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Download FER2013Plus model checkpoints from GitHub Releases.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_FILES.keys()),
        default=list(MODEL_FILES.keys()),
        help="Model keys to download (default: all released models).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download checkpoints even if they already exist locally.",
    )
    args = parser.parse_args()

    models_dir = Path(__file__).resolve().parent
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"Release source: https://github.com/{REPO_OWNER}/{REPO_NAME}/releases/tag/{RELEASE_TAG}")
    failed = []
    for key in args.models:
        filename = MODEL_FILES[key]
        dest = models_dir / filename
        if dest.exists() and not args.force:
            print(f"  [Skip] {filename} already exists ({dest.stat().st_size / (1024 ** 2):.2f} MB)")
            if dest.suffix == ".7z":
                extract_7z_if_needed(dest, models_dir)
            continue
        url = f"{BASE_URL}/{filename}"
        try:
            download_file(url, dest)
            if dest.suffix == ".7z":
                extract_7z_if_needed(dest, models_dir)
        except urllib.error.HTTPError as exc:
            print(f"\n  [Error] Failed to download {filename} (HTTP {exc.code}): {url}")
            failed.append(filename)
        except urllib.error.URLError as exc:
            print(f"\n  [Error] Network error downloading {filename}: {exc.reason}")
            failed.append(filename)

    if failed:
        print("\nSome checkpoints could not be downloaded:", ", ".join(failed))
        print(f"Verify that release '{RELEASE_TAG}' exists and has these files attached.")
        return 1

    print("\nAll requested checkpoints are ready in models/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
