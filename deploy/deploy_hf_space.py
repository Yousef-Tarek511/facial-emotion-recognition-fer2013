"""One-command deployer to push this FastAPI + 8-Model Web UI to a Hugging Face Docker Space.

Prerequisites (one-time):
  1. Create a free account at https://huggingface.co
  2. Create a new Space at https://huggingface.co/new-space:
       - SDK: Docker -> Blank
       - Hardware: CPU basic (2 vCPU, 16 GB RAM, FREE)
  3. Create a Write access token at https://huggingface.co/settings/tokens

Run:
  python deploy/deploy_hf_space.py --repo-id YOUR_HF_USERNAME/YOUR_SPACE_NAME
"""

import argparse
import getpass
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def copy_space_bundle(stage_dir: Path) -> None:
    """Copy only the minimal files required for the Hugging Face Docker Space."""
    shutil.copy2(ROOT_DIR / "Dockerfile", stage_dir / "Dockerfile")
    shutil.copy2(ROOT_DIR / ".dockerignore", stage_dir / ".dockerignore")
    shutil.copy2(ROOT_DIR / "deploy" / "hf_space_README.md", stage_dir / "README.md")

    # Copy api/ (pure text files only — YuNet .onnx is fetched during Docker build to avoid HF git-lfs push hooks)
    shutil.copytree(
        ROOT_DIR / "api",
        stage_dir / "api",
        ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", "*.onnx", "assets",
            "quantize_export.py", "realtime_webcam.py", "run_demo.py",
        ),
    )

    # Copy models/download_models.py (checkpoints are downloaded from GitHub Release during Docker build)
    models_stage = stage_dir / "models"
    models_stage.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT_DIR / "models" / "download_models.py", models_stage / "download_models.py")


def main() -> int:
    parser = argparse.ArgumentParser(description="Deploy FER2013Plus FastAPI + Web UI to Hugging Face Spaces.")
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target HF Space repo id, e.g. YousefTarek/fer2013plus-emotion-recognition",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN"),
        help="Hugging Face Write token (or set HF_TOKEN env var; prompts securely if omitted).",
    )
    args = parser.parse_args()

    repo_id = args.repo_id.strip().strip("/")
    if "/" not in repo_id:
        raise SystemExit("Error: --repo-id must be in the format USERNAME/SPACE_NAME")

    token = args.token or getpass.getpass("Enter your Hugging Face Write token (hf_...): ").strip()
    if not token:
        raise SystemExit("Error: Hugging Face token is required.")

    hf_user = repo_id.split("/")[0]
    remote_url = f"https://{hf_user}:{token}@huggingface.co/spaces/{repo_id}"

    with tempfile.TemporaryDirectory(prefix="hf_space_deploy_") as tmp:
        stage_dir = Path(tmp)
        print(f"[HF Deploy] Staging Space bundle for {repo_id} ...")
        copy_space_bundle(stage_dir)

        files = sorted(str(p.relative_to(stage_dir)) for p in stage_dir.rglob("*") if p.is_file())
        print("[HF Deploy] Files to push:")
        for f in files:
            print(f"  - {f}")

        def run_git(*cmd: str) -> None:
            res = subprocess.run(["git", *cmd], cwd=str(stage_dir), capture_output=True, text=True)
            if res.returncode != 0:
                safe_err = res.stderr.replace(token, "***")
                raise RuntimeError(f"git {' '.join(cmd)} failed:\n{safe_err}")

        run_git("init", "-b", "main")
        run_git("config", "user.name", "FER2013Plus Deploy")
        run_git("config", "user.email", "deploy@users.noreply.huggingface.co")
        run_git("add", ".")
        run_git("commit", "-m", "Deploy FER2013Plus 8-model FastAPI + Web UI")
        print(f"[HF Deploy] Pushing to https://huggingface.co/spaces/{repo_id} ...")
        run_git("push", "--force", remote_url, "main")

    space_slug = repo_id.lower().replace("/", "-").replace("_", "-")
    print("\n[HF Deploy] Push complete!")
    print(f"  Build logs : https://huggingface.co/spaces/{repo_id}")
    print(f"  Live App   : https://{space_slug}.hf.space/")
    print(f"  Swagger UI : https://{space_slug}.hf.space/docs")
    print("\nNote: Initial Docker build takes ~2-3 minutes while downloading all 8 checkpoints from GitHub Releases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
