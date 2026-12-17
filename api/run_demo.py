"""One-command launcher for the full FER2013Plus Bonus Demo.

Starts in a single command:
  1. FastAPI inference server + Interactive Web Front End (http://127.0.0.1:8000/)
  2. Automatically opens the Web Front End in your browser once all models load
  3. Launches the Real-Time OpenCV Webcam Client connected to FastAPI
     (press [q] in the webcam window to close it while keeping FastAPI/Web UI live;
      press Ctrl+C in the terminal to stop the server cleanly).

Usage:
  python api/run_demo.py
  python api/run_demo.py --model mobilenetv2
  python api/run_demo.py --no-webcam
"""

import argparse
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
HOST = "127.0.0.1"
PORT = 8000
BASE_URL = f"http://{HOST}:{PORT}"


def wait_for_server(timeout_s: float = 60.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = requests.get(f"{BASE_URL}/health", timeout=1.5)
            if r.ok:
                data = r.json()
                if data.get("models_count", 0) > 0:
                    return data
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"FastAPI server did not become ready at {BASE_URL} within {timeout_s:.0f}s.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch FastAPI + Web Front End + Real-Time Webcam in one command.")
    parser.add_argument("--model", default="convnext_tiny", help="Initial webcam model (default: convnext_tiny).")
    parser.add_argument("--no-webcam", action="store_true", help="Start only FastAPI + Web Front End (skip OpenCV webcam).")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser tab.")
    parser.add_argument("--check-only", action="store_true", help="Verify startup then exit cleanly (for automated tests).")
    args = parser.parse_args()

    print(f"[Demo] Starting FastAPI + Web Front End at {BASE_URL} ...")
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.app:app", "--host", HOST, "--port", str(PORT)],
        cwd=str(ROOT_DIR),
    )

    try:
        health = wait_for_server(timeout_s=60.0)
        print(
            f"[Demo] Ready! {health['models_count']} models loaded on {health['device'].upper()} "
            f"| Face detector: {health.get('face_detector', 'unknown')}"
        )
        print(f"[Demo] Web Front End : {BASE_URL}/")
        print(f"[Demo] Swagger UI    : {BASE_URL}/docs")

        if args.check_only:
            print("[Demo] --check-only succeeded. Shutting down server...")
            return 0

        if not args.no_browser:
            webbrowser.open(f"{BASE_URL}/")

        if not args.no_webcam:
            print(f"[Demo] Launching Real-Time Webcam client (model={args.model}, connected to FastAPI)...")
            print("[Demo] Tip: Press [1-6] in webcam window to switch models, [q] to close webcam.")
            webcam_cmd = [
                sys.executable,
                str(ROOT_DIR / "api" / "realtime_webcam.py"),
                "--api",
                BASE_URL,
                "--model",
                args.model,
            ]
            subprocess.run(webcam_cmd, cwd=str(ROOT_DIR))
            print("\n[Demo] Webcam closed (camera is now free for the Web UI too).")

        print(f"[Demo] FastAPI & Web UI are still running at {BASE_URL}/ — press Ctrl+C to stop.")
        server.wait()
    except KeyboardInterrupt:
        print("\n[Demo] Stopping FastAPI server...")
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
        print("[Demo] Stopped cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
