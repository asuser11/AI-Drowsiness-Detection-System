#!/usr/bin/env bash
# Lean Edge Installer for Raspberry Pi (ARM64), NVIDIA Jetson, or Automotive Linux Gateways
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/3] Creating Python virtual environment (.venv-edge)..."
python3 -m venv .venv-edge
source .venv-edge/bin/activate
pip install --upgrade pip

echo "[2/3] Installing lean headless CV + edge inference dependencies..."
pip install \
  "numpy>=1.26.0" \
  "opencv-python-headless>=4.9.0" \
  "mediapipe>=0.10.14" \
  "onnxruntime>=1.18.0" \
  "fastapi>=0.115.0" \
  "uvicorn>=0.30.0"

# Install lightweight tflite-runtime on Linux ARM/x86 when wheel is published
pip install "tflite-runtime>=2.14.0" || echo "[WARN] tflite-runtime wheel unavailable for this arch; ONNX/Geometry or full TF supported."

echo "[3/3] Verifying edge runtime unit tests..."
python3 -m unittest discover -s tests -v

echo ""
echo "[READY] Edge environment verified!"
echo "Launch headless simulation test:"
echo "  source .venv-edge/bin/activate && python3 src/drowsiness_detector.py --simulate microsleep_episode --json"
echo "Launch FastAPI DMS cockpit UI:"
echo "  source .venv-edge/bin/activate && python3 src/drowsiness_detector.py --serve --port 8000"
