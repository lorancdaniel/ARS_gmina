#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

echo "[1/5] Instalacja pakietow systemowych (Python, FFmpeg, CUDA)..."
sudo pacman -Syu --needed \
  python \
  python-pip \
  python-virtualenv \
  ffmpeg \
  cuda \
  cudnn

echo "[2/5] Sprawdzenie GPU..."
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
else
  echo "UWAGA: nvidia-smi nie znaleziono. Sprawdz sterowniki NVIDIA."
fi

echo "[3/5] Tworzenie virtualenv..."
python -m venv .venv
source .venv/bin/activate

echo "[4/5] Instalacja zaleznosci Python..."
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-linux.txt

echo "[5/5] Gotowe."
echo
echo "Uruchom WebUI:"
echo "  source .venv/bin/activate"
echo "  ./scripts/run_linux_webui.sh"
