#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if [[ ! -d ".venv" ]]; then
  echo "Brak .venv. Najpierw uruchom ./scripts/setup_cachyos.sh"
  exit 1
fi

source .venv/bin/activate

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8787}"
MODEL="${MODEL:-large-v3-turbo}"

echo "Start WebUI: http://${HOST}:${PORT}"
echo "Model domyslny: ${MODEL}"

exec python web_app.py --host "${HOST}" --port "${PORT}" --model "${MODEL}"
