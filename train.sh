#!/usr/bin/env bash
# Train the FS5D defect AI model on Linux from every library under data/ (options as train.py, e.g. --folds 4).
# Result: models/<date_time>/ with defect_model.onnx, model.json and report.md. Run ./setup_linux.sh once first.
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Run ./setup_linux.sh first."; exit 1; }
[ -f .venv/gpu.env ] && . .venv/gpu.env
exec .venv/bin/python -I -W ignore train.py "$@"
