#!/usr/bin/env bash
set -euo pipefail
cd /app
export PYTHONPATH="/app:/app/third_party/Matcha-TTS${PYTHONPATH:+:${PYTHONPATH}}"
exec /opt/conda/envs/cosyvoice/bin/python -u webui_blue.py \
  --port "${BLUE_PORT:-50001}" \
  --backend_url "${BACKEND_URL:-http://backend:50000}" \
  --model_dir "${MODEL_DIR:-pretrained_models/CosyVoice2-0.5B}" \
  --indic_model_dir "${INDIC_MODEL_DIR:-pretrained_models/dhee-pravega-tts}"
