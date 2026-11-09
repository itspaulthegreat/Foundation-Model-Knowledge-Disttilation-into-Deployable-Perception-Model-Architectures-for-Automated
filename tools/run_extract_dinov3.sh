#!/usr/bin/env bash
# Runner for offline DINOv3 ViT feature extraction.
#
# USAGE (with the py3.10 EXTRACTION env activated, NOT the FlashOcc py3.8 env):
#   bash tools/run_extract_dinov3.sh 20      # smoke test: first 20 samples
#   bash tools/run_extract_dinov3.sh         # full run (all train samples)
#   PKL=data/nuscenes/bevdetv2-nuscenes_infos_val.pkl bash tools/run_extract_dinov3.sh
#
# Exists so you never have to paste a long one-line command (avoids the
# terminal line-wrap / paste-newline problem).
set -euo pipefail

# --- go to repo root (this script lives in <repo>/tools) --------------------
cd "$(cd "$(dirname "$0")/.." && pwd)"

# --- guard: must be the modern env (py>=3.9), else DINOv3 won't load --------
python -c "import sys; assert sys.version_info[:2] >= (3, 9), \
  'WRONG ENV: activate the py3.10 extraction venv first (source .../dinov3_extract/.venv/bin/activate)'"

# --- configurable via env vars, with sane defaults --------------------------
PKL="${PKL:-data/nuscenes/bevdetv2-nuscenes_infos_train.pkl}"
SNAPSHOT="${SNAPSHOT:-dinov3_vitl16_snapshot}"
OUT_ROOT="${OUT_ROOT:-dinov3_vit_features}"
DATA_ROOT="${DATA_ROOT:-.}"

# --- optional first arg = --limit N (smoke test) ----------------------------
LIMIT_ARGS=()
if [ "${1:-}" != "" ]; then
  LIMIT_ARGS=(--limit "$1")
fi

# --- optional DEVICE env var (e.g. DEVICE=cpu for a login-node smoke test) ---
DEVICE_ARGS=()
if [ "${DEVICE:-}" != "" ]; then
  DEVICE_ARGS=(--device "$DEVICE")
fi

echo "[run] pkl=$PKL snapshot=$SNAPSHOT out=$OUT_ROOT data_root=$DATA_ROOT device=${DEVICE:-auto} ${LIMIT_ARGS[*]:-}"
python tools/extract_dinov3_vit_features.py \
  --pkl "$PKL" \
  --snapshot "$SNAPSHOT" \
  --out-root "$OUT_ROOT" \
  --data-root "$DATA_ROOT" \
  "${DEVICE_ARGS[@]}" \
  "${LIMIT_ARGS[@]}"
