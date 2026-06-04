#!/usr/bin/env bash
# Download ChemBERTa pretrained weights into vendor/ (offline-friendly after first run).
#
# HuggingFace: https://huggingface.co/DeepChem/ChemBERTa-77M-MLM
# China mirror: export HF_ENDPOINT=https://hf-mirror.com
#
# Usage:
#   bash scripts/download_chemberta.sh
#   bash scripts/download_chemberta.sh --dest vendor/chemberta/DeepChem-ChemBERTa-77M-MLM
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HF_ID="${CHEMBERTA_HF_ID:-DeepChem/ChemBERTa-77M-MLM}"
DEST="${CHEMBERTA_VENDOR:-$ROOT/vendor/chemberta/DeepChem-ChemBERTa-77M-MLM}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest) DEST="$2"; shift 2 ;;
    --hf-id) HF_ID="$2"; shift 2 ;;
    -h|--help)
      grep '^#' "$0" | head -12
      exit 0
      ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

mkdir -p "$(dirname "$DEST")"

if [[ -f "$DEST/config.json" && -f "$DEST/pytorch_model.bin" || -f "$DEST/model.safetensors" ]]; then
  echo "OK ChemBERTa already present: $DEST"
  exit 0
fi

echo "==> Downloading ChemBERTa: $HF_ID"
echo "    -> $DEST"
if [[ -n "${HF_ENDPOINT:-}" ]]; then
  echo "    (HF_ENDPOINT=$HF_ENDPOINT)"
fi

python3 <<PY
import os
from transformers import AutoModel, AutoTokenizer

hf_id = ${HF_ID@Q}
dest = ${DEST@Q}
os.makedirs(dest, exist_ok=True)
print(f"Fetching {hf_id} …")
tok = AutoTokenizer.from_pretrained(hf_id)
model = AutoModel.from_pretrained(hf_id)
tok.save_pretrained(dest)
model.save_pretrained(dest)
print(f"Saved ChemBERTa to {dest}")
PY

echo "Done. Use in config:"
echo '  "chemberta_model_name": "'"$DEST"'"'
