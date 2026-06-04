#!/usr/bin/env bash
# One-shot: download ChemBERTa, install GNEprop weights, write config/active_config.json
#
# Usage:
#   bash scripts/setup_models.sh
#   GNEPROP_SOURCE=/data/soft/gneprop/models/20250801-182534 bash scripts/setup_models.sh
#   bash scripts/setup_models.sh --chemberta-only   # skip GNEprop copy
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CHEMBERTA_ONLY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --chemberta-only) CHEMBERTA_ONLY=1; shift ;;
    -h|--help)
      grep '^#' "$0" | head -15
      exit 0
      ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

echo "=========================================="
echo " Compound AL — model setup (triple mode)"
echo "=========================================="
echo ""

echo "[1/3] ChemBERTa pretrained (~300 MB from HuggingFace)"
bash "$ROOT/scripts/download_chemberta.sh"

if [[ "$CHEMBERTA_ONLY" == 0 ]]; then
  echo ""
  echo "[2/3] GNEprop pretrained release 20250801-182534 (~3.5 GB)"
  if [[ -n "${GNEPROP_SOURCE:-}" ]]; then
    bash "$ROOT/scripts/copy_gneprop_pretrained.sh" --source "$GNEPROP_SOURCE"
  elif [[ -d /data/soft/gneprop/models/20250801-182534 ]]; then
    bash "$ROOT/scripts/copy_gneprop_pretrained.sh"
  elif [[ -f "$ROOT/vendor/gneprop/models/20250801-182534/fold_0/version_0/checkpoints/"*.ckpt ]]; then
    echo "OK GNEprop release already in vendor/"
  else
    echo "WARN: GNEprop source not found."
    echo "  Copy from your lab share, then re-run:"
    echo "    GNEPROP_SOURCE=/path/to/20250801-182534 bash scripts/setup_models.sh"
    echo "  Expected layout: fold_0/version_0/checkpoints/*.ckpt (20 folds)"
  fi
else
  echo "[2/3] Skipped GNEprop (--chemberta-only)"
fi

echo ""
echo "[3/3] Write config/active_config.json + config/local_paths.env"
cd "$ROOT"
python3 scripts/generate_user_config.py

echo ""
bash "$ROOT/scripts/verify_models.sh" || true

echo ""
echo "=========================================="
echo " Next steps"
echo "=========================================="
echo "  conda activate compound_al"
echo "  source config/local_paths.env          # optional env exports"
echo "  python main.py cold-start \\"
echo "    --pool examples/tiny_library.csv \\"
echo "    --out-to-assay outputs/to_assay_0.csv \\"
echo "    --out-pool outputs/pool_1.csv \\"
echo "    --cold-start-size 10 \\"
echo "    -param config/active_config.json"
echo ""
echo "Default mode is TRIPLE (ChemBERTa + GNEprop + RF)."
echo "GNEprop also needs: GNEPROP_ROOT code dir + conda env 'gneprop' (see README)."
