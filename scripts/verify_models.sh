#!/usr/bin/env bash
# Verify ChemBERTa + GNEprop pretrained assets before triple-model training.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MISSING=0

echo "=== Compound AL model check ==="

# ChemBERTa
CHEMBERTA="${CHEMBERTA_VENDOR:-$ROOT/vendor/chemberta/DeepChem-ChemBERTa-77M-MLM}"
if [[ -f "$CHEMBERTA/config.json" ]]; then
  echo "OK ChemBERTa vendor: $CHEMBERTA"
else
  echo "MISSING ChemBERTa vendor snapshot: $CHEMBERTA"
  echo "  Run: bash scripts/download_chemberta.sh"
  echo "  Or first run will auto-download from HuggingFace (needs network)."
  MISSING=1
fi

# GNEprop weights
if bash "$ROOT/scripts/verify_gneprop_pretrained.sh" 2>/dev/null; then
  :
else
  echo "MISSING GNEprop release under vendor/gneprop/models/20250801-182534"
  echo "  Run: bash scripts/copy_gneprop_pretrained.sh --source /path/to/20250801-182534"
  MISSING=1
fi

# GNEprop code + conda (warn only)
GNEPROP_ROOT="${GNEPROP_ROOT:-/data/soft/gneprop}"
GNEPROP_ENV="${GNEPROP_CONDA_ENV:-gneprop}"
if [[ -d "$GNEPROP_ROOT" ]]; then
  echo "OK GNEprop code: $GNEPROP_ROOT"
else
  echo "WARN GNEprop code not found: $GNEPROP_ROOT"
  echo "  Set GNEPROP_ROOT to your GNEprop install (required for triple mode)."
fi
if conda env list 2>/dev/null | awk '{print $1}' | grep -qx "$GNEPROP_ENV"; then
  echo "OK conda env: $GNEPROP_ENV"
else
  echo "WARN conda env '$GNEPROP_ENV' not found (required for triple mode GNEprop subprocess)."
fi

# User config
CFG="$ROOT/config/active_config.json"
if [[ -f "$CFG" ]]; then
  echo "OK active config: $CFG"
else
  echo "INFO no config/active_config.json — run: bash scripts/setup_models.sh"
fi

echo ""
if [[ "$MISSING" == 1 ]]; then
  echo "Some pretrained weights missing. Triple cold-start/iterate may fail until fixed."
  exit 1
fi
echo "Pretrained weights OK. Triple mode (--mode triple, default) can run if GPU + gneprop env are ready."
