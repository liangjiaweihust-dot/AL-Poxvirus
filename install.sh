#!/usr/bin/env bash
# Compound Active Learning (UA-OST) installer
set -euo pipefail

ENV_NAME="${CAL_ENV:-compound_al}"
PYTHON="${PYTHON_VERSION:-3.10}"

if ! command -v conda &>/dev/null; then
  echo "ERROR: conda required. Install Miniconda first."
  exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda activate "$ENV_NAME"
else
  conda create -n "$ENV_NAME" "python=${PYTHON}" -y
  conda activate "$ENV_NAME"
fi

pip install -r requirements.txt
pip install -e ".[dev]" 2>/dev/null || pip install -e .

echo ""
echo "Done. Activate: conda activate ${ENV_NAME}"
echo ""
echo "=== Recommended: download models + write config (one command) ==="
echo "  bash scripts/setup_models.sh"
echo ""
echo "Then verify:"
echo "  bash scripts/verify_models.sh"
echo ""
echo "Quick test:"
echo "  python main.py cold-start --help"
echo "  python main.py cold-start -param config/active_config.json ..."
