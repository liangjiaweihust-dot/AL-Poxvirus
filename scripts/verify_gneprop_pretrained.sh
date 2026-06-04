#!/usr/bin/env bash
# Verify GNEprop pretrained release under vendor/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RELEASE="${GNEPROP_RELEASE:-20250801-182534}"
DEST="$ROOT/vendor/gneprop/models/${RELEASE}"

if [[ ! -d "$DEST" ]]; then
  echo "MISSING: $DEST"
  echo "Run: bash scripts/copy_gneprop_pretrained.sh"
  exit 1
fi

NCKPT="$(find "$DEST" -name '*.ckpt' 2>/dev/null | wc -l)"
if [[ "$NCKPT" -lt 1 ]]; then
  echo "MISSING: no .ckpt under $DEST"
  exit 1
fi

FOLD0="$DEST/fold_0/version_0/checkpoints"
if [[ ! -d "$FOLD0" ]]; then
  echo "WARN: default fold_0 checkpoints not found (found $NCKPT ckpt elsewhere)"
else
  echo "OK fold_0: $(ls "$FOLD0" | head -1)"
fi

echo "OK GNEprop release $RELEASE ($NCKPT checkpoints)"
