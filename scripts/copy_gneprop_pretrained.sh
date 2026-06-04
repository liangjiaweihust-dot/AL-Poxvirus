#!/usr/bin/env bash
# Copy GNEprop supervised pretrain release into vendor/gneprop/models/
#
# Same release used by iterative_al/run_dual_cb_gneprop_al.sh:
#   GNEPROP_SUPERVISED_RELEASE_ROOT=/data/soft/gneprop/models/20250801-182534
#
# Usage:
#   bash scripts/copy_gneprop_pretrained.sh
#   bash scripts/copy_gneprop_pretrained.sh --source /data/soft/gneprop/models/20250801-182534
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RELEASE="20250801-182534"
SOURCE="${GNEPROP_SOURCE:-/data/soft/gneprop/models/${RELEASE}}"
DEST="$ROOT/vendor/gneprop/models/${RELEASE}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source) SOURCE="$2"; shift 2 ;;
    -h|--help)
      grep '^#' "$0" | head -15
      exit 0
      ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

if [[ ! -d "$SOURCE" ]]; then
  echo "ERROR: source not found: $SOURCE"
  echo "Set GNEPROP_SOURCE or pass --source to an existing release tree."
  exit 1
fi

mkdir -p "$(dirname "$DEST")"
if [[ -d "$DEST" ]] && [[ -n "$(find "$DEST" -name '*.ckpt' 2>/dev/null | head -1)" ]]; then
  echo "OK GNEprop release already present: $DEST"
  exit 0
fi

echo "==> Copying GNEprop pretrained release"
echo "    from $SOURCE"
echo "    to   $DEST"
rsync -a --info=progress2 "$SOURCE/" "$DEST/"

NCKPT="$(find "$DEST" -name '*.ckpt' 2>/dev/null | wc -l)"
echo ""
echo "Done. ${NCKPT} checkpoint(s) under $DEST"
echo "Default fold for init: fold_0 (see vendor/gneprop/README.md)"
