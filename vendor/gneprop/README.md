# GNEprop pretrained weights (bundled)

| Item | Value |
|------|--------|
| Release ID | **`20250801-182534`** |
| Lab source | `/data/soft/gneprop/models/20250801-182534` |
| Local path (after setup) | `vendor/gneprop/models/20250801-182534/` |
| Config key | `gneprop.supervised_release_root` |
| Default fold | `gneprop.supervised_pretrain_fold` = **0** |
| Checkpoint example | `fold_0/version_0/checkpoints/epoch=26-step=999.ckpt` |
| Size | ~3.5 GB (20 folds) |

## Install

```bash
# From lab share (recommended on HPC):
GNEPROP_SOURCE=/data/soft/gneprop/models/20250801-182534 bash scripts/copy_gneprop_pretrained.sh

# Or full one-shot with ChemBERTa:
GNEPROP_SOURCE=/data/soft/gneprop/models/20250801-182534 bash scripts/setup_models.sh
```

## GNEprop **code** (separate from weights)

Triple mode also needs the GNEprop Python package:

| Item | Value |
|------|--------|
| Config key | `gneprop.gneprop_root` |
| Typical path | `/data/soft/gneprop` |
| Conda env | `gneprop` (`gneprop.conda_env`) |

Set in `config/active_config.json` or `export GNEPROP_ROOT=...` before running.

## Git

Weights are gitignored. Use `scripts/setup_models.sh` after clone.
