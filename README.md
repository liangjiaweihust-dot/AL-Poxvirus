# Compound Active Learning (UA-OST)

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

**Uncertainty-Aware Ordinal Self-Training (UA-OST)** for iterative compound screening.

Design principle: **one command = one step**. You run cold-start or a single AL iteration, assay compounds in the lab, merge results, and repeat — **not** an unattended multi-iteration loop.

**Default mode: triple-model** — ChemBERTa + GNEprop + RF (same protocol as `iterative_al/run_dual_cb_gneprop_al.sh`). Use `--mode chemberta` for ChemBERTa-only.

- **Phase 0 (cold-start):** pick **`N` compounds** via tri-modal fused geometry (ChemBERTa + RF + GNEprop) or ChemBERTa-only
- **Each iteration:** train ChemBERTa → GNEprop fine-tune → RF → advanced portfolio selection → **`K` compounds**
- **Merge:** add assayed activities back to training set and shrink the pool
- **Outputs:** selected CSV, remaining pool, `next_params.json`, `training_params.json`, `sampling_params.json`, model checkpoint

---

## Table of contents

- [Quick start (install → models → train)](#quick-start-install--models--train)
- [Model setup reference](#model-setup-reference)
- [Requirements](#requirements)
- [Installation](#installation)
- [Input format](#input-format)
- [Workflow](#workflow)
- [Commands](#commands)
- [Configuration](#configuration)
- [Outputs](#outputs)
- [Model](#model)
- [Tests](#tests)
- [Citation](#citation)

---

## Requirements

| Item | Notes |
|------|--------|
| Linux / macOS | GPU recommended |
| Conda + Python 3.10 | |
| ChemBERTa env | `compound_al` (this package) |
| **GNEprop env** | separate `gneprop` conda env + `/data/soft/gneprop` code |
| ~2 GB disk | + ChemBERTa (~300 MB) + GNEprop vendor (~3.5 GB optional) |
| CUDA GPU | Strongly recommended |

---

## Quick start (install → models → train)

**Yes — default is triple-model** (ChemBERTa + GNEprop + RF). After setup you can cold-start and iterate.

```bash
git clone https://github.com/YOUR_GITHUB_USER/compound_active_learning.git
cd compound_active_learning

# 1) Python env
bash install.sh
conda activate compound_al

# 2) Download pretrained weights + write config (one command)
bash scripts/setup_models.sh
# Lab machine with GNEprop share:
#   GNEPROP_SOURCE=/data/soft/gneprop/models/20250801-182534 bash scripts/setup_models.sh

# 3) Verify
bash scripts/verify_models.sh

# 4) Cold start (uses config/active_config.json automatically if -param omitted)
python main.py cold-start \
  --pool examples/tiny_library.csv \
  --out-to-assay outputs/to_assay_0.csv \
  --out-pool outputs/pool_1.csv \
  --cold-start-size 10
```

After lab assay → label `Inhibition Rate` → `train_1.csv`, then:

```bash
python main.py iterate \
  --train outputs/train_1.csv \
  --pool outputs/pool_1.csv \
  --out-to-assay outputs/to_assay_1.csv \
  --out-pool outputs/pool_2.csv \
  --batch-size 5 \
  --iteration 1
```

ChemBERTa-only (no GNEprop env): `python main.py --mode chemberta ...`

---

## Model setup reference

All pretrained assets live under `vendor/` (gitignored). **`bash scripts/setup_models.sh`** downloads ChemBERTa, copies GNEprop, and writes **`config/active_config.json`**.

| Model | Download | Local directory | Config field | File names |
|-------|----------|-----------------|--------------|------------|
| **ChemBERTa** | [HuggingFace: DeepChem/ChemBERTa-77M-MLM](https://huggingface.co/DeepChem/ChemBERTa-77M-MLM) (~300 MB) | `vendor/chemberta/DeepChem-ChemBERTa-77M-MLM/` | `model.chemberta_model_name` | `config.json`, `tokenizer.json`, `pytorch_model.bin` or `model.safetensors` |
| **GNEprop pretrain** | Lab release tree **`20250801-182534`** (~3.5 GB); copy via script | `vendor/gneprop/models/20250801-182534/` | `gneprop.supervised_release_root` | `fold_0/.../checkpoints/*.ckpt` … `fold_19/` (default fold **0**) |
| **GNEprop code** | Separate install (not in this repo) | e.g. `/data/soft/gneprop` | `gneprop.gneprop_root` | Python package + conda env **`gneprop`** |
| **RF** | No download | — | — | Built-in RDKit Morgan fingerprints |

### One-command scripts

| Script | Purpose |
|--------|---------|
| `bash scripts/setup_models.sh` | ChemBERTa download + GNEprop copy + `config/active_config.json` |
| `bash scripts/download_chemberta.sh` | ChemBERTa only |
| `bash scripts/copy_gneprop_pretrained.sh` | GNEprop weights only |
| `bash scripts/verify_models.sh` | Check all paths before training |
| `source config/local_paths.env` | Export `GNEPROP_*` / `CHEMBERTA_VENDOR` env vars |

### China / offline

```bash
# HuggingFace mirror (ChemBERTa)
export HF_ENDPOINT=https://hf-mirror.com
bash scripts/download_chemberta.sh

# GNEprop from lab path
GNEPROP_SOURCE=/path/to/20250801-182534 bash scripts/setup_models.sh
```

### Generated config

After `setup_models.sh`:

- **`config/active_config.json`** — pass to `-param` (auto-used if omitted)
- **`config/local_paths.env`** — `source` for shell exports

Example `model` / `gneprop` section:

```json
{
  "model": {
    "chemberta_model_name": "/path/to/compound_active_learning/vendor/chemberta/DeepChem-ChemBERTa-77M-MLM"
  },
  "gneprop": {
    "gneprop_root": "/data/soft/gneprop",
    "conda_env": "gneprop",
    "supervised_release_root": "/path/to/vendor/gneprop/models/20250801-182534",
    "supervised_pretrain_fold": 0
  },
  "triple": { "enabled": true }
}
```

**Iteration checkpoints** (your fine-tuned models) save to `outputs/iter_N/model_iter_N.pth`; iteration ≥ 2 loads the previous `.pth` automatically.

---

## Installation

```bash
git clone https://github.com/YOUR_GITHUB_USER/compound_active_learning.git
cd compound_active_learning
bash install.sh
conda activate compound_al
```

Manual:

```bash
conda create -n compound_al python=3.10 -y
conda activate compound_al
pip install -r requirements.txt
pip install -e .
```

Verify:

```bash
python main.py cold-start --help
python main.py iterate --help
```

---

## Input format

### Full library (cold-start)

| Column | Required |
|--------|----------|
| `Catalog Number` | yes |
| `Smiles` | yes |
| `Inhibition Rate` | no |

### Labeled training set (iterate)

| Column | Required |
|--------|----------|
| `Catalog Number` | yes |
| `Smiles` | yes |
| `Inhibition Rate` | yes (numeric assay value) |

Hit threshold for metrics: **Inhibition Rate > 100** (used in YC-AL yield field).

### Pool (iterate)

Unlabeled compounds still available for selection: `Catalog Number`, `Smiles` only.

Example: [examples/tiny_library.csv](examples/tiny_library.csv)

---

## Workflow (two CSV files every step)

Always **two explicit outputs**:
- `--out-to-assay` — compounds to send to the lab (N or K)
- `--out-pool` — remaining pool (previous pool minus selected)

```
pool_0.csv (all unlabeled)
    │
    ├─ cold-start  →  to_assay_0.csv (N)     +  pool_1.csv
    │       ↓ lab assay, label Inhibition Rate
    │       → train_1.csv
    │
    ├─ iterate     →  to_assay_1.csv (K)     +  pool_2.csv
    │       ↓ merge assayed into train
    │       → train_2.csv + pool_2.csv
    │
    └─ iterate again (loads model_iter_1.pth) … stop when you want
```

---

## Commands

### 1. Cold start

Input: one **pool** CSV (all compounds, unlabeled).  
Output: **two** CSV files.

```bash
python main.py cold-start \
  --pool data/pool_0.csv \
  --out-to-assay outputs/to_assay_0.csv \
  --out-pool outputs/pool_1.csv \
  --cold-start-size 90
```

Default `--mode triple` runs tri-modal cold start (needs GNEprop conda env). ChemBERTa-only:

```bash
python main.py --mode chemberta cold-start ...
```

| Argument | Meaning |
|----------|---------|
| `--pool` | Full unlabeled library |
| `--out-to-assay` | **N** compounds to assay (you choose N) |
| `--out-pool` | Pool with those N removed |
| `--cold-start-size` | N (any integer ≥ 1) |

After lab: fill `Inhibition Rate` in `to_assay_0.csv` → save as `train_1.csv`.

---

### 2. One iteration (train + select)

Input: **`--train`** (labeled) + **`--pool`** (unlabeled).  
Output: **`--out-to-assay`** (K to lab) + **`--out-pool`** (pool − K).

Training **continues from the previous checkpoint** (`outputs/iter_{N-1}/model_iter_{N-1}.pth`) when `--iteration > 1`.

```bash
python main.py iterate \
  --train outputs/train_1.csv \
  --pool outputs/pool_1.csv \
  --out-to-assay outputs/to_assay_1.csv \
  --out-pool outputs/pool_2.csv \
  --batch-size 75 \
  --iteration 1 \
  --output-dir outputs
```

Triple mode (default): ChemBERTa train + GNEprop subprocess + RF + portfolio selection. Artifacts under `outputs/iter_N/gneprop_*`.

ChemBERTa-only: `python main.py --mode chemberta iterate ...`

Iteration 2 (auto-loads `outputs/iter_1/model_iter_1.pth`):

```bash
python main.py iterate \
  --train outputs/train_2.csv \
  --pool outputs/pool_2.csv \
  --out-to-assay outputs/to_assay_2.csv \
  --out-pool outputs/pool_3.csv \
  --batch-size 50 \
  --iteration 2
```

Override checkpoint manually: `--checkpoint outputs/iter_1/model_iter_1.pth`

---

### 3. Merge (after lab)

```bash
python main.py merge \
  --train outputs/train_1.csv \
  --pool outputs/pool_2.csv \
  --validated outputs/to_assay_1_assayed.csv \
  --out-train outputs/train_2.csv \
  --out-pool outputs/pool_2_after_merge.csv
```

Then run `iterate` with `--train outputs/train_2.csv` and the updated pool.

---

## Old vs new CLI (do not use `-I` / single `-o`)

| Step | Old (removed) | New |
|------|---------------|-----|
| Cold start input | `-I full_library.csv` | `--pool pool_0.csv` |
| Cold start outputs | one `-o pool.csv` | `--out-to-assay` + `--out-pool` |
| Iterate train | `-I train.csv` | `--train train.csv` |
| Iterate outputs | `-o selected.csv` + auto `*_remaining_pool.csv` | `--out-to-assay` + `--out-pool` |

---

## Configuration

Default parameters: [examples/default_params.json](examples/default_params.json)

Pass via `-param` (cold-start or iterate):

```json
{
  "model": { "chemberta_model_name": "DeepChem/ChemBERTa-77M-MLM" },
  "training": { "num_epochs": 200, "n_splits": 5 },
  "loss": { "temperature": 15.0 },
  "phase": { "phase_i_batch_size": 75 },
  "sampling": { "alpha_phase1": 0.5, "beta_phase1": 0.3 }
}
```

After each `iterate`, read `*_next_params.json` for the suggested config for the next round.

Key sampling knobs (YC-AL):

| Parameter | Meaning |
|-----------|---------|
| `alpha_phase1/2` | Uncertainty weight |
| `beta_phase1/2` | Novelty weight |
| `gamma_phase2` | Yield (activity field) weight |
| `phase_i_batch_size` | Default batch if `--batch-size` not set |

---

## Outputs

### Cold-start (`outputs/phase_0_cold_start/`)

| File | Description |
|------|-------------|
| `train_data.csv` | Compounds to assay first |
| `stage0a_*.csv`, `stage0b_*.csv`, `stage0c_*.csv` | Three selection stages |
| `phase0_params.json` | Stage counts and metadata |

### Each iteration (`outputs/iter_N/`)

| File | Description |
|------|-------------|
| `model_iter_N.pth` | Trained multi-threshold ChemBERTa model |
| `selected_samples.csv` | Same as `-o` output |
| `training_params.json` | Epoch metrics, phase, temperature |
| `sampling_params.json` | YC-AL α, β, γ used |
| `next_params.json` | Config for next iteration |

### User-facing iteration files

| File | Description |
|------|-------------|
| `iterN_selected.csv` | Send to lab |
| `iterN_remaining_pool.csv` | Updated pool for next iteration |
| `iterN_next_params.json` | Pass to `-param` next time |
| `outputs/al_state.json` | Cumulative AL counters |

---

## Model (summary)

| Phase | Triple mode (default) |
|-------|------------------------|
| Cold start | Tri-modal fusion geometry → select N for lab |
| Each iterate | ChemBERTa UA-OST train → GNEprop fine-tune → RF → portfolio selection |
| Checkpoints | `outputs/iter_N/model_iter_N.pth` (ChemBERTa); GNEprop per-round under `iter_N/gneprop_*` |

Details: [Model setup reference](#model-setup-reference), [vendor/chemberta/README.md](vendor/chemberta/README.md), [vendor/gneprop/README.md](vendor/gneprop/README.md).

---

## Tests

```bash
conda activate compound_al
pip install pytest -q
pytest tests/ -v
```

Tests cover **pool subtraction, merge, and state** (no GPU). Full train/predict smoke test requires GPU + ChemBERTa download — run manually on a small pool when ready.

---

## Citation

If you use this software, cite ChemBERTa and describe the UA-OST / YC-AL active learning protocol used in your study.

---

## License

MIT
