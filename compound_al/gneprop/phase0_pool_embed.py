#!/usr/bin/env python3
"""
Pretrained GNEprop graph embeddings for a fixed SMILES pool (Phase 0 tri-modal fusion).

No training — loads ``--novelty-embed-ckpt`` (or env / supervised release resolution
matching ``gneprop_round_train_predict.py``) and runs ``get_representations`` only.

Run via ``gneprop_runner.run_gneprop_phase0_pool_embed`` in the ``gneprop`` conda env.

Input CSV: must include ``SMILES`` or ``Smiles`` and target column ``Activity`` (or
``--target-name``). Output: ``--out-npy`` float64 array (n_rows, emb_dim), row-aligned
with the CSV; invalid SMILES rows are zero vectors.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_POX_ROOT = Path(__file__).resolve().parents[1]
if str(_POX_ROOT) not in sys.path:
    sys.path.insert(0, str(_POX_ROOT))

from compound_al.gneprop.round_train_predict import (  # noqa: E402
    count_gneprop_release_folds,
    resolve_gneprop_release_fold_ckpt,
)


def _resolve_novelty_ckpt(cli: argparse.Namespace) -> str:
    resolved_supervised: str | None = None
    if cli.supervised_pretrain_path and cli.supervised_pretrain_release_root:
        raise SystemExit("Use only one of --supervised-pretrain-path or --supervised-pretrain-release-root")
    if cli.supervised_pretrain_path:
        p = os.path.abspath(cli.supervised_pretrain_path)
        if not os.path.isfile(p):
            raise SystemExit(f"--supervised-pretrain-path is not a file: {p}")
        resolved_supervised = p
    elif cli.supervised_pretrain_release_root:
        root = os.path.abspath(cli.supervised_pretrain_release_root)
        nf = count_gneprop_release_folds(root)
        if nf <= 0:
            raise SystemExit(f"No fold_* dirs under --supervised-pretrain-release-root: {root}")
        fold = cli.supervised_pretrain_fold
        if fold < 0:
            fold = int(cli.seed) % nf
        elif fold >= nf:
            raise SystemExit(f"--supervised-pretrain-fold={fold} out of range (num_folds={nf})")
        resolved_supervised = resolve_gneprop_release_fold_ckpt(root, fold)
        print(f"[GNEprop Phase0 embed] supervised/novelty fallback from release fold_{fold}: {resolved_supervised}", flush=True)

    _nev_cli = (cli.novelty_embed_ckpt or "").strip()
    _nev_env = os.environ.get("GNEPROP_NOVELTY_EMB_CKPT", "").strip()
    novelty_embed_ckpt = _nev_cli or _nev_env or resolved_supervised
    if not novelty_embed_ckpt:
        raise SystemExit(
            "Phase0 GNN embed: set --novelty-embed-ckpt or GNEPROP_NOVELTY_EMB_CKPT, "
            "or --supervised-pretrain-path / --supervised-pretrain-release-root "
            "(same as dual GNEprop rounds)."
        )
    novelty_embed_ckpt = os.path.abspath(novelty_embed_ckpt)
    if not os.path.isfile(novelty_embed_ckpt):
        raise SystemExit(f"Phase0 GNN embed: ckpt not found: {novelty_embed_ckpt}")
    return novelty_embed_ckpt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gneprop-root", type=str, default=os.environ.get("GNEPROP_ROOT", "/data/soft/gneprop"))
    ap.add_argument("--pool-csv", type=str, required=True, help="CSV with SMILES/Smiles + Activity (or --target-name)")
    ap.add_argument("--out-npy", type=str, required=True)
    ap.add_argument("--log-directory", type=str, required=True)
    ap.add_argument("--target-name", type=str, default="Activity")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--predict-num-workers", type=int, default=0)
    ap.add_argument("--novelty-embed-ckpt", type=str, default=None)
    ap.add_argument("--supervised-pretrain-path", type=str, default=None)
    ap.add_argument("--supervised-pretrain-release-root", type=str, default=None)
    ap.add_argument("--supervised-pretrain-fold", type=int, default=-1)
    cli = ap.parse_args()

    root = os.path.abspath(cli.gneprop_root)
    sys.path.insert(0, root)
    os.chdir(root)

    import numpy as np
    import torch
    from pytorch_lightning import seed_everything
    from torch_geometric.loader import DataLoader as PyGDataLoader

    from data import convert_smiles_to_mols, load_dataset_multi_format
    from gneprop_pyg import GNEprop

    seed_everything(cli.seed)
    novelty_embed_ckpt = _resolve_novelty_ckpt(cli)
    os.makedirs(cli.log_directory, exist_ok=True)

    print(f"[GNEprop Phase0 embed] pool={cli.pool_csv} -> {cli.out_npy}", flush=True)
    print(f"[GNEprop Phase0 embed] ckpt={novelty_embed_ckpt}", flush=True)

    pred_ds = load_dataset_multi_format(
        os.path.abspath(cli.pool_csv),
        cluster_name=None,
        fixed_split=False,
        target_name=cli.target_name,
        legacy=True,
    )
    pred_ds.mols = convert_smiles_to_mols(pred_ds.smiles, parallelize=True)
    n_total = len(pred_ds)
    valid_idx = [i for i, m in enumerate(pred_ds.mols) if m is not None]
    invalid_idx = [i for i, m in enumerate(pred_ds.mols) if m is None]
    if invalid_idx:
        print(
            f"[GNEprop Phase0 embed] warning: {len(invalid_idx)}/{n_total} invalid SMILES -> zero embedding",
            flush=True,
        )
    if len(valid_idx) == 0:
        raise RuntimeError("Phase0 GNN embed: all SMILES invalid")

    model_emb = GNEprop.load_from_checkpoint(novelty_embed_ckpt)
    model_emb.eval()
    device = torch.device("cuda" if torch.cuda.is_available() and cli.gpus > 0 else "cpu")
    model_emb = model_emb.to(device)

    pred_ds_valid = torch.utils.data.Subset(pred_ds, valid_idx)
    pred_loader = PyGDataLoader(
        pred_ds_valid,
        batch_size=500,
        num_workers=int(cli.predict_num_workers),
        shuffle=False,
    )

    emb_list = []
    with torch.no_grad():
        for batch in pred_loader:
            batch = batch.to(device)
            o = model_emb.get_representations(batch)
            emb_list.append(o.detach().cpu().numpy())
    emb_valid = np.vstack(emb_list)
    if emb_valid.shape[0] != len(valid_idx):
        raise RuntimeError(
            f"Phase0 GNN embed: got {emb_valid.shape[0]} rows, expected {len(valid_idx)} valid"
        )

    emb_full = np.zeros((n_total, emb_valid.shape[1]), dtype=np.float64)
    emb_full[np.asarray(valid_idx, dtype=int)] = emb_valid.astype(np.float64, copy=False)
    np.save(os.path.abspath(cli.out_npy), emb_full)
    print(
        f"[GNEprop Phase0 embed] wrote {emb_full.shape} -> {os.path.abspath(cli.out_npy)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
