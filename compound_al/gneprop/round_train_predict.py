#!/usr/bin/env python3
"""
Train GNEprop on train CSV (columns: SMILES, Activity) with scaffold split,
then predict positive-class probability for predict CSV. Run in gneprop conda env.

Early stopping: by default monitors the same metric as training (``val_ap`` for binary
classification) with patience from ``--early-stopping-patience`` (default 25, or env
``GNEPROP_EARLY_STOPPING_PATIENCE``). Set patience to ``0`` to disable.

``--max-epochs`` defaults to 100 (env ``GNEPROP_MAX_EPOCHS`` or ``DUAL_GNEPROP_MAX_EPOCHS``); early stop usually ends first.

Class imbalance (binary): by default enables GNEprop ``--auto_loss_weight`` so
``pos_weight = N_neg / N_pos`` after loading the train CSV. Disable with
``--no-auto-loss-weight`` or env ``GNEPROP_NO_AUTO_LOSS_WEIGHT=1``.

Also writes ``emb_train`` / ``emb_pred`` using a **pretrained** GNEprop checkpoint
(``--novelty-embed-ckpt``, ``GNEPROP_NOVELTY_EMB_CKPT``, or the same path as supervised
init). Round **probabilities** use the fine-tuned best checkpoint; graph vectors for
tri-modal novelty use **only** the pretrained weights.

  cd /data/soft/gneprop && conda activate gneprop
  python /path/poxvirus/iterative_al/gneprop_round_train_predict.py \\
    --train-csv ... --predict-csv ... --out-npz ... --log-directory ...
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

_POX_ROOT = Path(__file__).resolve().parents[1]
if str(_POX_ROOT) not in sys.path:
    sys.path.insert(0, str(_POX_ROOT))

from compound_al.gneprop.dual_recipe import (  # noqa: E402
    default_early_stopping_patience_from_env,
    default_max_epochs_from_env,
)


def count_gneprop_release_folds(release_root: str) -> int:
    """Count ``fold_*`` subdirs under a GNEprop release tree (e.g. ``20250801-182534``)."""
    p = Path(release_root).resolve()
    if not p.is_dir():
        return 0
    return sum(1 for d in p.iterdir() if d.is_dir() and d.name.startswith("fold_"))


def resolve_gneprop_release_fold_ckpt(release_root: str, fold: int) -> str:
    """
    Pick the checkpoint with the largest ``epoch=`` in ``fold_{fold}/**/checkpoints/*.ckpt``.
    """
    fold_dir = Path(release_root).resolve() / f"fold_{fold}"
    if not fold_dir.is_dir():
        raise FileNotFoundError(f"Missing fold directory: {fold_dir}")

    ckpts = list(fold_dir.rglob("checkpoints/*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints under {fold_dir}")

    def _epoch_key(path: Path) -> int:
        m = re.search(r"epoch=(\d+)", path.name)
        return int(m.group(1)) if m else -1

    best = max(ckpts, key=_epoch_key)
    return str(best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gneprop-root", type=str, default=os.environ.get("GNEPROP_ROOT", "/data/soft/gneprop"))
    ap.add_argument("--train-csv", type=str, required=True)
    ap.add_argument("--predict-csv", type=str, required=True)
    ap.add_argument("--out-npz", type=str, required=True)
    ap.add_argument("--log-directory", type=str, required=True)
    ap.add_argument("--target-name", type=str, default="Activity")
    ap.add_argument(
        "--max-epochs",
        type=int,
        default=default_max_epochs_from_env(),
        help="Upper bound; EarlyStopping on val_ap usually ends earlier. "
        "Env: GNEPROP_MAX_EPOCHS or DUAL_GNEPROP_MAX_EPOCHS (default 100).",
    )
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--train-batch-size", type=int, default=32)
    ap.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader workers for train/val/test. Use 0 to avoid Boost.Python pickling issues on HPC.",
    )
    ap.add_argument(
        "--predict-num-workers",
        type=int,
        default=0,
        help="DataLoader workers for prediction loader. Use 0 for robustness.",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--supervised-pretrain-path",
        type=str,
        default=None,
        help="Single GNEprop Lightning .ckpt (supervised init before round fine-tuning).",
    )
    ap.add_argument(
        "--supervised-pretrain-release-root",
        type=str,
        default=None,
        help="Release dir with fold_0..fold_N (uses fold = --supervised-pretrain-fold if >=0 else seed %% n_folds).",
    )
    ap.add_argument(
        "--supervised-pretrain-fold",
        type=int,
        default=-1,
        help="Fold index under release root; default -1 selects seed %% num_folds.",
    )
    ap.add_argument("--mp-to-freeze", type=int, default=0, help="Passed to GNEprop after loading supervised ckpt.")
    ap.add_argument(
        "--supervised-no-freeze",
        action="store_true",
        help="Do not pass --freeze_ab_embeddings / --freeze_batchnorm after supervised load.",
    )
    ap.add_argument(
        "--novelty-embed-ckpt",
        type=str,
        default=None,
        help="Pretrained GNEprop .ckpt for graph embeddings (tri-modal novelty; not the round fine-tuned head). "
        "Default: same as supervised pretrain path/release, or env GNEPROP_NOVELTY_EMB_CKPT.",
    )
    ap.add_argument(
        "--early-stopping-patience",
        type=int,
        default=default_early_stopping_patience_from_env(),
        help="EarlyStopping on the same metric as --metric (default val_ap). 0 disables.",
    )
    ap.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=0.0,
        help="Minimum change to qualify as an improvement (e.g. 1e-4 for val_ap).",
    )
    ap.add_argument(
        "--no-auto-loss-weight",
        action="store_true",
        help="Disable GNEprop --auto_loss_weight (BCE pos_weight from class counts).",
    )
    cli = ap.parse_args()
    no_auto_env = os.environ.get("GNEPROP_NO_AUTO_LOSS_WEIGHT", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    use_auto_loss_weight = not (cli.no_auto_loss_weight or no_auto_env)

    root = os.path.abspath(cli.gneprop_root)
    sys.path.insert(0, root)
    os.chdir(root)

    import numpy as np
    import pytorch_lightning as pl
    import torch
    from argparse import ArgumentParser
    from pytorch_lightning import seed_everything
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
    from pytorch_lightning.loggers import TensorBoardLogger
    from torch_geometric.loader import DataLoader as PyGDataLoader

    from data import convert_smiles_to_mols, load_dataset_multi_format
    from gneprop.augmentations import AugmentationFactory
    from gneprop.options import GNEPropTask
    from gneprop.scaffold import scaffold_to_smiles
    from gneprop.utils import get_accelerator
    from gneprop_pyg import (
        GNEprop,
        check_argument_post_data_loading,
        get_loaders,
        load_supervised_pretrained_model_freeze_params,
    )

    seed_everything(cli.seed)

    resolved_supervised: str | None = None
    if cli.supervised_pretrain_path and cli.supervised_pretrain_release_root:
        raise SystemExit("Use only one of --supervised-pretrain-path or --supervised-pretrain-release-root")
    if cli.supervised_pretrain_path:
        resolved_supervised = os.path.abspath(cli.supervised_pretrain_path)
        if not os.path.isfile(resolved_supervised):
            raise SystemExit(f"--supervised-pretrain-path is not a file: {resolved_supervised}")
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
        print(f"[GNEprop] supervised init from release fold_{fold}: {resolved_supervised}", flush=True)

    _nev_cli = (cli.novelty_embed_ckpt or "").strip()
    _nev_env = os.environ.get("GNEPROP_NOVELTY_EMB_CKPT", "").strip()
    novelty_embed_ckpt = _nev_cli or _nev_env or resolved_supervised
    if not novelty_embed_ckpt:
        raise SystemExit(
            "GNEprop: tri-modal novelty requires pretrained graph embeddings. "
            "Set --supervised-pretrain-path / --supervised-pretrain-release-root "
            "or --novelty-embed-ckpt / env GNEPROP_NOVELTY_EMB_CKPT to a frozen .ckpt."
        )
    novelty_embed_ckpt = os.path.abspath(novelty_embed_ckpt)
    if not os.path.isfile(novelty_embed_ckpt):
        raise SystemExit(f"GNEprop: novelty / pretrained ckpt not found: {novelty_embed_ckpt}")

    argv = [
        "prog",
        "--dataset_path",
        cli.train_csv,
        "--target_name",
        cli.target_name,
        "--split_type",
        "scaffold",
        "--lr",
        "4.9379e-05",
        "--hidden_size",
        "500",
        "--depth",
        "5",
        "--num_readout_layers",
        "1",
        "--dropout",
        "0.13",
        "--lr_strategy",
        "warmup_cosine_step",
        "--aggr",
        "mean",
        "--gpus",
        str(cli.gpus),
        "--max_epochs",
        str(cli.max_epochs),
        "--metric",
        "val_ap",
        "--num_workers",
        str(int(cli.num_workers)),
        "--train_batch_size",
        str(cli.train_batch_size),
        "--log_directory",
        os.path.abspath(cli.log_directory),
        "--batch_size",
        "500",
        "--use_early_stopping",
        "--adv",
        "none",
        "--task",
        "binary_classification",
        "--jk",
        "cat",
    ]

    if resolved_supervised:
        argv.extend(["--supervised_pretrain_path", resolved_supervised, "--mp_to_freeze", str(cli.mp_to_freeze)])
        if not cli.supervised_no_freeze:
            argv.extend(["--freeze_ab_embeddings", "--freeze_batchnorm"])

    if use_auto_loss_weight:
        argv.append("--auto_loss_weight")

    # Program-level args (same as gneprop_pyg.py __main__); not included in add_model_specific_args.
    _SPLIT_CHOICES = (
        "random",
        "scaffold",
        "cluster",
        "stratified",
        "scaffold_dgl",
        "scaffold_stratified",
        "fixed",
        "fixed_test_scaffold_rest",
        "fp",
        "fp_scaffold",
        "index_predetermined",
    )
    parser = ArgumentParser()
    parser.add_argument(
        "--split_type",
        default="random",
        const="random",
        nargs="?",
        choices=list(_SPLIT_CHOICES),
    )
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--target_name", type=str, default="Activity")
    parser.add_argument("--num_workers", nargs="?", const=-1, default=1, type=int)
    parser.add_argument("--batch_size", type=int, default=500)
    parser.add_argument("--print_description", action="store_true", default=False)
    parser.add_argument("--cluster_name", type=str, default=None)
    parser.add_argument(
        "--split_sizes",
        nargs=3,
        metavar=("train_size", "validation_size", "test_size"),
        default=None,
        type=float,
    )
    parser.add_argument("--ig_baseline_ratio", type=float, default=0.0)
    parser.add_argument("--augmentation", type=str, default=None)
    parser.add_argument("--static_val_augmentation", type=str, default=None)
    parser.add_argument("--val_multiplier", type=int, default=1)
    parser.add_argument(
        "--augmentation_label",
        default="same",
        const="same",
        nargs="?",
        choices=["same", "zero_augmented"],
    )
    parser.add_argument("--keep_last_batch", action="store_true")
    parser = GNEprop.add_model_specific_args(parser)
    parser = pl.Trainer.add_argparse_args(parser)
    args, _unknown = parser.parse_known_args(argv)
    args.seed = cli.seed
    args.all_seed = cli.seed
    args.deterministic = False

    import pandas as pd
    from rdkit import Chem

    train_csv_effective = cli.train_csv
    train_valid_idx_orig = None
    train_n_total = None
    try:
        _df_train = pd.read_csv(cli.train_csv)
        train_n_total = int(len(_df_train))
        _scol = "SMILES" if "SMILES" in _df_train.columns else ("Smiles" if "Smiles" in _df_train.columns else None)
        if _scol is not None:
            _n0 = len(_df_train)
            _valid = _df_train[_scol].apply(lambda s: Chem.MolFromSmiles(str(s)) is not None)
            train_valid_idx_orig = np.flatnonzero(_valid.values).astype(np.int64)
            _df_train = _df_train[_valid].copy()
            _drop = int(_n0 - len(_df_train))
            if _drop > 0:
                os.makedirs(cli.log_directory, exist_ok=True)
                train_csv_effective = os.path.join(cli.log_directory, "gneprop_train_valid_smiles.csv")
                _df_train.to_csv(train_csv_effective, index=False)
                print(
                    f"[GNEprop] train invalid SMILES dropped={_drop}; effective train rows={len(_df_train)}/{_n0}",
                    flush=True,
                )
            if len(_df_train) <= 0:
                raise RuntimeError("GNEprop: train CSV has no valid SMILES after filtering.")
    except Exception as e:
        raise RuntimeError(f"GNEprop: failed to validate/filter train SMILES from {cli.train_csv}: {e}") from e
    if train_valid_idx_orig is None:
        train_valid_idx_orig = np.arange(int(train_n_total or 0), dtype=np.int64)

    train_data = load_dataset_multi_format(
        train_csv_effective,
        cluster_name=None,
        fixed_split=False,
        target_name=cli.target_name,
        legacy=True,
    )
    train_data.mols = convert_smiles_to_mols(train_data.smiles, parallelize=True)
    train_data.scaffolds = scaffold_to_smiles(train_data.mols, use_indices=True, parallelize=True)

    # Match GNEprop main: imbalance-aware BCE pos_weight = N_neg / N_pos (binary).
    if use_auto_loss_weight:
        y_flat = np.asarray(train_data.y).ravel()
        n_pos = int(np.count_nonzero(y_flat))
        if n_pos == 0 or n_pos == len(y_flat):
            print(
                "[GNEprop] skip auto_loss_weight (train set must contain both classes 0 and 1)",
                flush=True,
            )
            args.auto_loss_weight = False
        else:
            check_argument_post_data_loading(args, train_data)
            print(
                f"[GNEprop] auto_loss_weight: pos_weight={getattr(args, 'pos_weight', 'n/a')!r} "
                f"(single-task BCE; ChemBERTa uses UA-OST multi-threshold — see README)",
                flush=True,
            )

    if args.split_sizes is not None:
        sizes = tuple(args.split_sizes)
    elif len(train_data) < 10000:
        sizes = (0.8, 0.1, 0.1)
    else:
        sizes = (0.9, 0.05, 0.05)

    augmentation = (
        None
        if args.augmentation is None
        else AugmentationFactory.create_augmentation_from_file(args.augmentation)
    )
    static_val_augmentation = (
        None
        if args.static_val_augmentation is None
        else AugmentationFactory.create_augmentation_from_file(args.static_val_augmentation)
    )

    task = GNEPropTask(args.task)

    def _build_loaders(split_type: str):
        return get_loaders(
            train_data,
            split_type=split_type,
            sizes=sizes,
            seed=args.seed,
            train_batch_size=args.train_batch_size,
            print_description=False,
            num_workers=args.num_workers if args.num_workers >= 0 else 4,
            additional_training_data=None,
            balanced_batch_training=args.balanced_batch_training,
            ig_baseline_ratio=args.ig_baseline_ratio,
            augmentation=augmentation,
            augmentation_label=args.augmentation_label,
            task=task,
            drop_last=not args.keep_last_batch,
            static_val_augmentation=static_val_augmentation,
            val_multiplier=args.val_multiplier,
            output_preprocess=args.output_preprocess,
            meta=args.meta,
            meta_test=args.meta_test,
            add_ac=args.add_ac,
            ac_skip=args.ac_skip,
        )

    train_loader, val_loader, test_loader, output_pp_statistics = _build_loaders(args.split_type)
    # Scaffold/cluster splits on small sets can yield an empty val loader; GNEprop needs val metrics for checkpoint.
    if len(val_loader) == 0 and args.split_type != "random":
        train_loader, val_loader, test_loader, output_pp_statistics = _build_loaders("random")
    args.output_pp_statistics = output_pp_statistics

    # GNEprop argparse uses default 0. for mol_features_size → float; torch.nn.Linear needs int dims.
    args.mol_features_size = int(args.mol_features_size)
    # Required by configure_optimizers for lr_strategy warmup_cosine_step (see gneprop_pyg.run_training).
    args.num_train_batches = len(train_loader["train"])

    os.makedirs(args.log_directory, exist_ok=True)
    # ModelCheckpointSkipFirst skips epochs < 10; use standard callback so few-epoch rounds save a checkpoint.
    ckpt_mode = "max" if task in (GNEPropTask.BINARY_CLASSIFICATION,) else "min"
    checkpoint_callback = ModelCheckpoint(
        monitor=args.metric,
        mode=ckpt_mode,
        save_top_k=1,
        save_last=True,
    )
    callbacks = [checkpoint_callback]
    if int(cli.early_stopping_patience) > 0:
        callbacks.append(
            EarlyStopping(
                monitor=args.metric,
                patience=int(cli.early_stopping_patience),
                mode=ckpt_mode,
                min_delta=float(cli.early_stopping_min_delta),
                verbose=True,
            )
        )
        print(
            f"[GNEprop] EarlyStopping monitor={args.metric!r} mode={ckpt_mode} "
            f"patience={int(cli.early_stopping_patience)} min_delta={float(cli.early_stopping_min_delta)}",
            flush=True,
        )
    logger = TensorBoardLogger(args.log_directory, name="dual_fold", default_hp_metric=False)
    accelerator = get_accelerator(args.gpus)
    _pw_raw = getattr(args, "pos_weight", 1)
    try:
        _pw = float(_pw_raw.item() if hasattr(_pw_raw, "item") else _pw_raw)
    except (TypeError, ValueError):
        _pw = _pw_raw  # type: ignore[assignment]
    _pw_str = f"{_pw:.4g}" if isinstance(_pw, (int, float)) else str(_pw)
    print(
        "[GNEprop] dual_recipe: binary_BCE (no UA-OST) | "
        f"supervised={'yes' if resolved_supervised else 'no'} | "
        f"auto_loss_weight={bool(getattr(args, 'auto_loss_weight', False))} "
        f"pos_weight={_pw_str} | "
        f"early_stop_patience={int(cli.early_stopping_patience)} | "
        f"max_epochs={int(args.max_epochs)} | metric={args.metric!r}",
        flush=True,
    )
    trainer = pl.Trainer.from_argparse_args(
        args,
        logger=logger,
        callbacks=callbacks,
        accelerator=accelerator,
        num_sanity_val_steps=0,
        max_epochs=args.max_epochs,
    )

    model = GNEprop(**vars(args))
    if getattr(args, "supervised_pretrain_path", None):
        load_supervised_pretrained_model_freeze_params(args, model)
    # Pass the dict from get_loaders ({"train": DataLoader}); Lightning yields batch["train"] in training_step.
    trainer.fit(model, train_loader, val_loader)
    best_path = checkpoint_callback.best_model_path or getattr(
        checkpoint_callback, "last_model_path", ""
    )
    if not best_path:
        raise RuntimeError(
            "GNEprop: no checkpoint (best_model_path and last_model_path empty); "
            "check val loader / monitored metric."
        )

    model_ft = GNEprop.load_from_checkpoint(best_path, **vars(args))
    model_ft.eval()
    device = torch.device("cuda" if torch.cuda.is_available() and cli.gpus > 0 else "cpu")
    model_ft = model_ft.to(device)

    print(f"[GNEprop] novelty graph embeddings from pretrained ckpt (not round fine-tuned): {novelty_embed_ckpt}", flush=True)
    model_emb = GNEprop.load_from_checkpoint(novelty_embed_ckpt)
    model_emb.eval()
    model_emb = model_emb.to(device)

    pred_ds = load_dataset_multi_format(
        cli.predict_csv,
        cluster_name=None,
        fixed_split=False,
        target_name=cli.target_name,
        legacy=True,
    )
    pred_ds.mols = convert_smiles_to_mols(pred_ds.smiles, parallelize=True)
    n_pred_total = len(pred_ds)
    valid_idx = [i for i, m in enumerate(pred_ds.mols) if m is not None]
    invalid_idx = [i for i, m in enumerate(pred_ds.mols) if m is None]
    if invalid_idx:
        print(
            f"GNEprop: warning - {len(invalid_idx)}/{n_pred_total} predict SMILES are invalid; "
            "they will be assigned probability 0.0",
            flush=True,
        )
    if len(valid_idx) == 0:
        raise RuntimeError("GNEprop: all predict SMILES are invalid; cannot run prediction.")

    pred_ds_valid = torch.utils.data.Subset(pred_ds, valid_idx)
    pred_loader = PyGDataLoader(
        pred_ds_valid,
        batch_size=500,
        num_workers=int(cli.predict_num_workers),
        shuffle=False,
    )

    probs_list = []
    emb_pred_valid_list = []
    with torch.no_grad():
        for batch in pred_loader:
            batch = batch.to(device)
            probs, _ = model_ft._compute_with_activation(batch, return_logits=True)
            pr = probs.detach().cpu().numpy()
            if pr.ndim == 2 and pr.shape[1] >= 2:
                probs_list.append(pr[:, 1])
            else:
                probs_list.append(np.squeeze(pr, axis=-1))
            o = model_emb.get_representations(batch)
            emb_pred_valid_list.append(o.detach().cpu().numpy())
    p_valid = np.concatenate(probs_list, axis=0)
    emb_pred_valid = np.vstack(emb_pred_valid_list)
    if len(p_valid) != len(valid_idx):
        raise RuntimeError(
            f"GNEprop: predicted {len(p_valid)} valid probs but expected {len(valid_idx)}"
        )
    if emb_pred_valid.shape[0] != len(valid_idx):
        raise RuntimeError(
            f"GNEprop: emb_pred {emb_pred_valid.shape[0]} rows vs {len(valid_idx)} valid_idx"
        )
    p = np.zeros(n_pred_total, dtype=np.float64)
    p[np.asarray(valid_idx, dtype=int)] = p_valid
    emb_pred_full = np.zeros((n_pred_total, emb_pred_valid.shape[1]), dtype=np.float64)
    emb_pred_full[np.asarray(valid_idx, dtype=int)] = emb_pred_valid.astype(np.float64)

    train_emb_loader = PyGDataLoader(
        train_data,
        batch_size=500,
        num_workers=int(cli.predict_num_workers),
        shuffle=False,
    )
    emb_train_list = []
    with torch.no_grad():
        for batch in train_emb_loader:
            batch = batch.to(device)
            o = model_emb.get_representations(batch)
            emb_train_list.append(o.cpu().numpy())
    emb_train = np.vstack(emb_train_list)
    if emb_train.shape[0] != len(train_data):
        raise RuntimeError(
            f"GNEprop: emb_train rows {emb_train.shape[0]} != train rows {len(train_data)}"
        )

    np.savez_compressed(
        cli.out_npz,
        probs=p,
        emb_train=emb_train,
        emb_pred=emb_pred_full,
        train_valid_idx=train_valid_idx_orig.astype(np.int64),
        train_n_total=np.asarray([int(train_n_total or len(train_valid_idx_orig))], dtype=np.int64),
        checkpoint=best_path,
        novelty_embed_ckpt=novelty_embed_ckpt,
    )
    print(
        f"GNEprop: wrote {len(p)} probs, emb_train={emb_train.shape}, emb_pred={emb_pred_full.shape} -> {cli.out_npz}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
