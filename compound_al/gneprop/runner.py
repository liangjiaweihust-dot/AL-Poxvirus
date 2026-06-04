#!/usr/bin/env python3
"""Subprocess wrapper: run gneprop_round_train_predict.py in conda env.

Returns a dict with at least ``probs`` (pool GNEprop positive probabilities). When the
subprocess writes ``emb_train`` / ``emb_pred`` in the npz (current default), those arrays
are included for tri-modal train-set novelty in advanced portfolio selection.

Two modes (env var GNEPROP_USE_CONDA_ACTIVATE):
  - unset / 0: ``conda run -n <env> python ...`` (non-interactive friendly)
  - 1: ``bash -lc`` with ``module load`` + ``conda activate`` + ``cd GNEPROP_ROOT``
       (matches interactive usage on many HPC login/GPU nodes)

Optional supervised init (if not passed as kwargs, these env vars are read):
  GNEPROP_SUPERVISED_PRETRAIN_PATH, GNEPROP_SUPERVISED_RELEASE_ROOT (mutually exclusive),
  GNEPROP_SUPERVISED_PRETRAIN_FOLD, GNEPROP_SUPERVISED_MP_TO_FREEZE, GNEPROP_SUPERVISED_NO_FREEZE.

If none of path / release / GNEPROP_NOVELTY_EMB_CKPT are set, and
``GNEPROP_DISABLE_DEFAULT_SUPERVISED_RELEASE`` is not truthy, a lab default release tree
(``/data/soft/gneprop/models/20250801-182534``) is used when that directory exists.

Early stopping is enabled inside ``gneprop_round_train_predict.py`` by default (patience 25 on ``val_ap``);
override with env ``GNEPROP_EARLY_STOPPING_PATIENCE`` / ``GNEPROP_EARLY_STOPPING_MIN_DELTA`` or kwargs below.
Epoch cap defaults to ``gneprop_dual_recipe.default_max_epochs_from_env()`` (``GNEPROP_MAX_EPOCHS`` /
``DUAL_GNEPROP_MAX_EPOCHS``, else 100) when ``max_epochs`` is omitted.
"""
from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

from compound_al.gneprop.dual_recipe import default_max_epochs_from_env
from compound_al.paths import default_gneprop_release

# 与 README / vendor 或本机安装一致
_DEFAULT_GNEPROP_SUPERVISED_RELEASE = default_gneprop_release()


def _maybe_default_supervised_release(
    sp: str | None,
    sr: str | None,
    novelty_ckpt_env: str,
) -> str | None:
    """
    若未设置单 ckpt、release 根目录与 GNEPROP_NOVELTY_EMB_CKPT，且未禁用自动默认，
    则在默认路径存在时使用该 release（避免 GNEprop 子进程因缺少 novelty ckpt 退出）。
    """
    _disable = os.environ.get("GNEPROP_DISABLE_DEFAULT_SUPERVISED_RELEASE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "y",
    )
    if _disable or sp or sr or (novelty_ckpt_env and novelty_ckpt_env.strip()):
        return sr
    if os.path.isdir(_DEFAULT_GNEPROP_SUPERVISED_RELEASE):
        print(
            f"[GNEprop] 未设置监督预训练 / novelty ckpt，使用默认 release: {_DEFAULT_GNEPROP_SUPERVISED_RELEASE}",
            flush=True,
        )
        return _DEFAULT_GNEPROP_SUPERVISED_RELEASE
    return sr


def run_gneprop_round(
    train_csv: str,
    predict_csv: str,
    out_npz: str,
    log_directory: str,
    gneprop_root: str,
    conda_env: str,
    max_epochs: int | None = None,
    gpus: int = 1,
    *,
    seed: int = 42,
    train_batch_size: int = 32,
    supervised_pretrain_path: str | None = None,
    supervised_release_root: str | None = None,
    supervised_pretrain_fold: int | None = None,
    mp_to_freeze: int = 0,
    supervised_no_freeze: bool = False,
    early_stopping_patience: int | None = None,
    early_stopping_min_delta: float | None = None,
):
    import numpy as np

    sp = (supervised_pretrain_path or os.environ.get("GNEPROP_SUPERVISED_PRETRAIN_PATH", "").strip()) or None
    sr = (supervised_release_root or os.environ.get("GNEPROP_SUPERVISED_RELEASE_ROOT", "").strip()) or None
    if sp and sr:
        raise ValueError("Set only one of supervised_pretrain_path / GNEPROP_SUPERVISED_PRETRAIN_PATH or release root")

    _nov_emb_early = os.environ.get("GNEPROP_NOVELTY_EMB_CKPT", "").strip()
    sr = _maybe_default_supervised_release(sp, sr, _nov_emb_early)

    eff_max_epochs = int(max_epochs) if max_epochs is not None else default_max_epochs_from_env()

    eff_fold = supervised_pretrain_fold
    if eff_fold is None and os.environ.get("GNEPROP_SUPERVISED_PRETRAIN_FOLD", "").strip():
        eff_fold = int(os.environ.get("GNEPROP_SUPERVISED_PRETRAIN_FOLD", "0"))

    _mpf = os.environ.get("GNEPROP_SUPERVISED_MP_TO_FREEZE", "").strip()
    eff_mp_to_freeze = int(_mpf) if _mpf else int(mp_to_freeze)

    script = Path(__file__).resolve().parent / "round_train_predict.py"
    py_argv = [
        "python",
        str(script),
        "--gneprop-root",
        gneprop_root,
        "--train-csv",
        os.path.abspath(train_csv),
        "--predict-csv",
        os.path.abspath(predict_csv),
        "--out-npz",
        os.path.abspath(out_npz),
        "--log-directory",
        os.path.abspath(log_directory),
        "--max-epochs",
        str(eff_max_epochs),
        "--gpus",
        str(gpus),
        "--seed",
        str(seed),
        "--train-batch-size",
        str(train_batch_size),
        "--num-workers",
        os.environ.get("GNEPROP_NUM_WORKERS", "0"),
        "--predict-num-workers",
        os.environ.get("GNEPROP_PRED_NUM_WORKERS", "0"),
    ]
    if sp:
        py_argv.extend(["--supervised-pretrain-path", os.path.abspath(sp)])
    if sr:
        py_argv.extend(["--supervised-pretrain-release-root", os.path.abspath(sr)])
    if eff_fold is not None:
        py_argv.extend(["--supervised-pretrain-fold", str(int(eff_fold))])
    py_argv.extend(["--mp-to-freeze", str(int(eff_mp_to_freeze))])
    if supervised_no_freeze or os.environ.get("GNEPROP_SUPERVISED_NO_FREEZE", "").strip() in (
        "1",
        "true",
        "yes",
    ):
        py_argv.append("--supervised-no-freeze")

    if _nov_emb_early:
        py_argv.extend(["--novelty-embed-ckpt", os.path.abspath(_nov_emb_early)])

    if early_stopping_patience is not None:
        py_argv.extend(["--early-stopping-patience", str(int(early_stopping_patience))])
    if early_stopping_min_delta is not None:
        py_argv.extend(["--early-stopping-min-delta", str(float(early_stopping_min_delta))])

    use_activate = os.environ.get("GNEPROP_USE_CONDA_ACTIVATE", "").strip() in (
        "1",
        "true",
        "yes",
    )
    isolate_usersite = os.environ.get("GNEPROP_ISOLATE_USERSITE", "1").strip() in (
        "1",
        "true",
        "yes",
    )

    if use_activate:
        mod_init = os.environ.get(
            "GNEPROP_MODULE_INIT",
            "source /usr/share/Modules/init/bash",
        )
        mod_load = os.environ.get("GNEPROP_MODULE_LOAD", "conda/25.5.1")
        # 若你使用 ``module load conda/``，可: export GNEPROP_MODULE_LOAD='conda/'
        groot = os.path.abspath(gneprop_root)
        if isolate_usersite:
            # 避免 ~/.local 覆盖 conda 环境依赖（如 transformers/tokenizers 版本冲突）
            py_env_prefix = "export PYTHONNOUSERSITE=1 && unset PYTHONPATH && "
        else:
            py_env_prefix = ""
        inner = (
            f"{mod_init} && module load {mod_load} && "
            f'eval "$(conda shell.bash hook)" && conda activate {shlex.quote(conda_env)} && '
            f"{py_env_prefix}cd {shlex.quote(groot)} && {shlex.join(py_argv)}"
        )
        print(f"[GNEprop] bash -lc {inner[:200]}...", flush=True)
        subprocess.run(["bash", "-lc", inner], check=True)
    else:
        cmd = [
            "conda",
            "run",
            "-n",
            conda_env,
            "--no-capture-output",
            *py_argv,
        ]
        print(f"[GNEprop] {' '.join(cmd)}", flush=True)
        env_clean = os.environ.copy()
        if isolate_usersite:
            env_clean["PYTHONNOUSERSITE"] = "1"
            env_clean.pop("PYTHONPATH", None)
        subprocess.run(cmd, check=True, cwd=gneprop_root, env=env_clean)

    data = np.load(out_npz)
    probs = np.asarray(data["probs"], dtype=np.float64)
    out: dict = {"probs": probs}
    if "emb_train" not in data.files or "emb_pred" not in data.files:
        raise RuntimeError(
            f"GNEprop npz missing emb_train/emb_pred (pretrained graph embeddings): {out_npz}"
        )
    out["emb_train"] = np.asarray(data["emb_train"], dtype=np.float64)
    out["emb_pred"] = np.asarray(data["emb_pred"], dtype=np.float64)
    if "train_valid_idx" in data.files:
        out["train_valid_idx"] = np.asarray(data["train_valid_idx"], dtype=np.int64)
    if "train_n_total" in data.files:
        out["train_n_total"] = int(np.asarray(data["train_n_total"]).ravel()[0])
    return out


def run_gneprop_phase0_pool_embed(
    pool_csv: str,
    out_npy: str,
    log_directory: str,
    gneprop_root: str,
    conda_env: str,
    *,
    gpus: int = 1,
    seed: int = 42,
):
    """Run ``gneprop_phase0_pool_embed.py`` in conda env; writes row-aligned GNN embeddings (.npy)."""
    sp = (os.environ.get("GNEPROP_SUPERVISED_PRETRAIN_PATH", "").strip()) or None
    sr = (os.environ.get("GNEPROP_SUPERVISED_RELEASE_ROOT", "").strip()) or None
    if sp and sr:
        raise ValueError(
            "Set only one of GNEPROP_SUPERVISED_PRETRAIN_PATH or GNEPROP_SUPERVISED_RELEASE_ROOT"
        )

    _nov_phase0 = os.environ.get("GNEPROP_NOVELTY_EMB_CKPT", "").strip()
    sr = _maybe_default_supervised_release(sp, sr, _nov_phase0)

    script = Path(__file__).resolve().parent / "phase0_pool_embed.py"
    py_argv = [
        "python",
        str(script),
        "--gneprop-root",
        gneprop_root,
        "--pool-csv",
        os.path.abspath(pool_csv),
        "--out-npy",
        os.path.abspath(out_npy),
        "--log-directory",
        os.path.abspath(log_directory),
        "--gpus",
        str(int(gpus)),
        "--seed",
        str(int(seed)),
        "--predict-num-workers",
        os.environ.get("GNEPROP_PRED_NUM_WORKERS", "0"),
    ]
    if sp:
        py_argv.extend(["--supervised-pretrain-path", os.path.abspath(sp)])
    if sr:
        py_argv.extend(["--supervised-pretrain-release-root", os.path.abspath(sr)])
    _fold = os.environ.get("GNEPROP_SUPERVISED_PRETRAIN_FOLD", "").strip()
    if _fold:
        py_argv.extend(["--supervised-pretrain-fold", str(int(_fold))])
    if _nov_phase0:
        py_argv.extend(["--novelty-embed-ckpt", os.path.abspath(_nov_phase0)])

    use_activate = os.environ.get("GNEPROP_USE_CONDA_ACTIVATE", "").strip() in (
        "1",
        "true",
        "yes",
    )
    isolate_usersite = os.environ.get("GNEPROP_ISOLATE_USERSITE", "1").strip() in (
        "1",
        "true",
        "yes",
    )

    if use_activate:
        mod_init = os.environ.get(
            "GNEPROP_MODULE_INIT",
            "source /usr/share/Modules/init/bash",
        )
        mod_load = os.environ.get("GNEPROP_MODULE_LOAD", "conda/25.5.1")
        groot = os.path.abspath(gneprop_root)
        if isolate_usersite:
            py_env_prefix = "export PYTHONNOUSERSITE=1 && unset PYTHONPATH && "
        else:
            py_env_prefix = ""
        inner = (
            f"{mod_init} && module load {mod_load} && "
            f'eval "$(conda shell.bash hook)" && conda activate {shlex.quote(conda_env)} && '
            f"{py_env_prefix}cd {shlex.quote(groot)} && {shlex.join(py_argv)}"
        )
        print(f"[GNEprop Phase0 embed] bash -lc {inner[:200]}...", flush=True)
        subprocess.run(["bash", "-lc", inner], check=True)
    else:
        cmd = [
            "conda",
            "run",
            "-n",
            conda_env,
            "--no-capture-output",
            *py_argv,
        ]
        print(f"[GNEprop Phase0 embed] {' '.join(cmd)}", flush=True)
        env_clean = os.environ.copy()
        if isolate_usersite:
            env_clean["PYTHONNOUSERSITE"] = "1"
            env_clean.pop("PYTHONPATH", None)
        subprocess.run(cmd, check=True, cwd=gneprop_root, env=env_clean)
