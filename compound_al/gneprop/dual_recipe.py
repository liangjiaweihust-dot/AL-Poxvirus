"""
GNEprop 双模型分支推荐训练配方（非 UA-OST；与 ChemBERTa UA-OST 互补）。

默认由 ``gneprop_round_train_predict.py`` 与环境变量实现：

- **监督预训练**：``GNEPROP_SUPERVISED_RELEASE_ROOT`` 或 ``GNEPROP_SUPERVISED_PRETRAIN_PATH``（可选）
- **损失**：二分类 ``BCEWithLogitsLoss`` + ``--auto_loss_weight`` → ``pos_weight = N_neg/N_pos``
- **早停**：Lightning ``EarlyStopping``，监控 ``val_ap``（与 ``--metric`` 一致）
- **epoch 上限**：``DUAL_GNEPROP_MAX_EPOCHS`` / ``GNEPROP_MAX_EPOCHS``（默认 100），早停先触发则提前结束

关闭不平衡加权：``GNEPROP_NO_AUTO_LOSS_WEIGHT=1`` 或 ``--no-auto-loss-weight``。
关闭早停：``GNEPROP_EARLY_STOPPING_PATIENCE=0`` 或 ``--early-stopping-patience 0``。
"""

from __future__ import annotations

import os

# 与 train_chemberta / gneprop_round 默认值对齐（可被环境变量覆盖）
DEFAULT_DUAL_GNEPROP_MAX_EPOCHS = 100
DEFAULT_GNEPROP_EARLY_STOPPING_PATIENCE = 25


def default_max_epochs_from_env() -> int:
    for key in ("GNEPROP_MAX_EPOCHS", "DUAL_GNEPROP_MAX_EPOCHS"):
        v = os.environ.get(key, "").strip()
        if v:
            return int(v)
    return DEFAULT_DUAL_GNEPROP_MAX_EPOCHS


def default_early_stopping_patience_from_env() -> int:
    v = os.environ.get("GNEPROP_EARLY_STOPPING_PATIENCE", "").strip()
    return int(v) if v else DEFAULT_GNEPROP_EARLY_STOPPING_PATIENCE
