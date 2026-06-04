"""Merge lab-validated compounds back into train set and shrink the pool."""

from __future__ import annotations

import pandas as pd


ID_COL = "Catalog Number"
SMILES_COL = "Smiles"
ACTIVITY_COL = "Inhibition Rate"


def _require_cols(df: pd.DataFrame, cols: list[str], label: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{label} missing columns: {missing}")


def merge_validated_iteration(
    train: pd.DataFrame,
    pool: pd.DataFrame,
    validated: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Append validated compounds (with Inhibition Rate) to train;
    remove them from pool by Catalog Number.
    """
    _require_cols(train, [ID_COL, SMILES_COL, ACTIVITY_COL], "train")
    _require_cols(pool, [ID_COL, SMILES_COL], "pool")
    _require_cols(validated, [ID_COL, SMILES_COL, ACTIVITY_COL], "validated")

    v = validated[[ID_COL, SMILES_COL, ACTIVITY_COL]].copy()
    ids = set(v[ID_COL].astype(str))

    new_train = pd.concat([train, v], ignore_index=True)
    new_train = new_train.drop_duplicates(subset=[ID_COL], keep="last")

    new_pool = pool[~pool[ID_COL].astype(str).isin(ids)].copy()
    return new_train, new_pool
