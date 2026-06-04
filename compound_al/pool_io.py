"""Pool / selection CSV helpers."""

from __future__ import annotations

import pandas as pd

ID_COL = "Catalog Number"


def subtract_from_pool(pool: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    """Remove selected compound IDs from pool; return Catalog Number + Smiles only."""
    ids = set(selected[ID_COL].astype(str))
    out = pool[~pool[ID_COL].astype(str).isin(ids)].copy()
    return out[["Catalog Number", "Smiles"]]


def write_assay_csv(df: pd.DataFrame, path: str, *, include_activity: bool = False) -> None:
    cols = ["Catalog Number", "Smiles"]
    if include_activity and "Inhibition Rate" in df.columns:
        cols.append("Inhibition Rate")
    df[cols].to_csv(path, index=False, encoding="utf-8-sig")
