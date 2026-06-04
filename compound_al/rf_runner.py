#!/usr/bin/env python3
"""Random Forest round trainer/predictor for AL third-model experiments."""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from sklearn.ensemble import RandomForestRegressor


def _smiles_to_features(smiles: str, n_bits: int = 2048, radius: int = 2) -> np.ndarray:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return np.zeros(n_bits + 6, dtype=np.float32)

    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.float32)
    from rdkit import DataStructs

    DataStructs.ConvertToNumpyArray(fp, arr)

    # Keep descriptor set small/stable to reduce env/version sensitivity.
    desc = np.array(
        [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol),
        ],
        dtype=np.float32,
    )
    return np.concatenate([arr, desc], axis=0)


def batch_smiles_to_rf_features(smiles_list, *, n_bits: int = 2048, radius: int = 2) -> np.ndarray:
    """Stacked RF feature matrix (Morgan bits + RDKit descriptors), same order as ``smiles_list``."""
    rows = [_smiles_to_features(s, n_bits=n_bits, radius=radius) for s in smiles_list]
    return np.vstack(rows) if rows else np.zeros((0, n_bits + 6), dtype=np.float32)


def run_rf_round(
    train_df: pd.DataFrame,
    predict_df: pd.DataFrame,
    *,
    threshold: float = 100.0,
    soft_tau: float = 15.0,
    n_estimators: int = 500,
    random_state: int = 42,
    return_train_probs: bool = False,
):
    """Train RF regressor on soft labels and predict pool probabilities.

    If ``return_train_probs`` is True, return ``(pool_probs, train_probs)`` for stacking/meta-learners.
    """
    if "Smiles" not in train_df.columns or "Inhibition Rate" not in train_df.columns:
        raise ValueError("train_df must contain Smiles and Inhibition Rate columns")
    if "Smiles" not in predict_df.columns:
        raise ValueError("predict_df must contain Smiles column")

    x_train = np.vstack([_smiles_to_features(s) for s in train_df["Smiles"].values])
    x_pred = np.vstack([_smiles_to_features(s) for s in predict_df["Smiles"].values])

    y_inhi = np.asarray(train_df["Inhibition Rate"].values, dtype=np.float64)
    # Soft-threshold target: values near 100 are uncertain, far away approach 0/1.
    y_soft = 1.0 / (1.0 + np.exp(-(y_inhi - float(threshold)) / max(float(soft_tau), 1e-6)))
    y_hard = (y_inhi > float(threshold)).astype(np.int64)

    n_pos = int(y_hard.sum())
    n_neg = int(len(y_hard) - n_pos)
    if n_pos == 0 or n_neg == 0:
        base_prob = float(np.clip(y_soft.mean(), 1e-8, 1 - 1e-8))
        pool_p = np.full(len(predict_df), base_prob, dtype=np.float64)
        train_p = np.full(len(train_df), base_prob, dtype=np.float64)
        return (pool_p, train_p) if return_train_probs else pool_p

    w_pos = len(y_hard) / (2.0 * n_pos)
    w_neg = len(y_hard) / (2.0 * n_neg)
    sample_weight = np.where(y_hard == 1, w_pos, w_neg).astype(np.float64)

    rf = RandomForestRegressor(
        n_estimators=int(n_estimators),
        random_state=int(random_state),
        n_jobs=-1,
        min_samples_leaf=2,
    )
    rf.fit(x_train, y_soft, sample_weight=sample_weight)
    probs = np.asarray(rf.predict(x_pred), dtype=np.float64)
    pool_p = np.clip(probs, 1e-8, 1.0 - 1e-8)
    if not return_train_probs:
        return pool_p
    tr = np.asarray(rf.predict(x_train), dtype=np.float64)
    train_p = np.clip(tr, 1e-8, 1.0 - 1e-8)
    return pool_p, train_p
