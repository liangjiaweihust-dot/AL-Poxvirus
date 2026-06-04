#!/usr/bin/env python3
"""Train-set structural novelty: combine ChemBERTa, RF features, and GNEprop graph vectors."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_distances


def _minmax1d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi <= lo + 1e-12:
        return np.ones_like(x, dtype=np.float64)
    return (x - lo) / (hi - lo + 1e-12)


def min_cosine_distance_to_train(X_pool: np.ndarray, X_train: np.ndarray) -> np.ndarray:
    """Per pool row: min pairwise cosine distance to any training row."""
    Xp = np.asarray(X_pool, dtype=np.float64)
    Xt = np.asarray(X_train, dtype=np.float64)
    if Xt.shape[0] == 0:
        return np.ones(Xp.shape[0], dtype=np.float64)
    if Xp.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    d = cosine_distances(Xp, Xt)
    return d.min(axis=1).astype(np.float64)


def combined_train_novelty_scores(
    cb_pool: np.ndarray,
    cb_train: np.ndarray,
    rf_pool: np.ndarray,
    rf_train: np.ndarray,
    gn_pool: np.ndarray,
    gn_train: np.ndarray,
    *,
    w_cb: float,
    w_rf: float,
    w_gn: float,
    gn_valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, dict]:
    """
    Min-max normalize each modality's min-distance-to-train on the pool, then weighted sum.

    Rows where GNN embedding is invalid (optional mask False) use only CB+RF with renormalized weights.
    """
    meta: dict = {}
    d_cb = min_cosine_distance_to_train(cb_pool, cb_train)
    d_rf = min_cosine_distance_to_train(rf_pool, rf_train)
    d_gn = min_cosine_distance_to_train(gn_pool, gn_train)

    n_cb = _minmax1d(d_cb)
    n_rf = _minmax1d(d_rf)
    n_gn = _minmax1d(d_gn)

    w_cb, w_rf, w_gn = float(w_cb), float(w_rf), float(w_gn)
    n_pool = int(cb_pool.shape[0])
    out = np.zeros(n_pool, dtype=np.float64)

    if gn_valid_mask is None:
        gn_valid_mask = np.ones(n_pool, dtype=bool)
    else:
        gn_valid_mask = np.asarray(gn_valid_mask, dtype=bool).ravel()
        if gn_valid_mask.shape[0] != n_pool:
            raise ValueError("gn_valid_mask length must match pool size")

    for i in range(n_pool):
        if gn_valid_mask[i]:
            ws = w_cb + w_rf + w_gn
            if ws < 1e-12:
                out[i] = float((n_cb[i] + n_rf[i] + n_gn[i]) / 3.0)
            else:
                out[i] = (w_cb * n_cb[i] + w_rf * n_rf[i] + w_gn * n_gn[i]) / ws
        else:
            ws = w_cb + w_rf
            if ws < 1e-12:
                out[i] = float((n_cb[i] + n_rf[i]) / 2.0)
            else:
                out[i] = (w_cb * n_cb[i] + w_rf * n_rf[i]) / ws

    meta["tri_novelty_w_cb"] = w_cb
    meta["tri_novelty_w_rf"] = w_rf
    meta["tri_novelty_w_gn"] = w_gn
    meta["tri_novelty_n_gn_invalid"] = int(np.count_nonzero(~gn_valid_mask))
    meta["rf_encoder"] = "morgan_rdkit_descriptors"
    return out.astype(np.float64), meta
