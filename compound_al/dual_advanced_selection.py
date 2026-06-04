#!/usr/bin/env python3
"""
Advanced multi-model batch selection for ChemBERTa + GNEprop (+ optional RF):

1) Quantile-based elite mask (per-margin) to avoid degenerate hard τ when the pool shifts.
2) Soft fusion: logit-weighted sum or tiny logistic stacking on train (CB+RF logits; GNN residual on pool).
3) MMR diversification on a shortlist for the "fusion" slice of the batch.
4) Portfolio: fusion/MMR + uncertainty + novelty (tri-modal distance to the current training
   set in pretrained ChemBERTa + RF + pretrained GNEprop spaces; required scores from caller).
5) Shortfall shrink: if few compounds score above a high quantile of fusion, cap batch before selection.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-7, 1.0 - 1e-7)
    return np.log(p / (1.0 - p))


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi <= lo + 1e-12:
        return np.ones_like(x, dtype=np.float64)
    return (x - lo) / (hi - lo + 1e-12)


def schedule_adv_params(
    iteration_zero_based: int,
    *,
    enabled: bool,
    early_end_1based: int,
    ramp_iters: int,
    early_portfolio: Tuple[float, float, float],
    late_portfolio: Tuple[float, float, float],
    early_mmr_lambda: float,
    late_mmr_lambda: float,
    early_ya_al_rel_weight: float,
    late_ya_al_rel_weight: float,
    early_quantile_gamma: float,
    late_quantile_gamma: float,
) -> Dict[str, Any]:
    """
    Blend "early" (structural diversity / exploration) vs "late" (hit rate / exploitation).

    - For iterations with 1-based index <= early_end_1based: pure early profile (t=0).
    - Then linear ramp over ramp_iters iterations to late profile (t=1).
    """
    if not enabled:
        return {
            "schedule_t": 1.0,
            "schedule_active": False,
            "portfolio_fracs": tuple(float(x) for x in late_portfolio),
            "mmr_lambda": float(late_mmr_lambda),
            "ya_al_rel_weight": float(late_ya_al_rel_weight),
            "quantile_gamma": float(late_quantile_gamma),
        }
    i1 = int(iteration_zero_based) + 1
    e = max(1, int(early_end_1based))
    r = max(0, int(ramp_iters))
    if i1 <= e:
        t = 0.0
    elif r == 0:
        t = 1.0
    elif i1 <= e + r:
        t = (i1 - e) / float(r)
    else:
        t = 1.0

    def lerp(a: float, b: float) -> float:
        return float(a * (1.0 - t) + b * t)

    raw_pf = np.array(
        [lerp(float(early_portfolio[j]), float(late_portfolio[j])) for j in range(3)],
        dtype=np.float64,
    )
    s = float(raw_pf.sum())
    if s < 1e-9:
        raw_pf = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
    else:
        raw_pf = raw_pf / s
    pf = (float(raw_pf[0]), float(raw_pf[1]), float(raw_pf[2]))
    return {
        "schedule_t": float(t),
        "schedule_active": True,
        "portfolio_fracs": pf,
        "mmr_lambda": lerp(float(early_mmr_lambda), float(late_mmr_lambda)),
        "ya_al_rel_weight": lerp(float(early_ya_al_rel_weight), float(late_ya_al_rel_weight)),
        "quantile_gamma": lerp(float(early_quantile_gamma), float(late_quantile_gamma)),
    }


def compute_fusion_scores(
    p_cb: np.ndarray,
    p_gn: np.ndarray,
    p_rf: Optional[np.ndarray],
    *,
    mode: str,
    w_cb: float,
    w_gn: float,
    w_rf: float,
    train_y: Optional[np.ndarray],
    p_cb_tr: Optional[np.ndarray],
    p_rf_tr: Optional[np.ndarray],
    gn_residual_weight: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    z_cb = _logit(np.asarray(p_cb, dtype=np.float64))
    z_gn = _logit(np.asarray(p_gn, dtype=np.float64))
    z_rf = _logit(np.asarray(p_rf, dtype=np.float64)) if p_rf is not None else None
    meta: Dict[str, Any] = {"fusion_mode": mode}

    if mode == "stacking":
        if train_y is None or p_cb_tr is None:
            raise ValueError("stacking requires train_y and p_cb_tr")
        y = (np.asarray(train_y).astype(int) >= 1).astype(np.int32)
        z_cb_tr = _logit(np.asarray(p_cb_tr, dtype=np.float64))
        if p_rf_tr is not None and z_rf is not None:
            z_rf_tr = _logit(np.asarray(p_rf_tr, dtype=np.float64))
            Xtr = np.column_stack([z_cb_tr, z_rf_tr])
            Xpo = np.column_stack([z_cb, z_rf])
        else:
            Xtr = z_cb_tr.reshape(-1, 1)
            Xpo = z_cb.reshape(-1, 1)
        if Xtr.shape[0] < 6 or int(y.sum()) < 1 or int((1 - y).sum()) < 1:
            mode_eff = "logit_sum"
            wsum = w_cb + w_gn + (w_rf if p_rf is not None else 0.0)
            s = w_cb * z_cb + w_gn * z_gn
            if p_rf is not None:
                s = s + w_rf * z_rf
            s = s / max(wsum, 1e-8)
            meta["fusion_mode"] = "logit_sum_fallback_degenerate_train"
            return s.astype(np.float64), meta
        clf = LogisticRegression(class_weight="balanced", max_iter=1000, solver="lbfgs")
        clf.fit(Xtr, y)
        prob = clf.predict_proba(Xpo)[:, 1].astype(np.float64)
        z_hat = _logit(np.clip(prob, 1e-6, 1.0 - 1e-6))
        z_hat = z_hat + float(gn_residual_weight) * (z_gn - float(np.mean(z_gn)))
        out = 1.0 / (1.0 + np.exp(-z_hat))
        meta["stacking_coef"] = clf.coef_.tolist()
        meta["stacking_intercept"] = float(clf.intercept_[0])
        return out.astype(np.float64), meta

    use_rf = p_rf is not None
    wsum = w_cb + w_gn + (w_rf if use_rf else 0.0)
    s = w_cb * z_cb + w_gn * z_gn
    if use_rf:
        s = s + w_rf * z_rf
    s = s / max(wsum, 1e-8)
    return s.astype(np.float64), meta


def quantile_elite_mask(
    p_cb: np.ndarray,
    p_gn: np.ndarray,
    p_rf: Optional[np.ndarray],
    *,
    gamma: float,
) -> np.ndarray:
    g = float(np.clip(gamma, 1e-4, 0.49))
    t_cb = float(np.quantile(p_cb, 1.0 - g))
    t_gn = float(np.quantile(p_gn, 1.0 - g))
    m = (p_cb >= t_cb) & (p_gn >= t_gn)
    if p_rf is not None:
        t_rf = float(np.quantile(p_rf, 1.0 - g))
        m = m & (p_rf >= t_rf)
    return m


def mmr_select(
    candidate_indices: List[int],
    relevance: np.ndarray,
    embeddings: np.ndarray,
    k: int,
    lam: float,
) -> List[int]:
    if k <= 0 or not candidate_indices:
        return []
    emb = embeddings.astype(np.float64)
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    emb_n = emb / norms
    cand = [int(i) for i in candidate_indices]
    rel = relevance.astype(np.float64)
    lam = float(np.clip(lam, 0.0, 1.0))

    c0 = max(cand, key=lambda i: rel[i])
    selected: List[int] = [c0]
    sel_set = {c0}
    if len(selected) >= k:
        return selected[:k]

    def max_sim_to_sel(i: int) -> float:
        v = emb_n[i]
        return float(np.max(v @ emb_n[selected].T))

    while len(selected) < k:
        best: Optional[int] = None
        best_score = -1e18
        for i in cand:
            if i in sel_set:
                continue
            mmr_val = lam * rel[i] - (1.0 - lam) * max_sim_to_sel(i)
            if mmr_val > best_score:
                best_score = mmr_val
                best = i
        if best is None:
            break
        selected.append(best)
        sel_set.add(best)
    return selected[:k]


def shortfall_adjust_batch(
    fusion: np.ndarray,
    batch_size: int,
    n_pool: int,
    *,
    shrink: bool,
    quant_cap_q: float,
    min_frac: float,
    floor_frac: float,
) -> Tuple[int, Dict[str, Any]]:
    meta: Dict[str, Any] = {}
    if not shrink:
        return int(batch_size), meta
    q = float(np.clip(quant_cap_q, 0.5, 0.999))
    thr = float(np.quantile(fusion, q))
    n_elite = int(np.count_nonzero(fusion >= thr))
    target = int(batch_size)
    meta["shortfall_elite_thr_quantile"] = q
    meta["shortfall_n_elite_at_thr"] = n_elite
    if n_elite >= max(1, int(target * float(min_frac))):
        return target, meta
    buffer = max(int(0.15 * target), 1)
    new_b = min(target, max(int(target * float(floor_frac)), n_elite + buffer))
    new_b = max(1, min(new_b, n_pool))
    meta["shortfall_batch_shrunk_to"] = int(new_b)
    return int(new_b), meta


def portfolio_select(
    *,
    batch_target: int,
    fusion: np.ndarray,
    embeddings: np.ndarray,
    ent_cb: np.ndarray,
    ent_gn: np.ndarray,
    train_novelty_scores: np.ndarray,
    portfolio_fracs: Tuple[float, float, float],
    quantile_gamma: float,
    use_quantile_mask: bool,
    p_cb: np.ndarray,
    p_gn: np.ndarray,
    p_rf: Optional[np.ndarray],
    mmr_lambda: float,
    mmr_pool_mult: int,
    ya_al_scores: np.ndarray,
    ya_al_rel_weight: float,
    selected_cb_order: List[int],
) -> Tuple[List[int], Dict[str, Any]]:
    n_pool = len(fusion)
    meta: Dict[str, Any] = {}

    f_frac, u_frac, n_frac = portfolio_fracs
    s = f_frac + u_frac + n_frac
    f_frac, u_frac, n_frac = f_frac / s, u_frac / s, n_frac / s
    bt = max(1, int(batch_target))
    n_f = max(0, int(round(bt * f_frac)))
    n_u = max(0, int(round(bt * u_frac)))
    n_n = bt - n_f - n_u
    if n_n < 0:
        n_n = 0
        n_f = bt // 2
        n_u = bt - n_f
    if n_f == 0 and bt > 0:
        n_f = 1
        n_u = max(0, n_u - 1)
    meta["portfolio_n_fusion_mmr"] = int(n_f)
    meta["portfolio_n_uncertainty"] = int(n_u)
    meta["portfolio_n_novelty"] = int(n_n)
    meta["ya_al_rel_weight"] = float(ya_al_rel_weight)

    pool_idx = np.arange(n_pool, dtype=int)
    meta["quantile_mask_relaxed"] = False
    if use_quantile_mask:
        qmask = quantile_elite_mask(p_cb, p_gn, p_rf, gamma=quantile_gamma)
        pool_idx = pool_idx[qmask]
        meta["n_quantile_elite"] = int(np.count_nonzero(qmask))
        if len(pool_idx) < max(n_f, 1):
            pool_idx = np.arange(n_pool, dtype=int)
            meta["quantile_mask_relaxed"] = True

    yw = float(np.clip(ya_al_rel_weight, 0.0, 1.0))
    rel = _minmax(fusion) + yw * _minmax(np.asarray(ya_al_scores, dtype=np.float64))

    order = sorted(pool_idx.tolist(), key=lambda i: (-float(rel[i]), -float(fusion[i])))
    pool_cap = min(len(order), max(int(int(mmr_pool_mult) * max(n_f, 1)), n_f))
    mmr_pool = order[:pool_cap]
    selected_f = mmr_select(mmr_pool, rel, embeddings, n_f, mmr_lambda)
    sel_set = set(selected_f)

    H = (np.asarray(ent_cb, dtype=np.float64) + np.asarray(ent_gn, dtype=np.float64)) * 0.5
    cand_u = [i for i in range(n_pool) if i not in sel_set]
    cand_u.sort(key=lambda i: -H[i])
    picked_u: List[int] = []
    for i in cand_u:
        if len(picked_u) >= n_u:
            break
        picked_u.append(i)
        sel_set.add(i)

    nov = np.asarray(train_novelty_scores, dtype=np.float64).ravel()
    if nov.shape[0] != n_pool:
        raise ValueError(f"train_novelty_scores length {nov.shape[0]} != n_pool {n_pool}")
    meta["novelty_mode"] = "train_tri_modal_pretrained"

    cand_n = [i for i in range(n_pool) if i not in sel_set]
    cand_n.sort(key=lambda i: (-float(nov[i]), -float(fusion[i])))
    picked_n: List[int] = []
    for i in cand_n:
        if len(picked_n) >= n_n:
            break
        picked_n.append(i)
        sel_set.add(i)

    out: List[int] = selected_f + picked_u + picked_n

    if len(out) < bt:
        for i in order:
            if len(out) >= bt:
                break
            if i not in sel_set:
                out.append(i)
                sel_set.add(i)
    if len(out) < bt:
        for i in selected_cb_order:
            if len(out) >= bt:
                break
            if i not in sel_set:
                out.append(i)
                sel_set.add(i)

    return out[:bt], meta


def run_advanced_dual_selection(
    *,
    batch_size: int,
    n_pool: int,
    all_probs_100: np.ndarray,
    probs_gnn: np.ndarray,
    probs_rf: Optional[np.ndarray],
    all_embeddings: np.ndarray,
    all_entropies_cb: np.ndarray,
    gnn_entropy: np.ndarray,
    train_novelty_scores: np.ndarray,
    ya_al_scores: np.ndarray,
    train_label_100: np.ndarray,
    train_probs_cb: Optional[np.ndarray],
    train_probs_rf: Optional[np.ndarray],
    fusion_mode: str,
    fusion_w_cb: float,
    fusion_w_gn: float,
    fusion_w_rf: float,
    gn_residual_weight: float,
    portfolio_fracs: Tuple[float, float, float],
    use_quantile_mask: bool,
    quantile_gamma: float,
    mmr_lambda: float,
    mmr_pool_mult: int,
    ya_al_rel_weight: float,
    shortfall_shrink: bool,
    shortfall_q: float,
    shortfall_min_frac: float,
    shortfall_floor_frac: float,
    selected_indices_cb: List[int],
) -> Tuple[List[int], Dict[str, Any], np.ndarray]:
    fusion, fmeta = compute_fusion_scores(
        all_probs_100,
        probs_gnn,
        probs_rf,
        mode=fusion_mode,
        w_cb=fusion_w_cb,
        w_gn=fusion_w_gn,
        w_rf=fusion_w_rf,
        train_y=train_label_100,
        p_cb_tr=train_probs_cb,
        p_rf_tr=train_probs_rf,
        gn_residual_weight=gn_residual_weight,
    )
    meta: Dict[str, Any] = dict(fmeta)

    bt, smeta = shortfall_adjust_batch(
        fusion,
        batch_size,
        n_pool,
        shrink=shortfall_shrink,
        quant_cap_q=shortfall_q,
        min_frac=shortfall_min_frac,
        floor_frac=shortfall_floor_frac,
    )
    meta.update(smeta)
    batch_target = min(int(bt), int(n_pool))

    sel, pmeta = portfolio_select(
        batch_target=batch_target,
        fusion=fusion,
        embeddings=all_embeddings,
        ent_cb=all_entropies_cb,
        ent_gn=gnn_entropy,
        train_novelty_scores=train_novelty_scores,
        portfolio_fracs=portfolio_fracs,
        quantile_gamma=quantile_gamma,
        use_quantile_mask=use_quantile_mask,
        p_cb=all_probs_100,
        p_gn=probs_gnn,
        p_rf=probs_rf,
        mmr_lambda=mmr_lambda,
        mmr_pool_mult=mmr_pool_mult,
        ya_al_scores=ya_al_scores,
        ya_al_rel_weight=ya_al_rel_weight,
        selected_cb_order=list(selected_indices_cb),
    )
    meta.update(pmeta)
    meta["fusion_gn_residual_weight"] = float(gn_residual_weight)
    meta["advanced_batch_target"] = int(batch_target)
    return sel, meta, fusion


def dual_positive_count(
    p_cb: np.ndarray,
    p_gn: np.ndarray,
    tau_cb: float,
    tau_gn: float,
) -> int:
    return int(np.count_nonzero((p_cb >= tau_cb) & (p_gn >= tau_gn)))
