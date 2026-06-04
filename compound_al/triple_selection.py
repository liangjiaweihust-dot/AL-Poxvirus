"""ChemBERTa + GNEprop + RF triple-model batch selection."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from compound_al.config import Config
from compound_al.dual_advanced_selection import run_advanced_dual_selection, schedule_adv_params
from compound_al.gneprop.runner import run_gneprop_round
from compound_al.paths import apply_gneprop_env, resolve_path
from compound_al.rf_runner import batch_smiles_to_rf_features, run_rf_round
from compound_al.tri_modal_novelty import combined_train_novelty_scores
from compound_al.triple_embeddings import PretrainedChemBERTaEncoder, export_gneprop_pool_csv
from compound_al.ya_al_selection import compute_ya_al_selected_indices


def _label_100(df: pd.DataFrame) -> np.ndarray:
    return (df["Inhibition Rate"].astype(float) > 100).astype(np.int64).values


def _entropy_from_probs(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-8, 1.0 - 1e-8)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def _ya_al_params(
    config: Config,
    iteration: int,
    current_phase: str,
    hit_rate_history: List[float],
    total_hits: int,
    train_data: pd.DataFrame,
    sampler,
) -> Tuple[float, float, float, float]:
    gamma_t = sampler.calculate_gamma_t(iteration, hit_rate_history, total_hits, current_phase)
    if current_phase == "Phase II":
        alpha = config.sampling.alpha_phase2
        beta = config.sampling.beta_phase2
        gamma_for_score = config.sampling.gamma_phase2
    else:
        alpha = config.sampling.alpha_phase1
        beta = config.sampling.beta_phase1
        gamma_for_score = gamma_t
    discovered = float(_label_100(train_data).sum() / max(len(train_data), 1))
    return alpha, beta, gamma_for_score, discovered


def select_triple_batch(
    *,
    config: Config,
    iteration: int,
    train_data: pd.DataFrame,
    predict_data: pd.DataFrame,
    predictions: Dict[str, np.ndarray],
    model,
    trainer,
    sampler,
    batch_size: int,
    current_phase: str,
    hit_rate_history: List[float],
    total_hits: int,
    known_positive_embeddings,
    initial_train_embeddings,
    train_embeddings,
    iter_dir: str,
    device,
) -> Tuple[List[int], Dict[str, Any]]:
    """Run GNEprop + RF + advanced portfolio selection; return pool row indices."""
    triple = config.triple
    gcfg = config.gneprop
    apply_gneprop_env(gcfg)

    all_probs_100 = predictions["probs_100"]
    all_probs_120 = predictions["probs_120"]
    all_probs_140 = predictions["probs_140"]
    all_probs_160 = predictions["probs_160"]
    all_entropies = predictions["entropies"]
    all_embeddings = predictions["embeddings"]

    alpha, beta, gamma_for_score, discovered_ratio = _ya_al_params(
        config, iteration, current_phase, hit_rate_history, total_hits, train_data, sampler
    )

    selected_indices_cb, meta_cb = compute_ya_al_selected_indices(
        all_probs_100=all_probs_100,
        all_probs_120=all_probs_120,
        all_probs_140=all_probs_140,
        all_probs_160=all_probs_160,
        all_entropies=all_entropies,
        all_embeddings=all_embeddings,
        known_positive_embeddings=known_positive_embeddings,
        current_train_embeddings=train_embeddings,
        initial_train_embeddings=initial_train_embeddings,
        iteration=iteration,
        current_phase=current_phase,
        batch_size=batch_size,
        alpha=alpha,
        beta=beta,
        gamma_for_score=gamma_for_score,
        discovered_positives_ratio=discovered_ratio,
        branch_label="ChemBERTa",
    )
    ya_al_scores = meta_cb["ya_al_scores"]

    os.makedirs(iter_dir, exist_ok=True)
    train_csv = os.path.join(iter_dir, "gneprop_train.csv")
    pred_csv = os.path.join(iter_dir, "gneprop_predict.csv")
    out_npz = os.path.join(iter_dir, "gneprop_pred_probs.npz")
    log_gn = os.path.join(iter_dir, "gneprop_lightning_logs")

    gtd = train_data[["Catalog Number", "Smiles", "Inhibition Rate"]].copy()
    gtd["label_100"] = _label_100(gtd)
    gtd = gtd.rename(columns={"Smiles": "SMILES", "label_100": "Activity"})
    gtd[["SMILES", "Activity"]].to_csv(train_csv, index=False)
    export_gneprop_pool_csv(predict_data, pred_csv)

    release = resolve_path(gcfg.supervised_release_root)
    gn_round = run_gneprop_round(
        train_csv,
        pred_csv,
        out_npz,
        log_gn,
        gcfg.gneprop_root,
        gcfg.conda_env,
        gcfg.max_epochs,
        gpus=gcfg.gpus,
        seed=42 + int(iteration),
        train_batch_size=gcfg.train_batch_size,
        supervised_release_root=release if os.path.isdir(release) else None,
        supervised_pretrain_fold=gcfg.supervised_pretrain_fold,
    )
    probs_gnn = gn_round["probs"]
    gnn_entropy = _entropy_from_probs(probs_gnn)

    need_rf_train = triple.advanced_selection and triple.fusion_mode == "stacking"
    if need_rf_train:
        probs_rf, train_probs_rf = run_rf_round(
            train_data[["Smiles", "Inhibition Rate"]],
            predict_data[["Smiles"]],
            soft_tau=triple.rf_soft_tau,
            n_estimators=triple.rf_n_estimators,
            random_state=42 + int(iteration),
            return_train_probs=True,
        )
    else:
        probs_rf = run_rf_round(
            train_data[["Smiles", "Inhibition Rate"]],
            predict_data[["Smiles"]],
            soft_tau=triple.rf_soft_tau,
            n_estimators=triple.rf_n_estimators,
            random_state=42 + int(iteration),
        )
        train_probs_rf = None

    sampling_info: Dict[str, Any] = {
        "mode": "triple",
        "n_chemberta_ya_al": len(selected_indices_cb),
        "advanced_selection": triple.advanced_selection,
    }

    if triple.advanced_selection:
        if "emb_train" not in gn_round or "emb_pred" not in gn_round:
            raise RuntimeError("GNEprop npz missing emb_train/emb_pred for tri-modal novelty")

        cb_enc = PretrainedChemBERTaEncoder(
            config.model.chemberta_model_name, device, config.model.max_length
        )
        cb_pool = cb_enc.encode(predict_data["Smiles"].tolist())
        cb_train = cb_enc.encode(train_data["Smiles"].tolist())
        emb_tr = np.asarray(gn_round["emb_train"], dtype=np.float64)
        emb_pr = np.asarray(gn_round["emb_pred"], dtype=np.float64)

        tr_valid_idx = gn_round.get("train_valid_idx")
        if tr_valid_idx is not None:
            tr_valid_idx = np.asarray(tr_valid_idx, dtype=np.int64).ravel()
            cb_train = cb_train[tr_valid_idx]
            rf_tr = batch_smiles_to_rf_features(train_data["Smiles"].values)[tr_valid_idx]
        else:
            rf_tr = batch_smiles_to_rf_features(train_data["Smiles"].values)
        rf_pool = batch_smiles_to_rf_features(predict_data["Smiles"].values)
        gn_valid = np.linalg.norm(emb_pr, axis=1) > 1e-8

        train_novelty, tri_meta = combined_train_novelty_scores(
            cb_pool, cb_train, rf_pool, rf_tr, emb_pr, emb_tr,
            w_cb=triple.novelty_w_cb,
            w_rf=triple.novelty_w_rf,
            w_gn=triple.novelty_w_gn,
            gn_valid_mask=gn_valid,
        )
        sampling_info["tri_modal_novelty"] = tri_meta

        train_probs_cb = None
        if triple.fusion_mode == "stacking":
            tr_pred = trainer.predict(model, train_data)
            train_probs_cb = tr_pred["probs_100"]

        sched = schedule_adv_params(
            iteration,
            enabled=triple.iter_schedule,
            early_end_1based=triple.schedule_early_end,
            ramp_iters=triple.schedule_ramp,
            early_portfolio=triple.schedule_early_portfolio,
            late_portfolio=triple.portfolio_fracs,
            early_mmr_lambda=triple.schedule_early_mmr,
            late_mmr_lambda=triple.mmr_lambda,
            early_ya_al_rel_weight=triple.schedule_early_ya_rel,
            late_ya_al_rel_weight=triple.late_ya_rel,
            early_quantile_gamma=triple.schedule_early_qgamma,
            late_quantile_gamma=triple.quantile_gamma,
        )
        sampling_info["adv_schedule"] = sched

        selected, adv_meta, fusion = run_advanced_dual_selection(
            batch_size=int(batch_size),
            n_pool=len(predict_data),
            all_probs_100=all_probs_100,
            probs_gnn=probs_gnn,
            probs_rf=probs_rf,
            all_embeddings=all_embeddings,
            all_entropies_cb=all_entropies,
            gnn_entropy=gnn_entropy,
            train_novelty_scores=train_novelty,
            ya_al_scores=ya_al_scores,
            train_label_100=_label_100(train_data),
            train_probs_cb=train_probs_cb,
            train_probs_rf=train_probs_rf,
            fusion_mode=triple.fusion_mode,
            fusion_w_cb=triple.fusion_w_cb,
            fusion_w_gn=triple.fusion_w_gn,
            fusion_w_rf=triple.fusion_w_rf,
            gn_residual_weight=triple.gn_residual_weight,
            portfolio_fracs=sched["portfolio_fracs"],
            use_quantile_mask=triple.use_quantile_mask,
            quantile_gamma=sched["quantile_gamma"],
            mmr_lambda=sched["mmr_lambda"],
            mmr_pool_mult=triple.mmr_pool_mult,
            ya_al_rel_weight=sched["ya_al_rel_weight"],
            shortfall_shrink=triple.shortfall_shrink,
            shortfall_q=triple.shortfall_q,
            shortfall_min_frac=triple.shortfall_min_frac,
            shortfall_floor_frac=triple.shortfall_floor_frac,
            selected_indices_cb=selected_indices_cb,
        )
        sampling_info.update(adv_meta)
        sampling_info["dual_selection_mode"] = f"advanced_portfolio_{adv_meta.get('fusion_mode', triple.fusion_mode)}"
        sampling_info["fusion_mean"] = float(np.mean(fusion))
    else:
        # Legacy strict triple-positive gate (iter >= triple_strict_start_iter)
        n_pool = len(predict_data)
        _strict = (iteration + 1) >= triple.triple_strict_start_iter
        _tau_cb, _tau_gn, _tau_rf = triple.cb_pos_threshold, triple.gn_pos_threshold, triple.rf_pos_threshold
        if _strict:
            pos = [
                i for i in range(n_pool)
                if all_probs_100[i] >= _tau_cb and probs_gnn[i] >= _tau_gn and probs_rf[i] >= _tau_rf
            ]
            pos.sort(key=lambda i: (-ya_al_scores[i], -probs_rf[i], -all_probs_100[i]))
            mode = "triple_positive_strict"
        else:
            pos = [
                i for i in range(n_pool)
                if all_probs_100[i] >= _tau_cb and probs_gnn[i] >= _tau_gn
            ]
            w = triple.rf_soft_rank_weight
            pos.sort(
                key=lambda i: (-((1 - w) * ya_al_scores[i] + w * probs_rf[i]), -all_probs_100[i])
            )
            mode = "dual_positive_rf_soft_ranked"
        selected = pos[: min(batch_size, len(pos))]
        if len(selected) < batch_size and triple.selection_backfill:
            sel_set = set(selected)
            for j in selected_indices_cb:
                if len(selected) >= batch_size:
                    break
                if j not in sel_set:
                    selected.append(int(j))
                    sel_set.add(int(j))
        sampling_info["dual_selection_mode"] = mode

    with open(os.path.join(iter_dir, "triple_selection.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "indices": selected,
                "mode": sampling_info.get("dual_selection_mode", "triple"),
                "n_selected": len(selected),
            },
            f,
            indent=2,
        )
    return selected, sampling_info
