#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YA-AL selection: from embeddings / probs / entropies to selected row indices.
Extracted from train_chemberta_multihead_multi_threshold_iterative_optimized_multi_chemberta.py
so the same logic can run for ChemBERTa and GNEprop (different probs/entropies/embeddings).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_distances, pairwise_distances

try:
    from sklearn.cluster import DBSCAN, KMeans
    from sklearn.neighbors import KernelDensity

    SKLEARN_CLUSTERING_AVAILABLE = True
except ImportError:
    SKLEARN_CLUSTERING_AVAILABLE = False


def density_aware_sampling_optimized(
    embeddings: np.ndarray,
    probs: np.ndarray,
    positive_embeddings: np.ndarray,
    n_samples: int,
    density_bandwidth: float = 0.3,
    density_weight: float = 0.3,
) -> np.ndarray:
    if not SKLEARN_CLUSTERING_AVAILABLE or len(positive_embeddings) == 0:
        return probs
    try:
        kde = KernelDensity(bandwidth=density_bandwidth).fit(positive_embeddings)
        density_scores = np.exp(kde.score_samples(embeddings))
        density_scores = (density_scores - density_scores.min()) / (
            density_scores.max() - density_scores.min() + 1e-8
        )
        combined_scores = probs * (1.0 - density_weight) + density_scores * density_weight
        return combined_scores
    except Exception as e:
        print(f"  ⚠️  密度采样计算失败: {e}，使用原始概率")
        return probs


def hotspot_hierarchical_sampling(
    embeddings: np.ndarray,
    probs: np.ndarray,
    current_positive_embeddings: np.ndarray,
    region_weights: Optional[Dict[str, float]] = None,
    core_radius_percentile: int = 10,
    boundary_radius_percentile: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(current_positive_embeddings) == 0:
        return probs, np.zeros(len(embeddings), dtype=int)
    if region_weights is None:
        region_weights = {"core": 1.5, "boundary": 1.0, "expansion": 0.3}
    try:
        distances_to_positive = pairwise_distances(embeddings, current_positive_embeddings)
        min_distances = distances_to_positive.min(axis=1)
        core_radius = np.percentile(min_distances, core_radius_percentile)
        boundary_radius = np.percentile(min_distances, boundary_radius_percentile)
        core_region = min_distances <= core_radius
        boundary_region = (min_distances > core_radius) & (min_distances <= boundary_radius)
        expansion_region = min_distances > boundary_radius
        regional_scores = np.ones(len(embeddings))
        region_labels = np.zeros(len(embeddings), dtype=int)
        regional_scores[core_region] = region_weights["core"]
        region_labels[core_region] = 0
        regional_scores[boundary_region] = region_weights["boundary"]
        region_labels[boundary_region] = 1
        regional_scores[expansion_region] = region_weights["expansion"]
        region_labels[expansion_region] = 2
        optimized_scores = probs * regional_scores
        return optimized_scores, region_labels
    except Exception as e:
        print(f"  ⚠️  热点区域分级采样计算失败: {e}，使用原始概率")
        return probs, np.zeros(len(embeddings), dtype=int)


def get_phase_specific_distribution_strategy(
    current_phase: str,
    discovered_positives_ratio: float,
    phase_1: Dict[str, Any],
    phase_2: Dict[str, Any],
    phase_3: Dict[str, Any],
) -> Dict[str, Any]:
    if discovered_positives_ratio < 0.3:
        return phase_1
    if discovered_positives_ratio < 0.7:
        return phase_2
    return phase_3


def compute_ya_al_selected_indices(
    *,
    all_probs_100: np.ndarray,
    all_probs_120: np.ndarray,
    all_probs_140: np.ndarray,
    all_probs_160: np.ndarray,
    all_entropies: np.ndarray,
    all_embeddings: np.ndarray,
    known_positive_embeddings: Optional[np.ndarray],
    current_train_embeddings: np.ndarray,
    initial_train_embeddings: Optional[np.ndarray],
    iteration: int,
    current_phase: str,
    batch_size: int,
    alpha: float,
    beta: float,
    gamma_for_score: float,
    discovered_positives_ratio: float,
    use_density_aware_sampling: bool = False,
    use_hotspot_hierarchical_sampling: bool = False,
    use_dynamic_region_weights: bool = False,
    region_weights_base: Optional[Dict[str, float]] = None,
    novelty_mean: float = 0.65,
    novelty_std: float = 0.18,
    phase_1_distribution_strategy: Optional[Dict[str, Any]] = None,
    phase_2_distribution_strategy: Optional[Dict[str, Any]] = None,
    phase_3_distribution_strategy: Optional[Dict[str, Any]] = None,
    distance_reference_switch_iter: int = 6,
    distance_exploration_iter: int = 5,
    distance_exploitation_iter: int = 10,
    branch_label: str = "ChemBERTa",
) -> Tuple[List[int], Dict[str, Any]]:
    """
    Returns (indices into prediction pool, meta for logging/sampling_params).
    """
    if region_weights_base is None:
        region_weights_base = {"core": 1.5, "boundary": 1.0, "expansion": 0.3}
    if phase_1_distribution_strategy is None:
        phase_1_distribution_strategy = {
            "core_weight": 1.8,
            "boundary_weight": 1.2,
            "expansion_weight": 0.8,
            "sampling_ratio": [0.5, 0.3, 0.2],
        }
    if phase_2_distribution_strategy is None:
        phase_2_distribution_strategy = {
            "core_weight": 2.0,
            "boundary_weight": 1.0,
            "expansion_weight": 0.5,
            "sampling_ratio": [0.7, 0.2, 0.1],
        }
    if phase_3_distribution_strategy is None:
        phase_3_distribution_strategy = {
            "core_weight": 1.0,
            "boundary_weight": 1.5,
            "expansion_weight": 1.0,
            "sampling_ratio": [0.3, 0.5, 0.2],
        }

    all_probs = all_probs_100
    all_yield = (
        0.3 * all_probs_100
        + 0.25 * all_probs_120
        + 0.25 * all_probs_140
        + 0.2 * all_probs_160
    )

    if iteration < distance_reference_switch_iter:
        if initial_train_embeddings is not None and len(initial_train_embeddings) > 0:
            reference_embeddings = initial_train_embeddings
            reference_name = "初始训练集（全局参考）"
        else:
            reference_embeddings = current_train_embeddings
            reference_name = "当前训练集（回退）"
    else:
        reference_embeddings = current_train_embeddings
        reference_name = "当前训练集（局部参考）"

    if reference_embeddings is not None and len(reference_embeddings) > 0:
        distances_to_train = cosine_distances(all_embeddings, reference_embeddings)
        distance_to_train = np.mean(distances_to_train, axis=1)
        print(
            f"    [{branch_label}] 到{reference_name}的距离范围: "
            f"[{distance_to_train.min():.4f}, {distance_to_train.max():.4f}], 均值: {distance_to_train.mean():.4f}"
        )
    else:
        distance_to_train = np.ones(len(all_embeddings)) * 0.5
        print(f"    [{branch_label}] ⚠️  没有参考数据，使用固定距离值")

    if known_positive_embeddings is not None and len(known_positive_embeddings) > 0:
        distances = cosine_distances(all_embeddings, known_positive_embeddings)
        all_novelty = np.min(distances, axis=1)
    else:
        all_novelty = np.ones(len(all_embeddings))

    print(
        f"    [{branch_label}] N(x)范围: [{all_novelty.min():.4f}, {all_novelty.max():.4f}], 均值: {all_novelty.mean():.4f}"
    )

    current_positive_embeddings = (
        known_positive_embeddings
        if known_positive_embeddings is not None and len(known_positive_embeddings) > 0
        else None
    )

    phase_distribution_strategy = get_phase_specific_distribution_strategy(
        current_phase,
        discovered_positives_ratio,
        phase_1_distribution_strategy,
        phase_2_distribution_strategy,
        phase_3_distribution_strategy,
    )
    current_region_weights = {
        "core": phase_distribution_strategy["core_weight"],
        "boundary": phase_distribution_strategy["boundary_weight"],
        "expansion": phase_distribution_strategy["expansion_weight"],
    }
    if use_dynamic_region_weights:
        current_region_weights = region_weights_base.copy()

    density_scores = None
    if use_density_aware_sampling and current_positive_embeddings is not None:
        try:
            density_enhanced_probs = density_aware_sampling_optimized(
                all_embeddings, all_probs, current_positive_embeddings, batch_size
            )
            density_scores = (density_enhanced_probs - all_probs) / (
                all_probs.max() - all_probs.min() + 1e-8
            )
        except Exception as e:
            print(f"  [{branch_label}] ⚠️  密度驱动采样失败: {e}")
            density_scores = np.zeros(len(all_probs))
    else:
        density_scores = np.zeros(len(all_probs))

    region_labels = None
    hotspot_enhanced_probs = all_probs.copy()
    if use_hotspot_hierarchical_sampling and current_positive_embeddings is not None:
        try:
            hotspot_enhanced_probs, region_labels = hotspot_hierarchical_sampling(
                all_embeddings, all_probs, current_positive_embeddings, current_region_weights
            )
        except Exception as e:
            print(f"  [{branch_label}] ⚠️  热点区域分级失败: {e}")
            region_labels = np.zeros(len(all_probs), dtype=int)
    else:
        region_labels = np.zeros(len(all_probs), dtype=int)

    all_novelty_normalized = (all_novelty - all_novelty.min()) / (
        all_novelty.max() - all_novelty.min() + 1e-8
    )
    novelty_target = (novelty_mean - all_novelty.min()) / (
        all_novelty.max() - all_novelty.min() + 1e-8
    )
    novelty_std_normalized = novelty_std / (all_novelty.max() - all_novelty.min() + 1e-8)
    w_novelty = np.exp(
        -((all_novelty_normalized - novelty_target) ** 2) / (2 * (novelty_std_normalized**2))
    )
    w_novelty = 0.1 + 0.9 * (w_novelty - w_novelty.min()) / (
        w_novelty.max() - w_novelty.min() + 1e-8
    )

    if distance_to_train is not None:
        if iteration < distance_exploration_iter:
            alpha_d = 1.0 - 0.2 * iteration
        elif iteration < distance_exploitation_iter:
            denom = distance_exploitation_iter - distance_exploration_iter - 1
            alpha_d = -0.3 * (iteration - distance_exploration_iter - 1) / max(denom, 1)
        else:
            alpha_d = -0.3 - 0.2 * min((iteration - distance_exploitation_iter) / 5.0, 1.0)

        distance_normalized = (distance_to_train - distance_to_train.min()) / (
            distance_to_train.max() - distance_to_train.min() + 1e-8
        )
        if abs(alpha_d) < 1e-6:
            distance_boost = np.ones(len(distance_normalized))
        else:
            distance_boost = (distance_normalized + 1e-8) ** alpha_d
        boost_min, boost_max = (0.5, 1.5) if alpha_d > 0 else (0.7, 1.3)
        if distance_boost.max() > distance_boost.min():
            distance_boost_normalized = boost_min + (boost_max - boost_min) * (
                distance_boost - distance_boost.min()
            ) / (distance_boost.max() - distance_boost.min() + 1e-8)
        else:
            distance_boost_normalized = np.ones(len(distance_boost))
        meta_alpha_d = float(alpha_d)
    else:
        distance_boost_normalized = np.ones(len(all_embeddings))
        meta_alpha_d = float("nan")

    g_score = gamma_for_score

    U_normalized = (all_entropies - all_entropies.min()) / (
        all_entropies.max() - all_entropies.min() + 1e-8
    )
    N_normalized = (all_novelty - all_novelty.min()) / (
        all_novelty.max() - all_novelty.min() + 1e-8
    )
    Y_normalized = (all_yield - all_yield.min()) / (
        all_yield.max() - all_yield.min() + 1e-8
    )

    if current_phase == "Phase II":
        base_ya_al_scores = (
            (U_normalized + 1e-8) ** alpha
            * (w_novelty + 1e-8) ** beta
            * (Y_normalized + 1e-8) ** g_score
        )
    else:
        base_ya_al_scores = (
            (U_normalized + 1e-8) ** alpha
            * (N_normalized + 1e-8) ** beta
            * (Y_normalized + 1e-8) ** g_score
            * w_novelty
        )

    if use_density_aware_sampling or use_hotspot_hierarchical_sampling:
        if density_scores is not None and density_scores.max() > density_scores.min():
            density_normalized = 0.5 + 1.0 * (density_scores - density_scores.min()) / (
                density_scores.max() - density_scores.min() + 1e-8
            )
        else:
            density_normalized = np.ones(len(all_probs))
        region_weight_scores = np.ones(len(all_probs))
        if region_labels is not None:
            region_weight_scores[region_labels == 0] = current_region_weights["core"]
            region_weight_scores[region_labels == 1] = current_region_weights["boundary"]
            region_weight_scores[region_labels == 2] = current_region_weights["expansion"]
            if region_weight_scores.max() > region_weight_scores.min():
                region_weight_scores = 0.5 + 1.0 * (
                    region_weight_scores - region_weight_scores.min()
                ) / (region_weight_scores.max() - region_weight_scores.min() + 1e-8)
        distribution_boost = (density_normalized**0.8) * (region_weight_scores**0.6)
        ya_al_scores = base_ya_al_scores * distribution_boost * distance_boost_normalized
    else:
        ya_al_scores = base_ya_al_scores * distance_boost_normalized

    print(
        f"\n  [{branch_label}] YC-AL score范围: [{ya_al_scores.min():.4f}, {ya_al_scores.max():.4f}]"
    )

    if use_hotspot_hierarchical_sampling and region_labels is not None:
        sampling_ratio = phase_distribution_strategy["sampling_ratio"]
        n_core = int(batch_size * sampling_ratio[0])
        n_boundary = int(batch_size * sampling_ratio[1])
        n_expansion = batch_size - n_core - n_boundary
        selected_indices: List[int] = []
        core_mask = region_labels == 0
        if core_mask.sum() > 0:
            core_indices = np.where(core_mask)[0]
            core_scores = ya_al_scores[core_indices]
            core_sorted = core_indices[np.argsort(core_scores)[::-1]]
            selected_indices.extend(core_sorted[:n_core].tolist())
        boundary_mask = region_labels == 1
        if boundary_mask.sum() > 0:
            boundary_indices = np.where(boundary_mask)[0]
            boundary_scores = ya_al_scores[boundary_indices]
            boundary_sorted = boundary_indices[np.argsort(boundary_scores)[::-1]]
            selected_indices.extend(boundary_sorted[:n_boundary].tolist())
        expansion_mask = region_labels == 2
        if expansion_mask.sum() > 0:
            expansion_indices = np.where(expansion_mask)[0]
            expansion_scores = ya_al_scores[expansion_indices]
            expansion_sorted = expansion_indices[np.argsort(expansion_scores)[::-1]]
            selected_indices.extend(expansion_sorted[:n_expansion].tolist())
        if len(selected_indices) < batch_size:
            remaining_needed = batch_size - len(selected_indices)
            selected_set = set(selected_indices)
            remaining_indices = [i for i in range(len(all_probs)) if i not in selected_set]
            if len(remaining_indices) > 0:
                remaining_scores = ya_al_scores[remaining_indices]
                remaining_sorted = np.array(remaining_indices)[
                    np.argsort(remaining_scores)[::-1]
                ]
                selected_indices.extend(remaining_sorted[:remaining_needed].tolist())
        selected_indices = selected_indices[:batch_size]
    else:
        sorted_indices_by_score = np.argsort(ya_al_scores)[::-1]
        selected_indices = sorted_indices_by_score[:batch_size].tolist()

    print(f"    [{branch_label}] ✓ 已选择 {len(selected_indices)} 个样本（YA-AL）")
    meta = {
        "alpha_d": meta_alpha_d,
        "distance_to_train": distance_to_train,
        "reference_name": reference_name,
        "ya_al_scores": ya_al_scores,
    }
    return selected_indices, meta
