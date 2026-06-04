"""
采样器模块：YC-AL采样策略
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.metrics.pairwise import cosine_distances


class Sampler:
    """采样器类：实现YC-AL采样策略"""
    
    def __init__(self, config):
        self.config = config
        self.sampling_config = config.sampling
    
    def calculate_yield(self, probs_100, probs_120, probs_140, probs_160):
        """计算活性场 Y(x) = 0.3*p_100 + 0.25*p_120 + 0.25*p_140 + 0.2*p_160"""
        return (0.3 * probs_100 + 0.25 * probs_120 + 
                0.25 * probs_140 + 0.2 * probs_160)
    
    def calculate_novelty(self, predict_embeddings, known_positive_embeddings):
        """计算新颖性 N(x) = 到已知阳性样本的最小距离"""
        if known_positive_embeddings is None or len(known_positive_embeddings) == 0:
            return np.ones(len(predict_embeddings))
        
        # 计算余弦距离
        distances = cosine_distances(predict_embeddings, known_positive_embeddings)
        # N(x) = 最小距离（距离越大，novelty越高）
        return np.min(distances, axis=1)
    
    def calculate_novelty_soft_weight(self, novelty, mean=None, std=None):
        """计算新颖性软权重 w_N(x) = exp(-(N(x)-μ)²/(2σ²))"""
        if mean is None:
            mean = self.sampling_config.novelty_mean
        if std is None:
            std = self.sampling_config.novelty_std
        
        # 归一化novelty到[0,1]
        novelty_norm = (novelty - novelty.min()) / (novelty.max() - novelty.min() + 1e-8)
        target_norm = (mean - novelty.min()) / (novelty.max() - novelty.min() + 1e-8)
        std_norm = std / (novelty.max() - novelty.min() + 1e-8)
        
        # 计算软权重
        w_novelty = np.exp(-((novelty_norm - target_norm) ** 2) / (2 * (std_norm ** 2)))
        # 归一化到[0.1, 1.0]
        w_novelty = 0.1 + 0.9 * (w_novelty - w_novelty.min()) / (w_novelty.max() - w_novelty.min() + 1e-8)
        
        return w_novelty
    
    def calculate_distance_boost(self, predict_embeddings, train_embeddings, iteration):
        """计算距离权重（渐进式探索-利用平衡）"""
        if train_embeddings is None or len(train_embeddings) == 0:
            return np.ones(len(predict_embeddings))
        
        # 计算距离
        distances = cosine_distances(predict_embeddings, train_embeddings)
        distance_to_train = np.mean(distances, axis=1)
        
        # 计算alpha_d（距离权重指数）
        DISTANCE_EXPLORATION_ITER = 5
        DISTANCE_EXPLOITATION_ITER = 10
        
        if iteration < DISTANCE_EXPLORATION_ITER:
            # 早期：奖励远距离（探索）
            alpha_d = 1.0 - 0.2 * iteration
        elif iteration < DISTANCE_EXPLOITATION_ITER:
            # 中期：逐渐从探索转向利用
            alpha_d = -0.3 * (iteration - DISTANCE_EXPLORATION_ITER - 1) / (
                DISTANCE_EXPLOITATION_ITER - DISTANCE_EXPLORATION_ITER - 1
            )
        else:
            # 后期：奖励近距离（利用）
            alpha_d = -0.3 - 0.2 * min((iteration - DISTANCE_EXPLOITATION_ITER) / 5.0, 1.0)
        
        # 归一化距离
        distance_norm = (distance_to_train - distance_to_train.min()) / (
            distance_to_train.max() - distance_to_train.min() + 1e-8
        )
        
        # 计算距离权重
        if abs(alpha_d) < 1e-6:
            distance_boost = np.ones(len(distance_norm))
        else:
            distance_boost = (distance_norm + 1e-8) ** alpha_d
        
        # 归一化范围
        if alpha_d > 0:
            boost_min, boost_max = 0.5, 1.5
        else:
            boost_min, boost_max = 0.7, 1.3
        
        if distance_boost.max() > distance_boost.min():
            distance_boost_norm = boost_min + (boost_max - boost_min) * (
                distance_boost - distance_boost.min()
            ) / (distance_boost.max() - distance_boost.min() + 1e-8)
        else:
            distance_boost_norm = np.ones(len(distance_boost))
        
        return distance_boost_norm
    
    def calculate_gamma_t(self, iteration, hit_rate_history, total_hits, 
                         current_phase="Phase I"):
        """计算动态γ(t)"""
        TARGET_HIT_RATE = self.sampling_config.target_hit_rate
        H_TARGET = self.sampling_config.h_target
        
        if current_phase == "Phase II":
            # Phase II: 动态γ(t)，但设置更高的下限
            if total_hits < H_TARGET:
                gamma_min = 0.35
            else:
                gamma_min = 0.25
            
            if iteration >= 2 and len(hit_rate_history) >= 3:
                hit_rate_ma = np.mean(hit_rate_history[-3:])
            elif iteration >= 1 and len(hit_rate_history) >= 1:
                hit_rate_ma = hit_rate_history[-1] if len(hit_rate_history) >= 1 else 0.0
            else:
                hit_rate_ma = 0.0
            
            gamma_base = 0.40
            hr_error = hit_rate_ma - TARGET_HIT_RATE
            gamma_t = gamma_base - 0.3 * hr_error
            gamma_t = max(gamma_min, min(0.50, gamma_t))
        else:
            # Phase I: 动态γ(t)控制律
            if total_hits < H_TARGET:
                gamma_min = 0.5
            else:
                gamma_min = 0.0
            
            # 简化的控制律
            if iteration >= 2 and len(hit_rate_history) >= 3:
                hit_rate_ma = np.mean(hit_rate_history[-3:])
            elif iteration >= 1 and len(hit_rate_history) >= 1:
                hit_rate_ma = hit_rate_history[-1]
            else:
                hit_rate_ma = 0.0
            
            gamma_base = 0.35
            hr_error = hit_rate_ma - TARGET_HIT_RATE
            gamma_t = gamma_base - 1.0 * hr_error
            gamma_t = max(gamma_min, min(0.60, gamma_t))
        
        return gamma_t
    
    def calculate_yc_al_score(self, entropies, novelty, yield_field, w_novelty,
                            alpha, beta, gamma, current_phase="Phase I"):
        """计算YC-AL评分 score(x) = U(x)^α · N(x)^β · Y(x)^γ · w_N(x)"""
        # 归一化
        U_norm = (entropies - entropies.min()) / (entropies.max() - entropies.min() + 1e-8)
        N_norm = (novelty - novelty.min()) / (novelty.max() - novelty.min() + 1e-8)
        Y_norm = (yield_field - yield_field.min()) / (yield_field.max() - yield_field.min() + 1e-8)
        
        # 计算基础评分
        if current_phase == "Phase II":
            # Phase II: 使用w_N(x)替代N(x)
            base_score = ((U_norm + 1e-8) ** alpha * 
                          (w_novelty + 1e-8) ** beta * 
                          (Y_norm + 1e-8) ** gamma)
        else:
            # Phase I: 使用N(x)和w_N(x)
            base_score = ((U_norm + 1e-8) ** alpha * 
                          (N_norm + 1e-8) ** beta * 
                          (Y_norm + 1e-8) ** gamma * 
                          w_novelty)
        
        return base_score
    
    def sample(self, predict_data: pd.DataFrame, predictions: Dict[str, np.ndarray],
              train_embeddings: Optional[np.ndarray] = None,
              known_positive_embeddings: Optional[np.ndarray] = None,
              iteration: int = 0, batch_size: int = 300,
              current_phase: str = "Phase I",
              hit_rate_history: List[float] = None,
              total_hits: int = 0) -> Tuple[pd.DataFrame, Dict]:
        """
        采样：使用YC-AL策略选择样本
        
        Returns:
            selected_samples: 选择的样本
            sampling_info: 采样信息（参数、指标等）
        """
        print(f"\n📊 YC-AL采样（迭代 {iteration + 1}，Phase {current_phase}）...")
        
        # 获取预测结果
        probs_100 = predictions['probs_100']
        probs_120 = predictions['probs_120']
        probs_140 = predictions['probs_140']
        probs_160 = predictions['probs_160']
        entropies = predictions['entropies']
        embeddings = predictions['embeddings']
        
        # 计算活性场
        yield_field = self.calculate_yield(probs_100, probs_120, probs_140, probs_160)
        print(f"  Y(x)范围: [{yield_field.min():.4f}, {yield_field.max():.4f}], 均值: {yield_field.mean():.4f}")
        
        # 计算新颖性
        novelty = self.calculate_novelty(embeddings, known_positive_embeddings)
        print(f"  N(x)范围: [{novelty.min():.4f}, {novelty.max():.4f}], 均值: {novelty.mean():.4f}")
        
        # 计算新颖性软权重
        w_novelty = self.calculate_novelty_soft_weight(novelty)
        print(f"  w_N(x)范围: [{w_novelty.min():.4f}, {w_novelty.max():.4f}], 均值: {w_novelty.mean():.4f}")
        
        # 计算距离权重
        distance_boost = self.calculate_distance_boost(embeddings, train_embeddings, iteration)
        print(f"  距离权重范围: [{distance_boost.min():.4f}, {distance_boost.max():.4f}], 均值: {distance_boost.mean():.4f}")
        
        # 计算γ(t)
        if hit_rate_history is None:
            hit_rate_history = []
        gamma_t = self.calculate_gamma_t(iteration, hit_rate_history, total_hits, current_phase)
        print(f"  γ(t): {gamma_t:.4f}")
        
        # 获取阶段参数
        if current_phase == "Phase II":
            alpha = self.sampling_config.alpha_phase2
            beta = self.sampling_config.beta_phase2
            gamma = self.sampling_config.gamma_phase2
        else:
            alpha = self.sampling_config.alpha_phase1
            beta = self.sampling_config.beta_phase1
            gamma = gamma_t  # Phase I使用动态γ(t)
        
        print(f"  参数: α={alpha:.2f}, β={beta:.2f}, γ={gamma:.4f}")
        
        # 计算YC-AL评分
        yc_al_scores = self.calculate_yc_al_score(
            entropies, novelty, yield_field, w_novelty,
            alpha, beta, gamma, current_phase
        )
        
        # 应用距离权重
        yc_al_scores = yc_al_scores * distance_boost
        
        print(f"  YC-AL score范围: [{yc_al_scores.min():.4f}, {yc_al_scores.max():.4f}], 均值: {yc_al_scores.mean():.4f}")
        
        # 选择top-K样本
        top_k = min(batch_size, len(predict_data))
        top_indices = np.argsort(yc_al_scores)[::-1][:top_k]
        selected_samples = predict_data.iloc[top_indices].copy()
        
        # 添加预测信息
        selected_samples['YC_AL_Score'] = yc_al_scores[top_indices]
        selected_samples['Prob_100'] = probs_100[top_indices]
        selected_samples['Prob_120'] = probs_120[top_indices]
        selected_samples['Prob_140'] = probs_140[top_indices]
        selected_samples['Prob_160'] = probs_160[top_indices]
        selected_samples['Entropy'] = entropies[top_indices]
        selected_samples['Novelty'] = novelty[top_indices]
        selected_samples['Yield'] = yield_field[top_indices]
        
        print(f"✓ 已选择 {len(selected_samples)} 个样本")
        
        # 采样信息
        sampling_info = {
            'iteration': iteration + 1,
            'phase': current_phase,
            'batch_size': len(selected_samples),
            'alpha': alpha,
            'beta': beta,
            'gamma': gamma,
            'gamma_t': gamma_t,
            'yc_al_score_range': [float(yc_al_scores.min()), float(yc_al_scores.max())],
            'yc_al_score_mean': float(yc_al_scores.mean())
        }
        
        return selected_samples, sampling_info



