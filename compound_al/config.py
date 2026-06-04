"""
配置模块
"""
import torch
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    """模型配置"""
    chemberta_model_name: str = "DeepChem/ChemBERTa-77M-MLM"
    embedding_dim: int = 384
    dropout: float = 0.3
    max_length: int = 256


@dataclass
class TrainingConfig:
    """训练配置"""
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    num_epochs: int = 200
    batch_size: int = 32
    num_workers: int = 4
    warmup_ratio: float = 0.05
    n_splits: int = 5  # KFold交叉验证
    early_stopping_patience: int = 30
    early_stopping_min_delta: float = 0.0001
    device: Optional[torch.device] = None
    
    def __post_init__(self):
        if self.device is None:
            self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


@dataclass
class LossConfig:
    """损失函数配置"""
    weight_bce: float = 1.0
    weight_ordinal: float = 0.5
    entropy_weight: float = 0.0
    temperature: float = 15.0  # 初始温度
    beta_weight: float = 1.0


@dataclass
class PhaseConfig:
    """阶段配置"""
    phase_i_budget: int = 2500
    phase_ii_budget: int = 800
    phase_iii_budget: int = 200
    phase_i_batch_size: int = 300
    phase_ii_batch_size: int = 280
    phase_i_tau: float = 10.0
    phase_ii_tau: float = 20.0


@dataclass
class GnepropConfig:
    """GNEprop subprocess settings."""
    gneprop_root: str = "/data/soft/gneprop"
    conda_env: str = "gneprop"
    supervised_release_root: str = "vendor/gneprop/models/20250801-182534"
    supervised_pretrain_fold: int = 0
    max_epochs: int = 100
    gpus: int = 1
    train_batch_size: int = 32


@dataclass
class TripleModelConfig:
    """ChemBERTa + GNEprop + RF triple-model AL."""
    enabled: bool = True
    advanced_selection: bool = True
    fusion_mode: str = "logit_sum"
    fusion_w_cb: float = 1.0
    fusion_w_gn: float = 1.0
    fusion_w_rf: float = 1.0
    portfolio_fracs: tuple = (0.72, 0.14, 0.14)
    quantile_gamma: float = 0.10
    use_quantile_mask: bool = True
    mmr_lambda: float = 0.58
    mmr_pool_mult: int = 5
    iter_schedule: bool = True
    schedule_early_end: int = 8
    schedule_ramp: int = 5
    schedule_early_portfolio: tuple = (0.46, 0.28, 0.26)
    schedule_early_mmr: float = 0.38
    schedule_early_ya_rel: float = 0.24
    schedule_early_qgamma: float = 0.14
    late_ya_rel: float = 0.12
    shortfall_shrink: bool = True
    shortfall_q: float = 0.82
    shortfall_min_frac: float = 0.18
    shortfall_floor_frac: float = 0.62
    gn_residual_weight: float = 0.15
    novelty_w_cb: float = 1.0
    novelty_w_rf: float = 1.0
    novelty_w_gn: float = 1.0
    rf_soft_tau: float = 15.0
    rf_n_estimators: int = 500
    rf_pos_threshold: float = 0.5
    cb_pos_threshold: float = 0.1742
    gn_pos_threshold: float = 0.5
    triple_strict_start_iter: int = 4
    rf_soft_rank_weight: float = 0.35
    selection_backfill: bool = True


@dataclass
class SamplingConfig:
    """采样配置"""
    # YC-AL参数
    alpha_phase1: float = 0.5
    beta_phase1: float = 0.3
    alpha_phase2: float = 0.7
    beta_phase2: float = 0.8
    gamma_phase2: float = 0.5
    
    # Novelty配置
    novelty_mean: float = 0.65
    novelty_std: float = 0.18
    novelty_min: float = 0.55
    novelty_max: float = 0.75
    
    # 目标Hit Rate
    target_hit_rate: float = 0.30
    h_target: int = 800


@dataclass
class Config:
    """总配置"""
    model: ModelConfig = None
    training: TrainingConfig = None
    loss: LossConfig = None
    phase: PhaseConfig = None
    sampling: SamplingConfig = None
    gneprop: GnepropConfig = None
    triple: TripleModelConfig = None
    
    def __post_init__(self):
        if self.model is None:
            self.model = ModelConfig()
        if self.training is None:
            self.training = TrainingConfig()
        if self.loss is None:
            self.loss = LossConfig()
        if self.phase is None:
            self.phase = PhaseConfig()
        if self.sampling is None:
            self.sampling = SamplingConfig()
        if self.gneprop is None:
            self.gneprop = GnepropConfig()
        if self.triple is None:
            self.triple = TripleModelConfig()
    
    @classmethod
    def from_dict(cls, config_dict: dict):
        """从字典创建配置"""
        triple_raw = config_dict.get("triple", {})
        if "portfolio_fracs" in triple_raw and isinstance(triple_raw["portfolio_fracs"], list):
            triple_raw = {**triple_raw, "portfolio_fracs": tuple(triple_raw["portfolio_fracs"])}
        if "schedule_early_portfolio" in triple_raw and isinstance(triple_raw["schedule_early_portfolio"], list):
            triple_raw = {
                **triple_raw,
                "schedule_early_portfolio": tuple(triple_raw["schedule_early_portfolio"]),
            }
        return cls(
            model=ModelConfig(**config_dict.get('model', {})),
            training=TrainingConfig(**config_dict.get('training', {})),
            loss=LossConfig(**config_dict.get('loss', {})),
            phase=PhaseConfig(**config_dict.get('phase', {})),
            sampling=SamplingConfig(**config_dict.get('sampling', {})),
            gneprop=GnepropConfig(**config_dict.get('gneprop', {})),
            triple=TripleModelConfig(**triple_raw),
        )
    
    def to_dict(self):
        """转换为字典（处理device类型）"""
        training_dict = self.training.__dict__.copy()
        # 将device转换为字符串
        if 'device' in training_dict and training_dict['device'] is not None:
            training_dict['device'] = str(training_dict['device'])
        
        return {
            'model': self.model.__dict__,
            'training': training_dict,
            'loss': self.loss.__dict__,
            'phase': self.phase.__dict__,
            'sampling': self.sampling.__dict__,
            'gneprop': self.gneprop.__dict__,
            'triple': self.triple.__dict__,
        }

