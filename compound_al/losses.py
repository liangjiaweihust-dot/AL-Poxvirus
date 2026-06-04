"""
损失函数模块
"""
import torch
import torch.nn as nn


class UAOSTLoss(nn.Module):
    """Uncertainty-Aware Ordinal Self-Training Loss
    
    核心创新：
    1. 软阈值标签：y_k = σ((IC - T_k) / τ)，建模实验不确定性
    2. Ordinal Consistency正则：确保 p_100 ≥ p_120 ≥ p_140 ≥ p_160
    3. Entropy正则项：防止mode collapse
    """
    
    def __init__(self, weight_bce=1.0, weight_ordinal=0.5, entropy_weight=0.0, 
                 temperature=20.0, beta_weight=1.0):
        super().__init__()
        self.weight_bce = weight_bce
        self.weight_ordinal = weight_ordinal
        self.entropy_weight = entropy_weight
        self.temperature = temperature
        self.beta_weight = beta_weight
    
    def forward(self, logits_list, soft_labels_100, soft_labels_120, soft_labels_140, soft_labels_160,
                pseudo_label_weights=None, is_pseudo_label=None):
        """
        UA-OST Loss Forward
        
        Args:
            logits_list: list of [batch_size, 2] logits for each threshold (100, 120, 140, 160)
            soft_labels_100/120/140/160: [batch_size] 软阈值标签 y_k = σ((IC - T_k) / τ)
            pseudo_label_weights: [batch_size] 伪标签权重（基于entropy距离）
            is_pseudo_label: [batch_size] bool，标记哪些是伪标签样本
        
        Returns:
            total_loss: 总损失
            loss_dict: 损失字典
        """
        total_loss = 0.0
        loss_dict = {'bce': 0.0, 'ordinal': 0.0, 'entropy': 0.0}
        
        # 1. 为每个阈值计算概率
        probs_list = []
        for logits in logits_list:
            if logits.shape[1] == 2:
                probs = torch.softmax(logits, dim=1)[:, 1]
            else:
                probs = torch.sigmoid(logits.squeeze(-1))
            probs_list.append(probs)
        
        p_100, p_120, p_140, p_160 = probs_list
        
        # 确保soft_labels是float类型
        soft_y_100 = soft_labels_100.float() if isinstance(soft_labels_100, torch.Tensor) else torch.tensor(soft_labels_100, dtype=torch.float32, device=p_100.device)
        soft_y_120 = soft_labels_120.float() if isinstance(soft_labels_120, torch.Tensor) else torch.tensor(soft_labels_120, dtype=torch.float32, device=p_120.device)
        soft_y_140 = soft_labels_140.float() if isinstance(soft_labels_140, torch.Tensor) else torch.tensor(soft_labels_140, dtype=torch.float32, device=p_140.device)
        soft_y_160 = soft_labels_160.float() if isinstance(soft_labels_160, torch.Tensor) else torch.tensor(soft_labels_160, dtype=torch.float32, device=p_160.device)
        
        # 2. BCE损失：学习软标签
        thresholds = [
            (p_100, soft_y_100, 1.0),   # w_100 = 1.0
            (p_120, soft_y_120, 1.2),   # w_120 = 1.2
            (p_140, soft_y_140, 1.5),   # w_140 = 1.5
            (p_160, soft_y_160, 1.8)    # w_160 = 1.8
        ]
        
        bce_total = 0.0
        for probs, soft_labels, weight in thresholds:
            # 样本加权
            if pseudo_label_weights is not None:
                sample_weights = pseudo_label_weights
            else:
                sample_weights = torch.ones_like(probs)
            
            # 确保labels在[0,1]范围内（软标签）
            soft_labels_clipped = torch.clamp(soft_labels, min=0.0, max=1.0)
            probs_clipped = torch.clamp(probs, min=1e-8, max=1-1e-8)
            
            # BCE损失（支持样本加权）
            bce_per_sample = -(soft_labels_clipped * torch.log(probs_clipped) + 
                               (1 - soft_labels_clipped) * torch.log(1 - probs_clipped))
            bce = (bce_per_sample * sample_weights * weight).mean()
            bce_total += bce
            loss_dict['bce'] += bce.item()
        
        # 3. Ordinal Consistency正则：确保 p_100 ≥ p_120 ≥ p_140 ≥ p_160
        ordinal_violation_1 = torch.clamp(p_120 - p_100, min=0.0)
        ordinal_violation_2 = torch.clamp(p_140 - p_120, min=0.0)
        ordinal_violation_3 = torch.clamp(p_160 - p_140, min=0.0)
        
        ordinal_loss = (ordinal_violation_1.mean() + ordinal_violation_2.mean() + ordinal_violation_3.mean()) * self.weight_ordinal
        loss_dict['ordinal'] = ordinal_loss.item()
        
        # 4. Entropy正则项（只对伪标签样本）
        entropy_loss = torch.tensor(0.0, device=p_100.device)
        if self.entropy_weight > 0 and is_pseudo_label is not None and is_pseudo_label.any():
            # 计算平均entropy
            probs_list_clipped = [torch.clamp(p, min=1e-8, max=1-1e-8) for p in probs_list]
            entropy_list = []
            for p in probs_list_clipped:
                h = -(p * torch.log(p) + (1 - p) * torch.log(1 - p))
                entropy_list.append(h)
            avg_entropy = torch.stack(entropy_list).mean(dim=0)
            
            # 只对伪标签样本计算entropy loss
            pseudo_entropy = avg_entropy[is_pseudo_label]
            if len(pseudo_entropy) > 0:
                entropy_loss = -pseudo_entropy.mean() * self.entropy_weight
        
        loss_dict['entropy'] = entropy_loss.item() if isinstance(entropy_loss, torch.Tensor) else entropy_loss
        
        # 总损失
        total_loss = bce_total + ordinal_loss + entropy_loss
        loss_dict['total'] = total_loss.item()
        
        return total_loss, loss_dict



