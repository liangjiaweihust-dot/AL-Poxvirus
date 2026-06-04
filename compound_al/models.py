"""
模型定义模块
"""
import torch
import torch.nn as nn
from transformers import AutoModel


class MultiThresholdClassifier(nn.Module):
    """多ChemBERTa独立模型架构：每个阈值使用独立的ChemBERTa模型，4个头分别对应y>100, y>120, y>140, y>160"""
    
    def __init__(self, chemberta_model_name: str, embedding_dim: int = 384, dropout: float = 0.3):
        super().__init__()
        self.embedding_dim = embedding_dim
        
        # 4个独立的ChemBERTa模型，分别对应4个阈值
        self.chemberta_100 = AutoModel.from_pretrained(chemberta_model_name)
        self.chemberta_120 = AutoModel.from_pretrained(chemberta_model_name)
        self.chemberta_140 = AutoModel.from_pretrained(chemberta_model_name)
        self.chemberta_160 = AutoModel.from_pretrained(chemberta_model_name)
        
        # 每个ChemBERTa对应的分类头
        self.head_100 = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2)  # y > 100
        )
        self.head_120 = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2)  # y > 120
        )
        self.head_140 = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2)  # y > 140
        )
        self.head_160 = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2)  # y > 160
        )
    
    def forward(self, input_ids, attention_mask, freeze_head_bc=False):
        """
        返回4个头的logits
        
        Args:
            input_ids: tokenized input
            attention_mask: attention mask
            freeze_head_bc: 是否冻结Head B/C/D（兼容性参数）
        
        Returns:
            list of logits: [logits_100, logits_120, logits_140, logits_160]
        """
        # 4个独立的ChemBERTa特征提取
        emb_100 = self._extract_embedding(self.chemberta_100, input_ids, attention_mask)
        emb_120 = self._extract_embedding(self.chemberta_120, input_ids, attention_mask)
        emb_140 = self._extract_embedding(self.chemberta_140, input_ids, attention_mask)
        emb_160 = self._extract_embedding(self.chemberta_160, input_ids, attention_mask)
        
        # 分类头
        logits_100 = self.head_100(emb_100)
        if freeze_head_bc:
            logits_120 = logits_100.detach().clone()
            logits_140 = logits_100.detach().clone()
            logits_160 = logits_100.detach().clone()
        else:
            logits_120 = self.head_120(emb_120)
            logits_140 = self.head_140(emb_140)
            logits_160 = self.head_160(emb_160)
        
        return [logits_100, logits_120, logits_140, logits_160]
    
    def _extract_embedding(self, chemberta, input_ids, attention_mask):
        """提取ChemBERTa的embedding"""
        outputs = chemberta(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            return outputs.pooler_output
        else:
            last_hidden = outputs.last_hidden_state
            attention_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
            return (last_hidden * attention_mask_expanded).sum(1) / attention_mask_expanded.sum(1).clamp(min=1e-9)
    
    def extract_embeddings(self, input_ids, attention_mask):
        """
        提取ChemBERTa embeddings（用于计算N(x) novelty）
        使用最高阈值ChemBERTa的特征（最精准）
        
        Returns:
            embeddings: [batch_size, embedding_dim] ChemBERTa embeddings
        """
        with torch.no_grad():
            embeddings = self._extract_embedding(self.chemberta_160, input_ids, attention_mask)
            # 检测并修复NaN/Inf值
            if torch.isnan(embeddings).any() or torch.isinf(embeddings).any():
                embeddings = torch.nan_to_num(embeddings, nan=0.0, posinf=1.0, neginf=-1.0)
        return embeddings



