"""
训练器模块
"""
from __future__ import annotations

import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from transformers import AutoTokenizer

from .models import MultiThresholdClassifier
from .losses import UAOSTLoss
from .dataset import SMILESDataset, custom_collate_fn
from .utils import generate_soft_labels, convert_to_native_types


def find_best_threshold_f1(probs, labels, thresholds=None):
    """找到使F1最大化的阈值"""
    if thresholds is None:
        thresholds = np.concatenate([
            np.arange(0.01, 0.1, 0.01),
            np.arange(0.1, 0.9, 0.05),
            np.arange(0.9, 1.0, 0.01)
        ])
    
    best_f1 = -1
    best_threshold = 0.5
    best_precision = 0.0
    best_recall = 0.0
    
    for threshold in thresholds:
        preds = (probs >= threshold).astype(int)
        try:
            p = precision_score(labels, preds, zero_division=0)
            r = recall_score(labels, preds, zero_division=0)
            f1 = f1_score(labels, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
                best_precision = p
                best_recall = r
        except:
            continue
    
    return best_threshold, best_f1, best_precision, best_recall


class Trainer:
    """训练器类：处理模型训练、验证和保存"""
    
    def __init__(self, config, device=None):
        self.config = config
        self.device = device or config.training.device
        self.tokenizer = AutoTokenizer.from_pretrained(config.model.chemberta_model_name)
        
    def create_model(self):
        """创建模型"""
        model = MultiThresholdClassifier(
            chemberta_model_name=self.config.model.chemberta_model_name,
            embedding_dim=self.config.model.embedding_dim,
            dropout=self.config.model.dropout
        ).to(self.device)
        return model
    
    def create_loss(self, temperature=None, entropy_weight=0.0):
        """创建损失函数"""
        if temperature is None:
            temperature = self.config.loss.temperature
        return UAOSTLoss(
            weight_bce=self.config.loss.weight_bce,
            weight_ordinal=self.config.loss.weight_ordinal,
            entropy_weight=entropy_weight,
            temperature=temperature,
            beta_weight=self.config.loss.beta_weight
        )
    
    def prepare_data(self, train_data: pd.DataFrame, use_soft_labels: bool = True):
        """准备训练数据"""
        smiles_list = train_data['Smiles'].tolist()
        
        # 生成软标签或硬标签
        if 'Inhibition Rate' in train_data.columns and use_soft_labels:
            labels_100 = train_data['Inhibition Rate'].apply(
                lambda x: generate_soft_labels(x, 100, self.config.loss.temperature)
            ).tolist()
            labels_120 = train_data['Inhibition Rate'].apply(
                lambda x: generate_soft_labels(x, 120, self.config.loss.temperature)
            ).tolist()
            labels_140 = train_data['Inhibition Rate'].apply(
                lambda x: generate_soft_labels(x, 140, self.config.loss.temperature)
            ).tolist()
            labels_160 = train_data['Inhibition Rate'].apply(
                lambda x: generate_soft_labels(x, 160, self.config.loss.temperature)
            ).tolist()
        else:
            # 硬标签
            labels_100 = (train_data['Inhibition Rate'] > 100).astype(int).tolist()
            labels_120 = (train_data['Inhibition Rate'] > 120).astype(int).tolist()
            labels_140 = (train_data['Inhibition Rate'] > 140).astype(int).tolist()
            labels_160 = (train_data['Inhibition Rate'] > 160).astype(int).tolist()
        
        return smiles_list, labels_100, labels_120, labels_140, labels_160
    
    def create_dataloader(self, smiles_list, labels_100, labels_120, labels_140, labels_160,
                         batch_size=None, shuffle=True):
        """创建DataLoader"""
        if batch_size is None:
            batch_size = self.config.training.batch_size
        
        # 创建自定义数据集
        class MultiLabelDataset(SMILESDataset):
            def __getitem__(self, idx):
                item = super().__getitem__(idx)
                item['label_100'] = labels_100[idx]
                item['label_120'] = labels_120[idx]
                item['label_140'] = labels_140[idx]
                item['label_160'] = labels_160[idx]
                return item
        
        dataset = MultiLabelDataset(
            smiles_list, labels_100, self.tokenizer, 
            max_length=self.config.model.max_length
        )
        
        def multilabel_collate_fn(batch):
            result = custom_collate_fn(batch)
            result['label_100'] = torch.tensor([item['label_100'] for item in batch], dtype=torch.float32)
            result['label_120'] = torch.tensor([item['label_120'] for item in batch], dtype=torch.float32)
            result['label_140'] = torch.tensor([item['label_140'] for item in batch], dtype=torch.float32)
            result['label_160'] = torch.tensor([item['label_160'] for item in batch], dtype=torch.float32)
            return result
        
        return DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle,
            collate_fn=multilabel_collate_fn,
            num_workers=self.config.training.num_workers
        )
    
    def train_fold(self, model, train_loader, val_loader, criterion, iteration=0):
        """训练单个fold"""
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay
        )
        
        total_steps = len(train_loader) * self.config.training.num_epochs
        warmup_steps = int(total_steps * self.config.training.warmup_ratio)
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0, end_factor=0.1, total_iters=total_steps
        )
        
        best_val_f1 = -1
        best_epoch = -1
        patience_counter = 0
        best_val_metrics = None
        best_state = None
        
        for epoch in range(self.config.training.num_epochs):
            # 训练
            model.train()
            for batch in train_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                optimizer.zero_grad()
                outputs = model(input_ids, attention_mask)
                logits_100, logits_120, logits_140, logits_160 = outputs
                
                # 获取软标签
                soft_labels_100 = batch['label_100'].to(self.device)
                soft_labels_120 = batch['label_120'].to(self.device)
                soft_labels_140 = batch['label_140'].to(self.device)
                soft_labels_160 = batch['label_160'].to(self.device)
                
                # 计算损失
                is_pseudo = torch.full((len(soft_labels_100),), iteration > 0, 
                                     device=self.device, dtype=torch.bool)
                loss, loss_dict = criterion(
                    [logits_100, logits_120, logits_140, logits_160],
                    soft_labels_100, soft_labels_120, soft_labels_140, soft_labels_160,
                    is_pseudo_label=is_pseudo
                )
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
            
            # 验证
            val_metrics = self.validate(model, val_loader)
            val_f1 = val_metrics.get('best_f1', 0.0)
            
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch + 1
                patience_counter = 0
                best_val_metrics = val_metrics
                best_state = model.state_dict()
            else:
                patience_counter += 1
            
            if patience_counter >= self.config.training.early_stopping_patience:
                break
        
        return best_state, best_val_metrics, best_epoch
    
    def validate(self, model, val_loader):
        """验证模型"""
        model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        all_soft_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels_100 = batch['label_100'].to(self.device)
                
                outputs = model(input_ids, attention_mask)
                logits_100, _, _, _ = outputs
                probs = torch.softmax(logits_100, dim=1)[:, 1]
                
                if labels_100.dtype == torch.float32:
                    all_probs.extend(probs.cpu().numpy())
                    all_soft_labels.extend(labels_100.cpu().numpy())
                    preds = (probs > 0.5).long().cpu().numpy()
                    hard_labels = (labels_100 > 0.5).long().cpu().numpy()
                    all_preds.extend(preds.astype(np.int32).tolist())
                    all_labels.extend(hard_labels.astype(np.int32).tolist())
                else:
                    preds = (probs > 0.5).long().cpu().numpy()
                    labels_np = labels_100.cpu().numpy()
                    all_preds.extend(preds.astype(np.int32).tolist())
                    all_labels.extend(labels_np.astype(np.int32).tolist())
                    all_probs.extend(probs.cpu().numpy())
        
        all_probs_arr = np.array(all_probs)
        all_labels_arr = np.array(all_labels, dtype=int)
        
        # 找到最佳阈值
        best_threshold, best_f1, best_precision, best_recall = find_best_threshold_f1(
            all_probs_arr, all_labels_arr
        )
        
        metrics = {
            'best_f1': best_f1,
            'best_threshold': best_threshold,
            'best_precision': best_precision,
            'best_recall': best_recall,
            'best_accuracy': accuracy_score(all_labels_arr, (all_probs_arr >= best_threshold).astype(int))
        }
        
        if len(all_soft_labels) > 0:
            metrics['mse'] = np.mean((all_probs_arr - np.array(all_soft_labels)) ** 2)
            metrics['mae'] = np.mean(np.abs(all_probs_arr - np.array(all_soft_labels)))
        
        try:
            metrics['roc_auc'] = roc_auc_score(all_labels_arr, all_probs_arr)
        except:
            metrics['roc_auc'] = 0.0
        
        return metrics
    
    def train(
        self,
        train_data: pd.DataFrame,
        iteration: int = 0,
        use_soft_labels: bool = True,
        temperature: float = None,
        init_checkpoint: str | None = None,
    ) -> Tuple[torch.nn.Module, Dict]:
        """
        训练模型（KFold交叉验证）
        
        Returns:
            best_model: 最佳模型
            metrics: 训练指标
        """
        print(f"\n🔄 开始训练（迭代 {iteration + 1}）...")
        if init_checkpoint:
            print(f"  ↳ 从 checkpoint 继续训练: {init_checkpoint}")
        
        # 准备数据
        smiles_list, labels_100, labels_120, labels_140, labels_160 = self.prepare_data(
            train_data, use_soft_labels
        )
        
        # KFold交叉验证
        kfold = KFold(n_splits=self.config.training.n_splits, shuffle=True, random_state=42)
        best_fold_score = -1
        best_fold_model = None
        all_metrics = []
        
        for fold, (train_idx, val_idx) in enumerate(kfold.split(smiles_list)):
            print(f"\n  Fold {fold + 1}/{self.config.training.n_splits}")
            
            # 创建fold数据
            train_smiles = [smiles_list[i] for i in train_idx]
            train_labels_100 = [labels_100[i] for i in train_idx]
            train_labels_120 = [labels_120[i] for i in train_idx]
            train_labels_140 = [labels_140[i] for i in train_idx]
            train_labels_160 = [labels_160[i] for i in train_idx]
            
            val_smiles = [smiles_list[i] for i in val_idx]
            val_labels_100 = [labels_100[i] for i in val_idx]
            val_labels_120 = [labels_120[i] for i in val_idx]
            val_labels_140 = [labels_140[i] for i in val_idx]
            val_labels_160 = [labels_160[i] for i in val_idx]
            
            # 创建DataLoader
            train_loader = self.create_dataloader(
                train_smiles, train_labels_100, train_labels_120, 
                train_labels_140, train_labels_160, shuffle=True
            )
            val_loader = self.create_dataloader(
                val_smiles, val_labels_100, val_labels_120,
                val_labels_140, val_labels_160, shuffle=False
            )
            
            # 创建模型和损失函数
            model = self.create_model()
            if init_checkpoint and os.path.isfile(init_checkpoint):
                ckpt = torch.load(init_checkpoint, map_location=self.device)
                state = ckpt.get("model_state_dict", ckpt)
                model.load_state_dict(state, strict=False)
            criterion = self.create_loss(temperature=temperature)
            
            # 训练
            best_state, val_metrics, best_epoch = self.train_fold(
                model, train_loader, val_loader, criterion, iteration
            )
            
            print(f"    最佳Epoch: {best_epoch}, Best F1: {val_metrics['best_f1']:.4f}")
            all_metrics.append(val_metrics)
            
            if val_metrics['best_f1'] > best_fold_score:
                best_fold_score = val_metrics['best_f1']
                best_fold_model = best_state
        
        # 使用最佳 fold 的权重
        best_model = self.create_model()
        best_model.load_state_dict(best_fold_model)
        best_model.eval()
        
        # 计算平均指标
        avg_metrics = {
            'best_f1': np.mean([m['best_f1'] for m in all_metrics]),
            'best_precision': np.mean([m['best_precision'] for m in all_metrics]),
            'best_recall': np.mean([m['best_recall'] for m in all_metrics]),
            'roc_auc': np.mean([m.get('roc_auc', 0.0) for m in all_metrics])
        }
        
        print(f"\n✓ 训练完成，平均Best F1: {avg_metrics['best_f1']:.4f}")
        
        return best_model, avg_metrics
    
    def predict(self, model, predict_data: pd.DataFrame) -> Dict[str, np.ndarray]:
        """预测"""
        print(f"\n🔮 开始预测: {len(predict_data)} 个样本...")
        
        smiles_list = predict_data['Smiles'].tolist()
        dataset = SMILESDataset(
            smiles_list, [0] * len(smiles_list), self.tokenizer,
            max_length=self.config.model.max_length
        )
        dataloader = DataLoader(
            dataset, batch_size=self.config.training.batch_size,
            shuffle=False, collate_fn=custom_collate_fn,
            num_workers=self.config.training.num_workers
        )
        
        all_probs_100 = []
        all_probs_120 = []
        all_probs_140 = []
        all_probs_160 = []
        all_entropies = []
        all_embeddings = []
        
        model.eval()
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = model(input_ids, attention_mask)
                logits_100, logits_120, logits_140, logits_160 = outputs
                
                # 计算概率
                probs_100 = torch.softmax(logits_100, dim=1)[:, 1]
                probs_120 = torch.softmax(logits_120, dim=1)[:, 1]
                probs_140 = torch.softmax(logits_140, dim=1)[:, 1]
                probs_160 = torch.softmax(logits_160, dim=1)[:, 1]
                
                # 计算熵
                probs_clipped = torch.clamp(probs_100, min=1e-8, max=1-1e-8)
                entropy = -(probs_clipped * torch.log(probs_clipped) + 
                           (1 - probs_clipped) * torch.log(1 - probs_clipped))
                
                # 提取embeddings
                embeddings = model.extract_embeddings(input_ids, attention_mask)
                
                all_probs_100.extend(probs_100.cpu().numpy())
                all_probs_120.extend(probs_120.cpu().numpy())
                all_probs_140.extend(probs_140.cpu().numpy())
                all_probs_160.extend(probs_160.cpu().numpy())
                all_entropies.extend(entropy.cpu().numpy())
                all_embeddings.extend(embeddings.cpu().numpy())
        
        print(f"✓ 预测完成")
        
        return {
            'probs_100': np.array(all_probs_100),
            'probs_120': np.array(all_probs_120),
            'probs_140': np.array(all_probs_140),
            'probs_160': np.array(all_probs_160),
            'entropies': np.array(all_entropies),
            'embeddings': np.array(all_embeddings)
        }
    
    def save_model(self, model, save_dir: str, iteration: int):
        """保存模型"""
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, f'model_iter_{iteration + 1}.pth')
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': self.config.to_dict(),
            'iteration': iteration + 1
        }, model_path)
        print(f"  ✓ 模型已保存到: {model_path}")
        return model_path



