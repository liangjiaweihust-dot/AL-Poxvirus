from __future__ import annotations

import os
import json
import numpy as np
import pandas as pd
import torch
from datetime import datetime
from typing import Tuple, List
from transformers import AutoTokenizer, AutoModel

from .utils import save_json


class ColdStart:
    """冷启动：三段式选择初始500个样本"""
    
    def __init__(self, model_name: str = "DeepChem/ChemBERTa-77M-MLM", 
                 device: torch.device = None, max_length: int = 256):
        self.model_name = model_name
        self.max_length = max_length
        
        if device is None:
            self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        # 初始化tokenizer和model
        print(f"🔧 初始化ChemBERTa模型: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
    
    def extract_features(self, smiles_list: List[str], batch_size: int = 32) -> np.ndarray:
        """提取ChemBERTa特征"""
        print(f"📊 提取特征: {len(smiles_list)} 个SMILES...")
        all_features = []
        
        for i in range(0, len(smiles_list), batch_size):
            batch_smiles = smiles_list[i:i+batch_size]
            encoded = self.tokenizer(
                batch_smiles,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt'
            )
            
            with torch.no_grad():
                input_ids = encoded['input_ids'].to(self.device)
                attention_mask = encoded['attention_mask'].to(self.device)
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                features = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                all_features.extend(features)
            
            if (i + batch_size) % 1000 == 0:
                print(f"  已处理 {i + batch_size}/{len(smiles_list)} 个样本")
        
        return np.array(all_features)
    
    def farthest_point_sampling(self, features: np.ndarray, n_samples: int, 
                                initial_idx: int = None) -> List[int]:
        """最远点采样：保证采样点之间的空间距离最大化"""
        n_total = len(features)
        if n_samples >= n_total:
            return list(range(n_total))
        
        selected_indices = []
        if initial_idx is None:
            np.random.seed(42)
            selected_indices.append(np.random.randint(0, n_total))
        else:
            selected_indices.append(initial_idx)
        
        distances = np.full(n_total, np.inf)
        
        for _ in range(n_samples - 1):
            last_selected = features[selected_indices[-1]]
            new_distances = np.linalg.norm(features - last_selected, axis=1)
            distances = np.minimum(distances, new_distances)
            farthest_idx = np.argmax(distances)
            selected_indices.append(farthest_idx)
            distances[farthest_idx] = 0
        
        return selected_indices
    
    def stage0a_chemical_space_coverage(self, df: pd.DataFrame, features: np.ndarray, 
                                        n_samples: int = 200) -> Tuple[pd.DataFrame, List]:
        """Stage 0A: 化学空间覆盖 - k-medoids/FPS"""
        print(f"\nStage 0A: 化学空间覆盖（{n_samples}个样本，k-medoids/FPS）...")
        
        try:
            from sklearn_extra.cluster import KMedoids
            kmedoids = KMedoids(n_clusters=n_samples, random_state=42, method='pam')
            kmedoids.fit(features)
            stage0a_indices = [df.index[i] for i in kmedoids.medoid_indices_]
            print(f"  ✓ 使用k-medoids选择{len(stage0a_indices)}个medoids")
        except ImportError:
            print("  ⚠️  sklearn-extra不可用，改用FPS选择样本")
            fps_indices = self.farthest_point_sampling(features, n_samples)
            stage0a_indices = [df.index[i] for i in fps_indices]
        
        stage0a_data = df.loc[stage0a_indices].copy()
        print(f"  ✓ Stage 0A: {len(stage0a_data)} 个样本")
        if 'Inhibition Rate' in stage0a_data.columns:
            hits = (stage0a_data['Inhibition Rate'] > 100).sum()
            print(f"    抑制率>100: {hits} 个 ({hits/len(stage0a_data)*100:.2f}%)")
        
        return stage0a_data, stage0a_indices
    
    def stage0b_extreme_structures(self, df: pd.DataFrame, features: np.ndarray,
                                   remaining_indices: List, n_samples: int = 150) -> Tuple[pd.DataFrame, List]:
        """Stage 0B: 极端结构 - embedding边缘（高Mahalanobis距离）"""
        print(f"\nStage 0B: 极端结构（{n_samples}个样本，高Mahalanobis距离）...")
        
        try:
            from scipy.spatial.distance import mahalanobis
            from scipy.linalg import inv
            
            # 计算所有样本的均值和协方差矩阵
            mean_features = features.mean(axis=0)
            cov_matrix = np.cov(features.T)
            
            # 避免奇异矩阵
            cov_matrix += np.eye(cov_matrix.shape[0]) * 1e-6
            inv_cov = inv(cov_matrix)
            
            # 计算每个剩余样本的Mahalanobis距离
            mahalanobis_distances = []
            for idx in remaining_indices:
                feat_idx = df.index.get_loc(idx)
                feature = features[feat_idx]
                try:
                    dist = mahalanobis(feature, mean_features, inv_cov)
                    mahalanobis_distances.append((idx, dist))
                except:
                    # 如果计算失败，使用欧氏距离
                    dist = np.linalg.norm(feature - mean_features)
                    mahalanobis_distances.append((idx, dist))
            
            # 选择距离最大的n_samples个
            mahalanobis_distances.sort(key=lambda x: x[1], reverse=True)
            stage0b_indices = [idx for idx, _ in mahalanobis_distances[:n_samples]]
            print(f"  ✓ 使用Mahalanobis距离选择{len(stage0b_indices)}个极端结构样本")
        except Exception as e:
            print(f"  ⚠️  Mahalanobis距离计算失败: {e}，改用FPS选择样本")
            remaining_features = features[[df.index.get_loc(i) for i in remaining_indices]]
            fps_indices = self.farthest_point_sampling(remaining_features, n_samples)
            stage0b_indices = [remaining_indices[i] for i in fps_indices]
        
        stage0b_data = df.loc[stage0b_indices].copy()
        print(f"  ✓ Stage 0B: {len(stage0b_data)} 个样本")
        if 'Inhibition Rate' in stage0b_data.columns:
            hits = (stage0b_data['Inhibition Rate'] > 100).sum()
            print(f"    抑制率>100: {hits} 个 ({hits/len(stage0b_data)*100:.2f}%)")
        
        return stage0b_data, stage0b_indices
    
    def stage0c_random(self, df: pd.DataFrame, remaining_indices: List, 
                      n_samples: int = 150) -> Tuple[pd.DataFrame, List]:
        """Stage 0C: 低置信随机 - 完全随机采样"""
        print(f"\nStage 0C: 低置信随机（{n_samples}个样本，完全随机）...")
        
        np.random.seed(42)
        if len(remaining_indices) >= n_samples:
            stage0c_indices = np.random.choice(remaining_indices, size=n_samples, replace=False).tolist()
        else:
            stage0c_indices = remaining_indices.copy()
        
        stage0c_data = df.loc[stage0c_indices].copy()
        print(f"  ✓ Stage 0C: {len(stage0c_data)} 个样本（完全随机）")
        if 'Inhibition Rate' in stage0c_data.columns:
            hits = (stage0c_data['Inhibition Rate'] > 100).sum()
            print(f"    抑制率>100: {hits} 个 ({hits/len(stage0c_data)*100:.2f}%)")
        
        return stage0c_data, stage0c_indices
    
    def run(self, df: pd.DataFrame, output_dir: str = "iterations_results",
            stage0a_n: int = 200, stage0b_n: int = 150, stage0c_n: int = 150,
            feature_matrix: np.ndarray | None = None,
            fusion_parts: list[str] | None = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        运行冷启动
        
        Args:
            df: 输入数据（必须包含Catalog Number, Smiles）
            output_dir: 输出目录
            stage0a_n: Stage 0A样本数
            stage0b_n: Stage 0B样本数
            stage0c_n: Stage 0C样本数
        
        Returns:
            train_data: 训练数据（500个样本）
            predict_data: 待预测数据
        """
        print("\n" + "="*80)
        print("M³-AL Phase 0：统计最优探索设计（冷启动）")
        print("="*80)
        
        # 检查必需的列
        required_cols = ['Catalog Number', 'Smiles']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"缺少必需的列: {missing_cols}")
        
        # 提取特征（或外部传入融合矩阵）
        if feature_matrix is not None:
            all_features = np.asarray(feature_matrix, dtype=np.float64)
            print(f"✓ 使用外部融合特征矩阵，维度: {all_features.shape}")
        else:
            all_smiles = df['Smiles'].tolist()
            all_features = self.extract_features(all_smiles)
            print(f"✓ 特征提取完成，特征维度: {all_features.shape}")
        
        # Stage 0A: 化学空间覆盖
        stage0a_data, stage0a_indices = self.stage0a_chemical_space_coverage(
            df, all_features, n_samples=stage0a_n
        )
        remaining_indices = [i for i in df.index if i not in stage0a_indices]
        
        # Stage 0B: 极端结构
        stage0b_data, stage0b_indices = self.stage0b_extreme_structures(
            df, all_features, remaining_indices, n_samples=stage0b_n
        )
        remaining_indices = [i for i in remaining_indices if i not in stage0b_indices]
        
        # Stage 0C: 随机采样
        stage0c_data, stage0c_indices = self.stage0c_random(
            df, remaining_indices, n_samples=stage0c_n
        )
        
        # 合并三段式选择的样本
        initial_indices = stage0a_indices + stage0b_indices + stage0c_indices
        train_data = df.loc[initial_indices].copy()
        predict_data = df[~df.index.isin(initial_indices)].copy()
        
        print(f"\n✓ M³-AL Phase 0完成，总计: {len(train_data)} 个样本")
        print(f"  Stage 0A (化学空间覆盖): {len(stage0a_indices)} 个")
        print(f"  Stage 0B (极端结构): {len(stage0b_indices)} 个")
        print(f"  Stage 0C (低置信随机): {len(stage0c_indices)} 个")
        print(f"\n初始训练数据: {len(train_data)} 个样本")
        print(f"初始待预测数据: {len(predict_data)} 个样本")
        
        # 保存结果
        phase0_dir = os.path.join(output_dir, 'phase_0_cold_start')
        os.makedirs(phase0_dir, exist_ok=True)
        
        print(f"\n💾 保存Phase 0（冷启动）结果到: {phase0_dir}/")
        
        # 保存训练数据
        train_data_save = train_data[['Catalog Number', 'Smiles']].copy()
        if 'Inhibition Rate' in train_data.columns:
            train_data_save['Inhibition Rate'] = train_data['Inhibition Rate']
        train_data_save.to_csv(os.path.join(phase0_dir, 'train_data.csv'), 
                              index=False, encoding='utf-8-sig')
        print(f"   ✓ 训练数据: {len(train_data_save)} 个样本")
        
        # 保存各子阶段
        stage0a_save = stage0a_data[['Catalog Number', 'Smiles']].copy()
        if 'Inhibition Rate' in stage0a_data.columns:
            stage0a_save['Inhibition Rate'] = stage0a_data['Inhibition Rate']
        stage0a_save.to_csv(os.path.join(phase0_dir, 'stage0a_chemical_space_coverage.csv'),
                           index=False, encoding='utf-8-sig')
        
        stage0b_save = stage0b_data[['Catalog Number', 'Smiles']].copy()
        if 'Inhibition Rate' in stage0b_data.columns:
            stage0b_save['Inhibition Rate'] = stage0b_data['Inhibition Rate']
        stage0b_save.to_csv(os.path.join(phase0_dir, 'stage0b_extreme_structures.csv'),
                           index=False, encoding='utf-8-sig')
        
        stage0c_save = stage0c_data[['Catalog Number', 'Smiles']].copy()
        if 'Inhibition Rate' in stage0c_data.columns:
            stage0c_save['Inhibition Rate'] = stage0c_data['Inhibition Rate']
        stage0c_save.to_csv(os.path.join(phase0_dir, 'stage0c_random_samples.csv'),
                           index=False, encoding='utf-8-sig')
        
        # 保存参数
        phase0_params = {
            'phase': 'Phase 0 (Cold Start)',
            'method': 'M³-AL: 统计最优探索设计',
            'total_samples': len(train_data),
            'stage0a_count': len(stage0a_indices),
            'stage0a_method': 'k-medoids/FPS on embedding'
            + (' (tri-modal fusion)' if fusion_parts else ' (ChemBERTa)'),
            'stage0b_count': len(stage0b_indices),
            'stage0b_method': 'Mahalanobis distance (extreme structures)',
            'stage0c_count': len(stage0c_indices),
            'stage0c_method': 'Random sampling',
            'predict_data_size': len(predict_data),
            'random_seed': 42,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        if fusion_parts:
            phase0_params['phase0_fusion_parts'] = fusion_parts
        
        if 'Inhibition Rate' in train_data.columns:
            phase0_params['total_hits'] = int((train_data['Inhibition Rate'] > 100).sum())
            phase0_params['overall_hit_rate'] = float((train_data['Inhibition Rate'] > 100).sum() / len(train_data))
        
        save_json(phase0_params, os.path.join(phase0_dir, 'phase0_params.json'))
        print(f"   ✓ Phase 0参数已保存")
        
        return train_data, predict_data



