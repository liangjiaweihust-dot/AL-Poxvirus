"""
主动学习主控制器
"""
from __future__ import annotations

import os
import json
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from pathlib import Path

from .config import Config
from .trainer import Trainer
from .sampler import Sampler
from .utils import save_json, convert_to_native_types


class ActiveLearningController:
    """主动学习控制器：管理整个迭代训练流程"""
    
    def __init__(self, config: Config, output_dir: str = "iterations_results"):
        self.config = config
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # 初始化组件
        self.trainer = Trainer(config)
        self.sampler = Sampler(config)
        
        # 历史记录
        self.hit_rate_history = []
        self.total_hits = 0
        self.total_tested = 0
        self.known_positive_embeddings = None
        self.initial_train_embeddings = None
    
    def determine_phase(self, iteration: int, total_tested: int) -> str:
        """确定当前阶段"""
        PHASE_I_BUDGET = self.config.phase.phase_i_budget
        PHASE_II_BUDGET = self.config.phase.phase_ii_budget
        
        if total_tested < PHASE_I_BUDGET:
            return "Phase I"
        elif total_tested < PHASE_I_BUDGET + PHASE_II_BUDGET:
            return "Phase II"
        else:
            return "Phase III"
    
    def extract_positive_embeddings(self, train_data: pd.DataFrame, model):
        """提取已知阳性样本的embeddings"""
        positive_data = train_data[train_data['Inhibition Rate'] > 100]
        if len(positive_data) == 0:
            return None
        
        predictions = self.trainer.predict(model, positive_data)
        return predictions['embeddings']
    
    def run_iteration(
        self,
        iteration: int,
        train_data: pd.DataFrame,
        predict_data: pd.DataFrame,
        *,
        batch_size: int | None = None,
        init_checkpoint: str | None = None,
    ) -> Dict:
        """
        运行单次迭代
        
        Args:
            iteration: 迭代次数（从0开始）
            train_data: 训练数据（包含Catalog Number, Smiles, Inhibition Rate）
            predict_data: 待预测数据（包含Catalog Number, Smiles）
        
        Returns:
            迭代结果字典，包含：
            - selected_samples: 选择的样本
            - next_params: 下一轮训练参数
            - metrics: 性能指标
        """
        print(f"\n{'='*80}")
        print(f"迭代 {iteration + 1}")
        print(f"{'='*80}")
        
        iter_dir = os.path.join(self.output_dir, f'iter_{iteration + 1}')
        os.makedirs(iter_dir, exist_ok=True)
        
        # 确定阶段
        current_phase = self.determine_phase(iteration, self.total_tested)
        print(f"当前阶段: {current_phase}")
        
        # 1. 训练模型
        temperature = (self.config.phase.phase_i_tau if current_phase == "Phase I" 
                      else self.config.phase.phase_ii_tau)
        model, train_metrics = self.trainer.train(
            train_data,
            iteration=iteration,
            use_soft_labels=True,
            temperature=temperature,
            init_checkpoint=init_checkpoint,
        )
        
        # 2. 提取训练数据的embeddings（用于距离计算）
        train_predictions = self.trainer.predict(model, train_data)
        train_embeddings = train_predictions['embeddings']
        
        # 第一次迭代时保存初始训练embeddings
        if iteration == 0:
            self.initial_train_embeddings = train_embeddings.copy()
        
        # 3. 提取已知阳性样本的embeddings（用于新颖性计算）
        self.known_positive_embeddings = self.extract_positive_embeddings(train_data, model)
        
        # 4. 预测所有待预测样本
        predictions = self.trainer.predict(model, predict_data)
        
        # 5. 采样
        if batch_size is None:
            batch_size = (
                self.config.phase.phase_i_batch_size
                if current_phase == "Phase I"
                else self.config.phase.phase_ii_batch_size
            )

        if getattr(self.config.triple, "enabled", False):
            from compound_al.triple_selection import select_triple_batch

            selected_indices, sampling_info = select_triple_batch(
                config=self.config,
                iteration=iteration,
                train_data=train_data,
                predict_data=predict_data,
                predictions=predictions,
                model=model,
                trainer=self.trainer,
                sampler=self.sampler,
                batch_size=batch_size,
                current_phase=current_phase,
                hit_rate_history=self.hit_rate_history,
                total_hits=self.total_hits,
                known_positive_embeddings=self.known_positive_embeddings,
                initial_train_embeddings=self.initial_train_embeddings,
                train_embeddings=train_embeddings,
                iter_dir=iter_dir,
                device=self.config.training.device,
            )
            selected_samples = predict_data.iloc[selected_indices].copy()
            selected_samples["YC_AL_Score"] = sampling_info.get("fusion_mean", np.nan)
            print(f"✓ Triple-model selection: {len(selected_samples)} compounds")
        else:
            selected_samples, sampling_info = self.sampler.sample(
                predict_data, predictions,
                train_embeddings=train_embeddings,
                known_positive_embeddings=self.known_positive_embeddings,
                iteration=iteration,
                batch_size=batch_size,
                current_phase=current_phase,
                hit_rate_history=self.hit_rate_history,
                total_hits=self.total_hits
            )
        
        # 6. 保存结果
        # 保存选择的样本
        selected_samples_save = selected_samples[['Catalog Number', 'Smiles']].copy()
        if 'Inhibition Rate' in selected_samples.columns:
            selected_samples_save['Inhibition Rate'] = selected_samples['Inhibition Rate']
        selected_samples_save.to_csv(
            os.path.join(iter_dir, 'selected_samples.csv'),
            index=False, encoding='utf-8-sig'
        )
        
        # 保存训练数据
        train_data_save = train_data[['Catalog Number', 'Smiles', 'Inhibition Rate']].copy()
        train_data_save.to_csv(
            os.path.join(iter_dir, 'train_data.csv'),
            index=False, encoding='utf-8-sig'
        )
        
        # 保存模型
        self.trainer.save_model(model, iter_dir, iteration)
        
        # 保存训练参数
        training_params = {
            'iteration': iteration + 1,
            'phase': current_phase,
            'temperature': temperature,
            'batch_size': batch_size,
            'metrics': convert_to_native_types(train_metrics)
        }
        save_json(training_params, os.path.join(iter_dir, 'training_params.json'))
        
        # 保存采样参数
        save_json(sampling_info, os.path.join(iter_dir, 'sampling_params.json'))
        
        # 7. 生成下一轮参数
        next_params = self._generate_next_params(iteration, current_phase, sampling_info)
        
        # 保存下一轮参数到迭代目录
        next_params_file = os.path.join(iter_dir, 'next_params.json')
        save_json(next_params, next_params_file)
        print(f"  ✓ 下一轮参数已保存到: {next_params_file}")
        
        result = {
            'iteration': iteration + 1,
            'selected_samples': selected_samples_save,
            'next_params': next_params,
            'metrics': train_metrics,
            'sampling_info': sampling_info,
            'model_path': os.path.join(iter_dir, f'model_iter_{iteration + 1}.pth'),
        }
        
        print(f"\n✓ 迭代 {iteration + 1} 完成")
        print(f"  选择的样本: {len(selected_samples_save)} 个")
        print(f"  结果保存在: {iter_dir}/")
        print(f"    - 模型: model_iter_{iteration + 1}.pth")
        print(f"    - 训练参数: training_params.json")
        print(f"    - 采样参数: sampling_params.json")
        print(f"    - 下一轮参数: next_params.json")
        print(f"    - 选择的样本: selected_samples.csv")
        
        return result
    
    def _generate_next_params(self, iteration: int, current_phase: str, 
                             sampling_info: Dict) -> Dict:
        """生成下一轮训练参数"""
        next_params = {
            'iteration': iteration + 2,
            'config': self.config.to_dict(),
            'sampling_info': sampling_info,
            'note': f'从迭代 {iteration + 1} 生成，阶段: {current_phase}'
        }
        
        # 可以根据历史性能调整参数
        # 这里使用默认参数，实际应用中可以根据hit_rate_history等调整
        
        return next_params

