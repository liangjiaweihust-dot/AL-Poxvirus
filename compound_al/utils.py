"""
工具函数模块
"""
import numpy as np
import json
from typing import Any, Dict, List, Union


def convert_to_native_types(obj: Any) -> Any:
    """递归地将numpy类型转换为Python原生类型，用于JSON序列化"""
    # 处理torch.device
    try:
        import torch
        if isinstance(obj, torch.device):
            return str(obj)
    except ImportError:
        pass
    
    if isinstance(obj, (np.integer, np.int_, np.intc, np.intp, np.int8, np.int16, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float_, np.float16, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_native_types(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_native_types(item) for item in obj]
    elif isinstance(obj, (bool, str, type(None))):
        return obj
    else:
        # 尝试转换为Python原生类型
        try:
            if hasattr(obj, 'item'):  # numpy标量
                return obj.item()
            # 尝试转换为字符串（用于无法序列化的类型）
            return str(obj)
        except:
            return str(obj)


def generate_soft_labels(inhibition_rate: float, threshold: float, temperature: float = 20.0) -> float:
    """
    生成软阈值标签：y_k = σ((IC - T_k) / τ)
    
    Args:
        inhibition_rate: 抑制率值（IC值）
        threshold: 阈值T_k（如100, 120, 140, 160）
        temperature: 温度参数τ（实验不确定性尺度，默认20）
    
    Returns:
        软标签值（0-1之间）
    """
    return 1.0 / (1.0 + np.exp(-(inhibition_rate - threshold) / temperature))


def save_json(data: Dict, filepath: str, indent: int = 2) -> None:
    """保存数据为JSON文件，自动转换numpy类型"""
    data_converted = convert_to_native_types(data)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data_converted, f, indent=indent, ensure_ascii=False)


def load_json(filepath: str) -> Dict:
    """加载JSON文件"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

