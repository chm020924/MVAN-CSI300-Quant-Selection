import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Union, Optional, Any
from pathlib import Path
import logging
import os
import pickle
from sklearn.metrics import f1_score, classification_report, roc_auc_score, accuracy_score, mean_squared_error

from config.config import MODEL_SAVE_DIR

logger = logging.getLogger(__name__)

def get_device() -> torch.device:
    """
    获取可用的设备（GPU或CPU）
    
    Returns:
        torch.device: 可用的设备
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        logger.info(f"使用GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        logger.info("使用CPU")
    
    return device

def count_parameters(model: nn.Module) -> int:
    """
    统计模型参数数量
    
    Args:
        model: PyTorch模型
        
    Returns:
        int: 参数数量
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def save_model(model: Union[nn.Module, Any], model_name: str, extra_info: Optional[Dict] = None):
    """
    保存模型
    
    Args:
        model: PyTorch模型或其他类型的模型
        model_name: 模型名称
        extra_info: 额外信息
    """
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    model_path = MODEL_SAVE_DIR / f"{model_name}.pth"
    
    if isinstance(model, nn.Module):
        # PyTorch模型
        model_state = {
            'state_dict': model.state_dict(),
            'extra_info': extra_info
        }
        torch.save(model_state, model_path)
    else:
        # 其他类型的模型，使用pickle保存
        with open(model_path, 'wb') as f:
            pickle.dump({'model': model, 'extra_info': extra_info}, f)
    
    logger.info(f"模型已保存至 {model_path}")

def load_model(model: Union[nn.Module, Any], model_name: str) -> Tuple[Union[nn.Module, Any], Dict]:
    """
    加载模型
    
    Args:
        model: 模型实例
        model_name: 模型名称
        
    Returns:
        Tuple[Union[nn.Module, Any], Dict]: 加载的模型和额外信息
    """
    model_path = MODEL_SAVE_DIR / f"{model_name}.pth"
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到模型文件: {model_path}")
    
    if isinstance(model, nn.Module):
        # PyTorch模型
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint['state_dict'])
        extra_info = checkpoint.get('extra_info', {})
    else:
        # 其他类型的模型
        with open(model_path, 'rb') as f:
            checkpoint = pickle.load(f)
            model = checkpoint['model']
            extra_info = checkpoint.get('extra_info', {})
    
    logger.info(f"模型已从 {model_path} 加载")
    return model, extra_info

def evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    评估分类模型性能
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        y_prob: 预测概率
        
    Returns:
        Dict[str, float]: 评估指标
    """
    metrics = {}
    
    # 准确率
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    
    # F1分数
    metrics['macro_f1'] = f1_score(y_true, y_pred, average='macro')
    metrics['weighted_f1'] = f1_score(y_true, y_pred, average='weighted')
    
    # 如果提供了预测概率，计算AUC
    if y_prob is not None and y_prob.shape[1] > 1:  # 多分类
        try:
            metrics['roc_auc'] = roc_auc_score(
                pd.get_dummies(y_true), y_prob, average='macro', multi_class='ovr'
            )
        except Exception as e:
            logger.warning(f"计算ROC AUC时出错: {str(e)}")
    
    # 每个类别的评估报告
    clf_report = classification_report(y_true, y_pred, output_dict=True)
    
    # 添加每个类别的指标
    for cls, cls_metrics in clf_report.items():
        if isinstance(cls_metrics, dict):
            for metric_name, metric_value in cls_metrics.items():
                metrics[f'class_{cls}_{metric_name}'] = metric_value
    
    return metrics

def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    评估回归模型性能
    
    Args:
        y_true: 真实值
        y_pred: 预测值
        
    Returns:
        Dict[str, float]: 评估指标
    """
    metrics = {}
    
    # MSE
    metrics['mse'] = mean_squared_error(y_true, y_pred)
    
    # RMSE
    metrics['rmse'] = np.sqrt(metrics['mse'])
    
    # MAE
    metrics['mae'] = np.mean(np.abs(y_true - y_pred))
    
    # MAPE（排除真实值为0的情况）
    non_zero_mask = y_true != 0
    if np.any(non_zero_mask):
        mape = np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100
        metrics['mape'] = mape
    
    # R2分数
    metrics['r2'] = 1 - metrics['mse'] / np.var(y_true)
    
    return metrics

def calculate_ic(scores: np.ndarray, returns: np.ndarray) -> Dict[str, float]:
    """
    计算IC值（Information Coefficient）
    
    Args:
        scores: 模型预测分数
        returns: 实际收益率
        
    Returns:
        Dict[str, float]: IC相关指标
    """
    metrics = {}
    
    # Pearson相关系数
    try:
        ic = np.corrcoef(scores, returns)[0, 1]
        metrics['ic'] = ic
    except Exception as e:
        logger.warning(f"计算IC时出错: {str(e)}")
        metrics['ic'] = float('nan')
    
    # Spearman秩相关系数
    try:
        # 转换为pandas.Series以使用rank方法
        scores_rank = pd.Series(scores).rank()
        returns_rank = pd.Series(returns).rank()
        rank_ic = np.corrcoef(scores_rank, returns_rank)[0, 1]
        metrics['rank_ic'] = rank_ic
    except Exception as e:
        logger.warning(f"计算Rank IC时出错: {str(e)}")
        metrics['rank_ic'] = float('nan')
    
    # IC的稳定性（IC IR）
    # 注意：这里需要对每个日期计算IC，然后计算均值和标准差
    # 简化版：如果有每日数据，可以实现更复杂的IC计算
    
    return metrics

def calculate_ndcg(scores: np.ndarray, returns: np.ndarray, k: int = 10) -> float:
    """
    计算NDCG（Normalized Discounted Cumulative Gain）
    
    Args:
        scores: 模型预测分数
        returns: 实际收益率
        k: 前k个股票
        
    Returns:
        float: NDCG@k
    """
    # 根据分数排序的索引
    pred_indices = np.argsort(scores)[::-1][:k]
    
    # 根据实际收益率排序的索引
    true_indices = np.argsort(returns)[::-1][:k]
    
    # 计算DCG
    dcg = 0
    for i, idx in enumerate(pred_indices):
        rel = np.where(true_indices == idx)[0]
        if len(rel) > 0:
            dcg += (2 ** 1 - 1) / np.log2(i + 2)  # 假设相关性为1
    
    # 计算IDCG（理想DCG）
    idcg = 0
    for i in range(min(k, len(true_indices))):
        idcg += (2 ** 1 - 1) / np.log2(i + 2)
    
    # 计算NDCG
    ndcg = dcg / idcg if idcg > 0 else 0
    
    return ndcg

def calculate_precision_at_k(scores: np.ndarray, returns: np.ndarray, k: int = 10) -> float:
    """
    计算Precision@k
    
    Args:
        scores: 模型预测分数
        returns: 实际收益率
        k: 前k个股票
        
    Returns:
        float: Precision@k
    """
    # 根据分数排序的索引
    pred_top_indices = np.argsort(scores)[::-1][:k]
    
    # 根据实际收益率排序的索引
    true_top_indices = np.argsort(returns)[::-1][:k]
    
    # 计算交集
    hits = set(pred_top_indices).intersection(set(true_top_indices))
    
    # 计算Precision@k
    precision_at_k = len(hits) / k if k > 0 else 0
    
    return precision_at_k 