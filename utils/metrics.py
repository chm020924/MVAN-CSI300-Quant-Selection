import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, precision_recall_curve,
    mean_squared_error, mean_absolute_error, r2_score
)

logger = logging.getLogger(__name__)

def evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray, 
                          y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    评估分类模型
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        y_prob: 预测概率，可选
        
    Returns:
        Dict[str, float]: 评估指标字典
    """
    return classification_metrics(y_true, y_pred, y_prob)

def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    评估回归模型
    
    Args:
        y_true: 真实值
        y_pred: 预测值
        
    Returns:
        Dict[str, float]: 评估指标字典
    """
    return regression_metrics(y_true, y_pred)

def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                         y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    计算分类模型的评估指标
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        y_prob: 预测概率，可选
        
    Returns:
        Dict[str, float]: 评估指标字典
    """
    metrics = {}
    
    # 准确率
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    
    # 精确率、召回率、F1分数（多类别）
    metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    # 加权精确率、召回率、F1分数
    metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # 如果提供了预测概率，计算AUC
    if y_prob is not None:
        try:
            # 二分类情况
            if y_prob.shape[1] == 2:
                metrics['roc_auc'] = roc_auc_score(y_true, y_prob[:, 1])
            # 多分类情况
            else:
                # 将标签转换为one-hot编码
                y_true_onehot = pd.get_dummies(y_true).values
                metrics['roc_auc'] = roc_auc_score(y_true_onehot, y_prob, average='macro', multi_class='ovr')
        except Exception as e:
            logger.warning(f"计算AUC时出错: {str(e)}")
    
    return metrics

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    计算回归模型的评估指标
    
    Args:
        y_true: 真实值
        y_pred: 预测值
        
    Returns:
        Dict[str, float]: 评估指标字典
    """
    metrics = {}
    
    # 均方误差
    metrics['mse'] = mean_squared_error(y_true, y_pred)
    
    # 均方根误差
    metrics['rmse'] = np.sqrt(metrics['mse'])
    
    # 平均绝对误差
    metrics['mae'] = mean_absolute_error(y_true, y_pred)
    
    # R²分数
    metrics['r2'] = r2_score(y_true, y_pred)
    
    # 平均绝对百分比误差（MAPE）
    # 排除真实值为0的情况
    non_zero_mask = y_true != 0
    if np.any(non_zero_mask):
        mape = np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100
        metrics['mape'] = mape
    else:
        metrics['mape'] = np.nan
    
    return metrics

def calculate_ic(pred_scores: np.ndarray, returns: np.ndarray) -> Dict[str, float]:
    """
    计算IC值（Information Coefficient）
    
    Args:
        pred_scores: 预测分数
        returns: 实际收益率
        
    Returns:
        Dict[str, float]: IC相关指标
    """
    metrics = {}
    
    # 去除NaN值
    mask = ~np.isnan(pred_scores) & ~np.isnan(returns)
    pred_scores = pred_scores[mask]
    returns = returns[mask]
    
    # 如果数据不足，返回空结果
    if len(pred_scores) < 2:
        logger.warning("数据不足，无法计算IC")
        metrics['ic'] = np.nan
        metrics['rank_ic'] = np.nan
        return metrics
    
    # Pearson相关系数（IC）
    try:
        ic = np.corrcoef(pred_scores, returns)[0, 1]
        metrics['ic'] = ic
    except Exception as e:
        logger.warning(f"计算IC时出错: {str(e)}")
        metrics['ic'] = np.nan
    
    # Spearman秩相关系数（RankIC）
    try:
        # 转换为pandas.Series以使用rank方法
        scores_rank = pd.Series(pred_scores).rank()
        returns_rank = pd.Series(returns).rank()
        rank_ic = np.corrcoef(scores_rank, returns_rank)[0, 1]
        metrics['rank_ic'] = rank_ic
    except Exception as e:
        logger.warning(f"计算RankIC时出错: {str(e)}")
        metrics['rank_ic'] = np.nan
    
    return metrics

def calculate_daily_ic(pred_df: pd.DataFrame) -> pd.Series:
    """
    计算每日IC值
    
    Args:
        pred_df: 预测DataFrame，包含'date', 'score', 'future_return'列
        
    Returns:
        pd.Series: 每日IC值序列
    """
    if not all(col in pred_df.columns for col in ['date', 'score', 'future_return']):
        raise ValueError("预测DataFrame必须包含'date', 'score', 'future_return'列")
    
    # 按日期分组计算IC
    daily_ic = pred_df.groupby('date').apply(
        lambda x: calculate_ic(x['score'].values, x['future_return'].values)['ic']
    )
    
    return daily_ic

def calculate_ic_ir(daily_ic: pd.Series) -> Dict[str, float]:
    """
    计算IC IR（Information Coefficient Information Ratio）
    
    Args:
        daily_ic: 每日IC值序列
        
    Returns:
        Dict[str, float]: IC IR相关指标
    """
    metrics = {}
    
    # 去除NaN值
    daily_ic = daily_ic.dropna()
    
    # 如果数据不足，返回空结果
    if len(daily_ic) < 2:
        logger.warning("数据不足，无法计算IC IR")
        metrics['mean_ic'] = np.nan
        metrics['ic_ir'] = np.nan
        return metrics
    
    # 计算平均IC
    mean_ic = daily_ic.mean()
    metrics['mean_ic'] = mean_ic
    
    # 计算IC IR（IC均值/IC标准差）
    ic_std = daily_ic.std()
    ic_ir = mean_ic / ic_std if ic_std > 0 else np.nan
    metrics['ic_ir'] = ic_ir
    
    return metrics

def calculate_ndcg(scores: np.ndarray, returns: np.ndarray, k: int = 10) -> float:
    """
    计算NDCG@K（Normalized Discounted Cumulative Gain）
    
    Args:
        scores: 预测分数
        returns: 实际收益率
        k: 前K个结果
        
    Returns:
        float: NDCG@K值
    """
    # 去除NaN值
    mask = ~np.isnan(scores) & ~np.isnan(returns)
    scores = scores[mask]
    returns = returns[mask]
    
    # 如果数据不足，返回0
    if len(scores) < k:
        logger.warning(f"数据不足({len(scores)} < {k})，无法计算NDCG@{k}")
        return 0.0
    
    # 根据分数排序的索引（降序）
    pred_indices = np.argsort(scores)[::-1][:k]
    
    # 根据实际收益率排序的索引（降序）
    ideal_indices = np.argsort(returns)[::-1][:k]
    
    # 计算DCG
    dcg = 0
    for i, idx in enumerate(pred_indices):
        # 将收益率归一化为相关度分数（1表示正收益，0表示负收益或0收益）
        rel = 1 if returns[idx] > 0 else 0
        dcg += rel / np.log2(i + 2)  # i+2是因为log_2(1)=0
    
    # 计算IDCG（理想DCG）
    idcg = 0
    for i, idx in enumerate(ideal_indices):
        rel = 1 if returns[idx] > 0 else 0
        idcg += rel / np.log2(i + 2)
    
    # 计算NDCG
    ndcg = dcg / idcg if idcg > 0 else 0
    
    return ndcg

def calculate_precision_at_k(scores: np.ndarray, returns: np.ndarray, k: int = 10) -> float:
    """
    计算Precision@K
    
    Args:
        scores: 预测分数
        returns: 实际收益率
        k: 前K个结果
        
    Returns:
        float: Precision@K值
    """
    # 去除NaN值
    mask = ~np.isnan(scores) & ~np.isnan(returns)
    scores = scores[mask]
    returns = returns[mask]
    
    # 如果数据不足，返回0
    if len(scores) < k:
        logger.warning(f"数据不足({len(scores)} < {k})，无法计算Precision@{k}")
        return 0.0
    
    # 根据分数排序的索引（降序）
    pred_top_indices = np.argsort(scores)[::-1][:k]
    
    # 计算预测的Top-K中有多少是正收益
    hits = np.sum(returns[pred_top_indices] > 0)
    
    # 计算Precision@K
    precision = hits / k
    
    return precision

def calculate_backtest_metrics(returns: pd.Series, benchmark_returns: Optional[pd.Series] = None) -> Dict[str, float]:
    """
    计算回测指标
    
    Args:
        returns: 策略收益率序列
        benchmark_returns: 基准收益率序列，可选
        
    Returns:
        Dict[str, float]: 回测指标字典
    """
    metrics = {}
    
    # 总收益率
    total_return = (1 + returns).prod() - 1
    metrics['total_return'] = total_return
    
    # 年化收益率（假设252个交易日）
    n_days = len(returns)
    annual_return = (1 + total_return) ** (252 / n_days) - 1
    metrics['annual_return'] = annual_return
    
    # 波动率（年化）
    volatility = returns.std() * np.sqrt(252)
    metrics['volatility'] = volatility
    
    # 夏普比率（假设无风险收益率为3%）
    risk_free_rate = 0.03
    sharpe_ratio = (annual_return - risk_free_rate) / volatility if volatility > 0 else np.nan
    metrics['sharpe_ratio'] = sharpe_ratio
    
    # 最大回撤
    cumulative_returns = (1 + returns).cumprod()
    running_max = cumulative_returns.cummax()
    drawdown = (cumulative_returns / running_max) - 1
    max_drawdown = drawdown.min()
    metrics['max_drawdown'] = max_drawdown
    
    # 胜率
    win_rate = (returns > 0).mean()
    metrics['win_rate'] = win_rate
    
    # 如果提供了基准收益率，计算相对指标
    if benchmark_returns is not None:
        # 基准总收益率
        benchmark_total_return = (1 + benchmark_returns).prod() - 1
        metrics['benchmark_total_return'] = benchmark_total_return
        
        # 基准年化收益率
        benchmark_annual_return = (1 + benchmark_total_return) ** (252 / n_days) - 1
        metrics['benchmark_annual_return'] = benchmark_annual_return
        
        # 超额收益
        excess_return = total_return - benchmark_total_return
        metrics['excess_return'] = excess_return
        
        # 年化超额收益
        annual_excess_return = annual_return - benchmark_annual_return
        metrics['annual_excess_return'] = annual_excess_return
        
        # 信息比率
        tracking_error = (returns - benchmark_returns).std() * np.sqrt(252)
        information_ratio = annual_excess_return / tracking_error if tracking_error > 0 else np.nan
        metrics['information_ratio'] = information_ratio
        
        # Beta
        covariance = np.cov(returns, benchmark_returns)[0, 1]
        variance = np.var(benchmark_returns)
        beta = covariance / variance if variance > 0 else np.nan
        metrics['beta'] = beta
        
        # Alpha（Jensen's Alpha）
        alpha = annual_return - (risk_free_rate + beta * (benchmark_annual_return - risk_free_rate))
        metrics['alpha'] = alpha
    
    return metrics 