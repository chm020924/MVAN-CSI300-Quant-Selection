import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Union, Optional, Any
import logging
import os
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm
import json

from config.config import TEST_START_DATE, TEST_END_DATE, TOPK_STOCKS
from models.model_utils import (
    get_device, evaluate_classification, evaluate_regression,
    calculate_ic, calculate_ndcg, calculate_precision_at_k
)
from data.data_loader import load_processed_data

logger = logging.getLogger(__name__)

class Evaluator:
    """
    模型评估器
    """
    
    def __init__(
        self,
        model: Union[nn.Module, Any],
        device: Optional[torch.device] = None,
        task_type: str = 'classification'
    ):
        """
        初始化评估器
        
        Args:
            model: 要评估的模型
            device: 评估设备，如果为None，则自动选择
            task_type: 任务类型，'classification'或'regression'
        """
        self.model = model
        self.device = device if device is not None else get_device()
        self.task_type = task_type
        
        # 如果是PyTorch模型，转移到设备
        if isinstance(model, nn.Module):
            self.model.to(self.device)
            self.model.eval()
        
        # 评估结果
        self.results = {}
    
    def evaluate_pytorch_model(self, data_loader: torch.utils.data.DataLoader) -> Dict[str, float]:
        """
        评估PyTorch模型
        
        Args:
            data_loader: 数据加载器
            
        Returns:
            Dict[str, float]: 评估指标
        """
        if not isinstance(self.model, nn.Module):
            raise ValueError("模型不是PyTorch模型")
        
        self.model.eval()
        
        all_labels = []
        all_preds = []
        all_probs = []
        all_returns = []
        all_stock_codes = []
        all_dates = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="评估"):
                # 提取特征和标签
                if isinstance(batch, dict):
                    # 处理多视角模型的输入
                    inputs = {k: v.to(self.device) for k, v in batch.items() 
                             if k not in ['label', 'stock_code', 'date', 'future_return']}
                    labels = batch['label'].to(self.device)
                    
                    # 提取额外信息
                    future_returns = batch.get('future_return', None)
                    stock_codes = batch.get('stock_code', None)
                    dates = batch.get('date', None)
                else:
                    # 处理常规输入
                    inputs, labels = batch[:2]
                    inputs = inputs.to(self.device)
                    labels = labels.to(self.device)
                    
                    # 提取额外信息
                    future_returns = batch[2] if len(batch) > 2 else None
                    stock_codes = batch[3] if len(batch) > 3 else None
                    dates = batch[4] if len(batch) > 4 else None
                
                # 前向传播
                outputs = self.model(inputs)
                
                # 根据任务类型获取预测
                if self.task_type == 'classification':
                    _, preds = torch.max(outputs, 1)
                    probs = torch.nn.functional.softmax(outputs, dim=1)
                else:
                    preds = outputs.squeeze()
                    probs = outputs  # 回归任务没有概率
                
                # 收集预测结果
                all_labels.append(labels.cpu().numpy())
                all_preds.append(preds.cpu().numpy())
                
                if self.task_type == 'classification':
                    all_probs.append(probs.cpu().numpy())
                
                # 收集额外信息
                if future_returns is not None:
                    all_returns.append(future_returns.cpu().numpy())
                
                if stock_codes is not None:
                    all_stock_codes.extend(stock_codes)
                
                if dates is not None:
                    all_dates.extend(dates)
        
        # 合并所有批次的结果
        all_labels = np.concatenate(all_labels)
        all_preds = np.concatenate(all_preds)
        
        # 根据任务类型计算指标
        if self.task_type == 'classification':
            all_probs = np.concatenate(all_probs)
            metrics = evaluate_classification(all_labels, all_preds, all_probs)
            # 使用概率的最大值作为分数
            scores = np.max(all_probs, axis=1)
        else:
            metrics = evaluate_regression(all_labels, all_preds)
            scores = all_preds
        
        # 如果有收益率，计算IC和排序指标
        if all_returns:
            all_returns = np.concatenate(all_returns)
            
            # 计算IC
            ic_metrics = calculate_ic(scores, all_returns)
            metrics.update(ic_metrics)
            
            # 计算NDCG@k
            for k in TOPK_STOCKS:
                ndcg = calculate_ndcg(scores, all_returns, k=k)
                metrics[f'ndcg@{k}'] = ndcg
            
            # 计算Precision@k
            for k in TOPK_STOCKS:
                precision = calculate_precision_at_k(scores, all_returns, k=k)
                metrics[f'precision@{k}'] = precision
        
        # 组织预测结果为DataFrame
        if all_stock_codes and all_dates:
            result_df = pd.DataFrame({
                'stock_code': all_stock_codes,
                'date': all_dates,
                'label': all_labels,
                'pred': all_preds,
                'score': scores
            })
            
            if all_returns:
                result_df['future_return'] = all_returns
            
            self.results['predictions'] = result_df
        
        self.results['metrics'] = metrics
        
        return metrics
    
    def evaluate_sklearn_model(self, X: np.ndarray, y: np.ndarray, stock_info: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        """
        评估sklearn模型
        
        Args:
            X: 特征
            y: 标签
            stock_info: 包含股票代码、日期等信息的DataFrame
            
        Returns:
            Dict[str, float]: 评估指标
        """
        if isinstance(self.model, nn.Module):
            raise ValueError("模型是PyTorch模型，请使用evaluate_pytorch_model方法")
        
        # 预测
        if hasattr(self.model, 'predict'):
            y_pred = self.model.predict(X)
        else:
            raise ValueError("模型没有predict方法")
        
        # 根据任务类型计算指标
        if self.task_type == 'classification':
            if hasattr(self.model, 'predict_proba'):
                y_prob = self.model.predict_proba(X)
                metrics = evaluate_classification(y, y_pred, y_prob)
                # 使用概率作为分数
                scores = np.max(y_prob, axis=1)
            else:
                metrics = evaluate_classification(y, y_pred)
                scores = y_pred
        else:
            metrics = evaluate_regression(y, y_pred)
            scores = y_pred
        
        # 组织预测结果
        if stock_info is not None:
            result_df = stock_info.copy()
            result_df['label'] = y
            result_df['pred'] = y_pred
            result_df['score'] = scores
            
            # 如果有收益率，计算IC和排序指标
            if 'future_return' in result_df.columns:
                # 计算IC
                ic_metrics = calculate_ic(scores, result_df['future_return'].values)
                metrics.update(ic_metrics)
                
                # 计算NDCG@k
                for k in TOPK_STOCKS:
                    ndcg = calculate_ndcg(scores, result_df['future_return'].values, k=k)
                    metrics[f'ndcg@{k}'] = ndcg
                
                # 计算Precision@k
                for k in TOPK_STOCKS:
                    precision = calculate_precision_at_k(scores, result_df['future_return'].values, k=k)
                    metrics[f'precision@{k}'] = precision
            
            self.results['predictions'] = result_df
        
        self.results['metrics'] = metrics
        
        return metrics
    
    def save_results(self, save_dir: Path, model_name: str):
        """
        保存评估结果
        
        Args:
            save_dir: 保存目录
            model_name: 模型名称
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存指标
        if 'metrics' in self.results:
            metrics_path = save_dir / f"{model_name}_metrics.json"
            with open(metrics_path, 'w') as f:
                json.dump(self.results['metrics'], f, indent=2)
            logger.info(f"评估指标已保存到 {metrics_path}")
        
        # 保存预测结果
        if 'predictions' in self.results:
            predictions_path = save_dir / f"{model_name}_predictions.csv"
            self.results['predictions'].to_csv(predictions_path, index=False)
            logger.info(f"预测结果已保存到 {predictions_path}")
    
    def plot_confusion_matrix(self, save_path: Optional[Path] = None):
        """
        绘制混淆矩阵（分类任务）
        
        Args:
            save_path: 保存路径，如果为None则不保存
        """
        if self.task_type != 'classification' or 'predictions' not in self.results:
            logger.warning("无法绘制混淆矩阵：任务不是分类任务或没有预测结果")
            return
        
        import seaborn as sns
        from sklearn.metrics import confusion_matrix
        
        # 获取标签和预测
        y_true = self.results['predictions']['label']
        y_pred = self.results['predictions']['pred']
        
        # 计算混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        
        # 绘制混淆矩阵
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
        plt.title("混淆矩阵")
        plt.ylabel("真实标签")
        plt.xlabel("预测标签")
        
        # 保存图形
        if save_path is not None:
            plt.savefig(save_path)
            logger.info(f"混淆矩阵已保存到 {save_path}")
        
        plt.close()
    
    def plot_roc_curve(self, save_path: Optional[Path] = None):
        """
        绘制ROC曲线（分类任务）
        
        Args:
            save_path: 保存路径，如果为None则不保存
        """
        if self.task_type != 'classification' or 'predictions' not in self.results:
            logger.warning("无法绘制ROC曲线：任务不是分类任务或没有预测结果")
            return
        
        from sklearn.metrics import roc_curve, auc
        
        # 获取标签和概率
        if 'score' in self.results['predictions'].columns:
            y_true = self.results['predictions']['label']
            y_score = self.results['predictions']['score']
            
            # 多分类情况下，需要进行独热编码
            if len(np.unique(y_true)) > 2:
                from sklearn.preprocessing import label_binarize
                classes = np.unique(y_true)
                y_true_bin = label_binarize(y_true, classes=classes)
                
                # 计算每个类别的ROC曲线和AUC
                plt.figure(figsize=(8, 6))
                
                for i, cls in enumerate(classes):
                    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
                    roc_auc = auc(fpr, tpr)
                    plt.plot(fpr, tpr, lw=2, label=f'类别 {cls} (AUC = {roc_auc:.2f})')
                
                plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('假正例率')
                plt.ylabel('真正例率')
                plt.title('多类别ROC曲线')
                plt.legend(loc="lower right")
            else:
                # 二分类情况
                fpr, tpr, _ = roc_curve(y_true, y_score)
                roc_auc = auc(fpr, tpr)
                
                plt.figure(figsize=(8, 6))
                plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC曲线 (AUC = {roc_auc:.2f})')
                plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('假正例率')
                plt.ylabel('真正例率')
                plt.title('ROC曲线')
                plt.legend(loc="lower right")
            
            # 保存图形
            if save_path is not None:
                plt.savefig(save_path)
                logger.info(f"ROC曲线已保存到 {save_path}")
            
            plt.close()
        else:
            logger.warning("无法绘制ROC曲线：没有找到概率分数")
    
    def plot_regression_scatter(self, save_path: Optional[Path] = None):
        """
        绘制回归散点图（回归任务）
        
        Args:
            save_path: 保存路径，如果为None则不保存
        """
        if self.task_type != 'regression' or 'predictions' not in self.results:
            logger.warning("无法绘制回归散点图：任务不是回归任务或没有预测结果")
            return
        
        # 获取真实值和预测值
        y_true = self.results['predictions']['label']
        y_pred = self.results['predictions']['pred']
        
        # 绘制散点图
        plt.figure(figsize=(8, 6))
        plt.scatter(y_true, y_pred, alpha=0.5)
        plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], color='red', lw=2, linestyle='--')
        plt.xlabel('真实值')
        plt.ylabel('预测值')
        plt.title('回归预测散点图')
        
        # 保存图形
        if save_path is not None:
            plt.savefig(save_path)
            logger.info(f"回归散点图已保存到 {save_path}")
        
        plt.close()

    def analyze_predictions_by_date(self) -> pd.DataFrame:
        """
        按日期分析预测结果
        
        Returns:
            pd.DataFrame: 按日期汇总的分析结果
        """
        if 'predictions' not in self.results:
            logger.warning("无法按日期分析预测：没有预测结果")
            return None
        
        predictions = self.results['predictions']
        
        # 确保有日期和收益率列
        if 'date' not in predictions.columns or 'future_return' not in predictions.columns:
            logger.warning("无法按日期分析预测：缺少日期或收益率信息")
            return None
        
        # 按日期分组
        date_analysis = predictions.groupby('date').apply(lambda df: {
            'num_samples': len(df),
            'avg_future_return': df['future_return'].mean(),
            'ic': calculate_ic(df['score'], df['future_return'])['ic'],
            'accuracy': np.mean(df['label'] == df['pred']) if self.task_type == 'classification' else None
        })
        
        # 转换为DataFrame
        date_analysis = pd.DataFrame.from_records(date_analysis.tolist(), index=date_analysis.index)
        
        return date_analysis
    
    def plot_ic_over_time(self, save_path: Optional[Path] = None):
        """
        绘制IC随时间的变化
        
        Args:
            save_path: 保存路径，如果为None则不保存
        """
        date_analysis = self.analyze_predictions_by_date()
        
        if date_analysis is None:
            return
        
        plt.figure(figsize=(10, 6))
        plt.plot(date_analysis.index, date_analysis['ic'], marker='o', linestyle='-')
        plt.axhline(y=0, color='r', linestyle='--')
        plt.title('IC随时间的变化')
        plt.xlabel('日期')
        plt.ylabel('IC值')
        plt.grid(True)
        
        # 计算IC均值和IR
        ic_mean = date_analysis['ic'].mean()
        ic_std = date_analysis['ic'].std()
        ic_ir = ic_mean / ic_std if ic_std > 0 else 0
        
        plt.text(0.05, 0.95, f'平均IC: {ic_mean:.4f}\nIC IR: {ic_ir:.4f}', 
                transform=plt.gca().transAxes, bbox=dict(facecolor='white', alpha=0.8))
        
        # 保存图形
        if save_path is not None:
            plt.savefig(save_path)
            logger.info(f"IC时间序列图已保存到 {save_path}")
        
        plt.close()
    
    def plot_top_k_returns(self, k: int = 10, save_path: Optional[Path] = None):
        """
        绘制Top-K股票的收益率
        
        Args:
            k: 选择的股票数量
            save_path: 保存路径，如果为None则不保存
        """
        if 'predictions' not in self.results:
            logger.warning(f"无法绘制Top-{k}收益率：没有预测结果")
            return
        
        predictions = self.results['predictions']
        
        # 确保有日期和收益率列
        if 'date' not in predictions.columns or 'future_return' not in predictions.columns:
            logger.warning(f"无法绘制Top-{k}收益率：缺少日期或收益率信息")
            return
        
        # 按日期分组，获取每天得分最高的k只股票
        def get_top_k_returns(group):
            top_k = group.nlargest(k, 'score')
        return {
                'top_k_return': top_k['future_return'].mean(),
                'market_return': group['future_return'].mean()
            }
        
        daily_returns = predictions.groupby('date').apply(get_top_k_returns)
        daily_returns = pd.DataFrame.from_records(daily_returns.tolist(), index=daily_returns.index)
        
        # 计算累计收益率
        daily_returns['cum_top_k_return'] = (1 + daily_returns['top_k_return']).cumprod() - 1
        daily_returns['cum_market_return'] = (1 + daily_returns['market_return']).cumprod() - 1
        
        # 绘制累计收益率
        plt.figure(figsize=(10, 6))
        plt.plot(daily_returns.index, daily_returns['cum_top_k_return'] * 100, label=f'Top-{k}策略')
        plt.plot(daily_returns.index, daily_returns['cum_market_return'] * 100, label='市场平均')
        plt.title(f'Top-{k}策略 vs 市场平均的累计收益率')
        plt.xlabel('日期')
        plt.ylabel('累计收益率 (%)')
        plt.legend()
        plt.grid(True)
        
        # 计算年化收益率
        days = (daily_returns.index[-1] - daily_returns.index[0]).days
        years = days / 365.0
        
        final_top_k_return = daily_returns['cum_top_k_return'].iloc[-1]
        final_market_return = daily_returns['cum_market_return'].iloc[-1]
        
        annual_top_k_return = ((1 + final_top_k_return) ** (1 / years)) - 1
        annual_market_return = ((1 + final_market_return) ** (1 / years)) - 1
        
        # 添加年化收益率文本
        plt.text(0.05, 0.95, 
                f'Top-{k}年化收益: {annual_top_k_return*100:.2f}%\n'
                f'市场年化收益: {annual_market_return*100:.2f}%\n'
                f'超额年化收益: {(annual_top_k_return-annual_market_return)*100:.2f}%', 
                transform=plt.gca().transAxes, bbox=dict(facecolor='white', alpha=0.8))
        
        # 保存图形
        if save_path is not None:
            plt.savefig(save_path)
            logger.info(f"Top-{k}收益率图表已保存到 {save_path}")
        
        plt.close()
        
        return daily_returns
    
    def evaluate_and_save(self, data_loader: torch.utils.data.DataLoader, 
                          save_dir: Path, model_name: str) -> Dict[str, float]:
        """
        评估PyTorch模型并保存结果
        
        Args:
            data_loader: 数据加载器
            save_dir: 保存目录
            model_name: 模型名称
            
        Returns:
            Dict[str, float]: 评估指标
        """
        # 评估模型
        metrics = self.evaluate_pytorch_model(data_loader)
        
        # 保存结果
        self.save_results(save_dir, model_name)
        
        # 生成分析图表
        plots_dir = save_dir / "plots"
        os.makedirs(plots_dir, exist_ok=True)
        
        # 根据任务类型生成不同的图表
        if self.task_type == 'classification':
            self.plot_confusion_matrix(plots_dir / f"{model_name}_confusion_matrix.png")
            self.plot_roc_curve(plots_dir / f"{model_name}_roc_curve.png")
        else:
            self.plot_regression_scatter(plots_dir / f"{model_name}_regression_scatter.png")
        
        # 通用分析图表
        self.plot_ic_over_time(plots_dir / f"{model_name}_ic_time_series.png")
        
        # 针对不同的k值生成Top-K收益率图
        for k in TOPK_STOCKS:
            self.plot_top_k_returns(k, plots_dir / f"{model_name}_top{k}_returns.png")
        
        return metrics