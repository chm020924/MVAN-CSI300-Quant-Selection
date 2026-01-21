#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
可视化和模型对比脚本
"""

import os
import sys
import logging
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from glob import glob
from datetime import datetime
import json

# 将项目根目录添加到路径中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import RESULTS_DIR, PLOT_DIR
from utils.logger import setup_logger
from utils.visualization import setup_plot_style

def setup_directories():
    """创建必要的目录"""
    dirs = [
        'results/plots',
        'results/comparison'
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='可视化与模型对比')
    parser.add_argument('--target', type=str, choices=['metrics', 'backtest', 'feature_importance', 'all'], 
                      default='all', help='要生成的可视化类型')
    parser.add_argument('--save_dir', type=str, default=None, 
                      help='保存结果的目录，默认为results/comparison/当前时间')
    return parser.parse_args()

def load_model_metrics():
    """
    加载所有模型的评估指标
    
    Returns:
        Dict: 模型名称到指标的映射
    """
    metrics = {}
    
    # 查找所有模型的metrics.json文件
    for metrics_file in glob(str(RESULTS_DIR / "*/metrics.json")):
        model_dir = Path(metrics_file).parent
        model_name = model_dir.name.split('_')[0]  # 假设目录名称格式为 model_timestamp
        
        # 加载指标
        with open(metrics_file, 'r') as f:
            model_metrics = json.load(f)
        
        # 添加到结果中
        if model_name not in metrics:
            metrics[model_name] = []
        
        metrics[model_name].append(model_metrics)
    
    # 对于每个模型，计算平均指标（如果有多次实验）
    avg_metrics = {}
    for model_name, model_metrics_list in metrics.items():
        if not model_metrics_list:
            continue
        
        # 计算平均指标
        avg_metrics[model_name] = {}
        for metric in model_metrics_list[0].keys():
            values = [m[metric] for m in model_metrics_list if metric in m]
            if values:
                avg_metrics[model_name][metric] = sum(values) / len(values)
    
    return avg_metrics

def load_backtest_results():
    """
    加载所有模型的回测结果
    
    Returns:
        Dict: 模型名称到回测结果的映射
    """
    backtest_results = {}
    
    # 查找所有模型的backtest_metrics.json文件
    for metrics_file in glob(str(RESULTS_DIR / "*/backtest_metrics.json")):
        model_dir = Path(metrics_file).parent
        model_name = model_dir.name.split('_')[0]  # 假设目录名称格式为 model_timestamp
        
        # 加载指标
        with open(metrics_file, 'r') as f:
            model_metrics = json.load(f)
        
        # 添加到结果中
        if model_name not in backtest_results:
            backtest_results[model_name] = []
        
        backtest_results[model_name].append(model_metrics)
    
    # 对于每个模型，计算平均指标（如果有多次实验）
    avg_results = {}
    for model_name, results_list in backtest_results.items():
        if not results_list:
            continue
        
        # 计算平均指标
        avg_results[model_name] = {}
        for strategy in results_list[0].keys():
            if strategy not in avg_results[model_name]:
                avg_results[model_name][strategy] = {}
            
            for metric in results_list[0][strategy].keys():
                values = [r[strategy][metric] for r in results_list if strategy in r and metric in r[strategy]]
                if values:
                    avg_results[model_name][strategy][metric] = sum(values) / len(values)
    
    return avg_results

def load_feature_importance():
    """
    加载特征重要性（仅适用于LightGBM模型）
    
    Returns:
        DataFrame: 特征重要性数据框
    """
    feature_importance = None
    
    # 查找LightGBM模型的feature_importance.csv文件
    for importance_file in glob(str(RESULTS_DIR / "lightgbm_*/feature_importance.csv")):
        # 加载特征重要性
        try:
            importance_df = pd.read_csv(importance_file)
            if feature_importance is None:
                feature_importance = importance_df
            else:
                # 合并多个模型的特征重要性
                feature_importance = pd.merge(
                    feature_importance, 
                    importance_df, 
                    on='feature',
                    suffixes=('', '_' + str(len(feature_importance.columns) - 1))
                )
        except Exception as e:
            print(f"加载特征重要性文件 {importance_file} 时出错: {str(e)}")
    
    return feature_importance

def visualize_metrics(metrics, save_dir):
    """
    可视化模型评估指标
    
    Args:
        metrics: 模型指标
        save_dir: 保存目录
    """
    if not metrics:
        print("没有找到评估指标数据")
        return
    
    # 转换为数据框
    metrics_df = pd.DataFrame(metrics).T
    
    # 可视化分类指标（如果存在）
    if 'accuracy' in metrics_df.columns:
        # 分类指标
        fig, ax = plt.subplots(1, 2, figsize=(15, 6))
        
        # 准确率、精确率、召回率、F1
        metrics_df[['accuracy', 'precision', 'recall', 'f1']].plot(kind='bar', ax=ax[0])
        ax[0].set_title('分类指标比较')
        ax[0].set_ylabel('分数')
        ax[0].grid(axis='y', linestyle='--', alpha=0.7)
        
        # AUC
        if 'auc' in metrics_df.columns:
            metrics_df[['auc']].plot(kind='bar', ax=ax[1])
            ax[1].set_title('AUC比较')
            ax[1].set_ylabel('AUC')
            ax[1].grid(axis='y', linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        plt.savefig(save_dir / "classification_metrics_comparison.png", dpi=300)
        plt.close()
    
    # 可视化回归指标（如果存在）
    if 'mse' in metrics_df.columns:
        # 回归指标
        fig, ax = plt.subplots(1, 2, figsize=(15, 6))
        
        # MSE, MAE
        metrics_df[['mse', 'mae']].plot(kind='bar', ax=ax[0])
        ax[0].set_title('误差指标比较')
        ax[0].set_ylabel('误差')
        ax[0].grid(axis='y', linestyle='--', alpha=0.7)
        
        # R2
        if 'r2' in metrics_df.columns:
            metrics_df[['r2']].plot(kind='bar', ax=ax[1])
            ax[1].set_title('R2比较')
            ax[1].set_ylabel('R2')
            ax[1].grid(axis='y', linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        plt.savefig(save_dir / "regression_metrics_comparison.png", dpi=300)
        plt.close()
    
    # 保存指标表格
    metrics_df.to_csv(save_dir / "metrics_comparison.csv")
    
    print(f"评估指标可视化已保存至 {save_dir}")

def visualize_backtest_results(backtest_results, save_dir):
    """
    可视化回测结果
    
    Args:
        backtest_results: 回测结果
        save_dir: 保存目录
    """
    if not backtest_results:
        print("没有找到回测结果数据")
        return
    
    # 提取主要回测指标
    main_metrics = ['cumulative_return', 'annual_return', 'sharpe_ratio', 'max_drawdown']
    
    # 对于每个回测策略，创建一个对比图
    for strategy in next(iter(backtest_results.values())).keys():
        # 收集所有模型在此策略下的指标
        strategy_metrics = {}
        for model, results in backtest_results.items():
            if strategy in results:
                strategy_metrics[model] = {k: v for k, v in results[strategy].items() if k in main_metrics}
        
        # 转换为数据框
        strategy_df = pd.DataFrame(strategy_metrics).T
        
        # 可视化
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        # 绘制每个指标
        for i, metric in enumerate(main_metrics):
            if metric in strategy_df.columns:
                strategy_df[metric].plot(kind='bar', ax=axes[i])
                axes[i].set_title(f'{metric.replace("_", " ").title()}')
                axes[i].grid(axis='y', linestyle='--', alpha=0.7)
        
        plt.suptitle(f'回测策略: {strategy}', fontsize=16)
        plt.tight_layout()
        plt.subplots_adjust(top=0.9)
        plt.savefig(save_dir / f"backtest_{strategy}_comparison.png", dpi=300)
        plt.close()
        
        # 保存指标表格
        strategy_df.to_csv(save_dir / f"backtest_{strategy}_comparison.csv")
    
    print(f"回测结果可视化已保存至 {save_dir}")

def visualize_feature_importance(feature_importance, save_dir):
    """
    可视化特征重要性
    
    Args:
        feature_importance: 特征重要性数据框
        save_dir: 保存目录
    """
    if feature_importance is None:
        print("没有找到特征重要性数据")
        return
    
    # 计算平均特征重要性
    feature_importance['avg_importance'] = feature_importance.iloc[:, 1:].mean(axis=1)
    
    # 按平均重要性排序
    feature_importance = feature_importance.sort_values('avg_importance', ascending=False)
    
    # 可视化前20个最重要的特征
    top_n = min(20, len(feature_importance))
    plt.figure(figsize=(12, 8))
    sns.barplot(x='avg_importance', y='feature', data=feature_importance.head(top_n))
    plt.title('特征重要性 Top 20')
    plt.xlabel('重要性')
    plt.ylabel('特征')
    plt.tight_layout()
    plt.savefig(save_dir / "feature_importance.png", dpi=300)
    plt.close()
    
    # 保存特征重要性表格
    feature_importance.to_csv(save_dir / "feature_importance.csv", index=False)
    
    print(f"特征重要性可视化已保存至 {save_dir}")

def main():
    """主函数"""
    # 解析命令行参数
    args = parse_args()
    
    # 设置绘图风格
    setup_plot_style()
    
    # 创建必要的目录
    setup_directories()
    
    # 设置保存目录
    if args.save_dir is None:
        save_dir = Path(RESULTS_DIR) / "comparison" / datetime.now().strftime('%Y%m%d_%H%M%S')
    else:
        save_dir = Path(args.save_dir)
    
    os.makedirs(save_dir, exist_ok=True)
    
    # 加载和可视化评估指标
    if args.target in ['metrics', 'all']:
        metrics = load_model_metrics()
        visualize_metrics(metrics, save_dir)
    
    # 加载和可视化回测结果
    if args.target in ['backtest', 'all']:
        backtest_results = load_backtest_results()
        visualize_backtest_results(backtest_results, save_dir)
    
    # 加载和可视化特征重要性
    if args.target in ['feature_importance', 'all']:
        feature_importance = load_feature_importance()
        visualize_feature_importance(feature_importance, save_dir)

if __name__ == "__main__":
    main() 