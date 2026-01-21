import os
import sys
import logging
import argparse
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
from datetime import datetime
import json
import itertools
from tqdm import tqdm

# 将项目根目录添加到路径中
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (
    RANDOM_SEED, EPOCHS, LEARNING_RATE, EARLY_STOPPING_PATIENCE,
    LABEL_TYPE, BATCH_SIZE, RESULTS_DIR
)
from config.model_config import (
    MVAN_CONFIG, FEATURE_GROUPS
)
from data.data_utils import get_dataloaders, load_samples, get_feature_dim
from models.mvan import MVAN
from models.model_utils import get_device
from training.trainer import Trainer, get_optimizer, get_lr_scheduler, get_criterion
from training.evaluator import Evaluator
from utils.logger import setup_logger
from utils.visualization import setup_plot_style

def run_single_experiment(model_params: Dict, training_params: Dict) -> Dict:
    """
    运行单个超参数实验
    
    Args:
        model_params: 模型参数字典
        training_params: 训练参数字典
        
    Returns:
        Dict: 实验结果
    """
    # 设置随机种子
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    # 获取设备
    device = get_device()
    
    # 使用多视角结构
    use_multi_view = model_params.get('use_multi_view', True)
    
    # 加载数据
    dataloaders = get_dataloaders(batch_size=training_params.get('batch_size', BATCH_SIZE), 
                                use_multi_view=use_multi_view)
    
    # 获取样本来计算特征维度
    train_samples = load_samples('train')
    feature_dim = get_feature_dim(train_samples)
    
    # 准备特征组
    input_sizes = {}
    for view_name, feature_indices in FEATURE_GROUPS.items():
        if feature_indices:
            input_sizes[view_name] = len(feature_indices)
    
    # 创建MVAN模型
    model = MVAN(
        input_sizes=input_sizes,
        hidden_size=model_params.get('hidden_size', MVAN_CONFIG['hidden_size']),
        num_layers=model_params.get('num_layers', MVAN_CONFIG['num_layers']),
        dropout=model_params.get('dropout', MVAN_CONFIG['dropout']),
        bidirectional=model_params.get('bidirectional', MVAN_CONFIG['bidirectional']),
        attention_size=model_params.get('attention_size', MVAN_CONFIG['attention_size']),
        num_classes=3 if LABEL_TYPE == 'classification' else 1,
        use_multi_view=use_multi_view,
        use_attention=model_params.get('use_attention', True)
    )
    
    # 损失函数
    criterion = get_criterion(LABEL_TYPE)
    
    # 优化器
    optimizer = get_optimizer(
        model, 
        training_params.get('optimizer', 'adam'),
        training_params.get('learning_rate', LEARNING_RATE)
    )
    
    # 学习率调度器
    lr_scheduler = get_lr_scheduler(
        optimizer, 
        training_params.get('lr_scheduler', 'reduce_on_plateau'),
        patience=training_params.get('scheduler_patience', 5)
    )
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        device=device,
        task_type=LABEL_TYPE
    )
    
    # 训练模型
    history = trainer.train(
        dataloaders['train'],
        dataloaders['valid'],
        epochs=training_params.get('epochs', EPOCHS),
        model_name='tuning',  # 临时名称
        early_stopping_patience=training_params.get('early_stopping_patience', EARLY_STOPPING_PATIENCE)
    )
    
    # 评估模型
    evaluator = Evaluator(model, device=device, task_type=LABEL_TYPE)
    metrics = evaluator.evaluate_pytorch_model(dataloaders['valid'])
    
    # 记录结果
    result = {
        'model_params': model_params,
        'training_params': training_params,
        'metrics': metrics,
        'best_epoch': trainer.best_epoch,
        'best_val_loss': trainer.best_val_loss
    }
    
    # 清理内存
    del model, trainer, evaluator
    torch.cuda.empty_cache()
    
    return result

def grid_search(model_param_grid: Dict, training_param_grid: Dict) -> List[Dict]:
    """
    执行网格搜索超参数调优
    
    Args:
        model_param_grid: 模型参数网格
        training_param_grid: 训练参数网格
        
    Returns:
        List[Dict]: 所有实验结果
    """
    logger = setup_logger('hyperparameter_tuning')
    logger.info("开始网格搜索超参数调优")
    
    # 准备结果目录
    results_dir = RESULTS_DIR / f"hyperparameter_tuning_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(results_dir, exist_ok=True)
    
    # 生成所有模型参数组合
    model_params_list = []
    model_param_names = list(model_param_grid.keys())
    model_param_values = list(model_param_grid.values())
    
    for param_combination in itertools.product(*model_param_values):
        model_params = dict(zip(model_param_names, param_combination))
        model_params_list.append(model_params)
    
    # 生成所有训练参数组合
    training_params_list = []
    training_param_names = list(training_param_grid.keys())
    training_param_values = list(training_param_grid.values())
    
    for param_combination in itertools.product(*training_param_values):
        training_params = dict(zip(training_param_names, param_combination))
        training_params_list.append(training_params)
    
    # 计算总实验数量
    total_experiments = len(model_params_list) * len(training_params_list)
    logger.info(f"总共需要运行 {total_experiments} 个实验")
    
    # 运行所有实验
    all_results = []
    experiment_count = 0
    
    for model_params in tqdm(model_params_list, desc="模型参数"):
        for training_params in tqdm(training_params_list, desc="训练参数", leave=False):
            experiment_count += 1
            logger.info(f"运行实验 {experiment_count}/{total_experiments}")
            logger.info(f"模型参数: {model_params}")
            logger.info(f"训练参数: {training_params}")
            
            try:
                result = run_single_experiment(model_params, training_params)
                all_results.append(result)
                
                # 记录当前最佳结果
                best_result = max(all_results, key=lambda x: x['metrics'].get('accuracy', 0) 
                                if LABEL_TYPE == 'classification' 
                                else -x['metrics'].get('mse', float('inf')))
                logger.info(f"当前最佳: 准确率={best_result['metrics'].get('accuracy', 0):.4f}" if LABEL_TYPE == 'classification'
                          else f"当前最佳: MSE={best_result['metrics'].get('mse', 0):.4f}")
            except Exception as e:
                logger.error(f"实验失败: {str(e)}", exc_info=True)
    
    # 保存所有结果
    results_file = results_dir / "tuning_results.json"
    
    # 将结果转换为可序列化格式
    serializable_results = []
    for result in all_results:
        serializable_result = {
            'model_params': result['model_params'],
            'training_params': result['training_params'],
            'metrics': {k: float(v) if isinstance(v, np.float32) else v 
                       for k, v in result['metrics'].items()},
            'best_epoch': result['best_epoch'],
            'best_val_loss': float(result['best_val_loss'])
        }
        serializable_results.append(serializable_result)
    
    with open(results_file, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    logger.info(f"实验结果已保存到 {results_file}")
    
    # 找出最佳参数
    if LABEL_TYPE == 'classification':
        # 对于分类任务，使用准确率或F1分数
        best_result = max(all_results, key=lambda x: x['metrics'].get('accuracy', 0))
        logger.info(f"最佳准确率: {best_result['metrics'].get('accuracy', 0):.4f}")
    else:
        # 对于回归任务，使用最小MSE
        best_result = min(all_results, key=lambda x: x['metrics'].get('mse', float('inf')))
        logger.info(f"最佳MSE: {best_result['metrics'].get('mse', 0):.4f}")
    
    logger.info(f"最佳模型参数: {best_result['model_params']}")
    logger.info(f"最佳训练参数: {best_result['training_params']}")
    
    # 保存最佳参数
    best_params_file = results_dir / "best_params.json"
    with open(best_params_file, 'w') as f:
        json.dump({
            'model_params': best_result['model_params'],
            'training_params': best_result['training_params'],
            'metrics': {k: float(v) if isinstance(v, np.float32) else v 
                       for k, v in best_result['metrics'].items()}
        }, f, indent=2)
    
    logger.info(f"最佳参数已保存到 {best_params_file}")
    
    # 绘制参数影响图表
    try:
        plot_parameter_effects(all_results, results_dir)
    except Exception as e:
        logger.error(f"绘制参数影响图表失败: {str(e)}")
    
    return all_results

def plot_parameter_effects(results: List[Dict], save_dir: Path):
    """
    绘制参数对模型性能的影响
    
    Args:
        results: 实验结果列表
        save_dir: 保存目录
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    # 准备数据
    data = []
    for result in results:
        record = {}
        # 添加模型参数
        for param_name, param_value in result['model_params'].items():
            record[param_name] = param_value
        # 添加训练参数
        for param_name, param_value in result['training_params'].items():
            record[param_name] = param_value
        # 添加指标
        if LABEL_TYPE == 'classification':
            record['accuracy'] = result['metrics'].get('accuracy', 0)
            record['macro_f1'] = result['metrics'].get('macro_f1', 0)
        else:
            record['mse'] = result['metrics'].get('mse', 0)
            record['rmse'] = result['metrics'].get('rmse', 0)
            record['r2'] = result['metrics'].get('r2', 0)
        data.append(record)
    
    # 转换为DataFrame
    df = pd.DataFrame(data)
    
    # 对每个参数绘制影响图
    params_to_plot = list(results[0]['model_params'].keys()) + list(results[0]['training_params'].keys())
    metric_name = 'accuracy' if LABEL_TYPE == 'classification' else 'mse'
    
    for param in params_to_plot:
        if param in df.columns and len(df[param].unique()) > 1:
            plt.figure(figsize=(10, 6))
            
            # 对于分类参数使用箱线图
            if df[param].dtype == bool or df[param].nunique() < 10:
                sns.boxplot(x=param, y=metric_name, data=df)
                plt.title(f'{param}对{metric_name}的影响')
            # 对于连续参数使用散点图
            else:
                sns.scatterplot(x=param, y=metric_name, data=df)
                plt.title(f'{param}对{metric_name}的影响')
            
            plt.xlabel(param)
            plt.ylabel(metric_name)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(save_dir / f"param_effect_{param}.png")
            plt.close()
    
    # 绘制参数间相关性热图
    if LABEL_TYPE == 'classification':
        metric_cols = ['accuracy', 'macro_f1']
    else:
        metric_cols = ['mse', 'rmse', 'r2']
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlation_cols = [col for col in numeric_cols if col in params_to_plot or col in metric_cols]
    
    if len(correlation_cols) > 1:
        plt.figure(figsize=(12, 10))
        corr = df[correlation_cols].corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
        plt.title("参数和指标相关性")
        plt.tight_layout()
        plt.savefig(save_dir / "parameter_correlation.png")
        plt.close()

def train_with_best_params(best_params_file: str):
    """
    使用最佳参数训练模型
    
    Args:
        best_params_file: 最佳参数文件路径
    """
    logger = setup_logger('train_best_model')
    logger.info(f"使用最佳参数训练模型: {best_params_file}")
    
    # 加载最佳参数
    with open(best_params_file, 'r') as f:
        best_params = json.load(f)
    
    model_params = best_params['model_params']
    training_params = best_params['training_params']
    
    logger.info(f"最佳模型参数: {model_params}")
    logger.info(f"最佳训练参数: {training_params}")
    
    # 设置随机种子
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    # 准备结果目录
    results_dir = RESULTS_DIR / f"best_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(results_dir / "plots", exist_ok=True)
    
    # 获取设备
    device = get_device()
    logger.info(f"使用设备: {device}")
    
    # 使用多视角结构
    use_multi_view = model_params.get('use_multi_view', True)
    
    # 加载数据
    logger.info("加载数据...")
    dataloaders = get_dataloaders(batch_size=training_params.get('batch_size', BATCH_SIZE), 
                                use_multi_view=use_multi_view)
    
    # 获取样本来计算特征维度
    train_samples = load_samples('train')
    feature_dim = get_feature_dim(train_samples)
    logger.info(f"特征维度: {feature_dim}")
    
    # 准备特征组
    input_sizes = {}
    for view_name, feature_indices in FEATURE_GROUPS.items():
        if feature_indices:
            input_sizes[view_name] = len(feature_indices)
    logger.info(f"视角特征维度: {input_sizes}")
    
    # 创建MVAN模型
    model = MVAN(
        input_sizes=input_sizes,
        hidden_size=model_params.get('hidden_size', MVAN_CONFIG['hidden_size']),
        num_layers=model_params.get('num_layers', MVAN_CONFIG['num_layers']),
        dropout=model_params.get('dropout', MVAN_CONFIG['dropout']),
        bidirectional=model_params.get('bidirectional', MVAN_CONFIG['bidirectional']),
        attention_size=model_params.get('attention_size', MVAN_CONFIG['attention_size']),
        num_classes=3 if LABEL_TYPE == 'classification' else 1,
        use_multi_view=use_multi_view,
        use_attention=model_params.get('use_attention', True)
    )
    logger.info(f"创建模型: {model}")
    
    # 损失函数
    criterion = get_criterion(LABEL_TYPE)
    
    # 优化器
    optimizer = get_optimizer(
        model, 
        training_params.get('optimizer', 'adam'),
        training_params.get('learning_rate', LEARNING_RATE)
    )
    
    # 学习率调度器
    lr_scheduler = get_lr_scheduler(
        optimizer, 
        training_params.get('lr_scheduler', 'reduce_on_plateau'),
        patience=training_params.get('scheduler_patience', 5)
    )
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        device=device,
        task_type=LABEL_TYPE
    )
    
    # 训练模型
    logger.info("开始训练模型...")
    history = trainer.train(
        dataloaders['train'],
        dataloaders['valid'],
        epochs=training_params.get('epochs', EPOCHS),
        model_name='best_model',
        early_stopping_patience=training_params.get('early_stopping_patience', EARLY_STOPPING_PATIENCE)
    )
    
    # 绘制训练历史
    trainer.plot_history(results_dir / "plots" / "training_history.png")
    
    # 评估模型
    logger.info("评估模型...")
    evaluator = Evaluator(model, device=device, task_type=LABEL_TYPE)
    metrics = evaluator.evaluate_and_save(dataloaders['test'], results_dir, 'best_model')
    
    logger.info(f"测试集指标: {metrics}")
    
    # 保存最终模型和参数
    with open(results_dir / "model_config.json", 'w') as f:
        json.dump({
            'model_params': model_params,
            'training_params': training_params,
            'metrics': {k: float(v) if isinstance(v, np.float32) else v 
                       for k, v in metrics.items()}
        }, f, indent=2)
    
    logger.info(f"模型配置和指标已保存到 {results_dir / 'model_config.json'}")
    
    logger.info("训练完成")

def parse_args():
    """
    解析命令行参数
    
    Returns:
        argparse.Namespace: 解析后的参数
    """
    parser = argparse.ArgumentParser(description='超参数调优')
    
    # 基本参数
    parser.add_argument('--mode', type=str, default='grid_search', 
                      choices=['grid_search', 'train_best'],
                      help='运行模式：网格搜索或使用最佳参数训练')
    parser.add_argument('--best_params_file', type=str, default=None,
                      help='最佳参数文件路径，用于train_best模式')
    
    # 解析参数
    args = parser.parse_args()
    return args

def main():
    """主函数"""
    # 解析命令行参数
    args = parse_args()
    
    # 设置绘图风格
    setup_plot_style()
    
    if args.mode == 'grid_search':
        # 定义模型参数网格
        model_param_grid = {
            'hidden_size': [64, 128, 256],
            'num_layers': [1, 2, 3],
            'dropout': [0.1, 0.2, 0.3],
            'bidirectional': [True, False],
            'attention_size': [32, 64],
            'use_multi_view': [True, False],
            'use_attention': [True, False]
        }
        
        # 定义训练参数网格
        training_param_grid = {
            'learning_rate': [0.0001, 0.001, 0.01],
            'batch_size': [64, 128, 256],
            'optimizer': ['adam', 'rmsprop'],
            'early_stopping_patience': [5, 10]
        }
        
        # 执行网格搜索
        grid_search(model_param_grid, training_param_grid)
    
    elif args.mode == 'train_best':
        # 使用最佳参数训练模型
        if args.best_params_file is None:
            print("请提供最佳参数文件路径")
            sys.exit(1)
        
        train_with_best_params(args.best_params_file)
    
    else:
        print(f"未知模式: {args.mode}")
        sys.exit(1)

if __name__ == "__main__":
    main() 