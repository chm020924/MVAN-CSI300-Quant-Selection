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

# 将项目根目录添加到路径中
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (
    RANDOM_SEED, EPOCHS, LEARNING_RATE, EARLY_STOPPING_PATIENCE,
    LABEL_TYPE, BATCH_SIZE, RESULTS_DIR
)
from config.model_config import (
    MVAN_CONFIG, FEATURE_GROUPS, ABLATION_CONFIGS
)
from data.data_utils import get_dataloaders, load_samples, get_feature_dim
from models.mvan import MVAN
from models.model_utils import get_device
from training.trainer import Trainer, get_optimizer, get_lr_scheduler, get_criterion
from training.evaluator import Evaluator
from training.backtest import BackTester, prepare_backtest_data
from utils.logger import setup_logger
from utils.visualization import setup_plot_style
from utils.metrics import calculate_ic_ir

def run_ablation_experiment(experiment_name: str, config: Dict, args):
    """
    运行单个消融实验
    
    Args:
        experiment_name: 实验名称
        config: 实验配置
        args: 命令行参数
    """
    # 设置随机种子
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    # 设置日志
    logger = setup_logger(f'ablation_{experiment_name}')
    logger.info(f"开始消融实验: {experiment_name}")
    logger.info(f"配置: {config}")
    
    # 准备结果目录
    experiment_dir = RESULTS_DIR / f"ablation_{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(experiment_dir, exist_ok=True)
    os.makedirs(experiment_dir / "plots", exist_ok=True)
    
    # 获取设备
    device = get_device()
    logger.info(f"使用设备: {device}")
    
    # 从配置中获取多视角和注意力参数
    use_multi_view = config.get('use_multi_view', True)
    use_attention = config.get('use_attention', True)
    
    # 加载数据
    logger.info("加载数据...")
    dataloaders = get_dataloaders(batch_size=BATCH_SIZE, use_multi_view=use_multi_view)
    
    # 获取样本来计算特征维度
    train_samples = load_samples('train')
    feature_dim = get_feature_dim(train_samples)
    logger.info(f"特征维度: {feature_dim}")
    
    # 准备特征组，根据配置可能会进行限制
    if 'feature_groups' in config:
        # 仅使用指定的特征组
        selected_groups = config['feature_groups']
        input_sizes = {
            group: len(indices) for group, indices in FEATURE_GROUPS.items()
            if group in selected_groups and indices
        }
    elif 'selected_features' in config:
        # 仅使用指定的特征
        selected_features = config['selected_features']
        # 对于单一特征组，不使用多视角
        use_multi_view = False
        input_sizes = {'features': len(selected_features)}
    else:
        # 使用所有特征组
        input_sizes = {
            view_name: len(feature_indices)
            for view_name, feature_indices in FEATURE_GROUPS.items()
            if feature_indices
        }
    
    logger.info(f"视角特征维度: {input_sizes}")
    
    # 创建MVAN模型
    model = MVAN(
        input_sizes=input_sizes,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        bidirectional=args.bidirectional,
        attention_size=args.attention_size,
        num_classes=3 if LABEL_TYPE == 'classification' else 1,
        use_multi_view=use_multi_view,
        use_attention=use_attention
    )
    logger.info(f"创建模型: {model}")
    
    # 损失函数
    criterion = get_criterion(LABEL_TYPE)
    
    # 优化器
    optimizer = get_optimizer(model, 'adam', args.lr)
    
    # 学习率调度器
    lr_scheduler = get_lr_scheduler(optimizer, 'reduce_on_plateau')
    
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
        epochs=args.epochs,
        model_name=f'ablation_{experiment_name}',
        early_stopping_patience=EARLY_STOPPING_PATIENCE
    )
    
    # 绘制训练历史
    trainer.plot_history(experiment_dir / "plots" / f"{experiment_name}_training_history.png")
    
    # 评估模型
    logger.info("评估模型...")
    evaluator = Evaluator(model, device=device, task_type=LABEL_TYPE)
    metrics = evaluator.evaluate_and_save(dataloaders['test'], experiment_dir, experiment_name)
    
    logger.info(f"测试集指标: {metrics}")
    
    # 回测
    predictions_df = evaluator.results.get('predictions')
    if predictions_df is not None:
        logger.info("执行回测...")
        backtest_data = prepare_backtest_data(predictions_df)
        backtester = BackTester(backtest_data)
        backtester.run_all_backtests()
        backtester.save_results(experiment_dir, experiment_name)
        
        # 输出回测指标
        metrics_df = backtester.compare_metrics()
        logger.info(f"回测指标:\n{metrics_df}")
        
        # 保存回测指标
        metrics_df.to_csv(experiment_dir / f"{experiment_name}_backtest_metrics.csv")
    
    logger.info(f"消融实验 {experiment_name} 完成")
    
    # 返回主要指标
    result = {
        'experiment_name': experiment_name,
        'metrics': metrics
    }
    
    if 'predictions' in evaluator.results:
        # 计算IC IR
        if 'date' in evaluator.results['predictions'] and 'future_return' in evaluator.results['predictions']:
            daily_ic = evaluator.analyze_predictions_by_date()['ic']
            ic_ir_metrics = calculate_ic_ir(daily_ic)
            result['ic_ir'] = ic_ir_metrics
    
    return result

def run_all_ablation_experiments(args):
    """
    运行所有消融实验
    
    Args:
        args: 命令行参数
    """
    logger = setup_logger('ablation_experiments')
    logger.info("开始所有消融实验")
    
    # 准备结果目录
    results_dir = RESULTS_DIR / f"ablation_experiments_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(results_dir, exist_ok=True)
    
    all_results = []
    
    # 运行所有配置的消融实验
    for experiment_name, config in ABLATION_CONFIGS.items():
        try:
            logger.info(f"运行消融实验: {experiment_name}")
            result = run_ablation_experiment(experiment_name, config, args)
            all_results.append(result)
        except Exception as e:
            logger.error(f"消融实验 {experiment_name} 失败: {str(e)}", exc_info=True)
    
    # 汇总实验结果
    logger.info("汇总实验结果...")
    
    summary = {}
    for result in all_results:
        experiment_name = result['experiment_name']
        metrics = result['metrics']
        
        # 提取主要指标
        summary[experiment_name] = {
            'accuracy': metrics.get('accuracy', None),
            'macro_f1': metrics.get('macro_f1', None),
            'ic': metrics.get('ic', None),
            'rank_ic': metrics.get('rank_ic', None),
        }
        
        # 添加IC IR指标
        if 'ic_ir' in result:
            summary[experiment_name]['mean_ic'] = result['ic_ir'].get('mean_ic', None)
            summary[experiment_name]['ic_ir'] = result['ic_ir'].get('ic_ir', None)
    
    # 将汇总结果转换为DataFrame
    summary_df = pd.DataFrame.from_dict(summary, orient='index')
    
    # 保存汇总结果
    summary_df.to_csv(results_dir / "ablation_summary.csv")
    logger.info(f"汇总结果已保存到 {results_dir / 'ablation_summary.csv'}")
    
    # 以JSON格式保存完整结果
    with open(results_dir / "ablation_full_results.json", 'w') as f:
        # 将不可序列化的对象转换为字符串
        json_results = []
        for result in all_results:
            json_result = {
                'experiment_name': result['experiment_name'],
                'metrics': {k: float(v) if isinstance(v, np.float32) else v for k, v in result['metrics'].items()}
            }
            if 'ic_ir' in result:
                json_result['ic_ir'] = {k: float(v) if isinstance(v, np.float32) else v for k, v in result['ic_ir'].items()}
            json_results.append(json_result)
            
        json.dump(json_results, f, indent=2)
    
    # 绘制比较图表
    try:
        import matplotlib.pyplot as plt
        
        # 准确率和F1比较
        if 'accuracy' in summary_df.columns and 'macro_f1' in summary_df.columns:
            fig, ax = plt.subplots(figsize=(10, 6))
            summary_df[['accuracy', 'macro_f1']].plot(kind='bar', ax=ax)
            plt.title('准确率和F1分数比较')
            plt.ylabel('分数')
            plt.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            plt.savefig(results_dir / "ablation_accuracy_f1_comparison.png")
            plt.close()
        
        # IC和RankIC比较
        if 'ic' in summary_df.columns and 'rank_ic' in summary_df.columns:
            fig, ax = plt.subplots(figsize=(10, 6))
            summary_df[['ic', 'rank_ic']].plot(kind='bar', ax=ax)
            plt.title('IC和RankIC比较')
            plt.ylabel('分数')
            plt.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            plt.savefig(results_dir / "ablation_ic_comparison.png")
            plt.close()
    
    except Exception as e:
        logger.error(f"绘制比较图表失败: {str(e)}")
    
    logger.info("所有消融实验完成")
    return summary_df

def parse_args():
    """
    解析命令行参数
    
    Returns:
        argparse.Namespace: 解析后的参数
    """
    parser = argparse.ArgumentParser(description='运行MVAN消融实验')
    
    # 基本参数
    parser.add_argument('--experiment', type=str, default='all', 
                      help='要运行的消融实验，指定实验名称或all运行所有')
    parser.add_argument('--epochs', type=int, default=EPOCHS, help='训练轮数')
    parser.add_argument('--lr', type=float, default=LEARNING_RATE, help='学习率')
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE, help='批次大小')
    
    # 模型参数
    parser.add_argument('--hidden_size', type=int, default=MVAN_CONFIG['hidden_size'], help='隐藏层大小')
    parser.add_argument('--num_layers', type=int, default=MVAN_CONFIG['num_layers'], help='GRU层数')
    parser.add_argument('--dropout', type=float, default=MVAN_CONFIG['dropout'], help='Dropout率')
    parser.add_argument('--bidirectional', action='store_true', default=MVAN_CONFIG['bidirectional'], help='是否使用双向GRU')
    parser.add_argument('--attention_size', type=int, default=MVAN_CONFIG['attention_size'], help='注意力层大小')
    
    # 解析参数
    args = parser.parse_args()
    return args

def main():
    """主函数"""
    # 解析命令行参数
    args = parse_args()
    
    # 设置绘图风格
    setup_plot_style()
    
    # 根据参数选择运行实验
    if args.experiment == 'all':
        # 运行所有消融实验
        run_all_ablation_experiments(args)
    elif args.experiment in ABLATION_CONFIGS:
        # 运行特定的消融实验
        config = ABLATION_CONFIGS[args.experiment]
        run_ablation_experiment(args.experiment, config, args)
    else:
        print(f"未知实验: {args.experiment}")
        print(f"可用实验: {list(ABLATION_CONFIGS.keys())}")
        sys.exit(1)

if __name__ == "__main__":
    main() 