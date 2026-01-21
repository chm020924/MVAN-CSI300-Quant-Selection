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

# 将项目根目录添加到路径中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (
    RANDOM_SEED, EPOCHS, LEARNING_RATE, EARLY_STOPPING_PATIENCE,
    LABEL_TYPE, TIME_WINDOW, BATCH_SIZE, RESULTS_DIR, MODEL_SAVE_DIR, PLOT_DIR
)
from config.model_config import (
    MVAN_CONFIG, BASELINE_CONFIGS, FEATURE_GROUPS
)
from data.data_utils import get_dataloaders, load_samples, get_feature_dim
from models.mvan import MVAN
from models.baseline_models import MLP, TCN, Transformer, LightGBMWrapper
from models.model_utils import get_device
from training.trainer import Trainer, SklearnModelTrainer, get_optimizer, get_lr_scheduler, get_criterion
from training.evaluator import Evaluator
from training.backtest import BackTester, prepare_backtest_data
from utils.logger import setup_logger
from utils.visualization import setup_plot_style

def run_mvan_experiment(args):
    """
    运行MVAN模型实验
    
    Args:
        args: 命令行参数
    """
    # 设置随机种子
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    # 设置日志
    logger = setup_logger('mvan_experiment')
    logger.info("开始MVAN模型实验")
    logger.info(f"参数: {args}")
    
    # 准备结果目录
    experiment_dir = RESULTS_DIR / f"mvan_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(experiment_dir, exist_ok=True)
    os.makedirs(experiment_dir / "plots", exist_ok=True)
    
    # 获取设备
    device = get_device()
    logger.info(f"使用设备: {device}")
    
    # 加载数据
    logger.info("加载数据...")
    dataloaders = get_dataloaders(batch_size=BATCH_SIZE, use_multi_view=True)
    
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
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        bidirectional=args.bidirectional,
        attention_size=args.attention_size,
        num_classes=3 if LABEL_TYPE == 'classification' else 1,
        use_multi_view=args.use_multi_view,
        use_attention=args.use_attention
    )
    logger.info(f"创建MVAN模型: {model}")
    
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
        model_name='mvan',
        early_stopping_patience=EARLY_STOPPING_PATIENCE
    )
    
    # 绘制训练历史
    trainer.plot_history(experiment_dir / "plots" / "mvan_training_history.png")
    
    # 评估模型
    logger.info("评估模型...")
    evaluator = Evaluator(model, device=device, task_type=LABEL_TYPE)
    metrics = evaluator.evaluate_and_save(dataloaders['test'], experiment_dir, 'mvan')
    
    logger.info(f"测试集指标: {metrics}")
    
    # 回测
    predictions_df = evaluator.results.get('predictions')
    if predictions_df is not None:
        logger.info("执行回测...")
        backtest_data = prepare_backtest_data(predictions_df)
        backtester = BackTester(backtest_data)
        backtester.run_all_backtests()
        backtester.save_results(experiment_dir, 'mvan')
        
        # 输出回测指标
        metrics_df = backtester.compare_metrics()
        logger.info(f"回测指标:\n{metrics_df}")
    
    logger.info("MVAN实验完成")
    return metrics

def run_baseline_experiment(args, model_name):
    """
    运行基线模型实验
    
    Args:
        args: 命令行参数
        model_name: 模型名称
    """
    # 设置随机种子
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    # 设置日志
    logger = setup_logger(f'{model_name}_experiment')
    logger.info(f"开始{model_name}模型实验")
    logger.info(f"参数: {args}")
    
    # 准备结果目录
    experiment_dir = RESULTS_DIR / f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(experiment_dir, exist_ok=True)
    os.makedirs(experiment_dir / "plots", exist_ok=True)
    
    # 获取设备
    device = get_device()
    logger.info(f"使用设备: {device}")
    
    # 加载数据
    logger.info("加载数据...")
    
    if model_name in ['LightGBM']:
        # 对于sklearn类型的模型，需要直接加载样本
        train_samples = load_samples('train')
        valid_samples = load_samples('valid')
        test_samples = load_samples('test')
        
        # 提取特征和标签
        X_train = np.array([sample['features'].flatten() for sample in train_samples])
        y_train = np.array([sample['label'] for sample in train_samples])
        
        X_val = np.array([sample['features'].flatten() for sample in valid_samples])
        y_val = np.array([sample['label'] for sample in valid_samples])
        
        X_test = np.array([sample['features'].flatten() for sample in test_samples])
        y_test = np.array([sample['label'] for sample in test_samples])
        
        # 提取额外信息用于回测
        test_stock_info = pd.DataFrame({
            'stock_code': [sample['stock_code'] for sample in test_samples],
            'date': [sample['date'] for sample in test_samples],
            'future_return': [sample.get('future_return', 0) for sample in test_samples]
        })
    else:
        # 对于PyTorch模型，使用DataLoader
        dataloaders = get_dataloaders(batch_size=BATCH_SIZE, use_multi_view=False)
        
        # 获取样本来计算特征维度
        train_samples = load_samples('train')
        feature_dim = get_feature_dim(train_samples)
        logger.info(f"特征维度: {feature_dim}")
    
    # 创建模型
    if model_name == 'MLP':
        model = MLP(
            input_dim=feature_dim * TIME_WINDOW,
            hidden_layers=BASELINE_CONFIGS['MLP']['hidden_layers'],
            dropout=BASELINE_CONFIGS['MLP']['dropout'],
            num_classes=3 if LABEL_TYPE == 'classification' else 1,
            activation=BASELINE_CONFIGS['MLP']['activation']
        )
        logger.info(f"创建MLP模型: {model}")
        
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
            model_name=model_name.lower(),
            early_stopping_patience=EARLY_STOPPING_PATIENCE
        )
        
        # 绘制训练历史
        trainer.plot_history(experiment_dir / "plots" / f"{model_name.lower()}_training_history.png")
        
        # 评估模型
        logger.info("评估模型...")
        evaluator = Evaluator(model, device=device, task_type=LABEL_TYPE)
        metrics = evaluator.evaluate_and_save(dataloaders['test'], experiment_dir, model_name.lower())
        
        logger.info(f"测试集指标: {metrics}")
        
        # 回测
        predictions_df = evaluator.results.get('predictions')
        
    elif model_name == 'TCN':
        model = TCN(
            input_dim=feature_dim,
            num_channels=BASELINE_CONFIGS['TCN']['num_channels'],
            kernel_size=BASELINE_CONFIGS['TCN']['kernel_size'],
            dropout=BASELINE_CONFIGS['TCN']['dropout'],
            num_classes=3 if LABEL_TYPE == 'classification' else 1
        )
        logger.info(f"创建TCN模型: {model}")
        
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
            model_name=model_name.lower(),
            early_stopping_patience=EARLY_STOPPING_PATIENCE
        )
        
        # 绘制训练历史
        trainer.plot_history(experiment_dir / "plots" / f"{model_name.lower()}_training_history.png")
        
        # 评估模型
        logger.info("评估模型...")
        evaluator = Evaluator(model, device=device, task_type=LABEL_TYPE)
        metrics = evaluator.evaluate_and_save(dataloaders['test'], experiment_dir, model_name.lower())
        
        logger.info(f"测试集指标: {metrics}")
        
        # 回测
        predictions_df = evaluator.results.get('predictions')
        
    elif model_name == 'Transformer':
        model = Transformer(
            input_dim=feature_dim,
            d_model=BASELINE_CONFIGS['Transformer']['d_model'],
            nhead=BASELINE_CONFIGS['Transformer']['nhead'],
            num_encoder_layers=BASELINE_CONFIGS['Transformer']['num_encoder_layers'],
            dim_feedforward=BASELINE_CONFIGS['Transformer']['dim_feedforward'],
            dropout=BASELINE_CONFIGS['Transformer']['dropout'],
            num_classes=3 if LABEL_TYPE == 'classification' else 1
        )
        logger.info(f"创建Transformer模型: {model}")
        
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
            model_name=model_name.lower(),
            early_stopping_patience=EARLY_STOPPING_PATIENCE
        )
        
        # 绘制训练历史
        trainer.plot_history(experiment_dir / "plots" / f"{model_name.lower()}_training_history.png")
        
        # 评估模型
        logger.info("评估模型...")
        evaluator = Evaluator(model, device=device, task_type=LABEL_TYPE)
        metrics = evaluator.evaluate_and_save(dataloaders['test'], experiment_dir, model_name.lower())
        
        logger.info(f"测试集指标: {metrics}")
        
        # 回测
        predictions_df = evaluator.results.get('predictions')
        
    elif model_name == 'LightGBM':
        # 创建LightGBM包装器
        model = LightGBMWrapper(
            num_leaves=BASELINE_CONFIGS['LightGBM']['num_leaves'],
            max_depth=BASELINE_CONFIGS['LightGBM']['max_depth'],
            learning_rate=BASELINE_CONFIGS['LightGBM']['learning_rate'],
            n_estimators=BASELINE_CONFIGS['LightGBM']['n_estimators'],
            subsample=BASELINE_CONFIGS['LightGBM']['subsample'],
            colsample_bytree=BASELINE_CONFIGS['LightGBM']['colsample_bytree'],
            task='classification' if LABEL_TYPE == 'classification' else 'regression'
        )
        logger.info(f"创建LightGBM模型")
        
        # 创建训练器
        trainer = SklearnModelTrainer(model, task_type=LABEL_TYPE)
        
        # 训练模型
        logger.info("开始训练模型...")
        history = trainer.train(X_train, y_train, X_val, y_val, model_name=model_name.lower())
        
        # 评估模型
        logger.info("评估模型...")
        evaluator = Evaluator(model, task_type=LABEL_TYPE)
        metrics = evaluator.evaluate_sklearn_model(X_test, y_test, stock_info=test_stock_info)
        evaluator.save_results(experiment_dir, model_name.lower())
        
        logger.info(f"测试集指标: {metrics}")
        
        # 回测
        predictions_df = evaluator.results.get('predictions')
    
    else:
        logger.error(f"未知模型: {model_name}")
        return None
    
    # 执行回测
    if predictions_df is not None:
        logger.info("执行回测...")
        backtest_data = prepare_backtest_data(predictions_df)
        backtester = BackTester(backtest_data)
        backtester.run_all_backtests()
        backtester.save_results(experiment_dir, model_name.lower())
        
        # 输出回测指标
        metrics_df = backtester.compare_metrics()
        logger.info(f"回测指标:\n{metrics_df}")
    
    logger.info(f"{model_name}实验完成")
    return metrics

def parse_args():
    """
    解析命令行参数
    
    Returns:
        argparse.Namespace: 解析后的参数
    """
    parser = argparse.ArgumentParser(description='运行股票选择实验')
    
    # 基本参数
    parser.add_argument('--model', type=str, default='MVAN', 
                        choices=['MVAN', 'MLP', 'TCN', 'Transformer', 'LightGBM', 'all'],
                        help='要运行的模型')
    parser.add_argument('--epochs', type=int, default=EPOCHS, help='训练轮数')
    parser.add_argument('--lr', type=float, default=LEARNING_RATE, help='学习率')
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE, help='批次大小')
    
    # MVAN模型参数
    parser.add_argument('--hidden_size', type=int, default=MVAN_CONFIG['hidden_size'], help='隐藏层大小')
    parser.add_argument('--num_layers', type=int, default=MVAN_CONFIG['num_layers'], help='GRU层数')
    parser.add_argument('--dropout', type=float, default=MVAN_CONFIG['dropout'], help='Dropout率')
    parser.add_argument('--bidirectional', action='store_true', default=MVAN_CONFIG['bidirectional'], help='是否使用双向GRU')
    parser.add_argument('--attention_size', type=int, default=MVAN_CONFIG['attention_size'], help='注意力层大小')
    parser.add_argument('--use_multi_view', action='store_true', default=True, help='是否使用多视角结构')
    parser.add_argument('--use_attention', action='store_true', default=True, help='是否使用注意力机制')
    
    # 解析参数
    args = parser.parse_args()
    return args

def main():
    """主函数"""
    # 解析命令行参数
    args = parse_args()
    
    # 设置绘图风格
    setup_plot_style()
    
    # 根据模型选择运行实验
    if args.model == 'MVAN':
        run_mvan_experiment(args)
    elif args.model == 'MLP':
        run_baseline_experiment(args, 'MLP')
    elif args.model == 'TCN':
        run_baseline_experiment(args, 'TCN')
    elif args.model == 'Transformer':
        run_baseline_experiment(args, 'Transformer')
    elif args.model == 'LightGBM':
        run_baseline_experiment(args, 'LightGBM')
    elif args.model == 'all':
        # 运行所有模型
        run_mvan_experiment(args)
        run_baseline_experiment(args, 'MLP')
        run_baseline_experiment(args, 'TCN')
        run_baseline_experiment(args, 'Transformer')
        run_baseline_experiment(args, 'LightGBM')
    else:
        print(f"未知模型: {args.model}")
        sys.exit(1)

if __name__ == "__main__":
    main()
