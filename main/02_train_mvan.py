#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MVAN模型训练与测试脚本
"""

import os
import sys
import logging
import argparse
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# 将项目根目录添加到系统路径
project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_dir)

from config.config import (
    RANDOM_SEED, EPOCHS, LEARNING_RATE, EARLY_STOPPING_PATIENCE,
    LABEL_TYPE, TIME_WINDOW, BATCH_SIZE, RESULTS_DIR
)
from config.model_config import MVAN_CONFIG, FEATURE_GROUPS
from data.data_utils import get_dataloaders, load_samples, get_feature_dim
from models.mvan import MVAN
from models.model_utils import get_device
from training.trainer import Trainer
from training.evaluator import Evaluator
from training.backtest import BackTester, prepare_backtest_data
from utils.logger import setup_logger
from utils.visualization import setup_plot_style
from models.model_manager import ModelManager

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(project_dir, 'results', 'logs', f'train_mvan_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'))
    ]
)

logger = logging.getLogger('train_mvan')

def setup_directories():
    """创建必要的目录"""
    dirs = [
        'results',
        'results/models',
        'results/logs',
        'results/plots',
        'results/backtest_results'
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='训练多视角注意力网络模型')
    parser.add_argument('--use_full_data', action='store_true', default=False,
                        help='是否使用全时段股票数据（默认为False，使用分阶段股票池数据）')
    parser.add_argument('--verbose', action='store_true', default=False,
                        help='是否输出详细训练信息')
    return parser.parse_args()

def train_mvan(args):
    """训练MVAN模型"""
    # 设置随机种子
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    # 设置日志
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
        hidden_size=MVAN_CONFIG['hidden_size'],
        num_layers=MVAN_CONFIG['num_layers'],
        dropout=MVAN_CONFIG['dropout'],
        bidirectional=MVAN_CONFIG['bidirectional'],
        attention_size=MVAN_CONFIG['attention_size'],
        num_classes=3 if LABEL_TYPE == 'classification' else 1,
        use_multi_view=True,
        use_attention=True
    )
    logger.info(f"创建MVAN模型: {model}")
    
    # 损失函数
    if LABEL_TYPE == 'classification':
        criterion = torch.nn.CrossEntropyLoss()
    else:
        criterion = torch.nn.MSELoss()
    
    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 学习率调度器
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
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
        epochs=EPOCHS,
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
    if not args.no_backtest:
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

def main():
    """主函数"""
    args = parse_args()
    
    # 设置绘图风格
    setup_plot_style()
    
    # 创建必要的目录
    setup_directories()
    
    logger.info(f"开始训练MVAN模型，{'使用全时段股票数据' if args.use_full_data else '使用分阶段股票池数据'}...")
    
    # 初始化模型管理器
    model_manager = ModelManager()
    
    # 训练模型
    model, history = model_manager.train_model(
        model_type='mvan',
        use_full_data=args.use_full_data,
        save_model=True,
        verbose=1 if args.verbose else 0
    )
    
    logger.info("MVAN模型训练完成!")
    
if __name__ == "__main__":
    main()
    print("训练完成!") 