#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据处理和特征工程脚本
"""

import os
import sys
import logging
import argparse
from pathlib import Path

# 将项目根目录添加到路径中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.data_processor import DataProcessor
from data.feature_engineer import FeatureEngineer
from utils.logger import setup_logger
from config.config import PROCESSED_DATA_DIR

def setup_directories():
    """
    创建必要的目录结构
    """
    dirs = [
        'results',
        'results/models',
        'results/logs',
        'results/plots',
        'results/backtest_results',
        PROCESSED_DATA_DIR
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)

def process_data():
    """
    数据处理流程
    """
    # 配置日志显示在控制台
    logging.basicConfig(level=logging.INFO, 
                      format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                      force=True)
    
    logger = setup_logger('data_processing')
    logger.info("开始数据处理流程...")
    
    try:
        # 创建数据处理器并运行处理流程
        processor = DataProcessor()
        processor.process_pipeline()
        logger.info("数据处理流程完成")
    except Exception as e:
        logger.error(f"数据处理过程中发生错误: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())

def create_features():
    """
    特征工程流程
    """
    logger = setup_logger('feature_engineering')
    logger.info("开始特征工程流程...")
    
    try:
        # 创建特征工程器并运行特征工程流程
        feature_engineer = FeatureEngineer()
        feature_engineer.process_pipeline()
        logger.info("特征工程流程完成")
    except Exception as e:
        logger.error(f"特征工程过程中发生错误: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='数据处理和特征工程脚本')
    parser.add_argument('--step', type=str, choices=['data', 'feature', 'all'], default='all',
                      help='执行的步骤: data=仅数据处理, feature=仅特征工程, all=全部执行')
    return parser.parse_args()

def main():
    """主函数"""
    args = parse_args()
    
    # 创建必要的目录
    setup_directories()
    
    if args.step in ['data', 'all']:
        process_data()
    
    if args.step in ['feature', 'all']:
        create_features()
    
    print("处理完成!")

if __name__ == "__main__":
    main() 