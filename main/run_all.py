#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
一键执行所有步骤：数据处理、特征工程、模型训练与评估、可视化
"""

import os
import sys
import subprocess
import argparse
import logging
from pathlib import Path
import time

# 将项目根目录添加到路径中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.logger import setup_logger

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='一键执行所有步骤')
    parser.add_argument('--skip_data', action='store_true', default=False, help='跳过数据处理步骤')
    parser.add_argument('--skip_feature', action='store_true', default=False, help='跳过特征工程步骤')
    parser.add_argument('--skip_train_mvan', action='store_true', default=False, help='跳过MVAN模型训练')
    parser.add_argument('--skip_train_baseline', action='store_true', default=False, help='跳过基线模型训练')
    parser.add_argument('--skip_vis', action='store_true', default=False, help='跳过可视化步骤')
    parser.add_argument('--baseline_models', type=str, default='LightGBM', 
                      choices=['MLP', 'TCN', 'Transformer', 'LightGBM', 'all'],
                      help='要训练的基线模型')
    return parser.parse_args()

def run_command(command, name):
    """
    运行命令并记录结果
    
    Args:
        command: 要运行的命令
        name: 步骤名称
    
    Returns:
        bool: 是否成功执行
    """
    logger = setup_logger('run_all')
    logger.info(f"开始执行: {name}")
    logger.info(f"命令: {command}")
    
    start_time = time.time()
    try:
        process = subprocess.run(command, shell=True, check=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        end_time = time.time()
        logger.info(f"{name} 执行成功，耗时 {end_time - start_time:.2f} 秒")
        logger.debug(f"输出: {process.stdout.decode('utf-8', errors='replace')}")
        
        if process.stderr:
            logger.warning(f"错误输出: {process.stderr.decode('utf-8', errors='replace')}")
        
        return True
    
    except subprocess.CalledProcessError as e:
        end_time = time.time()
        logger.error(f"{name} 执行失败，耗时 {end_time - start_time:.2f} 秒")
        logger.error(f"错误码: {e.returncode}")
        logger.error(f"输出: {e.stdout.decode('utf-8', errors='replace') if e.stdout else 'None'}")
        logger.error(f"错误输出: {e.stderr.decode('utf-8', errors='replace') if e.stderr else 'None'}")
        return False
    
    except Exception as e:
        end_time = time.time()
        logger.error(f"{name} 执行时发生异常，耗时 {end_time - start_time:.2f} 秒")
        logger.error(f"异常: {str(e)}")
        return False

def main():
    """主函数"""
    args = parse_args()
    
    # 配置日志
    logging.basicConfig(level=logging.INFO, 
                      format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                      handlers=[
                          logging.StreamHandler(),
                          logging.FileHandler('results/logs/run_all.log', mode='w')
                      ])
    
    logger = setup_logger('run_all')
    logger.info("开始执行所有步骤")
    
    # 当前目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 定义每个步骤的命令
    commands = []
    
    # 数据处理
    if not args.skip_data:
        commands.append(("python main/01_data_processing.py --step data", "数据处理"))
    
    # 特征工程
    if not args.skip_feature:
        commands.append(("python main/01_data_processing.py --step feature", "特征工程"))
    
    # MVAN模型训练
    if not args.skip_train_mvan:
        commands.append(("python main/02_train_mvan.py", "MVAN模型训练"))
    
    # 基线模型训练
    if not args.skip_train_baseline:
        commands.append((f"python main/03_train_baseline.py --model {args.baseline_models}", "基线模型训练"))
    
    # 可视化
    if not args.skip_vis:
        commands.append(("python main/04_visualization.py --target all", "可视化与模型对比"))
    
    # 执行命令
    results = []
    for command, name in commands:
        success = run_command(command, name)
        results.append((name, success))
    
    # 打印执行结果摘要
    logger.info("执行结果摘要:")
    for name, success in results:
        logger.info(f"{name}: {'成功' if success else '失败'}")
    
    # 计算总体结果
    if all(success for _, success in results):
        logger.info("所有步骤执行成功")
        return 0
    else:
        logger.error("部分步骤执行失败")
        return 1

if __name__ == "__main__":
    sys.exit(main()) 