#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import shutil
import logging
import argparse
from datetime import datetime

# 将项目根目录添加到系统路径
project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_dir)

from config.config import (
    RESULTS_DIR, MODEL_SAVE_DIR, LOG_DIR
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger('clean_models')

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='清理模型和日志文件')
    parser.add_argument('--all', action='store_true', default=False,
                        help='是否清理所有结果文件（默认只清理模型和日志）')
    return parser.parse_args()

def clean_directory(directory, message=""):
    """清理指定目录中的所有文件"""
    if os.path.exists(directory):
        for item in os.listdir(directory):
            item_path = os.path.join(directory, item)
            if os.path.isfile(item_path):
                os.remove(item_path)
                logger.info(f"已删除文件: {item_path}")
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)
                logger.info(f"已删除目录: {item_path}")
        logger.info(f"{message}清理完成")
    else:
        logger.warning(f"目录不存在: {directory}")

def main():
    """主函数"""
    args = parse_args()
    
    logger.info("开始清理模型和日志文件...")
    
    # 清理模型文件
    clean_directory(MODEL_SAVE_DIR, "模型文件")
    
    # 清理日志文件
    clean_directory(LOG_DIR, "日志文件")
    
    # 如果指定了--all参数，清理所有结果文件
    if args.all:
        logger.info("清理所有结果文件...")
        # 清理整个results目录
        clean_directory(RESULTS_DIR, "所有结果文件")
    
    logger.info("清理完成!")

if __name__ == "__main__":
    main() 