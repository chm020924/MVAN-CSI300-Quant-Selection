#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import logging
import argparse
from datetime import datetime

# 将项目根目录添加到系统路径
project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_dir)

from models.model_manager import ModelManager

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(project_dir, 'results', 'logs', f'train_baseline_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'))
    ]
)

logger = logging.getLogger('train_baseline')

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='训练基准模型')
    parser.add_argument('--use_full_data', action='store_true', default=False,
                        help='是否使用全时段股票数据（默认为False，使用分阶段股票池数据）')
    parser.add_argument('--verbose', action='store_true', default=False,
                        help='是否输出详细训练信息')
    return parser.parse_args()

def main():
    """主函数"""
    args = parse_args()
    
    logger.info(f"开始训练基准模型，{'使用全时段股票数据' if args.use_full_data else '使用分阶段股票池数据'}...")
    
    # 初始化模型管理器
    model_manager = ModelManager()
    
    # 训练模型
    model, history = model_manager.train_model(
        model_type='baseline',
        use_full_data=args.use_full_data,
        save_model=True,
        verbose=1 if args.verbose else 0
    )
    
    logger.info("基准模型训练完成!")
    
if __name__ == '__main__':
    main()
    print("训练完成!") 