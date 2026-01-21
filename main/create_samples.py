#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import logging
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
from datetime import datetime

# 将项目根目录添加到系统路径
project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_dir)

from config.config import (
    PROCESSED_DATA_DIR, TIME_WINDOW, PRED_WINDOW, LABEL_TYPE, LABEL_THRESHOLDS
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(project_dir, 'results', 'logs', f'create_samples_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'))
    ]
)

logger = logging.getLogger('create_samples')

def load_feature_data(file_name):
    """加载带特征的数据文件"""
    file_path = os.path.join(PROCESSED_DATA_DIR, file_name)
    logger.info(f"加载数据: {file_path}")
    return pd.read_parquet(file_path)

def get_feature_columns(df):
    """获取特征列名"""
    # 排除非特征列
    exclude_cols = ['stock_code', 'stock_name', 'date', 'label', 'future_return']
    # 获取所有数值列
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # 过滤出特征列
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    return feature_cols

def create_labels(df):
    """
    根据未来收益率创建标签
    """
    logger.info("创建标签...")
    
    # 确保数据已加载
    if df is None:
        raise ValueError("数据为空")
    
    # 复制数据框
    df = df.copy()
    
    # 按股票和日期排序
    df = df.sort_values(['stock_code', 'date']).reset_index(drop=True)
    
    # 初始化列
    df['future_return'] = np.nan
    df['label'] = -1  # 默认为-1表示无效
    
    # 计算未来收益率和标签
    for stock_code in tqdm(df['stock_code'].unique(), desc="创建标签"):
        mask = df['stock_code'] == stock_code
        stock_data = df.loc[mask].copy()
        
        # 计算未来N天的收益率
        stock_data['future_return'] = stock_data['close_price'].pct_change(-PRED_WINDOW).shift(1)
        
        if LABEL_TYPE == "classification":
            # 去除无效值
            valid_mask = ~stock_data['future_return'].isna()
            if valid_mask.sum() > 0:
                valid_returns = stock_data.loc[valid_mask, 'future_return']
                
                # 使用分位数计算标签
                quantiles = np.nanquantile(valid_returns, [LABEL_THRESHOLDS[0], LABEL_THRESHOLDS[1]])
                
                # 0: 弱, 1: 中, 2: 强
                stock_data.loc[valid_mask & (stock_data['future_return'] <= quantiles[0]), 'label'] = 0
                stock_data.loc[valid_mask & (stock_data['future_return'] > quantiles[0]) & 
                              (stock_data['future_return'] <= quantiles[1]), 'label'] = 1
                stock_data.loc[valid_mask & (stock_data['future_return'] > quantiles[1]), 'label'] = 2
        else:  # 回归问题
            stock_data.loc[valid_mask, 'label'] = stock_data.loc[valid_mask, 'future_return']
        
        # 更新原始数据
        df.loc[mask, 'future_return'] = stock_data['future_return']
        df.loc[mask, 'label'] = stock_data['label']
    
    # 确保label为整数类型（如果是分类问题）
    if LABEL_TYPE == "classification":
        df['label'] = df['label'].astype(np.int32)
    
    logger.info("标签创建完成")
    return df

def create_sliding_window_samples(df, feature_cols, name):
    """创建滑动窗口样本"""
    logger.info(f"为 {name} 创建滑动窗口样本...")
    samples = []
    
    # 按股票代码分组处理
    for stock_code, group in tqdm(df.groupby('stock_code'), desc=f"处理{name}"):
        # 按日期排序
        group = group.sort_values('date').reset_index(drop=True)
        
        # 确保数据长度足够
        if len(group) < TIME_WINDOW + 1:  # 至少需要时间窗口长度+1才能创建样本
            continue
        
        # 创建滑动窗口样本
        for i in range(len(group) - TIME_WINDOW):
            # 特征窗口 (T-9 ~ T)
            window = group.iloc[i:i+TIME_WINDOW]
            
            # 提取特征
            features = window[feature_cols].values
            
            # 提取标签（窗口结束后的下一个时间点）
            if i + TIME_WINDOW < len(group):
                label = group.iloc[i + TIME_WINDOW]['label']
                future_return = group.iloc[i + TIME_WINDOW]['future_return']
                date = group.iloc[i + TIME_WINDOW - 1]['date']  # 窗口最后一天的日期
                
                # 跳过无效标签
                if label == -1 or np.isnan(future_return):
                    continue
                
                # 创建样本
                sample = {
                    'stock_code': stock_code,
                    'date': date,
                    'features': features,
                    'label': label,
                    'future_return': future_return
                }
                
                samples.append(sample)
    
    # 保存样本
    filename = f'{name}_samples.pkl'
    save_path = os.path.join(PROCESSED_DATA_DIR, filename)
    logger.info(f"保存 {len(samples)} 个样本到 {save_path}")
    with open(save_path, 'wb') as f:
        pickle.dump(samples, f)
    
    return samples

def main():
    """主函数"""
    logger.info("开始创建滑动窗口样本...")
    
    # 加载各数据集
    train_data = load_feature_data('train_with_features.parquet')
    valid_data = load_feature_data('valid_with_features.parquet')
    test_data = load_feature_data('test_with_features.parquet')
    
    # 创建标签
    logger.info("为训练集创建标签...")
    train_data = create_labels(train_data)
    logger.info("为验证集创建标签...")
    valid_data = create_labels(valid_data)
    logger.info("为测试集创建标签...")
    test_data = create_labels(test_data)
    
    # 尝试加载全时段数据集
    try:
        train_full_data = load_feature_data('train_full_with_features.parquet')
        valid_full_data = load_feature_data('valid_full_with_features.parquet')
        test_full_data = load_feature_data('test_full_with_features.parquet')
        
        # 创建标签
        logger.info("为全时段训练集创建标签...")
        train_full_data = create_labels(train_full_data)
        logger.info("为全时段验证集创建标签...")
        valid_full_data = create_labels(valid_full_data)
        logger.info("为全时段测试集创建标签...")
        test_full_data = create_labels(test_full_data)
        
        has_full_data = True
    except:
        logger.info("找不到全时段数据集，只处理分阶段数据集")
        has_full_data = False
    
    # 获取特征列
    feature_cols = get_feature_columns(train_data)
    logger.info(f"特征数量: {len(feature_cols)}")
    
    # 创建分阶段数据集的样本
    train_samples = create_sliding_window_samples(train_data, feature_cols, 'train')
    valid_samples = create_sliding_window_samples(valid_data, feature_cols, 'valid')
    test_samples = create_sliding_window_samples(test_data, feature_cols, 'test')
    
    # 如果有全时段数据，也创建其样本
    if has_full_data:
        train_full_samples = create_sliding_window_samples(train_full_data, feature_cols, 'train_full')
        valid_full_samples = create_sliding_window_samples(valid_full_data, feature_cols, 'valid_full')
        test_full_samples = create_sliding_window_samples(test_full_data, feature_cols, 'test_full')
    
    logger.info("滑动窗口样本创建完成")

if __name__ == "__main__":
    main()
    print("样本创建完成!") 