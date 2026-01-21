import os
import pickle
import json
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import List, Tuple, Dict, Any

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Dropout, Concatenate, TimeDistributed, Flatten, Attention, MultiHeadAttention
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
from tensorflow.keras.utils import to_categorical

from config.config import (
    PROCESSED_DATA_DIR, MODEL_SAVE_DIR, LOG_DIR, 
    BATCH_SIZE, EPOCHS, LEARNING_RATE, EARLY_STOPPING_PATIENCE, 
    LABEL_TYPE
)

logger = logging.getLogger(__name__)

class ModelManager:
    """
    模型管理器，负责模型的训练、评估和预测
    """
    
    def __init__(self):
        """初始化模型管理器"""
        self.X_train = None
        self.y_train = None
        self.X_valid = None
        self.y_valid = None
        self.X_test = None
        self.y_test = None
        self.stock_dates_train = None
        self.stock_dates_valid = None
        self.stock_dates_test = None
        self.input_shape = None
        self.n_classes = None
        self.using_full_period_data = False
    
    def load_samples(self, file_name: str) -> List[Dict[str, Any]]:
        """
        从pickle文件加载样本数据
        
        Args:
            file_name: 文件名
            
        Returns:
            样本列表
        """
        file_path = os.path.join(PROCESSED_DATA_DIR, file_name)
        with open(file_path, 'rb') as f:
            samples = pickle.load(f)
        return samples
    
    def extract_features_labels(self, samples: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, pd.Timestamp]]]:
        """
        从样本中提取特征和标签
        
        Args:
            samples: 样本列表
            
        Returns:
            特征数组、标签数组和股票日期元组列表
        """
        X = np.array([sample['features'] for sample in samples])
        y = np.array([sample['label'] for sample in samples])
        stock_dates = [(sample['stock_code'], sample['date']) for sample in samples]
        
        return X, y, stock_dates
        
    def load_data(self, model_type: str = 'mvan'):
        """
        加载训练数据
        
        Args:
            model_type: 模型类型，'mvan'或'baseline'
        """
        logger.info(f"开始加载{model_type}模型的训练数据...")
        
        # 确定加载数据类型 - 默认加载全时段股票数据，如果不可用则加载分阶段股票池数据
        try:
            logger.info("尝试加载全时段股票数据...")
            train_samples = self.load_samples('train_full_samples.pkl')
            valid_samples = self.load_samples('valid_full_samples.pkl')
            test_samples = self.load_samples('test_full_samples.pkl')
            logger.info("成功加载全时段股票数据")
            self.using_full_period_data = True
        except:
            logger.info("全时段股票数据不可用，加载分阶段股票池数据...")
            train_samples = self.load_samples('train_samples.pkl')
            valid_samples = self.load_samples('valid_samples.pkl')
            test_samples = self.load_samples('test_samples.pkl')
            logger.info("成功加载分阶段股票池数据")
            self.using_full_period_data = False
        
        logger.info(f"训练样本: {len(train_samples)}, 验证样本: {len(valid_samples)}, 测试样本: {len(test_samples)}")
        
        # 提取特征和标签
        self.X_train, self.y_train, self.stock_dates_train = self.extract_features_labels(train_samples)
        self.X_valid, self.y_valid, self.stock_dates_valid = self.extract_features_labels(valid_samples)
        self.X_test, self.y_test, self.stock_dates_test = self.extract_features_labels(test_samples)
        
        # 统计信息
        train_stocks = len(set([sd[0] for sd in self.stock_dates_train]))
        valid_stocks = len(set([sd[0] for sd in self.stock_dates_valid]))
        test_stocks = len(set([sd[0] for sd in self.stock_dates_test]))
        logger.info(f"训练集股票数: {train_stocks}, 验证集股票数: {valid_stocks}, 测试集股票数: {test_stocks}")
        
        # 保存特征形状
        time_steps = self.X_train.shape[1]  # 时间窗口
        n_features = self.X_train.shape[2]  # 特征数
        self.input_shape = (time_steps, n_features)
        logger.info(f"输入形状: {self.input_shape}")
        
        # 对于分类问题，转换为one-hot编码
        if LABEL_TYPE == 'classification':
            self.n_classes = len(np.unique(self.y_train))
            logger.info(f"分类问题，类别数: {self.n_classes}")
            
            # 转换为独热编码
            self.y_train = to_categorical(self.y_train, self.n_classes)
            self.y_valid = to_categorical(self.y_valid, self.n_classes)
            self.y_test = to_categorical(self.y_test, self.n_classes)
        else:
            self.n_classes = 1
            logger.info("回归问题")
            
        logger.info("数据加载完成")
    
    def create_mvan_model(self) -> Model:
        """
        创建多视角注意力网络模型
        
        Returns:
            MVAN模型
        """
        # 确保输入形状已定义
        if self.input_shape is None:
            raise ValueError("请先调用load_data方法")
            
        time_steps, n_features = self.input_shape
        
        # 输入层
        inputs = Input(shape=self.input_shape)
        
        # 添加输入归一化层 - 帮助稳定训练
        normalized_inputs = tf.keras.layers.LayerNormalization()(inputs)
        
        # LSTM视角 - 添加批标准化和更小的单元数
        lstm_layer = LSTM(64, return_sequences=True, 
                         recurrent_initializer='glorot_uniform',
                         recurrent_regularizer=tf.keras.regularizers.l2(1e-5))(normalized_inputs)
        lstm_bn = tf.keras.layers.BatchNormalization()(lstm_layer)
        lstm_dropout = Dropout(0.2)(lstm_bn)
        
        # 注意力视角 - 添加批标准化
        attention_layer = MultiHeadAttention(
            num_heads=4, key_dim=32
        )(normalized_inputs, normalized_inputs)
        attention_bn = tf.keras.layers.BatchNormalization()(attention_layer)
        attention_dropout = Dropout(0.2)(attention_bn)
        
        # 时间分布视角 - 添加批标准化
        time_distributed = TimeDistributed(Dense(32, activation='relu',
                                               kernel_regularizer=tf.keras.regularizers.l2(1e-5)))(normalized_inputs)
        time_distributed_bn = tf.keras.layers.BatchNormalization()(time_distributed)
        time_distributed_dropout = Dropout(0.2)(time_distributed_bn)
        
        # 合并视角
        concatenated = Concatenate()([lstm_dropout, attention_dropout, time_distributed_dropout])
        
        # 扁平化
        flattened = Flatten()(concatenated)
        
        # 全连接层 - 减小规模并添加批标准化
        dense1 = Dense(128, activation='relu', 
                      kernel_initializer='he_normal',
                      kernel_regularizer=tf.keras.regularizers.l2(1e-5))(flattened)
        bn1 = tf.keras.layers.BatchNormalization()(dense1)
        dropout1 = Dropout(0.3)(bn1)
        
        dense2 = Dense(64, activation='relu',
                      kernel_initializer='he_normal',
                      kernel_regularizer=tf.keras.regularizers.l2(1e-5))(dropout1)
        bn2 = tf.keras.layers.BatchNormalization()(dense2)
        dropout2 = Dropout(0.3)(bn2)
        
        # 输出层
        if LABEL_TYPE == 'classification':
            outputs = Dense(self.n_classes, activation='softmax')(dropout2)
        else:
            outputs = Dense(1)(dropout2)
        
        # 构建模型
        model = Model(inputs=inputs, outputs=outputs)
        
        # 使用更低的学习率
        learning_rate = LEARNING_RATE * 0.1  # 降低为原来的十分之一
        
        # 使用梯度裁剪来防止梯度爆炸
        optimizer = Adam(
            learning_rate=learning_rate,
            clipnorm=1.0  # 添加梯度裁剪
        )
        
        # 编译模型
        if LABEL_TYPE == 'classification':
            model.compile(
                optimizer=optimizer,
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
        else:
            model.compile(
                optimizer=optimizer,
                loss='mse',
                metrics=['mae']
            )
        
        model.summary()
        return model
    
    def create_baseline_model(self) -> Model:
        """
        创建基准模型（简单LSTM）
        
        Returns:
            基准模型
        """
        # 确保输入形状已定义
        if self.input_shape is None:
            raise ValueError("请先调用load_data方法")
        
        # 输入层
        inputs = Input(shape=self.input_shape)
        
        # 添加输入归一化层
        normalized_inputs = tf.keras.layers.LayerNormalization()(inputs)
        
        # LSTM层 - 添加批标准化
        lstm_layer = LSTM(64, return_sequences=False,
                         recurrent_initializer='glorot_uniform',
                         recurrent_regularizer=tf.keras.regularizers.l2(1e-5))(normalized_inputs)
        lstm_bn = tf.keras.layers.BatchNormalization()(lstm_layer)
        dropout1 = Dropout(0.2)(lstm_bn)
        
        # 全连接层 - 添加批标准化
        dense1 = Dense(32, activation='relu',
                      kernel_initializer='he_normal',
                      kernel_regularizer=tf.keras.regularizers.l2(1e-5))(dropout1)
        bn1 = tf.keras.layers.BatchNormalization()(dense1)
        dropout2 = Dropout(0.2)(bn1)
        
        # 输出层
        if LABEL_TYPE == 'classification':
            outputs = Dense(self.n_classes, activation='softmax')(dropout2)
        else:
            outputs = Dense(1)(dropout2)
        
        # 构建模型
        model = Model(inputs=inputs, outputs=outputs)
        
        # 使用更低的学习率
        learning_rate = LEARNING_RATE * 0.1  # 降低为原来的十分之一
        
        # 使用梯度裁剪来防止梯度爆炸
        optimizer = Adam(
            learning_rate=learning_rate,
            clipnorm=1.0  # 添加梯度裁剪
        )
        
        # 编译模型
        if LABEL_TYPE == 'classification':
            model.compile(
                optimizer=optimizer,
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
        else:
            model.compile(
                optimizer=optimizer,
                loss='mse',
                metrics=['mae']
            )
        
        model.summary()
        return model
    
    def train_model(self, model_type: str = 'mvan', use_full_data: bool = False, save_model: bool = True, verbose: int = 0):
        """
        训练模型
        
        Args:
            model_type: 模型类型，'mvan'或'baseline'
            use_full_data: 是否使用全时段股票数据，默认为False
            save_model: 是否保存模型，默认为True
            verbose: 训练过程的详细程度，0为不输出，1为详细输出
        """
        # 加载数据
        self.load_data(model_type)
        
        # 根据模型类型创建模型
        if model_type == 'mvan':
            model = self.create_mvan_model()
        elif model_type == 'baseline':
            model = self.create_baseline_model()
        else:
            raise ValueError("不支持的模型类型，请选择'mvan'或'baseline'")
            
        model_name = f"{model_type}_{'full' if self.using_full_period_data else 'mixed'}_stocks"
        logger.info(f"开始训练{model_name}模型...")
        
        # 输出训练集样本分布情况
        if LABEL_TYPE == 'classification':
            unique_labels, counts = np.unique(np.argmax(self.y_train, axis=1), return_counts=True)
            label_distribution = dict(zip(unique_labels, counts))
            logger.info(f"训练集标签分布: {label_distribution}")
        
        # 设置回调
        callbacks = self.setup_callbacks(model_name)
        
        # 记录初始权重范围，用于诊断
        self._log_weights_info(model, "初始")
        
        # 训练模型
        history = model.fit(
            self.X_train, self.y_train,
            validation_data=(self.X_valid, self.y_valid),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=verbose,
            class_weight=self._get_class_weights() if LABEL_TYPE == 'classification' else None
        )
        
        # 记录训练后权重范围，用于诊断
        self._log_weights_info(model, "训练后")
        
        # 评估模型
        self.evaluate_model(model, model_name)
        
        # 保存模型
        if save_model:
            self.save_model(model, model_name)
            
        # 保存训练历史
        self.save_history(history, model_name)
        
        # 返回模型和训练历史
        return model, history
    
    def setup_callbacks(self, model_name):
        """
        设置训练回调函数
        
        Args:
            model_name: 模型名称，用于保存检查点
        
        Returns:
            回调函数列表
        """
        os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
        checkpoint_path = os.path.join(MODEL_SAVE_DIR, f"{model_name}_best.h5")
        
        # 早停回调 - 使用更合理的patience值
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1
        )
        
        # 模型检查点回调
        model_checkpoint = ModelCheckpoint(
            filepath=checkpoint_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
        
        # 学习率降低回调 - 更小的调整因子和更长的耐心值
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,  # 更温和的学习率减少
            patience=8,  # 更长的耐心值
            min_lr=1e-6,
            verbose=1
        )
        
        # 训练日志回调 - 每个epoch输出损失和指标
        csv_logger = tf.keras.callbacks.CSVLogger(
            os.path.join(LOG_DIR, f"{model_name}_training_log.csv"),
            append=True
        )
        
        # 提前终止异常高损失的训练
        class TerminateOnHighLoss(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                if logs.get('loss') > 1000:  # 根据实际情况调整阈值
                    logger.warning("损失值异常高，终止训练")
                    self.model.stop_training = True
        
        terminate_on_high_loss = TerminateOnHighLoss()
        
        # 移除TensorBoard回调，避免中文路径问题
        
        return [early_stopping, model_checkpoint, reduce_lr, csv_logger, terminate_on_high_loss]

    def save_model(self, model, model_name):
        """
        保存模型
        
        Args:
            model: 模型对象
            model_name: 模型名称
        """
        os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
        model_path = os.path.join(MODEL_SAVE_DIR, f"{model_name}_final.h5")
        model.save(model_path)
        logger.info(f"模型已保存至 {model_path}")
        
    def save_history(self, history, model_name):
        """
        保存训练历史
        
        Args:
            history: 训练历史对象
            model_name: 模型名称
        """
        os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
        history_path = os.path.join(MODEL_SAVE_DIR, f"{model_name}_history.json")
        with open(history_path, 'w') as f:
            json.dump(history.history, f)
        logger.info(f"训练历史已保存至 {history_path}")
        
    def evaluate_model(self, model, model_name):
        """
        评估模型
        
        Args:
            model: 模型对象
            model_name: 模型名称
        """
        logger.info(f"评估{model_name}模型...")
        
        # 评估训练集
        train_loss, *train_metrics = model.evaluate(self.X_train, self.y_train, verbose=0)
        
        # 评估验证集
        val_loss, *val_metrics = model.evaluate(self.X_valid, self.y_valid, verbose=0)
        
        # 评估测试集
        test_loss, *test_metrics = model.evaluate(self.X_test, self.y_test, verbose=0)
        
        # 输出评估结果
        if LABEL_TYPE == 'classification':
            logger.info(f"训练集 - 损失: {train_loss:.4f}, 准确率: {train_metrics[0]:.4f}")
            logger.info(f"验证集 - 损失: {val_loss:.4f}, 准确率: {val_metrics[0]:.4f}")
            logger.info(f"测试集 - 损失: {test_loss:.4f}, 准确率: {test_metrics[0]:.4f}")
        else:
            logger.info(f"训练集 - 损失: {train_loss:.4f}, MAE: {train_metrics[0]:.4f}")
            logger.info(f"验证集 - 损失: {val_loss:.4f}, MAE: {val_metrics[0]:.4f}")
            logger.info(f"测试集 - 损失: {test_loss:.4f}, MAE: {test_metrics[0]:.4f}") 
    
    def _log_weights_info(self, model, stage=""):
        """记录模型权重信息，用于诊断训练问题"""
        logger.info(f"{stage}模型权重信息:")
        for layer in model.layers:
            if len(layer.weights) > 0:
                weights = layer.weights[0].numpy()
                logger.info(f"  {layer.name}: min={weights.min():.6f}, max={weights.max():.6f}, mean={weights.mean():.6f}, std={weights.std():.6f}")
    
    def _get_class_weights(self):
        """获取类别权重，用于处理类别不平衡问题"""
        if LABEL_TYPE != 'classification' or self.y_train is None:
            return None
            
        # 对于one-hot编码的标签，转换为类别索引
        if len(self.y_train.shape) > 1 and self.y_train.shape[1] > 1:
            y_indices = np.argmax(self.y_train, axis=1)
        else:
            y_indices = self.y_train
            
        # 计算类别权重
        class_counts = np.bincount(y_indices)
        total_samples = len(y_indices)
        n_classes = len(class_counts)
        
        # 计算平衡权重
        class_weights = {}
        for i in range(n_classes):
            # 避免除以零
            if class_counts[i] > 0:
                class_weights[i] = total_samples / (n_classes * class_counts[i])
            else:
                class_weights[i] = 1.0
                
        logger.info(f"使用类别权重: {class_weights}")
        return class_weights 