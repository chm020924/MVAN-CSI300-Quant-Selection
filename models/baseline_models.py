import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Union, Tuple
import logging
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb

from config.model_config import BASELINE_CONFIGS

logger = logging.getLogger(__name__)

class MLP(nn.Module):
    """
    多层感知机模型，用于基线比较
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_layers: List[int] = BASELINE_CONFIGS['MLP']['hidden_layers'],
        dropout: float = BASELINE_CONFIGS['MLP']['dropout'],
        num_classes: int = 3,
        activation: str = BASELINE_CONFIGS['MLP']['activation']
    ):
        """
        初始化MLP模型
        
        Args:
            input_dim: 输入特征维度
            hidden_layers: 隐藏层维度列表
            dropout: Dropout率
            num_classes: 输出类别数（分类任务）或1（回归任务）
            activation: 激活函数，'relu'或'tanh'
        """
        super(MLP, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.num_classes = num_classes
        
        # 定义激活函数
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        else:
            self.activation = nn.ReLU()
            logger.warning(f"未知激活函数: {activation}，使用默认ReLU")
        
        # 构建网络
        layers = []
        
        # 输入层到第一个隐藏层
        layers.append(nn.Linear(input_dim, hidden_layers[0]))
        layers.append(self.activation)
        layers.append(nn.Dropout(dropout))
        
        # 隐藏层
        for i in range(len(hidden_layers) - 1):
            layers.append(nn.Linear(hidden_layers[i], hidden_layers[i + 1]))
            layers.append(self.activation)
            layers.append(nn.Dropout(dropout))
        
        # 输出层
        layers.append(nn.Linear(hidden_layers[-1], num_classes))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征 [batch_size, input_dim]
            
        Returns:
            torch.Tensor: 预测结果 [batch_size, num_classes]
        """
        return self.model(x)


class TCN(nn.Module):
    """
    时间卷积网络模型
    """
    
    class TemporalBlock(nn.Module):
        """
        TCN的时间块组件
        """
        def __init__(
            self,
            n_inputs: int,
            n_outputs: int,
            kernel_size: int,
            stride: int,
            dilation: int,
            padding: int,
            dropout: float = 0.2
        ):
            super(TCN.TemporalBlock, self).__init__()
            self.conv1 = nn.utils.weight_norm(nn.Conv1d(
                n_inputs, n_outputs, kernel_size,
                stride=stride, padding=padding, dilation=dilation
            ))
            self.chomp1 = nn.Identity()  # 已通过padding处理因果关系
            self.relu1 = nn.ReLU()
            self.dropout1 = nn.Dropout(dropout)
            
            self.conv2 = nn.utils.weight_norm(nn.Conv1d(
                n_outputs, n_outputs, kernel_size,
                stride=stride, padding=padding, dilation=dilation
            ))
            self.chomp2 = nn.Identity()
            self.relu2 = nn.ReLU()
            self.dropout2 = nn.Dropout(dropout)
            
            self.net = nn.Sequential(
                self.conv1, self.chomp1, self.relu1, self.dropout1,
                self.conv2, self.chomp2, self.relu2, self.dropout2
            )
            
            self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
            self.relu = nn.ReLU()
        
        def forward(self, x):
            """时间块前向传播"""
            out = self.net(x)
            res = x if self.downsample is None else self.downsample(x)
            return self.relu(out + res)
    
    def __init__(
        self,
        input_dim: int,
        num_channels: List[int] = BASELINE_CONFIGS['TCN']['num_channels'],
        kernel_size: int = BASELINE_CONFIGS['TCN']['kernel_size'],
        dropout: float = BASELINE_CONFIGS['TCN']['dropout'],
        num_classes: int = 3
    ):
        """
        初始化TCN模型
        
        Args:
            input_dim: 输入特征维度
            num_channels: 每层通道数
            kernel_size: 卷积核大小
            dropout: Dropout率
            num_classes: 输出类别数
        """
        super(TCN, self).__init__()
        
        layers = []
        num_levels = len(num_channels)
        
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = input_dim if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            
            # 添加时间块
            layers.append(
                TCN.TemporalBlock(
                    in_channels, out_channels, kernel_size,
                    stride=1, dilation=dilation_size,
                    padding=(kernel_size-1) * dilation_size,
                    dropout=dropout
                )
            )
        
        self.temporal_blocks = nn.Sequential(*layers)
        self.linear = nn.Linear(num_channels[-1], num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征 [batch_size, seq_len, input_dim]
            
        Returns:
            torch.Tensor: 预测结果 [batch_size, num_classes]
        """
        # 转换维度 [batch_size, input_dim, seq_len]
        x = x.transpose(1, 2)
        
        # 时间卷积
        x = self.temporal_blocks(x)
        
        # 全局池化
        x = F.adaptive_avg_pool1d(x, 1).squeeze(-1)
        
        # 输出层
        x = self.linear(x)
        
        return x


class Transformer(nn.Module):
    """
    Transformer模型
    """
    
    def __init__(
        self,
        input_dim: int,
        d_model: int = BASELINE_CONFIGS['Transformer']['d_model'],
        nhead: int = BASELINE_CONFIGS['Transformer']['nhead'],
        num_encoder_layers: int = BASELINE_CONFIGS['Transformer']['num_encoder_layers'],
        dim_feedforward: int = BASELINE_CONFIGS['Transformer']['dim_feedforward'],
        dropout: float = BASELINE_CONFIGS['Transformer']['dropout'],
        num_classes: int = 3
    ):
        """
        初始化Transformer模型
        
        Args:
            input_dim: 输入特征维度
            d_model: 特征维度，必须能被nhead整除
            nhead: 注意力头数
            num_encoder_layers: Encoder层数
            dim_feedforward: 前馈网络维度
            dropout: Dropout率
            num_classes: 输出类别数
        """
        super(Transformer, self).__init__()
        
        # 特征映射层
        self.feature_mapping = nn.Linear(input_dim, d_model)
        
        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_encoder_layers)
        
        # 输出层
        self.fc_out = nn.Linear(d_model, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征 [batch_size, seq_len, input_dim]
            
        Returns:
            torch.Tensor: 预测结果 [batch_size, num_classes]
        """
        # 特征映射
        x = self.feature_mapping(x)
        
        # 添加位置编码
        x = self.pos_encoder(x)
        
        # Transformer编码
        x = self.transformer_encoder(x)
        
        # 取序列最后一个位置的特征
        x = x[:, -1, :]
        
        # 输出层
        x = self.fc_out(x)
        
        return x


class PositionalEncoding(nn.Module):
    """
    Transformer位置编码
    """
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        """
        初始化位置编码
        
        Args:
            d_model: 特征维度
            dropout: Dropout率
            max_len: 最大序列长度
        """
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征 [batch_size, seq_len, d_model]
            
        Returns:
            torch.Tensor: 添加位置编码后的特征
        """
        x = x + self.pe[:x.size(1), 0].unsqueeze(0)
        return self.dropout(x)


class LightGBMWrapper:
    """
    LightGBM模型包装器
    """
    
    def __init__(
        self,
        num_leaves: int = BASELINE_CONFIGS['LightGBM']['num_leaves'],
        max_depth: int = BASELINE_CONFIGS['LightGBM']['max_depth'],
        learning_rate: float = BASELINE_CONFIGS['LightGBM']['learning_rate'],
        n_estimators: int = BASELINE_CONFIGS['LightGBM']['n_estimators'],
        subsample: float = BASELINE_CONFIGS['LightGBM']['subsample'],
        colsample_bytree: float = BASELINE_CONFIGS['LightGBM']['colsample_bytree'],
        task: str = 'classification'
    ):
        """
        初始化LightGBM模型
        
        Args:
            num_leaves: 叶子节点数
            max_depth: 树的最大深度
            learning_rate: 学习率
            n_estimators: 树的数量
            subsample: 样本采样比例
            colsample_bytree: 特征采样比例
            task: 任务类型，'classification'或'regression'
        """
        self.params = {
            'num_leaves': num_leaves,
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'n_estimators': n_estimators,
            'subsample': subsample,
            'colsample_bytree': colsample_bytree,
            'verbosity': -1
        }
        
        self.task = task
        
        if task == 'classification':
            self.model = lgb.LGBMClassifier(**self.params)
        else:
            self.model = lgb.LGBMRegressor(**self.params)
        
        self.feature_importances_ = None
    
    def fit(self, X: np.ndarray, y: np.ndarray, X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None):
        """
        训练模型
        
        Args:
            X: 训练特征
            y: 训练标签
            X_val: 验证特征
            y_val: 验证标签
        """
        # 展平特征
        if len(X.shape) > 2:
            X = X.reshape(X.shape[0], -1)
        
        if X_val is not None and y_val is not None:
            if len(X_val.shape) > 2:
                X_val = X_val.reshape(X_val.shape[0], -1)
            
            eval_set = [(X_val, y_val)]
            self.model.fit(X, y, eval_set=eval_set, early_stopping_rounds=50, verbose=False)
        else:
            self.model.fit(X, y)
        
        # 保存特征重要性
        self.feature_importances_ = self.model.feature_importances_
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测
        
        Args:
            X: 预测特征
            
        Returns:
            np.ndarray: 预测结果
        """
        # 展平特征
        if len(X.shape) > 2:
            X = X.reshape(X.shape[0], -1)
        
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率（分类任务）
        
        Args:
            X: 预测特征
            
        Returns:
            np.ndarray: 预测概率
        """
        if self.task != 'classification':
            raise ValueError("predict_proba仅适用于分类任务")
        
        # 展平特征
        if len(X.shape) > 2:
            X = X.reshape(X.shape[0], -1)
        
        return self.model.predict_proba(X)
    
    def save_model(self, filepath):
        """
        保存模型到指定路径
        
        Args:
            filepath: 模型保存路径
        """
        # 确保目录存在
        import os
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        
        # 尝试保存模型
        try:
            self.model.booster_.save_model(filepath)
            print(f"模型已保存到: {filepath}")
        except Exception as e:
            print(f"保存模型时出错: {str(e)}")
            # 尝试使用相对路径
            try:
                alt_path = os.path.join("results", "models", os.path.basename(filepath))
                self.model.booster_.save_model(alt_path)
                print(f"模型已保存到替代路径: {alt_path}")
            except Exception as e2:
                print(f"保存到替代路径也失败: {str(e2)}")
    
    def load_model(self, filepath: str):
        """加载模型"""
        if self.task == 'classification':
            self.model = lgb.LGBMClassifier()
        else:
            self.model = lgb.LGBMRegressor()
        
        self.model.booster_ = lgb.Booster(model_file=filepath)
        return self