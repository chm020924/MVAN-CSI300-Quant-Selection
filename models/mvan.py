import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Union
import logging

from config.model_config import MVAN_CONFIG

logger = logging.getLogger(__name__)

class ViewEncoder(nn.Module):
    """
    单视角编码器，包含序列特征提取和注意力机制
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = True,
        attention_size: int = 64,
        use_attention: bool = True
    ):
        """
        初始化视角编码器
        
        Args:
            input_size: 输入特征维度
            hidden_size: GRU隐藏层大小
            num_layers: GRU层数
            dropout: Dropout率
            bidirectional: 是否使用双向GRU
            attention_size: 注意力层大小
            use_attention: 是否使用注意力机制
        """
        super(ViewEncoder, self).__init__()
        
        self.use_attention = use_attention
        self.hidden_size = hidden_size
        self.num_directions = 2 if bidirectional else 1
        
        # 序列特征提取
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # 注意力机制
        if use_attention:
            self.attention = nn.Sequential(
                nn.Linear(hidden_size * self.num_directions, attention_size),
                nn.Tanh(),
                nn.Linear(attention_size, 1, bias=False)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征 [batch_size, seq_len, input_size]
            
        Returns:
            torch.Tensor: 视角特征向量 [batch_size, hidden_size * num_directions]
        """
        # GRU特征提取
        # output: [batch_size, seq_len, hidden_size * num_directions]
        output, _ = self.gru(x)
        
        if self.use_attention:
            # 注意力权重 [batch_size, seq_len, 1]
            attention_weights = self.attention(output)
            # 归一化权重 [batch_size, seq_len, 1]
            attention_weights = F.softmax(attention_weights, dim=1)
            # 加权求和 [batch_size, hidden_size * num_directions]
            context = torch.sum(attention_weights * output, dim=1)
        else:
            # 直接使用最后一个时间步的隐藏状态
            context = output[:, -1, :]
        
        return context

class MVAN(nn.Module):
    """
    多视角注意力神经网络模型
    """
    
    def __init__(
        self,
        input_sizes: Dict[str, int],
        hidden_size: int = MVAN_CONFIG['hidden_size'],
        num_layers: int = MVAN_CONFIG['num_layers'],
        dropout: float = MVAN_CONFIG['dropout'],
        bidirectional: bool = MVAN_CONFIG['bidirectional'],
        attention_size: int = MVAN_CONFIG['attention_size'],
        num_classes: int = MVAN_CONFIG['num_classes'],
        use_multi_view: bool = True,
        use_attention: bool = True
    ):
        """
        初始化MVAN模型
        
        Args:
            input_sizes: 各视角输入特征维度字典
            hidden_size: GRU隐藏层大小
            num_layers: GRU层数
            dropout: Dropout率
            bidirectional: 是否使用双向GRU
            attention_size: 注意力层大小
            num_classes: 输出类别数（分类任务）或1（回归任务）
            use_multi_view: 是否使用多视角结构
            use_attention: 是否使用注意力机制
        """
        super(MVAN, self).__init__()
        
        self.use_multi_view = use_multi_view
        self.use_attention = use_attention
        self.view_names = list(input_sizes.keys())
        self.output_dim = hidden_size * (2 if bidirectional else 1)
        
        # 创建各视角编码器
        if use_multi_view:
            self.view_encoders = nn.ModuleDict({
                view_name: ViewEncoder(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    dropout=dropout,
                    bidirectional=bidirectional,
                    attention_size=attention_size,
                    use_attention=use_attention
                )
                for view_name, input_size in input_sizes.items()
            })
            
            # 视角融合层
            self.fusion_layer = nn.Sequential(
                nn.Linear(self.output_dim * len(input_sizes), self.output_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
        else:
            # 单一视角（使用全特征）
            total_input_size = sum(input_sizes.values())
            self.single_encoder = ViewEncoder(
                input_size=total_input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
                bidirectional=bidirectional,
                attention_size=attention_size,
                use_attention=use_attention
            )
        
        # 输出层
        self.fc_out = nn.Linear(self.output_dim, num_classes)
    
    def forward(self, x: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征字典，每个视角对应一个张量
               {view_name: tensor of shape [batch_size, seq_len, input_size]}
            
        Returns:
            torch.Tensor: 预测结果 [batch_size, num_classes]
        """
        if self.use_multi_view:
            # 多视角处理
            view_vectors = []
            
            for view_name in self.view_names:
                if view_name in x:
                    view_vector = self.view_encoders[view_name](x[view_name])
                    view_vectors.append(view_vector)
            
            # 拼接各视角特征
            combined = torch.cat(view_vectors, dim=1)
            
            # 融合层
            fused = self.fusion_layer(combined)
        else:
            # 单一视角（使用全特征）
            if 'features' in x:
                combined = x['features']
            else:
                view_tensors = [x[view_name] for view_name in self.view_names if view_name in x]
                combined = torch.cat(view_tensors, dim=2)
            
            fused = self.single_encoder(combined)
        
        # 输出层
        output = self.fc_out(fused)
        
        return output


class MVANWithEmbedding(MVAN):
    """
    带有股票嵌入的MVAN模型扩展版本
    """
    
    def __init__(
        self,
        input_sizes: Dict[str, int],
        num_stocks: int,
        embedding_dim: int = 32,
        **kwargs
    ):
        """
        初始化带有股票嵌入的MVAN模型
        
        Args:
            input_sizes: 各视角输入特征维度字典
            num_stocks: 股票数量
            embedding_dim: 股票嵌入维度
            **kwargs: 传递给MVAN的其他参数
        """
        super(MVANWithEmbedding, self).__init__(input_sizes, **kwargs)
        
        self.embedding_dim = embedding_dim
        
        # 股票嵌入层
        self.stock_embedding = nn.Embedding(num_stocks, embedding_dim)
        
        # 修改输出层，加入股票嵌入维度
        output_dim = self.output_dim + embedding_dim
        self.fc_out = nn.Linear(output_dim, kwargs.get('num_classes', MVAN_CONFIG['num_classes']))
    
    def forward(self, x: Dict[str, torch.Tensor], stock_indices: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征字典
            stock_indices: 股票索引 [batch_size]
            
        Returns:
            torch.Tensor: 预测结果
        """
        # 获取基本特征表示
        if self.use_multi_view:
            # 多视角处理
            view_vectors = []
            
            for view_name in self.view_names:
                if view_name in x:
                    view_vector = self.view_encoders[view_name](x[view_name])
                    view_vectors.append(view_vector)
            
            # 拼接各视角特征
            combined = torch.cat(view_vectors, dim=1)
            
            # 融合层
            fused = self.fusion_layer(combined)
        else:
            # 单一视角（使用全特征）
            if 'features' in x:
                combined = x['features']
            else:
                view_tensors = [x[view_name] for view_name in self.view_names if view_name in x]
                combined = torch.cat(view_tensors, dim=2)
            
            fused = self.single_encoder(combined)
        
        # 获取股票嵌入
        stock_embeds = self.stock_embedding(stock_indices)
        
        # 拼接特征表示和股票嵌入
        final_representation = torch.cat([fused, stock_embeds], dim=1)
        
        # 输出层
        output = self.fc_out(final_representation)
        
        return output