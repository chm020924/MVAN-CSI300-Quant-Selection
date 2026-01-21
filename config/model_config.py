from typing import Dict, List

# 特征分组配置
FEATURE_GROUPS = {
    "momentum_view": [
        'change_percent', 'change_amount', 'macd_diff', 'macd_dea', 
        'macd', 'rsi_6', 'rsi_12', 'rsi_24'
    ],
    "volume_view": [
        'volume', 'amount', 'turnover_rate'
    ],
    "volatility_view": [
        'amplitude', 'high_price', 'low_price', 'open_price', 'close_price'
    ]
}

# 派生特征配置
DERIVED_FEATURES = {
    "returns": ["return_1d", "return_3d", "return_5d", "return_10d"],
    "volatility": ["price_range", "price_std"],
    "momentum": ["rsi_slope", "rsi_diff"],
    "cross_sectional": ["market_cap_rank", "volume_rank"]
}

# MVAN模型参数
MVAN_CONFIG = {
    "hidden_size": 128,
    "num_layers": 2,
    "dropout": 0.2,
    "bidirectional": True,
    "attention_size": 64,
    "num_classes": 3,  # 分类任务的类别数
}

# 基线模型参数
BASELINE_CONFIGS = {
    "MLP": {
        "hidden_layers": [256, 128, 64],
        "dropout": 0.2,
        "activation": "relu"
    },
    "LightGBM": {
        "num_leaves": 31,
        "max_depth": -1,
        "learning_rate": 0.05,
        "n_estimators": 100,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    },
    "TCN": {
        "num_channels": [64, 128, 64],
        "kernel_size": 3,
        "dropout": 0.2
    },
    "Transformer": {
        "d_model": 64,
        "nhead": 4,
        "num_encoder_layers": 2,
        "dim_feedforward": 256,
        "dropout": 0.1
    }
}

# 消融实验配置
ABLATION_CONFIGS = {
    "No-View": {
        "use_multi_view": False,
        "use_attention": True
    },
    "No-Attn": {
        "use_multi_view": True,
        "use_attention": False
    },
    "Only-Price": {
        "feature_groups": ["volatility_view"],
        "use_multi_view": False,
        "use_attention": True
    },
    "Only-MACD-RSI": {
        "selected_features": ['macd_diff', 'macd_dea', 'macd', 'rsi_6', 'rsi_12', 'rsi_24'],
        "use_multi_view": False,
        "use_attention": True
    }
} 