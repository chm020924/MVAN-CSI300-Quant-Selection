import os
from pathlib import Path

# 项目根目录
ROOT_DIR = Path(os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

# 数据路径
DATA_DIR = ROOT_DIR / "沪深300数据"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

# 结果保存路径
RESULTS_DIR = ROOT_DIR / "results"
MODEL_SAVE_DIR = RESULTS_DIR / "models"
LOG_DIR = RESULTS_DIR / "logs"
PLOT_DIR = RESULTS_DIR / "plots"
BACKTEST_RESULTS_DIR = RESULTS_DIR / "backtest_results"

for dir_path in [MODEL_SAVE_DIR, LOG_DIR, PLOT_DIR, BACKTEST_RESULTS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# 数据划分时间段
TRAIN_START_DATE = "2014-01-01"
TRAIN_END_DATE = "2019-12-31"
VALID_START_DATE = "2020-01-01"
VALID_END_DATE = "2022-12-31"
TEST_START_DATE = "2023-01-01"
TEST_END_DATE = "2025-07-15"

# 股票筛选标准
MIN_LISTING_DATE = "2012-12-31"  # 上市时间至少在2012年12月31日前
MIN_TRADING_DAYS = 1000          # 至少有1000天交易数据

# 滑窗参数
TIME_WINDOW = 10                 # 过去10个交易日
PRED_WINDOW = 5                  # 预测未来5个交易日

# 标签生成参数
LABEL_TYPE = "classification"    # 'classification' or 'regression'
LABEL_THRESHOLDS = [0.33, 0.67]  # 用于三分类的阈值

# 训练参数
BATCH_SIZE = 256
EPOCHS = 100
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 10
RANDOM_SEED = 42

# 回测参数
TOPK_STOCKS = [10, 20]           # 每日选择的股票数量
REBALANCE_FREQ = 5               # 调仓频率（天）
COMMISSION_RATE = 0.0003         # 手续费率
