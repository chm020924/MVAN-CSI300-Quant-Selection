import logging
import os
from pathlib import Path
import sys
from datetime import datetime

from config.config import LOG_DIR

def setup_logger(name: str = None, log_file: str = None, level: int = logging.INFO) -> logging.Logger:
    """
    设置日志记录器
    
    Args:
        name: 日志记录器名称，如果为None则使用根记录器
        log_file: 日志文件路径，如果为None则使用默认路径
        level: 日志级别
        
    Returns:
        logging.Logger: 日志记录器
    """
    # 创建日志目录
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # 获取记录器
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 防止重复添加处理器
    if logger.handlers:
        return logger
    
    # 设置日志格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 控制台输出处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件输出处理器
    if log_file is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = f"{name or 'root'}_{timestamp}.log"
    
    file_handler = logging.FileHandler(LOG_DIR / log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger

def get_logger(name: str = None) -> logging.Logger:
    """
    获取日志记录器
    
    Args:
        name: 日志记录器名称，如果为None则使用根记录器
        
    Returns:
        logging.Logger: 日志记录器
    """
    logger = logging.getLogger(name)
    
    # 如果记录器未设置，则设置它
    if not logger.handlers:
        return setup_logger(name)
    
    return logger 