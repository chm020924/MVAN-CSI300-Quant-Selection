import os
import sys
import logging
import argparse
from pathlib import Path

from data.data_processor import DataProcessor
from data.feature_engineer import FeatureEngineer
from utils.logger import setup_logger
from utils.visualization import setup_plot_style
from experiments.main_experiment import main as run_experiment_main, parse_args as parse_experiment_args
from experiments.ablation_study import parse_args as parse_ablation_args, main as run_ablation_study
from experiments.hyperparameter_tuning import parse_args as parse_tuning_args, main as run_tuning

# 确保目录结构存在
def setup_directories():
    """
    创建必要的目录结构
    """
    dirs = [
        'results',
        'results/models',
        'results/logs',
        'results/plots',
        'results/backtest_results'
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)

def parse_args():
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser(description='沪深300选股实验主程序')
    parser.add_argument('--mode', type=str, required=True, 
                      choices=['data_process', 'feature_engineer', 
                              'train', 'experiment', 'ablation', 'tuning', 'all'],
                      help='运行模式')
    
    # 解析主参数
    main_args, remaining_args = parser.parse_known_args()
    
    # 根据模式解析特定的参数
    if main_args.mode in ['train', 'experiment']:
        # 解析实验参数
        experiment_parser = argparse.ArgumentParser()
        experiment_args = parse_experiment_args()
    elif main_args.mode == 'ablation':
        # 解析消融实验参数
        ablation_parser = argparse.ArgumentParser()
        ablation_args = parse_ablation_args()
    elif main_args.mode == 'tuning':
        # 解析超参数调优参数
        tuning_parser = argparse.ArgumentParser()
        tuning_args = parse_tuning_args()
    else:
        # 其他模式不需要额外参数
        pass
    
    return main_args

def process_data():
    """
    数据处理流程
    """
    # 配置日志显示在控制台
    logging.basicConfig(level=logging.INFO, 
                      format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                      force=True)
    
    logger = setup_logger('data_processing')
    logger.info("开始数据处理流程...")
    
    try:
        # 创建数据处理器并运行处理流程
        processor = DataProcessor()
        processor.process_pipeline()
        logger.info("数据处理流程完成")
    except Exception as e:
        logger.error(f"数据处理过程中发生错误: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())

def create_features():
    """
    特征工程流程
    """
    logger = setup_logger('feature_engineering')
    logger.info("开始特征工程流程...")
    
    # 创建特征工程器并运行特征工程流程
    feature_engineer = FeatureEngineer()
    feature_engineer.process_pipeline()
    
    logger.info("特征工程流程完成")

def run_experiments():
    """
    模型训练和实验流程
    """
    logger = setup_logger('model_training')
    logger.info("开始模型训练和实验流程...")
    
    # 设置绘图风格
    setup_plot_style()
    
    # 获取命令行参数
    args_dict = {}
    i = 1
    while i < len(sys.argv):
        if sys.argv[i].startswith('--'):
            arg_name = sys.argv[i][2:]  # 去掉前面的--
            if i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith('--'):
                args_dict[arg_name] = sys.argv[i + 1]
                i += 2
            else:
                args_dict[arg_name] = 'True'
                i += 1
        else:
            i += 1
    
    # 重构参数列表，排除mode参数
    new_args = [sys.argv[0]]
    for key, value in args_dict.items():
        if key != 'mode':
            new_args.append(f'--{key}')
            if value != 'True':
                new_args.append(value)
    
    sys.argv = new_args
    logger.info(f"重构后的参数: {sys.argv}")
    
    # 调用experiments/main_experiment.py中的主函数
    run_experiment_main()
    
    logger.info("模型训练和实验流程完成")

def main():
    """
    主函数
    """
    # 解析命令行参数
    args = parse_args()
    
    # 确保目录结构
    setup_directories()
    
    # 根据模式运行相应的流程
    if args.mode == 'data_process':
        process_data()
    elif args.mode == 'feature_engineer':
        create_features()
    elif args.mode in ['train', 'experiment']:
        run_experiments()
    elif args.mode == 'ablation':
        run_ablation_study()
    elif args.mode == 'tuning':
        run_tuning()
    elif args.mode == 'all':
        # 运行完整流程
        process_data()
        create_features()
        # 使用默认参数运行实验
        sys.argv = [sys.argv[0], '--model', 'MVAN']
        run_experiments()
    else:
        print(f"未知模式: {args.mode}")
        sys.exit(1)

if __name__ == "__main__":
    main() 