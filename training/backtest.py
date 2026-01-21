import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import os
from datetime import datetime, timedelta

from config.config import REBALANCE_FREQ, COMMISSION_RATE

logger = logging.getLogger(__name__)

class BackTester:
    """
    回测类，用于模拟交易策略
    """
    
    def __init__(
        self,
        predictions: pd.DataFrame,
        rebalance_freq: int = REBALANCE_FREQ,
        commission_rate: float = COMMISSION_RATE,
        topk_stocks: List[int] = [10, 20]
    ):
        """
        初始化回测器
        
        Args:
            predictions: 包含预测结果的DataFrame，必须有以下列：date, stock_code, score, future_return
            rebalance_freq: 调仓频率（天）
            commission_rate: 交易佣金率
            topk_stocks: 要测试的TopK股票数量列表
        """
        self.predictions = predictions.copy()
        self.rebalance_freq = rebalance_freq
        self.commission_rate = commission_rate
        self.topk_stocks = topk_stocks
        
        # 验证数据
        required_cols = ['date', 'stock_code', 'score', 'future_return']
        for col in required_cols:
            if col not in self.predictions.columns:
                raise ValueError(f"预测数据缺少必要列：{col}")
        
        # 确保日期格式正确
        if not pd.api.types.is_datetime64_any_dtype(self.predictions['date']):
            self.predictions['date'] = pd.to_datetime(self.predictions['date'])
        
        # 按日期排序
        self.predictions = self.predictions.sort_values('date')
        
        # 回测结果
        self.backtest_results = {}
    
    def run_backtest(self, topk: int) -> pd.DataFrame:
        """
        运行回测
        
        Args:
            topk: 每天选择的股票数量
            
        Returns:
            pd.DataFrame: 回测结果
        """
        logger.info(f"开始运行 Top-{topk} 回测...")
        
        # 初始化结果列表
        backtest_data = []
        
        # 获取不重复的日期列表
        dates = self.predictions['date'].unique()
        dates.sort()
        
        # 当前持仓
        current_positions = {}
        last_rebalance_date = None
        
        for date_idx, date in enumerate(dates):
            daily_preds = self.predictions[self.predictions['date'] == date]
            
            # 检查是否需要调仓
            need_rebalance = (
                last_rebalance_date is None or 
                date_idx - dates.tolist().index(last_rebalance_date) >= self.rebalance_freq
            )
            
            if need_rebalance:
                # 记录调仓日期
                last_rebalance_date = date
                
                # 如果有当前持仓，计算平仓成本
                close_commission = 0
                if current_positions:
                    close_commission = len(current_positions) * self.commission_rate
                
                # 选择新的TopK股票
                new_positions = daily_preds.nlargest(topk, 'score')['stock_code'].tolist()
                
                # 计算开仓成本
                open_commission = len(new_positions) * self.commission_rate
                
                # 更新持仓
                current_positions = {stock: 1/len(new_positions) for stock in new_positions}
                
                # 记录调仓信息
                backtest_data.append({
                    'date': date,
                    'positions': current_positions.copy(),
                    'num_positions': len(current_positions),
                    'rebalanced': True,
                    'commission': close_commission + open_commission
                })
            else:
                # 不调仓，保持当前持仓
                backtest_data.append({
                    'date': date,
                    'positions': current_positions.copy(),
                    'num_positions': len(current_positions),
                    'rebalanced': False,
                    'commission': 0
                })
            
            # 计算当日组合收益率
            if current_positions:
                portfolio_stocks = list(current_positions.keys())
                portfolio_weights = list(current_positions.values())
                
                # 获取当日持仓股票的未来收益率
                stock_returns = daily_preds[daily_preds['stock_code'].isin(portfolio_stocks)]
                
                # 创建映射，将股票代码映射到其未来收益率
                stock_return_map = dict(zip(
                    stock_returns['stock_code'], 
                    stock_returns['future_return']
                ))
                
                # 计算组合收益率
                daily_return = 0
                for stock, weight in current_positions.items():
                    if stock in stock_return_map:
                        daily_return += weight * stock_return_map[stock]
                
                backtest_data[-1]['daily_return'] = daily_return
                
                # 计算基准收益率（全部股票的平均收益率）
                benchmark_return = daily_preds['future_return'].mean()
                backtest_data[-1]['benchmark_return'] = benchmark_return
            else:
                # 没有持仓
                backtest_data[-1]['daily_return'] = 0
                backtest_data[-1]['benchmark_return'] = daily_preds['future_return'].mean()
        
        # 转换为DataFrame
        backtest_df = pd.DataFrame(backtest_data)
        
        # 计算净收益（考虑交易成本）
        backtest_df['net_return'] = backtest_df['daily_return'] - backtest_df['commission']
        
        # 计算累计收益率
        backtest_df['cum_return'] = (1 + backtest_df['net_return']).cumprod() - 1
        backtest_df['benchmark_cum_return'] = (1 + backtest_df['benchmark_return']).cumprod() - 1
        
        # 保存回测结果
        self.backtest_results[topk] = backtest_df
        
        logger.info(f"Top-{topk} 回测完成")
        
        return backtest_df
    
    def run_all_backtests(self) -> Dict[int, pd.DataFrame]:
        """
        运行所有TopK值的回测
        
        Returns:
            Dict[int, pd.DataFrame]: 所有回测结果
        """
        for k in self.topk_stocks:
            self.run_backtest(k)
        
        return self.backtest_results
    
    def calculate_metrics(self, topk: Optional[int] = None) -> Dict[int, Dict[str, float]]:
        """
        计算回测指标
        
        Args:
            topk: 特定的TopK值，如果为None则计算所有TopK值
            
        Returns:
            Dict[int, Dict[str, float]]: 回测指标
        """
        metrics = {}
        
        if topk is not None:
            # 计算特定TopK的指标
            if topk in self.backtest_results:
                metrics[topk] = self._calculate_single_metrics(self.backtest_results[topk])
            else:
                logger.warning(f"未找到 Top-{topk} 的回测结果，请先运行回测")
        else:
            # 计算所有TopK的指标
            for k, result_df in self.backtest_results.items():
                metrics[k] = self._calculate_single_metrics(result_df)
        
        return metrics
    
    def _calculate_single_metrics(self, backtest_df: pd.DataFrame) -> Dict[str, float]:
        """
        计算单个回测的指标
        
        Args:
            backtest_df: 回测结果DataFrame
            
        Returns:
            Dict[str, float]: 回测指标
        """
        # 总收益率
        total_return = backtest_df['cum_return'].iloc[-1]
        benchmark_return = backtest_df['benchmark_cum_return'].iloc[-1]
        
        # 计算回测天数和年化收益率
        days = (backtest_df['date'].iloc[-1] - backtest_df['date'].iloc[0]).days
        years = days / 365.0
        
        # 年化收益率
        annual_return = ((1 + total_return) ** (1 / years)) - 1 if years > 0 else 0
        benchmark_annual_return = ((1 + benchmark_return) ** (1 / years)) - 1 if years > 0 else 0
        
        # 超额收益
        excess_return = total_return - benchmark_return
        annual_excess_return = annual_return - benchmark_annual_return
        
        # 波动率
        volatility = backtest_df['net_return'].std() * np.sqrt(252)  # 年化波动率
        
        # 夏普比率
        risk_free_rate = 0.03  # 假设的无风险利率
        sharpe_ratio = (annual_return - risk_free_rate) / volatility if volatility > 0 else 0
        
        # 最大回撤
        cumulative_returns = (1 + backtest_df['net_return']).cumprod()
        running_max = cumulative_returns.cummax()
        drawdowns = (cumulative_returns / running_max) - 1
        max_drawdown = drawdowns.min()
        
        # 胜率
        win_rate = (backtest_df['net_return'] > 0).mean()
        
        # 盈亏比
        wins = backtest_df[backtest_df['net_return'] > 0]['net_return']
        losses = backtest_df[backtest_df['net_return'] < 0]['net_return']
        profit_loss_ratio = abs(wins.mean() / losses.mean()) if len(losses) > 0 and losses.mean() != 0 else float('inf')
        
        # 换手率
        turnover = backtest_df[backtest_df['rebalanced']].shape[0] / backtest_df.shape[0]
        
        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'benchmark_return': benchmark_return,
            'benchmark_annual_return': benchmark_annual_return,
            'excess_return': excess_return,
            'annual_excess_return': annual_excess_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'profit_loss_ratio': profit_loss_ratio,
            'turnover': turnover,
            'days': days,
            'years': years
        }
    
    def plot_returns(self, topk: int, save_path: Optional[Path] = None):
        """
        绘制收益率曲线
        
        Args:
            topk: TopK值
            save_path: 保存路径，如果为None则不保存
        """
        if topk not in self.backtest_results:
            logger.warning(f"未找到 Top-{topk} 的回测结果，请先运行回测")
            return
        
        result_df = self.backtest_results[topk]
        metrics = self._calculate_single_metrics(result_df)
        
        plt.figure(figsize=(12, 8))
        plt.plot(result_df['date'], result_df['cum_return'] * 100, label=f'Top-{topk}策略', linewidth=2)
        plt.plot(result_df['date'], result_df['benchmark_cum_return'] * 100, label='基准', linewidth=2, linestyle='--')
        plt.axhline(y=0, color='r', linestyle='-', alpha=0.3)
        plt.title(f'Top-{topk}策略 vs 基准收益率')
        plt.xlabel('日期')
        plt.ylabel('累计收益率 (%)')
        plt.grid(True, alpha=0.3)
        
        # 添加指标文本
        plt.text(0.01, 0.95, 
                f'年化收益: {metrics["annual_return"]*100:.2f}%\n'
                f'基准年化: {metrics["benchmark_annual_return"]*100:.2f}%\n'
                f'超额收益: {metrics["annual_excess_return"]*100:.2f}%\n'
                f'夏普比率: {metrics["sharpe_ratio"]:.2f}\n'
                f'最大回撤: {metrics["max_drawdown"]*100:.2f}%\n'
                f'胜率: {metrics["win_rate"]*100:.2f}%', 
                transform=plt.gca().transAxes, 
                bbox=dict(facecolor='white', alpha=0.7))
        
        plt.legend()
        plt.tight_layout()
        
        if save_path is not None:
            plt.savefig(save_path)
            logger.info(f"收益率曲线已保存到 {save_path}")
        
        plt.close()
    
    def plot_drawdown(self, topk: int, save_path: Optional[Path] = None):
        """
        绘制回撤曲线
        
        Args:
            topk: TopK值
            save_path: 保存路径，如果为None则不保存
        """
        if topk not in self.backtest_results:
            logger.warning(f"未找到 Top-{topk} 的回测结果，请先运行回测")
            return
        
        result_df = self.backtest_results[topk]
        
        # 计算回撤
        cumulative_returns = (1 + result_df['net_return']).cumprod()
        running_max = cumulative_returns.cummax()
        drawdowns = (cumulative_returns / running_max) - 1
        
        plt.figure(figsize=(12, 6))
        plt.fill_between(result_df['date'], drawdowns * 100, 0, color='red', alpha=0.3)
        plt.plot(result_df['date'], drawdowns * 100, color='red', linewidth=1)
        plt.title(f'Top-{topk}策略回撤曲线')
        plt.xlabel('日期')
        plt.ylabel('回撤 (%)')
        plt.grid(True, alpha=0.3)
        
        # 添加最大回撤文本
        max_drawdown = drawdowns.min()
        max_drawdown_date = result_df['date'].iloc[drawdowns.argmin()]
        
        plt.text(0.01, 0.05,
                f'最大回撤: {max_drawdown*100:.2f}%\n'
                f'发生日期: {max_drawdown_date.strftime("%Y-%m-%d")}',
                transform=plt.gca().transAxes,
                bbox=dict(facecolor='white', alpha=0.7))
        
        plt.tight_layout()
        
        if save_path is not None:
            plt.savefig(save_path)
            logger.info(f"回撤曲线已保存到 {save_path}")
        
        plt.close()
    
    def compare_topk_strategies(self, save_path: Optional[Path] = None):
        """
        比较不同TopK策略的性能
        
        Args:
            save_path: 保存路径，如果为None则不保存
        """
        if not self.backtest_results:
            logger.warning("没有回测结果，请先运行回测")
            return
        
        plt.figure(figsize=(12, 8))
        
        # 绘制所有策略的收益率曲线
        for k, result_df in self.backtest_results.items():
            plt.plot(result_df['date'], result_df['cum_return'] * 100, label=f'Top-{k}策略', linewidth=2)
        
        # 绘制基准收益率
        benchmark_df = next(iter(self.backtest_results.values()))
        plt.plot(benchmark_df['date'], benchmark_df['benchmark_cum_return'] * 100, 
                label='基准', linewidth=2, linestyle='--', color='black')
        
        plt.axhline(y=0, color='r', linestyle='-', alpha=0.3)
        plt.title('不同TopK策略收益率比较')
        plt.xlabel('日期')
        plt.ylabel('累计收益率 (%)')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        
        if save_path is not None:
            plt.savefig(save_path)
            logger.info(f"策略比较图表已保存到 {save_path}")
        
        plt.close()
    
    def compare_metrics(self) -> pd.DataFrame:
        """
        比较不同TopK策略的指标
        
        Returns:
            pd.DataFrame: 指标比较表
        """
        if not self.backtest_results:
            logger.warning("没有回测结果，请先运行回测")
            return None
        
        # 计算所有策略的指标
        all_metrics = self.calculate_metrics()
        
        # 转换为DataFrame
        metrics_data = []
        for k, metrics in all_metrics.items():
            metrics['topk'] = k
            metrics_data.append(metrics)
        
        metrics_df = pd.DataFrame(metrics_data)
        
        # 设置TopK列为索引
        metrics_df = metrics_df.set_index('topk')
        
        # 按年化收益率排序
        metrics_df = metrics_df.sort_values('annual_return', ascending=False)
        
        # 转换百分比
        percent_cols = [
            'total_return', 'annual_return', 'benchmark_return', 
            'benchmark_annual_return', 'excess_return', 'annual_excess_return',
            'volatility', 'max_drawdown', 'win_rate', 'turnover'
        ]
        
        metrics_df[percent_cols] = metrics_df[percent_cols] * 100
        
        return metrics_df
    
    def save_results(self, save_dir: Path, model_name: str):
        """
        保存回测结果
        
        Args:
            save_dir: 保存目录
            model_name: 模型名称
        """
        if not self.backtest_results:
            logger.warning("没有回测结果，请先运行回测")
            return
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存回测结果
        for k, result_df in self.backtest_results.items():
            result_path = save_dir / f"{model_name}_top{k}_backtest.csv"
            result_df.to_csv(result_path, index=False)
            logger.info(f"Top-{k}回测结果已保存到 {result_path}")
        
        # 保存指标比较表
        metrics_df = self.compare_metrics()
        metrics_path = save_dir / f"{model_name}_metrics_comparison.csv"
        metrics_df.to_csv(metrics_path)
        logger.info(f"指标比较表已保存到 {metrics_path}")
        
        # 创建图表目录
        plots_dir = save_dir / "plots"
        os.makedirs(plots_dir, exist_ok=True)
        
        # 保存收益率曲线
        for k in self.backtest_results.keys():
            self.plot_returns(k, plots_dir / f"{model_name}_top{k}_returns.png")
            self.plot_drawdown(k, plots_dir / f"{model_name}_top{k}_drawdown.png")
        
        # 保存策略比较图
        self.compare_topk_strategies(plots_dir / f"{model_name}_strategies_comparison.png")


def prepare_backtest_data(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """
    准备回测数据
    
    Args:
        predictions_df: 预测结果DataFrame
        
    Returns:
        pd.DataFrame: 处理后的回测数据
    """
    backtest_data = predictions_df.copy()
    
    # 确保有必要的列
    required_cols = ['date', 'stock_code', 'score']
    for col in required_cols:
        if col not in backtest_data.columns:
            raise ValueError(f"预测数据缺少必要列：{col}")
    
    # 确保日期格式正确
    if not pd.api.types.is_datetime64_any_dtype(backtest_data['date']):
        backtest_data['date'] = pd.to_datetime(backtest_data['date'])
    
    # 添加未来收益率列（如果没有）
    if 'future_return' not in backtest_data.columns:
        logger.warning("预测数据中缺少future_return列，回测结果可能不准确")
        backtest_data['future_return'] = 0
    
    return backtest_data 