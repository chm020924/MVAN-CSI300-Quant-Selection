import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Any
import os
from pathlib import Path
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.manifold import TSNE

from config.config import PLOT_DIR

def setup_plot_style():
    """
    设置绘图风格
    """
    # 使用ggplot风格
    plt.style.use('ggplot')
    
    # 设置中文字体，如果有的话
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体
        plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像是负号'-'显示为方块的问题
    except:
        pass

def plot_feature_importance(feature_importances: np.ndarray, feature_names: List[str], top_n: int = 20, save_path: Optional[Path] = None):
    """
    绘制特征重要性图
    
    Args:
        feature_importances: 特征重要性数组
        feature_names: 特征名称列表
        top_n: 显示前N个重要特征
        save_path: 保存路径，如果为None则不保存
    """
    # 确保特征名称和重要性长度一致
    if len(feature_importances) != len(feature_names):
        raise ValueError("特征重要性和特征名称的长度不一致")
    
    # 创建DataFrame以便于排序
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importances
    })
    
    # 按重要性排序
    importance_df = importance_df.sort_values('importance', ascending=False)
    
    # 取前N个重要特征
    top_features = importance_df.head(top_n)
    
    # 绘图
    plt.figure(figsize=(10, 8))
    sns.barplot(x='importance', y='feature', data=top_features)
    plt.title(f'Top {top_n} 特征重要性')
    plt.xlabel('重要性')
    plt.ylabel('特征')
    plt.tight_layout()
    
    # 保存图形
    if save_path is not None:
        plt.savefig(save_path)
    
    plt.close()

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: Optional[List[str]] = None, save_path: Optional[Path] = None):
    """
    绘制混淆矩阵
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        class_names: 类别名称，如果为None则使用数字标签
        save_path: 保存路径，如果为None则不保存
    """
    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    
    # 如果没有提供类别名称，则使用数字标签
    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]
    
    # 绘制混淆矩阵
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title('混淆矩阵')
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.tight_layout()
    
    # 保存图形
    if save_path is not None:
        plt.savefig(save_path)
    
    plt.close()

def plot_roc_curves(y_true: np.ndarray, y_scores: np.ndarray, class_names: Optional[List[str]] = None, save_path: Optional[Path] = None):
    """
    绘制ROC曲线
    
    Args:
        y_true: 真实标签（独热编码）
        y_scores: 预测分数
        class_names: 类别名称，如果为None则使用数字标签
        save_path: 保存路径，如果为None则不保存
    """
    n_classes = y_scores.shape[1]
    
    # 如果没有提供类别名称，则使用数字标签
    if class_names is None:
        class_names = [f'类别 {i}' for i in range(n_classes)]
    
    # 确保类别名称数量正确
    if len(class_names) != n_classes:
        class_names = [f'类别 {i}' for i in range(n_classes)]
    
    # 计算每个类别的ROC曲线和AUC
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true[:, i], y_scores[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # 计算微平均ROC曲线和AUC
    fpr["micro"], tpr["micro"], _ = roc_curve(y_true.ravel(), y_scores.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    
    # 绘制所有ROC曲线
    plt.figure(figsize=(10, 8))
    
    # 绘制微平均ROC曲线
    plt.plot(fpr["micro"], tpr["micro"],
             label=f'微平均 ROC (AUC = {roc_auc["micro"]:.2f})',
             color='deeppink', linestyle=':', linewidth=4)
    
    # 绘制每个类别的ROC曲线
    colors = plt.cm.get_cmap('tab10')(np.linspace(0, 1, n_classes))
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})')
    
    # 绘制随机猜测的ROC曲线
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假正例率')
    plt.ylabel('真正例率')
    plt.title('多类别ROC曲线')
    plt.legend(loc="lower right")
    plt.tight_layout()
    
    # 保存图形
    if save_path is not None:
        plt.savefig(save_path)
    
    plt.close()

def plot_learning_curve(train_scores: List[float], val_scores: List[float], 
                      metric_name: str = 'Loss', save_path: Optional[Path] = None):
    """
    绘制学习曲线
    
    Args:
        train_scores: 训练集得分列表
        val_scores: 验证集得分列表
        metric_name: 指标名称
        save_path: 保存路径，如果为None则不保存
    """
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_scores) + 1)
    
    plt.plot(epochs, train_scores, 'b-', label=f'训练{metric_name}')
    plt.plot(epochs, val_scores, 'r-', label=f'验证{metric_name}')
    
    plt.title(f'学习曲线')
    plt.xlabel('Epochs')
    plt.ylabel(metric_name)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    # 保存图形
    if save_path is not None:
        plt.savefig(save_path)
    
    plt.close()

def plot_feature_distribution(features: np.ndarray, labels: np.ndarray, 
                            feature_names: Optional[List[str]] = None, 
                            class_names: Optional[List[str]] = None,
                            save_dir: Optional[Path] = None):
    """
    绘制特征分布图
    
    Args:
        features: 特征矩阵
        labels: 标签向量
        feature_names: 特征名称列表，如果为None则使用索引
        class_names: 类别名称，如果为None则使用数字标签
        save_dir: 保存目录，如果为None则不保存
    """
    n_features = features.shape[1]
    
    # 如果没有提供特征名称，则使用索引
    if feature_names is None:
        feature_names = [f'特征 {i}' for i in range(n_features)]
    
    # 如果没有提供类别名称，则使用数字标签
    if class_names is None:
        class_names = [f'类别 {i}' for i in sorted(np.unique(labels))]
    
    # 创建保存目录
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
    
    # 将特征和标签组合成DataFrame
    df = pd.DataFrame(features, columns=feature_names)
    df['标签'] = [class_names[l] for l in labels]
    
    # 每个特征绘制一个箱线图
    for i, feature_name in enumerate(feature_names):
        if i >= 10:  # 限制只绘制前10个特征
            break
        
        plt.figure(figsize=(8, 6))
        sns.boxplot(x='标签', y=feature_name, data=df)
        plt.title(f'{feature_name} 在各类别中的分布')
        plt.tight_layout()
        
        # 保存图形
        if save_dir is not None:
            plt.savefig(save_dir / f'feature_dist_{i}_{feature_name}.png')
        
        plt.close()

def plot_tsne_visualization(features: np.ndarray, labels: np.ndarray, class_names: Optional[List[str]] = None, save_path: Optional[Path] = None):
    """
    使用t-SNE进行特征可视化
    
    Args:
        features: 特征矩阵
        labels: 标签向量
        class_names: 类别名称，如果为None则使用数字标签
        save_path: 保存路径，如果为None则不保存
    """
    # 如果特征维度太高，先进行降维
    if features.shape[1] > 50:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=50)
        features = pca.fit_transform(features)
    
    # 使用t-SNE进行降维
    tsne = TSNE(n_components=2, random_state=42)
    tsne_result = tsne.fit_transform(features)
    
    # 如果没有提供类别名称，则使用数字标签
    if class_names is None:
        class_names = [str(i) for i in sorted(np.unique(labels))]
    
    # 创建DataFrame以便于绘图
    df = pd.DataFrame({
        'x': tsne_result[:, 0],
        'y': tsne_result[:, 1],
        'label': [class_names[l] for l in labels]
    })
    
    # 绘制散点图
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x='x', y='y', hue='label', palette='tab10', data=df)
    plt.title('t-SNE特征可视化')
    plt.xlabel('t-SNE维度1')
    plt.ylabel('t-SNE维度2')
    plt.legend(title='类别')
    plt.tight_layout()
    
    # 保存图形
    if save_path is not None:
        plt.savefig(save_path)
    
    plt.close()

def plot_cumulative_returns(returns_df: pd.DataFrame, save_path: Optional[Path] = None):
    """
    绘制累计收益率曲线
    
    Args:
        returns_df: 收益率DataFrame，包含'date'列和多个策略收益率列
        save_path: 保存路径，如果为None则不保存
    """
    plt.figure(figsize=(12, 8))
    
    # 绘制每个策略的累计收益率曲线
    for column in returns_df.columns:
        if column != 'date':
            plt.plot(returns_df['date'], returns_df[column], label=column, linewidth=2)
    
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.3)
    plt.title('累计收益率曲线')
    plt.xlabel('日期')
    plt.ylabel('累计收益率 (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存图形
    if save_path is not None:
        plt.savefig(save_path)
    
    plt.close()

def plot_monthly_returns(returns_df: pd.DataFrame, save_path: Optional[Path] = None):
    """
    绘制月度收益率热力图
    
    Args:
        returns_df: 收益率DataFrame，包含'date'列和'return'列
        save_path: 保存路径，如果为None则不保存
    """
    # 确保日期列是日期类型
    returns_df['date'] = pd.to_datetime(returns_df['date'])
    
    # 添加年月列
    returns_df['year'] = returns_df['date'].dt.year
    returns_df['month'] = returns_df['date'].dt.month
    
    # 计算每月收益率
    monthly_returns = returns_df.groupby(['year', 'month'])['return'].sum().unstack(level=0)
    
    # 绘制热力图
    plt.figure(figsize=(12, 8))
    sns.heatmap(monthly_returns, annot=True, fmt=".2%", cmap="RdYlGn", center=0)
    plt.title('月度收益率热力图')
    plt.xlabel('年份')
    plt.ylabel('月份')
    plt.tight_layout()
    
    # 保存图形
    if save_path is not None:
        plt.savefig(save_path)
    
    plt.close()

def save_visualization(fig, filename: str, directory: Optional[Path] = None):
    """
    保存可视化图表
    
    Args:
        fig: matplotlib图形对象
        filename: 文件名
        directory: 保存目录，如果为None则使用默认目录
    """
    # 如果没有提供目录，则使用默认目录
    if directory is None:
        directory = PLOT_DIR
    
    # 创建目录
    os.makedirs(directory, exist_ok=True)
    
    # 保存图形
    fig.savefig(directory / filename)
    plt.close(fig) 