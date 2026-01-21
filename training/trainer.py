import os
import sys
import time
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Union, Any
from tqdm import tqdm
from copy import deepcopy
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import EPOCHS, LEARNING_RATE, EARLY_STOPPING_PATIENCE
from utils.metrics import evaluate_classification, evaluate_regression
from models.model_utils import save_model, load_model

logger = logging.getLogger(__name__)

class Trainer:
    """
    模型训练器
    """
    
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: Optional[torch.device] = None,
        task_type: str = 'classification'
    ):
        """
        初始化训练器
        
        Args:
            model: 要训练的模型
            criterion: 损失函数
            optimizer: 优化器，如果为None，使用默认的Adam
            lr_scheduler: 学习率调度器
            device: 设备，如果为None，自动检测
            task_type: 任务类型，'classification'或'regression'
        """
        self.model = model
        self.criterion = criterion
        self.task_type = task_type
        
        # 设置设备
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        # 将模型移至设备
        self.model.to(self.device)
        
        # 设置优化器
        if optimizer is None:
            self.optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        else:
            self.optimizer = optimizer
        
        # 设置学习率调度器
        self.lr_scheduler = lr_scheduler
        
        # 初始化训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'metrics': {}
        }
        
        # 保存最佳模型状态
        self.best_val_loss = float('inf')
        self.best_model_state = None
        self.best_epoch = -1
    
    def train_epoch(self, train_loader: torch.utils.data.DataLoader) -> Dict[str, float]:
        """
        训练一个epoch
        
        Args:
            train_loader: 训练数据加载器
            
        Returns:
            Dict[str, float]: 包含损失等指标的字典
        """
        self.model.train()
        total_loss = 0
        total_samples = 0
        
        # 使用tqdm显示进度条
        for batch_idx, batch in enumerate(tqdm(train_loader, desc="训练")):
            # 提取特征和标签
            if isinstance(batch, dict):
                # 处理多视角模型的输入
                inputs = {k: v.to(self.device) for k, v in batch.items() 
                         if k not in ['label', 'stock_code', 'date']}
                labels = batch['label'].to(self.device)
            else:
                # 处理常规输入
                inputs, labels = batch
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
            
            # 清零梯度
            self.optimizer.zero_grad()
            
            # 前向传播
            outputs = self.model(inputs)
            
            # 计算损失
            loss = self.criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            
            # 更新参数
            self.optimizer.step()
            
            # 累加损失
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
        
        # 计算平均损失
        avg_loss = total_loss / total_samples if total_samples > 0 else 0
        
        return {'loss': avg_loss}
    
    def evaluate(self, data_loader: torch.utils.data.DataLoader) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            data_loader: 数据加载器
            
        Returns:
            Dict[str, float]: 评估指标
        """
        self.model.eval()
        total_loss = 0
        total_samples = 0
        
        all_labels = []
        all_preds = []
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="评估"):
                # 提取特征和标签
                if isinstance(batch, dict):
                    # 处理多视角模型的输入
                    inputs = {k: v.to(self.device) for k, v in batch.items() 
                             if k not in ['label', 'stock_code', 'date']}
                    labels = batch['label'].to(self.device)
                else:
                    # 处理常规输入
                    inputs, labels = batch
                    inputs = inputs.to(self.device)
                    labels = labels.to(self.device)
                
                # 前向传播
                outputs = self.model(inputs)
                
                # 计算损失
                loss = self.criterion(outputs, labels)
                
                # 累加损失
                batch_size = labels.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size
                
                # 收集预测结果
                if self.task_type == 'classification':
                    _, preds = torch.max(outputs, 1)
                    probs = torch.nn.functional.softmax(outputs, dim=1)
                else:
                    preds = outputs.squeeze()
                    probs = outputs  # 回归任务没有概率
                
                # 转移到CPU并转换为NumPy数组
                all_labels.append(labels.cpu().numpy())
                all_preds.append(preds.cpu().numpy())
                
                if self.task_type == 'classification':
                    all_probs.append(probs.cpu().numpy())
        
        # 计算平均损失
        avg_loss = total_loss / total_samples if total_samples > 0 else 0
        
        # 合并所有批次的结果
        all_labels = np.concatenate(all_labels)
        all_preds = np.concatenate(all_preds)
        
        metrics = {'loss': avg_loss}
        
        # 根据任务类型计算其他指标
        if self.task_type == 'classification':
            all_probs = np.concatenate(all_probs)
            cls_metrics = evaluate_classification(all_labels, all_preds, all_probs)
            metrics.update(cls_metrics)
        else:
            reg_metrics = evaluate_regression(all_labels, all_preds)
            metrics.update(reg_metrics)
        
        return metrics
    
    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        epochs: int = EPOCHS,
        model_name: str = 'model',
        early_stopping_patience: int = EARLY_STOPPING_PATIENCE
    ) -> Dict[str, List]:
        """
        训练模型
        
        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            epochs: 训练轮数
            model_name: 模型名称，用于保存
            early_stopping_patience: 早停耐心值
            
        Returns:
            Dict[str, List]: 训练历史
        """
        logger.info(f"开始训练 {model_name}，总轮数: {epochs}")
        
        # 初始化早停计数器
        early_stopping_counter = 0
        
        # 记录开始时间
        start_time = time.time()
        
        for epoch in range(epochs):
            # 训练一个epoch
            train_metrics = self.train_epoch(train_loader)
            train_loss = train_metrics['loss']
            
            # 验证
            val_metrics = self.evaluate(val_loader)
            val_loss = val_metrics['loss']
            
            # 更新学习率
            if self.lr_scheduler is not None:
                if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.lr_scheduler.step(val_loss)
                else:
                    self.lr_scheduler.step()
            
            # 记录训练历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            
            # 记录其他指标
            for metric_name, metric_value in val_metrics.items():
                if metric_name != 'loss':
                    if metric_name not in self.history['metrics']:
                        self.history['metrics'][metric_name] = []
                    self.history['metrics'][metric_name].append(metric_value)
            
            # 打印进度
            logger.info(f"Epoch {epoch+1}/{epochs} - 训练损失: {train_loss:.4f}, 验证损失: {val_loss:.4f}")
            
            # 如果是分类任务，打印准确率和F1分数
            if self.task_type == 'classification' and 'accuracy' in val_metrics:
                logger.info(f"验证准确率: {val_metrics['accuracy']:.4f}, 宏平均F1: {val_metrics['macro_f1']:.4f}")
            
            # 检查是否为最佳模型
            if val_loss < self.best_val_loss:
                logger.info(f"验证损失从 {self.best_val_loss:.4f} 改进到 {val_loss:.4f}，保存模型")
                self.best_val_loss = val_loss
                self.best_model_state = deepcopy(self.model.state_dict())
                self.best_epoch = epoch
                
                # 保存最佳模型
                save_model(
                    self.model, 
                    f"{model_name}_best", 
                    {
                        'epoch': epoch,
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'val_loss': val_loss,
                        'metrics': {
                            name: val_metrics[name] 
                            for name in val_metrics 
                            if name != 'loss'
                        }
                    }
                )
                
                # 重置早停计数器
                early_stopping_counter = 0
            else:
                # 增加早停计数器
                early_stopping_counter += 1
                logger.info(f"验证损失未改进，早停计数器: {early_stopping_counter}/{early_stopping_patience}")
                
                # 检查是否应该早停
                if early_stopping_counter >= early_stopping_patience:
                    logger.info(f"早停触发，停止训练。最佳验证损失: {self.best_val_loss:.4f} (epoch {self.best_epoch+1})")
                    break
        
        # 记录总训练时间
        train_time = time.time() - start_time
        logger.info(f"训练完成，总时间: {train_time:.2f} 秒，最佳验证损失: {self.best_val_loss:.4f} (epoch {self.best_epoch+1})")
        
        # 恢复最佳模型
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            logger.info(f"已恢复最佳模型 (epoch {self.best_epoch+1})")
        
        # 保存最终模型
        save_model(
            self.model, 
            f"{model_name}_final", 
            {
                'epoch': epochs,
                'optimizer_state_dict': self.optimizer.state_dict(),
                'val_loss': val_loss,
                'best_val_loss': self.best_val_loss,
                'best_epoch': self.best_epoch,
                'train_time': train_time
            }
        )
        
        return self.history
    
    def plot_history(self, save_path: Optional[Path] = None):
        """
        绘制训练历史曲线
        
        Args:
            save_path: 保存路径
        """
        plt.figure(figsize=(12, 4))
        
        # 绘制损失曲线
        plt.subplot(1, 2, 1)
        plt.plot(self.history['train_loss'], label='Train Loss')
        plt.plot(self.history['val_loss'], label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        
        # 绘制指标曲线（如果有）
        if self.history['metrics']:
            plt.subplot(1, 2, 2)
            for metric_name, metric_values in self.history['metrics'].items():
                if metric_name in ['accuracy', 'macro_f1', 'r2']:  # 选择几个关键指标
                    plt.plot(metric_values, label=metric_name)
            plt.xlabel('Epoch')
            plt.ylabel('Metric')
            plt.title('Validation Metrics')
            plt.legend()
        
        plt.tight_layout()
        
        # 保存图形
        if save_path is not None:
            plt.savefig(save_path)
            logger.info(f"训练历史图表已保存到 {save_path}")
        
        plt.close()


def get_optimizer(model: nn.Module, optimizer_name: str = 'adam', lr: float = LEARNING_RATE) -> torch.optim.Optimizer:
    """
    获取优化器
    
    Args:
        model: 模型
        optimizer_name: 优化器名称
        lr: 学习率
        
    Returns:
        torch.optim.Optimizer: 优化器
    """
    optimizer_name = optimizer_name.lower()
    
    if optimizer_name == 'adam':
        return optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == 'sgd':
        return optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif optimizer_name == 'rmsprop':
        return optim.RMSprop(model.parameters(), lr=lr)
    elif optimizer_name == 'adagrad':
        return optim.Adagrad(model.parameters(), lr=lr)
    else:
        logger.warning(f"未知的优化器: {optimizer_name}，使用默认的Adam")
        return optim.Adam(model.parameters(), lr=lr)

def get_lr_scheduler(
    optimizer: torch.optim.Optimizer, 
    scheduler_name: str = 'reduce_on_plateau',
    patience: int = 5,
    factor: float = 0.5
) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    """
    获取学习率调度器
    
    Args:
        optimizer: 优化器
        scheduler_name: 调度器名称
        patience: 耐心值
        factor: 缩减因子
        
    Returns:
        Optional[torch.optim.lr_scheduler._LRScheduler]: 学习率调度器
    """
    scheduler_name = scheduler_name.lower()
                
    if scheduler_name == 'reduce_on_plateau':
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=factor, patience=patience, verbose=True
        )
    elif scheduler_name == 'step':
        return optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=factor)
    elif scheduler_name == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    elif scheduler_name == 'none' or not scheduler_name:
        return None
    else:
        logger.warning(f"未知的学习率调度器: {scheduler_name}，不使用调度器")
        return None

def get_criterion(task_type: str = 'classification') -> nn.Module:
    """
    获取损失函数
    
    Args:
        task_type: 任务类型，'classification'或'regression'
        
    Returns:
        nn.Module: 损失函数
    """
    if task_type == 'classification':
        return nn.CrossEntropyLoss()
    else:  # regression
        return nn.MSELoss()


class SklearnModelTrainer:
    """
    scikit-learn模型训练器，适用于LightGBM等非PyTorch模型
    """
    
    def __init__(
        self,
        model: Any,
        task_type: str = 'classification'
    ):
        """
        初始化训练器
        
        Args:
            model: scikit-learn或类似的模型
            task_type: 任务类型，'classification'或'regression'
        """
        self.model = model
        self.task_type = task_type
        self.best_model = None
        
        # 训练历史
        self.history = {
            'val_metrics': {}
        }
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        model_name: str = 'sklearn_model'
    ) -> Dict[str, Any]:
        """
        训练模型
        
        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            y_val: 验证标签
            model_name: 模型名称
            
        Returns:
            Dict[str, Any]: 训练历史
        """
        logger.info(f"开始训练 {model_name}")
        
        # 记录开始时间
        start_time = time.time()
        
        # 训练模型
        if hasattr(self.model, 'fit'):
            self.model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        else:
            raise ValueError("模型没有fit方法")
        
        # 记录训练时间
        train_time = time.time() - start_time
        logger.info(f"训练完成，总时间: {train_time:.2f} 秒")
        
        # 验证
        metrics = self.evaluate(X_val, y_val)
        logger.info(f"验证指标: {metrics}")
        
        # 记录指标
        self.history['val_metrics'] = metrics
        
        # 保存最佳模型
        self.best_model = self.model
        
        # 如果模型有save_model方法，使用它保存
        if hasattr(self.model, 'save_model'):
            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'models', f"{model_name}.txt")
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            self.model.save_model(model_path)
            logger.info(f"模型已保存到 {model_path}")
        
        return self.history
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            X: 特征
            y: 标签
            
        Returns:
            Dict[str, float]: 评估指标
        """
        # 预测
        if self.task_type == 'classification':
            y_pred = self.model.predict(X)
            
            # 如果有predict_proba方法，获取概率
            if hasattr(self.model, 'predict_proba'):
                y_prob = self.model.predict_proba(X)
                metrics = evaluate_classification(y, y_pred, y_prob)
            else:
                metrics = evaluate_classification(y, y_pred)
        else:
            y_pred = self.model.predict(X)
            metrics = evaluate_regression(y, y_pred)
        
        return metrics 