# -*- coding: utf-8 -*-
"""
聚类优化器
使用手肘法和轮廓系数确定最优聚类数
"""

import pandas as pd
import numpy as np
import os
import traceback
from typing import Optional, List, Dict, Any, Tuple
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from src.config import (
    CLUSTERING_CONFIG, PLOT_CONFIG, FIGURES_DIR, 
    MATPLOTLIB_AVAILABLE, safe_save_figure
)

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


class ClusterOptimizer:
    """聚类优化器类"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化聚类优化器
        
        参数:
            config: 聚类配置，覆盖默认配置
        """
        self.config = CLUSTERING_CONFIG.copy()
        if config:
            self.config.update(config)
        
        self.elbow_scores: Dict[int, float] = {}
        self.silhouette_scores: Dict[int, float] = {}
        self.optimal_k: Optional[int] = None
        self.optimization_stats: Dict[str, Any] = {}
    
    def calculate_elbow_scores(self, data: pd.DataFrame,
                                min_clusters: Optional[int] = None,
                                max_clusters: Optional[int] = None) -> Dict[int, float]:
        """
        计算手肘法的SSE（簇内平方和）
        
        参数:
            data: 输入数据（特征矩阵）
            min_clusters: 最小聚类数
            max_clusters: 最大聚类数
            
        返回:
            聚类数到SSE的映射字典
        """
        min_clusters = min_clusters or self.config['min_clusters']
        max_clusters = max_clusters or self.config['max_clusters']
        
        self.elbow_scores = {}
        
        for k in range(min_clusters, max_clusters + 1):
            kmeans = KMeans(
                n_clusters=k,
                random_state=self.config['random_state'],
                max_iter=self.config['max_iter'],
                n_init=self.config['n_init']
            )
            kmeans.fit(data)
            self.elbow_scores[k] = kmeans.inertia_
        
        return self.elbow_scores
    
    def find_elbow_point(self) -> int:
        """
        自动识别手肘点（使用肘部法则的数学计算）
        
        返回:
            最优聚类数K
        """
        if not self.elbow_scores:
            raise ValueError("请先调用calculate_elbow_scores方法计算手肘得分")
        
        ks = sorted(self.elbow_scores.keys())
        sse_values = [self.elbow_scores[k] for k in ks]
        
        if len(ks) < 3:
            return ks[0] if ks else 2
        
        deltas = np.diff(sse_values)
        delta_deltas = np.diff(deltas)
        
        elbow_index = np.argmax(delta_deltas) + 1
        
        optimal_k = ks[elbow_index]
        
        return optimal_k
    
    def calculate_silhouette_scores(self, data: pd.DataFrame,
                                     min_clusters: Optional[int] = None,
                                     max_clusters: Optional[int] = None) -> Dict[int, float]:
        """
        计算轮廓系数
        
        参数:
            data: 输入数据（特征矩阵）
            min_clusters: 最小聚类数
            max_clusters: 最大聚类数
            
        返回:
            聚类数到轮廓系数的映射字典
        """
        min_clusters = min_clusters or self.config['min_clusters']
        max_clusters = max_clusters or self.config['max_clusters']
        
        self.silhouette_scores = {}
        
        for k in range(min_clusters, max_clusters + 1):
            kmeans = KMeans(
                n_clusters=k,
                random_state=self.config['random_state'],
                max_iter=self.config['max_iter'],
                n_init=self.config['n_init']
            )
            labels = kmeans.fit_predict(data)
            
            if k == 1 or len(set(labels)) < 2:
                self.silhouette_scores[k] = -1.0
            else:
                score = silhouette_score(data, labels, random_state=self.config['random_state'])
                self.silhouette_scores[k] = score
        
        return self.silhouette_scores
    
    def find_optimal_k(self, data: pd.DataFrame,
                       min_clusters: Optional[int] = None,
                       max_clusters: Optional[int] = None,
                       method: str = 'combined') -> int:
        """
        确定最优聚类数
        
        参数:
            data: 输入数据（特征矩阵）
            min_clusters: 最小聚类数
            max_clusters: 最大聚类数
            method: 确定方法
                - 'elbow': 仅使用手肘法
                - 'silhouette': 仅使用轮廓系数
                - 'combined': 结合两种方法（推荐）
            
        返回:
            最优聚类数K
        """
        min_clusters = min_clusters or self.config['min_clusters']
        max_clusters = max_clusters or self.config['max_clusters']
        
        if method in ['elbow', 'combined']:
            self.calculate_elbow_scores(data, min_clusters, max_clusters)
            elbow_k = self.find_elbow_point()
        
        if method in ['silhouette', 'combined']:
            self.calculate_silhouette_scores(data, min_clusters, max_clusters)
            if self.silhouette_scores:
                silhouette_k = max(self.silhouette_scores.keys(), 
                                   key=lambda k: self.silhouette_scores[k])
            else:
                silhouette_k = min_clusters
        
        if method == 'elbow':
            self.optimal_k = elbow_k
        elif method == 'silhouette':
            self.optimal_k = silhouette_k
        else:  # combined
            if elbow_k == silhouette_k:
                self.optimal_k = elbow_k
            else:
                elbow_score_norm = self._normalize_scores(self.elbow_scores, reverse=True)
                silhouette_score_norm = self._normalize_scores(self.silhouette_scores)
                
                combined_scores = {}
                for k in set(elbow_score_norm.keys()) & set(silhouette_score_norm.keys()):
                    combined_scores[k] = elbow_score_norm[k] * 0.5 + silhouette_score_norm[k] * 0.5
                
                self.optimal_k = max(combined_scores.keys(), key=lambda k: combined_scores[k])
        
        self.optimization_stats = {
            '最小聚类数': min_clusters,
            '最大聚类数': max_clusters,
            '方法': method,
            '手肘法得分': self.elbow_scores,
            '轮廓系数得分': self.silhouette_scores,
            '最优聚类数': self.optimal_k
        }
        
        return self.optimal_k
    
    def _normalize_scores(self, scores: Dict[int, float], reverse: bool = False) -> Dict[int, float]:
        """
        归一化得分
        
        参数:
            scores: 原始得分数典
            reverse: 是否反转（对于SSE这类越小越好的指标）
            
        返回:
            归一化后的得分数典
        """
        if not scores:
            return {}
        
        values = np.array(list(scores.values()))
        min_val = values.min()
        max_val = values.max()
        
        if max_val == min_val:
            return {k: 0.5 for k in scores.keys()}
        
        normalized = {}
        for k, v in scores.items():
            if reverse:
                normalized[k] = (max_val - v) / (max_val - min_val)
            else:
                normalized[k] = (v - min_val) / (max_val - min_val)
        
        return normalized
    
    def plot_elbow_method(self, save_path: Optional[str] = None) -> bool:
        """
        绘制手肘法图（带安全处理）
        
        参数:
            save_path: 保存路径，为None则使用默认路径
            
        返回:
            是否绘制成功
        """
        if not self.elbow_scores:
            print("警告: 请先调用calculate_elbow_scores方法")
            return False
        
        if not MATPLOTLIB_AVAILABLE or plt is None:
            print("提示: Matplotlib不可用，跳过手肘法图绘制")
            return False
        
        try:
            ks = sorted(self.elbow_scores.keys())
            sse_values = [self.elbow_scores[k] for k in ks]
            
            plt.figure(figsize=PLOT_CONFIG['figure_size'], dpi=PLOT_CONFIG['dpi'])
            plt.plot(ks, sse_values, 'bo-', linewidth=2, markersize=8)
            plt.xlabel('Number of Clusters (K)', fontsize=12)
            plt.ylabel('Sum of Squared Errors (SSE)', fontsize=12)
            plt.title('Elbow Method for Optimal K', fontsize=14, fontweight='bold')
            plt.grid(True, alpha=0.3)
            plt.xticks(ks)
            
            if self.optimal_k and self.optimal_k in self.elbow_scores:
                plt.axvline(x=self.optimal_k, color='r', linestyle='--', 
                           label=f'Optimal K={self.optimal_k}')
                plt.legend()
            
            if save_path is None:
                save_path = os.path.join(FIGURES_DIR, 'elbow_method.png')
            
            return safe_save_figure(save_path)
            
        except Exception as e:
            print(f"警告: 绘制手肘法图时出错: {e}")
            traceback.print_exc()
            return False
    
    def plot_silhouette_scores(self, save_path: Optional[str] = None) -> bool:
        """
        绘制轮廓系数图（带安全处理）
        
        参数:
            save_path: 保存路径，为None则使用默认路径
            
        返回:
            是否绘制成功
        """
        if not self.silhouette_scores:
            print("警告: 请先调用calculate_silhouette_scores方法")
            return False
        
        if not MATPLOTLIB_AVAILABLE or plt is None:
            print("提示: Matplotlib不可用，跳过轮廓系数图绘制")
            return False
        
        try:
            ks = sorted(self.silhouette_scores.keys())
            scores = [self.silhouette_scores[k] for k in ks]
            
            plt.figure(figsize=PLOT_CONFIG['figure_size'], dpi=PLOT_CONFIG['dpi'])
            plt.bar(ks, scores, color='steelblue', alpha=0.7)
            plt.xlabel('Number of Clusters (K)', fontsize=12)
            plt.ylabel('Silhouette Score', fontsize=12)
            plt.title('Silhouette Scores for Optimal K', fontsize=14, fontweight='bold')
            plt.grid(True, alpha=0.3, axis='y')
            plt.xticks(ks)
            plt.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
            
            if self.optimal_k and self.optimal_k in self.silhouette_scores:
                plt.axvline(x=self.optimal_k, color='r', linestyle='--',
                           label=f'Optimal K={self.optimal_k}')
                plt.legend()
            
            if save_path is None:
                save_path = os.path.join(FIGURES_DIR, 'silhouette_scores.png')
            
            return safe_save_figure(save_path)
            
        except Exception as e:
            print(f"警告: 绘制轮廓系数图时出错: {e}")
            traceback.print_exc()
            return False
    
    def get_optimization_report(self) -> str:
        """
        生成聚类优化报告
        
        返回:
            聚类优化报告字符串
        """
        if not self.optimization_stats:
            return "未执行聚类优化操作"
        
        report = ["=" * 50, "聚类优化报告", "=" * 50]
        
        report.append(f"\n最小聚类数: {self.optimization_stats['最小聚类数']}")
        report.append(f"最大聚类数: {self.optimization_stats['最大聚类数']}")
        report.append(f"使用方法: {self.optimization_stats['方法']}")
        report.append(f"\n最优聚类数: {self.optimization_stats['最优聚类数']}")
        
        report.append("\n" + "-" * 40)
        report.append("手肘法得分 (SSE):")
        report.append("-" * 40)
        for k, score in sorted(self.elbow_scores.items()):
            report.append(f"  K={k}: {score:.2f}")
        
        report.append("\n" + "-" * 40)
        report.append("轮廓系数得分:")
        report.append("-" * 40)
        for k, score in sorted(self.silhouette_scores.items()):
            report.append(f"  K={k}: {score:.4f}")
        
        return "\n".join(report)
