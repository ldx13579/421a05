# -*- coding: utf-8 -*-
"""
K-means聚类算法
实现K-means聚类并进行客户群体分类
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from src.config import CLUSTERING_CONFIG, PLOT_CONFIG, FIGURES_DIR
import os


class KMeansClustering:
    """K-means聚类算法类"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化K-means聚类器
        
        参数:
            config: 聚类配置，覆盖默认配置
        """
        self.config = CLUSTERING_CONFIG.copy()
        if config:
            self.config.update(config)
        
        self.kmeans: Optional[KMeans] = None
        self.labels: Optional[np.ndarray] = None
        self.centers: Optional[np.ndarray] = None
        self.cluster_stats: Dict[str, Any] = {}
        self.feature_names: List[str] = []
    
    def fit(self, data: pd.DataFrame, n_clusters: int) -> Tuple[KMeans, np.ndarray]:
        """
        训练K-means模型
        
        参数:
            data: 输入数据（特征矩阵）
            n_clusters: 聚类数K
            
        返回:
            (训练好的KMeans模型, 聚类标签)
        """
        self.feature_names = data.columns.tolist()
        
        self.kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=self.config['random_state'],
            max_iter=self.config['max_iter'],
            n_init=self.config['n_init']
        )
        
        self.labels = self.kmeans.fit_predict(data)
        self.centers = self.kmeans.cluster_centers_
        
        self._calculate_cluster_stats(data)
        
        return self.kmeans, self.labels
    
    def _calculate_cluster_stats(self, data: pd.DataFrame) -> None:
        """
        计算聚类统计信息
        
        参数:
            data: 输入数据
        """
        if self.labels is None:
            return
        
        data_with_labels = data.copy()
        data_with_labels['Cluster'] = self.labels
        
        cluster_sizes = data_with_labels['Cluster'].value_counts().sort_index()
        cluster_centers_df = pd.DataFrame(
            self.centers,
            columns=self.feature_names,
            index=[f'Cluster_{i}' for i in range(len(self.centers))]
        )
        
        silhouette_avg = silhouette_score(data, self.labels, random_state=self.config['random_state'])
        calinski_harabasz = calinski_harabasz_score(data, self.labels)
        davies_bouldin = davies_bouldin_score(data, self.labels)
        
        self.cluster_stats = {
            '聚类数': len(np.unique(self.labels)),
            '总样本数': len(data),
            '各聚类大小': cluster_sizes.to_dict(),
            '各聚类比例': {k: v / len(data) for k, v in cluster_sizes.items()},
            '聚类中心': cluster_centers_df.to_dict(),
            '评估指标': {
                '轮廓系数': silhouette_avg,
                'Calinski-Harabasz指数': calinski_harabasz,
                'Davies-Bouldin指数': davies_bouldin
            },
            '迭代次数': self.kmeans.n_iter_ if hasattr(self.kmeans, 'n_iter_') else None,
            'SSE': self.kmeans.inertia_ if hasattr(self.kmeans, 'inertia_') else None
        }
    
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """
        对新数据进行预测
        
        参数:
            data: 输入数据
            
        返回:
            聚类标签数组
        """
        if self.kmeans is None:
            raise ValueError("请先调用fit方法训练模型")
        
        return self.kmeans.predict(data)
    
    def get_clustered_data(self, data: pd.DataFrame, 
                           include_original: bool = True) -> pd.DataFrame:
        """
        获取带聚类标签的数据
        
        参数:
            data: 原始数据
            include_original: 是否包含原始特征
            
        返回:
            带聚类标签的DataFrame
        """
        if self.labels is None:
            raise ValueError("请先调用fit方法训练模型")
        
        result = data.copy() if include_original else pd.DataFrame()
        result['Cluster'] = self.labels
        
        cluster_distances = self.kmeans.transform(data)
        for i in range(len(self.centers)):
            result[f'Distance_to_Cluster_{i}'] = cluster_distances[:, i]
        
        result['Nearest_Cluster'] = np.argmin(cluster_distances, axis=1)
        
        return result
    
    def get_cluster_centers(self) -> pd.DataFrame:
        """
        获取聚类中心
        
        返回:
            聚类中心DataFrame
        """
        if self.centers is None:
            raise ValueError("请先调用fit方法训练模型")
        
        return pd.DataFrame(
            self.centers,
            columns=self.feature_names,
            index=[f'Cluster_{i}' for i in range(len(self.centers))]
        )
    
    def plot_clusters_2d(self, data: pd.DataFrame,
                         x_feature: str,
                         y_feature: str,
                         save_path: Optional[str] = None) -> None:
        """
        绘制2D聚类散点图
        
        参数:
            data: 输入数据
            x_feature: X轴特征名
            y_feature: Y轴特征名
            save_path: 保存路径
        """
        if self.labels is None:
            raise ValueError("请先调用fit方法训练模型")
        
        plt.figure(figsize=PLOT_CONFIG['figure_size'], dpi=PLOT_CONFIG['dpi'])
        
        unique_labels = np.unique(self.labels)
        colors = plt.cm.get_cmap(PLOT_CONFIG['cmap'], len(unique_labels))
        
        for i, label in enumerate(unique_labels):
            mask = self.labels == label
            plt.scatter(
                data.loc[mask, x_feature],
                data.loc[mask, y_feature],
                c=[colors(i)],
                label=f'Cluster {label}',
                alpha=0.6,
                edgecolors='w',
                s=50
            )
        
        if x_feature in self.feature_names and y_feature in self.feature_names:
            x_idx = self.feature_names.index(x_feature)
            y_idx = self.feature_names.index(y_feature)
            plt.scatter(
                self.centers[:, x_idx],
                self.centers[:, y_idx],
                c='red',
                marker='X',
                s=200,
                label='聚类中心',
                edgecolors='black'
            )
        
        plt.xlabel(x_feature, fontsize=12)
        plt.ylabel(y_feature, fontsize=12)
        plt.title(f'K-means聚类结果 ({x_feature} vs {y_feature})', fontsize=14, fontweight='bold')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        
        if save_path is None:
            save_path = os.path.join(FIGURES_DIR, f'clusters_2d_{x_feature}_{y_feature}.png')
        
        plt.savefig(save_path, bbox_inches='tight', dpi=PLOT_CONFIG['dpi'])
        plt.close()
        
        print(f"2D聚类图已保存至: {save_path}")
    
    def plot_cluster_heatmap(self, save_path: Optional[str] = None) -> None:
        """
        绘制聚类中心热力图
        
        参数:
            save_path: 保存路径
        """
        if self.centers is None:
            raise ValueError("请先调用fit方法训练模型")
        
        centers_df = self.get_cluster_centers()
        
        plt.figure(figsize=PLOT_CONFIG['figure_size'], dpi=PLOT_CONFIG['dpi'])
        
        im = plt.imshow(centers_df.values, cmap=PLOT_CONFIG['cmap'], aspect='auto')
        
        plt.yticks(range(len(centers_df)), centers_df.index)
        plt.xticks(range(len(centers_df.columns)), centers_df.columns, rotation=45, ha='right')
        
        for i in range(len(centers_df)):
            for j in range(len(centers_df.columns)):
                plt.text(j, i, f'{centers_df.iloc[i, j]:.3f}',
                        ha='center', va='center', color='white', fontweight='bold')
        
        plt.colorbar(im, label='标准化值')
        plt.title('聚类中心热力图', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(FIGURES_DIR, 'cluster_centers_heatmap.png')
        
        plt.savefig(save_path, bbox_inches='tight', dpi=PLOT_CONFIG['dpi'])
        plt.close()
        
        print(f"聚类中心热力图已保存至: {save_path}")
    
    def plot_cluster_distribution(self, save_path: Optional[str] = None) -> None:
        """
        绘制聚类分布饼图和柱状图
        
        参数:
            save_path: 保存路径
        """
        if not self.cluster_stats:
            raise ValueError("请先调用fit方法训练模型")
        
        cluster_sizes = pd.Series(self.cluster_stats['各聚类大小']).sort_index()
        cluster_labels = [f'Cluster {k}' for k in cluster_sizes.index]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=PLOT_CONFIG['dpi'])
        
        ax1 = axes[0]
        colors = plt.cm.get_cmap(PLOT_CONFIG['cmap'], len(cluster_sizes))
        wedges, texts, autotexts = ax1.pie(
            cluster_sizes.values,
            labels=cluster_labels,
            autopct='%1.1f%%',
            colors=[colors(i) for i in range(len(cluster_sizes))],
            startangle=90,
            textprops={'fontsize': 10}
        )
        ax1.set_title('聚类分布饼图', fontsize=12, fontweight='bold')
        
        ax2 = axes[1]
        bars = ax2.bar(cluster_labels, cluster_sizes.values, 
                       color=[colors(i) for i in range(len(cluster_sizes))], alpha=0.7)
        ax2.set_xlabel('聚类', fontsize=10)
        ax2.set_ylabel('样本数量', fontsize=10)
        ax2.set_title('聚类分布柱状图', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(FIGURES_DIR, 'cluster_distribution.png')
        
        plt.savefig(save_path, bbox_inches='tight', dpi=PLOT_CONFIG['dpi'])
        plt.close()
        
        print(f"聚类分布图已保存至: {save_path}")
    
    def get_clustering_report(self) -> str:
        """
        生成聚类报告
        
        返回:
            聚类报告字符串
        """
        if not self.cluster_stats:
            return "未执行K-means聚类操作"
        
        report = ["=" * 50, "K-means聚类报告", "=" * 50]
        
        report.append(f"\n聚类数 (K): {self.cluster_stats['聚类数']}")
        report.append(f"总样本数: {self.cluster_stats['总样本数']}")
        report.append(f"SSE (簇内平方和): {self.cluster_stats['SSE']:.2f}")
        report.append(f"迭代次数: {self.cluster_stats['迭代次数']}")
        
        report.append("\n" + "-" * 40)
        report.append("各聚类分布:")
        report.append("-" * 40)
        for cluster, size in self.cluster_stats['各聚类大小'].items():
            proportion = self.cluster_stats['各聚类比例'][cluster] * 100
            report.append(f"  Cluster {cluster}: {size} 个样本 ({proportion:.2f}%)")
        
        report.append("\n" + "-" * 40)
        report.append("聚类评估指标:")
        report.append("-" * 40)
        for metric, value in self.cluster_stats['评估指标'].items():
            report.append(f"  {metric}: {value:.4f}")
        
        report.append("\n" + "-" * 40)
        report.append("聚类中心:")
        report.append("-" * 40)
        centers_df = self.get_cluster_centers()
        report.append(centers_df.to_string())
        
        return "\n".join(report)
