# -*- coding: utf-8 -*-
"""
DBSCAN聚类算法
集成DBSCAN算法与K-means进行对比，自动识别高价值客户
"""

import pandas as pd
import numpy as np
import traceback
from typing import Optional, List, Dict, Any, Tuple
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler
from src.config import (
    CLUSTERING_CONFIG, PLOT_CONFIG, FIGURES_DIR, 
    MATPLOTLIB_AVAILABLE, safe_save_figure
)
import os


class DBSCANClustering:
    """DBSCAN聚类算法类"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化DBSCAN聚类器
        
        参数:
            config: 聚类配置
        """
        self.config = CLUSTERING_CONFIG.copy()
        if config:
            self.config.update(config)
        
        self.dbscan: Optional[DBSCAN] = None
        self.labels: Optional[np.ndarray] = None
        self.core_samples: Optional[np.ndarray] = None
        self.cluster_stats: Dict[str, Any] = {}
        self.feature_names: List[str] = []
        self.optimal_eps: Optional[float] = None
        self.optimal_min_samples: Optional[int] = None
    
    def find_optimal_eps(self, data: pd.DataFrame,
                          min_samples: Optional[int] = None,
                          n_neighbors: int = 5) -> float:
        """
        使用k-distance图确定最优eps值
        
        参数:
            data: 输入数据
            min_samples: 最小样本数（通常为2*维度）
            n_neighbors: 近邻数量
            
        返回:
            最优eps值
        """
        if min_samples is None:
            min_samples = 2 * len(data.columns)
        
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(data)
        
        neighbors = NearestNeighbors(n_neighbors=n_neighbors)
        neighbors_fit = neighbors.fit(scaled_data)
        distances, indices = neighbors_fit.kneighbors(scaled_data)
        
        distances = np.sort(distances[:, n_neighbors - 1], axis=0)
        
        diffs = np.diff(distances)
        if len(diffs) > 0:
            elbow_idx = np.argmax(diffs)
            optimal_eps = distances[elbow_idx + 1]
        else:
            optimal_eps = np.mean(distances)
        
        optimal_eps = max(optimal_eps, 0.3)
        optimal_eps = min(optimal_eps, 2.0)
        
        self.optimal_eps = float(optimal_eps)
        self.optimal_min_samples = min_samples
        
        return optimal_eps
    
    def fit(self, data: pd.DataFrame,
            eps: Optional[float] = None,
            min_samples: Optional[int] = None) -> Tuple[DBSCAN, np.ndarray]:
        """
        训练DBSCAN模型
        
        参数:
            data: 输入数据
            eps: 邻域半径
            min_samples: 核心点所需的最小样本数
            
        返回:
            (训练好的DBSCAN模型, 聚类标签)
        """
        self.feature_names = data.columns.tolist()
        
        if eps is None:
            if self.optimal_eps is None:
                eps = self.find_optimal_eps(data)
            else:
                eps = self.optimal_eps
        
        if min_samples is None:
            if self.optimal_min_samples is None:
                min_samples = 2 * len(data.columns)
            else:
                min_samples = self.optimal_min_samples
        
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(data)
        
        print(f"训练DBSCAN: eps={eps:.4f}, min_samples={min_samples}")
        
        self.dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        self.labels = self.dbscan.fit_predict(scaled_data)
        
        self._calculate_cluster_stats(data)
        
        return self.dbscan, self.labels
    
    def _calculate_cluster_stats(self, data: pd.DataFrame) -> None:
        """
        计算聚类统计信息
        
        参数:
            data: 输入数据
        """
        if self.labels is None:
            return
        
        unique_labels = np.unique(self.labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = np.sum(self.labels == -1)
        
        data_with_labels = data.copy()
        data_with_labels['Cluster'] = self.labels
        
        cluster_sizes = {}
        cluster_centers = {}
        
        for label in unique_labels:
            if label == -1:
                cluster_name = 'Noise'
            else:
                cluster_name = f'Cluster_{label}'
            
            cluster_data = data_with_labels[data_with_labels['Cluster'] == label]
            cluster_sizes[cluster_name] = len(cluster_data)
            
            if label != -1:
                cluster_centers[cluster_name] = cluster_data[self.feature_names].mean().to_dict()
        
        valid_labels = self.labels[self.labels != -1]
        valid_data = data[self.labels != -1]
        
        if len(np.unique(valid_labels)) >= 2 and len(valid_data) >= 2:
            try:
                silhouette_avg = silhouette_score(valid_data, valid_labels)
                calinski_harabasz = calinski_harabasz_score(valid_data, valid_labels)
            except Exception as e:
                print(f"警告: 计算评估指标失败: {e}")
                silhouette_avg = np.nan
                calinski_harabasz = np.nan
        else:
            silhouette_avg = np.nan
            calinski_harabasz = np.nan
        
        self.cluster_stats = {
            '聚类数（不含噪声）': n_clusters,
            '总样本数': len(data),
            '噪声样本数': int(n_noise),
            '噪声比例': f"{n_noise / len(data) * 100:.2f}%",
            '各聚类大小': cluster_sizes,
            '聚类中心': cluster_centers,
            '参数': {
                'eps': self.dbscan.eps if self.dbscan else None,
                'min_samples': self.dbscan.min_samples if self.dbscan else None
            },
            '评估指标': {
                '轮廓系数': float(silhouette_avg) if not np.isnan(silhouette_avg) else 'N/A',
                'Calinski-Harabasz指数': float(calinski_harabasz) if not np.isnan(calinski_harabasz) else 'N/A'
            }
        }
    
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
        result['Is_Noise'] = (self.labels == -1)
        
        if self.dbscan is not None:
            result['Is_Core'] = pd.Series(self.dbscan.labels_).index.isin(
                self.dbscan.core_sample_indices_
            )
        
        return result
    
    def compare_with_kmeans(self, data: pd.DataFrame,
                            kmeans_labels: np.ndarray,
                            rfm_features: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        与K-means聚类结果对比
        
        参数:
            data: 输入数据
            kmeans_labels: K-means聚类标签
            rfm_features: RFM特征数据（用于识别高价值客户）
            
        返回:
            对比结果字典
        """
        if self.labels is None:
            raise ValueError("请先调用fit方法训练DBSCAN模型")
        
        comparison = {
            'DBSCAN': {
                '聚类数': self.cluster_stats.get('聚类数（不含噪声）', 0),
                '噪声数': self.cluster_stats.get('噪声样本数', 0),
                '聚类大小分布': self.cluster_stats.get('各聚类大小', {})
            },
            'K-means': {
                '聚类数': len(np.unique(kmeans_labels)),
                '聚类大小分布': dict(zip(*np.unique(kmeans_labels, return_counts=True)))
            },
            '高价值客户识别': {}
        }
        
        if rfm_features is not None:
            dbscan_data = rfm_features.copy()
            dbscan_data['DBSCAN_Cluster'] = self.labels
            dbscan_data['KMeans_Cluster'] = kmeans_labels
            
            cluster_rfm_stats = {}
            for label in np.unique(self.labels):
                if label == -1:
                    continue
                
                cluster_data = dbscan_data[dbscan_data['DBSCAN_Cluster'] == label]
                if len(cluster_data) > 0:
                    avg_r = cluster_data.get('R', cluster_data.get('R_weighted', 0)).mean()
                    avg_f = cluster_data.get('F', cluster_data.get('F_weighted', 0)).mean()
                    avg_m = cluster_data.get('M', cluster_data.get('M_weighted', 0)).mean()
                    
                    value_score = (
                        max(1 - min(avg_r / 365, 1), 0) * 0.25 +
                        min(avg_f / 50, 1) * 0.35 +
                        min(avg_m / 5000, 1) * 0.4
                    ) * 100
                    
                    cluster_rfm_stats[f'DBSCAN_Cluster_{label}'] = {
                        '样本数': len(cluster_data),
                        '平均R': float(avg_r),
                        '平均F': float(avg_f),
                        '平均M': float(avg_m),
                        '价值评分': float(value_score),
                        '是否高价值': value_score >= 55
                    }
            
            comparison['DBSCAN']['高价值聚类'] = {
                k: v for k, v in cluster_rfm_stats.items() if v['是否高价值']
            }
            
            high_value_clusters = []
            for cluster_name, stats in cluster_rfm_stats.items():
                if stats['是否高价值']:
                    high_value_clusters.append(int(cluster_name.split('_')[-1]))
            
            if high_value_clusters:
                high_value_mask = dbscan_data['DBSCAN_Cluster'].isin(high_value_clusters)
                high_value_customers = dbscan_data[high_value_mask]
                comparison['高价值客户识别'] = {
                    'DBSCAN识别的高价值客户数': int(len(high_value_customers)),
                    'DBSCAN识别的高价值客户占比': f"{len(high_value_customers) / len(dbscan_data) * 100:.2f}%",
                    '高价值聚类': high_value_clusters
                }
        
        return comparison
    
    def identify_high_value_clusters(self, rfm_data: pd.DataFrame,
                                      value_threshold: float = 55) -> Dict[str, Any]:
        """
        使用DBSCAN结果自动识别高价值客户聚类
        
        参数:
            rfm_data: RFM特征数据
            value_threshold: 价值评分阈值
            
        返回:
            高价值客户信息
        """
        if self.labels is None:
            raise ValueError("请先调用fit方法训练模型")
        
        data = rfm_data.copy()
        data['Cluster'] = self.labels
        
        results = {
            '高价值聚类': [],
            '高价值客户数': 0,
            '详细统计': {}
        }
        
        for label in np.unique(self.labels):
            if label == -1:
                continue
            
            cluster_data = data[data['Cluster'] == label]
            if len(cluster_data) == 0:
                continue
            
            avg_r = cluster_data.get('R', cluster_data.get('R_weighted', cluster_data.iloc[:, 0])).mean()
            avg_f = cluster_data.get('F', cluster_data.get('F_weighted', cluster_data.iloc[:, 1])).mean()
            avg_m = cluster_data.get('M', cluster_data.get('M_weighted', cluster_data.iloc[:, 2])).mean()
            
            value_score = (
                max(1 - min(avg_r / 365, 1), 0) * 0.25 +
                min(avg_f / 50, 1) * 0.35 +
                min(avg_m / 5000, 1) * 0.4
            ) * 100
            
            is_high_value = value_score >= value_threshold
            
            results['详细统计'][f'Cluster_{label}'] = {
                '样本数': int(len(cluster_data)),
                '平均R': float(avg_r),
                '平均F': float(avg_f),
                '平均M': float(avg_m),
                '价值评分': float(value_score),
                '是否高价值': is_high_value
            }
            
            if is_high_value:
                results['高价值聚类'].append(label)
                results['高价值客户数'] += len(cluster_data)
        
        results['高价值客户占比'] = f"{results['高价值客户数'] / len(data) * 100:.2f}%"
        
        return results
    
    def plot_dbscan_comparison(self, data: pd.DataFrame,
                               kmeans_labels: Optional[np.ndarray] = None,
                               save_path: Optional[str] = None) -> bool:
        """
        绘制DBSCAN与K-means对比图
        
        参数:
            data: 输入数据
            kmeans_labels: K-means标签（可选）
            save_path: 保存路径
            
        返回:
            是否成功
        """
        if not MATPLOTLIB_AVAILABLE:
            print("提示: Matplotlib不可用，跳过可视化")
            return False
        
        if self.labels is None:
            print("警告: 请先调用fit方法训练模型")
            return False
        
        try:
            import matplotlib.pyplot as plt
            
            if kmeans_labels is not None:
                fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            else:
                fig, ax = plt.subplots(figsize=(12, 8))
                axes = [ax]
            
            unique_dbscan = np.unique(self.labels)
            colors_dbscan = plt.cm.get_cmap('viridis', len(unique_dbscan))
            
            ax1 = axes[0]
            for i, label in enumerate(unique_dbscan):
                mask = self.labels == label
                if label == -1:
                    ax1.scatter(
                        data.loc[mask, data.columns[0]],
                        data.loc[mask, data.columns[1]],
                        c='black', alpha=0.3, s=20, label='噪声'
                    )
                else:
                    ax1.scatter(
                        data.loc[mask, data.columns[0]],
                        data.loc[mask, data.columns[1]],
                        c=[colors_dbscan(i)], alpha=0.7, s=50,
                        label=f'Cluster {label}'
                    )
            
            ax1.set_xlabel(f'{data.columns[0]}', fontsize=11)
            ax1.set_ylabel(f'{data.columns[1]}', fontsize=11)
            ax1.set_title('DBSCAN聚类结果', fontsize=12, fontweight='bold')
            ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax1.grid(True, alpha=0.3)
            
            if kmeans_labels is not None and len(axes) > 1:
                ax2 = axes[1]
                unique_kmeans = np.unique(kmeans_labels)
                colors_kmeans = plt.cm.get_cmap('tab10', len(unique_kmeans))
                
                for i, label in enumerate(unique_kmeans):
                    mask = kmeans_labels == label
                    ax2.scatter(
                        data.loc[mask, data.columns[0]],
                        data.loc[mask, data.columns[1]],
                        c=[colors_kmeans(i)], alpha=0.7, s=50,
                        label=f'Cluster {label}'
                    )
                
                ax2.set_xlabel(f'{data.columns[0]}', fontsize=11)
                ax2.set_ylabel(f'{data.columns[1]}', fontsize=11)
                ax2.set_title('K-means聚类结果', fontsize=12, fontweight='bold')
                ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                ax2.grid(True, alpha=0.3)
                
                plt.suptitle('DBSCAN vs K-means 聚类对比', fontsize=14, fontweight='bold')
            
            plt.tight_layout()
            
            if save_path is None:
                save_path = os.path.join(FIGURES_DIR, 'dbscan_comparison.png')
            
            return safe_save_figure(save_path)
            
        except Exception as e:
            print(f"警告: 绘制DBSCAN对比图时出错: {e}")
            traceback.print_exc()
            return False
    
    def get_cluster_report(self) -> str:
        """
        生成DBSCAN聚类报告
        
        返回:
            报告字符串
        """
        if not self.cluster_stats:
            return "未执行DBSCAN聚类操作"
        
        report = ["=" * 60, "DBSCAN聚类报告", "=" * 60]
        
        report.append(f"\n参数设置:")
        params = self.cluster_stats.get('参数', {})
        report.append(f"  eps (邻域半径): {params.get('eps', 'N/A')}")
        report.append(f"  min_samples (最小样本数): {params.get('min_samples', 'N/A')}")
        
        report.append(f"\n聚类结果:")
        report.append(f"  聚类数（不含噪声）: {self.cluster_stats['聚类数（不含噪声）']}")
        report.append(f"  总样本数: {self.cluster_stats['总样本数']}")
        report.append(f"  噪声样本数: {self.cluster_stats['噪声样本数']}")
        report.append(f"  噪声比例: {self.cluster_stats['噪声比例']}")
        
        report.append(f"\n各聚类大小分布:")
        for cluster, size in self.cluster_stats['各聚类大小'].items():
            total = self.cluster_stats['总样本数']
            percentage = size / total * 100 if total > 0 else 0
            report.append(f"  {cluster}: {size} 个样本 ({percentage:.2f}%)")
        
        metrics = self.cluster_stats.get('评估指标', {})
        if metrics:
            report.append(f"\n评估指标:")
            for metric, value in metrics.items():
                report.append(f"  {metric}: {value}")
        
        return "\n".join(report)
