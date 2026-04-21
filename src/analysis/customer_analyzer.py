# -*- coding: utf-8 -*-
"""
客户分析器
对不同客户群进行特征分析
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
import matplotlib.pyplot as plt
from src.config import PLOT_CONFIG, FIGURES_DIR
import os


class CustomerAnalyzer:
    """客户分析器类"""
    
    def __init__(self):
        """初始化客户分析器"""
        self.analysis_results: Dict[str, Any] = {}
        self.cluster_profiles: Dict[int, Dict[str, Any]] = {}
    
    def analyze_clusters(self, data: pd.DataFrame,
                         cluster_col: str = 'Cluster',
                         feature_cols: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        分析各聚类的特征
        
        参数:
            data: 带聚类标签的数据
            cluster_col: 聚类标签列名
            feature_cols: 特征列名列表
            
        返回:
            分析结果字典
        """
        if feature_cols is None:
            feature_cols = [col for col in data.columns if col != cluster_col 
                          and not col.startswith('Distance_to_') 
                          and col != 'Nearest_Cluster']
        
        clusters = sorted(data[cluster_col].unique())
        
        cluster_stats = {}
        for cluster in clusters:
            cluster_data = data[data[cluster_col] == cluster]
            stats = {}
            for col in feature_cols:
                if pd.api.types.is_numeric_dtype(cluster_data[col]):
                    stats[col] = {
                        'count': int(cluster_data[col].count()),
                        'mean': float(cluster_data[col].mean()),
                        'std': float(cluster_data[col].std()),
                        'min': float(cluster_data[col].min()),
                        'max': float(cluster_data[col].max()),
                        'median': float(cluster_data[col].median()),
                        '25%': float(cluster_data[col].quantile(0.25)),
                        '75%': float(cluster_data[col].quantile(0.75))
                    }
            cluster_stats[cluster] = stats
        
        overall_stats = {}
        for col in feature_cols:
            if pd.api.types.is_numeric_dtype(data[col]):
                overall_stats[col] = {
                    'mean': float(data[col].mean()),
                    'std': float(data[col].std())
                }
        
        z_scores = {}
        for cluster in clusters:
            z_scores[cluster] = {}
            for col in feature_cols:
                if col in cluster_stats[cluster] and col in overall_stats:
                    if overall_stats[col]['std'] > 0:
                        z = (cluster_stats[cluster][col]['mean'] - overall_stats[col]['mean']) / overall_stats[col]['std']
                        z_scores[cluster][col] = z
                    else:
                        z_scores[cluster][col] = 0
        
        self.analysis_results = {
            '聚类数量': len(clusters),
            '聚类列表': clusters,
            '特征列': feature_cols,
            '各聚类统计': cluster_stats,
            '总体统计': overall_stats,
            'Z分数': z_scores
        }
        
        return self.analysis_results
    
    def compare_clusters(self, data: pd.DataFrame,
                         cluster_col: str = 'Cluster',
                         feature_cols: Optional[List[str]] = None) -> pd.DataFrame:
        """
        比较各聚类的特征均值
        
        参数:
            data: 带聚类标签的数据
            cluster_col: 聚类标签列名
            feature_cols: 特征列名列表
            
        返回:
            聚类比较DataFrame
        """
        if feature_cols is None:
            feature_cols = [col for col in data.columns if col != cluster_col 
                          and not col.startswith('Distance_to_') 
                          and col != 'Nearest_Cluster']
        
        cluster_means = data.groupby(cluster_col)[feature_cols].mean()
        
        overall_means = data[feature_cols].mean()
        comparison_df = cluster_means.copy()
        
        for col in feature_cols:
            comparison_df[f'{col}_vs_overall'] = (cluster_means[col] - overall_means[col]) / overall_means[col] * 100
        
        return comparison_df
    
    def identify_key_features(self, cluster: int,
                              threshold: float = 0.5) -> Dict[str, Dict[str, Any]]:
        """
        识别指定聚类的关键特征（显著高于或低于平均水平）
        
        参数:
            cluster: 聚类编号
            threshold: Z分数阈值（绝对值大于此值视为关键特征）
            
        返回:
            关键特征字典
        """
        if not self.analysis_results:
            raise ValueError("请先调用analyze_clusters方法进行分析")
        
        if cluster not in self.analysis_results['Z分数']:
            raise ValueError(f"聚类 {cluster} 不存在")
        
        z_scores = self.analysis_results['Z分数'][cluster]
        
        key_features = {
            '显著高于平均': [],
            '显著低于平均': []
        }
        
        for feature, z_score in z_scores.items():
            feature_info = {
                '特征': feature,
                'Z分数': z_score,
                '聚类均值': self.analysis_results['各聚类统计'][cluster][feature]['mean'],
                '总体均值': self.analysis_results['总体统计'][feature]['mean']
            }
            
            if z_score > threshold:
                key_features['显著高于平均'].append(feature_info)
            elif z_score < -threshold:
                key_features['显著低于平均'].append(feature_info)
        
        key_features['显著高于平均'].sort(key=lambda x: x['Z分数'], reverse=True)
        key_features['显著低于平均'].sort(key=lambda x: x['Z分数'])
        
        return key_features
    
    def plot_cluster_comparison(self, data: pd.DataFrame,
                                cluster_col: str = 'Cluster',
                                feature_cols: Optional[List[str]] = None,
                                save_path: Optional[str] = None) -> None:
        """
        绘制聚类特征比较雷达图
        
        参数:
            data: 带聚类标签的数据
            cluster_col: 聚类标签列名
            feature_cols: 特征列名列表
            save_path: 保存路径
        """
        if feature_cols is None:
            feature_cols = ['R', 'F', 'M']
        
        cluster_means = data.groupby(cluster_col)[feature_cols].mean()
        clusters = sorted(cluster_means.index.tolist())
        
        normalized_means = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min())
        
        num_features = len(feature_cols)
        angles = np.linspace(0, 2 * np.pi, num_features, endpoint=False).tolist()
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=PLOT_CONFIG['figure_size'], subplot_kw=dict(polar=True), dpi=PLOT_CONFIG['dpi'])
        
        colors = plt.cm.get_cmap(PLOT_CONFIG['cmap'], len(clusters))
        
        for i, cluster in enumerate(clusters):
            values = normalized_means.loc[cluster].tolist()
            values += values[:1]
            
            ax.plot(angles, values, 'o-', linewidth=2, label=f'Cluster {cluster}', color=colors(i))
            ax.fill(angles, values, alpha=0.25, color=colors(i))
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(feature_cols, fontsize=12)
        ax.set_ylim(0, 1)
        ax.set_title('各聚类特征比较雷达图', fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax.grid(True)
        
        if save_path is None:
            save_path = os.path.join(FIGURES_DIR, 'cluster_radar_chart.png')
        
        plt.savefig(save_path, bbox_inches='tight', dpi=PLOT_CONFIG['dpi'])
        plt.close()
        
        print(f"聚类雷达图已保存至: {save_path}")
    
    def plot_feature_distribution(self, data: pd.DataFrame,
                                   cluster_col: str = 'Cluster',
                                   feature_cols: Optional[List[str]] = None,
                                   save_path: Optional[str] = None) -> None:
        """
        绘制各聚类特征分布箱线图
        
        参数:
            data: 带聚类标签的数据
            cluster_col: 聚类标签列名
            feature_cols: 特征列名列表
            save_path: 保存路径
        """
        if feature_cols is None:
            feature_cols = ['R', 'F', 'M']
        
        n_features = len(feature_cols)
        fig, axes = plt.subplots(1, n_features, figsize=(5 * n_features, 6), dpi=PLOT_CONFIG['dpi'])
        
        clusters = sorted(data[cluster_col].unique())
        colors = plt.cm.get_cmap(PLOT_CONFIG['cmap'], len(clusters))
        
        for i, feature in enumerate(feature_cols):
            ax = axes[i] if n_features > 1 else axes
            
            boxplot_data = [data[data[cluster_col] == cluster][feature].values for cluster in clusters]
            
            box = ax.boxplot(boxplot_data, labels=[f'C{c}' for c in clusters], patch_artist=True)
            
            for patch, color in zip(box['boxes'], [colors(j) for j in range(len(clusters))]):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            ax.set_xlabel('聚类', fontsize=10)
            ax.set_ylabel(feature, fontsize=10)
            ax.set_title(f'{feature} 分布', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('各聚类特征分布箱线图', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(FIGURES_DIR, 'feature_distribution_boxplots.png')
        
        plt.savefig(save_path, bbox_inches='tight', dpi=PLOT_CONFIG['dpi'])
        plt.close()
        
        print(f"特征分布箱线图已保存至: {save_path}")
    
    def get_analysis_report(self) -> str:
        """
        生成客户分析报告
        
        返回:
            客户分析报告字符串
        """
        if not self.analysis_results:
            return "未执行客户分析操作"
        
        report = ["=" * 50, "客户群特征分析报告", "=" * 50]
        
        report.append(f"\n聚类数量: {self.analysis_results['聚类数量']}")
        report.append(f"聚类列表: {self.analysis_results['聚类列表']}")
        report.append(f"分析特征: {self.analysis_results['特征列']}")
        
        for cluster in self.analysis_results['聚类列表']:
            report.append("\n" + "=" * 50)
            report.append(f"Cluster {cluster} 详细分析")
            report.append("=" * 50)
            
            key_features = self.identify_key_features(cluster)
            
            if key_features['显著高于平均']:
                report.append("\n【显著高于平均的特征】")
                for feat in key_features['显著高于平均']:
                    report.append(f"  {feat['特征']}: Z分数={feat['Z分数']:.2f}, "
                                 f"聚类均值={feat['聚类均值']:.2f}, 总体均值={feat['总体均值']:.2f}")
            
            if key_features['显著低于平均']:
                report.append("\n【显著低于平均的特征】")
                for feat in key_features['显著低于平均']:
                    report.append(f"  {feat['特征']}: Z分数={feat['Z分数']:.2f}, "
                                 f"聚类均值={feat['聚类均值']:.2f}, 总体均值={feat['总体均值']:.2f}")
        
        return "\n".join(report)
