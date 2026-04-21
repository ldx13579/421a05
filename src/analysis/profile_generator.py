# -*- coding: utf-8 -*-
"""
客户画像生成器
生成客户画像与价值标签
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
import matplotlib.pyplot as plt
from src.config import PLOT_CONFIG, FIGURES_DIR, RESULTS_DIR
import os


class ProfileGenerator:
    """客户画像生成器类"""
    
    def __init__(self):
        """初始化客户画像生成器"""
        self.customer_profiles: Dict[int, Dict[str, Any]] = {}
        self.value_labels: Dict[int, str] = {}
        self.profile_stats: Dict[str, Any] = {}
    
    CUSTOMER_TYPES = {
        '高价值客户': {
            'description': 'R小（最近购买）、F高（购买频繁）、M高（消费金额大）',
            'strategy': '保持关系，提供VIP服务，个性化推荐',
            'priority': 1
        },
        '重要发展客户': {
            'description': 'R小、F低、M高',
            'strategy': '提高购买频率，推荐相关产品，会员激励',
            'priority': 2
        },
        '重要保持客户': {
            'description': 'R大、F高、M高',
            'strategy': '激活回流，推送优惠信息，专属活动',
            'priority': 2
        },
        '重要挽留客户': {
            'description': 'R大、F低、M高',
            'strategy': '紧急挽留，专属优惠，回访调查',
            'priority': 3
        },
        '一般价值客户': {
            'description': 'R中等、F中等、M中等',
            'strategy': '提升价值，积分激励，交叉销售',
            'priority': 4
        },
        '新客户': {
            'description': 'R小、F低、M低',
            'strategy': '引导首次复购，新人礼包，教育引导',
            'priority': 3
        },
        '流失客户': {
            'description': 'R大、F低、M低',
            'strategy': '深度分析流失原因，重新营销，问卷调研',
            'priority': 5
        },
        '潜力客户': {
            'description': 'R小、F高、M低',
            'strategy': '提升客单价，推荐高价值产品，捆绑销售',
            'priority': 3
        }
    }
    
    def generate_profiles(self, data: pd.DataFrame,
                          cluster_col: str = 'Cluster',
                          rfm_cols: Optional[List[str]] = None) -> Dict[int, Dict[str, Any]]:
        """
        生成各聚类的客户画像
        
        参数:
            data: 带聚类标签的数据（需包含RFM特征）
            cluster_col: 聚类标签列名
            rfm_cols: RFM特征列名列表
            
        返回:
            客户画像字典
        """
        if rfm_cols is None:
            rfm_cols = ['R', 'F', 'M']
        
        clusters = sorted(data[cluster_col].unique())
        
        rfm_means = data.groupby(cluster_col)[rfm_cols].mean()
        
        overall_means = data[rfm_cols].mean()
        
        for cluster in clusters:
            cluster_mean = rfm_means.loc[cluster]
            
            r_vs_avg = (cluster_mean['R'] - overall_means['R']) / overall_means['R'] * 100
            f_vs_avg = (cluster_mean['F'] - overall_means['F']) / overall_means['F'] * 100
            m_vs_avg = (cluster_mean['M'] - overall_means['M']) / overall_means['M'] * 100
            
            r_level = '低' if cluster_mean['R'] < overall_means['R'] else '高'
            f_level = '高' if cluster_mean['F'] > overall_means['F'] else '低'
            m_level = '高' if cluster_mean['M'] > overall_means['M'] else '低'
            
            customer_type = self._classify_customer_type(r_level, f_level, m_level)
            
            cluster_size = len(data[data[cluster_col] == cluster])
            cluster_ratio = cluster_size / len(data) * 100
            
            self.customer_profiles[cluster] = {
                '聚类编号': cluster,
                '客户类型': customer_type,
                '客户数量': cluster_size,
                '占比': f"{cluster_ratio:.2f}%",
                'RFM特征均值': {
                    'R': float(cluster_mean['R']),
                    'F': float(cluster_mean['F']),
                    'M': float(cluster_mean['M'])
                },
                '相对总体水平': {
                    'R': f"{r_vs_avg:+.2f}%",
                    'F': f"{f_vs_avg:+.2f}%",
                    'M': f"{m_vs_avg:+.2f}%"
                },
                '特征水平': {
                    'R': r_level,
                    'F': f_level,
                    'M': m_level
                },
                '类型描述': self.CUSTOMER_TYPES.get(customer_type, {}).get('description', ''),
                '营销策略': self.CUSTOMER_TYPES.get(customer_type, {}).get('strategy', ''),
                '优先级': self.CUSTOMER_TYPES.get(customer_type, {}).get('priority', 5)
            }
            
            self.value_labels[cluster] = customer_type
        
        self.profile_stats = {
            '总聚类数': len(clusters),
            '总客户数': len(data),
            '各聚类画像': self.customer_profiles,
            '价值标签': self.value_labels
        }
        
        return self.customer_profiles
    
    def _classify_customer_type(self, r_level: str, f_level: str, m_level: str) -> str:
        """
        根据RFM特征水平分类客户类型
        
        参数:
            r_level: R水平 ('低'=最近购买, '高'=很久没买)
            f_level: F水平 ('高'=购买频繁, '低'=购买少)
            m_level: M水平 ('高'=消费高, '低'=消费低)
            
        返回:
            客户类型名称
        """
        if r_level == '低' and f_level == '高' and m_level == '高':
            return '高价值客户'
        elif r_level == '低' and f_level == '低' and m_level == '高':
            return '重要发展客户'
        elif r_level == '高' and f_level == '高' and m_level == '高':
            return '重要保持客户'
        elif r_level == '高' and f_level == '低' and m_level == '高':
            return '重要挽留客户'
        elif r_level == '低' and f_level == '高' and m_level == '低':
            return '潜力客户'
        elif r_level == '低' and f_level == '低' and m_level == '低':
            return '新客户'
        elif r_level == '高' and f_level == '低' and m_level == '低':
            return '流失客户'
        else:
            return '一般价值客户'
    
    def add_value_labels(self, data: pd.DataFrame,
                         cluster_col: str = 'Cluster') -> pd.DataFrame:
        """
        为数据添加价值标签
        
        参数:
            data: 带聚类标签的数据
            cluster_col: 聚类标签列名
            
        返回:
            添加了价值标签的DataFrame
        """
        if not self.value_labels:
            raise ValueError("请先调用generate_profiles方法生成客户画像")
        
        result = data.copy()
        result['ValueLabel'] = result[cluster_col].map(self.value_labels)
        
        return result
    
    def plot_customer_value_matrix(self, save_path: Optional[str] = None) -> None:
        """
        绘制客户价值矩阵图
        
        参数:
            save_path: 保存路径
        """
        if not self.customer_profiles:
            raise ValueError("请先调用generate_profiles方法生成客户画像")
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=PLOT_CONFIG['dpi'])
        
        self._plot_rf_matrix(axes[0, 0])
        self._plot_rm_matrix(axes[0, 1])
        self._plot_fm_matrix(axes[1, 0])
        self._plot_customer_distribution(axes[1, 1])
        
        plt.suptitle('客户价值矩阵分析', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(FIGURES_DIR, 'customer_value_matrix.png')
        
        plt.savefig(save_path, bbox_inches='tight', dpi=PLOT_CONFIG['dpi'])
        plt.close()
        
        print(f"客户价值矩阵图已保存至: {save_path}")
    
    def _plot_rf_matrix(self, ax):
        """绘制R-F矩阵"""
        clusters = sorted(self.customer_profiles.keys())
        colors = plt.cm.get_cmap('RdYlGn_r', len(clusters))
        
        for i, cluster in enumerate(clusters):
            profile = self.customer_profiles[cluster]
            r = profile['RFM特征均值']['R']
            f = profile['RFM特征均值']['F']
            label = profile['客户类型']
            size = int(profile['客户数量'])
            
            scatter = ax.scatter(r, f, s=min(size/10, 500) + 100, 
                                c=[colors(i)], alpha=0.7, edgecolors='black', linewidths=1.5)
            ax.annotate(f'C{cluster}\n{label}', (r, f), fontsize=9, ha='center', va='center')
        
        ax.set_xlabel('R (最近购买天数)', fontsize=11)
        ax.set_ylabel('F (购买频率)', fontsize=11)
        ax.set_title('R-F 客户价值矩阵', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.invert_xaxis()
    
    def _plot_rm_matrix(self, ax):
        """绘制R-M矩阵"""
        clusters = sorted(self.customer_profiles.keys())
        colors = plt.cm.get_cmap('RdYlGn_r', len(clusters))
        
        for i, cluster in enumerate(clusters):
            profile = self.customer_profiles[cluster]
            r = profile['RFM特征均值']['R']
            m = profile['RFM特征均值']['M']
            label = profile['客户类型']
            size = int(profile['客户数量'])
            
            ax.scatter(r, m, s=min(size/10, 500) + 100,
                      c=[colors(i)], alpha=0.7, edgecolors='black', linewidths=1.5)
            ax.annotate(f'C{cluster}\n{label}', (r, m), fontsize=9, ha='center', va='center')
        
        ax.set_xlabel('R (最近购买天数)', fontsize=11)
        ax.set_ylabel('M (消费金额)', fontsize=11)
        ax.set_title('R-M 客户价值矩阵', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.invert_xaxis()
    
    def _plot_fm_matrix(self, ax):
        """绘制F-M矩阵"""
        clusters = sorted(self.customer_profiles.keys())
        colors = plt.cm.get_cmap('RdYlGn_r', len(clusters))
        
        for i, cluster in enumerate(clusters):
            profile = self.customer_profiles[cluster]
            f = profile['RFM特征均值']['F']
            m = profile['RFM特征均值']['M']
            label = profile['客户类型']
            size = int(profile['客户数量'])
            
            ax.scatter(f, m, s=min(size/10, 500) + 100,
                      c=[colors(i)], alpha=0.7, edgecolors='black', linewidths=1.5)
            ax.annotate(f'C{cluster}\n{label}', (f, m), fontsize=9, ha='center', va='center')
        
        ax.set_xlabel('F (购买频率)', fontsize=11)
        ax.set_ylabel('M (消费金额)', fontsize=11)
        ax.set_title('F-M 客户价值矩阵', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    def _plot_customer_distribution(self, ax):
        """绘制客户类型分布"""
        type_counts = {}
        for cluster, profile in self.customer_profiles.items():
            customer_type = profile['客户类型']
            count = int(profile['客户数量'])
            type_counts[customer_type] = type_counts.get(customer_type, 0) + count
        
        types = sorted(type_counts.keys())
        counts = [type_counts[t] for t in types]
        
        colors = plt.cm.get_cmap('RdYlGn', len(types))
        bars = ax.bar(types, counts, color=[colors(i) for i in range(len(types))], alpha=0.7)
        
        ax.set_xlabel('客户类型', fontsize=11)
        ax.set_ylabel('客户数量', fontsize=11)
        ax.set_title('客户类型分布', fontsize=12, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}', ha='center', va='bottom')
    
    def export_profiles(self, output_path: Optional[str] = None) -> str:
        """
        导出客户画像报告
        
        参数:
            output_path: 输出路径
            
        返回:
            报告内容
        """
        if not self.profile_stats:
            raise ValueError("请先调用generate_profiles方法生成客户画像")
        
        report = self.get_profile_report()
        
        if output_path is None:
            output_path = os.path.join(RESULTS_DIR, 'customer_profiles_report.txt')
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"客户画像报告已保存至: {output_path}")
        
        return report
    
    def get_profile_report(self) -> str:
        """
        生成客户画像报告
        
        返回:
            客户画像报告字符串
        """
        if not self.profile_stats:
            return "未生成客户画像"
        
        report = ["=" * 60, "客户画像与价值标签报告", "=" * 60]
        
        report.append(f"\n生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"总聚类数: {self.profile_stats['总聚类数']}")
        report.append(f"总客户数: {self.profile_stats['总客户数']}")
        
        sorted_profiles = sorted(self.customer_profiles.items(), 
                                  key=lambda x: x[1]['优先级'])
        
        for cluster, profile in sorted_profiles:
            report.append("\n" + "=" * 60)
            report.append(f"【Cluster {cluster}】- {profile['客户类型']}")
            report.append("=" * 60)
            report.append(f"  客户数量: {profile['客户数量']} 人 ({profile['占比']})")
            report.append(f"  优先级: P{profile['优先级']}")
            report.append(f"\n  RFM特征均值:")
            report.append(f"    R (最近购买天数): {profile['RFM特征均值']['R']:.2f} 天")
            report.append(f"    F (购买频率): {profile['RFM特征均值']['F']:.2f} 次")
            report.append(f"    M (消费金额): {profile['RFM特征均值']['M']:.2f} 元")
            report.append(f"\n  相对总体水平:")
            report.append(f"    R: {profile['相对总体水平']['R']}")
            report.append(f"    F: {profile['相对总体水平']['F']}")
            report.append(f"    M: {profile['相对总体水平']['M']}")
            report.append(f"\n  类型描述: {profile['类型描述']}")
            report.append(f"\n  推荐营销策略:")
            report.append(f"    {profile['营销策略']}")
        
        report.append("\n" + "=" * 60)
        report.append("客户类型说明:")
        report.append("=" * 60)
        for type_name, type_info in self.CUSTOMER_TYPES.items():
            report.append(f"\n【{type_name}】(P{type_info['priority']})")
            report.append(f"  特征: {type_info['description']}")
            report.append(f"  策略: {type_info['strategy']}")
        
        return "\n".join(report)
