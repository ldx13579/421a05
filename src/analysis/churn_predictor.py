# -*- coding: utf-8 -*-
"""
客户流失预测器
根据历史消费间隔估计客户流失风险，预测客户生命周期
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime, timedelta
import warnings
from src.config import MATPLOTLIB_AVAILABLE, safe_save_figure, FIGURES_DIR
import os


class ChurnPredictor:
    """客户流失预测器类"""
    
    CHURN_RISK_LEVELS = {
        '极低': {'threshold': 0.1, 'color': 'green', 'action': '保持联系'},
        '低': {'threshold': 0.25, 'color': 'yellowgreen', 'action': '温和激活'},
        '中': {'threshold': 0.5, 'color': 'orange', 'action': '积极挽留'},
        '高': {'threshold': 0.75, 'color': 'red', 'action': '紧急挽留'},
        '极高': {'threshold': 1.0, 'color': 'darkred', 'action': '深度分析'}
    }
    
    def __init__(self):
        """初始化客户流失预测器"""
        self.prediction_results: Dict[str, Any] = {}
        self.churn_stats: Dict[str, Any] = {}
    
    def calculate_purchase_intervals(self, data: pd.DataFrame,
                                      customer_id_col: str = 'CustomerID',
                                      date_col: str = 'LastPurchaseDate',
                                      purchase_amount_col: Optional[str] = 'TotalPurchaseAmount',
                                      frequency_col: Optional[str] = 'PurchaseFrequency') -> pd.DataFrame:
        """
        计算购买间隔统计
        
        参数:
            data: 客户数据，包含客户ID、购买日期、金额等
            customer_id_col: 客户ID列名
            date_col: 日期列名
            purchase_amount_col: 购买金额列名
            frequency_col: 购买频率列名
            
        返回:
            包含购买间隔统计的DataFrame
        """
        interval_stats = []
        
        for _, row in data.iterrows():
            customer_stats = {
                customer_id_col: row.get(customer_id_col, 'Unknown'),
                'R': row.get('R', np.nan),
                'F': row.get('F', row.get(frequency_col, 1)),
                'M': row.get('M', row.get(purchase_amount_col, 0)),
            }
            
            avg_interval = self._estimate_avg_interval(
                r=customer_stats['R'],
                f=customer_stats['F']
            )
            
            customer_stats['AvgPurchaseInterval'] = avg_interval
            customer_stats['DaysSinceLastPurchase'] = customer_stats['R']
            
            interval_stats.append(customer_stats)
        
        return pd.DataFrame(interval_stats)
    
    def _estimate_avg_interval(self, r: float, f: float) -> float:
        """
        估计平均购买间隔
        
        参数:
            r: 最近购买天数
            f: 购买频率
            
        返回:
            估计的平均购买间隔（天）
        """
        if pd.isna(r) or pd.isna(f):
            return np.nan
        
        if f <= 0:
            f = 1
        
        if r > 365:
            return max(r / 2, 30)
        
        estimated_interval = r / max(f / 10, 1)
        
        return max(min(estimated_interval, 365), 1)
    
    def calculate_churn_probability(self, interval_data: pd.DataFrame,
                                     customer_id_col: str = 'CustomerID',
                                     reference_days: int = 365) -> pd.DataFrame:
        """
        计算客户流失概率
        
        参数:
            interval_data: 包含购买间隔统计的数据
            customer_id_col: 客户ID列名
            reference_days: 参考天数（用于计算相对风险）
            
        返回:
            包含流失概率的DataFrame
        """
        results = []
        
        for _, row in interval_data.iterrows():
            r = row.get('DaysSinceLastPurchase', row.get('R', 0))
            avg_interval = row.get('AvgPurchaseInterval', 30)
            f = row.get('F', 1)
            m = row.get('M', 0)
            
            if pd.isna(r) or pd.isna(avg_interval):
                churn_prob = 0.5
            else:
                recency_factor = min(r / max(avg_interval * 3, 30), 1)
                
                frequency_factor = max(1 - min(f / 50, 1), 0.1)
                
                monetary_factor = max(1 - min(m / 5000, 1), 0.1)
                
                churn_prob = (
                    recency_factor * 0.5 +
                    frequency_factor * 0.25 +
                    monetary_factor * 0.25
                )
            
            churn_prob = max(0, min(1, churn_prob))
            
            risk_level = self._get_risk_level(churn_prob)
            
            expected_next_purchase = self._estimate_next_purchase(r, avg_interval, churn_prob)
            
            if churn_prob < 0.25:
                clv_stage = '活跃期'
            elif churn_prob < 0.5:
                clv_stage = '衰退期'
            elif churn_prob < 0.75:
                clv_stage = '休眠期'
            else:
                clv_stage = '流失期'
            
            result = {
                customer_id_col: row.get(customer_id_col, 'Unknown'),
                'DaysSinceLastPurchase': r,
                'AvgPurchaseInterval': avg_interval,
                'PurchaseFrequency': f,
                'MonetaryValue': m,
                'ChurnProbability': round(churn_prob, 4),
                'RiskLevel': risk_level,
                'CLV_Stage': clv_stage,
                'ExpectedNextPurchaseDays': expected_next_purchase,
                'RecommendedAction': self.CHURN_RISK_LEVELS[risk_level]['action']
            }
            
            results.append(result)
        
        results_df = pd.DataFrame(results)
        
        self.prediction_results = {
            '总客户数': len(results_df),
            '流失概率分布': {
                '极低': len(results_df[results_df['RiskLevel'] == '极低']),
                '低': len(results_df[results_df['RiskLevel'] == '低']),
                '中': len(results_df[results_df['RiskLevel'] == '中']),
                '高': len(results_df[results_df['RiskLevel'] == '高']),
                '极高': len(results_df[results_df['RiskLevel'] == '极高'])
            },
            '平均流失概率': float(results_df['ChurnProbability'].mean()),
            '详细数据': results_df
        }
        
        return results_df
    
    def _get_risk_level(self, churn_prob: float) -> str:
        """
        根据流失概率确定风险等级
        
        参数:
            churn_prob: 流失概率
            
        返回:
            风险等级名称
        """
        if churn_prob < 0.1:
            return '极低'
        elif churn_prob < 0.25:
            return '低'
        elif churn_prob < 0.5:
            return '中'
        elif churn_prob < 0.75:
            return '高'
        else:
            return '极高'
    
    def _estimate_next_purchase(self, r: float, avg_interval: float, churn_prob: float) -> Optional[int]:
        """
        估计下次购买时间
        
        参数:
            r: 距上次购买天数
            avg_interval: 平均购买间隔
            churn_prob: 流失概率
            
        返回:
            估计的下次购买天数（None表示可能流失）
        """
        if churn_prob > 0.8:
            return None
        
        if pd.isna(r) or pd.isna(avg_interval):
            return None
        
        days_since = r
        expected_in = max(0, int(avg_interval - days_since))
        
        if expected_in > 90:
            return None
        
        return expected_in
    
    def predict_customer_lifetime(self, interval_data: pd.DataFrame,
                                   customer_id_col: str = 'CustomerID',
                                   avg_customer_lifetime_months: int = 24) -> pd.DataFrame:
        """
        预测客户生命周期价值（简化版CLV）
        
        参数:
            interval_data: 包含购买间隔统计的数据
            customer_id_col: 客户ID列名
            avg_customer_lifetime_months: 平均客户生命周期（月）
            
        返回:
            包含CLV预测的DataFrame
        """
        results = []
        
        for _, row in interval_data.iterrows():
            f = row.get('F', 1)
            m = row.get('M', 0)
            r = row.get('R', 0)
            
            if pd.isna(f) or pd.isna(m) or pd.isna(r):
                clv = 0
                loyalty_score = 0
            else:
                avg_purchase_value = m / max(f, 1)
                
                purchase_frequency_per_year = min(f / max(r / 365, 0.5), 52)
                
                churn_prob = self.prediction_results.get('详细数据', pd.DataFrame())
                if isinstance(churn_prob, pd.DataFrame) and not churn_prob.empty:
                    customer_id = row.get(customer_id_col)
                    match = churn_prob[churn_prob[customer_id_col] == customer_id]
                    if not match.empty:
                        retention_rate = 1 - match['ChurnProbability'].iloc[0]
                    else:
                        retention_rate = 0.7
                else:
                    retention_rate = 0.7
                
                clv_months = avg_customer_lifetime_months * retention_rate
                
                clv = avg_purchase_value * purchase_frequency_per_year * (clv_months / 12)
                
                loyalty_score = (
                    min(f / 50, 1) * 0.4 +
                    min(m / 5000, 1) * 0.35 +
                    max(1 - min(r / 365, 1), 0) * 0.25
                ) * 100
            
            if loyalty_score >= 80:
                loyalty_tier = '钻石客户'
            elif loyalty_score >= 60:
                loyalty_tier = '黄金客户'
            elif loyalty_score >= 40:
                loyalty_tier = '白银客户'
            elif loyalty_score >= 20:
                loyalty_tier = '青铜客户'
            else:
                loyalty_tier = '新客户'
            
            result = {
                customer_id_col: row.get(customer_id_col, 'Unknown'),
                'CLV_Predicted': round(clv, 2),
                'LoyaltyScore': round(loyalty_score, 2),
                'LoyaltyTier': loyalty_tier,
                'AvgPurchaseValue': round(m / max(f, 1), 2),
                'PurchaseFreqPerYear': round(min(f / max(r / 365, 0.5), 52), 2)
            }
            
            results.append(result)
        
        return pd.DataFrame(results)
    
    def identify_high_value_customers(self, rfm_data: pd.DataFrame,
                                       churn_data: pd.DataFrame,
                                       clv_data: pd.DataFrame,
                                       customer_id_col: str = 'CustomerID') -> pd.DataFrame:
        """
        综合识别高价值客户
        
        参数:
            rfm_data: RFM特征数据
            churn_data: 流失预测数据
            clv_data: CLV预测数据
            customer_id_col: 客户ID列名
            
        返回:
            包含综合评分的高价值客户数据
        """
        merged = rfm_data.merge(churn_data, on=customer_id_col, how='left')
        merged = merged.merge(clv_data, on=customer_id_col, how='left')
        
        high_value_scores = []
        
        for _, row in merged.iterrows():
            r = row.get('R', 0)
            f = row.get('F', 0)
            m = row.get('M', 0)
            
            churn_prob = row.get('ChurnProbability', 0.5)
            clv = row.get('CLV_Predicted', 0)
            loyalty_score = row.get('LoyaltyScore', 50)
            
            rfm_score = (
                max(1 - min(r / 365, 1), 0) * 0.25 +
                min(f / 50, 1) * 0.35 +
                min(m / 5000, 1) * 0.4
            ) * 100
            
            value_score = (
                rfm_score * 0.4 +
                (1 - churn_prob) * 100 * 0.25 +
                min(clv / 10000, 1) * 100 * 0.2 +
                loyalty_score * 0.15
            )
            
            if value_score >= 75:
                value_category = '顶级高价值客户'
            elif value_score >= 55:
                value_category = '高价值客户'
            elif value_score >= 35:
                value_category = '中价值客户'
            elif value_score >= 20:
                value_category = '低价值客户'
            else:
                value_category = '流失风险客户'
            
            high_value_scores.append({
                customer_id_col: row.get(customer_id_col, 'Unknown'),
                'R': r,
                'F': f,
                'M': m,
                'ChurnProbability': churn_prob,
                'CLV_Predicted': clv,
                'LoyaltyScore': loyalty_score,
                'RFM_Score': round(rfm_score, 2),
                'ValueScore': round(value_score, 2),
                'ValueCategory': value_category
            })
        
        results_df = pd.DataFrame(high_value_scores)
        
        self.churn_stats = {
            '高价值客户统计': {
                '顶级高价值客户': len(results_df[results_df['ValueCategory'] == '顶级高价值客户']),
                '高价值客户': len(results_df[results_df['ValueCategory'] == '高价值客户']),
                '中价值客户': len(results_df[results_df['ValueCategory'] == '中价值客户']),
                '低价值客户': len(results_df[results_df['ValueCategory'] == '低价值客户']),
                '流失风险客户': len(results_df[results_df['ValueCategory'] == '流失风险客户'])
            },
            '详细数据': results_df
        }
        
        return results_df
    
    def plot_churn_distribution(self, churn_data: pd.DataFrame,
                                 save_path: Optional[str] = None) -> bool:
        """
        绘制流失风险分布图
        
        参数:
            churn_data: 流失预测数据
            save_path: 保存路径
            
        返回:
            是否成功
        """
        if not MATPLOTLIB_AVAILABLE:
            print("提示: Matplotlib不可用，跳过可视化")
            return False
        
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 12))
            
            risk_order = ['极低', '低', '中', '高', '极高']
            risk_counts = [
                len(churn_data[churn_data['RiskLevel'] == level]) 
                for level in risk_order
            ]
            
            ax1 = axes[0, 0]
            colors = ['green', 'yellowgreen', 'orange', 'red', 'darkred']
            bars = ax1.bar(risk_order, risk_counts, color=colors, alpha=0.7)
            ax1.set_xlabel('流失风险等级', fontsize=11)
            ax1.set_ylabel('客户数量', fontsize=11)
            ax1.set_title('流失风险等级分布', fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3, axis='y')
            
            for bar in bars:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}', ha='center', va='bottom')
            
            ax2 = axes[0, 1]
            ax2.hist(churn_data['ChurnProbability'].dropna(), bins=20, 
                    color='steelblue', alpha=0.7, edgecolor='black')
            ax2.set_xlabel('流失概率', fontsize=11)
            ax2.set_ylabel('客户数量', fontsize=11)
            ax2.set_title('流失概率分布直方图', fontsize=12, fontweight='bold')
            ax2.axvline(x=0.5, color='red', linestyle='--', label='50%阈值')
            ax2.legend()
            ax2.grid(True, alpha=0.3, axis='y')
            
            ax3 = axes[1, 0]
            stage_order = ['活跃期', '衰退期', '休眠期', '流失期']
            stage_counts = [
                len(churn_data[churn_data['CLV_Stage'] == stage]) 
                for stage in stage_order
            ]
            stage_colors = ['green', 'yellow', 'orange', 'red']
            wedges, texts, autotexts = ax3.pie(
                stage_counts, labels=stage_order, autopct='%1.1f%%',
                colors=stage_colors, startangle=90
            )
            ax3.set_title('客户生命周期阶段分布', fontsize=12, fontweight='bold')
            
            ax4 = axes[1, 1]
            scatter = ax4.scatter(
                churn_data['DaysSinceLastPurchase'],
                churn_data['ChurnProbability'],
                c=churn_data['PurchaseFrequency'],
                cmap='viridis', alpha=0.6, s=50
            )
            ax4.set_xlabel('距上次购买天数 (R)', fontsize=11)
            ax4.set_ylabel('流失概率', fontsize=11)
            ax4.set_title('R值与流失概率关系', fontsize=12, fontweight='bold')
            plt.colorbar(scatter, ax=ax4, label='购买频率')
            ax4.grid(True, alpha=0.3)
            
            plt.suptitle('客户流失风险分析', fontsize=14, fontweight='bold', y=1.02)
            plt.tight_layout()
            
            if save_path is None:
                save_path = os.path.join(FIGURES_DIR, 'churn_distribution.png')
            
            return safe_save_figure(save_path)
            
        except Exception as e:
            print(f"警告: 绘制流失分布图时出错: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def plot_value_distribution(self, value_data: pd.DataFrame,
                                 save_path: Optional[str] = None) -> bool:
        """
        绘制客户价值分布图
        
        参数:
            value_data: 价值评估数据
            save_path: 保存路径
            
        返回:
            是否成功
        """
        if not MATPLOTLIB_AVAILABLE:
            print("提示: Matplotlib不可用，跳过可视化")
            return False
        
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 12))
            
            value_order = ['顶级高价值客户', '高价值客户', '中价值客户', '低价值客户', '流失风险客户']
            value_counts = [
                len(value_data[value_data['ValueCategory'] == cat]) 
                for cat in value_order
            ]
            
            ax1 = axes[0, 0]
            colors = ['darkred', 'red', 'orange', 'yellow', 'gray']
            bars = ax1.bar(value_order, value_counts, color=colors, alpha=0.7)
            ax1.set_xlabel('客户价值等级', fontsize=11)
            ax1.set_ylabel('客户数量', fontsize=11)
            ax1.set_title('客户价值等级分布', fontsize=12, fontweight='bold')
            ax1.tick_params(axis='x', rotation=45)
            ax1.grid(True, alpha=0.3, axis='y')
            
            for bar in bars:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}', ha='center', va='bottom')
            
            ax2 = axes[0, 1]
            high_value = value_data[value_data['ValueCategory'].isin(['顶级高价值客户', '高价值客户'])]
            non_high_value = value_data[~value_data['ValueCategory'].isin(['顶级高价值客户', '高价值客户'])]
            
            ax2.scatter(
                high_value['F'], high_value['M'],
                c='red', alpha=0.7, s=80, label='高价值客户'
            )
            ax2.scatter(
                non_high_value['F'], non_high_value['M'],
                c='blue', alpha=0.5, s=30, label='其他客户'
            )
            ax2.set_xlabel('购买频率 (F)', fontsize=11)
            ax2.set_ylabel('消费金额 (M)', fontsize=11)
            ax2.set_title('高价值客户分布 (F vs M)', fontsize=12, fontweight='bold')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            ax3 = axes[1, 0]
            value_data_sorted = value_data.sort_values('ValueScore', ascending=False).head(20)
            colors = plt.cm.Reds(np.linspace(0.3, 1, len(value_data_sorted)))
            bars3 = ax3.barh(
                range(len(value_data_sorted)),
                value_data_sorted['ValueScore'],
                color=colors
            )
            ax3.set_yticks(range(len(value_data_sorted)))
            ax3.set_yticklabels([str(i) for i in value_data_sorted['CustomerID'].values])
            ax3.set_xlabel('综合价值评分', fontsize=11)
            ax3.set_ylabel('客户ID', fontsize=11)
            ax3.set_title('Top 20 高价值客户', fontsize=12, fontweight='bold')
            ax3.invert_yaxis()
            
            ax4 = axes[1, 1]
            scatter = ax4.scatter(
                value_data['ValueScore'],
                value_data['ChurnProbability'],
                c=value_data['CLV_Predicted'],
                cmap='RdYlGn_r', alpha=0.6, s=60
            )
            ax4.set_xlabel('综合价值评分', fontsize=11)
            ax4.set_ylabel('流失概率', fontsize=11)
            ax4.set_title('价值评分与流失概率关系', fontsize=12, fontweight='bold')
            plt.colorbar(scatter, ax=ax4, label='预测CLV')
            ax4.axhline(y=0.5, color='red', linestyle='--', alpha=0.5)
            ax4.axvline(x=55, color='green', linestyle='--', alpha=0.5)
            ax4.grid(True, alpha=0.3)
            
            plt.suptitle('客户价值分析', fontsize=14, fontweight='bold', y=1.02)
            plt.tight_layout()
            
            if save_path is None:
                save_path = os.path.join(FIGURES_DIR, 'value_distribution.png')
            
            return safe_save_figure(save_path)
            
        except Exception as e:
            print(f"警告: 绘制价值分布图时出错: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def get_churn_report(self) -> str:
        """
        生成流失预测报告
        
        返回:
            报告字符串
        """
        report = ["=" * 60, "客户流失预测与生命周期报告", "=" * 60]
        
        if self.prediction_results:
            report.append(f"\n总客户数: {self.prediction_results['总客户数']}")
            report.append(f"平均流失概率: {self.prediction_results['平均流失概率']:.2%}")
            
            report.append("\n流失风险等级分布:")
            for level, count in self.prediction_results['流失概率分布'].items():
                total = self.prediction_results['总客户数']
                percentage = count / total * 100 if total > 0 else 0
                action = self.CHURN_RISK_LEVELS[level]['action']
                report.append(f"  {level}: {count} 人 ({percentage:.1f}%) - 建议: {action}")
        
        if self.churn_stats and '高价值客户统计' in self.churn_stats:
            report.append("\n" + "-" * 40)
            report.append("客户价值等级分布:")
            for category, count in self.churn_stats['高价值客户统计'].items():
                total = self.prediction_results.get('总客户数', 1)
                percentage = count / total * 100 if total > 0 else 0
                report.append(f"  {category}: {count} 人 ({percentage:.1f}%)")
        
        report.append("\n" + "=" * 60)
        report.append("流失风险等级说明:")
        report.append("=" * 60)
        for level, info in self.CHURN_RISK_LEVELS.items():
            report.append(f"\n【{level}】(流失概率 < {info['threshold']*100:.0f}%)")
            report.append(f"  建议动作: {info['action']}")
        
        return "\n".join(report)
