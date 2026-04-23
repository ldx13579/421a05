# -*- coding: utf-8 -*-
"""
RFM模型计算器
负责计算RFM特征值
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, Dict, Any, Tuple
from src.config import RFM_CONFIG


class RFMCalculator:
    """RFM模型计算器类"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化RFM计算器
        
        参数:
            config: RFM配置，覆盖默认配置
        """
        self.config = RFM_CONFIG.copy()
        if config:
            self.config.update(config)
        
        self.rfm_data: Optional[pd.DataFrame] = None
        self.rfm_stats: Dict[str, Any] = {}
    
    def calculate_r(self, data: pd.DataFrame, 
                     customer_id_col: str = 'CustomerID',
                     date_col: str = 'LastPurchaseDate',
                     reference_date: Optional[datetime] = None) -> pd.DataFrame:
        """
        计算R (Recency) - 最近一次购买距参考日期的天数
        
        参数:
            data: 输入数据
            customer_id_col: 客户ID列名
            date_col: 购买日期列名
            reference_date: 参考日期，默认为数据中的最大日期或配置中的日期
            
        返回:
            包含R值的DataFrame
        """
        if reference_date is None:
            reference_date = self.config.get('reference_date')
        
        if reference_date is None:
            reference_date = pd.to_datetime(data[date_col]).max()
        
        data_copy = data.copy()
        data_copy[date_col] = pd.to_datetime(data_copy[date_col])
        
        last_purchase = data_copy.groupby(customer_id_col)[date_col].max().reset_index()
        last_purchase.columns = [customer_id_col, 'LastPurchaseDate']
        
        last_purchase['R'] = (reference_date - last_purchase['LastPurchaseDate']).dt.days
        
        return last_purchase[[customer_id_col, 'R']]
    
    def calculate_f(self, data: pd.DataFrame,
                    customer_id_col: str = 'CustomerID',
                    frequency_col: Optional[str] = None) -> pd.DataFrame:
        """
        计算F (Frequency) - 购买频率
        
        参数:
            data: 输入数据
            customer_id_col: 客户ID列名
            frequency_col: 如果已有购买频率列，直接使用该列；否则统计购买次数
            
        返回:
            包含F值的DataFrame
        """
        if frequency_col and frequency_col in data.columns:
            result = data[[customer_id_col, frequency_col]].copy()
            result.columns = [customer_id_col, 'F']
            return result
        
        frequency = data.groupby(customer_id_col).size().reset_index()
        frequency.columns = [customer_id_col, 'F']
        
        return frequency
    
    def calculate_m(self, data: pd.DataFrame,
                    customer_id_col: str = 'CustomerID',
                    amount_col: str = 'TotalPurchaseAmount') -> pd.DataFrame:
        """
        计算M (Monetary) - 购买总金额
        
        参数:
            data: 输入数据
            customer_id_col: 客户ID列名
            amount_col: 购买金额列名
            
        返回:
            包含M值的DataFrame
        """
        monetary = data.groupby(customer_id_col)[amount_col].sum().reset_index()
        monetary.columns = [customer_id_col, 'M']
        
        return monetary
    
    def calculate_rfm(self, data: pd.DataFrame,
                      customer_id_col: str = 'CustomerID',
                      date_col: str = 'LastPurchaseDate',
                      frequency_col: Optional[str] = 'PurchaseFrequency',
                      amount_col: str = 'TotalPurchaseAmount',
                      reference_date: Optional[datetime] = None) -> pd.DataFrame:
        """
        计算完整的RFM特征
        
        参数:
            data: 输入数据
            customer_id_col: 客户ID列名
            date_col: 购买日期列名
            frequency_col: 购买频率列名（可选）
            amount_col: 购买金额列名
            reference_date: 参考日期
            
        返回:
            包含RFM特征的DataFrame
        """
        r_data = self.calculate_r(data, customer_id_col, date_col, reference_date)
        f_data = self.calculate_f(data, customer_id_col, frequency_col)
        m_data = self.calculate_m(data, customer_id_col, amount_col)
        
        rfm_data = r_data.merge(f_data, on=customer_id_col, how='inner')
        rfm_data = rfm_data.merge(m_data, on=customer_id_col, how='inner')
        
        self.rfm_data = rfm_data
        
        self.rfm_stats = {
            'R': {
                'min': float(rfm_data['R'].min()),
                'max': float(rfm_data['R'].max()),
                'mean': float(rfm_data['R'].mean()),
                'median': float(rfm_data['R'].median())
            },
            'F': {
                'min': float(rfm_data['F'].min()),
                'max': float(rfm_data['F'].max()),
                'mean': float(rfm_data['F'].mean()),
                'median': float(rfm_data['F'].median())
            },
            'M': {
                'min': float(rfm_data['M'].min()),
                'max': float(rfm_data['M'].max()),
                'mean': float(rfm_data['M'].mean()),
                'median': float(rfm_data['M'].median())
            }
        }
        
        return rfm_data
    
    def get_rfm_features(self) -> pd.DataFrame:
        """
        获取RFM特征数据（仅数值列）
        
        返回:
            仅包含R、F、M三列的DataFrame
        """
        if self.rfm_data is None:
            raise ValueError("RFM数据尚未计算，请先调用calculate_rfm方法")
        
        return self.rfm_data[['R', 'F', 'M']]
    
    def get_rfm_report(self) -> str:
        """
        生成RFM计算报告
        
        返回:
            RFM计算报告字符串
        """
        if not self.rfm_stats:
            return "RFM数据尚未计算"
        
        report = ["=" * 50, "RFM特征统计报告", "=" * 50]
        
        for feature, stats in self.rfm_stats.items():
            report.append(f"\n{feature} ({self._get_feature_description(feature)}):")
            report.append(f"  最小值: {stats['min']:.2f}")
            report.append(f"  最大值: {stats['max']:.2f}")
            report.append(f"  平均值: {stats['mean']:.2f}")
            report.append(f"  中位数: {stats['median']:.2f}")
        
        return "\n".join(report)
    
    def _get_feature_description(self, feature: str) -> str:
        """
        获取特征描述
        
        参数:
            feature: 特征名称 ('R', 'F', 'M')
            
        返回:
            特征描述
        """
        descriptions = {
            'R': 'Recency - 最近购买天数',
            'F': 'Frequency - 购买频率',
            'M': 'Monetary - 购买总金额'
        }
        return descriptions.get(feature, feature)
