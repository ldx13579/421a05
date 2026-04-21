# -*- coding: utf-8 -*-
"""
异常值检测器
负责异常值检测和剔除
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from src.config import PREPROCESSING_CONFIG


class OutlierDetector:
    """异常值检测器类"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化异常值检测器
        
        参数:
            config: 检测配置，覆盖默认配置
        """
        self.config = PREPROCESSING_CONFIG.copy()
        if config:
            self.config.update(config)
        
        self.outlier_stats: Dict[str, Any] = {}
    
    def detect_iqr(self, data: pd.Series, threshold: Optional[float] = None) -> pd.Series:
        """
        使用IQR方法检测异常值
        
        参数:
            data: 输入数据序列
            threshold: IQR倍数阈值，默认使用配置中的值
            
        返回:
            布尔序列，True表示异常值
        """
        threshold = threshold or self.config['outlier_threshold']
        
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        
        outliers = (data < lower_bound) | (data > upper_bound)
        
        return outliers
    
    def detect_zscore(self, data: pd.Series, threshold: Optional[float] = None) -> pd.Series:
        """
        使用Z-score方法检测异常值
        
        参数:
            data: 输入数据序列
            threshold: Z-score阈值，默认使用配置中的值
            
        返回:
            布尔序列，True表示异常值
        """
        threshold = threshold or self.config['outlier_threshold']
        
        mean = data.mean()
        std = data.std()
        
        if std == 0:
            return pd.Series([False] * len(data), index=data.index)
        
        z_scores = (data - mean) / std
        outliers = np.abs(z_scores) > threshold
        
        return outliers
    
    def detect_outliers(self, data: pd.DataFrame, 
                        columns: Optional[List[str]] = None,
                        method: Optional[str] = None) -> pd.DataFrame:
        """
        检测多列数据中的异常值
        
        参数:
            data: 输入数据
            columns: 需要检测的列名列表，为None则检测所有数值列
            method: 检测方法 ('iqr' 或 'zscore')，为None则使用配置中的方法
            
        返回:
            布尔DataFrame，True表示异常值
        """
        method = method or self.config['outlier_method']
        
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
        outliers_df = pd.DataFrame(index=data.index)
        
        for col in columns:
            if col in data.columns and pd.api.types.is_numeric_dtype(data[col]):
                if method == 'iqr':
                    outliers_df[col] = self.detect_iqr(data[col])
                elif method == 'zscore':
                    outliers_df[col] = self.detect_zscore(data[col])
                else:
                    raise ValueError(f"不支持的检测方法: {method}")
        
        return outliers_df
    
    def get_outlier_summary(self, outliers_df: pd.DataFrame) -> Dict[str, Any]:
        """
        生成异常值统计摘要
        
        参数:
            outliers_df: 异常值检测结果DataFrame
            
        返回:
            异常值统计信息字典
        """
        summary = {
            '总异常值数量': outliers_df.any(axis=1).sum(),
            '各列异常值统计': {},
            '异常值比例': {}
        }
        
        for col in outliers_df.columns:
            outlier_count = outliers_df[col].sum()
            total_count = len(outliers_df)
            summary['各列异常值统计'][col] = outlier_count
            summary['异常值比例'][col] = f"{outlier_count / total_count * 100:.2f}%"
        
        summary['总异常值比例'] = f"{summary['总异常值数量'] / len(outliers_df) * 100:.2f}%"
        
        return summary
    
    def remove_outliers(self, data: pd.DataFrame, 
                        columns: Optional[List[str]] = None,
                        method: Optional[str] = None,
                        remove_strategy: str = 'any') -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        移除异常值
        
        参数:
            data: 输入数据
            columns: 需要检测的列名列表
            method: 检测方法 ('iqr' 或 'zscore')
            remove_strategy: 移除策略
                - 'any': 任何列有异常值就移除
                - 'all': 所有列都有异常值才移除
            
        返回:
            (处理后的数据, 异常值统计信息)
        """
        outliers_df = self.detect_outliers(data, columns, method)
        
        if remove_strategy == 'any':
            outlier_mask = outliers_df.any(axis=1)
        elif remove_strategy == 'all':
            outlier_mask = outliers_df.all(axis=1)
        else:
            raise ValueError(f"不支持的移除策略: {remove_strategy}")
        
        cleaned_data = data[~outlier_mask].reset_index(drop=True)
        
        self.outlier_stats = self.get_outlier_summary(outliers_df)
        self.outlier_stats['移除策略'] = remove_strategy
        self.outlier_stats['原始行数'] = len(data)
        self.outlier_stats['移除后行数'] = len(cleaned_data)
        
        return cleaned_data, self.outlier_stats
    
    def cap_outliers(self, data: pd.DataFrame, 
                     columns: Optional[List[str]] = None,
                     method: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        盖帽法处理异常值（将异常值限制在边界值）
        
        参数:
            data: 输入数据
            columns: 需要处理的列名列表
            method: 检测方法 ('iqr' 或 'zscore')
            
        返回:
            (处理后的数据, 异常值统计信息)
        """
        method = method or self.config['outlier_method']
        threshold = self.config['outlier_threshold']
        
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
        cleaned_data = data.copy()
        capping_stats = {}
        
        for col in columns:
            if col in data.columns and pd.api.types.is_numeric_dtype(data[col]):
                if method == 'iqr':
                    Q1 = data[col].quantile(0.25)
                    Q3 = data[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - threshold * IQR
                    upper_bound = Q3 + threshold * IQR
                else:  # zscore
                    mean = data[col].mean()
                    std = data[col].std()
                    lower_bound = mean - threshold * std
                    upper_bound = mean + threshold * std
                
                outliers_lower = data[col] < lower_bound
                outliers_upper = data[col] > upper_bound
                
                cleaned_data.loc[outliers_lower, col] = lower_bound
                cleaned_data.loc[outliers_upper, col] = upper_bound
                
                capping_stats[col] = {
                    '下限异常值': outliers_lower.sum(),
                    '上限异常值': outliers_upper.sum(),
                    '下限': lower_bound,
                    '上限': upper_bound
                }
        
        outliers_df = self.detect_outliers(data, columns, method)
        self.outlier_stats = self.get_outlier_summary(outliers_df)
        self.outlier_stats['盖帽统计'] = capping_stats
        self.outlier_stats['处理方式'] = '盖帽法'
        
        return cleaned_data, self.outlier_stats
    
    def get_outlier_report(self) -> str:
        """
        生成异常值检测报告
        
        返回:
            异常值检测报告字符串
        """
        if not self.outlier_stats:
            return "未执行异常值检测操作"
        
        report = ["=" * 50, "异常值检测报告", "=" * 50]
        
        for key, value in self.outlier_stats.items():
            if isinstance(value, dict):
                report.append(f"\n{key}:")
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, dict):
                        report.append(f"  {sub_key}:")
                        for k, v in sub_value.items():
                            report.append(f"    {k}: {v}")
                    else:
                        report.append(f"  {sub_key}: {sub_value}")
            else:
                report.append(f"{key}: {value}")
        
        return "\n".join(report)
