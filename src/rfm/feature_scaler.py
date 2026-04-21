# -*- coding: utf-8 -*-
"""
特征标准化器
负责特征的标准化和归一化处理
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler


class FeatureScaler:
    """特征标准化器类"""
    
    def __init__(self):
        """初始化特征标准化器"""
        self.scalers: Dict[str, Any] = {}
        self.scaling_stats: Dict[str, Any] = {}
    
    def standardize(self, data: pd.DataFrame,
                    columns: Optional[List[str]] = None,
                    fit: bool = True) -> Tuple[pd.DataFrame, StandardScaler]:
        """
        Z-score标准化（均值为0，标准差为1）
        
        参数:
            data: 输入数据
            columns: 需要标准化的列名列表，为None则使用所有数值列
            fit: 是否拟合新的scaler，False则使用已有的
            
        返回:
            (标准化后的数据, StandardScaler对象)
        """
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
        scaler_key = 'standard_' + '_'.join(sorted(columns))
        
        if fit or scaler_key not in self.scalers:
            scaler = StandardScaler()
            scaled_values = scaler.fit_transform(data[columns])
            self.scalers[scaler_key] = scaler
        else:
            scaler = self.scalers[scaler_key]
            scaled_values = scaler.transform(data[columns])
        
        scaled_data = data.copy()
        scaled_data[columns] = scaled_values
        
        self.scaling_stats[scaler_key] = {
            '方法': 'Z-score标准化',
            '处理列': columns,
            '均值': scaler.mean_.tolist() if hasattr(scaler, 'mean_') else None,
            '标准差': scaler.scale_.tolist() if hasattr(scaler, 'scale_') else None
        }
        
        return scaled_data, scaler
    
    def normalize(self, data: pd.DataFrame,
                  columns: Optional[List[str]] = None,
                  feature_range: Tuple[float, float] = (0, 1),
                  fit: bool = True) -> Tuple[pd.DataFrame, MinMaxScaler]:
        """
        Min-Max归一化（缩放到指定范围，默认[0,1]）
        
        参数:
            data: 输入数据
            columns: 需要归一化的列名列表
            feature_range: 目标范围，默认(0, 1)
            fit: 是否拟合新的scaler
            
        返回:
            (归一化后的数据, MinMaxScaler对象)
        """
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
        scaler_key = f'minmax_{feature_range[0]}_{feature_range[1]}_' + '_'.join(sorted(columns))
        
        if fit or scaler_key not in self.scalers:
            scaler = MinMaxScaler(feature_range=feature_range)
            scaled_values = scaler.fit_transform(data[columns])
            self.scalers[scaler_key] = scaler
        else:
            scaler = self.scalers[scaler_key]
            scaled_values = scaler.transform(data[columns])
        
        scaled_data = data.copy()
        scaled_data[columns] = scaled_values
        
        self.scaling_stats[scaler_key] = {
            '方法': 'Min-Max归一化',
            '处理列': columns,
            '目标范围': feature_range,
            '最小值': scaler.data_min_.tolist() if hasattr(scaler, 'data_min_') else None,
            '最大值': scaler.data_max_.tolist() if hasattr(scaler, 'data_max_') else None
        }
        
        return scaled_data, scaler
    
    def robust_scale(self, data: pd.DataFrame,
                     columns: Optional[List[str]] = None,
                     fit: bool = True) -> Tuple[pd.DataFrame, RobustScaler]:
        """
        鲁棒标准化（使用中位数和四分位数，对异常值不敏感）
        
        参数:
            data: 输入数据
            columns: 需要标准化的列名列表
            fit: 是否拟合新的scaler
            
        返回:
            (标准化后的数据, RobustScaler对象)
        """
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
        scaler_key = 'robust_' + '_'.join(sorted(columns))
        
        if fit or scaler_key not in self.scalers:
            scaler = RobustScaler()
            scaled_values = scaler.fit_transform(data[columns])
            self.scalers[scaler_key] = scaler
        else:
            scaler = self.scalers[scaler_key]
            scaled_values = scaler.transform(data[columns])
        
        scaled_data = data.copy()
        scaled_data[columns] = scaled_values
        
        self.scaling_stats[scaler_key] = {
            '方法': '鲁棒标准化',
            '处理列': columns,
            '中位数': scaler.center_.tolist() if hasattr(scaler, 'center_') else None,
            '四分位距': scaler.scale_.tolist() if hasattr(scaler, 'scale_') else None
        }
        
        return scaled_data, scaler
    
    def inverse_transform(self, scaled_data: pd.DataFrame,
                          scaler_key: str,
                          columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        逆转换：将标准化后的数据转换回原始尺度
        
        参数:
            scaled_data: 标准化后的数据
            scaler_key: 存储的scaler的键
            columns: 需要逆转换的列名列表
            
        返回:
            逆转换后的数据
        """
        if scaler_key not in self.scalers:
            raise ValueError(f"未找到scaler: {scaler_key}")
        
        scaler = self.scalers[scaler_key]
        
        if columns is None:
            columns = scaled_data.select_dtypes(include=[np.number]).columns.tolist()
        
        original_values = scaler.inverse_transform(scaled_data[columns])
        
        original_data = scaled_data.copy()
        original_data[columns] = original_values
        
        return original_data
    
    def build_weighted_features(self, data: pd.DataFrame,
                                 weights: Dict[str, float],
                                 columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        构建加权特征向量
        
        参数:
            data: 输入数据（已标准化）
            weights: 特征权重字典，例如 {'R': 0.3, 'F': 0.4, 'M': 0.3}
            columns: 需要加权的列名列表
            
        返回:
            加权后的特征DataFrame
        """
        if columns is None:
            columns = list(weights.keys())
        
        weighted_data = data.copy()
        
        for col in columns:
            if col in weights and col in weighted_data.columns:
                weighted_data[f'{col}_weighted'] = weighted_data[col] * weights[col]
        
        weighted_cols = [f'{col}_weighted' for col in columns if col in weights]
        weighted_data['Weighted_Score'] = weighted_data[weighted_cols].sum(axis=1)
        
        return weighted_data
    
    def get_scaling_report(self) -> str:
        """
        生成特征缩放报告
        
        返回:
            特征缩放报告字符串
        """
        if not self.scaling_stats:
            return "未执行特征缩放操作"
        
        report = ["=" * 50, "特征缩放报告", "=" * 50]
        
        for key, stats in self.scaling_stats.items():
            report.append(f"\n--- {stats.get('方法', '未知方法')} ---")
            for sub_key, sub_value in stats.items():
                report.append(f"  {sub_key}: {sub_value}")
        
        return "\n".join(report)
