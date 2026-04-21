# -*- coding: utf-8 -*-
"""
数据清洗器
负责数据清洗、缺失值处理、重复数据去除
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from src.config import PREPROCESSING_CONFIG


class DataCleaner:
    """数据清洗器类"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化数据清洗器
        
        参数:
            config: 清洗配置，覆盖默认配置
        """
        self.config = PREPROCESSING_CONFIG.copy()
        if config:
            self.config.update(config)
        
        self.cleaning_stats: Dict[str, Any] = {}
    
    def remove_duplicates(self, data: pd.DataFrame, subset: Optional[List[str]] = None) -> Tuple[pd.DataFrame, int]:
        """
        去除重复数据
        
        参数:
            data: 输入数据
            subset: 用于判断重复的列名列表，为None则使用所有列
            
        返回:
            (去重后的数据, 去除的重复行数)
        """
        initial_count = len(data)
        cleaned_data = data.drop_duplicates(subset=subset, keep='first').reset_index(drop=True)
        removed_count = initial_count - len(cleaned_data)
        
        self.cleaning_stats['重复行去除数'] = removed_count
        
        return cleaned_data, removed_count
    
    def handle_missing_values(self, data: pd.DataFrame, method: Optional[str] = None, 
                               columns: Optional[List[str]] = None) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """
        处理缺失值
        
        参数:
            data: 输入数据
            method: 处理方法 ('drop', 'mean', 'median', 'mode')，为None则使用配置中的方法
            columns: 需要处理的列，为None则处理所有列
            
        返回:
            (处理后的数据, 各列缺失值处理统计)
        """
        method = method or self.config['missing_values_method']
        columns = columns or data.columns.tolist()
        
        missing_stats = data[columns].isnull().sum().to_dict()
        total_missing = sum(missing_stats.values())
        
        cleaned_data = data.copy()
        
        if method == 'drop':
            cleaned_data = cleaned_data.dropna(subset=columns).reset_index(drop=True)
        elif method in ['mean', 'median', 'mode']:
            for col in columns:
                if cleaned_data[col].isnull().any():
                    if pd.api.types.is_numeric_dtype(cleaned_data[col]):
                        if method == 'mean':
                            fill_value = cleaned_data[col].mean()
                        elif method == 'median':
                            fill_value = cleaned_data[col].median()
                        else:  # mode
                            fill_value = cleaned_data[col].mode()[0] if not cleaned_data[col].mode().empty else 0
                    else:
                        fill_value = cleaned_data[col].mode()[0] if not cleaned_data[col].mode().empty else ''
                    
                    cleaned_data[col] = cleaned_data[col].fillna(fill_value)
        
        self.cleaning_stats['缺失值处理'] = {
            '方法': method,
            '总缺失数': total_missing,
            '各列缺失统计': missing_stats
        }
        
        return cleaned_data, missing_stats
    
    def convert_data_types(self, data: pd.DataFrame, 
                           type_mappings: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        """
        转换数据类型
        
        参数:
            data: 输入数据
            type_mappings: 列名到目标类型的映射字典，例如 {'PurchaseAmount': 'float64'}
            
        返回:
            转换后的数据
        """
        if type_mappings is None:
            type_mappings = {}
        
        cleaned_data = data.copy()
        
        for col, target_type in type_mappings.items():
            if col in cleaned_data.columns:
                try:
                    if target_type == 'datetime':
                        cleaned_data[col] = pd.to_datetime(cleaned_data[col], errors='coerce')
                    else:
                        cleaned_data[col] = cleaned_data[col].astype(target_type)
                except (ValueError, TypeError) as e:
                    print(f"警告: 列 {col} 转换为 {target_type} 失败: {e}")
        
        return cleaned_data
    
    def filter_invalid_values(self, data: pd.DataFrame, 
                               value_ranges: Optional[Dict[str, Tuple[Any, Any]]] = None,
                               valid_values: Optional[Dict[str, List[Any]]] = None) -> Tuple[pd.DataFrame, int]:
        """
        过滤无效值
        
        参数:
            data: 输入数据
            value_ranges: 数值范围字典，例如 {'PurchaseFrequency': (1, None)}
            valid_values: 有效值列表字典，例如 {'Status': ['Active', 'Inactive']}
            
        返回:
            (过滤后的数据, 移除的无效值行数)
        """
        cleaned_data = data.copy()
        initial_count = len(cleaned_data)
        
        if value_ranges:
            for col, (min_val, max_val) in value_ranges.items():
                if col in cleaned_data.columns:
                    if min_val is not None:
                        cleaned_data = cleaned_data[cleaned_data[col] >= min_val]
                    if max_val is not None:
                        cleaned_data = cleaned_data[cleaned_data[col] <= max_val]
        
        if valid_values:
            for col, vals in valid_values.items():
                if col in cleaned_data.columns:
                    cleaned_data = cleaned_data[cleaned_data[col].isin(vals)]
        
        removed_count = initial_count - len(cleaned_data)
        cleaned_data = cleaned_data.reset_index(drop=True)
        
        self.cleaning_stats['无效值移除数'] = removed_count
        
        return cleaned_data, removed_count
    
    def clean(self, data: pd.DataFrame, 
              remove_duplicates: bool = True,
              handle_missing: bool = True,
              convert_types: bool = True,
              type_mappings: Optional[Dict[str, str]] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        执行完整的数据清洗流程
        
        参数:
            data: 输入数据
            remove_duplicates: 是否去除重复值
            handle_missing: 是否处理缺失值
            convert_types: 是否转换数据类型
            type_mappings: 数据类型映射
            
        返回:
            (清洗后的数据, 清洗统计信息)
        """
        self.cleaning_stats = {}
        cleaned_data = data.copy()
        
        if remove_duplicates:
            cleaned_data, dup_removed = self.remove_duplicates(cleaned_data)
        
        if handle_missing:
            cleaned_data, missing_stats = self.handle_missing_values(cleaned_data)
        
        if convert_types and type_mappings:
            cleaned_data = self.convert_data_types(cleaned_data, type_mappings)
        
        self.cleaning_stats['原始行数'] = len(data)
        self.cleaning_stats['清洗后行数'] = len(cleaned_data)
        self.cleaning_stats['总行数变化'] = len(data) - len(cleaned_data)
        
        return cleaned_data, self.cleaning_stats
    
    def get_cleaning_report(self) -> str:
        """
        生成数据清洗报告
        
        返回:
            清洗报告字符串
        """
        if not self.cleaning_stats:
            return "未执行数据清洗操作"
        
        report = ["=" * 50, "数据清洗报告", "=" * 50]
        
        for key, value in self.cleaning_stats.items():
            if isinstance(value, dict):
                report.append(f"\n{key}:")
                for sub_key, sub_value in value.items():
                    report.append(f"  {sub_key}: {sub_value}")
            else:
                report.append(f"{key}: {value}")
        
        return "\n".join(report)
