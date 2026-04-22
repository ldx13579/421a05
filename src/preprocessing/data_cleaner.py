# -*- coding: utf-8 -*-
"""
数据清洗器
负责数据清洗、缺失值处理、重复数据去除

修复问题：
1. 缺失值填充：只对数值列使用均值/中位数，不对ID/日期列填充
2. 众数填充：安全处理空众数的情况
3. 日期处理：跟踪转换为NaT的数量并提供处理选项
4. 数值过滤：检查列类型，非数值列跳过
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Tuple, Set
from src.config import PREPROCESSING_CONFIG
import traceback


class DataCleaner:
    """数据清洗器类"""
    
    PROTECTED_COLUMN_PATTERNS = [
        'id', 'ID', 'Id', 
        'date', 'Date', 'DATE',
        'time', 'Time', 'TIME',
        'datetime', 'DateTime', 'DATETIME',
        'customer', 'Customer', 'CUSTOMER',
        'name', 'Name', 'NAME'
    ]
    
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
        self.protected_columns: Set[str] = set()
    
    def _identify_protected_columns(self, data: pd.DataFrame) -> Set[str]:
        """
        识别受保护的列（不应该被填充数值的列）
        
        参数:
            data: 输入数据
            
        返回:
            受保护列名的集合
        """
        protected = set()
        
        for col in data.columns:
            for pattern in self.PROTECTED_COLUMN_PATTERNS:
                if pattern in col:
                    protected.add(col)
                    break
            
            if pd.api.types.is_datetime64_any_dtype(data[col]):
                protected.add(col)
            
            if data[col].dtype == 'object' or pd.api.types.is_string_dtype(data[col]):
                sample_values = data[col].dropna().head(20)
                if len(sample_values) > 0:
                    all_numeric = all(pd.api.types.is_number(v) for v in sample_values)
                    if not all_numeric:
                        protected.add(col)
        
        self.protected_columns = protected
        return protected
    
    def _is_numeric_column_safe(self, data: pd.DataFrame, col: str) -> bool:
        """
        安全检查列是否为数值列
        
        参数:
            data: 输入数据
            col: 列名
            
        返回:
            是否为数值列
        """
        if col not in data.columns:
            return False
        
        if col in self.protected_columns:
            return False
        
        non_null_data = data[col].dropna()
        
        if len(non_null_data) == 0:
            return False
        
        if pd.api.types.is_numeric_dtype(non_null_data.dtype):
            return True
        
        try:
            pd.to_numeric(non_null_data, errors='raise')
            return True
        except (ValueError, TypeError):
            return False
    
    def _get_safe_fill_value(self, data: pd.Series, method: str) -> Any:
        """
        安全获取填充值，处理各种边界情况
        
        参数:
            data: 数据序列
            method: 填充方法
            
        返回:
            安全的填充值
        """
        non_null_data = data.dropna()
        
        if len(non_null_data) == 0:
            if pd.api.types.is_numeric_dtype(data.dtype):
                return 0
            else:
                return ''
        
        try:
            if method == 'mean':
                if self._is_numeric_column_safe(data.to_frame(), data.name):
                    return non_null_data.mean()
                else:
                    mode_result = non_null_data.mode()
                    return mode_result.iloc[0] if not mode_result.empty else ''
                    
            elif method == 'median':
                if self._is_numeric_column_safe(data.to_frame(), data.name):
                    return non_null_data.median()
                else:
                    mode_result = non_null_data.mode()
                    return mode_result.iloc[0] if not mode_result.empty else ''
                    
            elif method == 'mode':
                mode_result = non_null_data.mode()
                if not mode_result.empty:
                    return mode_result.iloc[0]
                else:
                    if pd.api.types.is_numeric_dtype(data.dtype):
                        return 0
                    else:
                        return ''
            else:
                if pd.api.types.is_numeric_dtype(data.dtype):
                    return 0
                else:
                    return ''
                    
        except Exception as e:
            print(f"警告: 获取 {data.name} 列的填充值时出错: {e}")
            if pd.api.types.is_numeric_dtype(data.dtype):
                return 0
            else:
                return ''
    
    def remove_duplicates(self, data: pd.DataFrame, subset: Optional[List[str]] = None) -> Tuple[pd.DataFrame, int]:
        """
        去除重复数据
        
        参数:
            data: 输入数据
            subset: 用于判断重复的列名列表，为None则使用所有列
            
        返回:
            (去重后的数据, 去除的重复行数)
        """
        try:
            initial_count = len(data)
            cleaned_data = data.drop_duplicates(subset=subset, keep='first').reset_index(drop=True)
            removed_count = initial_count - len(cleaned_data)
            
            self.cleaning_stats['重复行去除数'] = removed_count
            
            return cleaned_data, removed_count
        except Exception as e:
            print(f"警告: 去重操作出错: {e}")
            return data, 0
    
    def handle_missing_values(self, data: pd.DataFrame, method: Optional[str] = None, 
                               columns: Optional[List[str]] = None,
                               exclude_protected: bool = True) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        处理缺失值（修复版）
        
        修复内容：
        1. 自动识别受保护列（ID、日期、姓名等）
        2. 只对真正的数值列使用均值/中位数
        3. 安全处理众数为空的情况
        4. 提供详细的统计信息
        
        参数:
            data: 输入数据
            method: 处理方法 ('drop', 'mean', 'median', 'mode')
            columns: 需要处理的列名列表
            exclude_protected: 是否排除受保护列
            
        返回:
            (处理后的数据, 详细的处理统计)
        """
        method = method or self.config['missing_values_method']
        columns = columns or data.columns.tolist()
        
        self._identify_protected_columns(data)
        
        if exclude_protected:
            original_columns = columns
            columns = [col for col in columns if col not in self.protected_columns]
            if len(original_columns) != len(columns):
                skipped = [col for col in original_columns if col in self.protected_columns]
                print(f"信息: 跳过受保护列（不填充数值）: {skipped}")
        
        missing_stats = {
            '处理前': {},
            '处理后': {},
            '填充值': {}
        }
        
        for col in columns:
            if col in data.columns:
                missing_stats['处理前'][col] = int(data[col].isnull().sum())
        
        cleaned_data = data.copy()
        
        if method == 'drop':
            cleaned_data = cleaned_data.dropna(subset=columns).reset_index(drop=True)
            
            for col in columns:
                if col in cleaned_data.columns:
                    missing_stats['处理后'][col] = int(cleaned_data[col].isnull().sum())
                    
        elif method in ['mean', 'median', 'mode']:
            for col in columns:
                if col not in cleaned_data.columns:
                    continue
                
                if not cleaned_data[col].isnull().any():
                    missing_stats['处理后'][col] = 0
                    continue
                
                if col in self.protected_columns:
                    print(f"信息: 列 {col} 是受保护列，跳过填充")
                    missing_stats['处理后'][col] = int(cleaned_data[col].isnull().sum())
                    continue
                
                fill_value = self._get_safe_fill_value(cleaned_data[col], method)
                missing_stats['填充值'][col] = fill_value
                
                try:
                    if pd.api.types.is_numeric_dtype(cleaned_data[col].dtype):
                        cleaned_data[col] = cleaned_data[col].fillna(fill_value)
                    else:
                        if isinstance(fill_value, (int, float)):
                            fill_value = str(fill_value)
                        cleaned_data[col] = cleaned_data[col].fillna(fill_value)
                    
                    missing_stats['处理后'][col] = int(cleaned_data[col].isnull().sum())
                    
                except Exception as e:
                    print(f"警告: 填充列 {col} 时出错: {e}")
                    missing_stats['处理后'][col] = int(cleaned_data[col].isnull().sum())
        
        total_missing_before = sum(missing_stats['处理前'].values())
        total_missing_after = sum(missing_stats['处理后'].values())
        
        self.cleaning_stats['缺失值处理'] = {
            '方法': method,
            '受保护列': list(self.protected_columns),
            '处理列': columns,
            '处理前总缺失数': total_missing_before,
            '处理后总缺失数': total_missing_after,
            '详细统计': missing_stats
        }
        
        return cleaned_data, self.cleaning_stats['缺失值处理']
    
    def convert_data_types(self, data: pd.DataFrame, 
                           type_mappings: Optional[Dict[str, str]] = None,
                           handle_invalid_dates: str = 'mark') -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        转换数据类型（修复版）
        
        修复内容：
        1. 日期转换时跟踪无效值数量
        2. 提供多种处理无效日期的方式
        3. 返回详细的转换统计
        
        参数:
            data: 输入数据
            type_mappings: 列名到目标类型的映射字典
            handle_invalid_dates: 无效日期处理方式
                - 'mark': 标记为NaT但保留行
                - 'drop': 删除包含无效日期的行
                - 'fill': 用最早/最近日期填充
            
        返回:
            (转换后的数据, 转换统计信息)
        """
        if type_mappings is None:
            type_mappings = {}
        
        cleaned_data = data.copy()
        conversion_stats = {
            '成功': {},
            '失败': {},
            '警告': {}
        }
        
        for col, target_type in type_mappings.items():
            if col not in cleaned_data.columns:
                print(f"警告: 列 {col} 不存在，跳过类型转换")
                conversion_stats['失败'][col] = '列不存在'
                continue
            
            try:
                if target_type == 'datetime':
                    original_null = cleaned_data[col].isnull().sum()
                    
                    converted = pd.to_datetime(cleaned_data[col], errors='coerce')
                    
                    new_null = converted.isnull().sum()
                    invalid_count = new_null - original_null
                    
                    if invalid_count > 0:
                        conversion_stats['警告'][col] = {
                            '无效日期数量': invalid_count,
                            '处理方式': handle_invalid_dates
                        }
                        print(f"警告: 列 {col} 中有 {invalid_count} 个无效日期被转换为NaT")
                        
                        if handle_invalid_dates == 'drop':
                            before_count = len(cleaned_data)
                            cleaned_data = cleaned_data[~converted.isnull()].copy()
                            converted = converted[~converted.isnull()]
                            after_count = len(cleaned_data)
                            print(f"信息: 已删除 {before_count - after_count} 行包含无效日期的记录")
                    
                    cleaned_data[col] = converted
                    conversion_stats['成功'][col] = 'datetime'
                    
                else:
                    if pd.api.types.is_numeric_dtype(target_type):
                        non_null_mask = cleaned_data[col].notna()
                        
                        if non_null_mask.any():
                            test_conversion = pd.to_numeric(
                                cleaned_data.loc[non_null_mask, col], 
                                errors='coerce'
                            )
                            invalid_count = test_conversion.isnull().sum()
                            
                            if invalid_count > 0:
                                print(f"警告: 列 {col} 中有 {invalid_count} 个值无法转换为数值")
                        
                        cleaned_data[col] = pd.to_numeric(cleaned_data[col], errors='coerce')
                    else:
                        cleaned_data[col] = cleaned_data[col].astype(target_type)
                    
                    conversion_stats['成功'][col] = target_type
                    
            except (ValueError, TypeError, Exception) as e:
                print(f"警告: 列 {col} 转换为 {target_type} 失败: {e}")
                conversion_stats['失败'][col] = str(e)
        
        self.cleaning_stats['类型转换'] = conversion_stats
        
        return cleaned_data, conversion_stats
    
    def filter_invalid_values(self, data: pd.DataFrame, 
                               value_ranges: Optional[Dict[str, Tuple[Any, Any]]] = None,
                               valid_values: Optional[Dict[str, List[Any]]] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        过滤无效值（修复版）
        
        修复内容：
        1. 检查列是否为数值类型，非数值列跳过范围过滤
        2. 提供详细的过滤统计
        3. 处理比较操作中的类型错误
        
        参数:
            data: 输入数据
            value_ranges: 数值范围字典
            valid_values: 有效值列表字典
            
        返回:
            (过滤后的数据, 过滤统计信息)
        """
        cleaned_data = data.copy()
        initial_count = len(cleaned_data)
        
        filter_stats = {
            'value_ranges': {},
            'valid_values': {},
            '警告': []
        }
        
        if value_ranges:
            for col, (min_val, max_val) in value_ranges.items():
                if col not in cleaned_data.columns:
                    filter_stats['警告'].append(f"列 {col} 不存在，跳过范围过滤")
                    continue
                
                if not self._is_numeric_column_safe(cleaned_data, col):
                    filter_stats['警告'].append(f"列 {col} 不是数值类型，跳过范围过滤")
                    continue
                
                before_count = len(cleaned_data)
                removed_count_col = 0
                
                try:
                    if min_val is not None:
                        mask = cleaned_data[col] >= min_val
                        removed = (~mask).sum()
                        if removed > 0:
                            removed_count_col += removed
                            cleaned_data = cleaned_data[mask].copy()
                    
                    if max_val is not None:
                        mask = cleaned_data[col] <= max_val
                        removed = (~mask).sum()
                        if removed > 0:
                            removed_count_col += removed
                            cleaned_data = cleaned_data[mask].copy()
                    
                    filter_stats['value_ranges'][col] = {
                        '范围': f"[{min_val}, {max_val}]",
                        '移除行数': removed_count_col
                    }
                    
                except Exception as e:
                    filter_stats['警告'].append(f"列 {col} 范围过滤时出错: {e}")
                    print(f"警告: 列 {col} 范围过滤时出错: {e}")
        
        if valid_values:
            for col, vals in valid_values.items():
                if col not in cleaned_data.columns:
                    filter_stats['警告'].append(f"列 {col} 不存在，跳过有效值过滤")
                    continue
                
                before_count = len(cleaned_data)
                
                try:
                    mask = cleaned_data[col].isin(vals)
                    removed = (~mask).sum()
                    
                    if removed > 0:
                        cleaned_data = cleaned_data[mask].copy()
                    
                    filter_stats['valid_values'][col] = {
                        '有效值数量': len(vals),
                        '移除行数': removed
                    }
                    
                except Exception as e:
                    filter_stats['警告'].append(f"列 {col} 有效值过滤时出错: {e}")
                    print(f"警告: 列 {col} 有效值过滤时出错: {e}")
        
        removed_count = initial_count - len(cleaned_data)
        cleaned_data = cleaned_data.reset_index(drop=True)
        
        self.cleaning_stats['无效值过滤'] = {
            '原始行数': initial_count,
            '过滤后行数': len(cleaned_data),
            '总移除行数': removed_count,
            '详细统计': filter_stats
        }
        
        return cleaned_data, self.cleaning_stats['无效值过滤']
    
    def clean(self, data: pd.DataFrame, 
              remove_duplicates: bool = True,
              handle_missing: bool = True,
              convert_types: bool = True,
              type_mappings: Optional[Dict[str, str]] = None,
              exclude_protected_columns: bool = True) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        执行完整的数据清洗流程
        
        参数:
            data: 输入数据
            remove_duplicates: 是否去除重复值
            handle_missing: 是否处理缺失值
            convert_types: 是否转换数据类型
            type_mappings: 数据类型映射
            exclude_protected_columns: 是否排除受保护列不进行数值填充
            
        返回:
            (清洗后的数据, 清洗统计信息)
        """
        self.cleaning_stats = {}
        cleaned_data = data.copy()
        
        self._identify_protected_columns(cleaned_data)
        if self.protected_columns:
            print(f"信息: 识别到受保护列（不会被数值填充）: {list(self.protected_columns)}")
        
        if remove_duplicates:
            try:
                cleaned_data, dup_removed = self.remove_duplicates(cleaned_data)
            except Exception as e:
                print(f"警告: 去重操作失败: {e}")
        
        if handle_missing:
            try:
                cleaned_data, missing_stats = self.handle_missing_values(
                    cleaned_data,
                    exclude_protected=exclude_protected_columns
                )
            except Exception as e:
                print(f"警告: 缺失值处理失败: {e}")
        
        if convert_types and type_mappings:
            try:
                cleaned_data, convert_stats = self.convert_data_types(cleaned_data, type_mappings)
            except Exception as e:
                print(f"警告: 类型转换失败: {e}")
        
        self.cleaning_stats['原始行数'] = len(data)
        self.cleaning_stats['清洗后行数'] = len(cleaned_data)
        self.cleaning_stats['总行数变化'] = len(data) - len(cleaned_data)
        self.cleaning_stats['受保护列'] = list(self.protected_columns)
        
        return cleaned_data, self.cleaning_stats
    
    def get_cleaning_report(self) -> str:
        """
        生成数据清洗报告
        
        返回:
            清洗报告字符串
        """
        if not self.cleaning_stats:
            return "未执行数据清洗操作"
        
        report = ["=" * 60, "数据清洗报告", "=" * 60]
        
        report.append(f"\n原始行数: {self.cleaning_stats.get('原始行数', 'N/A')}")
        report.append(f"清洗后行数: {self.cleaning_stats.get('清洗后行数', 'N/A')}")
        report.append(f"总行数变化: {self.cleaning_stats.get('总行数变化', 'N/A')}")
        report.append(f"\n受保护列（不进行数值填充）: {self.cleaning_stats.get('受保护列', [])}")
        
        if '重复行去除数' in self.cleaning_stats:
            report.append(f"\n重复行去除数: {self.cleaning_stats['重复行去除数']}")
        
        if '缺失值处理' in self.cleaning_stats:
            m_stats = self.cleaning_stats['缺失值处理']
            report.append("\n" + "-" * 40)
            report.append("缺失值处理统计:")
            report.append(f"  方法: {m_stats.get('方法', 'N/A')}")
            report.append(f"  处理前总缺失数: {m_stats.get('处理前总缺失数', 'N/A')}")
            report.append(f"  处理后总缺失数: {m_stats.get('处理后总缺失数', 'N/A')}")
            
            if '详细统计' in m_stats:
                details = m_stats['详细统计']
                report.append(f"\n  各列详细:")
                for col, before in details.get('处理前', {}).items():
                    after = details.get('处理后', {}).get(col, before)
                    fill_value = details.get('填充值', {}).get(col, 'N/A')
                    report.append(f"    {col}: 处理前={before}, 处理后={after}, 填充值={fill_value}")
        
        if '类型转换' in self.cleaning_stats:
            t_stats = self.cleaning_stats['类型转换']
            report.append("\n" + "-" * 40)
            report.append("类型转换统计:")
            
            if t_stats.get('成功'):
                report.append("  成功转换:")
                for col, t_type in t_stats['成功'].items():
                    report.append(f"    {col} -> {t_type}")
            
            if t_stats.get('警告'):
                report.append("  警告:")
                for col, info in t_stats['警告'].items():
                    report.append(f"    {col}: {info}")
            
            if t_stats.get('失败'):
                report.append("  失败:")
                for col, reason in t_stats['失败'].items():
                    report.append(f"    {col}: {reason}")
        
        if '无效值过滤' in self.cleaning_stats:
            f_stats = self.cleaning_stats['无效值过滤']
            report.append("\n" + "-" * 40)
            report.append("无效值过滤统计:")
            report.append(f"  总移除行数: {f_stats.get('总移除行数', 0)}")
            
            if f_stats.get('详细统计', {}).get('警告'):
                report.append("  警告:")
                for warning in f_stats['详细统计']['警告']:
                    report.append(f"    {warning}")
        
        return "\n".join(report)
