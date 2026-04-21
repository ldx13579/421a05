# -*- coding: utf-8 -*-
"""
熵权法计算器
使用熵权法计算各特征的客观权重
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Tuple


class EntropyWeight:
    """熵权法计算器类"""
    
    def __init__(self):
        """初始化熵权法计算器"""
        self.weights: Dict[str, float] = {}
        self.entropy_values: Dict[str, float] = {}
        self.divergence_degree: Dict[str, float] = {}
        self.calculation_stats: Dict[str, Any] = {}
    
    def _normalize_matrix(self, data: pd.DataFrame, 
                          columns: Optional[List[str]] = None) -> np.ndarray:
        """
        标准化决策矩阵（使用Min-Max归一化到[0,1]区间）
        
        参数:
            data: 输入数据
            columns: 需要处理的列名列表
            
        返回:
            标准化后的矩阵
        """
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
        matrix = data[columns].values.astype(float)
        
        min_vals = matrix.min(axis=0)
        max_vals = matrix.max(axis=0)
        
        range_vals = max_vals - min_vals
        range_vals[range_vals == 0] = 1
        
        normalized_matrix = (matrix - min_vals) / range_vals
        
        return normalized_matrix
    
    def _calculate_proportion(self, normalized_matrix: np.ndarray) -> np.ndarray:
        """
        计算各指标下每个样本的比重
        
        参数:
            normalized_matrix: 标准化后的矩阵
            
        返回:
            比重矩阵
        """
        col_sums = normalized_matrix.sum(axis=0)
        col_sums[col_sums == 0] = 1
        
        proportion_matrix = normalized_matrix / col_sums
        
        return proportion_matrix
    
    def _calculate_entropy(self, proportion_matrix: np.ndarray,
                          columns: List[str]) -> Tuple[Dict[str, float], np.ndarray]:
        """
        计算各指标的熵值
        
        参数:
            proportion_matrix: 比重矩阵
            columns: 列名列表
            
        返回:
            (熵值字典, 熵值数组)
        """
        n_samples = proportion_matrix.shape[0]
        k = 1.0 / np.log(n_samples) if n_samples > 1 else 0
        
        entropy_values = {}
        entropy_array = np.zeros(proportion_matrix.shape[1])
        
        for i, col in enumerate(columns):
            p = proportion_matrix[:, i]
            p = p[p > 0]
            
            if len(p) == 0:
                entropy = 1.0
            else:
                entropy = -k * np.sum(p * np.log(p))
            
            entropy_values[col] = entropy
            entropy_array[i] = entropy
        
        return entropy_values, entropy_array
    
    def _calculate_divergence(self, entropy_values: Dict[str, float],
                              entropy_array: np.ndarray,
                              columns: List[str]) -> Tuple[Dict[str, float], np.ndarray]:
        """
        计算差异系数
        
        参数:
            entropy_values: 熵值字典
            entropy_array: 熵值数组
            columns: 列名列表
            
        返回:
            (差异系数字典, 差异系数数组)
        """
        divergence_array = 1.0 - entropy_array
        divergence_values = {col: 1.0 - entropy_values[col] for col in columns}
        
        return divergence_values, divergence_array
    
    def _calculate_weights(self, divergence_values: Dict[str, float],
                          divergence_array: np.ndarray,
                          columns: List[str]) -> Dict[str, float]:
        """
        计算权重
        
        参数:
            divergence_values: 差异系数字典
            divergence_array: 差异系数数组
            columns: 列名列表
            
        返回:
            权重字典
        """
        total_divergence = divergence_array.sum()
        
        if total_divergence == 0:
            weights = {col: 1.0 / len(columns) for col in columns}
        else:
            weights = {col: divergence_values[col] / total_divergence for col in columns}
        
        return weights
    
    def calculate_weights(self, data: pd.DataFrame,
                         columns: Optional[List[str]] = None,
                         is_benefit: Optional[Dict[str, bool]] = None) -> Dict[str, float]:
        """
        计算各特征的熵权法权重
        
        参数:
            data: 输入数据
            columns: 需要计算权重的列名列表，为None则使用所有数值列
            is_benefit: 指示各列是否为效益型指标（值越大越好）的字典
                       例如: {'R': False, 'F': True, 'M': True}
                       对于R（最近购买天数），值越小越好，所以is_benefit应为False
            
        返回:
            权重字典
        """
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
        if is_benefit is None:
            is_benefit = {col: True for col in columns}
        
        processed_data = data[columns].copy()
        
        for col in columns:
            if not is_benefit.get(col, True):
                processed_data[col] = -processed_data[col]
        
        normalized_matrix = self._normalize_matrix(processed_data, columns)
        
        proportion_matrix = self._calculate_proportion(normalized_matrix)
        
        self.entropy_values, entropy_array = self._calculate_entropy(proportion_matrix, columns)
        
        self.divergence_degree, divergence_array = self._calculate_divergence(
            self.entropy_values, entropy_array, columns
        )
        
        self.weights = self._calculate_weights(self.divergence_degree, divergence_array, columns)
        
        self.calculation_stats = {
            '处理列数': len(columns),
            '样本数量': len(data),
            '熵值': self.entropy_values,
            '差异系数': self.divergence_degree,
            '权重': self.weights
        }
        
        return self.weights
    
    def apply_weights(self, data: pd.DataFrame,
                     weights: Optional[Dict[str, float]] = None,
                     columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        应用权重到数据
        
        参数:
            data: 输入数据
            weights: 权重字典，为None则使用已计算的权重
            columns: 需要应用权重的列名列表
            
        返回:
            加权后的数据
        """
        if weights is None:
            weights = self.weights
        
        if not weights:
            raise ValueError("未提供权重且未计算权重，请先调用calculate_weights方法")
        
        if columns is None:
            columns = list(weights.keys())
        
        weighted_data = data.copy()
        
        for col in columns:
            if col in weights and col in weighted_data.columns:
                weighted_data[f'{col}_weighted'] = weighted_data[col] * weights[col]
        
        weighted_cols = [f'{col}_weighted' for col in columns if col in weights]
        weighted_data['Weighted_Score'] = weighted_data[weighted_cols].sum(axis=1)
        
        return weighted_data
    
    def get_weight_report(self) -> str:
        """
        生成权重计算报告
        
        返回:
            权重计算报告字符串
        """
        if not self.calculation_stats:
            return "未执行熵权法权重计算"
        
        report = ["=" * 50, "熵权法权重计算报告", "=" * 50]
        
        report.append(f"\n处理列数: {self.calculation_stats['处理列数']}")
        report.append(f"样本数量: {self.calculation_stats['样本数量']}")
        
        report.append("\n" + "-" * 40)
        report.append("各指标详细信息:")
        report.append("-" * 40)
        
        for col in self.entropy_values.keys():
            report.append(f"\n指标: {col}")
            report.append(f"  熵值: {self.entropy_values[col]:.6f}")
            report.append(f"  差异系数: {self.divergence_degree[col]:.6f}")
            report.append(f"  权重: {self.weights[col]:.6f} ({self.weights[col]*100:.2f}%)")
        
        report.append("\n" + "=" * 50)
        report.append("权重排序 (从大到小):")
        report.append("=" * 50)
        
        sorted_weights = sorted(self.weights.items(), key=lambda x: x[1], reverse=True)
        for i, (col, weight) in enumerate(sorted_weights, 1):
            report.append(f"{i}. {col}: {weight:.6f} ({weight*100:.2f}%)")
        
        return "\n".join(report)
    
    def get_weights(self) -> Dict[str, float]:
        """
        获取计算的权重
        
        返回:
            权重字典
        """
        return self.weights.copy()
