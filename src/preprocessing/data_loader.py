# -*- coding: utf-8 -*-
"""
数据加载器
负责读取各种格式的客户数据
"""

import pandas as pd
import os
from typing import Optional, Dict, Any
from src.config import RAW_DATA_DIR


class DataLoader:
    """数据加载器类"""
    
    def __init__(self, file_path: Optional[str] = None):
        """
        初始化数据加载器
        
        参数:
            file_path: 数据文件路径，如果不指定则使用默认路径
        """
        self.file_path = file_path
        self.data: Optional[pd.DataFrame] = None
    
    def load_csv(self, file_path: Optional[str] = None, **kwargs) -> pd.DataFrame:
        """
        加载CSV格式数据
        
        参数:
            file_path: CSV文件路径
            **kwargs: 传递给pd.read_csv的其他参数
            
        返回:
            加载的DataFrame
        """
        path = file_path or self.file_path
        if path is None:
            raise ValueError("文件路径未指定")
        
        default_kwargs = {
            'encoding': 'utf-8-sig',
            'parse_dates': True,
            'infer_datetime_format': True
        }
        default_kwargs.update(kwargs)
        
        self.data = pd.read_csv(path, **default_kwargs)
        return self.data
    
    def load_excel(self, file_path: Optional[str] = None, sheet_name: str = 0, **kwargs) -> pd.DataFrame:
        """
        加载Excel格式数据
        
        参数:
            file_path: Excel文件路径
            sheet_name: 工作表名称或索引
            **kwargs: 传递给pd.read_excel的其他参数
            
        返回:
            加载的DataFrame
        """
        path = file_path or self.file_path
        if path is None:
            raise ValueError("文件路径未指定")
        
        self.data = pd.read_excel(path, sheet_name=sheet_name, **kwargs)
        return self.data
    
    def load_data(self, file_path: Optional[str] = None, file_type: Optional[str] = None, **kwargs) -> pd.DataFrame:
        """
        自动识别文件类型并加载数据
        
        参数:
            file_path: 文件路径
            file_type: 文件类型（'csv'或'excel'），不指定则根据扩展名推断
            **kwargs: 传递给具体加载函数的参数
            
        返回:
            加载的DataFrame
        """
        path = file_path or self.file_path
        if path is None:
            raise ValueError("文件路径未指定")
        
        if file_type is None:
            ext = os.path.splitext(path)[1].lower()
            if ext == '.csv':
                file_type = 'csv'
            elif ext in ['.xlsx', '.xls']:
                file_type = 'excel'
            else:
                raise ValueError(f"不支持的文件格式: {ext}")
        
        if file_type == 'csv':
            return self.load_csv(path, **kwargs)
        elif file_type == 'excel':
            return self.load_excel(path, **kwargs)
        else:
            raise ValueError(f"不支持的文件类型: {file_type}")
    
    def generate_sample_data(self, n_customers: int = 1000, random_state: int = 42) -> pd.DataFrame:
        """
        生成示例客户数据用于测试
        
        参数:
            n_customers: 客户数量
            random_state: 随机种子
            
        返回:
            生成的示例数据DataFrame
        """
        import numpy as np
        from datetime import datetime, timedelta
        
        np.random.seed(random_state)
        
        customer_ids = [f'C{str(i).zfill(6)}' for i in range(1, n_customers + 1)]
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365)
        
        purchase_dates = []
        purchase_amounts = []
        purchase_frequencies = []
        
        for _ in range(n_customers):
            days_range = (end_date - start_date).days
            random_days = np.random.randint(0, days_range)
            last_purchase_date = start_date + timedelta(days=random_days)
            purchase_dates.append(last_purchase_date)
            
            amount = np.random.lognormal(mean=5, sigma=1.2)
            purchase_amounts.append(round(amount, 2))
            
            frequency = np.random.poisson(lam=15) + 1
            purchase_frequencies.append(frequency)
        
        self.data = pd.DataFrame({
            'CustomerID': customer_ids,
            'LastPurchaseDate': purchase_dates,
            'TotalPurchaseAmount': purchase_amounts,
            'PurchaseFrequency': purchase_frequencies
        })
        
        return self.data
    
    def get_data_info(self) -> Dict[str, Any]:
        """
        获取数据基本信息
        
        返回:
            包含数据信息的字典
        """
        if self.data is None:
            return {'status': '未加载数据'}
        
        info = {
            '行数': self.data.shape[0],
            '列数': self.data.shape[1],
            '列名': list(self.data.columns),
            '数据类型': self.data.dtypes.to_dict(),
            '缺失值统计': self.data.isnull().sum().to_dict(),
            '内存使用': f'{self.data.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB'
        }
        
        return info
    
    def save_data(self, output_path: str, file_type: str = 'csv') -> None:
        """
        保存数据到文件
        
        参数:
            output_path: 输出文件路径
            file_type: 文件类型 ('csv' 或 'excel')
        """
        if self.data is None:
            raise ValueError("没有数据可保存")
        
        if file_type == 'csv':
            self.data.to_csv(output_path, index=False, encoding='utf-8-sig')
        elif file_type == 'excel':
            self.data.to_excel(output_path, index=False)
        else:
            raise ValueError(f"不支持的文件类型: {file_type}")
