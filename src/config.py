# -*- coding: utf-8 -*-
"""
项目配置文件

更新内容：
1. 添加列名映射配置，支持自定义列名
2. 添加缺失值处理策略配置
3. 添加列名自动推断规则
"""

import os
import sys
import traceback
from typing import Optional, Callable, Any, Dict, List, Tuple

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 数据目录
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
RESULTS_DIR = os.path.join(DATA_DIR, 'results')

# 输出目录
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')

# 聚类参数
CLUSTERING_CONFIG = {
    'min_clusters': 2,
    'max_clusters': 10,
    'random_state': 42,
    'max_iter': 300,
    'n_init': 10
}

# RFM参数
RFM_CONFIG = {
    'reference_date': None,
    'weight_method': 'entropy'
}

# ============================================
# 列名映射配置（支持自定义列名）
# ============================================
# 默认列名映射
# 可以通过修改这里或在代码中传入 custom_columns 来覆盖
DEFAULT_COLUMN_MAPPING = {
    'customer_id': 'CustomerID',
    'date': 'LastPurchaseDate',
    'amount': 'TotalPurchaseAmount',
    'frequency': 'PurchaseFrequency',
    'name': 'CustomerName',
    'age': 'Age',
    'gender': 'Gender',
    'region': 'Region',
    'segment': 'Segment',
}

# 列名自动推断规则
# 用于从数据中自动识别各字段的列名
COLUMN_INFERENCE_RULES = {
    'customer_id': [
        'customer_id', 'CustomerID', 'customerid', 'CUST_ID', 'cust_id',
        'user_id', 'UserID', 'userid', 'id', 'ID', '客户ID', '用户ID'
    ],
    'date': [
        'date', 'Date', 'DATE', 'purchase_date', 'PurchaseDate',
        'last_purchase', 'LastPurchase', 'LastPurchaseDate', 'last_purchase_date',
        '交易日期', '购买日期', '最后购买日期'
    ],
    'amount': [
        'amount', 'Amount', 'AMOUNT', 'total_amount', 'TotalAmount',
        'purchase_amount', 'PurchaseAmount', 'TotalPurchaseAmount',
        'monetary', 'Monetary', '消费金额', '购买金额', '总金额'
    ],
    'frequency': [
        'frequency', 'Frequency', 'FREQUENCY', 'purchase_count', 'PurchaseCount',
        'purchase_frequency', 'PurchaseFrequency', '购买次数', '购买频率'
    ],
    'name': [
        'name', 'Name', 'NAME', 'customer_name', 'CustomerName',
        '客户名称', '客户姓名', '用户名称'
    ],
    'age': [
        'age', 'Age', 'AGE', '客户年龄', '年龄'
    ],
    'gender': [
        'gender', 'Gender', 'GENDER', 'sex', 'Sex', '性别'
    ],
    'region': [
        'region', 'Region', 'REGION', 'area', 'Area',
        '城市', '地区', '区域'
    ],
    'segment': [
        'segment', 'Segment', 'SEGMENT', 'category', 'Category',
        '客户类型', '客户分类', '类型', '分类'
    ],
}

# ============================================
# 缺失值处理策略配置
# ============================================
# 可用的缺失值处理策略：
#   - 'drop': 删除包含缺失值的行（推荐）
#   - 'error': 遇到缺失值时抛出错误，不自动处理
#   - 'mean': 用平均值填充（仅数值列）
#   - 'median': 用中位数填充（仅数值列）
#   - 'mode': 用众数填充（所有列）
#   - 'forward': 向前填充
#   - 'backward': 向后填充

MISSING_VALUE_STRATEGY = {
    'preprocessing': 'drop',
    'clustering': 'drop',
    'rfm_calculation': 'drop',
    'churn_prediction': 'drop',
}

# 数据预处理参数（增强版）
PREPROCESSING_CONFIG = {
    'outlier_method': 'iqr',
    'outlier_threshold': 1.5,
    'missing_values_method': 'drop',
    'missing_value_strategy': MISSING_VALUE_STRATEGY,
}

# 可视化配置
PLOT_CONFIG = {
    'figure_size': (12, 8),
    'dpi': 100,
    'cmap': 'viridis',
    'save_only': True
}

# 确保目录存在
def ensure_directories():
    """确保所有必需的目录存在，带有异常处理"""
    dirs_to_create = [
        DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, 
        RESULTS_DIR, OUTPUT_DIR, FIGURES_DIR
    ]
    
    for dir_path in dirs_to_create:
        try:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path, exist_ok=True)
        except (OSError, PermissionError) as e:
            print(f"警告: 无法创建目录 {dir_path}: {e}")
            sys.stderr.write(f"警告: 无法创建目录 {dir_path}: {e}\n")

# 设置matplotlib后端（处理无图形界面环境）
def setup_matplotlib():
    """配置matplotlib以支持无GUI环境"""
    try:
        import matplotlib
        matplotlib.use('Agg', force=True)
        print("Matplotlib已配置为Agg后端（无GUI模式）")
        return True
    except ImportError:
        print("警告: matplotlib未安装，可视化功能将不可用")
        return False
    except Exception as e:
        print(f"警告: 配置matplotlib时出错: {e}")
        return False

def safe_save_figure(save_path: str, close_fig: bool = True) -> bool:
    """
    安全保存图表，带有异常处理
    
    参数:
        save_path: 保存路径
        close_fig: 是否关闭图表
        
    返回:
        是否保存成功
    """
    try:
        import matplotlib.pyplot as plt
        
        dir_name = os.path.dirname(save_path)
        if dir_name and not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)
        
        plt.savefig(save_path, bbox_inches='tight', dpi=PLOT_CONFIG['dpi'])
        
        if close_fig:
            plt.close()
        
        print(f"图表已保存至: {save_path}")
        return True
        
    except ImportError:
        print("警告: matplotlib未安装，无法保存图表")
        return False
    except PermissionError:
        print(f"警告: 没有权限保存图表: {save_path}")
        return False
    except OSError as e:
        print(f"警告: 保存图表时发生IO错误: {e}")
        return False
    except Exception as e:
        print(f"警告: 保存图表时发生未知错误: {e}")
        traceback.print_exc()
        return False

def safe_plot(plot_func: Callable[..., Any], *args, **kwargs) -> bool:
    """
    安全执行绘图函数，带有完整的异常处理
    
    参数:
        plot_func: 绘图函数
        *args, **kwargs: 传递给绘图函数的参数
        
    返回:
        是否执行成功
    """
    if not MATPLOTLIB_AVAILABLE:
        print("提示: Matplotlib不可用，跳过可视化")
        return False
    
    try:
        plot_func(*args, **kwargs)
        return True
    except ImportError as e:
        print(f"警告: 缺少必要的库: {e}")
        return False
    except Exception as e:
        print(f"警告: 绘图时发生错误: {e}")
        traceback.print_exc()
        return False


# ============================================
# 列名推断和处理函数
# ============================================

def infer_column_mapping(dataframe, 
                         custom_mapping: Optional[Dict[str, str]] = None,
                         verbose: bool = True) -> Dict[str, str]:
    """
    从DataFrame中自动推断列名映射
    
    参数:
        dataframe: 输入数据
        custom_mapping: 自定义映射，会覆盖自动推断的结果
        verbose: 是否输出推断过程
        
    返回:
        完整的列名映射字典
    """
    import pandas as pd
    
    columns = dataframe.columns.tolist()
    mapping = DEFAULT_COLUMN_MAPPING.copy()
    
    if verbose:
        print("\n" + "=" * 60)
        print("列名自动推断")
        print("=" * 60)
        print(f"数据中现有列: {columns}")
    
    for field_type, possible_names in COLUMN_INFERENCE_RULES.items():
        found = False
        for possible_name in possible_names:
            if possible_name in columns:
                mapping[field_type] = possible_name
                found = True
                if verbose:
                    print(f"  识别到 {field_type}: '{possible_name}'")
                break
        
        if not found and verbose:
            print(f"  警告: 未识别到 {field_type} 字段，将使用默认列名")
    
    if custom_mapping:
        if verbose:
            print(f"\n应用自定义列名映射:")
        for field_type, col_name in custom_mapping.items():
            if col_name in columns:
                mapping[field_type] = col_name
                if verbose:
                    print(f"  {field_type}: '{col_name}' (自定义)")
            else:
                if verbose:
                    print(f"  警告: 自定义列名 '{col_name}' 不存在于数据中，跳过")
    
    if verbose:
        print(f"\n最终列名映射:")
        for field_type, col_name in mapping.items():
            if col_name in columns:
                status = "✓ 存在"
            else:
                status = "✗ 缺失"
            print(f"  {field_type}: '{col_name}' {status}")
    
    return mapping


def validate_required_columns(dataframe, 
                              mapping: Dict[str, str],
                              required_fields: List[str] = ['customer_id', 'date', 'amount']) -> Tuple[bool, List[str]]:
    """
    验证必需的列是否存在
    
    参数:
        dataframe: 输入数据
        mapping: 列名映射
        required_fields: 必需的字段类型列表
        
    返回:
        (是否通过验证, 缺失的字段列表)
    """
    columns = dataframe.columns.tolist()
    missing = []
    
    for field in required_fields:
        if field in mapping:
            col_name = mapping[field]
            if col_name not in columns:
                missing.append(field)
        else:
            missing.append(field)
    
    return len(missing) == 0, missing


# ============================================
# 缺失值处理函数
# ============================================

def handle_missing_values(dataframe,
                          strategy: str = 'drop',
                          columns: Optional[List[str]] = None,
                          verbose: bool = True,
                          raise_on_error: bool = False) -> Tuple:
    """
    处理缺失值，提供多种策略
    
    参数:
        dataframe: 输入数据
        strategy: 处理策略
            - 'drop': 删除包含缺失值的行
            - 'error': 遇到缺失值时抛出错误
            - 'mean': 用平均值填充（仅数值列）
            - 'median': 用中位数填充（仅数值列）
            - 'mode': 用众数填充
            - 'forward': 向前填充
            - 'backward': 向后填充
        columns: 要处理的列，为None则处理所有列
        verbose: 是否输出详细信息
        raise_on_error: 策略为'error'时是否抛出异常
        
    返回:
        (处理后的数据, 处理统计信息)
    """
    import pandas as pd
    import numpy as np
    
    df = dataframe.copy()
    
    if columns is None:
        columns = df.columns.tolist()
    
    columns = [col for col in columns if col in df.columns]
    
    stats = {
        '策略': strategy,
        '处理列': columns,
        '处理前总行数': len(df),
        '处理前总缺失数': int(df[columns].isnull().sum().sum()),
        '各列缺失数': {},
        '处理后总行数': 0,
        '处理后总缺失数': 0,
    }
    
    for col in columns:
        stats['各列缺失数'][col] = int(df[col].isnull().sum())
    
    if verbose:
        print("\n" + "-" * 40)
        print(f"缺失值处理 (策略: {strategy})")
        print("-" * 40)
        print(f"处理前总行数: {stats['处理前总行数']}")
        print(f"处理前总缺失数: {stats['处理前总缺失数']}")
        for col, count in stats['各列缺失数'].items():
            if count > 0:
                print(f"  {col}: {count} 个缺失值")
    
    if strategy == 'drop':
        df = df.dropna(subset=columns).reset_index(drop=True)
        
    elif strategy == 'error':
        total_missing = int(df[columns].isnull().sum().sum())
        if total_missing > 0:
            error_msg = f"数据中存在 {total_missing} 个缺失值，策略为'error'，拒绝自动处理"
            if verbose:
                print(f"错误: {error_msg}")
            if raise_on_error:
                raise ValueError(error_msg)
            return dataframe, stats
    
    elif strategy == 'mean':
        for col in columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                fill_val = df[col].mean()
                df[col] = df[col].fillna(fill_val)
                if verbose and stats['各列缺失数'][col] > 0:
                    print(f"  {col}: 用平均值 {fill_val:.4f} 填充了 {stats['各列缺失数'][col]} 个值")
    
    elif strategy == 'median':
        for col in columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                fill_val = df[col].median()
                df[col] = df[col].fillna(fill_val)
                if verbose and stats['各列缺失数'][col] > 0:
                    print(f"  {col}: 用中位数 {fill_val:.4f} 填充了 {stats['各列缺失数'][col]} 个值")
    
    elif strategy == 'mode':
        for col in columns:
            mode_vals = df[col].dropna().mode()
            if len(mode_vals) > 0:
                fill_val = mode_vals.iloc[0]
                df[col] = df[col].fillna(fill_val)
                if verbose and stats['各列缺失数'][col] > 0:
                    print(f"  {col}: 用众数 {fill_val} 填充了 {stats['各列缺失数'][col]} 个值")
    
    elif strategy == 'forward':
        df = df.fillna(method='ffill')
        if verbose:
            print(f"  向前填充完成")
    
    elif strategy == 'backward':
        df = df.fillna(method='bfill')
        if verbose:
            print(f"  向后填充完成")
    
    else:
        if verbose:
            print(f"警告: 未知的缺失值处理策略 '{strategy}'，使用默认策略'drop'")
        df = df.dropna(subset=columns).reset_index(drop=True)
    
    stats['处理后总行数'] = len(df)
    stats['处理后总缺失数'] = int(df[columns].isnull().sum().sum())
    stats['删除行数'] = stats['处理前总行数'] - stats['处理后总行数']
    
    if verbose:
        print(f"\n处理结果:")
        print(f"  处理后总行数: {stats['处理后总行数']}")
        print(f"  处理后总缺失数: {stats['处理后总缺失数']}")
        if stats['删除行数'] > 0:
            print(f"  删除行数: {stats['删除行数']}")
    
    return df, stats


# 初始化
ensure_directories()
MATPLOTLIB_AVAILABLE = setup_matplotlib()
