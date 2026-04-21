# -*- coding: utf-8 -*-
"""
项目配置文件
"""

import os
import sys
import traceback
from typing import Optional, Callable, Any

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

# 数据预处理参数
PREPROCESSING_CONFIG = {
    'outlier_method': 'iqr',
    'outlier_threshold': 1.5,
    'missing_values_method': 'drop',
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

# 初始化
ensure_directories()
MATPLOTLIB_AVAILABLE = setup_matplotlib()
