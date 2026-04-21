# -*- coding: utf-8 -*-
"""
项目配置文件
"""

import os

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
    'reference_date': None,  # 默认为数据中的最大日期
    'weight_method': 'entropy'  # 权重计算方法：entropy(熵权法)
}

# 数据预处理参数
PREPROCESSING_CONFIG = {
    'outlier_method': 'iqr',  # 异常值检测方法：iqr, zscore
    'outlier_threshold': 1.5,  # IQR倍数或Z-score阈值
    'missing_values_method': 'drop',  # 缺失值处理：drop, mean, median, mode
}

# 可视化配置
PLOT_CONFIG = {
    'figure_size': (12, 8),
    'dpi': 100,
    'cmap': 'viridis'
}

# 确保目录存在
for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, OUTPUT_DIR, FIGURES_DIR]:
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
