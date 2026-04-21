# -*- coding: utf-8 -*-
"""
客户分类系统主程序
基于RFM模型和K-means聚类算法的客户分类系统
"""

import os
import sys
import traceback
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, Dict, Any, List

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

try:
    from src.config import (
        RAW_DATA_DIR, PROCESSED_DATA_DIR, RESULTS_DIR,
        MATPLOTLIB_AVAILABLE
    )
    from src.preprocessing import DataLoader, DataCleaner, OutlierDetector
    from src.rfm import RFMCalculator, FeatureScaler, EntropyWeight
    from src.clustering import ClusterOptimizer, KMeansClustering
    from src.analysis import CustomerAnalyzer, ProfileGenerator
except ImportError as e:
    print(f"错误: 导入模块失败: {e}")
    traceback.print_exc()
    sys.exit(1)


def validate_positive_int(value: Any, name: str, min_value: int = 1) -> bool:
    """
    验证值是否为正整数
    
    参数:
        value: 待验证的值
        name: 参数名称
        min_value: 最小允许值
        
    返回:
        是否有效
    """
    try:
        int_val = int(value)
        if int_val < min_value:
            print(f"错误: {name}必须大于等于 {min_value}，当前值为 {value}")
            return False
        return True
    except (TypeError, ValueError):
        print(f"错误: {name}必须是整数，当前值为 {value}")
        return False


def validate_dataframe(df: Optional[pd.DataFrame], name: str, 
                       required_columns: Optional[List[str]] = None) -> bool:
    """
    验证DataFrame是否有效
    
    参数:
        df: 待验证的DataFrame
        name: 数据名称
        required_columns: 必需的列名列表
        
    返回:
        是否有效
    """
    if df is None:
        print(f"错误: {name}数据为空")
        return False
    
    if not isinstance(df, pd.DataFrame):
        print(f"错误: {name}不是有效的DataFrame类型")
        return False
    
    if df.empty:
        print(f"错误: {name}数据为空")
        return False
    
    if required_columns:
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            print(f"错误: {name}缺少必需的列: {', '.join(missing_cols)}")
            return False
    
    return True


def safe_save_dataframe(df: pd.DataFrame, file_path: str, 
                       file_type: str = 'csv') -> bool:
    """
    安全保存DataFrame到文件，带有异常处理
    
    参数:
        df: 要保存的DataFrame
        file_path: 文件路径
        file_type: 文件类型 ('csv' 或 'excel')
        
    返回:
        是否保存成功
    """
    try:
        dir_name = os.path.dirname(file_path)
        if dir_name and not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)
        
        if file_type == 'csv':
            df.to_csv(file_path, index=False, encoding='utf-8-sig')
        elif file_type == 'excel':
            df.to_excel(file_path, index=False)
        else:
            print(f"错误: 不支持的文件类型: {file_type}")
            return False
        
        print(f"数据已保存至: {file_path}")
        return True
        
    except PermissionError:
        print(f"错误: 没有权限保存文件: {file_path}")
        return False
    except OSError as e:
        print(f"错误: 保存文件时发生IO错误: {e}")
        return False
    except Exception as e:
        print(f"错误: 保存文件时发生未知错误: {e}")
        traceback.print_exc()
        return False


class CustomerClassificationSystem:
    """客户分类系统主类"""
    
    def __init__(self, n_customers: int = 1000, random_state: int = 42):
        """
        初始化客户分类系统
        
        参数:
            n_customers: 生成的示例客户数量
            random_state: 随机种子
        """
        if not validate_positive_int(n_customers, "客户数量", 10):
            print("警告: 客户数量无效，使用默认值1000")
            n_customers = 1000
        
        if not validate_positive_int(random_state, "随机种子", 0):
            print("警告: 随机种子无效，使用默认值42")
            random_state = 42
        
        self.n_customers = n_customers
        self.random_state = random_state
        
        self.raw_data: Optional[pd.DataFrame] = None
        self.cleaned_data: Optional[pd.DataFrame] = None
        self.rfm_data: Optional[pd.DataFrame] = None
        self.scaled_data: Optional[pd.DataFrame] = None
        self.weighted_data: Optional[pd.DataFrame] = None
        self.clustered_data: Optional[pd.DataFrame] = None
        self.labeled_data: Optional[pd.DataFrame] = None
        
        self.weights: Optional[Dict[str, float]] = None
        self.optimal_k: Optional[int] = None
        self.cluster_labels: Optional[Dict[int, str]] = None
        
        self._success_count = 0
        self._error_count = 0
        
        print("=" * 60)
        print("客户分类系统初始化完成")
        print(f"生成客户数量: {n_customers}")
        print(f"随机种子: {random_state}")
        print(f"Matplotlib可用: {MATPLOTLIB_AVAILABLE}")
        print("=" * 60)
    
    def step1_data_loading(self) -> Optional[pd.DataFrame]:
        """
        步骤1: 数据加载
        
        返回:
            加载的原始数据，失败返回None
        """
        print("\n" + "=" * 60)
        print("步骤1: 数据加载")
        print("=" * 60)
        
        try:
            loader = DataLoader()
            
            print(f"\n正在生成 {self.n_customers} 条示例客户数据...")
            self.raw_data = loader.generate_sample_data(
                n_customers=self.n_customers,
                random_state=self.random_state
            )
            
            if not validate_dataframe(self.raw_data, "原始数据"):
                self._error_count += 1
                return None
            
            print("\n数据信息:")
            info = loader.get_data_info()
            for key, value in info.items():
                if isinstance(value, dict):
                    print(f"  {key}:")
                    for sub_key, sub_value in value.items():
                        print(f"    {sub_key}: {sub_value}")
                else:
                    print(f"  {key}: {value}")
            
            print("\n数据前5行:")
            print(self.raw_data.head())
            
            raw_data_path = os.path.join(RAW_DATA_DIR, 'raw_customer_data.csv')
            safe_save_dataframe(self.raw_data, raw_data_path)
            
            self._success_count += 1
            return self.raw_data
            
        except Exception as e:
            print(f"\n错误: 数据加载失败: {e}")
            traceback.print_exc()
            self._error_count += 1
            return None
    
    def step2_data_preprocessing(self) -> Optional[pd.DataFrame]:
        """
        步骤2: 数据预处理（清洗、缺失值处理、异常值剔除）
        
        返回:
            预处理后的数据，失败返回None
        """
        print("\n" + "=" * 60)
        print("步骤2: 数据预处理")
        print("=" * 60)
        
        try:
            if not validate_dataframe(self.raw_data, "原始数据"):
                print("错误: 原始数据无效，请先执行步骤1")
                self._error_count += 1
                return None
            
            print("\n--- 数据清洗 ---")
            cleaner = DataCleaner()
            self.cleaned_data, cleaning_stats = cleaner.clean(
                self.raw_data,
                remove_duplicates=True,
                handle_missing=True
            )
            
            if not validate_dataframe(self.cleaned_data, "清洗后数据"):
                self._error_count += 1
                return None
            
            print(f"\n清洗统计:")
            print(f"  原始行数: {cleaning_stats.get('原始行数', 'N/A')}")
            print(f"  清洗后行数: {cleaning_stats.get('清洗后行数', 'N/A')}")
            print(f"  移除行数: {cleaning_stats.get('总行数变化', 'N/A')}")
            
            print("\n--- 异常值检测与剔除 ---")
            detector = OutlierDetector()
            
            numeric_cols = ['TotalPurchaseAmount', 'PurchaseFrequency']
            missing_cols = [col for col in numeric_cols if col not in self.cleaned_data.columns]
            if missing_cols:
                print(f"警告: 缺少列用于异常值检测: {missing_cols}")
                print("跳过异常值处理...")
            else:
                try:
                    outliers_df = detector.detect_outliers(
                        self.cleaned_data,
                        columns=numeric_cols,
                        method='iqr'
                    )
                    
                    outlier_summary = detector.get_outlier_summary(outliers_df)
                    print(f"\n异常值统计:")
                    for key, value in outlier_summary.items():
                        if isinstance(value, dict):
                            print(f"  {key}:")
                            for sub_key, sub_value in value.items():
                                print(f"    {sub_key}: {sub_value}")
                        else:
                            print(f"  {key}: {value}")
                    
                    self.cleaned_data, outlier_stats = detector.remove_outliers(
                        self.cleaned_data,
                        columns=numeric_cols,
                        method='iqr',
                        remove_strategy='any'
                    )
                    
                    if not validate_dataframe(self.cleaned_data, "异常值处理后数据"):
                        self._error_count += 1
                        return None
                    
                    print(f"\n异常值处理后:")
                    print(f"  原始行数: {outlier_stats.get('原始行数', 'N/A')}")
                    print(f"  移除后行数: {outlier_stats.get('移除后行数', 'N/A')}")
                    
                except Exception as e:
                    print(f"警告: 异常值处理失败: {e}")
                    print("继续使用未处理异常值的数据...")
            
            processed_data_path = os.path.join(PROCESSED_DATA_DIR, 'processed_customer_data.csv')
            safe_save_dataframe(self.cleaned_data, processed_data_path)
            
            self._success_count += 1
            return self.cleaned_data
            
        except Exception as e:
            print(f"\n错误: 数据预处理失败: {e}")
            traceback.print_exc()
            self._error_count += 1
            return None
    
    def step3_rfm_calculation(self) -> Optional[pd.DataFrame]:
        """
        步骤3: RFM模型特征计算
        
        返回:
            RFM特征数据，失败返回None
        """
        print("\n" + "=" * 60)
        print("步骤3: RFM模型特征计算")
        print("=" * 60)
        
        try:
            if not validate_dataframe(self.cleaned_data, "预处理后数据"):
                print("错误: 预处理后数据无效，请先执行步骤2")
                self._error_count += 1
                return None
            
            required_cols = ['CustomerID', 'LastPurchaseDate', 'TotalPurchaseAmount']
            if not validate_dataframe(self.cleaned_data, "预处理后数据", required_cols):
                self._error_count += 1
                return None
            
            calculator = RFMCalculator()
            
            print("\n计算RFM特征...")
            self.rfm_data = calculator.calculate_rfm(
                self.cleaned_data,
                customer_id_col='CustomerID',
                date_col='LastPurchaseDate',
                frequency_col='PurchaseFrequency',
                amount_col='TotalPurchaseAmount'
            )
            
            if not validate_dataframe(self.rfm_data, "RFM特征数据", ['R', 'F', 'M']):
                self._error_count += 1
                return None
            
            print("\nRFM特征统计:")
            print(calculator.get_rfm_report())
            
            print("\nRFM数据前5行:")
            print(self.rfm_data.head())
            
            rfm_data_path = os.path.join(PROCESSED_DATA_DIR, 'rfm_features.csv')
            safe_save_dataframe(self.rfm_data, rfm_data_path)
            
            self._success_count += 1
            return self.rfm_data
            
        except Exception as e:
            print(f"\n错误: RFM特征计算失败: {e}")
            traceback.print_exc()
            self._error_count += 1
            return None
    
    def step4_feature_scaling(self) -> Optional[pd.DataFrame]:
        """
        步骤4: 特征标准化
        
        返回:
            标准化后的数据，失败返回None
        """
        print("\n" + "=" * 60)
        print("步骤4: 特征标准化")
        print("=" * 60)
        
        try:
            if not validate_dataframe(self.rfm_data, "RFM特征数据", ['R', 'F', 'M']):
                print("错误: RFM特征数据无效，请先执行步骤3")
                self._error_count += 1
                return None
            
            scaler = FeatureScaler()
            
            rfm_features = self.rfm_data[['R', 'F', 'M']].copy()
            
            print("\n使用Z-score标准化...")
            self.scaled_data, _ = scaler.standardize(rfm_features)
            
            if not validate_dataframe(self.scaled_data, "标准化后数据"):
                self._error_count += 1
                return None
            
            print("\n标准化后数据统计:")
            print(self.scaled_data.describe())
            
            print("\n标准化后数据前5行:")
            print(self.scaled_data.head())
            
            scaled_data_path = os.path.join(PROCESSED_DATA_DIR, 'scaled_features.csv')
            safe_save_dataframe(self.scaled_data, scaled_data_path)
            
            self._success_count += 1
            return self.scaled_data
            
        except Exception as e:
            print(f"\n错误: 特征标准化失败: {e}")
            traceback.print_exc()
            self._error_count += 1
            return None
    
    def step5_entropy_weighting(self) -> Optional[pd.DataFrame]:
        """
        步骤5: 熵权法计算特征权重
        
        返回:
            加权后的数据，失败返回None
        """
        print("\n" + "=" * 60)
        print("步骤5: 熵权法计算特征权重")
        print("=" * 60)
        
        try:
            if not validate_dataframe(self.scaled_data, "标准化后数据", ['R', 'F', 'M']):
                print("错误: 标准化后数据无效，请先执行步骤4")
                self._error_count += 1
                return None
            
            entropy = EntropyWeight()
            
            print("\n计算熵权...")
            print("注意: R值越小越好（最近购买），属于成本型指标")
            self.weights = entropy.calculate_weights(
                self.scaled_data,
                columns=['R', 'F', 'M'],
                is_benefit={'R': False, 'F': True, 'M': True}
            )
            
            if not self.weights:
                print("错误: 熵权计算失败，返回空权重")
                self._error_count += 1
                return None
            
            print("\n" + entropy.get_weight_report())
            
            print("\n应用权重到特征...")
            self.weighted_data = entropy.apply_weights(self.scaled_data, self.weights)
            
            required_weighted_cols = ['R_weighted', 'F_weighted', 'M_weighted']
            if not validate_dataframe(self.weighted_data, "加权后数据", required_weighted_cols):
                self._error_count += 1
                return None
            
            print("\n加权后数据前5行:")
            print(self.weighted_data.head())
            
            weighted_data_path = os.path.join(PROCESSED_DATA_DIR, 'weighted_features.csv')
            safe_save_dataframe(self.weighted_data, weighted_data_path)
            
            self._success_count += 1
            return self.weighted_data
            
        except Exception as e:
            print(f"\n错误: 熵权法计算失败: {e}")
            traceback.print_exc()
            self._error_count += 1
            return None
    
    def step6_optimal_k_determination(self) -> Optional[int]:
        """
        步骤6: 确定最优聚类数K
        
        返回:
            最优聚类数K，失败返回None
        """
        print("\n" + "=" * 60)
        print("步骤6: 确定最优聚类数K")
        print("=" * 60)
        
        try:
            required_cols = ['R_weighted', 'F_weighted', 'M_weighted']
            if not validate_dataframe(self.weighted_data, "加权后数据", required_cols):
                print("错误: 加权后数据无效，请先执行步骤5")
                self._error_count += 1
                return None
            
            clustering_features = self.weighted_data[required_cols].copy()
            
            if clustering_features.isnull().any().any():
                print("警告: 聚类特征包含缺失值，尝试使用dropna处理...")
                clustering_features = clustering_features.dropna()
                if clustering_features.empty:
                    print("错误: 处理缺失值后数据为空")
                    self._error_count += 1
                    return None
            
            optimizer = ClusterOptimizer()
            
            print("\n使用手肘法和轮廓系数确定最优K值...")
            self.optimal_k = optimizer.find_optimal_k(
                clustering_features,
                min_clusters=2,
                max_clusters=8,
                method='combined'
            )
            
            if not validate_positive_int(self.optimal_k, "最优聚类数", 2):
                print("警告: 最优聚类数无效，使用默认值3")
                self.optimal_k = 3
            
            print("\n" + optimizer.get_optimization_report())
            
            if MATPLOTLIB_AVAILABLE:
                try:
                    print("\n生成可视化图表...")
                    optimizer.plot_elbow_method()
                    optimizer.plot_silhouette_scores()
                except Exception as e:
                    print(f"警告: 可视化图表生成失败: {e}")
            else:
                print("\n提示: Matplotlib不可用，跳过可视化图表生成")
            
            print(f"\n最优聚类数 K = {self.optimal_k}")
            
            self._success_count += 1
            return self.optimal_k
            
        except Exception as e:
            print(f"\n错误: 确定最优聚类数失败: {e}")
            traceback.print_exc()
            self._error_count += 1
            return None
    
    def step7_kmeans_clustering(self) -> Optional[pd.DataFrame]:
        """
        步骤7: K-means聚类
        
        返回:
            聚类后的数据，失败返回None
        """
        print("\n" + "=" * 60)
        print("步骤7: K-means聚类")
        print("=" * 60)
        
        try:
            required_cols = ['R_weighted', 'F_weighted', 'M_weighted']
            if not validate_dataframe(self.weighted_data, "加权后数据", required_cols):
                print("错误: 加权后数据无效，请先执行步骤5")
                self._error_count += 1
                return None
            
            if self.optimal_k is None:
                print("警告: 最优聚类数未确定，使用默认值3")
                self.optimal_k = 3
            
            clustering_features = self.weighted_data[required_cols].copy()
            
            if clustering_features.isnull().any().any():
                print("警告: 聚类特征包含缺失值")
                clustering_features = clustering_features.fillna(clustering_features.mean())
            
            print(f"\n执行K-means聚类 (K={self.optimal_k})...")
            kmeans = KMeansClustering()
            kmeans.fit(clustering_features, n_clusters=self.optimal_k)
            
            print("\n" + kmeans.get_clustering_report())
            
            print("\n合并聚类标签到原始数据...")
            if self.rfm_data is None:
                print("错误: RFM数据为空")
                self._error_count += 1
                return None
            
            self.clustered_data = self.rfm_data.copy()
            self.clustered_data['Cluster'] = kmeans.labels
            
            if not validate_dataframe(self.clustered_data, "聚类后数据", ['Cluster']):
                self._error_count += 1
                return None
            
            print("\n聚类后数据前5行:")
            print(self.clustered_data.head())
            
            if MATPLOTLIB_AVAILABLE:
                try:
                    print("\n生成可视化图表...")
                    kmeans.plot_clusters_2d(self.clustered_data, 'R', 'F')
                    kmeans.plot_clusters_2d(self.clustered_data, 'R', 'M')
                    kmeans.plot_clusters_2d(self.clustered_data, 'F', 'M')
                    kmeans.plot_cluster_heatmap()
                    kmeans.plot_cluster_distribution()
                except Exception as e:
                    print(f"警告: 可视化图表生成失败: {e}")
            else:
                print("\n提示: Matplotlib不可用，跳过可视化图表生成")
            
            clustered_data_path = os.path.join(RESULTS_DIR, 'clustered_data.csv')
            safe_save_dataframe(self.clustered_data, clustered_data_path)
            
            self._success_count += 1
            return self.clustered_data
            
        except Exception as e:
            print(f"\n错误: K-means聚类失败: {e}")
            traceback.print_exc()
            self._error_count += 1
            return None
    
    def step8_customer_analysis(self) -> Optional[pd.DataFrame]:
        """
        步骤8: 客户分析与画像生成
        
        返回:
            带价值标签的最终数据，失败返回None
        """
        print("\n" + "=" * 60)
        print("步骤8: 客户分析与画像生成")
        print("=" * 60)
        
        try:
            required_cols = ['R', 'F', 'M', 'Cluster']
            if not validate_dataframe(self.clustered_data, "聚类后数据", required_cols):
                print("错误: 聚类后数据无效，请先执行步骤7")
                self._error_count += 1
                return None
            
            print("\n--- 聚类特征分析 ---")
            analyzer = CustomerAnalyzer()
            
            analysis_results = analyzer.analyze_clusters(
                self.clustered_data,
                cluster_col='Cluster',
                feature_cols=['R', 'F', 'M']
            )
            
            print("\n" + analyzer.get_analysis_report())
            
            if MATPLOTLIB_AVAILABLE:
                try:
                    print("\n生成分析可视化图表...")
                    analyzer.plot_cluster_comparison(self.clustered_data, 'Cluster', ['R', 'F', 'M'])
                    analyzer.plot_feature_distribution(self.clustered_data, 'Cluster', ['R', 'F', 'M'])
                except Exception as e:
                    print(f"警告: 分析可视化图表生成失败: {e}")
            else:
                print("\n提示: Matplotlib不可用，跳过分析可视化图表生成")
            
            print("\n--- 客户画像生成 ---")
            profiler = ProfileGenerator()
            
            customer_profiles = profiler.generate_profiles(
                self.clustered_data,
                cluster_col='Cluster',
                rfm_cols=['R', 'F', 'M']
            )
            
            print("\n" + profiler.get_profile_report())
            
            print("\n添加价值标签到数据...")
            self.labeled_data = profiler.add_value_labels(self.clustered_data, 'Cluster')
            
            if not validate_dataframe(self.labeled_data, "带标签数据", ['ValueLabel']):
                self._error_count += 1
                return None
            
            if MATPLOTLIB_AVAILABLE:
                try:
                    print("\n生成客户价值矩阵...")
                    profiler.plot_customer_value_matrix()
                except Exception as e:
                    print(f"警告: 客户价值矩阵生成失败: {e}")
            
            try:
                print("\n导出客户画像报告...")
                profiler.export_profiles()
            except Exception as e:
                print(f"警告: 导出客户画像报告失败: {e}")
            
            final_data_path = os.path.join(RESULTS_DIR, 'final_customer_classification.csv')
            safe_save_dataframe(self.labeled_data, final_data_path)
            
            self._success_count += 1
            return self.labeled_data
            
        except Exception as e:
            print(f"\n错误: 客户分析与画像生成失败: {e}")
            traceback.print_exc()
            self._error_count += 1
            return None
    
    def run_full_pipeline(self) -> Optional[pd.DataFrame]:
        """
        运行完整的客户分类流程
        
        返回:
            带价值标签的最终数据，失败返回None
        """
        print("\n" + "#" * 60)
        print("#           客户分类系统 - 完整流程执行")
        print("#" * 60)
        
        start_time = datetime.now()
        
        print("\n" + "-" * 60)
        print("执行状态追踪:")
        print("-" * 60)
        
        try:
            self.step1_data_loading()
        except Exception as e:
            print(f"严重错误: 步骤1执行失败，无法继续: {e}")
            return None
        
        try:
            self.step2_data_preprocessing()
        except Exception as e:
            print(f"严重错误: 步骤2执行失败，无法继续: {e}")
            return None
        
        try:
            self.step3_rfm_calculation()
        except Exception as e:
            print(f"严重错误: 步骤3执行失败，无法继续: {e}")
            return None
        
        try:
            self.step4_feature_scaling()
        except Exception as e:
            print(f"严重错误: 步骤4执行失败，无法继续: {e}")
            return None
        
        try:
            self.step5_entropy_weighting()
        except Exception as e:
            print(f"严重错误: 步骤5执行失败，无法继续: {e}")
            return None
        
        try:
            self.step6_optimal_k_determination()
        except Exception as e:
            print(f"严重错误: 步骤6执行失败，无法继续: {e}")
            return None
        
        try:
            self.step7_kmeans_clustering()
        except Exception as e:
            print(f"严重错误: 步骤7执行失败，无法继续: {e}")
            return None
        
        try:
            self.step8_customer_analysis()
        except Exception as e:
            print(f"严重错误: 步骤8执行失败: {e}")
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        print("\n" + "#" * 60)
        print("#           客户分类系统 - 执行完成")
        print("#" * 60)
        print(f"\n开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"执行时长: {duration:.2f} 秒")
        print(f"\n步骤执行统计:")
        print(f"  成功步骤: {self._success_count}/8")
        print(f"  失败步骤: {self._error_count}/8")
        
        if self._error_count > 0:
            print(f"\n警告: 有 {self._error_count} 个步骤执行失败，结果可能不完整")
        
        print("\n" + "=" * 60)
        print("最终客户分类统计:")
        print("=" * 60)
        if self.labeled_data is not None:
            try:
                classification_stats = self.labeled_data.groupby(['Cluster', 'ValueLabel']).size()
                for (cluster, label), count in classification_stats.items():
                    percentage = count / len(self.labeled_data) * 100
                    print(f"  Cluster {cluster} ({label}): {count} 个客户 ({percentage:.2f}%)")
            except Exception as e:
                print(f"  无法生成统计: {e}")
        
        print("\n" + "=" * 60)
        print("输出文件位置:")
        print("=" * 60)
        print(f"  原始数据: {RAW_DATA_DIR}/")
        print(f"  处理数据: {PROCESSED_DATA_DIR}/")
        print(f"  结果数据: {RESULTS_DIR}/")
        if MATPLOTLIB_AVAILABLE:
            print(f"  图表文件: output/figures/")
        
        return self.labeled_data


def main():
    """
    主函数
    """
    print("\n" + "=" * 60)
    print("    基于RFM模型和K-means聚类的客户分类系统")
    print("=" * 60)
    print("\n系统功能:")
    print("  1. 数据读取与预处理")
    print("  2. RFM模型特征计算")
    print("  3. 特征标准化与熵权法加权")
    print("  4. 手肘法与轮廓系数确定最优聚类数")
    print("  5. K-means聚类算法")
    print("  6. 客户群特征分析与画像生成")
    print("  7. 可视化展示与报告导出")
    
    print("\n" + "=" * 60)
    print("开始执行客户分类流程...")
    print("=" * 60)
    
    try:
        system = CustomerClassificationSystem(n_customers=1000, random_state=42)
        result = system.run_full_pipeline()
        
        if result is not None:
            print("\n" + "=" * 60)
            print("系统执行完成！感谢使用客户分类系统。")
            print("=" * 60)
            sys.exit(0)
        else:
            print("\n" + "=" * 60)
            print("系统执行完成但存在错误，请检查日志。")
            print("=" * 60)
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n\n用户中断执行。")
        sys.exit(0)
    except Exception as e:
        print(f"\n严重错误: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
