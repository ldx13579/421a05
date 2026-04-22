# -*- coding: utf-8 -*-
"""
客户分类系统增强版主程序
集成流失预测、DBSCAN聚类和Web可视化看板
"""

import os
import sys
import traceback
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, Dict, Any, List
import argparse

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

try:
    from src.config import (
        RAW_DATA_DIR, PROCESSED_DATA_DIR, RESULTS_DIR,
        MATPLOTLIB_AVAILABLE, FIGURES_DIR
    )
    from src.preprocessing import DataLoader, DataCleaner, OutlierDetector
    from src.rfm import RFMCalculator, FeatureScaler, EntropyWeight
    from src.clustering import ClusterOptimizer, KMeansClustering, DBSCANClustering
    from src.analysis import CustomerAnalyzer, ProfileGenerator, ChurnPredictor
except ImportError as e:
    print(f"错误: 导入模块失败: {e}")
    traceback.print_exc()
    sys.exit(1)


def validate_positive_int(value: Any, name: str, min_value: int = 1) -> bool:
    """验证值是否为正整数"""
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
    """验证DataFrame是否有效"""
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
    """安全保存DataFrame到文件"""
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


class EnhancedCustomerClassificationSystem:
    """增强版客户分类系统主类"""
    
    def __init__(self, n_customers: int = 1000, random_state: int = 42):
        """初始化增强版客户分类系统"""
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
        
        self.dbscan_labels: Optional[np.ndarray] = None
        self.dbscan_data: Optional[pd.DataFrame] = None
        
        self.churn_data: Optional[pd.DataFrame] = None
        self.clv_data: Optional[pd.DataFrame] = None
        self.high_value_data: Optional[pd.DataFrame] = None
        
        self.weights: Optional[Dict[str, float]] = None
        self.optimal_k: Optional[int] = None
        self.cluster_labels: Optional[Dict[int, str]] = None
        
        self._success_count = 0
        self._error_count = 0
        
        print("=" * 60)
        print("增强版客户分类系统初始化完成")
        print(f"生成客户数量: {n_customers}")
        print(f"随机种子: {random_state}")
        print(f"Matplotlib可用: {MATPLOTLIB_AVAILABLE}")
        print("=" * 60)
    
    def step1_data_loading(self) -> Optional[pd.DataFrame]:
        """步骤1: 数据加载"""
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
        """步骤2: 数据预处理（增强版，使用修复后的DataCleaner）"""
        print("\n" + "=" * 60)
        print("步骤2: 数据预处理（增强版）")
        print("=" * 60)
        
        try:
            if not validate_dataframe(self.raw_data, "原始数据"):
                print("错误: 原始数据无效，请先执行步骤1")
                self._error_count += 1
                return None
            
            print("\n--- 数据清洗（使用增强版DataCleaner）---")
            print("功能说明:")
            print("  - 自动识别受保护列（ID、日期、姓名等）")
            print("  - 不对受保护列进行数值填充")
            print("  - 安全处理众数为空的情况")
            print("  - 跟踪无效日期转换")
            
            cleaner = DataCleaner()
            
            self.cleaned_data, cleaning_stats = cleaner.clean(
                self.raw_data,
                remove_duplicates=True,
                handle_missing=True,
                exclude_protected_columns=True
            )
            
            if not validate_dataframe(self.cleaned_data, "清洗后数据"):
                self._error_count += 1
                return None
            
            print(f"\n清洗统计:")
            print(f"  原始行数: {cleaning_stats.get('原始行数', 'N/A')}")
            print(f"  清洗后行数: {cleaning_stats.get('清洗后行数', 'N/A')}")
            print(f"  受保护列: {cleaning_stats.get('受保护列', [])}")
            
            print("\n" + cleaner.get_cleaning_report())
            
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
        """步骤3: RFM模型特征计算"""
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
        """步骤4: 特征标准化"""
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
        """步骤5: 熵权法计算特征权重"""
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
        """步骤6: 确定最优聚类数K"""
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
        """步骤7: K-means聚类"""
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
    
    def step8_dbscan_clustering(self) -> Optional[pd.DataFrame]:
        """步骤8: DBSCAN聚类（新增功能）"""
        print("\n" + "=" * 60)
        print("步骤8: DBSCAN聚类（新增功能）")
        print("=" * 60)
        
        try:
            if not validate_dataframe(self.rfm_data, "RFM特征数据", ['R', 'F', 'M']):
                print("错误: RFM特征数据无效，请先执行步骤3")
                self._error_count += 1
                return None
            
            print("\n功能说明:")
            print("  - 自动确定最优eps参数（k-distance图）")
            print("  - 自动识别噪声点（标记为-1）")
            print("  - 与K-means结果对比")
            print("  - 自动识别高价值客户聚类")
            
            dbscan = DBSCANClustering()
            
            clustering_features = self.rfm_data[['R', 'F', 'M']].copy()
            
            print("\n自动确定最优eps参数...")
            optimal_eps = dbscan.find_optimal_eps(clustering_features, n_neighbors=5)
            print(f"最优eps参数: {optimal_eps:.4f}")
            
            print("\n执行DBSCAN聚类...")
            dbscan_model, self.dbscan_labels = dbscan.fit(clustering_features)
            
            print("\n" + dbscan.get_cluster_report())
            
            self.dbscan_data = self.rfm_data.copy()
            self.dbscan_data['DBSCAN_Cluster'] = self.dbscan_labels
            self.dbscan_data['Is_Noise'] = (self.dbscan_labels == -1)
            
            print("\n与K-means对比...")
            if self.clustered_data is not None and 'Cluster' in self.clustered_data.columns:
                comparison = dbscan.compare_with_kmeans(
                    clustering_features,
                    self.clustered_data['Cluster'].values,
                    self.rfm_data
                )
                
                print(f"\nDBSCAN聚类数: {comparison['DBSCAN']['聚类数']}")
                print(f"DBSCAN噪声数: {comparison['DBSCAN']['噪声数']}")
                print(f"K-means聚类数: {comparison['K-means']['聚类数']}")
                
                if '高价值客户识别' in comparison and comparison['高价值客户识别']:
                    print(f"\nDBSCAN识别的高价值客户: {comparison['高价值客户识别']}")
            
            print("\n使用DBSCAN自动识别高价值客户聚类...")
            high_value_clusters = dbscan.identify_high_value_clusters(
                self.rfm_data,
                value_threshold=55
            )
            
            print(f"\n高价值聚类识别结果:")
            print(f"  高价值聚类数量: {len(high_value_clusters['高价值聚类'])}")
            print(f"  高价值客户数量: {high_value_clusters['高价值客户数']}")
            print(f"  高价值客户占比: {high_value_clusters['高价值客户占比']}")
            
            if MATPLOTLIB_AVAILABLE:
                try:
                    print("\n生成DBSCAN可视化图表...")
                    if self.clustered_data is not None and 'Cluster' in self.clustered_data.columns:
                        dbscan.plot_dbscan_comparison(
                            clustering_features,
                            self.clustered_data['Cluster'].values,
                            save_path=os.path.join(FIGURES_DIR, 'dbscan_vs_kmeans.png')
                        )
                except Exception as e:
                    print(f"警告: DBSCAN可视化图表生成失败: {e}")
            
            dbscan_data_path = os.path.join(RESULTS_DIR, 'dbscan_clustered_data.csv')
            safe_save_dataframe(self.dbscan_data, dbscan_data_path)
            
            self._success_count += 1
            return self.dbscan_data
            
        except Exception as e:
            print(f"\n警告: DBSCAN聚类执行失败，继续后续步骤: {e}")
            traceback.print_exc()
            return None
    
    def step9_churn_prediction(self) -> Optional[pd.DataFrame]:
        """步骤9: 客户流失预测与生命周期分析（新增功能）"""
        print("\n" + "=" * 60)
        print("步骤9: 客户流失预测与生命周期分析（新增功能）")
        print("=" * 60)
        
        try:
            if self.clustered_data is None and self.rfm_data is None:
                print("错误: 没有可用数据用于流失预测")
                self._error_count += 1
                return None
            
            analysis_data = self.clustered_data if self.clustered_data is not None else self.rfm_data
            
            if not validate_dataframe(analysis_data, "分析数据", ['R', 'F', 'M']):
                self._error_count += 1
                return None
            
            print("\n功能说明:")
            print("  - 基于购买间隔计算流失概率")
            print("  - 5个风险等级：极低、低、中、高、极高")
            print("  - 4个生命周期阶段：活跃期、衰退期、休眠期、流失期")
            print("  - 预测客户生命周期价值(CLV)")
            print("  - 忠诚度评分和等级")
            print("  - 综合识别高价值客户")
            
            churn_predictor = ChurnPredictor()
            
            print("\n计算购买间隔统计...")
            interval_data = churn_predictor.calculate_purchase_intervals(
                analysis_data,
                customer_id_col='CustomerID' if 'CustomerID' in analysis_data.columns else analysis_data.columns[0]
            )
            
            print("\n计算流失概率...")
            self.churn_data = churn_predictor.calculate_churn_probability(interval_data)
            
            print("\n" + churn_predictor.get_churn_report())
            
            print("\n预测客户生命周期价值(CLV)...")
            self.clv_data = churn_predictor.predict_customer_lifetime(interval_data)
            
            print("\n综合识别高价值客户...")
            self.high_value_data = churn_predictor.identify_high_value_customers(
                analysis_data,
                self.churn_data,
                self.clv_data
            )
            
            print("\n高价值客户统计:")
            value_counts = self.high_value_data['ValueCategory'].value_counts()
            for category, count in value_counts.items():
                percentage = count / len(self.high_value_data) * 100
                print(f"  {category}: {count} 人 ({percentage:.2f}%)")
            
            if MATPLOTLIB_AVAILABLE:
                try:
                    print("\n生成流失风险可视化图表...")
                    churn_predictor.plot_churn_distribution(
                        self.churn_data,
                        save_path=os.path.join(FIGURES_DIR, 'churn_distribution.png')
                    )
                    
                    churn_predictor.plot_value_distribution(
                        self.high_value_data,
                        save_path=os.path.join(FIGURES_DIR, 'value_distribution.png')
                    )
                except Exception as e:
                    print(f"警告: 流失风险可视化图表生成失败: {e}")
            
            churn_data_path = os.path.join(RESULTS_DIR, 'churn_prediction.csv')
            safe_save_dataframe(self.churn_data, churn_data_path)
            
            clv_data_path = os.path.join(RESULTS_DIR, 'clv_prediction.csv')
            safe_save_dataframe(self.clv_data, clv_data_path)
            
            high_value_path = os.path.join(RESULTS_DIR, 'high_value_customers.csv')
            safe_save_dataframe(self.high_value_data, high_value_path)
            
            self._success_count += 1
            return self.churn_data
            
        except Exception as e:
            print(f"\n警告: 流失预测执行失败，继续后续步骤: {e}")
            traceback.print_exc()
            return None
    
    def step10_customer_analysis(self) -> Optional[pd.DataFrame]:
        """步骤10: 客户分析与画像生成"""
        print("\n" + "=" * 60)
        print("步骤10: 客户分析与画像生成")
        print("=" * 60)
        
        try:
            if not validate_dataframe(self.clustered_data, "聚类后数据"):
                print("错误: 聚类后数据无效，请先执行步骤7")
                self._error_count += 1
                return None
            
            required_cols = ['R', 'F', 'M', 'Cluster']
            if not validate_dataframe(self.clustered_data, "聚类后数据", required_cols):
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
    
    def run_full_pipeline(self, 
                         enable_dbscan: bool = True,
                         enable_churn: bool = True) -> Optional[pd.DataFrame]:
        """
        运行完整的客户分类流程（增强版）
        
        参数:
            enable_dbscan: 是否启用DBSCAN聚类
            enable_churn: 是否启用流失预测
            
        返回:
            带价值标签的最终数据，失败返回None
        """
        print("\n" + "#" * 60)
        print("#      增强版客户分类系统 - 完整流程执行")
        print("#" * 60)
        print(f"\n功能配置:")
        print(f"  - K-means聚类: 启用")
        print(f"  - DBSCAN聚类: {'启用' if enable_dbscan else '禁用'}")
        print(f"  - 流失预测: {'启用' if enable_churn else '禁用'}")
        
        start_time = datetime.now()
        
        print("\n" + "-" * 60)
        print("执行状态追踪:")
        print("-" * 60)
        
        steps = [
            ('数据加载', self.step1_data_loading),
            ('数据预处理', self.step2_data_preprocessing),
            ('RFM特征计算', self.step3_rfm_calculation),
            ('特征标准化', self.step4_feature_scaling),
            ('熵权法加权', self.step5_entropy_weighting),
            ('确定最优K', self.step6_optimal_k_determination),
            ('K-means聚类', self.step7_kmeans_clustering),
        ]
        
        if enable_dbscan:
            steps.append(('DBSCAN聚类', self.step8_dbscan_clustering))
        
        if enable_churn:
            steps.append(('流失预测', self.step9_churn_prediction))
        
        steps.append(('客户分析', self.step10_customer_analysis))
        
        for step_name, step_func in steps:
            try:
                result = step_func()
                if result is None and step_name in ['数据加载', '数据预处理', 'RFM特征计算']:
                    print(f"\n严重错误: {step_name}执行失败，无法继续")
                    return None
            except Exception as e:
                print(f"\n严重错误: {step_name}执行失败: {e}")
                traceback.print_exc()
                return None
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        print("\n" + "#" * 60)
        print("#           增强版客户分类系统 - 执行完成")
        print("#" * 60)
        print(f"\n开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"执行时长: {duration:.2f} 秒")
        print(f"\n步骤执行统计:")
        print(f"  成功步骤: {self._success_count}/{len(steps)}")
        print(f"  失败步骤: {self._error_count}")
        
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
        
        if self.churn_data is not None:
            print("\n" + "=" * 60)
            print("流失风险统计:")
            print("=" * 60)
            try:
                risk_stats = self.churn_data['RiskLevel'].value_counts()
                for level, count in risk_stats.items():
                    percentage = count / len(self.churn_data) * 100
                    print(f"  {level}风险: {count} 人 ({percentage:.2f}%)")
            except Exception as e:
                print(f"  无法生成统计: {e}")
        
        print("\n" + "=" * 60)
        print("输出文件位置:")
        print("=" * 60)
        print(f"  原始数据: {RAW_DATA_DIR}/")
        print(f"  处理数据: {PROCESSED_DATA_DIR}/")
        print(f"  结果数据: {RESULTS_DIR}/")
        if MATPLOTLIB_AVAILABLE:
            print(f"  图表文件: {FIGURES_DIR}/")
        
        print("\n" + "=" * 60)
        print("启动Web可视化看板:")
        print("=" * 60)
        print(f"  命令: python run_dashboard.py")
        print(f"  地址: http://127.0.0.1:5000/")
        
        return self.labeled_data


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='增强版客户分类系统 - 基于RFM模型和K-means/DBSCAN聚类算法',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例用法:
  python main_enhanced.py                          # 执行完整分析流程
  python main_enhanced.py --n-customers 2000       # 指定生成2000个客户
  python main_enhanced.py --no-dbscan              # 禁用DBSCAN聚类
  python main_enhanced.py --no-churn               # 禁用流失预测
  python run_dashboard.py                           # 启动Web可视化看板
        '''
    )
    
    parser.add_argument('--n-customers', type=int, default=1000,
                       help='生成的示例客户数量 (默认: 1000)')
    parser.add_argument('--random-state', type=int, default=42,
                       help='随机种子 (默认: 42)')
    parser.add_argument('--no-dbscan', action='store_true',
                       help='禁用DBSCAN聚类')
    parser.add_argument('--no-churn', action='store_true',
                       help='禁用流失预测')
    parser.add_argument('--dashboard', action='store_true',
                       help='启动Web可视化看板')
    
    args = parser.parse_args()
    
    if args.dashboard:
        print("启动Web可视化看板...")
        from web_app.dashboard import run_dashboard
        run_dashboard(debug=True)
        return
    
    print("\n" + "=" * 60)
    print("    增强版客户分类系统")
    print("    基于RFM模型和K-means/DBSCAN聚类算法")
    print("=" * 60)
    print("\n系统功能:")
    print("  1. 数据读取与预处理（增强版，自动识别受保护列）")
    print("  2. RFM模型特征计算")
    print("  3. 特征标准化与熵权法加权")
    print("  4. 手肘法与轮廓系数确定最优聚类数")
    print("  5. K-means聚类算法")
    print("  6. DBSCAN聚类算法（自动识别噪声和高价值客户）")
    print("  7. 客户流失预测与生命周期分析")
    print("  8. 客户群特征分析与画像生成")
    print("  9. Web可视化看板")
    
    print(f"\n配置参数:")
    print(f"  客户数量: {args.n_customers}")
    print(f"  随机种子: {args.random_state}")
    print(f"  DBSCAN聚类: {'禁用' if args.no_dbscan else '启用'}")
    print(f"  流失预测: {'禁用' if args.no_churn else '启用'}")
    
    print("\n" + "=" * 60)
    print("开始执行客户分类流程...")
    print("=" * 60)
    
    try:
        system = EnhancedCustomerClassificationSystem(
            n_customers=args.n_customers,
            random_state=args.random_state
        )
        
        result = system.run_full_pipeline(
            enable_dbscan=not args.no_dbscan,
            enable_churn=not args.no_churn
        )
        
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
