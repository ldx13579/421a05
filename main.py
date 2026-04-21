# -*- coding: utf-8 -*-
"""
客户分类系统主程序
基于RFM模型和K-means聚类算法的客户分类系统
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, Dict, Any

# 添加项目根目录到Python路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing import DataLoader, DataCleaner, OutlierDetector
from src.rfm import RFMCalculator, FeatureScaler, EntropyWeight
from src.clustering import ClusterOptimizer, KMeansClustering
from src.analysis import CustomerAnalyzer, ProfileGenerator
from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, RESULTS_DIR


class CustomerClassificationSystem:
    """客户分类系统主类"""
    
    def __init__(self, n_customers: int = 1000, random_state: int = 42):
        """
        初始化客户分类系统
        
        参数:
            n_customers: 生成的示例客户数量
            random_state: 随机种子
        """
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
        
        print("=" * 60)
        print("客户分类系统初始化完成")
        print(f"生成客户数量: {n_customers}")
        print(f"随机种子: {random_state}")
        print("=" * 60)
    
    def step1_data_loading(self) -> pd.DataFrame:
        """
        步骤1: 数据加载
        
        返回:
            加载的原始数据
        """
        print("\n" + "=" * 60)
        print("步骤1: 数据加载")
        print("=" * 60)
        
        loader = DataLoader()
        
        print(f"\n正在生成 {self.n_customers} 条示例客户数据...")
        self.raw_data = loader.generate_sample_data(
            n_customers=self.n_customers,
            random_state=self.random_state
        )
        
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
        self.raw_data.to_csv(raw_data_path, index=False, encoding='utf-8-sig')
        print(f"\n原始数据已保存至: {raw_data_path}")
        
        return self.raw_data
    
    def step2_data_preprocessing(self) -> pd.DataFrame:
        """
        步骤2: 数据预处理（清洗、缺失值处理、异常值剔除）
        
        返回:
            预处理后的数据
        """
        print("\n" + "=" * 60)
        print("步骤2: 数据预处理")
        print("=" * 60)
        
        if self.raw_data is None:
            raise ValueError("请先执行步骤1: 数据加载")
        
        print("\n--- 数据清洗 ---")
        cleaner = DataCleaner()
        self.cleaned_data, cleaning_stats = cleaner.clean(
            self.raw_data,
            remove_duplicates=True,
            handle_missing=True
        )
        
        print(f"\n清洗统计:")
        print(f"  原始行数: {cleaning_stats.get('原始行数', 'N/A')}")
        print(f"  清洗后行数: {cleaning_stats.get('清洗后行数', 'N/A')}")
        print(f"  移除行数: {cleaning_stats.get('总行数变化', 'N/A')}")
        
        print("\n--- 异常值检测与剔除 ---")
        detector = OutlierDetector()
        
        numeric_cols = ['TotalPurchaseAmount', 'PurchaseFrequency']
        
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
        
        print(f"\n异常值处理后:")
        print(f"  原始行数: {outlier_stats.get('原始行数', 'N/A')}")
        print(f"  移除后行数: {outlier_stats.get('移除后行数', 'N/A')}")
        
        processed_data_path = os.path.join(PROCESSED_DATA_DIR, 'processed_customer_data.csv')
        self.cleaned_data.to_csv(processed_data_path, index=False, encoding='utf-8-sig')
        print(f"\n预处理后数据已保存至: {processed_data_path}")
        
        return self.cleaned_data
    
    def step3_rfm_calculation(self) -> pd.DataFrame:
        """
        步骤3: RFM模型特征计算
        
        返回:
            RFM特征数据
        """
        print("\n" + "=" * 60)
        print("步骤3: RFM模型特征计算")
        print("=" * 60)
        
        if self.cleaned_data is None:
            raise ValueError("请先执行步骤2: 数据预处理")
        
        calculator = RFMCalculator()
        
        print("\n计算RFM特征...")
        self.rfm_data = calculator.calculate_rfm(
            self.cleaned_data,
            customer_id_col='CustomerID',
            date_col='LastPurchaseDate',
            frequency_col='PurchaseFrequency',
            amount_col='TotalPurchaseAmount'
        )
        
        print("\nRFM特征统计:")
        print(calculator.get_rfm_report())
        
        print("\nRFM数据前5行:")
        print(self.rfm_data.head())
        
        rfm_data_path = os.path.join(PROCESSED_DATA_DIR, 'rfm_features.csv')
        self.rfm_data.to_csv(rfm_data_path, index=False, encoding='utf-8-sig')
        print(f"\nRFM特征数据已保存至: {rfm_data_path}")
        
        return self.rfm_data
    
    def step4_feature_scaling(self) -> pd.DataFrame:
        """
        步骤4: 特征标准化
        
        返回:
            标准化后的数据
        """
        print("\n" + "=" * 60)
        print("步骤4: 特征标准化")
        print("=" * 60)
        
        if self.rfm_data is None:
            raise ValueError("请先执行步骤3: RFM特征计算")
        
        scaler = FeatureScaler()
        
        rfm_features = self.rfm_data[['R', 'F', 'M']].copy()
        
        print("\n使用Z-score标准化...")
        self.scaled_data, _ = scaler.standardize(rfm_features)
        
        print("\n标准化后数据统计:")
        print(self.scaled_data.describe())
        
        print("\n标准化后数据前5行:")
        print(self.scaled_data.head())
        
        scaled_data_path = os.path.join(PROCESSED_DATA_DIR, 'scaled_features.csv')
        self.scaled_data.to_csv(scaled_data_path, index=False, encoding='utf-8-sig')
        print(f"\n标准化后数据已保存至: {scaled_data_path}")
        
        return self.scaled_data
    
    def step5_entropy_weighting(self) -> pd.DataFrame:
        """
        步骤5: 熵权法计算特征权重
        
        返回:
            加权后的数据
        """
        print("\n" + "=" * 60)
        print("步骤5: 熵权法计算特征权重")
        print("=" * 60)
        
        if self.scaled_data is None:
            raise ValueError("请先执行步骤4: 特征标准化")
        
        entropy = EntropyWeight()
        
        print("\n计算熵权...")
        print("注意: R值越小越好（最近购买），属于成本型指标")
        self.weights = entropy.calculate_weights(
            self.scaled_data,
            columns=['R', 'F', 'M'],
            is_benefit={'R': False, 'F': True, 'M': True}
        )
        
        print("\n" + entropy.get_weight_report())
        
        print("\n应用权重到特征...")
        self.weighted_data = entropy.apply_weights(self.scaled_data, self.weights)
        
        print("\n加权后数据前5行:")
        print(self.weighted_data.head())
        
        weighted_data_path = os.path.join(PROCESSED_DATA_DIR, 'weighted_features.csv')
        self.weighted_data.to_csv(weighted_data_path, index=False, encoding='utf-8-sig')
        print(f"\n加权后数据已保存至: {weighted_data_path}")
        
        return self.weighted_data
    
    def step6_optimal_k_determination(self) -> int:
        """
        步骤6: 确定最优聚类数K
        
        返回:
            最优聚类数K
        """
        print("\n" + "=" * 60)
        print("步骤6: 确定最优聚类数K")
        print("=" * 60)
        
        if self.weighted_data is None:
            raise ValueError("请先执行步骤5: 熵权法加权")
        
        clustering_features = self.weighted_data[['R_weighted', 'F_weighted', 'M_weighted']]
        
        optimizer = ClusterOptimizer()
        
        print("\n使用手肘法和轮廓系数确定最优K值...")
        self.optimal_k = optimizer.find_optimal_k(
            clustering_features,
            min_clusters=2,
            max_clusters=8,
            method='combined'
        )
        
        print("\n" + optimizer.get_optimization_report())
        
        print("\n生成可视化图表...")
        optimizer.plot_elbow_method()
        optimizer.plot_silhouette_scores()
        
        print(f"\n最优聚类数 K = {self.optimal_k}")
        
        return self.optimal_k
    
    def step7_kmeans_clustering(self) -> pd.DataFrame:
        """
        步骤7: K-means聚类
        
        返回:
            聚类后的数据
        """
        print("\n" + "=" * 60)
        print("步骤7: K-means聚类")
        print("=" * 60)
        
        if self.weighted_data is None:
            raise ValueError("请先执行步骤5: 熵权法加权")
        
        if self.optimal_k is None:
            raise ValueError("请先执行步骤6: 确定最优聚类数")
        
        clustering_features = self.weighted_data[['R_weighted', 'F_weighted', 'M_weighted']]
        
        print(f"\n执行K-means聚类 (K={self.optimal_k})...")
        kmeans = KMeansClustering()
        kmeans.fit(clustering_features, n_clusters=self.optimal_k)
        
        print("\n" + kmeans.get_clustering_report())
        
        print("\n合并聚类标签到原始数据...")
        self.clustered_data = self.rfm_data.copy()
        self.clustered_data['Cluster'] = kmeans.labels
        
        print("\n聚类后数据前5行:")
        print(self.clustered_data.head())
        
        print("\n生成可视化图表...")
        kmeans.plot_clusters_2d(self.clustered_data, 'R', 'F')
        kmeans.plot_clusters_2d(self.clustered_data, 'R', 'M')
        kmeans.plot_clusters_2d(self.clustered_data, 'F', 'M')
        kmeans.plot_cluster_heatmap()
        kmeans.plot_cluster_distribution()
        
        clustered_data_path = os.path.join(RESULTS_DIR, 'clustered_data.csv')
        self.clustered_data.to_csv(clustered_data_path, index=False, encoding='utf-8-sig')
        print(f"\n聚类后数据已保存至: {clustered_data_path}")
        
        return self.clustered_data
    
    def step8_customer_analysis(self) -> pd.DataFrame:
        """
        步骤8: 客户分析与画像生成
        
        返回:
            带价值标签的最终数据
        """
        print("\n" + "=" * 60)
        print("步骤8: 客户分析与画像生成")
        print("=" * 60)
        
        if self.clustered_data is None:
            raise ValueError("请先执行步骤7: K-means聚类")
        
        print("\n--- 聚类特征分析 ---")
        analyzer = CustomerAnalyzer()
        
        analysis_results = analyzer.analyze_clusters(
            self.clustered_data,
            cluster_col='Cluster',
            feature_cols=['R', 'F', 'M']
        )
        
        print("\n" + analyzer.get_analysis_report())
        
        print("\n生成分析可视化图表...")
        analyzer.plot_cluster_comparison(self.clustered_data, 'Cluster', ['R', 'F', 'M'])
        analyzer.plot_feature_distribution(self.clustered_data, 'Cluster', ['R', 'F', 'M'])
        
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
        
        print("\n生成客户价值矩阵...")
        profiler.plot_customer_value_matrix()
        
        print("\n导出客户画像报告...")
        profiler.export_profiles()
        
        final_data_path = os.path.join(RESULTS_DIR, 'final_customer_classification.csv')
        self.labeled_data.to_csv(final_data_path, index=False, encoding='utf-8-sig')
        print(f"\n最终分类结果已保存至: {final_data_path}")
        
        return self.labeled_data
    
    def run_full_pipeline(self) -> pd.DataFrame:
        """
        运行完整的客户分类流程
        
        返回:
            带价值标签的最终数据
        """
        print("\n" + "#" * 60)
        print("#           客户分类系统 - 完整流程执行")
        print("#" * 60)
        
        start_time = datetime.now()
        
        self.step1_data_loading()
        self.step2_data_preprocessing()
        self.step3_rfm_calculation()
        self.step4_feature_scaling()
        self.step5_entropy_weighting()
        self.step6_optimal_k_determination()
        self.step7_kmeans_clustering()
        self.step8_customer_analysis()
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        print("\n" + "#" * 60)
        print("#           客户分类系统 - 执行完成")
        print("#" * 60)
        print(f"\n开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"执行时长: {duration:.2f} 秒")
        
        print("\n" + "=" * 60)
        print("最终客户分类统计:")
        print("=" * 60)
        if self.labeled_data is not None:
            classification_stats = self.labeled_data.groupby(['Cluster', 'ValueLabel']).size()
            for (cluster, label), count in classification_stats.items():
                percentage = count / len(self.labeled_data) * 100
                print(f"  Cluster {cluster} ({label}): {count} 个客户 ({percentage:.2f}%)")
        
        print("\n" + "=" * 60)
        print("输出文件位置:")
        print("=" * 60)
        print(f"  原始数据: {RAW_DATA_DIR}/")
        print(f"  处理数据: {PROCESSED_DATA_DIR}/")
        print(f"  结果数据: {RESULTS_DIR}/")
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
    
    system = CustomerClassificationSystem(n_customers=1000, random_state=42)
    system.run_full_pipeline()
    
    print("\n" + "=" * 60)
    print("系统执行完成！感谢使用客户分类系统。")
    print("=" * 60)


if __name__ == '__main__':
    main()
