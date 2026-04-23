# -*- coding: utf-8 -*-
"""
客户分类系统Web可视化看板
使用Flask创建交互式Web界面
"""

import os
import sys
import json
import traceback
from datetime import datetime
from typing import Optional, Dict, Any, List
from flask import Flask, render_template, jsonify, request

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.config import RESULTS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, FIGURES_DIR
from src.preprocessing import DataLoader
from src.analysis import ChurnPredictor

app = Flask(__name__)

app.config['SECRET_KEY'] = 'customer-classification-secret-key-2024'
app.config['DATA_DIR'] = RESULTS_DIR
app.config['CACHE_TYPE'] = 'simple'

dashboard_data: Dict[str, Any] = {}


def load_cached_data() -> Dict[str, Any]:
    """
    加载缓存的分析数据
    
    返回:
        数据字典
    """
    global dashboard_data
    
    if dashboard_data:
        return dashboard_data
    
    dashboard_data = {
        'loaded': False,
        'customer_data': None,
        'rfm_data': None,
        'clustered_data': None,
        'churn_data': None,
        'last_updated': None
    }
    
    try:
        final_data_path = os.path.join(RESULTS_DIR, 'final_customer_classification.csv')
        if os.path.exists(final_data_path):
            import pandas as pd
            dashboard_data['clustered_data'] = pd.read_csv(final_data_path)
            dashboard_data['loaded'] = True
            dashboard_data['last_updated'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    except Exception as e:
        print(f"警告: 加载缓存数据失败: {e}")
    
    return dashboard_data


def run_analysis_pipeline(n_customers: int = 1000) -> bool:
    """
    执行完整的分析流程
    
    参数:
        n_customers: 生成的客户数量
        
    返回:
        是否成功
    """
    global dashboard_data
    
    try:
        import pandas as pd
        import numpy as np
        
        from src.preprocessing import DataLoader, DataCleaner, OutlierDetector
        from src.rfm import RFMCalculator, FeatureScaler, EntropyWeight
        from src.clustering import ClusterOptimizer, KMeansClustering, DBSCANClustering
        from src.analysis import CustomerAnalyzer, ProfileGenerator, ChurnPredictor
        
        print("=" * 60)
        print("执行完整分析流程...")
        print("=" * 60)
        
        print("\n[1/8] 生成示例数据...")
        loader = DataLoader()
        raw_data = loader.generate_sample_data(n_customers=n_customers, random_state=42)
        dashboard_data['customer_data'] = raw_data
        
        print("\n[2/8] 数据清洗...")
        cleaner = DataCleaner()
        cleaned_data, clean_stats = cleaner.clean(
            raw_data,
            remove_duplicates=True,
            handle_missing=True,
            exclude_protected_columns=True
        )
        print(f"清洗完成: 原始={len(raw_data)}, 清洗后={len(cleaned_data)}")
        
        print("\n[3/8] RFM特征计算...")
        rfm_calculator = RFMCalculator()
        rfm_data = rfm_calculator.calculate_rfm(
            cleaned_data,
            customer_id_col='CustomerID',
            date_col='LastPurchaseDate',
            frequency_col='PurchaseFrequency',
            amount_col='TotalPurchaseAmount'
        )
        dashboard_data['rfm_data'] = rfm_data
        print("RFM特征计算完成")
        
        print("\n[4/8] 特征标准化...")
        scaler = FeatureScaler()
        scaled_data, _ = scaler.standardize(rfm_data[['R', 'F', 'M']])
        
        print("\n[5/8] 熵权法计算权重...")
        entropy = EntropyWeight()
        weights = entropy.calculate_weights(
            scaled_data,
            columns=['R', 'F', 'M'],
            is_benefit={'R': False, 'F': True, 'M': True}
        )
        print(f"特征权重: {weights}")
        
        weighted_data = entropy.apply_weights(scaled_data, weights)
        
        print("\n[6/8] K-means聚类...")
        optimizer = ClusterOptimizer()
        optimal_k = optimizer.find_optimal_k(
            weighted_data[['R_weighted', 'F_weighted', 'M_weighted']],
            min_clusters=2,
            max_clusters=8,
            method='combined'
        )
        print(f"最优聚类数: K={optimal_k}")
        
        kmeans = KMeansClustering()
        kmeans.fit(weighted_data[['R_weighted', 'F_weighted', 'M_weighted']], n_clusters=optimal_k)
        
        clustered_data = rfm_data.copy()
        clustered_data['Cluster'] = kmeans.labels
        
        print("\n[7/8] 客户画像生成...")
        profiler = ProfileGenerator()
        customer_profiles = profiler.generate_profiles(
            clustered_data,
            cluster_col='Cluster',
            rfm_cols=['R', 'F', 'M']
        )
        
        labeled_data = profiler.add_value_labels(clustered_data, 'Cluster')
        dashboard_data['clustered_data'] = labeled_data
        
        print("\n[8/8] 流失风险预测...")
        churn_predictor = ChurnPredictor()
        interval_data = churn_predictor.calculate_purchase_intervals(labeled_data)
        churn_data = churn_predictor.calculate_churn_probability(interval_data)
        clv_data = churn_predictor.predict_customer_lifetime(interval_data)
        
        dashboard_data['churn_data'] = churn_data
        dashboard_data['clv_data'] = clv_data
        
        high_value_data = churn_predictor.identify_high_value_customers(
            labeled_data, churn_data, clv_data
        )
        dashboard_data['high_value_data'] = high_value_data
        
        dashboard_data['loaded'] = True
        dashboard_data['last_updated'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        print("\n" + "=" * 60)
        print("分析流程执行完成！")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"错误: 分析流程执行失败: {e}")
        traceback.print_exc()
        return False


def get_summary_stats() -> Dict[str, Any]:
    """
    获取汇总统计数据
    
    返回:
        汇总统计字典
    """
    global dashboard_data
    
    stats = {
        'total_customers': 0,
        'clusters': {},
        'churn_risk': {},
        'value_distribution': {},
        'rfm_summary': {},
        'last_updated': dashboard_data.get('last_updated', 'N/A')
    }
    
    if dashboard_data.get('clustered_data') is not None:
        df = dashboard_data['clustered_data']
        stats['total_customers'] = int(len(df))
        
        if 'ValueLabel' in df.columns:
            value_counts = df['ValueLabel'].value_counts()
            stats['value_distribution'] = {
                str(k): int(v) for k, v in value_counts.items()
            }
        
        if 'Cluster' in df.columns:
            cluster_counts = df['Cluster'].value_counts().sort_index()
            stats['clusters'] = {
                f'Cluster_{k}': int(v) for k, v in cluster_counts.items()
            }
        
        for col in ['R', 'F', 'M']:
            if col in df.columns:
                stats['rfm_summary'][col] = {
                    'mean': float(df[col].mean()),
                    'median': float(df[col].median()),
                    'min': float(df[col].min()),
                    'max': float(df[col].max())
                }
    
    if dashboard_data.get('churn_data') is not None:
        churn_df = dashboard_data['churn_data']
        if 'RiskLevel' in churn_df.columns:
            risk_counts = churn_df['RiskLevel'].value_counts()
            stats['churn_risk'] = {
                str(k): int(v) for k, v in risk_counts.items()
            }
    
    return stats


def get_customer_details(customer_id: str) -> Optional[Dict[str, Any]]:
    """
    获取客户详细信息
    
    参数:
        customer_id: 客户ID
        
    返回:
        客户详情字典
    """
    global dashboard_data
    
    if dashboard_data.get('clustered_data') is None:
        return None
    
    df = dashboard_data['clustered_data']
    customer_match = df[df['CustomerID'] == customer_id]
    
    if customer_match.empty:
        return None
    
    customer = customer_match.iloc[0].to_dict()
    
    if dashboard_data.get('churn_data') is not None:
        churn_df = dashboard_data['churn_data']
        churn_match = churn_df[churn_df['CustomerID'] == customer_id]
        if not churn_match.empty:
            customer.update(churn_match.iloc[0].to_dict())
    
    if dashboard_data.get('clv_data') is not None:
        clv_df = dashboard_data['clv_data']
        clv_match = clv_df[clv_df['CustomerID'] == customer_id]
        if not clv_match.empty:
            customer.update(clv_match.iloc[0].to_dict())
    
    return customer


@app.route('/')
def index():
    """首页"""
    load_cached_data()
    stats = get_summary_stats()
    return render_template('index.html', stats=stats)


@app.route('/api/stats')
def api_stats():
    """获取统计数据API"""
    load_cached_data()
    stats = get_summary_stats()
    return jsonify(stats)


@app.route('/api/customers')
def api_customers():
    """获取客户列表API"""
    global dashboard_data
    
    load_cached_data()
    
    if dashboard_data.get('clustered_data') is None:
        return jsonify({'error': 'No data available'}), 404
    
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 50, type=int)
    search = request.args.get('search', '')
    cluster_filter = request.args.get('cluster', '')
    risk_filter = request.args.get('risk', '')
    value_filter = request.args.get('value', '')
    
    df = dashboard_data['clustered_data'].copy()
    
    if dashboard_data.get('churn_data') is not None:
        churn_df = dashboard_data['churn_data'][['CustomerID', 'RiskLevel', 'ChurnProbability']]
        df = df.merge(churn_df, on='CustomerID', how='left')
    
    if search:
        df = df[df['CustomerID'].str.contains(search, case=False, na=False)]
    
    if cluster_filter:
        try:
            cluster_num = int(cluster_filter)
            df = df[df['Cluster'] == cluster_num]
        except ValueError:
            pass
    
    if risk_filter and 'RiskLevel' in df.columns:
        df = df[df['RiskLevel'] == risk_filter]
    
    if value_filter and 'ValueLabel' in df.columns:
        df = df[df['ValueLabel'] == value_filter]
    
    total = len(df)
    
    start_idx = (page - 1) * per_page
    end_idx = start_idx + per_page
    paginated = df.iloc[start_idx:end_idx]
    
    customers = []
    for _, row in paginated.iterrows():
        customer = {
            'CustomerID': row.get('CustomerID', ''),
            'R': int(row.get('R', 0)) if pd.notna(row.get('R')) else 0,
            'F': int(row.get('F', 0)) if pd.notna(row.get('F')) else 0,
            'M': round(float(row.get('M', 0)), 2) if pd.notna(row.get('M')) else 0.0,
            'Cluster': int(row.get('Cluster', 0)) if pd.notna(row.get('Cluster')) else 0,
            'ValueLabel': row.get('ValueLabel', 'Unknown'),
            'RiskLevel': row.get('RiskLevel', 'Unknown'),
            'ChurnProbability': round(float(row.get('ChurnProbability', 0)), 4) if pd.notna(row.get('ChurnProbability')) else 0.0
        }
        customers.append(customer)
    
    return jsonify({
        'total': total,
        'page': page,
        'per_page': per_page,
        'customers': customers
    })


@app.route('/api/customer/<customer_id>')
def api_customer_detail(customer_id):
    """获取客户详情API"""
    customer = get_customer_details(customer_id)
    if customer is None:
        return jsonify({'error': 'Customer not found'}), 404
    
    for key, value in customer.items():
        if isinstance(value, float) and np.isnan(value):
            customer[key] = None
        elif isinstance(value, (np.int64, np.int32)):
            customer[key] = int(value)
        elif isinstance(value, (np.float64, np.float32)):
            customer[key] = float(value)
    
    return jsonify(customer)


@app.route('/api/run_analysis', methods=['POST'])
def api_run_analysis():
    """执行分析API"""
    try:
        data = request.get_json() or {}
        n_customers = data.get('n_customers', 1000)
        
        if not isinstance(n_customers, int) or n_customers < 10:
            return jsonify({'error': 'Invalid n_customers value'}), 400
        
        success = run_analysis_pipeline(n_customers)
        
        if success:
            return jsonify({
                'success': True,
                'message': 'Analysis completed successfully',
                'total_customers': dashboard_data.get('total_customers', 0),
                'last_updated': dashboard_data.get('last_updated')
            })
        else:
            return jsonify({'error': 'Analysis failed'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/churn_distribution')
def api_churn_distribution():
    """获取流失风险分布API"""
    global dashboard_data
    
    load_cached_data()
    
    if dashboard_data.get('churn_data') is None:
        return jsonify({'error': 'No churn data available'}), 404
    
    churn_df = dashboard_data['churn_data']
    
    risk_order = ['极低', '低', '中', '高', '极高']
    distribution = {}
    for level in risk_order:
        if 'RiskLevel' in churn_df.columns:
            count = len(churn_df[churn_df['RiskLevel'] == level])
            distribution[level] = int(count)
        else:
            distribution[level] = 0
    
    return jsonify(distribution)


@app.route('/api/cluster_summary')
def api_cluster_summary():
    """获取聚类汇总API"""
    global dashboard_data
    
    load_cached_data()
    
    if dashboard_data.get('clustered_data') is None:
        return jsonify({'error': 'No data available'}), 404
    
    df = dashboard_data['clustered_data']
    
    cluster_summary = {}
    
    if 'Cluster' in df.columns:
        for cluster in sorted(df['Cluster'].unique()):
            cluster_data = df[df['Cluster'] == cluster]
            
            value_labels = cluster_data.get('ValueLabel', pd.Series())
            value_dist = {}
            if not value_labels.empty:
                for label, count in value_labels.value_counts().items():
                    value_dist[str(label)] = int(count)
            
            cluster_summary[f'Cluster_{cluster}'] = {
                'count': int(len(cluster_data)),
                'avg_R': float(cluster_data['R'].mean()) if 'R' in cluster_data.columns else 0,
                'avg_F': float(cluster_data['F'].mean()) if 'F' in cluster_data.columns else 0,
                'avg_M': float(cluster_data['M'].mean()) if 'M' in cluster_data.columns else 0,
                'value_distribution': value_dist
            }
    
    return jsonify(cluster_summary)


@app.route('/dashboard')
def dashboard():
    """看板页面"""
    load_cached_data()
    stats = get_summary_stats()
    return render_template('dashboard.html', stats=stats)


@app.route('/customers')
def customers_page():
    """客户列表页面"""
    load_cached_data()
    return render_template('customers.html')


@app.route('/analysis')
def analysis_page():
    """分析页面"""
    load_cached_data()
    return render_template('analysis.html')


def run_dashboard(host: str = '127.0.0.1', port: int = 5000, debug: bool = False):
    """
    启动Web看板
    
    参数:
        host: 主机地址
        port: 端口号
        debug: 是否启用调试模式
    """
    print("=" * 60)
    print("客户分类系统 - Web可视化看板")
    print("=" * 60)
    print(f"\n启动地址: http://{host}:{port}")
    print(f"可用页面:")
    print(f"  - 首页: http://{host}:{port}/")
    print(f"  - 看板: http://{host}:{port}/dashboard")
    print(f"  - 客户列表: http://{host}:{port}/customers")
    print(f"  - 分析页面: http://{host}:{port}/analysis")
    print("\n按 Ctrl+C 停止服务器")
    print("=" * 60)
    
    app.run(host=host, port=port, debug=debug, threaded=True)


if __name__ == '__main__':
    run_dashboard(debug=True)
