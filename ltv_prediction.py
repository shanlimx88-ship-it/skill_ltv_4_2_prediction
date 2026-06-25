#!/usr/bin/env python3
"""
Skill 4.2: LTV Prediction

基于早期行为预测用户生命周期价值
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 1. 数据生成
# ============================================================

def generate_sample_data(n_users: int = 3000, output_path: str = "sample_ltv_prediction_data.csv"):
    """
    生成用户早期行为 + 最终 LTV 数据
    """
    np.random.seed(42)
    start_date = datetime(2024, 1, 1)
    
    users = []
    
    for i in range(n_users):
        user_id = f"user_{i:05d}"
        signup_date = start_date + timedelta(days=np.random.randint(0, 30))
        
        # ===== 早期行为 (前7天) =====
        sessions_7d = np.random.poisson(3) + 1
        active_days_7d = min(sessions_7d, np.random.randint(1, 8))
        avg_depth_7d = np.random.gamma(2, 2) + 1
        advanced_features = np.random.poisson(1)
        has_hva = 1 if np.random.random() < 0.4 else 0
        adoption_rate = np.random.beta(2, 2)
        day1_return = 1 if np.random.random() < 0.4 else 0
        day7_return = 1 if np.random.random() < 0.3 else 0
        
        # ===== 用户属性 =====
        plan_type = np.random.choice(['free', 'pro', 'enterprise'], p=[0.6, 0.3, 0.1])
        primary_scenario = np.random.choice(['coding', 'writing', 'data_analysis', 'general_qa'], p=[0.25, 0.30, 0.20, 0.25])
        
        # ===== 最终 LTV (90天) =====
        base_ltv = 0
        base_ltv += sessions_7d * 2
        base_ltv += avg_depth_7d * 3
        base_ltv += advanced_features * 5
        base_ltv += has_hva * 8
        base_ltv += adoption_rate * 10
        base_ltv += day1_return * 5
        base_ltv += day7_return * 8
        
        if plan_type == 'pro':
            base_ltv += 15
        elif plan_type == 'enterprise':
            base_ltv += 30
        
        if primary_scenario == 'coding':
            base_ltv += 5
        elif primary_scenario == 'data_analysis':
            base_ltv += 8
        
        final_ltv = max(0, base_ltv + np.random.normal(0, 5))
        
        users.append({
            'user_id': user_id,
            'sessions_7d': sessions_7d,
            'active_days_7d': active_days_7d,
            'avg_depth_7d': round(avg_depth_7d, 1),
            'advanced_features': advanced_features,
            'has_hva': has_hva,
            'adoption_rate': round(adoption_rate, 2),
            'day1_return': day1_return,
            'day7_return': day7_return,
            'plan_type': plan_type,
            'primary_scenario': primary_scenario,
            'ltv_90d': round(final_ltv, 2)
        })
    
    df = pd.DataFrame(users)
    df.to_csv(output_path, index=False)
    print(f"✅ Sample data saved to: {output_path}")
    print(f"   Total users: {len(df)}")
    print(f"   Average LTV: ${df['ltv_90d'].mean():.2f}")
    return df


def load_data(file_path: str = "sample_ltv_prediction_data.csv"):
    if not os.path.exists(file_path):
        print("📊 Generating sample data...")
        generate_sample_data()
    return pd.read_csv(file_path)


# ============================================================
# 2. LTV 预测模型
# ============================================================

def prepare_features(df):
    """准备特征"""
    
    # 数值特征
    numeric_cols = [
        'sessions_7d', 'active_days_7d', 'avg_depth_7d',
        'advanced_features', 'has_hva', 'adoption_rate',
        'day1_return', 'day7_return'
    ]
    
    # 分类特征 - 先做 One-Hot Encoding
    categorical_cols = ['plan_type', 'primary_scenario']
    
    # 构建特征矩阵
    X = df[numeric_cols].copy()
    
    # 对分类变量进行 One-Hot Encoding
    X_encoded = pd.get_dummies(df[categorical_cols], prefix=categorical_cols, drop_first=True)
    
    # 合并数值特征和编码后的分类特征
    X = pd.concat([X, X_encoded], axis=1)
    
    y = df['ltv_90d']
    
    return X, y


def train_model(X, y):
    """训练随机森林模型"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    metrics = {
        'train_r2': r2_score(y_train, y_pred_train),
        'test_r2': r2_score(y_test, y_pred_test),
        'train_mae': mean_absolute_error(y_train, y_pred_train),
        'test_mae': mean_absolute_error(y_test, y_pred_test),
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test))
    }
    
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return {
        'model': model,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'y_pred_test': y_pred_test,
        'metrics': metrics,
        'feature_importance': feature_importance
    }


def predict_ltv(model, X, df):
    """对用户进行 LTV 预测"""
    predictions = model.predict(X)
    df['predicted_ltv'] = predictions
    return df


# ============================================================
# 3. HTML 报告生成
# ============================================================

def generate_html_report(results, df, output_path="output/ltv_prediction_report.html"):
    """生成 LTV 预测报告"""
    
    metrics = results['metrics']
    feature_importance = results['feature_importance']
    
    performance_cards = f"""
    <div class="stat-grid">
        <div class="stat-card"><div class="label">训练集 R²</div><div class="value">{metrics['train_r2']:.3f}</div></div>
        <div class="stat-card"><div class="label">测试集 R²</div><div class="value">{metrics['test_r2']:.3f}</div></div>
        <div class="stat-card"><div class="label">测试集 MAE</div><div class="value">${metrics['test_mae']:.2f}</div></div>
        <div class="stat-card"><div class="label">测试集 RMSE</div><div class="value">${metrics['test_rmse']:.2f}</div></div>
    </div>
    """
    
    importance_rows = ""
    for _, row in feature_importance.head(10).iterrows():
        pct = row['importance'] * 100
        importance_rows += f"""
        <tr>
            <td><code>{row['feature']}</code></td>
            <td>{pct:.1f}%</td>
        </tr>
        """
    
    pred_rows = ""
    sample_users = df.sample(min(20, len(df))).sort_values('ltv_90d', ascending=False)
    for _, row in sample_users.iterrows():
        pred_rows += f"""
        <tr>
            <td><code>{row['user_id']}</code></td>
            <td>${row['ltv_90d']:.2f}</td>
            <td>${row['predicted_ltv']:.2f}</td>
            <td>${row['predicted_ltv'] - row['ltv_90d']:+.2f}</td>
            <td>{(row['predicted_ltv'] - row['ltv_90d']) / row['ltv_90d'] * 100 if row['ltv_90d'] > 0 else 0:+.1f}%</td>
        </tr>
        """
    
    html = f'''<!DOCTYPE html>
<html lang="zh">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LTV 预测报告 | Skill 4.2</title>
    <style>
        *{{margin:0;padding:0;box-sizing:border-box}}
        body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#f0f2f5;padding:40px 20px}}
        .container{{max-width:1200px;margin:0 auto}}
        
        .header{{background:white;border-radius:20px;padding:30px;margin-bottom:30px;text-align:center;box-shadow:0 2px 10px rgba(0,0,0,0.08)}}
        .header h1{{color:#1a1a2e;font-size:2rem}}
        .header .subtitle{{color:#666;margin-top:8px}}
        
        .section{{background:white;border-radius:20px;padding:25px;margin-bottom:30px;box-shadow:0 2px 10px rgba(0,0,0,0.08)}}
        .section h2{{color:#1a1a2e;font-size:1.2rem;margin-bottom:20px;padding-bottom:10px;border-bottom:2px solid #667eea}}
        
        .stat-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:16px}}
        .stat-card{{background:#f8f9fa;padding:20px;border-radius:16px;text-align:center;border-top:4px solid #667eea}}
        .stat-card .label{{font-size:0.8rem;color:#888}}
        .stat-card .value{{font-size:1.5rem;font-weight:bold;color:#1a1a2e}}
        
        .table-wrapper{{overflow-x:auto}}
        table{{width:100%;border-collapse:collapse;font-size:0.9rem}}
        th,td{{padding:10px 14px;text-align:left;border-bottom:1px solid #eee}}
        th{{background:#f8f9fa;font-weight:600;color:#667eea}}
        tr:hover td{{background:#fafafa}}
        code{{background:#e8eaed;padding:2px 6px;border-radius:4px;font-size:0.85rem}}
        
        .definition-box{{background:#f0f4ff;padding:16px 20px;border-radius:12px;border-left:4px solid #667eea;margin-bottom:16px;line-height:1.8}}
        
        .footer{{text-align:center;padding:20px;color:#aaa;font-size:0.8rem}}
        
        @media(max-width:768px){{.stat-grid{{grid-template-columns:repeat(2,1fr)}}}}
    </style>
</head>
<body>
<div class="container">
    
    <div class="header">
        <h1>🔮 LTV 预测报告</h1>
        <div class="subtitle">基于早期行为预测用户生命周期价值</div>
    </div>
    
    <div class="section">
        <h2>📐 预测方法</h2>
        <div class="definition-box">
            <strong>模型</strong>：随机森林回归 (Random Forest Regressor)<br><br>
            <strong>预测窗口</strong>：使用 <strong>前7天</strong> 的用户行为预测 <strong>90天 LTV</strong><br><br>
            <strong>特征</strong>：会话数、活跃天数、会话深度、高级功能数、HVA完成、采纳率、Day1/Day7回访、计划类型、使用场景<br><br>
            <strong>评估指标</strong>：R² (拟合度) · MAE (平均绝对误差) · RMSE (均方根误差)
        </div>
    </div>
    
    <div class="section">
        <h2>📊 模型性能</h2>
        {performance_cards}
    </div>
    
    <div class="section">
        <h2>📈 特征重要性</h2>
        <div class="table-wrapper">
            <table>
                <thead><tr><th>特征</th><th>重要性</th></tr></thead>
                <tbody>{importance_rows}</tbody>
            </table>
        </div>
        <p style="margin-top:12px;font-size:0.9rem;color:#666;">
            📌 重要性越高，该特征对预测 LTV 的贡献越大
        </p>
    </div>
    
    <div class="section">
        <h2>📋 预测示例 (20个用户)</h2>
        <div class="table-wrapper">
            <table>
                <thead>
                    <tr>
                        <th>用户</th>
                        <th>实际 LTV</th>
                        <th>预测 LTV</th>
                        <th>误差</th>
                        <th>误差率</th>
                    </tr>
                </thead>
                <tbody>{pred_rows}</tbody>
            </table>
        </div>
    </div>
    
    <div class="footer">
        <p>Generated by Skill 4.2: LTV Prediction</p>
        <p>模型: 随机森林回归 · 特征: 前7天行为 → 预测90天 LTV</p>
    </div>
</div>
</body>
</html>'''
    
    os.makedirs('output', exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"✅ Report saved: {output_path}")
    return output_path


# ============================================================
# 4. 主函数
# ============================================================

def main():
    print("=" * 60)
    print("Skill 4.2: LTV Prediction")
    print("=" * 60)
    
    df = load_data()
    print(f"Loaded {len(df)} users")
    
    print("\n🔍 Preparing features...")
    X, y = prepare_features(df)
    print(f"   Features: {X.shape[1]}")
    
    print("\n🤖 Training model...")
    results = train_model(X, y)
    
    print("\n" + "-" * 50)
    print("MODEL PERFORMANCE")
    print("-" * 50)
    metrics = results['metrics']
    print(f"  Training R²: {metrics['train_r2']:.4f}")
    print(f"  Test R²:     {metrics['test_r2']:.4f}")
    print(f"  Test MAE:    ${metrics['test_mae']:.2f}")
    print(f"  Test RMSE:   ${metrics['test_rmse']:.2f}")
    
    print("\n📊 Feature Importance:")
    for _, row in results['feature_importance'].head(5).iterrows():
        print(f"  {row['feature']}: {row['importance']*100:.1f}%")
    
    print("\n🔮 Generating predictions...")
    df_with_pred = predict_ltv(results['model'], X, df)
    
    print("\n📄 Generating HTML report...")
    report_path = generate_html_report(results, df_with_pred)
    
    print("\n" + "=" * 60)
    print("✅ DONE!")
    print("=" * 60)
    print(f"\n📁 Open report: {report_path}")


if __name__ == "__main__":
    main()
