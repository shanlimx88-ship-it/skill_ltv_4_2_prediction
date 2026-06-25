# Skill 4.2: LTV Prediction / LTV 预测

---

## English

### Overview
Predict user Lifetime Value (LTV) using early behavioral data. This skill enables proactive interventions before users reach their full value potential.

### Why LTV Prediction?

| Use Case | Value |
|----------|-------|
| **Early Intervention** | Identify high-potential users early and guide them toward paying |
| **Resource Allocation** | Focus marketing/operations resources on high-LTV users |
| **Product Optimization** | Discover which early behaviors predict high LTV |
| **Growth Strategy** | Develop differentiated strategies for different LTV segments |

### How It Works

#### Features Used

| Category | Features |
|----------|----------|
| Usage Frequency | sessions_7d, active_days_7d |
| Usage Depth | avg_depth_7d |
| Feature Adoption | advanced_features, has_hva |
| Quality | adoption_rate |
| Retention Signals | day1_return, day7_return |
| User Attributes | plan_type, primary_scenario |

#### Model Details

| Aspect | Description |
|--------|-------------|
| Algorithm | Random Forest Regressor |
| Training Window | First 7 days of user activity |
| Prediction Target | 90-day LTV |
| Evaluation Metrics | R², MAE, RMSE |

### Quick Start

```bash
pip install pandas numpy scikit-learn jinja2 matplotlib seaborn
python3 ltv_prediction.py
open output/ltv_prediction_report.html
