# -*- coding: utf-8 -*-
"""
============================================================
  METRO TRAFFIC VOLUME PREDICTOR
  Author  : Nimra
  File    : traffic_app.py

  HOW TO RUN:
    1. Install dependencies:
       pip install flask numpy pandas scikit-learn seaborn matplotlib

    2. Place your dataset at the path below (or update CSV_PATH)

    3. Run:
       python traffic_app.py

    4. Open browser at:
       http://127.0.0.1:5000
============================================================
"""

# ============================================================
# SECTION 1 — IMPORTS
# ============================================================
import os
import io
import base64
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')          # non-interactive backend (required for Flask)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model    import LinearRegression
from sklearn.ensemble        import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_val_score
from sklearn.metrics         import mean_absolute_error, mean_squared_error, r2_score
from sklearn.feature_selection import f_regression
from flask                   import Flask, request, jsonify, render_template_string

warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid")

# ============================================================
# SECTION 2 — CONFIGURATION
# ============================================================
CSV_PATH   = "G:/Project AI/Metro_Interstate_Traffic_Volume_train.csv"
PORT       = 5000
DEBUG      = True

# ============================================================
# SECTION 3 — DATA LOADING & CLEANING
# ============================================================
def load_and_clean(path):
    df = pd.read_csv(path)

    df['holiday'] = df['holiday'].fillna('None')
    df = df.dropna()
    df = df.drop_duplicates()

    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])

    df['date_time'] = pd.to_datetime(df['date_time'], errors='coerce')
    df = df.dropna(subset=['date_time'])

    df = df.rename(columns={
        'temp'          : 'Temperature(K)',
        'rain_1h'       : 'Rain_mm',
        'snow_1h'       : 'Snow_mm',
        'clouds_all'    : 'Cloud_Coverage_Pct',
        'weather_main'  : 'Weather_Category',
        'traffic_volume': 'Traffic_Volume'
    })

    print(f"[DATA] Loaded {len(df):,} rows after cleaning.")
    return df


# ============================================================
# SECTION 4 — FEATURE EXTRACTION & ENGINEERING
# ============================================================
def engineer_features(df):
    df['hour']  = df['date_time'].dt.hour
    df['day']   = df['date_time'].dt.dayofweek
    df['month'] = df['date_time'].dt.month

    day_map = {0:'Mon',1:'Tue',2:'Wed',3:'Thu',4:'Fri',5:'Sat',6:'Sun'}
    df['Day_Name'] = df['day'].map(day_map)

    df['is_rush_hour'] = df['hour'].apply(lambda x: 1 if x in [7,8,9,16,17,18] else 0)
    df['is_weekend']   = df['day'].apply(lambda x: 1 if x >= 5 else 0)

    return df


# ============================================================
# SECTION 5 — LOG TRANSFORMATION
# ============================================================
def apply_log_transform(df):
    df['Traffic_Volume'] = np.log1p(df['Traffic_Volume'])
    print("[TRANSFORM] Applied log1p to Traffic_Volume to reduce skewness.")
    return df


# ============================================================
# SECTION 6 — MODEL PREPARATION
# ============================================================
def prepare_model_data(df):
    df_model = df.copy()
    df_model = df_model.drop(columns=['date_time', 'Day_Name'])
    df_model = pd.get_dummies(df_model, drop_first=True)

    X = df_model.drop('Traffic_Volume', axis=1)
    y = df_model['Traffic_Volume']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"[MODEL] Train: {len(X_train):,} | Test: {len(X_test):,} samples")
    return X, y, X_train, X_test, y_train, y_test, df_model


# ============================================================
# SECTION 7 — TRAIN LINEAR REGRESSION
# ============================================================
def train_linear_regression(X_train, X_test, y_train, y_test):
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)

    metrics = {
        'r2'      : r2_score(y_test, y_pred),
        'mae'     : mean_absolute_error(y_test, y_pred),
        'mse'     : mean_squared_error(y_test, y_pred),
        'rmse'    : np.sqrt(mean_squared_error(y_test, y_pred)),
        'train_r2': r2_score(y_train, lr.predict(X_train))
    }
    print(f"[LR]  R²={metrics['r2']:.4f}  MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}")
    return lr, y_pred, metrics


# ============================================================
# SECTION 8 — TRAIN RANDOM FOREST (with GridSearchCV)
# ============================================================
def train_random_forest(X_train, X_test, y_train, y_test):
    rf = RandomForestRegressor(random_state=42)

    param_grid = {
        'n_estimators'   : [50, 100],
        'max_depth'      : [10, 20, None],
        'min_samples_split': [2, 5]
    }

    print("[RF]  Running GridSearchCV (this may take a few minutes)…")
    grid = GridSearchCV(rf, param_grid, cv=3, scoring='r2', n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)

    best_rf = grid.best_estimator_
    y_pred  = best_rf.predict(X_test)

    metrics = {
        'r2'        : r2_score(y_test, y_pred),
        'mae'       : mean_absolute_error(y_test, y_pred),
        'mse'       : mean_squared_error(y_test, y_pred),
        'rmse'      : np.sqrt(mean_squared_error(y_test, y_pred)),
        'train_r2'  : r2_score(y_train, best_rf.predict(X_train)),
        'best_params': grid.best_params_
    }
    print(f"[RF]  R²={metrics['r2']:.4f}  MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}")
    print(f"[RF]  Best params: {metrics['best_params']}")
    return best_rf, y_pred, metrics


# ============================================================
# SECTION 9 — FEATURE IMPORTANCE & F-SCORES
# ============================================================
def compute_feature_importance(best_rf, X_train, y_train, X):
    importance = pd.Series(
        best_rf.feature_importances_, index=X.columns
    ).sort_values(ascending=False)

    f_scores, p_values = f_regression(X_train, y_train)
    f_df = pd.DataFrame({
        'Feature': X.columns,
        'F-Score': f_scores,
        'p-value': p_values
    }).sort_values(by='F-Score', ascending=False)

    print("\n[FEATURES] Top 5 by importance:")
    print(importance.head(5).to_string())
    return importance, f_df


# ============================================================
# SECTION 10 — K-FOLD CROSS VALIDATION
# ============================================================
def cross_validate_models(lr, best_rf, X, y):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    cv_lr = cross_val_score(lr,      X, y, cv=kf, scoring='r2')
    cv_rf = cross_val_score(best_rf, X, y, cv=kf, scoring='r2')

    print(f"\n[CV] LR  mean={cv_lr.mean():.4f}  std={cv_lr.std():.4f}")
    print(f"[CV] RF  mean={cv_rf.mean():.4f}  std={cv_rf.std():.4f}")
    return cv_lr, cv_rf


# ============================================================
# SECTION 11 — OVERFITTING DIAGNOSIS
# ============================================================
def diagnose_overfitting(lr_metrics, rf_metrics):
    results = {}
    for name, m in [('Linear Regression', lr_metrics), ('Random Forest', rf_metrics)]:
        gap = m['train_r2'] - m['r2']
        if gap > 0.1:
            status = f"Likely OVERFITTING (gap={gap:.4f})"
        elif m['train_r2'] < 0.5:
            status = f"Likely UNDERFITTING (train R²={m['train_r2']:.4f})"
        else:
            status = f"Good fit (gap={gap:.4f})"
        results[name] = status
        print(f"[FIT] {name}: {status}")
    return results


# ============================================================
# SECTION 12 — BASELINE vs ENGINEERED FEATURES
# ============================================================
def baseline_vs_engineered(df_model, best_rf, X, y, y_test, y_pred_rf):
    baseline_cols = ['Temperature(K)', 'Rain_mm', 'Snow_mm', 'Cloud_Coverage_Pct']
    weather_cols  = [c for c in df_model.columns if c.startswith('Weather_Category')]
    holiday_cols  = [c for c in df_model.columns if c.startswith('holiday')]

    X_baseline = df_model[baseline_cols + weather_cols + holiday_cols]
    Xb_train, Xb_test, yb_train, yb_test = train_test_split(
        X_baseline, y, test_size=0.2, random_state=42
    )

    rf_base = RandomForestRegressor(
        n_estimators=best_rf.n_estimators,
        max_depth=best_rf.max_depth,
        min_samples_split=best_rf.min_samples_split,
        random_state=42
    )
    rf_base.fit(Xb_train, yb_train)
    r2_base  = r2_score(yb_test, rf_base.predict(Xb_test))
    mae_base = mean_absolute_error(yb_test, rf_base.predict(Xb_test))
    r2_eng   = r2_score(y_test, y_pred_rf)
    mae_eng  = mean_absolute_error(y_test, y_pred_rf)

    print(f"\n[BASELINE] R²={r2_base:.4f}  MAE={mae_base:.4f}")
    print(f"[ENGINEERED] R²={r2_eng:.4f}  MAE={mae_eng:.4f}")
    print(f"[IMPROVEMENT] R² +{r2_eng - r2_base:.4f}  MAE -{mae_base - mae_eng:.4f}")

    return {
        'r2_base': r2_base, 'mae_base': mae_base,
        'r2_eng' : r2_eng,  'mae_eng' : mae_eng
    }


# ============================================================
# SECTION 13 — PREDICT SINGLE SAMPLE (used by Flask API)
# ============================================================
def predict_single(model, X_columns, input_dict):
    """
    input_dict keys:
        hour, day, month, Temperature(K), Rain_mm, Snow_mm,
        Cloud_Coverage_Pct, Weather_Category, holiday
    Returns raw (expm1) traffic volume.
    """
    row = {col: 0 for col in X_columns}

    # Numeric features
    for key in ['hour','day','month','Temperature(K)','Rain_mm','Snow_mm','Cloud_Coverage_Pct']:
        if key in row:
            row[key] = float(input_dict.get(key, 0))

    # Derived features
    hour = int(input_dict.get('hour', 0))
    day  = int(input_dict.get('day',  0))
    row['is_rush_hour'] = 1 if hour in [7,8,9,16,17,18] else 0
    row['is_weekend']   = 1 if day >= 5 else 0

    # One-hot: Weather_Category
    wcat = input_dict.get('Weather_Category', 'Clear')
    wcol = f'Weather_Category_{wcat}'
    if wcol in row:
        row[wcol] = 1

    # One-hot: holiday
    hol  = input_dict.get('holiday', 'None')
    hcol = f'holiday_{hol}'
    if hcol in row:
        row[hcol] = 1

    X_input = pd.DataFrame([row])[X_columns]
    log_pred = model.predict(X_input)[0]
    return float(np.expm1(log_pred))


# ============================================================
# SECTION 14 — HELPER: FIGURE → BASE64 PNG
# ============================================================
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110,
                bbox_inches='tight', facecolor='#07080d')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


# ============================================================
# SECTION 15 — GENERATE ALL EDA / MODEL CHARTS AS BASE64
# ============================================================
def generate_charts(df, feature_importance, lr_metrics, rf_metrics,
                    cv_lr, cv_rf, X, y_test, y_pred_lr, y_pred_rf, baseline):

    charts = {}
    plt.style.use('dark_background')
    ACCENT  = '#00e5ff'
    ACCENT2 = '#ff5f57'
    ACCENT3 = '#a78bfa'

    # -- Hourly avg traffic --
    fig, ax = plt.subplots(figsize=(9,3.5))
    hourly = df.groupby('hour')['Traffic_Volume'].mean()
    ax.plot(hourly.index, hourly.values, color=ACCENT, marker='o', lw=2)
    ax.fill_between(hourly.index, hourly.values, alpha=0.15, color=ACCENT)
    ax.set_title("Average Traffic Volume by Hour", color='white')
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['hourly'] = fig_to_b64(fig); plt.close(fig)

    # -- Daily traffic --
    fig, ax = plt.subplots(figsize=(9,3.5))
    day_order = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
    day_avg   = df.groupby('Day_Name')['Traffic_Volume'].mean().reindex(day_order)
    colors    = [ACCENT if v > day_avg.mean() else ACCENT3 for v in day_avg]
    ax.bar(day_avg.index, day_avg.values, color=colors)
    ax.set_title("Traffic Volume by Day of Week", color='white')
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['daily'] = fig_to_b64(fig); plt.close(fig)

    # -- Monthly traffic --
    fig, ax = plt.subplots(figsize=(9,3.5))
    monthly = df.groupby('month')['Traffic_Volume'].mean()
    ax.plot(monthly.index, monthly.values, color=ACCENT3, marker='s', lw=2)
    ax.fill_between(monthly.index, monthly.values, alpha=0.15, color=ACCENT3)
    ax.set_title("Average Traffic Volume by Month", color='white')
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['monthly'] = fig_to_b64(fig); plt.close(fig)

    # -- Correlation heatmap --
    fig, ax = plt.subplots(figsize=(9,6))
    corr = df.select_dtypes(include=['number']).corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                linewidths=0.5, ax=ax, annot_kws={'size':7})
    ax.set_title("Correlation Matrix", color='white')
    fig.patch.set_facecolor('#07080d')
    charts['heatmap'] = fig_to_b64(fig); plt.close(fig)

    # -- R2 comparison --
    fig, ax = plt.subplots(figsize=(6,3.5))
    models  = ['Linear Regression', 'Random Forest']
    r2vals  = [lr_metrics['r2'], rf_metrics['r2']]
    bars = ax.bar(models, r2vals, color=[ACCENT2, ACCENT], width=0.4)
    ax.set_ylim(0, 1); ax.set_title("R² Comparison", color='white')
    for b, v in zip(bars, r2vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.01, f'{v:.4f}',
                ha='center', color='white', fontsize=9)
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['r2'] = fig_to_b64(fig); plt.close(fig)

    # -- MAE / RMSE --
    fig, axes = plt.subplots(1, 2, figsize=(9,3.5))
    for ax, (metric, lrv, rfv) in zip(axes, [
        ('MAE',  lr_metrics['mae'],  rf_metrics['mae']),
        ('RMSE', lr_metrics['rmse'], rf_metrics['rmse'])
    ]):
        ax.bar(['LR','RF'], [lrv, rfv], color=[ACCENT2, ACCENT], width=0.4)
        ax.set_title(metric, color='white')
        ax.set_facecolor('#0e1018')
    fig.patch.set_facecolor('#07080d')
    plt.suptitle("Error Metrics", color='white')
    plt.tight_layout()
    charts['errors'] = fig_to_b64(fig); plt.close(fig)

    # -- Feature importance --
    fig, ax = plt.subplots(figsize=(7,4))
    top10 = feature_importance.head(10)
    colors_fi = [f'hsl({185+i*8}, 85%, {55-i*2}%)' for i in range(10)]
    ax.barh(top10.index[::-1], top10.values[::-1],
            color=[ACCENT, ACCENT3, ACCENT2,
                   '#34d399','#fbbf24','#f472b6',
                   '#60a5fa','#a3e635','#fb923c','#e879f9'])
    ax.set_title("Top 10 Feature Importances", color='white')
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['features'] = fig_to_b64(fig); plt.close(fig)

    # -- Cross-validation --
    fig, ax = plt.subplots(figsize=(7,3.5))
    folds = range(1, 6)
    ax.plot(folds, cv_lr, marker='o', color=ACCENT2, label='Linear Regression')
    ax.plot(folds, cv_rf, marker='s', color=ACCENT,  label='Random Forest')
    ax.axhline(cv_lr.mean(), linestyle='--', color=ACCENT2, alpha=0.5)
    ax.axhline(cv_rf.mean(), linestyle='--', color=ACCENT,  alpha=0.5)
    ax.set_title("K-Fold Cross-Validation (k=5)", color='white')
    ax.legend(); ax.set_xlabel("Fold"); ax.set_ylabel("R²")
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['cv'] = fig_to_b64(fig); plt.close(fig)

    # -- Actual vs Predicted (RF) --
    fig, ax = plt.subplots(figsize=(6,4))
    ax.scatter(y_test, y_pred_rf, alpha=0.25, color=ACCENT, s=8)
    mn, mx = y_test.min(), y_test.max()
    ax.plot([mn, mx], [mn, mx], color=ACCENT2, lw=1.5)
    ax.set_title("Actual vs Predicted (RF)", color='white')
    ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['actual_pred'] = fig_to_b64(fig); plt.close(fig)

    # -- Residuals --
    errors = y_test - y_pred_rf
    fig, axes = plt.subplots(1, 2, figsize=(9,3.5))
    axes[0].hist(errors, bins=50, color=ACCENT3, edgecolor='none')
    axes[0].set_title("Error Distribution", color='white')
    axes[0].set_facecolor('#0e1018')
    axes[1].scatter(y_pred_rf, errors, alpha=0.2, color=ACCENT, s=6)
    axes[1].axhline(0, color=ACCENT2, lw=1.5)
    axes[1].set_title("Residual Plot", color='white')
    axes[1].set_facecolor('#0e1018')
    fig.patch.set_facecolor('#07080d')
    plt.tight_layout()
    charts['residuals'] = fig_to_b64(fig); plt.close(fig)

    # -- Baseline vs Engineered --
    fig, axes = plt.subplots(1, 2, figsize=(8,3.5))
    axes[0].bar(['Baseline','Engineered'],
                [baseline['r2_base'], baseline['r2_eng']],
                color=['#475569', ACCENT])
    axes[0].set_title("R² Score", color='white'); axes[0].set_ylim(0,1)
    axes[0].set_facecolor('#0e1018')
    axes[1].bar(['Baseline','Engineered'],
                [baseline['mae_base'], baseline['mae_eng']],
                color=['#475569', ACCENT2])
    axes[1].set_title("MAE", color='white')
    axes[1].set_facecolor('#0e1018')
    fig.patch.set_facecolor('#07080d')
    plt.suptitle("Baseline vs Feature-Engineered Model", color='white')
    plt.tight_layout()
    charts['baseline'] = fig_to_b64(fig); plt.close(fig)

    return charts


# ============================================================
# SECTION 16 — HTML TEMPLATE (Website)
# ============================================================
HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Metro Traffic Intelligence</title>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap" rel="stylesheet"/>
<style>
:root{
  --bg:#07080d;--panel:#0e1018;--border:#1c1f2e;
  --accent:#00e5ff;--accent2:#ff5f57;--accent3:#a78bfa;
  --text:#e2e8f0;--muted:#64748b;
  --grid:rgba(0,229,255,0.04);--glow:0 0 24px rgba(0,229,255,0.15);
}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0;}
body{
  background:var(--bg);color:var(--text);
  font-family:'JetBrains Mono',monospace;min-height:100vh;
  background-image:
    linear-gradient(var(--grid) 1px,transparent 1px),
    linear-gradient(90deg,var(--grid) 1px,transparent 1px);
  background-size:40px 40px;
}
header{
  border-bottom:1px solid var(--border);padding:18px 40px;
  display:flex;align-items:center;gap:16px;
  background:rgba(14,16,24,0.9);backdrop-filter:blur(10px);
  position:sticky;top:0;z-index:100;
}
.logo-mark{
  width:34px;height:34px;background:var(--accent);
  clip-path:polygon(50% 0%,100% 25%,100% 75%,50% 100%,0% 75%,0% 25%);
  animation:pulse-glow 3s ease-in-out infinite;
}
@keyframes pulse-glow{
  0%,100%{box-shadow:0 0 12px var(--accent);}
  50%{box-shadow:0 0 28px var(--accent),0 0 60px rgba(0,229,255,0.3);}
}
header h1{
  font-family:'Syne',sans-serif;font-weight:800;font-size:1.05rem;
  letter-spacing:.15em;text-transform:uppercase;color:var(--accent);
}
.badge{
  margin-left:auto;font-size:.6rem;padding:3px 10px;
  border:1px solid var(--accent);color:var(--accent);
  letter-spacing:.1em;text-transform:uppercase;border-radius:2px;
}
main{padding:32px 40px;max-width:1400px;margin:0 auto;}
.section-title{
  font-family:'Syne',sans-serif;font-size:.62rem;letter-spacing:.25em;
  text-transform:uppercase;color:var(--muted);margin-bottom:14px;
  display:flex;align-items:center;gap:10px;margin-top:36px;
}
.section-title::after{content:'';flex:1;height:1px;background:var(--border);}
.input-grid{
  display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));
  gap:14px;margin-bottom:22px;
}
.field{
  background:var(--panel);border:1px solid var(--border);
  padding:14px 16px;position:relative;
  transition:border-color .2s,box-shadow .2s;
}
.field:hover{border-color:rgba(0,229,255,0.3);}
.field:focus-within{border-color:var(--accent);box-shadow:var(--glow);}
.field label{
  display:block;font-size:.56rem;letter-spacing:.15em;
  text-transform:uppercase;color:var(--muted);margin-bottom:8px;
}
.field input,.field select{
  width:100%;background:transparent;border:none;outline:none;
  color:var(--text);font-family:'JetBrains Mono',monospace;
  font-size:.9rem;font-weight:500;
}
.field select option{background:#1a1d2e;}
.field .unit{position:absolute;right:14px;bottom:14px;font-size:.58rem;color:var(--accent);opacity:.7;}
.slider-val{font-size:.95rem;font-weight:500;color:var(--text);margin-bottom:4px;}
input[type=range]{
  -webkit-appearance:none;width:100%;height:3px;
  background:var(--border);outline:none;margin-top:6px;
}
input[type=range]::-webkit-slider-thumb{
  -webkit-appearance:none;width:13px;height:13px;
  background:var(--accent);cursor:pointer;
  clip-path:polygon(50% 0%,100% 50%,50% 100%,0% 50%);
}
#predictBtn{
  font-family:'Syne',sans-serif;font-weight:700;letter-spacing:.12em;
  text-transform:uppercase;font-size:.85rem;padding:14px 38px;
  background:var(--accent);color:#000;border:none;cursor:pointer;
  clip-path:polygon(8px 0%,100% 0%,calc(100% - 8px) 100%,0% 100%);
  transition:filter .2s,transform .15s;
}
#predictBtn:hover{filter:brightness(1.2);transform:translateY(-1px);}
#predictBtn:disabled{opacity:.5;cursor:not-allowed;}
.predict-row{display:flex;align-items:center;gap:16px;margin-bottom:32px;}
.status-pill{font-size:.65rem;color:var(--muted);}
.result-hero{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;margin-bottom:30px;}
.metric-card{
  background:var(--panel);border:1px solid var(--border);
  padding:22px 24px;position:relative;overflow:hidden;
  opacity:0;transform:translateY(12px);
  transition:opacity .4s,transform .4s;
}
.metric-card.visible{opacity:1;transform:translateY(0);}
.metric-card::before{content:'';position:absolute;top:0;left:0;width:100%;height:2px;}
.metric-card.primary::before{background:var(--accent);}
.metric-card.secondary::before{background:var(--accent2);}
.metric-card.tertiary::before{background:var(--accent3);}
.metric-label{font-size:.56rem;letter-spacing:.18em;text-transform:uppercase;color:var(--muted);margin-bottom:10px;}
.metric-value{font-family:'Syne',sans-serif;font-size:2.2rem;font-weight:800;line-height:1;}
.metric-card.primary .metric-value{color:var(--accent);}
.metric-card.secondary .metric-value{color:var(--accent2);}
.metric-card.tertiary .metric-value{color:var(--accent3);}
.metric-sub{font-size:.62rem;color:var(--muted);margin-top:6px;}
.insight-box{
  background:var(--panel);border:1px solid var(--border);
  border-left:3px solid var(--accent);padding:16px 20px;
  margin-bottom:32px;font-size:.78rem;line-height:1.8;color:#a0aec0;
}
.insight-box strong{color:var(--accent);}
.charts-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:24px;}
.chart-panel{background:var(--panel);border:1px solid var(--border);padding:20px;}
.chart-panel.full{grid-column:1/-1;}
.chart-title{
  font-family:'Syne',sans-serif;font-size:.68rem;letter-spacing:.12em;
  text-transform:uppercase;color:#94a3b8;margin-bottom:14px;
}
.chart-panel img{width:100%;border-radius:2px;}
.compare-table{width:100%;border-collapse:collapse;font-size:.76rem;margin-top:12px;}
.compare-table th{
  text-align:left;padding:10px 14px;font-size:.56rem;
  letter-spacing:.15em;text-transform:uppercase;color:var(--muted);
  border-bottom:1px solid var(--border);
}
.compare-table td{padding:11px 14px;border-bottom:1px solid rgba(28,31,46,0.5);}
.compare-table tr:hover td{background:rgba(0,229,255,0.03);}
.win{color:var(--accent);font-weight:600;}
.loss{color:var(--muted);}
::-webkit-scrollbar{width:6px;}
::-webkit-scrollbar-track{background:var(--bg);}
::-webkit-scrollbar-thumb{background:var(--border);}
@media(max-width:900px){
  main{padding:20px;}
  .result-hero{grid-template-columns:1fr 1fr;}
  .charts-grid{grid-template-columns:1fr;}
  .chart-panel.full{grid-column:1;}
}
@media(max-width:600px){
  header{padding:14px 20px;}
  .result-hero{grid-template-columns:1fr;}
}
</style>
</head>
<body>
<header>
  <div class="logo-mark"></div>
  <h1>Metro Traffic Intelligence</h1>
  <span class="badge">Random Forest · R²={{ "%.4f"|format(rf_r2) }}</span>
</header>

<main>

  <!-- INPUTS -->
  <div class="section-title">// Input Parameters</div>
  <div class="input-grid">
    <div class="field" style="grid-column:span 2;">
      <label>Hour of Day (0–23)</label>
      <div class="slider-val" id="hourVal">8</div>
      <input type="range" id="hour" min="0" max="23" value="8"
             oninput="document.getElementById('hourVal').textContent=this.value"/>
    </div>
    <div class="field">
      <label>Day of Week</label>
      <select id="day">
        <option value="0">Monday</option><option value="1">Tuesday</option>
        <option value="2">Wednesday</option><option value="3">Thursday</option>
        <option value="4">Friday</option><option value="5">Saturday</option>
        <option value="6">Sunday</option>
      </select>
    </div>
    <div class="field">
      <label>Month</label>
      <select id="month">
        <option value="1">January</option><option value="2">February</option>
        <option value="3">March</option><option value="4">April</option>
        <option value="5">May</option><option value="6">June</option>
        <option value="7">July</option><option value="8">August</option>
        <option value="9">September</option><option value="10">October</option>
        <option value="11">November</option><option value="12">December</option>
      </select>
    </div>
    <div class="field">
      <label>Temperature</label>
      <div class="slider-val" id="tempVal">280</div>
      <input type="range" id="temp" min="240" max="315" value="280"
             oninput="document.getElementById('tempVal').textContent=this.value"/>
      <span class="unit">K</span>
    </div>
    <div class="field">
      <label>Rain (last 1h)</label>
      <input type="number" id="rain" value="0" min="0" step="0.1"/>
      <span class="unit">mm</span>
    </div>
    <div class="field">
      <label>Snow (last 1h)</label>
      <input type="number" id="snow" value="0" min="0" step="0.1"/>
      <span class="unit">mm</span>
    </div>
    <div class="field">
      <label>Cloud Coverage</label>
      <div class="slider-val" id="cloudVal">40</div>
      <input type="range" id="clouds" min="0" max="100" value="40"
             oninput="document.getElementById('cloudVal').textContent=this.value"/>
      <span class="unit">%</span>
    </div>
    <div class="field">
      <label>Weather Category</label>
      <select id="weather">
        <option>Clear</option><option>Clouds</option><option>Rain</option>
        <option>Snow</option><option>Drizzle</option><option>Mist</option>
        <option>Fog</option><option>Haze</option><option>Thunderstorm</option>
      </select>
    </div>
    <div class="field">
      <label>Holiday</label>
      <select id="holiday">
        <option value="None">None</option>
        <option value="Columbus Day">Columbus Day</option>
        <option value="Veterans Day">Veterans Day</option>
        <option value="Thanksgiving Day">Thanksgiving Day</option>
        <option value="Christmas Day">Christmas Day</option>
        <option value="New Years Day">New Years Day</option>
        <option value="Martin Luther King Jr Day">MLK Day</option>
        <option value="Memorial Day">Memorial Day</option>
        <option value="Independence Day">Independence Day</option>
        <option value="Labor Day">Labor Day</option>
        <option value="Washingtons Birthday">Washington's Birthday</option>
        <option value="State Fair">State Fair</option>
      </select>
    </div>
  </div>

  <div class="predict-row">
    <button id="predictBtn" onclick="runPrediction()">▶ Run Prediction</button>
    <span class="status-pill" id="statusTxt">Configure inputs and click predict</span>
  </div>

  <!-- RESULTS -->
  <div class="section-title">// Prediction Output</div>
  <div class="result-hero">
    <div class="metric-card primary" id="card0">
      <div class="metric-label">Predicted Traffic Volume</div>
      <div class="metric-value" id="metricTV">—</div>
      <div class="metric-sub" id="metricSub">vehicles / hour</div>
    </div>
    <div class="metric-card secondary" id="card1">
      <div class="metric-label">Congestion Level</div>
      <div class="metric-value" id="metricCong">—</div>
      <div class="metric-sub" id="metricCongSub">—</div>
    </div>
    <div class="metric-card tertiary" id="card2">
      <div class="metric-label">Context Flags</div>
      <div class="metric-value" id="metricFlags" style="font-size:1rem;line-height:1.7;">—</div>
      <div class="metric-sub">time &amp; weather signals</div>
    </div>
  </div>

  <div class="insight-box" id="insightBox">
    <strong>Awaiting prediction.</strong> Adjust the parameters above and click
    <strong>Run Prediction</strong> to get a real model output from your trained Random Forest.
  </div>

  <!-- EDA CHARTS -->
  <div class="section-title">// Exploratory Data Analysis</div>
  <div class="chart-panel full" style="margin-bottom:18px;">
    <div class="chart-title">Average Traffic Volume by Hour</div>
    <img src="data:image/png;base64,{{ charts.hourly }}" alt="hourly"/>
  </div>
  <div class="charts-grid">
    <div class="chart-panel">
      <div class="chart-title">Traffic by Day of Week</div>
      <img src="data:image/png;base64,{{ charts.daily }}" alt="daily"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">Traffic by Month</div>
      <img src="data:image/png;base64,{{ charts.monthly }}" alt="monthly"/>
    </div>
    <div class="chart-panel full">
      <div class="chart-title">Correlation Matrix</div>
      <img src="data:image/png;base64,{{ charts.heatmap }}" alt="heatmap"/>
    </div>
  </div>

  <!-- MODEL CHARTS -->
  <div class="section-title">// Model Performance</div>
  <div class="charts-grid">
    <div class="chart-panel">
      <div class="chart-title">R² Comparison</div>
      <img src="data:image/png;base64,{{ charts.r2 }}" alt="r2"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">MAE &amp; RMSE Comparison</div>
      <img src="data:image/png;base64,{{ charts.errors }}" alt="errors"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">Top 10 Feature Importances</div>
      <img src="data:image/png;base64,{{ charts.features }}" alt="features"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">K-Fold Cross Validation (k=5)</div>
      <img src="data:image/png;base64,{{ charts.cv }}" alt="cv"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">Actual vs Predicted (Random Forest)</div>
      <img src="data:image/png;base64,{{ charts.actual_pred }}" alt="actual_pred"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">Residual Analysis</div>
      <img src="data:image/png;base64,{{ charts.residuals }}" alt="residuals"/>
    </div>
    <div class="chart-panel full">
      <div class="chart-title">Baseline vs Feature-Engineered Model</div>
      <img src="data:image/png;base64,{{ charts.baseline }}" alt="baseline"/>
    </div>
  </div>

  <!-- METRICS TABLE -->
  <div class="section-title">// Model Metrics Summary</div>
  <div class="chart-panel" style="margin-bottom:48px;">
    <div class="chart-title">Linear Regression vs Random Forest</div>
    <table class="compare-table">
      <thead>
        <tr>
          <th>Model</th><th>R² Score</th><th>MAE</th>
          <th>RMSE</th><th>Train R²</th><th>Fit Status</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Linear Regression</td>
          <td class="loss">{{ "%.4f"|format(lr_r2) }}</td>
          <td class="loss">{{ "%.4f"|format(lr_mae) }}</td>
          <td class="loss">{{ "%.4f"|format(lr_rmse) }}</td>
          <td>{{ "%.4f"|format(lr_train_r2) }}</td>
          <td style="color:var(--accent2)">{{ lr_fit }}</td>
        </tr>
        <tr>
          <td>Random Forest</td>
          <td class="win">{{ "%.4f"|format(rf_r2) }}</td>
          <td class="win">{{ "%.4f"|format(rf_mae) }}</td>
          <td class="win">{{ "%.4f"|format(rf_rmse) }}</td>
          <td>{{ "%.4f"|format(rf_train_r2) }}</td>
          <td style="color:var(--accent)">{{ rf_fit }}</td>
        </tr>
      </tbody>
    </table>
  </div>

</main>

<script>
function runPrediction(){
  const btn = document.getElementById('predictBtn');
  btn.disabled = true;
  document.getElementById('statusTxt').textContent = 'Calling model…';

  const payload = {
    hour    : document.getElementById('hour').value,
    day     : document.getElementById('day').value,
    month   : document.getElementById('month').value,
    'Temperature(K)' : document.getElementById('temp').value,
    Rain_mm : document.getElementById('rain').value  || 0,
    Snow_mm : document.getElementById('snow').value  || 0,
    Cloud_Coverage_Pct : document.getElementById('clouds').value,
    Weather_Category   : document.getElementById('weather').value,
    holiday : document.getElementById('holiday').value
  };

  fetch('/predict', {
    method  : 'POST',
    headers : {'Content-Type':'application/json'},
    body    : JSON.stringify(payload)
  })
  .then(r => r.json())
  .then(data => {
    if(data.error){ alert('Error: '+data.error); return; }

    const vol  = Math.round(data.predicted_volume);
    const logv = data.log_prediction.toFixed(4);

    document.getElementById('metricTV').textContent   = vol.toLocaleString();
    document.getElementById('metricSub').textContent  = `log1p value: ${logv}`;

    let cong='LOW', congSub='Light traffic', congColor='var(--accent)';
    if(vol > 5000){ cong='HIGH';     congSub='Heavy congestion';  congColor='var(--accent2)'; }
    else if(vol > 2500){ cong='MODERATE'; congSub='Moderate flow'; congColor='#f6c90e'; }
    document.getElementById('metricCong').textContent    = cong;
    document.getElementById('metricCong').style.color    = congColor;
    document.getElementById('metricCongSub').textContent = congSub;

    const flags = [];
    const hour = parseInt(payload.hour), day = parseInt(payload.day);
    if([7,8,9,16,17,18].includes(hour) && day<5) flags.push('⚡ Rush Hour');
    if(day>=5) flags.push('🏖 Weekend');
    if(payload.holiday !== 'None') flags.push('🎉 Holiday');
    if(parseFloat(payload.Rain_mm)>0 || parseFloat(payload.Snow_mm)>0) flags.push('🌧 Precipitation');
    document.getElementById('metricFlags').textContent = flags.length ? flags.join('\n') : '— No special flags';

    ['card0','card1','card2'].forEach((id,i)=>{
      const el=document.getElementById(id);
      el.classList.remove('visible');
      setTimeout(()=>el.classList.add('visible'), i*90);
    });

    const dayNames=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'];
    const monthNames=['','January','February','March','April','May','June','July','August','September','October','November','December'];
    document.getElementById('insightBox').innerHTML=`
      <strong>Model Prediction:</strong> On <strong>${dayNames[day]}</strong>
      in <strong>${monthNames[parseInt(payload.month)]}</strong>
      at <strong>${String(hour).padStart(2,'0')}:00</strong>
      with <strong>${payload.Weather_Category}</strong> weather —
      your trained Random Forest predicts
      <strong style="color:var(--accent)">${vol.toLocaleString()} vehicles/hr</strong>
      (log1p = ${logv}).
      ${flags.length ? ' Flags: '+flags.join(', ')+'.' : ''}
    `;

    document.getElementById('statusTxt').textContent = 'Predicted at '+new Date().toLocaleTimeString();
    btn.disabled = false;
  })
  .catch(err=>{
    alert('Fetch error: '+err);
    btn.disabled = false;
  });
}
</script>
</body>
</html>
"""


# ============================================================
# SECTION 17 — FLASK APP
# ============================================================
app = Flask(__name__)

# Global variables (populated once on startup)
MODEL_RF      = None
MODEL_LR      = None
X_COLUMNS     = None
CHARTS        = None
METRICS       = {}

@app.route('/')
def index():
    m = METRICS
    lr_gap = m['lr']['train_r2'] - m['lr']['r2']
    rf_gap = m['rf']['train_r2'] - m['rf']['r2']

    lr_fit = 'Likely Underfitting' if m['lr']['train_r2'] < 0.5 else \
             ('Overfitting' if lr_gap > 0.1 else 'Good Fit')
    rf_fit = 'Likely Underfitting' if m['rf']['train_r2'] < 0.5 else \
             ('Overfitting' if rf_gap > 0.1 else 'Good Fit')

    return render_template_string(
        HTML_TEMPLATE,
        charts      = CHARTS,
        rf_r2       = m['rf']['r2'],
        rf_mae      = m['rf']['mae'],
        rf_rmse     = m['rf']['rmse'],
        rf_train_r2 = m['rf']['train_r2'],
        rf_fit      = rf_fit,
        lr_r2       = m['lr']['r2'],
        lr_mae      = m['lr']['mae'],
        lr_rmse     = m['lr']['rmse'],
        lr_train_r2 = m['lr']['train_r2'],
        lr_fit      = lr_fit,
    )


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data       = request.get_json()
        raw_vol    = predict_single(MODEL_RF, X_COLUMNS, data)
        log_pred   = float(np.log1p(raw_vol))
        return jsonify({
            'predicted_volume': raw_vol,
            'log_prediction'  : log_pred
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


# ============================================================
# SECTION 18 — MAIN: TRAIN MODEL THEN LAUNCH FLASK
# ============================================================
if __name__ == '__main__':

    print("\n" + "="*60)
    print("  METRO TRAFFIC INTELLIGENCE — STARTUP")
    print("="*60)

    # --- Load & prepare data ---
    df = load_and_clean(CSV_PATH)
    df = engineer_features(df)
    df = apply_log_transform(df)
    df.to_csv("cleaned_traffic_data.csv", index=False)
    print("[DATA] Saved cleaned_traffic_data.csv")

    X, y, X_train, X_test, y_train, y_test, df_model = prepare_model_data(df)

    # --- Train models ---
    lr,      y_pred_lr, lr_metrics = train_linear_regression(X_train, X_test, y_train, y_test)
    best_rf, y_pred_rf, rf_metrics = train_random_forest(X_train, X_test, y_train, y_test)

    # --- Analysis ---
    feature_importance, f_df = compute_feature_importance(best_rf, X_train, y_train, X)
    cv_lr, cv_rf             = cross_validate_models(lr, best_rf, X, y)
    fit_status               = diagnose_overfitting(lr_metrics, rf_metrics)
    baseline                 = baseline_vs_engineered(df_model, best_rf, X, y, y_test, y_pred_rf)

    # --- Store globals for Flask ---
    MODEL_RF   = best_rf
    MODEL_LR   = lr
    X_COLUMNS  = list(X.columns)
    METRICS    = {'lr': lr_metrics, 'rf': rf_metrics}

    # --- Generate all charts ---
    print("\n[CHARTS] Generating visualizations…")
    CHARTS = generate_charts(
        df, feature_importance, lr_metrics, rf_metrics,
        cv_lr, cv_rf, X, y_test, y_pred_lr, y_pred_rf, baseline
    )
    print("[CHARTS] Done.\n")

    print("="*60)
    print(f"  SERVER RUNNING → http://127.0.0.1:{PORT}")
    print("="*60 + "\n")

    app.run(debug=DEBUG, port=PORT, use_reloader=False)# -*- coding: utf-8 -*-
"""
============================================================
  METRO TRAFFIC VOLUME PREDICTOR
  Author  : Nimra
  File    : traffic_app.py

  HOW TO RUN:
    1. Install dependencies:
       pip install flask numpy pandas scikit-learn seaborn matplotlib

    2. Place your dataset at the path below (or update CSV_PATH)

    3. Run:
       python traffic_app.py

    4. Open browser at:
       http://127.0.0.1:5000
============================================================
"""

# ============================================================
# SECTION 1 — IMPORTS
# ============================================================
import os
import io
import base64
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')          # non-interactive backend (required for Flask)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model    import LinearRegression
from sklearn.ensemble        import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_val_score
from sklearn.metrics         import mean_absolute_error, mean_squared_error, r2_score
from sklearn.feature_selection import f_regression
from flask                   import Flask, request, jsonify, render_template_string

warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid")

# ============================================================
# SECTION 2 — CONFIGURATION
# ============================================================
CSV_PATH   = "G:/Project AI/Metro_Interstate_Traffic_Volume_train.csv"
PORT       = 5000
DEBUG      = True

# ============================================================
# SECTION 3 — DATA LOADING & CLEANING
# ============================================================
def load_and_clean(path):
    df = pd.read_csv(path)

    df['holiday'] = df['holiday'].fillna('None')
    df = df.dropna()
    df = df.drop_duplicates()

    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])

    df['date_time'] = pd.to_datetime(df['date_time'], errors='coerce')
    df = df.dropna(subset=['date_time'])

    df = df.rename(columns={
        'temp'          : 'Temperature(K)',
        'rain_1h'       : 'Rain_mm',
        'snow_1h'       : 'Snow_mm',
        'clouds_all'    : 'Cloud_Coverage_Pct',
        'weather_main'  : 'Weather_Category',
        'traffic_volume': 'Traffic_Volume'
    })

    print(f"[DATA] Loaded {len(df):,} rows after cleaning.")
    return df


# ============================================================
# SECTION 4 — FEATURE EXTRACTION & ENGINEERING
# ============================================================
def engineer_features(df):
    df['hour']  = df['date_time'].dt.hour
    df['day']   = df['date_time'].dt.dayofweek
    df['month'] = df['date_time'].dt.month

    day_map = {0:'Mon',1:'Tue',2:'Wed',3:'Thu',4:'Fri',5:'Sat',6:'Sun'}
    df['Day_Name'] = df['day'].map(day_map)

    df['is_rush_hour'] = df['hour'].apply(lambda x: 1 if x in [7,8,9,16,17,18] else 0)
    df['is_weekend']   = df['day'].apply(lambda x: 1 if x >= 5 else 0)

    return df


# ============================================================
# SECTION 5 — LOG TRANSFORMATION
# ============================================================
def apply_log_transform(df):
    df['Traffic_Volume'] = np.log1p(df['Traffic_Volume'])
    print("[TRANSFORM] Applied log1p to Traffic_Volume to reduce skewness.")
    return df


# ============================================================
# SECTION 6 — MODEL PREPARATION
# ============================================================
def prepare_model_data(df):
    df_model = df.copy()
    df_model = df_model.drop(columns=['date_time', 'Day_Name'])
    df_model = pd.get_dummies(df_model, drop_first=True)

    X = df_model.drop('Traffic_Volume', axis=1)
    y = df_model['Traffic_Volume']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"[MODEL] Train: {len(X_train):,} | Test: {len(X_test):,} samples")
    return X, y, X_train, X_test, y_train, y_test, df_model


# ============================================================
# SECTION 7 — TRAIN LINEAR REGRESSION
# ============================================================
def train_linear_regression(X_train, X_test, y_train, y_test):
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)

    metrics = {
        'r2'      : r2_score(y_test, y_pred),
        'mae'     : mean_absolute_error(y_test, y_pred),
        'mse'     : mean_squared_error(y_test, y_pred),
        'rmse'    : np.sqrt(mean_squared_error(y_test, y_pred)),
        'train_r2': r2_score(y_train, lr.predict(X_train))
    }
    print(f"[LR]  R²={metrics['r2']:.4f}  MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}")
    return lr, y_pred, metrics


# ============================================================
# SECTION 8 — TRAIN RANDOM FOREST (with GridSearchCV)
# ============================================================
def train_random_forest(X_train, X_test, y_train, y_test):
    rf = RandomForestRegressor(random_state=42)

    param_grid = {
        'n_estimators'   : [50, 100],
        'max_depth'      : [10, 20, None],
        'min_samples_split': [2, 5]
    }

    print("[RF]  Running GridSearchCV (this may take a few minutes)…")
    grid = GridSearchCV(rf, param_grid, cv=3, scoring='r2', n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)

    best_rf = grid.best_estimator_
    y_pred  = best_rf.predict(X_test)

    metrics = {
        'r2'        : r2_score(y_test, y_pred),
        'mae'       : mean_absolute_error(y_test, y_pred),
        'mse'       : mean_squared_error(y_test, y_pred),
        'rmse'      : np.sqrt(mean_squared_error(y_test, y_pred)),
        'train_r2'  : r2_score(y_train, best_rf.predict(X_train)),
        'best_params': grid.best_params_
    }
    print(f"[RF]  R²={metrics['r2']:.4f}  MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}")
    print(f"[RF]  Best params: {metrics['best_params']}")
    return best_rf, y_pred, metrics


# ============================================================
# SECTION 9 — FEATURE IMPORTANCE & F-SCORES
# ============================================================
def compute_feature_importance(best_rf, X_train, y_train, X):
    importance = pd.Series(
        best_rf.feature_importances_, index=X.columns
    ).sort_values(ascending=False)

    f_scores, p_values = f_regression(X_train, y_train)
    f_df = pd.DataFrame({
        'Feature': X.columns,
        'F-Score': f_scores,
        'p-value': p_values
    }).sort_values(by='F-Score', ascending=False)

    print("\n[FEATURES] Top 5 by importance:")
    print(importance.head(5).to_string())
    return importance, f_df


# ============================================================
# SECTION 10 — K-FOLD CROSS VALIDATION
# ============================================================
def cross_validate_models(lr, best_rf, X, y):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    cv_lr = cross_val_score(lr,      X, y, cv=kf, scoring='r2')
    cv_rf = cross_val_score(best_rf, X, y, cv=kf, scoring='r2')

    print(f"\n[CV] LR  mean={cv_lr.mean():.4f}  std={cv_lr.std():.4f}")
    print(f"[CV] RF  mean={cv_rf.mean():.4f}  std={cv_rf.std():.4f}")
    return cv_lr, cv_rf


# ============================================================
# SECTION 11 — OVERFITTING DIAGNOSIS
# ============================================================
def diagnose_overfitting(lr_metrics, rf_metrics):
    results = {}
    for name, m in [('Linear Regression', lr_metrics), ('Random Forest', rf_metrics)]:
        gap = m['train_r2'] - m['r2']
        if gap > 0.1:
            status = f"Likely OVERFITTING (gap={gap:.4f})"
        elif m['train_r2'] < 0.5:
            status = f"Likely UNDERFITTING (train R²={m['train_r2']:.4f})"
        else:
            status = f"Good fit (gap={gap:.4f})"
        results[name] = status
        print(f"[FIT] {name}: {status}")
    return results


# ============================================================
# SECTION 12 — BASELINE vs ENGINEERED FEATURES
# ============================================================
def baseline_vs_engineered(df_model, best_rf, X, y, y_test, y_pred_rf):
    baseline_cols = ['Temperature(K)', 'Rain_mm', 'Snow_mm', 'Cloud_Coverage_Pct']
    weather_cols  = [c for c in df_model.columns if c.startswith('Weather_Category')]
    holiday_cols  = [c for c in df_model.columns if c.startswith('holiday')]

    X_baseline = df_model[baseline_cols + weather_cols + holiday_cols]
    Xb_train, Xb_test, yb_train, yb_test = train_test_split(
        X_baseline, y, test_size=0.2, random_state=42
    )

    rf_base = RandomForestRegressor(
        n_estimators=best_rf.n_estimators,
        max_depth=best_rf.max_depth,
        min_samples_split=best_rf.min_samples_split,
        random_state=42
    )
    rf_base.fit(Xb_train, yb_train)
    r2_base  = r2_score(yb_test, rf_base.predict(Xb_test))
    mae_base = mean_absolute_error(yb_test, rf_base.predict(Xb_test))
    r2_eng   = r2_score(y_test, y_pred_rf)
    mae_eng  = mean_absolute_error(y_test, y_pred_rf)

    print(f"\n[BASELINE] R²={r2_base:.4f}  MAE={mae_base:.4f}")
    print(f"[ENGINEERED] R²={r2_eng:.4f}  MAE={mae_eng:.4f}")
    print(f"[IMPROVEMENT] R² +{r2_eng - r2_base:.4f}  MAE -{mae_base - mae_eng:.4f}")

    return {
        'r2_base': r2_base, 'mae_base': mae_base,
        'r2_eng' : r2_eng,  'mae_eng' : mae_eng
    }


# ============================================================
# SECTION 13 — PREDICT SINGLE SAMPLE (used by Flask API)
# ============================================================
def predict_single(model, X_columns, input_dict):
    """
    input_dict keys:
        hour, day, month, Temperature(K), Rain_mm, Snow_mm,
        Cloud_Coverage_Pct, Weather_Category, holiday
    Returns raw (expm1) traffic volume.
    """
    row = {col: 0 for col in X_columns}

    # Numeric features
    for key in ['hour','day','month','Temperature(K)','Rain_mm','Snow_mm','Cloud_Coverage_Pct']:
        if key in row:
            row[key] = float(input_dict.get(key, 0))

    # Derived features
    hour = int(input_dict.get('hour', 0))
    day  = int(input_dict.get('day',  0))
    row['is_rush_hour'] = 1 if hour in [7,8,9,16,17,18] else 0
    row['is_weekend']   = 1 if day >= 5 else 0

    # One-hot: Weather_Category
    wcat = input_dict.get('Weather_Category', 'Clear')
    wcol = f'Weather_Category_{wcat}'
    if wcol in row:
        row[wcol] = 1

    # One-hot: holiday
    hol  = input_dict.get('holiday', 'None')
    hcol = f'holiday_{hol}'
    if hcol in row:
        row[hcol] = 1

    X_input = pd.DataFrame([row])[X_columns]
    log_pred = model.predict(X_input)[0]
    return float(np.expm1(log_pred))


# ============================================================
# SECTION 14 — HELPER: FIGURE → BASE64 PNG
# ============================================================
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110,
                bbox_inches='tight', facecolor='#07080d')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


# ============================================================
# SECTION 15 — GENERATE ALL EDA / MODEL CHARTS AS BASE64
# ============================================================
def generate_charts(df, feature_importance, lr_metrics, rf_metrics,
                    cv_lr, cv_rf, X, y_test, y_pred_lr, y_pred_rf, baseline):

    charts = {}
    plt.style.use('dark_background')
    ACCENT  = '#00e5ff'
    ACCENT2 = '#ff5f57'
    ACCENT3 = '#a78bfa'

    # -- Hourly avg traffic --
    fig, ax = plt.subplots(figsize=(9,3.5))
    hourly = df.groupby('hour')['Traffic_Volume'].mean()
    ax.plot(hourly.index, hourly.values, color=ACCENT, marker='o', lw=2)
    ax.fill_between(hourly.index, hourly.values, alpha=0.15, color=ACCENT)
    ax.set_title("Average Traffic Volume by Hour", color='white')
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['hourly'] = fig_to_b64(fig); plt.close(fig)

    # -- Daily traffic --
    fig, ax = plt.subplots(figsize=(9,3.5))
    day_order = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
    day_avg   = df.groupby('Day_Name')['Traffic_Volume'].mean().reindex(day_order)
    colors    = [ACCENT if v > day_avg.mean() else ACCENT3 for v in day_avg]
    ax.bar(day_avg.index, day_avg.values, color=colors)
    ax.set_title("Traffic Volume by Day of Week", color='white')
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['daily'] = fig_to_b64(fig); plt.close(fig)

    # -- Monthly traffic --
    fig, ax = plt.subplots(figsize=(9,3.5))
    monthly = df.groupby('month')['Traffic_Volume'].mean()
    ax.plot(monthly.index, monthly.values, color=ACCENT3, marker='s', lw=2)
    ax.fill_between(monthly.index, monthly.values, alpha=0.15, color=ACCENT3)
    ax.set_title("Average Traffic Volume by Month", color='white')
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['monthly'] = fig_to_b64(fig); plt.close(fig)

    # -- Correlation heatmap --
    fig, ax = plt.subplots(figsize=(9,6))
    corr = df.select_dtypes(include=['number']).corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                linewidths=0.5, ax=ax, annot_kws={'size':7})
    ax.set_title("Correlation Matrix", color='white')
    fig.patch.set_facecolor('#07080d')
    charts['heatmap'] = fig_to_b64(fig); plt.close(fig)

    # -- R2 comparison --
    fig, ax = plt.subplots(figsize=(6,3.5))
    models  = ['Linear Regression', 'Random Forest']
    r2vals  = [lr_metrics['r2'], rf_metrics['r2']]
    bars = ax.bar(models, r2vals, color=[ACCENT2, ACCENT], width=0.4)
    ax.set_ylim(0, 1); ax.set_title("R² Comparison", color='white')
    for b, v in zip(bars, r2vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.01, f'{v:.4f}',
                ha='center', color='white', fontsize=9)
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['r2'] = fig_to_b64(fig); plt.close(fig)

    # -- MAE / RMSE --
    fig, axes = plt.subplots(1, 2, figsize=(9,3.5))
    for ax, (metric, lrv, rfv) in zip(axes, [
        ('MAE',  lr_metrics['mae'],  rf_metrics['mae']),
        ('RMSE', lr_metrics['rmse'], rf_metrics['rmse'])
    ]):
        ax.bar(['LR','RF'], [lrv, rfv], color=[ACCENT2, ACCENT], width=0.4)
        ax.set_title(metric, color='white')
        ax.set_facecolor('#0e1018')
    fig.patch.set_facecolor('#07080d')
    plt.suptitle("Error Metrics", color='white')
    plt.tight_layout()
    charts['errors'] = fig_to_b64(fig); plt.close(fig)

    # -- Feature importance --
    fig, ax = plt.subplots(figsize=(7,4))
    top10 = feature_importance.head(10)
    colors_fi = [f'hsl({185+i*8}, 85%, {55-i*2}%)' for i in range(10)]
    ax.barh(top10.index[::-1], top10.values[::-1],
            color=[ACCENT, ACCENT3, ACCENT2,
                   '#34d399','#fbbf24','#f472b6',
                   '#60a5fa','#a3e635','#fb923c','#e879f9'])
    ax.set_title("Top 10 Feature Importances", color='white')
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['features'] = fig_to_b64(fig); plt.close(fig)

    # -- Cross-validation --
    fig, ax = plt.subplots(figsize=(7,3.5))
    folds = range(1, 6)
    ax.plot(folds, cv_lr, marker='o', color=ACCENT2, label='Linear Regression')
    ax.plot(folds, cv_rf, marker='s', color=ACCENT,  label='Random Forest')
    ax.axhline(cv_lr.mean(), linestyle='--', color=ACCENT2, alpha=0.5)
    ax.axhline(cv_rf.mean(), linestyle='--', color=ACCENT,  alpha=0.5)
    ax.set_title("K-Fold Cross-Validation (k=5)", color='white')
    ax.legend(); ax.set_xlabel("Fold"); ax.set_ylabel("R²")
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['cv'] = fig_to_b64(fig); plt.close(fig)

    # -- Actual vs Predicted (RF) --
    fig, ax = plt.subplots(figsize=(6,4))
    ax.scatter(y_test, y_pred_rf, alpha=0.25, color=ACCENT, s=8)
    mn, mx = y_test.min(), y_test.max()
    ax.plot([mn, mx], [mn, mx], color=ACCENT2, lw=1.5)
    ax.set_title("Actual vs Predicted (RF)", color='white')
    ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['actual_pred'] = fig_to_b64(fig); plt.close(fig)

    # -- Residuals --
    errors = y_test - y_pred_rf
    fig, axes = plt.subplots(1, 2, figsize=(9,3.5))
    axes[0].hist(errors, bins=50, color=ACCENT3, edgecolor='none')
    axes[0].set_title("Error Distribution", color='white')
    axes[0].set_facecolor('#0e1018')
    axes[1].scatter(y_pred_rf, errors, alpha=0.2, color=ACCENT, s=6)
    axes[1].axhline(0, color=ACCENT2, lw=1.5)
    axes[1].set_title("Residual Plot", color='white')
    axes[1].set_facecolor('#0e1018')
    fig.patch.set_facecolor('#07080d')
    plt.tight_layout()
    charts['residuals'] = fig_to_b64(fig); plt.close(fig)

    # -- Baseline vs Engineered --
    fig, axes = plt.subplots(1, 2, figsize=(8,3.5))
    axes[0].bar(['Baseline','Engineered'],
                [baseline['r2_base'], baseline['r2_eng']],
                color=['#475569', ACCENT])
    axes[0].set_title("R² Score", color='white'); axes[0].set_ylim(0,1)
    axes[0].set_facecolor('#0e1018')
    axes[1].bar(['Baseline','Engineered'],
                [baseline['mae_base'], baseline['mae_eng']],
                color=['#475569', ACCENT2])
    axes[1].set_title("MAE", color='white')
    axes[1].set_facecolor('#0e1018')
    fig.patch.set_facecolor('#07080d')
    plt.suptitle("Baseline vs Feature-Engineered Model", color='white')
    plt.tight_layout()
    charts['baseline'] = fig_to_b64(fig); plt.close(fig)

    return charts


# ============================================================
# SECTION 16 — HTML TEMPLATE (Website)
# ============================================================
HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Metro Traffic Intelligence</title>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap" rel="stylesheet"/>
<style>
:root{
  --bg:#f4f6fb;--panel:#ffffff;--border:#e2e8f0;
  --accent:#0891b2;--accent2:#e11d48;--accent3:#7c3aed;
  --text:#1e293b;--muted:#64748b;
  --grid:rgba(15,23,42,0.035);--glow:0 0 24px rgba(8,145,178,0.15);
}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0;}
body{
  background:var(--bg);color:var(--text);
  font-family:'JetBrains Mono',monospace;min-height:100vh;
  background-image:
    linear-gradient(var(--grid) 1px,transparent 1px),
    linear-gradient(90deg,var(--grid) 1px,transparent 1px);
  background-size:40px 40px;
}
header{
  border-bottom:1px solid var(--border);padding:18px 40px;
  display:flex;align-items:center;gap:16px;
  background:rgba(14,16,24,0.9);backdrop-filter:blur(10px);
  position:sticky;top:0;z-index:100;
}
.logo-mark{
  width:34px;height:34px;background:var(--accent);
  clip-path:polygon(50% 0%,100% 25%,100% 75%,50% 100%,0% 75%,0% 25%);
  animation:pulse-glow 3s ease-in-out infinite;
}
@keyframes pulse-glow{
  0%,100%{box-shadow:0 0 12px var(--accent);}
  50%{box-shadow:0 0 28px var(--accent),0 0 60px rgba(0,229,255,0.3);}
}
header h1{
  font-family:'Syne',sans-serif;font-weight:800;font-size:1.05rem;
  letter-spacing:.15em;text-transform:uppercase;color:var(--accent);
}
.badge{
  margin-left:auto;font-size:.6rem;padding:3px 10px;
  border:1px solid var(--accent);color:var(--accent);
  letter-spacing:.1em;text-transform:uppercase;border-radius:2px;
}
main{padding:32px 40px;max-width:1400px;margin:0 auto;}
.section-title{
  font-family:'Syne',sans-serif;font-size:.62rem;letter-spacing:.25em;
  text-transform:uppercase;color:var(--muted);margin-bottom:14px;
  display:flex;align-items:center;gap:10px;margin-top:36px;
}
.section-title::after{content:'';flex:1;height:1px;background:var(--border);}
.input-grid{
  display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));
  gap:14px;margin-bottom:22px;
}
.field{
  background:var(--panel);border:1px solid var(--border);
  padding:14px 16px;position:relative;
  transition:border-color .2s,box-shadow .2s;
}
.field:hover{border-color:rgba(0,229,255,0.3);}
.field:focus-within{border-color:var(--accent);box-shadow:var(--glow);}
.field label{
  display:block;font-size:.56rem;letter-spacing:.15em;
  text-transform:uppercase;color:var(--muted);margin-bottom:8px;
}
.field input,.field select{
  width:100%;background:transparent;border:none;outline:none;
  color:var(--text);font-family:'JetBrains Mono',monospace;
  font-size:.9rem;font-weight:500;
}
.field select option{background:#1a1d2e;}
.field .unit{position:absolute;right:14px;bottom:14px;font-size:.58rem;color:var(--accent);opacity:.7;}
.slider-val{font-size:.95rem;font-weight:500;color:var(--text);margin-bottom:4px;}
input[type=range]{
  -webkit-appearance:none;width:100%;height:3px;
  background:var(--border);outline:none;margin-top:6px;
}
input[type=range]::-webkit-slider-thumb{
  -webkit-appearance:none;width:13px;height:13px;
  background:var(--accent);cursor:pointer;
  clip-path:polygon(50% 0%,100% 50%,50% 100%,0% 50%);
}
#predictBtn{
  font-family:'Syne',sans-serif;font-weight:700;letter-spacing:.12em;
  text-transform:uppercase;font-size:.85rem;padding:14px 38px;
  background:var(--accent);color:#000;border:none;cursor:pointer;
  clip-path:polygon(8px 0%,100% 0%,calc(100% - 8px) 100%,0% 100%);
  transition:filter .2s,transform .15s;
}
#predictBtn:hover{filter:brightness(1.2);transform:translateY(-1px);}
#predictBtn:disabled{opacity:.5;cursor:not-allowed;}
.predict-row{display:flex;align-items:center;gap:16px;margin-bottom:32px;}
.status-pill{font-size:.65rem;color:var(--muted);}
.result-hero{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;margin-bottom:30px;}
.metric-card{
  background:var(--panel);border:1px solid var(--border);
  padding:22px 24px;position:relative;overflow:hidden;
  opacity:0;transform:translateY(12px);
  transition:opacity .4s,transform .4s;
}
.metric-card.visible{opacity:1;transform:translateY(0);}
.metric-card::before{content:'';position:absolute;top:0;left:0;width:100%;height:2px;}
.metric-card.primary::before{background:var(--accent);}
.metric-card.secondary::before{background:var(--accent2);}
.metric-card.tertiary::before{background:var(--accent3);}
.metric-label{font-size:.56rem;letter-spacing:.18em;text-transform:uppercase;color:var(--muted);margin-bottom:10px;}
.metric-value{font-family:'Syne',sans-serif;font-size:2.2rem;font-weight:800;line-height:1;}
.metric-card.primary .metric-value{color:var(--accent);}
.metric-card.secondary .metric-value{color:var(--accent2);}
.metric-card.tertiary .metric-value{color:var(--accent3);}
.metric-sub{font-size:.62rem;color:var(--muted);margin-top:6px;}
.insight-box{
  background:var(--panel);border:1px solid var(--border);
  border-left:3px solid var(--accent);padding:16px 20px;
  margin-bottom:32px;font-size:.78rem;line-height:1.8;color:#a0aec0;
}
.insight-box strong{color:var(--accent);}
.charts-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:24px;}
.chart-panel{background:var(--panel);border:1px solid var(--border);padding:20px;}
.chart-panel.full{grid-column:1/-1;}
.chart-title{
  font-family:'Syne',sans-serif;font-size:.68rem;letter-spacing:.12em;
  text-transform:uppercase;color:#94a3b8;margin-bottom:14px;
}
.chart-panel img{width:100%;border-radius:2px;}
.compare-table{width:100%;border-collapse:collapse;font-size:.76rem;margin-top:12px;}
.compare-table th{
  text-align:left;padding:10px 14px;font-size:.56rem;
  letter-spacing:.15em;text-transform:uppercase;color:var(--muted);
  border-bottom:1px solid var(--border);
}
.compare-table td{padding:11px 14px;border-bottom:1px solid rgba(28,31,46,0.5);}
.compare-table tr:hover td{background:rgba(0,229,255,0.03);}
.win{color:var(--accent);font-weight:600;}
.loss{color:var(--muted);}
::-webkit-scrollbar{width:6px;}
::-webkit-scrollbar-track{background:var(--bg);}
::-webkit-scrollbar-thumb{background:var(--border);}
@media(max-width:900px){
  main{padding:20px;}
  .result-hero{grid-template-columns:1fr 1fr;}
  .charts-grid{grid-template-columns:1fr;}
  .chart-panel.full{grid-column:1;}
}
@media(max-width:600px){
  header{padding:14px 20px;}
  .result-hero{grid-template-columns:1fr;}
}
</style>
</head>
<body>
<header>
  <div class="logo-mark"></div>
  <h1>Metro Traffic Intelligence</h1>
  <span class="badge">Random Forest · R²={{ "%.4f"|format(rf_r2) }}</span>
</header>

<main>

  <!-- INPUTS -->
  <div class="section-title">// Input Parameters</div>
  <div class="input-grid">
    <div class="field" style="grid-column:span 2;">
      <label>Hour of Day (0–23)</label>
      <div class="slider-val" id="hourVal">8</div>
      <input type="range" id="hour" min="0" max="23" value="8"
             oninput="document.getElementById('hourVal').textContent=this.value"/>
    </div>
    <div class="field">
      <label>Day of Week</label>
      <select id="day">
        <option value="0">Monday</option><option value="1">Tuesday</option>
        <option value="2">Wednesday</option><option value="3">Thursday</option>
        <option value="4">Friday</option><option value="5">Saturday</option>
        <option value="6">Sunday</option>
      </select>
    </div>
    <div class="field">
      <label>Month</label>
      <select id="month">
        <option value="1">January</option><option value="2">February</option>
        <option value="3">March</option><option value="4">April</option>
        <option value="5">May</option><option value="6">June</option>
        <option value="7">July</option><option value="8">August</option>
        <option value="9">September</option><option value="10">October</option>
        <option value="11">November</option><option value="12">December</option>
      </select>
    </div>
    <div class="field">
      <label>Temperature</label>
      <div class="slider-val" id="tempVal">280</div>
      <input type="range" id="temp" min="240" max="315" value="280"
             oninput="document.getElementById('tempVal').textContent=this.value"/>
      <span class="unit">K</span>
    </div>
    <div class="field">
      <label>Rain (last 1h)</label>
      <input type="number" id="rain" value="0" min="0" step="0.1"/>
      <span class="unit">mm</span>
    </div>
    <div class="field">
      <label>Snow (last 1h)</label>
      <input type="number" id="snow" value="0" min="0" step="0.1"/>
      <span class="unit">mm</span>
    </div>
    <div class="field">
      <label>Cloud Coverage</label>
      <div class="slider-val" id="cloudVal">40</div>
      <input type="range" id="clouds" min="0" max="100" value="40"
             oninput="document.getElementById('cloudVal').textContent=this.value"/>
      <span class="unit">%</span>
    </div>
    <div class="field">
      <label>Weather Category</label>
      <select id="weather">
        <option>Clear</option><option>Clouds</option><option>Rain</option>
        <option>Snow</option><option>Drizzle</option><option>Mist</option>
        <option>Fog</option><option>Haze</option><option>Thunderstorm</option>
      </select>
    </div>
    <div class="field">
      <label>Holiday</label>
      <select id="holiday">
        <option value="None">None</option>
        <option value="Columbus Day">Columbus Day</option>
        <option value="Veterans Day">Veterans Day</option>
        <option value="Thanksgiving Day">Thanksgiving Day</option>
        <option value="Christmas Day">Christmas Day</option>
        <option value="New Years Day">New Years Day</option>
        <option value="Martin Luther King Jr Day">MLK Day</option>
        <option value="Memorial Day">Memorial Day</option>
        <option value="Independence Day">Independence Day</option>
        <option value="Labor Day">Labor Day</option>
        <option value="Washingtons Birthday">Washington's Birthday</option>
        <option value="State Fair">State Fair</option>
      </select>
    </div>
  </div>

  <div class="predict-row">
    <button id="predictBtn" onclick="runPrediction()">▶ Run Prediction</button>
    <span class="status-pill" id="statusTxt">Configure inputs and click predict</span>
  </div>

  <!-- RESULTS -->
  <div class="section-title">// Prediction Output</div>
  <div class="result-hero">
    <div class="metric-card primary" id="card0">
      <div class="metric-label">Predicted Traffic Volume</div>
      <div class="metric-value" id="metricTV">—</div>
      <div class="metric-sub" id="metricSub">vehicles / hour</div>
    </div>
    <div class="metric-card secondary" id="card1">
      <div class="metric-label">Congestion Level</div>
      <div class="metric-value" id="metricCong">—</div>
      <div class="metric-sub" id="metricCongSub">—</div>
    </div>
    <div class="metric-card tertiary" id="card2">
      <div class="metric-label">Context Flags</div>
      <div class="metric-value" id="metricFlags" style="font-size:1rem;line-height:1.7;">—</div>
      <div class="metric-sub">time &amp; weather signals</div>
    </div>
  </div>

  <div class="insight-box" id="insightBox">
    <strong>Awaiting prediction.</strong> Adjust the parameters above and click
    <strong>Run Prediction</strong> to get a real model output from your trained Random Forest.
  </div>

  <!-- EDA CHARTS -->
  <div class="section-title">// Exploratory Data Analysis</div>
  <div class="chart-panel full" style="margin-bottom:18px;">
    <div class="chart-title">Average Traffic Volume by Hour</div>
    <img src="data:image/png;base64,{{ charts.hourly }}" alt="hourly"/>
  </div>
  <div class="charts-grid">
    <div class="chart-panel">
      <div class="chart-title">Traffic by Day of Week</div>
      <img src="data:image/png;base64,{{ charts.daily }}" alt="daily"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">Traffic by Month</div>
      <img src="data:image/png;base64,{{ charts.monthly }}" alt="monthly"/>
    </div>
    <div class="chart-panel full">
      <div class="chart-title">Correlation Matrix</div>
      <img src="data:image/png;base64,{{ charts.heatmap }}" alt="heatmap"/>
    </div>
  </div>

  <!-- MODEL CHARTS -->
  <div class="section-title">// Model Performance</div>
  <div class="charts-grid">
    <div class="chart-panel">
      <div class="chart-title">R² Comparison</div>
      <img src="data:image/png;base64,{{ charts.r2 }}" alt="r2"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">MAE &amp; RMSE Comparison</div>
      <img src="data:image/png;base64,{{ charts.errors }}" alt="errors"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">Top 10 Feature Importances</div>
      <img src="data:image/png;base64,{{ charts.features }}" alt="features"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">K-Fold Cross Validation (k=5)</div>
      <img src="data:image/png;base64,{{ charts.cv }}" alt="cv"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">Actual vs Predicted (Random Forest)</div>
      <img src="data:image/png;base64,{{ charts.actual_pred }}" alt="actual_pred"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">Residual Analysis</div>
      <img src="data:image/png;base64,{{ charts.residuals }}" alt="residuals"/>
    </div>
    <div class="chart-panel full">
      <div class="chart-title">Baseline vs Feature-Engineered Model</div>
      <img src="data:image/png;base64,{{ charts.baseline }}" alt="baseline"/>
    </div>
  </div>

  <!-- METRICS TABLE -->
  <div class="section-title">// Model Metrics Summary</div>
  <div class="chart-panel" style="margin-bottom:48px;">
    <div class="chart-title">Linear Regression vs Random Forest</div>
    <table class="compare-table">
      <thead>
        <tr>
          <th>Model</th><th>R² Score</th><th>MAE</th>
          <th>RMSE</th><th>Train R²</th><th>Fit Status</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Linear Regression</td>
          <td class="loss">{{ "%.4f"|format(lr_r2) }}</td>
          <td class="loss">{{ "%.4f"|format(lr_mae) }}</td>
          <td class="loss">{{ "%.4f"|format(lr_rmse) }}</td>
          <td>{{ "%.4f"|format(lr_train_r2) }}</td>
          <td style="color:var(--accent2)">{{ lr_fit }}</td>
        </tr>
        <tr>
          <td>Random Forest</td>
          <td class="win">{{ "%.4f"|format(rf_r2) }}</td>
          <td class="win">{{ "%.4f"|format(rf_mae) }}</td>
          <td class="win">{{ "%.4f"|format(rf_rmse) }}</td>
          <td>{{ "%.4f"|format(rf_train_r2) }}</td>
          <td style="color:var(--accent)">{{ rf_fit }}</td>
        </tr>
      </tbody>
    </table>
  </div>

</main>

<script>
function runPrediction(){
  const btn = document.getElementById('predictBtn');
  btn.disabled = true;
  document.getElementById('statusTxt').textContent = 'Calling model…';

  const payload = {
    hour    : document.getElementById('hour').value,
    day     : document.getElementById('day').value,
    month   : document.getElementById('month').value,
    'Temperature(K)' : document.getElementById('temp').value,
    Rain_mm : document.getElementById('rain').value  || 0,
    Snow_mm : document.getElementById('snow').value  || 0,
    Cloud_Coverage_Pct : document.getElementById('clouds').value,
    Weather_Category   : document.getElementById('weather').value,
    holiday : document.getElementById('holiday').value
  };

  fetch('/predict', {
    method  : 'POST',
    headers : {'Content-Type':'application/json'},
    body    : JSON.stringify(payload)
  })
  .then(r => r.json())
  .then(data => {
    if(data.error){ alert('Error: '+data.error); return; }

    const vol  = Math.round(data.predicted_volume);
    const logv = data.log_prediction.toFixed(4);

    document.getElementById('metricTV').textContent   = vol.toLocaleString();
    document.getElementById('metricSub').textContent  = `log1p value: ${logv}`;

    let cong='LOW', congSub='Light traffic', congColor='var(--accent)';
    if(vol > 5000){ cong='HIGH';     congSub='Heavy congestion';  congColor='var(--accent2)'; }
    else if(vol > 2500){ cong='MODERATE'; congSub='Moderate flow'; congColor='#f6c90e'; }
    document.getElementById('metricCong').textContent    = cong;
    document.getElementById('metricCong').style.color    = congColor;
    document.getElementById('metricCongSub').textContent = congSub;

    const flags = [];
    const hour = parseInt(payload.hour), day = parseInt(payload.day);
    if([7,8,9,16,17,18].includes(hour) && day<5) flags.push('⚡ Rush Hour');
    if(day>=5) flags.push('🏖 Weekend');
    if(payload.holiday !== 'None') flags.push('🎉 Holiday');
    if(parseFloat(payload.Rain_mm)>0 || parseFloat(payload.Snow_mm)>0) flags.push('🌧 Precipitation');
    document.getElementById('metricFlags').textContent = flags.length ? flags.join('\n') : '— No special flags';

    ['card0','card1','card2'].forEach((id,i)=>{
      const el=document.getElementById(id);
      el.classList.remove('visible');
      setTimeout(()=>el.classList.add('visible'), i*90);
    });

    const dayNames=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'];
    const monthNames=['','January','February','March','April','May','June','July','August','September','October','November','December'];
    document.getElementById('insightBox').innerHTML=`
      <strong>Model Prediction:</strong> On <strong>${dayNames[day]}</strong>
      in <strong>${monthNames[parseInt(payload.month)]}</strong>
      at <strong>${String(hour).padStart(2,'0')}:00</strong>
      with <strong>${payload.Weather_Category}</strong> weather —
      your trained Random Forest predicts
      <strong style="color:var(--accent)">${vol.toLocaleString()} vehicles/hr</strong>
      (log1p = ${logv}).
      ${flags.length ? ' Flags: '+flags.join(', ')+'.' : ''}
    `;

    document.getElementById('statusTxt').textContent = 'Predicted at '+new Date().toLocaleTimeString();
    btn.disabled = false;
  })
  .catch(err=>{
    alert('Fetch error: '+err);
    btn.disabled = false;
  });
}
</script>
</body>
</html>
"""


# ============================================================
# SECTION 17 — FLASK APP
# ============================================================
app = Flask(__name__)

# Global variables (populated once on startup)
MODEL_RF      = None
MODEL_LR      = None
X_COLUMNS     = None
CHARTS        = None
METRICS       = {}

@app.route('/')
def index():
    m = METRICS
    lr_gap = m['lr']['train_r2'] - m['lr']['r2']
    rf_gap = m['rf']['train_r2'] - m['rf']['r2']

    lr_fit = 'Likely Underfitting' if m['lr']['train_r2'] < 0.5 else \
             ('Overfitting' if lr_gap > 0.1 else 'Good Fit')
    rf_fit = 'Likely Underfitting' if m['rf']['train_r2'] < 0.5 else \
             ('Overfitting' if rf_gap > 0.1 else 'Good Fit')

    return render_template_string(
        HTML_TEMPLATE,
        charts      = CHARTS,
        rf_r2       = m['rf']['r2'],
        rf_mae      = m['rf']['mae'],
        rf_rmse     = m['rf']['rmse'],
        rf_train_r2 = m['rf']['train_r2'],
        rf_fit      = rf_fit,
        lr_r2       = m['lr']['r2'],
        lr_mae      = m['lr']['mae'],
        lr_rmse     = m['lr']['rmse'],
        lr_train_r2 = m['lr']['train_r2'],
        lr_fit      = lr_fit,
    )


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data       = request.get_json()
        raw_vol    = predict_single(MODEL_RF, X_COLUMNS, data)
        log_pred   = float(np.log1p(raw_vol))
        return jsonify({
            'predicted_volume': raw_vol,
            'log_prediction'  : log_pred
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


# ============================================================
# SECTION 18 — MAIN: TRAIN MODEL THEN LAUNCH FLASK
# ============================================================
if __name__ == '__main__':

    print("\n" + "="*60)
    print("  METRO TRAFFIC INTELLIGENCE — STARTUP")
    print("="*60)

    # --- Load & prepare data ---
    df = load_and_clean(CSV_PATH)
    df = engineer_features(df)
    df = apply_log_transform(df)
    df.to_csv("cleaned_traffic_data.csv", index=False)
    print("[DATA] Saved cleaned_traffic_data.csv")

    X, y, X_train, X_test, y_train, y_test, df_model = prepare_model_data(df)

    # --- Train models ---
    lr,      y_pred_lr, lr_metrics = train_linear_regression(X_train, X_test, y_train, y_test)
    best_rf, y_pred_rf, rf_metrics = train_random_forest(X_train, X_test, y_train, y_test)

    # --- Analysis ---
    feature_importance, f_df = compute_feature_importance(best_rf, X_train, y_train, X)
    cv_lr, cv_rf             = cross_validate_models(lr, best_rf, X, y)
    fit_status               = diagnose_overfitting(lr_metrics, rf_metrics)
    baseline                 = baseline_vs_engineered(df_model, best_rf, X, y, y_test, y_pred_rf)

    # --- Store globals for Flask ---
    MODEL_RF   = best_rf
    MODEL_LR   = lr
    X_COLUMNS  = list(X.columns)
    METRICS    = {'lr': lr_metrics, 'rf': rf_metrics}

    # --- Generate all charts ---
    print("\n[CHARTS] Generating visualizations…")
    CHARTS = generate_charts(
        df, feature_importance, lr_metrics, rf_metrics,
        cv_lr, cv_rf, X, y_test, y_pred_lr, y_pred_rf, baseline
    )
    print("[CHARTS] Done.\n")

    print("="*60)
    print(f"  SERVER RUNNING → http://127.0.0.1:{PORT}")
    print("="*60 + "\n")

    app.run(debug=DEBUG, port=PORT, use_reloader=False)# -*- coding: utf-8 -*-
"""
============================================================
  METRO TRAFFIC VOLUME PREDICTOR
  Author  : Nimra
  File    : traffic_app.py

  HOW TO RUN:
    1. Install dependencies:
       pip install flask numpy pandas scikit-learn seaborn matplotlib

    2. Place your dataset at the path below (or update CSV_PATH)

    3. Run:
       python traffic_app.py

    4. Open browser at:
       http://127.0.0.1:5000
============================================================
"""

# ============================================================
# SECTION 1 — IMPORTS
# ============================================================
import os
import io
import base64
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')          # non-interactive backend (required for Flask)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model    import LinearRegression
from sklearn.ensemble        import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_val_score
from sklearn.metrics         import mean_absolute_error, mean_squared_error, r2_score
from sklearn.feature_selection import f_regression
from flask                   import Flask, request, jsonify, render_template_string

warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid")

# ============================================================
# SECTION 2 — CONFIGURATION
# ============================================================
CSV_PATH   = "G:/Project AI/Metro_Interstate_Traffic_Volume_train.csv"
PORT       = 5000
DEBUG      = True

# ============================================================
# SECTION 3 — DATA LOADING & CLEANING
# ============================================================
def load_and_clean(path):
    df = pd.read_csv(path)

    df['holiday'] = df['holiday'].fillna('None')
    df = df.dropna()
    df = df.drop_duplicates()

    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])

    df['date_time'] = pd.to_datetime(df['date_time'], errors='coerce')
    df = df.dropna(subset=['date_time'])

    df = df.rename(columns={
        'temp'          : 'Temperature(K)',
        'rain_1h'       : 'Rain_mm',
        'snow_1h'       : 'Snow_mm',
        'clouds_all'    : 'Cloud_Coverage_Pct',
        'weather_main'  : 'Weather_Category',
        'traffic_volume': 'Traffic_Volume'
    })

    print(f"[DATA] Loaded {len(df):,} rows after cleaning.")
    return df


# ============================================================
# SECTION 4 — FEATURE EXTRACTION & ENGINEERING
# ============================================================
def engineer_features(df):
    df['hour']  = df['date_time'].dt.hour
    df['day']   = df['date_time'].dt.dayofweek
    df['month'] = df['date_time'].dt.month

    day_map = {0:'Mon',1:'Tue',2:'Wed',3:'Thu',4:'Fri',5:'Sat',6:'Sun'}
    df['Day_Name'] = df['day'].map(day_map)

    df['is_rush_hour'] = df['hour'].apply(lambda x: 1 if x in [7,8,9,16,17,18] else 0)
    df['is_weekend']   = df['day'].apply(lambda x: 1 if x >= 5 else 0)

    return df


# ============================================================
# SECTION 5 — LOG TRANSFORMATION
# ============================================================
def apply_log_transform(df):
    df['Traffic_Volume'] = np.log1p(df['Traffic_Volume'])
    print("[TRANSFORM] Applied log1p to Traffic_Volume to reduce skewness.")
    return df


# ============================================================
# SECTION 6 — MODEL PREPARATION
# ============================================================
def prepare_model_data(df):
    df_model = df.copy()
    df_model = df_model.drop(columns=['date_time', 'Day_Name'])
    df_model = pd.get_dummies(df_model, drop_first=True)

    X = df_model.drop('Traffic_Volume', axis=1)
    y = df_model['Traffic_Volume']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"[MODEL] Train: {len(X_train):,} | Test: {len(X_test):,} samples")
    return X, y, X_train, X_test, y_train, y_test, df_model


# ============================================================
# SECTION 7 — TRAIN LINEAR REGRESSION
# ============================================================
def train_linear_regression(X_train, X_test, y_train, y_test):
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)

    metrics = {
        'r2'      : r2_score(y_test, y_pred),
        'mae'     : mean_absolute_error(y_test, y_pred),
        'mse'     : mean_squared_error(y_test, y_pred),
        'rmse'    : np.sqrt(mean_squared_error(y_test, y_pred)),
        'train_r2': r2_score(y_train, lr.predict(X_train))
    }
    print(f"[LR]  R²={metrics['r2']:.4f}  MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}")
    return lr, y_pred, metrics


# ============================================================
# SECTION 8 — TRAIN RANDOM FOREST (with GridSearchCV)
# ============================================================
def train_random_forest(X_train, X_test, y_train, y_test):
    rf = RandomForestRegressor(random_state=42)

    param_grid = {
        'n_estimators'   : [50, 100],
        'max_depth'      : [10, 20, None],
        'min_samples_split': [2, 5]
    }

    print("[RF]  Running GridSearchCV (this may take a few minutes)…")
    grid = GridSearchCV(rf, param_grid, cv=3, scoring='r2', n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)

    best_rf = grid.best_estimator_
    y_pred  = best_rf.predict(X_test)

    metrics = {
        'r2'        : r2_score(y_test, y_pred),
        'mae'       : mean_absolute_error(y_test, y_pred),
        'mse'       : mean_squared_error(y_test, y_pred),
        'rmse'      : np.sqrt(mean_squared_error(y_test, y_pred)),
        'train_r2'  : r2_score(y_train, best_rf.predict(X_train)),
        'best_params': grid.best_params_
    }
    print(f"[RF]  R²={metrics['r2']:.4f}  MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}")
    print(f"[RF]  Best params: {metrics['best_params']}")
    return best_rf, y_pred, metrics


# ============================================================
# SECTION 9 — FEATURE IMPORTANCE & F-SCORES
# ============================================================
def compute_feature_importance(best_rf, X_train, y_train, X):
    importance = pd.Series(
        best_rf.feature_importances_, index=X.columns
    ).sort_values(ascending=False)

    f_scores, p_values = f_regression(X_train, y_train)
    f_df = pd.DataFrame({
        'Feature': X.columns,
        'F-Score': f_scores,
        'p-value': p_values
    }).sort_values(by='F-Score', ascending=False)

    print("\n[FEATURES] Top 5 by importance:")
    print(importance.head(5).to_string())
    return importance, f_df


# ============================================================
# SECTION 10 — K-FOLD CROSS VALIDATION
# ============================================================
def cross_validate_models(lr, best_rf, X, y):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    cv_lr = cross_val_score(lr,      X, y, cv=kf, scoring='r2')
    cv_rf = cross_val_score(best_rf, X, y, cv=kf, scoring='r2')

    print(f"\n[CV] LR  mean={cv_lr.mean():.4f}  std={cv_lr.std():.4f}")
    print(f"[CV] RF  mean={cv_rf.mean():.4f}  std={cv_rf.std():.4f}")
    return cv_lr, cv_rf


# ============================================================
# SECTION 11 — OVERFITTING DIAGNOSIS
# ============================================================
def diagnose_overfitting(lr_metrics, rf_metrics):
    results = {}
    for name, m in [('Linear Regression', lr_metrics), ('Random Forest', rf_metrics)]:
        gap = m['train_r2'] - m['r2']
        if gap > 0.1:
            status = f"Likely OVERFITTING (gap={gap:.4f})"
        elif m['train_r2'] < 0.5:
            status = f"Likely UNDERFITTING (train R²={m['train_r2']:.4f})"
        else:
            status = f"Good fit (gap={gap:.4f})"
        results[name] = status
        print(f"[FIT] {name}: {status}")
    return results


# ============================================================
# SECTION 12 — BASELINE vs ENGINEERED FEATURES
# ============================================================
def baseline_vs_engineered(df_model, best_rf, X, y, y_test, y_pred_rf):
    baseline_cols = ['Temperature(K)', 'Rain_mm', 'Snow_mm', 'Cloud_Coverage_Pct']
    weather_cols  = [c for c in df_model.columns if c.startswith('Weather_Category')]
    holiday_cols  = [c for c in df_model.columns if c.startswith('holiday')]

    X_baseline = df_model[baseline_cols + weather_cols + holiday_cols]
    Xb_train, Xb_test, yb_train, yb_test = train_test_split(
        X_baseline, y, test_size=0.2, random_state=42
    )

    rf_base = RandomForestRegressor(
        n_estimators=best_rf.n_estimators,
        max_depth=best_rf.max_depth,
        min_samples_split=best_rf.min_samples_split,
        random_state=42
    )
    rf_base.fit(Xb_train, yb_train)
    r2_base  = r2_score(yb_test, rf_base.predict(Xb_test))
    mae_base = mean_absolute_error(yb_test, rf_base.predict(Xb_test))
    r2_eng   = r2_score(y_test, y_pred_rf)
    mae_eng  = mean_absolute_error(y_test, y_pred_rf)

    print(f"\n[BASELINE] R²={r2_base:.4f}  MAE={mae_base:.4f}")
    print(f"[ENGINEERED] R²={r2_eng:.4f}  MAE={mae_eng:.4f}")
    print(f"[IMPROVEMENT] R² +{r2_eng - r2_base:.4f}  MAE -{mae_base - mae_eng:.4f}")

    return {
        'r2_base': r2_base, 'mae_base': mae_base,
        'r2_eng' : r2_eng,  'mae_eng' : mae_eng
    }


# ============================================================
# SECTION 13 — PREDICT SINGLE SAMPLE (used by Flask API)
# ============================================================
def predict_single(model, X_columns, input_dict):
    """
    input_dict keys:
        hour, day, month, Temperature(K), Rain_mm, Snow_mm,
        Cloud_Coverage_Pct, Weather_Category, holiday
    Returns raw (expm1) traffic volume.
    """
    row = {col: 0 for col in X_columns}

    # Numeric features
    for key in ['hour','day','month','Temperature(K)','Rain_mm','Snow_mm','Cloud_Coverage_Pct']:
        if key in row:
            row[key] = float(input_dict.get(key, 0))

    # Derived features
    hour = int(input_dict.get('hour', 0))
    day  = int(input_dict.get('day',  0))
    row['is_rush_hour'] = 1 if hour in [7,8,9,16,17,18] else 0
    row['is_weekend']   = 1 if day >= 5 else 0

    # One-hot: Weather_Category
    wcat = input_dict.get('Weather_Category', 'Clear')
    wcol = f'Weather_Category_{wcat}'
    if wcol in row:
        row[wcol] = 1

    # One-hot: holiday
    hol  = input_dict.get('holiday', 'None')
    hcol = f'holiday_{hol}'
    if hcol in row:
        row[hcol] = 1

    X_input = pd.DataFrame([row])[X_columns]
    log_pred = model.predict(X_input)[0]
    return float(np.expm1(log_pred))


# ============================================================
# SECTION 14 — HELPER: FIGURE → BASE64 PNG
# ============================================================
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110,
                bbox_inches='tight', facecolor='#07080d')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


# ============================================================
# SECTION 15 — GENERATE ALL EDA / MODEL CHARTS AS BASE64
# ============================================================
def generate_charts(df, feature_importance, lr_metrics, rf_metrics,
                    cv_lr, cv_rf, X, y_test, y_pred_lr, y_pred_rf, baseline):

    charts = {}
    plt.style.use('dark_background')
    ACCENT  = '#00e5ff'
    ACCENT2 = '#ff5f57'
    ACCENT3 = '#a78bfa'

    # -- Hourly avg traffic --
    fig, ax = plt.subplots(figsize=(9,3.5))
    hourly = df.groupby('hour')['Traffic_Volume'].mean()
    ax.plot(hourly.index, hourly.values, color=ACCENT, marker='o', lw=2)
    ax.fill_between(hourly.index, hourly.values, alpha=0.15, color=ACCENT)
    ax.set_title("Average Traffic Volume by Hour", color='white')
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['hourly'] = fig_to_b64(fig); plt.close(fig)

    # -- Daily traffic --
    fig, ax = plt.subplots(figsize=(9,3.5))
    day_order = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
    day_avg   = df.groupby('Day_Name')['Traffic_Volume'].mean().reindex(day_order)
    colors    = [ACCENT if v > day_avg.mean() else ACCENT3 for v in day_avg]
    ax.bar(day_avg.index, day_avg.values, color=colors)
    ax.set_title("Traffic Volume by Day of Week", color='white')
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['daily'] = fig_to_b64(fig); plt.close(fig)

    # -- Monthly traffic --
    fig, ax = plt.subplots(figsize=(9,3.5))
    monthly = df.groupby('month')['Traffic_Volume'].mean()
    ax.plot(monthly.index, monthly.values, color=ACCENT3, marker='s', lw=2)
    ax.fill_between(monthly.index, monthly.values, alpha=0.15, color=ACCENT3)
    ax.set_title("Average Traffic Volume by Month", color='white')
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['monthly'] = fig_to_b64(fig); plt.close(fig)

    # -- Correlation heatmap --
    fig, ax = plt.subplots(figsize=(9,6))
    corr = df.select_dtypes(include=['number']).corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                linewidths=0.5, ax=ax, annot_kws={'size':7})
    ax.set_title("Correlation Matrix", color='white')
    fig.patch.set_facecolor('#07080d')
    charts['heatmap'] = fig_to_b64(fig); plt.close(fig)

    # -- R2 comparison --
    fig, ax = plt.subplots(figsize=(6,3.5))
    models  = ['Linear Regression', 'Random Forest']
    r2vals  = [lr_metrics['r2'], rf_metrics['r2']]
    bars = ax.bar(models, r2vals, color=[ACCENT2, ACCENT], width=0.4)
    ax.set_ylim(0, 1); ax.set_title("R² Comparison", color='white')
    for b, v in zip(bars, r2vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.01, f'{v:.4f}',
                ha='center', color='white', fontsize=9)
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['r2'] = fig_to_b64(fig); plt.close(fig)

    # -- MAE / RMSE --
    fig, axes = plt.subplots(1, 2, figsize=(9,3.5))
    for ax, (metric, lrv, rfv) in zip(axes, [
        ('MAE',  lr_metrics['mae'],  rf_metrics['mae']),
        ('RMSE', lr_metrics['rmse'], rf_metrics['rmse'])
    ]):
        ax.bar(['LR','RF'], [lrv, rfv], color=[ACCENT2, ACCENT], width=0.4)
        ax.set_title(metric, color='white')
        ax.set_facecolor('#0e1018')
    fig.patch.set_facecolor('#07080d')
    plt.suptitle("Error Metrics", color='white')
    plt.tight_layout()
    charts['errors'] = fig_to_b64(fig); plt.close(fig)

    # -- Feature importance --
    fig, ax = plt.subplots(figsize=(7,4))
    top10 = feature_importance.head(10)
    colors_fi = [f'hsl({185+i*8}, 85%, {55-i*2}%)' for i in range(10)]
    ax.barh(top10.index[::-1], top10.values[::-1],
            color=[ACCENT, ACCENT3, ACCENT2,
                   '#34d399','#fbbf24','#f472b6',
                   '#60a5fa','#a3e635','#fb923c','#e879f9'])
    ax.set_title("Top 10 Feature Importances", color='white')
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['features'] = fig_to_b64(fig); plt.close(fig)

    # -- Cross-validation --
    fig, ax = plt.subplots(figsize=(7,3.5))
    folds = range(1, 6)
    ax.plot(folds, cv_lr, marker='o', color=ACCENT2, label='Linear Regression')
    ax.plot(folds, cv_rf, marker='s', color=ACCENT,  label='Random Forest')
    ax.axhline(cv_lr.mean(), linestyle='--', color=ACCENT2, alpha=0.5)
    ax.axhline(cv_rf.mean(), linestyle='--', color=ACCENT,  alpha=0.5)
    ax.set_title("K-Fold Cross-Validation (k=5)", color='white')
    ax.legend(); ax.set_xlabel("Fold"); ax.set_ylabel("R²")
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['cv'] = fig_to_b64(fig); plt.close(fig)

    # -- Actual vs Predicted (RF) --
    fig, ax = plt.subplots(figsize=(6,4))
    ax.scatter(y_test, y_pred_rf, alpha=0.25, color=ACCENT, s=8)
    mn, mx = y_test.min(), y_test.max()
    ax.plot([mn, mx], [mn, mx], color=ACCENT2, lw=1.5)
    ax.set_title("Actual vs Predicted (RF)", color='white')
    ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
    ax.set_facecolor('#0e1018'); fig.patch.set_facecolor('#07080d')
    charts['actual_pred'] = fig_to_b64(fig); plt.close(fig)

    # -- Residuals --
    errors = y_test - y_pred_rf
    fig, axes = plt.subplots(1, 2, figsize=(9,3.5))
    axes[0].hist(errors, bins=50, color=ACCENT3, edgecolor='none')
    axes[0].set_title("Error Distribution", color='white')
    axes[0].set_facecolor('#0e1018')
    axes[1].scatter(y_pred_rf, errors, alpha=0.2, color=ACCENT, s=6)
    axes[1].axhline(0, color=ACCENT2, lw=1.5)
    axes[1].set_title("Residual Plot", color='white')
    axes[1].set_facecolor('#0e1018')
    fig.patch.set_facecolor('#07080d')
    plt.tight_layout()
    charts['residuals'] = fig_to_b64(fig); plt.close(fig)

    # -- Baseline vs Engineered --
    fig, axes = plt.subplots(1, 2, figsize=(8,3.5))
    axes[0].bar(['Baseline','Engineered'],
                [baseline['r2_base'], baseline['r2_eng']],
                color=['#475569', ACCENT])
    axes[0].set_title("R² Score", color='white'); axes[0].set_ylim(0,1)
    axes[0].set_facecolor('#0e1018')
    axes[1].bar(['Baseline','Engineered'],
                [baseline['mae_base'], baseline['mae_eng']],
                color=['#475569', ACCENT2])
    axes[1].set_title("MAE", color='white')
    axes[1].set_facecolor('#0e1018')
    fig.patch.set_facecolor('#07080d')
    plt.suptitle("Baseline vs Feature-Engineered Model", color='white')
    plt.tight_layout()
    charts['baseline'] = fig_to_b64(fig); plt.close(fig)

    return charts


# ============================================================
# SECTION 16 — HTML TEMPLATE (Website)
# ============================================================
HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Metro Traffic Intelligence</title>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap" rel="stylesheet"/>
<style>
:root{
  --bg:#07080d;--panel:#0e1018;--border:#1c1f2e;
  --accent:#00e5ff;--accent2:#ff5f57;--accent3:#a78bfa;
  --text:#e2e8f0;--muted:#64748b;
  --grid:rgba(0,229,255,0.04);--glow:0 0 24px rgba(0,229,255,0.15);
}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0;}
body{
  background:var(--bg);color:var(--text);
  font-family:'JetBrains Mono',monospace;min-height:100vh;
  background-image:
    linear-gradient(var(--grid) 1px,transparent 1px),
    linear-gradient(90deg,var(--grid) 1px,transparent 1px);
  background-size:40px 40px;
}
header{
  border-bottom:1px solid var(--border);padding:18px 40px;
  display:flex;align-items:center;gap:16px;
  background:rgba(14,16,24,0.9);backdrop-filter:blur(10px);
  position:sticky;top:0;z-index:100;
}
.logo-mark{
  width:34px;height:34px;background:var(--accent);
  clip-path:polygon(50% 0%,100% 25%,100% 75%,50% 100%,0% 75%,0% 25%);
  animation:pulse-glow 3s ease-in-out infinite;
}
@keyframes pulse-glow{
  0%,100%{box-shadow:0 0 12px var(--accent);}
  50%{box-shadow:0 0 28px var(--accent),0 0 60px rgba(0,229,255,0.3);}
}
header h1{
  font-family:'Syne',sans-serif;font-weight:800;font-size:1.05rem;
  letter-spacing:.15em;text-transform:uppercase;color:var(--accent);
}
.badge{
  margin-left:auto;font-size:.6rem;padding:3px 10px;
  border:1px solid var(--accent);color:var(--accent);
  letter-spacing:.1em;text-transform:uppercase;border-radius:2px;
}
main{padding:32px 40px;max-width:1400px;margin:0 auto;}
.section-title{
  font-family:'Syne',sans-serif;font-size:.62rem;letter-spacing:.25em;
  text-transform:uppercase;color:var(--muted);margin-bottom:14px;
  display:flex;align-items:center;gap:10px;margin-top:36px;
}
.section-title::after{content:'';flex:1;height:1px;background:var(--border);}
.input-grid{
  display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));
  gap:14px;margin-bottom:22px;
}
.field{
  background:var(--panel);border:1px solid var(--border);
  padding:14px 16px;position:relative;
  transition:border-color .2s,box-shadow .2s;
}
.field:hover{border-color:rgba(0,229,255,0.3);}
.field:focus-within{border-color:var(--accent);box-shadow:var(--glow);}
.field label{
  display:block;font-size:.56rem;letter-spacing:.15em;
  text-transform:uppercase;color:var(--muted);margin-bottom:8px;
}
.field input,.field select{
  width:100%;background:transparent;border:none;outline:none;
  color:var(--text);font-family:'JetBrains Mono',monospace;
  font-size:.9rem;font-weight:500;
}
.field select option{background:#1a1d2e;}
.field .unit{position:absolute;right:14px;bottom:14px;font-size:.58rem;color:var(--accent);opacity:.7;}
.slider-val{font-size:.95rem;font-weight:500;color:var(--text);margin-bottom:4px;}
input[type=range]{
  -webkit-appearance:none;width:100%;height:3px;
  background:var(--border);outline:none;margin-top:6px;
}
input[type=range]::-webkit-slider-thumb{
  -webkit-appearance:none;width:13px;height:13px;
  background:var(--accent);cursor:pointer;
  clip-path:polygon(50% 0%,100% 50%,50% 100%,0% 50%);
}
#predictBtn{
  font-family:'Syne',sans-serif;font-weight:700;letter-spacing:.12em;
  text-transform:uppercase;font-size:.85rem;padding:14px 38px;
  background:var(--accent);color:#000;border:none;cursor:pointer;
  clip-path:polygon(8px 0%,100% 0%,calc(100% - 8px) 100%,0% 100%);
  transition:filter .2s,transform .15s;
}
#predictBtn:hover{filter:brightness(1.2);transform:translateY(-1px);}
#predictBtn:disabled{opacity:.5;cursor:not-allowed;}
.predict-row{display:flex;align-items:center;gap:16px;margin-bottom:32px;}
.status-pill{font-size:.65rem;color:var(--muted);}
.result-hero{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;margin-bottom:30px;}
.metric-card{
  background:var(--panel);border:1px solid var(--border);
  padding:22px 24px;position:relative;overflow:hidden;
  opacity:0;transform:translateY(12px);
  transition:opacity .4s,transform .4s;
}
.metric-card.visible{opacity:1;transform:translateY(0);}
.metric-card::before{content:'';position:absolute;top:0;left:0;width:100%;height:2px;}
.metric-card.primary::before{background:var(--accent);}
.metric-card.secondary::before{background:var(--accent2);}
.metric-card.tertiary::before{background:var(--accent3);}
.metric-label{font-size:.56rem;letter-spacing:.18em;text-transform:uppercase;color:var(--muted);margin-bottom:10px;}
.metric-value{font-family:'Syne',sans-serif;font-size:2.2rem;font-weight:800;line-height:1;}
.metric-card.primary .metric-value{color:var(--accent);}
.metric-card.secondary .metric-value{color:var(--accent2);}
.metric-card.tertiary .metric-value{color:var(--accent3);}
.metric-sub{font-size:.62rem;color:var(--muted);margin-top:6px;}
.insight-box{
  background:var(--panel);border:1px solid var(--border);
  border-left:3px solid var(--accent);padding:16px 20px;
  margin-bottom:32px;font-size:.78rem;line-height:1.8;color:#a0aec0;
}
.insight-box strong{color:var(--accent);}
.charts-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:24px;}
.chart-panel{background:var(--panel);border:1px solid var(--border);padding:20px;}
.chart-panel.full{grid-column:1/-1;}
.chart-title{
  font-family:'Syne',sans-serif;font-size:.68rem;letter-spacing:.12em;
  text-transform:uppercase;color:#94a3b8;margin-bottom:14px;
}
.chart-panel img{width:100%;border-radius:2px;}
.compare-table{width:100%;border-collapse:collapse;font-size:.76rem;margin-top:12px;}
.compare-table th{
  text-align:left;padding:10px 14px;font-size:.56rem;
  letter-spacing:.15em;text-transform:uppercase;color:var(--muted);
  border-bottom:1px solid var(--border);
}
.compare-table td{padding:11px 14px;border-bottom:1px solid rgba(28,31,46,0.5);}
.compare-table tr:hover td{background:rgba(0,229,255,0.03);}
.win{color:var(--accent);font-weight:600;}
.loss{color:var(--muted);}
::-webkit-scrollbar{width:6px;}
::-webkit-scrollbar-track{background:var(--bg);}
::-webkit-scrollbar-thumb{background:var(--border);}
@media(max-width:900px){
  main{padding:20px;}
  .result-hero{grid-template-columns:1fr 1fr;}
  .charts-grid{grid-template-columns:1fr;}
  .chart-panel.full{grid-column:1;}
}
@media(max-width:600px){
  header{padding:14px 20px;}
  .result-hero{grid-template-columns:1fr;}
}
</style>
</head>
<body>
<header>
  <div class="logo-mark"></div>
  <h1>Metro Traffic Intelligence</h1>
  <span class="badge">Random Forest · R²={{ "%.4f"|format(rf_r2) }}</span>
</header>

<main>

  <!-- INPUTS -->
  <div class="section-title">// Input Parameters</div>
  <div class="input-grid">
    <div class="field" style="grid-column:span 2;">
      <label>Hour of Day (0–23)</label>
      <div class="slider-val" id="hourVal">8</div>
      <input type="range" id="hour" min="0" max="23" value="8"
             oninput="document.getElementById('hourVal').textContent=this.value"/>
    </div>
    <div class="field">
      <label>Day of Week</label>
      <select id="day">
        <option value="0">Monday</option><option value="1">Tuesday</option>
        <option value="2">Wednesday</option><option value="3">Thursday</option>
        <option value="4">Friday</option><option value="5">Saturday</option>
        <option value="6">Sunday</option>
      </select>
    </div>
    <div class="field">
      <label>Month</label>
      <select id="month">
        <option value="1">January</option><option value="2">February</option>
        <option value="3">March</option><option value="4">April</option>
        <option value="5">May</option><option value="6">June</option>
        <option value="7">July</option><option value="8">August</option>
        <option value="9">September</option><option value="10">October</option>
        <option value="11">November</option><option value="12">December</option>
      </select>
    </div>
    <div class="field">
      <label>Temperature</label>
      <div class="slider-val" id="tempVal">280</div>
      <input type="range" id="temp" min="240" max="315" value="280"
             oninput="document.getElementById('tempVal').textContent=this.value"/>
      <span class="unit">K</span>
    </div>
    <div class="field">
      <label>Rain (last 1h)</label>
      <input type="number" id="rain" value="0" min="0" step="0.1"/>
      <span class="unit">mm</span>
    </div>
    <div class="field">
      <label>Snow (last 1h)</label>
      <input type="number" id="snow" value="0" min="0" step="0.1"/>
      <span class="unit">mm</span>
    </div>
    <div class="field">
      <label>Cloud Coverage</label>
      <div class="slider-val" id="cloudVal">40</div>
      <input type="range" id="clouds" min="0" max="100" value="40"
             oninput="document.getElementById('cloudVal').textContent=this.value"/>
      <span class="unit">%</span>
    </div>
    <div class="field">
      <label>Weather Category</label>
      <select id="weather">
        <option>Clear</option><option>Clouds</option><option>Rain</option>
        <option>Snow</option><option>Drizzle</option><option>Mist</option>
        <option>Fog</option><option>Haze</option><option>Thunderstorm</option>
      </select>
    </div>
    <div class="field">
      <label>Holiday</label>
      <select id="holiday">
        <option value="None">None</option>
        <option value="Columbus Day">Columbus Day</option>
        <option value="Veterans Day">Veterans Day</option>
        <option value="Thanksgiving Day">Thanksgiving Day</option>
        <option value="Christmas Day">Christmas Day</option>
        <option value="New Years Day">New Years Day</option>
        <option value="Martin Luther King Jr Day">MLK Day</option>
        <option value="Memorial Day">Memorial Day</option>
        <option value="Independence Day">Independence Day</option>
        <option value="Labor Day">Labor Day</option>
        <option value="Washingtons Birthday">Washington's Birthday</option>
        <option value="State Fair">State Fair</option>
      </select>
    </div>
  </div>

  <div class="predict-row">
    <button id="predictBtn" onclick="runPrediction()">▶ Run Prediction</button>
    <span class="status-pill" id="statusTxt">Configure inputs and click predict</span>
  </div>

  <!-- RESULTS -->
  <div class="section-title">// Prediction Output</div>
  <div class="result-hero">
    <div class="metric-card primary" id="card0">
      <div class="metric-label">Predicted Traffic Volume</div>
      <div class="metric-value" id="metricTV">—</div>
      <div class="metric-sub" id="metricSub">vehicles / hour</div>
    </div>
    <div class="metric-card secondary" id="card1">
      <div class="metric-label">Congestion Level</div>
      <div class="metric-value" id="metricCong">—</div>
      <div class="metric-sub" id="metricCongSub">—</div>
    </div>
    <div class="metric-card tertiary" id="card2">
      <div class="metric-label">Context Flags</div>
      <div class="metric-value" id="metricFlags" style="font-size:1rem;line-height:1.7;">—</div>
      <div class="metric-sub">time &amp; weather signals</div>
    </div>
  </div>

  <div class="insight-box" id="insightBox">
    <strong>Awaiting prediction.</strong> Adjust the parameters above and click
    <strong>Run Prediction</strong> to get a real model output from your trained Random Forest.
  </div>

  <!-- EDA CHARTS -->
  <div class="section-title">// Exploratory Data Analysis</div>
  <div class="chart-panel full" style="margin-bottom:18px;">
    <div class="chart-title">Average Traffic Volume by Hour</div>
    <img src="data:image/png;base64,{{ charts.hourly }}" alt="hourly"/>
  </div>
  <div class="charts-grid">
    <div class="chart-panel">
      <div class="chart-title">Traffic by Day of Week</div>
      <img src="data:image/png;base64,{{ charts.daily }}" alt="daily"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">Traffic by Month</div>
      <img src="data:image/png;base64,{{ charts.monthly }}" alt="monthly"/>
    </div>
    <div class="chart-panel full">
      <div class="chart-title">Correlation Matrix</div>
      <img src="data:image/png;base64,{{ charts.heatmap }}" alt="heatmap"/>
    </div>
  </div>

  <!-- MODEL CHARTS -->
  <div class="section-title">// Model Performance</div>
  <div class="charts-grid">
    <div class="chart-panel">
      <div class="chart-title">R² Comparison</div>
      <img src="data:image/png;base64,{{ charts.r2 }}" alt="r2"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">MAE &amp; RMSE Comparison</div>
      <img src="data:image/png;base64,{{ charts.errors }}" alt="errors"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">Top 10 Feature Importances</div>
      <img src="data:image/png;base64,{{ charts.features }}" alt="features"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">K-Fold Cross Validation (k=5)</div>
      <img src="data:image/png;base64,{{ charts.cv }}" alt="cv"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">Actual vs Predicted (Random Forest)</div>
      <img src="data:image/png;base64,{{ charts.actual_pred }}" alt="actual_pred"/>
    </div>
    <div class="chart-panel">
      <div class="chart-title">Residual Analysis</div>
      <img src="data:image/png;base64,{{ charts.residuals }}" alt="residuals"/>
    </div>
    <div class="chart-panel full">
      <div class="chart-title">Baseline vs Feature-Engineered Model</div>
      <img src="data:image/png;base64,{{ charts.baseline }}" alt="baseline"/>
    </div>
  </div>

  <!-- METRICS TABLE -->
  <div class="section-title">// Model Metrics Summary</div>
  <div class="chart-panel" style="margin-bottom:48px;">
    <div class="chart-title">Linear Regression vs Random Forest</div>
    <table class="compare-table">
      <thead>
        <tr>
          <th>Model</th><th>R² Score</th><th>MAE</th>
          <th>RMSE</th><th>Train R²</th><th>Fit Status</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Linear Regression</td>
          <td class="loss">{{ "%.4f"|format(lr_r2) }}</td>
          <td class="loss">{{ "%.4f"|format(lr_mae) }}</td>
          <td class="loss">{{ "%.4f"|format(lr_rmse) }}</td>
          <td>{{ "%.4f"|format(lr_train_r2) }}</td>
          <td style="color:var(--accent2)">{{ lr_fit }}</td>
        </tr>
        <tr>
          <td>Random Forest</td>
          <td class="win">{{ "%.4f"|format(rf_r2) }}</td>
          <td class="win">{{ "%.4f"|format(rf_mae) }}</td>
          <td class="win">{{ "%.4f"|format(rf_rmse) }}</td>
          <td>{{ "%.4f"|format(rf_train_r2) }}</td>
          <td style="color:var(--accent)">{{ rf_fit }}</td>
        </tr>
      </tbody>
    </table>
  </div>

</main>

<script>
function runPrediction(){
  const btn = document.getElementById('predictBtn');
  btn.disabled = true;
  document.getElementById('statusTxt').textContent = 'Calling model…';

  const payload = {
    hour    : document.getElementById('hour').value,
    day     : document.getElementById('day').value,
    month   : document.getElementById('month').value,
    'Temperature(K)' : document.getElementById('temp').value,
    Rain_mm : document.getElementById('rain').value  || 0,
    Snow_mm : document.getElementById('snow').value  || 0,
    Cloud_Coverage_Pct : document.getElementById('clouds').value,
    Weather_Category   : document.getElementById('weather').value,
    holiday : document.getElementById('holiday').value
  };

  fetch('/predict', {
    method  : 'POST',
    headers : {'Content-Type':'application/json'},
    body    : JSON.stringify(payload)
  })
  .then(r => r.json())
  .then(data => {
    if(data.error){ alert('Error: '+data.error); return; }

    const vol  = Math.round(data.predicted_volume);
    const logv = data.log_prediction.toFixed(4);

    document.getElementById('metricTV').textContent   = vol.toLocaleString();
    document.getElementById('metricSub').textContent  = `log1p value: ${logv}`;

    let cong='LOW', congSub='Light traffic', congColor='var(--accent)';
    if(vol > 5000){ cong='HIGH';     congSub='Heavy congestion';  congColor='var(--accent2)'; }
    else if(vol > 2500){ cong='MODERATE'; congSub='Moderate flow'; congColor='#f6c90e'; }
    document.getElementById('metricCong').textContent    = cong;
    document.getElementById('metricCong').style.color    = congColor;
    document.getElementById('metricCongSub').textContent = congSub;

    const flags = [];
    const hour = parseInt(payload.hour), day = parseInt(payload.day);
    if([7,8,9,16,17,18].includes(hour) && day<5) flags.push('⚡ Rush Hour');
    if(day>=5) flags.push('🏖 Weekend');
    if(payload.holiday !== 'None') flags.push('🎉 Holiday');
    if(parseFloat(payload.Rain_mm)>0 || parseFloat(payload.Snow_mm)>0) flags.push('🌧 Precipitation');
    document.getElementById('metricFlags').textContent = flags.length ? flags.join('\n') : '— No special flags';

    ['card0','card1','card2'].forEach((id,i)=>{
      const el=document.getElementById(id);
      el.classList.remove('visible');
      setTimeout(()=>el.classList.add('visible'), i*90);
    });

    const dayNames=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'];
    const monthNames=['','January','February','March','April','May','June','July','August','September','October','November','December'];
    document.getElementById('insightBox').innerHTML=`
      <strong>Model Prediction:</strong> On <strong>${dayNames[day]}</strong>
      in <strong>${monthNames[parseInt(payload.month)]}</strong>
      at <strong>${String(hour).padStart(2,'0')}:00</strong>
      with <strong>${payload.Weather_Category}</strong> weather —
      your trained Random Forest predicts
      <strong style="color:var(--accent)">${vol.toLocaleString()} vehicles/hr</strong>
      (log1p = ${logv}).
      ${flags.length ? ' Flags: '+flags.join(', ')+'.' : ''}
    `;

    document.getElementById('statusTxt').textContent = 'Predicted at '+new Date().toLocaleTimeString();
    btn.disabled = false;
  })
  .catch(err=>{
    alert('Fetch error: '+err);
    btn.disabled = false;
  });
}
</script>
</body>
</html>
"""


# ============================================================
# SECTION 17 — FLASK APP
# ============================================================
app = Flask(__name__)

# Global variables (populated once on startup)
MODEL_RF      = None
MODEL_LR      = None
X_COLUMNS     = None
CHARTS        = None
METRICS       = {}

@app.route('/')
def index():
    m = METRICS
    lr_gap = m['lr']['train_r2'] - m['lr']['r2']
    rf_gap = m['rf']['train_r2'] - m['rf']['r2']

    lr_fit = 'Likely Underfitting' if m['lr']['train_r2'] < 0.5 else \
             ('Overfitting' if lr_gap > 0.1 else 'Good Fit')
    rf_fit = 'Likely Underfitting' if m['rf']['train_r2'] < 0.5 else \
             ('Overfitting' if rf_gap > 0.1 else 'Good Fit')

    return render_template_string(
        HTML_TEMPLATE,
        charts      = CHARTS,
        rf_r2       = m['rf']['r2'],
        rf_mae      = m['rf']['mae'],
        rf_rmse     = m['rf']['rmse'],
        rf_train_r2 = m['rf']['train_r2'],
        rf_fit      = rf_fit,
        lr_r2       = m['lr']['r2'],
        lr_mae      = m['lr']['mae'],
        lr_rmse     = m['lr']['rmse'],
        lr_train_r2 = m['lr']['train_r2'],
        lr_fit      = lr_fit,
    )


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data       = request.get_json()
        raw_vol    = predict_single(MODEL_RF, X_COLUMNS, data)
        log_pred   = float(np.log1p(raw_vol))
        return jsonify({
            'predicted_volume': raw_vol,
            'log_prediction'  : log_pred
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


# ============================================================
# SECTION 18 — MAIN: TRAIN MODEL THEN LAUNCH FLASK
# ============================================================
if __name__ == '__main__':

    print("\n" + "="*60)
    print("  METRO TRAFFIC INTELLIGENCE — STARTUP")
    print("="*60)

    # --- Load & prepare data ---
    df = load_and_clean(CSV_PATH)
    df = engineer_features(df)
    df = apply_log_transform(df)
    df.to_csv("cleaned_traffic_data.csv", index=False)
    print("[DATA] Saved cleaned_traffic_data.csv")

    X, y, X_train, X_test, y_train, y_test, df_model = prepare_model_data(df)

    # --- Train models ---
    lr,      y_pred_lr, lr_metrics = train_linear_regression(X_train, X_test, y_train, y_test)
    best_rf, y_pred_rf, rf_metrics = train_random_forest(X_train, X_test, y_train, y_test)

    # --- Analysis ---
    feature_importance, f_df = compute_feature_importance(best_rf, X_train, y_train, X)
    cv_lr, cv_rf             = cross_validate_models(lr, best_rf, X, y)
    fit_status               = diagnose_overfitting(lr_metrics, rf_metrics)
    baseline                 = baseline_vs_engineered(df_model, best_rf, X, y, y_test, y_pred_rf)

    # --- Store globals for Flask ---
    MODEL_RF   = best_rf
    MODEL_LR   = lr
    X_COLUMNS  = list(X.columns)
    METRICS    = {'lr': lr_metrics, 'rf': rf_metrics}

    # --- Generate all charts ---
    print("\n[CHARTS] Generating visualizations…")
    CHARTS = generate_charts(
        df, feature_importance, lr_metrics, rf_metrics,
        cv_lr, cv_rf, X, y_test, y_pred_lr, y_pred_rf, baseline
    )
    print("[CHARTS] Done.\n")

    print("="*60)
    print(f"  SERVER RUNNING → http://127.0.0.1:{PORT}")
    print("="*60 + "\n")

    app.run(debug=DEBUG, port=PORT, use_reloader=False)