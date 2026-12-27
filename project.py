# -*- coding: utf-8 -*-
"""
Created on Mon May  4 22:46:54 2026

@author: n tech
"""

# -*- coding: utf-8 -*-
"""
Created on Sun Apr 19 21:19:56 2026
@author: Nimra
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ===================== LOAD DATA =====================
df = pd.read_csv("G:/Project AI/Metro_Interstate_Traffic_Volume_train.csv")

# ===================== DATA CLEANING =====================
df['holiday'] = df['holiday'].fillna('None')
df = df.dropna()
df = df.drop_duplicates()
df = df.drop(columns=['Unnamed: 0'])

df['date_time'] = pd.to_datetime(df['date_time'], errors='coerce')
df = df.dropna(subset=['date_time'])

# Rename columns
df = df.rename(columns={
    'temp': 'Temperature(K)',
    'rain_1h': 'Rain_mm',
    'snow_1h': 'Snow_mm',
    'clouds_all': 'Cloud_Coverage_Pct',
    'weather_main': 'Weather_Category',
    'traffic_volume': 'Traffic_Volume'
})

# ===================== FEATURE EXTRACTION =====================
df['hour'] = df['date_time'].dt.hour
df['day'] = df['date_time'].dt.dayofweek
df['month'] = df['date_time'].dt.month

day_map = {0:'Mon',1:'Tue',2:'Wed',3:'Thu',4:'Fri',5:'Sat',6:'Sun'}
df['Day_Name'] = df['day'].map(day_map)

# ===================== FEATURE ENGINEERING =====================
df['is_rush_hour'] = df['hour'].apply(lambda x: 1 if x in [7,8,9,16,17,18] else 0)
df['is_weekend'] = df['day'].apply(lambda x: 1 if x >= 5 else 0)

# ===================== LOG TRANSFORMATION =====================
df['Traffic_Volume'] = np.log1p(df['Traffic_Volume'])
print("\nApplied log1p transformation to reduce skewness.")

# ===================== SAVE CLEANED DATA =====================
df.to_csv("cleaned_traffic_data.csv", index=False)
df.describe()
print(df.columns)
print(df)
# ===================== EDA =====================
sns.set_theme(style="whitegrid")

plt.figure(figsize=(10,5))
hourly_avg = df.groupby('hour')['Traffic_Volume'].mean()
sns.lineplot(x=hourly_avg.index, y=hourly_avg.values, marker='o')
plt.title("Average Traffic Volume by Hour")
plt.show()

plt.figure(figsize=(10,5))
day_order = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
sns.barplot(data=df, x='Day_Name', y='Traffic_Volume', order=day_order, hue='Day_Name', legend=False)
plt.title("Traffic by Day")
plt.show()

plt.figure(figsize=(10,5))
df_temp = df[df['Temperature(K)'] > 240]
plt.scatter(df_temp['Temperature(K)'], df_temp['Traffic_Volume'], alpha=0.1)
plt.title("Traffic vs Temperature")
plt.show()

plt.figure()
df.groupby('month')['Traffic_Volume'].mean().plot()
plt.title("Traffic by Month")
plt.show()

plt.figure(figsize=(10,8))
sns.heatmap(df.select_dtypes(include=['number']).corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

# ===================== MODEL PREPARATION =====================
from sklearn.model_selection import train_test_split

df_model = df.copy()
df_model = df_model.drop(columns=['date_time', 'Day_Name'])
df_model = pd.get_dummies(df_model, drop_first=True)

X = df_model.drop('Traffic_Volume', axis=1)
y = df_model['Traffic_Volume']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===================== LINEAR REGRESSION =====================
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print("\nLinear Regression R2:", r2_score(y_test, y_pred_lr))

# ===================== RANDOM FOREST =====================
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

rf = RandomForestRegressor(random_state=42)

param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5]
}

grid = GridSearchCV(rf, param_grid, cv=3, scoring='r2', n_jobs=-1)
grid.fit(X_train, y_train)

best_rf = grid.best_estimator_
y_pred_rf = best_rf.predict(X_test)

print("\nRandom Forest R2:", r2_score(y_test, y_pred_rf))

# ===================== MODEL COMPARISON =====================
models = ['Linear Regression', 'Random Forest']
scores = [r2_score(y_test, y_pred_lr), r2_score(y_test, y_pred_rf)]

plt.figure()
sns.barplot(x=models, y=scores)
plt.title("Model Performance Comparison")
plt.ylim(0, 1)
plt.show()

# ===================== R2 IMPROVEMENT =====================
diff = scores[1] - scores[0]

print("\n===== R2 IMPROVEMENT ANALYSIS =====")
print("Improvement (RF - LR):", diff)

if diff > 0.1:
    print("Random Forest significantly outperforms Linear Regression.")
else:
    print("Both models perform similarly.")

# ===================== FEATURE IMPORTANCE =====================
feature_importance = pd.Series(best_rf.feature_importances_, index=X.columns).sort_values(ascending=False)

print("\nTop Features:\n", feature_importance.head(10))

plt.figure()
feature_importance.head(10).plot(kind='barh')
plt.title("Feature Importance")
plt.gca().invert_yaxis()
plt.show()

print("\n===== FEATURE INSIGHT =====")
print("Most Important Feature:", feature_importance.index[0])
print("Traffic is mainly influenced by time-based patterns like rush hours and hourly variation.")

# ===================== FEATURE SCORE =====================
from sklearn.feature_selection import f_regression

f_scores, p_values = f_regression(X_train, y_train)

feature_scores = pd.DataFrame({
    'Feature': X.columns,
    'F-Score': f_scores,
    'p-value': p_values
}).sort_values(by='F-Score', ascending=False)

print("\nFeature Scores:\n", feature_scores.head(10))

# ===================== ERROR ANALYSIS =====================
errors = y_test - y_pred_rf

print("\nError Mean:", np.mean(errors))
print("Error Std:", np.std(errors))

plt.figure()
plt.hist(errors, bins=50)
plt.title("Error Distribution")
plt.show()

plt.figure()
plt.scatter(y_pred_rf, errors, alpha=0.3)
plt.axhline(0, color='red')
plt.title("Residual Plot")
plt.show()

# ===================== ACTUAL VS PREDICTED =====================
plt.figure()
plt.scatter(y_test, y_pred_rf, alpha=0.3)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], color='red')
plt.title("Actual vs Predicted")
plt.show()

# ===================== STATISTICAL INSIGHTS =====================
print("\n===== STATISTICAL INSIGHTS =====")

corr = df.select_dtypes(include=['number']).corr()['Traffic_Volume'].sort_values(ascending=False)

print("\nCorrelation with Target:\n", corr)

print("\nMost Influential Feature:", corr.index[1])


# ===================== MAE & MSE (BOTH MODELS) =====================
print("\n===== MAE & MSE METRICS =====")

mae_lr = mean_absolute_error(y_test, y_pred_lr)
mse_lr = mean_squared_error(y_test, y_pred_lr)
mae_rf = mean_absolute_error(y_test, y_pred_rf)
mse_rf = mean_squared_error(y_test, y_pred_rf)

print(f"Linear Regression  -> MAE: {mae_lr:.4f} | MSE: {mse_lr:.4f} | RMSE: {np.sqrt(mse_lr):.4f}")
print(f"Random Forest      -> MAE: {mae_rf:.4f} | MSE: {mse_rf:.4f} | RMSE: {np.sqrt(mse_rf):.4f}")

metrics_df = pd.DataFrame({
    'Model': ['Linear Regression', 'Random Forest'],
    'MAE':   [mae_lr, mae_rf],
    'MSE':   [mse_lr, mse_rf],
    'RMSE':  [np.sqrt(mse_lr), np.sqrt(mse_rf)],
    'R2':    [r2_score(y_test, y_pred_lr), r2_score(y_test, y_pred_rf)]
})
print("\nFull Metrics Table:\n", metrics_df.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, metric in zip(axes, ['MAE', 'MSE', 'RMSE']):
    ax.bar(['LR', 'RF'], metrics_df[metric], color=['steelblue', 'coral'])
    ax.set_title(metric)
    ax.set_ylim(0, metrics_df[metric].max() * 1.2)
plt.suptitle("MAE / MSE / RMSE Comparison")
plt.tight_layout()
plt.show()


# ===================== OVERFITTING DIAGNOSIS =====================
print("\n===== OVERFITTING / UNDERFITTING DIAGNOSIS =====")

train_r2_lr = r2_score(y_train, lr.predict(X_train))
test_r2_lr  = r2_score(y_test,  y_pred_lr)
train_r2_rf = r2_score(y_train, best_rf.predict(X_train))
test_r2_rf  = r2_score(y_test,  y_pred_rf)

print(f"Linear Regression  -> Train R2: {train_r2_lr:.4f} | Test R2: {test_r2_lr:.4f} | Gap: {train_r2_lr - test_r2_lr:.4f}")
print(f"Random Forest      -> Train R2: {train_r2_rf:.4f} | Test R2: {test_r2_rf:.4f} | Gap: {train_r2_rf - test_r2_rf:.4f}")

for name, tr, te in [('Linear Regression', train_r2_lr, test_r2_lr),
                     ('Random Forest',      train_r2_rf, test_r2_rf)]:
    gap = tr - te
    if gap > 0.1:
        print(f"  {name}: likely OVERFITTING (gap = {gap:.4f})")
    elif tr < 0.5:
        print(f"  {name}: likely UNDERFITTING (train R2 too low)")
    else:
        print(f"  {name}: good fit (gap = {gap:.4f})")

fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(2)
width = 0.35
ax.bar(x - width/2, [train_r2_lr, train_r2_rf], width, label='Train R2', color='steelblue')
ax.bar(x + width/2, [test_r2_lr,  test_r2_rf],  width, label='Test R2',  color='coral')
ax.set_xticks(x)
ax.set_xticklabels(['Linear Regression', 'Random Forest'])
ax.set_ylim(0, 1)
ax.set_title("Train vs Test R² (Overfitting Check)")
ax.legend()
plt.tight_layout()
plt.show()


# ===================== KFOLD CROSS-VALIDATION =====================
print("\n===== K-FOLD CROSS-VALIDATION (k=5) =====")

from sklearn.model_selection import KFold, cross_val_score

kf = KFold(n_splits=5, shuffle=True, random_state=42)

cv_scores_lr = cross_val_score(lr,      X, y, cv=kf, scoring='r2')
cv_scores_rf = cross_val_score(best_rf, X, y, cv=kf, scoring='r2')

print(f"Linear Regression  -> CV R2 per fold: {np.round(cv_scores_lr, 4)} | Mean: {cv_scores_lr.mean():.4f} | Std: {cv_scores_lr.std():.4f}")
print(f"Random Forest      -> CV R2 per fold: {np.round(cv_scores_rf, 4)} | Mean: {cv_scores_rf.mean():.4f} | Std: {cv_scores_rf.std():.4f}")

plt.figure(figsize=(8, 4))
plt.plot(range(1, 6), cv_scores_lr, marker='o', label='Linear Regression')
plt.plot(range(1, 6), cv_scores_rf, marker='s', label='Random Forest')
plt.axhline(cv_scores_lr.mean(), linestyle='--', color='steelblue', alpha=0.5, label=f'LR Mean = {cv_scores_lr.mean():.3f}')
plt.axhline(cv_scores_rf.mean(), linestyle='--', color='coral',     alpha=0.5, label=f'RF Mean = {cv_scores_rf.mean():.3f}')
plt.xlabel("Fold")
plt.ylabel("R² Score")
plt.title("K-Fold Cross-Validation (k=5)")
plt.legend()
plt.tight_layout()
plt.show()



