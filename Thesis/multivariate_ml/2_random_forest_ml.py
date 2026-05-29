import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import optuna
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Setup Folders
output_dir = 'multivariate_ml/2_random_forest_output'
os.makedirs(output_dir, exist_ok=True)

# 2. Helper Functions
def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)
    # Parse YYYY-Qx format explicitly
    df['Date'] = pd.PeriodIndex(df.iloc[:, 0], freq='Q').to_timestamp()
    df.set_index('Date', inplace=True)
    if df.columns[0].lower() == 'date':
        df = df.drop(df.columns[0], axis=1)
    return df

def create_multivariate_lags(df, lags=4):
    df_lagged = pd.DataFrame(index=df.index)
    for col in df.columns:
        for i in range(1, lags + 1):
            df_lagged[f'{col}_lag_{i}'] = df[col].shift(i)
    # Target is column 0 (Unemployment)
    df_lagged['target'] = df.iloc[:, 0]
    # Keep track of previous quarter for directional metrics
    df_lagged['target_lag_1'] = df.iloc[:, 0].shift(1)
    return df_lagged.dropna()

def mean_absolute_scaled_error(y_true, y_pred, y_train):
    n = len(y_train)
    d = np.abs(np.diff(y_train)).sum() / (n - 1)
    return np.abs(y_true - y_pred).mean() / d

def save_table_as_png(df, filename):
    df_formatted = df.copy()
    for col in df_formatted.columns:
        df_formatted[col] = df_formatted[col].apply(
            lambda x: f"{x:.4f}" if isinstance(x, (int, float, np.float64, np.float32)) else x
        )
    df_plot = df_formatted.reset_index().rename(columns={'index': 'Model'})
    fig, ax = plt.subplots(figsize=(14, 3)) 
    ax.axis('off')
    table = ax.table(cellText=df_plot.values, colLabels=df_plot.columns, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2.8) 
    header_color = '#e6f2ff' 
    for (row, col), cell in table.get_celld().items():
        if row == 0: 
            cell.set_facecolor(header_color); cell.set_text_props(weight='bold')
        else:
            cell.set_facecolor('white')
    plt.savefig(os.path.join(output_dir, filename), bbox_inches='tight', pad_inches=1, dpi=300, facecolor='white')
    plt.close()

# 3. Main Logic
path = 'data/Multivariate_data.csv'
data = load_and_preprocess(path)

df_lagged = create_multivariate_lags(data, lags=4)

train = df_lagged[df_lagged.index < '2024-01-01']
test = df_lagged[df_lagged.index >= '2024-01-01']

X_train = train.drop(['target', 'target_lag_1'], axis=1)
y_train = train['target']
X_train_prev_actual = train['target_lag_1']

X_test = test.drop(['target', 'target_lag_1'], axis=1)
y_test = test['target']
X_test_prev_actual = test['target_lag_1']

# --- OPTUNA HYPERPARAMETER TUNING ---
def objective(trial):
    n_estimators = trial.suggest_int('n_estimators', 50, 300)
    max_depth = trial.suggest_categorical('max_depth', [None, 5, 10, 15])
    min_samples_split = trial.suggest_int('min_samples_split', 2, 10)
    
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=42
    )
    
    tscv = TimeSeriesSplit(n_splits=5)
    mse_scores = []
    X_train_vals, y_train_vals = X_train.values, y_train.values
    
    for train_idx, val_idx in tscv.split(X_train_vals):
        model.fit(X_train_vals[train_idx], y_train_vals[train_idx])
        preds = model.predict(X_train_vals[val_idx])
        mse_scores.append(mean_squared_error(y_train_vals[val_idx], preds))
        
    return np.mean(mse_scores)

print("Starting Optuna optimization for Multivariate Random Forest...")
study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=30)

print(f"Optuna found best params: {study.best_params}")

best_rf = RandomForestRegressor(**study.best_params, random_state=42)
best_rf.fit(X_train, y_train)
y_pred = best_rf.predict(X_test)

# 4. Metric Calculations
# Regression DataFrame
mape_val = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
reg_results = pd.DataFrame({
    'RMSE': [np.sqrt(mean_squared_error(y_test, y_pred))],
    'MAE': [mean_absolute_error(y_test, y_pred)],
    'MAPE': [mape_val],
    'MASE': [mean_absolute_scaled_error(y_test.values, y_pred, y_train.values)]
}, index=['RandomForest'])

save_table_as_png(reg_results, 'multivariate_regression_metrics_rf.png')

# 5. Visualizations

# Feature Importance Plot
plt.figure(figsize=(10, 8))
importances = best_rf.feature_importances_
indices = np.argsort(importances)[-15:] # Top 15
plt.title('Top 15 Feature Importances (Multivariate Lags)')
plt.barh(range(len(indices)), importances[indices], color='#ff7f0e', align='center')
plt.yticks(range(len(indices)), [X_train.columns[i] for i in indices])
plt.xlabel('Relative Importance')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.savefig(os.path.join(output_dir, 'feature_importance_rf.png'), bbox_inches='tight')
plt.close()

# Forecast Plot
plt.figure(figsize=(14, 7))
plt.plot(y_train.index, y_train.values, label='Train Data (Actual)', color='black', alpha=0.3)
plt.plot(y_test.index, y_test.values, label='Test Data (Actual)', color='black', linewidth=2)
plt.plot(y_test.index, y_pred, label='Random Forest', color='#d62728', linewidth=2)
plt.title('Unemployment Rate: Historical Data & Multivariate Random Forest')
plt.legend()
plt.grid(True, alpha=0.2)
plt.savefig(os.path.join(output_dir, 'forecast_plot_rf.png'), bbox_inches='tight', pad_inches=0.5)
plt.close()

print(f"All Multivariate Random Forest outputs saved in: {output_dir}")
