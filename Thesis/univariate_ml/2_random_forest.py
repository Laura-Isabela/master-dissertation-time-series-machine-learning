import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
import optuna

# 1. Setup Folders
output_dir = 'univariate_ml/2_random_forest_output'
os.makedirs(output_dir, exist_ok=True)

# 2. Helper Functions
def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df.iloc[:, 0])
    df.set_index('Date', inplace=True)
    series = df.iloc[:, 0]
    return series

def create_lags(data, lags=12):
    df = pd.DataFrame(data)
    columns = [df.shift(i) for i in range(1, lags + 1)]
    columns.append(df)
    df = pd.concat(columns, axis=1)
    df.columns = [f'lag_{i}' for i in range(1, lags + 1)] + ['target']
    df.dropna(inplace=True)
    return df

def calculate_mase(y_true, y_pred, y_train):
    n = len(y_train)
    d = np.abs(np.diff(y_train)).sum() / (n - 1)
    errors = np.abs(y_true - y_pred)
    return errors.mean() / d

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
            cell.set_facecolor(header_color)
            cell.set_text_props(weight='bold')
        else:
            cell.set_facecolor('white')
    plt.savefig(os.path.join(output_dir, filename), bbox_inches='tight', pad_inches=1, dpi=300, facecolor='white')
    plt.close()

# 3. Main Logic
path = 'data/Unemployment_Rate.csv'
data = load_and_preprocess(path)
df_lagged = create_lags(data, lags=12)

train = df_lagged[df_lagged.index < '2024-01-01']
test = df_lagged[df_lagged.index >= '2024-01-01']

X_train, y_train = train.drop('target', axis=1), train['target']
X_test, y_test = test.drop('target', axis=1), test['target']

# Note: Random Forest does NOT require scaling, so we skip StandardScaler

# 4. Hyperparameter Tuning for Random Forest using Optuna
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
    
    # We use .values for y_train to avoid index alignment issues during CV
    y_train_vals = y_train.values
    X_train_vals = X_train.values
    
    for train_idx, val_idx in tscv.split(X_train_vals):
        X_tr, X_val = X_train_vals[train_idx], X_train_vals[val_idx]
        y_tr, y_val = y_train_vals[train_idx], y_train_vals[val_idx]
        
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)
        mse = mean_squared_error(y_val, preds)
        mse_scores.append(mse)
        
    return np.mean(mse_scores)

print("Starting Optuna optimization for Random Forest...")
study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=30)

print(f"Optuna found best params: {study.best_params}")

best_rf = RandomForestRegressor(**study.best_params, random_state=42)
best_rf.fit(X_train, y_train)
y_pred = best_rf.predict(X_test)

# 5. Metric Calculations
# Regression Results
mape_val = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
reg_results = pd.DataFrame({
    'RMSE': [np.sqrt(mean_squared_error(y_test, y_pred))],
    'MAE': [mean_absolute_error(y_test, y_pred)],
    'MAPE': [mape_val],
    'MASE': [calculate_mase(y_test.values, y_pred, y_train.values)]
}, index=['RandomForest'])

save_table_as_png(reg_results, 'regression_metrics_rf.png')

# 6. Visualizations

# NEW: Feature Importance Plot
plt.figure(figsize=(10, 6))
importances = best_rf.feature_importances_
indices = np.argsort(importances)
plt.title('Feature Importances (Lags)')
plt.barh(range(len(indices)), importances[indices], color='#1f77b4', align='center')
plt.yticks(range(len(indices)), [X_train.columns[i] for i in indices])
plt.xlabel('Relative Importance')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.savefig(os.path.join(output_dir, 'feature_importance_rf.png'), bbox_inches='tight')
plt.close()

# Forecast Plot
plt.figure(figsize=(14, 7))
plt.plot(y_train.index, y_train.values, label='Train Data (Actual)', color='black', alpha=0.3)
plt.plot(y_test.index, y_test.values, label='Test Data (Actual)', color='black', linewidth=2)
plt.plot(y_test.index, y_pred, label='Random Forest Forecast', color='#d62728', linewidth=2)
plt.title('Unemployment Rate: Historical Data & Random Forest Forecast')
plt.legend()
plt.grid(True, alpha=0.2)
plt.savefig(os.path.join(output_dir, 'forecast_plot_rf.png'), bbox_inches='tight', pad_inches=0.5)
plt.close()

print(f"All Random Forest outputs saved in: {output_dir}")