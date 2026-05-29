import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import lightgbm as lgb
import optuna
from sklearn.ensemble import BaggingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Setup Folders
output_dir = 'multivariate_ml/4_lightgbm_output'
os.makedirs(output_dir, exist_ok=True)

# 2. Helper Functions
def load_and_preprocess(filepath):
    """Assumes Col 0 is Date, Col 1 is Target (Unemployment), Cols 2+ are Exogenous."""
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df.iloc[:, 0])
    df.set_index('Date', inplace=True)
    # Drop the duplicate date column if it exists in the data
    if df.columns[0].lower() == 'date':
        df = df.drop(df.columns[0], axis=1)
    return df

def create_multivariate_lags(df, target_col_idx=0, lags=4):
    """
    Creates lagged features for ALL columns.
    Lags=4 is standard for quarterly data (represents 1 full year of history).
    """
    df_lagged = pd.DataFrame(index=df.index)
    
    # Create lags for every column
    for col in df.columns:
        for i in range(1, lags + 1):
            df_lagged[f'{col}_lag_{i}'] = df[col].shift(i)
            
    # Add the current target back in as the value we want to predict
    target_col_name = df.columns[target_col_idx]
    df_lagged['target'] = df[target_col_name]
    
    # Track the lag_1 of the target for directional classification metrics
    df_lagged['target_lag_1'] = df[target_col_name].shift(1)
    
    return df_lagged.dropna()

def calculate_mase(y_true, y_pred, y_train_target):
    n = len(y_train_target)
    d = np.abs(np.diff(y_train_target)).sum() / (n - 1)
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

# Using 4 lags because data is quarterly
df_lagged = create_multivariate_lags(data, target_col_idx=0, lags=4)

train = df_lagged[df_lagged.index < '2024-01-01']
test = df_lagged[df_lagged.index >= '2024-01-01']

# Separate features (X) and target (y). Also keep track of target_lag_1.
X_train = train.drop(['target', 'target_lag_1'], axis=1)
y_train = train['target']
X_train_prev_actual = train['target_lag_1']

X_test = test.drop(['target', 'target_lag_1'], axis=1)
y_test = test['target']
X_test_prev_actual = test['target_lag_1']

# --- OPTUNA HYPERPARAMETER TUNING ---
def objective(trial):
    param = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.1, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 10, 100),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 30),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'random_state': 42,
        'verbose': -1  # Suppresses LightGBM warnings
    }
    
    model = lgb.LGBMRegressor(**param)
    tscv = TimeSeriesSplit(n_splits=5)
    mse_scores = []
    
    # Use .values to avoid pandas index alignment issues during cross-validation
    X_train_vals = X_train.values
    y_train_vals = y_train.values
    
    for train_idx, val_idx in tscv.split(X_train_vals):
        X_tr, X_val = X_train_vals[train_idx], X_train_vals[val_idx]
        y_tr, y_val = y_train_vals[train_idx], y_train_vals[val_idx]
        
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)
        mse_scores.append(mean_squared_error(y_val, preds))
        
    return np.mean(mse_scores)

print("Starting Optuna optimization for Multivariate LightGBM...")
study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=30)

print(f"Optuna found best params: {study.best_params}")

# Train the best LightGBM model found by Optuna
best_lgb = lgb.LGBMRegressor(**study.best_params, random_state=42, verbose=-1)

# --- BOOTSTRAPPING (BAGGING) IMPLEMENTATION ---
print("Training Bootstrapped LightGBM ensemble...")
bootstrapped_lgb = BaggingRegressor(
    estimator=best_lgb,
    n_estimators=100,  # 100 LightGBM models
    max_samples=0.8,   # Each model sees 80% of the data
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)

bootstrapped_lgb.fit(X_train, y_train)
y_pred = bootstrapped_lgb.predict(X_test)

# 4. Metric Calculations
# Regression DataFrame
mape_val = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
reg_results = pd.DataFrame({
    'RMSE': [np.sqrt(mean_squared_error(y_test, y_pred))],
    'MAE': [mean_absolute_error(y_test, y_pred)],
    'MAPE': [mape_val],
    'MASE': [calculate_mase(y_test.values, y_pred, y_train.values)]
}, index=['Multi_LightGBM_Boot'])

save_table_as_png(reg_results, 'multivariate_regression_metrics_lightgbm.png')

# 5. Visualizations

# Feature Importance Plot
plt.figure(figsize=(10, 8))
# Average the feature importances across all the bootstrapped LightGBM models
importances = np.mean([tree.feature_importances_ for tree in bootstrapped_lgb.estimators_], axis=0)
indices = np.argsort(importances)[-15:] # Top 15
plt.title('Top 15 Feature Importances (Multivariate Lags)')
plt.barh(range(len(indices)), importances[indices], color='#d62728', align='center')
plt.yticks(range(len(indices)), [X_train.columns[i] for i in indices])
plt.xlabel('Relative Importance')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.savefig(os.path.join(output_dir, 'feature_importance_lightgbm.png'), bbox_inches='tight')
plt.close()

# Forecast Plot
plt.figure(figsize=(14, 7))
plt.plot(y_train.index, y_train.values, label='Train Data (Actual)', color='black', alpha=0.3)
plt.plot(y_test.index, y_test.values, label='Test Data (Actual)', color='black', linewidth=2)
plt.plot(y_test.index, y_pred, label='Multivariate Bootstrapped LightGBM', color='darkorange', linewidth=2)
plt.title('Unemployment Rate: Historical Data & Multivariate Bootstrapped LightGBM')
plt.legend()
plt.grid(True, alpha=0.2)
plt.savefig(os.path.join(output_dir, 'forecast_plot_lightgbm.png'), bbox_inches='tight', pad_inches=0.5)
plt.close()

print(f"All Multivariate Bootstrapped LightGBM outputs saved in: {output_dir}")
