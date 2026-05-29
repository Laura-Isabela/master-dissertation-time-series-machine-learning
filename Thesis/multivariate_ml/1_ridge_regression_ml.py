import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import optuna
from sklearn.linear_model import Ridge
from sklearn.ensemble import BaggingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

# 1. Setup Folders
output_dir = 'multivariate_ml/1_ridge_output'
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

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
tscv = TimeSeriesSplit(n_splits=5)

# --- OPTUNA HYPERPARAMETER TUNING ---
def objective(trial):
    alpha = trial.suggest_float('alpha', 1e-4, 1e4, log=True)
    model = Ridge(alpha=alpha, random_state=42)
    
    mse_scores = []
    y_train_vals = y_train.values
    
    for train_idx, val_idx in tscv.split(X_train_scaled):
        model.fit(X_train_scaled[train_idx], y_train_vals[train_idx])
        preds = model.predict(X_train_scaled[val_idx])
        mse_scores.append(mean_squared_error(y_train_vals[val_idx], preds))
        
    return np.mean(mse_scores)

print("Starting Optuna optimization for Multivariate Ridge...")
study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=30)
best_alpha = study.best_params['alpha']
print(f"Optuna found best alpha: {best_alpha}")

# --- BOOTSTRAPPING (BAGGING) IMPLEMENTATION ---
bootstrapped_ridge = BaggingRegressor(
    estimator=Ridge(alpha=best_alpha, random_state=42),
    n_estimators=100,
    max_samples=0.8,
    bootstrap=True,
    random_state=42,
    n_jobs=-1
).fit(X_train_scaled, y_train)

y_pred = bootstrapped_ridge.predict(X_test_scaled)

# 4. Metric Calculations
# Regression DataFrame
mape_val = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
reg_results = pd.DataFrame({
    'RMSE': [np.sqrt(mean_squared_error(y_test, y_pred))],
    'MAE': [mean_absolute_error(y_test, y_pred)],
    'MAPE': [mape_val],
    'MASE': [mean_absolute_scaled_error(y_test.values, y_pred, y_train.values)]
}, index=['Multi_Ridge_Boot'])

save_table_as_png(reg_results, 'multivariate_regression_metrics_ridge.png')

# # --- AUTOCORRELATION & ARCH TESTS ---
# Compute residuals across the ENTIRE dataset to have enough observations for high lags
y_all = pd.concat([y_train, y_test])
X_all_scaled = np.vstack([X_train_scaled, X_test_scaled])
all_preds = bootstrapped_ridge.predict(X_all_scaled)
residuals = y_all - all_preds

# Test at the explicitly requested lags
lags = [12, 24, 36, 48]
test_results = []

for lag in lags:
    if len(residuals) > lag:
        # 1. Ljung-Box Test
        lb_res = acorr_ljungbox(residuals, lags=[lag], return_df=True)
        lb_p = lb_res['lb_pvalue'].values[0]
        # If p-value < 0.05, we reject the null hypothesis (meaning there IS autocorrelation)
        autocorr_present = "Yes" if lb_p < 0.05 else "No"
        
        # 2. Engle's ARCH LM Test
        _, lm_p, _, _ = het_arch(residuals, nlags=lag)
        # If p-value < 0.05, we reject the null hypothesis (meaning there ARE ARCH effects)
        arch_present = "Yes" if lm_p < 0.05 else "No"
    else:
        lb_p, autocorr_present, lm_p, arch_present = np.nan, np.nan, np.nan, np.nan
        
    test_results.append({
        'Lag': lag,
        'Autocorr p-val': lb_p,
        'Autocorr?': autocorr_present,
        'ARCH p-val': lm_p,
        'ARCH effects?': arch_present
    })

# Convert to DataFrame and save as PNG
diagnostic_results = pd.DataFrame(test_results).set_index('Lag')
save_table_as_png(diagnostic_results, 'ridge_autocorr_arch_diagnostics.png')


# 5. Visualizations

# Feature Importance Plot
plt.figure(figsize=(10, 8))
# Average the absolute coefficients across all bootstrapped models
importances = np.mean([np.abs(est.coef_) for est in bootstrapped_ridge.estimators_], axis=0)
if np.sum(importances) > 0:
    importances = importances / np.sum(importances) # Normalize
indices = np.argsort(importances)[-15:] # Top 15
plt.title('Top 15 Feature Importances (Averaged Absolute Coefficients)')
plt.barh(range(len(indices)), importances[indices], color='#1f77b4', align='center')
plt.yticks(range(len(indices)), [X_train.columns[i] for i in indices])
plt.xlabel('Relative Importance')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.savefig(os.path.join(output_dir, 'feature_importance_ridge.png'), bbox_inches='tight')
plt.close()

plt.figure(figsize=(14, 7))
plt.plot(y_train.index, y_train.values, label='Train Data (Actual)', color='black', alpha=0.3)
plt.plot(y_test.index, y_test.values, label='Test Data (Actual)', color='black', linewidth=2)
plt.plot(y_test.index, y_pred, label='Multivariate Bootstrapped Ridge', color='#1f77b4', linewidth=2)
plt.title('Unemployment Rate: Historical Data & Multivariate Ridge Forecast')
plt.xlabel('Date')
plt.ylabel('Unemployment Rate (%)')
plt.legend(loc='upper left')
plt.grid(True, alpha=0.2)
plt.savefig(os.path.join(output_dir, 'forecast_plot_ridge.png'), bbox_inches='tight', pad_inches=0.5)
plt.close()

print(f"All Multivariate Bootstrapped Ridge Regression outputs saved in: {output_dir}")