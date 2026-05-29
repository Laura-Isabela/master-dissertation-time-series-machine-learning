import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import optuna
from sklearn.linear_model import Ridge
from sklearn.ensemble import BaggingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

# 1. Setup Folders
output_dir = 'univariate_ml/1_ridge_regression_output'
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

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- OPTUNA HYPERPARAMETER TUNING ---
# Suppress Optuna logging if you want a cleaner console output (optional)
# optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective(trial):
    # Suggest an alpha value on a log scale between 0.0001 and 10000
    alpha = trial.suggest_float('alpha', 1e-4, 1e4, log=True)
    model = Ridge(alpha=alpha, random_state=42)
    
    tscv = TimeSeriesSplit(n_splits=5)
    mse_scores = []
    
    for train_idx, val_idx in tscv.split(X_train_scaled):
        X_tr, X_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
        
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)
        mse = mean_squared_error(y_val, preds)
        mse_scores.append(mse)
        
    return np.mean(mse_scores)

print("Starting Optuna optimization for Ridge alpha...")
# Create study to minimize the Mean Squared Error
study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=50)

best_alpha = study.best_params['alpha']
print(f"Optuna found best alpha: {best_alpha}")

# --- BOOTSTRAPPING (BAGGING) IMPLEMENTATION ---
# We use the best alpha from Optuna and wrap it in a BaggingRegressor
# n_estimators=100 means we train 100 Ridge models on different bootstrapped samples
bootstrapped_ridge = BaggingRegressor(
    estimator=Ridge(alpha=best_alpha, random_state=42),
    n_estimators=100,
    max_samples=0.8, # Each model sees 80% of the data
    bootstrap=True,
    random_state=42, # The "Seed" for reproducibility
    n_jobs=-1
)

bootstrapped_ridge.fit(X_train_scaled, y_train)
y_pred = bootstrapped_ridge.predict(X_test_scaled)

# 4. Metric Calculations
# Regression DataFrame
reg_results = pd.DataFrame({
    'RMSE': [np.sqrt(mean_squared_error(y_test, y_pred))],
    'MAE': [mean_absolute_error(y_test, y_pred)],
    'MAPE': np.mean(np.abs((y_test - y_pred) / y_test)) * 100,
    'MASE': [calculate_mase(y_test.values, y_pred, y_train.values)]
}, index=['Bootstrapped_Ridge'])

save_table_as_png(reg_results, 'regression_metrics_ridge.png')

# --- AUTOCORRELATION & ARCH TESTS ---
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
        # 1. Ljung-Box Test for Autocorrelation
        lb_res = acorr_ljungbox(residuals, lags=[lag], return_df=True)
        lb_p = lb_res['lb_pvalue'].values[0]
        autocorr_present = "Yes" if lb_p < 0.05 else "No"
        
        # 2. Engle's ARCH LM Test for conditional heteroskedasticity
        _, lm_p, _, _ = het_arch(residuals, nlags=lag)
        arch_present = "Yes" if lm_p < 0.05 else "No"
    else:
        lb_p, autocorr_present, lm_p, arch_present = np.nan, np.nan, np.nan, np.nan
        
    test_results.append({
        'Lag': lag,
        'Autocorr p-val': lb_p,
        'Autocorr yes/no': autocorr_present,
        'ARCH p-val': lm_p,
        'ARCH yes/no': arch_present
    })

# Output results to a PNG table with exactly requested format
diagnostic_results = pd.DataFrame(test_results).set_index('Lag')
save_table_as_png(diagnostic_results, 'univariate_ridge_autocorr_arch_diagnostics.png')

# 5. Visualizations

# Feature Importance Plot
plt.figure(figsize=(10, 6))
# Average the absolute coefficients across all bootstrapped models
importances = np.mean([np.abs(est.coef_) for est in bootstrapped_ridge.estimators_], axis=0)
if np.sum(importances) > 0:
    importances = importances / np.sum(importances) # Normalize
indices = np.argsort(importances)
plt.title('Feature Importances (Averaged Absolute Coefficients)')
plt.barh(range(len(indices)), importances[indices], color='#1f77b4', align='center')
plt.yticks(range(len(indices)), [X_train.columns[i] for i in indices])
plt.xlabel('Relative Importance')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.savefig(os.path.join(output_dir, 'feature_importance_ridge.png'), bbox_inches='tight')
plt.close()

# Forecast Plot
plt.figure(figsize=(14, 7))
plt.plot(y_train.index, y_train.values, label='Train Data (Actual)', color='black', alpha=0.3)
plt.plot(y_test.index, y_test.values, label='Test Data (Actual)', color='black', linewidth=2)
plt.plot(y_test.index, y_pred, label='Bootstrapped Ridge Forecast', color='#1f77b4', linewidth=2)
plt.title('Unemployment Rate: Historical Data & Bootstrapped Ridge Forecast')
plt.xlabel('Date')
plt.ylabel('Unemployment Rate (%)')
plt.legend(loc='upper left')
plt.grid(True, alpha=0.2)
plt.savefig(os.path.join(output_dir, 'forecast_plot_ridge.png'), bbox_inches='tight', pad_inches=0.5)
plt.close()

print(f"All Bootstrapped Ridge Regression outputs saved in: {output_dir}")