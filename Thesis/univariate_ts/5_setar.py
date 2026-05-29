import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
import random
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

# --- Helper Function for MASE ---
def mean_absolute_scaled_error(y_true, y_pred, y_train):
    n = len(y_train)
    d = np.abs(np.diff(y_train)).sum() / (n - 1)
    errors = np.abs(y_true - y_pred)
    return errors.mean() / d

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
warnings.filterwarnings("ignore")

output_file = 'univariate_ts/5_setar_output'
os.makedirs(output_file, exist_ok=True)

# 1. Load Data
df = pd.read_csv('data/Unemployment_Rate.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)
df.index.freq = 'MS'
target = df['Unemployment_Rate']

# 2. Strict Date Split (Test: Jan 2024 - Jan 2026)
test_start_date = '2024-01-01'
train = target[:test_start_date].iloc[:-1]
test = target[test_start_date:]

# 3. SETAR Logic: Defining Regimes and Features
lags = 4
# Manually create lag features, trend, and seasonal dummies for OLS
df_features = pd.DataFrame({'y': train})
for i in range(1, lags + 1):
    df_features[f'lag{i}'] = train.shift(i)
    
df_features['trend'] = np.arange(len(train))

# Add 11 seasonal dummies (base month is Jan)
months = df_features.index.month
for m in range(2, 13):
    df_features[f'month_{m}'] = (months == m).astype(int)

df_features.dropna(inplace=True)

# 4. Fitting Models: Grid Search for Optimal Threshold
percentiles = np.linspace(20, 80, 61) # Search between 20th and 80th percentiles
best_ssr = np.inf
best_threshold = None
best_models = None
best_masks = None

for p in percentiles:
    thresh = np.percentile(df_features['lag1'], p)
    
    temp_low_mask = df_features['lag1'] <= thresh
    temp_high_mask = df_features['lag1'] > thresh
    
    # Require at least 24 observations in each regime to avoid severe overfitting
    if sum(temp_low_mask) < 24 or sum(temp_high_mask) < 24:
        continue
        
    temp_low_data = df_features[temp_low_mask]
    temp_high_data = df_features[temp_high_mask]

    X_low_temp = sm.add_constant(temp_low_data.drop('y', axis=1))
    m_low = sm.OLS(temp_low_data['y'], X_low_temp).fit()

    X_high_temp = sm.add_constant(temp_high_data.drop('y', axis=1))
    m_high = sm.OLS(temp_high_data['y'], X_high_temp).fit()

    total_ssr = m_low.ssr + m_high.ssr
    
    if total_ssr < best_ssr:
        best_ssr = total_ssr
        best_threshold = thresh
        best_models = (m_low, m_high)
        best_masks = (temp_low_mask, temp_high_mask)

threshold = best_threshold
model_low, model_high = best_models
low_mask, high_mask = best_masks
low_data = df_features[low_mask]
high_data = df_features[high_mask]

print(f"Applying SETAR: Optimal Threshold {threshold:.2f}% (Minimized SSR via Grid Search)")

# Combine residuals for diagnostics
active_resids = pd.Series(index=df_features.index, dtype=float)
active_resids.loc[low_mask] = model_low.resid
active_resids.loc[high_mask] = model_high.resid

# 5. Diagnostic Table (Lags 12, 24, 36, 48)
diag_rows = []
for lag in [12, 24, 36, 48]:
    lb_p = acorr_ljungbox(active_resids, lags=[lag], return_df=True)['lb_pvalue'].values[0]
    arch_p = het_arch(active_resids, nlags=lag)[1]
    diag_rows.append([lag, f"{lb_p:.4f}", "No" if lb_p > 0.05 else "Yes", 
                      f"{arch_p:.4f}", "No" if arch_p > 0.05 else "Yes"])

fig, ax = plt.subplots(figsize=(10, 4))
ax.axis('off')
diag_table = ax.table(cellText=diag_rows, colLabels=["Lag", "LB p-val", "Autocorr?", "ARCH p-val", "ARCH?"], 
                      loc='center', cellLoc='center', colColours=["#e6f3ff"]*5)
diag_table.scale(1.2, 2.5)
plt.title("SETAR Residual Diagnostics (Training Set)")
plt.savefig(f'{output_file}/1.SETAR_Diagnostics.png', bbox_inches='tight', dpi=300)
plt.close()

# 6. Forecasting & Metrics (Recursive Forecast)
steps = len(test)
forecasts = []

# Start with the last 'lags' values of the training set
current_history = list(train.iloc[-lags:].values)
current_trend = len(train)
test_months = test.index.month

for i in range(steps):
    lag_vars = current_history[-lags:][::-1] # Reverse to get lag1, lag2, lag3, lag4
    
    # Build features [const, lag1...lag4, trend, month_2...month_12]
    features = [1.0] 
    features.extend(lag_vars)
    features.append(current_trend)
    
    m = test_months[i]
    for dummy_m in range(2, 13):
        features.append(1.0 if m == dummy_m else 0.0)
        
    # Choose regime dynamically based on simulated lag 1
    if lag_vars[0] > threshold:
        pred = model_high.predict(features)[0]
    else:
        pred = model_low.predict(features)[0]
        
    forecasts.append(pred)
    current_history.append(pred)
    current_trend += 1

pred_setar = pd.Series(forecasts, index=test.index)

rmse_val = np.sqrt(mean_squared_error(test, pred_setar))
mae_val = mean_absolute_error(test, pred_setar)
mape_val = mean_absolute_percentage_error(test, pred_setar) * 100
mase_val = mean_absolute_scaled_error(test.values, pred_setar.values, train.values)

# 7. Save Accuracy Table
acc_data = [["SETAR (Two-Regime)", f"{rmse_val:.4f}", f"{mae_val:.4f}", f"{mape_val:.2f}%", f"{mase_val:.4f}"]]
fig, ax = plt.subplots(figsize=(12, 3))
ax.axis('off')
acc_table = ax.table(cellText=acc_data, colLabels=["Model", "RMSE", "MAE", "MAPE (%)", "MASE"], 
                      loc='center', cellLoc='center', colColours=["#e6f3ff"]*5)
acc_table.scale(1.2, 2.5)
plt.savefig(f'{output_file}/2.SETAR_Accuracy_Metrics.png', bbox_inches='tight', dpi=300)
plt.close()

# 8. Forecast Plot
plt.figure(figsize=(12, 6))
plt.plot(train, label='History', color='black', linewidth=1)
plt.plot(test, label='Actual (2024-2026)', color='black', linewidth=1)
plt.plot(pred_setar, label=f'SETAR Forecast (RMSE: {rmse_val:.3f})', color='purple', linestyle='--')
plt.grid(True, alpha=0.3)
plt.legend()
plt.savefig(f'{output_file}/3.SETAR_Forecast_Plot.png', dpi=300)
plt.close()

# 9. Export Detailed Summary
summary_path = f'{output_file}/4.SETAR_Model_Summary.txt'
with open(summary_path, 'w') as f:
    f.write("==================================================\n")
    f.write(f"SETAR MODEL SUMMARY\n")
    f.write("==================================================\n")
    f.write(f"Threshold (Lag 1): {threshold:.4f} (Optimized via Grid Search)\n")
    f.write(f"Observations in Low Regime: {len(low_data)}\n")
    f.write(f"Observations in High Regime: {len(high_data)}\n\n")
    f.write("--- Low Regime Model ---\n")
    f.write(model_low.summary().as_text())
    f.write("\n\n--- High Regime Model ---\n")
    f.write(model_high.summary().as_text())
    f.write("\n\n")

print(f"SETAR Complete. RMSE: {rmse_val:.4f}")
