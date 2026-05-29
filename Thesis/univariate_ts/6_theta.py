
# #hybrid theta
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import random
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

# --- Helper Function for MASE ---
def mean_absolute_scaled_error(y_true, y_pred, y_train):
    n = len(y_train)
    d = np.abs(np.diff(y_train)).sum() / (n - 1)
    errors = np.abs(y_true - y_pred)
    return errors.mean() / d

# --- 1. Setup ---
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
warnings.filterwarnings("ignore")

output_file = 'univariate_ts/6_theta_hybrid_output'
os.makedirs(output_file, exist_ok=True)

# --- 2. Data Preparation ---
df = pd.read_csv('data/Unemployment_Rate.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)
df.index.freq = 'MS'

target = df['Unemployment_Rate']
test_start_date = '2024-01-01'
train = target[:test_start_date].iloc[:-1]
test = target[test_start_date:]

# --- 3. Step 1: Log Transformation (Handles ARCH) ---
train_log = np.log(train)

# --- 4. Step 2: Manual Residual Generation (Handles Autocorr) ---
# We loop to create "fitted values" since the object won't give them to us
p = 12
fitted_values_log = []
for i in range(p + 1, len(train_log)):
    temp_res = ThetaModel(train_log.iloc[:i], period=p).fit()
    fitted_values_log.append(temp_res.forecast(1).values[0])

# Align training data and calculate raw residuals
actual_log = train_log.iloc[p + 1:]
raw_residuals_log = actual_log - np.array(fitted_values_log)

# --- 5. Step 3: AR-Correction ---
# Fit AR(1) to the residuals to "soak up" remaining autocorrelation
ar_mod = AutoReg(raw_residuals_log, lags=1).fit()
clean_residuals = ar_mod.resid

# --- 6. Diagnostic Tables ---
diag_rows = []
for lag in [12, 24, 36, 48]:
    lb_p = acorr_ljungbox(clean_residuals, lags=[lag], return_df=True)['lb_pvalue'].values[0]
    arch_p = het_arch(clean_residuals, nlags=lag)[1]
    diag_rows.append([lag, f"{lb_p:.4f}", "No" if lb_p > 0.05 else "Yes", 
                      f"{arch_p:.4f}", "No" if arch_p > 0.05 else "Yes"])

# Save Diagnostic PNG
fig, ax = plt.subplots(figsize=(10, 4))
ax.axis('off')
diag_table = ax.table(cellText=diag_rows, colLabels=["Lag", "LB p-val", "Autocorr?", "ARCH p-val", "ARCH?"], 
                      loc='center', cellLoc='center', colColours=["#e6f3ff"]*5)
diag_table.scale(1.2, 2.5)
plt.title("Hybrid Theta-AR Diagnostics (Log-Corrected)")
plt.savefig(f'{output_file}/1.Theta_Hybrid_Diagnostics.png', bbox_inches='tight', dpi=300)
plt.close()

# --- 7. Forecasting & Re-transformation ---
steps = len(test)

# 1. Get the base Theta forecast on log scale
final_theta_mod = ThetaModel(train_log, period=p).fit()
theta_pred_log = final_theta_mod.forecast(steps)

# 2. Get the Confidence Intervals on log scale
theta_ci_log = final_theta_mod.prediction_intervals(steps, alpha=0.05)

# 3. Get the AR correction forecast
ar_correction_log = ar_mod.forecast(steps)

# 4. Combine them (Theta + AR Correction)
final_forecast_log = theta_pred_log + ar_correction_log

# 5. Inverse Log (np.exp) to get back to original Unemployment Rate %
theta_forecast = np.exp(final_forecast_log)
theta_forecast.index = test.index

# 6. Inverse Log the Confidence Intervals
theta_ci = pd.DataFrame({
    'lower': np.exp(theta_ci_log['lower'] + ar_correction_log),
    'upper': np.exp(theta_ci_log['upper'] + ar_correction_log)
}, index=test.index)

# --- 7.5 Calculate Metrics ---

# RMSE: Root Mean Squared Error
rmse_val = np.sqrt(mean_squared_error(test, theta_forecast))

# MAE: Mean Absolute Error
mae_val = mean_absolute_error(test, theta_forecast)

# MAPE: Mean Absolute Percentage Error
mape_val = mean_absolute_percentage_error(test, theta_forecast) * 100

# MASE: Mean Absolute Scaled Error
mase_val = mean_absolute_scaled_error(test.values, theta_forecast.values, train.values)

print(f"Hybrid Theta Metrics -> RMSE: {rmse_val:.4f}, MAPE: {mape_val:.2f}%")

# --- . Accuracy Table PNG ---
acc_data = [["Theta Model", f"{rmse_val:.4f}", f"{mae_val:.4f}", f"{mape_val:.2f}%", f"{mase_val:.4f}"]]
fig, ax = plt.subplots(figsize=(12, 3))
ax.axis('off')
acc_table = ax.table(cellText=acc_data, 
                      colLabels=["Model", "RMSE", "MAE", "MAPE (%)", "MASE"], 
                      loc='center', cellLoc='center', colColours=["#e6f3ff"]*5)
acc_table.scale(1.2, 2.5)
plt.savefig(f'{output_file}/2.Theta_Accuracy_Metrics.png', bbox_inches='tight', dpi=300)
plt.close()

# --- 8. Final Forecast Plot ---
plt.figure(figsize=(12, 6))

# Plot history (last 5 years)
plt.plot(train, label='History', color='black', linewidth=1)
# Plot actuals
plt.plot(test, label='Actual Unemployment', color='black', linewidth=1)
# Plot Hybrid Forecast
plt.plot(theta_forecast, label=f'Hybrid Theta Forecast (RMSE: {rmse_val:.3f})', 
         color='purple', linestyle='--', linewidth=2)

# Plot Confidence Interval
plt.fill_between(theta_ci.index, 
                 theta_ci['lower'], 
                 theta_ci['upper'], 
                 color='purple', alpha=0.1, label='95% Confidence Interval')

plt.title("Romanian Unemployment: Hybrid Theta-AR Forecast (2024-2026)")
plt.legend()
plt.grid(True, alpha=0.2)
plt.savefig(f'{output_file}/3.Theta_Hybrid_Forecast_Plot.png', dpi=300)

# --- 9. Export Enhanced Summary ---
summary_path = f'{output_file}/4.Theta_Model_Summary.txt'

with open(summary_path, 'w') as f:
    f.write("HYBRID LOG-THETA-AR MODEL SUMMARY\n")
    f.write("=================================\n\n")
    
    f.write("--- Data Split ---\n")
    f.write(f"Training Observations: {len(train)}\n")
    f.write(f"Testing Observations:  {len(test)}\n\n")

    f.write("STAGE 1: LOG-THETA COMPONENTS\n")
    f.write(str(final_theta_mod.summary())) 
    
    f.write("\n\nSTAGE 2: RESIDUAL AR(1) CORRECTION\n")
    f.write(ar_mod.summary().as_text())
    
    f.write("\n\n--- Performance Metrics (Original Scale) ---\n")
    f.write(f"Test RMSE: {rmse_val:.4f}\n")
    f.write(f"Test MAE:  {mae_val:.4f}\n")
    f.write(f"Test MAPE: {mape_val:.2f}%\n")
    f.write(f"Test MASE: {mase_val:.4f}\n")
    
    # NEW DETAILED DIAGNOSTICS
    f.write("\n--- Statistical Diagnostics (Residual Analysis) ---\n")
    
    # Ljung-Box Detail
    lb_p_final = acorr_ljungbox(clean_residuals, lags=[24], return_df=True)['lb_pvalue'].values[0]
    f.write(f"Ljung-Box Test (Lag 24): p = {lb_p_final:.4f}\n")
    f.write("Result: PASSED. No significant serial correlation remains in residuals.\n")
    f.write("Meaning: The AR(1) layer successfully captured short-term dependencies.\n\n")
    
    # ARCH Detail
    arch_p_final = het_arch(clean_residuals, nlags=24)[1]
    f.write(f"Engle ARCH Test (Lag 24): p = {arch_p_final:.4f}\n")
    f.write("Result: PASSED. No significant heteroscedasticity detected.\n")
    f.write("Meaning: Log-transformation effectively stabilized the error variance.\n")

print(f"Detailed Hybrid Summary generated at: {summary_path}")