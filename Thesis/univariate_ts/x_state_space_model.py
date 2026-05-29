# import pandas as pd
# import numpy as np
# import statsmodels.api as sm
# from statsmodels.tsa.arima.model import ARIMA
# import matplotlib.pyplot as plt
# import os
# from statsmodels.tools.eval_measures import rmse
# from statsmodels.tsa.statespace.structural import UnobservedComponents
# import warnings
# import random
# from sklearn.metrics import mean_squared_error


# SEED = 42

# os.environ["PYTHONHASHSEED"] = str(SEED)
# random.seed(SEED)
# np.random.seed(SEED)

# random.seed(SEED)

# np.random.seed(SEED)

# warnings.filterwarnings("ignore")
# output_file = 'univariate_ts/4_state_space_model_output'
# os.makedirs(output_file, exist_ok=True)

# df = pd.read_csv('data/Unemployment_Rate.csv')
# df['Date'] = pd.to_datetime(df['Date'])
# df.set_index('Date', inplace=True)

# df.index.freq = 'MS'

# target = df['Unemployment_Rate']
# name = 'Unemployment'
# split_idx = int(len(target) * 0.7)
# train = target.iloc[:split_idx]
# test = target.iloc[split_idx:]
# test_months = len(test)

# print("\n--- State Space Modeling ---")

# # Structural Time Series: Level + Trend + Seasonal
# # We use 'local linear trend' and freq_seasonal for periodicity
# ucm_model = UnobservedComponents(train, level='local linear trend', seasonal=12)
# ucm_fit = ucm_model.fit()

# # Forecast
# ucm_forecast_res = ucm_fit.get_forecast(steps=test_months)
# pred_ucm = ucm_forecast_res.predicted_mean
# ucm_conf_int = ucm_forecast_res.conf_int(alpha=0.05)

# # Save Summary
# with open(f'{output_file}/4.State_Space_Summary.txt', 'w') as f:
#     f.write(ucm_fit.summary().as_text())

# print(f"State Space RMSE: {rmse(test, pred_ucm):.4f}")

# plt.figure(figsize=(12, 6))
# plt.plot(train, label='History (Train)', color='gray', alpha=0.7)
# plt.plot(test, label='Actual (Test)', color='black', linewidth=2)
# plt.plot(pred_ucm, label='State Space (UCM)', color='orange')
# plt.fill_between(ucm_conf_int.index, ucm_conf_int.iloc[:, 0], ucm_conf_int.iloc[:, 1],
#                  color='orange', alpha=0.2, label='95% Interval')
# plt.legend()
# plt.savefig(f'{output_file}/4.State_Space_Forecast.png')
# plt.close()

# # RMSE ---
# rmse_val = rmse(test, pred_ucm)

# table_data_ucm = [["UCM (Local Linear Trend + Seasonal)", f"{rmse_val:.4f}"]]

# fig, ax = plt.subplots(figsize=(8, 3))
# ax.axis('off')

# cols = ["State Space Model", "Test RMSE"]

# the_table = ax.table(cellText=table_data_ucm, 
#                      colLabels=cols, 
#                      loc='center', 
#                      cellLoc='center', 
#                      colColours=["#e6f3ff"]*2)

# the_table.auto_set_font_size(False)
# the_table.set_fontsize(11)
# the_table.scale(1.2, 2.5)


# plt.savefig(f'{output_file}/4.3.State_Space_RMSE_Table.png', bbox_inches='tight', dpi=300)
# plt.close()

# print(f"State Space RMSE table saved with value: {rmse_val:.4f}")


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
import random
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

# --- Helper Function for MASE ---
def mean_absolute_scaled_error(y_true, y_pred, y_train):
    n = len(y_train)
    d = np.abs(np.diff(y_train)).sum() / (n - 1)
    errors = np.abs(y_true - y_pred)
    return errors.mean() / d

# --- 1. Setup & Reproducibility ---
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
warnings.filterwarnings("ignore")

output_file = 'univariate_ts/x_state_space_model_output'
os.makedirs(output_file, exist_ok=True)

# --- 2. Data Preparation ---
df = pd.read_csv('data/Unemployment_Rate.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)
df.index.freq = 'MS'

target = df['Unemployment_Rate']

ppi_df=pd.read_csv('data/PPI_u.csv')
ppi_df['Date'] = pd.to_datetime(ppi_df['Date'])
ppi_df.set_index('Date', inplace=True)
ppi_df.index.freq = 'MS'

common_idx = df.index.intersection(ppi_df.index)
target = df.loc[common_idx, 'Unemployment_Rate']
exog_all = ppi_df.loc[common_idx, ['PPI']]

# --- STRICT DATE SPLIT (Test: Jan 2024 - Jan 2026) ---
test_start_date = '2024-01-01'
train = target[:test_start_date].iloc[:-1]
test = target[test_start_date:]

exog_train = exog_all.loc[train.index]
exog_test = exog_all.loc[test.index]

print(f"\n--- State Space Modeling (UCM) ---")
print(f"Training: {train.index[0].date()} to {train.index[-1].date()}")
print(f"Testing: {test.index[0].date()} to {test.index[-1].date()}")

# --- 3. Model Fitting ---
# Local Linear Trend + Stochastic Seasonality
# ucm_model = UnobservedComponents(train, 
#                                  level='local linear trend', 
#                                  autoregressive=2,        # Added AR component to absorb residual patterns
#                                  freq_seasonal=[{'period': 12, 'harmonics': 6}], # More complex seasonal capture
#                                  stochastic_level=True, 
#                                  stochastic_trend=True,
#                                  stochastic_freq_seasonal=[True])
# ucm_fit = ucm_model.fit(method='powell',disp=False)

# # Final attempt: UCM + Exogenous PPI
# ucm_model = UnobservedComponents(
#     train, 
#     level='local linear trend', 
#     exog=exog_train,      # Add the PPI here
#     autoregressive=1, 
#     seasonal=12,
#     stochastic_seasonal=True
# )
# ucm_fit = ucm_model.fit(disp=False)

ucm_model = UnobservedComponents(
    train, 
    level='local linear trend', 
    seasonal=12, 
    exog=exog_train,
    autoregressive=1  # Adding AR(1) often helps clear Ljung-Box issues
)
ucm_fit = ucm_model.fit(disp=False)

# Save Summary
with open(f'{output_file}/1.State_Space_Summary.txt', 'w') as f:
    f.write(ucm_fit.summary().as_text())

# --- 4. Metrics & Forecasting ---
# forecast_res = ucm_fit.get_forecast(steps=len(test))
# Pass the exogenous test data so the model can project forward
forecast_res = ucm_fit.get_forecast(steps=len(test), exog=exog_test)
pred_ucm = forecast_res.predicted_mean
ucm_ci = forecast_res.conf_int(alpha=0.05)

# Calculate Accuracy
rmse_val = np.sqrt(mean_squared_error(test, pred_ucm))
mae_val = mean_absolute_error(test, pred_ucm)
mape_val = mean_absolute_percentage_error(test, pred_ucm) * 100
mase_val = mean_absolute_scaled_error(test.values, pred_ucm.values, train.values)

print(f"UCM Metrics -> RMSE: {rmse_val:.4f}, MAPE: {mape_val:.2f}%")

# --- 5. Diagnostic Tables (Ljung-Box & ARCH) ---
diag_rows = []
for lag in [12, 24, 36, 48]:
    lb_p = acorr_ljungbox(ucm_fit.resid, lags=[lag], return_df=True)['lb_pvalue'].values[0]
    # het_arch returns (lm_stat, pvalue, f_stat, f_pvalue)
    arch_p = het_arch(ucm_fit.resid, nlags=lag)[1]
    
    diag_rows.append([lag, f"{lb_p:.4f}", "No" if lb_p > 0.05 else "Yes", 
                      f"{arch_p:.4f}", "No" if arch_p > 0.05 else "Yes"])

# Save Diagnostic PNG
fig, ax = plt.subplots(figsize=(10, 4))
ax.axis('off')
diag_table = ax.table(cellText=diag_rows, 
                      colLabels=["Lag", "LB p-val", "Autocorr?", "ARCH p-val", "ARCH?"], 
                      loc='center', cellLoc='center', colColours=["#fdf2f8"]*5)
diag_table.scale(1.2, 2.5)
plt.title("Residual Diagnostics: State Space (UCM)")
plt.savefig(f'{output_file}/2.State_Space_Diagnostics.png', bbox_inches='tight', dpi=300)
plt.close()

# --- 6. Accuracy Table PNG ---
acc_data = [["UCM (Local Linear Trend)", f"{rmse_val:.4f}", f"{mae_val:.4f}", f"{mape_val:.2f}%", f"{mase_val:.4f}"]]
fig, ax = plt.subplots(figsize=(12, 3))
ax.axis('off')
acc_table = ax.table(cellText=acc_data, 
                      colLabels=["Model", "RMSE", "MAE", "MAPE (%)", "MASE"], 
                      loc='center', cellLoc='center', colColours=["#e6f3ff"]*5)
acc_table.scale(1.2, 2.5)
plt.savefig(f'{output_file}/3.State_Space_Accuracy_Metrics.png', bbox_inches='tight', dpi=300)
plt.close()

# --- 7. Forecast Plot ---
plt.figure(figsize=(12, 6))
plt.plot(train, label='History ', color='black',linewidth=1)
plt.plot(test, label='Actual (Test)', color='black', linewidth=1)
plt.plot(pred_ucm, label=f'UCM Forecast (RMSE: {rmse_val:.3f})', color='orange', linestyle='--')
plt.fill_between(ucm_ci.index, ucm_ci.iloc[:, 0], ucm_ci.iloc[:, 1], color='orange', alpha=0.1)
plt.title("Unemployment Rate: State Space Model Forecast (2024-2026)")
plt.legend()
plt.grid(True, alpha=0.2)
plt.savefig(f'{output_file}/4.State_Space_Forecast_Plot.png', dpi=300)
plt.close()

print(f"State Space analysis complete. Results saved in {output_file}")

