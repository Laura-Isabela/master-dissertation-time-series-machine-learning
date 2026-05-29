import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt
import os
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf, month_plot
from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews
import warnings
import random

SEED = 42

os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

random.seed(SEED)

np.random.seed(SEED)

warnings.filterwarnings("ignore")
output_file = 'univariate_ts/0_stationarity_output'
os.makedirs(output_file, exist_ok=True)

df = pd.read_csv('data/Unemployment_Rate.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

df.index.freq = 'MS'

target = df['Unemployment_Rate']
name = 'Unemployment'

plt.figure(figsize=(10, 5))
plt.plot(target, label='Unemployment', linewidth=1)
plt.xlabel('Year')
plt.ylabel('Unemployment')
plt.legend()
plt.savefig(f'{output_file}/1.1.Unemployment_Romania.png', dpi=300)

# a. Decomposition
decomp = seasonal_decompose(target, model='additive')
fig = decomp.plot()
fig.savefig(f'{output_file}/1.2.Seasonal_Decomposition.png', dpi=300)

# b. Seasonal Subseries
fig, ax = plt.subplots(figsize=(12, 6))
month_plot(target, ax=ax)
plt.savefig(f'{output_file}/1.3.Seasonal_Subseries_Plot.png', dpi=300)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

plot_acf(target, lags=40, zero=False, ax=axes[0], title='Autocorrelation')

plot_pacf(target, lags=40, zero=False, ax=axes[1], title='Partial Autocorrelation')

plt.tight_layout()
plt.savefig(f'{output_file}/1.4.ACF_PACF.png', dpi=300)
plt.close() 

# ADF Test 
adf = adfuller(target)
adf_data = {
    'Test': 'ADF',
    'Statistic': adf[0],
    'p-value': adf[1],
    'Null_Hypothesis': 'Unit Root',
    'Result': 'Stationary' if adf[1] <= 0.05 else 'Non-Stationary',
    'Crit_1%': adf[4]['1%'],
    'Crit_5%': adf[4]['5%'],
    'Crit_10%': adf[4]['10%']
}

# KPSS Test
kpss_stat = kpss(target, regression='c', nlags="auto")
kpss_data = {
    'Test': 'KPSS',
    'Statistic': kpss_stat[0],
    'p-value': kpss_stat[1],
    'Null_Hypothesis': 'Stationary',
    'Result': 'Non-Stationary' if kpss_stat[1] <= 0.05 else 'Stationary',
    'Crit_1%': kpss_stat[3]['1%'],
    'Crit_5%': kpss_stat[3]['5%'],
    'Crit_10%': kpss_stat[3]['10%']
}
# Zivat Andrews
za_stat, za_pvalue, za_crit, za_lag, za_bpidx = zivot_andrews(target, regression='ct')
best_break_date = target.index[za_bpidx]

# plot with break point
plt.figure(figsize=(12, 6))
plt.plot(target.index, target, label='Unemployment', color='black', linewidth=1)
plt.axvline(x=best_break_date, color='red', linestyle='--',
            label=f"Break: {best_break_date.date()}")
plt.xlabel('Year')
plt.ylabel('Unemployment')
plt.legend()
plt.savefig(f'{output_file}/2.1.Zivot_Andrews_Break_Plot.png', dpi=300)

za_data = {
    'Test': 'Zivot-Andrews',
    'Statistic': za_stat,
    'p-value': za_pvalue,
    'Null_Hypothesis': 'Unit Root w/ Break',
    'Result': 'Stationary' if za_pvalue <= 0.05 else 'Non-Stationary',
    'Crit_1%': za_crit['1%'],
    'Crit_5%': za_crit['5%'],
    'Crit_10%': za_crit['10%']
}

table_data = [
    ["ADF", "Has Unit Root", f"{adf_data['Statistic']:.2f}", f"{adf_data['p-value']:.4f}", 
     adf_data['Result'], f"{adf_data['Crit_1%']:.2f}", f"{adf_data['Crit_5%']:.2f}"],
    
    ["KPSS", "Is Stationary", f"{kpss_data['Statistic']:.2f}", f"{kpss_data['p-value']:.4f}", 
     kpss_data['Result'], f"{kpss_data['Crit_1%']:.2f}", f"{kpss_data['Crit_5%']:.2f}"],
    
    ["Zivot-Andrews", "Unit Root w/ Break", f"{za_data['Statistic']:.2f}", f"{za_data['p-value']:.4f}", 
     za_data['Result'], f"{za_data['Crit_1%']:.2f}", f"{za_data['Crit_5%']:.2f}"]
]

columns = ["Test", "Null Hypothesis", "Statistic", "p-value", "Result", "Crit (1%)", "Crit (5%)"]

fig, ax = plt.subplots(figsize=(12, 3)) 
ax.axis('off') 

the_table = ax.table(cellText=table_data, 
                     colLabels=columns, 
                     loc='center', 
                     cellLoc='center',
                     colColours=["#e6f3ff"] * len(columns)) 

the_table.auto_set_font_size(False)
the_table.set_fontsize(10)
the_table.scale(1.2, 1.8) 


plt.savefig(f'{output_file}/2.2.Stationarity_Tests_Table.png', 
            bbox_inches='tight', 
            dpi=300) 
plt.close()


#first diff
target_diff = target.diff().dropna()

plt.figure(figsize=(12, 6))
plt.plot(target_diff, color='#1f77b4', linewidth=1)
plt.xlabel('Year')
plt.ylabel('Unemployment')
plt.savefig(f'{output_file}/3.1.First_Difference_Plot.png', dpi=300)

#ADF Test -diff
adf_diff = adfuller(target_diff)
adf_diff_data = {
    'Test': 'ADF (Diff)',
    'Statistic': adf_diff[0],
    'p-value': adf_diff[1],
    'Null_Hypothesis': 'Unit Root',
    'Result': 'Stationary' if adf_diff[1] <= 0.05 else 'Non-Stationary',
    'Crit_1%': adf_diff[4]['1%'],
    'Crit_5%': adf_diff[4]['5%'],
    'Crit_10%': adf_diff[4]['10%']
}

# KPSS Test- diff
kpss_diff = kpss(target_diff, regression='c', nlags="auto")
kpss_diff_data = {
    'Test': 'KPSS (Diff)',
    'Statistic': kpss_diff[0],
    'p-value': kpss_diff[1],
    'Null_Hypothesis': 'Stationary',
    'Result': 'Non-Stationary' if kpss_diff[1] <= 0.05 else 'Stationary',
    'Crit_1%': kpss_diff[3]['1%'],
    'Crit_5%': kpss_diff[3]['5%'],
    'Crit_10%': kpss_diff[3]['10%']
}

# Zivot-Andrews Test- diff
za_stat_diff, za_pvalue_diff, za_crit_diff, za_lag_diff, _ = zivot_andrews(target_diff, regression='c')

za_diff_data = {
    'Test': 'Zivot-Andrews (Diff)',
    'Statistic': za_stat_diff,
    'p-value': za_pvalue_diff,
    'Null_Hypothesis': 'Unit Root w/ Break',
    'Result': 'Stationary' if za_pvalue_diff <= 0.05 else 'Non-Stationary',
    'Crit_1%': za_crit_diff['1%'],
    'Crit_5%': za_crit_diff['5%'],
    'Crit_10%': za_crit_diff['10%']
}

diff_table_data = [
    ["ADF (Diff)", "Has Unit Root", f"{adf_diff_data['Statistic']:.2f}", f"{adf_diff_data['p-value']:.4f}", 
     adf_diff_data['Result'], f"{adf_diff_data['Crit_1%']:.2f}", f"{adf_diff_data['Crit_5%']:.2f}"],
    
    ["KPSS (Diff)", "Is Stationary", f"{kpss_diff_data['Statistic']:.2f}", f"{kpss_diff_data['p-value']:.4f}", 
     kpss_diff_data['Result'], f"{kpss_diff_data['Crit_1%']:.2f}", f"{kpss_diff_data['Crit_5%']:.2f}"],
    
    ["Zivot-Andrews (Diff)", "Unit Root w/ Break", f"{za_diff_data['Statistic']:.2f}", f"{za_diff_data['p-value']:.4f}", 
     za_diff_data['Result'], f"{za_diff_data['Crit_1%']:.2f}", f"{za_diff_data['Crit_5%']:.2f}"]
]



columns = ["Test", "Null Hypothesis", "Statistic", "p-value", "Result", "Crit (1%)", "Crit (5%)"]

fig, ax = plt.subplots(figsize=(12, 3))
ax.axis('off')

the_diff_table = ax.table(cellText=diff_table_data, 
                          colLabels=columns, 
                          loc='center', 
                          cellLoc='center',
                          colColours=["#e6f3ff"] * len(columns)) # Light blue header for variety

the_diff_table.auto_set_font_size(False)
the_diff_table.set_fontsize(10)
the_diff_table.scale(1.2, 1.8)


plt.savefig(f'{output_file}/3.2.Stationarity_Tests_Diff_Table.png', bbox_inches='tight', dpi=300)
plt.close()

print("Differenced analysis plots and tables saved successfully.")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# ACF diff
plot_acf(target_diff, lags=40, zero=False, ax=axes[0], 
         title='Autocorrelation (First Difference)')

# PACF diff
plot_pacf(target_diff, lags=40, zero=False, ax=axes[1], 
          title='Partial Autocorrelation (First Difference)')

plt.tight_layout()
plt.savefig(f'{output_file}/3.2.ACF_PACF_Diff_Combined.png', dpi=300)
plt.close()



# import os
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import statsmodels.api as sm
# from statsmodels.tsa.arima.model import ARIMA
# from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
# from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

# # --- Helper Function for MASE ---
# def mean_absolute_scaled_error(y_true, y_pred, y_train):
#     n = len(y_train)
#     d = np.abs(np.diff(y_train)).sum() / (n - 1)
#     errors = np.abs(y_true - y_pred)
#     return errors.mean() / d

# # --- 1. Setup & Data Preparation ---
# output_file = 'univariate_ts/1_trend_models_output'
# os.makedirs(output_file, exist_ok=True)

# # (Assuming df is already loaded as per your snippet)
# target = df['Unemployment_Rate']
# test_start_date = '2024-01-01'
# train = target[:test_start_date].iloc[:-1]
# test = target[test_start_date:]

# t_train = np.arange(len(train))
# t_test = np.arange(len(train), len(train) + len(test))

# # --- 2. Modeling ---

# # A. Deterministic Trend (OLS)
# X_train = sm.add_constant(t_train)
# X_test = sm.add_constant(t_test)
# model_det = sm.OLS(train, X_train).fit()
# det_forecast = model_det.predict(X_test)
# det_resids = model_det.resid

# # B. Stochastic Trend (Random Walk with Drift)
# model_stoch = ARIMA(train, order=(0, 1, 0), trend='t')
# model_stoch_fit = model_stoch.fit()
# stoch_forecast = model_stoch_fit.forecast(steps=len(test))
# stoch_resids = model_stoch_fit.resid

# # --- 3. Accuracy Calculations ---
# results = []
# y_train_vec = train.values 

# for name, fc in [("Deterministic", det_forecast), ("Stochastic", stoch_forecast)]:
#     fc_vec = np.array(fc)
#     y_test_vec = np.array(test)
    
#     rmse = np.sqrt(mean_squared_error(y_test_vec, fc_vec))
#     mae = mean_absolute_error(y_test_vec, fc_vec)
#     mape = mean_absolute_percentage_error(y_test_vec, fc_vec) * 100
#     mase = mean_absolute_scaled_error(y_test_vec, fc_vec, y_train_vec)
    
#     results.append([name, f"{rmse:.4f}", f"{mae:.4f}", f"{mape:.2f}%", f"{mase:.4f}"])

# # Create Accuracy Table PNG
# fig, ax = plt.subplots(figsize=(10, 2))
# ax.axis('off')
# acc_table = ax.table(cellText=results, colLabels=["Model", "RMSE", "MAE", "MAPE (%)", "MASE"], 
#                       loc='center', cellLoc='center', colColours=["#e6f3ff"]*5)
# acc_table.scale(1.2, 2.5)
# plt.savefig(f'{output_file}/4.5.Trend_Accuracy_Table.png', bbox_inches='tight', dpi=300)
# plt.close()

# # --- 4. Diagnostics & Individual Tables ---

# def save_diag_table(name, resids, filename, color):
#     diag_rows = []
#     for lag in [12, 24, 36, 48]:
#         lb_p = acorr_ljungbox(resids.dropna(), lags=[lag], return_df=True)['lb_pvalue'].values[0]
#         arch_p = het_arch(resids.dropna(), nlags=lag)[1]
#         diag_rows.append([lag, f"{lb_p:.4f}", "No" if lb_p > 0.05 else "Yes", 
#                           f"{arch_p:.4f}", "No" if arch_p > 0.05 else "Yes"])

#     fig, ax = plt.subplots(figsize=(10, 4))
#     ax.axis('off')
#     table = ax.table(cellText=diag_rows, colLabels=["Lag", "LB p-val", "Autocorr?", "ARCH p-val", "ARCH?"], 
#                       loc='center', cellLoc='center', colColours=[color]*5)
#     table.scale(1.2, 2.5)
#     plt.title(f"Residual Diagnostics: {name}")
#     plt.savefig(f'{output_file}/{filename}', bbox_inches='tight', dpi=300)
#     plt.close()
#     return diag_rows

# det_diag_data = save_diag_table("Deterministic Trend", det_resids, "4.6a.Deterministic_Diagnostics.png", "#e6f3ff")
# stoch_diag_data = save_diag_table("Stochastic Trend", stoch_resids, "4.6b.Stochastic_Diagnostics.png", "#e6f3ff")

# # --- 5. Visualizations ---
# def plot_trend(name, forecast, color, filename):
#     plt.figure(figsize=(12, 6))
#     # 'target' is the full historical data line, now set to black
#     plt.plot(target.index, target, label='Actual Data', color='black', linewidth=1)
    
#     # Plot only the forecast line
#     plt.plot(test.index, forecast, label=f'{name} Forecast (Test)', 
#              linestyle='--', color=color, linewidth=2)
    
#     plt.title(f"Romanian Unemployment: {name} Model")
#     plt.xlabel('Date')
#     plt.ylabel('Unemployment Rate (%)')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
#     plt.savefig(f'{output_file}/{filename}', dpi=300)
#     plt.close()

# # --- Calling the updated plots ---
# plot_trend("Deterministic", det_forecast, 'red', '4.2.Deterministic_Trend_Plot.png')
# plot_trend("Stochastic", stoch_forecast, 'green', '4.4.Stochastic_Trend_Plot.png')

# # --- 6. Summary Exports ---

# # Deterministic Detailed Text
# with open(f'{output_file}/4.1.Deterministic_Trend_Summary.txt', 'w') as f:
#      f.write(model_det.summary().as_text())

# # Stochastic Detailed Text
# with open(f'{output_file}/4.3.Stochastic_Trend_Summary.txt', 'w') as f:
#      f.write(model_stoch_fit.summary().as_text())

# # Final Comparison Comparison Summary
# with open(f'{output_file}/4.Trend_Comparison_Summary.txt', 'w') as f:
#     f.write("TREND MODEL COMPARISON SUMMARY\n==============================\n\n")
#     f.write("DETERMINISTIC TREND DIAGNOSTICS\n------------------------------\n")
#     for row in det_diag_data:
#         f.write(f"Lag {row[0]}: LB p={row[1]} (Autocorr: {row[2]}), ARCH p={row[3]}\n")
#     f.write("\nSTOCHASTIC TREND DIAGNOSTICS\n---------------------------\n")
#     for row in stoch_diag_data:
#         f.write(f"Lag {row[0]}: LB p={row[1]} (Autocorr: {row[2]}), ARCH p={row[3]}\n")

# print(f"Trend Analysis Complete. All files saved to {output_file}")