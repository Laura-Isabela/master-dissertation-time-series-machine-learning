# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# import os
# from statsmodels.tsa.ardl import ardl_select_order
# from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
# from statsmodels.stats.stattools import jarque_bera
# from statsmodels.tsa.stattools import adfuller

# # 1. SETUP & DATA LOADING
# output_dir = "multivariate_ts/ARDL_Detailed_Output"
# os.makedirs(output_dir, exist_ok=True)

# df = pd.read_csv("data/Multivariate_data.csv")
# df['Date'] = pd.to_datetime(df['Date'])
# df = df.sort_values('Date').set_index('Date')

# # 2. DESCRIPTIVE ANALYSIS (Section 3 of R script)
# # Visualizing the series to check for trends and volatility
# plt.figure(figsize=(12, 10))
# for i, col in enumerate(df.columns):
#     plt.subplot(len(df.columns), 1, i+1)
#     plt.plot(df[col], label=f"{col} (Levels)", color='navy')
#     plt.axhline(df[col].mean(), color='red', linestyle='--', alpha=0.5)
#     plt.legend(loc='upper left')
# plt.tight_layout()
# plt.savefig(f"{output_dir}/01_descriptive_plots.png")

# # 3. STATIONARITY TESTING (Section 4 of R script)
# # ARDL requires no variable to be I(2).
# print("--- Unit Root Testing (ADF) ---")
# for col in df.columns:
#     res = adfuller(df[col].dropna())
#     status = "Stationary I(0)" if res[1] < 0.05 else "Non-Stationary"
#     print(f"{col:<20} | p-val: {res[1]:.4f} | Result: {status}")

# # 4. AUTOMATIC MODEL SELECTION (Section 6 of R script)
# # Unemployment = f(GDP, Inflation, Labour Cost Index)
# # maxlag=4 represents one full year for quarterly data
# sel_res = ardl_select_order(
#     df['Unemployment'], 
#     maxlag=4, 
#     exog=df[['GDP', 'Inflation', 'Labour Cost Index']], 
#     maxorder=4, 
#     ic='aic', 
#     trend='c'
# )
# print(f"\nOptimal ARDL Order selected: {sel_res.model.ardl_order}")

# # 5. MODEL ESTIMATION
# ardl_model = sel_res.model.fit()

# # 6. BOUNDS TEST LOGIC (Section 7 of R script)
# # Python calculates the "speed of adjustment" (theta). 
# # For stability, the sum of AR coefficients must be < 1.
# ar_coeffs_sum = sum(ardl_model.params[ardl_model.model.ar_names])
# print(f"Sum of AR Coefficients: {ar_coeffs_sum:.4f} (Must be < 1 for stability)")

# # 7. LONG-RUN COEFFICIENTS (Section 8 of R script)
# # This shows the permanent impact of economic shocks on Unemployment
# def get_long_run_multipliers(model):
#     params = model.params
#     # Logic: Beta / (1 - sum(Alpha))
#     denominator = 1 - sum(params[model.model.ar_names])
#     lr_impacts = {}
#     for var in ['GDP', 'Inflation', 'Labour Cost Index']:
#         # Sum all lags for this specific exogenous variable
#         var_params = [p for p in params.index if var in p]
#         lr_impacts[var] = params[var_params].sum() / denominator
#     return lr_impacts

# lr_multipliers = get_long_run_multipliers(ardl_model)
# print("\n--- Long Run Multipliers (Equilibrium) ---")
# for var, val in lr_multipliers.items():
#     print(f"{var:<20}: {val:.4f}")

# # 8. DIAGNOSTICS (Section 10 of R script)
# resids = ardl_model.resid
# lb_p = acorr_ljungbox(resids, lags=[4], return_df=True)['lb_pvalue'].values[0]
# jb_p = jarque_bera(resids)[1]

# with open(f"{output_dir}/ARDL_Diagnostic_Report.txt", "w") as f:
#     f.write("ARDL MODEL DIAGNOSTIC REPORT\n")
#     f.write("="*30 + "\n")
#     f.write(f"Autocorrelation (Ljung-Box p-val): {lb_p:.4f}\n")
#     f.write(f"Normality (Jarque-Bera p-val):      {jb_p:.4f}\n")
#     f.write(f"Optimal Lag Structure:              {sel_res.model.ardl_order}\n")
#     f.write("\n" + str(ardl_model.summary()))

# # 9. ACTUAL VS FITTED PLOT (Section 12 of R script)
# plt.figure(figsize=(12, 6))
# # Aligning indices because lags reduce the start of the fitted values
# plt.plot(df['Unemployment'].iloc[sel_res.maxlag:], label='Actual Unemployment', color='black', alpha=0.7)
# plt.plot(ardl_model.fittedvalues, label='ARDL Predicted', color='crimson', linestyle='--')
# plt.title("ARDL Model: In-Sample Fit (Actual vs. Predicted)")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.savefig(f"{output_dir}/02_actual_vs_fitted.png")

# print(f"\nAll detailed ARDL outputs saved to: {output_dir}")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from statsmodels.tsa.ardl import ardl_select_order
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.stattools import adfuller

# 1. SETUP & DATA LOADING
output_dir = "multivariate_ts/ARDL_Detailed_Output"
os.makedirs(output_dir, exist_ok=True)

df = pd.read_csv("data/Multivariate_data.csv")
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').set_index('Date')

# 2. STATIONARITY TESTING (Section 4 of R script)
# ARDL handles I(0) and I(1), but no variable should be I(2).
print("--- Unit Root Testing (ADF) ---")
for col in df.columns:
    res = adfuller(df[col].dropna())
    status = "Stationary" if res[1] < 0.05 else "Non-Stationary"
    print(f"{col:<20} | p-val: {res[1]:.4f} | Result: {status}")

# 3. AUTOMATIC MODEL SELECTION (Section 6 of R script)
# Unemployment = f(GDP, Inflation, Labour Cost Index).
sel_res = ardl_select_order(
    df['Unemployment'], 
    maxlag=4, 
    exog=df[['GDP', 'Inflation', 'Labour Cost Index']], 
    maxorder=4, 
    ic='aic', 
    trend='c'
)
print(f"\nOptimal ARDL Order selected: {sel_res.model.ardl_order}")

# 4. MODEL ESTIMATION
ardl_model = sel_res.model.fit()

# 5. STABILITY & LONG-RUN MULTIPLIERS (Section 8 of R script)
params = ardl_model.params
# Fix for the AttributeError: Identify AR terms by searching for '.L' suffix
ar_names = [name for name in params.index if 'Unemployment.L' in name]
ar_sum = params[ar_names].sum()

# Speed of Adjustment / Stability Check
# For stability, ar_sum must be < 1.
print(f"Sum of AR Coefficients: {ar_sum:.4f}")

def calculate_long_run(model, ar_sum):
    p = model.params
    denominator = 1 - ar_sum
    lr_impacts = {}
    for var in ['GDP', 'Inflation', 'Labour']: # Partial match for exogenous vars
        # Sum all lags for the specific variable
        var_params = [val for name, val in p.items() if var in name]
        lr_impacts[var] = sum(var_params) / denominator
    return lr_impacts

lr_results = calculate_long_run(ardl_model, ar_sum)
print("\n--- Long Run Multipliers (Equilibrium) ---")
for var, val in lr_results.items():
    print(f"{var:<20}: {val:.4f}")

# 6. DIAGNOSTICS & REPORT (Section 10 of R script)
resids = ardl_model.resid
lb_p = acorr_ljungbox(resids, lags=[4], return_df=True)['lb_pvalue'].values[0]
jb_p = jarque_bera(resids)[1]

with open(f"{output_dir}/ARDL_Diagnostic_Report.txt", "w") as f:
    f.write("ARDL MODEL DIAGNOSTIC REPORT\n")
    f.write("="*30 + "\n")
    f.write(f"Autocorrelation (Ljung-Box p-val): {lb_p:.4f}\n")
    f.write(f"Normality (Jarque-Bera p-val):      {jb_p:.4f}\n")
    f.write(f"Optimal Order:                     {sel_res.model.ardl_order}\n")
    f.write("\n" + str(ardl_model.summary()))

# 7. ACTUAL VS FITTED PLOT (Section 12 of R script)
plt.figure(figsize=(12, 6))

# In statsmodels ARDL, 'hold_back' is the number of initial observations 
# used for lags and thus not included in the fitted values.
lost_obs = ardl_model.model.hold_back

# Aligning the index of the original data with the fitted values
plot_index = df.index[lost_obs:]

# Plot Actual Data
plt.plot(plot_index, 
         df['Unemployment'].iloc[lost_obs:].values, 
         label='Actual Unemployment', color='black', alpha=0.6)

# Plot ARDL Fitted Values
plt.plot(plot_index, 
         ardl_model.fittedvalues, 
         label='ARDL Fitted', color='crimson', linestyle='--')

plt.title("ARDL Model: Actual vs. Predicted (Unemployment Rate)")
plt.xlabel("Date")
plt.ylabel("Percentage (%)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{output_dir}/actual_vs_fitted.png")