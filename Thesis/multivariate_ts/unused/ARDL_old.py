# import pandas as pd
# import numpy as np
# import os
# import matplotlib.pyplot as plt
# import statsmodels.api as sm
# from statsmodels.tsa.ardl import ARDL, ardl_select_order
# from scipy.stats import jarque_bera
# import statsmodels.stats.api as sms

# # 1. Setup Output
# output_dir = "multivariate_ts/ARDL_output"
# os.makedirs(output_dir, exist_ok=True)

# # 2. Load and Prepare Data
# df = pd.read_csv("data/Multivariate_data_new.csv")
# data = df[['Unemployment', 'GDP', 'ln_Inflation', 'Labour Cost Index']].dropna()

# # --- 1. Optimal Lag Selection ---
# max_lag = 4
# sel = ardl_select_order(
#     data['Unemployment'], max_lag,
#     data[['GDP', 'ln_Inflation', 'Labour Cost Index']], max_lag,
#     ic='aic', trend='c'
# )
# results = sel.model.fit()

# # --- 2. Align Data for Diagnostics ---
# resids = results.resid
# n_obs = len(resids)

# raw_exog = data[['GDP', 'ln_Inflation', 'Labour Cost Index']].iloc[-n_obs:].values
# diag_exog = sm.add_constant(raw_exog)

# # --- 3. Residual Diagnostics ---
# lb_test = sms.acorr_ljungbox(resids, lags=[max_lag], return_df=True)
# lb_p = lb_test['lb_pvalue'].values[0]
# jb_p = jarque_bera(resids)[1]
# arch_p = sms.het_arch(resids)[1]
# bp_p = sms.het_breuschpagan(resids, diag_exog)[1]

# # --- 4. Compute Long-Run Coefficients Manually ---
# # Long-run formula: LR_x = sum(beta_x_lags) / (1 - sum(beta_y_lags))
# # Extract all estimated parameters
# params = results.params
# exog_vars = ['GDP', 'ln_Inflation', 'Labour Cost Index']

# # Sum of lagged dependent variable coefficients (AR part)
# ar_params = [v for v in params.index if v.startswith('Unemployment.')]
# sum_ar = params[ar_params].sum()

# # Long-run denominator: 1 - sum(AR lags)
# lr_denom = 1 - sum_ar

# # Compute long-run coefficient for each exogenous variable
# lr_coeffs = {}
# for var in exog_vars:
#     # Match parameter names like 'GDP.L0', 'GDP.L1', etc.
#     xl_params = [v for v in params.index if v.startswith(var + '.') or v == var]
#     lr_coeffs[var] = params[xl_params].sum() / lr_denom

# # --- 5. Summary Output ---
# print("\n" + "=" * 65)
# print("             ARDL FINAL MODEL SUMMARY")
# print("=" * 65)
# print(f"AR Lags:        {sel.ar_lags}")
# print(f"DL Lags:        {sel.dl_lags}")
# print(f"Observations:   {n_obs}")
# print("-" * 65)

# print("\nSHORT-RUN & LAG COEFFICIENTS:")
# print(results.summary().tables[1])

# print("\nLONG-RUN RELATIONSHIPS:")
# print(f"  {'Variable':<25} {'LR Coefficient':>15}")
# print(f"  {'-'*40}")
# for var, coef in lr_coeffs.items():
#     print(f"  {var:<25} {coef:>15.4f}")
# print(f"\n  AR sum: {sum_ar:.4f}  |  LR denominator (1 - AR sum): {lr_denom:.4f}")

# print("-" * 65)
# print("RESIDUAL DIAGNOSTICS (Target: p > 0.05)")
# print(f"Serial Corr (Ljung-Box): {lb_p:.4f} {'[PASS]' if lb_p > 0.05 else '[FAIL]'}")
# print(f"Normality (JB):          {jb_p:.4f} {'[PASS]' if jb_p > 0.05 else '[FAIL]'}")
# print(f"ARCH Effect:             {arch_p:.4f} {'[PASS]' if arch_p > 0.05 else '[FAIL]'}")
# print(f"Breusch-Pagan:           {bp_p:.4f} {'[PASS]' if bp_p > 0.05 else '[FAIL]'}")
# print("=" * 65)

# # --- 6. Stability Plot (CUSUM via RecursiveLS) ---
# try:
#     endog_c = data['Unemployment'].iloc[-n_obs:]
#     res_rls = sm.RecursiveLS(endog_c, diag_exog).fit()

#     fig = res_rls.plot_cusum()
#     fig.suptitle("CUSUM Test for Structural Stability", y=1.01)
#     plt.tight_layout()
#     plt.savefig(os.path.join(output_dir, "cusum_plot.png"), dpi=150, bbox_inches='tight')
#     plt.show()
#     print(f"\nCUSUM plot saved to {output_dir}/cusum_plot.png")
# except Exception as e:
#     print(f"\n[Note] CUSUM plot skipped: {e}")













# import pandas as pd
# import numpy as np
# import os
# import sys
# import matplotlib.pyplot as plt
# import statsmodels.api as sm
# from statsmodels.tsa.ardl import ARDL, ardl_select_order
# from scipy.stats import jarque_bera
# import statsmodels.stats.api as sms

# # 1. Setup Output
# output_dir = "multivariate_ts/ARDL_output"
# os.makedirs(output_dir, exist_ok=True)
# output_file = os.path.join(output_dir, "ARDL_results_summary.txt")

# # 2. Load and Prepare Data
# df = pd.read_csv("data/Multivariate_data_new.csv")
# data = df[['Unemployment', 'GDP', 'ln_Inflation', 'Labour Cost Index']].dropna()

# # --- 1. Optimal Lag Selection ---
# max_lag = 4
# sel = ardl_select_order(
#     data['Unemployment'], max_lag,
#     data[['GDP', 'ln_Inflation', 'Labour Cost Index']], max_lag,
#     ic='aic', trend='c'
# )
# results = sel.model.fit()

# # --- 2. Align Data for Diagnostics ---
# resids = results.resid
# n_obs = len(resids)
# raw_exog = data[['GDP', 'ln_Inflation', 'Labour Cost Index']].iloc[-n_obs:].values
# diag_exog = sm.add_constant(raw_exog)

# # --- 3. Residual Diagnostics ---
# lb_test = sms.acorr_ljungbox(resids, lags=[max_lag], return_df=True)
# lb_p = lb_test['lb_pvalue'].values[0]
# jb_p = jarque_bera(resids)[1]
# arch_p = sms.het_arch(resids)[1]
# bp_p = sms.het_breuschpagan(resids, diag_exog)[1]

# # --- 4. Process Summary (Removing Date/Time) ---
# full_summary = results.summary()
# summary_str = full_summary.as_text()

# # Logic to remove the lines containing 'Date:' and 'Time:'
# clean_summary_lines = [
#     line for line in summary_str.split('\n') 
#     if "Date:" not in line and "Time:" not in line
# ]
# clean_summary = "\n".join(clean_summary_lines)

# def get_stars(p):
#     if p < 0.01: return "***"
#     if p < 0.05: return "**"
#     if p < 0.1: return "*"
#     return ""

# # --- 5. Generate and Save Output ---
# class Logger(object):
#     def __init__(self):
#         self.terminal = sys.stdout
#         self.log = open(output_file, "w")
#     def write(self, message):
#         self.terminal.write(message)
#         self.log.write(message)
#     def flush(self):
#         pass

# sys.stdout = Logger()

# print("\n" + "=" * 65)
# print("             ARDL FINAL MODEL SUMMARY")
# print("=" * 65)
# print(f"AR Lags:        {sel.ar_lags}")
# print(f"DL Lags:        {sel.dl_lags}")
# print(f"Observations:   {n_obs}")

# # Add F-Statistic manually
# try:
#     # We use the wald_test to force an F-statistic calculation
#     # testing all variables except the constant
#     k_vars = len(results.params)
#     hypotheses = np.eye(k_vars)
#     if 'const' in results.params.index:
#         idx = results.params.index.get_loc('const')
#         hypotheses = np.delete(hypotheses, idx, axis=0)
    
#     wald = results.wald_test(hypotheses)
#     f_stat = float(wald.fvalue)
#     f_p = float(wald.pvalue)
#     print(f"F-statistic:    {f_stat:.4f} {get_stars(f_p)}")
#     print(f"Prob(F-stat):   {f_p:.4f}")
# except Exception:
#     print("F-statistic:    See Individual P-values for significance")


# print("-" * 65)
# print(clean_summary)
# print("-" * 65)


# print("-" * 75)
# print(f"{'Variable':<25} | {'Coef':>10} | {'P-Value':>8} | {'Signif'}")
# print("-" * 75)

# # Loop through parameters to add stars
# for name, coef in results.params.items():
#     pval = results.pvalues[name]
#     stars = get_stars(pval)
#     print(f"{name:<25} | {coef:>10.4f} | {pval:>8.4f} | {stars}")

# print("RESIDUAL DIAGNOSTICS (Target: p > 0.05)")
# print(f"Serial Corr (Ljung-Box): {lb_p:.4f} {'[PASS]' if lb_p > 0.05 else '[FAIL]'}")
# print(f"Normality (JB):          {jb_p:.4f} {'[PASS]' if jb_p > 0.05 else '[FAIL]'}")
# print(f"ARCH Effect:             {arch_p:.4f} {'[PASS]' if arch_p > 0.05 else '[FAIL]'}")
# print(f"Breusch-Pagan:           {bp_p:.4f} {'[PASS]' if bp_p > 0.05 else '[FAIL]'}")
# print("-" * 65)
# print("Significance Legend: *** p<0.01, ** p<0.05, * p<0.1")
# print("=" * 65)

# # --- 6. Stability Plot (CUSUM) ---
# try:
#     endog_c = data['Unemployment'].iloc[-n_obs:]
#     res_rls = sm.RecursiveLS(endog_c, diag_exog).fit()
#     fig = res_rls.plot_cusum()
#     fig.suptitle("CUSUM Test for Structural Stability", y=1.01)
#     plt.tight_layout()
#     plt.savefig(os.path.join(output_dir, "cusum_plot.png"), dpi=150, bbox_inches='tight')
# except Exception as e:
#     print(f"\n[Note] CUSUM plot skipped: {e}")

# sys.stdout.log.close()
# sys.stdout = sys.stdout.terminal
# print(f"\nAll clean! Report saved to: {output_file}")

# # --- 2. Calculate Diagnostic Data ---
# # Assuming 'resids' is defined from your ARDL model run
# test_lags = [12, 24, 36, 48]
# table_data = []

# for lag in test_lags:
#     # Ljung-Box test for Autocorrelation
#     lb_p = sms.acorr_ljungbox(resids, lags=[lag], return_df=True)['lb_pvalue'].values[0]
    
#     # ARCH-LM test for Heteroskedasticity
#     arch_p = sms.het_arch(resids, nlags=lag)[1]
    
#     # Logic: If p-value < 0.05, then the effect EXISTS (Yes)
#     autocorr_exists = "Yes" if lb_p < 0.05 else "No"
#     arch_exists = "Yes" if arch_p < 0.05 else "No"
    
#     table_data.append([lag, f"{lb_p:.4f}", autocorr_exists, f"{arch_p:.4f}", arch_exists])

# # --- 3. Create the PNG Image ---
# def generate_exact_aspect_png(data, save_path):
#     # Set figure size to be wide like the screenshot
#     fig, ax = plt.subplots(figsize=(12, 5)) 
#     ax.axis('off')

#     col_labels = ['Lag', 'LB p-val', 'Autocorr?', 'ARCH p-val', 'ARCH?']
    
#     # Create Table
#     table = ax.table(
#         cellText=data, 
#         colLabels=col_labels, 
#         loc='center', 
#         cellLoc='center'
#     )

#     # Styling to match your screenshot
#     header_color = '#e6f2ff' # Light blue/cyan tint
    
#     table.auto_set_font_size(False)
#     table.set_fontsize(13)
#     table.scale(1, 3.2) # High vertical scale for that "roomy" cell look

#     for (row, col), cell in table.get_celld().items():
#         # Set border thickness
#         cell.set_linewidth(1.2)
        
#         # Header Row
#         if row == 0:
#             cell.set_facecolor(header_color)
#             cell.get_text().set_weight('normal')
#         # Data Rows
#         else:
#             cell.set_facecolor('white')
            
#     # Save with high resolution for your thesis
#     plt.savefig(save_path, dpi=300, bbox_inches='tight')
#     plt.close()

# png_path = os.path.join(output_dir, "ARDL_Diagnostic_Report.png")
# generate_exact_aspect_png(table_data, png_path)


import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import statsmodels.api as sm
from statsmodels.tsa.ardl import ardl_select_order
from scipy.stats import jarque_bera
import statsmodels.stats.api as sms
 

output_dir = "multivariate_ts/ARDL_output"
os.makedirs(output_dir, exist_ok=True)
output_file = os.path.join(output_dir, "ARDL_results_summary.txt")
 
df = pd.read_csv("data/Multivariate_data_new.csv")
 
# Build a proper quarterly DatetimeIndex
df['Date_dt'] = pd.PeriodIndex(df['Date'], freq='Q').to_timestamp()
df = df.set_index('Date_dt')
 
full_data = df[['Unemployment', 'GDP', 'ln_Inflation', 'Labour Cost Index']].dropna()
 
# Split: train = 2000-Q1 to 2023-Q4 | test = 2024-Q1 to 2025-Q4
train_data = full_data.loc[:'2023-12-31']
test_data  = full_data.loc['2024-01-01':]
 
FORECAST_H = len(test_data)
print(f"Train: {len(train_data)} obs ({train_data.index[0].date()} → {train_data.index[-1].date()})")
print(f"Test:  {len(test_data)} obs  ({test_data.index[0].date()} → {test_data.index[-1].date()})")
print(f"Forecast horizon: {FORECAST_H} quarters")
 

# 3. OPTIMAL LAG SELECTION & MODEL FIT  (train only)
max_lag = 4
sel = ardl_select_order(
    train_data['Unemployment'], max_lag,
    train_data[['GDP', 'ln_Inflation', 'Labour Cost Index']], max_lag,
    ic='aic', trend='c'
)
results = sel.model.fit()

# 4. ALIGN DATA FOR DIAGNOSTICS
resids    = results.resid
n_obs     = len(resids)
raw_exog  = train_data[['GDP', 'ln_Inflation', 'Labour Cost Index']].iloc[-n_obs:].values
diag_exog = sm.add_constant(raw_exog)

# 5. RESIDUAL DIAGNOSTICS
lb_test = sms.acorr_ljungbox(resids, lags=[max_lag], return_df=True)
lb_p    = lb_test['lb_pvalue'].values[0]
jb_p    = jarque_bera(resids)[1]
arch_p  = sms.het_arch(resids)[1]
bp_p    = sms.het_breuschpagan(resids, diag_exog)[1]
 
# 6. LONG-RUN COEFFICIENTS  (manual calculation)
params    = results.params
exog_vars = ['GDP', 'ln_Inflation', 'Labour Cost Index']
 
ar_params = [v for v in params.index if v.startswith('Unemployment.')]
sum_ar    = params[ar_params].sum()
lr_denom  = 1 - sum_ar
 
lr_coeffs = {}
for var in exog_vars:
    xl_params       = [v for v in params.index if v.startswith(var + '.') or v == var]
    lr_coeffs[var]  = params[xl_params].sum() / lr_denom
 
# 7. PROCESS SUMMARY STRING  (remove Date/Time lines)
full_summary = results.summary()
summary_str  = full_summary.as_text()
clean_summary = "\n".join(
    line for line in summary_str.split('\n')
    if "Date:" not in line and "Time:" not in line
)
 
def get_stars(p):
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.1:  return "*"
    return ""
 
# 8. GENERATE & SAVE TEXT REPORT 
class Logger(object):
    def __init__(self):
        self.terminal = sys.stdout
        self.log      = open(output_file, "w")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    def flush(self):
        pass
 
sys.stdout = Logger()
 
print("\n" + "=" * 65)
print("             ARDL FINAL MODEL SUMMARY")
print("=" * 65)
print(f"AR Lags:        {sel.ar_lags}")
print(f"DL Lags:        {sel.dl_lags}")
print(f"Observations:   {n_obs}")
 
try:
    k_vars     = len(results.params)
    hypotheses = np.eye(k_vars)
    if 'const' in results.params.index:
        idx        = results.params.index.get_loc('const')
        hypotheses = np.delete(hypotheses, idx, axis=0)
    wald  = results.wald_test(hypotheses)
    f_stat = float(wald.fvalue)
    f_p    = float(wald.pvalue)
    print(f"F-statistic:    {f_stat:.4f} {get_stars(f_p)}")
    print(f"Prob(F-stat):   {f_p:.4f}")
except Exception:
    print("F-statistic:    See Individual P-values for significance")
 
print("-" * 65)
print(clean_summary)
print("-" * 65)
 
print("-" * 75)
print(f"{'Variable':<25} | {'Coef':>10} | {'P-Value':>8} | {'Signif'}")
print("-" * 75)
for name, coef in results.params.items():
    pval  = results.pvalues[name]
    stars = get_stars(pval)
    print(f"{name:<25} | {coef:>10.4f} | {pval:>8.4f} | {stars}")
 
print("\nLONG-RUN COEFFICIENTS:")
print(f"  {'Variable':<25} {'LR Coefficient':>15}")
print(f"  {'-'*40}")
for var, coef in lr_coeffs.items():
    print(f"  {var:<25} {coef:>15.4f}")
print(f"\n  AR sum: {sum_ar:.4f}  |  LR denominator (1 - AR sum): {lr_denom:.4f}")
 
print("\nRESIDUAL DIAGNOSTICS (Target: p > 0.05)")
print(f"Serial Corr (Ljung-Box): {lb_p:.4f} {'[PASS]' if lb_p > 0.05 else '[FAIL]'}")
print(f"Normality (JB):          {jb_p:.4f} {'[PASS]' if jb_p > 0.05 else '[FAIL]'}")
print(f"ARCH Effect:             {arch_p:.4f} {'[PASS]' if arch_p > 0.05 else '[FAIL]'}")
print(f"Breusch-Pagan:           {bp_p:.4f} {'[PASS]' if bp_p > 0.05 else '[FAIL]'}")
print("-" * 65)
print("Significance Legend: *** p<0.01, ** p<0.05, * p<0.1")
print("=" * 65)

# 9. CUSUM STABILITY PLOT 
try:
    endog_c = train_data['Unemployment'].iloc[-n_obs:]
    res_rls = sm.RecursiveLS(endog_c, diag_exog).fit()
    fig     = res_rls.plot_cusum()
    fig.suptitle("CUSUM Test for Structural Stability", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cusum_plot.png"), dpi=150, bbox_inches='tight')
    plt.close()
except Exception as e:
    print(f"\n[Note] CUSUM plot skipped: {e}")
 
sys.stdout.log.close()
sys.stdout = sys.stdout.terminal
print(f"\nAll clean! Report saved to: {output_file}")

# 10. DIAGNOSTIC LAGS TABLE 
test_lags  = [12, 24, 36, 48]
table_data = []
for lag in test_lags:
    lb_p_lag   = sms.acorr_ljungbox(resids, lags=[lag], return_df=True)['lb_pvalue'].values[0]
    arch_p_lag = sms.het_arch(resids, nlags=lag)[1]
    table_data.append([
        lag,
        f"{lb_p_lag:.4f}",   "Yes" if lb_p_lag   < 0.05 else "No",
        f"{arch_p_lag:.4f}", "Yes" if arch_p_lag  < 0.05 else "No"
    ])
 
def generate_exact_aspect_png(data, save_path):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis('off')
    col_labels = ['Lag', 'LB p-val', 'Autocorr?', 'ARCH p-val', 'ARCH?']
    table = ax.table(cellText=data, colLabels=col_labels, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    table.scale(1, 3.2)
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(1.2)
        if row == 0:
            cell.set_facecolor('#e6f2ff')
            cell.get_text().set_weight('normal')
        else:
            cell.set_facecolor('white')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
 
generate_exact_aspect_png(
    table_data,
    os.path.join(output_dir, "ARDL_Diagnostic_Report.png")
)

# 11. FORECAST GENERATION & PLOT
try:
    import matplotlib.dates as mdates

    # 1. Generate out-of-sample forecast
    exog_test = test_data[['GDP', 'ln_Inflation', 'Labour Cost Index']]
    
    # We use get_prediction. 'exog_oos' must match the length of the forecast steps
    pred_obj = results.get_prediction(start=test_data.index[0], end=test_data.index[-1], exog_oos=exog_test)
    forecast_mean = pred_obj.predicted_mean
    forecast_ci   = pred_obj.conf_int(alpha=0.05)

    # 2. Plotting
    plt.figure(figsize=(12, 6))
    
    # Plot history (last 5 years for context)
    history_plot = train_data['Unemployment']
    plt.plot(history_plot.index, history_plot, label='Historical (Train)', color='black')
    
    # Plot actual test data
    plt.plot(test_data.index, test_data['Unemployment'], label='Actual (Test)', color='black',)
    
    # Plot forecast
    plt.plot(forecast_mean.index, forecast_mean, label='ARDL Forecast', color='red', linestyle='--', linewidth=2)
    
    # Plot Confidence Interval
    plt.fill_between(forecast_mean.index, 
                     forecast_ci.iloc[:, 0], 
                     forecast_ci.iloc[:, 1], 
                     color='red', alpha=0.15, label='95% Conf. Interval')

    # 3. Formatting (Fixed for YYYY-Q)
    plt.title("ARDL Model: Out-of-Sample Forecast (2024-2025)", fontsize=14, fontweight='bold')
    plt.ylabel("Unemployment Rate (%)", fontsize=12)
    
    ax = plt.gca()
    
    # Locator: Show a tick for every 2nd quarter (6 months)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    
    # Formatter: Custom function to turn date into YYYY-Q
    def format_quarter(x, pos):
        dt = mdates.num2date(x)
        if dt.year%2==0:
            return f"{dt.year}"
        else:
            return ""

    ax.xaxis.set_major_formatter(ticker.FuncFormatter(format_quarter))
    
    plt.legend(loc='upper left')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    forecast_path = os.path.join(output_dir, "ARDL_Forecast_Plot.png")
    plt.savefig(forecast_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Accuracy Metrics
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    rmse = np.sqrt(mean_squared_error(test_data['Unemployment'], forecast_mean))
    mae = mean_absolute_error(test_data['Unemployment'], forecast_mean)
    
    print("\nFORECAST ACCURACY:")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE:  {mae:.4f}")

except Exception as e:
    print(f"\n[Error] Forecast generation failed: {e}")

# 12. HORIZONTAL FORECAST ACCURACY TABLE (PNG)
try:
    from sklearn.metrics import mean_squared_error, mean_absolute_error

    # 1. Metric Calculations
    actual = test_data['Unemployment'].values
    pred = forecast_mean.values

    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    mape = np.mean(np.abs((actual - pred) / actual)) * 100
    
    # MASE: MAE of forecast / MAE of in-sample naive 1-step forecast
    naive_in_sample_mae = np.mean(np.abs(np.diff(train_data['Unemployment'])))
    mase = mae / naive_in_sample_mae

    # 2. Prepare Data for Horizontal Layout
    # Format: [Model Name, RMSE, MAE, MAPE (%), MASE]
    accuracy_row = [
        "ARDL Model", 
        f"{rmse:.4f}", 
        f"{mae:.4f}", 
        f"{mape:.2f}%", 
        f"{mase:.4f}"
    ]
    col_labels = ['Model', 'RMSE', 'MAE', 'MAPE (%)', 'MASE']

    # 3. Create the PNG
    fig, ax = plt.subplots(figsize=(14, 2)) # Wide and short aspect ratio
    ax.axis('off')

    table = ax.table(
        cellText=[accuracy_row], 
        colLabels=col_labels, 
        loc='center', 
        cellLoc='center'
    )

    # 4. Styling to match your screenshot
    header_color = '#e6f2ff' # Light blue/cyan tint
    
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    table.scale(1, 4.0) # High vertical scale for that roomy look

    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(1.5) # Thicker borders
        
        # Header Row
        if row == 0:
            cell.set_facecolor(header_color)
            cell.get_text().set_weight('normal') # Non-bold headers like your sample
        # Data Row
        else:
            cell.set_facecolor('white')

    accuracy_path = os.path.join(output_dir, "ARDL_Accuracy_Metrics.png")
    plt.savefig(accuracy_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Accuracy table saved: {accuracy_path}")

except Exception as e:
    print(f"\n[Error] Horizontal accuracy table failed: {e}")