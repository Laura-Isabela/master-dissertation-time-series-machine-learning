import pandas as pd
import os
import numpy as np
from statsmodels.tsa.vector_ar.vecm import VECM
import matplotlib.pyplot as plt
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox

# 1. Setup Output
output_dir = "multivariate_ts/VECM_output"
os.makedirs(output_dir, exist_ok=True)

# 2. Load and Prepare Data
df = pd.read_csv("data/Multivariate_data_new.csv")

# Ensure variables are processed (using the Log-Diff you created for I(1))
# We test levels of the I(1) variables for Cointegration
data = df[['Unemployment', 'GDP', 'ln_Inflation', 'Labour Cost Index']].dropna()

df['Quarter'] = pd.to_datetime(df['Date']).dt.quarter
df['S1'] = (df['Quarter'] == 1).astype(int)
df['S2'] = (df['Quarter'] == 2).astype(int)
df['S3'] = (df['Quarter'] == 3).astype(int)
# S4 is the 'base' quarter (omitted)

# Define seasonal dummies list for later use
seasonal_dummies = df[['S1', 'S2', 'S3']]

exog_dummies = seasonal_dummies.loc[data.index]

# 1. Initialize the VECM
# k_ar_diff = optimal_lag - 1 (So 10 - 1 = 9)
# coint_rank = 2 (As found in your test)
# deterministic = "co" (Constant inside the cointegration equation)
initial_vecm = VECM(data, 
                  exog=exog_dummies, 
                  k_ar_diff=4, 
                  coint_rank=2, 
                  deterministic="co")

# 2. Fit the model
vecm_res = initial_vecm.fit()

target_variable = 'Unemployment'
target_idx = data.columns.get_loc(target_variable)

# Plot residuals to find outliers
# 1. Extract residuals for the Unemployment equation
# residuals has shape (T, K), we want the target_idx (Unemployment)
resid = vecm_res.resid[:, target_idx]

# 2. Get the dates for the x-axis 
# We skip the initial lags (k_ar) to match residual length
dates = df['Date'].iloc[vecm_res.k_ar:]

# 3. Create the Plot
plt.figure(figsize=(12, 6))
plt.plot(dates, resid, label='Unemployment Residuals', color='red')
plt.axhline(0, color='black', linestyle='--')
plt.title('VECM Residuals for Unemployment')
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/{'3.VECM Unemployment Residuals.png'}", bbox_inches='tight', dpi=200)

#add dummy variables
df['D_Crisis'] = 0
df.loc[df['Date'].isin(['2010-Q3', '2010-Q4']), 'D_Crisis'] = 1

df['D_Covid'] = 0
# # The 2020 lockdown spike
df.loc[df['Date'].isin(['2020-Q1', '2020-Q2']), 'D_Covid'] = 1

# 2. Update your Exogenous variable list
# We combine the seasonal dummies with our new pulse dummies
pulse_dummies = df[['D_Crisis', 'D_Covid']]
exog_all = pd.concat([exog_dummies, pulse_dummies.loc[data.index]], axis=1)

#exog_all = pulse_dummies.loc[data.index]

final_vecm = VECM(data, 
                        exog=exog_all, 
                        k_ar_diff=3, # Using 4 lags total (k-1=3)
                        coint_rank=2, 
                        deterministic="co")

vecm_res = final_vecm.fit()

# 3. Print the results
# --- 3. SAVE FULL SUMMARY ---
with open(f"{output_dir}/vecm_summary.txt", "w") as f:
    f.write(str(vecm_res.summary()))

# 4. Save the Alpha and Beta matrices (Long-run and Speed of Adjustment)
# Beta = Long run coefficients
# Alpha = Speed of adjustment
print("\n--- Long-run Coefficients (Beta) ---")
print(vecm_res.beta)

print("\n--- Speed of Adjustment (Alpha) ---")
print(vecm_res.alpha)

# --- 4. FUNCTION TO SAVE MATRICES AS PNG TABLES ---
def save_matrix_as_png(matrix_data, row_names, col_names, title, filename):
    # Ensure the row_names match the matrix height to avoid ValueError
    if len(row_names) != matrix_data.shape[0]:
        # Fallback: create generic names if there is a mismatch
        row_names = [f"Row {i+1}" for i in range(matrix_data.shape[0])]
    
    df_mat = pd.DataFrame(np.round(matrix_data, 4), index=row_names, columns=col_names)
    
    fig, ax = plt.subplots(figsize=(12, len(df_mat)*0.8 + 1.5))
    ax.axis('off')
    ax.set_title(title, fontweight='bold', fontsize=14, pad=20)
    
    tbl = ax.table(cellText=df_mat.values, 
                   rowLabels=df_mat.index, 
                   colLabels=df_mat.columns, 
                   loc='center', cellLoc='center')
    
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.2, 2.5)
    
    # Styling
    for (i, j), cell in tbl.get_celld().items():
        if i == 0 or j == -1: # Header and Row Index
            cell.set_text_props(weight='bold')
            cell.set_facecolor('#e6f2ff')
            
    plt.savefig(f"{output_dir}/{filename}", bbox_inches='tight', dpi=200)
    plt.close()

# --- 5. GENERATE AND SAVE TABLES ---

# Beta (Long-Run Coefficients)
# Rows = Variables, Columns = Cointegrating Equations (CE1, CE2)
beta_cols = [f'Equat. {i+1}' for i in range(vecm_res.beta.shape[1])]

# Beta Matrix: Usually has (Variables + 1 Constant)
# We use the variable names + 'Intercept'
beta_rows = list(data.columns) + ['Intercept']
alpha_rows = list(data.columns)
save_matrix_as_png(vecm_res.beta, 
                   row_names=alpha_rows, 
                   col_names=beta_cols, 
                   title="Beta (β) - Long-Run Cointegrating Coefficients", 
                   filename="2.vecm_beta_matrix.png")

# Alpha Matrix: Only has the Variables
save_matrix_as_png(vecm_res.alpha, 
                   row_names=alpha_rows, 
                   col_names=beta_cols, 
                   title="Alpha (α) - Speed of Adjustment Coefficients", 
                   filename="1.vecm_alpha_matrix.png")

print(f"Tables successfully generated in {output_dir}")



# --- 3. GENERATE REPORT ---
lines = []
lines.append(f"VECM Empirical Results (Target: {target_variable})")
lines.append("=" * 70)

# A. LONG-RUN (BETA) - Showing Equation 1
lines.append("SECTION 1: LONG-RUN RELATIONSHIPS (BETA)")
lines.append("-" * 70)
lines.append(f"{'Variable':<20} {'Coefficient':<15} {'t-stat':<10}")

# We report the first cointegrating vector (Equation 1)
# Statsmodels doesn't always provide t-stats for Beta easily, 
# so we extract coefficients and standard errors where available.
for i, name in enumerate(data.columns):
    coef = vecm_res.beta[i, 0]
    # Note: Normalized variables (usually the first) don't have SEs
    lines.append(f"{name:<20} {coef:>12.4f}")

if vecm_res.det_coef_coint.size > 0:
    lines.append(f"{'@constant':<20} {vecm_res.det_coef_coint[0, 0]:>12.4f}")

# B. SHORT-RUN (ALPHA & GAMMA)
lines.append("\nSECTION 2: SHORT-RUN DYNAMICS & ERROR CORRECTION")
lines.append("-" * 70)

# 1. Error Correction Terms (Alpha)
for r_idx in range(2): # For Rank = 2
    a_val = vecm_res.alpha[target_idx, r_idx]
    a_t = vecm_res.tvalues_alpha[target_idx, r_idx]
    stars = "***" if abs(a_t) > 2.58 else "**" if abs(a_t) > 1.96 else "*" if abs(a_t) > 1.65 else ""
    lines.append(f"ECT-{r_idx+1} (Speed of Adj)  {a_val:>10.4f} {stars:<4} [{a_t:.2f}]")

# 2. Significant Short-Run Lags (Gamma) - Showing Lag 1 as example
lines.append("\nShort-Run Lagged Differences (Lag 1):")
for v_idx, v_name in enumerate(data.columns):
    g_val = vecm_res.gamma[target_idx, v_idx]
    g_t = vecm_res.tvalues_gamma[target_idx, v_idx]
    stars = "***" if abs(g_t) > 2.58 else "**" if abs(g_t) > 1.96 else ""
    lines.append(f"D({v_name}(-1)) {g_val:>18.4f} {stars:<4} [{g_t:.2f}]")

# C. DIAGNOSTICS
lines.append("\nSECTION 3: DIAGNOSTIC TESTS")
lines.append("-" * 70)

# Autocorrelation
white_test = vecm_res.test_whiteness(nlags=10)
lines.append(f"Residual Autocorrelation (Q): {white_test.test_statistic:.2f} [p={white_test.pvalue:.4f}]")

# Normality
norm_test = vecm_res.test_normality()
lines.append(f"Residual Normality (JB):      {norm_test.test_statistic:.2f} [p={norm_test.pvalue:.4f}]")

# Heteroscedasticity (ARCH Test on target residuals)
lm, lm_p, _, _ = het_arch(vecm_res.resid[:, target_idx])
lines.append(f"ARCH Effect (Hetero):         {lm:.2f} [p={lm_p:.4f}]")

lines.append("=" * 70)

resid = vecm_res.resid[:, target_idx]
actual = data['Unemployment'].iloc[vecm_res.k_ar:] # Match lengths
rss = np.sum(resid**2)
tss = np.sum((actual - np.mean(actual))**2)
r_sq = 1 - (rss/tss)

lines.append(f"R-squared:                    {r_sq:.4f}")

# Save to file
with open(f"{output_dir}/4.VECM_Academic_Report.txt", "w") as f:
    f.write("\n".join(lines))

print("Academic Report generated in vecm_output/VECM_Academic_Report.txt")


import matplotlib.pyplot as plt

# 1. Initialize IRF for 10 periods (2.5 years of quarterly data)
# Orthogonalized IRF (orth=True) is used to account for the fact that 
# variables in the system can affect each other simultaneously.
irf = vecm_res.irf(periods=10)

# 3. Plot Response of Unemployment to GDP Growth Shock
# This tests Okun's Law: Does growth reduce unemployment in Romania?
fig1 = irf.plot(impulse='GDP', response='Unemployment', orth=True)
for ax in fig1.get_axes():
    ax.axhline(0, color='red', linestyle='--', linewidth=1)
fig1.suptitle("Response of Unemployment to a 1% GDP Growth Shock", fontsize=14, fontweight='bold')
fig1.savefig(f"{output_dir}/6.IRF_GDP_to_Unemployment.png", dpi=300, bbox_inches='tight')

# 4. Plot Response of Unemployment to Inflation Shock
# This tests the Phillips Curve relationship.
fig2 = irf.plot(impulse='ln_Inflation', response='Unemployment', orth=True)
for ax in fig2.get_axes():
    ax.axhline(0, color='red', linestyle='--', linewidth=1)
fig2.suptitle("Response of Unemployment to an Inflation Shock", fontsize=14, fontweight='bold')
fig2.savefig(f"{output_dir}/7.IRF_Inflation_to_Unemployment.png", dpi=300, bbox_inches='tight')

# 5. Plot the full IRF Matrix (Optional but good for Appendix)
# This shows every variable's reaction to every other variable.
fig_all = irf.plot(orth=True)
fig_all.savefig(f"{output_dir}/8.IRF_Full_Matrix.png", dpi=300, bbox_inches='tight')



from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Extract Actual and Fitted values for Unemployment
# Note: VECM fitted values start after the lag period (k_ar)
actual = data['Unemployment'].iloc[vecm_res.k_ar:].values
fitted = vecm_res.fittedvalues[:, target_idx]

# 2. Calculate Standard Metrics
rmse = np.sqrt(mean_squared_error(actual, fitted))
mae = mean_absolute_error(actual, fitted)
mape = np.mean(np.abs((actual - fitted) / actual)) * 100

# 3. Calculate MASE (Mean Absolute Scaled Error)
# MASE = MAE / (MAE of a naive one-step persistence forecast on the training data)
naive_forecast_errors = np.abs(np.diff(data['Unemployment'].values))
mase_denominator = np.mean(naive_forecast_errors)
mase = mae / mase_denominator

# 4. Organize into a DataFrame
metrics_df = pd.DataFrame({
    'Metric': ['RMSE', 'MAE', 'MAPE (%)', 'MASE'],
    'Value': [round(rmse, 4), round(mae, 4), f"{round(mape, 2)}%", round(mase, 4)]
})

# 5. Save as PNG Table
def save_metrics_png(df_res, filename):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.axis('off')
    ax.set_title("VECM Predictive Performance (Unemployment)", fontweight='bold', pad=10)
    
    tbl = ax.table(cellText=df_res.values, colLabels=df_res.columns, loc='center', cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.2, 2.0)
    
    for (i, j), cell in tbl.get_celld().items():
        if i == 0:
            cell.set_facecolor('#e6f2ff')
            cell.set_text_props(weight='bold')
            
    plt.savefig(f"{output_dir}/{filename}", bbox_inches='tight', dpi=200)
    plt.close()

save_metrics_png(metrics_df, "5.VECM_Performance_Metrics.png")
print(metrics_df)



png_path = os.path.join(output_dir, "9.VECM_Diagnostic_Lags_Table.png")

# --- 2. Extract Target Residuals ---
# Using target_idx for Unemployment from your VECM results
target_variable = 'Unemployment'
target_idx = data.columns.get_loc(target_variable)
vecm_resid = vecm_res.resid[:, target_idx]

# --- 3. Calculate Diagnostic Data ---
test_lags = [12, 24, 36, 48]
table_data = []

for lag in test_lags:
    # Ljung-Box test for Autocorrelation
    lb_result = acorr_ljungbox(vecm_resid, lags=[lag], return_df=True)
    lb_p = lb_result['lb_pvalue'].values[0]
    
    # ARCH-LM test for Heteroskedasticity
    # het_arch returns (lm_stat, pvalue, f_stat, f_pvalue)
    _, arch_p, _, _ = het_arch(vecm_resid, nlags=lag)
    
    # Logic: If p-value < 0.05, then the effect EXISTS (Yes)
    autocorr_exists = "Yes" if lb_p < 0.05 else "No"
    arch_exists = "Yes" if arch_p < 0.05 else "No"
    
    table_data.append([lag, f"{lb_p:.4f}", autocorr_exists, f"{arch_p:.4f}", arch_exists])

# --- 4. Create the PNG Image (Matches your requested format) ---
def generate_vecm_diagnostic_png(data_list, save_path):
    fig, ax = plt.subplots(figsize=(12, 5)) 
    ax.axis('off')

    col_labels = ['Lag', 'LB p-val', 'Autocorr?', 'ARCH p-val', 'ARCH?']
    
    table = ax.table(
        cellText=data_list, 
        colLabels=col_labels, 
        loc='center', 
        cellLoc='center'
    )

    # Styling to match your previous tables
    header_color = '#e6f2ff' # Light blue tint used in your matrix code
    
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 3.2) # High vertical scale for the roomy look

    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(1.2)
        
        # Header Row Styling
        if row == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(weight='bold')
        # Data Row Styling
        else:
            cell.set_facecolor('white')
            
    plt.title(f"VECM Residual Diagnostics: {target_variable}", fontsize=14, fontweight='bold', pad=25)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

# Execute
generate_vecm_diagnostic_png(table_data, png_path)

print(f"VECM Diagnostic Table saved to: {png_path}")