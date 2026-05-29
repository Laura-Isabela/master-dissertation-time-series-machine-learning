# import pandas as pd
# import os
# import numpy as np
# from statsmodels.tsa.vector_ar.vecm import VECM
# from statsmodels.tsa.vector_ar.svar_model import SVAR
# import matplotlib.pyplot as plt
# from statsmodels.stats.diagnostic import het_arch
# from sklearn.metrics import mean_squared_error, mean_absolute_error

# # 1. Setup Output
# output_dir = "multivariate_ts/SVCM_output_Final"
# os.makedirs(output_dir, exist_ok=True)

# # 2. Load and Prepare Data
# df = pd.read_csv("data/Multivariate_data_new.csv")

# # Clean Date Parsing (Fixes the DateParseError)
# df['Date_dt'] = pd.PeriodIndex(df['Date'], freq='Q').to_timestamp()

# # 3. Define the Structural Ordering
# # Ordering: GDP -> ln_Inflation -> Labour Cost Index -> Unemployment
# # This ensures Unemployment reacts to shocks in all other variables contemporaneously.
# target_cols = ['GDP', 'ln_Inflation', 'Labour Cost Index', 'Unemployment']
# data = df[target_cols].dropna()

# # 4. Create winning dummies from your Grid Search
# df['Quarter'] = df['Date_dt'].dt.quarter
# exog_vars = pd.DataFrame(index=df.index)
# exog_vars['S1'] = (df['Quarter'] == 1).astype(int)
# exog_vars['S2'] = (df['Quarter'] == 2).astype(int)
# exog_vars['S3'] = (df['Quarter'] == 3).astype(int)
# exog_vars['D_Austerity'] = df['Date'].isin(['2010-Q3', '2010-Q4']).astype(int)
# exog_vars['D_Covid'] = df['Date'].isin(['2020-Q1', '2020-Q2']).astype(int)

# exog_final = exog_vars.loc[data.index]

# # 1. Fit the VECM Base
# vecm_model = VECM(data, exog=exog_final, k_ar_diff=3, coint_rank=2, deterministic="co")
# vecm_res = vecm_model.fit()

# # 2. Fit the SVAR Component (Structural identification)
# # We increase maxiter and use 'nm' to handle the convergence failure
# A = np.array([
#     [1, 0, 0, 0],
#     ['E', 1, 0, 0],
#     ['E', 'E', 1, 0],
#     ['E', 'E', 'E', 1]
# ])

# try:
#     # Use Nelder-Mead (nm) which is more robust than the default BFGS for macro data
#     svar_res = SVAR(vecm_res.resid, svar_type='A', A=A).fit(maxiter=20000, method='nm')
# except:
#     # Fallback if NM fails
#     svar_res = SVAR(vecm_res.resid, svar_type='A', A=A).fit(maxiter=20000)

# # 1. Define the target index for Unemployment (it's at index 3 in our SVCM order)
# target_idx = data.columns.get_loc('Unemployment')

# # 2. Calculate R-squared for the Unemployment equation
# # We use the residuals of the VECM base
# resid_target = vecm_res.resid[:, target_idx]
# actual_target = data['Unemployment'].iloc[vecm_res.k_ar:].values

# rss = np.sum(resid_target**2)
# tss = np.sum((actual_target - np.mean(actual_target))**2)
# r_sq = 1 - (rss / tss)

# # 3. Now you can safely run your Section 3 Diagnostic tests
# white_test = vecm_res.test_whiteness(nlags=10)
# norm_test = vecm_res.test_normality()
# lm, lm_p, _, _ = het_arch(vecm_res.resid[:, target_idx])

# # --- Now run your Consolidated Academic Report block ---

# # --- 1. DEFINE DIAGNOSTIC EXTRACTION ---
# # We calculate these to ensure they are available for the custom report
# white_test = vecm_res.test_whiteness(nlags=10)
# norm_test = vecm_res.test_normality()
# # ARCH test on the target variable (Unemployment) residuals
# lm, lm_p, _, _ = het_arch(vecm_res.resid[:, target_idx])

# # --- 2. SAFE STRUCTURAL SUMMARY FUNCTION ---
# def get_svar_summary_text(svar_results):
#     # Flatten the arrays to 1D to ensure indexing works regardless of shape
#     params = np.array(svar_results.params).flatten()
#     bse = np.array(svar_results.bse).flatten()
    
#     # Calculate t-stats and p-values
#     t_stats = params / bse
#     from scipy.stats import norm
#     p_values = (1 - norm.cdf(np.abs(t_stats))) * 2
    
#     summary_text = f"{'Structural Parameter':<30} {'Value':<12} {'t-stat':<10} {'p-value':<10}\n"
#     summary_text += "-" * 75 + "\n"
    
#     param_idx = 0
#     # A.shape[0] is rows, A.shape[1] is columns
#     for i in range(A.shape[0]):
#         for j in range(A.shape[1]):
#             # We are looking for the 'E' (estimated) slots
#             if A[i, j] == 'E':
#                 # Map names based on your target_cols order
#                 # A(j -> i) indicates variable j impacting variable i
#                 name = f"A({target_cols[j]} -> {target_cols[i]})"
                
#                 # Safely extract the scalar values
#                 val = float(params[param_idx])
#                 t = float(t_stats[param_idx])
#                 p = float(p_values[param_idx])
                
#                 stars = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
                
#                 summary_text += f"{name:<30} {val:>12.4f} {t:>10.2f} {p:>10.4f} {stars}\n"
#                 param_idx += 1
                
#     return summary_text

# # --- 3. CONSOLIDATED ACADEMIC REPORT ---
# with open(f"{output_dir}/SVCM_Complete_Academic_Report.txt", "w") as f:
#     f.write("======================================================================\n")
#     f.write("      STRUCTURAL VECTOR ERROR CORRECTION MODEL (SVCM) SUMMARY        \n")
#     f.write("======================================================================\n\n")
    
#     # PART 1: LONG RUN
#     f.write("SECTION 1: LONG-RUN RELATIONSHIPS (BETA) & SPEED OF ADJ (ALPHA)\n")
#     f.write("-" * 70 + "\n")
#     f.write("Note: These represent the equilibrium and correction speeds.\n\n")
#     f.write(str(vecm_res.summary()))
#     f.write("\n\n")
    
#     # PART 2: STRUCTURAL
#     f.write("SECTION 2: CONTEMPORANEOUS STRUCTURAL PARAMETERS (A-MATRIX)\n")
#     f.write("-" * 70 + "\n")
#     f.write("Note: Instant causal impacts identified via Recursive (Cholesky) logic.\n\n")
#     f.write(get_svar_summary_text(svar_res))
#     f.write("\n\n")
    
#     # PART 3: DIAGNOSTICS (The "Health" of the Model)
#     f.write("SECTION 3: DIAGNOSTIC TESTS (RESIDULL VALIDATION)\n")
#     f.write("-" * 70 + "\n")
#     f.write(f"{'Test':<30} {'Statistic':<12} {'p-value':<10} {'Result'}\n")
#     f.write("-" * 70 + "\n")
    
#     # Autocorrelation
#     auto_res = "PASSED" if white_test.pvalue > 0.05 else "FAILED"
#     f.write(f"{'Residual Autocorrelation (Q)':<30} {white_test.test_statistic:>12.2f} {white_test.pvalue:>10.4f} {auto_res}\n")
    
#     # Normality
#     norm_res = "PASSED" if norm_test.pvalue > 0.05 else "FAILED"
#     f.write(f"{'Residual Normality (JB)':<30} {norm_test.test_statistic:>12.2f} {norm_test.pvalue:>10.4f} {norm_res}\n")
    
#     # ARCH Effects
#     arch_res = "PASSED" if lm_p > 0.05 else "FAILED"
#     f.write(f"{'ARCH Effect (Hetero)':<30} {lm:>12.2f} {lm_p:>10.4f} {arch_res}\n")
    
#     f.write("-" * 70 + "\n")
#     f.write(f"R-squared (Target: {target_cols[target_idx]}): {r_sq:.4f}\n")
#     f.write("======================================================================\n")

# print(f"Full Consolidated SVCM Summary saved to {output_dir}")

# # 7. GENERATE STRUCTURAL IRFs
# # In SVCM, these are the 'Structural Impulse Responses'
# sirf = vecm_res.irf(periods=10)

# # 8. SAVE ACADEMIC REPORT & PERFORMANCE METRICS
# target_idx = data.columns.get_loc('Unemployment')
# actual = data['Unemployment'].iloc[vecm_res.k_ar:].values
# fitted = vecm_res.fittedvalues[:, target_idx]

# rmse = np.sqrt(mean_squared_error(actual, fitted))
# mae = mean_absolute_error(actual, fitted)
# mape = np.mean(np.abs((actual - fitted) / actual)) * 100

# with open(f"{output_dir}/SVCM_Report.txt", "w") as f:
#     f.write("STRUCTURAL VECM (SVCM) FINAL REPORT\n")
#     f.write("="*50 + "\n")
#     f.write(f"Autocorrelation p-value: {vecm_res.test_whiteness(nlags=10).pvalue:.4f}\n")
#     f.write(f"RMSE: {rmse:.4f}\n")
#     f.write(f"MAE:  {mae:.4f}\n")
#     f.write(f"MAPE: {mape:.2f}%\n")
#     f.write("\nCONTEMPORANEOUS STRUCTURAL MATRIX (A):\n")
#     f.write(str(svar_res.A))

# # 9. PLOT STRUCTURAL RESULTS
# fig1 = sirf.plot(impulse='GDP', response='Unemployment', orth=True)
# plt.suptitle("SVCM: Structural Impact of GDP on Unemployment", fontsize=12)
# plt.savefig(f"{output_dir}/SVCM_IRF_GDP.png", dpi=300)

# fig2 = sirf.plot(impulse='ln_Inflation', response='Unemployment', orth=True)
# plt.suptitle("SVCM: Structural Impact of Inflation on Unemployment", fontsize=12)
# plt.savefig(f"{output_dir}/SVCM_IRF_Inflation.png", dpi=300)

# plt.show()

# print(f"SVCM Analysis complete. All outputs saved in {output_dir}")






# import pandas as pd
# import os
# import numpy as np
# from scipy import stats
# from statsmodels.tsa.vector_ar.vecm import VECM
# from statsmodels.tsa.vector_ar.svar_model import SVAR
# import matplotlib.pyplot as plt
# from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
# from sklearn.metrics import mean_squared_error, mean_absolute_error
# from scipy.stats import norm

# # 1. Setup Output
# output_dir = "multivariate_ts/SVCM_output_Final"
# os.makedirs(output_dir, exist_ok=True)

# # 2. Load and Prepare Data (Simplified for brevity, use your loading logic)
# df = pd.read_csv("data/Multivariate_data_new.csv")
# df['Date_dt'] = pd.PeriodIndex(df['Date'], freq='Q').to_timestamp()
# target_cols = ['GDP', 'ln_Inflation', 'Labour Cost Index', 'Unemployment']
# data = df[target_cols].dropna()

# # 3. Create Exogenous Dummies
# df['Quarter'] = df['Date_dt'].dt.quarter
# exog_vars = pd.DataFrame(index=df.index)
# exog_vars['S1'] = (df['Quarter'] == 1).astype(int)
# exog_vars['S2'] = (df['Quarter'] == 2).astype(int)
# exog_vars['S3'] = (df['Quarter'] == 3).astype(int)
# exog_vars['D_Austerity'] = df['Date'].isin(['2010-Q3', '2010-Q4']).astype(int)
# exog_vars['D_Covid'] = df['Date'].isin(['2020-Q1', '2020-Q2']).astype(int)
# exog_final = exog_vars.loc[data.index]

# # 4. Fit Models
# vecm_model = VECM(data, exog=exog_final, k_ar_diff=3, coint_rank=2, deterministic="co")
# vecm_res = vecm_model.fit()

# A = np.array([[1, 0, 0, 0], ['E', 1, 0, 0], ['E', 'E', 1, 0], ['E', 'E', 'E', 1]])
# try:
#     svar_res = SVAR(vecm_res.resid, svar_type='A', A=A).fit(maxiter=50000, method='nm')
# except:
#     svar_res = SVAR(vecm_res.resid, svar_type='A', A=A).fit(maxiter=50000)

# # --- UTILITY FUNCTIONS ---
# def get_sig_stars(p):
#     if p < 0.01: return "***"
#     if p < 0.05: return "**"
#     if p < 0.1: return "*"
#     return ""

# def format_coef_row(name, coef, p_val, t_stat=None):
#     stars = get_sig_stars(p_val)
#     t_str = f"{t_stat:>10.2f}" if t_stat is not None else "   ---"
#     return f"{name:<35} {coef:>12.4f} {t_str} {p_val:>10.4f} {stars}"


# ## --- 5. ENHANCED ACADEMIC REPORT (V5 - Final Alignment & Beta Inclusion) ---
# target_idx = data.columns.get_loc('Unemployment')
# actual = data['Unemployment'].iloc[vecm_res.k_ar:].values
# fitted = vecm_res.fittedvalues[:, target_idx]
# r_sq = 1 - (np.sum((actual - fitted)**2) / np.sum((actual - np.mean(actual))**2))
# # F-Statistic for the Unemployment Equation
# # F = (R2 / k) / ((1 - R2) / (n - k - 1))
# n = len(actual)
# # Calculate parameters (k)
# k_vars = vecm_res.neqs 
# k_lags = vecm_res.k_ar
# k_exog = exog_final.shape[1]

# # Attempt to get rank from results, fallback to your initial '2'
# try:
#     c_rank = vecm_res.k_coint 
# except AttributeError:
#     # If the object doesn't have it, we use the value you set in vecm_model
#     c_rank = 2 

# # Total predictors in the equation
# k = (k_lags * k_vars) + c_rank + k_exog + 1
# f_stat = (r_sq / k) / ((1 - r_sq) / (n - k - 1))
# f_p_val = stats.f.sf(f_stat, k, n - k - 1)

# with open(f"{output_dir}/SVCM_Final_Academic_Report.txt", "w") as f:
#     line = "=" * 85 + "\n"
#     subline = "-" * 85 + "\n"
    
#     f.write(line)
#     f.write(f"{'STRUCTURAL VECTOR ERROR CORRECTION MODEL (SVCM) SUMMARY':^85}\n")
#     f.write(line + "\n")

#     # SECTION 1: MODEL SELECTION
#     f.write("SECTION 1: MODEL SELECTION & PERFORMANCE\n")
#     f.write(subline)
#     f.write(f"{'Log-Likelihood:':<25} {vecm_res.llf:<20.2f}\n")
#     if hasattr(vecm_res, 'aic'):
#         f.write(f"{'AIC:':<25} {vecm_res.aic:<20.2f}\n")
#         f.write(f"{'BIC:':<25} {vecm_res.bic:<20.2f}\n")
#     f.write(f"{'R-squared (Unemployment):':<25} {r_sq:<20.4f}\n")
#     f.write(f"{'F-statistic:':<50} {f_stat:<20.2f}\n")
#     f_p_combined = f"{f_p_val:.4e} {get_sig_stars(f_p_val)}"
#     f.write(f"{'F-test p-value:':<50} {f_p_combined:<20}\n")

#     # SECTION 2: LONG-RUN COINTEGRATING VECTORS (BETA)
#     # This shows the equilibrium relationship
#     f.write("SECTION 2: LONG-RUN EQUILIBRIUM (BETA VECTORS)\n")
#     f.write(f"{'Variable':<35} {'Vector 1 (Beta)':>15} {'Vector 2 (Beta)':>15}\n")
#     f.write(subline)
#     for i, col in enumerate(target_cols):
#         b1 = vecm_res.beta[i, 0]
#         b2 = vecm_res.beta[i, 1]
#         f.write(f"{col:<35} {b1:>15.4f} {b2:>15.4f}\n")
#     f.write("\n")

#     # SECTION 3: SPEED OF ADJUSTMENT (ALPHA)
#     f.write("SECTION 3: SPEED OF ADJUSTMENT (ALPHA COEFFICIENTS)\n")
#     f.write(f"{'Path (Error Correction)':<35} {'Estimate':>12} {'t-stat':>12} {'p-value':>12}\n")
#     f.write(subline)
#     for i in range(len(target_cols)):
#         for j in range(vecm_res.alpha.shape[1]):
#             coeff = vecm_res.alpha[i, j]
#             p = vecm_res.pvalues_alpha[i, j]
#             t = coeff / vecm_res.stderr_alpha[i, j]
#             name = f"EC{j+1} -> {target_cols[i]}"
#             stars = get_sig_stars(p)
#             f.write(f"{name:<35} {coeff:>12.4f} {t:>12.2f} {p:>12.4f} {stars}\n")
#     f.write("\n")

#     # SECTION 4: CONTEMPORANEOUS STRUCTURAL IMPACTS (SVAR A)
#     f.write("SECTION 4: CONTEMPORANEOUS STRUCTURAL IMPACTS (A-MATRIX)\n")
#     f.write(f"{'Immediate Shock Path':<45} {'Estimate':>12} {'t-stat':>12} {'p-value':>12}\n")
#     f.write(subline)
#     params = np.array(svar_res.params).flatten()
#     bse = np.array(svar_res.bse).flatten()
#     t_stats = params / bse
#     p_values = (1 - norm.cdf(np.abs(t_stats))) * 2
    
#     p_idx = 0
#     for i in range(A.shape[0]):
#         for j in range(A.shape[1]):
#             if A[i, j] == 'E':
#                 name = f"{target_cols[j]} shock on {target_cols[i]}"
#                 stars = get_sig_stars(p_values[p_idx])
#                 f.write(f"{name:<45} {params[p_idx]:>12.4f} {t_stats[p_idx]:>12.2f} {p_values[p_idx]:>12.4f} {stars}\n")
#                 p_idx += 1
#     f.write("\n")

#     # SECTION 5: DIAGNOSTICS
#     f.write("SECTION 5: RESIDUAL DIAGNOSTICS\n")
#     f.write(subline)
#     white_p = vecm_res.test_whiteness(nlags=10).pvalue
#     norm_p = vecm_res.test_normality().pvalue
#     _, arch_p, _, _ = het_arch(vecm_res.resid[:, target_idx])

#     f.write(f"{'Autocorrelation (Ljung-Box p):':<40} {white_p:<10.4f} {'[PASSED]' if white_p > 0.05 else '[FAILED]'}\n")
#     f.write(f"{'Normality (Jarque-Bera p):':<40} {norm_p:<10.4f} {'[PASSED]' if norm_p > 0.05 else '[FAILED]'}\n")
#     f.write(f"{'Heteroscedasticity (ARCH p):':<40} {arch_p:<10.4f} {'[PASSED]' if arch_p > 0.05 else '[FAILED]'}\n")
#     f.write(subline)
#     f.write(line)

# print("Report successfully aligned and saved with Beta vectors.")

# # 2. Calculate RMSE, MAE, MAPE
# rmse_val = np.sqrt(mean_squared_error(actual, fitted))
# mae_val = mean_absolute_error(actual, fitted)
# mape_val = np.mean(np.abs((actual - fitted) / actual)) * 100

# # MASE (Mean Absolute Scaled Error)
# # Scaled against a naive (random walk) forecast
# naive_forecast = data['Unemployment'].iloc[vecm_res.k_ar-1:-1].values
# mae_naive = np.mean(np.abs(actual - naive_forecast))
# mase_val = mae_val / mae_naive

# # --- 2. GENERATE PERFORMANCE PNG ---

# # --- 2. GENERATE PNG (TBATS STYLE) ---
# # Prepare the data exactly like your reference
# acc_data = [[
#     "Structural VECM", 
#     f"{rmse_val:.4f}", 
#     f"{mae_val:.4f}", 
#     f"{mape_val:.2f}%", 
#     f"{mase_val:.4f}"
# ]]

# fig, ax = plt.subplots(figsize=(14, 3)) # Wide aspect ratio
# ax.axis('off')

# # Creating the table with your specific styling
# acc_table = ax.table(
#     cellText=acc_data, 
#     colLabels=["Model", "RMSE", "MAE", "MAPE (%)", "MASE"], 
#     loc='center', 
#     cellLoc='center', 
#     colColours=["#e6f3ff"] * 6  # Light blue header background
# )

# # Styling to match your TBATS output
# acc_table.auto_set_font_size(False)
# acc_table.set_fontsize(11)
# acc_table.scale(1.2, 2.5) # Matches your requested height and width scaling

# # Save with high DPI for academic clarity
# plt.savefig(f'{output_dir}/SVCM_Accuracy_Metrics_Style.png', bbox_inches='tight', dpi=300)
# plt.close()

# print(f"Styled accuracy table saved to {output_dir}")


# png_path = os.path.join(output_dir, "9.SVCM_Diagnostic_Lags_Table.png")

# # --- 2. Extract Residuals for Target Variable ---
# # We use the residuals from the vecm_res object as SVAR is fitted on them
# target_variable = 'Unemployment'
# target_idx = target_cols.index(target_variable)
# # vecm_res.resid contains the errors for the system
# svcm_resid = vecm_res.resid[:, target_idx]

# # --- 3. Calculate Diagnostic Data ---
# test_lags = [12, 24, 36, 48]
# table_data = []

# for lag in test_lags:
#     # Ljung-Box test for Autocorrelation
#     lb_result = acorr_ljungbox(svcm_resid, lags=[lag], return_df=True)
#     lb_p = lb_result['lb_pvalue'].values[0]
    
#     # ARCH-LM test for Heteroskedasticity
#     # het_arch returns (lm_stat, pvalue, f_stat, f_pvalue)
#     _, arch_p, _, _ = het_arch(svcm_resid, nlags=lag)
    
#     # Logic: If p-value < 0.05, then the effect EXISTS (Yes)
#     autocorr_exists = "Yes" if lb_p < 0.05 else "No"
#     arch_exists = "Yes" if arch_p < 0.05 else "No"
    
#     table_data.append([lag, f"{lb_p:.4f}", autocorr_exists, f"{arch_p:.4f}", arch_exists])

# # --- 4. Create the PNG Image (Matches Requested Aspect) ---
# def generate_svcm_diagnostic_png(data_list, save_path):
#     fig, ax = plt.subplots(figsize=(12, 5)) 
#     ax.axis('off')

#     col_labels = ['Lag', 'LB p-val', 'Autocorr?', 'ARCH p-val', 'ARCH?']
    
#     table = ax.table(
#         cellText=data_list, 
#         colLabels=col_labels, 
#         loc='center', 
#         cellLoc='center'
#     )

#     # Styling: Using the same #e6f2ff light blue header
#     header_color = '#e6f2ff' 
    
#     table.auto_set_font_size(False)
#     table.set_fontsize(12)
#     table.scale(1, 3.2) # High vertical scale for the roomy look

#     for (row, col), cell in table.get_celld().items():
#         cell.set_linewidth(1.2)
        
#         # Header Row Styling
#         if row == 0:
#             cell.set_facecolor(header_color)
#             cell.set_text_props(weight='bold')
#         # Data Row Styling
#         else:
#             cell.set_facecolor('white')
            
#     plt.title(f"SVCM Residual Diagnostics: {target_variable}", fontsize=14, fontweight='bold', pad=25)
#     plt.savefig(save_path, dpi=300, bbox_inches='tight')
#     plt.close()

# # Execute and Save
# generate_svcm_diagnostic_png(table_data, png_path)

# print(f"SVCM Diagnostic Table saved to: {png_path}")

# # --- 6. BLOCK EXOGENEITY (GRANGER CAUSALITY) ---
# def run_block_exogeneity(vecm_results, target_var):
#     f_path = f"{output_dir}/Block_Exogeneity_Tests.txt"
#     with open(f_path, "w") as f:
#         f.write(f"BLOCK EXOGENEITY / GRANGER CAUSALITY TESTS (Target: {target_var})\n")
#         f.write("="*70 + "\n")
#         f.write(f"{'Source Variable':<25} {'F-Statistic':>12} {'p-value':>10} {'Result'}\n")
#         f.write("-" * 70 + "\n")
        
#         other_vars = [v for v in target_cols if v != target_var]
#         for var in other_vars:
#             try:
#                 # VECMResults has a test_granger method
#                 granger = vecm_results.test_granger(causing=var, caused=target_var)
#                 res = "Significant" if granger.pvalue < 0.05 else "Not Significant"
#                 f.write(f"{var:<25} {granger.statistic:>12.4f} {granger.pvalue:>10.4f} {res}\n")
#             except Exception as e:
#                 f.write(f"{var:<25} Error: {str(e)[:20]}\n")
#     print(f"Block Exogeneity report saved to {f_path}")

# run_block_exogeneity(vecm_res, 'Unemployment')

# # --- 7. STRUCTURAL IMPULSE RESPONSES (IRF) ---
# s_irf = svar_res.irf(periods=12)

# # Ensure these match target_cols exactly
# shocks = ['GDP', 'ln_Inflation', 'Labour Cost Index']
# response_var = 'Unemployment'

# # Check if the variables exist in our list before plotting
# available_cols = [c.strip() for c in target_cols]

# for shock_var in shocks:
#     if shock_var in available_cols:
#         # orth=False because SVAR is already structural
#         fig = s_irf.plot(impulse=shock_var, response=response_var, orth=False)
        
#         plt.title(f"Structural Impact: {shock_var} -> {response_var}")
#         plt.xlabel("Quarters")
#         plt.ylabel("Response")
        
#         # Save each plot
#         file_name = f"SVCM_IRF_{shock_var.replace(' ', '_')}.png"
#         plt.savefig(f"{output_dir}/{file_name}", dpi=300, bbox_inches='tight')
#         plt.close()
#     else:
#         print(f"Warning: {shock_var} not found in target_cols. Skipping IRF.")

# # --- 8. VARIANCE DECOMPOSITION (FEVD) ---
# # Since VECMResults often lacks .to_var(), we use the SVAR result directly
# try:
#     # Most SVAR results allow direct FEVD calculation
#     fevd = svar_res.fevd(periods=12)
#     fig_fevd = fevd.plot()
#     plt.title("Structural Variance Decomposition (FEVD)")
#     plt.savefig(f"{output_dir}/SVCM_FEVD_Analysis.png", dpi=300, bbox_inches='tight')
#     plt.close()
# except Exception as e:
#     print(f"FEVD Error: {e}. Skipping FEVD plot.")

# # --- 9. FORECASTING ---
# forecast_steps = 8
# # Using the predict method of VECM
# # Note: exog_fc needs future values for your dummies. 
# # We'll use zeros for dummies and repeat seasonality for the forecast.
# future_exog = np.zeros((forecast_steps, exog_final.shape[1]))
# # Simple seasonality repeat for S1, S2, S3 if needed
# for i in range(forecast_steps):
#     future_exog[i, i % 3] = 1 

# forecast_res = vecm_res.predict(steps=forecast_steps, exog_fc=future_exog)

# # Plotting Forecast
# plt.figure(figsize=(10, 6))
# # Plot last 20 quarters of history
# plt.plot(data['Unemployment'].values[-20:], label='Observed', color='black', linewidth=1.5)
# # Plot forecast
# x_axis_fc = np.arange(20, 20 + forecast_steps)
# plt.plot(x_axis_fc, forecast_res[:, target_idx], label='SVCM Forecast', color='blue', linestyle='--')

# plt.title("SVCM Out-of-Sample Forecast: Unemployment (2 Years)")
# plt.legend()
# plt.savefig(f"{output_dir}/SVCM_Forecast_Plot.png", dpi=300)
# plt.close()

# print("All advanced SVCM outputs completed successfully.")



#------------------------------------------------------------------------------------------------------------------------------not traint test split 


# import pandas as pd
# import os
# import numpy as np
# from scipy import stats
# from scipy.stats import norm
# from statsmodels.tsa.vector_ar.vecm import VECM
# from statsmodels.tsa.vector_ar.svar_model import SVAR
# from statsmodels.tsa.vector_ar.var_model import VAR
# import matplotlib.pyplot as plt
# from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
# from sklearn.metrics import mean_squared_error, mean_absolute_error
 
# # ─────────────────────────────────────────────────────────────
# # 1. SETUP
# # ─────────────────────────────────────────────────────────────
# output_dir = "multivariate_ts/SVCM_output_Final"
# os.makedirs(output_dir, exist_ok=True)
 
# TARGET_COLS   = ['GDP', 'ln_Inflation', 'Labour Cost Index', 'Unemployment']
# TARGET_VAR    = 'Unemployment'
# COINT_RANK    = 2
# K_AR_DIFF     = 3
# FORECAST_H    = 8          # quarters ahead for forecast plot
# IRF_PERIODS   = 20         # periods for IRF / FEVD
 
# # ─────────────────────────────────────────────────────────────
# # 2. LOAD DATA
# # ─────────────────────────────────────────────────────────────
# df = pd.read_csv("data/Multivariate_data_new.csv")
# df['Date_dt'] = pd.PeriodIndex(df['Date'], freq='Q').to_timestamp()
# data = df[TARGET_COLS].dropna()
 
# # ─────────────────────────────────────────────────────────────
# # 3. EXOGENOUS DUMMIES
# # ─────────────────────────────────────────────────────────────
# df['Quarter'] = df['Date_dt'].dt.quarter
# exog_vars = pd.DataFrame(index=df.index)
# exog_vars['S1']          = (df['Quarter'] == 1).astype(int)
# exog_vars['S2']          = (df['Quarter'] == 2).astype(int)
# exog_vars['S3']          = (df['Quarter'] == 3).astype(int)
# exog_vars['D_Austerity'] = df['Date'].isin(['2010-Q3', '2010-Q4']).astype(int)
# exog_vars['D_Covid']     = df['Date'].isin(['2020-Q1', '2020-Q2']).astype(int)
# exog_final = exog_vars.loc[data.index]

# # ─────────────────────────────────────────────────────────────
# # 4. FIT VECM  +  SVAR
# # ─────────────────────────────────────────────────────────────
# vecm_model = VECM(data, exog=exog_final, k_ar_diff=K_AR_DIFF,
#                   coint_rank=COINT_RANK, deterministic="co")
# vecm_res   = vecm_model.fit()
 
# A = np.array([[1, 0, 0, 0],
#               ['E', 1, 0, 0],
#               ['E', 'E', 1, 0],
#               ['E', 'E', 'E', 1]])
# try:
#     svar_res = SVAR(vecm_res.resid, svar_type='A', A=A).fit(maxiter=50000, method='nm')
# except Exception:
#     svar_res = SVAR(vecm_res.resid, svar_type='A', A=A).fit(maxiter=50000)
 
# # ─────────────────────────────────────────────────────────────
# # 5. HELPER FUNCTIONS
# # ─────────────────────────────────────────────────────────────
# def get_sig_stars(p):
#     if p < 0.01: return "***"
#     if p < 0.05: return "**"
#     if p < 0.1:  return "*"
#     return ""
 
# def _r_squared(actual, fitted):
#     return 1 - np.sum((actual - fitted) ** 2) / np.sum((actual - np.mean(actual)) ** 2)
 
# # ─────────────────────────────────────────────────────────────
# # 6. FIT METRICS (Unemployment equation)
# # ─────────────────────────────────────────────────────────────
# target_idx = data.columns.get_loc(TARGET_VAR)
# actual     = data[TARGET_VAR].iloc[vecm_res.k_ar:].values
# fitted     = vecm_res.fittedvalues[:, target_idx]
# r_sq       = _r_squared(actual, fitted)
 
# n      = len(actual)
# k_vars = vecm_res.neqs
# k_lags = vecm_res.k_ar
# k_exog = exog_final.shape[1]
# try:
#     c_rank = vecm_res.k_coint
# except AttributeError:
#     c_rank = COINT_RANK
# k       = (k_lags * k_vars) + c_rank + k_exog + 1
# f_stat  = (r_sq / k) / ((1 - r_sq) / (n - k - 1))
# f_p_val = stats.f.sf(f_stat, k, n - k - 1)
 
# rmse_val = np.sqrt(mean_squared_error(actual, fitted))
# mae_val  = mean_absolute_error(actual, fitted)
# mape_val = np.mean(np.abs((actual - fitted) / actual)) * 100
# naive    = data[TARGET_VAR].iloc[vecm_res.k_ar - 1:-1].values
# mase_val = mae_val / np.mean(np.abs(actual - naive))
 
# # ─────────────────────────────────────────────────────────────
# # 7. SVAR PARAMS
# # ─────────────────────────────────────────────────────────────
# svar_params  = np.array(svar_res.params).flatten()
# svar_bse     = np.array(svar_res.bse).flatten()
# svar_t       = svar_params / svar_bse
# svar_p       = (1 - norm.cdf(np.abs(svar_t))) * 2
 
# # ─────────────────────────────────────────────────────────────
# # 8. DIAGNOSTICS
# # ─────────────────────────────────────────────────────────────
# white_p  = vecm_res.test_whiteness(nlags=10).pvalue
# norm_p   = vecm_res.test_normality().pvalue
# _, arch_p, _, _ = het_arch(vecm_res.resid[:, target_idx])
 
# svcm_resid = vecm_res.resid[:, target_idx]
# test_lags  = [12, 24, 36, 48]
# diag_table_data = []
# for lag in test_lags:
#     lb_result = acorr_ljungbox(svcm_resid, lags=[lag], return_df=True)
#     lb_p      = lb_result['lb_pvalue'].values[0]
#     _, a_p, _, _ = het_arch(svcm_resid, nlags=lag)
#     diag_table_data.append([
#         lag,
#         f"{lb_p:.4f}",  "Yes" if lb_p < 0.05 else "No",
#         f"{a_p:.4f}",   "Yes" if a_p  < 0.05 else "No"
#     ])
 
# # ─────────────────────────────────────────────────────────────
# # 9.  BLOCK EXOGENEITY (Granger-causality in the VAR in differences)
# # ─────────────────────────────────────────────────────────────
# # We run the test on a VAR fitted to the first-differenced data
# # (standard approach when the underlying system is I(1)/VECM)
# data_diff      = data.diff().dropna()
# var_diff_model = VAR(data_diff)
# var_diff_res   = var_diff_model.fit(maxlags=K_AR_DIFF + 1, ic='aic')
 
# block_exog_results = {}
# for target in TARGET_COLS:
#     causing_vars = [v for v in TARGET_COLS if v != target]
#     try:
#         test_res = var_diff_res.test_causality(target, causing_vars, kind='wald')
#         block_exog_results[target] = {
#             'stat': test_res.test_statistic,
#             'p':    test_res.pvalue,
#             'df':   test_res.df
#         }
#     except Exception as e:
#         block_exog_results[target] = {'stat': np.nan, 'p': np.nan, 'df': np.nan, 'err': str(e)}
 
# # ─────────────────────────────────────────────────────────────
# # 10. MAIN ACADEMIC REPORT  (same content / format as original)
# # ─────────────────────────────────────────────────────────────
# line    = "=" * 85 + "\n"
# subline = "-" * 85 + "\n"
 
# with open(f"{output_dir}/SVCM_Final_Academic_Report.txt", "w") as f:
#     f.write(line)
#     f.write(f"{'STRUCTURAL VECTOR ERROR CORRECTION MODEL (SVCM) SUMMARY':^85}\n")
#     f.write(line + "\n")
 
#     # SECTION 1
#     f.write("SECTION 1: MODEL SELECTION & PERFORMANCE\n")
#     f.write(subline)
#     f.write(f"{'Log-Likelihood:':<25} {vecm_res.llf:<20.2f}\n")
#     if hasattr(vecm_res, 'aic'):
#         f.write(f"{'AIC:':<25} {vecm_res.aic:<20.2f}\n")
#         f.write(f"{'BIC:':<25} {vecm_res.bic:<20.2f}\n")
#     f.write(f"{'R-squared (Unemployment):':<25} {r_sq:<20.4f}\n")
#     f.write(f"{'F-statistic:':<50} {f_stat:<20.2f}\n")
#     f.write(f"{'F-test p-value:':<50} {f_p_val:.4e} {get_sig_stars(f_p_val)}\n")
 
#     # SECTION 2
#     f.write("SECTION 2: LONG-RUN EQUILIBRIUM (BETA VECTORS)\n")
#     f.write(f"{'Variable':<35} {'Vector 1 (Beta)':>15} {'Vector 2 (Beta)':>15}\n")
#     f.write(subline)
#     for i, col in enumerate(TARGET_COLS):
#         b1 = vecm_res.beta[i, 0]
#         b2 = vecm_res.beta[i, 1]
#         f.write(f"{col:<35} {b1:>15.4f} {b2:>15.4f}\n")
#     f.write("\n")
 
#     # SECTION 3
#     f.write("SECTION 3: SPEED OF ADJUSTMENT (ALPHA COEFFICIENTS)\n")
#     f.write(f"{'Path (Error Correction)':<35} {'Estimate':>12} {'t-stat':>12} {'p-value':>12}\n")
#     f.write(subline)
#     for i in range(len(TARGET_COLS)):
#         for j in range(vecm_res.alpha.shape[1]):
#             coeff = vecm_res.alpha[i, j]
#             p     = vecm_res.pvalues_alpha[i, j]
#             t     = coeff / vecm_res.stderr_alpha[i, j]
#             name  = f"EC{j+1} -> {TARGET_COLS[i]}"
#             f.write(f"{name:<35} {coeff:>12.4f} {t:>12.2f} {p:>12.4f} {get_sig_stars(p)}\n")
#     f.write("\n")
 
#     # SECTION 4
#     f.write("SECTION 4: CONTEMPORANEOUS STRUCTURAL IMPACTS (A-MATRIX)\n")
#     f.write(f"{'Immediate Shock Path':<45} {'Estimate':>12} {'t-stat':>12} {'p-value':>12}\n")
#     f.write(subline)
#     p_idx = 0
#     for i in range(A.shape[0]):
#         for j in range(A.shape[1]):
#             if A[i, j] == 'E':
#                 name = f"{TARGET_COLS[j]} shock on {TARGET_COLS[i]}"
#                 f.write(f"{name:<45} {svar_params[p_idx]:>12.4f} "
#                         f"{svar_t[p_idx]:>12.2f} {svar_p[p_idx]:>12.4f} "
#                         f"{get_sig_stars(svar_p[p_idx])}\n")
#                 p_idx += 1
#     f.write("\n")
 
#     # SECTION 5
#     f.write("SECTION 5: RESIDUAL DIAGNOSTICS\n")
#     f.write(subline)
#     f.write(f"{'Autocorrelation (Ljung-Box p):':<40} {white_p:<10.4f} "
#             f"{'[PASSED]' if white_p > 0.05 else '[FAILED]'}\n")
#     f.write(f"{'Normality (Jarque-Bera p):':<40} {norm_p:<10.4f} "
#             f"{'[PASSED]' if norm_p > 0.05 else '[FAILED]'}\n")
#     f.write(f"{'Heteroscedasticity (ARCH p):':<40} {arch_p:<10.4f} "
#             f"{'[PASSED]' if arch_p > 0.05 else '[FAILED]'}\n")
#     f.write(subline)
 
#     # SECTION 6 – NEW: Block Exogeneity
#     f.write("SECTION 6: BLOCK EXOGENEITY (GRANGER-CAUSALITY WALD TESTS)\n")
#     f.write(f"  H0: All other variables do NOT Granger-cause the target variable\n\n")
#     f.write(f"{'Target Variable':<30} {'Chi2 / F-stat':>15} {'df':>6} {'p-value':>12} {'':>5}\n")
#     f.write(subline)
#     for target, res in block_exog_results.items():
#         if np.isnan(res['p']):
#             f.write(f"{target:<30} {'ERROR':>15} {'':>6} {'':>12}\n")
#         else:
#             f.write(f"{target:<30} {res['stat']:>15.4f} {str(res['df']):>6} "
#                     f"{res['p']:>12.4f} {get_sig_stars(res['p'])}\n")
#     f.write("\n")
#     f.write(subline)
#     f.write(line)
 
# print("Academic report saved.")
 
# # ─────────────────────────────────────────────────────────────
# # 11. ACCURACY TABLE PNG  (unchanged)
# # ─────────────────────────────────────────────────────────────
# acc_data = [[
#     "Structural VECM",
#     f"{rmse_val:.4f}", f"{mae_val:.4f}", f"{mape_val:.2f}%", f"{mase_val:.4f}"
# ]]
# fig, ax = plt.subplots(figsize=(14, 3))
# ax.axis('off')
# acc_table = ax.table(
#     cellText=acc_data,
#     colLabels=["Model", "RMSE", "MAE", "MAPE (%)", "MASE"],
#     loc='center', cellLoc='center',
#     colColours=["#e6f3ff"] * 5
# )
# acc_table.auto_set_font_size(False)
# acc_table.set_fontsize(11)
# acc_table.scale(1.2, 2.5)
# plt.savefig(f'{output_dir}/SVCM_Accuracy_Metrics_Style.png', bbox_inches='tight', dpi=300)
# plt.close()
# print("Accuracy table PNG saved.")
 
# # ─────────────────────────────────────────────────────────────
# # 12. DIAGNOSTIC LAGS TABLE PNG  (unchanged)
# # ─────────────────────────────────────────────────────────────
# def save_diagnostic_png(data_list, save_path, target_variable):
#     fig, ax = plt.subplots(figsize=(12, 5))
#     ax.axis('off')
#     col_labels = ['Lag', 'LB p-val', 'Autocorr?', 'ARCH p-val', 'ARCH?']
#     table = ax.table(cellText=data_list, colLabels=col_labels,
#                      loc='center', cellLoc='center')
#     table.auto_set_font_size(False)
#     table.set_fontsize(12)
#     table.scale(1, 3.2)
#     for (row, col), cell in table.get_celld().items():
#         cell.set_linewidth(1.2)
#         if row == 0:
#             cell.set_facecolor('#e6f2ff')
#             cell.set_text_props(weight='bold')
#         else:
#             cell.set_facecolor('white')
#     plt.title(f"SVCM Residual Diagnostics: {target_variable}",
#               fontsize=14, fontweight='bold', pad=25)
#     plt.savefig(save_path, dpi=300, bbox_inches='tight')
#     plt.close()
 
# save_diagnostic_png(
#     diag_table_data,
#     os.path.join(output_dir, "9.SVCM_Diagnostic_Lags_Table.png"),
#     TARGET_VAR
# )
# print("Diagnostic lags table PNG saved.")
 
# # ─────────────────────────────────────────────────────────────
# # 13. BLOCK EXOGENEITY BAR CHART PNG  (new)
# # ─────────────────────────────────────────────────────────────
# be_vars   = list(block_exog_results.keys())
# be_pvals  = [block_exog_results[v]['p'] for v in be_vars]
# colors    = ['#2ecc71' if p > 0.05 else '#e74c3c' for p in be_pvals]
 
# fig, ax = plt.subplots(figsize=(10, 5))
# bars = ax.barh(be_vars, [-np.log10(p) if p > 0 else 0 for p in be_pvals],
#                color=colors, edgecolor='grey', linewidth=0.8)
# ax.axvline(-np.log10(0.05), color='navy', linestyle='--', linewidth=1.2,
#            label='p = 0.05 threshold')
# ax.set_xlabel('-log₁₀(p-value)', fontsize=12)
# ax.set_title('Block Exogeneity Test: Joint Granger-Causality\n'
#              '(all other variables → target)', fontsize=13, fontweight='bold')
# ax.legend(fontsize=10)
# for bar, p in zip(bars, be_pvals):
#     ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
#             f'p={p:.3f}', va='center', fontsize=10)
# plt.tight_layout()
# plt.savefig(os.path.join(output_dir, "SVCM_Block_Exogeneity.png"), dpi=300, bbox_inches='tight')
# plt.close()
# print("Block exogeneity chart saved.")
 
# # ─────────────────────────────────────────────────────────────
# # 14. IRF PLOT  (new)
# # Impulse Response Functions from the VAR in differences
# # (structural ordering via Cholesky from the SVAR A-matrix)
# # ─────────────────────────────────────────────────────────────
# irf = var_diff_res.irf(IRF_PERIODS)
 
# fig = irf.plot(impulse=None, response=TARGET_VAR,
#                orth=True,
#                subplot_params={'hspace': 0.6})
# fig.suptitle(f'Orthogonalised IRF → {TARGET_VAR}\n(SVCM, {IRF_PERIODS} periods)',
#              fontsize=13, fontweight='bold', y=1.01)
# plt.savefig(os.path.join(output_dir, "SVCM_IRF.png"), dpi=300, bbox_inches='tight')
# plt.close()
# print("IRF plot saved.")
 
# # ─────────────────────────────────────────────────────────────
# # 15. FEVD PLOT  (new)
# # ─────────────────────────────────────────────────────────────
# fevd = var_diff_res.fevd(IRF_PERIODS)
 
# fig = fevd.plot(figsize=(12, 8))
# fig.suptitle(f'Forecast Error Variance Decomposition (FEVD)\n(SVCM, {IRF_PERIODS} periods)',
#              fontsize=13, fontweight='bold', y=1.01)
# plt.savefig(os.path.join(output_dir, "SVCM_FEVD.png"), dpi=300, bbox_inches='tight')
# plt.close()
# print("FEVD plot saved.")
 
# # ─────────────────────────────────────────────────────────────
# # 16. FORECAST PLOT  (new)
# # Out-of-sample forecast using the VAR in differences, then
# # reconstruct level forecasts for Unemployment
# # ─────────────────────────────────────────────────────────────
# # Re-fit VAR on full diff series for forecasting
# var_fc_res   = VAR(data_diff).fit(maxlags=K_AR_DIFF + 1, ic='aic')
# lag_order    = var_fc_res.k_ar
 
# # Forecast in differences, then cumsum back to levels
# last_levels  = data.values[-1]                      # last observed levels
# diff_fc      = var_fc_res.forecast(data_diff.values[-lag_order:], steps=FORECAST_H)
# level_fc     = last_levels + np.cumsum(diff_fc, axis=0)  # shape (H, n_vars)
 
# unc_idx  = TARGET_COLS.index(TARGET_VAR)
# fc_mean  = level_fc[:, unc_idx]
 
# # 95 % approximate CI using in-sample residual std (rough)
# resid_std = svcm_resid.std()
# ci_factor = norm.ppf(0.975)
# fc_upper  = fc_mean + ci_factor * resid_std * np.sqrt(np.arange(1, FORECAST_H + 1))
# fc_lower  = fc_mean - ci_factor * resid_std * np.sqrt(np.arange(1, FORECAST_H + 1))
 
# history_n = 20
# hist_vals = data[TARGET_VAR].values[-history_n:]
 
# fig, ax = plt.subplots(figsize=(12, 5))
# ax.plot(range(history_n), hist_vals, color='steelblue', linewidth=2, label='Historical')
# ax.axvline(history_n - 1, color='grey', linestyle=':', linewidth=1)
# fc_x = range(history_n - 1, history_n + FORECAST_H)
# ax.plot(fc_x, np.concatenate([[hist_vals[-1]], fc_mean]),
#         color='darkorange', linewidth=2, linestyle='--', label='Forecast')
# ax.fill_between(fc_x,
#                 np.concatenate([[hist_vals[-1]], fc_lower]),
#                 np.concatenate([[hist_vals[-1]], fc_upper]),
#                 color='darkorange', alpha=0.15, label='95% CI')
# ax.set_title(f'SVCM {FORECAST_H}-Quarter Ahead Forecast: {TARGET_VAR}',
#              fontsize=13, fontweight='bold')
# ax.set_xlabel('Time (quarters)')
# ax.set_ylabel(TARGET_VAR)
# ax.legend(fontsize=10)
# plt.tight_layout()
# plt.savefig(os.path.join(output_dir, "SVCM_Forecast.png"), dpi=300, bbox_inches='tight')
# plt.close()
# print("Forecast plot saved.")
 
# print("\nAll outputs written to:", output_dir)

import pandas as pd
import os
import numpy as np
from scipy import stats
from scipy.stats import norm
from statsmodels.tsa.vector_ar.vecm import VECM
from statsmodels.tsa.vector_ar.svar_model import SVAR
from statsmodels.tsa.vector_ar.var_model import VAR
import matplotlib.pyplot as plt
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
from sklearn.metrics import mean_squared_error, mean_absolute_error
 

output_dir  = "multivariate_ts/SVCM_output"
os.makedirs(output_dir, exist_ok=True)
 
TARGET_COLS  = ['GDP', 'ln_Inflation', 'Labour Cost Index', 'Unemployment']
TARGET_VAR   = 'Unemployment'
COINT_RANK   = 2
K_AR_DIFF    = 3
IRF_PERIODS  = 20
TEST_START   = '2024-Q1'   # first quarter of test set (2024-Q1 → end)
 

# 2. LOAD DATA & TRAIN/TEST SPLIT
df = pd.read_csv("data/Multivariate_data_new.csv")
df['Date_dt'] = pd.PeriodIndex(df['Date'], freq='Q').to_timestamp()
 
data_all = df[TARGET_COLS + ['Date']].copy()
data_all = data_all.dropna(subset=TARGET_COLS)
 
split_mask = df.loc[data_all.index, 'Date'] >= TEST_START
train_idx  = data_all.index[~split_mask]
test_idx   = data_all.index[split_mask]
 
data_train = data_all.loc[train_idx, TARGET_COLS]
data_test  = data_all.loc[test_idx,  TARGET_COLS]
 
FORECAST_H = len(data_test)   # horizon = number of test quarters
print(f"Train: {len(data_train)} obs  |  Test: {len(data_test)} obs  "
      f"({TEST_START} onward)  |  Forecast horizon: {FORECAST_H}Q")
 

# 3. EXOGENOUS DUMMIES  (built on full df, sliced to train/test)
df['Quarter'] = df['Date_dt'].dt.quarter
exog_vars = pd.DataFrame(index=df.index)
exog_vars['S1']          = (df['Quarter'] == 1).astype(int)
exog_vars['S2']          = (df['Quarter'] == 2).astype(int)
exog_vars['S3']          = (df['Quarter'] == 3).astype(int)
exog_vars['D_Austerity'] = df['Date'].isin(['2010-Q3', '2010-Q4']).astype(int)
exog_vars['D_Covid']     = df['Date'].isin(['2020-Q1', '2020-Q2']).astype(int)
 
exog_train = exog_vars.loc[train_idx]
exog_test  = exog_vars.loc[test_idx]
 

# 4. FIT VECM + SVAR  (train set only)
vecm_model = VECM(data_train, exog=exog_train, k_ar_diff=K_AR_DIFF,
                  coint_rank=COINT_RANK, deterministic="co")
vecm_res   = vecm_model.fit()
 
A = np.array([[1, 0, 0, 0],
              ['E', 1, 0, 0],
              ['E', 'E', 1, 0],
              ['E', 'E', 'E', 1]])
try:
    svar_res = SVAR(vecm_res.resid, svar_type='A', A=A).fit(maxiter=50000, method='nm')
except Exception:
    svar_res = SVAR(vecm_res.resid, svar_type='A', A=A).fit(maxiter=50000)
 

# 5. HELPER FUNCTIONS
def get_sig_stars(p):
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.1:  return "*"
    return ""
 
def _r_squared(actual, fitted):
    return 1 - np.sum((actual - fitted) ** 2) / np.sum((actual - np.mean(actual)) ** 2)
 

# 6. IN-SAMPLE FIT METRICS  (training data)
target_idx   = data_train.columns.get_loc(TARGET_VAR)
train_actual = data_train[TARGET_VAR].iloc[vecm_res.k_ar:].values
train_fitted = vecm_res.fittedvalues[:, target_idx]
r_sq         = _r_squared(train_actual, train_fitted)
 
n      = len(train_actual)
k_vars = vecm_res.neqs
k_lags = vecm_res.k_ar
k_exog = exog_train.shape[1]
try:
    c_rank = vecm_res.k_coint
except AttributeError:
    c_rank = COINT_RANK
k       = (k_lags * k_vars) + c_rank + k_exog + 1
f_stat  = (r_sq / k) / ((1 - r_sq) / (n - k - 1))
f_p_val = stats.f.sf(f_stat, k, n - k - 1)
 
rmse_is  = np.sqrt(mean_squared_error(train_actual, train_fitted))
mae_is   = mean_absolute_error(train_actual, train_fitted)
mape_is  = np.mean(np.abs((train_actual - train_fitted) / train_actual)) * 100
naive_is = data_train[TARGET_VAR].iloc[vecm_res.k_ar - 1:-1].values
mase_is  = mae_is / np.mean(np.abs(train_actual - naive_is))
 
# 7. OUT-OF-SAMPLE FORECAST  (test set: 2024-Q1 → end)
train_diff = data_train.diff().dropna()
var_fc_res = VAR(train_diff).fit(maxlags=K_AR_DIFF + 1, ic='aic')
lag_order  = var_fc_res.k_ar
 
last_levels = data_train.values[-1]
diff_fc     = var_fc_res.forecast(train_diff.values[-lag_order:], steps=FORECAST_H)
level_fc    = last_levels + np.cumsum(diff_fc, axis=0)   # (H, n_vars)
 
unc_idx     = TARGET_COLS.index(TARGET_VAR)
fc_mean     = level_fc[:, unc_idx]
test_actual = data_test[TARGET_VAR].values
 
rmse_oos = np.sqrt(mean_squared_error(test_actual, fc_mean))
mae_oos  = mean_absolute_error(test_actual, fc_mean)
mape_oos = np.mean(np.abs((test_actual - fc_mean) / test_actual)) * 100
naive_oos = data_train[TARGET_VAR].values[-FORECAST_H:]
mase_oos  = mae_oos / np.mean(np.abs(test_actual - naive_oos))
 
# 95 % CI (residual-std based, widens with horizon)
svcm_resid = vecm_res.resid[:, target_idx]
resid_std  = svcm_resid.std()
ci_factor  = norm.ppf(0.975)
fc_upper   = fc_mean + ci_factor * resid_std * np.sqrt(np.arange(1, FORECAST_H + 1))
fc_lower   = fc_mean - ci_factor * resid_std * np.sqrt(np.arange(1, FORECAST_H + 1))
 
# 8. SVAR PARAMS
svar_params = np.array(svar_res.params).flatten()
svar_bse    = np.array(svar_res.bse).flatten()
svar_t      = svar_params / svar_bse
svar_p      = (1 - norm.cdf(np.abs(svar_t))) * 2
 
# 9. DIAGNOSTICS  (training residuals)
white_p = vecm_res.test_whiteness(nlags=10).pvalue
norm_p  = vecm_res.test_normality().pvalue
_, arch_p, _, _ = het_arch(svcm_resid)
 
test_lags       = [12, 24, 36, 48]
diag_table_data = []
for lag in test_lags:
    lb_p = acorr_ljungbox(svcm_resid, lags=[lag], return_df=True)['lb_pvalue'].values[0]
    _, a_p, _, _ = het_arch(svcm_resid, nlags=lag)
    diag_table_data.append([
        lag,
        f"{lb_p:.4f}", "Yes" if lb_p < 0.05 else "No",
        f"{a_p:.4f}",  "Yes" if a_p  < 0.05 else "No"
    ])

# 10. BLOCK EXOGENEITY  (VAR on train differences)
var_diff_res = VAR(train_diff).fit(maxlags=K_AR_DIFF + 1, ic='aic')
 
block_exog_results = {}
for target in TARGET_COLS:
    causing = [v for v in TARGET_COLS if v != target]
    try:
        res = var_diff_res.test_causality(target, causing, kind='wald')
        block_exog_results[target] = {'stat': res.test_statistic, 'p': res.pvalue, 'df': res.df}
    except Exception:
        block_exog_results[target] = {'stat': np.nan, 'p': np.nan, 'df': np.nan}
 

# 11. MAIN ACADEMIC REPORT
line    = "=" * 85 + "\n"
subline = "-" * 85 + "\n"
 
with open(f"{output_dir}/SVCM_Final_Academic_Report.txt", "w") as f:
    f.write(line)
    f.write(f"{'STRUCTURAL VECTOR ERROR CORRECTION MODEL (SVCM) SUMMARY':^85}\n")
    f.write(line + "\n")
 
    # SECTION 1
    f.write("SECTION 1: MODEL SELECTION & PERFORMANCE\n")
    f.write(subline)
    f.write(f"{'Train period:':<25} up to {TEST_START} (exclusive)\n")
    f.write(f"{'Test period:':<25} {TEST_START} onward  ({FORECAST_H} quarters)\n")
    f.write(f"{'Log-Likelihood:':<25} {vecm_res.llf:<20.2f}\n")
    if hasattr(vecm_res, 'aic'):
        f.write(f"{'AIC:':<25} {vecm_res.aic:<20.2f}\n")
        f.write(f"{'BIC:':<25} {vecm_res.bic:<20.2f}\n")
    f.write(f"{'R-squared (Unemployment):':<25} {r_sq:<20.4f}\n")
    f.write(f"{'F-statistic:':<50} {f_stat:<20.2f}\n")
    f.write(f"{'F-test p-value:':<50} {f_p_val:.4e} {get_sig_stars(f_p_val)}\n\n")
    f.write(f"  {'Metric':<10} {'In-Sample (Train)':>20} {'Out-of-Sample (Test)':>22}\n")
    f.write(f"  {'-'*53}\n")
    for label, is_v, oos_v in [
        ("RMSE",  rmse_is,  rmse_oos),
        ("MAE",   mae_is,   mae_oos),
        ("MAPE%", mape_is,  mape_oos),
        ("MASE",  mase_is,  mase_oos),
    ]:
        f.write(f"  {label:<10} {is_v:>20.4f} {oos_v:>22.4f}\n")
    f.write("\n")
 
    # SECTION 2
    f.write("SECTION 2: LONG-RUN EQUILIBRIUM (BETA VECTORS)\n")
    f.write(f"{'Variable':<35} {'Vector 1 (Beta)':>15} {'Vector 2 (Beta)':>15}\n")
    f.write(subline)
    for i, col in enumerate(TARGET_COLS):
        f.write(f"{col:<35} {vecm_res.beta[i,0]:>15.4f} {vecm_res.beta[i,1]:>15.4f}\n")
    f.write("\n")
 
    # SECTION 3
    f.write("SECTION 3: SPEED OF ADJUSTMENT (ALPHA COEFFICIENTS)\n")
    f.write(f"{'Path (Error Correction)':<35} {'Estimate':>12} {'t-stat':>12} {'p-value':>12}\n")
    f.write(subline)
    for i in range(len(TARGET_COLS)):
        for j in range(vecm_res.alpha.shape[1]):
            coeff = vecm_res.alpha[i, j]
            p     = vecm_res.pvalues_alpha[i, j]
            t     = coeff / vecm_res.stderr_alpha[i, j]
            f.write(f"{'EC'+str(j+1)+' -> '+TARGET_COLS[i]:<35} {coeff:>12.4f} "
                    f"{t:>12.2f} {p:>12.4f} {get_sig_stars(p)}\n")
    f.write("\n")
 
    # SECTION 4
    f.write("SECTION 4: CONTEMPORANEOUS STRUCTURAL IMPACTS (A-MATRIX)\n")
    f.write(f"{'Immediate Shock Path':<45} {'Estimate':>12} {'t-stat':>12} {'p-value':>12}\n")
    f.write(subline)
    p_idx = 0
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if A[i, j] == 'E':
                name = f"{TARGET_COLS[j]} shock on {TARGET_COLS[i]}"
                f.write(f"{name:<45} {svar_params[p_idx]:>12.4f} "
                        f"{svar_t[p_idx]:>12.2f} {svar_p[p_idx]:>12.4f} "
                        f"{get_sig_stars(svar_p[p_idx])}\n")
                p_idx += 1
    f.write("\n")
 
    # # SECTION 5
    # f.write("SECTION 5: RESIDUAL DIAGNOSTICS\n")
    # f.write(subline)
    # f.write(f"{'Autocorrelation (Ljung-Box p):':<40} {white_p:<10.4f} "
    #         f"{'[PASSED]' if white_p > 0.05 else '[FAILED]'}\n")
    # f.write(f"{'Normality (Jarque-Bera p):':<40} {norm_p:<10.4f} "
    #         f"{'[PASSED]' if norm_p > 0.05 else '[FAILED]'}\n")
    # f.write(f"{'Heteroscedasticity (ARCH p):':<40} {arch_p:<10.4f} "
    #         f"{'[PASSED]' if arch_p > 0.05 else '[FAILED]'}\n")
    # f.write(subline)
 
    # SECTION 6
    f.write("SECTION 6: BLOCK EXOGENEITY (GRANGER-CAUSALITY WALD TESTS)\n")
    f.write(f"  H0: All other variables do NOT Granger-cause the target variable\n\n")
    f.write(f"{'Target Variable':<30} {'Chi2 / F-stat':>15} {'df':>6} {'p-value':>12}\n")
    f.write(subline)
    for target, res in block_exog_results.items():
        if np.isnan(res['p']):
            f.write(f"{target:<30} {'ERROR':>15}\n")
        else:
            f.write(f"{target:<30} {res['stat']:>15.4f} {str(res['df']):>6} "
                    f"{res['p']:>12.4f} {get_sig_stars(res['p'])}\n")
    f.write("\n")
    f.write(subline)
    f.write(line)
 
print("Academic report saved.")
 

# 12. ACCURACY TABLE PNG  (in-sample + out-of-sample rows)
acc_data = [
    # ["Structural VECM (In-Sample)",
    #  f"{rmse_is:.4f}", f"{mae_is:.4f}", f"{mape_is:.2f}%", f"{mase_is:.4f}"],
    ["Structural VECM",
     f"{rmse_oos:.4f}", f"{mae_oos:.4f}", f"{mape_oos:.2f}%", f"{mase_oos:.4f}"],
]
fig, ax = plt.subplots(figsize=(14, 4))
ax.axis('off')
acc_table = ax.table(
    cellText=acc_data,
    colLabels=["Model", "RMSE", "MAE", "MAPE (%)", "MASE"],
    loc='center', cellLoc='center',
    colColours=["#e6f3ff"] * 5
)
acc_table.auto_set_font_size(False)
acc_table.set_fontsize(11)
acc_table.scale(1.2, 2.5)
plt.savefig(f'{output_dir}/SVCM_Accuracy_Metrics_Style.png', bbox_inches='tight', dpi=300)
plt.close()
print("Accuracy table PNG saved.")
 

# 13. DIAGNOSTIC LAGS TABLE 
def save_diagnostic_png(data_list, save_path, target_variable):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis('off')
    table = ax.table(
        cellText=data_list,
        colLabels=['Lag', 'LB p-val', 'Autocorr?', 'ARCH p-val', 'ARCH?'],
        loc='center', cellLoc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 3.2)
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(1.2)
        if row == 0:
            cell.set_facecolor('#e6f2ff')
            cell.set_text_props(weight='bold')
        else:
            cell.set_facecolor('white')
    plt.title(f"SVCM Residual Diagnostics: {target_variable}",
              fontsize=14, fontweight='bold', pad=25)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
 
save_diagnostic_png(
    diag_table_data,
    os.path.join(output_dir, "9.SVCM_Diagnostic_Lags_Table.png"),
    TARGET_VAR
)
print("Diagnostic lags table PNG saved.")
 

# 14. BLOCK EXOGENEITY BAR CHART
be_vars  = list(block_exog_results.keys())
be_pvals = [block_exog_results[v]['p'] for v in be_vars]
colors   = ['#2ecc71' if p > 0.05 else '#e74c3c' for p in be_pvals]
 
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(be_vars, [-np.log10(p) if p > 0 else 0 for p in be_pvals],
               color=colors, edgecolor='grey', linewidth=0.8)
ax.axvline(-np.log10(0.05), color='navy', linestyle='--', linewidth=1.2, label='p = 0.05')
ax.set_xlabel('-log₁₀(p-value)', fontsize=12)
ax.set_title('Block Exogeneity Test: Joint Granger-Causality\n(all other variables → target)',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
for bar, p in zip(bars, be_pvals):
    ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
            f'p={p:.3f}', va='center', fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "SVCM_Block_Exogeneity.png"), dpi=300, bbox_inches='tight')
plt.close()
print("Block exogeneity chart saved.")
 

# 15. IRF PLOT
irf = var_diff_res.irf(IRF_PERIODS)
fig = irf.plot(impulse=None, response=TARGET_VAR, orth=True,
               subplot_params={'hspace': 0.6})
fig.suptitle(f'Orthogonalised IRF → {TARGET_VAR}\n(SVCM, {IRF_PERIODS} periods)',
             fontsize=13, fontweight='bold', y=1.01)
plt.savefig(os.path.join(output_dir, "SVCM_IRF.png"), dpi=300, bbox_inches='tight')
plt.close()
print("IRF plot saved.")
 

# 16. FEVD PLOT
fevd = var_diff_res.fevd(IRF_PERIODS)
fig  = fevd.plot(figsize=(12, 8))
fig.suptitle(f'Forecast Error Variance Decomposition (FEVD)\n(SVCM, {IRF_PERIODS} periods)',
             fontsize=13, fontweight='bold', y=1.01)
plt.savefig(os.path.join(output_dir, "SVCM_FEVD.png"), dpi=300, bbox_inches='tight')
plt.close()
print("FEVD plot saved.")
 

# # 17. FORECAST PLOT  (train history + test actuals vs forecast)
# history_n  = len(data_train)-8
# hist_vals  = data_train[TARGET_VAR].values[-history_n:]
# fc_x_start = history_n - 1
# fc_x       = range(fc_x_start, fc_x_start + FORECAST_H + 1)
# test_x     = range(fc_x_start, fc_x_start + FORECAST_H)
 

 
# fig, ax = plt.subplots(figsize=(13, 5))
# ax.plot(range(history_n), hist_vals,
#         color='steelblue', linewidth=2, label='Train')
# ax.axvline(history_n - 1, color='grey', linestyle=':', linewidth=1.2,
#            label='Train / Test split')
# ax.plot(test_x, test_actual,
#         color='steelblue', linewidth=2, linestyle='-',
#         marker='o', markersize=4, label='Test (actual)')
# ax.plot(fc_x, np.concatenate([[hist_vals[-1]], fc_mean]),
#         color='darkorange', linewidth=2, linestyle='--', label='Forecast')
# ax.fill_between(fc_x,
#                 np.concatenate([[hist_vals[-1]], fc_lower]),
#                 np.concatenate([[hist_vals[-1]], fc_upper]),
#                 color='darkorange', alpha=0.15, label='95% CI')
# ax.set_title(f'SVCM Forecast vs Actuals: {TARGET_VAR}\n'
#              f'(Test: {TEST_START} onward, {FORECAST_H} quarters)',
#              fontsize=13, fontweight='bold')
# ax.set_xlabel('Time (quarters)')
# ax.set_ylabel(TARGET_VAR)
# ax.legend(fontsize=10)
# plt.tight_layout()
# plt.savefig(os.path.join(output_dir, "SVCM_Forecast.png"), dpi=300, bbox_inches='tight')
# plt.close()
# print("Forecast plot saved.")
 
# print("\nAll outputs written to:", output_dir)
import matplotlib.dates as mdates
import pandas as pd
import numpy as np

# 1. GENERATE FRESH DATE INDICES
# This creates a perfect sequence of quarters starting from 2000-Q1
full_date_range = pd.date_range(start='2000-01-01', periods=len(data_all), freq='QS')

# Assign these clean dates to your train and test sets
train_len = len(data_train)
test_len  = len(data_test)

clean_hist_idx = full_date_range[:train_len]
clean_test_idx = full_date_range[train_len:train_len + test_len]
clean_fc_idx   = [clean_hist_idx[-1]] + list(clean_test_idx)

# 2. PLOT
fig, ax = plt.subplots(figsize=(15, 6))

# Plot History using the raw values and our new clean index
ax.plot(clean_hist_idx, data_train[TARGET_VAR].values,
        color='black', linewidth=1.5, label='History')

# Plot Actual (Test)
ax.plot(clean_test_idx, data_test[TARGET_VAR].values,
        color='black', linewidth=1.5, marker='o', markersize=4, label='Actual')

# Plot Forecast
fc_plot_vals = np.concatenate([[data_train[TARGET_VAR].values[-1]], fc_mean])
ax.plot(clean_fc_idx, fc_plot_vals,
        color='crimson', linewidth=2, linestyle='--', 
        label=f'SVCM Forecast (RMSE: {rmse_oos:.4f})')

# 3. CONFIDENCE INTERVAL
ax.fill_between(clean_fc_idx,
                np.concatenate([[data_train[TARGET_VAR].values[-1]], fc_lower]),
                np.concatenate([[data_train[TARGET_VAR].values[-1]], fc_upper]),
                color='crimson', alpha=0.1, label='95% CI')

# 4. FORMATTING
ax.axvline(clean_hist_idx[-1], color='grey', linestyle=':', linewidth=1.5, label='Train/Test Split')

# Set the view from 2000 to the end of the forecast
ax.set_xlim(clean_hist_idx[0], clean_test_idx[-1])

# Fix X-axis labels to show Years
ax.xaxis.set_major_locator(mdates.YearLocator(2)) 
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

ax.grid(True, alpha=0.2)
ax.set_title(f'SVCM Forecast vs Actuals: {TARGET_VAR}', fontsize=14, fontweight='bold')
ax.set_ylabel(TARGET_VAR)
ax.set_xlabel('Year')
ax.legend(loc='upper left', frameon=True)

# plt.tight_layout()
plt.savefig(os.path.join(output_dir, "SVCM_Forecast.png"), dpi=300)
