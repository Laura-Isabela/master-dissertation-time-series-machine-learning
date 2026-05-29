import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
import matplotlib.pyplot as plt
import os

# 1. LOAD AND MERGE DATA
# Replace these filenames with your actual local file paths
df_unemp = pd.read_csv('data/Unemployment_quarterly.csv')
df_gdp = pd.read_csv('data/GDP_Growth.csv')
df_inflation = pd.read_csv('data/Inflation_rate.csv')
df_labor = pd.read_csv('data/Labour Cost Index.csv')

# Merging all 4 into a single dataframe on the 'Date' column
df = df_unemp.merge(df_gdp, on='Date').merge(df_inflation, on='Date').merge(df_labor, on='Date')

# EXPORT FINAL CSV
df.to_csv("data/Multivariate_data.csv", index=False)

import os
import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
import matplotlib.pyplot as plt
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.vector_ar.vecm import coint_johansen

# 1. Setup
output_dir = "multivariate_ts/statinarity_output"
os.makedirs(output_dir, exist_ok=True)

# Load your merged data
df = pd.read_csv("data/Multivariate_data.csv")
# Removed ln_Inflation from the requirements
variables = ['Unemployment', 'GDP', 'Inflation', 'Labour Cost Index']

def run_adf_suite(data, var_list, test_name):
    results = []
    for var in var_list:
        if var not in data.columns:
            continue
            
        series = data[var].dropna()
        # Use 'ct' for GDP levels (trend stationary check), 'c' for others
        reg = 'ct' if (var == 'GDP' or var == 'ln_GDP') and 'Diff' not in test_name else 'c'
        
        res = adfuller(series, regression=reg, autolag='AIC')
        results.append({
            'Test': f"{var}",
            'Null Hypothesis': 'Has Unit Root',
            'Statistic': round(res[0], 2),
            'p-value': round(res[1], 4),
            'Result': "Stationary" if res[1] < 0.05 else "Non-Stationary",
            'Crit (1%)': round(res[4]['1%'], 2),
            'Crit (5%)': round(res[4]['5%'], 2)
        })
    return pd.DataFrame(results)

def save_table_png(df_res, filename, title=""):
    fig, ax = plt.subplots(figsize=(12, len(df_res)*0.7 + 1))
    ax.axis('off')
    if title:
        ax.set_title(title, fontweight='bold', pad=20)
    tbl = ax.table(cellText=df_res.values, colLabels=df_res.columns, loc='center', cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.2, 2.2)
    for (i, j), cell in tbl.get_celld().items():
        if i == 0:
            cell.set_text_props(weight='bold')
            cell.set_facecolor('#e6f2ff')
    plt.savefig(f"{output_dir}/{filename}", bbox_inches='tight', dpi=200)
    plt.close()

# --- STEP 0: SUMMARY STATISTICS ---
summary_stats = df[variables].describe().T
summary_stats['median'] = df[variables].median()
summary_stats = summary_stats[['mean', 'median', 'std', 'min', 'max']]
summary_stats.columns = ['Mean', 'Median', 'Std', 'Min', 'Max']

for col in summary_stats.columns:
    summary_stats[col] = summary_stats[col].apply(lambda x: f"{x:.2f}")
        
summary_stats.reset_index(inplace=True)
summary_stats.rename(columns={'index': 'Variable'}, inplace=True)
save_table_png(summary_stats, "00_summary_statistics.png", title="Summary Statistics")


# --- STEP 1: ORIGINAL DATA (LEVELS) ---
table_level = run_adf_suite(df, variables, "ADF Level")
save_table_png(table_level, "01_adf_original_levels.png")

# --- STEP 2: FIRST DIFFERENCE (ALL 4) ---
variables_diff = ['Unemployment', 'GDP', 'Labour Cost Index']

df_diff = df[variables_diff].diff().dropna()
table_diff = run_adf_suite(df_diff, variables, "ADF 1st Diff")
save_table_png(table_diff, "02_adf_first_difference.png")


# # --- STEP 4: PREPARE FINAL DATASET ---
# # Note: If Inflation is I(2), standard Johansen VECM typically requires I(1) variables.
# # We will use the first difference of Inflation in the system if the goal is a VECM,
# # or the second difference if you require strict stationarity for a standard VAR.

data_clean = df[['Date', 'Unemployment', 'GDP', 'Inflation', 'Labour Cost Index']].dropna()
# data_clean.to_csv("data/Multivariate_data_new.csv", index=False)

# --- STEP 5: SEASONAL DUMMIES & EXOGENOUS SETUP ---
df['Date_dt'] = pd.to_datetime(df['Date'])
df['Quarter'] = df['Date_dt'].dt.quarter
df['S1'] = (df['Quarter'] == 1).astype(int)
df['S2'] = (df['Quarter'] == 2).astype(int)
df['S3'] = (df['Quarter'] == 3).astype(int)

# IMPORTANT: Inflation is I(0), so we treat it as exogenous along with seasonal dummies
# We only test for cointegration among the I(1) variables
exog_vars = df.loc[data_clean.index, ['S1', 'S2', 'S3', 'Inflation']]
var_data = data_clean[['Unemployment', 'GDP', 'Labour Cost Index']]

# --- STEP 6: LAG SELECTION ---
# We include Inflation in the exogenous block for lag selection
model_var = VAR(var_data, exog=exog_vars)
lag_selection = model_var.select_order(maxlags=12)
optimal_lag = lag_selection.selected_orders['aic']
print(f"Optimal Lag (AIC) chosen: {optimal_lag}")

# # --- STEP 7: JOHANSEN COINTEGRATION ---
# # Testing cointegration among Unemployment, GDP, and Labour Cost Index.
# # Inflation is excluded from 'var_data' here to avoid rank distortion.
# k_diff = max(0, optimal_lag - 1)
# johansen_res = coint_johansen(var_data, det_order=0, k_ar_diff=k_diff)

# trace_stats = pd.DataFrame({
#     'Trace Statistic': np.round(johansen_res.lr1, 2),
#     'Crit (95%)': np.round(johansen_res.cvt[:, 1], 2)
# }, index=[f'r <= {i}' for i in range(len(johansen_res.lr1))])

# # Calculate Rank
# rank = 0
# for i in range(len(johansen_res.lr1)):
#     if johansen_res.lr1[i] > johansen_res.cvt[i, 1]:
#         rank += 1
#     else:
#         break

# trace_stats['Significant'] = ["Yes" if i < rank else "No" for i in range(len(trace_stats))]

# # Final Save
# save_table_png(trace_stats, "10.3.Johansen_Results.png", 
#                title=f"Johansen Test (Rank r={rank} | I(1) Vars Only)")
# trace_stats.to_csv(f"{output_dir}/10.3.Johansen_Results.csv")

# print(f"Analysis Complete. Rank: {rank}.")
# print("Note: Inflation treated as I(0) exogenous variable.")