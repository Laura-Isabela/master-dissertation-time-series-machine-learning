import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import itertools
import warnings
import random
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

# --- Helper Function for MASE ---
def mean_absolute_scaled_error(y_true, y_pred, y_train):
    """Calculates Mean Absolute Scaled Error."""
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

output_dir = 'univariate_ts/3_sarimax_ppi_output'
os.makedirs(output_dir, exist_ok=True)

# --- 2. Data Preparation ---
# Load Unemployment
df = pd.read_csv('data/Unemployment_Rate.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)
df.index.freq = 'MS'

# Load PPI
ppi_df = pd.read_csv('data/PPI_u.csv') 
ppi_df['Date'] = pd.to_datetime(ppi_df['Date'])
ppi_df.set_index('Date', inplace=True)
ppi_df.index.freq = 'MS'

# Align datasets
common_idx = df.index.intersection(ppi_df.index)
target = df.loc[common_idx, 'Unemployment_Rate']
exog_all = ppi_df.loc[common_idx, ['PPI']]

# --- STRICT DATE SPLIT (Test: Jan 2024 - Jan 2026) ---
test_start_date = '2024-01-01'
train = target[:test_start_date].iloc[:-1]  # Data before 2024
test = target[test_start_date:]             # 2024, 2025, Jan 2026

exog_train = exog_all.loc[train.index]
exog_test = exog_all.loc[test.index]

print(f"Data aligned.\nTraining: {train.index[0].date()} to {train.index[-1].date()}")
print(f"Testing: {test.index[0].date()} to {test.index[-1].date()} ({len(test)} months)")

# --- 3. SARIMAX Grid Search with PPI ---

p_vals = range(0, 3)    # 0, 1, 2
d_vals = [1]            # Keeping 1 is usually best for unemployment
q_vals = range(0, 2)    # 0, 1, 2

P_vals = range(0, 1)    # 0, 1, 2 (Crucial for Lag 12 issues)
D_vals = [0]         # Testing both seasonal differencing and no differencing
Q_vals = range(0, 1)    # 0, 1, 2
s = 12 

pdq_combos = list(itertools.product(p_vals, d_vals, q_vals))
seasonal_combos = list(itertools.product(P_vals, D_vals, Q_vals, [s]))

grid_results = []
print("\nRunning SARIMAX (with PPI) Grid Search...")

for p in pdq_combos:
    for s_p in seasonal_combos:
        try:
            model = SARIMAX(train, order=p, seasonal_order=s_p, exog=exog_train,
                            enforce_stationarity=False, enforce_invertibility=False)
            res = model.fit(disp=False)
            grid_results.append({
                'Order': str(p),
                'Seasonal_Order': str(s_p),
                'AIC': res.aic,
                'BIC': res.bic
            })
        except:
            continue

metrics_df = pd.DataFrame(grid_results).sort_values('BIC').reset_index(drop=True)
metrics_df.to_csv(f'{output_dir}/1.SARIMAX_PPI_Grid_Results.csv', index=False)

# --- 4. Validate Top 2 SARIMAX Models ---
top_2 = metrics_df.head(2)
final_accuracy_data = []

for i, row in top_2.iterrows():
    rank = i + 1
    order = eval(row['Order'])
    s_order = eval(row['Seasonal_Order'])
    model_label = f"SARIMAX_{order}x{s_order}"
    model_id = model_label.replace(' ', '').replace(',', '_').replace('(', '').replace(')', '')
    
    print(f"Validating Rank {rank}: {model_label}")

    # Fit Model
    model_fit = SARIMAX(train, order=order, seasonal_order=s_order, exog=exog_train).fit(disp=False)

    # A. Metrics Calculation
    forecast_res = model_fit.get_forecast(steps=len(test), exog=exog_test)
    f_mean = forecast_res.predicted_mean
    
    rmse = np.sqrt(mean_squared_error(test, f_mean))
    mae = mean_absolute_error(test, f_mean)
    mape = mean_absolute_percentage_error(test, f_mean) * 100
    mase = mean_absolute_scaled_error(test.values, f_mean.values, train.values)
    
    final_accuracy_data.append([model_label, f"{rmse:.4f}", f"{mae:.4f}", f"{mape:.2f}%", f"{mase:.4f}"])

    with open(f'{output_dir}/2.SARIMAX_PPI_{model_id}_Summary.txt', 'w') as f:
         f.write(model_fit.summary().as_text())

    # B. Diagnostic Tables (Ljung-Box & ARCH)
    diag_rows = []
    for lag in [12, 24, 36, 48]:
        # Ljung-Box
        lb_p = acorr_ljungbox(model_fit.resid, lags=[lag], return_df=True)['lb_pvalue'].values[0]
        # ARCH (Engle's LM test - returns LM-stat p-value at index 1)
        arch_p = het_arch(model_fit.resid, nlags=lag)[1]
        
        diag_rows.append([
            lag, 
            f"{lb_p:.4f}", "Yes" if lb_p < 0.05 else "No",
            f"{arch_p:.4f}", "Yes" if arch_p < 0.05 else "No"
        ])
    
    # Generate individual diagnostic table PNG
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('off')
    col_labels = ["Lag (Months)", "LB p-val", "Autocorr?", "ARCH p-val", "ARCH Effects?"]
    diag_table = ax.table(cellText=diag_rows, colLabels=col_labels, loc='center', cellLoc='center', colColours=["#e6f3ff"]*5)
    diag_table.auto_set_font_size(False)
    diag_table.set_fontsize(10)
    diag_table.scale(1.2, 2.5)
    plt.title(f"Residual Diagnostics: {model_label}", fontsize=12, pad=20)
    plt.savefig(f'{output_dir}/3.Diagnostics_{model_id}.png', bbox_inches='tight', dpi=300)
    plt.close()

    # C. Forecast Plot
    plt.figure(figsize=(12, 6))
    plt.plot(train, label='Train', color='black',linewidth=1)
    plt.plot(test, label='Actual (2024-2026)', color='black', linewidth=1)
    plt.plot(f_mean, label=f'Forecast (RMSE: {rmse:.3f})', color='darkorange', linestyle='--')
    plt.title(f"{model_label} Forecast Validation")
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.savefig(f'{output_dir}/4.Forecast_Plot_{model_id}.png', dpi=300)
    plt.close()

# --- 5. Final Accuracy Comparison Table ---
fig, ax = plt.subplots(figsize=(12, 3))
ax.axis('off')
acc_cols = ["Model Configuration", "RMSE", "MAE", "MAPE (%)", "MASE"]
the_table = ax.table(cellText=final_accuracy_data, colLabels=acc_cols, loc='center', cellLoc='center', colColours=["#e6f3ff"]*5)
the_table.auto_set_font_size(False)
the_table.set_fontsize(10)
the_table.scale(1.2, 2.5)

plt.savefig(f'{output_dir}/5.Final_SARIMAX_PPI_Metrics.png', bbox_inches='tight', dpi=300)
plt.close()

print(f"\nSARIMAX Analysis Complete. Results and tables saved in: {output_dir}")



# --- 6. Diebold-Mariano Test (Continuation) ---

def dm_test(actual, pred1, pred2, h=1):
    """
    Diebold-Mariano test for predictive accuracy.
    """
    from scipy.stats import t
    e1 = actual - pred1
    e2 = actual - pred2
    
    # Using Squared Error Loss (MSE-based)
    d = e1**2 - e2**2
    
    mean_d = np.mean(d)
    n = len(d)
    
    def autocov(x, lag):
        return np.cov(x[lag:], x[:-lag])[0][1] if lag > 0 else np.var(x)

    var_d = autocov(d, 0)
    for i in range(1, h):
        var_d += 2 * autocov(d, i)
        
    dm_stat = mean_d / np.sqrt(var_d / n)
    
    # Harvey-Leybourne-Newbold Correction for small samples/long horizons
    hln_correction = np.sqrt((n + 1 - 2*h + (h/n)*(h-1)) / n)
    dm_stat_corrected = dm_stat * hln_correction
    
    p_value = 2 * (1 - t.cdf(np.abs(dm_stat_corrected), df=n - 1))
    return dm_stat_corrected, p_value

# We need the actual forecast arrays from the top 2 models
# (I am adding a quick re-run here to ensure we have the variables in memory)
all_forecast_vectors = []
for i, row in top_2.iterrows():
    order = eval(row['Order'])
    s_order = eval(row['Seasonal_Order'])
    m_fit = SARIMAX(train, order=order, seasonal_order=s_order, exog=exog_train).fit(disp=False)
    all_forecast_vectors.append(m_fit.get_forecast(steps=len(test), exog=exog_test).predicted_mean)

if len(all_forecast_vectors) >= 2:
    print("\n" + "="*40)
    print("DIEBOLD-MARIANO TEST: Rank 1 vs Rank 2")
    print("="*40)
    
    # h = len(test) because we are doing a multi-step forecast for the whole test period
    dm_stat, p_val = dm_test(test.values, all_forecast_vectors[0].values, all_forecast_vectors[1].values, h=1)
    
    print(f"Model 1: {top_2.iloc[0]['Order']} x {top_2.iloc[0]['Seasonal_Order']}")
    print(f"Model 2: {top_2.iloc[1]['Order']} x {top_2.iloc[1]['Seasonal_Order']}")
    print(f"DM Statistic: {dm_stat:.4f}")
    print(f"P-Value:      {p_val:.4f}")
    
    if p_val < 0.05:
        print("\nRESULT: Statistically Significant Difference.")
        print("One model is definitively more accurate than the other.")
    else:
        print("\nRESULT: No Significant Difference.")
        print("The difference in RMSE is likely due to random chance.")
        print(f"Choose the model with lower BIC: {top_2.iloc[0]['Order']}")