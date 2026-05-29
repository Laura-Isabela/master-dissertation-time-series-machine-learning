import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from statsmodels.tsa.ardl import ardl_select_order
import warnings
import runpy
import seaborn as sns
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
from scipy.stats import norm

warnings.filterwarnings("ignore")

# 1. Setup Output
output_dir = 'final/comparison_output'
os.makedirs(output_dir, exist_ok=True)

def diebold_mariano_test(y_true, y_pred1, y_pred2):
    e1 = (y_true - y_pred1)**2
    e2 = (y_true - y_pred2)**2
    d = e1 - e2
    if np.var(d) == 0: return 1.0
    dm_stat = np.mean(d) / np.sqrt(np.var(d, ddof=1) / len(d))
    return 2 * (1 - norm.cdf(np.abs(dm_stat)))


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    print("--- Executing individual model scripts to extract exact predictions ---")
    print("This guarantees identical results by capturing their exact in-memory outputs.\n")

    print(">> Running 3_xgboost.py ...")
    vars_xgboost = runpy.run_path('univariate_ml/3_xgboost.py', run_name='__main__')

    print(">> Running 5_lstm.py ...")
    vars_lstm = runpy.run_path('multivariate_ml/5_lstm_ml.py', run_name='__main__')

    print(">> Running ARDL.py ...")
    vars_ardl = runpy.run_path('multivariate_ts/ARDL.py', run_name='__main__')

    # 3. Aggregate Results Directly from the Memory of the Models
    print("\n--- Aggregating Results ---")
    
    y_test = vars_xgboost['y_test']
    prev_actual = vars_xgboost['X_test']['lag_1']
    y_train = vars_xgboost['y_train']
    
    df_all = pd.DataFrame(index=y_test.index)
    df_all['Actual'] = y_test.values
    df_all['Prev_Month'] = prev_actual.values
    
    df_all['XGBoost'] = vars_xgboost['y_pred']
    
    # LSTM and ARDL use quarterly data; align their indices so they merge properly into the monthly index
    quarterly_index = vars_ardl['test'].index
    df_all['LSTM'] = pd.Series(vars_lstm['y_pred_rescaled'], index=quarterly_index)
    df_all['ARDL'] = pd.Series(vars_ardl['fc_unemp'], index=quarterly_index)

    models = ['XGBoost', 'LSTM', 'ARDL']
    
    # Specific arrays from the LSTM environment to bypass identical rescaling quirks
    y_true_raw = vars_lstm['y_true_raw']
    prev_raw = vars_lstm['prev_raw']
    lstm_mase_denom = vars_lstm['mase_denominator']

    # Calculate the Ensemble Mean (interpolate quarterly to monthly for a smooth average)
    df_filled = df_all[models].interpolate(method='linear').ffill().bfill()
    df_all['Ensemble_Mean'] = df_filled.mean(axis=1)

    # --- Diebold-Mariano Test ---
    print("\nRunning Diebold-Mariano Test...")
    y_true_dm = df_all['Actual'].values
    dm_matrix = pd.DataFrame(index=models, columns=models, dtype=float)
    
    for m1 in models:
        for m2 in models:
            dm_matrix.loc[m1, m2] = diebold_mariano_test(y_true_dm, df_filled[m1].values, df_filled[m2].values)
            
    formatted_dm = dm_matrix.astype(float).values
    my_cmap = ListedColormap(["#1f77b4", "#e6f3ff"])
    color_data = np.where(formatted_dm < 0.05, 0, 1)

    plt.figure(figsize=(8, 6))
    sns.heatmap(color_data, annot=formatted_dm, fmt=".2f", cmap=my_cmap,
                cbar=False, linewidths=1, linecolor='white',
                xticklabels=models, yticklabels=models)
    dark_patch = mpatches.Patch(color='#1f77b4', label='Significant (p < 0.05)')
    light_patch = mpatches.Patch(color='#e6f3ff', label='Not Significant (p ≥ 0.05)')
    plt.legend(handles=[dark_patch, light_patch], bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.title('Diebold-Mariano Test: Significance (Binary)', fontsize=14, weight='bold', pad=15)
    plt.savefig(os.path.join(output_dir, 'final_dm_heatmap_binary.png'), bbox_inches='tight', dpi=300)
    plt.close()

     # 6. Forecast Plot (Full History)
    plt.figure(figsize=(15, 8))

    # Grab the historical training data directly from the Ridge dictionary to be precise
    train_history = vars_xgboost['y_train']
    plt.plot(train_history.index, train_history.values, color='black',linewidth=1,alpha=0.5)

    plt.plot(df_all.index, df_all['Actual'], label='Data', color='black', linewidth=1, alpha=1)

    colors = [ '#2ca02c', '#d62728', '#9467bd']
    for i, m in enumerate(models):
        # Drop NaNs so the quarterly models draw continuous lines rather than dots
        plot_data = df_all[m].dropna()
        plt.plot(plot_data.index, plot_data, label=m, color=colors[i], linewidth=2)

    plt.legend(loc='upper left', frameon=True, ncol=2)
    plt.grid(True, alpha=0.3)

    plt.savefig(os.path.join(output_dir, 'multivariate_final_forecast.png'), bbox_inches='tight', dpi=300)
    plt.close()

    # 7. Forecast Plot (Ensemble Mean Only)
    plt.figure(figsize=(15, 8))

    plt.plot(train_history.index, train_history.values, color='black', linewidth=1, alpha=0.5)
    plt.plot(df_all.index, df_all['Actual'], label='Data', color='black', linewidth=1, alpha=1)
    
    plt.plot(df_all.index, df_all['Ensemble_Mean'], label='Combined Forecast', color='#1f77b4', linewidth=2)

    plt.legend(loc='upper left', frameon=True)
    plt.grid(True, alpha=0.3)

    plt.savefig(os.path.join(output_dir, 'multivariate_final_ensemble_forecast.png'), bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"\nAnalysis complete. Exact predictions taken from base scripts. All files saved to {output_dir}")
