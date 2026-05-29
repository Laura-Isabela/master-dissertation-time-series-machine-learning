from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import runpy
import warnings
from scipy.stats import norm
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Setup Folders
output_dir = 'multivariate_ml/6_diebold_mariano'
os.makedirs(output_dir, exist_ok=True)

def diebold_mariano_test(y_true, y_pred1, y_pred2):
    e1 = (y_true - y_pred1)**2
    e2 = (y_true - y_pred2)**2
    d = e1 - e2
    if np.var(d) == 0: return 1.0
    dm_stat = np.mean(d) / np.sqrt(np.var(d, ddof=1) / len(d))
    return 2 * (1 - norm.cdf(np.abs(dm_stat)))

def calculate_mase(y_true, y_pred, y_train_target):
    n = len(y_train_target)
    d = np.abs(np.diff(y_train_target)).sum() / (n - 1)
    return np.abs(y_true - y_pred).mean() / d

def save_table_as_png(df, filename, title):
    df_formatted = df.copy()
    for col in df_formatted.columns:
        df_formatted[col] = df_formatted[col].apply(
            lambda x: f"{x:.2f}" if isinstance(x, (int, float, np.float64, np.float32)) else x
        )
    df_plot = df_formatted.reset_index()
    
    fig, ax = plt.subplots(figsize=(16, len(df_plot) * 0.8 + 1.5)) 
    ax.axis('off')
    table = ax.table(cellText=df_plot.values, colLabels=df_plot.columns, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2.5) 
    
    # Styling
    header_color = '#e6f2ff' 
    for (row, col), cell in table.get_celld().items():
        if row == 0: 
            cell.set_facecolor(header_color)
            cell.set_text_props(weight='bold')
        else:
            cell.set_facecolor('white')
            
    plt.title(title, fontsize=14, pad=20, weight='bold')
    plt.savefig(os.path.join(output_dir, filename), bbox_inches='tight', pad_inches=0.5, dpi=300)
    plt.close()

if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    print("--- Executing individual model scripts to extract exact predictions ---")
    print("This guarantees identical results by capturing their exact in-memory outputs.\n")

    # 2. Execute scripts and capture their global variables
    print(">> Running 1_ridge_regression.py ...")
    vars_ridge = runpy.run_path('multivariate_ml/1_ridge_regression_ml.py', run_name='__main__')

    print(">> Running 2_random_forest.py ...")
    vars_rf = runpy.run_path('multivariate_ml/2_random_forest_ml.py', run_name='__main__')

    print(">> Running 3_xgboost.py ...")
    vars_xgb = runpy.run_path('multivariate_ml/3_xgboost_ml.py', run_name='__main__')

    print(">> Running 4_lightgbm.py ...")
    vars_lgb = runpy.run_path('multivariate_ml/4_lightgbm_ml.py', run_name='__main__')

    print(">> Running 5_lstm.py ...")
    vars_lstm = runpy.run_path('multivariate_ml/5_lstm_ml.py', run_name='__main__')

    print(">> Running ARDL.py ...")
    vars_ardl = runpy.run_path('multivariate_ts/ARDL.py', run_name='__main__')

    # 3. Aggregate Results Directly from the Memory of the Models
    print("\n--- Aggregating Results ---")
    
    y_test = vars_ridge['y_test']
    prev_actual = vars_ridge['X_test_prev_actual']
    y_train = vars_ridge['y_train']
    
    df_all = pd.DataFrame(index=y_test.index)
    df_all['Actual'] = y_test.values
    df_all['Prev_Month'] = prev_actual.values
    
    df_all['Ridge Regression'] = vars_ridge['y_pred']
    df_all['Random Forest'] = vars_rf['y_pred']
    df_all['XGBoost'] = vars_xgb['y_pred']
    df_all['LightGBM'] = vars_lgb['y_pred']
    df_all['LSTM'] = vars_lstm['y_pred_rescaled']
    df_all['ARDL'] = vars_ardl['fc_unemp']

    models = ['Ridge Regression', 'Random Forest', 'XGBoost', 'LightGBM', 'LSTM', 'ARDL']
    
    # Specific arrays from the LSTM environment to bypass identical rescaling quirks
    y_true_raw = vars_lstm['y_true_raw']
    prev_raw = vars_lstm['prev_raw']
    lstm_mase_denom = vars_lstm['mase_denominator']

    # 4. Metrics & Statistical Analysis
    reg_metrics = []
    
    for m in models:
        y_p = df_all[m].values
        
        if m == 'LSTM':
            true_vals = y_true_raw
            mase_val = mean_absolute_error(true_vals, y_p) / lstm_mase_denom
        elif m == 'ARDL':
            true_vals = y_test.values
            mase_val = mean_absolute_error(true_vals, y_p) / vars_ardl['mase_denominator']
        else:
            true_vals = y_test.values
            mase_val = calculate_mase(true_vals, y_p, y_train.values)

        reg_metrics.append({
            'Model': m, 'RMSE': np.sqrt(mean_squared_error(true_vals, y_p)),
            'MAE': mean_absolute_error(true_vals, y_p),
            'MAPE': np.mean(np.abs((true_vals - y_p) / true_vals)) * 100,
            'MASE': mase_val
        })
        
    df_reg = pd.DataFrame(reg_metrics).set_index('Model')
    df_reg = df_reg.sort_values(by='RMSE')

    save_table_as_png(df_reg, 'summary_regression_table.png', 'Multivariate Model Performance: Regression Metrics')

    # 5. Diebold-Mariano Heatmaps
    dm_matrix = pd.DataFrame(index=models, columns=models, dtype=float)
    for m1 in models:
        for m2 in models:
            dm_matrix.loc[m1, m2] = diebold_mariano_test(y_test.values, df_all[m1].values, df_all[m2].values)


    formatted_dm = dm_matrix.astype(float).values
    model_names = models
    # Binary significance heatmap
    my_cmap    = ListedColormap(["#1f77b4", "#e6f3ff"])
    color_data = np.where(formatted_dm < 0.05, 0, 1)

    plt.figure(figsize=(12, 10))
    sns.heatmap(color_data, annot=formatted_dm, fmt=".2f", cmap=my_cmap,
                cbar=False, linewidths=1, linecolor='white',
                xticklabels=model_names, yticklabels=model_names)
    dark_patch  = mpatches.Patch(color='#1f77b4', label='Significant (p < 0.05)')
    light_patch = mpatches.Patch(color='#e6f3ff', label='Not Significant (p ≥ 0.05)')
    plt.legend(handles=[dark_patch, light_patch],
               bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.savefig(os.path.join(output_dir, 'dm_heatmap_binary.png'),
                bbox_inches='tight', dpi=300)
    plt.close()

    # 6. Feature Importance Comparison
    print("\nGenerating combined feature importance plot...")

    ml_models = ['Ridge Regression', 'Random Forest', 'XGBoost', 'LightGBM', 'LSTM']

    all_importances = {
        'Ridge Regression': (vars_ridge['importances'], vars_ridge['X_train'].columns),
        'Random Forest': (vars_rf['importances'], vars_rf['X_train'].columns),
        'XGBoost': (vars_xgb['importances'], vars_xgb['X_train'].columns),
        'LightGBM': (vars_lgb['importances'], vars_lgb['X_train'].columns),
        'LSTM': (vars_lstm['importances'], vars_lstm['feature_names'])
    }

    fig = plt.figure(figsize=(15, 18))
    fig.suptitle('Multivariate Model Feature Importances (Top 15)', fontsize=16, y=0.96)

    axes = [
        plt.subplot2grid((3, 2), (0, 0)),
        plt.subplot2grid((3, 2), (0, 1)),
        plt.subplot2grid((3, 2), (1, 0)),
        plt.subplot2grid((3, 2), (1, 1)),
        plt.subplot2grid((3, 2), (2, 0))
    ]

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    for i, model_name in enumerate(ml_models):
        ax = axes[i]
        importances, feature_names = all_importances[model_name]
        
        if not isinstance(feature_names, list):
            feature_names = feature_names.tolist()

        sorted_indices = np.argsort(importances)
        top_indices = sorted_indices[-15:]
        
        ax.barh(range(len(top_indices)), importances[top_indices], color=colors[i], align='center')
        ax.set_yticks(range(len(top_indices)))
        ax.set_yticklabels([feature_names[j] for j in top_indices])
        ax.set_title(model_name)
        ax.grid(axis='x', linestyle='--', alpha=0.7)
        ax.set_xlabel('Relative Importance')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(output_dir, 'multivariate_feature_importance_comparison.png'), bbox_inches='tight', dpi=300)
    plt.close()

    # 7. Forecast Plot (Full History)
    plt.figure(figsize=(15, 8))

    # Grab the historical training data directly from the Ridge dictionary to be precise
    train_history = vars_ridge['y_train']
    plt.plot(train_history.index, train_history.values, label='Historical (Train)', color='black', alpha=0.3)

    plt.plot(df_all.index, df_all['Actual'], label='Actual (Test)', color='black', linewidth=2)

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    for i, m in enumerate(models):
        plt.plot(df_all.index, df_all[m], label=m, linestyle='--', color=colors[i], alpha=0.8)

    plt.title('Multivariate Unemployment Rate Forecast: Full History & Model Comparison', fontsize=14, weight='bold', pad=15)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Unemployment Rate (%)', fontsize=12)

    plt.legend(loc='upper left', frameon=True, ncol=2)
    plt.grid(True, alpha=0.3)

    plt.savefig(os.path.join(output_dir, 'multivariate_forecast_full_history.png'), bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"\nAnalysis complete. Exact predictions taken from base scripts. All files saved to {output_dir}")