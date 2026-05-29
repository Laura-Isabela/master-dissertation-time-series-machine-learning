import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import runpy
import warnings
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

warnings.filterwarnings("ignore")

# 1. Setup Output
output_dir = 'ts_models_resid/resid_output'
os.makedirs(output_dir, exist_ok=True)

def save_table_png(df, filename, title):
    fig, ax = plt.subplots(figsize=(8, len(df) * 0.6 + 1.5))
    ax.axis('off')
    
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc='center',
        cellLoc='center'
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2.5)
    
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor('#e6f2ff')
            cell.set_text_props(weight='bold')
        else:
            cell.set_facecolor('white')
            
    plt.title(title, fontsize=14, pad=20, weight='bold')
    plt.savefig(os.path.join(output_dir, filename), bbox_inches='tight', dpi=300)
    plt.close()

if __name__ == '__main__':
    print("--- Executing Time Series Models for Residual Diagnostics ---")
    print("This will execute the scripts to extract their exact in-memory residuals.\n")

    print(">> Running 2_exponential_smoothing.py ...")
    vars_hw = runpy.run_path('univariate_ts/2_exponential_smoothing.py', run_name='__main__')

    print(">> Running 5_setar.py ...")
    vars_setar = runpy.run_path('univariate_ts/5_setar.py', run_name='__main__')

    print(">> Running 6_theta.py ...")
    vars_theta = runpy.run_path('univariate_ts/6_theta.py', run_name='__main__')

    print(">> Running 7_llar.py ...")
    vars_llar = runpy.run_path('univariate_ts/7_llar.py', run_name='__main__')

    print(">> Running 8_TBATS.py ...")
    vars_tbats = runpy.run_path('univariate_ts/8_TBATS.py', run_name='__main__')

    print(">> Running ARDL.py ...")
    vars_ardl = runpy.run_path('multivariate_ts/ARDL.py', run_name='__main__')

    print("\n--- Aggregating Residuals ---")
    models_resids = {
        'Holt-Winters (Add)': vars_hw['results'][0]['Model_Object'].resid,
        'Holt-Winters (Mul)': vars_hw['results'][1]['Model_Object'].resid,
        'SETAR': vars_setar['active_resids'],
        'Theta': vars_theta['clean_residuals'],
        'LLAR': vars_llar['residuals'],
        'TBATS': vars_tbats['residuals'],
        'ARDL': vars_ardl['resids']
    }

    diag_data = []
    LAG_TO_TEST = 24  # Standard lag for testing residuals
    
    for model_name, resid_series in models_resids.items():
        resids_clean = pd.Series(resid_series).dropna()
        
        # Dynamically adjust lag if dataset is very short
        current_lag = LAG_TO_TEST if len(resids_clean) > LAG_TO_TEST else len(resids_clean) - 1
        
        lb_p = acorr_ljungbox(resids_clean, lags=[current_lag], return_df=True)['lb_pvalue'].values[0]
        arch_p = het_arch(resids_clean, nlags=current_lag)[1]
        
        diag_data.append({
            'Model': model_name,
            'Autocorrelation': f"{lb_p:.2f}",
            'ARCH Effects': f"{arch_p:.2f}"
        })

    df_diag = pd.DataFrame(diag_data)
    save_table_png(df_diag, 'ts_residual_diagnostics.png', f'Time Series Models: Residual Diagnostics (Lag {LAG_TO_TEST})')
    
    print(f"\nAnalysis complete. Table saved to: {output_dir}/ts_residual_diagnostics.png")