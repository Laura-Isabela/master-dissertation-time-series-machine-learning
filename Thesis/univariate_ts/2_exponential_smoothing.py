import random
import warnings
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import numpy as np
import os

# --- Helper Function for MASE ---
def mean_absolute_scaled_error(y_true, y_pred, y_train):
    """Calculates MASE for a univariate time series."""
    n = len(y_train)
    d = np.abs(np.diff(y_train)).sum() / (n - 1)
    errors = np.abs(y_true - y_pred)
    return errors.mean() / d

def run_holt_winters_analysis():
    """
    Executes the Holt-Winters analysis and returns all data, metrics, and models.
    """
    SEED = 42
    os.environ["PYTHONHASHSEED"] = str(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    warnings.filterwarnings("ignore")

    output_file = 'univariate_ts/2_exponential_smoothing_output'
    os.makedirs(output_file, exist_ok=True)

    # Load and Prepare Data
    df = pd.read_csv('data/Unemployment_Rate.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    df.index.freq = 'MS'

    target = df['Unemployment_Rate']
    
    # --- CUSTOM DATE SPLIT ---
    test_start_date = '2024-01-01'
    train = target[:test_start_date].iloc[:-1] 
    test = target[test_start_date:]            
    test_months = len(test)

    # Holt-Winters Models
    model_hw_add = ExponentialSmoothing(train, trend='add', seasonal='add', seasonal_periods=12).fit()
    pred_hw_add = model_hw_add.forecast(test_months)

    model_hw_mul = ExponentialSmoothing(train, trend='add', seasonal='mul', seasonal_periods=12).fit()
    pred_hw_mul = model_hw_mul.forecast(test_months)

    # --- METRIC CALCULATIONS ---
    results_list = []
    model_data = [
        ("Holt-Winters (Add)", pred_hw_add, model_hw_add), 
        ("Holt-Winters (Mul)", pred_hw_mul, model_hw_mul)
    ]

    for label, preds, model_obj in model_data:
        rmse = np.sqrt(mean_squared_error(test, preds))
        mae = mean_absolute_error(test, preds)
        mape = mean_absolute_percentage_error(test, preds) * 100 
        mase = mean_absolute_scaled_error(test.values, preds.values, train.values)
        
        results_list.append({
            "Model_Name": label,
            "RMSE": rmse,
            "MAE": mae,
            "MAPE": mape,
            "MASE": mase,
            "Predictions": preds,
            "Model_Object": model_obj
        })

    # Prepare return bundle
    return {
        "metrics": results_list,
        "train": train,
        "test": test,
        "output_path": output_file
    }

# --- This part executes only if the script is run directly ---
if __name__ == "__main__":
    # Call the function to get the data
    analysis_results = run_holt_winters_analysis()
    
    results = analysis_results["metrics"]
    train = analysis_results["train"]
    test = analysis_results["test"]
    output_file = analysis_results["output_path"]

    print("\nRunning Section 3: Holt-Winters (Triple Exponential Smoothing)...")

    # Save Accuracy Table
    val_results_data = [[r["Model_Name"], f"{r['RMSE']:.3f}", f"{r['MAE']:.3f}", f"{r['MAPE']:.2f}%", f"{r['MASE']:.3f}"] for r in results]
    col_labels = ["Model", "RMSE", "MAE", "MAPE", "MASE"]

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.axis('off')
    val_table = ax.table(cellText=val_results_data, colLabels=col_labels, loc='center', cellLoc='center', colColours=["#e6f3ff"] * len(col_labels))
    val_table.auto_set_font_size(False)
    val_table.set_fontsize(10)
    val_table.scale(1.2, 2.5)
    plt.savefig(f'{output_file}/1.Exp_Smoothing_Accuracy_Table.png', bbox_inches='tight', dpi=300)
    plt.close()

    # Save Validation Plot
    plt.figure(figsize=(15, 7))
    plt.plot(train, label='Training Data', color='black', linewidth=1)
    plt.plot(test, label='Actual Test Data (2024-2026)', color='black', linewidth=1)
    
    colors = ['red', 'blue']
    for i, r in enumerate(results):
        plt.plot(test.index, r["Predictions"], label=r["Model_Name"], linestyle='--', color=colors[i])

    plt.xlabel('Year')
    plt.ylabel('Unemployment Rate (%)')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.2)
    plt.savefig(f'{output_file}/2.Exp_Smoothing_Validation_Plot_Full.png', dpi=300)
    plt.close()

    # Diagnostics
    lags_to_test = [12, 24, 36, 48]
    for r in results:
        label = r["Model_Name"]
        model = r["Model_Object"]
        resids = model.resid
        model_diag_data = []
        
        print(f"\n--- {label} Diagnostics ---")
        for lag in lags_to_test:
            lb_p = acorr_ljungbox(resids, lags=[lag], return_df=True)['lb_pvalue'].values[0]
            has_autocorr = "Yes" if lb_p < 0.05 else "No"
            arch_p = het_arch(resids, nlags=lag)[3]
            has_arch = "Yes" if arch_p < 0.05 else "No"
            model_diag_data.append([lag, f"{lb_p:.4f}", has_autocorr, f"{arch_p:.4f}", has_arch])
            print(f"Lag {lag}: Autocorr={has_autocorr}, ARCH={has_arch}")

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.axis('off')
        cols = ["Lag (Months)", "Ljung-Box p-val", "Autocorrelation?", "ARCH p-val", "ARCH Effect?"]
        diag_table = ax.table(cellText=model_diag_data, colLabels=cols, loc='center', cellLoc='center', colColours=["#e6f3ff"] * len(cols))
        diag_table.auto_set_font_size(False)
        diag_table.set_fontsize(11)
        diag_table.scale(1.2, 2.5)
        plt.title(f"Residual Diagnostics: {label}", fontsize=14, pad=20)
        file_name = label.lower().replace(" ", "_")
        plt.savefig(f'{output_file}/3.Diagnostics_{file_name}.png', bbox_inches='tight', dpi=300)
        plt.close()

    # Save model summaries to a txt file
    summary_path = f'{output_file}/4.Exp_Smoothing_Model_Summaries.txt'
    with open(summary_path, 'w') as f:
        for r in results:
            f.write(f"==================================================\n")
            f.write(f"Model: {r['Model_Name']}\n")
            f.write(f"==================================================\n")
            f.write(r['Model_Object'].summary().as_text())
            f.write("\n\n")

    print(f"\nHolt-Winters analysis complete. Results saved in {output_file}")