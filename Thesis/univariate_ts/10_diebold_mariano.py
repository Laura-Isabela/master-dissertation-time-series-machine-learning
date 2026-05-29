


import pandas as pd
import numpy as np
import os
import warnings
import seaborn as sns
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from scipy.stats import t
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import statsmodels.api as sm

# Model Imports
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.forecasting.theta import ThetaModel
from tbats import TBATS
from sklearn.neighbors import KNeighborsRegressor
from skforecast.recursive import ForecasterRecursive
from statsmodels.tsa.ar_model import AutoReg


# Assuming this exists based on your import path
# from univariate_ts.x_sarima import mean_absolute_scaled_error

# In case it's not imported, here is the helper for safety
def mean_absolute_scaled_error(y_true, y_pred, y_train):
    n = len(y_train)
    d = np.abs(np.diff(y_train)).sum() / (n - 1)
    errors = np.abs(y_true - y_pred)
    return errors.mean() / d

warnings.filterwarnings("ignore")

# --- 1. Custom Diebold-Mariano Test Function ---
def dm_test(actual, pred1, pred2, h=1, crit="MSE"):
    actual = np.array(actual).flatten()
    pred1 = np.array(pred1).flatten()
    pred2 = np.array(pred2).flatten()
    
    e1, e2 = actual - pred1, actual - pred2
    d = (e1**2 - e2**2) if crit == "MSE" else (np.abs(e1) - np.abs(e2))
    
    mean_d = np.mean(d)
    n = len(d)
    
    def autocov(x, lag):
        if lag == 0: return np.var(x)
        if lag >= len(x): return 0
        return np.cov(x[lag:], x[:-lag])[0][1]

    # Calculate variance with a safety epsilon
    var_d = autocov(d, 0)
    for i in range(1, h):
        var_d += 2 * autocov(d, i)
    
    # Preventing division by zero if models are identical
    if var_d <= 0:
        return 0.0, 1.0 # Statistically identical
        
    dm_stat = mean_d / np.sqrt(var_d / n)
    hln_correction = np.sqrt((n + 1 - 2*h + (h/n)*(h-1)) / n)
    dm_stat_corrected = dm_stat * hln_correction
    
    p_value = 2 * (1 - t.cdf(np.abs(dm_stat_corrected), df=n-1))
    return dm_stat_corrected, p_value

if __name__ == "__main__":
    output_dir = 'univariate_ts/10_diebold_mariano'
    os.makedirs(output_dir, exist_ok=True)

    # --- 2. Data Preparation ---
    df = pd.read_csv('data/Unemployment_Rate.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.set_index('Date')
    df.index.freq = 'MS'

    target = df['Unemployment_Rate']
    test_start = '2024-01-01'
    train = target[:test_start].iloc[:-1]
    test = target[test_start:]
    h_len = len(test)

    print(f"Fitting models on {len(train)} points, testing on {h_len} points...")
    all_forecasts = {}

    # --- 3. Fit Models ---
    all_forecasts['HW_Add'] = ExponentialSmoothing(train, trend='add', seasonal='add', seasonal_periods=12).fit().forecast(h_len)
    all_forecasts['HW_Mul'] = ExponentialSmoothing(train, trend='add', seasonal='mul', seasonal_periods=12).fit().forecast(h_len)

    # Log transform training data
    train_log = np.log(train)
    p = 12

    # We need the residuals from the training period to fit the AR(1) correction
    # Manual loop to create "fitted values" for residuals
    fitted_values_log = []
    for i in range(p + 1, len(train_log)):
        temp_res = ThetaModel(train_log.iloc[:i], period=p).fit()
        fitted_values_log.append(temp_res.forecast(1).values[0])

    # Calculate residuals and fit AR(1)
    actual_log = train_log.iloc[p + 1:]
    raw_residuals_log = actual_log - np.array(fitted_values_log)
    ar_mod = AutoReg(raw_residuals_log, lags=1).fit()

    # --- 2. Final Forecast Components ---
    # Get the base Theta fit on the full log training set
    res_theta = ThetaModel(train_log, period=p).fit()

    # Generate the two components of the forecast
    theta_base_log = res_theta.forecast(h_len)
    ar_correction_log = ar_mod.forecast(h_len)

    # --- 3. Combine & Store (Inverse Log) ---
    # Combine (Log Theta + Log AR Correction) then exponentiate back to original scale
    all_forecasts['THETA'] = np.exp(theta_base_log + ar_correction_log.values)

    # --- True SETAR Implementation ---
    lags_setar = 4
    df_features = pd.DataFrame({'y': train})
    for i in range(1, lags_setar + 1):
        df_features[f'lag{i}'] = train.shift(i)
        
    df_features['trend'] = np.arange(len(train))
    months_setar = df_features.index.month
    for m in range(2, 13):
        df_features[f'month_{m}'] = (months_setar == m).astype(int)

    df_features.dropna(inplace=True)

    percentiles = np.linspace(20, 80, 61)
    best_ssr = np.inf
    best_models = None
    best_threshold = None

    for p in percentiles:
        thresh = np.percentile(df_features['lag1'], p)
        low_mask = df_features['lag1'] <= thresh
        high_mask = df_features['lag1'] > thresh
        
        if sum(low_mask) < 24 or sum(high_mask) < 24:
            continue
            
        low_data = df_features[low_mask]
        high_data = df_features[high_mask]

        X_low = sm.add_constant(low_data.drop('y', axis=1))
        m_low = sm.OLS(low_data['y'], X_low).fit()

        X_high = sm.add_constant(high_data.drop('y', axis=1))
        m_high = sm.OLS(high_data['y'], X_high).fit()

        total_ssr = m_low.ssr + m_high.ssr
        
        if total_ssr < best_ssr:
            best_ssr = total_ssr
            best_threshold = thresh
            best_models = (m_low, m_high)

    threshold_setar = best_threshold
    model_low, model_high = best_models

    # Recursive Forecast
    forecasts_setar = []
    current_history = list(train.iloc[-lags_setar:].values)
    current_trend = len(train)
    test_months_setar = test.index.month

    for i in range(h_len):
        lag_vars = current_history[-lags_setar:][::-1]
        features = [1.0] 
        features.extend(lag_vars)
        features.append(current_trend)
        m = test_months_setar[i]
        for dummy_m in range(2, 13):
            features.append(1.0 if m == dummy_m else 0.0)
            
        if lag_vars[0] > threshold_setar:
            pred = model_high.predict(features)[0]
        else:
            pred = model_low.predict(features)[0]
            
        forecasts_setar.append(pred)
        current_history.append(pred)
        current_trend += 1

    all_forecasts['SETAR'] = pd.Series(forecasts_setar, index=test.index)

    forecaster_l = ForecasterRecursive(estimator=KNeighborsRegressor(n_neighbors=5, weights='distance'), lags=12)
    forecaster_l.fit(y=train)
    all_forecasts['LLAR'] = forecaster_l.predict(steps=h_len)

    estimator = TBATS(seasonal_periods=[12], use_box_cox=True, use_trend=True, use_arma_errors=True)
    all_forecasts['TBATS'] = pd.Series(estimator.fit(train).forecast(steps=h_len), index=test.index)

    # --- 4. Build DM Matrix (Using h=1 for numerical stability) ---
    model_names = list(all_forecasts.keys())
    n_models = len(model_names)
    dm_matrix = pd.DataFrame(index=model_names, columns=model_names)

    for i in range(n_models):
        for j in range(n_models):
            if i == j:
                dm_matrix.iloc[i, j] = "-"
            else:
                # Using h=1 or h=12 to avoid 'nan' on small test sets
                _, p_val = dm_test(test.values, all_forecasts[model_names[i]], all_forecasts[model_names[j]], h=1)
                dm_matrix.iloc[i, j] = f"{p_val:.2f}"

    print("\n--- Diebold-Mariano P-Values ---")
    print(dm_matrix)

    # --- 5. Summary Metrics (FIXED MASE INCLUSION) ---
    summary_data = []
    for name, fcst in all_forecasts.items():
        rmse = np.sqrt(mean_squared_error(test, fcst))
        mae = mean_absolute_error(test, fcst)
        mape = mean_absolute_percentage_error(test, fcst) * 100
        mase = mean_absolute_scaled_error(test.values, fcst.values, train.values)
        
        # Ensure list matches column count below (5 items)
        summary_data.append([name, f"{rmse:.2f}", f"{mae:.2f}", f"{mape:.2f}%", f"{mase:.2f}"])

    summary_df = pd.DataFrame(summary_data, columns=["Model", "RMSE", "MAE", "MAPE", "MASE"])
    summary_df = summary_df.sort_values("RMSE")

    # --- New Enhanced DM Matrix Formatting ---

    # Convert "-" to 1.0 (since a model is identical to itself) and make numeric
    formatted_dm = dm_matrix.replace("-", 1.0).astype(float)

    plt.figure(figsize=(10, 8))
    # Create a heatmap where p < 0.05 is easily visible
    # We use a diverging palette where lower p-values are darker
    sns.heatmap(formatted_dm, annot=True, cmap="YlGnBu", fmt=".2f", cbar_kws={'label': 'p-value'})

    plt.title("Diebold-Mariano Test: Statistical Significance (p-values)\n(p < 0.05 indicates significant difference)", fontsize=14)


    # Save to your output directory
    plt.savefig(f'{output_dir}/2.Diebold_Mariano_Heatmap.png', bbox_inches='tight', dpi=300)
    plt.close()

    print(f"Heatmap and Significance Table saved in: {output_dir}")

    # --- Binary Significance Heatmap with Model Names ---

    # 1. Prepare the data
    formatted_dm = dm_matrix.replace("-", 1.0).astype(float)
    threshold = 0.05
    model_names = formatted_dm.columns

    # 2. Create the discrete colormap [Dark Blue for <0.05, Light Blue for >=0.05]
    binary_colors = ["#1f77b4", "#e6f3ff"] 
    my_cmap = ListedColormap(binary_colors)

    # 3. Categorize data: 0 for significant, 1 for insignificant
    color_data = np.where(formatted_dm < threshold, 0, 1)

    plt.figure(figsize=(12, 10)) # Increased size slightly to fit names

    # 4. Plot the Heatmap
    sns.heatmap(color_data, 
                annot=formatted_dm, 
                fmt=".2f", 
                cmap=my_cmap, 
                cbar=False, 
                linewidths=1, 
                linecolor='white',
                xticklabels=model_names, # Added model names to X axis
                yticklabels=model_names) # Added model names to Y axis

    # 5. Add Legend
    dark_patch = mpatches.Patch(color='#1f77b4', label='Significant (p < 0.05)')
    light_patch = mpatches.Patch(color='#e6f3ff', label='Not Significant (p >= 0.05)')
    plt.legend(handles=[dark_patch, light_patch], 
            bbox_to_anchor=(1.05, 1), 
            loc='upper left', 
            borderaxespad=0.)

    plt.title("Statistical Comparison: Diebold-Mariano Significance\n(Dark = Significant | Light = Not Significant)", 
            fontsize=14, pad=20)

    # Ensure labels don't get cut off
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

    # Save to output directory
    plt.savefig(f'{output_dir}/4.Binary_Significance_Heatmap_Named.png', bbox_inches='tight', dpi=300)
    plt.close()

    print(f"Named Significance Heatmap saved in: {output_dir}")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('off')
    the_table = ax.table(cellText=summary_df.values, colLabels=summary_df.columns, 
                        loc='center', cellLoc='center', colColours=["#e6f3ff"]*5)
    the_table.scale(1.2, 2.5)
    plt.title("Master Model Comparison: Accuracy Metrics", fontsize=14, pad=20)
    plt.savefig(f'{output_dir}/5.Master_Summary_Table.png', bbox_inches='tight', dpi=300)
    plt.close()

    plt.figure(figsize=(15, 8))
    plt.plot(train, label='Historical', color='black', linewidth=1) 
    plt.plot(test, label='Actual Data', color='black', linewidth=1)
    for name, fcst in all_forecasts.items():
        plt.plot(test.index, fcst, label=name, linestyle='--')
    plt.title("Visual Forecast Comparison (2024-2026)")
    plt.legend(loc='upper left', ncol=2)
    plt.grid(True, alpha=0.2)
    plt.savefig(f'{output_dir}/6.Visual_Forecast_Comparison.png', dpi=300)
    plt.close()

    print(f"\nAnalysis complete. Outputs in: {output_dir}")
    print(summary_df)