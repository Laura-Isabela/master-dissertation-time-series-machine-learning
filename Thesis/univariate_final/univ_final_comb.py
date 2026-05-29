

import pandas as pd
import numpy as np
import os
import warnings
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from scipy.stats import t
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.utils import resample
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, mean_absolute_percentage_error,
)
import torch
import torch.nn as nn
import xgboost as xgb
import lightgbm as lgb
import optuna
import statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.forecasting.theta import ThetaModel
from tbats import TBATS
from sklearn.neighbors import KNeighborsRegressor
from skforecast.recursive import ForecasterRecursive
from statsmodels.tsa.ar_model import AutoReg

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

output_dir = 'univariate_final/combined_diebold_mariano'

# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS & CLASSES  (defined at module level so that multiprocessing
# workers spawned by TBATS / BaggingRegressor can import them cleanly)
# ─────────────────────────────────────────────────────────────────────────────

def mean_absolute_scaled_error(y_true, y_pred, y_train):
    n = len(y_train)
    d = np.abs(np.diff(y_train)).sum() / (n - 1)
    return np.abs(y_true - y_pred).mean() / d


def dm_test(actual, pred1, pred2, h=1, crit="MSE"):
    """Harvey-Leybourne-Newbold corrected Diebold-Mariano test."""
    actual = np.array(actual).flatten()
    pred1  = np.array(pred1).flatten()
    pred2  = np.array(pred2).flatten()

    e1, e2 = actual - pred1, actual - pred2
    d = (e1**2 - e2**2) if crit == "MSE" else (np.abs(e1) - np.abs(e2))

    mean_d = np.mean(d)
    n      = len(d)

    def autocov(x, lag):
        if lag == 0:      return np.var(x)
        if lag >= len(x): return 0
        return np.cov(x[lag:], x[:-lag])[0][1]

    var_d = autocov(d, 0)
    for i in range(1, h):
        var_d += 2 * autocov(d, i)

    if var_d <= 0:
        return 0.0, 1.0

    dm_stat           = mean_d / np.sqrt(var_d / n)
    hln               = np.sqrt((n + 1 - 2*h + (h/n)*(h-1)) / n)
    dm_stat_corrected = dm_stat * hln
    p_value           = 2 * (1 - t.cdf(np.abs(dm_stat_corrected), df=n-1))
    return dm_stat_corrected, p_value


def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df.iloc[:, 0])
    df.set_index('Date', inplace=True)
    return df.iloc[:, 0]


def create_lags(data, lags=12):
    df   = pd.DataFrame(data)
    cols = [df.shift(i) for i in range(1, lags + 1)]
    cols.append(df)
    df   = pd.concat(cols, axis=1)
    df.columns = [f'lag_{i}' for i in range(1, lags + 1)] + ['target']
    return df.dropna()


def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        xs.append(data[i:(i + seq_length)])
        ys.append(data[i + seq_length])
    return np.array(xs), np.array(ys)


def save_table_as_png(df, filename, title):
    df_fmt = df.copy()
    for col in df_fmt.columns:
        df_fmt[col] = df_fmt[col].apply(
            lambda x: f"{x:.2f}"
            if isinstance(x, (int, float, np.float64, np.float32)) else x
        )
    df_plot = df_fmt.reset_index()

    fig, ax = plt.subplots(figsize=(18, len(df_plot) * 0.8 + 1.5))
    ax.axis('off')

    table = ax.table(
        cellText=df_plot.values,
        colLabels=df_plot.columns,
        loc='center',
        cellLoc='center',
        colColours=['#e6f2ff'] * len(df_plot.columns)
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2.5)

    for (row, col), cell in table.get_celld().items():
        cell.set_facecolor('#e6f2ff' if row == 0 else 'white')
        if row == 0:
            cell.set_text_props(weight='bold')

    plt.title(title, fontsize=14, pad=20, weight='bold')
    plt.savefig(os.path.join(output_dir, filename),
                bbox_inches='tight', pad_inches=0.5, dpi=300)
    plt.close()


class StackedLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout_prob=0.2):
        super().__init__()
        self.lstm    = nn.LSTM(input_dim, hidden_dim, num_layers=2,
                               batch_first=True, dropout=dropout_prob)
        self.dropout = nn.Dropout(dropout_prob)
        self.fc      = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        out    = self.dropout(out[:, -1, :])
        return self.fc(out)


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN
#  The if __name__ == "__main__" guard is REQUIRED on macOS (and Windows).
#  TBATS uses multiprocessing internally; without this guard, each worker
#  process re-imports the module at the top level and crashes with the
#  "seaborn / spawn" recursion error seen in the traceback.
# ═════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    os.makedirs(output_dir, exist_ok=True)

    # ── 1. DATA LOADING & SPLITS ─────────────────────────────────────────────
    print("Loading data...")
    series = load_and_preprocess('data/Unemployment_Rate.csv')

    df_raw             = pd.read_csv('data/Unemployment_Rate.csv')
    df_raw['Date']     = pd.to_datetime(df_raw['Date'])
    df_raw             = df_raw.set_index('Date')
    df_raw.index.freq  = 'MS'
    target             = df_raw['Unemployment_Rate']
    test_start         = '2024-01-01'
    train_ts           = target[:test_start].iloc[:-1]
    test_ts            = target[test_start:]
    h_len              = len(test_ts)

    df_lagged            = create_lags(series, lags=12)
    train_ml             = df_lagged[df_lagged.index < '2024-01-01']
    test_ml              = df_lagged[df_lagged.index >= '2024-01-01']
    X_train, y_train     = train_ml.drop('target', axis=1), train_ml['target']
    X_test,  y_test      = test_ml.drop('target', axis=1),  test_ml['target']

    tscv          = TimeSeriesSplit(n_splits=5)
    all_forecasts = {}

    # ── 2. STATISTICAL / UNIVARIATE MODELS ───────────────────────────────────

    print("Fitting Holt-Winters (Add)...")
    all_forecasts['HW_Add'] = (
        ExponentialSmoothing(train_ts, trend='add', seasonal='add',
                             seasonal_periods=12).fit().forecast(h_len)
    )

    print("Fitting Holt-Winters (Mul)...")
    all_forecasts['HW_Mul'] = (
        ExponentialSmoothing(train_ts, trend='add', seasonal='mul',
                             seasonal_periods=12).fit().forecast(h_len)
    )

    print("Fitting Theta + AR(1) correction...")
    train_log         = np.log(train_ts)
    p                 = 12
    fitted_values_log = []
    for i in range(p + 1, len(train_log)):
        temp_res = ThetaModel(train_log.iloc[:i], period=p).fit()
        fitted_values_log.append(temp_res.forecast(1).values[0])
    actual_log        = train_log.iloc[p + 1:]
    raw_residuals_log = actual_log - np.array(fitted_values_log)
    ar_mod            = AutoReg(raw_residuals_log, lags=1).fit()
    res_theta         = ThetaModel(train_log, period=p).fit()
    theta_base_log    = res_theta.forecast(h_len)
    ar_correction_log = ar_mod.forecast(h_len)
    all_forecasts['THETA'] = np.exp(theta_base_log + ar_correction_log.values)

    print("Fitting SETAR (True)...")
    lags_setar = 4
    df_features = pd.DataFrame({'y': train_ts})
    for i in range(1, lags_setar + 1):
        df_features[f'lag{i}'] = train_ts.shift(i)
        
    df_features['trend'] = np.arange(len(train_ts))
    months_setar = df_features.index.month
    for m in range(2, 13):
        df_features[f'month_{m}'] = (months_setar == m).astype(int)

    df_features.dropna(inplace=True)

    percentiles = np.linspace(20, 80, 61)
    best_ssr = np.inf
    best_models = None
    best_threshold = None

    for p_perc in percentiles:
        thresh = np.percentile(df_features['lag1'], p_perc)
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
    current_history = list(train_ts.iloc[-lags_setar:].values)
    current_trend = len(train_ts)
    test_months_setar = test_ts.index.month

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

    all_forecasts['SETAR'] = pd.Series(forecasts_setar, index=test_ts.index)

    print("Fitting LLAR (KNN)...")
    forecaster_l = ForecasterRecursive(
        estimator=KNeighborsRegressor(n_neighbors=5, weights='distance'),
        lags=12
    )
    forecaster_l.fit(y=train_ts)
    all_forecasts['LLAR'] = forecaster_l.predict(steps=h_len)

    # n_jobs=1 disables TBATS's internal multiprocessing pool — this is the
    # key fix for the macOS spawn crash shown in the error traceback.
    print("Fitting TBATS (n_jobs=1 to avoid macOS multiprocessing crash)...")
    estimator_tbats = TBATS(
        seasonal_periods=[12],
        use_box_cox=True,
        use_trend=True,
        use_arma_errors=True,
        n_jobs=1          # <── KEY FIX
    )
    all_forecasts['TBATS'] = pd.Series(
        estimator_tbats.fit(train_ts).forecast(steps=h_len),
        index=test_ts.index
    )

    # ── 3. ML MODELS ─────────────────────────────────────────────────────────

    # Ridge + Bagging (Optuna)
    print("Running Ridge (Optuna + Bagging)...")
    scaler_r = StandardScaler()
    X_tr_s   = scaler_r.fit_transform(X_train)
    X_te_s   = scaler_r.transform(X_test)

    def objective_ridge(trial):
        alpha  = trial.suggest_float('alpha', 1e-4, 1e4, log=True)
        model  = Ridge(alpha=alpha, random_state=42)
        scores = []
        for tr_idx, va_idx in tscv.split(X_tr_s):
            model.fit(X_tr_s[tr_idx], y_train.values[tr_idx])
            scores.append(mean_squared_error(
                y_train.values[va_idx], model.predict(X_tr_s[va_idx])))
        return np.mean(scores)

    study_ridge = optuna.create_study(
        direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
    study_ridge.optimize(objective_ridge, n_trials=30)
    best_alpha = study_ridge.best_params['alpha']

    ridge_bag = BaggingRegressor(
        estimator=Ridge(alpha=best_alpha, random_state=42),
        n_estimators=100, max_samples=0.8, bootstrap=True,
        random_state=42, n_jobs=-1
    ).fit(X_tr_s, y_train)
    all_forecasts['Ridge_Boot'] = pd.Series(
        ridge_bag.predict(X_te_s), index=test_ts.index)

    # Random Forest (Optuna)
    print("Running Random Forest (Optuna)...")

    def objective_rf(trial):
        params = dict(
            n_estimators      = trial.suggest_int('n_estimators', 50, 300),
            max_depth         = trial.suggest_categorical(
                                    'max_depth', [None, 5, 10, 15]),
            min_samples_split = trial.suggest_int('min_samples_split', 2, 10),
            random_state      = 42
        )
        model  = RandomForestRegressor(**params)
        scores = []
        Xv, yv = X_train.values, y_train.values
        for tr_idx, va_idx in tscv.split(Xv):
            model.fit(Xv[tr_idx], yv[tr_idx])
            scores.append(mean_squared_error(
                yv[va_idx], model.predict(Xv[va_idx])))
        return np.mean(scores)

    study_rf = optuna.create_study(
        direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
    study_rf.optimize(objective_rf, n_trials=30)
    best_rf = RandomForestRegressor(**study_rf.best_params, random_state=42)
    best_rf.fit(X_train, y_train)
    all_forecasts['RandomForest'] = pd.Series(
        best_rf.predict(X_test), index=test_ts.index)

    # XGBoost (GridSearch)
    print("Running XGBoost...")
    xgb_params = dict(
        n_estimators=[500], learning_rate=[0.01],
        max_depth=[2, 3], subsample=[0.8], colsample_bytree=[0.8]
    )
    xgb_grid = GridSearchCV(
        xgb.XGBRegressor(objective='reg:squarederror', random_state=42),
        xgb_params, cv=tscv, scoring='neg_mean_squared_error'
    )
    xgb_grid.fit(X_train, y_train)
    all_forecasts['XGBoost'] = pd.Series(
        xgb_grid.best_estimator_.predict(X_test), index=test_ts.index)

    # LightGBM (GridSearch)
    print("Running LightGBM...")
    lgb_params = dict(
        n_estimators=[500], learning_rate=[0.01],
        num_leaves=[5, 10], min_child_samples=[5],
        boost_from_average=[True]
    )
    lgb_grid = GridSearchCV(
        lgb.LGBMRegressor(random_state=42, verbose=-1),
        lgb_params, cv=tscv, scoring='neg_mean_squared_error'
    )
    lgb_grid.fit(X_train, y_train)
    all_forecasts['LightGBM'] = pd.Series(
        lgb_grid.best_estimator_.predict(X_test), index=test_ts.index)

    # LSTM (Balanced Bootstrap)
    print("Running LSTM...")
    torch.manual_seed(42)
    np.random.seed(42)

    scaler_l      = MinMaxScaler()
    scaled_series = scaler_l.fit_transform(series.values.reshape(-1, 1))
    SEQ_LENGTH    = 12
    X_l, y_l     = create_sequences(scaled_series, SEQ_LENGTH)
    split_idx     = len(y_train)

    X_train_orig = X_l[:split_idx]
    y_train_orig = y_l[:split_idx]
    X_test_lstm  = torch.FloatTensor(X_l[split_idx:])

    train_diffs  = (y_train_orig > X_train_orig[:, -1, :]).astype(int).flatten()
    X_flat       = X_train_orig.reshape(X_train_orig.shape[0], -1)
    X_0, y_0    = X_flat[train_diffs == 0], y_train_orig[train_diffs == 0]
    X_1, y_1    = X_flat[train_diffs == 1], y_train_orig[train_diffs == 1]

    if len(X_1) < len(X_0):
        X_1r, y_1r   = resample(X_1, y_1, replace=True,
                                  n_samples=len(X_0), random_state=42)
        X_train_boot = np.vstack((X_0, X_1r))
        y_train_boot = np.vstack((y_0, y_1r))
    else:
        X_0r, y_0r   = resample(X_0, y_0, replace=True,
                                  n_samples=len(X_1), random_state=42)
        X_train_boot = np.vstack((X_0r, X_1))
        y_train_boot = np.vstack((y_0r, y_1))

    X_train_t  = torch.FloatTensor(X_train_boot.reshape(-1, SEQ_LENGTH, 1))
    y_train_t  = torch.FloatTensor(y_train_boot)

    lstm_model = StackedLSTM(input_dim=1, hidden_dim=50,
                              output_dim=1, dropout_prob=0.2)
    criterion  = nn.MSELoss()
    optimizer  = torch.optim.Adam(lstm_model.parameters(), lr=0.001)

    for _ in range(100):
        lstm_model.train()
        optimizer.zero_grad()
        criterion(lstm_model(X_train_t), y_train_t).backward()
        optimizer.step()

    lstm_model.eval()
    with torch.no_grad():
        y_pred_rescaled = scaler_l.inverse_transform(
            lstm_model(X_test_lstm).numpy()).flatten()
    all_forecasts['LSTM_Boot'] = pd.Series(y_pred_rescaled, index=test_ts.index)

    # ── 4. METRICS TABLE (sorted by RMSE ascending) ───────────────────────────
    print("\nCalculating metrics...")

    summary_rows = []
    for name, fcst in all_forecasts.items():
        fv = np.array(fcst).flatten()
        tv = test_ts.values.flatten()
        summary_rows.append({
            'Model': name,
            'RMSE':  np.sqrt(mean_squared_error(tv, fv)),
            'MAE':   mean_absolute_error(tv, fv),
            'MAPE':  mean_absolute_percentage_error(tv, fv) * 100,
            'MASE':  mean_absolute_scaled_error(tv, fv, train_ts.values)
        })

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values('RMSE', ascending=True)
        .reset_index(drop=True)
        .set_index('Model')
    )

    print("\n--- Summary Sorted by RMSE (descending) ---")
    print(summary_df.round(2))

    save_table_as_png(
        summary_df, 'summary_metrics_table.png',
        'Combined Model Comparison: Accuracy Metrics (Sorted by RMSE ↓)'
    )

    # ── 5. DIEBOLD-MARIANO MATRICES ───────────────────────────────────────────
    print("\nBuilding Diebold-Mariano matrix...")

    model_names = list(all_forecasts.keys())
    n_models    = len(model_names)
    dm_matrix   = pd.DataFrame(index=model_names, columns=model_names)

    for i in range(n_models):
        for j in range(n_models):
            if i == j:
                dm_matrix.iloc[i, j] = "-"
            else:
                _, p_val = dm_test(
                    test_ts.values,
                    all_forecasts[model_names[i]],
                    all_forecasts[model_names[j]],
                    h=1
                )
                dm_matrix.iloc[i, j] = f"{p_val:.2f}"

    formatted_dm = dm_matrix.replace("-", 1.0).astype(float)

    # Continuous p-value heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(formatted_dm, annot=True, cmap="YlGnBu", fmt=".2f",
                cbar_kws={'label': 'p-value'}, linewidths=0.5, linecolor='white')
    plt.title(
        "Diebold-Mariano Test: p-values\n(p < 0.05 = significantly different accuracy)",
        fontsize=14, weight='bold', pad=15)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.savefig(os.path.join(output_dir, 'dm_heatmap_pvalues.png'),
                bbox_inches='tight', dpi=300)
    plt.close()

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

    # ── 6. FORECAST PLOTS ────────────────────────────────────────────────────
    print("\nPlotting forecasts...")

    colors_map = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
        '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
        '#aec7e8', '#ffbb78'
    ]

    # All models
    plt.figure(figsize=(15, 7))
    plt.plot(train_ts,
             label='Historical', color='black', alpha=0.35, linewidth=1.5)
    plt.plot(test_ts.index, test_ts,
             label='Actual', color='black', linewidth=2.2)
    for i, m in enumerate(summary_df.index):
        plt.plot(test_ts.index, all_forecasts[m],
                 label=m, linestyle='--',
                 color=colors_map[i % len(colors_map)],
                 linewidth=1.5, alpha=0.8)
    plt.title('Unemployment Rate Forecast: All Models (2024)',
              fontsize=14, weight='bold', pad=15)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Unemployment Rate (%)', fontsize=12)
    plt.legend(loc='upper left', frameon=True, fontsize=9, ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'forecast_all_models.png'),
                bbox_inches='tight', dpi=300)
    plt.close()

    print(f"\nDone. All outputs saved to: {output_dir}/")
    print("\nFiles generated:")
    print("  summary_metrics_table.png    — PNG table of metrics sorted by RMSE (descending)")
    print("  dm_heatmap_pvalues.png       — Continuous p-value heatmap")
    print("  dm_heatmap_binary.png        — Significance heatmap (p < 0.05)")