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

warnings.filterwarnings("ignore")

# 1. Setup Output
output_dir = 'final/comparison_output'
os.makedirs(output_dir, exist_ok=True)

print("--- 1. Running XGBoost (Univariate) ---")
uni_df = pd.read_csv('data/Unemployment_Rate.csv')
uni_df['Date'] = pd.to_datetime(uni_df.iloc[:, 0])
uni_df.set_index('Date', inplace=True)
uni_series = uni_df.iloc[:, 0]

df_lagged_uni = pd.DataFrame(uni_series)
cols = [df_lagged_uni.shift(i) for i in range(1, 13)]
cols.append(df_lagged_uni)
df_lagged_uni = pd.concat(cols, axis=1)
df_lagged_uni.columns = [f'lag_{i}' for i in range(1, 13)] + ['target']
df_lagged_uni.dropna(inplace=True)

train_xgb = df_lagged_uni[df_lagged_uni.index < '2024-01-01']
test_xgb = df_lagged_uni[df_lagged_uni.index >= '2024-01-01']

X_train_xgb, y_train_xgb = train_xgb.drop('target', axis=1), train_xgb['target']
X_test_xgb = test_xgb.drop('target', axis=1)

xgb_params = {'n_estimators': [500], 'learning_rate': [0.01], 'max_depth': [2, 3], 'subsample': [0.8], 'colsample_bytree': [0.8]}
tscv = TimeSeriesSplit(n_splits=5)
grid_xgb = GridSearchCV(xgb.XGBRegressor(objective='reg:squarederror', random_state=42), 
                        xgb_params, cv=tscv, scoring='neg_mean_squared_error')
grid_xgb.fit(X_train_xgb, y_train_xgb)
xgb_forecast = pd.Series(grid_xgb.best_estimator_.predict(X_test_xgb), index=X_test_xgb.index, name='XGBoost (Univariate)')


print("--- 2. Running ARDL (Multivariate) ---")
multi_df = pd.read_csv("data/Multivariate_data.csv")
multi_df["Date_dt"] = pd.PeriodIndex(multi_df["Date"], freq="Q").to_timestamp()
multi_df = multi_df.set_index("Date_dt").sort_index()

ENDOG = "Unemployment"
EXOG_ALL = ["GDP", "Inflation", "Labour Cost Index"]
multi_df = multi_df[[ENDOG] + EXOG_ALL].dropna()

multi_df['COVID_Dummy'] = 0
multi_df.loc['2020-04-01':'2020-06-30', 'COVID_Dummy'] = 1
multi_df['Q1'] = (multi_df.index.quarter == 1).astype(int)
multi_df['Q2'] = (multi_df.index.quarter == 2).astype(int)
multi_df['Q3'] = (multi_df.index.quarter == 3).astype(int)
FIXED_ALL = ['COVID_Dummy', 'Q1', 'Q2', 'Q3']

train_multi = multi_df.loc[:"2023-12-31"]
test_multi = multi_df.loc["2024-01-01":]
FORECAST_H = len(test_multi)

sel = ardl_select_order(train_multi[ENDOG], 4, train_multi[EXOG_ALL], 4, ic="aic", trend="c", fixed=train_multi[FIXED_ALL])
ardl_model = sel.model.fit()

exog_fut_dict = {}
for v in EXOG_ALL:
    last_year_values = train_multi[v].iloc[-4:].values.tolist()
    seasonal_pattern = (last_year_values * (FORECAST_H // 4 + 1))[:FORECAST_H]
    avg_change = np.mean(np.diff(train_multi[v].values))
    v_forecast = [seasonal_pattern[i] + (avg_change * (i + 1)) for i in range(FORECAST_H)]
    exog_fut_dict[v] = v_forecast
exog_fut = pd.DataFrame(exog_fut_dict, index=test_multi.index)

fixed_fut = pd.DataFrame({
    'COVID_Dummy': [0] * FORECAST_H,
    'Q1': (test_multi.index.quarter == 1).astype(int),
    'Q2': (test_multi.index.quarter == 2).astype(int),
    'Q3': (test_multi.index.quarter == 3).astype(int)
}, index=test_multi.index)[FIXED_ALL]

ardl_pred = ardl_model.forecast(steps=FORECAST_H, exog=exog_fut, fixed=fixed_fut)
ardl_forecast = pd.Series(ardl_pred.values, index=test_multi.index, name='ARDL (Multivariate)')


print("--- 3. Running Ridge Regression (Multivariate) ---")
df_ridge = multi_df.copy()
for col in [ENDOG] + EXOG_ALL:
    for i in range(1, 5): # 4 lags for all variables
        df_ridge[f'{col}_lag_{i}'] = df_ridge[col].shift(i)
df_ridge.dropna(inplace=True)

train_ridge = df_ridge[df_ridge.index < '2024-01-01']
test_ridge = df_ridge[df_ridge.index >= '2024-01-01']

y_train_ridge = train_ridge[ENDOG]
X_test_ridge_raw = test_ridge.drop([ENDOG] + EXOG_ALL, axis=1) # Exclude unlagged features to avoid lookahead leakage

features = [c for c in train_ridge.columns if c not in [ENDOG] + EXOG_ALL]
X_train_ridge = train_ridge[features]
X_test_ridge = test_ridge[features]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_ridge)
X_test_scaled = scaler.transform(X_test_ridge)

ridge_grid = GridSearchCV(Ridge(random_state=42), param_grid={'alpha': [0.1, 1.0, 10.0, 100.0]}, cv=tscv)
ridge_grid.fit(X_train_scaled, y_train_ridge)
ridge_forecast = pd.Series(ridge_grid.best_estimator_.predict(X_test_scaled), index=test_ridge.index, name='Ridge (Multivariate)')


print("--- 4. Combining Forecasts ---")
actuals = test_multi[ENDOG].rename('Actual Unemployment')

combined_forecasts = pd.concat([actuals, xgb_forecast, ardl_forecast, ridge_forecast], axis=1)

print("\n" + "="*70)
print("              COMBINED FORECASTS (2024 ONWARD)              ")
print("="*70)
print(combined_forecasts.round(4).to_string())
print("="*70)

combined_forecasts.to_csv(os.path.join(output_dir, 'combined_forecasts.csv'))

plt.figure(figsize=(14, 7))
hist_plot = train_multi.loc["2022-01-01":] # Plot from 2022 for context
plt.plot(hist_plot.index, hist_plot[ENDOG], label='Historical Actuals', color='black', marker='o')
plt.plot(combined_forecasts.index, combined_forecasts['Actual Unemployment'], label='Test Actuals', color='grey', marker='o', linestyle='--')
plt.plot(combined_forecasts.index, combined_forecasts['XGBoost (Univariate)'], label='XGBoost', marker='x')
plt.plot(combined_forecasts.index, combined_forecasts['ARDL (Multivariate)'], label='ARDL', marker='s')
plt.plot(combined_forecasts.index, combined_forecasts['Ridge (Multivariate)'], label='Ridge', marker='^')

plt.title('Unemployment Rate: Combined Forecasts (2024+)', fontsize=14, fontweight='bold')
plt.ylabel('Unemployment Rate (%)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(output_dir, 'combined_forecasts_plot.png'), bbox_inches='tight')
plt.close()

print(f"\nSaved CSV and Plot to directory: {output_dir}/")