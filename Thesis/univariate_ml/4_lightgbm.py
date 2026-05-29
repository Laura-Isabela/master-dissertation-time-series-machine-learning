import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

# 1. Setup Folders
output_dir = 'univariate_ml/4_lightgbm_output'
os.makedirs(output_dir, exist_ok=True)

# 2. Helper Functions (Standardized)
def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df.iloc[:, 0])
    df.set_index('Date', inplace=True)
    series = df.iloc[:, 0]
    return series

def create_lags(data, lags=12):
    df = pd.DataFrame(data)
    columns = [df.shift(i) for i in range(1, lags + 1)]
    columns.append(df)
    df = pd.concat(columns, axis=1)
    df.columns = [f'lag_{i}' for i in range(1, lags + 1)] + ['target']
    df.dropna(inplace=True)
    return df

def calculate_mase(y_true, y_pred, y_train):
    n = len(y_train)
    d = np.abs(np.diff(y_train)).sum() / (n - 1)
    errors = np.abs(y_true - y_pred)
    return errors.mean() / d

def save_table_as_png(df, filename):
    df_formatted = df.copy()
    for col in df_formatted.columns:
        df_formatted[col] = df_formatted[col].apply(
            lambda x: f"{x:.4f}" if isinstance(x, (int, float, np.float64, np.float32)) else x
        )
    df_plot = df_formatted.reset_index().rename(columns={'index': 'Model'})
    fig, ax = plt.subplots(figsize=(14, 3)) 
    ax.axis('off')
    table = ax.table(cellText=df_plot.values, colLabels=df_plot.columns, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2.8) 
    header_color = '#e6f2ff' 
    for (row, col), cell in table.get_celld().items():
        if row == 0: 
            cell.set_facecolor(header_color)
            cell.set_text_props(weight='bold')
        else:
            cell.set_facecolor('white')
    plt.savefig(os.path.join(output_dir, filename), bbox_inches='tight', pad_inches=1, dpi=300, facecolor='white')
    plt.close()

# 3. Main Logic
path = 'data/Unemployment_Rate.csv'
data = load_and_preprocess(path)
df_lagged = create_lags(data, lags=12)

train = df_lagged[df_lagged.index < '2024-01-01']
test = df_lagged[df_lagged.index >= '2024-01-01']

X_train, y_train = train.drop('target', axis=1), train['target']
X_test, y_test = test.drop('target', axis=1), test['target']

# Hyperparameters
lgb_params = {
    'n_estimators': [500],
    'learning_rate': [0.01],
    'num_leaves': [5, 10],
    'min_child_samples': [5],
    'boost_from_average': [True]
}

tscv = TimeSeriesSplit(n_splits=5)
grid = GridSearchCV(lgb.LGBMRegressor(random_state=42, verbose=-1), 
                    lgb_params, cv=tscv, scoring='neg_mean_squared_error')
grid.fit(X_train, y_train)
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

# 4. Metrics
reg_results = pd.DataFrame({
    'RMSE': [np.sqrt(mean_squared_error(y_test, y_pred))],
    'MAE': [mean_absolute_error(y_test, y_pred)],
    'MAPE': [np.mean(np.abs((y_test - y_pred) / y_test)) * 100],
    'MASE': [calculate_mase(y_test.values, y_pred, y_train.values)]
}, index=['LightGBM'])

save_table_as_png(reg_results, 'regression_metrics_lightgbm.png')

# 5. Visualizations

# Feature Importance Plot
plt.figure(figsize=(10, 6))
importances = best_model.feature_importances_
# LightGBM importances can be large integers (split counts), normalize them for readability
importances = importances / np.sum(importances)
indices = np.argsort(importances)
plt.title('Feature Importances (Lags)')
plt.barh(range(len(indices)), importances[indices], color='teal', align='center')
plt.yticks(range(len(indices)), [X_train.columns[i] for i in indices])
plt.xlabel('Relative Importance')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.savefig(os.path.join(output_dir, 'feature_importance_lightgbm.png'), bbox_inches='tight')
plt.close()

plt.figure(figsize=(14, 7))
plt.plot(y_train.index, y_train.values, label='Train (Actual)', color='black', alpha=0.3)
plt.plot(y_test.index, y_test.values, label='Test (Actual)', color='black', linewidth=2)
plt.plot(y_test.index, y_pred, label='LightGBM Forecast', color='orange', linewidth=2)
plt.title('Unemployment Rate: Historical & LightGBM Forecast')
plt.legend()
plt.savefig(os.path.join(output_dir, 'forecast_lightgbm.png'), bbox_inches='tight')
