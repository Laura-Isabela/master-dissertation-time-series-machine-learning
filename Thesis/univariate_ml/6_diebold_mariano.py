import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
import torch
import torch.nn as nn
import xgboost as xgb
import lightgbm as lgb
import optuna
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.utils import resample
from sklearn.metrics import mean_squared_error, mean_absolute_error

from univariate_ts.x_state_space_model import mean_absolute_scaled_error

# 1. Setup Folders
output_dir = 'univariate_ml/6_diebold_mariano'
os.makedirs(output_dir, exist_ok=True)

# 2. Helper Functions
def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df.iloc[:, 0])
    df.set_index('Date', inplace=True)
    return df.iloc[:, 0]

def create_lags(data, lags=12):
    df = pd.DataFrame(data)
    cols = [df.shift(i) for i in range(1, lags + 1)]
    cols.append(df)
    df = pd.concat(cols, axis=1)
    df.columns = [f'lag_{i}' for i in range(1, lags + 1)] + ['target']
    return df.dropna()

def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        xs.append(data[i:(i + seq_length)])
        ys.append(data[i + seq_length])
    return np.array(xs), np.array(ys)

def diebold_mariano_test(y_true, y_pred1, y_pred2):
    e1 = (y_true - y_pred1)**2
    e2 = (y_true - y_pred2)**2
    d = e1 - e2
    if np.var(d) == 0: return 1.0
    dm_stat = np.mean(d) / np.sqrt(np.var(d, ddof=1) / len(d))
    return 2 * (1 - norm.cdf(np.abs(dm_stat)))

def calculate_mase(y_true, y_pred, y_train):
    n = len(y_train)
    d = np.abs(np.diff(y_train)).sum() / (n - 1)
    errors = np.abs(y_true - y_pred)
    return errors.mean() / d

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

# 3. Model Architecture (LSTM)
class StackedLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout_prob=0.2):
        super(StackedLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout_prob)
        self.dropout = nn.Dropout(dropout_prob)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        return out

# 4. Main Logic: Run All Models
path = 'data/Unemployment_Rate.csv'
series = load_and_preprocess(path)
df_lagged = create_lags(series, lags=12)

train = df_lagged[df_lagged.index < '2024-01-01']
test = df_lagged[df_lagged.index >= '2024-01-01']
X_train, y_train = train.drop('target', axis=1), train['target']
X_test, y_test = test.drop('target', axis=1), test['target']

df_all = pd.DataFrame(index=y_test.index)
df_all['Actual'] = y_test.values
df_all['Prev_Month'] = X_test['lag_1'].values

print("Running Ridge...")
scaler_r = StandardScaler()
X_tr_s = scaler_r.fit_transform(X_train)
X_te_s = scaler_r.transform(X_test)
tscv = TimeSeriesSplit(n_splits=5)

# --- OPTUNA FOR RIDGE ---
def objective_ridge(trial):
    alpha = trial.suggest_float('alpha', 1e-4, 1e4, log=True)
    model = Ridge(alpha=alpha, random_state=42)
    mse_scores = []
    
    y_train_vals = y_train.values
    for train_idx, val_idx in tscv.split(X_tr_s):
        X_t, X_v = X_tr_s[train_idx], X_tr_s[val_idx]
        y_t, y_v = y_train_vals[train_idx], y_train_vals[val_idx]
        
        model.fit(X_t, y_t)
        preds = model.predict(X_v)
        mse_scores.append(mean_squared_error(y_v, preds))
        
    return np.mean(mse_scores)

print("Starting Optuna optimization for Ridge alpha...")
study_ridge = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
study_ridge.optimize(objective_ridge, n_trials=30)
best_alpha = study_ridge.best_params['alpha']

ridge_bag = BaggingRegressor(
    estimator=Ridge(alpha=best_alpha, random_state=42), 
    n_estimators=100, 
    max_samples=0.8,
    bootstrap=True,
    random_state=42, 
    n_jobs=-1).fit(X_tr_s, y_train)
df_all['Ridge_Boot'] = ridge_bag.predict(X_te_s)

print("Running Random Forest...")

# --- OPTUNA FOR RANDOM FOREST ---
def objective_rf(trial):
    n_estimators = trial.suggest_int('n_estimators', 50, 300)
    max_depth = trial.suggest_categorical('max_depth', [None, 5, 10, 15])
    min_samples_split = trial.suggest_int('min_samples_split', 2, 10)
    
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=42
    )
    
    mse_scores = []
    X_train_vals = X_train.values
    y_train_vals = y_train.values
    
    for train_idx, val_idx in tscv.split(X_train_vals):
        X_t, X_v = X_train_vals[train_idx], X_train_vals[val_idx]
        y_t, y_v = y_train_vals[train_idx], y_train_vals[val_idx]
        
        model.fit(X_t, y_t)
        preds = model.predict(X_v)
        mse_scores.append(mean_squared_error(y_v, preds))
        
    return np.mean(mse_scores)

print("Starting Optuna optimization for Random Forest...")
study_rf = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
study_rf.optimize(objective_rf, n_trials=30)

best_rf = RandomForestRegressor(**study_rf.best_params, random_state=42)
best_rf.fit(X_train, y_train)
df_all['RandomForest'] = best_rf.predict(X_test)


print("Running XGBoost...")
xgb_params = {
    'n_estimators': [500],
    'learning_rate': [0.01],
    'max_depth': [2, 3],
    'subsample': [0.8],
    'colsample_bytree': [0.8]
}
xgb_grid = GridSearchCV(xgb.XGBRegressor(objective='reg:squarederror', random_state=42), 
                        xgb_params, cv=tscv, scoring='neg_mean_squared_error')
xgb_grid.fit(X_train, y_train)
df_all['XGBoost'] = xgb_grid.best_estimator_.predict(X_test)

print("Running LightGBM...")
lgb_params = {
    'n_estimators': [500],
    'learning_rate': [0.01],
    'num_leaves': [5, 10],
    'min_child_samples': [5],
    'boost_from_average': [True]
}
lgb_grid = GridSearchCV(lgb.LGBMRegressor(random_state=42, verbose=-1), 
                        lgb_params, cv=tscv, scoring='neg_mean_squared_error')
lgb_grid.fit(X_train, y_train)
df_all['LightGBM'] = lgb_grid.best_estimator_.predict(X_test)

print("Running LSTM...")
torch.manual_seed(42)
np.random.seed(42)

scaler_l = MinMaxScaler()
scaled_series = scaler_l.fit_transform(series.values.reshape(-1, 1))

SEQ_LENGTH = 12 
X_l, y_l = create_sequences(scaled_series, SEQ_LENGTH)

split_idx = len(y_train)

X_train_orig, y_train_orig = X_l[:split_idx], y_l[:split_idx]
X_test_lstm = torch.FloatTensor(X_l[split_idx:])
y_test_lstm = torch.FloatTensor(y_l[split_idx:])

# Determine direction for upsampling (1 for increase, 0 for decrease)
train_diffs = (y_train_orig > X_train_orig[:, -1, :]).astype(int).flatten()

# Reshape X to 2D for resampling
X_train_flat = X_train_orig.reshape(X_train_orig.shape[0], -1)

# Separate classes
X_0, y_0 = X_train_flat[train_diffs == 0], y_train_orig[train_diffs == 0]
X_1, y_1 = X_train_flat[train_diffs == 1], y_train_orig[train_diffs == 1]

# Upsample the minority class using seed 42
if len(X_1) < len(X_0):
    X_1_res, y_1_res = resample(X_1, y_1, replace=True, n_samples=len(X_0), random_state=42)
    X_train_boot = np.vstack((X_0, X_1_res))
    y_train_boot = np.vstack((y_0, y_1_res))
else:
    X_0_res, y_0_res = resample(X_0, y_0, replace=True, n_samples=len(X_1), random_state=42)
    X_train_boot = np.vstack((X_0_res, X_1))
    y_train_boot = np.vstack((y_0_res, y_1))

# Convert back to Tensors and 3D shape
X_train_t = torch.FloatTensor(X_train_boot.reshape(-1, SEQ_LENGTH, 1))
y_train_t = torch.FloatTensor(y_train_boot)

# Training
model = StackedLSTM(input_dim=1, hidden_dim=50, output_dim=1, dropout_prob=0.2)
criterion = nn.MSELoss() 
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 100
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    y_pred_lstm = model(X_train_t)
    loss = criterion(y_pred_lstm, y_train_t)
    loss.backward()
    optimizer.step()

# Evaluation
model.eval()
with torch.no_grad():
    test_predict = model(X_test_lstm).numpy()
    y_pred_rescaled = scaler_l.inverse_transform(test_predict).flatten()
    df_all['LSTM_Boot'] = y_pred_rescaled


# 5. Metrics & Statistical Analysis
models = ['Ridge_Boot', 'RandomForest', 'XGBoost', 'LightGBM', 'LSTM_Boot']
y_true = df_all['Actual'].values

reg_metrics = []
for m in models:
    y_p = df_all[m].values
    
    reg_metrics.append({
        'Model': m, 'RMSE': np.sqrt(mean_squared_error(y_true, y_p)),
        'MAE': mean_absolute_error(y_true, y_p),
        'MAPE': np.mean(np.abs((y_true - y_p) / y_true)) * 100,
        'MASE': calculate_mase(y_true, y_p, y_train.values)
    })

df_reg = pd.DataFrame(reg_metrics).set_index('Model')

save_table_as_png(df_reg, 'summary_regression_table.png', 'Model Performance: Regression Metrics')

# Diebold-Mariano Heatmaps
dm_matrix = pd.DataFrame(index=models, columns=models, dtype=float)
for m1 in models:
    for m2 in models:
        dm_matrix.loc[m1, m2] = diebold_mariano_test(y_true, df_all[m1], df_all[m2])


plt.figure(figsize=(10, 8))
sns.heatmap(dm_matrix, annot=True, cmap='YlGnBu', fmt=".2f")
plt.title('Diebold-Mariano Test P-Values', fontsize=14, weight='bold', pad=15)
plt.savefig(os.path.join(output_dir, 'dm_heatmap.png'), bbox_inches='tight', dpi=300)

plt.figure(figsize=(10, 8))
sns.heatmap(dm_matrix < 0.05, annot=True, cmap='Reds', cbar=False)
plt.title('Significant Differences (p < 0.05)', fontsize=14, weight='bold', pad=15)
plt.savefig(os.path.join(output_dir, 'dm_heatmap_binary.png'), bbox_inches='tight', dpi=300)

# forecast plot

# 6. Feature Importance Comparison
print("\nGenerating combined feature importance plot...")

all_importances = {}
feature_names = X_train.columns.tolist()

# Ridge
ridge_importances = np.mean([np.abs(est.coef_) for est in ridge_bag.estimators_], axis=0)
if np.sum(ridge_importances) > 0: ridge_importances /= np.sum(ridge_importances)
all_importances['Ridge_Boot'] = ridge_importances

# Random Forest
all_importances['RandomForest'] = best_rf.feature_importances_

# XGBoost
all_importances['XGBoost'] = xgb_grid.best_estimator_.feature_importances_

# LightGBM
lgbm_importances = lgb_grid.best_estimator_.feature_importances_
if np.sum(lgbm_importances) > 0: 
    lgbm_importances = lgbm_importances / np.sum(lgbm_importances)
all_importances['LightGBM'] = lgbm_importances

# LSTM (Permutation Importance)
lstm_importances = []
base_rmse = np.sqrt(mean_squared_error(y_test.values, y_pred_rescaled))
for i in range(SEQ_LENGTH):
    X_test_permuted = X_test_lstm.clone()
    permuted_col = X_test_permuted[:, i, 0].numpy()
    np.random.shuffle(permuted_col)
    X_test_permuted[:, i, 0] = torch.FloatTensor(permuted_col)
    
    with torch.no_grad():
        pred_perm = model(X_test_permuted).numpy()
        pred_perm_rescaled_perm = scaler_l.inverse_transform(pred_perm).flatten()
    
    perm_rmse = np.sqrt(mean_squared_error(y_test.values, pred_perm_rescaled_perm))
    lstm_importances.append(perm_rmse - base_rmse)

lstm_importances = np.array(lstm_importances)
lstm_importances = np.clip(lstm_importances, 0, None)
if np.sum(lstm_importances) > 0: lstm_importances /= np.sum(lstm_importances)
all_importances['LSTM_Boot'] = lstm_importances[::-1]

# Plotting
fig = plt.figure(figsize=(14, 15))
fig.suptitle('Univariate Model Feature Importances', fontsize=16, y=0.95)

axes = [
    plt.subplot2grid((3, 2), (0, 0)),
    plt.subplot2grid((3, 2), (0, 1)),
    plt.subplot2grid((3, 2), (1, 0)),
    plt.subplot2grid((3, 2), (1, 1)),
        plt.subplot2grid((3, 2), (2, 0))
]

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

for i, model_name in enumerate(models):
    ax = axes[i]
    importances = all_importances[model_name]
    indices = np.argsort(importances)
    
    ax.barh(range(len(indices)), importances[indices], color=colors[i], align='center')
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[j] for j in indices])
    ax.set_title(model_name)
    ax.grid(axis='x', linestyle='--', alpha=0.7)
    ax.set_xlabel('Relative Importance')

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(os.path.join(output_dir, 'feature_importance_comparison.png'), bbox_inches='tight', dpi=300)
plt.close()

# --- Forecast Plot ---
plt.figure(figsize=(14, 7))

# Plot historical training data (last 24 months for context)
plt.plot(train.index, y_train, label='Train (Recent)', color='black', alpha=0.3)

# Plot actual test values
plt.plot(test.index, y_test, label='Actual (Test)', color='black', linewidth=2)

# Plot each model's forecast
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
for i, m in enumerate(models):
    plt.plot(test.index, df_all[m], label=m, linestyle='--', color=colors[i], alpha=0.8)

plt.title('Unemployment Rate Forecast: Model Comparison (2024)', fontsize=14, weight='bold', pad=15)
plt.xlabel('Date', fontsize=12)
plt.ylabel('Unemployment Rate (%)', fontsize=12)
plt.legend(loc='upper left', frameon=True)
plt.grid(True, alpha=0.3)

# Save the plot
plt.savefig(os.path.join(output_dir, 'forecast_comparison_plot.png'), bbox_inches='tight', dpi=300)

print(f"Analysis complete. All files (PNG, Plots) saved to {output_dir}")
