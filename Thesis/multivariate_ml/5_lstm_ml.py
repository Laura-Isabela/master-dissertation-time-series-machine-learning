
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import torch
import torch.nn as nn
import random
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import resample
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Setup Folders
output_dir = 'multivariate_ml/5_lstm_output'
os.makedirs(output_dir, exist_ok=True)

# 2. Helper Functions
def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)
    df['Date'] = pd.PeriodIndex(df.iloc[:, 0], freq='Q').to_timestamp()
    df.set_index('Date', inplace=True)
    if df.columns[0].lower() == 'date':
        df = df.drop(df.columns[0], axis=1)
    return df

def create_multivariate_sequences(data_array, seq_length):
    xs, ys = [], []
    for i in range(len(data_array) - seq_length):
        x = data_array[i:(i + seq_length), :]
        y = data_array[i + seq_length, 0] 
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def save_table_as_png(df, filename, title):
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
            cell.set_facecolor(header_color); cell.set_text_props(weight='bold')
        else:
            cell.set_facecolor('white')
    plt.title(title, fontsize=14, pad=20, weight='bold')
    plt.savefig(os.path.join(output_dir, filename), bbox_inches='tight', pad_inches=1, dpi=300, facecolor='white')
    plt.close()

# 3. Model Architecture: "MICRO LSTM"
class MicroLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(MicroLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

# 4. Data Preparation
path = 'data/Multivariate_data.csv'
df = load_and_preprocess(path)

print("Running Bootstrapped Micro-LSTM...")

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

scaler_features = MinMaxScaler()
scaler_target = MinMaxScaler()

scaled_data = scaler_features.fit_transform(df.values)
scaler_target.fit(df.iloc[:, 0].values.reshape(-1, 1))

SEQ_LENGTH = 4 
X_l, y_l = create_multivariate_sequences(scaled_data, SEQ_LENGTH)

split_date = pd.to_datetime('2024-01-01')
dates_adjusted = df.index[SEQ_LENGTH:]
split_idx = np.where(dates_adjusted >= split_date)[0][0]

X_train_orig, y_train_orig = X_l[:split_idx], y_l[:split_idx]
X_test_lstm = torch.FloatTensor(X_l[split_idx:])
y_test_lstm = torch.FloatTensor(y_l[split_idx:])

# --- BOOTSTRAPPING LOGIC ---
train_diffs = (y_train_orig > X_train_orig[:, -1, 0]).astype(int).flatten()
X_train_flat_lstm = X_train_orig.reshape(X_train_orig.shape[0], -1)

X_0, y_0 = X_train_flat_lstm[train_diffs == 0], y_train_orig[train_diffs == 0]
X_1, y_1 = X_train_flat_lstm[train_diffs == 1], y_train_orig[train_diffs == 1]

if len(X_1) < len(X_0):
    X_1_res, y_1_res = resample(X_1, y_1, replace=True, n_samples=len(X_0), random_state=42)
    X_train_boot = np.vstack((X_0, X_1_res))
    y_train_boot = np.hstack((y_0, y_1_res))
else:
    X_0_res, y_0_res = resample(X_0, y_0, replace=True, n_samples=len(X_1), random_state=42)
    X_train_boot = np.vstack((X_0_res, X_1))
    y_train_boot = np.hstack((y_0_res, y_1))

NUM_FEATURES = df.shape[1]
X_train_t = torch.FloatTensor(X_train_boot.reshape(-1, SEQ_LENGTH, NUM_FEATURES))
y_train_t = torch.FloatTensor(y_train_boot).reshape(-1, 1)

# Training MicroLSTM
model = MicroLSTM(input_dim=NUM_FEATURES, hidden_dim=16, output_dim=1)
criterion = nn.MSELoss() 
optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)

epochs = 300
train_losses = []
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    y_pred_lstm = model(X_train_t)
    loss = criterion(y_pred_lstm, y_train_t)
    loss.backward()
    optimizer.step()
    train_losses.append(loss.item())

# Evaluation
model.eval()
with torch.no_grad():
    test_predict = model(X_test_lstm).numpy()
    y_pred_rescaled = scaler_target.inverse_transform(test_predict).flatten()

# THE FIX: Bypass the inverse_transform float bug by getting actuals natively from the dataframe
df_eval = pd.DataFrame(index=df.index)
df_eval['target'] = df.iloc[:, 0]
df_eval['target_lag_1'] = df.iloc[:, 0].shift(1)
test_df = df_eval.dropna()[df_eval.dropna().index >= '2024-01-01']

y_true_raw = test_df['target'].values
prev_raw = test_df['target_lag_1'].values

# 7. Metrics & Tables
train_actuals = df.iloc[:split_idx + SEQ_LENGTH, 0].values
mase_denominator = np.mean(np.abs(np.diff(train_actuals)))

reg_results = pd.DataFrame({
    'RMSE': [np.sqrt(mean_squared_error(y_true_raw, y_pred_rescaled))],
    'MAE': [mean_absolute_error(y_true_raw, y_pred_rescaled)],
    'MAPE': [np.mean(np.abs((y_true_raw - y_pred_rescaled) / y_true_raw)) * 100],
    'MASE': [mean_absolute_error(y_true_raw, y_pred_rescaled) / mase_denominator]
}, index=['Micro_LSTM_Boot'])

save_table_as_png(reg_results, 'regression_metrics_lstm.png', 'Multivariate Model Performance: Regression Metrics')

# 8. Visualizations

# Feature Importance Plot (Permutation Importance)
plt.figure(figsize=(10, 8))
importances = []
base_rmse = np.sqrt(mean_squared_error(y_true_raw, y_pred_rescaled))
feature_names = []

for f in range(NUM_FEATURES):
    for i in range(SEQ_LENGTH):
        # Shuffle the i-th lag of the f-th feature
        X_test_permuted = X_test_lstm.clone()
        permuted_col = X_test_permuted[:, i, f].numpy()
        np.random.shuffle(permuted_col)
        X_test_permuted[:, i, f] = torch.FloatTensor(permuted_col)
        
        with torch.no_grad():
            pred_perm = model(X_test_permuted).numpy()
            pred_perm_rescaled = scaler_target.inverse_transform(pred_perm).flatten()
            
        perm_rmse = np.sqrt(mean_squared_error(y_true_raw, pred_perm_rescaled))
        importances.append(perm_rmse - base_rmse) # Drop in performance
        feature_names.append(f"{df.columns[f]}_lag_{SEQ_LENGTH - i}")

importances = np.array(importances)
importances = np.clip(importances, 0, None) # Ignore negative noise
if np.sum(importances) > 0:
    importances = importances / np.sum(importances)

indices = np.argsort(importances)[-15:] # Top 15

plt.title('Top 15 Feature Importances (Permutation RMSE Increase)')
plt.barh(range(len(indices)), importances[indices], color='#9467bd', align='center')
plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
plt.xlabel('Relative Importance')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.savefig(os.path.join(output_dir, 'feature_importance_lstm.png'), bbox_inches='tight')
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(train_losses, color='purple')
plt.title('Bootstrapped Micro-LSTM Training Loss')
plt.savefig(os.path.join(output_dir, 'training_loss_lstm.png'))

# Forecast Plot
plt.figure(figsize=(14, 7))
train_dates = df.index[:split_idx + SEQ_LENGTH]
test_dates = df.index[split_idx + SEQ_LENGTH:]

plt.plot(train_dates, train_actuals, label='Train Data (Actual)', color='black', alpha=0.3)
plt.plot(test_dates, y_true_raw, label='Test Data (Actual)', color='black', linewidth=2)
plt.plot(test_dates, y_pred_rescaled, label='Multivariate Bootstrapped Micro-LSTM Forecast', color='purple', linewidth=2)
plt.title('Unemployment Rate: Historical Data & Micro-LSTM Forecast')
plt.legend()
plt.grid(True, alpha=0.2)
plt.savefig(os.path.join(output_dir, 'forecast_plot_lstm.png'), bbox_inches='tight', pad_inches=0.5)
plt.close()

print(f"Multivariate Bootstrapped Micro-LSTM complete. Folders created in {output_dir}")