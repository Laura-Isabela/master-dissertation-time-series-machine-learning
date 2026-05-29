import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import resample
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# 1. Setup Folders
output_dir = 'univariate_ml/5_lstm_output'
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
        x = data[i:(i + seq_length)]
        y = data[i + seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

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
            cell.set_facecolor(header_color); cell.set_text_props(weight='bold')
        else:
            cell.set_facecolor('white')
    plt.savefig(os.path.join(output_dir, filename), bbox_inches='tight', pad_inches=1, dpi=300)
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


# 4. Data Preparation
path = 'data/Unemployment_Rate.csv'
series = load_and_preprocess(path)
df_lagged = create_lags(series, lags=12)

train = df_lagged[df_lagged.index < '2024-01-01']
test = df_lagged[df_lagged.index >= '2024-01-01']
X_train, y_train = train.drop('target', axis=1), train['target']
X_test, y_test = test.drop('target', axis=1), test['target']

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
train_losses = [] # Kept for the visualization logic below
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    y_pred_lstm = model(X_train_t)
    loss = criterion(y_pred_lstm, y_train_t)
    loss.backward()
    optimizer.step()

# 6. Evaluation
model.eval()
with torch.no_grad():
    test_predict = model(X_test_lstm).numpy()
    y_pred_rescaled = scaler_l.inverse_transform(test_predict).flatten()
    
y_true = y_test.values
prev = X_test['lag_1'].values

# 7. Metrics & Tables
reg_results = pd.DataFrame({
    'RMSE': [np.sqrt(mean_squared_error(y_true, y_pred_rescaled))],
    'MAE': [mean_absolute_error(y_true, y_pred_rescaled)],
    'MAPE': [np.mean(np.abs((y_true - y_pred_rescaled) / y_true)) * 100],
    # 'MASE': [mean_absolute_error(y_true, y_pred_rescaled) / np.mean(np.abs(np.diff(series.values[:split_idx])))]
    'MASE': [calculate_mase(y_true, y_pred_rescaled, y_train.values)]
}, index=['Bootstrapped_LSTM'])

save_table_as_png(reg_results, 'regression_metrics_lstm.png')

# 8. Visualizations

# Feature Importance Plot (Permutation Importance)
plt.figure(figsize=(10, 6))
importances = []
base_rmse = np.sqrt(mean_squared_error(y_true, y_pred_rescaled))

for i in range(SEQ_LENGTH):
    # Shuffle the i-th lag (which corresponds to sequence step i)
    X_test_permuted = X_test_lstm.clone()
    permuted_col = X_test_permuted[:, i, 0].numpy()
    np.random.shuffle(permuted_col)
    X_test_permuted[:, i, 0] = torch.FloatTensor(permuted_col)
    
    with torch.no_grad():
        pred_perm = model(X_test_permuted).numpy()
        pred_perm_rescaled = scaler_l.inverse_transform(pred_perm).flatten()
    
    perm_rmse = np.sqrt(mean_squared_error(y_true, pred_perm_rescaled))
    importances.append(perm_rmse - base_rmse) # Drop in performance
    
importances = np.array(importances)
importances = np.clip(importances, 0, None) # Ignore negative noise
if np.sum(importances) > 0:
    importances = importances / np.sum(importances)
    
indices = np.argsort(importances)
lag_names = [f'lag_{12 - i}' for i in range(SEQ_LENGTH)]

plt.title('Feature Importances (Permutation RMSE Increase)')
plt.barh(range(len(indices)), importances[indices], color='purple', align='center')
plt.yticks(range(len(indices)), [lag_names[i] for i in indices])
plt.xlabel('Relative Importance')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.savefig(os.path.join(output_dir, 'feature_importance_lstm.png'), bbox_inches='tight')
plt.close()

plt.figure(figsize=(14, 7))
plt.plot(y_train.index, y_train.values, label='Train (Actual)', color='black', alpha=0.3)
plt.plot(y_test.index, y_test.values, label='Test (Actual)', color='black', linewidth=2)
plt.plot(y_test.index, y_pred_rescaled, label='LSTM Forecast', color='purple', linewidth=2)
plt.title('Unemployment Rate: Historical & LSTM Forecast')
plt.legend()
plt.savefig(os.path.join(output_dir, 'forecast_lstm.png'), bbox_inches='tight')

print(f"Bootstrapped LSTM complete. Folders created in {output_dir}")
