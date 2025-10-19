# Импорт необходимых библиотек
import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from math import sqrt

# Фиксируем генераторы случайных чисел для воспроизводимости результата
np.random.seed(42)
torch.manual_seed(42)

# Загружаем данные из CSV файла
df = pd.read_csv("T_candles.csv")
df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)

feature_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
X_data = df[feature_cols].values.astype('float32')
y_data = df['Close'].values.astype('float32')

train_size = int(0.8 * len(df))
X_train, X_test = X_data[:train_size], X_data[train_size:]
y_train, y_test = y_data[:train_size], y_data[train_size:]

X_train_min = X_train.min(axis=0)
X_train_max = X_train.max(axis=0)
X_train_scaled = (X_train - X_train_min) / (X_train_max - X_train_min)
X_test_scaled = (X_test - X_train_min) / (X_train_max - X_train_min)

close_idx = feature_cols.index('Close')
y_train_min = X_train_min[close_idx]
y_train_max = X_train_max[close_idx]
y_train_scaled = (y_train - y_train_min) / (y_train_max - y_train_min)

SEQ_LEN = 7
X_train_seq, y_train_seq = [], []
for i in range(len(X_train_scaled) - SEQ_LEN):
    X_train_seq.append(X_train_scaled[i:i+SEQ_LEN])
    y_train_seq.append(y_train_scaled[i + SEQ_LEN])
X_train_seq = np.array(X_train_seq)
y_train_seq = np.array(y_train_seq)

X_train_tensor = torch.tensor(X_train_seq, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_seq, dtype=torch.float32)

class GRUPredictor(nn.Module):
    def __init__(self, input_size=5, hidden_size=16, num_layers=5):
        super(GRUPredictor, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        gru_out, _ = self.gru(x)
        last_hidden = gru_out[:, -1, :]
        return self.fc(last_hidden)

model = GRUPredictor()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

model_path = 'gru_model.pth'
num_epochs = 100
train_losses = []

if not os.path.exists(model_path):
    model.train()
    for epoch in range(1, num_epochs + 1):
        optimizer.zero_grad()
        pred = model(X_train_tensor).view(-1)
        loss = criterion(pred, y_train_tensor)
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())
        if epoch % 10 == 0:
            print(f"Эпоха {epoch}/{num_epochs}, Потеря: {loss.item():.6f}")
    torch.save(model.state_dict(), model_path)
    print(f"Модель GRU сохранена в: {model_path}")
else:
    model.load_state_dict(torch.load(model_path))
    model.eval()
    print(f"Загружена обученная модель GRU из: {model_path}")

model.eval()
test_predictions = []
for i in range(len(X_test_scaled)):
    if i < SEQ_LEN:
        prev_train_part = X_train_scaled[-(SEQ_LEN - i):]
        current_test_part = X_test_scaled[:i]
        window = np.vstack((prev_train_part, current_test_part))
    else:
        window = X_test_scaled[i-SEQ_LEN:i]
    window_tensor = torch.tensor(window, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        pred_norm = model(window_tensor).item()
    pred_close = pred_norm * (y_train_max - y_train_min) + y_train_min
    test_predictions.append(pred_close)

test_predictions = np.array(test_predictions)
y_test_actual = y_test
errors = test_predictions - y_test_actual

MAE = np.mean(np.abs(errors))
RMSE = sqrt(np.mean(errors**2))
MAPE = np.mean(np.abs(errors) / y_test_actual) * 100
print("\nМетрики на тестовой выборке:")
print(f"RMSE: {RMSE:.3f}")
print(f"MAE: {MAE:.3f}")
print(f"MAPE: {MAPE:.2f}%")

future_steps = 7
last_sequence = X_data[-SEQ_LEN:]
last_seq_scaled = (last_sequence - X_train_min) / (X_train_max - X_train_min)
future_predictions = []
current_seq = last_seq_scaled.copy()
for _ in range(future_steps):
    current_seq_tensor = torch.tensor(current_seq, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        pred_norm = model(current_seq_tensor).item()
    pred_close_val = pred_norm * (y_train_max - y_train_min) + y_train_min
    future_predictions.append(pred_close_val)
    new_entry = np.array([[pred_close_val]*4 + [X_data[-1, feature_cols.index('Volume')]]])
    new_entry_scaled = (new_entry - X_train_min) / (X_train_max - X_train_min)
    current_seq = np.vstack([current_seq[1:], new_entry_scaled])

future_predictions = np.array(future_predictions)
print("\nПрогноз на следующие 7 дней (значения 'Close'):")
print(future_predictions)

plt.figure(figsize=(8, 4))
plt.plot(range(1, num_epochs+1), train_losses, label="Training loss")
plt.title("Функция потерь (MSE) по эпохам")
plt.xlabel("Эпоха")
plt.ylabel("Loss (MSE)")
plt.legend()
plt.grid(True)
plt.savefig("GRU_loss.png")
plt.show()

fig, axes = plt.subplots(2, 1, figsize=(8, 6))
date_test = np.array(df['Date'].iloc[train_size:].dt.to_pydatetime())
axes[0].plot(date_test, errors, label="Error (Pred - Actual)")
axes[0].axhline(0, color='r', linestyle='--')
axes[0].set_title("Ошибка прогноза по времени")
axes[0].set_ylabel("Ошибка (Прогноз - Факт)")
axes[0].legend()
axes[0].grid(True)
for label in axes[0].get_xticklabels():
    label.set_rotation(45)
axes[1].hist(errors, bins=20, color='gray', edgecolor='black')
axes[1].axvline(0, color='r', linestyle='--')
axes[1].set_title("Гистограмма ошибок прогноза")
axes[1].set_xlabel("Ошибка (Прогноз - Факт)")
axes[1].set_ylabel("Частота")
axes[1].grid(True)
plt.tight_layout()
plt.savefig("GRU_errors.png")
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(date_test, y_test_actual, label="Фактический 'Close'", color='black')
plt.plot(date_test, test_predictions, label="Прогноз 1 шаг вперёд", color='orange')
last_date = df['Date'].iloc[-1]
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=future_steps, freq='D')
plt.plot(future_dates, future_predictions, label="Прогноз 7 шагов вперёд", color='green', linestyle='--')
plt.title("Фактические и прогнозные значения 'Close'")
plt.xlabel("Дата")
plt.ylabel("Цена 'Close'")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("GRU_forecast.png")
plt.show()
