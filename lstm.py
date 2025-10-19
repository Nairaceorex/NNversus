# Обучение и анализ LSTM для прогнозирования 'Close' на 7 шагов вперёд

import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Параметры
SEQ_LEN = 7
EPOCHS = 100

# 1. Загрузка и подготовка данных
df = pd.read_csv('T_candles.csv')
df = df.dropna()
df = df.sort_values('Date')
dates = pd.to_datetime(df['Date'])
feature_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
data = df[feature_cols].values

# 2. Нормализация данных
mean = data.mean(axis=0)
std = data.std(axis=0)
data_norm = (data - mean) / std

# 3. Формирование обучающих последовательностей
X_list, Y_list = [], []
close_idx = feature_cols.index('Close')
for i in range(len(data_norm) - SEQ_LEN):
    X_list.append(data_norm[i:i+SEQ_LEN])
    Y_list.append(data_norm[i+SEQ_LEN][close_idx])
X_arr = np.array(X_list)
Y_arr = np.array(Y_list).reshape(-1, 1)

X_tensor = torch.from_numpy(X_arr).float()
Y_tensor = torch.from_numpy(Y_arr).float()

# 4. Модель
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=5):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        h0 = torch.zeros(1, x.size(0), 50)
        c0 = torch.zeros(1, x.size(0), 50)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

model = LSTMModel(input_size=len(feature_cols), hidden_size=50, num_layers=1)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
train_losses = []

# 5. Обучение
if not os.path.exists('lstm_model.pth'):
    model.train()
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        pred = model(X_tensor)
        loss = criterion(pred, Y_tensor)
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())
        if (epoch+1) % 10 == 0 or epoch == 0:
            print(f"Эпоха {epoch+1}/{EPOCHS}, MSE: {loss.item():.6f}")
    torch.save(model.state_dict(), 'lstm_model.pth')
else:
    model.load_state_dict(torch.load('lstm_model.pth'))
    model.eval()
    print("Модель загружена. Пропускаем этап обучения...")

# 6. Прогноз на 7 шагов вперёд
model.eval()
last_seq = data_norm[-SEQ_LEN:].copy()
predicted_close = []
last_vol_actual = data[-1, feature_cols.index('Volume')]
current_seq = last_seq
for step in range(7):
    inp_seq = torch.from_numpy(current_seq.reshape(1, SEQ_LEN, len(feature_cols))).float()
    with torch.no_grad():
        pred_close_norm = model(inp_seq).item()
    pred_close_actual = pred_close_norm * std[close_idx] + mean[close_idx]
    predicted_close.append(pred_close_actual)
    new_input = np.array([
        (pred_close_actual - mean[i]) / std[i] if i != 4 else (last_vol_actual - mean[i]) / std[i]
        for i in range(5)
    ])
    current_seq = np.vstack([current_seq[1:], new_input])

# 7. Визуализация истории, теста и прогноза
all_close_actual = data[:, close_idx]
with torch.no_grad():
    full_pred_norm = model(X_tensor).cpu().numpy().flatten()
    full_pred_actual = full_pred_norm * std[close_idx] + mean[close_idx]
pred_plot = np.empty_like(all_close_actual)
pred_plot[:] = np.nan
pred_plot[SEQ_LEN:] = full_pred_actual
future_x = np.arange(len(all_close_actual), len(all_close_actual) + 7)

plt.figure(figsize=(12, 6))
plt.plot(np.arange(len(all_close_actual)), all_close_actual, label="Историческая цена закрытия", color='blue')
plt.plot(np.arange(len(pred_plot)), pred_plot, label="Прогноз модели (на шаг вперёд)", color='orange')
plt.plot(future_x, predicted_close, label="Прогноз на 7 шагов вперёд", color='red', linestyle='--', marker='o')
plt.title("Прогноз LSTM: история, тест и будущее")
plt.xlabel("Индекс времени")
plt.ylabel("Цена закрытия")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 8. Визуализация функции потерь
if train_losses:
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label='Train Loss')
    plt.title("График функции потерь по эпохам")
    plt.xlabel("Эпоха")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# 9. Ошибки и распределение
residuals = full_pred_actual - all_close_actual[SEQ_LEN:]
plt.figure(figsize=(10, 4))
plt.plot(np.arange(SEQ_LEN, len(all_close_actual)), residuals, label='Ошибки (Residuals)')
plt.axhline(0, color='black', linestyle='--', linewidth=1)
plt.title("Ошибки предсказания во времени")
plt.xlabel("Индекс времени")
plt.ylabel("Ошибка")
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
plt.hist(residuals, bins=30, color='gray', edgecolor='black', alpha=0.7)
plt.title("Распределение ошибок")
plt.xlabel("Ошибка")
plt.ylabel("Частота")
plt.grid(True)
plt.tight_layout()
plt.show()

# 10. Метрики
rmse = np.sqrt(mean_squared_error(all_close_actual[SEQ_LEN:], full_pred_actual))
mae = mean_absolute_error(all_close_actual[SEQ_LEN:], full_pred_actual)
mape = np.mean(np.abs((all_close_actual[SEQ_LEN:] - full_pred_actual) / all_close_actual[SEQ_LEN:])) * 100
print(f"\n\U0001F4CA Метрики модели LSTM:")
print(f"RMSE: {rmse:.4f}")
print(f"MAE : {mae:.4f}")
print(f"MAPE: {mape:.2f}%")
